import torch
import torch.nn as nn
import torch.optim as optim
from efficientnet_pytorch import EfficientNet
from tqdm import tqdm
from utils import get_dataloaders

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.preprocessing import label_binarize

# ================= CONFIG =================
MODEL_NAME = "EfficientNetB3_CustomHead"
DATA_DIR = "./archive"
EPOCHS = 30
LR = 1e-4
BATCH_SIZE = 32
IMG_SIZE = 224
NUM_WORKERS = 4
# ==========================================

# ================= CUSTOM MODEL =================
class CustomEfficientNet(nn.Module):
    def __init__(self, num_classes):
        super(CustomEfficientNet, self).__init__()
        
        # 1. Load the pretrained backbone
        self.backbone = EfficientNet.from_pretrained('efficientnet-b3')
        
        # 2. Freeze all parameters in the backbone so it isn't finetuned
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # Get the number of input features for the final layer programmatically 
        # (For B3, this is 1536)
        in_features = self.backbone._fc.in_features
        
        # 3. Replace the original classifier with an Identity layer
        # This allows us to pass data through the backbone and get the pooled 1D features
        self.backbone._fc = nn.Identity()
        
        # 4. Attach our custom, untrained neural network head using SiLU
        self.custom_head = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(),           # <-- SiLU Activation added here
            nn.Dropout(0.3),
            
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),           # <-- SiLU Activation added here
            nn.Dropout(0.2),
            
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # Extract features without computing gradients for the backbone
        x = self.backbone(x)
        # Pass through our custom trained head
        x = self.custom_head(x)
        return x
# ================================================

def train():
    torch.backends.cudnn.benchmark = True  # speed boost

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {MODEL_NAME} on {device}...")

    train_loader, val_loader, num_classes = get_dataloaders(
        DATA_DIR, IMG_SIZE, BATCH_SIZE
    )

    # Initialize our custom model
    model = CustomEfficientNet(num_classes=num_classes)
    model = model.to(device)

    # Class weights (for imbalance)
    counts = torch.tensor(
        train_loader.dataset.df['label_idx']
        .value_counts()
        .sort_index()
        .values,
        dtype=torch.float
    )
    weights = (1.0 / counts)
    weights = (weights / weights.sum()).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    
    # ✅ Only pass the parameters that require gradients to the optimizer
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=LR)

    # Updated AMP API
    scaler = torch.amp.GradScaler("cuda")

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(EPOCHS):
        # ================= TRAIN =================
        model.train()
        train_loss, train_correct, total = 0, 0, 0

        loop = tqdm(train_loader, leave=True)

        for imgs, lbls in loop:
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

            optimizer.zero_grad()

            # Mixed Precision
            with torch.amp.autocast("cuda"):
                outputs = model(imgs)
                loss = criterion(outputs, lbls)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            _, pred = outputs.max(1)

            train_correct += pred.eq(lbls).sum().item()
            total += lbls.size(0)

            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix({
                "loss": train_loss / (total / lbls.size(0)),
                "acc": 100. * train_correct / total,
                "lr": optimizer.param_groups[0]['lr']
            })

        epoch_train_loss = train_loss / len(train_loader)
        epoch_train_acc = 100. * train_correct / total

        train_losses.append(epoch_train_loss)
        train_accs.append(epoch_train_acc)

        # ================= VALIDATION =================
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0

        all_preds, all_labels, all_probs = [], [], []

        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                lbls = lbls.to(device, non_blocking=True)

                with torch.amp.autocast("cuda"):
                    outputs = model(imgs)
                    loss = criterion(outputs, lbls)

                val_loss += loss.item()

                probs = torch.softmax(outputs, dim=1)
                _, pred = outputs.max(1)

                val_total += lbls.size(0)
                val_correct += pred.eq(lbls).sum().item()

                all_preds.append(pred.cpu())
                all_labels.append(lbls.cpu())
                all_probs.append(probs.cpu())

        # Convert to numpy
        all_preds = torch.cat(all_preds).numpy()
        all_labels = torch.cat(all_labels).numpy()
        all_probs = torch.cat(all_probs).numpy()

        epoch_val_loss = val_loss / len(val_loader)
        epoch_val_acc = 100. * val_correct / val_total

        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)

        print(f"\nVal Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.2f}%\n")

    # ================= FINAL METRICS =================
    print("\nConfusion Matrix:\n", confusion_matrix(all_labels, all_preds))

    print("\nClassification Report:\n")
    print(classification_report(all_labels, all_preds))

    y_bin = label_binarize(all_labels, classes=list(range(num_classes)))
    auc_score = roc_auc_score(y_bin, all_probs, multi_class='ovr')
    print(f"\nROC-AUC Score: {auc_score:.4f}")

    # ================= PLOTS =================
    plt.figure()
    plt.plot(train_accs, label="Train Accuracy")
    plt.plot(val_accs, label="Validation Accuracy")
    plt.legend()
    plt.title("Accuracy Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.show()

    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.legend()
    plt.title("Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()

    torch.save(model.state_dict(), f"{MODEL_NAME}_final.pth")
    print(f"\nSaved: {MODEL_NAME}_final.pth")


if __name__ == "__main__":
    train()