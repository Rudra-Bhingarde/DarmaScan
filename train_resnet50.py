import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from efficientnet_pytorch import EfficientNet
from tqdm import tqdm
import time
from utils import get_dataloaders

# ================= CONFIGURATION =================
MODEL_NAME = "ResNet50"
DATA_DIR = "./archive"
EPOCHS = 10
LR = 1e-4
BATCH_SIZE = 32
IMG_SIZE = 224  # Use 224 for ResNet/DenseNet, 300 for B3, 600 for B7
# =================================================

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {MODEL_NAME} on {device}...")

    train_loader, val_loader, num_classes = get_dataloaders(DATA_DIR, IMG_SIZE, BATCH_SIZE)

    # MODEL SELECTION BLOCK
    # Change this block for each of your 4 files:
    model = models.resnet50(weights='IMAGENET1K_V1')
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    # For DenseNet: model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    # For EffNet: model = EfficientNet.from_pretrained('efficientnet-b3', num_classes=num_classes)
    
    model = model.to(device)

    # Calculate Weights for Imbalanced Dataset
    counts = torch.tensor(train_loader.dataset.df['label_idx'].value_counts().sort_index().values, dtype=torch.float)
    weights = 1.0 / counts
    weights = (weights / weights.sum()).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        model.train()
        train_loss, train_correct, total = 0, 0, 0
        
        loop = tqdm(enumerate(train_loader), total=len(train_loader), leave=True)
        for batch_idx, (imgs, lbls) in loop:
            imgs, lbls = imgs.to(device), lbls.to(device)
            
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, pred = outputs.max(1)
            train_correct += pred.eq(lbls).sum().item()
            total += lbls.size(0)
            
            # Update Terminal Progress Bar
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=train_loss/(batch_idx+1), acc=100.*train_correct/total)

        # --- VALIDATION PHASE ---
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                outputs = model(imgs)
                _, pred = outputs.max(1)
                val_total += lbls.size(0)
                val_correct += pred.eq(lbls).sum().item()

        val_acc = 100. * val_correct / val_total
        print(f"--> Validation Acc: {val_acc:.2f}%\n")

    torch.save(model.state_dict(), f"{MODEL_NAME}_final.pth")
    print(f"Training Complete. Model saved as {MODEL_NAME}_final.pth")

if __name__ == "__main__":
    train()