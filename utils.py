import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

class HAM10000Dataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        img_path = self.df.iloc[index]['path']
        image = Image.open(img_path).convert('RGB')
        # FIX: Ensure label is Long for CrossEntropyLoss
        label = torch.tensor(int(self.df.iloc[index]['label_idx']), dtype=torch.long)
        
        if self.transform:
            image = self.transform(image)
        return image, label

def get_dataloaders(data_dir, img_size, batch_size=32):
    csv_path = os.path.join(data_dir, 'HAM10000_metadata.csv')
    df = pd.read_csv(csv_path)
    
    # Recursively find image paths in 'archive'
    imageid_path_dict = {os.path.splitext(f)[0]: os.path.join(root, f) 
                         for root, dirs, files in os.walk(data_dir) 
                         for f in files if f.endswith('.jpg')}
    
    df['path'] = df['image_id'].map(imageid_path_dict)
    df['label_idx'] = pd.Categorical(df['dx']).codes
    
    train_df, val_df = train_test_split(df, test_size=0.2, stratify=df['dx'], random_state=42)
    
    # Basic Augmentation
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_loader = DataLoader(HAM10000Dataset(train_df, train_transform), batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(HAM10000Dataset(val_df, val_transform), batch_size=batch_size, shuffle=False, num_workers=0)
    
    return train_loader, val_loader, len(df['dx'].unique())