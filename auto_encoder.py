# Working on the auto encoder
import os, random, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models, utils
import matplotlib.pyplot as plt
from tqdm.notebook import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader


class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=128):
        super(AutoEncoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # (32, 32, 32)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                           # (32, 16, 16)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # (64, 16, 16)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                           # (64, 8, 8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # (128, 8, 8)
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, latent_dim)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8),
            nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # (64, 16, 16)
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # (32, 32, 32)
            nn.ReLU(),

            nn.ConvTranspose2d(32, 3, kernel_size=3, padding=1),  # (3, 32, 32)
            nn.Sigmoid()
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    



data_dir = "./data"
train_raw = datasets.CIFAR100(root=data_dir, train=True, download=True)
test_raw  = datasets.CIFAR100(root=data_dir, train=False, download=True)

print("Train size:", len(train_raw), " Test size:", len(test_raw))




# dataset and dataloader
class CIFAR100AutoEncoderDataset(Dataset):
    def __init__(self, data_set, transform=None):
        self.data = data_set.data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img = self.data[index]
        img = Image.fromarray(img)
        
        if self.transform:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        
        return img, img  # return input and target as the same image for autoencoder
    
# Data augmentation and normalization for training
autoencoder_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
])
# Création des datasets séparés
train_dataset_ae = CIFAR100AutoEncoderDataset(train_raw, transform=autoencoder_transform)
valid_dataset_ae = CIFAR100AutoEncoderDataset(test_raw, transform=autoencoder_transform)
# DataLoaders
train_loader_ae = DataLoader(train_dataset_ae, batch_size=64, shuffle=True)
valid_loader_ae = DataLoader(valid_dataset_ae, batch_size=64, shuffle=False)

# training loop and other functions would go here

def train_valid_encoder(autoencoder, train_loader, valid_loader, epochs=20, lr=1e-3, device='cpu'):
    autoencoder.to(device)
    optimizer = optim.Adam(autoencoder.parameters(), lr=lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        autoencoder.train()
        train_loss = 0.0
        for images, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training"):
            images = images.to(device)
            optimizer.zero_grad()
            outputs = autoencoder(images)
            loss = criterion(outputs, images)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)

        autoencoder.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for images, _ in tqdm(valid_loader, desc=f"Epoch {epoch+1}/{epochs} - Validation"):
                images = images.to(device)
                outputs = autoencoder(images)
                loss = criterion(outputs, images)
                valid_loss += loss.item() * images.size(0)

        valid_loss /= len(valid_loader.dataset)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}")



if __name__ == "__main__":
    latent_dim = 128
    autoencoder = AutoEncoder(latent_dim=latent_dim)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_valid_encoder(autoencoder, train_loader_ae, valid_loader_ae, epochs=20, lr=1e-3, device=device)