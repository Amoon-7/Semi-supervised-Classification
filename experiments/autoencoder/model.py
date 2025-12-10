# Working on the auto encoder
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from base_models import BaseEncoder, DecoderResNet18, TrainableModel

class AutoEncoder(TrainableModel):
    def __init__(self):
        super(AutoEncoder, self).__init__()

        # Encoder
        self.encoder = BaseEncoder()
        latent_dim = self.encoder.get_latent_dim()

        # TODO: Replace with reverse ResNet18
        """self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128 * 8 * 8),
            nn.ReLU(),
            nn.Unflatten(1, (128, 8, 8)),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # (64, 16, 16)
            nn.BatchNorm2d(64),  
            nn.ReLU(),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # (32, 32, 32)
            nn.BatchNorm2d(32), 
            nn.ReLU(),

            nn.ConvTranspose2d(32, 3, kernel_size=3, padding=1),  # (3, 32, 32)
        )"""
        self.decoder = DecoderResNet18(latent_dim)


    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed

    def train_and_validate(self, train_loader, valid_loader, epochs=20, lr=1e-3, device='cpu',patience=5,min_delta=0.0,verbose=False):
        self.to(device)
        optimizer = optim.Adam(self.parameters(), lr=lr)
        criterion = nn.MSELoss()

        history = {"train_loss": [], "valid_loss": []}

        for epoch in range(epochs):
            print(f"Epoch {epoch+1}/{epochs}")
            self.train()
            train_loss = 0.0
            for img1, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training"):
                img1 = img1.to(device)
                optimizer.zero_grad()
                
                outputs = self(img1)
                loss = criterion(outputs, img1)
                
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * img1.size(0)

            train_loss /= len(train_loader.dataset)

            self.eval()
            valid_loss = 0.0
            with torch.no_grad():
                for images, labels in tqdm(valid_loader, desc=f"Epoch {epoch+1}/{epochs} - Validation"):
                    images = images.to(device)
                    outputs = self(images)
                    loss = criterion(outputs, images)
                    valid_loss += loss.item() * images.size(0)

            valid_loss /= len(valid_loader.dataset)

            history["train_loss"].append(train_loss)
            history["valid_loss"].append(valid_loss)

            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}")

        return history