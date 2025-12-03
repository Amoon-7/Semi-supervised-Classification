import torch
import torch.optim as optim
import torch.nn as nn
from tqdm import tqdm
import pandas as pd

class AutoEncoder(nn.Module):
    def __init__(self, latent_dim=128, projection_hidden = 512, num_classes=100):
        super(AutoEncoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # (32, 32, 32)
            nn.BatchNorm2d(32), 
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                           # (32, 16, 16)
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # (64, 16, 16)
            nn.BatchNorm2d(64),  
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                           # (64, 8, 8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1), # (128, 8, 8)
            nn.BatchNorm2d(128), 
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, latent_dim)
        )

        self.decoder = nn.Sequential(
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
        )

        self.classification_head = nn.Sequential(   
            nn.Linear(latent_dim, projection_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(projection_hidden, num_classes)  
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed
    
    def classify(self, x):
        latent = self.encoder(x)
        logits = self.classification_head(latent)
        return logits

def train_classifier(autoencoder, train_loader, valid_loader, epochs=20, lr=1e-3, device='cpu', freeze_encoder=True):
    autoencoder.to(device)
    history = {'train_loss': [], 'valid_loss': []}

    if freeze_encoder:
        for param in autoencoder.encoder.parameters():
            param.requires_grad = False
        for param in autoencoder.decoder.parameters():
            param.requires_grad = False
    
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, autoencoder.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        autoencoder.train()
        train_loss = 0.0
        correct_top1 = 0
        correct_top5 = 0
        total = 0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = autoencoder.classify(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
            # Top-1 accuracy
            _, predicted = torch.max(logits, 1)
            correct_top1 += (predicted == labels).sum().item()
            
            # Top-5 accuracy
            _, top5_pred = logits.topk(5, dim=1, largest=True, sorted=True)
            correct_top5 += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).sum().item()
            
            total += labels.size(0)

        train_loss /= len(train_loader.dataset)
        train_acc_top1 = 100 * correct_top1 / total
        train_acc_top5 = 100 * correct_top5 / total

        history['train_loss'].append(train_loss)
        # Validation
        autoencoder.eval()
        valid_loss = 0.0
        correct_top1 = 0
        correct_top5 = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(valid_loader, desc=f"Epoch {epoch+1}/{epochs} - Validation"):
                images, labels = images.to(device), labels.to(device)
                logits = autoencoder.classify(images)
                loss = criterion(logits, labels)
                
                valid_loss += loss.item() * images.size(0)
                
                # Top-1 accuracy
                _, predicted = torch.max(logits, 1)
                correct_top1 += (predicted == labels).sum().item()
                
                # Top-5 accuracy
                _, top5_pred = logits.topk(5, dim=1, largest=True, sorted=True)
                correct_top5 += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).sum().item()
                
                total += labels.size(0)

        valid_loss /= len(valid_loader.dataset)
        valid_acc_top1 = 100 * correct_top1 / total
        valid_acc_top5 = 100 * correct_top5 / total

        history['valid_loss'].append(valid_loss)

        print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Train Acc Top-1: {train_acc_top1:.2f}%, Train Acc Top-5: {train_acc_top5:.2f}%")
        print(f"                Valid Loss: {valid_loss:.4f}, Valid Acc Top-1: {valid_acc_top1:.2f}%, Valid Acc Top-5: {valid_acc_top5:.2f}%")

        pd.DataFrame(history).to_csv("ae_history_clf.csv", index=False)
    return history


def finetune_classifier(autoencoder, train_loader, valid_loader, epochs=20, lr=1e-4, device='cpu'):
    autoencoder.to(device)
    history = {'train_loss': [], 'valid_loss': []}

    # Dégeler l'encodeur (on garde le decoder gelé car non utilisé)
    for param in autoencoder.encoder.parameters():
        param.requires_grad = True
    for param in autoencoder.classification_head.parameters():
        param.requires_grad = True
    for param in autoencoder.decoder.parameters():
        param.requires_grad = False
    
    # Learning rate plus faible pour le fine-tuning
    optimizer = optim.Adam([
        {'params': autoencoder.encoder.parameters(), 'lr': lr},
        {'params': autoencoder.classification_head.parameters(), 'lr': lr * 10}  
    ])
    
    criterion = nn.CrossEntropyLoss()
    # scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) for the decay
    
    best_valid_acc = 0.0

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")
        autoencoder.train()
        train_loss = 0.0
        correct_top1 = 0
        correct_top5 = 0
        total = 0
        
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Fine-tuning"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            logits = autoencoder.classify(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
            # Top-1 accuracy
            _, predicted = torch.max(logits, 1)
            correct_top1 += (predicted == labels).sum().item()
            
            # Top-5 accuracy
            _, top5_pred = logits.topk(5, dim=1, largest=True, sorted=True)
            correct_top5 += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).sum().item()
            
            total += labels.size(0)

        train_loss /= len(train_loader.dataset)
        train_acc_top1 = 100 * correct_top1 / total
        train_acc_top5 = 100 * correct_top5 / total

        history['train_loss'].append(train_loss)
        # Validation
        autoencoder.eval()
        valid_loss = 0.0
        correct_top1 = 0
        correct_top5 = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(valid_loader, desc=f"Epoch {epoch+1}/{epochs} - Validation"):
                images, labels = images.to(device), labels.to(device)
                
                logits = autoencoder.classify(images)
                loss = criterion(logits, labels)
                
                valid_loss += loss.item() * images.size(0)
                
                # Top-1 accuracy
                _, predicted = torch.max(logits, 1)
                correct_top1 += (predicted == labels).sum().item()
                
                # Top-5 accuracy
                _, top5_pred = logits.topk(5, dim=1, largest=True, sorted=True)
                correct_top5 += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).sum().item()
                
                total += labels.size(0)

        valid_loss /= len(valid_loader.dataset)
        valid_acc_top1 = 100 * correct_top1 / total
        valid_acc_top5 = 100 * correct_top5 / total
        
        history['valid_loss'].append(valid_loss)

        # Step du scheduler
        # scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch+1}/{epochs}, LR: {current_lr:.6f}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc Top-1: {train_acc_top1:.2f}%, Train Acc Top-5: {train_acc_top5:.2f}%")
        print(f"Valid Loss: {valid_loss:.4f}, Valid Acc Top-1: {valid_acc_top1:.2f}%, Valid Acc Top-5: {valid_acc_top5:.2f}%")
        
        if valid_acc_top1 > best_valid_acc:
            best_valid_acc = valid_acc_top1
    
        pd.DataFrame(history).to_csv("ae_history_clf_tf.csv", index=False)
    return history