import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from data import CIFAR100Augmented, simclr_augmentation, validation_normalisation

class SimCLRModel(nn.Module):
    def __init__(self, projection_dim: int = 128, projection_hidden = 512):
        super().__init__()
        model = models.resnet18(weights=None)

        # Pour CIFAR (32x32)  (a modifier pour d'autre dataset !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!) :  
        model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity() ## pour images (32,32) pas besoin  du pool

        # Enlever la classification layer
        in_fc_dim = model.fc.in_features ##correspond a la dimension de h
        model.fc = nn.Identity() #--> retourne vecteur 512 

        self.encoder = model
        self.projection_head = nn.Sequential(   
            nn.Linear(in_fc_dim, projection_hidden), #premiere couche 
            nn.ReLU(inplace=True),
            nn.Linear(projection_hidden, projection_dim), # projection_dim dimension de z
        )

    def encode(self, x: torch.Tensor):
        """ retourne h=f(x)"""
        return self.encoder(x)

    def forward(self, x: torch.Tensor):
        """
       retourne z
        """
        h = self.encoder(x)
        z = self.projection_head(h)
        return z

    def NXEntloss(self, zi, zj, temperature=0.5):
        """ NT-Xent Loss for SimCLR """
        zi = F.normalize(zi, dim=1)
        zj = F.normalize(zj, dim=1)
        N = zi.shape[0]

        z = torch.cat([zi, zj], dim=0)                  # (2N, d)
        cos_sim = (z @ z.t()) / temperature             # (2N, 2N)
        diag = torch.eye(2*N, device=z.device, dtype=torch.bool)
        sim_without_diagonal = cos_sim.masked_fill(diag, -1e9)   # enlève diag

        exp_sim = torch.exp(sim_without_diagonal)       # softmax denominateur
        denom = exp_sim.sum(dim=1)                      # (2N,)
        positive_indexes = diag.roll(shifts=N, dims=0).bool()
        positive = exp_sim[positive_indexes]            # (2N,)

        # positive_sim = torch.sum(zi * zj, dim=1)      # Ou F.cosine_similarity(zi, zj, dim=1)
        # positive = torch.exp(positive_sim / temperature)
        # positive = torch.cat([positive, positive], dim=0) # Dupliquer pour correspondre à la taille 2N

        loss = -torch.log(positive / denom).mean()

        return loss
    
    def cossine_similarity(self, z1, z2):
        """ Métrique de similarité entre deux batchs de projections """
        cos_sim = F.cosine_similarity(z1, z2)
        return cos_sim.mean()

    def train_and_validate(self, train_loader, valid_loader, epochs=20, optimizer=None, device=None, verbose=False):
        self.to(device)

        history = {'train_loss': [], 'valid_loss': [], 'train_score': [], 'valid_score': []}

        for epoch in range(epochs):
            # ---------- Training ----------
            self.train()
            train_loss = 0.0
            train_score = 0.0

            for X1_batch, X2_batch, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
                X1_batch = X1_batch.to(device)
                X2_batch = X2_batch.to(device)

                optimizer.zero_grad()
                preds_X1 = self(X1_batch)
                preds_X2 = self(X2_batch)

                loss = self.NXEntloss(preds_X1, preds_X2)
                score = self.cossine_similarity(preds_X1, preds_X2)

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * X1_batch.size(0)
                train_score += score.item() * X1_batch.size(0)

            train_loss /= len(train_loader.dataset)
            train_score /= len(train_loader.dataset)

            # ---------- Validation ----------
            self.eval()
            valid_loss = 0.0
            valid_score = 0.0
            with torch.no_grad():
                for X1_batch, X2_batch, _ in valid_loader:
                    X1_batch = X1_batch.to(device)
                    X2_batch = X2_batch.to(device)

                    preds_X1 = self(X1_batch)
                    preds_X2 = self(X2_batch)

                    loss = self.NXEntloss(preds_X1, preds_X2)
                    score = self.cossine_similarity(preds_X1, preds_X2)

                    valid_loss += loss.item() * X1_batch.size(0)
                    valid_score += score.item() * X1_batch.size(0)

            valid_loss /= len(valid_loader.dataset)
            valid_score /= len(valid_loader.dataset)

            # ---------- Logging ----------
            history['train_loss'].append(train_loss)
            history['train_score'].append(train_score)
            history['valid_loss'].append(valid_loss)
            history['valid_score'].append(valid_score)

            if verbose:
                print(f"Epoch {epoch+1:03}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} | Train Score: {train_score:.4f} | "
                    f"Valid Loss: {valid_loss:.4f} | Valid Score: {valid_score:.4f}")

        return history


class SimCLRClassification(nn.Module):
    def __init__(self, SimCLR: SimCLRModel, input_shape=(1,3,32,32), hidden_dims=(512, 256), n_classes=100, freeze_simclr=True):
        super().__init__()
        self.encoder = SimCLR.encoder
        
        dummy_input = torch.randn(input_shape)
        latent_dim = self.encoder(dummy_input).size(1)

        dims = [latent_dim, *hidden_dims, n_classes]
        linear_layers = [nn.Linear(dims[0], dims[1])]
        for i in range(1, len(dims)-1):
            linear_layers.append(nn.ReLU())
            linear_layers.append(nn.Linear(dims[i], dims[i+1]))

        self.classification_head = nn.Sequential(
            *linear_layers
        )

        if freeze_simclr:
            self.freeze_simclr()

    def freeze_simclr(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def unfreeze_simclr(self):
        for p in self.encoder.parameters():
            p.requires_grad = True
        self.encoder.train()

    def forward(self, x):
        h = self.encoder(x)
        return self.classification_head(h)
    
    def train_and_validate(self, train_loader, valid_loader, epochs=20, optimizer=None, device=None, verbose=False):
        self.to(device)

        history = {'train_loss': [], 'valid_loss': [], 'train_score': [], 'valid_score': []}

        for epoch in range(epochs):
            # ---------- Training ----------
            train_loss = 0.0
            train_score = 0.0

            for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)

                optimizer.zero_grad()
                preds_X = self(X_batch)

                loss = F.cross_entropy(preds_X, y_batch)
                _, top5 = preds_X.topk(5, dim=1)       
                score = (top5 == y_batch.unsqueeze(1)).any(dim=1).float().mean()

                loss.backward()
                optimizer.step()

                train_loss += loss.item() * X_batch.size(0)
                train_score += score.item() * X_batch.size(0)

            train_loss /= len(train_loader.dataset)
            train_score /= len(train_loader.dataset)

            # ---------- Validation ----------
            valid_loss = 0.0
            valid_score = 0.0
            with torch.no_grad():
                for X_batch, y_batch in valid_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)

                    optimizer.zero_grad()
                    preds_X = self(X_batch)

                    loss = F.cross_entropy(preds_X, y_batch)
                    _, top5 = preds_X.topk(5, dim=1)       
                    score = (top5 == y_batch.unsqueeze(1)).any(dim=1).float().mean()

                    valid_loss += loss.item() * X_batch.size(0)
                    valid_score += score.item() * X_batch.size(0)

            valid_loss /= len(valid_loader.dataset)
            valid_score /= len(valid_loader.dataset)

            # ---------- Logging ----------
            history['train_loss'].append(train_loss)
            history['train_score'].append(train_score)
            history['valid_loss'].append(valid_loss)
            history['valid_score'].append(valid_score)

            if verbose:
                print(f"Epoch {epoch+1:03}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} | Train Score: {train_score:.4f} | "
                    f"Valid Loss: {valid_loss:.4f} | Valid Score: {valid_score:.4f}")

        return history