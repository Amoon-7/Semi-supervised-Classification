# models/classifier.py
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from .encoder import BaseEncoder
class TrainableModel(nn.Module):
    def train_and_validate(self, *args, **kwargs):
        raise NotImplementedError

class BaseClassifier(TrainableModel):
    def __init__(self, encoder: BaseEncoder, hidden_dims=(512, 256), n_classes=100, freeze_encoder=True):
        super().__init__()
        self.encoder = encoder
        latent_dim = self.encoder.get_latent_dim()
        dims = [latent_dim, *hidden_dims, n_classes]
        linear_layers = [nn.Linear(dims[0], dims[1])]
        for i in range(1, len(dims)-1):
            linear_layers.append(nn.ReLU())
            linear_layers.append(nn.Linear(dims[i], dims[i+1]))
        self.classification_head = nn.Sequential(*linear_layers) 

        if freeze_encoder:
            self.freeze_encoder()

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.eval()

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True
        self.encoder.train()

    def forward(self, x):
        h = self.encoder(x)
        return self.classification_head(h)

    def train_and_validate(self, train_loader, valid_loader, epochs=20, lr=1e-3, patience=10, min_delta=0.0, device=None, verbose=False):
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        history = {'train_loss':[],'train_score':[],'train_top5':[],'valid_loss':[],'valid_score':[],'valid_top5':[] }

        best_valid_loss = float("inf")
        best_state_dict = None
        patience_counter = 0

        for epoch in range(epochs):
            self.train()
            train_loss = 0.0
            train_score = 0.0
            train_top5 = 0.0
            for X_batch, y_batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad()
                preds_X = self(X_batch)
                best_class = torch.argmax(preds_X, dim=1)
                _, top5 = preds_X.topk(5, dim=1)       
                score = (best_class == y_batch).float().mean()
                top5 = (top5 == y_batch.unsqueeze(1)).any(dim=1).float().mean()
                loss = F.cross_entropy(preds_X, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * X_batch.size(0)
                train_score += score.item() * X_batch.size(0)
                train_top5 += top5.item() * X_batch.size(0)

            train_loss /= len(train_loader.dataset)
            train_score /= len(train_loader.dataset)
            train_top5 /= len(train_loader.dataset)

            self.eval()
            valid_loss = 0.0
            valid_score = 0.0
            valid_top5 = 0.0
            with torch.no_grad():
                for X_batch, y_batch in valid_loader:
                    X_batch = X_batch.to(device)
                    y_batch = y_batch.to(device)
                    optimizer.zero_grad()
                    preds_X = self(X_batch)
                    best_class = torch.argmax(preds_X, dim=1)
                    _, top5 = preds_X.topk(5, dim=1)       
                    score = (best_class == y_batch).float().mean()
                    top5 = (top5 == y_batch.unsqueeze(1)).any(dim=1).float().mean()
                    loss = F.cross_entropy(preds_X, y_batch)

                    valid_loss += loss.item() * X_batch.size(0)
                    valid_score += score.item() * X_batch.size(0)
                    valid_top5 += top5.item() * X_batch.size(0)

            valid_loss /= len(valid_loader.dataset)
            valid_score /= len(valid_loader.dataset)
            valid_top5 /= len(valid_loader.dataset)

            history['train_loss'].append(train_loss)
            history['train_score'].append(train_score)
            history['train_top5'].append(train_top5)
            history['valid_loss'].append(valid_loss)
            history['valid_score'].append(valid_score)
            history['valid_top5'].append(valid_top5)

            if verbose:
                print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.3f} | Train Acc: {train_score:.3f} | Train Top5: {train_top5:.3f} | "
                      f"Valid Loss: {valid_loss:.3f} | Valid Acc: {valid_score:.3f} | Valid Top5: {valid_top5:.3f} | Patience: {patience_counter}/{patience}")
            # early stopping
            if valid_loss + min_delta < best_valid_loss:
                best_valid_loss = valid_loss
                best_state_dict = copy.deepcopy(self.state_dict())
                patience_counter = 0
                if verbose:
                    print(f"New best valid_loss = {best_valid_loss:.4f} ")
            else:
                patience_counter += 1
                if verbose:
                    print(f"No improvement ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    if verbose:
                        print("Early stopping triggered")
                    break

        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)
            if verbose:
                print("Loaded best model")

        return history
    