import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from base_models import BaseEncoder, TrainableModel

class SimCLR(TrainableModel):
    def __init__(self, projection_dim: int = 128, projection_hidden = 512):
        super().__init__()
        self.encoder = BaseEncoder()
        latent_dimension = self.encoder.get_latent_dim()
        self.projection_head = nn.Sequential(   
            nn.Linear(latent_dimension, projection_hidden), #premiere couche 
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

    def train_and_validate(self,train_loader,valid_loader,epochs= 20,lr = 1e-3,
        patience: int = 10,min_delta= 0.0,device=None,verbose: bool = False  ):
        self.to(device)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        history = {'train_loss': [], 'valid_loss': [], 'train_score': [], 'valid_score': []}
        best_valid_loss = float("inf")
        best_state_dict = None
        patience_counter = 0

        for epoch in range(epochs):
            # Training 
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

            # Validation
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

            # Logging
            history['train_loss'].append(train_loss)
            history['train_score'].append(train_score)
            history['valid_loss'].append(valid_loss)
            history['valid_score'].append(valid_score)

            if verbose:
                print(f"Epoch {epoch+1:03}/{epochs} | "
                    f"Train Loss: {train_loss:.4f} | Train Score (cos_sim): {train_score:.4f} | "
                    f"Valid Loss: {valid_loss:.4f} | Valid Score (cos_sim): {valid_score:.4f} |"
                    f"Patience: {patience_counter}/{patience}")
            # Early stopping
            if valid_loss + min_delta < best_valid_loss:
                best_valid_loss = valid_loss
                best_state_dict = {k: v.clone() for k, v in self.state_dict().items()}
                patience_counter = 0
                if verbose:
                    print(f"New best valid_loss = {best_valid_loss:.4f}, saving best weights")
            else:
                patience_counter += 1
                if verbose:
                    print(f"No improvement ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    if verbose:
                        print("Early stopping triggered")
                    break
        # Load best model
        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)
            if verbose:
                print("Loaded best model (smallest valid_loss).")

        return history