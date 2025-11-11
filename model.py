import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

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


    def loss(self,zi, zj, temperature=0.5):

      zi = F.normalize(zi, dim=1)
      zj = F.normalize(zj, dim=1)
      N = zi.shape[0]

      z = torch.cat([zi, zj], dim=0)                  # (2N, d)
      cos_sim = (z @ z.t()) / temperature                 # (2N, 2N)
      print(f"cos sim {cos_sim}")
      diag = torch.eye(2*N, device=z.device, dtype=torch.bool)
      sim_without_diagonal = cos_sim.masked_fill(diag, -1e9)        # enlève diag

      exp_sim = torch.exp(sim_without_diagonal)                # softmax denominateur
      denom = exp_sim.sum(dim=1)                      # (2N,)
      positive_indexes = diag.roll(shifts=N, dims=0).bool()
      print(positive_indexes)
      positive = exp_sim[positive_indexes]             # (2N,)
      # positive_sim = torch.sum(zi * zj, dim=1) # Ou F.cosine_similarity(zi, zj, dim=1)
      # positive = torch.exp(positive_sim / temperature)
      # positive = torch.cat([positive, positive], dim=0) # Dupliquer pour correspondre à la taille 2N
      loss = -torch.log(positive / denom).mean()

      return loss



