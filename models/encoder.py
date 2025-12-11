# models/encoder.py
import torch.nn as nn
from torchvision import models


class BaseEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.resnet18(weights=None)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.model.maxpool = nn.Identity()
        self.latent_dim = self.model.fc.in_features
        self.model.fc = nn.Identity()  # output dim = 512

    def get_latent_dim(self):
        return self.latent_dim

    def forward(self, x):
        return self.model(x)
