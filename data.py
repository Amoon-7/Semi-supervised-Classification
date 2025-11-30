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

# Dataset

class CIFAR100Augmented(Dataset):
    def __init__(self, data_set, transform=None, out_pair=True):
        self.data = data_set.data
        self.labels = data_set.targets
        # data augmentation:
        self.transform = transform
        self.out_pair = out_pair

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        img = self.data[index]
        img = Image.fromarray(img)
        
        # applying data augmentation
        #image = torch.tensor(image, dtype=torch.float32).permute(2,0,1)  # [C,H,W]
        
        if self.out_pair and self.transform:
            # Create two different augmented views for SimCLR
            img1 = self.transform(img)
            img2 = self.transform(img)
            label = self.labels[index]
            return img1, img2, label
        else:
            # We do normalisation on validation 
            if self.transform:
                img = self.transform(img)
            else:
                img = transforms.ToTensor()(img)
            label = self.labels[index]
            return img, label

simclr_augmentation = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),  
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.4, contrast=0.4, 
                              saturation=0.4, hue=0.1)
    ], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],  # CIFAR100 stats
                        std=[0.2675, 0.2565, 0.2761])
])

validation_normalisation = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                        std=[0.2675, 0.2565, 0.2761])
])
# the mean and std values are found here: https://gist.github.com/weiaicunzai/e623931921efefd4c331622c344d8151

class IndexedSubset(Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

        # Preserve interface
        if hasattr(dataset, "data"):
            self.data = dataset.data[indices]
        if hasattr(dataset, "targets"):
            self.targets = [dataset.targets[i] for i in indices]

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        return self.dataset[real_idx]

    def __len__(self):
        return len(self.indices)

# Plotting
def show_augmentation(dataset, indices=[0, 1, 2, 3]):
    
    mean = torch.tensor([0.5071, 0.4867, 0.4408]).view(3, 1, 1)
    std = torch.tensor([0.2675, 0.2565, 0.2761]).view(3, 1, 1)
    
    fig, axs = plt.subplots(len(indices), 3, figsize=(9, 3*len(indices)))
    
    for row in indices:
        original_img = dataset.data[row]  
        
        img1, img2, label = dataset[row]
        
        # claude told me it's better to do this haha
        img1 = torch.clamp(img1 * std + mean, 0, 1)
        img2 = torch.clamp(img2 * std + mean, 0, 1)
        
        axs[row, 0].imshow(original_img)
        axs[row, 0].set_title(f'Original - Label: {label}')
        axs[row, 0].axis('off')
        
        axs[row, 1].imshow(np.transpose(img1.numpy(), (1, 2, 0)))
        axs[row, 1].set_title('Augmented View 1')
        axs[row, 1].axis('off')
        
        axs[row, 2].imshow(np.transpose(img2.numpy(), (1, 2, 0)))
        axs[row, 2].set_title('Augmented View 2')
        axs[row, 2].axis('off')
    
    plt.suptitle('Original vs Augmented Pairs', fontsize=16, y=1.00)
    plt.tight_layout()
    plt.show()