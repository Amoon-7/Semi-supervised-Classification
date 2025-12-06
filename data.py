import numpy as np
import torch
from torchvision import transforms
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision.datasets import CIFAR10, CIFAR100
from torch.utils.data import DataLoader
from typing import Union, Type

# Dataset
class CIFARAugmented(Dataset):
    def __init__(self, data_set, transform=None, out_pair=True, label_percentage=1.0, random_state=42):
        self.data = data_set.data
        self.labels = np.array(data_set.targets)
        if label_percentage >= 1.0 - 1e-6:
            remove_idx = np.array([], dtype=int)
        elif label_percentage <= 0.0 + 1e-6:
            remove_idx = np.arange(len(self.labels))
        else:
            splitter = StratifiedShuffleSplit(
                n_splits=1,
                train_size=label_percentage,
                random_state=random_state,
            )
            _, remove_idx = next(splitter.split(np.zeros(len(self.labels)), self.labels))
        self.labels[remove_idx] = -1

        self.transform = transform
        self.out_pair = out_pair

        if out_pair:
            # return everything (supervised + unsupervised)
            self.valid_indices = np.arange(len(self.data))
        else:
            # only return samples where the label is not -1
            self.valid_indices = np.where(self.labels != -1)[0]

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        # map loader index to actual dataset index
        index = self.valid_indices[idx]

        img = Image.fromarray(self.data[index])
        label = self.labels[index]

        if self.out_pair and self.transform:
            img1 = self.transform(img)
            img2 = self.transform(img)
            return img1, img2, label
        else:
            if self.transform:
                img = self.transform(img)
            else:
                img = transforms.ToTensor()(img)
            return img, label


CIFAR10_NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                         std=[0.2470, 0.2435, 0.2616])
])

CIFAR100_NORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                        std=[0.2675, 0.2565, 0.2761])
])

Clip = lambda a, b: transforms.Lambda(lambda x: torch.clamp(x, a, b))

CIFAR10_INV = transforms.Compose([
    transforms.Normalize(
        mean=[-0.4914/0.2470, -0.4822/0.2435, -0.4465/0.2616],
        std=[1/0.2470, 1/0.2435, 1/0.2616]
    ),
    Clip(0.0, 1.0)
])

CIFAR100_INV = transforms.Compose([
    transforms.Normalize(
        mean=[-0.5071/0.2675, -0.4867/0.2565, -0.4408/0.2761],
        std=[1/0.2675, 1/0.2565, 1/0.2761]
    ),
    Clip(0.0, 1.0)
])
# the mean and std values are found here: https://gist.github.com/weiaicunzai/e623931921efefd4c331622c344d8151

SIMCLR_AUG = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),  
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.4, contrast=0.4, 
                              saturation=0.4, hue=0.1)
    ], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.5),
])

SIMCLR_AUG_CROP_COLOR = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),  
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.4, contrast=0.4, 
                              saturation=0.4, hue=0.1)
    ], p=0.8),
    transforms.RandomGrayscale(p=0.2)
])

SIMCLR_AUG_CROP = transforms.Compose([
    transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),  
    transforms.RandomHorizontalFlip(p=0.5)
])

SIMCLR_AUG_COLOR = transforms.Compose([
    transforms.RandomApply([
        transforms.ColorJitter(brightness=0.4, contrast=0.4, 
                              saturation=0.4, hue=0.1)
    ], p=0.8),
    transforms.RandomGrayscale(p=0.2)
])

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

class DataloaderGetter():
    def __init__(self, dataset: Type[Union[CIFAR10, CIFAR100]], data_dir, valid_size=0.2, random_state=42):
        self.dataset = dataset
        full_train_raw = dataset(root=data_dir, train=True, download=True, transform=transforms.ToTensor())
    
        labels = np.array(full_train_raw.targets)
        splitter = StratifiedShuffleSplit(n_splits=1,test_size=valid_size,random_state=random_state)
        train_idx, valid_idx = next(splitter.split(np.zeros(len(labels)), labels))

        self.train_raw = IndexedSubset(full_train_raw, train_idx)
        self.valid_raw = IndexedSubset(full_train_raw, valid_idx)
        self.test_raw  = dataset(root=data_dir, train=False, download=True, transform=transforms.ToTensor())

    def _get_loaders(self, ts, ops, bs, lp=1.0):
        train_aug = CIFARAugmented(self.train_raw, transform=ts[0], out_pair=ops[0], label_percentage=lp)
        valid_aug = CIFARAugmented(self.valid_raw, transform=ts[1], out_pair=ops[1], label_percentage=lp)
        test_set  = CIFARAugmented(self.test_raw, transform=ts[2], out_pair=ops[2], label_percentage=lp)

        train = DataLoader(train_aug, batch_size=bs, shuffle=True)
        valid = DataLoader(valid_aug, batch_size=bs, shuffle=False)
        test = DataLoader(test_set, batch_size=bs, shuffle=False)

        return train, valid, test

    def get_simclr_loaders(self, batch_size, augmentation=SIMCLR_AUG, label_percentage=1.0):
        normalization = CIFAR10_NORM if self.dataset is CIFAR10 else CIFAR100_NORM
        transform = transforms.Compose([augmentation, normalization])
        return self._get_loaders(
            [transform,transform,transform], 
            [True,True,True], 
            batch_size, 
            label_percentage
        )

    def get_autoencoder_loaders(self, batch_size, label_percentage):
        normalization = CIFAR10_NORM if self.dataset is CIFAR10 else CIFAR100_NORM
        return self._get_loaders(
            [normalization, normalization, normalization],
            [False, False, False],
            batch_size,
            label_percentage
        )

    def get_clf_loaders(self, batch_size, label_percentage=1.0):
        """
        DataLoaders :
        - train : augmentations + normalisation
        - valid et test : normalisation only
        """
        normalization = CIFAR10_NORM if self.dataset is CIFAR10 else CIFAR100_NORM
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            normalization
        ])
        return self._get_loaders(
            [train_transform,normalization,normalization], 
            [False,False,False], 
            batch_size, 
            label_percentage
        )

# Plotting
def show_augmentation(dataset_type: Type[Union[CIFAR10, CIFAR100]], dataset, indices=[0,1,2,3]):
    
    inverse_transform = CIFAR10_INV if dataset_type is CIFAR10 else CIFAR100_INV

    fig, axs = plt.subplots(len(indices), 3, figsize=(9, 3*len(indices)))

    for row in indices:
        original_img = dataset.data[row]  
        
        img1, img2, label = dataset[row]
        
        img1 = inverse_transform(img1)
        img2 = inverse_transform(img2)
        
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