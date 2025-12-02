# data_utils.py
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from data import CIFAR100Augmented, IndexedSubset, validation_normalisation


def get_datasets(data_dir, valid_size=0.2, random_state=42):

    full_train_raw = datasets.CIFAR100(root=data_dir,train=True,download=True,transform=transforms.ToTensor())
    labels = np.array(full_train_raw.targets)

    splitter = StratifiedShuffleSplit(n_splits=1,test_size=valid_size,random_state=random_state)
    train_idx, valid_idx = next(splitter.split(np.zeros(len(labels)), labels))

    train_raw = IndexedSubset(full_train_raw, train_idx)
    valid_raw = IndexedSubset(full_train_raw, valid_idx)
    test_raw  = datasets.CIFAR100(
        root=data_dir,
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    return train_raw, valid_raw, test_raw


def get_clf_loaders(train_raw, valid_raw, test_raw, batch_size):
    """
    DataLoaders :
    - train : augmentations + normalisation
    - valid et test : normalisation only
    """
    train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465],
                         [0.2023, 0.1994, 0.2010])
    ])


    valid_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465],
                         [0.2023, 0.1994, 0.2010])
])



    train_aug = CIFAR100Augmented(train_raw, transform=train_transform, out_pair=False)
    valid_aug = CIFAR100Augmented(valid_raw, transform=valid_transform, out_pair=False)
    test_set = CIFAR100Augmented(test_raw, transform=valid_transform, out_pair=False)

    train_loader = DataLoader(train_aug, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_aug, batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    return train_loader, valid_loader, test_loader
