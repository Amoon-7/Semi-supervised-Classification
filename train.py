import torch
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from tqdm import tqdm
from data import CIFAR100Augmented, simclr_augmentation, validation_normalisation

def train_validation(model, X_train, X_valid, batch_size=32, epochs=20,
                     criterion=None, optimizer=None, metric=None, device=None, verbose=False):
    """
    Train and validate a Pytorch model given a dataset split.

    Parameters
    ----------
    model_class : torch.nn.Module class
        The model class to instantiate for each fold (not an instance).
    X_train : torch.Tensor
        Input features of the training set
    X_valid : torch.Tensor
        Input features of the validation set
    batch_size : int
        Batch size for DataLoader.
    epochs : int
        Number of training epochs per fold.
    criterion : callable
        Loss function.
    optimizer : torch.optim.Optimizer
        Optimizer instance.
    metric : callable
        Metric function.
    device : str or torch.device
        Device ('cuda' or 'cpu').
    verbose : bool
        Print progress for each fold.

    Returns
    -------
    dict
        A dictionary with lists of loss histories.
    """

    model.to(device)
    X_train = X_train.to(device)
    X_valid = X_valid.to(device)

    # Change for the Dataset with data augmentation
    train_loader = DataLoader(
        CIFAR100Augmented(X_train, transform=simclr_augmentation), 
        batch_size=batch_size, shuffle=True
    )
    valid_loader = DataLoader(
        CIFAR100Augmented(X_valid, transform=validation_normalisation), 
        batch_size=batch_size, shuffle=False
    )

    history = {'train_loss': [], 'valid_loss': [], 'train_score': [], 'valid_score': []}

    for epoch in range(epochs):
        # ---------- Training ----------
        model.train()
        train_loss = 0.0
        train_score = 0.0

        for X1_batch, X2_batch, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            optimizer.zero_grad()
            preds_X1 = model(X1_batch)
            preds_X2 = model(X2_batch)

            loss = criterion(preds_X1, preds_X2)  # change prototype (?)
            score = metric(preds_X1, preds_X2)    # change prototype (?)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_score += score.item()

        # ---------- Validation ----------
        model.eval()
        valid_loss = 0.0
        valid_score = 0.0
        with torch.no_grad():
            for X1_batch, X2_batch, _ in valid_loader:
                preds_X1 = model(X1_batch)
                preds_X2 = model(X2_batch)

                loss = criterion(preds_X1, preds_X2)  # change prototype (?)
                score = metric(preds_X1, preds_X2)    # change prototype (?)

                valid_loss += loss.item()
                valid_score += score.item()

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