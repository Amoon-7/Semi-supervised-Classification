import os, json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import argparse

from model import SimCLRModel, SimCLRClassification

from data import CIFAR100Augmented, IndexedSubset, simclr_augmentation, validation_normalisation

def get_datasets(args, valid_size=0.2):
    full_train_raw = datasets.CIFAR100(root=args.data_dir, train=True, download=True, transform=transforms.ToTensor())
    labels = np.array(full_train_raw.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=valid_size, random_state=42)
    train_idx, valid_idx = next(splitter.split(np.zeros(len(labels)), labels))

    train_raw = IndexedSubset(full_train_raw, train_idx)
    valid_raw = IndexedSubset(full_train_raw, valid_idx)
    test_raw  = datasets.CIFAR100(root=args.data_dir, train=False, download=True, transform=transforms.ToTensor())

    return train_raw, valid_raw, test_raw

def get_simclr_loaders(args, train_raw, valid_raw, test_raw):
    train_aug = CIFAR100Augmented(train_raw, transform=simclr_augmentation, out_pair=True)
    valid_aug = CIFAR100Augmented(valid_raw, transform=simclr_augmentation, out_pair=True)
    test_set  = CIFAR100Augmented(test_raw, transform=simclr_augmentation, out_pair=True)

    train = DataLoader(train_aug, batch_size=args.batch_size, shuffle=True)
    valid = DataLoader(valid_aug, batch_size=args.batch_size, shuffle=False)
    test = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    return train, valid, test

def get_clf_loaders(args, train_raw, valid_raw, test_raw):
    train_aug = CIFAR100Augmented(train_raw, transform=validation_normalisation, out_pair=False)
    valid_aug = CIFAR100Augmented(valid_raw, transform=validation_normalisation, out_pair=False)
    test_set  = CIFAR100Augmented(test_raw, transform=validation_normalisation, out_pair=False)

    train = DataLoader(train_aug, batch_size=args.batch_size, shuffle=True)
    valid = DataLoader(valid_aug, batch_size=args.batch_size, shuffle=False)
    test = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    return train, valid, test

def train_model(args, model, name, train_loader, valid_loader, device, epochs, lr):
    model_file = f"{name}_model_{args.h_dim}h{args.z_dim}z.pth"
    history_file = f"{name}_history_{args.h_dim}h{args.z_dim}z.csv"

    model_path = os.path.join(args.model_dir, model_file)
    history_path = os.path.join(args.model_dir, history_file)

    if os.path.exists(model_path) and not args.ignore_cache:
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = pd.read_csv(history_path).to_dict('list')
        print(f"{name} weights loaded from", model_path)
        print(f"{name} history loaded from", history_path)
    else:
        print("Starting training from scratch.")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        history = model.train_and_validate(train_loader, valid_loader, epochs=epochs, optimizer=optimizer, device=device, verbose=True)
        
        # Save the trained model
        if not os.path.exists(args.model_dir):
            os.makedirs(args.model_dir)
        torch.save(model.state_dict(), model_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"{name} weights saved to", model_path)
        print(f"{name} history saved to", history_path)

    return history

def plot_history(history, savepath):
    fig, axs = plt.subplots(1,2 , figsize=(16, 5))
    axs[0].plot(history['train_loss'], label='Train Loss')
    axs[0].plot(history['valid_loss'], label='Validation Loss')
    axs[0].legend()
    axs[1].plot(history['train_score'], label='Train score')
    axs[1].plot(history['valid_score'], label='Validation score')
    axs[1].legend()
    plt.tight_layout()
    plt.savefig(savepath)
    print(f"{savepath} saved")
    # plt.show()

def plot_cossim(simclr, X, X_aug, savepath):
    with torch.no_grad():
        z0, z1 = simclr(X), simclr(X_aug)
        z0, z1 = F.normalize(z0), F.normalize(z1)
        cos_sim = z0 @ z1.T

        plt.figure(figsize=(12, 12))
        im = plt.imshow(cos_sim.cpu(), cmap='viridis', vmin=-1, vmax=1)

        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title("Cosine Similarity Matrix of Test Set Embeddings")
        plt.tight_layout()
        plt.savefig(savepath)
        print(f"{savepath} saved")

def save_accuracies(classifier, name, test_clf, device, savepath):
    classifier.eval()
    classifier.to(device)

    accuracy = 0
    top5_accuracy = 0
    
    with torch.no_grad():
        for X, y in test_clf:
            X, y = X.to(device), y.to(device)
            preds = classifier(X)
            best_class = torch.argmax(preds, dim=1)
            _, top5 = preds.topk(5, dim=1)
            accuracy += (best_class == y).float().sum().item()
            top5_accuracy += (top5 == y.unsqueeze(1)).any(dim=1).float().sum().item()
    
    accuracy = accuracy / len(test_clf.dataset)
    top5_accuracy = top5_accuracy / len(test_clf.dataset)

    pd.DataFrame.from_dict({
        "name": [name],
        "accuracy": [accuracy],
        "top5_acc": [top5_accuracy]
    }).to_csv(savepath, mode='a', header=not os.path.exists(savepath), index=False)

    print(f"Accuracies saved at {savepath}: acc = {accuracy}, top5 = {top5_accuracy}")

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    print(f"Using device {device}")

    simclr = SimCLRModel(projection_dim=args.z_dim, projection_hidden=args.h_dim)
    print(f"Model created with h_dim = {args.h_dim} and z_dim = {args.z_dim}")

    train_raw, valid_raw, test_raw = get_datasets(args, valid_size=0.2)
    train_simclr, valid_simclr, test_simclr = get_simclr_loaders(args, train_raw, valid_raw, test_raw)
    train_clf, valid_clf, test_clf = get_clf_loaders(args, train_raw, valid_raw, test_raw)

    # SimCLR training
    simclr_history = train_model(args, simclr, "simclr", train_simclr, valid_simclr, device, 40, 1e-3)
    plot_history(simclr_history, os.path.join(args.plot_path, "simclr_history.svg"))

    X, X_aug, _ = next(iter(test_simclr))
    plot_cossim(simclr.to(device), X.to(device), X_aug.to(device), os.path.join(args.plot_path, "cos_sim.svg"))

    # Classifier training
    classifier = SimCLRClassification(simclr.cpu(), input_shape=(1,3,32,32), hidden_dims=args.clf_dims, n_classes=100)
    classifier.freeze_simclr()
    clf_history = train_model(args, classifier, "classifier", train_clf, valid_clf, device, 30, 1e-3)
    plot_history(clf_history, os.path.join(args.plot_path, "clf_history.svg"))

    save_accuracies(classifier, "clf", test_clf, device, os.path.join(args.plot_path, "accuracies.csv"))

    # Classifier fine-tuning
    classifier.unfreeze_simclr()
    ft_history = train_model(args, classifier, "classifier_ft", train_clf, valid_clf, device, 30, 3e-5)
    plot_history(ft_history, os.path.join(args.plot_path, "ft_history.svg"))

    save_accuracies(classifier, "clf_ft", test_clf, device, os.path.join(args.plot_path, "accuracies.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/simclr.json")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--h_dim", type=int)
    parser.add_argument("--z_dim", type=int)
    parser.add_argument("--clf_dims", type=int, nargs='+')
    parser.add_argument("--ignore_cache", action="store_true")
    parser.add_argument("--plot_path", type=str)

    args = parser.parse_args()

    with open(args.config, "r") as f:
        config_defaults = json.load(f)

    cli_args = vars(args)
    final_args_dict = config_defaults.copy()

    for key, value in cli_args.items():
        if key == "config":
            continue
        if value is not None:
            final_args_dict[key] = value

    final_args = argparse.Namespace(**final_args_dict)
    
    main(final_args)
