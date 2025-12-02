import os
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import argparse

from auto_encoder import AutoEncoder, train_autoencoder, train_classifier, finetune_classifier
from data import CIFAR100Augmented, IndexedSubset, simclr_augmentation, validation_normalisation


def get_datasets(args, valid_size=0.2):
    full_train_raw = datasets.CIFAR100(root=args.data_dir, train=True, download=True, transform=transforms.ToTensor())
    labels = np.array(full_train_raw.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=valid_size, random_state=42)
    train_idx, valid_idx = next(splitter.split(np.zeros(len(labels)), labels))

    train_raw = IndexedSubset(full_train_raw, train_idx)
    valid_raw = IndexedSubset(full_train_raw, valid_idx)
    test_raw = datasets.CIFAR100(root=args.data_dir, train=False, download=True, transform=transforms.ToTensor())

    return train_raw, valid_raw, test_raw


def get_autoencoder_loaders(args, train_raw, valid_raw, test_raw):
    train_aug = CIFAR100Augmented(train_raw, transform=validation_normalisation, out_pair=False)
    valid_aug = CIFAR100Augmented(valid_raw, transform=validation_normalisation, out_pair=False)
    test_set = CIFAR100Augmented(test_raw, transform=validation_normalisation, out_pair=False)

    train = DataLoader(train_aug, batch_size=args.batch_size, shuffle=True)
    valid = DataLoader(valid_aug, batch_size=args.batch_size, shuffle=False)
    test = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    return train, valid, test


def get_clf_loaders(args, train_raw, valid_raw, test_raw):
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
    ])
    
    valid_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))
    ])

    train_aug = CIFAR100Augmented(train_raw, transform=train_transform, out_pair=False)
    valid_aug = CIFAR100Augmented(valid_raw, transform=valid_transform, out_pair=False)
    test_set = CIFAR100Augmented(test_raw, transform=valid_transform, out_pair=False)

    train = DataLoader(train_aug, batch_size=args.batch_size, shuffle=True)
    valid = DataLoader(valid_aug, batch_size=args.batch_size, shuffle=False)
    test = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    return train, valid, test


def save_accuracies(autoencoder, name, test_clf, device, savepath):
    autoencoder.eval()
    autoencoder.to(device)

    accuracy = 0
    top5_accuracy = 0
    
    with torch.no_grad():
        for X, y in test_clf:
            X, y = X.to(device), y.to(device)
            preds = autoencoder.classify(X)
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

    print(f"Accuracies saved at {savepath}: acc = {accuracy:.4f}, top5 = {top5_accuracy:.4f}")



def plot_history(history, savepath):
    if isinstance(history, str):
        df = pd.read_csv("loss.csv")
        history = {
            "train_loss": df["train_loss"].tolist(),
            "valid_loss": df["valid_loss"].tolist(),
        }

    plt.figure()
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['valid_loss'], label='Validation Loss')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(savepath)
    print(f"{savepath} saved")
    plt.show()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    print(f"Using device {device}")

    # Get datasets
    train_raw, valid_raw, test_raw = get_datasets(args, valid_size=0.2)
    train_ae, valid_ae, test_ae = get_autoencoder_loaders(args, train_raw, valid_raw, test_raw)
    train_clf, valid_clf, test_clf = get_clf_loaders(args, train_raw, valid_raw, test_raw)

    # Phase 1: AutoEncoder training
    print("\n=== Phase 1: Training AutoEncoder ===")
    autoencoder = AutoEncoder(latent_dim=args.latent_dim, projection_hidden=args.projection_hidden)
    
    model_path_ae = os.path.join(args.model_dir, f"autoencoder_{args.latent_dim}d.pth")
    
    if os.path.exists(model_path_ae) and not args.ignore_cache:
        autoencoder.load_state_dict(torch.load(model_path_ae, map_location=device))
        print(f"AutoEncoder weights loaded from {model_path_ae}")
    else:
        train_autoencoder(autoencoder, train_ae, valid_ae, epochs=args.ae_epochs, lr=args.ae_lr, device=device)
        if not os.path.exists(args.model_dir):
            os.makedirs(args.model_dir)
        torch.save(autoencoder.state_dict(), model_path_ae)
        print(f"AutoEncoder weights saved to {model_path_ae}")

    # Phase 2: Classifier training (frozen encoder)
    print("\n=== Phase 2: Training Classification Head (Frozen Encoder) ===")
    
    model_path_clf = os.path.join(args.model_dir, f"ae_classifier_{args.latent_dim}d.pth")
    
    if os.path.exists(model_path_clf) and not args.ignore_cache:
        autoencoder.load_state_dict(torch.load(model_path_clf, map_location=device))
        print(f"Classifier weights loaded from {model_path_clf}")
        plot_history("ae_history_clf.csv", "ae_clf.png")

    else:
        history = train_classifier(autoencoder, train_clf, valid_clf, epochs=args.clf_epochs, lr=args.clf_lr, device=device, freeze_encoder=True)
        torch.save(autoencoder.state_dict(), model_path_clf)
        print(f"Classifier weights saved to {model_path_clf}")
        plot_history(history, "ae_clf.png")
    
    save_accuracies(autoencoder, "clf", test_clf, device, os.path.join(args.plot_path, "ae_ccuracies.csv"))

    # Phase 3: Fine-tuning (unfrozen encoder)
    print("\n=== Phase 3: Fine-tuning (Encoder + Classification Head) ===")
    
    model_path_ft = os.path.join(args.model_dir, f"ae_classifier_ft_{args.latent_dim}d.pth")
    
    if os.path.exists(model_path_ft) and not args.ignore_cache:
        autoencoder.load_state_dict(torch.load(model_path_ft, map_location=device))
        print(f"Fine-tuned weights loaded from {model_path_ft}")
        plot_history("ae_history_clf_tf.csv", "ae_clf.png")

    else:
        history = finetune_classifier(autoencoder, train_clf, valid_clf, epochs=args.ft_epochs, lr=args.ft_lr, device=device)
        torch.save(autoencoder.state_dict(), model_path_ft)
        print(f"Fine-tuned weights saved to {model_path_ft}")
        plot_history(history, "ae_clf_ft.png")

    
    save_accuracies(autoencoder, "clf_ft", test_clf, device, os.path.join(args.plot_path, "ae_accuracies.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/autoencoder.json")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--latent_dim", type=int)
    parser.add_argument("--projection_hidden", type=int)
    parser.add_argument("--ae_epochs", type=int)
    parser.add_argument("--ae_lr", type=float)
    parser.add_argument("--clf_epochs", type=int)
    parser.add_argument("--clf_lr", type=float)
    parser.add_argument("--ft_epochs", type=int)
    parser.add_argument("--ft_lr", type=float)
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