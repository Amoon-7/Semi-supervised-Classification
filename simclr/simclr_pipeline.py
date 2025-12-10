import os, json
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10, CIFAR100
import matplotlib.pyplot as plt
import argparse

from simclr.simclr_model import SimCLR
from base_models import BaseClassifier
from data import (
    DataloaderGetter, 
    CIFAR10_INV, 
    CIFAR100_INV, 
    SIMCLR_AUG, 
    SIMCLR_AUG_CROP_COLOR,
    SIMCLR_AUG_CROP,
    SIMCLR_AUG_COLOR
)

def train_model(args, model, name, train_loader, valid_loader, device, epochs, lr):
    model_file = f"{name}_model.pth"
    history_file = f"{name}_history.csv"

    model_path = os.path.join(args.model_dir, model_file)
    history_path = os.path.join(args.model_dir, history_file)

    if os.path.exists(model_path) and not args.ignore_cache:
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = pd.read_csv(history_path).to_dict('list')
        print(f"{name} weights loaded from", model_path)
        print(f"{name} history loaded from", history_path)
    else:
        print("Starting training from scratch.")
        history = model.train_and_validate(train_loader, valid_loader, epochs=epochs, lr=lr, device=device, verbose=True)
        
        # Save the trained model
        if not os.path.exists(args.model_dir):
            os.makedirs(args.model_dir)
        torch.save(model.state_dict(), model_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"{name} weights saved to", model_path)
        print(f"{name} history saved to", history_path)

    return history

# Updated plotting functions with doubled font sizes

import matplotlib.pyplot as plt

def plot_history(args, history, filename):
    fig, axs = plt.subplots(1, 2, figsize=(16, 5))
    font_large = 24  # doubled
    font_medium = 20

    axs[0].plot(history['train_loss'], label='Train Loss')
    axs[0].plot(history['valid_loss'], label='Validation Loss')
    axs[0].legend(fontsize=font_medium)
    axs[0].set_title('Loss', fontsize=font_large)
    axs[0].tick_params(axis='both', labelsize=font_medium)

    axs[1].plot(history['train_score'], label='Train score')
    axs[1].plot(history['valid_score'], label='Validation score')
    axs[1].legend(fontsize=font_medium)
    axs[1].set_title('Score', fontsize=font_large)
    axs[1].tick_params(axis='both', labelsize=font_medium)

    plt.tight_layout()

    if not os.path.exists(args.plot_dir):
        os.makedirs(args.plot_dir)
    filepath = os.path.join(args.plot_dir, filename)
    plt.savefig(filepath)
    print(f"{filepath} saved")


def plot_cossim(args, simclr, X_aug1, X_aug2, filename, plot_figs=False):
    inv_norm = CIFAR10_INV if args.dataset == "CIFAR10" else CIFAR100_INV
    font_large = 24
    font_medium = 20

    if plot_figs:
        n = min(len(X_aug1), 4)
        X_aug1, X_aug2 = X_aug1[:n], X_aug2[:n]
        with torch.no_grad():
            z0, z1 = simclr(X_aug1), simclr(X_aug2)
            z0, z1 = F.normalize(z0), F.normalize(z1)
            cos_sim = z0 @ z1.T

        fig = plt.figure(figsize=(3*n + 9, 6))
        gs = fig.add_gridspec(2, n + 1, width_ratios=[1]*n + [2], height_ratios=[1, 1])

        for row, batch in enumerate([X_aug1, X_aug2]):
            for i in range(n):
                ax = fig.add_subplot(gs[row, i])
                img = inv_norm(batch[i]).detach().cpu()
                if img.ndim == 3 and img.shape[0] == 1:
                    ax.imshow(img[0], cmap="gray")
                else:
                    ax.imshow(img.permute(1, 2, 0))
                ax.axis("off")

        ax = fig.add_subplot(gs[:, n])
        im = ax.imshow(cos_sim.cpu(), cmap='viridis', vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Cosine Similarity Matrix", fontsize=font_large)
        ax.axis("off")

        fig.tight_layout()

        if not os.path.exists(args.plot_dir):
            os.makedirs(args.plot_dir)
        filepath = os.path.join(args.plot_dir, filename)
        fig.savefig(filepath)

    else:
        with torch.no_grad():
            z0, z1 = simclr(X_aug1), simclr(X_aug2)
            z0, z1 = F.normalize(z0), F.normalize(z1)
            cos_sim = z0 @ z1.T

        plt.figure(figsize=(12, 12))
        im = plt.imshow(cos_sim.cpu(), cmap='viridis', vmin=-1, vmax=1)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title("Cosine Similarity Matrix of Test Set Embeddings", fontsize=font_large)
        plt.tick_params(axis='both', labelsize=font_medium)
        plt.tight_layout()

        if not os.path.exists(args.plot_dir):
            os.makedirs(args.plot_dir)
        filepath = os.path.join(args.plot_dir, filename)
        plt.savefig(filepath)

    print(f"{filepath} saved")

def save_accuracies(args, classifier, name, test_clf, device, filename):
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

    if not os.path.exists(args.plot_dir):
        os.makedirs(args.plot_dir)
    filepath = os.path.join(args.plot_dir, filename)

    pd.DataFrame.from_dict({
        "name": [name],
        "accuracy": [accuracy],
        "top5_acc": [top5_accuracy]
    }).to_csv(filepath, mode='a', header=not os.path.exists(filepath), index=False)

    print(f"Accuracies saved at {filepath}: acc = {accuracy}, top5 = {top5_accuracy}")

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    print(f"Using device {device}")

    simclr = SimCLR(projection_dim=args.z_dim, projection_hidden=args.h_dim)
    print(f"Model created with h_dim = {args.h_dim} and z_dim = {args.z_dim}")

    dataset = CIFAR10 if args.dataset == "CIFAR10" else CIFAR100
    augmentation_lookup = {
        "full": SIMCLR_AUG,
        "crop_color": SIMCLR_AUG_CROP_COLOR,
        "crop": SIMCLR_AUG_CROP,
        "color": SIMCLR_AUG_COLOR
    }
    augmentation = augmentation_lookup[args.augmentation]
    print(f"Using the {args.dataset} dataset with the {args.augmentation} augmentation")
    dl_getter = DataloaderGetter(dataset, args.data_dir)
    train_simclr, valid_simclr, test_simclr = dl_getter.get_simclr_loaders(args.batch_size, augmentation)
    train_clf, valid_clf, test_clf = dl_getter.get_clf_loaders(args.batch_size, args.label_percentage)

    # SimCLR training (independent of label percentage)
    # simclr_model_dir = os.path.join("./experiments/models/simclr", args.dataset)
    # os.makedirs(simclr_model_dir, exist_ok=True)
    # old_model_dir = args.model_dir
    # args.model_dir = simclr_model_dir

    simclr_history = train_model(
        args=args,
        model=simclr,
        name="simclr",
        train_loader=train_simclr,
        valid_loader=valid_simclr,
        device=device,
        epochs=args.epochs[0],
        lr=args.lr[0]
    )
    plot_history(args, simclr_history, "simclr_history.svg")

    # args.model_dir = old_model_dir
    X_aug1, X_aug2, _ = next(iter(test_simclr))
    simclr.to(device)
    X_aug1, X_aug2 = X_aug1.to(device), X_aug2.to(device)
    plot_cossim(args, simclr, X_aug1, X_aug2, "cos_sim_fullbatch.svg")
    plot_cossim(args, simclr, X_aug1, X_aug2, "cos_sim_images.svg", plot_figs=True)

    if args.training_mode == "classification":
        print("Initiating classification training mode")

        # Classifier training
        n_classes = 10 if args.dataset == "CIFAR10" else 100
        classifier = BaseClassifier(simclr.encoder.cpu(), hidden_dims=args.clf_dims, n_classes=n_classes)
        classifier.freeze_encoder()
        clf_history = train_model(args, classifier, "classifier", train_clf, valid_clf, device, args.epochs[1], args.lr[1])
        plot_history(args, clf_history, "clf_history.svg")

        save_accuracies(args, classifier, "clf", test_clf, device, "accuracies.csv")

        # Classifier fine-tuning
        classifier.unfreeze_encoder()
        ft_history = train_model(args, classifier, "classifier_ft", train_clf, valid_clf, device, args.epochs[2], args.lr[2])
        plot_history(args, ft_history, "ft_history.svg")

        save_accuracies(args, classifier, "clf_ft", test_clf, device, "accuracies.csv")

    elif args.training_mode == "aug_eval":
        print("Initialing augmentation evaluation training mode (with linear evalution)")

        # Linear evaluation of the current augmentation
        n_classes = 10 if args.dataset == "CIFAR10" else 100
        lineval = BaseClassifier(simclr.encoder.cpu(), hidden_dims=[], n_classes=n_classes)
        lineval.freeze_encoder()
        lineval_history = train_model(args, lineval, "lineval", train_clf, valid_clf, device, args.epochs[1], args.lr[1])
        plot_history(args, lineval_history, "lineval_history.svg")

        save_accuracies(args, lineval, "lineval", test_clf, device, "accuracies.csv")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/simclr.json")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--h_dim", type=int)
    parser.add_argument("--z_dim", type=int)
    parser.add_argument("--training_mode", type=str)
    parser.add_argument("--clf_dims", type=int, nargs='+')
    parser.add_argument("--augmentation", type=str, default="full")
    parser.add_argument("--epochs", type=int, nargs=3)
    parser.add_argument("--lr", type=float, nargs=3)
    parser.add_argument("--es_patience", type=int)
    parser.add_argument("--es_min_delta", type=float)
    parser.add_argument("--ignore_cache", action="store_true")
    parser.add_argument("--plot_dir", type=str)
    parser.add_argument("--label_percentage", type=float, default=1.0)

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
    assert final_args.training_mode in ["classification", "aug_eval"], f"Invalid training mode: {final_args.training_mode}"
    assert final_args.augmentation in ["full", "crop_color", "crop", "color"], f"Invalid augmentation: {final_args.augmentation}"

    main(final_args)
