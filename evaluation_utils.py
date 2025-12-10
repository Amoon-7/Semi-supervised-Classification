# evaluation_utils.py

import os
from typing import Dict, Any

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from data import CIFAR10_INV, CIFAR100_INV

def plot_history(history: Dict[str, Any], prefix: str):
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    # Loss
    if "train_loss" in history and "valid_loss" in history:
        plt.figure(figsize=(6, 4))
        plt.plot(history["train_loss"], label="Train Loss")
        plt.plot(history["valid_loss"], label="Valid Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        loss_path = prefix + "_loss.svg"
        plt.savefig(loss_path)
        plt.close()
        print(f"[PLOT] Saved loss curve at {loss_path}")

    if "train_score" in history and "valid_score" in history:
        plt.figure(figsize=(6, 4))
        plt.plot(history["train_score"], label="Train Score")
        plt.plot(history["valid_score"], label="Valid Score")
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.legend()
        plt.tight_layout()
        score_path = prefix + "_score.svg"
        plt.savefig(score_path)
        plt.close()
        print(f"[PLOT] Saved score curve at {score_path}")


def evaluate_topk(model, test_loader, device, k: int = 5):
    """
    Évalue top-1 et top-k sur test_loader.
    """
    model.eval()
    model.to(device)

    correct1 = 0
    correctk = 0
    total = 0

    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            # top-1
            pred1 = torch.argmax(logits, dim=1)
            correct1 += (pred1 == y).float().sum().item()

            # top-k
            _, topk = logits.topk(k, dim=1)
            correctk += (topk == y.unsqueeze(1)).any(dim=1).float().sum().item()

            total += y.size(0)

    acc1 = correct1 / total
    acck = correctk / total
    return acc1, acck


def append_accuracies_csv(exp_name: str, acc1: float, acc5: float, csv_path: str):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    df_row = pd.DataFrame(
        {
            "experiment": [exp_name],
            "top1": [acc1],
            "top5": [acc5],
        }
    )
    header = not os.path.exists(csv_path)
    df_row.to_csv(csv_path, mode="a", index=False, header=header)
    print(f"[CSV] Appended accuracies for {exp_name} to {csv_path}")


def plot_cossim(
    args,
    simclr,
    X_aug1: torch.Tensor,
    X_aug2: torch.Tensor,
    filename: str,
    plot_figs: bool = False, #² afficher les images avec la matrice de similarité
):
    
    os.makedirs(args.plot_path, exist_ok=True)
    filepath = os.path.join(args.plot_path, filename)

    inv_norm = CIFAR10_INV if args.dataset == "CIFAR10" else CIFAR100_INV
    
    font_large = 24
    font_medium = 20

    if plot_figs:
        # 3 rows: X_aug1, X_aug2, cos_sim
        n = min(len(X_aug1), 4)  # number of images to visualize per batch
        X_aug1, X_aug2 = X_aug1[:n], X_aug2[:n]
        with torch.no_grad():
            z0, z1 = simclr(X_aug1), simclr(X_aug2)
            z0, z1 = F.normalize(z0), F.normalize(z1)
            cos_sim = z0 @ z1.T

        fig = plt.figure(figsize=(3*n + 6, 6))
        gs = fig.add_gridspec(
            2, n + 1,
            width_ratios=[1]*n + [2],   # cos-sim column is wider
            height_ratios=[1, 1]
        )
        
        # plot images
        for row, batch in enumerate([X_aug1, X_aug2]):
            for i in range(n):
                ax = fig.add_subplot(gs[row, i])
                img = inv_norm(batch[i]).detach().cpu()

                # handle gray vs RGB
                if img.ndim == 3 and img.shape[0] == 1:
                    ax.imshow(img[0], cmap="gray")
                else:
                    ax.imshow(img.permute(1, 2, 0))
                ax.axis("off")

        # plot cosine similarity matrix
        ax = fig.add_subplot(gs[:, n])
        im = ax.imshow(cos_sim.cpu(), cmap='viridis', vmin=-1, vmax=1)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title("Cosine Similarity Matrix", fontsize=font_large)
        ax.axis("off")

        fig.tight_layout()
        fig.savefig(filepath)
        plt.close(fig)

    else:
        with torch.no_grad():
            z0, z1 = simclr(X_aug1), simclr(X_aug2)
            z0, z1 = F.normalize(z0), F.normalize(z1)
            cos_sim = z0 @ z1.T

        # only cosine similarity matrix
        plt.figure(figsize=(12, 12))
        im = plt.imshow(cos_sim.cpu(), cmap='viridis', vmin=-1, vmax=1)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title("Cosine Similarity Matrix of Test Set Embeddings", fontsize=font_large)
        plt.tick_params(axis='both', labelsize=font_medium)
        plt.tight_layout()
        plt.savefig(filepath)
        plt.close()

    print(f"[PLOT] Cosine similarity plot saved at {filepath}")


def plot_reconstructions(autoencoder, test_loader, device, save_path, n_samples=8):
    autoencoder.eval()
    autoencoder.to(device)

    # Get a batch of test images
    images, _ = next(iter(test_loader))
    images = images[:n_samples].to(device)

    with torch.no_grad():
        reconstructed = autoencoder(images)

    # Move to CPU and denormalize if needed
    images = images.cpu()
    reconstructed = reconstructed.cpu()

    # Plot
    fig, axes = plt.subplots(2, n_samples, figsize=(n_samples * 2, 4))
    
    for i in range(n_samples):
        # Original
        img = images[i].permute(1, 2, 0).numpy()
        img = (img - img.min()) / (img.max() - img.min())  # Normalize to [0,1]
        axes[0, i].imshow(img)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)

        # Reconstructed
        rec = reconstructed[i].permute(1, 2, 0).numpy()
        rec = (rec - rec.min()) / (rec.max() - rec.min())  # Normalize to [0,1]
        axes[1, i].imshow(rec)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"[PLOT] Saved reconstruction samples to {save_path}")
    plt.close()
