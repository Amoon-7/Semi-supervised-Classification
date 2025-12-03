import os
import torch
import matplotlib.pyplot as plt
import pandas as pd


def plot_ae_history(history, save_prefix):
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["valid_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("AutoEncoder: Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    loss_path = save_prefix + "_loss.png"
    plt.savefig(loss_path, dpi=300)
    print(f"[PLOT] Saved AE loss curve to {loss_path}")
    plt.close()

    # SVG version
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["valid_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("AutoEncoder: Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    svg_path = save_prefix + "_loss.svg"
    plt.savefig(svg_path)
    print(f"[PLOT] Saved AE loss curve to {svg_path}")
    plt.close()


def plot_clf_history(history, save_prefix):
    # Loss
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["valid_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Classifier: Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    loss_path = save_prefix + "_loss.png"
    plt.savefig(loss_path, dpi=300)
    print(f"[PLOT] Saved classifier loss curve to {loss_path}")
    plt.close()

    # Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_score"], label="Train Accuracy")
    plt.plot(history["valid_score"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Classifier: Training vs Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    acc_path = save_prefix + "_acc.png"
    plt.savefig(acc_path, dpi=300)
    print(f"[PLOT] Saved classifier accuracy curve to {acc_path}")
    plt.close()

    # Both
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    axs[0].plot(history["train_loss"], label="Train Loss")
    axs[0].plot(history["valid_loss"], label="Validation Loss")
    axs[0].set_title("Loss")
    axs[0].set_xlabel("Epoch")
    axs[0].set_ylabel("Loss")
    axs[0].legend()

    axs[1].plot(history["train_score"], label="Train Accuracy")
    axs[1].plot(history["valid_score"], label="Validation Accuracy")
    axs[1].set_title("Accuracy")
    axs[1].set_xlabel("Epoch")
    axs[1].set_ylabel("Accuracy")
    axs[1].legend()

    plt.tight_layout()
    both_path = save_prefix + "_both.svg"
    plt.savefig(both_path)
    print(f"[PLOT] Saved classifier combined plot to {both_path}")
    plt.close()


def evaluate_topk(model, test_loader, device, k=5):
    model.eval()
    model.to(device)

    correct_top1 = 0
    correct_topk = 0
    n_total = 0

    with torch.no_grad():
        for X, y in test_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)

            # top-1
            preds = logits.argmax(dim=1)
            correct_top1 += (preds == y).sum().item()

            # top-k
            _, topk_preds = logits.topk(k, dim=1)
            correct_topk += (topk_preds == y.unsqueeze(1)).any(dim=1).sum().item()

            n_total += X.size(0)

    top1 = correct_top1 / n_total
    topk_acc = correct_topk / n_total
    return top1, topk_acc


def append_accuracies_csv(name, top1, topk, csv_path):
    df = pd.DataFrame.from_dict({
        "name": [name],
        "top1_acc": [top1],
        "top5_acc": [topk],
    })
    df.to_csv(
        csv_path,
        mode="a",
        header=not os.path.exists(csv_path),
        index=False,
    )
    print(f"[TEST] Accuracies saved to {csv_path}")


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