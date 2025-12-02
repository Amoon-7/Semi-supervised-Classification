# utils/post_experiment.py
import os
import torch
import matplotlib.pyplot as plt
import pandas as pd


def plot_history(history, save_prefix):
    # Loss
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="Train Loss")
    plt.plot(history["valid_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    loss_path = save_prefix + "_loss.png"
    plt.savefig(loss_path, dpi=300)
    print(f"[PLOT] Saved loss curve to {loss_path}")
    plt.close()

    # Accuracy
    plt.figure(figsize=(8, 5))
    plt.plot(history["train_score"], label="Train Accuracy")
    plt.plot(history["valid_score"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    acc_path = save_prefix + "_acc.png"
    plt.savefig(acc_path, dpi=300)
    print(f"[PLOT] Saved accuracy curve to {acc_path}")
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
    print(f"[PLOT] Saved combined plot to {both_path}")
    plt.close()


def evaluate_topk(model, test_loader, device, k=5):
    """
    Retourne (top1, topk) accuracy sur test_loader.
    """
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
            _, topk = logits.topk(k, dim=1)
            correct_topk += (topk == y.unsqueeze(1)).any(dim=1).sum().item()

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
