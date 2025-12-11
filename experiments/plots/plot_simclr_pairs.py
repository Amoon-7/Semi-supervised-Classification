import os
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from experiments.base_pipeline import load_args_with_config, build_dataloaders
from experiments.simclr.model import SimCLR


def main():
    args = load_args_with_config("experiments/simclr/config.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders, _ = build_dataloaders(args, tasks=("simclr",))
    train_loader, _, _ = loaders["simclr"]
    X1, X2, _ = next(iter(train_loader)) 
    batch_size = X1.size(0)
    X1, X2 = X1.to(device), X2.to(device)
    exp_name = "simclr"
    model_path = os.path.join("results/models/simclr/simclr_pretrain_CIFAR10_model.pth")
    simclr = SimCLR().to(device)
    simclr.load_state_dict(torch.load(model_path, map_location=device))
    simclr.eval()
    with torch.no_grad():
        z1 = simclr(X1)  # (B, d)
        z2 = simclr(X2)  # (B, d)
    feats = torch.cat([z1, z2], dim=0).cpu().numpy()  # (2B, d)
    tsne = TSNE(n_components=2,perplexity=20,learning_rate=200,init="pca",random_state=42)
    feats_2d = tsne.fit_transform(feats)  # (2B, 2)
    x_all, y_all = feats_2d[:, 0], feats_2d[:, 1]
    anchor_idx = 20
    idx_view1 = anchor_idx
    idx_view2 = anchor_idx + batch_size
    os.makedirs(args.plot_path, exist_ok=True)
    save_path = os.path.join(args.plot_path, f"{exp_name}_pairs.png")
    plt.figure(figsize=(8, 8))
    mask_others = [True] * (2 * batch_size)
    mask_others[idx_view1] = False
    mask_others[idx_view2] = False

    plt.scatter(x_all[mask_others],y_all[mask_others],s=15,alpha=0.3,label="Autres images")
    plt.scatter(x_all[idx_view1],y_all[idx_view1],s=80,marker="o",label="Vue 1 (même image)")
    plt.scatter(x_all[idx_view2],y_all[idx_view2],s=80,marker="X",label="Vue 2 (même image)")
    plt.title("t-SNE des représentations SimCLR (deux vues d’une même image)")
    plt.xlabel("dim 1")
    plt.ylabel("dim 2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Plot saved to {save_path}")

if __name__ == "__main__":
    main()
