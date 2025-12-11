import os
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from experiments.base_pipeline import load_args_with_config, build_dataloaders
from experiments.simclr.model import SimCLR

def extract_embeddings(encoder, loader, device, max_samples=3000):
    encoder.eval()
    all_feats = []
    all_labels = []
    collected = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            feats = encoder(images)  # h
            all_feats.append(feats)
            all_labels.append(labels)
            collected += feats.size(0)
            if collected >= max_samples:
                break

    feats = torch.cat(all_feats, dim=0)[:max_samples]
    labels = torch.cat(all_labels, dim=0)[:max_samples]
    return feats.cpu().numpy(), labels.cpu().numpy()

def main():
    args = load_args_with_config("experiments/simclr/config.json")
    exp_name = "simclr"
    max_samples = 1000

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    loaders, n_classes = build_dataloaders(args, tasks=("clf",))
    _, _, test_loader = loaders["clf"]
    print(f"Nombre de classes: {n_classes}")

    model_path = "results/models/simclr/simclr_pretrain_CIFAR10_model.pth"
    print(f"Chargement du modèle SimCLR depuis: {model_path}")

    simclr = SimCLR().to(device)
    simclr.load_state_dict(torch.load(model_path, map_location=device))
    encoder = simclr.encoder
    feats, labels = extract_embeddings(encoder, test_loader, device, max_samples=max_samples)
    print(f"Shape des features: {feats.shape}")
    tsne = TSNE(n_components=2,perplexity=30,learning_rate=200,init="pca",random_state=42)
    feats_2d = tsne.fit_transform(feats)
    os.makedirs(args.plot_path, exist_ok=True)
    save_path = os.path.join(args.plot_path, f"{exp_name}_embeddings_classes.png")
    plt.figure(figsize=(8, 8))
    cmap = "tab20" if n_classes > 10 else "tab10"
    scatter = plt.scatter(feats_2d[:, 0],feats_2d[:, 1],c=labels,s=5,alpha=0.7,cmap=cmap)
    plt.title(f"t-SNE des embeddings SimCLR ({args.dataset})")
    plt.xlabel("dim 1")
    plt.ylabel("dim 2")
    plt.colorbar(scatter, label="Classe")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"saved plot at {save_path}")

if __name__ == "__main__":
    main()
