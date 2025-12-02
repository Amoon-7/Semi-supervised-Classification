import os, json
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision.datasets import CIFAR10, CIFAR100
import matplotlib.pyplot as plt
import argparse

from simclr.simclr_model import SimCLR
from base_models import BaseClassifier
from data import DataloaderGetter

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

    simclr = SimCLR(projection_dim=args.z_dim, projection_hidden=args.h_dim)
    print(f"Model created with h_dim = {args.h_dim} and z_dim = {args.z_dim}")

    dataset = CIFAR10 if args.dataset == "CIFAR10" else CIFAR100
    print(f"Using the {args.dataset} dataset")
    dl_getter = DataloaderGetter(dataset, args.data_dir)
    train_simclr, valid_simclr, test_simclr = dl_getter.get_simclr_loaders(args.batch_size, args.label_percentage)
    train_clf, valid_clf, test_clf = dl_getter.get_clf_loaders(args.batch_size, args.label_percentage)

    # SimCLR training
    simclr_history = train_model(args, simclr, "simclr", train_simclr, valid_simclr, device, args.epochs[0], args.lr[0])
    plot_history(simclr_history, os.path.join(args.plot_path, "simclr_history.svg"))

    X, X_aug, _ = next(iter(test_simclr))
    plot_cossim(simclr.to(device), X.to(device), X_aug.to(device), os.path.join(args.plot_path, "cos_sim.svg"))

    # Classifier training
    n_classes = 10 if args.dataset == "CIFAR10" else 100
    classifier = BaseClassifier(simclr.encoder.cpu(), hidden_dims=args.clf_dims, n_classes=n_classes)
    classifier.freeze_encoder()
    clf_history = train_model(args, classifier, "classifier", train_clf, valid_clf, device, args.epochs[1], args.lr[1])
    plot_history(clf_history, os.path.join(args.plot_path, "clf_history.svg"))

    save_accuracies(classifier, "clf", test_clf, device, os.path.join(args.plot_path, "accuracies.csv"))

    # Classifier fine-tuning
    classifier.unfreeze_encoder()
    ft_history = train_model(args, classifier, "classifier_ft", train_clf, valid_clf, device, args.epochs[2], args.lr[2])
    plot_history(ft_history, os.path.join(args.plot_path, "ft_history.svg"))

    save_accuracies(classifier, "clf_ft", test_clf, device, os.path.join(args.plot_path, "accuracies.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/simclr.json")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--h_dim", type=int)
    parser.add_argument("--z_dim", type=int)
    parser.add_argument("--clf_dims", type=int, nargs='+')
    parser.add_argument("--epochs", type=int, nargs=3)
    parser.add_argument("--lr", type=float, nargs=3)
    parser.add_argument("--es_patience", type=int)
    parser.add_argument("--es_min_delta", type=float)
    parser.add_argument("--ignore_cache", action="store_true")
    parser.add_argument("--plot_path", type=str)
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
    
    main(final_args)
