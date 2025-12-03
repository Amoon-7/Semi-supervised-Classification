import os, json
import pandas as pd
import torch
from torchvision.datasets import CIFAR10, CIFAR100
import matplotlib.pyplot as plt
import argparse

from autoencoder.auto_encoder import AutoEncoder
from data import DataloaderGetter
from base_models import BaseClassifier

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
    # plt.show()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") 
    print(f"Using device {device}")

    dataset = CIFAR10 if args.dataset == "CIFAR10" else CIFAR100
    print(f"Using the {args.dataset} dataset")
    dl_getter = DataloaderGetter(dataset, args.data_dir)
    train_ae, valid_ae, test_ae = dl_getter.get_autoencoder_loaders(args.batch_size, args.label_percentage)
    train_clf, valid_clf, test_clf = dl_getter.get_clf_loaders(args.batch_size, args.label_percentage)

    # Phase 1: AutoEncoder training
    print("\n=== Phase 1: Training AutoEncoder ===")
    autoencoder = AutoEncoder()
    
    model_path_ae = os.path.join(args.model_dir, f"autoencoder.pth")
    
    if os.path.exists(model_path_ae) and not args.ignore_cache:
        autoencoder.load_state_dict(torch.load(model_path_ae, map_location=device))
        print(f"AutoEncoder weights loaded from {model_path_ae}")
    else:
        autoencoder.train_and_validate(train_ae, valid_ae, epochs=args.ae_epochs, lr=args.ae_lr, device=device)
        if not os.path.exists(args.model_dir):
            os.makedirs(args.model_dir)
        torch.save(autoencoder.state_dict(), model_path_ae)
        print(f"AutoEncoder weights saved to {model_path_ae}")

    # Phase 2: Classifier training (frozen encoder)
    print("\n=== Phase 2: Training Classification Head (Frozen Encoder) ===")
    
    model_path_clf = os.path.join(args.model_dir, f"ae_classifier.pth")
    n_classes = 10 if args.dataset == "CIFAR10" else 100
    classifier = BaseClassifier(autoencoder.encoder.cpu(), n_classes=n_classes)

    if os.path.exists(model_path_clf) and not args.ignore_cache:
        classifier.load_state_dict(torch.load(model_path_clf, map_location=device))
        print(f"Classifier weights loaded from {model_path_clf}")
        plot_history("ae_history_clf.csv", "ae_clf.png")

    else:
        classifier.freeze_encoder()
        history = classifier.train_and_validate(train_clf, valid_clf, epochs=args.clf_epochs, lr=args.clf_lr, device=device)
        torch.save(classifier.state_dict(), model_path_clf)
        print(f"Classifier weights saved to {model_path_clf}")
        plot_history(history, "ae_clf.png")
    
    save_accuracies(classifier, "clf", test_clf, device, os.path.join(args.plot_path, "ae_ccuracies.csv"))

    # Phase 3: Fine-tuning (unfrozen encoder)
    print("\n=== Phase 3: Fine-tuning (Encoder + Classification Head) ===")
    
    model_path_ft = os.path.join(args.model_dir, f"ae_classifier_ft.pth")
    
    if os.path.exists(model_path_ft) and not args.ignore_cache:
        classifier.load_state_dict(torch.load(model_path_ft, map_location=device))
        print(f"Fine-tuned weights loaded from {model_path_ft}")
        plot_history("ae_history_clf_ft.csv", "ae_clf_ft.png")

    else:
        classifier.unfreeze_encoder()
        history = classifier.train_and_validate(train_clf, valid_clf, epochs=args.ft_epochs, lr=args.ft_lr, device=device)
        torch.save(classifier.state_dict(), model_path_ft)
        print(f"Fine-tuned weights saved to {model_path_ft}")
        plot_history(history, "ae_clf_ft.png")

    
    save_accuracies(classifier, "clf_ft", test_clf, device, os.path.join(args.plot_path, "ae_accuracies.csv"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/autoencoder.json")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--ae_epochs", type=int)
    parser.add_argument("--ae_lr", type=float)
    parser.add_argument("--clf_epochs", type=int)
    parser.add_argument("--clf_lr", type=float)
    parser.add_argument("--ft_epochs", type=int)
    parser.add_argument("--ft_lr", type=float)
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