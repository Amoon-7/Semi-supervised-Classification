# run_cnn_supervised.py
import os
import json
import argparse
import pandas as pd
import torch
from data import DataloaderGetter
from torchvision.datasets import CIFAR10, CIFAR100
from supervised.post_train import plot_history, append_accuracies_csv, evaluate_topk
from base_models import BaseEncoder, BaseClassifier

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SUPERVISED] Using device {device}")

    # Data
    dataset = CIFAR10 if args.dataset == "CIFAR10" else CIFAR100
    print(f"Using the {args.dataset} dataset")
    dl_getter = DataloaderGetter(dataset, args.data_dir)
    train_loader, valid_loader, test_loader = dl_getter.get_clf_loaders(
        batch_size=args.batch_size, label_percentage=args.label_percentage
    )

    # Modèle
    n_classes = 10 if args.dataset == "CIFAR10" else 100
    model = BaseClassifier(BaseEncoder(), n_classes=n_classes)
    print("[MODEL] BaseClassifier created")

    # Training + Validation 
    os.makedirs(args.model_dir, exist_ok=True)
    model_path = os.path.join(args.model_dir, "cnn_supervised_model.pth")
    history_path = os.path.join(args.model_dir, "cnn_supervised_history.csv")

    if os.path.exists(model_path) and not args.ignore_cache:
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = pd.read_csv(history_path).to_dict("list")
        print("[SUPERVISED] Loaded existing model + history from cache.")
    else:
        # optimizer = torch.optim.SGD(
        #     model.parameters(),
        #     lr=args.lr,
        #     momentum=0.9,
        #     weight_decay=5e-4,
        # )
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        history = model.train_and_validate(
            train_loader=train_loader,
            valid_loader=valid_loader,
            epochs=args.epochs,
            optimizer=optimizer,
            patience=args.es_patience,
            min_delta=args.es_min_delta,
            device=device,
            verbose=True
        )
        torch.save(model.state_dict(), model_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"[SUPERVISED] Model saved to {model_path}")
        print(f"[SUPERVISED] History saved to {history_path}")

    # Plots 
    os.makedirs(args.plot_path, exist_ok=True)
    plot_prefix = os.path.join(args.plot_path, "cnn_supervised")
    plot_history(history, plot_prefix)

    # Évaluation test (top-1/top-5)
    acc1, acc5 = evaluate_topk(model, test_loader, device, k=5)
    print(f"[TEST] Top-1 accuracy = {acc1:.4f}, Top-5 accuracy = {acc5:.4f}")

    # Sauvegarde des métriques dans un CSV
    acc_csv = os.path.join(args.plot_path, "cnn_supervised_accuracies.csv")
    append_accuracies_csv("cnn_supervised_full", acc1, acc5, acc_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=str, default="supervised/params_config/cnn_supervised.json")
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--plot_path", type=str)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--ignore_cache", action="store_true")
    parser.add_argument("--es_patience", type=int)
    parser.add_argument("--es_min_delta", type=float)
    parser.add_argument("--label_percentage", type=float, default=1.0)

    cli_args = parser.parse_args()

    with open(cli_args.params, "r") as f:
        config_defaults = json.load(f)

    final_args_dict = config_defaults.copy()
    for k, v in vars(cli_args).items():
        if k == "params":
            continue
        if v is not None:
            final_args_dict[k] = v

    args = argparse.Namespace(**final_args_dict)

    main(args)
