# supervised/run_cnn_supervised.py

import os
import json
import argparse
import pandas as pd
import torch

from torchvision.datasets import CIFAR10, CIFAR100

from data import DataloaderGetter
from base_models import BaseEncoder, BaseClassifier
from supervised.evaluation_utils import plot_history, evaluate_topk, append_accuracies_csv


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SUPERVISED] Using device {device}")

    # dataset 
    if args.dataset.upper() == "CIFAR10":
        dataset_cls = CIFAR10
    elif args.dataset.upper() == "CIFAR100":
        dataset_cls = CIFAR100
    else:
        raise ValueError(f"Unknown dataset {args.dataset}, use 'CIFAR10' or 'CIFAR100'.")

    # dataloaders
    getter = DataloaderGetter(
        dataset=dataset_cls,
        data_dir=args.data_dir,
        valid_size=args.valid_size,
        random_state=42,
    )

    train_loader, valid_loader, test_loader = getter.get_clf_loaders(
        batch_size=args.batch_size,
        label_percentage=args.label_percentage,
    )

    print(
        f"[DATA] Dataset = {args.dataset}, "
        f"train={len(train_loader.dataset)}, valid={len(valid_loader.dataset)}, "
        f"test={len(test_loader.dataset)}"
    )

    # model
    encoder = BaseEncoder()
    model = BaseClassifier(
        encoder=encoder,
        hidden_dims=tuple(args.clf_dims), 
        n_classes=100 if args.dataset.upper() == "CIFAR100" else 10,
        freeze_encoder=False,            
    )
    model.to(device)
    print("[MODEL] Supervised BaseClassifier created")

    # paths & cache dirs
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.plot_path, exist_ok=True)

    model_path = os.path.join(args.model_dir, "cnn_supervised_model.pth")
    history_path = os.path.join(args.model_dir, "cnn_supervised_history.csv")

    if os.path.exists(model_path) and (not args.ignore_cache):
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = pd.read_csv(history_path).to_dict("list")
        print("[SUPERVISED] Loaded existing model + history from cache.")
    else:
        # training
        # optimizer = torch.optim.Adam(
        #     model.parameters(),
        #     lr=args.lr,
        #     weight_decay=5e-4,
        # )
        print(f"[SUPERVISED] Starting training  for {args.epochs} epochs...")
        history = model.train_and_validate(
            train_loader=train_loader,
            valid_loader=valid_loader,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.es_patience,
            min_delta=args.es_min_delta,
            device=device,
            verbose=True,
        )

        torch.save(model.state_dict(), model_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"[SUPERVISED] Model saved to {model_path}")
        print(f"[SUPERVISED] History saved to {history_path}")

    # plots
    plot_prefix = os.path.join(args.plot_path, "cnn_supervised")
    plot_history(history, plot_prefix)

    # test 
    acc1, acc5 = evaluate_topk(model, test_loader, device, k=5)
    print(f"[TEST] Top-1 accuracy = {acc1:.4f}, Top-5 accuracy = {acc5:.4f}")

    acc_csv = os.path.join(args.plot_path, "cnn_supervised_accuracies.csv")
    append_accuracies_csv("cnn_supervised_full", acc1, acc5, acc_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--params",
        type=str,
        default="supervised/params_config/cnn_supervised.json",
    )

    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--plot_path", type=str)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--ignore_cache", action="store_true")
    parser.add_argument("--es_patience", type=int)
    parser.add_argument("--es_min_delta", type=float)

    parser.add_argument("--clf_dims", type=int, nargs="+")
    parser.add_argument("--dataset", type=str) 
    parser.add_argument("--valid_size", type=float)   
    parser.add_argument("--label_percentage", type=float) 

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


# python -m supervised.fully_supervised_pipeline   --params supervised/params_config/cnn_supervised.json   --ignore_cache