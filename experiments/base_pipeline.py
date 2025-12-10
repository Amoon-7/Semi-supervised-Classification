# experiments/base_pipeline.py
import os
import json
import argparse
from typing import Dict, Tuple, Iterable, Optional, Callable
import torch
import pandas as pd
from torchvision.datasets import CIFAR10, CIFAR100

from evaluation_utils import plot_history, evaluate_topk, append_accuracies_csv
from base_models import TrainableModel
from data import (
    DataloaderGetter, 
    SIMCLR_AUG, 
    SIMCLR_AUG_CROP_COLOR,
    SIMCLR_AUG_CROP,
    SIMCLR_AUG_COLOR
)

def load_args_with_config(default_config_path: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=str, default=default_config_path,help="Path to JSON config file.")
    parser.add_argument("--ignore_cache", action="store_true")

    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--plot_path", type=str)

    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--es_patience", type=int)
    parser.add_argument("--es_min_delta", type=float)

    parser.add_argument("--dataset", type=str)
    parser.add_argument("--valid_size", type=float)
    parser.add_argument("--label_percentage", type=float)

    parser.add_argument("--clf_dims", type=int)

    cli_args = parser.parse_args()

    with open(cli_args.params, "r") as f:
        config_defaults = json.load(f)

    final_args_dict = config_defaults.copy()
    for k, v in vars(cli_args).items():
        if k == "params":
            continue
        if v is not None:
            final_args_dict[k] = v

    return argparse.Namespace(**final_args_dict)



def build_dataloaders(
    args: argparse.Namespace,
    tasks: Optional[Iterable[str]] = None,
) -> Tuple[Dict[str, Tuple[torch.utils.data.DataLoader,
                           torch.utils.data.DataLoader,
                           torch.utils.data.DataLoader]], int]:
    if tasks is None:
        tasks = ("clf", "simclr", "ae")
    tasks = set(tasks)

    if args.dataset.upper() == "CIFAR10":
        dataset_cls = CIFAR10
        n_classes = 10
    elif args.dataset.upper() == "CIFAR100":
        dataset_cls = CIFAR100
        n_classes = 100
    else:
        raise ValueError(f"Unknown dataset {args.dataset}")

    getter = DataloaderGetter(dataset=dataset_cls,data_dir=args.data_dir,valid_size=args.valid_size,random_state=42)
    loaders: Dict[str, Tuple] = {}

    # loaders pour classification
    if "clf" in tasks:
        train_clf, valid_clf, test_clf = getter.get_clf_loaders(
            batch_size=args.batch_size,
            label_percentage=args.label_percentage,
        )
        loaders["clf"] = (train_clf, valid_clf, test_clf)
        print(f"[DATA-CLF] Dataset = {args.dataset}, "
              f"train={len(train_clf.dataset)}, valid={len(valid_clf.dataset)}, test={len(test_clf.dataset)}")

    # loaders pour SimCLR 
    if "simclr" in tasks and hasattr(getter, "get_simclr_loaders"):
        augmentation_lookup = {
            "full": SIMCLR_AUG,
            "crop_color": SIMCLR_AUG_CROP_COLOR,
            "crop": SIMCLR_AUG_CROP,
            "color": SIMCLR_AUG_COLOR
        }
        augmentation = augmentation_lookup[args.augmentation]
        train_s, valid_s, test_s = getter.get_simclr_loaders(args.batch_size, augmentation)
        loaders["simclr"] = (train_s, valid_s, test_s)
        print(f"[DATA-SIMCLR] Dataset = {args.dataset}, Augmentation = {args.augmentation}, "
              f"train={len(train_s.dataset)}, valid={len(valid_s.dataset)}, test={len(test_s.dataset)}")

    # loaders pour Autoencoder 
    if "ae" in tasks and hasattr(getter, "get_autoencoder_loaders"):
        train_ae, valid_ae, test_ae = getter.get_autoencoder_loaders(batch_size=args.batch_size)
        loaders["ae"] = (train_ae, valid_ae, test_ae)
        print(f"[DATA-AE] Dataset = {args.dataset}, "
              f"train={len(train_ae.dataset)}, valid={len(valid_ae.dataset)}, test={len(test_ae.dataset)}")

    return loaders, n_classes


# Boucle d'entraînement générique
def run_training_loop(model: TrainableModel, train_loader,valid_loader,
    test_loader,                         # peut être None pour l'encodeur non supervisé
    args: argparse.Namespace, exp_name: str,
    eval_fn: Optional[Callable] = evaluate_topk,   # None si pas d'évaluation
    ):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"[{exp_name.upper()}] Using device {device}")

    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.plot_path, exist_ok=True)

    model_path = os.path.join(args.model_dir, f"{exp_name}_model.pth")
    history_path = os.path.join(args.model_dir, f"{exp_name}_history.csv")

    # load model or train
    if os.path.exists(model_path) and (not args.ignore_cache):
        model.load_state_dict(torch.load(model_path, map_location=device))
        history = pd.read_csv(history_path).to_dict("list")
        print(f"[{exp_name.upper()}] Loaded existing model and history from cache.")
    else:
        print(f"[{exp_name.upper()}] Starting training for {args.epochs} epochs...")

        history = model.train_and_validate(train_loader=train_loader,valid_loader=valid_loader,epochs=args.epochs,
                                           lr=args.lr,patience=args.es_patience,min_delta=args.es_min_delta,device=device,verbose=True)
        torch.save(model.state_dict(), model_path)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(f"[{exp_name.upper()}] Model saved to {model_path}")
        print(f"[{exp_name.upper()}] History saved to {history_path}")

    # plots
    plot_prefix = os.path.join(args.plot_path, exp_name)
    plot_history(history, plot_prefix)

    # evaluation pour la classification
    acc1 = acc5 = None
    if (test_loader is not None) and (eval_fn is not None):
        acc1, acc5 = eval_fn(model, test_loader, device, k=5)
        print(f"[{exp_name.upper()}][TEST] Top-1 accuracy = {acc1:.4f}, Top-5 accuracy = {acc5:.4f}")

        acc_csv = os.path.join(args.plot_path, "accuracies_summary.csv")
        append_accuracies_csv(exp_name, acc1, acc5, acc_csv)

    return acc1, acc5, history
