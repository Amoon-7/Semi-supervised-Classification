import os
import json
import argparse
import pandas as pd
import torch
from torchvision.datasets import CIFAR10, CIFAR100

from autoencoder.auto_encoder import AutoEncoder
from data import DataloaderGetter
from base_models import BaseClassifier
from autoencoder.autoencoder_utils import (
    plot_ae_history,
    plot_clf_history,
    evaluate_topk,
    append_accuracies_csv,
    plot_reconstructions
)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AUTOENCODER] Using device {device}")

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

    train_ae, valid_ae, test_ae = getter.get_autoencoder_loaders(
        batch_size=args.batch_size,
        label_percentage=args.label_percentage,
    )
    train_clf, valid_clf, test_clf = getter.get_clf_loaders(
        batch_size=args.batch_size,
        label_percentage=args.label_percentage,
    )

    print(
        f"[DATA] Dataset = {args.dataset}, "
        f"train_ae={len(train_ae.dataset)}, valid_ae={len(valid_ae.dataset)}, "
        f"test_ae={len(test_ae.dataset)}"
    )

    # paths & cache dirs
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.plot_path, exist_ok=True)

    # Phase 1: AutoEncoder training
    print("\n=== Phase 1: Training AutoEncoder ===")
    autoencoder = AutoEncoder()
    
    model_path_ae = os.path.join(args.model_dir, "autoencoder.pth")
    history_path_ae = os.path.join(args.model_dir, "ae_history.csv")
    
    if os.path.exists(model_path_ae) and (not args.ignore_cache):
        autoencoder.load_state_dict(torch.load(model_path_ae, map_location=device))
        history_ae = pd.read_csv(history_path_ae).to_dict("list")
        print(f"[AUTOENCODER] AutoEncoder weights loaded from {model_path_ae}")
    else:
        print(f"[AUTOENCODER] Starting training for {args.ae_epochs} epochs...")
        history_ae = autoencoder.train_and_validate(
            train_ae, 
            valid_ae, 
            epochs=args.ae_epochs, 
            lr=args.ae_lr, 
            device=device
        )
        torch.save(autoencoder.state_dict(), model_path_ae)
        pd.DataFrame(history_ae).to_csv(history_path_ae, index=False)
        print(f"[AUTOENCODER] AutoEncoder weights saved to {model_path_ae}")
        print(f"[AUTOENCODER] History saved to {history_path_ae}")

    # plots for autoencoder
    plot_prefix_ae = os.path.join(args.plot_path, "ae")
    plot_ae_history(history_ae, plot_prefix_ae)

    # plot reconstructions
    reconstruction_path = os.path.join(args.plot_path, "ae_reconstructions.png")
    plot_reconstructions(autoencoder, test_ae, device, reconstruction_path, n_samples=8)

    # Phase 2: Classifier training (frozen encoder)
    print("\n=== Phase 2: Training Classification Head (Frozen Encoder) ===")
    
    model_path_clf = os.path.join(args.model_dir, "ae_classifier.pth")
    history_path_clf = os.path.join(args.model_dir, "ae_history_clf.csv")
    n_classes = 10 if args.dataset.upper() == "CIFAR10" else 100
    
    classifier = BaseClassifier(
        encoder=autoencoder.encoder.cpu(),
        hidden_dims=tuple(args.clf_dims),
        n_classes=n_classes,
        freeze_encoder=True,
    )

    if os.path.exists(model_path_clf) and (not args.ignore_cache):
        classifier.load_state_dict(torch.load(model_path_clf, map_location=device))
        history = pd.read_csv(history_path_clf).to_dict("list")
        print(f"[CLASSIFIER] Classifier weights loaded from {model_path_clf}")
    else:
        print(f"[CLASSIFIER] Starting training for {args.clf_epochs} epochs...")
        history = classifier.train_and_validate(
            train_loader=train_clf,
            valid_loader=valid_clf,
            epochs=args.clf_epochs,
            lr=args.clf_lr,
            patience=args.es_patience,
            min_delta=args.es_min_delta,
            device=device,
            verbose=True,
        )
        torch.save(classifier.state_dict(), model_path_clf)
        pd.DataFrame(history).to_csv(history_path_clf, index=False)
        print(f"[CLASSIFIER] Classifier weights saved to {model_path_clf}")
        print(f"[CLASSIFIER] History saved to {history_path_clf}")

    # plots
    plot_prefix = os.path.join(args.plot_path, "ae_clf")
    plot_clf_history(history, plot_prefix)

    # test
    acc1, acc5 = evaluate_topk(classifier, test_clf, device, k=5)
    print(f"[TEST] Frozen Encoder - Top-1 accuracy = {acc1:.4f}, Top-5 accuracy = {acc5:.4f}")

    acc_csv = os.path.join(args.plot_path, "ae_accuracies.csv")
    append_accuracies_csv("ae_clf_frozen", acc1, acc5, acc_csv)

    # Phase 3: Fine-tuning (unfrozen encoder)
    print("\n=== Phase 3: Fine-tuning (Encoder + Classification Head) ===")
    
    model_path_ft = os.path.join(args.model_dir, "ae_classifier_ft.pth")
    history_path_ft = os.path.join(args.model_dir, "ae_history_clf_ft.csv")
    
    if os.path.exists(model_path_ft) and (not args.ignore_cache):
        classifier.load_state_dict(torch.load(model_path_ft, map_location=device))
        history = pd.read_csv(history_path_ft).to_dict("list")
        print(f"[FINE-TUNE] Fine-tuned weights loaded from {model_path_ft}")
    else:
        classifier.unfreeze_encoder()
        print(f"[FINE-TUNE] Starting fine-tuning for {args.ft_epochs} epochs...")
        history = classifier.train_and_validate(
            train_loader=train_clf,
            valid_loader=valid_clf,
            epochs=args.ft_epochs,
            lr=args.ft_lr,
            patience=args.es_patience,
            min_delta=args.es_min_delta,
            device=device,
            verbose=True,
        )
        torch.save(classifier.state_dict(), model_path_ft)
        pd.DataFrame(history).to_csv(history_path_ft, index=False)
        print(f"[FINE-TUNE] Fine-tuned weights saved to {model_path_ft}")
        print(f"[FINE-TUNE] History saved to {history_path_ft}")

    # plots
    plot_prefix = os.path.join(args.plot_path, "ae_clf_ft")
    plot_clf_history(history, plot_prefix)

    # test
    acc1, acc5 = evaluate_topk(classifier, test_clf, device, k=5)
    print(f"[TEST] Fine-tuned - Top-1 accuracy = {acc1:.4f}, Top-5 accuracy = {acc5:.4f}")

    append_accuracies_csv("ae_clf_finetuned", acc1, acc5, acc_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="autoencoder/params_config/autoencoder.json",
    )

    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--data_dir", type=str)
    parser.add_argument("--model_dir", type=str)
    parser.add_argument("--plot_path", type=str)
    parser.add_argument("--dataset", type=str)
    parser.add_argument("--valid_size", type=float)
    parser.add_argument("--label_percentage", type=float)
    parser.add_argument("--clf_dims", type=int, nargs="+")
    parser.add_argument("--ae_epochs", type=int)
    parser.add_argument("--ae_lr", type=float)
    parser.add_argument("--clf_epochs", type=int)
    parser.add_argument("--clf_lr", type=float)
    parser.add_argument("--ft_epochs", type=int)
    parser.add_argument("--ft_lr", type=float)
    parser.add_argument("--es_patience", type=int)
    parser.add_argument("--es_min_delta", type=float)
    parser.add_argument("--ignore_cache", action="store_true")

    cli_args = parser.parse_args()

    with open(cli_args.config, "r") as f:
        config_defaults = json.load(f)

    final_args_dict = config_defaults.copy()
    for k, v in vars(cli_args).items():
        if k == "config":
            continue
        if v is not None:
            final_args_dict[k] = v

    args = argparse.Namespace(**final_args_dict)

    main(args)