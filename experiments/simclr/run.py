# experiments/simclr/run_simclr.py

import copy
import torch
from experiments.simclr.model import SimCLR
from models.classifier import BaseClassifier
from experiments.base_pipeline import (load_args_with_config,build_dataloaders,run_training_loop)
from evaluation_utils import plot_cossim

def run_simclr_pretraining(args, loaders, device):
    train_simclr, valid_simclr, test_simclr = loaders["simclr"]
    simclr = SimCLR(projection_dim=args.z_dim,projection_hidden=args.h_dim)
    print(f"[SIMCLR] Model created with h_dim={args.h_dim}, z_dim={args.z_dim}")
    simclr_args = copy.deepcopy(args)
    simclr_args.epochs = args.simclr_epochs
    simclr_args.lr = args.simclr_lr
    exp_name_simclr = "simclr_pretrain"
    _, _, history = run_training_loop(model=simclr,train_loader=train_simclr,valid_loader=valid_simclr,test_loader=None, args=simclr_args,
        exp_name=exp_name_simclr,eval_fn=None)
    simclr.to(device)
    return simclr, history

def run_simclr_plots(args, simclr, test_simclr, device):
    X_aug1, X_aug2, _ = next(iter(test_simclr))
    X_aug1, X_aug2 = X_aug1.to(device), X_aug2.to(device)

    plot_cossim(args,simclr=simclr,X_aug1=X_aug1,X_aug2=X_aug2,filename="cos_sim_fullbatch.svg")
    plot_cossim(args,simclr=simclr,X_aug1=X_aug1,X_aug2=X_aug2,filename="cos_sim_images.svg",plot_figs=True)


def run_classifier(args, simclr, loaders, n_classes):
    train_clf, valid_clf, test_clf = loaders["clf"]
    pct_str = int(round(args.label_percentage * 100))
    if args.clf_mode == "aug_eval":
        classifier = BaseClassifier(encoder=simclr.encoder.cpu(),hidden_dims=[],n_classes=n_classes,freeze_encoder=True)
        print("[SIMCLR] Linear evaluation model setup for augmentation evaluation")
    else:
        classifier = BaseClassifier(encoder=simclr.encoder.cpu(),hidden_dims=tuple(args.clf_dims),n_classes=n_classes,freeze_encoder=True)
        print("[SIMCLR] Classifier with (encoder frozen) created")
    clf_args = copy.deepcopy(args)
    clf_args.epochs = args.clf_epochs
    clf_args.lr = args.clf_lr
    exp_name_clf = f"simclr_frozen_{pct_str}%"
    run_training_loop(model=classifier,train_loader=train_clf,valid_loader=valid_clf,test_loader=test_clf,args=clf_args,exp_name=exp_name_clf,
    )
    return classifier


def run_finetune(args, classifier, loaders, n_classes):
    train_clf, valid_clf, test_clf = loaders["clf"]
    pct_str = int(round(args.label_percentage * 100))
    classifier.unfreeze_encoder()
    print("[SIMCLR] Fine-tuning: encoder unfrozen ")

    ft_args = copy.deepcopy(args)
    ft_args.epochs = args.ft_epochs
    ft_args.lr = args.ft_lr

    exp_name_ft = f"simclr_finetune_{pct_str}%"

    run_training_loop(model=classifier,train_loader=train_clf,valid_loader=valid_clf,test_loader=test_clf,args=ft_args,exp_name=exp_name_ft)
    return classifier


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SIMCLR] Using device {device}")
    clf_mode = getattr(args, "clf_mode", "finetune")     # "none" | "linear" | "finetune"
    modes = ["simclr"]
    if clf_mode != "none":
        modes.append("clf")
    loaders, n_classes = build_dataloaders(args, tasks=modes)
    _, _, test_simclr = loaders["simclr"]

    simclr, _ = run_simclr_pretraining(args, loaders, device)

    run_simclr_plots(args, simclr, test_simclr, device)

    if clf_mode == "none":
        return

    classifier = None
    if clf_mode in ("frozen", "finetune", "aug_eval"):
        classifier = run_classifier(args, simclr, loaders, n_classes)
        if clf_mode == "frozen" or clf_mode == "aug_eval":
            return

        run_finetune(args, classifier, loaders, n_classes)

if __name__ == "__main__":
    # python -m experiments.simclr.run --params experiments/simclr/config.json
    args = load_args_with_config("experiments/simclr/config.json")
    main(args)

# "clf_mode": "none" #prétrain + plots (pas de classifier) 
# "clf_mode": "frozen" #Prétrain + classifier with encoder frozen 
# "clf_mode": "finetune" # finetune the whole model
# "clf_mode": "aug_eval" # évaluation linéaire de l'augmentation
