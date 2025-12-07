# experiments/autoencoder/run_autoencoder.py

import os
import copy
import torch
from autoencoder.auto_encoder import AutoEncoder
from base_models import BaseClassifier
from experiments.base_pipeline import (load_args_with_config,build_dataloaders,run_training_loop)
from autoencoder.autoencoder_utils import plot_reconstructions

def run_ae_pretraining(args, loaders, device):
    train_ae, valid_ae, test_ae = loaders["ae"]
    autoencoder = AutoEncoder()
    print("[AE] AutoEncoder model created")
    ae_args = copy.deepcopy(args)
    ae_args.epochs = args.ae_epochs
    ae_args.lr = args.ae_lr
    exp_name_ae = "ae_pretrain"

    _, _, history = run_training_loop(model=autoencoder,train_loader=train_ae,valid_loader=valid_ae,test_loader=None,args=ae_args,exp_name=exp_name_ae,eval_fn=None)
    autoencoder.to(device)

    # Plots de reconstructions 
    if hasattr(args, "plot_path"):
        os.makedirs(args.plot_path, exist_ok=True)
        recon_path = os.path.join(args.plot_path, "ae_reconstructions.png")
    else:
        recon_path = "ae_reconstructions.png"
    plot_reconstructions(autoencoder=autoencoder,test_loader=test_ae,device=device,save_path=recon_path,n_samples=8) 
    return autoencoder, history

def run_classifier(args, encoder, loaders, n_classes):
    train_clf, valid_clf, test_clf = loaders["clf"]
    pct_str = int(round(args.label_percentage * 100))

    classifier = BaseClassifier(encoder=encoder,hidden_dims=tuple(args.clf_dims),n_classes=n_classes,freeze_encoder=True)
    print("[AE] Classifier (encoder frozen) created")
    clf_args = copy.deepcopy(args)
    clf_args.epochs = args.clf_epochs
    clf_args.lr = args.clf_lr
    exp_name_clf = f"ae_frozen_{pct_str}%"
    run_training_loop(model=classifier,train_loader=train_clf,valid_loader=valid_clf,test_loader=test_clf,args=clf_args,exp_name=exp_name_clf)
    return classifier

def run_finetune(args, classifier, loaders, n_classes):
    train_clf, valid_clf, test_clf = loaders["clf"]
    pct_str = int(round(args.label_percentage * 100))
    classifier.unfreeze_encoder()
    print("[AE] Fine-tuning (encoder unfrozen)")
    ft_args = copy.deepcopy(args)
    ft_args.epochs = args.ft_epochs
    ft_args.lr = args.ft_lr
    exp_name_ft = f"ae_finetune_{pct_str}%"
    run_training_loop(model=classifier,train_loader=train_clf,valid_loader=valid_clf,test_loader=test_clf,args=ft_args,exp_name=exp_name_ft)
    return classifier

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[AE] Using device {device}")
    # "none" | "frozen" | "finetune"
    clf_mode = getattr(args, "clf_mode", "finetune")
    tasks = ["ae"]
    if clf_mode != "none":
        tasks.append("clf")
    loaders, n_classes = build_dataloaders(args, tasks=tasks)
    # Prétrain AE
    autoencoder, _ = run_ae_pretraining(args, loaders, device)
    if clf_mode == "none":
        return
    classifier = run_classifier(args, autoencoder.encoder, loaders, n_classes)
    if clf_mode == "frozen":
        return
    run_finetune(args, classifier, loaders, n_classes)

if __name__ == "__main__":
    # Exemple d’appel :
    # python -m experiments.autoencoder.run_autoencoder  --params experiments/params_config/autoencoder.json
    args = load_args_with_config(
        "experiments/params_config/autoencoder.json"
    )
    main(args)

    # "clf_mode": "none"     # prétrain + plots reconstructions (pas de clf)
    # "clf_mode": "frozen"   # classifier avec  encoder gelé 
    # "clf_mode": "finetune" #  finetune whole model
