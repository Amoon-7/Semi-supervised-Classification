# supervised/run_cnn_supervised.py

import argparse
from models.encoder import BaseEncoder
from models.classifier import  BaseClassifier
from experiments.base_pipeline import load_args_with_config, build_dataloaders, run_training_loop

def main(args: argparse.Namespace):
    loaders, n_classes = build_dataloaders(args, tasks=["clf"])
    train_clf, valid_clf, test_clf = loaders["clf"]

    encoder = BaseEncoder()
    model = BaseClassifier(encoder=encoder,hidden_dims=tuple(args.clf_dims),n_classes=n_classes,freeze_encoder=False)

    pct_str = int(round(args.label_percentage * 100))
    exp_name = f"cnn_supervised_{pct_str}%"

    run_training_loop(model=model,train_loader=train_clf,valid_loader=valid_clf,test_loader=test_clf,args=args,exp_name=exp_name)

if __name__ == "__main__":
    args = load_args_with_config("experiments/supervised/config.json")
    main(args)
