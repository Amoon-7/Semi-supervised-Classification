# experiments/plot_compare_strategies.py

import os
import argparse
from typing import Dict
import pandas as pd
import matplotlib.pyplot as plt

def build_history_paths(base_dir: str,dataset: str,pct: int) -> Dict[str, str]:
    pct_str = f"{pct}%"
    paths = {"supervised": os.path.join(base_dir, "supervised", dataset, f"cnn_supervised_{pct_str}_history.csv"),
        "ae": os.path.join(base_dir, "autoencoder", dataset, "classifier", f"ae_{pct_str}_history.csv"),
        "ae_ft": os.path.join(base_dir, "autoencoder", dataset, "finetuning", f"ae_ft_{pct_str}_history.csv"),
        "simclr_cls": os.path.join(base_dir, "simclr", dataset, "classifier", f"simclr_{pct_str}_history.csv"),
        "simclr_ft": os.path.join(base_dir, "simclr", dataset, "finetuning", f"simclr_ft_{pct_str}_history.csv")}
    return paths


def plot_compare_for_pct(base_dir: str,dataset: str,pct: int,metric: str,save_dir: str):
    paths = build_history_paths(base_dir, dataset, pct)
    plt.figure(figsize=(7, 5))
    plots = False
    for method_name, csv_path in paths.items():
        if not os.path.exists(csv_path):
            print(f"Missing history for {method_name}: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        if metric not in df.columns:
            print(f"[{pct}%] {metric} not found available cols: {list(df.columns)}")
            continue

        y = df[metric].values
        x = range(1, len(y) + 1)
        label = {"supervised": "Supervised","ae": "AE (linear)","ae_ft": "AE (finetune)","simclr_cls": "SimCLR (linear)","simclr_ft": "SimCLR (finetune)",}.get(method_name, method_name)

        plt.plot(x, y, label=label)
        plots = True

    if not plots:
        print(f"{pct}% No curves plotted !!")
        plt.close()
        return
    
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"{dataset} : {pct}% labels with {metric}")
    plt.grid(True)
    plt.legend()
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{dataset}_{pct}pct_{metric}.png")
    plt.savefig(save_path)
    print(f"Saved plot at {save_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir",type=str,default="results/models/histories")
    parser.add_argument("--dataset",type=str,default="CIFAR100",choices=["CIFAR10", "CIFAR100"],help="Dataset name")
    parser.add_argument("--pcts",type=int,nargs="+",default=[1,10,25, 50, 75, 100],)
    parser.add_argument("--metric",type=str,default="valid_acc",help="Metric column ")
    parser.add_argument("--save_dir",type=str,default="results/plots/train")
    args = parser.parse_args()
    print(f"Comparing strategies for dataset: {args.dataset} in {args.base_dir}")

    for pct in args.pcts:
        plot_compare_for_pct(base_dir=args.base_dir,dataset=args.dataset,pct=pct,metric=args.metric,save_dir=args.save_dir)
if __name__ == "__main__":
    main()
