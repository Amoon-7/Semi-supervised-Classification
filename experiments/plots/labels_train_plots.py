import os
import re
import argparse
from typing import List
import pandas as pd
import matplotlib.pyplot as plt

def find_history_files(model_dir: str, prefix: str):
    files = []
    regex = re.compile(rf"^{re.escape(prefix)}(\d+)%_history\.csv$")

    for fname in os.listdir(model_dir):
        match = regex.match(fname)
        if match:
            pct = int(match.group(1))
            full_path = os.path.join(model_dir, fname)
            files.append((pct, full_path))

    files.sort(key=lambda x: x[0])
    return files

def plot_history(model_dir: str,prefix: str,history_columns: List[str],title: str | None = None,save_path: str | None = None):
    files = find_history_files(model_dir, prefix)
    if not files:
        print(f"No files with {prefix}")
        return
    if not history_columns:
        print(" columns not found")
        return

    n_cols = len(history_columns)
    fig, axes = plt.subplots(1, n_cols, figsize=(6*n_cols,4), squeeze=False)
    axes = axes[0]  

    for col_idx, col_name in enumerate(history_columns):
        ax = axes[col_idx]

        for pct, path in files:
            df = pd.read_csv(path)
            if col_name not in df.columns:
                print(f"Column {col_name} not in found")
                continue

            y = df[col_name].values
            x = range(1, len(y) + 1)
            label = f"{pct}% labels"
            ax.plot(x, y, label=label)

        ax.set_xlabel("Epoch")
        ax.set_ylabel(col_name)
        ax.set_title(col_name)
        ax.grid(True)
        # ax.set_yscale("log")   
        if col_idx == 0:
            ax.legend()

    if title is None:
        title = f"{prefix.rstrip('_')}"
    fig.suptitle(title)
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        print(f"plot Saved to {save_path}")
        plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",type=str,default="/models/supervised")
    parser.add_argument("--prefix",type=str,default="cnn_supervised_")
    parser.add_argument("--history_columns",type=str,nargs="+",default=["valid_score"])
    parser.add_argument("--save_path",type=str,default="plots/supervised/CIFAR100/supervised_training_curves.png")
    args = parser.parse_args()
    plot_history(model_dir=args.model_dir,prefix=args.prefix,history_columns=args.history_columns,save_path=args.save_path)

if __name__ == "__main__":
    main()
