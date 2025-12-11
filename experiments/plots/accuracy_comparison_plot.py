import os
import re
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def extract_pct(label: str) -> int:
    match = re.search(r"(\d+)%", label)
    return int(match.group(1)) if match else None

def detect_model_origin(csv_path: str) -> str:
    name = os.path.basename(csv_path).lower()
    if "supervised" in name:
        return "Supervised"
    if "ae" in name:
        return "AutoEncoder"
    if "simclr" in name:
        return "SimCLR"
    return "Model"


def load_accuracy_file(path: str, model_tag: str, metric_type: str):
    if not os.path.exists(path):
        print(f" Missing {path}")
        return None

    df = pd.read_csv(path)
    if metric_type == "top1":
        if "top1_acc" in df.columns:
            metric_col = "top1_acc"
        elif "accuracy" in df.columns:
            metric_col = "accuracy"
        else:
            print(f" No top1 column in {path}")
            return None
    else:  
        if "top5_acc" not in df.columns:
            print(f" No top5_acc column in {path}")
            return None
        metric_col = "top5_acc"

    results = []
    for _, row in df.iterrows():
        pct = extract_pct(row["name"])
        acc = row[metric_col]
        label = model_tag
        name = row["name"]

        if "ft" in name or "finetuned" in name:
            label += " (finetuned)"
        elif "frozen"  in name:
            label += " (frozen encoder)"
        results.append((pct, acc, label))

    return results


def plot_accuracy_curves(dataset: str, base_dir: str, save_path: str, metric_type: str):
    paths = {"Supervised": os.path.join(base_dir, dataset, "supervised_accuracies.csv"),"AutoEncoder": os.path.join(base_dir, dataset, "ae_accuracies.csv"),"SimCLR": os.path.join(base_dir, dataset, "simclr_accuracies.csv")}

    plt.figure(figsize=(8, 6))

    for model_tag, path in paths.items():
        entries = load_accuracy_file(path, model_tag, metric_type)
        if entries is None:
            continue
        entries.sort(key=lambda x: x[0])

        pcts = [e[0] for e in entries]
        accs = [e[1] for e in entries]
        labels = [e[2] for e in entries]

        for unique_label in sorted(set(labels)):
            xs = [pcts[i] for i in range(len(labels)) if labels[i] == unique_label]
            ys = [accs[i] for i in range(len(labels)) if labels[i] == unique_label]

            if xs:
                plt.plot(xs, ys, marker="o", label=unique_label)

    ylabel = "Top-1 Accuracy" if metric_type == "top1" else "Top-5 Accuracy"
    plt.xlabel("% labels")
    plt.xticks([1, 10, 25, 50, 75, 100])
    plt.ylabel(ylabel)
    plt.title(f" {ylabel} vs Label Percentage on {dataset}")
    plt.grid(True)
    plt.legend()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    print(f" saved plot at  {save_path}")
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default="results/plots/accuracies")
    parser.add_argument("--dataset", type=str, choices=["CIFAR10", "CIFAR100"], default="CIFAR100")
    parser.add_argument("--metric_type", type=str, choices=["top1", "top5"], default="top1")
    parser.add_argument("--save_path", type=str, default="results/plots/compare_acc/accuracy_plots.png")
    args = parser.parse_args()
    plot_accuracy_curves(dataset=args.dataset,base_dir=args.base_dir,save_path=args.save_path,metric_type=args.metric_type)
if __name__ == "__main__":
    main()
