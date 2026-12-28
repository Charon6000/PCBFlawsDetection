import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import matplotlib
# Without --show the plots are only saved to files
if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config
from ResNet_classificator import build_resnet_model
from preprocces import split_data, Standarize

# models
def build_resnet34():
    return build_resnet_model(Standarize(torch.zeros(3), torch.ones(3)))

# To compare your own model later: write a function that returns it (with the SAME structure as when it was saved)
# and add it here, then use  --arch my_cnn
ARCHS = {
    "resnet34": build_resnet34,
    # "my_cnn": build_my_cnn,
}


def load_model(path, arch, device):
    model = ARCHS[arch]()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()


# metrics
@torch.no_grad()
def predict_logits(model, dataset, device, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size)
    return torch.cat([model(x.to(device)).cpu() for x, _ in loader])


def compute_metrics(logits, y, n_classes):
    loss = F.cross_entropy(logits, y).item()
    pred = logits.argmax(dim=1)
    # confusion matrix: rows = true class, columns = predicted class
    cm = torch.bincount(y * n_classes + pred, minlength=n_classes ** 2).reshape(n_classes, n_classes).numpy()

    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)       # how many samples of every class exist
    predicted = cm.sum(axis=0)     # how many times every class was predicted
    # classes that do not exist in this split get nan (and are ignored in the averages)
    recall = np.where(support > 0, tp / np.maximum(support, 1), np.nan)
    precision = np.where(predicted > 0, tp / np.maximum(predicted, 1), np.nan)
    f1 = np.where((precision + recall) > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0.0)
    f1 = np.where(support > 0, f1, np.nan)

    return {
        "n": int(cm.sum()),
        "loss": loss,
        "accuracy": float(tp.sum() / cm.sum()),
        # balanced accuracy = mean recall of the classes, it is not fooled by a dominant class
        "balanced_accuracy": float(np.nanmean(recall)),
        "macro_f1": float(np.nanmean(f1)),
        "recall": recall.tolist(),
        "precision": precision.tolist(),
        "support": support.tolist(),
        "confusion_matrix": cm.tolist(),
    }


def check_duplicates(datasets):
    # Exact copies of a crop in two different splits = leak (the score is too optimistic).
    # Only IDENTICAL crops are found. Slightly changed copies (other brightness, a flip...) are not.
    hashes = {name: {hashlib.md5(x.numpy().tobytes()).hexdigest() for x in ds.X} for name, ds in datasets.items()}
    names = list(hashes)
    found = False
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = len(hashes[names[i]] & hashes[names[j]])
            if common:
                found = True
            print(f"  identical crops in {names[i]} and {names[j]}: {common}")
    if found:
        print("  WARNING: the same crops are in different splits, the valid/test score is too optimistic.")


# plots
def plot_confusion(cm, class_names, title, path):
    cm = np.array(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 3, 1.0 * len(class_names) + 2.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted class")
    ax.set_ylabel("true class")
    ax.set_title(title)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of the true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_split_accuracy(results, splits, path):
    # The gap between train and valid/test shows overfitting
    fig, ax = plt.subplots(figsize=(1.8 * len(splits) + 3, 4.5))
    width = 0.8 / len(results)
    for k, (name, res) in enumerate(results.items()):
        vals = [res[s]["accuracy"] for s in splits]
        bars = ax.bar(np.arange(len(splits)) + k * width, vals, width, label=name)
        ax.bar_label(bars, labels=[f"{v:.3f}" for v in vals], fontsize=8)
    ax.set_xticks(np.arange(len(splits)) + width * (len(results) - 1) / 2, splits)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.08)
    ax.set_title("Accuracy per split (a big train vs valid/test gap = overfitting)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_per_class_recall(results, split, class_names, path):
    fig, ax = plt.subplots(figsize=(1.4 * len(class_names) + 3, 4.5))
    width = 0.8 / len(results)
    for k, (name, res) in enumerate(results.items()):
        vals = np.nan_to_num(np.array(res[split]["recall"], dtype=float))
        bars = ax.bar(np.arange(len(class_names)) + k * width, vals, width, label=name)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=7)
    support = next(iter(results.values()))[split]["support"]
    ax.set_xticks(np.arange(len(class_names)) + width * (len(results) - 1) / 2,
                  [f"{c}\n(n={int(n)})" for c, n in zip(class_names, support)])
    ax.set_ylabel("recall (share of the class found)")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Recall per class, {split} split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def plot_errors(dataset, logits, class_names, n_show, title, path):
    probs = logits.softmax(dim=1)
    pred = probs.argmax(dim=1)
    wrong = (pred != dataset.Y).nonzero().flatten()
    if len(wrong) == 0:
        print("  no misclassified samples, no error plot")
        return None
    # the most confident mistakes first, they are the most suspicious (wrong label? shortcut?)
    conf = probs[wrong, pred[wrong]]
    wrong = wrong[conf.argsort(descending=True)][:n_show]

    cols = min(4, len(wrong))
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, wrong.tolist()):
        ax.imshow(dataset.X[i].permute(1, 2, 0).numpy())
        ax.set_title(f"true: {class_names[int(dataset.Y[i])]}\npred: {class_names[int(pred[i])]} ({probs[i, pred[i]]:.0%})", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return fig


def safe_name(name):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def print_table(results, splits):
    print(f"\n{'model':<24}{'split':<8}{'n':>6}{'loss':>9}{'acc':>9}{'bal.acc':>9}{'macroF1':>9}")
    for name, res in results.items():
        for s in splits:
            m = res[s]
            print(f"{name:<24}{s:<8}{m['n']:>6}{m['loss']:>9.4f}{m['accuracy']:>9.4f}{m['balanced_accuracy']:>9.4f}{m['macro_f1']:>9.4f}")
        if "train" in res and "valid" in res:
            print(f"{'':<24}train - valid accuracy gap: {res['train']['accuracy'] - res['valid']['accuracy']:+.4f}")
    if len(results) > 1:
        ref = "test" if "test" in splits else splits[-1]
        best = max(results, key=lambda n: results[n][ref]["accuracy"])
        print(f"\nBest accuracy on {ref}: {best} ({results[best][ref]['accuracy']:.4f})")


def main():
    p = argparse.ArgumentParser(description="Test and compare trained PCB defect classifiers.")
    p.add_argument("--models", nargs="+", required=True, help="paths to the checkpoints (.pt), more than one = comparison")
    p.add_argument("--names", nargs="+", help="names of the models in the plots (default: file names)")
    p.add_argument("--arch", nargs="+", default=["resnet34"], choices=list(ARCHS),
                   help="architecture of the models: one value for all or one per model")
    p.add_argument("--splits", nargs="+", default=["train", "valid", "test"], choices=["train", "valid", "test"])
    p.add_argument("--main-split", default="test", choices=["train", "valid", "test"],
                   help="split used for the confusion matrix, per-class recall and the error plot")
    p.add_argument("--class-names", nargs="+", help=f"{config.NUM_CLASSES} names of the classes (default: class 0, class 1...)")
    p.add_argument("--errors", type=int, default=16, help="how many misclassified crops to draw (0 = none)")
    p.add_argument("--out", type=Path, default=Path("check_results"), help="folder for plots and metrics.json")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--check-duplicates", action="store_true", help="look for identical crops in different splits")
    p.add_argument("--show", action="store_true", help="also open the plots in windows")
    args = p.parse_args()

    n_models = len(args.models)
    names = args.names or [Path(m).stem for m in args.models]
    if len(names) != n_models:
        p.error("--names must have as many values as --models")
    if len(set(names)) != len(names):
        names = [f"{n}_{i}" for i, n in enumerate(names)]
    archs = args.arch * n_models if len(args.arch) == 1 else args.arch
    if len(archs) != n_models:
        p.error("--arch must have one value or as many values as --models")
    class_names = args.class_names or [f"class {i}" for i in range(config.NUM_CLASSES)]
    if len(class_names) != config.NUM_CLASSES:
        p.error(f"--class-names needs exactly {config.NUM_CLASSES} values")
    splits = list(dict.fromkeys(args.splits + [args.main_split]))
    splits = [s for s in ("train", "valid", "test") if s in splits]

    args.out.mkdir(parents=True, exist_ok=True)
    device = config.get_device()
    print(f"Device: {device}")

    train_data, valid_data, test_data = split_data()
    datasets = {"train": train_data, "valid": valid_data, "test": test_data}
    # evaluation without augmentation, also for the train split
    for ds in datasets.values():
        ds.augment = False

    if args.check_duplicates:
        print("\nLooking for identical crops in different splits:")
        check_duplicates(datasets)

    results, all_logits = {}, {}
    for name, path, arch in zip(names, args.models, archs):
        print(f"\nModel '{name}' ({arch}) from {path}")
        model = load_model(path, arch, device)
        results[name], all_logits[name] = {}, {}
        for s in splits:
            logits = predict_logits(model, datasets[s], device, args.batch_size)
            results[name][s] = compute_metrics(logits, datasets[s].Y, config.NUM_CLASSES)
            all_logits[name][s] = logits

    print_table(results, splits)

    # ---- plots
    figures = []
    for name in names:
        figures.append(plot_confusion(results[name][args.main_split]["confusion_matrix"], class_names,
                                      f"{name}: confusion matrix, {args.main_split} split",
                                      args.out / f"{safe_name(name)}_confusion_{args.main_split}.png"))
        if args.errors > 0:
            fig = plot_errors(datasets[args.main_split], all_logits[name][args.main_split], class_names, args.errors,
                              f"{name}: most confident mistakes, {args.main_split} split",
                              args.out / f"{safe_name(name)}_errors_{args.main_split}.png")
            if fig is not None:
                figures.append(fig)
    figures.append(plot_split_accuracy(results, splits, args.out / "compare_split_accuracy.png"))
    figures.append(plot_per_class_recall(results, args.main_split, class_names,
                                         args.out / f"compare_per_class_recall_{args.main_split}.png"))

    with open(args.out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nPlots and metrics.json saved to: {args.out.resolve()}")

    if args.show:
        plt.show()
    else:
        for fig in figures:
            plt.close(fig)


if __name__ == "__main__":
    main()