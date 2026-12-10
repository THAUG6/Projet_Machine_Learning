"""Compare the SVM, random forest and MLP results saved in results/*.json by the
training scripts: accuracy, number of parameters, operations per inference, latency."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

import commonDatabase as cd

MODELS = [("svm", "SVM"), ("forest", "Random forest"), ("mlp", "MLP")]
TARGET_ACCURACY = 0.90

METRICS = [
    ("accuracy", "Test accuracy (%)", False, lambda v: v * 100),
    ("n_parameters", "Parameters", True, None),
    ("ops_per_inference", "Operations per window", True, None),
    ("latency_single_ms", "Latency, 1 window (ms)", True, None),
]


def load_results():
    results = {}
    for key, label in MODELS:
        path = os.path.join(cd.RESULTS_DIR, f"{key}.json")
        if os.path.exists(path):
            with open(path) as f:
                results[label] = json.load(f)
        else:
            print(f"Missing {path}: run the {label} training script first.")
    return results


def print_table(results):
    header = (f"{'Model':<15}{'Accuracy':>10}{'Parameters':>14}{'Ops/window':>14}"
              f"{'Latency 1 (ms)':>16}{'Batch (us/win)':>16}{'Train (s)':>11}")
    print(header)
    print("-" * len(header))
    for label, r in results.items():
        flag = "" if r["accuracy"] >= TARGET_ACCURACY else " *"
        print(f"{label:<15}{r['accuracy'] * 100:>9.2f}%{r['n_parameters']:>14,}"
              f"{r['ops_per_inference']:>14,.0f}{r['latency_single_ms']:>16.3f}"
              f"{r['latency_batch_us']:>16.2f}{r['train_time_s']:>11.1f}{flag}")
    print(f"* below the {TARGET_ACCURACY * 100:.0f} % target")

    settings = {(tuple(r["train_players"]), tuple(r["test_players"]),
                 r["include_solo"]) for r in results.values()}
    if len(settings) > 1:
        print("\nWarning: the models were not trained with the same split/features:")
        for label, r in results.items():
            print(f"  {label}: train {r['train_players']} test {r['test_players']} "
                  f"solo={r['include_solo']}")


def plot(results):
    labels = list(results)
    colors = ["#4C72B0", "#55A868", "#C44E52"][: len(labels)]
    fig, axes = plt.subplots(1, len(METRICS) + 1, figsize=(4 * (len(METRICS) + 1), 4.5))

    for ax, (key, title, log, transform) in zip(axes, METRICS):
        values = [results[m][key] for m in labels]
        if transform:
            values = [transform(v) for v in values]
        ax.bar(labels, values, color=colors)
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        if key == "accuracy":
            ax.axhline(TARGET_ACCURACY * 100, color="black", linestyle="--", linewidth=1)
            ax.set_ylim(0, 100)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.3g}", (i, v), ha="center", va="bottom", fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    # Per-class accuracy, to show which chords drag each model down.
    ax = axes[-1]
    x = np.arange(len(cd.CLASS_NAMES))
    for label, color in zip(labels, colors):
        per_class = results[label]["per_class_accuracy"]
        ax.plot(x, [np.nan if per_class[c] is None else per_class[c] * 100
                    for c in cd.CLASS_NAMES], "o-", color=color, ms=3, label=label)
    ax.set_xticks(x, cd.CLASS_NAMES, rotation=90, fontsize=6)
    ax.set_title("Accuracy per class (%)")
    ax.legend(fontsize=7)

    fig.tight_layout()
    path = os.path.join(cd.RESULTS_DIR, "comparison.png")
    fig.savefig(path, dpi=150)
    print(f"\nSaved {path}")


def plot_confusion(results):
    """Row-normalised confusion matrix (% of each true class) for every model."""
    labels = list(results)
    fig, axes = plt.subplots(1, len(labels), figsize=(8 * len(labels), 7.5))
    axes = np.atleast_1d(axes)
    ticks = np.arange(len(cd.CLASS_NAMES))
    for ax, label in zip(axes, labels):
        cm = np.array(results[label]["confusion_matrix"], dtype=float)
        cm = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i, j in zip(*np.nonzero(cm >= 10)):  # label the cells that matter
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=5,
                    color="white" if cm[i, j] > 60 else "black")
        ax.set_xticks(ticks, cd.CLASS_NAMES, rotation=90, fontsize=7)
        ax.set_yticks(ticks, cd.CLASS_NAMES, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{label} ({results[label]['accuracy'] * 100:.1f} %)")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="% of true class")
    path = os.path.join(cd.RESULTS_DIR, "confusion_matrices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")


def main():
    results = load_results()
    if not results:
        return
    print_table(results)
    plot(results)
    plot_confusion(results)
    plt.show()


if __name__ == "__main__":
    main()
