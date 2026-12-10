"""Compare the SVM, random forest and MLP trained on the isolated-chords dataset
(isolated_chords/results/*.json): window and clip accuracy, parameters, operations,
latency, per-class accuracy and confusion matrices."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

import isolatedDatabase as idb

MODELS = [("svm", "SVM"), ("forest", "Random forest"), ("mlp", "MLP")]
COLORS = ["#4C72B0", "#55A868", "#C44E52"]
TARGET = 0.90
METRICS = [
    ("accuracy", "Window accuracy (%)", False, lambda v: v * 100),
    ("clip_accuracy", "Clip accuracy (%)", False, lambda v: v * 100),
    ("n_parameters", "Parameters", True, None),
    ("ops_per_inference", "Operations per window", True, None),
    ("latency_single_ms", "Latency, 1 window (ms)", True, None),
]


def load_results():
    results = {}
    for key, label in MODELS:
        path = os.path.join(idb.RESULTS_DIR, f"{key}.json")
        if os.path.exists(path):
            with open(path) as f:
                results[label] = json.load(f)
        else:
            print(f"Missing {path}: run its training script first.")
    return results


def print_table(results):
    header = (f"{'Model':<15}{'Window acc.':>12}{'Clip acc.':>11}{'Parameters':>14}"
              f"{'Ops/window':>14}{'Latency 1 (ms)':>16}{'Train (s)':>11}")
    print(header)
    print("-" * len(header))
    for label, r in results.items():
        print(f"{label:<15}{r['accuracy'] * 100:>11.2f}%{r['clip_accuracy'] * 100:>10.2f}%"
              f"{r['n_parameters']:>14,}{r['ops_per_inference']:>14,.0f}"
              f"{r['latency_single_ms']:>16.3f}{r['train_time_s']:>11.1f}")
    print(f"Clip accuracy = majority vote of a clip's windows; target {TARGET * 100:.0f} %.")


def plot(results):
    labels = list(results)
    fig = plt.figure(figsize=(20, 8.5))
    grid = fig.add_gridspec(2, len(METRICS))
    for k, (key, title, log, transform) in enumerate(METRICS):
        ax = fig.add_subplot(grid[0, k])
        values = [results[m][key] for m in labels]
        if transform:
            values = [transform(v) for v in values]
        ax.bar(labels, values, color=COLORS[: len(labels)])
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 100)
            ax.axhline(TARGET * 100, color="black", ls="--", lw=1)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.3g}", (i, v), ha="center", va="bottom", fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    ax = fig.add_subplot(grid[1, :])
    x = np.arange(len(idb.CLASS_NAMES))
    for label, color in zip(labels, COLORS):
        per_class = results[label]["per_class_accuracy"]
        ax.plot(x, [np.nan if per_class[c] is None else per_class[c] * 100
                    for c in idb.CLASS_NAMES], "o-", color=color, ms=3, label=label)
    ax.set_xticks(x, idb.CLASS_NAMES, rotation=90, fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_title("Window accuracy per class (%)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(idb.RESULTS_DIR, "comparison.png")
    fig.savefig(path, dpi=150)
    print(f"\nSaved {path}")


def plot_confusion(results):
    labels = list(results)
    fig, axes = plt.subplots(1, len(labels), figsize=(8 * len(labels), 7.5))
    axes = np.atleast_1d(axes)
    ticks = np.arange(len(idb.CLASS_NAMES))
    for ax, label in zip(axes, labels):
        cm = np.array(results[label]["confusion_matrix"], dtype=float)
        cm = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for i, j in zip(*np.nonzero(cm >= 10)):
            ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=5,
                    color="white" if cm[i, j] > 60 else "black")
        ax.set_xticks(ticks, idb.CLASS_NAMES, rotation=90, fontsize=7)
        ax.set_yticks(ticks, idb.CLASS_NAMES, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{label} (windows {results[label]['accuracy'] * 100:.1f} %, "
                     f"clips {results[label]['clip_accuracy'] * 100:.1f} %)")
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="% of true class")
    path = os.path.join(idb.RESULTS_DIR, "confusion_matrices.png")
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
