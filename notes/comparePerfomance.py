"""Compare the note-prediction SVM, random forest and MLP saved in notes/results/*.json:
F1, frame accuracy, parameters, operations per window, latency, and F1 per note."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

import notesDatabase as nd

MODELS = [("svm", "SVM"), ("forest", "Random forest"), ("mlp", "MLP")]
COLORS = ["#4C72B0", "#55A868", "#C44E52"]

METRICS = [
    ("f1", "F1 (%)", False, lambda v: v * 100),
    ("accuracy", "Frame accuracy (%)", False, lambda v: v * 100),
    ("n_parameters", "Parameters", True, None),
    ("ops_per_inference", "Operations per window", True, None),
    ("latency_single_ms", "Latency, 1 window (ms)", True, None),
]


def load_results():
    results = {}
    for key, label in MODELS:
        path = os.path.join(nd.RESULTS_DIR, f"{key}.json")
        if os.path.exists(path):
            with open(path) as f:
                results[label] = json.load(f)
        else:
            print(f"Missing {path}: run notes/{key if key != 'mlp' else 'MLP'}"
                  f"Training.py first.")
    return results


def print_table(results):
    header = (f"{'Model':<15}{'F1':>8}{'Prec.':>8}{'Recall':>8}{'Acc.':>8}{'Exact':>8}"
              f"{'Parameters':>13}{'Ops/window':>13}{'Lat. 1 (ms)':>13}{'Train (s)':>11}")
    print(header)
    print("-" * len(header))
    for label, r in results.items():
        print(f"{label:<15}{r['f1'] * 100:>7.1f}%{r['precision'] * 100:>7.1f}%"
              f"{r['recall'] * 100:>7.1f}%{r['accuracy'] * 100:>7.1f}%"
              f"{r['exact_match'] * 100:>7.1f}%{r['n_parameters']:>13,}"
              f"{r['ops_per_inference']:>13,.0f}{r['latency_single_ms']:>13.3f}"
              f"{r['train_time_s']:>11.1f}")
    print("Acc. = TP / (TP + FP + FN) over all (window, note) pairs; "
          "Exact = windows with all 47 notes right.")

    settings = {(tuple(r["train_players"]), tuple(r["test_players"]), r["comp_only"])
                for r in results.values()}
    if len(settings) > 1:
        print("\nWarning: the models were not trained with the same split:")
        for label, r in results.items():
            print(f"  {label}: train {r['train_players']} test {r['test_players']} "
                  f"comp_only={r['comp_only']}")


def plot(results):
    labels = list(results)
    colors = COLORS[: len(labels)]
    fig = plt.figure(figsize=(20, 8.5))
    grid = fig.add_gridspec(2, len(METRICS))

    for k, (key, title, log, transform) in enumerate(METRICS):
        ax = fig.add_subplot(grid[0, k])
        values = [results[m][key] for m in labels]
        if transform:
            values = [transform(v) for v in values]
        ax.bar(labels, values, color=colors)
        ax.set_title(title)
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 100)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.3g}", (i, v), ha="center", va="bottom", fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    # F1 per note, with how often each note sounds in the test windows.
    ax = fig.add_subplot(grid[1, :])
    x = np.arange(len(nd.NOTE_NAMES))
    counts = np.zeros(len(x))
    for label, color in zip(labels, colors):
        per_note = results[label]["per_note"]
        ax.plot(x, [per_note[n]["f1"] * 100 if n in per_note else np.nan
                    for n in nd.NOTE_NAMES], "o-", color=color, ms=3, label=label)
        counts = np.maximum(counts, [per_note.get(n, {}).get("n_true", 0)
                                     for n in nd.NOTE_NAMES])
    ax.set_xticks(x, nd.NOTE_NAMES, rotation=90, fontsize=7)
    ax.set_ylabel("F1 (%)")
    ax.set_ylim(0, 100)
    ax.set_title("F1 per note (grey bars: test windows where the note sounds)")
    ax.legend(fontsize=8, loc="upper right")
    twin = ax.twinx()
    twin.bar(x, counts, color="lightgrey", alpha=0.6, zorder=0)
    twin.set_ylabel("Test windows")
    ax.set_zorder(twin.get_zorder() + 1)
    ax.patch.set_visible(False)

    fig.tight_layout()
    path = os.path.join(nd.RESULTS_DIR, "comparison.png")
    fig.savefig(path, dpi=150)
    print(f"\nSaved {path}")


def main():
    results = load_results()
    if not results:
        return
    print_table(results)
    plot(results)
    plt.show()


if __name__ == "__main__":
    main()
