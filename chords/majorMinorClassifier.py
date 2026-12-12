"""Major / minor classifier shared by every root, on features made relative to the root.

Each chord window's 47 note energies are shifted so that the chord's root always sits at
the same position (and the 12-note chroma is rotated the same way): every root then
teaches the same thing, minor third vs major third, with 12 times more data than one
classifier per root. Trained on the true root of the training windows.

Evaluated on the test player in two ways:
  1. True root given: the major/minor decision alone, against the flat MLP restricted
     to the two chords on that root (results/mlp.pt, from MLPTraining.py).
  2. Full pipeline: root (or silence) from the flat MLP, quality from this classifier,
     against the flat MLP alone, over every test window.

Writes results/major_minor_classifier.json, the figure results/major_minor_classifier.png
and .pdf, and the confusion matrix of the two MLPs combined (flat MLP for the root, MLP
major/minor for the quality): results/mlp_combined_confusion_matrix.png and .pdf.
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import commonDatabase as cd
import majorMinorAnalyse as mm
import mlpConfusion

N_SHIFT = len(cd.GUITAR_MIDI_NOTES) + 11  # 47 notes + room to shift by up to 11


def root_of(class_index):
    return mm.root_pc(cd.CLASS_NAMES[class_index])


def relative_features(X, roots):
    """Note energies shifted so the root is at positions 0, 12, 24..., plus rotated chroma."""
    first_pc = cd.GUITAR_MIDI_NOTES[0] % 12
    shifted = np.repeat(X.min(1, keepdims=True), N_SHIFT, axis=1)
    for r in range(12):
        rows = roots == r
        offset = (first_pc - r) % 12
        shifted[rows, offset : offset + X.shape[1]] = X[rows]
    power = 10.0 ** X.astype(np.float64)
    pcs = cd.GUITAR_MIDI_NOTES % 12
    chroma = np.stack([power[:, pcs == k].sum(1) for k in range(12)], axis=1)
    chroma = np.log10(chroma / chroma.sum(1, keepdims=True) + 1e-9)
    rotated = np.stack([np.roll(c, -r) for c, r in zip(chroma, roots)])
    return np.hstack([shifted, rotated]).astype(np.float32)


def balanced(X, y, seed=0):
    """Oversample the minority class (for the MLP, which takes no class weights)."""
    rng = np.random.default_rng(seed)
    counts = np.bincount(y)
    extra = rng.choice(np.flatnonzero(y == counts.argmin()), counts.max() - counts.min())
    keep = np.concatenate([np.arange(len(y)), extra])
    return X[keep], y[keep]


MODELS = {
    "svm": lambda: make_pipeline(StandardScaler(), SVC(C=1.0, gamma="scale",
                                                       class_weight="balanced")),
    "forest": lambda: RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                             n_jobs=-1, random_state=0),
    "mlp": lambda: make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=200, random_state=0)),
}


def scores(y_true, y_pred):
    """y = 1 for minor. Accuracy, balanced accuracy, recall of each class."""
    maj, mnr = y_true == 0, y_true == 1
    return {"accuracy": float((y_pred == y_true).mean()),
            "balanced_accuracy": float(((y_pred[maj] == 0).mean() + (y_pred[mnr] == 1).mean()) / 2),
            "major_recall": float((y_pred[maj] == 0).mean()),
            "minor_recall": float((y_pred[mnr] == 1).mean())}


def plot_results(results):
    style = {"font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold"}
    with plt.rc_context(style):  # bold for this figure only
        _plot_results(results)


def _plot_results(results):
    keys = ["flat_mlp", "svm", "forest", "mlp"]
    names = ["MLP actuel", "SVM", "Forêt", "MLP\nmaj/min"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={"wspace": 0.25})

    x, w = np.arange(len(keys)), 0.38
    for k, (field, label, color) in enumerate((("major_recall", "Majeurs bien classés", "tab:blue"),
                                               ("minor_recall", "Mineurs bien classés", "tab:red"))):
        values = [results[m]["true_root"][field] * 100 for m in keys]
        left.bar(x + (k - 0.5) * w, values, w, color=color, label=label)
        for i, v in enumerate(values):
            left.text(x[i] + (k - 0.5) * w, v + 1, f"{v:.0f}", ha="center", fontsize=16)
    left.set_xticks(x, names, fontsize=18)
    left.set_ylim(0, 120)
    left.set_ylabel("% bien classés", fontsize=20)
    left.tick_params(axis="y", labelsize=16)
    left.legend(fontsize=16, loc="upper center", ncol=2, frameon=False)
    left.set_title("Majeur ou mineur, fondamentale connue", fontsize=22, pad=15)

    values = [results[m]["pipeline_accuracy"] * 100 for m in keys]
    colors = ["#4d4d4d", "#4C72B0", "#55A868", "#C44E52"]
    right.bar(x, values, 0.6, color=colors)
    for i, v in enumerate(values):
        right.text(x[i], v + 0.3, f"{v:.1f}".replace(".", ","), ha="center", fontsize=18)
    ceiling = results["ceiling_pipeline_accuracy"] * 100
    right.axhline(ceiling, color="black", ls="--", lw=2)
    right.text(len(keys) - 0.5, ceiling + 0.3, f"plafond : majeur/mineur parfait "
               f"({ceiling:.1f} %)".replace(".", ","), ha="right", fontsize=15)
    right.set_xticks(x, ["MLP actuel\nseul"] + [f"+ {n}" for n in names[1:]], fontsize=18)
    right.set_ylim(65, ceiling + 3)
    right.set_ylabel("Exactitude sur toutes les fenêtres (%)", fontsize=20)
    right.tick_params(axis="y", labelsize=16)
    right.set_title("Fondamentale du MLP actuel\n+ classifieur majeur/mineur", fontsize=22, pad=15)
    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ext in ("png", "pdf"):
        path = os.path.join(cd.RESULTS_DIR, f"major_minor_classifier.{ext}")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-players", nargs="+", default=cd.DEFAULT_TRAIN_PLAYERS)
    parser.add_argument("--test-players", nargs="+", default=cd.DEFAULT_TEST_PLAYERS)
    parser.add_argument("--include-solo", action="store_true")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = cd.load_split(args.train_players, args.test_players,
                                                     args.include_solo)
    silence = cd.CLASS_NAMES.index(cd.SILENCE)
    is_minor = np.array([n.endswith(":min") for n in cd.CLASS_NAMES])
    roots = np.array([root_of(c) if c != silence else -1 for c in range(len(cd.CLASS_NAMES))])

    # Flat MLP: predictions and logits on the test windows.
    flat = mm.load_mlp(X_test.shape[1])
    with torch.no_grad():
        logits = flat(torch.from_numpy(X_test.astype(np.float32))).numpy()
    flat_pred = logits.argmax(1)
    print(f"Flat MLP test accuracy: {(flat_pred == y_test).mean() * 100:.2f} %")

    # Training set: chord windows only, on their true root.
    tr = y_train != silence
    F_train = relative_features(X_train[tr], roots[y_train[tr]])
    q_train = is_minor[y_train[tr]].astype(int)
    te = y_test != silence
    F_test_true = relative_features(X_test[te], roots[y_test[te]])
    q_test = is_minor[y_test[te]].astype(int)
    print(f"Train chord windows: {tr.sum()} ({q_train.mean() * 100:.0f} % minor) | "
          f"test: {te.sum()} ({q_test.mean() * 100:.0f} % minor)")

    # Baseline 1: flat MLP choosing between the two chords on the true root.
    maj_idx = np.array([cd.CLASS_NAMES.index(cd.CLASS_NAMES[c].replace(":min", ":maj"))
                        for c in y_test[te]])
    min_idx = np.array([cd.CLASS_NAMES.index(cd.CLASS_NAMES[c].replace(":maj", ":min"))
                        for c in y_test[te]])
    rows = np.arange(te.sum())
    flat_quality = (logits[te][rows, min_idx] > logits[te][rows, maj_idx]).astype(int)
    results = {"flat_mlp": {"true_root": scores(q_test, flat_quality),
                            "pipeline_accuracy": float((flat_pred == y_test).mean())}}

    # Stage 1 of the pipeline: root (or silence) from the flat MLP.
    sounding = flat_pred != silence
    F_test_pred = relative_features(X_test[sounding], roots[flat_pred[sounding]])
    root_names = [c.split(":")[0] for c in cd.CLASS_NAMES]

    for name, make in MODELS.items():
        t0 = time.perf_counter()
        model = make()
        Xf, yf = (balanced(F_train, q_train) if name == "mlp" else (F_train, q_train))
        model.fit(Xf, yf)
        train_time = time.perf_counter() - t0
        quality = model.predict(F_test_true)

        pipeline = flat_pred.copy()
        minor = model.predict(F_test_pred).astype(bool)
        pipeline[sounding] = [cd.CLASS_NAMES.index(f"{root_names[c]}:{'min' if m else 'maj'}")
                              for c, m in zip(flat_pred[sounding], minor)]
        results[name] = {"true_root": scores(q_test, quality),
                         "pipeline_accuracy": float((pipeline == y_test).mean()),
                         "pipeline_confusion_matrix": confusion_matrix(
                             y_test, pipeline, labels=range(len(cd.CLASS_NAMES))).tolist(),
                         "train_time_s": train_time}
        print(f"{name} done ({train_time:.0f} s)", flush=True)

    print(f"\n{'Major/minor, true root given':<34}{'Accuracy':>10}{'Balanced':>10}"
          f"{'Major ok':>10}{'Minor ok':>10}{'Pipeline':>10}")
    labels = {"flat_mlp": "Flat MLP (reference)", "svm": "SVM", "forest": "Random forest",
              "mlp": "MLP"}
    for key, r in results.items():
        s = r["true_root"]
        print(f"{labels[key]:<34}{s['accuracy'] * 100:>9.1f}%{s['balanced_accuracy'] * 100:>9.1f}%"
              f"{s['major_recall'] * 100:>9.1f}%{s['minor_recall'] * 100:>9.1f}%"
              f"{r['pipeline_accuracy'] * 100:>9.2f}%")
    print("Pipeline = accuracy over every test window, root/silence from the flat MLP.")

    # Ceiling: the flat MLP's root (or silence) with a perfect major/minor decision.
    true_roots, pred_roots = roots[y_test], roots[flat_pred]
    ceiling = float(np.where(y_test == silence, flat_pred == silence,
                             (flat_pred != silence) & (pred_roots == true_roots)).mean())
    results["ceiling_pipeline_accuracy"] = ceiling
    print(f"Ceiling (flat MLP root + perfect major/minor): {ceiling * 100:.2f} %")
    plot_results(results)
    mlpConfusion.plot_confusion(results["mlp"]["pipeline_confusion_matrix"],
                                "mlp_combined_confusion_matrix")

    path = os.path.join(cd.RESULTS_DIR, "major_minor_classifier.json")
    with open(path, "w") as f:
        json.dump({"train_players": args.train_players, "test_players": args.test_players,
                   "include_solo": args.include_solo, "results": results}, f, indent=2)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
