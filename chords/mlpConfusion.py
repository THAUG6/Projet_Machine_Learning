"""Matrice de confusion du MLP seule, en français et en grand (pour le rapport).
Lit results/mlp.json écrit par MLPTraining.py -> results/mlp_confusion_matrix.png et .pdf."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np

import commonDatabase as cd


def french_label(name):
    if name == "N":
        return "Silence"
    root, quality = name.split(":")
    return f"{root} {'maj' if quality == 'maj' else 'min'}"


def plot_confusion(counts, name):
    """Matrice de confusion (comptes) -> results/<name>.png et .pdf, en % de la vraie classe."""
    cm = np.array(counts, dtype=float)
    cm = 100 * cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)  # % de chaque vraie classe
    labels = [french_label(c) for c in cd.CLASS_NAMES]
    ticks = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(12, 10.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
    for i, j in zip(*np.nonzero(cm >= 10)):  # n'affiche que les cases importantes
        ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=14,
                color="white" if cm[i, j] > 60 else "black")
    ax.set_xticks(ticks, labels, rotation=90, fontsize=20)
    ax.set_yticks(ticks, labels, fontsize=20)
    ax.set_xlabel("Accord prédit", fontsize=28)
    ax.set_ylabel("Accord réel", fontsize=28)
    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("% de la classe réelle", fontsize=26)
    cbar.ax.tick_params(labelsize=22)

    for ext in ("png", "pdf"):  # le PDF est vectoriel, net à toutes les tailles
        path = os.path.join(cd.RESULTS_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def main():
    with open(os.path.join(cd.RESULTS_DIR, "mlp.json")) as f:
        plot_confusion(json.load(f)["confusion_matrix"], "mlp_confusion_matrix")


if __name__ == "__main__":
    main()
