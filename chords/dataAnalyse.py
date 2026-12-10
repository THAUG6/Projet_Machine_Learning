"""t-SNE of the note-spectrum features, coloured by chord (and silence)."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import commonDatabase as cd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players", nargs="+",
                        default=cd.DEFAULT_TRAIN_PLAYERS + cd.DEFAULT_TEST_PLAYERS)
    parser.add_argument("--include-solo", action="store_true")
    parser.add_argument("--per-class", type=int, default=300,
                        help="maximum windows drawn per class (t-SNE is slow)")
    parser.add_argument("--perplexity", type=float, default=30.0)
    args = parser.parse_args()

    db = cd.build_database()
    X, y = cd.select(db, args.players, args.include_solo)

    rng = np.random.default_rng(0)
    keep = np.concatenate([
        rng.choice(np.flatnonzero(y == c), min(args.per_class, (y == c).sum()), replace=False)
        for c in np.unique(y)
    ])
    X, y = StandardScaler().fit_transform(X[keep]), y[keep]

    print(f"t-SNE on {len(y)} windows, {X.shape[1]} features...")
    embedding = TSNE(n_components=2, perplexity=args.perplexity, init="pca",
                     random_state=0).fit_transform(X)

    # tab20 without its two greys (indices 14, 15), which look like the grey background.
    tab20 = plt.cm.tab20(np.arange(20))
    colors = np.vstack([np.delete(tab20, [14, 15], axis=0), plt.cm.tab20b(np.arange(20))])
    fig, ax = plt.subplots(figsize=(12, 10))
    for c in np.unique(y):
        pts = embedding[y == c]
        name = cd.CLASS_NAMES[c]
        color = "black" if name == cd.SILENCE else colors[c]
        marker = "x" if name.endswith("min") else "o"
        ax.scatter(pts[:, 0], pts[:, 1], s=6, color=color, marker=marker, alpha=0.6,
                   label="silence" if name == cd.SILENCE else name)
        cx, cy = np.median(pts, axis=0)
        ax.annotate(name, (cx, cy), fontsize=8, weight="bold", ha="center")
    ax.set_title(f"t-SNE of the note-spectrum features (players {', '.join(args.players)})")
    ax.legend(markerscale=3, fontsize=7, ncol=2, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    os.makedirs(cd.RESULTS_DIR, exist_ok=True)
    path = os.path.join(cd.RESULTS_DIR, "tsne.png")
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")

    plot_per_class(embedding, y)
    plt.show()


def plot_per_class(embedding, y):
    """One panel per class: that class in colour, every other window in grey."""
    classes = np.unique(y)
    n_cols = 5
    n_rows = int(np.ceil(len(classes) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.2 * n_rows))
    for ax, c in zip(axes.flat, classes):
        name = cd.CLASS_NAMES[c]
        own = y == c
        ax.scatter(embedding[~own, 0], embedding[~own, 1], s=2, color="lightgrey")
        ax.scatter(embedding[own, 0], embedding[own, 1], s=4,
                   color="black" if name == cd.SILENCE else "crimson")
        ax.set_title("silence" if name == cd.SILENCE else name, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    fig.suptitle("t-SNE per class (other windows in grey)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = os.path.join(cd.RESULTS_DIR, "tsne_per_class.png")
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
