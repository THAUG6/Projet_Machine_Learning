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


# One colour per chord root (major and minor share it); no grey, which is the background.
ROOT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
               "#e377c2", "#bcbd22", "#17becf", "#393b79", "#8c6d31", "#7b4173"]


def plot_per_class(embedding, y):
    """One panel per chord: that chord in colour, every other window in grey (silence
    included). Major and minor of the same root sit side by side in the same colour."""
    roots = sorted({n.split(":")[0] for n in cd.CLASS_NAMES if n != cd.SILENCE})
    n_cols = 6  # three roots per row: maj, min, maj, min, maj, min
    n_rows = int(np.ceil(2 * len(roots) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.4 * n_rows))
    for ax in axes.flat:
        ax.axis("off")

    panels = [(f"{root}:{q}", ROOT_COLORS[i % len(ROOT_COLORS)], axes.flat[2 * i + k])
              for i, root in enumerate(roots) for k, q in enumerate(("maj", "min"))]
    for name, color, ax in panels:
        c = cd.CLASS_NAMES.index(name)
        own = y == c
        ax.axis("on")
        ax.scatter(embedding[~own, 0], embedding[~own, 1], s=2, color="lightgrey")
        ax.scatter(embedding[own, 0], embedding[own, 1], s=5, color=color)
        ax.set_title(name.replace(":", " "), fontsize=20, weight="bold", color=color)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    path = os.path.join(cd.RESULTS_DIR, "tsne_per_class.png")
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
