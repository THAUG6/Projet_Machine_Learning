"""t-SNE of the isolated-chords features (train and test windows), coloured by chord,
plus one panel per class with the other windows in grey."""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

import isolatedDatabase as idb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--perplexity", type=float, default=30.0)
    args = parser.parse_args()

    db = idb.build_database()
    X, y = db["X"], db["y"]
    rng = np.random.default_rng(0)
    keep = np.concatenate([
        rng.choice(np.flatnonzero(y == c), min(args.per_class, (y == c).sum()), replace=False)
        for c in np.unique(y)])
    X, y = StandardScaler().fit_transform(X[keep]), y[keep]
    print(f"t-SNE on {len(y)} windows...")
    emb = TSNE(n_components=2, perplexity=args.perplexity, init="pca",
               random_state=0).fit_transform(X)

    tab20 = plt.cm.tab20(np.arange(20))
    colors = np.vstack([np.delete(tab20, [14, 15], axis=0), plt.cm.tab20b(np.arange(20))])
    silence = idb.CLASS_NAMES.index("N")
    fig, ax = plt.subplots(figsize=(12, 10))
    for c in np.unique(y):
        pts, name = emb[y == c], idb.CLASS_NAMES[c]
        ax.scatter(pts[:, 0], pts[:, 1], s=6, alpha=0.6,
                   color="black" if c == silence else colors[c],
                   marker="x" if name.endswith("min") else "o",
                   label="noise" if c == silence else name)
        cx, cy = np.median(pts, axis=0)
        ax.annotate(name, (cx, cy), fontsize=8, weight="bold", ha="center")
    ax.set_title("t-SNE of the isolated-chords features")
    ax.legend(markerscale=3, fontsize=7, ncol=2, loc="center left", bbox_to_anchor=(1, 0.5))
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    os.makedirs(idb.RESULTS_DIR, exist_ok=True)
    fig.savefig(os.path.join(idb.RESULTS_DIR, "tsne.png"), dpi=150)

    classes = np.unique(y)
    fig, axes = plt.subplots(5, 5, figsize=(16, 16))
    for ax, c in zip(axes.flat, classes):
        own = y == c
        ax.scatter(emb[~own, 0], emb[~own, 1], s=2, color="lightgrey")
        ax.scatter(emb[own, 0], emb[own, 1], s=4,
                   color="black" if c == silence else "crimson")
        ax.set_title("noise" if c == silence else idb.CLASS_NAMES[c], fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("t-SNE per class (other windows in grey)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(os.path.join(idb.RESULTS_DIR, "tsne_per_class.png"), dpi=150)
    print(f"Saved tsne.png and tsne_per_class.png in {idb.RESULTS_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
