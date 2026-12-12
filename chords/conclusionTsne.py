"""Figure de conclusion pour l'affiche (en français, public non spécialiste) : dans le t-SNE
des caractéristiques, l'accord majeur et l'accord mineur d'une même fondamentale se
superposent. Deux paires sont montrées (choisies parmi celles qui se mélangent le plus).

Même t-SNE que dataAnalyse.py (mêmes fenêtres, mêmes paramètres, même graine).
Le mélange d'une paire = part des fenêtres dont le plus proche voisin (dans la paire) est
de l'autre qualité ; 50 % = complètement mélangé.

-> results/conclusion_tsne.png et .pdf
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import commonDatabase as cd

FRENCH = {"A": "La", "A#": "La♯", "B": "Si", "C": "Do", "C#": "Do♯", "D": "Ré",
          "D#": "Ré♯", "E": "Mi", "F": "Fa", "F#": "Fa♯", "G": "Sol", "G#": "Sol♯"}
MAJOR_COLOR, MINOR_COLOR = "#850000", "#1f4e9c"  # bordeaux de l'affiche, bleu foncé


def embed(players, per_class=300, perplexity=30.0):
    """Reproduit exactement l'échantillonnage et le t-SNE de dataAnalyse.py."""
    db = cd.build_database(verbose=False)
    X, y = cd.select(db, players, False)
    rng = np.random.default_rng(0)
    keep = np.concatenate([
        rng.choice(np.flatnonzero(y == c), min(per_class, (y == c).sum()), replace=False)
        for c in np.unique(y)
    ])
    X, y = StandardScaler().fit_transform(X[keep]), y[keep]
    emb = TSNE(n_components=2, perplexity=perplexity, init="pca",
               random_state=0).fit_transform(X)
    return emb, y


def mixing(emb, y, root):
    """Part des fenêtres de la paire dont le plus proche voisin est de l'autre qualité."""
    maj, mnr = cd.CLASS_INDEX[f"{root}:maj"], cd.CLASS_INDEX[f"{root}:min"]
    sel = (y == maj) | (y == mnr)
    pts, lab = emb[sel], y[sel]
    _, idx = NearestNeighbors(n_neighbors=2).fit(pts).kneighbors(pts)
    return (lab[idx[:, 1]] != lab).mean(), (y == maj).sum(), (y == mnr).sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs=2, default=None,
                        help="les deux fondamentales à montrer (ex. A E) ; par défaut, les "
                             "deux paires les plus mélangées")
    args = parser.parse_args()

    emb, y = embed(cd.DEFAULT_TRAIN_PLAYERS + cd.DEFAULT_TEST_PLAYERS)
    scores = {r: mixing(emb, y, r) for r in cd.ROOTS}
    for r, (mix, n_maj, n_min) in sorted(scores.items(), key=lambda kv: -kv[1][0]):
        print(f"{r:3s} mélange {mix:5.1%}  ({n_maj} maj, {n_min} min)")
    # Assez de fenêtres mineures pour que le nuage se voie
    roots = args.roots or [r for r, _ in sorted(
        ((r, s) for r, s in scores.items() if s[2] >= 100), key=lambda kv: -kv[1][0])][:2]

    style = {"font.weight": "bold", "axes.labelweight": "bold"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(16, 8))
        for ax, root in zip(axes, roots):
            maj, mnr = cd.CLASS_INDEX[f"{root}:maj"], cd.CLASS_INDEX[f"{root}:min"]
            other = (y != maj) & (y != mnr)
            ax.scatter(emb[other, 0], emb[other, 1], s=3, color="#dddddd")
            ax.scatter(emb[y == maj, 0], emb[y == maj, 1], s=28, color=MAJOR_COLOR,
                       label=f"{FRENCH[root]} majeur", alpha=0.8)
            ax.scatter(emb[y == mnr, 0], emb[y == mnr, 1], s=28, color=MINOR_COLOR,
                       label=f"{FRENCH[root]} mineur", alpha=0.8, marker="^")
            ax.legend(fontsize=22, markerscale=2.5, loc="upper center", ncol=2,
                      bbox_to_anchor=(0.5, 1.13), frameon=False, handletextpad=0.2,
                      columnspacing=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color("#999999")

        os.makedirs(cd.RESULTS_DIR, exist_ok=True)
        for ext in ("png", "pdf"):
            path = os.path.join(cd.RESULTS_DIR, f"conclusion_tsne.{ext}")
            fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
