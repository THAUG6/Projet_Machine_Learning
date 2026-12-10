"""
Figure d'introduction : pourquoi la reconnaissance d'accords est difficile
(chevauchement des harmoniques, variation du timbre) et objectif du projet
(reconnaissance en temps réel).

Dépendances : numpy, matplotlib
Utilisation :
    python figure_intro.py
    python figure_intro.py --font Book.ttf --font-bold Bold.ttf --font-italic Italic.ttf --out intro.png

Les panneaux 2 et 3 sont des schémas illustratifs (pas des mesures).
"""
import argparse

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

INK = "#1d2433"
MUTED = "#6b7385"
BLUE = "#2b6cb0"
BLUE_L = "#9ec3e8"
ORANGE = "#d9822b"
TEAL = "#2f8f7b"

FONT_FILES = {"regular": None, "bold": None, "italic": None}


# ----------------------------------------------------------------------------
# Polices (même logique que figure_fenetrage_fft.py)
# ----------------------------------------------------------------------------
def configure_font(regular=None, bold=None, italic=None):
    FONT_FILES.update(regular=regular, bold=bold, italic=italic)
    for path in (regular, bold, italic):
        if path:
            font_manager.fontManager.addfont(path)
    if regular:
        name = font_manager.FontProperties(fname=regular).get_name()
    else:
        installed = {f.name for f in font_manager.fontManager.ttflist}
        name = next((n for n in ("Sagona Book", "Sagona", "Inter") if n in installed),
                    "DejaVu Sans")
    plt.rcParams["font.family"] = name
    plt.rcParams["text.color"] = INK
    plt.rcParams["axes.edgecolor"] = MUTED
    plt.rcParams["axes.labelcolor"] = MUTED
    plt.rcParams["xtick.color"] = MUTED
    plt.rcParams["ytick.color"] = MUTED
    return name


def fp(style, size):
    path = FONT_FILES.get(style)
    if path:
        return font_manager.FontProperties(fname=path, size=size)
    return font_manager.FontProperties(
        weight="bold" if style == "bold" else "normal",
        style="italic" if style == "italic" else "normal", size=size)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, labelsize=11)


def legend_above(ax, handles, ncol=1):
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False,
              fontsize=11.5, ncol=ncol, labelcolor=INK, handlelength=1.6)


# ----------------------------------------------------------------------------
# Panneau 1 : chevauchement des harmoniques
# ----------------------------------------------------------------------------
def panel_harmonics(ax):
    notes = [("Mi2", 82.41, BLUE), ("Si2", 123.47, ORANGE), ("Mi3", 164.81, TEAL)]
    fmax = 700
    offsets = [2.25, 1.15, 0.05]          # une rangée par note
    harmonics = {}
    for (name, f0, color), off in zip(notes, offsets):
        ks = np.arange(1, int(fmax / f0) + 1)
        freqs = ks * f0
        amps = 0.9 / ks                    # amplitude décroissante (schéma)
        ax.vlines(freqs, off, off + amps, color=color, lw=2.6)
        ax.hlines(off, 0, fmax, color=MUTED, lw=0.6)
        harmonics[name] = freqs

    # fréquences où au moins deux notes ont une harmonique (tolérance 1 %)
    pool = sorted((f, n) for n, fs in harmonics.items() for f in fs)
    spans = []
    for i, (f, n) in enumerate(pool):
        group = {n}
        for g, m in pool[i + 1:]:
            if g > f * 1.01:
                break
            group.add(m)
        if len(group) >= 2:
            spans.append(f)
    for f in spans:
        ax.axvspan(f - 7, f + 7, color=BLUE_L, alpha=0.45, lw=0, zorder=0)

    ax.set_xlim(0, fmax)
    ax.set_ylim(-0.12, 3.25)
    ax.set_yticks([o for o in offsets])
    ax.set_yticklabels([n for n, _, _ in notes], fontsize=12)
    ax.set_xlabel("fréquence (Hz)", fontsize=12)
    legend_above(ax, [
        Patch(facecolor=BLUE_L, alpha=0.45, label="harmoniques de notes différentes\nà la même fréquence"),
    ])


# ----------------------------------------------------------------------------
# Panneau 2 : variation du timbre (profils illustratifs)
# ----------------------------------------------------------------------------
def panel_timbre(ax):
    k = np.arange(1, 9)
    profils = [
        ("Nylon (doux)",        BLUE,   "",    0.95 / k ** 1.6),
        ("Acier (brillant)",    ORANGE, "///", 0.95 / k ** 0.9),
        ("Électrique saturée",  TEAL,   "xxx", np.array([0.75, 0.9, 0.8, 0.85, 0.7, 0.6, 0.5, 0.45])),
    ]
    w = 0.26
    for i, (label, color, hatch, amps) in enumerate(profils):
        ax.bar(k + (i - 1) * w, amps, width=w * 0.92, color=color, hatch=hatch,
               edgecolor="white", lw=0.6, label=label)
    ax.set_xticks(k)
    ax.set_xlim(0.5, 8.5)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([])
    ax.set_xlabel("numéro de l'harmonique (1 = fondamentale)", fontsize=12)
    ax.set_ylabel("amplitude relative", fontsize=12)
    legend_above(ax, [Patch(facecolor=c, hatch=h, edgecolor="white", label=l)
                      for l, c, h, _ in profils], ncol=2)


# ----------------------------------------------------------------------------
# Panneau 3 : objectif (schéma du pipeline temps réel)
# ----------------------------------------------------------------------------
def panel_pipeline(ax):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    steps = [
        ("Signal du micro", "flux audio continu"),
        ("Fenêtre courte", "0,1 s qui glisse dans le temps"),
        ("Descripteurs", "énergie dans 49 bandes de notes"),
        ("Modèle d'apprentissage", "classifie la fenêtre"),
        ("Accord reconnu", "mis à jour en continu"),
    ]
    n = len(steps)
    h, gap = 0.155, 0.055
    top = 1.0
    for i, (title, sub) in enumerate(steps):
        y = top - (i + 1) * h - i * gap
        last = i == n - 1
        ax.add_patch(FancyBboxPatch((0.03, y), 0.94, h, boxstyle="round,pad=0,rounding_size=0.025",
                                    facecolor=BLUE if last else "#eef4fb",
                                    edgecolor=BLUE, lw=1.6, transform=ax.transData))
        txt = "white" if last else INK
        ax.text(0.5, y + h * 0.68, title, ha="center", va="center", color=txt,
                fontproperties=fp("bold", 14))
        ax.text(0.5, y + h * 0.27, sub, ha="center", va="center",
                color="white" if last else MUTED, fontproperties=fp("regular", 11.5))
        if i < n - 1:
            ax.add_patch(FancyArrowPatch((0.5, y - 0.012), (0.5, y - gap + 0.012),
                                         arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8))


# ----------------------------------------------------------------------------
def build_figure():
    fig = plt.figure(figsize=(20, 7.2), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.22], hspace=0.30, wspace=0.18,
                          left=0.04, right=0.985, top=0.72, bottom=0.04)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    caps = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for c in caps:
        c.axis("off")

    fig.text(0.04, 0.955, "Reconnaître un accord de guitare : un problème difficile",
             fontproperties=fp("bold", 30), color=INK, va="center")
    fig.text(0.04, 0.905,
             "Harmoniques qui se chevauchent et timbres variables, avec une contrainte : fonctionner en temps réel",
             fontproperties=fp("italic", 16), color=MUTED, va="center")

    titles = ["1  Harmoniques qui se chevauchent", "2  Timbre qui varie",
              "3  Objectif : le temps réel"]
    for ax, title in zip(axs, titles):
        ax.set_title(title, loc="left", fontproperties=fp("bold", 18), pad=50)

    style(axs[0]); panel_harmonics(axs[0])
    style(axs[1]); panel_timbre(axs[1])
    panel_pipeline(axs[2])

    texts = [
        "Les harmoniques de Mi2, Si2 et Mi3 tombent aux\nmêmes fréquences : le spectre seul est ambigu.",
        "Une même note a une répartition d'harmoniques\ndifférente selon l'instrument (schéma illustratif).",
        "Un modèle qui prédit l'accord en continu à partir\nde fenêtres courtes du signal audio.",
    ]
    for c, txt in zip(caps, texts):
        c.text(0, 0.9, txt, fontsize=13, color=MUTED, va="top", ha="left", linespacing=1.4)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--font", help="fichier de police normale (.ttf/.otf)")
    parser.add_argument("--font-bold", help="fichier de police gras")
    parser.add_argument("--font-italic", help="fichier de police italique")
    parser.add_argument("--out", default="figure_intro.png", help="image de sortie")
    args = parser.parse_args()

    print("Police :", configure_font(args.font, args.font_bold, args.font_italic))
    fig = build_figure()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print("Image enregistrée :", args.out)