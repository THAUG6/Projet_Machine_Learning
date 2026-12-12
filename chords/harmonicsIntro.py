"""Figure d'introduction pour l'affiche (en français, théorie seulement, public non
spécialiste) : les harmoniques font apparaître des notes qui ne sont pas jouées.

  Gauche : une seule note (Fa) produit plusieurs fréquences ; la 5e tombe sur La.
  Droite : Fa mineur joué (Fa2 Fa3 La♭3 Do4, le même accord que fft_intro), ce que capte
           le micro (harmoniques en 1/h repliées sur les 12 notes), et Fa majeur : le
           micro voit aussi la note de Fa majeur (La).

-> results/harmonics_intro.png et .pdf, et chaque panneau seul :
   results/harmonics_intro_note.* et results/harmonics_intro_accord.*
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import commonDatabase as cd

NOTE_NAMES = ["Do", "Ré♭", "Ré", "Mi♭", "Mi", "Fa", "Sol♭", "Sol", "La♭", "La", "Si♭", "Si"]
N_HARMONICS = 10
F_MAX = 4000.0
CHORD = [41, 53, 56, 60]  # Fa mineur joué dans GuitarSet (04_SS2-88-F) : Fa2 Fa3 La♭3 Do4
ROOT, MINOR_THIRD, MAJOR_THIRD, FIFTH = 5, 8, 9, 0  # Fa, La♭, La, Do
NAME = "Fa"
BLUE, ORANGE = "tab:blue", "#850000"  # ORANGE = rouge bordeaux de l'affiche
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold"})


def freq(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def pitch_class(f):
    return int(round(69 + 12 * np.log2(f / 440))) % 12


def heard(notes):
    """Énergie par note captée par le micro (harmoniques 1/h), normalisée."""
    c = np.zeros(12)
    for midi in notes:
        for h in range(1, N_HARMONICS + 1):
            if freq(midi) * h <= F_MAX:
                c[pitch_class(freq(midi) * h)] += 1 / h
    return c / c.max()


def panel_note(ax):
    f0 = freq(CHORD[0])  # Fa2
    for h in range(1, 6):
        name = NOTE_NAMES[pitch_class(f0 * h)]
        color = ORANGE if pitch_class(f0 * h) == MAJOR_THIRD else BLUE
        ax.vlines(h, 0, 1 / h, color=color, lw=10)
        ax.text(h, 1 / h + 0.05, name, ha="center", va="bottom", fontsize=34, color=color)
    ax.annotate("une note\nqui n'est\npas jouée !", xy=(5, 0.32), xytext=(4.1, 0.7),
                fontsize=30, color=ORANGE, ha="center",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=3))
    ax.set_xticks([1, 2, 3, 4, 5], ["1×", "2×", "3×", "4×", "5×"], fontsize=28)
    ax.set_yticks([])
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("Fréquence (multiple de la note jouée)", fontsize=30)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def panel_chord(ax):
    rows = [(f"{NAME} mineur\n(joué)", {ROOT: 1, MINOR_THIRD: 1, FIFTH: 1}),
            ("Ce que\ncapte le micro", dict(enumerate(heard(CHORD)))),
            (f"{NAME} majeur", {ROOT: 1, MAJOR_THIRD: 1, FIFTH: 1})]
    for row, (label, energy) in enumerate(rows):
        for pc, e in energy.items():
            if e < 0.08 or pc not in (ROOT, MINOR_THIRD, MAJOR_THIRD, FIFTH):
                continue
            color = ORANGE if pc == MAJOR_THIRD else BLUE
            ax.scatter(pc, row, s=2200 * e, color=color, zorder=3)
    ax.axvspan(MAJOR_THIRD - 0.45, MAJOR_THIRD + 0.45, color=ORANGE, alpha=0.15)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=32)
    ax.set_xticks(range(12), NOTE_NAMES, fontsize=34)
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="x", color="#e0e0e0", lw=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(22, 8.5),
                                      gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.3})
    panel_note(left)
    panel_chord(right)
    os.makedirs(cd.RESULTS_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(cd.RESULTS_DIR, f"harmonics_intro.{ext}")
        fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
        print(f"Saved {path}")

    # Chaque panneau seul, dans sa propre figure (rognée au plus près).
    for name, draw, size in (("note", panel_note, (9.5, 8.5)),
                             ("accord", panel_chord, (17, 8.5))):
        single, ax = plt.subplots(figsize=size)
        draw(ax)
        for ext in ("png", "pdf"):
            path = os.path.join(cd.RESULTS_DIR, f"harmonics_intro_{name}.{ext}")
            single.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
            print(f"Saved {path}")

if __name__ == "__main__":
    main()
