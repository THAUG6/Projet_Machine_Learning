"""Figure d'introduction pour l'affiche (en français, théorie seulement, public non
spécialiste) : les harmoniques font apparaître des notes qui ne sont pas jouées.

  Gauche : une seule note (Mi) produit plusieurs fréquences ; la 5e tombe sur Sol♯.
  Droite : Mi mineur joué, ce que capte le micro (harmoniques en 1/h repliées sur les
           12 notes), et Mi majeur : le micro voit aussi la note de Mi majeur.

-> results/harmonics_intro.png et .pdf, et chaque panneau seul :
   results/harmonics_intro_note.* et results/harmonics_intro_accord.*
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import commonDatabase as cd

NOTE_NAMES = ["Do", "Do♯", "Ré", "Ré♯", "Mi", "Fa", "Fa♯", "Sol", "Sol♯", "La", "La♯", "Si"]
N_HARMONICS = 10
F_MAX = 4000.0
CHORD = [40, 47, 52, 55, 59, 64]  # Mi mineur à la guitare : Mi2 Si2 Mi3 Sol3 Si3 Mi4
MAJOR_THIRD = 8  # Sol♯
BLUE, ORANGE = "tab:blue", "tab:orange"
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
    f0 = freq(40)  # Mi2
    for h in range(1, 6):
        name = NOTE_NAMES[pitch_class(f0 * h)]
        color = ORANGE if pitch_class(f0 * h) == MAJOR_THIRD else BLUE
        ax.vlines(h, 0, 1 / h, color=color, lw=10)
        ax.text(h, 1 / h + 0.05, name, ha="center", va="bottom", fontsize=26, color=color)
    ax.annotate("une note\nqui n'est\npas jouée !", xy=(5, 0.32), xytext=(4.1, 0.7),
                fontsize=22, color=ORANGE, ha="center",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=3))
    ax.set_xticks([1, 2, 3, 4, 5], ["1×", "2×", "3×", "4×", "5×"], fontsize=20)
    ax.set_yticks([])
    ax.set_xlim(0.4, 5.6)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("Fréquence (multiple de la note jouée)", fontsize=22)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_title("On joue une seule note (Mi)…\n…le micro capte plusieurs notes",
                 fontsize=28, pad=20)


def panel_chord(ax):
    rows = [("Mi mineur\n(joué)", {4: 1, 7: 1, 11: 1}),
            ("Ce que\ncapte le micro", dict(enumerate(heard(CHORD)))),
            ("Mi majeur", {4: 1, 8: 1, 11: 1})]
    for row, (label, energy) in enumerate(rows):
        for pc, e in energy.items():
            if e < 0.08 or pc not in (4, 7, MAJOR_THIRD, 11):  # Mi, Sol, Sol♯, Si seulement
                continue
            color = ORANGE if pc == MAJOR_THIRD else BLUE
            ax.scatter(pc, row, s=2200 * e, color=color, zorder=3)
    ax.axvspan(MAJOR_THIRD - 0.45, MAJOR_THIRD + 0.45, color=ORANGE, alpha=0.15)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=22)
    ax.set_xticks(range(12), NOTE_NAMES, fontsize=18)
    ax.set_xlim(-0.6, 11.6)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.grid(axis="x", color="#e0e0e0", lw=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Un accord mineur contient aussi\nla note de l'accord majeur",
                 fontsize=28, pad=20)


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(22, 8.5),
                                      gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.3})
    panel_note(left)
    panel_chord(right)
    os.makedirs(cd.RESULTS_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(cd.RESULTS_DIR, f"harmonics_intro.{ext}")
        fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.03)
        print(f"Saved {path}")

    # Chaque panneau seul, dans sa propre figure (rognée au plus près).
    for name, draw, size in (("note", panel_note, (9.5, 8.5)),
                             ("accord", panel_chord, (12.5, 8.5))):
        single, ax = plt.subplots(figsize=size)
        draw(ax)
        for ext in ("png", "pdf"):
            path = os.path.join(cd.RESULTS_DIR, f"harmonics_intro_{name}.{ext}")
            single.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.03)
            print(f"Saved {path}")

if __name__ == "__main__":
    main()
