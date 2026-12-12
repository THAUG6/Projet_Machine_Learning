"""Figure d'introduction pour l'affiche (en français, public non spécialiste) : spectre réel
d'un accord de Fa mineur joué à la guitare (GuitarSet, 04_SS2-88-F_comp, fenêtre 191).

D'après les annotations, le guitariste joue exactement Fa2, Fa3, La♭3 et Do4 : la tierce
mineure (La♭) et pas la tierce majeure (La). Pourtant le micro capte un pic à La4, la
5e harmonique de Fa2 (5 × 87,3 Hz = 437 Hz).

-> results/fft_intro.png et .pdf
"""

import os

import matplotlib.pyplot as plt
import numpy as np

import commonDatabase as cd
import majorMinorAnalyse as mm

RECORDING = "04_SS2-88-F_comp"
WINDOW = 191
F_MIN, F_MAX = 70, 1000
BLUE, ORANGE = "tab:blue", "#850000"  # ORANGE = rouge bordeaux de l'affiche
PLAYED = [(41, "Fa"), (53, "Fa"), (56, "La♭"), (60, "Do")]  # notes annotées
GHOST = (69, "La")  # La4 : tierce majeure, non jouée (5e harmonique de Fa2)


def freq(midi):
    return 440 * 2 ** ((midi - 69) / 12)


def peak_db(freqs, db, midi):
    """Hauteur du spectre au pic le plus proche de la note (± un quart de ton)."""
    band = (freqs > freq(midi) * 2 ** (-1 / 24)) & (freqs < freq(midi) * 2 ** (1 / 24))
    return db[band].max()


def main():
    audio = os.path.join(cd.AUDIO_DIR, f"{RECORDING}_mic.wav")
    freqs, db = mm.window_spectrum(audio, WINDOW)
    keep = (freqs >= F_MIN) & (freqs <= F_MAX)
    freqs, db = freqs[keep], db[keep]

    style = {"font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold"}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(16, 7.5))
        ax.plot(freqs, db, color="#555555", lw=1.5)
        ax.fill_between(freqs, db, -80, color="#555555", alpha=0.08)
        for midi, name in PLAYED:
            y = peak_db(freqs, db, midi)
            ax.plot(freq(midi), y, "o", color=BLUE, ms=14, zorder=3)
            ax.text(freq(midi), y + 3, name, ha="center", va="bottom", fontsize=34,
                    color=BLUE)
        midi, name = GHOST
        y = peak_db(freqs, db, midi)
        ax.plot(freq(midi), y, "o", color=ORANGE, ms=16, zorder=3)
        ax.text(freq(midi), y + 3, name, ha="center", va="bottom", fontsize=36, color=ORANGE)
        ax.annotate("La n'est pas joué :\nc'est une harmonique de Fa\n(5 × la fréquence de Fa)",
                    xy=(freq(midi) * 1.04, y + 2), xytext=(freq(midi) * 1.25, y + 8),
                    fontsize=31, color=ORANGE,
                    arrowprops=dict(arrowstyle="->", color=ORANGE, lw=3))

        ax.set_xscale("log")
        ticks = [100, 200, 300, 400, 600, 1000]
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(F_MIN, F_MAX)
        ax.set_ylim(-80, 60)
        ax.set_yticks([-75, -50, -25, 0])  # rien au-dessus de 0 dB (place pour la légende)
        ax.set_xlabel("Fréquence (Hz, échelle logarithmique)", fontsize=34)
        ax.set_ylabel("Intensité (dB)", fontsize=34)
        ax.tick_params(labelsize=30)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        handles = [plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=14,
                              label="Notes jouées (Fa mineur : Fa, La♭, Do)"),
                   plt.Line2D([], [], ls="", marker="o", color=ORANGE, ms=14,
                              label="Note de Fa MAJEUR, jamais jouée")]
        ax.legend(handles=handles, fontsize=28, loc="upper left", frameon=False)

        os.makedirs(cd.RESULTS_DIR, exist_ok=True)
        for ext in ("png", "pdf"):
            path = os.path.join(cd.RESULTS_DIR, f"fft_intro.{ext}")
            fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
