"""Figure pour l'affiche (en français, public non spécialiste) : comment on passe du son
aux caractéristiques données aux modèles, sur un vrai enregistrement (Fa mineur,
GuitarSet 04_SS2-88-F_comp, fenêtre 191, la même que fft_intro).

  1. on découpe le signal en fenêtres de 8192 échantillons (186 ms) qui se chevauchent à 50 %
  2. FFT de la fenêtre, puis on additionne l'énergie autour de chaque note de guitare : 47 nombres (Mi2 à Ré6)

-> results/windowing_intro.png et .pdf
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch, Rectangle

import commonDatabase as cd

RECORDING = "04_SS2-88-F_comp"
WINDOW = 191
NAMES = ["Do", "Ré♭", "Ré", "Mi♭", "Mi", "Fa", "Sol♭", "Sol", "La♭", "La", "Si♭", "Si"]
GREY, ORANGE = "#555555", "#850000"  # rouge bordeaux de l'affiche


def note_name(midi):
    return f"{NAMES[midi % 12]}{midi // 12 - 1}"


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=16)


def main():
    signal = cd.load_audio(os.path.join(cd.AUDIO_DIR, f"{RECORDING}_mic.wav"))
    hop, size, fs = cd.hop_size(), cd.WINDOW_SIZE, cd.SAMPLING_FREQ
    start = WINDOW * hop
    frame = signal[start : start + size]
    hann = np.hanning(size)

    notes = cd.NoteSpectrum(frame[None, :])[0]  # log10 de l'énergie par note
    notes_db = 10 * (notes - notes.max())

    style = {"font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(22, 7),
                                 gridspec_kw={"wspace": 0.35, "width_ratios": [1.5, 1]})
        # 1. Signal et fenêtres qui se chevauchent
        ax = axes[0]
        first, last = WINDOW - 2, WINDOW + 2
        a, b = first * hop, last * hop + size
        t = np.arange(a, b) / fs
        x = signal[a:b]
        peak = np.abs(x).max()
        ax.plot(t, x, color="#bbbbbb", lw=0.6)
        ts = np.arange(start, start + size) / fs
        ax.plot(ts, frame, color=ORANGE, lw=0.6)

        for tx in (ts[0], ts[-1]):
            ax.plot([tx, tx], [-1.1 * peak, 1.15 * peak], ":", color="#999999", lw=1, zorder=0)

        # Durée d'une fenêtre
        y = 1.3 * peak
        ax.annotate("", xy=(ts[-1], y), xytext=(ts[0], y),
                    arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=3))
        ax.text(ts.mean(), y + 0.08 * peak, "1 fenêtre = 186 ms", ha="center", va="bottom",
                fontsize=20, color=ORANGE)
        ax.text(t[0], 0.95 * peak, "Son", fontsize=18, va="bottom", color=GREY)

        ax.set_ylim(-1.2 * peak, 1.75 * peak)
        ax.set_xlim(t[0], t[-1])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Temps (s)", fontsize=20)

        # 2. Caractéristiques : une barre par note
        ax = axes[1]
        midis = cd.GUITAR_MIDI_NOTES
        ax.bar(np.arange(len(midis)), notes_db + 90, bottom=-90, color=GREY, width=0.8)
        ticks = [i for i, m_ in enumerate(midis) if m_ % 12 == 4] + [len(midis) - 1]
        ax.set_xticks(ticks, [note_name(midis[i]) for i in ticks])
        ax.set_xlim(-1, len(midis))
        ax.set_ylim(-90, 5)
        ax.set_xlabel("Note", fontsize=20)
        ax.set_ylabel("Énergie (dB)", fontsize=20)

        for ax in axes:
            clean(ax)
            ax.tick_params(labelsize=18)

        # Flèche : chaque fenêtre -> FFT -> 47 nombres
        fig.add_artist(ConnectionPatch((1.01, 0.5), (-0.2, 0.5), "axes fraction",
                                       "axes fraction", axesA=axes[0], axesB=axes[1],
                                       arrowstyle="-|>", lw=4, mutation_scale=30,
                                       color="black"))
        x0 = axes[0].get_position().x1
        x1 = axes[1].get_position().x0 - 0.2 * axes[1].get_position().width
        y = axes[0].get_position().y0 + 0.5 * axes[0].get_position().height
        fig.text((x0 + x1) / 2, y + 0.02, "FFT", ha="center", va="bottom", fontsize=20, color="black")

        os.makedirs(cd.RESULTS_DIR, exist_ok=True)
        for ext in ("png", "pdf"):
            path = os.path.join(cd.RESULTS_DIR, f"windowing_intro.{ext}")
            fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
            print(f"Saved {path}")


if __name__ == "__main__":
    main()
