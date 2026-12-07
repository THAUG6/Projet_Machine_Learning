"""
Figure pour affiche : du signal audio au vecteur de notes
(fenêtrage -> fenêtre de Hann -> FFT -> énergie par note).

Dépendances : numpy, matplotlib
Utilisation :
    python figure_fenetrage_fft.py
    python figure_fenetrage_fft.py --font Book.ttf --font-bold Bold.ttf --font-italic Italic.ttf

Le signal est synthétique (accord de Mi majeur) ; les paramètres de traitement
sont ceux du pipeline (fenêtre 0,1 s, FFT 16384 points, notes MIDI 40 à 88).
"""
import argparse

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

# ----------------------------------------------------------------------------
# Paramètres du pipeline
# ----------------------------------------------------------------------------
SR = 44100            # fréquence d'échantillonnage (Hz)
WINDOW_SEC = 0.1      # durée d'une fenêtre (s)
N_FFT = 16384         # taille de la FFT (zéro-padding au-delà de la fenêtre)
WIN = int(WINDOW_SEC * SR)   # 4410 échantillons
FMAX_PLOT = 400       # fréquence max affichée sur le spectre (Hz)

# Couleurs
INK = "#1d2433"
MUTED = "#6b7385"
BLUE = "#2b6cb0"
BLUE_L = "#9ec3e8"
ORANGE = "#d9822b"


# ----------------------------------------------------------------------------
# Police
# ----------------------------------------------------------------------------
FONT_FILES = {"regular": None, "bold": None, "italic": None}


def configure_font(regular=None, bold=None, italic=None):
    """Polices à partir de fichiers .ttf/.otf (un fichier par style).
    Sans fichier : Sagona Book / Inter si installées, sinon DejaVu Sans."""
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
    """FontProperties pour un style ('regular', 'bold', 'italic') et une taille.
    Utilise le fichier dédié s'il a été fourni, sinon le style synthétique."""
    path = FONT_FILES.get(style)
    if path:
        return font_manager.FontProperties(fname=path, size=size)
    return font_manager.FontProperties(
        weight="bold" if style == "bold" else "normal",
        style="italic" if style == "italic" else "normal", size=size)


# ----------------------------------------------------------------------------
# Signal synthétique : accord de Mi majeur (Mi2 Si2 Mi3 Sol#3 Si3 Mi4)
# ----------------------------------------------------------------------------
def make_signal(duration=0.6, seed=0):
    rng = np.random.default_rng(seed)
    chord_hz = [82.41, 123.47, 164.81, 207.65, 246.94, 329.63]
    t = np.arange(int(duration * SR)) / SR
    sig = np.zeros_like(t)
    for f in chord_hz:
        for k in range(1, 5):                       # fondamentale + 3 harmoniques
            sig += (1 / k) * np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6.28))
    sig *= np.exp(-2.2 * t)                         # décroissance
    sig += 0.05 * rng.standard_normal(len(t))       # bruit
    sig /= np.abs(sig).max()
    return t, sig, chord_hz


# ----------------------------------------------------------------------------
# Traitement : fenêtre -> Hann -> FFT -> 49 bandes de notes -> log
# ----------------------------------------------------------------------------
def process_window(frame):
    hann = np.hanning(len(frame))
    framed = frame * hann

    padded = np.zeros(N_FFT)                        # zéro-padding
    padded[:len(framed)] = framed
    spec = np.abs(np.fft.rfft(padded)) ** 2         # spectre de puissance
    freqs = np.fft.rfftfreq(N_FFT, 1 / SR)

    midi = np.arange(40, 89)                        # Mi2 (40) à Mi6 (88)
    hz_notes = 440 * 2 ** ((midi - 69) / 12)
    masks = [(freqs >= f * 2 ** (-1 / 24)) & (freqs < f * 2 ** (1 / 24)) for f in hz_notes]

    v = np.array([spec[m].sum() for m in masks])
    v = v / (v.sum() + 1e-12)                       # normalisation
    feat = np.log1p(1000 * v)                       # compression log
    return hann, framed, spec, freqs, midi, hz_notes, feat


# ----------------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------------
def legend_above(ax, handles=None, ncol=1):
    """Légende placée au-dessus du graphique, hors des données."""
    kwargs = dict(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=False,
                  fontsize=11.5, ncol=ncol, labelcolor=INK, handlelength=1.6)
    if handles is None:
        ax.legend(**kwargs)
    else:
        ax.legend(handles=handles, **kwargs)


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=3, labelsize=11)


def build_figure():
    t, sig, chord_hz = make_signal()
    start = int(0.22 * SR)                          # début de la fenêtre illustrée
    frame = sig[start:start + WIN]
    hann, framed, spec, freqs, midi, hz_notes, feat = process_window(frame)

    fig = plt.figure(figsize=(20, 7.2), dpi=200, facecolor="white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.30], hspace=0.30, wspace=0.34,
                          left=0.04, right=0.985, top=0.72, bottom=0.04)
    axs = [fig.add_subplot(gs[0, i]) for i in range(4)]
    caps = [fig.add_subplot(gs[1, i]) for i in range(4)]
    for c in caps:
        c.axis("off")

    fig.text(0.04, 0.955, "Du signal audio au vecteur de notes",
             fontproperties=fp("bold", 30), color=INK, va="center")
    fig.text(0.04, 0.905,
             "Fenêtrage et FFT : comment chaque fenêtre de 0,1 s devient 49 valeurs (Mi2 à Mi6)",
             fontproperties=fp("italic", 16), color=MUTED, va="center")

    titles = ["1  Découpage en fenêtres", "2  Fenêtre de Hann",
              "3  FFT : spectre de puissance", "4  Énergie par note"]
    for ax, title in zip(axs, titles):
        style(ax)
        ax.set_title(title, loc="left", fontproperties=fp("bold", 18), pad=50)

    # ---- 1. signal + fenêtres glissantes ----
    ax = axs[0]
    ax.plot(t, sig, color=MUTED, lw=0.7)
    for i in range(4):
        s = start / SR + i * 0.05       # pas élargi (0,05 s) pour la lisibilité
        main = i == 0
        ax.add_patch(Rectangle((s, -1.15), WINDOW_SEC, 2.3,
                               facecolor=BLUE if main else BLUE_L,
                               alpha=0.30 if main else 0.22,
                               edgecolor=BLUE, lw=1.6 if main else 0.8))
    ax.set_xlim(0, t[-1] + 1 / SR)
    ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel("temps (s)", fontsize=12)
    ax.set_ylabel("amplitude", fontsize=12)
    legend_above(ax, [
        Patch(facecolor=BLUE, alpha=0.35, edgecolor=BLUE, label="fenêtre de 0,1 s"),
        Patch(facecolor=BLUE_L, alpha=0.3, edgecolor=BLUE,
              label="fenêtres suivantes (pas de 0,01 s en vrai)"),
    ])

    # ---- 2. fenêtre brute x Hann ----
    ax = axs[1]
    tt = np.arange(WIN) / SR * 1000
    ax.plot(tt, frame, color=BLUE_L, lw=1.2, label="signal brut")
    ax.plot(tt, hann, color=ORANGE, lw=2.2, ls="--", label="fenêtre de Hann")
    ax.plot(tt, framed, color=BLUE, lw=1.6, label="signal × Hann")
    ax.set_xlim(0, tt[-1])
    ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel("temps dans la fenêtre (ms)", fontsize=12)
    legend_above(ax, ncol=2)

    # ---- 3. spectre de puissance + bandes de notes ----
    ax = axs[2]
    sel = freqs <= FMAX_PLOT
    for j, f in enumerate(hz_notes):
        if f > FMAX_PLOT:
            break
        if j % 2 == 0:                  # une bande sur deux, pour voir les bandes
            ax.axvspan(f * 2 ** (-1 / 24), f * 2 ** (1 / 24),
                       color=BLUE_L, alpha=0.45, lw=0)
    ax.plot(freqs[sel], spec[sel], color=BLUE, lw=1.8)
    ax.set_xlim(70, FMAX_PLOT)
    ax.set_ylim(0, spec[sel].max() * 1.18)
    ax.set_yticks([])
    ax.set_ylabel("puissance", fontsize=12)
    names = ["Mi2", "Si2", "Mi3", "Sol#3", "Si3", "Mi4"]
    ax.set_xticks(chord_hz)
    ax.set_xticklabels([f"{n}\n{f:.0f}" for n, f in zip(names, chord_hz)], fontsize=10.5)
    ax.set_xlabel("note jouée et sa fréquence (Hz)", fontsize=12)
    legend_above(ax, [Patch(facecolor=BLUE_L, alpha=0.45,
                            label="bande d'une note (±½ demi-ton)")])

    # ---- 4. vecteur de 49 notes ----
    ax = axs[3]
    colors = [BLUE if m % 12 in (4, 8, 11) else BLUE_L for m in midi]  # Mi, Sol#, Si
    ax.bar(np.arange(49), feat, color=colors, width=0.75)
    ax.set_xticks([0, 12, 24, 36, 48])
    ax.set_xticklabels(["Mi2", "Mi3", "Mi4", "Mi5", "Mi6"])
    ax.set_xlabel("note (MIDI 40 à 88)", fontsize=12)
    ax.set_ylabel("log(1 + 1000 × énergie normalisée)", fontsize=12)
    legend_above(ax, [
        Patch(facecolor=BLUE, label="Mi, Sol#, Si (notes de l'accord)"),
        Patch(facecolor=BLUE_L, label="autres notes (harmoniques)"),
    ])

    # ---- textes sous chaque panneau ----
    texts = [
        "Le signal est découpé en fenêtres de\n4410 échantillons qui glissent dans le temps.",
        "Chaque fenêtre est multipliée par une\nfenêtre de Hann pour adoucir les bords.",
        "FFT de 16384 points (zéro-padding), puis\nsomme de l'énergie dans 49 bandes de notes.",
        "Normalisation puis log : un vecteur de\n49 valeurs, entrée du classifieur d'accords.",
    ]
    for c, txt in zip(caps, texts):
        c.text(0, 0.9, txt, fontsize=13, color=MUTED, va="top", ha="left", linespacing=1.4)

    # ---- flèches entre les panneaux ----
    for x in (0.2535, 0.4985, 0.7435):
        fig.add_artist(FancyArrowPatch((x - 0.012, 0.52), (x + 0.012, 0.52),
                                       transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=26, color=INK, lw=2))
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--font", help="fichier de police normale (ex. Sagona Book .ttf)")
    parser.add_argument("--font-bold", help="fichier de police gras")
    parser.add_argument("--font-italic", help="fichier de police italique")
    parser.add_argument("--out", default="traitement_fenetrage_fft.png", help="image de sortie")
    args = parser.parse_args()

    print("Police :", configure_font(args.font, args.font_bold, args.font_italic))
    fig = build_figure()
    fig.savefig(args.out, dpi=200, facecolor="white")
    print("Image enregistrée :", args.out)


# python .\figure.py --font "sagonaFont\sagona\SAGONABOOK.TTF" --font-bold "sagonaFont\sagona\SAGONABOOKBOLD.TTF" --font-italic "sagonaFont\sagona\SAGONABOOKITALIC.TTF"