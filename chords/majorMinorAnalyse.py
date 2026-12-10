"""Why minor chords are predicted as major: compare the spectra of confused windows.

Uses the trained MLP (models/mlp.pt, from MLPTraining.py) on the test players.
  1. FFT of one minor window predicted as the major chord on the same root, next to
     a correctly recognised major window, with the chord's notes marked.
  2. Same two windows as the 47 note energies the models actually receive.
  3. Average energy per interval above the root (all roots folded together) for:
     minor windows recognised as minor, minor windows predicted as major, and
     major windows recognised as major. The minor third (m3) is the only note that
     separates the minor chord from the major one.
  4. Which third the guitarist actually plays (from the note_midi annotations) in
     the minor windows predicted as major, against the minor windows recognised.

Writes results/major_minor_fft.png.
"""

import argparse
import glob
import json
import os
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import torch

import commonDatabase as cd
import MLPTraining

INTERVALS = ["R", "b2", "2", "m3", "M3", "4", "b5", "5", "b6", "6", "b7", "7"]
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def load_mlp(n_features):
    path = os.path.join(cd.MODELS_DIR, "mlp.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run MLPTraining.py first")
    state = torch.load(path)
    hidden = [state[k].shape[0] for k in state if k.startswith("net.") and k.endswith(".weight")][:-1]
    model = MLPTraining.MLP(n_features, hidden, len(cd.CLASS_NAMES), 0.0,
                            np.zeros(n_features), np.ones(n_features))
    model.load_state_dict(state)
    return model.eval()


def test_windows(players, include_solo):
    """Features, labels, and (file, window index) of every labelled test window."""
    X, y, where = [], [], []
    for path in sorted(glob.glob(os.path.join(cd.ANNOTATION_DIR, "*.jams"))):
        name = os.path.splitext(os.path.basename(path))[0]
        if name[:2] not in players or (name.endswith("_solo") and not include_solo):
            continue
        audio = os.path.join(cd.AUDIO_DIR, f"{name}_mic.wav")
        features, labels = cd.extract_file(audio, path)
        keep = np.flatnonzero(labels >= 0)
        X.append(features[keep])
        y.append(labels[keep])
        where += [(audio, i) for i in keep]
    return np.concatenate(X), np.concatenate(y), where


def root_pc(class_name):
    return PITCH_CLASSES.index(class_name.split(":")[0])


def chord_marks(class_name):
    """Pitch classes of root, minor third, major third and fifth."""
    r = root_pc(class_name)
    return {"root": r, "minor 3rd": (r + 3) % 12, "major 3rd": (r + 4) % 12,
            "5th": (r + 7) % 12}


MARK_COLORS = {"root": "black", "minor 3rd": "tab:red", "major 3rd": "tab:blue",
               "5th": "tab:grey"}


def window_spectrum(audio_path, index):
    signal = cd.load_audio(audio_path)
    start = index * cd.hop_size()
    frame = signal[start : start + cd.WINDOW_SIZE] * np.hanning(cd.WINDOW_SIZE)
    spectrum = np.abs(np.fft.rfft(frame, n=cd.N_FFT))
    freqs = np.fft.rfftfreq(cd.N_FFT, 1 / cd.SAMPLING_FREQ)
    return freqs, 20 * np.log10(spectrum / spectrum.max() + 1e-9)


THIRD_CATEGORIES = [("minor 3rd only", "tab:red"), ("no 3rd (root/5th only)", "lightgrey"),
                    ("major 3rd only", "tab:blue"), ("both thirds", "tab:purple")]


def played_third(audio_path, index, class_name, cache):
    """Which third of the chord the guitarist plays at the window centre (note_midi)."""
    name = os.path.basename(audio_path).replace("_mic.wav", "")
    if name not in cache:
        with open(os.path.join(cd.ANNOTATION_DIR, f"{name}.jams")) as f:
            cache[name] = [(n["time"], n["time"] + n["duration"], round(n["value"]) % 12)
                           for a in json.load(f)["annotations"]
                           if a["namespace"] == "note_midi" for n in a["data"]]
    t = (index * cd.hop_size() + cd.WINDOW_SIZE / 2) / cd.SAMPLING_FREQ
    pcs = {pc for start, end, pc in cache[name] if start <= t < end}
    root = root_pc(class_name)
    minor, major = (root + 3) % 12 in pcs, (root + 4) % 12 in pcs
    if minor and major:
        return "both thirds"
    if minor:
        return "minor 3rd only"
    if major:
        return "major 3rd only"
    return "no 3rd (root/5th only)"


def interval_profile(X, class_names):
    """Fraction of each window's energy per interval above its chord root."""
    power = 10.0 ** X.astype(np.float64)
    pcs = cd.GUITAR_MIDI_NOTES % 12
    folded = np.stack([power[:, pcs == k].sum(1) for k in range(12)], axis=1)
    folded /= folded.sum(1, keepdims=True)
    roots = np.array([root_pc(c) for c in class_names])
    return np.stack([np.roll(f, -r) for f, r in zip(folded, roots)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-players", nargs="+", default=cd.DEFAULT_TEST_PLAYERS)
    parser.add_argument("--include-solo", action="store_true")
    parser.add_argument("--root", default=None,
                        help="chord root for the example, e.g. C# (default: most confused)")
    args = parser.parse_args()

    X, y, where = test_windows(args.test_players, args.include_solo)
    model = load_mlp(X.shape[1])
    pred = MLPTraining.predict(model, X.astype(np.float32))
    names = np.array(cd.CLASS_NAMES)

    is_min = np.char.endswith(names[y], ":min")
    is_maj = np.char.endswith(names[y], ":maj")
    same_root_major = np.array([n.replace(":min", ":maj") for n in names[y]])
    confused = is_min & (names[pred] == same_root_major)
    min_ok = is_min & (pred == y)
    maj_ok = is_maj & (pred == y)
    print(f"Minor windows: {is_min.sum()}, predicted as the major chord on the same root: "
          f"{confused.sum()} ({100 * confused.sum() / is_min.sum():.0f} %)")

    # Example: the root with the most minor -> major confusions (or --root).
    roots = np.array([n.split(":")[0] for n in names[y]])
    root = args.root or max(set(roots[confused]), key=lambda r: (confused & (roots == r)).sum())
    energy = X.max(1)  # pick loud windows: the clearest examples
    cand_confused = np.flatnonzero(confused & (roots == root))
    cand_major = np.flatnonzero(maj_ok & (roots == root))
    if len(cand_confused) == 0 or len(cand_major) == 0:
        raise SystemExit(f"No confused {root}:min or correct {root}:maj window in the test set")
    a = cand_confused[np.argmax(energy[cand_confused])]
    b = cand_major[np.argmax(energy[cand_major])]
    examples = [(a, f"{root}:min window predicted {names[pred[a]]}", "tab:red"),
                (b, f"{root}:maj window predicted {names[pred[b]]}", "tab:blue")]
    marks = chord_marks(f"{root}:maj")

    fig = plt.figure(figsize=(16, 11))
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.1], width_ratios=[1.5, 1])

    # 1. Raw FFT of each example, 70-1300 Hz, with the chord notes marked.
    for col, (idx, title, color) in enumerate(examples):
        ax = fig.add_subplot(grid[0, col])
        freqs, db = window_spectrum(*where[idx])
        band = (freqs >= 70) & (freqs <= 1300)
        ax.plot(freqs[band], db[band], color=color, lw=0.8)
        for midi in cd.GUITAR_MIDI_NOTES:
            label = next((k for k, pc in marks.items() if pc == midi % 12), None)
            if label:
                f = 440 * 2 ** ((midi - 69) / 12)
                if f <= 1300:
                    ax.axvline(f, color=MARK_COLORS[label], lw=1, ls="--", alpha=0.7)
        ax.set_xscale("log")
        ax.set_xticks([82, 110, 165, 220, 330, 440, 660, 880, 1200],
                      ["82", "110", "165", "220", "330", "440", "660", "880", "1200"])
        ax.set_ylim(-80, 3)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        audio, i = where[idx]
        ax.set_title(f"FFT: {title}\n{os.path.basename(audio)}, "
                     f"t = {i * cd.hop_size() / cd.SAMPLING_FREQ:.2f} s", fontsize=10)
    handles = [plt.Line2D([], [], color=c, ls="--", label=f"{k} ({PITCH_CLASSES[marks[k]]})")
               for k, c in MARK_COLORS.items()]
    fig.axes[0].legend(handles=handles, fontsize=8, loc="lower left")

    # 2. The 47 note energies the models receive, coloured by role in the chord.
    for col, (idx, title, _) in enumerate(examples):
        ax = fig.add_subplot(grid[1, col])
        values = X[idx] - X[idx].max()
        colors = []
        for midi in cd.GUITAR_MIDI_NOTES:
            label = next((k for k, pc in marks.items() if pc == midi % 12), None)
            colors.append(MARK_COLORS[label] if label else "lightgrey")
        ax.bar(np.arange(len(values)), values - values.min(), bottom=values.min(),
               color=colors)
        octave_c = [i for i, m in enumerate(cd.GUITAR_MIDI_NOTES) if m % 12 in (4,)]
        ax.set_xticks(octave_c, [f"E{cd.GUITAR_MIDI_NOTES[i] // 12 - 1}" for i in octave_c])
        ax.set_ylabel("log10 energy (0 = loudest note)")
        ax.set_title(f"Model input (47 note energies): {title}", fontsize=10)

    # 3. Average interval profile over the whole test set.
    ax = fig.add_subplot(grid[2, 0])
    groups = [(min_ok, "minor, recognised as minor", "tab:red"),
              (confused, "minor, predicted as major (same root)", "tab:orange"),
              (maj_ok, "major, recognised as major", "tab:blue")]
    width = 0.27
    for k, (mask, label, color) in enumerate(groups):
        profile = interval_profile(X[mask], names[y[mask]]).mean(0) * 100
        ax.bar(np.arange(12) + (k - 1) * width, profile, width, color=color,
               label=f"{label} (n={mask.sum()})")
    ax.set_xticks(np.arange(12), INTERVALS)
    ax.set_xlabel("Interval above the chord root (all roots folded together)")
    ax.set_ylabel("Share of the window's energy (%)")
    ax.set_title("Average energy per interval: minor third (m3) vs major third (M3)",
                 fontsize=10)
    ax.legend(fontsize=8)

    # 4. Which third is actually played, from the note annotations.
    ax = fig.add_subplot(grid[2, 1])
    cache = {}
    rows = [(confused, "minor predicted\nas major"), (min_ok, "minor recognised\nas minor")]
    shares = []
    for mask, _ in rows:
        counts = Counter(played_third(*where[k], names[y[k]], cache)
                         for k in np.flatnonzero(mask))
        shares.append([100 * counts[c] / mask.sum() for c, _ in THIRD_CATEGORIES])
    left = np.zeros(len(rows))
    for j, (category, color) in enumerate(THIRD_CATEGORIES):
        values = np.array([s[j] for s in shares])
        ax.barh(range(len(rows)), values, left=left, color=color, label=category)
        for i, v in enumerate(values):
            if v >= 6:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=9)
        left += values
    ax.set_yticks(range(len(rows)), [label for _, label in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of windows")
    ax.set_title("Third actually played (note annotations)", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)

    fig.suptitle(f"Why {root}:min is predicted as {root}:maj (MLP, test players "
                 f"{', '.join(args.test_players)})", fontsize=13)
    fig.tight_layout()
    os.makedirs(cd.RESULTS_DIR, exist_ok=True)
    path = os.path.join(cd.RESULTS_DIR, "major_minor_fft.png")
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")

    for mask, label, _ in groups:
        profile = interval_profile(X[mask], names[y[mask]]).mean(0) * 100
        print(f"  {label:<40} m3 {profile[3]:5.1f} %   M3 {profile[4]:5.1f} %")
    for (_, label), share in zip(rows, shares):
        print(f"  {label.replace(chr(10), ' '):<28} played: " + ", ".join(
            f"{c} {v:.0f}%" for (c, _), v in zip(THIRD_CATEGORIES, share)))
    plt.show()


if __name__ == "__main__":
    main()
