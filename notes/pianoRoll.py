"""Piano roll of one test recording: the notes annotated as sounding against the notes
each trained model predicts, window by window.

Needs the models saved by notes/svmTraining.py, forestTraining.py and MLPTraining.py.
Writes notes/results/piano_roll.png.
"""

import argparse
import glob
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

import MLPTraining
import notesDatabase as nd

cd = nd.cd


def load_models():
    models = {}
    for name, label in (("svm", "SVM"), ("forest", "Random forest")):
        path = os.path.join(nd.MODELS_DIR, f"{name}.joblib")
        if os.path.exists(path):
            model = joblib.load(path)
            models[label] = model.predict
    path = os.path.join(nd.MODELS_DIR, "mlp.pt")
    if os.path.exists(path):
        state = torch.load(path)
        weights = [k for k in state if k.startswith("net.") and k.endswith(".weight")]
        hidden = [state[k].shape[0] for k in weights[:-1]]
        n = len(nd.NOTES)
        mlp = MLPTraining.NoteMLP(n, hidden, n, 0.0, np.zeros(n), np.ones(n))
        mlp.load_state_dict(state)
        models["MLP"] = lambda X: MLPTraining.predict(mlp, X.astype(np.float32))
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="05_Rock1-90-C#_solo",
                        help="recording name (default: a solo of test player 6)")
    parser.add_argument("--start", type=float, default=0.0, help="start time (s)")
    parser.add_argument("--duration", type=float, default=12.0, help="seconds shown")
    args = parser.parse_args()

    annotation = os.path.join(cd.ANNOTATION_DIR, f"{args.file}.jams")
    if not os.path.exists(annotation):
        names = sorted(os.path.basename(p)[:-5] for p in
                       glob.glob(os.path.join(cd.ANNOTATION_DIR, "05_*.jams")))
        raise SystemExit(f"No {annotation}. Test recordings: {', '.join(names[:6])}, ...")
    windows = cd.SeperateInWindows(cd.load_audio(
        os.path.join(cd.AUDIO_DIR, f"{args.file}_mic.wav")))
    X = cd.NoteSpectrum(windows)
    Y = nd.window_notes(len(windows), nd.load_notes(annotation))

    hop = cd.hop_size() / cd.SAMPLING_FREQ
    times = (np.arange(len(Y)) * cd.hop_size() + cd.WINDOW_SIZE / 2) / cd.SAMPLING_FREQ
    shown = (times >= args.start) & (times < args.start + args.duration)
    used = np.flatnonzero(Y[shown].any(0))  # notes sounding in the excerpt, +-3 semitones
    if len(used) == 0:
        raise SystemExit("No note sounds in this excerpt: change --start")
    lo, hi = max(used.min() - 3, 0), min(used.max() + 4, len(nd.NOTES))

    models = load_models()
    if not models:
        raise SystemExit(f"No models in {nd.MODELS_DIR}: run the training scripts first")

    fig, axes = plt.subplots(len(models), 1, figsize=(14, 3.4 * len(models)), sharex=True)
    axes = np.atleast_1d(axes)
    # 0 nothing, 1 correct, 2 missed (annotated only), 3 extra (predicted only)
    cmap = ListedColormap(["white", "#2E7D32", "#F9A825", "#C62828"])
    extent = [times[shown][0] - hop / 2, times[shown][-1] + hop / 2, lo - 0.5, hi - 0.5]
    for ax, (label, predict) in zip(axes, models.items()):
        P = predict(X[shown]).astype(bool)
        T = Y[shown].astype(bool)
        img = np.where(T & P, 1, np.where(T, 2, np.where(P, 3, 0)))[:, lo:hi]
        ax.imshow(img.T, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=3,
                  extent=extent, interpolation="nearest")
        m = nd.note_metrics(T, P)
        ax.set_title(f"{label}: F1 {m['f1'] * 100:.1f} % on this excerpt "
                     f"(precision {m['precision'] * 100:.0f} %, recall {m['recall'] * 100:.0f} %)",
                     fontsize=10)
        ticks = np.arange(lo, hi)
        ax.set_yticks(ticks, [nd.NOTE_NAMES[t] for t in ticks], fontsize=6)
        ax.set_ylabel("Note")
    axes[-1].set_xlabel("Time (s)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.colors[1:]]
    fig.legend(handles, ["correct", "missed (sounding, not predicted)",
                         "extra (predicted, not sounding)"],
               loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"Piano roll, {args.file} ({args.start:.0f}-"
                 f"{args.start + args.duration:.0f} s)", y=1.03)
    fig.tight_layout()
    os.makedirs(nd.RESULTS_DIR, exist_ok=True)
    path = os.path.join(nd.RESULTS_DIR, "piano_roll.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")
    plt.show()


if __name__ == "__main__":
    main()
