"""Dataset for note prediction: which guitar notes are sounding in each window.

Inputs are the same 47 note energies as the chord models (Hann window + FFT pooled
into one semitone band per guitar note, MIDI 40-86); the feature extraction is reused
from chords/commonDatabase.py. Outputs are 47 binary labels, one per guitar note:
1 if the note_midi annotations say that note is sounding at the window centre. Several
notes can sound at once, so this is a multi-label problem.

Both comp and solo recordings are used by default: the note annotations describe what
is played in both, unlike the chord labels.
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

NOTES_DIR = os.path.dirname(os.path.abspath(__file__))
# Reuse the chord project's feature extraction (appended so that notes/ wins on
# module names shared by both folders, like svmTraining).
sys.path.append(os.path.join(os.path.dirname(NOTES_DIR), "chords"))
import commonDatabase as cd  # noqa: E402

NOTES = cd.GUITAR_MIDI_NOTES  # MIDI numbers of the 47 inputs and the 47 outputs
NOTE_NAMES = [f"{n}{m // 12 - 1}" for m in NOTES
              for n in [["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][m % 12]]]

RESULTS_DIR = os.path.join(NOTES_DIR, "results")
MODELS_DIR = os.path.join(NOTES_DIR, "models")
DEFAULT_TRAIN_PLAYERS = cd.DEFAULT_TRAIN_PLAYERS
DEFAULT_TEST_PLAYERS = cd.DEFAULT_TEST_PLAYERS


def load_notes(path):
    """(start, end, midi) of every annotated note in a .jams file."""
    with open(path) as f:
        jam = json.load(f)
    return [(n["time"], n["time"] + n["duration"], int(round(n["value"])))
            for a in jam["annotations"] if a["namespace"] == "note_midi"
            for n in a["data"]]


def window_notes(n_windows, notes):
    """(n_windows, 47) 0/1 matrix: note sounding at each window centre."""
    centres = (np.arange(n_windows) * cd.hop_size() + cd.WINDOW_SIZE / 2) / cd.SAMPLING_FREQ
    labels = np.zeros((n_windows, len(NOTES)), dtype=np.uint8)
    for start, end, midi in notes:
        if NOTES[0] <= midi <= NOTES[-1]:
            labels[(centres >= start) & (centres < end), midi - NOTES[0]] = 1
    return labels


def cache_path():
    return os.path.join(
        cd.DATA_DIR,
        f"notes_w{cd.WINDOW_SIZE}_o{cd.overlapPercentage}_n{cd.N_FFT}"
        f"_m{NOTES[0]}-{NOTES[-1]}.npz",
    )


def build_database(verbose=True):
    """Features and note labels for every recording, cached in data/."""
    path = cache_path()
    if os.path.exists(path):
        return dict(np.load(path))

    X, Y, player, solo = [], [], [], []
    files = sorted(glob.glob(os.path.join(cd.ANNOTATION_DIR, "*.jams")))
    if not files:
        raise FileNotFoundError(f"No .jams files in {cd.ANNOTATION_DIR}")
    start = time.perf_counter()
    for i, annotation_path in enumerate(files):
        name = os.path.splitext(os.path.basename(annotation_path))[0]
        windows = cd.SeperateInWindows(
            cd.load_audio(os.path.join(cd.AUDIO_DIR, f"{name}_mic.wav")))
        X.append(cd.NoteSpectrum(windows))
        Y.append(window_notes(len(windows), load_notes(annotation_path)))
        player.append(np.full(len(windows), name[:2]))
        solo.append(np.full(len(windows), name.endswith("_solo")))
        if verbose and (i + 1) % 60 == 0:
            print(f"  {i + 1}/{len(files)} files ({time.perf_counter() - start:.0f} s)")

    db = {"X": np.concatenate(X), "Y": np.concatenate(Y),
          "player": np.concatenate(player), "solo": np.concatenate(solo)}
    np.savez(path, **db)
    if verbose:
        print(f"Saved {len(db['Y'])} windows to {path}")
    return db


def select(db, players, comp_only):
    mask = np.isin(db["player"], players)
    if comp_only:
        mask &= ~db["solo"]
    return db["X"][mask], db["Y"][mask]


def load_split(train_players=None, test_players=None, comp_only=False):
    """Return X_train, Y_train, X_test, Y_test for the given player ids ("00"-"05")."""
    train_players = train_players or DEFAULT_TRAIN_PLAYERS
    test_players = test_players or DEFAULT_TEST_PLAYERS
    overlap = set(train_players) & set(test_players)
    if overlap:
        raise ValueError(f"Players in both train and test sets: {sorted(overlap)}")
    db = build_database()
    return (*select(db, train_players, comp_only), *select(db, test_players, comp_only))


def add_split_arguments(parser):
    parser.add_argument("--train-players", nargs="+", default=DEFAULT_TRAIN_PLAYERS,
                        help="player ids used for training (default: 00-04)")
    parser.add_argument("--test-players", nargs="+", default=DEFAULT_TEST_PLAYERS,
                        help="player ids used for testing (default: 05)")
    parser.add_argument("--comp-only", action="store_true",
                        help="only the comp recordings (default: comp and solo)")
    return parser


def load_split_from_args(args):
    return load_split(args.train_players, args.test_players, args.comp_only)


measure_latency = cd.measure_latency


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def note_metrics(Y_true, Y_pred):
    """Frame-level transcription metrics, counted over every (window, note) pair.

    precision = TP / (TP + FP), recall = TP / (TP + FN), F1 their harmonic mean.
    accuracy = TP / (TP + FP + FN) (the MIREX frame accuracy; correct silences do
    not count, otherwise predicting "no note" everywhere would score ~95 %).
    exact_match = share of windows where all 47 outputs are right.
    """
    Y_true, Y_pred = Y_true.astype(bool), Y_pred.astype(bool)
    tp = (Y_true & Y_pred).sum()
    fp = (~Y_true & Y_pred).sum()
    fn = (Y_true & ~Y_pred).sum()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(2 * precision * recall / max(precision + recall, 1e-12)),
        "accuracy": float(tp / max(tp + fp + fn, 1)),
        "exact_match": float((Y_true == Y_pred).all(axis=1).mean()),
    }


def report(model_name, Y_test, Y_pred, extra, args):
    """Print the test performance and save it to notes/results/<model_name>.json."""
    metrics = note_metrics(Y_test, Y_pred)
    per_note = {}
    for j, name in enumerate(NOTE_NAMES):
        if Y_test[:, j].any() or Y_pred[:, j].any():
            m = note_metrics(Y_test[:, j : j + 1], Y_pred[:, j : j + 1])
            per_note[name] = {"f1": m["f1"], "n_true": int(Y_test[:, j].sum())}
    result = {
        "model": model_name,
        **metrics,
        "train_players": args.train_players,
        "test_players": args.test_players,
        "comp_only": args.comp_only,
        "n_test": int(len(Y_test)),
        "mean_notes_per_window": float(Y_test.sum(1).mean()),
        "per_note": per_note,
        **extra,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{model_name}.json"), "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item())

    print(f"\n=== {model_name} (notes) ===")
    print(f"F1                 : {metrics['f1'] * 100:.2f} %  "
          f"(precision {metrics['precision'] * 100:.1f} %, recall {metrics['recall'] * 100:.1f} %)")
    print(f"Frame accuracy     : {metrics['accuracy'] * 100:.2f} %  (TP / (TP + FP + FN))")
    print(f"Exact match        : {metrics['exact_match'] * 100:.2f} %  ({len(Y_test)} windows)")
    for key in ("n_parameters", "ops_per_inference", "latency_single_ms",
                "latency_batch_us", "train_time_s"):
        if key in extra:
            print(f"{key:<19}: {extra[key]:,.4g}")
    return result


if __name__ == "__main__":
    parser = add_split_arguments(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    X_train, Y_train, X_test, Y_test = load_split_from_args(args)
    print(f"Inputs and outputs per window: {X_train.shape[1]} notes "
          f"({NOTE_NAMES[0]}-{NOTE_NAMES[-1]})")
    print(f"Train: {len(Y_train)} windows | Test: {len(Y_test)} windows")
    print(f"Notes sounding per window (train): mean {Y_train.sum(1).mean():.2f}, "
          f"silent windows {100 * (Y_train.sum(1) == 0).mean():.0f} %")
    counts = Y_train.sum(0)
    print("Train windows per note:")
    print("  " + ", ".join(f"{n} {c}" for n, c in zip(NOTE_NAMES, counts)))
