"""Feature extraction and dataset loading shared by every training script.

Pipeline for each GuitarSet recording:
  1. Cut the mono-mic audio into windows of WINDOW_SIZE samples, overlapping by
     overlapPercentage %.
  2. Apply a Hann window and take a zero-padded FFT.
  3. Pool the power spectrum into one band per playable guitar note (a semitone
     wide, centred on the note's frequency), then take log10. Those per-note
     energies are the model inputs.
  4. Label each window with the chord at its centre (from annotations/), or
     "N" (silence) when no string is sounding.

Features are cached in data/ so they are only computed once per parameter set.
"""

import argparse
import glob
import json
import os
import time
import wave

import numpy as np

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
SAMPLING_FREQ = 44100  # Hz
overlapPercentage = 50  # % overlap between consecutive windows
WINDOW_SIZE = 8192  # samples (~186 ms)
N_FFT = 16384  # zero-padded FFT length (2.7 Hz bin spacing)

# Standard tuning, 22 frets: E2 (MIDI 40) to D6 (MIDI 86).
GUITAR_MIDI_NOTES = np.arange(40, 87)

ROOTS = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]
SILENCE = "N"
# Sorted like the dataset labels: "A#:maj" ... "G:min", then silence.
CLASS_NAMES = sorted(f"{r}:{q}" for r in ROOTS for q in ("maj", "min")) + [SILENCE]
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

# GuitarSet also contains 7 and hdim7 chords. A dominant 7th contains a major
# triad, so it is folded into maj. A half-diminished chord is neither major nor
# minor, so those windows are dropped (None).
QUALITY_MAP = {"maj": "maj", "min": "min", "7": "maj", "hdim7": None}

DEFAULT_TRAIN_PLAYERS = ["00", "01", "02", "03", "04"]  # players 1-5
DEFAULT_TEST_PLAYERS = ["05"]  # player 6

CHORDS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CHORDS_DIR)  # repository root, which holds data/
DATA_DIR = os.path.join(ROOT_DIR, "data")
ANNOTATION_DIR = os.path.join(DATA_DIR, "annotations")
AUDIO_DIR = os.path.join(DATA_DIR, "audio_mono-mic")
RESULTS_DIR = os.path.join(CHORDS_DIR, "results")
MODELS_DIR = os.path.join(CHORDS_DIR, "models")


def hop_size():
    return int(WINDOW_SIZE * (1 - overlapPercentage / 100))


def note_frequencies():
    return 440.0 * 2.0 ** ((GUITAR_MIDI_NOTES - 69) / 12.0)


def note_pooling_matrix():
    """(n_fft_bins, n_notes) 0/1 matrix summing FFT bins into semitone bands."""
    freqs = np.fft.rfftfreq(N_FFT, d=1.0 / SAMPLING_FREQ)
    centres = note_frequencies()
    low, high = centres * 2 ** (-1 / 24), centres * 2 ** (1 / 24)
    pool = (freqs[:, None] >= low[None, :]) & (freqs[:, None] < high[None, :])
    if not pool.any(axis=0).all():
        raise ValueError("N_FFT too small: some note bands contain no FFT bin")
    return pool.astype(np.float64)


_POOL = None
_HANN = None


# --------------------------------------------------------------------------- #
# Audio and annotations
# --------------------------------------------------------------------------- #
def load_audio(path):
    with wave.open(path, "rb") as w:
        if w.getframerate() != SAMPLING_FREQ or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit {SAMPLING_FREQ} Hz audio")
        raw = w.readframes(w.getnframes())
        channels = w.getnchannels()
    signal = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if channels > 1:
        signal = signal.reshape(-1, channels).mean(axis=1)
    return signal


def load_annotations(path):
    """Return (chords, notes): lists of (start, end, value) and (start, end)."""
    with open(path) as f:
        jam = json.load(f)
    chord_annotations = [a for a in jam["annotations"] if a["namespace"] == "chord"]
    # The first chord annotation is the lead sheet (maj/min/7/hdim7); the second
    # is the detailed performed transcription.
    chords = [
        (c["time"], c["time"] + c["duration"], c["value"])
        for c in chord_annotations[0]["data"]
    ]
    notes = [
        (n["time"], n["time"] + n["duration"])
        for a in jam["annotations"]
        if a["namespace"] == "note_midi"
        for n in a["data"]
    ]
    return chords, notes


def simplify_chord(value):
    root, quality = value.split(":")
    mapped = QUALITY_MAP.get(quality)
    return None if mapped is None else f"{root}:{mapped}"


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def SeperateInWindows(signal):
    """Overlapping windows, shape (n_windows, WINDOW_SIZE)."""
    if len(signal) < WINDOW_SIZE:
        return np.empty((0, WINDOW_SIZE))
    frames = np.lib.stride_tricks.sliding_window_view(signal, WINDOW_SIZE)
    return frames[:: hop_size()]


def NoteSpectrum(windows):
    """Hann window + FFT, pooled into log10 energy per guitar note."""
    global _POOL, _HANN
    if _POOL is None:
        _POOL = note_pooling_matrix()
        _HANN = np.hanning(WINDOW_SIZE)
    spectrum = np.fft.rfft(windows * _HANN, n=N_FFT, axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    return np.log10(power @ _POOL + 1e-10).astype(np.float32)


def window_labels(n_windows, chords, notes):
    """Class index per window (-1 = drop), using the label at the window centre."""
    centres = (np.arange(n_windows) * hop_size() + WINDOW_SIZE / 2) / SAMPLING_FREQ
    labels = np.full(n_windows, -1, dtype=np.int64)
    for start, end, value in chords:
        name = simplify_chord(value)
        if name is not None:
            labels[(centres >= start) & (centres < end)] = CLASS_INDEX[name]
    sounding = np.zeros(n_windows, dtype=bool)
    for start, end in notes:
        sounding |= (centres >= start) & (centres < end)
    labels[~sounding] = CLASS_INDEX[SILENCE]
    return labels


def extract_file(audio_path, annotation_path):
    windows = SeperateInWindows(load_audio(audio_path))
    chords, notes = load_annotations(annotation_path)
    return NoteSpectrum(windows), window_labels(len(windows), chords, notes)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
def cache_path():
    return os.path.join(
        DATA_DIR,
        f"features_w{WINDOW_SIZE}_o{overlapPercentage}_n{N_FFT}"
        f"_m{GUITAR_MIDI_NOTES[0]}-{GUITAR_MIDI_NOTES[-1]}.npz",
    )


def build_database(verbose=True):
    """Extract features for every recording (comp and solo) and cache them."""
    path = cache_path()
    if os.path.exists(path):
        return dict(np.load(path))

    X, y, player, solo = [], [], [], []
    files = sorted(glob.glob(os.path.join(ANNOTATION_DIR, "*.jams")))
    if not files:
        raise FileNotFoundError(f"No .jams files in {ANNOTATION_DIR}")
    start = time.perf_counter()
    for i, annotation_path in enumerate(files):
        name = os.path.splitext(os.path.basename(annotation_path))[0]
        audio_path = os.path.join(AUDIO_DIR, f"{name}_mic.wav")
        features, labels = extract_file(audio_path, annotation_path)
        X.append(features)
        y.append(labels)
        player.append(np.full(len(labels), name[:2]))
        solo.append(np.full(len(labels), name.endswith("_solo")))
        if verbose and (i + 1) % 30 == 0:
            print(f"  {i + 1}/{len(files)} files ({time.perf_counter() - start:.0f} s)")

    db = {
        "X": np.concatenate(X),
        "y": np.concatenate(y),
        "player": np.concatenate(player),
        "solo": np.concatenate(solo),
    }
    np.savez(path, **db)
    if verbose:
        print(f"Saved {len(db['y'])} windows to {path}")
    return db


def select(db, players, include_solo):
    mask = np.isin(db["player"], players) & (db["y"] >= 0)
    if not include_solo:
        mask &= ~db["solo"]
    return db["X"][mask], db["y"][mask]


def load_split(train_players=None, test_players=None, include_solo=False):
    """Return X_train, y_train, X_test, y_test for the given player ids ("00"-"05")."""
    train_players = train_players or DEFAULT_TRAIN_PLAYERS
    test_players = test_players or DEFAULT_TEST_PLAYERS
    overlap = set(train_players) & set(test_players)
    if overlap:
        raise ValueError(f"Players in both train and test sets: {sorted(overlap)}")
    db = build_database()
    return (*select(db, train_players, include_solo),
            *select(db, test_players, include_solo))


def add_split_arguments(parser):
    parser.add_argument("--train-players", nargs="+", default=DEFAULT_TRAIN_PLAYERS,
                        help="player ids used for training (default: 00-04)")
    parser.add_argument("--test-players", nargs="+", default=DEFAULT_TEST_PLAYERS,
                        help="player ids used for testing (default: 05)")
    parser.add_argument("--include-solo", action="store_true",
                        help="also use the solo recordings (default: comp only)")
    return parser


def load_split_from_args(args):
    return load_split(args.train_players, args.test_players, args.include_solo)


# --------------------------------------------------------------------------- #
# Evaluation helpers shared by the training scripts
# --------------------------------------------------------------------------- #
def measure_latency(predict, X, n_single=300):
    """Median latency (ms) of predicting one window, and batch time per window (us)."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), size=min(n_single, len(X)), replace=False)
    predict(X[idx[:10]])  # warm-up
    times = []
    for i in idx:
        sample = X[i : i + 1]
        t0 = time.perf_counter()
        predict(sample)
        times.append(time.perf_counter() - t0)
    t0 = time.perf_counter()
    predict(X)
    batch = time.perf_counter() - t0
    return float(np.median(times) * 1e3), float(batch / len(X) * 1e6)


def report(model_name, y_test, y_pred, extra, args):
    """Print the test performance and save it to results/<model_name>.json."""
    from sklearn.metrics import accuracy_score, confusion_matrix

    accuracy = accuracy_score(y_test, y_pred)
    labels = np.arange(len(CLASS_NAMES))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    per_class = {
        CLASS_NAMES[i]: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
        for i in labels
    }
    result = {
        "model": model_name,
        "accuracy": float(accuracy),
        "train_players": args.train_players,
        "test_players": args.test_players,
        "include_solo": args.include_solo,
        "n_test": int(len(y_test)),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm.tolist(),
        **extra,
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{model_name}.json"), "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item())

    print(f"\n=== {model_name} ===")
    print(f"Test accuracy      : {accuracy * 100:.2f} %  ({len(y_test)} windows)")
    for key in ("n_parameters", "ops_per_inference", "latency_single_ms",
                "latency_batch_us", "train_time_s"):
        if key in extra:
            print(f"{key:<19}: {extra[key]:,.4g}")
    worst = sorted((v, k) for k, v in per_class.items() if v is not None)[:5]
    print("Worst classes      : " + ", ".join(f"{k} {v * 100:.0f}%" for v, k in worst))
    return result


if __name__ == "__main__":
    parser = add_split_arguments(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    X_train, y_train, X_test, y_test = load_split_from_args(args)
    print(f"Features per window: {X_train.shape[1]}")
    print(f"Train: {len(y_train)} windows | Test: {len(y_test)} windows")
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES))
    print("Train windows per class:")
    for name, c in zip(CLASS_NAMES, counts):
        print(f"  {name:<7}{c}")
