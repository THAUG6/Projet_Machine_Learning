"""The chord pipeline of chords/ applied to the "isolated guitar chords" dataset
(https://huggingface.co/datasets/severyn-k/isolated-guitar-chords).

The dataset: ~5.5 s WAV clips of one strummed chord each (Fender FA-15 acoustic
guitar), one folder per class (A, A#, A#m, ..., Gm, Noise), with its own Train/Test
split. The files are downloaded once by huggingface_hub into its cache and read
directly as WAV (datasets.load_dataset would need the torchcodec package to decode
them).

Features are exactly those of chords/commonDatabase.py: windows of WINDOW_SIZE samples
with overlapPercentage % overlap, Hann window, FFT pooled into the 47 guitar notes,
log10. Every window of a clip gets the clip's label. In chord clips, windows more than
SILENCE_DB below the clip's loudest window (silence before the strum, end of the decay)
are dropped; Noise clips keep all their windows.

Labels use the same 25 classes as chords/ ("A" -> "A:maj", "Am" -> "A:min",
"Noise" -> silence "N"), so models from both datasets can be applied to each other.
"""

import argparse
import glob
import importlib.util
import json
import os
import sys
import time
import wave
from collections import Counter

import numpy as np
from scipy.signal import resample_poly

ISOLATED_DIR = os.path.dirname(os.path.abspath(__file__))
CHORDS_DIR = os.path.join(os.path.dirname(ISOLATED_DIR), "chords")
sys.path.append(CHORDS_DIR)
import commonDatabase as cd  # noqa: E402

REPO_ID = "severyn-k/isolated-guitar-chords"
SILENCE_DB = 30  # drop chord-clip windows this many dB below the clip's loudest window
RESULTS_DIR = os.path.join(ISOLATED_DIR, "results")
MODELS_DIR = os.path.join(ISOLATED_DIR, "models")
CLASS_NAMES = cd.CLASS_NAMES
SPLITS = {"train": "Train", "test": "Test"}


def chords_module(name):
    """Import a chords/ script (e.g. svmTraining) under another name, since this
    folder has scripts with the same names."""
    spec = importlib.util.spec_from_file_location(f"chords_{name}",
                                                  os.path.join(CHORDS_DIR, f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dataset_dir():
    """Local copy of the dataset (downloaded on first use, ~430 MB)."""
    from huggingface_hub import snapshot_download
    return snapshot_download(REPO_ID, repo_type="dataset")


def folder_to_class(folder):
    if folder == "Noise":
        return cd.CLASS_INDEX[cd.SILENCE]
    quality = "min" if folder.endswith("m") else "maj"
    return cd.CLASS_INDEX[f"{folder.rstrip('m')}:{quality}"]


def load_audio(path):
    """Mono float signal at SAMPLING_FREQ, whatever the file's rate/width/channels."""
    with wave.open(path, "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width == 2:
        signal = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    elif width == 3:  # 24-bit: pad each sample to 32 bits
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signal = (np.pad(b, ((0, 0), (1, 0))).view("<i4").ravel() / 2.0**31)
    elif width == 4:
        signal = np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2.0**31
    else:
        raise ValueError(f"{path}: unsupported sample width {width}")
    if channels > 1:
        signal = signal.reshape(-1, channels).mean(axis=1)
    if rate != cd.SAMPLING_FREQ:
        g = np.gcd(rate, cd.SAMPLING_FREQ)
        signal = resample_poly(signal, cd.SAMPLING_FREQ // g, rate // g)
    return signal


def cache_path():
    return os.path.join(cd.DATA_DIR, f"isolated_w{cd.WINDOW_SIZE}_o{cd.overlapPercentage}"
                                     f"_n{cd.N_FFT}_s{SILENCE_DB}.npz")


def build_database(verbose=True):
    """Features of every kept window, with label, split, clip id; cached in data/."""
    path = cache_path()
    if os.path.exists(path):
        return dict(np.load(path))
    root = dataset_dir()
    X, y, split, clip, n_dropped = [], [], [], [], 0
    clip_names = []
    t0 = time.perf_counter()
    for split_name, folder in SPLITS.items():
        for f in sorted(glob.glob(os.path.join(root, "data", folder, "*", "*.wav"))):
            label = folder_to_class(os.path.basename(os.path.dirname(f)))
            features = cd.NoteSpectrum(cd.SeperateInWindows(load_audio(f)))
            if label != cd.CLASS_INDEX[cd.SILENCE] and len(features):
                energy = np.log10(np.sum(10.0 ** features.astype(np.float64), axis=1))
                keep = energy >= energy.max() - SILENCE_DB / 10
                n_dropped += int((~keep).sum())
                features = features[keep]
            X.append(features)
            y.append(np.full(len(features), label))
            split.append(np.full(len(features), split_name))
            clip.append(np.full(len(features), len(clip_names)))
            clip_names.append(os.path.relpath(f, os.path.join(root, "data")))
    db = {"X": np.concatenate(X), "y": np.concatenate(y), "split": np.concatenate(split),
          "clip": np.concatenate(clip), "clip_names": np.array(clip_names)}
    np.savez(path, **db)
    if verbose:
        print(f"Saved {len(db['y'])} windows from {len(clip_names)} clips to {path} "
              f"({n_dropped} quiet windows dropped, {time.perf_counter() - t0:.0f} s)")
    return db


def load_split():
    """X_train, y_train, X_test, y_test, clip ids of the test windows."""
    db = build_database()
    tr, te = db["split"] == "train", db["split"] == "test"
    return db["X"][tr], db["y"][tr], db["X"][te], db["y"][te], db["clip"][te]


def clip_vote(y_pred, clips):
    """Majority vote of the window predictions of each clip: {clip id: class}."""
    return {c: Counter(y_pred[clips == c]).most_common(1)[0][0] for c in np.unique(clips)}


measure_latency = cd.measure_latency


def report(model_name, y_test, y_pred, clips, extra):
    """Print window and clip accuracy; save results/<model_name>.json."""
    from sklearn.metrics import confusion_matrix

    window_acc = float((y_test == y_pred).mean())
    votes = clip_vote(y_pred, clips)
    truth = {c: y_test[clips == c][0] for c in votes}
    clip_acc = float(np.mean([votes[c] == truth[c] for c in votes]))
    labels = np.arange(len(CLASS_NAMES))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    per_class = {CLASS_NAMES[i]: (float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None)
                 for i in labels}
    result = {"model": model_name, "accuracy": window_acc, "clip_accuracy": clip_acc,
              "n_test": int(len(y_test)), "n_test_clips": len(votes),
              "per_class_accuracy": per_class, "confusion_matrix": cm.tolist(), **extra}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{model_name}.json"), "w") as f:
        json.dump(result, f, indent=2, default=lambda o: o.item())

    print(f"\n=== {model_name} (isolated chords) ===")
    print(f"Window accuracy    : {window_acc * 100:.2f} %  ({len(y_test)} windows)")
    print(f"Clip accuracy      : {clip_acc * 100:.2f} %  ({len(votes)} clips, majority vote)")
    for key in ("n_parameters", "ops_per_inference", "latency_single_ms",
                "latency_batch_us", "train_time_s"):
        if key in extra:
            print(f"{key:<19}: {extra[key]:,.4g}")
    worst = sorted((v, k) for k, v in per_class.items() if v is not None)[:5]
    print("Worst classes      : " + ", ".join(f"{k} {v * 100:.0f}%" for v, k in worst))
    return result


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    X_train, y_train, X_test, y_test, clips = load_split()
    print(f"Features per window: {X_train.shape[1]}")
    print(f"Train: {len(y_train)} windows | Test: {len(y_test)} windows, "
          f"{len(np.unique(clips))} clips")
    counts = np.bincount(y_train, minlength=len(CLASS_NAMES))
    print("Train windows per class: " + ", ".join(
        f"{n} {c}" for n, c in zip(CLASS_NAMES, counts)))
