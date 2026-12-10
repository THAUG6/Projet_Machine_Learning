from pathlib import Path

import mirdata
import librosa
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from scipy.ndimage import uniform_filter1d

DATA_HOME = Path(r"data\GuitarSet")
OUTPUT_FILE = Path("dataset_fenetres.npz")
SAMPLING_RATE = 44100
WINDOW_SEC = 0.5 # on garde tu les durée de fenetre constante ??
HOP_SEC = 0.1
N_FFT = 16384
TEST_PLAYER = "05"

WINDOW_SIZE = int(WINDOW_SEC * SAMPLING_RATE)
HOP_SIZE = int(HOP_SEC * SAMPLING_RATE)

HZ_NOTES = librosa.midi_to_hz(np.arange(40, 89))
FREQS = librosa.fft_frequencies(sr=SAMPLING_RATE, n_fft=N_FFT)
MASKS = [(FREQS >= f * 2 ** (-1 / 24)) & (FREQS < f * 2 ** (1 / 24)) for f in HZ_NOTES]

def bands(y):
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=N_FFT // 4)) ** 2
    spec = S.mean(axis=1)
    v = np.array([spec[m].sum() for m in MASKS])
    v = v / (v.sum() + 1e-12)
    return np.log1p(1000 * v)

def simplify_chord(label):
    if label == "N":
        return None
    note, _, quality = label.partition(":")
    quality = "min" if quality.startswith(("min", "hdim", "dim")) else "maj"
    return f"{note}:{quality}"

def chord_in_window(intervals, labels, t0, t1):
    inside = np.where((intervals[:, 0] <= t0) & (intervals[:, 1] >= t1))[0]
    if len(inside) == 0:
        return None
    return simplify_chord(labels[inside[0]])

def build_dataset():
    guitarset = mirdata.initialize("guitarset", data_home=str(DATA_HOME))
    tracks = guitarset.load_tracks()

    X, y, players, styles, track_ids, t_starts, audio_paths = [], [], [], [], [], [], []

    comp_tracks = [t for t in tracks.values() if t.mode == "comp"]
    for i, t in enumerate(comp_tracks, 1):
        print(f"[{i}/{len(comp_tracks)}] {t.track_id}")
        signal, _ = librosa.load(t.audio_mic_path, sr=SAMPLING_RATE, mono=True)
        chords = t.inferred_chords

        for start in range(0, len(signal) - WINDOW_SIZE + 1, HOP_SIZE):
            t0 = start / SAMPLING_RATE
            t1 = t0 + WINDOW_SEC
            chord = chord_in_window(chords.intervals, chords.labels, t0, t1)
            if chord is None:
                continue

            X.append(bands(signal[start:start + WINDOW_SIZE]))
            y.append(chord)
            players.append(t.player_id)
            styles.append(t.style)
            track_ids.append(t.track_id)
            t_starts.append(t0)
            audio_paths.append(t.audio_mic_path)

    np.savez(
        OUTPUT_FILE,
        X=np.array(X, dtype=np.float32),
        y=np.array(y),
        player=np.array(players),
        style=np.array(styles),
        track=np.array(track_ids),
        t_start=np.array(t_starts),
        audio_path=np.array(audio_paths),
    )
    print(f"\n{len(y)} fenêtres sauvegardées dans {OUTPUT_FILE}")

def load_dataset():
    data = np.load(OUTPUT_FILE)
    return {k: data[k] for k in data.files}

def split_fixe(data):
    test = data["player"] == TEST_PLAYER
    return np.where(~test)[0], np.where(test)[0]

def splits_logo(data):
    return LeaveOneGroupOut().split(data["X"], data["y"], groups=data["player"])

def load_window_audio(data, i):
    y, _ = librosa.load(data["audio_path"][i], sr=SAMPLING_RATE, mono=True, offset=float(data["t_start"][i]), duration=WINDOW_SEC,)
    return y

def evaluate(y_true, y_pred, nom_modele=""):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"=== {nom_modele} ===")
    print(f"Accuracy : {acc:.3f} | F1 macro : {f1:.3f}")
    print(classification_report(y_true, y_pred, zero_division=0))
    return {"accuracy": acc, "f1_macro": f1}

def lisser_vote(y_pred, tracks, classes, k=9):
    """Vote majoritaire sur k fenêtres consécutives, piste par piste."""
    idx = np.searchsorted(classes, y_pred)
    one_hot = np.eye(len(classes))[idx]
    votes = np.zeros_like(one_hot)
    for piste in set(tracks):
        m = tracks == piste
        votes[m] = uniform_filter1d(one_hot[m], size=k, axis=0, mode="nearest")
    return classes[votes.argmax(axis=1)]

if __name__ == "__main__":
    build_dataset()