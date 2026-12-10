from collections import Counter
from pathlib import Path

import mirdata
import librosa
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import LeaveOneGroupOut

DATA_HOME = Path(r"bonData")
OUTPUT_FILE = Path("dataset_fenetres_v2.npz")   # nouveau nom : ne pas écraser l'ancien jeu
SAMPLING_RATE = 44100
TEST_PLAYER = "05"

# --- Changement 1 : fenêtre = une seule FFT, sans zero-padding ni réflexion ---------------
# Avant : fenêtre 0.2 s analysée avec n_fft=16384 (0.37 s) -> près de la moitié de chaque
# trame était du signal "réfléchi" artificiel, et la résolution réelle (~10 Hz) ne
# séparait pas deux demi-tons sous ~F3. Les fondamentales et tierces des accords de
# guitare sont justement dans cette zone.
# Maintenant : 32768 échantillons (0.743 s) -> demi-lobe de Hann ~2.7 Hz (E2->F2 = 4.9 Hz).
N_FFT = 32768
WINDOW_SIZE = N_FFT
WINDOW_SEC = WINDOW_SIZE / SAMPLING_RATE

# --- Changement 2 : hop plus grand --------------------------------------------------------
# Avant : 0.01 s avec fenêtre 0.2 s = 95 % de recouvrement, donc des milliers de lignes
# quasi identiques (les petits amas serrés du t-SNE). 0.05 s suffit largement.
HOP_SEC = 0.05
HOP_SIZE = int(HOP_SEC * SAMPLING_RATE)

HZ_NOTES = librosa.midi_to_hz(np.arange(40, 89))
FREQS = np.fft.rfftfreq(N_FFT, 1 / SAMPLING_RATE)
MASKS = [(FREQS >= f * 2 ** (-1 / 24)) & (FREQS < f * 2 ** (1 / 24)) for f in HZ_NOTES]
HANN = np.hanning(N_FFT).astype(np.float64)

ROOTS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def bands(y):
    """Énergie par demi-ton (MIDI 40 à 88) sur une fenêtre de N_FFT échantillons."""
    spec = np.abs(np.fft.rfft(y[:N_FFT] * HANN)) ** 2
    v = np.array([spec[m].sum() for m in MASKS])
    v = v / (v.sum() + 1e-12)
    return np.log1p(1000 * v)


# --- Changement 3 : étiquettes -------------------------------------------------------------
# Avant : tout ce qui ne commençait pas par min/hdim/dim devenait "maj", y compris sus2,
# sus4 et power chords (5), qui n'ont PAS de tierce : ces fenêtres ne peuvent pas être
# distinguées d'un majeur ou d'un mineur à l'écoute, c'est du bruit d'étiquette.
# Maintenant : on les écarte.
NO_THIRD = ("sus", "5", "1")


def simplify_chord(label):
    if label == "N":
        return None
    note, _, quality = label.partition(":")
    base = quality.split("/")[0]
    if base.startswith(NO_THIRD):
        return None
    mode = "min" if base.startswith(("min", "hdim", "dim")) else "maj"
    return f"{note}:{mode}"


def list_raw_qualities():
    """À lancer d'abord : liste les qualités d'accords brutes et ce qu'elles deviennent."""
    guitarset = mirdata.initialize("guitarset", data_home=str(DATA_HOME))
    guitarset.download(["index"])
    cnt = Counter()
    for t in guitarset.load_tracks().values():
        if t.mode != "comp":
            continue
        for lab in t.inferred_chords.labels:
            cnt[lab.partition(":")[2] or "(vide = maj)"] += 1
    for q, n in cnt.most_common():
        print(f"{q:15s} {n:6d}  ->", simplify_chord(f"C:{q}" if q[0] != "(" else "C"))


def chord_in_window(intervals, labels, t0, t1):
    inside = np.where((intervals[:, 0] <= t0) & (intervals[:, 1] >= t1))[0]
    if len(inside) == 0:
        return None
    return simplify_chord(labels[inside[0]])


def build_dataset():
    guitarset = mirdata.initialize("guitarset", data_home=str(DATA_HOME))
    guitarset.download(["index"])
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


# --- Changement 4 (facultatif, utilisable sans régénérer) : augmentation par transposition --
# Décaler tout le spectre de s demi-tons = transposer l'accord de s demi-tons. Un accord
# majeur reste majeur : seule la fondamentale change. Cela multiplie les données et
# équilibre majeur/mineur sur toutes les fondamentales.
# ATTENTION : à appliquer UNIQUEMENT sur les données d'entraînement, après le découpage
# train/test (ou à l'intérieur de chaque pli LOGO), sinon une copie décalée d'une fenêtre de
# test se retrouve dans l'entraînement.
def transpose(X, y, shift):
    Xs = np.empty_like(X)
    fill = X.min(axis=1, keepdims=True)          # "pas d'énergie" pour les bords
    Xs[:] = fill
    if shift > 0:
        Xs[:, shift:] = X[:, :-shift]
    elif shift < 0:
        Xs[:, :shift] = X[:, -shift:]
    else:
        Xs[:] = X
    ys = np.array([f"{ROOTS[(ROOTS.index(c.split(':')[0]) + shift) % 12]}:{c.split(':')[1]}" for c in y])
    return Xs, ys


def augment_transpose(X, y, shifts=(-2, -1, 1, 2)):
    Xs, ys = [X], [y]
    for s in shifts:
        xa, ya = transpose(X, y, s)
        Xs.append(xa); ys.append(ya)
    return np.vstack(Xs), np.concatenate(ys)


# --- Changement 5 (facultatif, sans régénérer) : chroma à 12 classes de hauteur -------------
def to_chroma(X):
    """Replie les 49 demi-tons en 12 classes de hauteur (toutes octaves confondues)."""
    v = np.expm1(X.astype(np.float64)) / 1000
    pc = np.arange(40, 89) % 12                  # 0 = C, comme ROOTS
    C = np.stack([v[:, pc == k].sum(axis=1) for k in range(12)], axis=1)
    C /= C.sum(axis=1, keepdims=True) + 1e-12
    return np.log1p(1000 * C).astype(np.float32)


def evaluate(y_true, y_pred, nom_modele=""):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    print(f"=== {nom_modele} ===")
    print(f"Accuracy : {acc:.3f} | F1 macro : {f1:.3f}")
    print(classification_report(y_true, y_pred, zero_division=0))
    return {"accuracy": acc, "f1_macro": f1}


if __name__ == "__main__":
    build_dataset()
