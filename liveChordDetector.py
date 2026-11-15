"""Détection d'accords en direct (micro) avec le modèle entraîné dans le notebook.

Installation :  pip install numpy scikit-learn joblib sounddevice
Utilisation  :  python live_chord_detector.py                  # micro par défaut
                python live_chord_detector.py --list-devices
                python live_chord_detector.py --device 2 --min-rms 0.02
                python live_chord_detector.py --wav test.wav    # simule un flux depuis un fichier (test)
"""
import argparse
import collections
import sys
import time

import joblib
import numpy as np


class ChordDetector:
    """Même chaîne de traitement que le notebook : Hann, zero-padding, rfft, bins des notes, normalisation."""

    def __init__(self, bundle, smooth=5):
        self.model = bundle["model"]
        self.sr = bundle["sr"]
        self.window = int(bundle["window_sec"] * self.sr)
        self.hop = int(bundle["hop_sec"] * self.sr)
        self.pad = bundle["pad_factor"]
        self.hann = np.hanning(self.window)
        n_fft = self.window * self.pad
        freq_bins = np.fft.rfftfreq(n_fft, d=1 / self.sr)
        note_freqs = np.asarray(bundle["note_freqs"])
        self.n_fft = n_fft
        self.bins = np.abs(freq_bins[None, :] - note_freqs[:, None]).argmin(axis=1)
        self.classes = list(self.model.classes_)
        self.history = collections.deque(maxlen=smooth)

    def features(self, window):
        spec = np.abs(np.fft.rfft(window * self.hann, n=self.n_fft))
        x = spec[self.bins]
        x = x / (x.max() + 1e-9)
        return np.log10(x + 1e-3) / 3 + 1

    def process(self, window, min_rms):
        """Retourne (étiquette lissée, confiance, rms) pour une fenêtre audio de longueur self.window."""
        rms = float(np.sqrt(np.mean(window ** 2)))
        if rms < min_rms:                       # trop faible : on ne regarde pas le spectre
            proba = np.zeros(len(self.classes))
            proba[self.classes.index("silence")] = 1.0
        else:
            proba = self.model.predict_proba(self.features(window)[None, :])[0]
        self.history.append(proba)
        mean = np.mean(self.history, axis=0)
        k = int(mean.argmax())
        return self.classes[k], float(mean[k]), rms


def run_wav(det, path, min_rms):
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != det.sr:
        sys.exit(f"le fichier est à {sr} Hz, le modèle attend {det.sr} Hz")
    for i in range(0, len(audio) - det.window + 1, det.hop):
        label, conf, rms = det.process(audio[i:i + det.window], min_rms)
        print(f"{i / sr:7.2f} s  {label:>8}  {conf:4.2f}  rms={rms:.4f}")


def run_mic(det, device, min_rms):
    import sounddevice as sd
    buf = np.zeros(det.window, dtype=np.float32)
    lock_free = collections.deque()

    def callback(indata, frames, time_info, status):
        lock_free.append(indata[:, 0].copy())

    last = None
    print("Écoute... Ctrl+C pour arrêter. (rms = niveau du micro ; réglez --min-rms si besoin)")
    with sd.InputStream(samplerate=det.sr, channels=1, dtype="float32", device=device,
                        blocksize=det.hop, callback=callback):
        try:
            while True:
                if not lock_free:
                    time.sleep(0.005)
                    continue
                chunk = lock_free.popleft()
                buf = np.concatenate([buf, chunk])[-det.window:]
                label, conf, rms = det.process(buf, min_rms)
                bar = "#" * min(int(rms * 200), 30)
                sys.stdout.write(f"\r{label:>8}  conf={conf:4.2f}  niveau {bar:<30} rms={rms:.3f}   ")
                sys.stdout.flush()
        except KeyboardInterrupt:
            print("\narrêt.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="chord_model.joblib")
    p.add_argument("--device", default=None, help="indice ou nom du micro (voir --list-devices)")
    p.add_argument("--min-rms", type=float, default=0.01, help="en dessous de ce niveau -> silence")
    p.add_argument("--smooth", type=int, default=5, help="nombre de fenêtres moyennées")
    p.add_argument("--wav", help="analyse un fichier .wav au lieu du micro")
    p.add_argument("--list-devices", action="store_true")
    a = p.parse_args()

    if a.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return
    det = ChordDetector(joblib.load(a.model), smooth=a.smooth)
    if a.wav:
        run_wav(det, a.wav, a.min_rms)
    else:
        device = int(a.device) if a.device is not None and a.device.isdigit() else a.device
        run_mic(det, device, a.min_rms)


if __name__ == "__main__":
    main()