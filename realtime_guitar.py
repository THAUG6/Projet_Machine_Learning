"""
Real-time guitar note prediction using the exact feature pipeline from
temporel_overlap.ipynb.

Required files in the same directory:
    guitar_model.pth
    guitar_scaler.pkl
    guitar_encoder.pkl

Install:
    pip install numpy sounddevice torch scikit-learn joblib librosa
"""

import queue
import time

import joblib
import librosa
import numpy as np
import sounddevice as sd
import torch
import torch.nn as nn


# Match the notebook exactly
SAMPLE_RATE = 44100
WINDOW_SEC = 0.4
HOP_SEC = 0.05
PAD_FACTOR = 2

WINDOW_SIZE = int(WINDOW_SEC * SAMPLE_RATE)  # 17640
HOP_SIZE = int(HOP_SEC * SAMPLE_RATE)        # 2205
N_FFT = WINDOW_SIZE * PAD_FACTOR             # 35280

# Same 45 MIDI notes as the notebook: MIDI 40 through 84
MIDI_NOTES = np.arange(40, 85)
NOTE_FREQS = librosa.midi_to_hz(MIDI_NOTES)

# Match FrequencyOfWindows(): np.hanning, then rfft with zero-padding
HANN = np.hanning(WINDOW_SIZE).astype(np.float64)
FREQ_BINS = np.fft.rfftfreq(N_FFT, d=1 / SAMPLE_RATE)
NOTE_BIN_INDICES = np.abs(
    FREQ_BINS[None, :] - NOTE_FREQS[:, None]
).argmin(axis=1)


class NoteClassifier(nn.Module):
    def __init__(self, input_size, num_classes):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the exact preprocessing and class mapping fitted during training
    scaler = joblib.load("guitar_scaler.pkl")
    encoder = joblib.load("guitar_encoder.pkl")

    input_size = int(scaler.n_features_in_)
    num_classes = len(encoder.classes_)

    if input_size != len(MIDI_NOTES):
        raise ValueError(
            f"The scaler expects {input_size} features, but this notebook's "
            f"feature extractor produces {len(MIDI_NOTES)}. Make sure these "
            "files were saved by the training notebook shown in this chat."
        )

    model = NoteClassifier(input_size, num_classes).to(device)
    state = torch.load(
        "guitar_model.pth",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()

    # Audio callback only queues blocks; feature extraction/inference happens
    # in the main thread to avoid blocking the audio stream.
    audio_queue = queue.Queue(maxsize=32)

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"\nAudio status: {status}")
        try:
            audio_queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            # Drop the oldest block so predictions don't fall further behind.
            try:
                audio_queue.get_nowait()
                audio_queue.put_nowait(indata[:, 0].copy())
            except queue.Empty:
                pass
            except queue.Full:
                pass

    # Rolling 0.4-second window, updated every 0.05 seconds
    rolling = np.zeros(WINDOW_SIZE, dtype=np.float32)
    samples_seen = 0
    last_label = None
    last_print = 0.0

    def extract_features(audio_window):
        # Same as FrequencyOfWindows() in the notebook:
        # Hann window -> zero-padded rFFT -> magnitude -> 45 nearest bins.
        spectrum = np.abs(
            np.fft.rfft(
                audio_window.astype(np.float64) * HANN,
                n=N_FFT,
            )
        )
        features = spectrum[NOTE_BIN_INDICES].astype(np.float64)

        # The notebook applies StandardScaler directly; no log1p.
        features = scaler.transform(features.reshape(1, -1))
        return torch.tensor(features, dtype=torch.float32, device=device)

    print(f"Loaded model on {device}")
    print(f"Window: {WINDOW_SEC:.2f} s; update interval: {HOP_SEC:.2f} s")
    print("Input features: 45 note-frequency magnitudes (MIDI 40–84)")
    print("Listening to the default microphone. Press Ctrl+C to stop.")
    print("Tip: use single notes first; this model predicts one class at a time.\n")

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=HOP_SIZE,
            callback=audio_callback,
        ):
            while True:
                chunk = audio_queue.get()
                n = len(chunk)

                if n >= WINDOW_SIZE:
                    rolling[:] = chunk[-WINDOW_SIZE:]
                else:
                    rolling[:-n] = rolling[n:]
                    rolling[-n:] = chunk

                samples_seen += n

                # Don't predict until the first full 0.4-second window exists.
                if samples_seen < WINDOW_SIZE:
                    continue

                x = extract_features(rolling)

                with torch.no_grad():
                    logits = model(x)
                    probs = torch.softmax(logits, dim=1)[0]
                    class_idx = int(torch.argmax(probs).item())
                    confidence = float(probs[class_idx].item())

                original_label = int(encoder.inverse_transform([class_idx])[0])

                if original_label == -1:
                    note_name = "silence/unknown"
                else:
                    note_name = librosa.midi_to_note(original_label)

                now = time.monotonic()
                # Print each update (roughly 20 predictions/s).
                print(
                    f"\rNote: {note_name:>14} | MIDI: {original_label:>3} "
                    f"| model confidence: {confidence:5.1%}   ",
                    end="",
                    flush=True,
                )
                last_label = original_label
                last_print = now

    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
