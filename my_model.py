"""
my_model.py - the ONLY file you need to edit to plug your model into
chord_trainer.py.

chord_trainer.py will:
  1. call load_model() once when you press Start
  2. record audio from the chosen input at SAMPLE_RATE (mono, float32, -1..1)
  3. every HOP_S seconds, call predict(model, audio, SAMPLE_RATE) on the most
     recent WINDOW_S seconds of audio

Chord names returned by predict() must match the names in the GUI's chord
list exactly (e.g. "Am", "C", "G"), otherwise they count as wrong.
"""

import numpy as np

# ---- settings: match these to how your model was trained -------------------
SAMPLE_RATE = 22050   # Hz the model expects
WINDOW_S = 1.0        # seconds of audio fed to the model per prediction
HOP_S = 0.25          # how often to predict (seconds)

# Set to False once your real model is wired in. While True, a fake model that
# guesses randomly is used so you can test the GUI and the scoring pipeline.
USE_DEMO = True


def load_model():
    """Load and return your model object (anything; it is passed to predict)."""
    if USE_DEMO:
        return None

    # --- examples, keep ONE and adapt -----------------------------------
    # import joblib;  return joblib.load("chord_model.joblib")           # scikit-learn
    # import torch;   m = torch.load("chord_model.pt"); m.eval(); return m  # PyTorch
    # import tensorflow as tf; return tf.keras.models.load_model("chord_model.keras")
    raise NotImplementedError("Edit load_model() in my_model.py")


def predict(model, audio: np.ndarray, sample_rate: int):
    """
    audio: 1-D float32 numpy array, length = WINDOW_S * SAMPLE_RATE.
    Return either "Am"  or  ("Am", 0.93)  (label, optional confidence 0..1).
    """
    if USE_DEMO:
        rng = np.random.default_rng()
        return str(rng.choice(["C", "D", "E", "G", "A", "Am", "Dm", "Em", "F"])), 0.0

    # --- put your feature extraction + inference here -------------------
    # Example (librosa features -> scikit-learn):
    #   import librosa
    #   chroma = librosa.feature.chroma_cqt(y=audio, sr=sample_rate).mean(axis=1)
    #   label = model.predict(chroma.reshape(1, -1))[0]
    #   conf  = model.predict_proba(chroma.reshape(1, -1)).max()
    #   return str(label), float(conf)
    raise NotImplementedError("Edit predict() in my_model.py")