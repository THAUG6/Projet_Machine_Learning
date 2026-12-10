"""Cross-dataset test: do chord models generalise from one dataset to the other?

- GuitarSet models (chords/models/) evaluated on the isolated-chords test split.
- Isolated-chords models (isolated_chords/models/) evaluated on the GuitarSet test
  player (05, comp), the test set of chords/.
Both use the same features and the same 25 classes. Run the training scripts of both
folders first. Writes results/cross_dataset.json.
"""

import json
import os

import joblib
import numpy as np
import torch

import isolatedDatabase as idb

cd = idb.cd
chord_mlp = idb.chords_module("MLPTraining")
NAMES = {"svm": "SVM", "forest": "Random forest", "mlp": "MLP"}


def load_models(models_dir):
    models = {}
    for key in ("svm", "forest"):
        path = os.path.join(models_dir, f"{key}.joblib")
        if os.path.exists(path):
            models[key] = joblib.load(path).predict
    path = os.path.join(models_dir, "mlp.pt")
    if os.path.exists(path):
        state = torch.load(path)
        hidden = [state[k].shape[0] for k in state
                  if k.startswith("net.") and k.endswith(".weight")][:-1]
        d = state["mean"].shape[0]
        mlp = chord_mlp.MLP(d, hidden, len(cd.CLASS_NAMES), 0.0, np.zeros(d), np.ones(d))
        mlp.load_state_dict(state)
        models["mlp"] = lambda X: chord_mlp.predict(mlp, X.astype(np.float32))
    return models


def main():
    _, _, X_iso, y_iso, clips = idb.load_split()
    _, _, X_gs, y_gs = cd.load_split()
    directions = [
        ("GuitarSet -> isolated chords", cd.MODELS_DIR, X_iso, y_iso, clips),
        ("isolated chords -> GuitarSet", idb.MODELS_DIR, X_gs, y_gs, None),
    ]
    out = {}
    for title, models_dir, X, y, test_clips in directions:
        models = load_models(models_dir)
        if not models:
            print(f"{title}: no models in {models_dir}")
            continue
        print(f"\n{title} ({len(y)} test windows)")
        out[title] = {}
        for key, predict in models.items():
            y_pred = predict(X)
            r = {"accuracy": float((y_pred == y).mean())}
            line = f"  {NAMES[key]:<15} window accuracy {r['accuracy'] * 100:6.2f} %"
            if test_clips is not None:
                votes = idb.clip_vote(y_pred, test_clips)
                r["clip_accuracy"] = float(np.mean(
                    [votes[c] == y[test_clips == c][0] for c in votes]))
                line += f" | clip accuracy {r['clip_accuracy'] * 100:6.2f} %"
            print(line)
            out[title][key] = r
    os.makedirs(idb.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(idb.RESULTS_DIR, "cross_dataset.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
