"""Train the MLP of chords/MLPTraining.py on the isolated-chords dataset and evaluate it
on the dataset's test split (window and clip accuracy)."""

import argparse
import os
import time

import numpy as np
import torch

import isolatedDatabase as idb

chord_mlp = idb.chords_module("MLPTraining")


def main():
    parser = chord_mlp.add_mlp_arguments(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    X_train, y_train, X_test, y_test, clips = idb.load_split()
    X_train, X_test = X_train.astype(np.float32), X_test.astype(np.float32)
    d = X_train.shape[1]

    t0 = time.perf_counter()
    model = chord_mlp.train_mlp(X_train, y_train, args)
    train_time = time.perf_counter() - t0

    y_pred = chord_mlp.predict(model, X_test)
    torch.set_num_threads(1)  # single-threaded latency, comparable between models
    latency_single, latency_batch = idb.measure_latency(
        lambda X: chord_mlp.predict(model, X), X_test)
    extra = {
        "hyperparameters": chord_mlp.mlp_hyperparameters(args),
        "n_features": d,
        "n_parameters": chord_mlp.count_parameters(model, d),
        "ops_per_inference": chord_mlp.ops_per_inference(model, d),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    idb.report("mlp", y_test, y_pred, clips, extra)
    os.makedirs(idb.MODELS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(idb.MODELS_DIR, "mlp.pt"))


if __name__ == "__main__":
    main()
