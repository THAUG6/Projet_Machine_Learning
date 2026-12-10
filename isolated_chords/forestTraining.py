"""Train the random forest of chords/forestTraining.py on the isolated-chords dataset
and evaluate it on the dataset's test split (window and clip accuracy)."""

import argparse
import os
import time

import joblib
from sklearn.ensemble import RandomForestClassifier

import isolatedDatabase as idb

chord_forest = idb.chords_module("forestTraining")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    args = parser.parse_args()

    X_train, y_train, X_test, y_test, clips = idb.load_split()
    forest = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf, n_jobs=-1, random_state=0)
    t0 = time.perf_counter()
    forest.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = forest.predict(X_test)
    forest.set_params(n_jobs=1)  # single-threaded latency, comparable between models
    latency_single, latency_batch = idb.measure_latency(forest.predict, X_test)
    extra = {
        "hyperparameters": {"n_estimators": args.n_estimators, "max_depth": args.max_depth,
                            "min_samples_leaf": args.min_samples_leaf},
        "n_features": X_train.shape[1],
        "n_parameters": chord_forest.count_parameters(forest),
        "ops_per_inference": chord_forest.ops_per_inference(forest, X_test),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    idb.report("forest", y_test, y_pred, clips, extra)
    os.makedirs(idb.MODELS_DIR, exist_ok=True)
    joblib.dump(forest, os.path.join(idb.MODELS_DIR, "forest.joblib"))


if __name__ == "__main__":
    main()
