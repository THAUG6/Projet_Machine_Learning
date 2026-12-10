"""Train the RBF-kernel SVM of chords/svmTraining.py on the isolated-chords dataset
and evaluate it on the dataset's test split (window and clip accuracy)."""

import argparse
import os
import time

import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import isolatedDatabase as idb

chord_svm = idb.chords_module("svmTraining")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--gamma", default="scale")
    args = parser.parse_args()
    gamma = args.gamma if args.gamma in ("scale", "auto") else float(args.gamma)

    X_train, y_train, X_test, y_test, clips = idb.load_split()
    model = make_pipeline(StandardScaler(), SVC(C=args.C, gamma=gamma, cache_size=2000))
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = model.predict(X_test)
    latency_single, latency_batch = idb.measure_latency(model.predict, X_test)
    svm, d = model[-1], X_train.shape[1]
    extra = {
        "hyperparameters": {"C": args.C, "gamma": args.gamma},
        "n_features": d,
        "n_support_vectors": int(svm.support_vectors_.shape[0]),
        "n_parameters": chord_svm.count_parameters(svm, d),
        "ops_per_inference": chord_svm.ops_per_inference(svm, d),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    idb.report("svm", y_test, y_pred, clips, extra)
    os.makedirs(idb.MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(idb.MODELS_DIR, "svm.joblib"))


if __name__ == "__main__":
    main()
