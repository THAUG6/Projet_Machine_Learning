"""Train an RBF-kernel SVM on the note-spectrum features and evaluate it on the test players."""

import argparse
import os
import time

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import commonDatabase as cd


def count_parameters(svm, n_features):
    """Support vectors + dual coefficients + one-vs-one intercepts + scaler mean/std."""
    n_sv = svm.support_vectors_.shape[0]
    n_classes = len(svm.classes_)
    return (n_sv * n_features + svm.dual_coef_.size
            + n_classes * (n_classes - 1) // 2 + 2 * n_features)


def ops_per_inference(svm, n_features):
    """Scaling, one RBF kernel per support vector (diff, square, sum, scale, exp),
    then for each one-vs-one pair a weighted sum over the support vectors of its two
    classes, which totals (n_classes - 1) multiply-adds per support vector."""
    n_sv = svm.support_vectors_.shape[0]
    n_classes = len(svm.classes_)
    scaling = 2 * n_features
    kernels = n_sv * (3 * n_features + 2)
    decisions = 2 * (n_classes - 1) * n_sv + n_classes * (n_classes - 1) // 2
    votes = n_classes * (n_classes - 1) // 2
    return float(scaling + kernels + decisions + votes)


def main():
    parser = cd.add_split_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--max-train-samples", type=int, default=None,
                        help="random subset of the training windows (SVM training is O(n^2))")
    args = parser.parse_args()
    gamma = args.gamma if args.gamma in ("scale", "auto") else float(args.gamma)

    X_train, y_train, X_test, y_test = cd.load_split_from_args(args)
    if args.max_train_samples and args.max_train_samples < len(y_train):
        keep = np.random.default_rng(0).choice(len(y_train), args.max_train_samples,
                                               replace=False)
        X_train, y_train = X_train[keep], y_train[keep]

    model = make_pipeline(StandardScaler(), SVC(C=args.C, gamma=gamma, cache_size=2000))
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = model.predict(X_test)
    latency_single, latency_batch = cd.measure_latency(model.predict, X_test)

    svm = model[-1]
    n_features = X_train.shape[1]
    extra = {
        "hyperparameters": {"C": args.C, "gamma": args.gamma,
                            "n_train": int(len(y_train))},
        "n_features": n_features,
        "n_support_vectors": int(svm.support_vectors_.shape[0]),
        "n_parameters": count_parameters(svm, n_features),
        "ops_per_inference": ops_per_inference(svm, n_features),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    cd.report("svm", y_test, y_pred, extra, args)
    os.makedirs(cd.MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(cd.MODELS_DIR, "svm.joblib"))


if __name__ == "__main__":
    main()
