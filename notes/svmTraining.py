"""Train RBF-kernel SVMs that predict which of the 47 guitar notes are sounding, and
evaluate them on the test players.

An SVM has a single output, so there is one binary SVM per note (one-vs-rest): "is
this note sounding?". Notes that never sound in the training windows get a constant
"no" instead of an SVM. Training uses a random subset of the windows by default,
since each SVM's training time grows with the square of the number of windows.
"""

import argparse
import os
import time

import joblib
import numpy as np
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import notesDatabase as nd


def fitted_svms(ovr):
    return [e for e in ovr.estimators_ if isinstance(e, SVC)]


def count_parameters(ovr, n_inputs):
    """Per SVM: support vectors + dual coefficients + intercept. Plus one shared scaler."""
    total = sum(svm.support_vectors_.size + svm.dual_coef_.size + 1
                for svm in fitted_svms(ovr))
    return total + 2 * n_inputs


def ops_per_inference(ovr, n_inputs):
    """Scaling, then per SVM: one RBF kernel per support vector (diff, square, sum,
    scale, exp), the weighted sum, intercept and sign."""
    ops = 2 * n_inputs
    for svm in fitted_svms(ovr):
        n_sv = svm.support_vectors_.shape[0]
        ops += n_sv * (3 * n_inputs + 2) + 2 * n_sv + 2
    return float(ops + len(ovr.estimators_) - len(fitted_svms(ovr)))


def main():
    parser = nd.add_split_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--C", type=float, default=10.0)
    parser.add_argument("--gamma", default="scale")
    parser.add_argument("--max-train-samples", type=int, default=20000,
                        help="random subset of the training windows (0 = all)")
    args = parser.parse_args()
    gamma = args.gamma if args.gamma in ("scale", "auto") else float(args.gamma)

    X_train, Y_train, X_test, Y_test = nd.load_split_from_args(args)
    if args.max_train_samples and args.max_train_samples < len(Y_train):
        keep = np.random.default_rng(0).choice(len(Y_train), args.max_train_samples,
                                               replace=False)
        X_train, Y_train = X_train[keep], Y_train[keep]

    ovr = OneVsRestClassifier(SVC(C=args.C, gamma=gamma, cache_size=1000), n_jobs=-1)
    model = make_pipeline(StandardScaler(), ovr)
    t0 = time.perf_counter()
    model.fit(X_train, Y_train)
    train_time = time.perf_counter() - t0

    Y_pred = model.predict(X_test).astype("uint8")
    ovr.set_params(n_jobs=1)  # single-threaded latency, comparable between models
    latency_single, latency_batch = nd.measure_latency(model.predict, X_test)

    n_inputs = X_train.shape[1]
    extra = {
        "hyperparameters": {"C": args.C, "gamma": args.gamma,
                            "n_train": int(len(Y_train))},
        "n_features": n_inputs,
        "n_svms": len(fitted_svms(ovr)),
        "n_support_vectors": int(sum(s.support_vectors_.shape[0] for s in fitted_svms(ovr))),
        "n_parameters": count_parameters(ovr, n_inputs),
        "ops_per_inference": ops_per_inference(ovr, n_inputs),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    nd.report("svm", Y_test, Y_pred, extra, args)
    os.makedirs(nd.MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(nd.MODELS_DIR, "svm.joblib"))


if __name__ == "__main__":
    main()
