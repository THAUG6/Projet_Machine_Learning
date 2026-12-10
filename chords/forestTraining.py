"""Train a random forest on the note-spectrum features and evaluate it on the test players."""

import argparse
import os
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

import commonDatabase as cd


def count_parameters(forest):
    """Internal node: feature index + threshold. Leaf: one probability per class."""
    total = 0
    for tree in forest.estimators_:
        t = tree.tree_
        leaves = int((t.children_left == -1).sum())
        total += 2 * (t.node_count - leaves) + leaves * t.n_classes[0]
    return total


def ops_per_inference(forest, X):
    """Comparisons along the decision paths + averaging the leaf probabilities + argmax."""
    n_trees = len(forest.estimators_)
    n_classes = forest.n_classes_
    visited = forest.decision_path(X)[0].nnz / len(X)  # nodes visited, all trees
    comparisons = visited - n_trees  # leaves do not compare
    return float(comparisons + n_trees * n_classes + n_classes)


def main():
    parser = cd.add_split_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=1)
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = cd.load_split_from_args(args)

    forest = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf, n_jobs=-1, random_state=0)
    t0 = time.perf_counter()
    forest.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    y_pred = forest.predict(X_test)
    # Latency is measured single-threaded so it is comparable between models.
    forest.set_params(n_jobs=1)
    latency_single, latency_batch = cd.measure_latency(forest.predict, X_test)

    extra = {
        "hyperparameters": {"n_estimators": args.n_estimators, "max_depth": args.max_depth,
                            "min_samples_leaf": args.min_samples_leaf},
        "n_features": X_train.shape[1],
        "n_parameters": count_parameters(forest),
        "ops_per_inference": ops_per_inference(forest, X_test),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    cd.report("forest", y_test, y_pred, extra, args)
    os.makedirs(cd.MODELS_DIR, exist_ok=True)
    joblib.dump(forest, os.path.join(cd.MODELS_DIR, "forest.joblib"))


if __name__ == "__main__":
    main()
