"""Train a random forest that predicts which of the 47 guitar notes are sounding,
and evaluate it on the test players.

scikit-learn's forest handles the 47 outputs natively: each leaf stores, for every
note, the share of its training windows where that note sounds. A note is predicted
when the trees' average for it is above 0.5.

Each leaf stores 47 x 2 values, so fully grown trees would take several GB:
min_samples_leaf keeps the forest at a few hundred MB.
"""

import argparse
import os
import time

import joblib
from sklearn.ensemble import RandomForestClassifier

import notesDatabase as nd


def count_parameters(forest):
    """Internal node: feature index + threshold. Leaf: one probability per note."""
    total = 0
    for tree in forest.estimators_:
        t = tree.tree_
        leaves = int((t.children_left == -1).sum())
        total += 2 * (t.node_count - leaves) + leaves * forest.n_outputs_
    return total


def ops_per_inference(forest, X):
    """Comparisons along the decision paths + averaging each note's probability over
    the trees + one threshold per note."""
    n_trees = len(forest.estimators_)
    visited = forest.decision_path(X)[0].nnz / len(X)  # nodes visited, all trees
    comparisons = visited - n_trees  # leaves do not compare
    return float(comparisons + n_trees * forest.n_outputs_ + forest.n_outputs_)


def main():
    parser = nd.add_split_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    args = parser.parse_args()

    X_train, Y_train, X_test, Y_test = nd.load_split_from_args(args)

    forest = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf, n_jobs=-1, random_state=0)
    t0 = time.perf_counter()
    forest.fit(X_train, Y_train)
    train_time = time.perf_counter() - t0

    Y_pred = forest.predict(X_test).astype("uint8")
    forest.set_params(n_jobs=1)  # single-threaded latency, comparable between models
    latency_single, latency_batch = nd.measure_latency(forest.predict, X_test)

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
    nd.report("forest", Y_test, Y_pred, extra, args)
    os.makedirs(nd.MODELS_DIR, exist_ok=True)
    joblib.dump(forest, os.path.join(nd.MODELS_DIR, "forest.joblib"))


if __name__ == "__main__":
    main()
