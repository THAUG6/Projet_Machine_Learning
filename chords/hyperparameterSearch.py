"""Hyperparameter search for the three chord models, without touching the test player.

1. Screening: every configuration is trained on players 00-03 and scored on player 04.
2. Cross-validation: the --top best configurations of each model are re-scored with
   5-fold leave-one-player-out cross-validation over players 00-04 (one player
   held out per fold), because a single validation player is noisy.
3. Final: the configuration with the best mean CV accuracy is trained on players 00-04
   and scored once on the test player 05, next to the current defaults.

Every score is stored in results/hyperparameter_search.json as soon as it is computed,
so an interrupted run resumes where it stopped. Figure: results/hyperparameter_search.png.
"""

import argparse
import itertools
import json
import os
import time
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import commonDatabase as cd
import MLPTraining

TRAIN = ["00", "01", "02", "03", "04"]
TEST = ["05"]
STATE_PATH = os.path.join(cd.RESULTS_DIR, "hyperparameter_search.json")

DEFAULTS = {
    "svm": {"C": 10.0, "gamma": "scale"},
    "forest": {"n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 1,
               "max_depth": None},
    "mlp": {"hidden": [256, 128], "dropout": 0.3, "epochs": 40, "batch_size": 256,
            "lr": 1e-3, "weight_decay": 1e-4},
}


# RBF kernel exp(-||x - x'||^2 / (2 sigma^2)), i.e. gamma = 1 / (2 sigma^2), on the
# standardised features. SIGMA_MIN is the 1st percentile of the distances between
# training windows (players 00-04, 5000 random windows): only 1 % of pairs are closer.
SIGMA_MIN = 4.0
SVM_CS = [10.0 ** k for k in range(-5, 6)]
SVM_SIGMAS = [SIGMA_MIN * 2 ** k for k in range(7)]  # sigma_min ... 64 sigma_min
SVM_MAX_ITER = 10_000_000  # so that a huge C cannot block the search for hours


def svm_grid():
    return [{"C": C, "sigma": s} for C, s in itertools.product(SVM_CS, SVM_SIGMAS)]


def svm_gamma(config):
    if "sigma" in config:
        return 1 / (2 * config["sigma"] ** 2)
    return config["gamma"]


# Only max_features and n_estimators vary; leaves of 1 window and no depth limit (the
# best in the earlier searches). max_features 6 is what "sqrt" gives (int(sqrt(47))).
FOREST_FEATURES = [1, 2, 4, 6, 8, 10, 12]
FOREST_TREES = [100, 200, 300, 400, 500]


def forest_grid():
    return [{"n_estimators": n, "max_features": f, "min_samples_leaf": 1, "max_depth": None}
            for f, n in itertools.product(FOREST_FEATURES, FOREST_TREES)]


def mlp_grid(n, seed=0):
    rng = np.random.default_rng(seed)
    hidden = [[128], [256], [512], [256, 128], [512, 256], [1024, 512],
              [512, 256, 128], [1024, 512, 256]]
    configs = [DEFAULTS["mlp"]]
    while len(configs) < n:
        c = {"hidden": hidden[rng.integers(len(hidden))],
             "dropout": float(rng.choice([0.0, 0.1, 0.2, 0.3, 0.5])),
             "epochs": int(rng.choice([20, 40, 80])),
             "batch_size": int(rng.choice([128, 256, 512])),
             "lr": float(rng.choice([3e-4, 1e-3, 3e-3])),
             "weight_decay": float(rng.choice([0.0, 1e-4, 1e-3, 1e-2]))}
        if c not in configs:
            configs.append(c)
    return configs


def key(config):
    return json.dumps(config, sort_keys=True)


def fit_predict(model, config, X_train, y_train, X_eval):
    if model == "svm":
        m = make_pipeline(StandardScaler(),
                          SVC(C=config["C"], gamma=svm_gamma(config), cache_size=200,
                              max_iter=SVM_MAX_ITER))
        return m.fit(X_train, y_train).predict(X_eval)
    if model == "forest":
        m = RandomForestClassifier(n_jobs=-1, random_state=0, **config)
        return m.fit(X_train, y_train).predict(X_eval)
    torch.manual_seed(0)
    net = MLPTraining.train_mlp(X_train.astype(np.float32), y_train,
                                SimpleNamespace(**config), verbose=False)
    return MLPTraining.predict(net, X_eval.astype(np.float32))


def score(model, config, data, train_players, eval_players):
    X, y, player = data
    tr, ev = np.isin(player, train_players), np.isin(player, eval_players)
    y_pred = fit_predict(model, config, X[tr], y[tr], X[ev])
    return float((y_pred == y[ev]).mean())


class State:
    """Scores computed so far, saved after every new one."""

    def __init__(self):
        self.data = {"screen": {}, "cv": {}, "final": {}}
        if os.path.exists(STATE_PATH):
            with open(STATE_PATH) as f:
                self.data.update(json.load(f))

    def save(self):
        os.makedirs(cd.RESULTS_DIR, exist_ok=True)
        with open(STATE_PATH, "w") as f:
            json.dump(self.data, f, indent=1)

    def get(self, stage, model, config, extra=""):
        return self.data[stage].get(model, {}).get(key(config) + extra)

    def put(self, stage, model, config, value, extra=""):
        self.data[stage].setdefault(model, {})[key(config) + extra] = value
        self.save()


def run_parallel(model, jobs, state, stage, data, n_jobs):
    """jobs: list of (config, train_players, eval_players, extra). Skips done ones."""
    todo = [j for j in jobs if state.get(stage, model, j[0], j[3]) is None]
    if not todo:
        return
    t0 = time.perf_counter()
    if model == "svm":  # one core per SVM: run many configurations at once
        for start in range(0, len(todo), n_jobs):
            chunk = todo[start : start + n_jobs]
            scores = Parallel(n_jobs=len(chunk))(
                delayed(score)(model, c, data, tr, ev) for c, tr, ev, _ in chunk)
            for (c, _, _, extra), s in zip(chunk, scores):
                state.put(stage, model, c, s, extra)
            print(f"  {model} {stage}: {start + len(chunk)}/{len(todo)} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    else:  # forest and MLP already use every core
        for i, (c, tr, ev, extra) in enumerate(todo):
            state.put(stage, model, c, score(model, c, data, tr, ev), extra)
            print(f"  {model} {stage}: {i + 1}/{len(todo)} ({time.perf_counter() - t0:.0f} s)",
                  flush=True)


def search(model, configs, state, data, top, n_jobs):
    if DEFAULTS[model] not in configs:  # the defaults need a screening score too
        configs = configs + [DEFAULTS[model]]
    print(f"\n=== {model}: {len(configs)} configurations ===", flush=True)
    run_parallel(model, [(c, TRAIN[:4], TRAIN[4:], "") for c in configs],
                 state, "screen", data, n_jobs)
    ranked = sorted(configs, key=lambda c: -state.get("screen", model, c))
    finalists = ranked[:top]
    if DEFAULTS[model] not in finalists:
        finalists.append(DEFAULTS[model])  # always compare with the current defaults
    jobs = [(c, [p for p in TRAIN if p != held], [held], f"|{held}")
            for c in finalists for held in TRAIN]
    run_parallel(model, jobs, state, "cv", data, n_jobs)
    cv = {key(c): [state.get("cv", model, c, f"|{p}") for p in TRAIN] for c in finalists}
    best = max(finalists, key=lambda c: np.mean(cv[key(c)]))
    return ranked, finalists, cv, best


def final(model, best, state, data):
    for name, config in (("default", DEFAULTS[model]), ("best", best)):
        if state.get("final", model, config) is None:
            state.put("final", model, config, score(model, config, data, TRAIN, TEST))
    return state.get("final", model, DEFAULTS[model]), state.get("final", model, best)


def fmt(config):
    return ", ".join(f"{k}={v}" for k, v in config.items())


def plot(results, state):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    labels = {"svm": "SVM", "forest": "Random forest", "mlp": "MLP"}
    for ax, model in zip(axes, ("svm", "forest", "mlp")):
        if model not in results:
            ax.axis("off")
            continue
        r = results[model]
        if model == "svm":  # C x sigma heat map of validation accuracy
            grid = np.array([[state.get("screen", "svm", {"C": C, "sigma": s}) * 100
                              for s in SVM_SIGMAS] for C in SVM_CS])
            im = ax.imshow(grid, cmap="viridis", aspect="auto")
            for i, j in np.ndindex(grid.shape):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if grid[i, j] < grid.max() - 10 else "black")
            ax.set_xticks(range(len(SVM_SIGMAS)),
                          [f"{2 ** k}σmin\n{s:g}" for k, s in enumerate(SVM_SIGMAS)])
            ax.set_yticks(range(len(SVM_CS)), [f"1e{k}" for k in range(-5, 6)])
            ax.set_xlabel(f"sigma (gamma = 1 / (2 sigma^2), sigma_min = {SIGMA_MIN:g})")
            ax.set_ylabel("C")
            fig.colorbar(im, ax=ax, label="validation accuracy, player 04 (%)")
        elif model == "forest":  # n_estimators x max_features heat map
            grid = np.array([[state.get("screen", "forest", {
                "n_estimators": n, "max_features": f, "min_samples_leaf": 1,
                "max_depth": None}) * 100 for f in FOREST_FEATURES] for n in FOREST_TREES])
            im = ax.imshow(grid, cmap="viridis", aspect="auto")
            for i, j in np.ndindex(grid.shape):
                ax.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if grid[i, j] < grid.max() - 2 else "black")
            ax.set_xticks(range(len(FOREST_FEATURES)), [str(f) for f in FOREST_FEATURES])
            ax.set_yticks(range(len(FOREST_TREES)), [str(n) for n in FOREST_TREES])
            ax.set_xlabel("max_features (6 = sqrt), min_samples_leaf 1, no depth limit")
            ax.set_ylabel("n_estimators (trees)")
            fig.colorbar(im, ax=ax, label="validation accuracy, player 04 (%)")
        else:  # validation accuracy of every configuration, sorted
            vals = sorted((state.get("screen", model, c) * 100 for c in r["ranked"]),
                          reverse=True)
            ax.bar(range(len(vals)), vals, color="#55A868" if model == "forest" else "#C44E52")
            default = state.get("screen", model, DEFAULTS[model]) * 100
            ax.axhline(default, color="black", ls="--", lw=1, label=f"default {default:.1f}%")
            ax.set_ylim(min(vals) - 2, max(vals) + 2)
            ax.set_xlabel("configurations, best to worst")
            ax.set_ylabel("validation accuracy, player 04 (%)")
            ax.legend(fontsize=8)
        ax.set_title(f"{labels[model]}: test {r['test_default'] * 100:.2f}% -> "
                     f"{r['test_best'] * 100:.2f}% (CV {r['cv_default'] * 100:.1f}% -> "
                     f"{r['cv_best'] * 100:.1f}%)", fontsize=10)
    fig.tight_layout()
    path = os.path.join(cd.RESULTS_DIR, "hyperparameter_search.png")
    fig.savefig(path, dpi=150)
    print(f"\nSaved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["svm", "forest", "mlp"])
    parser.add_argument("--top", type=int, default=3, help="finalists per model for the CV")
    parser.add_argument("--mlp-configs", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=10, help="SVMs trained in parallel")
    args = parser.parse_args()

    db = cd.build_database(verbose=False)
    keep = (db["y"] >= 0) & ~db["solo"]
    data = (db["X"][keep], db["y"][keep], db["player"][keep])
    state = State()
    grids = {"svm": svm_grid(), "forest": forest_grid(), "mlp": mlp_grid(args.mlp_configs)}

    results = {}
    for model in args.models:
        ranked, finalists, cv, best = search(model, grids[model], state, data,
                                             args.top, args.jobs)
        test_default, test_best = final(model, best, state, data)
        results[model] = {
            "ranked": ranked, "best": best,
            "cv_default": float(np.mean(cv[key(DEFAULTS[model])])),
            "cv_best": float(np.mean(cv[key(best)])),
            "test_default": test_default, "test_best": test_best,
        }
        print(f"\n{model} finalists (validation 04 | CV mean over players 00-04 | CV per player):")
        for c in finalists:
            tag = " <- default" if c == DEFAULTS[model] else ""
            tag += " <- best" if c == best else ""
            scores = cv[key(c)]
            print(f"  {state.get('screen', model, c) * 100:5.1f} | {np.mean(scores) * 100:5.1f} | "
                  + " ".join(f"{s * 100:4.1f}" for s in scores) + f" | {fmt(c)}{tag}")
        print(f"{model} test (player 05): default {test_default * 100:.2f}% -> "
              f"best {test_best * 100:.2f}%", flush=True)

    state.data["summary"] = {m: {k: v for k, v in r.items() if k != "ranked"}
                             for m, r in results.items()}
    state.save()
    plot(results, state)
    plt.show()


if __name__ == "__main__":
    main()
