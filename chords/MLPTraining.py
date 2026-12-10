"""Train a multilayer perceptron (PyTorch) on the note-spectrum features and evaluate it
on the test players."""

import argparse
import os
import time

import numpy as np
import torch
from torch import nn

import commonDatabase as cd


class MLP(nn.Module):
    def __init__(self, n_features, hidden, n_classes, dropout, mean, std):
        super().__init__()
        # Input standardization is part of the model so inference takes raw features.
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        layers, size = [], n_features
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(dropout)]
            size = h
        layers.append(nn.Linear(size, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def count_parameters(model, n_features):
    """Weights and biases + input mean/std."""
    return sum(p.numel() for p in model.parameters()) + 2 * n_features


def ops_per_inference(model, n_features):
    """Standardization + 2 ops per multiply-add + bias adds + ReLUs + argmax."""
    ops = 2 * n_features
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    for i, layer in enumerate(linears):
        ops += 2 * layer.in_features * layer.out_features + layer.out_features
        if i < len(linears) - 1:
            ops += layer.out_features  # ReLU
    return float(ops + linears[-1].out_features)


def predict(model, X, batch_size=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(model(torch.from_numpy(X[i : i + batch_size])).argmax(1).numpy())
    return np.concatenate(out)


def train_mlp(X, y, args, verbose=True):
    """Train an MLP on X (float32), y."""
    model = MLP(X.shape[1], args.hidden, len(cd.CLASS_NAMES), args.dropout,
                X.mean(0), X.std(0) + 1e-6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)

    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(yt))
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            batch = order[i : i + args.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(Xt[batch]), yt[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        scheduler.step()
        if verbose and (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1:3d}  loss {total / len(yt):.4f}", flush=True)
    model.eval()
    return model


def add_mlp_arguments(parser):
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def mlp_hyperparameters(args):
    return {"hidden": args.hidden, "dropout": args.dropout, "epochs": args.epochs,
            "batch_size": args.batch_size, "lr": args.lr,
            "weight_decay": args.weight_decay}


def main():
    parser = cd.add_split_arguments(argparse.ArgumentParser(description=__doc__))
    args = add_mlp_arguments(parser).parse_args()

    torch.manual_seed(args.seed)
    X_train, y_train, X_test, y_test = cd.load_split_from_args(args)
    X_train, X_test = X_train.astype(np.float32), X_test.astype(np.float32)
    n_features = X_train.shape[1]

    t0 = time.perf_counter()
    model = train_mlp(X_train, y_train, args)
    train_time = time.perf_counter() - t0

    y_pred = predict(model, X_test)
    torch.set_num_threads(1)  # single-threaded latency, comparable between models
    latency_single, latency_batch = cd.measure_latency(lambda X: predict(model, X), X_test)

    extra = {
        "hyperparameters": mlp_hyperparameters(args),
        "n_features": n_features,
        "n_parameters": count_parameters(model, n_features),
        "ops_per_inference": ops_per_inference(model, n_features),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    cd.report("mlp", y_test, y_pred, extra, args)
    os.makedirs(cd.MODELS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(cd.MODELS_DIR, "mlp.pt"))


if __name__ == "__main__":
    main()
