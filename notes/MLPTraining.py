"""Train an MLP (PyTorch) that predicts which of the 47 guitar notes are sounding,
and evaluate it on the test players.

One sigmoid output per note, trained with binary cross-entropy; a note is predicted
when its probability is above --threshold.
"""

import argparse
import os
import time

import numpy as np
import torch
from torch import nn

import notesDatabase as nd


class NoteMLP(nn.Module):
    def __init__(self, n_inputs, hidden, n_outputs, dropout, mean, std):
        super().__init__()
        # Input standardization is part of the model so inference takes raw features.
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        layers, size = [], n_inputs
        for h in hidden:
            layers += [nn.Linear(size, h), nn.ReLU(), nn.Dropout(dropout)]
            size = h
        layers.append(nn.Linear(size, n_outputs))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net((x - self.mean) / self.std)  # logits, one per note


def count_parameters(model, n_inputs):
    """Weights and biases + input mean/std."""
    return sum(p.numel() for p in model.parameters()) + 2 * n_inputs


def ops_per_inference(model, n_inputs):
    """Standardization + 2 ops per multiply-add + bias adds + ReLUs + one threshold
    comparison per note (logit > logit(threshold))."""
    ops = 2 * n_inputs
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    for i, layer in enumerate(linears):
        ops += 2 * layer.in_features * layer.out_features + layer.out_features
        if i < len(linears) - 1:
            ops += layer.out_features  # ReLU
    return float(ops + linears[-1].out_features)


def predict(model, X, threshold=0.5, batch_size=8192):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            probs = torch.sigmoid(model(torch.from_numpy(X[i : i + batch_size])))
            out.append((probs > threshold).numpy().astype(np.uint8))
    return np.concatenate(out)


def main():
    parser = nd.add_split_arguments(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--hidden", type=int, nargs="+", default=[256, 128])
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    X_train, Y_train, X_test, Y_test = nd.load_split_from_args(args)
    X_train, X_test = X_train.astype(np.float32), X_test.astype(np.float32)
    n_inputs, n_outputs = X_train.shape[1], Y_train.shape[1]

    model = NoteMLP(n_inputs, args.hidden, n_outputs, args.dropout,
                    X_train.mean(0), X_train.std(0) + 1e-6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, Yt = torch.from_numpy(X_train), torch.from_numpy(Y_train.astype(np.float32))

    t0 = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(Yt))
        total = 0.0
        for i in range(0, len(order), args.batch_size):
            batch = order[i : i + args.batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(Xt[batch]), Yt[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        scheduler.step()
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1:3d}  loss {total / len(Yt):.4f}", flush=True)
    train_time = time.perf_counter() - t0

    Y_pred = predict(model, X_test, args.threshold)
    torch.set_num_threads(1)  # single-threaded latency, comparable between models
    latency_single, latency_batch = nd.measure_latency(
        lambda X: predict(model, X, args.threshold), X_test)

    extra = {
        "hyperparameters": {"hidden": args.hidden, "dropout": args.dropout,
                            "epochs": args.epochs, "batch_size": args.batch_size,
                            "lr": args.lr, "weight_decay": args.weight_decay,
                            "threshold": args.threshold},
        "n_features": n_inputs,
        "n_parameters": count_parameters(model, n_inputs),
        "ops_per_inference": ops_per_inference(model, n_inputs),
        "latency_single_ms": latency_single,
        "latency_batch_us": latency_batch,
        "train_time_s": train_time,
    }
    nd.report("mlp", Y_test, Y_pred, extra, args)
    os.makedirs(nd.MODELS_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(nd.MODELS_DIR, "mlp.pt"))


if __name__ == "__main__":
    main()
