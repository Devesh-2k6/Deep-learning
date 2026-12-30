"""
Experiment 34: Implement Stochastic Gradient Descent (SGD) and compare its
performance with Batch Gradient Descent (BGD) and Mini-Batch Gradient Descent (MBGD).
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def bce_loss(X, y, w, b):
    p = np.clip(sigmoid(X @ w + b), 1e-12, 1.0 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_gd(X_tr, y_tr, X_te, y_te, batch_size, lr=0.05, epochs=60, seed=42):
    rng = np.random.RandomState(seed)
    n, d = X_tr.shape
    w = np.zeros(d)
    b = 0.0
    losses = []
    t0 = time.perf_counter()

    for _ in range(epochs):
        idx = rng.permutation(n)
        Xs, ys = X_tr[idx], y_tr[idx]
        for start in range(0, n, batch_size):
            xb = Xs[start:start + batch_size]
            yb = ys[start:start + batch_size]
            err = sigmoid(xb @ w + b) - yb
            dw = (xb.T @ err) / len(xb)
            db = np.mean(err)
            w -= lr * dw
            b -= lr * db
        losses.append(bce_loss(X_tr, y_tr, w, b))

    elapsed = time.perf_counter() - t0
    acc = accuracy_score(y_te, (sigmoid(X_te @ w + b) >= 0.5).astype(int))
    return losses, acc, elapsed


def main():
    bc = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(
        bc.data, bc.target, test_size=0.25, random_state=42, stratify=bc.target
    )
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    configs = [
        ("Batch GD", len(X_tr), 0.1),
        ("Mini-Batch GD (bs=32)", 32, 0.03),
        ("Stochastic GD (bs=1)", 1, 0.005),
    ]

    print("=== Experiment 34: SGD vs Batch GD vs Mini-Batch GD ===")
    print(f"Dataset: Breast Cancer | Train={len(X_tr)}, Test={len(X_te)}, Epochs=60\n")
    print(f"{'Optimizer':24s} | {'LR':>6s} | {'Final Loss':>10s} | {'Test Acc':>9s} | {'Time (ms)':>9s}")
    print("-" * 70)

    results = {}
    for name, bs, lr in configs:
        losses, acc, elapsed = train_gd(X_tr, y_tr, X_te, y_te, batch_size=bs, lr=lr, epochs=60)
        results[name] = (losses, acc, elapsed)
        print(f"{name:24s} | {lr:6.3f} | {losses[-1]:10.4f} | {acc:9.4f} | {elapsed*1000:9.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for name, (losses, acc, _) in results.items():
        axes[0].plot(losses, lw=2, label=f"{name} (acc={acc:.3f})")
    axes[0].set_title("Training Loss vs Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    names = list(results.keys())
    times = [results[n][2] * 1000 for n in names]
    axes[1].bar(names, times, color=["steelblue", "forestgreen", "coral"])
    axes[1].set_title("Runtime Comparison (60 epochs)")
    axes[1].set_ylabel("Time (ms)")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(alpha=0.3, axis="y")

    plt.suptitle("Experiment 34: BGD vs Mini-Batch GD vs SGD", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
