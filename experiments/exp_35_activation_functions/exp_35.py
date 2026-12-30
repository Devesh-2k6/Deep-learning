"""
Experiment 35: Develop a neural network model using different activation
functions such as ReLU, Leaky ReLU and ELU and compare their performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def act(z, name, alpha=0.1):
    if name == "ReLU":
        return np.maximum(0.0, z)
    if name == "Leaky ReLU":
        return np.where(z > 0.0, z, alpha * z)
    if name == "ELU":
        return np.where(z > 0.0, z, alpha * (np.exp(np.clip(z, -20, 0)) - 1.0))
    raise ValueError(name)


def act_d(z, name, alpha=0.1):
    if name == "ReLU":
        return (z > 0.0).astype(float)
    if name == "Leaky ReLU":
        return np.where(z > 0.0, 1.0, alpha)
    if name == "ELU":
        return np.where(z > 0.0, 1.0, alpha * np.exp(np.clip(z, -20, 0)))
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def train_network(X_tr, y_tr, X_te, y_te, activation, epochs=60, lr=0.05, bs=64, seed=42):
    rng = np.random.RandomState(seed)
    n_in, n_h, n_out = X_tr.shape[1], 64, 10
    W1 = rng.randn(n_in, n_h) * np.sqrt(2.0 / n_in)
    b1 = np.zeros((1, n_h))
    W2 = rng.randn(n_h, n_h // 2) * np.sqrt(2.0 / n_h)
    b2 = np.zeros((1, n_h // 2))
    W3 = rng.randn(n_h // 2, n_out) * np.sqrt(2.0 / (n_h // 2))
    b3 = np.zeros((1, n_out))

    oh_tr = np.eye(n_out)[y_tr]
    losses, te_accs = [], []
    for _ in range(epochs):
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), bs):
            idx = perm[i:i + bs]
            xb, yb = X_tr[idx], oh_tr[idx]
            z1 = xb @ W1 + b1; a1 = act(z1, activation)
            z2 = a1 @ W2 + b2; a2 = act(z2, activation)
            z3 = a2 @ W3 + b3; p = softmax(z3)

            m = len(xb)
            dz3 = (p - yb) / m
            dW3, db3 = a2.T @ dz3, dz3.sum(0, keepdims=True)
            dz2 = (dz3 @ W3.T) * act_d(z2, activation)
            dW2, db2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
            dz1 = (dz2 @ W2.T) * act_d(z1, activation)
            dW1, db1 = xb.T @ dz1, dz1.sum(0, keepdims=True)

            W3 -= lr * dW3; b3 -= lr * db3
            W2 -= lr * dW2; b2 -= lr * db2
            W1 -= lr * dW1; b1 -= lr * db1

        # epoch metrics
        a1 = act(X_tr @ W1 + b1, activation)
        a2 = act(a1 @ W2 + b2, activation)
        p_tr = softmax(a2 @ W3 + b3)
        losses.append(-np.mean(np.sum(oh_tr * np.log(p_tr + 1e-12), axis=1)))

        a1t = act(X_te @ W1 + b1, activation)
        a2t = act(a1t @ W2 + b2, activation)
        pred_te = np.argmax(softmax(a2t @ W3 + b3), axis=1)
        te_accs.append(accuracy_score(y_te, pred_te))

    dead_ratio = np.mean(a1 == 0.0) * 100.0
    return losses, te_accs, dead_ratio


def main():
    digits = load_digits()
    X_tr, X_te, y_tr, y_te = train_test_split(
        digits.data, digits.target, test_size=0.25, random_state=42, stratify=digits.target
    )
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    names = ["ReLU", "Leaky ReLU", "ELU"]
    results = {}
    print("=== Experiment 35: Activation Function Comparison (Digits) ===")
    print("Architecture: [64, 64, 32, 10] | lr=0.05 | batch_size=64 | epochs=60\n")
    print(f"{'Activation':12s} | {'Final Loss':>10s} | {'Test Acc':>9s} | {'Zero-Act %':>10s}")
    print("-" * 52)
    for name in names:
        losses, accs, dead = train_network(X_tr, y_tr, X_te, y_te, name)
        results[name] = (losses, accs, dead)
        print(f"{name:12s} | {losses[-1]:10.4f} | {accs[-1]:9.4f} | {dead:9.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    z = np.linspace(-4, 4, 200)
    for name in names:
        axes[0].plot(z, act(z, name), lw=2, label=name)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].axvline(0, color="k", lw=0.6)
    axes[0].set_title("Activation Functions")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for name in names:
        axes[1].plot(results[name][0], lw=2, label=name)
    axes[1].set_title("Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    for name in names:
        axes[2].plot(results[name][1], lw=2, label=f"{name} ({results[name][1][-1]:.3f})")
    axes[2].set_title("Test Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 35: ReLU vs Leaky ReLU vs ELU", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
