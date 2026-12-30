"""
Experiment 33: Implement the Backpropagation algorithm to train a neural
network and evaluate its classification performance (includes numerical gradient checking).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def tanh(z):
    return np.tanh(z)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class BackpropNet:
    def __init__(self, n_in, n_h1, n_h2, n_out=1, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(n_in, n_h1) * np.sqrt(1.0 / n_in)
        self.b1 = np.zeros((1, n_h1))
        self.W2 = rng.randn(n_h1, n_h2) * np.sqrt(1.0 / n_h1)
        self.b2 = np.zeros((1, n_h2))
        self.W3 = rng.randn(n_h2, n_out) * np.sqrt(1.0 / n_h2)
        self.b3 = np.zeros((1, n_out))

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = tanh(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = tanh(Z2)
        Z3 = A2 @ self.W3 + self.b3
        A3 = sigmoid(Z3)
        return (Z1, A1, Z2, A2, Z3, A3)

    def loss(self, X, y):
        A3 = self.forward(X)[-1]
        eps = 1e-12
        yt = y.reshape(-1, 1)
        return -np.mean(yt * np.log(A3 + eps) + (1 - yt) * np.log(1 - A3 + eps))

    def backward(self, X, y, cache):
        Z1, A1, Z2, A2, Z3, A3 = cache
        m = len(X)
        yt = y.reshape(-1, 1)

        dZ3 = (A3 - yt) / m
        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (1.0 - A2 ** 2)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (1.0 - A1 ** 2)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return dict(dW1=dW1, db1=db1, dW2=dW2, db2=db2, dW3=dW3, db3=db3)

    def gradient_check(self, X, y, eps=1e-5):
        cache = self.forward(X)
        grads = self.backward(X, y, cache)
        max_rel = 0.0
        for name in ["W1", "W2", "W3"]:
            param = getattr(self, name)
            grad_a = grads["d" + name]
            grad_n = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                old = param[idx]
                param[idx] = old + eps
                lp = self.loss(X, y)
                param[idx] = old - eps
                lm = self.loss(X, y)
                param[idx] = old
                grad_n[idx] = (lp - lm) / (2 * eps)
                it.iternext()
            rel = np.linalg.norm(grad_a - grad_n) / (np.linalg.norm(grad_a) + np.linalg.norm(grad_n) + 1e-12)
            max_rel = max(max_rel, rel)
        return max_rel


def main():
    X, y = make_moons(n_samples=400, noise=0.18, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    net = BackpropNet(2, 8, 6, 1, seed=42)
    rel_err = net.gradient_check(X_tr_s[:20], y_tr[:20])

    lr = 0.15
    epochs = 1500
    losses, tr_accs, te_accs = [], [], []
    for _ in range(epochs):
        cache = net.forward(X_tr_s)
        losses.append(net.loss(X_tr_s, y_tr))
        grads = net.backward(X_tr_s, y_tr, cache)
        net.W1 -= lr * grads["dW1"]
        net.b1 -= lr * grads["db1"]
        net.W2 -= lr * grads["dW2"]
        net.b2 -= lr * grads["db2"]
        net.W3 -= lr * grads["dW3"]
        net.b3 -= lr * grads["db3"]
        tr_accs.append(accuracy_score(y_tr, (cache[-1].ravel() >= 0.5).astype(int)))
        te_accs.append(accuracy_score(y_te, (net.forward(X_te_s)[-1].ravel() >= 0.5).astype(int)))

    y_pred = (net.forward(X_te_s)[-1].ravel() >= 0.5).astype(int)
    print("=== Experiment 33: Backpropagation from Scratch ===")
    print("Architecture: [2, 8 (tanh), 6 (tanh), 1 (sigmoid)]")
    print(f"Gradient Check Max Relative Error: {rel_err:.2e} ({'PASS' if rel_err < 1e-6 else 'CHECK'})")
    print(f"Initial Loss : {losses[0]:.4f} -> Final Loss: {losses[-1]:.4f}")
    print(f"Train Acc    : {tr_accs[-1]:.4f} | Test Acc: {te_accs[-1]:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_te, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_te, y_pred))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    xx, yy = np.meshgrid(
        np.linspace(X_tr_s[:, 0].min() - 0.6, X_tr_s[:, 0].max() + 0.6, 200),
        np.linspace(X_tr_s[:, 1].min() - 0.6, X_tr_s[:, 1].max() + 0.6, 200),
    )
    Z = (net.forward(np.c_[xx.ravel(), yy.ravel()])[-1].ravel() >= 0.5).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdBu")
    axes[0].scatter(X_te_s[:, 0], X_te_s[:, 1], c=y_te, cmap="RdBu", edgecolor="k", s=28)
    axes[0].set_title(f"Decision Boundary (Test Acc={te_accs[-1]:.3f})")

    axes[1].plot(losses, color="crimson", lw=2)
    axes[1].set_title("BCE Loss vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)

    axes[2].plot(tr_accs, label="Train")
    axes[2].plot(te_accs, label="Test")
    axes[2].set_title("Accuracy vs Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 33: Backpropagation with Gradient Checking", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
