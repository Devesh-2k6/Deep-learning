"""
Experiment 43: Develop a Recurrent Neural Network (RNN) for sequential data
classification and prediction (pure NumPy with full BPTT).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class VanillaRNNClassifier:
    """Many-to-one RNN: classifies sequences of shape (N, T, D) into C classes."""

    def __init__(self, in_dim, hid_dim, n_classes, seed=42):
        rng = np.random.RandomState(seed)
        self.H = hid_dim
        self.Wx = rng.randn(in_dim, hid_dim) * 0.2
        self.Wh = rng.randn(hid_dim, hid_dim) * 0.2
        self.bh = np.zeros(hid_dim)
        self.Wy = rng.randn(hid_dim, n_classes) * 0.2
        self.by = np.zeros(n_classes)

    def forward(self, X):
        N, T, _ = X.shape
        hs = np.zeros((N, T + 1, self.H))
        for t in range(T):
            hs[:, t + 1, :] = np.tanh(X[:, t, :] @ self.Wx + hs[:, t, :] @ self.Wh + self.bh)
        logits = hs[:, -1, :] @ self.Wy + self.by
        return softmax(logits), hs

    def fit(self, X, y, epochs=80, lr=0.1):
        N, T, _ = X.shape
        oh = np.eye(self.Wy.shape[1])[y]
        losses, accs = [], []
        for _ in range(epochs):
            probs, hs = self.forward(X)
            loss = -np.mean(np.sum(oh * np.log(probs + 1e-12), axis=1))
            losses.append(loss)
            accs.append(np.mean(np.argmax(probs, axis=1) == y))

            dlogits = (probs - oh) / N
            dWy = hs[:, -1, :].T @ dlogits
            dby = dlogits.sum(axis=0)
            dh_next = dlogits @ self.Wy.T

            dWx = np.zeros_like(self.Wx)
            dWh = np.zeros_like(self.Wh)
            dbh = np.zeros_like(self.bh)
            for t in reversed(range(T)):
                dt = dh_next * (1.0 - hs[:, t + 1, :] ** 2)
                dWx += X[:, t, :].T @ dt
                dWh += hs[:, t, :].T @ dt
                dbh += dt.sum(axis=0)
                dh_next = dt @ self.Wh.T

            for g in [dWx, dWh, dbh, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wx -= lr * dWx; self.Wh -= lr * dWh; self.bh -= lr * dbh
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


class VanillaRNNRegressor:
    """Next-step sine-wave predictor."""

    def __init__(self, hid_dim=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = hid_dim
        self.Wx = rng.randn(1, hid_dim) * 0.25
        self.Wh = rng.randn(hid_dim, hid_dim) * 0.25
        self.bh = np.zeros(hid_dim)
        self.Wy = rng.randn(hid_dim, 1) * 0.25
        self.by = np.zeros(1)

    def forward(self, X):
        N, T, _ = X.shape
        hs = np.zeros((N, T + 1, self.H))
        for t in range(T):
            hs[:, t + 1, :] = np.tanh(X[:, t, :] @ self.Wx + hs[:, t, :] @ self.Wh + self.bh)
        return hs[:, -1, :] @ self.Wy + self.by, hs

    def fit(self, X, y, epochs=200, lr=0.04):
        N, T, _ = X.shape
        losses = []
        for _ in range(epochs):
            pred, hs = self.forward(X)
            err = (pred - y) / N
            losses.append(np.mean((pred - y) ** 2))
            dWy = hs[:, -1, :].T @ err
            dby = err.sum(axis=0)
            dh = err @ self.Wy.T
            dWx, dWh, dbh = np.zeros_like(self.Wx), np.zeros_like(self.Wh), np.zeros_like(self.bh)
            for t in reversed(range(T)):
                dt = dh * (1.0 - hs[:, t + 1, :] ** 2)
                dWx += X[:, t, :].T @ dt
                dWh += hs[:, t, :].T @ dt
                dbh += dt.sum(axis=0)
                dh = dt @ self.Wh.T
            for g in [dWx, dWh, dbh, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wx -= lr * dWx; self.Wh -= lr * dWh; self.bh -= lr * dbh
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses


def main():
    rng = np.random.RandomState(42)

    # Part A: Sequential waveform classification (increasing vs decreasing vs periodic)
    N, T = 450, 12
    X_cls, y_cls = [], []
    t = np.linspace(0, 1, T)
    for i in range(N):
        cls = i % 3
        if cls == 0:
            seq = 1.5 * t - 0.5 + rng.normal(0, 0.2, T)
        elif cls == 1:
            seq = -1.5 * t + 0.5 + rng.normal(0, 0.2, T)
        else:
            seq = np.sin(2 * np.pi * t * rng.uniform(1.2, 2.0)) + rng.normal(0, 0.15, T)
        X_cls.append(seq[:, None])
        y_cls.append(cls)
    X_cls, y_cls = np.array(X_cls), np.array(y_cls)
    Xtr, Xte, ytr, yte = train_test_split(X_cls, y_cls, test_size=0.25, random_state=42, stratify=y_cls)

    clf = VanillaRNNClassifier(in_dim=1, hid_dim=16, n_classes=3, seed=42)
    c_losses, c_accs = clf.fit(Xtr, ytr, epochs=120, lr=0.12)
    preds = clf.predict(Xte)
    acc = accuracy_score(yte, preds)

    # Part B: Next-step sine wave prediction
    s_t = np.linspace(0, 24 * np.pi, 320)
    wave = np.sin(s_t) + 0.3 * np.sin(2 * s_t)
    win = 10
    Xs = np.array([wave[i:i + win] for i in range(len(wave) - win)])[:, :, None]
    ys = np.array([wave[i + win] for i in range(len(wave) - win)])[:, None]
    split = int(0.75 * len(Xs))
    reg = VanillaRNNRegressor(hid_dim=16, seed=42)
    r_losses = reg.fit(Xs[:split], ys[:split], epochs=220, lr=0.05)
    y_hat, _ = reg.forward(Xs[split:])
    rmse = np.sqrt(mean_squared_error(ys[split:], y_hat))

    print("=== Experiment 43: Vanilla RNN (Classification & Prediction) ===")
    print("\nPart A — Sequence Classification (Increasing / Decreasing / Periodic):")
    print(f"  Final Train Loss : {c_losses[-1]:.4f} | Test Accuracy: {acc:.4f}")
    print("  Confusion Matrix:")
    print(confusion_matrix(yte, preds))

    print("\nPart B — Next-Step Sequence Prediction (Composite Sine Wave):")
    print(f"  Initial MSE : {r_losses[0]:.4f} -> Final Train MSE: {r_losses[-1]:.4f}")
    print(f"  Test RMSE   : {rmse:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(c_losses, lw=2, color="crimson", label="Loss")
    axes[0].plot(c_accs, lw=2, color="navy", label="Train Acc")
    axes[0].set_title(f"Seq Classification (Test={acc:.3f})")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(r_losses, lw=2, color="teal")
    axes[1].set_title("Prediction MSE Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].grid(alpha=0.3)

    axes[2].plot(ys[split:].ravel(), lw=2, label="Actual")
    axes[2].plot(y_hat.ravel(), "--", lw=2, label="RNN Predicted")
    axes[2].set_title(f"Test Forecast (RMSE={rmse:.3f})")
    axes[2].set_xlabel("Time Step")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 43: Vanilla RNN Classification & Prediction", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
