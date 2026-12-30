"""
Experiment 44: Implement a Bidirectional Recurrent Neural Network (BiRNN) for
sequence modelling and compare its performance with a conventional RNN.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def make_future_context_dataset(n=400, T=12, seed=42):
    """
    Many-to-many sequence labeling task:
    At each timestep t, label y[t] = 1 iff the sum of current token x[t]
    and FUTURE tokens x[t+1] + x[t+2] is positive.
    A causal unidirectional RNN cannot observe future tokens x[t+1], x[t+2],
    whereas a Bidirectional RNN processes both forward and backward passes
    so every step sees full past + future context.
    """
    rng = np.random.RandomState(seed)
    X = rng.normal(0, 1.0, size=(n, T, 1))
    y = np.zeros((n, T, 1))
    for t in range(T):
        fut1 = X[:, t + 1, 0] if t + 1 < T else 0.0
        fut2 = X[:, t + 2, 0] if t + 2 < T else 0.0
        y[:, t, 0] = ((X[:, t, 0] + fut1 + fut2) > 0.0).astype(float)
    return X, y


class UniRNNTagger:
    """Causal unidirectional RNN predicting y[t] from x[0..t]."""

    def __init__(self, H=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = H
        self.Wx = rng.randn(1, H) * 0.3
        self.Wh = rng.randn(H, H) * 0.3
        self.bh = np.zeros(H)
        self.Wy = rng.randn(H, 1) * 0.3
        self.by = np.zeros(1)

    def forward(self, X):
        N, T, _ = X.shape
        hs = np.zeros((N, T + 1, self.H))
        ps = np.zeros((N, T, 1))
        for t in range(T):
            hs[:, t + 1] = np.tanh(X[:, t] @ self.Wx + hs[:, t] @ self.Wh + self.bh)
            ps[:, t] = sigmoid(hs[:, t + 1] @ self.Wy + self.by)
        return ps, hs

    def fit(self, X, y, epochs=120, lr=0.12):
        N, T, _ = X.shape
        losses, accs = [], []
        for _ in range(epochs):
            ps, hs = self.forward(X)
            losses.append(-np.mean(y * np.log(ps + 1e-12) + (1 - y) * np.log(1 - ps + 1e-12)))
            accs.append(np.mean((ps >= 0.5) == y))
            dWy = np.zeros_like(self.Wy); dby = np.zeros_like(self.by)
            dWx = np.zeros_like(self.Wx); dWh = np.zeros_like(self.Wh); dbh = np.zeros_like(self.bh)
            dh_next = np.zeros((N, self.H))
            for t in reversed(range(T)):
                dz = (ps[:, t] - y[:, t]) / (N * T)
                dWy += hs[:, t + 1].T @ dz
                dby += dz.sum(0)
                dh = dz @ self.Wy.T + dh_next
                dt = dh * (1.0 - hs[:, t + 1] ** 2)
                dWx += X[:, t].T @ dt
                dWh += hs[:, t].T @ dt
                dbh += dt.sum(0)
                dh_next = dt @ self.Wh.T
            for g in [dWx, dWh, dbh, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wx -= lr * dWx; self.Wh -= lr * dWh; self.bh -= lr * dbh
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses, accs

    def predict(self, X):
        return (self.forward(X)[0] >= 0.5).astype(int)


class BiRNNTagger:
    """Bidirectional RNN predicting y[t] from concatenated [h_fwd[t], h_bwd[t]]."""

    def __init__(self, H=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = H
        self.Wxf = rng.randn(1, H) * 0.3; self.Whf = rng.randn(H, H) * 0.3; self.bhf = np.zeros(H)
        self.Wxb = rng.randn(1, H) * 0.3; self.Whb = rng.randn(H, H) * 0.3; self.bhb = np.zeros(H)
        self.Wy = rng.randn(2 * H, 1) * 0.3; self.by = np.zeros(1)

    def forward(self, X):
        N, T, _ = X.shape
        hf = np.zeros((N, T + 1, self.H))
        hb = np.zeros((N, T + 1, self.H))
        for t in range(T):
            hf[:, t + 1] = np.tanh(X[:, t] @ self.Wxf + hf[:, t] @ self.Whf + self.bhf)
        for t in reversed(range(T)):
            hb[:, t] = np.tanh(X[:, t] @ self.Wxb + hb[:, t + 1] @ self.Whb + self.bhb)
        cat = np.concatenate([hf[:, 1:, :], hb[:, :T, :]], axis=2)  # (N, T, 2H)
        ps = sigmoid(cat @ self.Wy + self.by)
        return ps, hf, hb, cat

    def fit(self, X, y, epochs=120, lr=0.25):
        N, T, _ = X.shape
        losses, accs = [], []
        for _ in range(epochs):
            ps, hf, hb, cat = self.forward(X)
            losses.append(-np.mean(y * np.log(ps + 1e-12) + (1 - y) * np.log(1 - ps + 1e-12)))
            accs.append(np.mean((ps >= 0.5) == y))
            dz = (ps - y) / (N * T)
            dWy = cat.reshape(-1, 2 * self.H).T @ dz.reshape(-1, 1)
            dby = dz.sum(axis=(0, 1))
            dcat = dz @ self.Wy.T
            dhf_each = dcat[:, :, :self.H]
            dhb_each = dcat[:, :, self.H:]

            dWxf = np.zeros_like(self.Wxf); dWhf = np.zeros_like(self.Whf); dbhf = np.zeros_like(self.bhf)
            dWxb = np.zeros_like(self.Wxb); dWhb = np.zeros_like(self.Whb); dbhb = np.zeros_like(self.bhb)
            dhf_next = np.zeros((N, self.H))
            for t in reversed(range(T)):
                dtf = (dhf_each[:, t] + dhf_next) * (1.0 - hf[:, t + 1] ** 2)
                dWxf += X[:, t].T @ dtf; dWhf += hf[:, t].T @ dtf; dbhf += dtf.sum(0)
                dhf_next = dtf @ self.Whf.T
            dhb_prev = np.zeros((N, self.H))
            for t in range(T):
                dtb = (dhb_each[:, t] + dhb_prev) * (1.0 - hb[:, t] ** 2)
                dWxb += X[:, t].T @ dtb; dWhb += hb[:, t + 1].T @ dtb; dbhb += dtb.sum(0)
                dhb_prev = dtb @ self.Whb.T

            for g in [dWxf, dWhf, dbhf, dWxb, dWhb, dbhb, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wxf -= lr * dWxf; self.Whf -= lr * dWhf; self.bhf -= lr * dbhf
            self.Wxb -= lr * dWxb; self.Whb -= lr * dWhb; self.bhb -= lr * dbhb
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses, accs

    def predict(self, X):
        return (self.forward(X)[0] >= 0.5).astype(int)


def main():
    X, y = make_future_context_dataset(n=450, T=12, seed=42)
    split = 320
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    uni = UniRNNTagger(H=16, seed=42)
    bi = BiRNNTagger(H=16, seed=42)
    ul, ua = uni.fit(X_tr, y_tr, epochs=160, lr=0.45)
    bl, ba = bi.fit(X_tr, y_tr, epochs=160, lr=0.9)

    up = uni.predict(X_te).ravel()
    bp = bi.predict(X_te).ravel()
    yt = y_te.ravel().astype(int)

    print("=== Experiment 44: Bidirectional RNN vs Unidirectional RNN ===")
    print("Task: Sequence labeling y[t] = 1 if (x[t] + x[t+1] + x[t+2]) > 0 (requires future context)\n")
    print(f"{'Model':20s} | {'Final Loss':>10s} | {'Train Acc':>9s} | {'Test Acc':>9s} | {'Test F1':>8s}")
    print("-" * 68)
    print(f"{'Unidirectional RNN':20s} | {ul[-1]:10.4f} | {ua[-1]:9.4f} | {accuracy_score(yt, up):9.4f} | {f1_score(yt, up):8.4f}")
    print(f"{'Bidirectional RNN':20s} | {bl[-1]:10.4f} | {ba[-1]:9.4f} | {accuracy_score(yt, bp):9.4f} | {f1_score(yt, bp):8.4f}")
    print(f"\nBiRNN Accuracy Gain over UniRNN: {(accuracy_score(yt, bp) - accuracy_score(yt, up)):+.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(ul, lw=2, label="Unidirectional RNN")
    axes[0].plot(bl, lw=2, label="Bidirectional RNN")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ua, lw=2, label=f"UniRNN (Test={accuracy_score(yt, up):.3f})")
    axes[1].plot(ba, lw=2, label=f"BiRNN (Test={accuracy_score(yt, bp):.3f})")
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 44: BiRNN vs Conventional RNN (Future Context Task)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
