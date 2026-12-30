"""
Experiment 45: Develop an LSTM network for time-series forecasting using
historical data (first-differenced trend+seasonality forecasting in pure NumPy).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class LSTMForecaster:
    """Single-layer LSTM with input, forget, output gates and cell state (full BPTT)."""

    def __init__(self, in_dim=1, hid_dim=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = hid_dim
        self.D = in_dim
        concat = in_dim + hid_dim
        self.W = rng.randn(concat, 4 * hid_dim) * np.sqrt(1.0 / concat)
        self.b = np.zeros(4 * hid_dim)
        self.b[:hid_dim] = 1.0
        self.Wy = rng.randn(hid_dim, 1) * np.sqrt(1.0 / hid_dim)
        self.by = np.zeros(1)

        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
        self.mWy = np.zeros_like(self.Wy); self.vWy = np.zeros_like(self.Wy)
        self.mby = np.zeros_like(self.by); self.vby = np.zeros_like(self.by)
        self.step = 0

    def forward(self, X):
        N, T, _ = X.shape
        H = self.H
        h = np.zeros((N, T + 1, H))
        c = np.zeros((N, T + 1, H))
        cache = []
        for t in range(T):
            z_in = np.concatenate([X[:, t], h[:, t]], axis=1)
            a = z_in @ self.W + self.b
            f = sigmoid(a[:, :H])
            i = sigmoid(a[:, H:2 * H])
            g = np.tanh(a[:, 2 * H:3 * H])
            o = sigmoid(a[:, 3 * H:])
            c[:, t + 1] = f * c[:, t] + i * g
            h[:, t + 1] = o * np.tanh(c[:, t + 1])
            cache.append((z_in, f, i, g, o))
        return h[:, T] @ self.Wy + self.by, h, c, cache

    def _adam(self, param, grad, m, v, lr, b1=0.9, b2=0.999, eps=1e-8):
        m[:] = b1 * m + (1 - b1) * grad
        v[:] = b2 * v + (1 - b2) * (grad ** 2)
        mh = m / (1 - b1 ** self.step)
        vh = v / (1 - b2 ** self.step)
        param -= lr * mh / (np.sqrt(vh) + eps)

    def fit(self, X, y, epochs=180, lr=0.02):
        N, T, _ = X.shape
        H = self.H
        losses = []
        for _ in range(epochs):
            y_pred, h, c, cache = self.forward(X)
            err = y_pred - y
            losses.append(np.mean(err ** 2))
            dy = (2.0 / N) * err
            dWy = h[:, T].T @ dy
            dby = dy.sum(axis=0)
            dh = dy @ self.Wy.T
            dc = np.zeros((N, H))
            dW = np.zeros_like(self.W); db = np.zeros_like(self.b)
            for t in reversed(range(T)):
                z_in, f, i, g, o = cache[t]
                tc = np.tanh(c[:, t + 1])
                do = dh * tc * o * (1 - o)
                dc = dc + dh * o * (1 - tc ** 2)
                df = dc * c[:, t] * f * (1 - f)
                di = dc * g * i * (1 - i)
                dg = dc * i * (1 - g ** 2)
                da = np.concatenate([df, di, dg, do], axis=1)
                dW += z_in.T @ da
                db += da.sum(axis=0)
                dz = da @ self.W.T
                dh = dz[:, self.D:]
                dc = dc * f
            for gr in [dW, db, dWy, dby]:
                np.clip(gr, -2.0, 2.0, out=gr)
            self.step += 1
            self._adam(self.W, dW, self.mW, self.vW, lr)
            self._adam(self.b, db, self.mb, self.vb, lr)
            self._adam(self.Wy, dWy, self.mWy, self.vWy, lr)
            self._adam(self.by, dby, self.mby, self.vby, lr)
        return losses


def main():
    # Historical-style monthly series: trend + annual seasonality + noise (144 months = 12 years)
    rng = np.random.RandomState(42)
    t = np.arange(144)
    raw = 110 + 2.4 * t + 32 * np.sin(2 * np.pi * t / 12.0) + 12 * np.cos(4 * np.pi * t / 12.0) + rng.normal(0, 4.0, 144)

    # First-difference to make the trending series stationary so LSTM generalizes cleanly!
    diff = np.diff(raw)  # length 143
    win = 12
    split_idx = 95  # train on first ~8 years

    mu, std = diff[:split_idx + win].mean(), diff[:split_idx + win].std()
    scaled = (diff - mu) / std

    X, y, base_vals, actual_raw = [], [], [], []
    for idx in range(len(scaled) - win):
        X.append(scaled[idx:idx + win, None])
        y.append([scaled[idx + win]])
        base_vals.append(raw[idx + win])       # raw[t-1]
        actual_raw.append(raw[idx + win + 1])  # raw[t]
    X, y = np.array(X), np.array(y)
    base_vals, actual_raw = np.array(base_vals), np.array(actual_raw)

    X_tr, y_tr = X[:split_idx], y[:split_idx]
    X_te = X[split_idx:]
    base_te, actual_te = base_vals[split_idx:], actual_raw[split_idx:]

    lstm = LSTMForecaster(in_dim=1, hid_dim=16, seed=42)
    losses = lstm.fit(X_tr, y_tr, epochs=180, lr=0.02)

    pred_diff = lstm.forward(X_te)[0].ravel() * std + mu
    pred_te = base_te + pred_diff

    rmse = np.sqrt(mean_squared_error(actual_te, pred_te))
    mae = mean_absolute_error(actual_te, pred_te)
    r2 = r2_score(actual_te, pred_te)

    print("=== Experiment 45: LSTM Time-Series Forecasting (Pure NumPy) ===")
    print(f"Series length: {len(raw)} months | Differencing: d=1 (trend-stationary) | Window: {win}")
    print(f"Train windows: {len(X_tr)} | Test windows: {len(X_te)}")
    print(f"Initial Train MSE (scaled): {losses[0]:.5f} -> Final: {losses[-1]:.5f}")
    print(f"\nTest Forecast Metrics (original scale):")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R^2  : {r2:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    axes[0].plot(losses, lw=2, color="darkorange")
    axes[0].set_title("LSTM Training Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Scaled Differenced MSE")
    axes[0].grid(alpha=0.3)

    months_te = np.arange(len(raw) - len(actual_te), len(raw))
    axes[1].plot(t[:months_te[0]], raw[:months_te[0]], color="gray", alpha=0.7, label="Train History")
    axes[1].plot(months_te, actual_te, "b-", lw=2, label="Actual Test")
    axes[1].plot(months_te, pred_te, "r--", lw=2, label="LSTM Forecast")
    axes[1].set_title(f"Forecast (RMSE={rmse:.2f}, R²={r2:.3f})")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Value")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 45: LSTM Time-Series Forecasting (First-Differenced)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
