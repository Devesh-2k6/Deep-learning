"""
Experiment 40: Implement image classification using popular CNN architectures
such as AlexNet-style and ResNet-style networks (pure NumPy on Digits).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def conv_same(x, W, b):
    """Valid conv with 1-pixel zero pad for 3x3 kernels (stride 1)."""
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    pad = kh // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    strided = np.lib.stride_tricks.as_strided(
        xp, shape=(N, H, W_in, C, kh, kw),
        strides=(xp.strides[0], xp.strides[2], xp.strides[3], xp.strides[1], xp.strides[2], xp.strides[3]),
    )
    cols = strided.reshape(N, H, W_in, -1)
    out = np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b
    return out.transpose(0, 3, 1, 2), cols, xp.shape


def conv_same_bwd(dout, cols, W, xp_shape, pad=1):
    N, F, H, W_in = dout.shape
    _, C, kh, kw = W.shape
    dr = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    cr = cols.reshape(-1, C * kh * kw)
    dW = (dr.T @ cr).reshape(W.shape)
    db = dr.sum(axis=0)
    dcols = (dr @ W.reshape(F, -1)).reshape(N, H, W_in, C, kh, kw)
    dxp = np.zeros(xp_shape)
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + H, j:j + W_in] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:-pad, pad:-pad], dW, db


def pool2(x):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    out = xr.max(axis=(3, 5))
    return out, xr


def pool2_bwd(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    return (mask * (dout[:, :, :, None, :, None] / denom)).reshape(
        xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2
    )


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class AlexNetLite:
    """AlexNet-style: Conv1(1->8)+ReLU+Pool -> Conv2(8->12)+ReLU+Pool -> FC(48->32)+ReLU -> FC(32->10)."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.b1 = np.zeros(8)
        self.W2 = rng.randn(12, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.b2 = np.zeros(12)
        self.Wf1 = rng.randn(12 * 2 * 2, 32) * np.sqrt(2.0 / 48.0); self.bf1 = np.zeros((1, 32))
        self.Wf2 = rng.randn(32, 10) * np.sqrt(2.0 / 32.0); self.bf2 = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.W1, self.b1, self.W2, self.b2, self.Wf1, self.bf1, self.Wf2, self.bf2])

    def forward(self, x):
        c1, col1, xs1 = conv_same(x, self.W1, self.b1); r1 = np.maximum(0, c1)
        p1, xr1 = pool2(r1)  # 8x4x4
        c2, col2, xs2 = conv_same(p1, self.W2, self.b2); r2 = np.maximum(0, c2)
        p2, xr2 = pool2(r2)  # 12x2x2
        flat = p2.reshape(len(x), -1)
        z1 = flat @ self.Wf1 + self.bf1; a1 = np.maximum(0, z1)
        probs = softmax(a1 @ self.Wf2 + self.bf2)
        return probs, (col1, xs1, c1, p1, xr1, col2, xs2, c2, p2, xr2, flat, z1, a1)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                p, (col1, xs1, c1, p1, xr1, col2, xs2, c2, p2, xr2, flat, z1, a1) = self.forward(xb)
                dz2 = (p - yb) / m
                dWf2, dbf2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.Wf2.T) * (z1 > 0)
                dWf1, dbf1 = flat.T @ dz1, dz1.sum(0, keepdims=True)
                dp2 = (dz1 @ self.Wf1.T).reshape(p2.shape)
                dr2 = pool2_bwd(dp2, xr2, p2)
                dp1, dW2, db2 = conv_same_bwd(dr2 * (c2 > 0), col2, self.W2, xs2)
                dr1 = pool2_bwd(dp1, xr1, p1)
                _, dW1, db1 = conv_same_bwd(dr1 * (c1 > 0), col1, self.W1, xs1)

                self.Wf2 -= lr * dWf2; self.bf2 -= lr * dbf2
                self.Wf1 -= lr * dWf1; self.bf1 -= lr * dbf1
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            pa, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


class ResNetLite:
    """ResNet-style: Stem Conv(1->8)+ReLU -> ResidualBlock(8->8: Conv+ReLU+Conv + skip) -> Pool(4x4) -> GAP/FC."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.Ws = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.bs = np.zeros(8)
        self.Wr1 = rng.randn(8, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.br1 = np.zeros(8)
        self.Wr2 = rng.randn(8, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.br2 = np.zeros(8)
        self.Wf = rng.randn(8 * 4 * 4, 10) * np.sqrt(2.0 / 128.0); self.bf = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.Ws, self.bs, self.Wr1, self.br1, self.Wr2, self.br2, self.Wf, self.bf])

    def forward(self, x):
        cs, cols, xss = conv_same(x, self.Ws, self.bs); stem = np.maximum(0, cs)
        c1, col1, xs1 = conv_same(stem, self.Wr1, self.br1); r1 = np.maximum(0, c1)
        c2, col2, xs2 = conv_same(r1, self.Wr2, self.br2)
        res_sum = c2 + stem  # Residual skip connection!
        res_out = np.maximum(0, res_sum)
        p, xr = pool2(res_out)  # 8x4x4
        flat = p.reshape(len(x), -1)
        probs = softmax(flat @ self.Wf + self.bf)
        return probs, (cols, xss, cs, col1, xs1, c1, col2, xs2, res_sum, p, xr, flat)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                pr, (cols, xss, cs, col1, xs1, c1, col2, xs2, res_sum, p, xr, flat) = self.forward(xb)
                dz = (pr - yb) / m
                dWf, dbf = flat.T @ dz, dz.sum(0, keepdims=True)
                dp = (dz @ self.Wf.T).reshape(p.shape)
                dres_out = pool2_bwd(dp, xr, p)
                dres_sum = dres_out * (res_sum > 0)
                # Gradient splits across main branch AND skip connection
                dr1, dWr2, dbr2 = conv_same_bwd(dres_sum, col2, self.Wr2, xs2)
                dstem_main, dWr1, dbr1 = conv_same_bwd(dr1 * (c1 > 0), col1, self.Wr1, xs1)
                dstem = dstem_main + dres_sum
                _, dWs, dbs = conv_same_bwd(dstem * (cs > 0), cols, self.Ws, xss)

                self.Wf -= lr * dWf; self.bf -= lr * dbf
                self.Wr2 -= lr * dWr2; self.br2 -= lr * dbr2
                self.Wr1 -= lr * dWr1; self.br1 -= lr * dbr1
                self.Ws -= lr * dWs; self.bs -= lr * dbs
            pa, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


def main():
    digits = load_digits()
    X = (digits.images / 16.0)[:, None, :, :]
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    alex = AlexNetLite(seed=42)
    res = ResNetLite(seed=42)

    al_l, al_a = alex.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)
    re_l, re_a = res.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)

    al_te = accuracy_score(y_te, alex.predict(X_te))
    re_te = accuracy_score(y_te, res.predict(X_te))

    print("=== Experiment 40: AlexNet-style vs ResNet-style CNN (Pure NumPy) ===")
    print("Dataset: Handwritten Digits (1x8x8, 10 classes) | 25 epochs | lr=0.06\n")
    print(f"{'Architecture':16s} | {'Params':>7s} | {'Final Loss':>10s} | {'Train Acc':>9s} | {'Test Acc':>9s}")
    print("-" * 64)
    print(f"{'AlexNet-Lite':16s} | {alex.n_params:7d} | {al_l[-1]:10.4f} | {al_a[-1]:9.4f} | {al_te:9.4f}")
    print(f"{'ResNet-Lite':16s} | {res.n_params:7d} | {re_l[-1]:10.4f} | {re_a[-1]:9.4f} | {re_te:9.4f}")
    print("\nNote: ResNet-Lite adds an identity skip connection (F(x) + x) enabling cleaner gradient flow.")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(al_l, lw=2, label="AlexNet-Lite")
    axes[0].plot(re_l, lw=2, label="ResNet-Lite")
    axes[0].set_title("Training Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(al_a, lw=2, label=f"AlexNet-Lite (Test={al_te:.3f})")
    axes[1].plot(re_a, lw=2, label=f"ResNet-Lite (Test={re_te:.3f})")
    axes[1].set_title("Training Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 40: AlexNet vs ResNet Architecture Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
