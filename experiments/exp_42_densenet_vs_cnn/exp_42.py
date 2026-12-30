"""
Experiment 42: Implement DenseNet architecture for image classification and
compare its performance with a conventional CNN (pure NumPy on Digits).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def conv_same(x, W, b):
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    pad = kh // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    s = np.lib.stride_tricks.as_strided(
        xp, shape=(N, H, W_in, C, kh, kw),
        strides=(xp.strides[0], xp.strides[2], xp.strides[3], xp.strides[1], xp.strides[2], xp.strides[3]),
    )
    cols = s.reshape(N, H, W_in, -1)
    return (np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b).transpose(0, 3, 1, 2), cols, xp.shape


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
    return xr.max(axis=(3, 5)), xr


def pool2_bwd(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    return (mask * (dout[:, :, :, None, :, None] / denom)).reshape(
        xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2
    )


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class ConventionalCNN:
    """Two sequential conv layers without feature concatenation."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.b1 = np.zeros(8)
        self.W2 = rng.randn(8, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.b2 = np.zeros(8)
        self.Wf = rng.randn(8 * 4 * 4, 10) * np.sqrt(2.0 / 128.0); self.bf = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.W1, self.b1, self.W2, self.b2, self.Wf, self.bf])

    def forward(self, x):
        c1, col1, xs1 = conv_same(x, self.W1, self.b1); r1 = np.maximum(0, c1)
        c2, col2, xs2 = conv_same(r1, self.W2, self.b2); r2 = np.maximum(0, c2)
        p, xr = pool2(r2)
        flat = p.reshape(len(x), -1)
        return softmax(flat @ self.Wf + self.bf), (col1, xs1, c1, col2, xs2, c2, p, xr, flat)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                pr, (col1, xs1, c1, col2, xs2, c2, p, xr, flat) = self.forward(xb)
                dz = (pr - yb) / m
                dWf, dbf = flat.T @ dz, dz.sum(0, keepdims=True)
                dr2 = pool2_bwd((dz @ self.Wf.T).reshape(p.shape), xr, p)
                dr1, dW2, db2 = conv_same_bwd(dr2 * (c2 > 0), col2, self.W2, xs2)
                _, dW1, db1 = conv_same_bwd(dr1 * (c1 > 0), col1, self.W1, xs1)
                self.Wf -= lr * dWf; self.bf -= lr * dbf
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            pa, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


class DenseNetLite:
    """Dense block with growth_rate k=4: each layer receives CONCAT of all prior feature maps."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        # x0: 1 ch -> L1 produces 4 ch -> concat [x0, x1] = 5 ch
        # [x0,x1]: 5 ch -> L2 produces 4 ch -> concat [x0, x1, x2] = 9 ch
        # Pool(2x2) -> 9*4*4 = 144 -> FC(144->10)
        self.W1 = rng.randn(4, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.b1 = np.zeros(4)
        self.W2 = rng.randn(4, 5, 3, 3) * np.sqrt(2.0 / 45.0); self.b2 = np.zeros(4)
        self.Wf = rng.randn(9 * 4 * 4, 10) * np.sqrt(2.0 / 144.0); self.bf = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.W1, self.b1, self.W2, self.b2, self.Wf, self.bf])

    def forward(self, x0):
        c1, col1, xs1 = conv_same(x0, self.W1, self.b1); h1 = np.maximum(0, c1)
        cat1 = np.concatenate([x0, h1], axis=1)            # 5 channels
        c2, col2, xs2 = conv_same(cat1, self.W2, self.b2); h2 = np.maximum(0, c2)
        cat2 = np.concatenate([x0, h1, h2], axis=1)        # 9 channels (dense reuse!)
        p, xr = pool2(cat2)                                # 9x4x4
        flat = p.reshape(len(x0), -1)
        return softmax(flat @ self.Wf + self.bf), (col1, xs1, c1, col2, xs2, c2, p, xr, flat)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                pr, (col1, xs1, c1, col2, xs2, c2, p, xr, flat) = self.forward(xb)
                dz = (pr - yb) / m
                dWf, dbf = flat.T @ dz, dz.sum(0, keepdims=True)
                dcat2 = pool2_bwd((dz @ self.Wf.T).reshape(p.shape), xr, p)
                dh1_direct = dcat2[:, 1:5]
                dh2 = dcat2[:, 5:9]
                dcat1, dW2, db2 = conv_same_bwd(dh2 * (c2 > 0), col2, self.W2, xs2)
                dh1 = dh1_direct + dcat1[:, 1:5]
                _, dW1, db1 = conv_same_bwd(dh1 * (c1 > 0), col1, self.W1, xs1)
                self.Wf -= lr * dWf; self.bf -= lr * dbf
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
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

    cnn = ConventionalCNN(seed=42)
    dense = DenseNetLite(seed=42)
    cl, ca = cnn.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)
    dl, da = dense.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)

    pred_c = cnn.predict(X_te)
    pred_d = dense.predict(X_te)
    acc_c = accuracy_score(y_te, pred_c)
    acc_d = accuracy_score(y_te, pred_d)

    print("=== Experiment 42: DenseNet vs Conventional CNN (Pure NumPy) ===")
    print(f"{'Model':18s} | {'Params':>7s} | {'Final Loss':>10s} | {'Train Acc':>9s} | {'Test Acc':>9s}")
    print("-" * 66)
    print(f"{'Conventional CNN':18s} | {cnn.n_params:7d} | {cl[-1]:10.4f} | {ca[-1]:9.4f} | {acc_c:9.4f}")
    print(f"{'DenseNet-Lite':18s} | {dense.n_params:7d} | {dl[-1]:10.4f} | {da[-1]:9.4f} | {acc_d:9.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(cl, lw=2, label="Conventional CNN")
    axes[0].plot(dl, lw=2, label="DenseNet-Lite")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ca, lw=2, label=f"CNN (Test={acc_c:.3f})")
    axes[1].plot(da, lw=2, label=f"DenseNet (Test={acc_d:.3f})")
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    sns.heatmap(confusion_matrix(y_te, pred_d), annot=True, fmt="d", cmap="YlGnBu", ax=axes[2])
    axes[2].set_title("DenseNet-Lite Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.suptitle("Experiment 42: DenseNet vs Conventional CNN", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
