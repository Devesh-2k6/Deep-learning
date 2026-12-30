"""
Experiment 39: Implement a Convolutional Neural Network (CNN) for image
classification using convolution, pooling and fully connected layers (pure NumPy).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def im2col(x, kh, kw):
    """x: (N, C, H, W) -> cols: (N, OH, OW, C*kh*kw) for vectorized valid conv."""
    N, C, H, W = x.shape
    OH, OW = H - kh + 1, W - kw + 1
    strided = np.lib.stride_tricks.as_strided(
        x,
        shape=(N, OH, OW, C, kh, kw),
        strides=(x.strides[0], x.strides[2], x.strides[3], x.strides[1], x.strides[2], x.strides[3]),
    )
    return strided.reshape(N, OH, OW, -1)


def conv2d_forward(x, W, b):
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    cols = im2col(x, kh, kw)  # (N, OH, OW, C*kh*kw)
    out = np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b  # (N, OH, OW, F)
    return out.transpose(0, 3, 1, 2), cols


def conv2d_backward(dout, cols, W, x_shape):
    N, F, OH, OW = dout.shape
    _, C, kh, kw = W.shape
    dout_r = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    cols_r = cols.reshape(-1, C * kh * kw)
    dW = (dout_r.T @ cols_r).reshape(W.shape)
    db = dout_r.sum(axis=0)
    dcols = (dout_r @ W.reshape(F, -1)).reshape(N, OH, OW, C, kh, kw)
    dx = np.zeros(x_shape, dtype=float)
    for i in range(kh):
        for j in range(kw):
            dx[:, :, i:i + OH, j:j + OW] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dx, dW, db


def maxpool2x2_forward(x):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    out = xr.max(axis=(3, 5))
    return out, xr


def maxpool2x2_backward(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = mask.sum(axis=(3, 5), keepdims=True)
    dxr = mask * (dout[:, :, :, None, :, None] / np.maximum(denom, 1))
    return dxr.reshape(xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class SimpleCNN:
    """Conv(1->8, 3x3) -> ReLU -> MaxPool(2x2) -> FC(72->32) -> ReLU -> FC(32->10)."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.Wc = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0)
        self.bc = np.zeros(8)
        self.W1 = rng.randn(8 * 3 * 3, 32) * np.sqrt(2.0 / 72.0)
        self.b1 = np.zeros((1, 32))
        self.W2 = rng.randn(32, 10) * np.sqrt(2.0 / 32.0)
        self.b2 = np.zeros((1, 10))

    def forward(self, x):
        c_out, cols = conv2d_forward(x, self.Wc, self.bc)  # (N,8,6,6)
        c_relu = np.maximum(0.0, c_out)
        p_out, xr = maxpool2x2_forward(c_relu)             # (N,8,3,3)
        flat = p_out.reshape(len(x), -1)                   # (N,72)
        z1 = flat @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.W2 + self.b2
        probs = softmax(logits)
        return probs, (x, cols, c_out, c_relu, p_out, xr, flat, z1, a1)

    def fit(self, X, y, epochs=25, bs=32, lr=0.08, seed=42):
        rng = np.random.RandomState(seed)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]
                xb, yb = X[idx], oh[idx]
                probs, (x_in, cols, c_out, c_relu, p_out, xr, flat, z1, a1) = self.forward(xb)
                m = len(xb)

                dz2 = (probs - yb) / m
                dW2, db2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W2.T) * (z1 > 0)
                dW1, db1 = flat.T @ dz1, dz1.sum(0, keepdims=True)
                dp = (dz1 @ self.W1.T).reshape(p_out.shape)
                dcr = maxpool2x2_backward(dp, xr, p_out)
                dc = dcr * (c_out > 0)
                _, dWc, dbc = conv2d_backward(dc, cols, self.Wc, x_in.shape)

                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
                self.Wc -= lr * dWc; self.bc -= lr * dbc

            p_all, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(p_all + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(p_all, axis=1) == y))
        return losses, accs

    def predict(self, X):
        probs, _ = self.forward(X)
        return np.argmax(probs, axis=1)


def main():
    digits = load_digits()
    X = (digits.images / 16.0)[:, None, :, :]  # (N, 1, 8, 8)
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    cnn = SimpleCNN(seed=42)
    losses, tr_accs = cnn.fit(X_tr, y_tr, epochs=30, bs=32, lr=0.1)
    y_pred = cnn.predict(X_te)
    te_acc = accuracy_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred)
    params = cnn.Wc.size + cnn.bc.size + cnn.W1.size + cnn.b1.size + cnn.W2.size + cnn.b2.size

    print("=== Experiment 39: Convolutional Neural Network (Pure NumPy) ===")
    print("Architecture: Input(1x8x8) -> Conv(8,3x3)+ReLU -> MaxPool(2x2) -> FC(72->32)+ReLU -> FC(32->10)")
    print(f"Total Parameters : {params}")
    print(f"Final Train Loss : {losses[-1]:.4f}")
    print(f"Final Train Acc  : {tr_accs[-1]:.4f}")
    print(f"Test Accuracy    : {te_acc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_te, y_pred))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(losses, lw=2, color="crimson", label="Train Loss")
    ax0r = axes[0].twinx()
    ax0r.plot(tr_accs, lw=2, color="royalblue", label="Train Acc")
    axes[0].set_title("CNN Loss & Train Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss", color="crimson")
    ax0r.set_ylabel("Accuracy", color="royalblue")
    axes[0].grid(alpha=0.3)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (Test Acc={te_acc:.3f})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    mosaic = np.zeros((2 * 4, 4 * 4))
    for i in range(8):
        r, c = divmod(i, 4)
        k = cnn.Wc[i, 0]
        k = (k - k.min()) / (k.max() - k.min() + 1e-8)
        mosaic[r * 4:r * 4 + 3, c * 4:c * 4 + 3] = k
    axes[2].imshow(mosaic, cmap="gray")
    axes[2].set_title("Learned 3x3 Conv Filters (8)")
    axes[2].axis("off")

    plt.suptitle("Experiment 39: CNN for Image Classification (Digits)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
