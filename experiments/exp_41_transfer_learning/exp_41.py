"""
Experiment 41: Develop a CNN-based image classification model using transfer
learning and evaluate its performance.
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


def conv_forward(x, W, b):
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    OH, OW = H - kh + 1, W_in - kw + 1
    strided = np.lib.stride_tricks.as_strided(
        x, shape=(N, OH, OW, C, kh, kw),
        strides=(x.strides[0], x.strides[2], x.strides[3], x.strides[1], x.strides[2], x.strides[3]),
    )
    cols = strided.reshape(N, OH, OW, -1)
    out = np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b
    return out.transpose(0, 3, 1, 2), cols


def conv_backward(dout, cols, W, x_shape):
    N, F, OH, OW = dout.shape
    _, C, kh, kw = W.shape
    dr = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    cr = cols.reshape(-1, C * kh * kw)
    dW = (dr.T @ cr).reshape(W.shape)
    db = dr.sum(axis=0)
    return dW, db


def maxpool2(x):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    return xr.max(axis=(3, 5)), xr


def maxpool2_bwd(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    return (mask * (dout[:, :, :, None, :, None] / denom)).reshape(
        xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2
    )


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class TransferCNN:
    """CNN with transferable Conv+Pool backbone and replaceable classifier head."""

    def __init__(self, n_classes=5, seed=42):
        rng = np.random.RandomState(seed)
        self.Wc = rng.randn(10, 1, 3, 3) * np.sqrt(2.0 / 9.0)
        self.bc = np.zeros(10)
        self.W1 = rng.randn(10 * 3 * 3, 32) * np.sqrt(2.0 / 90.0)
        self.b1 = np.zeros((1, 32))
        self.W2 = rng.randn(32, n_classes) * np.sqrt(2.0 / 32.0)
        self.b2 = np.zeros((1, n_classes))

    def extract_features(self, X):
        c, _ = conv_forward(X, self.Wc, self.bc)
        p, _ = maxpool2(np.maximum(0, c))
        return p.reshape(len(X), -1)

    def reset_head(self, n_classes=5, seed=99):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(10 * 3 * 3, 32) * np.sqrt(2.0 / 90.0)
        self.b1 = np.zeros((1, 32))
        self.W2 = rng.randn(32, n_classes) * np.sqrt(2.0 / 32.0)
        self.b2 = np.zeros((1, n_classes))

    def fit(self, X, y, n_classes=5, epochs=20, bs=24, lr=0.08, freeze_conv=False, seed=42):
        rng = np.random.RandomState(seed)
        oh = np.eye(n_classes)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                c, cols = conv_forward(xb, self.Wc, self.bc)
                p, xr = maxpool2(np.maximum(0, c))
                flat = p.reshape(m, -1)
                z1 = flat @ self.W1 + self.b1; a1 = np.maximum(0, z1)
                pr = softmax(a1 @ self.W2 + self.b2)

                dz2 = (pr - yb) / m
                dW2, db2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W2.T) * (z1 > 0)
                dW1, db1 = flat.T @ dz1, dz1.sum(0, keepdims=True)

                if not freeze_conv:
                    dp = (dz1 @ self.W1.T).reshape(p.shape)
                    dc = maxpool2_bwd(dp, xr, p) * (c > 0)
                    dWc, dbc = conv_backward(dc, cols, self.Wc, xb.shape)
                    self.Wc -= lr * dWc; self.bc -= lr * dbc

                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1

            f = self.extract_features(X)
            a1 = np.maximum(0, f @ self.W1 + self.b1)
            pa = softmax(a1 @ self.W2 + self.b2)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        f = self.extract_features(X)
        a1 = np.maximum(0, f @ self.W1 + self.b1)
        return np.argmax(softmax(a1 @ self.W2 + self.b2), axis=1)


def main():
    digits = load_digits()
    X_all = (digits.images / 16.0)[:, None, :, :]
    y_all = digits.target

    # Source domain: digits 0-4 (abundant data)
    src_mask = y_all < 5
    Xs, ys = X_all[src_mask], y_all[src_mask]
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.25, random_state=42, stratify=ys)

    # Target domain: digits 5-9 (few-shot setting: only 60 training images!)
    tgt_mask = y_all >= 5
    Xt, yt = X_all[tgt_mask], y_all[tgt_mask] - 5
    Xt_tr_full, Xt_te, yt_tr_full, yt_te = train_test_split(Xt, yt, test_size=0.35, random_state=42, stratify=yt)
    Xt_tr, yt_tr = Xt_tr_full[:60], yt_tr_full[:60]

    # Step 1: Pretrain on source task (0-4)
    pretrained = TransferCNN(n_classes=5, seed=42)
    pretrained.fit(Xs_tr, ys_tr, n_classes=5, epochs=25, lr=0.08, freeze_conv=False)
    src_acc = accuracy_score(ys_te, pretrained.predict(Xs_te))

    # Step 2: Transfer frozen conv filters -> train new head on target (5-9)
    pretrained.reset_head(n_classes=5, seed=7)
    tl_l, tl_a = pretrained.fit(Xt_tr, yt_tr, n_classes=5, epochs=25, lr=0.08, freeze_conv=True)
    tl_te = accuracy_score(yt_te, pretrained.predict(Xt_te))
    cm_tl = confusion_matrix(yt_te, pretrained.predict(Xt_te))

    # Baseline: Train identical CNN from scratch on the same 60 target images
    scratch = TransferCNN(n_classes=5, seed=7)
    sc_l, sc_a = scratch.fit(Xt_tr, yt_tr, n_classes=5, epochs=25, lr=0.08, freeze_conv=False)
    sc_te = accuracy_score(yt_te, scratch.predict(Xt_te))

    print("=== Experiment 41: CNN Transfer Learning (Source 0-4 -> Target 5-9) ===")
    print(f"Source task (digits 0-4, {len(Xs_tr)} train): Pretrained Test Acc = {src_acc:.4f}")
    print(f"Target task (digits 5-9, few-shot {len(Xt_tr)} train, {len(Xt_te)} test):")
    print(f"  Scratch CNN (random init)       : Test Acc = {sc_te:.4f}")
    print(f"  Transfer Learning (frozen conv) : Test Acc = {tl_te:.4f}")
    print(f"  Accuracy Gain from Transfer     : {(tl_te - sc_te):+.4f}")
    print("\nTransfer Learning Confusion Matrix (Target digits 5-9):")
    print(cm_tl)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(sc_l, lw=2, label="Scratch")
    axes[0].plot(tl_l, lw=2, label="Transfer (frozen conv)")
    axes[0].set_title("Target Task Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar(["Scratch CNN", "Transfer CNN"], [sc_te, tl_te], color=["coral", "seagreen"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Few-Shot Test Accuracy (Digits 5–9)")
    axes[1].set_ylabel("Accuracy")
    for i, v in enumerate([sc_te, tl_te]):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    axes[1].grid(alpha=0.3, axis="y")

    sns.heatmap(cm_tl, annot=True, fmt="d", cmap="Greens",
                xticklabels=[5, 6, 7, 8, 9], yticklabels=[5, 6, 7, 8, 9], ax=axes[2])
    axes[2].set_title("Transfer CNN Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.suptitle("Experiment 41: CNN Transfer Learning Evaluation", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
