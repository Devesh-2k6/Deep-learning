"""
Experiment 48: Develop an Undercomplete and Regularized Autoencoder (L2 + Sparse +
Denoising) for image reconstruction and feature extraction (pure NumPy on Digits).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def relu(z):
    return np.maximum(0.0, z)


class SingleHiddenAE:
    """Autoencoder supporting undercomplete bottleneck, L2 weight decay, L1 sparsity & denoising."""

    def __init__(self, in_dim=64, hid_dim=16, l2=0.0, l1_sparse=0.0, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(in_dim, hid_dim) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros((1, hid_dim))
        self.W2 = rng.randn(hid_dim, in_dim) * np.sqrt(2.0 / hid_dim)
        self.b2 = np.zeros((1, in_dim))
        self.l2 = l2
        self.l1_sparse = l1_sparse

    def forward(self, X):
        h = sigmoid(X @ self.W1 + self.b1)
        out = sigmoid(h @ self.W2 + self.b2)
        return h, out

    def fit(self, X_in, X_target, epochs=120, lr=0.8, bs=64, seed=42):
        rng = np.random.RandomState(seed)
        losses = []
        for _ in range(epochs):
            perm = rng.permutation(len(X_in))
            for s in range(0, len(X_in), bs):
                idx = perm[s:s + bs]
                xb, xt = X_in[idx], X_target[idx]
                m = len(xb)
                h, out = self.forward(xb)
                dz2 = (out - xt) * out * (1.0 - out) * (2.0 / (m * xb.shape[1]))
                dW2 = h.T @ dz2 + self.l2 * self.W2
                db2 = dz2.sum(0, keepdims=True)
                dh = dz2 @ self.W2.T + self.l1_sparse * np.sign(h) / m
                dz1 = dh * h * (1.0 - h)
                dW1 = xb.T @ dz1 + self.l2 * self.W1
                db1 = dz1.sum(0, keepdims=True)

                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            _, rec = self.forward(X_in)
            losses.append(np.mean((X_target - rec) ** 2))
        return losses


def psnr(orig, recon):
    mse = np.mean((orig - recon) ** 2)
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def main():
    digits = load_digits()
    X = digits.data / 16.0
    X_tr, X_te = train_test_split(X, test_size=0.25, random_state=42)
    rng = np.random.RandomState(42)
    X_tr_noisy = np.clip(X_tr + rng.normal(0, 0.22, X_tr.shape), 0.0, 1.0)
    X_te_noisy = np.clip(X_te + rng.normal(0, 0.22, X_te.shape), 0.0, 1.0)

    # 1. Undercomplete AE (64 -> 16 -> 64)
    ae_under = SingleHiddenAE(64, 16, l2=0.0, l1_sparse=0.0, seed=42)
    l_under = ae_under.fit(X_tr, X_tr, epochs=120, lr=2.5)
    h_u, rec_u = ae_under.forward(X_te)

    # 2. Regularized Sparse + L2 Overcomplete-ish Denoising AE (64 -> 96 -> 64)
    ae_reg = SingleHiddenAE(64, 96, l2=2e-4, l1_sparse=2e-3, seed=42)
    l_reg = ae_reg.fit(X_tr_noisy, X_tr, epochs=120, lr=2.5)
    h_r, rec_r = ae_reg.forward(X_te_noisy)

    print("=== Experiment 48: Undercomplete vs Regularized (Sparse+L2+Denoising) AE ===")
    print(f"{'Model':34s} | {'Latent':>6s} | {'Test MSE':>9s} | {'PSNR (dB)':>9s} | {'Mean |h|':>8s}")
    print("-" * 78)
    print(f"{'Undercomplete AE (clean input)':34s} | {16:6d} | {np.mean((X_te-rec_u)**2):9.5f} | {psnr(X_te, rec_u):9.2f} | {h_u.mean():8.4f}")
    print(f"{'Regularized Denoising AE (noisy)':34s} | {96:6d} | {np.mean((X_te-rec_r)**2):9.5f} | {psnr(X_te, rec_r):9.2f} | {h_r.mean():8.4f}")

    fig, axes = plt.subplots(3, 5, figsize=(11, 6.8))
    rows = [
        ("Clean / Noisy", [X_te[i] for i in range(5)]),
        ("Undercomplete", [rec_u[i] for i in range(5)]),
        ("Reg+Denoising", [rec_r[i] for i in range(5)]),
    ]
    for r, (title, imgs) in enumerate(rows):
        for c in range(5):
            img = imgs[c] if r > 0 else (X_te_noisy[c] if c >= 2 else X_te[c])
            axes[r, c].imshow(img.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
            if c == 0:
                axes[r, c].set_title(title, fontsize=10, loc="left")
            elif r == 0 and c == 2:
                axes[r, c].set_title("Noisy ->", fontsize=9)

    plt.suptitle("Experiment 48: Undercomplete vs Regularized Denoising Autoencoder", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
