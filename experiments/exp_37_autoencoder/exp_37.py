"""
Experiment 37: Implement an Autoencoder neural network for dimensionality
reduction and feature extraction.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def relu(z):
    return np.maximum(0.0, z)


def relu_d(z):
    return (z > 0.0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Autoencoder:
    """Symmetric Autoencoder: 64 -> 24 -> latent_dim -> 24 -> 64."""

    def __init__(self, in_dim=64, hidden=24, latent=2, seed=42):
        rng = np.random.RandomState(seed)
        dims = [in_dim, hidden, latent, hidden, in_dim]
        self.W = [rng.randn(dims[i], dims[i + 1]) * np.sqrt(2.0 / dims[i]) for i in range(4)]
        self.b = [np.zeros((1, dims[i + 1])) for i in range(4)]
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, X):
        z1 = X @ self.W[0] + self.b[0]; a1 = relu(z1)
        z2 = a1 @ self.W[1] + self.b[1]; a2 = z2  # linear bottleneck
        z3 = a2 @ self.W[2] + self.b[2]; a3 = relu(z3)
        z4 = a3 @ self.W[3] + self.b[3]; a4 = sigmoid(z4)
        return (z1, a1, z2, a2, z3, a3, z4, a4)

    def encode(self, X):
        a1 = relu(X @ self.W[0] + self.b[0])
        return a1 @ self.W[1] + self.b[1]

    def _adam_step(self, dW, db, lr=0.008, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i in range(4):
            self.mW[i] = b1 * self.mW[i] + (1 - b1) * dW[i]
            self.vW[i] = b2 * self.vW[i] + (1 - b2) * (dW[i] ** 2)
            mhat = self.mW[i] / (1 - b1 ** self.t)
            vhat = self.vW[i] / (1 - b2 ** self.t)
            self.W[i] -= lr * mhat / (np.sqrt(vhat) + eps)

            self.mb[i] = b1 * self.mb[i] + (1 - b1) * db[i]
            self.vb[i] = b2 * self.vb[i] + (1 - b2) * (db[i] ** 2)
            mbhat = self.mb[i] / (1 - b1 ** self.t)
            vbhat = self.vb[i] / (1 - b2 ** self.t)
            self.b[i] -= lr * mbhat / (np.sqrt(vbhat) + eps)

    def fit(self, X, epochs=120, batch_size=64, lr=0.008, seed=42):
        rng = np.random.RandomState(seed)
        losses = []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), batch_size):
                xb = X[perm[s:s + batch_size]]
                m = len(xb)
                z1, a1, z2, a2, z3, a3, z4, a4 = self.forward(xb)
                dz4 = (2.0 / (m * xb.shape[1])) * (a4 - xb) * a4 * (1 - a4)
                dW3, db3 = a3.T @ dz4, dz4.sum(0, keepdims=True)
                dz3 = (dz4 @ self.W[3].T) * relu_d(z3)
                dW2, db2 = a2.T @ dz3, dz3.sum(0, keepdims=True)
                dz2 = dz3 @ self.W[2].T
                dW1, db1 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W[1].T) * relu_d(z1)
                dW0, db0 = xb.T @ dz1, dz1.sum(0, keepdims=True)
                self._adam_step([dW0, dW1, dW2, dW3], [db0, db1, db2, db3], lr=lr)
            recon = self.forward(X)[-1]
            losses.append(np.mean((X - recon) ** 2))
        return losses


def main():
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # 2D bottleneck for visualization + 8D bottleneck for feature extraction
    ae2 = Autoencoder(64, 32, 2, seed=42)
    losses2 = ae2.fit(X_tr, epochs=120, lr=0.01)
    recon2 = ae2.forward(X_te)[-1]
    z_te_2d = ae2.encode(X_te)

    ae8 = Autoencoder(64, 32, 8, seed=42)
    losses8 = ae8.fit(X_tr, epochs=120, lr=0.01)
    recon8 = ae8.forward(X_te)[-1]

    # Downstream classification on 8D extracted features vs raw 64D
    clf_raw = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr)
    clf_ae8 = LogisticRegression(max_iter=1000, random_state=42).fit(ae8.encode(X_tr), y_tr)
    acc_raw = accuracy_score(y_te, clf_raw.predict(X_te))
    acc_ae8 = accuracy_score(y_te, clf_ae8.predict(ae8.encode(X_te)))

    print("=== Experiment 37: Autoencoder for Dimensionality Reduction ===")
    print(f"Dataset: Digits (64D normalized to [0,1]) | Train={len(X_tr)}, Test={len(X_te)}")
    print(f"\n2D Autoencoder (64->32->2->32->64):")
    print(f"  Compression Ratio: 32x | Final Train MSE: {losses2[-1]:.5f} | Test MSE: {np.mean((X_te - recon2)**2):.5f}")
    print(f"\n8D Autoencoder (64->32->8->32->64):")
    print(f"  Compression Ratio: 8x  | Final Train MSE: {losses8[-1]:.5f} | Test MSE: {np.mean((X_te - recon8)**2):.5f}")
    print(f"\nDownstream Logistic Regression Accuracy:")
    print(f"  Raw 64D pixels      : {acc_raw:.4f}")
    print(f"  Extracted 8D latent : {acc_ae8:.4f}")

    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 4)

    ax_loss = fig.add_subplot(gs[0, :2])
    ax_loss.plot(losses2, lw=2, label="Latent=2D")
    ax_loss.plot(losses8, lw=2, label="Latent=8D")
    ax_loss.set_title("Reconstruction MSE Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("MSE")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_lat = fig.add_subplot(gs[0, 2:])
    sc = ax_lat.scatter(z_te_2d[:, 0], z_te_2d[:, 1], c=y_te, cmap="tab10", s=16, alpha=0.85)
    ax_lat.set_title("2D Latent Space (Test Digits)")
    ax_lat.set_xlabel("z1")
    ax_lat.set_ylabel("z2")
    fig.colorbar(sc, ax=ax_lat, label="Digit")

    # Show 4 originals vs 8D reconstructions
    for i in range(4):
        ax_o = fig.add_subplot(gs[1, i])
        combined = np.hstack([X_te[i].reshape(8, 8), np.ones((8, 1)), recon8[i].reshape(8, 8)])
        ax_o.imshow(combined, cmap="gray", vmin=0, vmax=1)
        ax_o.set_title(f"Digit {y_te[i]} (Orig | Recon)")
        ax_o.axis("off")

    plt.suptitle("Experiment 37: Autoencoder Dimensionality Reduction & Reconstruction", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
