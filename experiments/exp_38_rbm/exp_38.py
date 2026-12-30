"""
Experiment 38: Develop a Restricted Boltzmann Machine (RBM) for unsupervised
feature learning and pattern recognition.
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


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class RBM:
    """Bernoulli-Bernoulli RBM trained with Contrastive Divergence (CD-1)."""

    def __init__(self, n_visible, n_hidden, seed=42):
        rng = np.random.RandomState(seed)
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.W = rng.normal(0, 0.05, size=(n_visible, n_hidden))
        self.vb = np.zeros(n_visible)
        self.hb = np.zeros(n_hidden)
        self.rng = rng

    def h_given_v(self, v):
        return sigmoid(v @ self.W + self.hb)

    def v_given_h(self, h):
        return sigmoid(h @ self.W.T + self.vb)

    def sample(self, probs):
        return (probs > self.rng.rand(*probs.shape)).astype(float)

    def fit(self, X, epochs=35, batch_size=64, lr=0.05):
        n = len(X)
        errors = []
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            ep_err = 0.0
            for s in range(0, n, batch_size):
                v0 = X[perm[s:s + batch_size]]
                bs = len(v0)
                ph0 = self.h_given_v(v0)
                h0 = self.sample(ph0)
                pv1 = self.v_given_h(h0)
                ph1 = self.h_given_v(pv1)

                # CD-1 parameter updates
                self.W += lr * ((v0.T @ ph0) - (pv1.T @ ph1)) / bs
                self.vb += lr * np.mean(v0 - pv1, axis=0)
                self.hb += lr * np.mean(ph0 - ph1, axis=0)

                ep_err += np.sum((v0 - pv1) ** 2)
            errors.append(ep_err / (n * self.n_visible))
        return errors

    def reconstruct(self, X):
        return self.v_given_h(self.h_given_v(X))


def main():
    digits = load_digits()
    X = (digits.data / 16.0 > 0.35).astype(float)  # binarized digits
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    rbm = RBM(n_visible=64, n_hidden=36, seed=42)
    errors = rbm.fit(X_tr, epochs=40, batch_size=50, lr=0.08)

    recon_te = rbm.reconstruct(X_te)
    recon_mse = np.mean((X_te - recon_te) ** 2)

    H_tr = rbm.h_given_v(X_tr)
    H_te = rbm.h_given_v(X_te)
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(H_tr, y_tr)
    acc_rbm = accuracy_score(y_te, clf.predict(H_te))
    clf_raw = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr)
    acc_raw = accuracy_score(y_te, clf_raw.predict(X_te))

    print("=== Experiment 38: Restricted Boltzmann Machine (RBM, CD-1) ===")
    print(f"Architecture: 64 visible -> 36 hidden (Bernoulli-Bernoulli)")
    print(f"Initial Recon MSE : {errors[0]:.5f}")
    print(f"Final Train MSE   : {errors[-1]:.5f}")
    print(f"Test Recon MSE    : {recon_mse:.5f}")
    print(f"\nDownstream Pattern Recognition (Logistic Regression):")
    print(f"  Raw binarized 64D features : {acc_raw:.4f}")
    print(f"  RBM learned 36D features   : {acc_rbm:.4f}")

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6))
    axes[0, 0].plot(errors, color="indigo", lw=2)
    axes[0, 0].set_title("CD-1 Reconstruction MSE")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(alpha=0.3)

    # Display 16 learned filters as a 4x4 mosaic
    mosaic = np.zeros((4 * 9, 4 * 9))
    for i in range(16):
        r, c = divmod(i, 4)
        filt = rbm.W[:, i].reshape(8, 8)
        filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)
        mosaic[r * 9:r * 9 + 8, c * 9:c * 9 + 8] = filt
    axes[0, 1].imshow(mosaic, cmap="gray")
    axes[0, 1].set_title("16 Learned Hidden Filters")
    axes[0, 1].axis("off")

    axes[0, 2].bar(["Raw (64D)", "RBM (36D)"], [acc_raw, acc_rbm], color=["gray", "teal"])
    axes[0, 2].set_ylim(0.7, 1.0)
    axes[0, 2].set_title("Linear Probe Accuracy")
    axes[0, 2].grid(alpha=0.3, axis="y")

    axes[0, 3].axis("off")
    axes[0, 3].text(0.1, 0.5, f"RBM Summary\n-----------\nVisible: 64\nHidden: 36\nAlgorithm: CD-1\n"
                    f"Test MSE: {recon_mse:.4f}\nProbe Acc: {acc_rbm:.4f}",
                    fontsize=10, family="monospace", va="center")

    for i in range(4):
        comp = np.hstack([X_te[i].reshape(8, 8), np.ones((8, 1)) * 0.5, recon_te[i].reshape(8, 8)])
        axes[1, i].imshow(comp, cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"Digit {y_te[i]} (Orig | Recon)")
        axes[1, i].axis("off")

    plt.suptitle("Experiment 38: Restricted Boltzmann Machine Feature Learning", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
