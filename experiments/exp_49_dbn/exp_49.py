"""
Experiment 49: Implement a Deep Belief Network (DBN) by stacking RBMs with
greedy layer-wise Contrastive Divergence (CD-1) pretraining + supervised
fine-tuning for pattern recognition (pure NumPy on Digits).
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


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class RBM:
    def __init__(self, nv, nh, seed=42):
        rng = np.random.RandomState(seed)
        self.W = rng.normal(0, 0.05, (nv, nh))
        self.vb = np.zeros(nv)
        self.hb = np.zeros(nh)
        self.rng = rng

    def h_given_v(self, v):
        return sigmoid(v @ self.W + self.hb)

    def v_given_h(self, h):
        return sigmoid(h @ self.W.T + self.vb)

    def fit(self, X, epochs=25, bs=64, lr=0.06):
        errs = []
        for _ in range(epochs):
            perm = self.rng.permutation(len(X))
            e_sum = 0.0
            for s in range(0, len(X), bs):
                v0 = X[perm[s:s + bs]]
                ph0 = self.h_given_v(v0)
                h0 = (ph0 > self.rng.rand(*ph0.shape)).astype(float)
                pv1 = self.v_given_h(h0)
                ph1 = self.h_given_v(pv1)
                self.W += lr * ((v0.T @ ph0) - (pv1.T @ ph1)) / len(v0)
                self.vb += lr * np.mean(v0 - pv1, axis=0)
                self.hb += lr * np.mean(ph0 - ph1, axis=0)
                e_sum += np.mean((v0 - pv1) ** 2)
            errs.append(e_sum / np.ceil(len(X) / bs))
        return errs


class DBNClassifier:
    """Two-layer DBN: RBM(64->48) -> RBM(48->24) -> Softmax(24->10)."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.normal(0, 0.05, (64, 48)); self.b1 = np.zeros((1, 48))
        self.W2 = rng.normal(0, 0.05, (48, 24)); self.b2 = np.zeros((1, 24))
        self.W3 = rng.randn(24, 10) * np.sqrt(1.0 / 24); self.b3 = np.zeros((1, 10))

    def pretrain(self, X, epochs=25):
        rbm1 = RBM(64, 48, seed=42)
        e1 = rbm1.fit(X, epochs=epochs, lr=0.08)
        H1 = rbm1.h_given_v(X)

        rbm2 = RBM(48, 24, seed=43)
        e2 = rbm2.fit(H1, epochs=epochs, lr=0.08)

        self.W1, self.b1 = rbm1.W.copy(), rbm1.hb.reshape(1, -1).copy()
        self.W2, self.b2 = rbm2.W.copy(), rbm2.hb.reshape(1, -1).copy()
        return e1, e2

    def finetune(self, X, y, epochs=60, bs=64, lr=0.25, seed=42):
        rng = np.random.RandomState(seed)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                h1 = sigmoid(xb @ self.W1 + self.b1)
                h2 = sigmoid(h1 @ self.W2 + self.b2)
                p = softmax(h2 @ self.W3 + self.b3)
                dz3 = (p - yb) / m
                dW3, db3 = h2.T @ dz3, dz3.sum(0, keepdims=True)
                dz2 = (dz3 @ self.W3.T) * h2 * (1 - h2)
                dW2, db2 = h1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W2.T) * h1 * (1 - h1)
                dW1, db1 = xb.T @ dz1, dz1.sum(0, keepdims=True)
                self.W3 -= lr * dW3; self.b3 -= lr * db3
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            h1 = sigmoid(X @ self.W1 + self.b1)
            h2 = sigmoid(h1 @ self.W2 + self.b2)
            pa = softmax(h2 @ self.W3 + self.b3)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        h1 = sigmoid(X @ self.W1 + self.b1)
        h2 = sigmoid(h1 @ self.W2 + self.b2)
        return np.argmax(softmax(h2 @ self.W3 + self.b3), axis=1)


def main():
    digits = load_digits()
    X = (digits.data / 16.0 > 0.35).astype(float)
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # Pretrained DBN
    dbn = DBNClassifier(seed=42)
    e1, e2 = dbn.pretrain(X_tr, epochs=25)
    dbn_l, dbn_a = dbn.finetune(X_tr, y_tr, epochs=60, lr=0.35)
    dbn_pred = dbn.predict(X_te)
    dbn_acc = accuracy_score(y_te, dbn_pred)

    # Random-init baseline (no RBM pretraining)
    rand_nn = DBNClassifier(seed=42)
    r_l, r_a = rand_nn.finetune(X_tr, y_tr, epochs=60, lr=0.35)
    r_acc = accuracy_score(y_te, rand_nn.predict(X_te))

    print("=== Experiment 49: Deep Belief Network (DBN) ===")
    print("Architecture: RBM(64->48) -> RBM(48->24) -> Softmax(24->10)")
    print(f"RBM1 Pretrain MSE: {e1[0]:.5f} -> {e1[-1]:.5f}")
    print(f"RBM2 Pretrain MSE: {e2[0]:.5f} -> {e2[-1]:.5f}")
    print(f"\nSupervised Fine-Tuning (60 epochs):")
    print(f"  Random-Init MLP Test Accuracy : {r_acc:.4f}")
    print(f"  Pretrained DBN  Test Accuracy : {dbn_acc:.4f}")
    print(f"  Gain from Unsupervised Pretr. : {(dbn_acc - r_acc):+.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(e1, lw=2, label="RBM1 (64→48)")
    axes[0].plot(e2, lw=2, label="RBM2 (48→24)")
    axes[0].set_title("Unsupervised Pretraining MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(r_l, lw=2, label=f"Random Init (Test={r_acc:.3f})")
    axes[1].plot(dbn_l, lw=2, label=f"DBN Pretrained (Test={dbn_acc:.3f})")
    axes[1].set_title("Fine-Tuning Loss Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    sns.heatmap(confusion_matrix(y_te, dbn_pred), annot=True, fmt="d", cmap="Blues", ax=axes[2])
    axes[2].set_title("DBN Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.suptitle("Experiment 49: Deep Belief Network (Stacked RBMs)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
