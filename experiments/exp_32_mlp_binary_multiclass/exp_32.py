"""
Experiment 32: Develop a Multilayer Perceptron neural network using Python
to perform binary and multiclass classification.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def relu(z):
    return np.maximum(0.0, z)


def relu_d(z):
    return (z > 0.0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


class MLP:
    def __init__(self, in_dim, hidden_dims, out_dim, lr=0.05, seed=42):
        rng = np.random.RandomState(seed)
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.binary = (out_dim == 1)
        self.lr = lr
        self.W = [rng.randn(dims[i], dims[i + 1]) * np.sqrt(2.0 / dims[i]) for i in range(len(dims) - 1)]
        self.b = [np.zeros((1, dims[i + 1])) for i in range(len(dims) - 1)]
        self.out_dim = out_dim

    def forward(self, X):
        a = X
        zs, acts = [], [X]
        for i in range(len(self.W)):
            z = a @ self.W[i] + self.b[i]
            zs.append(z)
            if i < len(self.W) - 1:
                a = relu(z)
            else:
                a = sigmoid(z) if self.binary else softmax(z)
            acts.append(a)
        return a, zs, acts

    def fit(self, X, y, epochs=600):
        m = len(X)
        oh = None if self.binary else np.eye(self.out_dim)[y]
        losses = []
        eps = 1e-12
        for _ in range(epochs):
            prob, zs, acts = self.forward(X)
            if self.binary:
                yt = y.reshape(-1, 1)
                loss = -np.mean(yt * np.log(prob + eps) + (1 - yt) * np.log(1 - prob + eps))
                dz = (prob - yt) / m
            else:
                loss = -np.mean(np.sum(oh * np.log(prob + eps), axis=1))
                dz = (prob - oh) / m
            losses.append(loss)
            for i in range(len(self.W) - 1, -1, -1):
                dw = acts[i].T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    dz = (dz @ self.W[i].T) * relu_d(zs[i - 1])
                self.W[i] -= self.lr * dw
                self.b[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _, _ = self.forward(X)
        if self.binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    print("=== Experiment 32: MLP for Binary & Multiclass Classification ===")

    # Binary: Breast Cancer
    bc = load_breast_cancer()
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        bc.data, bc.target, test_size=0.25, random_state=42, stratify=bc.target
    )
    sb = StandardScaler()
    Xb_tr, Xb_te = sb.fit_transform(Xb_tr), sb.transform(Xb_te)
    mlp_bin = MLP(Xb_tr.shape[1], [32, 16], 1, lr=0.05, seed=42)
    loss_bin = mlp_bin.fit(Xb_tr, yb_tr, epochs=500)
    pred_b = mlp_bin.predict(Xb_te)
    cm_b = confusion_matrix(yb_te, pred_b)

    print("\n--- Binary Classification (Breast Cancer) ---")
    print(f"Architecture: [{Xb_tr.shape[1]}, 32, 16, 1] | Final Loss: {loss_bin[-1]:.4f}")
    print(f"Test Accuracy: {accuracy_score(yb_te, pred_b):.4f}")
    print(classification_report(yb_te, pred_b, target_names=bc.target_names))

    # Multiclass: Iris
    iris = load_iris()
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )
    si = StandardScaler()
    Xi_tr, Xi_te = si.fit_transform(Xi_tr), si.transform(Xi_te)
    mlp_mc = MLP(Xi_tr.shape[1], [16, 8], 3, lr=0.05, seed=42)
    loss_mc = mlp_mc.fit(Xi_tr, yi_tr, epochs=700)
    pred_i = mlp_mc.predict(Xi_te)
    cm_i = confusion_matrix(yi_te, pred_i)

    print("--- Multiclass Classification (Iris) ---")
    print(f"Architecture: [4, 16, 8, 3] | Final Loss: {loss_mc[-1]:.4f}")
    print(f"Test Accuracy: {accuracy_score(yi_te, pred_i):.4f}")
    print(classification_report(yi_te, pred_i, target_names=iris.target_names))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
    axes[0, 0].plot(loss_bin, color="navy", lw=2)
    axes[0, 0].set_title("Binary MLP Loss (Breast Cancer)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("BCE Loss")
    axes[0, 0].grid(alpha=0.3)

    sns.heatmap(cm_b, annot=True, fmt="d", cmap="Blues",
                xticklabels=bc.target_names, yticklabels=bc.target_names, ax=axes[0, 1])
    axes[0, 1].set_title(f"Binary CM (Acc={accuracy_score(yb_te, pred_b):.3f})")

    axes[1, 0].plot(loss_mc, color="darkgreen", lw=2)
    axes[1, 0].set_title("Multiclass MLP Loss (Iris)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Cross-Entropy Loss")
    axes[1, 0].grid(alpha=0.3)

    sns.heatmap(cm_i, annot=True, fmt="d", cmap="Greens",
                xticklabels=iris.target_names, yticklabels=iris.target_names, ax=axes[1, 1])
    axes[1, 1].set_title(f"Multiclass CM (Acc={accuracy_score(yi_te, pred_i):.3f})")

    plt.suptitle("Experiment 32: MLP for Binary & Multiclass Classification", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
