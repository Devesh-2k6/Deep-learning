"""
Experiment 16: Demonstrate the concept of linear separability using Python
with suitable datasets.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_circles
from sklearn.linear_model import Perceptron
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def plot_boundary(ax, model, X, y, title):
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.6, X[:, 0].max() + 0.6, 200),
        np.linspace(X[:, 1].min() - 0.6, X[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.25, cmap="bwr")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", edgecolor="k", s=26)
    acc = accuracy_score(y, model.predict(X))
    ax.set_title(f"{title}\nAcc = {acc:.3f}")
    ax.grid(alpha=0.25)


def main():
    rng = np.random.RandomState(42)

    # 1. Linearly separable dataset
    X_lin, y_lin = make_blobs(n_samples=200, centers=2, cluster_std=1.1, random_state=42)

    # 2. Non-linearly separable circular dataset
    X_cir, y_cir = make_circles(n_samples=200, noise=0.06, factor=0.45, random_state=42)

    # 3. Non-linearly separable XOR dataset
    X_xor = rng.randn(200, 2)
    y_xor = np.logical_xor(X_xor[:, 0] > 0, X_xor[:, 1] > 0).astype(int)

    datasets = [
        ("Linearly Separable (Blobs)", X_lin, y_lin),
        ("Non-Linear (Circles)", X_cir, y_cir),
        ("Non-Linear (XOR)", X_xor, y_xor),
    ]

    print("=== Experiment 16: Linear Separability Demonstration ===")
    print(f"{'Dataset':30s} | {'Linear SVM':>10s} | {'Perceptron':>10s} | {'RBF SVM':>10s}")
    print("-" * 70)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for col, (name, X, y) in enumerate(datasets):
        p = Perceptron(max_iter=1000, random_state=42).fit(X, y)
        svm_lin = SVC(kernel="linear", C=10.0, random_state=42).fit(X, y)
        svm_rbf = SVC(kernel="rbf", C=10.0, random_state=42).fit(X, y)

        print(f"{name:30s} | {accuracy_score(y, svm_lin.predict(X)):10.4f} | "
              f"{accuracy_score(y, p.predict(X)):10.4f} | "
              f"{accuracy_score(y, svm_rbf.predict(X)):10.4f}")

        plot_boundary(axes[0, col], svm_lin, X, y, f"{name} — Linear SVM")
        plot_boundary(axes[1, col], svm_rbf, X, y, f"{name} — RBF SVM")

    print("\nConclusion: Linear classifiers achieve ~100% on linearly separable blobs,")
    print("fail on Circles & XOR (~50%), whereas kernel/nonlinear models separate them cleanly.")

    plt.suptitle("Experiment 16: Linear vs Non-Linear Separability", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
