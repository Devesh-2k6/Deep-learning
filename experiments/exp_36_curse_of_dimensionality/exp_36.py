"""
Experiment 36: Implement a neural network to analyse the effect of the curse
of dimensionality using high-dimensional datasets.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    dims = [5, 20, 50, 150, 400, 800]
    n_samples = 220  # Fixed sample size exposes the curse of dimensionality

    tr_accs, te_accs, gaps, dist_ratios = [], [], [], []
    print("=== Experiment 36: Curse of Dimensionality in Neural Networks ===")
    print(f"Fixed samples: {n_samples} | Informative features: 5 | Remaining features: noise\n")
    print(f"{'Dim (d)':>8s} | {'Train Acc':>10s} | {'Test Acc':>9s} | {'Gap':>7s} | {'d_max/d_min':>11s}")
    print("-" * 58)

    for d in dims:
        X, y = make_classification(
            n_samples=n_samples, n_features=d, n_informative=5,
            n_redundant=0, n_clusters_per_class=2, random_state=42
        )
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, random_state=42, stratify=y)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)

        # Pairwise distance concentration metric
        dists = pdist(X_tr[:60], metric="euclidean")
        ratio = dists.max() / (dists.min() + 1e-12)
        dist_ratios.append(ratio)

        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        mlp.fit(X_tr, y_tr)
        tr_a = accuracy_score(y_tr, mlp.predict(X_tr))
        te_a = accuracy_score(y_te, mlp.predict(X_te))
        tr_accs.append(tr_a)
        te_accs.append(te_a)
        gaps.append(tr_a - te_a)
        print(f"{d:8d} | {tr_a:10.4f} | {te_a:9.4f} | {tr_a - te_a:7.4f} | {ratio:11.4f}")

    print("\nObservation: As dimension d grows with fixed sample size,")
    print("  1) Pairwise distances concentrate (d_max/d_min approaches 1.0).")
    print("  2) The MLP memorizes training noise (Train Acc -> 1.0) while Test Acc drops sharply.")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(dims, tr_accs, "o-", lw=2, label="Train Accuracy")
    axes[0].plot(dims, te_accs, "s-", lw=2, label="Test Accuracy")
    axes[0].fill_between(dims, te_accs, tr_accs, color="salmon", alpha=0.25, label="Overfitting Gap")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Number of Features (d, log scale)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("NN Accuracy vs Dimensionality")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(dims, dist_ratios, "D-", color="purple", lw=2)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Number of Features (d, log scale)")
    axes[1].set_ylabel("Max / Min Pairwise Distance Ratio")
    axes[1].set_title("Distance Concentration Effect")
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 36: Curse of Dimensionality Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
