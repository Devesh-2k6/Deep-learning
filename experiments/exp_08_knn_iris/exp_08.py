"""
Experiment 8: Implement the K-Nearest Neighbours (KNN) algorithm using the
Iris dataset and evaluate its classification performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    k_values = list(range(1, 16))
    accs = []
    for k in k_values:
        m = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)
        accs.append(accuracy_score(y_test, m.predict(X_test_s)))

    best_k = 5
    knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train_s, y_train)
    y_pred = knn.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Experiment 8: KNN on Iris Dataset ===")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Using K={best_k} -> Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nAccuracy vs K:")
    for k, a in zip(k_values, accs):
        print(f"  K={k:2d}: {a:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    # 2D decision boundary using petal length & petal width
    X2 = iris.data[:, 2:4]
    X2_s = StandardScaler().fit_transform(X2)
    knn2 = KNeighborsClassifier(n_neighbors=best_k).fit(X2_s, y)
    xx, yy = np.meshgrid(
        np.linspace(X2_s[:, 0].min() - 0.6, X2_s[:, 0].max() + 0.6, 200),
        np.linspace(X2_s[:, 1].min() - 0.6, X2_s[:, 1].max() + 0.6, 200),
    )
    Z = knn2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(k_values, accs, "o-", color="teal")
    axes[0].set_title("Accuracy vs K")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].grid(alpha=0.3)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (K={best_k})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    axes[2].contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    sc = axes[2].scatter(X2_s[:, 0], X2_s[:, 1], c=y, cmap="viridis", edgecolor="k", s=28)
    axes[2].set_title("Decision Boundary (Petal Features)")
    axes[2].set_xlabel("Petal Length (std)")
    axes[2].set_ylabel("Petal Width (std)")

    plt.suptitle("Experiment 8: KNN Classifier on Iris Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
