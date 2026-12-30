"""
Experiment 6: Implement the K-Nearest Neighbours (KNN) algorithm using the
Wine dataset and evaluate its classification performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    names = wine.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    k_values = list(range(1, 21))
    scores = []
    for k in k_values:
        clf = KNeighborsClassifier(n_neighbors=k)
        clf.fit(X_train_s, y_train)
        scores.append(accuracy_score(y_test, clf.predict(X_test_s)))

    best_k = k_values[int(np.argmax(scores))]
    best_knn = KNeighborsClassifier(n_neighbors=best_k)
    best_knn.fit(X_train_s, y_train)
    y_pred = best_knn.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Experiment 6: KNN on Wine Dataset ===")
    print(f"Samples: {len(X)}, Features: {X.shape[1]}, Classes: {len(names)}")
    print(f"Best K: {best_k} (Test Accuracy = {max(scores):.4f})")
    print("\nAccuracy across K values:")
    for k, s in zip(k_values, scores):
        print(f"  K={k:2d}: {s:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(k_values, scores, "o-", color="royalblue")
    axes[0].axvline(best_k, color="red", linestyle="--", label=f"Best K={best_k}")
    axes[0].set_xlabel("Number of Neighbours (K)")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].set_title("KNN Accuracy vs K (Wine)")
    axes[0].set_xticks(k_values[::2])
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (K={best_k})")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("Actual Label")

    plt.suptitle("Experiment 6: K-Nearest Neighbours on Wine Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
