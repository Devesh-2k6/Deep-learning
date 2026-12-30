"""
Experiment 9: Implement the Naive Bayes classification algorithm using the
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
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    gnb = GaussianNB()
    gnb.fit(X_train, y_train)
    y_pred = gnb.predict(X_test)
    probs = gnb.predict_proba(X_test)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Experiment 9: Gaussian Naive Bayes on Iris Dataset ===")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Class priors: {np.round(gnb.class_prior_, 4)}")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nLearned Class Feature Means (theta_):")
    for i, name in enumerate(names):
        print(f"  {name:10s}: {np.round(gnb.theta_[i], 3)}")
    print("\nSample Predicted Probabilities (first 5 test points):")
    for i in range(5):
        print(f"  True={names[y_test[i]]:10s} | Pred={names[y_pred[i]]:10s} | Probs={np.round(probs[i], 4)}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    X2 = iris.data[:, 2:4]
    gnb2 = GaussianNB().fit(X2, y)
    xx, yy = np.meshgrid(
        np.linspace(X2[:, 0].min() - 0.5, X2[:, 0].max() + 0.5, 200),
        np.linspace(X2[:, 1].min() - 0.5, X2[:, 1].max() + 0.5, 200),
    )
    Z = gnb2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    axes[1].contourf(xx, yy, Z, alpha=0.3, cmap="plasma")
    axes[1].scatter(X2[:, 0], X2[:, 1], c=y, cmap="plasma", edgecolor="k", s=28)
    axes[1].set_title("Decision Boundary (Petal Features)")
    axes[1].set_xlabel("Petal Length (cm)")
    axes[1].set_ylabel("Petal Width (cm)")

    plt.suptitle("Experiment 9: Gaussian Naive Bayes on Iris Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
