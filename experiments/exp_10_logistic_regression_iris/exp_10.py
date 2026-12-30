"""
Experiment 10: Implement Logistic Regression using the Iris dataset and
evaluate its classification performance.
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
from sklearn.linear_model import LogisticRegression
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

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Experiment 10: Logistic Regression on Iris Dataset ===")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nCoefficients (rows=classes, cols=features):")
    print(np.round(clf.coef_, 4))
    print("\nIntercepts:", np.round(clf.intercept_, 4))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    X2 = StandardScaler().fit_transform(iris.data[:, 2:4])
    clf2 = LogisticRegression(max_iter=1000, random_state=42).fit(X2, y)
    xx, yy = np.meshgrid(
        np.linspace(X2[:, 0].min() - 0.6, X2[:, 0].max() + 0.6, 200),
        np.linspace(X2[:, 1].min() - 0.6, X2[:, 1].max() + 0.6, 200),
    )
    Z = clf2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    axes[1].contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
    axes[1].scatter(X2[:, 0], X2[:, 1], c=y, cmap="coolwarm", edgecolor="k", s=28)
    axes[1].set_title("Decision Regions (Petal Features)")
    axes[1].set_xlabel("Petal Length (std)")
    axes[1].set_ylabel("Petal Width (std)")

    plt.suptitle("Experiment 10: Logistic Regression on Iris Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
