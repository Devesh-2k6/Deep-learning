"""
Experiment 13: Implement the Support Vector Machine (SVM) algorithm using
the Iris dataset and evaluate its classification performance.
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
from sklearn.svm import SVC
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

    print("=== Experiment 13: SVM on Iris Dataset ===")
    print("Kernel Comparison:")
    models = {}
    for kernel in ["linear", "rbf", "poly"]:
        svm = SVC(kernel=kernel, C=1.0, random_state=42)
        svm.fit(X_train_s, y_train)
        acc = accuracy_score(y_test, svm.predict(X_test_s))
        models[kernel] = svm
        print(f"  kernel={kernel:6s} | Support Vectors={sum(svm.n_support_):3d} | Test Acc={acc:.4f}")

    best = models["rbf"]
    y_pred = best.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)
    print("\nDetailed Report (RBF Kernel):")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    # Decision boundaries using petal features
    X2 = StandardScaler().fit_transform(iris.data[:, 2:4])
    xx, yy = np.meshgrid(
        np.linspace(X2[:, 0].min() - 0.6, X2[:, 0].max() + 0.6, 200),
        np.linspace(X2[:, 1].min() - 0.6, X2[:, 1].max() + 0.6, 200),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, kernel in zip(axes, ["linear", "rbf", "poly"]):
        m2 = SVC(kernel=kernel, C=1.0, random_state=42).fit(X2, y)
        Z = m2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap="Set1")
        ax.scatter(X2[:, 0], X2[:, 1], c=y, cmap="Set1", edgecolor="k", s=26)
        ax.scatter(m2.support_vectors_[:, 0], m2.support_vectors_[:, 1],
                   s=85, facecolors="none", edgecolors="black", linewidths=0.9, label="SV")
        ax.set_title(f"SVM ({kernel} kernel)")
        ax.set_xlabel("Petal Length (std)")
        ax.set_ylabel("Petal Width (std)")
        ax.legend(fontsize=8)

    plt.suptitle("Experiment 13: SVM Kernel Comparison on Iris Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
