"""
Experiment 11: Implement the Decision Tree Classifier algorithm using the
Iris dataset and analyse its classification performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    names = iris.target_names
    fnames = iris.feature_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    dt = DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=42)
    dt.fit(X_train, y_train)
    y_pred = dt.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Experiment 11: Decision Tree Classifier on Iris Dataset ===")
    print(f"Criterion: gini | Max depth: 4 | Actual depth: {dt.get_depth()} | Leaves: {dt.get_n_leaves()}")
    print(f"Train Accuracy: {accuracy_score(y_train, dt.predict(X_train)):.4f}")
    print(f"Test Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print("\nFeature Importances:")
    for fn, imp in zip(fnames, dt.feature_importances_):
        print(f"  {fn:20s}: {imp:.4f}")
    print("\nDecision Tree Rules:")
    print(export_text(dt, feature_names=fnames))
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.8, 1]})
    plot_tree(dt, feature_names=fnames, class_names=list(names),
              filled=True, rounded=True, fontsize=8, ax=axes[0])
    axes[0].set_title("Decision Tree Structure (Iris)")

    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn",
                xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title("Confusion Matrix")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.suptitle("Experiment 11: Decision Tree on Iris Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
