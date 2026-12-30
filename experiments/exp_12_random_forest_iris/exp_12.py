"""
Experiment 12: Implement the Random Forest Classifier algorithm using the
Iris dataset and evaluate its classification performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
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

    rf = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    cv_scores = cross_val_score(rf, X, y, cv=5)

    print("=== Experiment 12: Random Forest Classifier on Iris Dataset ===")
    print(f"Estimators: 100 | OOB Score: {rf.oob_score_:.4f}")
    print(f"Train Accuracy : {accuracy_score(y_train, rf.predict(X_train)):.4f}")
    print(f"Test Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"5-Fold CV Mean : {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    print("\nFeature Importances:")
    for fn, imp in zip(fnames, rf.feature_importances_):
        print(f"  {fn:20s}: {imp:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="BuGn",
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    order = np.argsort(rf.feature_importances_)
    axes[1].barh([fnames[i] for i in order], rf.feature_importances_[order], color="forestgreen")
    axes[1].set_title("Feature Importances")
    axes[1].set_xlabel("Mean Decrease in Impurity")
    axes[1].grid(alpha=0.3, axis="x")

    plt.suptitle("Experiment 12: Random Forest on Iris Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
