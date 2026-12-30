"""
Experiment 1: Implement a confusion matrix using Python and demonstrate its
application in evaluating a classification model.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def custom_confusion_matrix(y_true, y_pred, num_classes):
    """Build a confusion matrix from scratch: rows = actual, cols = predicted."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main():
    data = load_wine()
    X, y = data.data, data.target
    class_names = data.target_names
    n_classes = len(class_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    cm_custom = custom_confusion_matrix(y_test, y_pred, n_classes)
    cm_sklearn = confusion_matrix(y_test, y_pred)

    print("=== Experiment 1: Confusion Matrix Implementation ===")
    print("Dataset: Wine (3 classes, 13 features)")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print("\nCustom Confusion Matrix (rows=Actual, cols=Predicted):")
    print(cm_custom)
    print("\nScikit-learn Confusion Matrix:")
    print(cm_sklearn)
    print(f"Matrices Identical: {np.array_equal(cm_custom, cm_sklearn)}")
    print(f"\nOverall Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    print("\nPer-class Metrics derived directly from Confusion Matrix:")
    for i, name in enumerate(class_names):
        tp = cm_custom[i, i]
        fp = cm_custom[:, i].sum() - tp
        fn = cm_custom[i, :].sum() - tp
        tn = cm_custom.sum() - (tp + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        print(f"  {name:10s} | TP={tp:2d} FP={fp:2d} FN={fn:2d} TN={tn:2d} | "
              f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}")

    print("\nClassification Report (sklearn):")
    print(classification_report(y_test, y_pred, target_names=class_names))

    # Plot raw and normalized confusion matrices
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.heatmap(cm_custom, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=axes[0])
    axes[0].set_title("Confusion Matrix (Counts)")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("Actual Label")

    cm_norm = cm_custom.astype(float) / cm_custom.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
                xticklabels=class_names, yticklabels=class_names, ax=axes[1])
    axes[1].set_title("Confusion Matrix (Row-Normalized)")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("Actual Label")

    plt.suptitle("Experiment 1: Confusion Matrix on Wine Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
