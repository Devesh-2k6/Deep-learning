"""
Experiment 2: Implement a binary (two-class) confusion matrix using Python
and evaluate the classification performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def binary_confusion_matrix(y_true, y_pred):
    """Compute TP, TN, FP, FN for binary labels {0, 1}."""
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return np.array([[tn, fp], [fn, tp]]), (tn, fp, fn, tp)


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target
    names = data.target_names  # ['malignant', 'benign']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)
    y_prob = clf.predict_proba(X_test_s)[:, 1]

    cm, (tn, fp, fn, tp) = binary_confusion_matrix(y_test, y_pred)

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    error_rate = 1.0 - accuracy
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)  # Sensitivity / TPR
    specificity = tn / (tn + fp)  # TNR
    f1 = 2 * precision * recall / (precision + recall)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    print("=== Experiment 2: Binary Confusion Matrix ===")
    print(f"Dataset: Breast Cancer Wisconsin ({len(X)} samples, {X.shape[1]} features)")
    print(f"Classes: 0 = {names[0]}, 1 = {names[1]}")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print("\nBinary Confusion Matrix [[TN, FP], [FN, TP]]:")
    print(cm)
    print(f"\nTN = {tn}, FP = {fp}, FN = {fn}, TP = {tp}")
    print(f"Accuracy    : {accuracy:.4f}")
    print(f"Error Rate  : {error_rate:.4f}")
    print(f"Precision   : {precision:.4f}")
    print(f"Recall (TPR): {recall:.4f}")
    print(f"Specificity : {specificity:.4f}")
    print(f"F1-Score    : {f1:.4f}")
    print(f"ROC-AUC     : {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [[f"TN\n{tn}", f"FP\n{fp}"], [f"FN\n{fn}", f"TP\n{tp}"]]
    sns.heatmap(cm, annot=labels, fmt="", cmap="RdPu",
                xticklabels=names, yticklabels=names, ax=axes[0], annot_kws={"size": 12})
    axes[0].set_title("Binary Confusion Matrix")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("Actual Label")

    axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    axes[1].plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--", label="Random")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("ROC Curve")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 2: Binary Confusion Matrix & ROC (Breast Cancer)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
