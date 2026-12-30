"""
Experiment 3: Analyse the performance of a multiclass classification model
using a suitable dataset and confusion matrix with Python.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    precision_score, recall_score, f1_score
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    clf = SVC(kernel="rbf", C=5.0, random_state=42)
    clf.fit(X_train_s, y_train)
    y_pred = clf.predict(X_test_s)

    cm = confusion_matrix(y_test, y_pred)
    print("=== Experiment 3: Multiclass Classification & Confusion Matrix ===")
    print(f"Dataset: Handwritten Digits (10 classes, {X.shape[0]} samples, {X.shape[1]} features)")
    print(f"Model: RBF SVM (C=5.0)")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"\nAccuracy          : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision (macro) : {precision_score(y_test, y_pred, average='macro'):.4f}")
    print(f"Recall (macro)    : {recall_score(y_test, y_pred, average='macro'):.4f}")
    print(f"F1-Score (macro)  : {f1_score(y_test, y_pred, average='macro'):.4f}")
    print(f"F1-Score (micro)  : {f1_score(y_test, y_pred, average='micro'):.4f}")
    print(f"F1-Score (weight) : {f1_score(y_test, y_pred, average='weighted'):.4f}")
    print("\nConfusion Matrix (10x10):")
    print(cm)
    print("\nMost confused pairs (Actual -> Predicted: count):")
    pairs = []
    for i in range(10):
        for j in range(10):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], i, j))
    for cnt, i, j in sorted(pairs, reverse=True)[:5]:
        print(f"  {i} -> {j}: {cnt}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(8.5, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", cbar=True)
    plt.title("Experiment 3: Multiclass Confusion Matrix (Digits, 10 Classes)", fontsize=13)
    plt.xlabel("Predicted Digit")
    plt.ylabel("Actual Digit")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
