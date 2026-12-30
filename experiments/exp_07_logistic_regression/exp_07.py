"""
Experiment 7: Implement Logistic Regression using a suitable dataset in Python
and analyse its classification performance.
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
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    data = load_breast_cancer()
    X, y = data.data, data.target
    names = data.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    y_prob = model.predict_proba(X_test_s)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("=== Experiment 7: Logistic Regression (Breast Cancer) ===")
    print(f"Samples: {len(X)}, Features: {X.shape[1]}, Classes: {list(names)}")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision : {precision_score(y_test, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
    print(f"F1-Score  : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nTop 8 Most Influential Features (|coefficient|):")
    coefs = model.coef_[0]
    top_idx = np.argsort(np.abs(coefs))[::-1][:8]
    for idx in top_idx:
        print(f"  {data.feature_names[idx]:28s}: {coefs[idx]:+.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=names, yticklabels=names, ax=axes[0])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")

    axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.2)
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("FPR")
    axes[1].set_ylabel("TPR")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    top_names = [data.feature_names[i] for i in top_idx[::-1]]
    top_vals = [coefs[i] for i in top_idx[::-1]]
    colors = ["tab:blue" if v > 0 else "tab:red" for v in top_vals]
    axes[2].barh(top_names, top_vals, color=colors)
    axes[2].set_title("Top Feature Coefficients")
    axes[2].set_xlabel("Weight")
    axes[2].grid(alpha=0.3, axis="x")

    plt.suptitle("Experiment 7: Logistic Regression Performance Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
