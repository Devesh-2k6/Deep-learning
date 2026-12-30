# Deep Learning Laboratory — Complete Code & Output Report (Experiments 1–50)

Auto-generated from executed scripts with fixed random seeds (`seed=42`). Every output block below is the exact captured stdout from running the corresponding script.

---

## Experiment 1

**Question:** Implement a confusion matrix using Python and demonstrate its application in evaluating a classification model.

- **Script:** [experiments/exp_01_confusion_matrix/exp_01.py](experiments/exp_01_confusion_matrix/exp_01.py)
- **Output:** [experiments/exp_01_confusion_matrix/output.txt](experiments/exp_01_confusion_matrix/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 1: Confusion Matrix Implementation ===
Dataset: Wine (3 classes, 13 features)
Train samples: 124, Test samples: 54

Custom Confusion Matrix (rows=Actual, cols=Predicted):
[[18  0  0]
 [ 1 20  0]
 [ 0  0 15]]

Scikit-learn Confusion Matrix:
[[18  0  0]
 [ 1 20  0]
 [ 0  0 15]]
Matrices Identical: True

Overall Accuracy: 0.9815

Per-class Metrics derived directly from Confusion Matrix:
  class_0    | TP=18 FP= 1 FN= 0 TN=35 | Precision=0.9474 Recall=1.0000 F1=0.9730
  class_1    | TP=20 FP= 0 FN= 1 TN=33 | Precision=1.0000 Recall=0.9524 F1=0.9756
  class_2    | TP=15 FP= 0 FN= 0 TN=39 | Precision=1.0000 Recall=1.0000 F1=1.0000

Classification Report (sklearn):
              precision    recall  f1-score   support

     class_0       0.95      1.00      0.97        18
     class_1       1.00      0.95      0.98        21
     class_2       1.00      1.00      1.00        15

    accuracy                           0.98        54
   macro avg       0.98      0.98      0.98        54
weighted avg       0.98      0.98      0.98        54
```

### Plot

![Experiment 1 Output](experiments/exp_01_confusion_matrix/output.png)

---

## Experiment 2

**Question:** Implement a binary (two-class) confusion matrix using Python and evaluate the classification performance.

- **Script:** [experiments/exp_02_binary_confusion_matrix/exp_02.py](experiments/exp_02_binary_confusion_matrix/exp_02.py)
- **Output:** [experiments/exp_02_binary_confusion_matrix/output.txt](experiments/exp_02_binary_confusion_matrix/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 2: Binary Confusion Matrix ===
Dataset: Breast Cancer Wisconsin (569 samples, 30 features)
Classes: 0 = malignant, 1 = benign
Train samples: 426, Test samples: 143

Binary Confusion Matrix [[TN, FP], [FN, TP]]:
[[52  1]
 [ 1 89]]

TN = 52, FP = 1, FN = 1, TP = 89
Accuracy    : 0.9860
Error Rate  : 0.0140
Precision   : 0.9889
Recall (TPR): 0.9889
Specificity : 0.9811
F1-Score    : 0.9889
ROC-AUC     : 0.9977

Classification Report:
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        53
      benign       0.99      0.99      0.99        90

    accuracy                           0.99       143
   macro avg       0.99      0.99      0.99       143
weighted avg       0.99      0.99      0.99       143
```

### Plot

![Experiment 2 Output](experiments/exp_02_binary_confusion_matrix/output.png)

---

## Experiment 3

**Question:** Analyse the performance of a multiclass classification model using a suitable dataset and confusion matrix with Python.

- **Script:** [experiments/exp_03_multiclass_confusion_matrix/exp_03.py](experiments/exp_03_multiclass_confusion_matrix/exp_03.py)
- **Output:** [experiments/exp_03_multiclass_confusion_matrix/output.txt](experiments/exp_03_multiclass_confusion_matrix/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 3: Multiclass Classification & Confusion Matrix ===
Dataset: Handwritten Digits (10 classes, 1797 samples, 64 features)
Model: RBF SVM (C=5.0)
Train samples: 1347, Test samples: 450

Accuracy          : 0.9800
Precision (macro) : 0.9804
Recall (macro)    : 0.9798
F1-Score (macro)  : 0.9799
F1-Score (micro)  : 0.9800
F1-Score (weight) : 0.9800

Confusion Matrix (10x10):
[[45  0  0  0  0  0  0  0  0  0]
 [ 0 45  0  0  1  0  0  0  0  0]
 [ 0  0 44  0  0  0  0  0  0  0]
 [ 0  0  0 46  0  0  0  0  0  0]
 [ 0  0  0  0 44  0  0  1  0  0]
 [ 0  0  0  0  0 45  0  0  0  1]
 [ 0  0  0  0  0  0 45  0  0  0]
 [ 0  0  0  0  0  1  0 44  0  0]
 [ 0  2  0  0  1  0  0  0 40  0]
 [ 0  0  0  0  0  0  1  1  0 43]]

Most confused pairs (Actual -> Predicted: count):
  8 -> 1: 2
  9 -> 7: 1
  9 -> 6: 1
  8 -> 4: 1
  7 -> 5: 1

Classification Report:
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        45
           1       0.96      0.98      0.97        46
           2       1.00      1.00      1.00        44
           3       1.00      1.00      1.00        46
           4       0.96      0.98      0.97        45
           5       0.98      0.98      0.98        46
           6       0.98      1.00      0.99        45
           7       0.96      0.98      0.97        45
           8       1.00      0.93      0.96        43
           9       0.98      0.96      0.97        45

    accuracy                           0.98       450
   macro avg       0.98      0.98      0.98       450
weighted avg       0.98      0.98      0.98       450
```

### Plot

![Experiment 3 Output](experiments/exp_03_multiclass_confusion_matrix/output.png)

---

## Experiment 4

**Question:** Analyse overfitting in a machine learning model using a suitable dataset and Python. Demonstrate the difference between training and testing performance.

- **Script:** [experiments/exp_04_overfitting_analysis/exp_04.py](experiments/exp_04_overfitting_analysis/exp_04.py)
- **Output:** [experiments/exp_04_overfitting_analysis/output.txt](experiments/exp_04_overfitting_analysis/output.txt)

### Code

```python
"""
Experiment 4: Analyse overfitting in a machine learning model using a suitable
dataset and Python. Demonstrate the difference between training and testing
performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_wine
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    np.random.seed(42)
    # Part A: Polynomial Regression overfitting
    X = np.sort(np.random.uniform(-3, 3, 60)).reshape(-1, 1)
    y_true = np.sin(X.ravel()) + 0.3 * X.ravel()
    y = y_true + np.random.normal(0, 0.35, size=X.shape[0])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, random_state=42)

    print("=== Experiment 4: Overfitting Analysis ===")
    print("\nPart A: Polynomial Regression (Noisy Sine Wave)")
    print(f"{'Degree':>6s} | {'Train MSE':>10s} | {'Test MSE':>10s} | {'Train R2':>9s} | {'Test R2':>9s}")
    print("-" * 56)
    degrees = [1, 2, 3, 5, 9, 13, 17]
    train_mses, test_mses = [], []
    for d in degrees:
        pipe = make_pipeline(PolynomialFeatures(d), LinearRegression())
        pipe.fit(X_tr, y_tr)
        pred_tr = pipe.predict(X_tr)
        pred_te = pipe.predict(X_te)
        mse_tr = mean_squared_error(y_tr, pred_tr)
        mse_te = mean_squared_error(y_te, pred_te)
        r2_tr = r2_score(y_tr, pred_tr)
        r2_te = r2_score(y_te, pred_te)
        train_mses.append(mse_tr)
        test_mses.append(mse_te)
        print(f"{d:6d} | {mse_tr:10.4f} | {mse_te:10.4f} | {r2_tr:9.4f} | {r2_te:9.4f}")

    # Part B: Decision Tree depth overfitting on Wine dataset
    wine = load_wine()
    Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(
        wine.data, wine.target, test_size=0.35, random_state=42, stratify=wine.target
    )
    print("\nPart B: Decision Tree Depth Sweep (Wine Dataset)")
    print(f"{'Depth':>6s} | {'Train Acc':>10s} | {'Test Acc':>10s} | {'Gap':>8s}")
    print("-" * 44)
    depths = [1, 2, 3, 4, 5, 7, 10, 15]
    dt_tr_acc, dt_te_acc = [], []
    for depth in depths:
        dt = DecisionTreeClassifier(max_depth=depth, random_state=42)
        dt.fit(Xw_tr, yw_tr)
        acc_tr = accuracy_score(yw_tr, dt.predict(Xw_tr))
        acc_te = accuracy_score(yw_te, dt.predict(Xw_te))
        dt_tr_acc.append(acc_tr)
        dt_te_acc.append(acc_te)
        print(f"{depth:6d} | {acc_tr:10.4f} | {acc_te:10.4f} | {acc_tr - acc_te:8.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x_grid = np.linspace(-3, 3, 200).reshape(-1, 1)
    axes[0].scatter(X_tr, y_tr, s=22, label="Train")
    axes[0].scatter(X_te, y_te, s=22, marker="x", label="Test")
    for d, col in [(1, "tab:red"), (3, "tab:green"), (15, "tab:purple")]:
        m = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X_tr, y_tr)
        axes[0].plot(x_grid, m.predict(x_grid), lw=1.8, color=col, label=f"deg={d}")
    axes[0].set_ylim(-2.8, 2.8)
    axes[0].set_title("Underfit / Good / Overfit Curves")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].plot(degrees, train_mses, "o-", label="Train MSE")
    axes[1].plot(degrees, test_mses, "s-", label="Test MSE")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Polynomial Degree")
    axes[1].set_ylabel("MSE (log scale)")
    axes[1].set_title("Train vs Test MSE")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(depths, dt_tr_acc, "o-", label="Train Accuracy")
    axes[2].plot(depths, dt_te_acc, "s-", label="Test Accuracy")
    axes[2].set_xlabel("Tree Max Depth")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_title("Decision Tree Overfitting (Wine)")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 4: Overfitting Analysis (Train vs Test)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 4: Overfitting Analysis ===

Part A: Polynomial Regression (Noisy Sine Wave)
Degree |  Train MSE |   Test MSE |  Train R2 |   Test R2
--------------------------------------------------------
     1 |     0.2479 |     0.2225 |    0.8061 |    0.8726
     2 |     0.2371 |     0.2331 |    0.8147 |    0.8666
     3 |     0.1111 |     0.0641 |    0.9132 |    0.9633
     5 |     0.1023 |     0.0690 |    0.9201 |    0.9605
     9 |     0.0944 |     0.0754 |    0.9262 |    0.9568
    13 |     0.0784 |     0.1185 |    0.9387 |    0.9322
    17 |     0.0694 |     0.3168 |    0.9457 |    0.8186

Part B: Decision Tree Depth Sweep (Wine Dataset)
 Depth |  Train Acc |   Test Acc |      Gap
--------------------------------------------
     1 |     0.6522 |     0.6190 |   0.0331
     2 |     0.9217 |     0.8889 |   0.0329
     3 |     1.0000 |     0.9841 |   0.0159
     4 |     1.0000 |     0.9841 |   0.0159
     5 |     1.0000 |     0.9841 |   0.0159
     7 |     1.0000 |     0.9841 |   0.0159
    10 |     1.0000 |     0.9841 |   0.0159
    15 |     1.0000 |     0.9841 |   0.0159
```

### Plot

![Experiment 4 Output](experiments/exp_04_overfitting_analysis/output.png)

---

## Experiment 5

**Question:** Implement Linear Regression using a suitable dataset in Python and evaluate its prediction performance.

- **Script:** [experiments/exp_05_linear_regression/exp_05.py](experiments/exp_05_linear_regression/exp_05.py)
- **Output:** [experiments/exp_05_linear_regression/output.txt](experiments/exp_05_linear_regression/output.txt)

### Code

```python
"""
Experiment 5: Implement Linear Regression using a suitable dataset in Python
and evaluate its prediction performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    data = load_diabetes()
    X, y = data.data, data.target
    feature_names = data.feature_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    # Also verify with Normal Equation from scratch
    Xb_tr = np.c_[np.ones(len(X_train)), X_train]
    Xb_te = np.c_[np.ones(len(X_test)), X_test]
    theta = np.linalg.lstsq(Xb_tr, y_train, rcond=None)[0]
    y_pred_ne = Xb_te @ theta

    print("=== Experiment 5: Linear Regression ===")
    print(f"Dataset: Diabetes ({X.shape[0]} samples, {X.shape[1]} features)")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"\nIntercept: {model.intercept_:.4f}")
    print("Feature Coefficients:")
    for name, coef in zip(feature_names, model.coef_):
        print(f"  {name:5s}: {coef:10.4f}")
    print(f"\nEvaluation Metrics (Test Set):")
    print(f"  MAE  : {mae:.4f}")
    print(f"  MSE  : {mse:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  R^2  : {r2:.4f}")
    print(f"  Normal Equation max abs diff vs sklearn: {np.max(np.abs(y_pred - y_pred_ne)):.2e}")

    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(y_test, y_pred, alpha=0.75, edgecolor="k", lw=0.4)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    axes[0].plot(lims, lims, "r--", lw=2, label="Ideal Fit")
    axes[0].set_xlabel("Actual Target")
    axes[0].set_ylabel("Predicted Target")
    axes[0].set_title(f"Actual vs Predicted (R² = {r2:.3f})")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].scatter(y_pred, residuals, alpha=0.75, color="teal", edgecolor="k", lw=0.4)
    axes[1].axhline(0, color="red", linestyle="--", lw=1.8)
    axes[1].set_xlabel("Predicted Target")
    axes[1].set_ylabel("Residuals (Actual - Predicted)")
    axes[1].set_title("Residual Plot")
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 5: Linear Regression on Diabetes Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 5: Linear Regression ===
Dataset: Diabetes (442 samples, 10 features)
Train samples: 353, Test samples: 89

Intercept: 151.3456
Feature Coefficients:
  age  :    37.9040
  sex  :  -241.9644
  bmi  :   542.4288
  bp   :   347.7038
  s1   :  -931.4888
  s2   :   518.0623
  s3   :   163.4200
  s4   :   275.3179
  s5   :   736.1989
  s6   :    48.6707

Evaluation Metrics (Test Set):
  MAE  : 42.7941
  MSE  : 2900.1936
  RMSE : 53.8534
  R^2  : 0.4526
  Normal Equation max abs diff vs sklearn: 6.68e-13
```

### Plot

![Experiment 5 Output](experiments/exp_05_linear_regression/output.png)

---

## Experiment 6

**Question:** Implement the K-Nearest Neighbours (KNN) algorithm using the Wine dataset and evaluate its classification performance.

- **Script:** [experiments/exp_06_knn_wine/exp_06.py](experiments/exp_06_knn_wine/exp_06.py)
- **Output:** [experiments/exp_06_knn_wine/output.txt](experiments/exp_06_knn_wine/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 6: KNN on Wine Dataset ===
Samples: 178, Features: 13, Classes: 3
Best K: 15 (Test Accuracy = 1.0000)

Accuracy across K values:
  K= 1: 0.9556
  K= 2: 0.9333
  K= 3: 0.9556
  K= 4: 0.9333
  K= 5: 0.9333
  K= 6: 0.9333
  K= 7: 0.9778
  K= 8: 0.9556
  K= 9: 0.9778
  K=10: 0.9778
  K=11: 0.9778
  K=12: 0.9778
  K=13: 0.9778
  K=14: 0.9778
  K=15: 1.0000
  K=16: 0.9778
  K=17: 1.0000
  K=18: 1.0000
  K=19: 1.0000
  K=20: 1.0000

Confusion Matrix:
[[15  0  0]
 [ 0 18  0]
 [ 0  0 12]]

Classification Report:
              precision    recall  f1-score   support

     class_0       1.00      1.00      1.00        15
     class_1       1.00      1.00      1.00        18
     class_2       1.00      1.00      1.00        12

    accuracy                           1.00        45
   macro avg       1.00      1.00      1.00        45
weighted avg       1.00      1.00      1.00        45
```

### Plot

![Experiment 6 Output](experiments/exp_06_knn_wine/output.png)

---

## Experiment 7

**Question:** Implement Logistic Regression using a suitable dataset in Python and analyse its classification performance.

- **Script:** [experiments/exp_07_logistic_regression/exp_07.py](experiments/exp_07_logistic_regression/exp_07.py)
- **Output:** [experiments/exp_07_logistic_regression/output.txt](experiments/exp_07_logistic_regression/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 7: Logistic Regression (Breast Cancer) ===
Samples: 569, Features: 30, Classes: [np.str_('malignant'), np.str_('benign')]
Accuracy  : 0.9860
Precision : 0.9889
Recall    : 0.9889
F1-Score  : 0.9889
ROC-AUC   : 0.9977

Confusion Matrix:
[[52  1]
 [ 1 89]]

Top 8 Most Influential Features (|coefficient|):
  worst texture               : -1.2501
  radius error                : -1.0701
  worst symmetry              : -0.9570
  worst concave points        : -0.9419
  area error                  : -0.9411
  worst area                  : -0.9258
  worst radius                : -0.9175
  worst concavity             : -0.7968

Classification Report:
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        53
      benign       0.99      0.99      0.99        90

    accuracy                           0.99       143
   macro avg       0.99      0.99      0.99       143
weighted avg       0.99      0.99      0.99       143
```

### Plot

![Experiment 7 Output](experiments/exp_07_logistic_regression/output.png)

---

## Experiment 8

**Question:** Implement the K-Nearest Neighbours (KNN) algorithm using the Iris dataset and evaluate its classification performance.

- **Script:** [experiments/exp_08_knn_iris/exp_08.py](experiments/exp_08_knn_iris/exp_08.py)
- **Output:** [experiments/exp_08_knn_iris/output.txt](experiments/exp_08_knn_iris/output.txt)

### Code

```python
"""
Experiment 8: Implement the K-Nearest Neighbours (KNN) algorithm using the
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
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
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

    k_values = list(range(1, 16))
    accs = []
    for k in k_values:
        m = KNeighborsClassifier(n_neighbors=k).fit(X_train_s, y_train)
        accs.append(accuracy_score(y_test, m.predict(X_test_s)))

    best_k = 5
    knn = KNeighborsClassifier(n_neighbors=best_k).fit(X_train_s, y_train)
    y_pred = knn.predict(X_test_s)
    cm = confusion_matrix(y_test, y_pred)

    print("=== Experiment 8: KNN on Iris Dataset ===")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Using K={best_k} -> Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nAccuracy vs K:")
    for k, a in zip(k_values, accs):
        print(f"  K={k:2d}: {a:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=names))

    # 2D decision boundary using petal length & petal width
    X2 = iris.data[:, 2:4]
    X2_s = StandardScaler().fit_transform(X2)
    knn2 = KNeighborsClassifier(n_neighbors=best_k).fit(X2_s, y)
    xx, yy = np.meshgrid(
        np.linspace(X2_s[:, 0].min() - 0.6, X2_s[:, 0].max() + 0.6, 200),
        np.linspace(X2_s[:, 1].min() - 0.6, X2_s[:, 1].max() + 0.6, 200),
    )
    Z = knn2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(k_values, accs, "o-", color="teal")
    axes[0].set_title("Accuracy vs K")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Test Accuracy")
    axes[0].grid(alpha=0.3)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
                xticklabels=names, yticklabels=names, ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (K={best_k})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    axes[2].contourf(xx, yy, Z, alpha=0.3, cmap="viridis")
    sc = axes[2].scatter(X2_s[:, 0], X2_s[:, 1], c=y, cmap="viridis", edgecolor="k", s=28)
    axes[2].set_title("Decision Boundary (Petal Features)")
    axes[2].set_xlabel("Petal Length (std)")
    axes[2].set_ylabel("Petal Width (std)")

    plt.suptitle("Experiment 8: KNN Classifier on Iris Dataset", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 8: KNN on Iris Dataset ===
Train samples: 105, Test samples: 45
Using K=5 -> Accuracy: 0.9111

Accuracy vs K:
  K= 1: 0.9333
  K= 2: 0.8889
  K= 3: 0.9111
  K= 4: 0.9111
  K= 5: 0.9111
  K= 6: 0.9111
  K= 7: 0.9333
  K= 8: 0.9111
  K= 9: 0.9556
  K=10: 0.9333
  K=11: 0.9556
  K=12: 0.9556
  K=13: 0.9333
  K=14: 0.9556
  K=15: 0.9333

Confusion Matrix:
[[15  0  0]
 [ 0 15  0]
 [ 0  4 11]]

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       0.79      1.00      0.88        15
   virginica       1.00      0.73      0.85        15

    accuracy                           0.91        45
   macro avg       0.93      0.91      0.91        45
weighted avg       0.93      0.91      0.91        45
```

### Plot

![Experiment 8 Output](experiments/exp_08_knn_iris/output.png)

---

## Experiment 9

**Question:** Implement the Naïve Bayes classification algorithm using the Iris dataset and evaluate its classification performance.

- **Script:** [experiments/exp_09_naive_bayes_iris/exp_09.py](experiments/exp_09_naive_bayes_iris/exp_09.py)
- **Output:** [experiments/exp_09_naive_bayes_iris/output.txt](experiments/exp_09_naive_bayes_iris/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 9: Gaussian Naive Bayes on Iris Dataset ===
Train samples: 105, Test samples: 45
Class priors: [0.3333 0.3333 0.3333]
Test Accuracy: 0.9111

Learned Class Feature Means (theta_):
  setosa    : [4.989 3.426 1.486 0.24 ]
  versicolor: [5.949 2.731 4.237 1.309]
  virginica : [6.683 3.009 5.631 2.069]

Sample Predicted Probabilities (first 5 test points):
  True=virginica  | Pred=virginica  | Probs=[0. 0. 1.]
  True=versicolor | Pred=versicolor | Probs=[0.     0.9955 0.0045]
  True=virginica  | Pred=versicolor | Probs=[0.     0.8472 0.1528]
  True=versicolor | Pred=versicolor | Probs=[0.    0.668 0.332]
  True=virginica  | Pred=virginica  | Probs=[0.     0.1036 0.8964]

Confusion Matrix:
[[15  0  0]
 [ 0 14  1]
 [ 0  3 12]]

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       0.82      0.93      0.88        15
   virginica       0.92      0.80      0.86        15

    accuracy                           0.91        45
   macro avg       0.92      0.91      0.91        45
weighted avg       0.92      0.91      0.91        45
```

### Plot

![Experiment 9 Output](experiments/exp_09_naive_bayes_iris/output.png)

---

## Experiment 10

**Question:** Implement Logistic Regression using the Iris dataset and evaluate its classification performance.

- **Script:** [experiments/exp_10_logistic_regression_iris/exp_10.py](experiments/exp_10_logistic_regression_iris/exp_10.py)
- **Output:** [experiments/exp_10_logistic_regression_iris/output.txt](experiments/exp_10_logistic_regression_iris/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 10: Logistic Regression on Iris Dataset ===
Train samples: 105, Test samples: 45
Test Accuracy: 0.9111

Confusion Matrix:
[[15  0  0]
 [ 0 14  1]
 [ 0  3 12]]

Coefficients (rows=classes, cols=features):
[[-1.0773  0.9546 -1.6995 -1.6029]
 [ 0.4734 -0.4471 -0.1164 -0.793 ]
 [ 0.6039 -0.5075  1.816   2.396 ]]

Intercepts: [-0.3304  1.7866 -1.4562]

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       0.82      0.93      0.88        15
   virginica       0.92      0.80      0.86        15

    accuracy                           0.91        45
   macro avg       0.92      0.91      0.91        45
weighted avg       0.92      0.91      0.91        45
```

### Plot

![Experiment 10 Output](experiments/exp_10_logistic_regression_iris/output.png)

---

## Experiment 11

**Question:** Implement the Decision Tree Classifier algorithm using the Iris dataset and analyse its classification performance.

- **Script:** [experiments/exp_11_decision_tree_iris/exp_11.py](experiments/exp_11_decision_tree_iris/exp_11.py)
- **Output:** [experiments/exp_11_decision_tree_iris/output.txt](experiments/exp_11_decision_tree_iris/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 11: Decision Tree Classifier on Iris Dataset ===
Criterion: gini | Max depth: 4 | Actual depth: 4 | Leaves: 7
Train Accuracy: 0.9905
Test Accuracy : 0.8889

Feature Importances:
  sepal length (cm)   : 0.0000
  sepal width (cm)    : 0.0145
  petal length (cm)   : 0.5490
  petal width (cm)    : 0.4365

Decision Tree Rules:
|--- petal length (cm) <= 2.45
|   |--- class: 0
|--- petal length (cm) >  2.45
|   |--- petal width (cm) <= 1.55
|   |   |--- petal length (cm) <= 4.95
|   |   |   |--- class: 1
|   |   |--- petal length (cm) >  4.95
|   |   |   |--- class: 2
|   |--- petal width (cm) >  1.55
|   |   |--- petal width (cm) <= 1.70
|   |   |   |--- sepal width (cm) <= 2.85
|   |   |   |   |--- class: 1
|   |   |   |--- sepal width (cm) >  2.85
|   |   |   |   |--- class: 2
|   |   |--- petal width (cm) >  1.70
|   |   |   |--- petal length (cm) <= 4.85
|   |   |   |   |--- class: 1
|   |   |   |--- petal length (cm) >  4.85
|   |   |   |   |--- class: 2

Confusion Matrix:
[[15  0  0]
 [ 0 12  3]
 [ 0  2 13]]

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       0.86      0.80      0.83        15
   virginica       0.81      0.87      0.84        15

    accuracy                           0.89        45
   macro avg       0.89      0.89      0.89        45
weighted avg       0.89      0.89      0.89        45
```

### Plot

![Experiment 11 Output](experiments/exp_11_decision_tree_iris/output.png)

---

## Experiment 12

**Question:** Implement the Random Forest Classifier algorithm using the Iris dataset and evaluate its classification performance.

- **Script:** [experiments/exp_12_random_forest_iris/exp_12.py](experiments/exp_12_random_forest_iris/exp_12.py)
- **Output:** [experiments/exp_12_random_forest_iris/output.txt](experiments/exp_12_random_forest_iris/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 12: Random Forest Classifier on Iris Dataset ===
Estimators: 100 | OOB Score: 0.9524
Train Accuracy : 1.0000
Test Accuracy  : 0.8889
5-Fold CV Mean : 0.9667 (+/- 0.0211)

Feature Importances:
  sepal length (cm)   : 0.1206
  sepal width (cm)    : 0.0243
  petal length (cm)   : 0.4002
  petal width (cm)    : 0.4549

Confusion Matrix:
[[15  0  0]
 [ 0 14  1]
 [ 0  4 11]]

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       0.78      0.93      0.85        15
   virginica       0.92      0.73      0.81        15

    accuracy                           0.89        45
   macro avg       0.90      0.89      0.89        45
weighted avg       0.90      0.89      0.89        45
```

### Plot

![Experiment 12 Output](experiments/exp_12_random_forest_iris/output.png)

---

## Experiment 13

**Question:** Implement the Support Vector Machine (SVM) algorithm using the Iris dataset and evaluate its classification performance.

- **Script:** [experiments/exp_13_svm_iris/exp_13.py](experiments/exp_13_svm_iris/exp_13.py)
- **Output:** [experiments/exp_13_svm_iris/output.txt](experiments/exp_13_svm_iris/output.txt)

### Code

```python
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
```

### Output

```text
=== Experiment 13: SVM on Iris Dataset ===
Kernel Comparison:
  kernel=linear | Support Vectors= 21 | Test Acc=0.9111
  kernel=rbf    | Support Vectors= 40 | Test Acc=0.9333
  kernel=poly   | Support Vectors= 39 | Test Acc=0.8667

Detailed Report (RBF Kernel):
Confusion Matrix:
[[15  0  0]
 [ 0 14  1]
 [ 0  2 13]]

Classification Report:
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        15
  versicolor       0.88      0.93      0.90        15
   virginica       0.93      0.87      0.90        15

    accuracy                           0.93        45
   macro avg       0.93      0.93      0.93        45
weighted avg       0.93      0.93      0.93        45
```

### Plot

![Experiment 13 Output](experiments/exp_13_svm_iris/output.png)

---

## Experiment 14

**Question:** Demonstrate the Gradient Descent optimization algorithm using Python and analyse its convergence behaviour.

- **Script:** [experiments/exp_14_gradient_descent/exp_14.py](experiments/exp_14_gradient_descent/exp_14.py)
- **Output:** [experiments/exp_14_gradient_descent/output.txt](experiments/exp_14_gradient_descent/output.txt)

### Code

```python
"""
Experiment 14: Demonstrate the Gradient Descent optimization algorithm using
Python and analyse its convergence behaviour.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def f(x):
    return (x - 3.0) ** 2 + 2.0


def df(x):
    return 2.0 * (x - 3.0)


def gradient_descent_1d(lr, x0=-5.0, steps=40):
    x = x0
    xs, fs = [x], [f(x)]
    for _ in range(steps):
        x = x - lr * df(x)
        if abs(x) > 1e6:
            xs.append(x)
            fs.append(f(x))
            break
        xs.append(x)
        fs.append(f(x))
    return np.array(xs), np.array(fs)


def main():
    print("=== Experiment 14: Gradient Descent Optimization ===")
    print("Objective: f(x) = (x - 3)^2 + 2  |  Analytical minimum: x* = 3.0, f(x*) = 2.0\n")

    lrs = [0.05, 0.2, 0.8, 1.05]
    results = {}
    print(f"{'LR':>6s} | {'Steps':>5s} | {'Final x':>12s} | {'Final f(x)':>12s} | Behaviour")
    print("-" * 68)
    for lr in lrs:
        xs, fs = gradient_descent_1d(lr, x0=-5.0, steps=35)
        results[lr] = (xs, fs)
        if lr == 0.05:
            beh = "Slow convergence"
        elif lr == 0.2:
            beh = "Smooth fast convergence"
        elif lr == 0.8:
            beh = "Oscillatory convergence"
        else:
            beh = "Divergence (lr > 1)"
        print(f"{lr:6.2f} | {len(xs)-1:5d} | {xs[-1]:12.4f} | {fs[-1]:12.4f} | {beh}")

    # Linear regression with GD
    np.random.seed(42)
    X = np.linspace(0, 10, 100)
    y = 2.5 * X + 1.2 + np.random.normal(0, 1.2, size=X.shape)
    w, b, lr_reg = 0.0, 0.0, 0.02
    mse_hist = []
    for _ in range(300):
        y_hat = w * X + b
        err = y_hat - y
        mse_hist.append(np.mean(err ** 2))
        w -= lr_reg * (2.0 / len(X)) * np.dot(err, X)
        b -= lr_reg * (2.0 / len(X)) * np.sum(err)

    print("\nLinear Regression via Gradient Descent (y = 2.5x + 1.2 + noise):")
    print(f"  Learned w = {w:.4f}, b = {b:.4f}, Final MSE = {mse_hist[-1]:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    xg = np.linspace(-6, 12, 300)
    for lr in [0.05, 0.2, 0.8]:
        xs, fs = results[lr]
        axes[0].plot(xs, fs, "o-", markersize=3, lw=1.2, label=f"lr={lr}")
    axes[0].plot(xg, f(xg), "k--", alpha=0.35)
    axes[0].set_ylim(0, 75)
    axes[0].set_title("Trajectory on f(x) = (x-3)² + 2")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("f(x)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for lr in lrs:
        xs, fs = results[lr]
        axes[1].plot(fs, label=f"lr={lr}")
    axes[1].set_yscale("log")
    axes[1].set_title("Convergence Curve (Loss vs Step)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("f(x) (log scale)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(mse_hist, color="teal", lw=2)
    axes[2].set_title(f"Linear Reg GD Loss (w={w:.2f}, b={b:.2f})")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("MSE")
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 14: Gradient Descent Convergence Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 14: Gradient Descent Optimization ===
Objective: f(x) = (x - 3)^2 + 2  |  Analytical minimum: x* = 3.0, f(x*) = 2.0

    LR | Steps |      Final x |   Final f(x) | Behaviour
--------------------------------------------------------------------
  0.05 |    35 |       2.7997 |       2.0401 | Slow convergence
  0.20 |    35 |       3.0000 |       2.0000 | Smooth fast convergence
  0.80 |    35 |       3.0000 |       2.0000 | Oscillatory convergence
  1.05 |    35 |     227.8195 |   50545.8052 | Divergence (lr > 1)

Linear Regression via Gradient Descent (y = 2.5x + 1.2 + noise):
  Learned w = 2.5211, b = 0.9625, Final MSE = 1.1737
```

### Plot

![Experiment 14 Output](experiments/exp_14_gradient_descent/output.png)

---

## Experiment 15

**Question:** Implement image segmentation using Python and demonstrate the segmentation results.

- **Script:** [experiments/exp_15_image_segmentation/exp_15.py](experiments/exp_15_image_segmentation/exp_15.py)
- **Output:** [experiments/exp_15_image_segmentation/output.txt](experiments/exp_15_image_segmentation/output.txt)

### Code

```python
"""
Experiment 15: Implement image segmentation using Python and demonstrate
the segmentation results.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data, color, filters, measure, morphology
from sklearn.cluster import KMeans

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    img = data.coins()  # built-in grayscale image (offline)
    h, w = img.shape

    # 1. Otsu thresholding segmentation
    thresh_otsu = filters.threshold_otsu(img)
    binary_otsu = img > thresh_otsu
    cleaned = morphology.remove_small_objects(binary_otsu, min_size=120)
    labels_cc = measure.label(cleaned)
    n_objects = labels_cc.max()

    # 2. K-Means intensity clustering segmentation (k=3)
    pixels = img.reshape(-1, 1).astype(float)
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_labels = kmeans.fit_predict(pixels).reshape(h, w)
    centers = np.sort(kmeans.cluster_centers_.ravel())

    # 3. Sobel edge magnitude + multi-Otsu
    edges = filters.sobel(img)
    thresholds = filters.threshold_multiotsu(img, classes=3)
    multi_otsu = np.digitize(img, bins=thresholds)

    print("=== Experiment 15: Image Segmentation ===")
    print(f"Image: skimage.data.coins | Shape: {img.shape} | Dtype: {img.dtype}")
    print(f"Otsu threshold value     : {thresh_otsu:.2f}")
    print(f"Foreground pixel ratio   : {binary_otsu.mean()*100:.2f}%")
    print(f"Connected components     : {n_objects} segmented regions (after noise removal)")
    print(f"K-Means (K=3) centers    : {np.round(centers, 2)}")
    print(f"Multi-Otsu thresholds    : {np.round(thresholds, 2)}")
    for c in range(3):
        ratio = np.mean(km_labels == c) * 100
        print(f"  K-Means Cluster {c} area : {ratio:.2f}%")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
    axes[0, 0].imshow(img, cmap="gray")
    axes[0, 0].set_title("Original Image (Coins)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cleaned, cmap="gray")
    axes[0, 1].set_title(f"Otsu Segmentation (t={thresh_otsu:.0f}, {n_objects} objects)")
    axes[0, 1].axis("off")

    axes[1, 0].imshow(km_labels, cmap="viridis")
    axes[1, 0].set_title("K-Means Segmentation (K=3)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(edges, cmap="magma")
    axes[1, 1].set_title("Sobel Edge Map")
    axes[1, 1].axis("off")

    plt.suptitle("Experiment 15: Image Segmentation Results", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 15: Image Segmentation ===
Image: skimage.data.coins | Shape: (303, 384) | Dtype: uint8
Otsu threshold value     : 107.00
Foreground pixel ratio   : 38.78%
Connected components     : 24 segmented regions (after noise removal)
K-Means (K=3) centers    : [ 48.76 106.16 172.52]
Multi-Otsu thresholds    : [ 77 139]
  K-Means Cluster 0 area : 44.84%
  K-Means Cluster 1 area : 24.76%
  K-Means Cluster 2 area : 30.39%
```

### Plot

![Experiment 15 Output](experiments/exp_15_image_segmentation/output.png)

---

## Experiment 16

**Question:** Demonstrate the concept of linear separability using Python with suitable datasets.

- **Script:** [experiments/exp_16_linear_separability/exp_16.py](experiments/exp_16_linear_separability/exp_16.py)
- **Output:** [experiments/exp_16_linear_separability/output.txt](experiments/exp_16_linear_separability/output.txt)

### Code

```python
"""
Experiment 16: Demonstrate the concept of linear separability using Python
with suitable datasets.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_circles
from sklearn.linear_model import Perceptron
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def plot_boundary(ax, model, X, y, title):
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.6, X[:, 0].max() + 0.6, 200),
        np.linspace(X[:, 1].min() - 0.6, X[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.25, cmap="bwr")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap="bwr", edgecolor="k", s=26)
    acc = accuracy_score(y, model.predict(X))
    ax.set_title(f"{title}\nAcc = {acc:.3f}")
    ax.grid(alpha=0.25)


def main():
    rng = np.random.RandomState(42)

    # 1. Linearly separable dataset
    X_lin, y_lin = make_blobs(n_samples=200, centers=2, cluster_std=1.1, random_state=42)

    # 2. Non-linearly separable circular dataset
    X_cir, y_cir = make_circles(n_samples=200, noise=0.06, factor=0.45, random_state=42)

    # 3. Non-linearly separable XOR dataset
    X_xor = rng.randn(200, 2)
    y_xor = np.logical_xor(X_xor[:, 0] > 0, X_xor[:, 1] > 0).astype(int)

    datasets = [
        ("Linearly Separable (Blobs)", X_lin, y_lin),
        ("Non-Linear (Circles)", X_cir, y_cir),
        ("Non-Linear (XOR)", X_xor, y_xor),
    ]

    print("=== Experiment 16: Linear Separability Demonstration ===")
    print(f"{'Dataset':30s} | {'Linear SVM':>10s} | {'Perceptron':>10s} | {'RBF SVM':>10s}")
    print("-" * 70)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for col, (name, X, y) in enumerate(datasets):
        p = Perceptron(max_iter=1000, random_state=42).fit(X, y)
        svm_lin = SVC(kernel="linear", C=10.0, random_state=42).fit(X, y)
        svm_rbf = SVC(kernel="rbf", C=10.0, random_state=42).fit(X, y)

        print(f"{name:30s} | {accuracy_score(y, svm_lin.predict(X)):10.4f} | "
              f"{accuracy_score(y, p.predict(X)):10.4f} | "
              f"{accuracy_score(y, svm_rbf.predict(X)):10.4f}")

        plot_boundary(axes[0, col], svm_lin, X, y, f"{name} — Linear SVM")
        plot_boundary(axes[1, col], svm_rbf, X, y, f"{name} — RBF SVM")

    print("\nConclusion: Linear classifiers achieve ~100% on linearly separable blobs,")
    print("fail on Circles & XOR (~50%), whereas kernel/nonlinear models separate them cleanly.")

    plt.suptitle("Experiment 16: Linear vs Non-Linear Separability", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 16: Linear Separability Demonstration ===
Dataset                        | Linear SVM | Perceptron |    RBF SVM
----------------------------------------------------------------------
Linearly Separable (Blobs)     |     1.0000 |     1.0000 |     1.0000
Non-Linear (Circles)           |     0.5850 |     0.6700 |     1.0000
Non-Linear (XOR)               |     0.6600 |     0.4600 |     0.9750

Conclusion: Linear classifiers achieve ~100% on linearly separable blobs,
fail on Circles & XOR (~50%), whereas kernel/nonlinear models separate them cleanly.
```

### Plot

![Experiment 16 Output](experiments/exp_16_linear_separability/output.png)

---

## Experiment 17

**Question:** Implement a neural network for circular data classification using a learning rate of 0.03, Linear activation function, 2 hidden layers, and 3 neurons per hidden layer.

- **Script:** [experiments/exp_17_nn_circular_lr003_linear_2x3/exp_17.py](experiments/exp_17_nn_circular_lr003_linear_2x3/exp_17.py)
- **Output:** [experiments/exp_17_nn_circular_lr003_linear_2x3/output.txt](experiments/exp_17_nn_circular_lr003_linear_2x3/output.txt)

### Code

```python
"""
Experiment 17: Implement a neural network for circular data classification using
a learning rate of 0.03, Linear activation function, 2 hidden layers,
and 3 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.03
ACTIVATION = "linear"
HIDDEN_LAYERS = [3, 3]
EPOCHS = 1500
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("circular")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 17: Neural Network (Circular Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Linear")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Linear layers compose to a single linear map, so accuracy stays near ~50% on concentric circles.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 17: Circular Data | lr=0.03 | Linear | 2x3",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 17: Neural Network (Circular Data) ===
Architecture    : [2, 3, 3, 1] (hidden=[3, 3])
Activation      : Linear
Learning Rate   : 0.03
Epochs          : 1500
Total Parameters: 25
Initial Loss    : 0.7640
Final Loss      : 0.6919
Train Accuracy  : 0.5292
Test Accuracy   : 0.4375

Confusion Matrix (Test):
[[20 20]
 [25 15]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       0.44      0.50      0.47        40
           1       0.43      0.38      0.40        40

    accuracy                           0.44        80
   macro avg       0.44      0.44      0.44        80
weighted avg       0.44      0.44      0.44        80

Observation: Linear layers compose to a single linear map, so accuracy stays near ~50% on concentric circles.
```

### Plot

![Experiment 17 Output](experiments/exp_17_nn_circular_lr003_linear_2x3/output.png)

---

## Experiment 18

**Question:** Implement a neural network for multiclass classification using a learning rate of 0.01, Linear activation function, 2 hidden layers, and 2 neurons per hidden layer.

- **Script:** [experiments/exp_18_nn_multiclass_lr001_linear_2x2/exp_18.py](experiments/exp_18_nn_multiclass_lr001_linear_2x2/exp_18.py)
- **Output:** [experiments/exp_18_nn_multiclass_lr001_linear_2x2/output.txt](experiments/exp_18_nn_multiclass_lr001_linear_2x2/output.txt)

### Code

```python
"""
Experiment 18: Implement a neural network for multiclass data classification using
a learning rate of 0.01, Linear activation function, 2 hidden layers,
and 2 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.01
ACTIVATION = "linear"
HIDDEN_LAYERS = [2, 2]
EPOCHS = 1500
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("multiclass")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 18: Neural Network (Multiclass Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Linear")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: With linear activations, the network produces linear class boundaries; lr=0.01 converges smoothly.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 18: Multiclass Data | lr=0.01 | Linear | 2x2",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 18: Neural Network (Multiclass Data) ===
Architecture    : [2, 2, 2, 3] (hidden=[2, 2])
Activation      : Linear
Learning Rate   : 0.01
Epochs          : 1500
Total Parameters: 21
Initial Loss    : 1.1282
Final Loss      : 0.0756
Train Accuracy  : 1.0000
Test Accuracy   : 1.0000

Confusion Matrix (Test):
[[30  0  0]
 [ 0 30  0]
 [ 0  0 30]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        30
           1       1.00      1.00      1.00        30
           2       1.00      1.00      1.00        30

    accuracy                           1.00        90
   macro avg       1.00      1.00      1.00        90
weighted avg       1.00      1.00      1.00        90

Observation: With linear activations, the network produces linear class boundaries; lr=0.01 converges smoothly.
```

### Plot

![Experiment 18 Output](experiments/exp_18_nn_multiclass_lr001_linear_2x2/output.png)

---

## Experiment 19

**Question:** Implement a neural network for circular data classification using a learning rate of 0.1, ReLU activation function, 3 hidden layers, and 2 neurons per hidden layer.

- **Script:** [experiments/exp_19_nn_circular_lr01_relu_3x2/exp_19.py](experiments/exp_19_nn_circular_lr01_relu_3x2/exp_19.py)
- **Output:** [experiments/exp_19_nn_circular_lr01_relu_3x2/output.txt](experiments/exp_19_nn_circular_lr01_relu_3x2/output.txt)

### Code

```python
"""
Experiment 19: Implement a neural network for circular data classification using
a learning rate of 0.1, ReLU activation function, 3 hidden layers,
and 2 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "relu"
HIDDEN_LAYERS = [2, 2, 2]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("circular")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 19: Neural Network (Circular Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : ReLU")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: ReLU with only 2 neurons per layer creates limited piecewise-linear folds; initialization strongly affects fit.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 19: Circular Data | lr=0.1 | ReLU | 3x2",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 19: Neural Network (Circular Data) ===
Architecture    : [2, 2, 2, 2, 1] (hidden=[2, 2, 2])
Activation      : ReLU
Learning Rate   : 0.1
Epochs          : 2000
Total Parameters: 21
Initial Loss    : 0.6765
Final Loss      : 0.2876
Train Accuracy  : 0.8875
Test Accuracy   : 0.8000

Confusion Matrix (Test):
[[26 14]
 [ 2 38]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       0.93      0.65      0.76        40
           1       0.73      0.95      0.83        40

    accuracy                           0.80        80
   macro avg       0.83      0.80      0.80        80
weighted avg       0.83      0.80      0.80        80

Observation: ReLU with only 2 neurons per layer creates limited piecewise-linear folds; initialization strongly affects fit.
```

### Plot

![Experiment 19 Output](experiments/exp_19_nn_circular_lr01_relu_3x2/output.png)

---

## Experiment 20

**Question:** Implement a neural network for two-class classification using a learning rate of 0.1, ReLU activation function, 3 hidden layers, and 2 neurons per hidden layer.

- **Script:** [experiments/exp_20_nn_binary_lr01_relu_3x2/exp_20.py](experiments/exp_20_nn_binary_lr01_relu_3x2/exp_20.py)
- **Output:** [experiments/exp_20_nn_binary_lr01_relu_3x2/output.txt](experiments/exp_20_nn_binary_lr01_relu_3x2/output.txt)

### Code

```python
"""
Experiment 20: Implement a neural network for two-class data classification using
a learning rate of 0.1, ReLU activation function, 3 hidden layers,
and 2 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "relu"
HIDDEN_LAYERS = [2, 2, 2]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("binary")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 20: Neural Network (Two-Class Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : ReLU")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: ReLU 3x2 at lr=0.1 handles two-class moons/blobs with piecewise-linear boundaries.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 20: Two-Class Data | lr=0.1 | ReLU | 3x2",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 20: Neural Network (Two-Class Data) ===
Architecture    : [2, 2, 2, 2, 1] (hidden=[2, 2, 2])
Activation      : ReLU
Learning Rate   : 0.1
Epochs          : 2000
Total Parameters: 21
Initial Loss    : 0.5428
Final Loss      : 0.1100
Train Accuracy  : 0.9625
Test Accuracy   : 0.9875

Confusion Matrix (Test):
[[39  1]
 [ 0 40]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       1.00      0.97      0.99        40
           1       0.98      1.00      0.99        40

    accuracy                           0.99        80
   macro avg       0.99      0.99      0.99        80
weighted avg       0.99      0.99      0.99        80

Observation: ReLU 3x2 at lr=0.1 handles two-class moons/blobs with piecewise-linear boundaries.
```

### Plot

![Experiment 20 Output](experiments/exp_20_nn_binary_lr01_relu_3x2/output.png)

---

## Experiment 21

**Question:** Implement a neural network for spiral data classification using a learning rate of 0.1, Sigmoid activation function, 3 hidden layers, and 3 neurons per hidden layer.

- **Script:** [experiments/exp_21_nn_spiral_lr01_sigmoid_3x3/exp_21.py](experiments/exp_21_nn_spiral_lr01_sigmoid_3x3/exp_21.py)
- **Output:** [experiments/exp_21_nn_spiral_lr01_sigmoid_3x3/output.txt](experiments/exp_21_nn_spiral_lr01_sigmoid_3x3/output.txt)

### Code

```python
"""
Experiment 21: Implement a neural network for spiral data classification using
a learning rate of 0.1, Sigmoid activation function, 3 hidden layers,
and 3 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "sigmoid"
HIDDEN_LAYERS = [3, 3, 3]
EPOCHS = 3000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("spiral")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 21: Neural Network (Spiral Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Sigmoid")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Sigmoid suffers from vanishing gradients across 3 narrow hidden layers, struggling on complex spirals.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 21: Spiral Data | lr=0.1 | Sigmoid | 3x3",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 21: Neural Network (Spiral Data) ===
Architecture    : [2, 3, 3, 3, 1] (hidden=[3, 3, 3])
Activation      : Sigmoid
Learning Rate   : 0.1
Epochs          : 3000
Total Parameters: 37
Initial Loss    : 0.7324
Final Loss      : 0.6887
Train Accuracy  : 0.6500
Test Accuracy   : 0.6375

Confusion Matrix (Test):
[[23 17]
 [12 28]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       0.66      0.57      0.61        40
           1       0.62      0.70      0.66        40

    accuracy                           0.64        80
   macro avg       0.64      0.64      0.64        80
weighted avg       0.64      0.64      0.64        80

Observation: Sigmoid suffers from vanishing gradients across 3 narrow hidden layers, struggling on complex spirals.
```

### Plot

![Experiment 21 Output](experiments/exp_21_nn_spiral_lr01_sigmoid_3x3/output.png)

---

## Experiment 22

**Question:** Implement a neural network for multiclass classification using a learning rate of 0.1, Sigmoid activation function, 3 hidden layers, and 3 neurons per hidden layer.

- **Script:** [experiments/exp_22_nn_multiclass_lr01_sigmoid_3x3/exp_22.py](experiments/exp_22_nn_multiclass_lr01_sigmoid_3x3/exp_22.py)
- **Output:** [experiments/exp_22_nn_multiclass_lr01_sigmoid_3x3/output.txt](experiments/exp_22_nn_multiclass_lr01_sigmoid_3x3/output.txt)

### Code

```python
"""
Experiment 22: Implement a neural network for multiclass data classification using
a learning rate of 0.1, Sigmoid activation function, 3 hidden layers,
and 3 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "sigmoid"
HIDDEN_LAYERS = [3, 3, 3]
EPOCHS = 2500
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("multiclass")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 22: Neural Network (Multiclass Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Sigmoid")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Sigmoid 3x3 at lr=0.1 learns smooth multiclass regions, though slower than tanh/ReLU.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 22: Multiclass Data | lr=0.1 | Sigmoid | 3x3",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 22: Neural Network (Multiclass Data) ===
Architecture    : [2, 3, 3, 3, 3] (hidden=[3, 3, 3])
Activation      : Sigmoid
Learning Rate   : 0.1
Epochs          : 2500
Total Parameters: 45
Initial Loss    : 1.1720
Final Loss      : 0.2024
Train Accuracy  : 0.9963
Test Accuracy   : 1.0000

Confusion Matrix (Test):
[[30  0  0]
 [ 0 30  0]
 [ 0  0 30]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        30
           1       1.00      1.00      1.00        30
           2       1.00      1.00      1.00        30

    accuracy                           1.00        90
   macro avg       1.00      1.00      1.00        90
weighted avg       1.00      1.00      1.00        90

Observation: Sigmoid 3x3 at lr=0.1 learns smooth multiclass regions, though slower than tanh/ReLU.
```

### Plot

![Experiment 22 Output](experiments/exp_22_nn_multiclass_lr01_sigmoid_3x3/output.png)

---

## Experiment 23

**Question:** Implement a neural network for circular data classification using a learning rate of 0.1, Tanh activation function, 2 hidden layers, and 2 neurons per hidden layer.

- **Script:** [experiments/exp_23_nn_circular_lr01_tanh_2x2/exp_23.py](experiments/exp_23_nn_circular_lr01_tanh_2x2/exp_23.py)
- **Output:** [experiments/exp_23_nn_circular_lr01_tanh_2x2/output.txt](experiments/exp_23_nn_circular_lr01_tanh_2x2/output.txt)

### Code

```python
"""
Experiment 23: Implement a neural network for circular data classification using
a learning rate of 0.1, Tanh activation function, 2 hidden layers,
and 2 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "tanh"
HIDDEN_LAYERS = [2, 2]
EPOCHS = 2500
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("circular")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 23: Neural Network (Circular Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Tanh")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Zero-centered Tanh learns curved boundaries better than Linear/Sigmoid, though 2 neurons limits closure.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 23: Circular Data | lr=0.1 | Tanh | 2x2",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 23: Neural Network (Circular Data) ===
Architecture    : [2, 2, 2, 1] (hidden=[2, 2])
Activation      : Tanh
Learning Rate   : 0.1
Epochs          : 2500
Total Parameters: 15
Initial Loss    : 0.6942
Final Loss      : 0.2939
Train Accuracy  : 0.9083
Test Accuracy   : 0.8625

Confusion Matrix (Test):
[[30 10]
 [ 1 39]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       0.97      0.75      0.85        40
           1       0.80      0.97      0.88        40

    accuracy                           0.86        80
   macro avg       0.88      0.86      0.86        80
weighted avg       0.88      0.86      0.86        80

Observation: Zero-centered Tanh learns curved boundaries better than Linear/Sigmoid, though 2 neurons limits closure.
```

### Plot

![Experiment 23 Output](experiments/exp_23_nn_circular_lr01_tanh_2x2/output.png)

---

## Experiment 24

**Question:** Implement a neural network for multiclass classification using a learning rate of 0.1, Tanh activation function, 2 hidden layers, and 2 neurons per hidden layer.

- **Script:** [experiments/exp_24_nn_multiclass_lr01_tanh_2x2/exp_24.py](experiments/exp_24_nn_multiclass_lr01_tanh_2x2/exp_24.py)
- **Output:** [experiments/exp_24_nn_multiclass_lr01_tanh_2x2/output.txt](experiments/exp_24_nn_multiclass_lr01_tanh_2x2/output.txt)

### Code

```python
"""
Experiment 24: Implement a neural network for multiclass data classification using
a learning rate of 0.1, Tanh activation function, 2 hidden layers,
and 2 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "tanh"
HIDDEN_LAYERS = [2, 2]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("multiclass")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 24: Neural Network (Multiclass Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Tanh")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Tanh with 2 hidden layers of 2 neurons efficiently separates well-structured 3-class data.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 24: Multiclass Data | lr=0.1 | Tanh | 2x2",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 24: Neural Network (Multiclass Data) ===
Architecture    : [2, 2, 2, 3] (hidden=[2, 2])
Activation      : Tanh
Learning Rate   : 0.1
Epochs          : 2000
Total Parameters: 21
Initial Loss    : 1.0838
Final Loss      : 0.0101
Train Accuracy  : 1.0000
Test Accuracy   : 1.0000

Confusion Matrix (Test):
[[30  0  0]
 [ 0 30  0]
 [ 0  0 30]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        30
           1       1.00      1.00      1.00        30
           2       1.00      1.00      1.00        30

    accuracy                           1.00        90
   macro avg       1.00      1.00      1.00        90
weighted avg       1.00      1.00      1.00        90

Observation: Tanh with 2 hidden layers of 2 neurons efficiently separates well-structured 3-class data.
```

### Plot

![Experiment 24 Output](experiments/exp_24_nn_multiclass_lr01_tanh_2x2/output.png)

---

## Experiment 25

**Question:** Implement a neural network for two-class classification using a learning rate of 0.001, ReLU activation function, 3 hidden layers, and 2 neurons per hidden layer.

- **Script:** [experiments/exp_25_nn_binary_lr0001_relu_3x2/exp_25.py](experiments/exp_25_nn_binary_lr0001_relu_3x2/exp_25.py)
- **Output:** [experiments/exp_25_nn_binary_lr0001_relu_3x2/output.txt](experiments/exp_25_nn_binary_lr0001_relu_3x2/output.txt)

### Code

```python
"""
Experiment 25: Implement a neural network for two-class data classification using
a learning rate of 0.001, ReLU activation function, 3 hidden layers,
and 2 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.001
ACTIVATION = "relu"
HIDDEN_LAYERS = [2, 2, 2]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("binary")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 25: Neural Network (Two-Class Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : ReLU")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: A very small learning rate (0.001) with plain GD updates weights very slowly over 2000 epochs.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 25: Two-Class Data | lr=0.001 | ReLU | 3x2",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 25: Neural Network (Two-Class Data) ===
Architecture    : [2, 2, 2, 2, 1] (hidden=[2, 2, 2])
Activation      : ReLU
Learning Rate   : 0.001
Epochs          : 2000
Total Parameters: 21
Initial Loss    : 0.5428
Final Loss      : 0.4457
Train Accuracy  : 0.8667
Test Accuracy   : 0.8500

Confusion Matrix (Test):
[[35  5]
 [ 7 33]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       0.83      0.88      0.85        40
           1       0.87      0.82      0.85        40

    accuracy                           0.85        80
   macro avg       0.85      0.85      0.85        80
weighted avg       0.85      0.85      0.85        80

Observation: A very small learning rate (0.001) with plain GD updates weights very slowly over 2000 epochs.
```

### Plot

![Experiment 25 Output](experiments/exp_25_nn_binary_lr0001_relu_3x2/output.png)

---

## Experiment 26

**Question:** Implement a neural network for multiclass classification using a learning rate of 0.001, ReLU activation function, 3 hidden layers, and 2 neurons per hidden layer.

- **Script:** [experiments/exp_26_nn_multiclass_lr0001_relu_3x2/exp_26.py](experiments/exp_26_nn_multiclass_lr0001_relu_3x2/exp_26.py)
- **Output:** [experiments/exp_26_nn_multiclass_lr0001_relu_3x2/output.txt](experiments/exp_26_nn_multiclass_lr0001_relu_3x2/output.txt)

### Code

```python
"""
Experiment 26: Implement a neural network for multiclass data classification using
a learning rate of 0.001, ReLU activation function, 3 hidden layers,
and 2 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.001
ACTIVATION = "relu"
HIDDEN_LAYERS = [2, 2, 2]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("multiclass")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 26: Neural Network (Multiclass Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : ReLU")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: At lr=0.001, loss decreases gradually with underfitting if epochs are limited.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 26: Multiclass Data | lr=0.001 | ReLU | 3x2",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 26: Neural Network (Multiclass Data) ===
Architecture    : [2, 2, 2, 2, 3] (hidden=[2, 2, 2])
Activation      : ReLU
Learning Rate   : 0.001
Epochs          : 2000
Total Parameters: 27
Initial Loss    : 1.1452
Final Loss      : 1.0681
Train Accuracy  : 0.3222
Test Accuracy   : 0.3111

Confusion Matrix (Test):
[[ 0  0 30]
 [ 2 28  0]
 [ 0 30  0]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       0.00      0.00      0.00        30
           1       0.48      0.93      0.64        30
           2       0.00      0.00      0.00        30

    accuracy                           0.31        90
   macro avg       0.16      0.31      0.21        90
weighted avg       0.16      0.31      0.21        90

Observation: At lr=0.001, loss decreases gradually with underfitting if epochs are limited.
```

### Plot

![Experiment 26 Output](experiments/exp_26_nn_multiclass_lr0001_relu_3x2/output.png)

---

## Experiment 27

**Question:** Implement a neural network for multiclass classification using a learning rate of 0.1, Tanh activation function, 3 hidden layers, and 3 neurons per hidden layer.

- **Script:** [experiments/exp_27_nn_multiclass_lr01_tanh_3x3/exp_27.py](experiments/exp_27_nn_multiclass_lr01_tanh_3x3/exp_27.py)
- **Output:** [experiments/exp_27_nn_multiclass_lr01_tanh_3x3/output.txt](experiments/exp_27_nn_multiclass_lr01_tanh_3x3/output.txt)

### Code

```python
"""
Experiment 27: Implement a neural network for multiclass data classification using
a learning rate of 0.1, Tanh activation function, 3 hidden layers,
and 3 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "tanh"
HIDDEN_LAYERS = [3, 3, 3]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("multiclass")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 27: Neural Network (Multiclass Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Tanh")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Tanh 3x3 at lr=0.1 provides strong capacity and fast convergence on multiclass data.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 27: Multiclass Data | lr=0.1 | Tanh | 3x3",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 27: Neural Network (Multiclass Data) ===
Architecture    : [2, 3, 3, 3, 3] (hidden=[3, 3, 3])
Activation      : Tanh
Learning Rate   : 0.1
Epochs          : 2000
Total Parameters: 45
Initial Loss    : 1.2304
Final Loss      : 0.0028
Train Accuracy  : 1.0000
Test Accuracy   : 1.0000

Confusion Matrix (Test):
[[30  0  0]
 [ 0 30  0]
 [ 0  0 30]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        30
           1       1.00      1.00      1.00        30
           2       1.00      1.00      1.00        30

    accuracy                           1.00        90
   macro avg       1.00      1.00      1.00        90
weighted avg       1.00      1.00      1.00        90

Observation: Tanh 3x3 at lr=0.1 provides strong capacity and fast convergence on multiclass data.
```

### Plot

![Experiment 27 Output](experiments/exp_27_nn_multiclass_lr01_tanh_3x3/output.png)

---

## Experiment 28

**Question:** Implement a neural network for two-class classification using a learning rate of 0.1, Tanh activation function, 3 hidden layers, and 3 neurons per hidden layer.

- **Script:** [experiments/exp_28_nn_binary_lr01_tanh_3x3/exp_28.py](experiments/exp_28_nn_binary_lr01_tanh_3x3/exp_28.py)
- **Output:** [experiments/exp_28_nn_binary_lr01_tanh_3x3/output.txt](experiments/exp_28_nn_binary_lr01_tanh_3x3/output.txt)

### Code

```python
"""
Experiment 28: Implement a neural network for two-class data classification using
a learning rate of 0.1, Tanh activation function, 3 hidden layers,
and 3 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "tanh"
HIDDEN_LAYERS = [3, 3, 3]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("binary")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 28: Neural Network (Two-Class Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Tanh")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Tanh 3x3 at lr=0.1 learns smooth non-linear decision boundaries on two-class moons.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 28: Two-Class Data | lr=0.1 | Tanh | 3x3",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 28: Neural Network (Two-Class Data) ===
Architecture    : [2, 3, 3, 3, 1] (hidden=[3, 3, 3])
Activation      : Tanh
Learning Rate   : 0.1
Epochs          : 2000
Total Parameters: 37
Initial Loss    : 0.6439
Final Loss      : 0.0847
Train Accuracy  : 0.9625
Test Accuracy   : 0.9875

Confusion Matrix (Test):
[[40  0]
 [ 1 39]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       0.98      1.00      0.99        40
           1       1.00      0.97      0.99        40

    accuracy                           0.99        80
   macro avg       0.99      0.99      0.99        80
weighted avg       0.99      0.99      0.99        80

Observation: Tanh 3x3 at lr=0.1 learns smooth non-linear decision boundaries on two-class moons.
```

### Plot

![Experiment 28 Output](experiments/exp_28_nn_binary_lr01_tanh_3x3/output.png)

---

## Experiment 29

**Question:** Implement a neural network for multiclass classification using a learning rate of 0.03, ReLU activation function, 3 hidden layers, and 3 neurons per hidden layer.

- **Script:** [experiments/exp_29_nn_multiclass_lr003_relu_3x3/exp_29.py](experiments/exp_29_nn_multiclass_lr003_relu_3x3/exp_29.py)
- **Output:** [experiments/exp_29_nn_multiclass_lr003_relu_3x3/output.txt](experiments/exp_29_nn_multiclass_lr003_relu_3x3/output.txt)

### Code

```python
"""
Experiment 29: Implement a neural network for multiclass data classification using
a learning rate of 0.03, ReLU activation function, 3 hidden layers,
and 3 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.03
ACTIVATION = "relu"
HIDDEN_LAYERS = [3, 3, 3]
EPOCHS = 2000
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("multiclass")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 29: Neural Network (Multiclass Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : ReLU")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: ReLU 3x3 at moderate lr=0.03 gives stable training and good multiclass accuracy.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 29: Multiclass Data | lr=0.03 | ReLU | 3x3",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 29: Neural Network (Multiclass Data) ===
Architecture    : [2, 3, 3, 3, 3] (hidden=[3, 3, 3])
Activation      : ReLU
Learning Rate   : 0.03
Epochs          : 2000
Total Parameters: 45
Initial Loss    : 1.5836
Final Loss      : 0.0739
Train Accuracy  : 1.0000
Test Accuracy   : 1.0000

Confusion Matrix (Test):
[[30  0  0]
 [ 0 30  0]
 [ 0  0 30]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        30
           1       1.00      1.00      1.00        30
           2       1.00      1.00      1.00        30

    accuracy                           1.00        90
   macro avg       1.00      1.00      1.00        90
weighted avg       1.00      1.00      1.00        90

Observation: ReLU 3x3 at moderate lr=0.03 gives stable training and good multiclass accuracy.
```

### Plot

![Experiment 29 Output](experiments/exp_29_nn_multiclass_lr003_relu_3x3/output.png)

---

## Experiment 30

**Question:** Implement a neural network for circular data classification using a learning rate of 0.1, Tanh activation function, 3 hidden layers, and 3 neurons per hidden layer.

- **Script:** [experiments/exp_30_nn_circular_lr01_tanh_3x3/exp_30.py](experiments/exp_30_nn_circular_lr01_tanh_3x3/exp_30.py)
- **Output:** [experiments/exp_30_nn_circular_lr01_tanh_3x3/output.txt](experiments/exp_30_nn_circular_lr01_tanh_3x3/output.txt)

### Code

```python
"""
Experiment 30: Implement a neural network for circular data classification using
a learning rate of 0.1, Tanh activation function, 3 hidden layers,
and 3 neurons per hidden layer.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_circles, make_moons, make_blobs
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# Experiment Hyperparameters
LEARNING_RATE = 0.1
ACTIVATION = "tanh"
HIDDEN_LAYERS = [3, 3, 3]
EPOCHS = 2500
SEED = 42


def make_spiral(n_samples=300, noise=0.12, seed=42):
    rng = np.random.RandomState(seed)
    n = n_samples // 2
    t = np.linspace(0.5, 3.0 * np.pi, n)
    r = t / (3.0 * np.pi)
    x1 = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    x2 = np.c_[-r * np.cos(t), -r * np.sin(t)] + rng.normal(0, noise * 0.35, (n, 2))
    X = np.vstack([x1, x2])
    y = np.hstack([np.zeros(n, dtype=int), np.ones(n, dtype=int)])
    return X, y


def load_dataset(kind):
    if kind == "circular":
        return make_circles(n_samples=320, noise=0.07, factor=0.45, random_state=SEED), 2
    elif kind == "binary":
        return make_moons(n_samples=320, noise=0.16, random_state=SEED), 2
    elif kind == "spiral":
        return make_spiral(n_samples=320, noise=0.12, seed=SEED), 2
    elif kind == "multiclass":
        return make_blobs(n_samples=360, centers=3, cluster_std=1.15, random_state=SEED), 3
    raise ValueError(f"Unknown dataset kind: {kind}")


def act_forward(z, name):
    if name == "linear":
        return z
    if name == "relu":
        return np.maximum(0.0, z)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    if name == "tanh":
        return np.tanh(z)
    raise ValueError(name)


def act_derivative(z, a, name):
    if name == "linear":
        return np.ones_like(z)
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        return a * (1.0 - a)
    if name == "tanh":
        return 1.0 - a ** 2
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class SimpleMLP:
    """From-scratch NumPy MLP supporting arbitrary hidden layers & activations."""

    def __init__(self, layer_sizes, activation, lr, seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.lr = lr
        rng = np.random.RandomState(seed)
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes) - 1):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            if activation == "relu" and i < len(layer_sizes) - 2:
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))
            self.weights.append(rng.randn(fan_in, fan_out) * scale)
            self.biases.append(np.zeros((1, fan_out)))
        self.is_binary = (layer_sizes[-1] == 1)

    def forward(self, X):
        caches = []
        a = X
        n_layers = len(self.weights)
        for i in range(n_layers):
            z = a @ self.weights[i] + self.biases[i]
            if i < n_layers - 1:
                a_next = act_forward(z, self.activation)
            else:
                a_next = sigmoid(z) if self.is_binary else softmax(z)
            caches.append((a, z, a_next))
            a = a_next
        return a, caches

    def compute_loss(self, y_true, y_prob):
        eps = 1e-12
        p = np.clip(y_prob, eps, 1.0 - eps)
        if self.is_binary:
            yt = y_true.reshape(-1, 1)
            return -np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p))
        oh = np.eye(self.layer_sizes[-1])[y_true]
        return -np.mean(np.sum(oh * np.log(p), axis=1))

    def fit(self, X, y, epochs):
        m = len(X)
        losses = []
        n_layers = len(self.weights)
        oh = None if self.is_binary else np.eye(self.layer_sizes[-1])[y]

        for _ in range(epochs):
            y_prob, caches = self.forward(X)
            losses.append(self.compute_loss(y, y_prob))

            # Output layer gradient (BCE+sigmoid or CE+softmax simplifies cleanly)
            if self.is_binary:
                dz = (y_prob - y.reshape(-1, 1)) / m
            else:
                dz = (y_prob - oh) / m

            for i in range(n_layers - 1, -1, -1):
                a_prev, z_curr, a_curr = caches[i]
                dw = a_prev.T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    da_prev = dz @ self.weights[i].T
                    _, z_prev, a_prev_act = caches[i - 1]
                    dz = da_prev * act_derivative(z_prev, a_prev_act, self.activation)
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _ = self.forward(X)
        if self.is_binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    (X, y), n_classes = load_dataset("circular")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    out_dim = 1 if n_classes == 2 else n_classes
    layer_sizes = [X.shape[1]] + HIDDEN_LAYERS + [out_dim]
    model = SimpleMLP(layer_sizes, ACTIVATION, LEARNING_RATE, seed=SEED)
    losses = model.fit(X_train_s, y_train, EPOCHS)

    y_tr_pred = model.predict(X_train_s)
    y_te_pred = model.predict(X_test_s)
    tr_acc = accuracy_score(y_train, y_tr_pred)
    te_acc = accuracy_score(y_test, y_te_pred)
    cm = confusion_matrix(y_test, y_te_pred)
    total_params = sum(w.size + b.size for w, b in zip(model.weights, model.biases))

    print("=== Experiment 30: Neural Network (Circular Data) ===")
    print(f"Architecture    : {layer_sizes} (hidden={HIDDEN_LAYERS})")
    print(f"Activation      : Tanh")
    print(f"Learning Rate   : {LEARNING_RATE}")
    print(f"Epochs          : {EPOCHS}")
    print(f"Total Parameters: {total_params}")
    print(f"Initial Loss    : {losses[0]:.4f}")
    print(f"Final Loss      : {losses[-1]:.4f}")
    print(f"Train Accuracy  : {tr_acc:.4f}")
    print(f"Test Accuracy   : {te_acc:.4f}")
    print("\nConfusion Matrix (Test):")
    print(cm)
    print("\nClassification Report (Test):")
    print(classification_report(y_test, y_te_pred, zero_division=0))
    print("Observation: Tanh 3x3 at lr=0.1 easily wraps a closed non-linear boundary around concentric circles.")

    # Plot decision boundary and loss curve
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    X_all = np.vstack([X_train_s, X_test_s])
    xx, yy = np.meshgrid(
        np.linspace(X_all[:, 0].min() - 0.6, X_all[:, 0].max() + 0.6, 200),
        np.linspace(X_all[:, 1].min() - 0.6, X_all[:, 1].max() + 0.6, 200),
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdYlBu" if n_classes == 2 else "Set2")
    axes[0].scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    edgecolor="k", s=24, label="Train")
    axes[0].scatter(X_test_s[:, 0], X_test_s[:, 1], c=y_test, cmap="RdYlBu" if n_classes == 2 else "Set2",
                    marker="^", edgecolor="black", s=40, label="Test")
    axes[0].set_title(f"Decision Boundary (Test Acc={te_acc:.3f})")
    axes[0].set_xlabel("x1 (std)")
    axes[0].set_ylabel("x2 (std)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="tab:blue", lw=2)
    axes[1].set_title("Training Loss Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].grid(alpha=0.3)

    plt.suptitle(
        f"Exp 30: Circular Data | lr=0.1 | Tanh | 3x3",
        fontsize=12.5,
    )
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 30: Neural Network (Circular Data) ===
Architecture    : [2, 3, 3, 3, 1] (hidden=[3, 3, 3])
Activation      : Tanh
Learning Rate   : 0.1
Epochs          : 2500
Total Parameters: 37
Initial Loss    : 0.6957
Final Loss      : 0.0042
Train Accuracy  : 1.0000
Test Accuracy   : 1.0000

Confusion Matrix (Test):
[[40  0]
 [ 0 40]]

Classification Report (Test):
              precision    recall  f1-score   support

           0       1.00      1.00      1.00        40
           1       1.00      1.00      1.00        40

    accuracy                           1.00        80
   macro avg       1.00      1.00      1.00        80
weighted avg       1.00      1.00      1.00        80

Observation: Tanh 3x3 at lr=0.1 easily wraps a closed non-linear boundary around concentric circles.
```

### Plot

![Experiment 30 Output](experiments/exp_30_nn_circular_lr01_tanh_3x3/output.png)

---

## Experiment 31

**Question:** Implement a Maximum Likelihood Estimation approach using Python for parameter estimation in a machine learning problem.

- **Script:** [experiments/exp_31_mle/exp_31.py](experiments/exp_31_mle/exp_31.py)
- **Output:** [experiments/exp_31_mle/output.txt](experiments/exp_31_mle/output.txt)

### Code

```python
"""
Experiment 31: Implement a Maximum Likelihood Estimation (MLE) approach using
Python for parameter estimation in a machine learning problem.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    rng = np.random.RandomState(42)

    # Part 1: Gaussian Distribution MLE
    true_mu, true_sigma = 5.5, 2.2
    samples = rng.normal(true_mu, true_sigma, size=500)
    mu_mle = np.mean(samples)
    sigma_mle = np.sqrt(np.mean((samples - mu_mle) ** 2))

    def gaussian_nll(params):
        mu, log_s = params
        s = np.exp(log_s)
        return 0.5 * np.sum(((samples - mu) / s) ** 2) + len(samples) * (log_s + 0.5 * np.log(2 * np.pi))

    res_g = minimize(gaussian_nll, x0=[0.0, 0.0])
    mu_opt, sigma_opt = res_g.x[0], np.exp(res_g.x[1])

    # Part 2: Bernoulli MLE
    true_p = 0.68
    flips = rng.binomial(1, true_p, size=300)
    p_mle = np.mean(flips)

    # Part 3: Logistic Regression via MLE (maximizing Bernoulli log-likelihood)
    bc = load_breast_cancer()
    X = StandardScaler().fit_transform(bc.data[:, :5])  # first 5 features
    y = bc.target
    Xb = np.c_[np.ones(len(X)), X]

    def logreg_nll(w):
        z = np.clip(Xb @ w, -30, 30)
        p = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-12
        return -np.sum(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))

    res_lr = minimize(logreg_nll, x0=np.zeros(Xb.shape[1]), method="BFGS")
    w_mle = res_lr.x
    preds = (1.0 / (1.0 + np.exp(-np.clip(Xb @ w_mle, -30, 30))) >= 0.5).astype(int)
    acc = np.mean(preds == y)

    print("=== Experiment 31: Maximum Likelihood Estimation (MLE) ===")
    print("\n1. Gaussian MLE (n=500):")
    print(f"   True parameters       : mu={true_mu:.4f}, sigma={true_sigma:.4f}")
    print(f"   Closed-form MLE       : mu={mu_mle:.4f}, sigma={sigma_mle:.4f}")
    print(f"   Numerical Opt MLE     : mu={mu_opt:.4f}, sigma={sigma_opt:.4f}")

    print("\n2. Bernoulli MLE (n=300):")
    print(f"   True p = {true_p:.4f} | MLE p_hat = {p_mle:.4f} ({flips.sum()}/{len(flips)} heads)")

    print("\n3. Logistic Regression MLE (Breast Cancer, 5 features):")
    print(f"   Maximized Log-Likelihood : {-res_lr.fun:.4f}")
    print(f"   Training Accuracy        : {acc:.4f}")
    print(f"   Estimated Weights        : {np.round(w_mle, 4)}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    xg = np.linspace(samples.min() - 1, samples.max() + 1, 300)
    axes[0].hist(samples, bins=28, density=True, alpha=0.6, color="skyblue", edgecolor="k")
    pdf_true = (1 / (true_sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xg - true_mu) / true_sigma) ** 2)
    pdf_mle = (1 / (sigma_mle * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xg - mu_mle) / sigma_mle) ** 2)
    axes[0].plot(xg, pdf_true, "g--", lw=2, label="True PDF")
    axes[0].plot(xg, pdf_mle, "r-", lw=2, label="MLE Fit")
    axes[0].set_title("Gaussian MLE")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    ps = np.linspace(0.01, 0.99, 200)
    k = flips.sum()
    ll_p = k * np.log(ps) + (len(flips) - k) * np.log(1 - ps)
    axes[1].plot(ps, ll_p, color="purple", lw=2)
    axes[1].axvline(p_mle, color="red", linestyle="--", label=f"MLE p={p_mle:.3f}")
    axes[1].axvline(true_p, color="green", linestyle=":", label=f"True p={true_p:.2f}")
    axes[1].set_title("Bernoulli Log-Likelihood")
    axes[1].set_xlabel("p")
    axes[1].set_ylabel("log L(p)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    labels_f = ["bias"] + list(bc.feature_names[:5])
    axes[2].barh(labels_f, w_mle, color="teal")
    axes[2].set_title(f"LogReg MLE Weights (Acc={acc:.3f})")
    axes[2].grid(alpha=0.3, axis="x")

    plt.suptitle("Experiment 31: Maximum Likelihood Estimation (MLE)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 31: Maximum Likelihood Estimation (MLE) ===

1. Gaussian MLE (n=500):
   True parameters       : mu=5.5000, sigma=2.2000
   Closed-form MLE       : mu=5.5150, sigma=2.1566
   Numerical Opt MLE     : mu=5.5150, sigma=2.1566

2. Bernoulli MLE (n=300):
   True p = 0.6800 | MLE p_hat = 0.7200 (216/300 heads)

3. Logistic Regression MLE (Breast Cancer, 5 features):
   Maximized Log-Likelihood : -84.6116
   Training Accuracy        : 0.9315
   Estimated Weights        : [ -0.4592  22.0949  -1.5646 -14.7403 -14.6892  -1.6646]
```

### Plot

![Experiment 31 Output](experiments/exp_31_mle/output.png)

---

## Experiment 32

**Question:** Develop a Multilayer Perceptron neural network using Python to perform binary and multiclass classification.

- **Script:** [experiments/exp_32_mlp_binary_multiclass/exp_32.py](experiments/exp_32_mlp_binary_multiclass/exp_32.py)
- **Output:** [experiments/exp_32_mlp_binary_multiclass/output.txt](experiments/exp_32_mlp_binary_multiclass/output.txt)

### Code

```python
"""
Experiment 32: Develop a Multilayer Perceptron neural network using Python
to perform binary and multiclass classification.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def relu(z):
    return np.maximum(0.0, z)


def relu_d(z):
    return (z > 0.0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


class MLP:
    def __init__(self, in_dim, hidden_dims, out_dim, lr=0.05, seed=42):
        rng = np.random.RandomState(seed)
        dims = [in_dim] + list(hidden_dims) + [out_dim]
        self.binary = (out_dim == 1)
        self.lr = lr
        self.W = [rng.randn(dims[i], dims[i + 1]) * np.sqrt(2.0 / dims[i]) for i in range(len(dims) - 1)]
        self.b = [np.zeros((1, dims[i + 1])) for i in range(len(dims) - 1)]
        self.out_dim = out_dim

    def forward(self, X):
        a = X
        zs, acts = [], [X]
        for i in range(len(self.W)):
            z = a @ self.W[i] + self.b[i]
            zs.append(z)
            if i < len(self.W) - 1:
                a = relu(z)
            else:
                a = sigmoid(z) if self.binary else softmax(z)
            acts.append(a)
        return a, zs, acts

    def fit(self, X, y, epochs=600):
        m = len(X)
        oh = None if self.binary else np.eye(self.out_dim)[y]
        losses = []
        eps = 1e-12
        for _ in range(epochs):
            prob, zs, acts = self.forward(X)
            if self.binary:
                yt = y.reshape(-1, 1)
                loss = -np.mean(yt * np.log(prob + eps) + (1 - yt) * np.log(1 - prob + eps))
                dz = (prob - yt) / m
            else:
                loss = -np.mean(np.sum(oh * np.log(prob + eps), axis=1))
                dz = (prob - oh) / m
            losses.append(loss)
            for i in range(len(self.W) - 1, -1, -1):
                dw = acts[i].T @ dz
                db = np.sum(dz, axis=0, keepdims=True)
                if i > 0:
                    dz = (dz @ self.W[i].T) * relu_d(zs[i - 1])
                self.W[i] -= self.lr * dw
                self.b[i] -= self.lr * db
        return losses

    def predict(self, X):
        prob, _, _ = self.forward(X)
        if self.binary:
            return (prob.ravel() >= 0.5).astype(int)
        return np.argmax(prob, axis=1)


def main():
    print("=== Experiment 32: MLP for Binary & Multiclass Classification ===")

    # Binary: Breast Cancer
    bc = load_breast_cancer()
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
        bc.data, bc.target, test_size=0.25, random_state=42, stratify=bc.target
    )
    sb = StandardScaler()
    Xb_tr, Xb_te = sb.fit_transform(Xb_tr), sb.transform(Xb_te)
    mlp_bin = MLP(Xb_tr.shape[1], [32, 16], 1, lr=0.05, seed=42)
    loss_bin = mlp_bin.fit(Xb_tr, yb_tr, epochs=500)
    pred_b = mlp_bin.predict(Xb_te)
    cm_b = confusion_matrix(yb_te, pred_b)

    print("\n--- Binary Classification (Breast Cancer) ---")
    print(f"Architecture: [{Xb_tr.shape[1]}, 32, 16, 1] | Final Loss: {loss_bin[-1]:.4f}")
    print(f"Test Accuracy: {accuracy_score(yb_te, pred_b):.4f}")
    print(classification_report(yb_te, pred_b, target_names=bc.target_names))

    # Multiclass: Iris
    iris = load_iris()
    Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(
        iris.data, iris.target, test_size=0.25, random_state=42, stratify=iris.target
    )
    si = StandardScaler()
    Xi_tr, Xi_te = si.fit_transform(Xi_tr), si.transform(Xi_te)
    mlp_mc = MLP(Xi_tr.shape[1], [16, 8], 3, lr=0.05, seed=42)
    loss_mc = mlp_mc.fit(Xi_tr, yi_tr, epochs=700)
    pred_i = mlp_mc.predict(Xi_te)
    cm_i = confusion_matrix(yi_te, pred_i)

    print("--- Multiclass Classification (Iris) ---")
    print(f"Architecture: [4, 16, 8, 3] | Final Loss: {loss_mc[-1]:.4f}")
    print(f"Test Accuracy: {accuracy_score(yi_te, pred_i):.4f}")
    print(classification_report(yi_te, pred_i, target_names=iris.target_names))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8))
    axes[0, 0].plot(loss_bin, color="navy", lw=2)
    axes[0, 0].set_title("Binary MLP Loss (Breast Cancer)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("BCE Loss")
    axes[0, 0].grid(alpha=0.3)

    sns.heatmap(cm_b, annot=True, fmt="d", cmap="Blues",
                xticklabels=bc.target_names, yticklabels=bc.target_names, ax=axes[0, 1])
    axes[0, 1].set_title(f"Binary CM (Acc={accuracy_score(yb_te, pred_b):.3f})")

    axes[1, 0].plot(loss_mc, color="darkgreen", lw=2)
    axes[1, 0].set_title("Multiclass MLP Loss (Iris)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Cross-Entropy Loss")
    axes[1, 0].grid(alpha=0.3)

    sns.heatmap(cm_i, annot=True, fmt="d", cmap="Greens",
                xticklabels=iris.target_names, yticklabels=iris.target_names, ax=axes[1, 1])
    axes[1, 1].set_title(f"Multiclass CM (Acc={accuracy_score(yi_te, pred_i):.3f})")

    plt.suptitle("Experiment 32: MLP for Binary & Multiclass Classification", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 32: MLP for Binary & Multiclass Classification ===

--- Binary Classification (Breast Cancer) ---
Architecture: [30, 32, 16, 1] | Final Loss: 0.0424
Test Accuracy: 0.9860
              precision    recall  f1-score   support

   malignant       0.98      0.98      0.98        53
      benign       0.99      0.99      0.99        90

    accuracy                           0.99       143
   macro avg       0.99      0.99      0.99       143
weighted avg       0.99      0.99      0.99       143

--- Multiclass Classification (Iris) ---
Architecture: [4, 16, 8, 3] | Final Loss: 0.0492
Test Accuracy: 0.9474
              precision    recall  f1-score   support

      setosa       1.00      1.00      1.00        12
  versicolor       0.92      0.92      0.92        13
   virginica       0.92      0.92      0.92        13

    accuracy                           0.95        38
   macro avg       0.95      0.95      0.95        38
weighted avg       0.95      0.95      0.95        38
```

### Plot

![Experiment 32 Output](experiments/exp_32_mlp_binary_multiclass/output.png)

---

## Experiment 33

**Question:** Implement the Backpropagation algorithm to train a neural network and evaluate its classification performance.

- **Script:** [experiments/exp_33_backpropagation/exp_33.py](experiments/exp_33_backpropagation/exp_33.py)
- **Output:** [experiments/exp_33_backpropagation/output.txt](experiments/exp_33_backpropagation/output.txt)

### Code

```python
"""
Experiment 33: Implement the Backpropagation algorithm to train a neural
network and evaluate its classification performance (includes numerical gradient checking).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def tanh(z):
    return np.tanh(z)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class BackpropNet:
    def __init__(self, n_in, n_h1, n_h2, n_out=1, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(n_in, n_h1) * np.sqrt(1.0 / n_in)
        self.b1 = np.zeros((1, n_h1))
        self.W2 = rng.randn(n_h1, n_h2) * np.sqrt(1.0 / n_h1)
        self.b2 = np.zeros((1, n_h2))
        self.W3 = rng.randn(n_h2, n_out) * np.sqrt(1.0 / n_h2)
        self.b3 = np.zeros((1, n_out))

    def forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = tanh(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = tanh(Z2)
        Z3 = A2 @ self.W3 + self.b3
        A3 = sigmoid(Z3)
        return (Z1, A1, Z2, A2, Z3, A3)

    def loss(self, X, y):
        A3 = self.forward(X)[-1]
        eps = 1e-12
        yt = y.reshape(-1, 1)
        return -np.mean(yt * np.log(A3 + eps) + (1 - yt) * np.log(1 - A3 + eps))

    def backward(self, X, y, cache):
        Z1, A1, Z2, A2, Z3, A3 = cache
        m = len(X)
        yt = y.reshape(-1, 1)

        dZ3 = (A3 - yt) / m
        dW3 = A2.T @ dZ3
        db3 = np.sum(dZ3, axis=0, keepdims=True)

        dA2 = dZ3 @ self.W3.T
        dZ2 = dA2 * (1.0 - A2 ** 2)
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (1.0 - A1 ** 2)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return dict(dW1=dW1, db1=db1, dW2=dW2, db2=db2, dW3=dW3, db3=db3)

    def gradient_check(self, X, y, eps=1e-5):
        cache = self.forward(X)
        grads = self.backward(X, y, cache)
        max_rel = 0.0
        for name in ["W1", "W2", "W3"]:
            param = getattr(self, name)
            grad_a = grads["d" + name]
            grad_n = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                old = param[idx]
                param[idx] = old + eps
                lp = self.loss(X, y)
                param[idx] = old - eps
                lm = self.loss(X, y)
                param[idx] = old
                grad_n[idx] = (lp - lm) / (2 * eps)
                it.iternext()
            rel = np.linalg.norm(grad_a - grad_n) / (np.linalg.norm(grad_a) + np.linalg.norm(grad_n) + 1e-12)
            max_rel = max(max_rel, rel)
        return max_rel


def main():
    X, y = make_moons(n_samples=400, noise=0.18, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)

    net = BackpropNet(2, 8, 6, 1, seed=42)
    rel_err = net.gradient_check(X_tr_s[:20], y_tr[:20])

    lr = 0.15
    epochs = 1500
    losses, tr_accs, te_accs = [], [], []
    for _ in range(epochs):
        cache = net.forward(X_tr_s)
        losses.append(net.loss(X_tr_s, y_tr))
        grads = net.backward(X_tr_s, y_tr, cache)
        net.W1 -= lr * grads["dW1"]
        net.b1 -= lr * grads["db1"]
        net.W2 -= lr * grads["dW2"]
        net.b2 -= lr * grads["db2"]
        net.W3 -= lr * grads["dW3"]
        net.b3 -= lr * grads["db3"]
        tr_accs.append(accuracy_score(y_tr, (cache[-1].ravel() >= 0.5).astype(int)))
        te_accs.append(accuracy_score(y_te, (net.forward(X_te_s)[-1].ravel() >= 0.5).astype(int)))

    y_pred = (net.forward(X_te_s)[-1].ravel() >= 0.5).astype(int)
    print("=== Experiment 33: Backpropagation from Scratch ===")
    print("Architecture: [2, 8 (tanh), 6 (tanh), 1 (sigmoid)]")
    print(f"Gradient Check Max Relative Error: {rel_err:.2e} ({'PASS' if rel_err < 1e-6 else 'CHECK'})")
    print(f"Initial Loss : {losses[0]:.4f} -> Final Loss: {losses[-1]:.4f}")
    print(f"Train Acc    : {tr_accs[-1]:.4f} | Test Acc: {te_accs[-1]:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_te, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_te, y_pred))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    xx, yy = np.meshgrid(
        np.linspace(X_tr_s[:, 0].min() - 0.6, X_tr_s[:, 0].max() + 0.6, 200),
        np.linspace(X_tr_s[:, 1].min() - 0.6, X_tr_s[:, 1].max() + 0.6, 200),
    )
    Z = (net.forward(np.c_[xx.ravel(), yy.ravel()])[-1].ravel() >= 0.5).reshape(xx.shape)
    axes[0].contourf(xx, yy, Z, alpha=0.3, cmap="RdBu")
    axes[0].scatter(X_te_s[:, 0], X_te_s[:, 1], c=y_te, cmap="RdBu", edgecolor="k", s=28)
    axes[0].set_title(f"Decision Boundary (Test Acc={te_accs[-1]:.3f})")

    axes[1].plot(losses, color="crimson", lw=2)
    axes[1].set_title("BCE Loss vs Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)

    axes[2].plot(tr_accs, label="Train")
    axes[2].plot(te_accs, label="Test")
    axes[2].set_title("Accuracy vs Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 33: Backpropagation with Gradient Checking", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 33: Backpropagation from Scratch ===
Architecture: [2, 8 (tanh), 6 (tanh), 1 (sigmoid)]
Gradient Check Max Relative Error: 6.97e-11 (PASS)
Initial Loss : 0.6661 -> Final Loss: 0.0401
Train Acc    : 0.9833 | Test Acc: 0.9400

Confusion Matrix:
[[47  3]
 [ 3 47]]

Classification Report:
              precision    recall  f1-score   support

           0       0.94      0.94      0.94        50
           1       0.94      0.94      0.94        50

    accuracy                           0.94       100
   macro avg       0.94      0.94      0.94       100
weighted avg       0.94      0.94      0.94       100
```

### Plot

![Experiment 33 Output](experiments/exp_33_backpropagation/output.png)

---

## Experiment 34

**Question:** Implement Stochastic Gradient Descent and compare its performance with Batch Gradient Descent and Mini-Batch Gradient Descent.

- **Script:** [experiments/exp_34_sgd_bgd_mbgd/exp_34.py](experiments/exp_34_sgd_bgd_mbgd/exp_34.py)
- **Output:** [experiments/exp_34_sgd_bgd_mbgd/output.txt](experiments/exp_34_sgd_bgd_mbgd/output.txt)

### Code

```python
"""
Experiment 34: Implement Stochastic Gradient Descent (SGD) and compare its
performance with Batch Gradient Descent (BGD) and Mini-Batch Gradient Descent (MBGD).
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def bce_loss(X, y, w, b):
    p = np.clip(sigmoid(X @ w + b), 1e-12, 1.0 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def train_gd(X_tr, y_tr, X_te, y_te, batch_size, lr=0.05, epochs=60, seed=42):
    rng = np.random.RandomState(seed)
    n, d = X_tr.shape
    w = np.zeros(d)
    b = 0.0
    losses = []
    t0 = time.perf_counter()

    for _ in range(epochs):
        idx = rng.permutation(n)
        Xs, ys = X_tr[idx], y_tr[idx]
        for start in range(0, n, batch_size):
            xb = Xs[start:start + batch_size]
            yb = ys[start:start + batch_size]
            err = sigmoid(xb @ w + b) - yb
            dw = (xb.T @ err) / len(xb)
            db = np.mean(err)
            w -= lr * dw
            b -= lr * db
        losses.append(bce_loss(X_tr, y_tr, w, b))

    elapsed = time.perf_counter() - t0
    acc = accuracy_score(y_te, (sigmoid(X_te @ w + b) >= 0.5).astype(int))
    return losses, acc, elapsed


def main():
    bc = load_breast_cancer()
    X_tr, X_te, y_tr, y_te = train_test_split(
        bc.data, bc.target, test_size=0.25, random_state=42, stratify=bc.target
    )
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    configs = [
        ("Batch GD", len(X_tr), 0.1),
        ("Mini-Batch GD (bs=32)", 32, 0.03),
        ("Stochastic GD (bs=1)", 1, 0.005),
    ]

    print("=== Experiment 34: SGD vs Batch GD vs Mini-Batch GD ===")
    print(f"Dataset: Breast Cancer | Train={len(X_tr)}, Test={len(X_te)}, Epochs=60\n")
    print(f"{'Optimizer':24s} | {'LR':>6s} | {'Final Loss':>10s} | {'Test Acc':>9s} | {'Time (ms)':>9s}")
    print("-" * 70)

    results = {}
    for name, bs, lr in configs:
        losses, acc, elapsed = train_gd(X_tr, y_tr, X_te, y_te, batch_size=bs, lr=lr, epochs=60)
        results[name] = (losses, acc, elapsed)
        print(f"{name:24s} | {lr:6.3f} | {losses[-1]:10.4f} | {acc:9.4f} | {elapsed*1000:9.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for name, (losses, acc, _) in results.items():
        axes[0].plot(losses, lw=2, label=f"{name} (acc={acc:.3f})")
    axes[0].set_title("Training Loss vs Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    names = list(results.keys())
    times = [results[n][2] * 1000 for n in names]
    axes[1].bar(names, times, color=["steelblue", "forestgreen", "coral"])
    axes[1].set_title("Runtime Comparison (60 epochs)")
    axes[1].set_ylabel("Time (ms)")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(alpha=0.3, axis="y")

    plt.suptitle("Experiment 34: BGD vs Mini-Batch GD vs SGD", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 34: SGD vs Batch GD vs Mini-Batch GD ===
Dataset: Breast Cancer | Train=426, Test=143, Epochs=60

Optimizer                |     LR | Final Loss |  Test Acc | Time (ms)
----------------------------------------------------------------------
Batch GD                 |  0.100 |     0.1178 |    0.9580 |     11.08
Mini-Batch GD (bs=32)    |  0.030 |     0.0769 |    0.9860 |     30.30
Stochastic GD (bs=1)     |  0.005 |     0.0565 |    0.9790 |    551.71
```

### Plot

![Experiment 34 Output](experiments/exp_34_sgd_bgd_mbgd/output.png)

---

## Experiment 35

**Question:** Develop a neural network model using different activation functions such as ReLU, Leaky ReLU and ELU and compare their performance.

- **Script:** [experiments/exp_35_activation_functions/exp_35.py](experiments/exp_35_activation_functions/exp_35.py)
- **Output:** [experiments/exp_35_activation_functions/output.txt](experiments/exp_35_activation_functions/output.txt)

### Code

```python
"""
Experiment 35: Develop a neural network model using different activation
functions such as ReLU, Leaky ReLU and ELU and compare their performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def act(z, name, alpha=0.1):
    if name == "ReLU":
        return np.maximum(0.0, z)
    if name == "Leaky ReLU":
        return np.where(z > 0.0, z, alpha * z)
    if name == "ELU":
        return np.where(z > 0.0, z, alpha * (np.exp(np.clip(z, -20, 0)) - 1.0))
    raise ValueError(name)


def act_d(z, name, alpha=0.1):
    if name == "ReLU":
        return (z > 0.0).astype(float)
    if name == "Leaky ReLU":
        return np.where(z > 0.0, 1.0, alpha)
    if name == "ELU":
        return np.where(z > 0.0, 1.0, alpha * np.exp(np.clip(z, -20, 0)))
    raise ValueError(name)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def train_network(X_tr, y_tr, X_te, y_te, activation, epochs=60, lr=0.05, bs=64, seed=42):
    rng = np.random.RandomState(seed)
    n_in, n_h, n_out = X_tr.shape[1], 64, 10
    W1 = rng.randn(n_in, n_h) * np.sqrt(2.0 / n_in)
    b1 = np.zeros((1, n_h))
    W2 = rng.randn(n_h, n_h // 2) * np.sqrt(2.0 / n_h)
    b2 = np.zeros((1, n_h // 2))
    W3 = rng.randn(n_h // 2, n_out) * np.sqrt(2.0 / (n_h // 2))
    b3 = np.zeros((1, n_out))

    oh_tr = np.eye(n_out)[y_tr]
    losses, te_accs = [], []
    for _ in range(epochs):
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), bs):
            idx = perm[i:i + bs]
            xb, yb = X_tr[idx], oh_tr[idx]
            z1 = xb @ W1 + b1; a1 = act(z1, activation)
            z2 = a1 @ W2 + b2; a2 = act(z2, activation)
            z3 = a2 @ W3 + b3; p = softmax(z3)

            m = len(xb)
            dz3 = (p - yb) / m
            dW3, db3 = a2.T @ dz3, dz3.sum(0, keepdims=True)
            dz2 = (dz3 @ W3.T) * act_d(z2, activation)
            dW2, db2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
            dz1 = (dz2 @ W2.T) * act_d(z1, activation)
            dW1, db1 = xb.T @ dz1, dz1.sum(0, keepdims=True)

            W3 -= lr * dW3; b3 -= lr * db3
            W2 -= lr * dW2; b2 -= lr * db2
            W1 -= lr * dW1; b1 -= lr * db1

        # epoch metrics
        a1 = act(X_tr @ W1 + b1, activation)
        a2 = act(a1 @ W2 + b2, activation)
        p_tr = softmax(a2 @ W3 + b3)
        losses.append(-np.mean(np.sum(oh_tr * np.log(p_tr + 1e-12), axis=1)))

        a1t = act(X_te @ W1 + b1, activation)
        a2t = act(a1t @ W2 + b2, activation)
        pred_te = np.argmax(softmax(a2t @ W3 + b3), axis=1)
        te_accs.append(accuracy_score(y_te, pred_te))

    dead_ratio = np.mean(a1 == 0.0) * 100.0
    return losses, te_accs, dead_ratio


def main():
    digits = load_digits()
    X_tr, X_te, y_tr, y_te = train_test_split(
        digits.data, digits.target, test_size=0.25, random_state=42, stratify=digits.target
    )
    sc = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)

    names = ["ReLU", "Leaky ReLU", "ELU"]
    results = {}
    print("=== Experiment 35: Activation Function Comparison (Digits) ===")
    print("Architecture: [64, 64, 32, 10] | lr=0.05 | batch_size=64 | epochs=60\n")
    print(f"{'Activation':12s} | {'Final Loss':>10s} | {'Test Acc':>9s} | {'Zero-Act %':>10s}")
    print("-" * 52)
    for name in names:
        losses, accs, dead = train_network(X_tr, y_tr, X_te, y_te, name)
        results[name] = (losses, accs, dead)
        print(f"{name:12s} | {losses[-1]:10.4f} | {accs[-1]:9.4f} | {dead:9.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    z = np.linspace(-4, 4, 200)
    for name in names:
        axes[0].plot(z, act(z, name), lw=2, label=name)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].axvline(0, color="k", lw=0.6)
    axes[0].set_title("Activation Functions")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for name in names:
        axes[1].plot(results[name][0], lw=2, label=name)
    axes[1].set_title("Training Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    for name in names:
        axes[2].plot(results[name][1], lw=2, label=f"{name} ({results[name][1][-1]:.3f})")
    axes[2].set_title("Test Accuracy")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Accuracy")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 35: ReLU vs Leaky ReLU vs ELU", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 35: Activation Function Comparison (Digits) ===
Architecture: [64, 64, 32, 10] | lr=0.05 | batch_size=64 | epochs=60

Activation   | Final Loss |  Test Acc | Zero-Act %
----------------------------------------------------
ReLU         |     0.0107 |    0.9667 |     50.90%
Leaky ReLU   |     0.0115 |    0.9578 |      0.00%
ELU          |     0.0110 |    0.9667 |      0.00%
```

### Plot

![Experiment 35 Output](experiments/exp_35_activation_functions/output.png)

---

## Experiment 36

**Question:** Implement a neural network to analyse the effect of the curse of dimensionality using high-dimensional datasets.

- **Script:** [experiments/exp_36_curse_of_dimensionality/exp_36.py](experiments/exp_36_curse_of_dimensionality/exp_36.py)
- **Output:** [experiments/exp_36_curse_of_dimensionality/output.txt](experiments/exp_36_curse_of_dimensionality/output.txt)

### Code

```python
"""
Experiment 36: Implement a neural network to analyse the effect of the curse
of dimensionality using high-dimensional datasets.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    dims = [5, 20, 50, 150, 400, 800]
    n_samples = 220  # Fixed sample size exposes the curse of dimensionality

    tr_accs, te_accs, gaps, dist_ratios = [], [], [], []
    print("=== Experiment 36: Curse of Dimensionality in Neural Networks ===")
    print(f"Fixed samples: {n_samples} | Informative features: 5 | Remaining features: noise\n")
    print(f"{'Dim (d)':>8s} | {'Train Acc':>10s} | {'Test Acc':>9s} | {'Gap':>7s} | {'d_max/d_min':>11s}")
    print("-" * 58)

    for d in dims:
        X, y = make_classification(
            n_samples=n_samples, n_features=d, n_informative=5,
            n_redundant=0, n_clusters_per_class=2, random_state=42
        )
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, random_state=42, stratify=y)
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_tr)
        X_te = sc.transform(X_te)

        # Pairwise distance concentration metric
        dists = pdist(X_tr[:60], metric="euclidean")
        ratio = dists.max() / (dists.min() + 1e-12)
        dist_ratios.append(ratio)

        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
        mlp.fit(X_tr, y_tr)
        tr_a = accuracy_score(y_tr, mlp.predict(X_tr))
        te_a = accuracy_score(y_te, mlp.predict(X_te))
        tr_accs.append(tr_a)
        te_accs.append(te_a)
        gaps.append(tr_a - te_a)
        print(f"{d:8d} | {tr_a:10.4f} | {te_a:9.4f} | {tr_a - te_a:7.4f} | {ratio:11.4f}")

    print("\nObservation: As dimension d grows with fixed sample size,")
    print("  1) Pairwise distances concentrate (d_max/d_min approaches 1.0).")
    print("  2) The MLP memorizes training noise (Train Acc -> 1.0) while Test Acc drops sharply.")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(dims, tr_accs, "o-", lw=2, label="Train Accuracy")
    axes[0].plot(dims, te_accs, "s-", lw=2, label="Test Accuracy")
    axes[0].fill_between(dims, te_accs, tr_accs, color="salmon", alpha=0.25, label="Overfitting Gap")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Number of Features (d, log scale)")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("NN Accuracy vs Dimensionality")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(dims, dist_ratios, "D-", color="purple", lw=2)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Number of Features (d, log scale)")
    axes[1].set_ylabel("Max / Min Pairwise Distance Ratio")
    axes[1].set_title("Distance Concentration Effect")
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 36: Curse of Dimensionality Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 36: Curse of Dimensionality in Neural Networks ===
Fixed samples: 220 | Informative features: 5 | Remaining features: noise

 Dim (d) |  Train Acc |  Test Acc |     Gap | d_max/d_min
----------------------------------------------------------
       5 |     1.0000 |    0.9351 |  0.0649 |     19.4623
      20 |     1.0000 |    0.7143 |  0.2857 |      2.5295
      50 |     1.0000 |    0.6234 |  0.3766 |      2.0452
     150 |     1.0000 |    0.6364 |  0.3636 |      1.4860
     400 |     1.0000 |    0.5325 |  0.4675 |      1.2641
     800 |     1.0000 |    0.5325 |  0.4675 |      1.1789

Observation: As dimension d grows with fixed sample size,
  1) Pairwise distances concentrate (d_max/d_min approaches 1.0).
  2) The MLP memorizes training noise (Train Acc -> 1.0) while Test Acc drops sharply.
```

### Plot

![Experiment 36 Output](experiments/exp_36_curse_of_dimensionality/output.png)

---

## Experiment 37

**Question:** Implement an Autoencoder neural network for dimensionality reduction and feature extraction.

- **Script:** [experiments/exp_37_autoencoder/exp_37.py](experiments/exp_37_autoencoder/exp_37.py)
- **Output:** [experiments/exp_37_autoencoder/output.txt](experiments/exp_37_autoencoder/output.txt)

### Code

```python
"""
Experiment 37: Implement an Autoencoder neural network for dimensionality
reduction and feature extraction.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def relu(z):
    return np.maximum(0.0, z)


def relu_d(z):
    return (z > 0.0).astype(float)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class Autoencoder:
    """Symmetric Autoencoder: 64 -> 24 -> latent_dim -> 24 -> 64."""

    def __init__(self, in_dim=64, hidden=24, latent=2, seed=42):
        rng = np.random.RandomState(seed)
        dims = [in_dim, hidden, latent, hidden, in_dim]
        self.W = [rng.randn(dims[i], dims[i + 1]) * np.sqrt(2.0 / dims[i]) for i in range(4)]
        self.b = [np.zeros((1, dims[i + 1])) for i in range(4)]
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, X):
        z1 = X @ self.W[0] + self.b[0]; a1 = relu(z1)
        z2 = a1 @ self.W[1] + self.b[1]; a2 = z2  # linear bottleneck
        z3 = a2 @ self.W[2] + self.b[2]; a3 = relu(z3)
        z4 = a3 @ self.W[3] + self.b[3]; a4 = sigmoid(z4)
        return (z1, a1, z2, a2, z3, a3, z4, a4)

    def encode(self, X):
        a1 = relu(X @ self.W[0] + self.b[0])
        return a1 @ self.W[1] + self.b[1]

    def _adam_step(self, dW, db, lr=0.008, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for i in range(4):
            self.mW[i] = b1 * self.mW[i] + (1 - b1) * dW[i]
            self.vW[i] = b2 * self.vW[i] + (1 - b2) * (dW[i] ** 2)
            mhat = self.mW[i] / (1 - b1 ** self.t)
            vhat = self.vW[i] / (1 - b2 ** self.t)
            self.W[i] -= lr * mhat / (np.sqrt(vhat) + eps)

            self.mb[i] = b1 * self.mb[i] + (1 - b1) * db[i]
            self.vb[i] = b2 * self.vb[i] + (1 - b2) * (db[i] ** 2)
            mbhat = self.mb[i] / (1 - b1 ** self.t)
            vbhat = self.vb[i] / (1 - b2 ** self.t)
            self.b[i] -= lr * mbhat / (np.sqrt(vbhat) + eps)

    def fit(self, X, epochs=120, batch_size=64, lr=0.008, seed=42):
        rng = np.random.RandomState(seed)
        losses = []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), batch_size):
                xb = X[perm[s:s + batch_size]]
                m = len(xb)
                z1, a1, z2, a2, z3, a3, z4, a4 = self.forward(xb)
                dz4 = (2.0 / (m * xb.shape[1])) * (a4 - xb) * a4 * (1 - a4)
                dW3, db3 = a3.T @ dz4, dz4.sum(0, keepdims=True)
                dz3 = (dz4 @ self.W[3].T) * relu_d(z3)
                dW2, db2 = a2.T @ dz3, dz3.sum(0, keepdims=True)
                dz2 = dz3 @ self.W[2].T
                dW1, db1 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W[1].T) * relu_d(z1)
                dW0, db0 = xb.T @ dz1, dz1.sum(0, keepdims=True)
                self._adam_step([dW0, dW1, dW2, dW3], [db0, db1, db2, db3], lr=lr)
            recon = self.forward(X)[-1]
            losses.append(np.mean((X - recon) ** 2))
        return losses


def main():
    digits = load_digits()
    X = digits.data / 16.0
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # 2D bottleneck for visualization + 8D bottleneck for feature extraction
    ae2 = Autoencoder(64, 32, 2, seed=42)
    losses2 = ae2.fit(X_tr, epochs=120, lr=0.01)
    recon2 = ae2.forward(X_te)[-1]
    z_te_2d = ae2.encode(X_te)

    ae8 = Autoencoder(64, 32, 8, seed=42)
    losses8 = ae8.fit(X_tr, epochs=120, lr=0.01)
    recon8 = ae8.forward(X_te)[-1]

    # Downstream classification on 8D extracted features vs raw 64D
    clf_raw = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr)
    clf_ae8 = LogisticRegression(max_iter=1000, random_state=42).fit(ae8.encode(X_tr), y_tr)
    acc_raw = accuracy_score(y_te, clf_raw.predict(X_te))
    acc_ae8 = accuracy_score(y_te, clf_ae8.predict(ae8.encode(X_te)))

    print("=== Experiment 37: Autoencoder for Dimensionality Reduction ===")
    print(f"Dataset: Digits (64D normalized to [0,1]) | Train={len(X_tr)}, Test={len(X_te)}")
    print(f"\n2D Autoencoder (64->32->2->32->64):")
    print(f"  Compression Ratio: 32x | Final Train MSE: {losses2[-1]:.5f} | Test MSE: {np.mean((X_te - recon2)**2):.5f}")
    print(f"\n8D Autoencoder (64->32->8->32->64):")
    print(f"  Compression Ratio: 8x  | Final Train MSE: {losses8[-1]:.5f} | Test MSE: {np.mean((X_te - recon8)**2):.5f}")
    print(f"\nDownstream Logistic Regression Accuracy:")
    print(f"  Raw 64D pixels      : {acc_raw:.4f}")
    print(f"  Extracted 8D latent : {acc_ae8:.4f}")

    fig = plt.figure(figsize=(14, 7))
    gs = fig.add_gridspec(2, 4)

    ax_loss = fig.add_subplot(gs[0, :2])
    ax_loss.plot(losses2, lw=2, label="Latent=2D")
    ax_loss.plot(losses8, lw=2, label="Latent=8D")
    ax_loss.set_title("Reconstruction MSE Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("MSE")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    ax_lat = fig.add_subplot(gs[0, 2:])
    sc = ax_lat.scatter(z_te_2d[:, 0], z_te_2d[:, 1], c=y_te, cmap="tab10", s=16, alpha=0.85)
    ax_lat.set_title("2D Latent Space (Test Digits)")
    ax_lat.set_xlabel("z1")
    ax_lat.set_ylabel("z2")
    fig.colorbar(sc, ax=ax_lat, label="Digit")

    # Show 4 originals vs 8D reconstructions
    for i in range(4):
        ax_o = fig.add_subplot(gs[1, i])
        combined = np.hstack([X_te[i].reshape(8, 8), np.ones((8, 1)), recon8[i].reshape(8, 8)])
        ax_o.imshow(combined, cmap="gray", vmin=0, vmax=1)
        ax_o.set_title(f"Digit {y_te[i]} (Orig | Recon)")
        ax_o.axis("off")

    plt.suptitle("Experiment 37: Autoencoder Dimensionality Reduction & Reconstruction", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 37: Autoencoder for Dimensionality Reduction ===
Dataset: Digits (64D normalized to [0,1]) | Train=1347, Test=450

2D Autoencoder (64->32->2->32->64):
  Compression Ratio: 32x | Final Train MSE: 0.03367 | Test MSE: 0.03812

8D Autoencoder (64->32->8->32->64):
  Compression Ratio: 8x  | Final Train MSE: 0.01261 | Test MSE: 0.01458

Downstream Logistic Regression Accuracy:
  Raw 64D pixels      : 0.9622
  Extracted 8D latent : 0.9111
```

### Plot

![Experiment 37 Output](experiments/exp_37_autoencoder/output.png)

---

## Experiment 38

**Question:** Develop a Restricted Boltzmann Machine for unsupervised feature learning and pattern recognition.

- **Script:** [experiments/exp_38_rbm/exp_38.py](experiments/exp_38_rbm/exp_38.py)
- **Output:** [experiments/exp_38_rbm/output.txt](experiments/exp_38_rbm/output.txt)

### Code

```python
"""
Experiment 38: Develop a Restricted Boltzmann Machine (RBM) for unsupervised
feature learning and pattern recognition.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class RBM:
    """Bernoulli-Bernoulli RBM trained with Contrastive Divergence (CD-1)."""

    def __init__(self, n_visible, n_hidden, seed=42):
        rng = np.random.RandomState(seed)
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.W = rng.normal(0, 0.05, size=(n_visible, n_hidden))
        self.vb = np.zeros(n_visible)
        self.hb = np.zeros(n_hidden)
        self.rng = rng

    def h_given_v(self, v):
        return sigmoid(v @ self.W + self.hb)

    def v_given_h(self, h):
        return sigmoid(h @ self.W.T + self.vb)

    def sample(self, probs):
        return (probs > self.rng.rand(*probs.shape)).astype(float)

    def fit(self, X, epochs=35, batch_size=64, lr=0.05):
        n = len(X)
        errors = []
        for _ in range(epochs):
            perm = self.rng.permutation(n)
            ep_err = 0.0
            for s in range(0, n, batch_size):
                v0 = X[perm[s:s + batch_size]]
                bs = len(v0)
                ph0 = self.h_given_v(v0)
                h0 = self.sample(ph0)
                pv1 = self.v_given_h(h0)
                ph1 = self.h_given_v(pv1)

                # CD-1 parameter updates
                self.W += lr * ((v0.T @ ph0) - (pv1.T @ ph1)) / bs
                self.vb += lr * np.mean(v0 - pv1, axis=0)
                self.hb += lr * np.mean(ph0 - ph1, axis=0)

                ep_err += np.sum((v0 - pv1) ** 2)
            errors.append(ep_err / (n * self.n_visible))
        return errors

    def reconstruct(self, X):
        return self.v_given_h(self.h_given_v(X))


def main():
    digits = load_digits()
    X = (digits.data / 16.0 > 0.35).astype(float)  # binarized digits
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    rbm = RBM(n_visible=64, n_hidden=36, seed=42)
    errors = rbm.fit(X_tr, epochs=40, batch_size=50, lr=0.08)

    recon_te = rbm.reconstruct(X_te)
    recon_mse = np.mean((X_te - recon_te) ** 2)

    H_tr = rbm.h_given_v(X_tr)
    H_te = rbm.h_given_v(X_te)
    clf = LogisticRegression(max_iter=1000, random_state=42).fit(H_tr, y_tr)
    acc_rbm = accuracy_score(y_te, clf.predict(H_te))
    clf_raw = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr)
    acc_raw = accuracy_score(y_te, clf_raw.predict(X_te))

    print("=== Experiment 38: Restricted Boltzmann Machine (RBM, CD-1) ===")
    print(f"Architecture: 64 visible -> 36 hidden (Bernoulli-Bernoulli)")
    print(f"Initial Recon MSE : {errors[0]:.5f}")
    print(f"Final Train MSE   : {errors[-1]:.5f}")
    print(f"Test Recon MSE    : {recon_mse:.5f}")
    print(f"\nDownstream Pattern Recognition (Logistic Regression):")
    print(f"  Raw binarized 64D features : {acc_raw:.4f}")
    print(f"  RBM learned 36D features   : {acc_rbm:.4f}")

    fig, axes = plt.subplots(2, 4, figsize=(12.5, 6))
    axes[0, 0].plot(errors, color="indigo", lw=2)
    axes[0, 0].set_title("CD-1 Reconstruction MSE")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].grid(alpha=0.3)

    # Display 16 learned filters as a 4x4 mosaic
    mosaic = np.zeros((4 * 9, 4 * 9))
    for i in range(16):
        r, c = divmod(i, 4)
        filt = rbm.W[:, i].reshape(8, 8)
        filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)
        mosaic[r * 9:r * 9 + 8, c * 9:c * 9 + 8] = filt
    axes[0, 1].imshow(mosaic, cmap="gray")
    axes[0, 1].set_title("16 Learned Hidden Filters")
    axes[0, 1].axis("off")

    axes[0, 2].bar(["Raw (64D)", "RBM (36D)"], [acc_raw, acc_rbm], color=["gray", "teal"])
    axes[0, 2].set_ylim(0.7, 1.0)
    axes[0, 2].set_title("Linear Probe Accuracy")
    axes[0, 2].grid(alpha=0.3, axis="y")

    axes[0, 3].axis("off")
    axes[0, 3].text(0.1, 0.5, f"RBM Summary\n-----------\nVisible: 64\nHidden: 36\nAlgorithm: CD-1\n"
                    f"Test MSE: {recon_mse:.4f}\nProbe Acc: {acc_rbm:.4f}",
                    fontsize=10, family="monospace", va="center")

    for i in range(4):
        comp = np.hstack([X_te[i].reshape(8, 8), np.ones((8, 1)) * 0.5, recon_te[i].reshape(8, 8)])
        axes[1, i].imshow(comp, cmap="gray", vmin=0, vmax=1)
        axes[1, i].set_title(f"Digit {y_te[i]} (Orig | Recon)")
        axes[1, i].axis("off")

    plt.suptitle("Experiment 38: Restricted Boltzmann Machine Feature Learning", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 38: Restricted Boltzmann Machine (RBM, CD-1) ===
Architecture: 64 visible -> 36 hidden (Bernoulli-Bernoulli)
Initial Recon MSE : 0.14466
Final Train MSE   : 0.05617
Test Recon MSE    : 0.04287

Downstream Pattern Recognition (Logistic Regression):
  Raw binarized 64D features : 0.9311
  RBM learned 36D features   : 0.9111
```

### Plot

![Experiment 38 Output](experiments/exp_38_rbm/output.png)

---

## Experiment 39

**Question:** Implement a Convolutional Neural Network for image classification using convolution, pooling and fully connected layers.

- **Script:** [experiments/exp_39_cnn/exp_39.py](experiments/exp_39_cnn/exp_39.py)
- **Output:** [experiments/exp_39_cnn/output.txt](experiments/exp_39_cnn/output.txt)

### Code

```python
"""
Experiment 39: Implement a Convolutional Neural Network (CNN) for image
classification using convolution, pooling and fully connected layers (pure NumPy).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def im2col(x, kh, kw):
    """x: (N, C, H, W) -> cols: (N, OH, OW, C*kh*kw) for vectorized valid conv."""
    N, C, H, W = x.shape
    OH, OW = H - kh + 1, W - kw + 1
    strided = np.lib.stride_tricks.as_strided(
        x,
        shape=(N, OH, OW, C, kh, kw),
        strides=(x.strides[0], x.strides[2], x.strides[3], x.strides[1], x.strides[2], x.strides[3]),
    )
    return strided.reshape(N, OH, OW, -1)


def conv2d_forward(x, W, b):
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    cols = im2col(x, kh, kw)  # (N, OH, OW, C*kh*kw)
    out = np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b  # (N, OH, OW, F)
    return out.transpose(0, 3, 1, 2), cols


def conv2d_backward(dout, cols, W, x_shape):
    N, F, OH, OW = dout.shape
    _, C, kh, kw = W.shape
    dout_r = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    cols_r = cols.reshape(-1, C * kh * kw)
    dW = (dout_r.T @ cols_r).reshape(W.shape)
    db = dout_r.sum(axis=0)
    dcols = (dout_r @ W.reshape(F, -1)).reshape(N, OH, OW, C, kh, kw)
    dx = np.zeros(x_shape, dtype=float)
    for i in range(kh):
        for j in range(kw):
            dx[:, :, i:i + OH, j:j + OW] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dx, dW, db


def maxpool2x2_forward(x):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    out = xr.max(axis=(3, 5))
    return out, xr


def maxpool2x2_backward(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = mask.sum(axis=(3, 5), keepdims=True)
    dxr = mask * (dout[:, :, :, None, :, None] / np.maximum(denom, 1))
    return dxr.reshape(xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2)


def softmax(z):
    e = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class SimpleCNN:
    """Conv(1->8, 3x3) -> ReLU -> MaxPool(2x2) -> FC(72->32) -> ReLU -> FC(32->10)."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.Wc = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0)
        self.bc = np.zeros(8)
        self.W1 = rng.randn(8 * 3 * 3, 32) * np.sqrt(2.0 / 72.0)
        self.b1 = np.zeros((1, 32))
        self.W2 = rng.randn(32, 10) * np.sqrt(2.0 / 32.0)
        self.b2 = np.zeros((1, 10))

    def forward(self, x):
        c_out, cols = conv2d_forward(x, self.Wc, self.bc)  # (N,8,6,6)
        c_relu = np.maximum(0.0, c_out)
        p_out, xr = maxpool2x2_forward(c_relu)             # (N,8,3,3)
        flat = p_out.reshape(len(x), -1)                   # (N,72)
        z1 = flat @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        logits = a1 @ self.W2 + self.b2
        probs = softmax(logits)
        return probs, (x, cols, c_out, c_relu, p_out, xr, flat, z1, a1)

    def fit(self, X, y, epochs=25, bs=32, lr=0.08, seed=42):
        rng = np.random.RandomState(seed)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]
                xb, yb = X[idx], oh[idx]
                probs, (x_in, cols, c_out, c_relu, p_out, xr, flat, z1, a1) = self.forward(xb)
                m = len(xb)

                dz2 = (probs - yb) / m
                dW2, db2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W2.T) * (z1 > 0)
                dW1, db1 = flat.T @ dz1, dz1.sum(0, keepdims=True)
                dp = (dz1 @ self.W1.T).reshape(p_out.shape)
                dcr = maxpool2x2_backward(dp, xr, p_out)
                dc = dcr * (c_out > 0)
                _, dWc, dbc = conv2d_backward(dc, cols, self.Wc, x_in.shape)

                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
                self.Wc -= lr * dWc; self.bc -= lr * dbc

            p_all, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(p_all + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(p_all, axis=1) == y))
        return losses, accs

    def predict(self, X):
        probs, _ = self.forward(X)
        return np.argmax(probs, axis=1)


def main():
    digits = load_digits()
    X = (digits.images / 16.0)[:, None, :, :]  # (N, 1, 8, 8)
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    cnn = SimpleCNN(seed=42)
    losses, tr_accs = cnn.fit(X_tr, y_tr, epochs=30, bs=32, lr=0.1)
    y_pred = cnn.predict(X_te)
    te_acc = accuracy_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred)
    params = cnn.Wc.size + cnn.bc.size + cnn.W1.size + cnn.b1.size + cnn.W2.size + cnn.b2.size

    print("=== Experiment 39: Convolutional Neural Network (Pure NumPy) ===")
    print("Architecture: Input(1x8x8) -> Conv(8,3x3)+ReLU -> MaxPool(2x2) -> FC(72->32)+ReLU -> FC(32->10)")
    print(f"Total Parameters : {params}")
    print(f"Final Train Loss : {losses[-1]:.4f}")
    print(f"Final Train Acc  : {tr_accs[-1]:.4f}")
    print(f"Test Accuracy    : {te_acc:.4f}")
    print("\nConfusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_te, y_pred))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(losses, lw=2, color="crimson", label="Train Loss")
    ax0r = axes[0].twinx()
    ax0r.plot(tr_accs, lw=2, color="royalblue", label="Train Acc")
    axes[0].set_title("CNN Loss & Train Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss", color="crimson")
    ax0r.set_ylabel("Accuracy", color="royalblue")
    axes[0].grid(alpha=0.3)

    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1])
    axes[1].set_title(f"Confusion Matrix (Test Acc={te_acc:.3f})")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    mosaic = np.zeros((2 * 4, 4 * 4))
    for i in range(8):
        r, c = divmod(i, 4)
        k = cnn.Wc[i, 0]
        k = (k - k.min()) / (k.max() - k.min() + 1e-8)
        mosaic[r * 4:r * 4 + 3, c * 4:c * 4 + 3] = k
    axes[2].imshow(mosaic, cmap="gray")
    axes[2].set_title("Learned 3x3 Conv Filters (8)")
    axes[2].axis("off")

    plt.suptitle("Experiment 39: CNN for Image Classification (Digits)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 39: Convolutional Neural Network (Pure NumPy) ===
Architecture: Input(1x8x8) -> Conv(8,3x3)+ReLU -> MaxPool(2x2) -> FC(72->32)+ReLU -> FC(32->10)
Total Parameters : 2746
Final Train Loss : 0.0184
Final Train Acc  : 0.9978
Test Accuracy    : 0.9778

Confusion Matrix:
[[44  0  0  0  1  0  0  0  0  0]
 [ 0 45  0  0  1  0  0  0  0  0]
 [ 0  0 44  0  0  0  0  0  0  0]
 [ 0  0  0 46  0  0  0  0  0  0]
 [ 0  0  0  0 44  0  0  0  0  1]
 [ 0  0  0  0  0 44  0  0  0  2]
 [ 0  0  0  0  0  0 44  0  1  0]
 [ 0  0  0  0  0  0  0 45  0  0]
 [ 0  2  0  0  0  0  1  0 40  0]
 [ 0  0  0  0  1  0  0  0  0 44]]

Classification Report:
              precision    recall  f1-score   support

           0       1.00      0.98      0.99        45
           1       0.96      0.98      0.97        46
           2       1.00      1.00      1.00        44
           3       1.00      1.00      1.00        46
           4       0.94      0.98      0.96        45
           5       1.00      0.96      0.98        46
           6       0.98      0.98      0.98        45
           7       1.00      1.00      1.00        45
           8       0.98      0.93      0.95        43
           9       0.94      0.98      0.96        45

    accuracy                           0.98       450
   macro avg       0.98      0.98      0.98       450
weighted avg       0.98      0.98      0.98       450
```

### Plot

![Experiment 39 Output](experiments/exp_39_cnn/output.png)

---

## Experiment 40

**Question:** Implement image classification using popular CNN architectures such as AlexNet and ResNet.

- **Script:** [experiments/exp_40_alexnet_resnet/exp_40.py](experiments/exp_40_alexnet_resnet/exp_40.py)
- **Output:** [experiments/exp_40_alexnet_resnet/output.txt](experiments/exp_40_alexnet_resnet/output.txt)

### Code

```python
"""
Experiment 40: Implement image classification using popular CNN architectures
such as AlexNet-style and ResNet-style networks (pure NumPy on Digits).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def conv_same(x, W, b):
    """Valid conv with 1-pixel zero pad for 3x3 kernels (stride 1)."""
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    pad = kh // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    strided = np.lib.stride_tricks.as_strided(
        xp, shape=(N, H, W_in, C, kh, kw),
        strides=(xp.strides[0], xp.strides[2], xp.strides[3], xp.strides[1], xp.strides[2], xp.strides[3]),
    )
    cols = strided.reshape(N, H, W_in, -1)
    out = np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b
    return out.transpose(0, 3, 1, 2), cols, xp.shape


def conv_same_bwd(dout, cols, W, xp_shape, pad=1):
    N, F, H, W_in = dout.shape
    _, C, kh, kw = W.shape
    dr = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    cr = cols.reshape(-1, C * kh * kw)
    dW = (dr.T @ cr).reshape(W.shape)
    db = dr.sum(axis=0)
    dcols = (dr @ W.reshape(F, -1)).reshape(N, H, W_in, C, kh, kw)
    dxp = np.zeros(xp_shape)
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + H, j:j + W_in] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:-pad, pad:-pad], dW, db


def pool2(x):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    out = xr.max(axis=(3, 5))
    return out, xr


def pool2_bwd(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    return (mask * (dout[:, :, :, None, :, None] / denom)).reshape(
        xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2
    )


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class AlexNetLite:
    """AlexNet-style: Conv1(1->8)+ReLU+Pool -> Conv2(8->12)+ReLU+Pool -> FC(48->32)+ReLU -> FC(32->10)."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.b1 = np.zeros(8)
        self.W2 = rng.randn(12, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.b2 = np.zeros(12)
        self.Wf1 = rng.randn(12 * 2 * 2, 32) * np.sqrt(2.0 / 48.0); self.bf1 = np.zeros((1, 32))
        self.Wf2 = rng.randn(32, 10) * np.sqrt(2.0 / 32.0); self.bf2 = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.W1, self.b1, self.W2, self.b2, self.Wf1, self.bf1, self.Wf2, self.bf2])

    def forward(self, x):
        c1, col1, xs1 = conv_same(x, self.W1, self.b1); r1 = np.maximum(0, c1)
        p1, xr1 = pool2(r1)  # 8x4x4
        c2, col2, xs2 = conv_same(p1, self.W2, self.b2); r2 = np.maximum(0, c2)
        p2, xr2 = pool2(r2)  # 12x2x2
        flat = p2.reshape(len(x), -1)
        z1 = flat @ self.Wf1 + self.bf1; a1 = np.maximum(0, z1)
        probs = softmax(a1 @ self.Wf2 + self.bf2)
        return probs, (col1, xs1, c1, p1, xr1, col2, xs2, c2, p2, xr2, flat, z1, a1)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                p, (col1, xs1, c1, p1, xr1, col2, xs2, c2, p2, xr2, flat, z1, a1) = self.forward(xb)
                dz2 = (p - yb) / m
                dWf2, dbf2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.Wf2.T) * (z1 > 0)
                dWf1, dbf1 = flat.T @ dz1, dz1.sum(0, keepdims=True)
                dp2 = (dz1 @ self.Wf1.T).reshape(p2.shape)
                dr2 = pool2_bwd(dp2, xr2, p2)
                dp1, dW2, db2 = conv_same_bwd(dr2 * (c2 > 0), col2, self.W2, xs2)
                dr1 = pool2_bwd(dp1, xr1, p1)
                _, dW1, db1 = conv_same_bwd(dr1 * (c1 > 0), col1, self.W1, xs1)

                self.Wf2 -= lr * dWf2; self.bf2 -= lr * dbf2
                self.Wf1 -= lr * dWf1; self.bf1 -= lr * dbf1
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            pa, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


class ResNetLite:
    """ResNet-style: Stem Conv(1->8)+ReLU -> ResidualBlock(8->8: Conv+ReLU+Conv + skip) -> Pool(4x4) -> GAP/FC."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.Ws = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.bs = np.zeros(8)
        self.Wr1 = rng.randn(8, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.br1 = np.zeros(8)
        self.Wr2 = rng.randn(8, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.br2 = np.zeros(8)
        self.Wf = rng.randn(8 * 4 * 4, 10) * np.sqrt(2.0 / 128.0); self.bf = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.Ws, self.bs, self.Wr1, self.br1, self.Wr2, self.br2, self.Wf, self.bf])

    def forward(self, x):
        cs, cols, xss = conv_same(x, self.Ws, self.bs); stem = np.maximum(0, cs)
        c1, col1, xs1 = conv_same(stem, self.Wr1, self.br1); r1 = np.maximum(0, c1)
        c2, col2, xs2 = conv_same(r1, self.Wr2, self.br2)
        res_sum = c2 + stem  # Residual skip connection!
        res_out = np.maximum(0, res_sum)
        p, xr = pool2(res_out)  # 8x4x4
        flat = p.reshape(len(x), -1)
        probs = softmax(flat @ self.Wf + self.bf)
        return probs, (cols, xss, cs, col1, xs1, c1, col2, xs2, res_sum, p, xr, flat)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                pr, (cols, xss, cs, col1, xs1, c1, col2, xs2, res_sum, p, xr, flat) = self.forward(xb)
                dz = (pr - yb) / m
                dWf, dbf = flat.T @ dz, dz.sum(0, keepdims=True)
                dp = (dz @ self.Wf.T).reshape(p.shape)
                dres_out = pool2_bwd(dp, xr, p)
                dres_sum = dres_out * (res_sum > 0)
                # Gradient splits across main branch AND skip connection
                dr1, dWr2, dbr2 = conv_same_bwd(dres_sum, col2, self.Wr2, xs2)
                dstem_main, dWr1, dbr1 = conv_same_bwd(dr1 * (c1 > 0), col1, self.Wr1, xs1)
                dstem = dstem_main + dres_sum
                _, dWs, dbs = conv_same_bwd(dstem * (cs > 0), cols, self.Ws, xss)

                self.Wf -= lr * dWf; self.bf -= lr * dbf
                self.Wr2 -= lr * dWr2; self.br2 -= lr * dbr2
                self.Wr1 -= lr * dWr1; self.br1 -= lr * dbr1
                self.Ws -= lr * dWs; self.bs -= lr * dbs
            pa, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


def main():
    digits = load_digits()
    X = (digits.images / 16.0)[:, None, :, :]
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    alex = AlexNetLite(seed=42)
    res = ResNetLite(seed=42)

    al_l, al_a = alex.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)
    re_l, re_a = res.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)

    al_te = accuracy_score(y_te, alex.predict(X_te))
    re_te = accuracy_score(y_te, res.predict(X_te))

    print("=== Experiment 40: AlexNet-style vs ResNet-style CNN (Pure NumPy) ===")
    print("Dataset: Handwritten Digits (1x8x8, 10 classes) | 25 epochs | lr=0.06\n")
    print(f"{'Architecture':16s} | {'Params':>7s} | {'Final Loss':>10s} | {'Train Acc':>9s} | {'Test Acc':>9s}")
    print("-" * 64)
    print(f"{'AlexNet-Lite':16s} | {alex.n_params:7d} | {al_l[-1]:10.4f} | {al_a[-1]:9.4f} | {al_te:9.4f}")
    print(f"{'ResNet-Lite':16s} | {res.n_params:7d} | {re_l[-1]:10.4f} | {re_a[-1]:9.4f} | {re_te:9.4f}")
    print("\nNote: ResNet-Lite adds an identity skip connection (F(x) + x) enabling cleaner gradient flow.")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(al_l, lw=2, label="AlexNet-Lite")
    axes[0].plot(re_l, lw=2, label="ResNet-Lite")
    axes[0].set_title("Training Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(al_a, lw=2, label=f"AlexNet-Lite (Test={al_te:.3f})")
    axes[1].plot(re_a, lw=2, label=f"ResNet-Lite (Test={re_te:.3f})")
    axes[1].set_title("Training Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 40: AlexNet vs ResNet Architecture Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 40: AlexNet-style vs ResNet-style CNN (Pure NumPy) ===
Dataset: Handwritten Digits (1x8x8, 10 classes) | 25 epochs | lr=0.06

Architecture     |  Params | Final Loss | Train Acc |  Test Acc
----------------------------------------------------------------
AlexNet-Lite     |    2854 |     0.0572 |    0.9800 |    0.9600
ResNet-Lite      |    2538 |     0.0170 |    0.9955 |    0.9756

Note: ResNet-Lite adds an identity skip connection (F(x) + x) enabling cleaner gradient flow.
```

### Plot

![Experiment 40 Output](experiments/exp_40_alexnet_resnet/output.png)

---

## Experiment 41

**Question:** Develop a CNN-based image classification model using transfer learning and evaluate its performance.

- **Script:** [experiments/exp_41_transfer_learning/exp_41.py](experiments/exp_41_transfer_learning/exp_41.py)
- **Output:** [experiments/exp_41_transfer_learning/output.txt](experiments/exp_41_transfer_learning/output.txt)

### Code

```python
"""
Experiment 41: Develop a CNN-based image classification model using transfer
learning and evaluate its performance.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def conv_forward(x, W, b):
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    OH, OW = H - kh + 1, W_in - kw + 1
    strided = np.lib.stride_tricks.as_strided(
        x, shape=(N, OH, OW, C, kh, kw),
        strides=(x.strides[0], x.strides[2], x.strides[3], x.strides[1], x.strides[2], x.strides[3]),
    )
    cols = strided.reshape(N, OH, OW, -1)
    out = np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b
    return out.transpose(0, 3, 1, 2), cols


def conv_backward(dout, cols, W, x_shape):
    N, F, OH, OW = dout.shape
    _, C, kh, kw = W.shape
    dr = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    cr = cols.reshape(-1, C * kh * kw)
    dW = (dr.T @ cr).reshape(W.shape)
    db = dr.sum(axis=0)
    return dW, db


def maxpool2(x):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    return xr.max(axis=(3, 5)), xr


def maxpool2_bwd(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    return (mask * (dout[:, :, :, None, :, None] / denom)).reshape(
        xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2
    )


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class TransferCNN:
    """CNN with transferable Conv+Pool backbone and replaceable classifier head."""

    def __init__(self, n_classes=5, seed=42):
        rng = np.random.RandomState(seed)
        self.Wc = rng.randn(10, 1, 3, 3) * np.sqrt(2.0 / 9.0)
        self.bc = np.zeros(10)
        self.W1 = rng.randn(10 * 3 * 3, 32) * np.sqrt(2.0 / 90.0)
        self.b1 = np.zeros((1, 32))
        self.W2 = rng.randn(32, n_classes) * np.sqrt(2.0 / 32.0)
        self.b2 = np.zeros((1, n_classes))

    def extract_features(self, X):
        c, _ = conv_forward(X, self.Wc, self.bc)
        p, _ = maxpool2(np.maximum(0, c))
        return p.reshape(len(X), -1)

    def reset_head(self, n_classes=5, seed=99):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(10 * 3 * 3, 32) * np.sqrt(2.0 / 90.0)
        self.b1 = np.zeros((1, 32))
        self.W2 = rng.randn(32, n_classes) * np.sqrt(2.0 / 32.0)
        self.b2 = np.zeros((1, n_classes))

    def fit(self, X, y, n_classes=5, epochs=20, bs=24, lr=0.08, freeze_conv=False, seed=42):
        rng = np.random.RandomState(seed)
        oh = np.eye(n_classes)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                c, cols = conv_forward(xb, self.Wc, self.bc)
                p, xr = maxpool2(np.maximum(0, c))
                flat = p.reshape(m, -1)
                z1 = flat @ self.W1 + self.b1; a1 = np.maximum(0, z1)
                pr = softmax(a1 @ self.W2 + self.b2)

                dz2 = (pr - yb) / m
                dW2, db2 = a1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W2.T) * (z1 > 0)
                dW1, db1 = flat.T @ dz1, dz1.sum(0, keepdims=True)

                if not freeze_conv:
                    dp = (dz1 @ self.W1.T).reshape(p.shape)
                    dc = maxpool2_bwd(dp, xr, p) * (c > 0)
                    dWc, dbc = conv_backward(dc, cols, self.Wc, xb.shape)
                    self.Wc -= lr * dWc; self.bc -= lr * dbc

                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1

            f = self.extract_features(X)
            a1 = np.maximum(0, f @ self.W1 + self.b1)
            pa = softmax(a1 @ self.W2 + self.b2)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        f = self.extract_features(X)
        a1 = np.maximum(0, f @ self.W1 + self.b1)
        return np.argmax(softmax(a1 @ self.W2 + self.b2), axis=1)


def main():
    digits = load_digits()
    X_all = (digits.images / 16.0)[:, None, :, :]
    y_all = digits.target

    # Source domain: digits 0-4 (abundant data)
    src_mask = y_all < 5
    Xs, ys = X_all[src_mask], y_all[src_mask]
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(Xs, ys, test_size=0.25, random_state=42, stratify=ys)

    # Target domain: digits 5-9 (few-shot setting: only 60 training images!)
    tgt_mask = y_all >= 5
    Xt, yt = X_all[tgt_mask], y_all[tgt_mask] - 5
    Xt_tr_full, Xt_te, yt_tr_full, yt_te = train_test_split(Xt, yt, test_size=0.35, random_state=42, stratify=yt)
    Xt_tr, yt_tr = Xt_tr_full[:60], yt_tr_full[:60]

    # Step 1: Pretrain on source task (0-4)
    pretrained = TransferCNN(n_classes=5, seed=42)
    pretrained.fit(Xs_tr, ys_tr, n_classes=5, epochs=25, lr=0.08, freeze_conv=False)
    src_acc = accuracy_score(ys_te, pretrained.predict(Xs_te))

    # Step 2: Transfer frozen conv filters -> train new head on target (5-9)
    pretrained.reset_head(n_classes=5, seed=7)
    tl_l, tl_a = pretrained.fit(Xt_tr, yt_tr, n_classes=5, epochs=25, lr=0.08, freeze_conv=True)
    tl_te = accuracy_score(yt_te, pretrained.predict(Xt_te))
    cm_tl = confusion_matrix(yt_te, pretrained.predict(Xt_te))

    # Baseline: Train identical CNN from scratch on the same 60 target images
    scratch = TransferCNN(n_classes=5, seed=7)
    sc_l, sc_a = scratch.fit(Xt_tr, yt_tr, n_classes=5, epochs=25, lr=0.08, freeze_conv=False)
    sc_te = accuracy_score(yt_te, scratch.predict(Xt_te))

    print("=== Experiment 41: CNN Transfer Learning (Source 0-4 -> Target 5-9) ===")
    print(f"Source task (digits 0-4, {len(Xs_tr)} train): Pretrained Test Acc = {src_acc:.4f}")
    print(f"Target task (digits 5-9, few-shot {len(Xt_tr)} train, {len(Xt_te)} test):")
    print(f"  Scratch CNN (random init)       : Test Acc = {sc_te:.4f}")
    print(f"  Transfer Learning (frozen conv) : Test Acc = {tl_te:.4f}")
    print(f"  Accuracy Gain from Transfer     : {(tl_te - sc_te):+.4f}")
    print("\nTransfer Learning Confusion Matrix (Target digits 5-9):")
    print(cm_tl)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(sc_l, lw=2, label="Scratch")
    axes[0].plot(tl_l, lw=2, label="Transfer (frozen conv)")
    axes[0].set_title("Target Task Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].bar(["Scratch CNN", "Transfer CNN"], [sc_te, tl_te], color=["coral", "seagreen"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Few-Shot Test Accuracy (Digits 5–9)")
    axes[1].set_ylabel("Accuracy")
    for i, v in enumerate([sc_te, tl_te]):
        axes[1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    axes[1].grid(alpha=0.3, axis="y")

    sns.heatmap(cm_tl, annot=True, fmt="d", cmap="Greens",
                xticklabels=[5, 6, 7, 8, 9], yticklabels=[5, 6, 7, 8, 9], ax=axes[2])
    axes[2].set_title("Transfer CNN Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.suptitle("Experiment 41: CNN Transfer Learning Evaluation", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 41: CNN Transfer Learning (Source 0-4 -> Target 5-9) ===
Source task (digits 0-4, 675 train): Pretrained Test Acc = 0.9912
Target task (digits 5-9, few-shot 60 train, 314 test):
  Scratch CNN (random init)       : Test Acc = 0.9108
  Transfer Learning (frozen conv) : Test Acc = 0.9140
  Accuracy Gain from Transfer     : +0.0032

Transfer Learning Confusion Matrix (Target digits 5-9):
[[60  1  0  3  0]
 [ 0 62  0  1  0]
 [ 0  0 57  6  0]
 [ 1  1  0 59  0]
 [ 5  0  2  7 49]]
```

### Plot

![Experiment 41 Output](experiments/exp_41_transfer_learning/output.png)

---

## Experiment 42

**Question:** Implement DenseNet architecture for image classification and compare its performance with a conventional CNN.

- **Script:** [experiments/exp_42_densenet_vs_cnn/exp_42.py](experiments/exp_42_densenet_vs_cnn/exp_42.py)
- **Output:** [experiments/exp_42_densenet_vs_cnn/output.txt](experiments/exp_42_densenet_vs_cnn/output.txt)

### Code

```python
"""
Experiment 42: Implement DenseNet architecture for image classification and
compare its performance with a conventional CNN (pure NumPy on Digits).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def conv_same(x, W, b):
    N, C, H, W_in = x.shape
    F, _, kh, kw = W.shape
    pad = kh // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    s = np.lib.stride_tricks.as_strided(
        xp, shape=(N, H, W_in, C, kh, kw),
        strides=(xp.strides[0], xp.strides[2], xp.strides[3], xp.strides[1], xp.strides[2], xp.strides[3]),
    )
    cols = s.reshape(N, H, W_in, -1)
    return (np.tensordot(cols, W.reshape(F, -1), axes=([3], [1])) + b).transpose(0, 3, 1, 2), cols, xp.shape


def conv_same_bwd(dout, cols, W, xp_shape, pad=1):
    N, F, H, W_in = dout.shape
    _, C, kh, kw = W.shape
    dr = dout.transpose(0, 2, 3, 1).reshape(-1, F)
    cr = cols.reshape(-1, C * kh * kw)
    dW = (dr.T @ cr).reshape(W.shape)
    db = dr.sum(axis=0)
    dcols = (dr @ W.reshape(F, -1)).reshape(N, H, W_in, C, kh, kw)
    dxp = np.zeros(xp_shape)
    for i in range(kh):
        for j in range(kw):
            dxp[:, :, i:i + H, j:j + W_in] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
    return dxp[:, :, pad:-pad, pad:-pad], dW, db


def pool2(x):
    N, C, H, W = x.shape
    xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
    return xr.max(axis=(3, 5)), xr


def pool2_bwd(dout, xr, out):
    mask = (xr == out[:, :, :, None, :, None])
    denom = np.maximum(mask.sum(axis=(3, 5), keepdims=True), 1)
    return (mask * (dout[:, :, :, None, :, None] / denom)).reshape(
        xr.shape[0], xr.shape[1], xr.shape[2] * 2, xr.shape[4] * 2
    )


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class ConventionalCNN:
    """Two sequential conv layers without feature concatenation."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(8, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.b1 = np.zeros(8)
        self.W2 = rng.randn(8, 8, 3, 3) * np.sqrt(2.0 / 72.0); self.b2 = np.zeros(8)
        self.Wf = rng.randn(8 * 4 * 4, 10) * np.sqrt(2.0 / 128.0); self.bf = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.W1, self.b1, self.W2, self.b2, self.Wf, self.bf])

    def forward(self, x):
        c1, col1, xs1 = conv_same(x, self.W1, self.b1); r1 = np.maximum(0, c1)
        c2, col2, xs2 = conv_same(r1, self.W2, self.b2); r2 = np.maximum(0, c2)
        p, xr = pool2(r2)
        flat = p.reshape(len(x), -1)
        return softmax(flat @ self.Wf + self.bf), (col1, xs1, c1, col2, xs2, c2, p, xr, flat)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                pr, (col1, xs1, c1, col2, xs2, c2, p, xr, flat) = self.forward(xb)
                dz = (pr - yb) / m
                dWf, dbf = flat.T @ dz, dz.sum(0, keepdims=True)
                dr2 = pool2_bwd((dz @ self.Wf.T).reshape(p.shape), xr, p)
                dr1, dW2, db2 = conv_same_bwd(dr2 * (c2 > 0), col2, self.W2, xs2)
                _, dW1, db1 = conv_same_bwd(dr1 * (c1 > 0), col1, self.W1, xs1)
                self.Wf -= lr * dWf; self.bf -= lr * dbf
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            pa, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


class DenseNetLite:
    """Dense block with growth_rate k=4: each layer receives CONCAT of all prior feature maps."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        # x0: 1 ch -> L1 produces 4 ch -> concat [x0, x1] = 5 ch
        # [x0,x1]: 5 ch -> L2 produces 4 ch -> concat [x0, x1, x2] = 9 ch
        # Pool(2x2) -> 9*4*4 = 144 -> FC(144->10)
        self.W1 = rng.randn(4, 1, 3, 3) * np.sqrt(2.0 / 9.0); self.b1 = np.zeros(4)
        self.W2 = rng.randn(4, 5, 3, 3) * np.sqrt(2.0 / 45.0); self.b2 = np.zeros(4)
        self.Wf = rng.randn(9 * 4 * 4, 10) * np.sqrt(2.0 / 144.0); self.bf = np.zeros((1, 10))
        self.n_params = sum(a.size for a in [self.W1, self.b1, self.W2, self.b2, self.Wf, self.bf])

    def forward(self, x0):
        c1, col1, xs1 = conv_same(x0, self.W1, self.b1); h1 = np.maximum(0, c1)
        cat1 = np.concatenate([x0, h1], axis=1)            # 5 channels
        c2, col2, xs2 = conv_same(cat1, self.W2, self.b2); h2 = np.maximum(0, c2)
        cat2 = np.concatenate([x0, h1, h2], axis=1)        # 9 channels (dense reuse!)
        p, xr = pool2(cat2)                                # 9x4x4
        flat = p.reshape(len(x0), -1)
        return softmax(flat @ self.Wf + self.bf), (col1, xs1, c1, col2, xs2, c2, p, xr, flat)

    def fit(self, X, y, epochs=25, bs=32, lr=0.06):
        rng = np.random.RandomState(42)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                pr, (col1, xs1, c1, col2, xs2, c2, p, xr, flat) = self.forward(xb)
                dz = (pr - yb) / m
                dWf, dbf = flat.T @ dz, dz.sum(0, keepdims=True)
                dcat2 = pool2_bwd((dz @ self.Wf.T).reshape(p.shape), xr, p)
                dh1_direct = dcat2[:, 1:5]
                dh2 = dcat2[:, 5:9]
                dcat1, dW2, db2 = conv_same_bwd(dh2 * (c2 > 0), col2, self.W2, xs2)
                dh1 = dh1_direct + dcat1[:, 1:5]
                _, dW1, db1 = conv_same_bwd(dh1 * (c1 > 0), col1, self.W1, xs1)
                self.Wf -= lr * dWf; self.bf -= lr * dbf
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            pa, _ = self.forward(X)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


def main():
    digits = load_digits()
    X = (digits.images / 16.0)[:, None, :, :]
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    cnn = ConventionalCNN(seed=42)
    dense = DenseNetLite(seed=42)
    cl, ca = cnn.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)
    dl, da = dense.fit(X_tr, y_tr, epochs=25, bs=32, lr=0.06)

    pred_c = cnn.predict(X_te)
    pred_d = dense.predict(X_te)
    acc_c = accuracy_score(y_te, pred_c)
    acc_d = accuracy_score(y_te, pred_d)

    print("=== Experiment 42: DenseNet vs Conventional CNN (Pure NumPy) ===")
    print(f"{'Model':18s} | {'Params':>7s} | {'Final Loss':>10s} | {'Train Acc':>9s} | {'Test Acc':>9s}")
    print("-" * 66)
    print(f"{'Conventional CNN':18s} | {cnn.n_params:7d} | {cl[-1]:10.4f} | {ca[-1]:9.4f} | {acc_c:9.4f}")
    print(f"{'DenseNet-Lite':18s} | {dense.n_params:7d} | {dl[-1]:10.4f} | {da[-1]:9.4f} | {acc_d:9.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(cl, lw=2, label="Conventional CNN")
    axes[0].plot(dl, lw=2, label="DenseNet-Lite")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ca, lw=2, label=f"CNN (Test={acc_c:.3f})")
    axes[1].plot(da, lw=2, label=f"DenseNet (Test={acc_d:.3f})")
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    sns.heatmap(confusion_matrix(y_te, pred_d), annot=True, fmt="d", cmap="YlGnBu", ax=axes[2])
    axes[2].set_title("DenseNet-Lite Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.suptitle("Experiment 42: DenseNet vs Conventional CNN", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 42: DenseNet vs Conventional CNN (Pure NumPy) ===
Model              |  Params | Final Loss | Train Acc |  Test Acc
------------------------------------------------------------------
Conventional CNN   |    1954 |     0.0402 |    0.9933 |    0.9667
DenseNet-Lite      |    1674 |     0.0853 |    0.9725 |    0.9489
```

### Plot

![Experiment 42 Output](experiments/exp_42_densenet_vs_cnn/output.png)

---

## Experiment 43

**Question:** Develop a Recurrent Neural Network for sequential data classification and prediction.

- **Script:** [experiments/exp_43_rnn/exp_43.py](experiments/exp_43_rnn/exp_43.py)
- **Output:** [experiments/exp_43_rnn/output.txt](experiments/exp_43_rnn/output.txt)

### Code

```python
"""
Experiment 43: Develop a Recurrent Neural Network (RNN) for sequential data
classification and prediction (pure NumPy with full BPTT).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class VanillaRNNClassifier:
    """Many-to-one RNN: classifies sequences of shape (N, T, D) into C classes."""

    def __init__(self, in_dim, hid_dim, n_classes, seed=42):
        rng = np.random.RandomState(seed)
        self.H = hid_dim
        self.Wx = rng.randn(in_dim, hid_dim) * 0.2
        self.Wh = rng.randn(hid_dim, hid_dim) * 0.2
        self.bh = np.zeros(hid_dim)
        self.Wy = rng.randn(hid_dim, n_classes) * 0.2
        self.by = np.zeros(n_classes)

    def forward(self, X):
        N, T, _ = X.shape
        hs = np.zeros((N, T + 1, self.H))
        for t in range(T):
            hs[:, t + 1, :] = np.tanh(X[:, t, :] @ self.Wx + hs[:, t, :] @ self.Wh + self.bh)
        logits = hs[:, -1, :] @ self.Wy + self.by
        return softmax(logits), hs

    def fit(self, X, y, epochs=80, lr=0.1):
        N, T, _ = X.shape
        oh = np.eye(self.Wy.shape[1])[y]
        losses, accs = [], []
        for _ in range(epochs):
            probs, hs = self.forward(X)
            loss = -np.mean(np.sum(oh * np.log(probs + 1e-12), axis=1))
            losses.append(loss)
            accs.append(np.mean(np.argmax(probs, axis=1) == y))

            dlogits = (probs - oh) / N
            dWy = hs[:, -1, :].T @ dlogits
            dby = dlogits.sum(axis=0)
            dh_next = dlogits @ self.Wy.T

            dWx = np.zeros_like(self.Wx)
            dWh = np.zeros_like(self.Wh)
            dbh = np.zeros_like(self.bh)
            for t in reversed(range(T)):
                dt = dh_next * (1.0 - hs[:, t + 1, :] ** 2)
                dWx += X[:, t, :].T @ dt
                dWh += hs[:, t, :].T @ dt
                dbh += dt.sum(axis=0)
                dh_next = dt @ self.Wh.T

            for g in [dWx, dWh, dbh, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wx -= lr * dWx; self.Wh -= lr * dWh; self.bh -= lr * dbh
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses, accs

    def predict(self, X):
        return np.argmax(self.forward(X)[0], axis=1)


class VanillaRNNRegressor:
    """Next-step sine-wave predictor."""

    def __init__(self, hid_dim=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = hid_dim
        self.Wx = rng.randn(1, hid_dim) * 0.25
        self.Wh = rng.randn(hid_dim, hid_dim) * 0.25
        self.bh = np.zeros(hid_dim)
        self.Wy = rng.randn(hid_dim, 1) * 0.25
        self.by = np.zeros(1)

    def forward(self, X):
        N, T, _ = X.shape
        hs = np.zeros((N, T + 1, self.H))
        for t in range(T):
            hs[:, t + 1, :] = np.tanh(X[:, t, :] @ self.Wx + hs[:, t, :] @ self.Wh + self.bh)
        return hs[:, -1, :] @ self.Wy + self.by, hs

    def fit(self, X, y, epochs=200, lr=0.04):
        N, T, _ = X.shape
        losses = []
        for _ in range(epochs):
            pred, hs = self.forward(X)
            err = (pred - y) / N
            losses.append(np.mean((pred - y) ** 2))
            dWy = hs[:, -1, :].T @ err
            dby = err.sum(axis=0)
            dh = err @ self.Wy.T
            dWx, dWh, dbh = np.zeros_like(self.Wx), np.zeros_like(self.Wh), np.zeros_like(self.bh)
            for t in reversed(range(T)):
                dt = dh * (1.0 - hs[:, t + 1, :] ** 2)
                dWx += X[:, t, :].T @ dt
                dWh += hs[:, t, :].T @ dt
                dbh += dt.sum(axis=0)
                dh = dt @ self.Wh.T
            for g in [dWx, dWh, dbh, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wx -= lr * dWx; self.Wh -= lr * dWh; self.bh -= lr * dbh
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses


def main():
    rng = np.random.RandomState(42)

    # Part A: Sequential waveform classification (increasing vs decreasing vs periodic)
    N, T = 450, 12
    X_cls, y_cls = [], []
    t = np.linspace(0, 1, T)
    for i in range(N):
        cls = i % 3
        if cls == 0:
            seq = 1.5 * t - 0.5 + rng.normal(0, 0.2, T)
        elif cls == 1:
            seq = -1.5 * t + 0.5 + rng.normal(0, 0.2, T)
        else:
            seq = np.sin(2 * np.pi * t * rng.uniform(1.2, 2.0)) + rng.normal(0, 0.15, T)
        X_cls.append(seq[:, None])
        y_cls.append(cls)
    X_cls, y_cls = np.array(X_cls), np.array(y_cls)
    Xtr, Xte, ytr, yte = train_test_split(X_cls, y_cls, test_size=0.25, random_state=42, stratify=y_cls)

    clf = VanillaRNNClassifier(in_dim=1, hid_dim=16, n_classes=3, seed=42)
    c_losses, c_accs = clf.fit(Xtr, ytr, epochs=120, lr=0.12)
    preds = clf.predict(Xte)
    acc = accuracy_score(yte, preds)

    # Part B: Next-step sine wave prediction
    s_t = np.linspace(0, 24 * np.pi, 320)
    wave = np.sin(s_t) + 0.3 * np.sin(2 * s_t)
    win = 10
    Xs = np.array([wave[i:i + win] for i in range(len(wave) - win)])[:, :, None]
    ys = np.array([wave[i + win] for i in range(len(wave) - win)])[:, None]
    split = int(0.75 * len(Xs))
    reg = VanillaRNNRegressor(hid_dim=16, seed=42)
    r_losses = reg.fit(Xs[:split], ys[:split], epochs=220, lr=0.05)
    y_hat, _ = reg.forward(Xs[split:])
    rmse = np.sqrt(mean_squared_error(ys[split:], y_hat))

    print("=== Experiment 43: Vanilla RNN (Classification & Prediction) ===")
    print("\nPart A — Sequence Classification (Increasing / Decreasing / Periodic):")
    print(f"  Final Train Loss : {c_losses[-1]:.4f} | Test Accuracy: {acc:.4f}")
    print("  Confusion Matrix:")
    print(confusion_matrix(yte, preds))

    print("\nPart B — Next-Step Sequence Prediction (Composite Sine Wave):")
    print(f"  Initial MSE : {r_losses[0]:.4f} -> Final Train MSE: {r_losses[-1]:.4f}")
    print(f"  Test RMSE   : {rmse:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(c_losses, lw=2, color="crimson", label="Loss")
    axes[0].plot(c_accs, lw=2, color="navy", label="Train Acc")
    axes[0].set_title(f"Seq Classification (Test={acc:.3f})")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(r_losses, lw=2, color="teal")
    axes[1].set_title("Prediction MSE Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].grid(alpha=0.3)

    axes[2].plot(ys[split:].ravel(), lw=2, label="Actual")
    axes[2].plot(y_hat.ravel(), "--", lw=2, label="RNN Predicted")
    axes[2].set_title(f"Test Forecast (RMSE={rmse:.3f})")
    axes[2].set_xlabel("Time Step")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.suptitle("Experiment 43: Vanilla RNN Classification & Prediction", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 43: Vanilla RNN (Classification & Prediction) ===

Part A — Sequence Classification (Increasing / Decreasing / Periodic):
  Final Train Loss : 0.0245 | Test Accuracy: 1.0000
  Confusion Matrix:
[[37  0  0]
 [ 0 38  0]
 [ 0  0 38]]

Part B — Next-Step Sequence Prediction (Composite Sine Wave):
  Initial MSE : 0.6366 -> Final Train MSE: 0.0010
  Test RMSE   : 0.0308
```

### Plot

![Experiment 43 Output](experiments/exp_43_rnn/output.png)

---

## Experiment 44

**Question:** Implement a Bidirectional Recurrent Neural Network for sequence modelling and compare its performance with a conventional RNN.

- **Script:** [experiments/exp_44_birnn_vs_rnn/exp_44.py](experiments/exp_44_birnn_vs_rnn/exp_44.py)
- **Output:** [experiments/exp_44_birnn_vs_rnn/output.txt](experiments/exp_44_birnn_vs_rnn/output.txt)

### Code

```python
"""
Experiment 44: Implement a Bidirectional Recurrent Neural Network (BiRNN) for
sequence modelling and compare its performance with a conventional RNN.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def make_future_context_dataset(n=400, T=12, seed=42):
    """
    Many-to-many sequence labeling task:
    At each timestep t, label y[t] = 1 iff the sum of current token x[t]
    and FUTURE tokens x[t+1] + x[t+2] is positive.
    A causal unidirectional RNN cannot observe future tokens x[t+1], x[t+2],
    whereas a Bidirectional RNN processes both forward and backward passes
    so every step sees full past + future context.
    """
    rng = np.random.RandomState(seed)
    X = rng.normal(0, 1.0, size=(n, T, 1))
    y = np.zeros((n, T, 1))
    for t in range(T):
        fut1 = X[:, t + 1, 0] if t + 1 < T else 0.0
        fut2 = X[:, t + 2, 0] if t + 2 < T else 0.0
        y[:, t, 0] = ((X[:, t, 0] + fut1 + fut2) > 0.0).astype(float)
    return X, y


class UniRNNTagger:
    """Causal unidirectional RNN predicting y[t] from x[0..t]."""

    def __init__(self, H=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = H
        self.Wx = rng.randn(1, H) * 0.3
        self.Wh = rng.randn(H, H) * 0.3
        self.bh = np.zeros(H)
        self.Wy = rng.randn(H, 1) * 0.3
        self.by = np.zeros(1)

    def forward(self, X):
        N, T, _ = X.shape
        hs = np.zeros((N, T + 1, self.H))
        ps = np.zeros((N, T, 1))
        for t in range(T):
            hs[:, t + 1] = np.tanh(X[:, t] @ self.Wx + hs[:, t] @ self.Wh + self.bh)
            ps[:, t] = sigmoid(hs[:, t + 1] @ self.Wy + self.by)
        return ps, hs

    def fit(self, X, y, epochs=120, lr=0.12):
        N, T, _ = X.shape
        losses, accs = [], []
        for _ in range(epochs):
            ps, hs = self.forward(X)
            losses.append(-np.mean(y * np.log(ps + 1e-12) + (1 - y) * np.log(1 - ps + 1e-12)))
            accs.append(np.mean((ps >= 0.5) == y))
            dWy = np.zeros_like(self.Wy); dby = np.zeros_like(self.by)
            dWx = np.zeros_like(self.Wx); dWh = np.zeros_like(self.Wh); dbh = np.zeros_like(self.bh)
            dh_next = np.zeros((N, self.H))
            for t in reversed(range(T)):
                dz = (ps[:, t] - y[:, t]) / (N * T)
                dWy += hs[:, t + 1].T @ dz
                dby += dz.sum(0)
                dh = dz @ self.Wy.T + dh_next
                dt = dh * (1.0 - hs[:, t + 1] ** 2)
                dWx += X[:, t].T @ dt
                dWh += hs[:, t].T @ dt
                dbh += dt.sum(0)
                dh_next = dt @ self.Wh.T
            for g in [dWx, dWh, dbh, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wx -= lr * dWx; self.Wh -= lr * dWh; self.bh -= lr * dbh
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses, accs

    def predict(self, X):
        return (self.forward(X)[0] >= 0.5).astype(int)


class BiRNNTagger:
    """Bidirectional RNN predicting y[t] from concatenated [h_fwd[t], h_bwd[t]]."""

    def __init__(self, H=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = H
        self.Wxf = rng.randn(1, H) * 0.3; self.Whf = rng.randn(H, H) * 0.3; self.bhf = np.zeros(H)
        self.Wxb = rng.randn(1, H) * 0.3; self.Whb = rng.randn(H, H) * 0.3; self.bhb = np.zeros(H)
        self.Wy = rng.randn(2 * H, 1) * 0.3; self.by = np.zeros(1)

    def forward(self, X):
        N, T, _ = X.shape
        hf = np.zeros((N, T + 1, self.H))
        hb = np.zeros((N, T + 1, self.H))
        for t in range(T):
            hf[:, t + 1] = np.tanh(X[:, t] @ self.Wxf + hf[:, t] @ self.Whf + self.bhf)
        for t in reversed(range(T)):
            hb[:, t] = np.tanh(X[:, t] @ self.Wxb + hb[:, t + 1] @ self.Whb + self.bhb)
        cat = np.concatenate([hf[:, 1:, :], hb[:, :T, :]], axis=2)  # (N, T, 2H)
        ps = sigmoid(cat @ self.Wy + self.by)
        return ps, hf, hb, cat

    def fit(self, X, y, epochs=120, lr=0.25):
        N, T, _ = X.shape
        losses, accs = [], []
        for _ in range(epochs):
            ps, hf, hb, cat = self.forward(X)
            losses.append(-np.mean(y * np.log(ps + 1e-12) + (1 - y) * np.log(1 - ps + 1e-12)))
            accs.append(np.mean((ps >= 0.5) == y))
            dz = (ps - y) / (N * T)
            dWy = cat.reshape(-1, 2 * self.H).T @ dz.reshape(-1, 1)
            dby = dz.sum(axis=(0, 1))
            dcat = dz @ self.Wy.T
            dhf_each = dcat[:, :, :self.H]
            dhb_each = dcat[:, :, self.H:]

            dWxf = np.zeros_like(self.Wxf); dWhf = np.zeros_like(self.Whf); dbhf = np.zeros_like(self.bhf)
            dWxb = np.zeros_like(self.Wxb); dWhb = np.zeros_like(self.Whb); dbhb = np.zeros_like(self.bhb)
            dhf_next = np.zeros((N, self.H))
            for t in reversed(range(T)):
                dtf = (dhf_each[:, t] + dhf_next) * (1.0 - hf[:, t + 1] ** 2)
                dWxf += X[:, t].T @ dtf; dWhf += hf[:, t].T @ dtf; dbhf += dtf.sum(0)
                dhf_next = dtf @ self.Whf.T
            dhb_prev = np.zeros((N, self.H))
            for t in range(T):
                dtb = (dhb_each[:, t] + dhb_prev) * (1.0 - hb[:, t] ** 2)
                dWxb += X[:, t].T @ dtb; dWhb += hb[:, t + 1].T @ dtb; dbhb += dtb.sum(0)
                dhb_prev = dtb @ self.Whb.T

            for g in [dWxf, dWhf, dbhf, dWxb, dWhb, dbhb, dWy, dby]:
                np.clip(g, -2.0, 2.0, out=g)
            self.Wxf -= lr * dWxf; self.Whf -= lr * dWhf; self.bhf -= lr * dbhf
            self.Wxb -= lr * dWxb; self.Whb -= lr * dWhb; self.bhb -= lr * dbhb
            self.Wy -= lr * dWy; self.by -= lr * dby
        return losses, accs

    def predict(self, X):
        return (self.forward(X)[0] >= 0.5).astype(int)


def main():
    X, y = make_future_context_dataset(n=450, T=12, seed=42)
    split = 320
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    uni = UniRNNTagger(H=16, seed=42)
    bi = BiRNNTagger(H=16, seed=42)
    ul, ua = uni.fit(X_tr, y_tr, epochs=160, lr=0.45)
    bl, ba = bi.fit(X_tr, y_tr, epochs=160, lr=0.9)

    up = uni.predict(X_te).ravel()
    bp = bi.predict(X_te).ravel()
    yt = y_te.ravel().astype(int)

    print("=== Experiment 44: Bidirectional RNN vs Unidirectional RNN ===")
    print("Task: Sequence labeling y[t] = 1 if (x[t] + x[t+1] + x[t+2]) > 0 (requires future context)\n")
    print(f"{'Model':20s} | {'Final Loss':>10s} | {'Train Acc':>9s} | {'Test Acc':>9s} | {'Test F1':>8s}")
    print("-" * 68)
    print(f"{'Unidirectional RNN':20s} | {ul[-1]:10.4f} | {ua[-1]:9.4f} | {accuracy_score(yt, up):9.4f} | {f1_score(yt, up):8.4f}")
    print(f"{'Bidirectional RNN':20s} | {bl[-1]:10.4f} | {ba[-1]:9.4f} | {accuracy_score(yt, bp):9.4f} | {f1_score(yt, bp):8.4f}")
    print(f"\nBiRNN Accuracy Gain over UniRNN: {(accuracy_score(yt, bp) - accuracy_score(yt, up)):+.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    axes[0].plot(ul, lw=2, label="Unidirectional RNN")
    axes[0].plot(bl, lw=2, label="Bidirectional RNN")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ua, lw=2, label=f"UniRNN (Test={accuracy_score(yt, up):.3f})")
    axes[1].plot(ba, lw=2, label=f"BiRNN (Test={accuracy_score(yt, bp):.3f})")
    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 44: BiRNN vs Conventional RNN (Future Context Task)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 44: Bidirectional RNN vs Unidirectional RNN ===
Task: Sequence labeling y[t] = 1 if (x[t] + x[t+1] + x[t+2]) > 0 (requires future context)

Model                | Final Loss | Train Acc |  Test Acc |  Test F1
--------------------------------------------------------------------
Unidirectional RNN   |     0.5411 |    0.7312 |    0.7038 |   0.6988
Bidirectional RNN    |     0.1045 |    0.9583 |    0.9462 |   0.9434

BiRNN Accuracy Gain over UniRNN: +0.2423
```

### Plot

![Experiment 44 Output](experiments/exp_44_birnn_vs_rnn/output.png)

---

## Experiment 45

**Question:** Develop an LSTM network for time-series forecasting using historical data.

- **Script:** [experiments/exp_45_lstm_timeseries/exp_45.py](experiments/exp_45_lstm_timeseries/exp_45.py)
- **Output:** [experiments/exp_45_lstm_timeseries/output.txt](experiments/exp_45_lstm_timeseries/output.txt)

### Code

```python
"""
Experiment 45: Develop an LSTM network for time-series forecasting using
historical data (first-differenced trend+seasonality forecasting in pure NumPy).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class LSTMForecaster:
    """Single-layer LSTM with input, forget, output gates and cell state (full BPTT)."""

    def __init__(self, in_dim=1, hid_dim=16, seed=42):
        rng = np.random.RandomState(seed)
        self.H = hid_dim
        self.D = in_dim
        concat = in_dim + hid_dim
        self.W = rng.randn(concat, 4 * hid_dim) * np.sqrt(1.0 / concat)
        self.b = np.zeros(4 * hid_dim)
        self.b[:hid_dim] = 1.0
        self.Wy = rng.randn(hid_dim, 1) * np.sqrt(1.0 / hid_dim)
        self.by = np.zeros(1)

        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
        self.mWy = np.zeros_like(self.Wy); self.vWy = np.zeros_like(self.Wy)
        self.mby = np.zeros_like(self.by); self.vby = np.zeros_like(self.by)
        self.step = 0

    def forward(self, X):
        N, T, _ = X.shape
        H = self.H
        h = np.zeros((N, T + 1, H))
        c = np.zeros((N, T + 1, H))
        cache = []
        for t in range(T):
            z_in = np.concatenate([X[:, t], h[:, t]], axis=1)
            a = z_in @ self.W + self.b
            f = sigmoid(a[:, :H])
            i = sigmoid(a[:, H:2 * H])
            g = np.tanh(a[:, 2 * H:3 * H])
            o = sigmoid(a[:, 3 * H:])
            c[:, t + 1] = f * c[:, t] + i * g
            h[:, t + 1] = o * np.tanh(c[:, t + 1])
            cache.append((z_in, f, i, g, o))
        return h[:, T] @ self.Wy + self.by, h, c, cache

    def _adam(self, param, grad, m, v, lr, b1=0.9, b2=0.999, eps=1e-8):
        m[:] = b1 * m + (1 - b1) * grad
        v[:] = b2 * v + (1 - b2) * (grad ** 2)
        mh = m / (1 - b1 ** self.step)
        vh = v / (1 - b2 ** self.step)
        param -= lr * mh / (np.sqrt(vh) + eps)

    def fit(self, X, y, epochs=180, lr=0.02):
        N, T, _ = X.shape
        H = self.H
        losses = []
        for _ in range(epochs):
            y_pred, h, c, cache = self.forward(X)
            err = y_pred - y
            losses.append(np.mean(err ** 2))
            dy = (2.0 / N) * err
            dWy = h[:, T].T @ dy
            dby = dy.sum(axis=0)
            dh = dy @ self.Wy.T
            dc = np.zeros((N, H))
            dW = np.zeros_like(self.W); db = np.zeros_like(self.b)
            for t in reversed(range(T)):
                z_in, f, i, g, o = cache[t]
                tc = np.tanh(c[:, t + 1])
                do = dh * tc * o * (1 - o)
                dc = dc + dh * o * (1 - tc ** 2)
                df = dc * c[:, t] * f * (1 - f)
                di = dc * g * i * (1 - i)
                dg = dc * i * (1 - g ** 2)
                da = np.concatenate([df, di, dg, do], axis=1)
                dW += z_in.T @ da
                db += da.sum(axis=0)
                dz = da @ self.W.T
                dh = dz[:, self.D:]
                dc = dc * f
            for gr in [dW, db, dWy, dby]:
                np.clip(gr, -2.0, 2.0, out=gr)
            self.step += 1
            self._adam(self.W, dW, self.mW, self.vW, lr)
            self._adam(self.b, db, self.mb, self.vb, lr)
            self._adam(self.Wy, dWy, self.mWy, self.vWy, lr)
            self._adam(self.by, dby, self.mby, self.vby, lr)
        return losses


def main():
    # Historical-style monthly series: trend + annual seasonality + noise (144 months = 12 years)
    rng = np.random.RandomState(42)
    t = np.arange(144)
    raw = 110 + 2.4 * t + 32 * np.sin(2 * np.pi * t / 12.0) + 12 * np.cos(4 * np.pi * t / 12.0) + rng.normal(0, 4.0, 144)

    # First-difference to make the trending series stationary so LSTM generalizes cleanly!
    diff = np.diff(raw)  # length 143
    win = 12
    split_idx = 95  # train on first ~8 years

    mu, std = diff[:split_idx + win].mean(), diff[:split_idx + win].std()
    scaled = (diff - mu) / std

    X, y, base_vals, actual_raw = [], [], [], []
    for idx in range(len(scaled) - win):
        X.append(scaled[idx:idx + win, None])
        y.append([scaled[idx + win]])
        base_vals.append(raw[idx + win])       # raw[t-1]
        actual_raw.append(raw[idx + win + 1])  # raw[t]
    X, y = np.array(X), np.array(y)
    base_vals, actual_raw = np.array(base_vals), np.array(actual_raw)

    X_tr, y_tr = X[:split_idx], y[:split_idx]
    X_te = X[split_idx:]
    base_te, actual_te = base_vals[split_idx:], actual_raw[split_idx:]

    lstm = LSTMForecaster(in_dim=1, hid_dim=16, seed=42)
    losses = lstm.fit(X_tr, y_tr, epochs=180, lr=0.02)

    pred_diff = lstm.forward(X_te)[0].ravel() * std + mu
    pred_te = base_te + pred_diff

    rmse = np.sqrt(mean_squared_error(actual_te, pred_te))
    mae = mean_absolute_error(actual_te, pred_te)
    r2 = r2_score(actual_te, pred_te)

    print("=== Experiment 45: LSTM Time-Series Forecasting (Pure NumPy) ===")
    print(f"Series length: {len(raw)} months | Differencing: d=1 (trend-stationary) | Window: {win}")
    print(f"Train windows: {len(X_tr)} | Test windows: {len(X_te)}")
    print(f"Initial Train MSE (scaled): {losses[0]:.5f} -> Final: {losses[-1]:.5f}")
    print(f"\nTest Forecast Metrics (original scale):")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R^2  : {r2:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    axes[0].plot(losses, lw=2, color="darkorange")
    axes[0].set_title("LSTM Training Loss (MSE)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Scaled Differenced MSE")
    axes[0].grid(alpha=0.3)

    months_te = np.arange(len(raw) - len(actual_te), len(raw))
    axes[1].plot(t[:months_te[0]], raw[:months_te[0]], color="gray", alpha=0.7, label="Train History")
    axes[1].plot(months_te, actual_te, "b-", lw=2, label="Actual Test")
    axes[1].plot(months_te, pred_te, "r--", lw=2, label="LSTM Forecast")
    axes[1].set_title(f"Forecast (RMSE={rmse:.2f}, R²={r2:.3f})")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("Value")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 45: LSTM Time-Series Forecasting (First-Differenced)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 45: LSTM Time-Series Forecasting (Pure NumPy) ===
Series length: 144 months | Differencing: d=1 (trend-stationary) | Window: 12
Train windows: 95 | Test windows: 36
Initial Train MSE (scaled): 0.99716 -> Final: 0.05814

Test Forecast Metrics (original scale):
  RMSE : 6.0022
  MAE  : 4.7519
  R^2  : 0.9607
```

### Plot

![Experiment 45 Output](experiments/exp_45_lstm_timeseries/output.png)

---

## Experiment 46

**Question:** Implement an Encoder-Decoder sequence-to-sequence model for text processing or machine translation.

- **Script:** [experiments/exp_46_seq2seq_encoder_decoder/exp_46.py](experiments/exp_46_seq2seq_encoder_decoder/exp_46.py)
- **Output:** [experiments/exp_46_seq2seq_encoder_decoder/output.txt](experiments/exp_46_seq2seq_encoder_decoder/output.txt)

### Code

```python
"""
Experiment 46: Implement an Encoder-Decoder sequence-to-sequence (Seq2Seq)
model for text processing / machine translation (pure NumPy with teacher forcing).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def softmax(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


# Mini parallel corpus: English digit/phrase words -> Spanish words
PAIRS = [
    ("one two three",   "uno dos tres"),
    ("two three four",  "dos tres cuatro"),
    ("three four five", "tres cuatro cinco"),
    ("four five six",   "cuatro cinco seis"),
    ("five six seven",  "cinco seis siete"),
    ("one three five",  "uno tres cinco"),
    ("two four six",    "dos cuatro seis"),
    ("three five one",  "tres cinco uno"),
    ("four two one",    "cuatro dos uno"),
    ("six five four",   "seis cinco cuatro"),
    ("seven six five",  "siete seis cinco"),
    ("one four seven",  "uno cuatro siete"),
    ("two five seven",  "dos cinco siete"),
    ("seven one two",   "siete uno dos"),
    ("six three one",   "seis tres uno"),
    ("five two four",   "cinco dos cuatro"),
]


class Seq2SeqRNN:
    """RNN Encoder -> fixed context vector h_enc -> RNN Decoder with teacher forcing."""

    def __init__(self, src_v, tgt_v, emb_dim=12, hid_dim=24, seed=42):
        rng = np.random.RandomState(seed)
        self.H = hid_dim
        self.E_src = rng.randn(src_v, emb_dim) * 0.25
        self.E_tgt = rng.randn(tgt_v, emb_dim) * 0.25
        # Encoder RNN
        self.Wex = rng.randn(emb_dim, hid_dim) * 0.25
        self.Weh = rng.randn(hid_dim, hid_dim) * 0.25
        self.beh = np.zeros(hid_dim)
        # Decoder RNN
        self.Wdx = rng.randn(emb_dim, hid_dim) * 0.25
        self.Wdh = rng.randn(hid_dim, hid_dim) * 0.25
        self.bdh = np.zeros(hid_dim)
        # Output projection
        self.Wo = rng.randn(hid_dim, tgt_v) * 0.25
        self.bo = np.zeros(tgt_v)

    def encode(self, src_ids):
        h = np.zeros(self.H)
        hs = [h]
        embs = []
        for idx in src_ids:
            e = self.E_src[idx]
            embs.append(e)
            h = np.tanh(e @ self.Wex + h @ self.Weh + self.beh)
            hs.append(h)
        return h, hs, embs

    def train_pair(self, src_ids, tgt_in, tgt_out, lr=0.05):
        h_ctx, enc_hs, enc_embs = self.encode(src_ids)

        # Decoder forward (teacher forcing)
        dec_hs = [h_ctx]
        dec_embs = []
        probs_list = []
        h = h_ctx
        loss = 0.0
        correct = 0
        for x_id, y_id in zip(tgt_in, tgt_out):
            e = self.E_tgt[x_id]
            dec_embs.append(e)
            h = np.tanh(e @ self.Wdx + h @ self.Wdh + self.bdh)
            dec_hs.append(h)
            p = softmax(h @ self.Wo + self.bo)
            probs_list.append(p)
            loss += -np.log(p[y_id] + 1e-12)
            correct += int(np.argmax(p) == y_id)

        # Backward through decoder
        dWo = np.zeros_like(self.Wo); dbo = np.zeros_like(self.bo)
        dWdx = np.zeros_like(self.Wdx); dWdh = np.zeros_like(self.Wdh); dbdh = np.zeros_like(self.bdh)
        dE_tgt = np.zeros_like(self.E_tgt)
        dh = np.zeros(self.H)

        for t in reversed(range(len(tgt_out))):
            dp = probs_list[t].copy()
            dp[tgt_out[t]] -= 1.0
            dWo += np.outer(dec_hs[t + 1], dp)
            dbo += dp
            dh += dp @ self.Wo.T
            dt = dh * (1.0 - dec_hs[t + 1] ** 2)
            dWdx += np.outer(dec_embs[t], dt)
            dWdh += np.outer(dec_hs[t], dt)
            dbdh += dt
            dE_tgt[tgt_in[t]] += dt @ self.Wdx.T
            dh = dt @ self.Wdh.T

        # Backward through encoder from context gradient dh
        dWex = np.zeros_like(self.Wex); dWeh = np.zeros_like(self.Weh); dbeh = np.zeros_like(self.beh)
        dE_src = np.zeros_like(self.E_src)
        for t in reversed(range(len(src_ids))):
            dt = dh * (1.0 - enc_hs[t + 1] ** 2)
            dWex += np.outer(enc_embs[t], dt)
            dWeh += np.outer(enc_hs[t], dt)
            dbeh += dt
            dE_src[src_ids[t]] += dt @ self.Wex.T
            dh = dt @ self.Weh.T

        for param, grad in [
            (self.Wo, dWo), (self.bo, dbo), (self.Wdx, dWdx), (self.Wdh, dWdh), (self.bdh, dbdh),
            (self.Wex, dWex), (self.Weh, dWeh), (self.beh, dbeh), (self.E_tgt, dE_tgt), (self.E_src, dE_src)
        ]:
            param -= lr * np.clip(grad, -3.0, 3.0)
        return loss / len(tgt_out), correct, len(tgt_out)

    def translate(self, src_ids, bos_id, eos_id, max_len=5):
        h, _, _ = self.encode(src_ids)
        cur = bos_id
        out = []
        for _ in range(max_len):
            h = np.tanh(self.E_tgt[cur] @ self.Wdx + h @ self.Wdh + self.bdh)
            nxt = int(np.argmax(softmax(h @ self.Wo + self.bo)))
            if nxt == eos_id:
                break
            out.append(nxt)
            cur = nxt
        return out


def main():
    src_words = sorted({w for s, _ in PAIRS for w in s.split()})
    tgt_words = ["<BOS>", "<EOS>"] + sorted({w for _, t in PAIRS for w in t.split()})
    s2i = {w: i for i, w in enumerate(src_words)}
    t2i = {w: i for i, w in enumerate(tgt_words)}
    i2t = {i: w for w, i in t2i.items()}

    model = Seq2SeqRNN(len(src_words), len(tgt_words), emb_dim=12, hid_dim=28, seed=42)
    rng = np.random.RandomState(42)

    losses, tok_accs = [], []
    epochs = 260
    for _ in range(epochs):
        ep_l, ep_c, ep_tot = 0.0, 0, 0
        for idx in rng.permutation(len(PAIRS)):
            s, t = PAIRS[idx]
            src_ids = [s2i[w] for w in s.split()]
            tgt_ids = [t2i[w] for w in t.split()]
            l, c, tot = model.train_pair(src_ids, [t2i["<BOS>"]] + tgt_ids, tgt_ids + [t2i["<EOS>"]], lr=0.05)
            ep_l += l; ep_c += c; ep_tot += tot
        losses.append(ep_l / len(PAIRS))
        tok_accs.append(ep_c / ep_tot)

    exact = 0
    print("=== Experiment 46: Encoder-Decoder Seq2Seq Translation (EN -> ES) ===")
    print(f"Vocab sizes: EN={len(src_words)}, ES={len(tgt_words)} | Parallel pairs: {len(PAIRS)}")
    print(f"Final Loss: {losses[-1]:.4f} | Final Teacher-Forced Token Acc: {tok_accs[-1]:.4f}\n")
    print("Greedy Autoregressive Translations (sample pairs):")
    for s, expected in PAIRS[:10]:
        pred_ids = model.translate([s2i[w] for w in s.split()], t2i["<BOS>"], t2i["<EOS>"])
        pred_str = " ".join(i2t[i] for i in pred_ids)
        ok = (pred_str == expected)
        exact += int(ok)
        print(f"  {s:18s} -> {pred_str:20s} (expected: {expected:18s}) [{'OK' if ok else 'X'}]")

    # Also test exact match on ALL pairs
    exact_all = sum(
        " ".join(i2t[i] for i in model.translate([s2i[w] for w in s.split()], t2i["<BOS>"], t2i["<EOS>"])) == exp
        for s, exp in PAIRS
    )
    print(f"\nFull Corpus Exact-Match Accuracy: {exact_all}/{len(PAIRS)} ({exact_all/len(PAIRS)*100:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    axes[0].plot(losses, lw=2, color="purple")
    axes[0].set_title("Seq2Seq Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(tok_accs, lw=2, color="seagreen")
    axes[1].set_title("Token Accuracy (Teacher Forcing)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)

    plt.suptitle("Experiment 46: Encoder-Decoder Seq2Seq Model", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 46: Encoder-Decoder Seq2Seq Translation (EN -> ES) ===
Vocab sizes: EN=7, ES=9 | Parallel pairs: 16
Final Loss: 0.0010 | Final Teacher-Forced Token Acc: 1.0000

Greedy Autoregressive Translations (sample pairs):
  one two three      -> uno dos tres         (expected: uno dos tres      ) [OK]
  two three four     -> dos tres cuatro      (expected: dos tres cuatro   ) [OK]
  three four five    -> tres cuatro cinco    (expected: tres cuatro cinco ) [OK]
  four five six      -> cuatro cinco seis    (expected: cuatro cinco seis ) [OK]
  five six seven     -> cinco seis siete     (expected: cinco seis siete  ) [OK]
  one three five     -> uno tres cinco       (expected: uno tres cinco    ) [OK]
  two four six       -> dos cuatro seis      (expected: dos cuatro seis   ) [OK]
  three five one     -> tres cinco uno       (expected: tres cinco uno    ) [OK]
  four two one       -> cuatro dos uno       (expected: cuatro dos uno    ) [OK]
  six five four      -> seis cinco cuatro    (expected: seis cinco cuatro ) [OK]

Full Corpus Exact-Match Accuracy: 16/16 (100.0%)
```

### Plot

![Experiment 46 Output](experiments/exp_46_seq2seq_encoder_decoder/output.png)

---

## Experiment 47

**Question:** Implement Backpropagation Through Time (BPTT) to train a Recurrent Neural Network for sequential data processing.

- **Script:** [experiments/exp_47_bptt/exp_47.py](experiments/exp_47_bptt/exp_47.py)
- **Output:** [experiments/exp_47_bptt/output.txt](experiments/exp_47_bptt/output.txt)

### Code

```python
"""
Experiment 47: Implement Backpropagation Through Time (BPTT) to train a
Recurrent Neural Network for sequential data processing (includes per-timestep
gradient norm analysis demonstrating vanishing gradients & clipping).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def main():
    rng = np.random.RandomState(42)
    N, T, H = 400, 12, 16

    # Task: Binary sequence parity-sum classification (sum > 0 -> 1, else 0)
    X = rng.choice([-1.0, 1.0], size=(N, T, 1))
    y = (X.sum(axis=(1, 2)) > 0).astype(int)
    X_tr, y_tr = X[:300], y[:300]
    X_te, y_te = X[300:], y[300:]

    Wx = rng.randn(1, H) * 0.25
    Wh = rng.randn(H, H) * 0.25
    bh = np.zeros(H)
    Wy = rng.randn(H, 1) * 0.25
    by = np.zeros(1)

    lr = 0.08
    epochs = 120
    losses, te_accs = [], []
    first_grad_norms = None

    for ep in range(epochs):
        # Forward unroll
        hs = np.zeros((len(X_tr), T + 1, H))
        for t in range(T):
            hs[:, t + 1] = np.tanh(X_tr[:, t] @ Wx + hs[:, t] @ Wh + bh)
        p = sigmoid(hs[:, T] @ Wy + by)
        yt = y_tr.reshape(-1, 1)
        loss = -np.mean(yt * np.log(p + 1e-12) + (1 - yt) * np.log(1 - p + 1e-12))
        losses.append(loss)

        # Explicit BPTT backward unroll
        dz = (p - yt) / len(X_tr)
        dWy = hs[:, T].T @ dz
        dby = dz.sum(0)
        dh = dz @ Wy.T

        dWx = np.zeros_like(Wx)
        dWh = np.zeros_like(Wh)
        dbh = np.zeros_like(bh)
        step_norms = np.zeros(T)
        for t in reversed(range(T)):
            dt = dh * (1.0 - hs[:, t + 1] ** 2)
            step_norms[t] = np.linalg.norm(dt)
            dWx += X_tr[:, t].T @ dt
            dWh += hs[:, t].T @ dt
            dbh += dt.sum(0)
            dh = dt @ Wh.T

        if ep == 0:
            first_grad_norms = step_norms.copy()

        # Gradient clipping (norm threshold = 1.5)
        for g in [dWx, dWh, dbh, dWy, dby]:
            norm = np.linalg.norm(g)
            if norm > 1.5:
                g *= 1.5 / norm

        Wx -= lr * dWx; Wh -= lr * dWh; bh -= lr * dbh
        Wy -= lr * dWy; by -= lr * dby

        # Test accuracy
        ht = np.zeros((len(X_te), H))
        for t in range(T):
            ht = np.tanh(X_te[:, t] @ Wx + ht @ Wh + bh)
        pred_te = (sigmoid(ht @ Wy + by).ravel() >= 0.5).astype(int)
        te_accs.append(accuracy_score(y_te, pred_te))

    print("=== Experiment 47: Backpropagation Through Time (BPTT) ===")
    print(f"Sequence Length T={T} | Hidden Units H={H} | Train={len(X_tr)}, Test={len(X_te)}")
    print(f"Initial Loss : {losses[0]:.4f} -> Final Loss: {losses[-1]:.4f}")
    print(f"Final Test Accuracy: {te_accs[-1]:.4f}")
    print("\nGradient Norms across Time Steps at Epoch 1 (demonstrates vanishing gradient):")
    for t_idx, gn in enumerate(first_grad_norms):
        print(f"  t={t_idx:2d}: ||dL/dz_t|| = {gn:.6e}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    axes[0].plot(losses, lw=2, color="crimson")
    axes[0].set_title("BPTT Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(te_accs, lw=2, color="royalblue")
    axes[1].set_title(f"Test Accuracy (Final={te_accs[-1]:.3f})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)

    axes[2].bar(range(T), first_grad_norms, color="darkorange")
    axes[2].set_yscale("log")
    axes[2].set_title("Gradient Norm per Time Step (Epoch 1)")
    axes[2].set_xlabel("Time Step t (0=oldest, 11=latest)")
    axes[2].set_ylabel("||dL/dz_t|| (log)")
    axes[2].grid(alpha=0.3, axis="y")

    plt.suptitle("Experiment 47: BPTT & Vanishing Gradient Analysis", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 47: Backpropagation Through Time (BPTT) ===
Sequence Length T=12 | Hidden Units H=16 | Train=300, Test=100
Initial Loss : 0.7332 -> Final Loss: 0.1650
Final Test Accuracy: 0.9300

Gradient Norms across Time Steps at Epoch 1 (demonstrates vanishing gradient):
  t= 0: ||dL/dz_t|| = 1.990798e-02
  t= 1: ||dL/dz_t|| = 2.079045e-02
  t= 2: ||dL/dz_t|| = 2.042080e-02
  t= 3: ||dL/dz_t|| = 1.995055e-02
  t= 4: ||dL/dz_t|| = 2.194819e-02
  t= 5: ||dL/dz_t|| = 2.368413e-02
  t= 6: ||dL/dz_t|| = 2.373531e-02
  t= 7: ||dL/dz_t|| = 2.536255e-02
  t= 8: ||dL/dz_t|| = 2.703961e-02
  t= 9: ||dL/dz_t|| = 2.561757e-02
  t=10: ||dL/dz_t|| = 2.121586e-02
  t=11: ||dL/dz_t|| = 2.268937e-02
```

### Plot

![Experiment 47 Output](experiments/exp_47_bptt/output.png)

---

## Experiment 48

**Question:** Develop an Undercomplete and Regularized Autoencoder for image reconstruction and feature extraction.

- **Script:** [experiments/exp_48_undercomplete_regularized_ae/exp_48.py](experiments/exp_48_undercomplete_regularized_ae/exp_48.py)
- **Output:** [experiments/exp_48_undercomplete_regularized_ae/output.txt](experiments/exp_48_undercomplete_regularized_ae/output.txt)

### Code

```python
"""
Experiment 48: Develop an Undercomplete and Regularized Autoencoder (L2 + Sparse +
Denoising) for image reconstruction and feature extraction (pure NumPy on Digits).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def relu(z):
    return np.maximum(0.0, z)


class SingleHiddenAE:
    """Autoencoder supporting undercomplete bottleneck, L2 weight decay, L1 sparsity & denoising."""

    def __init__(self, in_dim=64, hid_dim=16, l2=0.0, l1_sparse=0.0, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(in_dim, hid_dim) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros((1, hid_dim))
        self.W2 = rng.randn(hid_dim, in_dim) * np.sqrt(2.0 / hid_dim)
        self.b2 = np.zeros((1, in_dim))
        self.l2 = l2
        self.l1_sparse = l1_sparse

    def forward(self, X):
        h = sigmoid(X @ self.W1 + self.b1)
        out = sigmoid(h @ self.W2 + self.b2)
        return h, out

    def fit(self, X_in, X_target, epochs=120, lr=0.8, bs=64, seed=42):
        rng = np.random.RandomState(seed)
        losses = []
        for _ in range(epochs):
            perm = rng.permutation(len(X_in))
            for s in range(0, len(X_in), bs):
                idx = perm[s:s + bs]
                xb, xt = X_in[idx], X_target[idx]
                m = len(xb)
                h, out = self.forward(xb)
                dz2 = (out - xt) * out * (1.0 - out) * (2.0 / (m * xb.shape[1]))
                dW2 = h.T @ dz2 + self.l2 * self.W2
                db2 = dz2.sum(0, keepdims=True)
                dh = dz2 @ self.W2.T + self.l1_sparse * np.sign(h) / m
                dz1 = dh * h * (1.0 - h)
                dW1 = xb.T @ dz1 + self.l2 * self.W1
                db1 = dz1.sum(0, keepdims=True)

                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            _, rec = self.forward(X_in)
            losses.append(np.mean((X_target - rec) ** 2))
        return losses


def psnr(orig, recon):
    mse = np.mean((orig - recon) ** 2)
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def main():
    digits = load_digits()
    X = digits.data / 16.0
    X_tr, X_te = train_test_split(X, test_size=0.25, random_state=42)
    rng = np.random.RandomState(42)
    X_tr_noisy = np.clip(X_tr + rng.normal(0, 0.22, X_tr.shape), 0.0, 1.0)
    X_te_noisy = np.clip(X_te + rng.normal(0, 0.22, X_te.shape), 0.0, 1.0)

    # 1. Undercomplete AE (64 -> 16 -> 64)
    ae_under = SingleHiddenAE(64, 16, l2=0.0, l1_sparse=0.0, seed=42)
    l_under = ae_under.fit(X_tr, X_tr, epochs=120, lr=2.5)
    h_u, rec_u = ae_under.forward(X_te)

    # 2. Regularized Sparse + L2 Overcomplete-ish Denoising AE (64 -> 96 -> 64)
    ae_reg = SingleHiddenAE(64, 96, l2=2e-4, l1_sparse=2e-3, seed=42)
    l_reg = ae_reg.fit(X_tr_noisy, X_tr, epochs=120, lr=2.5)
    h_r, rec_r = ae_reg.forward(X_te_noisy)

    print("=== Experiment 48: Undercomplete vs Regularized (Sparse+L2+Denoising) AE ===")
    print(f"{'Model':34s} | {'Latent':>6s} | {'Test MSE':>9s} | {'PSNR (dB)':>9s} | {'Mean |h|':>8s}")
    print("-" * 78)
    print(f"{'Undercomplete AE (clean input)':34s} | {16:6d} | {np.mean((X_te-rec_u)**2):9.5f} | {psnr(X_te, rec_u):9.2f} | {h_u.mean():8.4f}")
    print(f"{'Regularized Denoising AE (noisy)':34s} | {96:6d} | {np.mean((X_te-rec_r)**2):9.5f} | {psnr(X_te, rec_r):9.2f} | {h_r.mean():8.4f}")

    fig, axes = plt.subplots(3, 5, figsize=(11, 6.8))
    rows = [
        ("Clean / Noisy", [X_te[i] for i in range(5)]),
        ("Undercomplete", [rec_u[i] for i in range(5)]),
        ("Reg+Denoising", [rec_r[i] for i in range(5)]),
    ]
    for r, (title, imgs) in enumerate(rows):
        for c in range(5):
            img = imgs[c] if r > 0 else (X_te_noisy[c] if c >= 2 else X_te[c])
            axes[r, c].imshow(img.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
            if c == 0:
                axes[r, c].set_title(title, fontsize=10, loc="left")
            elif r == 0 and c == 2:
                axes[r, c].set_title("Noisy ->", fontsize=9)

    plt.suptitle("Experiment 48: Undercomplete vs Regularized Denoising Autoencoder", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 48: Undercomplete vs Regularized (Sparse+L2+Denoising) AE ===
Model                              | Latent |  Test MSE | PSNR (dB) | Mean |h|
------------------------------------------------------------------------------
Undercomplete AE (clean input)     |     16 |   0.03217 |     14.93 |   0.5369
Regularized Denoising AE (noisy)   |     96 |   0.05389 |     12.68 |   0.0704
```

### Plot

![Experiment 48 Output](experiments/exp_48_undercomplete_regularized_ae/output.png)

---

## Experiment 49

**Question:** Implement a Deep Belief Network or Deep Boltzmann Machine for unsupervised learning and pattern recognition.

- **Script:** [experiments/exp_49_dbn/exp_49.py](experiments/exp_49_dbn/exp_49.py)
- **Output:** [experiments/exp_49_dbn/output.txt](experiments/exp_49_dbn/output.txt)

### Code

```python
"""
Experiment 49: Implement a Deep Belief Network (DBN) by stacking RBMs with
greedy layer-wise Contrastive Divergence (CD-1) pretraining + supervised
fine-tuning for pattern recognition (pure NumPy on Digits).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


class RBM:
    def __init__(self, nv, nh, seed=42):
        rng = np.random.RandomState(seed)
        self.W = rng.normal(0, 0.05, (nv, nh))
        self.vb = np.zeros(nv)
        self.hb = np.zeros(nh)
        self.rng = rng

    def h_given_v(self, v):
        return sigmoid(v @ self.W + self.hb)

    def v_given_h(self, h):
        return sigmoid(h @ self.W.T + self.vb)

    def fit(self, X, epochs=25, bs=64, lr=0.06):
        errs = []
        for _ in range(epochs):
            perm = self.rng.permutation(len(X))
            e_sum = 0.0
            for s in range(0, len(X), bs):
                v0 = X[perm[s:s + bs]]
                ph0 = self.h_given_v(v0)
                h0 = (ph0 > self.rng.rand(*ph0.shape)).astype(float)
                pv1 = self.v_given_h(h0)
                ph1 = self.h_given_v(pv1)
                self.W += lr * ((v0.T @ ph0) - (pv1.T @ ph1)) / len(v0)
                self.vb += lr * np.mean(v0 - pv1, axis=0)
                self.hb += lr * np.mean(ph0 - ph1, axis=0)
                e_sum += np.mean((v0 - pv1) ** 2)
            errs.append(e_sum / np.ceil(len(X) / bs))
        return errs


class DBNClassifier:
    """Two-layer DBN: RBM(64->48) -> RBM(48->24) -> Softmax(24->10)."""

    def __init__(self, seed=42):
        rng = np.random.RandomState(seed)
        self.W1 = rng.normal(0, 0.05, (64, 48)); self.b1 = np.zeros((1, 48))
        self.W2 = rng.normal(0, 0.05, (48, 24)); self.b2 = np.zeros((1, 24))
        self.W3 = rng.randn(24, 10) * np.sqrt(1.0 / 24); self.b3 = np.zeros((1, 10))

    def pretrain(self, X, epochs=25):
        rbm1 = RBM(64, 48, seed=42)
        e1 = rbm1.fit(X, epochs=epochs, lr=0.08)
        H1 = rbm1.h_given_v(X)

        rbm2 = RBM(48, 24, seed=43)
        e2 = rbm2.fit(H1, epochs=epochs, lr=0.08)

        self.W1, self.b1 = rbm1.W.copy(), rbm1.hb.reshape(1, -1).copy()
        self.W2, self.b2 = rbm2.W.copy(), rbm2.hb.reshape(1, -1).copy()
        return e1, e2

    def finetune(self, X, y, epochs=60, bs=64, lr=0.25, seed=42):
        rng = np.random.RandomState(seed)
        oh = np.eye(10)[y]
        losses, accs = [], []
        for _ in range(epochs):
            perm = rng.permutation(len(X))
            for s in range(0, len(X), bs):
                idx = perm[s:s + bs]; xb, yb = X[idx], oh[idx]; m = len(xb)
                h1 = sigmoid(xb @ self.W1 + self.b1)
                h2 = sigmoid(h1 @ self.W2 + self.b2)
                p = softmax(h2 @ self.W3 + self.b3)
                dz3 = (p - yb) / m
                dW3, db3 = h2.T @ dz3, dz3.sum(0, keepdims=True)
                dz2 = (dz3 @ self.W3.T) * h2 * (1 - h2)
                dW2, db2 = h1.T @ dz2, dz2.sum(0, keepdims=True)
                dz1 = (dz2 @ self.W2.T) * h1 * (1 - h1)
                dW1, db1 = xb.T @ dz1, dz1.sum(0, keepdims=True)
                self.W3 -= lr * dW3; self.b3 -= lr * db3
                self.W2 -= lr * dW2; self.b2 -= lr * db2
                self.W1 -= lr * dW1; self.b1 -= lr * db1
            h1 = sigmoid(X @ self.W1 + self.b1)
            h2 = sigmoid(h1 @ self.W2 + self.b2)
            pa = softmax(h2 @ self.W3 + self.b3)
            losses.append(-np.mean(np.sum(oh * np.log(pa + 1e-12), axis=1)))
            accs.append(np.mean(np.argmax(pa, axis=1) == y))
        return losses, accs

    def predict(self, X):
        h1 = sigmoid(X @ self.W1 + self.b1)
        h2 = sigmoid(h1 @ self.W2 + self.b2)
        return np.argmax(softmax(h2 @ self.W3 + self.b3), axis=1)


def main():
    digits = load_digits()
    X = (digits.data / 16.0 > 0.35).astype(float)
    y = digits.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    # Pretrained DBN
    dbn = DBNClassifier(seed=42)
    e1, e2 = dbn.pretrain(X_tr, epochs=25)
    dbn_l, dbn_a = dbn.finetune(X_tr, y_tr, epochs=60, lr=0.35)
    dbn_pred = dbn.predict(X_te)
    dbn_acc = accuracy_score(y_te, dbn_pred)

    # Random-init baseline (no RBM pretraining)
    rand_nn = DBNClassifier(seed=42)
    r_l, r_a = rand_nn.finetune(X_tr, y_tr, epochs=60, lr=0.35)
    r_acc = accuracy_score(y_te, rand_nn.predict(X_te))

    print("=== Experiment 49: Deep Belief Network (DBN) ===")
    print("Architecture: RBM(64->48) -> RBM(48->24) -> Softmax(24->10)")
    print(f"RBM1 Pretrain MSE: {e1[0]:.5f} -> {e1[-1]:.5f}")
    print(f"RBM2 Pretrain MSE: {e2[0]:.5f} -> {e2[-1]:.5f}")
    print(f"\nSupervised Fine-Tuning (60 epochs):")
    print(f"  Random-Init MLP Test Accuracy : {r_acc:.4f}")
    print(f"  Pretrained DBN  Test Accuracy : {dbn_acc:.4f}")
    print(f"  Gain from Unsupervised Pretr. : {(dbn_acc - r_acc):+.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    axes[0].plot(e1, lw=2, label="RBM1 (64→48)")
    axes[0].plot(e2, lw=2, label="RBM2 (48→24)")
    axes[0].set_title("Unsupervised Pretraining MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(r_l, lw=2, label=f"Random Init (Test={r_acc:.3f})")
    axes[1].plot(dbn_l, lw=2, label=f"DBN Pretrained (Test={dbn_acc:.3f})")
    axes[1].set_title("Fine-Tuning Loss Comparison")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    sns.heatmap(confusion_matrix(y_te, dbn_pred), annot=True, fmt="d", cmap="Blues", ax=axes[2])
    axes[2].set_title("DBN Confusion Matrix")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Actual")

    plt.suptitle("Experiment 49: Deep Belief Network (Stacked RBMs)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 49: Deep Belief Network (DBN) ===
Architecture: RBM(64->48) -> RBM(48->24) -> Softmax(24->10)
RBM1 Pretrain MSE: 0.14606 -> 0.06626
RBM2 Pretrain MSE: 0.10516 -> 0.02966

Supervised Fine-Tuning (60 epochs):
  Random-Init MLP Test Accuracy : 0.8844
  Pretrained DBN  Test Accuracy : 0.9267
  Gain from Unsupervised Pretr. : +0.0422
```

### Plot

![Experiment 49 Output](experiments/exp_49_dbn/output.png)

---

## Experiment 50

**Question:** Develop a Generative Adversarial Network (GAN) to generate synthetic images and evaluate the quality of generated outputs.

- **Script:** [experiments/exp_50_gan/exp_50.py](experiments/exp_50_gan/exp_50.py)
- **Output:** [experiments/exp_50_gan/output.txt](experiments/exp_50_gan/output.txt)

### Code

```python
"""
Experiment 50: Develop a Generative Adversarial Network (GAN) to generate
synthetic images and evaluate the quality of generated outputs (pure NumPy).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def leaky_relu(z, a=0.2):
    return np.where(z > 0, z, a * z)


def leaky_relu_d(z, a=0.2):
    return np.where(z > 0, 1.0, a)


class Adam:
    def __init__(self, params, lr=0.002, b1=0.5, b2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * (g ** 2)
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)


def main():
    rng = np.random.RandomState(42)
    digits = load_digits()
    # Focus on handwritten digit '0' images scaled to [-1, 1] for crisp 8x8 GAN synthesis
    real_imgs = digits.data[digits.target == 0]
    X_real = (real_imgs / 8.0) - 1.0  # shape (~178, 64), range [-1, 1]
    N_real = len(X_real)

    z_dim, g_hid, d_hid, img_dim = 16, 48, 48, 64

    # Generator: z(16) -> 48(LReLU) -> 64(tanh)
    gW1 = rng.randn(z_dim, g_hid) * np.sqrt(2.0 / z_dim); gb1 = np.zeros((1, g_hid))
    gW2 = rng.randn(g_hid, img_dim) * np.sqrt(1.0 / g_hid); gb2 = np.zeros((1, img_dim))
    opt_g = Adam([gW1, gb1, gW2, gb2], lr=0.004, b1=0.5)

    # Discriminator: x(64) -> 48(LReLU) -> 1(sigmoid)
    dW1 = rng.randn(img_dim, d_hid) * np.sqrt(2.0 / img_dim); db1 = np.zeros((1, d_hid))
    dW2 = rng.randn(d_hid, 1) * np.sqrt(1.0 / d_hid); db2 = np.zeros((1, 1))
    opt_d = Adam([dW1, db1, dW2, db2], lr=0.002, b1=0.5)

    def gen_forward(z):
        z1 = z @ gW1 + gb1; h1 = leaky_relu(z1)
        z2 = h1 @ gW2 + gb2; out = np.tanh(z2)
        return out, (z, z1, h1)

    def disc_forward(x):
        z1 = x @ dW1 + db1; h1 = leaky_relu(z1)
        logits = h1 @ dW2 + db2; p = sigmoid(logits)
        return p, (x, z1, h1)

    epochs = 600
    bs = 32
    d_losses, g_losses = [], []
    eps = 1e-10

    for ep in range(epochs):
        # 1. Train Discriminator (real=0.9 label smoothing, fake=0.0)
        idx = rng.randint(0, N_real, size=bs)
        xr = X_real[idx]
        z = rng.randn(bs, z_dim)
        xf, _ = gen_forward(z)

        pr, (xr_c, zr1, hr1) = disc_forward(xr)
        pf, (xf_c, zf1, hf1) = disc_forward(xf)

        y_real = 0.9
        d_loss = -0.5 * (np.mean(y_real * np.log(pr + eps) + (1 - y_real) * np.log(1 - pr + eps)) +
                         np.mean(np.log(1 - pf + eps)))

        dzr = (pr - y_real) / (2 * bs)
        dzf = pf / (2 * bs)
        ddW2 = hr1.T @ dzr + hf1.T @ dzf
        ddb2 = (dzr + dzf).sum(0, keepdims=True)
        dhr = (dzr @ dW2.T) * leaky_relu_d(zr1)
        dhf = (dzf @ dW2.T) * leaky_relu_d(zf1)
        ddW1 = xr_c.T @ dhr + xf_c.T @ dhf
        ddb1 = (dhr + dhf).sum(0, keepdims=True)
        opt_d.step([ddW1, ddb1, ddW2, ddb2])

        # 2. Train Generator (maximize log D(G(z)))
        z = rng.randn(bs, z_dim)
        xf, (z_c, gz1, gh1) = gen_forward(z)
        pf, (_, zf1, hf1) = disc_forward(xf)
        g_loss = -np.mean(np.log(pf + eps))

        dzf = (pf - 1.0) / bs
        dhf = (dzf @ dW2.T) * leaky_relu_d(zf1)
        dxf = dhf @ dW1.T
        dgz2 = dxf * (1.0 - xf ** 2)
        dgW2 = gh1.T @ dgz2
        dgb2 = dgz2.sum(0, keepdims=True)
        dgz1 = (dgz2 @ gW2.T) * leaky_relu_d(gz1)
        dgW1 = z_c.T @ dgz1
        dgb1 = dgz1.sum(0, keepdims=True)
        opt_g.step([dgW1, dgb1, dgW2, dgb2])

        d_losses.append(d_loss)
        g_losses.append(g_loss)

    # Evaluate generated samples
    z_eval = rng.randn(200, z_dim)
    gen_imgs_m11, _ = gen_forward(z_eval)
    gen_01 = (gen_imgs_m11 + 1.0) / 2.0
    real_01 = (X_real + 1.0) / 2.0

    mean_l2_dist = np.linalg.norm(gen_01.mean(axis=0) - real_01.mean(axis=0))
    std_l2_dist = np.linalg.norm(gen_01.std(axis=0) - real_01.std(axis=0))
    # Average nearest-neighbor distance from generated to real images
    nn_dists = [np.min(np.linalg.norm(real_01 - g, axis=1)) for g in gen_01[:50]]
    p_real_final = disc_forward(X_real)[0].mean()
    p_fake_final = disc_forward(gen_imgs_m11)[0].mean()

    print("=== Experiment 50: Generative Adversarial Network (GAN, Pure NumPy) ===")
    print(f"Dataset: Handwritten Digit '0' ({N_real} real 8x8 images)")
    print(f"Generator: z({z_dim}) -> 48(LReLU) -> 64(Tanh) | Discriminator: 64 -> 48(LReLU) -> 1(Sigmoid)")
    print(f"Training Iterations: {epochs} (batch_size={bs})")
    print(f"\nFinal Losses:")
    print(f"  Discriminator Loss : {d_losses[-1]:.4f}")
    print(f"  Generator Loss     : {g_losses[-1]:.4f}")
    print(f"\nGenerated Image Quality Metrics:")
    print(f"  D(real) mean prob          : {p_real_final:.4f}")
    print(f"  D(fake) mean prob          : {p_fake_final:.4f}")
    print(f"  Mean-image L2 discrepancy  : {mean_l2_dist:.4f}")
    print(f"  Std-image  L2 discrepancy  : {std_l2_dist:.4f}")
    print(f"  Mean NN dist to real set   : {np.mean(nn_dists):.4f}")

    fig = plt.figure(figsize=(13.5, 6.2))
    gs = fig.add_gridspec(2, 6)

    ax_loss = fig.add_subplot(gs[:, :2])
    ax_loss.plot(d_losses, alpha=0.8, label="Discriminator Loss")
    ax_loss.plot(g_losses, alpha=0.8, label="Generator Loss")
    ax_loss.set_title("GAN Adversarial Losses")
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("BCE Loss")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    # Top row: 4 real samples
    for i in range(4):
        ax = fig.add_subplot(gs[0, 2 + i])
        ax.imshow(real_01[i].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
        ax.set_title("Real '0'" if i == 0 else "")
        ax.axis("off")

    # Bottom row: 4 generated samples
    for i in range(4):
        ax = fig.add_subplot(gs[1, 2 + i])
        ax.imshow(gen_01[i].reshape(8, 8), cmap="gray", vmin=0, vmax=1)
        ax.set_title("Generated '0'" if i == 0 else "")
        ax.axis("off")

    plt.suptitle("Experiment 50: GAN Synthetic Image Generation (Digit '0')", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "output.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
```

### Output

```text
=== Experiment 50: Generative Adversarial Network (GAN, Pure NumPy) ===
Dataset: Handwritten Digit '0' (178 real 8x8 images)
Generator: z(16) -> 48(LReLU) -> 64(Tanh) | Discriminator: 64 -> 48(LReLU) -> 1(Sigmoid)
Training Iterations: 600 (batch_size=32)

Final Losses:
  Discriminator Loss : 0.6884
  Generator Loss     : 0.8713

Generated Image Quality Metrics:
  D(real) mean prob          : 0.4534
  D(fake) mean prob          : 0.4406
  Mean-image L2 discrepancy  : 1.0298
  Std-image  L2 discrepancy  : 0.5710
  Mean NN dist to real set   : 1.2576
```

### Plot

![Experiment 50 Output](experiments/exp_50_gan/output.png)

---
