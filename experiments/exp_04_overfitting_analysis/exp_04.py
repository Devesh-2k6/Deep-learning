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
