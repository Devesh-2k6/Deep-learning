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
