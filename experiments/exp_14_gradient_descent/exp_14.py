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
