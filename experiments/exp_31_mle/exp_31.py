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
