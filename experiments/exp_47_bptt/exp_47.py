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
