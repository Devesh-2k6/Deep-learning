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
