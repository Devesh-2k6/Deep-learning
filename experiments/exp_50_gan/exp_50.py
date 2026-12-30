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
