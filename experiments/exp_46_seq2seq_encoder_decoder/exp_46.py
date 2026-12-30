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
