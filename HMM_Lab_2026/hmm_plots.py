"""
HMM - تعليم الآلة 2026 (Lecture 4)  |  Practical code, part 2: the pictures.

Saves five figures into ./figures :
    01_trellis_forward.png   the tiny example, alpha on every circle
    02_trellis_viterbi.png   the weather example, the best path in orange
    03_paths_bar.png         the 8 stories of T-shirt, jacket, umbrella
    04_paths_explosion.png   N^T paths vs N^2*T steps
    05_baum_welch.png        log P(O) climbing while EM learns

Run:
    python3 hmm_plots.py
"""
import itertools
import os
import sys

import numpy as np
import matplotlib

if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")            # so it also runs on a server / Colab without a screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

RAINY, SUNNY = "#2f6fb3", "#e8a33d"
ORANGE, TEAL, GREY = "#e2601a", "#1f9e8f", "#b9b9b9"


# ---------------------------------------------------------------- tiny models
def forward(pi, A, B, obs):
    T, N = len(obs), len(pi)
    a = np.zeros((T, N))
    a[0] = pi * B[:, obs[0]]
    for t in range(1, T):
        a[t] = (a[t - 1] @ A) * B[:, obs[t]]
    return a


def viterbi(pi, A, B, obs):
    T, N = len(obs), len(pi)
    d = np.zeros((T, N))
    psi = np.zeros((T, N), int)
    d[0] = pi * B[:, obs[0]]
    for t in range(1, T):
        for j in range(N):
            cand = d[t - 1] * A[:, j]
            psi[t, j] = int(np.argmax(cand))
            d[t, j] = cand[psi[t, j]] * B[j, obs[t]]
    path = [int(np.argmax(d[-1]))]
    for t in range(T - 1, 0, -1):
        path.append(int(psi[t, path[-1]]))
    return d, psi, path[::-1]


def draw_trellis(ax, values, labels_state, labels_obs, title, best_path=None,
                 arrows=None, colors=None):
    """values: (T, N) array printed inside the circles."""
    T, N = values.shape
    xs = np.arange(T) * 2.0
    ys = np.arange(N)[::-1] * 2.0
    # all arrows first, so circles sit on top
    for t in range(T - 1):
        for i in range(N):
            for j in range(N):
                on_best = best_path is not None and best_path[t] == i and best_path[t + 1] == j
                col = ORANGE if on_best else (GREY if best_path is not None else TEAL)
                lw = 3.0 if on_best else 1.2
                style = "-" if (best_path is None or on_best) else (0, (3, 3))
                ax.add_patch(FancyArrowPatch((xs[t] + 0.34, ys[i]), (xs[t + 1] - 0.34, ys[j]),
                                             arrowstyle="-|>", mutation_scale=13,
                                             color=col, lw=lw, linestyle=style, alpha=0.95))
                if arrows is not None:
                    f = 0.30 if i < j else 0.70          # keep the two crossed labels apart
                    mx = xs[t] + (xs[t + 1] - xs[t]) * f
                    my = ys[i] + (ys[j] - ys[i]) * f + 0.16
                    ax.text(mx, my, f"{arrows[t, i, j]:.4g}", fontsize=7.5, ha="center",
                            color=col, zorder=5,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.6))
    for t in range(T):
        for j in range(N):
            c = colors[j] if colors else TEAL
            ax.add_patch(Circle((xs[t], ys[j]), 0.33, facecolor="white",
                                edgecolor=c, lw=2.2, zorder=3))
            ax.text(xs[t], ys[j], f"{values[t, j]:.4g}", ha="center", va="center",
                    fontsize=9, zorder=4, fontweight="bold")
    for j in range(N):
        ax.text(-1.15, ys[j], labels_state[j], ha="right", va="center", fontsize=10)
    for t in range(T):
        ax.text(xs[t], ys.max() + 0.75, labels_obs[t], ha="center", fontsize=9, style="italic")
    ax.set_title(title, fontsize=11, pad=14)
    ax.set_xlim(-1.9, xs.max() + 0.9)
    ax.set_ylim(ys.min() - 0.8, ys.max() + 1.3)
    ax.axis("off")


# =====================================================================
# 1 + 2 | the two trellises
# =====================================================================
states = ["Rainy", "Sunny"]

# tiny example
pi_t = np.array([0.5, 0.5])
A_t = np.array([[0.6, 0.4], [0.2, 0.8]])
B_t = np.array([[0.2, 0.8], [0.9, 0.1]])
obs_t = [0, 1]                      # T-shirt, umbrella
al = forward(pi_t, A_t, B_t, obs_t)
dl, _, path_t = viterbi(pi_t, A_t, B_t, obs_t)

fig, ax = plt.subplots(figsize=(7.2, 4.2))
draw_trellis(ax, al, states, ["T-shirt", "umbrella"],
             "Forward: every circle keeps the total chance  (P = 0.12 + 0.04 = 0.16)",
             colors=[RAINY, SUNNY])
fig.tight_layout()
fig.savefig(os.path.join(FIG, "01_trellis_forward.png"), dpi=160)
plt.close(fig)

# weather example, Viterbi
pi_w = np.array([0.6, 0.4])
A_w = np.array([[0.7, 0.3], [0.4, 0.6]])
B_w = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])
obs_w = [0, 1, 2]                   # T-shirt, jacket, umbrella
dw, psiw, path_w = viterbi(pi_w, A_w, B_w, obs_w)
arrows = np.zeros((2, 2, 2))
for t in range(2):
    for i in range(2):
        for j in range(2):
            arrows[t, i, j] = dw[t, i] * A_w[i, j]

fig, ax = plt.subplots(figsize=(8.2, 4.4))
draw_trellis(ax, dw, states, ["T-shirt", "jacket", "umbrella"],
             "Viterbi: keep only the best way in  (best story: Sunny -> Rainy -> Rainy = 0.01344)",
             best_path=path_w, arrows=arrows, colors=[RAINY, SUNNY])
fig.tight_layout()
fig.savefig(os.path.join(FIG, "02_trellis_viterbi.png"), dpi=160)
plt.close(fig)


# =====================================================================
# 3 | the 8 stories
# =====================================================================
def path_prob(path, obs, pi, A, B):
    p = pi[path[0]] * B[path[0], obs[0]]
    for t in range(1, len(path)):
        p *= A[path[t - 1], path[t]] * B[path[t], obs[t]]
    return p


paths = list(itertools.product(range(2), repeat=3))
probs = [path_prob(p, obs_w, pi_w, A_w, B_w) for p in paths]
names = [" ".join(states[i][0] for i in p) for p in paths]
order = np.argsort(probs)[::-1]

fig, ax = plt.subplots(figsize=(8.2, 4.0))
bars = ax.bar([names[i] for i in order], [probs[i] for i in order],
              color=[ORANGE if i == order[0] else TEAL for i in order])
for b, i in zip(bars, order):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.0004,
            f"{probs[i]:.5f}", ha="center", fontsize=8.5)
ax.set_ylabel("probability of this story")
ax.set_title(f"The 8 weather stories for T-shirt, jacket, umbrella  "
             f"(they add up to {sum(probs):.5f} = P(O))", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "03_paths_bar.png"), dpi=160)
plt.close(fig)


# =====================================================================
# 4 | why we need Forward / Viterbi
# =====================================================================
T = np.arange(1, 16)
for N, col in ((2, TEAL), (3, ORANGE), (5, RAINY)):
    ax = plt.gca()
    ax.plot(T, N ** T, color=col, lw=2, label=f"brute force  N^T   (N={N})")
    ax.plot(T, N ** 2 * T, color=col, lw=1.4, ls="--", label=f"smart method  N^2*T  (N={N})")
plt.yscale("log")
plt.xlabel("sequence length T (days)")
plt.ylabel("number of operations (log scale)")
plt.title("Brute force explodes, dynamic programming does not", fontsize=11)
plt.legend(fontsize=7.5, ncol=2, loc="lower right")
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "04_paths_explosion.png"), dpi=160)
plt.close()


# =====================================================================
# 5 | Baum-Welch climbing
# =====================================================================
def forward_scaled(pi, A, B, seq):
    T, N = len(seq), len(pi)
    a, c = np.zeros((T, N)), np.zeros(T)
    a[0] = pi * B[:, seq[0]]
    c[0] = 1 / a[0].sum()
    a[0] *= c[0]
    for t in range(1, T):
        a[t] = (a[t - 1] @ A) * B[:, seq[t]]
        c[t] = 1 / a[t].sum()
        a[t] *= c[t]
    return a, c


def backward_scaled(A, B, seq, c):
    T, N = len(seq), A.shape[0]
    b = np.zeros((T, N))
    b[-1] = 1
    for t in range(T - 2, -1, -1):
        b[t] = (A @ (B[:, seq[t + 1]] * b[t + 1])) * c[t + 1]
    return b


def baum_welch(seqs, N, M, n_iter=60, seed=0):
    rng = np.random.default_rng(seed)
    pi = rng.random(N) / N
    A = rng.random((N, N)) + 0.1
    B = rng.random((N, M)) + 0.1
    pi /= pi.sum()
    A /= A.sum(1, keepdims=True)
    B /= B.sum(1, keepdims=True)
    hist = []
    for _ in range(n_iter):
        pi_c, A_c, B_c, ll = np.zeros(N), np.zeros((N, N)), np.zeros((N, M)), 0.0
        for seq in seqs:
            a, c = forward_scaled(pi, A, B, seq)
            b = backward_scaled(A, B, seq, c)
            ll += -np.log(c).sum()
            g = a * b
            g /= g.sum(1, keepdims=True)
            pi_c += g[0]
            for t in range(len(seq) - 1):
                xi = (a[t][:, None] * A) * (B[:, seq[t + 1]] * b[t + 1])[None, :]
                xi /= xi.sum()
                A_c += xi
            for t, o in enumerate(seq):
                B_c[:, o] += g[t]
        eps = 1e-3
        pi = (pi_c + eps) / (pi_c.sum() + eps * N)
        A = (A_c + eps) / (A_c.sum(1, keepdims=True) + eps * N)
        B = (B_c + eps) / (B_c.sum(1, keepdims=True) + eps * M)
        hist.append(ll)
    return hist


rng = np.random.default_rng(7)
seqs = []
for _ in range(200):
    s = rng.choice(2, p=pi_w)
    seq = []
    for _ in range(20):
        seq.append(int(rng.choice(3, p=B_w[s])))
        s = int(rng.choice(2, p=A_w[s]))
    seqs.append(seq)

hist = baum_welch(seqs, 2, 3, n_iter=60, seed=2)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(range(1, len(hist) + 1), hist, color=TEAL, lw=2)
ax.set_xlabel("iteration")
ax.set_ylabel("log P(O | lambda)")
ax.set_title("Baum-Welch (EM): the data only gets more likely, never less", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "05_baum_welch.png"), dpi=160)
plt.close(fig)

print("saved:")
for f in sorted(os.listdir(FIG)):
    print("  figures/" + f)
