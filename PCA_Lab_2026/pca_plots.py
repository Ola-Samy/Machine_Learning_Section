"""
PCA - تعليم الآلة 2026 (Lecture 3)  |  Practical code, part 2: the pictures.

Saves six figures into ./figures :
    01_idea.png       the 5 students, the mean, and PC1 (the best direction to look from)
    02_project.png    every point falls on PC1 and takes one score
    03_rebuild.png    going back from one score: real vs rebuilt points
    04_scree_iris.png how much each component carries (Iris, 4 columns)
    05_iris_pca.png   Iris squeezed into 2 columns, coloured by species
    06_scaling.png    the same PCA with and without scaling

Run:
    python3 pca_plots.py
"""
import os
import sys

import numpy as np
import matplotlib

if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, ORANGE, GREY, TEAL = "#1f3b73", "#e2601a", "#9aa5b1", "#1f9e8f"


# =====================================================================
# the lecture's example
# =====================================================================
names = ["A", "B", "C", "D", "E"]
X = np.array([[2, 1], [3, 4], [4, 3], [5, 6], [6, 6]], float)
mean = X.mean(axis=0)
Xc = X - mean
S = np.cov(X.T, ddof=1)
lam, vec = np.linalg.eigh(S)
order = np.argsort(lam)[::-1]
lam, vec = lam[order], vec[:, order]
if vec[0, 0] < 0:
    vec[:, 0] *= -1
if vec[1, 1] < 0:
    vec[:, 1] *= -1
pc1, pc2 = vec[:, 0], vec[:, 1]
Z = Xc @ vec
X_hat = Z[:, :1] @ vec[:, :1].T + mean


def base_axes(ax, title):
    ax.set_aspect("equal")
    ax.grid(alpha=0.22)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_xlabel("x = hours studied")
    ax.set_ylabel("y = exam mark / 10")
    ax.set_title(title, fontsize=11.5)


# ---- 1 | the idea
fig, ax = plt.subplots(figsize=(6.6, 5.6))
base_axes(ax, "PCA picks the direction with the most spread (the longest shadow)")
ax.scatter(X[:, 0], X[:, 1], s=150, color=NAVY, edgecolor="black", zorder=4)
for (a, b), nm in zip(X, names):
    ax.annotate(nm, (a, b), textcoords="offset points", xytext=(8, 8), fontsize=11)
ax.scatter(*mean, marker="X", s=220, color=TEAL, edgecolor="black", zorder=5,
           label=f"mean = ({mean[0]:.0f}, {mean[1]:.0f})")
ax.annotate("", xy=mean + 2.4 * pc1, xytext=mean,
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=3))
ax.annotate("", xy=mean + 1.6 * pc2, xytext=mean,
            arrowprops=dict(arrowstyle="-|>", color=GREY, lw=2))
ax.text(*(mean + 1.5 * pc1 - 0.55 * pc2), "PC1 keeps 95%", color=ORANGE, fontsize=10)
ax.text(*(mean + 1.62 * pc2 + 0.1 * pc1), "PC2 keeps 5%", color=GREY, fontsize=9)
ax.set_xlim(0.5, 7.2)
ax.set_ylim(0, 7.6)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "01_idea.png"), dpi=160)
plt.close(fig)

# ---- 2 | projection
fig, ax = plt.subplots(figsize=(6.8, 5.8))
base_axes(ax, "Project on PC1: two numbers become one score")
tt = np.linspace(-4.5, 4.5, 10)
ax.plot(mean[0] + tt * pc1[0], mean[1] + tt * pc1[1], color=ORANGE, lw=2.2, label="PC1")
for (a, b), (p, q), nm in zip(X, X_hat, names):
    ax.plot([a, p], [b, q], color=GREY, ls="--", lw=1.1)
    ax.scatter(p, q, s=90, color=ORANGE, marker="D", zorder=4)
    ax.annotate(nm, (a, b), textcoords="offset points", xytext=(9, 8), fontsize=10)
ax.scatter(X[:, 0], X[:, 1], s=140, color=NAVY, edgecolor="black", zorder=5, label="real point")
ax.scatter(*mean, marker="X", s=200, color=TEAL, edgecolor="black", zorder=6, label="mean (4, 4)")
ax.text(0.98, 0.03, "score z = 0.585(x-4) + 0.811(y-4)\n" +
        "\n".join(f"{nm}: {z:+.2f}" for nm, z in zip(names, Z[:, 0])),
        transform=ax.transAxes, ha="right", va="bottom", fontsize=9, color=ORANGE,
        bbox=dict(facecolor="white", edgecolor=GREY, alpha=0.9))
ax.set_xlim(0.2, 8.2)
ax.set_ylim(-1.6, 7.4)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "02_project.png"), dpi=160)
plt.close(fig)

# ---- 3 | rebuild
fig, ax = plt.subplots(figsize=(6.6, 5.6))
base_axes(ax, "Rebuild from one score: the gap is the 5% we dropped")
for (a, b), (p, q) in zip(X, X_hat):
    ax.annotate("", xy=(p, q), xytext=(a, b),
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1.1, ls="--"))
ax.scatter(X[:, 0], X[:, 1], s=150, color=NAVY, edgecolor="black", zorder=4, label="real")
ax.scatter(X_hat[:, 0], X_hat[:, 1], s=110, color=ORANGE, marker="s",
           edgecolor="black", zorder=4, label="rebuilt from 1 number")
for (a, b), nm in zip(X, names):
    ax.annotate(nm, (a, b), textcoords="offset points", xytext=(8, 8), fontsize=10)
ax.set_xlim(0.5, 7.2)
ax.set_ylim(0, 7.4)
ax.legend(loc="upper left", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "03_rebuild.png"), dpi=160)
plt.close(fig)


# =====================================================================
# Iris
# =====================================================================
iris = load_iris()
X_iris, y_iris = iris.data, iris.target
X_scaled = StandardScaler().fit_transform(X_iris)

pca_full = PCA().fit(X_scaled)
evr = pca_full.explained_variance_ratio_
print("Iris, standardized, explained variance per component:")
for i, v in enumerate(evr, 1):
    print(f"  PC{i}: {v:.2%}   (cumulative {evr[:i].sum():.2%})")

fig, ax = plt.subplots(figsize=(7.4, 4.2))
bars = ax.bar([f"PC{i}" for i in range(1, 5)], evr * 100, color=TEAL)
bars[0].set_color(ORANGE)
bars[1].set_color("#f0a06a")
for b, v in zip(bars, evr):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{v:.1%}", ha="center", fontsize=9)
ax.set_ylabel("information kept (%)")
ax.set_ylim(0, 105)
ax2 = ax.twinx()
ax2.plot(range(4), np.cumsum(evr) * 100, color=NAVY, marker="o", lw=2)
ax2.axhline(95, color=GREY, ls="--", lw=1.2)
ax2.text(2.6, 96, "95%", color=GREY, fontsize=9)
ax2.set_ylabel("cumulative (%)")
ax2.set_ylim(0, 105)
ax.set_title("Scree plot (Iris): PC1 73%, PC2 23% -> two components keep 95.8%", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "04_scree_iris.png"), dpi=160)
plt.close(fig)

pca2 = PCA(n_components=2).fit(X_scaled)
Z2 = pca2.transform(X_scaled)
fig, ax = plt.subplots(figsize=(7.4, 5.4))
for k, (colour, nm) in enumerate(zip([NAVY, ORANGE, TEAL], iris.target_names)):
    m = y_iris == k
    ax.scatter(Z2[m, 0], Z2[m, 1], s=42, color=colour, edgecolor="black",
               linewidth=0.4, label=str(nm))
ax.set_xlabel(f"PC1  ({evr[0]:.1%} of the information)")
ax.set_ylabel(f"PC2  ({evr[1]:.1%})")
ax.set_title("Iris in 2 columns instead of 4: the species group themselves", fontsize=11)
ax.legend(title="species", fontsize=9)
ax.grid(alpha=0.22)
load = pca2.components_[0]
ax.text(0.02, 0.02,
        "PC1 weights: " + ", ".join(f"{n} {w:+.2f}" for n, w in zip(iris.feature_names, load)),
        transform=ax.transAxes, fontsize=8, color="#333",
        bbox=dict(facecolor="white", edgecolor=GREY, alpha=0.85))
fig.tight_layout()
fig.savefig(os.path.join(FIG, "05_iris_pca.png"), dpi=160)
plt.close(fig)

raw2 = PCA(n_components=2).fit_transform(X_iris)
fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
for ax, data, title in zip(axes, [raw2, Z2],
                           ["no scaling: petal length (cm) dominates",
                            "with StandardScaler: every column gets a fair vote"]):
    for k, (colour, nm) in enumerate(zip([NAVY, ORANGE, TEAL], iris.target_names)):
        m = y_iris == k
        ax.scatter(data[m, 0], data[m, 1], s=34, color=colour, edgecolor="black",
                   linewidth=0.3, label=str(nm))
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.22)
axes[0].legend(fontsize=8)
fig.suptitle("Why we standardize before PCA", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "06_scaling.png"), dpi=160)
plt.close(fig)

print("\nsaved:")
for f in sorted(os.listdir(FIG)):
    print("  figures/" + f)
