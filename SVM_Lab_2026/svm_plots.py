"""
SVM - تعليم الآلة 2026  |  Practical code, part 2: the pictures.

Saves five figures into ./figures :
    01_street.png        the 5 students, the boundary, the margins, the support vectors
    02_kernel_lift.png   the circle-in-a-circle problem, solved by lifting z = x1^2 + x2^2
    03_effect_of_C.png   small C = wide and smooth, large C = tight and jumpy
    04_effect_of_gamma.png   small gamma = smooth, large gamma = local and jumpy
    05_kernels.png       linear vs polynomial vs RBF on data no line can separate

Run:
    python3 svm_plots.py
"""
import os
import sys

import numpy as np
import matplotlib

if not os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs, make_circles
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

BLUE, RED, DARK, ORANGE = "#2f6fb3", "#d64545", "#1f2a36", "#e2601a"


# =====================================================================
# 1 | the street of the 5 students  (f = x1 + x2 - 3)
# =====================================================================
X = np.array([[1, 1], [0, 1], [3, 1], [1, 3], [4, 4]], float)
y = np.array([-1, -1, 1, 1, 1])
names = ["A", "B", "C", "D", "E"]
w, b = np.array([1.0, 1.0]), -3.0

fig, ax = plt.subplots(figsize=(6.4, 5.6))
xs = np.linspace(-0.6, 5.4, 100)
ax.plot(xs, (-b - w[0] * xs) / w[1], color=DARK, lw=2, label="f = 0  (the boundary)")
ax.plot(xs, (1 - b - w[0] * xs) / w[1], color=ORANGE, lw=1.4, ls="--", label="margin  f = +1")
ax.plot(xs, (-1 - b - w[0] * xs) / w[1], color=ORANGE, lw=1.4, ls="--", label="margin  f = -1")
ax.fill_between(xs, (-1 - b - w[0] * xs) / w[1], (1 - b - w[0] * xs) / w[1],
                color=ORANGE, alpha=0.12)
for (x1, x2), yy, nm in zip(X, y, names):
    sup = abs(yy * (w @ [x1, x2] + b) - 1) < 1e-9
    ax.scatter(x1, x2, s=150, color=BLUE if yy > 0 else RED, edgecolor="black",
               zorder=4, linewidth=1.2)
    ax.annotate(f"{nm}  ({yy:+d})", (x1, x2), textcoords="offset points", xytext=(9, 8), fontsize=10)
    if sup:
        ax.scatter(x1, x2, s=430, facecolor="none", edgecolor=ORANGE, lw=2.2, zorder=3)
ax.annotate("support vectors (circled)", xy=(2.9, 0.9), xytext=(3.15, -0.5), fontsize=9,
            color=ORANGE, arrowprops=dict(arrowstyle="->", color=ORANGE))
ax.annotate("", xy=(1.7, 2.3), xytext=(1.7, 0.3),
            arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.5))
ax.text(1.78, 0.35, "width = 2/||w|| = 1.414", fontsize=9, color=DARK,
        rotation=90, ha="left", va="bottom")
ax.set_xlabel("x1  (hours studied)")
ax.set_ylabel("x2  (hours practiced)")
ax.set_title("The widest street:  w = (1, 1),  b = -3", fontsize=12)
ax.set_xlim(-0.6, 5.4)
ax.set_ylim(-0.8, 5.4)
ax.legend(loc="upper left", fontsize=8)
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "01_street.png"), dpi=160)
plt.close(fig)


# =====================================================================
# 2 | the kernel trick: lift the data
# =====================================================================
pts = np.array([[0.5, 0.5], [-1, 0], [2, 1], [-2, -2]])
cls = np.array([0, 0, 1, 1])          # 0 = red (inner), 1 = blue (outer)
colours = [RED if c == 0 else BLUE for c in cls]
z = (pts ** 2).sum(axis=1)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.6))

th = np.linspace(0, 2 * np.pi, 200)
a1.plot(np.sqrt(3) * np.cos(th), np.sqrt(3) * np.sin(th), color=ORANGE, lw=2,
        label="x1^2 + x2^2 = 3")
a1.scatter(pts[:, 0], pts[:, 1], s=170, c=colours, edgecolor="black", zorder=3)
for p, name in zip(pts, ["P1", "P2", "P3", "P4"]):
    a1.annotate(name, p, textcoords="offset points", xytext=(8, 8), fontsize=9)
a1.axhline(0, color="grey", lw=0.8)
a1.axvline(0, color="grey", lw=0.8)
a1.set_title("in (x1, x2) no straight line separates red from blue", fontsize=11)
a1.set_xlabel("x1")
a1.set_ylabel("x2")
a1.legend(fontsize=8)
a1.grid(alpha=0.2)

a2.scatter(np.zeros(4), z, s=170, c=colours, edgecolor="black", zorder=3)
for zz, name in zip(z, ["P1", "P2", "P3", "P4"]):
    a2.annotate(f"{name}  z={zz:.0f}", (0, zz), textcoords="offset points", xytext=(14, -4), fontsize=9)
a2.axhline(3, color=ORANGE, lw=2, ls="--", label="z = 3 separates them")
a2.set_xlim(-1, 1)
a2.set_ylim(-0.5, 9)
a2.set_xticks([])
a2.set_ylabel("z = x1^2 + x2^2")
a2.set_title("after lifting, a flat line at z = 3 is enough", fontsize=11)
a2.legend(fontsize=8, loc="center right")
a2.grid(alpha=0.2)

fig.suptitle("The kernel trick: a new feature turns a circle into a line", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "02_kernel_lift.png"), dpi=160)
plt.close(fig)


# =====================================================================
# helper: draw the decision boundary of any classifier
# =====================================================================
def draw_boundary(ax, clf, Xd, title, show_margin=False):
    x_min, x_max = Xd[:, 0].min() - 0.8, Xd[:, 0].max() + 0.8
    y_min, y_max = Xd[:, 1].min() - 0.8, Xd[:, 1].max() + 0.8
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400), np.linspace(y_min, y_max, 400))
    Z = clf.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z > 0, alpha=0.12, colors=[RED, BLUE])
    ax.contour(xx, yy, Z, levels=[0], colors=[DARK], linewidths=2)
    if show_margin:
        ax.contour(xx, yy, Z, levels=[-1, 1], colors=[ORANGE], linestyles="--", linewidths=1.2)
    ax.scatter(Xd[:, 0], Xd[:, 1], c=[BLUE if v > 0 else RED for v in clf.predict(Xd)],
               s=55, edgecolor="black", zorder=3, linewidth=0.7)
    if hasattr(clf, "support_vectors_"):
        ax.scatter(clf.support_vectors_[:, 0], clf.support_vectors_[:, 1], s=170,
                   facecolor="none", edgecolor=ORANGE, lw=1.6, zorder=4)
    ax.set_title(title, fontsize=10.5)
    ax.set_xticks([])
    ax.set_yticks([])


# =====================================================================
# 3 | the effect of C
# =====================================================================
Xb, yb = make_blobs(n_samples=120, centers=2, cluster_std=2.4, random_state=4)
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
for ax, C in zip(axes, [0.01, 1, 100]):
    clf = SVC(kernel="linear", C=C).fit(Xb, yb)
    draw_boundary(ax, clf, Xb, f"C = {C}   (support vectors: {len(clf.support_vectors_)})",
                  show_margin=True)
    if C == 0.01:
        ax.text(0.5, -0.09, "wide, smooth, tolerates mistakes", transform=ax.transAxes,
                ha="center", fontsize=9, color=ORANGE)
    if C == 100:
        ax.text(0.5, -0.09, "tight, tries to get every point right", transform=ax.transAxes,
                ha="center", fontsize=9, color=ORANGE)
fig.suptitle("The effect of C: cheap mistakes (small C) vs expensive mistakes (large C)",
             fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "03_effect_of_C.png"), dpi=160)
plt.close(fig)


# =====================================================================
# 4 | the effect of gamma (RBF)
# =====================================================================
Xc, yc = make_circles(n_samples=300, noise=0.09, factor=0.35, random_state=0)
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
for ax, g in zip(axes, [0.1, 1, 50]):
    clf = SVC(kernel="rbf", C=1, gamma=g).fit(Xc, yc)
    draw_boundary(ax, clf, Xc, f"gamma = {g}   accuracy {clf.score(Xc, yc):.2f}")
    if g == 0.1:
        ax.text(0.5, -0.09, "smooth, wide influence", transform=ax.transAxes,
                ha="center", fontsize=9, color=ORANGE)
    if g == 50:
        ax.text(0.5, -0.09, "very local, fits every dot (overfit)", transform=ax.transAxes,
                ha="center", fontsize=9, color=ORANGE)
fig.suptitle("The effect of gamma: K = exp(-gamma * ||x - z||^2)", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "04_effect_of_gamma.png"), dpi=160)
plt.close(fig)


# =====================================================================
# 5 | kernels side by side
# =====================================================================
fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
for ax, (kern, kw, name) in zip(axes, [("linear", {}, "linear  (x.z)"),
                                       ("poly", {"degree": 3, "gamma": 1, "coef0": 1}, "polynomial  (x.z + 1)^3"),
                                       ("rbf", {"gamma": 1}, "RBF  exp(-gamma*||x-z||^2)")]):
    clf = SVC(kernel=kern, C=1, **kw).fit(Xc, yc)
    draw_boundary(ax, clf, Xc, f"{name}\naccuracy {clf.score(Xc, yc):.2f}")
fig.suptitle("Same data, three kernels: only the curved ones can separate the circles", fontsize=12)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "05_kernels.png"), dpi=160)
plt.close(fig)

print("saved:")
for f in sorted(os.listdir(FIG)):
    print("  figures/" + f)
