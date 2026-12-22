"""
PCA - تعليم الآلة 2026 (Lecture 3)  |  Practical code, part 1: the lecture example, from scratch.

كل رقم في الملف ده هو نفس رقم المحاضرة (الـ 5 طلبة)، والكود بيتأكد منه بـ assert.

Run:
    python3 pca_from_scratch.py
"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def table(title, header, rows):
    print("\n" + title)
    w = [max(len(str(header[i])), *(len(str(r[i])) for r in rows)) for i in range(len(header))]
    line = "  ".join(str(header[i]).ljust(w[i]) for i in range(len(header)))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r[i]).ljust(w[i]) for i in range(len(header))))


# =====================================================================
# THE EXAMPLE: 5 students, x = hours studied, y = exam mark / 10
# =====================================================================
names = ["A", "B", "C", "D", "E"]
x = np.array([2, 3, 4, 5, 6], float)
y = np.array([1, 4, 3, 6, 6], float)
X = np.column_stack([x, y])
n = len(x)

print("=" * 72)
print("THE EXAMPLE   5 students:  x = hours studied,  y = exam mark / 10")
print("=" * 72)
table("The data", ["student", "x (hours)", "y (mark)"],
      [[nm, int(a), int(b)] for nm, a, b in zip(names, x, y)])

# ---------------------------------------------------------------- 1) center
xbar, ybar = x.mean(), y.mean()
Xc = X - [xbar, ybar]
print(f"\nStep 1 - mean:  xbar = {xbar:.0f},  ybar = {ybar:.0f}")
table("Step 1 - center:  subtract the mean from every number",
      ["student", "x - 4", "y - 4"],
      [[nm, f"{a:+.0f}", f"{b:+.0f}"] for nm, a, b in zip(names, Xc[:, 0], Xc[:, 1])])
print(f"check: the centered columns add up to {Xc.sum(axis=0)}  (zero, as it must)")
assert xbar == 4 and ybar == 4
assert np.allclose(Xc.sum(axis=0), 0)

# ---------------------------------------------------------------- 2) covariance
var_x = np.sum(Xc[:, 0] ** 2) / (n - 1)
var_y = np.sum(Xc[:, 1] ** 2) / (n - 1)
cov_xy = np.sum(Xc[:, 0] * Xc[:, 1]) / (n - 1)
table("Step 2 - variance and covariance (each point adds to the total)",
      ["student", "(x-4)", "(y-4)", "(x-4)^2", "(y-4)^2", "(x-4)(y-4)"],
      [[nm, f"{a:+.0f}", f"{b:+.0f}", f"{a*a:.0f}", f"{b*b:.0f}", f"{a*b:+.0f}"]
       for nm, a, b in zip(names, Xc[:, 0], Xc[:, 1])])
print(f"         sums          0      0      {np.sum(Xc[:,0]**2):.0f}      "
      f"{np.sum(Xc[:,1]**2):.0f}      {np.sum(Xc[:,0]*Xc[:,1]):.0f}")
print(f"         / (n-1)=4                        {var_x:.1f}       {var_y:.1f}       {cov_xy:.1f}")

S = np.cov(X.T, ddof=1)
print(f"\nThe covariance matrix S:\n{S}")
assert np.allclose(S, [[2.5, 3.0], [3.0, 4.5]])

# ---------------------------------------------------------------- 3) eigenvalues
a_q, b_q, c_q = 1.0, -(var_x + var_y), (var_x * var_y - cov_xy ** 2)
disc = np.sqrt(b_q ** 2 - 4 * a_q * c_q)
lam_hand = sorted([(-b_q + disc) / 2, (-b_q - disc) / 2], reverse=True)
print(f"\nStep 3 - eigenvalues from  det(S - lambda*I) = 0")
print(f"  (2.5 - L)(4.5 - L) - 3*3 = 0  ->  L^2 - 7L + 2.25 = 0")
print(f"  L = (7 +- sqrt(49 - 9)) / 2 = (7 +- {disc:.2f}) / 2")
print(f"  lambda1 = {lam_hand[0]:.2f}   lambda2 = {lam_hand[1]:.2f}")

lam, vec = np.linalg.eigh(S)
order = np.argsort(lam)[::-1]
lam, vec = lam[order], vec[:, order]
assert np.allclose(sorted(lam_hand, reverse=True), lam, atol=0.01)

if vec[0, 0] < 0:
    vec[:, 0] *= -1
if vec[1, 1] < 0:
    vec[:, 1] *= -1
pc1, pc2 = vec[:, 0], vec[:, 1]
print(f"\n  PC1 = ({pc1[0]:.3f}, {pc1[1]:.3f})      PC2 = ({pc2[0]:.3f}, {pc2[1]:.3f})")
print(f"  length of PC1 = {np.linalg.norm(pc1):.3f}  (must be 1)")
print(f"  dot(PC1, PC2) = {pc1 @ pc2:+.4f}  ->  the two components are perpendicular")
assert np.allclose([pc1[0], pc1[1]], [0.585, 0.811], atol=0.002)

# ---------------------------------------------------------------- 4) scores
Z = Xc @ vec
table("Step 4 - project every point on PC1:  z = 0.585*(x-4) + 0.811*(y-4)",
      ["student", "(x-4, y-4)", "score z"],
      [[nm, f"({a:+.0f}, {b:+.0f})", f"{z:+.2f}"]
       for nm, a, b, z in zip(names, Xc[:, 0], Xc[:, 1], Z[:, 0])])
print(f"check: the scores add up to {Z[:,0].sum():+.2f}  (about zero)")
assert np.allclose([-3.60, -0.58, -0.81, 2.21, 2.79], Z[:, 0], atol=0.02)

# ---------------------------------------------------------------- 5) how much kept
evr = lam / lam.sum()
print(f"\nStep 5 - explained variance:  PC1 keeps {evr[0]:.2%},  PC2 keeps {evr[1]:.2%}")
print(f"  (lambda1 / (lambda1 + lambda2) = {lam[0]:.2f} / {lam.sum():.2f})")
assert abs(evr[0] - 0.95) < 0.01

# ---------------------------------------------------------------- 6) rebuild
X_hat = Z[:, :1] @ vec[:, :1].T + [xbar, ybar]
table("Step 6 - rebuild every student from his one score:  x_hat = z * PC1 + mean",
      ["student", "real", "rebuilt", "error"],
      [[nm, f"({a:.0f}, {b:.0f})", f"({p:.2f}, {q:.2f})",
        f"{np.hypot(a - p, b - q):.2f}"]
       for nm, a, b, p, q in zip(names, X[:, 0], X[:, 1], X_hat[:, 0], X_hat[:, 1])])
print(f"\nmean reconstruction error = {np.mean(np.linalg.norm(X - X_hat, axis=1)):.3f}"
      f"  (that gap is the {1 - evr[0]:.0%} we threw away)")
assert np.allclose(X_hat[1], [3.66, 3.53], atol=0.02)


# =====================================================================
# WHY SCALING MATTERS
# =====================================================================
print("\n" + "=" * 72)
print("WHY WE SCALE FIRST   A = (age 25, salary 50,000),  B = (age 60, salary 50,500)")
print("=" * 72)
A, B = np.array([25, 50000]), np.array([60, 50500])
d = np.linalg.norm(A - B)
print(f"raw distance      = sqrt(35^2 + 500^2) = {d:.1f}   -> salary decides everything")
Az = (A - [42.5, 50250]) / [17.5, 250]
Bz = (B - [42.5, 50250]) / [17.5, 250]
dz = np.linalg.norm(Az - Bz)
print(f"after z-score      = {dz:.2f}   -> age and salary now get a fair vote")
assert abs(d - 501.2) < 0.1


# =====================================================================
# THE LECTURE'S 8 MCQs
# =====================================================================
print("\n" + "=" * 72)
print("KNOWLEDGE CHECK   the 8 answers, recomputed where there is a number")
print("=" * 72)
checks = [
    ("Q1", "what does PCA reduce?", "the number of columns (features)", "B"),
    ("Q2", "why center the data?", "so spread is measured around the middle", "B"),
    ("Q3", "large covariance means", f"{cov_xy:.0f} > 0: the two columns move together", "B"),
    ("Q4", "the eigenvalue tells us", f"variance in that direction ({lam[0]:.2f} vs {lam[1]:.2f})", "B"),
    ("Q5", "share kept by PC1", f"{lam[0]:.2f} / {lam.sum():.2f} = {evr[0]:.0%}", "C"),
    ("Q6", "why standardize?", "large-unit columns would dominate the variance", "B"),
    ("Q7", "principal components are", f"perpendicular: dot = {pc1 @ pc2:+.0f}", "A"),
    ("Q8", "NOT a benefit of PCA", "it does not guarantee 100% accuracy", "D"),
]
table("Answer key (same letters as the lecture)", ["#", "question", "our answer", "key"], checks)
print("\nAll checks passed. Every number above matches the lecture.")
