"""
PCA - تعليم الآلة 2026 (Lecture 3)  |  Practical code, part 3: the same work with scikit-learn.

Run:
    python3 pca_sklearn.py
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

np.set_printoptions(precision=4, suppress=True)
HAND = {"A": "-3.60", "B": "-0.58", "C": "-0.81", "D": "+2.21", "E": "+2.79"}

# =====================================================================
# 1 | the 5 students, the same numbers as the lecture
# =====================================================================
print("=" * 70)
print("1 | The 5 students: sklearn vs our hand calculation")
print("=" * 70)
names = ["A", "B", "C", "D", "E"]
X = np.array([[2, 1], [3, 4], [4, 3], [5, 6], [6, 6]], float)
mean = X.mean(axis=0)

pca = PCA(n_components=2).fit(X - mean)        # centered first, like the lecture
print(f"eigenvalues (variance of each PC): {pca.explained_variance_}")
print("hand: 6.66 and 0.34")
print(f"PC1 = {pca.components_[0]}   (hand: 0.585, 0.811)")
print(f"PC2 = {pca.components_[1]}   (hand: -0.811, 0.585: the same direction, flipped)")
print("(a component and its negative are the same line, so the sign can come out either way)")
print(f"share kept by PC1 = {pca.explained_variance_ratio_[0]:.2%}   (hand: 95%)")

scores = pca.transform(X - mean)
print("\nscore of every student on PC1:")
for nm, z in zip(names, scores[:, 0]):
    print(f"  {nm}: {z:+.2f}    (hand: {HAND[nm]})")

one = PCA(n_components=1).fit(X - mean)          # keep PC1 only, like the lecture
rebuilt = one.inverse_transform(one.transform(X - mean)) + mean
print("\nrebuild every student from ONE number (PC1 only):")
for nm, real, rec in zip(names, X, rebuilt):
    print(f"  {nm}: real {tuple(int(v) for v in real)}  ->  rebuilt {tuple(round(float(v), 2) for v in rec)}")
print("  (the lecture's B: real (3, 4) -> rebuilt (3.66, 3.53))")

# =====================================================================
# 2 | Iris: how many components do we need?
# =====================================================================
print("\n" + "=" * 70)
print("2 | Iris: 4 columns -> how many do we actually need?")
print("=" * 70)
iris = load_iris()
X_iris, y_iris = iris.data, iris.target
Xs = StandardScaler().fit_transform(X_iris)

full = PCA().fit(Xs)
cum = np.cumsum(full.explained_variance_ratio_)
print(f"{'component':>10} {'keeps':>8} {'cumulative':>12}")
for i, (v, c) in enumerate(zip(full.explained_variance_ratio_, cum), 1):
    print(f"{'PC' + str(i):>10} {v:>7.2%} {c:>11.2%}")

auto = PCA(n_components=0.95).fit(Xs)
print(f"\nPCA(n_components=0.95) kept {auto.n_components_} components "
      f"({cum[auto.n_components_ - 1]:.1%} of the information)")
print("That is the rule from the lecture: keep enough for 90-95%, then stop.")

# =====================================================================
# 3 | what do we lose when we keep too few?
# =====================================================================
print("\n" + "=" * 70)
print("3 | Reconstruction error: what does each k cost us?")
print("=" * 70)
for k in (1, 2, 3):
    p = PCA(n_components=k).fit(Xs)
    Xr = p.inverse_transform(p.transform(Xs))
    err = np.mean(np.linalg.norm(Xs - Xr, axis=1))
    print(f"  k = {k}: keeps {p.explained_variance_ratio_.sum():.1%}, "
          f"mean reconstruction error = {err:.3f}")

# =====================================================================
# 4 | PCA before another model (the lecture: PCA comes before SVM)
# =====================================================================
print("\n" + "=" * 70)
print("4 | PCA before an SVM: fewer columns, still accurate")
print("=" * 70)
X_tr, X_te, y_tr, y_te = train_test_split(X_iris, y_iris, test_size=0.3,
                                          random_state=0, stratify=y_iris)
for k in (4, 2, 1):
    pipe = make_pipeline(StandardScaler(), PCA(n_components=k), SVC(kernel="rbf"))
    pipe.fit(X_tr, y_tr)                     # PCA is fitted on the training data only
    print(f"  {k} component(s): test accuracy {pipe.score(X_te, y_te):.3f}")

print("\nNote: PCA is fitted inside the pipeline, on the training part only.")
print("Fitting it on all the data first would leak information from the test set.")
