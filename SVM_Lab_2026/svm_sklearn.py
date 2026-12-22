"""
SVM - تعليم الآلة 2026  |  Practical code, part 3: the same ideas with scikit-learn.

Run:
    python3 svm_sklearn.py
"""
import numpy as np
from sklearn.datasets import make_circles
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

np.set_printoptions(precision=4, suppress=True)

# =====================================================================
# 1 | the 5 students, the same data as the lecture
# =====================================================================
print("=" * 70)
print("1 | The 5 students: sklearn vs our hand solution")
print("=" * 70)

X = np.array([[1, 1], [0, 1], [3, 1], [1, 3], [4, 4]], float)
y = np.array([-1, -1, 1, 1, 1])
names = ["A", "B", "C", "D", "E"]

clf = SVC(kernel="linear", C=1e6).fit(X, y)     # a very large C ~ a hard margin
w = clf.coef_[0]
b = clf.intercept_[0]
print(f"sklearn  w = ({w[0]:.2f}, {w[1]:.2f})   b = {b:.2f}")
print(f"hand     w = (1.00, 1.00)   b = -3.00")
print(f"street width 2/||w|| = {2 / np.linalg.norm(w):.3f}   (hand: 1.414)")
print(f"support vectors: {[names[i] for i in clf.support_]}")
print("prediction for every student:", {n: int(v) for n, v in zip(names, clf.predict(X))})
print(f"accuracy on the training points: {clf.score(X, y):.2f}")
print("\nsklearn found exactly the line we solved by hand: w = (1, 1), b = -3.")
print("(In general w and b can be multiplied by any positive number without moving the line,")
print(" so a solver may return (0.5, 0.5, -1.5) for the same boundary.)\n")

# a new student: studied 2 hours, practiced 3 hours
new = np.array([[2, 3]])
print(f"new student (2, 3) -> class {clf.predict(new)[0]:+d}   "
      f"score f = {clf.decision_function(new)[0]:+.2f}   (hand: +2, pass)")

# =====================================================================
# 2 | data no straight line can separate
# =====================================================================
print("\n" + "=" * 70)
print("2 | The circles: which kernel can separate them?")
print("=" * 70)

Xc, yc = make_circles(n_samples=600, noise=0.12, factor=0.35, random_state=0)
X_tr, X_te, y_tr, y_te = train_test_split(Xc, yc, test_size=0.3, random_state=0, stratify=yc)

models = {
    "linear": SVC(kernel="linear", C=1),
    "polynomial d=3": SVC(kernel="poly", degree=3, coef0=1, C=1),
    "RBF gamma=1": SVC(kernel="rbf", gamma=1, C=1),
    "RBF gamma=50": SVC(kernel="rbf", gamma=50, C=1),
}
for name, m in models.items():
    pipe = make_pipeline(StandardScaler(), m).fit(X_tr, y_tr)
    print(f"  {name:16s} train {pipe.score(X_tr, y_tr):.3f}   test {pipe.score(X_te, y_te):.3f}")
print("  -> a linear SVM cannot do it; the curved kernels can;")
print("     gamma=50 fits the training data but does worse on new points (overfitting).")

# =====================================================================
# 3 | tuning C and gamma with GridSearchCV
# =====================================================================
print("\n" + "=" * 70)
print("3 | GridSearchCV over C and gamma (5-fold cross-validation)")
print("=" * 70)

grid = GridSearchCV(SVC(kernel="rbf"),
                    {"C": [0.1, 1, 10, 100], "gamma": [0.1, 1, 10, 100]},
                    cv=5, n_jobs=-1)
grid.fit(X_tr, y_tr)
print(f"best parameters: {grid.best_params_}")
print(f"best cross-validation accuracy: {grid.best_score_:.3f}")
print(f"test accuracy with the best model: {grid.score(X_te, y_te):.3f}")

best = grid.best_estimator_
print("\nconfusion matrix (rows = true, cols = predicted):")
print(confusion_matrix(y_te, best.predict(X_te)))
print("\nclassification report:")
print(classification_report(y_te, best.predict(X_te), digits=3))

# =====================================================================
# 4 | the 2-vs-2 comparison from the lecture (C cheap vs expensive)
# =====================================================================
print("=" * 70)
print("4 | How many points does each C let inside the street?")
print("=" * 70)
for C in (0.01, 1, 100, 1e6):
    m = LinearSVC(C=C, max_iter=50000).fit(X, y)
    inside = np.sum(np.abs(m.decision_function(X)) < 1)
    print(f"  C = {C:<8g} support-ish points inside the street: {inside}   "
          f"w = {m.coef_[0].round(2)}")
print("\nSmall C: more points are allowed inside the street (a wider, softer margin).")
print("Large C: the margin tightens until only the support vectors touch it.")
