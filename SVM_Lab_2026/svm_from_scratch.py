"""
SVM - تعليم الآلة 2026  |  Practical code, part 1: the lecture numbers, from scratch.

كل رقم في الملف ده هو نفس رقم المحاضرة بالظبط، والكود بيتحقق منه (assert)
عشان لو حصل أي اختلاف يوقف ويقولك.

Run:
    python3 svm_from_scratch.py
"""
import numpy as np


# ---------------------------------------------------------------- helpers
def score(x, w, b):
    """f(x) = w.x + b  ->  the raw score of one point."""
    return float(np.dot(np.asarray(w, float), np.asarray(x, float)) + b)


def classify(x, w, b):
    """sign of f decides the class: +1 pass, -1 fail."""
    return 1 if score(x, w, b) >= 0 else -1


def norm_w(w):
    return float(np.linalg.norm(np.asarray(w, float)))


def street_width(w):
    """Width = 2 / ||w||  (the margin of the widest street)."""
    return 2.0 / norm_w(w)


def xi_of(yf):
    """Soft-margin slack: xi = max(0, 1 - y*f)."""
    return max(0.0, 1.0 - yf)


def table(title, header, rows):
    print("\n" + title)
    widths = [max(len(str(header[i])), *(len(str(r[i])) for r in rows)) for i in range(len(header))]
    line = "  ".join(str(header[i]).ljust(widths[i]) for i in range(len(header)))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r[i]).ljust(widths[i]) for i in range(len(header))))


# ================================================================ 1 | CORE IDEA
print("=" * 70)
print("1 | CORE IDEA  -  f(x) = w1*x1 + w2*x2 + b")
print("=" * 70)

w, b = (2, 1), -5
x = (3, 2)                      # 3 hours study, 2 hours practice
f = score(x, w, b)
print(f"w = {w}, b = {b}, student x = {x}")
print(f"f = 2*3 + 1*2 - 5 = {f:+.0f}  ->  {'pass (+1)' if f > 0 else 'fail (-1)'}")
assert f == 3 and classify(x, w, b) == 1

print(f"\n||w|| = {norm_w(w):.4f}   street width 2/||w|| = {street_width(w):.4f}")


# ================================================================ 2 | NUMERIC EXAMPLE
print("\n" + "=" * 70)
print("2 | NUMERIC EXAMPLE  -  four students, then five students")
print("=" * 70)

four = [("A", 1, 1, -1), ("B", 2, 2, -1), ("C", 4, 4, +1), ("D", 5, 3, +1)]

w_guess, b_guess = (1, 1), -6
rows = []
for name, x1, x2, y in four:
    f = score((x1, x2), w_guess, b_guess)
    rows.append([name, x1, x2, f"{f:+.0f}", classify((x1, x2), w_guess, b_guess), y,
                 "OK" if classify((x1, x2), w_guess, b_guess) == y else "WRONG"])
table("Step 1: guess  f = x1 + x2 - 6", ["student", "x1", "x2", "f", "class", "real y", "check"], rows)

w_res, b_res = (0.5, 0.5), -3.0
rows = []
for name, x1, x2, y in four:
    f = score((x1, x2), w_res, b_res)
    rows.append([name, x1, x2, f"{f:+.1f}", f"{y * f:+.1f}",
                 "support vector" if abs(y * f - 1) < 1e-9 else "far"])
table("Step 2: divide by 2  ->  f = 0.5*x1 + 0.5*x2 - 3   (y*f = +-1 on the street edge)",
      ["student", "x1", "x2", "f", "y*f", "role"], rows)
print(f"\nStep 3: ||w|| = {norm_w(w_res):.3f}   width = 2/||w|| = {street_width(w_res):.2f}")
assert abs(street_width(w_res) - 2.83) < 0.01

rows = []
for name, x1, x2 in [("P", 3, 2), ("Q", 4, 3), ("R", 6, 5)]:
    f = score((x1, x2), w_res, b_res)
    where = "inside the street (weak)" if abs(f) < 1 else "outside (confident)"
    rows.append([name, x1, x2, f"{f:+.1f}", classify((x1, x2), w_res, b_res), where])
table("Step 4: predict new students with f = 0.5*x1 + 0.5*x2 - 3",
      ["point", "x1", "x2", "f", "class", "position"], rows)

five = [("A", 1, 1, -1), ("B", 0, 1, -1), ("C", 3, 1, +1), ("D", 1, 3, +1), ("E", 4, 4, +1)]
sv = [("A", 1, 1, -1), ("C", 3, 1, +1), ("D", 1, 3, +1)]

A_eq = np.array([[x1, x2, 1.0] for _, x1, x2, _ in sv])
y_eq = np.array([y for _, _, _, y in sv], float)
w1, w2, b5 = np.linalg.solve(A_eq, y_eq)
print("\nOur 3 equations:")
for (name, x1, x2, y), rhs in zip(sv, y_eq):
    print(f"  ({name})  {x1}*w1 + {x2}*w2 + b = {rhs:+.0f}")
print(f"Solution:  w1 = {w1:.0f},  w2 = {w2:.0f},  b = {b5:.0f}")
assert (round(w1), round(w2), round(b5)) == (1, 1, -3)

rows = []
for name, x1, x2, y in five:
    f = score((x1, x2), (w1, w2), b5)
    rows.append([name, x1, x2, f"{f:+.0f}", classify((x1, x2), (w1, w2), b5), y,
                 "OK" if classify((x1, x2), (w1, w2), b5) == y else "WRONG",
                 "support vector" if (name, x1, x2, y) in sv else ""])
table("Step 11: check every student with  f = x1 + x2 - 3",
      ["student", "x1", "x2", "f", "class", "real y", "check", ""], rows)

print(f"\nStep 12: ||w|| = sqrt(1^2+1^2) = {norm_w((w1, w2)):.3f}   width = {street_width((w1, w2)):.3f}")
print(f"Step 13: new student (2, 3) -> f = {score((2, 3), (w1, w2), b5):+.0f}  -> class "
      f"{classify((2, 3), (w1, w2), b5):+d} (confident, |f| > 1)")
assert abs(score((2, 3), (w1, w2), b5) - 2) < 1e-9


# ================================================================ 3 | KERNELS
print("\n" + "=" * 70)
print("3 | KERNELS")
print("=" * 70)

lift = [("P1", 0.5, 0.5, "red"), ("P2", -1, 0, "red"), ("P3", 2, 1, "blue"), ("P4", -2, -2, "blue")]
rows = [[n, x1, x2, c, x1 * x1 + x2 * x2] for n, x1, x2, c in lift]
table("Lifting: z = x1^2 + x2^2  (a straight line at z = 3 separates the two groups)",
      ["point", "x1", "x2", "class", "z"], rows)


def kernel_linear(a, b_):
    return float(np.dot(a, b_))


def kernel_poly(a, b_, d=2, c=1.0):
    return float((np.dot(a, b_) + c) ** d)


def kernel_rbf(a, b_, gamma=0.5):
    d2 = float(np.sum((np.asarray(a, float) - np.asarray(b_, float)) ** 2))
    return float(np.exp(-gamma * d2))


print("\nPolynomial kernel  K = (x.z + 1)^d ,  x=(1,2), z=(2,1), d=2")
dot = kernel_linear((1, 2), (2, 1))
print(f"  x.z = {dot:.0f}  ->  ({dot:.0f} + 1)^2 = {kernel_poly((1, 2), (2, 1)):.0f}")
assert kernel_poly((1, 2), (2, 1)) == 25

print("\nRBF kernel  K = exp(-gamma*||x-z||^2) ,  x=(1,2), z=(2,2)")
d2 = float(np.sum((np.array([1, 2]) - np.array([2, 2])) ** 2))
print(f"  ||x-z||^2 = {d2:.0f}  ->  exp(-0.5*{d2:.0f}) = {kernel_rbf((1, 2), (2, 2), 0.5):.3f}")
assert abs(kernel_rbf((1, 2), (2, 2), 0.5) - 0.607) < 0.001

rows = [[g, f"{np.exp(-g * 1):.3f}"] for g in (0.1, 0.5, 1, 2, 10)]
table("Gamma: same squared distance d^2 = 1, bigger gamma -> similarity drops faster",
      ["gamma", "K = exp(-gamma*d^2)"], rows)


# ================================================================ 4 | OPTIMIZATION
print("\n" + "=" * 70)
print("4 | OPTIMIZATION  -  1/2||w||^2 ,  soft margin,  C and gamma")
print("=" * 70)

rows = []
for w_ in [(1, 1), (0.5, 0.5), (0.25, 0.25)]:
    obj = 0.5 * norm_w(w_) ** 2
    wd = street_width(w_)
    tight = min(y * score((x1, x2), w_, b5) for _, x1, x2, y in five)
    rows.append([str(w_), f"{obj:.2f}", f"{wd:.2f}", f"{tight:.2f}",
                 "yes" if tight >= 1 - 1e-9 else "NO"])
table("Why minimize 1/2||w||^2 ?  (b = -3 fixed, tightest y*f over the 5 students)",
      ["w", "1/2||w||^2", "margin", "tightest y*f", "y*f >= 1 ?"], rows)

rows = [[yf, f"{1 - yf:+.1f}", f"{xi_of(yf):.1f}"] for yf in (1.4, 0.7, 0.0, -0.2)]
table("Soft margin:  xi = max(0, 1 - y*f)", ["y*f", "1 - y*f", "xi"], rows)

print("\nCost of the line, C = 10, w = (0.5, 0.5), xi = (0.3, 0, 0)")
cost = 0.5 * norm_w((0.5, 0.5)) ** 2 + 10 * 0.3
print(f"  1/2||w||^2 + C*sum(xi) = {0.5 * norm_w((0.5, 0.5)) ** 2:.2f} + 10*0.3 = {cost:.2f}")
assert abs(cost - 3.25) < 1e-9

rows = [[c, f"{c * 0.3:.2f}", "cheap mistake -> wide, smooth margin" if c < 1 else
         ("expensive mistake -> tight fit, may overfit" if c > 10 else "balanced")]
        for c in (0.1, 1, 10, 100)]
table("The effect of C on the same mistakes (sum xi = 0.3)", ["C", "C*sum(xi)", "meaning"], rows)


# ================================================================ 5 | PRACTICE KEY
print("\n" + "=" * 70)
print("5 | PRACTICE QUESTIONS  -  the answer key, recomputed in code")
print("=" * 70)

answers = []
answers.append(("Q1", "f, class for w=(3,2), b=-8, x=(3,1)",
                f"f = {score((3, 1), (3, 2), -8):+.0f} -> "
                f"{'pass' if score((3, 1), (3, 2), -8) > 0 else 'fail'}", "C"))
answers.append(("Q2", "street width for w=(3,4)", f"{street_width((3, 4)):.1f}", "D"))
answers.append(("Q3", "f of a support vector with y=-1", "f = -1 (it sits on the edge)", "D"))
answers.append(("Q4", "b for x=(2,3), y=+1, w=(1,1)", f"b = 1 - (2+3) = {1 - (2 + 3):+.0f}", "B"))
answers.append(("Q5", "b from A(0,0) with y=-1", f"b = -1 - (0+0) = {-1 - 0:+.0f}", "B"))
answers.append(("Q6", "class of x=(0.2,0.3) with f = x1+x2-1", f"f = {0.2 + 0.3 - 1:+.1f} -> fail", "C"))
answers.append(("Q7", "smallest xi for y*f = 0.4", f"xi = max(0, 1-0.4) = {xi_of(0.4):.1f}", "C"))
answers.append(("Q8", "poly kernel (x.z+1)^2, x=(2,1), z=(1,3)",
                f"K = ({kernel_linear((2, 1), (1, 3)):.0f}+1)^2 = {kernel_poly((2, 1), (1, 3)):.0f}", "D"))
answers.append(("Q9", "RBF, gamma=0.25, x=(1,1), z=(3,1)",
                f"K = {kernel_rbf((1, 1), (3, 1), 0.25):.3f}", "C"))
answers.append(("Q10", "RBF, gamma=2, d^2=2", f"K = exp(-4) = {np.exp(-4):.3f}", "A"))
table("Answer key (same as the lecture slide)", ["#", "question", "working", "answer"], answers)
print("\nAll checks passed. Every number above matches the lecture.")
