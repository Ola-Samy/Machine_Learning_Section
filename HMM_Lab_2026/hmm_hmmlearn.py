"""
HMM - تعليم الآلة 2026 (Lecture 4)  |  Practical code, part 3: the same model with hmmlearn.

ده نفس المثال اللي في المحاضرة (شريحة Python) بالظبط، بس بالـ hmmlearn.
لو المكتبة مش متسطبة:  pip install hmmlearn

Run:
    python3 hmm_hmmlearn.py
"""
import numpy as np

try:
    from hmmlearn import hmm
except ImportError:
    raise SystemExit("hmmlearn is not installed.  Run:  pip install hmmlearn")

np.set_printoptions(precision=6, suppress=True)

STATES = ["Rainy", "Sunny"]
OBS = ["T-shirt", "jacket", "umbrella"]

# ------------------------------------------------------------------ 1) decode
model = hmm.CategoricalHMM(n_components=2, init_params="")   # 0 = Rainy, 1 = Sunny
model.startprob_ = np.array([0.6, 0.4])
model.transmat_ = np.array([[0.7, 0.3],
                            [0.4, 0.6]])
model.emissionprob_ = np.array([[0.1, 0.4, 0.5],
                                [0.6, 0.3, 0.1]])

X = np.array([[0], [1], [2]])          # T-shirt, jacket, umbrella

logprob, states = model.decode(X, algorithm="viterbi")
print("Viterbi (decode):", [STATES[s] for s in states], " ->", " ".join(
    "R" if s == 0 else "S" for s in states))
print(f"chance of that best path = {np.exp(logprob):.6f}   (the lecture: 0.01344)")
print(f"score() gives log P(O) = {model.score(X):.6f}  ->  P(O) = {np.exp(model.score(X)):.6f}")
print("(the lecture's hand calculation: P = 0.033612, best story Sunny -> Rainy -> Rainy)\n")

# posterior of each state on each day (Forward-Backward)
post = model.predict_proba(X)
print("P(state | clues) for each day:")
for t, o in enumerate(OBS):
    print(f"  day {t+1} ({o:8s}):  Rainy {post[t,0]:.3f}   Sunny {post[t,1]:.3f}")

# ------------------------------------------------------------------ 2) learn
rng = np.random.default_rng(0)
true_pi, true_A, true_B = model.startprob_, model.transmat_, model.emissionprob_
seqs, lengths = [], []
for _ in range(300):
    s = rng.choice(2, p=true_pi)
    seq = []
    for _ in range(20):
        seq.append(int(rng.choice(3, p=true_B[s])))
        s = int(rng.choice(2, p=true_A[s]))
    seqs.append(seq)
    lengths.append(len(seq))
X_all = np.concatenate([np.array(s).reshape(-1, 1) for s in seqs])

best, best_ll = None, -np.inf
for seed in range(5):                      # EM can get stuck: try several starts
    m = hmm.CategoricalHMM(n_components=2, n_iter=200, random_state=seed)
    m.fit(X_all, lengths)                  # Baum-Welch (EM)
    ll = m.score(X_all, lengths)
    print(f"  start {seed}: log P(O) = {ll:.1f}")
    if ll > best_ll:
        best, best_ll = m, ll
learned = best

print("\nBaum-Welch on 300 unlabeled sequences of length 20 (best of 5 starts):")
print("learned A:\n", learned.transmat_)
print("true    A:\n", true_A)
print("learned B:\n", learned.emissionprob_)
print("true    B:\n", true_B)
print("\n(the learned states may be swapped: state 0 could be Sunny)")

# ------------------------------------------------------------------ 3) classify
print("\nClassification with one HMM per class (lecture slide: yes / no):")
yes = hmm.CategoricalHMM(n_components=2, init_params="")
yes.startprob_ = np.array([0.6, 0.4])
yes.transmat_ = np.array([[0.7, 0.3], [0.4, 0.6]])
yes.emissionprob_ = np.array([[0.1, 0.4, 0.5], [0.6, 0.3, 0.1]])

no = hmm.CategoricalHMM(n_components=2, init_params="")
no.startprob_ = np.array([0.5, 0.5])
no.transmat_ = np.array([[0.5, 0.5], [0.5, 0.5]])
no.emissionprob_ = np.array([[0.4, 0.4, 0.2], [0.2, 0.4, 0.4]])

new_seq = np.array([[0], [1], [2]])
p_yes, p_no = np.exp(yes.score(new_seq)), np.exp(no.score(new_seq))
print(f"  P(O | yes) = {p_yes:.6f}")
print(f"  P(O | no)  = {p_no:.6f}")
print(f"  -> the sequence is classified as {'yes' if p_yes > p_no else 'no'}")
