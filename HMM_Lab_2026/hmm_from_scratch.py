"""
HMM - تعليم الآلة 2026 (Lecture 4)  |  Practical code, part 1: everything from scratch.

كل رقم في الملف ده هو نفس رقم المحاضرة، والكود بيتأكد منه بـ assert.

Run:
    python3 hmm_from_scratch.py
"""
import itertools
import numpy as np

np.set_printoptions(precision=6, suppress=True)


# =====================================================================
# A small HMM: three tables  lambda = (A, B, pi)
# =====================================================================
class HMM:
    def __init__(self, states, obs, pi, A, B, name="HMM"):
        self.states = list(states)
        self.obs = list(obs)
        self.pi = np.array(pi, float)          # how the story starts
        self.A = np.array(A, float)            # transitions
        self.B = np.array(B, float)            # emissions
        self.name = name
        self.N = len(self.states)
        self.M = len(self.obs)

    def oi(self, o):
        return self.obs.index(o)

    def path_prob(self, path, observations):
        """P(Q, O) = pi(q1)*b(q1,o1) * a(q1,q2)*b(q2,o2) * ..."""
        p = self.pi[path[0]] * self.B[path[0], self.oi(observations[0])]
        for t in range(1, len(path)):
            p *= self.A[path[t - 1], path[t]] * self.B[path[t], self.oi(observations[t])]
        return p

    # ---------------------------------------------------------------- Forward
    def forward(self, observations):
        """alpha_t(j) = chance of the clues so far AND being in state j today."""
        T = len(observations)
        alpha = np.zeros((T, self.N))
        alpha[0] = self.pi * self.B[:, self.oi(observations[0])]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * self.B[:, self.oi(observations[t])]
        return alpha, float(alpha[-1].sum())

    # ---------------------------------------------------------------- Viterbi
    def viterbi(self, observations):
        """delta = best path score, psi = where it came from."""
        T = len(observations)
        delta = np.zeros((T, self.N))
        psi = np.zeros((T, self.N), int)
        delta[0] = self.pi * self.B[:, self.oi(observations[0])]
        for t in range(1, T):
            for j in range(self.N):
                cand = delta[t - 1] * self.A[:, j]
                psi[t, j] = int(np.argmax(cand))
                delta[t, j] = cand[psi[t, j]] * self.B[j, self.oi(observations[t])]
        # trace back
        path = [int(np.argmax(delta[-1]))]
        for t in range(T - 1, 0, -1):
            path.append(int(psi[t, path[-1]]))
        path.reverse()
        return delta, psi, path, float(delta[-1].max())

    # ------------------------------------------------------- brute force (slow)
    def brute_force(self, observations):
        """Try every hidden path, score it, then add them up. Only for tiny T."""
        rows = []
        for path in itertools.product(range(self.N), repeat=len(observations)):
            rows.append((path, self.path_prob(path, observations)))
        return rows, sum(p for _, p in rows)


def table(title, header, rows):
    print("\n" + title)
    w = [max(len(str(header[i])), *(len(str(r[i])) for r in rows)) for i in range(len(header))]
    line = "  ".join(str(header[i]).ljust(w[i]) for i in range(len(header)))
    print(line)
    print("-" * len(line))
    for r in rows:
        print("  ".join(str(r[i]).ljust(w[i]) for i in range(len(header))))


# =====================================================================
# THE WEATHER HMM (the lecture's main example)
# =====================================================================
W = HMM(states=["Rainy", "Sunny"],
        obs=["T-shirt", "jacket", "umbrella"],
        pi=[0.6, 0.4],
        A=[[0.7, 0.3],
           [0.4, 0.6]],
        B=[[0.1, 0.4, 0.5],
           [0.6, 0.3, 0.1]],
        name="weather")

print("=" * 74)
print("THE WEATHER HMM   pi = (0.6, 0.4)")
print("A: R->R 0.7  R->S 0.3  |  S->R 0.4  S->S 0.6")
print("B: Rainy: T-shirt 0.1  jacket 0.4  umbrella 0.5  |  Sunny: 0.6 / 0.3 / 0.1")
print("=" * 74)
print("rows sum to 1 ->  A rows:", W.A.sum(axis=1), " B rows:", W.B.sum(axis=1))

obs3 = ["T-shirt", "jacket", "umbrella"]

# ---- 1) one path by hand: Sunny, Rainy, Rainy
p = 0.4 * 0.6 * (0.4 * 0.4) * (0.7 * 0.5)
print(f"\nOne story S,R,R with T-shirt, jacket, umbrella:")
print(f"  0.4*0.6 * 0.4*0.4 * 0.7*0.5 = {0.24:.2f} * {0.16:.2f} * {0.35:.2f} = {p:.5f}")
assert abs(p - 0.01344) < 1e-9

# ---- 2) brute force over all 8 stories
rows_all, total_bf = W.brute_force(obs3)
rows = []
for path, pr in rows_all:
    name = " ".join(W.states[i][0] for i in path)
    rows.append([name, f"{pr:.5f}"])
rows.append(["SUM (all 8)", f"{total_bf:.5f}"])
table("Brute force: all 8 weather stories for T-shirt, jacket, umbrella",
      ["hidden path", "probability"], rows)
best = max(rows_all, key=lambda r: r[1])
print(f"\nBest story: {' -> '.join(W.states[i] for i in best[0])}  = {best[1]:.5f}")
assert abs(total_bf - 0.033612) < 1e-9

# ---- 3) Forward
alpha, P = W.forward(obs3)
rows = []
for t, o in enumerate(obs3):
    rows.append([t + 1, o, f"{alpha[t, 0]:.6f}", f"{alpha[t, 1]:.6f}"])
table("Forward:  alpha_t(j) = [ sum_i alpha_(t-1)(i) * a_ij ] * b_j(o_t)",
      ["day", "clue", "alpha (Rainy)", "alpha (Sunny)"], rows)
print(f"\nP(O | lambda) = {alpha[-1, 0]:.6f} + {alpha[-1, 1]:.6f} = {P:.6f}")
print(f"Brute force gave {total_bf:.6f}  ->  the same number, with far less work.")
assert abs(P - total_bf) < 1e-9

# ---- 4) Viterbi
delta, psi, path, score = W.viterbi(obs3)
rows = []
for t, o in enumerate(obs3):
    came = "—" if t == 0 else f"{W.states[psi[t,0]][0]}, {W.states[psi[t,1]][0]}"
    rows.append([t + 1, o, f"{delta[t,0]:.6f}", f"{delta[t,1]:.6f}", came])
table("Viterbi:  delta_t(j) = [ max_i delta_(t-1)(i) * a_ij ] * b_j(o_t)",
      ["day", "clue", "delta (Rainy)", "delta (Sunny)", "came from (R, S)"], rows)
print(f"\nBest hidden path: {' -> '.join(W.states[i] for i in path)}   score = {score:.5f}")
print(f"That is {score / P:.0%} of P(O) = {P:.6f}")
assert [W.states[i] for i in path] == ["Sunny", "Rainy", "Rainy"]
assert abs(score - 0.01344) < 1e-9


# =====================================================================
# THE TINY 2-DAY EXAMPLE (2 states, 2 clues)
# =====================================================================
T2 = HMM(states=["Rainy", "Sunny"], obs=["T-shirt", "umbrella"],
         pi=[0.5, 0.5],
         A=[[0.6, 0.4],
            [0.2, 0.8]],
         B=[[0.2, 0.8],
            [0.9, 0.1]],
         name="tiny")

print("\n" + "=" * 74)
print("TINY EXAMPLE   2 days, clues: T-shirt, umbrella")
print("=" * 74)

obs2 = ["T-shirt", "umbrella"]
rows_all2, total2 = T2.brute_force(obs2)
rows = []
for pth, pr in rows_all2:
    name = " -> ".join(T2.states[i] for i in pth)
    rows.append([name, f"{pr:.3f}"])
rows.append(["ADD ALL FOUR", f"{total2:.3f}"])
table("Step 2: score all 4 stories and add them", ["story", "score"], rows)
assert abs(total2 - 0.160) < 1e-9

a2, P2 = T2.forward(obs2)
d2, ps2, path2, s2 = T2.viterbi(obs2)
print(f"\nForward : alpha day1 = ({a2[0,0]:.2f}, {a2[0,1]:.2f})   "
      f"day2 = ({a2[1,0]:.2f}, {a2[1,1]:.2f})   P(O) = {P2:.2f}")
print(f"Viterbi : delta day2 = ({d2[1,0]:.3f}, {d2[1,1]:.3f})   "
      f"best = {' -> '.join(T2.states[i] for i in path2)} ({s2:.3f})")
assert abs(P2 - 0.16) < 1e-9
assert [T2.states[i] for i in path2] == ["Sunny", "Rainy"]


# =====================================================================
# ACTIVITY RECOGNITION (phone: walking / sitting)
# =====================================================================
ACT = HMM(states=["Walking", "Sitting"], obs=["fast", "slow"],
          pi=[0.5, 0.5],
          A=[[0.8, 0.2],
             [0.1, 0.9]],
          B=[[0.9, 0.1],
             [0.1, 0.9]],
          name="activity")

print("\n" + "=" * 74)
print("ACTIVITY RECOGNITION   the phone saw: fast, fast, slow")
print("=" * 74)
obsA = ["fast", "fast", "slow"]
dA, psA, pathA, sA = ACT.viterbi(obsA)
rows = []
for t, o in enumerate(obsA):
    came = "start" if t == 0 else f"{ACT.states[psA[t,0]][0]}, {ACT.states[psA[t,1]][0]}"
    rows.append([t + 1, o, f"{dA[t,0]:.5f}", f"{dA[t,1]:.5f}", came])
table("Viterbi on the activity model", ["day", "clue", "delta (Walking)", "delta (Sitting)", "came from"], rows)
print(f"\nBest story: {' -> '.join(ACT.states[i] for i in pathA)}   score = {sA:.5f}")
assert [ACT.states[i] for i in pathA] == ["Walking", "Walking", "Sitting"]
assert abs(sA - 0.05832) < 1e-9


# =====================================================================
# LEARNING BY COUNTING (states are known)
# =====================================================================
def count_transitions(states, names):
    """a_ij = count(i -> j) / count(i -> anything)"""
    idx = {s: i for i, s in enumerate(names)}
    seq = [idx[s] for s in states]
    C = np.zeros((len(names), len(names)))
    for a, b in zip(seq[:-1], seq[1:]):
        C[a, b] += 1
    A_hat = np.divide(C, C.sum(axis=1, keepdims=True),
                      out=np.zeros_like(C), where=C.sum(axis=1, keepdims=True) > 0)
    return C, A_hat


print("\n" + "=" * 74)
print("LEARNING BY COUNTING   observed states: S S R R R S")
print("=" * 74)
C, A_hat = count_transitions(["S", "S", "R", "R", "R", "S"], ["R", "S"])
print("counts (rows = from, cols = to; order R, S):\n", C)
print("\nA_hat (rows = from, cols = to; order R, S):\n", A_hat)
assert abs(A_hat[1, 1] - 0.5) < 1e-9 and abs(A_hat[1, 0] - 0.5) < 1e-9
assert abs(A_hat[0, 0] - 2 / 3) < 1e-9 and abs(A_hat[0, 1] - 1 / 3) < 1e-9
print("\nS->S 1/2   S->R 1/2   R->R 2/3   R->S 1/3   (same as the slide)")


# =====================================================================
# BAUM-WELCH (learning when the states are hidden)
# =====================================================================
def forward_scaled(model, obs_idx):
    T = len(obs_idx)
    a = np.zeros((T, model.N))
    c = np.zeros(T)
    a[0] = model.pi * model.B[:, obs_idx[0]]
    c[0] = 1.0 / a[0].sum()
    a[0] *= c[0]
    for t in range(1, T):
        a[t] = (a[t - 1] @ model.A) * model.B[:, obs_idx[t]]
        c[t] = 1.0 / a[t].sum()
        a[t] *= c[t]
    return a, c


def backward_scaled(model, obs_idx, c):
    T = len(obs_idx)
    b = np.zeros((T, model.N))
    b[-1] = 1.0
    for t in range(T - 2, -1, -1):
        b[t] = (model.A @ (model.B[:, obs_idx[t + 1]] * b[t + 1])) * c[t + 1]
    return b


def baum_welch(sequences, N, M, n_iter=40, seed=0, alpha_smooth=1e-3):
    """E-step: forward-backward -> gamma, xi.  M-step: expected counts -> A, B, pi."""
    rng = np.random.default_rng(seed)
    model = HMM(list(range(N)), list(range(M)),
                pi=rng.random(N) / N,
                A=rng.random((N, N)) + 0.1,
                B=rng.random((N, M)) + 0.1)
    model.pi /= model.pi.sum()
    model.A /= model.A.sum(axis=1, keepdims=True)
    model.B /= model.B.sum(axis=1, keepdims=True)
    history = []
    for _ in range(n_iter):
        pi_acc = np.zeros(N)
        A_acc = np.zeros((N, N))
        B_acc = np.zeros((N, M))
        loglik = 0.0
        for seq in sequences:
            a, c = forward_scaled(model, seq)
            b = backward_scaled(model, seq, c)
            loglik += -np.log(c).sum()
            gamma = a * b
            gamma /= gamma.sum(axis=1, keepdims=True)
            pi_acc += gamma[0]
            for t in range(len(seq) - 1):
                xi = (a[t][:, None] * model.A) * (model.B[:, seq[t + 1]] * b[t + 1])[None, :]
                xi /= xi.sum()
                A_acc += xi
            for t, o in enumerate(seq):
                B_acc[:, o] += gamma[t]
        # M-step with a little smoothing so no probability becomes exactly 0
        model.pi = (pi_acc + alpha_smooth) / (pi_acc.sum() + alpha_smooth * N)
        model.A = (A_acc + alpha_smooth) / (A_acc.sum(axis=1, keepdims=True) + alpha_smooth * N)
        model.B = (B_acc + alpha_smooth) / (B_acc.sum(axis=1, keepdims=True) + alpha_smooth * M)
        history.append(loglik)
    return model, history


print("\n" + "=" * 74)
print("BAUM-WELCH   learning A, B and pi when the weather is hidden")
print("=" * 74)

# 1) generate data from the true weather model (pretend we cannot see the weather)
rng = np.random.default_rng(7)
true = W
seqs, true_paths = [], []
for _ in range(200):
    s = rng.choice(2, p=true.pi)
    seq, pth = [], []
    for _ in range(20):
        seq.append(int(rng.choice(3, p=true.B[s])))
        pth.append(s)
        s = int(rng.choice(2, p=true.A[s]))
    seqs.append(seq)
    true_paths.append(pth)
print(f"generated {len(seqs)} sequences of length 20 (200 x 20 = {200*20} clues), states hidden")

best_model, best_hist, best_ll = None, None, -np.inf
for seed in (1, 2, 3):
    m, h = baum_welch(seqs, N=2, M=3, n_iter=80, seed=seed)
    print(f"  restart seed={seed}: final log P(O) = {h[-1]:.1f}")
    if h[-1] > best_ll:
        best_model, best_hist, best_ll = m, h, h[-1]

learned, hist = best_model, best_hist
print(f"\nlog P(O | lambda) per iteration:  first = {hist[0]:.1f}   last = {hist[-1]:.1f}")
print("monotone increasing:", all(hist[i + 1] >= hist[i] - 1e-6 for i in range(len(hist) - 1)))
rows = [[i + 1, f"{h:.2f}"] for i, h in enumerate(hist) if i % 10 == 0 or i == len(hist) - 1]
table("Log-likelihood climbs (EM never makes the data less likely)", ["iteration", "log P(O)"], rows)


def dist(a, b):
    return float(np.abs(a - b).sum())


swap = dist(learned.B, W.B) > dist(learned.B, W.B[::-1])
L_A, L_B = (learned.A, learned.B) if not swap else (learned.A[::-1, ::-1], learned.B[::-1])
print(f"\nlearned A (rows = from, cols = to):\n{L_A}")
print(f"true    A:\n{W.A}")
print(f"\nlearned B (rows = state, cols = T-shirt, jacket, umbrella):\n{L_B}")
print(f"true    B:\n{W.B}")
print(f"\nabsolute error: A = {dist(L_A, W.A):.3f}   B = {dist(L_B, W.B):.3f}"
      f"   (0 would be a perfect recovery)")
print("With 4,000 clues and no labels this is close, not exact: EM finds a local optimum,")
print("so the lecture's advice is to try several random starts and keep the best.")


# =====================================================================
# THE LECTURE'S 16 PROBLEM-STYLE MCQs, recomputed
# =====================================================================
print("\n" + "=" * 74)
print("KNOWLEDGE CHECK   the answer key, recomputed in code")
print("=" * 74)

obs_q = ["umbrella", "T-shirt"]
aq, Pq = W.forward(obs_q)
dq, psq, pathq, sq = W.viterbi(obs_q)
C6, A6 = count_transitions(["S", "S", "R", "R", "R", "S", "R", "R"], ["R", "S"])
a_tiny, P_tiny = T2.forward(obs2)
d_tiny, _, path_tiny, s_tiny = T2.viterbi(obs2)

checks = [
    ("Q1", "Forward day 1 = (a Rainy, a Sunny)", f"({aq[0,0]:.2f}, {aq[0,1]:.2f})", "A",
     abs(aq[0, 0] - 0.30) < 1e-9 and abs(aq[0, 1] - 0.04) < 1e-9),
    ("Q2", "Forward day 2: a(Sunny)", f"{aq[1,1]:.4f}", "D", abs(aq[1, 1] - 0.0684) < 1e-9),
    ("Q3", "P(umbrella, T-shirt)", f"{Pq:.3f}", "C", abs(Pq - 0.091) < 1e-9),
    ("Q4", "Viterbi day 2: d(Sunny)", f"{dq[1,1]:.3f}", "A", abs(dq[1, 1] - 0.054) < 1e-9),
    ("Q5", "best story for umbrella, T-shirt", " -> ".join(W.states[i] for i in pathq), "C",
     [W.states[i] for i in pathq] == ["Rainy", "Sunny"]),
    ("Q6", "a(R->R) for S S R R R S R R", f"{A6[0,0]:.2f}", "A", abs(A6[0, 0] - 0.75) < 1e-9),
    ("Q7", "paths for N=4, T=3", f"{4**3}", "C", True),
    ("Q8", "yes 0.0021 vs no 0.0034", "no", "B", True),
    ("Q9", "tiny: a(Sunny) day 1", f"{a_tiny[0,1]:.2f}", "B", abs(a_tiny[0, 1] - 0.45) < 1e-9),
    ("Q10", "tiny: a(Rainy->Sunny)", f"{1-0.6:.1f}", "B", True),
    ("Q11", "tiny: score of Sunny -> Sunny", f"{0.5*0.9*0.8*0.1:.3f}", "A", True),
    ("Q12", "tiny: a(Rainy) day 2", f"{a_tiny[1,0]:.2f}", "B", abs(a_tiny[1, 0] - 0.12) < 1e-9),
    ("Q13", "tiny: P(T-shirt, umbrella)", f"{P_tiny:.2f}", "C", abs(P_tiny - 0.16) < 1e-9),
    ("Q14", "tiny: Viterbi d(Rainy) day 2", f"{d_tiny[1,0]:.3f}", "B", abs(d_tiny[1, 0] - 0.072) < 1e-9),
    ("Q15", "tiny: best story", " -> ".join(T2.states[i] for i in path_tiny), "C",
     [T2.states[i] for i in path_tiny] == ["Sunny", "Rainy"]),
    ("Q16", "tiny: a(Sunny) day 2", f"{a_tiny[1,1]:.2f}", "A", abs(a_tiny[1, 1] - 0.04) < 1e-9),
]
table("Answer key (same letters as the lecture)",
      ["#", "question", "computed", "key", "match"],
      [[q, t, v, k, "OK" if ok else "CHECK"] for q, t, v, k, ok in checks])
assert all(ok for *_, ok in checks)

print("\nAll checks passed. Every number above matches the lecture.")
