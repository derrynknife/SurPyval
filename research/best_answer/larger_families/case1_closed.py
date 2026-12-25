"""Case 1 closed (dual_bound.md, "Case 1: every small shape"): on the
README's example (failures at 0, 0.4, 0.9 and 1, running units at 0.2 and
0.5; the best cut-off law cuts at the failure at 1), no member with a shape
in (0, 0.46] reaches B.

1. The exact optimum of the cut-off law is bracketed: rho* in [rho_lo,
   rho_hi], by the sign of the slope at the two ends, in interval
   arithmetic. So are t_j = F_j / S_j and A = N_e - sum t_j.
2. (0, k*]: in closed form. For each running unit, s_k*(-t) <= s_0*(-t) +
   k / (2 log(1/k)) once k is below four explicit limits, and with the
   deficit and -N_e log Gamma(1 + k) <= N_e gamma k the dual bound is below
   B for k < k2 = (n_T / A) exp(1 - (N_e gamma + M/4) / A).
3. [k*, 0.46]: cells, each bounded uniformly in k: the deficit (convex in k)
   at its ends, -log Gamma(1 + k) at its top end (it rises up to 0.46), and
   s_k* through S_k <= 1 - e^(v - e^(v/k_b)) for v < 0 and S_k <= (k_b /
   min Gamma(1 + k)) e^(-e^(v/k_b)) for v >= 0, both for every k <= k_b.

Runs in about a minute.
"""

import mpmath as mp

iv = mp.iv
iv.dps = 40
mp.mp.dps = 40

EX = [0, mp.mpf("0.4"), mp.mpf("0.9"), 1]
RUN = [mp.mpf("0.2"), mp.mpf("0.5")]
yT = max(EX)
NE, NT, M = len(EX), EX.count(yT), len(RUN)
EULER = iv.mpf(mp.euler)


def I(x):
    return iv.mpf(x)


def slope(rho):
    """f'(rho) of the cut-off law at y_T, in intervals: N_e / rho - sum
    (y_T - y_i) + sum |d_j| t_j(rho), d_j = s_j - y_T < 0."""
    rho = I(rho)
    out = I(NE) / rho - sum(I(yT) - I(y) for y in EX)
    for s in RUN:
        d = I(s) - I(yT)
        e = iv.exp(rho * d)
        out += -d * e / (1 - e)
    return out


def t_of(rho, s):
    e = iv.exp(I(rho) * (I(s) - I(yT)))
    return e / (1 - e)


# 1. rho*: the slope falls; find a float and bracket it
rho = mp.findroot(lambda r: mp.mpf(slope(r).mid), 2.8)
delta = mp.mpf("1e-25")
lo, hi = rho - delta, rho + delta
assert slope(lo).a > 0 and slope(hi).b < 0
# t_j falls with rho: t_j in [t(hi), t(lo)]
T_IV = [iv.mpf([t_of(hi, s).a, t_of(lo, s).b]) for s in RUN]
A_IV = I(NE) - sum(T_IV)
assert A_IV.a > 0
print(f"rho* in [{mp.nstr(lo, 20)}, {mp.nstr(hi, 20)}]")
print("t_j in", [f"[{float(t.a):.15f}, {float(t.b):.15f}]" for t in T_IV],
      " A in", f"[{float(A_IV.a):.15f}, {float(A_IV.b):.15f}]")


def s0(t):
    """s_0*(-t) = log(1/(1+t)) + t log(t/(1+t)), falling in t."""
    return -iv.log(1 + t) + t * iv.log(t / (1 + t))


# B, the law's log likelihood at rho*, and the constant part of the bound
def law_L(rho):
    rho = I(rho)
    out = I(NE) * iv.log(rho) + sum(rho * (I(y) - I(yT)) for y in EX)
    for s in RUN:
        out += iv.log(1 - iv.exp(rho * (I(s) - I(yT))))
    return out


# 2. (0, k*] in closed form
def limits_for(t_hi, s0_lo):
    """The largest k at which each of the four conditions of the lemma holds
    (bisection on a float, checked in intervals at the end)."""
    def ok(k):
        k = I(k)
        c1 = (k * (1 + t_hi)).b <= 1
        c2 = (2 * k * iv.log(1 / k)).b <= 1
        c3 = (iv.log(2 * k * iv.log(1 / k) + k * k)).b <= s0_lo
        c4 = (iv.log(k) + EULER * k - 1).b <= s0_lo
        c5 = k.b <= mp.exp(-2)
        return c1 and c2 and c3 and c4 and c5
    a, b = mp.mpf("1e-12"), mp.mpf(1)
    assert ok(a)
    for _ in range(80):
        m = (a + b) / 2
        a, b = (m, b) if ok(m) else (a, m)
    return a


k_lemma = min(limits_for(t.b, s0(I(t.b)).a) for t in T_IV)
# k2 = (n_T / A) exp(1 - (N_e gamma + M/4) / A): the smallest over A's
# interval (A log(Ak/n_T) - A + C < 0 for k < k2)
C = I(NE) * EULER + I(M) / 4
k2 = min(mp.mpf((I(NT) / A * iv.exp(1 - C / A)).a.a) for A in (I(A_IV.a), I(A_IV.b)))
k_star = min(k_lemma, k2)
# the bound below B at every k in (0, k*]: k [A log(A k / n_T) - A + N_e
# gamma + M / (2 log(1/k))] < 0, checked at k* (it holds below, as the
# bracket falls with k)
for A in (I(A_IV.a), I(A_IV.b)):
    k = I(k_star)
    inside = A * iv.log(A * k / NT) - A + I(NE) * EULER + I(M) / (2 * iv.log(1 / k))
    assert inside.b < 0
print(f"(0, k*] closed: lemma holds to k = {mp.nstr(k_lemma, 6)}, k2 = "
      f"{mp.nstr(k2, 6)}; k* = {mp.nstr(k_star, 6)}")


# 3. [k*, 1] by cells, uniform in k
def s_star_cell(ka, kb, t, tol=2e-4):
    """An upper bound on s_k*(-t) for every k in [ka, kb] (kb <= 1): S_k
    falls in v, so on [va, vb] log S_k(v) + t v <= log Sbar(va) + t vb, with
    Sbar(v) = 1 - e^(v - e^(v/kb)) for v < 0 and (kb / G) e^(-e^(v/kb)) for
    v >= 0 (G = 0.8856 <= Gamma(1 + k)); beyond v_hi the second falls faster
    than t v rises."""
    kb_iv, t_iv = I(kb), t
    G = I(mp.mpf("0.8856"))

    def logSbar(v):
        v = I(v)
        if v.b < 0:
            return iv.log(1 - iv.exp(v - iv.exp(v / kb_iv)))
        return iv.log(kb_iv / G) - iv.exp(v / kb_iv)

    v_lo, v_hi = mp.mpf(-8), mp.mpf(1)
    # beyond v_hi: log(kb/G) - e^(v/kb) + t v falls once e^(v/kb)/kb > t
    assert (iv.exp(I(v_hi) / kb_iv) / kb_iv).a > t_iv.b
    tail = (logSbar(v_hi) + t_iv * I(v_hi)).b
    below = (t_iv * I(v_lo)).b  # (log S <= 0)
    cells = [(v_lo + (v_hi - v_lo) * i / 64, v_lo + (v_hi - v_lo) * (i + 1) / 64)
             for i in range(64)]
    # (the split point 0 must be an edge)
    cells = [c for c in cells if not (c[0] < 0 < c[1])] + [
        (c[0], mp.mpf(0)) for c in cells if c[0] < 0 < c[1]] + [
        (mp.mpf(0), c[1]) for c in cells if c[0] < 0 < c[1]]

    def up(c):
        return (logSbar(c[0]) + t_iv * I(c[1])).b

    for _ in range(40):
        ups = [up(c) for c in cells]
        top = max(ups)
        # (a value of the bound function at a point: a guide)
        guide = max((logSbar(c[1]) + t_iv * I(c[1])).a for c in cells)
        if top - guide < tol:
            break
        new = []
        for c, u in zip(cells, ups):
            if u > guide + tol / 2:
                m = (c[0] + c[1]) / 2
                new += [(c[0], m), (m, c[1])]
            else:
                new.append(c)
        cells = new
    return max(top, tail, below)


# B is at least the law's L at any rho; at rho* exactly. Take the lower end
# of L over the bracket (L is flat there to rounding).
B_low = min(law_L(lo).a, law_L(hi).a)
# The constant part: N_e log(N_e / -T) - N_e, with -T = A y_T - sum_{i<T}
# y_i + sum t_j s_j ... computed as T = sum lambda_i y_i + sum mu_j s_j,
# lambda = 1 below the cut, lambda_T = 1 - A / n_T, mu_j = -t_j: in
# intervals, the worst end.
T_IV = sum(I(y) for y in EX if y < yT) + I(NT) * (1 - A_IV / NT) * I(yT) - sum(
    t * I(s) for t, s in zip(T_IV, RUN))
assert T_IV.b < 0
const = I(NE) * (iv.log(I(NE) / -T_IV) - 1)


def cell_bound(ka, kb):
    """The dual bound over k in [ka, kb], at most."""
    # deficit: A k (log(A k / n_T) - 1), convex in k: at an end; A at an end
    deficit = max((A * I(k) * (iv.log(A * I(k) / NT) - 1)).b
                  for A in (I(A_IV.a), I(A_IV.b)) for k in (ka, kb))
    # -N_e log Gamma(1 + k): rises up to 0.4616
    assert kb <= mp.mpf("0.46")
    gamma_part = (-I(NE) * iv.loggamma(1 + I(kb))).b
    running = 0
    for t in T_IV_RUN:
        running += s_star_cell(ka, kb, t)
    return deficit + gamma_part + running + const.b


T_IV_RUN = [iv.mpf([t_of(hi, s).a, t_of(lo, s).b]) for s in RUN]
# s_k*(-t) rises with t (log S + t v with v < 0 at the optimum... not
# needed: each cell uses t's whole interval through t_iv.b in "tail" and the
# upper end in "up" (t v with v < 0 is largest at t's lower end, v >= 0 at
# its upper end): take the interval itself, iv picks the worst end.
edges = [k_star] + [mp.mpf(k) for k in ("0.12", "0.15", "0.2", "0.25", "0.3", "0.35", "0.4", "0.46")]
edges = sorted(set(e for e in edges if e >= k_star))
print("cells over [k*, 0.46], each: dual bound - B at most")
worst = -mp.inf
todo = list(zip(edges[:-1], edges[1:]))
while todo:
    ka, kb = todo.pop(0)
    b = I(cell_bound(ka, kb)) - I(B_low)
    if b.b >= 0:
        m = (ka + kb) / 2
        todo = [(ka, m), (m, kb)] + todo
        continue
    worst = max(worst, mp.mpf(b.b))
    print(f"  [{float(ka):.4f}, {float(kb):.4f}]: {float(b.b):.6f}")
print(f"every shape in (0, 0.46] below B; the closest cell by {mp.nstr(-worst, 4)}")
