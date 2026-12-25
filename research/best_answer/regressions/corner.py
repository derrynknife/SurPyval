"""The corner of part 1: near the best k with a late running unit at r = 0, L - B over b against sum of p z - D h(z)."""
from test_late import *
from late import flat_probit
if __name__ == "__main__":
    rng = np.random.default_rng(11); n = 0; worst = 0; top = -9
    while n < 60:
        D = sample(rng, int(rng.integers(1, 3)), 0)
        if np.linalg.matrix_rank(D.X) < D.X.shape[1] or mix(D) is not None: continue
        low, high, k, z, pull = flat_probit(D)
        if z is None or not z.any(): continue
        n += 1; kap = rng.normal(size=len(k)); u = D.X[z]@kap; want = (pull[z]*u-D.D[z]*np.exp(-u*u/2-HL-logS(u))).sum()
        b = 1e-6; got = (loglik(D, "probit", b, (k+b*kap)/b)[0]-low)/b; worst = max(worst, abs(got-want)/(1+abs(want))); top = max(top, want)
    print(n, "samples with a unit at 0: largest difference between (L - B)/b at b = 1e-6 and the formula, relatively", worst, "; the formula's largest value", top)
