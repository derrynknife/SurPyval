"""Proportional hazards with a link and wide limits of the user's own: fits that
stop on the level part of a likelihood without a word, and good fits that are
said to have none. Seeds fixed before any result. `PYTHONPATH=CHECKOUT python
separated_between_limits.py OUT SEED N`."""
import json, signal, sys, time, warnings
import autograd.numpy as anp, numpy as np, surpyval as sp
def ratio(Z, *params): return anp.exp(anp.dot(Z, anp.array(params)))
class TooLong(BaseException): pass
def stop(*_): raise TooLong("more than 30 s")
signal.signal(signal.SIGALRM, stop); out = []
for i in range(int(sys.argv[3])):
    r = np.random.default_rng([20261226, 2380, int(sys.argv[2]), i]); kind = ("separated", "separated", "ordinary", "one failure")[i % 4]; law = ("Exponential", "Weibull", "LogNormal", "LogLogistic")[r.integers(4)]
    n = int(r.choice([8, 20, 100])); size = 10.0 ** r.integers(-3, 3); z = (np.arange(n) % 2).astype(float); x = np.round(10 * r.weibull(1.5, n), 2) + 0.1; c = (r.random(n) < 0.2).astype(int); c[:2] = 0
    if kind == "separated": c = np.where(z == 0, 1, c)
    if kind == "one failure": c = np.where(z == 0, 1, c); c[0] = 0
    if r.random() < 0.5: z = np.c_[z, r.normal(size=n)]
    else: z = z[:, None]
    limit = float(r.choice([20, 40, 100, 400, 1e4])) / size; row = dict(i=i, kind=kind, law=law, n=n, p=z.shape[1], limit=limit * size, size=size)
    f = sp.ProportionalHazardsFitter("limited", getattr(sp, law), ratio, "mine", phi_bounds=((-limit, limit),) * z.shape[1], phi_param_map={f"beta_{j}": j for j in range(z.shape[1])}, phi_init=lambda Z: np.zeros(Z.shape[1]))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); signal.alarm(30); began = time.time()
        try: m = f.fit(x, Z=z * size, c=c); row.update(maximum=m.maximum, ll=-float(m.neg_ll()), beta=(m.params[m.k_dist:] * size).tolist(), said=[str(v.message)[:60] for v in w])
        except (Exception, TooLong) as e: row["error"] = str(e)[:100]
        signal.alarm(0); row["seconds"] = time.time() - began
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try: g = sp.PH(getattr(sp, law)).fit(x, Z=z, c=c); row["free"] = [g.maximum, -float(g.neg_ll())]
        except Exception as e: row["free"] = [type(e).__name__, None]
    out.append(row)
json.dump(out, open(sys.argv[1], "w"))
