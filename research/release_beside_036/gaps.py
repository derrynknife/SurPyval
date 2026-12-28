"""The same fits by two versions, where the first comparison did not look:
unequal weights, start-stop rows, options away from the defaults.

    python gaps.py run AREA FIRST LAST OUT     (the version is on PYTHONPATH;
    OUT is old/AREA.FIRST or new/AREA.FIRST, which diff.py compares)
    python gaps.py show AREA SEED

AREAS: one_w one_opt one_ss reg_w reg_opt reg_ss tvc. A case is drawn from its
area and seed alone, by numpy."""
import ast, inspect, json, re, signal, sys, time, traceback, warnings, zlib
import numpy as np
from data import AGES, REAL, UNIT, COUNTS, _ages, _rows, _window, plain
INF, LIMIT = np.inf, 90
#: 0.36's default for a probability plot; it has changed since, so it is passed
PLOTTED = "Nelson-Aalen"
SEVEN = ["Weibull", "LogNormal", "Exponential", "Gamma", "Normal", "Gumbel", "Logistic"]

def weights(r, n):
    w = [r.uniform(0.1, 1, n), r.exponential(1, n) + 0.02, r.choice([0.2, 1, 5], n), np.exp(r.normal(0, 1, n))][int(r.integers(4))]
    return np.round(w / w.mean() * r.choice([0.5, 1.0, 3.0]), 4)

def split(r, x, c, zero=0.0, entry=0.25):
    """Each unit's life cut into rows: (unit, start, end, code)."""
    i, lo, hi, cc = [], [], [], []
    for u, (t, k) in enumerate(zip(x, c)):
        m = int(r.integers(1, 5))
        late = zero + r.uniform(0.05, 0.6) * (t - zero) if r.random() < entry else zero
        cuts = np.unique(np.round(r.uniform(late, t, m - 1), 3)); cuts = cuts[(cuts > late) & (cuts < t)]
        e = np.r_[late, cuts, t]
        for a, b in zip(e[:-1], e[1:]):
            i.append(u); lo.append(a); hi.append(b); cc.append(1)
        cc[-1] = int(k)
    return map(np.array, (i, lo, hi, cc))

def sizes(r): return int(r.choice([12, 16, 25, 40, 80, 200], p=[.18, .18, .22, .2, .14, .08]))

def one_sample(area, r):
    pool = [AGES, REAL, UNIT, COUNTS][int(r.choice(4, p=[.66, .2, .06, .08]))]
    name, n = str(r.choice(pool)), sizes(r)
    x, floor = _ages(r, n), 0.0
    if pool is REAL: x, floor = np.round(x - 5, 2), -INF
    if pool is UNIT: x = np.clip(np.round(x / (x.max() + 1), 3), .01, .99)
    if pool is COUNTS:
        x = np.maximum(np.round(x), 1.0)
        if name == "Binomial": name = "Poisson"
        if name == "Bernoulli": x = (x > np.median(x)).astype(float)
    c, a, b = _rows(r, x, floor)
    if pool is UNIT: b = np.minimum(b, .995); a = np.minimum(a, b)
    if pool is COUNTS: c = np.where(c == 2, 0, c); a, b = x.copy(), x.copy()
    k, kind = {"c": c, "x": np.c_[a, b] if (c == 2).any() else x}, []
    if area == "one_ss":
        if pool in (UNIT, COUNTS): name, x = "Weibull", np.round(x * 10 + .1, 2)
        c = np.where(c == 1, 1, 0); z = 0.0 if x.min() > 0 else float(x.min() - 1)
        i, lo, hi, cc = split(r, x, c, z)
        if z < 0: lo = np.where(lo == z, -INF if r.random() < .5 else z, lo)
        k = {"x": hi, "c": cc, "tl": lo}; kind = ["split"]
        if r.random() < .3: k["w"] = weights(r, len(x))[i]; kind.append("w")
        if r.random() < .2: k["n"] = r.integers(1, 4, len(x))[i]; kind.append("n")
        if r.random() < .15: o = str(r.choice(["lfp", "offset", "zi"])); k[o] = True; kind.append(o)
        return name, " ".join(kind), k
    if r.random() < .45: k.update(_window(r, a, b, c, floor)); 
    if "tr" in k and pool is UNIT: k["tr"] = np.minimum(k["tr"], 1.0)
    if pool is COUNTS:
        k.pop("tr", None)
        if "tl" in k: k["tl"] = np.floor(k["tl"])
    if area == "one_w" or r.random() < .1: k["w"] = weights(r, n); kind.append("w")
    if r.random() < .15: k["n"] = r.integers(1, 5, n); kind.append("n")
    opts = ["offset", "lfp", "zi", "fixed", "init", "how", "hr", "heuristic", "rr", "turnbull", "on_d"]
    many = int(r.choice([1, 1, 2, 3])) if area == "one_opt" else int(r.choice([0, 0, 0, 1]))
    p = np.array([5, 5, 4, 6, 5, 6, 2, 3, 1, 1, 1.0])
    if pool is not AGES: p[[0, 2]] = 0
    if name in ("Gamma", "Beta", "Beta4", "GeneralizedGamma", "GeneralizedF", "InverseGaussian", "BirnbaumSaunders") or pool is COUNTS: p[7:] = 0
    if area == "one_w": p[[5, 7, 8, 9, 10]] = [.3, 0, 0, 0, 0]
    drawn = [str(o) for o in r.choice(opts, many, replace=False, p=p / p.sum())]
    if set(drawn) & {"heuristic", "rr", "turnbull", "on_d"}: drawn = [o for o in drawn if o not in ("hr", "how", "init", "lfp", "zi")]
    if "how" in drawn: drawn = [o for o in drawn if o not in ("hr", "zi")]
    for o in drawn:
        kind.append(str(o))
        if o in ("offset", "lfp"): k[str(o)] = True
        if o == "zi" and floor == 0:
            k["zi"] = True
            m = int(r.integers(1, 5))
            if np.ndim(k["x"]) == 1 and m < n: k["x"] = np.r_[np.zeros(m), k["x"][m:]]; k["c"] = np.r_[np.zeros(m, int), k["c"][m:]]; 
            if np.ndim(k.get("tl", 0)): k["tl"] = np.r_[np.zeros(m), np.asarray(k["tl"])[m:]]
            elif "tl" in k: k["tl"] = 0.0
        if o == "fixed": k["fixed"] = [int(r.integers(4)), float(r.choice([.5, 1, 1.5, 2, 4, 9]))]
        if o == "init": k["init"] = float(r.choice([.3, 1, 2.5, 8]))
        if o == "how":
            k["how"] = str(r.choice(["MPS", "MSE", "MPP", "MOM"])); kind[-1] = k["how"]
            if r.random() < .7:
                k["x"], k["c"] = x, np.where(c == 2, 0, c); k.pop("tr", None); k.pop("tl", None)
                if k["how"] == "MOM": k["c"] = np.zeros(n, int); k.pop("w", None)
                if k.get("zi"): k.pop("zi")
        if o == "hr": k["hr"] = float(r.choice([.3, .8, 2.5]))
        if o == "heuristic": k["heuristic"] = str(r.choice(["Blom", "Median", "ECDF", "Kaplan-Meier", "Fleming-Harrington", "Turnbull"])); k["how"] = "MPP"
        if o == "rr": k.update(rr="x", how="MPP")
        if o == "turnbull": k.update(turnbull_estimator=str(r.choice(["Nelson-Aalen", "Kaplan-Meier"])), heuristic="Turnbull", how="MPP")
        if o == "on_d": k.update(on_d_is_0=True, how="MPP")
    if k.get("how") == "MPP": k.setdefault("heuristic", PLOTTED)
    return name, " ".join(kind), k

def covariates(r, n):
    q = int(r.choice([1, 1, 2, 3]))
    return [r.integers(0, 2, (n, q)).astype(float), np.round(r.normal(size=(n, q)), 2), np.round(r.uniform(1, 5, (n, q)), 1), np.round(300 + 20 * r.normal(size=(n, q)), 1)][int(r.choice(4, p=[.35, .35, .15, .15]))]

DISTS = "PH PH AFT AFT PO AH Distributional MixtureCure PromotionTimeCure ZeroInflated"
def regression(area, r):
    n = sizes(r); Z = covariates(r, n); z = Z[:, 0]
    x = _ages(r, n) * np.exp(np.clip(-.4 * (z - z.mean()) / (z.std() + 1e-9), -2, 2)); x = np.round(x, 2) + .05
    if area == "reg_w": pool = (DISTS + " RoystonParmarPH RoystonParmarPO CoxPH CoxPH CoxPH AalenAdditive CompetingRisksProportionalHazards FineGray CompetingRisksProportionalHazards").split()
    elif area == "reg_ss": pool = (DISTS.replace("ZeroInflated", "") + " Frailty CoxPH CoxPH AalenAdditive CoxAalen CoxMixedEffects ProportionalOdds IntervalCoxPH DiscreteTimeRegression AdditiveHazards").split()
    else: pool = (DISTS + " Frailty Frailty CoxPH CoxPH CoxPH CoxFrailty CoxFrailty AdditiveHazards ProportionalOdds RankAFT QuantileRegression CoxAalen CoxMixedEffects BuckleyJames AcceleratedLife DiscreteTimeRegression").split()
    fam = str(r.choice(pool)); dist = str(r.choice(SEVEN))
    if fam in ("Distributional", "MixtureCure", "PromotionTimeCure", "ZeroInflated", "Frailty") and dist in ("Normal", "Gumbel", "Logistic"):
        dist = str(r.choice(["Weibull", "LogNormal", "Exponential", "Gamma"]))
    own = fam in DISTS.split() + ["Frailty", "AcceleratedLife"]; dist = dist if own else ""
    floor = 0.0
    if dist in ("Normal", "Gumbel", "Logistic"): x, floor = np.round(x - 5, 2), -INF
    c, a, b = _rows(r, x, floor); kind = []
    hard = not own and fam not in ("RoystonParmarPH", "RoystonParmarPO", "IntervalCoxPH")
    if hard: c = np.where(c == 1, 1, 0)
    if fam == "DiscreteTimeRegression": x = np.maximum(np.round(x), 1.0)
    k = {"c": c, "x": np.c_[a, b] if (c == 2).any() else x, "Z": Z}
    if fam == "FineGray": k["event"] = "m1"
    if fam in ("FineGray", "CompetingRisksProportionalHazards"):
        e = r.integers(1, 3, n).astype(float); k["e"] = [None if q == 1 else f"m{int(v)}" for q, v in zip(c, e)]
    if area == "reg_ss":
        c = np.where(c == 1, 1, 0); z0 = 0.0 if x.min() > 0 else float(x.min() - 1)
        x = np.round(x, 2); i, lo, hi, cc = split(r, x, c, z0)
        if fam == "DiscreteTimeRegression": lo, hi = np.floor(lo), np.ceil(hi); hi = np.maximum(hi, lo + 1)
        Zi = Z[i].copy()
        if r.random() < .5 and fam not in ("MixtureCure", "PromotionTimeCure", "Distributional", "AFT"): Zi[:, 0] = np.round(Zi[:, 0] + r.choice([0, 1.0], len(i)), 2); kind.append("changing")
        k = {"x": hi, "c": cc, "tl": lo, "Z": Zi}; kind.append("split"); x = hi; n = len(i)
        if fam in ("Frailty", "CoxMixedEffects"): k["groups"] = i // int(r.choice([1, 2, 3]))
        if r.random() < .3: k["w"] = weights(r, len(c))[i]; kind.append("w")
    else:
        if r.random() < .4:
            w = _window(r, a, b, c, floor)
            if hard: w.pop("tr", None)
            if fam in ("ZeroInflated",): w = {}
            if fam == "DiscreteTimeRegression" and "tl" in w: w["tl"] = np.minimum(np.floor(w["tl"]), x - 1)
            k.update(w)
        if fam in ("Frailty", "CoxFrailty", "CoxMixedEffects"): k["groups"] = r.integers(0, max(2, n // 4), n); k.pop("tr", None)
        if fam == "CoxFrailty": k.pop("tl", None)
        if fam == "ZeroInflated" and np.ndim(k["x"]) == 1: zero = r.random(n) < .25; k["x"] = np.where(zero, 0.0, k["x"]); k["c"] = np.where(zero, 0, k["c"])
        if area == "reg_w" or r.random() < .1: k["w"] = weights(r, n); kind.append("w")
    if r.random() < .12: k["n"] = r.integers(1, 5, n); kind.append("n")
    many = int(r.choice([1, 1, 2, 3])) if area == "reg_opt" else int(r.choice([0, 0, 0, 1]))
    mine = ["penalty", "center"]
    if own: mine += ["fixed", "init", "fixed", "init"]
    if fam == "CoxPH": mine += ["ties", "strata", "firth", "ties"]
    if fam in ("CoxFrailty", "CoxMixedEffects"): mine = ["ties", "family", "center", "theta"]
    if fam == "Frailty": mine = ["family", "family", "init", "penalty"]
    if fam == "RankAFT": mine = ["logrank"]
    if fam == "QuantileRegression": mine = ["portnoy"]
    if fam == "ZeroInflated": mine += ["method"]
    if fam == "DiscreteTimeRegression": mine = ["link", "baseline"]
    if fam in ("Distributional", "MixtureCure", "PromotionTimeCure", "ZeroInflated"): mine += ["covariates"]
    drawn = list(dict.fromkeys(str(o) for o in r.choice(mine, min(many, len(mine)), replace=False)))
    if "penalty" in drawn or "firth" in drawn: drawn = [o for o in drawn if o not in ("fixed", "init", "center", "ties")]; drawn = drawn if not ("penalty" in drawn and "firth" in drawn) else ["firth"]
    for o in drawn:
        kind.append(o)
        if o == "penalty": k["penalizer"] = float(r.choice([.01, .1, 1.0])); k["l1_ratio"] = float(r.choice([0, 0, .5, 1])); k["standardise"] = bool(r.random() < .7)
        if o == "center": k["center"] = True
        if o == "fixed": k["fixed"] = [str(r.choice(["base", "coef"])), int(r.integers(2)), float(r.choice([.3, 1.0, 1.5]))]
        if o == "init": k["init"] = [float(r.choice([.5, 1, 3])), float(r.choice([0, .3, -1]))]
        if o == "ties": k["tie_method"] = str(r.choice(["breslow", "exact", "efron"]))
        if o == "strata": k["strata"] = r.integers(0, 2, n)
        if o == "firth": k["firth"] = True
        if o == "family": k["family"] = str(r.choice(["gamma", "lognormal", "inverse_gaussian", "positive_stable", "gaussian"]))
        if o == "theta": k["theta"] = .5; k["variance"] = [.5]
        if o == "logrank": k["rank_weights"] = "logrank"
        if o == "portnoy": k["method"] = "portnoy"
        if o == "method": k["method"] = str(r.choice(["joint", "separate"]))
        if o == "link": k["link"] = "logit"
        if o == "baseline": k["baseline"] = "constant"
        if o == "covariates": k["covariates"] = int(r.integers(3))
    return f"{dist} {fam}".strip(), " ".join(kind), k

def tvc(area, r):
    pool = "PH PH PH AFT AFT PO AH CoxPH CoxPH CoxPH DiscreteTimeRegression AndersenGill PrenticeWilliamsPeterson RecurrentCoxFrailty ProportionalIntensityHPP ProportionalIntensityNHPP".split()
    fam = str(r.choice(pool)); own = fam in ("PH", "AFT", "PO", "AH"); dist = str(r.choice(SEVEN)) if own else ""
    n = int(r.choice([12, 20, 40, 100])); x = np.round(_ages(r, n), 2) + .05; c = (r.random(n) < r.choice([.1, .4, .7])).astype(int)
    if fam == "DiscreteTimeRegression": x = np.ceil(x) + 1
    i, lo, hi, cc = split(r, x, c, entry=0.0 if fam == "AFT" else 0.25); Z = covariates(r, len(i)); kind = []
    if fam == "DiscreteTimeRegression": lo, hi = np.floor(lo), np.floor(hi); q = hi > lo; i, lo, hi, cc, Z = (v[q] for v in (i, lo, hi, cc, Z))
    if r.random() < .5: Z[:, 0] = np.round(Z[:, 0] - .1 * np.arange(len(i)) % 3, 2)
    if fam in ("AndersenGill", "PrenticeWilliamsPeterson", "RecurrentCoxFrailty", "ProportionalIntensityHPP", "ProportionalIntensityNHPP"): cc = np.where(r.random(len(i)) < .5, 0, cc); 
    k = dict(i=i, xl=lo, xr=hi, c=cc, Z=Z)
    for o, p in (("w", .3), ("n", .2), ("penalty", .15), ("center", .15), ("ties", .3), ("strata", .1), ("fixed", .1)):
        if r.random() > p or (o == "n" and fam.startswith("Prop")) or (o == "w" and fam == "DiscreteTimeRegression") or (o == "penalty" and fam == "AH"): continue
        kind.append(o)
        if o == "w": k["w"] = weights(r, n)[i]
        if o == "n": k["n"] = r.integers(1, 4, n)[i]
        if o == "penalty": k["penalizer"] = float(r.choice([.01, .1, 1.0])); k["l1_ratio"] = float(r.choice([0, 0, .5, 1]))
        if o == "center": k["center"] = True
        if o == "ties": k["tie_method"] = str(r.choice(["breslow", "exact", "efron"]))
        if o == "strata": k["strata"] = r.integers(0, 2, n)[i]
        if o == "fixed": k["fixed"] = ["coef", 0, .3]
    return f"{dist} {fam}".strip(), " ".join(kind), k

def case(area, seed):
    r = np.random.default_rng([361, zlib.crc32(area.encode()), seed])
    name, kind, k = (one_sample if area.startswith("one") else tvc if area == "tvc" else regression)(area, r)
    return name, kind, plain(k)

class Late(BaseException): pass
def late(*_): raise Late

def call(s, area, name, k):
    """The fit and its arguments; those it does not take are left out."""
    k = {a: (np.array(v) if isinstance(v, list) and a not in ("fixed", "init", "e") else v) for a, v in k.items()}
    if area.startswith("one"):
        d = getattr(s, name); names = list(d.parameter_names); f = d.fit
        if "fixed" in k: j, v = k["fixed"]; k["fixed"] = {names[j % len(names)]: v}
        if "init" in k: k["init"] = [k["init"]] * len(names)
    else:
        *dist, fam = name.split(); d = getattr(s, dist[0]) if dist else None
        if fam == "Frailty": f = s.Frailty(d, family=k.pop("family", "gamma"))
        elif fam == "AcceleratedLife": f = s.AcceleratedLife(d, s.life_models.Linear)
        elif d is not None: f = getattr(s, fam)(d)
        else: f = getattr(s, fam)
        base = list(d.parameter_names) if d is not None else []; q = np.shape(k["Z"])[1]
        f = f.fit_tvc if area == "tvc" else f.fit
        if "fixed" in k: w, j, v = k["fixed"]; k["fixed"] = {base[j % len(base)] if w == "base" and base else f"coef_{j % q}": v}
        if "init" in k and base: k["init"] = [k["init"][0]] * len(base) + [k["init"][1]] * q
        if "covariates" in k: extra = list(base) + (["lfp_p"] if fam == "MixtureCure" else []); k["covariates"] = {p: ([0] if a <= k["covariates"] else []) for a, p in enumerate(extra)}
    takes = inspect.signature(f).parameters
    open_ = any(p.kind is p.VAR_KEYWORD for p in takes.values())
    out = {a: v for a, v in k.items() if a in takes or (open_ and a in ("fixed", "center"))}
    if "w" in k and "w" not in out and "n" in takes and "n" not in out: pass
    return f, out, sorted(set(k) - set(out))

def made(f, args, k):
    """The fit; a start or a held parameter that was asked by a wrong name or
    length is asked again by the names that the model says it has."""
    try: return f(**args), args
    except ValueError as e:
        said = re.search(r"(?:parameters? (?:are |\()|needs \d+: )(\[[^\]]*\])", str(e))
        if not said or not ({"init", "fixed"} & set(args)): raise
        names = ast.literal_eval(said[1]); args = dict(args)
        if "`init`" in str(e): v = k["init"]; v = v if isinstance(v, list) else [v, 0.0]; args["init"] = [v[1] if "coef" in q else 0.4 if q in ("f0", "lfp_p") else 1e-3 if q == "gamma" else v[0] for q in names]
        else: w, j, v = [*k["fixed"]] if len(k["fixed"]) == 3 else ["", *k["fixed"]]; args["fixed"] = {names[j % len(names)]: v if names[j % len(names)] not in ("f0", "lfp_p") else .5}
        return f(**args), args

def quiet(g):
    t = time.time()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try: signal.alarm(60); v = g(); v = np.concatenate([np.ravel(np.asarray(u, float)) for u in v.values()]) if isinstance(v, dict) else np.ravel(np.asarray(v, float)); v = v.tolist()
        except Late: v = "LATE"
        except Exception as e: v = "ERR " + type(e).__name__ + ": " + str(e)[:200]
        finally: signal.alarm(0)
    return [v, round(time.time() - t, 2), [str(w.message)[:160] for w in said if w.category is not DeprecationWarning]]

def loglik(m):
    for a, sign in (("neg_ll", -1), ("_neg_ll", -1), ("log_likelihood", 1), ("log_partial_likelihood", 1)):
        try: v = getattr(m, a, None)
        except Exception: continue
        if v is None: continue
        try:
            with warnings.catch_warnings(): warnings.simplefilter("ignore"); v = sign * float(v() if callable(v) else v)
            return v
        except Exception: continue
    return None

def fit(s, area, seed):
    name, kind, k = case(area, seed); rec = {}; start = time.time()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            f, args, left = call(s, area, name, k); rec["left"] = left
            signal.alarm(LIMIT); start = time.time(); m, args = made(f, args, k); signal.alarm(0); took = time.time() - start
        except Late: return name, kind, LIMIT, {"late": True}, None
        except Exception as e:
            signal.alarm(0); tb = [q for q in traceback.extract_tb(e.__traceback__)]; mine = [q for q in tb if "surpyval" in q.filename]
            at = lambda q: q.filename.split("surpyval/", 1)[-1] + ":" + q.name
            return name, kind, time.time() - start, dict(left=rec.get("left"), error=type(e).__name__, value=isinstance(e, ValueError), text=str(e)[:600], raised=at(tb[-1]), ours=at(mine[-1]) if mine else None, rule=[at(q) for q in mine[-4:]]), None
    rec["warned"] = sorted({v.category.__name__ + ": " + str(v.message)[:300] for v in said if v.category not in (DeprecationWarning, RuntimeWarning) and "Output seems" not in str(v.message)})
    rec["maximum"] = str(getattr(m, "maximum", None)); rec["ll"] = loglik(m); rec["penalised"] = "penalizer" in args or "firth" in args
    p = [getattr(m, a, None) for a in ("params", "beta", "coef_")]; p = next((v for v in p if v is not None and not callable(v)), [])
    try: rec["params"] = np.ravel(np.asarray(p, float)).tolist()
    except Exception: rec["params"] = []
    rec["extra"] = [float(v) if np.size(v) == 1 and v is not None and not callable(v) else None for v in (getattr(m, a, None) for a in ("gamma", "lfp_p", "f0", "theta"))]
    fun = getattr(getattr(m, "res", None), "fun", None); rec["fun"] = float(fun) if fun is not None and np.size(fun) == 1 else None
    return name, kind, took, rec, (m, args)

def ask(area, seed, m, args):
    x = np.asarray(args.get("xr", args.get("x")), float); q = float(np.median(np.where(np.isfinite(x), x, 1.0)))
    n = x.shape[0]; one = area.startswith("one"); z = [] if one else [np.asarray(args["Z"], float).mean(axis=0)]
    out = {}
    if hasattr(m, "standard_errors"): out["se"] = quiet(lambda: m.standard_errors())
    for a in ("cb",):
        if hasattr(m, a): out["sf wald"] = quiet(lambda: m.cb(np.array([q]), *z)) if one else quiet(lambda: m.cb(np.array([q]), z[0]))
    out["sf"] = quiet(lambda: m.sf(np.array([q]), *z))
    if seed % 8 == 0 and n <= 45 and hasattr(m, "cb") and not args.get("penalizer"): out["sf lr"] = quiet(lambda: m.cb(np.array([q]), *z, method="lr"))
    return out

if __name__ == "__main__":
    what, area = sys.argv[1:3]
    if what == "show": np.set_printoptions(threshold=sys.maxsize); print(*case(area, int(sys.argv[3])), sep="\n"); sys.exit()
    import surpyval as s
    signal.signal(signal.SIGALRM, late); s.Weibull.fit([1.0, 2.0, 3.0]); print(s.__file__, flush=True)
    with open(sys.argv[5], "w") as f:
        for seed in range(int(sys.argv[3]), int(sys.argv[4])):
            name, kind, took, rec, m = fit(s, area, seed)
            if m: rec["ask"] = ask(area, seed, *m)
            f.write(json.dumps([area, seed, name, kind, round(took, 2), rec], default=str) + "\n"); f.flush()
