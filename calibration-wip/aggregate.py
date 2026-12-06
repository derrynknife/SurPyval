"""Build survey/parametric_calibration.json: the new study's cells, the existing studies' cells,
and the refused / not-offered / not-studied cells."""
import json, glob, os, sys
sys.path.insert(0, "/home/user/wt-cal-study")
from surpyval.tests.calibration import test_coverage_plain_families as S
import surpyval as sp

PR = {"study": None, "refusals": 1582}
PR.update(json.load(open("prs.json")) if os.path.exists("prs.json") else {})
XFAIL = json.load(open("xfail.json")) if os.path.exists("xfail.json") else {}
FILE = "surpyval/tests/calibration/test_coverage_plain_families.py"
TEST = {"wald": "test_wald_coverage", "lr": "test_likelihood_ratio_coverage", "bootstrap": "test_bootstrap_coverage"}
out = []
seen = set()
for f in sorted(glob.glob("cells/*.json")):
    for c in json.load(open(f)):
        prob = f.endswith("-probability.json")
        key = f"{c['family']}|{c['censoring']}|{c['method']}|{c['target']}|{c['level']}"
        note = XFAIL.get(key, "")
        status = "pass" if c["ok"] else ("xfail" if note else "fail")
        if c.get("rule") == "at least":
            note = (note + " " if note else "") + "rule: coverage at least the level (less the tolerance)"
        if prob:
            note = (note + " " if note else "") + "exact coverage by enumeration of the counts, no simulation"
        if c.get("no_bound"):
            note = (note + " " if note else "") + f"no bound (nan or raised) in {c['no_bound']:.4f} of replicates, counted as misses"
        out.append({"family": c["family"], "method": c["method"], "target": c["target"], "censoring": c["censoring"],
                    "n": c["n"], "level": c["level"], "reps": c["reps"], "coverage": c["coverage"],
                    "lower_miss": c["lower_miss"], "upper_miss": c["upper_miss"], "tolerance": c["tolerance"],
                    "status": status,
                    "study": f"{FILE}::" + ("test_probability_models" if prob else TEST[c["method"]]) + f"[{c['family']}" + ("]" if prob else f"-{c['censoring']}]"),
                    "pr": PR["study"], "note": note})
        seen.add((c["family"], c["method"], c["target"], c["censoring"]))

def add(family, method, target, censoring, status, note, n=None, level=0.95, reps=None, study=None, pr=None, coverage=None, tol=None):
    out.append({"family": family, "method": method, "target": target, "censoring": censoring, "n": n, "level": level,
                "reps": reps, "coverage": coverage, "lower_miss": None, "upper_miss": None, "tolerance": tol,
                "status": status, "study": study, "pr": pr, "note": note})

# ---- existing studies (not re-run here: settings and status from the files on dev) ----
C = "surpyval/tests/calibration/"
def existing(fam, meth, targets, n, reps, study, status="pass", note="", level=0.95, tol=None, cens="right"):
    for t in targets:
        add(fam, meth, t, cens, status, ("existing study on dev, not re-run for this survey; coverage is in its docstring. " + note).strip(),
            n=n, level=level, reps=reps, study=study, tol=tol)
sf3 = ["sf@0.1", "sf@0.5", "sf@0.9"]
low = ["sf@0.1 (one-sided lower)", "sf@0.5 (one-sided lower)", "sf@0.9 (one-sided lower)"]
for fam in ("Weibull", "LogNormal"):
    P = [f"param:{p}" for p in getattr(sp, fam).parameter_names]
    existing(fam, "wald", P + sf3 + low + ["quantile@0.1", "mean"], 100, 1000, C + f"test_coverage_parametric.py::test_wald_coverage[{fam}]", tol=0.0307)
    existing(fam, "lr", P + sf3 + low, 100, 300, C + f"test_coverage_parametric.py::test_likelihood_ratio_coverage[{fam}]", tol=0.0477)
    for n in (30, 100, 300):
        for level, tol in ((0.90, 0.0736), (0.95, 0.0562)):
            st = "xfail" if (fam, n) == ("LogNormal", 30) else "pass"
            existing(fam, "bootstrap", P + sf3 + ["quantile@0.1", "quantile@0.5", "quantile@0.9"], n, 200,
                     C + f"test_coverage_bootstrap.py::test_bootstrap_coverage[{fam}-{n}]", status=st, level=level, tol=tol,
                     note="strict xfail of the whole design: the 95% quantile_cb on the 10% quantile covered 0.890 (tolerance 0.894 to 1)" if st == "xfail" else "")
for fam, f, wald_status in (("GeneralizedGamma", "test_coverage_generalized_gamma.py::test_{}", "pass"),
                            ("Gompertz", "test_coverage_new_families.py::test_{}[Gompertz]", "pass"),
                            ("InverseGaussian", "test_coverage_new_families.py::test_{}[InverseGaussian]", "pass"),
                            ("GeneralizedF", "test_coverage_new_families.py::test_{}[GeneralizedF]", "xfail")):
    P = [f"param:{p}" for p in getattr(sp, fam).parameter_names]
    existing(fam, "wald", P + sf3 + low + ["quantile@0.1", "mean"], 200, 1000, C + f.format("wald_coverage"), status=wald_status, tol=0.0307,
             note="strict xfail of the whole study, #1444: the Wald bounds on mu, sigma and the mean cover 0.912, 0.865 and 0.838 at n = 200" if wald_status == "xfail" else "")
    existing(fam, "lr", P, 200, 300, C + f.format("likelihood_ratio_coverage"), tol=0.0477)

# ---- refused / not-offered / not-studied ----
ALL_T = lambda fam: [f"param:{p}" for p in getattr(sp, fam).parameter_names] + [f"{on}@{p}" for on in S.ON for p in S.PROBS] + ["quantile@0.1", "quantile@0.5", "mean", "rmst", "mrl", "cs"]
REF = PR["refusals"]
fams = list(S.FAMILIES) + ["GeneralizedF"]
for fam in fams:
    F = S.FAMILIES.get(fam)
    discrete = bool(F and F.discrete)
    for method in S.METHODS:
        for t in ALL_T(fam):
            for cens in ("complete", "right"):
                if (fam, method, t, cens) in seen:
                    continue
                if fam == "Uniform" and cens == "right":
                    add(fam, method, t, cens, "not-offered", "Uniform.fit (MLE) refuses censored data, pointing to how='MPS', 'MPP' or 'MSE'"); continue
                if fam == "Uniform" and method == "wald":
                    add(fam, method, t, cens, "refused", "no parameter covariance by design (#460), so no Wald bound; the refusal now says to use method='lr' or 'bootstrap'", pr=REF); continue
                if discrete and method == "bootstrap":
                    add(fam, method, t, cens, "refused", "bootstrap bounds are for continuous distributions; the refusal says to use 'wald' or 'lr'" + (" (quantile_cb's refusal now says the same)" if t.startswith("quantile") else ""), pr=REF if t.startswith("quantile") else None); continue
                if discrete and t == "rmst":
                    add(fam, method, t, cens, "refused", "rmst_cb is not available for a discrete distribution; the refusal gives the sum of sf to use"); continue
                if method == "bootstrap" and t in ("mean", "cs"):
                    add(fam, method, t, cens, "refused", f"{t}_cb has no bootstrap bound; the refusal now says to use 'wald' or 'lr', or the percentiles of the refits of bootstrap()", pr=REF); continue
                if fam in ("Beta", "Beta4") and cens == "right":
                    add(fam, method, t, cens, "not-studied", "left out for cost: studied on complete data only"); continue
                why = "left out for cost (see the study's docstring and DECISIONS.md, 5 Dec 2026)"
                if fam == "GeneralizedF":
                    why = "left out for cost: 4 to 8 s a Wald replicate and over 40 s a likelihood-ratio bound on a function; " + ("its parameters, sf, B10 and mean are in test_coverage_new_families (see those cells)" if cens == "right" else "no study on complete data")
                add(fam, method, t, cens, "not-studied", why)
for fam in ("Bernoulli", "Binomial"):
    for t in ("cb (sf, ff, Hf, hf, df)", "quantile", "mean", "rmst", "mrl", "cs"):
        add(fam, "wald/lr/bootstrap", t, "complete", "refused", "a probability model's one bound is param_cb('p'); the refusal says so and how to bound 1 - p")
    add(fam, "bootstrap", "param:p", "complete", "refused", "'method' must be one of 'exact', 'wald', 'lr' or 'jeffreys'")
    add(fam, "any", "param:p", "right", "not-offered", "Bernoulli.fit takes no censoring" if fam == "Bernoulli" else "not studied: a censored count")
os.makedirs("survey", exist_ok=True)
json.dump(out, open("survey/parametric_calibration.json", "w"), indent=1)
from collections import Counter
print(len(out), Counter(c["status"] for c in out))
