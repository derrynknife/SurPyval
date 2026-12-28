"""python diff.py [AREA..]: what new/ does worse than old/."""
import collections, glob, json, os, re, sys
import numpy as np
def load(d):
    out = {}
    for f in glob.glob(d + "/[ort]*.*"):
        for l in open(f):
            try: q = json.loads(l)
            except ValueError: continue
            out[q[0], q[1]] = q[2:]
    return out
A, B = load("old"), load("new"); S = collections.defaultdict(list); C = collections.Counter(); only = sys.argv[1:]
RESAMPLED = ("BuckleyJames", "RankAFT", "FineGray", "CoxFrailty", "ProportionalOdds", "CoxMixedEffects", "IntervalCoxPH", "RecurrentCoxFrailty", "QuantileRegression")
TOLD = ("local maximum", "no finite maximum", "unverified")
short = lambda t: re.sub(r"[-\d.e+]+", "#", t)[:80]
def par(r): return [f"{v:.6g}" for v in r["params"][:6]] + [v if v is None else f"{v:.5g}" for v in r["extra"] if v not in (None, 0.0, 1.0)]
for k in sorted(A.keys() & B.keys()):
    if only and k[0] not in only: continue
    (n, kind, ta, a), (_, _, tb, b) = A[k], B[k]; key = f"{k[0]} {k[1]} {n} [{kind}]"; C["pairs"] += 1; C["s old"] += ta; C["s new"] += tb
    if a.get("left") != b.get("left"): S["0 OTHER ARGUMENTS"].append((key, a.get("left"), b.get("left")))
    if tb > 10 and tb > 3 * ta: S["7 SLOW fit"].append((key, ta, tb, b.get("maximum") or b.get("error") or "late", a.get("maximum") or a.get("error")))
    if a.get("late") or b.get("late"): C["late old" if a.get("late") else "late new"] += 1; continue
    ea, eb = a.get("error"), b.get("error")
    if eb:
        if ea:
            C["both raise"] += 1
            if not b["value"] and eb != "NotAvailable" and a["value"]: S["2 OTHER ERROR"].append((key, ea, eb, b["text"][:160], b["raised"]))
            continue
        if eb == "NoFiniteMaximumError" or b["value"]: S["1 REFUSED NOW, was " + a["maximum"]].append((key, b["rule"][-1], b["text"][:230], "ll", a["ll"], par(a)))
        else: S["2 RAISES NOW"].append((key, eb, b["text"][:200], b["raised"], b["ours"], a["maximum"]))
        continue
    if ea: C["fitted now"] += 1; C["  of these " + b["maximum"]] += 1; continue
    C[f"{a['maximum']} -> {b['maximum']}"] += 1
    x, y = a["ll"], b["ll"]; other = any(h in kind for h in ("MPS", "MSE", "MPP", "MOM", "heuristic", "rr", "turnbull", "on_d")); pen = a["penalised"]
    told = b["maximum"] in TOLD or any("igher" in w or "not reach" in w for w in b["warned"])
    p, q = (np.array([v if v is not None else 0 for v in r["params"] + r["extra"]], float) for r in (a, b))
    with np.errstate(all="ignore"): same = p.shape == q.shape and bool(np.all((np.abs(p - q) <= 1e-3 * np.maximum(np.abs(p), np.abs(q)) + 1e-9) | (np.isnan(p) & np.isnan(q)) | (p == q)))
    if x is not None and y is not None and not other and not pen:
        slack = 1e-6 * max(1, abs(x) * 1e-3)
        if (y != y and x == x) or x - y > slack: S["3 LOWER" + (", told" if told else ", SILENT")].append((key, f"{x - y:.3g}", x, y, a["maximum"], b["maximum"], par(a), par(b)))
        elif y - x > slack: C["higher"] += 1
    elif not same and not pen: S["3b MOVED, another method" if other else "3b MOVED, no likelihood"].append((key, par(a), par(b), a["fun"], b["fun"], [w[:90] for w in b["warned"]]))
    elif not same and pen: S["3c MOVED, penalised"].append((key, par(a), par(b), x, y, a["fun"], b["fun"]))
    if a["warned"] and not b["warned"]: S[f"4 WARNING LOST {a['maximum']} -> {b['maximum']}"].append((key, x, y, a["warned"][0][:170], "same" if same else "moved"))
    fine = b["maximum"] != "no finite maximum"
    for w in a.get("ask", {}):
        if w == 'sf wald' and any(q in n for q in RESAMPLED) and not isinstance(b.get('ask', {}).get(w, [''])[0], str): C['resampled bounds, not compared'] += 1; continue
        (u, tu, wu), (v, tv, wv) = a["ask"][w], b.get("ask", {}).get(w, ["GONE", 0, []])
        if tv > 10 and tv > 3 * tu: S["7 SLOW " + w].append((key, tu, tv, b["maximum"], u if isinstance(u, str) else "", v if isinstance(v, str) else ""))
        if isinstance(u, str): continue
        if isinstance(v, str): S[f"5 {w} RAISES NOW" + ("" if fine else " (no finite maximum)")].append((key, v[:230], str(u)[:80])); continue
        u, v = np.array(u, float), np.array(v, float)
        if u.shape != v.shape: S[f"5 {w} SHAPE"].append((key, u.tolist(), v.tolist())); continue
        if np.any(np.isnan(v) & ~np.isnan(u)): S[f"5 {w} NAN NOW" + ("" if fine else " (no finite maximum)")].append((key, a["maximum"], b["maximum"], np.round(u, 5).tolist(), np.round(v, 5).tolist(), wv[:1], "same" if same else "moved")); continue
        with np.errstate(all="ignore"): off = np.abs(u - v) > .01 * np.maximum(np.maximum(np.abs(u), np.abs(v)), 1e-9)
        if same and fine and np.any(off & (u != v) & ~np.isnan(u)): S[f"6 {w} DIFFERS"].append((key, a["maximum"], b["maximum"], u.tolist(), v.tolist(), wv[:1]))
        elif same: C["alike " + w] += 1
print(*[f"{k}: {round(v)}" for k, v in sorted(C.items())], sep="\n"); show = int(os.environ.get("SHOW", 8)); pick = os.environ.get("PICK", "")
for k in sorted(S):
    if not k.startswith(pick): continue
    print("==", k, len(S[k])); 
    for q in S[k][:show]: print("    ", str(q)[:int(os.environ.get("WIDE", 480))])
