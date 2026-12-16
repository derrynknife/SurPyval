# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
"""Compare before/ and after/ records: one row per changed element.

python compare.py  -> changes.csv, summary printed
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
TOL = 1e-6


def flat(v, path=""):
    """[(path, float or str)] of an encoded value."""
    out = []
    if isinstance(v, dict):
        if "f" in v:
            out.append((path, float.fromhex(v["f"])))
        elif "a" in v:
            shape = v["s"]
            vals = v["v"]
            for i, x in enumerate(vals):
                if isinstance(x, str):
                    x = float.fromhex(x)
                    out.append((f"{path}[{_idx(i, shape)}]", x))
                else:
                    out += flat(x, f"{path}[{_idx(i, shape)}]")
        elif "l" in v:
            for i, x in enumerate(v["l"]):
                out += flat(x, f"{path}.{i}")
        elif "d" in v:
            for k, x in v["d"]:
                out += flat(x, f"{path}.{k}")
        elif "o" in v:
            out.append((path, "repr:" + v.get("r", "")))
        elif "pd" in v:
            out += flat(v["v"], path)
        else:
            out.append((path, json.dumps(v)))
    elif isinstance(v, (int, bool)) or v is None:
        out.append((path, v))
    elif isinstance(v, str):
        out.append((path, v))
    return out


def _idx(i, shape):
    idx = []
    for s in reversed(shape):
        idx.append(i % s if s else 0)
        i //= s if s else 1
    return ",".join(map(str, reversed(idx)))


def measure(a, b):
    """Rule (d)'s difference: logit of a probability, log of a positive
    value, else relative to max(1, |a|)."""
    if 0 < a < 1 and 0 < b < 1:
        return abs(math.log(a / (1 - a)) - math.log(b / (1 - b)))
    if a > 0 and b > 0:
        return abs(math.log(b / a))
    return abs(a - b) / max(1.0, abs(a))


def ulps(a, b):
    if a == b:
        return 0
    return abs(a - b) / math.ulp(max(abs(a), abs(b)))


def main():
    rows = []
    stats = defaultdict(Counter)
    calls_total = Counter()
    skipped, missing = [], []
    for fb in sorted((HERE / "before").glob("*.json")):
        fa = HERE / "after" / fb.name
        B = json.loads(fb.read_text())
        if not fa.exists():
            missing.append(B["case"])
            continue
        A = json.loads(fa.read_text())
        if B.get("skipped"):
            skipped.append(B["case"])
            continue
        if not B.get("done") or not A.get("done"):
            missing.append(B["case"] + " (incomplete)")
        for key, rb in B["calls"].items():
            ra = A["calls"].get(key)
            label, alpha, side, fname, event = key.split("|")
            calls_total[alpha] += 1
            if ra is None:
                stats[alpha]["missing"] += 1
                continue
            wb, wa = rb.get("w", []), ra.get("w", [])
            wb_m = sorted(m for _, m, _ in wb)
            wa_m = sorted(m for _, m, _ in wa)
            base = dict(
                case=B["case"],
                bound=label,
                alpha=alpha,
                side=side,
                fn=fname,
                event=event,
            )
            if rb.get("timeout") or ra.get("timeout"):
                stats[alpha]["timeout"] += 1
                rows.append(
                    dict(
                        base,
                        elem="",
                        before="timeout" if rb.get("timeout") else "",
                        after="timeout" if ra.get("timeout") else "",
                        kind="timeout",
                    )
                )
                continue
            if rb.get("exc") or ra.get("exc"):
                if rb.get("exc") != ra.get("exc"):
                    stats[alpha]["exc-changed"] += 1
                    rows.append(
                        dict(
                            base,
                            elem="",
                            before=str(rb.get("exc")),
                            after=str(ra.get("exc")),
                            kind="exception",
                        )
                    )
                else:
                    stats[alpha]["exc-same"] += 1
                continue
            fbv, fav = flat(rb.get("v")), flat(ra.get("v"))
            warn = wb_m != wa_m
            if warn:
                stats[alpha]["warning-changed"] += 1
            call_kind = "same"
            two = side == "two-sided"
            # pair roles for a two-sided call: lo/hi by the old values
            pairs = {}
            if two:
                for p, v in fbv:
                    if isinstance(v, float) and p.endswith("]"):
                        stem = (
                            p[: p.rfind(",")]
                            if "," in p
                            else p[: p.rfind("[")]
                        )
                        pairs.setdefault(stem, []).append((p, v))
            role = {}
            for stem, items in pairs.items():
                if len(items) == 2:
                    (p0, v0), (p1, v1) = items
                    if v0 <= v1 or math.isnan(v0) or math.isnan(v1):
                        role[p0], role[p1] = "lo", "hi"
                    else:
                        role[p0], role[p1] = "hi", "lo"
            changed_beyond = False
            for (p, vb), (p2, va) in zip(fbv, fav):
                if p != p2:
                    rows.append(
                        dict(
                            base,
                            elem=p,
                            before="shape",
                            after="shape",
                            kind="shape",
                        )
                    )
                    changed_beyond = True
                    continue
                if not (isinstance(vb, float) and isinstance(va, float)):
                    if vb != va:
                        rows.append(
                            dict(
                                base, elem=p, before=vb, after=va, kind="text"
                            )
                        )
                        changed_beyond = True
                    continue
                if vb == va or (math.isnan(vb) and math.isnan(va)):
                    continue
                if call_kind == "same":
                    call_kind = "ulp"
                cat = None
                if math.isnan(va) != math.isnan(vb):
                    cat = "becomes-nan" if math.isnan(va) else "nan-to-number"
                elif math.isinf(va) != math.isinf(vb):
                    cat = "becomes-inf" if math.isinf(va) else "inf-to-number"
                u = ulps(vb, va) if cat is None else math.inf
                d = measure(vb, va) if cat is None else math.inf
                if cat is None and u <= 1:
                    continue
                if cat is None and d <= TOL:
                    if call_kind in ("same", "ulp"):
                        call_kind = "within-tol"
                    # still record inward moves at 1e-10
                r = role.get(p) if two else side
                direction = ""
                if cat is None and r in ("lo", "lower"):
                    direction = "inward" if va > vb else "outward"
                elif cat is None and r in ("hi", "upper"):
                    direction = "inward" if va < vb else "outward"
                beyond = cat is not None or d > TOL
                if beyond:
                    changed_beyond = True
                if beyond or direction == "inward" or alpha == "1e-10":
                    rows.append(
                        dict(
                            base,
                            elem=p,
                            before=repr(vb),
                            after=repr(va),
                            kind=cat
                            or ("beyond-tol" if d > TOL else "within-tol"),
                            d=f"{d:.3g}",
                            ulps=f"{u:.3g}",
                            direction=direction,
                            warn_before="; ".join(wb_m)[:300] if warn else "",
                            warn_after="; ".join(wa_m)[:300] if warn else "",
                        )
                    )
            if changed_beyond:
                stats[alpha]["beyond-tol"] += 1
            stats[alpha][call_kind] += 1
            if warn and not changed_beyond:
                rows.append(
                    dict(
                        base,
                        elem="",
                        before="; ".join(wb_m)[:300],
                        after="; ".join(wa_m)[:300],
                        kind="warning-only",
                    )
                )
    fields = [
        "case",
        "bound",
        "alpha",
        "side",
        "fn",
        "event",
        "elem",
        "before",
        "after",
        "kind",
        "d",
        "ulps",
        "direction",
        "warn_before",
        "warn_after",
    ]
    with open(HERE / "changes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("skipped:", skipped)
    print("missing/incomplete:", missing)
    for a in sorted(calls_total, key=float, reverse=True):
        print(a, calls_total[a], dict(stats[a]))


if __name__ == "__main__":
    main()
