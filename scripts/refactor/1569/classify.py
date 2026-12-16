# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
"""Classify each changed element of changes.csv against its critical value's error.

For a bound at a crossing, psi is a smooth function of r = sqrt(crit), so
the move the critical value's correction predicts is
  slope_r * (sqrt(crit_after) - sqrt(crit_before)),
slope_r measured (on rule (d)'s scale: logit / log / relative) by the
after-tree's own values at the neighbouring level(s) of the same call.
ratio = actual / predicted. Writes classified.csv.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from scipy.special import ndtri as z

HERE = Path(__file__).parent
LEVELS = ["0.05", "0.01", "1e-06", "1e-08", "1e-10", "1e-12", "1e-14"]


def crit(a, side, new):
    a = float(a)
    tail = a / 2 if side in ("two-sided", "None") else a
    if new:
        return float(z(min(tail, 1 - tail)) ** 2)
    return float(z(1 - tail) ** 2)


def scale(v, kind):
    if kind == "logit":
        return math.log(v / (1 - v))
    if kind == "log":
        return math.log(v)
    return v


def kind_of(a, b):
    if 0 < a < 1 and 0 < b < 1:
        return "logit"
    if a > 0 and b > 0:
        return "log"
    return "lin"


def flat_map(rec):
    import compare

    return dict(compare.flat(rec.get("v")))


def main():
    import sys

    sys.path.insert(0, str(HERE))
    rows = list(csv.DictReader(open(HERE / "changes.csv")))
    cache = {}

    def after_val(case, key, elem):
        if case not in cache:
            cache[case] = json.loads(
                (HERE / "after" / f"{case}.json").read_text()
            )
        rec = cache[case]["calls"].get(key)
        if not rec or "v" not in rec:
            return None
        return flat_map(rec).get(elem)

    out = []
    for r in rows:
        cls = ""
        ratio = ""
        if r["kind"] in ("within-tol", "beyond-tol") and r["direction"]:
            a, side = r["alpha"], r["side"]
            cb, ca = crit(a, side, False), crit(a, side, True)
            dr = math.sqrt(ca) - math.sqrt(cb)
            vb, va = float(r["before"]), float(r["after"])
            k = kind_of(vb, va)
            actual = scale(va, k) - scale(vb, k)
            i = LEVELS.index(a)
            slopes = []
            for j in (i - 1, i + 1):
                if 0 <= j < len(LEVELS):
                    key = "|".join(
                        [r["bound"], LEVELS[j], side, r["fn"], r["event"]]
                    )
                    vn = after_val(r["case"], key, r["elem"])
                    if (
                        isinstance(vn, float)
                        and math.isfinite(vn)
                        and kind_of(va, vn) == k
                        and vn != va
                    ):
                        rn = math.sqrt(crit(LEVELS[j], side, True))
                        slopes.append(
                            (scale(va, k) - scale(vn, k))
                            / (math.sqrt(ca) - rn)
                        )
            expected_dir = (
                "outward" if ca > cb else ("inward" if ca < cb else "none")
            )
            if slopes and dr != 0:
                preds = [s * dr for s in slopes]
                rats = [actual / p if p else math.inf for p in preds]
                ratio = ";".join(f"{x:.3g}" for x in rats)
                good = any(0.5 <= x <= 2 for x in rats)
            else:
                good = None
            if r["direction"] != expected_dir and expected_dir != "none":
                cls = "against-crit"
            elif good is False:
                cls = "size-off"
            elif good is None:
                cls = "no-slope"
            else:
                cls = "crit-correction"
            r["expected_dir"] = expected_dir
        r["class"] = cls
        r["ratio"] = ratio
        out.append(r)
    fields = list(out[0].keys())
    for f in ("expected_dir", "class", "ratio"):
        if f not in fields:
            fields.append(f)
    with open(HERE / "classified.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
