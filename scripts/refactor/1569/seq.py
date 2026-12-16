# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
import csv
import json
import sys

sys.path.insert(0, ".")
import compare

L = ["0.05", "0.01", "1e-06", "1e-08", "1e-10", "1e-12", "1e-14"]
rows = list(csv.DictReader(open("classified.csv")))
want = [
    r
    for r in rows
    if r["alpha"] == "1e-10"
    and r["kind"] in ("beyond-tol",)
    and r["class"] != "crit-correction"
    and r["case"] not in ("Beta4", "ExcessHazard")
]
want += [
    r
    for r in rows
    if r["alpha"] == "1e-10"
    and r["kind"] == "within-tol"
    and r["direction"] == "inward"
]
J = {}


def val(tree, case, key, elem):
    if (tree, case) not in J:
        J[(tree, case)] = json.load(open(f"{tree}/{case}.json"))
    rec = J[(tree, case)]["calls"].get(key, {})
    if rec.get("timeout"):
        return "T/O"
    if "v" not in rec:
        return "exc"
    v = dict(compare.flat(rec["v"])).get(elem)
    return f"{v:.10g}" if isinstance(v, float) else v


for r in want:
    print(
        f"{r['case']} {r['bound']} {r['side']} {r['fn']} {r['elem']} ({r['kind']},{r['direction']},d={r['d']})"
    )
    for tree in ("before", "after"):
        print(
            "  ",
            tree[:3],
            " ".join(
                str(
                    val(
                        tree,
                        r["case"],
                        "|".join(
                            [r["bound"], a, r["side"], r["fn"], r["event"]]
                        ),
                        r["elem"],
                    )
                )
                for a in L
            ),
        )
