"""python cmp.py RELEASE_FILES.. -- DEV_FILES..: what dev does worse."""

import collections, json, re, sys

i = sys.argv.index("--")


def load(fs):
    d = {}
    for f in fs:
        for l in open(f):
            q = json.loads(l)
            d[(f.split("/")[-1].split(".")[0], q[0])] = q[1:]
    return d


A, B = load(sys.argv[1:i]), load(sys.argv[i + 1 :])
S = collections.defaultdict(list)
C = collections.Counter()
show = 400
short = lambda t: re.sub(r"[-\d.e+]+", "#", t)[:90]
for k in sorted(A.keys() & B.keys()):
    (n, kind, ta, a), (_, _, tb, b) = A[k], B[k]
    C["pairs"] += 1
    C["seconds 0.36"] += ta
    C["seconds dev"] += tb
    key = (*k, n, kind)
    if tb > 10 and tb > 3 * ta:
        S["4 SLOW"].append(
            (key, ta, tb, b.get("maximum") or b.get("error") or "late")
        )
    if "late" in a or "late" in b:
        C[
            "late "
            + (
                "both"
                if a.get("late") and b.get("late")
                else "0.36" if a.get("late") else "dev"
            )
        ] += 1
        if b.get("late") and not a.get("late"):
            S["4 LATE NOW"].append(
                (key, ta, a.get("maximum") or a.get("error"))
            )
        continue
    if "error" in b:
        if "error" in a:
            C["both raise"] += 1
            if a["error"] == "NoFiniteMaximumError" != b["error"] or (
                b["inside"] is False and a["inside"]
            ):
                S["1c OTHER ERROR"].append(
                    (
                        key,
                        a["error"],
                        b["error"],
                        b["text"][:200],
                        b["raised"],
                        b["ours"],
                    )
                )
            continue
        if b["error"] == "NoFiniteMaximumError":
            C["refused now"] += 1
            S["_refused: " + short(b["text"].split(": ", 1)[-1])].append(
                (key, a["maximum"], a["ll"])
            )
            if a["maximum"] in ("verified",):
                S["1b REFUSED, WAS VERIFIED"].append(
                    (key, a["maximum"], a["ll"], b["text"][:300])
                )
            elif a["maximum"] in ("not proven",):
                S["1b refused, was not proven"].append(
                    (key, a["maximum"], a["ll"], b["text"][:300])
                )
            continue
        S["1 RAISES: " + b["error"] + " " + b["raised"]].append(
            (
                key,
                a["maximum"],
                a["ll"],
                b["text"][:300],
                b["inside"],
                b["ours"],
            )
        )
        continue
    if "error" in a:
        C["fitted now"] += 1
        continue
    C[f"{a['maximum']} -> {b['maximum']}"] += 1
    x, y = a["ll"], b["ll"]
    if (
        isinstance(x, float)
        and isinstance(y, float)
        and kind.split()[0] not in ("MPS", "MSE", "MPP", "MOM")
    ):
        if x != y and not y > x - 1e-6 * max(1, abs(x) * 1e-3) and x == x:
            told = b["maximum"] in (
                "local maximum",
                "no finite maximum",
                "unverified",
            )
            S["2 LOWER" + (", told" if told else "")].append(
                (
                    key,
                    x - y,
                    x,
                    y,
                    a["maximum"],
                    b["maximum"],
                    a["params"][:4],
                    b["params"][:4],
                )
            )
        elif y > x + 1e-6 * max(1, abs(x) * 1e-3):
            C["higher"] += 1
    if (
        kind.split()[0] in ("MPS", "MSE", "MPP")
        and isinstance(a["fun"], float)
        and isinstance(b["fun"], float)
        and b["fun"] > a["fun"] + 1e-7 * max(1, abs(a["fun"]))
    ):
        S["2 WORSE BY ITS OWN MEASURE"].append(
            (
                key,
                a["fun"],
                b["fun"],
                a["params"][:4],
                b["params"][:4],
                [w[:80] for w in b["warned"]],
            )
        )
    if (
        kind.split()[0] == "MOM"
        and a["params"] != b["params"]
        and max(
            [
                abs(p - q) / max(abs(p), 1e-300)
                for p, q in zip(a["params"], b["params"])
            ]
            or [0]
        )
        > 1e-3
    ):
        S["2 MOM MOVED"].append(
            (
                key,
                a["params"][:4],
                b["params"][:4],
                [w[:80] for w in a["warned"]],
                [w[:80] for w in b["warned"]],
            )
        )
    wa = [
        w
        for w in a["warned"]
        if "Output seems" not in w and "RuntimeWarning" not in w
    ]
    wb = [
        w
        for w in b["warned"]
        if "Output seems" not in w and "RuntimeWarning" not in w
    ]
    if wa and not wb:
        S["3 WARNING GONE: " + a["maximum"] + " -> " + b["maximum"]].append(
            (key, x, y, wa[0][:160], b["params"][:4])
        )
    if isinstance(y, str) and not isinstance(x, str) or (y != y and x == x):
        S["2 NO LOGLIK"].append((key, x, y, b["maximum"]))
    for f in ("sf", "cb", "text"):
        if isinstance(b.get(f), str) and not isinstance(a.get(f), str):
            S["1d " + f + " RAISES NOW"].append(
                (key, a.get("maximum"), b["maximum"], b[f][:200])
            )
print(*[f"{k}: {round(v)}" for k, v in sorted(C.items())], sep="\n")
for k in sorted(S):
    print("==", k, len(S[k]))
    if k[0] != "_":
        for q in S[k][: int(__import__("os").environ.get("SHOW", 6))]:
            print("    ", str(q)[:show])
