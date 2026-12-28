import json, glob, re, sys, os

NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def close(a, b, r=1e-6):
    a, b = float(a), float(b)
    return (
        a == b
        or a != a
        and b != b
        or abs(a - b) <= r * max(abs(a), abs(b))
        or max(abs(a), abs(b)) < 1e-12
    )


def text(a, b):
    a, b = (re.sub(r"0x[0-9a-f]+|/tmp/\S+/doc/[ab]/", "", t) for t in (a, b))
    a, b = (re.sub(r"(\.py|>):\d+:", r"\1:", t) for t in (a, b))
    if a == b:
        return False
    if re.sub(r"\s+", " ", NUM.sub("#", a)) != re.sub(
        r"\s+", " ", NUM.sub("#", b)
    ):
        return "words"
    x, y = NUM.findall(a), NUM.findall(b)
    return "numbers" if not all(map(close, x, y)) else False


def flat(v):
    return json.dumps(v)


A, B = sys.argv[1:3]
n = bad = 0
fin = []
err = {0: [], 1: []}
quiet = {0: [], 1: []}
T = [0, 0]
for f in sorted(os.listdir(B)):
    p = os.path.join(A, f)
    if not os.path.exists(p):
        print("missing", f)
        continue
    a, b = ([json.loads(l) for l in open(q)] for q in (p, os.path.join(B, f)))
    if len(a) != len(b):
        print("LENGTH", f, len(a), len(b))
    for u, v in zip(a, b):
        n += 1
        T[0] += u[5]
        T[1] += v[5]
        for k, w in enumerate((u, v)):
            r = any(":raises:" in o for o in w[2])
            s = any(":stderr:" in o for o in w[2])
            if bool(w[4]["err"]) != r:
                err[k].append((w[0], w[1], w[4]["err"][:200]))
            if w[4]["stderr"] and not s:
                quiet[k].append((w[0], w[1], w[4]["stderr"][:300]))
        d = {
            k: text(
                u[4][k] if isinstance(u[4][k], str) else "\n".join(u[4][k]),
                v[4][k] if isinstance(v[4][k], str) else "\n".join(v[4][k]),
            )
            for k in ("out", "show", "err", "stderr")
        }
        d["figs"] = text(flat(u[4]["figs"]), flat(v[4]["figs"]))
        d = {k: q for k, q in d.items() if q}
        if d:
            bad += 1
            print("DIFFERS", u[0], "line", u[1], d)
            for k in d:
                if k == "figs":
                    continue
                x, y = (
                    w[4][k] if isinstance(w[4][k], str) else "\n".join(w[4][k])
                    for w in (u, v)
                )
                X, Y = x.split("\n"), y.split("\n")
                for l in [l for l in X if l not in Y][:6]:
                    print("   -", l[:220])
                for l in [l for l in Y if l not in X][:6]:
                    print("   +", l[:220])
print("cells", n, "differ", bad, "seconds", [round(t) for t in T])
for k, t in enumerate("first second".split()):
    print(t, "errors not marked or marks without:", err[k])
    print(t, "stderr without :stderr: ", len(quiet[k]))
    [print("   ", q) for q in quiet[k]]
