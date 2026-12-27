"""Settle conflicts in the list _READ of utils/theorems.py: each page of either side, with the entry
that has all of the other's theorems; stops where neither has."""

import re, ast, sys

f = "surpyval/utils/theorems.py"
s = open(f).read()
p = re.compile(
    r"<<<<<<< [^\n]*\n(.*?)(?:\|\|\|\|\|\|\| [^\n]*\n.*?)?=======\n(.*?)>>>>>>> [^\n]*\n",
    re.S,
)


def named(e):
    out = set()
    for part in e.split(";"):
        m = re.match(r"\s*(Lemma|Corollary|Proposition|Theorem)?\s*(.*)", part)
        kind = m[1] or "Theorem"
        for tok in re.split(r",\s*", m[2].strip()):
            r = re.fullmatch(r"([A-Z]?)(\d+)-\1(\d+)", tok)
            out |= (
                {(kind, f"{r[1]}{k}") for k in range(int(r[2]), int(r[3]) + 1)}
                if r
                else {(kind, tok)}
            )
    return out


def join(m):
    a, b = (ast.literal_eval("{" + x + "}") for x in (m[1], m[2]))
    out = dict(a)
    for k, v in b.items():
        if k not in out:
            out[k] = v
            continue
        x, y = named(out[k]), named(v)
        if x >= y:
            continue
        if y >= x:
            out[k] = v
            continue
        print(
            "BOTH",
            k,
            "|",
            out[k],
            "|",
            v,
            "| only ours",
            sorted(x - y),
            "| only theirs",
            sorted(y - x),
        )
        sys.exit(1)
    line = lambda k, v: f'    "{k}": "{v}",\n'
    return "".join(
        (
            line(k, v)
            if len(line(k, v)) < 81
            else f'    "{k}": (\n        "{v}"\n    ),\n'
        )
        for k, v in sorted(out.items())
    )


s = p.sub(join, s)
open(f, "w").write(s)
print("read: joined")
