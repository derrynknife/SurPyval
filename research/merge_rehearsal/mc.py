import re, ast, sys

# the table of proofs: every entry of both sides, if that gives a file that can be read and no entry is lost or doubled
p = re.compile(r"<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n", re.S)
f = "surpyval/utils/maximum_check.py"
s = open(f).read()
O = p.sub(lambda m: m[1], s)
T = p.sub(lambda m: m[2], s)


def entries(t):
    out = []
    for n in ast.walk(ast.parse(t)):
        if (
            isinstance(n, ast.Call)
            and getattr(n.func, "id", "") == "ProofEntry"
        ):
            out.append(ast.dump(n))
    return out


want = set(entries(O)) | set(entries(T))
ok = False
J = (
    "    ),\n    ProofEntry(\n",
    "",
    "    ),\n",
    "    ProofEntry(\n",
    '    ),\n    ProofEntry(\n        "ParametricRegressionModel",\n',
    '    ),\n    ProofEntry(\n        "Parametric",\n',
)
for join, first in ((j, k) for k in (1, 2) for j in J):
    t = p.sub(lambda m: m[first] + join + m[3 - first], s)
    try:
        e = entries(t)
    except SyntaxError:
        continue
    if set(e) == want and len(e) == len(want):
        open(f, "w").write(t)
        ok = True
        break
print("mc: every entry kept once" if ok else "mc: BY HAND")
