import re

f = "surpyval/tests/conformance/proof_record.toml"
s = open(f).read()
n = 0


def names(t):
    out = []
    for part in (
        re.sub(r"^(Theorem|Lemma)s? ", "", t)
        .replace(" and ", ", ")
        .split(", ")
    ):
        m = re.fullmatch(r"(\d+) to (\d+)", part.strip())
        out += (
            [str(k) for k in range(int(m[1]), int(m[2]) + 1)]
            if m
            else [part.strip()]
        )
    kind = "Lemma" if t.startswith("Lemma") else "Theorem"
    return [f"{kind} {k}" for k in out if k]


def link(m):
    return "[[" + "; ".join(f"{m[2]}: {t}" for t in names(m[1])) + "]]"


lines = s.split("\n")
for i, l in enumerate(lines):
    if re.match(r"(state|needs|covers) = ", l):
        new = re.sub(r":doc:`([^`<]+?) </([^`>]+)>`", link, l)
        new = re.sub(
            r"\b(most )?fits? proven",
            lambda m: (
                m[0]
                .replace("fits proven", "fits shown to be the best")
                .replace("fit proven", "fit shown to be the best")
            ),
            new,
        )
        new = re.sub(r"\bFit proven", "Fit shown to be the best", new)
        if new != l:
            n += 1
            print("reworded", i + 1)
        lines[i] = new
open(f, "w").write("\n".join(lines))
for i, l in enumerate(lines):
    if re.match(r"(state|needs|covers|on) = .*\bproven\b", l):
        print("still says proven:", i + 1, l[:160])
