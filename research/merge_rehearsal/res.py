"""res.py FILE CHOICE...: one choice per conflict: o(urs) t(heirs) b(oth) B(theirs then ours)"""

import re, sys

f, ch = sys.argv[1], sys.argv[2:]
s = open(f).read()
p = re.compile(
    r"<<<<<<< [^\n]*\n(.*?)(?:\|\|\|\|\|\|\| [^\n]*\n.*?)?=======\n(.*?)>>>>>>> [^\n]*\n",
    re.S,
)
n = len(p.findall(s))
assert n == len(ch) or len(ch) == 1, (n, ch)
if len(ch) == 1:
    ch = ch * n
it = iter(ch)
s = p.sub(
    lambda m: {"o": m[1], "t": m[2], "b": m[1] + m[2], "B": m[2] + m[1]}[
        next(it)
    ],
    s,
)
open(f, "w").write(s)
print(f, n)
