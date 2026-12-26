import re

p = re.compile(
    r"<<<<<<< [^\n]*\n(.*?)(?:\|\|\|\|\|\|\| [^\n]*\n.*?)?=======\n(.*?)>>>>>>> [^\n]*\n",
    re.S,
)
U = "surpyval/univariate/parametric/"
f = U + "_fit_inputs.py"
s = open(f).read()
s = p.sub(
    lambda m: m[2].split("            raise ")[0]
    + m[1].split("is not None:\n", 1)[1],
    s,
)
open(f, "w").write(s)
f = U + "fitters/mpp.py"
s = open(f).read()
s = p.sub(lambda m: m[2] + m[1], s)
open(f, "w").write(s)
