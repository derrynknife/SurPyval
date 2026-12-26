"""#2360 x the proofs: the theorem's branch ours, the law asked by known_class."""

import re

p = re.compile(
    r"<<<<<<< [^\n]*\n(.*?)(?:\|\|\|\|\|\|\| [^\n]*\n.*?)?=======\n(.*?)>>>>>>> [^\n]*\n",
    re.S,
)
U = "surpyval/univariate/parametric/"


def do(f, *fs):
    s = open(f).read()
    assert len(p.findall(s)) == len(fs), f
    it = iter(fs)
    open(f, "w").write(p.sub(lambda m: next(it)(m[1], m[2]), s))


o = lambda a, b: a
do("surpyval/recurrent/parametric/software_growth.py", o, o)
do(U + "_existence.py", o)
do(
    U + "_maximum_exists.py",
    lambda a, b: a.replace(
        "type(dist if behind is None else behind).__name__",
        "known_class(dist if behind is None else behind)",
    ),
    lambda a, b: a.replace(
        "type(continuous_law(dist) or dist).__name__",
        "known_class(continuous_law(dist) or dist)",
    ),
)
k = lambda a, b: a.replace("type(dist).__name__", "known_class(dist)")
do(U + "fitters/_truncated_maximum.py", k, k)
do(
    U + "parametric_fitter.py",
    lambda a, b: "from surpyval.utils.aliases import is_own, name_of_the_family\n",
)
do(
    "surpyval/utils/intensity_proof.py",
    lambda a, b: a.replace(
        "    return _PROCESSES.get((type(dist).__module__, type(dist).__name__))\n",
        b.split('own."""\n')[1],
    ),
)
