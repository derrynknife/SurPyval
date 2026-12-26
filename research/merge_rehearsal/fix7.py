"""flat run-off x semiparametric in proportional_odds.py: the proof first; without one, both looks."""

import re

f = "surpyval/univariate/regression/proportional_odds/proportional_odds.py"
s = open(f).read()
p = re.compile(
    r"<<<<<<< [^\n]*\n(.*?)(?:\|\|\|\|\|\|\| [^\n]*\n.*?)?=======\n(.*?)>>>>>>> [^\n]*\n",
    re.S,
)
assert len(p.findall(s)) == 4
it = iter(
    [
        lambda o, t: o + t.split("        if kept.size:\n", 1)[1],
        lambda o, t: t + o,
        lambda o, t: t + o,
        lambda o, t: '''    fraction of that), is taken to have run away, unless ``exists``, asked
    then, proves from the data that there is a maximum. Coefficients that
    run away together can each keep their information: the iteration then
    ends where the likelihood is level to rounding, which is no maximum
    either (``curved`` false, :func:`~.._penalised.curves_at_a_peak`)."""
''',
    ]
)
s = p.sub(lambda m: next(it)(m[1], m[2]), s)
open(f, "w").write(s)
