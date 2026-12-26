"""The same for the processes of events."""

import re

R = "surpyval/recurrent/"


def sub(f, *ab):
    s = open(f).read()
    for a, b in ab:
        assert s.count(a) == 1, (f, a, s.count(a))
        s = s.replace(a, b)
    open(f, "w").write(s)


imp = "from surpyval.utils.own_law import known_class\n"


def add(f):
    import ast

    s = open(f).read()
    if re.search(r"import[^\n]*known_class", s):
        return
    b = [
        x
        for x in ast.parse(s).body
        if isinstance(x, (ast.Import, ast.ImportFrom))
    ]
    s2 = [x for x in b if isinstance(x, ast.ImportFrom) and x.level == 0]
    at = (s2 or b)[-1].end_lineno
    l = s.split("\n")
    l.insert(at, imp.strip())
    open(f, "w").write("\n".join(l))


f = R + "parametric/_change_point_region.py"
sub(
    f,
    (
        '''    """The name of a base model's class."""
    return type(base).__name__.rstrip("_")
''',
        '''    """The class of the package that a base model is of; ``""`` for one with
    a law of the user's own."""
    return known_class(base).rstrip("_")
''',
    ),
)
add(f)
O = '    ours = type(base).__module__.startswith("surpyval.recurrent.parametric.")\n'
sub(
    R + "parametric/_growth_proof.py",
    (O, ""),
    (
        'if not ours or (kind != "MusaOkumoto" and kind not in _TILTED):',
        'if kind != "MusaOkumoto" and kind not in _TILTED:',
    ),
)
sub(
    R + "parametric/_rising_change_proof.py",
    (O, ""),
    ("if not ours or k is None:", "if k is None:"),
    ('_POWER.get(_kind(base) or "")', "_POWER.get(_kind(base))"),
    ('(_kind(base) or "") in _POWER', "_kind(base) in _POWER"),
)
sub(
    R + "parametric/_change_point_proof.py",
    (O, ""),
    (
        'if not ours or kind not in ("GoelOkumoto", "CoxLewis"):',
        'if kind not in ("GoelOkumoto", "CoxLewis"):',
    ),
)
f = R + "renewal/_ari_proof.py"
sub(
    f,
    (
        """    if type(baseline).__module__.startswith("surpyval.recurrent.parametric."):
        return type(baseline).__name__
    return ""
""",
        """    return known_class(baseline)
""",
    ),
)
add(f)
f = R + "_maximum_checks.py"
sub(
    f,
    (
        'type(change[0]).__name__.rstrip("_")',
        'known_class(change[0]).rstrip("_")',
    ),
)
add(f)
f = R + "regression/_growth_limit.py"
sub(
    f,
    (
        '''    package: a subclass of the user's own can have another law, of which the
    theorems say nothing."""
    ours = "surpyval.recurrent.parametric."
    return all(
        type(each).__module__.startswith(ours)
        for each in (dist, getattr(dist, "base", dist))
    )
''',
        '''    package: a subclass of the user's own can have another law, of which the
    theorems say nothing."""
    return is_own(dist)
''',
    ),
)
s = open(f).read()
if not re.search(r"import[^\n]*\bis_own", s):
    s = (
        s.replace(
            "from surpyval.utils",
            "from surpyval.utils.aliases import is_own\nfrom surpyval.utils",
            1,
        )
        if "from surpyval.utils" in s
        else s
    )
    open(f, "w").write(s)
