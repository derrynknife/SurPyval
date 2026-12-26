"""After #2360: the proofs know a law by the class of ours it is built on (known_class), not by the
name of its own class or its label."""

import re, subprocess

U = "surpyval/univariate/parametric/"
files = (
    [
        U + "fitters/" + f
        for f in (
            "_truncated_maximum.py",
            "windowed_natural.py",
            "windowed_proof.py",
            "windowed_check.py",
        )
    ]
    + [
        U + f
        for f in (
            "_maximum_on_request.py",
            "_maximum_exists.py",
            "_existence.py",
        )
    ]
    + [
        "surpyval/univariate/regression/_covered.py",
        "surpyval/recurrent/_frailty_proof.py",
    ]
)
for f in files:
    s = open(f).read()
    n = 0
    s, n = re.subn(
        r"type\((dist|dist\.dist|dist\.latency|model\.dist)\)\.__name__",
        r"known_class(\1)",
        s,
    )
    if (
        n
        and "import known_class" not in s
        and not re.search(r"own_law import[^\n]*known_class", s)
    ):
        lines = s.split("\n")
        import ast

        body = ast.parse(s).body
        last = [b for b in body if isinstance(b, (ast.Import, ast.ImportFrom))]
        at = next(
            (
                b
                for b in last
                if isinstance(b, ast.ImportFrom)
                and (b.module or "").startswith("surpyval")
            ),
            last[-1],
        )
        lines.insert(
            at.end_lineno, "from surpyval.utils.own_law import known_class"
        )
        s = "\n".join(lines)
    open(f, "w").write(s)
    print(f, n)
f = "surpyval/utils/own_law.py"
s = open(f).read()
old = """    from surpyval.recurrent.parametric.counting_process import CountingProcess
    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    return isinstance(obj, (ParametricFitter, CountingProcess))
"""
new = """    from surpyval.univariate.parametric.parametric_fitter import (
        ParametricFitter,
    )

    # (not imported here: it is asked while the package is being imported,
    # and there is no process before its module is)
    module = sys.modules.get("surpyval.recurrent.parametric.counting_process")
    process = getattr(module, "CountingProcess", ParametricFitter)
    return isinstance(obj, (ParametricFitter, process))
"""
assert old in s
s = s.replace(old, new).replace(
    "import inspect\n", "import inspect\nimport sys\n", 1
)
open(f, "w").write(s)
f = "surpyval/utils/aliases.py"
s = open(f).read()
old = """    return str(getattr(dist, "name", ""))
"""
assert s.count(old) == 1
s = s.replace(
    old,
    """    return name_of_the_family(dist) or str(getattr(dist, "name", ""))
""",
)
open(f, "w").write(s)
f = "surpyval/univariate/regression/_log_age.py"
s = open(f).read()
old = """    return (canonical_name(dist) or "") if is_own(dist) else ""
"""
assert s.count(old) == 1
s = s.replace(
    old,
    """    if not is_own(dist):
        return ""
    return name_of_the_family(dist) or canonical_name(dist) or ""
""",
).replace(
    "import canonical_name, is_own",
    "import canonical_name, is_own, name_of_the_family",
)
open(f, "w").write(s)
