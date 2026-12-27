import re


def sub(f, *ab):
    s = open(f).read()
    for a, b in ab:
        assert s.count(a) == 1, (f, s.count(a), a[:90])
        s = s.replace(a, b)
    open(f, "w").write(s)


cp = '"proofs/counting_peaks: Theorem 10a", "proofs/counting_peaks: Theorem 10b", "proofs/counting_peaks: Theorem 11", "proofs/counting_peaks: Theorem 12"]'
sub(
    "surpyval/tests/conformance/proof_record.toml",
    (
        '"proofs/gamma_beta_gompertz: Theorem 12", "proofs/gamma_beta_gompertz: Theorem 16"]\n\n[row.proofs]\nfit = ['
        + cp,
        '"proofs/gamma_beta_gompertz: Theorem 12", "proofs/gamma_beta_gompertz: Theorem 16", '
        + cp,
    ),
)
p = re.compile(
    r"<<<<<<< [^\n]*\n(.*?)(?:\|\|\|\|\|\|\| [^\n]*\n.*?)?=======\n(.*?)>>>>>>> [^\n]*\n",
    re.S,
)


def do(f, *fs):
    s = open(f).read()
    assert len(p.findall(s)) == len(fs), (f, len(p.findall(s)))
    it = iter(fs)
    open(f, "w").write(p.sub(lambda m: next(it)(m[1], m[2]), s))


U = "surpyval/univariate/parametric/"
do(
    U + "_existence.py",
    lambda o, t: t + "from surpyval.utils.own_law import known_class\n",
)
sub(
    U + "_existence.py",
    (
        """    name = type(model.dist).__name__
    if name == "Gompertz_":
        return f"{_CURVE_PAGE}""",
        """    name = known_class(model.dist)
    if name == "Gompertz_":
        return f"{_CURVE_PAGE}""",
    ),
)
do(U + "distributions/gompertz.py", lambda o, t: o + t)
do(
    U + "fitters/mle.py",
    lambda o, t: o.replace(
        """        results["_higher_peak"] = above
""",
        "",
    )
    + t.replace(
        """            results["_higher_peak"] = _higher_on_the_curve(
                model, search, neg_ll_val, peaks
            )
""",
        """            on_the_curve = _higher_on_the_curve(
                model, search, neg_ll_val, peaks
            )
            above = above if on_the_curve is None else on_the_curve
""",
    )
    + '        results["_higher_peak"] = above\n',
)
do(
    U + "optimised_fit.py",
    lambda o, t: "from ._maximum_exists import read_data\n"
    + t.replace(
        "import closed_form_results",
        "import at_an_end_results, closed_form_results",
    ),
)
do("surpyval/utils/maximum_check.py", lambda o, t: o)
s = open("surpyval/utils/maximum_check.py").read()
i = s.index("one_sample_check")
j = s.index("    ),\n", i) + len("    ),\n")
s = s[:j] + """    ProofEntry(
        "Parametric",
        check="surpyval.univariate.parametric._existence:curve_check",
    ),
""" + s[j:]
open("surpyval/utils/maximum_check.py", "w").write(s)
do(
    "surpyval/tests/utils/test_maximum_check.py",
    lambda o, t: t.replace(
        "# what the pages do not cover", o.split("\n")[0].strip()
    )
    + o.split("\n", 1)[1],
)
do(
    "surpyval/utils/theorems.py",
    lambda o, t: '    "proofs/counting_peaks": "1-15, 10a, 10b; Lemma 1",\n'
    + o,
    lambda o, t: t.split('    "proofs/recurrent_frailty"')[0] + o,
)
