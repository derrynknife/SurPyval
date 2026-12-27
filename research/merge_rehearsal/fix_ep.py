"""every-peak-on-one-curve x truncated, regressions: the record's rows."""

import re

f = "surpyval/tests/conformance/proof_record.toml"
s = open(f).read()
p = re.compile(
    r"<<<<<<< [^\n]*\n(.*?)(?:\|\|\|\|\|\|\| [^\n]*\n.*?)?=======\n(.*?)>>>>>>> [^\n]*\n",
    re.S,
)
assert len(p.findall(s)) == 5


def c1(o, t):
    a = "for a Weibull, LogNormal, Normal and Gumbel with every unit"
    assert a in o and "(its log for the first two)" in o
    return o.replace(a, "for a Weibull and a Gumbel with every unit").replace(
        "(its log for the first two)", "(its log for a Weibull)"
    )


def c2(o, t):
    return (
        'on = "with left truncation, failures and right censored rows; any other rows with a failure at a known age or an interval among them; and any rows in any windows, up to about 50 different rows, where the ceiling over all the other laws comes out below the fit"\n'
        'on_request = "any"\n'
    )


def c5(o, t):
    t = t.replace('"proven"', '"mostly tested, proven"')
    a = 'mixed = {fit = ["proofs/counting_peaks: Theorem 10a"'
    return t.replace(
        a,
        'mixed = {fit = ["proofs/gamma_beta_gompertz: Theorem 10", "proofs/gamma_beta_gompertz: Theorem 12", "proofs/gamma_beta_gompertz: Theorem 16", "proofs/counting_peaks: Theorem 10a"',
        1,
    )


it = iter([c1, c2, lambda o, t: o, lambda o, t: o, c5])
s = p.sub(lambda m: next(it)(m[1], m[2]), s)
R = lambda name: re.search(
    r'\[\[row\]\]\n(?:(?!\[\[).)*?^models = "'
    + re.escape(name)
    + r'"\n.*?(?=^\[\[)',
    s[s.index('data = "With truncation, any censoring"') - 600 :],
    re.S | re.M,
)[0]
A = R("Weibull, Gumbel, GumbelLEV")
B = R("LogNormal, LogLogistic, Normal, Logistic, DiscreteWeibull")
fit = 'fit = ["proofs/truncated: Theorem 12"'
own = """[row.proofs]
existence = ["proofs/truncated: Theorem 5"]
none = ["proofs/truncated: Theorem 3", "proofs/truncated: Theorem 4", "proofs/truncated: Theorem 4a", "proofs/truncated: Theorem 7", "proofs/truncated: Theorem 9"]
peaks = ["proofs/truncated: Theorem 9a", "proofs/truncated: Theorem 10", "proofs/counting_peaks: Theorem 8"]
"""
a = A[: A.index("[row.proofs]")]
a = re.sub(
    r'^on_request = "the same with more different rows"\n', "", a, flags=re.M
)
a = re.sub(r'^peaks = "more than one"\npeaks_on = [^\n]*\n', "", a, flags=re.M)
a = re.sub(
    r"^peaks_on = [^\n]*\n",
    'peaks_on = "On units found failed or still running, with windows shut at both ends among them. One at most: for the Weibull and Gumbel, failures and units still running, with left truncation"\n',
    a,
    flags=re.M,
)
a = (
    a.rstrip()
    + "\n\n"
    + own
    + fit
    + ', "proofs/counting_peaks: Theorem 10a", "proofs/counting_peaks: Theorem 10b", "proofs/counting_peaks: Theorem 11"]\n\n'
)
b = B[: B.index("[row.proofs]")]
b = re.sub(
    r"^peaks_on = [^\n]*\n",
    'peaks_on = "Logistic and LogLogistic, and for the Normal and LogNormal units found failed or still running, with windows shut at both ends among them. One at most for the Normal and LogNormal: failures with any truncation, and failures and units still running, with left truncation"\n',
    b,
    flags=re.M,
)
b = b.replace(
    '    "univariate/parametric/fitters/one_peak.py",\n',
    '    "univariate/parametric/fitters/one_peak.py",\n    "univariate/parametric/fitters/windowed_proof.py",\n',
)
b = re.sub(r"^(on = [^\n]*\n)", r'\1on_request = "any"\n', b, flags=re.M)
i = b.index(
    "their mean y is below sum(y^2 - l^2) / (2 sum(y - l)) over all the units."
)
j = b.index('"\n', i)
b = (
    b[:i]
    + "their mean y is not above sum(y^2 - l^2) / (2 sum(y - l)) over all the units; or ranges only touch at one age and one window does at least as well as each of theirs. Data for which the fit is below the best law that the family tends to can have none as well: ``maximum_check()`` finds that out."
    + b[j:]
)
b = b.rstrip() + "\n\n" + own + fit + "]\n\n"
s = s.replace(A, a).replace(B, b)
# the peaks of LogNormalPH and PH(LogLogistic)
k = s.index(
    'models = "``LogNormalPH``, ``NormalPH``, ``LogisticPH``, ``PH(LogLogistic)``, ``PH(GumbelLEV)``"\ndata'
)
e = s.index("\n[[", k)
r = s[k:e]
n = r
n = n.replace(
    'peaks = "more than one"\n',
    'peaks = "more than one"\npeaks_on = "for the LogNormal and LogLogistic baselines with ``sigma`` or ``beta`` held (``fixed``), on failures alone, too"\n',
    1,
)
n = n.rstrip() + '\npeaks = ["proofs/ph_one_curve: Theorem 10"]\n'
print("peaks" in r)
s = s[:k] + n + s[e:]
open(f, "w").write(s)
