# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
"""Critical values before/after against a 60-digit reference."""

import csv
import sys

import mpmath as mp
from scipy.special import chdtri
from scipy.special import ndtri as z

mp.mp.dps = 60


def before(a, bound):
    tail = a / 2.0 if bound == "two-sided" else a
    return float(z(1.0 - tail) ** 2)


def after(a, bound):
    tail = a / 2.0 if bound == "two-sided" else a
    tail = min(tail, 1.0 - tail)
    return float(z(tail) ** 2)


def chi2_1_isf(p):
    # c with P(chi2_1 > c) = p, i.e. erfc(sqrt(c/2)) = p, p given exactly
    p = mp.mpf(p)
    if p > 1:
        p = 2 - p  # not used
    f = lambda r: mp.log(mp.erfc(r)) - mp.log(p)
    r0 = mp.sqrt(-mp.log(p)) if p < 0.5 else mp.mpf("0.5")
    r = mp.findroot(f, r0)
    return 2 * r**2


def chibar_isf(a):
    # 50:50 mixture of chi2_0 and chi2_1: P(>c) = P(chi2_1 > c) / 2 = a
    return chi2_1_isf(2 * mp.mpf(a))


rows = []
levels = [
    0.2,
    0.05,
    0.01,
    1e-3,
    1e-4,
    1e-6,
    1e-8,
    1e-10,
    1e-12,
    1e-14,
    1e-15,
    1e-16,
    1e-17,
    1e-20,
    1e-50,
    1e-300,
    0.8,
    0.95,
]
for a in levels:
    for bound in ("two-sided", "lower"):
        if a > 0.5 and bound == "two-sided":
            continue
        if bound == "two-sided":
            ex = chi2_1_isf(mp.mpf(a))  # tail a/2 each side == chi2_1 at a
            what = "chi2_1 upper quantile at alpha"
        else:
            aa = mp.mpf(a) if a <= 0.5 else 1 - mp.mpf(a)
            ex = chibar_isf(aa)
            what = "chi2_1 at 2*alpha = 50:50 chi-bar-square at alpha"
        b, f = before(a, bound), after(a, bound)

        def rel(x):
            return (
                float(abs((mp.mpf(x) - ex) / ex))
                if mp.isfinite(x)
                else float("inf")
            )

        rows.append(
            dict(
                alpha=a,
                side=bound,
                df=1,
                reference=what,
                before=repr(b),
                after=repr(f),
                exact=mp.nstr(ex, 17),
                rel_err_before=f"{rel(b):.2e}",
                rel_err_after=f"{rel(f):.2e}",
                chdtri=repr(
                    float(
                        chdtri(
                            1, a if bound == "two-sided" else 2 * min(a, 1 - a)
                        )
                    )
                ),
                after_more_accurate=(
                    "yes"
                    if rel(f) < rel(b)
                    else ("equal" if rel(f) == rel(b) else "NO")
                ),
            )
        )
w = csv.DictWriter(open("critical_values.csv", "w"), fieldnames=list(rows[0]))
w.writeheader()
w.writerows(rows)
for r in rows:
    print(
        f"{r['alpha']:>8g} {r['side']:>9} before={r['before']:<22} after={r['after']:<22} exact={r['exact']:<20} rb={r['rel_err_before']} ra={r['rel_err_after']} {r['after_more_accurate']}"
    )
