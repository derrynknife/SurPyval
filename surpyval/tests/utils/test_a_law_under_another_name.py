"""A class of the user's that changes nothing of the law is the family it is
built on, whatever the class and the law are called (#2360). What is known of
a family is found by the class of ours, so a Normal called "Gompertz" gets
what is proven of the Normal, and never a theorem on the Gompertz.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp

X, C = [4, 7, 9, 12, 15, 18, 21], [0, 0, 1, 0, 1, 0, 1]
Z = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])

FITS = {
    "censored": lambda d: d.fit(X, c=C),
    "late": lambda d: d.fit(X, c=C, tl=1),
    "in windows": lambda d: d.fit([4, 7, 9, 12, 15], tl=1, tr=40),
    "ranges": lambda d: d.fit(xl=[1, 3, 5, 2], xr=[3, 5, 8, 6]),
    "one look": lambda d: d.fit([5, 5, 5, 5], c=[-1, -1, 1, 1]),
    "a share": lambda d: d.fit(X + [40, 40], c=C + [1, 1], lfp=True),
    "PH": lambda d: sp.PH(d).fit(X, Z=Z, c=C),
    "AFT": lambda d: sp.AFT(d).fit(X, Z=Z, c=C),
}

#: Each family, and the name of another that it is given.
NAMES = {
    "Weibull": "Gompertz",
    "Normal": "Gompertz",
    "GumbelLEV": "BirnbaumSaunders",
    "LogNormal": "Rayleigh",
    "Logistic": "Gamma",
    "Exponential": "Gompertz",
    "Rayleigh": "Gamma",
    "Gamma": "Weibull",
    "Gompertz": "ExpoWeibull",
    "Geometric": "BetaGeometric",
}


def _under(family, name):
    """``family`` as a class of the user's, both called ``name``."""
    base = getattr(sp, family)
    return type(f"{name}_", (type(base),), {"__module__": "mine"})(name)


def _told(fit, law):
    """All that a fit of ``law`` says of its answer."""
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        try:
            model = fit(law)
        except ValueError as refused:
            return type(refused).__name__
        exists = model.maximum_exists
        check = model.maximum_check()
    return (
        model.maximum,
        exists,
        check.status,
        check.theorem,
        check.exists_theorem,
        len(said),
    )


@pytest.mark.parametrize("fit", FITS)
@pytest.mark.parametrize("family", NAMES)
def test_an_unchanged_law_is_told_what_its_family_is(family, fit):
    if family == "Geometric" and fit in ("PH", "AFT"):
        pytest.skip("not a baseline of these regressions")
    ours = _told(FITS[fit], getattr(sp, family))
    assert _told(FITS[fit], _under(family, NAMES[family])) == ours


@pytest.mark.parametrize(
    "family, x, c",
    [
        ("GeneralizedF", [2, 4, 1, 4, 5, 7], [0, 0, 0, 1, 0, 1]),
        ("ExpoWeibull", [4, 6, 6, 1, 8], [0, 1, 1, 0, 0]),
    ],
)
@pytest.mark.parametrize("name", ["Mine", "Weibull"])
def test_no_maximum_is_claimed_only_on_a_proof(family, x, c, name):
    # (that none was found is all that a search shows)
    for law in (getattr(sp, family), _under(family, name)):
        with pytest.warns(UserWarning, match="No finite maximum found: "):
            assert law.fit(x, c=c).maximum == "no finite maximum"


def test_surpyval_bayes_can_be_imported_first():
    # (``is_own`` is asked while the package is being imported)
    import subprocess
    import sys

    asked = [sys.executable, "-c", "import surpyval.bayes"]
    subprocess.run(asked, check=True, capture_output=True, timeout=300)
