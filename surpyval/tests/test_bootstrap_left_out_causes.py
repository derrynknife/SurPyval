"""Why a bootstrap's refits were left out (#1750): the one warning counts
each cause, the exception's type and message, deduplicated and capped,
with the resamples that have no finite maximum at all apart; the
jackknife's warning likewise; refits with no finite maximum are said to be
kept at the limit they ran to.

Each refit's cause is given: the refit raises what the test chooses for
each resample, in order.
"""

import warnings

import numpy as np

from surpyval._bootstrap import Resampling, bootstrap_draws, jackknife_fits
from surpyval.utils.no_maximum import (
    NAMED_CAUSES,
    BootstrapRefitWarning,
    NoFiniteMaximumError,
    describe_causes,
    refit_cause,
    warn_bootstrap_refits,
)


def _scripted(raises):
    """A Resampling of 10 units whose k-th refit raises ``raises[k]`` (or
    returns the resample's mean count where it is None)."""
    calls = iter(raises)

    def refit(resample):
        err = next(calls)
        if err is not None:
            raise err
        return float(np.mean(resample.counts))

    return Resampling(np.ones(10), refit)


def _message(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    found = [
        w.message
        for w in caught
        if isinstance(w.message, BootstrapRefitWarning)
    ]
    assert len(found) == 1
    return out, str(found[0])


def test_each_cause_is_counted_with_its_message():
    raises = [
        np.linalg.LinAlgError("singular matrix"),
        None,
        ValueError("no events in group 'a'"),
        np.linalg.LinAlgError("singular matrix"),
        NoFiniteMaximumError("no failures"),
        None,
        NoFiniteMaximumError("no failures"),
        None,
    ]
    fits = bootstrap_draws(_scripted(raises), None, len(raises), 0)
    assert fits.failed == 3 and fits.no_estimate == 2
    assert fits.causes == {
        "LinAlgError: singular matrix": 2,
        "ValueError: no events in group 'a'": 1,
    }
    _, said = _message(lambda: fits.warn(likelihood=False))
    assert said.startswith(
        "5 of the 8 bootstrap refits failed and were left out (2 had no "
        "finite maximum at all; 2 raised LinAlgError: singular matrix; 1 "
        "raised ValueError: no events in group 'a'), so the bounds are "
        "from the other 3."
    )
    # A likelihood model's warning: the resamples with no maximum at all
    # apart, then the others' causes
    _, said = _message(lambda: fits.warn())
    assert "2 on resamples whose likelihood has no maximum at all" in said
    assert (
        "3 failed for another reason and left out (2 raised LinAlgError: "
        "singular matrix; 1 raised ValueError: no events in group 'a')"
    ) in said


def test_the_same_failure_is_one_cause_and_another_message_another():
    raises = [ValueError("a"), ValueError("a"), ValueError("b"), None, None]
    fits = bootstrap_draws(_scripted(raises), None, 5, 0)
    assert fits.causes == {"ValueError: a": 2, "ValueError: b": 1}
    # the first line of a message, at most 120 characters
    assert refit_cause(RuntimeError("first\nsecond")) == "RuntimeError: first"
    long = refit_cause(ValueError("x" * 200))
    assert len(long) == len("ValueError: ") + 120 and long.endswith("...")
    assert refit_cause(ArithmeticError()) == "ArithmeticError"


def test_the_causes_named_are_capped_and_the_rest_counted():
    causes = {f"ValueError: {c}": k for c, k in zip("abcde", [5, 4, 3, 2, 1])}
    said = describe_causes(causes)
    assert NAMED_CAUSES == 3
    assert said == (
        "5 raised ValueError: a; 4 raised ValueError: b; 3 raised "
        "ValueError: c; 3 raised 2 other errors"
    )
    assert describe_causes({"ValueError: a": 1, "ValueError: b": 1}) == (
        "1 raised ValueError: a; 1 raised ValueError: b"
    )
    # one more than the cap is named, not counted as "1 other"
    four = dict(list(causes.items())[:4])
    assert describe_causes(four).endswith("; 2 raised ValueError: d")


def test_the_jackknife_warning_names_its_causes():
    # 10 units, each left out once: the 2nd and 5th leave-one-out refits
    # raise, one of them for no finite maximum
    raises = [None] * 10
    raises[1] = np.linalg.LinAlgError("singular matrix")
    raises[4] = NoFiniteMaximumError("no failures")
    out, said = _message(lambda: jackknife_fits(_scripted(raises)))
    assert len(out) == 8
    assert (
        "2 of the 10 jackknife refits (one unit left out) failed and were "
        "left out of the BCa acceleration (1 had no finite maximum at all; "
        "1 raised LinAlgError: singular matrix), which is from the other 8."
    ) in said


def test_refits_with_no_finite_maximum_are_kept_where_the_caller_keeps_them():
    # By default at the estimate the refit reached (the refit as returned,
    # as the curves' bounds use it); where the caller moves such a refit
    # onto its limit, at that limit.
    _, said = _message(lambda: warn_bootstrap_refits(200, no_maximum=3))
    assert (
        "3 with no finite maximum, kept at the estimate they reached" in said
    )
    _, said = _message(
        lambda: warn_bootstrap_refits(200, no_maximum=1, at_limit=True)
    )
    assert "1 with no finite maximum, kept at the limit it ran to" in said


def test_the_copula_bootstrap_says_its_causes_with_the_others_apart():
    from surpyval.multivariate.parametric.copula._bootstrap import Refits

    refits = Refits(
        models=[],
        finite=np.zeros(0, bool),
        n_boot=10,
        no_maximum=0,
        unverified=0,
        failed=3,
        no_estimate=1,
        causes={"ValueError: the refit's parameters are not finite": 2},
    )
    _, said = _message(refits.warn)
    assert said.startswith("3 of the 10 bootstrap refits")
    assert "1 on a resample whose likelihood has no maximum at all" in said
    assert (
        "2 failed for another reason and left out (2 raised ValueError: "
        "the refit's parameters are not finite)"
    ) in said
