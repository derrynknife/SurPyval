"""A joint fit near the edge of the valid spreads: :func:`joint_data`
on a quadratic path with its level, rate and curvature all varying.

Before the nodes near a singular spread were placed in the prior's own
coordinates, the search landed within 1e-10 of a singular correlation
matrix (corr_a_b 0.997), the one place the 7-point grid overstated the
likelihood (406.94 there; 494.19 at corr_a_b 1e-10 lower and anywhere
below), and reported 406.38, unverified. With the nodes right, it
stalled near a correlation of 0.997 between the rate and the curvature
(479.465, unverified, gradients of 0.3 standard errors) until a round
whose step failed tried minus the whitened gradient. It now reaches
479.3549, no worse than the fit with the curvature common (479.6325),
and a maximum (the largest gradient 4e-4 standard errors; every
perturbation raises the negative log-likelihood), but on the edge of the
valid spreads with no pair at +-1: the curvature's own spread is about
1.4e-10, an exact linear combination of the level and the rate. That
edge is not held, so the maximum cannot be certified: it ends
unverified. Whether the gradient and Hessian checks passed there was
down to the last digits of the platform's arithmetic (on the 0.30
release run x86-64 Linux called it verified, macOS not); an answer
is now also refused certification wherever a varying parameter's
spread, given all the others', moves no item's marker by 1% of the
noise though no single other explains it: here the three move it by
1.7e-4 to 5.4e-4, far inside that on every platform.
The fit takes about two minutes, so it runs with the calibration
studies; nothing in it is random."""

import warnings

from surpyval import JointPH, Weibull
from surpyval.degradation import QuadraticPath
from surpyval.tests.calibration._covers import no_registered_bound
from surpyval.tests.conformance.registry_fixtures import joint_data

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/degradation/",
    "surpyval/univariate/joint/",
    "surpyval/univariate/parametric/distributions/weibull.py",
)
#: The bounds this study covers (_covers.py).
COVERS = no_registered_bound(
    "where a search for the maximum ends, on one data set"
)


def test_quadratic_with_every_parameter_varying_reaches_the_maximum():
    data = joint_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        common = JointPH(Weibull, QuadraticPath, varying=("a", "b")).fit(
            **data
        )
        every = JointPH(Weibull, QuadraticPath, varying=("a", "b", "c")).fit(
            **data
        )
    assert abs(every.neg_ll() - 479.3549) < 1e-3
    # a maximum on the rank-one edge, which is not held: uncertified
    assert every.maximum == "unverified"
    assert every.neg_ll() <= common.neg_ll() + 1e-4


def test_a_search_verified_on_the_unheld_edge_is_not_certified(monkeypatch):
    """The 0.30 release run's case, made on every platform: the search's
    answer called verified (as the gradient and Hessian checks did
    there), the answer on the rank-one edge is still refused
    certification, with the reason."""
    from surpyval.univariate.joint import joint_ph

    handled = joint_ph._on_an_edge

    def verified(*args):
        fit_model, (u, value, cov_u, _), kept, path_u = handled(*args)
        return fit_model, (u, value, cov_u, "verified"), kept, path_u

    monkeypatch.setattr(joint_ph, "_on_an_edge", verified)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        every = JointPH(Weibull, QuadraticPath, varying=("a", "b", "c")).fit(
            **joint_data()
        )
    assert abs(every.neg_ll() - 479.3549) < 1e-3
    assert every.maximum == "unverified"
    assert any(
        "edge of the valid spreads that is not held" in str(w.message)
        for w in caught
    )
