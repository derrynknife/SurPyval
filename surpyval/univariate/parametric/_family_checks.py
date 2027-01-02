"""The proofs of a one-sample fit that need more work than a fit is given
(``model.maximum_check()``): the ceilings of the Gamma, the Beta, the Gompertz
and the InverseGaussian, with their limit of work raised."""

from importlib import import_module
from typing import Any

from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.weights import mean_weight

from ._bootstrap import _fixed
from ._existence import one_sample_exists
from .fitters.concave import family_of

_FITTERS = "surpyval.univariate.parametric.fitters."

#: Each family's proof, and the most evaluations of a tail that it may take
#: (some seconds)
_CEILINGS = {
    "Gamma_": ("gamma_proof", 20_000_000),
    "Beta_": ("beta_proof", 10_000_000),
    "Gompertz_": ("gompertz_proof", 50_000_000),
    "InverseGaussian_": ("inverse_gaussian_proof", 10_000_000),
}


def one_sample_check(model: Any) -> MaximumCheck:
    """The slower proof of a ``Parametric`` fitted by maximum likelihood.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.univariate.parametric._family_checks import (
    ...     one_sample_check,
    ... )
    >>> model = surv.Gamma.fit([4, 7, 9, 12, 15], c=[0, 0, 1, 1, 1])
    >>> one_sample_check(model).status
    'proven'
    """
    found = _CEILINGS.get(family_of(model.dist))
    options = model.offset or model.lfp or model.zi or model.hr != 1
    if found is None or options or _fixed(model):
        # (the proofs asked after this one say what they do not cover)
        return MaximumCheck.not_known("")
    try:
        model._ensure_surv_data()
    except ValueError:
        return MaximumCheck.not_known("the model does not have its data")
    module, most = found
    data = model.surv_data
    gap = import_module(_FITTERS + module).gap(data, model.params, most)
    if gap is None:
        return MaximumCheck.not_known(
            "a ceiling over every parameter value was not shown to be within "
            "1e-6 of the fit: a window, too little that says when a unit "
            "failed, or rounding"
        )
    gap *= mean_weight(data.n, data.w)
    return MaximumCheck.proven(
        gap,
        "no parameter values are above a ceiling worked out from the data",
        exists=one_sample_exists(model).exists,
    )
