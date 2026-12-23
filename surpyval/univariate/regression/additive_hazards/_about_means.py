"""An additive hazards model whose rate took in a constant column, seen
about the covariate means.

The model reports its rate at ``Z = 0``, where it stands for the constant
too, and stops at 0; the hazard at ``Z = 0`` of the model with the column
does not. About the means the rate is the mean hazard, which is above 0
anyway, so nothing of the model is cut off there (#2049).
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np


def about_the_means(model: Any) -> Any:
    """``model`` in the parameterisation its fit was made in, about the
    covariate means: the model ``fit(..., center=True)`` gives. ``model``
    itself where it is not an additive hazards model, or was not fitted
    about them."""
    centring = getattr(model, "_fit_centring", None)
    if centring is None or not model._is_additive():
        return model
    params, center = centring[:2]
    out = copy.copy(model)
    out.params = np.where(np.isnan(model.params), np.nan, params)
    out.dist_params = out.params[: model.k_dist].copy()
    out.phi_params = out.params[model.k_dist :].copy()
    out.center = np.array(center, dtype=float)
    out._fit_centring = None
    out._covariance_cache = None
    out._lr_searches = None
    out._bootstrap_refits = None
    return out
