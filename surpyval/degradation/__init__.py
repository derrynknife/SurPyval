"""Degradation analysis.

Classic (pseudo-failure-time) degradation analysis: fit a degradation
path model to each unit's repeated measurements, extrapolate each
fitted path to the failure threshold to get per-unit pseudo failure
times, and fit a lifetime distribution to those times.

Examples
--------

Four units measured four times each, which fail at a wear of 150:

>>> from surpyval.degradation import DegradationAnalysis
>>> x = [1, 2, 3, 4] * 4
>>> i = [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4
>>> y = [14, 24, 34, 44.1, 19, 34, 49.1, 64]
>>> y += [20, 29, 38.1, 47, 21, 40, 59, 78.1]
>>> model = DegradationAnalysis.fit(x, y, i, threshold=150)
>>> model.pseudo_failure_times.round(1)
array([14.6,  9.7, 15.4,  7.8])
"""

from .path_models import (
    PATH_MODELS,
    ExponentialPath,
    GompertzPath,
    LinearPath,
    LloydLipowPath,
    LogarithmicPath,
    MichaelisMentenPath,
    OffsetExponentialPath,
    PathModel,
    PowerPath,
    QuadraticPath,
    SplinePath,
    get_path_model,
)

from .stress import LinkedPathModel  # isort: skip

from .degradation_analysis import (  # isort: skip
    DegradationAnalysis,
    DegradationModel,
    InducedFailureDistribution,
    RULPrediction,
)

from .process_models import (  # isort: skip
    GammaProcess,
    GammaProcessModel,
    ProcessLevel,
    ProcessRUL,
    WienerProcess,
    WienerProcessModel,
)

from .destructive import (  # isort: skip
    DestructiveDegradation,
    DestructiveDegradationModel,
)
