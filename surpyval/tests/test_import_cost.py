"""``import surpyval`` must not import matplotlib (#363), pandas,
formulaic, scipy.stats or scipy.integrate (#470).

A server that never plots paid for pyplot, and its backend probing, on
every cold start. matplotlib is now imported inside the plotting methods.
pandas and formulaic took half of ``import surpyval``; the models that
need them are imported on first use. scipy.stats and scipy.integrate
came in through ``autograd.scipy`` (whose package imports its ``stats``)
and module-level imports in the core: ``autograd.scipy.special`` is
loaded on its own (``surpyval/_autograd_special.py``), and the core
imports scipy.stats, scipy.integrate, scipy.interpolate and numdifftools
where it uses them.
"""

import subprocess
import sys


def test_import_surpyval_does_not_load_matplotlib() -> None:
    code = (
        "import sys, surpyval, surpyval.recurrent, surpyval.degradation, "
        "surpyval.multivariate, surpyval.metrics; "
        "print(sorted(m for m in sys.modules "
        "if m == 'matplotlib' or m.startswith('matplotlib.')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"


def test_plotting_still_works_after_a_lazy_import() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np

    import surpyval as surv

    x = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    assert surv.KaplanMeier.fit(x).plot() is not None
    assert surv.Weibull.fit(x).plot() is not None


def test_import_surpyval_does_not_load_pandas_or_formulaic() -> None:
    # They took half of ``import surpyval`` (#470): the regression,
    # competing-risks, recurrent and degradation models and the metrics
    # load on first use, and the core imports them where they are used.
    # (scipy.stats still loads: autograd.scipy, which the distributions
    # differentiate with, imports it.)
    code = (
        "import sys, surpyval; "
        "surpyval.Weibull.fit([1.0, 2.0, 4.0, 7.0]); "
        "surpyval.KaplanMeier.fit([1.0, 2.0, 4.0, 7.0]).sf(3.0); "
        "print(sorted(m for m in ('pandas', 'formulaic', 'narwhals') "
        "if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"


def test_lazy_names_are_the_packages_names() -> None:
    # Every name the subpackages export at the top level is in the lazy
    # map, and resolves to the package's own object.
    import importlib
    import types

    import surpyval
    import surpyval.univariate.regression as regression

    lazy = surpyval._LAZY
    exported = {
        k for k, v in lazy.items() if v == "surpyval.univariate.regression"
    }
    # The life models are in ``surpyval.life_models``, not at the top level
    moved = {
        "DualExponential",
        "DualPower",
        "Eyring",
        "ExponentialLifeModel",
        "GeneralLinear",
        "GeneralLogLinear",
        "InverseExponential",
        "InverseEyring",
        "InversePower",
        "LifeModel",
        "Linear",
        "Power",
        "PowerExponential",
    }
    # and the result, model and base-fitter classes taken off the top
    # level (surpyval._MOVED, removed there in v0.30)
    moved |= {
        k
        for k, v in surpyval._MOVED.items()
        if v == "surpyval.univariate.regression"
    }
    # and the fitted-model and base-fitter classes added since, which were
    # never at the top level (a fit returns them; they are for type hints)
    moved |= {
        "CoxAalenModel",
        "PromotionTimeCureFitter",
        "PromotionTimeCureModel",
        "RankAFTModel",
    }
    assert exported | moved == set(regression.__all__)
    assert not exported & moved
    for name, module in lazy.items():
        assert name in dir(surpyval)
        package = importlib.import_module(module)
        assert getattr(surpyval, name) is getattr(package, name)
    for name in (
        "degradation",
        "life_models",
        "metrics",
        "ml",
        "recurrent",
        "test_planning",
    ):
        assert isinstance(getattr(surpyval, name), types.ModuleType)
    assert isinstance(surpyval.univariate.regression, types.ModuleType)
    assert isinstance(surpyval.univariate.competing_risks, types.ModuleType)


def test_lazy_subpackages_in_a_fresh_interpreter() -> None:
    # ``surpyval.recurrent.X`` and ``from surpyval import CoxPH`` work with
    # nothing imported beforehand, as when ``import surpyval`` loaded them.
    code = (
        "import surpyval; from surpyval import CoxPH, FineGray; "
        "print(surpyval.recurrent.laplace.__name__, "
        "surpyval.univariate.regression.CoxPH is CoxPH, "
        "surpyval.degradation.WienerProcess is surpyval.WienerProcess)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ["laplace", "True", "True"]


def test_470_import_surpyval_does_not_load_scipy_stats_or_integrate():
    # About 0.45 s of every ``import surpyval``. A distribution's functions
    # need only numpy and scipy.special.
    code = (
        "import sys, surpyval; "
        "surpyval.Weibull.from_params([10.0, 2.0]).sf([1.0, 5.0]); "
        "print(sorted(m for m in ('scipy.stats', 'scipy.integrate', "
        "'scipy.interpolate', 'numdifftools', 'autograd.scipy', "
        "'pandas', 'formulaic') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "[]"


def test_470_autograd_scipy_imported_later_shares_the_special_functions():
    # A later ``import autograd.scipy`` (by the user, or by SurPyval where
    # it needs autograd's stats) runs the package as usual and takes the
    # module SurPyval loaded as its ``special``: one set of primitives,
    # whose derivatives work through either name.
    code = (
        "import surpyval, autograd.scipy, autograd.scipy.special as s; "
        "import autograd.scipy.stats.norm as n; "
        "from autograd import grad; "
        "import surpyval.univariate.parametric.distributions.gamma as g; "
        "print(autograd.scipy.special is s, g.agammaln is s.gammaln, "
        "round(float(grad(s.gammaln)(3.0)), 6), "
        "round(float(grad(n.logpdf)(0.5)), 6))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ["True", "True", "0.922784", "-0.5"]


def test_issue_2043_bounds_on_a_life_do_not_load_the_regressions():
    # A likelihood-ratio bound asked whether its model is a regression's by
    # importing the class, and pandas and formulaic with it: a second, and
    # twice the memory, for the first such bound of a process.
    code = (
        "import sys, surpyval; "
        "m = surpyval.Weibull.fit([1.0, 2.0, 4.0, 7.0, 9.0]); "
        "m.quantile_cb(0.1); m.quantile_cb(0.1, method='lr'); "
        "m.param_cb('beta', method='lr'); m.cb(3.0, on='sf', method='lr'); "
        "print(m.bound_check('beta').agrees); "
        "print(m.bound_check(0.1, on='quantile').agrees); "
        "print(sorted(m for m in ('pandas', 'formulaic', "
        "'surpyval.univariate.regression') if m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.splitlines() == ["True", "True", "[]"]


def test_issue_2043_a_regression_is_still_known_for_one():
    import copy
    import pickle

    import surpyval
    from surpyval.univariate.parametric._bound_check import _is_regression

    x, Z = [1.0, 2.0, 4.0, 7.0, 9.0, 12.0], [[0], [1], [0], [1], [0], [1]]
    model = surpyval.WeibullPH.fit(x, Z)
    for one in (model, copy.copy(model), copy.deepcopy(model)):
        assert _is_regression(one)
    assert not _is_regression(surpyval.Weibull.fit(x))
    # Read back by a process that has loaded no regression
    code = (
        "import sys, pickle, surpyval; "
        "from surpyval.univariate.parametric._bound_check import "
        "_is_regression; "
        "m = pickle.loads(sys.stdin.buffer.read()); "
        "print(_is_regression(m), m.bound_check('beta').agrees)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        input=pickle.dumps(model),
        capture_output=True,
        check=True,
    )
    assert out.stdout.split() == [b"True", b"True"]
