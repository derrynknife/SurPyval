"""MultivariateSurpyvalData with any number of axes of 2 or more, axis
names, serialisation, and the fitters that say how many axes they take."""

import importlib
import json
import os
import subprocess
import sys

import numpy as np
import pytest

import surpyval as sp
from surpyval.multivariate import (
    Clayton,
    Gaussian,
    Independence,
    MultivariateSurpyvalData,
)

ROWS = np.array(
    [
        [100.0, 3.0, 40.0],
        [250.0, 9.0, 80.0],
        [175.0, 4.0, 61.0],
        [320.0, 12.0, 90.0],
    ]
)
NAMES = ("hours", "landings", "cycles")


def _three():
    t = np.empty((4, 3, 2))
    t[..., 0] = [[10.0, 0.0, -np.inf]] * 4
    t[..., 1] = np.inf
    c = np.array([[0, 1, 0], [2, 0, 1], [0, 0, 0], [-1, 1, 1]])
    xl = ROWS.copy()
    xr = ROWS.copy()
    xl[1, 0], xr[1, 0] = 200.0, 260.0
    return MultivariateSurpyvalData(
        ROWS, c=c, n=[1, 2, 1, 3], t=t, xl=xl, xr=xr, names=NAMES
    )


def test_three_axes_both_layouts_and_shared_row():
    by_array = MultivariateSurpyvalData(ROWS, c=[0, 1, 0])
    by_cols = MultivariateSurpyvalData(list(ROWS.T), c=[0, 1, 0])
    assert (by_array.N, by_array.D) == (4, 3)
    np.testing.assert_array_equal(by_array.x, by_cols.x)
    np.testing.assert_array_equal(by_array.c, np.tile([0, 1, 0], (4, 1)))
    assert by_array.t.shape == (4, 3, 2)
    assert by_array.xl.shape == by_array.xr.shape == (4, 3)
    assert by_array.n.shape == (4,)


def test_dimension_any_axis_by_position_or_name():
    data = _three()
    for d, name in enumerate(NAMES):
        by_pos = data.dimension(d)
        by_name = data.dimension(name)
        for a, b in zip(by_pos, by_name):
            np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(by_pos[0], ROWS[:, d])
    np.testing.assert_array_equal(data.dimension(-1)[0], ROWS[:, 2])
    with pytest.raises(ValueError, match="3 axes"):
        data.dimension(3)
    with pytest.raises(ValueError, match="No axis is named 'starts'"):
        data.dimension("starts")


def test_one_axis_is_refused_pointing_to_surpyval_data():
    with pytest.raises(ValueError, match="SurpyvalData"):
        MultivariateSurpyvalData([[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="SurpyvalData"):
        MultivariateSurpyvalData(np.array([1.0, 2.0, 3.0]))


def test_names_are_checked():
    with pytest.raises(ValueError, match="one name per axis"):
        MultivariateSurpyvalData(ROWS, names=("hours", "landings"))
    with pytest.raises(ValueError, match="distinct"):
        MultivariateSurpyvalData(ROWS, names=("a", "a", "b"))


def test_messages_name_the_axis():
    x = ROWS.copy()
    x[2, 1] = np.nan
    with pytest.raises(ValueError, match=r"Series 1 \(landings\): .*NaN"):
        MultivariateSurpyvalData(x, names=NAMES)
    # without names, the message is unchanged
    with pytest.raises(ValueError, match=r"Series 1: .*NaN"):
        MultivariateSurpyvalData(x)
    with pytest.raises(ValueError, match=r"Series 2 \(cycles\) has \[5\]"):
        MultivariateSurpyvalData(ROWS, c=[0, 0, 5], names=NAMES)


@pytest.mark.parametrize("via", ["dict", "json", "file", "package"])
def test_round_trip_keeps_every_array_and_the_names(via, tmp_path):
    data = _three()
    if via == "dict":
        again = MultivariateSurpyvalData.from_dict(data.to_dict())
    elif via == "json":
        text = data.to_json()
        json.loads(text)  # strict JSON: no Infinity literals
        assert "Infinity" not in text
        again = MultivariateSurpyvalData.from_json(text)
    elif via == "file":
        path = tmp_path / "data.json"
        assert data.to_json(path) is None
        again = MultivariateSurpyvalData.from_json(path)
    else:
        again = sp.from_json(data.to_json())
    assert isinstance(again, MultivariateSurpyvalData)
    assert again.names == NAMES
    for key in ("x", "c", "n", "t", "xl", "xr"):
        np.testing.assert_array_equal(getattr(again, key), getattr(data, key))


def test_round_trip_without_names():
    data = MultivariateSurpyvalData(ROWS[:, :2])
    again = sp.from_dict(data.to_dict())
    assert again.names is None
    assert "names" not in data.to_dict()


def test_from_dict_refuses_another_class():
    with pytest.raises(ValueError, match="written by SurpyvalData"):
        MultivariateSurpyvalData.from_dict({"class": "SurpyvalData"})


def test_a_copula_of_two_series_refuses_three():
    # (the Clayton, Gumbel, Frank and Joe take up to ten:
    # test_archimedean_nd.py)
    family = Independence
    assert family.n_axes == 2
    with pytest.raises(ValueError, match=r"exactly 2 axes .*has 3 \(hours"):
        family.fit(_three(), margins=[sp.Weibull] * 3)
    with pytest.raises(ValueError, match="exactly 2 axes .*has 3"):
        family.fit(ROWS, margins=[sp.Weibull] * 3)


def test_the_elliptical_copulas_take_three_axes():
    # (the Gaussian and Student-t copulas of more than two series; their
    # own tests are in test_elliptical_nd.py)
    # Truncation of three or more series is taken since #1387 (it used to
    # be refused); the fit's own checks are in test_elliptical_nd.py.
    assert Gaussian.n_axes == 2
    # Four rows, two of them perfectly concordant in series 0 and 2: the fit
    # runs, and says the correlation has no finite maximum.
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = Gaussian.fit(_three(), margins=[sp.Weibull] * 3)
    assert len(model.margins) == 3


# The fit above in a fresh process, its search given at most CAP + 1
# evaluations (so one that would run on stops there, and fails, at once);
# prints the evaluations it used.
_COUNT_SEARCH = """
import warnings
import surpyval.multivariate.parametric.copula.copula as C
from surpyval.tests.multivariate.test_multivariate_axes import _three
import surpyval as sp
from surpyval.multivariate import Gaussian

CAP = {cap}
real = C.minimize
used = []

def minimize(fun, x0, **kw):
    kw["options"] = dict(kw.get("options") or {{}}, maxfev=CAP + 1)
    res = real(fun, x0, **kw)
    used.append(int(res.nfev))
    return res

C.minimize = minimize
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    Gaussian.fit(_three(), margins=[sp.Weibull] * 3)
print(max(used))
"""


def _vector_paths():
    """numpy's environment for each of the vector-instruction paths this
    machine has: as it is, and (where numpy dispatches to them here) with
    its AVX-512 kernels switched off, as on a CPU without them."""
    # By name: the module has no type stubs in some numpy releases.
    umath = importlib.import_module("numpy._core._multiarray_umath")
    __cpu_dispatch__ = umath.__cpu_dispatch__
    __cpu_features__ = umath.__cpu_features__

    paths = {"default": {}}
    wide = [
        f
        for f in __cpu_dispatch__
        if (f.startswith("AVX512") or f == "X86_V4")
        and __cpu_features__.get(f)
    ]
    if wide:
        paths["no AVX-512"] = {"NPY_DISABLE_CPU_FEATURES": ",".join(wide)}
    return paths


def test_a_correlation_running_to_one_stops_the_search_on_every_cpu_path():
    """#1919: with one correlation running to 1 (the fit above), the
    likelihood jumps between neighbouring floats near the singular
    matrix; the search, whose value tolerance then could never be met,
    ran to its 20,000 iterations with numpy's AVX-512 kernels (an hour on
    some runners) and stopped after 1,968 evaluations without them. It
    now stops at the edge (``_at_edge``) on either path, in a few hundred
    (581 with numpy 2.5). The paths run side by side."""
    cap = 1000
    running = {}
    for name, extra in _vector_paths().items():
        env = dict(os.environ, **extra)
        for var in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
        ):
            env[var] = "1"
        running[name] = subprocess.Popen(
            [sys.executable, "-c", _COUNT_SEARCH.format(cap=cap)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    try:
        for name, process in running.items():
            out, err = process.communicate(timeout=600)
            assert process.returncode == 0, err[-2000:]
            used = int(out.split()[-1])
            assert used <= cap, f"{name}: {used} evaluations"
    finally:
        for process in running.values():
            process.kill()
            process.communicate()


def test_a_collapsed_simplex_ends_the_search():
    """The search also stops when every point it last tried lies within
    a few units in the last place of its best one: its value tolerance,
    unmet only because the likelihood differs at those neighbouring
    floats, never will be (#1919). Points a little further off do not
    stop it."""
    from types import SimpleNamespace

    from surpyval.multivariate.parametric.copula.copula import _StalledSearch

    best = np.array([0.54875115, 1.32358726, 15.18866639])
    watch = _StalledSearch(lambda p: 0.0, 3, lambda t: False, lambda p: p)
    for k in range(watch.keep):
        near = best.copy()
        near[k % 3] = np.nextafter(near[k % 3], np.inf)
        watch.objective(near)
    with pytest.raises(StopIteration):
        watch.callback(SimpleNamespace(x=best))
    assert watch.stopped == "collapsed"

    # (off in any one coordinate, the others on it)
    for coordinate in range(3):
        watch = _StalledSearch(lambda p: 0.0, 3, lambda t: False, lambda p: p)
        for k in range(watch.keep):
            off = best.copy()
            off[coordinate] += 1e-12 * (k + 1)
            watch.objective(off)
        watch.callback(SimpleNamespace(x=best))
        assert watch.stopped is None


def _correlated(size=80):
    L = np.linalg.cholesky([[1, 0.5, 0.2], [0.5, 1, 0.4], [0.2, 0.4, 1]])
    return np.random.default_rng(1931).standard_normal((size, 3)) @ L.T


def test_1931_an_answer_of_a_collapsed_simplex_is_verified(monkeypatch):
    """The stop on a collapsed simplex says only that the search can go no
    further: its answer is checked, and polished, like any other. Here it
    stops the search after three iterations, far from the maximum."""
    from surpyval.multivariate.parametric.copula.copula import _StalledSearch

    margins = [sp.Normal.from_params([0.0, 1.0])] * 3
    full = Gaussian.fit(_correlated(), margins=margins)
    seen, stops = [], []

    def collapse(self, intermediate_result):
        seen.append(1)
        if len(seen) == 3:
            self.stopped = "collapsed"
            stops.append(np.array(self.to_bounded(intermediate_result.x)))
            raise StopIteration

    monkeypatch.setattr(_StalledSearch, "callback", collapse)
    model = Gaussian.fit(_correlated(), margins=margins)
    assert len(stops) == 1
    assert np.max(np.abs(stops[0] - full.params)) > 1e-3
    assert model.maximum == "not proven"
    np.testing.assert_allclose(model.params, full.params, atol=1e-5)


def test_1931_the_search_is_given_its_evaluation_cap(monkeypatch):
    # scipy sets no maxfev where maxiter is given: the search asks for one
    from surpyval.multivariate.parametric.copula import copula

    given, real = [], copula.minimize

    def recorded(fun, x0, **options):
        given.append(options["options"])
        return real(fun, x0, **options)

    monkeypatch.setattr(copula, "minimize", recorded)
    Gaussian.fit(_correlated(), margins=[sp.Normal.from_params([0, 1])] * 3)
    assert given and all(o["maxfev"] == 20000 for o in given)


def test_the_edge_is_a_nearly_singular_correlation_matrix():
    """Where the search stops: a correlation matrix whose smallest
    eigenvalue is below 1e-10."""
    from surpyval.multivariate.parametric.copula.elliptical_nd import (
        EllipticalCopulaND,
    )

    nd = EllipticalCopulaND("Gaussian", 3, "unstructured")
    assert not nd._at_edge(np.array([0.5, 0.2, 0.4]))
    # rho_0_1 = 1 - 1e-13: smallest eigenvalue about 1e-13
    assert nd._at_edge(np.array([1 - 1e-13, 0.3, 0.3]))
    # a smallest eigenvalue of 1e-6 is not yet the edge, nor of 1e-9
    # (#1931: well-identified fits lie there)
    assert not nd._at_edge(np.array([1 - 1e-6, 0.3, 0.3]))
    assert not nd._at_edge(np.array([1 - 1e-9, 0.3, 0.3]))


def test_copula_fit_of_the_data_object_equals_the_arrays():
    margins = [
        sp.Weibull.from_params([10, 2]),
        sp.Weibull.from_params([20, 3]),
    ]
    X = Clayton.from_params([2.0], margins).random(200, random_state=0)
    c = (X > [14.0, 25.0]).astype(int)
    X = np.minimum(X, [14.0, 25.0])
    arrays = Clayton.fit(X, c=c, margins=[sp.Weibull, sp.Weibull])
    data = MultivariateSurpyvalData(X, c=c, names=("pump", "motor"))
    by_data = Clayton.fit(data, margins=[sp.Weibull, sp.Weibull])
    np.testing.assert_array_equal(by_data.params, arrays.params)
    with pytest.raises(ValueError, match="leave out c"):
        Clayton.fit(data, c=c, margins=[sp.Weibull, sp.Weibull])
