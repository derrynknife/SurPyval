"""The nodes written down, put into the package's own likelihood, beside
today's: the error of each against a much finer grid, for every kind of joint
model of the conformance suite, at the estimate and around it. And the time of
each in numpy. Seeds fixed before the first run."""

import dataclasses
import sys
import time
import warnings

import autograd
import numpy as np

import surpyval as sp
from surpyval.degradation import LinearPath, SplinePath
from surpyval.tests.conformance import registry_fixtures as fx
from surpyval.univariate.joint import _likelihood as lk
from surpyval.univariate.joint._gradient import neg_ll_gradient
from surpyval.univariate.joint.joint_model import internal_theta

warnings.simplefilter("ignore")


def written_down(theta, model, arrays):
    """Every item's ``(centre, root)``: the normal law of its varying
    parameters given its readings and the hazard factor of its failure. One
    linear solve, as the mode search's objective without the survival is
    quadratic."""
    layout, V = model.layout, list(model.layout.varying)
    away = dict(theta)
    away["log_alpha"] = np.asarray(theta["log_alpha"], float) * 0 + 1e4

    def law(items, d, t, readings):
        b = theta["mu"][V][None, :] + items.Z @ theta["Delta"][V].T
        _, g, H = lk._mode_objective(away, layout, model.path, items, b, d, t,
                                     model.centre, readings)
        W = np.linalg.inv(H)
        return b - np.einsum("nij,nj->ni", W, g), np.linalg.cholesky(W)

    aft = layout.survival == "AFT"
    zero = np.zeros(len(arrays.w))
    own = law(arrays, zero if aft else arrays.d, zero if aft else arrays.T, True)
    if not arrays.truncated.any():
        return own, None
    sub = arrays.take(arrays.truncated).of_any_cause()
    none = np.zeros(len(sub.w))
    return own, law(sub, none, none, False)


def fits():
    d, dc = fx.joint_data(), fx.joint_causes_data()
    W = sp.Weibull
    yield "value", sp.WeibullJointPH, d
    yield "slope", sp.JointPH(W, link="slope"), d
    yield "cumulative", sp.JointPH(W, link="cumulative"), d
    yield "value+slope", sp.JointPH(W, link=["value", "slope"]), d
    yield "lag", sp.JointPH(W, lag=90.0), d
    yield "weight", sp.JointPH(W, link="cumulative", weight=("exponential", 180.0)), d
    yield "diagonal", sp.JointPH(W, random_effects="diagonal"), d
    yield "spline", sp.JointPH(W, SplinePath.natural(df=2), varying=("level", "rate")), d
    yield "AFT", sp.WeibullJointAFT, d
    yield "causes", sp.WeibullJointPH, dc
    yield "AFT causes", sp.WeibullJointAFT, dc
    late = dict(d, tl=np.where(d["x"] > 200, 100.0, 0.0))
    yield "late entry", sp.WeibullJointPH, late
    x, c = np.column_stack([d["x"], d["x"]]), d["c"].copy()
    some = (np.arange(len(c)) % 3 == 0) & (c == 0)
    x[some] = np.column_stack([np.floor(x[some, 0] / 90) * 90, np.ceil(x[some, 0] / 90) * 90])
    c[some] = 2
    yield "intervals", sp.WeibullJointPH, dict(d, x=x, c=c, tl=None) if False else {**d, "x": x, "c": c}
    two = {"vibration": LinearPath, "temperature": LinearPath}
    vary = {"vibration": ("a", "b"), "temperature": ("a",)}
    yield "markers", sp.JointPH(W, two, varying=vary), fx.joint_markers_data()
    yield "mark+causes", sp.JointPH(W, two, varying=vary), fx.joint_marker_causes_data()


def compare(name, model, points=5):
    r = np.random.default_rng([20261228, 77])
    arrays, refs = model._fit_data.arrays, model._refs
    est = np.nan_to_num(np.asarray(model.params, float))
    lik, mask = model._model_at(est)
    cov = model.covariance()
    own = np.flatnonzero(mask)
    root = np.linalg.cholesky(cov[np.ix_(own, own)] + 1e-300 * np.eye(own.size))
    q = lik.layout.q
    fine_k = {1: 40, 2: 19, 3: 11, 4: 9}[q]
    for reach in (0.0, 1.0, 2.0):
        worst = np.zeros(4)
        tried = 0
        while tried < (1 if reach == 0 else points):
            th = est.copy()
            step = root @ r.normal(size=own.size)
            th[own] += reach * step
            if not model._valid_spread(th) or np.any(th[own] * est[own] < 0) and reach > 1:
                continue
            try:
                inside = internal_theta(th[own], lik.layout, refs)
                theta = lk.numeric_theta(inside)
                split, found, placed = lk.settled_nodes(theta, lik, arrays, (None, None), far=True)
            except (ValueError, np.linalg.LinAlgError):
                continue
            tried += 1
            closed = written_down(theta, split, arrays)

            def at(nodes_of, k):
                return float(lk.neg_ll_at(theta, split, arrays, tuple(lk.nodes_at(theta, split, arrays, nodes_of, k))))

            best = at(found, fine_k)
            more = {1: 25, 2: 13, 3: 9, 4: 7}[q]
            worst = np.maximum(worst, np.abs([at(found, 7) - best, at(closed, 7) - best, at(closed, more) - best, at(closed, fine_k) - best]))
        print(f"{name:12} q={q} at {reach:g} se: today's 7 {worst[0]:.0e} | written down 7 {worst[1]:.0e}, {more} {worst[2]:.0e} | the two finest apart {worst[3]:.0e}", flush=True)
    # the time at the estimate
    theta = lk.numeric_theta(internal_theta(est[own], lik.layout, refs))
    bounds = [b for b, m in zip(model.parameter_bounds, mask) if m]
    size = np.maximum(np.abs(est[own]), np.sqrt(np.diag(cov)[own]))

    def clock(f, n=8):
        f()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        return (time.perf_counter() - t0) / n * 1e3

    split, found, placed = lk.settled_nodes(theta, lik, arrays, (None, None), far=True)
    held = tuple(lk.nodes_at(theta, split, arrays, written_down(theta, split, arrays), 7))

    def new_value():
        nodes = lk.nodes_at(theta, split, arrays, written_down(theta, split, arrays), 7)
        return lk.neg_ll_at(theta, split, arrays, tuple(nodes))

    slope = autograd.grad(lambda o: lk.neg_ll_at(internal_theta(o, lik.layout, refs), split, arrays, held))
    old = neg_ll_gradient(est[own], lambda o: internal_theta(o, lik.layout, refs), split, arrays, found, size, bounds)
    new = slope(est[own])
    print(f"    ms: likelihood {clock(lambda: lk.settled_nodes(theta, lik, arrays, (None, None), far=True)):.1f} -> {clock(new_value):.1f}; slopes {clock(lambda: neg_ll_gradient(est[own], lambda o: internal_theta(o, lik.layout, refs), split, arrays, found, size, bounds)):.0f} -> {clock(lambda: slope(est[own])):.1f}, apart by {np.max(np.abs(old-new)*np.sqrt(np.diag(cov)[own])):.0e} per se", flush=True)


if __name__ == "__main__":
    for name, fitter, data in fits():
        if fitter is None or (len(sys.argv) > 1 and name not in sys.argv[1].split(",")):
            continue
        try:
            m = fitter.fit(**data)
            compare(name, m)
        except Exception as e:
            print(name, "FAILED", type(e).__name__, str(e)[:200], flush=True)
