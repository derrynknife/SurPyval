"""``utils.boxed_numpy``: ``autograd.numpy`` with a short way for plain
arguments gives what that gives, to the last bit and of the same type, and
its derivatives."""

import doctest

import autograd
import autograd.numpy as anp
import numpy as np
import pytest

from surpyval.utils import boxed_numpy as quick

X = np.array([0.3, 1.0, 2.5, 7.0])
B = np.array([True, False, True, False])

CALLS = {
    "exp of an array": ("exp", (X,), {}),
    "log of a number": ("log", (2.5,), {}),
    "sum along an axis": ("sum", (np.outer(X, X),), {"axis": 0}),
    "where, arrays": ("where", (B, X, -X), {}),
    "where, numbers": ("where", (B, 1.0, 0.0), {}),
    "where, plain Python": ("where", (True, 1, 2), {}),
    "where, one argument": ("where", (B,), {}),
    "where, by name": ("where", (B,), {"x": X, "y": 0.0}),
    "array of an array": ("array", (X,), {}),
    "array of a number": ("array", (3,), {}),
    "array of lists": ("array", ([[1.0, 2.0], [3.0, 4.0]],), {}),
    "array of a type": ("array", (X,), {"dtype": int}),
    "concatenate": ("concatenate", ([X, X],), {}),
    "hstack": ("hstack", ([X, X],), {}),
    "vstack": ("vstack", ([X, X],), {}),
    "column_stack": ("column_stack", ([X, X],), {}),
    "stack": ("stack", ([X, X],), {"axis": 1}),
    "append": ("append", (X, 1.0), {}),
    "std": ("std", (X,), {}),
    "shape": ("shape", (X,), {}),
    "ndim": ("ndim", (2.0,), {}),
    "einsum": ("einsum", ("i,i->", X, X), {}),
    "maximum": ("maximum", (X, 1.0), {}),
}


@pytest.mark.parametrize("call", CALLS)
def test_plain_arguments_give_the_same(call):
    name, args, kwargs = CALLS[call]
    got = getattr(quick, name)(*args, **kwargs)
    want = getattr(anp, name)(*args, **kwargs)
    assert type(got) is type(want)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    assert np.asarray(got).dtype == np.asarray(want).dtype


def _formula(m, theta):
    a, b = theta[0], theta[1]
    z = m.where(X > 1.0, m.log(X / a), m.array([a, b, a, b]))
    parts = m.concatenate([m.exp(-(z**2)), m.atleast_1d(m.maximum(a, b))])
    return m.sum(parts) + m.mean(m.stack([z, X * b])) + m.shape(z)[0] * b


def test_a_boxed_argument_is_differentiated():
    theta = np.array([1.7, 0.6])
    for derivative in (autograd.grad, autograd.hessian):
        got, want = (
            derivative(lambda t: _formula(m, t))(theta) for m in (quick, anp)
        )
        np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(
        autograd.elementwise_grad(quick.exp)(X),
        autograd.elementwise_grad(anp.exp)(X),
    )


def test_it_has_every_name_of_autograd_numpy():
    for name in vars(anp):
        assert hasattr(quick, name), name
    # (its types, and what is no function, are the same objects)
    assert quick.ndarray is np.ndarray and quick.pi == np.pi


def test_a_formula_runs_untraced_through_its_helpers(monkeypatch):
    """A Weibull's ``sf`` on numbers looks for no box, in the helper it
    calls either (``_stable.ratio_power``)."""
    from autograd import tracer

    from surpyval import Weibull

    Weibull.sf(X, 3.0, 2.0)
    looked, look = [], tracer.find_top_boxed_args

    def seen(args):
        looked.append(args)
        return look(args)

    monkeypatch.setattr(tracer, "find_top_boxed_args", seen)
    for name in ("sf", "ff", "df", "hf", "Hf", "log_df", "log_sf", "log_ff"):
        getattr(Weibull, name)(X, 3.0, 2.0)
    assert not looked


def test_no_example_of_numpys_is_collected_as_the_packages():
    found = doctest.DocTestFinder().find(quick)
    assert not any(test.examples for test in found)
