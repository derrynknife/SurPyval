"""No public function takes any keyword and reads none (principle 2: what a
call is given is used or refused). A method written ``def random(self, size,
**kwargs)`` that never looks at ``kwargs`` takes ``seed=1`` without a word."""

import ast
from pathlib import Path

import pytest

import surpyval as sp

PACKAGE = Path(sp.__file__).parent


def _returns(node):
    """Whether the function ``node`` returns a value: one that only raises,
    or hands on to a ``_refuse...`` of its own, says so to every call."""
    returned = [
        n.value
        for n in ast.walk(node)
        if isinstance(n, ast.Return) and n.value is not None
    ]
    return any(
        not (
            isinstance(value, ast.Call)
            and getattr(value.func, "attr", "").startswith("_refuse")
        )
        for value in returned
    )


def _unread(tree, where=""):
    """The public functions of ``tree`` that return a value and never read
    their ``**kwargs``."""
    out = []
    for node in ast.iter_child_nodes(tree):
        name = getattr(node, "name", "")
        if isinstance(node, ast.ClassDef):
            out += _unread(node, f"{where}{name}.")
        elif isinstance(node, ast.FunctionDef):
            # (``locals()`` reads them all)
            read = {
                n.id
                for part in node.body
                for n in ast.walk(part)
                if isinstance(n, ast.Name)
            }
            taken = node.args.kwarg
            if (
                taken is not None
                and not name.startswith("_")
                and not {taken.arg, "locals"} & read
                and _returns(node)
            ):
                out.append(where + name)
        elif hasattr(node, "body"):
            out += _unread(node, where)
    return out


def test_no_public_function_ignores_the_keywords_it_takes():
    found = [
        f"{path.relative_to(PACKAGE)}: {name}"
        for path in sorted(PACKAGE.rglob("*.py"))
        if "tests" not in path.relative_to(PACKAGE).parts
        for name in _unread(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert not found, found


def test_one_that_does_is_found():
    source = """
class Model:
    def random(self, size, **kwargs):
        return size
    def cb(self, *args, **kwargs):
        raise ValueError("no bound")
    def fit_from_df(self, df, **options):
        return fit(locals())
    def sf(self, x, **options):
        return evaluate(x, **options)
"""
    assert _unread(ast.parse(source)) == ["Model.random"]


@pytest.mark.parametrize("model", [sp.NeverOccurs, sp.InstantlyOccurs])
def test_the_models_of_one_time(model):
    for name in ("sf", "ff", "df", "hf", "Hf", "qf", "isf", "random"):
        call = getattr(model, name)
        call(1)
        with pytest.raises(TypeError, match="unexpected keyword"):
            call(1, seed=1)
    # Its mean up to a horizon is the whole of it, or none
    assert model.mean() == (float("inf") if model.sf(1.0) else 0.0)
    assert model.mean(tau=10) == (10.0 if model.sf(1.0) else 0.0)
    with pytest.raises(ValueError, match="tau = "):
        model.mean(tau=-1.0)
