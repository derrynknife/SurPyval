"""The caches that the conformance tests share can all be emptied
(``shared.clear_caches``), as a mutation run does before every test: a
result kept from before a fault was planted would hide the fault."""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from surpyval.tests.conformance import shared

FOLDER = Path(__file__).parent
CACHES = {"cache", "lru_cache", "cached_property"}


def _keeps(decorator):
    """Whether a decorator is one of ``functools``' caches, called or not,
    by its own name or as ``functools.cache``."""
    if isinstance(decorator, ast.Call):
        decorator = decorator.func
    name = getattr(decorator, "attr", getattr(decorator, "id", None))
    return name in CACHES


def _cached():
    """``(module, name, at the top)`` of every function in the folder's
    files that keeps what it returns, as they are written."""
    out = []
    for path in sorted(FOLDER.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                if any(map(_keeps, node.decorator_list)):
                    out.append((path.stem, node.name, node in tree.body))
    return out


def test_the_caches_are_found():
    found = {(module, name) for module, name, _ in _cached()}
    assert ("registry_families", "_fitted") in found
    assert ("test_maximum", "_own_fit") in found


@pytest.mark.parametrize(
    "module, name, at_the_top", [pytest.param(*c, id=c[1]) for c in _cached()]
)
def test_every_cache_of_the_folder_is_one_that_is_emptied(
    module, name, at_the_top
):
    """One within a function or a class would not be found, and so not
    emptied: write it at the top of its module."""
    assert at_the_top, f"{module}.{name} is not at the top of its module"
    loaded = importlib.import_module(f"{shared.__package__}.{module}")
    assert name in shared.function_caches(loaded)


EMPTIED = """
from surpyval.tests.conformance import registry_families, shared
from surpyval.tests.conformance import test_maximum as other
from surpyval.tests.conformance.registry import CASE_BY_NAME
case = CASE_BY_NAME["Weibull"]
before = shared.shared_fit(case)
registry_families.reference(case)
other._own_fit("Weibull")
kept = [registry_families._fitted, registry_families._reference]
kept.append(other._own_fit)
print([one.cache_info().currsize for one in kept], len(shared._PRINTS))
shared.clear_caches()
print([one.cache_info().currsize for one in kept], len(shared._PRINTS))
print(shared.shared_fit(case) is before)
"""


def test_they_are_emptied():
    """(In a process of its own: the tests of this one keep theirs.)"""
    said = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", EMPTIED],
        capture_output=True,
        text=True,
        check=False,
    )
    assert said.stdout.split("\n")[:3] == [
        "[1, 1, 1] 1",
        "[0, 0, 0] 0",
        "False",
    ], said.stderr
