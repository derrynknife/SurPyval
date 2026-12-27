"""The suite loads where only SurPyval's own dependencies and pytest are
installed: continuous integration collects it from the wheel in such an
environment. A test of an optional package asks for it with
``pytest.importorskip``, which skips the test there, or its file is listed
under the package in ``_OPTIONAL`` of ``surpyval/tests/conftest.py``. A
plain ``import`` at the top of any other file stops the whole
collection."""

import ast
import re
import sys
from importlib.metadata import requires
from pathlib import Path

import pytest

from surpyval.tests.conftest import _OPTIONAL

TESTS = Path(__file__).parent


def _installed_with_surpyval():
    """The top-level names that come with SurPyval and pytest."""
    needed = {"pytest", "surpyval"}
    for line in requires("surpyval") or []:
        name, _, marker = line.partition(";")
        if "extra" not in marker:
            needed.add(re.split(r"[^\w.-]", name.strip())[0].lower())
    return needed


def _imported_at_the_top(source):
    """The packages a module's top level imports without a condition."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.partition(".")[0]
        elif isinstance(node, ast.ImportFrom) and not node.level:
            yield (node.module or "").partition(".")[0]


def _listed(path, name):
    """Whether ``path`` (or a folder it is in) is left out without the
    package ``name``."""
    left_out = _OPTIONAL.get(name, [])
    return any(str(part) in left_out for part in (path, *path.parents))


def test_no_test_file_needs_an_optional_package_to_load():
    allowed = _installed_with_surpyval() | set(sys.stdlib_module_names)
    assert {"numpy", "scipy", "pandas"} <= allowed
    needing = {
        f"{path.relative_to(TESTS)}: {name}"
        for path in TESTS.rglob("*.py")
        for name in _imported_at_the_top(path.read_text(encoding="utf-8"))
        if name not in allowed and not _listed(path.relative_to(TESTS), name)
    }
    assert not needing, (
        "use pytest.importorskip for a package that SurPyval does not "
        f"install, or list the file in _OPTIONAL: {sorted(needing)}"
    )


@pytest.mark.parametrize(
    "source, names",
    [
        ("import mpmath as mp", ["mpmath"]),
        ("from flint import arb", ["flint"]),
        ("import scipy.stats", ["scipy"]),
        ("from . import helper", []),
        ("def f():\n    import mpmath", []),
        ('mp = pytest.importorskip("mpmath")', []),
    ],
)
def test_what_counts_as_an_import_at_the_top(source, names):
    assert list(_imported_at_the_top(source)) == names
