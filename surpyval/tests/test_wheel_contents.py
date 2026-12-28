"""The wheel installs the package ``surpyval`` and nothing beside it: until
0.36 it also put the repository's ``docs``, ``research``, ``scripts`` and
``stubs`` into the user's site-packages (#2527)."""

import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "pyproject.toml"

pytestmark = pytest.mark.skipif(
    not PROJECT.exists(),
    reason="pyproject.toml ships with the repository only",
)


def _installed(folders, find):
    """The top-level ``folders`` that setuptools takes for packages with the
    settings ``find`` (``[tool.setuptools.packages.find]``): any folder will
    do, with or without an ``__init__.py``, that an ``include`` pattern
    matches and no ``exclude`` pattern."""
    return {
        name
        for name in folders
        if any(fnmatchcase(name, p) for p in find.get("include", ["*"]))
        and not any(fnmatchcase(name, p) for p in find.get("exclude", []))
    }


def _settings():
    with open(PROJECT, "rb") as f:
        return tomllib.load(f)["tool"]["setuptools"]["packages"]["find"]


def test_the_wheel_holds_surpyval_alone():
    find = _settings()
    assert find["where"] == ["."]
    folders = {
        path.name
        for path in ROOT.iterdir()
        if path.is_dir()
        # (no Python name: a hidden folder, or a build's egg-info)
        and path.name.isidentifier() and any(path.rglob("*.py*"))
    }
    assert {"surpyval", "scripts", "docs", "stubs"} <= folders
    assert _installed(folders, find) == {"surpyval"}
    # as it was, the other folders went in too
    assert _installed(folders, {"where": ["."]}) == folders
    assert _installed(folders | {"tools", "benchmarks"}, find) == {"surpyval"}


def test_every_package_of_surpyval_is_still_installed():
    """The pattern takes the subpackages by their dotted names."""
    find = _settings()
    names = {
        ".".join(path.parent.relative_to(ROOT).parts)
        for path in (ROOT / "surpyval").rglob("*.py")
    }
    assert "surpyval.univariate.parametric" in names
    assert _installed(names, find) == names
