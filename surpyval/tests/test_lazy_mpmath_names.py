"""The likelihood-ratio code reaches mpmath through a lazy stand-in
(``precision.mpmath``), whose attributes are the top level's alone: a name
mpmath has elsewhere (``NoConvergence``) fails only when its line runs."""

import ast
from pathlib import Path

import pytest

import surpyval
from surpyval._likelihood_ratio import precision


@pytest.mark.skipif(not precision.available(), reason="mpmath not installed")
def test_every_name_taken_from_the_lazy_mpmath_exists():
    root = Path(surpyval.__file__).parent
    names = set()
    for path in root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        lazy = path == Path(precision.__file__) or "precision import" in source
        if "tests" in path.relative_to(root).parts or not lazy:
            continue
        for node in ast.walk(ast.parse(source)):
            chain: list[str] = []
            while isinstance(node, ast.Attribute):
                chain.insert(0, node.attr)
                node = node.value
            if chain and isinstance(node, ast.Name) and node.id == "mpmath":
                names.add((path.name, *chain))
    assert names
    missing = []
    for name, *chain in sorted(names):
        value = precision.mpmath
        for part in chain:
            if not hasattr(value, part):
                missing.append(f"{name}: mpmath.{'.'.join(chain)}")
                break
            value = getattr(value, part)
    assert not missing
