"""numpy's ``pinv``, ``lstsq`` and full ``svd`` can hang on an ``inf``.

LAPACK's search for the singular vectors of a matrix with an infinite entry
ends in an error for most, but for some it never returns, and a hang inside
LAPACK cannot be interrupted. A Hessian far out in the parameter space
overflows to ``inf``, so the package goes through ``utils.linalg``'s
``finite_`` functions, which raise at once.
"""

import re
from pathlib import Path

import numpy as np
import pytest

import surpyval
from surpyval.utils.linalg import (
    finite_lstsq,
    finite_pinv,
    finite_svd,
    safe_inv,
)

PACKAGE = Path(surpyval.__file__).resolve().parent
BARE = re.compile(r"\blinalg\.(pinv|lstsq|svd)\(|\bimport .*\bpinv\b")


def test_a_finite_matrix_has_numpys_own_answer():
    rng = np.random.default_rng(0)
    for shape in [(3, 3), (6, 4), (2, 5), (1, 1)]:
        m, b = rng.normal(size=shape), rng.normal(size=shape[0])
        np.testing.assert_array_equal(finite_pinv(m), np.linalg.pinv(m))
        np.testing.assert_array_equal(
            finite_lstsq(m, b, rcond=None)[0],
            np.linalg.lstsq(m, b, rcond=None)[0],
        )
        for ours, theirs in zip(finite_svd(m), np.linalg.svd(m)):
            np.testing.assert_array_equal(ours, theirs)


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan])
@pytest.mark.parametrize(
    "call",
    [
        finite_pinv,
        finite_svd,
        safe_inv,
        lambda m: finite_lstsq(m, np.ones(len(m)), rcond=None),
    ],
)
def test_an_entry_that_is_not_finite_raises_at_once(call, bad):
    # every place in matrices of 1 to 6 rows; numpy's pinv never returned
    # for some of them
    rng = np.random.default_rng(1)
    for size in range(1, 7):
        for i in range(size):
            for j in range(i, size):
                m = rng.normal(size=(size, size))
                m = m + m.T
                m[i, j] = m[j, i] = bad
                if call is safe_inv:
                    # (where the plain inverse of such a matrix is finite,
                    # it is given)
                    try:
                        assert np.all(np.isfinite(call(m)))
                    except np.linalg.LinAlgError:
                        pass
                    continue
                with pytest.raises(np.linalg.LinAlgError, match="infinite"):
                    call(m)


@pytest.mark.parametrize("call", [finite_pinv, finite_svd, safe_inv])
@pytest.mark.parametrize(
    "m", [[[np.nan]], [[np.inf, 1.0], [1.0, 2.0]], [[np.inf], [1.0]]]
)
def test_one_or_two_rows_raise_too(call, m):
    # numpy 2.5.3 answers with zeros here, and 2.5.5 raises
    if call is safe_inv and len(m) == len(m[0]):
        try:  # (where the plain inverse is finite, it is given)
            assert np.all(np.isfinite(call(np.array(m))))
        except np.linalg.LinAlgError:
            pass
        return
    with pytest.raises(np.linalg.LinAlgError, match="infinite"):
        call(m)


def test_the_package_calls_no_bare_one():
    """``utils/linalg.py`` holds the guarded ones; the likelihood-ratio
    search (``_likelihood_ratio``) is frozen, and keeps its own three."""
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        name = path.relative_to(PACKAGE).as_posix()
        if name.startswith(("tests/", "_likelihood_ratio/")):
            continue
        if name == "utils/linalg.py":
            continue
        text = path.read_text()
        for m in BARE.finditer(text):
            if "compute_uv=False" in text[m.end() : m.end() + 200]:
                continue
            found.append(f"{name}:{text.count(chr(10), 0, m.start()) + 1}")
    assert not found, (
        f"{found} call numpy's pinv, lstsq or svd, which can hang on an "
        "infinite entry: use finite_pinv, finite_lstsq or finite_svd of "
        "surpyval.utils.linalg"
    )
