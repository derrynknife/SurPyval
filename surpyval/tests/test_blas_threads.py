"""The root conftest pins BLAS to one thread in each pytest-xdist worker
(``_pin_blas_in_xdist_worker``), as CI does; a run without ``-n`` and a
pool size set in the environment are left alone."""

import os

import numpy as np  # noqa: F401  (loads the BLAS whose pool is checked)
import pytest

# The root conftest is the repository's, not the package's: an installed
# package's tests (the wheel check) run without it, and so without the pin.
conftest = pytest.importorskip(
    "conftest", reason="the repository's root conftest is not installed"
)
BLAS_THREAD_VARIABLES = conftest.BLAS_THREAD_VARIABLES


def test_each_xdist_worker_runs_one_blas_thread(request):
    threadpoolctl = pytest.importorskip("threadpoolctl")
    if not hasattr(request.config, "workerinput"):
        pytest.skip("only pinned in a pytest-xdist worker (run with -n)")
    if any(os.environ.get(name) for name in BLAS_THREAD_VARIABLES):
        pytest.skip("a pool size set in the environment is left alone")
    pools = threadpoolctl.threadpool_info()
    assert pools, "no BLAS or OpenMP pool found"
    assert {pool["num_threads"] for pool in pools} == {1}, pools
