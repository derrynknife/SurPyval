"""The work a call does, counted the same way on every machine.

A test that a computation is fast enough (not quadratic, not looping to
a limit) held a wall-clock time below a ceiling; the clock measures the
machine and its load as much as the code. What these tests guard is the
work, and the work of the package's own Python code is countable:

- ``lines``: the lines of the package's code (not the tests', numpy's or
  scipy's) executed, ``sys.settrace``'s line events in its frames. A
  loop over items or pairs in Python, the usual form of a quadratic
  defect, multiplies it; numpy's and scipy's own code is not counted,
  so the count is the same under every numpy and scipy version that
  takes the same branches.
- ``peak``: the largest memory held at once, ``tracemalloc``'s peak
  (numpy's arrays included). An n-by-n array, the vectorised form of a
  quadratic defect, multiplies it.

A count limit is enforced as the call runs: the call is stopped with an
``AssertionError`` as soon as it passes ``lines``, so a defect that
would run for minutes fails within the limit's own work.

Neither count sees a quadratic inside one C call that holds no n-by-n
memory (``list.index`` per item, a sort per item in C); a test whose
defect was of that form keeps a different check.
"""

from __future__ import annotations

import os
import sys
import threading
import tracemalloc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import surpyval

_PACKAGE = os.path.dirname(os.path.abspath(surpyval.__file__))
_TESTS = os.path.join(_PACKAGE, "tests")


def _in_package(filename: str) -> bool:
    path = os.path.abspath(filename)
    return path.startswith(_PACKAGE) and not path.startswith(_TESTS)


@dataclass
class Work:
    """What a block did: ``lines`` of the package's code executed and the
    ``peak`` memory held at once, in bytes, above what was held before."""

    lines: int = 0
    peak: int = 0


@contextmanager
def counted_work(max_lines: int | None = None) -> Iterator[Work]:
    """Count the work of the block (``Work``). With ``max_lines``, the
    block is stopped with an ``AssertionError`` once its package lines
    pass it.

    The counting slows the block's Python code several times over; use it
    on a call whose work is the thing tested, not around a whole fit
    whose speed does not matter."""
    work = Work()
    files: dict[str, bool] = {}

    def local(frame, event, arg):
        if event == "line":
            work.lines += 1
            if max_lines is not None and work.lines > max_lines:
                raise AssertionError(
                    f"more than {max_lines} lines of the package's code"
                )
        return local

    def tracer(frame, event, arg):
        name = frame.f_code.co_filename
        inside = files.get(name)
        if inside is None:
            inside = files[name] = _in_package(name)
        return local if inside else None

    tracing = tracemalloc.is_tracing()
    if not tracing:
        tracemalloc.start()
    before, _ = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    previous = sys.gettrace()
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("counted_work runs on the main thread only")
    sys.settrace(tracer)
    try:
        yield work
    finally:
        sys.settrace(previous)
        _, peak = tracemalloc.get_traced_memory()
        if not tracing:
            tracemalloc.stop()
        work.peak = max(peak - before, 0)
