"""The release run's subsets for Python 3.11 and 3.13 (DECISIONS.md, 17 Dec
2026): the committed list of long tests is the one its script writes, and
the conformance sample keeps one parametrisation of each test per case."""

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not (ROOT / ".github" / "long_tests.txt").exists(),
    reason="the list and its script ship with the repository only",
)


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_list_is_what_the_script_writes():
    script = _module("scripts/long_tests.py", "_long_tests")
    with open(ROOT / ".github" / "test_durations.json") as f:
        durations = json.load(f)
    committed = (ROOT / ".github" / "long_tests.txt").read_text()
    assert committed == script.render(
        durations
    ), "regenerate it: python scripts/long_tests.py > .github/long_tests.txt"


def test_the_recorded_times_are_seconds_and_the_list_is_recorded():
    """Every recorded time is a finite, non-negative number of seconds (the
    balance and the list are computed from them), and every test the list
    names has a recorded time."""
    durations = _recorded()
    bad = {
        k: v
        for k, v in durations.items()
        if isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or v < 0
    }
    assert not bad, f"not a time in seconds: {sorted(bad.items())[:5]}"
    text = (ROOT / ".github" / "long_tests.txt").read_text()
    listed = [
        line for line in text.splitlines() if line and not line.startswith("#")
    ]
    assert listed, "the list names no test"
    missing = [i for i in listed if i not in durations]
    assert not missing, f"listed but not recorded: {missing[:5]}"


def test_the_list_leaves_out_conformance_and_short_tests():
    script = _module("scripts/long_tests.py", "_long_tests")
    durations = {
        "surpyval/tests/a.py::test_long": 61.0,
        "surpyval/tests/a.py::test_short": 59.0,
        "surpyval/tests/conformance/test_x.py::test_long[c]": 500.0,
    }
    assert script.long_tests(durations) == ["surpyval/tests/a.py::test_long"]


def test_the_tests_never_skipped_are_recorded_and_not_listed():
    """``NEVER_SKIP`` (tests that failed on 3.11 or 3.13 and not on 3.12)
    and the committed list agree: none is listed, and each is a recorded
    test, so a renamed one is noticed. The script leaves one out however
    long it takes, and drops no other test for it."""
    script = _module("scripts/long_tests.py", "_long_tests")
    never = script.NEVER_SKIP
    assert len(set(never)) == len(never)
    durations = _recorded()
    missing = [i for i in never if i not in durations]
    assert not missing, f"NEVER_SKIP names no recorded test: {missing}"
    text = (ROOT / ".github" / "long_tests.txt").read_text()
    listed = {i for i in text.splitlines() if i and not i.startswith("#")}
    assert not listed & set(never)
    over = {
        i
        for i, seconds in durations.items()
        if seconds > script.LIMIT and not i.startswith(script.CONFORMANCE)
    }
    assert listed == over - set(never)
    slow = {i: 10 * script.LIMIT for i in (*never, "surpyval/tests/a.py::t")}
    assert script.long_tests(slow) == ["surpyval/tests/a.py::t"]


def _item(nodeid, param_id=None, case=None, slow=False):
    callspec = None
    if param_id is not None:
        params = {} if case is None else {"case": SimpleNamespace(name=case)}
        callspec = SimpleNamespace(id=param_id, params=params)
    return SimpleNamespace(
        nodeid=nodeid,
        callspec=callspec,
        get_closest_marker=lambda name: slow if slow else None,
    )


def _root_conftest(config):
    """The root conftest pytest loaded (not imported again: it patches
    doctest and faulthandler as it loads)."""
    for plugin in config.pluginmanager.get_plugins():
        if hasattr(plugin, "_sampled_out"):
            return plugin
    raise AssertionError("the root conftest is not loaded")


def test_the_sample_keeps_one_parametrisation_per_test_and_case(
    pytestconfig,
):
    conftest = _root_conftest(pytestconfig)
    base = "surpyval/tests/conformance/test_x.py::test_a"
    items = [
        _item(f"{base}[{c}-{k}]", f"{c}-{k}", c)
        for c in ("Weibull", "Gamma")
        for k in range(5)
    ]
    items.append(_item(f"{base}[no-case]", "no-case"))
    items.append(_item("surpyval/tests/conformance/test_x.py::test_plain"))
    items.append(_item("surpyval/tests/test_y.py::test_b[W-1]", "W-1", "W"))
    out = conftest._sampled_out(items)
    kept = [i.nodeid for i in items if i.nodeid not in out]
    # one per case, and everything without a case or outside conformance
    assert sum("[Weibull-" in i for i in kept) == 1
    assert sum("[Gamma-" in i for i in kept) == 1
    assert f"{base}[no-case]" in kept
    assert "surpyval/tests/conformance/test_x.py::test_plain" in kept
    assert "surpyval/tests/test_y.py::test_b[W-1]" in kept
    # the choice depends on the ids alone, not their order
    assert conftest._sampled_out(items[::-1]) == out


def test_the_sample_of_the_quick_tests_is_part_of_the_whole_sample(
    pytestconfig,
):
    """A push runs the sample of the tests not marked slow on 3.11 and
    3.13 (``-m`` deselects before the sample is drawn). Whichever
    parametrisations are slow, those tests are in the whole sample, which
    the release runs, with the one the ids choose."""
    conftest = _root_conftest(pytestconfig)
    base = "surpyval/tests/conformance/test_x.py::test_a"

    def kept(slow):
        items = [
            _item(f"{base}[W-{k}]", f"W-{k}", "W", slow=k in slow)
            for k in range(5)
        ]
        quick = [i for k, i in enumerate(items) if k not in slow]
        return [
            {i.nodeid for i in some} - conftest._sampled_out(some)
            for some in (items, quick)
        ]

    (first,), _ = kept(())
    k = int(first[-2])
    whole, quick = kept((k,))
    assert len(quick) == 1 and first not in quick
    assert whole == quick | {first}
    # a slow one that was not chosen changes nothing
    assert kept(((k + 1) % 5,)) == [{first}, {first}]
    # all slow: the chosen one still runs in the whole sample
    assert kept(range(5)) == [{first}, set()]


def test_a_missing_list_is_an_error(tmp_path, pytestconfig):
    conftest = _root_conftest(pytestconfig)
    with pytest.raises(pytest.UsageError, match="--skip-listed"):
        conftest._listed(tmp_path / "missing.txt")


class _Config:
    """What the collection hook reads of pytest's config."""

    def __init__(self, **options):
        self.options = options
        self.deselected = []
        self.hook = SimpleNamespace(
            pytest_deselected=lambda items: self.deselected.extend(items)
        )

    def getoption(self, name):
        return self.options.get(name)


def _collect(conftest, items, **options):
    config = _Config(**options)
    items = list(items)
    conftest.pytest_collection_modifyitems(config, items)
    return [i.nodeid for i in items], [i.nodeid for i in config.deselected]


def test_the_options_deselect_before_the_parts_are_chosen(
    pytestconfig, tmp_path
):
    """End to end through the collection hook: ``--skip-listed`` and
    ``--conformance-sample`` drop what they leave out, and the parts of
    ``--shard`` together hold the rest exactly once."""
    conftest = _root_conftest(pytestconfig)
    base = "surpyval/tests/conformance/test_x.py::test_a"
    items = [
        _item(f"{base}[{c}-{k}]", f"{c}-{k}", c)
        for c in ("Weibull", "Gamma")
        for k in range(3)
    ]
    items += [_item(f"surpyval/tests/test_y.py::test_{k}") for k in "abcd"]
    listed = tmp_path / "long.txt"
    listed.write_text("# long\nsurpyval/tests/test_y.py::test_b\n")
    options = {"--skip-listed": str(listed), "--conformance-sample": True}
    kept, dropped = _collect(conftest, items, **options)
    assert "surpyval/tests/test_y.py::test_b" in dropped
    assert sum(i.startswith(base) for i in kept) == 2
    assert len(kept) + len(dropped) == len(items)
    parts = [
        _collect(conftest, items, **options, **{"--shard": f"{k}/2"})[0]
        for k in (1, 2)
    ]
    assert sorted(parts[0] + parts[1]) == sorted(kept)
    assert not set(parts[0]) & set(parts[1])
    # without the options, nothing is left out
    assert _collect(conftest, items)[0] == [i.nodeid for i in items]


def _parts(conftest, items, n, **options):
    """The tests of each of the ``n`` parts, through the collection
    hook."""
    return [
        _collect(conftest, items, **options, **{"--shard": f"{k}/{n}"})[0]
        for k in range(1, n + 1)
    ]


def _each_test_once(parts, ids):
    every = [i for part in parts for i in part]
    assert len(every) == len(set(every)), "a test is in two parts"
    assert set(every) == set(ids), "the parts are not the whole set"


def test_shared_units_are_one_part_and_the_parts_hold_each_test_once(
    pytestconfig, monkeypatch, tmp_path
):
    """A synthetic case: a module of ``SHARED_BY_MODULE`` and the tests of
    one parametrize id in a module of ``SHARED_BY_PARAMETER`` land in one
    part each, and the parts hold every test once, with and without
    recorded times."""
    conftest = _root_conftest(pytestconfig)
    whole = "surpyval/tests/test_whole.py"
    by_id = "surpyval/tests/test_by_id.py"
    monkeypatch.setattr(conftest, "SHARED_BY_MODULE", (whole,))
    monkeypatch.setattr(conftest, "SHARED_BY_PARAMETER", (by_id,))
    ids = [f"{whole}::test_{k}" for k in range(6)]
    ids += [f"{by_id}::test_{f}[{p}]" for f in "ab" for p in ("x", "y")]
    ids += [f"surpyval/tests/test_other.py::test_{k}" for k in range(20)]
    assert {conftest._shared_unit(i) for i in ids[:6]} == {whole}
    assert conftest._shared_unit(f"{by_id}::test_a[x]") == (
        conftest._shared_unit(f"{by_id}::test_b[x]")
    )
    # one unit a parameter, not one for the module
    assert conftest._shared_unit(f"{by_id}::test_a[x]") != (
        conftest._shared_unit(f"{by_id}::test_a[y]")
    )
    times = tmp_path / "times.json"
    times.write_text(json.dumps({i: float(len(i) % 7) for i in ids[::2]}))
    items = [_item(i) for i in ids]
    for options in ({}, {"--shard-durations": str(times)}):
        parts = _parts(conftest, items, 4, **options)
        _each_test_once(parts, ids)
        for together in (
            ids[:6],
            [f"{by_id}::test_{f}[x]" for f in "ab"],
            [f"{by_id}::test_{f}[y]" for f in "ab"],
        ):
            assert sum(bool(set(together) & set(p)) for p in parts) == 1


def _recorded():
    with open(ROOT / ".github" / "test_durations.json") as f:
        return json.load(f)


def test_the_registered_modules_exist(pytestconfig):
    """A renamed or removed module in a registry would group nothing."""
    conftest = _root_conftest(pytestconfig)
    for path in conftest.SHARED_BY_MODULE + conftest.SHARED_BY_PARAMETER:
        assert (ROOT / path).is_file(), path


@pytest.mark.parametrize(
    "n, subset", [(12, False), (4, True)], ids=["3.12-full", "subset"]
)
def test_the_parts_of_the_recorded_tests_hold_each_once(
    pytestconfig, n, subset
):
    """The CI layouts on the recorded test ids, through the collection
    hook: twelve parts of every test (3.12, on a push and the release),
    and four of the tests left after ``--skip-listed`` (3.11 and 3.13,
    nightly and on the release; the conformance sample needs the
    collected parameters, so it is not applied here).
    Every test is in exactly one part, and each unit of
    ``SHARED_BY_MODULE`` and ``SHARED_BY_PARAMETER`` in one."""
    conftest = _root_conftest(pytestconfig)
    ids = sorted(_recorded())
    options = {"--shard-durations": str(ROOT / ".github/test_durations.json")}
    if subset:
        listed = str(ROOT / ".github" / "long_tests.txt")
        options["--skip-listed"] = listed
        ids = [i for i in ids if i not in conftest._listed(listed)]
    parts = _parts(conftest, [_item(i) for i in ids], n, **options)
    _each_test_once(parts, ids)
    part_of = {i: k for k, part in enumerate(parts) for i in part}
    shared = {}
    for i in ids:
        unit = conftest._shared_unit(i)
        if unit != i:
            shared.setdefault(unit, set()).add(part_of[i])
    assert shared, "no shared unit among the recorded tests"
    split = {u: p for u, p in shared.items() if len(p) > 1}
    assert not split, f"units split over parts: {sorted(split)[:5]}"
    grouped = {u.split("::")[0] for u in shared}
    for path in conftest.SHARED_BY_MODULE:
        assert path in grouped, f"{path} has no recorded test"


class _XdistConfig:
    """What the scheduler hook and xdist's scheduler read of the config."""

    def __init__(self):
        self.option = SimpleNamespace(loadscopereorder=True)

    def getvalue(self, name):
        return {"dist": "loadgroup", "tx": ["2*popen"]}[name]

    def getoption(self, name):
        return None


def test_the_scheduler_gives_each_unit_one_scope(pytestconfig, monkeypatch):
    """Under ``--dist loadgroup`` xdist sends each scope to one worker; the
    hook's scheduler makes each shared unit one scope, and leaves every
    other test a scope of its own (as xdist's loadgroup does)."""
    pytest.importorskip("xdist")
    conftest = _root_conftest(pytestconfig)
    whole = "surpyval/tests/test_whole.py"
    by_id = "surpyval/tests/test_by_id.py"
    monkeypatch.setattr(conftest, "SHARED_BY_MODULE", (whole,))
    monkeypatch.setattr(conftest, "SHARED_BY_PARAMETER", (by_id,))
    scheduler = conftest.pytest_xdist_make_scheduler(_XdistConfig(), None)
    scope = scheduler._split_scope
    assert scope(f"{whole}::test_a") == scope(f"{whole}::test_b[1]") == whole
    assert scope(f"{by_id}::test_a[x]") == scope(f"{by_id}::test_b[x]")
    assert scope(f"{by_id}::test_a[x]") != scope(f"{by_id}::test_a[y]")
    other = "surpyval/tests/test_other.py"
    assert scope(f"{other}::test_a") != scope(f"{other}::test_b")
