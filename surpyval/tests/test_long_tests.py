"""The release run's subsets for Python 3.11 and 3.13 (DECISIONS.md, 17 Dec
2026): the committed list of long tests is the one its script writes, and
the conformance sample keeps one parametrisation of each test per case."""

import importlib.util
import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    not (ROOT / "ci" / "long_tests.txt").exists(),
    reason="the list and its script ship with the repository only",
)


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_list_is_what_the_script_writes():
    script = _module("scripts/long_tests.py", "_long_tests")
    with open(ROOT / "ci" / "test_durations.json") as f:
        durations = json.load(f)
    committed = (ROOT / "ci" / "long_tests.txt").read_text()
    assert committed == script.render(
        durations
    ), "regenerate it: python scripts/long_tests.py > ci/long_tests.txt"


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
    text = (ROOT / "ci" / "long_tests.txt").read_text()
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
    text = (ROOT / "ci" / "long_tests.txt").read_text()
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
    with open(ROOT / "ci" / "test_durations.json") as f:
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
    hook: twelve parts of every test (3.12, nightly and on the release),
    and four of the tests left after ``--skip-listed`` (3.11 and 3.13,
    nightly and on the release; the conformance sample needs the
    collected parameters, so it is not applied here).
    Every test is in exactly one part, and each unit of
    ``SHARED_BY_MODULE`` and ``SHARED_BY_PARAMETER`` in one."""
    conftest = _root_conftest(pytestconfig)
    ids = sorted(_recorded())
    options = {"--shard-durations": str(ROOT / "ci/test_durations.json")}
    if subset:
        listed = str(ROOT / "ci" / "long_tests.txt")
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


def test_quicker_than_leaves_out_the_slow_and_keeps_the_new(
    pytestconfig, monkeypatch, tmp_path
):
    """``--quicker-than``: a test recorded at the limit or more is left out,
    one with no recorded time is kept, and the recorded tests of one shared
    unit go by their time in all."""
    conftest = _root_conftest(pytestconfig)
    whole = "surpyval/tests/test_whole.py"
    by_id = "surpyval/tests/test_by_id.py"
    other = "surpyval/tests/test_other.py"
    monkeypatch.setattr(conftest, "SHARED_BY_MODULE", (whole,))
    monkeypatch.setattr(conftest, "SHARED_BY_PARAMETER", (by_id,))
    recorded = {
        f"{whole}::test_a": 1.9,
        f"{whole}::test_b": 0.1,
        f"{by_id}::test_a[x]": 1.5,
        f"{by_id}::test_b[x]": 1.5,
        f"{by_id}::test_a[y]": 0.5,
        f"{by_id}::test_b[y]": 0.5,
        f"{other}::test_quick": 1.999,
        f"{other}::test_at_the_limit": 2.0,
        f"{other}::test_slow": 300.0,
    }
    new = [f"{whole}::test_new", f"{by_id}::test_new[y]", f"{other}::test_new"]
    ids = [*recorded, *new]
    times = tmp_path / "times.json"
    times.write_text(json.dumps(recorded))
    options = {"--shard-durations": str(times), "--quicker-than": 2.0}
    kept, dropped = _collect(conftest, [_item(i) for i in ids], **options)
    assert set(kept) == {
        f"{whole}::test_new",
        f"{by_id}::test_a[y]",
        f"{by_id}::test_b[y]",
        f"{by_id}::test_new[y]",
        f"{other}::test_quick",
        f"{other}::test_new",
    }
    assert sorted(kept + dropped) == sorted(ids)
    # a unit is as slow when only its quick test is collected
    kept, _ = _collect(conftest, [_item(f"{whole}::test_b")], **options)
    assert kept == []


@pytest.mark.parametrize("path", [None, "missing.json"])
def test_quicker_than_without_times_is_an_error(pytestconfig, path):
    conftest = _root_conftest(pytestconfig)
    options = {"--shard-durations": path, "--quicker-than": 2.0}
    with pytest.raises(pytest.UsageError, match="--shard-durations"):
        _collect(conftest, [_item("surpyval/tests/a.py::test_a")], **options)


def test_the_quick_parts_of_the_recorded_tests_hold_each_once(pytestconfig):
    """A push's layout on the recorded ids: the quick parts and what is left
    out are all the tests, each once, and nothing left out is quick."""
    conftest = _root_conftest(pytestconfig)
    recorded = _recorded()
    ids = sorted(recorded)
    options = {
        "--shard-durations": str(ROOT / "ci/test_durations.json"),
        "--quicker-than": 2.0,
    }
    items = [_item(i) for i in ids]
    kept, dropped = _collect(conftest, items, **options)
    assert sorted(kept + dropped) == ids
    _each_test_once(_parts(conftest, items, 4, **options), kept)
    assert max(recorded[i] for i in kept) < 2.0
    alone = [i for i in dropped if conftest._shared_unit(i) == i]
    assert alone and min(recorded[i] for i in alone) >= 2.0


def test_the_times_are_kept_where_a_change_counts():
    """The publish workflow takes a job's pass from an earlier head that
    differs in ``.github/`` alone. Which tests a part holds hangs on the
    recorded times and the list of long tests, so these are not there: only
    links to them, for the nightly run that ``main``'s copy of the workflow
    starts on ``dev``."""
    for name in ("test_durations.json", "long_tests.txt"):
        link = ROOT / ".github" / name
        assert not (ROOT / "ci" / name).is_symlink()
        assert not link.exists() or link.is_symlink()
    workflows = (ROOT / ".github" / "workflows").glob("*.yml")
    for text in (path.read_text() for path in workflows):
        assert ".github/test_durations" not in text
        assert ".github/long_tests" not in text


def test_the_times_are_made_anew_from_the_logs():
    """``scripts/durations_from_logs.py``: a time in a log counts, a test no
    log names took under a second where the logs hold the whole suite, a new
    one has the time of a quick test, and a failed one keeps its own."""
    script = _module("scripts/durations_from_logs.py", "_from_logs")
    stamp = "2026-12-28T12:01:58.5379680Z "

    def log(k, *lines, more="", end=True):
        head = (
            f"##[group]Run python -m pytest -n auto --run-ml --shard={k}/2 "
            f"$COVERAGE {more} --store-durations=test-durations-3.12-{k}.json"
        )
        tail = f"==== {len(lines)} tests of a second or more ===="
        text = [head, *([tail] if end else []), *lines]
        return script.read_log("\n".join(stamp + line for line in text))

    first = log(1, "time 12.3 a.py::test_a[x y]", "time 1.0 a.py::test_b")
    second = log(2, "time 3.0 a.py::test_b")
    assert first == (
        {"a.py::test_a[x y]": 12.3, "a.py::test_b": 1.0},
        ("3.12", 1, 2),
        [],
    )
    assert script.is_whole([first[1], second[1]])
    # not the whole suite: a part missing, a part cut short, a subset
    assert not script.is_whole([first[1]])
    assert not script.is_whole([first[1], log(2, end=False)[1]])
    assert not script.is_whole([first[1], log(2, more="--quicker-than=2")[1]])
    listed = "\n".join(
        ["a.py::test_a[x y]"]
        + [f"a.py::test_{k}" for k in ("b", "quick", "was_slow", "new")]
        + ["", "5 tests collected in 0.1s"]
    )
    ids = script.collected(listed)
    assert len(ids) == 5
    recorded = {
        "a.py::test_b": 50.0,
        "a.py::test_quick": 0.2,
        "a.py::test_was_slow": 90.0,
        "a.py::test_gone": 0.4,
    }
    logs = [first[0], second[0]]
    assert script.renew(ids, recorded, logs, whole=True) == {
        "a.py::test_a[x y]": 12.3,
        "a.py::test_b": 2.0,
        "a.py::test_quick": 0.2,
        "a.py::test_was_slow": 0.3,
        "a.py::test_new": 0.3,
    }
    part = script.renew(ids, recorded, logs, whole=False)
    assert part["a.py::test_was_slow"] == 90.0
    # a test that failed, or whose worker died, may have stopped early: it
    # keeps its recorded time, and one without a time gets none
    third = log(
        2,
        "FAILED a.py::test_a[x y] - assert 1 - 2 == 3",
        "ERROR a.py::test_new",
        "FAILED a.py::test_was_slow - worker 'gw0' crashed while running",
        "FAILED a.py::test_b",
        "time 1.5 a.py::test_b",
    )
    assert third[0] == {"a.py::test_b": 1.5} and len(third[2]) == 4
    failed = script.failures(ids, third[2])
    assert failed == set(ids) - {"a.py::test_quick"}
    kept = script.renew(ids, recorded, [{}], whole=True, failed=failed)
    assert kept == {
        "a.py::test_b": 50.0,
        "a.py::test_quick": 0.2,
        "a.py::test_was_slow": 90.0,
    }


def _planned(mode):
    """What the workflow's ``plan`` job gives for one kind of run."""
    text = (ROOT / ".github/workflows/actions.yml").read_text()
    code = text.split("<<'PY'\n", 1)[1].split("\n          PY\n", 1)[0]
    done = subprocess.run(
        [sys.executable, "-"],
        input=textwrap.dedent(code),
        env={**os.environ, "MODE": mode},
        capture_output=True,
        text=True,
        check=True,
    )
    lines = done.stdout.splitlines()
    return {k: json.loads(v) for k, v in (x.split("=", 1) for x in lines)}


def test_what_each_kind_of_run_runs():
    """The release and the night run the whole suite on 3.12, in parts that
    are complete; a push runs quick parts alone, under names of their own
    (the publish workflow goes by names), and none of it measures
    coverage."""

    def by_set(mode):
        found = {}
        for part in _planned(mode)["tests"]["include"]:
            key = (part["python-version"], part["set"], part["subset"])
            assert part["coverage"] == (key == ("3.12", "", ""))
            found.setdefault((*key, part["parts"]), []).append(part["shard"])
        for (*_, n), shards in found.items():
            assert shards == list(range(1, n + 1))
        return {key[:3] for key in found}

    push, release, nightly = map(by_set, ("push", "release", "nightly"))
    versions = {"3.11", "3.12", "3.13"}
    assert release == nightly and {v for v, *_ in release} == versions
    assert ("3.12", "", "") in release
    assert {v for v, *_ in push} == versions and len(push) == 3
    assert all(s == "quick " and "--quicker-than=" in o for _, s, o in push)
    assert {s for _, s, _ in release} == {""}
    assert set(_planned("release")["doctests"]) == versions
    either = _planned("push")["doctests"] + _planned("nightly")["doctests"]
    assert set(either) == versions
    # the job that runs less of the PyMC tests on a push has its own name
    text = (ROOT / ".github/workflows/actions.yml").read_text()
    quick = "${{ needs.plan.outputs.mode == 'push' && ' (quick)' || '' }}"
    assert f"\n  pymc:\n    name: pymc{quick}\n" in text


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
