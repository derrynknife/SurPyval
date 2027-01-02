"""The coverage map (``scripts/coverage_map.py``, ``docs/Coverage
Map.rst``): every bound the conformance registry declares has a
calibration study of its coverage or is on the list of those that do not
(principle 17)."""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

from surpyval.tests.calibration import _covers

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "coverage_map.py"
CALIBRATION = ROOT / "surpyval" / "tests" / "calibration"
STUDIES = sorted(CALIBRATION.glob("test_*.py"))

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="the script ships with the repository only"
)


@pytest.fixture(scope="module")
def tables():
    spec = importlib.util.spec_from_file_location("coverage_map", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("bounds_matrix", None)


def _show(keys):
    return "\n".join(f"  {k[0]}: {k[1]}:{k[2]} {k[3]}" for k in keys)


def test_the_committed_page_is_current(tables):
    assert (
        tables.main(["--check"]) == 0
    ), "docs/Coverage Map.rst is stale: run python scripts/coverage_map.py"


def test_a_stale_page_fails_the_check(tables, monkeypatch, tmp_path):
    stale = tmp_path / "page.rst"
    stale.write_text(tables.PAGE_PATH.read_text() + "by hand\n")
    monkeypatch.setattr(tables, "PAGE_PATH", stale)
    assert tables.main(["--check"]) == 1


def test_every_declared_bound_has_a_study_or_an_exemption(tables):
    missing = [
        key
        for key in tables.declared()
        if key not in tables.studies() and key not in tables.exemptions()
    ]
    assert not missing, (
        "these declared bounds have no study of their coverage and are not "
        "in coverage_exemptions.json. Write a study and declare them in its "
        "COVERS, or list them (python scripts/coverage_map.py exempt) and "
        f"say so in the pull request:\n{_show(missing)}"
    )


def test_a_new_bound_without_a_study_is_missing(tables, monkeypatch):
    """The check itself: an exemption taken off the list is found."""
    listed = dict(tables.exemptions())
    gone = next(k for k, v in listed.items() if v[0] == tables.NO_STUDY)
    del listed[gone]
    monkeypatch.setattr(tables, "exemptions", lambda: listed)
    with pytest.raises(AssertionError, match="no study of their coverage"):
        test_every_declared_bound_has_a_study_or_an_exemption(tables)


def test_no_exemption_is_out_of_date(tables):
    """An exempt bound is declared and has no study."""
    listed = tables.exemptions()
    gone = [k for k in listed if k not in tables.declared()]
    done = [k for k in listed if k in tables.studies()]
    how = "run python scripts/coverage_map.py exempt"
    assert not gone, f"no longer declared, {how}:\n{_show(gone)}"
    assert not done, f"these have a study now, {how}:\n{_show(done)}"


def test_the_same_bound_is_a_studied_one_the_suite_compares(tables):
    """The only reason but "no study yet": a bound that is a studied one
    transformed, where the conformance suite checks that it is."""
    same = {
        key: other
        for key, (why, other) in tables.exemptions().items()
        if why == tables.SAME
    }
    assert len(same) > 50
    for key, other in same.items():
        assert other in tables.studies(), (key, other)
        assert tables.checked_same(key, other), (key, other)


def test_what_is_not_the_same_bound(tables):
    key = ("KaplanMeier", "cb", "Hf", "wald")
    assert tables.checked_same(key, ("KaplanMeier", "cb", "sf", "wald"))
    for other in (
        ("KaplanMeier", "cb", "sf", "lr"),  # another method
        ("NelsonAalen", "cb", "sf", "wald"),  # another model
        ("KaplanMeier", "band", "sf", "wald"),  # another bound
        key,
    ):
        assert not tables.checked_same(key, other)
    # a percentile of -log(sf) is not -log of sf's percentile
    boot = ("KaplanMeier", "cb", "Hf", "bootstrap")
    assert not tables.checked_same(boot, (*boot[:2], "sf", "bootstrap"))
    # the density is no function of sf at one time
    for target in ("df", "hf"):
        key = ("Weibull", "cb", target, "wald")
        assert not tables.checked_same(key, ("Weibull", "cb", "sf", "wald"))


def test_every_study_names_a_bound_of_the_registry(tables):
    """A misspelt case or function would credit nothing, silently."""
    bounds = tables.declared()
    cases = {key[0] for key in bounds} | set(tables._case_class())
    wrong = [
        key
        for key in tables.studies()
        if key[0] not in cases
        or (key not in bounds and not tables.undeclared_reason(key))
    ]
    assert not wrong, f"no such declared bound:\n{_show(wrong)}"
    # and what is said to be undeclared is, and is studied
    for case, function, method in tables.UNDECLARED:

        def named(key):
            return (key[0], key[3]) == (case, method) and function in (
                None,
                key[1],
            )

        assert any(map(named, tables.studies())), (case, function, method)
        assert not any(map(named, bounds)), (case, function, method)


def _defined(path):
    """The test functions of a study, and the names it assigns."""
    tree = ast.parse(path.read_text())
    tests = {
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
    }
    names = {
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    return tests, names


def test_every_study_declares_what_it_covers():
    without = [p.name for p in STUDIES if "COVERS" not in _defined(p)[1]]
    assert not without, (
        "declare COVERS (surpyval/tests/calibration/_covers.py), or say why "
        f"there is none with no_registered_bound: {without}"
    )


def test_every_declared_test_exists():
    tests = {p.stem: _defined(p)[0] for p in STUDIES}
    missing = {
        f"{module}::{study.test}"
        for found in _covers.declared_studies().values()
        for module, study in found
        if study.test.split("[")[0] not in tests[module]
    }
    assert not missing, sorted(missing)


def test_the_plain_families_know_the_registrys_complete_cases(tables):
    from surpyval.tests.calibration import test_coverage_plain_families as p

    complete = {
        case
        for case, cls in tables._case_class().items()
        if case.endswith("[complete]")
        and cls == "Parametric"
        and case.split("[")[0] in p.FAMILIES
    }
    assert complete == set(p.COMPLETE_CASES)


def test_a_study_of_no_registered_bound_says_why():
    assert _covers.no_registered_bound("the size of a test") == ()
    with pytest.raises(ValueError, match="what the study checks"):
        _covers.no_registered_bound(" ")


def test_the_list_round_trips(tables, tmp_path):
    again = tmp_path / "again.json"
    again.write_text(tables.dump_exemptions(tables.exemptions()))
    assert tables.exemptions(again) == tables.exemptions()
    assert again.read_text() == tables.EXEMPT_PATH.read_text()
    assert tables.wanted_exemptions() == tables.exemptions()
