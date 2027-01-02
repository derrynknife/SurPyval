"""The bounds coverage matrix of the documentation (``docs/Bounds
Matrix.rst``), written by ``scripts/bounds_matrix.py`` from
``docs/_data/bounds_matrix.json``: the committed page is what the
committed data renders to, and the data covers every model of the
conformance registry. (Calling every bound again takes an hour or more,
so the data is not regenerated here; ``docs/Contributing.rst`` says when
to regenerate it.)"""

import ast
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "bounds_matrix.py"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="the script ships with the repository only"
)


@pytest.fixture(scope="module")
def matrix():
    spec = importlib.util.spec_from_file_location("bounds_matrix", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["bounds_matrix"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("bounds_matrix", None)


@pytest.fixture(scope="module")
def data(matrix):
    return json.loads(matrix.JSON_PATH.read_text())


def test_the_committed_page_is_the_data_rendered(matrix, data):
    page = matrix.PAGE_PATH.read_text()
    assert page == matrix.render(data), (
        "docs/Bounds Matrix.rst is not what docs/_data/bounds_matrix.json "
        "renders to: run python scripts/bounds_matrix.py render"
    )
    assert matrix.main(["--check"]) == 0


def test_every_registry_model_is_in_the_data(matrix, data):
    from surpyval.tests.conformance.registry import CASES

    cases = {case["case"]: case for case in data["cases"]}
    missing = sorted(case.name for case in CASES if case.name not in cases)
    assert not missing, (
        "registry cases missing from docs/_data/bounds_matrix.json: "
        f"{missing}; collect them alone and rebuild "
        "(docs/Contributing.rst, The bounds matrix): "
        "python scripts/bounds_matrix.py collect --case NAME, then extras, "
        "recheck, recall and retime with --case NAME, then build --into"
    )
    classes = {row["model"] for row in matrix.survey_view(data)["rows"]}
    absent = sorted(
        {c.model_class.rsplit(".", 1)[-1] for c in CASES} - classes
    )
    assert not absent, f"model classes missing from the survey view: {absent}"


def test_check_fails_on_a_stale_page(matrix, data, monkeypatch, tmp_path):
    stale = tmp_path / "page.rst"
    stale.write_text(matrix.render(data) + "an edit by hand\n")
    monkeypatch.setattr(matrix, "PAGE_PATH", stale)
    assert matrix.main(["--check"]) == 1


def _defined_tests(path):
    """The test functions a module defines, at its top level or in a
    class."""
    tree = ast.parse(path.read_text())
    names = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names |= {
                f"{node.name}::{n.name}"
                for n in node.body
                if isinstance(n, ast.FunctionDef)
            }
    return names


def test_every_recorded_reference_exists(matrix):
    # (read, not run: a node id whose test is renamed or removed fails)
    nodes = set(matrix.REFERENCE_TESTS.values())
    missing = []
    for node in sorted(nodes):
        path, _, name = node.partition("::")
        name = name.split("[")[0]
        file = ROOT / path
        if not file.exists() or name not in _defined_tests(file):
            missing.append(node)
    assert (
        not missing
    ), f"REFERENCE_TESTS name tests that do not exist: {missing}"
    assert len(matrix.REFERENCE_TESTS) >= 40


def test_the_coverage_marks_are_the_studies_declarations(matrix, data):
    """A cell is marked (c) where a study declares it, by the first."""
    marked = {}
    for case in data["cases"]:
        for row in case["rows"]:
            for kind, cell in row["cells"].items():
                if cell.get("evidence") == "coverage":
                    key = (case["case"], row["function"], row["target"], kind)
                    marked[key] = data["sources"][cell["source"]]
    again = json.loads(json.dumps(data))
    matrix.annotate_studies(again, matrix.coverage_studies())
    assert (
        again["cases"] == data["cases"]
    ), "a study's COVERS changed: run python scripts/bounds_matrix.py studies"
    assert len(marked) > 700
    matrix.annotate_studies(again, {})
    assert not any(
        cell.get("evidence") == "coverage"
        for case in again["cases"]
        for row in case["rows"]
        for cell in row["cells"].values()
    )


#: Refusals and the class the rule gives them (the review's examples, and
#: six cells sampled in review).
REFUSALS = [
    # "are built for X, not for this model": not built
    (
        "'method' must be one of 'wald', 'lr', 'bootstrap', 'bca' or "
        "'parametric_bootstrap'; got 'exact'. CoxLewis.next_failure_sf_cb "
        "has no exact bound: exact bounds are built for a CrowAMSAA model "
        "(Crow's) and an HPP (chi-square), not for this model. Use "
        "method='wald' (the default).",
        "not built",
    ),
    # "no closed-form (exact) interval is built ..." whatever its ending
    (
        "'method' must be one of 'wald', 'lr', 'bootstrap' or 'bca'; got "
        "'exact'. Weibull.mean_cb has no exact bound: an offset, "
        "limited-failure proportion, zero-inflation fraction or hazard "
        "ratio is a second parameter, and no closed-form (exact) interval "
        "is built with one. Use method='wald' (the default).",
        "not built",
    ),
    (
        "'method' must be one of 'wald', 'lr', 'bootstrap' or 'bca'; got "
        "'exact'. LogNormal.mrl_cb has no exact bound: an offset, "
        "limited-failure proportion, zero-inflation fraction or hazard "
        "ratio is a second parameter, and no closed-form (exact) interval "
        "is built with one. Use method='wald' (the default).",
        "not built",
    ),
    (
        "'method' must be one of 'wald', 'lr', 'bootstrap' or 'bca'; got "
        "'exact'. LogNormal.cs_cb has no exact bound: an offset, "
        "limited-failure proportion, zero-inflation fraction or hazard "
        "ratio is a second parameter, and no closed-form (exact) interval "
        "is built with one. Use method='wald' (the default).",
        "not built",
    ),
    (
        "Weibull.mean_cb, method='exact', has no exact bound: no "
        "closed-form (exact) interval is built for the mean. Use "
        "method='lr' or method='wald'.",
        "not built",
    ),
    (
        "Weibull.cb(on='hf'), method='exact', has no exact bound: no "
        "closed-form (exact) interval is built for the hazard of a family "
        "of two parameters. Use method='wald'.",
        "not built",
    ),
    (
        "'method' must be 'wald'; got 'exact'. Model.cb has no exact "
        "bound: no closed-form (exact) interval is built for it. Use "
        "method='wald' (the default).",
        "not built",
    ),
    # a reason the bound does not exist: by design
    (
        "'method' must be one of 'wald' or 'bootstrap'; got 'lr'. "
        "SemiParametricRegressionModel.cb has no likelihood-ratio bound: "
        "the baseline has no likelihood of its own to profile (the partial "
        "likelihood does not hold it). Use method='wald' (the default).",
        "by design",
    ),
    (
        "A vine copula has no closed form for its joint survival function "
        "or CDF, so no bound on them: it is the integral of the density "
        "over all the series, which SurPyval does not compute. Estimate it "
        "from draws (the proportion of `model.random(size, random_state)` "
        "in the region), or fit a Gaussian or Student-t copula, which has "
        "it.",
        "by design",
    ),
    (
        "'method' must be one of 'bootstrap', 'bca' or 'pivotal'; got "
        "'exact'. LogNormal.param_cb has no exact bound: it is built for a "
        "maximum-likelihood fit (how='MLE'), whose estimate it holds. Use "
        "method='bootstrap', 'bca' or 'pivotal'.",
        "by design",
    ),
    # the generic reasons of check_bound_method
    (
        "'method' must be 'wald'; got 'lr'. Model.cb has no "
        "likelihood-ratio bound: a likelihood-ratio search is not built "
        "for it. Use method='wald' (the default).",
        "not built",
    ),
    (
        "'method' must be 'wald'; got 'parametric_bootstrap'. Model.cb has "
        "no parametric bootstrap bound: the parametric bootstrap (data "
        "simulated from the fit and refitted) is not built for this bound. "
        "Use method='wald' (the default).",
        "not built",
    ),
]


#: A refusal whose words say it is a known gap (WeibullAH's
#: likelihood-ratio refusal, #1929, as the registry's fit gives it): not
#: built, though it gives a reason.
REFUSALS.append(
    (
        "'method' must be one of 'wald', 'bootstrap' or 'bca'; got 'lr'. "
        "WeibullAH.cb has no likelihood-ratio bound: its likelihood-ratio "
        "region can hold a second optimum, at a large Weibull shape, and "
        "the search can stop at the first, short of the region's extreme "
        "with no warning (a 95% upper bound on the hazard was found 7.8% "
        "short of a point inside the region); it is a known gap, refused "
        "until the search reaches the second optimum. Use "
        "method='bootstrap' or method='bca' (the case bootstrap).",
        "not built",
    )
)


#: "gap" in another sense (a recurrent model's gap time, a break in an
#: item's observation): by design, not a known gap. Both are the
#: package's own messages (recurrent_cox.py).
REFUSALS += [
    (
        "The Wei-Lin-Weissfeld model takes each item as observed without a "
        "break from time 0: 2 item(s) start later or have a gap. Use "
        "AndersenGill or PrenticeWilliamsPeterson, whose rows carry their "
        "own risk intervals.",
        "by design",
    ),
    (
        "`time_scale` must be 'total' (the item's age) or 'gap' (the time "
        "since its previous event); got 'calendar'.",
        "by design",
    ),
    # (a refusal in the words the rule takes, not a message of the package
    # today)
    (
        "'method' must be one of 'wald' or 'bootstrap'; got 'lr'. "
        "NormalAH.cb has no likelihood-ratio bound: the search can stop "
        "short of the region's extreme; it is a documented gap. Use "
        "method='bootstrap'.",
        "not built",
    ),
]


@pytest.mark.parametrize("message, expected", REFUSALS)
def test_refusal_class(matrix, message, expected):
    assert matrix.refusal_class(message) == expected


def test_a_decision_closes_only_a_refusal_giving_its_reason(matrix):
    vine = (
        "A vine copula has no closed form for its joint survival function "
        "or CDF, so no bound on them: it is the integral of the density "
        "over all the series, which SurPyval does not compute."
    )
    ifm = (
        "ClaytonCopula.cb has no likelihood-ratio bound: the two-stage "
        "(IFM) estimate does not maximise the joint likelihood of the "
        "copula and the margins it estimated."
    )
    args = ("cb", "lr")
    assert (
        matrix.closing_decision("VineCopula[D=3]", "CopulaModel", *args, vine)
        is None
    )
    assert matrix.closing_decision("ClaytonCopula", "CopulaModel", *args, ifm)


# -- What a user can check (coverage_check), on a few cases -------------------

CHECK_CASES = ("Weibull", "Bernoulli", "Weibull[lfp]", "AMHCopula")


@pytest.fixture(scope="module")
def checked(matrix, data):
    """The committed data cut to a few cases and marked by
    ``annotate_checks`` with the registry's own fits."""
    import copy

    small = copy.deepcopy(data)
    small["cases"] = [c for c in small["cases"] if c["case"] in CHECK_CASES]
    reasons = small["reasons"]
    ids = {text: i for i, text in enumerate(reasons)}

    def keep(text):
        if text not in ids:
            ids[text] = len(reasons)
            reasons.append(text)
        return ids[text]

    matrix.annotate_checks(small["cases"], keep)
    return small


def _cells(data, name):
    case = next(c for c in data["cases"] if c["case"] == name)
    return {
        (row["function"], row["target"], kind): cell
        for row in case["rows"]
        for kind, cell in row["cells"].items()
    }


def test_a_plain_weibull_cell_is_checkable(checked):
    cells = _cells(checked, "Weibull")
    assert cells[("cb", "sf", "wald")]["check"] == "yes"
    assert cells[("param_cb", None, "lr")]["check"] == "yes"
    assert cells[("quantile_cb", "qf", "bootstrap")]["check"] == "yes"
    assert cells[("mean_cb", None, "wald")]["check"] == "yes"
    # a bound function the check does not take, with the reason
    reason = checked["reasons"][
        cells[("mrl_cb", "mrl", "wald")]["check_reason"]
    ]
    assert cells[("mrl_cb", "mrl", "wald")]["check"] == "no"
    assert "does not take mrl_cb" in reason
    # a cell that is not offered is not marked
    assert "check" not in cells[("cb", "sf", "exact")]


@pytest.mark.parametrize(
    "name, words",
    [
        ("Bernoulli", "discrete distribution"),
        ("Weibull[lfp]", "limited-failure"),
        ("AMHCopula", "CopulaModel has no coverage_check yet"),
    ],
)
def test_a_case_the_check_cannot_take_says_why(checked, name, words):
    offered = [c for c in _cells(checked, name).values() if "check" in c]
    assert offered and all(c["check"] == "no" for c in offered)
    reasons = {checked["reasons"][c["check_reason"]] for c in offered}
    assert any(words in r for r in reasons), reasons


def test_the_page_and_survey_show_what_a_user_can_check(matrix, checked):
    page = matrix.render(checked)
    assert "What a user can check" in page
    view = matrix.check_view(checked)
    assert view["Parametric"]["checkable"] > 0
    rows = {r["model"]: r for r in matrix.survey_view(checked)["rows"]}
    assert rows["Parametric"]["user_check"]["checkable"] > 0
    assert rows["CopulaModel"]["user_check"]["checkable"] == 0


def _turnbull_band_view(matrix, data, cell):
    """The survey's band status of the NonParametric row of the data cut
    to the Turnbull case, every cell of its band row set to ``cell``."""
    import copy

    small = copy.deepcopy(data)
    small["cases"] = [c for c in small["cases"] if c["case"] == "Turnbull"]
    (case,) = small["cases"]
    (band,) = [r for r in case["rows"] if r["function"] == "band"]
    assert len(band["cells"]) > 1
    for kind in band["cells"]:
        band["cells"][kind] = dict(cell)
    (row,) = [
        r
        for r in matrix.survey_view(small)["rows"]
        if r["model"] == "NonParametric"
    ]
    return row["cells"]["band"]


def test_survey_reads_a_band_row_refused_by_design_from_its_cells(
    matrix, data
):
    # A band row whose every kind is refused by design is a refusal by
    # design, read from its cells as the other columns are, not a gap
    # (#1938): the Turnbull estimate of interval-censored data.
    by_design = {"state": matrix.REFUSED, "sub": "by design"}
    assert _turnbull_band_view(matrix, data, by_design)["status"] == "refused"
    # One kind refused as not built leaves a gap, as in another column.
    not_built = {"state": matrix.REFUSED, "sub": "not built"}
    cell = _turnbull_band_view(matrix, data, not_built)
    assert cell["status"] == "none"
    assert cell["missing"]


def test_unmarked_data_render_without_the_check(matrix, data):
    import copy

    # (as ``build`` left the data before it marked the cells)
    data = copy.deepcopy(data)
    for case in data["cases"]:
        for row in case["rows"]:
            for cell in row["cells"].values():
                cell.pop("check", None)
                cell.pop("check_reason", None)
    assert not matrix.has_checks(data)
    assert "What a user can check" not in matrix.render(data)
    rows = matrix.survey_view(data)["rows"]
    assert all("user_check" not in r for r in rows)


def test_annotate_writes_the_reasons_and_replaces_stale_marks(
    matrix, data, tmp_path, monkeypatch
):
    """``annotate(path)`` on a copy cut to a few cases, twice: the reasons
    it marks are written into the JSON's own list, and a second run gives
    the same JSON (a stale mark is replaced, not kept)."""
    import copy

    small = copy.deepcopy(data)
    small["cases"] = [c for c in small["cases"] if c["case"] in CHECK_CASES]
    # a stale mark on a cell the check cannot take, to be replaced
    for case in small["cases"]:
        if case["case"] == "AMHCopula":
            for row in case["rows"]:
                for cell in row["cells"].values():
                    if cell["state"] == "offered":
                        cell["check"] = "yes"
        if case["case"] == "Weibull":
            for row in case["rows"]:
                if (row["function"], row["target"]) == ("cb", "sf"):
                    # a stale reason on a checkable cell, and a stale mark
                    # on a cell that is not offered
                    row["cells"]["wald"]["check_reason"] = 0
                    row["cells"]["exact"]["check"] = "yes"
    # under tmp_path, ROOT with it (annotate names the file from ROOT)
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    path = tmp_path / "bounds_matrix.json"
    try:
        path.write_text(matrix.dump(small))
        matrix.annotate(path)
        first = path.read_text()
        once = json.loads(first)
        marked = [
            cell
            for _c, _r, _k, cell in matrix._iter_cells(once)
            if "check" in cell
        ]
        assert marked
        for cell in marked:
            if cell["check"] == "no":
                assert 0 <= cell["check_reason"] < len(once["reasons"])
        copula = [
            cell
            for case, _r, _k, cell in matrix._iter_cells(once)
            if case["case"] == "AMHCopula" and "check" in cell
        ]
        assert copula and all(c["check"] == "no" for c in copula)
        cells = _cells(once, "Weibull")
        assert cells[("cb", "sf", "wald")]["check"] == "yes"
        assert "check_reason" not in cells[("cb", "sf", "wald")]
        assert "check" not in cells[("cb", "sf", "exact")]
        matrix.annotate(path)
        assert path.read_text() == first
    finally:
        path.unlink(missing_ok=True)


def test_a_fixture_that_raises_is_not_checkable(matrix, data):
    def broken():
        raise RuntimeError("the fixture broke")

    reason = matrix.case_check("Weibull", "Parametric", fit=broken)
    assert reason and "RuntimeError: the fixture broke" in reason
    row = {"function": "cb", "target": "sf"}
    assert matrix.cell_check(reason, row, {"state": "offered"}) == (
        "no",
        reason,
    )


def test_the_page_section_gives_the_counts(matrix, checked):
    page = matrix.render(checked)
    section = page[page.index("What a user can check") :]
    view = matrix.check_view(checked)
    for cls, entry in view.items():
        line = (
            f"- {cls}: {entry['checkable']} of {entry['offered']} "
            "offered cells"
        )
        assert line in section, line
    # counted from the marks, by hand
    weibull = [c for c in _cells(checked, "Weibull").values() if "check" in c]
    para = [
        c
        for case in checked["cases"]
        if case["model_class"] == "Parametric"
        for row in case["rows"]
        for c in row["cells"].values()
        if "check" in c
    ]
    assert view["Parametric"]["offered"] == len(para)
    assert view["Parametric"]["checkable"] == sum(
        c["check"] == "yes" for c in para
    )
    assert (
        sum(c["check"] == "yes" for c in weibull)
        == view["Parametric"]["checkable"]
    )
    # classes in order of name, from data whose cases are not: the
    # Parametric cases first, then the copula's
    import copy

    shuffled = copy.deepcopy(checked)
    shuffled["cases"] = sorted(
        shuffled["cases"], key=lambda c: c["model_class"] != "Parametric"
    )
    assert shuffled["cases"][0]["model_class"] == "Parametric"
    assert list(matrix.check_view(shuffled))[0] == "Parametric"
    page = matrix.render(shuffled)
    section = page[page.index("What a user can check") :]
    order = [
        line.split(":")[0][2:]
        for line in section.splitlines()
        if line.startswith("- ")
    ]
    assert order == ["CopulaModel", "Parametric"]


# build imports the conformance suite's option sweep, whose marks the
# conformance conftest registers
@pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning")
def test_build_marks_what_a_user_can_check(
    matrix, data, monkeypatch, tmp_path
):
    """``build`` annotates the cases it builds (its calls replaced by the
    committed rows of two cases)."""
    import argparse
    import copy

    cases = {
        c["case"]: copy.deepcopy(c)
        for c in data["cases"]
        if c["case"] in ("Weibull", "AMHCopula")
    }

    class Builder:
        def __init__(self, cache, test_options, into=None):
            self.cache = cache
            self.reasons, self.sources = [], []
            self.candidates, self.rows_seen = set(), set()

        def case(self, name, _data):
            return cases[name]

        def keep(self, text):
            if text not in self.reasons:
                self.reasons.append(text)
            return self.reasons.index(text)

    monkeypatch.setattr(matrix, "_Builder", Builder)
    monkeypatch.setattr(
        matrix, "_load_cache", lambda cache: {n: None for n in cases}
    )
    monkeypatch.setattr(matrix, "REFERENCE_TESTS", {})
    monkeypatch.setattr(matrix, "coverage_studies", dict)
    out = tmp_path / "bm.json"
    monkeypatch.setattr(matrix, "JSON_PATH", out)
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    args = argparse.Namespace(
        cache="unused",
        timeout=60.0,
        commit="abc",
        date="2026-12-19",
        into=False,
    )
    matrix.build(args)
    built = json.loads(out.read_text())
    states = {
        case["case"]: {c["check"] for c in _iter(case) if "check" in c}
        for case in built["cases"]
    }
    assert "yes" in states["Weibull"]
    assert states["AMHCopula"] == {"no"}


def test_the_helpers_the_script_borrows_are_there(matrix):
    """The script calls functions of the conformance suite's own; ``build``,
    which nothing runs in full but a regeneration, raised at its first
    refusal after one of them was renamed (#1945)."""
    import inspect
    import re

    from surpyval.tests.conformance import test_options

    borrowed = set(re.findall(r"\bT\.(\w+)", inspect.getsource(matrix)))
    assert "_named_methods" in borrowed
    assert not {name for name in borrowed if not hasattr(test_options, name)}


def test_build_into_puts_its_cases_into_the_committed_data(
    matrix, data, monkeypatch, tmp_path
):
    """A new case, or one called again, needs no cache of all the others
    (#1945): they keep every cell, and the data their commit and date."""
    import argparse
    import copy

    before = copy.deepcopy(data)
    new = next(c for c in data["cases"] if c["case"] == "Weibull")
    before["cases"].remove(new)
    out = tmp_path / "bm.json"
    out.write_text(matrix.dump(before))
    monkeypatch.setattr(matrix, "JSON_PATH", out)
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    monkeypatch.setattr(matrix, "_decisions", lambda path: [])
    called = {
        "meta": {
            "case": "Weibull",
            "model_class": "surpyval.Parametric",
            "fitters": ["surpyval.Weibull"],
        },
        "calls": {
            "fit": {
                "status": "error",
                "error": "ValueError",
                "message": "made up",
            }
        },
        "recalls": {},
        "retimes": {},
        "commits": {"abc"},
    }
    monkeypatch.setattr(matrix, "_load_cache", lambda _: {"Weibull": called})
    monkeypatch.setattr(matrix, "REFERENCE_TESTS", {})
    monkeypatch.setattr(matrix, "coverage_studies", dict)
    args = argparse.Namespace(
        cache="unused", timeout=60.0, commit="", date="", into=True
    )
    matrix.build(args)
    built = json.loads(out.read_text())
    assert [c["case"] for c in built["cases"]] == [
        c["case"] for c in data["cases"]
    ]
    for case in built["cases"]:
        if case["case"] == "Weibull":
            assert case["fit"] == "error: ValueError made up"
            continue
        assert case in before["cases"]
    for key in ("commit", "date", "reasons", "sources"):
        assert built[key] == before[key]
    assert set(built["calls_made_on"]) == {
        "abc",
        *data.get("calls_made_on", [None]),
    }
    # The evidence of a case that is not in the cache is not astray
    monkeypatch.setattr(
        matrix, "REFERENCE_TESTS", {("LogNormal", "cb", "sf", "wald"): ()}
    )
    matrix.build(args)
    monkeypatch.setattr(
        matrix, "REFERENCE_TESTS", {("LogNormall", "cb", "sf", "wald"): ()}
    )
    with pytest.raises(SystemExit, match="LogNormall"):
        matrix.build(args)


def _iter(case):
    for row in case["rows"]:
        yield from row["cells"].values()


def test_a_parametric_regression_cell_is_checkable(matrix, data):
    """The parametric regressions have the check: a proportional
    hazards fit's function, parameter and quantile cells are marked
    checkable; a proportional odds fit's are not, with the reason."""
    import copy

    small = copy.deepcopy(data)
    small["cases"] = [
        c for c in small["cases"] if c["case"] in ("WeibullPH", "WeibullPO")
    ]
    reasons = small["reasons"]

    def keep(text):
        if text not in reasons:
            reasons.append(text)
        return reasons.index(text)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matrix.annotate_checks(small["cases"], keep)
    ph = _cells(small, "WeibullPH")
    for key in (
        ("cb", "sf", "wald"),
        ("param_cb", None, "lr"),
        ("quantile_cb", "qf", "wald"),
        ("mean_cb", None, "wald"),
    ):
        assert ph[key]["check"] == "yes", key
    po = [c for c in _cells(small, "WeibullPO").values() if "check" in c]
    assert po and all(c["check"] == "no" for c in po)
    assert any("Proportional Odds" in reasons[c["check_reason"]] for c in po)


# -- A nan the package documents (DOCUMENTED_NAN) -----------------------------

#: The warnings of the cases the entries were confirmed on, as the matrix
#: records them ("Category: message", cut at 300 characters).
ARA_RHO = (
    "RuntimeWarning: The Wald confidence bound on the parameter 'rho' is "
    "undefined: its variance from the inverse observed information is nan, "
    "so the information matrix is not positive definite (the estimate is "
    "at or near a boundary of the parameter space, or the l"
)
OFFSET_LR = (
    "RuntimeWarning: The likelihood-ratio region of this offset model at "
    "this level reaches the first failure with its offset, where the "
    "likelihood is unbounded (the density at the offset is not finite and "
    "positive, and a smaller shape makes it infinite): the data "
)
PARAM_ROW = {
    "kind_of_bound": "param",
    "function": "param_cb",
    "default": "wald",
}
CB_ROW = {"kind_of_bound": "function", "function": "cb", "default": "wald"}


def _nan_call(kind, warnings_seen, values=("nan", "nan")):
    finite = sum(v != "nan" for v in values)
    return {
        "status": "returned",
        "kind": kind,
        "result": {
            "shape": [len(values)],
            "size": len(values),
            "finite": finite,
            "nan": len(values) - finite,
            "values": [float(v) if v != "nan" else v for v in values],
        },
        "warnings": list(warnings_seen),
    }


@pytest.fixture
def fresh_used(matrix, monkeypatch):
    """DOCUMENTED_USED as a build starts it, empty."""
    monkeypatch.setattr(matrix, "DOCUMENTED_USED", set())
    return matrix


def _classify(matrix, call, row, case, cls):
    return matrix._classify(call, row, None, lambda *a: None, case, cls)


def test_a_documented_nan_with_its_warning_is_its_own_state(fresh_used):
    m = fresh_used
    state = _classify(
        m, _nan_call("wald", [ARA_RHO]), PARAM_ROW, "ARA", "RenewalModel"
    )
    assert state[0] == m.DOCUMENTED == "undefined on this fit: documented"
    assert state[1] == m.DOCUMENTED_NAN[("ARA", "param_cb", "wald")][0]
    assert state[2] == ARA_RHO
    # an entry keyed by "*" matches every function of the case
    state = _classify(
        m,
        _nan_call("lr", [OFFSET_LR]),
        CB_ROW,
        "Weibull[offset]",
        "Parametric",
    )
    assert state[0] == m.DOCUMENTED
    assert m.DOCUMENTED_USED == {
        ("ARA", "param_cb", "wald"),
        ("Weibull[offset]", "*", "lr"),
    }


def test_a_nan_with_other_words_stays_unexplained(fresh_used):
    m = fresh_used
    other = (
        "UserWarning: Only 0 bootstrap refits could be used, and a "
        "percentile interval needs at least 2, so the bounds are nan."
    )
    for call, row, case in (
        # another warning on a case with an entry
        (_nan_call("wald", [other]), PARAM_ROW, "ARA"),
        # the entry's words on another parameter ('q' is not 'rho')
        (
            _nan_call("wald", [ARA_RHO.replace("'rho'", "'q'")]),
            PARAM_ROW,
            "ARA",
        ),
        # the entry's words, of another kind than the entry's
        (_nan_call("lr", [ARA_RHO]), PARAM_ROW, "ARA"),
        # the entry's words, on a case with no entry
        (_nan_call("lr", [OFFSET_LR]), CB_ROW, "Weibull"),
    ):
        state = _classify(m, call, row, case, "Parametric")
        assert state[0] == m.UNEXPLAINED, (case, state)
        assert state[1].endswith("with a warning")
    assert not m.DOCUMENTED_USED


def test_a_nan_with_no_warning_stays_unexplained(fresh_used):
    m = fresh_used
    state = _classify(
        m, _nan_call("wald", []), PARAM_ROW, "ARA", "RenewalModel"
    )
    assert state[:2] == (
        m.UNEXPLAINED,
        "returned no finite number (NaN), with no warning",
    )
    # some numbers finite: not "every number nan", whatever the warning
    state = _classify(
        m,
        _nan_call("wald", [ARA_RHO], values=("nan", "0.5")),
        PARAM_ROW,
        "ARA",
        "RenewalModel",
    )
    assert state[0] != m.DOCUMENTED
    assert not m.DOCUMENTED_USED


def test_an_entry_no_call_matches_is_reported(fresh_used, monkeypatch):
    m = fresh_used
    spare = ("Weibull", "cb", "wald")
    monkeypatch.setitem(m.DOCUMENTED_NAN, spare, ("nowhere", r"never said"))
    _classify(
        m, _nan_call("wald", [ARA_RHO]), PARAM_ROW, "ARA", "RenewalModel"
    )
    unused = m.unused_documented_nan()
    assert str(spare) in unused
    assert str(("ARA", "param_cb", "wald")) not in unused
    assert len(unused) == len(m.DOCUMENTED_NAN) - 1


def test_the_wald_entries_match_the_packages_own_words(matrix):
    """The words of the Wald entries are those the package's warnings
    give (``surpyval.utils.linalg``), so a rewording fails here rather
    than turning every documented cell unexplained at the next build."""
    from surpyval.utils.linalg import wald_undefined, warn_wald_undefined

    for key, name, var, edges in (
        (("ARA", "param_cb", "wald"), "rho", float("nan"), (0, 1)),
        (("GeneralizedRenewal", "param_cb", "wald"), "q", -1.0, (None, None)),
        (("AMHCopula", "param_cb", "wald"), "theta", 0.1, (-1, 1)),
    ):
        p_hat = 1.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_wald_undefined(
                f"the parameter {name!r}",
                wald_undefined(p_hat, var, *edges),
            )
        text = f"RuntimeWarning: {caught[0].message}"[:300]
        assert matrix.re.search(matrix.DOCUMENTED_NAN[key][1], text), key


def test_the_student_t_entry_matches_the_packages_own_words(matrix):
    """The warning of the case's own fit, whose nu ran off (#1945)."""
    from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted

    model = fitted(CASE_BY_NAME["StudentTCopula"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bound = model.param_cb("nu", method="wald")
    assert np.isnan(bound).all()
    text = f"RuntimeWarning: {caught[0].message}"
    for case in ("StudentTCopula", "StudentTCopula[D=3]"):
        entry = matrix.DOCUMENTED_NAN[(case, "param_cb", "wald")]
        assert matrix.re.search(entry[1], text)


def test_a_documented_cell_counts_with_the_refusals_by_design(matrix, data):
    """On the page and in the survey's view: the totals count it as
    refused by design, the survey as refused by design, the table shows
    its own symbol, and the page lists it with the document it cites."""
    import copy

    small = copy.deepcopy(data)
    small["cases"] = [c for c in small["cases"] if c["case"] == "ARA"]
    row = next(
        r for r in small["cases"][0]["rows"] if r["function"] == "param_cb"
    )
    small["cases"][0]["rows"] = [row]
    # (the cell as it is without its DOCUMENTED_NAN entry)
    row["cells"]["wald"] = {
        "state": matrix.UNEXPLAINED,
        "sub": "returned no finite number (NaN), with a warning",
        "detail": 0,
        "refused_for": ["rho"],
        "call": "model.param_cb('rho', method='wald')",
    }
    before = matrix._totals(small)["all"]
    where = matrix.DOCUMENTED_NAN[("ARA", "param_cb", "wald")][0]
    small["reasons"].append(ARA_RHO)
    row["cells"]["wald"] = {
        "state": matrix.DOCUMENTED,
        "sub": where,
        "detail": len(small["reasons"]) - 1,
        "refused_for": ["rho"],
        "call": "model.param_cb('rho', method='wald')",
    }
    totals = matrix._totals(small)["all"]
    assert matrix.DOCUMENTED not in totals
    by_design = "refused (by design)"
    assert totals[by_design] == before.get(by_design, 0) + 1
    assert totals.get("unexplained", 0) == before.get("unexplained", 0) - 1
    assert matrix._by_design(row["cells"]["wald"], "wald")
    assert matrix._symbol([row["cells"]["wald"]]) == "∅"
    lists = matrix._lists(small)
    assert [i["case"] for i in lists["documented"]] == ["ARA"]
    assert not [i for i in lists["unexplained"] if i["kind"] == "wald"]
    page = matrix.render(small)
    section = page.split("Undefined on this fit: documented\n")[1]
    section = section.split("Still running at the limit")[0]
    assert where in section
    assert "model.param_cb('rho', method='wald')" in section
    assert "undefined on this fit, documented: every number nan" in page


def test_the_case_entry_beats_the_class_and_the_function_beats_star(
    fresh_used, monkeypatch
):
    m = fresh_used
    words = r"The Wald confidence bound on the parameter 'rho'"
    for key, where in (
        (("RenewalModel", "param_cb", "wald"), "the class's"),
        (("ARA", "*", "wald"), "the case's, any function"),
        (("ARA", "param_cb", "wald"), "the case's, this function"),
    ):
        monkeypatch.setitem(m.DOCUMENTED_NAN, key, (where, words))
    call = _nan_call("wald", [ARA_RHO])
    state = _classify(m, call, PARAM_ROW, "ARA", "RenewalModel")
    assert state[1] == "the case's, this function"
    monkeypatch.delitem(m.DOCUMENTED_NAN, ("ARA", "param_cb", "wald"))
    state = _classify(m, call, PARAM_ROW, "ARA", "RenewalModel")
    assert state[1] == "the case's, any function"
    monkeypatch.delitem(m.DOCUMENTED_NAN, ("ARA", "*", "wald"))
    state = _classify(m, call, PARAM_ROW, "ARA", "RenewalModel")
    assert state[1] == "the class's"


def test_the_detail_is_the_warning_that_matched(fresh_used):
    m = fresh_used
    first = (
        "RuntimeWarning: The bound was checked after the search and "
        "could not be confirmed."
    )
    call = _nan_call("lr", [first, OFFSET_LR])
    state = _classify(m, call, CB_ROW, "Weibull[offset]", "Parametric")
    assert state[0] == m.DOCUMENTED
    # (the second warning, its white space as the match read it)
    assert state[2] == " ".join(OFFSET_LR.split())


def test_a_long_warning_is_matched_whole(fresh_used):
    """A joint function's warning quotes every point of the query: the
    entry's words come after the first 300 characters of a long one."""
    m = fresh_used
    points = [[float(i), float(i + 1)] for i in range(30)]
    warning = (
        f"RuntimeWarning: The Wald confidence bound on sf at x = {points} "
        "is undefined: its delta-method variance is negative or not "
        "finite, so the parameter covariance is not positive definite."
    )
    assert len(warning) > 300 and len(warning) <= m.WARNING_KEEP
    state = _classify(
        m, _nan_call("wald", [warning]), CB_ROW, "AMHCopula", "CopulaModel"
    )
    assert state[0] == m.DOCUMENTED
    assert len(state[2]) <= 300


def test_a_documented_parameter_merges_as_a_refused_one(matrix, data):
    """A param_cb whose one parameter is documented and the others
    offered is offered, with the parameter listed, and the page lists it
    with its document; every parameter documented is documented."""
    from types import SimpleNamespace

    m = matrix
    assert m._merge(
        [
            (m.OFFERED, "", "", "alpha"),
            (m.DOCUMENTED, "the page", ARA_RHO, "rho"),
        ]
    ) == (m.OFFERED, "", "", ["rho"])
    assert m._merge(
        [
            (m.DOCUMENTED, "the page", ARA_RHO, "rho"),
            (m.DOCUMENTED, "the page", ARA_RHO, "q"),
        ]
    ) == (m.DOCUMENTED, "the page", ARA_RHO, ["rho", "q"])

    def returned(values, warnings_seen=()):
        call = _nan_call("wald", warnings_seen, values=values)
        call["kwargs"] = {"method": "wald"}
        return call

    row = {
        "function": "param_cb",
        "target": None,
        "kind_of_bound": "param",
        "parts": ["alpha", "beta", "rho"],
        "swept": ["wald"],
    }
    out = {**PARAM_ROW, "target": None}
    calls = {
        "param_cb|None|wald|alpha": returned(("1.0", "2.0")),
        "param_cb|None|wald|beta": returned(("0.5", "1.5")),
        "param_cb|None|wald|rho": returned(("nan", "nan"), [ARA_RHO]),
    }
    # (the conformance suite's refusal checks are not needed: no refusals)
    builder = m._Builder({}, SimpleNamespace(_refusal_problem=None))
    builder.current = "ARA"
    builder.recalls, builder.retimes = {}, {}
    # (the committed data's reasons first, so its cells' indices hold)
    for text in data["reasons"]:
        builder.keep(text)
    cell = builder.cell(
        row, out, calls, "param_cb|None|", "wald", "RenewalModel"
    )
    assert cell["state"] == m.OFFERED
    assert cell["refused_for"] == ["rho"]
    where = m.DOCUMENTED_NAN[("ARA", "param_cb", "wald")][0]
    assert builder.reasons[cell["documented"]["where"]] == where
    assert cell["documented"]["parts"] == ["rho"]

    import copy

    small = copy.deepcopy(data)
    small["cases"] = [c for c in small["cases"] if c["case"] == "ARA"]
    small["reasons"] = list(builder.reasons)
    target = next(
        r for r in small["cases"][0]["rows"] if r["function"] == "param_cb"
    )
    target["cells"]["wald"] = cell
    small["cases"][0]["rows"] = [target]
    lists = matrix._lists(small)
    assert [(i["case"], i["cell"]) for i in lists["documented"]] == [
        ("ARA", m.OFFERED)
    ]
    page = matrix.render(small)
    assert "model.param_cb('rho', method='wald')" in page
    assert (
        "undefined on this fit, documented: 0 cells (counted with the "
        "refusals by design), and 1 offered cell with a documented "
        "parameter (counted as offered)" in page
    )
    assert (
        "``model.param_cb('rho', method='wald')`` (the cell: offered, for "
        "its other parts)" in page
    )


def test_every_closing_decision_is_a_heading_of_decisions(matrix):
    headings = {
        line[4:].strip()
        for line in (ROOT / "DECISIONS.md").read_text().splitlines()
        if line.startswith("### ")
    }
    missing = sorted(
        {v[0] for v in matrix.CLOSED_BY_DECISION.values()} - headings
    )
    assert not missing, (
        "CLOSED_BY_DECISION cites decisions that are not headings of "
        f"DECISIONS.md: {missing}"
    )


def test_documented_parts_merge_whatever_their_order(matrix):
    """Nothing offered, a refused part and a documented part: the cell
    shows the refusal, in either order."""
    m = matrix
    refused = (m.REFUSED, "by design", "", "alpha")
    documented = (m.DOCUMENTED, "the page", ARA_RHO, "rho")
    want = (m.REFUSED, "by design", "", [])
    assert m._merge([refused, documented]) == want
    assert m._merge([documented, refused]) == want


def test_a_row_refused_but_for_a_documented_cell_has_no_gap(matrix, data):
    """Every kind of a bound function refused or documented: the function
    does not apply to the fit, so its refusals are no gap of a kind."""
    import copy

    small = copy.deepcopy(data)
    small["cases"] = [c for c in small["cases"] if c["case"] == "Weibull"]
    row = next(
        r for r in small["cases"][0]["rows"] if r["function"] == "mean_cb"
    )
    small["reasons"].append("this bound is not built for this model")
    reason = len(small["reasons"]) - 1
    for kind in row["cells"]:
        row["cells"][kind] = {
            "state": matrix.REFUSED,
            "sub": "not built",
            "reason": reason,
        }
    row["cells"]["lr"] = {"state": matrix.DOCUMENTED, "sub": "the page"}
    gaps = [
        g for g in matrix._lists(small)["gaps"] if "mean_cb" in g["functions"]
    ]
    assert not gaps


def test_a_call_keeps_each_warning_whole_to_its_limit(matrix):
    class Caught:
        def __init__(self, message):
            self.category, self.message = RuntimeWarning, message

    long = "x" * 5000
    kept = matrix._kept_warnings(
        [Caught("a"), Caught("a"), Caught(long), Caught("b"), Caught("c")]
    )
    assert kept[0] == "RuntimeWarning: a"
    assert len(kept[1]) == matrix.WARNING_KEEP > 300
    assert kept[2] == "RuntimeWarning: b"
    assert len(kept) == 3


def _aliased_warning(name):
    return (
        f"UserWarning: The coefficient {name!r} was not estimated: its "
        "covariate column is aliased (constant, or a combination of the "
        "other columns; see model.aliased), so the data say nothing about "
        "it and it has no confidence bound by any method. nan is returned."
    )


@pytest.mark.parametrize("kind", ["wald", "lr", "bootstrap"])
def test_issue_1946_an_aliased_coefficient_is_not_applicable(fresh_used, kind):
    """A bound on a coefficient the fit aliased (listed in
    ``model.aliased``) is nan, with the package's warning naming it, by
    every kind: not applicable, as a fixed parameter's is, and not
    unexplained. A cell with an estimated parameter shows that one."""
    m = fresh_used
    call = _nan_call(kind, [_aliased_warning("coef_0")])
    state = m._classify(
        call, PARAM_ROW, None, lambda *a: None, "CoxPH", "CoxPH", "coef_0"
    )
    assert state == (m.NOT_APPLICABLE, "an aliased coefficient", "")
    assert not m.DOCUMENTED_USED
    # the warning naming another coefficient, a number that is not nan,
    # no warning, or a function's bound: not an aliased coefficient's
    for other, row, part in (
        (_nan_call(kind, [_aliased_warning("coef_1")]), PARAM_ROW, "coef_0"),
        (
            _nan_call(kind, [_aliased_warning("coef_0")], ("nan", "0.5")),
            PARAM_ROW,
            "coef_0",
        ),
        (_nan_call(kind, []), PARAM_ROW, "coef_0"),
        (call, CB_ROW, "coef_0"),
        (call, PARAM_ROW, None),
    ):
        state = m._classify(
            other, row, None, lambda *a: None, "CoxPH", "CoxPH", part
        )
        assert state[0] != m.NOT_APPLICABLE, (other, row, part, state)
    offered = (m.OFFERED, "", "", "coef_1")
    aliased = (m.NOT_APPLICABLE, "an aliased coefficient", "", "coef_0")
    assert m._merge([aliased, offered])[0] == m.OFFERED
    assert m._merge([aliased])[0] == m.NOT_APPLICABLE


def test_issue_1946_the_aliased_words_are_the_packages_own(matrix):
    """The words the classifier reads are those the package's bound on
    an aliased coefficient gives (the case of #1936's report: CoxPH on
    right-truncated data, its one covariate a column of zeros)."""
    from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted

    model = fitted(CASE_BY_NAME["CoxPH[right-truncated]"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.param_cb("coef_0")
    seen = [f"{w.category.__name__}: {w.message}" for w in caught]
    call = _nan_call("wald", seen)
    assert matrix._aliased_part(call, "coef_0"), seen


def test_the_page_says_which_calls_were_not_timed_alone(matrix, data):
    # The count left out a bootstrap that ran out of time when called again
    # with more replicates, and the later parameters of a cell whose
    # earlier one did finish alone.
    cells = {
        "timed": {"sub": "still running after 60 s", "seconds": 300.0},
        "not timed": {"sub": "still running after 60 s"},
        "resampled": {
            "sub": "still running after 60 s",
            "n_boot": 200,
            "did_not_finish": 60.0,
        },
        "stopped": {"sub": "not called for 'b'", "refused_for": ["b"]},
        "finished": {
            "sub": "not called for 'b', 'c'",
            "refused_for": ["b", "c"],
            "seconds": 89.0,
        },
    }
    for cell in cells.values():
        cell["state"] = "slow"
    settings = {"retime_cap_seconds": 300.0}

    def said(*names):
        row = {"cells": {name: cells[name] for name in names}}
        shown = {"settings": settings, "cases": [{"rows": [row]}]}
        return matrix._not_timed_alone(shown)

    text = said(*cells)
    assert "except in 3 of the cells" in text
    assert "1: a bootstrap that ran out of time" in text
    assert "3 parameters in 2 cells (the one that ran out was" in text
    every = "A call still running at the limit was timed again alone, "
    every += "up to 300 s."
    assert said("timed") == said() == every
    # The committed data: 14 + 2 + 17, and the 9 parameters of one case.
    text = matrix._not_timed_alone(data)
    slow = [c for *_, c in matrix._iter_cells(data) if c["state"] == "slow"]
    untimed = [c for c in slow if "seconds" not in c]
    assert f"except in {len(untimed)} of the cells" in text


def test_the_page_names_the_commits_the_calls_were_made_on(
    matrix, monkeypatch, tmp_path
):
    # ``--commit`` is what the data are given as of, not where the calls
    # were made: a cache is filled on a branch and kept over merges.
    page = {"commit": "f" * 40, "date": "2026-12-22"}
    assert "do not record the commit" in matrix._provenance(page)
    calls = [("a" * 40, "case-1"), ("b" * 40 + " with uncommitted changes", 2)]
    for code, name in calls:
        monkeypatch.setattr(matrix, "_code", lambda code=code: code)
        with open(tmp_path / f"{name}.jsonl", "w") as handle:
            matrix._emit(handle, {"type": "case", "case": str(name)})
            matrix._emit(handle, {"type": "call", "key": "fit"})
    made_on = matrix._made_on(matrix._load_cache(tmp_path))
    assert made_on == [code for code, _ in calls]
    text = matrix._provenance({**page, "calls_made_on": made_on})
    assert text.endswith(
        "made on the code of commit ``aaaaaaaaaaaa``, ``bbbbbbbbbbbb`` with "
        "uncommitted changes."
    )
    # A cache from before the calls recorded it
    with open(tmp_path / "old.jsonl", "w") as handle:
        handle.write('{"type": "case", "case": "old"}\n')
        handle.write('{"type": "call", "key": "fit"}\n')
    made_on = matrix._made_on(matrix._load_cache(tmp_path))
    text = matrix._provenance({**page, "calls_made_on": made_on})
    assert text.endswith(", and others not recorded.")
