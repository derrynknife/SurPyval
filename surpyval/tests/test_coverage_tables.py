"""The parser of ``scripts/coverage_tables.py``, which reads the
calibration studies' printed reports out of a release run's job logs for
the documentation's coverage tables (``docs/Coverage.rst``)."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "coverage_tables.py"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="the script ships with the repository only"
)


@pytest.fixture(scope="module")
def tables():
    spec = importlib.util.spec_from_file_location("coverage_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # (registered first: its dataclass looks its module up by name)
    sys.modules["coverage_tables"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("coverage_tables", None)


# Lines as a saved job log holds them (job, step, time stamp, text),
# copied from run 49356749667.
JOB = "calibration / calibration (likelihood-ratio)\tUNKNOWN STEP\t"
LOG = [
    JOB + "2026-12-14T18:30:00.0000000Z ##[group]Run python -m pytest -rP "
    "--run-calibration surpyval/tests/calibration/test_coverage_parametric.py",
    JOB + "2026-12-14T18:31:00.0000000Z Weibull lr param_cb [0]: 0.5000 "
    "(target 0.9500, tolerance +/- 0.0477)",
    JOB + "2026-12-14T18:32:00.0000000Z " + "=" * 36 + " PASSES " + "=" * 36,
    JOB
    + "2026-12-14T18:32:00.0000000Z "
    + "_" * 19
    + " test_likelihood_ratio_coverage[Weibull] "
    + "_" * 20,
    JOB
    + "2026-12-14T18:32:00.0000000Z "
    + "-" * 29
    + " Captured stdout call "
    + "-" * 29,
    JOB + "2026-12-14T18:32:00.0000000Z Weibull lr param_cb [0]: 0.9767 "
    "(target 0.9500, tolerance +/- 0.0477)",
    JOB + "2026-12-14T18:32:00.0000000Z Weibull lr cb(sf, bound='lower') "
    "[2]: 0.9900 (target 0.9500, tolerance +/- 0.0477)",
    JOB
    + "2026-12-14T18:32:00.0000000Z "
    + "=" * 25
    + " pooled calibration coverage "
    + "=" * 25,
    JOB + "2026-12-14T18:32:00.0000000Z Weibull lr param_cb [1]: 0.1000 "
    "(target 0.9500, tolerance +/- 0.0477)",
]


def test_a_target_line(tables):
    out = tables.parse_line(
        "Weibull lr cb(sf, bound='lower') [2]: 0.9900 "
        "(target 0.9500, tolerance +/- 0.0477)"
    )
    assert out == {
        "label": "Weibull lr cb(sf, bound='lower')",
        "cell": "2",
        "observed": "0.9900",
        "target": "0.9500",
        "tolerance": "0.0477",
        "form": "target",
    }


def test_a_line_with_the_two_sides_misses(tables):
    out = tables.parse_line(
        "Gamma complete bootstrap param:alpha 90%: 0.8633 (below 0.1100, "
        "above 0.0267, no bound 0.0000; tolerance +/- 0.0620)"
    )
    assert out["label"] == "Gamma complete bootstrap param:alpha 90%"
    assert out["cell"] == ""
    assert out["form"] == "sides"
    assert (out["observed"], out["below"], out["above"]) == (
        "0.8633",
        "0.1100",
        "0.0267",
    )
    # the level is read from the label: the line prints no target
    assert (out["target"], out["tolerance"]) == ("0.90", "0.0620")


def test_a_bias_line_and_a_band_line(tables):
    bias = tables.parse_line(
        "Weibull standardised bias [1]: -0.0412 "
        "(target 0.0000, tolerance +/- 0.2949)"
    )
    assert (bias["label"], bias["cell"], bias["observed"]) == (
        "Weibull standardised bias",
        "1",
        "-0.0412",
    )
    band = tables.parse_line(
        "critical value 2.81 on [0.1, 0.9] (nair): P(inside) 0.9480 "
        "(target 0.9500, tolerance +/- 0.0167)"
    )
    assert band["label"] == "critical value 2.81 on [0.1, 0.9] (nair)"
    assert band["observed"] == "0.9480"


def test_other_lines_are_not_reports(tables):
    assert tables.parse_line("Weibull 30% censored") is None
    assert tables.parse_line("WeibullAL[Power] [2] fixed at 1.0") is None
    assert tables.parse_line("x: 0.5 against 0.4 (tolerance +/- 0.1)") is None


def test_a_log_keeps_the_passed_tests_lines_only(tables):
    job = tables.parse_log(LOG)
    assert job.files == [
        "surpyval/tests/calibration/test_coverage_parametric.py"
    ]
    # the line before PASSES (live output) and the one after the next
    # rule (the pooled summary) are not a passed test's report
    assert [(r["test"], r["label"], r["cell"]) for r in job.records] == [
        (
            "test_likelihood_ratio_coverage[Weibull]",
            "Weibull lr param_cb",
            "0",
        ),
        (
            "test_likelihood_ratio_coverage[Weibull]",
            "Weibull lr cb(sf, bound='lower')",
            "2",
        ),
    ]


def _stamp(text):
    return JOB + "2026-12-14T18:40:00.0000000Z " + text


def test_a_test_is_found_in_the_one_file_that_defines_it(tables, tmp_path):
    a = tmp_path / "surpyval" / "a.py"
    b = tmp_path / "surpyval" / "b.py"
    a.parent.mkdir()
    a.write_text("def test_x(k):\n    pass\n")
    b.write_text("def test_y(k):\n    pass\n")
    job = tables.Job(files=["surpyval/a.py", "surpyval/b.py"])
    assert tables.resolve_file("test_y[1]", [], job, str(tmp_path)) == (
        "surpyval/b.py"
    )
    with pytest.raises(ValueError):
        tables.resolve_file("test_z", [], job, str(tmp_path))


def test_a_name_two_files_share_is_told_apart_by_the_pooled_means(
    tables, tmp_path
):
    # Under xdist a passed test's header has no path: two files that
    # define test_x[1] are told apart by the pooled means printed with
    # each file's path (as in the multi-state studies of the run).
    for name in ("a", "b"):
        path = tmp_path / "surpyval" / f"{name}.py"
        path.parent.mkdir(exist_ok=True)
        path.write_text("def test_x(k):\n    pass\n")
    line = "{}: {} (target 0.9000, tolerance +/- 0.0447)"
    log = [
        _stamp(
            "##[group]Run python -m pytest -rP surpyval/a.py "
            "surpyval/b.py --deselect 'surpyval/b.py::test_x[2]'"
        ),
        _stamp("=" * 10 + " PASSES " + "=" * 10),
        _stamp("_" * 5 + " test_x[1] " + "_" * 5),
        _stamp(line.format("A [0]", "0.9000")),
        _stamp(line.format("A [1]", "0.8800")),
        _stamp("_" * 5 + " test_x[1] " + "_" * 5),
        _stamp(line.format("B [0]", "0.9200")),
        _stamp(line.format("B [1]", "0.9200")),
        _stamp("_" * 5 + " test_x[2] " + "_" * 5),
        _stamp(line.format("C [0]", "0.9100")),
        _stamp("=" * 10 + " pooled calibration coverage " + "=" * 10),
        _stamp("surpyval/a.py::test_x[1] at 0.9: mean 0.8900 over 2 cells"),
        _stamp("surpyval/b.py::test_x[1] at 0.9: mean 0.9200 over 2 cells"),
    ]
    job = tables.parse_log(log)
    assert job.deselected == {("surpyval/b.py", "test_x[2]")}
    blocks = {}
    for record in job.records:
        blocks.setdefault(record["block"], []).append(record)
    found = [
        tables.resolve_file(r[0]["test"], r, job, str(tmp_path))
        for r in blocks.values()
    ]
    # test_x[2] of b.py was deselected, so it is a.py's
    assert found == ["surpyval/a.py", "surpyval/b.py", "surpyval/a.py"]


def test_patterns_and_the_tolerance(tables):
    assert tables.glob("test_wald[Weibull-*]", "test_wald[Weibull-right]")
    # a bracket is itself, not a set of characters
    assert not tables.glob("test_wald[W]", "test_wald[Weibull]")
    assert tables.glob("", "anything")
    # 300 replicates at 95% and a slack of 0.01: the printed 0.0477
    assert round(tables.tolerance_of(0.95, 300, 0.01), 4) == 0.0477
    assert round(tables.tolerance_of(0.95, 1000, 0.01), 4) == 0.0307


def test_one_design_row_names_each_of_a_studys_lines(tables):
    """``{rest}`` is what the ``*`` ending the design's label matched."""
    row = {"test": "test_every_function[WeibullPH]", "label": "WeibullPH mean"}
    assert tables._fill("bound: {rest}", row, "WeibullPH *") == "bound: mean"
    # no closing ``*``, or more than one: nothing to name
    assert tables._fill("bound: {rest}", row, "WeibullPH mean") == "bound: "
    assert tables._fill("bound: {rest}", row, "*PH *") == "bound: "


def test_each_default_bound_line_has_a_design_row(tables):
    """The lines of the studies of the default bounds, as printed, each
    find a row of the design whose tolerance is the one printed."""
    design = tables.read_csv(
        str(SCRIPT.parents[1] / "docs" / "_data" / "coverage_design.csv")
    )
    printed = {
        (
            "test_coverage_everyday_curves",
            "test_stratified_cox_survival_curve",
            "CoxPH stratum 1 sf(6)",
        ): (0.95, 1000, "cb: stratum 1 sf(6) at Z = (1, 0.5)"),
        (
            "test_coverage_regression_functions",
            "test_every_function[WeibullAL[Power]]",
            "WeibullAL[Power] param_cb a",
        ): (0.95, 1000, "param_cb a"),
        (
            "test_coverage_degradation_processes",
            "test_process_bounds[lr-GammaProcess]",
            "GammaProcess lr sf(200)",
        ): (0.95, 500, "sf(200)"),
        (
            "test_sbc_recurrent_bayes",
            "test_credible_intervals_of_functions[hpp]",
            "HPP mtbf_cri",
        ): (0.90, 300, "mtbf_cri"),
    }
    for (file, test, label), (level, reps, quantity) in printed.items():
        row = {
            "file": file,
            "test": test,
            "label": label,
            "cell": "0",
            "form": "target",
            "target": str(level),
            "observed": str(level),
            "tolerance": f"{tables.tolerance_of(level, reps, 0.01):.4f}",
        }
        sections, missing, wrong = tables.build([row], design)
        assert not missing and not wrong
        (table,) = [t for part in sections.values() for t in part.values()]
        assert table.rows[0]["quantity"] == quantity
