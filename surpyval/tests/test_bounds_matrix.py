"""The bounds coverage matrix of the documentation (``docs/Bounds
Matrix.rst``), written by ``scripts/bounds_matrix.py`` from
``docs/_data/bounds_matrix.json``: the committed page is what the
committed data renders to, and the data covers every model of the
conformance registry. (Calling every bound again takes an hour or more,
so the data is not regenerated here; ``docs/Contributing.rst`` says when
to regenerate it.)"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "bounds_matrix.py"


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


def test_every_registry_model_is_in_the_data(data):
    from surpyval.tests.conformance.registry import CASES

    cases = {case["case"]: case for case in data["cases"]}
    missing = sorted(case.name for case in CASES if case.name not in cases)
    assert not missing, (
        "registry cases missing from docs/_data/bounds_matrix.json: "
        f"{missing}; regenerate it (docs/Contributing.rst)"
    )
    classes = {row["model"] for row in data["survey_view"]["rows"]}
    absent = sorted(
        {c.model_class.rsplit(".", 1)[-1] for c in CASES} - classes
    )
    assert not absent, f"model classes missing from the survey view: {absent}"


def test_check_fails_on_a_stale_page(matrix, data, monkeypatch, tmp_path):
    stale = tmp_path / "page.rst"
    stale.write_text(matrix.render(data) + "an edit by hand\n")
    monkeypatch.setattr(matrix, "PAGE_PATH", stale)
    assert matrix.main(["--check"]) == 1
