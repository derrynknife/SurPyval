"""Whether the record's pages can say "proven" where no theorem is named
(at b79c57c8 they do)."""

import importlib.util
import re
from pathlib import Path

import pytest

import surpyval

ROOT = Path(surpyval.__file__).resolve().parent.parent
WORD = re.compile(r"\b[Pp]roven\b")


def _script():
    path = ROOT / "scripts" / "proof_record.py"
    spec = importlib.util.spec_from_file_location("proof_record", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.parametrize("name", sorted(_script().TABLES))
def test_no_table_says_it_without_a_theorem(name):
    lines = _script().solution_table(name).splitlines()
    wrong = [s for s in lines if WORD.search(s) and "Theorem" not in s]
    assert not wrong, wrong


def test_no_row_says_it_in_its_own_words_without_a_theorem():
    script = _script()
    texts = ("models", "data", "on", "on_request", "exists_on", "peak_on")
    texts += ("needs", "none_where", "counted", "climb_on")
    wrong = [
        (row["models"][:40], key)
        for row in script.record()
        for key in texts
        if not row.get("proofs") and WORD.search(str(row.get(key, "")))
    ]
    assert not wrong, wrong


def test_a_condition_says_on_what_grounds():
    page = _script().render()
    bare = re.findall(r"(?m)^  - \*(?:Exactly when|Enough):\*.*", page)
    assert not [s for s in bare if not re.search("argued|Theorem", s)]


@pytest.mark.filterwarnings("ignore")
def test_a_theorem_on_one_kind_of_rows_is_not_said_of_all(
    tmp_path, monkeypatch
):
    """A line has one list of theorems for all its cells."""
    script = _script()
    record = tmp_path / "record.toml"
    record.write_text(
        '[[line]]\ntable = "without"\nmodels = "A family"\n'
        'proof = ["area: Theorem 1"]\n[line.cells]\n'
        'none = {failures = "proven", running = "proven", '
        'mixed = "proven", inspected = "proven"}\n'
    )
    monkeypatch.setattr(script, "RECORD_PATH", record)
    cells = script.solution_table("without").splitlines()[-4:]
    # (nothing in the record can say which of the four Theorem 1 is about)
    assert not all("Theorem 1" in cell for cell in cells)


@pytest.mark.parametrize(
    "text",
    [
        "**Remark.** This is not proven.\n\n*Proof that a case holds.* See. ",
        "*This is believed, and not proven.*\n\n*Proof.* For one row only. ",
    ],
)
def test_a_remark_that_it_is_not_proven_is_no_statement(text, tmp_path):
    from surpyval.tests.conformance.test_proof_record import _written_out

    (tmp_path / "a.rst").write_text(
        f"**Theorem 1.** *It is so.*\n\n{text}:math:`\\blacksquare`\n"
    )
    assert _written_out("a: Theorem 1", tmp_path)


def test_a_theorem_changed_after_it_was_read_is_noticed(tmp_path):
    """The read list has to hold what was read, not only its name."""
    import tomllib

    from surpyval.tests.conformance import test_proof_record as record

    path = record.ROOT / "surpyval/tests/conformance/proof_record.toml"
    read = tomllib.loads(path.read_text(encoding="utf-8"))["read"]
    assert isinstance(read, dict), "names alone: a changed proof stays read"
