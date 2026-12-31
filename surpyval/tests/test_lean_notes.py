"""The notes of the Lean files, read into the list of what Lean has."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "lean_notes.py"
pytestmark = pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)

NOTE = """# area.rst

{ready}
| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 | `a | b`. | any | `X.one_best`, `s` | `AreaOne.lean` | |
| Theorem 2 (a) | It is. | any | `best_iff` | AreaOne | |
| **Theorem 2 (b)** | It is too. | - | - | - | |
| Lemma A1 | So. | any | `helper` | `AreaOne` | the Gumbel |
| The unknowns | A map. | any | `helper` | `AreaOne` | |

| Theorem 9 | another table | - | `best_iff` | AreaOne | |
"""  # noqa: E501
PAGE = (
    "Area\n====\n\n**Theorem 1.** *So.*\n\n**Theorem 2** (of two parts). "
    "*So.*\n\n**Lemma A1.** *So.*\n\n**Theorem 3.** *So.*\n"
)


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("lean_notes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lean = tmp_path / "docs" / "proofs" / "lean"
    (lean / "notes").mkdir(parents=True)
    (lean / "SurpyvalProofs").mkdir()
    (lean / "SurpyvalProofs" / "AreaOne.lean").write_text(
        "theorem X.one_best : True\n@[simp] lemma helper : True\n"
        "theorem best_iff : True\n"
    )
    (tmp_path / "docs" / "proofs" / "area.rst").write_text(PAGE)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "LEAN", lean)
    monkeypatch.setattr(module, "_changed", lambda paths, commit: [])
    monkeypatch.setattr(module, "_page_changed", lambda path, commit: False)
    return module


def _note(script, ready):
    path = script.LEAN / "notes" / "area.md"
    path.write_text(NOTE.format(ready=ready))
    return script.read(path)


def test_a_note_that_nobody_has_read_counts_for_nothing(script):
    assert _note(script, "") == ({}, ["area: not read yet"])
    assert _note(script, "Read: not READY at abc1234")[0] == {}


def test_the_theorems_of_a_note(script):
    found, told = _note(script, "**Read: READY at abc1234** by a reader.\n")
    assert found == {
        "Theorem 1": (["one_best"], ""),
        "Theorem 2": (["best_iff"], "(b): all of it"),
        "Lemma A1": (["helper"], "the Gumbel"),
    }
    assert told == ["area: no row for Theorem 3"]


def test_what_was_changed_after_it_was_read_is_told(script, monkeypatch):
    monkeypatch.setattr(script, "_changed", lambda paths, commit: ["a.lean"])
    told = _note(script, "Read: READY at abc1234\n")[1]
    assert "area: a.lean is not as it was read" in told


def test_the_entries_are_python(script):
    found, _ = _note(script, "Read: READY at abc1234\n")
    text = script.block({"proofs/area": [("", found)]})
    made = eval(
        f"{{\n{text}}}", {"_in_lean": lambda by, but="": (by.split(), but)}
    )
    assert made["proofs/area"]["Lemma A1"] == ((["helper"], "the Gumbel"),)
    assert made["proofs/area"]["Theorem 1"] == ((["one_best"], ""),)
    assert max(map(len, text.splitlines())) < 80


def test_a_page_can_have_a_note_for_a_part(script):
    path = script.LEAN / "notes" / "area_far_ends.md"
    path.write_text(NOTE.format(ready="Read: READY at abc1234\n"))
    assert script.page_of(path).name == "area.rst"
    found, told = script.read(path)
    assert set(found) == {"Theorem 1", "Theorem 2", "Lemma A1"} and not told
    assert script.families(path.read_text()) == ""
    some = script.families("Read: READY\n\nFamilies: Weibull, AFT(Normal)\n")
    text = script.block({"proofs/area": [(some, found), ("", found)]})
    made = eval(f"{{\n{text}}}", {"_in_lean": lambda by, but="", of="": of})
    assert made["proofs/area"]["Theorem 1"] == ("Weibull AFT(Normal)", "")


def test_the_list_is_in_step_with_the_notes():
    spec = importlib.util.spec_from_file_location("lean_notes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0, "run python scripts/lean_notes.py"
