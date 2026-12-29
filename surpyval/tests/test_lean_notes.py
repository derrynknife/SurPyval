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
    monkeypatch.setattr(module, "LIST", tmp_path / "theorems.py")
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
        "Theorem 1": (["one_best"], "", ""),
        "Theorem 2": (["best_iff"], "(b): all of it", ""),
        "Lemma A1": (["helper"], "the Gumbel", ""),
    }
    assert told == []
    # (told of the whole page, that can have more notes than one)
    script.LIST.write_text(script.BEGIN)
    assert script._without_a_row({"proofs/area": [found]}) == [
        "proofs/area: Lean has nothing of Theorem 3"
    ]


def test_what_was_changed_after_it_was_read_is_told(script, monkeypatch):
    monkeypatch.setattr(script, "_changed", lambda paths, commit: ["a.lean"])
    told = _note(script, "Read: READY at abc1234\n")[1]
    assert "area: a.lean is not as it was read" in told


def test_the_entries_are_python(script):
    found, _ = _note(script, "Read: READY at abc1234\n")
    text = script.block({"proofs/area": [found]})
    made = eval(
        f"{{\n{text}}}",
        {"_in_lean": lambda by, of="", but="": (by.split(), but)},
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
    text = script.block({"proofs/area": [found, found]})
    made = eval(f"{{\n{text}}}", {"_in_lean": lambda by, of="", but="": by})
    assert made["proofs/area"]["Theorem 1"] == ("one_best", "one_best")


def test_the_list_is_in_step_with_the_notes():
    spec = importlib.util.spec_from_file_location("lean_notes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.main(["--check"]) == 0, "run python scripts/lean_notes.py"


def test_how_a_note_can_say_it(script):
    """Two theorems in one row, a row that goes on with the one above, a
    theorem by the end of its file's name, a remark in brackets, a name that
    two files share, and a note on some of the models."""
    files = script.LEAN / "SurpyvalProofs"
    (files / "AreaTwo.lean").write_text("theorem helper : True\n")
    path = script.LEAN / "notes" / "area.md"
    path.write_text(
        "Read: READY at abc1234\n\nOnly for: `Weibull`, `PH(Gompertz)`\n\n"
        "Files that begin with `Area`.\n\n"
        "| Of the page | Lean theorem | File | What is left out |\n"
        "| --- | --- | --- | --- |\n"
        "| Theorems 1, 2 | `one_best` | `One` | (only a remark) |\n"
        "| | `helper` | `Two` | |\n"
        "| Theorem 3, the last sentence | `best_iff` | `One` | a case |\n"
    )
    found, told = script.read(path)
    of = "Weibull PH(Gompertz)"
    assert found == {
        "Theorem 1": (["one_best"], "", of),
        "Theorem 2": (["one_best", "AreaTwo.helper"], "", of),
        "Theorem 3": (["best_iff"], "the last sentence: a case", of),
    }
    assert told == []


def test_a_theorem_can_wait(script, monkeypatch):
    monkeypatch.setitem(script.HELD, "area", ("Theorem 2",))
    found, told = _note(script, "Read: READY at abc1234\n")
    assert set(found) == {"Theorem 1", "Lemma A1"} and not told


def test_a_note_can_wait(script, monkeypatch):
    monkeypatch.setitem(script.WAITS, "area", "a reason")
    assert _note(script, "Read: READY at abc1234\n") == ({}, [])


def test_parts_and_names_in_other_words(script):
    """A list with the kind before each number, a part by its number, a row
    that has the theorems of the one above, a file by the end of its name
    with nothing said of its beginning, and parts that a sentence names."""
    path = script.LEAN / "notes" / "area.md"
    path.write_text(
        "Read: READY at abc1234\n\n"
        "| Of the page | Lean theorem | File | What is left out |\n"
        "| --- | --- | --- | --- |\n"
        "| Theorem 1, Theorem 3 | `one_best` | One | Nothing (it is more) |\n"
        "| Theorem 2, 1 | `best_iff` | One | rests on **(K1)** |\n"
        "| Lemma A1 | the same, with a map `B` | One | – |\n\n"
        "Not in Lean yet: Theorems 1, 3 (b), and Lemma E1.\n"
    )
    assert script.read(path) == (
        {
            "Theorem 1": (["one_best"], "", ""),
            "Theorem 3": (["one_best"], "(b): all of it", ""),
            "Theorem 2": (["best_iff"], "1: rests on (K1)", ""),
            "Lemma A1": (["best_iff"], "", ""),
        },
        [],
    )


def test_nothing_is_nothing_alone_or_with_a_remark(script):
    says = script.NOTHING.fullmatch
    assert all(
        map(says, ("nothing", "Nothing (f(x) is more)", "Nothing. (a)"))
    )
    assert not any(
        map(says, ("Nothing (a) but one", "Nothing (a", "nothing. A case"))
    )
