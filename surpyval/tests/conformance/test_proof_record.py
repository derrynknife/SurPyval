"""The proof record (``proof_record.toml``, from which ``docs/Proof
Record.rst`` is made) says what the fits say.

Every registered case is in one row, and its fixture's fit is held to it:
the measure, whether there is a best answer (``maximum_exists``) and whether
the fit is proven to be it (``maximum``). A proof that is added, or lost,
fails here until its row is changed. A row's ``examples`` are held to it in
the same way: they cover the measures and the data that no case has.
"""

import importlib.util
import re
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.conformance.registry import CASES, fitted
from surpyval.univariate.parametric._fit_inputs import FitInputsMixin
from surpyval.utils.maximum_check import MEASURES, MaximumCheck, measure_of
from surpyval.utils.no_maximum import NoFiniteMaximumError

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent.parent
ROOT = PACKAGE.parent
SCRIPT = ROOT / "scripts" / "proof_record.py"

RECORD = tomllib.loads(
    (HERE / "proof_record.toml").read_text(encoding="utf-8")
)
ROWS, LINES = RECORD["row"], RECORD["line"]
ROW_OF = {name: row for row in ROWS for name in row.get("cases", [])}
EXAMPLES = [(text, row) for row in ROWS for text in row.get("examples", [])]

#: What an example is written with
NAMES = {
    "sp": sp,
    "X": [4, 7, 9, 12, 15],
    "C": [0, 0, 1, 0, 1],
    "Z": [[0], [1], [0], [1], [0]],
    "Y": [9, 7, 8, 5, 6, 3],
    "S": [1, 1, 2, 2, 3, 3],
}

SIDES = {
    side: [(text, row) for row in ROWS for text in row.get(side, [])]
    for side in ("just_enough", "just_short")
}

#: How a refusal for want of a maximum begins where it is a plain ValueError
REFUSALS = (
    "The data has a single event|The data has no events|The data show no "
)

EXISTS = ("always", "tested", "when proven", "depends", "no", "not known")
PROVEN = ("yes", "some", "no")
KEYS = {
    *("section", "models", "data", "measure", "exists", "exists_on"),
    *("proven", "on", "peak", "peak_on", "where"),
    *("cases", "examples", "silent"),
    *("needs", "needs_is", "none_where", "just_enough", "just_short"),
    *("on_request", "peaks", "peaks_on", "climb", "climb_on", "proofs"),
    *("counted", "counted_fits"),
}


def _held_to(model, row):
    """``model``, a fit of ``row``, says what the row does."""
    if row.get("silent"):
        assert (
            measure_of(model) is None
        ), "the model says what it reached now: take silent off its row"
        return
    assert measure_of(model) == row["measure"]
    if row["measure"] in ("likelihood", "partial likelihood"):
        verified = model.maximum == "verified"
    else:
        # (maximum is a word about the likelihood)
        verified = model.maximum_check().status in ("proven", "root")
    if row["proven"] == "yes":
        assert verified, "proven by the record, and not by the fit"
    if row["proven"] == "no":
        assert not verified, "the fit is proven, and not by the record"
    if "peak" in row:
        peak = model.maximum_check().status == "peak"
        assert peak or row["peak"] != "yes", "a peak by the record alone"
        assert not peak or row["peak"] != "no", "a peak, not by the record"
    exists = model.maximum_exists
    if row["exists"] == "depends":
        if model.maximum == "local maximum":
            assert exists is False, "a peak below no highest point"
        elif model.maximum != "no finite maximum":
            assert exists is not False, f"{model.maximum}, and there is none"
        return
    if row["exists"] == "when proven" and not verified:
        # (the data alone can say that there is one, short of the fit's proof)
        assert exists is not False, "there is none, and not by the record"
        return
    expected = {
        "always": True,
        "tested": True,
        "when proven": True,
        "no": False,
        "not known": None,
    }[row["exists"]]
    assert exists is expected, (
        f"does a best answer exist: {row['exists']!r} by the record, and "
        f"maximum_exists is {exists}"
    )


@pytest.mark.parametrize(
    "case", [pytest.param(case, id=case.name) for case in CASES]
)
def test_the_record_says_what_the_fit_says(case):
    assert case.name in ROW_OF, (
        f"{case.name} is in no row of proof_record.toml: add it to the row "
        "that it is of, or write one"
    )
    _held_to(fitted(case), ROW_OF[case.name])


@pytest.mark.parametrize(
    "text, row", [pytest.param(*pair, id=pair[0]) for pair in EXAMPLES]
)
def test_the_record_says_what_an_example_says(text, row):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = eval(text, dict(NAMES))
    _held_to(model, row)


@pytest.mark.parametrize(
    "wrong, why",
    [
        ({"proven": "no"}, "not by the record"),
        ({"exists": "not known"}, "maximum_exists is True"),
        ({"exists": "no"}, "maximum_exists is True"),
        ({"measure": "MPS"}, "MPS"),
        ({"silent": True}, "take silent off"),
    ],
)
def test_a_row_that_is_out_of_date_fails(wrong, why):
    model = sp.Weibull.fit(NAMES["X"])
    _held_to(model, ROW_OF["Weibull"])
    with pytest.raises(AssertionError, match=why):
        _held_to(model, {**ROW_OF["Weibull"], **wrong})


def test_what_the_data_decide_is_held_to_the_fit():
    row = ROW_OF["Weibull[offset]"]
    x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0]
    model = sp.Weibull.fit(x, offset=True)
    assert model.maximum_exists is False
    _held_to(model, row)
    with pytest.raises(AssertionError, match="by the record alone"):
        _held_to(model, {**row, "peak": "yes"})
    model._proof = MaximumCheck.peak(1e-4, exists=False)
    with pytest.raises(AssertionError, match="not by the record"):
        _held_to(model, row)


def test_a_proof_that_is_lost_fails():
    model = sp.Weibull.fit(NAMES["X"])
    model.maximum, model.maximum_gap = "not proven", None
    with pytest.raises(AssertionError, match="proven by the record"):
        _held_to(model, ROW_OF["Weibull"])


#: A theorem as a row names it: its page, and what it is called there
THEOREM = re.compile(
    r"(?P<page>.+): (?P<name>(Theorem|Lemma|Proposition|Corollary) \d+[a-z]?)"
)
#: The end of a proof
QED = "\\blacksquare"


def _written_out(place, docs):
    """Whether the theorem ``place`` is on its page, with a proof before the
    next one, or why not (``""`` where it is)."""
    found = THEOREM.fullmatch(place)
    if found is None:
        return f"{place!r} is not 'page: Theorem 2'"
    path = docs / f"{found['page']}.rst"
    if not path.is_file():
        return f"there is no page {path.name}"
    after = path.read_text(encoding="utf-8").split(f"**{found['name']}.", 1)
    if len(after) == 1:
        return f"{path.name} has no {found['name']}"
    proof = re.split(r"(?m)^\*\*(?:Theorem|Lemma|Prop|Cor)", after[1])[0]
    if "Proof" not in proof or QED not in proof:
        return f"{found['name']} on {path.name} has no proof written out"
    return ""


def test_a_claim_names_a_theorem_that_is_written_out():
    """What a row calls proven is a theorem with its proof on the page that
    it names (a claim that names none is only called argued)."""
    docs = ROOT / "docs"
    if not docs.is_dir():
        pytest.skip("the installed package has no documentation")
    named = [
        place
        for row in ROWS
        for places in row.get("proofs", {}).values()
        for place in places
    ] + [
        place
        for line in LINES
        for places in line.get("proofs", {}).values()
        for place in places
    ]
    wrong = [why for place in named if (why := _written_out(place, docs))]
    assert not wrong, wrong


def test_what_counts_as_written_out(tmp_path):
    (tmp_path / "area.rst").write_text(
        "**Theorem 1.** *It is so.*\n\n*Proof.* See. "
        ":math:`\\blacksquare`\n\n"
        "**Theorem 2.** *It is believed to be so.*\n\nNot proven.\n\n"
        "**Lemma 3** (*of old*). *So.*\n"
    )
    assert _written_out("area: Theorem 1", tmp_path) == ""
    assert "no proof" in _written_out("area: Theorem 2", tmp_path)
    assert "has no Theorem 4" in _written_out("area: Theorem 4", tmp_path)
    assert "no page" in _written_out("other: Theorem 1", tmp_path)
    assert "is not" in _written_out("area", tmp_path)


def _fitted_to(text):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return eval(text, dict(NAMES))


@pytest.mark.parametrize(
    "text, row", [pytest.param(*p, id=p[0]) for p in SIDES["just_enough"]]
)
def test_data_that_are_just_enough_have_a_best_answer(text, row):
    model = _fitted_to(text)
    assert measure_of(model) == row["measure"]
    assert model.maximum_exists is True, model.maximum


@pytest.mark.parametrize(
    "text, row", [pytest.param(*p, id=p[0]) for p in SIDES["just_short"]]
)
def test_data_that_fall_just_short_have_none(text, row):
    try:
        model = _fitted_to(text)
    except NoFiniteMaximumError:
        return
    except ValueError as error:
        assert re.match(REFUSALS, str(error)), error
        return
    assert model.maximum_exists is False, model.maximum


@pytest.fixture
def counts(monkeypatch):
    """The fits, by name, that go through the count of distinct failures."""
    found = []
    count = FitInputsMixin._check_identifiable

    def seen(self, *args, **kwargs):
        found.append(self.name)
        return count(self, *args, **kwargs)

    monkeypatch.setattr(FitInputsMixin, "_check_identifiable", seen)
    return found


@pytest.mark.parametrize(
    "text, row",
    [
        pytest.param(text, row, id=text)
        for row in ROWS
        for text in row.get("counted_fits", [])
    ],
)
def test_what_is_refused_by_counting_is_said_to_be(text, row, counts):
    _fitted_to(text)
    assert counts, "no longer counted: change the row's counted"


@pytest.mark.parametrize(
    "text, row",
    [
        pytest.param(text, row, id=text)
        for row in ROWS
        if row["section"].startswith("One sample")
        and "counted" not in row
        and row["models"] != "Uniform"  # (whose condition is the count)
        for key in ("examples", "just_enough")
        for text in row.get(key, [])
    ],
)
def test_what_is_not_said_to_be_counted_is_not(text, row, counts):
    _fitted_to(text)
    # (a fit can start from one of another family)
    fitter = text.split(".")[1]
    assert not [name for name in counts if name.startswith(fitter)]


def test_every_case_is_in_one_row():
    listed = [name for row in ROWS for name in row.get("cases", [])]
    assert len(listed) == len(set(listed)), "a case is in two rows"
    assert set(listed) == {case.name for case in CASES}


@pytest.mark.parametrize(
    "row", [pytest.param(row, id=row["models"][:60]) for row in ROWS]
)
def test_a_row_is_whole(row):
    assert set(row) <= KEYS
    assert row["measure"] in (*MEASURES, "none")
    assert row["exists"] in EXISTS and row["proven"] in PROVEN
    # "on some data" says which
    assert row["proven"] != "some" or row.get("on")
    # the four statements: a theorem is of a claim that is made
    proofs = row.get("proofs", {})
    assert set(proofs) <= {"existence", "peaks", "climb", "fit"}
    assert all(proofs.values()), "an empty list of theorems"
    assert str(row.get("peaks", "one")) in (
        "one",
        "more than one",
        "no limit",
    ) or (re.fullmatch(r"at most \d+", row["peaks"]))
    assert row.get("climb", "yes") in ("yes", "no")
    assert "climb_on" not in row or row.get("climb") == "yes"
    claims_of = {
        "existence": {"needs", "none_where"} & row.keys()
        or row["exists"] in ("always", "depends", "no"),
        "peaks": "peaks" in row,
        "climb": "climb" in row,
        "fit": row["proven"] != "no" or "on_request" in row,
    }
    for statement in proofs:
        assert claims_of[statement], f"a theorem on {statement}, and no claim"
    # what the data need, and which half of it is proven
    assert ("needs" in row) == ("needs_is" in row)
    assert row.get("needs_is", "exact") in ("exact", "enough")
    assert row["exists"] != "tested" or "needs" in row, "tested for what?"
    assert "just_enough" not in row or "needs" in row
    exact = row.get("needs_is") == "exact"
    assert "just_short" not in row or exact or "none_where" in row
    assert ("just_enough" in row) == ("just_short" in row) or not exact
    assert ("counted" in row) == ("counted_fits" in row)
    # a peak is asked of where there can be no best answer
    assert ("peak" in row) == (row["exists"] in ("depends", "no"))
    assert row.get("peak", "no") in PROVEN
    assert row.get("peak") != "some" or row.get("peak_on")
    # a proof is of a maximum that exists
    if row["proven"] != "no":
        assert row["exists"] in ("always", "tested", "when proven")
    # so has what is said of refused data
    assert row["where"] or "refused" not in row.get("exists_on", "")
    # a claim has its argument, and it is there to read
    claims = row["proven"] != "no" or row["exists"] != "not known"
    assert row["where"] or not claims, "where is the argument?"
    for place in row["where"]:
        if place.endswith(".py"):
            assert (PACKAGE / place).is_file(), place
        elif (ROOT / "docs").is_dir():
            assert (ROOT / "docs" / f"{place}.rst").is_file(), place


# -- the cells of "When a Fit Has a Solution" -------------------------------

#: The standard data of each kind of row (with the interval 2 to 5 among the
#: mixed ones), and windows that hold them all.
AGES = np.array([4, 7, 9, 12, 15, 21, 8, 10], dtype=float)
CENSORED = {
    "failures": [0] * 8,
    "running": [0, 0, 1, 0, 1, 0, 0, 1],
    "mixed": [2, 0, -1, 0, 1, 0, 0, 1],
    "inspected": [1, 1, -1, 1, -1, -1, 1, -1],
}
WINDOW: dict = {
    "none": {},
    "left": {"tl": 1.0},
    "right": {"tr": 30.0},
    "both": {"tl": 1.0, "tr": 30.0},
}
#: Counts more dispersed than a geometric's, without which a BetaGeometric
#: has no maximum
DISPERSED = np.array([1, 1, 2, 30, 1, 3, 2, 60], dtype=float)
STATES = {
    *("tested, proven", "tested", "mostly tested, proven", "mostly tested"),
    *("proven", "open", "not taken"),
}
#: Families of three parameters and more, whose searches take seconds each
SLOW = ("GeneralizedGamma", "GeneralizedF", "ExpoWeibull", "Beta4")
CELLS = [
    pytest.param(
        *(family, line, window, kind, state),
        id=f"{family}-{window}-{kind}",
        marks=[pytest.mark.slow] * (family in SLOW),
    )
    for line in LINES
    if "cells" in line
    for family in line["families"]
    for window, states in line["cells"].items()
    for kind, state in states.items()
]


def _standard(family, window, kind):
    """The data of a cell for ``family``, inside its support."""
    x, limits = AGES, dict(WINDOW[window])
    if family == "BetaGeometric":
        # (a count of 1 is no later than a window that opens at 1)
        x = DISPERSED + ("tl" in limits)
        limits = {k: 200.0 if k == "tr" else 1.0 for k in limits}
    scale = 31.0 if family in ("Beta", "Beta4") else 1.0
    if kind == "mixed":
        x = np.column_stack([x, x])
        x[0] = [2, 5]
    limits = {k: v / scale for k, v in limits.items()}
    return dict(x=x / scale, c=CENSORED[kind], **limits)


@pytest.mark.parametrize("family, line, window, kind, state", CELLS)
def test_a_cell_says_what_a_fit_to_standard_data_says(
    family, line, window, kind, state
):
    """One data set can show that a cell is wrong, not that it is right."""
    if family == "Discretize(Weibull)":
        dist = sp.Discretize(sp.Weibull)
    else:
        dist = getattr(sp, family)
    data = {**_standard(family, window, kind), **line.get("fit", {})}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if state == "not taken":
            with pytest.raises(ValueError, match="does not support"):
                dist.fit(**data)
            return
        model = dist.fit(**data)
    said = (model.maximum, model.maximum_exists)
    assert (model.maximum == "verified") == state.endswith("proven"), said
    if "tested" in state:
        assert model.maximum_exists is True, said
    if state == "open":
        assert model.maximum_exists is None, said


def _script():
    spec = importlib.util.spec_from_file_location("proof_record", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_every_line_of_the_tables_is_whole():
    for line in LINES:
        assert line["models"]
        if "cells" in line:
            windows = ["none"]
            if line["table"] == "with":
                windows = ["left", "right", "both"]
            assert list(line["cells"]) == windows
            for states in line["cells"].values():
                assert list(states) == list(CENSORED)
                assert set(states.values()) <= STATES
        elif line["table"] == "checking":
            assert line["covers"]
        else:
            assert line["needs"] and line["state"]


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
def test_a_table_says_proven_only_with_its_theorem(tmp_path, monkeypatch):
    script = _script()
    line = next(e for e in LINES if e.get("families") == ["Gompertz"])
    for proof, first in (
        ("", "Condition checked; fit argued"),
        (
            'proofs.existence = ["area/one: Theorem 1"]\n'
            'proofs.fit = ["area/one: Theorem 2"]',
            "Condition checked (:doc:`Theorem 1 </area/one>`); "
            "fit proven (:doc:`Theorem 2 </area/one>`)",
        ),
    ):
        record = tmp_path / "record.toml"
        states = line["cells"]["none"].items()
        record.write_text(
            '[[line]]\ntable = "without"\nmodels = "Gompertz"\n'
            f"{proof}\n[line.cells]\nnone = {{"
            + ", ".join(f'{k} = "{v}"' for k, v in states)
            + "}\n"
        )
        monkeypatch.setattr(script, "RECORD_PATH", record)
        cells = script.solution_table("without").splitlines()[-4:]
        assert cells[0].endswith(f"- {first}")
        assert "fit" not in cells[2]


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
def test_the_page_is_made_from_the_record():
    script = _script()
    assert script.main(["--check"]) == 0, "run python scripts/proof_record.py"
