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
from surpyval.utils.theorems import (
    LEAN,
    READ,
    InLean,
    _expanded,
    theorems_in,
)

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
    "The data has a single event|The data has no events|The data show no |"
    r"\w+\.fit with how='(MOM|MPS)' has no answer for this data"
)

EXISTS = ("always", "tested", "when proven", "depends", "no", "not known")
PROVEN = ("yes", "some", "no")
KEYS = {
    *("section", "models", "data", "measure", "exists", "exists_on"),
    *("proven", "on", "peak", "peak_on", "where"),
    *("cases", "examples", "silent"),
    *("needs", "needs_is", "none_where", "just_enough", "just_short"),
    *("on_request", "peaks", "peaks_on", "climb", "climb_on", "proofs"),
    *("counted", "counted_fits", "rounding", "within"),
    *("lean", "lean_part", "beside"),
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
        said = model.maximum_check()
        if row["proven"] == "no" and "on_request" in row:
            # (proven when it is asked for, and not by the fit as it is made)
            assert said.status == "proven", "not proven on request"
            said = model.__dict__.get("_proof")
        verified = said is not None and said.status in ("proven", "root")
    if row["measure"] != "none":
        # what the answer calls proven somebody has read
        answer = model.maximum_check()
        for by in (answer.theorem, answer.exists_theorem or ""):
            assert bool(by) == bool(theorems_in(by)), by
            assert theorems_in(by) <= READ, by
        if answer.status == "proven":
            assert answer.region == row.get("within", ""), "the best of what?"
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
    # (a family whose peak nothing proves)
    row = next(r for r in ROWS if "offset: BirnbaumSaunders" in r["models"])
    x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 18.0]
    model = sp.BirnbaumSaunders.fit(x, offset=True)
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
    r"(?P<page>.+): "
    r"(?P<name>(Theorem|Lemma|Proposition|Corollary) [A-Z]?\d*[a-z]?)"
)
#: How the paragraph after the statement of a theorem begins: "*Proof.*",
#: "*Proof that there is one ...*" or "*Proof of (a).*"
PROOF = re.compile(r"\*Proof(\.| (?:that|of) [^*]+)(\*|\s\*)")
#: What can stand before it: the rest of the statement (italic, a formula, a
#: table, or a part of a list) or a remark in brackets
STATEMENT = re.compile(
    r"\*(?!\*)|\.\. (?:math|list-table)::|[ ]|:math:|\d+\. |- |``|\([a-z]\) "
    r"|\(.*\)$",
    re.DOTALL,
)
#: The end of a proof, and of a paragraph of it
QED = re.compile(r"\\blacksquare`?$")
#: A theorem in a text of a line
MARK = re.compile(r"\[\[(.+?)\]\]")
#: A word that only the theorems of a claim can give it
WORD = re.compile(r"\b(un)?proven\b", re.IGNORECASE)


def _written_out(place, docs):
    """Whether the theorem ``place`` is on its page, with a proof before the
    next one, or why not (``""`` where it is)."""
    found = THEOREM.fullmatch(place)
    if found is None:
        return f"{place!r} is not 'page: Theorem 2'"
    path = docs / f"{found['page']}.rst"
    if not path.is_file():
        return f"there is no page {path.name}"
    # ("**Theorem 12.**", or with a title: "**Theorem 12 (Gompertz).**",
    # "**Theorem 12** (Gompertz).")
    begins_at = rf"\*\*{found['name']}(?:\.| \([^)*]*\)\.|\*\* \([^)]*\)\.)"
    after = re.split(begins_at, path.read_text(encoding="utf-8"), maxsplit=1)
    if len(after) == 1:
        return f"{path.name} has no {found['name']}"
    own = re.split(r"(?m)^\*\*(?:Theorem|Lemma|Prop|Cor)", after[1])[0]
    parts = [part.rstrip() for part in re.split(r"\n\s*\n", own.strip("\n"))]
    # (the first is the statement, or how it begins)
    begins = next(
        (k for k, part in enumerate(parts) if k and PROOF.match(part)), None
    )
    if begins is None or not all(
        STATEMENT.match(part) for part in parts[1:begins]
    ):
        return f"{found['name']} on {path.name} has no proof written out"
    if not any(QED.search(part) for part in parts[begins:]):
        return f"the proof of {found['name']} on {path.name} does not end"
    return ""


def _named():
    """Every theorem that a row or a line names."""
    for row in ROWS:
        for places in row.get("proofs", {}).values():
            yield from places
    for line in LINES:
        for kinds in line.get("proofs", {}).values():
            for claims in kinds.values():
                for places in claims.values():
                    yield from places
        for text in (line.get("needs", ""), line.get("state", "")):
            for places in MARK.findall(text):
                yield from places.partition(" | ")[0].split("; ")


def test_what_lean_has_is_in_its_files():
    """Each name in ``LEAN`` is a theorem of ``docs/proofs/lean``, and each
    entry is of a theorem of the documentation."""
    lean = ROOT / "docs" / "proofs" / "lean" / "SurpyvalProofs"
    if not lean.is_dir():
        pytest.skip("the installed package has no documentation")
    files: dict = {}
    stated = r"(?m)^\s*(?:@\[[^\]]*\]\s*)?(?:theorem|lemma) (\S+)"
    for path in lean.glob("*.lean"):
        for name in re.findall(stated, path.read_text(encoding="utf-8")):
            files.setdefault(name.rpartition(".")[2], set()).add(path.stem)
    for name in {n for by in LEAN.values() for each in by for n in each.by}:
        file, _, last = name.rpartition(".")
        there = files.get(last, set())
        # (one name for two theorems says which)
        assert file in there if file else len(there) == 1, (name, there)
    assert set(LEAN) <= READ


def test_only_what_lean_has_is_newly_called_proven():
    """The package calls proven what rests on ``READ``. A theorem that joins
    it is one that Lean has the whole of. Those that were there before are in
    ``waiting_for_lean.toml``, and come off it as Lean gets them."""
    listed = tomllib.loads(
        (HERE / "waiting_for_lean.toml").read_text(encoding="utf-8")
    )
    nothing, part = (
        {n for page, t in listed[kind].items() for n in _expanded(page, t)}
        for kind in ("not_in_lean", "part_in_lean")
    )
    whole = {
        name
        for name, entries in LEAN.items()
        if any(not each.of and not each.but for each in entries)
    }
    new = READ - whole - nothing - part
    assert not new, (
        f"{sorted(new)}: a theorem joins READ only once Lean has all of it. "
        "Until then what rests on it is worked out, not proven."
    )
    assert part <= set(LEAN) and not nothing & set(LEAN), "in the wrong table"
    done = (nothing | part) & whole
    assert not done, f"take {sorted(done)} off waiting_for_lean.toml"
    # (one whose proof was changed is off both until it is read again)
    assert nothing | part <= READ


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
def test_only_lean_makes_a_claim_proven():
    script = _script()
    place = "proofs/nonparametric: Theorem 6"
    assert script._grounds([place], ["kaplan_meier_iff"]) == "proven"
    assert place in READ
    assert script._grounds([place]) == "worked out, not checked by Lean"
    assert script._grounds(None) == "argued"
    script._checked([place], ["kaplan_meier_iff"], "a row")
    with pytest.raises(ValueError, match="are not in LEAN"):
        script._checked([place], ["no_such_theorem"], "a row")
    with pytest.raises(ValueError, match="not what Lean has"):
        script._checked([place], ["exists_setBest"], "a row")
    with pytest.raises(ValueError, match="not what Lean has"):
        script._checked(None, ["kaplan_meier_iff"], "a row")


def test_a_row_is_proven_for_every_model_that_it_names():
    """A Lean theorem about some families proves nothing of another."""
    for row in ROWS:
        models = re.sub(r", with .*", "", row["models"]).replace("`", "")
        # (the theorems named are about the option)
        models = models.removeprefix("With an offset: ")
        for statement, names in row.get("lean", {}).items():
            entries = [
                each
                for place in row["proofs"][statement]
                for each in LEAN.get(place, ())
                if set(each.by) & set(names)
            ]
            if any(not each.of for each in entries):
                continue
            covered = {model for each in entries for model in each.of}
            assert set(models.split(", ")) <= covered, (models, statement)


def test_a_claim_names_a_theorem_that_is_written_out():
    """What a row rests on is a theorem with its proof on the page that it
    names (a claim that names none is only called argued)."""
    docs = ROOT / "docs"
    if not docs.is_dir():
        pytest.skip("the installed package has no documentation")
    # (a page of the list of those read can still be on its way)
    there = {
        place
        for place in READ
        if (docs / f"{place.partition(': ')[0]}.rst").is_file()
    }
    wrong = [
        why
        for place in {*_named(), *there}
        if (why := _written_out(place, docs))
    ]
    assert not wrong, wrong


@pytest.mark.parametrize(
    "proof, wrong",
    [
        ("*Proof.* See. :math:`\\blacksquare`", ""),
        ("*Proof that it is* :math:`t`. See.\n\n:math:`\\blacksquare`", ""),
        ("(Only so.)\n\n*Proof.* See.\n\n    \\quad \\blacksquare", ""),
        ("*with*\n\n.. math::\n\n    a\n\n*Proof.* :math:`\\blacksquare`", ""),
        (
            "- *one;*\n\n(b) *two.*\n\n*Proof of (a).* :math:`\\blacksquare`",
            "",
        ),
        ("Not proven.", "no proof"),
        ("**Remark.** No.\n\n*Proof.* :math:`\\blacksquare`", "no proof"),
        ("Not so.\n\n*Proof.* See. :math:`\\blacksquare`", "no proof"),
        ("*Proof sketch.* See. :math:`\\blacksquare`", "no proof"),
        ("The Proof is :math:`\\blacksquare` to be written.", "no proof"),
        ("*Proof.* It is believed.", "does not end"),
        ("*Proof.* Up to :math:`\\blacksquare` it is believed.", "not end"),
    ],
)
def test_what_counts_as_written_out(tmp_path, proof, wrong):
    (tmp_path / "area.rst").write_text(
        f"**Theorem 1.** *It is so.*\n\n{proof}\n\n"
        "**Lemma 3** (*of old*). *So.*\n\n*Proof.* :math:`\\blacksquare`\n"
    )
    assert wrong in _written_out("area: Theorem 1", tmp_path)
    assert bool(wrong) == bool(_written_out("area: Theorem 1", tmp_path))
    for title in ("1 (of a title).**", "1** (of a title).", "1. A title.**"):
        (tmp_path / "area.rst").write_text(
            f"**Theorem {title} *It is so.*\n\n{proof}\n"
        )
        assert bool(wrong) == bool(_written_out("area: Theorem 1", tmp_path))
    assert "has no Theorem 4" in _written_out("area: Theorem 4", tmp_path)
    assert "no page" in _written_out("other: Theorem 1", tmp_path)
    assert "is not" in _written_out("area", tmp_path)


def test_no_text_of_the_record_says_it_itself():
    """Only the theorems of a claim make it proven, in the words of the
    page. (The keys "proven" and "exists" and the cells are no text.)"""
    no_text = ("proven", "exists", "cells", "proofs", "lean")
    wrong = [
        (entry["models"][:40], key)
        for entry in (*ROWS, *LINES)
        for key, value in entry.items()
        if key not in no_text and WORD.search(MARK.sub("", str(value)))
    ]
    assert not wrong, wrong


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
    assert set(proofs) <= {"existence", "none", "peaks", "climb", "fit"}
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
        "none": "none_where" in row,
        "peaks": "peaks" in row,
        "climb": "climb" in row,
        "fit": row["proven"] != "no" or "on_request" in row,
    }
    lean, part = row.get("lean", {}), row.get("lean_part", {})
    assert set(lean) <= set(proofs), "checked by Lean, and of no theorem"
    assert set(part) <= set(proofs) and not set(part) & set(lean)
    assert "beside" not in row or "needs" in row
    for statement in proofs:
        assert claims_of[statement], f"a theorem on {statement}, and no claim"
    assert row.get("rounding", "allowed for") in ("allowed for", "enclosed")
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
    if row["proven"] != "no" and "within" not in row:
        assert row["exists"] in ("always", "tested", "when proven")
    of_some = row["proven"] != "no" or "on_request" in row
    assert "within" not in row or of_some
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
#: The same for units seen through windows: counts for which there is one
#: with each window and each kind of row
DISPERSED_IN_WINDOWS = np.array([2, 10, 4, 3, 3, 4, 2, 19], dtype=float)
STATES = {
    *("tested, proven", "tested", "mostly tested, proven", "mostly tested"),
    *("proven", "none", "open", "not taken"),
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
        x = DISPERSED_IN_WINDOWS if limits else DISPERSED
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
        # (the test can find that there is none, and a peak below a limit of
        # the family is kept, as a local maximum)
        kept = said == ("local maximum", False)
        assert model.maximum_exists is True or kept, said
    if state == "none":
        assert model.maximum_exists is False, said
    if state == "open":
        assert model.maximum_exists is None, said


def _script():
    spec = importlib.util.spec_from_file_location("proof_record", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
@pytest.mark.parametrize(
    "text, says",
    [
        ('read = ["area: Theorem 1"]\n', "theorems.py"),
        ('[line.proofs]\nfit = ["area: Theorem 1"]\n', "for each cell"),
        ('[line.proofs.none]\nfit = ["area: Theorem 1"]\n', "each cell"),
        ('[line.proofs.none.failures]\npeaks = ["a: b"]\n', "each cell"),
    ],
)
def test_a_record_in_an_older_form_fails(tmp_path, monkeypatch, text, says):
    """Not in silence, as a claim that is only argued."""
    script = _script()
    line = '[[line]]\ntable = "without"\nmodels = "A family"\n'
    cells = ", ".join(f'{kind} = "tested"' for kind in CENSORED)
    line += f"[line.cells]\nnone = {{{cells}}}\n"
    record = tmp_path / "record.toml"
    record.write_text(text + line if text[0] == "r" else line + text)
    monkeypatch.setattr(script, "RECORD_PATH", record)
    with pytest.raises(ValueError, match=says):
        script.solution_table("without")


def test_the_record_has_rows_and_lines_alone():
    assert set(RECORD) == {"row", "line"}


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
def test_a_proof_by_a_quoted_theorem_says_so():
    script = _script()
    said = script._said(["proofs/copulas: Theorem 3"], "*")
    assert said.startswith(
        "*worked out, not checked by Lean*, given a quoted theorem not yet"
    )
    assert "given" not in script._said(["proofs/copulas: Theorem 1"])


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
            # a theorem is of one cell, and of a claim that it makes
            for window, kinds in line.get("proofs", {}).items():
                for kind, claims in kinds.items():
                    of = line.get("lean", {}).get(window, {}).get(kind, {})
                    assert set(of) <= set(claims)
                    state = line["cells"][window][kind]
                    has_condition = "tested" in state or state == "none"
                    assert "existence" not in claims or has_condition
                    assert "fit" not in claims or state.endswith("proven")
                    assert set(claims) <= {"existence", "fit"}
        elif line["table"] == "checking":
            assert line["covers"]
        else:
            assert line["needs"] and line["state"]
            assert "proofs" not in line, "name them in the text: [[...]]"


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
def test_the_word_comes_from_a_theorem_that_lean_has(tmp_path, monkeypatch):
    """Cell by cell, in a text and in a row."""
    script = _script()
    place = "area/one: Theorem 1"
    claim = f'existence = ["{place}"]\n'
    lean = '[line.lean.none.failures]\nexistence = ["one_best"]\n'
    link = ":doc:`Theorem 1 </area/one>`"
    cells = ", ".join(f'{kind} = "tested"' for kind in CENSORED)
    row = {**ROW_OF["Weibull"]}
    checked = {place: (InLean(("one_best",)),)}
    monkeypatch.setattr(script, "LEAN", checked)
    for proofs, by, mark, said in (
        ("", "", "argued", "argued"),
        (
            *(claim, "", f"[[{place}]]"),
            f"worked out, not checked by Lean: {link}",
        ),
        (claim, lean, f"[[{place} | one_best]]", f"proven: {link}"),
    ):
        record = tmp_path / "record.toml"
        record.write_text(
            '[[line]]\ntable = "options"\nmodels = "An option"\n'
            f'needs = "Two failures"\nstate = "Fit ({mark})"\n'
            '[[line]]\ntable = "without"\nmodels = "A family"\n'
            f"[line.cells]\nnone = {{{cells}}}\n"
            f"[line.proofs.none.failures]\n{proofs}{by}"
        )
        monkeypatch.setattr(script, "RECORD_PATH", record)
        lines = script.solution_table("without").splitlines()[-4:]
        assert lines[0].endswith(f"- Condition checked ({said})")
        assert all(cell.endswith("(argued)") for cell in lines[1:])
        text = script.solution_table("options").splitlines()[-1]
        assert text.endswith(f"- Fit ({said})")
        row["proofs"] = {"existence": [place]} if proofs else {}
        row["lean"] = {"existence": ["one_best"]} if by else {}
        said = said.replace(said.split(":")[0], f"*{said.split(':')[0]}*", 1)
        assert script._cell(row, "existence") == f"Exact condition, {said}"


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
def test_the_word_is_beside_a_theorem_wherever_it_is_printed():
    script = _script()
    page = script.render().split("Totals\n------")[1].split("\n", 12)[-1]
    tables = [script.solution_table(name) for name in script.TABLES]
    for text in (page, *tables):
        for line in text.splitlines():
            for found in WORD.finditer(line):
                after = line[found.end() :]
                assert re.match(
                    r"\*?(, given [^:]*)?: "
                    r":doc:`(Theorem|Lemma|Proposition|Corollary)",
                    after,
                ) or (
                    line.strip() == "- Proven"  # (a column of the totals)
                ), line
    # and each condition with its grounds
    for line in re.findall(r"(?m)^  - \*(?:Exactly|Enough|There is).*", page):
        assert re.search(
            r":\* \(\*(argued|proven|worked out, not checked by Lean)\*", line
        )


@pytest.mark.skipif(
    not SCRIPT.exists(), reason="the installed package has no scripts"
)
def test_the_page_is_made_from_the_record():
    script = _script()
    assert script.main(["--check"]) == 0, "run python scripts/proof_record.py"
