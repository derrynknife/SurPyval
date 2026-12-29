"""Only what Lean has checked is called proven. Everything else that a user
reads says *shown* where it said *proven*, and *check* where it said *proof*.

    python research/proven_to_shown.py         # change the texts
    python research/proven_to_shown.py left    # the lines with the words left

It changes the messages of the package, the docstrings of its public names and
the guides, and the tests that match them. What says itself how a claim is
known stays: ``model.maximum_check()`` and ``model.solution`` (their words come
from ``utils.theorems``), the values ``"proven"`` and ``"not proven"`` that code
compares, the names of functions, files and attributes, the proof record, the
pages of theorems and the page on what is proven. It can be run again.

``SENTENCES`` come first: those that the two words alone would leave odd.
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: A gap between two words: in a text, or between two pieces of a string
GAP = r"(?:[ ]?[\"']\n\s*f?[\"'][ ]?|\s*\n\s*|[ ]+)"

#: Texts, by what is said now, and what is said then
SENTENCES = {
    # reasons of model.maximum_check()
    "nothing is proven of this frailty": "nothing is known of this frailty",
    "nothing is proven of this kind of joint model": (
        "nothing is known of this kind of joint model"
    ),
    "the model's own rule for the integral differs by more than is to be "
    "proven": "the model's own integral is too coarse for this check",
    "of a spline it is only known where the fit is proven": (
        "of a spline it is known only where the fit is the best"
    ),
    "a curve that the proof came upon": "a curve that the check found",
    "a model the proof came upon": "a model that the check found",
    "that the proof came upon": "that the check found",
    "the proof is of GoelOkumoto, CoxLewis, YamadaDelayedS and "
    "RayleighDefects, and of one system's failures at known times": (
        "this can be checked for GoelOkumoto, CoxLewis, YamadaDelayedS and "
        "RayleighDefects, and for one system's failures at known times"
    ),
    "the proof is of some models only, and not of right truncated data": (
        "only some models can be checked, and none on right truncated data"
    ),
    "the proof is of some models only": (
        "this can be checked for some models only"
    ),
    "the proof is not of this model": (
        "SurPyval cannot check this for this model"
    ),
    "neither is proven": "neither is known",
    "That is what the search found and no proof: the likelihood": (
        "That is what the search found, and it is not shown: the likelihood"
    ),
    "with theta and p both free there is no proof yet": (
        "with theta and p both free SurPyval cannot tell yet"
    ),
    "with theta and p both held there is no proof yet": (
        "with theta and p both held SurPyval cannot tell yet"
    ),
    "with theta held it is known only by the proof of a fit": (
        "with theta held it is known only where the fit is shown to be the "
        "best"
    ),
    "the fit's own proof is all there is": (
        "what the fit says of itself is all that is known"
    ),
    "the fit is not at the maximum, by its proof": (
        "the fit is not at the maximum"
    ),
    "that is not proven to be the best law of its kind": (
        "that is not known to be the best law of its kind"
    ),
    "SurPyval has no formula that gives its parameters from them, with a "
    "proof that there is one answer": (
        "SurPyval has no formula for its parameters that is known to give "
        "the one answer"
    ),
    "is proven when it is fitted, and only where": (
        "is checked when it is fitted, and settled only where"
    ),
    "no peak is shown beside the fit: the proof is for failures": (
        "no peak is shown beside the fit; it can be for failures"
    ),
    "whether there is a best answer is not proven of these data": (
        "whether there is a best answer is not known for these data"
    ),
    "The best answer found is not proven to be the best of all": (
        "The best answer found is not known to be the best of all"
    ),
    "no rule is proven for this fit": "SurPyval has no check for this fit",
    "no rule is proven for these rows": (
        "SurPyval has no check for these rows"
    ),
    "no rule is proven for this family": (
        "SurPyval has no check for this family"
    ),
    "the proof is for an offset with every parameter free, without a": (
        "this can be checked with every parameter free, and without a"
    ),
    "the proof did not end": "the check did not end",
    "for this family and these data a maximum can be proven where there is "
    "one, and here it could not be": (
        "for this family and these data SurPyval can tell a maximum where "
        "there is one, and here it could not"
    ),
    "for this model and these data a maximum can be proven where there is "
    "one, and here it could not be": (
        "for this model and these data SurPyval can tell a maximum where "
        "there is one, and here it could not"
    ),
    "a maximum of a partial likelihood can be proven where there is one, "
    "and here it could not be": (
        "SurPyval can tell the maximum of a partial likelihood where there "
        "is one, and here it could not"
    ),
    "no proof either way: the units": "not known either way: the units",
    "the proofs are about the likelihood without a penalty": (
        "this can be checked for the likelihood without a penalty"
    ),
    "no proof is known for this model": (
        "SurPyval has no check for this model"
    ),
    "the share that fails at 0 is not proven": (
        "the share that fails at 0 is not known to be the best"
    ),
    "not proven with additive covariates that are more than groups": (
        "not known with additive covariates that are more than groups"
    ),
    "the proof is of a Weibull or a Gompertz baseline only": (
        "this can be checked with a Weibull or a Gompertz baseline only"
    ),
    "and the proof is of failures and right-censored rows": (
        "and this can be checked for failures and right-censored rows"
    ),
    "the proof met with a higher point": "the check met with a higher point",
    "not a proven kind of fit": "SurPyval has no check for this kind of fit",
    "the fit without a frailty is not proven": (
        "the fit without a frailty is not shown to be the best"
    ),
    "the Cox fit without a frailty is not proven": (
        "the Cox fit without a frailty is not shown to be the best"
    ),
    "the Cox fit without the random effect is not proven": (
        "the Cox fit without the random effect may not be the best"
    ),
    "a penalised likelihood, which no proof is about": (
        "a penalised likelihood, for which SurPyval has no check"
    ),
    "proven on request only": "checked on request only",
    "that counts as proven": "that is asked for",
    "``True`` is a proof that there is one": (
        "``True`` says that there is one"
    ),
    "that is little enough to be a proof": "that is little enough to count",
    "no direction was proven, or ruled out": (
        "no direction was found for sure, or ruled out"
    ),
    "a number put into a proof has to be finite": (
        "a number in a check has to be finite"
    ),
    "SurPyval's proofs are about its own formulas": (
        "SurPyval can check its own formulas only"
    ),
    "the proofs are about SurPyval's own distributions": (
        "SurPyval can check its own distributions only"
    ),
    "SurPyval's proofs for this model are not about one with": (
        "SurPyval cannot check this model with"
    ),
    "SurPyval has no proof of it for these data": (
        "SurPyval cannot tell for these data"
    ),
    # published theorems, with their reference
    "its chi-square limit is proved for": (
        "its chi-square limit is derived for"
    ),
    "its limit D is proved for a": "its limit D is derived for a",
    "limit is proved for that estimator": (
        "limit is derived for that estimator"
    ),
    "limit is proved for Scheike": "limit is derived for Scheike",
    "limit is proved: every row": "limit is derived: every row",
    "at a point is proved for these data": (
        "at a point is derived for these data"
    ),
    "proved with covariates": "derived with covariates",
    # docstrings
    '"Proof of the maximum" in the user guide\'s chapter on parametric': (
        '"How a fit is shown to be the best" in the user guide\'s chapter on '
        "parametric"
    ),
    "SurPyval has no proof, for this model and these data, that no other": (
        "SurPyval cannot tell, for this model and these data, that no other"
    ),
    "it has no proof that no other fits better": (
        "that no other fits better is not known"
    ),
    "Printed, it says *proven* only with the written theorem that it rests "
    "on (``theorem``), and *argued* where there is none yet.": (
        "Printed, it says *proven* only where Lean has checked the whole of "
        "the claim, *worked out* where that is written out (``theorem``), "
        "and *argued* where it is not yet (``known_by``)."
    ),
}

#: The same of parts of them that tests match
IN_TESTS = {
    "not proven to be the best of all": "not known to be the best of all",
    "proofs for this model are not about one with ": (
        "cannot check this model with "
    ),
}

#: The guides, sentence by sentence: the two words alone read badly there.
#: What is left says "prove" of data or of the world, not of our mathematics
GUIDES = {
    "limit is proved for the Kaplan-Meier": (
        "limit is derived for the Kaplan-Meier"
    ),
    "refuse data that prove it": "refuse data that show it",
    "``\"verified\"``, a proof, here": (
        "``\"verified\"``: nothing can be better, here"
    ),
    "wherever a proven test on the data can tell, and only on a proof:": (
        "wherever a test on the data can tell for certain, and only then:"
    ),
    "their windows prove it": "their windows show it",
    "refuse data proven to have none": "refuse data shown to have none",
    "it is proven that no law of the family is better": (
        "it is shown that no law of the family is better"
    ),
    "where it can be proven, a": "where it can be shown, a",
    "whose answer the proof starts from": "from whose answer that is shown",
    "is proven to have no best fit": "is shown to have no best fit",
    "is refused where that is proven from the data": (
        "is refused where the data show that"
    ),
    "claims more, and only with a *proof*: no": (
        "claims more, and only where it is worked out: no"
    ),
    "\"Proof of the maximum\"": "\"How a fit is shown to be the best\"",
    "has a proof of its own there": "has an argument of its own there",
    "where there is no proof, 0": "where that is not known, 0",
    "``CoxPH`` without a proof is": "``CoxPH`` not shown to be it is",
    "(a proof exactly where a maximum exists": (
        "(shown exactly where a maximum exists"
    ),
    "and no proof there that there is none": (
        "and nothing there that says there is none"
    ),
    "where that is proven": "where that is shown",
    "the fit is proven to be at it": "the fit is shown to be at it",
    "that is the proof behind": "that is what stands behind",
    "tries a slower proof and": "tries a slower argument and",
    "at a point is proved with covariates": (
        "at a point is derived with covariates"
    ),
    "that there is no best fit, and not a proof": (
        "that there is no best fit, and does not settle it"
    ),
    "that can be proven the fit": "that can be shown the fit",
    "It can be proven for a": "It can be shown for a",
    "where it cannot be proven, the": "where it cannot be shown, the",
    "refused with a proof, where": "refused outright, where",
    "timed exactly, which proves that": "timed exactly, which means that",
    "but nothing proves it;": "but nothing shows it;",
    "Data that prove it beforehand": "Data that show it beforehand",
    "every part is proven to be at": "every part is shown to be at",
    "is worked out with proofs in": "is worked out in",
    "``\"verified\"`` is proven: no": "``\"verified\"`` says that no",
    "is proven at the fit without": (
        "is shown to be the best at the fit without"
    ),
    "to one of the proven kinds": "to one of those kinds",
    "it proves the estimate, or": "it settles that the estimate is it, or",
    "The theorems, with their proofs, are in": (
        "The theorems, worked out in full, are in"
    ),
    "and cannot prove that it is": "and cannot tell whether it is",
    "is proven to have no maximum there": (
        "is known to have no maximum there"
    ),
    "Nor is it a proof: what": "Nor does it settle the matter: what",
    "not proven to be the highest": "not known to be the highest",
    "What it gives is the proof.": "What it gives is certainty.",
    "46 are proven to be the best this way, where a search proves none": (
        "46 are shown to be the best this way, where a search shows it of none"
    ),
    "whose likelihood is proven to have no maximum": (
        "whose likelihood is known to have no maximum"
    ),
    "Rows that prove that there is none": "Rows that show that there is none",
    "at a time prove nothing": "at a time settle nothing",
    "Where the rows prove none": "Where the rows show none",
    "SurPyval has no proof that no other parameter values fit better": (
        "whether any other parameter values fit better is not known"
    ),
    "by spacings that is proven to have": "by spacings that is shown to have",
    "**Proof.** For the common families the fit is then proven to be the": (
        "**The last look.** For the common families the fit is then shown to "
        "be the"
    ),
    "`Proof of the maximum`_": "`How a fit is shown to be the best`_",
    "Proof of the maximum\n^^^^^^^^^^^^^^^^^^^^": (
        "How a fit is shown to be the best\n"
        "^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^"
    ),
    "and that gives the proof:": "and that is all it takes:",
    "so the proof is as sharp": "so the bound is as sharp",
    "The growth models have a proof of another kind": (
        "The growth models take an argument of another kind"
    ),
    "where a model has a proof that is too slow for every fit, it makes it:": (
        "where a model has an argument that is too slow for every fit, it "
        "makes it:"
    ),
    "is the maximum, and the proof is that": (
        "is the maximum, and it is left to show that"
    ),
    "only rounding, and nothing is proven.": (
        "only rounding, and nothing can be told."
    ),
    "and planes prove the fit.": "and planes show that the fit is the best.",
    "A fit with a parameter ``fixed`` is proven in the others": (
        "A fit with a parameter ``fixed`` is shown to be the best in the others"
    ),
    "is its own proof, and its": "needs nothing more, and its",
    "at a time is proven where each of those fits is": (
        "at a time is shown to be the best where each of those fits is"
    ),
    "The proof is another one.": "The argument is another one.",
    "without them, with its proof.": "without them, with its argument.",
    "and planes prove it.": "and planes show it.",
    "as a fit that is proven needs": "as a fit that is known to be it needs",
    "The proof is given up": "The work is given up",
    "leaves a proof if it is": "leaves an argument if it is",
    "as it does a proven fit.": "as it does a verified fit.",
    "there is no proof, and the fit is not": (
        "there is nothing to show, and the fit is not"
    ),
    "*single* maximum, and no proof either": (
        "*single* maximum, and nothing to show either"
    ),
    "Data proven to leave no peak": "Data shown to leave no peak",
    "where that is not proven": "where that is not shown",
    "Where that is not proven": "Where that is not shown",
    "proven to have no peak": "shown to have no peak",
    "found, not one proven to be the highest": (
        "found, not one known to be the highest"
    ),
    "there is no proof that none exists": "whether one exists is not known",
    "these two are proven to be at": "these two are shown to be at",
    "What the check proves is this:": "What the check says is this:",
    "where the data prove that": "where the data show that",
    "The refusal is a proof, worked out": "The refusal is certain, worked out",
    "An expression is proved piecewise-constant": (
        "An expression is shown to be piecewise-constant"
    ),
    "whether the fit is proven to be": "whether the fit is shown to be",
    "whose proof takes longer": "for which that takes longer",
    "that is proven, not only checked": (
        "that is worked out, and not only tried"
    ),
    "(Data proven to do so": "(Data known to do so",
    "It is proven to be the highest": "It is shown to be the highest",
    "own regression can be proven": "own regression can be shown to be it",
    "say, it is proven for": "say, it is shown for",
    "allow a proof of": "allow to be shown",
    "where it is proven": "where one says it",
    "fit is then ``'not proven'``": "fit is then ``'not proven'``",
}

#: The words, one by one
WORDS = [
    (r"\bunproven\b", "not shown"),
    (r"\bUnproven\b", "Not shown"),
    (r"\bproven\b", "shown"),
    (r"\bProven\b", "Shown"),
    (r"\bproved\b", "shown"),
    (r"\bproves\b", "shows"),
    (r"\bprove\b", "show"),
    (r"\bproofs\b", "checks"),
    (r"\bProofs\b", "Checks"),
    (r"\bproof\b", "check"),
    (r"\bProof\b", "Check"),
]
ANY = re.compile(r"\b(?:un)?prove(?:n|d|s)?\b|\bproofs?\b", re.IGNORECASE)

#: What stays, wherever it stands: names, values, titles, code
STAYS = re.compile(
    r"``[^`]*``|:\w+:`[^`]*`|`[^`\n]*`_|\*(?:proven|worked out)\*"
    r"|(?P<q>\\?[\"'])(?:not )?proven(?P=q)|yes, proven|, proven \("
    r"|Proofs That a Fit Has a Solution|Proof Record|What Is Proven"
    r"|Proofs(?=: | for )|(?<=called )proven|accepts a proof only if"
    r"|\{[^{}\n]*\}"
    r"|[\w./]*(?:proof|proven)s?[/_.:]\w[\w./]*|\w+_(?:proof|proven)s?\w*"
    r"|(?m:^\s*(?:>>>|\.\.\.) .*$)|(?m:^\s*proven : .*$)"
)

#: Files whose words are made elsewhere, or are about Lean itself
NOT_THESE = {
    "surpyval/utils/theorems.py",
    "docs/Proof Record.rst",
    "docs/What Is Proven.rst",
    "docs/Proofs That a Fit Has a Solution.rst",
    "docs/When a Fit Has a Solution.rst",
    "docs/Contributing.rst",
    "docs/changelog.rst",
    "docs/index.rst",
    "surpyval/tests/conformance/test_proof_record.py",
}


def _pattern(said: str) -> str:
    return GAP.join(re.escape(word) for word in said.split(" "))


SAID = [(re.compile(_pattern(a)), b) for a, b in SENTENCES.items()]
WIDTH = 79


def _with_its_breaks(found: "re.Match", new: str) -> str:
    """``new`` in lines as wide as the text around it allows, where what it
    stands for had more than one."""
    gaps = [gap for gap in re.findall(GAP, found[0]) if "\n" in gap]
    if not gaps:
        return new
    before, _, gap = gaps[0].partition("\n")
    text = found.string
    at = found.start() - text.rfind("\n", 0, found.start()) - 1
    if "\n" not in text[: found.start()]:
        at = found.start() + _AT[0]
    tail = re.match(r"[^\n]*", text[found.end() :])
    after = len(tail[0].split(" ")[0]) if tail else 0
    out, words = "", new.split(" ")
    for k, word in enumerate(words):
        more = after if k == len(words) - 1 else len(before)
        if k and at + 1 + len(word) + more > WIDTH:
            out += f"{before}\n{gap}{word}"
            at = len(gap) + len(word)
        else:
            out += (" " if k else "") + word
            at += len(word) + bool(k)
    # (what follows can be too much for the last line)
    if tail and at + len(tail[0]) > WIDTH and tail[0].startswith(" "):
        _BREAK.append((before, gap))
        out += "\1"
    return out


#: Where on its line the text begins that is being changed
_AT = [0]
#: The breaks to make after a sentence that was put in
_BREAK: "list[tuple[str, str]]" = []


def of_a_guide(text: str) -> str:
    """The ``text`` of a guide in the new words, its lines as they are."""
    for said, new in GUIDES.items():
        pattern = re.compile(r"\s+".join(map(re.escape, said.split(" "))))

        def put(found: "re.Match", new: str = new) -> str:
            # (a break where there was one, after as many letters)
            gaps = [(g.start(), g[0]) for g in re.finditer(r"\s+", found[0])]
            for at, gap in gaps if "\n" in found[0] else ():
                if "\n" in gap and "\n" not in new:
                    ends = [m.start() for m in re.finditer(" ", new)]
                    near = min(ends, key=lambda k: abs(k - at))
                    new = new[:near] + gap + new[near + 1 :]
            return new

        text = pattern.sub(put, text)
    return text


def change(text: str) -> str:
    """``text``, as it stands in a source, in the new words."""
    for pattern, new in SAID:
        text = pattern.sub(lambda m, n=new: _with_its_breaks(m, n), text)
    while _BREAK:
        before, gap = _BREAK.pop(0)
        text = text.replace("\1 ", f"{before}\n{gap}", 1)
    kept: "list[str]" = []

    def keep(found: "re.Match") -> str:
        kept.append(found[0])
        return f"\0{len(kept) - 1}\0"

    text = STAYS.sub(keep, text)
    for pattern, new in WORDS:
        text = re.sub(pattern, new, text)
    while "\0" in text:
        text = re.sub("\0(\\d+)\0", lambda m: kept[int(m[1])], text)
    return text


def _is_public(names: "list[str]") -> bool:
    return all(n[0] != "_" or n in ("__init__", "__call__") for n in names)


def spans(source: str, public: bool) -> "list[tuple[int, int]]":
    """Where the texts that a user reads stand in ``source``: the strings that
    are sentences, and the docstrings of public names (where the module is
    ``public``)."""
    lines = [0]
    for line in source.encode().splitlines(keepends=True):
        lines.append(lines[-1] + len(line))

    def of(node: ast.AST) -> "tuple[int, int]":
        begin = lines[node.lineno - 1] + node.col_offset
        return begin, lines[node.end_lineno - 1] + node.end_col_offset

    out: "list[tuple[int, int]]" = []

    def walk(node: ast.AST, names: "list[str]") -> None:
        named = isinstance(node, (ast.FunctionDef, ast.ClassDef))
        names = [*names, node.name] if named else names
        body = getattr(node, "body", None)
        first = body[0] if isinstance(body, list) and body else None
        if not (named or isinstance(node, ast.Module)) or not isinstance(
            first, ast.Expr
        ):
            first = None
        no_text = (getattr(node, "returns", None),)
        no_text += (getattr(node, "annotation", None),)
        for child in ast.iter_child_nodes(node):
            if child in no_text:
                continue
            if child is first and isinstance(child.value, ast.Constant):
                if named and public and _is_public(names):
                    out.append(of(child.value))
            elif isinstance(child, ast.JoinedStr):
                out.append(of(child))
            elif isinstance(child, ast.Constant):
                value = child.value
                if isinstance(value, str) and " " in value.strip():
                    out.append(of(child))
            elif not isinstance(child, ast.Expr) or not isinstance(
                child.value, ast.Constant
            ):
                walk(child, names)

    walk(ast.parse(source), [])
    return sorted(out)


def _files(*where: str) -> "list[Path]":
    listed = subprocess.run(
        ["git", "-c", "core.quotepath=off", "ls-files", *where],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    return [ROOT / name for name in listed if name not in NOT_THESE]


def _in_source(path: Path, only=None) -> bool:
    source = path.read_text(encoding="utf-8")
    if not ANY.search(source):
        return False
    parts = path.relative_to(ROOT).parts
    public = not any(part[0] == "_" for part in parts)
    data, moved = source.encode(), 0
    for begin, end in spans(source, public):
        old = data[begin + moved : end + moved].decode()
        if only is not None and not only(old):
            continue
        at = begin + moved
        _AT[0] = at - data.rfind(b"\n", 0, at) - 1
        if only is not None:
            for a, b in IN_TESTS.items():
                old = old.replace(a, b)
        new = change(old)
        old = data[begin + moved : end + moved].decode()
        if new == old:
            continue
        data = data[: begin + moved] + new.encode() + data[end + moved :]
        moved += len(new.encode()) - len(old.encode())
    if data == source.encode():
        return False
    ast.parse(data)
    path.write_bytes(data)
    return True


def _plain(text: str) -> str:
    """The words of a string as it stands in a source, without the marks of a
    pattern."""
    text = re.sub(GAP, " ", text)
    return re.sub(r"\\(.)", r"\1", text).strip("\"'rf ")


def main() -> int:
    done = []
    code = [p for p in _files("surpyval/*.py") if "tests" not in p.parts]
    said = []
    for path in code:
        source = path.read_text(encoding="utf-8")
        if ANY.search(source):
            data = source.encode()
            said += [
                _plain(data[a:b].decode()) for a, b in spans(source, False)
            ]
    said = [text for text in said if ANY.search(text)]
    for path in code:
        if _in_source(path):
            done.append(path)

    # a test that matches a message matches the new one
    def matched(old: str) -> bool:
        words = _plain(old)
        parts = [p for p in re.split(r"\.\*|\{[^}]*\}|\\n", words) if p]
        long = [p for p in parts if ANY.search(p) and p.count(" ") > 1]
        return any(p in text for p in long for text in said)

    for path in _files("surpyval/tests/*.py"):
        if _in_source(path, matched):
            done.append(path)
    for path in _files("docs/*.rst", "README.md"):
        if path.parent.name in ("docs", ROOT.name):
            old = path.read_text(encoding="utf-8")
            if (new := of_a_guide(old)) != old:
                path.write_text(new, encoding="utf-8")
                done.append(path)
    # the section of the guide by its new name, where a page refers to it
    old, new = '"Proof of the maximum"', '"How a fit is shown to be the best"'
    for path in (
        ROOT / "docs" / "When a Fit Has a Solution.rst",
        ROOT / "docs" / "proofs" / "frailty.rst",
        ROOT / "scripts" / "proof_record.py",
    ):
        text = path.read_text(encoding="utf-8")
        if old in text:
            told = new
            if path.suffix == ".py":  # (on two lines)
                told = new.replace("shown to", "shown \'\n        \'to")
            path.write_text(text.replace(old, told), encoding="utf-8")
            done.append(path)
    names = [str(p.relative_to(ROOT)) for p in done if p.suffix == ".py"]
    if names:
        subprocess.run([sys.executable, "-m", "black", "-q", *names], cwd=ROOT)
    print("\n".join(str(p.relative_to(ROOT)) for p in done))
    return 0


def left() -> int:
    """The lines of what a user reads that have the words still."""
    for path in _files("surpyval/*.py"):
        if "tests" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        public = not any(p[0] == "_" for p in path.relative_to(ROOT).parts)
        data = source.encode()
        for begin, end in spans(source, public):
            text = STAYS.sub("", data[begin:end].decode())
            if ANY.search(text):
                line = data[:begin].count(b"\n") + 1
                said = " ".join(text.split())
                print(f"{path.relative_to(ROOT)}:{line}: {said[:150]}")
    return 0


if __name__ == "__main__":
    sys.exit(left() if sys.argv[1:] == ["left"] else main())
