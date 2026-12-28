"""Three names of a fitted model move to ``model.solution``.

    model.maximum_exists    ->  model.solution.exists
    model.maximum_check()   ->  model.solution.check()
    model.other_peaks       ->  model.solution.optima[1:]

``optima`` has the fit's own first, so the others are what follows it. The
old names are in no release, and nothing keeps them. ``model.maximum`` and
``model.maximum_gap`` are released, and stay.

    python research/rename_to_solution.py            # change the files
    python research/rename_to_solution.py --check    # what is left, if any

It can be run again: what is changed already is left as it is. So a branch
that was written with the old names is merged, and then this is run. It ends
with a list of what it cannot settle by itself (``left()``), and with status 1
where there is any.

What goes with the three names:

- the answer of a check says ``check.exists`` (it was ``maximum_exists``); so
  the maker ``MaximumCheck.exists(why)`` is ``MaximumCheck.one_exists(why)``;
- another peak is ``below_best`` (it was ``below``), as an ``Optimum`` is;
- the keys of a saved model: ``solution_exists``, ``solution_exists_why``,
  ``solution_check`` (with ``exists`` in it) and ``other_optima`` (with
  ``below_best``). The old keys are in no release, so nothing has to read them.

What stays: the modules ``utils/maximum_check.py`` and
``univariate/parametric/_maximum_exists.py`` and ``_other_peaks.py``, the
function ``maximum_check(model)`` and the class ``MaximumCheck``, which are not
names of a model; ``_other_peaks``, which is another thing in the recurrent
models; the names of tests; and what is in ``research/``, as a record.
"""

import ast
import hashlib
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KINDS = {".py", ".rst", ".md", ".toml", ".inc", ".pyi"}
WIDTH = 79

CHECKS = "surpyval/utils/maximum_check.py"
SOLUTION = "surpyval/utils/solution.py"
MODEL = "surpyval/serialisation.py"
PARAMETRIC = "surpyval/univariate/parametric/parametric.py"
PEAKS = "surpyval/univariate/parametric/_other_peaks.py"
REGRESSION = "surpyval/univariate/regression/parametric_regression_model.py"
IN_A_WINDOW = "surpyval/univariate/parametric/fitters/spacings_in_a_window.py"
SPACINGS = "surpyval/univariate/parametric/fitters/mps.py"

#: The names that a ``MaximumCheck`` goes by; ``x.maximum_exists`` of any
#: other is of a model. (``left`` compares this with what is assigned.)
OF_A_CHECK = {"answer", "check", "checked", "found", "proof", "c"}

OLD = re.compile(
    r"(?<!_)maximum_exists(?:_why)?\b|(?<!_)maximum_check\b|"
    r"(?<!_)other_peaks\b|MaximumCheck\.exists\b"
)

# -- the text ----------------------------------------------------------------

KEYS = {
    "maximum_exists_why": "solution_exists_why",
    "maximum_exists": "solution_exists",
    "maximum_check": "solution_check",
    "other_peaks": "other_optima",
}

#: Sentences that no rule reads right, by file
SENTENCES = {
    CHECKS: [
        # (a list that was put together in two pieces)
        (
            "_MULTI_STATE: tuple[ProofEntry, ...] = tuple(\n",
            "_MULTI_STATE: tuple[ProofEntry, ...] = (\n    *(\n",
        ),
        ("    )\n)\n_MULTI_STATE += (\n", "    )\n    ),\n"),
        ("its ``maximum_exists`` included", "its ``exists`` included"),
        ('entry.get("maximum_exists")', 'entry.get("exists")'),
        ("true or false of maximum_exists;", "true or false of exists;"),
        ("and maximum_exists {exists!r}", "and exists {exists!r}"),
        (
            '(known.exists, "maximum_check")',
            '(known.exists, "solution.check()")',
        ),
        (
            "Call maximum_check on a fitted",
            "Call solution.check() on a fitted",
        ),
        (
            "suite asks for maximum_exists itself",
            "suite asks for solution.exists itself",
        ),
    ],
    "docs/surpyval.serialisation.rst": [
        ("With ``maximum_exists``, the", "With ``solution_exists``, the"),
    ],
    PARAMETRIC: [
        (
            "#: ``other_peaks`` (documented under Attributes above)",
            "#: The other optima, for ``solution.optima``",
        ),
    ],
    MODEL: [
        (
            "``maximum_exists`` in the same way, where",
            "``solution_exists`` in the same way, where",
        ),
    ],
    "surpyval/tests/univariate/parametric/test_every_peak.py": [
        ("``Parametric.other_peaks``", "``model.solution.optima``"),
    ],
    # (else the answer would be compared with itself)
    "surpyval/tests/univariate/parametric/test_solution.py": [
        (
            "said.exists is model.maximum_exists",
            "said.exists is maximum_check.existence(model).exists",
        ),
        (
            "said.check() == model.maximum_check()",
            "said.check() == maximum_check.maximum_check(model)",
        ),
    ],
    "surpyval/tests/univariate/regression/test_every_peak.py": [
        # (parameters that no search gave: of their optima nothing is known)
        (
            "model.with_params(model.params).other_peaks == []",
            "model.with_params(model.params).solution.optima is None",
        ),
    ],
    "surpyval/tests/utils/test_maximum_check.py": [
        ("both.maximum_exists is None", "both.exists is None"),
    ],
    "surpyval/tests/univariate/regression/test_curve_ceiling.py": [
        ("and said.maximum_exists", "and said.exists"),
    ],
    # The others of a search, and not of a model
    IN_A_WINDOW: [("    other_peaks: tuple = ()", "    others: tuple = ()")],
    SPACINGS: [("found.other_peaks", "found.others")],
    "surpyval/tests/univariate/parametric/test_solution_of_spacings.py": [
        ("_replace(other_peaks=", "_replace(others="),
    ],
    "surpyval/tests/univariate/parametric/test_spacings_in_a_window.py": [
        ("_replace(other_peaks=", "_replace(others="),
        ("other_peaks=(OtherPeak(", "others=(OtherPeak("),
        (
            "maximum_gap, other_peaks = None, ()",
            "maximum_gap, _other_peaks = None, ()",
        ),  # noqa: E501
    ],
    "surpyval/univariate/regression/_prediction.py": [
        ("    other_peaks: Any\n", "    _other_peaks: Any\n"),
    ],
    PEAKS: [
        # (lines that the longer name makes too long)
        (
            "whose log-likelihood is only {first.below:.3g} lower",
            'whose log-likelihood is only "\n        f"{first.below:.3g} lower',  # noqa: E501
        ),
        (
            "below the fit's, where {what} \"\n",
            'below the fit\'s, where "\n            f"{what} "\n',
        ),
        ("(``Parametric.other_peaks``)", "(``model.solution.optima``)"),
        ("model.other_peaks", "model._other_peaks"),
    ],
}

#: What holds of every file, in this order
RULES = [
    # a key, listed in the documentation of saved models
    (
        r"(?m)^(\s+\* - ``)(maximum_exists_why|maximum_exists|maximum_check|"
        r"other_peaks)(``)$",
        lambda m: m[1] + KEYS[m[2]] + m[3],
    ),
    # inside a saved check
    (
        r"(?m)^(.*\"status\".*)$",
        lambda m: m[1].replace('"maximum_exists"', '"exists"'),
    ),
    # a key, in quotes
    (
        r"([\"'])(maximum_exists_why|maximum_exists|maximum_check|other_peaks)"
        r"\1",
        lambda m: m[1] + KEYS[m[2]] + m[1],
    ),
    # the maker of an answer
    (r"MaximumCheck\.exists\b", "MaximumCheck.one_exists"),
    # the method (a function of that name in a module is given the model)
    (r"(?<=[\w\)\]])\.maximum_check\(\)", ".solution.check()"),
    (r":meth:`(?:~[\w.]*\.)?maximum_check`", "``solution.check()``"),
    (
        r"(?<![\w`:])(`{1,2})maximum_check(?:\(\))?\1(?!`)",
        r"\1solution.check()\1",
    ),
    # the property, of an answer and of a model
    (
        r"(solution\.check\(\)|MaximumCheck\.\w+\([^()\n]*\))\.maximum_exists\b",  # noqa: E501
        r"\1.exists",
    ),
    (
        r"\b(\w+)\.maximum_exists\b(?!\()",
        lambda m: m[1]
        + (".exists" if m[1] in OF_A_CHECK else ".solution.exists"),
    ),
    (r"(?<=[\)\]])\.maximum_exists\b(?!\()", ".solution.exists"),
    (r"\bmaximum_exists=", "exists="),
    (r":attr:`maximum_exists`", "``solution.exists``"),
    # the others
    (
        r"(?<=[\w\)\]])\.other_peaks\[(\d)\]",
        lambda m: f".solution.optima[{int(m[1]) + 1}]",
    ),
    (r"(?<=[\w\)\]])\.other_peaks\b", ".solution.optima[1:]"),
    (r"(?<![\w`])(`{1,2})other_peaks\1(?!`)", r"\1solution.optima\1"),
]

#: Of the words of a comment, a message or a page, and not of code: a module
#: can have a function of the same name
WORDS = [
    (
        r"(?<![\w./*:])maximum_exists\b(?!\s*[:=(,]|\.py|\s+as\b)",
        "solution.exists",
    ),
    (r"(?<![\w./*:`])maximum_check\(\)", "solution.check()"),
]

#: In the files that speak of other peaks
BELOW = [
    (
        r"(\b(?:p|peak|one|two|first|second|other|lower|higher|a|b|c)|"
        r"\bnew\[0\]|(?:optima|_other_peaks)\[\d\])\.below\b(?!\()",
        r"\1.below_best",
    ),
    (r"(OtherPeak\([^()\n]*\))\.below\b", r"\1.below_best"),
    (r"\"below\"", '"below_best"'),
    (r"(?m)^    below: float$", "    below_best: float"),
    (r"``below``", "``below_best``"),
]


def _words(text: str) -> "list[tuple[int, int]]":
    """Where the comments and the strings of ``text`` are, Python code."""
    starts, at = [], 0
    for line in text.splitlines(keepends=True):
        starts.append(at)
        at += len(line)
    starts.append(at)
    kinds = {tokenize.STRING, tokenize.COMMENT}
    kinds.add(getattr(tokenize, "FSTRING_MIDDLE", tokenize.STRING))
    lines = text.splitlines(keepends=True)
    return [
        (
            starts[one.start[0] - 1] + one.start[1],
            starts[one.end[0] - 1] + one.end[1],
        )
        for one in tokenize.generate_tokens(iter([*lines, ""]).__next__)
        if one.type in kinds
    ]


def _in_code(path: str, text: str) -> str:
    """``text`` with the package's own reading of a model's other peaks from
    what the model keeps: ``optima`` is ``None`` of parameters that were
    changed, and where the fit is at none of its optima what follows the first
    is not all the others."""
    if not path.startswith("surpyval/") or "/tests/" in path:
        return text
    if not path.endswith(".py"):
        return text
    words = _words(text)
    for found in reversed(list(re.finditer(r"\.other_peaks\b", text))):
        if not any(a <= found.start() < b for a, b in words):
            text = (
                text[: found.start()] + "._other_peaks" + text[found.end() :]
            )
    return text


def _in_words(path: str, text: str) -> str:
    """``text`` with :data:`WORDS`, in its words alone."""
    if not path.endswith(".py"):
        for pattern, by in WORDS:
            text = re.sub(pattern, by, text)
        return text
    for a, b in reversed(_words(text)):
        said = text[a:b]
        for pattern, by in WORDS:
            said = re.sub(pattern, by, said)
        text = text[:a] + said + text[b:]
    return text


def _of_the_class(text: str) -> str:
    """The body of ``MaximumCheck``, where the name is that of its field."""
    text = re.sub(r"\bself\.maximum_exists\b", "self.exists", text)
    text = re.sub(r"\bdef exists\(", "def one_exists(", text)
    text = re.sub(r"(?m)^    maximum_exists(?= ?:)", "    exists", text)
    return text.replace("``maximum_exists``", "``exists``")


def rename(path: str, text: str) -> str:
    """``text``, the file at ``path``, with the new names."""
    # (which files, before the name is gone)
    others = re.search(r"other_peaks|OtherPeak|optima\[1", text)
    if not (OLD.search(text) or others or path in (SOLUTION, PEAKS)):
        return text
    if path == CHECKS:
        a, b = _span(text, "MaximumCheck")
        text = text[:a] + _of_the_class(text[a:b]) + text[b:]
        text = re.sub(
            r"(replace\([^()]*?\b)maximum_exists=", r"\1exists=", text
        )
        text = text.replace(
            ":meth:`~MaximumCheck.exists`", ":meth:`~MaximumCheck.one_exists`"
        )
    for old, new in SENTENCES.get(path, []):
        text = text.replace(old, new)
    text = _in_code(path, text)
    for pattern, by in RULES:
        text = re.sub(pattern, by, text)
    text = _in_words(path, text)
    if others and "univariate/" in path or path == SOLUTION:
        for pattern, by in BELOW:
            if "/tests/" in path and pattern == "``below``":
                continue  # (of a limit, in words)
            text = re.sub(pattern, by, text)
    return text


# -- what is moved -----------------------------------------------------------

EXISTS = '''    @property
    def exists(self) -> "bool | None":
        """Whether what the fit optimises has a best value at all: ``True``
        where it is shown that some parameter values are the best, whether or
        not the fit is at them; ``False`` where it is shown that none are, as
        others are always better; ``None`` where neither is known, or where the
        parameters do not come from such a fit.

        ``status`` says what the fit reached. For one that is ``"verified"``
        the most that any others can be better by was worked out, so there is a
        best; one that is ``"not proven"`` can have ``True`` here all the same.
        :meth:`check` gives the reason, and the written theorem where there is
        one.

        Examples
        --------
        >>> import surpyval as surv
        >>> surv.Weibull.fit([4, 7, 9, 12, 15]).solution.exists
        True

        With an offset, the Weibull's likelihood rises without limit as the
        offset closes on the first failure:

        >>> x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0]
        >>> surv.Weibull.fit(x, offset=True).solution.exists
        False
        """
        return existence(self._model).exists
'''

CHECK = '''    def check(self) -> MaximumCheck:
        """Try to prove that the fit is the best there is, by an argument that
        is too slow to make at every fit, and say what came of it.

        The answer is one of: the best, within how much; at a peak, though it
        is not known to be the highest or there is no highest; that there is a
        best one, but not that the fit is it; beaten, with the better
        parameters where they can be named; that there is none; or not known,
        and why. Of a fit that solves equations it is whether the fit is a root
        of them. Printed, it says *proven* only with the written theorem that
        it rests on (``theorem``), and *argued* where there is none yet. A fit
        that is ``"verified"`` was checked when it was made, and is not again.
        The model is not changed: to use better parameters, fit again from
        them.

        For a distribution fitted to truncated data it takes about 0.1 s for
        tens of units, and seconds for a thousand. A Gamma or a Beta with few
        failures among many units still running, entered late, can take half
        a minute, and end in not known.

        The proofs are about SurPyval's own formulas. A distribution, or a
        class of fitter, of your own derived from one of ours gets none of
        them; a class that writes its own ``fit`` answers for what that
        returns.

        Returns
        -------
        MaximumCheck
            The answer (``status``), with ``exists``, ``gap``, ``by``,
            ``params``, ``distance``, ``region``, ``theorem`` and ``why``.

        Raises
        ------
        NotAvailable
            If the parameters do not come from a fit that looks for a best
            value (given parameters, a posterior, a curve by a formula).

        Examples
        --------
        >>> import surpyval as surv
        >>> check = surv.Weibull.fit([4, 7, 9, 12, 15]).solution.check()
        >>> check.status, check.why
        ('proven', 'worked out when the model was fitted')
        """
        return maximum_check(self._model)
'''

#: What the documentation of the models' ``other_peaks`` said and that of
#: ``optima`` did not
_WHERE = """log-likelihood is ``below_best``, the fit's. Empty
        where the fit ended at none, but for those that ``count_optima()`` has
        found since: ``below_best`` is then from the best of them.
"""
_WHERE_TOO = """log-likelihood is ``below_best``, the fit's. Empty
        where the fit ended at none, but for those that ``count_optima()`` has
        found since: ``below_best`` is then from the best of them.

        Others are looked for in fits to truncated data for which one peak is
        not proven: by maximum likelihood, or ``how="MPS"`` in a window, of a
        Weibull, Gumbel, GumbelLEV, Gompertz, Normal, LogNormal, Logistic or
        LogLogistic with every parameter free and no option; and in
        regressions, along the shape or spread where there is one best value
        of the other parameters at each (a Weibull in proportional hazards or
        accelerated failure time, a Gumbel in proportional hazards, a
        LogNormal in accelerated failure time, and a Normal or LogNormal
        accelerated life model), and along the coefficients of an Exponential
        or a Rayleigh. Of any other fit there is at most the one peak that it
        was first at, and left for a higher.

        That none is listed does not say that there is none. A search can
        fail, and leaves out a peak more than 30 lower in log-likelihood. The
        fit warns of one that the data cannot tell from its own. To ask one
        something else make a model of its parameters:
        ``surv.Weibull.from_params(optimum.params)``.
"""


#: The documentation that ``EXISTS`` and ``CHECK`` were made from, by its
#: words: where a merge has changed it, they have to follow
_MADE_FROM = {
    "maximum_exists": "6e9f18316ef65b4f",
    "maximum_check": "d559edf093d23f54",
}


def _same_words(text: str) -> None:
    """Refuse where the documentation that is moved is not what it was."""
    for name, was in _MADE_FROM.items():
        span = _span(text, "SerialisableMixin", name)
        if span is None:
            continue
        said = " ".join(text[span[0] : span[1]].split())
        now = hashlib.sha256(said.encode()).hexdigest()[:16]
        if now != was:
            raise SystemExit(
                f"{MODEL}: {name} has other words now ({now}): put them in "
                "EXISTS or CHECK"
            )


def _span(text: str, *names: str) -> "tuple[int, int] | None":
    """Where the definition of ``names`` (a class and what is in it) is, with
    its decorators; ``None`` where there is none."""
    body, node = ast.parse(text).body, None
    for name in names:
        node = next((n for n in body if getattr(n, "name", "") == name), None)
        if node is None:
            return None
        body = node.body
    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    lines = text.splitlines(keepends=True)
    return len("".join(lines[: first - 1])), len(
        "".join(lines[: node.end_lineno])
    )


def _drop(text: str, *names: str) -> str:
    span = _span(text, *names)
    if span is None:
        return text
    return text[: span[0]].rstrip() + "\n\n" + text[span[1] :].lstrip("\n")


def move(path: str, text: str) -> str:
    """``text`` with the three members where they belong."""
    if path == MODEL:
        _same_words(text)
        text = _drop(text, "SerialisableMixin", "maximum_exists")
        return _drop(text, "SerialisableMixin", "maximum_check")
    if path == PARAMETRIC:
        text = _drop(text, "Parametric", "other_peaks")
        return re.sub(
            r"(?ms)^    other_peaks : list of OtherPeak\n.*?(?=^    \w+ : )",
            "",
            text,
        )
    if path == REGRESSION:
        return _drop(text, "ParametricRegressionModel", "other_peaks")
    if path == SOLUTION and "self._model.maximum_" in text:
        for name, new in (("exists", EXISTS), ("check", CHECK)):
            a, b = _span(text, "Solution", name)
            text = text[:a] + new + text[b:]
        if _WHERE not in text:
            raise SystemExit(f"{path}: the text on `optima` is another now")
        text = text.replace(_WHERE, _WHERE_TOO)
        return text.replace(
            "    changed,\n    existence_in_words,\n",
            "    changed,\n    existence,\n    existence_in_words,\n"
            "    maximum_check,\n",
        )
    return text


# -- the width of comments and docstrings ------------------------------------


def _prose(line: str) -> bool:
    text = line.strip()
    return bool(text) and not re.match(
        r">>>|\.\.\. |- |\* |\"\"\"$|\.\. ", text
    )


def _spill(before: str, after: str) -> str:
    """``after``, with the comments and docstrings that became too long cut
    at a word, and the rest put before the next line of the same paragraph.
    Code is left to black."""
    was = set(before.splitlines())
    lines, k = after.splitlines(), 0
    while k < len(lines):
        line = lines[k]
        touched = line not in was
        if touched and len(line) > WIDTH and _is_text(line, lines, k):
            indent = re.match(r"\s*(?:#:? )?", line)[0]
            cut = line.rfind(" ", len(indent) + 1, WIDTH + 1)
            head, tail = line[:cut].rstrip(), line[cut:].strip()
            lines[k] = head
            follows = lines[k + 1] if k + 1 < len(lines) else ""
            same = re.match(r"\s*(?:#:? )?", follows)[0] == indent
            if same and _prose(follows):
                lines[k + 1] = f"{indent}{tail} {follows[len(indent):]}"
            else:
                lines.insert(k + 1, indent + tail)
            was.discard(lines[k + 1])
        k += 1
    return "\n".join(lines) + "\n"


def _is_text(line: str, lines: "list[str]", k: int) -> bool:
    if re.match(r"\s*#", line):
        return True
    if re.match(r'\s*"""\w|\s*"""`', line) and line.count('"""') == 1:
        return True
    quotes = sum(row.count('"""') for row in lines[:k])
    return quotes % 2 == 1 and _prose(line)


# -- what is left ------------------------------------------------------------

NEW = re.compile(r"solution[._]|below_best|one_exists")

#: What may stay: names of modules, of tests and of functions in a module
STAYS = re.compile(
    r"_maximum_exists|maximum_exists\*?_?\w*\.py|``test_maximum_exists``|"
    r"utils[./]maximum_check|import .*|^\s*(?:\.\.\. )?\s*\w+,$|"
    r"def maximum_(?:exists|check)\(|:maximum_(?:exists|check)\b|"
    r":func:`~?[\w.]*`|\w*test_\w+|(?<!\.)\bmaximum_check\(\w|"
    r"(?<!\.)\bmaximum_exists\(|\w+\.maximum_(?:exists|check)\((?!\))|"
    r"\bmaximum_check\.\w+|setattr\(maximum_check|maximum_\w+ as\b"
)


def left(path: str, text: str) -> "list[str]":
    """What a person has to look at in ``text``."""
    out = []
    for k, line in enumerate(text.splitlines(), 1):
        if OLD.search(STAYS.sub("", line)):
            out.append(f"{path}:{k}: an old name: {line.strip()}")
        if path.endswith(".py") and len(line) > WIDTH:
            if NEW.search(line) and "noqa" not in line:
                out.append(f"{path}:{k}: too long: {line.strip()}")
    if path.endswith(".py"):
        out += _doubtful(path, text)
        out += [
            f"{path}: a class of its own `other_peaks`: derive it from "
            "`HasOptima` (utils/solution.py), and drop the property"
        ] * bool(re.search(r"(?m)^    def other_peaks\(", text))
    return out


def _makes_a_check(value: "ast.expr | None") -> "bool | None":
    """Whether an assigned value is a ``MaximumCheck``; ``None`` where that
    is not to be seen from here."""
    if not isinstance(value, ast.Call):
        return None
    called = ast.unparse(value.func)
    if called == "maximum_check" or called.startswith("MaximumCheck"):
        return True
    if called.endswith(("solution.check", ".maximum_check")):
        return True
    return False if re.search(r"\.fit\w*$|from_dict$", called) else None


def _doubtful(path: str, text: str) -> "list[str]":
    """Where a name says that it is an answer, and what it was given is a
    model, or the other way round."""
    out = []
    for scope in ast.walk(ast.parse(text)):
        if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        given: "dict[str, set]" = {}
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        made = _makes_a_check(node.value)
                        given.setdefault(target.id, set()).add(made)
        for node in ast.walk(scope):
            if not isinstance(node, ast.Attribute):
                continue
            of = node.value
            if node.attr == "exists" and isinstance(of, ast.Name):
                if given.get(of.id) == {False}:
                    out.append(f"{path}:{node.lineno}: {of.id} is a model")
            if (
                node.attr == "exists"
                and isinstance(of, ast.Attribute)
                and of.attr == "solution"
                and isinstance(of.value, ast.Name)
                and given.get(of.value.id) == {True}
            ):
                name = of.value.id
                out.append(f"{path}:{node.lineno}: {name} is an answer")
    return out


# -- the run -----------------------------------------------------------------


def _unreleased(text: str) -> "tuple[str, str]":
    """The changelog's section of the version to come, and the rest."""
    heads = list(re.finditer(r"(?m)^v\d+\.\d+.*\n[-=~^]+$", text))
    if not heads or "unreleased" not in heads[0][0].lower():
        return "", text
    end = heads[1].start() if len(heads) > 1 else len(text)
    return text[:end], text[end:]


def new_text(path: str, text: str) -> str:
    if path == "docs/changelog.rst":
        ours, released = _unreleased(text)
        return rename(path, ours) + released
    return rename(path, move(path, text))


def files() -> "list[str]":
    listed = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True
    )
    return [
        path
        for path in listed.stdout.splitlines()
        if Path(path).suffix in KINDS and not path.startswith("research/")
    ]


def main(check: bool) -> int:
    changed, doubts = [], []
    for path in files():
        before = (ROOT / path).read_text(encoding="utf-8")
        after = new_text(path, before)
        if path.endswith(".py") and after != before:
            after = _spill(before, after)
        if after != before:
            changed.append(path)
            if not check:
                (ROOT / path).write_text(after, encoding="utf-8")
    code = [path for path in changed if path.endswith(".py")]
    if code and not check:
        for tool in ("isort", "black"):
            subprocess.run(
                [sys.executable, "-m", tool, "-q", *code], cwd=ROOT, check=True
            )
    if changed and not check:
        subprocess.run(
            [sys.executable, "scripts/proof_record.py"], cwd=ROOT, check=True
        )
    for path in files():
        text = (ROOT / path).read_text(encoding="utf-8")
        if path == "docs/changelog.rst":
            text = _unreleased(text)[0]
        doubts += left(path, text)
    said = "would change" if check else "changed"
    print(f"{len(changed)} files {said}:", *changed, sep="\n  ")
    if doubts and not (check and changed):
        print(f"{len(doubts)} to look at:", *doubts, sep="\n  ")
    return int(bool(doubts) or (check and bool(changed)))


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
