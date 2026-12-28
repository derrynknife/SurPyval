"""What was called "direct" is called "solved": a fit (or a bound) that is
worked out from its own equations, in steps, and not searched for.

    python research/direct_to_solved.py words   # what a user reads
    python research/direct_to_solved.py names   # modules, tests, the constant
    python research/direct_to_solved.py left    # the lines with "direct" left

``words`` changes the value of ``model.optimizer``, the text of the guides,
docstrings, messages and tests, and the names of the proof pages with every
reference to them, as a theorem is named by its page. ``names`` is for a commit
of its own, which can be left out. Each can be run again, and ends with what is
left for a reader, and with the record in step (``scripts/proof_record.py``).

No release has the word in this meaning. So a line that 0.36 had as well is of
another meaning, and is not touched: the text is changed only where it is new
since the tag ``v0.36``, which has to be there. Of the new lines, those that
speak of something else stay too (``STAYS``, and all that no rule names):
``direct_adjustment``, a "direct search" (one over a grid, or every pair) and
"directly" as an ordinary word. ``research/`` is a record, and stays.
"""

import functools
import re
import subprocess
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEFORE = "v0.36"
KINDS = {".py", ".rst", ".md", ".toml", ".inc", ".pyi", ".txt", ".yml"}
DURATIONS = ".github/test_durations.json"
PROOFS = "docs/proofs/"
GUIDE = "docs/Parametric Estimation.rst"
RECORD = "docs/Proof Record.rst"

#: A file whose name has another meaning of the word (a search over a grid)
STAYS = {"_direct_search"}

#: Between two words of a sentence: a space, or the end of a line of text or
#: of a comment
S = r"(?:[ \t]+|[ \t]*\n[ \t]*(?:#:?[ \t]+|\|[ \t]+)?)"

#: The words, in this order. Each is tried only where it begins on a new line.
WORDS = [
    # the value of ``model.optimizer``
    (r"([\"'])direct\1", r"\1solved\1"),
    (
        r"What solves this model's bounds directly",
        "This model's bounds solved",
    ),
    # what the solution of a model prints
    (r"worked out directly, no search", "solved, not searched"),
    (r"a line worked out directly", "a solved line"),
    (rf"solved{S}directly, without a search", "solved, without a search"),
    # sentences
    (
        r"Likelihood-ratio bounds solved directly, for",
        "Solved likelihood-ratio bounds, for",
    ),
    (
        rf"\bfit({S})solved({S})directly\b",
        lambda m: "solved" + _the_longest(m.groups()) + "fit",
    ),
    (
        rf"(?<!profile )(?:solved|worked({S})out)({S})directly\b([.,:;*)]*)"
        r"([ \t]?)",
        lambda m: _taken_out(m),
    ),
    (rf"(\bhas one answer), found{S}directly(?=:)", r"\1, and is solved"),
    (
        rf"\bhas({S})a({S})direct({S})solution\b",
        lambda m: "is" + _the_longest(m.groups()) + "solved",
    ),
    (rf"\b(a|the)({S})direct({S})solution\b", r"\1\2solved\3answer"),
    (rf"\bdirect({S})solution\b", r"solved\1answer"),
    (rf"\bdirect({S}(?:\w+{S})?(?:fits?|bounds)\b)", r"solved\1"),
]

#: Said once, where the guide first has the word
FIRST = '(``model.optimizer`` is ``"solved"``).'
WHAT_IT_IS = (
    " Such a fit is *solved*: worked out from its own equations, in steps, "
    "without a search from a guess. ``model.optimizer`` says how a fit was "
    "found, and ``model.maximum`` whether it is proven to be the best: a "
    '``LogNormal`` with an offset can be ``"solved"`` and a ``"local '
    'maximum"``.'
)

#: Names in the code, beside the modules' own
NAMES = [
    (r"(?<!ANY )\bDIRECT\b(?!, INDIRECT)", "SOLVED"),
    (r"\b_DIRECT_PAGE\b", "_SOLVED_PAGE"),
    (r"\b_solved_directly\b", "_solved_by"),
    (r"(?<=data\.)_direct\b", "_solved"),
    (r"(?<=\(data, \")_direct(?=\")", "_solved"),
    (r"\b_lr_direct\b", "_lr_solved_by"),
    (
        r"\btest_a_bootstrap_of_a_direct_fit\b",
        "test_a_bootstrap_of_a_solved_fit",
    ),  # noqa: E501
    (r"\btest_a_direct_fit_names_the_", "test_a_solved_fit_names_the_"),
    (r"_for_a_direct_solution\b", "_for_a_solved_answer"),
    (r"_goes_directly\b", "_is_solved"),
]


def _git(*command: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotepath=off", *command],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def files() -> "list[str]":
    return [
        path
        for path in _git("ls-files").splitlines()
        if Path(path).suffix in KINDS
        and not path.startswith("research/")
        and (ROOT / path).exists()
    ]


def new_lines() -> "dict[str, set[int]]":
    """The lines of each file, by number, that 0.36 did not have."""
    out: "dict[str, set[int]]" = {}
    of, at = None, 0
    changes = _git("diff", "-U0", "-M", BEFORE, "--", ".", ":!research")
    for line in changes.splitlines():
        if line.startswith("+++ "):
            of = out.setdefault(line[6:].rstrip("\t"), set())
        elif line.startswith("@@"):
            at = int(re.search(r"\+(\d+)", line)[1])
        elif line.startswith("+") and of is not None:
            of.add(at)
            at += 1
    return out


def _change(text: str, rules: list, new: "set[int]") -> str:
    """``text`` with ``rules`` where what they find begins on a new line."""
    for pattern, by in rules:

        def one(found: "re.Match") -> str:
            line = text.count("\n", 0, found.start()) + 1
            if line not in new:
                return found[0]
            return by(found) if callable(by) else found.expand(by)

        after = re.sub(pattern, one, text)
        # (a rule can take a word away, and never a line)
        if after.count("\n") != text.count("\n"):
            raise SystemExit(
                f"{pattern} joins two lines: {_first(text, after)}"
            )
        text = after
    return text


def _first(a: str, b: str) -> str:
    both = zip(a.splitlines(), b.splitlines())
    return next((x for x, y in both if x != y), "")


def _the_longest(between: "tuple") -> str:
    """Of what was between the words that are one now, the end of a line."""
    return next((s for s in between if s and "\n" in s), " ")


def _taken_out(found: "re.Match") -> str:
    """ "Worked out directly", in one word: with the stop that followed, and
    the end of the line where there was one between the words."""
    between = next(
        (s for s in found.groups()[:2] if s and "\n" in s), found[2]
    )
    ends = not found[4] and "\n" not in between
    return "solved" + found[3] + ("" if ends else between)


# -- the proof pages ----------------------------------------------------------


def _solved(name: str) -> str:
    return re.sub(r"direct(?!ion|or|ive)", "solved", name)


def pages() -> "dict[str, str]":
    names = [Path(path).stem for path in files() if path.startswith(PROOFS)]
    return {n: _solved(n) for n in names if _solved(n) != n}


@functools.cache
def modules() -> "dict[str, str]":
    """The modules and tests of 0.37 that bear the word, by their names."""
    old = {
        Path(p).stem
        for p in _git("ls-tree", "-r", "--name-only", BEFORE).splitlines()
    }  # noqa: E501
    names = {
        Path(path).stem
        for path in files()
        if path.startswith("surpyval/") and path.endswith(".py")
    }
    return {
        name: _solved(name)
        for name in sorted(names - old - STAYS)
        if _solved(name) != name
    }


def _pages_in(path: str, text: str, names: "dict[str, str]") -> str:
    both = set(modules())
    for old, new in names.items():
        word = rf"(?<!best_answer/)(?<![\w]){old}(?!\w)"
        if old in both:
            # a module has the name too: the page where it says so
            text = re.sub(rf"(?<=proofs/){old}(?!\w)", new, text)
            if path.startswith(PROOFS):
                text = re.sub(rf"(?<!fitters/){word}(?!\.py)", new, text)
        else:
            text = re.sub(word, new, text)
    return text


def _title(text: str) -> str:
    """The rule under a title, as long as the title."""
    return re.sub(
        r"(?m)^(?P<title>\S.*)\n(?P<rule>([=~^\-])\3+)$",
        lambda m: (
            f"{m['title']}\n{m['rule'][0] * max(len(m['title']), 3)}"
            if _solved(m["title"]) != m["title"]
            else m[0]
        ),
        text,
    )


# -- the steps ----------------------------------------------------------------


def _write(path: str, before: str, after: str, changed: list) -> None:
    if after != before:
        (ROOT / path).write_text(after, encoding="utf-8")
        changed.append(path)


def _move(folder_of: "list[str]", names: "dict[str, str]", kind: str) -> None:
    for path in folder_of:
        name = Path(path).stem
        if name in names and path.endswith(kind):
            _git("mv", path, str(Path(path).with_name(names[name] + kind)))


def words() -> "list[str]":
    new, names, changed = new_lines(), pages(), []
    for path in files():
        if path == RECORD or path.startswith("docs/solution_tables/"):
            continue  # (made from the record)
        before = (ROOT / path).read_text(encoding="utf-8")
        after = _change(before, WORDS, new.get(path, set()))
        after = _pages_in(path, after, names)
        if path == GUIDE and FIRST in after and WHAT_IT_IS not in after:
            after = after.replace(FIRST, FIRST + WHAT_IT_IS, 1)
        _write(path, before, after, changed)
    _move([path for path in files() if path.startswith(PROOFS)], names, ".rst")
    return changed


def rename() -> "list[str]":
    names, changed = modules(), []
    listed = [*files(), DURATIONS]
    for path in listed:
        before = after = (ROOT / path).read_text(encoding="utf-8")
        for old, by in names.items():
            # (a page of the proofs of that name is not this)
            after = re.sub(rf"(?<!proofs/)(?<!\w){old}(?!\w)", by, after)
        if path.startswith("docs/proofs/"):
            after = re.sub(r"\btest_direct_(?=\w+\.py)", "test_solved_", after)
        if path.endswith(".py") or path == DURATIONS:
            for pattern, by in NAMES:
                after = re.sub(pattern, by, after)
        if path.endswith(".py"):
            after = _aliases(after)
            if Path(path).stem in ("_direct_lr", "_solved_lr") or (
                "_solved_lr import" in after
            ):
                after = re.sub(r"\bDirect\b", "SolvedBounds", after)
                after = re.sub(r"(?<![\w.])_direct(?=\()", "_solved", after)
            after = _variables(after)
        _write(path, before, after, changed)
    _move([p for p in files() if p.startswith("surpyval/")], names, ".py")
    return [
        str(
            Path(p).with_name(
                names.get(Path(p).stem, Path(p).stem) + Path(p).suffix
            )
        )  # noqa: E501
        for p in changed
    ]


def _aliases(text: str) -> str:
    """``import ... as direct``, and what is asked of it, in the examples of a
    docstring too."""
    if not re.search(r"\bas direct\b", text):
        return text
    # (a variable or a name of the code can be ``solved`` already)
    taken = re.search(r"(?<![\w.`\"])solved\b *(?:=(?!=)|,.*=|\()", text)
    by = "solver" if taken else "solved"
    text = re.sub(r"\bas direct\b", f"as {by}", text)
    return re.sub(r"(?<![\w.])direct(?=\.\w|, \"_)", by, text)


def _variables(text: str) -> str:
    """The variables ``direct`` and ``directly`` of code that has to do with
    this: ``solved``, or where the code has that name, ``solved_one``."""
    if not re.search(r"\bSOLVED\b|\b_?solved_(?!one)\w+|\bSolvedB", text):
        return text
    lines = text.splitlines(keepends=True)
    tokens = list(tokenize.generate_tokens(iter([*lines, ""]).__next__))
    names = [t for t in tokens if t.type == tokenize.NAME]
    before = {id(b): a.string for a, b in zip(tokens, tokens[1:])}
    ours = [
        t
        for t in names
        if t.string in ("direct", "directly") and before[id(t)] != "."
    ]
    taken = any(t.string == "solved" and before[id(t)] != "." for t in names)
    by = "solved_one" if taken else "solved"
    for t in reversed(ours):
        (row, a), (_, b) = t.start, t.end
        line = lines[row - 1]
        lines[row - 1] = line[:a] + by + line[b:]
    return "".join(lines)


# -- what is left -------------------------------------------------------------


def left(every: bool = False) -> int:
    new, old, shown = new_lines(), 0, 0
    word = re.compile(r"direct(?!ion|or|ive)", re.I)
    for path in files():
        if path.startswith("docs/solution_tables/"):
            continue
        text = (ROOT / path).read_text(encoding="utf-8")
        for k, line in enumerate(text.splitlines(), 1):
            found = word.search(line)
            if found is None:
                continue
            if k not in new.get(path, set()) and not every:
                old += 1
                continue
            shown += 1
            a = max(0, found.start() - 60)
            print(f"  {path}:{k}: {line[a:found.end() + 50].strip()}")
    print(f'{shown} lines with "direct" left that 0.36 did not have.')
    print(f"({old} lines that 0.36 had as well are not shown: left --all)")
    return shown


def _tidy(changed: "list[str]") -> None:
    code = [path for path in changed if path.endswith(".py")]
    for tool in ("isort", "black"):
        if code:
            subprocess.run(
                [sys.executable, "-m", tool, "-q", *code], cwd=ROOT, check=True
            )
    for path in code:  # (that it can be read)
        with open(ROOT / path, "rb") as file:
            list(tokenize.tokenize(file.readline))
    subprocess.run(
        [sys.executable, "scripts/proof_record.py"], cwd=ROOT, check=True
    )


def main(asked: "list[str]") -> int:
    step = asked[0] if asked else ""
    if step not in ("words", "names", "left"):
        print(__doc__)
        return 2
    if step != "left":
        changed = words() if step == "words" else rename()
        _tidy(changed)
        print(f"{len(changed)} files changed.")
    left("--all" in asked)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
