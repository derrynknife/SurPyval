"""Which written theorems somebody has read.

A claim about a best answer is called *proven* only by a theorem whose proof
is written out in the documentation and has been read by somebody who did not
write it. ``model.maximum_check()`` and the proof record (``docs/Proof
Record.rst``) both ask this list. A theorem is named as ``"page: Theorem 2"``,
the page by its path under ``docs`` without ``.rst``.
"""

import re
from collections.abc import Iterator

#: The theorems whose proofs somebody who did not write them has read, as
#: they now stand, and found to hold, a line for each page. A theorem or a
#: proof that is changed comes off until it is read again. A page can be here
#: before its file is: ``python scripts/proof_record.py --pages`` names those
#: that are missing.
_READ = {
    "Proofs That a Fit Has a Solution": "1-6; Lemma 1-2",
    "proofs/aalen_weights": "1-6",
    "proofs/additive_distributional": (
        "A1-A16, E2-E8, D1-D6, L1-L4; Lemma A1-A2, E1"
    ),
    "proofs/additive_weibull": "1-17; Lemma 1-2",
    "proofs/copulas": "1-15; Lemma 1-9",
    "proofs/counting_peaks": "1-19, 10a, 10b; Lemma 1",
    "proofs/counts": "1-31, 5a, 15a, 15b, 15c, 26a; Lemma 1-5",
    "proofs/cox": "1-8; Lemma D, E",
    "proofs/cox_weights": "1-5",
    "proofs/degradation_joint": "1-26; Lemma 1-7",
    "proofs/direct_lr_bounds": "1-4; Lemma 1-3",
    "proofs/direct_method_its_cost": "1-5",
    "proofs/direct_moments_and_spacings": "1-8; Lemma 1-5",
    "proofs/equivalence_ageing": "1-14, 4a, 4b; Lemma 1-3; Proposition 1",
    "proofs/frailty": "1-24, 9a, 13a, 17a, 19a; Lemma 1-6",
    "proofs/gamma_beta_gompertz": "1-19, 7a; Lemma 1-8",
    "proofs/gamma_direct": "1-3; Lemma 1-3; Corollary 1-2",
    "proofs/general_prover": "1-8; Lemma 1-5",
    "proofs/growth": "1-23, 4a, 9a, 15a, 15b, 19a; Lemma 1-6",
    "proofs/growth_covariates": "1-3",
    "proofs/larger_families": "1-14; Lemma 1-7",
    "proofs/limited_share": "1-9; Lemma 1-2",
    "proofs/logistic_peaks": "1-8; Lemma 1",
    "proofs/logistic_solved": "1-4; Lemma 1-2",
    "proofs/mixture_highest_peak": "1-7; Lemma 1",
    "proofs/multistate": "1-26; Lemma 1-2",
    "proofs/nonparametric": "1-42; Lemma 1",
    "proofs/normal_direct": "1-3; Lemma 1-3; Corollary 1",
    "proofs/normal_direct_any": "1-2; Lemma 1",
    "proofs/number_of_peaks": "1-4; Lemma 1-3",
    "proofs/offset_bounds": "1-3; Lemma 1-3; Proposition 1-2",
    "proofs/offsets_mixtures": "1-18, 2a, 7a, 7b",
    "proofs/other_measures": "1-33; Lemma A, B, C, D",
    "proofs/ph_one_curve": (
        "1-10, 2a, 5a, 6a, 7a, 7b, 8a; Lemma 1-3; Corollary 1, 1a, 2"
    ),
    "proofs/quick_shapes": "1-5",
    "proofs/recurrent_frailty": "1-27; Lemma 1-10",
    "proofs/regressions": "1-16; Lemma 3-7; Corollary 1",
    "proofs/regressions_by_moments": "1-8",
    "proofs/regressions_by_moments_two_laws": "1-5",
    "proofs/repair": "1-20; Lemma 1-6",
    "proofs/rows": "1-6; Lemma 1-2",
    "proofs/semiparametric": "1-10, 3a, 3b, 5a; Lemma A, B, C",
    "proofs/solved_gompertz": "1-2; Lemma 1-2",
    "proofs/solved_many_peaks": "1-4; Lemma 1-5",
    "proofs/truncated": (
        "1-21, 4a, 7a, 7b, 7c, 7d, 7e, 8a, 9a; Lemma 1-3, E1-E2; Corollary 1-3"
    ),
    "proofs/truncated_regressions": "1-21; Lemma 1-21; Corollary 1-13",
    "proofs/uniform_any": "1-10; Lemma 1",
    "proofs/weibull_direct_any": "1-4; Lemma 1-2",
    "proofs/weibull_direct_late": "1-9; Lemma 1-2",
    "proofs/weibull_direct_looks": "1-7; Lemma 1-2",
    "proofs/weibull_direct_regressions": "1-3; Lemma 1-2",
    "proofs/weibull_one_way": "1-4; Lemma 1",
}


def _expanded(page: str, listed: str) -> "Iterator[str]":
    """The names behind a line: ``"1-3, 4a; Lemma A"``."""
    for part in listed.split("; "):
        kind, _, numbers = part.partition(" ")
        if not kind.isalpha() or len(kind) == 1:
            kind, numbers = "Theorem", part
        for number in numbers.split(", "):
            first, _, last = number.partition("-")
            letter = first.rstrip("0123456789")
            if last:
                ends = int(first[len(letter) :]), int(last[len(letter) :])
                for k in range(ends[0], ends[1] + 1):
                    yield f"{page}: {kind} {letter}{k}"
            else:
                yield f"{page}: {kind} {number}"


#: The same, each theorem by its name
READ = frozenset(
    name for page, listed in _READ.items() for name in _expanded(page, listed)
)

#: Those that rest on a theorem quoted from elsewhere that nobody has compared
#: with its source
QUOTING = frozenset(
    {
        "proofs/copulas: Theorem 3",
        "proofs/direct_lr_bounds: Lemma 1",
        "proofs/recurrent_frailty: Theorem 27",
        "proofs/repair: Theorem 19",
        "proofs/truncated: Theorem 7d",
    }
)


#: One page with its theorems, as in "proofs/gamma: Theorems 5 and 6"
_NAMED = re.compile(
    # (of a part of the model, whose name can be any text, or a pair)
    r"(?:of (?:"
    r"'[^']*'|\"[^\"]*\"|\((?:'[^']*'|\"[^\"]*\"|[^()'\"])*\)|[^,;]+"
    r"), )?"
    r"(?P<page>[^;,:]+): "
    r"(?P<kind>Theorem|Lemma|Proposition|Corollary)s? "
    r"(?P<numbers>[0-9A-Z]+[a-z]?(?:(?:, | and )[0-9A-Z]+[a-z]?)*)"
)


def theorems_in(text: str) -> "set[str]":
    """The theorems that ``text`` names, each by itself. A text that is not
    names alone is refused: what was not understood was not read.

    Examples
    --------
    >>> from surpyval.utils.theorems import theorems_in
    >>> sorted(theorems_in("proofs/gamma: Theorems 5 and 6"))
    ['proofs/gamma: Theorem 5', 'proofs/gamma: Theorem 6']
    >>> text = "of 'a', p/q: Theorem 1; of ('b', 'c'), r: Lemma C"
    >>> sorted(theorems_in(text))
    ['p/q: Theorem 1', 'r: Lemma C']
    """
    found, at = set(), 0
    while at < len(text):
        named = _NAMED.match(text, at)
        end = -1 if named is None else named.end()
        if named is None or not (
            end == len(text) or text[end:].startswith("; ") and text[end + 2 :]
        ):
            raise ValueError(
                f"{text[at:]!r} does not begin with the name of a theorem: "
                "write 'page: Theorem 2', or 'page: Theorems 2, 3 and 4a', "
                "and a semicolon between pages."
            )
        for number in re.split(", | and ", named["numbers"]):
            found.add(f"{named['page']}: {named['kind']} {number}")
        at = end + 2
    return found


def is_read(text: str) -> bool:
    """Whether ``text`` names theorems, and nothing else, and somebody has
    read each of them.

    Examples
    --------
    >>> from surpyval.utils.theorems import is_read
    >>> is_read("Proofs That a Fit Has a Solution: Theorems 5 and 6")
    True
    >>> is_read("proofs/nowhere: Theorem 1"), is_read("")
    (False, False)
    >>> is_read("Proofs That a Fit Has a Solution: Theorems 1 to 9")
    False
    """
    try:
        named = theorems_in(text)
    except ValueError:
        return False
    return bool(named) and named <= READ


def is_quoting(text: str) -> bool:
    """Whether a theorem that ``text`` names rests on a quoted one that
    nobody has compared with its source (:data:`QUOTING`).

    Examples
    --------
    >>> from surpyval.utils.theorems import is_quoting
    >>> is_quoting("proofs/copulas: Theorems 1 and 3")
    True
    """
    try:
        return bool(theorems_in(text) & QUOTING)
    except ValueError:
        return False
