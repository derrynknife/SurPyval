"""Which written theorems somebody has read.

A claim about a best answer is called *proven* only by a theorem whose proof
is written out in the documentation and has been read by somebody who did not
write it. ``model.maximum_check()`` and the proof record (``docs/Proof
Record.rst``) both ask this list. A theorem is named as ``"page: Theorem 2"``,
the page by its path under ``docs`` without ``.rst``.
"""

import re

_FIRST = "Proofs That a Fit Has a Solution"
_SHARE = "proofs/limited_share"
_ADDITIVE = "proofs/additive_distributional"
_ADDITIVE_WEIBULL = "proofs/additive_weibull"

#: The theorems whose proofs somebody who did not write them has read, as
#: they now stand, and found to hold. A theorem or a proof that is changed
#: comes off this list until it is read again.
READ = frozenset(
    {
        *(f"{_FIRST}: Theorem {k}" for k in (1, 2, 3, 4, 5, 6)),
        *(f"{_SHARE}: Theorem {k}" for k in (1, 2, 3, 4, 5, 6, 7, 8, 9)),
        *(f"{_ADDITIVE}: Theorem A{k}" for k in range(1, 12)),
        *(f"{_ADDITIVE}: Theorem E{k}" for k in range(2, 9)),
        *(f"{_ADDITIVE}: Theorem D{k}" for k in range(1, 7)),
        *(f"{_ADDITIVE}: Theorem L{k}" for k in range(1, 5)),
        *(f"{_ADDITIVE_WEIBULL}: Theorem {k}" for k in range(1, 11)),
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
