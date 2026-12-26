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


def theorems_in(text: str) -> "set[str]":
    """The theorems that ``text`` names, each by itself.

    Examples
    --------
    >>> from surpyval.utils.theorems import theorems_in
    >>> sorted(theorems_in("proofs/gamma: Theorems 5 and 6"))
    ['proofs/gamma: Theorem 5', 'proofs/gamma: Theorem 6']
    >>> sorted(theorems_in("of 'a', p/q: Theorem 1; of 'b', r: Lemma 4a"))
    ['p/q: Theorem 1', 'r: Lemma 4a']
    >>> sorted(theorems_in("proofs/growth: Theorems A1 and A11"))
    ['proofs/growth: Theorem A1', 'proofs/growth: Theorem A11']
    """
    found = set()
    for page, kind, numbers in re.findall(
        r"(?:^|; |, )([^;,]+): (Theorem|Lemma|Proposition|Corollary)s? "
        r"([A-Z]?\d+\w?(?:(?:, | and )[A-Z]?\d+\w?)*)",
        text,
    ):
        for number in re.findall(r"[A-Z]?\d+\w?", numbers):
            found.add(f"{page}: {kind} {number}")
    return found


def is_read(text: str) -> bool:
    """Whether ``text`` names theorems and somebody has read each of them.

    Examples
    --------
    >>> from surpyval.utils.theorems import is_read
    >>> is_read("Proofs That a Fit Has a Solution: Theorems 5 and 6")
    True
    >>> is_read("proofs/nowhere: Theorem 1"), is_read("")
    (False, False)
    """
    named = theorems_in(text)
    return bool(named) and named <= READ
