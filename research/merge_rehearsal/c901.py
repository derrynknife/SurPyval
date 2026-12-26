f = "surpyval/univariate/parametric/_maximum_exists.py"
s = open(f).read()
i = s.index(
    "        from . import _beta_geometric_windows, _negative_binomial_windows\n"
)
i = s.index(
    "        from . import _beta_geometric_windows, _negative_binomial_windows\n",
    s.index("\ndef covered("),
)
end = "        return partial(reader, surv_data)\n    if options > 1"
j = s.index(end, i) + len("        return partial(reader, surv_data)\n")
block = s[i:j]
import textwrap

body = textwrap.indent(textwrap.dedent(block), "    ")
s = s[:i] + "        return _covered_windows(dist, surv_data, name)\n" + s[j:]
k = s.index("\ndef covered(")
s = (
    s[:k]
    + '\ndef _covered_windows(\n    dist: Any, surv_data: SurpyvalData, name: str\n) -> _Reader | None:\n    """:func:`covered`, of a plain fit of a NegativeBinomial or a\n    BetaGeometric (``name``) to counts seen through windows."""\n'
    + body
    + "\n"
    + s[k:]
)
open(f, "w").write(s)
f = "surpyval/univariate/parametric/optimised_fit.py"
s = open(f).read()
old = """        if surv_data.weighted:
            from ._weighted import check_weighted_fit

            check_weighted_fit(surv_data, how)
        x, c, n, t = surv_data.x"""
assert s.count(old) == 1
s = s.replace(
    old,
    """        _check_weights(surv_data, how)
        x, c, n, t = surv_data.x""",
)
s = s.replace(
    "\ndef _shown_to_have_none(",
    '''
def _check_weights(surv_data: SurpyvalData, how: str) -> None:
    """Refuse what a fit with sampling weights cannot take."""
    if surv_data.weighted:
        from ._weighted import check_weighted_fit

        check_weighted_fit(surv_data, how)


def _shown_to_have_none(''',
    1,
)
s = s.replace(
    "type(base).__name__ not in _ASKED_FOR_A_PROOF",
    "known_class(base) not in _ASKED_FOR_A_PROOF",
)
open(f, "w").write(s)
