# Reading of the growth proofs (claude/proof-growth at 103730d6)

Run from the root of a checkout, with it and this folder on PYTHONPATH.

- `common.py`: likelihoods and samples of my own.
- `cl.py`: must-fix 1, the change point proof that proves a fit with 0.7 of its log-likelihood taken off.
- `ref.py`: must-fix 2, counts that InflectionS refuses though a curve beats every limit (40 digits, needs mpmath).
- `cr.py`: CrowAMSAADiscrete fits with a chance of failure above 1 (on dev too).
- `infl.py KIND SEED SECONDS`, `direct.py KIND SEED SECONDS`: InflectionS fits and proofs against a search. KIND: one, counts, mixed.
- `ceil.py`: every ceiling of the InflectionS cover against points under it. ("STEEP ... inf" is an overflow of common.py.)
- `mse.py`: the closest curve. `change.py GO|CL SEED SECONDS`: change points. `stage.py`: by stage.
  ("CROW BEATEN ... inf" are the fits of `cr.py`.)
- `cmp.py OUT.pkl` on each checkout, then `cmp2.py DEV.pkl BRANCH.pkl`: estimates, warnings and time against dev.
