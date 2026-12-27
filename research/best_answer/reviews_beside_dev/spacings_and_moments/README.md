# Fits by spacings and by moments: what they say is proven

Trials beside the product of spacings and the moment equations worked out again in 40 to 80 digits (mpmath). Seeds are fixed.
Run each with `PYTHONPATH` set to the tree to test; `inf2.py` and `own.py` need `high.py` beside them.

- `sp.py PART OF`: 1,400 one-sample fits by spacings; is every "verified" within 1e-6 of the best?
- `spd.py`, `slow.py`: the answers and the times of the same fits, to compare two trees.
- `own2.py N`, `wown.py N`: regressions, and the same models with one number moved.
- `inf.py`, `inf2.py`: data where the product of spacings over the coefficients too has no best answer.
- `own21.py`: a user's own laws, aliased covariates, few units, times.
- `units.py`, `near.py`: what the other measures say of a best answer, in units from 1e-300 to 1e300 and on ages a few last places apart.
- `notes.py`, `bj.py OUT`: what the release notes claim, for two trees.
- `mu.py`, `se.py OUT`: fits by moments in many units beside the moments in 60 digits, and whether there is an answer, for two trees.
