# Two causes in windows: claims against a likelihood and a search of their own

Seeds are fixed (41000 + the sample's number). `PYTHONPATH` is the version to
be tried; run in this folder.

- `claims.py FROM TO > o.FROM`: small samples; what is claimed (a best answer
  exists, none does, this fit is it), and the highest found with slopes held
  between 1/10 and 10, 1/40 and 40, 1/160 and 160.
- `sum.py`, `last_look.py`: the claims counted, and any contradiction.
- `strict.py`: where none is claimed, the limit itself and what is left to it.
- `small.py`: fits with a shape below 0.01, whose likelihood the model gives
  too low, by adaptive quadrature.
- `silent.py`: fits called "not proven" at a law that has run off.
- `f1.py`, `note1.py`, `f4.py`, `f5.py`: the wrong likelihood at a shape near
  0: the least example, how often on random samples, and samples with two
  windows for each cause. `f2.py`: the likelihood of the silent run-off as the
  shape grows. `time3.py`: how long `maximum_check()` takes.
- `again.py PART OF`: `maximum_check()` of the samples of `claims.py` (its
  outputs `o.*`) at another version: which proofs are lost.
