Trials of a reader of Theorems 16 to 19 of `docs/proofs/counts.rst` (the
NegativeBinomial of counts in windows). They look for errors and prove nothing.
Run with the package and this folder on `PYTHONPATH`; the first argument is the
part (0 to 3), which sets the seed.

- `ref.py`: the log-likelihood by exact sums at many digits.
- `log_likelihood.py`, `tail_sums.py`: the code's values against it, and whether
  the rounding allowed for is enough.
- `ceilings.py`: each ceiling by itself against members inside its box.
- `fits.py part size out.json`: whole fits; run on two trees (`h*.json`, `d*.json`),
  then `compare_fits.py` and `no_maximum_or_not.py`.
