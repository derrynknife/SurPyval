# Late entry far out

Seeds are fixed. Run each with `PYTHONPATH` set to the tree to test.

- `lim.py`: a LogNormalAFT whose likelihood climbs to a Pareto's from the entry on, in 60 digits.
- `val.py OUT N`, `val2.py OUT N`, `vc.py`: likelihoods and slopes at random parameters, ordinary and far out, for two trees; `ex.py` puts those that differ beside 200 digits. They read and write in a folder `rest`.
- `gz.py OUT N`: Gompertz fits to truncated data, for two trees.
- `nar.py OUT PART OF` (with SEEDS, FAMS and FNS in the environment), `see.py KEY`, `widec.py OLD NEW`: every kind of row in every kind of window, one line for each fit; one of them alone; two trees side by side.
- `gw.py`, `sw.py`: weighted Gompertz fits with late entry, their likelihood and their covariance worked out again.
- `walk.py`: the walk along a baseline parameter on profiles whose answer is known.
- `back.py`: the same walk from a start on the level, with a peak on the way back.
- `slow_ph.py`: a WeibullPH run-off that takes far longer since the likelihood is right far out.
- `cut.py`: a rate added up over a window beside its known sum, with rounding laid on the rate.
- `zero.py`, `zi.py`, `inside.py`, `right.py`: windows from age 0, windows in which the support begins or ends, beside known sums; `sibling.patch`: a rule for rounding that asks the other half too.
