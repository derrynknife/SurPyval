# Pairs in windows that hold next to nothing (#2408)

Read at 3698b6acc. `PYTHONPATH=<checkout>`; mpmath's path is the first argument where one is needed.

- `rows.py <mpmath> <seed> <count> a_<k>.json`, `rowss.py a`: single rows against the CDF in 800 digits. `again.py a a_dv.json` with another checkout, then `cmpa.py a a_dv.json`. `rowsl.py`: with offsets and a share that never fails.
- `cfit.py <out.json> <from> <to>`, `cfs.py`: whole fits, odd numbers with pairs seen only late. `total.py <mpmath> 119,95`: their log-likelihoods in 800 digits.
- At 92aa4d839 (#2429) `again.py` finds every one of the 2,800 rows right; the one that `rows.py` has otherwise (Joe, 4.18) is wrong in `rows.py`: `joe.py` gives it in closed form.
- `order.py <out.json> 0 3000` on three trees, then `orders.py`: what is said and proven of the maximum of small samples, beside the likelihood on a grid (#2429 at 967bf3e17). Some of its likelihoods are above 1: see the next line.
- `left35.py`, `left1.py`: a life known only to have failed by an age, that entered late, is counted by a copula from birth and not from its entry (0.35 and 0.36 too where they run).
- At d1bb3d98e (#2437): `rows2.py <mpmath> <seed> <count> z_<k>.json`, single rows with a censored life read inside its window; `both.py`, `both2.py`, `off.py`, whole fits with such lives written as censored and as intervals; `three.py <mpmath>`, three series against sums over the box. `regression_test.diff` corrects the reference of test_copula_regression.py.
