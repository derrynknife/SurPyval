# Pairs in windows that hold next to nothing (#2408)

Read at 3698b6acc. `PYTHONPATH=<checkout>`; mpmath's path is the first argument where one is needed.

- `rows.py <mpmath> <seed> <count> a_<k>.json`, `rowss.py a`: single rows against the CDF in 800 digits. `again.py a a_dv.json` with another checkout, then `cmpa.py a a_dv.json`. `rowsl.py`: with offsets and a share that never fails.
- `cfit.py <out.json> <from> <to>`, `cfs.py`: whole fits, odd numbers with pairs seen only late. `total.py <mpmath> 119,95`: their log-likelihoods in 800 digits.
- At 92aa4d839 (#2429) `again.py` finds every one of the 2,800 rows right; the one that `rows.py` has otherwise (Joe, 4.18) is wrong in `rows.py`: `joe.py` gives it in closed form.
