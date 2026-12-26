# Is a peak still a peak, and a run-off none?

- `peaks.py FROM TO`: samples with a peak (large coefficients, odd units, many rows, a covariate that hardly varies, strong penalties ...), with six penalties each. `cmp.py` compares two branches.
- `runoff.py FROM TO`: small samples of whole numbers, with a linear programme that tells whether Cox's likelihood runs off. `ocmp.py` compares branches and processors.
- `press.py`: covariates that are nearly the same, and rare events.
