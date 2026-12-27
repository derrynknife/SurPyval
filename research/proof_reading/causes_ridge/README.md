# Causes with very flat laws: does the stop along a ridge end a settled fit?

Read at d47960b9f (`parametric/_interval_likelihood.py`), beside ac17508d8 and dev. `PYTHONPATH=<checkout>`.

- `peaks.py <from> <to> <out.json>`: made data of two flat causes (shapes 0.001 to 0.16, 10 to 30,000 units), fitted with the stop and without the two rules on long steps. `large.py`: the same with 10,000 to 1,000,000 units.
- `mended.py`: with a copy of the module, `il_mend.py`, in which `unsettled.append(last)` is under `if last > RIDGE_STEP:`.
- `trace.py <seeds>`: every step of Newton's method, with a copy of the module that prints them, `il_traced.py`.

Seeds 0 and 101 of `peaks.py` and seed 0 of `large.py` are settled peaks (steps of 1e-10) called "unverified" at d47960b9f.
