# The bounds of a model with an offset, beside a likelihood written apart

Run from the folder above a folder `ob` that holds these scripts.

- `run.py OUT FROM TO`: every bound of random Weibull, LogNormal and LogLogistic fits with an offset
  (exact, censored, interval and left-censored rows, weights, units from 1e-5 to 1e6).
- `cmp.py`: `ob/ob.jl` beside `ob/rsb.jl`, end by end.
- `ref.py`, `judge.py FILE FROM TO`: the deviance at each finite end from a likelihood written here. A fit with
  no finite maximum shows one and the same small number at all its ends: the likelihood of its limit less
  that of the fit. A region that reaches the first failure (the package warns) reads as "OFF".
- `one.py J KEY...`, `refuse.py J KEY ...`, `spend.py FROM TO`: the time of one bound on a fresh fit, of the
  proof before it leaves a bound to the searches, and of the proof alone.
- `sample_291.py`: an upper bound of a median that is short, with no warning: -11.2147 (units of 1e-5),
  where the deviance is 3.6822 and the critical value 3.8415; the end is near -11.182.
- `sample_291_units.py`: the same bound with the ages in other units; it is right where they are near 10.
- `best.py FROM TO`: how near its best the free number of each cell of a proof is.
