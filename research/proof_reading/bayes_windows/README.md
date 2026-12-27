# Bayesian fits of competing causes with windows (#2424)

Read at 523abafcf. `PYTHONPATH=<checkout>`.

- `win.py <seed> <count> w_<bl or dv>_<k>.json` for the branch and dev, then `wins.py` and `split.py`: single windows against an integral of its own. `one18.py <mpmath>`: the largest differences in 40 digits (the largest of all is a fault of `win.py`).
- `bfit.py <out.json> <from> <to>`: whole Bayesian fits; every third with a unit found late, beside a cause that comes long before.
