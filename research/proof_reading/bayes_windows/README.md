# Bayesian fits of competing causes with windows (#2424)

Read at 523abafcf. `PYTHONPATH=<checkout>`.

- `win.py <seed> <count> w_<bl or dv>_<k>.json` for the branch and dev, then `wins.py` and `split.py`: single windows against an integral of its own. `one18.py <mpmath>`: the largest differences in 40 digits (the largest of all is a fault of `win.py`).
- `bfit.py <out.json> <from> <to>`: whole Bayesian fits; every third with a unit found late, beside a cause that comes long before.
- `agree.py plain` and `agree.py small`: the Bayesian and the other likelihood row by row, on this branch merged with claude/competing-risks-late-window f1eff4ed3; `small` for shapes 0.001 to 0.1.
- `two.py`: late windows that the likelihood fits give no chance at all (-inf) where it is about e^-14, on dev too; and the shape below which the Bayesian rows are off.
