# Units found failed long after a late entry, in fits of competing causes

Read at 6aa2793f3, above 5653037db. `PYTHONPATH=<checkout>`; mpmath's path is the first argument where one is needed.

- `one.py <mpmath> <seed> <count> o_<k>.json`, then `ones.py`: one late row, value and slopes, against 60 digits; six laws.
- `fits.py <out.json> <from> <to>`: whole fits, with covariates and without, every third with a unit that entered at 30 to 200. `prof.py <number>`: the searches of one of them.
- `ridge_far.diff`: the stop along a ridge asked also where rows are far out.
- `bay.py`, `bay2.py`, `row42.py`, `bq.py`: the Bayesian likelihood beside the other; `bq.py` is a single row that it has wrong, on dev too.
