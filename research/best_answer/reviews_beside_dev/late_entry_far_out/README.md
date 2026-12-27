# Late entry far out

Seeds are fixed. Run each with `PYTHONPATH` set to the tree to test.

- `lim.py`: a LogNormalAFT whose likelihood climbs to a Pareto's from the entry on, in 60 digits.
- `val.py OUT N`, `val2.py OUT N`, `vc.py`: likelihoods and slopes at random parameters, ordinary and far out, for two trees; `ex.py` puts those that differ beside 200 digits. They read and write in a folder `rest`.
- `gz.py OUT N`: Gompertz fits to truncated data, for two trees.
