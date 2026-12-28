# Functions worked out value by value for a few rows: the same bits?

Each script is run from a checkout with `PYTHONPATH=.` and writes a file; the
files of two checkouts are then compared.

- `bits.py out`: 26,965 results of the incomplete beta's fraction, Temme's
  expansion, the deviance and the laws that use them, sizes on both sides of 16
  and 64; `bcmp.py old new` compares, to the last bit, shape and type.
- `strd.py out`, `strdc.py old new`: arrays taken in steps, backwards, turned,
  broadcast, in single precision.
- `lg.py out`: `log_gamma_ratio` with slopes, second and third slopes, and the
  laws that use it; `bcmp.py` compares.
- `spd.py out`: times at 1 to 100,000 rows.
- `alias.py`: a shape given as a 0-d array and changed in place between two calls.
