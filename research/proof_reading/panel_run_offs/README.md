# Fits that run off to a limit (#2379, #2383): scripts of a second reader

Read at 21b3fff58 and e9f243d50, beside 7ae6e0bba and dev.

- `rates.py`, `rates2.py`, `law.py`, `cr.py` `OUT.json SEED FROM TO`, and
  `cmp.py OLD NEW`: panel fits with constant rates, with laws, and competing
  risks in windows, on two trees. `ratesx.py`, `rates2x.py`: some samples alone.
- `told.py`: fits told that all rates rise, against a search of other rates.
- `peak.py`: two of these by the matrix exponential written out.
- `entry.py`: a law that runs off, on the forward clock, for units that come to
  the state later.

At 964ebc755: `told2.py` (every fit called "no finite maximum" by `rates.py` and `rates2.py`, searched from 25 other starts), `regp.py` (regressions), `reg18.py x 18 19` (its one new label), `bigp.py` (300 to 3,000 units).

At 55ef81cdc (competing causes): `first.py <out.json> <from> <to> <1: search too>`, causes found mostly in the first window; a fit told to have run off is searched from six other starts. `early_stop.diff`: the extra searches of `settled` given up where their first phase is not ahead.
- `truth.py <fits.json> <fits.json>`: the likelihood of the forward-clock fits of `law.py` at their laws, by an integral of its own.
- `grids.py <out.json>`: 400 grids of drawn laws, the same at ecaf0b319 as at 244262174.
