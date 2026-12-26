# Fits that run off to a limit (#2379, #2383): scripts of a second reader

Read at 21b3fff58 and e9f243d50, beside 7ae6e0bba and dev.

- `rates.py`, `rates2.py`, `law.py`, `cr.py` `OUT.json SEED FROM TO`, and
  `cmp.py OLD NEW`: panel fits with constant rates, with laws, and competing
  risks in windows, on two trees. `ratesx.py`, `rates2x.py`: some samples alone.
- `told.py`: fits told that all rates rise, against a search of other rates.
- `peak.py`: two of these by the matrix exponential written out.
- `entry.py`: a law that runs off, on the forward clock, for units that come to
  the state later.
