# The Uniform's exact ends (#2523)

Run with `PYTHONPATH` at the version read. Seeds are fixed in each script.

- `uni.py PART SECONDS`: random data (weights, ends held, limited share, late
  entry, windows that end) beside a likelihood and grids of the script's own.
- `round.py`: how often the share falls to nothing by rounding where windows
  end; `one.py`, `c383.py`: single sets of that kind.
- `opt.py`: options, edges, bounds, saving, a user's own subclass.
- `lr.py`, `lrs.py`: likelihood-ratio bounds with a limited share.

At f0c5e1701 the proof holds; the share with windows that end is wrong by
rounding in some sets.

At 561d51319 that is cured. `save.py w|r FILE` writes and reads models.
