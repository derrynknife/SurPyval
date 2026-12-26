# Additive hazards with late entry: scripts of a second reader

Read at 928af63aa. Run from this folder with that tree on the path.

- `mine.py`: the model written afresh, random data of eleven kinds, members.
- `ends.py SEED N`: each bound by itself (far up, falling far down, next to 0,
  one range of shapes with its multipliers) against members of its region.
- `whole.py SEED FROM TO OUT.json`, `sumw.py`: whole fits against a search.
- `says.py`: what is said where the limit at the shape 0 is above every member.
- `small.py`, `prec.py`: small examples, and `mine.py` in 60 digits (the
  argument is a folder that has mpmath).
