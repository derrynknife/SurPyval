# Additive hazards with late entry: scripts of a second reader

Read at 928af63aa. Run from this folder with that tree on the path.

- `mine.py`: the model written afresh, random data of eleven kinds, members.
- `ends.py SEED N`: each bound by itself (far up, falling far down, next to 0,
  one range of shapes with its multipliers) against members of its region.
- `whole.py SEED FROM TO OUT.json`, `sumw.py`: whole fits against a search.
- `says.py`: what is said where the limit at the shape 0 is above every member.
- `small.py`, `prec.py`: small examples, and `mine.py` in 60 digits (the
  argument is a folder that has mpmath).

The fit that looks at other shapes and `maximum_check()`, at cea21c437:

- `pairs.py SEED FROM TO OUT.json`, `cmpq.py`: fits on two trees.
- `moved.py SEED FROM TO`: what the fits say, by `mine.py`'s likelihood.
- `none.py OUT.json`: data with no best fit, a user's class, larger samples.
- `user.py`, `cent.py`: a user's class, the example of #2369 and its variants
  (a covariate twice, one held at 0, centred), times on larger samples.
- `worst.py`: one failure among many running, the time of `maximum_check()`.
- `held.py OUT.json FROM`: parameters held, on two trees; `start.py`,
  `start2.py`: where the start of a Weibull is refused (at 0d23cb541).
- `own_class.py new.json all LAW...` (`ours` for another tree),
  `own_class_sum.py`, `own_class_time.py`: data that a theorem about ours
  refuses, by our classes and by a user's (at f9f9ffb0a).
