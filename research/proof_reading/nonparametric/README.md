# Trials of the Turnbull and panel-count proofs

They ask whether the code does what the theorems say; they prove nothing.

- `tb.py SEED COUNT`: ceilings and existence of small truncated samples.
- `pan.py SEED COUNT`: panel mean functions and regressions.
- `pub.py FILE`: public Turnbull fits, to compare two versions.
- `both.py`: what fits with windows closed on both sides say.

Against `docs/proofs/nonparametric.rst` (f944a16e):

- `verdicts_by_brute_force.py SEED`: `npmle_existence` against Theorems 9, 10
  and 11, with every closed set enumerated.
- `two_lifetimes_every_cell.py`, `competing_risks_every_cell.py`: Theorem 3's
  ceiling over every cell there is, not only those that the search kept.
- `level_run_off.py`: `_panel_proof.has_maximum` says False on data with best
  answers (a level run-off, and no events).

Theorems 29 to 31 (a ceiling for a few windows):

- `window_boxes.py SEED N`: each ceiling against masses drawn in its box, in 40
  digits; with an end of the box moved, to see that the check bites; the search
  against other starts.
- `window_none.py SEED N`: data known to have no best answer are never said to have
  one.
- `window_weights.py`: the gap and `by` of `maximum_check()` with weights.
