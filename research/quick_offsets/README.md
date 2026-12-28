# Likelihood-ratio bounds of offsets, shares, zeros and mixtures

- `models.py`: 22 samples with the likelihood written out by scipy; `cases.py`:
  74 bounds asked of them.
- `today.py OUT [MODEL..]`: each bound by the version on `PYTHONPATH`, with its
  time, its likelihood calls and its warnings.
- `right.py OUT [MODEL..]`: the same ends by an independent search over the
  region that holds the fit.
- `tab.py OUT..`: a table beside today's answers (`t.A`, `t.B`).
- `sweep.py FIRST LAST OUT`, `sweepd.py OUT..`: random models with an offset, the
  quick way beside the shared search.
