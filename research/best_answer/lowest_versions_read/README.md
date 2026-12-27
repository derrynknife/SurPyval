Text columns in formulas on pandas 2 and 3, and the lowest versions (#2445,
#2446).

- `python t.py out.json` builds the design matrix of 439 terms with one
  version of SurPyval and pandas. Run it in one environment per version, as
  `new_lo.json`, `new_p23.json`, `new_p3.json` (the change) and
  `dev_p23.json`, `dev_p3.json` (before it).
- `python c.py` compares the five.
- `python save.py save FILE` and `python save.py read FILE` save fitted models
  on one version and predict from them on another.
