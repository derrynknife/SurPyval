# A second look at the free baselines

`own.py` is the hazards likelihood written from its definition, with a search and
a 50-digit check; `gen.py` draws the samples. The others take a seed (or a
label, `times.py`) and run in about a minute. `several_causes_any_baseline.py`
is one sample whose verified fit is 2.25 below another baseline's.

`exact_ties.py SEED`: the bound on the trapezoid rule, and the code's value and
slope against the sum over subsets in 150 digits.

`exact_ties_own_bound.py SEED`: the bound that the code works out for the slope
with exact ties, with few points and a short range, against that slope.
