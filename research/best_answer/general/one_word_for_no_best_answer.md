# One word for "no best answer" by spacings (for after 0.37)

A fit by spacings that is proven to have no best answer warns, and has
`maximum_exists` False. Its `maximum` is "no finite maximum" in a window and
"not applicable" without one. The draft on this branch gives it the first word
in both. It is one condition in `fitters/mps.py`, for a fit that a user asked
for only, so that the refits of a bootstrap are counted as before.

## What changes with the label

Compared before and after on three Weibulls without a window. The parameters
and the values of the bootstrap bounds are the same.

1. `diagnose()` refuses the fit ("needs a fit with a finite maximum"); it gives
   a table now.
2. `cb`, `param_cb` and `bootstrap` warn that the product of spacings has no
   finite maximum, in the place of the count of refits that were left out. To
   keep the count, say both.
3. The printout has a line "Maximum : none finite".
4. `solution` says "no finite maximum" where it said "there is no best answer",
   and `solution.compare()` refuses with other words.
5. The saved model has the new word.

A fit in a window does all of this already.

## Still to do

- An offset with a tied first failure has `maximum_exists` False by a rule that
  the fit itself does not ask (`_no_best` is asked without an offset only). Its
  label stays "not applicable" with the draft.
- The other families, and offsets proven to have no best one, are not compared.
- No test and no release note is written.

# Likelihood-ratio bounds of a GumbelLEV in a window

5 to 12 s where 0.36 took 2 to 3, with the same bounds. One sample was
profiled: ages 364, 496 and 614, the last two still running, `tl=326.5`. Where
the window has next to no chance the likelihood is taken row by row
(`_since_entry.py`, for #2367 and #2388): 4,480 of 10,789 points, about 2 ms
each, where a point took 0.3 ms. About half of the time is autograd's wrapping
of numpy, though only values are asked for. A version of that path without
autograd would have to reach `distributions/_stable.py` and the formulas of the
families.

# Beside a release

`beside_a_release/run.py SHARD OF FILE` fits 2,798 samples with the version on
the path and writes what each fit says; `run_more.py` has 162 more. Name the
files `full_msays_0`, `full_v036_0` (and `ext_...` for the second), then
`RESULTS=folder python compare.py [words of a heading] [how many]` lists what
differs; `F=ext` takes the second set. Two shards of each version side by side
take about an hour. The seeds are fixed in `data_of`.
