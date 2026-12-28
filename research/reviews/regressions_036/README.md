# The regressions of 0.36

`fits`, `gompertz` and `answers` are what 0.36 (`v0.36`, 7ee310619) gives for
the cases of `two_versions_regressions.py`, so that only the new tree has to be
run. From the root of the checkout to look at:

    bash PATH/research/reviews/two_versions_regressions.sh OUT

It runs four processes (`PROCESSES=`), goes on where it was if it is
interrupted, and writes `OUT/fits.txt`, `OUT/gompertz.txt` and
`OUT/answers.txt`. The cases are regressions alone: no `CompetingRisks` and no
other call whose default has changed since 0.36 (`how`, `heuristic`) is in them.

What to look at first: "RAISES, not a proven refusal", "LOWER likelihood" and
"WARNING LOST" should be empty or explained; "HIGHER likelihood" and "REFUSED,
proven" are expected; "ANSWER IS ANOTHER" lists the bounds that moved. Times are only comparable
on a machine doing nothing else.

Known and left for after 0.37:

- Case `AFT-any-2` of `research/quick_bounds/regression_bounds.py` (an AFT of
  a Logistic, 10 left-censored rows in windows, 99%): the lower end of
  `coef_2` is given as -18.91, with nothing said, and is -inf: the profile
  levels off at 0.957 of the critical value (600 digits). 0.36 said -inf, with
  a warning.
- `PromotionTimeCure(Weibull)` whose theta ran off: `rmst_cb(method="lr")` does
  not end within minutes, in 0.36 either.
- Bounds of functions (survival, quantiles) of a cure fit without a finite
  maximum can be short by some hundredths of their distance from the estimate.
