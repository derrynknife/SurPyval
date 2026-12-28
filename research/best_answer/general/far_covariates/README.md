# Bounds with covariates near 30, 300 and -300 (#2532)

`sweep.py` fits 13 regressions and four frailty fitters, 24 samples each, with
the covariates as given and with the middle taken off, and asks for the Wald
and likelihood-ratio bounds of the coefficients and of the survival at the
median age. `new.jsonl.gz` is of `claude/far-covariate-bounds` d71e93055 and
`old.jsonl.gz` of 0.36. `profiles.py` has the profiles worked out apart. The
scripts have the paths of the folder that they were run in.

The two ways are one model only where the family is closed under a factor on
its hazard, its odds or its time. An additive hazard is not: its rate at a
covariate of 0 has to be above 0.
