# A version beside the last release

Random fits, each made with two versions, to find what the newer one does
worse: a model that is an error now, a lower likelihood, a warning that is
gone, a fit that takes much longer.

- `data.py`: the calls, by a seed alone (numpy only): `one` a one-sample fit of
  any family, by any method, with any option, rows, window and weights; `reg` a
  regression.
- `run.py one|reg FIRST LAST OUT`: makes the fits with the version on
  `PYTHONPATH` and writes a line for each. `ASK=MLE` or `ASK=others` makes only
  the fits by maximum likelihood, or only those by the other methods.
- `cmp.py RELEASE.. -- NEW..`: compares the files of the two versions. `SHOW=n`
  lists more of each kind.

        git archive v0.36 surpyval | tar x -C old     # and the new one in new
        OMP_NUM_THREADS=1 PYTHONPATH=old python run.py one 0 500 one.old.0
        OMP_NUM_THREADS=1 PYTHONPATH=new python run.py one 0 500 one.new.0
        python cmp.py one.old.? -- one.new.?

A file's name up to its first dot says what is in it (`one`, `reg`). A fit that
takes more than 90 seconds is ended.

- `bounds.py FIRST LAST OUT`: for the fits by maximum likelihood, the standard
  errors, the Wald and likelihood-ratio bounds and what else a model answers
  (covariance, mean, survival, AIC and BIC). `bounds.py cmp RELEASE.. -- NEW..`
  lists what raises now, is missing now, takes much longer, or differs by more
  than 1% at the same estimates.
- `look.py SEED..`: one call, its fit and what it says.
- `inspected_gompertz.py FIRST LAST`: Gompertz fits of units inspected once, with
  counts, `lfp` and `zi`; prints a line for each.

`ONLY=Gompertz` makes `run.py` fit one family only.
