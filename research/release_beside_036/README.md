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

Unequal weights, start-stop rows and options away from their defaults, which the
fits above seldom have, are in `gaps.py run AREA FIRST LAST OUT` (the areas
`one_w`, `one_opt`, `one_ss`, `reg_w`, `reg_opt`, `reg_ss` and `tvc`); its answers
go in the folders `old` and `new`, which `diff.py [AREA..]` compares. (The
first run was 1200, 1500, 500, 1200, 1500, 800 and 1000 fits, in that order.)
`gaps.py show AREA SEED` prints one call.

        mkdir old new; export OMP_NUM_THREADS=1    # old036 and new036: the sources
        PYTHONPATH=old036 python gaps.py run one_w 0 50 old/one_w.0
        PYTHONPATH=new036 python gaps.py run one_w 0 50 new/one_w.0
        SHOW=20 python diff.py

## Defaults that have changed since 0.36

Both versions have to be asked the same question, so 0.36's defaults are passed:

- `heuristic="Nelson-Aalen"` to every fit by probability plotting (`how="MPP"`),
  whose default is now `"Fleming-Harrington"`. `data.py` and `gaps.py` pass it,
  where the call does not name another.
- `how="Nelson-Aalen"` to `CompetingRisks` (the non-parametric one), whose
  default is now `"Kaplan-Meier"`. No script here fits one: pass it by hand in
  any call that is added.

## To run it against a tree

From this folder, with `TREE` a checkout of the version to look at:

        mkdir -p old036 new036 old new
        git archive v0.36 surpyval | tar x -C old036
        git -C TREE archive HEAD surpyval | tar x -C new036
        export OMP_NUM_THREADS=1
        for a in one_w:1200 one_opt:1500 one_ss:500 reg_w:1200 reg_opt:1500 reg_ss:800 tvc:1000; do
          for v in old new; do
            PYTHONPATH=${v}036 python gaps.py run ${a%:*} 0 ${a#*:} $v/${a%:*}.0
          done
        done
        SHOW=20 python diff.py

The first line that `gaps.py run` prints is the file of the version it uses:
look that it is the one meant. A fit is ended after 90 s, an answer after 60 s.
Split `0 1200` into parts, each to a file of its own (`old/one_w.0`,
`old/one_w.300`), to run several at once. The answers of an earlier run, made
before the defaults were passed, do not serve: make both sides anew.
