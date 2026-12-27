Fits of a branch beside those of dev, for a review before a merge. Each `*.py out.jsonl
part parts` is run once with each version on `PYTHONPATH`; then `cmpj.py`, `cmo.py` or
`ecmp.py` with the two prefixes.

- Frailty of lives: `fr`, `ps`, `big` (time), `more` (standard errors, bounds, saving),
  `efr`, `efr2` (data at the edges).
- Recurrent frailty: `odd`, `endr` (events at the end of the watch).
- Repair: `rep`, `erep` (edges), `eqg` (equal gaps), `prof` and `sweep` (the profile over q).

Recurrent events with every event at the end of its cluster's watch (Theorem
20 of `docs/proofs/recurrent_frailty.rst`):

- `t20.py`: the least sum `T` in fractions, vertex by vertex, against the
  code's range for it; and a search of the likelihood where the code says that
  no point reaches the limit.
- `peaks.py`, `prof_theta.py`, `slope0.py`: the profile in the variance, to see
  whether a refused sample has an ordinary peak.
- `endn.py`: 48 samples of six kinds, by model and frailty, for a comparison of
  two versions.
- `noT20.py`: the tests with the theorem's code taken out.
- `guide_blocks.py ROOT PATTERN PAGE`: runs a page's code blocks and lists
  those that raise.
- `mc.py`, `mc2.py`, `eq.py`, `tim.py`: the check on request by the number of
  clusters, events at the end of all that was watched, and the time of a fit.
- `cv2.py`: which competing risks models warn at a covariance.
- `law/`: a user's own law that is a changed copy of one of the package's.

`late/`: frailty fits where every group entered late (#2362). `prof.py` is the
exact profile in the rate for large groups that are alike, `off.py` and
`cmp.py` compare two versions, `hold.py` looks for a rise with the hazards held
higher, `boot.py` and `later.py` the bounds afterwards.
`or21.py` holds the answer from the data (Theorem 21 of the frailty page) to
its definition; `e2e.py` looks for better points; `s48.py` has two peaks.

`share/`: fits with a limited share, rows x windows x weights; `step.py` is the best
share that fails strictly between two ages, by trying (a law split at an age is not in it).
`parts/`: what a model made of parts says where a part was fitted by spacings.

`starts/`: where a one-sample fit that is solved directly is the start of another fit.
`tr.py` is a pytest plugin that writes the callers; `bit.py` and `rn.py` run with two
versions, `cmp.py` compares them to the bit; `leak.py` looks for a leak of the context.

`weibull_regressions/`: the regressions solved directly. `sol.py FIRST LAST` holds the
solver to the likelihood in 60 digits, `wm.py` and `wc.py` whole fits of two versions,
`meth.py` what is asked of a model.
