# Reading the proofs for counts and discrete lives

Read at `6589835e` of `claude/proof-counts`, against `36012d42`.

- `findings.py`: the cases found, one short example each.
- `gen.py`: the random samples, by seed. `ref.py`: likelihoods written apart
  from the package, and a search from many starts.
- `run.py`, `check.py`, `sumup.py`: the same fits before and after, held to
  that search.
- `direct.py`: each proof at the best point found, and at points 3e-6 to 1
  below it in log-likelihood.
- `rnd.py`: the rounding allowed for, against 50 digits.
- `tail2.py`, `tail4.py`: `Discretize` against the interval fit of its family,
  with a few early counts.

`gen.py` leaves the seeds as they were first set. The scripts are as they were
run, and not tidied.

Second reading, at `7f5ee225`:

- `pt.py`: `PromotionTime` against a likelihood and a search of its own.
  `slope.py`: the sign of the slope that decides it, against 60 digits.
- `few.py`: fits with one or two different failures, which a count refused.
- `three.py`, `z3.py`: three stages of a Hypoexponential, without zeros and
  with them.
- `ends.py`: the methods of a Geometric at `p = 1` and a Poisson at `mu = 0`.
- `w0.py`: a failure with a weight of 0.
