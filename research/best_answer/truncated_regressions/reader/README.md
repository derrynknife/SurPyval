# Reading the ceiling over a cell (truncated regressions, Part 1)

Checks of `surpyval/utils/covering_laws.py` against Lemmas 1 to 13. They ask
whether the code does what the lemmas say; they prove nothing. Seeds are fixed.

- `each_ceiling.py LAW FIRST LAST`: each kind of row by itself (137 kinds),
  its planes against its log-likelihood in 40 digits, written from the
  definition. LAW is logit, cloglog or probit.
- `exponential.py`: the same with `b` held at 0 (71 kinds).
- `normal_law_approximations.py`: by how much the hazard's series and the
  quadrature of the means differ from 60 digits.
