# On which side does a refusal err?

A fit is refused where the data are proven to leave no best answer. The proof
ends in a comparison of two numbers, and each is rounded. The refusal may only
be given where the number is past the edge by more than its rounding: a sample
a hair on the other side has a best answer.

These scripts put a sample on each side of an edge, work out the sign exactly
or to 50 digits, and print what the fit says. They look only at the last
comparison. They are no evidence for any theorem.

| Script | What it asks |
|---|---|
| `one_sample_first_look.py` | nearly equal ages, inspected units, counts |
| `shares_counts_inverse_gaussian.py` | limited share, NegativeBinomial, InverseGaussian |
| `held_and_birnbaum_saunders.py` | a position or a lam held; BirnbaumSaunders |
| `jelinski_moranda.py` | whether N has a best value, against fractions |
| `copulas_near_the_line.py` | rows near, not on, perfect dependence |
| `birnbaum_saunders_inspected.py` | inspected units: does any member beat the limit of a refusal? |
| `offsets.py` | an offset: ages a hair skewed either way, and one failure in three at the first age |
| `one_step_with_units_before.py` | limited share, units running before the first failures |
| `inverse_gaussian_last_digits.py` | the 80 numbers next to the InverseGaussian's edge |
| `two_states.py` | two states left for each other: shares that add to 1, and to less |

What was refused, or said to have no maximum, though it has one:

- NegativeBinomial: counts 1, 2, 3 seen 2002002, 2000, 2000001 times (they count
  from 1, as the package does: 0, 1, 2 in the usual form).
- InverseGaussian: failures 1, 2, 3 and 5 units running at 4.727007541270556;
  with lam = 1 held, failures 1, 2 and 5 running at 0.8774186303187854.
- BirnbaumSaunders: failures 1, 2, 3 and 5 running at 10.493819870378502.
- Exponential and Rayleigh with a limited share: ages 1, 1, 2, 2, failed by and
  running in turn, 10000000, 10000001, 10000001, 10000002 of each.
- Weibull, inspected: failed by 1 and 16(1 + 2^-42), running at 2 and 8.
- Normal with mu = 1 held: failed by 2 and 8 + 2^-38, running at 4 and 6.
- Jelinski-Moranda: the last digits of the two sums that are compared.
- Clayton and Frank, margins held: one row of eight off the line by 3e-7.

The mend is one: refuse only past the edge by more than the rounding, decide
whole numbers and given ages in fractions, and between the two say that it is
not known.
