# The best limit of a Weibull regression's likelihood, by computer

Working notes to Theorem 18 of `docs/proofs/truncated_regressions.rst`. Nothing here is a proof that has been read.

## What a fit would do with it

`L*` is the best of the limits. A fit below it is not the best answer. A fit above it shows that there is a best answer, and not that the fit is it.
A climb gives only a value that `L*` is at least. That is enough to say "this fit is not the best". To say "there is none" two things more are needed:
`L*` itself, and a ceiling over the members that is not above it (Theorem 5).

## Only the corners need a look

The argument is Lemma 21 of the page.
If a second way has more inequalities as equalities than a first, and agrees with it elsewhere, the first way's limit is a limit of the second's: run further along.
So the best limit is on the ways to which no equality can be added:

- rare ways: the rays of the cone. With `p` coefficients (the constant is one) each has `p - 1` independent rows with `x'kappa = 0`; with one covariate, all but the largest or all but the smallest;
- flat ways: the corners of the polyhedron of `theta`, `p` equalities each;
- steep ways: the corners of the polyhedron of rules `gamma`, `p` equalities each.

Count only the rows whose sign matters. A unit watched from the start, found failed, in a window with an end asks nothing of a flat way.
On random data (`corners.py`, seeds 21 to 23) the best corner was the best way in all 537 comparisons for the rare ways, 404 of 405 for the flat and all 672 for the
steep. In the one left, seed 21, draw 288, the climb had stopped short: with 60 starts and not 5 the corner gives the same, -12.865478719.

## Computing the list

Merge rows with the same covariates and ends first. Try every choice of `p` rows (`p - 1` for a ray, both signs), solve, keep what satisfies every inequality. One thread, steep ways, a rule that exists:

| covariates | different rows | choices | seconds | corners |
|---|---|---|---|---|
| 1 | 100 | 4,950 | < 0.01 | 3 to 5 |
| 2 | 30 | 4,060 | < 0.01 | 8 to 12 |
| 2 | 100 | 161,700 | 0.2 | 8 to 14 |
| 3 | 30 | 27,405 | 0.02 | 24 to 38 |
| 3 | 100 | 3,921,225 | 4.7 | 33 to 51 |

(`cost.py`; three random sets each.) Beyond that a corner is better walked to from a corner than sought among all choices. Whether there is any way of a kind is one linear programme.

## How high each is

- Steep: concave in `k`, one climb. Flat: concave unless a late unit's window ends. Rare: the shape is free as well, and there can be more than one peak: several starts.
- So `L*` is found for sure for the first, and for the second where it is concave. For the rest it is what the climbs find, a value from below.
- What the climbs cost inside the package has not been measured.

## Numbers behind the theorem

- 866 random data sets, `t1.py` with the seeds 11 to 14 (250 draws each; 134 skipped). In two of them, seed 14, draws 40 and 115, the search from 14 plain starts ended below the
  best limit. In both that is the limit of a rule, at a shape without end. Longer climbs (`two.py`) come to it: -4.11977719891 at the shape 259, and -2.24934057848 at 393, equal to the limits to 11 digits. None goes above.
- Corollary 9: 118 of 118 (`c9.py`, seed 909).
- Theorems 19 and 20: `nl.py`, seeds 1 and 2 for each law, 420 s each. Logistic 368 data sets compared, normal 367. No member above the best limit was found out at the edge of the search. In six logistic ones the 16 starts ended below the
  best limit; in all six it is the limit of a rule, and members along that way come to it (`below_six.py`), as they do in 201 more with a rule.
- Corollary 12 in the package 0.36: `LogNormalAFT` refuses and names the reason; `AFT(LogLogistic)` stops at -71.8172174 with a "No finite maximum" warning, the limit -7.90812 in ages being -71.8172174 (`ex3.py`, `ex4.py`). `PO(LogLogistic)` warns as well, but gives as a reason that
  the covariate separates the events from the survivors, which is not so here: every unit failed.
- Lemma 21 for the logistic tail ways: 1,270 data sets (`corn_l.py`, seeds 41 to 44), the best corner is the best way in all.
- Peaks by groups (`PEAKS_BY_GROUP.md`): `peaks3.py`. With c = 1000, epsilon = 0.1 and the weight 4.331 three groups give peaks at the shapes 2.5e-6, 2.45e-3 and 2.38 (the tiny ups and downs that it prints below 1e-7 are rounding, 1e-13). The two groups in whole numbers in the package (`two_g.py`): 0.36 finds the
  better peak with `GumbelPH` and says nothing of the other; with `WeibullPH` on the same data it stops at a value 3.04 lower with a "No finite maximum" warning, which is wrong here. The branch late-entry-best-answer finds the best with both and tells of the other peak. `WeibullAFT` stops with
  "The fit did not converge" (ValueError) in both.
