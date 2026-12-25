# When does a likelihood have a best answer?

Working notes and scripts, not part of the package. This branch is not to be
merged: what holds goes into SurPyval in pull requests of its own.

## The question

The log-likelihood `L` of a model on given data either has a highest value at
some parameter values, or it does not: it keeps rising as the parameters run
off (a spread to 0, a position to infinity).

`B` is the highest value that `L` can be brought near as the parameters run
off. A best answer exists exactly when some parameter values have `L >= B`.

- **Refused**: it is proven that nothing reaches `B`.
- **Verified**: it is proven that the fit is within 1e-6 of the highest value.
- **Not proven**: neither.

So two things are needed for each model and kind of data: `B` from the data,
and a proof that covers *every* parameter value.

## What counts as a proof here

1. A written argument, step by step, with every case named. A case that is left
   out is listed as open, never passed over.
2. In a script, a ceiling is an inequality for the whole cell, not a value at
   some points of it, and rounding is bounded, not hoped for.
3. Whoever checks it did not write it.
4. A random test against a separate search. Seeds are fixed first and never
   changed. It can show an error; it does not prove anything.

## Where it stands

| Data | Families | Is there a best answer? | Is this fit the best? |
|---|---|---|---|
| No windows, any censoring | Normal, LogNormal, Logistic, LogLogistic, Weibull, Gumbel, GumbelLEV | proven, both ways; in the package's open pull requests | proven, by concavity |
| Windows (`tl`, `tr`) | the same seven | `B` proven. Decided by the data in most cases, else the fit has to beat `B` | a ceiling over the whole plane settles nearly 99% of samples; on paper only, one reader |
| Anything | the larger families, offsets | partly | open |
| Windows | regressions | partly | open |

## Folders

- `normal_trial`: the first trial, the Normal alone. `nb.py` has its
  likelihood, `B`, and the decision before a fit. `tri.py` covers the plane
  with triangles and bounds `L` on each. `s1.py` to `s4.py` are the tests. Its
  ceilings are in ordinary floating point, and it gives no answer with fewer
  than two different exact ages.
  A second reader found `verdict()` right in its mathematics and wrong in its
  arithmetic: quadrature that failed on long windows, tolerances and a grid that
  depended on the unit of time. That is corrected: closed forms, ages scaled
  first, and a slope inside its own rounding decides nothing.
  The same reader found the argument of `tri.py` right and two of its steps
  too loose. It said "none" where it had shown only that nothing is more than
  1e-6 above `B` (exact failures at 0.05, 0.3 and 0.690828, all watched from 0
  to 1, have a maximum 8.3e-7 above it): it now says "not above B", and a proof
  of "none" needs the slope at the limit law too. And it looked at the edge of
  its box at 400 points a side: it now bounds every point between them, as a
  concave function lies under the lines through its neighbours.
