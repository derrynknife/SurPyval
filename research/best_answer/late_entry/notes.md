# Late entry at a steep hazard: notes for later

## A regression's likelihood at many points at once

`fit_bayes(method="grid")` of a regression asks its likelihood for one point
at a time. The grids of plain distributions take thousands of points in one
call.

Measured on a proportional hazards Gumbel, 8 rows, prior Normal(0, 1) on the
coefficient, four runs side by side on one machine (processor time):

| data | code | calls | time | answer at 5 |
|---|---|---|---|---|
| 8 rows | dev 03096e075 | 312,624 | 99 s | 0.618 |
| 8 rows | mended | 312,624 | 97 s | 0.618 |
| and a unit found failed at 24.2, entry 24 | dev | 368,270 | 350 s | refused |
| the same | mended | 702,592 | 952 s | 0.618 |

For each call: 0.31 ms without the late unit on both; with it 0.95 ms on dev
and 1.35 ms mended. Why the late unit takes twice the calls was not looked at.
`method="auto"` takes Laplace for a regression, so only a grid that is asked
for is slow.

## Left as they are

- PyMC: where the cumulative hazard at an entry passes 1e308 the likelihood is
  nan, as before. A sampler rejects the point.
