# Refusals for a small sample: drafts for the fix session

In the form of `edge_law_refusal(name, law, why, advice)` on the fixes branch:
"The {name} likelihood has no maximum on this data: it keeps rising as the
distribution tends to {law}, which no {name} reaches ({why}). {advice}."

Numbers in braces come from `B`'s law. `best` is whichever fits these data best
among the families named in the same sentence. Those all have a maximum
whenever tests 1 and 2 pass, which they did, or the refusal would be another
one. If computing `best` costs too much, drop the sentence that names it.

**GeneralizedGamma, `B` = the power law cut off above (Q to +inf, sigma to 0)**

- law: `a power law that stops at {c:g}: F(x) = (x/{c:g})^{r:.3g} up to {c:g},
  every unit failed by then`
- advice: `The data can't fix Q. Fit a family with one shape fewer: of the
  Weibull (Q = 1), LogNormal (Q = 0) and Gamma (sigma = Q), {best} fits these
  data best. Or fix Q with fixed={'Q': ...}, which has a maximum on these data`

**GeneralizedGamma, `B` = the Pareto law (Q to -inf)**

- law: `a Pareto law that starts at {c:g}: no unit fails before {c:g}, and
  1 - F(x) = ({c:g}/x)^{r:.3g} after it`
- advice: as above.

**GeneralizedGamma, `B` = the flat law** (units found failed or still running
only)

- law: `the same chance of failure, {p:.3g}, at every age`
- advice: as above.

**GeneralizedF, `B` = a GeneralizedGamma (P to 0)**

- law: `the GeneralizedGamma with mu = {mu:.4g}, sigma = {sigma:.4g} and
  Q = {Q:.4g}, the GeneralizedF's limit at P = 0`
- advice: `Fit a GeneralizedGamma instead: its maximum is there`

**GeneralizedF, `B` = the law with two tails** (sigma to 0 with P to infinity)

- law: `a law whose log age falls off exponentially on both sides of log {c:g}:
  F(x) = {p:.3g} (x/{c:g})^{r1:.3g} below {c:g} and
  1 - F(x) = {1 - p:.3g} ({c:g}/x)^{r2:.3g} above it`
- advice: `SurPyval has no family of that shape. Fit one with fewer shapes: of
  the GeneralizedGamma, LogLogistic (Q = 0, P = 1), Weibull and LogNormal,
  {best} fits these data best. Or fix Q and P with fixed=`

**GeneralizedF, `B` = a cut-off law or the flat law:** as the GeneralizedGamma,
with the same advice as the line above.

Fixing only P doesn't help: with P fixed, Q can still run off to a cut-off law.
Fixing Q (GeneralizedGamma), or Q and P (GeneralizedF), leaves a location and a
scale over a fixed log-concave density. That has a maximum exactly when tests 1
and 2 pass, by the argument for the seven main families.

## How often a best GeneralizedGamma exists (complete data)

`share_table.py`, 1,000 samples for each cell, seeds fixed before the run.
Weibull and LogNormal give the same shares whatever their parameters, because
on the log age the question doesn't change with location or scale. "Normal" is
ages drawn from a Normal, with draws below 0 drawn again. Each answer is
settled by the ceiling of `complete.py`, except where a cell says otherwise.

| Failures | Weibull | LogNormal | Normal, CV 0.2 | Normal, CV 0.4 |
|---|---|---|---|---|
| 5 | 1% | 1% | 1% | 1% |
| 10 | 30% | 41% (1 unsettled) | 34% | 26% |
| 20 | 67% | 84% | 81% | 64% |
| 30 | 84% | 97% | 93% | 80% |
| 50 | 96% | 100% | 99% | 95% |
