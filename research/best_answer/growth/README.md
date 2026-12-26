# Growth models: is there a best answer, and is the fit it?

Working notes, not part of the package. The arguments are in the docstrings
of the modules named; a test file beside each compares it with a likelihood
written out in the test. A second reader has read LittlewoodVerrall and the one-shape
models up to their proofs next to a limit; not ChangePoint, InflectionS, the
stage models, or what was added after that reading.

## One idea

With its scale at the best, the log-likelihood of each of these models is a
convex function less a convex function of what is left, in the right
coordinates. On an interval (a triangle, for two numbers) the first is below
its chord and the second above its tangent, so the whole is below a line. That
is a ceiling for every parameter value there, whatever the number of peaks,
and it closes on the likelihood with the square of the size. The ranges are
closed at the limits (a constant rate, c / t, all at once), which is what
decides whether a best answer exists.

| Model | Left | Convex because | Module |
|---|---|---|---|
| GoelOkumoto, YamadaDelayedS, RayleighDefects, CrowAMSAA, Duane, CoxLewis | 1 | rate `h(t) exp(s z(t))` | `parametric/_shape_cover.py` |
| MusaOkumoto | 1 | rate `1 / (1 + s t)`, then `1 / (s + t)` | the same |
| LittlewoodVerrall | 2 | `1 / (m + x v)` in projective coordinates | `software/_gap_cover.py` |
| ChangePoint of GoelOkumoto, CoxLewis, `tau` estimated | 1 for each time | highest of linear functions, and `log((1 - e^-v) / v)` | `parametric/_change_point_proof.py` |
| InflectionS | 2 | rate `1 / y**2`, `y'' = beta y`: `log y` concave in `(beta, y'/y)` | `parametric/_inflection_cover.py` |
| CrowAMSAADiscrete | 2 | as CrowAMSAA, with `log(1 - f)` by its tangent | `recurrent/_stage_proof.py` |
| LloydLipow | 2 | concave; the plane at the fit over a triangle | the same |

A least-squares fit is the same with `log sum(y F) - log(sum(F**2)) / 2`.

## What is found, not only proven

- Two best answers exist. Counts of 2 in (1, 3] of one system, and of 6 and 3
  in (0, 5] of two others: YamadaDelayedS and RayleighDefects each have two
  different curves that expect just 2 and 4.5, and are equally likely.
- MusaOkumoto can have two peaks: counts of 0 in (1, 2] of one system, and 6
  in (0, 7] and 1 in (7, 10] of another (profile peaks 0.07 apart).
- The mirror form of the early chart of InflectionS, `log(S + k C)`, is *not*
  concave in `(beta, k)` (an excess of 0.0095 between two places). The chart
  measures the slope at the first watch instead.
- An InflectionS through two different times of the MCF fits them exactly in
  infinitely many ways: there is no one closest curve, and no proof.

- LittlewoodVerrall can have a best answer from 2 failures on: of 120 random
  campaigns of 2 to 4 failures with no gap of 0, 17 have one (1 with two
  failures, 3 with three, 13 with four). A gap of 0 gives a likelihood with no
  upper bound.
- "No best answer" is proven too, by a slope with one sign next to the limit
  and a cover of the rest. Exact ties of the mean time are settled in fractions
  and by the second derivative.
- With a watch that starts very late (8e8, say, and lasts 5) rounding can
  decide the comparison of mean times, so it is made in fractions there. The
  rise of the curve over such a watch still loses digits in the fit itself;
  computing it without the cancellation would be the next improvement.

## Open

- Right-truncated data, for all of these: the scale has no closed form.
- InflectionS by likelihood: counts of several systems whose failures can all
  be explained by one jump at a time they share (the ceiling for steep curves
  does not count the other systems' watches); the limit `psi` to -1 at a `b`
  above 0, with late entry. The hyperbola and the exponentially rising rate are
  proven, the second not for every sample within the cells allowed.
- InflectionS by least squares: that there is no closest curve is a
  comparison with the hyperbola, not a proof.
- ChangePoint with `tau` estimated, of YamadaDelayedS, RayleighDefects and
  InflectionS. For the first two the likelihood is convex less convex in the
  two rates at each time, so a cover in two numbers for each of up to 400 times
  would do; not written. Of MusaOkumoto, CrowAMSAA and Duane: not possible,
  because the likelihood has no highest point for any data. ChangePoint with
  counts or several systems, `tau` given: not written.
- GompertzGrowth (3 numbers) and ModifiedGompertzGrowth (4): not proven. The
  log of a Gompertz reliability is concave in `(log a, lag, log c)`, so
  tetrahedra would do for the first; its limits (level curves, steps) are not
  worked out.
- CrowAMSAADiscrete where every trial of a configuration failed: the best is
  often on the edge of a chance of 1, and the cover does not always end.
- The projections of `maturity_projection.py`, whose estimates are roots of one
  equation each, were not looked at.
