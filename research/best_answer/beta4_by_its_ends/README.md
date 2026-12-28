# The Beta4 as a search over its two ends

A first look: what can be proven, what it costs, and how often there is a peak at all. Nothing here is in the package. Nothing is claimed as new.

`n` failures at known ages `x`, ends `a < min x` and `b > max x`, `w = b - a`, `y = (x - a) / w`. Per failure the log-likelihood is `(α - 1) s + (β - 1) t - log B(α, β) - log w`, with `s` the mean of `log y` and `t` that of `log(1 - y)`.

## What is proven

**1. The shapes, given the ends.** It is strictly concave in `(α, β)`, as `log B` is the log of an integral of exponentials (Theorem 7 of `gamma_beta_gompertz`). The best shapes are the one root of `ψ(α) - ψ(α + β) = s`, `ψ(β) - ψ(α + β) = t`. By the inverse of the matrix of second slopes, whose four entries are above 0, both shapes rise with `s` and with `t`: so over a range of ends the shapes are between their values at two corners.

**2. The surface.** With the best shapes put in, `P(a, b)` has per failure the slopes (the shapes add nothing, as their own slopes are 0)

    dP/da = -(α - 1) m1 + (α + β - 1) / w ,    m1 = mean of 1 / (x - a)
    dP/db =  (β - 1) m2 - (α + β - 1) / w ,    m2 = mean of 1 / (b - x) .

**3. At every flat place both shapes are above 1, and they are known in closed form.** Let `h1 = 1 / (w m1)` and `h2 = 1 / (w m2)`, the harmonic means of `y` and of `1 - y`, and `h = h1 + h2`. A harmonic mean is at most the mean, and less if two ages differ, so `h < 1`. Both slopes are 0 exactly if `α - 1 = (α + β - 1) h1` and `β - 1 = (α + β - 1) h2`. Add: `(α + β)(1 - h) = 2 - h`. So

    α = 1 + h1 / (1 - h) ,    β = 1 + h2 / (1 - h) .

So a fit with a shape of 1 or less is at no peak: it is on its way to an end on an age. And the flat places are the roots of two equations in two numbers, `a` and `b`, with nothing left to solve inside.

**4. No flat place is next to an age.** With `α > 1`, `s = ψ(α) - ψ(α + β) > ψ(1) - ψ(1 + β)` (the difference rises with `α`). As `s ≤ log(y₁) / n`, `y₁` that of the first age, `log y₁ > -n (ψ(1 + β) - ψ(1))`. The same at the other end.

**5. One end given** (a Beta on `(0, b)`): the flat places are the roots of one equation in `b`, and there `β = 1 + α h2 / (1 - h2) > 1`.

**6. There is no highest point** (Theorem 14 of `larger_families`): `P` goes to infinity at `a → min x` and at `b → max x`. So what can be had is an *ordinary peak*: a place inside that is higher than all near it.

## What is seen in trials, and not proven

- **There is one ordinary peak at most.** 1260 samples of 20 to 1000 failures from six Betas (`peaks.py`), and 2400 with one end given: never two.
- **How often there is one** (of 60 samples each, 30 for 1000):

| True shapes | 20 | 60 | 200 | 1000 |
| --- | --- | --- | --- | --- |
| 2.5, 3.5 | 4 | 55 | 60 | 30 |
| 3, 4 | 2 | 47 | 60 | 30 |
| 1.5, 1.5 | 4 | 16 | 59 | 30 |
| 5, 5 | 8 | 56 | 60 | 30 |
| 2, 6 | 5 | 44 | 59 | 30 |
| 1.2, 3 | 0 | 13 | 46 | 25 |

  With 20 failures there is hardly ever one. Where there was one it was above every law at infinity (both ends or one; found on a grid that ends 1000 ranges away).
- **Censored units, the ends given.** A range adds the spread of `p log y + q log(1 - y)` within it less that without it, so it can bend the wrong way. The most that the first is as a multiple of the second is 1.71 at the shapes 1, 1, at most 2.55 on a grid of shapes from 1 to 200, and about `1 / α` for small shapes (`spread_in_a_tail.py`; one-sided ranges). By that table, and it is a table and no proof, the log-likelihood is concave for shapes of 1 or more where the one-sided rows weigh at most 0.6 of the failures. Beyond that: 1200 samples of 1 to 3 failures and up to 48 one-sided rows had never two flat places (`flat_places_with_censoring.py`).

## What it costs

One thread, beside the package of the same day (`against_the_package.py`, 24 samples of 30 to 400 failures):

- **The fit.** Every ordinary peak to 0.09 s, all of it a grid of 1600 pairs of ends; the package 0.04 to 0.2 s where there is one, and up to 5.5 s where there is none. In the 16 samples with a peak the two were the same to 1e-9; in the other 8 the package said "no finite maximum" or "unverified".
- **A likelihood-ratio bound of the survival at an age**, both sides: 0.03 to 0.08 s, the package 8 to 111 s, and 170 s on the data of `test_beta4_no_highest_point.py`. In all 16 samples both sides were the same to 7 digits (`bounds.py`: the four numbers and a multiplier by Newton's steps, along the curve of the best members as the likelihood goes down).

## Where the curve ends before the level

Of 65 samples of 40 or 100 with a peak, 12 of 130 sides. The curve from the peak then runs into a ridge, and there are two kinds:

- *Next to an age*, 7 of 12: past the ridge the likelihood grows without limit. The region at that level is joined to that part, and has no bound of its own. The package gives a number there and warns.
- *Far ends*, 5 of 12: the peak is less than 0.05 above a law with an end at infinity (an offset Gamma, or a Normal). The region goes on over those laws. They are the edge of the same surface in `1 / (b - x̄)` and `1 / (x̄ - a)`, and the search has to go on there. Not done.

## Not done

- A proof that there is one ordinary peak at most, or a ceiling for the data in hand: with 1 to 4, cells of `(a, b)` with bounds from two corners each, and an edge at infinity.
- Censored rows in the bounds; bounds of other functions than the survival (the same steps, with another slope).

## Afterwards: the quick bounds of the package

`surpyval/univariate/parametric/_beta4_region.py` does not follow a curve from the peak. It lays the region out over the two ends and takes the furthest place on it (`docs/proofs/beta4_ends.rst`), as a curve can end at a nearer one.

- `quick_beside_the_searches.py`: 97 bounds on the survival, the cumulative hazard, a quantile, `alpha` and `b`, seeds in the script, results in `quick_beside_the_searches.txt`: the same to 5e-10 of their size, with the same warnings.
- `quick_on_a_finer_grid.py`: 240 samples at four levels, on the grid of the package and on one of 110 by 110 with 70 directions. It found one fault of a first version: a part of the region that ran out to the ridge, thinner than the grid (seed 86; 0.13010 for 0.13104). The edges of the box have points of their own since.
- `quick_near_the_ridge.py`: 400 samples at 0.9 to 2 times the deviance of the lower ridge: of 320 questions 168 answered, all as the searches to 5e-12.
- `quick_on_hard_samples.py`: 1500 samples of 5 to 40 units, units of time from 1e-6 to 1e6, no end, one or both given, levels of 80 to 99.9% and by the ridge: of 841 questions 444 answered. No end was shorter than that of the searches by more than 2.1e-9 of its distance from the estimate. In 404 the two were the same to 1e-6 of it. In the other 40, all with a time unit of 1e-3 or less, the
  quick end went further; asked again of the same ages in ordinary units, the searches gave the quick ends in all 40, to the 8 digits printed. So the searches are short on ages that small, by up to 5% of the bound.
- Since then a part of the region too thin for the grid is also looked for on one of 160 by 160, at each point of which the best shapes are known exactly.

## A proof that no place is further: ceilings over cells

The piece is connected and holds the estimate. So if a function is nowhere in the region (its ends in the box) a little past the place found, it is not past it in the piece. That turns "is this the furthest" into "is the log-likelihood below the level wherever the function has this one value", over a box of two numbers (a shape held) or three (the survival at an age, or a quantile, held). A box is cut into
cells. Each has a ceiling from its value and slopes at the middle and an enclosure of its second slopes over all of it, and the cells whose ceiling is not below the level are cut again. "Shown" is that none is left, with the end found moved out by 1e-6 of its distance from the estimate.

- `ceilings_cells.py`: a shape held, the other the best (its root rises with `t`). `ceilings_on_shapes.py`: 132 ends of bounds on the two shapes: 131 shown, all but one of them in under 2 s, the slowest in 7 s, and one not.
- `ceilings_curve.py`: the survival at an age held. The second slopes of the incomplete Beta are means and variances of `E = -log s` and `D = log((1 - z s) / (1 - z))` under the density `s^(alpha - 1) (1 - z s)^(beta - 1)` on (0, 1), and as that law moves one way with each of its numbers, the means of `E`, `D` and their products have their extremes at the same two corners of a cell. Run by itself it compares its slopes
  with differences and 6000 random places with their enclosures: none was outside.
- `ceilings_on_survival.py`, by the ends that are given:

| ends given | asked | shown | time |
|---|---|---|---|
| both | 90 | 90 | under 0.1 s |
| one | 46 | 45 | most under 0.6 s, four over 5 s, the slowest 11 s |
| none | 27 | 7 | 14 to 62 s |

With no end given it is not good enough. Where both ends are far away the first shape is large (up to 1e6), and the terms of the second slopes, each as large as the shape, cancel; an enclosure that takes them one by one needs cells as small as one over the shape. It would take other coordinates there, such as the mean and the spread, with the cancelling done by hand.

The arithmetic is ordinary floating point: rounding is not enclosed. The ends of the support as the thing bounded were not tried.
