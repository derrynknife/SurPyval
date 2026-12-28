# What the quick search for a likelihood-ratio bound checks (#2521)

The code is `surpyval/_likelihood_ratio/quick.py`. `F` is half the deviance,
measured from the best that the family can do, `c` half the critical value, and
`P` what is bounded, turned so that the end is its greatest value over the piece
of `{F <= c}` that holds the estimate.

## What a solved end shows

At the end `grad F = m grad P`, `m > 0`, `F = c`. That is a local end. It is the
end of the whole region in one case:

**Theorem.** *Let there be coordinates, smooth both ways, in which `F` is convex
and the sets `{P >= v}` are convex. Then a place with `F = c`, `grad F = m grad P`,
`m > 0`, `grad P` not 0, is where `P` is greatest over `{F <= c}`.*

*Proof.* The conditions are the same in all such coordinates; take those. Let
`F(y) <= c` and suppose `P(y) > P(z)`, `z` the place. As `F` is convex,
`grad F(z).(y - z) <= F(y) - F(z) <= 0`, so `grad P(z).(y - z) <= 0`. But `P` is
above `P(z)` in a ball about `y`, and as `{P >= P(z)}` is convex,
`grad P(z).(y' - z) >= 0` for every `y'` in the ball. As `grad P(z)` is not 0
it is then above 0 at its middle `y`. That is a contradiction.

This is so for laws and regressions with a log-likelihood that is concave in
(slope, line), and for their coefficients over the slope, survival and quantiles
at given covariates, all of which move with something linear there. The code does
not know which models these are and asks the same of all; it uses the theorem
nowhere.

## What is looked for elsewhere

1. The least and greatest value of every search coordinate is found. So the
   region is closed as far as was looked, and no such place goes beyond the end
   found for another coordinate.
2. The edge is within 1.5 times where the covariance has it, along each axis both
   ways, half way between any two axes (up to 6 parameters) and at each of the
   places of 1.
3. A move of 0.2 standard errors along the edge goes no further, to first order.
4. The same steps, begun at every one of those places that is further than the
   estimate, come to nothing further. A place from which the end is seen where
   it was found, `F` taken as bent as the covariance says, is passed over.

Why the shape: with `F = |z|^2 / 2` and `P` linear there is one end. A second one
needs an edge that bends away from the ellipse and comes back, so a region near
its ellipse has little room for one that is much further. This is a reason and
not a proof: what is left out is an edge that bends between the places looked at,
and a `P` that bends a great deal within the region. The INSIDE of the region is not
looked at: `P` is taken to be smooth on the scale of a standard error. With
made-up functions that have one narrow hill, reader A had most ends wrong at 0.3
standard errors and none at 2.

## How the 1.5 was come to

Not beforehand. With places up to 3 times off, one end of 71 on made-up regions
in 3 and 4 dimensions was short, on a region 2 or more times off; those of
WeibullPO, LogNormalPH, GammaPH, Distributional and MixtureCure fits to 60 to 80
units were within 1.13, a mixture's to 1.98. 1.5 lies between.

It was not enough. The first head (0a601b1fe) still gave 1 end of 656 short, by
0.46, on a two-dimensional region whose edge bulges between the axes
(`misleading_many.py 0 5`; two smaller sets had shown none). Starting from the
`k + 1` furthest places alone made it 4. So the edge is looked at between the axes
too, and every place is a start. Since then: `misleading_many.py 0 48` 0 short of
6,428 answered, of 9,600; `misleading_more.py 11 300` and `21 400` 0 of 938, of
1,400.

## What it costs

Likelihoods for one fit, now and before. WeibullPO (4 parameters): one parameter
990 / 4,430, all four 990 / 18,543, survival at one time 1,193 / 749, at 20 times
6,150 / 11,561. MixtureCure (5): one parameter 2,579 / 5,728, all 2,579 / 29,971,
survival at one time 3,376 / 1,057, at 20 times 18,996 / 16,065. So a function
asked for alone costs more, and with five parameters a band does too.

## Not mended yet (reader A, on 0a601b1fe)

The step of the differences is fixed, and too small for a function that is good to
few digits; regions are kept without the parameters and data they are of.
