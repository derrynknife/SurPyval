# Copulas

When does a copula's likelihood have a highest point, and when is a fit proven
to be it? Working notes; what counts as a proof is in `../README.md`.

## What came out

| | |
|---|---|
| Is one number's log-likelihood concave, margins held? | No, for no family, and in no coordinate: every family has samples with two peaks, rows observed in both series only (section 2) |
| Is there a best answer? | Decided by the ends (section 1). "None" is proven for two kinds of data |
| Is this fit the best? | A ceiling over the whole range, for exact, right, left and interval censored pairs and left truncation (sections 3 and 4). On ordinary samples it settles nearly all |
| The search of the package | could stop on the lower of two peaks: one of its own tests did (30 pairs, AMH: 4.0435 at the edge, 4.0782 at 0.925). The ceiling finds that, and the fit moves |
| Gaussian, three series or more, all observed | several peaks are possible; one test on the fit shows there is nothing better (section 5) |
| Vines | only where every tree after the first is independence (section 6) |
| Student-t | the ends are written out; no ceiling (section 7) |
| Margins and copula together | open (section 8) |

## 0. Setting

The margins are fitted first and held, so each row is a point, or a box, of
the unit square, and `L` is a function of the copula's own number `theta`. A row
is one of

- `density`: `log c(u, v)`, seen in both series;
- `below`, `above`: `log P(V <= v | U = u)` and `log P(V > v | U = u)`, one
  series seen and the other left or right censored;
- `low`, `high`, `side`: the log of the mass of a quadrant, `C(u, v)`,
  `1 - u - v + C`, `u - C`, both series censored;
- the same with an interval for `u`, `v` or both;
- less the log of the mass above a pair of left truncation points.

A rotation turns one series or both (`u` to `1 - u`), which turns the kinds
into each other. So it needs no argument of its own.

All families are positively ordered: `C` rises with the parameter at every
inner point, strictly (Nelsen 2006, 4.4, for the Archimedean ones; Slepian's
inequality for the Gaussian).

## 1. The ends

### Perfect dependence, `C` to `min(u, v)`

Clayton, Gumbel, Joe and Frank as `theta` grows, the Gaussian as `rho` goes to
1. The other end of the Frank and the Gaussian is the mirror image (one series
turned).

| Row | Limit of its log-likelihood |
|---|---|
| `density`, `u = v` | plus infinity, as `log theta` (Gaussian: `-log(1 - rho^2)/2`) |
| `density`, `u != v` | minus infinity, as `-theta` times a distance `d` (Gaussian: `-(a - b)^2/(4 (1 - rho))`) |
| `below`, `v > u`; `above`, `v < u` | 0, from below |
| `below`, `v < u`; `above`, `v > u` | minus infinity, linearly |
| `below`, `above`, `u = v` | `log 1/2` |
| `low`, `high` | `log min(u, v)`, `log min(1 - u, 1 - v)`, from below |
| `side` | `log(u - v)` if `u > v`, from above; else minus infinity |

So, with `B` the highest value `L` can be brought near there:

- some `density` row off the diagonal: `B` is minus infinity, as the linear
  terms beat the logs;
- every `density` row (at least one) on it, and no other row tending to
  minus infinity: `B` is plus infinity. **No maximum.** With data this
  happens when both margins are the same steps, as with Kaplan-Meier margins
  on series in one order;
- no `density` row, and only rows of the kinds that rise to a limit "from
  below" (rows 3 and 6 of the table): each row is under its own limit at every
  parameter, strictly, and all come near their limits together. `B` is the sum
  of the limits and nothing reaches it. **No maximum.**
- no `density` row and other mixtures: `B` is finite, and a maximum exists
  exactly when some parameter reaches it. The ceiling shows it when the fit is
  above `B`; when it is not, nothing is said.

The limits, one by one. With `a = -log u`, `b = -log v` and `m = max(a, b)`:

- *Clayton.* `log c = log(1 + theta) + min(a, b) - theta |a - b| - (2 +
  1/theta) q`, `q = log(1 + e^(-theta |a - b|) - e^(-theta m))` in [0, log 2].
- *Gumbel.* With `X = log a`, `Y = log b`, `w = log(1 + e^(-theta |X -
  Y|))/theta`, `A = m e^w`: `log c = -A - (theta - 1)|X - Y| + (1 - 2 theta) w +
  log(A + theta - 1)` and terms without `theta`.
- *Joe.* With `x = -log(1 - u)`, `y = -log(1 - v)`: `log c = -(theta - 1)|x - y|
  + (1/theta - 2) q + log(A + theta - 1) + min(x, y)`, `q` as for the
  Clayton in `x, y`, `A` in (0, 1].
- *Frank.* `log c = log theta + log(1 - e^(-theta)) - theta |u - v| - 2 log(1 +
  q)`, `q = e^(-theta |u - v|) - e^(-theta max) - e^(-theta (1 - min))`.
- *Gaussian*, `z = atanh rho`, normal scores `a`, `b`: `log c = log cosh z -
  ((a - b)^2 e^(2z) + (a + b)^2 e^(-2z))/8 + (a^2 + b^2)/4`.

The rest of the table follows from the h-functions in section 3's form.

### Independence

- *Gumbel, Joe:* `theta = 1` is a member. `L` is continuous there: nothing
  runs off, and a best fit there is a maximum like any other: "verified".
- *Clayton:* `theta = 0` is the limit, not a member by the letter of `theta >
  0`. The package's family contains it (its functions take 0 and give the
  independence copula, and a fit may return it), so the range here is
  `[0, infinity)`: "verified", with the warning a fit at independence
  gives already. Whoever takes the open range has to say "no maximum" there;
  the numbers are the same.
- *Frank, Gaussian:* an inner point.

### The edges of the AMH

`[-1, 1]` is closed and bounded and `L` is continuous on it (every probability
is kept `1e-10` inside (0, 1), so `D = 1 - theta (1 - u)(1 - v)` stays above
0). A maximum always exists; at an edge it is "verified" like any other.

### The independence copula itself

It has no number to fit: the copula has no stage. The label is the margins':
"verified" where both are, and "not applicable" where neither was fitted here.
As `L` is a sum of one term per margin, this one is the joint maximum too.

## 2. Two peaks

`peaks.py` looks for samples of rows seen in both series with two peaks, and
works the values out in 60 digits. Found in all six families: for the Clayton
`(0.537, 0.297)` twice and `(0.198, 0.476)` five times (peaks at 0 and
0.76); for the Gumbel and the Joe `(0.912, 0.11)` once and `(0.64, 0.728)`
five times (peaks at 1 and 1.47, and at 1 and 1.90). For the Gaussian this
is well known (the slope is a cubic in `rho`).

A change of coordinate keeps the number of peaks, and a concave function has
one. So `L` is concave in no coordinate, and tangents alone cannot do it.

## 3. A ceiling

**Lemma 1.** If `L'' <= K` on `[x, x + s]`, `L(x) <= T` and `L'(x) <= G`, then
`L(x + r) <= T + G r + K r^2/2` for `0 <= r <= s`, and `L'(x + s) <= G + K s`.

**Lemma 2.** If `L'' <= K` with `K >= 0` on `[x - h, x]`, then `L'(x) <= (L(x) -
L(x - h))/h + K h/2`. *(`L(x - h) = L(x) - h L'(x) + the integral of r L''`,
at most `L(x) - h L'(x) + K h^2/2`.)*

So with numbers `K` for each cell of a grid, only *values* of `L` are needed.
From the fit `p` the parabolas of lemma 1 go out both ways, cell by cell. Where
they would pass `L(p) + 5e-7` a new start is made just before, from two values
(lemma 2). Three things can happen: the end is reached, and the ceiling holds;
a value above `L(p)` turns up, and the search goes on from there; or the
parabolas are stuck, cells are split, and at last nothing is said.

**Work.** A proof may take about as much work as the fit (rows times points,
counted and not timed, so that the label does not depend on the machine).
Then it is given up, and nothing is said. `share.py` measured medians of 0.02
to 0.54 of the fit's time and at most 0.7.

Rounding: every value of `L` is allowed an error, row by row, of `1e-13` of one
more than the row's size, times `1 + 1e-3/d` with `d` the row's distance to the
nearest side of the square, times `1 + theta/30` (Gaussian: `1/sqrt(1 - rho^2)`),
over the width of an interval. It goes into every top and slope. This is the one assumption that is not
proven: it is what the package's functions keep to where they were compared
with 60 digits and more (`check_rounding.py`: at most a quarter of it used, by
10,800 rows as near as 1e-9 to a side), not a bound derived for them. The first
version had `1e-13` alone, which the reader found too small by up to 24,000
times next to a corner. A rotated family reads a turned series at `1 - u`, off
by up to `5.6e-17`, a share `5.6e-17/d` of what is left, which a power `theta`
multiplies. So each turned series adds `2.3e-16 (1 + theta)/d`, four times
that. Without it the allowance was up to 28 times too small for a Joe turned by
180 degrees (the second reader; `check_rounding.py` turned nothing then). The AMH
has four times the allowance, for its upper quadrant next to `theta = 1`.
`climb_rounding.py` looks for the worst rows: at most 0.2 of the allowance used,
and 0.52 on the reader's.

Why the others hold, as an argument and not a proof (the second reader's):
their error is a few half units of `theta |log d|`, about `k theta |log d|
1.1e-16`, and the allowance is `theta 3.3e-15 (1 + 1e-3/d)`, so it holds for `k`
up to about 6. The worst found, 0.55 of it, means a `k` near 4. The numbers `K` come from interval arithmetic, each
operation widened by 16 units in the last place (which takes for granted that
numpy's `exp`, `log` and the like are within 7 units).

For the Gaussian the sums of `(a - b)^2` and `(a + b)^2` are taken as they are;
from the squares and products they cancel (the reader: pairs 1e-11 apart). And a
point `z` is moved to the one whose `rho` is a double exactly.

**The floor.** The package kept every likelihood at 1e-300 or above, so far out
its log-likelihood was a flat -690.78 a row and not `L`. The first version took
that for `L`, and called a Joe at `theta = 9999.999` proven, 14,463 below its
best (seed 202, case 24 of `check_proof.py`). The search itself was misled too.
Rows are now taken in logs where they are too small for a float; a row that has
no such form (a quadrant of the Student-t, some boxes) is said not to be known,
and a value with one is no value: nothing is proven from it.

**Far out.** Each side without an end needs a point past which `L` is below
`L(p)`. For the `density` rows, with `n` of them and `D` the sum of the
distances of section 1:

| Family | The sum of `log c` is at most | falls once |
|---|---|---|
| Clayton | `n log(1 + theta) - theta D + sum min(a, b)` | `n/(1 + theta) <= D` |
| Gumbel | `n log(2 mean(m) + theta - 1) - (theta - 1) D + sum(min(a, b) - log m)` | `n/(theta - 1) <= D` |
| Joe | `n log theta - (theta - 1) D + sum min(x, y)` | `n/theta <= D` |
| Frank | `n log theta - 2 n log(1 - e^(-theta/2)) - theta D` | `n/theta <= D` |
| Gaussian | the sum itself, by its sums of squares | `sum (a - b)^2 e^(2z) - sum (a + b)^2 e^(-2z) >= 4 n` |

*Clayton:* `q >= 0`. *Gumbel:* `w >= 0`, `A <= 2m` and Jensen for the log.
(The terms without `theta` are `a + b - X - Y` with the powers of `m` taken
out: `a + b - m - log m = min(a, b) - log m`.) *Joe:* `q >= 0`, `A <= 1`.
*Frank:* the denominator `S` is at least `e^(-theta u)(1 - e^(-theta (1 - u)))`
and at least `e^(-theta u)(1 - e^(-theta v))`, `u <= v`; one of `1 - u` and `v`
is at least 1/2.

The other rows: a chance is at most 1, so 0; one that tends to 0 is below
`c e^(-theta d)`, by

- *Clayton:* `below` is `(1 + w)^(-(1 + 1/theta))` with `1 + w = e^(theta (b -
  a)) + 1 - e^(-theta a)`, at least `e^(theta (b - a))`: so at most
  `e^(-(1 + theta)(b - a))`. `above` is at most `(1 + 1/theta) w`, and there
  `w <= e^(-theta (a - b))`.
- *Gumbel:* `below` is `e^(-a (e^W - 1) - (theta - 1) W)`, `W = log(A/a) >= log(b/a)`.
  `above` is at most `a (e^W - 1) + (theta - 1) W`, with `W <= e^(-theta
  log(a/b))/theta`, `W <= log 2` and so `e^W - 1 <= 2 W`: at most `(1 + 2a/theta)
  e^(-theta log(a/b))`.
- *Joe:* `below` at most `e^(-(theta - 1)(x - y))`; `above` at most `2 e^(-theta (y - x))`.
- *Frank:* `e^(-theta |u - v|)`, both.
- *Gaussian:* `Phi(w)`, where `w` keeps falling once it falls.

A quadrant is at most its limit where it rises, and its value there where it
falls.

## 4. The numbers `K`

`_curvature.py` in the package. For each family and kind of row a formula in
which `theta` and `(u, v)` appear as few times as they can, and interval
arithmetic on its first two derivatives.

**Boxes.** Beyond 196 rows of a kind, rows are put in boxes of `(u, v)`, and a
box counts with its number of rows. An interval row *is* a box:

**Lemma 3.** If `P = integral of P_s ds`, with `p` the share of each `s`, then
`(log P)'' = E_p[(log P_s)''] + Var_p[(log P_s)']`, at most the highest `(log
P_s)''` and a quarter of the square of the range of `(log P_s)'`.

**Quadrants.** `(log P)'' = +-C''/P - (C'/P)^2`, with `P` between its values
at the ends of the cell, as it is monotone.

**Frank.** More can be said. Write `s = |1 - u - v|`, `d = |u - v|`; then `s + d
<= 1` and

    c = theta sinh(theta/2) / (2 M^2)
    M = (e^(theta (1/4 + d/2)) + e^(theta (1/4 - d/2))
         - e^(theta (-1/4 + s/2)) - e^(theta (-1/4 - s/2))) / 2

As `s + d <= 1`, `M/theta` is the integral of `e^(theta t)/2` over the two
ranges `[-1/4 - s/2, 1/4 - d/2]` and `[-1/4 + s/2, 1/4 + d/2]`: a mixture of
exponentials with positive weights, whose log is convex. So `log c` is
`log(sinh(theta/2)/(theta/2))` plus a concave function, and for *every* `(u, v)`

    (log c)'' <= 1/theta^2 - 1/(4 sinh^2(theta/2)) <= 1/12.

**Gaussian.** In `z = atanh rho`, `w = b cosh z - a sinh z` is its own second
derivative, `dC/du = Phi(w)`, and `dC/dz = e^(-(a^2 + w^2)/2)/(2 pi cosh z)`
(Plackett 1954). The rows seen in both series need two sums and no box.

## 5. The Gaussian in more series, all observed

`f(R) = log det R + tr(R^-1 W)`, `L = -N f/2`, `W` the scores' matrix of mean
products, `R` with ones on its diagonal. With margins held `W` has no ones
there, and there can be several valleys (already with two series: section 2).

1. `f` is convex on `{R : 2W - R` positive semidefinite`}` (Zwiernik, Uhler and
   Richards 2017). *With `A = R^(-1/2) W R^(-1/2)` and `M` a direction seen the
   same way, the second derivative is `tr(M (2A - I) M)`.*
2. With `m` the eigenvalues of `R^-1 W`, `f(R) = log det W + sum(m - log m)`. Let
   `d = sum(m - log m - 1)` at the fit. Any `R'` with `f(R') <= f(R)` has every term
   at most `d`, as none is negative. If `d < log 2 - 1/2 = 0.193`, all its `m`
   are above 1/2.

So everything as good as the fit is in a convex set on which `L` is concave,
and the ceiling for concave functions (`maximum_proof.prove`) finishes it.
This holds for any structure that is linear in `R`: unstructured,
exchangeable. For the latter `W` is first averaged over the orders of the
series, which changes no value of `f`.

With margins that fit, `W` is within `1/sqrt(N)` of a correlation matrix and
`d` is about `D/N`. Where `d >= 0.193`: open. Any censored row: open.

## 6. Vines

The package fits a vine pair by pair *and then* searches all the pairs'
parameters together, from there. What a fit returns is the second. So

- "verified" can only mean the vine's likelihood, given the margins. A proof
  for each pair in turn would be a proof about the starting point, and must
  not be shown as one about the fit;
- where every tree after the first is independence and every row is
  observed, the likelihood is a sum of one term per pair, each with its own
  parameter. Then each pair's proof adds up, and the vine's is proven;
- otherwise a later pair's arguments move with the earlier parameters: open.

## 7. Student-t

Two numbers. At a fixed `nu`, towards `rho = 1`, with `e = 1 - rho^2`:

- a row off the diagonal, and a chance that tends to 0, falls as `((nu + 1)/2)
  log e`: with the *log* of `e`, not with `1/e` as for the Gaussian;
- a `density` row with `u = v` rises as `(1/2) log(1/e)`;
- the other rows tend to the limits of the table in section 1.

So `L` has no upper limit as soon as the rows with `u = v` outnumber `nu + 1`
times the falling ones for *some* `nu`, that is, as soon as they outnumber the
falling ones (`nu` near 0). The first version of these notes said that the kinds
of data with no maximum are those of the other families; the reader's example
is 6 rows with `u = v` and 2 without. What the package refuses for the Student-t
(section 1's two kinds) is right but not all there is: the rest gets the
warning "no finite maximum" that the search gives.

As `nu` grows, `L` tends to the Gaussian's at every `rho`, evenly away from
`+-1`, so `B` there is the Gaussian's best. A ceiling in `nu`, and what happens
as `nu` falls to 0, are open: the scores themselves move with `nu`. So "no
finite maximum" for a fit that ran off to the Gaussian is what the search
found, not a proof, and it stays a warning.

## 8. Margins and copula together

Open: whether a maximum exists (a margin's parameters can run off while the
copula follows), and any ceiling. Not looked into.

## Checks

- `check_proof.py`: small samples of every kind of row, counts, rotations,
  windows, against a grid search refined in 60 digits from formulas of its own
  (`likelihoods.py`).
- `share.py`: how many ordinary samples are settled, and the time.
- The ranges of `_curvature.py` against 400-digit derivatives: `check_curvature.py`.

## The reading

An independent reader derived the argument again and found it right for the six
families and for section 5. The program was not: the floor (nine false proofs
in 970), the cancelling sums, the rounding next to a corner, ties made by the
clip of the probabilities at 1e-10 or by rounding `1 - u`. All are repaired and
in the tests. Section 7 was wrong and is written anew. The second reading found
the floor's twin: a row with an interval is a difference of masses, and rounding
(1e-17) stood in for a chance far smaller. Such rows are now the difference of
the two smaller quadrants, in logs where it takes that. And a parameter that the
proof moved without completing it now has to pass the package's checks itself.

The third and fourth readings found truncation windows closed on the right (the
same fault), an allowance too small beside an interval, and a crash where the
proof's search let a Gaussian correlation round to 1. No false proof was found
in either. A second reader went through the AMH (1.1 million ranges and
1,282 proofs, none wrong), the allowance (above), and the Student-t far out,
where a limit whose own tail is below the rounding of 1 was no limit: its
rectangles are now integrals of positive terms. `check_rounding.py` now asks the proof itself for its allowance.

## Worries for a reader

1. The bounds far out for rows with one series seen: an earlier version of the
   Gumbel's took `b` for `a`, which was found by writing it down here.
2. The rounding of the package's values (section 3), and any other place where
   they are not `L`, as at the floor.
3. `L'` at the start: lemma 2 with the `K` of the cells next to the fit.
4. That an interval row's box, in the frame of a rotation, is the right one.
