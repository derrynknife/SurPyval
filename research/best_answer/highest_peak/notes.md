# A ceiling on a truncated likelihood over every parameter value

The question here: a fit to data seen through windows has a log-likelihood
`L0`. Is anything higher than `L0 + 1e-6`, anywhere? If each piece of the
parameter space has a ceiling below that, nothing is.

Each section below has one inequality or a few, with the conditions they need.
The function in `ceiling.py` with the same name works them out. Nothing in the
argument depends on the code.

## 1. Setting

A unit failed at an age in `[p, q]` and is in the data because that age lies in
its window `[l, r]`: `l <= p <= q <= r`. Any of the four can be infinite. An
exact failure has `p = q = x`. A unit whose range fills its window says nothing
and is left out. `n` units share a row.

The age (or its log) `y` has `z = a*y + b`, `a > 0`, where `z` has a fixed
density `g` with distribution function `G` and `S = 1 - G`. For the four laws

| Law | `log g(z)` | `rho = (log g)'` | Families |
|---|---|---|---|
| normal | `-z^2/2 - log(2 pi)/2` | `-z` | Normal, LogNormal |
| logistic | `-z - 2 log(1 + e^-z)` | `-tanh(z/2)` | Logistic, LogLogistic |
| smallest | `z - e^z` | `1 - e^z` | Gumbel, Weibull |
| largest | `-z - e^-z` | `-1 + e^-z` | GumbelLEV |

These two facts are all that is used of `g`, but for the constants:

- **(F1)** `log g` is concave: `rho` never rises.
- **(F2)** its mode is at `z = 0`: `rho >= 0` before 0 and `rho <= 0` after.

`y` is shifted and scaled so that every *finite* `p, q, l, r` is in `[0, 1]`,
with 0 and 1 among them. Then `(a, b)` ranges over the half-plane `a > 0`, and

    L(a, b) = sum over rows of n * share,

    share = log( mass[p, q] / mass[l, r] )      for a range,
    share = log( a g(a x + b) / mass[l, r] )    for an exact failure,

with `mass[u, v] = G(a v + b) - G(a u + b)`. (The scaling and the log of the
age add a constant that no parameter changes.)

Write `psi(y) = log g(a y + b)` and `s(y) = psi'(y) = a rho(a y + b)`. By (F1)
`s` never rises. A mass is `a` times the integral of `e^psi`, so

    share = - log( integral of e^(psi(y) - psi(x)) over [l, r] )    (exact)     (1)

    share = - log( 1 + J_left/J + J_right/J )                       (range)     (2)

where `J, J_left, J_right` are the integrals of `e^psi` over `[p, q]`, `[l, p]`
and `[q, r]`. Both follow from `mass[l, r]` being the sum of its parts.

**A range has `share <= 0`** always. (3)

The mirror image `y -> 1 - y`, `z -> -z` swaps `G` with `S`, `[p, q]` with
`[1 - q, 1 - p]`, the smallest and the largest law, and `b` with `-(a + b)`. So
what holds on one side holds on the other.

## 2. The four regions cover the half-plane

With numbers `0 < a0 < A` and `Z > 0`:

| Region | Where |
|---|---|
| steep | `a >= A` |
| upper tail | `a <= A`, `b >= Z` |
| lower tail | `a <= A`, `a + b <= -Z` |
| strip | `a <= a0`, `-Z - a0 <= b <= Z` |
| main | `a0 <= a <= A`, `-Z - a <= b <= Z` |

Take any `(a, b)` with `a < A`, in neither tail. Then `-Z - a < b < Z`. If
`a >= a0` it is in main. If not, `-Z - a0 < -Z - a`, so it is in the strip.

`A, Z, a0` are chosen by trying: the argument needs only that the ceilings of
the outer regions, for the values taken, are below `L0 + 1e-6`.

## 3. Main: triangles (`ceilings`, `solve`)

**(4)** `log mass[u, v]` is concave in `(a, b)`. The mass is the integral over
`z` of `g(z)` times the indicator of `a u + b <= z <= a v + b`. For `u, v`
fixed, both are log-concave in `(z, a, b)` together: `g` by (F1), the indicator
because the set is convex. Integrating one variable out of a log-concave
function leaves a log-concave one (Prekopa). The same for an infinite `u` or
`v`.

**(5)** `log(a g(a x + b))` is concave in `(a, b)`: `log a` is, and `log g` of
something linear is.

So each share is `C1 - C2` with `C1` and `C2` concave. On a triangle `T` with
corners `v1, v2, v3` and any point `c` of it:

- `C1(v) <= C1(c) + grad C1(c) . (v - c)` for all `v`: the tangent plane.
- `C2(v) >= ` the plane through `C2(v1), C2(v2), C2(v3)`, for `v` in `T`.

Hence on `T` the share is at most the first plane less the second, which is
linear. For a range it is also at most 0, by (3); one of the two is taken for
the whole triangle. The sum over rows is linear, so it is highest at a corner:

    L <= max over the corners of  sum n * (the row's plane at that corner).     (6)

`solve` starts from triangles that cover main, drops those whose ceiling is
below the best value found plus 1e-6, and halves the others at their longest
edge. The halves cover what they came from. When none is left, main is done.
If a higher value is met on the way it takes the place of `L0`, which only
raises what the other regions have to stay below.

## 4. Steep: `a >= A`

Let `m = -b/a`, the age where `z = 0`: the mode. The line of all `m` is cut into
cells `[m1, m2]`.

### 4a. Two lemmas (`steep`)

Constants: `lamS = g(0)/S(0)`, `lamG = g(0)/G(0)`, and
`K = g(0) / min(g(-1), g(1))`.

| Law | `lamS` | `lamG` | `K` |
|---|---|---|---|
| normal | 0.79788 | 0.79788 | 1.64873 |
| logistic | 0.5 | 0.5 | 1.27155 |
| smallest | 1 | 0.58197 | 2.0511 |
| largest | 0.58197 | 1 | 2.0511 |

(`lam` rounded down, `K` up.)

**Lemma 1.** An exact failure at `x` with `x - l >= d` and `r - x >= d`, `d > 0`,
has `share <= log K + log max(a, 1/d)`, wherever the mode is.

*Proof.* From `z = a x + b` go `w = min(a d, 1)` towards the mode. That stretch
is inside the window. If it does not reach the mode, `g` only rises along it,
so `g >= g(a x + b)` there. If it does, it stays within 1 of the mode, where
`g >= g(0)/K >= g(a x + b)/K`. So the window's mass is at least
`w g(a x + b)/K`, and the density over it at most `a K / w = K max(a, 1/d)`.

**Lemma 2.** Take a row with `p > l` and a mode `m < p`, and any `D` with
`0 < D <= min(p - m, p - l)`. Then

    share <= - lamS a D                                          for a range,
    share <= log K + log max(a, 1/d') - lamS a D / 2             for a failure,

with `d' = min(D/2, r - x)`, if that is above 0. The mirror image, with `lamG`,
holds for `q < r` and `m > q`.

*Proof.* `mass[p, q]/mass[l, r] <= S(p)/S(l)`, where `S(y)` is short for
`S(a y + b)`: multiplied out, it says `S(p) S(r) <= S(q) S(l)`, which holds as
`S(r) <= S(q)` and `S(p) <= S(l)`. The hazard `g/S` of a log-concave density
never falls, so it is at least `lamS` for `z >= 0`. Between `max(l, m)` and `p`
`z` covers at least `a D`. So `S(p)/S(l) <= e^(-lamS a D)`.
For a failure let `t = x - D/2`. The share is the density at `x` over
`mass[t, r]`, times `mass[t, r]/mass[l, r]`. Lemma 1 on the window `[t, r]`
bounds the first, and the first part of this lemma, with the range `[t, r]` and
`D/2`, the second.

**For all `a >= A` at once.** On a cell `[m1, m2]`, a row with `p > m2` has
`p - m >= p - m2`, so `D = min(p - m2, p - l)` will do for the whole cell; the
same with `m1` on the other side. A row with neither has 0 (range) or lemma 1
(failure). A failure may take lemma 1 in any case, whichever is lower at `A`.
The sum of the bounds, as a function of `a`, has a slope of at most
`N/a - E`: `N` counts the exact failures, and `E` sums `n lam D` (halved for
failures) over the rows that took lemma 2. If `A E >= N` it does not rise for
`a >= A`, and its value at `A` is a ceiling for all of them. If not, the cell
has none, and `A` is doubled.

### 4b. The sweep, an octave at a time (`sweep`)

Lemma 2 gives away a lot, and main would have to go out to its `A`. So `A` is
brought down again: for `A <= a <= A2 = 2A` and `m1 <= m <= m2`,

**(7)** a row with `p > l` and `p > m2` has, with `c = max(l, m2)`,

    share <= the same row's share of the window [c, q], at a = A and m = m2.

*Proof.* `[c, q]` lies inside `[l, r]`, so the share of it is no smaller. By (1)
and (2) it is `-log` of an integral of `e^(psi(y) - psi(x))` over `[c, x]`, or
of 1 plus the ratio of `e^psi` over `[c, p]` to that over `[p, q]`. For `y` and
`y'` with `m2 <= y <= y'`,

    psi(y) - psi(y') = log g(a (y - m)) - log g(a (y' - m)).

- It does not fall as `a` rises. Its derivative in `a` is
  `h(y - m) - h(y' - m)` with `h(t) = t rho(a t)`. For `t >= 0`, `rho(a t)` is
  at most 0 and never rises, so `h` never rises.
- It does not fall as `m` falls. Its derivative in `m` is
  `-a rho(a (y - m)) + a rho(a (y' - m)) <= 0` by (F1).

So over the cell it is lowest at `a = A`, `m = m2`. That makes the integral in
(1) lowest there. In (2), measured from `psi(p)`: the part over `[c, p]` is
lowest there, and the part over `[p, q]`, where the difference has the other
sign, is highest. Either way the share is highest there.

The mirror image holds for `q < r`, `q < m1`. A row with neither has 0 or lemma
1 with `a = A2`; a failure may take lemma 1 in any case.

The outermost cells reach to infinity. In the one below 0, no row has `q < m1`,
so its ceiling uses only its upper end `m2`, and holds for every `m <= m2`. The
same above 1. (The code gives those ends as -1e6 and 1e6. The number is not
used.)

## 5. A share when the slope is known (`by_slope`)

Suppose that on a cell of parameters

- `s(y) <= H` for `y >= 0`, and `s(y) >= Lo` for `y <= 1`; as `s` never rises,
  bounds at `y = 0` and `y = 1` are enough;
- `s(y) <= hi(T)` for `y >= -T`, and `s(y) >= lo(T)` for `y <= 1 + T`, for some
  `T >= 0`.

Write `area(s, d)` for the integral of `e^(s t)` over `0 <= t <= d`.

**(8)** `psi(p) - psi(y)` is the integral of `s` from `y` to `p`. So

- for `y < p`: `psi(y) - psi(p) >= -H (p - y)`. The integral of
  `e^(psi - psi(p))` over `[l, p]` is at least `area(-H, p - l)` if `l` is
  finite. If not, at least the part from `-T`: `area(-hi(T), p + T)`.
- for `y > q`: `psi(y) - psi(q) >= Lo (y - q)`. Over `[q, r]` it is at least
  `area(Lo, r - q)`, or `area(lo(T), 1 + T - q)` if `r` is infinite.
- on `[p, q]`: measured from `psi(p)` at most `area(H, q - p)`, and `-1/H` for
  an infinite `q` if `H < 0`; measured from `psi(q)` at most `area(-Lo, q - p)`,
  and `1/Lo` for an infinite `p` if `Lo > 0`. Otherwise no bound: infinity.

With `left` and `right` the lower bounds for the two sides (each the best over
several `T`), (1) and (2) give

    share <= - log(left + right)                                   (exact)
    share <= - log(1 + left/area(H, q-p) + right/area(-Lo, q-p))   (range)

## 6. The strip: `0 < a <= a0`, `b1 <= b <= b2` (`strip`)

Main ends at `a0`, and the cells here are in `b`.

**Slopes.** For `y <= 1 + T`, `a y + b <= a0 (1 + T) + b2`, so
`rho(a y + b) >= rho(b2 + a0 (1 + T))`. With `0 < a <= a0`:
`lo(T) = min(0, a0 rho(b2 + a0 (1 + T)))`. For `y >= -T`:
`hi(T) = max(0, a0 rho(b1 - a0 T))`. Then (8).

**Masses,** for rows with an open side; a share takes the lower of the two. For
every `y` in `[0, 1]`, `b1 <= a y + b <= b2 + a0`. So with
`G1 = G(b1)`, `G2 = G(b2 + a0)`, `S1 = S(b1)`, `S2 = S(b2 + a0)`:
`G1 <= G(y) <= G2` and `S2 <= S(y) <= S1`. And `mass[p, q] <= a0 (q - p) gmax`,
an exact density at most `a0 gmax`, with `gmax = g(0)`. Below, `small` is the
log of that.

| `l` | `r` | found failed (`p = -inf`) | running (`q = inf`) | the others |
|---|---|---|---|---|
| open | open | `log G2` | `log S1` | `small` |
| open | finite | 0 | (`q = r`, among the others) | `small - log G1` |
| finite | open | (`p = l`, among the others) | 0 | `small - log S2` |

(The window's mass is 1, `G(r) >= G1`, or `S(l) >= S2`.)

## 7. The tails: `b >= Z`, `a <= A` (`tail`)

The other tail is the mirror image. Here the cells are in
`h = -s(0) = -a rho(b)`, which is at least 0 as `b >= Z > 0`: `h1 <= h <= h2`,
the last with `h2` infinite.

`a = h/|rho(b)| <= h2/|rho(Z)|`, as `|rho|` never falls after 0. So
`a <= amax = min(A, h2/|rho(Z)|)`.

**Slopes.** `s(y) <= s(0) = -h <= -h1` for `y >= 0`: `H = -h1`. Below, for
`y <= 1 + T =: Y`, where `s(y) >= s(Y)`:

| Law | `s(Y)` | so `lo(T)` |
|---|---|---|
| normal | `-h - a^2 Y` | `-h2 - amax^2 Y` |
| logistic, largest | at least `-a`, as `rho > -1` | `-amax` |
| smallest | `a - (h + a) e^(a Y)`, from `a e^b = h + a` | `amax - (h2 + amax) e^(amax Y)` |

(The last falls with `h`, and with `a`: its derivative is
`1 - e^(aY) - (h + a) Y e^(aY) <= 0`.) No bound on the slope below `y = 0` is
used: `hi(T)` is infinite for `T > 0`. Then (8).

**Masses,** for rows with `l` infinite. The window has at least `G(Z)`, as
`a r + b >= Z`. A unit found failed has at most 0. A range with `p` finite has
at most `S(a p + b) <= S(Z)`: `log S(Z) - log G(Z)`. A failure has a density of
at most `amax g(Z)`, as `g` falls after 0: `log amax + log g(Z) - log G(Z)`.

## 8. What follows

If all ceilings are below `L0 + 1e-6`, then `L < L0 + 1e-6` everywhere. Two
things follow, and nothing else is used for them:

- The fit is within 1e-6 of the highest value.
- No limit law is above `L0 + 1e-6` either, as a limit law's value is a limit
  of values of `L`. So this does not need `B` from anywhere else.

## 9. What is left out

- **Ranges that only touch at one age.** If every range that ends or starts
  inside its window can be explained by failures gathered on both sides of one
  age, no row loses anything as `a` grows there, and 4a has no ceiling. The
  code says `steep` and stops.
- **An exact failure at the end of its own window.** Lemma 1 needs `d > 0`.
  The same.
- **A fit next to `B`.** The nearer `L0` is to a limit law's value, the further
  out main has to go. The code gives up (`far`, or `budget` for the triangles).
- **That nothing reaches `B`,** when no fit does. Not tried here yet.

## 10. What this is not

- **Not a proof in floating point.** The inequalities are exact; the numbers
  are not. The triangles have an allowance of 2e-15 of each term's size; the
  other regions have none. The tangent plane's slope is worked out through
  logs and exponentials and can be off by more than that allowance. The
  special functions (`log_ndtr`) are taken at their word.
- **Read by a second reader**, who derived the ceilings alone first and then
  went through sections 1 to 8: right as stated. In the code the reader found
  two faults, both put right: for the smallest and the largest law `log G`
  (`log S`) stopped at -690.8, so that beyond `|z| = 691` the likelihood and the
  ceilings were far too low (18.96 came out as -1490; no sample was called
  proven because of it, but nothing in the argument ruled that out); and a cell
  whose ceiling is not a number passed. The tests of section 11 could not see
  the first, as the 80 digits stopped at `|z| = 300` too.
- **The Normal has a second, whole treatment** in `normal.md`, with the two cases
  left out here.

## 11. Tests (they can show an error, and prove nothing)

`check_far.py` and `check_triangles.py` draw data and parameter points, and
compare `L` with the ceiling of the cell the point is in. Points that come out
above it, and the nearest two, are worked out again in 80 digits. On about 8
million points in these regions nothing is above its ceiling by more than
rounding (4e-8). An earlier version was wrong in the slope of the tangent plane
far out, and this is how it was found.

On samples of `samples.py`, fits that SurPyval calls "verified":

| | 3 to 40 units | 3 to 8 rows of every kind |
|---|---|---|
| fits | 2,266 | 6,070 |
| proven the highest | 2,234 | 5,995 |
| a higher peak found, and proven | 0 | 1 |
| not finished: triangles / far out / touching | 29 / 3 / 0 | 33 / 4 / 37 |
| triangles, median and 99% | 1,400 and 39,000 | 1,300 and 41,000 |

(The code of that run had `area` cut off at `e^700` in an upper bound too,
which is the wrong way round there. It is put right here. It could change a
share by 1e-300 at most.)

A grid search on 4,078 of the proven samples found nothing higher than the
proven value.

## Files

- `normal.md`, `normal.py`, `check_normal.py`: the Normal, whole; `certify.py`,
  `check_certify.py`: the same in ball arithmetic.
- `laws.md`, `certify_laws.py`, `check_laws.py`: the logistic and the smallest-value law
  (Logistic, LogLogistic, Weibull, Gumbel, GumbelLEV), whole, in ball arithmetic.
- `ceiling.py`: the ceilings, and `solve`.
- `example.py`: a LogNormal with two peaks.
- `samples.py`: the random samples.
- `check_far.py`, `check_triangles.py`: the tests above.
