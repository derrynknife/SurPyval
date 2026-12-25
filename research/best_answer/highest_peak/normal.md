# The Normal, whole

`notes.md` covers the half-plane with triangles and says nothing in two cases,
and "no best answer" was not proven there. This is a second way, for the Normal
(and the LogNormal) only. It closes both. `normal.py` has a function for each
section, by the name given. The setting, `L`, `share`, the mirror image and the
scale (every finite age in `[0, 1]`) are those of `notes.md`, section 1.

`G`, `S = 1 - G` and `g` are the standard normal's. `hz(z) = g/S`, the hazard.
Facts used of it: it rises; `z < hz(z)`, and `hz(z) < z + 0.8` for `z >= 0`;
`hz(0) = 0.79788...`, called `lam` below.

## 1. What is decided

A *limit law* is what `z = a*y + b` tends to at an edge of the half-plane:

| Law | Where | The likelihood there |
|---|---|---|
| one age | `a -> inf` | 0 if one age suits every row; `shares(u, v)` if ranges only touch, at `c`, `u` units below and `v` above; none otherwise |
| flat | `a -> 0`, `b` fixed | `(q-p)/(r-l)` a row (closed windows) |
| falls, rises | `b -> +-inf`, `h = a b` fixed, `a -> 0` | the exponential's, `e^(-h y)` cut to each window |

with `shares(u, v) = u log(u/(u+v)) + v log(v/(u+v))`. `B` is the highest of
these. Under an exponential law each share is concave in `h`: its second
derivative is `Var[y | range] - Var[y | window]`, and the variance of such a law
cut to a stretch depends on its length only and grows with it. So there is one
best rate each way, and the first peak in `h` is the highest.

The likelihood gets as near to `B` as you like, so

- a member with `L > B` or `= B`, and nothing above `L + 1e-6`: a best answer
  exists, and no other is better by more than that (`highest`);
- `L < B` for every member: there is no best answer (`none`).

**The two are not the same kind of statement.** "Nothing beats `B` by more
than `1e-6`" follows from ceilings alone, and leaves open that some member
reaches `B`. "Nothing reaches `B`" needs, next to the limit law itself, more
than a ceiling: there `L` comes as near to `B` as you like, and a ceiling with
any slack at all is above it. What it takes is the *sign of a slope*, down from
the edge, over a whole box that has the edge as a side (sections 3 to 6).

If `B` is infinite, no value is highest (`no limit`): an exact failure at an age
that suits every row. If `B = 0` and there is no exact failure, each share is
below 0 and `none` follows at once.

**Counts alone** (`counted`). In one window, take ranges that lie wholly on one
side or the other of some age: their shares are at most `shares(u, v)`, and any
other row's at most 0. Add up over the windows. If that sum is `B`, and some row
is left that every member gives a share below 0, no member reaches `B`.

**One window for all that touch** (`common`). Ranges that end at `c` (`u` units,
range `(p, c]`, window `(l, r]`) and ranges that start there (`v` units). A share
`P(l, c]/P(l, r]` only rises when `l` goes down, as `(x - e)/(y - e) <= x/y` for
`e >= 0`, `x <= y`, and when `r` comes down to an age not below `c`. The mirror
image holds for the others. So if some `(l*, r*]` has `l* <= l`, `r* <= r` for
all of the first kind and `l <= l*`, `r <= r*` for all of the second, then every
share is at most the one in that window, and

    L <= u log(P(l*, c]/P(l*, r*]) + v log(P(c, r*]/P(l*, r*]) <= shares(u, v).

Nothing beats `B`, and nothing reaches it if any of the steps is strict or
another row is there. If none is (two ranges that fill one window), every split
of it is some member's: the best answer exists, and there is a whole curve of
them. This is the everyday case of one truncation age for all, two intervals
and nothing else.

## 2. The charts

| Chart | Parameters | Where | Its edge |
|---|---|---|---|
| P | `a`, `b` | `a <= 8`, `-Z-a <= b <= Z` | `a = 0`: the flat laws |
| S | `a`, `beta = a c + b` | `8 <= a <= A` (from 1 if ranges touch), the same `b` | none |
| T | `h = a b`, `k = a^2` | `a <= A`, `b >= Z`, `h <= H` | `k = 0`: the exponential laws |
| T' | T of the mirror image | `a + b <= -Z` | `k = 0` |

and beyond them `a >= A` (section 7) and `h >= H` (section 8). `Z = 6`. In T the
density of `y` is `exp(-h y - k y^2/2)` up to a constant, and `b >= Z` says
`k <= h^2/Z^2`. So T is the region under a parabola, and its corner `h = k = 0`
is the flat law again. S has its cells slanted along the line where the mode
stays at one age `c`: the likelihood's ridge for a large `a`.

**The ceiling of a box**, in every chart: with centre `v0` and half-widths `R`,

    L(v) <= L(v0) + sum |dL/dv_i (v0)| R_i + Q/2,                            (1)

where `Q` is at least the second derivative of `L` along `v - v0`, at any point
between the two, for every `v` in the box. A box that fails is halved, on the
side that adds more to (1).

## 3. `Q` in T, and the slope down from the exponential laws (`tilt`)

Along a step `(dh, dk)` let `f(y) = y dh + y^2 dk/2`. For an exponential family

    d2 share = Var[f | range] - Var[f | window] <= Var[f | range],           (2)

0 for an exact failure. A variance is at most the square of the function's
whole change, over 4. For a range `[p, inf)`, with `t = y - p`: the density
falls at a rate of `H = h1 + k1 p` or more all along, so `t` is stochastically
less than an exponential of that rate, `E t^m <= m!/H^m`, and

    Var f <= E (al t + be t^2)^2 <= 2 al^2/H^2 + 12 al be/H^3 + 24 be^2/H^4,
    al = dh + p dk, be = dk/2.                                               (3)

A unit still running has another ceiling, `share <= -h (p - l)`, because the
log density falls at a rate of `h` or more; it is used near `h = 0`, where (3)
is of no use.

*Rows with no lower limit.* For `b >= Z` a unit found failed has at most 0, one
seen alive at most `log(S(Z)/G(Z))`, a failure at most
`log a + log g(Z) - log G(Z)`.

*The edge.* `dL/dk` in the box is at most its value at the centre and what it
can change. Its change is `Cov[y^2/2, f | range] - Cov[y^2/2, f | window]`. Both
covariances with `y` and with `y^2/2` are at least 0, for `y >= 0`, so the
difference is at most the larger; each is at most the product of the two spreads
(a quarter of the changes over a closed one, (3) for an open one). For a unit
running, `dL/dk <= 0` in any case. If the bound is below 0 all over
`[h1, h2] x [0, k2]`, then for `k > 0`

    L(h, k) < L(h, 0) <= B.                                                  (4)

This is strict, however near the edge. The *corner* box `[0, h2] x [0, k2]`
passes likewise when `dL/dh + max(dL/dk, 0) h2/Z^2 < 0`, since `k <= h h2/Z^2`.

## 4. `Q` in P and S (`plane`)

A row with a closed window has two bounds, and the lower is taken.

*Through the natural chart.* `h = ab` and `k = a^2` have second derivatives
`2 da db` and `2 da^2` along the step. With `f` as above, its slope in `y` is
`a (db + y da) + da (b + a y)`. Let `far` be the most `|db + y da|` is over the
window and the box, `zm` the most `|z|` is. Then

    d2 share <= 2 (r-l) |da| far + ((q-p) (a2 far + zm |da|))^2 / 4.         (5)

*Through its own concavity.* The log of the range's mass is concave in `(a, b)`.
So `d2 share <= -d2 log mass[l, r] <= (da/a1)^2 + far^2`, as
`-d2 log int g(a y + b) dy = E (dz)^2 - Var(z dz)`. For a window whose ends stay
at `zl <= -1` and `zr >= 1`, with `e = G(zl) + S(zr)` (`bend`),

    -d2 log mass <= (|zl| g(zl) dzl^2 + zr g(zr) dzr^2)/(1-e)
                    + ((g(zl) |dzl| + g(zr) |dzr|)/(1-e))^2.                 (6)

It is this one that makes S cheap: far ends count for nothing. A window with one
open side has `-(log S)''` between 0 and 1, or (6).

*The edge.* `dL/da` over a box that starts at `a = 0` is bounded in the same way.
If it is below 0 all over it, `L(a, b) < L(0+, b) <= B`.

## 5. A flat law with no slope (`Flat`)

When the middles of ranges and windows balance, `sum n (mean of window - mean
of range) = 0`, the first slope is 0 and section 4's edge fails. (Common: a
range in the middle of its window.) Then the second order decides. For closed
windows, from the flat law to `(h, k) = (a b, a^2)`,

    L - flat <= h c1 + k c2 + (1/2) sum n (Var[f | range] - Var[f | window]),
    c1 = sum n (E_w y - E_r y),   c2 = sum n (E_w y^2 - E_r y^2)/2

(means under the flat law, variances somewhere between). The density there is
within `e^(+-d)` of a flat one, `d = (|h| + k)` times the width, so a variance of
`y` is within `e^(+-d)` of `width^2/12`. The slope of `f` is in `a [b, b + a]`.
So `L - flat <= a S1(b) + a^2 S2(b)`, and rows with one open side add their
hazard times the distance to `S1`, all of it downwards. `S1 = 0` with `S2 < 0`,
or `S1 < 0` with `S1 + a0 S2 < 0`, settles the column `a <= a0` over a cell of
`b`, strictly; so does `a0 max(S1, 0) + a0^2 max(S2, 0)` less than what the cell's
`b` costs, if units seen from no age on and to no age give the flat law a best `b`.
The corner of T is done the same way with `k <= h^2/Z^2`; there units still
running take `h (p - l)` off `h c1`.

## 6. Ranges that only touch (`Touch`)

Let `c` be the age and `s = a c + b`. As `a` grows with `s` fixed, `L` goes to
`T(s) = u log G(s) + v log S(s)`, whose highest value, at `s*`, is
`shares(u, v)`. A range or window that ends at another age, `d` from `c`, lacks
`e(d) = G(s - a d)` (or `S(s + a d)` above). With `w` the mass the range or
window has in the limit (1, `G(s)` or `S(s)`):

- a range's end is a **loss**: `log(1-x) <= -x - x^2/2`, `x` all that it lacks over `w`;
- a window's end is a **gain**: `-log(1-x) <= x + x^2/(2(1-x))`;
- where range and window have the same `w`, `log((1-x')/(1-x)) <= -(x'-x) - (x'^2-x^2)/2`,
  as `x' >= x`: every later term is a loss too;
- a row whose window does not hold `c` has at most 0, and a loss
  `S(s + a q)/S(s + a l) (1 - ...)` if its range ends inside the window.

The first-order terms are added up for each end, those of second order for each
pair of ends; where the losses are the larger the sum is a loss, else a gain.

`L - T` is at most gains less losses. *For all `a >= a0` at once*: pick one loss,
`e(d)` or `e(d) e(d')`. A product of gains over it falls with `a` as soon as the
gains' `sum d_i hz(z_i)` is at least the loss's. By `z < hz(z) < z + 0.8` (`z >= 0`; here
all are at least 1) that is a condition linear in `a`: it holds from `a0` on if it
holds at `a0` and the gains' `sum d_i^2` is at least the loss's. So if the gains add up
to less than that loss at `a0`, `L < T(s) <= B` for all `a >= a0` (`under`).

*Where the nearest terms cancel at `s*` itself.* This is the common case of one
truncation age for everyone: each unit's window gains `e(d)`, and the `u` below
lose `e(d)/G(s*)`, `u/G(s*) = u + v`. Then the net gain at `s = s* + x` is at most
`c1 |x| e(d)`, and `T(s) <= B - c2 x^2`. As `c1 x e - c2 x^2 <= c1^2 e^2/(4 c2)`,
that gain joins the second order of its end, and the sign of the sum decides.

*Windows that agree on one side.* Let the ranges below `c` have windows from `l >= l*`
and those above from `l <= l*`. By "one window for all that touch" (section 1), each
share is at most what it is with its window begun at `l*`. Then the best shares below
and above are `P` and `1 - P`, `P = P(l*, c]/P(l*, inf)`, which add at most `B` whatever `s`
is. What is left are the gains of the windows' *upper* ends, each `1/(1 - e(l*))` times
what it was, less the losses of all other rows. A window that ends lacks
`e(q)/(1 - e(l*))` of the part from `l*` on, so its second order is counted with that,
not with `e(q)` alone (and that has to be at most a half; `e(l*)` is no part of it).
So the terms at `l*`, which cancel at `s*` to every order, are gone. The same with
the sides exchanged.

*Away from `s*`* the gains need only be less than `B - T(s)`, and they fall with
`a`. *If the gains win*, `L > B` at some member far out, by as little as 1e-20:
a best answer exists. It is shown by one such member (`above`), at `s*` or a
Newton step from it.

## 7. Beyond `a = A` (`cells`)

Over cells `[m1, m2]` of the mode `m = -b/a`, cut at every `p` and `q`, so that a
row lies wholly on one side. Mode above the row; the other side is the mirror
image. `D = min(m1 - q, r - q)`.

- **A range**, `D > 0`: the hazard is at least `max(lam, z)`, so
  `share <= -a^2 D (2(m1-q) - D)/2`, and `<= -lam a D`.
- **A failure with room** `r - x > 0`: towards the mode the density rises, so
  the window has at least `D/2` times its value half-way:
  `share <= log(2/D) - a^2 D (4(m1-x) - D)/8`. Also, going `min(1/a, r-x)`
  towards the mode, `share <= 1/2 + log max(a, 1/(r-x))`.
- **A failure at its window's own end**, `x = r`: no room, and the density there
  has no bound that does not grow with the mode's distance. Go the other way, by
  `w = min(x - l, 1/(a (1+y)))` with `y = a (m-x)`. Over it the density falls by
  at most `e`, because `y/(1+y) + 1/(2 (1+y)^2) <= 1`. So

      share <= 1 + log max(1/(x-l), a + a^2 (m2-x)).                         (7)

*For all `a >= A`*: (7) grows like `2 log a` at most, the one before it like
`log a`; the losses above fall like `a^2` or `a`. The sum of the slopes at `A`
settles it. *The cell out to `m = inf`*: (7) grows with `m` like `log m`. A
range with the bound in `a^2` falls at `a^2 D`, a failure with the first bound at
`a^2 D/2`, and the bound `-lam a D` does not change with `m`. So the sum does not
rise if `A sum n D' >= ` the number of failures at their own ends, `D'` being `D`,
`D/2` or 0 for these. *An octave* `A <= a <= 2A` uses gains at `2A`, losses at `A`,
and inequality (7) of `notes.md`; it brings `A` down again.

With ranges that touch, modes within half the nearest distance of `c` are left
to section 6.

## 8. Beyond `h = H` (`far_tail`)

`b >= Z`, `a <= A`. As in section 7 with the rate `h`: a range has `-h (p-l)`, a
failure `log(2/D) - h D/2` with `D = x - l`, and at its own end, where
`a (1 + z) = (h + k x)(1 + 1/z)`,

    share <= 1 + log max(1/(r-x), (h + k x)(1 + 1/Z)),   k <= min(A^2, h^2/Z^2).

Rows with no lower limit as in section 3, at `z >= h/A`. The sum does not rise
with `h` if twice the number of failures at their own ends is at most `H` times
the rate lost.

## 9. In ball arithmetic (`certify.py`)

`normal.py` is ordinary floating point and passes a box with no allowance, so it
shows the argument and is no certificate. `certify.py` is one. It is a separate
program: it takes from `normal.py` only hints (a good member, how far out to go,
the rate of the best exponential law), and a wrong hint can only make it fail.

- Every number is a ball that holds the exact one (Arb, through `python-flint`,
  220 bits), from the ages and their logs on. `x < y` counts only if it holds
  for every pair of points of the two balls.
- What has to be *equal* is not left to balls: ages are compared as given; the
  first slope `c1`, equal distances from a touching age and shares that cancel at
  `s*` are worked out in whole numbers and fractions (for a LogNormal: a sum of
  logs is 0 if the product is 1).
- Boxes are halved at a number both halves share, so that they cover what they
  came from.
- `B` need not be known to the last digit. A law's own value at the hint's rate is
  a lower bound of it, and below that, or down from an edge, is below `B`. For
  `highest`, the exponential laws of every rate are shown to lie under the best
  member too, by cells in `h` alone, and the flat and one-age laws one by one.

*What it costs*: about half a second for 2 to 8 rows and 1.3 for 3 to 40 units
(medians; section 10), some two to five times what `normal.py` takes. Most of it is the
error function. Interval arithmetic is the honest way here, not an allowance: the
strict statements have no margin an allowance could be taken from.

## 10. A table

Samples of `samples.py` with numbers from 10,001 on, fixed before any of them was
looked at, Normal and LogNormal (`table.py`): `ordinary` 10001 to 10352, `small`
and `odd` 10001 to 13500. All in ball arithmetic. Four of them were open at first; each
showed a kind of its own (a tie at the corner of the flat law; ranges that fit one
window; one window filled by two ranges; counts that the flat law meets), and has an
argument above now. The table is the run after that. Of 1,772 more (`small` and `odd` from
50000) three were open, for want of a second-order loss to hold gains against, of windows
that agree on one side, and of counts that an exponential law meets in an open window. All
three are in now.

| | ordinary (3 to 40 units) | small (2 to 5 rows) | hard (3 to 8 rows of every kind) |
|---|---|---|---|
| samples | 100 | 1,000 | 1,000 |
| settled at once, without a box | 0 | 356 | 113 |
| of these: no upper limit | 0 | 173 | 48 |
| settled by ceilings | 100 | 643 | 887 |
| **open** | **0** | **0** | **0** |
| a best answer exists | 97 | 460 | 769 |
| nothing reaches the limit law | 3 | 366 | 183 |
| boxes, median and 99% | 1,054 and 3,886 | 1,126 and 9,759 | 1,175 and 6,568 |
| seconds, median, 99%, most | 1.3, 8.2, 8.3 | 0.4, 5.5, 13 | 0.4, 4.2, 13 |

(One `small` sample says nothing at all: its unit's range fills its window.) In one
sample the best answer lies far out, above the limit law by next to nothing.

## 11. What is shown, and what is not

- *Closed*: ranges that only touch; a failure exactly at its own window's end;
  "nothing reaches `B`", strictly; rounding.
- *Not covered*: a slope that is exactly 0 at the best *exponential* law, or a
  second order that is 0 as well at the flat one. Such a sample ends `open`, when
  its budget of boxes is spent. So does one whose best member is above `B` by next to
  nothing (1e-9 of it).
- `highest` allows another member to be better by up to 1e-6. It does not say
  that the maximum is at one place.
- `Arb` is taken at its word, and so is Python.
- `check_normal.py` and `check_certify.py` put random members against every bound
  of the two programs, the second also false claims, which it has to refuse. They
  found no fault in the bounds as they are now. But three bounds of `normal.py` and four places
  of `certify.py` were too low or too bold at first where the random members did
  not come near, and were found by reading the code against this page. That is a
  reason for a second reader, not for trust in the tests.
