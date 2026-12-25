# The logistic and the smallest-value law, whole

The same as `normal.md` for the other families: Logistic and LogLogistic;
Gumbel and Weibull; GumbelLEV. What is decided, `B`, the counting, "one window
for all that touch", and the ceiling of a box (its (1)) are word for word those
of `normal.md`, sections 1 and 2, and are not repeated. `certify_laws.py` works
in ball arithmetic from the start: there is no floating-point version.

`rho = (log g)'`, `kappa = -rho'`, `hS = g/S`, `hG = g/G`. `hS` rises and `hG`
falls, for any log-concave law.

| | logistic | smallest-value, `w = e^z` |
|---|---|---|
| `G`, `S`, `g` | `1/(1+e^-z)`, `1/(1+e^z)`, `G S` | `1 - e^-w`, `e^-w`, `w e^-w` |
| `rho`, `kappa` | `S - G`, `2 G S <= 1/2` | `1 - w`, `w` |
| `hS`, `hG` | `G`, `S`: at most 1, at least 1/2 past the mode | `w`; `w/(e^w - 1)`: at most 1, at least 0.5819 below the mode |
| `-(log S)''`, `-(log G)''` | `g <= 1/4` | `w`; at most 1/2 |

The logistic is its own mirror image. The mirror image of the smallest-value law
is the largest-value one, so a GumbelLEV is mirrored to a Gumbel first, and the
smallest-value law's lower tail is the largest-value law's upper one.

## 0. Units that cancel (`cancelled`)

A unit found failed in `R`, seen in `W`, has the share `P(R)/P(W)`. If another is found failed in `W`,
seen in `V`, the two together have `P(R)/P(W) P(W)/P(V) = P(R)/P(V)`: one unit, found in `R`, seen in `V`.
So where one unit's range is another's window they are put together first, as many times as there are of
both, until there is no such pair. The likelihood is the same number at every member. It does more than
save time: two ranges that touch, with other rows whose losses such a pair cancels to every order, leave
nothing for the slopes at the edge to decide on, while what is left may be a case settled by section 1 of
`normal.md` (`small` 42623: every row left has one window, so the best answer is reached, on a whole curve).
About one in seven of the small and odd samples has such a pair.

If the units left name one age only, `c`, the likelihood depends on `z` at `c` alone (`one_age`): with a failure at
`c` there is no limit, as `a` grows with `z` held; with units on both sides the best share is reached, on a whole
curve; with units on one side it is 1, and not reached.

## 1. The charts

| Chart | Parameters | Where | Its edges |
|---|---|---|---|
| P, S | as in `normal.md` | `-Zl-a <= b <= Zu` | `a = 0`: flat |
| T1 | `a`, `eps = e^-b` | logistic, both tails; smallest-value, lower tail: `b >= Zl` | `eps = 0`: the exponential law of rate `a`; `a = 0`: flat |
| T2 | `h = a e^b`, `a` | smallest-value, upper tail: `b >= Zu` | `a = 0`: the exponential law of rate `h`; corner: flat |

In these the likelihood is smooth up to the edge, which is what makes the last
strip finite. `Z` is 2, and 1.5 for `Zu` of the smallest-value law, or 3.25 if some
unit is seen from no age on (section 4).

Take a density `e^(psi(y))` inside a window (constants cancel), and a step of the
two parameters. With `f` the first and `X` the second derivative of `psi` along it,

    d2 share = E[X | range] - E[X | window] + Var[f | range] - Var[f | window]
             <= (change of f over the range)^2/4 + (change of X over the window).    (1)

A function's change over a stretch is at most its length times the most its slope
in `y` is. A row's share is also at most 0 if it is a range, and that is taken where
(1) gives more: for a window that lies all above the mode of a smallest-value law
the bounds are huge and the share is next to 0.

The slopes at an edge change over a box by the same rule: `E[f1' | range] -
E[f1' | window] + Cov[f1, f | range] - Cov[f1, f | window]`, `f1` being the
derivative for that parameter, each covariance at most a quarter of the product of
the two changes. An edge passes if the slope down from it is below 0 all over the box.

## 2. P and S (`plane`)

`psi = log g(a y + b)`, `f = rho dz`, `X = -kappa dz^2`, `dz = da (y - c) + dbeta`.
With `far` the most `|dz|` is, and `k, k', r` the most of `kappa`, `|kappa'|`,
`|rho|` for `z` in the window and the box:

    (1) <= ((q-p)(k a2 far + r |da|))^2/4 + (r-l)(k' a2 far^2 + 2 k far |da|).

By the rows' own concavity: at most `(da/a1)^2 + E[kappa | window] far^2`. For the
smallest-value law `E[w | window] <= w(l) + 1`: beyond `z(l)`, `w` is an exponential
beyond `w(l)`, and cutting it off above only lowers its mean. For a window whose
ends are far out (`|z| >= 1.32`, where `|g'|` falls outwards) as in `normal.md` (6),
with `|g'|` in the place of `|z| g`. A window with one open side:
`-(log S)''` or `-(log G)''` of the table.

## 3. T1 (`tail1`)

With `x = eps e^(-a y)`: `psi = -a y - phi(x)`, `phi = 2 log(1+x)` for the logistic,
`x` for the largest-value law. `S = x e^(-s(x))` with `s = log(1+x)`, or
`-log((1 - e^-x)/x)`, whose slope is between 0 and 1/2 and whose second derivative is
between -1/12 and 0. `-log G = log(1+x)`, or `x`. So the share of every kind of row is

    [log a + log int over the range of e^psi]  or  [log of one end's S or G]
    less  [the same of the window],

smooth in `(a, eps)` but for `log a` and `log eps`, which only help a ceiling (their
second derivatives are below 0). `dx = u (deps - eps y da)`, `d2x = u (-2 y da deps +
eps y^2 da^2)`, `u = e^(-a y)`. That gives `f`, `X` and their slopes in `y`.

A row that has `log eps` left (a unit seen from no age on that was alive at some age)
rules the exponential law out, one that has `log a` left the flat law.

## 4. T2 (`tail2`)

`psi = a y - h J(y)`, `J = (e^(a y) - 1)/a`: slope in `y`: `a - h e^(a y)`.
`f = y da - J dh - h J_a da`, `df/dy = da - e^(a y) dh - h y e^(a y) da`;
`X = -2 J_a da dh - h J_aa da^2`, `dX/dy = -2 y e^(a y) da dh - h y^2 e^(a y) da^2`.
`S(p)/S(l) = e^(-h (J(p) - J(l)))`, so a unit still running has a share that is
smooth, and falls with `a` by at least `h (p^2 - l^2)/2`.

A unit seen from no age on has `w >= w0 = max(e^Z, h1/a2)` at every age: found failed
it has at most 0, seen alive at most `-w0 - log(1 - e^-w0)`, failed at a known age at
most `log a + log w0 - w0 - log(1 - e^-w0)`. That gives away `e^-w0` a unit, which is
6.6e-12 at `Z = 3.25`.

The corner passes if `dL/dh + max(dL/da, 0) e^-Z < 0` in it, as `a <= h e^-Z`.

## 5. A flat law with no slope (`Flat`)

With `c1, c2` as in `normal.md`, and `up`, `dn` what units still running and units
found failed add up to (`n` times the distance from the window's end to the range):

    slope at a = 0:  S1 = -rho c1 - up hS(b) - dn hG(b)
      logistic:        G (c1 - up) - S (c1 + dn)
      smallest-value:  w (c1 - up) - (c1 + dn) + dn (1 - w/(e^w - 1)),  the last part rising with w, and at most dn w/2.

`hG` is taken at `b`, not at `a y + b`: `a^2 dn max(-(log G)'')` more, which is at most
`kappa/2` and `1/2` in both laws. Whether `c1 - up` and `c1 + dn` are 0 is told exactly (for ages in logs: a product of
powers is 1). The second derivative in `a`, for `a <= a0`, has `f = rho y` with a slope in
`y` between `rho - kappa a0` and `rho`, and `kappa y^2` for `X`. The density is within `e^(+-d)` of a
flat one, `d = a0 |rho|` times the width, which will do for the means of `y^2`. For the variances (`spread`): it is
within `e^(+-c w^2/8)` of an exponential one, `c <= kappa a0^2` being its log's curvature, and an exponential law
of rate `v` on a stretch `w` has the variance `w^2 (1/12 - (v w)^2/240 + ...)`: at most the flat one's, and less by a
second order only. The cells of `b` reach to both
infinities, but for the smallest-value law's upper one, which is T2's corner. There, along `t (h, a)`,
`0 < h <= h0`, `a/h` in a cell `[r1, r2]` of `[0, e^-Z]`, `E = e^a`: the slope at the flat law is at most `h (c1 - up) - a c1`;
`J_a` is between `y^2/2` and `E y^2/2`, `J_aa <= E/3`; the slope of `f` in `y` is between `-h (E (1+a) - r1)` and `-h (1 - r2)`;
and with `M` the mean of `y^2` under the flat law,

    2 (L - flat) <= 2 h (c1 - up) - 2 a c1 + h^2 sum n [ (E(1+a) - r1)^2 V(range) - (1-r2)^2 V(window) ]
                    + h a C + h a^2 E N/3,   C = sum n [ E e^d M(window) - e^-d M(range) ].

If `c1 <= up` the first two are at most 0 together. If `h0 C <= 2 c1` the terms in `a` are too; if not, `a C <= h r2 max(C, 0)`.

## 6. Beyond `a = A` (`cell`, `before`)

Over cells of the mode as in `normal.md`, section 7, with these bounds. Row below the
mode, the other side mirrored; `D = min(m1 - q, r - q)`:

- **A range**: `share <= -log G(c)/G(q)`, `c = min(r, m1)`, at `a = A`.
- **A failure with room**: `share <= log(2/D) - [log g at D/2 towards the mode - log g(x)]`,
  and `<= log K + log max(a, 1/(r-x))`.
- Both also have (7) of `notes.md`, which holds for every `a >= A`, not only up to `2A`.
- **A failure at its window's own end**, `x = r`: as `hG <= 1`, and `hG >= lam` below the
  mode, `share <= log a - log(1 - e^(-lam a (x-l)))`. The same for the logistic on the
  other side. **At its window's start in the smallest-value law** (a GumbelLEV with `x =
  tr`) the density grows like `e^z`:

      share <= log a + a (x - m1) - log(1 - e^(-a (r-x))).                       (2)

*For all `a >= A`*: each loss above is an integral over a stretch of `a` times
something that rises with `a`, so `loss(a) >= (a/A) loss(A)` and `a loss'(a) >= loss(a)`. If
the losses at `A` add up to more than (number of rows with a `log a`) + `A` times (sum of the
distances in (2)), the sum falls from `A` on. *Out to `m = -inf`*: (2) grows by `a` per unit of
distance and each loss above the mode by at least `a` times itself, so losses of 1 for each
such failure are enough.

`before` does the tail `b >= Z` for the last octaves of `a` with the same cells. `left` does the same for chart S:
in an octave of `a` only the stretches of the mode that these cells do not settle are searched by boxes. (At `a` = 200 the
smallest-value law's `e^z` leaves no digits, at 220 bits, over most of the chart.)

**No upper limit.** In (2) the gain is linear in `a`, and so is what a row *below* the mode
loses (`G` falls like `e^z`); a row above it loses doubly exponentially. So put the mode at the
latest start `c` of a range that starts inside its window. If

    sum n (x - c) over failures at their windows' own starts x > c,  less
    sum n (min(c, r) - q) over the rows with q < r, q < c

is at least 0, `L` grows without end (like `a` times it, or like `log a` if it is 0): the
data have no best answer, though no age explains every row. (Example: a Gumbel, one failure
at 5 seen from 5 on, one unit found failed at 3 seen up to 6: `L` = 4.1, 14, 50, 176 for `a` =
5, 20, 80, 300 on the scale where 3 to 6 is 0 to 1.)

## 7. Beyond `h = H` in T2 (`far_tail`)

`J(p) - J(l) >= p - l`. A range: `-h (p-l)`. A failure inside its window, if `h D >= 2`:
`log h - h D - log(1 - e^(-h D))`, as `a x` is made up for by `h (J(x) - J(l))`. At its window's
start: `log h + a x - log(1 - e^(-h (r-x)))` with `a <= min(A, h e^-Z)`.

## 8. Ranges that only touch (`Touch`)

`T(s) = u log G(s) + v log S(s)`, losses and gains as in `normal.md`, section 6. The terms are
simpler: with `e(d) = G(s - a d)` or `S(s + a d)`, `e(d) <= e^(-(a d -+ s))`, and `e(d)` over that
rises with `a`. So a product of gains over a loss `e(D)` is at most its value at `a0`, for all
`a >= a0`, if the gains' distances add up to `D` or more: compared exactly. The smallest-value
law's `S(s + a d) = e^(-e^(s + a d))` falls doubly exponentially: as a gain it is held at its value at
`a0`; as a loss it only counts against gains of its own kind, farther out.

The second order, and windows that agree on one side, are as in `normal.md`.

A row whose window does not hold `c` loses `G(q)/G(l) >= e^(-a (q-l))` (`(1 - e^-w)/w` falls). For the smallest-value law
and a window above `c` it is `S(q)/S(l) = e^-(w(q) - w(l))`, less the window's end, which as a loss counts against
doubly-exponential gains from ends no nearer than `q`: `w(q) - w(l)` grows no faster with `a` than theirs.

## 9. A table

12,600 samples of `samples.py`, 2,520 of each family, with numbers fixed before any of them was looked
at, in ball arithmetic, at most 200,000 boxes each: `ordinary` (3 to 40 units) 40001 to 40700 and 90001 to
90140, `small` (2 to 5 rows) and `odd` (3 to 8 rows of every kind) 40001 to 43500, 60001 to 61400, 90001 to 92100
and 110001 to 111400. All with the program as it is now, and none is open. Three were when they were first met, each
for a reason of its own: units that cancel (section 0; `small` 42623), a best member that the search for a start had
missed (`small` 60678; it now climbs from the member that `above` finds), and windows that agree on one side
(`odd` 90235; `normal.md`, section 6). The last 2,000, from 110001 on, were first met by the program as it is now.
The times are from four such runs at once on four cores, some of them beside other work.

| `ordinary` | Logistic | LogLogistic | Weibull | Gumbel | GumbelLEV |
|---|---|---|---|---|---|
| samples | 120 | 120 | 120 | 120 | 120 |
| settled at once, without a box | 0 | 0 | 0 | 0 | 0 |
| of these: no upper limit | 0 | 0 | 0 | 0 | 0 |
| settled by ceilings | 120 | 120 | 120 | 120 | 120 |
| **open** | **0** | **0** | **0** | **0** | **0** |
| a best answer exists | 103 | 115 | 109 | 105 | 103 |
| nothing reaches the limit law | 17 | 5 | 11 | 15 | 17 |
| boxes, median and 99% | 481 and 3,657 | 963 and 11,437 | 1,614 and 13,087 | 1,004 and 9,627 | 1,760 and 16,359 |
| seconds, median, 99%, most | 1.0, 38.2, 50 | 1.3, 37.1, 45 | 1.5, 50.0, 56 | 1.0, 14.3, 22 | 1.5, 44.2, 57 |

| `small` | Logistic | LogLogistic | Weibull | Gumbel | GumbelLEV |
|---|---|---|---|---|---|
| samples | 1200 | 1200 | 1200 | 1200 | 1200 |
| settled at once, without a box | 402 | 424 | 431 | 432 | 425 |
| of these: no upper limit | 176 | 176 | 187 | 191 | 203 |
| settled by ceilings | 798 | 776 | 769 | 768 | 775 |
| **open** | **0** | **0** | **0** | **0** | **0** |
| a best answer exists | 461 | 446 | 523 | 514 | 501 |
| nothing reaches the limit law | 563 | 578 | 490 | 495 | 496 |
| boxes, median and 99% | 1,119 and 6,068 | 865 and 4,499 | 1,347 and 9,239 | 1,532 and 14,314 | 1,683 and 9,089 |
| seconds, median, 99%, most | 0.2, 4.4, 10 | 0.2, 2.8, 7 | 0.2, 3.6, 11 | 0.3, 3.8, 23 | 0.3, 4.6, 17 |

| `odd` | Logistic | LogLogistic | Weibull | Gumbel | GumbelLEV |
|---|---|---|---|---|---|
| samples | 1200 | 1200 | 1200 | 1200 | 1200 |
| settled at once, without a box | 145 | 137 | 145 | 161 | 145 |
| of these: no upper limit | 79 | 59 | 78 | 81 | 76 |
| settled by ceilings | 1055 | 1063 | 1055 | 1039 | 1055 |
| **open** | **0** | **0** | **0** | **0** | **0** |
| a best answer exists | 848 | 833 | 876 | 878 | 888 |
| nothing reaches the limit law | 273 | 308 | 246 | 241 | 236 |
| boxes, median and 99% | 1,089 and 5,311 | 930 and 3,926 | 1,626 and 7,368 | 1,574 and 8,597 | 1,822 and 7,360 |
| seconds, median, 99%, most | 0.4, 3.4, 25 | 0.3, 2.9, 10 | 0.5, 3.9, 22 | 0.5, 3.6, 46 | 0.6, 4.0, 23 |

In three samples (`small` 41663, a GumbelLEV; `odd` 41909, a Weibull; `odd` 61371, a LogLogistic) the best answer lies
far out, above the limit law by next to nothing.

## 10. What is shown, and what is not

- The same open cases as the Normal: a slope of exactly 0 at the best exponential law; a second
  order of 0 at the flat one; a best member above `B` by less than 1e-9. The first does turn up: `small`
  20557, a Gumbel, two units failed in `(0.75, 1]` seen in `(0.5, 1]` and two found failed at 0 seen up to 0.75
  (scaled). The best exponential law has `e^(a/4)` equal to the golden ratio, the slope in `eps` is 0 there
  in 60 digits, and `L - B` is about `-0.051 eps^2`: so there is no best answer, but this program says `open`,
  as no ball can tell 0 from next to 0. For ages in whole numbers an exact test would do: both slopes are
  rational functions of `e^(a/4)`, and a common root shows in a common factor. (`odd` 30912, a Weibull on whole ages, is
  another.) What would still be missing is the step from the exact tie to the box around it: bounds of the second derivatives
  from both sides, with a negative definite matrix all over the box.
- `check_laws.py` puts random members, in balls, against every bound, and false claims to the
  whole. No fault in more than 660,000 points. A second reader has read the program as it is now against this page,
  and put random members of their own to it, in another arithmetic: one step was not proven (what a touching window
  lacks where the windows agree on one side) and is now, and no verdict was wrong.
