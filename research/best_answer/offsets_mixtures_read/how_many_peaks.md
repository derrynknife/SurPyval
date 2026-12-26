# How many peaks can the likelihood have?

A *peak* is a local maximum. The two parts of a mixture may swap names; that is
not counted twice. Counts of units may be any numbers above 0: a strict local
maximum inside a box survives a small change of the counts, so they can be taken
as fractions, and multiplying all counts by one number moves no peak. So every
example below also exists with whole counts.

| Model | Data | Limit to the number of peaks, over all data |
|---|---|---|
| Two Exponentials, two Rayleighs | exact failures | none (theorem 1) |
| Two Weibulls, LogNormals, LogLogistics, Normals, Logistics, Gumbels of either kind | exact failures | none (theorem 2) |
| Weibull, LogLogistic with an offset | failures and running units | none (theorem 4) |
| LogNormal with an offset | exact failures | none (theorem 5) |
| Weibull, LogLogistic with an offset | exact failures | none (theorem 6) |

For given data the number is finite, in the sense of theorem 3.

Used throughout: **(B)** if continuous functions tend, uniformly on a closed
bounded box, to a limit that is higher at one inner point than anywhere on the
box's boundary, then from some point on each has a local maximum inside the box.

## Theorem 1. Two Exponentials

*For every K >= 2 there are K exact failures with at least K - 1 peaks.*

Ages `x_j = R^j`, `j = 1..K`. Fix `i < K`. Write part 2's rate as `p / x_i`, with
the weight `w`, and part 1's as `s / x_K`, with the weight `1 - w`; `(w, p, s)`
stays in a closed box inside `(0, 1) x (0, inf)^2`. As `R` grows:

1. For `j <= i` part 2's density is `w (p / x_i) exp(-p x_j / x_i)`, and part 1's
   is smaller by a factor of the order `x_i / x_K`, which tends to 0.
2. For `j > i` part 2's density over part 1's is of the order `R^(K-i)
   exp(-p R^(j-i))`, which tends to 0.
3. So, less a constant, the log-likelihood tends uniformly on the box to
   `i log w + (K-i) log(1-w) + i log p - p + (K-i) log s - s`.
4. That is highest at `w = i/K, p = i, s = K-i` and lower everywhere else. By (B)
   there is a local maximum near it. For different `i` the boxes are apart once
   `R` is large. QED

Rayleighs are Exponentials in the square of the age.

## Theorem 2. Two parts with a place and a scale

*For every k >= 3 there are 2k exact failures with at least k peaks, none of them
a part shrunk onto one failure.*

On the age or its log each of these families has a place, a scale and a density
that is bounded, has a concave log and falls at least exponentially. Take `k`
different places `c_j` and failures at `c_j - e` and `c_j + e`. Fix `j`. Part 2
has the place `c_j + e m`, the scale `e t` and the weight `w`; part 1 any place
and scale; all five in a closed box, with `w` inside `(0, 1)` and both `t` and
part 1's scale above 0. As `e` tends to 0:

1. At the pair `j` part 2's density is of the order `1 / e`; part 1's is bounded.
2. At the others part 2's density tends to 0; part 1's stays above a positive
   number.
3. So, less the constant `-2 log e`, the log-likelihood tends uniformly to
   `2 log w + (2k-2) log(1-w) + L_pair(m, t) + L_rest(part 1)`: the
   log-likelihoods of one law on -1 and 1, and of one law on the other `k - 1`
   places, two failures at each.
4. Each of those has one maximum: one law's is concave in `(a, b)`, and there are
   two different ages at least, for the second because `k >= 3`. By (B) there is a
   local maximum, for each `j`, and the boxes are apart. QED

## Theorem 3. Given data

*For the Exponential and Weibull mixtures above, and for a Weibull or LogLogistic
with an offset, on rows without windows, the peaks form finitely many connected
sets: at most `N(d)`, which depends on the number `d` of different rows and on
neither their ages nor their counts. So too for a LogNormal with an offset, and
two Normals or LogNormals, on exact failures.*

The likelihood is built from the ages, the counts and the parameters with `+`,
`x`, division, `exp` and `log`, as `x^b = exp(b log x)`. So the set of its local
maxima belongs to a family that is definable in the real numbers with `exp`. That
structure is o-minimal (Wilkie 1996), and there the number of connected
components is bounded over a definable family. QED

Not shown: that each set is one point; the size of `N(d)`. (The reference is
quoted from memory, and is to be looked up before it is printed.)

## Theorem 4. A Weibull or LogLogistic with an offset, and running units

*For every K there are exact failures, and K running units last seen before the
first of them, with at least K peaks.*

Let `v` be the distance from the offset to the first failure, `y = log w` for the
time `w` from the offset to an age, and `z = a + b y`.

**Step 1. Where the slope is 0, b > 1** (exact failures only). A failure's log
density has the derivative in `v`: `((b-1) - b e^z) / w` for a Weibull and
`((b-1) - 2 b G(z)) / w` for a LogLogistic, `G` the logistic distribution
function. For `b <= 1` each is below 0, and so is their sum.

**Step 2. Data whose profile has a dip with 1 < b < 2.** Take a share `r` of the
failures at the first age and the rest at fixed later ages, two different ones at
least, so placed that one law fitted to these alone, from the first age, has a
shape `b_o > 1`. Put `v = exp(-Q / r)`. With `L_o(a, b)` the log-likelihood of the
rest at `v = 0`, the log-likelihood tends, as `r` tends to 0, to

    L_o(a, b) - (b - 1) Q,

as the first failure adds `r (log b + a + b log v - log v)` and a term that tends
to 0. The limit is uniform for `Q` in a closed range above 0. Its profile `p(Q)`
is a maximum of functions linear in `Q`, so convex, with `p' = -(b(Q) - 1)`, and
`b(Q)` falls strictly and continuously from `b_o` to 0 (`L_o` is strictly concave).
So `p` has its one minimum where `b(Q) = 1`. For a small `r` the profile then has a
local minimum near it, with `b` as near to 1 as we like, so below 2; and above 1,
by step 1. Fix such an `r`. Call the place `v*` and the best values there `a*, b*`.

The profile is analytic in `v` (the best `(a, b)` is, as the second derivative is
not singular) and not constant, so near the dip it is `P* + C u^(2h) (1 + o(1))`
with `u = v - v*`, `C > 0` and a whole number `h >= 1`.

**Step 3. Add running units.** Put unit `l` where the offset reaches it at `u =
t X_l`, `t` small, with the count `m_l = t^(2h - b*) S_l e^(-a*)`. While the offset
is before it, by `w = u - t X_l`, it adds `m_l log S(z)`, which is `-m_l e^a w^b (1
+ o(1))`; after that nothing. For `u = t X` this is `t^(2h)` times `-S_l (X -
X_l)_+^(b*)`, but for a relative error that tends to 0. It also moves the best `(a,
b)`: its slope in them is of the size `t^(2h) |log t|`, so the profile gains no more
than the order `t^(4h) (log t)^2`; and that the best `(a, b)` without it is not
quite `(a*, b*)` changes it by the order `t^(2h+1) |log t|`. So, uniformly for `X`
in a closed range,

    (P - P*) / t^(2h)  ->  f(X) = C X^(2h) - sum over l of S_l (X - X_l)_+^(b*).

**Step 4. f can have K strict local maxima.** Start from `C X^(2h)`, which rises.
With the first `l - 1` units in place, `f` tends to infinity, as `b* < 2 <=
2h`. So there is an `X_l`, beyond all local maxima so far, where it is rising. Give
unit `l` an `S_l` so large that the new `f` is lower at `X_l + 1` than at `X_l`.
Below `X_l` nothing has changed. The new `f` rises up to `X_l` and is lower at `X_l
+ 1`: one more local maximum between a point just below `X_l` and `X_l + 1`, higher
than at both ends. After `K` units there are `K`. By (B) the profile has them too for
a small `t`, and a peak of the profile is a peak of the likelihood. QED

This is what the LogLogistic with eight ages shows (`three_peaks.py`): each of its
three peaks, at the offsets 7.275, 10.132 and 10.172, is just before the age of a
running unit, 7.400, 10.1325 and 10.181.

## Theorem 5. A LogNormal with an offset, exact failures only

*For every K there are exact failures at K + 2 different ages with at least K
peaks.*

With `y = log(age - offset)` the profile is, for a unit and less a constant, `P =
-mean(y) - log(var(y)) / 2`.

1. *The data.* Let `r` be small. Numbers `A_0 = 1 > A_1 > ... > A_(K-1) > 0` and `0 <
   D_1 < ... < D_(K-1)` are chosen below. Measured from the first age, put a share `r
   A_(K-1)` at 0, a share `r (A_(j-1) - A_j)` at the distance `exp(-D_j / r)` for `j =
   1..K-1`, and half of the rest at each of `exp(-sqrt(k/r))` and `exp(sqrt(k/r))`,
   with a fixed `0 < k < 1/4`.
2. *The limit.* Let the offset be `exp(-Q / r)` before the first age, `Q` in a closed
   range above 0. At the distance `exp(-D / r)`, `y = -min(Q, D) / r`, but for `log 2`
   at most; at the last two places `y` is `-sqrt(k/r)` and `sqrt(k/r)`, but for
   errors that tend to 0. With `T(Q)` and `U(Q)` the sums over the early ages of
   (share / r) times `min(Q, D)` and `min(Q, D)^2`, so `mean(y) = -T + o(1)` and `r
   var(y) = k + U + o(1)`. Hence, uniformly,

       P + log(1/r) / 2  ->  F(Q) = T(Q) - log(k + U(Q)) / 2.

3. *Its slope.* Let `A(Q)` be the sum of (share / r) over the ages with `D > Q`: it
   is `A_j` for `D_j < Q < D_(j+1)`. Then `T' = A` and `U' = 2 Q A`, so `F' = A g / (k
   + U)` with `g(Q) = k + U(Q) - Q`, which is continuous. So `F` has a local maximum
   wherever `g` goes from above 0 to below it.
4. *The choice.* On `Q < D_1`, `g = k + Q^2 - Q`: above 0, then below 0 (as `k <
   1/4`), then above 0 again. That is one maximum. Given `A_(j-1)`, `g` tends to
   infinity where nothing else is changed, so take `D_j` where it is above 0. From
   there `g = g(D_j) + A_j (Q^2 - D_j^2) - (Q - D_j)`, which for an `A_j` small enough
   goes below 0, and later rises for good. That is one maximum more for each `j =
   1..K-1`. In all `K`, each strict, and by (B) the profile has them too for a small
   `r`. QED

So the LogNormal needs no running units for this.

## Theorem 6. A Weibull or LogLogistic with an offset, exact failures only

*For every K there are exact failures with at least K peaks.*

A *dip* is a strict local minimum of the profile. The profile `P(g)` is that of a
unit: counts are shares that add to 1.

1. *A start.* Step 2 of theorem 4 gives exact failures whose profile has a dip. (It
   is strict, as the profile is analytic and not constant.) At any dip the shape is
   above 1, by step 1 there.
2. *One more failure.* Take data with a dip at the offset `g*`. The best shape
   `b(g)` is continuous and `b(g*) > 1`. So there is an age `x` just after `g*`, and
   before the first failure, with `P(x) > P(g*)` and `b(x) > 1`. Add failures at the
   age `x`, as a share `r` of all. The offset now has to be below `x`.
3. *What it does.* As `r` tends to 0:
   - at a fixed offset `g < x` the new profile tends to `P(g)`, uniformly on closed
     ranges below `x`. So all strict peaks below `g*` are still there for a small `r`;
   - at the offset `x - exp(-T / r)`, with `T > 0` fixed, it tends to `p(T)`, the
     highest value over `(a, b)` of `L(a, b) - (b - 1) T`, where `L` is the old
     log-likelihood at the offset `x`: step 2 of theorem 4. (With two different ages `L` falls
     without end as `b` goes to 0, where `-(b - 1) T` is at most `T`, and at least as
     fast as linearly as `b` grows: so the highest value is at a point `(a, b)`.)
4. *A new peak.* `p(0) = P(x)` and `p'(0) = -(b(x) - 1) < 0`, so `p(T) < P(x)` for a
   small `T > 0`. Fix it. `P` is continuous at `x`, so there is an offset `m` between
   `g*` and `x` with `P(m)` above both `p(T)` and `P(g*)`. For a small `r` the new
   profile is then higher at `m` than at `g*` and than at `x - exp(-T / r)`. Between
   these two it has a local maximum, which was not there before.
5. *A new dip.* As the offset closes on `x` the likelihood has no upper limit (a shape
   below 1). So after `x - exp(-T / r)`, or at the latest there, the profile turns up
   again: beyond the new peak there is a local minimum. It is strict, and its shape is
   above 1, by step 1 of theorem 4. The new data are such as step 2 asks for.

Each round leaves the peaks that there were and adds one. After `K` rounds there are
at least `K`. QED

**An example**, with whole counts: Weibull, failures at the ages 10, 11, 17.6 and
21.6, of which 1, 66, 93 and 45. It has a peak at the offset 0.0022, a dip near 8.8
and a second peak near 9.92. LogLogistic: ages 10, 11, 33.3 and 64.3, of which 1, 66,
138 and 21: peaks near -80.9 and 9.988, a dip near 8.6.

The slope of the profile in the offset has the signs +, -, +, - there, at the offsets
-306, 6.37, 9.69, 9.993 for the Weibull and -306, -1.4, 9.87, 9.9989 for the
LogLogistic. `exact_failures_enclosed.py` works them out in interval arithmetic, so
that rounding is bounded: the best shape is enclosed first, by the signs of a function
that only falls, and the slope over that enclosure. The one nearest to 0 is 2.6e-6. So
there is a peak, a dip and a peak; and as the likelihood has no upper limit at the
first failure, a second dip after them. That is at least four points where the
likelihood equations hold.

Ties are not needed. The four signs are strict, so they stay when the ages move a
little. The same script has them for 205 and 226 different ages, each tie spread
evenly at steps of 0.001 about its age.

So "at most one peak", or at most two solutions of the likelihood equations, is not
true for a Weibull with an offset: that example has at least
four. (A conjecture of that kind
is said to be in Rockette, Antle and Klimko 1974. We have not seen that paper: what it
says, and on which data, is to be read before it is cited, and later work looked for.)

The proof uses a first age that has a very small share of the failures: in both
examples one of more than 200. How small it must be, and how often real data are like
that, is not worked out here.

## What follows

- No fixed number of starts finds the highest peak for every sample.
- For one sample the peaks can be counted by covering the offset's whole range with
  cells (`fitters/offset_profile.py`). For the LogLogistic with eight ages that says
  three. It is a proof for that sample once the rounding is bounded, not only
  allowed for.
- Over mixtures of any number of parts the likelihood is concave in the mixing law.
  The many peaks of theorem 1 come from holding the number of parts at two.

`mixture_many_peaks.py`, `offset_many_peaks.py` and `exact_failures_two_peaks.py`
work out an example of each of theorems 1, 2 and 4 to 6. They are arithmetic checks,
not evidence for the theorems. `exact_failures_enclosed.py` is a proof for its own
four samples, as far as mpmath's interval arithmetic can be trusted.
