# Steps 2, 3 and 5. A limited share (`lfp=True`)

Working notes. Only a share `p` of the units can ever fail: `F(x) = p F0(x)`,
`p` in `(0, 1]`; `p = 1` is the plain family, and a member. No windows here (late
entry: section 7). With zeros as well, `zeros.md` section 4 leaves this problem.

*Read by a second reader (sections 1 to 5, at fb555389, and the code at 7f1154d2): they hold, with the tie in section 2 put right since. Section 6 read after that: its numbers hold (the table's Weibull rows at 30%, 50% and 90%, and four cells of the second table worked out again), and the sentence on `p = 1` is put right.*

## 1. Setting

`y` is the age or its log, `z = a + b y`, `b > 0`, and `z` has the distribution
function `G`, density `g`, `S = 1 - G`:

| Law | Families |
|---|---|
| normal | Normal, LogNormal |
| logistic | Logistic, LogLogistic |
| smallest-value, `S = exp(-e^z)` | Gumbel, Weibull |
| largest-value, `G = exp(-e^-z)` | GumbelLEV |

With `phi = log p <= 0`, `t = (a, b)` and `h(v) = log(1 - e^v)`, `v < 0`:

    L(t, phi) = r phi + C(t) + sum over running units of n_j h(phi + log G(z_j)).    (1)

`r` is the weight of the units that failed: exactly, in an interval, or found
failed by an age. `C` is *the plain family's log-likelihood on those rows alone*.

- `C` is concave in `t` (Prekopa; `highest_peak/notes.md` (4), (5)), and so is
  each `log G(z_j)`.
- `h' = -o`, `h'' = -o (1 + o)`, where `o(v) = e^v / (1 - e^v)`, the odds. So `h` is
  concave and falls.
- `h(concave)` need not be concave, and `L` is not: that is the whole difficulty.

`L <= r phi + C(t)`, as `h < 0`. (2)

**The mirror image.** Zeros (`zeros.md`, section 5) give the same (1) with `-y` for
`y`, the smallest-value and the largest-value law changing places, and zeros
themselves as running units with `log G = 0`. Everything below holds for them.

## 2. When there is a maximum

**Claim A.** Let the units that failed include one with an exact age or an
interval with two finite ends, and let no single age lie in all of *their*
ranges (test 1 on them). Then there is a maximum, at some `p` in `(0, 1]`.

*Proof.* `C` is the plain log-likelihood of data that pass test 1 and are not all
one-sided. Such a `C` is below any level outside a compact subset of the open
half-plane `b > 0` (`larger_families/README.md` section 1, steps 1 to 4). By (2)
the set `L >= c` lies in `{C >= c}`, compact, times `{phi >= (c - max C)/r}`,
compact. `L` is continuous there (`v_j < 0`, as `G < 1`). ∎

So `B` is minus infinity in every direction, for all of the ways out at once:

| Way out | `L` |
|---|---|
| `p` to 0 | minus infinity, by `r phi` |
| spread to 0 (`b` to infinity), wherever the position goes | minus infinity: some failure is not at the age where the law gathers |
| spread to infinity, to a flat law of any share | minus infinity: a density or an interval's chance goes to 0 |
| the position to either side | the same |
| `p = 1` | not a way out: a member |

**Claim B.** If one age `c` lies in all the ranges of the units that failed, and one
of them failed exactly at `c`, there is no maximum: with `p = 1/2` and the law
gathering at `c`, that unit's density grows without end, every other failure keeps
a chance that does not go to 0, and a running unit keeps at least `1/2`. ∎

So with an exact failure the data decide, both ways, and always. This is what the
package's rule for `lfp` says already.

**The Exponential** (`F0 = 1 - e^(-lam x)`) and the Rayleigh (the same in `x^2`).
With one failure at an exact age above 0, or in an interval that starts above 0,
there is a maximum: that row goes to minus infinity as `lam` goes to 0 or to
infinity, and (2) does the rest. With units found failed by an age and running
units only, the one finite way out is `lam` to infinity: the same chance `p` at
every age, `B = V`, its binomial value. A member near it differs first at the
youngest age, by `-p e^(-lam x1)`; so `L` rises from it if the share found
failed at the youngest age is below the share over all ages, and then there is a maximum, and it falls if that share is above. *In a tie* it can still rise, by smaller
terms: the next age whose share differs decides if it is below twice the youngest, else a term in `e^(-2 lam x1)` (the second reader's correction; they found 64 samples with a tie
and a maximum). If the data are flat (`is_flat` in the package) no law of any kind is above `V`. The package takes "yes" from the first, "no" from the last, and else holds the fit
to `V`. Such a maximum can be next to nothing: found failed 1 by 6 and 4 by 7, running 3 at 6, 2 at 7 and 7 at 8, it is 5e-9 above `V`, and the fit says "no finite maximum".

**Gamma and Beta.** The density of `y` (the log of the age; `log(x/(1 - x))`) is log-concave, `exp(k z - e^z)` and the like, so
the claim of `larger_families/README.md` section 1 is theirs too: where `C` stays above a level, some of the laws tend to a proper
law with a density, so the spread of `y` stays between two positive numbers. For the Gamma it is `sqrt(psi'(alpha))`: `alpha` stays
between two positive numbers, and with the law tight so does the rate. For the Beta it is `sqrt(psi'(alpha) + psi'(beta))`: neither goes to 0, one stays
bounded, and the other too, or the mean of `y` would run off. So the limit is a member, and A and B hold for them.

**Gompertz,** hazard `h(x) = b e^(a x)`, `a` any number, `H(x) = b (e^(a x) - 1)/a`. Let one unit fail at `x1 > 0` exactly.

- *`a <= 0`:* `H(x) >= x h(x)`. So the unit adds at most `log h - x1 h`, `h = h(x1)`, which goes to minus infinity as `h` goes to 0 or
  infinity. Let `a` go to minus infinity with `h` between two positive numbers: `H(x1) = h (e^(|a| x1) - 1)/|a|` goes to infinity. With `a` bounded,
  `b` to 0 or infinity is `h` to 0 or infinity.
- *`a >= 0` and bounded:* `H(x) >= b x`; the unit adds at most `log b + a x1 - b x1`.
- *`a` to infinity:* an exact failure adds `log h(x) - H(x)` with `h(x) = a H(x)/(1 - e^(-a x))`, so at most `log a + O(1)`. Test 1 gives a row that
  ends at `e` and one that starts at `s`, `s - e = D > 0`. The first has at most `log H(e)`, the second at most `-H(s)`, or each `log a + O(1)`
  and `log H(s)` more if exact. `H(s) >= e^(a D) H(e)`. So the two have at most `2 log+ H(s) - H(s) - a D + 2 log a + O(1)`, or `-a D + O(log a)`. The
  others add at most `O(log a)`.

So `C` goes to minus infinity on every way out if no single age explains all the units that failed, and A holds. B: the law gathers at `c > 0` as
`a` goes to infinity with `h(c) = a`, and there the density is `a/e`, every range around `c` keeps a chance above 0. ∎

**No exact failure and no interval among the failed** (inspections): `C` is not
compact any more. `B` is the best law with one step; `_edge_laws.one_step` has it.

## 3. One peak: families that are exponential families

**Claim C.** Exact failures (with an age) and running units; Normal, LogNormal,
Gamma, Beta, InverseGaussian, Exponential, Rayleigh. If `(t*, phi*)` with
`phi* <= 0` is a stationary point (for `phi* = 0`: stationary in `t`, and not
falling as `phi` rises to 0), it is the highest point. There is one peak at most.

*Proof.* Let `v_j = phi* + log G_j(t*)` and `o_j = o(v_j)`. `h` lies below its
tangent, so for every `(t, phi)`

    n_j h(phi + log G_j(t)) <= n_j h(v_j) - n_j o_j (phi + log G_j(t) - v_j).

Add up, with `w_j = n_j o_j` and `kappa = r - sum w_j`, which is `dL/dphi` at the
point: 0, or at least 0 where `phi* = 0`. So `kappa phi <= kappa phi* = 0`, and

    L(t, phi) <= U(t) + const,   U(t) = sum log f(x_i; t) - sum w_j log F0(c_j; t),     (3)

with equality at the point. `U` is a likelihood of right-truncated ages, but for
its weights: `sum w_j <= r`. In the natural parameters `eta` of the family, with
`A` the log of its total mass and `A_c` that of its mass up to `c`, both convex,

    U = eta . (sum of the statistics) - (r - sum w_j) A(eta) - sum w_j A_{c_j}(eta).

All three parts are concave. `grad U = 0` at the point, so `U` is highest there, and
`L <= L(t*, phi*)`. `U` is strictly concave
(the statistics vary under every truncated law), so the point is the only one. ∎

**A shorter argument for `p < 1`**, from the session on cure regressions: put `log p` and the law's constant into one
intercept, so that `p f(x) = e^(v(x))` with `v` linear in all the parameters together. A failure adds `v(x)`, linear. A
running unit adds the log of `1 -` the integral of `e^v` up to `c`; that integral is convex in the parameters, so this is the log
of a positive concave function: concave. And `p <= 1` says that the integral of `e^v` over all ages is at most 1: a convex
set. So `L` itself is concave, on a convex set. (3) is the form the package uses: it has no edge to look after at `p = 1`.

So a proof costs what a plain family's does: planes under `U`. A fit that is near
its peak is handled the same way, with `phi*` the best `phi` for its `t` (rounded so
that `kappa >= 0`), and the planes' ceiling on `U` is the ceiling on `L`.

**Is the maximum at `p = 1`?** For these families, exactly when, at the plain fit,

    sum over running units of n_j F0(c_j) / S0(c_j) <= r.                             (4)

For the Exponential the left side is `sum n_j (e^(lam c_j) - 1)`, `lam` = failures over
total time. For the other families (4) is needed, and is enough where there is
one peak.

*Why this fails for the Weibull*: with a free shape it is no exponential family.
At a fixed shape it is, so there is one peak in (scale, share) for each shape.

## 4. A ceiling over every parameter value

For the seven families of section 1, any censoring, where `{C >= L0}` is bounded.
Let `L0` be the log-likelihood at a fit `t^`, with its best `phi^`.

### 4a. Where to look (`_corners_around`)

By (2) `L >= L0` only where `C >= L0`: a convex set. At any point `q` with slope
`d = grad C(q)`, `C(t) <= C(q) + d . (t - q)`, so that set is inside the half-plane
`d . (t - q) >= L0 - C(q)`. Eight such, and `b >= 0`, give a polygon. If their normals leave a
gap of half a turn or more it is not bounded, and there is no proof. `q` can be any
points: a poor choice gives a large polygon, not a wrong one.

### 4b. The ceiling of a triangle (`_cover`)

`T` a triangle with corners `v_1, v_2, v_3` in `b >= 0`, `c` its middle (`b > 0`).

- `C(t) <= C(c) + grad C(c) . (t - c)`.
- `log G_j(t) >= l_j(t)`, the linear function that agrees with it at the corners.
- Pick any `phi_c <= 0` and set `u_j = phi_c + l_j(c)`, `o_j = o(u_j)`. As `h` falls and is concave,

      h(phi + log G_j(t)) <= h(phi + l_j(t)) <= h(u_j) - o_j (phi + l_j(t) - u_j).

- Pick `phi_c` so that `k = r - sum n_j o_j >= 0`. The terms in `phi` add up to `k phi <= 0`.

What is left is linear in `t`, so on `T`, for every `phi <= 0`,

    L <= max over i of  C(c) + grad C(c).(v_i - c) + r phi_c + sum n_j [h(u_j) - o_j (log G_j(v_i) - l_j(c))] - k phi_c.   (5)

(At `phi_c` the constant is `sum n_j [h(u_j) + o_j u_j]`, and
`sum n_j o_j phi_c = r phi_c - k phi_c`.) So `phi` costs one equation in one unknown a
triangle, and the search is over two numbers, not three. The best `phi_c` solves
`sum n_j o_j = r`, or is 0 where the left side is below `r` there. The bound needs only `k >= 0`, `phi_c <= 0`.

A triangle passes if (5) is at most `L0`. Else it is halved. The edge halved is the
longest in the metric of what (5) gives away, to second order:
`(v_i - v_k)' [ -C''(c) + sum n_j o_j (-log G_j)'' ] (v_i - v_k)`. The metric is a choice, not
part of the proof.

### 4c. Next to the peak (`_around`)

Near the fit (5) can't pass. Two ways past it.

**Where the best share is 1.** `dL/dphi = r - sum n_j o(phi + log G_j(t))` falls with `phi`, so `p = 1` is best at
`t` exactly when

    sum n_j G_j(t)/S_j(t) <= r.                                                        (6)

`G/S = 1/S - 1`, and `1/S` is convex (`log S` is concave), so (6) is a convex set of `t`: a triangle with its
corners in it lies in it. There `L`, at its best `phi`, is `L(t, 0)`: the plain log-likelihood, which is concave in `t`
*everywhere*. So if the fit has `phi^ = 0`, planes at the fit (in two numbers) bound `L(t, 0)` for all `t` at once, and
every triangle inside (6) passes. This does it unless the slope `dL/dphi` at the fit is next to 0.

**A box** (`_box`). Where the best share is below 1, or next to it, `L` is shown to be concave in `(t, phi)` on a
box, and planes finish it.

Let `kappa = max(0, dL/dphi)` at the fit where `phi^ = 0`, else 0, and
`M(t, phi) = L(t, phi) - kappa phi >= L` for `phi <= 0`. `N` is a parallelogram around `t^`. On
`N x [phi1, phi2]` each term of `-M''` is bounded from below, with `x = (1, y)`:

| Row | `-M''` is at least |
|---|---|
| exact | `min k(z) xx' + ee'/b_max^2`, `k = -(log g)''`, `e = (0, 1)` |
| found failed by | `min(-(log G)'') xx'` |
| interval | below |
| running | `o_min (1 + o_min) aa' - o_max max(-(log G)'') xx'`, `a = (hG x, 1)`, `hG = g/G` |

- `-(log G)'' = hG (hG - rho)`, `rho = (log g)'`. `hG` falls and `hG - rho` rises with `z`, in
  all four laws: the slope of `hG` is `(log G)'' <= 0`, and that of
  `hG - rho` is `k - hG (hG - rho)`, which is `1 - q` with `q = -(log G)'' < 1` (normal), `2GS - GS`
  (logistic), `w - hG(hG - 1 + w) >= 0` as `hG <= 1` and `hG - 1 + w <= w`, `w = e^z`
  (smallest-value), and `0` (largest-value). So the most over a stretch is at most `hG` at its low
  end times `hG - rho` at its high end, and the least at least the other way round.
- `k` is 1; `2GS`, with one peak, so its least is at an end; `e^z`; `e^-z`.
- `aa'` with `hG` within `d` of its middle: `aa' >= (1 - eps) a0 a0' - (1/eps - 1) d^2 xx'`, any `eps` in `(0, 1)`.
- *An interval*, `m = G(z2) - G(z1)`: with `e1 = g(z1)/m`, `e2 = g(z2)/m` and `E = e2 - e1`, the mean of `rho`
  over the interval (`g' = rho g`),

      -(log m)'' = e1 e2 (dz2 - dz1)^2 + e2 (E - rho(z2)) dz2^2 + e1 (rho(z1) - E) dz1^2,

  three squares with weights that are not negative, as `rho` falls. For `z1`, `z2` in given stretches: `e1` and `e2` rise
  with `z1` and fall with `z2` (`d log e2/dz1 = e1`, `d log e2/dz2 = rho(z2) - e2 <= -e1`, `d log e1/dz1 = rho(z1) + e1 >= e2`,
  `d log e1/dz2 = -e2`), so each is least on the widest interval. `E` falls as either end rises (the law on the interval moves up,
  and `rho` falls). So `E - rho(z2)` is at least `E` at the two high ends less `rho` at the low end of `z2`, and
  `rho(z1) - E` at least `rho` at the high end of `z1` less `E` at the two low ends (0 where that is below 0).

If the sum is positive definite, `M` is concave on the box. `phi1` and `phi2` are set so
that `dM/dphi >= 0` at `phi1` and `<= 0` at `phi2` for every `t` in `N` (`o` rises with `G`,
so the largest `G_j` over `N` give `phi1` and the smallest `phi2`). So for `t` in `N` and
`phi` outside, `M` is no higher than at the nearer end. (`phi2` may be above 0:
`M` is only a function there, and needs `phi2 + log G_j < 0`.) Four planes
(`utils.maximum_proof.ceiling`) then bound `M` on the box by its value at the
fit plus some 1e-8.

A triangle whose corners are all in `N` is in `N`, and passes.

### 4d. What follows

When no triangle is left, every `(t, phi)` with `phi <= 0`, `b > 0` is in one of: `C < L0`; a
triangle with (5) at most `L0`; the set (6), where that is used; `N`. So the highest log-likelihood is at most the
planes' bound above the fit. If on the way a member above `L0` turns up, the fit was
at a lower peak, and the search goes on from that member.

Not used anywhere: that there is one peak, or that there is a maximum.

### 4e. A line instead of the plane

The Exponential is a Weibull of shape 1 and the Rayleigh one of shape 2: `b` is held. So it is with a spread the user fixes; a
fixed position `m` is `a + b m = 0`. Each leaves a line of `(a, b)`. Sections 4a to 4d hold on it word for word, with a segment for the
triangle (two corners, its middle, halved in the middle), one direction and `phi` in 4c, and the two tangents at either
side of the fit for the polygon. A function concave in the plane is concave on the line. Claim A is not needed for it.

## 5. Where the numbers are only numbers

As in the package's other proofs: exact up to the rounding of the terms.

- *A triangle has to pass by more than its own terms' rounding can hide*: 1e-12 of the sum of their sizes (the values, the slopes
  times the distance to each corner, the `log G`), and more where `a` and `b y` are large next to their sum, or an interval's ends
  close together. This covers a `k` in 4b that rounding leaves below 0 too: `phi` is at least `(L0 - max C)/r`, so that costs `|k|/r` of
  `max C - L0`.
- *Every slope is made of hazards*, which keep their digits however far out: the density at an interval's end over the interval's chance is the
  hazard from the nearer tail times `1/(1 - r)` or `r/(1 - r)`, `r` the chance beyond the farther end over that beyond the nearer one. *The second reader
  found the first version wrong here*: `exp(log g - log m)` is `exp(z - e^z + e^z)` for the smallest-value law, nothing is left of `z` beyond 37, the tangent plane
  came out flat and far too low, and the triangle passed whatever was in it (GumbelLEV: 2 found failed by 200.7, 1 failed in (0.597, 0.7834], 3 at 1.35, 34,092
  running at 1.607 and as many at 15.5). No wrong answer is known to have come of it. `check_far.py` looks there.
- *Odds of a chance of 1 are plus infinity.* The second reader found `-inf` in the code (`-expm1(0.0)` is `-0.0`): triangles were then taken for ones in the set (6)
  and dropped without a ceiling. Here it did give wrong answers: 3 of 1,350 fits of theirs were called verified at `p = 1` with a higher peak below it (Weibull: 3 found failed
  by 6.68, 1 failed at 4.57, 2 at 4.99, 63 running at 5.97, 114 at 1.7: -21.264 at `p = 1`, -19.380 at `p` = 0.087). My checks had not seen it, as they searched for higher members on data with
  few running units; `check_dropped.py` looks at what is dropped.
- *A ceiling may be 2.5e-7 above the fit*, and what it is above goes into the fit's gap. On the ridge of section 6 `L` is level to 1e-9, where no ceiling of a triangle can be below the fit.
- *The smallest eigenvalue in 4c*, with the diagonal scaled to 1, has to be above 1e-6.
- *The polygon*: each tangent plane is taken 1e-6 lower, for the rounding of the corners (two sides within 1e-9 of parallel have theirs left out, which cuts off less than that). `b = 0` is kept
  exact.

## 5b. Checks (they can show an error, and prove nothing)

- `check_ceilings.py`: seeds 1000 to 1999, all four laws, shares and zeros, ties and counts. 29,826 random points in random
  triangles, from 1e-3 to 5 wide, in 60 digits: none above its ceiling. 4,302 points in the boxes of 717 fits: none above the
  bound. (Run before the way by (6) was added; seeds 1000 to 1199 and 1500 to 1699 again after it, the same.)
- `check_verdicts.py`: seeds 5000 to 5399, 400 fits of all seven families with a share, zeros, or both, against a separate search in
  ordinary precision, whatever it found within 1e-7 of the fit or above being worked out again in 60 digits. No member above a verified fit.
- `check_lines.py`: seeds 9000 to 9089, 9100 to 9189 and 9200 to 9289, one number of the law free: 265 verified, 5 refused; a grid of 161,001 members, refined, has
  nothing above any of the 265.
- After the code was made faster: `check_ceilings.py`, 180 seeds from each of 1000, 1250, 1500 and 1750, the same.
- `check_far.py`: seeds 20000, 20250, 20500 and 20750, 120 each: intervals and every other row at `|z|` from 5 to 700, 16,341 points in 400
  digits: none above its ceiling, and every slope within 2.1e-13 of the sizes of its terms (1e-12 is allowed). The version before the repair had 28 of 2,043
  points above theirs.
- `check_zero_slopes.py`: the zeros' proof takes its slopes from the package's likelihood, within 0.001 standard errors of the fit: 789 of them, off by at
  most 1.1e-11 a unit.
- `check_dropped.py`: package fits with few failures, up to 100,000 running units and ages spread widely; every triangle dropped without a ceiling is held against the odds worked out from own.py, and against the
  fit at random points. Seeds 50000 to 50199, 50300 to 50499 and 50600 to 50799 after the repair: 9,072 triangles, none wrongly dropped (before it, 21 in 16 of the first 200 fits). On the last code, seeds 50000 to 50149
  and 50800 to 50949: 3,358, none.
- On the last code too: `check_verdicts.py` seeds 5000 to 5059, 6300 to 6359 and 40000 to 40059 (many running units), 161 verified, 18 refused, 1 not proven; `check_lines.py` 9000 to 9059, 60 verified; `check_far.py` 20000 to 20079 and
  `check_ceilings.py` 1000 to 1119. Nothing above a verified fit.
- After the first repair: `check_ceilings.py` seeds 1000 to 1119 and `check_verdicts.py` seeds 5000 to 5059 again, and 6000 to 6079, 6100 to 6179 and 6200 to 6279 new: 275 verified,
  24 refused, 1 not proven, none contradicted. Half of the proofs by triangles take 60 or fewer, one in a hundred 400 to 1,100.
- The refusals: the package's tests run every small sample of one or two rows on three ages against a separate search.

## 6. The case users meet: failures that have not levelled off

One age `T` for all the running units, and `r` failures. By (1) the best `p` is
`(r/N)/F0(T)`, if that is below 1, and then

    L = [r log(r/N) + (N - r) log(1 - r/N)] + sum log(f0(x_i)/F0(T)).

So **`p` is only known through the shape of the ages given that they came before
`T`**; the number of units still running says nothing of it by itself.

*How flat.* For a Weibull with `l = -log S0(T)` and the shape free, the information on `l` is
`r V(l)`. As `l` falls to 0, `u = (x/T)^b` is uniform; the score for `l` is `-(u - 1/2)`, that for
the log of the shape `1 + log u`; their variances are 1/12 and 1, their covariance -1/4. So

    V(0) = 1/12 - 1/16 = 1/48.

`V` stays at or below 0.028 at every `l` (`ridge.py`). So the standard error of `l`
is at least `6/sqrt(r)`, about `6.9/sqrt(r)` for a small `l`: with 30 failures more than 1, while `l` = 1 is 63% of
the susceptible units failed. Along the ridge from there to `l = 0`, where `p` would have to be
infinite, `L` changes by about `r l^2/96`: with 30 failures and `l = 0.36` (30% failed) 0.04.

*Failures needed before `p = 1` is 1.92 below the best* (so that a 95% interval for `p` ends below 1), on average:

| Susceptible failed by `T` | Law | true `p` = 0.9 | 0.5 | 0.2 | 0.05 |
|---|---|---|---|---|---|
| 30% | Weibull | 92,802 | 4,472 | 1,983 | 1,493 |
| | LogNormal | 25,096 | 932 | 323 | 185 |
| 50% | Weibull | 16,596 | 966 | 476 | 375 |
| | LogNormal | 6,086 | 297 | 122 | 78 |
| 70% | Weibull | 3,194 | 251 | 142 | 118 |
| 90% | Weibull | 342 | 51 | 35 | 31 |
| 95% | Weibull | 133 | 28 | 21 | 19 |

*Is the maximum at `p = 1`?* Take the ages below `T` alone. If their best `l` is above `-log(1 - r/N)`, the best `p` is below 1. If it is below, the best `p` is
usually 1, but not always: the likelihood of those ages can have two peaks in `l`, and the lower one can lie above the threshold. (The second reader's example: `T` = 100, 1 failure at 12.5, 25 at 88.8, 10
running at 100. Alone, `l` to 0 is best. With `p = 1` the best is -119.676; at `p` = 0.739 it is -119.449, which is what the package finds and proves. About 1 in 1,000 random samples has two such peaks.) For the families of
claim C there is one peak, and (4) decides. As the error of `l` is that large, `p = 1` comes up often though the truth is well below 1, and a `p`
well below 1 comes up where the truth is 1. `how_often_one.py`, 200 samples a cell, Weibull of shape 2, every one of the 2,400 fits proven:

| Susceptible failed by `T` | True `p` | Best `p` is 1, with about 30 failures | with about 100 | Middle 80% of the best `p`: 30 | 100 |
|---|---|---|---|---|---|
| 30% | 0.5 | 38% | 38% | 0.16 to 1 | 0.21 to 1 |
| | 1 | 42% | 46% | 0.34 to 1 | 0.42 to 1 |
| 60% | 0.5 | 26% | 16% | 0.30 to 1 | 0.36 to 1 |
| | 1 | 39% | 44% | 0.64 to 1 | 0.70 to 1 |
| 90% | 0.5 | 3% | 0% | 0.41 to 0.75 | 0.44 to 0.58 |
| | 1 | 46% | 47% | 0.89 to 1 | 0.92 to 1 |

With 30% failed the best `p` is all but the same whether half of the units can fail or all of them. So the answer is: the maximum is there, it can be proven,
and on such data it says next to nothing. A bound on `p` says so; the estimate does not.

## 7. Open

- *Late entry with `lfp`.* A row is divided by `1 - p G(tl)`, and `-h` of a concave function is neither
  concave nor bounded by the lines above. Claim A fails too: with `p` to 1 and the law running off together
  there are finite limits (`S(y) = q + (1 - q) e^(-c y)` with the plain families' own limits for `q = 0`).
- *Windows that end*, the same.
- *Inspections only* (no exact failure, no interval among the failed): the polygon of 4a is not bounded.
- *`lfp` and `zi` with rows found failed by an age*: both shares in one term.
- *Gompertz, BirnbaumSaunders and the discrete families with `lfp`*; Gamma, Beta and InverseGaussian with `lfp` and rows other than exact and running, or with zeros and a row found failed by an age: a maximum may be known to exist, but no ceiling is.
- *A share held at a value by the user.*
- *More than about 3,000 different ages*, for the families without claim C: the triangles cost too much, and the package does not try.
- *A warning that is wrong*: Gumbel, ages 2.87, 3.79, 3.74, 2.07, 2.78, 4.4, `c` = 0, 0, 1, 1, -1, 1, `n` = 2, 4, 2985, 80914, 3, 56: "no finite maximum", though claim A gives one. The search stops where Newton's
  method has no start.
- *How many peaks a Weibull with a share can have*: at least two, even with one `T` (section 6). Whether more is open, and not needed here.
