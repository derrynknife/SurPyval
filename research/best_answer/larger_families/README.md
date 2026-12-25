# The larger families

Working notes. GeneralizedGamma and GeneralizedF first; Gamma, Beta,
InverseGaussian and ExpoWeibull in section 8.

## What came out

| | GeneralizedGamma | GeneralizedF |
|---|---|---|
| Best answer exists exactly when | some member has `L >= B` (proven, section 1) | the same |
| `B`, without windows | the better of two power laws cut off at an age. Two numbers each; by hand on complete data (section 2) | the best of: those two, a law with two exponential tails on the log age, and **every GeneralizedGamma** (section 3) |
| The data decide "yes" by themselves | in one case, from the signs of the rows (section 2). The rise can be too small to matter: 1e-301 in one sample | from the signs of the rows at each limit (section 3) |
| The data decide "no" by themselves | complete data: settled either way by a ceiling over every parameter value, except near a tie, where it says it can't tell (section 2) | open |
| What is left of the search | one shape: for a fixed shape the rest is one concave problem. Any censoring: a ceiling over the shape for `|Q| >= 0.01`, proven but slow near the peak (section 2b) | two shapes, the same |
| With windows | the list of limits is written out (section 5), not tested yet. A failure at its own `tr` can leave `L` without an upper limit | the same |

Two things for a user:

- **A small sample has no best GeneralizedGamma.** On complete data none was
  found with 4 failures or fewer. Shares by number of failures and the law
  that drew them are in `refusals.md`: with 10 failures 26% to 41%, with 30
  failures 80% to 97%.
- **The GeneralizedF mostly has no best answer on 15 to 60 units** (92 of 107
  random samples). Often its likelihood climbs towards `P = 0`, which it never
  reaches: the best law is the GeneralizedGamma itself (66 of the 76 samples
  where `B` was one).

## 0. Setting

`y` is the log age. A row is a range `[s, e]` of `y`, with a weight: `s = e`
for a failure at a known age, `s = -inf` for one found failed, `e = inf` for
one still running, both finite for an interval. A row that allows every age
says nothing and is dropped first. `L` is the log-likelihood with densities
on `y` (those on the age differ by a constant).

**Test 1** passes when the latest start is after the earliest end:
`d = max s - min e > 0`. If it fails, one age explains every row, both
families can gather there with any split of the mass, and there is no single
best answer.

Both families have a log-concave density on `y`:

- GeneralizedGamma, `Q > 0`: `y = m + b log G`, `G ~ Gamma(k)`,
  `k = 1/Q^2`, `b = sigma/Q`. The density is proportional to
  `exp(k z - e^z)`, `z = (y - m)/b`. `Q < 0` is the mirror image (the same
  for `-y`), and `Q = 0` is the Normal.
- GeneralizedF: `y = m + b log(G1/G2)` with Gamma shapes `s1` and `s2`. The
  density is proportional to `exp(s1 z) / (1 + e^z)^(s1 + s2)`. With
  `1/s1 + 1/s2 = Q^2 + 2P` and `s1 + s2 = 2/P`, the pairs `(Q, P)` with
  `P > 0` are exactly the pairs of positive shapes.

## 1. Nothing is lost on the way out

**Claim.** No windows, test 1 passes, and at least one row is exact or an
interval with two finite ends. Take any parameters whose `L` stays above a
fixed level. Then some of them tend to a proper law with a bounded,
log-concave density `f`, and the limit of `L` is at most `L(f)`. (Where `f`
jumps, its value counts as the larger of the two sides.)

*Proof.* Let `f` be a log-concave density with highest value `M`, at `t`.

1. *Far from the peak it is small.* For `y` at a distance `D` from `t`, `log f`
   lies above the chord from `(t, log M)` to `(y, log f(y))`. The chord's mass
   is at most 1, so `log(M/f(y)) >= D (M - f(y))`. If `M > 2/D`, then
   `f(y) <= M/2` (else the mass between is above 1), so
   `f(y) <= M exp(-D M/2)`. The slope past `y` is at least `M/2`, so the mass
   past `y` is at most `2 exp(-D M/2)`.
2. *`M` can't grow without end.* For any `t`, the range of some row is at least
   `d/2` from it: the row with the earliest end or the one with the latest
   start. By 1 that row costs `d M/4` or more per unit, but for a term in
   `log M`. No other row gains more than `log M` a unit. So `L` falls to minus
   infinity as `M` grows.
3. *`M` can't go to 0.* An exact row has at most `log M` and an interval at most
   `log(M (e - s))`; the rest at most 0.
4. *The peak can't leave.* With `M` between two positive numbers, 1 gives
   `f(y) <= M exp(-D M/2)` for every `D > 2/M`, evenly. If `t` runs off, the
   exact or interval row goes to minus infinity.
5. So the laws are tight, and some of them converge. The limit is log-concave
   (a closed property), and as `M` is bounded it has a density. Chances of
   ranges converge. Log-concave densities converge at every inner point of the
   limit's support, and go to 0 outside it.
6. *At an edge `c` of the support*, take inner points `y1 < y2 < c`. By
   concavity `f_n(c) <= f_n(y2) (f_n(y2)/f_n(y1))^((c - y2)/(y2 - y1))`. Let
   `n` grow and then `y2` tend to `c`: the limit is at most `f(c-)`. ∎

**What follows.** Let `B` be the highest `L` of the proper limits that aren't
members. If the limits form a closed set and members come near each of them
(both hold below), the highest `L` over members and limits together is reached.
So there's a best answer exactly when some member has `L >= B`.

This holds for *every* family with a log-concave density on some scale of the
age. All it asks for is the list of proper limits.

**For a fixed shape the rest is easy.** With `z = beta y - c`, `L` is concave
in `(beta, c)` (Prékopa), so the best location and scale have no rival peak.
The whole question is a search over one shape for the GeneralizedGamma and two
for the GeneralizedF. `concave.py` does this.

## 2. GeneralizedGamma

**Its proper limits.** The spread of `y` is `b sqrt(psi'(k))`, and it has to
stay between two positive numbers. Take `Q >= 0`:

- `k` tends to a positive number: so does `b`, and the limit is a member.
- `k` grows without end: `b^2/k` tends to a positive number, and the limit is
  the Normal, a member (`Q = 0`).
- `k` falls to 0: `psi'(k)` is about `1/k^2`, so `k/b` tends to a rate `r > 0`
  and `b` to 0. As `k log G` tends to minus an Exponential, the limit is
  `y = m - Exponential(r)`: the power law `F(x) = (x/c)^r` cut off at the age
  `c`.

`Q <= 0` gives the mirror image, the Pareto law `1 - F(x) = (x/c)^(-r)` past
`c`. So the claimed list is right and complete, and it is closed.

**`B`** is the higher of the two. For a fixed cut-off, `L` is concave in `r`,
and its highest value over `r` has one peak in the cut-off (`limits.py`). On
complete data of `n` units, with `ybar` the mean log age, on the log-age scale:

    B = -n (log(min(max y - ybar, ybar - min y)) + 1)

**When the data say "yes".** Come back from the best power law cut off above
`m`, with `k` just above 0 and the location moved so that the power stays put.
At an age below `m`, `F` changes by the factor `1 - e^z k/(k + 1)` and the
density by `exp(-e^z)`, with `z = -(m - y) r/k`. The nearest age `y*` below `m`
outweighs all others as `k` falls to 0. Past `m`, `1 - F` is about `k E1(e^z)`,
smaller still. So:

- If `m` isn't the age of a failure or the end of a range, `L` rises when `y*`
  is a start (a unit still running, or the start of an interval), and falls
  when it is an exact failure or an end. If it is both a start and an end, the
  sum of `F(y*)/D` over the starts, less that over the ends, decides, with `D`
  the row's chance.
- If `m` is the age of a failure or the end of a range, `L` falls. *At a
  failure:* it has to give up the sharp edge, which costs about `k log(1/k)`,
  against gains of order `k`. *At an end:* write `u` for the scaled distance to
  the edge and `g` for the share of the end's pull that the other rows match
  (between 0 and 1). The change is `k` times `g u - (u + E1(e^(u - gamma)))`.
  It's below 0 on either side, since `E1(x) + log x + gamma > 0`.

`cut_below` is the same for `-y`. Where `L` rises from the better of the two,
there's a best answer. On ordinary data it settles little: the first event is
mostly an exact failure, and then `L` falls from the Pareto law.

**A rise can be too small to use.** `tiny_rise.py` has a sample whose `L` is
above `B` by 1.1e-301, at `k = 0.00015`, and below it for every larger `k`
tried. There's a best answer, and it's worth nothing: to 1e-6 the limit law is
as good. "Verified" shouldn't be said of it as if the shape meant something.

**Complete data: settled for every parameter value** (`complete.py`). For
`Q > 0` and `beta = 1/b`, setting the slopes in `m` and `k` to 0 gives the
highest `L` a unit at a given `beta`:

    log beta + H(D(beta))
    D(beta) = log(mean of e^(beta y)) - beta (mean of y)
    H(D)    = max over k of  h(k) - k D,   h(k) = k log k - k - log Gamma(k)

`h` is concave, as `psi'(k) > 1/k`. `D` rises with `beta` from 0, and `H` falls
with `D`. So:

- On `[b1, b2]` no member is above `log b2 + H(D(b1))`.
- On `[0, b0]` none is above the Normal's value plus `b0 R/2`, `R` the range of
  the `y`. Here `h(k) <= log(k/(2 pi))/2`, so `H(D) <= -log(4 pi D)/2 - 1/2`,
  and `D >= beta^2 v e^(-beta R)/2`, because the third derivative of `D` is at
  most `R` times the second.
- For `beta` past a number `beta_T`, none is above `B`. Let `Delta` be the
  highest `y` less the mean, `N` the units over those at the highest `y`, and
  `gamma` Euler's constant. Then `D >= beta Delta - log N`. For `k <= 1`,
  `h(k) <= log k + k log k + (gamma - 1) k`, and the highest value of that less
  `k D` is below `-log(D - gamma + log(D - gamma)) - 1`. That's at most
  `B - log beta` once `log(D - gamma) >= log N + gamma`. So `beta_T` is
  `(log N + gamma + e^gamma N)/Delta`. For `k >= 1` the Normal bound on `h`
  gives `-D - log(2 pi)/2`, lower still past `beta_T`.

What's left is a bounded stretch, cut into cells until each is below `B` or a
member above `B` turns up.

*Repaired after the second reading.* The first version took "yes" from `H`,
which is an upper bound, and lost digits in `h(k)` for large `k` and in `D` for
small `beta`. On ages -1, -0.5, -v, v, 0.5, 1 (log scale) with
v = 0.21882505980238395 it said "yes", while the best member, the Normal, is
1.69e-7 below `B`. Now:

- "yes" comes from an actual member, `log beta + h(k) - k D(beta)`;
- `h` and `h'` come from Stirling's series for `k >= 20`;
- `D` comes from centred values with a series for `e^t - 1 - t`;
- the root of `h'(k) = D` is bracketed by bisection between `1/(2D)` and `1/D`,
  and `H` is bounded from the bracket;
- every claim has to clear `B` by 1e-10 a unit, and otherwise the answer is
  "can't tell".

That example and two nearer ones now give "can't tell" after about 65,000
cells. On the 3,001 earlier samples the answers are unchanged.
`check_complete.py` checks each "yes" by working its member out again in 50
digits, and each "no" by the profile in 50 digits on a grid of `beta`: 672
samples (ties, counts, units from 1e-6 to 1e6), none wrong. Rounding is
bounded by the margin, not by interval arithmetic.

`L` nears `B` from below at both ends on complete data (that's what `beta_T`
shows), so `B` is always a local ceiling there, never a point to climb from.

## 2b. Censored rows: two bounds on the best L at a shape

Let `Lam(k)` be the highest `L` over location and scale at the shape `k`
(`Q = 1/sqrt k`, the branch `Q > 0`; the other branch is the same for `-y`),
`N` the number of units, and

    h(k)  = k log k - k - log Gamma(k)
    ht(k) = h(k) - log k = k log k - k - log Gamma(k + 1)

**Claim.** Without windows, if test 1 passes and some row is exact or a finite
interval, then for any rows and weights:

- `Lam(k) - N h(k)` never rises with `k`, and
- `Lam(k) - N ht(k)` never falls with `k`.

Neither bound depends on the data.

*Proof.* At a fixed `k`, `L` is concave in `(beta, c)` with `z = beta y - c`,
and a highest point exists (section 1). `G = e^z` is Gamma(`k`). For a row
write `E_i` for the mean given its range (for an exact row, the value itself).
Using `g'(z) = (k - e^z) g(z)`:

1. The slope in `c` is `-sum n_i E_i[k - e^z]`. At the highest point it is 0,
   so `sum n_i E_i[e^z] = N k`.
2. The slope in `beta`, times `beta`, is
   `sum n_i (1 + E_i[z (k - e^z)])` plus `c` times the slope in `c`. (Integrate
   `(z g)'` over the range. For an exact row it's `1 + (z + c)(k - e^z)` from
   `log beta`.) So at the highest point
   `sum n_i E_i[z e^z] - k sum n_i E_i[z] = N`.
3. `Lam'(k)` is the slope of `L` in `k` at the highest point (Danskin; with
   several highest points the one-sided slopes are the extremes over them, and
   all of them obey 1 and 2): `sum n_i E_i[z] - N psi(k)`.
4. *Upper:* `E_i[z] <= log E_i[e^z]` (Jensen), and by concavity of log with 1,
   `sum n_i log E_i[e^z] <= N log k`. So `Lam'(k) <= N (log k - psi(k)) = N h'(k)`.
5. *Lower:* `E_i[z e^z] >= m_i log m_i` with `m_i = E_i[e^z]` (Jensen, `t log t`
   convex), and with 1, `sum n_i m_i log m_i >= N k log k`. By 2,
   `k sum n_i E_i[z] >= N k log k - N`, so
   `Lam'(k) >= N (log k - 1/k - psi(k)) = N ht'(k)`. ∎

**What it gives.**

- *A ceiling for a stretch of shapes from its two ends.* On `[k1, k2]`,
  `Lam(k)` is at most the lower of `Lam(k1) + N (h(k) - h(k1))` and
  `Lam(k2) + N (ht(k) - ht(k2))`. One rises and one falls, so the highest
  value is where they cross.
- *Everything below a shape at once.* `ht(k)` tends to 0 as `k` falls to 0 and
  never rises, so for every `k <= k1`, `Lam(k) <= Lam(k1) - N ht(k1)`, about
  `Lam(k1) + N k1 log(1/k1)`.
- *How fast the profile nears its limit at `k = 0`.* `Lam(0+)` exists, and
  `Lam(0+) <= Lam(k) + N |ht(k)|` for every `k`.
- *Nothing near the Normal.* Near `k = infinity` (`Q = 0`) both bounds open
  like `N log(1/|Q|)`. In `Q` they say `|dLam/dQ| <= N/|Q|`, but the true
  slope is finite there: the skewness score.

**`Lam` itself, as a bound** (`ceiling_inner.py`). At a fixed shape `L` is
concave, so it lies below its tangent plane at any point. The highest value
under the planes at the point found and three around it is a linear programme
with three unknowns, solved by its dual's corners. It holds whatever the
search did: a failed search only gives a bound far above the value. The
search first failed at shapes below 1e-3. There `L` is linear to rounding over
a wide stretch, and Newton's step was no guide. It now also tries steps along
the slope, short to long, and starts at the cut-off law. The bound was within
1e-9 of the value found at 99.4% of 34,560 shapes, and infinite (planes that
don't enclose a peak) at 0.2%.

**Checks.**

- `shape_bounds.py`, with values found and bounds above: in 144 samples, both
  branches, 120 shapes from 1e-3 to 1e5, no found value broke either bound.
  An earlier run that used found values only showed "breaks" of up to 0.9.
  They were the search stopping early: in 50 digits the values were right,
  and the higher value at a neighbouring shape was real.
- `shape_ceiling.py` cuts the shapes in `(0, K]` into cells until each is below
  a target. On samples that have a best answer, with the target the best found
  plus a tolerance:

  | Tolerance | Shapes on the branch with the peak | Seconds a sample |
  |---|---|---|
  | 1e-2 | 700 to 5,000 | 5 to 24 |
  | 1e-4 | 7,000 to 22,000 (one sample: not settled in 20,000) | 40 to 84 |

  The branch without the peak took 65 to 1,200 shapes. The cost grows like
  one over the square root of the tolerance, as first-order bounds must: a
  cell next to the peak has to be narrower than the tolerance over `N`.

**Open, in order of use.**

1. *Near the Normal* (`|Q| < 0.01` here). At the highest point
   `dLam/dQ = -(2N/Q^3) [(log q - psi(q)) + Q m]`, `q = 1/Q^2`, with `m` the
   mean of `w = (y - mu)/sigma` over the units' conditional laws, mixed by
   their weights. The two identities above, in `w`, say that this mixture's
   cumulant function `K` has `K(Q) = 0` and `K'(Q) - K'(0) = Q`. From that,
   `|dLam/dQ| <= N (|Q| + M3) / 6`, with `M3` the largest third cumulant of
   the mixture tilted by `e^{tw}`, `t` between 0 and `Q`. So what's missing is
   a bound on `M3` near the highest point. Each unit's conditional law is
   log-concave, and its mean of `w (e^{Qw} - 1)/Q` is at most `N / n_i`, which
   should be enough.
2. *A bound on `Lam''`.* With it, the cells next to the peak could be wide, and
   1e-6 would cost a few dozen shapes, not a hundred thousand.
3. *"None" where `B` is the branch's own limit.* `Lam(k)` nears `B` from below
   as `k` falls to 0, at a rate of order `k`, while the bound for small shapes
   allows `N k log(1/k)`. So a refusal still needs the rate at `k = 0` made
   exact: the signs of section 2 with constants.

## 2c. The rate at `k = 0`, with running units

(The dual bound below is written up to stand alone, with its proof, the
rounding of each step and a certified computation, in `dual_bound.md`.)

On failures alone a refusal comes from the ceiling of section 2. With running
units, where `B` is the limit of the branch itself, the profile `Lam(k)` nears
`B` as `k` falls to 0. A refusal then needs to know from which side, and how
fast. The bounds of section 2b don't settle it: below a shape `k1` they allow
`N k1 log(1/k1)` above `Lam(k1)`. `rate_at_zero.py` (40 digits) shows two kinds:

| Data (log ages) | `Lam(k) - B` at k = 0.05, 0.01, 0.002 | |
|---|---|---|
| failed 0, 0.4, 0.9, 1; running 0.2, 0.5 (cut-off at the failure at 1) | -0.39, -0.134, -0.038 | about `-3 k log(1/k)` |
| failed 0, 0.3, 0.6; running 0.2, 0.55, 0.62 (cut-off at 0.739, between rows) | -1.4e-5, then +2e-12 at 0.02, then level to rounding | `+-e^(-rho d / k)` |

**The cut-off at an exact failure: a dual bound** (`dual_at_zero.py`). At a
fixed shape, write a member as `u = rho y - a`. An exact failure adds
`log rho + g_k(u)` with `g_k(u) = u - e^(u/k) - log Gamma(1 + k)`, and a running
unit adds `s_k(u) = log S_k(u)`. For any multipliers `lambda_i` (exact
failures) and `mu_j` (running units) that sum to 0, weak duality gives

    Lam(k) <= sum g_k*(lambda_i) + sum s_k*(mu_j) + N_e log(N_e / -T) - N_e,
    T = sum lambda_i y_i + sum mu_j s_j < 0,

with `f*(l) = sup over u of f(u) - l u`. No concavity is needed for this: it is
only the Lagrangian. Take the multipliers of the cut-off law's own optimum:

- `lambda = 1` for the failures below the cut-off, where `g_k*(1) = 0` for every
  `k`, as for the law itself;
- `mu_j = -t_j` with `t_j = F_j / S_j` for the running units;
- `lambda_T` at the cut-off from the sum being 0.

At `k = 0` the bound is `B`: strong duality for the cut-off law. For `k > 0`:

    Lam(k) <= B + (N_e - sum t_j) k (log(k (N_e - sum t_j) / n_T) - 1)
               + sum over j of (s_k*(-t_j) - s_0*(-t_j)) - N_e log Gamma(1 + k).

The second term is the deficit, about `-(N_e - sum t_j) k log(1/k)`. (Section
2c first said `N_e - n_T - sum t_j`. That was wrong: it is 3.55 on the example,
not 2.55.) The running units' terms are of order `k`, about `-gamma k t_j`, and
below 0 where they are away from the cut-off. This section first called them
exponentially small, which they are not: `F_k(u)` is about
`e^u / Gamma(1 + k)` well below 0. Also `-log Gamma(1 + k) <= gamma k`. On the
example, in 40 digits:

| k | 0.2 | 0.05 | 0.01 | 0.002 |
|---|---|---|---|---|
| bound - B | -0.650 | -0.3889 | -0.13375 | -0.038123 |
| profile - B | -0.805 | -0.3904 | -0.1339 | -0.03814 |

So the bound holds and is all but exact near 0. To cover every `k` up to `k0`,
split it into cells `[k/2, k]`: on a cell the deficit is at its smallest at
`k/2`, and the running terms are largest at `k`. Bound `S_k` above by
`1 - e^(u - e^(u/k))` for `u < 0` (rising with `k`) and by
`k e^(-e^(u/k)) / Gamma(1 + k)` for `u >= 0`. Each cell is then one sum, and
below some `k` the exponentially small terms lose to `k log(1/k)` in closed
form. That last step isn't written out yet.

**The same bound elsewhere.** It holds at any shape with any feasible
multipliers. With the multipliers of the optimum at a shape `k0`, it is tight at
`k0`, and its slope in the shape there is `Lam'(k0)` (envelope theorem). So it
is off by only the square of the distance. That answers two open points of
section 2b at once, if the conjugates can be bounded over a cell of shapes:

- the cells next to the peak can be wide, which brings 1e-6 within reach;
- near the Normal, in Prentice's `Q`, the multipliers of the Normal fit give a
  bound that is continuous through `Q = 0`.

**The cut-off between rows.** Then only the nearest row feels the rounding, by
about `e^(-rho d / k)`, `d` its distance from the cut-off. If that row is a
running unit `L` rises from the limit: there is a maximum, which is worth
nothing (+2e-12 here, and 1e-301 in `tiny_rise.py`). If it is an exact failure
`L` falls, but by an amount that no cell can see at moderate `k`. Only an
analytic bound settles it.

**Done since** (`dual_bound.md`, "Case 1"): the closed-form step for the
smallest cells, and cells uniform in `k` above it. **Not done.** The conjugates'
bounds over a cell of shapes, for the uses beyond `k = 0`. The cut-off between
rows, where the exponentially small sign has to be bounded analytically.

## 3. GeneralizedF

**Its proper limits**, from the shapes `s1` and `s2`, with the spread of `y`
between two positive numbers:

| `s1` | `s2` | Limit |
|---|---|---|
| positive | positive | a member |
| positive | to infinity | GeneralizedGamma, `Q > 0`, `k = s1` |
| to infinity | positive | GeneralizedGamma, `Q < 0`, `k = s2` |
| to infinity | to infinity | Normal, the GeneralizedGamma with `Q = 0` |
| to 0 | positive or to infinity | power law cut off above |
| positive or to infinity | to 0 | Pareto law |
| to 0 | to 0 | `y = m - E1/r1 + E2/r2`, `r1 = lim s1/b`, `r2 = lim s2/b`: an exponential tail on either side. One rate can be infinite: the cut-off laws |

So the claimed list is right and complete, and closed. `B` is the highest of
the best law with two tails (it holds both cut-off laws) and the best
GeneralizedGamma.

On complete data the two-tailed law peaks at one of the ages `m`. With `A` the
mean of `max(m - y, 0)` and `C` that of `max(y - m, 0)`, its `L` is

    -n (2 log(sqrt A + sqrt C) + 1)

at the best such `m`. (Between two ages this has no peak: `sqrt A + sqrt C` is
concave there.)

**Rising from the best GeneralizedGamma.** With `1/s2 = eps` near 0, `log f`
changes by `eps ((G - k)^2 - k)/2`, `G = e^z` being the unit's Gamma value. So
`L` rises exactly when the sum over the rows of the mean of `(G - k)^2 - k`,
given each row, is above 0. For `Q < 0` take the mirror image. It's the same
sum as for the NegativeBinomial against the Poisson. If the best
GeneralizedGamma is also at least as high as the best law with two tails, a
rise proves that there's a best GeneralizedF. No rise proves nothing: another
peak can be higher. At `Q = 0` the slope in
`P` is the sum of `(w^4 - 6 w^2 + 3)/24`, `w = (y - mu)/sigma`: the sample's tails
have to be heavier than the Normal's.

**Rising from the best law with two tails.** With `b` just above 0:

- If its peak `m` is at an exact failure, `L` falls, by something of order `b`:
  the peak is rounded off. Whatever the shift, the change is below 0, as
  `log(1 + e^z) > max(z, 0)`.
- If not, every density, every `F` below `m` and every `1 - F` above it grows by
  the factor `1 + zeta(2) r1 r2 b^2`. So `L` rises exactly when the units whose
  range lies on one side of `m` (exact ones included) outweigh the sum over the
  others of `(1 - P)/P`, `P` being the row's chance.

**Level.** Without exact failures, four numbers can often give the rows' ranges
the highest chance that *any* law gives them. Then `L = B`, and many members
share it: there are best answers, and no single one.

## 4. Only units found failed and units still running

Step 3 of section 1 fails here: the law can flatten. A flat law fails a share
`p` at once and the rest never, and the best has
`V = n1 log(n1/n) + n2 log(n2/n)`, `n1` found failed and `n2` running.

- *If the failed units' mean `y` isn't above the running ones'*, every
  log-concave law is below `V`. Take `y0` with `F(y0) = n1/n`. `log F` and
  `log(1 - F)` are concave, so they lie below their tangents at `y0`, and these
  add up to `n f(y0)` times the difference of the two means. That covers both
  families and all their limits: no best answer.
- *If it is above*, some member beats `V` (tilt the flat law), and there's a
  best answer exactly when some member has `L >= B`. As `M` falls to 0, `F`
  differs by at most `M` times the range between any two ages, so the flat laws
  are the only addition to the list.

## 5. With windows (`tl`, `tr`): the list of limits

Written out here, not tested yet.

A row adds `log P(range) - log P(window)`, with the range cut to the window.
Both depend on `f` only up to a factor, so on the slope `w(y)` of `log f`. It
never rises with `y`. Any sequence of such slopes has a subsequence that
converges at all but countably many ages, to a slope that never rises, with
values from `+inf` to `-inf` (Helly). So **the ways out are the pointwise limits
of the family's slopes**, whatever the data. Given the limit slope, each row's
part follows:

- *A finite window where the slope is finite somewhere:* the density inside it is
  proportional to `exp` of the slope's integral, and 0 where the slope is
  infinite.
- *A window where the slope is `+inf` throughout:* everything is at its upper end.
  *Where it is `-inf`:* at its lower end. The row adds 0 if its range reaches that
  end, and minus infinity if not. (An exact failure on that end adds `+inf`.)
- *A window open to the left:* if the slope far to the left is above 0, nothing
  escapes. If it is 0 or below, the density doesn't fall to the left, all the
  mass goes there, and the row adds 0 if its range is open to the left too, minus
  infinity if not. The mirror image holds to the right.
- *A window open to both sides:* mass can go to both only if the slope is 0
  everywhere. That's the flat law with its share `p`.

| Family | Slopes of the members | Limits that aren't members |
|---|---|---|
| GeneralizedGamma | `t - c e^(by)`; the mirror `-t + c e^(-by)`; a falling line (`t`, `c`, `b` > 0) | one age (`+inf`, then `-inf`); a constant (0 is flat, else a power law); `t >= 0` then `-inf` at an age, and `+inf` then `-t`; and with `t = 0`, `-c e^(by)` and `c e^(-by)` |
| GeneralizedF | `r1 - (r1 + r2)/(1 + e^(-b(y - m)))` | everything in the row above, its members too; `r1` then `-r2` at an age, each from 0 to infinity; and the members' form with `r1 = 0` or with `r2 = 0` |

The shapes with `t = 0`, `r1 = 0` or `r2 = 0` are the "shapes of the family's
own". They have no finite mass on one side, so they matter only when every
window is closed on that side, or the rows open to it are found failed (running)
units. `B` is the highest `L` on this list: at most two numbers for the
GeneralizedGamma, three (or a member of the GeneralizedGamma) for the
GeneralizedF.

**`B` can be infinite here though no one age explains every row.** Take a unit
that failed at 1 and could only be seen up to 1 (`tr = 1`), and two without
windows that failed at 3 and 5. Let a Pareto law start just past 1. Units 2 and
3 keep a finite density, while the first unit's law, inside its own window,
piles up at the window's end, where it failed. `own_tr.py`: `L` is 2.6, 11.3 and
52.9 at `b` = 0.2, 0.05 and 0.01, and has no upper limit. So neither family has a
best answer when

- a failure is exact and at its own `tr`, and
- every unit whose window reaches past that age can still have failed past it, and
- the range of every other unit reaches its own `tr`.

SurPyval's fit of such data returns a point far out ("unverified", with a
log-likelihood of 2e23 in one try: rounding). The mirror image, a failure at its
own `tl`, is refused as input.

*Still to do:* the same question where some rows go to `+inf` and others to `-inf`
at once, which takes the rates, and that `L` is at most its limit at a jump of the
slope that falls on the edge of a window. (Step 6 of section 1 covers a jump
inside one.)

## 6. Tests

Seeds were fixed before each run. `direct.py` is a separate search in SurPyval's
own parameters that knows nothing of the limits.

`check_gg.py 300 1` (GeneralizedGamma): 271 samples, two in three small and
awkward (ties, touching ages, heavy censoring, 2 to 12 rows), the rest of 15 to
60 units.

| | A best answer | None | Level with `B` to 1e-9 |
|---|---|---|---|
| Small | 19 | 136 | 10 |
| 15 to 60 units | 93 | 12 | 1 |

The direct search never went above the higher of `B` and the best member, nor
reached `B` where the answer was "none". The signs of section 2 said "yes" 12
times, never wrongly.

`check_gf.py 600 3` (GeneralizedF): 279 samples of the same two kinds.

| | A best answer | None | Level with `B` to 1e-9 |
|---|---|---|---|
| Small | 2 | 157 | 13 |
| 15 to 60 units | 15 | 92 | 0 |

- The direct search never went above the higher of `B` and the best member, nor
  reached `B` where the answer was "none".
- `B` was a GeneralizedGamma in 76 samples. Where the slope from it was up (9),
  there was a best answer in 8. Where it was down (66), there was none.
- The ninth, seed 135, is a fault of the search and not of the rule
  (`near_normal.py`). The best GeneralizedGamma has `Q = 0.00285`, just past the
  end of the grid (`k = e^11`), and the slope was taken at the end. From the best
  member itself `L` falls, by 0.49 for each unit of `P`, so "none" is right.

- The first version of the direct search went to `|Q|` of 120 and "found" values
  above `B` in 31 comparisons out of 87 samples. In 60 digits every one that was
  looked at was below `B`: the values were rounding, as `e^z` had left the
  doubles. It now stops short of that, and what still looks like a disagreement
  is worked out again in 60 digits.
- The first version of the search over two shapes stopped on ridges, and the
  direct search was higher on 2 samples of 11. It now climbs along them.
- `complete.py` against the profile search: 24 samples, none differ.
- `slope_check.py`: the two formulas of section 3 against finite differences.

These searches show errors; they prove nothing. For the GeneralizedF a "none"
rests on the search over two shapes.

## 7. Open

What is left, in no order (25 December 2026; the package branches named are
the GeneralizedGamma refusal, "verified" and near-Normal ones):

- **Windows for the four families of section 8** (Gamma, Beta,
  InverseGaussian, ExpoWeibull with `tl`, `tr`).
- **BirnbaumSaunders and the falling Gompertz** (end of section 8): the first
  has an argument (`L` concave in `(u, v)`), the second needs one.
- **A GeneralizedGamma refusal on censored data, built on case 1**
  (`dual_bound.md`, "Case 1"): the closed form and the uniform cells, with a
  ceiling over the other branch and over `k >= 0.46`.
- **The ExpoWeibull's message, with `c1 > 0`** (section 8): a maximum exists,
  far out (`mu` near `e^30` and beyond), where the fit now says "not
  verified".
- **The GeneralizedGamma's search on many ages close together for their
  size**: on 100,000 and 200,000 ages near 1.7e9 with a relative spread of
  1e-6 it stops 5e-5 and 1.3e-3 short of the top, "unverified" (the second
  reading; `rng = np.random.default_rng(4); x = 1.7e9 * np.exp(rng.normal(size=100000) * 1e-6)`:
  5.38e-5 below the top, the best `Q` 0.00964307 against the fit's 0.00964208).
- **The proof's work at 300,000 distinct ages and more**: those fits end
  "not proven" at the work limit (ages rounded into groups are proven up to
  900,000 rows). The curvature bound of a Q-cell (`max z^2 sum w z^2`) and
  the one-signed sum of `D` are where the time goes.

Older points:

- **The ceiling over the shape near the Normal, and faster near the peak**
  (GeneralizedGamma, section 2b): done, in `Q` (`near_normal_q.md`).
- **A ceiling over the two shapes** (GeneralizedF), complete data first.
- **Windows:** the points at the end of section 5, then a test.
- **How far above `B` is worth calling a best answer.**
- That complete data of 4 failures never have a best GeneralizedGamma is a scan
  (81 by 81 shapes; the closest was 0.07 a unit short), not a proof.

## 8. Gamma, Beta, InverseGaussian and ExpoWeibull

Section 1 needs only the list of proper limits. All four are log-concave on
their scale. For the ExpoWeibull, with `G(z) = 1 - exp(-e^z)` and `z` the log
age scaled, `(log f)'' = (mu - 1)(log G)'' - e^z`. `-(log G)''` is at most
`e^z / 2`: it tends to that as `z` goes to `-inf` and is below it elsewhere
(checked in 40 digits on `[-30, 6]`). So `(log f)'' <= -(1 + mu) e^z / 2`, for
every `mu`, below 1 too.

| Family (scale) | Slopes of the members | Proper limits that aren't members | Can it flatten? |
|---|---|---|---|
| Gamma (log age) | `a - r e^y` | none: the spread is `psi'(a)` alone, so it fixes `a` | yes, `a` to 0 |
| Beta (`log(x/(1 - x))`) | `a - (a + b)/(1 + e^-y)` | none: no location, so a bounded spread fixes `a` and `b` (or the law leaves) | yes |
| InverseGaussian (log age) | `-1/2 - p e^y + q e^-y` | the Lévy law (`p` to 0, the mean to infinity) | **no** |
| ExpoWeibull (log age) | from `F = G(beta (y - log alpha))^mu` | the Fréchet law (`mu` to infinity with `beta log mu` fixed, approached like `1 / log mu`); the power law cut off above (`mu` to 0 with `mu beta` fixed) | yes, `beta` to 0 |

**The InverseGaussian can't flatten.** Wherever `-p e^y + q e^-y` is near `1/2`,
it changes at a rate of at least `q e^-y >= 1/2`, so the slope can't stay near 0
over a stretch. With units found failed and units still running only, `B` is
the Lévy law, not the flat law. The fixes branch already uses the Lévy law
alone. An earlier run here that added the flat law reported "none" for 15
samples on which the far search couldn't get near `B`. That was the cause.

**The ExpoWeibull's limits are real, and slow.** Along the path to each limit,
in 50 digits:

- *Power law cut off above*, sample 17: `L - B` is -5e-3, -9e-5, -2e-6 and
  -6e-10 at `beta` of `e^4`, `e^8`, `e^12` and `e^20`.
- *The same, with an exact failure at the cut-off* (sample 1): the path has to
  come from just past it. With the cut-off at the failure, `L` stops 0.5413 =
  `log(e - 1)` short. With it `1/sqrt(beta)` past, `L - B` is -6e-4 at `e^20`.
- *Fréchet* (samples 2 and 3): `L` is above `B` near the limit and falls to it
  like `1 / log mu`. Sample 2: 3.3e-3 at `log mu = 30`, 2.8e-4 at 1000. Sample
  3: 0.93 at 30 and 0.029 at 1000. So members beat the limit there, and a best
  answer exists, which an ordinary search can't see until `mu` is about
  `e^30`.

**Tests** (`check_others.py`, seeds fixed before the run). Each family is fitted
by a search over its members, and a far search starts all over a wide box and
on the way to each limit (`others.py`). Any member found above `B` is computed
again in 50 digits. Three Gamma members and one ExpoWeibull member were above
`B` only in doubles, near a rate of `e^-743` and a `z` below -745.

| Family | Samples | A best answer | None | Level with `B` to 1e-9 | Against the family's own tests |
|---|---|---|---|---|---|
| Gamma | 102 | 98 | 4 | 0 | tests 1 and 2: 0 disagree |
| Beta | 120 | 113 | 0 | 7 | tests 1 and 2: 0 disagree |
| InverseGaussian | 75 | 59 | 0 | 16 | (b): 0 disagree; it rose in all 59 |
| ExpoWeibull | 215 | 86 | 101 | 28 | no test of its own |

Two in three samples were small and awkward, the rest 15 to 60 units.
"Level" is where the search reached the limit itself: for the InverseGaussian
the Lévy law on units found failed or running, with (b) not rising.

Where the answer was "none", the far search came within 1e-3 of `B` for the
Gamma (4 of 4). For the ExpoWeibull it came within 1e-6 in 39 of 101, within
1e-3 in 4 more, and within 0.1 in the other 58. That gap is the slow approach
shown above, not a missing limit: the search is a fixed number of steps, and
it never went above `B`.

**What this settles**

- *Gamma and Beta:* without windows, with an exact or interval row, test 1
  alone is exact. With units found failed and running only, test 2 is exact
  (the tangent argument of section 4). That agrees with the package.
- *InverseGaussian:* any censoring without windows. There is a best answer
  exactly when a member beats the Lévy law. The slope (b) settles it for exact
  and running units. For other rows a rise proves one, and no rise needs the
  fit.
- *ExpoWeibull:* there is a best answer exactly when a member beats the higher
  of the Fréchet law and the cut-off law (and the flat law on units found
  failed or running). The fit has to look near `mu = e^30`, or use the sign of
  the slope at the Fréchet law, which is worked out below.

**The ExpoWeibull's slope at the Fréchet law** (`ew_slope.py`). Write
`mu = e^lam`, `beta = b / lam`, `log alpha = y_c - lam log(lam) / b`, and
`s = e^(beta (y - log alpha)) - lam`. Then:

- `s = w + w^2 / (2 lam) + O(lam^-2)`, with `w = b (y - y_c)`;
- `log F = mu log(1 - e^-s / mu) = -e^-s + O(1/mu)`;
- `log(ds/dy) = log b + w / lam + O(lam^-2)`.

So the ExpoWeibull is the Fréchet law (Gumbel-max in `w` on the log age),
with its scale bent by `w^2 / (2 lam)`. Each row adds `c_row / lam` to the
Fréchet's log likelihood:

- an exact failure adds `h(w) = w + (e^-w - 1) w^2 / 2`;
- a range `(a, b)` adds `[f(w_b) w_b^2 / 2 - f(w_a) w_a^2 / 2] / P`, with
  `f` the Gumbel density in `w` and `P` the range's probability; an end at
  0 or infinity adds nothing.

By the envelope theorem the profile over `(alpha, beta)` at `mu` is

    Lam(mu) = L_F + c1 / log mu + O(1 / log^2 mu),    c1 = sum of c_row at the Fréchet fit.

So where the Fréchet law is the best limit:

- `c1 > 0` means every large `mu` has members above it, and there is a best
  answer;
- `c1 < 0` means they come to it from below, and nothing is settled.

In 50 digits along the path, `lam (L - L_F)` tends to `c1` on the six
samples whose best limit is the Fréchet law:

| seed | rows | c1 | at log mu = 30 | 100 | 1e3 | 1e4 | 1e5 |
|---|---|---|---|---|---|---|---|
| 2 | 6 | 0.280951 | 0.0988 | 0.2269 | 0.2756 | 0.2804 | 0.2809 |
| 3 | 58 | 29.172854 | 27.75 | 28.74 | 29.13 | 29.169 | 29.1724 |
| 7 | 8 | 1.846878 | 1.483 | 1.739 | 1.836 | 1.8458 | 1.84677 |
| 8 | 12 | 15.814245 | 15.09 | 15.59 | 15.79 | 15.812 | 15.8140 |
| 9 | 52 | -0.944016 | -3.82 | -1.79 | -1.03 | -0.952 | -0.9448 |
| 10 | 6 | -0.078400 | -0.0845 | -0.0802 | -0.0786 | -0.07842 | -0.078401 |

Four of the six have `c1 > 0`. These include samples 2 and 3 above, where a
member beat `B` near `mu = e^30`. So for the ExpoWeibull a cheap test,
"`c1 > 0` at the Fréchet fit, with the Fréchet the best limit", proves a
best answer far out, where the package's search ends below the limit and
says "not verified". It doesn't settle `c1 < 0`. The second-order term is
large at moderate `mu`: sample 9 is -3.8 at `log mu = 30`, against
`c1 = -0.94`.

BirnbaumSaunders isn't log-concave on the log age for `alpha` above 2, and
Gompertz with a falling hazard needs an argument of its own. The first has
one: `L` is concave in `(u, v)`.

## Files

- `concave.py`: the best location and scale for many shapes at once.
- `limits.py`: the best cut-off laws and the best law with two tails.
- `decide.py`: `B` and the search over the shapes, for both families.
- `complete.py`: the GeneralizedGamma on complete data, with a ceiling.
- `rises.py`: the signs of sections 2 and 3.
- `shape_bounds.py`, `ceiling_inner.py`, `shape_ceiling.py`, `check_ceiling.py`: section 2b.
- `others.py`, `check_others.py`: section 8.
- `windows_by_slopes.md`: section 5 on one page. `refusals.md`: drafts for the fix
  session, and how often a best answer exists.
- `data.py`, `direct.py`, `check_gg.py`, `check_gf.py`: the random tests.
- `rate_at_zero.py`, `dual_at_zero.py`: section 2c. `dual_bound.md`, `dual_bound.py`: the dual
  bound on its own, its proof, rounding and certified check.
- `case1_closed.py`: case 1 of section 2c closed, every small shape (`dual_bound.md`).
- `ew_slope.py`: the ExpoWeibull's slope at the Fréchet law, in `1 / log mu` (section 8).
- `near_normal_q.md`, `near_normal_q.py`, `near_normal_check.py`, `near_normal_study.py`,
  `near_normal_sound.py`: the ceiling next to the Normal, in Prentice's Q (a prototype).
- `tiny_rise.py`, `own_tr.py`, `near_normal.py`, `slope_check.py`, `check_accuracy.py`: single checks
  in high precision.
