# PH and PO with a baseline the covariates do not add to

What is built: `surpyval/univariate/regression/_baseline_cover.py` (the argument in short is its
docstring), `_baseline_curves.py`, `_covered.py`, `_baseline_scan.py`, `_grouped_ages.py`.

**Status.** Written argument, one author. Not read by anyone else yet.

## 1. The form

`v = a + b y`, `b > 0`, `y` the age or its log, `G` the law of `v`. `psi = log(-log(1 - G))` (hazard) or
`log(G / (1 - G))` (odds), `z = psi(v) + x'gamma`, `lam = log psi'`.

| row | adds |
|---|---|
| failed at `y` | `log b + lam(v) + g0(z)` |
| running at `y` | `g1(z)` |
| found failed by `y` | `g2(z)` |

Hazard: `g0 = z - e^z`, `g1 = -e^z`, `g2 = log(1 - exp(-e^z))`. Odds: `g0 = z - 2 log(1 + e^z)`,
`g1 = -log(1 + e^z)`, `g2 = z - log(1 + e^z)`. All concave.

**Lemma 1.** If `sum n s x = 0` in every column and each `s` is a slope that its `g` has, then at every
`(a, b, gamma)`: `L <= B_s(a, b) = sum_F n (log b + lam(v)) + sum n (g*(s) + s psi(v))`,
`g*(s) = sup_z g(z) - s z`. *Proof.* `g(z) <= g*(s) + s z`, and `sum n s x'gamma = 0`. QED.

**Lemma 2 (a cell).** `v = v0 + V delta`, `|delta_k| <= 1`, `s(delta) = s0 + D delta` with `sum n D x = 0`, all
`s(delta)` slopes that `g` has. With `s0` the slope at `z0 = psi(v0) + x'gamma0`:

    B <= L(centre) + grad . delta + delta' M delta / 2,
    M = sum n [ (d sup lam'' + sup s psi'') V V' + psi'(v0) (D V' + V D') + sup g*'' D D' ] - N_F e e' / b_max^2

the sups over what `v` and `s` reach in the cell. *Proof.* Taylor with the second derivative at a point
between, for `lam`, `psi`, `g*` and `log b`. `s(delta) psi(v) = s(delta) [psi0 + psi0' V delta] + s(delta) psi''(w) (V delta)^2 / 2`.
The terms in `D delta` alone are `D delta (psi0 + g*'(s0)) = D delta (psi0 - z0) = -D delta x'gamma0`, whose sum is 0. QED.
A parabola on a square has its most at a corner, on a side or at its own top (`_top`). Where the centre is
near `b = 0`, `log b` is replaced by its tangent at another point.

`g*''` at the slope `s` is `1 / |g''|` at its `z`. `|g''|` as a function of `s`: hazard `1 - s`, `-s`, and for `g2`
`s (w + s - 1)` with `s = w / (e^w - 1)`, which rises from 0 and falls to 0 (at `s = 1` and `0`); odds `2p(1-p)`,
`p(1-p)`. Each is least at an end of a range of `s`.

A row may have `D = 0` (its `s` held): then nothing is asked of its `g*''`.

## 2. Far out

`v = r c`, `c = cos u + y sin u`. `F(v) = v psi'(v)`. `r dB/dr = N_F + sum_F n v lam'(v) + sum n s F(v)`. (1)

Rows that are running may be dropped (`g1 <= 0`), and so may those found failed (`g2 <= 0`).

**By size.** On each side of 0, `F = -+|v|^k [exp|v|] + rest`, rest in `[low, high]`, and `v lam' <= most`, or `<= |v|` on a
steep side. Powers: their sum is `r^k` times what it is at the arc. If it is `<= 0` there and makes up for the
constants, it does so further out. Exponentials: let `K` be rows with a term below 0 whose `|c|` over the wedge is
at least that of every row with a term above 0. Each term above 0, each line, power and constant over
`sum_K |s| n |v| exp|v|` falls as `r` rises. So if the sum is `<= 0` at the arc it stays so. For a failure whose own
term is below 0, `|v| - |s| |v| exp|v| / 2 <= log(2 / |s|)` or 0, and the other half stays in `K`.

**By order.** `F` rises (section 3) and `v` rises with `y`. Let `F+ = max(F, 0)`. With the rows in order of `y`,
`sum n s F+ = sum_k T_k (F+_k - F+_(k-1))`, `T_k` the sum of `n s` from row `k` on. If every `T_k <= 0` for the rows that can be
above 0, this is at most `(max_(k <= j) T_k) F+(v_j)` for any `j`, and `F+(v_j)` rises with `r`. The mirror image holds
below 0. On a steep side `|v| <= 3 + e^-3 |F|`.

**On the arc and between two distances.** `psi` rises. `lam` falls, rises, or falls and then rises
(`lam' < 0`; `> 0`; the sign of `v`): it is most at an end. `g*(s) + s psi` is taken at the better end.

## 3. The curves

`certify_curves.py` shows on a bounded range, in ball arithmetic, for every curve: the bounds `_FOURTH` on
`psi''''` and `lam''''`; the rests and `v lam'` within `_SIDES`; `F` rises (`1 + v lam' > 0`); and `v lam'` falls where `F` has no
power. It found one number of the first version false (0.5 for `psi''''` on the gentle side of the steep curves;
it reaches 0.95). Outside of the range, by hand:

- **Logistic, hazard, `v > 12`.** `q = e^-v`, `sig = 1/(1+q)`, `H = v + log(1+q)`. `F = v sig / H < 1` as `H > v`.
  `lam' = q/(1+q) - sig/H`. `1 + v lam' >= 1 - F > 0`. `v lam' <= 0` as `q H < 1`. `(v lam')' = (v q/(1+q))' - F' < 0`.
- **Largest, hazard, `v > 12`.** `x = e^-v`, `H = v + O(x)`, `H > v`, `sig = x/(e^x - 1)` in `(1-x, 1)`: the same steps.
- **Logistic, hazard, `v < -12`.** `p = e^v`, `psi = v + log(1 - p/2 + ...)`: `0 < 1 - psi' < p`, `0 < -lam' < p`.
- **Smallest, odds, `v < -12`.** `w = e^v`, `psi = log(e^w - 1)`: `0 < psi' - 1 < w`, `0 < lam' < w`.
- **Smallest, odds, `v > 3`.** `psi' = w/(1 - e^-w) >= w`, the rest `v w/(e^w - 1)`, `lam' = 1 - w/(e^w - 1)` in `(0, 1)`. (The first and
  last hold for all `v`.)
- **Largest, hazard, `v < -3`.** `w = e^-v`, `G = e^-w`, `H = -log(1-G)`. `psi' = w G/((1-G) H) >= w`, as
  `H <= G/(1-G)`. `lam' = -1 + w (H-G)/((1-G) H) >= -1`, as `H >= G`. (Both for all `v`.) The rests are below `|v| w G`.
- **Largest, odds:** the mirror image.
- **Normal, `v < -8`,** `m = |v|`, `h = phi/Phi`: `m < h < m + 1/m - 2/m^3 + 10/m^5`. The rest is `-m(h - m)` in
  `(-1, 0)`, `v lam' = m(h - m)` in `(0, 1)`, but for terms of the size of `phi(m)`, below the room `2/m^2 - 10/m^4`.
  Fourth derivatives: the Mills ratio is `M(m) = integral of exp(-m t - t^2/2)`, with
  `k!/m^(k+1) (1 - (k+1)(k+2)/(2m^2)) <= |M^(k)| <= k!/m^(k+1)`, so that of `log M` is at most `90/m^4 < 0.03`.
- **Normal, hazard, `v > 8`,** `h = phi/S = v + r`, `H = v^2/2 + c`, `c = log(2 pi)/2 - log M` in `(0.919 + log v, 0.919 + log v + 1/v^2)`.
  `F = v h/H < 2`, as `v r < 1 < 2c`. `lam' = r - h/H < 0`, as `r < 1/v`, `h/H > 1.8/v`. `1/v + r - h/H > 0`: `h/H <= (2/v)(1 + 1/v^2)/(1 + 2c/v^2)`,
  and `1/v + r >= 2/v - 2/v^3`; `2c > 5.9`. `(v lam')' = (v r)' - F'`, below 0 by two bounds, with `e = 1/v^2`:
  - `r' = h r - 1`, so `(v r)' = r + v (v r - 1) + v r^2`. With `r < 1/v - 2/v^3 + 10/v^5` it is below `4/v^3 + 34/v^5 < 5/v^3`.
  - `F' = F (1/v + r - h/H)`. The bracket is at least `(2/v) 2e (c - 1 - c e)/(1 + 2 c e) > 7/v^3`, as `c > 2.99`, and
    `F >= 2/(1 + 2 (c + e) e) > 1.8`. So `F' > 12/v^3`.
- **Normal, odds:** `v > 8` is the mirror image of `v < -8`.

## 4. Units that failed between two ages

With `d = psi(v2) - psi(v1) > 0` and `omega(d) = log(1 - e^-d)`, exactly:

- odds: `log(F2 - F1) = g2(z2) + g1(z1) + omega(d)`;
- hazards: `log(S1 - S2) = g1(z1) + g2(z2 + omega(d))`, as `log(e^psi2 - e^psi1) = psi2 + omega(d)`.

So Lemma 1 holds with one more term `q omega(d)`, `q = 1` or `q = s2 >= 0`, free of the coefficients. In a cell, `omega` is
concave and rises, and minus its second derivative falls with `d`. With `d - d0 = x + e`, `x` the linear part and `|e| <= off`,

    omega(d) <= omega0 + omega0' (x + e) - (K/2) [(1 - c) x^2 - (1/c - 1) off^2],   0 < c < 1,

`K` minus the second derivative of `omega` at the most of `d`. `omega0' e` goes into the parabola through the second
derivative of `d` along a line, with `G = V2 - V1` and `p2`, `p3`, `p4` the derivatives of `psi`:

    p2(v2) V2^2 - p2(v1) V1^2 = (p2(v2) - p2(v1)) V1^2 + p2(v2) (2 V1 G + G^2).

Along the line the first bracket moves at the rate `p3(v2) V2 - p3(v1) V1`, at most `sup|p4| (v2 - v1) |V1| + sup|p3| |G|` in
size. `p3` is bounded by its size at an end and the bound on `p4`. In a cell that reaches near `b = 0`, `omega` is taken at its
most, a number.

Far out a range is dropped: its log chance is at most 0.

`check_ranges.py`: 47,000 points in random cells, none above its ceiling.

## 5. What stays open

- Truncation.
- Covariates that take in a constant or nearly so (30 and 31), and no failure with every covariate at 0. The
  limits are then other models (a Weibull hazards model, LogLogistic odds, a hazard that begins at a
  threshold) whose best value `B` is finite, and the fit has to beat `B`.
- Gompertz odds, the Gamma baselines and those of three parameters: `psi` is not a function of one `v`.
- The accelerated failure time models on the whole line with a covariate that is a measurement: `r_i = exp(x_i'c)`
  is tied across the units. With `m = mu / sigma` held the likelihood is still not concave in `c` (a Normal's
  exact failure with `r x < m / 2`).

## 6. Two peaks

`PH(LogLogistic)`, covariate 30 and 31, 12 failures (`test_baseline_cover.FAR`): `L` = -34.2991 at (9.49, 4.54, -0.0064) and
-33.1935 at (5.89, 3145, -0.245). `scan.py`, `study.py`: how often the fit stopped at the lower one.
`two_peaks.py`: none with two in 100 ordinary samples of a Normal's and a Logistic's hazards.

## 7. What the data need

`_data_say.py`; its docstring has the argument. A *way out*: `m` never falling with the age and `gamma`, `m` not 0
throughout, with `m + x'gamma` 0 at failures, `<= 0` running, `>= 0` found failed.

- **Odds.** No way out, two ages, and a failure at a known age: a maximum. *Proof.* `J(u, gamma)`, the rows' concave part, has no
  direction in the closed cone (`u` never falling) along which it does not fall, but those with `u = 0` and `x'gamma = 0`. So
  `sup over gamma of J <= C - c |u|` on it. With `V` the largest `|v|` and `D` the distance of the two ages, `b <= 2 V / D` and
  `log(b psi') <= log(2V/D) + log psi'`, at most a constant and `2 log V`, or `|v|` where `|psi| ~ e^|v|`: of lower order than `|u|`.
  If `V` stays bounded, `b` goes to 0 and the failures' `log b` to minus infinity. QED. Only half: with a way out there can be a maximum.
- **Hazards.** `psi ~ kappa log v` above 0. Failures at an age whose `v` is above 0 and not the first have `b psi'(v) <= kappa / (y - y1)`
  and a constant. If ages below one with `v` bounded are left, their `u` is of the order `-b` or lower, against `log b`. So only
  the first age can gain. *If `kappa Lambda < n1` there is no upper limit:* the path in `check_no_limit.py`. *If more, and no way
  out:* the two certificates of `_bounded`, a part of the `c |u|` of the first added to the second.

*Checks.* `check_no_limit.py`, seeds 1 to 3: every verdict of "no upper limit" (some 580) followed along its path to `log b = 160`: all rise.
`check_exists.py`, random samples of 3 to 8 units: no "there is one" where a look far out rises.

`LogisticPH.fit([1, 5, 6, 7, 8], Z=[0, 1, 1.1, 1, 1.1])` returns a peak in the middle: it is not refused, and says `maximum_exists` is `False`.

**Put right while writing the proofs out (`docs/proofs/regressions.rst`).**

- *A unit found failed after every other age* was left out for "no upper limit" too. That is right for an upper limit and wrong
  for its absence: `LogisticPH`, failures 1, 5, 6, 7, 8 with covariate 0, 1, 1.1, 1, 1.1 and one found failed by 9 with 5 was said to have
  none, and has -12, -22, -27, -39, -62, -106 at `log b = 0, 2, 4, 8, 16, 30`, best over the rest, from a search. It now counts in `Lambda`.
- *`kappa Lambda` more than `n1` is not enough.* `v` at the first age can grow as `b^e`, `0 < e < 1`: `NormalPH`, ages 1, 1, 2, 2 with covariate
  0.7, 0.7, 1, 1.01 has no upper limit by `e = 0.7` and 2.82 > 2 at `e = 0`. The condition is now for every `e < 1` (Theorems 11 and 12), and the code asks
  exactly that: its two linear programmes are each other's dual, so that without a way out only equality is left open.
- *The sums `T` from the third age on* need no sign for the hazards: `u` there is within a constant of that of the second age
  wherever `v_2 >= b (y_2 - y_1) / 2`.

**How common** (`how_common.py 100`, seed 11): no upper limit in 0 of 2400 samples of 25 to 80 rows with one or two covariates, half of them with the
first failure at the largest covariate, and a maximum proven in all; in 7 of 800 samples of 8 rows, with 70 open.

**Two best answers under the odds** (`odds_two_best.py`; Theorem 16). Ages 10, 38, 39, 41, 42, 70 in both groups, covariate 30 and 31, `NormalPO`: the two
mirror images are at -51.25398 and the point between them at -51.28320. With ages of -30, -1, 1, 30 the middle is higher and the other two are lower peaks.
Other baselines have no such mirror; `odds_peaks.py` looks for two peaks there, and has not been run for long enough to say anything.

**`_never_rises`, a second fault.** The weight halved on the steep side was carried to the other side, where the largest law's odds then counted half of
a failure's harm: `PO(GumbelLEV)`, `v = (3.692, 6.976)`, `s = (0.797, -0.525)`, one failed and one running, certified with a slope of 0.268 at the arc. The function
is now tested by itself against the slope that it bounds, for every curve; whole fits had shown nothing.

## A covariate far from 0: the ordinary peak is kept

`moved_far.py OUT FROM TO` in two checkouts, `moved_far_compare.py NEW OLD`: 220 small samples (LogLogistic, Logistic),
means of the covariate 20, 60, 300. The look over every baseline (`best_start`) used to move 12 ordinary peaks to a
baseline with 98% of its failures in 0.025 of the range of the ages or less (ordinary peaks: 0.37 or more), and 3 to a shape
of 1e16 and "no finite maximum". Now none of them moves. The 12 say "local maximum", warn, name `center=True`, and
`maximum_check()` gives the higher point; the 3 are as they were. The line is drawn at 0.05 (`closes_on_one_age`).
Where the first search settles nowhere, the look still helps (4 end higher).

## What of the conformance suite was run on this branch

For PH, PO, AFT and Logistic cases: the maximum, stopped-search, proof-record and Wald tests; of `test_options.py` the fresh-fit,
estimation and bootstrap cases, the quick cases, and of the slow ones on bounds every 70th in the order collected (the first, the
71st ...). The other slow ones, 7,089 of 7,192, were not run on this branch.
