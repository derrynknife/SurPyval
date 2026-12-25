# The GeneralizedGamma next to the Normal, in Prentice's Q

The package's "verified" for the GeneralizedGamma on failures at known ages
uses a ceiling over the shapes in the coordinate `beta`. There the profile is
`p(beta) = log beta + H(D(beta))`. Next to the Normal (`beta`, and `Q`, near
0) the cell bounds fail. The best shape is `k ~ 1/beta^2`, so `p''` is a
difference of terms of size `1/beta^2`. Also, `k D'` multiplies the rounding
of the ages' mean by `1/beta^2`. A fit there stays "not proven": LogNormal
ages at 10,000 rows (`Q = -0.014`) and at 100,000 rows (`Q = 0.0045`) are
two such cases.

This note bounds the profile in `Q` itself, through the dual bound of
`dual_bound.md`. That bound is smooth through `Q = 0`. `near_normal_q.py` is a
prototype in double precision. It verifies those samples and every other one
tried, and costs 25 ms at 100 rows, 0.25 s at 10,000 rows and 2 to 4 s at
100,000 rows.

## The bound at a fixed Q

Take the ages' logs, standardized to mean 0 and spread 1: `y_i` with shares
`w_i` summing to 1. For `Q != 0` a member is `omega = rho y - a`, with
`rho > 0`. A failure adds `log rho + f_Q(omega)` to the log likelihood a
unit, where

    f_Q(omega) = c(Q) - (e^(Q omega) - 1 - Q omega) / Q^2,
    c(Q) = log|Q| + h(1/Q^2),
    h(k) = k log k - k - log Gamma(k).

`f_Q` is concave. For `Q = 0` it is the Normal's,
`-log(2 pi)/2 - omega^2/2`.

**The conjugate.** `f_Q*(l) = sup over omega of (f_Q(omega) - l omega)` is
`c(Q) + psi(l Q) / Q^2` for `l Q < 1`, and `+infinity` otherwise, with

    psi(z) = z + (1 - z) log(1 - z) = z^2/2 + z^3/6 + z^4/12 + ...

*Proof.* Put `t = Q omega` and `z = l Q`. Then we need
`sup over t of -(e^t - 1 - t + z t) / Q^2`. The slope is 0 at `e^t = 1 - z`,
where `e^t - 1 - t + z t = -z - (1 - z) log(1 - z)`. ∎

So `f_Q*(l) = c(Q) + l^2 g(l Q)`, with `g(z) = psi(z)/z^2`. Both parts are
smooth through `Q = 0`:

- `c(Q) = -log(2 pi)/2 - Q^2/12 + Q^6/360 - ...` (Stirling's series);
- `g(0) = 1/2`, which gives the Normal's conjugate `l^2/2` at `Q = 0`.

**The bound** (weak duality, as in `dual_bound.md`). Let the multipliers `lam_i`
satisfy `sum w lam = 0`, `T = sum w lam y < 0` and `lam_i Q < 1`. Then the
profile a unit at `Q` is at most

    d(Q; lam) = c(Q) + sum w lam^2 g(lam Q) - log(-T) - 1.

**The multipliers.** At the shape `k = 1/Q^2`, the profile's best member,
through the package's `beta` (on `v = y` for `Q > 0`, `v = -y` below), gives

    lam_i = -expm1(beta v_i - D(beta)) / Q,    D(beta) = log sum w e^(beta v).

These sum to 0 at any `beta`, since `sum w e^(beta v - D) = 1`. At the best
`beta` they are the Karush-Kuhn-Tucker multipliers, and `d` equals the
profile. At `Q = 0` they are `-y`, the Normal's residuals with the sign
changed, and `T = -1`.

**Checks** (`near_normal_check.py`, 30 digits). With the Normal's
multipliers on 40 Weibull log ages:

- `d` is above the profile at every `Q` from -0.3 to 0.1;
- it equals the profile at `Q = 0`, to 7e-17;
- its slope at 0 is `-skewness/6`, the profile's own, to 1e-12;
- it exceeds the profile by about `0.54 Q^2`.

So the Normal's own multipliers verify only right next to 0. A fit at
`Q = 0.03` needs its own.

## A cell of Q

With the multipliers of the middle `Q_m` of a cell `[Q_a, Q_b]`, the bound
has the profile's value and slope at `Q_m`. But with the multipliers held,
it curves up. On the two samples of `near_normal_study.py`, `d''` was about +0.3 a unit,
against the profile's -0.15. So one set of multipliers does not cover a
neighbourhood, and each cell takes its own. On the cell, with `h` its half
width,

    d(Q; lam) <= d(Q_m) + |d'(Q_m)| h + max(C, 0) h^2 / 2,
    C = -1/6 + max(Q_a^4, Q_b^4) / 12 + sum w lam^4 g''(max(lam Q_a, lam Q_b)).

Two facts give `C`:

- *`g''` rises on `z < 1`.* `g(z) = int_0^1 (1 - t) / (1 - z t) dt` (term by
  term from the series, and by continuation for `z < 1`). So every
  derivative, `int_0^1 (1 - t) j! t^j / (1 - z t)^(j+1) dt`, is positive.
- *`c'' <= -1/6 + Q^4/12` for `|Q| <= 0.5`.* This is Stirling's series with
  its first two terms. Its remainder alternates in sign: `h` is
  `log k / 2 - log(2 pi)/2` less Binet's function, which is completely
  monotone. Checked in 40 digits at 8 points: `c''` is -0.16666667 at 0.01
  and -0.16171 at 0.5, and `c'''` is positive there.

Next to the peak `Q*`, a cell has to be about `sqrt(margin / 0.3)` wide. Away
from it, a cell can be about as wide as its distance from `Q*`. So the first
cells are laid out geometrically about the fit's `Q`, steps of
`sqrt(margin) 3^j`. They take 16 to 84 cells in all.

## The other shapes: beta-cells with the shape held

The rest of the parameter space is `|Q| > Q0`, that is `k < K = 1/Q0^2`, on
both branches. It goes to the package's `beta`-cells with the shape held to
`k <= K`:

    H_K(D) = H(D) where D >= h'(K), else h(K) - K D.

`H_K` falls with `D` as `H` does, so the first-order bound stands. Where every
shape in a cell is held at `K`, the profile `log beta + h(K) - K D(beta)` is
concave. There `p'' <= -1/beta^2 - K D''`, and `K D'` multiplies the
rounding of the mean by `K` only. Next to `beta = 0` this profile falls to
`-infinity`, because `D >= 0`. So the cells start at
`beta0 = exp(target - margin - h(K))`, below which `log beta + h(K)` is under
the target. The trouble next to 0 is gone. With `Q0 = 0.5` this took 52 to
126 cells.

## What it gives (`near_normal_q.py`, doubles)

The cost script's samples, with the package's fit:

| Rows | law | Q | package | in Q: gap | Q-cells, beta-cells | time |
|---|---|---|---|---|---|---|
| 100 | Weibull | 0.70 | verified | 4.4e-7 | 16, 88 | 22 ms |
| 100 | LogNormal | 0.43 | verified | 7.4e-7 | 55, 56 | 51 ms |
| 1,000 | LogNormal | 0.087 | verified | 1.6e-7 | 55, 52 | 75 ms |
| 10,000 | Weibull | 1.01 | verified | 6.0e-9 | 26, 114 | 241 ms |
| 10,000 | LogNormal | -0.014 | **not proven** | 1.5e-7 | 59, 60 | 250 ms |
| 10,000 | Normal | 0.59 | verified | 8.6e-7 | 20, 116 | 251 ms |
| 100,000 | Weibull | 1.00 | verified | 2.9e-7 | 84, 120 | 4.3 s |
| 100,000 | LogNormal | 0.0045 | **not proven** | 1.6e-7 | 67, 62 | 2.1 s |
| 100,000 | Normal | 0.61 | verified | 3.1e-8 | 28, 126 | 2.1 s |

`near_normal_sound.py` (two runs of 25 seeds, 0 and 25) checked 45 random samples: 20 to 5,000 rows,
Weibull, LogNormal and Normal ages, spreads from 0.2 to 1.5. The package
verifies 42 of them, and this prototype verifies all 45. In none is the
profile, from a search in 600 points and a bounded line search on each
branch, above the fit plus the gap claimed. The closest was 1.3e-9 below it.

## In the package (claude/build-generalized-gamma-near-normal)

The package version keeps this split, with three changes:

- `Q0 = 0.1` (the held shape `k <= 100`). That keeps almost every Q-cell
  where `beta max|y| <= 1`.
- The sums are in closed form. With the profile's multipliers at `beta`,
  `z_i = lam_i Q = -expm1(beta v_i - D)`, so:
  - `sum w psi(z) = W (beta D' - D)`;
  - `-T = W D' / |Q|`;
  - `d'(Q_m) = W c'(Q_m) + W (2 D - beta D') / Q_m^3`;
  - `sum w z^2 = W expm1(D(2 beta) - 2 D(beta))`.

  So a Q-cell needs only `D`, `D'` and `D(2 beta)`. These come from the
  ages' power moments, with no pass over the rows. The curvature is bounded
  with `g''(x+) max z^2 sum w z^2 / Q^4`.
- Rounding:
  - `D` is held to `_D_ROUND`.
  - The centred `D'` is taken from the moments as
    `(R1 - M1 S)/(1 + S)`, so the ages' weighted mean `M1` enters only
    times `S`. It is held to a few eps of the moments of `|v|`. Its error
    over `Q`, when taken as the tilted mean less the weighted mean, was the
    whole tolerance at 100,000 rows.
  - The location's feasibility needs no repair: these multipliers sum to 0
    exactly for the exact `D`, and the closed forms are evaluated at the
    ends of `D`'s and `D'`'s intervals.

The ceiling alone takes 14 to 16 ms at 100 rows, 40 to 62 ms at 10,000
and 0.32 to 0.42 s at 100,000. Every sample of the table verifies. In 80
random fits none was above its gap.

## Still open

1. **Censored rows.** The same bound holds with running units, whose
   conjugate is the one-dimensional `s*` of `dual_bound.md`, here in `Q`.
   It has no closed form.
2. **The curvature bound** `max z^2 sum w z^2` is cruder than
   `sum w lam^4 g''(lam Q)`. It costs about three times the cells (174
   against 55 on one sample), which is cheap at tens of numbers a cell.
