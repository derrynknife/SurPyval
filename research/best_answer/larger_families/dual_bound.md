# A dual bound on the GeneralizedGamma's likelihood at a shape

This note stands alone. It says how high the likelihood of a GeneralizedGamma
can be over its location and scale at a fixed shape, for failures at known
ages and units still running. It gives the statement, the proof, what is
computed, and the rounding in each step. `dual_bound.py` checks it in about a
minute.

## Setting

Work on the log ages. There are exact failures at log ages `y_i`, with counts
`n_i > 0`, and running units (right censored) at log ages `s_j`, with counts
`m_j > 0`. Let `N_e = sum n_i` be the number of failures, and take
`N_e >= 1`.

Take the branch `Q > 0` of the GeneralizedGamma, with shape `k = 1/Q^2 > 0`.
On the log age `y`, a member is `U = rho y - a` with `rho > 0` and real `a`,
where `U` has the log density

    g_k(u) = u - e^(u/k) - log Gamma(1 + k).

`U` is `k log G` with `G` a Gamma(`k`, 1) variable, so `e^(g_k)` is a density
for every `k > 0`. A failure at `y` adds `log rho + g_k(rho y - a)` to the log
likelihood. A running unit at `s` adds `log S_k(rho s - a)`, where

    S_k(u) = P(U > u) = Q(k, e^(u/k))   (the upper regularised incomplete gamma).

So the log likelihood at the shape `k` is

    L_k(rho, a) = sum_i n_i [log rho + g_k(rho y_i - a)] + sum_j m_j log S_k(rho s_j - a),

and the quantity bounded is `Lam(k) = sup over rho > 0 and a of L_k(rho, a)`.

The branch `Q < 0` is the same with `y` replaced by `-y`. A running unit then
adds `log F_k`, the lower tail, and the bound below changes as noted at the
end.

As `k` falls to 0, `g_k(u)` tends to `u` for `u <= 0` and to `-infinity` for
`u > 0`. The limit is a power law in the age, cut off above at `y = a/rho`,
which is the law `B` of the README's section 2.

## Statement

For a function `f`, write `f*(l) = sup over u of (f(u) - l u)`, its conjugate
(the convex conjugate of `-f`, read at `-l`).

**Theorem.** Fix `k > 0`. Take any reals `lambda_i` (one for each failure) and
`mu_j` (one for each running unit) with

    sum_i n_i lambda_i + sum_j m_j mu_j = 0,                        (1)
    T = sum_i n_i lambda_i y_i + sum_j m_j mu_j s_j < 0.             (2)

Then

    Lam(k) <= D_k(lambda, mu) = sum_i n_i g_k*(lambda_i) + sum_j m_j s_k*(mu_j)
                                + N_e (log(N_e / -T) - 1),

with `s_k = log S_k`. The conjugates are:

- `g_k*(l) = k (1 - l) (log(k (1 - l)) - 1) - log Gamma(1 + k)` for `l < 1`;
  `-log Gamma(1 + k)` at `l = 1`; and `+infinity` for `l > 1`;
- `s_k*(m)` is finite for `m < 0`, is 0 at `m = 0`, and is `+infinity` for
  `m > 0`. Where it is finite, it is the highest value of a concave function
  of one variable, since `S_k` is log-concave.

No concavity of `L_k` is used, and nothing about the data beyond (1) and (2).
The bound holds at every shape, for every choice of the multipliers.

## Proof

Fix `rho > 0` and `a`, and write `u_i = rho y_i - a` and `v_j = rho s_j - a`.
Then

    sum_i n_i lambda_i u_i + sum_j m_j mu_j v_j
        = rho T - a (sum_i n_i lambda_i + sum_j m_j mu_j) = rho T,

by (1). Add and subtract this sum in `L_k`:

    L_k(rho, a) = sum_i n_i [g_k(u_i) - lambda_i u_i] + sum_j m_j [s_k(v_j) - mu_j v_j]
                  + N_e log rho + rho T.

Each bracket is at most its conjugate, and the counts are positive. By (2),
`N_e log rho + rho T` is highest at `rho = N_e / -T`, where it is
`N_e (log(N_e / -T) - 1)`. So `L_k(rho, a) <= D_k(lambda, mu)` for every
`rho > 0` and `a`, and so `Lam(k) <= D_k`. ∎

*The conjugate of `g_k`.* We need `sup over u of (1 - l) u - e^(u/k)`, less
`log Gamma(1 + k)`.

- For `l < 1` the slope `(1 - l) - e^(u/k)/k` is 0 at `e^(u/k) = k (1 - l)`,
  and the value there is `k (1 - l) (log(k (1 - l)) - 1)`.
- At `l = 1` the supremum is 0, approached as `u` falls to `-infinity`.
- For `l > 1` it is infinite.

*`S_k` is log-concave*: `e^(g_k)` is a log-concave density (`g_k` is concave),
so its tail is log-concave (Prékopa). Then `s_k(v) - m v` is concave in `v`,
and its supremum is a one-dimensional concave search. For `m < 0` it is
finite: `s_k(v) - m v` is at most `-m v` for `v < 0`, and for `k <= 1` the
second bound below gives `s_k(v) <= log k - log Gamma(1 + k) + (k - 1) v / k
- e^(v/k)`, which falls faster than any line as `v` grows. For `k > 1`,
`Gamma(k, X) <= X^(k-1) e^(-X) / (1 - (k - 1)/X)` once `X = e^(v/k) > k - 1`,
to the same effect. At `m = 0` the supremum is 0, as `v` falls. For `m > 0`
it is infinite, as `v` falls.

## Two upper bounds on `S_k` in closed form

These are what makes the bound computable with rounding under control. Both
hold for every `u`.

1. `S_k(u) <= 1 - e^(u - e^(u/k)) / Gamma(1 + k)`, for all `k > 0`.
   For `w <= u`, `e^(w/k) <= e^(u/k)`, so
   `F_k(u) = int_{-inf}^u e^(w - e^(w/k)) dw / Gamma(1 + k) >= e^(-e^(u/k)) e^u / Gamma(1 + k)`.
2. `S_k(u) <= k X^(k - 1) e^(-X) / Gamma(1 + k)`, `X = e^(u/k)`, for `k <= 1`.
   Substituting `x = e^(w/k)` gives `S_k(u) = Gamma(k, X) / Gamma(k)`. Then
   `Gamma(k, X) = int_X^inf x^(k-1) e^(-x) dx <= X^(k-1) e^(-X)`, because
   `x^(k-1)` falls for `k <= 1`.

The first is close where `u` is well below 0 compared with `k`. The second is
close past 0. At `k = 0` the first is exact: `S_0(u) = 1 - e^u`.

Check 1 of `dual_bound.py` compares both with mpmath's incomplete gamma at 50
digits. It covers 7 shapes from 0.001 to 3 and 91 points from -6 to 3: the
bound is never below `S_k`. At `k = 1` the second bound is exact, and the
largest excess there, 2.6e-51 relative, is rounding.

## The multipliers of the cut-off law (`k` near 0)

At `k = 0` the problem is concave, and the best cut-off law has
Karush-Kuhn-Tucker multipliers. Let the cut be at the last failure `y_T`,
with `n_T` failures there and every running unit below it (case 1 of the
README, section 2c). Let `rho*` be the best rate. Then take:

- `lambda_i = 1` for the failures below the cut. There `g_0` has slope 1.
- `mu_j = -t_j`, with `t_j = F_j / S_j = e^(v_j) / (1 - e^(v_j))` and
  `v_j = rho* (s_j - y_T)`. This is the slope of `log(1 - e^v)`.
- `lambda_T = (sum_j m_j t_j - (N_e - n_T)) / n_T`, chosen so that (1) holds.

Then `1 - lambda_T = (N_e - sum_j m_j t_j) / n_T`. At `k = 0`, `D_0` is the
law's own log likelihood, `B` (strong duality). For `k > 0`, the shape enters
only through the conjugates:

    D_k - B = (N_e - sum m_j t_j) k (log(k (N_e - sum m_j t_j) / n_T) - 1)
              - N_e log Gamma(1 + k)
              + sum_j m_j (s_k*(-t_j) - s_0*(-t_j)).

- The first term is the deficit. It is about `-(N_e - sum m t) k log(1/k)`,
  and negative while `k (N_e - sum m t) < e n_T`.
- The second term is at most `gamma k N_e` (Euler's gamma), since
  `log Gamma(1 + k) >= -gamma k`.
- The running units' terms are of order `k`, and below 0 where those units are
  well below the cut. For `u` well below 0, `F_k(u)` is about
  `e^u / Gamma(1 + k)`, which is above `F_0(u) = e^u`. So
  `s_k*(-t) - s_0*(-t)` is about `-gamma k t`.

  An earlier draft (README, section 2c) called these terms "exponentially
  small". That is wrong: only their part beyond the factor `1/Gamma(1 + k)` is
  exponentially small.

So `D_k < B` for every small `k`: no member at such a shape reaches the
limit. Section 2c of the README states this for case 1.

## What is computed, and with what rounding

`dual_bound.py`, check 3, does the computation two ways on the README's
example: failures at 0, 0.4, 0.9 and 1, and running units at 0.2 and 0.5. The
cut is at the failure at 1, with `rho* = 2.78242...`.

**(a) Found, in 50 digits.** The conjugates `s_k*` are found by root finding
on `s_k'(v) = mu`, with `S_k` from mpmath's incomplete gamma. This shows how
close the bound is, but proves nothing about rounding.

**(b) Certified.** Each step either is exact or rounds upward:

1. *The law and the multipliers.* `rho*` and the `t_j` are found in double
   precision. They need not be the exact optimum: the bound holds for any
   multipliers. They are taken as the exact numbers their doubles are.
2. *Condition (1) exactly.* `lambda_T` is computed in rational arithmetic
   (`fractions.Fraction`) from those doubles, so (1) holds exactly. `T` is
   also exact.
3. *A lower bound on `B`.* `B` is at least the cut-off law's log likelihood
   at the double `rho*`, evaluated in interval arithmetic (mpmath `iv`, 40
   digits). The lower end of the interval is used.
4. *`g_k*`* by its closed form, in interval arithmetic. At `lambda = 1` it is
   exactly `-log Gamma(1 + k)` (`0 log 0 = 0`), and `lambda_T < 1` is checked.
5. *`s_k*(-t)`, an upper bound.* `S_k` falls, so on a cell `[v_a, v_b]`,
   `log S_k(v) + t v <= log S_k(v_a) + t v_b`. In turn,
   `log S_k(v_a) <= log` of the lower of the two closed-form bounds above,
   in interval arithmetic.
   - Below `v_lo`, the value is at most `t v_lo`.
   - Above `v_hi`, it is at most the second bound's `log + t v`, which falls
     there. Its slope `(k - 1)/k - X/k + t` is checked to be negative at
     `v_hi`.
   - The cells are halved until the largest cell bound is within `1e-4` of
     the largest value of the bound function at a point. That value is only
     a guide, never part of the bound.
6. *The sum.* The interval sum's upper end, minus the lower bound of `B`.

| k | `D_k - B`, 50 digits | certified upper bound | profile `Lam(k) - B` (40 digits) | cells |
|---|---|---|---|---|
| 0.2 | -0.650092 | -0.649759 | -0.8053 | 698 |
| 0.05 | -0.388900 | -0.388741 | -0.3904 | 697 |
| 0.01 | -0.133746 | -0.133587 | -0.1339 | 696 |
| 0.002 | -0.038123 | -0.037964 | -0.0381 | 699 |

The certified bound is within 1.6e-4 of the found one for `k <= 0.05`. That
is the cells' `1e-4` for each of the two running units. At `k = 0.2` it is
within 3.3e-4, because the closed-form bounds on `S_k` are looser there. All
four are below 0, so no member at these shapes reaches `B`. Near 0 the bound
is close to the profile (1.7e-5 at `k = 0.002`). At 0.2 it is loose (0.16),
because the cut-off law's multipliers are the optimum's only at `k = 0`.

Check 2 tests weak duality itself. It draws 40 random data sets (2 to 5
failures, up to 3 running units, counts 1 to 3), shapes from 0.01 to 3, and
multipliers with `mu <= 0` and `lambda <= 1` that satisfy (1). At 5 random
members of each, none of the 60 log likelihoods is above the bound.

## Case 1: every small shape, in closed form

Case 1 is when the best cut-off law cuts at the last failure `y_T`, every
running unit lies below it, and its best rate `rho*` is finite. With every
failure at the last age there is no `rho*`: the limit is then a mix, not a
cut-off law. The sections above show `D_k < B` at single
shapes. A refusal needs every shape in `(0, k0]`, and cells cannot reach
`k = 0`. This section closes the gap: in closed form below an explicit `k*`,
and by cells, uniform in `k`, from `k*` up. `case1_closed.py` does it on the
example in 2 seconds.

**Lemma (a running unit's term).** Let `t > 0` and `0 < k <= 1` satisfy

- (C1) `k (1 + t) <= 1`;
- (C2) `2 k log(1/k) <= 1`;
- (C3) `log(2 k log(1/k) + k^2) <= s_0*(-t)`;
- (C4) `log k + gamma k - 1 <= s_0*(-t)`.

Then `s_k*(-t) <= s_0*(-t) + k / (2 log(1/k))`.

*Proof.* Let `phi_k(v) = log S_k(v) + t v`, and split the line at `0` and at
`-k L`, with `L = 2 log(1/k)`.

- *`v >= 0`.* By the second closed-form bound, `log S_k(v)` is at most
  `log k - log Gamma(1+k) + (k-1) v / k - e^(v/k)`. Here
  `-log Gamma(1+k) <= gamma k`, and `-e^(v/k) <= -1`. By (C1) the slope
  `(k-1)/k + t` is at most 0. So `phi_k <= log k + gamma k - 1`, which by
  (C4) is at most `s_0*(-t)`.
- *`-k L <= v < 0`.* Here `t v < 0`, and `S_k` falls, so `S_k(v)` is at most
  `S_k(-kL) = Q(k, k^2) = 1 - P(k, k^2)`. Now
  `P(k, x) >= x^k e^(-x) / Gamma(1+k) >= (1 + 2k log k)(1 - k^2)`, using
  `e^z >= 1 + z` and `Gamma(1+k) <= 1`. The first factor is positive by
  (C2). So `S_k(v) <= 2k log(1/k) + k^2`, and (C3) gives
  `phi_k <= s_0*(-t)`.
- *`v < -k L`.* By the first closed-form bound, with `Gamma(1+k) <= 1` and
  `e^(v/k) < e^(-L) = k^2`:
  `S_k(v) <= 1 - e^v e^(-k^2) <= (1 - e^v)(1 + k^2 e^v / (1 - e^v))`.
  Since `e^v / (1 - e^v) <= 1 / (e^(kL) - 1) <= 1 / (kL)`, this gives
  `log S_k(v) <= log(1 - e^v) + k / L`. So
  `phi_k(v) <= phi_0(v) + k / (2 log(1/k)) <= s_0*(-t) + k / (2 log(1/k))`. ∎

(The true difference is negative, about `-gamma k t`: in 40 digits,
`-1.4e-4` at `k = 0.002` and `t = 0.12`, against the lemma's `+1.6e-4`.)

**Theorem (case 1).** Take the cut-off law's own multipliers, with `t_j`
from its exact optimum `rho*`, `A = N_e - sum m_j t_j > 0` and
`M = sum m_j`. Let `k <= e^(-2)`, let (C1) to (C4) hold for every `t_j`, and
let

    k < k2 = (n_T / A) exp(1 - (N_e gamma + M/4) / A).

Then `Lam(k) < B`.

*Proof.* First, `D_0 = B`, from two facts:

- At the law's own multipliers the slope in `rho` is 0, so
  `T = -N_e / rho*`. Then `D_0` equals the law's likelihood term by term.
- Weak duality at `k = 0` shows that no cut-off law of this branch is
  higher.

`A >= 0` enters here: it is `lambda_T <= 1`, without which `g_0*(lambda_T)`
is infinite. (These are the Karush-Kuhn-Tucker conditions for the cut at
`y_T` to be the best; strong duality is not needed.) Then, by the section
above, the lemma and `-log Gamma(1+k) <= gamma k`,

    Lam(k) - B <= D_k - B <= k [A log(A k / n_T) - A + N_e gamma + M / (2 log(1/k))],

and `M / (2 log(1/k)) <= M / 4`, since `k <= e^(-2)`. The bracket is below 0
for `k < k2`. ∎

Each condition holds for all `k` below the largest at which it holds: each
of (C1) to (C4) rises with `k` on `(0, 1/e)`. So `k*` is the smallest of
those largest values and `k2`, and it is found by bisection.

**From `k*` up: cells, uniform in `k`.** On a cell `[k_a, k_b]` with
`k_b <= 0.46`:

- The deficit `A k (log(A k / n_T) - 1)` is convex in `k`, so it is highest
  at an end.
- `-log Gamma(1+k)` rises up to `k = 0.4616`, so it is highest at `k_b`.
- `s_k*(-t)` is bounded through two bounds on `S_k` that hold for every
  `k <= k_b`:
  - for `v < 0`, `S_k(v) <= 1 - e^(v - e^(v/k_b))` (the first bound with
    `Gamma(1+k) <= 1`; `e^(v/k)` rises with `k` there);
  - for `v >= 0`, `S_k(v) <= (k_b / 0.8856) e^(-e^(v/k_b))` (the second
    bound with `X^(k-1) <= 1` and `X >= e^(v/k_b)`).

  The supremum over `v` then comes from the cells in `v` of the certified
  computation above.

**On the example** (failures at 0, 0.4, 0.9 and 1; running units at 0.2 and
0.5):

- `rho*` lies in an interval of width 2e-25, from the sign of the slope at
  its ends.
- `t = (0.121033386767480, 0.331156482338156)`, and `A = 3.547810130894364`.
- The lemma holds up to `k = 0.1012`, where (C3) binds; `k2 = 0.347`. So
  `k* = 0.1012`.
- Eight cells cover `[0.1012, 0.46]`, each certified below `B`. The closest
  is `[0.40, 0.46]`, by 0.058; the others are below by 0.16 to 0.51.

So every member with a shape in `(0, 0.46]`, on the branch of `B`, is below
`B`. Above 0.46, the cells of section 2b of the README work, as they do away
from 0.

**What is computed, and with what rounding.** Everything is in interval
arithmetic (mpmath `iv`, 40 digits):

- the bracket of `rho*`, and the `t_j`, `A` and `T` it gives;
- a lower bound of `B`: the law's log likelihood at the bracket's ends,
  since it is concave with its peak inside;
- the conditions (C1) to (C4), at `k*`, at the worst end of each interval;
- the cells.

The multipliers are the exact optimum's: the theorem needs `D_0 = B`
exactly. That is why only intervals that contain them are used, never the
rounded values.

**Where it stops.**

- It needs `A > 0` strictly. At `A = 0` (`lambda_T = 1`, a degenerate tie)
  the deficit has no first-order term.
- The uniform cells are loose at larger `k`, because the bound on `S_k` for
  `v >= 0` uses `k_b`. On the example they reached 0.46. Other data may
  need the cells of section 2b from a smaller `k` on, which is where they
  work.
- Case 2, the cut between rows, is not pursued: its sign is exponentially
  small in `1/k` (README, section 2c).
- The package refuses only on failures alone. This is the piece a refusal on
  case-1 censored data would need, with a ceiling over the other branch and
  over `k >= 0.46`.

## Where it goes next

- *Over a cell of shapes, not one shape.* For a refusal, and for "verified"
  on censored data, the bound must hold for every `k` in a cell `[k1, k2]`.
  - The `g*` terms are closed form. The part `k (1 - l)(log(k (1 - l)) - 1)` is
    convex in `k`, so it is highest at an end of the cell. `-log Gamma(1 + k)`
    is concave, with its peak at `k = 0.4616`.
  - The `s*` terms need `S_k` bounded over the cell. For `k <= 1`,
    `Gamma(1 + k) <= 1`, so bound 1 holds without that factor:
    `S_k(u) <= 1 - e^(u - e^(u/k))`. For `u < 0` this weaker form rises with
    `k`, so its value at `k2` serves the whole cell. The full form does not
    rise with `k`, because of its `1/Gamma(1 + k)`.
  - Not done: the cells next to 0, in closed form (case 1's last step), and
    the multipliers away from 0.
- *With the optimum's multipliers at a shape `k0`.* The bound is tight at
  `k0`, and its slope in `k` there is `Lam'(k0)` (envelope theorem). Its error
  is of the second order in `k - k0`, which is what the cells next to a peak
  need.
- *Near the Normal.* In Prentice's `Q`, the multipliers of the Normal fit give
  a bound continuous through `Q = 0`. The package's "verified" on failures
  alone needs this: next to the Normal its cells are of the first order (the
  README, section 2b, open point 1).
- *Other rows.* A unit found failed adds `log F_k(v)`, whose conjugate is
  finite for `m > 0`. An interval adds `log(F_k(v2) - F_k(v1))`, a function of
  two linear forms, each with its own multiplier; the conjugate is taken
  jointly. The proof is the same. On the branch `Q < 0`, running units become
  found-failed units of `-y`.
