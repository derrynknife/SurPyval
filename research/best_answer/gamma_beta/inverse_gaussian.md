# A range of ages of an InverseGaussian

`f(t) = h / sqrt(2 pi) t^(-3/2) exp(v h - h^2 / (2 t) - v^2 t / 2)`, `v, h > 0`.
`P` is the chance of `(a, b)`, `0 <= a < b <= inf`. `E`, `Var`, `Cov` are those of
the law given the range. Write `m = E t` and `k = E(1/t)`.

**Claim.** `d2 log P / dv2 <= 0`, `d2 log P / dh2 <= 0` and
`0 <= d2 log P / dv dh <= 1`.

By differentiating under the integral the three are

    (vv)  v^2 Var(t) - m
    (hh)  h^2 Var(1/t) - k - 1/h^2
    (vh)  1 + h v Cov(t, 1/t)

`Cov(t, 1/t) <= 0`, since one rises and the other falls. That is "at most 1".

For the whole law `m = h/v`, `k = v/h + 1/h^2`, `Var t = h/v^3`,
`Var(1/t) = v/h^3 + 2/h^4`, `Cov(t, 1/t) = -1/(h v)`: all three are 0.

## Four inequalities

`F = P`, and `u = F / f` with `f` at the end that moves.

    (U1)  (b - m) (1/u + 1/(2 b)) <= 1          u = F / f(b)
    (U2)  (k - 1/b) (b^2/u - b/2) <= 1          u = F / f(b)
    (D1)  (m - a) (1/u - 1/(2 a)) <= 1          u = F / f(a)
    (D2)  (1/a - k) (a^2/u + a/2) <= 1          u = F / f(a)

By parts, the first factor times `F` is, in turn,

    int_a^b F(a,z) dz,  int_a^b F(a,z) / z^2 dz,
    int_a^b F(z,b) dz,  int_a^b F(z,b) / z^2 dz.

Each is claimed to be at most `J = F^2 / g`, with

    (U1) g = f + F/(2b)           (U2) g = b^2 f - b F/2
    (D1) g = f - F/(2a)           (D2) g = a^2 f + a F/2 .

Where `g <= 0` (possible in U2 and D1) the inequality is trivial: its left side
is not above 0. Both sides are 0 for an empty range (`J <= 2 b F` in U1 where `a`
is 0). So it is enough that `J` changes at least as fast as the integral as the
end moves out, wherever `g > 0`. (Where `g` falls to 0, `J` goes to infinity. It
cannot come back from there: on the other side it would have to fall from
infinity, and it only rises.)

`J' >= ` the integral's slope is, after multiplying out and with
`f'(z)/f(z) = -3/(2z) + h^2/(2z^2) - v^2/2`:

    (U1)  1 - u D1 + u^2/(4 b^2) >= 0,   D1 = h^2/(2b^2) - v^2/2 - 1/b
    (U2)  1 - u D2 + u^2/(4 b^2) >= 0,   D2 = h^2/(2b^2) - v^2/2
    (D1)  1 - u D3 + u^2/(4 a^2) >= 0,   D3 = 1/a + d,  d = v^2/2 - h^2/(2a^2)
    (D2)  1 - u d  + u^2/(4 a^2) >= 0 .

A quadratic `1 - u D + u^2/(4 z^2)` has no root above 0 where `D < 1/z`, and is not
below 0 at `D = 1/z`. So `D > 1/z` is left, and there `u` has an upper bound:

- *U1.* `log(z f)` is concave in `log z`, with the slope
  `-1/2 + h^2/(2b) - v^2 b/2 = b D1 + 1/2 > 0` at `b`. So `F <= b f / (b D1 + 1/2)`
  and `u <= 1/(D1 + 1/(2b))`: `u D1 < 1`.
- *U2.* In `s = 1/z` the range is `s` from `1/b` up and
  `f dz = s^(-1/2) e^E ds` (but for a constant), `E = -h^2 s/2 - v^2/(2s)`, which is
  concave with the slope `-b^2 D2` at `1/b`. With `s^(-1/2) <= b^(1/2)` this gives
  `u <= 1/D2`: `u D2 <= 1`.
- *D2.* The slope of `log(z f)` in `log z` at `a` is `-1/2 - a d < 0`, so
  `u <= a / (1/2 + a d)`: `u d < 1`.
- *D1.* Here `d > 0`. `E = -v^2 z/2 - h^2/(2z)` is concave in `z` with the slope `-d`
  at `a`. So `u <= int_a^inf (z/a)^(-3/2) e^(-d (z - a)) dz = a U(a d)`, with
  `U(x) = int_1^inf s^(-3/2) e^(-x (s - 1)) ds`. The quadratic is not below 0 up to
  its smaller root, `2 a (1 + x - sqrt(x^2 + 2x))` at `x = a d`. Left to show:

### `U(x) <= V(x) = 2 (1 + x - S)`, `S = sqrt(x^2 + 2x)`, for `x > 0`

By parts `U' = (1 + 1/(2x)) U - 1/x`. Let `W = V - U` and
`rho = V' - (1 + 1/(2x)) V + 1/x`. Then `(W e^(-x) x^(-1/2))' = rho e^(-x) x^(-1/2)`,
and `W e^(-x) x^(-1/2)` tends to 0 at infinity. So `rho <= 0` gives `W >= 0`. And

    S rho = -(1 + 2x) S + 2 x^2 + 3 x ,

which is not above 0 as `(1 + 2x)^2 (x + 2) - x (2x + 3)^2 = 2 > 0`.

## What they say of a moving end

- *U1:* `(b - m)^2 / b` rises with `b` (`(b - m)' = 1 - (b - m)/u`).
- *D2:* `(s - k)^2 / s` rises with `s = 1/a`. So does `(s - k)^2 / (s + 1/h^2)`, as
  `s / (s + 1/h^2)` does.
- *U1 + U2:* `(b - m)(k - 1/b)` rises with `b`: over the product its slope is
  `1/(b - m) + 1/(b^2 (k - 1/b)) - 2/u`.
- *D1 + D2:* `(m - a)(1/a - k)` falls as `a` rises, in the same way.

## The three claims

`N` below is 0 for an empty range, and its slope in an end that moves out is `f`
there times what is given.

**(vv)** `N = P (m - v^2 Var t)`; up: `b - v^2 (b - m)^2`. Over `b` it falls (U1), so it
changes sign at most once, from above 0. `N` is then at least the smaller of 0 and
its value at `b = inf`. That is a unit still running at `a`, whose log chance is
concave in `(v, h)`: the paths, drifts and levels with no passage by `a` are a
convex set. So `N >= 0`.

**(hh)** `N = P (k + 1/h^2 - h^2 Var(1/t))`; `a` moving down, `s = 1/a` up:
`s + 1/h^2 - h^2 (s - k)^2`, once from above 0 to below (D2). At `a = 0` it is a unit
found failed by `b`, whose chance `F_h` is log-concave in `h`: the times to pass
levels add up, so with `X_h` the time to pass `h`

    F_(h+p+q)(b) / F_(h+p)(b) = E[ F_q(b - X_(h+p)) | X_(h+p) <= b ]
    F_(h+q)(b)   / F_h(b)     = E[ F_q(b - X_h)     | X_h <= b ] ,

the ratio of the densities of `X_(h+p)` and `X_h` rises, so the first is the later
given both are by `b`, and `F_q(b - .)` falls: the first line is not above the second.

**(vh)** `N = P (1/(h v) + Cov(t, 1/t))`; up: `1/(h v) - (b - m)(k - 1/b)`, once from above
0 to below (U1 + U2). At `b = inf` move `a` down from infinity:
`1/(h v) - (m - a)(1/a - k)`, once from above 0 to below (D1 + D2), and `N = 0` at `a = 0`,
the whole law. So `N >= 0` for `(a, inf)`, and then for `(a, b)`.

## What follows

Along `(dv, dh)` the second derivative of `log P` is at most `2 dv dh <= (dv + dh)^2 / 2`
where the two have one sign, and at most 0 where they have not. So
`log P - (v + h)^2 / 4` is concave, in any unit of time.

`second_derivatives.py` compares the three with differences in 150 digits.
