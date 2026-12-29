# Shapes from 2 on without the cut integrals

A plan for parts 4 and 5 of Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`. **Nothing here is proven yet**: the inequalities
marked "tried" were looked at on a grid in double precision (`no_integrals.py`).

Notation of the page: `z`, `P`, `Q`, `t`, `f = e^(-P)`, `omega = P - l + sigma Q`, `E = sigma^2 + S + a (P - l) + b Q`. `s >= 1 / k` is
enough (`two_variables.md`), so `sigma >= 0`. `H = f / int_z^oo f` is the hazard, `D(z)` the mean of `omega` above `z` less `omega(z)`, and

    U(z) = int_z^oo E f - (the variance of omega above z) * int_z^oo f ,

which is to be not below 0. With `omega' = Q + sigma t`:

    U' = f (D^2 - E) ,   D' = H D - omega' ,   H' = H (H - Q) .

**From the left.** `U >= F A` with `A(z) = int_-oo^z (omega^2 - E) f`. With `N = -Q > 0`, `beta = sigma t / N - 1`, `v = omega - beta` let

    B = N v^2 / (2 N^2 + c) ,   c between 2 and 6 .

Where `(B f)' <= (omega^2 - E) f` for all `z` up to some `z_c < 0`, `A(z_c) >= B f >= 0`. (`c = 0` is the page's `R` of part 3. With `c > 0` it holds much
further to the right.)

**From the right.** `U -> 0` at `+oo`. If `U` were below 0 somewhere beyond `z_c` it would have a lowest point there, with `D^2 = E` and
`(D^2 - E)' >= 0`. But where `D = sqrt(E)`

    (D^2 - E)' = 2 E H - 2 sqrt(E) omega' - E' < 0   if   H < (2 sqrt(E) omega' + E') / (2 E) ,

and only upper bounds of `H` and `D` are needed:

- `H <= u` for `z >= 0` for any `u` with `u' <= u (u - Q)`: `u = (2 Q + sqrt(Q^2 + 6 e Q + 6 + 3.6 e)) / 3`, within 3.4% of `H`.
- for `z < 0`: `int_z^oo f >= int_0^oo f + |z| f(z)`, so `H <= 1 / (e^P / u(0) + |z|)`.
- `D = D0 + sigma (H - Q)`, `D0` the mean of `P` above `z` less `P(z)`, `D0' = H D0 - Q`. `D0 <= 1` for `z >= 0`, as `P` rises there with a rising slope. And `D0 <= L` where `L' <= H L -
  Q` from there on: `L = (1 + Q (H - Q)) / 2 - e (0.3 Q - 0.01)`, for which this reads `0.3 t - 0.01 H + Q^2 >= 0.8 Q H`, and follows from `H <= u`. Below 0 `D0` rises, so
  `D0 <= L(0) = 1/2 + 0.01 e`.
- `D > -sqrt(E)` as `D >= -P(z)` below 0 and `D >= 0` above it.

**Tried.** For `e` = 0, 0.2, 0.35, 0.5, 0.6, 0.7071 and `sigma` from 0 to 20, with the least value of `E` at 0.02 and `c = 2` or 3, there are `a`, `b` for which every inequality holds with 8% to
spare or more (`no_integrals.py` asks for 5%): the left side reaches from the far left to some `z_c` between -8 and -0.3, and the right side takes over there. The place of the least `E` is near
`-(0.6 + 1.1 sigma)` for `sigma` up to about 0.7 and near `-2.1 sigma` above, for small `e`. All of `z` is covered, so the page's part 3 is not needed either.

What is left are inequalities between elementary functions of `(e, sigma, z)`, with room: they can be shown over boxes by the kernel of Lean (`GeneralIntervals.lean`).
