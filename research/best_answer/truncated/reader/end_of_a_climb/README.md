# How far the end of a climb can be from the top

`f(k) = sum_i phi_i(x_i'k)` is concave, `s` its slope and `B` minus its second
slope at the end `k0` of a climb, `lam^2 = s'B^-1 s`, `T(k) = sum_i tau_i(x_i'k)`
the slope from the flat law `k`, `k*` the top, `d = k* - k0`, `u = d'Bd`.

The statements and proofs, with a second reader's points worked in, are in
`section.rst` (Lemmas E1 and E2). What is below was written first; where the two
differ, `section.rst` holds: the hypothesis of Lemma 1 is a floor under the bend, and
the bounds of Lemma 2 need the least count. `D <= sqrt(2 size)` for shut windows is
true but not enough where the ages are next to 0; `section.rst` has another.

**Lemma 1 (the end is enough).** Let `|phi_i'''| <= c_i |phi_i''|` between `k0`
and `k*`, `A = lam max_i c_i sqrt(x_i'B^-1 x_i) < 1`. Then there is a top, and
`M = max c_i |x_i'd| <= -log(1 - A)`, `sqrt(u) <= lam M / (1 - e^-M)`.
*Proof.* Along the way the curvature in the direction `d` is at least
`e^(-Mt) u`, so `s'd >= u (1 - e^-M)/M`, and `s'd <= lam sqrt(u)`. With
`M <= max c_i sqrt(x_i'B^-1 x_i) sqrt(u)` this gives `1 - e^-M <= A`; were there
no top, or one further out, the same holds on the part of the way where `M` is
any number, a contradiction. Concavity alone does not do: a slope can stay
small and the bend vanish beyond `k0`.

`c_i` is: flat Weibull, exact or running, 1; a range, `max(1, r_i E_i)` up to
the change of `r_i` on the way; a window shut at both ends, its width; the flat
LogNormal, exact, `2/eta_i`, a range `E_i + 2/eta_i`; an open window `2/|eta_i|`.

**Lemma 2 (the slope).** `|T(k*) - T(k0)| <= e^M sqrt(u) D`,
`D^2 = sum_i tau_i'^2 / |phi_i''|`, if `tau_i' = 0` wherever `phi_i'' = 0`.

- flat Weibull: `tau_i = m_i phi_i' + const`, `m_i` the middle of the time
  watched or of the range, so `D^2 = sum n m^2 |phi''|`.
- windows: `tau' = -cov(v, v^2)/2`; shut, `0 <= cov <= 2 var`, so
  `D^2 <= sum n var <= 2 size`; open, `D <= sqrt(2) sum n E v^2`, up to
  `2 sqrt(2)` times the size.
- flat LogNormal, exact failures: `|tau'| <= 2 sqrt(|phi''|) (s/eta + 1/eta^2)`,
  so `D <= 2 size`.
- flat LogNormal, **units still running**: `phi'' = 0` and
  `tau' = w/eta^2`. Lemma 2 says nothing, and no multiple of `lam` bounds the
  error: `runs.py`, `runs2.py`.

**Lemma 3 (there is a maximum, without the top).** Let `G` be at least the gain
still missing at `k0` (Lemma 1: at most `lam sqrt(u)`, plus rounding), `T` the
slope at `k0` itself, and `L(k0, t) >= f(k0) + T t - Q t^2` for `0 <= t <= t0`. If
`T > 0` and `T t - Q t^2 > G` for some `t <= t0`, that is `T^2 > 4 Q G` where
`T <= 2 Q t0`, some law is above the flat limit's highest value. Where that
limit is the highest there is, the likelihood then has a maximum. The slope at the
top does not enter, nor how firmly it bends.

`Q`, for ages `v` on [0, 1], sums over the units, `n` each:

- *Flat LogNormal*, `t = b^2`, rates `eta > 0`, `up = m/eta + 1/eta^2` with `m` the
  age (a failure) or the middle of the range, `t0 = 1/(4 max up)`: `Q = 5/2 up^2`
  for each failure or range, 0 for running units. *Proof.* `z + 1/z - 2/z^3 < h(z) <
  z + 1/z`. So the hazard in `v` is at most `eta + t (v + 1/eta)`, which a running
  unit loses by, and nothing beyond the slope. It is at least `eta + t(v + 1/eta) -
  t^2 (v/eta^2 + 2/eta^3)`. With `p = t up <= 1/4`: a failure has at least
  `log(1 + p - 2 p^2) >= p - 5/2 p^2`; a range `[s, e]` has the hazard `H >= x + t A -
  t^2 C`, `x = eta E`, `A/x = up`, `C/x <= 2 up^2`, and `log(1 - e^-H)` rises, with a
  slope of at most `1/x` and a bend of at most `1/x^2`: `>= ... - 2 p^2 - p^2/2`.
- *Flat Weibull*, `t = b <= 1`: running, or before a failure, `(e/2) r w`, as
  `e^(tv) <= 1 + tv + (e/2) t^2 v`; a failure's `eta + b s` is exact; a range `m^2/2`, as
  the mean of `e^(tv)` is at least `1 + t m`.
- *Windows*, `t = b^2`: `E v^4 / 8` under the law on the window, as
  `-log E e^-Y >= E Y - E Y^2 / 2` for `Y = t v^2 / 2 >= 0`.

A unit whose rate `x'k0` is below 0 and that still ran loses at most `n w b
h((x'k0 + t s)/b)`, `h` the Normal's hazard: that has to be added to `G`. It is
nothing where `|x'k0|` is many times `b`.

(`lemma3.py` compares the bounds with the likelihood in 40 digits; `runs3.py` finds
slopes on the wrong side of 0 by up to 4e-4 with a law above the ceiling all the same.)
