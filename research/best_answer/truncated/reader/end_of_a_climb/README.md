# How far the end of a climb can be from the top

`f(k) = sum_i phi_i(x_i'k)` is concave, `s` its slope and `B` minus its second
slope at the end `k0` of a climb, `lam^2 = s'B^-1 s`, `T(k) = sum_i tau_i(x_i'k)`
the slope from the flat law `k`, `k*` the top, `d = k* - k0`, `u = d'Bd`.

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

**Lemma 3 (there is a maximum, without the top).** A law whose log-likelihood
is above `f(k0) + (the gain still missing)` is above the flat limit's highest
value. The gain missing is at most `lam sqrt(u)`. So "there is a maximum" needs one
such law, not the slope at `k*`: `law_above.py`.
