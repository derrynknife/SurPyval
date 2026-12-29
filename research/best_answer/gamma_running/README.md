**These scripts are not needed for the proof any more.** Theorem 19 is now shown by hand for every shape (docs/proofs/gamma_beta_gompertz.rst, and in Lean: `GammaRunningTilts.lean`). They are the computation on which an earlier proof rested.

# A Gamma with failures and running units: one peak at most

Lemma 8 and Theorem 19 of `docs/proofs/gamma_beta_gompertz.rst`. The proof
rests on three sets of enclosures. Run each script from this folder; it prints
`shown` only if every box is done, and stops with `NOT SHOWN` and a box if not. Tried with a false
inequality (`THETA = 0.6` in `middle.py`, `large_shapes.py 26`): the run stops by itself, also
through the pool of workers, after 76 s with the box named.

| script | part of the proof | time |
|---|---|---|
| `small_shapes.py` | 1: shapes up to 2, `q >= 0.004` | half a minute |
| `deep.py` | 3: `Psi > 0`, `x0 <= 12`, `x <= 18` | seconds |
| `large_shapes.py` | 4 and 5: shapes from 2 on, `z` from -4.2 or -3 | about seven minutes, four cores |

`ball.py` has the interval arithmetic, `tables.py` the cut integrals and
`middle.py` the sign of `T`. They need numpy only.

## What the scripts take from the page

- `large_shapes.py`, `deep.py`: `e` is epsilon, `z = sqrt(k) log(x / k)`, `ell`
  and `ess` are `l` and `S`, `PIECES` holds `a` and `b` for sigma from -1 to 0.6.
- `small_shapes.py`: `j1` is the form for small `q`, `j3` is `k^3 J`.

## The errors that are bounded, and how

- **The trapezoid rule of `tables.py`.** On a step `h` it is off by at most
  `h^3 / 12` times the largest second derivative of `P^n f` there, which has a
  closed form in `P, Q, t` and is taken over the step and the box. On a step `f`
  is at most its value at the end nearer the mode.
- **The tails of `tables.py`.** Beyond `z = -11`, or 7, `|Q|` only grows, so
  `P - P(start)` is below an exponential law and `L_n <= 1/|Q|`, `(P + 1)/|Q|`,
  `(P^2 + 2P + 2)/|Q|`.
- **From one box end of epsilon to the other.** `P(z') - P(z)` is monotone in
  epsilon for `z, z'` of one sign, as `Q` rises with epsilon at a given `z`.
- **The trapezoid rule of `small_shapes.py`.** The integral of the bound of the
  second derivative is taken as 1.5 times its own trapezoid sum. The log of
  that bound changes by less than 0.8 on a step (while `q e^v <= 60`; beyond,
  all is below 1e-15, which is added), and `e^0.4 < 1.5`.
- **`T` between two points of its grid**: page, part 5. `b` is left out for
  sigma from 300 on: it adds `S b` to `T / f`, more than the `h Q b` that it
  would add to what is taken off.

`exp`, `log`, `expm1` of numpy are assumed right to 4 units of the last digit.

## How it was found

`certificate.py K` searches, on a grid, for the `alpha` and `lambda` of Lemma 8
that leave the most room. It proves nothing. `alpha = 0`, for which the
log-likelihood along the best rates would be concave in the shape, does up to a
shape of about 3 and not from 3.5 on.
