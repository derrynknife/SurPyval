Gompertz fits that still depend on the unit of age (after #2373)
================================================================

`gompertz_units_left.py` makes the samples (seeds `[9090, s]`, 60 rows in 20
groups, ages up to 60) and fits each in six units, 0.001 to 1,000,000. Log-
likelihoods are given in the first unit, parameters in the unit named. All of
these fits say "unverified", with a warning. Of 16 samples in six units, on
dev at 9df4b9f57 with #2373 mended:

| Fit | Unverified | Short of the best |
|---|---|---|
| `Frailty(Gompertz)`, `penalizer=0.1` | 12 of 96 | 12, by 0.004 to 4.9 |
| `AH(Gompertz)` | 7 of 96 | none |
| `Gompertz`, `lfp=True` | 5 of 96 | none |

(The penalised fit is judged here by its likelihood without the penalty; the
values of `theta` below show that these are different points.)

One sample of each:

- **Penalised frailty, s = 15.** In units 300, 10,000 and 1,000,000 it stops
  at -202.399127: at 300, shape 0.00023839, rate 0.00013435, beta 0.69439,
  theta 0.10096. The best is that of unit 1, -197.478345: shape 0.12385485,
  rate 0.02737064, beta 0.85096, theta 0.57697, which is 0.000412850 and
  0.0000912355 at 300. It fails at small ages too: s = 4 in unit 0.001 stops
  at -199.329718 with theta 0, the best being -198.439252 with theta 0.19419.
- **Additive hazards, s = 1.** In unit 10,000: -232.522956, shape
  1.40534456e-06, rate 2.98615827e-06, beta 9.51291700e-07. The best, in unit
  1, is the same point: 0.01405345, 0.02986158, 0.00951292.
- **Limited share, s = 9.** In unit 10,000: -242.311210, shape
  2.46597332e-06, rate 2.32243170e-06, share 1. The best, in unit 1, is the
  same point: 0.02465973, 0.02322432, share 1.

The cause looks the same in each: the shape is searched, or judged, in units
of 1. The penalised fit has a solver of its own (`_penalised.py`), which takes
no units; the additive hazards and the one-sample fits have a `floor` for the
shape, but one capped at 1 (`_search_floor`, `search_floor`), so that ages in
large numbers get none. This is not tried yet.
