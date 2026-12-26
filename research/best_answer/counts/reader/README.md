# Counts in windows: a reader's checks

They ask whether the code does what Theorems 16 to 29 of `docs/proofs/counts.rst`
say; they prove nothing. Seeds are fixed. Run in this folder.

- `ceilings.py nb|bg FIRST LAST`: each ceiling over a box by itself, against
  members inside it, worked out in 60 digits.
- `unusual.py OUT PART PARTS`: 464 fits to unusual counts; `search.py` looks for
  a member better than each (it reads `new.json`, the parts joined).
- `promo.py OUT`, `promo_check.py`: PromotionTime, and the sign of `s` of
  Theorem 22 by other integrals (it reads `promo_new.json`).
- `a_maximum_missed.py`: twelve units for which the ceiling proves a best
  NegativeBinomial, 3e-6 above the Poisson, that the fit does not find.
- `test_counts_maximum_windows_terms.py`: tests to go beside the two of the
  windows. Each checks one part of the proofs.
- `weibull_f0.py FIRST LAST`, `weibull_more.py fits|many FIRST LAST|look`:
  PromotionTime with a Weibull F0. Its best shape and the sign of `s` there by
  another way (Theorem 23), with late entry too, and data moved up to the edge
  from both sides.
- `near_label.py FIRST LAST`: PromotionTime with five laws, data on each side of
  the edge: what the fit is called, against the sign of the slope there.
