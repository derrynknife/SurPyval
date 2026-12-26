# Units inspected with a frailty: a reader's checks

They ask whether `_inspected_variance_proof.py` does what Theorems 15, 17 and
19a say; they prove nothing. Seeds are fixed.

- `taylor_next_to_0.py FIRST LAST`: the numbers of Theorem 19a for one group,
  at a point and over a cell, against integrals of 30 digits.
- `whole_proof.py FIRST LAST`: the integrals, the end, the part next to a
  variance of 0 and the whole proof, against climbs.
