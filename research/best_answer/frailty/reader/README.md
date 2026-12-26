# Units inspected with a frailty: a reader's checks

They ask whether `_inspected_variance_proof.py` does what Theorems 15, 17 and
19a say; they prove nothing. Seeds are fixed.

- `taylor_next_to_0.py FIRST LAST`: the numbers of Theorem 19a for one group,
  at a point and over a cell, against integrals of 30 digits.
- `whole_proof.py FIRST LAST`: the integrals, the end, the part next to a
  variance of 0 and the whole proof, against climbs.
- `test_frailty_inspected_terms.py`: tests to go beside
  `test_frailty_inspected_proof.py`. Each checks one term of the bound; ten
  faults planted on purpose were seen by these alone.
- `unusual.py OUT`, `compare.py`: 517 fits to unusual data on two versions
  (`dev.json` and `new.json`), and what differs.
