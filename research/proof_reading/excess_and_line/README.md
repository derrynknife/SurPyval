# Trials of the ExcessHazard and AcceleratedLife (a line in one stress) proofs

Likelihoods and searches written apart from the package. Seeds are arguments.

- `eh.py SEED COUNT any|mixed [FILE]`: excess hazards against a profile over
  the coefficient.
- `adv.py SEED COUNT` (run in this folder): one interval that holds the
  coefficient beside one with an excess at another coefficient alone.
- `false_verified.py`: such a fit, called verified, and a higher point.
- `tie.py`: a group whose slope at a rate of 0 is exactly 0.
- `line.py SEED COUNT [FILE]`: accelerated lives, and levels below the best.
