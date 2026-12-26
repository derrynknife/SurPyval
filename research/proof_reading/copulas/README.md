# Reading of the copulas' proofs

Read at e7c63545d of `claude/proof-copulas-2`. The page `docs/proofs/copulas.rst`
was checked by hand first. These scripts ask the second question, whether the
code does what the page says, with likelihoods and searches written here. Run
them with `PYTHONPATH` at a checkout of that branch.

- `two.py FAMILY SEED COUNT SECONDS`: two series, every kind of censoring, ties
  and few rows. Seeds 9001 and 9101; 9002 and 9101 for the Gaussian.
- `three.py FAMILY SEED COUNT SECONDS`: three series, one number. Seeds 9201, 9301.
- `gauss3.py SEED SECONDS`: the Gaussian of three series. Seeds 9401, 9404.
- `dep.py FAMILY SEED SECONDS`: a dependence on one covariate. Seeds 9402, 9403.
- `devold.py OUT`: whole fits, to compare two checkouts.

A proof counts as false where a place found here is above its ceiling. Each is
asked at the best place found, and at places moved off it by 1.5e-6 and more.
