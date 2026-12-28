# The slopes by hand of the frailty models' likelihoods

Run from the folder above a folder `nf` that holds these scripts, with `PYTHONPATH` at the
code to be read and `OMP_NUM_THREADS=1`.

- `cause.py N`: the slope with event types beside a likelihood in 50 digits.
- `nested.py N`, `nested2.py N 12`: the slope with two frailties beside an integral in 30
  digits; the second for variances of 5 and more, where the first's own integral is too coarse.
- `fits.py OUT cause|nested N`: fits and all their likelihood-ratio bounds, kept in `OUT`;
  `cmpf.py` compares `nf/{cause,nested}.{nf,rb}.pkl`.
- `fitsB.py`: the same on far smaller samples, where more ends are at an edge.
- `ends.py`: how far each moved bound is from the critical deviance, by a search of its own.
- `mend.py`, `zfix.py`: two small changes that put the bounds right again.
- `zero.py`, `why.py`, `tb.py`: where a parameter underflows to 0, and the slope at an edge.
