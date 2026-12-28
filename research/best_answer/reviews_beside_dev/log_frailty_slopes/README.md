# The slopes of the frailty integral, and the bounds taken with them

Run from the folder above a folder `lf` that holds these scripts, with `PYTHONPATH` at the code
to be read and `OMP_NUM_THREADS=1`.

- `integral.py N`: `log_frailty_slopes` beside sums over 40,000 nodes in long double.
- `fits.py OUT joint|logn PART OF N`: fits and all their likelihood-ratio bounds; `cmp.py`
  compares two heads. `joint(k)` is the k-th sample: `joint(1)[0]()` fits it.
- `p2.py`: the profile of the terminal shape of joint sample 1 in coordinates that stay
  ordinary: its true lower end is 0. `p3.py`: what `is_far` is asked for that end.
- `ends.py`: how far moved ends are from the critical deviance. `big.py`: large samples, threads.
