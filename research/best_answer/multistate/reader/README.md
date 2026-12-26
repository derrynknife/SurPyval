# Checks of the fits of causes and states fitted together

Seeds are fixed in the scripts. Run with `OMP_NUM_THREADS=1` and `PYTHONPATH`
set to the version to be tried.

- `bat.py cr|panel|ppanel FROM TO [--check]`: small samples for every fitter,
  one JSON line a fit; `cmp.py` compares two versions' outputs
  (`r.<what>.<dev|ms>.<from>`, as `run.sh` writes them; the paths in `run.sh`
  are to be set).
- `last.py FROM TO`: every unit found failed, one cause only in the last
  window, another in every window. There is no best answer: any laws are beaten
  by those with all of the last window's cause at one age in it.
- `lim.py FROM TO`, `lim2.py`, `lim3.py`, `lim4.py`: failures with no cause
  recorded; whether a fit has come to a limit or to a peak. `lim4.py` follows
  the likelihood as the shape grows.
- `slow.py`: panel fits that take long. `cost.py`: plain fits, timed.
- `faults.py`: plants one fault at a time and runs the tests that should see
  it. Run it in a checkout of its own, from its root.
- `last2.py FROM TO`: as `last.py`, with covariates, three causes, and moves
  between two times. `diff.py`: what one head refuses that the one before it
  (its outputs in `old/`) fitted.
- `better.py FROM TO`: how often a panel fit that ends at a peak is below an
  answer that `maximum_check()` finds.
