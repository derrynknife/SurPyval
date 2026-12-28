# The highest peak of a two-Weibull mixture: trials

These go with `docs/proofs/mixture_highest_peak.rst`. They test its statements. Nothing here allows for rounding, so nothing here is a proof, and nothing is part of the package.

Build: `g++ -O3 -march=native -fno-math-errno -shared -fPIC hp.cpp -o hp.so`

| Script | What it does |
| --- | --- |
| `constants.py` | The inequalities with numbers in the proofs of Theorems 1 and 4, on grids |
| `two_ages.py` | How far the limit of Theorem 1 could be lowered with the same proof: 3.55 with no ties |
| `one_weibull.py` | How often one Weibull is itself a top among the mixtures (Theorem 3) |
| `breakA.py SEED SECONDS no\|run` | Tries to find a peak past the limit, on random data with near-ties, without and with running units |
| `runhp.py EPS BOXES SETS...` | The boxes, once, from the best of 60 climbs |
| `full.py EPS BOXES SETS...` | The whole method: where the boxes stop, it climbs from there |
| `agree.py SEED SECONDS` | Many sets of 5 to 12 failures: the answer beside 60 climbs more, and a height 0.5 too low, which must not go through |

The sets are `6`, `10`, `20`, `"40 one"`, `"40 early"`, `"50 close"` and `80`.

Results are in the page, in the section "A trial".

A trap that an earlier version fell into: a failure far past a steep part has a share like exp(-1e30). Cut off at exp(-600) and multiplied by the square of a slope of 1e163, it made a second derivative look positive, and a box with a peak in it was put aside.
