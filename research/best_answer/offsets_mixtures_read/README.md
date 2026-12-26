# A second reading: offsets, a known hazard ratio, mixtures

Scripts of a reader who did not write the proofs, for commits b50e1f1b,
f71e7ff7, 886ce6ab and 48dbd1db. Seeds were fixed before the runs. Each takes a
seed and a number of seconds, unless it says otherwise.

- `offsets_own_search.py FAMILY SEED SECONDS`: Exponential, Rayleigh, Gompertz.
- `inverse_gaussian_formula.py SEED SECONDS x`, `gamma_formula.py SEED SECONDS`:
  against 45 and 60 digits. (With next to no skewness the first one's scan needs
  120 digits: at 45 it can show peaks that are rounding.)
- `hazard_ratio.py COUNT`: concavity along random lines, and the likelihood.
- `offset_profile_scan.py SEED SECONDS`: the peaks against a scan. (Where it
  says START, the likelihood dips by 1e-7 or less further out than it looks.)
- `three_peaks.py`: a LogLogistic with an offset whose likelihood has three.
- `mixtures_gradient.py SEED SECONDS`, `mixture_peak.py SEED SECONDS`.
- `no_maximum_called_verified.py`, `no_maximum_how_often.py`: mixtures with a
  part that runs to a rate of 0 or infinity, which have no maximum.
- `how_many_peaks.md`: theorems on the number of peaks, with
  `mixture_many_peaks.py`, `offset_many_peaks.py` and
  `exact_failures_two_peaks.py`; `exact_failures_enclosed.py` bounds the rounding.

Each bound by itself, members inside its region (read at 72a680c70):

- `bounds_offset_profile.py SEED SECONDS cells|corner|count`
- `bounds_mixtures.py SEED SECONDS laws|D|circle`
- `near_ties_formula.py SEED SECONDS`: ages down to 1e-13 from the first, 60 digits.
- `cure_share_of_1.py`: the best share is 1; and a coefficient held at 5.
