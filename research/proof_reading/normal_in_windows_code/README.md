# The code of the direct Normal in windows

Read at ad722f351. mpmath is needed for the first two.

- `win.py PART SECONDS OUT`: fits of ten kinds of data against a best answer, a
  value and a covariance in 120 digits or more.
- `cut.py`: the moments of a cut normal against many digits, where the formulas
  take over and in the tails.
- `t.py`, `slow.py`: times, also where there is no best answer.
- `fix.py`: the lower end asked for once far down, beside forty tenths.

Failures and running units with late entries, read at b31958614:

- `late.py PART SECONDS OUT`: ten kinds of data against many digits and the search.
- `far.py`: how far the entries left out of the proof can move inside its circle.
- `more.py`: options, extreme entries, times, starts of other models.
