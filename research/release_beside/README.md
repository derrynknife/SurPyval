# Two versions side by side

- `other.py`: fits of the models beside the one-sample fits and the regressions
  (nonparametric, competing risks, multi-state, recurrent events, repair,
  degradation, copulas) on the same random data, and where the second version
  does worse. Its docstring says how to run it.
- `past_the_ends.py`: every function of the life distributions, intensities and
  copulas with each parameter at and just past the end of its range.
- `copula_ends.py`: how often a copula's fit stops below another peak.
- `refusals_to_check.json`: fits that 0.36 returned and the version of
  27 December 2026 refused as having no maximum, those not yet checked by number.

The runs of 27 December 2026, 0.36 (7ee310619) beside f0fbd9d71: seeds 0 to 39
and 56 to 109 (31,772 fits in both, about 70 CPU minutes a version), and with
`--ask` seeds 40 to 51.
