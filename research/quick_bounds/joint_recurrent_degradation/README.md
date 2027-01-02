Likelihood-ratio bounds of joint, recurrent and degradation models
==================================================================

80 cases (`cases.py`; the harder data in `hard.py`), their levels, sides and
seeds fixed before the first result. From the repository's root, with
`PYTHONPATH=.` and `OMP_NUM_THREADS=1`:

    python research/quick_bounds/joint_recurrent_degradation/today.py out.pkl 0 1 [case numbers]
    python research/quick_bounds/joint_recurrent_degradation/indep.py out.pkl 0 1 [case numbers]

- `today.txt`: each bound as the package gives it at 389e17f91, with its
  seconds, likelihoods and gradients (up to four programs ran at once, so the
  seconds are rough).
- `right.txt`: the first bound of 73 of them beside the ends by a profile that
  uses nothing of `surpyval/_likelihood_ratio` but the likelihood. A bound on a
  function is on the scale it is searched on. They agree to about 1e-8. Not
  checked: 6 and 7 (solved directly), 61 (minutes) and the joint models, 100
  to 103.
