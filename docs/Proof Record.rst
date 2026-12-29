.. This page is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it by
   hand.

Proof Record
============

A fit looks for the parameter values that are the best by some measure, the likelihood most often. This page is the record, for every model, kind of data and measure, of what is known of the best answer and of the fit, and on what grounds. :doc:`Parametric Estimation` explains the arguments, under "Proof of the maximum".

A model says the same of its own fit. ``model.maximum`` is ``'verified'`` where the most that any other values can be better by was worked out for that fit, and ``model.maximum_exists`` is ``True`` where some values are known to be the best, ``False`` where none are, and ``None`` where neither is known. ``model.maximum_check()`` names the theorem, if there is one, and tries a proof that is too slow for every fit where the model has one.

Whether there is one depends on the data. Under each table is what they need, where that is known: a condition that decides it (*exactly when*), or one that is *enough*, with the data that have none. Data that fall short are refused, and the fits beside each condition are on the two sides of it. *Still refused by a count* names the fits that are refused where they have fewer distinct failures than parameters to fit. That is a rule of thumb and no proof.

Four things are asked of each model, kind of data and measure. *Is there a best answer?* A condition on the data that decides it (*exact*), one that is *enough*, or the data on which there is *none*. *How many peaks* can there be, on any data? *Does a climb reach it*, from any start? (A climb goes uphill, and halves a step until it gains enough. SurPyval's own searches are not shown to be of that kind, and nothing rests on it: the last answer is about the fit, however it was found.) And *is the fit in hand it*: an argument from the numbers that were returned, *at the fit* or *on request*, by ``maximum_check()``. A fit so shown shows that there is a best answer too, whatever is known of the condition.

Each answer is *proven*; *worked out, not checked by Lean*; *argued*; or *open*. It is **proven** only where the whole of it, for all the data of the row, has been checked by `Lean <https://lean-lang.org>`__, a program that accepts a proof only if nothing is missing. The names of the Lean theorems are under each table; they are in ``docs/proofs/lean`` of the source repository. It is **worked out, not checked by Lean** where it rests on the theorems that it names, which are written out with their proofs in this documentation. These can be wrong. Where Lean has a part of one, the part is named under the table. It is **argued** where the reasoning is in the code's documentation or a chapter of the guide and has not been written out so. Some of what is worked out rests on a theorem quoted from elsewhere that has not been compared with its source, and says so. No number of samples makes any of them. *Open* is no sign of a fault in the fit. A known hazard ratio (``hr=``) is left out of every row. :doc:`What Is Proven` has the first kind on one page.

The theorems, those of Lean too, are about exact numbers and not about the program, and a computer rounds. What a fit is told by, its ceiling, leaves room for that, and how much is an estimate of the rounding and no bound on it, but where the text under a table says that the numbers are enclosed.

Totals
------

The models of the conformance suite, on the data that each is registered with. Those that maximise nothing are left out.

.. list-table::
   :header-rows: 1
   :widths: 40 12 24 12 12

   * -
     - Proven
     - Worked out, not checked by Lean
     - Argued
     - Open
   * - Is there a best answer?
     - 159
     - 37
     - 59
     - 46
   * - How many peaks?
     - 119
     - 16
     - 16
     - 150
   * - Does a climb with halved steps reach it?
     - 39
     - 31
     - 15
     - 216
   * - Is the fit in hand it?
     - 110
     - 49
     - 78
     - 64

One sample, by maximum likelihood
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - Weibull, LogLogistic, Logistic, DiscreteWeibull
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`
     - Yes, from any start, or, with only units found failed or still running, from one better than every flat law, *proven*: :doc:`Theorem 4 </Proofs That a Fit Has a Solution>`
     - At the fit, *proven*: :doc:`Theorem 4 </proofs/weibull_one_way>`, :doc:`Theorem 4 </proofs/logistic_solved>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/fitters/direct_logistic.py``, ``univariate/parametric/fitters/direct_shape.py``, :doc:`Parametric Estimation`
   * - Gumbel, GumbelLEV
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`
     - Yes, from any start, or, with only units found failed or still running, from one better than every flat law, *proven*: :doc:`Theorem 4 </Proofs That a Fit Has a Solution>`
     - At the fit, *proven*: :doc:`Theorem 4 </proofs/weibull_one_way>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/fitters/direct_shape.py``, :doc:`Parametric Estimation`
   * - LogNormal, Normal
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`
     - Yes, from any start, or, with only units found failed or still running, from one better than every flat law, *proven*: :doc:`Theorem 4 </Proofs That a Fit Has a Solution>`
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/normal_direct>`, :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`, :doc:`Corollary 1 </proofs/normal_direct>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/fitters/direct_normal.py``, ``univariate/parametric/fitters/direct_shape.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 19 </proofs/counting_peaks>`
     - One, *proven*: :doc:`Theorem 19 </proofs/counting_peaks>`
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - With truncation, any censoring
     - Likelihood
     - Open
     - One, *proven*: :doc:`Theorem 19 </proofs/counting_peaks>`
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Poisson
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - One, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - Yes, from any start inside the range, in the log of the mean or of the chance to survive a trial; where every row allows the first value there is nothing to search, *proven*: :doc:`Lemma 2 </proofs/counts>`, :doc:`Theorem 1 </proofs/counts>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_fit_inputs.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Geometric
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - One, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - Yes, from any start inside the range, in the log of the mean or of the chance to survive a trial; where every row allows the first value there is nothing to search, *proven*: :doc:`Lemma 2 </proofs/counts>`, :doc:`Theorem 1 </proofs/counts>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_fit_inputs.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - BirnbaumSaunders
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - InverseGaussian
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`
     - One, with a failure at a known age, *worked out, not checked by Lean*: :doc:`Theorem 7 </proofs/gamma_beta_gompertz>`
     - Yes, from a start above every law with an infinite mean, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/gamma_beta_gompertz>`
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - InverseGaussian
     - Without windows, any other censoring
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 13 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 14 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>` (lives that vary by more than a few per cent (with less, rounding or the limit of work mostly stops it))
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/inverse_gaussian_proof.py``
   * - Gamma, Beta
     - Without windows: for a Gamma, failures that weigh at least as much as the other rows; for a Beta, failures alone
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 7 </proofs/gamma_beta_gompertz>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/gamma_beta_gompertz>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 1 </proofs/gamma_direct>`, :doc:`Theorem 3 </proofs/gamma_direct>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/fitters/direct_gamma.py``, :doc:`Parametric Estimation`
   * - Gamma
     - Without windows: failures at known ages, and units still running that weigh more than them
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_direct>`
     - One, *proven*: :doc:`Theorem 19 </proofs/gamma_beta_gompertz>`
     - Yes, *proven*: :doc:`Theorem 2 </proofs/gamma_direct>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 11 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_direct>` (but with weights that differ only within a limit of work (from thousands of censored rows; model.maximum_check() goes on), not always with counts of ten thousand running units or more or with a shape below about 0.1, and but for rounding)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/direct_gamma.py``, ``univariate/parametric/fitters/gamma_proof.py``, :doc:`Parametric Estimation`
   * - Gamma, Beta
     - Without windows, any other rows
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 11 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 15 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>` (for a Gamma any; for a Beta beside failures at two different ages. Within a limit of work (from some hundreds of censored rows for a Beta, from thousands for a Gamma; model.maximum_check() goes on), and but for rounding, as for failures known to a millionth of their age)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/gamma_proof.py``, ``univariate/parametric/fitters/beta_proof.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Failures and right censored rows, all weights alike
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - One, *proven*: :doc:`Theorem 7 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/gamma_beta_gompertz>`
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/weibull_direct_late>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Failures and right censored rows, weights that differ
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - One, *proven*: :doc:`Theorem 7 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/gamma_beta_gompertz>`
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Without windows, any other censoring
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`
     - More than one, the most not known, *worked out, not checked by Lean*: :doc:`Theorem 8 </proofs/gamma_beta_gompertz>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/gompertz_proof.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Failures, with or without weights
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`
     - More than one, the most not known, *argued*
     - No, *argued*
     - At the fit, *argued* (all but near a tie with a law that the family tends to)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_generalized_gamma_maximum.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Any other
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`, :doc:`Theorem 3 </proofs/larger_families>`
     - More than one, the most not known, *argued*
     - No, *argued*
     - At the fit; on request: Wherever there is a best answer, but near a tie, in about the time of the fit, *proven*: :doc:`Theorem 4 </proofs/larger_families>`, :doc:`Theorem 5 </proofs/larger_families>`, :doc:`Theorem 6 </proofs/larger_families>` (with ``solve=True``, wherever there is a best answer, but near a tie)
     - ``univariate/parametric/_solved_shapes.py``, ``univariate/parametric/_generalized_gamma_censored.py``, ``univariate/parametric/_power_law_limit.py``, ``univariate/parametric/_shape_profile.py``
   * - NegativeBinomial
     - Failures at known counts, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/counts>`
     - One, where the mean m of x - 1 is at most 1 or a whole number, or the mean excess of x - 1 over m rounded up, M, is at least (m + 1 - M)**2 / 2: nearly all data. (For the rest there are published arguments, which nobody has checked for this record), *proven*: :doc:`Theorem 5a </proofs/counts>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 15a </proofs/counts>` (with weights, zeros, or ``r`` fixed too; not for counts above 3,000, nor with ``p`` fixed, nor for weights that add up to millions)
     - ``univariate/parametric/_negative_binomial_maximum.py``, ``univariate/parametric/_chord_ceiling.py``, ``univariate/parametric/_maximum_exists.py``
   * - NegativeBinomial
     - Without windows, with units still running, found failed, or failed in an interval
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/counts>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 15a </proofs/counts>` (with weights, zeros, or ``r`` fixed too; not for counts above 3,000, nor with ``p`` fixed, nor for some data with a single failure among units that ran long, nor for weights that add up to millions)
     - ``univariate/parametric/_negative_binomial_maximum.py``, ``univariate/parametric/_chord_ceiling.py``, ``univariate/parametric/_maximum_exists.py``
   * - NegativeBinomial
     - With left or right truncation or both, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 17 </proofs/counts>`
     - Open
     - Open
     - At the fit; on request: with ``r`` and ``p`` both fitted, but for counts above 3,000 and fits very near an edge, *proven*: :doc:`Theorem 18 </proofs/counts>`, :doc:`Theorem 19 </proofs/counts>`, :doc:`Theorem 20 </proofs/counts>` (when asked, by ``model.maximum_check()`` (about as long as the fit); with weights too; not for counts above 3,000, weights that add up to millions, nor where the likelihood is so level, or the fit so near an edge, that the boxes run out)
     - ``univariate/parametric/_negative_binomial_windows.py``, ``univariate/parametric/_maximum_exists.py``
   * - BetaGeometric
     - Any censoring, with or without left truncation
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 6 </proofs/counts>`, :doc:`Theorem 7 </proofs/counts>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 15b </proofs/counts>` (where some unit seen from the start outlived its first trial; with weights and zeros too; not for counts above 3,000, nor with ``a`` or ``b`` fixed)
     - ``univariate/parametric/_beta_geometric_maximum.py``, ``univariate/parametric/_chord_ceiling.py``, ``univariate/parametric/_maximum_exists.py``
   * - BetaGeometric
     - With right truncation, with or without left; any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 27 </proofs/counts>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>` (with weights too; not for counts above 3,000, nor with zeros, a limited share or a fixed parameter; for counts in the hundreds when asked (``model.maximum_check()``))
     - :doc:`proofs/counts`, ``univariate/parametric/_beta_geometric_windows.py``, ``univariate/parametric/_maximum_exists.py``
   * - Hypoexponential, two stages
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 9 </proofs/counts>`, :doc:`Theorem 10 </proofs/counts>`
     - More than one, the most not known, *proven*: :doc:`Theorem 12 </proofs/counts>`
     - No, *proven*: :doc:`Theorem 12 </proofs/counts>`
     - At the fit, *proven*: :doc:`Theorem 15c </proofs/counts>` (with weights and zeros too; not where the fitted rates are far apart, by some thousands, or some hundreds with many failures)
     - ``univariate/parametric/_hypoexponential_maximum.py``, ``univariate/parametric/_chord_ceiling.py``, ``univariate/parametric/_maximum_exists.py``
   * - Hypoexponential, three stages
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 9 </proofs/counts>`
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_hypoexponential_maximum.py``
   * - Discretize of a Weibull, LogNormal or LogLogistic
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 13 </proofs/counts>`, :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 13 </proofs/counts>`, :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`
     - Yes, from any start better than every flat law, *proven*: :doc:`Theorem 13 </proofs/counts>`, :doc:`Theorem 4 </Proofs That a Fit Has a Solution>`
     - At the fit, *proven*: :doc:`Theorem 13 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (with a limited share, zeros or a fixed parameter where the family behind it is)
     - ``univariate/parametric/fitters/count_rows.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/_maximum_exists.py``
   * - ExpoWeibull
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`, :doc:`Theorem 3 </proofs/larger_families>`
     - More than one, the most not known, *argued*
     - No, *argued*
     - At the fit; on request: Most data with a best answer, but near a tie or where mu is large, in one to a few times the time of the fit, *proven*: :doc:`Theorem 8 </proofs/larger_families>`, :doc:`Theorem 9 </proofs/larger_families>`, :doc:`Theorem 10 </proofs/larger_families>`, :doc:`Theorem 11 </proofs/larger_families>` (with ``solve=True``, most data with a best answer, but near a tie or where mu is large)
     - ``univariate/parametric/_solved_shapes.py``, ``univariate/parametric/_expo_weibull_maximum.py``, ``univariate/parametric/_power_law_limit.py``, ``univariate/parametric/_shape_profile.py``
   * - GeneralizedF
     - Without windows, any censoring
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``univariate/parametric/_generalized_f_maximum.py``
   * - Beta4
     - Without windows: failures, with or without right censored rows
     - Likelihood
     - None on some data, *argued*
     - Open
     - No, *argued*
     - Open
     - ``univariate/parametric/_beta4_maximum.py``
   * - Discretize of an Exponential, Rayleigh or BirnbaumSaunders
     - Without windows, any censoring (and any truncation for an Exponential or a Rayleigh)
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (with a limited share, zeros or a fixed parameter where the family behind it is)
     - ``univariate/parametric/fitters/count_rows.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/_maximum_exists.py``
   * - Discretize of a Gamma, Gompertz or InverseGaussian
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (as for the family behind it on ranges, within its limit of work)
     - ``univariate/parametric/fitters/count_rows.py``, ``univariate/parametric/fitters/gamma_proof.py``, ``univariate/parametric/fitters/gompertz_proof.py``, ``univariate/parametric/fitters/inverse_gaussian_proof.py``, ``univariate/parametric/_maximum_exists.py``
   * - PromotionTime of a Gamma, LogNormal, Rayleigh or InverseGaussian
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 22 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`
     - One, *proven*: :doc:`Theorem 21 </proofs/counts>`
     - Yes, from any start better than the law whose hazard never levels off, for units watched from new, *worked out, not checked by Lean*: :doc:`Lemma 2 </proofs/counts>`, :doc:`Theorem 21 </proofs/counts>`
     - At the fit, *proven*: :doc:`Theorem 21 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (with weights and zeros too; with left truncation too)
     - :doc:`proofs/counts`, ``univariate/parametric/fitters/promotion_time_proof.py``, ``univariate/parametric/_maximum_exists.py``
   * - PromotionTime of a Weibull
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 23 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 23 </proofs/counts>`, :doc:`Theorem 24 </proofs/counts>` (with weights and zeros too)
     - :doc:`proofs/counts`, ``univariate/parametric/fitters/promotion_time_proof.py``, ``univariate/parametric/_maximum_exists.py``
   * - PromotionTime of a LogLogistic, BirnbaumSaunders, GeneralizedGamma or ExpoWeibull
     - Without windows, any censoring
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/promotion_time_proof.py``
   * - CustomDistribution
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/declared_concave.py``
   * - Uniform
     - Failures, with or without truncation
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/uniform_any>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 1 </proofs/uniform_any>`
     - ``univariate/parametric/fitters/closed_form.py``, :doc:`Parametric Estimation`
   * - Uniform
     - Any censoring, without truncation
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/uniform_any>`
     - One, *proven*: :doc:`Theorem 3 </proofs/uniform_any>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/uniform_any>`, :doc:`Theorem 4 </proofs/uniform_any>`, :doc:`Theorem 7 </proofs/uniform_any>`, :doc:`Theorem 8 </proofs/uniform_any>`, :doc:`Theorem 9 </proofs/uniform_any>` (within a limit of work that 20,000 different ages do not reach)
     - ``univariate/parametric/fitters/direct_uniform.py``, ``univariate/parametric/fitters/uniform_search.py``, :doc:`Parametric Estimation`
   * - Uniform
     - Any censoring, with truncation
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/uniform_any>`, :doc:`Theorem 10 </proofs/uniform_any>`
     - More than one, the most not known, *argued*
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/uniform_any>`, :doc:`Theorem 5 </proofs/uniform_any>`, :doc:`Theorem 7 </proofs/uniform_any>`, :doc:`Theorem 8 </proofs/uniform_any>`, :doc:`Theorem 9 </proofs/uniform_any>` (all but some that are all but level with a limit, within a limit of work that 20,000 different ages do not reach)
     - ``univariate/parametric/fitters/direct_uniform.py``, ``univariate/parametric/fitters/uniform_search.py``, :doc:`Parametric Estimation`
   * - Binomial, Bernoulli, FixedEventProbability, ExactEventTime
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (the fits by a formula)
     - ``univariate/parametric/fitters/closed_form.py``, ``univariate/parametric/distributions/binomial.py``, :doc:`Parametric Estimation`
   * - Weibull
     - Failures and right censored rows, with left truncation, all weights alike
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 7 </proofs/truncated>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`
     - One, *proven*: :doc:`Theorem 7 </proofs/truncated>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 1 </proofs/weibull_direct_late>`, :doc:`Theorem 2 </proofs/weibull_direct_late>`
     - ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/solved_peaks.py``, ``univariate/parametric/fitters/direct_shape.py``, ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/windowed_proof.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Weibull
     - Failures and right censored rows, with left truncation, weights that differ
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 7 </proofs/truncated>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`
     - One, *proven*: :doc:`Theorem 7 </proofs/truncated>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/solved_peaks.py``, ``univariate/parametric/fitters/direct_shape.py``, ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/windowed_proof.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Weibull
     - With truncation, other than above
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 5 </proofs/truncated>`
     - No limit, on units found failed or still running, with windows shut at both ends among them, *proven*: :doc:`Theorem 8 </proofs/counting_peaks>`
     - Open
     - At the fit; on request: any, *proven*: :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>` (up to about 100 different rows, where the ceiling over all the other laws comes out below the fit)
     - ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/solved_peaks.py``, ``univariate/parametric/fitters/direct_shape.py``, ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/windowed_proof.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Weibull, with ``solve=True``
     - With truncation, any censoring
     - Likelihood
     - Open
     - No limit, on units found failed or still running, with windows shut at both ends among them, *proven*: :doc:`Theorem 8 </proofs/counting_peaks>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 1 </proofs/solved_many_peaks>`, :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>` (up to about 10,000 different rows, unless the work runs out)
     - ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/solved_peaks.py``, ``univariate/parametric/fitters/direct_shape.py``, ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/windowed_proof.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gumbel, GumbelLEV
     - With truncation, any censoring
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 5 </proofs/truncated>`, :doc:`Theorem 9 </proofs/truncated>`
     - No limit, on units found failed or still running, with windows shut at both ends among them. One at most: for the Gumbel, failures and units still running, with left truncation, *proven*: :doc:`Theorem 8 </proofs/counting_peaks>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`
     - Open
     - At the fit; on request: any, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/weibull_direct_late>`, :doc:`Theorem 2 </proofs/weibull_direct_late>`, :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/truncated>`, :doc:`Theorem 1 </proofs/solved_many_peaks>` (failures and right censored rows, with left truncation (GumbelLEV: failures and left censored rows, with right truncation); any other rows in any windows, up to about 100 different rows (50 for a GumbelLEV), where the ceiling over all the other laws comes out below the fit; with ``solve=True`` any rows in any windows, up to about 10,000 different ones)
     - ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/solved_peaks.py``, ``univariate/parametric/fitters/direct_shape.py``, ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/windowed_proof.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - LogNormal, Normal
     - With truncation, any censoring
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 5 </proofs/truncated>`
     - No limit, on units found failed or still running, with windows shut at both ends among them. One at most: for failures with any truncation, and for failures and units still running, with left truncation, *proven*: :doc:`Theorem 8 </proofs/counting_peaks>`, :doc:`Theorem 8 </proofs/truncated>`, :doc:`Theorem 8a </proofs/truncated>`
     - Open
     - At the fit; on request: any, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/normal_direct_any>`, :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/truncated>`, :doc:`Theorem 8a </proofs/truncated>` (failures at known ages in any windows, and failures and units still running with late entries alone, nearly always; and any rows in any windows, up to about 100 different ranges and windows (failures at known ages that share a window count once), where the ceiling over all the other laws comes out below the fit)
     - ``univariate/parametric/fitters/direct_windows.py``, ``univariate/parametric/fitters/_normal_ceiling.py``, ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/windowed_proof.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - LogLogistic, Logistic
     - With truncation, any censoring
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 5 </proofs/truncated>`
     - No limit, on failures alone, or on units looked at once, some in windows shut at both ends (that the first holds for a LogLogistic too is not checked by Lean). One at most: for failures and units still running that all entered at one age, *proven*: :doc:`Theorem 10 </proofs/truncated>`, :doc:`Theorem 8 </proofs/counting_peaks>`, :doc:`Theorem 7a </proofs/truncated>`
     - Open
     - At the fit; on request: any, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/logistic_peaks>`, :doc:`Theorem 5 </proofs/logistic_peaks>`, :doc:`Theorem 6 </proofs/logistic_peaks>`, :doc:`Theorem 7 </proofs/logistic_peaks>`, :doc:`Theorem 8 </proofs/logistic_peaks>`, :doc:`Theorem 12 </proofs/truncated>` (any rows in any windows, up to about 1,000 different ages, where the ceiling over all the other laws comes out below the fit)
     - ``univariate/parametric/fitters/_logistic_ceiling.py``, ``univariate/parametric/fitters/_logistic_peaks.py``, ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/windowed_proof.py``, :doc:`Parametric Estimation`
   * - DiscreteWeibull
     - With truncation, any censoring
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/truncated>`
     - Open
     - Open
     - On request: any, *worked out, not checked by Lean*: :doc:`Theorem 12 </proofs/truncated>`
     - ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/windowed_proof.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Failures and right censored rows, with left truncation, all weights alike
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 16 </proofs/truncated>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - One, *proven*: :doc:`Theorem 7 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/truncated>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/weibull_direct_late>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/direct_shape.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/fitters/windowed_gompertz.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Failures and right censored rows, with left truncation, weights that differ
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 16 </proofs/truncated>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - One, *proven*: :doc:`Theorem 7 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/truncated>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/direct_shape.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/fitters/windowed_gompertz.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - With truncation, other than above
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 16 </proofs/truncated>`
     - More than one, the most not known, *proven*: :doc:`Theorem 9a </proofs/truncated>`
     - Open
     - At the fit; on request: any, *worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/truncated>`, :doc:`Theorem 10 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 12 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 16 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 12 </proofs/counting_peaks>`, :doc:`Theorem 1 </proofs/solved_gompertz>` (with left truncation alone, any rows with a failure at a known age or an interval among them; any others, up to about 50 different rows, where the ceiling over all the other laws comes out below the fit)
     - ``univariate/parametric/fitters/gompertz_proof.py``, ``univariate/parametric/fitters/_curve_ceiling.py``, ``univariate/parametric/fitters/solved_peaks.py``, ``univariate/parametric/fitters/windowed_gompertz.py``, :doc:`Parametric Estimation`
   * - Gamma, Beta
     - With truncation
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 13 </proofs/truncated>`
     - More than one, the most not known, One at most: failures alone, *proven*: :doc:`Theorem 9a </proofs/truncated>`, :doc:`Theorem 13 </proofs/truncated>`
     - Open
     - On request: any, *worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/truncated>`
     - ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/windowed_natural.py``
   * - BirnbaumSaunders, InverseGaussian
     - With truncation
     - Likelihood
     - None on some data, *argued*
     - More than one, the most not known, One at most: failures alone, for the InverseGaussian, *proven*: :doc:`Theorem 9a </proofs/truncated>`, :doc:`Theorem 14 </proofs/truncated>`
     - Open
     - On request: any, *worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/truncated>`
     - ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/windowed_natural.py``, ``univariate/parametric/fitters/windowed_birnbaum_saunders.py``
   * - The other families
     - With truncation
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/_truncated_maximum.py``

*What the data need for a best answer to exist*

- **Weibull, LogLogistic, Logistic, DiscreteWeibull** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`) No single failure time explains every row. (Each row says when its unit failed: at its age, for a failure; after it, for a unit still running; by it, for one found failed; within it, for an interval. Intervals that only touch at an age share it.) Failures at two different ages do not share one, nor do a failure and a unit still running at a later age. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running: the mean age itself for the Logistic. A failure of a DiscreteWeibull at the count k is read as one between k - 1 and k, so failures at 4 and 5 touch at 4 and are not enough. A failure at the count 1, and an interval from the start of the support (0, or for the Logistic minus infinity), only say that the unit failed by an age: it was found failed. Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.Weibull.fit([4, 5])``, ``sp.Weibull.fit([5, 8], c=[0, 1])``, ``sp.Weibull.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.DiscreteWeibull.fit([1, 3], c=[0, 1])``, ``sp.Weibull.fit([5, 5])``, ``sp.Weibull.fit([5, 3], c=[0, 1])``, ``sp.Weibull.fit([10, 20], c=[-1, 1])``, ``sp.Weibull.fit([[0, 1], [3, 3]], c=[2, 1])``, ``sp.Weibull.fit([[1, 3], [3, 5]], c=[2, 2])``

- **Gumbel, GumbelLEV** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`) No single failure time explains every row. (Each row says when its unit failed: at its age, for a failure; after it, for a unit still running; by it, for one found failed; within it, for an interval. Intervals that only touch at an age share it.) Failures at two different ages do not share one, nor do a failure and a unit still running at a later age. With no exact failure and no interval, the units found failed must also have a higher mean age than those still running. An interval from minus infinity only says that the unit failed by an age: it was found failed. Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.Gumbel.fit([4, 5])``, ``sp.Gumbel.fit([5, 8], c=[0, 1])``, ``sp.Gumbel.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.Gumbel.fit([5, 5])``, ``sp.Gumbel.fit([5, 3], c=[0, 1])``, ``sp.Gumbel.fit([10, 20], c=[-1, 1])``, ``sp.Gumbel.fit([[1, 3], [3, 5]], c=[2, 2])``

- **LogNormal, Normal** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`) No single failure time explains every row. (Each row says when its unit failed: at its age, for a failure; after it, for a unit still running; by it, for one found failed; within it, for an interval. Intervals that only touch at an age share it.) Failures at two different ages do not share one, nor do a failure and a unit still running at a later age. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running: the mean age itself for the Normal. An interval from the start of the support (0, or for the Normal minus infinity) only says that the unit failed by an age: it was found failed. Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.LogNormal.fit([4, 5])``, ``sp.LogNormal.fit([5, 8], c=[0, 1])``, ``sp.LogNormal.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.LogNormal.fit([5, 5])``, ``sp.LogNormal.fit([5, 3], c=[0, 1])``, ``sp.LogNormal.fit([10, 20], c=[-1, 1])``, ``sp.LogNormal.fit([[0, 1], [3, 3]], c=[2, 1])``, ``sp.LogNormal.fit([[1, 3], [3, 5]], c=[2, 2])``

- **Exponential, Rayleigh** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 19 </proofs/counting_peaks>`) Some unit is known to have failed, and some unit to have lasted past age 0. One exact failure does both.
  - *Just enough:* ``sp.Exponential.fit([5])``, ``sp.Exponential.fit([5, 8], c=[-1, 1])``
  - *Just short:* ``sp.Exponential.fit([5, 8], c=[1, 1])``, ``sp.Exponential.fit([5, 8], c=[-1, -1])``

- **Exponential, Rayleigh** (With truncation, any censoring)

  - *Still refused by a count:* all

- **Poisson** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/counts>`) Some unit is known to have failed. (Where every count can have been 0, the best mu is 0.)
  - *Just enough:* ``sp.Poisson.fit([0, 1])``, ``sp.Poisson.fit([0, 0, 0])``
  - *Just short:* ``sp.Poisson.fit([3, 4], c=[1, 1])``

- **Geometric** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/counts>`) Some unit is known to have failed. (Where every one can have failed at 1, the best p is 1.)
  - *Just enough:* ``sp.Geometric.fit([2])``, ``sp.Geometric.fit([1, 1, 1])``
  - *Just short:* ``sp.Geometric.fit([3, 4], c=[1, 1])``

- **BirnbaumSaunders** (Without windows, any censoring)

  - *Exactly when:* (*argued*) No single failure time explains every row, and the likelihood rises from both of the laws that the family tends to: one with half of the units never failing, and one with half failing at once. The slope from each is worked out from the data. Failures alone at two ages are enough.
  - *Just enough:* ``sp.BirnbaumSaunders.fit([4, 5])``
  - *Just short:* ``sp.BirnbaumSaunders.fit([5, 5])``, ``sp.BirnbaumSaunders.fit([4, 5, 90, 90, 90], c=[0, 0, 1, 1, 1])``

- **InverseGaussian** (Failures and right censored rows)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`) No single failure time explains every row, and the likelihood rises from the law with an infinite mean, F(x) = 2 Phi(-h / sqrt(x)) at its best h: the number of failures is above the sum of F / (1 - F) over the units still running.
  - *Just enough:* ``sp.InverseGaussian.fit([4, 5])``
  - *Just short:* ``sp.InverseGaussian.fit([5, 5])``, ``sp.InverseGaussian.fit([4, 5, 100, 100, 100], c=[0, 0, 1, 1, 1])``

- **InverseGaussian** (Without windows, any other censoring)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/gamma_beta_gompertz>`) As for failures and right censored rows. (So with no unit still running, only that no single failure time explains every row.)
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`) One failure time explains every row.
  - *Just short:* ``sp.InverseGaussian.fit([5, 8], c=[0, -1])``

- **Gamma, Beta** (Without windows: for a Gamma, failures that weigh at least as much as the other rows; for a Beta, failures alone)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`) Failures at two different ages; or, for a Gamma, a row that a failure at the one age does not explain.
  - *Just enough:* ``sp.Gamma.fit([4, 5])``, ``sp.Beta.fit([0.4, 0.5])``
  - *Just short:* ``sp.Gamma.fit([5, 5])``, ``sp.Beta.fit([0.5, 0.5])``

- **Gamma** (Without windows: failures at known ages, and units still running that weigh more than them)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_direct>`) Failures at two different ages, or one and a unit still running at a later age.
  - *Just enough:* ``sp.Gamma.fit([5, 8, 9], c=[0, 1, 1])``
  - *Just short:* ``sp.Gamma.fit([5, 3, 4], c=[0, 1, 1])``

- **Gamma, Beta** (Without windows, any other rows)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 2 </proofs/gamma_beta_gompertz>`) No single failure time explains every row. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running (for the Beta, a higher mean of log(x / (1 - x))). Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.Gamma.fit([5, 8, 9], c=[0, -1, 1])``
  - *Just short:* ``sp.Gamma.fit([10, 20], c=[-1, 1])``, ``sp.Beta.fit([0.4, 0.5], c=[-1, 1])``

- **Gompertz** (Failures and right censored rows, all weights alike)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`) Failures at two different ages, or one and a unit that outlasted it.
  - *Just enough:* ``sp.Gompertz.fit([4, 5])``, ``sp.Gompertz.fit([5, 8], c=[0, 1])``
  - *Just short:* ``sp.Gompertz.fit([5, 5])``, ``sp.Gompertz.fit([5, 3], c=[0, 1])``

- **Gompertz** (Failures and right censored rows, weights that differ)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`) Failures at two different ages, or one and a unit that outlasted it.
  - *Just enough:* ``sp.Gompertz.fit([4, 5], w=[1, 2])``
  - *Just short:* ``sp.Gompertz.fit([5, 5], w=[1, 2])``

- **Gompertz** (Without windows, any other censoring)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`) No single failure time explains every row, and some row is an exact failure or an interval. With neither, it is enough that the share found failed at the youngest age is below the share over all ages.
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 3 </proofs/gamma_beta_gompertz>`) One failure time explains every row; or no row is an exact failure or an interval, and the share found failed among the units inspected up to an age is never below the share over all ages.
  - *Just enough:* ``sp.Gompertz.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.Gompertz.fit([10, 20], c=[-1, 1])``

- **GeneralizedGamma** (Failures, with or without weights)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`) Some member of the family is more likely than both of the laws that it tends to: the best power law that ends at the last failure, and the best Pareto law from the first. The fit works it out over every parameter value; there is no simpler condition on the ages. Few failures often fall short.
  - *Just enough:* ``sp.GeneralizedGamma.fit([4, 7, 9, 12, 15, 21, 8, 10])``
  - *Just short:* ``sp.GeneralizedGamma.fit([1, 2, 3])``, ``sp.GeneralizedGamma.fit([4, 5, 6, 7])``

- **GeneralizedGamma** (Any other)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`, :doc:`Theorem 3 </proofs/larger_families>`) Some member of the family is more likely than every law that it tends to: the best power law that stops at an age, the best Pareto law from one, and, where every row is left or right censored, the same chance of failure at every age. So no single age may explain every row, and on left and right censored rows alone the units found failed must have the higher mean log age. The fit works out the rest over every parameter value. Two different failures can be enough.
  - *Just enough:* ``sp.GeneralizedGamma.fit([[2, 3], [5, 5], [3, 3], [8, 8]], c=[2, 0, 1, 1], n=[2, 3, 1, 1])``
  - *Just short:* ``sp.GeneralizedGamma.fit([3, 5, 4, 4.5], c=[0, 0, 1, 1])``, ``sp.GeneralizedGamma.fit([1, 2, 3, 4, 5, 6], c=[-1, -1, 1, -1, 1, 1])``

- **NegativeBinomial** (Failures at known counts, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/counts>`) The variance of x (divided by n) is above the mean of x - 1.
  - *Just enough:* ``sp.NegativeBinomial.fit([1, 1, 2, 9])``, ``sp.NegativeBinomial.fit([1, 1, 3, 4])``
  - *Just short:* ``sp.NegativeBinomial.fit([3, 4, 4, 5])``, ``sp.NegativeBinomial.fit([1, 1, 2, 2])``

- **NegativeBinomial** (Without windows, with units still running, found failed, or failed in an interval)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/counts>`) Some NegativeBinomial is at least as likely as the best Poisson of x - 1 and, where no unit is known to have failed after 1, as the best law whose units fail at 1 or never: the two laws that the family runs to.
  - *There is none where:* (*proven*: :doc:`Theorem 2 </proofs/counts>`) No exact failure and no interval, and a share found failed that is never below its value over all ages.
  - *Just enough:* ``sp.NegativeBinomial.fit([1, 2, 2, 5, 9], c=[0, -1, 0, 1, 0])``
  - *Just short:* ``sp.NegativeBinomial.fit([5, 5, 2], c=[-1, 1, -1])``

- **NegativeBinomial** (With left or right truncation or both, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 17 </proofs/counts>`) Some NegativeBinomial is at least as likely, seen through the same windows, as the best law at each edge of the family: the Poisson of x - 1; the law of x - 1 with chances in proportion to q**y / y, where every unit entered after 1 or may have failed at 1; and, where the data allow them, p = 0 (every failure seen through a window that ends) and a share that never fails (no failure known after 1 in a window without an end).
  - *There is none where:* (*proven*: :doc:`Theorem 16 </proofs/counts>`) Every observation allows the first value of its window, or every one the last.

- **BetaGeometric** (Any censoring, with or without left truncation)

  - *Exactly when:* (*proven*: :doc:`Theorem 6 </proofs/counts>`, :doc:`Theorem 7 </proofs/counts>`) Some BetaGeometric is at least as likely as the best Geometric and, where no unit is known to have failed after 1, as the best law whose units fail at 1 or never: the two laws that the family runs to. (Where some unit seen from the start outlived its first trial.) On failures alone a variance of x (divided by n) above m (m - 1), with m its mean, is enough, but not necessary.
  - *There is none where:* (*proven*: :doc:`Theorem 2 </proofs/counts>`, :doc:`Theorem 26 </proofs/counts>`) No exact failure and no interval, and a share found failed that is never below its value over all ages.
  - *Just enough:* ``sp.BetaGeometric.fit([1, 1, 1, 9])``
  - *Just short:* ``sp.BetaGeometric.fit([5, 5, 2], c=[-1, 1, -1])``

- **BetaGeometric** (With right truncation, with or without left; any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 27 </proofs/counts>`) Some BetaGeometric is at least as likely, seen through the same windows, as the best law at each edge of the family: the Geometric; the law with a = 0, whose chances are in proportion to 1 / (b + x - 1) in a window that ends; the one with b = 0, under which every unit seen from the start fails on its first trial; and, for units seen from the start in a window without an end, the one under which a unit fails on its first trial or never.
  - *There is none where:* (*proven*: :doc:`Theorem 26 </proofs/counts>`) Every row allows the first value of its window; or every unit is still running, or was seen only as it failed (from the start) and may have failed on its first trial; or every unit seen from the start may have failed on its first trial, and every one that entered later is still running.
  - *Just enough:* ``sp.BetaGeometric.fit([1, 1, 1, 1, 2, 2, 3, 5, 9, 14], tr=15)``
  - *Just short:* ``sp.BetaGeometric.fit([1, 1, 2, 3], tl=[0, 0, 1, 2], tr=9)``

- **Hypoexponential, two stages** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 9 </proofs/counts>`, :doc:`Theorem 10 </proofs/counts>`) On failures at known ages and units still running, one failure. With left censored rows or intervals, some two rates are at least as likely as the best Exponential, the one law that two stages run to.
  - *Just enough:* ``sp.Hypoexponential.fit([5], stages=2)``, ``sp.Hypoexponential.fit([5, 8], c=[0, 1], stages=2)``
  - *Just short:* ``sp.Hypoexponential.fit([5, 8], c=[1, 1], stages=2)``

- **Hypoexponential, three stages** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 9 </proofs/counts>`) Some three rates are at least as likely as the best two, the laws that three stages run to as one takes no time. There can be a peak of three that is not. (Of more stages the same holds, with the best of one fewer, which is not itself known to be that.)
  - *Just enough:* ``sp.Hypoexponential.fit([3, 4, 5, 8], c=[0, 0, 0, 1], stages=3)``
  - *Just short:* ``sp.Hypoexponential.fit([5, 8], c=[1, 1], stages=3)``

- **Discretize of a Weibull, LogNormal or LogLogistic** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 13 </proofs/counts>`, :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`) What the family behind it needs, with a failure at the count k read as one between k - 1 and k. So failures at 4 and 5 are not enough for a Weibull, as they touch at 4, and failures at 4 and 6 are.
  - *Just enough:* ``sp.Discretize(sp.Weibull).fit([4, 6])``
  - *Just short:* ``sp.Discretize(sp.Weibull).fit([4, 5])``, ``sp.Discretize(sp.Weibull).fit([5, 5])``

- **ExpoWeibull** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/larger_families>`, :doc:`Theorem 2 </proofs/larger_families>`, :doc:`Theorem 3 </proofs/larger_families>`) Some member of the family is more likely than every law that it tends to: the best power law that stops at an age, the best Frechet law, and, where every row is left or right censored, the same chance of failure at every age. So no single age may explain every row, and on left and right censored rows alone the units found failed must have the higher mean log age. The fit works out the rest. Two different failures can be enough.
  - *Just enough:* ``sp.ExpoWeibull.fit([[2, 8], [1, 2], [5, 5], [3, 3], [8, 8]], c=[2, 2, 1, 1, 1], n=[3, 1, 1, 1, 1])``
  - *Just short:* ``sp.ExpoWeibull.fit([3, 5, 9])``, ``sp.ExpoWeibull.fit([1, 2, 3, 4, 5, 6], c=[-1, -1, 1, -1, 1, 1])``

- **GeneralizedF** (Without windows, any censoring)

  - *Still refused by a count:* all

- **Beta4** (Without windows: failures, with or without right censored rows)

  - *There is none where:* (*proven*: :doc:`Theorem 14 </proofs/larger_families>`) Some failure is at a known age. Only one kind of data with such a failure has an upper limit: a unit is known to have failed before the first of them, and another to have lasted past the last. Whether that limit is reached is not known, nor is it for data with no failure at a known age.
  - *Still refused by a count:* all

- **Discretize of an Exponential, Rayleigh or BirnbaumSaunders** (Without windows, any censoring (and any truncation for an Exponential or a Rayleigh))

  - *Exactly when:* (*argued*) For an Exponential or a Rayleigh, some unit that is known to have failed, and one that outlived the count 1. For a BirnbaumSaunders what the family needs, with a failure at the count k read as one between k - 1 and k.
  - *Just enough:* ``sp.Discretize(sp.Rayleigh).fit([2])``
  - *Just short:* ``sp.Discretize(sp.Rayleigh).fit([1, 1])``

- **Discretize of a Gamma, Gompertz or InverseGaussian** (Without windows, any censoring)

  - *Exactly when:* (*argued*) What the family behind it needs, with a failure at the count k read as one between k - 1 and k. Nothing of these families for intervals is taken over: a count is never a failure at a known age.
  - *Just enough:* ``sp.Discretize(sp.Gamma).fit([4, 6])``
  - *Just short:* ``sp.Discretize(sp.Gamma).fit([4, 5])``

- **PromotionTime of a Gamma, LogNormal, Rayleigh or InverseGaussian** (Failures and right censored rows)

  - *Exactly when:* (*proven*: :doc:`Theorem 22 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`) Failures at two different ages (one, for a Rayleigh) that die down before the units still running were last seen. Exactly: fit the law whose hazard never levels off (a Weibull; for a Rayleigh, a Rayleigh; for an InverseGaussian, F0 with an infinite mean) and add up g over the ages of the failures, with g the square of the age (Rayleigh), of its log (LogNormal) or the age itself (Gamma, InverseGaussian). The sum has to be below what that law expects of it by the ages at which the units were last seen.
  - *Just enough:* ``sp.PromotionTime(sp.Gamma).fit([2, 2.5, 9, 9], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.PromotionTime(sp.Gamma).fit([1, 2, 3, 4, 5, 5], c=[0, 0, 0, 0, 0, 1])``

- **PromotionTime of a Weibull** (Failures and right censored rows)

  - *Exactly when:* (*proven*: :doc:`Theorem 23 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`) Failures at two different ages that die down before the units still running were last seen. It is enough that, with b the shape of the best Weibull, the sum of the ages to the power b over the failures is below what that Weibull expects of it by the ages at which the units were last seen. Where it is not so, there can be a best answer at another shape, and the shapes are searched.
  - *Just enough:* ``sp.PromotionTime(sp.Weibull).fit([2, 2.5, 9, 9], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.PromotionTime(sp.Weibull).fit([4, 4, 9], c=[0, 0, 1])``

- **PromotionTime of a LogLogistic, BirnbaumSaunders, GeneralizedGamma or ExpoWeibull** (Without windows, any censoring)

  - *There is none where:* (*argued*) Every unit that failed can have failed at one age, and one of them did at a known age.
  - *Still refused by a count:* all but data with a failure at one known age that explains every other
  - *Just short:* ``sp.PromotionTime(sp.LogLogistic).fit([4, 4, 9], c=[0, 0, 1])``

- **CustomDistribution** (Any that it takes)

  - *Still refused by a count:* all

- **Uniform** (Failures, with or without truncation)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/uniform_any>`) Failures at two different ages. With right truncation, also no first failure exactly at its own tr.
  - *Just enough:* ``sp.Uniform.fit([4, 5])``
  - *Just short:* ``sp.Uniform.fit([5, 5])``, ``sp.Uniform.fit([4, 5], tr=[4, 6])``

- **Uniform** (Any censoring, without truncation)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/uniform_any>`) No single failure time explains every row. With no exact failure and no interval, the units found failed must also have a higher mean age than those still running.
  - *Just enough:* ``sp.Uniform.fit([5, 9], c=[0, 1])``, ``sp.Uniform.fit([5, 4], c=[0, -1])``
  - *Just short:* ``sp.Uniform.fit([5, 5], c=[1, -1])``, ``sp.Uniform.fit([5, 6, 4], c=[1, 1, -1])``

- **Uniform** (Any censoring, with truncation)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/uniform_any>`, :doc:`Theorem 10 </proofs/uniform_any>`) Some Uniform is as likely as every limit: as its b, its a or both run off, or as its a comes up to the end of the window of a unit known to have failed by it (or b down to the start of one). And no failure is at the end of its own window with every other row's range open there. The search settles both.
  - *Just enough:* ``sp.Uniform.fit([8, 26, 5, 19], c=[0, 0, 1, 1], tl=[0, 24, 4, 8])``
  - *Just short:* ``sp.Uniform.fit([3, 5, 4], c=[0, 0, 1], tr=[3, float('inf'), float('inf')])``

- **Weibull** (Failures and right censored rows, with left truncation, all weights alike)

  - *Exactly when:* (*proven*: :doc:`Theorem 7 </proofs/truncated>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`) No single failure time explains every row. With every unit entered late, the failures must also not come too early: with y the log of an age and l its value at entry, their mean y has to be above sum(y^2 - l^2) / (2 sum(y - l)) over all the units.
  - *Just enough:* ``sp.Weibull.fit([4, 5], tl=1)``, ``sp.Weibull.fit([4, 5], tl=[0, 1])``
  - *Just short:* ``sp.Weibull.fit([2.1, 9, 9, 9], c=[0, 1, 1, 1], tl=[2] * 4)``, ``sp.Weibull.fit([5, 5], tl=1)``

- **Weibull** (Failures and right censored rows, with left truncation, weights that differ)

  - *Exactly when:* (*proven*: :doc:`Theorem 7 </proofs/truncated>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`) No single failure time explains every row. With every unit entered late, the failures must also not come too early: with y the log of an age and l its value at entry, their mean y has to be above sum(y^2 - l^2) / (2 sum(y - l)) over all the units.
  - *Just enough:* ``sp.Weibull.fit([4, 5], tl=1, w=[1, 2])``
  - *Just short:* ``sp.Weibull.fit([5, 5], tl=1, w=[1, 2])``

- **Weibull** (With truncation, other than above)

  - *Enough:* (*proven*: :doc:`Theorem 5 </proofs/truncated>`) Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. (An interval that starts where its own window does only says that the unit failed by its end, and one that ends where its window does only that it was running at its start.) Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* (*proven*: :doc:`Theorem 3 </proofs/truncated>`, :doc:`Theorem 4 </proofs/truncated>`, :doc:`Theorem 4a </proofs/truncated>`) One failure time explains every row, with an exact failure at it or some room about it (ranges that only touch at a time settle nothing under a window); or no unit is known to have failed between two ages, no window has both ends, and the units without a window all had failed, or were all running; or ranges only touch at one age and one window does at least as well as each of theirs. Data for which the fit is below the best law that the family tends to can have none as well: ``maximum_check()`` finds that out.
  - *Just enough:* ``sp.Weibull.fit([6, 6, 3, 2, 2, 4, 5], c=[-1, -1, -1, 1, 1, 1, 1], tl=[0] * 6 + [1])``, ``sp.Weibull.fit([[3, 3], [2, 2], [3, 3], [2, 8]], c=[-1, -1, -1, 2], n=[3, 1, 2, 3], tl=[0, 0, 0, 1], tr=[8, 6, 6, float('inf')])``
  - *Just short:* ``sp.Weibull.fit([[3, 4], [2, 2], [2, 2]], c=[2, 0, 0], tl=[3, 0, 0])``

- **Gumbel, GumbelLEV** (With truncation, any censoring)

  - *Enough:* (*proven*: :doc:`Theorem 5 </proofs/truncated>`, :doc:`Theorem 9 </proofs/truncated>`) Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. (An interval that starts where its own window does only says that the unit failed by its end, and one that ends where its window does only that it was running at its start.) A GumbelLEV also needs that no failure is at the end of its own window, or that enough other units outweigh it. Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* (*proven*: :doc:`Theorem 3 </proofs/truncated>`, :doc:`Theorem 4 </proofs/truncated>`, :doc:`Theorem 4a </proofs/truncated>`, :doc:`Theorem 7 </proofs/truncated>`, :doc:`Theorem 9 </proofs/truncated>`, :doc:`Theorem 1 </proofs/weibull_direct_late>`) One failure time explains every row, with an exact failure at it or some room about it (ranges that only touch at a time settle nothing under a window); or no unit is known to have failed between two ages, no window has both ends, and the units without a window all had failed, or were all running; or, for a GumbelLEV, a failure at the end of its own window raises the likelihood without limit; or, for a Gumbel with every unit entered late, the failures come too early: with y the age and l its value at entry, their mean y is not above sum(y^2 - l^2) / (2 sum(y - l)) over all the units; or ranges only touch at one age and one window does at least as well as each of theirs. Data for which the fit is below the best law that the family tends to can have none as well: ``maximum_check()`` finds that out.
  - *Just enough:* ``sp.Gumbel.fit([6, 6, 3, 2, 2, 4, 5], c=[-1, -1, -1, 1, 1, 1, 1], tl=[float('-inf')] * 6 + [1])``
  - *Just short:* ``sp.GumbelLEV.fit([2, 5, 6], tr=[2, float('inf'), float('inf')])``

- **LogNormal, Normal** (With truncation, any censoring)

  - *Enough:* (*proven*: :doc:`Theorem 5 </proofs/truncated>`) Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. (An interval that starts where its own window does only says that the unit failed by its end, and one that ends where its window does only that it was running at its start.) Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* (*proven*: :doc:`Theorem 3 </proofs/truncated>`, :doc:`Theorem 4 </proofs/truncated>`, :doc:`Theorem 4a </proofs/truncated>`, :doc:`Theorem 7 </proofs/truncated>`) One failure time explains every row, with an exact failure at it or some room about it (ranges that only touch at a time settle nothing under a window); or no unit is known to have failed between two ages, no window has both ends, and the units without a window all had failed, or were all running; or, for a LogNormal and a Normal with every unit entered late, the failures come too early: with y the age (its log for a LogNormal) and l its value at entry, their mean y is not above sum(y^2 - l^2) / (2 sum(y - l)) over all the units; or ranges only touch at one age and one window does at least as well as each of theirs. Data for which the fit is below the best law that the family tends to can have none as well: ``maximum_check()`` finds that out.
  - *Just enough:* ``sp.LogNormal.fit([1, 5], c=[0, 1], n=[3, 2], tl=[0, 1])``
  - *Just short:* ``sp.LogNormal.fit([2.1, 9, 9, 9], c=[0, 1, 1, 1], tl=[2] * 4)``, ``sp.Normal.fit([[3, 4], [2, 2], [2, 2]], c=[2, 0, 0], tl=[3, 0, 0])``

- **LogLogistic, Logistic** (With truncation, any censoring)

  - *Enough:* (*proven*: :doc:`Theorem 5 </proofs/truncated>`) Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. (An interval that starts where its own window does only says that the unit failed by its end, and one that ends where its window does only that it was running at its start.) Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* (*proven*: :doc:`Theorem 3 </proofs/truncated>`, :doc:`Theorem 4 </proofs/truncated>`, :doc:`Theorem 4a </proofs/truncated>`, :doc:`Theorem 7a </proofs/truncated>`) One failure time explains every row, with an exact failure at it or some room about it (ranges that only touch at a time settle nothing under a window); or no unit is known to have failed between two ages, no window has both ends, and the units without a window all had failed, or were all running; or, for a Logistic and a LogLogistic with failures and running units that all entered at one age l, with t = y - l (y the log of the age for the second) and H the failures over the sum of all t, the sum of exp(-H t), a failure counted twice, is not below the number of units; or ranges only touch at one age and one window does at least as well as each of theirs. Data for which the fit is below the best law that the family tends to can have none as well: ``maximum_check()`` finds that out.
  - *Just enough:* ``sp.LogLogistic.fit([1, 5], c=[0, 1], n=[3, 2], tl=[0, 1])``
  - *Just short:* ``sp.Logistic.fit([[3, 4], [2, 2], [2, 2]], c=[2, 0, 0], tl=[3, 0, 0])``, ``sp.LogLogistic.fit([12, 14, 20, 900], tl=10)``

- **DiscreteWeibull** (With truncation, any censoring)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/truncated>`) Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. (An interval that starts where its own window does only says that the unit failed by its end, and one that ends where its window does only that it was running at its start.) Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/truncated>`, :doc:`Theorem 4 </proofs/truncated>`, :doc:`Theorem 4a </proofs/truncated>`) One failure time explains every row, with an exact failure at it or some room about it (ranges that only touch at a time settle nothing under a window); or no unit is known to have failed between two ages, no window has both ends, and the units without a window all had failed, or were all running; or ranges only touch at one age and one window does at least as well as each of theirs. Data for which the fit is below the best law that the family tends to can have none as well: ``maximum_check()`` finds that out.
  - *Just enough:* ``sp.DiscreteWeibull.fit([2, 5], c=[0, 1], n=[3, 2], tl=[0, 1])``
  - *Just short:* ``sp.DiscreteWeibull.fit([[3, 4], [2, 2], [2, 2]], c=[2, 0, 0], tl=[3, 0, 0])``

- **Gompertz** (Failures and right censored rows, with left truncation, all weights alike)

  - *Exactly when:* (*proven*: :doc:`Theorem 16 </proofs/truncated>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`) Some unit failed, and no single failure time explains every row.
  - *Just enough:* ``sp.Gompertz.fit([4, 5], tl=1)``
  - *Just short:* ``sp.Gompertz.fit([5, 5], tl=1)``

- **Gompertz** (Failures and right censored rows, with left truncation, weights that differ)

  - *Exactly when:* (*proven*: :doc:`Theorem 16 </proofs/truncated>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`) Some unit failed, and no single failure time explains every row.
  - *Just enough:* ``sp.Gompertz.fit([4, 5], tl=1, w=[1, 2])``
  - *Just short:* ``sp.Gompertz.fit([5, 5], tl=1, w=[1, 2])``

- **Gompertz** (With truncation, other than above)

  - *Enough:* (*proven*: :doc:`Theorem 16 </proofs/truncated>`) Two things: some unit with no right truncation failed at a known age, or is known to have been running at an age after its entry and to have failed by a later one; and no single failure time explains every row. Where the first is not so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* (*proven*: :doc:`Theorem 16 </proofs/truncated>`) One failure time explains every row, with an exact failure at it or some room about it; or every row is explained by units that fail at their entry or never: each unit known to have been running after its entry is still running and has no right truncation, and it entered later than every unit found failed that has none.
  - *Just enough:* ``sp.Gompertz.fit([5, 7], c=[0, 1], tl=0, tr=9)``
  - *Just short:* ``sp.Gompertz.fit([5, 5], tl=1, tr=30)``

- **Gamma, Beta** (With truncation)

  - *Enough:* (*proven*: :doc:`Theorem 13 </proofs/truncated>`) The four things that the families of a position and a spread need with truncation, without a condition on failures at the end of their own windows: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. (For the Beta, a window from 0 or up to 1 is none on that side.)
  - *There is none where:* (*proven*: :doc:`Theorem 13 </proofs/truncated>`) One failure time explains every row, with an exact failure at it or some room about it; or ranges only touch at one age and one window does at least as well as each of theirs.
  - *Just enough:* ``sp.Gamma.fit([4, 5], tl=[0, 1])``
  - *Just short:* ``sp.Gamma.fit([5, 5], tl=[0, 1])``

- **BirnbaumSaunders, InverseGaussian** (With truncation)

  - *There is none where:* (*proven*: :doc:`Theorem 14 </proofs/truncated>`, :doc:`Theorem 15 </proofs/truncated>`) One failure time explains every row, with an exact failure at it or some room about it; or ranges only touch at one age and one window does at least as well as each of theirs.
  - *Just short:* ``sp.InverseGaussian.fit([5, 5], tl=[0, 1])``

- **The other families** (With truncation)

  - *Still refused by a count:* every family but the Gamma, Beta, BirnbaumSaunders, InverseGaussian, NegativeBinomial, BetaGeometric and Hypoexponential; and any family with an option, unless the rows that the option cannot explain settle that there is a best answer

*What Lean has checked*

- **Weibull, LogLogistic, Logistic, DiscreteWeibull** (Without windows, any censoring)

  - *Is there a best answer?* ``family_best_iff``, ``family_looked_iff``
  - *How many peaks?* ``family_only_peak``
  - *Does a climb with halved steps reach it?* ``family_climb``, ``family_climb_looked``
  - *Is the fit in hand it?* ``stop_bound``, ``logistic_verified``, ``loglogistic_verified``, ``FirstPageCeiling.fit_gap``, ``family_gap``

- **Gumbel, GumbelLEV** (Without windows, any censoring)

  - *Is there a best answer?* ``family_best_iff``, ``family_looked_iff``
  - *How many peaks?* ``family_only_peak``
  - *Does a climb with halved steps reach it?* ``family_climb``, ``family_climb_looked``
  - *Is the fit in hand it?* ``gumbel_stop_bound``, ``lev_stop_bound``, ``FirstPageCeiling.fit_gap``, ``family_gap``

- **LogNormal, Normal** (Without windows, any censoring)

  - *Is there a best answer?* ``family_best_iff``, ``family_looked_iff``
  - *How many peaks?* ``family_only_peak``
  - *Does a climb with halved steps reach it?* ``family_climb``, ``family_climb_looked``
  - *Is the fit in hand it?* ``normal_failures_best``, ``lognormal_failures_best``, ``normal_verified``, ``normal_verified_far``, ``lognormal_verified``, ``lognormal_verified_far``, ``FirstPageCeiling.fit_gap``, ``family_gap``

- **Exponential, Rayleigh** (Without windows, any censoring)

  - *Is there a best answer?* ``exponential_best_iff``, ``OneNumber.rayleigh_best_iff``
  - *How many peaks?* ``one_scale_top``

- **Exponential, Rayleigh** (With truncation, any censoring)

  - *How many peaks?* ``one_scale_top``

- **Poisson** (Without windows, any censoring)

  - *Is there a best answer?* ``poisson_one_best``, ``poisson_none``, ``poisson_all_zero``
  - *How many peaks?* ``poisson_one_best``
  - *Does a climb with halved steps reach it?* ``CountsEdges.climb_converges``, ``poisson_one_best``
  - *Is the fit in hand it?* In part only. Lean has the formula for counts seen exactly (``poisson_mean``), and not the ceiling for other rows.

- **Geometric** (Without windows, any censoring)

  - *Is there a best answer?* ``geometric_one_best``, ``geometric_none``, ``geometric_all_zero``
  - *How many peaks?* ``geometric_one_best``
  - *Does a climb with halved steps reach it?* ``CountsEdges.climb_converges``, ``geometric_one_best``
  - *Is the fit in hand it?* In part only. Lean has the formula for counts seen exactly (``geometric_share``), and not the ceiling for other rows.

- **Gamma, Beta** (Without windows: for a Gamma, failures that weigh at least as much as the other rows; for a Beta, failures alone)

  - *Is the fit in hand it?* In part only. Lean has it for a Gamma that is solved, on failures and units still running (``gamma_failed_ceiling``, ``gamma_one_look``), and not for the fits that are searched for.

- **Gamma** (Without windows: failures at known ages, and units still running that weigh more than them)

  - *Is there a best answer?* ``gamma_running_best_iff``
  - *How many peaks?* ``gamma_one_peak``
  - *Does a climb with halved steps reach it?* ``GammaDirectBest.gamma_climb_arrives``
  - *Is the fit in hand it?* In part only. Lean has it for a Gamma that is solved, on failures and units still running (``gamma_failed_ceiling``, ``gamma_one_look``), and not for the fits that are searched for.

- **Gompertz** (Failures and right censored rows, all weights alike)

  - *Is there a best answer?* ``gompertz_best_exists_iff``
  - *How many peaks?* ``gompertz_top_is_best``
  - *Is the fit in hand it?* ``gompertz_lost``

- **Gompertz** (Failures and right censored rows, weights that differ)

  - *Is there a best answer?* ``gompertz_best_exists_iff``
  - *How many peaks?* ``gompertz_top_is_best``

- **GeneralizedGamma** (Failures, with or without weights)

  - *Is there a best answer?* ``gg_best_iff``, ``families_no_best_of_one_age``

- **GeneralizedGamma** (Any other)

  - *Is there a best answer?* ``gg_best_iff``, ``families_no_best_of_one_age``, ``families_best_of_one_age``, ``gg_best_iff_one_sided``, ``families_no_best_one_sided``
  - *Is the fit in hand it?* ``ggamma_near_normal``, ``ggamma_ceiling``, ``ggamma_exists``

- **NegativeBinomial** (Failures at known counts, without windows)

  - *Is there a best answer?* ``negBin_seen_iff``
  - *How many peaks?* ``negBin_one_peak``
  - *Is the fit in hand it?* ``negBin_verified``

- **NegativeBinomial** (Without windows, with units still running, found failed, or failed in an interval)

  - *Is there a best answer?* ``negBin_best_iff``, ``negBin_none_certain``
  - *Is the fit in hand it?* ``negBin_verified``
  - *Which data have none?* ``flat_negBin_none``

- **NegativeBinomial** (With left or right truncation or both, any censoring)

  - *Is there a best answer?* ``negBin_window_best_iff``
  - *Is the fit in hand it?* ``negBin_window_two_convex``, ``negBin_shut_two_convex``, ``negBin_window_ceiling_plane``, ``negBin_window_ceiling_edge_a``, ``negBin_window_ceiling_edge_q``, ``negBin_window_ceiling_ends``, ``negBin_window_ceiling_low``, ``negBin_window_cover``
  - *Which data have none?* ``negBin_window_none``

- **BetaGeometric** (Any censoring, with or without left truncation)

  - *Is there a best answer?* ``betaGeo_best_iff``, ``betaGeo_none_certain``, ``betaGeo_seen``
  - *Is the fit in hand it?* ``betaGeo_ceiling``
  - *Which data have none?* ``flat_betaGeo_none``, ``betaGeo_window_none``

- **BetaGeometric** (With right truncation, with or without left; any censoring)

  - *Is there a best answer?* ``betaGeo_window_best_iff``
  - *Is the fit in hand it?* ``betaGeo_G_convex``, ``betaGeo_box_corners``, ``betaGeo_ceiling_plane``, ``betaGeo_ceiling_edge_u``, ``betaGeo_ceiling_edge_v``, ``betaGeo_ceiling_ends``, ``betaGeo_ceiling_corner``, ``betaGeo_window_cover``
  - *Which data have none?* ``betaGeo_window_none``

- **Hypoexponential, two stages** (Without windows, any censoring)

  - *Is there a best answer?* ``stages_best_iff``, ``two_stages_best``
  - *How many peaks?* ``CountsTwoPeaks.two_peaks``
  - *Does a climb with halved steps reach it?* ``CountsTwoPeaks.two_peaks``
  - *Is the fit in hand it?* ``two_stages_ceiling``

- **Hypoexponential, three stages** (Without windows, any censoring)

  - *Is there a best answer?* ``stages_best_iff``

- **Discretize of a Weibull, LogNormal or LogLogistic** (Without windows, any censoring)

  - *Is there a best answer?* ``rounded_lik``, ``family_best_iff``, ``family_looked_iff``
  - *How many peaks?* ``rounded_lik``, ``family_only_peak``
  - *Does a climb with halved steps reach it?* ``rounded_lik``, ``family_climb``, ``family_climb_looked``
  - *Is the fit in hand it?* ``rounded_lik``, ``FirstPageCeiling.fit_gap``, ``family_gap``

- **ExpoWeibull** (Without windows, any censoring)

  - *Is there a best answer?* ``ew_best_iff``, ``families_no_best_of_one_age``, ``families_best_of_one_age``, ``ew_best_iff_one_sided``, ``families_no_best_one_sided``
  - *Is the fit in hand it?* ``expow_profile_bends``, ``expow_beyond``, ``expow_ceiling``, ``expow_exists``

- **Beta4** (Without windows: failures, with or without right censored rows)

  - *Which data have none?* ``beta4_no_limit_iff``

- **PromotionTime of a Gamma, LogNormal, Rayleigh or InverseGaussian** (Failures and right censored rows)

  - *Is there a best answer?* ``promotion_gamma_exists``, ``promotion_lognormal_exists``, ``promotion_rayleigh_exists``, ``promotion_inverse_gaussian_exists``, ``promotion_one_age``
  - *How many peaks?* ``promotion_one_peak``, ``promotion_flat_best``, ``promotion_four_one_peak``
  - *Does a climb with halved steps reach it?* In part only. Lean has that there is one peak and one flat place (``promotion_flat_best``), and that a climb arrives from such a start where the likelihood has a limit at every end (``CountsEdges.climb_converges``), and not the two put together.
  - *Is the fit in hand it?* ``promotion_concave``, ``FirstPageCeiling.fit_gap``

- **PromotionTime of a Weibull** (Failures and right censored rows)

  - *Is there a best answer?* ``promotion_weibull_best``, ``promotion_weibull_none``, ``promotion_one_age``
  - *Is the fit in hand it?* ``promotion_weibull_bound_one``, ``promotion_weibull_bound_two``, ``promotion_weibull_ends``, ``promotion_weibull_chord``, ``promotion_weibull_cover``, ``promotion_weibull_edge_test``

- **Uniform** (Failures, with or without truncation)

  - *Is there a best answer?* ``failures_best``, ``failures_no_limit``, ``failures_one_age_none``
  - *Is the fit in hand it?* ``failures_best``

- **Uniform** (Any censoring, without truncation)

  - *Is there a best answer?* ``no_windows_one_best``, ``no_windows_censored_one_best``, ``no_windows_censored_none``, ``no_windows_many``, ``UniformAnyOneAge.one_age_no_limit``, ``one_age_none_single``
  - *How many peaks?* ``no_windows_concave``, ``no_windows_one_best``, ``no_windows_censored_one_best``
  - *Is the fit in hand it?* In part only. Lean has every ceiling that the search uses (``uniform_ceiling``, ``corner_ceiling_both``, ``uniform_below_tangent``), and not that the parts it looks at leave no Uniform out.

- **Uniform** (Any censoring, with truncation)

  - *Is there a best answer?* In part only. Lean has it (``best_iff_above_limits``, ``below_far_limit``, ``below_start_limit``, ``one_age_windows_none``, ``one_age_windows_many``) but for a failure at the end of its own window among other rows, and for ranges that one age explains, one of which begins and one ends there, where some unit has a window.
  - *Is the fit in hand it?* In part only. Lean has every ceiling that the search uses (``uniform_ceiling``, ``corner_ceiling_both``, ``uniform_below_tangent``), and not that the parts it looks at leave no Uniform out.

- **Weibull** (Failures and right censored rows, with left truncation, all weights alike)

  - *Is there a best answer?* ``best_iff_from_start``, ``best_iff_late``
  - *How many peaks?* ``one_top_followed``, ``top_is_best_followed``
  - *Is the fit in hand it?* ``late_lost_start``, ``late_lost_late``

- **Weibull** (Failures and right censored rows, with left truncation, weights that differ)

  - *Is there a best answer?* ``best_iff_from_start``, ``best_iff_late``
  - *How many peaks?* ``one_top_followed``, ``top_is_best_followed``

- **Weibull** (With truncation, other than above)

  - *Is there a best answer?* ``families_four_things``
  - *How many peaks?* ``many_peaks``
  - *Is the fit in hand it?* ``ceiling_over_strip``, ``ceiling_small_shapes``, ``ceiling_from_worse_rows``, ``ceiling_large_shapes``, ``walk_covers``
  - *Which data have none?* ``families_no_best_of_one_time``, ``no_upper_limit``, ``near_zero_never_there``, ``families_touch``, ``touch_best_iff``, ``no_best_of_flat``

- **Weibull, with solve=True** (With truncation, any censoring)

  - *How many peaks?* ``many_peaks``
  - *Is the fit in hand it?* ``weibull_solved``, ``weib_package_serves``, ``method_ends``, ``ceiling_over_strip``, ``ceiling_small_shapes``, ``ceiling_from_worse_rows``, ``ceiling_large_shapes``, ``walk_covers``

- **Gumbel, GumbelLEV** (With truncation, any censoring)

  - *Is there a best answer?* ``families_four_things``, ``four_things_at_ends``
  - *How many peaks?* ``many_peaks_line``, ``gumbel_top_is_best``
  - *Is the fit in hand it?* In part only. Lean has it for failures and units still running that entered late, and for a GumbelLEV that turned round (``gumbel_look_start``, ``gumbel_look_late``, ``lev_is_gumbel``), and for the method of ``solve=True`` (``line_right_and_ends``). For other rows it has the ceilings for a Weibull, which a Gumbel is on another scale of the ages, and not the other arguments.
  - *Which data have none?* ``families_no_best_of_one_time``, ``no_upper_limit``, ``near_zero_never_there``, ``families_touch``, ``touch_best_iff``, ``no_best_of_flat``, ``gumbel_exists_late``, ``lev_best_iff``, ``no_upper_limit_at_ends``

- **LogNormal, Normal** (With truncation, any censoring)

  - *Is there a best answer?* ``families_four_things``
  - *How many peaks?* ``many_peaks_line``, ``many_peaks_lognormal``, ``normal_windows_one``, ``normal_win_one_best``, ``lognormal_win_one_best``, ``late_normal_flat_is_best``, ``late_lognormal_flat_is_best``
  - *Is the fit in hand it?* In part only. Lean has it for failures at known ages in any windows (``normal_win_verified``, ``lognormal_win_verified``), and for failures and units still running that entered late (``late_normal_beside``, ``late_lognormal_beside``). For other rows it has the ceilings (``normal_ceiling_over_strip``, ``normal_ceiling_from_worse_rows``, ``normal_ceiling_small_spreads``, ``normal_ceiling_large_spreads``), and not that together they leave no spread out, nor the other arguments.
  - *Which data have none?* ``families_no_best_of_one_time``, ``no_upper_limit``, ``near_zero_never_there``, ``families_touch``, ``touch_best_iff``, ``no_best_of_flat``, ``TruncatedBestLate.late_best_iff``

- **LogLogistic, Logistic** (With truncation, any censoring)

  - *Is there a best answer?* ``families_four_things``
  - *How many peaks?* ``logistic_many_peaks``, ``strips_logistic``, ``strips_loglogistic``, ``LogisticEntry.logistic_flat_best``, ``loglogistic_flat_best``
  - *Is the fit in hand it?* In part only. Lean has every ceiling, and that they are enough on parts that leave no member out (``logisticPeaks_ceiling``), and not that the parts of a fit leave none out.
  - *Which data have none?* ``families_no_best_of_one_time``, ``no_upper_limit``, ``near_zero_never_there``, ``families_touch``, ``touch_best_iff``, ``no_best_of_flat``, ``logistic_best_iff_page``, ``loglogistic_best_iff_page``

- **Gompertz** (Failures and right censored rows, with left truncation, all weights alike)

  - *Is there a best answer?* ``gompertz_best_exists_iff``
  - *How many peaks?* ``gompertz_top_is_best``
  - *Is the fit in hand it?* ``gompertz_lost``

- **Gompertz** (Failures and right censored rows, with left truncation, weights that differ)

  - *Is there a best answer?* ``gompertz_best_exists_iff``
  - *How many peaks?* ``gompertz_top_is_best``

- **Gompertz** (With truncation, other than above)

  - *Is there a best answer?* ``gompertz_best_of_open_row``, ``gompertz_limits``
  - *How many peaks?* ``every_family_two_peaks``
  - *Is the fit in hand it?* In part only. Lean has it for the method of ``solve=True`` (``gomp_solved``), and the ceilings over a strip of shapes and for steep falls (``gompertz_ceiling_over_strip``, ``gompertz_ceiling_steep_down``, ``gompertz_is_weibull``), and not the other arguments.
  - *Which data have none?* ``gompertz_window_one_time``, ``gompertz_limits``

- **Gamma, Beta** (With truncation)

  - *Is there a best answer?* ``gamma_beta_four_things``
  - *How many peaks?* ``every_family_two_peaks``, ``gamma_beta_known_concave``
  - *Is the fit in hand it?* In part only. Lean has that ceilings on parts that leave no member out are enough (``ceilings_prove_other_fits``), and not that those the package writes down are.
  - *Which data have none?* ``gamma_beta_one_time``, ``gamma_beta_touch``

- **BirnbaumSaunders, InverseGaussian** (With truncation)

  - *How many peaks?* ``every_family_two_peaks``, ``TruncatedKnownOther.inverse_known``
  - *Is the fit in hand it?* In part only. Lean has that ceilings on parts that leave no member out are enough (``ceilings_prove_other_fits``), and not that those the package writes down are.
  - *Which data have none?* ``inverse_one_time``, ``inverse_touch``, ``saunders_window_one_time``, ``saunders_window_touch``

One sample, with an option
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - With a limited share (``lfp=True``): Normal, LogNormal
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/limited_share>`
     - One, *proven*: :doc:`Theorem 5 </proofs/limited_share>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: Exponential, Rayleigh
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/limited_share>`
     - One, *proven*: :doc:`Theorem 5 </proofs/limited_share>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: Weibull, LogLogistic, Logistic, Gumbel, GumbelLEV; and the Normal and LogNormal with units found failed or intervals
     - Any other censoring with a failure at a known age, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/limited_share>`
     - Open
     - Open
     - At the fit, *argued* (most data; the cover of the parameters by triangles can give up)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With a limited share: the same seven families
     - No failure at a known age, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/limited_share>`, :doc:`Theorem 2 </proofs/limited_share>`
     - Open
     - Open
     - At the fit, *argued* (data with an interval, where the cover of the parameters by triangles does not give up)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With a limited share: Exponential, Rayleigh, with units found failed or intervals
     - Any other with a failure at a known age, or an interval that starts after 0, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/limited_share>`
     - Open
     - Open
     - At the fit, *argued* (most data; the search over the scale can give up, more often with no failure at a known age)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With a limited share: Exponential, Rayleigh
     - Units found failed and units still running alone, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/limited_share>`
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With a limited share: Gamma, Beta
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 8 </proofs/limited_share>`
     - One, *proven*: :doc:`Theorem 5 </proofs/limited_share>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: InverseGaussian
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Open
     - One, *proven*: :doc:`Theorem 5 </proofs/limited_share>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: Gompertz; and the Gamma and Beta with units found failed or intervals
     - Any other mix with a failure at a known age, without windows
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 8 </proofs/limited_share>`
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``
   * - With a limited share: Gamma, Beta, Gompertz
     - No failure at a known age, without windows
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 8 </proofs/limited_share>`
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``
   * - With a limited share: any other family
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - With zeros (``zi=True``)
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (any family, on the data that it is settled on without zeros, but for a left censored row or an interval from 0; with those the Exponential and Rayleigh, and the Weibull, LogNormal and LogLogistic with an exact failure above 0)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With both
     - No left censored row and no interval from 0
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (the families of a limited share, on its data)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With an offset: Weibull, LogLogistic, LogNormal
     - Without windows, any censoring
     - Likelihood
     - None on some data, *argued*
     - No limit, *proven*: :doc:`Theorem 7a </proofs/offsets_mixtures>`, :doc:`Theorem 7 </proofs/offsets_mixtures>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/offsets_mixtures>`
     - Open
     - ``univariate/parametric/fitters/no_ceiling.py``, ``univariate/parametric/fitters/offset_verdict.py``, ``univariate/parametric/fitters/offset_profile.py``, ``univariate/parametric/fitters/offset_cells.py``, :doc:`Parametric Estimation`
   * - With an offset: Gamma
     - Without windows, any censoring
     - Likelihood
     - None on some data, *argued*
     - Open
     - No, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/offsets_mixtures>`
     - Open
     - ``univariate/parametric/fitters/no_ceiling.py``, ``univariate/parametric/fitters/offset_formula.py``
   * - With an offset: BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF
     - Without windows, any censoring
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/no_ceiling.py``, :doc:`Parametric Estimation`
   * - With an offset: Exponential, Rayleigh
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </proofs/offsets_mixtures>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/offsets_mixtures>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 2a </proofs/offsets_mixtures>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/offset_proof.py``
   * - With an offset: Gompertz
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </proofs/offsets_mixtures>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/offset_proof.py``
   * - With an offset: InverseGaussian
     - Failures
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 3 </proofs/offsets_mixtures>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/offsets_mixtures>`, :doc:`Theorem 4 </proofs/offsets_mixtures>` (more than three failures for each one at the first age)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/offset_formula.py``
   * - With the position or the spread ``fixed``: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - With a parameter ``fixed``: Gamma, Beta, Gompertz, InverseGaussian, without an offset
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/gamma_beta_gompertz>`
     - One, but for a shape of a Beta held below 1, the rate of a Gompertz and the mean of an InverseGaussian, *worked out, not checked by Lean*: :doc:`Theorem 7a </proofs/gamma_beta_gompertz>`
     - Open
     - At the fit, *argued* (all but a shape of a Beta held below 1 beside censored rows)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, ``univariate/parametric/fitters/gompertz_proof.py``, ``univariate/parametric/fitters/inverse_gaussian_proof.py``
   * - With a parameter ``fixed``: any other family, or with an offset too
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (without an offset, where the fixed value is a linear equation in the coordinates in which the log-likelihood is concave, as the shape of a Gamma is)
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - With a limited share, zeros or both, and truncation: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - With truncation, any censoring
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/truncated>`
     - Open
     - Open
     - At the fit; on request: zeros alone, where no unit is only found failed and no window from the start ends; a limited share alone, where every unit has a right truncation, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/normal_direct_any>`, :doc:`Theorem 7 </proofs/weibull_direct_late>` (zeros alone, and a limited share that comes out as 1, on data that the fit without the option is shown to be best on)
     - ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/windowed_check.py``
   * - MixtureModel
     - Any
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/no_ceiling.py``, ``univariate/parametric/_mixture_peak.py``, :doc:`Parametric Estimation`
   * - MixtureModel of an Exponential, Rayleigh, Geometric or Poisson
     - Any censoring (of a Poisson, failures alone)
     - Likelihood
     - Open
     - No limit, for the Exponential, the Rayleigh and the Geometric, *proven*: :doc:`Theorem 13 </proofs/offsets_mixtures>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 13 </proofs/offsets_mixtures>`
     - At the fit, *proven*: :doc:`Theorem 12 </proofs/offsets_mixtures>` (where no further component would make it more likely, and none can run to a rate of 0 or without end)
     - ``univariate/parametric/_mixture_proof.py``
   * - RoystonParmar
     - Any censoring
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (where the fitted spline rises everywhere; with ``df=1`` also failures and right censored rows with left truncation)
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`

*What the data need for a best answer to exist*

- **With a limited share (lfp=True): Normal, LogNormal** (Failures at known ages and units still running, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/limited_share>`) Failures at two different ages. The units still running have no say, as they may never fail.
  - *Just enough:* ``sp.LogNormal.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.LogNormal.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: Exponential, Rayleigh** (Failures at known ages and units still running, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/limited_share>`) One failure. The units still running have no say, as they may never fail.
  - *Just enough:* ``sp.Exponential.fit([5, 20], c=[0, 1], lfp=True)``
  - *Just short:* ``sp.Exponential.fit([5, 20], c=[1, 1], lfp=True)``

- **With a limited share: Weibull, LogLogistic, Logistic, Gumbel, GumbelLEV; and the Normal and LogNormal with units found failed or intervals** (Any other censoring with a failure at a known age, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/limited_share>`) No single failure time explains every unit that failed. Those still running have no say, as they may never fail.
  - *Just enough:* ``sp.Weibull.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Weibull.fit([5, 20], c=[0, 1], lfp=True)``, ``sp.Weibull.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: the same seven families** (No failure at a known age, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/limited_share>`, :doc:`Theorem 2 </proofs/limited_share>`) Some member of the family is at least as likely as the best law whose units all fail at one age or never. An interval that starts after the start of the support is enough for it, where no single failure time explains every unit that failed. SurPyval refuses the data where it can be shown beforehand that no law of any kind is more likely than that one, and else asks it of the fit, which can fall short of it and say "no finite maximum".
  - *There is none where:* (*proven*: :doc:`Theorem 9 </proofs/limited_share>`) No law of any kind, of the family or not, is more likely than the best one whose units all fail at one age or never, on data of three ages or more.
  - *Just enough:* ``sp.Weibull.fit([[1, 3], [4, 6], [20, 20]], c=[2, 2, 1], lfp=True)``
  - *Just short:* ``sp.Weibull.fit([[1, 3], [2, 6], [20, 20]], c=[2, 2, 1], lfp=True)``

- **With a limited share: Exponential, Rayleigh, with units found failed or intervals** (Any other with a failure at a known age, or an interval that starts after 0, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/limited_share>`) Nothing more: one such failure is enough.
  - *Just enough:* ``sp.Exponential.fit([[4, 5], [20, 20]], c=[2, 1], lfp=True)``
  - *Just short:* ``sp.Exponential.fit([[0, 5], [20, 20]], c=[2, 1], lfp=True)``

- **With a limited share: Exponential, Rayleigh** (Units found failed and units still running alone, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/limited_share>`) Some member is at least as likely as the same chance of failure at every age. There is one where the share found failed at the youngest age is below the share over all.
  - *There is none where:* (*proven*: :doc:`Theorem 4 </proofs/limited_share>`) At every age, the share found failed among the units looked at up to it is at least the share over all; at two ages or more.
  - *Just enough:* ``sp.Exponential.fit([5, 10], c=[1, -1], lfp=True)``
  - *Just short:* ``sp.Exponential.fit([5, 10], c=[-1, 1], lfp=True)``

- **With a limited share: Gamma, Beta** (Failures at known ages and units still running, without windows)

  - *Exactly when:* (*proven*: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 8 </proofs/limited_share>`) Failures at two different ages.
  - *Just enough:* ``sp.Gamma.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Gamma.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: InverseGaussian** (Failures at known ages and units still running, without windows)

  - *Still refused by a count:* all

- **With a limited share: Gompertz; and the Gamma and Beta with units found failed or intervals** (Any other mix with a failure at a known age, without windows)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 8 </proofs/limited_share>`) No single failure time explains every unit that failed.
  - *Just enough:* ``sp.Gompertz.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Gompertz.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: Gamma, Beta, Gompertz** (No failure at a known age, without windows)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 8 </proofs/limited_share>`) Some member of the family is at least as likely as the best law whose units all fail at one age or never. A fit at an ordinary peak below that law is kept, and says "local maximum". One at no such peak is refused where it can be shown that no law of any kind is more likely than that one, and else says "no finite maximum". (Not for a Beta where some unit is only known to have failed after an age.)
  - *There is none where:* (*argued*) No law of any kind, of the family or not, is more likely than the best one whose units all fail at one age or never, on data of three ages or more.
  - *Just enough:* ``sp.Gamma.fit([[1, 3], [4, 6], [20, 20]], c=[2, 2, 1], lfp=True)``
  - *Just short:* ``sp.Gamma.fit([[1, 3], [2, 6], [20, 20]], c=[2, 2, 1], lfp=True)``

- **With a limited share: any other family** (Any that they take)

  - *Still refused by a count:* all

- **With zeros (zi=True)** (Without windows, any censoring)

  - *Exactly when:* (*argued*) Where no row but the zeros can be a zero: the other rows are what they would have to be without zeros, and some unit that did not fail at 0 was seen from the start. Where a left censored row or an interval from 0 can be one too, for a Weibull, LogNormal or LogLogistic with an exact failure above 0: no single failure time explains the rows that cannot.
  - *Still refused by a count:* the discrete families, GeneralizedGamma, GeneralizedF, ExpoWeibull, Beta4 and Uniform; with a left censored row every family, but a Weibull, LogNormal or LogLogistic with an exact failure above 0
  - *Just enough:* ``sp.Weibull.fit([0, 4, 5], zi=True)``
  - *Just short:* ``sp.Weibull.fit([0, 5, 5], zi=True)``

- **With both** (No left censored row and no interval from 0)

  - *Exactly when:* (*argued*) The rows that are not zeros are what a limited share needs, and some unit that did not fail at 0 was seen from the start.
  - *Still refused by a count:* InverseGaussian, BirnbaumSaunders, Hypoexponential, GeneralizedGamma, GeneralizedF, ExpoWeibull, Beta4, Uniform and the discrete families
  - *Just enough:* ``sp.Weibull.fit([0, 4, 5, 20], c=[0, 0, 0, 1], lfp=True, zi=True)``
  - *Just short:* ``sp.Weibull.fit([0, 5, 20], c=[0, 0, 1], lfp=True, zi=True)``

- **With an offset: Weibull, LogLogistic, LogNormal** (Without windows, any censoring)

  - *There is none where:* (*proven*: :doc:`Theorem 5 </proofs/offsets_mixtures>`) The first failure is at a known age, and no unit is known to have failed by then. Where that is not so, nothing is known. For a peak: hold the offset at a value and fit the rest. There is a peak exactly where, at some offset before the first failure, that likelihood changes from rising to falling as the offset is moved later. That is exact, and worked out for the data: no simpler rule is known. For a Weibull, failures at 14.197, 15, 17, 18, 20, 21, 22, 25, 26 and 30 leave a peak, and with 14.198 for the first of them none. Data shown to leave none are refused, after a search that ended without a peak.
  - *Rounding:* the numbers that the fit's ceiling rests on are enclosed by interval arithmetic.
  - *Still refused by a count:* those whose peaks are not settled
  - *Just short:* ``sp.Weibull.fit([11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0], offset=True)``

- **With an offset: Gamma** (Without windows, any censoring)

  - *There is none where:* (*proven*: :doc:`Theorem 5 </proofs/offsets_mixtures>`) The first failure is at a known age, and no unit is known to have failed by then. Where that is not so, nothing is known. For a peak: hold the offset at a value and fit the rest. There is a peak exactly where, at some offset before the first failure, that likelihood changes from rising to falling as the offset is moved later. That is exact, and worked out for the data: no simpler rule is known. Failures that are shown to leave none are refused before the search.
  - *Rounding:* the numbers that the fit's ceiling rests on are enclosed by interval arithmetic.
  - *Still refused by a count:* those with units not seen to fail

- **With an offset: BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF** (Without windows, any censoring)

  - *There is none where:* (*argued*) The first failure is at a known age, and no unit is known to have failed by then. Where that is not so, nothing is known.
  - *Still refused by a count:* all

- **With an offset: Exponential, Rayleigh** (Failures and right censored rows)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </proofs/offsets_mixtures>`) Some unit lasted beyond the first failure.
  - *Just enough:* ``sp.Exponential.fit([4, 5], offset=True)``, ``sp.Rayleigh.fit([4, 5], offset=True)``
  - *Just short:* ``sp.Exponential.fit([5, 5], offset=True)``, ``sp.Rayleigh.fit([5, 5], offset=True)``

- **With an offset: Gompertz** (Failures and right censored rows)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </proofs/offsets_mixtures>`, :doc:`Theorem 6 </proofs/weibull_direct_late>`) Failures at two different ages.
  - *Just enough:* ``sp.Gompertz.fit([4, 5], offset=True)``
  - *Just short:* ``sp.Gompertz.fit([4, 5], c=[0, 1], offset=True)``

- **With an offset: InverseGaussian** (Failures)

  - *Enough:* (*proven*: :doc:`Theorem 3 </proofs/offsets_mixtures>`) More than three failures for each one at the first age, and ages that are skewed to the right.
  - *There is none where:* (*argued*) Fewer than three failures for each one at the first age: two in all, say. Or more than three, not skewed to the right, and no member, at any offset, as likely as the Normal of the same mean and variance.
  - *Rounding:* the numbers that the fit's ceiling rests on are enclosed by interval arithmetic.
  - *Just enough:* ``sp.InverseGaussian.fit([4, 5, 6, 9], offset=True)``
  - *Just short:* ``sp.InverseGaussian.fit([4, 5], offset=True)``

- **With the position or the spread fixed: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV** (Without windows, any censoring)

  - *Exactly when:* (*argued*) With the spread fixed: some unit is known to have failed, and some to have been running at some age. With the position fixed: a failure at the fixed value does not explain every row; and with no exact failure and no interval, the chance of failure rises with age about it: the sum of (y - m) / F over the units found failed is above that of (y - m) / (1 - F) over those still running, with y the log age (the age for the Normal, Logistic, Gumbel and GumbelLEV), m the fixed value on that scale and F the chance of failure by it. Units all looked at once, at the fixed value, have the same likelihood whatever the spread, so that every one is the best: they are refused.
  - *Just enough:* ``sp.Weibull.fit([5], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 7})``
  - *Just short:* ``sp.Weibull.fit([5, 8], c=[1, 1], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 5})``

- **With a parameter fixed: Gamma, Beta, Gompertz, InverseGaussian, without an offset** (Without windows, any censoring)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/gamma_beta_gompertz>`, :doc:`Theorem 6 </proofs/gamma_beta_gompertz>`) For the first three some unit is known to have failed, and some to have been running at some age. For an InverseGaussian some unit was running at some age, and: with its mean fixed, a failure at just that age does not explain every row; with lam fixed, the number of units that failed is above the sum of F / (1 - F) over those still running, F(x) = 2 Phi(-sqrt(lam / x)).
  - *Just enough:* ``sp.Gamma.fit([5], fixed={"alpha": 2})``, ``sp.InverseGaussian.fit([5, 8], c=[1, 1], fixed={"mu": 4})``
  - *Just short:* ``sp.Gamma.fit([5, 8], c=[1, 1], fixed={"alpha": 2})``, ``sp.InverseGaussian.fit([5, 8], c=[1, 1], fixed={"mu": 9})``

- **With a parameter fixed: any other family, or with an offset too** (Any that it takes)

  - *Still refused by a count:* all but the Gamma, Beta, Gompertz and InverseGaussian without an offset

- **With a limited share, zeros or both, and truncation: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull** (With truncation, any censoring)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/truncated>`) Take away the units still running without right truncation, for a limited share, and the zeros and the units found failed without left truncation, for zeros. The rows that are left need the four things that a fit without the option needs with truncation.
  - *Still refused by a count:* where those rows do not settle it, and with an ``offset`` or a parameter ``fixed``
  - *Just enough:* ``sp.Weibull.fit(X, tl=[0, 1, 1, 1, 1], lfp=True)``

- **MixtureModel** (Any)

  - *There is none where:* (*proven*: :doc:`Theorem 14 </proofs/offsets_mixtures>`) A component can shrink onto one failure at a known age. Those of an Exponential, a Rayleigh, a Hypoexponential and a discrete family cannot.
  - *Just short:* ``sp.MixtureModel.fit([1, 2, 3, 4, 6, 9, 20, 30, 33, 40], dist=sp.Weibull, m=2)``

- **MixtureModel of an Exponential, Rayleigh, Geometric or Poisson** (Any censoring (of a Poisson, failures alone))

  - *Rounding:* the numbers that the fit's ceiling rests on are enclosed by interval arithmetic.

- **RoystonParmar** (Any censoring)

  - *There is none where:* (*argued*) One failure time explains every row.
  - *Just short:* ``sp.RoystonParmar.fit([5, 5, 5])``, ``sp.RoystonParmar.fit([5, 6, 3], c=[0, -1, 1])``

*What Lean has checked*

- **With a limited share (lfp=True): Normal, LogNormal** (Failures at known ages and units still running, without windows)

  - *Is there a best answer?* ``limited_share_best_iff``
  - *How many peaks?* ``limited_share_only_peak``, ``limited_share_own_peak``
  - *Is the fit in hand it?* ``limited_share_gap``, ``FirstPageCeiling.fit_gap``

- **With a limited share: Exponential, Rayleigh** (Failures at known ages and units still running, without windows)

  - *Is there a best answer?* ``limited_share_one_exists``, ``limited_share_one_none``
  - *How many peaks?* ``limited_share_only_peak``, ``limited_share_own_peak``
  - *Is the fit in hand it?* ``limited_share_gap``, ``FirstPageCeiling.fit_gap``

- **With a limited share: Weibull, LogLogistic, Logistic, Gumbel, GumbelLEV; and the Normal and LogNormal with units found failed or intervals** (Any other censoring with a failure at a known age, without windows)

  - *Is there a best answer?* ``limited_share_best_iff``

- **With a limited share: the same seven families** (No failure at a known age, without windows)

  - *Is there a best answer?* ``limited_share_exists``, ``limited_share_step_iff``
  - *Which data have none?* ``limited_share_three``, ``limited_share_two``, ``limited_share_one``

- **With a limited share: Exponential, Rayleigh, with units found failed or intervals** (Any other with a failure at a known age, or an interval that starts after 0, without windows)

  - *Is there a best answer?* ``limited_share_one_exists``, ``limited_share_one_none``

- **With a limited share: Exponential, Rayleigh** (Units found failed and units still running alone, without windows)

  - *Is there a best answer?* ``limited_share_look_iff``, ``limited_share_look_young``
  - *Which data have none?* ``limited_share_look_falling``

- **With a limited share: Gamma, Beta** (Failures at known ages and units still running, without windows)

  - *Is there a best answer?* ``limited_share_gamma_best``, ``limited_share_beta_best``
  - *How many peaks?* ``limited_share_only_peak``, ``limited_share_own_peak``
  - *Is the fit in hand it?* ``limited_share_gap``, ``FirstPageCeiling.fit_gap``

- **With a limited share: InverseGaussian** (Failures at known ages and units still running, without windows)

  - *How many peaks?* ``limited_share_only_peak``, ``limited_share_own_peak``
  - *Is the fit in hand it?* ``limited_share_gap``, ``FirstPageCeiling.fit_gap``

- **With a limited share: Gompertz; and the Gamma and Beta with units found failed or intervals** (Any other mix with a failure at a known age, without windows)

  - *Is there a best answer?* In part only. Lean has it for the Gamma and the Beta (``limited_share_gamma_best``, ``limited_share_beta_best``), and not for the Gompertz.

- **With a limited share: Gamma, Beta, Gompertz** (No failure at a known age, without windows)

  - *Is there a best answer?* In part only. Lean has for a Gamma and a Beta that there is a best answer where some unit failed between two ages (``limited_share_gamma_best``, ``limited_share_beta_best``: both inside the support) and no one age explains every unit that failed. It has not this condition, which is exact, nor a Gompertz.

- **With an offset: Weibull, LogLogistic, LogNormal** (Without windows, any censoring)

  - *How many peaks?* ``weibull_offset_many_peaks``, ``loglogistic_offset_many_peaks``, ``lognormal_offset_many_peaks``
  - *Does a climb with halved steps reach it?* In part only. Lean has that there is no best answer to get to on such data (``offset_no_best_answer``).
  - *Which data have none?* ``offset_no_upper_limit``, ``offset_no_best_answer``

- **With an offset: Gamma** (Without windows, any censoring)

  - *Does a climb with halved steps reach it?* In part only. Lean has that there is no best answer to get to on such data (``offset_no_best_answer``).
  - *Which data have none?* ``offset_no_upper_limit``, ``offset_no_best_answer``

- **With an offset: Exponential, Rayleigh** (Failures and right censored rows)

  - *Is there a best answer?* ``exponential_offset_one_peak``, ``rayleigh_offset_one_peak``
  - *Is the fit in hand it?* ``exponential_edge_gap``, ``rayleigh_edge_gap``

- **With an offset: Gompertz** (Failures and right censored rows)

  - *Is there a best answer?* ``gompertz_offset_first``, ``gompertz_best_exists_iff``

- **With an offset: InverseGaussian** (Failures)

  - *Is there a best answer?* ``inverse_offset_best_iff``, ``inverse_offset_no_limit``
  - *Is the fit in hand it?* ``inverse_offset_profile``, ``inverse_offset_cell``, ``inverse_offset_gap``

- **With a limited share, zeros or both, and truncation: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull** (With truncation, any censoring)

  - *Is there a best answer?* In part only. Lean has it for all but the DiscreteWeibull (``shares_best``).
  - *Is the fit in hand it?* In part only. Lean has that zeros split off (``zeros_split``, ``zeros_best_iff``) and that a fit on failures in windows is the best (``normal_win_verified``), and not the other arguments.

- **MixtureModel** (Any)

  - *Which data have none?* ``mixture_no_upper_limit``, ``mixture_no_best``

- **MixtureModel of an Exponential, Rayleigh, Geometric or Poisson** (Any censoring (of a Poisson, failures alone))

  - *How many peaks?* ``exponential_mixture_many_peaks``, ``rayleigh_mixture_many_peaks``, ``geometric_mixture_many_peaks``
  - *Does a climb with halved steps reach it?* In part only. Lean has that there can be any number of peaks (``exponential_mixture_many_peaks``), and not that one of them is lower.
  - *Is the fit in hand it?* ``mixture_ceiling``, ``rate_mixture_ceiling``, ``best_mixture_exists``, ``rate_best_mixture_exists``

Parametric regression
---------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - ``WeibullPH``
     - Any censoring, with a failure at a known age or between two
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 2 </proofs/regressions>`
     - Yes, from any start, *proven*: :doc:`Theorem 4 </proofs/regressions>`, :doc:`Theorem 2 </proofs/weibull_direct_regressions>`
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/weibull_direct_regressions>`
     - ``univariate/regression/_direct_weibull.py``, ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``WeibullAFT``
     - Any censoring, with a failure at a known age or between two
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 1 </proofs/weibull_direct_regressions>`
     - Yes, from any start, *proven*: :doc:`Theorem 4 </proofs/regressions>`, :doc:`Theorem 2 </proofs/weibull_direct_regressions>`
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/weibull_direct_regressions>`
     - ``univariate/regression/_direct_weibull.py``, ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``WeibullPH``
     - Units found failed or still running only
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 3 </proofs/regressions>`
     - Yes, from any start better than every flat law, *proven*: :doc:`Theorem 4 </proofs/regressions>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/regression/_direct_weibull.py``, ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``WeibullAFT``
     - Units found failed or still running only
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 3 </proofs/regressions>`, :doc:`Theorem 2 </proofs/regressions>`
     - Yes, from any start better than every flat law, *proven*: :doc:`Theorem 4 </proofs/regressions>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/regression/_direct_weibull.py``, ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``ExponentialPH``, ``ExponentialAFT``, ``GumbelPH``, ``PH(Geometric)``
     - Any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`
     - Yes, from any start, or, with every unit looked at once, from one better than every flat law, *proven*: :doc:`Theorem 4 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/regression/_direct_weibull.py``, ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``ExponentialPH``, ``ExponentialAFT``, ``PH(Geometric)``
     - Failures and right censored rows with left truncation
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``WeibullPH``
     - Failures and right censored rows, with left truncation
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 11 </proofs/truncated_regressions>`
     - One, *proven*: :doc:`Theorem 10 </proofs/truncated_regressions>`
     - Yes, from any start that is better than the best law whose hazard is constant in the log age, *proven*: :doc:`Theorem 13 </proofs/truncated_regressions>`
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``WeibullAFT``, ``GumbelPH``
     - Failures and right censored rows, with left truncation
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 11 </proofs/truncated_regressions>`
     - One, *proven*: :doc:`Theorem 10 </proofs/truncated_regressions>`
     - Yes, from any start that is better than the best law whose hazard is constant in the log age (in the age, for a Gumbel), *proven*: :doc:`Theorem 13 </proofs/truncated_regressions>`
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``WeibullPH``
     - Left truncation only, with rows found failed or between two ages as well
     - Likelihood
     - Enough, *proven*: :doc:`Corollary 4 </proofs/truncated_regressions>`
     - Open
     - Open
     - On request: with up to three covariates, unless the work runs out, *proven*: :doc:`Theorem 4 </proofs/truncated_regressions>`, :doc:`Theorem 1 </proofs/truncated_regressions>`, :doc:`Theorem 2 </proofs/truncated_regressions>`
     - ``univariate/regression/_covering.py``, ``utils/windowed_maximum_proof.py``, ``utils/covering_proof.py``, ``utils/covering_laws.py``, :doc:`Parametric Estimation`
   * - ``WeibullAFT``, ``GumbelPH``
     - Left truncation only, with rows found failed or between two ages as well
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Corollary 4 </proofs/truncated_regressions>`, :doc:`Theorem 14 </proofs/truncated_regressions>`
     - Open
     - Open
     - On request: with up to three covariates, unless the work runs out, *proven*: :doc:`Theorem 4 </proofs/truncated_regressions>`, :doc:`Theorem 1 </proofs/truncated_regressions>`, :doc:`Theorem 2 </proofs/truncated_regressions>`
     - ``univariate/regression/_covering.py``, ``utils/windowed_maximum_proof.py``, ``utils/covering_proof.py``, ``utils/covering_laws.py``, :doc:`Parametric Estimation`
   * - ``AFT(LogLogistic)``, ``LogisticPO``, ``PO(LogLogistic)``
     - Any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </proofs/logistic_solved>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 1 </proofs/logistic_solved>`, :doc:`Theorem 2 </proofs/regressions>`
     - Yes, from any start, or, with every unit looked at once, from one better than every flat law, *proven*: :doc:`Theorem 4 </proofs/regressions>`, :doc:`Theorem 3 </proofs/logistic_solved>`
     - At the fit, *proven*: :doc:`Theorem 4 </proofs/logistic_solved>`
     - ``univariate/regression/_direct_logistic.py``, ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``LogNormalAFT``, ``PH(DiscreteWeibull)``
     - Any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`
     - Yes, from any start, or, with every unit looked at once, from one better than every flat law, *proven*: :doc:`Theorem 4 </proofs/regressions>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 2 </proofs/regressions>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/regression/_direct_logistic.py``, ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``WeibullPH``, ``WeibullAFT``, ``GumbelPH``, ``LogNormalAFT``, ``AFT(LogLogistic)``, ``LogisticPO``, and ``AcceleratedLife`` of the same laws with a life model that is a sum
     - With truncation, other than above
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 7 </proofs/truncated_regressions>`
     - More than one, the most not known, *proven*: :doc:`Theorem 12 </proofs/truncated_regressions>`
     - No, *argued*
     - On request: any censoring and truncation, with up to three covariates, unless the work runs out, *proven*: :doc:`Theorem 4 </proofs/truncated_regressions>`, :doc:`Theorem 1 </proofs/truncated_regressions>`, :doc:`Theorem 2 </proofs/truncated_regressions>`
     - ``univariate/regression/_covering.py``, ``utils/covering_proof.py``, ``utils/covering_laws.py``, :doc:`Parametric Estimation`
   * - ``ExponentialPH`` and ``ExponentialAFT``
     - With truncation, other than above
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 8 </proofs/truncated_regressions>`
     - More than one, the most not known, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/ph_one_curve>`
     - No, *argued*
     - At the fit; on request: any censoring and truncation, with up to three covariates, unless the work runs out, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/ph_one_curve>`, :doc:`Theorem 4 </proofs/ph_one_curve>`, :doc:`Theorem 6 </proofs/ph_one_curve>`, :doc:`Theorem 4 </proofs/truncated_regressions>` (where each failure in a window that ends is late in it, or enough other units with the same covariates were watched for long enough; or where the covariates only name groups, one for each coefficient and one more; and any censoring with left truncation alone)
     - ``univariate/regression/_along_a_coefficient.py``, ``univariate/regression/_every_peak.py``, ``univariate/regression/_covering.py``, ``utils/covering_proof.py``, ``utils/covering_laws.py``, :doc:`Parametric Estimation`
   * - ``PH(Rayleigh)`` and ``AFT(Rayleigh)``
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/ph_one_curve>`, :doc:`Theorem 4 </proofs/ph_one_curve>`, :doc:`Theorem 6 </proofs/ph_one_curve>`, :doc:`Theorem 9 </proofs/ph_one_curve>` (any censoring, with or without left truncation; with right truncation where each failure in a window that ends is late in it, or enough other units with the same covariates were watched for long enough; or where the covariates only name groups, one for each coefficient and one more)
     - ``univariate/regression/_along_a_coefficient.py``, ``univariate/regression/_every_peak.py``
   * - ``GammaAFT``
     - Any
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (any censoring, within a limit of work (some two thousand censored rows, and less where they say little of the shape, as a few inspections do), and with a coefficient or the shape ``fixed``)
     - ``univariate/regression/_fit_skeleton.py``, ``univariate/parametric/fitters/gamma_proof.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Weibull or an Exponential with a life model whose log life is a sum (all but ``Linear`` and ``GeneralLinear``), and of a Gumbel with one of those two
     - Any censoring; or failures and right censored rows with left truncation
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a LogNormal with a life model whose log life is a sum, and of a Normal with ``Linear`` or ``GeneralLinear``
     - Any censoring; or failures, truncated on either side
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Logistic with ``Linear`` or ``GeneralLinear``
     - Any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Gamma with a life model whose log life is a sum
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (any censoring, within a limit of work (some two thousand censored rows, and less where they say little of the shape, as a few inspections do), and with the shape ``fixed``)
     - ``univariate/regression/_fit_skeleton.py``, ``univariate/parametric/fitters/gamma_proof.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Weibull, Exponential or LogNormal with ``Linear``, or ``GeneralLinear`` of one stress
     - Any censoring but intervals, without windows
     - Likelihood
     - Enough, *proven*: :doc:`Theorem L4 </proofs/additive_distributional>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem L1 </proofs/additive_distributional>`, :doc:`Theorem L2 </proofs/additive_distributional>`, :doc:`Theorem L3 </proofs/additive_distributional>`
     - ``univariate/regression/accelerated_life/_linear_life.py``
   * - ``AcceleratedLife`` with any other life model
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (at as many different stresses as the life model has parameters, of a distribution and on data in the rows above)
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``RoystonParmar`` on any scale with covariates, ``RoystonParmarPH``, ``RoystonParmarPO``
     - Any censoring
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (where the fitted spline rises everywhere; on the hazard scale with ``df=1`` also failures and right censored rows with left truncation)
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``PH(Rayleigh)``, ``AFT(Rayleigh)``
     - Any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 6 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 6 </proofs/regressions>`
     - Yes, from any start, *proven*: :doc:`Theorem 6 </proofs/regressions>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/regression/_direct_logistic.py``, ``univariate/regression/_no_maximum.py``, ``univariate/parametric/fitters/concave.py``
   * - ``PH(Gompertz)``
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 7 </proofs/regressions>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 7 </proofs/regressions>`
     - Yes, *proven*: :doc:`Theorem 7 </proofs/regressions>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 7 </proofs/regressions>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/regression/_no_maximum.py``, ``univariate/parametric/fitters/concave.py``
   * - ``NormalAFT``, ``LogisticAFT``, ``GumbelAFT``, ``AFT(GumbelLEV)``
     - Any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 8 </proofs/regressions>`
     - One, for data that are fitted, with covariates that only name groups and a failure at a known age in each, *proven*: :doc:`Theorem 8 </proofs/regressions>`
     - Yes, from any start, on those data, *proven*: :doc:`Theorem 8 </proofs/regressions>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/regressions>`, :doc:`Theorem 8 </proofs/regressions>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (covariates that only name groups)
     - ``univariate/regression/_grouped_ages.py``
   * - ``WeibullPO``, ``LogNormalPO``, ``ExponentialPO``, ``NormalPO``, ``GumbelPO``, ``PO(Rayleigh)``, ``PO(GumbelLEV)``
     - Any censoring, with a failure at a known age
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 9 </proofs/regressions>`, :doc:`Theorem 10 </proofs/regressions>`
     - More than one, the most not known, for ``NormalPO`` and ``LogNormalPO``, where there can be two best answers; not known for the others, *proven*: :doc:`Theorem 16 </proofs/regressions>`
     - Open
     - On request: any censoring, with a failure at a known age: most fits, but for covariates far from 0 (coded 30 and 31, say), *worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/regressions>`, :doc:`Theorem 13 </proofs/regressions>`, :doc:`Theorem 14 </proofs/regressions>`
     - ``univariate/regression/_data_say.py``, ``univariate/regression/_baseline_cover.py``, ``univariate/regression/_no_maximum.py``
   * - ``LogNormalPH``, ``NormalPH``, ``LogisticPH``, ``PH(LogLogistic)``, ``PH(GumbelLEV)``
     - Any censoring, with a failure at a known age
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 10 </proofs/regressions>`, :doc:`Theorem 11 </proofs/regressions>`, :doc:`Theorem 12 </proofs/regressions>`
     - More than one, the most not known, for the LogNormal and LogLogistic baselines with ``sigma`` or ``beta`` held (``fixed``), on failures alone, too, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/ph_one_curve>`
     - No, *argued*
     - On request: any censoring, with a failure at a known age: most fits, but for covariates far from 0 (coded 30 and 31, say), *worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/regressions>`, :doc:`Theorem 13 </proofs/regressions>`, :doc:`Theorem 14 </proofs/regressions>`
     - ``univariate/regression/_data_say.py``, ``univariate/regression/_baseline_cover.py``, ``univariate/regression/_no_maximum.py``
   * - The other proportional hazards, accelerated failure time and proportional odds models
     - Any
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/regression/_no_maximum.py``
   * - ``PO(DiscreteWeibull)``
     - Any
     - Likelihood
     - None on some data, *argued*
     - More than one, the most not known, *proven*: :doc:`Theorem 31 </proofs/counts>`
     - No, *proven*: :doc:`Theorem 31 </proofs/counts>`
     - Open
     - :doc:`proofs/counts`, ``univariate/regression/_no_maximum.py``
   * - ``ExponentialAH``, ``AH(Rayleigh)``
     - Any censoring, with or without left truncation
     - Likelihood
     - Enough, *proven*: :doc:`Theorem A13 </proofs/additive_distributional>`
     - One, *proven*: :doc:`Theorem A12 </proofs/additive_distributional>`
     - Open
     - At the fit, *proven*: :doc:`Theorem A14 </proofs/additive_distributional>` (unless the baseline is estimated at 0)
     - ``univariate/regression/additive_hazards/_proof.py``, ``univariate/regression/additive_hazards/_exists.py``, :doc:`Parametric Estimation`
   * - ``ExponentialAH``
     - With right truncation
     - Likelihood
     - Enough, *proven*: :doc:`Theorem A16 </proofs/additive_distributional>`
     - One, where every row's hazard is above 0, *proven*: :doc:`Theorem A15 </proofs/additive_distributional>`
     - Open
     - At the fit, *proven*: :doc:`Theorem A15 </proofs/additive_distributional>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (where the rate and every row's hazard are above 0)
     - ``univariate/regression/additive_hazards/additive_hazards_fitter.py``, ``univariate/parametric/fitters/concave.py``
   * - ``AH(Rayleigh)``
     - With right truncation
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - The other parametric additive hazards models
     - Any
     - Likelihood
     - Enough, *proven*: :doc:`Theorem A3 </proofs/additive_distributional>`, :doc:`Theorem A4 </proofs/additive_distributional>`, :doc:`Theorem 5 </proofs/additive_weibull>`, :doc:`Theorem 10 </proofs/additive_weibull>`, :doc:`Theorem 15 </proofs/additive_weibull>`
     - Open
     - Open
     - Open
     - ``univariate/regression/additive_hazards/_ridge.py``, ``univariate/regression/additive_hazards/_earlier_ridge.py``, ``univariate/regression/additive_hazards/_exists.py``, ``univariate/regression/additive_hazards/_peak.py``, ``univariate/regression/additive_hazards/_shape_ceiling.py``
   * - ``Distributional`` regressions
     - Any
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem D1 </proofs/additive_distributional>`, :doc:`Theorem D2 </proofs/additive_distributional>`, :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`
     - Open
     - Open
     - At the fit, *argued* (with covariates on the parameter that sets the life and no other: any censoring, and for a Weibull, Exponential or Gumbel also failures and right censored rows with left truncation; for a Gamma any censoring, within a limit of work (some two thousand censored rows). With covariates that give each group a law, or a regression, of its own: as those. With one covariate on the spread or shape and at most 250 failures and units still running (1,000 failures for a Normal or LogNormal), or 60 where some were found failed by an age. By ``maximum_check()``: any number, and up to three covariates on the spread)
     - ``univariate/regression/distributional/_concave.py``, ``univariate/regression/distributional/_by_groups.py``, ``univariate/regression/distributional/_normal_spread.py``, ``univariate/regression/distributional/_spread_lines.py``, :doc:`Parametric Estimation`
   * - ``WeibullPromotionTimeCure``, and that of a LogNormal, Gamma or Exponential
     - Failures and right censored rows
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (with covariates on ``theta``; with left truncation too, but for the Weibull)
     - ``univariate/regression/distributional/_concave.py``, ``univariate/regression/distributional/_one_shape.py``, :doc:`Parametric Estimation`
   * - ``WeibullMixtureCure``, and that of a LogNormal, Gamma or Exponential
     - Failures and right censored rows
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (with covariates that only name groups)
     - ``univariate/regression/distributional/_concave.py``, ``univariate/regression/distributional/_one_shape.py``, :doc:`Mixture-Cure Regression`, :doc:`Parametric Estimation`
   * - ``LogLogisticMixtureCure``, ``LogLogisticPromotionTimeCure``
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``WeibullZeroInflated``, and that of a LogNormal, LogLogistic or Exponential
     - Any censoring that leaves it said which units failed at 0
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (with covariates on ``f0`` and the life)
     - ``univariate/regression/distributional/_concave.py``, :doc:`Parametric Estimation`
   * - ``GammaZeroInflated``
     - Any censoring that leaves it said which units failed at 0
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (with covariates on ``f0`` and the life, within a limit of work (some two thousand censored rows); without weights where the failures are fewer than the censored rows)
     - ``univariate/regression/distributional/_concave.py``, ``univariate/parametric/fitters/gamma_proof.py``
   * - ``BinomialRegression``, ``DiscreteTimeRegression``, with any link
     - Any that they take
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/trials_maximum.py``, :doc:`On-Demand Failure Regression`, :doc:`Discrete-Time Hazard Regression`
   * - Equivalent time scales of a Weibull, LogNormal or LogLogistic
     - A failure seen, any censoring; no late entry, no covariates
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/equivalence_ageing>`
     - More than one, the most not known, *proven*: :doc:`Theorem 4b </proofs/equivalence_ageing>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_equivalence_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scale of an Exponential
     - A failure seen, any censoring; no late entry, no covariates
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </proofs/equivalence_ageing>`
     - One, where a best answer exists, *proven*: :doc:`Theorem 4 </proofs/equivalence_ageing>`, :doc:`Theorem 4a </proofs/equivalence_ageing>`
     - Yes, from any start better than every fit to one of the clocks alone, where the best k is above 0 and two failures used the clocks at different rates, *proven*: :doc:`Theorem 10 </proofs/equivalence_ageing>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/equivalence_ageing>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_equivalence_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scale of an Exponential
     - Late entry, or no failure seen; no covariates
     - Likelihood
     - Open
     - One, where a best answer exists, *proven*: :doc:`Theorem 4 </proofs/equivalence_ageing>`, :doc:`Theorem 4a </proofs/equivalence_ageing>`
     - Yes, from any start better than every fit to one of the clocks alone, where the best k is above 0 and two failures used the clocks at different rates, *proven*: :doc:`Theorem 10 </proofs/equivalence_ageing>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/equivalence_ageing>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_equivalence_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scale of a Gamma
     - Failures alone, no late entry
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/equivalence_ageing>`
     - One, *proven*: :doc:`Theorem 5 </proofs/equivalence_ageing>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_equivalence_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scale of a Gamma
     - With units running, or found failed
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/_equivalence_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scales
     - Covariates, a failure seen, no late entry; of a Gamma, failures alone
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_equivalence_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scale of a Weibull, LogNormal or LogLogistic
     - No failure seen, and no late entry or covariates
     - Likelihood
     - None on some data, *proven*: :doc:`Proposition 1 </proofs/equivalence_ageing>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_equivalence_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scale of a Weibull
     - Late entry, failures and units running, no covariates
     - Likelihood
     - None on some data, *proven*: :doc:`Proposition 1 </proofs/equivalence_ageing>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 14 </proofs/equivalence_ageing>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_equivalence_proof.py``, ``univariate/_late_entry_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Equivalent time scale of a Weibull, LogNormal or LogLogistic
     - Late entry, but for the row above
     - Likelihood
     - None on some data, *proven*: :doc:`Proposition 1 </proofs/equivalence_ageing>`
     - Open
     - Open
     - Open
     - ``univariate/_equivalence_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Service ageing of a Weibull, LogNormal or LogLogistic, exponential rate
     - Any censoring, no late entry
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 7 </proofs/equivalence_ageing>`, :doc:`Theorem 8 </proofs/equivalence_ageing>`
     - More than one, the most not known, *argued*
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>` (nearly all; not some small samples with intervals, whose two ends come together as b falls; the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_service_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Service ageing of an Exponential, exponential rate
     - Failures and items running, late entry or not
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 6 </proofs/equivalence_ageing>`
     - One, *proven*: :doc:`Theorem 6 </proofs/equivalence_ageing>`
     - Yes, from any start, *proven*: :doc:`Theorem 10 </proofs/equivalence_ageing>`
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/equivalence_ageing>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>` (all without late entry; with it, where the rate changes by a factor of less than about 3,000 over the longest gap; the rounding is allowed for by an estimate, not a bound)
     - ``univariate/_service_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Service ageing of an Exponential, exponential rate
     - With items found failed or intervals, no late entry
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 7 </proofs/equivalence_ageing>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>` (nearly all, as above; the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_service_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Service ageing of a Gamma, exponential rate
     - With items running, or found failed
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/_service_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Service ageing of a Weibull, LogNormal, LogLogistic or Exponential, power rate with p held
     - Any censoring, no late entry
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 9 </proofs/equivalence_ageing>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_service_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Service ageing of a Weibull or Gamma, power rate with p held
     - Of a Gamma, failures alone; of a Weibull, failures and items running with late entry
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 11 </proofs/equivalence_ageing>`, :doc:`Theorem 12 </proofs/equivalence_ageing>`, :doc:`Theorem 13 </proofs/equivalence_ageing>`, :doc:`Theorem 14 </proofs/equivalence_ageing>` (the rounding of the ceilings is allowed for by an estimate, not a bound)
     - ``univariate/_service_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - Service ageing, power rate with both parameters free
     - Any
     - Likelihood
     - None on some data, *proven*: :doc:`Theorem 9 </proofs/equivalence_ageing>`
     - Open
     - Open
     - Open
     - ``univariate/_service_proof.py``, ``univariate/_profile_proof.py``, :doc:`proofs/equivalence_ageing`
   * - ``ExcessHazard``
     - Any
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem E3 </proofs/additive_distributional>`
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem E2 </proofs/additive_distributional>`, :doc:`Theorem E3 </proofs/additive_distributional>`, :doc:`Theorem E5 </proofs/additive_distributional>` (one interval and covariates that name groups; no covariates; at every event a population rate of 0, or of at least one over the time its unit was watched in that interval. By ``maximum_check()``: one covariate, any intervals)
     - ``univariate/relative/_excess_proof.py``

*What the data need for a best answer to exist*

- **WeibullPH** (Any censoring, with a failure at a known age or between two)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/regressions>`) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off, and failures whose ages the covariates explain exactly, such as one failure age in each group.
  - *Just enough:* ``sp.WeibullPH.fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.WeibullPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.WeibullPH.fit([4, 9], Z=[[0], [1]])``

- **WeibullAFT** (Any censoring, with a failure at a known age or between two)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/regressions>`) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off, and failures whose ages the covariates explain exactly, such as one failure age in each group.
  - *Just enough:* ``sp.WeibullAFT.fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.WeibullAFT.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.WeibullAFT.fit([4, 9], Z=[[0], [1]])``

- **WeibullPH** (Units found failed or still running only)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/regressions>`) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier; and the units found failed are older, for their covariates, than those still running: the likelihood has to rise from the best law in which the age does not matter.
  - *Just enough:* ``sp.WeibullPH.fit([4, 7, 9, 12, 15, 20], c=[1, -1, 1, -1, 1, -1], n=[5, 3, 3, 4, 2, 6], Z=[0, 0, 1, 1, 0, 1])``
  - *Just short:* ``sp.WeibullPH.fit([4, 7, 9, 12], c=[-1, 1, -1, 1], Z=[0, 0, 1, 1])``

- **WeibullAFT** (Units found failed or still running only)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/regressions>`) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier; and the units found failed are older, for their covariates, than those still running: the likelihood has to rise from the best law in which the age does not matter.
  - *Just enough:* ``sp.WeibullAFT.fit([4, 7, 9, 12, 15, 20], c=[1, -1, 1, -1, 1, -1], n=[5, 3, 3, 4, 2, 6], Z=[0, 0, 1, 1, 0, 1])``
  - *Just short:* ``sp.WeibullAFT.fit([4, 7, 9, 12], c=[-1, 1, -1, 1], Z=[0, 0, 1, 1])``

- **ExponentialPH, ExponentialAFT, GumbelPH, PH(Geometric)** (Any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`, :doc:`Theorem 6 </proofs/regressions>`) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off; and, but for an Exponential, failures whose ages the covariates explain exactly, such as one failure age in each group. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running.
  - *Just enough:* ``sp.GumbelPH.fit([4, 7, 9], Z=[[0], [0], [1]])``, ``sp.ExponentialPH.fit([4, 9], Z=[[0], [1]])``
  - *Just short:* ``sp.GumbelPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.GumbelPH.fit([4, 9], Z=[[0], [1]])``, ``sp.ExponentialPH.fit([4, 9], Z=[[0], [1]], c=[0, 1])``

- **ExponentialPH, ExponentialAFT, PH(Geometric)** (Failures and right censored rows with left truncation)

  - *Exactly when:* (*argued*) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: a group in which nobody failed is such a case, and its coefficient runs off.

- **WeibullPH** (Failures and right censored rows, with left truncation)

  - *Exactly when:* (*proven*: :doc:`Theorem 11 </proofs/truncated_regressions>`) Three things: the coefficients cannot be moved for ever in a direction that makes no row less likely and one likelier; no rule that gives each unit a log age linear in its covariates agrees with every row; and, with every unit entered late, the likelihood rises from the best law whose hazard is constant in the log age.
  - *Just enough:* ``sp.WeibullPH.fit([2, 3, 4], Z=[[0], [0], [1]], tl=[0, 1, 3])``
  - *Just short:* ``sp.WeibullPH.fit([2, 4], Z=[[0], [1]], tl=[0, 3])``, ``sp.WeibullPH.fit([2, 3, 4], Z=[[0], [0], [1]], c=[0, 0, 1], tl=[0, 1, 3])``

- **WeibullAFT, GumbelPH** (Failures and right censored rows, with left truncation)

  - *Exactly when:* (*proven*: :doc:`Theorem 11 </proofs/truncated_regressions>`) Three things: the coefficients cannot be moved for ever in a direction that makes no row less likely and one likelier; no rule that gives each unit a (log) age linear in its covariates agrees with every row; and, with every unit entered late, the likelihood rises from the best law whose hazard is constant in the log age (in the age, for a Gumbel).
  - *Just enough:* ``sp.WeibullAFT.fit([2, 3, 4], Z=[[0], [0], [1]], tl=[0, 1, 3])``
  - *Just short:* ``sp.WeibullAFT.fit([2, 4], Z=[[0], [1]], tl=[0, 3])``, ``sp.WeibullAFT.fit([2, 3, 4], Z=[[0], [0], [1]], c=[0, 0, 1], tl=[0, 1, 3])``

- **WeibullPH** (Left truncation only, with rows found failed or between two ages as well)

  - *Enough:* (*proven*: :doc:`Corollary 4 </proofs/truncated_regressions>`) Some unit that was watched from the start failed at a known age, and the covariates' effects can be told apart. Then there is a best answer exactly if no rule that gives each unit a (log) age linear in its covariates agrees with every row, and the coefficients cannot be moved for ever in a direction that makes no row less likely and one likelier. The other units can be of any kind and have come at any age.
  - *There is none where:* (*proven*: :doc:`Theorem 6 </proofs/truncated_regressions>`) One such rule agrees with every row, one of them a failure at a known age; or the coefficients can be moved for ever in such a direction.
  - *Beside* (*worked out, not checked by Lean*): Two units with the same covariates do as well as the one: one watched from the start and alive at some age, and one that failed (found failed is enough if it came late), with some failure at a known age.
  - *Just enough:* ``sp.WeibullPH.fit([2, 3, [4, 5]], c=[0, 0, 2], Z=[[0], [0], [1]], tl=[0, 1, 3])``
  - *Just short:* ``sp.WeibullPH.fit([2, 4, [3, 5]], c=[0, 0, 2], Z=[[0], [1], [1]], tl=[0, 3, 2])``, ``sp.WeibullPH.fit([2, 3, 4], c=[0, 0, -1], Z=[[0], [0], [1]], tl=[0, 1, 3])``

- **WeibullAFT, GumbelPH** (Left truncation only, with rows found failed or between two ages as well)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Corollary 4 </proofs/truncated_regressions>`, :doc:`Theorem 14 </proofs/truncated_regressions>`) Some unit that was watched from the start failed at a known age, and the covariates' effects can be told apart. Then there is a best answer exactly if no rule that gives each unit a (log) age linear in its covariates agrees with every row, and the coefficients cannot be moved for ever in a direction that makes no row less likely and one likelier. The other units can be of any kind and have come at any age. Two units with the same covariates do as well as the one: one watched from the start and alive at some age, and one that failed (found failed is enough if it came late), with some failure at a known age.
  - *There is none where:* (*proven*: :doc:`Theorem 6 </proofs/truncated_regressions>`) One such rule agrees with every row, one of them a failure at a known age; or the coefficients can be moved for ever in such a direction.
  - *Just enough:* ``sp.WeibullAFT.fit([2, 3, [4, 5]], c=[0, 0, 2], Z=[[0], [0], [1]], tl=[0, 1, 3])``
  - *Just short:* ``sp.WeibullAFT.fit([2, 4, [3, 5]], c=[0, 0, 2], Z=[[0], [1], [1]], tl=[0, 3, 2])``, ``sp.WeibullAFT.fit([2, 3, 4], c=[0, 0, -1], Z=[[0], [0], [1]], tl=[0, 1, 3])``

- **AFT(LogLogistic), LogisticPO, PO(LogLogistic)** (Any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </proofs/logistic_solved>`) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off, and failures whose ages the covariates explain exactly, such as one failure age in each group. Where every unit was looked at once, no such direction may be there for a shape below 0 either, and the best place among all shapes, 0 and below too, has to be at a shape above 0: older units have to have failed more often, for their covariates.
  - *Just enough:* ``sp.PO(sp.LogLogistic).fit([4, 7, 9], Z=[[0], [0], [1]])``, ``sp.LogisticPO.fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.PO(sp.LogLogistic).fit([7, 4], Z=[[0], [1]])``, ``sp.LogisticPO.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``

- **LogNormalAFT, PH(DiscreteWeibull)** (Any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/regressions>`, :doc:`Theorem 3 </proofs/regressions>`) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off, and failures whose ages the covariates explain exactly, such as one failure age in each group. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running.
  - *Just enough:* ``sp.LogNormalAFT.fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.LogNormalAFT.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.LogNormalAFT.fit([4, 9], Z=[[0], [1]])``

- **WeibullPH, WeibullAFT, GumbelPH, LogNormalAFT, AFT(LogLogistic), LogisticPO, and AcceleratedLife of the same laws with a life model that is a sum** (With truncation, other than above)

  - *Enough:* (*proven*: :doc:`Theorem 7 </proofs/truncated_regressions>`) Some units with no truncation failed at known ages (or between two), and are enough to tell the covariates' effects apart; and no rule that gives each unit a (log) age linear in its covariates agrees with every row. Weaker conditions are in the proof.
  - *There is none where:* (*proven*: :doc:`Theorem 6 </proofs/truncated_regressions>`) One such rule agrees with every row, one of them a failure at a known age; or the coefficients can be moved for ever in a direction that makes no row less likely and one likelier.
  - *Just enough:* ``sp.WeibullPH.fit([2, 3, 4, 5], Z=[[0], [0], [1], [1]], tr=[float('inf')] * 3 + [6])``
  - *Just short:* ``sp.WeibullPH.fit([2, 4, 4], Z=[[0], [1], [1]], tr=[float('inf')] * 2 + [6])``

- **ExponentialPH and ExponentialAFT** (With truncation, other than above)

  - *Enough:* (*proven*: :doc:`Theorem 8 </proofs/truncated_regressions>`) Some units with no truncation failed at known ages (or between two), and are enough to tell the covariates' effects apart. Weaker conditions are in the proof.
  - *There is none where:* (*proven*: :doc:`Theorem 6 </proofs/truncated_regressions>`, :doc:`Theorem 8 </proofs/truncated_regressions>`) The coefficients can be moved for ever in a direction that makes no row less likely and one likelier.

- **GammaAFT** (Any)

  - *There is none where:* (*argued*) There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.GammaAFT.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``

- **AcceleratedLife of a Weibull or an Exponential with a life model whose log life is a sum (all but Linear and GeneralLinear), and of a Gumbel with one of those two** (Any censoring; or failures and right censored rows with left truncation)

  - *Exactly when:* (*argued*) As for the regressions above, with the terms of the life model as the covariates. With one stress: failures at two stresses, and two different ages at one of them, are enough.
  - *Just enough:* ``sp.AcceleratedLife(sp.Weibull, sp.life_models.Power).fit([9, 7, 4], Z=[1, 1, 2])``
  - *Just short:* ``sp.AcceleratedLife(sp.Weibull, sp.life_models.Power).fit([9, 4], Z=[1, 2])``

- **AcceleratedLife of a LogNormal with a life model whose log life is a sum, and of a Normal with Linear or GeneralLinear** (Any censoring; or failures, truncated on either side)

  - *Exactly when:* (*argued*) As for the regressions above, with the terms of the life model as the covariates. With one stress: failures at two stresses, and two different ages at one of them, are enough.
  - *Just enough:* ``sp.AcceleratedLife(sp.LogNormal, sp.life_models.Power).fit([9, 7, 4], Z=[1, 1, 2])``
  - *Just short:* ``sp.AcceleratedLife(sp.LogNormal, sp.life_models.Power).fit([9, 4], Z=[1, 2])``

- **AcceleratedLife of a Logistic with Linear or GeneralLinear** (Any censoring)

  - *Exactly when:* (*argued*) As for the regressions above, with the terms of the life model as the covariates. With one stress: failures at two stresses, and two different ages at one of them, are enough.
  - *Just enough:* ``sp.AcceleratedLife(sp.Logistic, sp.life_models.Linear).fit([9, 7, 4], Z=[1, 1, 2])``
  - *Just short:* ``sp.AcceleratedLife(sp.Logistic, sp.life_models.Linear).fit([9, 4], Z=[1, 2])``

- **AcceleratedLife of a Weibull, Exponential or LogNormal with Linear, or GeneralLinear of one stress** (Any censoring but intervals, without windows)

  - *Enough:* (*proven*: :doc:`Theorem L4 </proofs/additive_distributional>`) At the lowest stress and at the highest, a unit that failed at a known age or was still running, and at a stress other than each one that failed or was found failed; and no straight line of life against stress through every failure: two failures at one stress at different ages, say. (An Exponential does not need the last.)
  - *Just enough:* ``sp.AcceleratedLife(sp.Weibull, sp.life_models.Linear).fit([9, 7, 4], Z=[1, 1, 2])``

- **RoystonParmar on any scale with covariates, RoystonParmarPH, RoystonParmarPO** (Any censoring)

  - *There is none where:* (*argued*) There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.RoystonParmarPH.fit([4, 7, 9, 11, 13], Z=[[0], [0], [0], [0], [1]], c=[0, 0, 0, 0, 1])``

- **PH(Rayleigh), AFT(Rayleigh)** (Any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 6 </proofs/regressions>`) No mix of a constant and the covariates is 0 at every failure at a known age, at most 0 at every unit still running and at least 0 at every one found failed, but one that is 0 at every row. (A unit that failed between two ages counts as running at the first and found failed by the second.) A group in which nobody failed breaks it.
  - *Just enough:* ``sp.PH(sp.Rayleigh).fit([7, 4], Z=[[0], [1]])``
  - *Just short:* ``sp.PH(sp.Rayleigh).fit([7, 4], Z=[[0], [1]], c=[0, 1])``

- **PH(Gompertz)** (Failures and right censored rows)

  - *Exactly when:* (*proven*: :doc:`Theorem 7 </proofs/regressions>`) No mix of a constant, the age (with a factor not below 0) and the covariates is 0 at every failure and at most 0 at every unit still running, but one that leaves the age out and is 0 at every row. One failure age in each group breaks it, and so does a group in which nobody failed.
  - *Just enough:* ``sp.PH(sp.Gompertz).fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.PH(sp.Gompertz).fit([7, 4], Z=[[0], [1]])``

- **NormalAFT, LogisticAFT, GumbelAFT, AFT(GumbelLEV)** (Any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 8 </proofs/regressions>`) With covariates that only name groups, and a failure at a known age in each: the rows are not all explained by one age in each group, these ages all above 0 or all below it; and no group is explained by the age 0. (An age explains a group if every failure is at it, nobody ran beyond it and nobody was found failed before it.) With a covariate that is a measurement nothing is known.
  - *Just enough:* ``sp.NormalAFT.fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.NormalAFT.fit([7, 4], Z=[[0], [1]])``

- **WeibullPO, LogNormalPO, ExponentialPO, NormalPO, GumbelPO, PO(Rayleigh), PO(GumbelLEV)** (Any censoring, with a failure at a known age)

  - *Enough:* (*proven*: :doc:`Theorem 9 </proofs/regressions>`, :doc:`Theorem 10 </proofs/regressions>`) Two different ages, no covariate that is a mix of a constant and the others, and no way out: no function of the age that never falls, together with a mix of the covariates, is 0 at every failure at a known age, at most 0 at every unit still running and at least 0 at every one found failed. (A unit that failed between two ages is both; one still running before anything failed is left out, and so is one found failed after all else.) A failure among the units with every covariate at 0, and ages of the groups that overlap, go far towards it.
  - *There is none where:* (*argued*) The function of the age is a constant or 0: the covariates alone separate the units.
  - *Just enough:* ``sp.LogNormalPO.fit([4, 7, 9], Z=[[0], [1], [0]])``
  - *Just short:* ``sp.LogNormalPO.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``

- **LogNormalPH, NormalPH, LogisticPH, PH(LogLogistic), PH(GumbelLEV)** (Any censoring, with a failure at a known age)

  - *Enough:* (*proven*: :doc:`Theorem 10 </proofs/regressions>`, :doc:`Theorem 11 </proofs/regressions>`, :doc:`Theorem 12 </proofs/regressions>`) What the odds models above need, and that the units which failed at the first age are not set apart by their covariates. In numbers, for every ``e`` below 1: add ``e`` to a mix of the covariates at the first age at which a unit failed or was found failed, and 1 at every later one, the mix chosen so that no failure and no unit still running is above 0. The least that the sum over the failures, and over the units found failed that are below 0, of how far they are below 0 can be, times 2 for a Normal or LogNormal baseline and 1 for the others, is more than the smaller of 1 and ``1 - e`` times the number of failures at the first age. Less for some ``e`` means no upper limit.
  - *There is none where:* (*argued*) That sum is less than the number of failures at the first age: the likelihood then has no upper limit, as the baseline tightens about that age. Or the covariates alone separate the units.
  - *Just enough:* ``sp.LogNormalPH.fit([4, 7, 9], Z=[[0], [1], [0]])``
  - *Just short:* ``sp.LogNormalPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.LogisticPH.fit([1, 5, 6, 7, 8], Z=[[0], [1], [1.1], [1], [1.1]])``

- **The other proportional hazards, accelerated failure time and proportional odds models** (Any)

  - *There is none where:* (*argued*) There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.GammaPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``

- **PO(DiscreteWeibull)** (Any)

  - *There is none where:* (*argued*) There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.

- **ExponentialAH, AH(Rayleigh)** (Any censoring, with or without left truncation)

  - *Enough:* (*proven*: :doc:`Theorem A13 </proofs/additive_distributional>`) Every unit was seen alive for a time (none was found failed at its first look), and among units whose covariates are all 0 (or cancel, taken together with weights) one failed or was found failed. For a Rayleigh also: some unit entered late, or no coefficients cancel the baseline's cumulative hazard at every unit's last age, that is, no weighted sum of the covariates is the age itself for every unit.
  - *There is none where:* (*proven*: :doc:`Theorem A12 </proofs/additive_distributional>`) Some change of the hazards, made for ever, costs no unit anything while it was known to be alive, and makes a failure likelier: the hazard of a group in which every unit was found failed at its first look can rise for ever.
  - *Just enough:* ``sp.ExponentialAH.fit([4, 7], Z=[[0], [1]])``, ``sp.AH(sp.Rayleigh).fit([4, 7], Z=[[0], [1]])``
  - *Just short:* ``sp.ExponentialAH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, -1])``

- **ExponentialAH** (With right truncation)

  - *Enough:* (*proven*: :doc:`Theorem A16 </proofs/additive_distributional>`) The covariates name groups, one of them with covariates of 0, and in every group: some unit was seen alive for a time, and either a unit whose window does not end failed or was found failed, or the failures came early. That is, the middle of each unit's window less the middle of what is known of its failure (its age; between two looks; from its last age to the end of its window) adds up to more than 0, where a unit still running in a window that does not end counts as minus the time it was watched. (Units about which nothing more is known than that they failed within their window are left out.)
  - *There is none where:* (*proven*: :doc:`Theorem A16 </proofs/additive_distributional>`) There is none with every hazard above 0 where the covariates name groups and one of the groups falls short of that. (The highest point can then be at a hazard of 0 in that group, as where all its units are still running.)
  - *Just enough:* ``sp.ExponentialAH.fit([4, 5, 3, 6], Z=[[0], [0], [1], [1]], tr=10)``
  - *Just short:* ``sp.ExponentialAH.fit([4, 5, 9], Z=[[0], [0], [1]], c=[0, 0, -1], tr=10)``

- **The other parametric additive hazards models** (Any)

  - *Enough:* (*proven*: :doc:`Theorem A3 </proofs/additive_distributional>`, :doc:`Theorem A4 </proofs/additive_distributional>`, :doc:`Theorem 5 </proofs/additive_weibull>`, :doc:`Theorem 10 </proofs/additive_weibull>`, :doc:`Theorem 15 </proofs/additive_weibull>`) With a Weibull, LogNormal, LogLogistic, Gumbel, Normal, Logistic or Gamma baseline, for failures at known times and units still running, watched from the start: among units whose covariates are all 0 (or cancel, taken together with weights), one failed, and at a later age another failed or was still running. For a Weibull or Gumbel baseline, either such a unit was also seen as late as the last failure of all; or two of them failed at different ages, each other unit has one covariate that is not 0, above 0, and those with the same one were not all last seen at one age. For a Weibull that late unit's covariates can cancel with those of units of any age, and that is enough for a Gompertz too. With a Weibull or a Gompertz baseline units can have entered late. Then this is enough: a unit seen as late as the last failure is among units whose covariates cancel, and so is a failure, among units that were all last seen before that one. But a Weibull where every unit entered late has one, on such data, where some shape, scale and coefficients are as high as the limit at a shape of 0.
  - *There is none where:* (*proven*: :doc:`Theorem A1 </proofs/additive_distributional>`, :doc:`Theorem A2 </proofs/additive_distributional>`, :doc:`Theorem A11 </proofs/additive_distributional>`) No unit is known to be alive after the last exact failure (or the coefficients can cancel the baseline there for those that are, seen before 2.718 times that age for a LogLogistic and before 7.389 times it for a LogNormal), and some coefficients add a hazard above 0 at every failure before it and one not below 0 at every other age seen, and give no unit a cumulative hazard below 0. Or, with a Weibull, Gumbel or Gompertz baseline, of failures and units still running watched from the start, the coefficients can cancel the baseline at every age after some earlier one, and what the failures after it gain as the baseline gathers there is no less than what those before it lose.
  - *Just enough:* ``sp.LogNormalAH.fit([4, 5, 5, 8], Z=[[0], [0], [1], [1]])``, ``sp.WeibullAH.fit([4, 7, 9, 12, 5, 8, 11, 15], Z=[[0]] * 4 + [[1]] * 4)``
  - *Just short:* ``sp.WeibullAH.fit([4, 5, 6, 9], Z=[[1], [1], [1], [0]])``, ``sp.WeibullAH.fit([4, 5, 20, 20, 20], Z=[[0], [0], [1], [1], [1]])``

- **Distributional regressions** (Any)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem D1 </proofs/additive_distributional>`, :doc:`Theorem D2 </proofs/additive_distributional>`, :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`) Where the covariates give each group of units a law of its own: what that law needs, in every group (two failures at different ages, or a failure and a unit still running later). With covariates on the spread that do not split the units so, for all but the Gamma and for units watched from the start, none seen to fail only between two ages: on each side of the middle of each covariate of the spread, and of each mix of them, the failures are on no one line (or plane) in the covariates of the life.
  - *There is none where:* (*argued*) The covariates give each group a law of its own, and in some group one age explains every row; or, with one covariate on both parameters, some line goes through all the failures on one side of a value of it, and those are further from it, added up, than the failures on the other.
  - *Just enough:* ``sp.WeibullDistributional.fit([4, 7, 5, 6], Z=[[0], [0], [1], [1]])``
  - *Just short:* ``sp.WeibullDistributional.fit([4, 7, 5, 5], Z=[[0], [0], [1], [1]])``

- **WeibullPromotionTimeCure, and that of a LogNormal, Gamma or Exponential** (Failures and right censored rows)

  - *There is none where:* (*argued*) The covariates explain every failure age exactly, so that one failure age in each group is enough for it; or no unit was still running; or the units still running were not followed for long enough to show that some never fail (where the log-likelihood is concave).

- **WeibullMixtureCure, and that of a LogNormal, Gamma or Exponential** (Failures and right censored rows)

  - *There is none where:* (*argued*) The covariates explain every failure age exactly, so that one failure age in each group is enough for it. With covariates on the share also where no unit was still running, or the units still running in a group were not followed for long enough to show that some never fail (where the log-likelihood is concave). Without them such data are best fitted by ``lfp_p`` = 1, which is a value of it: that fit is given.
  - *Just short:* ``sp.WeibullMixtureCure.fit([4, 5, 9], Z=[[0], [0], [0]])``

- **BinomialRegression, DiscreteTimeRegression, with any link** (Any that they take)

  - *Exactly when:* (*argued*) No combination of the coefficients separates the outcomes: none makes every outcome seen at least as likely, against each other one possible on its row, and one of them likelier.
  - *Just enough:* ``sp.BinomialRegression.fit([0, 1, 0, 1], [1] * 4, Z=[1, 2, 3, 4])``, ``sp.DiscreteTimeRegression.fit([1, 2, 3, 3], Z=[[1], [0], [1], [0]], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.BinomialRegression.fit([0, 0, 1, 1], [1] * 4, Z=[1, 2, 3, 4])``, ``sp.DiscreteTimeRegression.fit([1, 2, 3, 3], Z=[[1], [1], [0], [0]], c=[0, 0, 1, 1])``

- **Equivalent time scales of a Weibull, LogNormal or LogLogistic** (A failure seen, any censoring; no late entry, no covariates)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/equivalence_ageing>`) Each unit's combined age is x1 + k x2. (1) No k from 0 up, nor the second clock alone, gives every failure one combined age that every other unit allows (one still running is not past it, one found failed is not short of it). Two failures that differ have one combined age at one k at most, (h1 - h2) / (s2 - s1), so it is soon seen; and it takes more than one failure, or a unit still running past every k at which the one failure could be alone. (2) Some k does at least as well as a fit to the second clock alone, which is k at infinity. That is so without looking where some failure, but not every one, has a reading of 0 on the second clock. (3) Not every failure seen has a reading of 0 on one of the clocks, unless some unit running, or an interval's start, has one above 0 there. Units that all use the two clocks at one rate are refused before that: k then moves nothing.
  - *Just enough:* ``sp.WeibullEquivalence.fit([10, 4], [3, 1])``, ``sp.WeibullEquivalence.fit([10, 4, 2], [1, 3, 5], c=[0, 0, 1])``, ``sp.WeibullEquivalence.fit([10, 14], [1, 3], c=[0, 1])``
  - *Just short:* ``sp.WeibullEquivalence.fit([10, 4], [1, 3])``, ``sp.WeibullEquivalence.fit([10, 4, 1], [1, 3, 4], c=[0, 0, 1])``, ``sp.WeibullEquivalence.fit([10, 14, 11], [5, 5, 5])``, ``sp.WeibullEquivalence.fit([10, 14, 11, 20], [0, 0, 0, 3], c=[0, 0, 0, -1])``

- **Equivalent time scale of an Exponential** (A failure seen, any censoring; no late entry, no covariates)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </proofs/equivalence_ageing>`) Conditions (2) and (3) of the row above: some k does at least as well as the second clock alone, and not every failure seen has a reading of 0 on one of the clocks, unless a unit running has one above 0 there. An Exponential cannot close on one age, so one failure will do. Where every failure used the clocks in one proportion, and so did all units together, every k does equally well, and the data are refused for that.
  - *Just enough:* ``sp.ExponentialEquivalence.fit([10, 4], [1, 3], c=[0, 1])``
  - *Just short:* ``sp.ExponentialEquivalence.fit([10, 14, 11, 20], [0, 0, 0, 3], c=[0, 0, 0, -1])``

- **Equivalent time scale of a Gamma** (Failures alone, no late entry)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/equivalence_ageing>`) As for a Weibull.
  - *Just enough:* ``sp.GammaEquivalence.fit([10, 4], [3, 1])``
  - *Just short:* ``sp.GammaEquivalence.fit([10, 4], [1, 3])``

- **Equivalent time scale of a Gamma** (With units running, or found failed)

  - *There is none where:* (*argued*) Some k gives every failure one combined age that every other unit allows, or condition (3) of the Weibull's fails.

- **Equivalent time scales** (Covariates, a failure seen, no late entry; of a Gamma, failures alone)

  - *There is none where:* (*argued*) As in the rows above, within units of the same covariates where these name groups.

- **Equivalent time scale of a Weibull, LogNormal or LogLogistic** (No failure seen, and no late entry or covariates)

  - *There is none where:* (*proven*: :doc:`Proposition 1 </proofs/equivalence_ageing>`) Some k gives one combined age inside the range of every unit, at no end of it.

- **Equivalent time scale of a Weibull** (Late entry, failures and units running, no covariates)

  - *There is none where:* (*proven*: :doc:`Proposition 1 </proofs/equivalence_ageing>`) Some k gives every failure one combined age that every other unit allows.

- **Equivalent time scale of a Weibull, LogNormal or LogLogistic** (Late entry, but for the row above)

  - *There is none where:* (*proven*: :doc:`Proposition 1 </proofs/equivalence_ageing>`) Some k gives every failure one combined age that every other unit allows.

- **Service ageing of a Weibull, LogNormal or LogLogistic, exponential rate** (Any censoring, no late entry)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 7 </proofs/equivalence_ageing>`, :doc:`Theorem 8 </proofs/equivalence_ageing>`) With a failure seen: some failure came sooner after a service than the longest time that its item had gone without one; two failed items differ in that longest time; two differ in their number of services; and no rate puts every failure at one effective age that every other item allows.
  - *There is none where:* (*argued*) Some rate puts every failure at one effective age, with every other item consistent with a failure there; or, of failures and items running, every failure is at the longest time since a service of any item; or, of failures alone, their effective ages draw together fast enough as b goes to plus or minus infinity (Theorem 8 of docs/proofs/equivalence_ageing.rst): the gaps (3, 10) and (10, 1), say.

- **Service ageing of an Exponential, exponential rate** (Failures and items running, late entry or not)

  - *Exactly when:* (*proven*: :doc:`Theorem 6 </proofs/equivalence_ageing>`) A failure that came sooner after a service than the longest time since one (or since it was new) at which some item was watched.

- **Service ageing of an Exponential, exponential rate** (With items found failed or intervals, no late entry)

  - *Enough:* (*proven*: :doc:`Theorem 7 </proofs/equivalence_ageing>`) A failure seen, one that came sooner after a service than the longest time that its item had gone without one.
  - *There is none where:* (*argued*) Of failures and items running: every failure is at the longest time since a service of any item.

- **Service ageing of a Gamma, exponential rate** (With items running, or found failed)

  - *There is none where:* (*argued*) As for a Weibull.

- **Service ageing of a Weibull, LogNormal, LogLogistic or Exponential, power rate with p held** (Any censoring, no late entry)

  - *Exactly when:* (*proven*: :doc:`Theorem 9 </proofs/equivalence_ageing>`) With a failure seen: no theta, 0 and infinity among them, puts every failure at one effective age that every other item allows (not asked of an Exponential); and some theta does at least as well as theta at 0, a rate that is all rise.

- **Service ageing, power rate with both parameters free** (Any)

  - *There is none where:* (*proven*: :doc:`Theorem 9 </proofs/equivalence_ageing>`) Some failure is at the longest time since a service of any item.

- **ExcessHazard** (Any)

  - *Exactly when:* (*proven*: :doc:`Theorem E3 </proofs/additive_distributional>`) With one interval and covariates that name groups: for each group, add one over the population's rate at each event, and compare with the group's time watched. Either every group's sum is the larger, or none's is (the excess hazard is then 0). Without covariates that vary, nothing is needed.
  - *There is none where:* (*proven*: :doc:`Theorem E4 </proofs/additive_distributional>`) The covariates separate the groups with more events, in that sense, than the population's rates explain from the others.

*What Lean has checked*

- **WeibullPH** (Any censoring, with a failure at a known age or between two)

  - *Is there a best answer?* ``ph_best_iff_no_windows``
  - *How many peaks?* ``ph_one_top_no_windows``, ``ph_top_is_best_no_windows``
  - *Does a climb with halved steps reach it?* ``model_climb``
  - *Is the fit in hand it?* ``weibull_regression_look``

- **WeibullAFT** (Any censoring, with a failure at a known age or between two)

  - *Is there a best answer?* ``model_best_iff``
  - *How many peaks?* ``model_flat_best``
  - *Does a climb with halved steps reach it?* ``model_climb``
  - *Is the fit in hand it?* ``weibull_aft_look``

- **WeibullPH** (Units found failed or still running only)

  - *Is there a best answer?* ``ph_best_iff_only_censored``
  - *How many peaks?* ``ph_one_top_no_windows``, ``ph_top_is_best_no_windows``
  - *Does a climb with halved steps reach it?* ``model_climb``
  - *Is the fit in hand it?* ``regression_ceiling``, ``RegressionsBest.line_concave``, ``FirstPageCeiling.fit_gap``

- **WeibullAFT** (Units found failed or still running only)

  - *Is there a best answer?* ``model_best_iff_looked``
  - *How many peaks?* ``model_flat_best``
  - *Does a climb with halved steps reach it?* ``model_climb``
  - *Is the fit in hand it?* ``regression_ceiling``, ``RegressionsBest.line_concave``, ``FirstPageCeiling.fit_gap``

- **ExponentialPH, ExponentialAFT, GumbelPH, PH(Geometric)** (Any censoring)

  - *Is there a best answer?* ``model_best_iff``, ``model_best_iff_looked``, ``held_model_best_iff``
  - *How many peaks?* ``model_flat_best``, ``held_strictConcave``, ``held_model_climb``
  - *Does a climb with halved steps reach it?* ``model_climb``, ``held_model_climb``
  - *Is the fit in hand it?* ``regression_ceiling``, ``RegressionsBest.line_concave``, ``held_strictConcave``, ``FirstPageCeiling.fit_gap``

- **WeibullPH** (Failures and right censored rows, with left truncation)

  - *Is there a best answer?* ``ph_best_iff_from_start``, ``ph_best_iff_late``
  - *How many peaks?* ``ph_one_top_followed``, ``ph_top_is_best_followed``
  - *Does a climb with halved steps reach it?* ``climb_to_best_of_three``, ``late_climb_arrives``

- **WeibullAFT, GumbelPH** (Failures and right censored rows, with left truncation)

  - *Is there a best answer?* ``TruncatedRegressionsLateBest.late_best_iff``
  - *How many peaks?* ``one_peak_followed``
  - *Does a climb with halved steps reach it?* ``climb_to_best_of_three``, ``late_climb_arrives``

- **WeibullPH** (Left truncation only, with rows found failed or between two ages as well)

  - *Is there a best answer?* ``ph_best_iff_one_from_start``
  - *Is the fit in hand it?* ``verified_gap``, ``verified_gap_any``, ``verified_exists``, ``verified_exists_any``, ``small_likelihood_ceiling``, ``cells_cover``, ``cut_points``
  - *Which data have none?* ``none_if_rule_windows``, ``no_top_if_separated``

- **WeibullAFT, GumbelPH** (Left truncation only, with rows found failed or between two ages as well)

  - *Is there a best answer?* In part only. Lean has it for a ``WeibullPH`` (``ph_best_iff_one_from_start``, ``ph_best_of_no_way``). That the two others are the same model in other words is on paper.
  - *Is the fit in hand it?* ``verified_gap``, ``verified_gap_any``, ``verified_exists``, ``verified_exists_any``, ``small_likelihood_ceiling``, ``cells_cover``, ``cut_points``
  - *Which data have none?* ``no_limit_if_rule``, ``none_if_rule_with_room``, ``rises_along``, ``none_if_one_way``

- **AFT(LogLogistic), LogisticPO, PO(LogLogistic)** (Any censoring)

  - *Is there a best answer?* ``LogisticSolved.logistic_best_iff``, ``logistic_best_iff_looked``, ``isLoglogisBest_iff``, ``loglogistic_best_iff_dir``, ``loglogisticAFT_lik_eq``, ``logisticPO_exists_iff``, ``logisticPO_exists_iff_looked``, ``loglogisticPO_exists_iff``, ``loglogisticPO_exists_iff_looked``
  - *How many peaks?* ``model_flat_best``
  - *Does a climb with halved steps reach it?* ``model_climb``
  - *Is the fit in hand it?* ``loglogistic_verified``, ``loglogisticAFT_lik_eq``, ``logisticPO_verified``, ``loglogisticPO_verified``

- **LogNormalAFT, PH(DiscreteWeibull)** (Any censoring)

  - *Is there a best answer?* ``model_best_iff``, ``model_best_iff_looked``
  - *How many peaks?* ``model_flat_best``
  - *Does a climb with halved steps reach it?* ``model_climb``
  - *Is the fit in hand it?* ``regression_ceiling``, ``RegressionsBest.line_concave``, ``FirstPageCeiling.fit_gap``

- **WeibullPH, WeibullAFT, GumbelPH, LogNormalAFT, AFT(LogLogistic), LogisticPO, and AcceleratedLife of the same laws with a life model that is a sum** (With truncation, other than above)

  - *Is there a best answer?* ``best_of_three``
  - *How many peaks?* ``more_peaks_three_laws``
  - *Is the fit in hand it?* ``verified_gap``, ``verified_gap_any``, ``verified_exists``, ``verified_exists_any``, ``small_likelihood_ceiling``, ``cells_cover``, ``cut_points``, ``likelihood_ceiling``, ``normal_likelihood_ceiling``
  - *Which data have none?* ``no_limit_if_rule``, ``none_if_rule_with_room``, ``rises_along``, ``none_if_one_way``

- **ExponentialPH and ExponentialAFT** (With truncation, other than above)

  - *Is there a best answer?* ``held_best_of_one``
  - *Is the fit in hand it?* In part only. Lean has that a fit which is shown to be the best by pieces that cover the coefficients is so (``verified_gap_any``, ``exponential_likelihood``), and not the other arguments.
  - *Which data have none?* ``held_none_if_one_way``

- **AcceleratedLife of a Weibull, Exponential or LogNormal with Linear, or GeneralLinear of one stress** (Any censoring but intervals, without windows)

  - *Is there a best answer?* ``stress_best_from_data``
  - *Is the fit in hand it?* ``stress_ceiling``, ``stress_ceiling_held``, ``stress_range``, ``stress_range_low``, ``stress_range_high``, ``stress_best_from_ceilings``

- **PH(Rayleigh), AFT(Rayleigh)** (Any censoring)

  - *Is there a best answer?* ``held_model_best_iff``
  - *How many peaks?* ``held_strictConcave``, ``held_model_climb``
  - *Does a climb with halved steps reach it?* ``held_model_climb``
  - *Is the fit in hand it?* ``regression_ceiling``, ``held_strictConcave``, ``FirstPageCeiling.fit_gap``

- **PH(Gompertz)** (Failures and right censored rows)

  - *Is there a best answer?* ``gompertzPH_best_iff``
  - *How many peaks?* ``entry_strictConcave``, ``gompertzPH_climb``
  - *Does a climb with halved steps reach it?* ``gompertzPH_climb``
  - *Is the fit in hand it?* ``entry_strictConcave``, ``FirstPageCeiling.fit_gap``

- **NormalAFT, LogisticAFT, GumbelAFT, AFT(GumbelLEV)** (Any censoring)

  - *Is there a best answer?* ``group_aft_best_iff``
  - *How many peaks?* ``scaled_strictConcave``, ``group_aft_climb``
  - *Does a climb with halved steps reach it?* ``group_aft_climb``
  - *Is the fit in hand it?* ``group_aft_ceiling``, ``scaled_strictConcave``, ``FirstPageCeiling.fit_gap``

- **WeibullPO, LogNormalPO, ExponentialPO, NormalPO, GumbelPO, PO(Rayleigh), PO(GumbelLEV)** (Any censoring, with a failure at a known age)

  - *Is there a best answer?* ``odds_model_best``, ``weibullPO_held_best``, ``model_separated``
  - *How many peaks?* ``normalPO_two_best``, ``lognormalPO_two_best``
  - *Is the fit in hand it?* In part only. Lean has it for rows other than failures between two ages (``cell_square``, ``cell_at_zero``, ``wedge_ceiling``, ``cover_within``, ``cover_exists``).

- **LogNormalPH, NormalPH, LogisticPH, PH(LogLogistic), PH(GumbelLEV)** (Any censoring, with a failure at a known age)

  - *Is there a best answer?* ``haz_model_best``, ``haz_model_no_limit``, ``model_separated``
  - *Is the fit in hand it?* In part only. Lean has it for rows other than failures between two ages (``cell_square``, ``cell_at_zero``, ``wedge_ceiling``, ``cover_within``, ``cover_exists``).

- **PO(DiscreteWeibull)** (Any)

  - *How many peaks?* ``odds_two_peaks``
  - *Does a climb with halved steps reach it?* ``odds_two_peaks``

- **ExponentialAH, AH(Rayleigh)** (Any censoring, with or without left truncation)

  - *Is there a best answer?* ``additive_exponential_none_iff``, ``additive_exponential_best_if_watched``, ``additive_rayleigh_best_if``
  - *How many peaks?* ``line_top_is_best``
  - *Is the fit in hand it?* ``line_gap``
  - *Which data have none?* ``additive_line_best_iff``

- **ExponentialAH** (With right truncation)

  - *Is there a best answer?* ``window_exponential_groups_iff``
  - *How many peaks?* ``window_exponential_top``
  - *Is the fit in hand it?* ``window_exponential_concave``, ``FirstPageCeiling.fit_gap``
  - *Which data have none?* ``window_exponential_groups_iff``

- **The other parametric additive hazards models** (Any)

  - *Is there a best answer?* ``additive_best_exists``, ``additive_gamma_best_exists``, ``additive_best_in_groups``, ``weibull_highest_from_zero``, ``gompertz_highest_from_zero``, ``weibull_highest``, ``gompertz_highest``, ``weibull_highest_late``
  - *Which data have none?* ``additive_no_limit``, ``additive_no_limit_more``, ``additive_no_limit_paired``, ``additive_no_limit_laws``, ``additive_no_limit_looked_more``

- **Distributional regressions** (Any)

  - *Is there a best answer?* In part only. Lean has it for failures, units still running and units found failed, without windows, and the seven laws of a position and a spread (``spread_groups_best_iff``, ``spread_best_exists``, ``family_best_iff``).

- **Equivalent time scales of a Weibull, LogNormal or LogLogistic** (A failure seen, any censoring; no late entry, no covariates)

  - *Is there a best answer?* ``two_clocks_best_iff``
  - *How many peaks?* ``two_clocks_two_best``
  - *Is the fit in hand it?* ``equivalence_cover_all``, ``equivalence_cover_best``

- **Equivalent time scale of an Exponential** (A failure seen, any censoring; no late entry, no covariates)

  - *Is there a best answer?* ``two_clocks_best_iff_exponential``
  - *How many peaks?* ``two_clocks_exponential``, ``two_clocks_one_proportion``
  - *Does a climb with halved steps reach it?* ``two_clocks_climb_arrives``
  - *Is the fit in hand it?* In part only. Lean has it (``two_clocks_exponential``, ``two_clocks_planes``) for places and slopes that the theorem asks for, and not that those of the code are such.

- **Equivalent time scale of an Exponential** (Late entry, or no failure seen; no covariates)

  - *How many peaks?* ``two_clocks_exponential``, ``two_clocks_one_proportion``
  - *Does a climb with halved steps reach it?* ``two_clocks_climb_arrives``
  - *Is the fit in hand it?* In part only. Lean has it (``two_clocks_exponential``, ``two_clocks_planes``) for places and slopes that the theorem asks for, and not that those of the code are such.

- **Equivalent time scale of a Gamma** (Failures alone, no late entry)

  - *Is there a best answer?* ``two_clocks_best_iff_gamma``
  - *How many peaks?* ``two_clocks_one_peak_gamma``
  - *Is the fit in hand it?* ``equivalence_cover_all_gamma``, ``equivalence_cover_best_gamma``

- **Equivalent time scales** (Covariates, a failure seen, no late entry; of a Gamma, failures alone)

  - *Is the fit in hand it?* ``equivalence_cover_all``, ``equivalence_cover_best``, ``equivalence_cover_all_exponential``, ``equivalence_cover_best_exponential``, ``equivalence_cover_all_gamma``, ``equivalence_cover_best_gamma``

- **Equivalent time scale of a Weibull, LogNormal or LogLogistic** (No failure seen, and no late entry or covariates)

  - *Is there a best answer?* ``no_failure_no_best``
  - *Is the fit in hand it?* ``equivalence_cover_all_unseen``, ``equivalence_cover_best_unseen``

- **Equivalent time scale of a Weibull** (Late entry, failures and units running, no covariates)

  - *Is there a best answer?* ``late_entry_no_limit``
  - *Is the fit in hand it?* ``late_entry_best_scale``, ``late_entry_rectangle``

- **Equivalent time scale of a Weibull, LogNormal or LogLogistic** (Late entry, but for the row above)

  - *Is there a best answer?* ``late_entry_no_limit``, ``no_failure_no_best``

- **Service ageing of a Weibull, LogNormal or LogLogistic, exponential rate** (Any censoring, no late entry)

  - *Is there a best answer?* In part only. Lean has what is enough for a best answer (``service_enough``), and where the likelihood goes as the rate runs off (``service_far_right_apart``, ``service_far_right_often``, ``service_far_right_one``, ``service_far_left``), and not every kind of data that has none.
  - *Is the fit in hand it?* ``equivalence_cover_all``, ``equivalence_cover_best``, ``equivalence_cover_all_unseen``, ``equivalence_cover_best_unseen``

- **Service ageing of an Exponential, exponential rate** (Failures and items running, late entry or not)

  - *Is there a best answer?* ``service_exponential``
  - *How many peaks?* ``service_exponential``
  - *Does a climb with halved steps reach it?* ``service_climb_arrives``
  - *Is the fit in hand it?* ``service_exponential``, ``ceiling_of_slopes``

- **Service ageing of an Exponential, exponential rate** (With items found failed or intervals, no late entry)

  - *Is there a best answer?* ``service_enough``
  - *Is the fit in hand it?* ``equivalence_cover_all_exponential``, ``equivalence_cover_best_exponential``

- **Service ageing of a Weibull, LogNormal, LogLogistic or Exponential, power rate with p held** (Any censoring, no late entry)

  - *Is there a best answer?* ``power_rate_best_iff``
  - *Is the fit in hand it?* ``equivalence_cover_all``, ``equivalence_cover_best``, ``equivalence_cover_all_unseen``, ``equivalence_cover_best_unseen``, ``equivalence_cover_all_exponential``, ``equivalence_cover_best_exponential``

- **Service ageing of a Weibull or Gamma, power rate with p held** (Of a Gamma, failures alone; of a Weibull, failures and items running with late entry)

  - *Is the fit in hand it?* ``equivalence_cover_all_gamma``, ``equivalence_cover_best_gamma``, ``late_entry_best_scale``, ``late_entry_rectangle``, ``late_entry_rectangle_known``

- **Service ageing, power rate with both parameters free** (Any)

  - *Is there a best answer?* ``power_rate_no_limit``

- **ExcessHazard** (Any)

  - *Is there a best answer?* ``excess_groups_iff``, ``excess_no_covariates``
  - *Is the fit in hand it?* In part only. Lean has that no excess anywhere is the best where every interval is settled (``excess_settled_all``), the best answer without covariates (``excess_no_covariates``) and a ceiling (``excess_gap``), and not the fit with one interval and covariates that name groups.
  - *Which data have none?* ``excess_separated``

Semi-parametric regression
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - ``CoxPH``, with any ties, strata, late entry and weights
     - Any that it takes
     - Partial likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </proofs/cox>`
     - One, or a whole line, plane or space of values that are equally good, where some combination of the covariates tells nothing, *proven*: :doc:`Theorem 2 </proofs/cox>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 7 </proofs/cox>`, :doc:`Theorem 8 </proofs/cox>`
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``univariate/regression/proportional_hazards/cox_separation.py``, :doc:`Parametric Estimation`
   * - ``CoxPH`` with a ridge, lasso or elastic-net penalty (``penalizer``)
     - Any that it takes
     - Partial likelihood
     - Exact condition, *proven*: :doc:`Theorem 6 </proofs/cox>`
     - One, with some ridge on every penalised column, and no combination of the others that tells nothing; with a lasso alone there can be a whole segment of values that are equally good, as for a column given twice, and without such a combination there is one with a lasso too, *proven*: :doc:`Theorem 6 </proofs/cox>`
     - Open
     - Open
     - ``univariate/regression/proportional_hazards/cox_penalised.py``, :doc:`proofs/cox`
   * - ``CoxPH.fit_case_cohort``, with any of its methods, and ``fit_nested_case_control``
     - Any that they take
     - Partial likelihood
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/cox>`, :doc:`Theorem 5 </proofs/cox>`
     - One, or a whole line, plane or space of values that are equally good, where some combination of the covariates tells nothing, *proven*: :doc:`Theorem 4 </proofs/cox>`, :doc:`Theorem 5 </proofs/cox>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 7 </proofs/cox>`
     - ``univariate/regression/proportional_hazards/case_cohort.py``, ``univariate/regression/proportional_hazards/_case_cohort_exists.py``, ``utils/maximum_proof.py``, :doc:`proofs/cox`, :doc:`Parametric Estimation`
   * - ``IntervalCoxPH``, and ``CoxPH`` by its full likelihood
     - One cause, any censoring, without truncation
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/semiparametric>`
     - One, which can be a segment of values that are equally good, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/semiparametric>`
     - Yes, where there is one highest point, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/semiparametric>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/semiparametric>`, :doc:`Theorem 3a </proofs/semiparametric>`, :doc:`Theorem 7 </proofs/semiparametric>`
     - ``univariate/regression/_baseline_runoff.py``, ``univariate/regression/_baseline_exists.py``, ``univariate/regression/proportional_hazards/_concave_baseline.py``, :doc:`proofs/semiparametric`
   * - ``IntervalCoxPH``, and ``CoxPH`` by its full likelihood
     - One cause, failures at known ages and right censored rows, with late entry
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/semiparametric>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/semiparametric>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/semiparametric>`, :doc:`Theorem 3b </proofs/semiparametric>`, :doc:`Theorem 7 </proofs/semiparametric>`
     - ``univariate/regression/_baseline_runoff.py``, ``univariate/regression/_baseline_exists.py``, ``univariate/regression/proportional_hazards/_concave_baseline.py``, :doc:`proofs/semiparametric`
   * - ``IntervalCoxPH``, and ``CoxPH`` by its full likelihood
     - One cause, late entry and intervals, but no unit that entered inside the interval of a failure; several causes, where no failure of another cause may lie in the interval of a failure
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/semiparametric>`
     - One, of the baselines that rise at the steps that the fit gives each cause, and no others are better, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/semiparametric>`, :doc:`Theorem 3a </proofs/semiparametric>`, :doc:`Theorem 3b </proofs/semiparametric>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/semiparametric>`, :doc:`Theorem 3a </proofs/semiparametric>`, :doc:`Theorem 3b </proofs/semiparametric>`, :doc:`Theorem 7 </proofs/semiparametric>`
     - ``univariate/regression/_baseline_runoff.py``, ``univariate/regression/_baseline_exists.py``, ``univariate/regression/proportional_hazards/_concave_baseline.py``, :doc:`proofs/semiparametric`
   * - ``IntervalCoxPH``, and ``CoxPH`` by its full likelihood
     - One cause, a unit that entered inside the interval of a failure, no right truncation
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/semiparametric>`
     - Open
     - Open
     - On request: with one covariate or two that have a coefficient, unless the cover takes too many boxes, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/semiparametric>`, :doc:`Theorem 9 </proofs/semiparametric>`
     - ``univariate/regression/_baseline_runoff.py``, ``univariate/regression/_baseline_exists.py``, ``univariate/regression/proportional_hazards/_profile_cover.py``, :doc:`proofs/semiparametric`
   * - ``CoxPH`` by its full likelihood
     - Several causes, where a failure of another may lie in the interval of one; or right truncation
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/semiparametric>`
     - Open
     - Open
     - Open
     - ``univariate/regression/_baseline_runoff.py``, ``univariate/regression/_baseline_exists.py``, ``univariate/regression/proportional_hazards/_concave_baseline.py``, :doc:`proofs/semiparametric`
   * - ``ProportionalOdds``, without a penalty
     - Failures and right censored rows; late entry only before the first failure
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/semiparametric>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/semiparametric>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/semiparametric>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 8 </proofs/semiparametric>`
     - ``univariate/regression/_baseline_runoff.py``, ``univariate/regression/_baseline_exists.py``, ``univariate/regression/proportional_odds/_proof.py``, :doc:`proofs/semiparametric`
   * - ``ProportionalOdds``, without a penalty
     - Some unit entered after the first failure
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/semiparametric>`
     - Open
     - Open
     - Open
     - ``univariate/regression/_baseline_runoff.py``, ``univariate/regression/_baseline_exists.py``, :doc:`proofs/semiparametric`

*What the data need for a best answer to exist*

- **CoxPH, with any ties, strata, late entry and weights** (Any that it takes)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </proofs/cox>`) At least one event, and no combination of the covariates that separates the events: none for which, at every event time, those that fail all have the largest value of all at risk, and at one of them some other unit at risk has a smaller one. (With exact or Kalbfleisch-Prentice ties those that fail at one time need not have the same value: each has one at least that of every unit that survives it.) A group in which nobody failed is such a combination.
  - *Just enough:* ``sp.CoxPH.fit([1, 2, 3, 4], Z=[[0], [1], [0], [1]])``, ``sp.CoxPH.fit([2, 2, 5, 6], [[3], [2], [1], [0]], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.CoxPH.fit([1, 2, 3, 4], Z=[[1], [1], [0], [0]])``, ``sp.CoxPH.fit([2, 2, 5, 6], [[3], [2], [1], [0]], c=[0, 0, 1, 1], tie_method='exact')``

- **CoxPH with a ridge, lasso or elastic-net penalty (penalizer)** (Any that it takes)

  - *Exactly when:* (*proven*: :doc:`Theorem 6 </proofs/cox>`) Where every column is penalised, nothing: there always is a best answer. Where some are not (a ``penalizer`` of 0), what ``CoxPH`` needs, of the combinations of those columns alone.

- **CoxPH.fit_case_cohort, with any of its methods, and fit_nested_case_control** (Any that they take)

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/cox>`, :doc:`Theorem 5 </proofs/cox>`) What ``CoxPH`` needs, of the sampled units at risk. With ``self-prentice`` and ``borgan-i``: no combination of the covariates by which the cases together gain at least as much as they lose, each measured from the highest of the subcohort at risk with it, unless that combination tells nothing.

- **IntervalCoxPH, and CoxPH by its full likelihood** (One cause, any censoring, without truncation)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/semiparametric>`) No covariate, and no combination of them, separates the units that had failed from those still running. Compare each unit known to have failed by some time with each known to be running at that time or later: some failure has to have a higher value than some unit that it is compared with, and some failure a lower one, whichever covariate or combination is taken. A failure in an interval had failed by its end, and was running at its start. A group in which nothing failed is separated; so are groups whose failures all come before every other group's.
  - *Just enough:* ``sp.IntervalCoxPH.fit([1, 2, 1, 2], [0, 0, 1, 1], c=[-1, 1, -1, 1])``, ``sp.IntervalCoxPH.fit([1, 2, 3], [1, 0, 2])``
  - *Just short:* ``sp.IntervalCoxPH.fit([1, 2, 2, 1], [0, 0, 1, 1], c=[-1, 1, 1, 1])``, ``sp.IntervalCoxPH.fit([1, 2, 3], [0, 1, 2])``

- **IntervalCoxPH, and CoxPH by its full likelihood** (One cause, failures at known ages and right censored rows, with late entry)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/semiparametric>`) Every failure age that no unit ran through is followed by no entry. At the other failure ages no covariate, and no combination of them, separates the failures from the units that were under watch and ran through that age: some failure has a higher value than some unit that it is compared with, and some failure a lower one, whichever covariate or combination is taken.
  - *Just enough:* ``sp.IntervalCoxPH.fit([1, 2, 3, 2, 3], [1, 0, 2, 2, 0], tl=[0, 0, 1, 1, 1])``
  - *Just short:* ``sp.IntervalCoxPH.fit([1, 2, 3, 2, 3], [0, 0, 1, 1, 2], tl=[0, 0, 1, 1, 1])``

- **IntervalCoxPH, and CoxPH by its full likelihood** (One cause, late entry and intervals, but no unit that entered inside the interval of a failure; several causes, where no failure of another cause may lie in the interval of a failure)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/semiparametric>`) The condition for one cause, of each cause by itself: its failures, compared with every unit that was running through all of the time in which the failure may lie, whatever that unit failed of later.
  - *There is none where:* (*argued*) A covariate separates the failures of one cause from the units that they are compared with.
  - *Just short:* ``sp.CoxPH.fit([[1, 1], [2, 2], [3, 3], [4, 4], [5, 6], [6, 6]], [0, 0, 1, 1, 1, 1], c=[0, 0, 0, 0, 2, 1], e=['a', 'a', 'b', 'b', 'b', None])``

- **IntervalCoxPH, and CoxPH by its full likelihood** (One cause, a unit that entered inside the interval of a failure, no right truncation)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/semiparametric>`) The condition of the row above. With one covariate it is enough that some failure has, at each time at which it may lie, a unit running then with a higher value, and some failure one with a lower.
  - *There is none where:* (*argued*) A covariate separates the units running at each time from the failures that may lie at it.
  - *Just enough:* ``sp.IntervalCoxPH.fit([[1, 4], [2, 6], [3, 3], [5, 5], [2, 7], [6, 6], [7, 7], [4, 5]], [0, 1, 0, 1, 0, 0, 1, 1], c=[2, 2, 0, 0, 2, 0, 1, 2], tl=[0, 0, 2, 3, 0, 4, 2, 0])``

- **CoxPH by its full likelihood** (Several causes, where a failure of another may lie in the interval of one; or right truncation)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/semiparametric>`) The condition of the row above, for each cause by itself; and under right truncation also a failure, of a unit that would have been seen however late it failed, inside each window that closes.

- **ProportionalOdds, without a penalty** (Failures and right censored rows; late entry only before the first failure)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/semiparametric>`) No covariate, and no combination of them, separates the failures from the units at risk with them: some failure has a higher value than another unit still under watch at its age, or failing at it, and some failure a lower one, whichever covariate or combination is taken. (Units censored before the first failure say nothing.)
  - *Just enough:* ``sp.ProportionalOdds.fit([1, 2, 3], [1, 0, 2])``, ``sp.ProportionalOdds.fit([1, 1], [0, 1])``
  - *Just short:* ``sp.ProportionalOdds.fit([1, 2, 3], [0, 1, 2])``, ``sp.ProportionalOdds.fit([1, 2, 2], [0, 1, 0], c=[0, 1, 1])``

- **ProportionalOdds, without a penalty** (Some unit entered after the first failure)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/semiparametric>`) The condition without late entry, with each failure compared only with the units that were under watch before the first failure.
  - *There is none where:* (*argued*) A covariate has the same value in every failure, and that value is the highest, or the lowest, among the units under watch with one of them.

*What Lean has checked*

- **CoxPH, with any ties, strata, late entry and weights** (Any that it takes)

  - *Is there a best answer?* ``cox_best_answers``
  - *How many peaks?* ``cox_best_answers``
  - *Is the fit in hand it?* ``ceiling_rows``, ``ceiling_ties``, ``exact_fit_in_hand``

- **CoxPH with a ridge, lasso or elastic-net penalty (penalizer)** (Any that it takes)

  - *Is there a best answer?* ``penalised_some``, ``penalised_every_column``
  - *How many peaks?* ``penalised_unique``, ``penalised_twice``

- **CoxPH.fit_case_cohort, with any of its methods, and fit_nested_case_control** (Any that they take)

  - *Is there a best answer?* ``samples_case_cohort``, ``fits_matched_sets``, ``subcohort_answers``, ``subcohort_best_iff``
  - *How many peaks?* ``samples_case_cohort``, ``fits_matched_sets``, ``subcohort_answers``
  - *Is the fit in hand it?* ``ceiling_shared``, ``ceiling_subcohort``

Frailty
-------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - Shared frailty, gamma: ``WeibullFrailty``
     - Failures and right censored rows
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 3 </proofs/frailty>`, :doc:`Theorem 6 </proofs/frailty>`
     - More than one, the most not known, *argued*
     - No, *argued*
     - At the fit, *proven*: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 10 </proofs/frailty>` (up to 400 rows in the fit, no frailty (a variance of 0) among the answers; model.maximum_check() for more)
     - ``univariate/regression/frailty/_variance_proof.py``, ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty, gamma: ``ExponentialFrailty``
     - Failures and right censored rows; also late entry with entry_selects="units"
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 3 </proofs/frailty>`, :doc:`Theorem 6 </proofs/frailty>`
     - No limit, *proven*: :doc:`Theorem 14 </proofs/frailty>`
     - No, *argued*
     - At the fit, *proven*: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 10 </proofs/frailty>` (up to 400 rows in the fit, no frailty (a variance of 0) among the answers; model.maximum_check() for more)
     - ``univariate/regression/frailty/_variance_proof.py``, ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty, lognormal, with a Weibull or an Exponential baseline
     - Failures and right censored rows
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 3 </proofs/frailty>`
     - More than one, the most not known, *argued*
     - No, *argued*
     - At the fit, *proven*: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 10 </proofs/frailty>` (by model.maximum_check() alone; not where the variance is above about 3, as the fit's own integral is not close enough there)
     - ``univariate/regression/frailty/_other_variance_proof.py``, ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty, inverse Gaussian, with a Weibull or an Exponential baseline
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 5 </proofs/frailty>`
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 10 </proofs/frailty>` (by model.maximum_check() alone)
     - ``univariate/regression/frailty/_other_variance_proof.py``, ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty, positive stable, with a Weibull or an Exponential baseline
     - Failures and right censored rows
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 3 </proofs/frailty>`
     - Open
     - Open
     - Open
     - ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty, gamma and lognormal, with a Weibull or an Exponential baseline
     - Some units inspected: left or interval censored rows
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 17 </proofs/frailty>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 9a </proofs/frailty>`, :doc:`Theorem 10 </proofs/frailty>`, :doc:`Theorem 15 </proofs/frailty>`, :doc:`Theorem 17 </proofs/frailty>`, :doc:`Theorem 19a </proofs/frailty>` (by model.maximum_check() alone)
     - ``univariate/regression/frailty/_inspected_existence.py``, ``univariate/regression/frailty/_inspected_variance_proof.py``, ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty, inverse Gaussian, with a Weibull or an Exponential baseline
     - Some units inspected: left or interval censored rows
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 18 </proofs/frailty>`
     - Open
     - Open
     - Open
     - ``univariate/regression/frailty/_inspected_existence.py``, ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty, gamma, with a Weibull or an Exponential baseline
     - Failures and right censored rows, with late entry and entry_selects="groups"
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 21 </proofs/frailty>`
     - Open
     - Open
     - Open
     - ``univariate/regression/frailty/_late_existence.py``, ``univariate/regression/frailty/_on_request.py``
   * - Shared frailty with another baseline, and with other late entry
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``CoxFrailty``, gamma
     - Any that it takes
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 11 </proofs/frailty>`
     - More than one, the most not known, *argued*
     - No, *argued*
     - At the fit, *proven*: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 11 </proofs/frailty>`, :doc:`Theorem 12 </proofs/frailty>` (where no frailty (a variance of 0) is best, in the fit; at another variance by model.maximum_check())
     - ``univariate/regression/frailty/_cox_variance_proof.py``, ``univariate/regression/frailty/_on_request.py``
   * - ``CoxFrailty``, inverse Gaussian
     - Any that it takes
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 5 </proofs/frailty>`
     - Open
     - Open
     - Open
     - ``univariate/regression/frailty/_cox_laplace.py``, ``univariate/regression/frailty/_on_request.py``
   * - ``CoxFrailty``, positive stable
     - Any that it takes
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 3 </proofs/frailty>`
     - Open
     - Open
     - Open
     - ``univariate/regression/frailty/_cox_laplace.py``, ``univariate/regression/frailty/_on_request.py``
   * - ``CoxFrailty``, lognormal
     - Any that it takes
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 13 </proofs/frailty>`
     - Open
     - Open
     - Open
     - ``univariate/regression/frailty/_mixed_cox.py``, ``univariate/regression/frailty/_on_request.py``
   * - ``CoxMixedEffects``
     - Any that it takes
     - Partial likelihood
     - Enough, *proven*: :doc:`Theorem 13 </proofs/frailty>`
     - Open
     - Open
     - Open
     - ``univariate/regression/frailty/_mixed_cox.py``, ``univariate/regression/frailty/_on_request.py``
   * - ``CrowAMSAA``, ``Duane``, ``CoxLewis`` and ``ProportionalIntensityNHPP`` with one of them, with ``frailty="gamma"``
     - Watched from age 0 (for ``CoxLewis`` from any age), the covariates the same all through a cluster
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/recurrent_frailty>`, :doc:`Theorem 2 </proofs/recurrent_frailty>`, :doc:`Theorem 3 </proofs/recurrent_frailty>`, :doc:`Theorem 19 </proofs/recurrent_frailty>`, :doc:`Theorem 20 </proofs/recurrent_frailty>`
     - No limit, *proven*: :doc:`Theorem 26 </proofs/recurrent_frailty>`
     - No, *proven*: :doc:`Theorem 8 </proofs/recurrent_frailty>`
     - At the fit; on request: any number of clusters, *proven*: :doc:`Theorem 9 </proofs/recurrent_frailty>` (up to 100 clusters)
     - ``utils/frailty_proof.py``, ``recurrent/_frailty_proof.py``
   * - The same with ``frailty="lognormal"``
     - Watched from age 0 (for ``CoxLewis`` from any age), the covariates the same all through a cluster
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 1 </proofs/recurrent_frailty>`, :doc:`Theorem 2 </proofs/recurrent_frailty>`, :doc:`Theorem 19 </proofs/recurrent_frailty>`
     - No limit, *proven*: :doc:`Theorem 26 </proofs/recurrent_frailty>`
     - Open
     - At the fit; on request: any number of clusters, *proven*: :doc:`Theorem 9 </proofs/recurrent_frailty>` (up to 25 clusters)
     - ``utils/frailty_proof.py``, ``recurrent/_frailty_proof.py``
   * - The same with ``frailty="inverse_gaussian"``
     - Watched from age 0 (for ``CoxLewis`` from any age)
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/recurrent_frailty>`
     - No limit, *proven*: :doc:`Theorem 26 </proofs/recurrent_frailty>`
     - Open
     - At the fit; on request: any number of clusters, *proven*: :doc:`Theorem 9 </proofs/recurrent_frailty>` (up to 8 clusters)
     - ``utils/frailty_proof.py``, ``recurrent/_frailty_proof.py``
   * - ``CrowAMSAA`` and ``Duane`` with a gamma, log-normal or inverse Gaussian frailty
     - No system watched from age 0
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit; on request: any number of clusters, *proven*: :doc:`Theorem 9 </proofs/recurrent_frailty>` (up to 100, 25 and 8 clusters)
     - ``utils/frailty_proof.py``, ``recurrent/_frailty_proof.py``
   * - Nested gamma frailty (``nested=True``)
     - Watched from age 0 (for ``CoxLewis`` from any age)
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 18 </proofs/recurrent_frailty>`
     - Open
     - Open
     - On request: fits with both variances above 0, *proven*: :doc:`Theorem 25 </proofs/recurrent_frailty>`
     - ``recurrent/_nested_frailty_proof.py``, ``recurrent/_frailty_proof.py``
   * - ``RecurrentCoxFrailty``
     - Any that it takes
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/recurrent_frailty>`
     - No limit, *proven*: :doc:`Theorem 26 </proofs/recurrent_frailty>`
     - Open
     - At the fit; on request: any other, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/recurrent_frailty>`, :doc:`Theorem 16 </proofs/recurrent_frailty>` (a variance that is given)
     - ``recurrent/regression/_cox_frailty_proof.py``
   * - ``CauseSpecificFrailty``
     - Any that it takes
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 14 </proofs/recurrent_frailty>`
     - Open
     - Open
     - At the fit; on request: any number of clusters, *proven*: :doc:`Theorem 9 </proofs/recurrent_frailty>` (up to 100 clusters)
     - ``recurrent/_frailty_proof.py``, ``utils/frailty_proof.py``
   * - ``JointFrailty``, log-normal, without covariates
     - Watched from age 0, every unit's terminal event seen
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 24 </proofs/recurrent_frailty>`
     - Open
     - Open
     - Open
     - ``recurrent/_joint_frailty_proof.py``
   * - The recurrent-event models with a positive stable frailty, ``SplineNHPP`` with a frailty and a system watched late, and ``JointFrailty`` otherwise
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -

*What the data need for a best answer to exist*

- **Shared frailty, gamma: WeibullFrailty** (Failures and right censored rows)

  - *Enough:* (*proven*: :doc:`Theorem 3 </proofs/frailty>`, :doc:`Theorem 6 </proofs/frailty>`) At least one failure, and no combination of the covariates that separates the units: none that is the same at every failure and nowhere larger, and smaller for some unit still running (with an intercept and the log age among the covariates). That is what a fit without a frailty needs. It also needs a group in which a unit failed before the group's last age, that no combination of the covariates moves to the end of its group. The best variance is then 0 or finite; with a single group it is always 0.
  - *There is none where:* (*proven*: :doc:`Theorem 4 </proofs/frailty>`) Where every failure of every group is at the last age of its group, and two or more are together in some group: the shape and the variance grow without end. A peak at a usual variance is kept, as a local maximum with a warning; without one the data are refused. With one failure to a group, at its end, nothing is known.
  - *Just enough:* ``sp.WeibullFrailty.fit([5, 8, 9], c=[0, 1, 1], groups=[0, 0, 1])``, ``sp.WeibullFrailty.fit([5, 5, 8, 8, 9], c=[0, 0, 0, 0, 1], groups=[0, 0, 1, 1, 1])``
  - *Just short:* ``sp.WeibullFrailty.fit([5, 5, 8, 8], groups=[0, 0, 1, 1])``

- **Shared frailty, gamma: ExponentialFrailty** (Failures and right censored rows; also late entry with entry_selects="units")

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 3 </proofs/frailty>`, :doc:`Theorem 6 </proofs/frailty>`) What a fit without a frailty needs, and no more: at least one failure, and no combination of the covariates that separates the units: none that is the same at every failure and nowhere larger, and smaller for some unit still running (with an intercept among the covariates). The best variance is then 0 or finite; with a single group it is always 0.
  - *Just enough:* ``sp.ExponentialFrailty.fit([5, 5, 8, 8], groups=[0, 0, 1, 1])``, ``sp.ExponentialFrailty.fit([4, 5, 6, 7], Z=[[0], [1], [0], [1]], c=[0, 0, 1, 1], groups=[0, 0, 1, 1])``
  - *Just short:* ``sp.ExponentialFrailty.fit([4, 5, 6, 7], Z=[[1], [1], [0], [0]], c=[0, 0, 1, 1], groups=[0, 1, 0, 1])``

- **Shared frailty, lognormal, with a Weibull or an Exponential baseline** (Failures and right censored rows)

  - *Enough:* (*proven*: :doc:`Theorem 3 </proofs/frailty>`) As for the gamma: what its row says.
  - *There is none where:* (*proven*: :doc:`Theorem 4 </proofs/frailty>`) As for the gamma, with the same said.

- **Shared frailty, inverse Gaussian, with a Weibull or an Exponential baseline** (Failures and right censored rows)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 5 </proofs/frailty>`) What a fit without a frailty needs, and no more: at least one failure, and no combination of the covariates that separates the units (as for the gamma).

- **Shared frailty, positive stable, with a Weibull or an Exponential baseline** (Failures and right censored rows)

  - *Enough:* (*proven*: :doc:`Theorem 3 </proofs/frailty>`) As for the gamma: what its row says.
  - *There is none where:* (*proven*: :doc:`Theorem 4 </proofs/frailty>`) As for the gamma, with the same said.

- **Shared frailty, gamma and lognormal, with a Weibull or an Exponential baseline** (Some units inspected: left or interval censored rows)

  - *Enough:* (*proven*: :doc:`Theorem 17 </proofs/frailty>`) No direction of the parameters that separates the units; none that puts the units of every group in an order that a frailty alone explains; a group with an age at which a unit was still running and one by which a unit had failed (or a failure at a known age); and for the Weibull a failure, or an interval that does not begin at 0.
  - *There is none where:* (*proven*: :doc:`Theorem 16 </proofs/frailty>`) Where some direction separates the units.
  - *Just enough:* ``sp.WeibullFrailty.fit([[1, 2], [1, 2], [5, 6], [5, 6], [9, 10], [3, 4]], groups=[0, 0, 1, 1, 2, 2])``

- **Shared frailty, inverse Gaussian, with a Weibull or an Exponential baseline** (Some units inspected: left or interval censored rows)

  - *Enough:* (*proven*: :doc:`Theorem 18 </proofs/frailty>`) No direction of the parameters that separates the units; in every group a unit that was not merely found failed; and for the Weibull a failure, or an interval that does not begin at 0.
  - *There is none where:* (*proven*: :doc:`Theorem 16 </proofs/frailty>`) Where some direction separates the units.

- **Shared frailty, gamma, with a Weibull or an Exponential baseline** (Failures and right censored rows, with late entry and entry_selects="groups")

  - *Enough:* (*proven*: :doc:`Theorem 21 </proofs/frailty>`) No direction of the parameters along which the hazards run off and the groups, taken as those of smaller and smaller frailties, still fit: without covariates, a group with no late unit is enough. And for the Weibull a failure of a unit watched from the start, and no direction with a rising shape that puts every failure at the end of its group.

- **CoxFrailty, gamma** (Any that it takes)

  - *Exactly when:* (*proven*: :doc:`Theorem 11 </proofs/frailty>`) What the Cox fit without a frailty needs: at least one failure, and no combination of the covariates that separates the failures (none for which, at every failure time, those that fail have the largest value of all at risk, and at one of them some other unit at risk has a smaller one). The best variance is then always 0 or finite; with a single group it is always 0.
  - *Beside* (*worked out, not checked by Lean*): That one group alone always gives a variance of 0 Lean has with Breslow's ties (``frailty_one_group``); with Efron's it is worked out on the page.
  - *Just enough:* ``sp.CoxFrailty.fit([1, 2, 3, 4], Z=[[0], [1], [0], [1]], groups=[0, 0, 1, 1])``
  - *Just short:* ``sp.CoxFrailty.fit([1, 2, 3, 4], Z=[[1], [1], [0], [0]], groups=[0, 1, 0, 1])``

- **CoxFrailty, inverse Gaussian** (Any that it takes)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 5 </proofs/frailty>`) As for the gamma: what the Cox fit without a frailty needs.

- **CoxFrailty, positive stable** (Any that it takes)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/frailty>`, :doc:`Theorem 3 </proofs/frailty>`) As for the gamma: what the Cox fit without a frailty needs.

- **CoxFrailty, lognormal** (Any that it takes)

  - *Enough:* (*proven*: :doc:`Theorem 13 </proofs/frailty>`) What the Cox fit without a frailty needs, and a failure with units of two groups at risk.
  - *There is none where:* (*proven*: :doc:`Theorem 13a </proofs/frailty>`) Where the Cox fit without a frailty has none. It is refused.

- **CoxMixedEffects** (Any that it takes)

  - *Enough:* (*proven*: :doc:`Theorem 13 </proofs/frailty>`) With one random intercept: what the Cox fit without it needs, and a failure with units of two groups at risk.
  - *There is none where:* (*proven*: :doc:`Theorem 13a </proofs/frailty>`) Where the Cox fit without random effects has none, whatever the random effects are. It is refused.

- **CrowAMSAA, Duane, CoxLewis and ProportionalIntensityNHPP with one of them, with frailty="gamma"** (Watched from age 0 (for ``CoxLewis`` from any age), the covariates the same all through a cluster)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/recurrent_frailty>`, :doc:`Theorem 2 </proofs/recurrent_frailty>`, :doc:`Theorem 3 </proofs/recurrent_frailty>`, :doc:`Theorem 19 </proofs/recurrent_frailty>`, :doc:`Theorem 20 </proofs/recurrent_frailty>`) No covariate separates the events from time watched without one, as a group without an event does, and not every event is at the end of all that was watched with its covariates. Also, some event is before the last age that its own cluster was watched to. Or, where none is, every cluster has one event at most, and the likelihood reaches somewhere the limit that it has as the shape and the variance run off together: the fit works that out.
  - *Just enough:* ``sp.recurrent.CrowAMSAA.fit([4, 10, 14, 14, 9], i=[1, 1, 2, 2, 3], c=[0, 0, 0, 0, 1], frailty="gamma")``, ``sp.recurrent.CrowAMSAA.fit([10, 28, 30, 33], i=[1, 2, 3, 4], frailty="gamma")``
  - *Just short:* ``sp.recurrent.CrowAMSAA.fit([10, 10, 14, 14, 9], i=[1, 1, 2, 2, 3], c=[0, 0, 0, 0, 1], frailty="gamma")``, ``sp.recurrent.CrowAMSAA.fit([10, 14, 30, 55], i=[1, 2, 3, 4], frailty="gamma")``

- **The same with frailty="lognormal"** (Watched from age 0 (for ``CoxLewis`` from any age), the covariates the same all through a cluster)

  - *Enough:* (*proven*: :doc:`Theorem 1 </proofs/recurrent_frailty>`, :doc:`Theorem 2 </proofs/recurrent_frailty>`, :doc:`Theorem 19 </proofs/recurrent_frailty>`) No covariate separates the events from time watched without one, and not every event is at the end of all that was watched with its covariates. Also, some event is before the last age that its own cluster was watched to.
  - *There is none where:* (*proven*: :doc:`Theorem 3 </proofs/recurrent_frailty>`, :doc:`Theorem 21 </proofs/recurrent_frailty>`) Every event is at the last age that its own cluster was watched to, and a cluster has two events or more. With one at most to a cluster, there is none where the likelihood stays below that of a log-normal law of the ends; the fit does not settle that.
  - *Just enough:* ``sp.recurrent.CrowAMSAA.fit([4, 10, 14, 14, 9], i=[1, 1, 2, 2, 3], c=[0, 0, 0, 0, 1], frailty="lognormal")``
  - *Just short:* ``sp.recurrent.CrowAMSAA.fit([10, 10, 14, 14, 9], i=[1, 1, 2, 2, 3], c=[0, 0, 0, 0, 1], frailty="lognormal")``

- **The same with frailty="inverse_gaussian"** (Watched from age 0 (for ``CoxLewis`` from any age))

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/recurrent_frailty>`) No covariate separates the events from time watched without one, as a group without an event does, and not every event is at the end of all that was watched with its covariates.
  - *Just enough:* ``sp.recurrent.CrowAMSAA.fit([10, 10, 14, 14, 9], i=[1, 1, 2, 2, 3], c=[0, 0, 0, 0, 1], frailty="inverse_gaussian")``
  - *Just short:* ``sp.recurrent.CrowAMSAA.fit([14, 14, 14, 9], i=[1, 1, 2, 3], c=[0, 0, 0, 1], frailty="inverse_gaussian")``

- **CrowAMSAA and Duane with a gamma, log-normal or inverse Gaussian frailty** (No system watched from age 0)

  - *There is none where:* (*proven*: :doc:`Theorem 5 </proofs/recurrent_frailty>`) At every variance of the frailty the likelihood is highest at a shape of 0 or below, or lower than at a shape of 0 with the best variance. The fit works that out.

- **Nested gamma frailty (nested=True)** (Watched from age 0 (for ``CoxLewis`` from any age))

  - *Enough:* (*proven*: :doc:`Theorem 18 </proofs/recurrent_frailty>`) No covariate separates the events from time watched without one, and some event is before the end of its own item's watch.
  - *Just enough:* ``sp.recurrent.CrowAMSAA.fit([4, 10, 14, 14, 9, 12], i=[1, 1, 2, 2, 3, 4], c=[0, 0, 0, 0, 1, 1], frailty="gamma", cluster={1: 1, 2: 1, 3: 2, 4: 2}, nested=True)``

- **RecurrentCoxFrailty** (Any that it takes)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/recurrent_frailty>`) The coefficients do not run off: the condition of ``AndersenGill``. Without covariates, any one event.

- **CauseSpecificFrailty** (Any that it takes)

  - *Enough:* (*proven*: :doc:`Theorem 14 </proofs/recurrent_frailty>`) For no type a covariate separates its events from time watched without one, and each type whose rate has a shape has an event before the end of its item's watch, and something watched from age 0.

- **JointFrailty, log-normal, without covariates** (Watched from age 0, every unit's terminal event seen)

  - *Enough:* (*proven*: :doc:`Theorem 24 </proofs/recurrent_frailty>`) The units' counts differ more than Poisson counts about their regression on the log of the terminal age: the sum of (count - expected)^2 is above that of the expected counts. Also, a frailty of the terminal event alone is not the best, as where the counts less those expected without that regression, added up in the order of the terminal ages, are never of both signs.
  - *Just enough:* ``sp.recurrent.JointFrailty.fit([1, 2, 5, 3, 6, 2, 3, 4, 5, 6, 7, 9, 10], i=[1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 5], c=[0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 1], terminal={1: 1, 2: 1, 3: 1, 4: 1, 5: 1}, family="lognormal")``

*What Lean has checked*

- **Shared frailty, gamma: WeibullFrailty** (Failures and right censored rows)

  - *Is there a best answer?* ``FrailtyEnd.gamma_best``, ``frailty_one_group``
  - *Is the fit in hand it?* ``FrailtyLevels.gamma_split``, ``gammaC_concave``, ``gammaP_convex``, ``gamma_end``, ``gamma_end_sharp``, ``frailty_near_zero``, ``FrailtyLevels.gamma_ceiling``, ``regions_cover``
  - *Which data have none?* ``frailty_unbounded``

- **Shared frailty, gamma: ExponentialFrailty** (Failures and right censored rows; also late entry with entry_selects="units")

  - *Is there a best answer?* ``frailty_none_if_separated``, ``FrailtyEnd.gamma_best``, ``frailty_one_group``
  - *How many peaks?* ``any_number_of_peaks``
  - *Is the fit in hand it?* ``FrailtyLevels.gamma_split``, ``gammaC_concave``, ``gammaP_convex``, ``gamma_end``, ``gamma_end_sharp``, ``frailty_near_zero``, ``FrailtyLevels.gamma_ceiling``, ``regions_cover``

- **Shared frailty, lognormal, with a Weibull or an Exponential baseline** (Failures and right censored rows)

  - *Is there a best answer?* ``FrailtyEnd.lognormal_best``
  - *Is the fit in hand it?* ``frailty_split``, ``lognormal_end``, ``frailty_near_zero``, ``frailty_ceiling``, ``regions_cover``
  - *Which data have none?* ``frailty_unbounded``

- **Shared frailty, inverse Gaussian, with a Weibull or an Exponential baseline** (Failures and right censored rows)

  - *Is there a best answer?* ``frailty_none_if_separated``, ``invGauss_best``
  - *Is the fit in hand it?* In part only. Lean has the ceilings between two variances and next to a variance of 0 (``frailty_split``, ``frailty_near_zero``). Those for a variance without end are for a gamma and a log-normal.

- **Shared frailty, positive stable, with a Weibull or an Exponential baseline** (Failures and right censored rows)

  - *Is there a best answer?* ``stable_best``
  - *Which data have none?* ``frailty_unbounded``

- **Shared frailty, gamma and lognormal, with a Weibull or an Exponential baseline** (Some units inspected: left or interval censored rows)

  - *Is there a best answer?* ``gamma_inspected_all``, ``lognormal_inspected_all``
  - *Is the fit in hand it?* ``frailty_split``, ``gamma_inspected``, ``lognormal_inspected``, ``frailty_near_zero``, ``gamma_taylor_near``, ``lognormal_taylor_near``, ``heldSum_concave``, ``gamma_end_number``, ``lognormal_end_number``, ``inspected_near_none``, ``inspected_cover``
  - *Which data have none?* ``inspected_none_if_separated``

- **Shared frailty, inverse Gaussian, with a Weibull or an Exponential baseline** (Some units inspected: left or interval censored rows)

  - *Is there a best answer?* ``invGauss_inspected_all``
  - *Which data have none?* ``inspected_none_if_separated``

- **Shared frailty, gamma, with a Weibull or an Exponential baseline** (Failures and right censored rows, with late entry and entry_selects="groups")

  - *Is there a best answer?* ``gamma_late_best``

- **CoxFrailty, gamma** (Any that it takes)

  - *Is there a best answer?* ``cox_best``, ``cox_none_if_separated``
  - *Is the fit in hand it?* ``coxP_concave``, ``coxSup_facts``, ``coxC_facts``, ``cox_near_zero``, ``cox_near_zero_convex``

- **CoxFrailty, inverse Gaussian** (Any that it takes)

  - *Is there a best answer?* In part only. Lean has it with Breslow's ties (``invGauss_best``, ``breslow_level``), and not with Efron's.

- **CoxFrailty, positive stable** (Any that it takes)

  - *Is there a best answer?* In part only. Lean has it with Breslow's ties (``stable_best``, ``breslow_level``), and not with Efron's.

- **CoxFrailty, lognormal** (Any that it takes)

  - *Is there a best answer?* ``laplace_best``
  - *Which data have none?* ``cox_none_if_separated``, ``cox_none_any_effects``

- **CoxMixedEffects** (Any that it takes)

  - *Is there a best answer?* ``laplace_best``
  - *Which data have none?* ``cox_none_if_separated``, ``cox_none_any_effects``

- **CrowAMSAA, Duane, CoxLewis and ProportionalIntensityNHPP with one of them, with frailty="gamma"** (Watched from age 0 (for ``CoxLewis`` from any age), the covariates the same all through a cluster)

  - *Is there a best answer?* ``recurrent_none_if_direction``, ``recurrent_shared_best``, ``recurrent_gamma_unbounded``, ``recurrent_cluster_best``, ``recurrent_ends_gamma_iff``
  - *How many peaks?* ``recurrent_many_peaks_process``
  - *Does a climb with halved steps reach it?* ``recurrent_climb_held``
  - *Is the fit in hand it?* ``recurrent_ceiling_of_slopes``

- **The same with frailty="lognormal"** (Watched from age 0 (for ``CoxLewis`` from any age), the covariates the same all through a cluster)

  - *Is there a best answer?* ``recurrent_none_if_direction``, ``recurrent_shared_best``, ``recurrent_cluster_best``
  - *How many peaks?* ``recurrent_many_peaks_process``
  - *Is the fit in hand it?* ``recurrent_ceiling_of_slopes``, ``recurrent_ceiling_plane_of_slopes``
  - *Which data have none?* ``recurrent_lognormal_unbounded``, ``recurrent_ends_lognormal_iff``

- **The same with frailty="inverse_gaussian"** (Watched from age 0 (for ``CoxLewis`` from any age))

  - *Is there a best answer?* ``recurrent_invGauss_iff``
  - *How many peaks?* ``recurrent_many_peaks_process``
  - *Is the fit in hand it?* ``recurrent_ceiling_of_slopes``, ``recurrent_ceiling_plane_of_slopes``

- **CrowAMSAA and Duane with a gamma, log-normal or inverse Gaussian frailty** (No system watched from age 0)

  - *Is the fit in hand it?* ``recurrent_ceiling_of_slopes``, ``recurrent_ceiling_plane_of_slopes``
  - *Which data have none?* ``recurrent_late_none``, ``recurrent_late_highest``

- **Nested gamma frailty (nested=True)** (Watched from age 0 (for ``CoxLewis`` from any age))

  - *Is there a best answer?* ``recurrent_nested_best``
  - *Is the fit in hand it?* ``recurrent_nested_cover``, ``recurrent_nested_cell``, ``recurrent_nested_settled``, ``recurrent_nested_tails``

- **RecurrentCoxFrailty** (Any that it takes)

  - *Is there a best answer?* In part only. Lean has the exact condition for a gamma and a log-normal frailty (``recurrent_cox_gamma_iff``, ``recurrent_cox_lognormal_iff``), and not that it is that of ``AndersenGill``.
  - *How many peaks?* ``recurrent_many_peaks_cox``

- **CauseSpecificFrailty** (Any that it takes)

  - *Is there a best answer?* ``recurrent_causes_best``
  - *Is the fit in hand it?* ``recurrent_ceiling_of_slopes``

- **JointFrailty, log-normal, without covariates** (Watched from age 0, every unit's terminal event seen)

  - *Is there a best answer?* ``recurrent_joint_above``, ``recurrent_joint_best``

Non-parametric curves
---------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - ``KaplanMeier``; ``CompetingRisks`` of failures and running units (its cumulative incidences)
     - Any that they take
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 6 </proofs/nonparametric>`, :doc:`Theorem 7 </proofs/nonparametric>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/nonparametric>`, :doc:`Theorem 7 </proofs/nonparametric>` (by their formula)
     - ``univariate/nonparametric/_npmle_proof.py``, :doc:`proofs/nonparametric`
   * - ``MultiState``
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 8 </proofs/nonparametric>` (by its formula)
     - ``multistate/nonparametric.py``, :doc:`proofs/nonparametric`
   * - ``Turnbull`` with ``turnbull_estimator='Kaplan-Meier'``
     - Without truncation, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/nonparametric>`
     - One, *proven*: :doc:`Theorem 2 </proofs/nonparametric>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/nonparametric>`
     - ``univariate/nonparametric/_npmle_proof.py``, :doc:`proofs/nonparametric`
   * - ``Turnbull`` with ``turnbull_estimator='Kaplan-Meier'``
     - Truncated on one side, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 10 </proofs/nonparametric>`
     - One, *proven*: :doc:`Theorem 14 </proofs/nonparametric>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 14 </proofs/nonparametric>`
     - ``univariate/nonparametric/_npmle_proof.py``, :doc:`proofs/nonparametric`
   * - ``Turnbull`` with ``turnbull_estimator='Kaplan-Meier'``
     - Failures at known times, truncated on both sides
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 11 </proofs/nonparametric>`
     - One, *proven*: :doc:`Theorem 15 </proofs/nonparametric>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 15 </proofs/nonparametric>`
     - ``univariate/nonparametric/_npmle_proof.py``, :doc:`proofs/nonparametric`
   * - ``Turnbull`` with ``turnbull_estimator='Kaplan-Meier'``
     - Truncated on both sides, with censoring, where no simpler sample decides
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 9 </proofs/nonparametric>`, :doc:`Theorem 13 </proofs/nonparametric>`
     - More than one, the most not known, *proven*: :doc:`Theorem 16 </proofs/nonparametric>`
     - Open
     - On request: Up to six different windows, unless the search takes too many steps. It says so too where a better curve is found., *proven*: :doc:`Theorem 31 </proofs/nonparametric>`, :doc:`Theorem 29 </proofs/nonparametric>`
     - ``univariate/nonparametric/_npmle_proof.py``, :doc:`proofs/nonparametric`
   * - ``CompetingRisks`` of interval censored data
     - Any that it takes
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/nonparametric>`
     - One, *proven*: :doc:`Theorem 2 </proofs/nonparametric>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/nonparametric>`
     - ``univariate/competing_risks/nonparametric/_ic_npmle.py``, :doc:`proofs/nonparametric`
   * - ``NelsonAalen``, ``FlemingHarrington``, ``Turnbull`` with either (its default), the mean cumulative functions, ``Dabrowska``, ``RelativeSurvival``
     - Any that they take
     - None
     - --
     - --
     - --
     - --
     -

*What the data need for a best answer to exist*

- **KaplanMeier; CompetingRisks of failures and running units (its cumulative incidences)** (Any that they take)

  - *Exactly when:* (*proven*: :doc:`Theorem 6 </proofs/nonparametric>`, :doc:`Theorem 7 </proofs/nonparametric>`) At no time does every unit being watched fail while another unit enters then or later.
  - *Beside* (*worked out, not checked by Lean*): It is the only best answer up to the last time watched, but at times when nobody is being watched.
  - *Just enough:* ``sp.KaplanMeier.fit([1, 3, 5, 6], tl=[0, 0, 2, 4])``
  - *Just short:* ``sp.KaplanMeier.fit([1, 3, 5, 6], tl=[0, 0, 3, 4])``

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Without truncation, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/nonparametric>`) Nothing.
  - *Beside* (*worked out, not checked by Lean*): The masses of the innermost intervals are the same at every best answer; where inside its interval a mass lies is never determined.
  - *Just enough:* ``sp.Turnbull.fit([4], c=[1], turnbull_estimator="Kaplan-Meier")``
  - *Just short:* 

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Truncated on one side, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 10 </proofs/nonparametric>`) Call a time before the last entry a gap if no unit that had entered by then is known to have outlived it. There is a best answer unless some unit may have failed in a gap and is known to have failed before the latest time that some unit is known to have reached. With a gap that does no such harm there are many best answers. For right truncation read time backwards.
  - *Just enough:* ``sp.Turnbull.fit([1, 3, 5, 6], tl=[0, 0, 2, 4], turnbull_estimator="Kaplan-Meier")``
  - *Just short:* ``sp.Turnbull.fit([1, 3, 5, 6], tl=[0, 0, 3, 4], turnbull_estimator="Kaplan-Meier")``

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Failures at known times, truncated on both sides)

  - *Exactly when:* (*proven*: :doc:`Theorem 11 </proofs/nonparametric>`) Take the times that are linked by units that could have been seen at both, directly or through others. However such a group of times is split in two, some unit that failed in each part could have been seen failing in the other. There is only one best answer exactly when, also, all the times are one group.
  - *Just enough:* ``sp.Turnbull.fit([1, 2, 3], tl=[0, 0, 1], tr=[2, 3, 3], turnbull_estimator="Kaplan-Meier")``
  - *Just short:* ``sp.Turnbull.fit([1, 2, 3], tl=[0, 1, 1], tr=[2, 3, 3], turnbull_estimator="Kaplan-Meier")``

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Truncated on both sides, with censoring, where no simpler sample decides)

  - *Enough:* (*proven*: :doc:`Theorem 9 </proofs/nonparametric>`, :doc:`Theorem 13 </proofs/nonparametric>`) Call a set of times closed if every unit that could have been seen failing in it may have failed in it. Every closed set that is not empty meets every unit's window. No condition on the windows and intervals alone can be exact: the counts can decide.
  - *There is none where:* (*proven*: :doc:`Theorem 27 </proofs/nonparametric>`) At some time every unit that could have been seen failing then may have failed then, and one of them could also have been seen failing at every time at which some other unit may have failed, outside its own interval.

- **CompetingRisks of interval censored data** (Any that it takes)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/nonparametric>`) Nothing.
  - *Beside* (*worked out, not checked by Lean*): Where a failure's cause was not recorded the masses can be shared between the causes in more than one best way.
  - *Just enough:* ``sp.univariate.competing_risks.CompetingRisks.fit([[0, 2]], ["a"])``
  - *Just short:* 

*What Lean has checked*

- **KaplanMeier; CompetingRisks of failures and running units (its cumulative incidences)** (Any that they take)

  - *Is there a best answer?* ``kaplan_meier_iff``, ``aalen_johansen_iff``
  - *Is the fit in hand it?* ``kaplan_meier_best``, ``aalen_johansen_best``

- **MultiState** (Any that it takes)

  - *Is there a best answer?* ``exists_aalen_johansen_states``
  - *Is the fit in hand it?* ``aalen_johansen_states_best``

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Without truncation, any censoring)

  - *Is there a best answer?* ``exists_setBest``
  - *How many peaks?* ``no_lower_peak``
  - *Is the fit in hand it?* ``ceiling``

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Truncated on one side, any censoring)

  - *Is there a best answer?* ``late_no_best_iff``, ``late_not_unique``
  - *How many peaks?* ``one_sided_top_best``
  - *Is the fit in hand it?* ``one_sided_ceiling``, ``one_sided_scaled``

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Failures at known times, truncated on both sides)

  - *Is there a best answer?* ``exact_windowBest_iff``, ``exact_unique_iff``
  - *How many peaks?* ``exact_top_best``
  - *Is the fit in hand it?* ``exact_ceiling``, ``exists_row_across``

- **Turnbull with turnbull_estimator='Kaplan-Meier'** (Truncated on both sides, with censoring, where no simpler sample decides)

  - *Is there a best answer?* ``exists_windowBest``, ``counts_decide_none``, ``counts_decide_some``
  - *How many peaks?* ``NonparametricFourPieces.two_peaks``
  - *Is the fit in hand it?* ``boxes_all``, ``boxes_ceiling``
  - *Which data have none?* ``no_windowBest_of_free``

- **CompetingRisks of interval censored data** (Any that it takes)

  - *Is there a best answer?* ``exists_setBest``
  - *How many peaks?* ``no_lower_peak``
  - *Is the fit in hand it?* ``ceiling``

Recurrent events
----------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - ``PanelCountMCF``, ``CauseSpecificPanelCountMCF``
     - Any that they take
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 18 </proofs/nonparametric>`
     - One, *proven*: :doc:`Theorem 18 </proofs/nonparametric>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 19 </proofs/nonparametric>`
     - ``recurrent/_panel_proof.py``, :doc:`proofs/nonparametric`
   * - ``PanelCountRegression``, ``CauseSpecificPanelCountRegression``
     - Any that they take
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 22 </proofs/nonparametric>`
     - One, *proven*: :doc:`Theorem 23 </proofs/nonparametric>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 25 </proofs/nonparametric>` (but where there are so many events that rounding hides the slopes)
     - ``recurrent/_panel_proof.py``, :doc:`proofs/nonparametric`
   * - ``CrowAMSAA``, ``Duane``, ``CoxLewis``, and ``ProportionalIntensityNHPP`` with one of them as its baseline
     - Failures at known ages, with or without late entry; covariates may change with time
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``utils/intensity_proof.py``, ``recurrent/parametric/nhpp_fitter.py``, :doc:`Parametric Estimation`
   * - ``HPP``, ``ProportionalIntensityHPP``
     - Any but right truncated
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``utils/intensity_proof.py``, ``recurrent/parametric/hpp.py``, :doc:`Parametric Estimation`
   * - ``SplineNHPP``, without covariates or a frailty
     - Any but right truncated, with every system watched from 0
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued*
     - ``recurrent/parametric/spline_nhpp.py``, :doc:`Parametric Estimation`
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``
     - Failures at known times
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/growth>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/growth>`
     - Yes, from a start better than the process that the model tends to, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/growth>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/growth>`, :doc:`Theorem 7 </proofs/growth>`
     - ``recurrent/parametric/_shape_cover.py``, ``recurrent/parametric/_growth_proof.py``, ``recurrent/parametric/software_growth.py``
   * - ``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects``, also on an ``EffortClock``
     - Counts over intervals, alone or with failures at known times
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`
     - More than one, the most not known, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/growth>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/growth>`, :doc:`Theorem 7 </proofs/growth>`
     - ``recurrent/parametric/_shape_cover.py``, ``recurrent/parametric/_growth_proof.py``
   * - ``MusaOkumoto``
     - Any but right truncated
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`
     - More than one, the most not known, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/growth>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/growth>`, :doc:`Theorem 7 </proofs/growth>`
     - ``recurrent/parametric/_shape_cover.py``, ``recurrent/parametric/_growth_proof.py``
   * - ``CrowAMSAA``, ``Duane``, ``CoxLewis``
     - Counts over intervals, alone or with failures at known times
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`
     - More than one, the most not known, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/growth>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/growth>`, :doc:`Theorem 7 </proofs/growth>`
     - ``recurrent/parametric/_shape_cover.py``, ``recurrent/parametric/_growth_proof.py``
   * - ``LittlewoodVerrall``
     - Any that it takes
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 17 </proofs/growth>`, :doc:`Theorem 19a </proofs/growth>`
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 17 </proofs/growth>`, :doc:`Theorem 18 </proofs/growth>` (all but some with gaps a thousand times as long as others)
     - ``recurrent/software/_gap_cover.py``
   * - ``InflectionS``
     - Any but right truncated
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/growth>`
     - Open
     - Open
     - On request: most, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/growth>`, :doc:`Theorem 11 </proofs/growth>`
     - ``recurrent/parametric/_inflection_cover.py``
   * - ``ChangePoint`` of ``GoelOkumoto`` or ``CoxLewis``
     - One system's failures at known times; ``tau`` given or estimated
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/growth>`
     - Open
     - Open
     - At the fit; on request: with ``tau`` estimated, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/growth>`, :doc:`Theorem 13 </proofs/growth>`, :doc:`Theorem 14 </proofs/growth>` (with ``tau`` given)
     - ``recurrent/parametric/_change_point_proof.py``
   * - ``ChangePoint`` of ``YamadaDelayedS`` or ``RayleighDefects``
     - One system's failures at known times; ``tau`` given or estimated
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 15b </proofs/growth>`
     - Open
     - Open
     - On request: all, *worked out, not checked by Lean*: :doc:`Theorem 15a </proofs/growth>`, :doc:`Theorem 15b </proofs/growth>`
     - ``recurrent/parametric/_rising_change_proof.py``
   * - ``ChangePoint``: other models, several systems, or counts
     - ``tau`` given or estimated
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``recurrent/parametric/clocks.py``
   * - ``LloydLipow``
     - Failures and trials by stage
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/growth>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/growth>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 20 </proofs/growth>`
     - ``recurrent/_stage_proof.py``
   * - ``CrowAMSAADiscrete``
     - Failures and trials by configuration
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 21 </proofs/growth>`
     - Open
     - Open
     - On request: most, *worked out, not checked by Lean*: :doc:`Theorem 22 </proofs/growth>` (where every trial of a configuration failed the fit itself is shown to be the best)
     - ``recurrent/discrete_growth.py``, ``recurrent/_stage_proof.py``
   * - ``GompertzGrowth``, ``ModifiedGompertzGrowth``
     - Failures and trials by stage
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``JelinskiMoranda``
     - Any that it takes
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``recurrent/software/jelinski_moranda.py``, :doc:`Parametric Estimation`
   * - ``CauseSpecificNHPP``, ``CauseSpecificProportionalIntensity``
     - Any that they take
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (where the fit of each cause is, in the rows above)
     - ``utils/maximum_check.py``, ``utils/intensity_proof.py``, :doc:`Parametric Estimation`
   * - ``AndersenGill``, ``PrenticeWilliamsPeterson``, ``WeiLinWeissfeld``, ``CauseSpecificAndersenGill``
     - Any that they take
     - Partial likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </proofs/cox>`, :doc:`Theorem 4 </proofs/cox>`
     - One, or a whole line, plane or space of values that are equally good, where some combination of the covariates tells nothing, *proven*: :doc:`Theorem 2 </proofs/cox>`, :doc:`Theorem 4 </proofs/cox>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 7 </proofs/cox>`, :doc:`Theorem 8 </proofs/cox>`
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``GhoshLin``
     - Any that it takes
     - Partial likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (with the weights of the units that had the terminal event held as estimated)
     - ``recurrent/regression/ghosh_lin.py``, :doc:`Parametric Estimation`
   * - ``GeneralizedOneRenewal``, ``ProportionalIntensityG1Renewal``
     - A Weibull, Exponential or Rayleigh life; without covariates also a LogNormal or LogLogistic
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/repair>`
     - One, *proven*: :doc:`Theorem 1 </proofs/repair>`
     - Yes, *argued*
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/repair>`
     - ``recurrent/renewal/_g1_proof.py``, ``recurrent/renewal/_no_maximum.py``
   * - ``GeneralizedRenewal`` (Kijima I and II), ``ARA``
     - A Weibull or Rayleigh life; an Exponential, for which every repair is as good
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/repair>`, :doc:`Theorem 4 </proofs/repair>`, :doc:`Theorem 5 </proofs/repair>`, :doc:`Theorem 18 </proofs/repair>`
     - More than one, the most not known, *proven*: :doc:`Theorem 6 </proofs/repair>`
     - Open
     - At the fit; on request: any number of rows, *proven*: :doc:`Theorem 8 </proofs/repair>`, :doc:`Theorem 9 </proofs/repair>`, :doc:`Theorem 10 </proofs/repair>`, :doc:`Theorem 11 </proofs/repair>`, :doc:`Theorem 14 </proofs/repair>`, :doc:`Theorem 15 </proofs/repair>`, :doc:`Theorem 18 </proofs/repair>` (up to 20 rows (Kijima) or 40 (``ARA``))
     - ``recurrent/renewal/_repair_ceiling.py``, ``recurrent/renewal/_repair_proof.py``
   * - ``ProportionalIntensityRenewal``, ``ProportionalIntensityARA``
     - A Weibull life (with covariates that only name groups: as the row above)
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/repair>`, :doc:`Theorem 4 </proofs/repair>`, :doc:`Theorem 5 </proofs/repair>`
     - More than one, the most not known, *argued*
     - Open
     - On request: one covariate that is a number, for most data, *proven*: :doc:`Theorem 13 </proofs/repair>`, :doc:`Theorem 5 </proofs/general_prover>`, :doc:`Theorem 1 </proofs/general_prover>` (one covariate that is a number: on request)
     - ``recurrent/renewal/_repair_boxes.py``, ``recurrent/renewal/_no_maximum.py``
   * - ``ARI``, ``ProportionalIntensityARI``
     - Any of its baselines
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 12 </proofs/repair>`
     - More than one, the most not known, *argued*
     - Open
     - On request: without covariates, with ones that name groups, or with one that is a number, *proven*: :doc:`Theorem 13 </proofs/repair>`, :doc:`Theorem 5 </proofs/general_prover>`, :doc:`Theorem 1 </proofs/general_prover>`
     - ``recurrent/renewal/_ari_proof.py``
   * - ``GeneralizedOneRenewal``, ``GeneralizedRenewal``, ``ARA``, and with covariates
     - Any other life
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``recurrent/renewal/_g1_proof.py``, ``recurrent/renewal/_repair_proof.py``, :doc:`proofs/repair`

*What the data need for a best answer to exist*

- **PanelCountMCF, CauseSpecificPanelCountMCF** (Any that they take)

  - *Exactly when:* (*proven*: :doc:`Theorem 18 </proofs/nonparametric>`) Nothing.
  - *Beside* (*worked out, not checked by Lean*): With how='MLE' the mean at an inspection that found nothing, of a unit that goes on, can be anything between its neighbours.
  - *Just enough:* ``sp.recurrent.PanelCountMCF.fit([3], [0])``
  - *Just short:* 

- **PanelCountRegression, CauseSpecificPanelCountRegression** (Any that they take)

  - *Enough:* (*proven*: :doc:`Theorem 22 </proofs/nonparametric>`) Some unit counted an event, and no combination of the covariates (that differs between units) puts every unit that has counted an event at or above all the units inspected with it or after it. For a model of several causes, of the counts of each.
  - *There is none where:* (*proven*: :doc:`Theorem 22 </proofs/nonparametric>`) Some units had counted an event by the last inspection of a unit that never counted one, and such a combination puts it strictly below all of them. With any other such combination there may be best answers, but then without end: no single best fit, and such data are refused too.
  - *Just enough:* ``sp.recurrent.PanelCountRegression.fit([5] * 4, [0, 1, 0, 1], [1, 1, 0, 0], i=[1, 2, 3, 4])``
  - *Just short:* ``sp.recurrent.PanelCountRegression.fit([5] * 4, [0, 1, 0, 1], [0, 1, 0, 1], i=[1, 2, 3, 4])``

- **CrowAMSAA, Duane, CoxLewis, and ProportionalIntensityNHPP with one of them as its baseline** (Failures at known ages, with or without late entry; covariates may change with time)

  - *Exactly when:* (*argued*) The events are not all at the latest age that any system was watched to. For ``CoxLewis``, nor all at the earliest age watched. For the other two, where no system was watched from 0, the events' mean log age is above sum(log(end)^2 - log(start)^2) / (2 sum(log(end) - log(start))) over the stretches watched. With covariates, also no combination of them that separates the events, as a group without an event does.
  - *Just enough:* ``sp.recurrent.CrowAMSAA.fit([3, 8])``, ``sp.recurrent.CoxLewis.fit([3, 8])``
  - *Just short:* ``sp.recurrent.CrowAMSAA.fit([8, 8])``, ``sp.recurrent.CoxLewis.fit([8, 8])``, ``sp.recurrent.CrowAMSAA.fit([4, 5, 90], c=[0, 0, 1], tl=3)``, ``sp.recurrent.ProportionalIntensityNHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2], c=[0, 0, 1])``

- **HPP, ProportionalIntensityHPP** (Any but right truncated)

  - *Exactly when:* (*argued*) At least one event. With covariates, also no combination of them that separates the events, as a group without an event does.
  - *Just enough:* ``sp.recurrent.HPP.fit([5])``, ``sp.recurrent.ProportionalIntensityHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2])``
  - *Just short:* ``sp.recurrent.HPP.fit([5], c=[1])``, ``sp.recurrent.ProportionalIntensityHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2], c=[0, 0, 1])``

- **GoelOkumoto, YamadaDelayedS, RayleighDefects** (Failures at known times)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/growth>`) The failures come earlier, on average, than the process that the model tends to would put them over the time watched. For one system watched from 0 to T, their mean time is below T / 2 for ``GoelOkumoto`` and 2 T / 3 for ``YamadaDelayedS``, and the mean of its square below T^2 / 2 for ``RayleighDefects``. For stretches watched from s to e, those are sum(e^2 - s^2) / (2 sum(e - s)), 2 sum(e^3 - s^3) / (3 sum(e^2 - s^2)) and sum(e^4 - s^4) / (2 sum(e^2 - s^2)).
  - *Just enough:* ``sp.recurrent.GoelOkumoto.fit([1, 2, 3, 10])``, ``sp.recurrent.YamadaDelayedS.fit([3, 4, 5, 10])``, ``sp.recurrent.RayleighDefects.fit([3, 4, 5, 10])``
  - *Just short:* ``sp.recurrent.GoelOkumoto.fit([1, 8, 9, 10])``, ``sp.recurrent.YamadaDelayedS.fit([1, 8, 9, 10])``, ``sp.recurrent.RayleighDefects.fit([1, 8, 9, 10])``

- **GoelOkumoto, YamadaDelayedS and RayleighDefects, also on an EffortClock** (Counts over intervals, alone or with failures at known times)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`) The same, with an event that was counted over an interval taken at the mean time that the limiting process would give it there (the middle of the interval, for ``GoelOkumoto``); and some event counted in an interval that does not begin where the first watch does. Where all systems were watched over the same time that is exact. On an ``EffortClock``, with the effort spent in place of the time.
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`, :doc:`Theorem 8 </proofs/growth>`) Every event was counted in the first interval watched; or no curve is as likely as the process that the model tends to, which is tested over all of them.

- **MusaOkumoto** (Any but right truncated)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`) Some curve is at least as likely as a constant rate; as a rate that falls as 1 / t, where no system was watched from 0; and as one that does it all at once, where every event was counted in an interval from 0. It is tested against them. For failures at known times it is enough that their mean time is below that of a constant rate over the time watched (T / 2 for one system watched from 0 to T) and, where no system was watched from 0, that their mean of 1 / t is below sum(1 / s - 1 / e) / sum(log(e / s)), over the stretches from s to e.
  - *Just enough:* ``sp.recurrent.MusaOkumoto.fit([1, 2, 3, 10])``
  - *Just short:* ``sp.recurrent.MusaOkumoto.fit([1, 8, 9, 10])``

- **CrowAMSAA, Duane, CoxLewis** (Counts over intervals, alone or with failures at known times)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`) Some event was counted in an interval that begins after the first watch does, and some in one that ends before the last does. For ``CrowAMSAA`` and ``Duane``, some system was watched from 0 as well; where none was, some curve has to be more likely than a rate that falls as 1 / t, which is tested over all of them.
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/growth>`) Every event was counted in the first interval watched, or in the last.

- **LittlewoodVerrall** (Any that it takes)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 17 </proofs/growth>`, :doc:`Theorem 19a </proofs/growth>`) The gaps are more scattered than exponential times whose mean changes steadily. With the best such means m_i, the squares of gap / m_i have a mean above 2, where the test ended at a failure (else sum(r^2) / 2 is above the sum of r over the gaps, r^2 with the time since the last failure as well). And, where the test ended at a failure, the likelihood is not higher still as psi falls to 0 at the next one, as it is for gaps that shrink to nothing.
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 16 </proofs/growth>`, :doc:`Theorem 19 </proofs/growth>`) Fewer than two failures, or two at one time; or no model is as likely as those exponential times, or as the limit in which psi is 0 at the next failure, which is tested over all of them.

- **InflectionS** (Any but right truncated)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/growth>`) Some curve is more likely than all that the model only tends to: a rate that falls as 1 / (k + t)^2 (a constant one among them), one that rises exponentially, and a jump. So the failures either thin out faster than 1 / (k + t)^2, or come faster at first and then thin out.
  - *There is none where:* (*argued*) No curve is as likely as the best of those, which ``maximum_exists`` tests.
  - *Just enough:* ``sp.recurrent.InflectionS.fit([4, 9, 12, 14, 17, 19, 21, 24, 28, 35, 40], c=[0] * 10 + [1])``
  - *Just short:* ``sp.recurrent.InflectionS.fit([0.5, 4.25, 5], c=[0, 0, 1])``

- **ChangePoint of GoelOkumoto or CoxLewis** (One system's failures at known times; ``tau`` given or estimated)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/growth>`) Failures on both sides of the change (three different times on each, where ``tau`` is estimated: the estimate is defined so). For ``CoxLewis`` also, one of them before the change and not at it, and that is all. For ``GoelOkumoto``, at the best change of a constant rate, n1^2 u1 + n2^2 u2 is below (n1^2 + n2^2) / 2, with n1 failures before it and n2 after, and u1 and u2 how far on average they are through their part of the test, from 0 to 1.
  - *There is none where:* (*argued*) For ``GoelOkumoto``: no curve is as likely as a constant rate that changes, which is tested over all of them.

- **ChangePoint of YamadaDelayedS or RayleighDefects** (One system's failures at known times; ``tau`` given or estimated)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 15b </proofs/growth>`) Failures up to the change and after it (three different times on each side, where ``tau`` is estimated). And, at the best change of a rate in proportion to time, the failures come earlier on that rate's own clock than it expects: with the clock at 1 at the end of the test, their mean place is below 2 / 3 (``YamadaDelayedS``), or the mean of its square below 1 / 2 (``RayleighDefects``), for a test watched from 0.
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 15b </proofs/growth>`) No curve is as likely as a rate in proportion to time that changes its pace, which is tested over all of them.

- **LloydLipow** (Failures and trials by stage)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/growth>`) Nothing more than the fit asks: its parameters are a closed set.

- **CrowAMSAADiscrete** (Failures and trials by configuration)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 21 </proofs/growth>`) A failure after the first configuration, and one before the last.
  - *Just enough:* ``sp.recurrent.CrowAMSAADiscrete.fit([1, 1, 0], [5, 5, 5])``
  - *Just short:* ``sp.recurrent.CrowAMSAADiscrete.fit([2, 0, 0], [5, 5, 5])``, ``sp.recurrent.CrowAMSAADiscrete.fit([0, 0, 2], [5, 5, 5])``

- **JelinskiMoranda** (Any that it takes)

  - *Exactly when:* (*argued*) The n failures come early enough in the test: their mean time is below (n + 1) T / (2 n), with T the length of the test.
  - *Just enough:* ``sp.recurrent.JelinskiMoranda.fit([1, 2, 3, 10])``, ``sp.recurrent.JelinskiMoranda.fit([3, 10], c=[0, 1])``
  - *Just short:* ``sp.recurrent.JelinskiMoranda.fit([1, 8, 9, 10])``

- **CauseSpecificNHPP, CauseSpecificProportionalIntensity** (Any that they take)

  - *Exactly when:* (*argued*) What the fit of each cause needs by itself, in the rows above.

- **AndersenGill, PrenticeWilliamsPeterson, WeiLinWeissfeld, CauseSpecificAndersenGill** (Any that they take)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </proofs/cox>`, :doc:`Theorem 4 </proofs/cox>`) What ``CoxPH`` needs, of the start-stop rows.

- **GeneralizedOneRenewal, ProportionalIntensityG1Renewal** (A Weibull, Exponential or Rayleigh life; without covariates also a LogNormal or LogLogistic)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/repair>`) The times between failures that ended in one are not told apart from those that did not by how many failures came before them (as they are where no item failed twice), nor by that and the covariates; and no repair makes every one that ended in a failure the same stretched life, with none that did not running longer. (An Exponential or Rayleigh needs the first alone.)
  - *Just enough:* ``sp.GeneralizedOneRenewal.fit([10, 20, 40], c=[0, 0, 1])``
  - *Just short:* ``sp.GeneralizedOneRenewal.fit([4, 6, 7])``, ``sp.GeneralizedOneRenewal.fit([3, 10, 5, 10], i=[1, 1, 2, 2], c=[0, 1, 0, 1])``

- **GeneralizedRenewal (Kijima I and II), ARA** (A Weibull or Rayleigh life; an Exponential, for which every repair is as good)

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/repair>`, :doc:`Theorem 4 </proofs/repair>`, :doc:`Theorem 5 </proofs/repair>`, :doc:`Theorem 18 </proofs/repair>`) No item failed twice at one time, and no repair would put every failure at one age with no item watched to a higher one. For Kijima I and II also: some values of the parameters are at least as likely as the best law of constant rates, one for the first time to failure and another after a repair (Kijima I), or one multiplied by the same number at every repair (Kijima II); where no item failed twice, a renewal process with a hazard that does not fall has to be as likely as the first times to failure can be under one that does not rise. For a Rayleigh life with no two failures at one time nothing is needed.
  - *Just enough:* ``sp.GeneralizedRenewal.fit([10, 20, 40], c=[0, 0, 1])``, ``sp.ARA.fit([10, 40], c=[0, 1])``, ``sp.ARA.fit([0.3, 0.5, 0.7], i=[1, 1, 2], c=[0, 0, 1])``
  - *Just short:* ``sp.ARA.fit([0.3, 0.5])``, ``sp.GeneralizedRenewal.fit([0.3, 0.5])``, ``sp.GeneralizedRenewal.fit([10, 40], c=[0, 1])``, ``sp.ARA.fit([5, 5, 7, 9, 12], i=[1, 1, 2, 3, 4], c=[0, 0, 0, 0, 1])``

- **ProportionalIntensityRenewal, ProportionalIntensityARA** (A Weibull life (with covariates that only name groups: as the row above))

  - *Exactly when:* (*proven*: :doc:`Theorem 3 </proofs/repair>`, :doc:`Theorem 4 </proofs/repair>`, :doc:`Theorem 5 </proofs/repair>`) As the row above, with the age, and the rates, of each item times a factor that its covariates give; and no combination of the covariates separates the items that failed from the others, as a group without a failure does.

- **ARI, ProportionalIntensityARI** (Any of its baselines)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 12 </proofs/repair>`) Some failure came before the last age that any item was watched to. With covariates: some failure came before the last age that its own item was watched to (or these ages are not explained by the covariates), and no combination of the covariates separates the items that failed from the others. A constant baseline needs the last alone.
  - *Just enough:* ``sp.ARI.fit([9, 9, 8, 9], i=[1, 1, 2, 2], c=[0, 0, 0, 1])``
  - *Just short:* ``sp.ARI.fit([9, 9, 9, 7], i=[1, 1, 2, 3], c=[0, 0, 0, 1])``

- **GeneralizedOneRenewal, GeneralizedRenewal, ARA, and with covariates** (Any other life)

  - *There is none where:* (*argued*) One repair puts every failure at one age, and no item was watched to a higher one (for ``GeneralizedOneRenewal``: as in its row above). ``GeneralizedRenewal`` with a LogNormal or LogLogistic life: every item that failed did so first after the same time, and none ran longer without a failure (Kijima I; for Kijima II also few later failures). So Kijima I never has a best fit of these two to one item.

*What Lean has checked*

- **PanelCountMCF, CauseSpecificPanelCountMCF** (Any that they take)

  - *Is there a best answer?* ``exists_panelBest``
  - *How many peaks?* ``panel_no_lower_peak``
  - *Is the fit in hand it?* ``panel_ceiling``

- **PanelCountRegression, CauseSpecificPanelCountRegression** (Any that they take)

  - *Is there a best answer?* ``slopes_bounded_iff``
  - *How many peaks?* ``slopes_peak_best``
  - *Is the fit in hand it?* ``slopes_fit_in_hand``
  - *Which data have none?* ``slopes_none_of_behind``, ``slopes_ray_of_ahead``

- **AndersenGill, PrenticeWilliamsPeterson, WeiLinWeissfeld, CauseSpecificAndersenGill** (Any that they take)

  - *Is there a best answer?* ``cox_best_answers``, ``fits_by_cause``
  - *How many peaks?* ``cox_best_answers``, ``fits_by_cause``
  - *Is the fit in hand it?* ``ceiling_rows``, ``ceiling_ties``, ``exact_fit_in_hand``

- **GeneralizedOneRenewal, ProportionalIntensityG1Renewal** (A Weibull, Exponential or Rayleigh life; without covariates also a LogNormal or LogLogistic)

  - *Is there a best answer?* ``repair_g1_best``, ``repair_g1_unique``
  - *How many peaks?* ``repair_g1_no_other_peak``
  - *Is the fit in hand it?* ``repair_g1_ceiling``, ``repair_g1_held_ceiling``

- **GeneralizedRenewal (Kijima I and II), ARA** (A Weibull or Rayleigh life; an Exponential, for which every repair is as good)

  - *Is there a best answer?* ``repair_ara_weibull``, ``repair_ara_rayleigh``, ``repair_kijima_weibull``, ``repair_once_weibull``, ``repair_exponential``, ``kijima_best_iff_rayleigh``, ``rayleigh_ties_best``
  - *How many peaks?* ``repair_two_peaks_ara``, ``repair_two_peaks_kijima``
  - *Is the fit in hand it?* ``RepairCells.cell_ceiling``, ``cells_ceiling``, ``repair_tail_ceiling``, ``repair_tail_way``, ``repair_two_together``, ``repair_falls_best``, ``exponential_height``, ``repair_tail_rayleigh``

- **ProportionalIntensityRenewal, ProportionalIntensityARA** (A Weibull life (with covariates that only name groups: as the row above))

  - *Is there a best answer?* ``repair_ara_weibull``, ``repair_kijima_weibull``, ``repair_once_weibull``
  - *Is the fit in hand it?* ``repair_boxes``, ``repair_boxes_age``, ``outside_large_power``, ``outside_large_cox``, ``outside_small_power``, ``outside_small_cox``, ``outside_coefficient``, ``outside_coefficient_below``, ``outside_large_shape``, ``outside_small_shape``, ``ranges_hold_value``, ``proven_states``

- **ARI, ProportionalIntensityARI** (Any of its baselines)

  - *Is there a best answer?* In part only. Lean has it (``repair_ari``, ``repair_ari_constant``) but for a failure at the age 0 under a ``CoxLewis``.
  - *Is the fit in hand it?* ``repair_boxes_ari``, ``outside_large_power``, ``outside_large_cox``, ``outside_small_power``, ``outside_small_cox``, ``outside_coefficient``, ``outside_coefficient_below``, ``outside_large_shape``, ``outside_small_shape``, ``ranges_hold_value``, ``proven_states``

Competing risks and multi-state
-------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - ``ParametricCompetingRisks``, ``ParametricCompetingRisksRegression``, ``ParametricMultiState``, ``ParametricMultiStateRegression``
     - Fitted a cause or a transition at a time
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (where the fit of each part is, in the rows above)
     - ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``ParametricCompetingRisks``
     - Interval or left censored, every cause Exponential, or every one Rayleigh
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/multistate>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/multistate>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/multistate>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/multistate>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``utils/constant_rates_proof.py``, ``univariate/competing_risks/_constant_rates.py``
   * - ``ParametricCompetingRisksRegression``
     - Interval or left censored, every cause Exponential (or every one Rayleigh) with proportional hazards or accelerated life, the cause of every window known
     - Likelihood
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/multistate>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/multistate>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/multistate>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``utils/constant_rates_proof.py``, ``univariate/competing_risks/_constant_rates.py``
   * - ``ParametricCompetingRisks``
     - Interval or left censored, two causes or more, a cause with a shape of its own
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/multistate>`, :doc:`Theorem 20 </proofs/multistate>`, :doc:`Theorem 25 </proofs/multistate>`, :doc:`Theorem 26 </proofs/multistate>`
     - Open
     - Open
     - On request: two causes, every cause known, no late entry (gives up on some), *worked out, not checked by Lean*: :doc:`Theorem 22 </proofs/multistate>`, :doc:`Theorem 23 </proofs/multistate>`
     - ``univariate/competing_risks/_alone.py``, ``univariate/competing_risks/_shape_ratio_proof.py``
   * - ``ParametricCompetingRisksRegression``
     - Interval or left censored, any other
     - Likelihood
     - Open
     - Open
     - Open
     - On request: two causes, every cause known, no late entry, covariates that act linearly (gives up on some), *worked out, not checked by Lean*: :doc:`Theorem 22 </proofs/multistate>`, :doc:`Theorem 23 </proofs/multistate>`
     - ``univariate/competing_risks/_shape_ratio_proof.py``
   * - ``ParametricMultiState``
     - Moves known only to lie between two times, constant hazards
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 17 </proofs/multistate>`
     - More than one, the most not known, *proven*: :doc:`Theorem 17 </proofs/multistate>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 17 </proofs/multistate>`
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/multistate>`, :doc:`Theorem 17 </proofs/multistate>` (up to three states tied by such moves)
     - ``multistate/_unknown_times_proof.py``
   * - ``ParametricMultiState``
     - Units seen only because they reached a state in time, constant hazards, one way there
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 18 </proofs/multistate>`
     - One, *proven*: :doc:`Theorem 18 </proofs/multistate>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 18 </proofs/multistate>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (a best hazard that is not 0)
     - ``multistate/_truncated_times_proof.py``
   * - ``ParametricMultiState``, ``ParametricPanelMultiState``
     - Units that leave one state for good, by several ways with a shape each: moves known only to lie between two times, or visits
     - Likelihood
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/multistate>`, :doc:`Theorem 20 </proofs/multistate>`, :doc:`Theorem 25 </proofs/multistate>`, :doc:`Theorem 26 </proofs/multistate>`
     - Open
     - Open
     - On request: two ways, no late entry (gives up on some), *worked out, not checked by Lean*: :doc:`Theorem 22 </proofs/multistate>`, :doc:`Theorem 23 </proofs/multistate>`
     - ``multistate/_answers.py``, ``univariate/competing_risks/_alone.py``, ``univariate/competing_risks/_shape_ratio_proof.py``
   * - ``ParametricMultiState``, ``ParametricMultiStateRegression``
     - Moves between two times, or units seen only because they reached a state, any other: with covariates, shapes or several ways
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``PanelMultiState``
     - Every move into a state that is never left
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 5 </proofs/multistate>`
     - One, but for the rates out of a state in which no gap starts, which are free, *proven*: :doc:`Theorem 1 </proofs/multistate>`, :doc:`Theorem 5 </proofs/multistate>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/multistate>`
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/multistate>`, :doc:`Theorem 5 </proofs/multistate>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``multistate/_constant_rates.py``, ``utils/constant_rates_proof.py``
   * - ``PanelMultiState``
     - No state that can be come back to
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 7 </proofs/multistate>`, :doc:`Theorem 8 </proofs/multistate>`
     - More than one, the most not known, *proven*: :doc:`Theorem 14 </proofs/multistate>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 14 </proofs/multistate>`
     - At the fit; on request: healthy, ill and dead, *proven*: :doc:`Theorem 6 </proofs/multistate>`, :doc:`Theorem 15 </proofs/multistate>`, :doc:`Theorem 16 </proofs/multistate>` (where the rates give the shares of the moves seen)
     - ``multistate/_constant_rates.py``, ``multistate/_illness_proof.py``
   * - ``PanelMultiState``
     - Two states, each left for the other, visits at equal gaps, with visits to each state that are followed by another
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 9 </proofs/multistate>`
     - One, *proven*: :doc:`Theorem 9 </proofs/multistate>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/multistate>`
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/multistate>`
     - ``multistate/_constant_rates.py``
   * - ``PanelMultiState``
     - Two states, each left for the other, visits at any gaps
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 10 </proofs/multistate>`, :doc:`Theorem 13 </proofs/multistate>`
     - No limit, *proven*: :doc:`Theorem 11 </proofs/multistate>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 11 </proofs/multistate>`
     - On request: most data; the cover can give up, *worked out, not checked by Lean*: :doc:`Theorem 12 </proofs/multistate>`
     - ``multistate/_two_way_proof.py``
   * - ``PanelMultiStateRegression``
     - Every move into a state that is never left, no move seen across a change of the rates
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/multistate>`, :doc:`Theorem 5 </proofs/multistate>`
     - One, *proven*: :doc:`Theorem 3 </proofs/multistate>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/multistate>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``multistate/_constant_rates.py``, ``utils/constant_rates_proof.py``
   * - ``CompetingRisksProportionalHazards``, ``FineGray``, with strata, late entry and weights
     - Any that they take
     - Partial likelihood
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/cox>`
     - One, or a whole line, plane or space of values that are equally good, where some combination of the covariates tells nothing, *proven*: :doc:`Theorem 4 </proofs/cox>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 7 </proofs/cox>`, :doc:`Theorem 8 </proofs/cox>`
     - ``univariate/competing_risks/regression/fine_gray.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``MultiStateProportionalHazards``
     - Any that it takes
     - Partial likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </proofs/cox>`, :doc:`Theorem 4 </proofs/cox>`
     - One, or a whole line, plane or space of values that are equally good, where some combination of the covariates tells nothing, *proven*: :doc:`Theorem 2 </proofs/cox>`, :doc:`Theorem 4 </proofs/cox>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 7 </proofs/cox>`, :doc:`Theorem 8 </proofs/cox>`
     - ``univariate/regression/proportional_hazards/cox_ph.py``, :doc:`Parametric Estimation`
   * - ``DiscreteTimeCompetingRisks``, ``DiscreteTimeMultiState``
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/competing_risks/regression/_no_maximum.py``, :doc:`Parametric Estimation`
   * - ``CompetingRisksFrailty``, every cause a Weibull or an Exponential
     - Failures and right censored rows; where every cause is an Exponential also late entry with entry_selects="units"
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 3 </proofs/frailty>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 9 </proofs/frailty>`, :doc:`Theorem 10 </proofs/frailty>` (up to 400 rows times causes in the fit; model.maximum_check() for more)
     - ``univariate/regression/frailty/_variance_proof.py``, ``univariate/regression/frailty/_on_request.py``
   * - ``CompetingRisksFrailty`` with another baseline, or with late entry
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``PanelMultiState``, ``PanelMultiStateRegression``, ``ParametricPanelMultiState``, ``ParametricPanelMultiStateRegression``
     - Any other: states with a way back, covariates and moves out of a state that is moved into, a distribution for each move
     - Likelihood
     - Open
     - More than one, the most not known, *proven*: :doc:`Theorem 11 </proofs/multistate>`, :doc:`Theorem 14 </proofs/multistate>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 11 </proofs/multistate>`
     - Open
     - ``multistate/_constant_rates.py``
   * - ``PanelMultiState``, ``PanelMultiStateRegression``
     - States that can be recorded wrongly: two states that can be exchanged have every peak twice
     - Likelihood
     - Open
     - More than one, the most not known, *proven*: :doc:`Theorem 24 </proofs/multistate>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 24 </proofs/multistate>`
     - Open
     -

*What the data need for a best answer to exist*

- **ParametricCompetingRisks, ParametricCompetingRisksRegression, ParametricMultiState, ParametricMultiStateRegression** (Fitted a cause or a transition at a time)

  - *Exactly when:* (*argued*) What the fit of each cause or transition needs by itself, in the rows above, where the units that left another way count as still running.
  - *Just enough:* ``sp.ParametricCompetingRisks.fit([4, 5, 6, 7], ["a", "a", "b", "b"], dist=sp.Weibull)``
  - *Just short:* ``sp.ParametricCompetingRisks.fit([4, 5, 7], ["a", "a", "b"], dist=sp.Weibull)``

- **ParametricCompetingRisks** (Interval or left censored, every cause Exponential, or every one Rayleigh)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/multistate>`) Some unit is known to have run for some time without a failure: one found working before it failed, one that failed at a known age, or one still running.
  - *Just enough:* ``sp.ParametricCompetingRisks.fit([[0, 1], [0, 2], [1, 1]], ["a", "b", None], c=[2, 2, 1], dist=sp.Exponential)``
  - *Just short:* ``sp.ParametricCompetingRisks.fit([[0, 1], [0, 2]], ["a", "b"], c=[2, 2], dist=sp.Exponential)``

- **ParametricCompetingRisksRegression** (Interval or left censored, every cause Exponential (or every one Rayleigh) with proportional hazards or accelerated life, the cause of every window known)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/multistate>`) No way to move the coefficients of all causes at once so that no unit becomes less likely and one becomes more so. For a covariate that marks two groups: in each group a failure from each cause, and in each group a unit known to have run for some time.
  - *Just enough:* ``sp.ParametricCompetingRisksRegression.fit([[1, 2], [2, 3], [1, 2], [2, 3]], [[0], [0], [1], [1]], ["a", "b", "a", "b"], c=[2, 2, 2, 2], model=sp.ExponentialPH)``
  - *Just short:* ``sp.ParametricCompetingRisksRegression.fit([[1, 2], [2, 3], [1, 2], [2, 3]], [[0], [0], [1], [1]], ["a", "b", "a", "a"], c=[2, 2, 2, 2], model=sp.ExponentialPH)``

- **ParametricCompetingRisks** (Interval or left censored, two causes or more, a cause with a shape of its own)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/multistate>`, :doc:`Theorem 20 </proofs/multistate>`, :doc:`Theorem 25 </proofs/multistate>`, :doc:`Theorem 26 </proofs/multistate>`) The law of each cause has a location and a slope (a Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel or GumbelLEV), or is an Exponential or a Rayleigh. Take each cause by itself, its own failures as they are and every other unit as still running when it was last seen working. The cause then needs a failure at a known age, or in a window that opens after the start, and no one age may fit every one of these units, and no unit entered after the start.
  - *There is none where:* (*argued*) Every failure from a cause was in windows that all open at one age, by when every other unit was last known to be working and every other cause's window had ended; or at one known age that every unit allows; or, where no unit entered after the start: one age is inside the window of every unit; or every unit was seen at one age only, and none is running, or some law can begin before the window; or, of two causes, all the failures of one were in the last window, by the opening of which every other unit was last known to be working or had failed, but for those that failed in that same window
  - *Just enough:* ``sp.ParametricCompetingRisks.fit([[1, 2], [2, 4], [3, 3], [5, 6], [6, 6], [7, 9], [9, 9]], ["a", "b", "a", "b", "b", "a", None], c=[2, 2, 0, 2, 0, 2, 1], dist=sp.Weibull)``
  - *Just short:* ``sp.ParametricCompetingRisks.fit([[1, 2], [3, 4], [5, 6]], ["a", "a", "b"], c=[2, 2, 2], dist=sp.Weibull)``

- **ParametricMultiState** (Moves known only to lie between two times, constant hazards)

  - *Enough:* (*proven*: :doc:`Theorem 17 </proofs/multistate>`) In every state that is left, some unit is known to have spent some time.

- **ParametricMultiState** (Units seen only because they reached a state in time, constant hazards, one way there)

  - *Enough:* (*proven*: :doc:`Theorem 18 </proofs/multistate>`) Every move was made by one unit more than those that had to make it to be seen.

- **ParametricMultiState, ParametricPanelMultiState** (Units that leave one state for good, by several ways with a shape each: moves known only to lie between two times, or visits)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/multistate>`, :doc:`Theorem 20 </proofs/multistate>`, :doc:`Theorem 25 </proofs/multistate>`, :doc:`Theorem 26 </proofs/multistate>`) What ``ParametricCompetingRisks`` needs of the same units, each way out as a cause.
  - *There is none where:* (*argued*) It is so for ``ParametricCompetingRisks``
  - *Just enough:* ``sp.ParametricMultiState.fit([[1, 2], [2, 4], [3, 3], [5, 6], [6, 6], [7, 9], [9, 9]], ["b", "d", "b", "d", "d", "b", None], ["a"] * 7, dist=sp.Weibull)``
  - *Just short:* ``sp.ParametricMultiState.fit([[1, 2], [3, 4], [5, 6]], ["b", "b", "d"], ["a"] * 3, dist=sp.Weibull)``

- **PanelMultiState** (Every move into a state that is never left)

  - *Exactly when:* (*proven*: :doc:`Theorem 5 </proofs/multistate>`) In every state that a unit was seen to leave, some unit was seen to stay from one visit to the next, or left it at a known time.
  - *Just enough:* ``sp.PanelMultiState.fit([0, 1, 0, 2, 0, 1], ["a", "a", "a", "d", "a", "w"], [0, 0, 1, 1, 2, 2], transitions=[("a", "d"), ("a", "w")])``
  - *Just short:* ``sp.PanelMultiState.fit([0, 2, 0, 1], ["a", "d", "a", "w"], [0, 0, 1, 1], transitions=[("a", "d"), ("a", "w")])``

- **PanelMultiState** (No state that can be come back to)

  - *Enough:* (*proven*: :doc:`Theorem 7 </proofs/multistate>`, :doc:`Theorem 8 </proofs/multistate>`) Every state that is left was seen at some visit that is not its unit's first, with no move at a known time and no change of the rates.
  - *There is none where:* (*argued*) No visit but a unit's first saw a state that is left only for final states, and a unit must have left it
  - *Just enough:* ``sp.PanelMultiState.fit([0, 1, 0, 1, 0, 1], ["a", "a", "a", "b", "b", "d"], [0, 0, 1, 1, 2, 2], transitions=[("a", "b"), ("a", "d"), ("b", "d")])``
  - *Just short:* ``sp.PanelMultiState.fit([0, 1, 0, 1, 0, 1], ["a", "a", "a", "d", "b", "d"], [0, 0, 1, 1, 2, 2], transitions=[("a", "b"), ("a", "d"), ("b", "d")])``

- **PanelMultiState** (Two states, each left for the other, visits at equal gaps, with visits to each state that are followed by another)

  - *Exactly when:* (*proven*: :doc:`Theorem 9 </proofs/multistate>`) The share of the units found in the other state at the next visit, from the one state and from the other, add to less than 1.
  - *Just enough:* ``sp.PanelMultiState.fit([0, 1, 0, 1, 0, 1], ["a", "b", "a", "a", "b", "b"], [0, 0, 1, 1, 2, 2], transitions=[("a", "b"), ("b", "a")])``
  - *Just short:* ``sp.PanelMultiState.fit([0, 1, 0, 1, 0, 1], ["a", "b", "a", "b", "b", "b"], [0, 0, 1, 1, 2, 2], transitions=[("a", "b"), ("b", "a")])``

- **PanelMultiState** (Two states, each left for the other, visits at any gaps)

  - *Enough:* (*proven*: :doc:`Theorem 10 </proofs/multistate>`, :doc:`Theorem 13 </proofs/multistate>`) After the shortest gap the units found in the state they were in, each counted with the odds of being found in the other, outnumber those that moved.
  - *There is none where:* (*argued*) Every visit after a unit's first saw the same state, and a unit moved
  - *Just enough:* ``sp.PanelMultiState.fit([0, 1, 0, 1, 0, 2], ["a", "b", "a", "a", "b", "b"], [0, 0, 1, 1, 2, 2], transitions=[("a", "b"), ("b", "a")])``
  - *Just short:* ``sp.PanelMultiState.fit([0, 1, 0, 2], ["a", "b", "b", "b"], [0, 0, 1, 1], transitions=[("a", "b"), ("b", "a")])``

- **PanelMultiStateRegression** (Every move into a state that is never left, no move seen across a change of the rates)

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/multistate>`, :doc:`Theorem 5 </proofs/multistate>`) No way to move the coefficients so that no unit becomes less likely and one becomes more so. For a covariate that marks two groups: in each group every move seen, and a unit seen to stay.

- **CompetingRisksProportionalHazards, FineGray, with strata, late entry and weights** (Any that they take)

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/cox>`) What ``CoxPH`` needs, of each cause. For ``FineGray`` the units that failed of another cause stay at risk to the end.
  - *Just enough:* ``sp.FineGray.fit([1, 2, 3, 4], [[0], [1], [0], [1]], ["a", "a", "a", "b"], event="a")``
  - *Just short:* ``sp.FineGray.fit([1, 2, 3, 4], [[1], [1], [0], [0]], ["a", "a", "b", "b"], event="a")``

- **MultiStateProportionalHazards** (Any that it takes)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </proofs/cox>`, :doc:`Theorem 4 </proofs/cox>`) What ``CoxPH`` needs, of the stacked transitions.

- **CompetingRisksFrailty, every cause a Weibull or an Exponential** (Failures and right censored rows; where every cause is an Exponential also late entry with entry_selects="units")

  - *Enough:* (*proven*: :doc:`Theorem 3 </proofs/frailty>`) For each cause, what its own fit without a frailty needs, the failures from other causes read as units still running; and for each cause with a Weibull baseline a group in which a unit failed from that cause before the group's last age, that no combination of the covariates moves to the end of its group. (An early failure from another cause is not enough.)
  - *There is none where:* (*proven*: :doc:`Theorem 4 </proofs/frailty>`) Every cause a Weibull, every failure of every group at the last age of its group, and two or more together in some group. A peak at a usual variance is kept, as a local maximum with a warning; without one the data are refused.
  - *Just enough:* ``sp.CompetingRisksFrailty.fit([5, 8, 9, 9], None, ['a', 'b', None, None], groups=[0, 0, 0, 1])``
  - *Just short:* ``sp.CompetingRisksFrailty.fit([5, 5, 8, 8, 9], None, ['a', 'b', 'a', 'b', None], groups=[0, 0, 1, 1, 2])``

*What Lean has checked*

- **ParametricCompetingRisks** (Interval or left censored, every cause Exponential, or every one Rayleigh)

  - *Is there a best answer?* In part only. Lean has it for Exponentials (``causes_constant_best_iff``, ``causes_one_zero_slope``). That a Rayleigh is an Exponential of the squares of the ages is on paper.
  - *How many peaks?* In part only. Lean has it for Exponentials (``causes_constant_best_iff``, ``causes_one_zero_slope``). That a Rayleigh is an Exponential of the squares of the ages is on paper.
  - *Is the fit in hand it?* In part only. Lean has it for Exponentials (``causes_ceiling``). That a Rayleigh is an Exponential of the squares of the ages is on paper.

- **ParametricCompetingRisksRegression** (Interval or left censored, every cause Exponential (or every one Rayleigh) with proportional hazards or accelerated life, the cause of every window known)

  - *Is there a best answer?* In part only. Lean has it for Exponentials (``causes_covariates_best_iff``). That a Rayleigh is an Exponential of the squares of the ages is on paper.
  - *How many peaks?* In part only. Lean has it for Exponentials (``causes_covariates_concave``). That a Rayleigh is an Exponential of the squares of the ages is on paper.
  - *Is the fit in hand it?* In part only. Lean has it for Exponentials (``causes_covariates_concave``, ``ceiling_of_slopes``, ``FirstPageCeiling.fit_gap``). That a Rayleigh is an Exponential of the squares of the ages is on paper.

- **ParametricCompetingRisks** (Interval or left censored, two causes or more, a cause with a shape of its own)

  - *Is there a best answer?* In part only. Lean has that this is enough (``causes_best_of_alone``), and the data that have none (``causes_none_one_age``, ``gathering_none_after_look``, ``causes_none_flat``, ``causes_none_at_once``, ``causes_none_stretched``, ``looked_once_none``, ``one_window_none``, ``gathering_none_last_window``) but for the first two kinds where that cause has a Beta, a Beta4 or a Uniform, and for one look where a law has an offset.
  - *Is the fit in hand it?* In part only. Lean has the ceiling over a range of ratios (``ratio_range_above``, ``ratio_range_concave``, ``ratio_range_multiplier``) and next to the fit (``near_fit_window``, ``near_fit_verified``), and not the numbers that go into them: integrals taken by quadrature, some with nothing added for its error.

- **ParametricCompetingRisksRegression** (Interval or left censored, any other)

  - *Is the fit in hand it?* In part only. Lean has the ceiling over a range of ratios (``ratio_range_above``, ``ratio_range_concave``, ``ratio_range_multiplier``) and next to the fit (``near_fit_window``, ``near_fit_verified``), and not the numbers that go into them: integrals taken by quadrature, some with nothing added for its error.

- **ParametricMultiState** (Moves known only to lie between two times, constant hazards)

  - *Is there a best answer?* ``intervals_best_exists``
  - *How many peaks?* ``intervals_one_peak``, ``intervals_two_best``
  - *Does a climb with halved steps reach it?* In part only. Lean has two best answers, one as good as the other (``intervals_two_best``), and not a peak that is lower.
  - *Is the fit in hand it?* ``causes_ceiling``, ``intervals_split``, ``intervals_box_near``, ``intervals_box_any``

- **ParametricMultiState** (Units seen only because they reached a state in time, constant hazards, one way there)

  - *Is there a best answer?* ``reached_best_exists``, ``reached_only_best``
  - *How many peaks?* ``reached_concave``, ``reached_only_best``
  - *Is the fit in hand it?* ``reached_concave``, ``ceiling_of_slopes``, ``FirstPageCeiling.fit_gap``

- **ParametricMultiState, ParametricPanelMultiState** (Units that leave one state for good, by several ways with a shape each: moves known only to lie between two times, or visits)

  - *Is there a best answer?* In part only. Lean has that this is enough (``causes_best_of_alone``), and the data that have none (``causes_none_one_age``, ``gathering_none_after_look``, ``causes_none_flat``, ``causes_none_at_once``, ``causes_none_stretched``, ``looked_once_none``, ``one_window_none``, ``gathering_none_last_window``) but for the first two kinds where that cause has a Beta, a Beta4 or a Uniform, and for one look where a law has an offset.
  - *Is the fit in hand it?* In part only. Lean has the ceiling over a range of ratios (``ratio_range_above``, ``ratio_range_concave``, ``ratio_range_multiplier``) and next to the fit (``near_fit_window``, ``near_fit_verified``), and not the numbers that go into them: integrals taken by quadrature, some with nothing added for its error.

- **PanelMultiState** (Every move into a state that is never left)

  - *Is there a best answer?* ``visits_final_best_iff``
  - *How many peaks?* ``causes_one_zero_slope``, ``visits_final_unseen_zero``, ``visits_final_free``
  - *Is the fit in hand it?* ``causes_ceiling``, ``visits_final_best_iff``

- **PanelMultiState** (No state that can be come back to)

  - *Is there a best answer?* ``visits_no_return_best_exists``, ``records_none_first_visits``
  - *How many peaks?* ``illness_best_exists``, ``illness_two_best``
  - *Does a climb with halved steps reach it?* In part only. Lean has two best answers, one as good as the other (``illness_two_best``), and not a peak that is lower.
  - *Is the fit in hand it?* ``visits_shares_ceiling``, ``illness_box_near``, ``illness_box_sizes``, ``illness_box_one``, ``illness_box_second``, ``illness_box_last``, ``illness_box_rate``, ``illness_box_density``, ``illness_box_density_split``, ``illness_box_density_far``

- **PanelMultiState** (Two states, each left for the other, visits at equal gaps, with visits to each state that are followed by another)

  - *Is there a best answer?* ``two_way_one_length``
  - *How many peaks?* ``two_way_one_length``
  - *Is the fit in hand it?* ``visits_shares_ceiling``

- **PanelMultiState** (Two states, each left for the other, visits at any gaps)

  - *Is there a best answer?* ``two_way_best_iff``, ``two_way_best_of_shortest``, ``two_way_none_same_end``, ``two_way_none``
  - *How many peaks?* ``two_way_many_peaks``, ``two_way_two_best``
  - *Does a climb with halved steps reach it?* In part only. Lean has that there can be any number of peaks (``two_way_many_peaks``), and not that one of them is lower.
  - *Is the fit in hand it?* In part only. Lean has the three ceilings (``two_way_ceiling_range``, ``two_way_ceiling_above``, ``two_way_ceiling_below``), and not the search in them for the highest point in the share.

- **PanelMultiStateRegression** (Every move into a state that is never left, no move seen across a change of the rates)

  - *Is there a best answer?* ``causes_covariates_best_iff``, ``visits_final_best_iff``
  - *How many peaks?* ``causes_covariates_concave``
  - *Is the fit in hand it?* ``causes_covariates_concave``, ``ceiling_of_slopes``, ``FirstPageCeiling.fit_gap``

- **CompetingRisksProportionalHazards, FineGray, with strata, late entry and weights** (Any that they take)

  - *Is there a best answer?* ``fits_by_cause``, ``fits_fine_gray``, ``fits_fine_gray_weights``
  - *How many peaks?* ``fits_by_cause``, ``fits_fine_gray``
  - *Is the fit in hand it?* ``ceiling_rows``, ``ceiling_ties``, ``ceiling_shared``, ``exact_fit_in_hand``

- **MultiStateProportionalHazards** (Any that it takes)

  - *Is there a best answer?* ``cox_best_answers``, ``fits_by_cause``
  - *How many peaks?* ``cox_best_answers``, ``fits_by_cause``
  - *Is the fit in hand it?* ``ceiling_rows``, ``ceiling_ties``, ``exact_fit_in_hand``

- **CompetingRisksFrailty, every cause a Weibull or an Exponential** (Failures and right censored rows; where every cause is an Exponential also late entry with entry_selects="units")

  - *Is there a best answer?* ``FrailtyEnd.gamma_best``
  - *Is the fit in hand it?* ``FrailtyLevels.gamma_split``, ``gammaC_concave``, ``gammaP_convex``, ``gamma_end``, ``gamma_end_sharp``, ``frailty_near_zero``, ``FrailtyLevels.gamma_ceiling``, ``regions_cover``
  - *Which data have none?* ``frailty_unbounded``

- **PanelMultiState, PanelMultiStateRegression, ParametricPanelMultiState, ParametricPanelMultiStateRegression** (Any other: states with a way back, covariates and moves out of a state that is moved into, a distribution for each move)

  - *How many peaks?* ``two_way_many_peaks``, ``illness_two_best``
  - *Does a climb with halved steps reach it?* In part only. Lean has that there can be any number of peaks (``two_way_many_peaks``), and not that one of them is lower.

- **PanelMultiState, PanelMultiStateRegression** (States that can be recorded wrongly: two states that can be exchanged have every peak twice)

  - *How many peaks?* ``hidden_states_every_peak_twice``
  - *Does a climb with halved steps reach it?* In part only. Lean has that every peak has a twin as high as itself (``hidden_states_every_peak_twice``), and not a peak that is lower.

Copulas and other multivariate models
-------------------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/copulas>`, :doc:`Theorem 2 </proofs/copulas>`
     - More than one, the most not known, but for the independence copula, which has nothing to fit; at most two for the Gaussian with every row seen in both series, *proven*: :doc:`Theorem 4 </proofs/copulas>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 4 </proofs/copulas>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/copulas>` (most data, where the fits of the margins are verified too)
     - :doc:`proofs/copulas`, ``multivariate/parametric/copula/_proof.py``, ``multivariate/parametric/copula/_powers.py``, ``multivariate/parametric/copula/_existence.py``, :doc:`Parametric Estimation`
   * - The Clayton, Gumbel, Frank and Joe copulas of more series
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/copulas>`
     - More than one, the most not known, *proven*: :doc:`Theorem 4 </proofs/copulas>`
     - No, *proven*: :doc:`Theorem 4 </proofs/copulas>`
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/copulas>` (up to some hundreds of rows, each seen or left censored in every series, where the fits of the margins are verified too; other data with ``maximum_check()``, most of them for three series)
     - :doc:`proofs/copulas`, ``multivariate/parametric/copula/_proof_nd.py``, ``multivariate/parametric/copula/_curvature_nd.py``
   * - The Gaussian copula of more series
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 6 </proofs/copulas>`
     - More than one, the most not known, and one best answer where the fit is verified, *proven*: :doc:`Theorem 6 </proofs/copulas>`, :doc:`Theorem 7 </proofs/copulas>`
     - No, *argued*
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/copulas>`, :doc:`Theorem 7 </proofs/copulas>`, :doc:`Theorem 8 </proofs/copulas>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (every row seen in every series, or all but about one in twenty, without windows, where the fits of the margins are verified too)
     - :doc:`proofs/copulas`, ``multivariate/parametric/copula/_proof.py``, ``multivariate/parametric/copula/_proof_gaussian.py``
   * - ``CopulaRegression``
     - ``how="IFM"``, given the fitted regressions: one dependence for every row
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/copulas>`, :doc:`Theorem 2 </proofs/copulas>`
     - More than one, the most not known, *proven*: :doc:`Theorem 4 </proofs/copulas>`
     - No, *proven*: :doc:`Theorem 4 </proofs/copulas>`
     - Open
     - :doc:`proofs/copulas`, ``multivariate/parametric/copula/_proof.py``, ``multivariate/parametric/copula/_existence.py``, ``multivariate/parametric/copula/_proof_dependence.py``
   * - The Clayton, Gumbel, Joe and AMH copulas of two series, with margins of one kind of law (Weibull or Gumbel; Normal or LogNormal; Logistic or LogLogistic; GumbelLEV), and the Frank and Gaussian with the second or third
     - ``how="MLE"``, margins and copula fitted together; any censoring
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 14 </proofs/copulas>`
     - Open
     - Open
     - Open
     - :doc:`proofs/copulas`, ``multivariate/parametric/copula/_existence.py``
   * - The Student-t copula
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - None on some data, *proven*: :doc:`Theorem 9 </proofs/copulas>`, :doc:`Theorem 15 </proofs/copulas>`
     - More than one, the most not known, with the degrees of freedom held; not known with both free, *argued*
     - Open
     - Open
     - :doc:`proofs/copulas`, ``multivariate/parametric/copula/_existence.py``
   * - ``Vine``
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Open
     - More than one, the most not known, *proven*: :doc:`Theorem 4 </proofs/copulas>`
     - No, *proven*: :doc:`Theorem 4 </proofs/copulas>`
     - Open
     - :doc:`proofs/copulas`, ``multivariate/parametric/copula/_proof.py``
   * - ``CopulaRegression``, and the copulas that no row above has
     - ``how="MLE"``, margins and dependence fitted together
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``BivariateTurnbull``
     - Any that it takes
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/nonparametric>`
     - One, *proven*: :doc:`Theorem 2 </proofs/nonparametric>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 3 </proofs/nonparametric>` (where the search ends within 0.000001 of the maximum)
     - ``multivariate/nonparametric/bivariate_turnbull.py``, :doc:`Multivariate Modelling with SurPyval`

*What the data need for a best answer to exist*

- **The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series** (``how="IFM"``, given the fitted margins)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/copulas>`, :doc:`Theorem 2 </proofs/copulas>`) One row that perfect dependence rules out. Turn each age into its fitted probability: the two series may not agree, in every row, with being at one and the same probability. A row seen in both at two different probabilities is enough, and so is one seen at 0.9 in one series whose other is known to be below 0.5. The Frank and the Gaussian, which reach perfect opposites too, need also a row that rules out probabilities that add up to 1. A rotation turns the one into the other. The AMH and the independence copula need nothing.
  - *Just enough:* ``sp.multivariate.Clayton.fit([[1, 2, 3], [1, 3, 2]], margins=[sp.KaplanMeier] * 2)``, ``sp.multivariate.Gumbel.fit([[1, 2, 3], [1, 3, 2]], margins=[sp.KaplanMeier] * 2)``, ``sp.multivariate.Frank.fit([[1, 2, 3], [1, 3, 2]], margins=[sp.KaplanMeier] * 2)``
  - *Just short:* ``sp.multivariate.Clayton.fit([[1, 2, 3], [1, 2, 3]], margins=[sp.KaplanMeier] * 2)``, ``sp.multivariate.Gumbel.fit([[1, 2, 3], [1, 2, 3]], margins=[sp.KaplanMeier] * 2)``, ``sp.multivariate.Frank.fit([[1, 2, 3], [1, 2, 3]], margins=[sp.KaplanMeier] * 2)``

- **The Clayton, Gumbel, Frank and Joe copulas of more series** (``how="IFM"``, given the fitted margins)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/copulas>`) One row that perfect dependence rules out: the series may not agree, in every row, with being all at one and the same fitted probability. A row seen in two series at two different probabilities is enough.
  - *Just enough:* ``sp.multivariate.Clayton.fit([[1, 2, 3], [1, 2, 3], [1, 3, 2]], margins=[sp.KaplanMeier] * 3)``
  - *Just short:* ``sp.multivariate.Clayton.fit([[1, 2, 3], [1, 2, 3], [1, 2, 3]], margins=[sp.KaplanMeier] * 3)``

- **The Gaussian copula of more series** (``how="IFM"``, given the fitted margins)

  - *Enough:* (*proven*: :doc:`Theorem 6 </proofs/copulas>`) As many rows seen in every series as there are series, whose normal scores do not all lie in one plane through the origin (with parametric margins, any that many different rows).

- **CopulaRegression** (``how="IFM"``, given the fitted regressions: one dependence for every row)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/copulas>`, :doc:`Theorem 2 </proofs/copulas>`) As for the copulas of two series, each age at its row's own covariates.
  - *Just enough:* ``sp.multivariate.CopulaRegression.fit([[9, 8, 1, 8], [1, 2, 9, 2]], c=[[0, 0, 1, 0], [1, 1, 0, -1]], copula=sp.multivariate.Clayton, margins=[sp.Weibull] * 2, how='IFM')``
  - *Just short:* ``sp.multivariate.CopulaRegression.fit([[9, 8, 1, 2], [1, 2, 9, 8]], c=[[0, 0, 1, 1], [1, 1, 0, 0]], copula=sp.multivariate.Clayton, margins=[sp.Weibull] * 2, how='IFM')``

- **The Clayton, Gumbel, Joe and AMH copulas of two series, with margins of one kind of law (Weibull or Gumbel; Normal or LogNormal; Logistic or LogLogistic; GumbelLEV), and the Frank and Gaussian with the second or third** (``how="MLE"``, margins and copula fitted together; any censoring)

  - *Enough:* (*proven*: :doc:`Theorem 14 </proofs/copulas>`) Of the rows seen in both series, more than half off any one line: plot them, on a log scale for the laws of a log life, and no line may hold half of them or more. Five rows, no three on a line, are enough; three rows never are.
  - *There is none where:* (*argued*) Two rows, which margins can put at one probability in both series; and some data of three rows, as the log ages (0, 0), (1, 1) and (2, 2.05) with a Clayton and Weibull margins.

- **The Student-t copula** (``how="IFM"``, given the fitted margins)

  - *There is none where:* (*proven*: :doc:`Theorem 9 </proofs/copulas>`, :doc:`Theorem 15 </proofs/copulas>`) Of two series, the rows at one fitted probability in both outnumber all that perfect dependence rules out; or every row is likeliest at perfect dependence. Refused.

- **BivariateTurnbull** (Any that it takes)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/nonparametric>`) Nothing.
  - *Beside* (*worked out, not checked by Lean*): The probabilities can differ between best answers, and the model says where.
  - *Just enough:* ``sp.multivariate.BivariateTurnbull.fit([[1.0, 2.0], [2.0, 1.0]])``
  - *Just short:* 

*What Lean has checked*

- **The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series** (``how="IFM"``, given the fitted margins)

  - *Is there a best answer?* ``clayton_best_iff``, ``CopulasBest.gumbel_best_iff``, ``joe_best_iff``, ``frank_two_best_iff``, ``gauss_best_iff``, ``amh_best``
  - *How many peaks?* ``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``, ``four_c_frank_two``, ``four_c_gauss``, ``four_c_amh``, ``gauss_two_peaks``
  - *Does a climb with halved steps reach it?* In part only. Lean has a peak that is lower for a Clayton, a Gumbel, a Joe and a Frank from independence on (``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``), and for the others two answers that are equally good.
  - *Is the fit in hand it?* In part only. Lean has that the most that is found so is a ceiling (``copulas_ceiling``), and what goes into it past the last cell; not the formulas of the second derivatives in the cells.

- **The Clayton, Gumbel, Frank and Joe copulas of more series** (``how="IFM"``, given the fitted margins)

  - *Is there a best answer?* ``clayton_best_iff``, ``CopulasBest.gumbel_best_iff``, ``joe_best_iff``, ``frank_best_iff``
  - *How many peaks?* ``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``
  - *Does a climb with halved steps reach it?* ``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``
  - *Is the fit in hand it?* In part only. Lean has that the most that is found so is a ceiling (``copulas_ceiling``), and what goes into it past the last cell; not the formulas of the second derivatives in the cells.

- **The Gaussian copula of more series** (``how="IFM"``, given the fitted margins)

  - *Is there a best answer?* ``six``
  - *How many peaks?* ``CopulasSixPeaks.six_two_best``, ``seven_one``
  - *Is the fit in hand it?* In part only. Lean has it where every row is seen in every series (``six``, ``fit_convex``, ``seven_bowl``, ``seven_one``, ``ceiling_of_slopes``, ``FirstPageCeiling.fit_gap``). For rows with a series censored it has the steps (``eight``, ``step_one``, ``step_two``, ``step_three``), and not two numbers that go into them: an integral over several series, and slopes taken as differences.

- **CopulaRegression** (``how="IFM"``, given the fitted regressions: one dependence for every row)

  - *Is there a best answer?* ``clayton_best_iff``, ``CopulasBest.gumbel_best_iff``, ``joe_best_iff``, ``frank_two_best_iff``, ``gauss_best_iff``, ``amh_best``
  - *How many peaks?* ``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``, ``four_c_frank_two``, ``four_c_gauss``, ``four_c_amh``
  - *Does a climb with halved steps reach it?* ``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``

- **The Clayton, Gumbel, Joe and AMH copulas of two series, with margins of one kind of law (Weibull or Gumbel; Normal or LogNormal; Logistic or LogLogistic; GumbelLEV), and the Frank and Gaussian with the second or third** (``how="MLE"``, margins and copula fitted together; any censoring)

  - *Is there a best answer?* ``fourteen_clayton``, ``fourteen_gumbel``, ``fourteen_joe``, ``fourteen_amh``, ``fourteen_frank``, ``fourteen_gauss``, ``fourteen_one_turned``

- **The Student-t copula** (``how="IFM"``, given the fitted margins)

  - *Is there a best answer?* ``student_unbounded``, ``student_none``, ``student_none_opposite``, ``student_best``, ``student_or_gauss``, ``student_limit``

- **Vine** (``how="IFM"``, given the fitted margins)

  - *How many peaks?* ``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``, ``four_c_frank_two``, ``four_c_gauss``, ``four_c_amh``
  - *Does a climb with halved steps reach it?* ``four_c_clayton``, ``four_c_gumbel``, ``four_c_joe``, ``four_c_frank``

- **BivariateTurnbull** (Any that it takes)

  - *Is there a best answer?* ``exists_setBest``
  - *How many peaks?* ``no_lower_peak``
  - *Is the fit in hand it?* ``ceiling``

Degradation and joint models
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - ``GammaProcess``
     - Without stresses, no increment of 0
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/degradation_joint>`
     - One, *proven*: :doc:`Theorem 2 </proofs/degradation_joint>`
     - Yes, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/degradation_joint>`
     - At the fit, *proven*: :doc:`Theorem 4 </proofs/degradation_joint>` (readings with less than about 1e-5 of noise leave too few digits)
     - ``degradation/_process_proof.py``
   * - ``GammaProcess``
     - Without stresses, some increments of 0
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/degradation_joint>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 7 </proofs/degradation_joint>` (with maximum_check())
     - ``degradation/_process_proof.py``, ``degradation/_zero_proof.py``
   * - ``GammaProcess``
     - With stresses
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/degradation_joint>`
     - More than one, the most not known, *proven*: :doc:`Theorem 2 </proofs/degradation_joint>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/degradation_joint>`
     - At the fit, *proven*: :doc:`Theorem 5 </proofs/degradation_joint>`, :doc:`Theorem 6 </proofs/degradation_joint>` (with maximum_check(), without increments of 0; one or two covariates, and most data with three)
     - ``degradation/_process_proof.py``
   * - ``GammaProcess``
     - Read off a gauge (``gauge=``)
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``WienerProcess``
     - Without stresses
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 8 </proofs/degradation_joint>`
     - One, *proven*: :doc:`Theorem 9 </proofs/degradation_joint>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 8 </proofs/degradation_joint>`, :doc:`Lemma 6 </proofs/degradation_joint>`
     - ``degradation/process_models.py``, ``degradation/_process_proof.py``
   * - ``WienerProcess``
     - With stresses
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 8 </proofs/degradation_joint>`
     - More than one, the most not known, *proven*: :doc:`Theorem 9 </proofs/degradation_joint>`
     - No, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/degradation_joint>`
     - At the fit, *proven*: :doc:`Theorem 10 </proofs/degradation_joint>` (one covariate; more with maximum_check())
     - ``degradation/_process_proof.py``
   * - ``DestructiveDegradation``
     - A Normal, LogNormal, Logistic, Gumbel or GumbelLEV response, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 11 </proofs/degradation_joint>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 11 </proofs/degradation_joint>`
     - Yes, from any start, or, with only censored readings, from one better than every flat law, *proven*: :doc:`Theorem 4 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 11 </proofs/degradation_joint>`
     - At the fit, *proven*: :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 11 </proofs/degradation_joint>`
     - ``degradation/_destructive_proof.py``
   * - ``DestructiveDegradation``
     - A Weibull or LogLogistic response
     - Likelihood
     - Enough, *proven*: :doc:`Theorem 12 </proofs/degradation_joint>`, :doc:`Theorem 26 </proofs/degradation_joint>`
     - One, for readings at just two times, *proven*: :doc:`Theorem 12 </proofs/degradation_joint>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (readings at just two times)
     - ``degradation/_destructive_proof.py``
   * - ``DestructiveDegradation``
     - Any other response, such as a Gamma
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - Joint models of a marker and a life
     - Any that they take
     - Likelihood
     - None on some data, *proven*: :doc:`Theorem 18 </proofs/degradation_joint>`, :doc:`Theorem 19 </proofs/degradation_joint>`, :doc:`Theorem 22 </proofs/degradation_joint>`, :doc:`Theorem 23 </proofs/degradation_joint>`, :doc:`Theorem 25 </proofs/degradation_joint>`
     - Open
     - Open
     - Open
     - ``univariate/joint/_exists.py``, ``univariate/joint/joint_ph.py``

*What the data need for a best answer to exist*

- **GammaProcess** (Without stresses, no increment of 0)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/degradation_joint>`) At least two increments (between readings of one unit, or of several) with different rates: the change over the time it took. One unit read three times does, or two units read twice.
  - *Just enough:* ``sp.degradation.GammaProcess.fit([0, 1, 2], [0, 1, 3], [1, 1, 1], 20)``, ``sp.degradation.GammaProcess.fit([0, 1, 0, 2], [0, 1, 0, 3], [1, 1, 2, 2], 20)``
  - *Just short:* ``sp.degradation.GammaProcess.fit([0, 1], [0, 1], [1, 1], 20)``, ``sp.degradation.GammaProcess.fit([0, 1, 3], [0, 0.1, 0.3], [1, 1, 1], 20)``

- **GammaProcess** (Without stresses, some increments of 0)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/degradation_joint>`) Two increments that are not 0 with different rates; or, where those all have one rate, some increment of 0 over a time in which that rate gives more than the resolution.
  - *Just enough:* ``sp.degradation.GammaProcess.fit([0, 1, 2, 4], [0, 1, 1, 4], [1, 1, 1, 1], 20)``, ``sp.degradation.GammaProcess.fit([0, 1, 3], [0, 1, 1], [1, 1, 1], 20)``
  - *Just short:* ``sp.degradation.GammaProcess.fit([0, 1, 2], [0, 1, 1], [1, 1, 1], 20)``

- **GammaProcess** (With stresses)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/degradation_joint>`) Increments at more different stresses than there are covariates, none of these a mix of the others. No coefficients that give every increment one rate on the stress clock: with one covariate and two stresses, some stress has increments of two rates. And of increments of 0 (one covariate): the others are at two stresses or more, or those of 0 are at stresses on both sides of the others' one.
  - *Just enough:* ``sp.degradation.GammaProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``
  - *Just short:* ``sp.degradation.GammaProcess.fit([0, 1, 2, 0, 1], [0, 1, 2, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``, ``sp.degradation.GammaProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 0], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``

- **WienerProcess** (Without stresses)

  - *Exactly when:* (*proven*: :doc:`Theorem 8 </proofs/degradation_joint>`) At least two increments (between readings of one unit, or of several) with different rates: the change over the time it took. One unit read three times does, or two units read twice.
  - *There is none where:* (*argued*) A path that does not rise overall has a best answer too, a drift of 0 or below, and is refused as it need not reach the threshold.
  - *Just enough:* ``sp.degradation.WienerProcess.fit([0, 1, 2], [0, 1, 3], [1, 1, 1], 20)``
  - *Just short:* ``sp.degradation.WienerProcess.fit([0, 1, 3], [0, 0.1, 0.3], [1, 1, 1], 20)``

- **WienerProcess** (With stresses)

  - *Exactly when:* (*proven*: :doc:`Theorem 8 </proofs/degradation_joint>`) Increments at more different stresses than there are covariates, none of these a mix of the others, and no coefficients that give every increment one rate on the stress clock. Where some increments are exactly 0 (one covariate): the mean stress of all increments is neither below the least stress at which something moved nor above the greatest.
  - *Just enough:* ``sp.degradation.WienerProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``
  - *Just short:* ``sp.degradation.WienerProcess.fit([0, 1, 2, 0, 1], [0, 1, 2, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``, ``sp.degradation.WienerProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 0], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``

- **DestructiveDegradation** (A Normal, LogNormal, Logistic, Gumbel or GumbelLEV response, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 11 </proofs/degradation_joint>`) For one best answer: three units or more with exact readings, measured at two times or more, that do not all lie on one path. (At a single time a whole line of paths is equally good, and the fit refuses to pick one.) With fewer exact readings, the censored readings must hold the path: moved in any direction for ever, its slope and spread included, it makes some reading less likely.
  - *Just enough:* ``sp.degradation.DestructiveDegradation.fit([1, 1, 2], [9, 7, 8], 2, distribution='Normal')``
  - *Just short:* ``sp.degradation.DestructiveDegradation.fit([1, 1, 1], [9, 7, 8], 2, distribution='Normal')``, ``sp.degradation.DestructiveDegradation.fit([1, 2, 3], [9, 8, 7], 2, distribution='Normal')``

- **DestructiveDegradation** (A Weibull or LogLogistic response)

  - *Enough:* (*proven*: :doc:`Theorem 12 </proofs/degradation_joint>`, :doc:`Theorem 26 </proofs/degradation_joint>`) Three units or more with exact readings, measured at two times or more, that do not all lie on one path; and, at the first time and at the last, one that is not known only to be below a level.
  - *There is none where:* (*argued*) Every exact reading lies on one path, and no censored one speaks against it; the exact readings are at one time, and the others let the path turn about its value there; or, with readings at three times, those at the first or last are all known only to be below a level, and the best path of the others is at 0 there or below.
  - *Just enough:* ``sp.degradation.DestructiveDegradation.fit([1, 1, 2], [9, 7, 8], 2, distribution='Weibull')``
  - *Just short:* ``sp.degradation.DestructiveDegradation.fit([1, 2, 3], [9, 8, 7], 2, distribution='Weibull')``

- **Joint models of a marker and a life** (Any that they take)

  - *There is none where:* (*proven*: :doc:`Theorem 18 </proofs/degradation_joint>`, :doc:`Theorem 19 </proofs/degradation_joint>`, :doc:`Theorem 22 </proofs/degradation_joint>`, :doc:`Theorem 23 </proofs/degradation_joint>`, :doc:`Theorem 25 </proofs/degradation_joint>`) Every item is still running; the hazard's covariates separate the items that failed from the others; one law and the covariates give every failure age exactly; or every item's readings of a marker lie exactly on its path. With a Weibull life of one failure mode and proportional hazards, a straight path whose start and slope are correlated, and the link on the value without a lag, and with no failure known only by an interval, also: twice the failures at the last known age are more than the items that outlived it; or every failure is at one age. And with these or a faster clock, where one age has more failures than the other failures and the items that outlived it together. The fit does not say so yet for these three: its answer is then the best near the data.

*What Lean has checked*

- **GammaProcess** (Without stresses, no increment of 0)

  - *Is there a best answer?* ``gamma_plain_best_iff``
  - *How many peaks?* ``gamma_plain_one_peak``, ``gamma_plain_one_flat``
  - *Does a climb with halved steps reach it?* In part only. Lean has it for a climb in the logs of ``alpha`` and ``beta`` (``gamma_climb_arrives``).
  - *Is the fit in hand it?* ``gamma_plain_ceiling``

- **GammaProcess** (Without stresses, some increments of 0)

  - *Is there a best answer?* ``gamma_plain_best_iff``, ``DegradationGammaBest.gamma_best_iff``
  - *Is the fit in hand it?* ``gamma_zeros_triangle``, ``gamma_zeros_outside``

- **GammaProcess** (With stresses)

  - *Is there a best answer?* ``DegradationGammaBest.gamma_best_iff``
  - *How many peaks?* ``DegradationGammaPeaks.gamma_two_peaks``
  - *Does a climb with halved steps reach it?* In part only. Lean has data with two peaks, both of them best (``DegradationGammaPeaks.gamma_two_peaks``), and not that one can be lower.
  - *Is the fit in hand it?* ``gamma_cover_whole``, ``gamma_cover_outside``

- **WienerProcess** (Without stresses)

  - *Is there a best answer?* ``wiener_best_iff``
  - *How many peaks?* ``wiener_one_peak``
  - *Is the fit in hand it?* ``wiener_best_at_clock``

- **WienerProcess** (With stresses)

  - *Is there a best answer?* ``wiener_best_iff``
  - *How many peaks?* ``wiener_two_peaks``
  - *Does a climb with halved steps reach it?* In part only. Lean has that there can be two peaks (``wiener_two_peaks``), and not that one of them is lower.
  - *Is the fit in hand it?* ``wiener_cover_simplex``, ``wiener_cover_outside``

- **DestructiveDegradation** (A Normal, LogNormal, Logistic, Gumbel or GumbelLEV response, any censoring)

  - *Is there a best answer?* ``breaks_best_iff``, ``breaks_censored_best_iff``, ``breaks_never_single``, ``breaks_two_rows``
  - *How many peaks?* ``breaks_concave``, ``breaks_best_unique``, ``breaks_censored_unique``
  - *Does a climb with halved steps reach it?* ``breaks_climb_arrives``, ``breaks_censored_climb_arrives``
  - *Is the fit in hand it?* ``breaks_concave``, ``FirstPageCeiling.fit_gap``

- **DestructiveDegradation** (A Weibull or LogLogistic response)

  - *Is there a best answer?* ``positive_none_if_path``, ``positive_best_inside``, ``positive_none_if_explained``, ``positive_best_without_end``, ``positive_none_if_turns``, ``positive_three_none``
  - *How many peaks?* ``positive_two_one_peak``

- **Joint models of a marker and a life** (Any that they take)

  - *Is there a best answer?* ``joint_none_without_noise``, ``joint_none_separated``, ``joint_none_one_law``, ``joint_none_last_failed``, ``joint_none_ties``, ``joint_none_one_age``

Other measures
--------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with ``how="MPS"``
     - Failures at two different ages or more, and any censored units, with no window
     - MPS
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/other_measures>`, :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`
     - One, *proven*: :doc:`Theorem 6 </proofs/other_measures>`, :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 5 </proofs/direct_moments_and_spacings>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/other_measures>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 5 </proofs/direct_moments_and_spacings>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - BirnbaumSaunders, with ``how="MPS"``
     - Failures alone, or with censored units, with no window
     - MPS
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (Where there is a best answer)
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Exponential, Rayleigh, with ``how="MPS"``
     - Any with no window
     - MPS
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 8 </proofs/other_measures>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 8 </proofs/other_measures>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/other_measures>`, :doc:`Theorem 8 </proofs/other_measures>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Exponential, Rayleigh, with ``how="MPS"`` and an offset
     - Failures at two different ages or more, and any running units
     - MPS
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/other_measures>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/other_measures>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/other_measures>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Uniform, with ``how="MPS"``
     - Failures alone
     - MPS
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/other_measures>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/other_measures>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/other_measures>`
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Gamma, Gompertz, with ``how="MPS"``
     - Failures at two different ages or more, and any censored units, with no window
     - MPS
     - Enough, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Weibull, LogNormal, LogLogistic, with ``how="MPS"`` and an offset
     - Three different ages or more, with no window
     - MPS
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 11 </proofs/other_measures>`, :doc:`Theorem 12 </proofs/other_measures>`
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 13 </proofs/other_measures>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>` (On request, where there is a best answer (``maximum_check()``, about a second))
     - ``univariate/parametric/fitters/offset_spacings.py``
   * - Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic, LogLogistic, with ``how="MPS"`` and a window
     - One window for all the units, any censored units, with no offset and no parameter held
     - MPS
     - Open
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/direct_moments_and_spacings>`, :doc:`Theorem 10a </proofs/counting_peaks>`, :doc:`Theorem 10b </proofs/counting_peaks>`, :doc:`Theorem 11 </proofs/counting_peaks>`, :doc:`Theorem 13 </proofs/counting_peaks>`, :doc:`Theorem 14 </proofs/counting_peaks>`, :doc:`Theorem 15 </proofs/counting_peaks>`, :doc:`Theorem 4 </proofs/logistic_peaks>`, :doc:`Theorem 5 </proofs/logistic_peaks>`, :doc:`Theorem 6 </proofs/logistic_peaks>`, :doc:`Theorem 7 </proofs/logistic_peaks>`, :doc:`Theorem 8 </proofs/logistic_peaks>` (where the ceiling over all the other laws comes out below the fit, as in a fit by maximum likelihood of the made up rows in that window)
     - ``univariate/parametric/fitters/spacings_in_a_window.py``
   * - The other fits with ``how="MPS"``
     - Other families, windows and options
     - MPS
     - Open
     - Open
     - Open
     - Open
     -
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with ``how="MSE"``
     - The first age is that of a failure, and there are failures at two different ages or more
     - MSE
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 16 </proofs/other_measures>`
     - More than one, the most not known, *argued*
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/other_measures>` (up to 500 plotted ages as it is fitted; more on request)
     - ``univariate/parametric/fitters/squares_proof.py``
   * - Exponential, Rayleigh, with ``how="MSE"``
     - Any that it takes
     - MSE
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 26 </proofs/other_measures>`
     - More than one, the most not known, *argued*
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 18 </proofs/other_measures>`, :doc:`Theorem 26 </proofs/other_measures>`
     - ``univariate/parametric/fitters/squares_proof.py``
   * - Gamma, with ``how="MSE"``
     - The first age is that of a failure, and there are failures at two different ages or more
     - MSE
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 17 </proofs/other_measures>`
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/squares_proof.py``
   * - The other fits with ``how="MSE"``
     - Other families, an offset, and a fixed parameter
     - MSE
     - Open
     - Open
     - Open
     - Open
     -
   * - Normal, Logistic, Gumbel, GumbelLEV, Uniform, LogNormal, Gamma, InverseGaussian, Beta, Weibull, LogLogistic, Exponential, Rayleigh, with ``how="MOM"``
     - Failures
     - MOM
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/direct_moments_and_spacings>`
     - One, *proven*: :doc:`Theorem 4 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/direct_moments_and_spacings>`
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/fitters/moments_proof.py``
   * - BirnbaumSaunders, with ``how="MOM"``
     - Failures
     - MOM
     - Exact condition, *proven*: :doc:`Theorem 4 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/direct_moments_and_spacings>`
     - One, *proven*: :doc:`Theorem 4 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/direct_moments_and_spacings>`
     - Open
     - At the fit, *argued* (Where the moments have a member)
     - ``univariate/parametric/fitters/moments_proof.py``
   * - Weibull, LogNormal, LogLogistic, Gamma, Exponential, Rayleigh, with ``how="MOM"`` and an offset
     - Failures
     - MOM
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/other_measures>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/other_measures>`
     - Open
     - At the fit, *argued* (Where the moments have a member)
     - ``univariate/parametric/fitters/moments_proof.py``
   * - The other fits with ``how="MOM"``
     - Other families, and a fixed parameter
     - MOM
     - Open
     - Open
     - Open
     - Open
     -
   * - Every family with ``how="MPP"``, without an offset
     - Any that it takes
     - MPP
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/other_measures>`
     - One, *proven*: :doc:`Theorem 1 </proofs/other_measures>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 1 </proofs/other_measures>`
     - ``univariate/parametric/fitters/plot_proof.py``
   * - Weibull, LogNormal, LogLogistic, with ``how="MPP"`` and an offset
     - Any that it takes
     - MPP
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/other_measures>`
     - More than one, the most not known, *argued*
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/other_measures>` (where there is a best offset, but for a plot whose best is past the age of a unit found failed earlier)
     - ``univariate/parametric/fitters/plot_proof.py``
   * - ``AdditiveHazards``
     - Any that it takes, without a penalty
     - Estimating equations
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/other_measures>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/other_measures>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/other_measures>`
     - ``univariate/regression/_measure_proof.py``
   * - ``AalenAdditive``
     - Any that it takes, without a penalty
     - Estimating equations
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_measure_proof.py``
   * - ``RankAFT`` with Gehan weights
     - Any that it takes
     - Estimating equations
     - Exact condition, *worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/other_measures>`
     - One, *worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/other_measures>`
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 21 </proofs/other_measures>`
     - ``univariate/regression/_measure_proof.py``, ``univariate/regression/rank_aft/rank_aft.py``
   * - ``QuantileRegression``
     - Any that it takes
     - Estimating equations
     - Open
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 23 </proofs/other_measures>` (at each level that the fit has, given the levels below it)
     - ``univariate/regression/_measure_proof.py``
   * - ``BuckleyJames``
     - Any that it takes
     - Estimating equations
     - Open
     - Open
     - Open
     - At the fit, *argued* (where the fit is at a root, which it says. The equations can have none, or several; no condition on the data is known)
     - ``univariate/regression/_measure_proof.py``
   * - ``CoxAalen``
     - With no additive covariates, or ones that only name groups
     - Estimating equations
     - Exact condition, *argued*
     - One, *worked out, not checked by Lean*: :doc:`Theorem 22 </proofs/other_measures>`
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_measure_proof.py``, ``univariate/regression/cox_aalen/cox_aalen.py``
   * - ``CoxAalen``, and ``RankAFT`` with log-rank weights
     - Other additive covariates; any that it takes
     - Estimating equations
     - Open
     - Open
     - Open
     - Open
     -
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``, ``MusaOkumoto``, ``InflectionS``, ``CrowAMSAA``, ``Duane`` and ``CoxLewis`` with ``how="MSE"``
     - Any that they take
     - MSE
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *worked out, not checked by Lean*: :doc:`Theorem 23 </proofs/growth>` (all but those that a curve fits exactly, or to rounding, and an ``InflectionS`` no closer than c t / (k + t), which warns)
     - ``recurrent/parametric/_shape_cover.py``, ``recurrent/parametric/_inflection_cover.py``
   * - ``DegradationAnalysis``: the paths
     - ``linear``, ``logarithmic``, ``lloyd-lipow``, ``quadratic``
     - MSE
     - Exact condition, *proven*: :doc:`Theorem 13 </proofs/degradation_joint>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 13 </proofs/degradation_joint>`
     - ``degradation/_path_proof.py``
   * - ``DegradationAnalysis``: the paths
     - A spline
     - MSE
     - Enough, *worked out, not checked by Lean*: :doc:`Theorem 13 </proofs/degradation_joint>`
     - Open
     - Open
     - At the fit, *proven*: :doc:`Theorem 13 </proofs/degradation_joint>`
     - ``degradation/_path_proof.py``
   * - ``DegradationAnalysis``: the paths
     - ``exponential``, ``power``
     - MSE
     - Enough, *proven*: :doc:`Theorem 14 </proofs/degradation_joint>`
     - More than one, the most not known, *proven*: :doc:`Theorem 14 </proofs/degradation_joint>`
     - Open
     - Open
     - ``degradation/_path_proof.py``
   * - ``DegradationAnalysis``: the paths
     - ``michaelis-menten``, ``offset-exponential``, ``gompertz``
     - MSE
     - None on some data, *worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/degradation_joint>`
     - Open
     - Open
     - Open
     - ``degradation/_path_proof.py``
   * - ``WeibullAFT``, ``WeibullPH``, with ``how="MOM"``
     - Failures alone, with any covariates and counts
     - MOM
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/regressions_by_moments>`, :doc:`Theorem 4 </proofs/regressions_by_moments>`, :doc:`Theorem 7 </proofs/regressions_by_moments>`
     - One, *proven*: :doc:`Theorem 1 </proofs/regressions_by_moments>`, :doc:`Theorem 4 </proofs/regressions_by_moments>`, :doc:`Theorem 7 </proofs/regressions_by_moments>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/regressions_by_moments>`, :doc:`Theorem 4 </proofs/regressions_by_moments>`, :doc:`Theorem 7 </proofs/regressions_by_moments>`, :doc:`Theorem 2 </proofs/direct_moments_and_spacings>`
     - ``univariate/regression/_moment_proof.py``
   * - ``AFT(LogLogistic)``, with ``how="MOM"``
     - Failures alone, with any covariates and counts
     - MOM
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/regressions_by_moments>`, :doc:`Theorem 4 </proofs/regressions_by_moments>`, :doc:`Theorem 1 </proofs/regressions_by_moments_two_laws>`
     - One, *proven*: :doc:`Theorem 1 </proofs/regressions_by_moments>`, :doc:`Theorem 4 </proofs/regressions_by_moments>`, :doc:`Theorem 1 </proofs/regressions_by_moments_two_laws>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 2 </proofs/regressions_by_moments>`, :doc:`Theorem 1 </proofs/regressions_by_moments_two_laws>`, :doc:`Theorem 4 </proofs/direct_moments_and_spacings>`
     - ``univariate/regression/_moment_proof.py``
   * - ``LogNormalAFT``, with ``how="MOM"``
     - Failures alone, with any covariates and counts
     - MOM
     - Exact condition, *argued*
     - One, *argued*
     - Open
     - At the fit, *argued* (the moments of the logs of the ages are matched, by least squares)
     - ``univariate/regression/_moment_proof.py``
   * - ``WeibullAFT``, ``WeibullPH``, with ``how="MPS"``
     - Failures alone, with any covariates and counts, unless the covariates explain every age
     - MPS
     - Open
     - Open
     - Open
     - At the fit, the best of every baseline with these coefficients, *worked out, not checked by Lean*: :doc:`Theorem 1 </proofs/regressions_by_moments>`, :doc:`Theorem 2 </proofs/regressions_by_moments>`, :doc:`Theorem 5 </proofs/regressions_by_moments>`, :doc:`Theorem 7 </proofs/regressions_by_moments>`, :doc:`Theorem 6 </proofs/other_measures>` (the coefficients are those by moments. Whether there is a best answer over the coefficients too is not known, and others can space the ages better)
     - ``univariate/regression/_moment_proof.py``
   * - ``LogNormalAFT``, ``AFT(LogLogistic)``, with ``how="MPS"``
     - Failures alone, with any covariates and counts, unless the covariates explain every age
     - MPS
     - Open
     - Open
     - Open
     - At the fit, the best of every baseline with these coefficients, *worked out, not checked by Lean*: :doc:`Theorem 3 </proofs/regressions_by_moments_two_laws>`, :doc:`Theorem 6 </proofs/other_measures>` (the coefficients are those by least squares on the logs of the ages. Whether there is a best answer over the coefficients too is not known, and others can space the ages better)
     - ``univariate/regression/_moment_proof.py``

*What the data need for a best answer to exist*

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with how="MPS"** (Failures at two different ages or more, and any censored units, with no window)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 6 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/other_measures>`, :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`) Failures at two different ages. Or failures at one age alone, with a unit found failed before that age or still running after it. Where that is a single failure, or there is no exact failure at all and some unit found failed is younger than some still running, the units found failed must also have a higher mean log age than those still running (a single failure counts among both): the mean age itself for the Normal, Logistic, Gumbel and GumbelLEV. (With every row at one age and no two failures tied, a single failure for example, a whole line of answers are equally good, and the fit is refused.)
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MPS")``
  - *Just short:* ``sp.Weibull.fit([4, 5], c=[0, -1], how="MPS")``

- **BirnbaumSaunders, with how="MPS"** (Failures alone, or with censored units, with no window)

  - *Exactly when:* (*argued*) No single age can explain every row, and the measure rises from both of the laws that the family tends to: one with half of the units never failing, and one with half failing at once. The slope from each is worked out from the data.
  - *Just enough:* ``sp.BirnbaumSaunders.fit([4, 5], how="MPS")``
  - *Just short:* ``sp.BirnbaumSaunders.fit([4, 5], c=[0, -1], how="MPS")``

- **Exponential, Rayleigh, with how="MPS"** (Any with no window)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 8 </proofs/other_measures>`) Some unit is known to have failed, and some to have lasted past age 0. One exact failure does both.
  - *Just enough:* ``sp.Exponential.fit([4], how="MPS")``
  - *Just short:* ``sp.Exponential.fit([4, 5], c=[1, 1], how="MPS")``

- **Exponential, Rayleigh, with how="MPS" and an offset** (Failures at two different ages or more, and any running units)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 10 </proofs/other_measures>`) Failures at two different ages.
  - *Just enough:* ``sp.Exponential.fit([4, 5], how="MPS", offset=True)``

- **Uniform, with how="MPS"** (Failures alone)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 9 </proofs/other_measures>`) Failures at two different ages.
  - *Just enough:* ``sp.Uniform.fit([4, 5], how="MPS")``
  - *Just short:* ``sp.Uniform.fit([4, 4], how="MPS")``

- **Gamma, Gompertz, with how="MPS"** (Failures at two different ages or more, and any censored units, with no window)

  - *Enough:* (*argued*) Failures at two different ages.
  - *Just enough:* ``sp.Gamma.fit([4, 5], how="MPS")``

- **Weibull, LogNormal, LogLogistic, with how="MPS" and an offset** (Three different ages or more, with no window)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 11 </proofs/other_measures>`, :doc:`Theorem 12 </proofs/other_measures>`) The first failure is not tied, or a unit was found failed before it; and some member spaces the data better than the best law that the family tends to as the offset falls without bound (a Gumbel, Normal or Logistic). It does on data skewed to the right, and the fit is compared with that law.
  - *Just enough:* ``sp.Weibull.fit([10, 11, 13, 17, 27.5, 48], how="MPS", offset=True)``
  - *Just short:* ``sp.Weibull.fit([4, 4, 7, 9, 12, 15], how="MPS", offset=True)``

- **The other fits with how="MPS"** (Other families, windows and options)

  - *Still refused by a count:* all

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with how="MSE"** (The first age is that of a failure, and there are failures at two different ages or more)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 16 </proofs/other_measures>`) The plotted chances of failure are not the same at every age, and that at the first age is above 0, as it is where that age is a failure's.
  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 16 </proofs/other_measures>`) The plotted chances are the same, above 0, at two ages or more; or 0 at every age but the last. With units withdrawn before the first failure and later points it depends on the ages, taken as their logs for the LogNormal, LogLogistic and Weibull. There is a best answer for every GumbelLEV; and where the step from the first age with a chance above 0 to the next is less than 1.414 times (Normal, LogNormal) or twice (Logistic, LogLogistic) the step up to it from the age before. Otherwise the fit is compared with the law that has all of its mass at that failure.
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MSE")``
  - *Just short:* ``sp.Weibull.fit([4, 5], c=[-1, 1], how="MSE")``

- **Exponential, Rayleigh, with how="MSE"** (Any that it takes)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 26 </proofs/other_measures>`) Some unit is known to have failed.
  - *Just enough:* ``sp.Exponential.fit([4], how="MSE")``
  - *Just short:* ``sp.Exponential.fit([4, 5], c=[1, 1], how="MSE")``

- **Gamma, with how="MSE"** (The first age is that of a failure, and there are failures at two different ages or more)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 17 </proofs/other_measures>`) As for the Weibull.
  - *Just enough:* ``sp.Gamma.fit([4, 5], how="MSE")``

- **The other fits with how="MSE"** (Other families, an offset, and a fixed parameter)

  - *Still refused by a count:* all

- **Normal, Logistic, Gumbel, GumbelLEV, Uniform, LogNormal, Gamma, InverseGaussian, Beta, Weibull, LogLogistic, Exponential, Rayleigh, with how="MOM"** (Failures)

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/direct_moments_and_spacings>`) Two different ages; one for the Exponential and the Rayleigh.
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MOM")``
  - *Just short:* ``sp.Weibull.fit([4, 4], how="MOM")``

- **BirnbaumSaunders, with how="MOM"** (Failures)

  - *Exactly when:* (*proven*: :doc:`Theorem 4 </proofs/other_measures>`, :doc:`Theorem 7 </proofs/direct_moments_and_spacings>`) The variance of the ages is above 0 and less than 5 times the square of their mean.
  - *Just enough:* ``sp.BirnbaumSaunders.fit([1, 1, 1, 1, 1, 70], how="MOM")``
  - *Just short:* ``sp.BirnbaumSaunders.fit([1, 1, 1, 1, 1, 1, 1, 1000], how="MOM")``

- **Weibull, LogNormal, LogLogistic, Gamma, Exponential, Rayleigh, with how="MOM" and an offset** (Failures)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 5 </proofs/other_measures>`) The skewness of the ages is above 0 (above -1.1395 for the Weibull; any for the Exponential and the Rayleigh), and the one member with their moments starts before the first failure.
  - *Just enough:* ``sp.Gamma.fit([10, 11, 13, 17, 27.5, 48], how="MOM", offset=True)``
  - *Just short:* ``sp.Gamma.fit([10, 14, 16, 17, 17.5, 18], how="MOM", offset=True)``

- **The other fits with how="MOM"** (Other families, and a fixed parameter)

  - *Still refused by a count:* all

- **Every family with how="MPP", without an offset** (Any that it takes)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/other_measures>`) Two of the plotted failures are at different ages; one age for the Exponential and the Rayleigh, whose line passes through 0.
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MPP")``
  - *Just short:* ``sp.Weibull.fit([4, 4], how="MPP")``

- **Weibull, LogNormal, LogLogistic, with how="MPP" and an offset** (Any that it takes)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 2 </proofs/other_measures>`) Failures at three different ages, and an offset whose plot is straighter than that of the ages themselves (the paper of a Gumbel, Normal or Logistic), as it is where that one bends downwards. If a unit is known to have failed before the first plotted age, it has to be as straight as the one at the offset of that age too.
  - *Just enough:* ``sp.LogNormal.fit([10, 11, 13, 17, 27.5, 48], how="MPP", offset=True)``
  - *Just short:* ``sp.Weibull.fit([10, 14, 16, 17, 17.5, 18], how="MPP", offset=True)``

- **AdditiveHazards** (Any that it takes, without a penalty)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 19 </proofs/other_measures>`) At least one event. The root is the only one for the covariates that vary, beyond a combination of the others, among the units at risk; a coefficient of any other is not estimated.

- **AalenAdditive** (Any that it takes, without a penalty)

  - *Exactly when:* (*argued*) At least one event. The root is the only one for the covariates that vary, beyond a combination of the others, among the units at risk; a coefficient of any other is not estimated.

- **RankAFT with Gehan weights** (Any that it takes)

  - *Exactly when:* (*worked out, not checked by Lean*: :doc:`Theorem 20 </proofs/other_measures>`) No covariate, and no combination of them, has its lowest value among all the units at every failure, with some unit above it: as it has where nothing failed in one of two groups. The fit refuses such data.
  - *Just enough:* ``sp.RankAFT.fit([1, 2, 3, 4], [[0], [1], [0], [1]], c=[0, 0, 0, 1])``
  - *Just short:* ``sp.RankAFT.fit([1, 2, 3, 4], [[0], [1], [0], [1]], c=[0, 1, 0, 1])``

- **CoxAalen** (With no additive covariates, or ones that only name groups)

  - *Exactly when:* (*argued*) No multiplicative covariate, or combination of them, has at every failure the highest value among the units at risk in its group, and a higher one than some unit at one. The fit refuses such data.
  - *Just enough:* ``sp.CoxAalen.fit([1, 2, 3, 4], [[1], [0], [1], [0]], additive=[])``
  - *Just short:* ``sp.CoxAalen.fit([1, 2, 3, 4], [[1], [1], [0], [0]], additive=[], c=[0, 0, 1, 1])``

- **GoelOkumoto, YamadaDelayedS, RayleighDefects, MusaOkumoto, InflectionS, CrowAMSAA, Duane and CoxLewis with how="MSE"** (Any that they take)

  - *There is none where:* (*argued*) The mean cumulative function is the same at every time after 0; for the power laws and ``CoxLewis`` also where it is 0 before the last.

- **DegradationAnalysis: the paths** (``linear``, ``logarithmic``, ``lloyd-lipow``, ``quadratic``)

  - *Exactly when:* (*proven*: :doc:`Theorem 13 </proofs/degradation_joint>`) Each unit is read at as many different times as its path has parameters: two for a line, three for a quadratic. With fewer, any number of paths fit it equally well.

- **DegradationAnalysis: the paths** (A spline)

  - *Enough:* (*worked out, not checked by Lean*: :doc:`Theorem 13 </proofs/degradation_joint>`) One best path, and no other: readings at as many different times as it has parameters, and spread among its knots. (Bunched, they leave a bend free, and the path of the smallest parameters is given.)

- **DegradationAnalysis: the paths** (``exponential``, ``power``)

  - *Enough:* (*proven*: :doc:`Theorem 14 </proofs/degradation_joint>`) Each unit is read at two different times or more, every reading above 0.

- **DegradationAnalysis: the paths** (``michaelis-menten``, ``offset-exponential``, ``gompertz``)

  - *There is none where:* (*worked out, not checked by Lean*: :doc:`Theorem 15 </proofs/degradation_joint>`) An offset exponential, of a unit read at three times whose middle reading is the highest or the lowest.

- **WeibullAFT, WeibullPH, with how="MOM"** (Failures alone, with any covariates and counts)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/regressions_by_moments>`, :doc:`Theorem 4 </proofs/regressions_by_moments>`, :doc:`Theorem 7 </proofs/regressions_by_moments>`) The covariates do not explain every age: the log of the age is no constant plus a mix of the covariates.
  - *Just enough:* ``sp.WeibullAFT.fit([4, 5, 6], [0, 1, 1], how="MOM")``
  - *Just short:* ``sp.WeibullAFT.fit([4, 5], [0, 1], how="MOM")``

- **AFT(LogLogistic), with how="MOM"** (Failures alone, with any covariates and counts)

  - *Exactly when:* (*proven*: :doc:`Theorem 1 </proofs/regressions_by_moments>`, :doc:`Theorem 4 </proofs/regressions_by_moments>`, :doc:`Theorem 1 </proofs/regressions_by_moments_two_laws>`) The covariates do not explain every age: the log of the age is no constant plus a mix of the covariates.
  - *Just enough:* ``sp.AFT(sp.LogLogistic).fit([4, 5, 6], [0, 1, 1], how="MOM")``
  - *Just short:* ``sp.AFT(sp.LogLogistic).fit([4, 5], [0, 1], how="MOM")``

- **LogNormalAFT, with how="MOM"** (Failures alone, with any covariates and counts)

  - *Exactly when:* (*argued*) The covariates do not explain every age: the log of the age is no constant plus a mix of the covariates.
  - *Just enough:* ``sp.LogNormalAFT.fit([4, 5, 6], [0, 1, 1], how="MOM")``
  - *Just short:* ``sp.LogNormalAFT.fit([4, 5], [0, 1], how="MOM")``

*What Lean has checked*

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with how="MPS"** (Failures at two different ages or more, and any censored units, with no window)

  - *Is there a best answer?* In part only. Lean has it (``spacings_one_best``) but for the condition where all the failures are one unit, or there is none.
  - *How many peaks?* ``spacings_newton``
  - *Is the fit in hand it?* ``spacings_newton``, ``FirstPageCeiling.fit_gap``

- **Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic, LogLogistic, with how="MPS" and a window** (One window for all the units, any censored units, with no offset and no parameter held)

  - *Is the fit in hand it?* In part only. Lean has that the measure is the likelihood of the made up rows in that window (``spacings_window``), and the ceilings of that likelihood; not that the parts of a fit leave no member out.

- **Normal, Logistic, Gumbel, GumbelLEV, Uniform, LogNormal, Gamma, InverseGaussian, Beta, Weibull, LogLogistic, Exponential, Rayleigh, with how="MOM"** (Failures)

  - *Is there a best answer?* ``normal_one_member``, ``logistic_one_member``, ``gumbel_one_member``, ``gumbel_lev_one_member``, ``uniform_one_member``, ``lognormal_one_member``, ``gamma_one_member``, ``inverse_gaussian_one_member``, ``beta_variance_room``, ``beta_one_member``, ``weibull_one_member``, ``loglogistic_one_member``, ``exponential_one_member``, ``rayleigh_one_member``
  - *How many peaks?* ``normal_one_member``, ``logistic_one_member``, ``gumbel_one_member``, ``gumbel_lev_one_member``, ``uniform_one_member``, ``lognormal_one_member``, ``gamma_one_member``, ``inverse_gaussian_one_member``, ``beta_one_member``, ``weibull_one_member``, ``loglogistic_one_member``, ``exponential_one_member``, ``rayleigh_one_member``

- **BirnbaumSaunders, with how="MOM"** (Failures)

  - *Is there a best answer?* ``birnbaum_saunders_one_member``
  - *How many peaks?* ``birnbaum_saunders_one_member``

- **Every family with how="MPP", without an offset** (Any that it takes)

  - *Is there a best answer?* ``Plotting.line_best``, ``line_one_age``, ``rises_of_plot``, ``ray_best``
  - *How many peaks?* ``Plotting.line_best``, ``ray_best``
  - *Is the fit in hand it?* ``line_excess``, ``ray_best``

- **Weibull, LogNormal, LogLogistic, with how="MPP" and an offset** (Any that it takes)

  - *Is there a best answer?* In part only. Lean has it for failures at three different ages or more (``offset_best_iff_first``, ``offset_best_iff_before``), and not that three are needed.

- **DegradationAnalysis: the paths** (``linear``, ``logarithmic``, ``lloyd-lipow``, ``quadratic``)

  - *Is there a best answer?* ``linear_path_best``, ``linear_path_only_iff``, ``linear_path_times``
  - *Is the fit in hand it?* ``linear_path_best``

- **DegradationAnalysis: the paths** (A spline)

  - *Is there a best answer?* In part only. Lean has that there is always a best path, and only one where the columns are independent (``linear_path_best``, ``linear_path_only_iff``), and not which times make them so.
  - *Is the fit in hand it?* ``linear_path_best``

- **DegradationAnalysis: the paths** (``exponential``, ``power``)

  - *Is there a best answer?* ``exp_path_best``, ``power_path``
  - *How many peaks?* ``exp_path_two_best``, ``exp_path_peaks``, ``power_path``

- **DegradationAnalysis: the paths** (``michaelis-menten``, ``offset-exponential``, ``gompertz``)

  - *Is there a best answer?* In part only. Lean has it for the first two (``mm_path_best``, ``mm_path_none``, ``offset_path_best``, ``offset_path_none``).

- **WeibullAFT, WeibullPH, with how="MOM"** (Failures alone, with any covariates and counts)

  - *Is there a best answer?* ``moments_one_answer``, ``moments_one_shape``, ``moments_no_variance_iff``, ``moments_ph_by_moments``
  - *How many peaks?* ``moments_one_answer``, ``moments_one_shape``, ``moments_ph_by_moments``
  - *Is the fit in hand it?* ``moments_off_rows``, ``moments_shape_in_five``, ``moments_ph_by_moments``, ``weibull_moment_root_moves``

- **AFT(LogLogistic), with how="MOM"** (Failures alone, with any covariates and counts)

  - *Is there a best answer?* ``moments_one_answer``, ``moments_no_variance_iff``, ``two_laws_one_regression``
  - *How many peaks?* ``moments_one_answer``, ``two_laws_one_regression``, ``two_laws_one_moments``
  - *Is the fit in hand it?* ``moments_off_rows``, ``two_laws_four_steps``, ``loglogistic_moment_root_slope``

- **WeibullAFT, WeibullPH, with how="MPS"** (Failures alone, with any covariates and counts, unless the covariates explain every age)

  - *Is the fit in hand it?* In part only. Lean has that one baseline is the best with these coefficients, and that Newton's steps get to it (``moments_spacings_one_peak``, ``moments_spacings_steps``), and not how far from it a fit is.

- **LogNormalAFT, AFT(LogLogistic), with how="MPS"** (Failures alone, with any covariates and counts, unless the covariates explain every age)

  - *Is the fit in hand it?* In part only. Lean has that one baseline is the best with these coefficients, and that Newton's steps get to it (``two_laws_spacings_one``), and not how far from it a fit is.

Models that maximise nothing
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 12 8 12 9 9 17 13

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - How many peaks?
     - Does a climb with halved steps reach it?
     - Is the fit in hand it?
     - In the code and the guide
   * - ``NeverOccurs``, ``InstantlyOccurs``, ``InducedFailureDistribution``
     - Nothing is fitted
     - None
     - --
     - --
     - --
     - --
     -
   * - Survival trees and forests
     - Any that they take
     - None
     - --
     - --
     - --
     - --
     -
   * - Bayesian fits
     - Any that they take
     - None
     - --
     - --
     - --
     - --
     -
