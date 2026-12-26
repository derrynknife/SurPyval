.. This page is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it by
   hand.

Proof Record
============

A fit looks for the parameter values that are the best by some measure, the likelihood most often. This page is the record, for every model, kind of data and measure, of what is known of the best answer and of the fit, and on what grounds. :doc:`Parametric Estimation` explains the arguments, under "Proof of the maximum".

A model says the same of its own fit. ``model.maximum`` is ``'verified'`` where the most that any other values can be better by was worked out for that fit, and ``model.maximum_exists`` is ``True`` where some values are known to be the best, ``False`` where none are, and ``None`` where neither is known. ``model.maximum_check()`` names the theorem, if there is one, and tries a proof that is too slow for every fit where the model has one.

Whether there is one depends on the data. Under each table is what they need, where that is known: a condition that decides it (*exactly when*), or one that is *enough*, with the data that have none. Data that fall short are refused, and the fits beside each condition are on the two sides of it. *Still refused by a count* names the fits that are refused where they have fewer distinct failures than parameters to fit. That is a rule of thumb and no proof.

Four things are asked of each model, kind of data and measure. *Is there a best answer?* A condition on the data that decides it (*exact*), one that is *enough*, or the data on which there is *none*. *How many peaks* can there be, on any data? *Does a climb reach it*, from any start? (A climb goes uphill, and halves a step until it gains enough. SurPyval's own searches are not shown to be of that kind, and nothing rests on it: the last answer is about the fit, however it was found.) And *is the fit in hand it*: an argument from the numbers that were returned, *at the fit* or *on request*, by ``maximum_check()``. A fit so shown shows that there is a best answer too, whatever is known of the condition.

Each answer is *proven*; *written, not read*; *argued*; or *open*. It is **proven** only by the written theorems that it names, whose proofs can be read with pencil and paper, and have been, by somebody who did not write them. Until then it is **written, not read**. It is **argued** where the reasoning is in the code's documentation or a chapter of the guide and has not been written out so. A few proofs rest on a theorem quoted from elsewhere that has not been compared with its source, and say so. No number of samples makes any of them. *Open* is no sign of a fault in the fit. A known hazard ratio (``hr=``) is left out of every row.

The theorems are about exact numbers, and a computer rounds. What a fit is told by, its ceiling, leaves room for that, and how much is an estimate of the rounding and no bound on it, but where the text under a table says that the numbers are enclosed.

Totals
------

The models of the conformance suite, on the data that each is registered with. Those that maximise nothing are left out.

.. list-table::
   :header-rows: 1
   :widths: 48 13 13 13 13

   * -
     - Proven
     - Written, not read
     - Argued
     - Open
   * - Is there a best answer?
     - 21
     - 1
     - 138
     - 136
   * - How many peaks?
     - 19
     - 1
     - 0
     - 276
   * - Does a climb with halved steps reach it?
     - 15
     - 1
     - 0
     - 280
   * - Is the fit in hand it?
     - 20
     - 1
     - 124
     - 151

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
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`
     - One, for data that are fitted, *proven*: :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`
     - Yes, from any start, or, with only units found failed or still running, from one better than every flat law, *proven*: :doc:`Theorem 4 </Proofs That a Fit Has a Solution>`
     - At the fit, *proven*: :doc:`Theorem 1 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - With truncation, any censoring
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Poisson
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - One, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - Yes, from any start inside the range, in the log of the mean or of the chance to survive a trial; where every row allows the first value there is nothing to search, *proven*: :doc:`Lemma 2 </proofs/counts>`, :doc:`Theorem 1 </proofs/counts>`
     - At the fit, *proven*: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_fit_inputs.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Geometric
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - One, *proven*: :doc:`Theorem 1 </proofs/counts>`
     - Yes, from any start inside the range, in the log of the mean or of the chance to survive a trial; where every row allows the first value there is nothing to search, *proven*: :doc:`Lemma 2 </proofs/counts>`, :doc:`Theorem 1 </proofs/counts>`
     - At the fit, *proven*: :doc:`Theorem 1 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>`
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
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - InverseGaussian
     - Without windows, any other censoring
     - Likelihood
     - Enough, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``
   * - Gamma, Beta
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (failures)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Without windows, any censoring
     - Likelihood
     - Enough, *argued*
     - Open
     - Open
     - At the fit, *argued* (failures and right censored rows)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Failures, without weights
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued* (all but near a tie with a law that the family tends to)
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_generalized_gamma_maximum.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Any other
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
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
     - Exact condition, *written, not read*: :doc:`Theorem 17 </proofs/counts>`
     - Open
     - Open
     - At the fit; on request: with ``r`` and ``p`` both fitted, but for counts above 3,000 and fits very near an edge, *written, not read*: :doc:`Theorem 18 </proofs/counts>`, :doc:`Theorem 19 </proofs/counts>`, :doc:`Theorem 20 </proofs/counts>` (when asked, by ``model.maximum_check()`` (about as long as the fit); with weights too; not for counts above 3,000, weights that add up to millions, nor where the likelihood is so level, or the fit so near an edge, that the boxes run out)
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
     - Exact condition, *written, not read*: :doc:`Theorem 27 </proofs/counts>`
     - Open
     - Open
     - At the fit, *written, not read*: :doc:`Theorem 28 </proofs/counts>`, :doc:`Theorem 29 </proofs/counts>` (with weights too; not for counts above 3,000, nor with zeros, a limited share or a fixed parameter; for counts in the hundreds when asked (``model.maximum_check()``))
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
     - Open
     - ``univariate/parametric/fitters/count_rows.py``, ``univariate/parametric/_maximum_exists.py``
   * - ExpoWeibull, GeneralizedF, Beta4
     - Without windows, any censoring
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - PromotionTime of a Gamma, LogNormal, Rayleigh or InverseGaussian
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *written, not read*: :doc:`Theorem 22 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`
     - One, *written, not read*: :doc:`Theorem 21 </proofs/counts>`
     - Yes, from any start better than the law whose hazard never levels off, for units watched from new, *written, not read*: :doc:`Lemma 2 </proofs/counts>`, :doc:`Theorem 21 </proofs/counts>`
     - At the fit, *written, not read*: :doc:`Theorem 21 </proofs/counts>`, :doc:`Theorem 5 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 6 </Proofs That a Fit Has a Solution>` (with weights and zeros too; with left truncation too)
     - :doc:`proofs/counts`, ``univariate/parametric/fitters/promotion_time_proof.py``, ``univariate/parametric/_maximum_exists.py``
   * - PromotionTime of a Weibull
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *written, not read*: :doc:`Theorem 23 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`
     - Open
     - Open
     - At the fit, *written, not read*: :doc:`Theorem 23 </proofs/counts>`, :doc:`Theorem 24 </proofs/counts>` (with weights and zeros too)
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
     - Failures (it takes no other rows), with or without truncation
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/fitters/closed_form.py``, :doc:`Parametric Estimation`
   * - Binomial, Bernoulli, FixedEventProbability, ExactEventTime
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (the fits by a formula)
     - ``univariate/parametric/fitters/closed_form.py``, ``univariate/parametric/distributions/binomial.py``, :doc:`Parametric Estimation`
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - With truncation, any censoring
     - Likelihood
     - Enough, *argued*
     - Open
     - Open
     - At the fit, *argued* (Weibull and Gumbel: failures and right censored rows, with left truncation; Normal and LogNormal: failures, truncated on either side, or failures and right censored rows, with left truncation)
     - ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - With truncation
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (failures and right censored rows, with left truncation)
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gamma, Beta, BirnbaumSaunders, InverseGaussian and the other families
     - With truncation
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/_truncated_maximum.py``

*What the data need for a best answer to exist*

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull** (Without windows, any censoring)

  - *Exactly when:* (*proven*: :doc:`Theorem 2 </Proofs That a Fit Has a Solution>`, :doc:`Theorem 3 </Proofs That a Fit Has a Solution>`) No single failure time explains every row. (Each row says when its unit failed: at its age, for a failure; after it, for a unit still running; by it, for one found failed; within it, for an interval. Intervals that only touch at an age share it.) Failures at two different ages do not share one, nor do a failure and a unit still running at a later age. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running: the mean age itself for the Normal, Logistic, Gumbel and GumbelLEV. A failure of a DiscreteWeibull at the count k is read as one between k - 1 and k, so failures at 4 and 5 touch at 4 and are not enough. A failure at the count 1, and an interval from the start of the support (0, or for the Normal, Logistic, Gumbel and GumbelLEV minus infinity), only say that the unit failed by an age: it was found failed. Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.Weibull.fit([4, 5])``, ``sp.Weibull.fit([5, 8], c=[0, 1])``, ``sp.Weibull.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.Weibull.fit([5, 5])``, ``sp.Weibull.fit([5, 3], c=[0, 1])``, ``sp.Weibull.fit([10, 20], c=[-1, 1])``, ``sp.Weibull.fit([[0, 1], [3, 3]], c=[2, 1])``, ``sp.DiscreteWeibull.fit([1, 3], c=[0, 1])``, ``sp.Weibull.fit([[1, 3], [3, 5]], c=[2, 2])``

- **Exponential, Rayleigh** (Without windows, any censoring)

  - *Exactly when:* (*argued*) Some unit is known to have failed, and some unit to have lasted past age 0. One exact failure does both.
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

  - *Exactly when:* (*argued*) No single failure time explains every row, and the likelihood rises from the law with an infinite mean, F(x) = 2 Phi(-h / sqrt(x)) at its best h: the number of failures is above the sum of F / (1 - F) over the units still running.
  - *Just enough:* ``sp.InverseGaussian.fit([4, 5])``
  - *Just short:* ``sp.InverseGaussian.fit([5, 5])``, ``sp.InverseGaussian.fit([4, 5, 100, 100, 100], c=[0, 0, 1, 1, 1])``

- **InverseGaussian** (Without windows, any other censoring)

  - *Enough:* (*argued*) As for failures and right censored rows.
  - *There is none where:* (*argued*) One failure time explains every row.
  - *Just short:* ``sp.InverseGaussian.fit([5, 8], c=[0, -1])``

- **Gamma, Beta** (Without windows, any censoring)

  - *Exactly when:* (*argued*) No single failure time explains every row. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running (for the Beta, a higher mean of log(x / (1 - x))). Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.Gamma.fit([4, 5])``, ``sp.Beta.fit([0.4, 0.5])``
  - *Just short:* ``sp.Gamma.fit([5, 5])``, ``sp.Gamma.fit([10, 20], c=[-1, 1])``, ``sp.Beta.fit([0.4, 0.5], c=[-1, 1])``

- **Gompertz** (Without windows, any censoring)

  - *Enough:* (*argued*) No single failure time explains every row, and some row is an exact failure or an interval. With neither, it is enough that the share found failed at the youngest age is below the share over all ages.
  - *There is none where:* (*argued*) One failure time explains every row; or no row is an exact failure or an interval, and the share found failed among the units inspected up to an age is never below the share over all ages.
  - *Just enough:* ``sp.Gompertz.fit([4, 5])``, ``sp.Gompertz.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.Gompertz.fit([5, 5])``, ``sp.Gompertz.fit([10, 20], c=[-1, 1])``

- **GeneralizedGamma** (Failures, without weights)

  - *Exactly when:* (*argued*) Some member of the family is more likely than both of the laws that it tends to: the best power law that ends at the last failure, and the best Pareto law from the first. The fit works it out over every parameter value; there is no simpler condition on the ages. Few failures often fall short.
  - *Just enough:* ``sp.GeneralizedGamma.fit([4, 7, 9, 12, 15, 21, 8, 10])``
  - *Just short:* ``sp.GeneralizedGamma.fit([1, 2, 3])``, ``sp.GeneralizedGamma.fit([4, 5, 6, 7])``

- **GeneralizedGamma** (Any other)

  - *Still refused by a count:* all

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

  - *Exactly when:* (*written, not read*: :doc:`Theorem 17 </proofs/counts>`) Some NegativeBinomial is at least as likely, seen through the same windows, as the best law at each edge of the family: the Poisson of x - 1; the law of x - 1 with chances in proportion to q**y / y, where every unit entered after 1 or may have failed at 1; and, where the data allow them, p = 0 (every failure seen through a window that ends) and a share that never fails (no failure known after 1 in a window without an end).
  - *There is none where:* (*written, not read*: :doc:`Theorem 16 </proofs/counts>`) Every observation allows the first value of its window, or every one the last.

- **BetaGeometric** (Any censoring, with or without left truncation)

  - *Exactly when:* (*proven*: :doc:`Theorem 6 </proofs/counts>`, :doc:`Theorem 7 </proofs/counts>`) Some BetaGeometric is at least as likely as the best Geometric and, where no unit is known to have failed after 1, as the best law whose units fail at 1 or never: the two laws that the family runs to. (Where some unit seen from the start outlived its first trial.) On failures alone a variance of x (divided by n) above m (m - 1), with m its mean, is enough, but not necessary.
  - *There is none where:* (*proven*: :doc:`Theorem 2 </proofs/counts>`) No exact failure and no interval, and a share found failed that is never below its value over all ages.
  - *Just enough:* ``sp.BetaGeometric.fit([1, 1, 1, 9])``
  - *Just short:* ``sp.BetaGeometric.fit([5, 5, 2], c=[-1, 1, -1])``

- **BetaGeometric** (With right truncation, with or without left; any censoring)

  - *Exactly when:* (*written, not read*: :doc:`Theorem 27 </proofs/counts>`) Some BetaGeometric is at least as likely, seen through the same windows, as the best law at each edge of the family: the Geometric; the law with a = 0, whose chances are in proportion to 1 / (b + x - 1) in a window that ends; the one with b = 0, under which every unit seen from the start fails on its first trial; and, for units seen from the start in a window without an end, the one under which a unit fails on its first trial or never.
  - *There is none where:* (*written, not read*: :doc:`Theorem 26 </proofs/counts>`) Every row allows the first value of its window; or every unit is still running, or was seen only as it failed (from the start) and may have failed on its first trial; or every unit seen from the start may have failed on its first trial, and every one that entered later is still running.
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

- **Discretize of an Exponential, Rayleigh or BirnbaumSaunders** (Without windows, any censoring (and any truncation for an Exponential or a Rayleigh))

  - *Exactly when:* (*argued*) For an Exponential or a Rayleigh, some unit that is known to have failed, and one that outlived the count 1. For a BirnbaumSaunders what the family needs, with a failure at the count k read as one between k - 1 and k.
  - *Just enough:* ``sp.Discretize(sp.Rayleigh).fit([2])``
  - *Just short:* ``sp.Discretize(sp.Rayleigh).fit([1, 1])``

- **Discretize of a Gamma, Gompertz or InverseGaussian** (Without windows, any censoring)

  - *Exactly when:* (*argued*) What the family behind it needs, with a failure at the count k read as one between k - 1 and k. Nothing of these families for intervals is taken over: a count is never a failure at a known age.
  - *Just enough:* ``sp.Discretize(sp.Gamma).fit([4, 6])``
  - *Just short:* ``sp.Discretize(sp.Gamma).fit([4, 5])``

- **ExpoWeibull, GeneralizedF, Beta4** (Without windows, any censoring)

  - *Still refused by a count:* all

- **PromotionTime of a Gamma, LogNormal, Rayleigh or InverseGaussian** (Failures and right censored rows)

  - *Exactly when:* (*written, not read*: :doc:`Theorem 22 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`) Failures at two different ages (one, for a Rayleigh) that die down before the units still running were last seen. Exactly: fit the law whose hazard never levels off (a Weibull; for a Rayleigh, a Rayleigh; for an InverseGaussian, F0 with an infinite mean) and add up g over the ages of the failures, with g the square of the age (Rayleigh), of its log (LogNormal) or the age itself (Gamma, InverseGaussian). The sum has to be below what that law expects of it by the ages at which the units were last seen.
  - *Just enough:* ``sp.PromotionTime(sp.Gamma).fit([2, 2.5, 9, 9], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.PromotionTime(sp.Gamma).fit([1, 2, 3, 4, 5, 5], c=[0, 0, 0, 0, 0, 1])``

- **PromotionTime of a Weibull** (Failures and right censored rows)

  - *Exactly when:* (*written, not read*: :doc:`Theorem 23 </proofs/counts>`, :doc:`Theorem 25 </proofs/counts>`) Failures at two different ages that die down before the units still running were last seen. It is enough that, with b the shape of the best Weibull, the sum of the ages to the power b over the failures is below what that Weibull expects of it by the ages at which the units were last seen. Where it is not so, there can be a best answer at another shape, and the shapes are searched.
  - *Just enough:* ``sp.PromotionTime(sp.Weibull).fit([2, 2.5, 9, 9], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.PromotionTime(sp.Weibull).fit([4, 4, 9], c=[0, 0, 1])``

- **PromotionTime of a LogLogistic, BirnbaumSaunders, GeneralizedGamma or ExpoWeibull** (Without windows, any censoring)

  - *There is none where:* (*argued*) Every unit that failed can have failed at one age, and one of them did at a known age.
  - *Still refused by a count:* all but data with a failure at one known age that explains every other
  - *Just short:* ``sp.PromotionTime(sp.LogLogistic).fit([4, 4, 9], c=[0, 0, 1])``

- **CustomDistribution** (Any that it takes)

  - *Still refused by a count:* all

- **Uniform** (Failures (it takes no other rows), with or without truncation)

  - *Exactly when:* (*argued*) Failures at two different ages. With right truncation, also no first failure exactly at its own tr.
  - *Just enough:* ``sp.Uniform.fit([4, 5])``
  - *Just short:* ``sp.Uniform.fit([5, 5])``, ``sp.Uniform.fit([4, 5], tr=[4, 6])``

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull** (With truncation, any censoring)

  - *Enough:* (*argued*) Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. (An interval that starts where its own window does only says that the unit failed by its end, and one that ends where its window does only that it was running at its start.) A GumbelLEV also needs that no failure is at the end of its own window, or that enough other units outweigh it. Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* (*argued*) One failure time explains every row, with an exact failure at it or some room about it (ranges that only touch at a time settle nothing under a window); or no unit is known to have failed between two ages, no window has both ends, and the units without a window all had failed, or were all running; or, for a GumbelLEV, a failure at the end of its own window raises the likelihood without limit; or, for a Weibull, LogNormal, Normal and Gumbel with every unit entered late, the failures come too early: with y the age (its log for the first two) and l its value at entry, their mean y is below sum(y^2 - l^2) / (2 sum(y - l)) over all the units.
  - *Just enough:* ``sp.LogNormal.fit([1, 5], c=[0, 1], n=[3, 2], tl=[0, 1])``, ``sp.Weibull.fit([6, 6, 3, 2, 2, 4, 5], c=[-1, -1, -1, 1, 1, 1, 1], tl=[0] * 6 + [1])``, ``sp.Weibull.fit([[3, 3], [2, 2], [3, 3], [2, 8]], c=[-1, -1, -1, 2], n=[3, 1, 2, 3], tl=[0, 0, 0, 1], tr=[8, 6, 6, float('inf')])``
  - *Just short:* ``sp.Weibull.fit([2.1, 9, 9, 9], c=[0, 1, 1, 1], tl=[2] * 4)``, ``sp.Weibull.fit([[3, 4], [2, 2], [2, 2]], c=[2, 0, 0], tl=[3, 0, 0])``, ``sp.GumbelLEV.fit([2, 5, 6], tr=[2, float('inf'), float('inf')])``

- **Gompertz** (With truncation)

  - *Still refused by a count:* with a right truncation, unless some unit without one, running after its entry, is known to have failed by a later age

- **Gamma, Beta, BirnbaumSaunders, InverseGaussian and the other families** (With truncation)

  - *Still refused by a count:* every family but the Gamma, Beta, BirnbaumSaunders, InverseGaussian, NegativeBinomial, BetaGeometric and Hypoexponential; and any family with an option, unless the rows that the option cannot explain settle that there is a best answer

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
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: Exponential, Rayleigh
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Exact condition, *proven*: :doc:`Theorem 3 </proofs/limited_share>`
     - One, *proven*: :doc:`Theorem 5 </proofs/limited_share>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`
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
     - Exact condition, *argued*
     - One, *proven*: :doc:`Theorem 5 </proofs/limited_share>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: InverseGaussian
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Open
     - One, *proven*: :doc:`Theorem 5 </proofs/limited_share>`
     - Open
     - At the fit, *proven*: :doc:`Theorem 6 </proofs/limited_share>`
     - ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: Gompertz; and the Gamma and Beta with units found failed or intervals
     - Any other mix with a failure at a known age, without windows
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``
   * - With a limited share: any other family; and the Gamma, Beta and Gompertz with no failure at a known age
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
   * - With an offset: Weibull, Gamma, LogLogistic, LogNormal, BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF
     - Without windows, any censoring
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/no_ceiling.py``, :doc:`Parametric Estimation`
   * - With an offset: Exponential, Rayleigh, Gompertz
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``
   * - With an offset: InverseGaussian
     - Failures
     - Likelihood
     - Enough, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``
   * - With the position or the spread ``fixed``: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - With a parameter ``fixed``: any other family, or with an offset too
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (without an offset, where the fixed value is a linear equation in the coordinates in which the log-likelihood is concave, as the shape of a Gamma is)
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - MixtureModel
     - Any
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/fitters/no_ceiling.py``, :doc:`Parametric Estimation`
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

  - *Exactly when:* (*argued*) Failures at two different ages.
  - *Just enough:* ``sp.Gamma.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Gamma.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: InverseGaussian** (Failures at known ages and units still running, without windows)

  - *Still refused by a count:* all

- **With a limited share: Gompertz; and the Gamma and Beta with units found failed or intervals** (Any other mix with a failure at a known age, without windows)

  - *Exactly when:* (*argued*) No single failure time explains every unit that failed.
  - *Just enough:* ``sp.Gompertz.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Gompertz.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: any other family; and the Gamma, Beta and Gompertz with no failure at a known age** (Any that they take)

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

- **With an offset: Weibull, Gamma, LogLogistic, LogNormal, BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF** (Without windows, any censoring)

  - *There is none where:* (*argued*) The first failure is at a known age, and no unit is known to have failed by then. Where that is not so, nothing is known.
  - *Still refused by a count:* all
  - *Just short:* ``sp.Weibull.fit([11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0], offset=True)``

- **With an offset: Exponential, Rayleigh, Gompertz** (Failures and right censored rows)

  - *Exactly when:* (*argued*) For the Exponential and the Rayleigh, some unit lasted beyond the first failure. For the Gompertz, failures at two different ages.
  - *Just enough:* ``sp.Exponential.fit([4, 5], offset=True)``, ``sp.Gompertz.fit([4, 5], offset=True)``
  - *Just short:* ``sp.Exponential.fit([5, 5], offset=True)``, ``sp.Gompertz.fit([4, 5], c=[0, 1], offset=True)``

- **With an offset: InverseGaussian** (Failures)

  - *Enough:* (*argued*) More than three failures for each one at the first age, and ages that are skewed to the right.
  - *There is none where:* (*argued*) Fewer than three failures for each one at the first age: two in all, say.
  - *Just enough:* ``sp.InverseGaussian.fit([4, 5, 6, 9], offset=True)``
  - *Just short:* ``sp.InverseGaussian.fit([4, 5], offset=True)``

- **With the position or the spread fixed: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV** (Without windows, any censoring)

  - *Exactly when:* (*argued*) With the spread fixed: some unit is known to have failed, and some to have been running at some age. With the position fixed: a failure at the fixed value does not explain every row; and with no exact failure and no interval, the chance of failure rises with age about it: the sum of (y - m) / F over the units found failed is above that of (y - m) / (1 - F) over those still running, with y the log age (the age for the Normal, Logistic, Gumbel and GumbelLEV), m the fixed value on that scale and F the chance of failure by it. Units all looked at once, at the fixed value, have the same likelihood whatever the spread, so that every one is the best: they are refused.
  - *Just enough:* ``sp.Weibull.fit([5], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 7})``
  - *Just short:* ``sp.Weibull.fit([5, 8], c=[1, 1], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 5})``

- **With a parameter fixed: any other family, or with an offset too** (Any that it takes)

  - *Still refused by a count:* all

- **MixtureModel** (Any)

  - *There is none where:* (*argued*) A component can shrink onto one failure at a known age. Those of an Exponential, a Rayleigh, a Hypoexponential and a discrete family cannot.
  - *Just short:* ``sp.MixtureModel.fit([1, 2, 3, 4, 6, 9, 20, 30, 33, 40], dist=sp.Weibull, m=2)``

- **RoystonParmar** (Any censoring)

  - *There is none where:* (*argued*) One failure time explains every row.
  - *Just short:* ``sp.RoystonParmar.fit([5, 5, 5])``, ``sp.RoystonParmar.fit([5, 6, 3], c=[0, -1, 1])``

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
   * - ``WeibullPH``, ``WeibullAFT``, ``ExponentialPH``, ``ExponentialAFT``, ``GumbelPH``, ``PH(Geometric)``
     - Any censoring; or failures and right censored rows with left truncation
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``LogNormalAFT``, ``AFT(LogLogistic)``, ``LogisticPO``, ``PH(DiscreteWeibull)``
     - Any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``GammaAFT``
     - Any
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (failures; with the shape ``fixed``, any censoring)
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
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
     - At the fit, *argued* (failures; with the shape ``fixed``, any censoring)
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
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
     - More than one, the most not known, *written, not read*: :doc:`Theorem 31 </proofs/counts>`
     - No, *written, not read*: :doc:`Theorem 31 </proofs/counts>`
     - Open
     - :doc:`proofs/counts`, ``univariate/regression/_no_maximum.py``
   * - ``ExponentialAH``, ``AH(Rayleigh)``
     - Any censoring and truncation
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (any censoring, with or without left truncation, unless the baseline is estimated at 0; for ``ExponentialAH`` with any truncation where the rate and every row's hazard are above 0)
     - ``univariate/regression/additive_hazards/_proof.py``, :doc:`Parametric Estimation`
   * - The other parametric additive hazards models
     - Any
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``univariate/regression/additive_hazards/_ridge.py``
   * - ``Distributional`` regressions
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (with covariates on the parameter that sets the life and no other: any censoring for all but the Gamma, and for a Weibull, Exponential or Gumbel also failures and right censored rows with left truncation; failures for a Gamma)
     - ``univariate/regression/distributional/_concave.py``, :doc:`Parametric Estimation`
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
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``BinomialRegression``, ``DiscreteTimeRegression``, with any link
     - Any that they take
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/trials_maximum.py``, :doc:`On-Demand Failure Regression`, :doc:`Discrete-Time Hazard Regression`
   * - Equivalent time scales
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - Service ageing
     - Any
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     -
   * - ``ExcessHazard``
     - Any
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``univariate/regression/_no_maximum.py``

*What the data need for a best answer to exist*

- **WeibullPH, WeibullAFT, ExponentialPH, ExponentialAFT, GumbelPH, PH(Geometric)** (Any censoring; or failures and right censored rows with left truncation)

  - *Exactly when:* (*argued*) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off; and, but for an Exponential, failures whose ages the covariates explain exactly, such as one failure age in each group. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running. With every unit entered late, the likelihood must rise from the best law whose hazard is constant in the log age.
  - *Just enough:* ``sp.WeibullPH.fit([4, 7, 9], Z=[[0], [0], [1]])``, ``sp.ExponentialPH.fit([4, 9], Z=[[0], [1]])``
  - *Just short:* ``sp.WeibullPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.WeibullPH.fit([4, 9], Z=[[0], [1]])``, ``sp.ExponentialPH.fit([4, 9], Z=[[0], [1]], c=[0, 1])``

- **LogNormalAFT, AFT(LogLogistic), LogisticPO, PH(DiscreteWeibull)** (Any censoring)

  - *Exactly when:* (*argued*) There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off; and, but for an Exponential, failures whose ages the covariates explain exactly, such as one failure age in each group. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running.
  - *Just enough:* ``sp.LogNormalAFT.fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.LogNormalAFT.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.LogNormalAFT.fit([4, 9], Z=[[0], [1]])``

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

- **RoystonParmar on any scale with covariates, RoystonParmarPH, RoystonParmarPO** (Any censoring)

  - *There is none where:* (*argued*) There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.RoystonParmarPH.fit([4, 7, 9, 11, 13], Z=[[0], [0], [0], [0], [1]], c=[0, 0, 0, 0, 1])``

- **The other proportional hazards, accelerated failure time and proportional odds models** (Any)

  - *There is none where:* (*argued*) There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.LogNormalPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``

- **PO(DiscreteWeibull)** (Any)

  - *There is none where:* (*argued*) There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.

- **The other parametric additive hazards models** (Any)

  - *There is none where:* (*argued*) No unit is known to be alive after the last exact failure (or the coefficients can cancel the baseline there for those that are), and some coefficients add a hazard above 0 at every failure before it and one not below 0 at every other age seen, and give no unit a cumulative hazard below 0.

- **WeibullPromotionTimeCure, and that of a LogNormal, Gamma or Exponential** (Failures and right censored rows)

  - *There is none where:* (*argued*) The covariates explain every failure age exactly, so that one failure age in each group is enough for it; or no unit was still running; or the units still running were not followed for long enough to show that some never fail (where the log-likelihood is concave).

- **WeibullMixtureCure, and that of a LogNormal, Gamma or Exponential** (Failures and right censored rows)

  - *There is none where:* (*argued*) The covariates explain every failure age exactly, so that one failure age in each group is enough for it; or no unit was still running; or the units still running were not followed for long enough to show that some never fail (where the log-likelihood is concave).
  - *Just short:* ``sp.WeibullMixtureCure.fit([4, 5, 9], Z=[[0], [0], [0]])``

- **BinomialRegression, DiscreteTimeRegression, with any link** (Any that they take)

  - *Exactly when:* (*argued*) No combination of the coefficients separates the outcomes: none makes every outcome seen at least as likely, against each other one possible on its row, and one of them likelier.
  - *Just enough:* ``sp.BinomialRegression.fit([0, 1, 0, 1], [1] * 4, Z=[1, 2, 3, 4])``, ``sp.DiscreteTimeRegression.fit([1, 2, 3, 3], Z=[[1], [0], [1], [0]], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.BinomialRegression.fit([0, 0, 1, 1], [1] * 4, Z=[1, 2, 3, 4])``, ``sp.DiscreteTimeRegression.fit([1, 2, 3, 3], Z=[[1], [1], [0], [0]], c=[0, 0, 1, 1])``

- **Service ageing** (Any)

  - *There is none where:* (*argued*) Some rate puts every exact failure at one effective age, with every other row consistent with a failure there (not for the Exponential); or, with the exponential rate, every failure is at the longest time since a service; or, with the power rate and both of its parameters free, some failure is.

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
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``univariate/regression/proportional_hazards/cox_separation.py``, :doc:`Parametric Estimation`
   * - ``CoxPH.fit_case_cohort``, with any of its methods, and ``fit_nested_case_control``
     - Any that they take
     - Partial likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued*
     - ``utils/maximum_proof.py``, :doc:`Parametric Estimation`
   * - ``CoxPH`` by its full likelihood, ``IntervalCoxPH``
     - Interval censored or right truncated
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``ProportionalOdds``
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -

*What the data need for a best answer to exist*

- **CoxPH, with any ties, strata, late entry and weights** (Any that it takes)

  - *Exactly when:* (*argued*) At least one event, and no combination of the covariates that separates the events: none for which, at every event time, those that fail all have the largest value of all at risk, and at one of them some other unit at risk has a smaller one. (With exact or Kalbfleisch-Prentice ties those that fail at one time need not have the same value: each has one at least that of every unit that survives it.) A group in which nobody failed is such a combination.
  - *Just enough:* ``sp.CoxPH.fit([1, 2, 3, 4], Z=[[0], [1], [0], [1]])``, ``sp.CoxPH.fit([2, 2, 5, 6], [[3], [2], [1], [0]], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.CoxPH.fit([1, 2, 3, 4], Z=[[1], [1], [0], [0]])``, ``sp.CoxPH.fit([2, 2, 5, 6], [[3], [2], [1], [0]], c=[0, 0, 1, 1], tie_method='exact')``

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
   * - Shared frailty with a parametric baseline
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``CoxFrailty``
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``CoxMixedEffects``
     - Any that it takes
     - Partial likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - Frailty models of recurrent events
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -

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
   * - ``KaplanMeier``, ``NelsonAalen``, ``FlemingHarrington``, ``CompetingRisks``, ``MultiState``, the mean cumulative functions, ``Dabrowska``, ``RelativeSurvival``
     - Any that they take
     - None
     - --
     - --
     - --
     - --
     -
   * - ``Turnbull``, and ``CompetingRisks`` of interval censored data
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -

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
     - Exact condition, *argued*
     - Open
     - Open
     - Open
     - ``recurrent/parametric/software_growth.py``, ``recurrent/parametric/_no_best_fit.py``, :doc:`Software Reliability Growth`
   * - ``InflectionS``, ``MusaOkumoto``, ``EffortClock``, ``LittlewoodVerrall``; ``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects`` on counts over intervals
     - Any that they take
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - :doc:`Software Reliability Growth`
   * - ``ChangePoint``
     - At a time that is estimated
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``recurrent/parametric/clocks.py``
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
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``GhoshLin``
     - Any that it takes
     - Partial likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (with the weights of the units that had the terminal event held as estimated)
     - ``recurrent/regression/ghosh_lin.py``, :doc:`Parametric Estimation`
   * - Renewal and imperfect repair
     - Any that they take
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - Open
     - ``recurrent/renewal/_no_maximum.py``
   * - ``ProportionalIntensityG1Renewal``
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (where the regression of the gaps that it is fitted by is, in the rows above)
     - ``recurrent/renewal/renewal_regression.py``
   * - ``PanelCountMCF``, ``CauseSpecificPanelCountMCF``, ``PanelCountRegression``, ``CauseSpecificPanelCountRegression``
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -

*What the data need for a best answer to exist*

- **CrowAMSAA, Duane, CoxLewis, and ProportionalIntensityNHPP with one of them as its baseline** (Failures at known ages, with or without late entry; covariates may change with time)

  - *Exactly when:* (*argued*) The events are not all at the latest age that any system was watched to. For ``CoxLewis``, nor all at the earliest age watched. For the other two, where no system was watched from 0, the events' mean log age is above sum(log(end)^2 - log(start)^2) / (2 sum(log(end) - log(start))) over the stretches watched. With covariates, also no combination of them that separates the events, as a group without an event does.
  - *Just enough:* ``sp.recurrent.CrowAMSAA.fit([3, 8])``, ``sp.recurrent.CoxLewis.fit([3, 8])``
  - *Just short:* ``sp.recurrent.CrowAMSAA.fit([8, 8])``, ``sp.recurrent.CoxLewis.fit([8, 8])``, ``sp.recurrent.CrowAMSAA.fit([4, 5, 90], c=[0, 0, 1], tl=3)``, ``sp.recurrent.ProportionalIntensityNHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2], c=[0, 0, 1])``

- **HPP, ProportionalIntensityHPP** (Any but right truncated)

  - *Exactly when:* (*argued*) At least one event. With covariates, also no combination of them that separates the events, as a group without an event does.
  - *Just enough:* ``sp.recurrent.HPP.fit([5])``, ``sp.recurrent.ProportionalIntensityHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2])``
  - *Just short:* ``sp.recurrent.HPP.fit([5], c=[1])``, ``sp.recurrent.ProportionalIntensityHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2], c=[0, 0, 1])``

- **GoelOkumoto, YamadaDelayedS, RayleighDefects** (Failures at known times)

  - *Exactly when:* (*argued*) The failures come earlier, on average, than the process that the model tends to would put them over the time watched. For one system watched from 0 to T, their mean time is below T / 2 for ``GoelOkumoto`` and 2 T / 3 for ``YamadaDelayedS``, and the mean of its square below T^2 / 2 for ``RayleighDefects``.
  - *Just enough:* ``sp.recurrent.GoelOkumoto.fit([1, 2, 3, 10])``, ``sp.recurrent.YamadaDelayedS.fit([3, 4, 5, 10])``, ``sp.recurrent.RayleighDefects.fit([3, 4, 5, 10])``
  - *Just short:* ``sp.recurrent.GoelOkumoto.fit([1, 8, 9, 10])``, ``sp.recurrent.YamadaDelayedS.fit([1, 8, 9, 10])``, ``sp.recurrent.RayleighDefects.fit([1, 8, 9, 10])``

- **InflectionS, MusaOkumoto, EffortClock, LittlewoodVerrall; GoelOkumoto, YamadaDelayedS and RayleighDefects on counts over intervals** (Any that they take)

  - *There is none where:* (*argued*) For ``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects``: every event was counted in the first interval watched.

- **JelinskiMoranda** (Any that it takes)

  - *Exactly when:* (*argued*) The n failures come early enough in the test: their mean time is below (n + 1) T / (2 n), with T the length of the test. (One failure alone is refused by a count, though it can meet this.)
  - *Just enough:* ``sp.recurrent.JelinskiMoranda.fit([1, 2, 3, 10])``
  - *Just short:* ``sp.recurrent.JelinskiMoranda.fit([1, 8, 9, 10])``

- **CauseSpecificNHPP, CauseSpecificProportionalIntensity** (Any that they take)

  - *Exactly when:* (*argued*) What the fit of each cause needs by itself, in the rows above.

- **AndersenGill, PrenticeWilliamsPeterson, WeiLinWeissfeld, CauseSpecificAndersenGill** (Any that they take)

  - *Exactly when:* (*argued*) What ``CoxPH`` needs, of the start-stop rows.

- **Renewal and imperfect repair** (Any that they take)

  - *There is none where:* (*argued*) With covariates: some combination of them separates the items, as a group without a failure does; or the covariates explain every time between failures exactly, and no item ran longer without one.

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
   * - The same models
     - With causes or transitions fitted together (interval or left censored)
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``CompetingRisksProportionalHazards``, ``FineGray``, with strata, late entry and weights
     - Any that they take
     - Partial likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/competing_risks/regression/fine_gray.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``MultiStateProportionalHazards``
     - Any that it takes
     - Partial likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/regression/proportional_hazards/cox_ph.py``, :doc:`Parametric Estimation`
   * - ``DiscreteTimeCompetingRisks``, ``DiscreteTimeMultiState``
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/competing_risks/regression/_no_maximum.py``, :doc:`Parametric Estimation`
   * - ``CompetingRisksFrailty``
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - Panel multi-state models
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -

*What the data need for a best answer to exist*

- **ParametricCompetingRisks, ParametricCompetingRisksRegression, ParametricMultiState, ParametricMultiStateRegression** (Fitted a cause or a transition at a time)

  - *Exactly when:* (*argued*) What the fit of each cause or transition needs by itself, in the rows above, where the units that left another way count as still running.
  - *Just enough:* ``sp.ParametricCompetingRisks.fit([4, 5, 6, 7], ["a", "a", "b", "b"], dist=sp.Weibull)``
  - *Just short:* ``sp.ParametricCompetingRisks.fit([4, 5, 7], ["a", "a", "b"], dist=sp.Weibull)``

- **CompetingRisksProportionalHazards, FineGray, with strata, late entry and weights** (Any that they take)

  - *Exactly when:* (*argued*) What ``CoxPH`` needs, of each cause. For ``FineGray`` the units that failed of another cause stay at risk to the end.
  - *Just enough:* ``sp.FineGray.fit([1, 2, 3, 4], [[0], [1], [0], [1]], ["a", "a", "a", "b"], event="a")``
  - *Just short:* ``sp.FineGray.fit([1, 2, 3, 4], [[1], [1], [0], [0]], ["a", "a", "b", "b"], event="a")``

- **MultiStateProportionalHazards** (Any that it takes)

  - *Exactly when:* (*argued*) What ``CoxPH`` needs, of the stacked transitions.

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
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (most data, where the fits of the margins are verified too)
     - ``multivariate/parametric/copula/_proof.py``, :doc:`Parametric Estimation`
   * - The Gaussian copula of more series, and a ``Vine`` whose later trees are independence
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (every row observed in every series, where the fits of the margins are verified too)
     - ``multivariate/parametric/copula/_proof.py``, :doc:`Parametric Estimation`
   * - The other copulas, and ``CopulaRegression``
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - ``BivariateTurnbull``
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (where the search ends within 0.000001 of the maximum)
     - ``multivariate/nonparametric/bivariate_turnbull.py``, :doc:`Multivariate Modelling with SurPyval`

*What the data need for a best answer to exist*

- **The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series** (``how="IFM"``, given the fitted margins)

  - *There is none where:* (*argued*) Every row is seen in both series and is at the same fitted probability in both; or every row is likeliest at perfect dependence, which no member of the family reaches.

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
   * - ``WienerProcess``
     - Any that it takes
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (without stresses)
     - ``degradation/process_models.py``, :doc:`Parametric Estimation`
   * - ``GammaProcess``, ``DestructiveDegradation``
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - Joint models of a marker and a life
     - Any that they take
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     - ``univariate/joint/joint_ph.py``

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
   * - Every family with ``how="MPS"``
     - Any that it takes
     - MPS
     - Open
     - Open
     - Open
     - Open
     -
   * - Every family with ``how="MSE"``
     - Any that it takes
     - MSE
     - Open
     - Open
     - Open
     - Open
     -
   * - Every family with ``how="MOM"``
     - Failures
     - MOM
     - Open
     - Open
     - Open
     - Open
     -
   * - Every family with ``how="MPP"``
     - Any that it takes
     - MPP
     - Open
     - Open
     - Open
     - Open
     -
   * - ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``
     - Any that they take
     - Estimating equations
     - Open
     - Open
     - Open
     - Open
     -
   * - ``BuckleyJames``, ``RankAFT``, ``QuantileRegression``
     - Any that they take
     - Estimating equations
     - Open
     - Open
     - Open
     - Open
     -
   * - Intensity models with ``how="MSE"``
     - Any that they take
     - MSE
     - Open
     - Open
     - Open
     - Open
     -
   * - ``DegradationAnalysis``: the paths
     - Any that it takes
     - MSE
     - Open
     - Open
     - Open
     - Open
     -

*What the data need for a best answer to exist*

- **Every family with how="MPS"** (Any that it takes)

  - *Still refused by a count:* all

- **Every family with how="MSE"** (Any that it takes)

  - *Still refused by a count:* all

- **Every family with how="MOM"** (Failures)

  - *Still refused by a count:* all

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
