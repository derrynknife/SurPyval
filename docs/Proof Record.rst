.. This page is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it by
   hand.

Proof Record
============

A fit looks for the parameter values that are the best by some measure, the likelihood most often. This page is the record, for every model, kind of data and measure, of what is known of the best answer and of the fit, and on what grounds. :doc:`Parametric Estimation` explains the arguments, under "Proof of the maximum".

A model says the same of its own fit. ``model.maximum`` is ``'verified'`` where the fit is proven to be the best, and ``model.maximum_exists`` is ``True`` where some values are proven to be, ``False`` where none are, and ``None`` where neither is known. ``model.maximum_check()`` tries a proof that is too slow for every fit, where the model has one, and says what it found.

Whether there is one depends on the data. Under each table is what they need, where that is known: a condition that decides it (*exactly when*), or one that is *enough*, with the data that have none. Data that fall short are refused, and the fits beside each condition are on the two sides of it. *Still refused by a count* names the fits that are refused where they have fewer distinct failures than parameters to fit. That is a rule of thumb and no proof.

Four things are asked of each model, kind of data and measure. *Is there a best answer?* A condition on the data that decides it (*exact*), one that is *enough*, or the data on which there is *none*. *How many peaks* can there be, on any data? *Does a climb reach it*, from any start? (A climb goes uphill, and halves a step until it gains enough. SurPyval's own searches are not shown to be of that kind, and nothing rests on it: the last answer is about the fit, however it was found.) And *is the fit in hand it*: a proof made of the numbers that were returned, *at the fit* or *on request*, by ``maximum_check()``. A fit so proven shows that there is a best answer too, whatever is known of the condition.

Each answer is *proven*, *argued* or *open*. It is **proven** only where a written theorem is named, whose proof can be read with pencil and paper. It is **argued** where the reasoning is in the code's documentation or a chapter of the guide and has not been written out so. No number of samples makes either. *Open* is no sign of a fault in the fit. A known hazard ratio (``hr=``) is left out of every row.

Totals
------

The models of the conformance suite, on the data that each is registered with. Those that maximise nothing are left out.

.. list-table::
   :header-rows: 1
   :widths: 55 15 15 15

   * -
     - Proven
     - Argued
     - Open
   * - Is there a best answer?
     - 34
     - 144
     - 118
   * - How many peaks?
     - 18
     - 0
     - 278
   * - Does a climb with halved steps reach it?
     - 13
     - 0
     - 283
   * - Is the fit in hand it?
     - 19
     - 125
     - 152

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
     - Where
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *proven*
     - One, for data that are fitted, *proven*
     - Yes, from any start, or, with only units found failed or still running, from one better than every flat law, *proven*
     - At the fit, *proven*
     - :doc:`Proofs That a Fit Has a Solution` (Theorem 2, Theorem 3, Theorem 1, Theorem 4, Theorem 5, Theorem 6); ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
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
   * - Poisson, Geometric
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - At the fit, *argued*
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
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
   * - NegativeBinomial, BetaGeometric
     - Without windows, any censoring
     - Likelihood
     - Enough, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``
   * - Hypoexponential, two stages
     - Failures and right censored rows
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``
   * - Hypoexponential, any other
     - More stages, or left censored rows or intervals
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
   * - Discretize of a family above
     - Without windows, any censoring
     - Likelihood
     - Exact condition, *argued*
     - Open
     - Open
     - Open
     - ``univariate/parametric/_maximum_exists.py``
   * - ExpoWeibull, GeneralizedF, Beta4, a CustomDistribution, a PromotionTime
     - Without windows, any censoring
     - Likelihood
     - Open
     - Open
     - Open
     - Open
     -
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

  - *Exactly when:* No single failure time explains every row. (Each row says when its unit failed: at its age, for a failure; after it, for a unit still running; by it, for one found failed; within it, for an interval. Intervals that only touch at an age share it.) Failures at two different ages do not share one, nor do a failure and a unit still running at a later age. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running: the mean age itself for the Normal, Logistic, Gumbel and GumbelLEV. A failure of a DiscreteWeibull at the count k is read as one between k - 1 and k, so failures at 4 and 5 touch at 4 and are not enough. Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.Weibull.fit([4, 5])``, ``sp.Weibull.fit([5, 8], c=[0, 1])``, ``sp.Weibull.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.Weibull.fit([5, 5])``, ``sp.Weibull.fit([5, 3], c=[0, 1])``, ``sp.Weibull.fit([10, 20], c=[-1, 1])``, ``sp.Weibull.fit([[1, 3], [3, 5]], c=[2, 2])``

- **Exponential, Rayleigh** (Without windows, any censoring)

  - *Exactly when:* Some unit is known to have failed, and some unit to have lasted past age 0. One exact failure does both.
  - *Just enough:* ``sp.Exponential.fit([5])``, ``sp.Exponential.fit([5, 8], c=[-1, 1])``
  - *Just short:* ``sp.Exponential.fit([5, 8], c=[1, 1])``, ``sp.Exponential.fit([5, 8], c=[-1, -1])``

- **Exponential, Rayleigh** (With truncation, any censoring)

  - *Still refused by a count:* all

- **Poisson, Geometric** (Without windows, any censoring)

  - *Exactly when:* Some unit is known to have failed, and some unit to have lasted past the first possible value (0 for the Poisson, 1 for the Geometric).
  - *Just enough:* ``sp.Poisson.fit([0, 1])``, ``sp.Poisson.fit([0, 3], c=[0, 1])``, ``sp.Geometric.fit([2])``
  - *Just short:* ``sp.Poisson.fit([3, 4], c=[1, 1])``

- **BirnbaumSaunders** (Without windows, any censoring)

  - *Exactly when:* No single failure time explains every row, and the likelihood rises from both of the laws that the family tends to: one with half of the units never failing, and one with half failing at once. The slope from each is worked out from the data. Failures alone at two ages are enough.
  - *Just enough:* ``sp.BirnbaumSaunders.fit([4, 5])``
  - *Just short:* ``sp.BirnbaumSaunders.fit([5, 5])``, ``sp.BirnbaumSaunders.fit([4, 5, 90, 90, 90], c=[0, 0, 1, 1, 1])``

- **InverseGaussian** (Failures and right censored rows)

  - *Exactly when:* No single failure time explains every row, and the likelihood rises from the law with an infinite mean, F(x) = 2 Phi(-h / sqrt(x)) at its best h: the number of failures is above the sum of F / (1 - F) over the units still running.
  - *Just enough:* ``sp.InverseGaussian.fit([4, 5])``
  - *Just short:* ``sp.InverseGaussian.fit([5, 5])``, ``sp.InverseGaussian.fit([4, 5, 100, 100, 100], c=[0, 0, 1, 1, 1])``

- **InverseGaussian** (Without windows, any other censoring)

  - *Enough:* As for failures and right censored rows.
  - *There is none where:* One failure time explains every row.
  - *Just short:* ``sp.InverseGaussian.fit([5, 8], c=[0, -1])``

- **Gamma, Beta** (Without windows, any censoring)

  - *Exactly when:* No single failure time explains every row. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running (for the Beta, a higher mean of log(x / (1 - x))). Units all looked at once, at one age, have a best answer too, but a whole curve of them, among which the data cannot choose: they are refused.
  - *Just enough:* ``sp.Gamma.fit([4, 5])``, ``sp.Beta.fit([0.4, 0.5])``
  - *Just short:* ``sp.Gamma.fit([5, 5])``, ``sp.Gamma.fit([10, 20], c=[-1, 1])``, ``sp.Beta.fit([0.4, 0.5], c=[-1, 1])``

- **Gompertz** (Without windows, any censoring)

  - *Enough:* No single failure time explains every row, and some row is an exact failure or an interval. With neither, it is enough that the share found failed at the youngest age is below the share over all ages.
  - *There is none where:* One failure time explains every row; or no row is an exact failure or an interval, and the share found failed among the units inspected up to an age is never below the share over all ages.
  - *Just enough:* ``sp.Gompertz.fit([4, 5])``, ``sp.Gompertz.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.Gompertz.fit([5, 5])``, ``sp.Gompertz.fit([10, 20], c=[-1, 1])``

- **GeneralizedGamma** (Failures, without weights)

  - *Exactly when:* Some member of the family is more likely than both of the laws that it tends to: the best power law that ends at the last failure, and the best Pareto law from the first. The fit works it out over every parameter value; there is no simpler condition on the ages. Few failures often fall short.
  - *Just enough:* ``sp.GeneralizedGamma.fit([4, 7, 9, 12, 15, 21, 8, 10])``
  - *Just short:* ``sp.GeneralizedGamma.fit([1, 2, 3])``, ``sp.GeneralizedGamma.fit([4, 5, 6, 7])``

- **GeneralizedGamma** (Any other)

  - *Still refused by a count:* all

- **NegativeBinomial, BetaGeometric** (Without windows, any censoring)

  - *Enough:* The likelihood rises from the simpler law that the family tends to (a Poisson of x - 1, a Geometric), and, where no unit is known to have failed after 1, from a law whose units fail at 1 or never. For a NegativeBinomial on failures alone the first is that the variance of x (divided by n) is above the mean of x - 1.
  - *There is none where:* A NegativeBinomial on failures alone, with a variance not above the mean of x - 1; or no exact failure and no interval, and a share found failed that is never below its value over all ages.
  - *Just enough:* ``sp.NegativeBinomial.fit([1, 1, 2, 9])``
  - *Just short:* ``sp.NegativeBinomial.fit([3, 4, 4, 5])``

- **Hypoexponential, two stages** (Failures and right censored rows)

  - *Exactly when:* One failure after age 0.
  - *Just enough:* ``sp.Hypoexponential.fit([5], stages=2)``, ``sp.Hypoexponential.fit([5, 8], c=[0, 1], stages=2)``
  - *Just short:* ``sp.Hypoexponential.fit([5, 8], c=[1, 1], stages=2)``

- **Hypoexponential, any other** (More stages, or left censored rows or intervals)

  - *Still refused by a count:* all

- **Discretize of a family above** (Without windows, any censoring)

  - *Exactly when:* What the family behind it needs, with a failure at the count k read as one between k - 1 and k. So failures at 4 and 5 are not enough, as they touch at 4, and failures at 4 and 6 are.
  - *Just enough:* ``sp.Discretize(sp.Weibull).fit([4, 6])``
  - *Just short:* ``sp.Discretize(sp.Weibull).fit([4, 5])``, ``sp.Discretize(sp.Weibull).fit([5, 5])``

- **ExpoWeibull, GeneralizedF, Beta4, a CustomDistribution, a PromotionTime** (Without windows, any censoring)

  - *Still refused by a count:* ExpoWeibull, GeneralizedF, Beta4

- **Uniform** (Failures (it takes no other rows), with or without truncation)

  - *Exactly when:* Failures at two different ages. With right truncation, also no first failure exactly at its own limit.
  - *Just enough:* ``sp.Uniform.fit([4, 5])``
  - *Just short:* ``sp.Uniform.fit([5, 5])``, ``sp.Uniform.fit([4, 5], tr=[4, 6])``

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull** (With truncation, any censoring)

  - *Enough:* Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* One failure time explains every row; or no unit is known to have failed between two ages; or, for a Weibull, LogNormal, Normal and Gumbel with every unit entered late, the failures come too early: with y the age (its log for the first two) and l its value at entry, their mean y is below sum(y^2 - l^2) / (2 sum(y - l)) over all the units.
  - *Just enough:* ``sp.LogNormal.fit([1, 5], c=[0, 1], n=[3, 2], tl=[0, 1])``
  - *Just short:* ``sp.Weibull.fit([2.1, 9, 9, 9], c=[0, 1, 1, 1], tl=[2] * 4)``

- **Gompertz** (With truncation)

  - *Still refused by a count:* with a right truncation, unless some unit without one, running after its entry, is known to have failed by a later age

- **Gamma, Beta, BirnbaumSaunders, InverseGaussian and the other families** (With truncation)

  - *Still refused by a count:* every family but the Gamma, Beta, BirnbaumSaunders and InverseGaussian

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
     - Where
   * - With a limited share (``lfp=True``): Normal, LogNormal, Exponential, Rayleigh
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Exact condition, *proven*
     - One, *proven*
     - Open
     - At the fit, *proven*
     - :doc:`proofs/limited_share` (Theorem 1, Theorem 3, Theorem 5, Theorem 6); ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: Weibull, LogLogistic, Logistic, Gumbel, GumbelLEV; and the Normal, LogNormal, Exponential and Rayleigh with units found failed or intervals
     - Any other censoring, without windows
     - Likelihood
     - Exact condition, *proven*
     - Open
     - Open
     - At the fit, *argued* (most data; the cover of the parameters by triangles can give up, more often with no failure at a known age)
     - :doc:`proofs/limited_share` (Theorem 1, Theorem 2, Theorem 3, Theorem 4); ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With a limited share: Gamma, Beta
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Exact condition, *argued*
     - One, *proven*
     - Open
     - At the fit, *proven*
     - :doc:`proofs/limited_share` (Theorem 5, Theorem 6); ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``
   * - With a limited share: InverseGaussian
     - Failures at known ages and units still running, without windows
     - Likelihood
     - Open
     - One, *proven*
     - Open
     - At the fit, *proven*
     - :doc:`proofs/limited_share` (Theorem 5, Theorem 6); ``univariate/parametric/fitters/share_proof.py``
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
     - At the fit, *argued* (any family, on the data that it is proven on without zeros, but for a left censored row or an interval from 0; any censoring for the Weibull, LogNormal, LogLogistic, Exponential and Rayleigh)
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

- **With a limited share (lfp=True): Normal, LogNormal, Exponential, Rayleigh** (Failures at known ages and units still running, without windows)

  - *Exactly when:* For the Normal and LogNormal: failures at two different ages. For the Exponential and the Rayleigh: one failure. The units still running have no say, as they may never fail.
  - *Just enough:* ``sp.LogNormal.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``, ``sp.Exponential.fit([5, 20], c=[0, 1], lfp=True)``
  - *Just short:* ``sp.LogNormal.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``, ``sp.Exponential.fit([5, 20], c=[1, 1], lfp=True)``

- **With a limited share: Weibull, LogLogistic, Logistic, Gumbel, GumbelLEV; and the Normal, LogNormal, Exponential and Rayleigh with units found failed or intervals** (Any other censoring, without windows)

  - *Exactly when:* With a failure at a known age: no single failure time explains every unit that failed. Those still running have no say, as they may never fail. With none, and also no single failure time that explains them: the same. With none, and one that does: some member is at least as likely as the best law whose units all fail at one age or never. For an Exponential and a Rayleigh: a failure at a known age or in an interval that starts after 0; or, with units found failed and units still running alone, some member at least as likely as the same chance of failure at every age, as there is where the share found failed at the youngest age is below the share over all.
  - *Just enough:* ``sp.Weibull.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``, ``sp.Exponential.fit([5, 10], c=[1, -1], lfp=True)``
  - *Just short:* ``sp.Weibull.fit([5, 20], c=[0, 1], lfp=True)``, ``sp.Weibull.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``, ``sp.Exponential.fit([5, 10], c=[-1, 1], lfp=True)``

- **With a limited share: Gamma, Beta** (Failures at known ages and units still running, without windows)

  - *Exactly when:* Failures at two different ages.
  - *Just enough:* ``sp.Gamma.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Gamma.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: InverseGaussian** (Failures at known ages and units still running, without windows)

  - *Still refused by a count:* all

- **With a limited share: Gompertz; and the Gamma and Beta with units found failed or intervals** (Any other mix with a failure at a known age, without windows)

  - *Exactly when:* No single failure time explains every unit that failed.
  - *Just enough:* ``sp.Gompertz.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Gompertz.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With a limited share: any other family; and the Gamma, Beta and Gompertz with no failure at a known age** (Any that they take)

  - *Still refused by a count:* all

- **With zeros (zi=True)** (Without windows, any censoring)

  - *Exactly when:* Where no row but the zeros can be a zero: the other rows are what they would have to be without zeros, and some unit that did not fail at 0 was seen from the start. Where a left censored row or an interval from 0 can be one too, for a Weibull, LogNormal or LogLogistic with an exact failure above 0: no single failure time explains the rows that cannot.
  - *Still refused by a count:* the discrete families, GeneralizedGamma, GeneralizedF, ExpoWeibull, Beta4 and Uniform; with a left censored row every family but the Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel and GumbelLEV
  - *Just enough:* ``sp.Weibull.fit([0, 4, 5], zi=True)``
  - *Just short:* ``sp.Weibull.fit([0, 5, 5], zi=True)``

- **With both** (No left censored row and no interval from 0)

  - *Exactly when:* The rows that are not zeros are what a limited share needs, and some unit that did not fail at 0 was seen from the start.
  - *Still refused by a count:* BirnbaumSaunders, InverseGaussian, Hypoexponential, GeneralizedGamma, GeneralizedF, ExpoWeibull, Beta4, Uniform and the discrete families
  - *Just enough:* ``sp.Weibull.fit([0, 4, 5, 20], c=[0, 0, 0, 1], lfp=True, zi=True)``
  - *Just short:* ``sp.Weibull.fit([0, 5, 20], c=[0, 0, 1], lfp=True, zi=True)``

- **With an offset: Weibull, Gamma, LogLogistic, LogNormal, BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF** (Without windows, any censoring)

  - *There is none where:* The first failure is at a known age, and no unit is known to have failed by then. Where that is not so, nothing is proven.
  - *Still refused by a count:* all, and a Hypoexponential
  - *Just short:* ``sp.Weibull.fit([11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0], offset=True)``

- **With an offset: Exponential, Rayleigh, Gompertz** (Failures and right censored rows)

  - *Exactly when:* For the Exponential and the Rayleigh, some unit lasted beyond the first failure. For the Gompertz, failures at two different ages.
  - *Just enough:* ``sp.Exponential.fit([4, 5], offset=True)``, ``sp.Gompertz.fit([4, 5], offset=True)``
  - *Just short:* ``sp.Exponential.fit([5, 5], offset=True)``, ``sp.Gompertz.fit([4, 5], c=[0, 1], offset=True)``

- **With an offset: InverseGaussian** (Failures)

  - *Enough:* More than three failures for each one at the first age, and ages that are skewed to the right.
  - *There is none where:* Fewer than three failures for each one at the first age: two in all, say.
  - *Just enough:* ``sp.InverseGaussian.fit([4, 5, 6, 9], offset=True)``
  - *Just short:* ``sp.InverseGaussian.fit([4, 5], offset=True)``

- **With the position or the spread fixed: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV** (Without windows, any censoring)

  - *Exactly when:* With the spread fixed: some unit is known to have failed, and some to have been running at some age. With the position fixed: a failure at the fixed value does not explain every row; and with no exact failure and no interval, the chance of failure rises with age about it: the sum of (y - m) / F over the units found failed is above that of (y - m) / (1 - F) over those still running, with y the log age (the age for the Normal, Logistic, Gumbel and GumbelLEV), m the fixed value on that scale and F the chance of failure by it. Units all looked at once, at the fixed value, have the same likelihood whatever the spread, so that every one is the best: they are refused.
  - *Just enough:* ``sp.Weibull.fit([5], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 7})``
  - *Just short:* ``sp.Weibull.fit([5, 8], c=[1, 1], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 5})``

- **With a parameter fixed: any other family, or with an offset too** (Any that it takes)

  - *Still refused by a count:* all

- **MixtureModel** (Any)

  - *There is none where:* A component can shrink onto one failure at a known age. Those of an Exponential, a Rayleigh, a Hypoexponential and a discrete family cannot.
  - *Just short:* ``sp.MixtureModel.fit([1, 2, 3, 4, 6, 9, 20, 30, 33, 40], dist=sp.Weibull, m=2)``

- **RoystonParmar** (Any censoring)

  - *There is none where:* One failure time explains every row.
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
     - Where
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

  - *Exactly when:* There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off; and, but for an Exponential, failures whose ages the covariates explain exactly, such as one failure age in each group. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running. With every unit entered late, the likelihood must rise from the best law whose hazard is constant in the log age.
  - *Just enough:* ``sp.WeibullPH.fit([4, 7, 9], Z=[[0], [0], [1]])``, ``sp.ExponentialPH.fit([4, 9], Z=[[0], [1]])``
  - *Just short:* ``sp.WeibullPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.WeibullPH.fit([4, 9], Z=[[0], [1]])``, ``sp.ExponentialPH.fit([4, 9], Z=[[0], [1]], c=[0, 1])``

- **LogNormalAFT, AFT(LogLogistic), LogisticPO, PH(DiscreteWeibull)** (Any censoring)

  - *Exactly when:* There is no direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier. Two cases to look for: a group in which nobody failed, whose coefficient runs off; and, but for an Exponential, failures whose ages the covariates explain exactly, such as one failure age in each group. Where every unit was looked at once, those found failed must also be older, for their covariates, than those still running.
  - *Just enough:* ``sp.LogNormalAFT.fit([4, 7, 9], Z=[[0], [0], [1]])``
  - *Just short:* ``sp.LogNormalAFT.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``, ``sp.LogNormalAFT.fit([4, 9], Z=[[0], [1]])``

- **GammaAFT** (Any)

  - *There is none where:* There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.GammaAFT.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``

- **AcceleratedLife of a Weibull or an Exponential with a life model whose log life is a sum (all but Linear and GeneralLinear), and of a Gumbel with one of those two** (Any censoring; or failures and right censored rows with left truncation)

  - *Exactly when:* As for the regressions above, with the terms of the life model as the covariates. With one stress: failures at two stresses, and two different ages at one of them, are enough.
  - *Just enough:* ``sp.AcceleratedLife(sp.Weibull, sp.life_models.Power).fit([9, 7, 4], Z=[1, 1, 2])``
  - *Just short:* ``sp.AcceleratedLife(sp.Weibull, sp.life_models.Power).fit([9, 4], Z=[1, 2])``

- **AcceleratedLife of a LogNormal with a life model whose log life is a sum, and of a Normal with Linear or GeneralLinear** (Any censoring; or failures, truncated on either side)

  - *Exactly when:* As for the regressions above, with the terms of the life model as the covariates. With one stress: failures at two stresses, and two different ages at one of them, are enough.
  - *Just enough:* ``sp.AcceleratedLife(sp.LogNormal, sp.life_models.Power).fit([9, 7, 4], Z=[1, 1, 2])``
  - *Just short:* ``sp.AcceleratedLife(sp.LogNormal, sp.life_models.Power).fit([9, 4], Z=[1, 2])``

- **AcceleratedLife of a Logistic with Linear or GeneralLinear** (Any censoring)

  - *Exactly when:* As for the regressions above, with the terms of the life model as the covariates. With one stress: failures at two stresses, and two different ages at one of them, are enough.
  - *Just enough:* ``sp.AcceleratedLife(sp.Logistic, sp.life_models.Linear).fit([9, 7, 4], Z=[1, 1, 2])``
  - *Just short:* ``sp.AcceleratedLife(sp.Logistic, sp.life_models.Linear).fit([9, 4], Z=[1, 2])``

- **RoystonParmar on any scale with covariates, RoystonParmarPH, RoystonParmarPO** (Any censoring)

  - *There is none where:* There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.RoystonParmarPH.fit([4, 7, 9, 11, 13], Z=[[0], [0], [0], [0], [1]], c=[0, 0, 0, 0, 1])``

- **The other proportional hazards, accelerated failure time and proportional odds models** (Any)

  - *There is none where:* There is a direction in which the coefficients and the baseline can be moved for ever, from any values, that never makes a row less likely and makes one likelier: that of a group in which nobody failed, say.
  - *Just short:* ``sp.LogNormalPH.fit([4, 7, 9], Z=[[0], [0], [1]], c=[0, 0, 1])``

- **The other parametric additive hazards models** (Any)

  - *There is none where:* No unit is known to be alive after the last exact failure (or the coefficients can cancel the baseline there for those that are), and some coefficients add a hazard above 0 at every failure before it and one not below 0 at every other age seen.
  - *Just short:* ``sp.WeibullAH.fit([4, 5, 6, 9], Z=[[1], [1], [1], [0]])``

- **WeibullPromotionTimeCure, and that of a LogNormal, Gamma or Exponential** (Failures and right censored rows)

  - *There is none where:* The covariates explain every failure age exactly, so that one failure age in each group is enough for it; or no unit was still running; or the units still running were not followed for long enough to show that some never fail (where the log-likelihood is concave).

- **WeibullMixtureCure, and that of a LogNormal, Gamma or Exponential** (Failures and right censored rows)

  - *There is none where:* The covariates explain every failure age exactly, so that one failure age in each group is enough for it; or no unit was still running; or the units still running were not followed for long enough to show that some never fail (where the log-likelihood is concave).
  - *Just short:* ``sp.WeibullMixtureCure.fit([4, 5, 9], Z=[[0], [0], [0]])``

- **BinomialRegression, DiscreteTimeRegression, with any link** (Any that they take)

  - *Exactly when:* No combination of the coefficients separates the outcomes: none makes every outcome seen at least as likely, against each other one possible on its row, and one of them likelier.
  - *Just enough:* ``sp.BinomialRegression.fit([0, 1, 0, 1], [1] * 4, Z=[1, 2, 3, 4])``, ``sp.DiscreteTimeRegression.fit([1, 2, 3, 3], Z=[[1], [0], [1], [0]], c=[0, 0, 1, 1])``
  - *Just short:* ``sp.BinomialRegression.fit([0, 0, 1, 1], [1] * 4, Z=[1, 2, 3, 4])``, ``sp.DiscreteTimeRegression.fit([1, 2, 3, 3], Z=[[1], [1], [0], [0]], c=[0, 0, 1, 1])``

- **Service ageing** (Any)

  - *There is none where:* Some rate puts every exact failure at one effective age, with every other row consistent with a failure there (not for the Exponential); or, with the exponential rate, every failure is at the longest time since a service; or, with the power rate and both of its parameters free, some failure is.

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
     - Where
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

  - *Exactly when:* At least one event, and no combination of the covariates that separates the events: none for which, at every event time, those that fail have the largest value of all at risk (all the same value, with Breslow's or Efron's ties), and at one of them some other unit at risk has a smaller one. A group in which nobody failed is such a combination.
  - *Just enough:* ``sp.CoxPH.fit([1, 2, 3, 4], Z=[[0], [1], [0], [1]])``
  - *Just short:* ``sp.CoxPH.fit([1, 2, 3, 4], Z=[[1], [1], [0], [0]])``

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
     - Where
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
     - Where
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
     - Where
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

  - *Exactly when:* The events are not all at the latest age that any system was watched to. For ``CoxLewis``, nor all at the earliest age watched. For the other two, where no system was watched from 0, the events' mean log age is above sum(log(end)^2 - log(start)^2) / (2 sum(log(end) - log(start))) over the stretches watched. With covariates, also no combination of them that separates the events, as a group without an event does.
  - *Just enough:* ``sp.recurrent.CrowAMSAA.fit([3, 8])``, ``sp.recurrent.CoxLewis.fit([3, 8])``
  - *Just short:* ``sp.recurrent.CrowAMSAA.fit([8, 8])``, ``sp.recurrent.CoxLewis.fit([8, 8])``, ``sp.recurrent.CrowAMSAA.fit([4, 5, 90], c=[0, 0, 1], tl=3)``, ``sp.recurrent.ProportionalIntensityNHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2], c=[0, 0, 1])``

- **HPP, ProportionalIntensityHPP** (Any but right truncated)

  - *Exactly when:* At least one event. With covariates, also no combination of them that separates the events, as a group without an event does.
  - *Just enough:* ``sp.recurrent.HPP.fit([5])``, ``sp.recurrent.ProportionalIntensityHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2])``
  - *Just short:* ``sp.recurrent.HPP.fit([5], c=[1])``, ``sp.recurrent.ProportionalIntensityHPP.fit([3, 8, 9], Z=[[0], [0], [1]], i=[1, 1, 2], c=[0, 0, 1])``

- **GoelOkumoto, YamadaDelayedS, RayleighDefects** (Failures at known times)

  - *Exactly when:* The failures come earlier, on average, than the process that the model tends to would put them over the time watched. For one system watched from 0 to T, their mean time is below T / 2 for ``GoelOkumoto`` and 2 T / 3 for ``YamadaDelayedS``, and the mean of its square below T^2 / 2 for ``RayleighDefects``.
  - *Just enough:* ``sp.recurrent.GoelOkumoto.fit([1, 2, 3, 10])``, ``sp.recurrent.YamadaDelayedS.fit([3, 4, 5, 10])``, ``sp.recurrent.RayleighDefects.fit([3, 4, 5, 10])``
  - *Just short:* ``sp.recurrent.GoelOkumoto.fit([1, 8, 9, 10])``, ``sp.recurrent.YamadaDelayedS.fit([1, 8, 9, 10])``, ``sp.recurrent.RayleighDefects.fit([1, 8, 9, 10])``

- **InflectionS, MusaOkumoto, EffortClock, LittlewoodVerrall; GoelOkumoto, YamadaDelayedS and RayleighDefects on counts over intervals** (Any that they take)

  - *There is none where:* For ``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects``: every event was counted in the first interval watched.

- **JelinskiMoranda** (Any that it takes)

  - *Exactly when:* The n failures come early enough in the test: their mean time is below (n + 1) T / (2 n), with T the length of the test.
  - *Just enough:* ``sp.recurrent.JelinskiMoranda.fit([1, 2, 3, 10])``
  - *Just short:* ``sp.recurrent.JelinskiMoranda.fit([1, 8, 9, 10])``

- **CauseSpecificNHPP, CauseSpecificProportionalIntensity** (Any that they take)

  - *Exactly when:* What the fit of each cause needs by itself, in the rows above.

- **AndersenGill, PrenticeWilliamsPeterson, WeiLinWeissfeld, CauseSpecificAndersenGill** (Any that they take)

  - *Exactly when:* What ``CoxPH`` needs, of the start-stop rows.

- **Renewal and imperfect repair** (Any that they take)

  - *There is none where:* With covariates: some combination of them separates the items, as a group without a failure does; or the covariates explain every time between failures exactly, and no item ran longer without one.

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
     - Where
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

  - *Exactly when:* What the fit of each cause or transition needs by itself, in the rows above, where the units that left another way count as still running.
  - *Just enough:* ``sp.ParametricCompetingRisks.fit([4, 5, 6, 7], ["a", "a", "b", "b"], dist=sp.Weibull)``
  - *Just short:* ``sp.ParametricCompetingRisks.fit([4, 5, 7], ["a", "a", "b"], dist=sp.Weibull)``

- **CompetingRisksProportionalHazards, FineGray, with strata, late entry and weights** (Any that they take)

  - *Exactly when:* What ``CoxPH`` needs, of each cause. For ``FineGray`` the units that failed of another cause stay at risk to the end.
  - *Just enough:* ``sp.FineGray.fit([1, 2, 3, 4], [[0], [1], [0], [1]], ["a", "a", "a", "b"], event="a")``
  - *Just short:* ``sp.FineGray.fit([1, 2, 3, 4], [[1], [1], [0], [0]], ["a", "a", "b", "b"], event="a")``

- **MultiStateProportionalHazards** (Any that it takes)

  - *Exactly when:* What ``CoxPH`` needs, of the stacked transitions.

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
     - Where
   * - The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - None on some data, *argued*
     - Open
     - Open
     - At the fit, *argued* (most data, where the fits of the margins are proven too)
     - ``multivariate/parametric/copula/_proof.py``, :doc:`Parametric Estimation`
   * - The Gaussian copula of more series, and a ``Vine`` whose later trees are independence
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Open
     - Open
     - Open
     - At the fit, *argued* (every row observed in every series, where the fits of the margins are proven too)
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

  - *There is none where:* Every row is seen in both series and is at the same fitted probability in both; or every row is likeliest at perfect dependence, which no member of the family reaches.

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
     - Where
   * - ``GammaProcess``
     - Without stresses, no increment of 0
     - Likelihood
     - Exact condition, *proven*
     - One, *proven*
     - Yes, *proven*
     - At the fit, *proven* (readings with less than about 1e-5 of noise leave too few digits)
     - :doc:`proofs/degradation_joint` (Theorem 1, Theorem 2, Theorem 3, Theorem 4); ``degradation/_process_proof.py``
   * - ``GammaProcess``
     - Without stresses, some increments of 0
     - Likelihood
     - Exact condition, *proven*
     - Open
     - Open
     - At the fit, *proven* (with maximum_check())
     - :doc:`proofs/degradation_joint` (Theorem 1, Theorem 7); ``degradation/_process_proof.py``, ``degradation/_zero_proof.py``
   * - ``GammaProcess``
     - With stresses
     - Likelihood
     - Exact condition, *proven*
     - More than one, the most not known, *proven*
     - No, *proven*
     - At the fit, *proven* (with maximum_check(), without increments of 0; one or two covariates, and most data with three)
     - :doc:`proofs/degradation_joint` (Theorem 1, Theorem 2, Theorem 5, Theorem 6); ``degradation/_process_proof.py``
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
     - Exact condition, *proven*
     - One, *proven*
     - Open
     - At the fit, *proven*
     - :doc:`proofs/degradation_joint` (Theorem 8, Theorem 9); ``degradation/process_models.py``, ``degradation/_process_proof.py``
   * - ``WienerProcess``
     - With stresses
     - Likelihood
     - Exact condition, *proven*
     - More than one, the most not known, *proven*
     - No, *proven*
     - At the fit, *proven* (one covariate; more with maximum_check())
     - :doc:`proofs/degradation_joint` (Theorem 8, Theorem 9, Theorem 10); ``degradation/_process_proof.py``
   * - ``DestructiveDegradation``
     - A Normal, LogNormal, Logistic, Gumbel or GumbelLEV response, any censoring
     - Likelihood
     - Exact condition, *proven*
     - One, for data that are fitted, *proven*
     - Yes, from any start, or, with only censored readings, from one better than every flat law, *proven*
     - At the fit, *proven*
     - :doc:`proofs/degradation_joint` (Theorem 11); :doc:`Proofs That a Fit Has a Solution` (Theorem 4, Theorem 5, Theorem 6); ``degradation/_destructive_proof.py``
   * - ``DestructiveDegradation``
     - A Weibull or LogLogistic response
     - Likelihood
     - Enough, *proven*
     - One, for readings at just two times, *proven*
     - Open
     - At the fit, *proven* (readings at just two times)
     - :doc:`proofs/degradation_joint` (Theorem 12); :doc:`Proofs That a Fit Has a Solution` (Theorem 5, Theorem 6); ``degradation/_destructive_proof.py``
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
     - None on some data, *proven*
     - Open
     - Open
     - Open
     - :doc:`proofs/degradation_joint` (Theorem 18, Theorem 19); ``univariate/joint/_exists.py``, ``univariate/joint/joint_ph.py``

*What the data need for a best answer to exist*

- **GammaProcess** (Without stresses, no increment of 0)

  - *Exactly when:* At least two increments (between readings of one unit, or of several) with different rates: the change over the time it took. One unit read three times does, or two units read twice.
  - *Just enough:* ``sp.degradation.GammaProcess.fit([0, 1, 2], [0, 1, 3], [1, 1, 1], 20)``, ``sp.degradation.GammaProcess.fit([0, 1, 0, 2], [0, 1, 0, 3], [1, 1, 2, 2], 20)``
  - *Just short:* ``sp.degradation.GammaProcess.fit([0, 1], [0, 1], [1, 1], 20)``, ``sp.degradation.GammaProcess.fit([0, 1, 3], [0, 0.1, 0.3], [1, 1, 1], 20)``

- **GammaProcess** (Without stresses, some increments of 0)

  - *Exactly when:* Two increments that are not 0 with different rates; or, where those all have one rate, some increment of 0 over a time in which that rate gives more than the resolution.
  - *Just enough:* ``sp.degradation.GammaProcess.fit([0, 1, 2, 4], [0, 1, 1, 4], [1, 1, 1, 1], 20)``, ``sp.degradation.GammaProcess.fit([0, 1, 3], [0, 1, 1], [1, 1, 1], 20)``
  - *Just short:* ``sp.degradation.GammaProcess.fit([0, 1, 2], [0, 1, 1], [1, 1, 1], 20)``

- **GammaProcess** (With stresses)

  - *Exactly when:* Increments at more different stresses than there are covariates, none of these a mix of the others. No coefficients that give every increment one rate on the stress clock: with one covariate and two stresses, some stress has increments of two rates. And of increments of 0 (one covariate): the others are at two stresses or more, or those of 0 are at stresses on both sides of the others' one.
  - *Just enough:* ``sp.degradation.GammaProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``
  - *Just short:* ``sp.degradation.GammaProcess.fit([0, 1, 2, 0, 1], [0, 1, 2, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``, ``sp.degradation.GammaProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 0], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``

- **WienerProcess** (Without stresses)

  - *Exactly when:* At least two increments (between readings of one unit, or of several) with different rates: the change over the time it took. One unit read three times does, or two units read twice.
  - *There is none where:* A path that does not rise overall has a best answer too, a drift of 0 or below, and is refused as it need not reach the threshold.
  - *Just enough:* ``sp.degradation.WienerProcess.fit([0, 1, 2], [0, 1, 3], [1, 1, 1], 20)``
  - *Just short:* ``sp.degradation.WienerProcess.fit([0, 1, 3], [0, 0.1, 0.3], [1, 1, 1], 20)``

- **WienerProcess** (With stresses)

  - *Exactly when:* Increments at more different stresses than there are covariates, none of these a mix of the others, and no coefficients that give every increment one rate on the stress clock. Where some increments are exactly 0 (one covariate): the mean stress of all increments is neither below the least stress at which something moved nor above the greatest.
  - *Just enough:* ``sp.degradation.WienerProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``
  - *Just short:* ``sp.degradation.WienerProcess.fit([0, 1, 2, 0, 1], [0, 1, 2, 0, 4], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``, ``sp.degradation.WienerProcess.fit([0, 1, 2, 0, 1], [0, 1, 3, 0, 0], [1, 1, 1, 2, 2], 20, Z=[0, 0, 0, 1, 1])``

- **DestructiveDegradation** (A Normal, LogNormal, Logistic, Gumbel or GumbelLEV response, any censoring)

  - *Exactly when:* For one best answer: three units or more with exact readings, measured at two times or more, that do not all lie on one path. (At a single time a whole line of paths is equally good, and the fit refuses to pick one.) With fewer exact readings, the censored readings must hold the path: moved in any direction for ever, its slope and spread included, it makes some reading less likely.
  - *Just enough:* ``sp.degradation.DestructiveDegradation.fit([1, 1, 2], [9, 7, 8], 2, distribution='Normal')``
  - *Just short:* ``sp.degradation.DestructiveDegradation.fit([1, 1, 1], [9, 7, 8], 2, distribution='Normal')``, ``sp.degradation.DestructiveDegradation.fit([1, 2, 3], [9, 8, 7], 2, distribution='Normal')``

- **DestructiveDegradation** (A Weibull or LogLogistic response)

  - *Enough:* Three units or more with exact readings, measured at two times or more, that do not all lie on one path; and no reading known only to be below a level at a time outside theirs.
  - *There is none where:* Every exact reading lies on one path, and no censored one speaks against it.
  - *Just enough:* ``sp.degradation.DestructiveDegradation.fit([1, 1, 2], [9, 7, 8], 2, distribution='Weibull')``
  - *Just short:* ``sp.degradation.DestructiveDegradation.fit([1, 2, 3], [9, 8, 7], 2, distribution='Weibull')``

- **Joint models of a marker and a life** (Any that they take)

  - *There is none where:* Every item is still running; the hazard's covariates separate the items that failed from the others; one law and the covariates give every failure age exactly; or every item's readings of a marker lie exactly on its path.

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
     - Where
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
     - ``linear``, ``logarithmic``, ``lloyd-lipow``, ``quadratic``
     - MSE
     - Exact condition, *proven*
     - Open
     - Open
     - At the fit, *proven*
     - :doc:`proofs/degradation_joint` (Theorem 13); ``degradation/_path_proof.py``
   * - ``DegradationAnalysis``: the paths
     - A spline
     - MSE
     - Enough, *proven*
     - Open
     - Open
     - At the fit, *proven*
     - :doc:`proofs/degradation_joint` (Theorem 13); ``degradation/_path_proof.py``
   * - ``DegradationAnalysis``: the paths
     - ``exponential``, ``power``
     - MSE
     - Enough, *proven*
     - More than one, the most not known, *proven*
     - Open
     - Open
     - :doc:`proofs/degradation_joint` (Theorem 14); ``degradation/_path_proof.py``
   * - ``DegradationAnalysis``: the paths
     - ``michaelis-menten``, ``offset-exponential``, ``gompertz``
     - MSE
     - None on some data, *proven*
     - Open
     - Open
     - Open
     - :doc:`proofs/degradation_joint` (Theorem 15); ``degradation/_path_proof.py``

*What the data need for a best answer to exist*

- **Every family with how="MPS"** (Any that it takes)

  - *Still refused by a count:* all

- **Every family with how="MSE"** (Any that it takes)

  - *Still refused by a count:* all

- **Every family with how="MOM"** (Failures)

  - *Still refused by a count:* all

- **DegradationAnalysis: the paths** (``linear``, ``logarithmic``, ``lloyd-lipow``, ``quadratic``)

  - *Exactly when:* Each unit is read at as many different times as its path has parameters: two for a line, three for a quadratic. With fewer, any number of paths fit it equally well.

- **DegradationAnalysis: the paths** (A spline)

  - *Enough:* One best path, and no other: readings at as many different times as it has parameters, and spread among its knots. (Bunched, they leave a bend free, and the path of the smallest parameters is given.)

- **DegradationAnalysis: the paths** (``exponential``, ``power``)

  - *Enough:* Each unit is read at two different times or more, every reading above 0.

- **DegradationAnalysis: the paths** (``michaelis-menten``, ``offset-exponential``, ``gompertz``)

  - *There is none where:* An offset exponential, of a unit read at three times whose middle reading is the highest or the lowest.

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
     - Where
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
