.. This page is written by scripts/proof_record.py from
   surpyval/tests/conformance/proof_record.toml; do not edit it by
   hand.

Proof Record
============

A fit looks for the parameter values that are the best by some measure, the likelihood most often. Two things can be asked of it: whether any values are the best at all, and whether the fit's are. This page is the record of what is proven of both, for every model and measure. :doc:`Parametric Estimation` explains the proofs, under "Proof of the maximum".

A model says the same of its own fit. ``model.maximum`` is ``'verified'`` where the fit is proven to be the best, and ``model.maximum_exists`` is ``True`` where some values are proven to be, ``False`` where none are, and ``None`` where neither is known. ``model.maximum_check()`` tries a proof that is too slow for every fit, where the model has one, and says what it found.

Whether there is one depends on the data. Under each table is what they need, where that is known: a condition that decides it (*exactly when*), or one that is proven to be *enough*, with the data that are proven to have none. Data that fall short are refused, and the fits beside each condition are on the two sides of it.

*Is there a best answer?*

- *Always*: there is one, on any data that the fit takes.
- *Tested before the fit*: the data are tested before the fit, and refused where they leave none. Where the data do not settle it, the fit has to be better than every simpler law that it could run to.
- *Known where the fit is proven*: a fit that is proven to be the best shows that there is one. Of any other it is not known.
- *The data decide it*: there is none on some data, where other values are always better. The model says so: its ``maximum`` is ``'local maximum'`` and its ``maximum_exists`` is ``False``. The fit is then the usual estimate, a peak.
- *No*: other values are always better, whatever the data.
- *Not known*: no proof either way. It is no sign of a fault.

*Is the fit proven to be it?* *Yes* is on the data that the row names, wherever they have a best answer. *No* does not say that the fit is wrong: it passed the checks where the search stopped, or it says that it did not.

*Is a peak near it proven?* is asked where there can be no best answer: whether the fit is proven to be at a peak all the same, and in which region that is the highest.

Totals
------

The models of the conformance suite, by the two answers for the data that each is registered with, and by whether the fit is proven. Those that maximise nothing are left out.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Is there a best answer?
     - Yes
     - On some data
     - No
     - Models
   * - Always
     - 4
     - 0
     - 0
     - 4
   * - Tested before the fit
     - 57
     - 14
     - 8
     - 79
   * - Known where the fit is proven
     - 17
     - 56
     - 0
     - 73
   * - The data decide it
     - 0
     - 0
     - 10
     - 10
   * - Not known
     - 0
     - 0
     - 130
     - 130

One sample, by maximum likelihood
---------------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Exponential, Rayleigh
     - With truncation, any censoring
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Poisson, Geometric
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: counts that are all at the first value have none, and are fitted with a warning
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - BirnbaumSaunders
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - InverseGaussian
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: exact for failures and right censored rows; with others some data are left to the fit
     - On some data: failures and right censored rows
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gamma, Beta
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - On some data: failures
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: with left and right censored rows alone, some data are left to the fit
     - On some data: failures and right censored rows
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Failures, without weights
     - Likelihood
     - Tested before the fit
     - On some data: all but near a tie with a law that the family tends to
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_generalized_gamma_maximum.py``, :doc:`Parametric Estimation`
   * - GeneralizedGamma
     - Any other
     - Likelihood
     - Not known
     - No
     -
     -
   * - NegativeBinomial, BetaGeometric
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: where the data do not settle it, the fit has to beat the simpler laws
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/_edge_laws.py``
   * - Hypoexponential, two stages
     - Failures and right censored rows
     - Likelihood
     - Tested before the fit
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - Discretize of a family above
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - ExpoWeibull, GeneralizedF, Beta4, a CustomDistribution, a PromotionTime
     - Without windows, any censoring
     - Likelihood
     - Not known
     - No
     -
     -
   * - Uniform, Binomial, Bernoulli, FixedEventProbability, ExactEventTime
     - Any that they take
     - Likelihood
     - Known where the fit is proven
     - On some data: the fits by a formula
     -
     - ``univariate/parametric/fitters/closed_form.py``, ``univariate/parametric/distributions/binomial.py``, :doc:`Parametric Estimation`
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull
     - With truncation, any censoring
     - Likelihood
     - Tested before the fit: where the rows do not settle it, the fit has to beat the simpler laws
     - On some data: Weibull and Gumbel: failures and right censored rows, with left truncation; Normal and LogNormal: failures, truncated on either side, or failures and right censored rows, with left truncation
     -
     - ``univariate/parametric/fitters/_truncated_maximum.py``, ``univariate/parametric/fitters/one_peak.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gompertz
     - With truncation
     - Likelihood
     - Known where the fit is proven
     - On some data: failures and right censored rows, with left truncation
     -
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - Gamma, Beta, BirnbaumSaunders, InverseGaussian and the other families
     - With truncation
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     -

*What the data need for a best answer to exist*

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull** (Without windows, any censoring)

  - *Exactly when:* No single failure time explains every row. (Each row says when its unit failed: at its age, for a failure; after it, for a unit still running; by it, for one found failed; within it, for an interval. Intervals that only touch at an age share it.) Two failures at different ages do, or one failure and a unit still running at a later age. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running: the mean age itself for the Normal, Logistic, Gumbel and GumbelLEV.
  - *Just enough:* ``sp.Weibull.fit([4, 5])``, ``sp.Weibull.fit([5, 8], c=[0, 1])``, ``sp.Weibull.fit([5, 10, 20, 40], c=[1, -1, 1, -1])``
  - *Just short:* ``sp.Weibull.fit([5, 5])``, ``sp.Weibull.fit([5, 3], c=[0, 1])``, ``sp.Weibull.fit([10, 20], c=[-1, 1])``, ``sp.Weibull.fit([[1, 3], [3, 5]], c=[2, 2])``

- **Exponential, Rayleigh** (Without windows, any censoring)

  - *Exactly when:* Some unit is known to have failed, and some unit to have lasted past age 0. One exact failure does both.
  - *Just enough:* ``sp.Exponential.fit([5])``, ``sp.Exponential.fit([5, 8], c=[-1, 1])``
  - *Just short:* ``sp.Exponential.fit([5, 8], c=[1, 1])``, ``sp.Exponential.fit([5, 8], c=[-1, -1])``

- **Poisson, Geometric** (Without windows, any censoring)

  - *Exactly when:* Some unit is known to have failed, and some to have failed after the first possible value (0 for the Poisson, 1 for the Geometric).
  - *Just enough:* ``sp.Poisson.fit([0, 1])``, ``sp.Geometric.fit([2])``
  - *Just short:* ``sp.Poisson.fit([3, 4], c=[1, 1])``

- **BirnbaumSaunders** (Without windows, any censoring)

  - *Exactly when:* No single failure time explains every row, and the likelihood rises from both of the laws that the family tends to: one with half of the units never failing, and one with half failing at once. The slope from each is worked out from the data. Failures alone at two ages are enough.
  - *Just enough:* ``sp.BirnbaumSaunders.fit([4, 5])``
  - *Just short:* ``sp.BirnbaumSaunders.fit([5, 5])``, ``sp.BirnbaumSaunders.fit([4, 5, 90, 90, 90], c=[0, 0, 1, 1, 1])``

- **InverseGaussian** (Without windows, any censoring)

  - *Exactly when:* No single failure time explains every row, and the likelihood rises from the law with an infinite mean, F(x) = 2 Phi(-h / sqrt(x)) at its best h: the number of failures is above the sum of F / (1 - F) over the units still running. This is exact for failures and units still running; with other rows it is enough.
  - *Just enough:* ``sp.InverseGaussian.fit([4, 5])``
  - *Just short:* ``sp.InverseGaussian.fit([5, 5])``, ``sp.InverseGaussian.fit([4, 5, 100, 100, 100], c=[0, 0, 1, 1, 1])``

- **Gamma, Beta** (Without windows, any censoring)

  - *Exactly when:* No single failure time explains every row. With no exact failure and no interval, the units found failed must also have a higher mean log age than those still running (for the Beta, a higher mean of log(x / (1 - x))).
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

- **NegativeBinomial, BetaGeometric** (Without windows, any censoring)

  - *Enough:* The likelihood rises from the simpler law that the family tends to (a Poisson of x - 1, a Geometric), and, where no unit is known to have failed after 1, from a law whose units fail at 1 or never. For a NegativeBinomial on failures alone the first is that the variance of x (divided by n) is above the mean of x - 1.
  - *There is none where:* A NegativeBinomial on failures alone, with a variance not above the mean of x - 1; or no exact failure and no interval, and a share found failed that is never below its value over all ages.
  - *Just enough:* ``sp.NegativeBinomial.fit([1, 1, 2, 9])``
  - *Just short:* ``sp.NegativeBinomial.fit([3, 4, 4, 5])``

- **Hypoexponential, two stages** (Failures and right censored rows)

  - *Exactly when:* One failure after age 0.
  - *Just enough:* ``sp.Hypoexponential.fit([5], stages=2)``, ``sp.Hypoexponential.fit([5, 8], c=[0, 1], stages=2)``
  - *Just short:* ``sp.Hypoexponential.fit([5, 8], c=[1, 1], stages=2)``

- **Discretize of a family above** (Without windows, any censoring)

  - *Exactly when:* What the family behind it needs, with a failure at the count k read as one between k - 1 and k. So failures at 4 and 5 are not enough, as they touch at 4, and failures at 4 and 6 are.
  - *Just enough:* ``sp.Discretize(sp.Weibull).fit([4, 6])``
  - *Just short:* ``sp.Discretize(sp.Weibull).fit([4, 5])``, ``sp.Discretize(sp.Weibull).fit([5, 5])``

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, DiscreteWeibull** (With truncation, any censoring)

  - *Enough:* Four things: some unit with no left truncation is known to have been running at some age; some unit with no right truncation is known to have failed by some age; some unit is known to have been running at one age and to have failed by another (an exact failure is), in a window open on one side at least; and no single failure time explains every row. Where the first three are not all so there can still be a maximum: the fit has to be more likely than the best law that the family tends to.
  - *There is none where:* One failure time explains every row; or no unit is known to have failed between two ages; or, for a Weibull, LogNormal, Normal and Gumbel with every unit entered late, the failures come too early: with y the age (its log for the first two) and l its value at entry, their mean y is below sum(y^2 - l^2) / (2 sum(y - l)) over all the units.
  - *Just enough:* ``sp.LogNormal.fit([1, 5], c=[0, 1], n=[3, 2], tl=[0, 1])``
  - *Just short:* ``sp.Weibull.fit([2.1, 9, 9, 9], c=[0, 1, 1, 1], tl=[2] * 4)``

One sample, with an option
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - With a limited share (``lfp=True``): Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, Exponential, Rayleigh, Gamma, Beta, InverseGaussian, Gompertz
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: not for an InverseGaussian, nor for a Gamma, Beta or Gompertz without an exact failure
     - On some data: any censoring for the first nine; failures and right censored rows for the Gamma, Beta and InverseGaussian
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With zeros (``zi=True``)
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit: where the zeros split off, or for a Weibull, LogNormal or LogLogistic with an exact failure above 0
     - On some data: any family, on the data that it is proven on without zeros, but for a left censored row or an interval from 0; any censoring for the Weibull, LogNormal, LogLogistic, Exponential and Rayleigh
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With both
     - No left censored row and no interval from 0
     - Likelihood
     - Tested before the fit
     - On some data: the families of a limited share, on its data
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/share_proof.py``, :doc:`Parametric Estimation`
   * - With an offset: Weibull, Gamma, LogLogistic, LogNormal, BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF
     - Without windows, any censoring
     - Likelihood
     - The data decide it: none where the first failure is exact and no unit is known to have failed by then, as the likelihood rises without limit while the offset closes on it
     - No
     - No
     - ``univariate/parametric/fitters/no_ceiling.py``, :doc:`Parametric Estimation`
   * - With an offset: Exponential, Rayleigh, Gompertz
     - Failures and right censored rows
     - Likelihood
     - Tested before the fit
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - With an offset: InverseGaussian
     - Failures
     - Likelihood
     - Tested before the fit: where the data do not settle it, the fit has to beat the limits
     - No
     -
     - ``univariate/parametric/_maximum_exists.py``
   * - With the position or the spread ``fixed``: Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV
     - Without windows, any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/_maximum_exists.py``, ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`
   * - MixtureModel
     - Any
     - Likelihood
     - The data decide it: none where a component can shrink onto one exact failure, which that of an Exponential or a Rayleigh cannot
     - No
     - No
     - ``univariate/parametric/fitters/no_ceiling.py``, :doc:`Parametric Estimation`
   * - RoystonParmar
     - Any censoring
     - Likelihood
     - Known where the fit is proven
     - On some data: where the fitted spline rises everywhere; with ``df=1`` also failures and right censored rows with left truncation
     -
     - ``univariate/parametric/fitters/concave.py``, :doc:`Parametric Estimation`

*What the data need for a best answer to exist*

- **With a limited share (lfp=True): Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, Exponential, Rayleigh, Gamma, Beta, InverseGaussian, Gompertz** (Without windows, any censoring)

  - *Exactly when:* With an exact failure: no single failure time explains every unit that failed. Those still running count for nothing here, as they may never fail. (An Exponential and a Rayleigh need only a failure, and a unit that lasted past age 0.) Without an exact failure, for the first seven, some member has to be more likely than the best law whose units fail at one age or never.
  - *Just enough:* ``sp.Weibull.fit([4, 5, 20], c=[0, 0, 1], lfp=True)``
  - *Just short:* ``sp.Weibull.fit([5, 20], c=[0, 1], lfp=True)``, ``sp.Weibull.fit([5, 5, 20], c=[0, 0, 1], lfp=True)``

- **With zeros (zi=True)** (Without windows, any censoring)

  - *Exactly when:* Where no row but the zeros can be a zero: the other rows are what they would have to be without zeros, and some unit that did not fail at 0 was seen from the start. Where a left censored row or an interval from 0 can be one too, for a Weibull, LogNormal or LogLogistic with an exact failure above 0: no single failure time explains the rows that cannot.
  - *Just enough:* ``sp.Weibull.fit([0, 4, 5], zi=True)``
  - *Just short:* ``sp.Weibull.fit([0, 5, 5], zi=True)``

- **With both** (No left censored row and no interval from 0)

  - *Exactly when:* The rows that are not zeros are what a limited share needs, and some unit that did not fail at 0 was seen from the start.
  - *Just enough:* ``sp.Weibull.fit([0, 4, 5, 20], c=[0, 0, 0, 1], lfp=True, zi=True)``
  - *Just short:* ``sp.Weibull.fit([0, 5, 20], c=[0, 0, 1], lfp=True, zi=True)``

- **With an offset: Weibull, Gamma, LogLogistic, LogNormal, BirnbaumSaunders, ExpoWeibull, GeneralizedGamma, GeneralizedF** (Without windows, any censoring)

  - *There is none where:* The first failure is at a known age, and no unit is known to have failed by then. Where that is not so, nothing is proven.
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

  - *Exactly when:* With the spread fixed: some unit is known to have failed, and some to have been running at some age. With the position fixed: a failure at the fixed value does not explain every row; and with no exact failure and no interval, the chance of failure rises with age about it: the sum of (y - m) / F over the units found failed is above that of (y - m) / (1 - F) over those still running, with y the log age (the age for the Normal, Logistic, Gumbel and GumbelLEV), m the fixed value on that scale and F the chance of failure by it.
  - *Just enough:* ``sp.Weibull.fit([5], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 7})``
  - *Just short:* ``sp.Weibull.fit([5, 8], c=[1, 1], fixed={"beta": 2})``, ``sp.Weibull.fit([5], fixed={"alpha": 5})``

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
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``WeibullPH``, ``WeibullAFT``, ``ExponentialPH``, ``ExponentialAFT``, ``GumbelPH``, ``PH(Geometric)``
     - Any censoring; or failures and right censored rows with left truncation
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``LogNormalAFT``, ``AFT(LogLogistic)``, ``LogisticPO``, ``PH(DiscreteWeibull)``
     - Any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``GammaAFT``
     - Any
     - Likelihood
     - Known where the fit is proven: data proven to have none are refused
     - On some data: failures; with the shape ``fixed``, any censoring
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Weibull or an Exponential with a life model whose log life is a sum (all but ``Linear`` and ``GeneralLinear``), and of a Gumbel with one of those two
     - Any censoring; or failures and right censored rows with left truncation
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a LogNormal with a life model whose log life is a sum, and of a Normal with ``Linear`` or ``GeneralLinear``
     - Any censoring; or failures, truncated on either side
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Logistic with ``Linear`` or ``GeneralLinear``
     - Any censoring
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_no_maximum.py``, ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` of a Gamma with a life model whose log life is a sum
     - Any
     - Likelihood
     - Known where the fit is proven
     - On some data: failures; with the shape ``fixed``, any censoring
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``AcceleratedLife`` with any other life model
     - Any
     - Likelihood
     - Known where the fit is proven
     - On some data: at as many different stresses as the life model has parameters, of a distribution and on data in the rows above
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - ``RoystonParmar`` on any scale with covariates, ``RoystonParmarPH``, ``RoystonParmarPO``
     - Any censoring
     - Likelihood
     - Known where the fit is proven: data proven to have none are refused
     - On some data: where the fitted spline rises everywhere; on the hazard scale with ``df=1`` also failures and right censored rows with left truncation
     -
     - ``univariate/regression/_fit_skeleton.py``, :doc:`Parametric Estimation`
   * - The other proportional hazards, accelerated failure time and proportional odds models
     - Any
     - Likelihood
     - Not known: data proven to have none are refused
     - No
     -
     - ``univariate/regression/_no_maximum.py``
   * - ``ExponentialAH``, ``AH(Rayleigh)``
     - Any censoring and truncation
     - Likelihood
     - Known where the fit is proven
     - On some data: any censoring, with or without left truncation, unless the baseline is estimated at 0; for ``ExponentialAH`` with any truncation where the rate and every row's hazard are above 0
     -
     - ``univariate/regression/additive_hazards/_proof.py``, :doc:`Parametric Estimation`
   * - The other parametric additive hazards models
     - Any
     - Likelihood
     - The data decide it: none, on most data, where the baseline can gather at the last failure and the likelihood rises without limit
     - No
     - No
     - ``univariate/regression/additive_hazards/_ridge.py``
   * - ``Distributional`` regressions
     - Any
     - Likelihood
     - Known where the fit is proven: with covariates on the spread there can be none
     - On some data: with covariates on the parameter that sets the life and no other: any censoring for all but the Gamma, and for a Weibull, Exponential or Gumbel also failures and right censored rows with left truncation; failures for a Gamma
     -
     - ``univariate/regression/distributional/_concave.py``, :doc:`Parametric Estimation`
   * - ``WeibullPromotionTimeCure``, and that of a LogNormal, Gamma or Exponential
     - Failures and right censored rows
     - Likelihood
     - Known where the fit is proven
     - On some data: with covariates on ``theta``; with left truncation too, but for the Weibull
     -
     - ``univariate/regression/distributional/_concave.py``, ``univariate/regression/distributional/_one_shape.py``, :doc:`Parametric Estimation`
   * - ``WeibullMixtureCure``, and that of a LogNormal, Gamma or Exponential
     - Failures and right censored rows
     - Likelihood
     - Known where the fit is proven
     - On some data: with covariates that only name groups
     -
     - ``univariate/regression/distributional/_concave.py``, ``univariate/regression/distributional/_one_shape.py``, :doc:`Mixture-Cure Regression`, :doc:`Parametric Estimation`
   * - ``LogLogisticMixtureCure``, ``LogLogisticPromotionTimeCure``
     - Any
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``WeibullZeroInflated``, and that of a LogNormal, LogLogistic or Exponential
     - Any censoring that leaves it said which units failed at 0
     - Likelihood
     - Known where the fit is proven
     - On some data: with covariates on ``f0`` and the life
     -
     - ``univariate/regression/distributional/_concave.py``, :doc:`Parametric Estimation`
   * - ``GammaZeroInflated``
     - Any
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``BinomialRegression``, ``DiscreteTimeRegression``, with any link
     - Any that they take
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/trials_maximum.py``, :doc:`On-Demand Failure Regression`, :doc:`Discrete-Time Hazard Regression`
   * - Equivalent time scales
     - Any
     - Likelihood
     - Not known
     - No
     -
     -
   * - Service ageing
     - Any
     - Likelihood
     - Not known: some fits find that there is none, and say so
     - No
     -
     -
   * - ``ExcessHazard``
     - Any
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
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

  - *There is none where:* The covariates explain every failure age exactly, so that one failure age in each group is enough for it; or no unit was still running; or the units still running were not followed for long enough to show that some never fail (proven where the log-likelihood is concave).

- **WeibullMixtureCure, and that of a LogNormal, Gamma or Exponential** (Failures and right censored rows)

  - *There is none where:* The covariates explain every failure age exactly, so that one failure age in each group is enough for it; or no unit was still running; or the units still running were not followed for long enough to show that some never fail (proven where the log-likelihood is concave).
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
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``CoxPH``, with any ties, strata, late entry and weights
     - Any that it takes
     - Partial likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``univariate/regression/proportional_hazards/cox_separation.py``, :doc:`Parametric Estimation`
   * - ``CoxPH.fit_case_cohort``, with any of its methods, and ``fit_nested_case_control``
     - Any that they take
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``utils/maximum_proof.py``, :doc:`Parametric Estimation`
   * - ``CoxPH`` by its full likelihood, ``IntervalCoxPH``
     - Interval censored or right truncated
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``ProportionalOdds``
     - Any that it takes
     - Likelihood
     - Not known
     - No
     -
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
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - Shared frailty with a parametric baseline
     - Any that it takes
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``CoxFrailty``
     - Any that it takes
     - Likelihood
     - Not known
     - No: the Cox fit without a frailty is proven, not the fit with one
     -
     -
   * - ``CoxMixedEffects``
     - Any that it takes
     - Partial likelihood
     - Not known
     - No
     -
     -
   * - Frailty models of recurrent events
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -

Non-parametric curves
---------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``KaplanMeier``, ``NelsonAalen``, ``FlemingHarrington``, ``CompetingRisks``, ``MultiState``, the mean cumulative functions, ``Dabrowska``, ``RelativeSurvival``
     - Any that they take
     - None
     - Nothing is maximised
     - estimates by a formula
     -
     -
   * - ``Turnbull``, and ``CompetingRisks`` of interval censored data
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -

Recurrent events
----------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``CrowAMSAA``, ``Duane``, ``CoxLewis``, and ``ProportionalIntensityNHPP`` with one of them as its baseline
     - Failures at known ages, with or without late entry; covariates may change with time
     - Likelihood
     - Tested before the fit: data proven to have none are refused
     - Yes
     -
     - ``utils/intensity_proof.py``, ``recurrent/parametric/nhpp_fitter.py``, :doc:`Parametric Estimation`
   * - ``HPP``, ``ProportionalIntensityHPP``
     - Any but right truncated
     - Likelihood
     - Tested before the fit: data proven to have none are refused
     - Yes
     -
     - ``utils/intensity_proof.py``, ``recurrent/parametric/hpp.py``, :doc:`Parametric Estimation`
   * - ``SplineNHPP``, without covariates or a frailty
     - Any but right truncated, with every system watched from 0
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``recurrent/parametric/spline_nhpp.py``, :doc:`Parametric Estimation`
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``
     - Failures at known times
     - Likelihood
     - Tested before the fit
     - No
     -
     - ``recurrent/parametric/software_growth.py``, ``recurrent/parametric/_no_best_fit.py``, :doc:`Software Reliability Growth`
   * - ``InflectionS``, ``MusaOkumoto``, ``EffortClock``, ``LittlewoodVerrall``; ``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects`` on counts over intervals
     - Any that they take
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     - :doc:`Software Reliability Growth`
   * - ``ChangePoint``
     - At a time that is estimated
     - Likelihood
     - Not known: for some of them there is none: a burst at one failure
     - No: at a time that is given, a constant rate that changes has a formula
     -
     - ``recurrent/parametric/clocks.py``
   * - ``JelinskiMoranda``
     - Any that it takes
     - Likelihood
     - Tested before the fit
     - Yes
     -
     - ``recurrent/software/jelinski_moranda.py``, :doc:`Parametric Estimation`
   * - ``CauseSpecificNHPP``, ``CauseSpecificProportionalIntensity``
     - Any that they take
     - Likelihood
     - Known where the fit is proven
     - On some data: where the fit of each cause is, in the rows above
     -
     - ``utils/maximum_check.py``, ``utils/intensity_proof.py``, :doc:`Parametric Estimation`
   * - ``AndersenGill``, ``PrenticeWilliamsPeterson``, ``WeiLinWeissfeld``, ``CauseSpecificAndersenGill``
     - Any that they take
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/regression/proportional_hazards/cox_ph.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``GhoshLin``
     - Any that it takes
     - Partial likelihood
     - Known where the fit is proven
     - Yes: with the weights of the units that had the terminal event held as estimated
     -
     - ``recurrent/regression/ghosh_lin.py``, :doc:`Parametric Estimation`
   * - Renewal and imperfect repair
     - Any that they take
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     - ``recurrent/renewal/_no_maximum.py``
   * - ``ProportionalIntensityG1Renewal``
     - Any that it takes
     - Likelihood
     - Known where the fit is proven
     - On some data: where the regression of the gaps that it is fitted by is, in the rows above
     -
     - ``recurrent/renewal/renewal_regression.py``
   * - ``PanelCountMCF``, ``CauseSpecificPanelCountMCF``, ``PanelCountRegression``, ``CauseSpecificPanelCountRegression``
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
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
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``ParametricCompetingRisks``, ``ParametricCompetingRisksRegression``, ``ParametricMultiState``, ``ParametricMultiStateRegression``
     - Fitted a cause or a transition at a time
     - Likelihood
     - Known where the fit is proven: where each part is known to have one
     - On some data: where the fit of each part is, in the rows above
     -
     - ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - The same models
     - With causes or transitions fitted together (interval or left censored)
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``CompetingRisksProportionalHazards``, ``FineGray``, with strata, late entry and weights
     - Any that they take
     - Partial likelihood
     - Tested before the fit
     - Yes
     -
     - ``univariate/competing_risks/regression/fine_gray.py``, ``utils/maximum_check.py``, :doc:`Parametric Estimation`
   * - ``MultiStateProportionalHazards``
     - Any that it takes
     - Partial likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/regression/proportional_hazards/cox_ph.py``, :doc:`Parametric Estimation`
   * - ``DiscreteTimeCompetingRisks``, ``DiscreteTimeMultiState``
     - Any that they take
     - Likelihood
     - Known where the fit is proven
     - Yes
     -
     - ``univariate/competing_risks/regression/_no_maximum.py``, :doc:`Parametric Estimation`
   * - ``CompetingRisksFrailty``
     - Any that it takes
     - Likelihood
     - Not known
     - No
     -
     -
   * - Panel multi-state models
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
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
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Known where the fit is proven
     - On some data: most data, where the fits of the margins are proven too
     -
     - ``multivariate/parametric/copula/_proof.py``, :doc:`Parametric Estimation`
   * - The Gaussian copula of more series, and a ``Vine`` whose later trees are independence
     - ``how="IFM"``, given the fitted margins
     - Likelihood
     - Known where the fit is proven
     - On some data: every row observed in every series, where the fits of the margins are proven too
     -
     - ``multivariate/parametric/copula/_proof.py``, :doc:`Parametric Estimation`
   * - The other copulas, and ``CopulaRegression``
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -
   * - ``BivariateTurnbull``
     - Any that it takes
     - Likelihood
     - Known where the fit is proven
     - On some data: where the search ends within 0.000001 of the maximum
     -
     - ``multivariate/nonparametric/bivariate_turnbull.py``, :doc:`Multivariate Modelling with SurPyval`

*What the data need for a best answer to exist*

- **The Clayton, Gumbel, Frank, Joe, AMH, Gaussian and independence copulas of two series** (``how="IFM"``, given the fitted margins)

  - *There is none where:* Every row is seen in both series and is at the same fitted probability in both; or every row is likeliest at perfect dependence, which no member of the family reaches.

Degradation and joint models
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``WienerProcess``
     - Any that it takes
     - Likelihood
     - Known where the fit is proven
     - On some data: without stresses
     -
     - ``degradation/process_models.py``, :doc:`Parametric Estimation`
   * - ``GammaProcess``, ``DestructiveDegradation``
     - Any that they take
     - Likelihood
     - Not known
     - No
     -
     -
   * - Joint models of a marker and a life
     - Any that they take
     - Likelihood
     - Not known: some data proven to have none are refused
     - No
     -
     -

Other measures
--------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with ``how="MPS"``
     - Failures at two different ages or more, and any censored units, with no window
     - MPS
     - Always
     - Yes
     -
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - BirnbaumSaunders, with ``how="MPS"``
     - Failures alone, or with censored units, with no window
     - MPS
     - Known where the fit is proven
     - On some data: Where there is a best answer
     -
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Exponential, Rayleigh, with ``how="MPS"``
     - Any with no window
     - MPS
     - Always
     - Yes
     -
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Exponential, Rayleigh, with ``how="MPS"`` and an offset
     - Failures at two different ages or more, and any running units
     - MPS
     - Always
     - Yes
     -
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Uniform, with ``how="MPS"``
     - Failures alone
     - MPS
     - Always
     - Yes
     -
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Gamma, Gompertz, with ``how="MPS"``
     - Failures at two different ages or more, and any censored units, with no window
     - MPS
     - Always
     - No
     -
     - ``univariate/parametric/fitters/spacings_proof.py``
   * - Weibull, LogNormal, LogLogistic, with ``how="MPS"`` and an offset
     - Three different ages or more, with no window
     - MPS
     - Known where the fit is proven
     - On some data: On request, where there is a best answer (``maximum_check()``, about a second)
     -
     - ``univariate/parametric/fitters/offset_spacings.py``
   * - The other fits with ``how="MPS"``
     - Other families, windows and options
     - MPS
     - Not known
     - No
     -
     -
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with ``how="MSE"``
     - The first age is that of a failure, and there are failures at two different ages or more
     - MSE
     - Always
     - Yes: up to 500 plotted ages as it is fitted; more on request
     -
     - ``univariate/parametric/fitters/squares_proof.py``
   * - Exponential, Rayleigh, with ``how="MSE"``
     - Any that it takes
     - MSE
     - Always
     - Yes
     -
     - ``univariate/parametric/fitters/squares_proof.py``
   * - Gamma, with ``how="MSE"``
     - The first age is that of a failure, and there are failures at two different ages or more
     - MSE
     - Always
     - No
     -
     - ``univariate/parametric/fitters/squares_proof.py``
   * - The other fits with ``how="MSE"``
     - Other families, an offset, and a fixed parameter
     - MSE
     - Not known
     - No
     -
     -
   * - Normal, Logistic, Gumbel, GumbelLEV, Uniform, LogNormal, Gamma, InverseGaussian, Beta, Weibull, LogLogistic, Exponential, Rayleigh, with ``how="MOM"``
     - Failures
     - MOM
     - Always
     - Yes
     -
     - ``univariate/parametric/fitters/moments_proof.py``
   * - BirnbaumSaunders, with ``how="MOM"``
     - Failures
     - MOM
     - Known where the fit is proven
     - On some data: Where the moments have a member
     -
     - ``univariate/parametric/fitters/moments_proof.py``
   * - Weibull, LogNormal, LogLogistic, Gamma, Exponential, Rayleigh, with ``how="MOM"`` and an offset
     - Failures
     - MOM
     - Known where the fit is proven
     - On some data: Where the moments have a member
     -
     - ``univariate/parametric/fitters/moments_proof.py``
   * - The other fits with ``how="MOM"``
     - Other families, and a fixed parameter
     - MOM
     - Not known
     - No
     -
     -
   * - Every family with ``how="MPP"``, without an offset
     - Any that it takes
     - MPP
     - Tested before the fit
     - Yes
     -
     - ``univariate/parametric/fitters/plot_proof.py``
   * - Weibull, LogNormal, LogLogistic, with ``how="MPP"`` and an offset
     - Any that it takes
     - MPP
     - Known where the fit is proven
     - On some data: where there is a best offset, but for a plot whose best is past the age of a unit found failed earlier
     -
     - ``univariate/parametric/fitters/plot_proof.py``
   * - ``AdditiveHazards``, ``AalenAdditive``
     - Any that they take, without a penalty
     - Estimating equations
     - Always
     - Yes
     -
     - ``univariate/regression/_measure_proof.py``
   * - ``RankAFT`` with Gehan weights
     - Any that it takes
     - Estimating equations
     - Tested before the fit
     - Yes
     -
     - ``univariate/regression/_measure_proof.py``, ``univariate/regression/rank_aft/rank_aft.py``
   * - ``QuantileRegression``
     - Any that it takes
     - Estimating equations
     - Always
     - Yes: at each level that the fit has, given the levels below it
     -
     - ``univariate/regression/_measure_proof.py``
   * - ``BuckleyJames``
     - Any that it takes
     - Estimating equations
     - Known where the fit is proven
     - On some data: where the fit is at a root, which it says. The equations can have none, or several; no condition on the data is known
     -
     - ``univariate/regression/_measure_proof.py``
   * - ``CoxAalen``
     - With no additive covariates, or ones that only name groups
     - Estimating equations
     - Always
     - Yes
     -
     - ``univariate/regression/_measure_proof.py``, ``univariate/regression/cox_aalen/cox_aalen.py``
   * - ``CoxAalen``, and ``RankAFT`` with log-rank weights
     - Other additive covariates; any that it takes
     - Estimating equations
     - Not known
     - No
     -
     -
   * - Intensity models with ``how="MSE"``
     - Any that they take
     - MSE
     - Not known
     - No
     -
     -
   * - ``DegradationAnalysis``: the paths
     - Any that it takes
     - MSE
     - Not known
     - No
     -
     -

*What the data need for a best answer to exist*

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with how="MPS"** (Failures at two different ages or more, and any censored units, with no window)

  - *Exactly when:* Failures at two different ages. Or failures at one age alone, with a unit found failed before that age or still running after it. Where that is a single failure, or there is no exact failure at all and some unit found failed is younger than some still running, the units found failed must also have a higher mean log age than those still running (a single failure counts among both): the mean age itself for the Normal, Logistic, Gumbel and GumbelLEV. (With every row at one age and no two failures tied, a single failure for example, a whole line of answers are equally good, and the fit is refused.)
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MPS")``
  - *Just short:* ``sp.Weibull.fit([4, 5], c=[0, -1], how="MPS")``

- **BirnbaumSaunders, with how="MPS"** (Failures alone, or with censored units, with no window)

  - *Exactly when:* No single age can explain every row, and the measure rises from both of the laws that the family tends to: one with half of the units never failing, and one with half failing at once. The slope from each is worked out from the data.
  - *Just enough:* ``sp.BirnbaumSaunders.fit([4, 5], how="MPS")``
  - *Just short:* ``sp.BirnbaumSaunders.fit([4, 5], c=[0, -1], how="MPS")``

- **Exponential, Rayleigh, with how="MPS"** (Any with no window)

  - *Exactly when:* Some unit is known to have failed, and some to have lasted past age 0. One exact failure does both.
  - *Just enough:* ``sp.Exponential.fit([4], how="MPS")``
  - *Just short:* ``sp.Exponential.fit([4, 5], c=[1, 1], how="MPS")``

- **Exponential, Rayleigh, with how="MPS" and an offset** (Failures at two different ages or more, and any running units)

  - *Enough:* Failures at two different ages.
  - *Just enough:* ``sp.Exponential.fit([4, 5], how="MPS", offset=True)``

- **Uniform, with how="MPS"** (Failures alone)

  - *Exactly when:* Failures at two different ages.
  - *Just enough:* ``sp.Uniform.fit([4, 5], how="MPS")``
  - *Just short:* ``sp.Uniform.fit([4, 4], how="MPS")``

- **Gamma, Gompertz, with how="MPS"** (Failures at two different ages or more, and any censored units, with no window)

  - *Enough:* Failures at two different ages.
  - *Just enough:* ``sp.Gamma.fit([4, 5], how="MPS")``

- **Weibull, LogNormal, LogLogistic, with how="MPS" and an offset** (Three different ages or more, with no window)

  - *Exactly when:* The first failure is not tied, or a unit was found failed before it; and some member spaces the data better than the best law that the family tends to as the offset falls without bound (a Gumbel, Normal or Logistic). It does on data skewed to the right, and the fit is compared with that law.
  - *Just enough:* ``sp.Weibull.fit([10, 11, 13, 17, 27.5, 48], how="MPS", offset=True)``
  - *Just short:* ``sp.Weibull.fit([4, 4, 7, 9, 12, 15], how="MPS", offset=True)``

- **Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, with how="MSE"** (The first age is that of a failure, and there are failures at two different ages or more)

  - *Enough:* The plotted chances of failure are not the same at every age, and that at the first age is above 0, as it is where that age is a failure's.
  - *There is none where:* The plotted chances are the same, above 0, at two ages or more; or 0 at every age but the last. With units withdrawn before the first failure and later points it depends on the ages, taken as their logs for the LogNormal, LogLogistic and Weibull. There is a best answer for every GumbelLEV; and where the step from the first age with a chance above 0 to the next is less than 1.414 times (Normal, LogNormal) or twice (Logistic, LogLogistic) the step up to it from the age before. Otherwise the fit is compared with the law that has all of its mass at that failure.
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MSE")``
  - *Just short:* ``sp.Weibull.fit([4, 5], c=[-1, 1], how="MSE")``

- **Exponential, Rayleigh, with how="MSE"** (Any that it takes)

  - *Exactly when:* Some unit is known to have failed.
  - *Just enough:* ``sp.Exponential.fit([4], how="MSE")``
  - *Just short:* ``sp.Exponential.fit([4, 5], c=[1, 1], how="MSE")``

- **Gamma, with how="MSE"** (The first age is that of a failure, and there are failures at two different ages or more)

  - *Enough:* As for the Weibull.
  - *Just enough:* ``sp.Gamma.fit([4, 5], how="MSE")``

- **Normal, Logistic, Gumbel, GumbelLEV, Uniform, LogNormal, Gamma, InverseGaussian, Beta, Weibull, LogLogistic, Exponential, Rayleigh, with how="MOM"** (Failures)

  - *Exactly when:* Two different ages; one for the Exponential and the Rayleigh.
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MOM")``
  - *Just short:* ``sp.Weibull.fit([4, 4], how="MOM")``

- **BirnbaumSaunders, with how="MOM"** (Failures)

  - *Exactly when:* The variance of the ages is above 0 and less than 5 times the square of their mean.
  - *Just enough:* ``sp.BirnbaumSaunders.fit([1, 1, 1, 1, 1, 70], how="MOM")``
  - *Just short:* ``sp.BirnbaumSaunders.fit([1, 1, 1, 1, 1, 1, 1, 1000], how="MOM")``

- **Weibull, LogNormal, LogLogistic, Gamma, Exponential, Rayleigh, with how="MOM" and an offset** (Failures)

  - *Exactly when:* The skewness of the ages is above 0 (above -1.1395 for the Weibull; any for the Exponential and the Rayleigh), and the one member with their moments starts before the first failure.
  - *Just enough:* ``sp.Gamma.fit([10, 11, 13, 17, 27.5, 48], how="MOM", offset=True)``
  - *Just short:* ``sp.Gamma.fit([10, 14, 16, 17, 17.5, 18], how="MOM", offset=True)``

- **Every family with how="MPP", without an offset** (Any that it takes)

  - *Exactly when:* Two of the plotted failures are at different ages; one age for the Exponential and the Rayleigh, whose line passes through 0.
  - *Just enough:* ``sp.Weibull.fit([4, 5], how="MPP")``
  - *Just short:* ``sp.Weibull.fit([4, 4], how="MPP")``

- **Weibull, LogNormal, LogLogistic, with how="MPP" and an offset** (Any that it takes)

  - *Exactly when:* Failures at three different ages, and an offset whose plot is straighter than that of the ages themselves (the paper of a Gumbel, Normal or Logistic), as it is where that one bends downwards.
  - *Just enough:* ``sp.LogNormal.fit([10, 11, 13, 17, 27.5, 48], how="MPP", offset=True)``
  - *Just short:* ``sp.Weibull.fit([10, 14, 16, 17, 17.5, 18], how="MPP", offset=True)``

- **AdditiveHazards, AalenAdditive** (Any that they take, without a penalty)

  - *Exactly when:* At least one event. The root is the only one for the covariates that vary, beyond a combination of the others, among the units at risk; a coefficient of any other is not estimated.

- **RankAFT with Gehan weights** (Any that it takes)

  - *Exactly when:* No covariate, and no combination of them, has its lowest value among all the units at every failure, with some unit above it: as it has where nothing failed in one of two groups. The fit refuses such data.
  - *Just enough:* ``sp.RankAFT.fit([1, 2, 3, 4], [[0], [1], [0], [1]], c=[0, 0, 0, 1])``
  - *Just short:* ``sp.RankAFT.fit([1, 2, 3, 4], [[0], [1], [0], [1]], c=[0, 1, 0, 1])``

- **CoxAalen** (With no additive covariates, or ones that only name groups)

  - *Exactly when:* No multiplicative covariate, or combination of them, has at every failure the highest value among the units at risk in its group, and a higher one than some unit at one. The fit refuses such data.
  - *Just enough:* ``sp.CoxAalen.fit([1, 2, 3, 4], [[1], [0], [1], [0]], additive=[])``
  - *Just short:* ``sp.CoxAalen.fit([1, 2, 3, 4], [[1], [1], [0], [0]], additive=[], c=[0, 0, 1, 1])``

Models that maximise nothing
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 13 9 18 18 9 11

   * - Models
     - Data
     - Measure
     - Is there a best answer?
     - Is the fit proven to be it?
     - Is a peak near it proven?
     - The argument
   * - ``NeverOccurs``, ``InstantlyOccurs``, ``InducedFailureDistribution``
     - Nothing is fitted
     - None
     - Nothing is maximised
     -
     -
     -
   * - Survival trees and forests
     - Any that they take
     - None
     - Nothing is maximised
     - a tree is grown a split at a time, each the best at its node
     -
     -
   * - Bayesian fits
     - Any that they take
     - None
     - Nothing is maximised
     - the answer is the posterior, not a highest value
     -
     -
