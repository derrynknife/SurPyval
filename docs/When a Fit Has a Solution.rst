When a Fit Has a Solution
=========================

A fit looks for the parameters that are best by some measure: the most likely
ones, say. For some data there are none. The likelihood of a Weibull with one
failure at 100 and one unit still running at 40 rises for ever as the shape
grows, and whatever a search returns there is only where it stopped.

**The aim.** For every model, and for any combination of observations,
censoring and truncation, SurPyval should know the condition on the data that
guarantees that the fitting method has a solution, one or more. Then:

- data that meet the condition are fitted;
- data that do not are refused, with the reason;
- nothing is refused, or let through, by a rule of thumb.

This page gives the conditions known so far, and says for each model what is
proven and in the package, what is proven and still being checked, and what is
open. It is not finished.

What counts as a solution
-------------------------

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 18 40 42

   * - Fitting method
     - A solution is
     - There may be none because
   * - Maximum likelihood (``how="MLE"``, the default)
     - parameters that no others beat in likelihood
     - the likelihood keeps rising as the parameters run off to the edge of
       their range
   * - Partial likelihood (Cox models)
     - coefficients that no others beat
     - the covariates separate the units that failed from those that did not
   * - Spacings (``how="MPS"``)
     - parameters that no others beat in the product of the spacings
     - as for the likelihood
   * - Least squares (``how="MSE"``)
     - the curve closest to the plotted points
     - ever steeper or ever flatter curves can come closer than any member
   * - Probability plot (``how="MPP"``)
     - the line closest to the plotted points
     - without an offset, only where there are not failures at two ages
   * - Moments (``how="MOM"``)
     - parameters whose moments are the sample's
     - no member of the family has those moments
   * - Estimating equations (``AdditiveHazards``, ``BuckleyJames``, ...)
     - a root of the equations
     - the equations need not have a root, or can have several

There can be more than one solution:

- *Two answers can be equally good.* Both are solutions, and a fit returns one.
- *A whole curve of answers can be equally good.* Units all looked at once, at
  one age, say only what share had failed by then, and a Weibull of every shape
  can give that share. The data cannot choose, so SurPyval refuses them too. The
  conditions on this page are for a solution that is not one of a curve.

*A lower peak* is not a solution, though a search can stop there. A fit whose
``maximum`` is ``"verified"`` is proven to be a solution: no parameters are more
likely (by more than :math:`10^{-6}` in the log-likelihood).
:doc:`proofs/number_of_peaks` says how many peaks there can be.

One description for all data
----------------------------

Observations, censoring and truncation can be mixed in any way because every
row says the same two things: the *range* in which its unit failed, and the
*window* in which it had to fail to be in the data at all.

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 26 20 20

   * - The row
     - Given as
     - Range of the failure time
     - Window
   * - Failed at :math:`x`
     - ``c=0``
     - :math:`x` alone
     - every time
   * - Still running at :math:`x` (right censored)
     - ``c=1``
     - after :math:`x`
     - every time
   * - Found failed at :math:`x` (left censored)
     - ``c=-1``
     - up to :math:`x`
     - every time
   * - Failed between :math:`a` and :math:`b` (interval censored)
     - ``c=2``
     - :math:`a` to :math:`b`
     - every time
   * - Any of these, entered late at :math:`l` (left truncated)
     - ``tl``
     - as above
     - after :math:`l`
   * - Any of these, known only because it failed by :math:`r` (right
       truncated)
     - ``tr``
     - as above
     - up to :math:`r`
   * - Any of these, with both
     - ``tl``, ``tr``
     - as above
     - :math:`l` to :math:`r`

The likelihood of a row is the chance of its range (the density, for a single
time) divided by the chance of its window. A count ``n``, or a weight above 0,
repeats a row, and changes no condition that asks only whether there is a row
of some kind.

So a condition need not be given for each combination. It is a statement about
ranges and windows, and holds for every mixture of them.

How a condition is found
------------------------

As parameters run off to the edge of their range, a family tends to a few
simpler laws, its *limits*. A Weibull can gather at one age (its shape without
end), or flatten until the chance of having failed is the same at every age
(its shape to 0). On given data each limit has a likelihood of its own, often
0.

    **There is a solution exactly when some member of the family is at least
    as likely as every limit.**

(The likelihood is continuous, so if every limit is beaten by some member, the
search can be confined to a closed and bounded set of parameters, and there is
a highest point in it.) So the work for a model is to list its limits, every
way to the edge accounted for, and to say in terms of the ranges and windows
which data each of them explains too well. Three outcomes are possible:

- the rows alone tell, by a condition such as "no single time explains every
  row". It is tested before the search;
- the rows do not settle it, but the best limit can be worked out. Then the fit
  has to beat it: a fit that does proves that there is a solution, and one that
  does not reports ``"no finite maximum"``;
- the limits are not known, or not all. Then nothing is proven either way.

Whether there is a solution is the first question. The second is whether the
answer returned is one: see "Proof of the maximum" in
:doc:`Parametric Estimation`.

The conditions for one sample
-----------------------------

By maximum likelihood, without covariates or options. "One time explains every
row" means that some single failure time lies in the range of each: an exact
failure at 0.5 and a unit found failed at 1, say, or the intervals 1 to 3 and 2
to 4. Ranges that only touch at a time share it.

.. list-table:: Any mix of failures and censoring, no truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 30 70

   * - Family
     - What the data need
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV,
       DiscreteWeibull
     - No single time explains every row. With no exact failure and no
       interval, also: the units found failed have a higher mean log age than
       those still running (the mean age itself for the Normal, Logistic,
       Gumbel and GumbelLEV). A DiscreteWeibull's failure at the count :math:`k`
       is read as one between :math:`k - 1` and :math:`k`, so failures at 4 and
       5 touch at 4 and are not enough. *Exact.*
   * - Gamma, Beta
     - The same (for the Beta, the mean of :math:`\log(x / (1 - x))`).
       *Exact.*
   * - Exponential, Rayleigh
     - Some unit is known to have failed, and some unit to have lasted past
       age 0. One exact failure does both. *Exact.*
   * - Poisson, Geometric
     - Some unit is known to have failed, and some unit to have lasted past
       the first possible value (0 for the Poisson, 1 for the Geometric).
       *Exact*, but counts that are all at the first value are fitted, with a
       warning: the limit, a mean of 0 or a chance of 1, is a law of its own.
   * - BirnbaumSaunders
     - No single time explains every row, and the likelihood rises from both
       other limits: half of the units never fail, and half fail at once. The
       slope from each is worked out from the data. Failures at two ages are
       enough. *Exact.*
   * - InverseGaussian
     - No single time explains every row, and the likelihood rises from the
       law with an infinite mean, which it does unless too many units outlast
       the failures. *Exact* for failures and running units, *enough* for
       other rows.
   * - Gompertz
     - No single time explains every row, and some row is an exact failure or
       an interval. With neither, it is enough that the share found failed at
       the youngest age is below the share over all ages. *Enough.* None where
       one time explains every row, or, with neither, where the share found
       failed among the units looked at up to an age is never below the share
       over all ages.
   * - Hypoexponential of two stages, on failures and running units
     - One failure after age 0. *Exact.*
   * - GeneralizedGamma, on failures without weights
     - Some member is more likely than both the best power law that ends at
       the last failure and the best Pareto law from the first. The fit works
       it out over every parameter value; there is no simpler condition on the
       ages, and small samples often fall short. *Exact.*
   * - NegativeBinomial, BetaGeometric
     - The likelihood rises from the simpler law that the family tends to (a
       Poisson of :math:`x - 1`, a Geometric), and, where no unit is known to
       have failed after 1, from a law whose units fail at 1 or never. For a
       NegativeBinomial on failures alone the first is that the variance of
       :math:`x` is above the mean of :math:`x - 1`. *Enough*, and for a
       NegativeBinomial on failures alone *exact*.
   * - ``Discretize`` of a continuous family above
     - What that family needs, with a failure at the count :math:`k` read as
       one between :math:`k - 1` and :math:`k`: failures at 4 and 5 are not
       enough (they touch at 4), failures at 4 and 6 are. *Exact* where the
       family's own condition is.
   * - Uniform (failures only)
     - Failures at two ages. *Exact*, and the answer is a formula: the first and
       the last.

*Exact*: there is a solution exactly when the data are so. *Enough*: when they
are so there is a solution, and otherwise there may still be one.

.. list-table:: With truncation, on any mix of failures and censoring
   :header-rows: 1
   :class: wrap-cells
   :widths: 30 70

   * - Family
     - What the data need
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV,
       DiscreteWeibull
     - Four things are *enough*:

       1. some unit without a left truncation is known to have been running
          at some time;
       2. some unit without a right truncation is known to have failed by some
          time;
       3. some unit is known to have been running at one time and to have
          failed by another (an exact failure is), in a window open on one
          side at least;
       4. no single time explains every row.

       Where they do not all hold there can still be a solution: the fit has
       to beat the best limit. There is *none* where one time explains every
       row; where no unit is known to have failed between two times; and, for
       a Weibull, LogNormal, Normal and Gumbel whose units all entered late
       and then failed or are still running, where the failures come too
       early: their mean :math:`y` is below
       :math:`\sum (y^2 - l^2) / (2 \sum (y - l))` over all the units, with
       :math:`y` the age (its log for the first two) and :math:`l` its value at
       entry.
   * - Exponential, Rayleigh
     - No condition is worked out in advance, but every fit that has a
       solution is proven to be it.
   * - Gompertz
     - No condition is worked out in advance. With late entry, on failures and
       running units, a fit that has a solution is proven to be it.
   * - Gamma, Beta, BirnbaumSaunders, InverseGaussian
     - Not known. *None* where one time explains every row, or where the units
       were all seen through one window and looked at once, at one age.
   * - Uniform (failures only)
     - Failures at two ages, and the first of them not exactly at the end of
       its own window: the likelihood would rise without limit there. *Exact.*
   * - The others
     - Not known.

Three examples:

.. jupyter-execute::

    import surpyval as surv

    # One failure, and a unit still running at a later age: enough
    model = surv.Weibull.fit([100, 40, 150], c=[0, 1, 1])
    print(model.params.round(2), model.maximum)

.. jupyter-execute::

    # One failure, and a unit still running at an earlier age: one time (100)
    # explains both rows
    try:
        surv.Weibull.fit([100, 40], c=[0, 1])
    except ValueError as error:
        print(error)

.. jupyter-execute::

    # An exact failure, a unit found failed, one still running, an interval,
    # and late entries, all in one sample
    model = surv.Weibull.fit(
        [[8, 8], [12, 12], [15, 15], [6, 11]],
        c=[0, -1, 1, 2],
        tl=[5, 0, 9, 0],
    )
    print(model.params.round(2), model.maximum)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert surv.Weibull.fit([100, 40, 150], c=[0, 1, 1]).maximum == "verified"
    assert model.maximum == "not proven"
    try:
        surv.Weibull.fit([100, 40], c=[0, 1])
    except ValueError as error:
        assert "no maximum" in str(error)
    else:
        raise AssertionError("data with no maximum were fitted")

What is in the package
----------------------

In the tables below:

- **Tested**: the condition is tested on the data. Data proven to have no
  solution are refused, and there is one for the data that are fitted.
- **Mostly tested**: the rows settle it for most data. For the rest, the fit
  has to beat the best limit, or it reports ``"no finite maximum"``. (With
  truncation, not yet for fits with weights ``w``.)
- **Proven**: the answer returned is proven to be a solution
  (``model.maximum`` is ``"verified"``). On a few samples a proof can fall
  short, and the fit then says ``"not proven"``.
- **Open**: neither. The fit is checked to be at a peak, and
  ``model.maximum`` is ``"not proven"``. Some data proven to have no solution
  may still be refused.

"Proven" without "Tested" means that a solution is guaranteed wherever the fit
says ``"verified"``, but that no condition says so before the fit.

One sample
^^^^^^^^^^

.. list-table:: By maximum likelihood, without truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 28 18 18 18 18

   * - Family
     - Failures only
     - Failures and running units
     - Any mix with an exact failure or an interval
     - Only units found failed or still running
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV,
       DiscreteWeibull
     - Tested, proven
     - Tested, proven
     - Tested, proven
     - Tested, proven
   * - Exponential, Rayleigh, Poisson, Geometric, BirnbaumSaunders
     - Tested, proven
     - Tested, proven
     - Tested, proven
     - Tested, proven
   * - InverseGaussian
     - Tested, proven
     - Tested, proven
     - Mostly tested
     - Mostly tested
   * - Gamma, Beta
     - Tested, proven
     - Tested
     - Tested
     - Tested
   * - Gompertz
     - Tested, proven
     - Tested, proven
     - Tested
     - Mostly tested
   * - GeneralizedGamma
     - Tested, proven (but for near ties with a limit, and with weights)
     - Open
     - Open
     - Open
   * - Hypoexponential, two stages
     - Tested
     - Tested
     - Open
     - Open
   * - NegativeBinomial, BetaGeometric
     - Tested (NegativeBinomial); mostly tested
     - Mostly tested
     - Mostly tested
     - Mostly tested
   * - ``Discretize`` of a family with a condition
     - Tested
     - Tested
     - Tested
     - As the family
   * - Uniform
     - Tested, proven
     - Not taken
     - Not taken
     - Not taken
   * - ExpoWeibull, GeneralizedF, Beta4, a Hypoexponential of more stages,
       ``PromotionTime``, a ``CustomDistribution``
     - Open
     - Open
     - Open
     - Open

.. list-table:: By maximum likelihood, with truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 28 24 24 24

   * - Family
     - Left truncation (late entry)
     - Right truncation
     - Both
   * - Exponential, Rayleigh
     - Proven
     - Proven
     - Proven
   * - Weibull, Gumbel
     - Mostly tested; proven on failures and running units
     - Mostly tested
     - Mostly tested
   * - LogNormal, Normal
     - Mostly tested; proven on failures and running units
     - Mostly tested; proven on failures only
     - Mostly tested; proven on failures only
   * - LogLogistic, Logistic, GumbelLEV, DiscreteWeibull
     - Mostly tested
     - Mostly tested
     - Mostly tested
   * - Gompertz
     - Proven on failures and running units, else open
     - Open
     - Open
   * - Uniform (failures only)
     - Tested, proven
     - Tested, proven
     - Tested, proven
   * - Every other family
     - Open
     - Open
     - Open

.. list-table:: With an option, by maximum likelihood, without truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 24 46 30

   * - Option
     - What the data need
     - In the package
   * - A limited share, ``lfp=True``
     - With an exact failure: no single time explains every unit *that
       failed*. Those still running count for nothing here, as they may never
       fail. (An Exponential and a Rayleigh: a failure, and a unit that lasted
       past age 0.) Without an exact failure, some member has to beat the best
       law whose units fail at one age or never.
     - Tested, proven: Weibull, LogNormal, LogLogistic, Normal, Logistic,
       Gumbel, GumbelLEV, Exponential, Rayleigh. Tested with an exact failure:
       Gamma, Beta, Gompertz; the Gamma and Beta proven on failures and running
       units, as an InverseGaussian is. Others open.
   * - Zeros, ``zi=True``
     - Where only the zeros can be zeros: the other rows are what they would
       have to be without zeros, and some unit that did not fail at 0 was seen
       from the start. Where a unit found failed can have been a zero too, for
       a Weibull, LogNormal or LogLogistic with an exact failure above 0: no
       single time explains the rows that cannot be zeros.
     - Tested as said; proven for each family on the data that it is proven
       on without zeros.
   * - An ``offset``: Exponential, Rayleigh, Gompertz
     - Exponential and Rayleigh: some unit lasted beyond the first failure.
       Gompertz: failures at two different ages.
     - Tested, on failures and running units.
   * - A limited share with zeros, ``lfp=True, zi=True``
     - The rows that are not zeros are what a limited share needs, and some unit
       that did not fail at 0 was seen from the start.
     - Tested where only the zeros can be zeros; proven as a limited share is.
   * - An ``offset``: InverseGaussian
     - More than three failures for each one at the first age, and ages skewed
       to the right, are *enough*. Fewer than three for each: none.
     - Mostly tested, on failures.
   * - An ``offset``: Weibull, LogNormal, LogLogistic, Gamma,
       BirnbaumSaunders, GeneralizedGamma, ExpoWeibull, GeneralizedF
     - There is *no* solution where the first failure is at a known age and no
       unit is known to have failed by then: the likelihood rises without
       limit as the offset closes on it. The fit returns a lower peak.
     - Known, and said (``"local maximum"``, or ``"no finite maximum"`` where the
       search found no lower peak).
   * - The spread ``fixed`` (``beta``, ``sigma``)
     - Some unit is known to have failed, and some to have been running at some
       age.
     - Tested, proven: the seven families from Weibull to GumbelLEV.
   * - The position ``fixed`` (``alpha``, ``mu``)
     - A failure at the fixed value does not explain every row; and, with no
       exact failure and no interval, the chance of failure rises with age
       about it (units all looked at once, at that age, leave a whole curve).
     - The same.
   * - A parameter of another family ``fixed``
     - No condition is worked out in advance
     - Proven on some data: a Gamma with its shape fixed, on failures; an
       InverseGaussian with its mean fixed and a BirnbaumSaunders with ``beta``
       fixed, on failures and running units. Else open.
   * - ``MixtureModel``
     - *No* solution where a component can shrink onto one exact failure; those
       of an Exponential, a Rayleigh, a Hypoexponential and a discrete family
       cannot.
     - Known, and said (``"local maximum"``).

.. list-table:: By the other fitting methods
   :header-rows: 1
   :class: wrap-cells
   :widths: 24 38 38

   * - Method
     - What is known
     - In the package
   * - ``MPS``, ``MSE``, ``MOM``
     - Nothing is in the package yet
     - Open. The data need as many different ages of failure as there are free
       parameters: a count, not a proof
   * - ``MPP``
     - Without an offset the best line is a formula, and needs failures at two
       ages. *Exact.*
     - Tested, and exact

Models with covariates
^^^^^^^^^^^^^^^^^^^^^^

Here a new way to the edge opens: a coefficient can run off. For the
regressions whose rows read a unit's age through one number, linear in the
coefficients, one condition covers every kind of row:

    **There is no direction in which the parameters can be moved for ever that
    never makes a row less likely and makes some row likelier.**

The two cases to look for are *a group in which nobody failed*, whose
coefficient runs off, and *failure ages that the covariates explain exactly*,
such as one failure age in each group (not for an Exponential, which cannot
gather at an age). A linear programme looks for a direction, and data are
refused only on one that is confirmed in exact arithmetic.

.. list-table:: By maximum likelihood (Cox models: by the partial likelihood)
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 40 26

   * - Model
     - What the data need
     - In the package
   * - ``WeibullPH``, ``WeibullAFT``, ``ExponentialPH``, ``ExponentialAFT``,
       ``GumbelPH``, ``PH(Geometric)``
     - No such direction. Where every unit was looked at once, those found
       failed must also be older, for their covariates, than those still
       running. Where every unit entered late, the likelihood must rise from
       the best law whose hazard is constant in the log age. *Exact.*
     - Tested, proven: any censoring; failures and running units with left
       truncation. Other truncation: open
   * - ``LogNormalAFT``, ``AFT(LogLogistic)``, ``LogisticPO``,
       ``PH(DiscreteWeibull)``
     - As above. *Exact.*
     - Tested, proven: any censoring. Truncation: open
   * - ``AcceleratedLife`` of a Weibull, Exponential or LogNormal, with a life
       model whose log life is a sum; of a Gumbel, Normal or Logistic with
       ``Linear`` or ``GeneralLinear``
     - As above, with the terms of the life model as covariates. With one
       stress, failures at two stresses, and at two ages at one of them, are
       enough. *Exact.*
     - Tested, proven: any censoring. With truncation: a Weibull,
       an Exponential and a Gumbel on failures and running units that entered
       late, a LogNormal and a Normal on failures only; else open
   * - ``GammaAFT``, and ``AcceleratedLife`` of a Gamma
     - *None* where there is such a direction
     - Proven on failures only, and on any censoring with the shape ``fixed``.
       Else open
   * - The other proportional hazards, accelerated failure time and proportional
       odds models, ``RoystonParmar``
     - *None* where there is such a direction
     - Open (``RoystonParmar``, with or without covariates: proven where the
       fitted spline rises everywhere)
   * - Additive hazards: ``ExponentialAH``, ``AH(Rayleigh)``
     - Not known in advance
     - Proven for most data: any censoring, with or without left truncation,
       and for ``ExponentialAH`` any truncation
   * - The other parametric additive hazards models
     - *None* where no unit outlives the last failure and some coefficients give
       a hazard above 0 at every other one: the baseline can gather at that
       failure
     - Known, and said (``"local maximum"``). Else open
   * - ``Distributional`` regressions
     - *None* where the spread can shrink to 0 at one end of a covariate
     - Proven with covariates on the life only. Else open
   * - Cure models (``WeibullMixtureCure``, ``WeibullPromotionTimeCure``, ...)
     - *None* where the covariates explain every failure age, or no unit was
       still running
     - Proven with covariates on ``theta`` (promotion time), or that only name
       groups (mixture). Else open
   * - ``BinomialRegression``, ``DiscreteTimeRegression``
     - No combination of the coefficients separates the outcomes. *Exact.*
     - Tested, proven
   * - ``CoxPH``, any ties, strata, late entry and weights;
       ``CompetingRisksProportionalHazards``, ``FineGray``,
       ``MultiStateProportionalHazards``, ``AndersenGill`` and the other
       stacked models
     - An event, and no combination of the covariates for which, at every event
       time, those that fail have the largest value of all at risk, and some
       other unit once a smaller one. *Exact.*
     - Tested, proven
   * - ``CoxPH.fit_case_cohort`` and ``fit_nested_case_control``
     - As for ``CoxPH``, but not worked out in advance
     - Proven
   * - ``IntervalCoxPH``, ``CoxPH`` by its full likelihood,
       ``ProportionalOdds``
     - Not known
     - Open
   * - Frailty models, ``CoxMixedEffects``
     - Not known
     - Open
   * - ``ExcessHazard``, equivalent time scales, service ageing
     - Not known; some data have *none*
     - Open

Recurrent events
^^^^^^^^^^^^^^^^

.. list-table:: By maximum likelihood
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 40 26

   * - Model
     - What the data need
     - In the package
   * - ``HPP``, ``ProportionalIntensityHPP``
     - An event; with covariates, none that separate the events. *Exact.*
     - Tested, proven: all but right truncated data
   * - ``CrowAMSAA``, ``Duane``, ``CoxLewis``, and
       ``ProportionalIntensityNHPP`` with one of them, on events at known times
     - Not all events at the latest age that any system was watched to (for
       ``CoxLewis``, nor all at the earliest). With no system watched from 0,
       the events of the first two must not come too early. With covariates,
       none that separate the events. *Exact.*
     - Tested, proven. Counts over intervals: open
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``, on failures at
       known times
     - The failures come early enough. For one system watched to :math:`T`:
       their mean time is below :math:`T / 2` (``GoelOkumoto``) or
       :math:`2T / 3` (``YamadaDelayedS``), or the mean of its square below
       :math:`T^2 / 2` (``RayleighDefects``). *Exact.*
     - Tested. Counts over intervals: open
   * - ``JelinskiMoranda``
     - The :math:`n` failures' mean time is below :math:`(n + 1) T / (2 n)`.
       *Exact.*
     - Tested, proven
   * - ``SplineNHPP`` without covariates, every system watched from 0
     - Not known in advance
     - Proven
   * - ``InflectionS``, ``MusaOkumoto``, ``EffortClock``,
       ``LittlewoodVerrall``, ``ChangePoint``
     - Not known
     - Open
   * - ``GhoshLin``
     - Not known in advance
     - Proven, with its weights held as estimated
   * - Renewal and imperfect repair
     - Not known. With covariates, *none* where they separate the items or
       explain every time between failures
     - Open (``ProportionalIntensityG1Renewal``: proven where the regression of
       the times between failures is)
   * - Panel counts
     - Not known
     - Open

Other models
^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 40 26

   * - Model
     - What the data need
     - In the package
   * - Parametric competing risks and multi-state models, fitted a cause or a
       transition at a time
     - What each fit needs by itself, with the units that left another way as
       still running
     - As each fit
   * - The same, fitted together (interval or left censored rows); panel
       multi-state models
     - Not known
     - Open
   * - ``DiscreteTimeCompetingRisks``, ``DiscreteTimeMultiState``
     - No combination of the coefficients separates the outcomes. *Exact.*
     - Tested, proven
   * - Two-series copulas (Clayton, Gumbel, Frank, Joe, AMH, Gaussian), given
       the margins
     - *None* where both series are at the same fitted probability in every
       row, or every row is likeliest at perfect dependence
     - Proven for most data
   * - Other copulas, vines, ``CopulaRegression``
     - Not known
     - Open (the Gaussian copula of more series: proven on complete rows)
   * - ``WienerProcess`` without stresses
     - Not known in advance
     - Proven
   * - ``GammaProcess``, ``DestructiveDegradation``, joint models
     - Not known; some data have *none*
     - Open
   * - ``Turnbull``
     - Not known
     - Open (``BivariateTurnbull``: proven where the search ends close enough to
       the maximum)
   * - ``KaplanMeier``, ``NelsonAalen`` and the other estimates by a formula
     - Nothing: they are not found by a search
     - --
   * - ``AdditiveHazards``, ``AalenAdditive``, ``CoxAalen``, ``BuckleyJames``,
       ``RankAFT``, ``QuantileRegression``
     - Not known
     - Open

Where a count still stands in for a condition
---------------------------------------------

Where no condition is known, SurPyval asks for at least as many different
values, not counting units still running, as there are free parameters. That is
a rule of thumb, not a proof, and it errs both ways. It refuses some data that
have a solution: a Hypoexponential of two stages on a unit that failed between 2
and 5 and others still running at 3, 4 and 6, say. And it lets some through that
have none. It is still used for:

- every family with ``how="MPS"``, ``"MSE"`` and ``"MOM"``;
- ExpoWeibull, GeneralizedF and Beta4; a GeneralizedGamma on anything
  but failures alone; a Hypoexponential with units found failed, intervals or
  more than two stages;
- truncated data, for every family but the seven from Weibull to GumbelLEV,
  the DiscreteWeibull, Gamma, Beta, BirnbaumSaunders and InverseGaussian, and,
  on most data, the Gompertz;
- the options, wherever the table of options does not say tested: most families
  with an offset or with a parameter fixed; a limited share without an exact
  failure for the Gamma, Beta and Gompertz; zeros where a unit found failed can
  have been one, for all but the seven families; and two options at once other
  than a limited share with zeros.

Each condition found takes one of these off the list.

Proven, and being checked
-------------------------

For the models below an argument has been written, and is being checked by
someone who did not write it. None of it is in the package yet, and what does
not pass the check will not be.

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 38 62

   * - Model
     - What the argument covers
   * - Gamma, Beta, Gompertz, ``GammaAFT``
     - The answer, with any censoring
   * - GeneralizedGamma, ExpoWeibull
     - The condition, and the answer, with any censoring
   * - GeneralizedF
     - That there is an answer, on some data
   * - Beta4
     - That there is *none* with any failure at a known age: the likelihood has
       no upper limit
   * - ``Discretize``, NegativeBinomial, BetaGeometric, Hypoexponential of two
       stages, ``PromotionTime``
     - The condition, and the answer, with any censoring
   * - The families of a position and a spread, with truncation
     - The answer, and more of the data that have none
   * - Exponential, Rayleigh, Gompertz and InverseGaussian with an ``offset``; a
       known hazard ratio
     - The answer
   * - Weibull, LogNormal and LogLogistic with an ``offset``
     - Every peak, and data that have none
   * - Mixtures of Exponentials, Rayleighs, Geometrics or Poissons
     - The answer, where no mixture of more parts is better
   * - Proportional hazards, accelerated failure time and proportional odds
       models with other baselines
     - The answer
   * - Additive hazards, ``Distributional``, ``AcceleratedLife`` with a life that
       is a line in the stress, ``ExcessHazard``
     - The answer, and some data that have none
   * - ``IntervalCoxPH``, ``CoxPH`` by its full likelihood,
       ``ProportionalOdds``
     - The answer
   * - Frailty models, of single and of recurrent events
     - The answer, and whether there is one
   * - ``Turnbull``, competing risks of interval censored data, panel counts
     - The answer
   * - ``GoelOkumoto``, ``YamadaDelayedS``, ``RayleighDefects``,
       ``MusaOkumoto``, ``InflectionS``, ``LittlewoodVerrall``,
       ``ChangePoint``; ``CrowAMSAA``, ``Duane`` and ``CoxLewis`` on counts
     - The answer, or that there is none
   * - ``GeneralizedOneRenewal``, ``GeneralizedRenewal``, ``ARA`` and ``ARI``
       with a Weibull, Exponential or Rayleigh life (``ARI``: any of its rates)
     - The condition, and the answer, for most data
   * - Equivalent time scales, service ageing
     - The answer
   * - Competing risks and panel multi-state models with constant rates; two
       causes with intervals
     - The condition, and the answer
   * - Copulas of three and more series, ``CopulaRegression``
     - The answer, and data that have none
   * - Gamma and Wiener processes, destructive degradation, joint models
     - Whether there is an answer, and for the processes the answer
   * - ``MPS``, ``MSE``, ``MPP``, ``MOM``; ``RankAFT``, ``AdditiveHazards``,
       ``AalenAdditive``, ``CoxAalen``, ``QuantileRegression``
     - When there is a best answer, and for most the answer

What is asked of a proof
------------------------

A model moves from "Open" only when all of this is there:

1. the condition or the ceiling as a written argument, with every way to the
   edge of the parameters' range named, and what it does not cover said;
2. an allowance for rounding wherever two numbers are compared;
3. a test on random samples against a separate search, with data on both sides
   of the condition: just enough, and just short;
4. a check by someone who did not write it.

Data are refused only on a proof that they have no solution. Where a proof does
not settle a sample, the fit runs, and says ``"not proven"``.
