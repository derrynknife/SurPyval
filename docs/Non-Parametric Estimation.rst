
Non-Parametric Estimation
=========================

Non-parametric survival analysis is the attempt to capture the distribution of survival data without making any assumptions about the shape of the distribution. That is, non-parametric analysis, unlike parametric analysis, does not assume that the survival data was Weibull distributed or that it was Normally distributed etc. Concretely, non-parametric estimation does not attempt to estimate the parameters of a distribution, therefore "non-parametric." Parametric analysis is covered in more detail in the :doc:`Parametric Estimation` section but it is important to contrast non-parametric estimation against what it is not. So what exactly is non-parametric analysis?

Survival analysis is using statistics to answer the question 'what is the probability that the thing survived to a particular time?' Non-parametric analysis answers this by estimating the probability from the proportion that have failed (had the event) up to a given time. This can be done by either estimating the probability of surviving a particular segment (the Kaplan-Meier approach) or by estimating the hazard rate and accumulating it (the Nelson-Aalen and Fleming-Harrington approach). When the data are too incomplete for either — left or interval censoring, or right truncation — the Turnbull estimator finds the most likely curve directly.

The price of making no assumption about shape is that a non-parametric estimate can only say something about times at which data were actually seen: it is a step function that changes only at observed values, it cannot extrapolate beyond the largest observation, and it cannot say anything below the earliest time at which items were being watched. Parametric models trade an assumption for the ability to interpolate and extrapolate; the non-parametric estimate is the yardstick against which that assumption is judged.

This page is the theory. For runnable examples of everything described here see :doc:`Non-Parametric SurPyval Modelling`.

**The xrd format.** Non-parametric estimation is well understood by appreciating the data format used to estimate the CDF. Specifically, the 'xrd' format and particularly understanding the r and d sets of that format.

The number of components at risk, :math:`r`, at a given time, :math:`x`, is the number of things at risk just prior to time :math:`x`. The number of deaths, :math:`d`, is the number of the at risk items that died (or failed) at time :math:`x`. So for completely observed data the number at risk counts down for every death. So r would count down, e.g. 6, 5, 4, 3... for each death, 1, 1, 1, 1, ... So in this example there were 6 items at risk and one death at the first time. Then, because there was 1 death at the first time the number of items at risk has decreased to 5, therefore for the next death there are only 5 at risk. This continues further until there are no more items at risk because they have all died, i.e. there is 1 at risk and 1 death.

This can be extended to more than one death. For example, the risk set could be 8, 6, 5, 3, 2, 1. with an accompanying death set of 2, 1, 2, 1, 1, 1. In this example there were times where there were 2 deaths and therefore the number at risk decreased by 2 after that number of deaths.

So a complete example of this format is:

.. code-block:: python

    x = [1, 2, 3, 4, 5, 6]
    r = [7, 5, 4, 3, 2, 1]
    d = [2, 1, 1, 1, 1, 1]

This format for data is not how survival data is usually provided in text books or papers. Survival data is usually displayed with the simple list of failure times such as "1, 3, 6, 7, 10, 16". The first step surpyval does for non-parametric analysis is to transform data into the xrd format. All the :code:`fit()` methods for surpyval take as input the xcnt format, see more at the :doc:`Types of Data` docs. So if you provide surpyval with the data "1, 2, 3, 4, 5, 6" it will assume that each of them are one death, and then create the risk set from the death counts resulting in the xrd format from above. (If you already have data in the xrd format you can skip the conversion: every estimator except Turnbull has a ``from_xrd(x, r, d)`` method.)

**Right censoring enters through the risk set.** A right censored item is one we stopped watching while it was still working. It contributes no death, but it *was* at risk up to the time it was censored, so it is counted in :math:`r` at every time up to and including its censoring time, and removed afterwards. In particular, an item censored at exactly the same time as a death is counted as at risk for that death: the convention is that failures at a given time happen just before censorings at that time. For example the data 1, 2, 2+, 3 (where + marks a censored value) becomes :math:`x = (1, 2, 3)`, :math:`r = (4, 3, 1)` and :math:`d = (1, 1, 1)`. The censored item is in the risk set at time 2, and gone by time 3. This is the only thing censoring changes, which is why the Kaplan-Meier, Nelson-Aalen and Fleming-Harrington estimators handle right censoring with no modification at all.

**Left truncation (delayed entry) also enters through the risk set.** A left truncated item is one that only came under observation at some entry time :math:`t_l`; had it failed before then we would never have known it existed. Such an item cannot be counted as at risk before it entered. SurPyval uses the standard :math:`(t_l, x]` convention (the same one as R's ``survival`` package and lifelines): an item is at risk at time :math:`t` if :math:`t_l < t \leq x`. An item entering at *exactly* the time of an event is therefore **not** at risk for that event, and an observed value equal to its own entry time is rejected as invalid (it would have a zero-length observation window). For example, with values 2, 3, 3, 4, 5, 6 and entry times 0, 0, 1, 1, 2, 2 the risk set is :math:`r = (4, 5, 3, 2, 1)` at :math:`x = (2, 3, 4, 5, 6)`: the two items entering at time 2 are not at risk for the failure at 2, but they are at risk by time 3, so the risk set *grows* from 4 to 5. With delayed entry the risk set need not decrease, which is the whole mechanism by which truncation is handled.

Two consequences are worth stating. First, the estimate is really of survival *conditional on surviving to the earliest entry time* — nothing can be learned about what happened before anyone was being watched. Second, if only a handful of items have entered at early times the risk set there is small, and a single early failure can move the estimate a long way (with one item at risk and one failure, the Kaplan-Meier estimate drops to zero and stays there). Always look at :math:`r` when working with delayed entry.

**What does not fit into the xrd format.** Left censoring (we only know the failure was *before* some time), interval censoring (it was *between* two times) and right truncation (items that fail *after* some time are never seen) cannot be expressed as a count of deaths at a time with a known risk set: the death times are not known, or the number at risk is not known. SurPyval raises an error if you pass such data to the Kaplan-Meier, Nelson-Aalen or Fleming-Harrington estimators. The Turnbull estimator, described below, handles them by estimating the :math:`r` and :math:`d` sets rather than counting them.

Given we now understand the format of the data we can estimate the probability of survival to some time with non-parametric methods. The first method we will visit is the Kaplan-Meier.

Kaplan-Meier Estimation
-----------------------

Kaplan-Meier [KM]_ is a very popular method for estimating survival curves for populations. The insight for this method is that for each time there is a death, we can estimate the probability of having survived since the previous deaths. Using the data from above as an example, at time 1, there are 7 items at risk and there are 2 deaths. We can therefore say that the probability of surviving this period was (7 - 2)/7, i.e. 5/7. Then the next time there is a death, the probability of having survived that extra time is (5 - 1)/5, i.e. 4/5.

To be clear, this is the chance of survival between each death. Therefore the chance of surviving up to a given time is the chance of surviving each segment. Therefore the probability of surviving up to any given time is the probability of surviving through all the previous segments. The probability of surviving multiple outcomes is the multiplication of each of the survival probabilities. Surviving through three sections is equal to the probability that I survive the first, then multiply this by the probability of surviving the second, then multiplying this result with the probability of surviving the third. So continuing our example from above, the probability of surviving the first two segments is (5/7) x (4/5) = 4/7.

Therefore using the at risk count, r, and the death count, d, can be used to estimate the segment survival probabilities and the survival probability to any point can be found by multiplying these probabilities. Formally, this has the following formula:

.. math::

   R(x) = \prod_{i:x_{i} \leq x}^{} \left ( 1 - \frac{d_{i} }{r_{i}}  \right )

where :math:`x_i` are the distinct observed times, :math:`r_i` the number at risk just before :math:`x_i` and :math:`d_i` the number of failures at :math:`x_i`. This is why it is also called the *product-limit* estimator. Because each factor is a ratio of counts the estimate is a step function that drops only at failure times; censored values change later factors (through :math:`r`) but never cause a drop themselves. For the example above the estimate is 5/7, 4/7, 3/7, 2/7, 1/7 and finally 0: with no censoring the Kaplan-Meier is exactly one minus the empirical CDF.

**Why this is the "right" answer.** The Kaplan-Meier is the non-parametric maximum likelihood estimator (NPMLE) for right censored and left truncated data: of all distributions, the one putting probability mass :math:`d_i / r_i \times R(x_{i-1})` at each failure time is the one that makes the observed data most likely. An equivalent and very intuitive construction is Efron's *redistribute-to-the-right* algorithm [Efron1967np]_: start with mass :math:`1/N` on every observation, then, working from left to right, take the mass of each censored observation and share it equally among all observations to its right. A censored item has, after all, failed at some later time, and with no other information it is equally likely to be any of the later ones. The mass left on the failures is exactly the Kaplan-Meier. Keep this picture in mind: it is the same idea the Turnbull estimator generalises.

Greenwood's variance
^^^^^^^^^^^^^^^^^^^^

The Kaplan-Meier is an estimate, so it has uncertainty. Each factor :math:`1 - d_i/r_i` is an estimated binomial proportion, and the uncertainty of the product is most easily found on the log scale, where the product becomes a sum. Working with the cumulative hazard :math:`H(x) = -\ln R(x)`, Greenwood's formula [Greenwood1926np]_ is

.. math::

   \widehat{Var}\left(\hat{H}(x)\right) = \sum_{i:x_{i} \leq x} \frac{d_{i}}{r_{i} \left ( r_{i} - d_{i} \right )}

and, by the delta method, :math:`\widehat{Var}(\hat{R}(x)) \approx \hat{R}(x)^2 \, \widehat{Var}(\hat{H}(x))`. Two things are visible in the formula. The terms grow as the risk set shrinks, so the estimate is least certain in the right-hand tail where few items remain. And when :math:`d_i = r_i` (everyone still at risk fails, which happens at the last value of a data set with no right censoring) the term is undefined: the estimate has reached 0 and Greenwood's formula has nothing to say there. SurPyval stores the cumulative variance of :math:`\hat{H}` for every fitted model in the attribute ``greenwood`` (the name is historical; for the Nelson-Aalen and Fleming-Harrington estimators it holds their own variance, given below).

From a variance to confidence bounds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

All the estimators on this page produce confidence bounds the same way, from :math:`\hat{\sigma}^2(x) = \widehat{Var}(\hat{H}(x))`. Write :math:`z` for the standard normal quantile: :math:`z = \Phi^{-1}(1 - \alpha/2)` for a two-sided interval and :math:`z = \Phi^{-1}(1 - \alpha)` for a one-sided bound, where :math:`\alpha` is ``alpha_ci`` (0.05 by default).

The naive ("plain", or plain Greenwood) interval is :math:`\hat{R} \pm z \hat{R} \hat{\sigma}`. It is symmetric, but a survival probability is not: near 0 or 1 this interval spills outside :math:`[0, 1]` and it tends to undercover in small samples.

The default ("log-log") interval instead applies the normal approximation to :math:`\ln \hat{H}(x) = \ln(-\ln \hat{R}(x))`, which is unbounded in both directions and much closer to normally distributed. Its standard error is :math:`\hat{\sigma}/\hat{H}` (delta method again), and transforming back gives

.. math::

   \left[ \hat{R}(x)^{\exp\left(z\hat{\sigma}(x)/\hat{H}(x)\right)},\;
          \hat{R}(x)^{\exp\left(-z\hat{\sigma}(x)/\hat{H}(x)\right)} \right]

which always lies within :math:`[0, 1]`. This is the "log(-log)" or "exponential Greenwood" interval, and it is what ``cb()`` and ``plot()`` use unless told otherwise (``bound_type='plain'`` selects the plain interval). The same recipe on other scales gives the other intervals ``cb()`` offers: on :math:`\ln\hat{R}` (``'log'``, :math:`\hat{R}e^{\pm z\hat{\sigma}}`, the upper end cut at 1; R's default), on the log-odds (``'logit'``, :math:`\operatorname{logit}\hat{R} \pm z\hat{\sigma}/(1-\hat{R})`) and on :math:`\arcsin\sqrt{\hat{R}}` (``'arcsine'``, half width :math:`\tfrac12 z\hat{\sigma}\sqrt{\hat{R}/(1-\hat{R})}`) [BorganLiestol1990np]_. Two more change the variance rather than the scale: ``'peto'`` is the plain interval with Peto's variance :math:`\hat{R}^2(1-\hat{R})/Y(x)`, with :math:`Y(x)` the number at risk, which is larger than Greenwood's late in follow-up under censoring and so cautious there; ``'rothman'`` is Rothman's Wilson-type (score) interval for a proportion, with the effective sample size :math:`n' = \hat{R}(1-\hat{R})/\widehat{\operatorname{Var}}(\hat{R})`. In simulation (n = 100, about 30% censored, at the quartiles) all of them cover 94% to 96% for a nominal 95%, except the one-sided ``'log'`` lower bound (about 93.5%) and Peto's one-sided lower bound at the third quartile (about 97.7%). Bounds on :math:`F = 1 - R` and on :math:`H = -\ln R` are the corresponding transformations of the bounds on :math:`R`. A few practical details of the implementation:

- The bounds are asymptotic, so only the normal (``dist='z'``) statistic is offered; for small samples, or for the Turnbull estimator, use the bootstrap (below).
- Where the variance is undefined because the estimate has reached zero (Kaplan-Meier with no right censoring at the last value) the lower bound is set to 0 and the upper bound to the last finite upper bound, so bounds can still be drawn to the last observation.
- Where the variance is still zero (before the first failure, e.g. when the first values are right censored) the ``'log-log'`` bounds are :math:`[1, 1]`: the estimate is 1 and the formula has no uncertainty to report.
- Below the first observed value both bounds are the estimate's start, 1; above the last ``cb()`` returns ``nan``, with a warning.

Pointwise bounds, bands and the bootstrap
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The interval above is *pointwise*: at any single time :math:`x` it covers the true :math:`R(x)` with probability :math:`1-\alpha`. It does **not** mean that the whole true curve lies between the two bound curves with that probability; a curve has many opportunities to escape somewhere. If the question is "is this whole curve (for example a fitted Weibull) consistent with the data?", you need a *simultaneous confidence band*, which is wider. SurPyval provides the two classical bands via ``band()``: the Hall-Wellner band [HallWellner1980np]_, whose width is proportional to :math:`(1 + N\hat{\sigma}^2(x))/\sqrt{N}` with :math:`N` the total number of items, and Nair's equal-precision band [Nair1984np]_, which is the pointwise interval with a larger critical value. The critical values come from the supremum of a (standardised) Brownian bridge over the range of the data, computed numerically (to about 1e-8, rather than read from a table or simulated) so that they are exact for whatever range the data give; the bands are defined only between the first and last points with a positive, finite variance. Near either end of the data the estimate rests on a handful of failures, or of items at risk, and its error is far from the normal the bands assume. Two things then matter. The first is the scale the band is applied on: SurPyval applies it, by default, to :math:`\arcsin\sqrt{\hat{R}(x)}`, whose half width is :math:`\tfrac12 c\,\hat{\sigma}(x)\sqrt{\hat{R}(x)/(1 - \hat{R}(x))}` for a band of half width :math:`c\,\hat{\sigma}(x)` on :math:`\hat{R}` itself (the delta method), cut at 0 and :math:`\pi/2` [BorganLiestol1990np]_. The second is the range: the equal-precision band's boundary, :math:`c\sqrt{a(1-a)}` for the Brownian bridge in :math:`a = N\hat{\sigma}^2/(1 + N\hat{\sigma}^2)`, makes its critical value grow without limit as the range reaches :math:`a = 0` or 1, and the theory is for a range :math:`[t_L, t_U]` inside the data. By default it covers the times with :math:`0.1 \le a \le 0.9`, inside the range over which Klein and Moeschberger's Table C.3 gives its critical values (:math:`a_L` from 0.02, :math:`a_U` to 0.98; their Table C.4 is the Hall-Wellner band's), and ``x_range=(t_L, t_U)`` sets any range. In simulation (n = 40 to 400) it then covers 94% to 96% for a nominal 95%; over the first to the last event it covered about 93% on the arcsine scale, 87% to 89% on the log(-log) scale (``bound_type='log-log'``, the pointwise default) and 83% untransformed (``'plain'``), most misses at the first few events. The Hall-Wellner band, whose boundary in :math:`a` is flat, covers about 95% over the first to the last event. See [KleinMoeschberger2003np]_ (section 4.4) for the derivations. ``method='equal-precision'`` is another name for ``'nair'``. ``bound='lower'`` or ``'upper'`` gives a one-sided band [HallWellner1980np]_, whose critical value is the quantile of the one-sided supremum (of :math:`B(a)`, without the absolute value): for Hall-Wellner in closed form up to one integral, :math:`1 - e^{-2c^2}` over the whole range, and for the equal-precision band by the same kind of grid as the two-sided values. ``on='ff'`` or ``on='Hf'`` gives the band of :math:`F = 1 - R` or of :math:`H = -\log R`, the band of :math:`R` mapped through the function, which keeps its coverage; on a Nelson-Aalen model the log(-log) and arcsine bands on ``'Hf'`` are the log and arcsine-transformed bands of the cumulative hazard of Bie, Borgan and Liestøl (1987) (Klein and Moeschberger, section 4.4, Practical Note 1). Their untransformed band of :math:`H` is not offered: ``on='Hf'`` refuses ``bound_type='plain'``. ``method='bootstrap'`` is the Hall-Wellner band with its critical value from the bootstrap [Akritas1986np]_: the observations are resampled with replacement ``n_boot`` times (1000 by default), the estimate is refitted to each, and the critical value is the :math:`1-\alpha` quantile of :math:`\sup_x |\hat{R}^*(x) - \hat{R}(x)| / (\hat{R}(x) w(x))` over the band's range, :math:`w = (1 + N\hat{\sigma}^2)/\sqrt{N}` (the signed supremum for a one-sided band). As the Brownian bridge's value is, it is found on the survival scale and used on every ``bound_type``. Akritas showed that the bootstrap of the Kaplan-Meier process has the same limit as the process itself, so the band holds its level as the Brownian-bridge band does, in the limit; it takes the finite sample's own law in place of the limit, which is meant to help where the limit is poor. In SurPyval's calibration study (Weibull lifetimes, 30% censored, 500 samples) it covered below nominal in every cell, more so in the smaller sample: at :math:`n = 30`, 0.836 and 0.912 two-sided and 0.786 and 0.872 lower at 90% and 95%; at :math:`n = 100`, 0.864, 0.932, 0.848 and 0.908. Its bootstrap critical value ran about 13% below the Brownian bridge's at :math:`n = 30`, part of it because the bootstrap world's truth is the step function itself, without the true curve's fall within a step. On the same design the default Hall-Wellner band covered 0.952 two-sided and 0.962 lower at 95% (:math:`n = 100`), so it is the one to use there. Akritas's theory is for the Kaplan-Meier estimate, and the band is offered on Nelson-Aalen and Fleming-Harrington estimates too, which share its limit. The bootstrap is offered with the Hall-Wellner shape only; for the equal-precision shape use ``method='nair'`` (``'equal-precision'``). A Turnbull estimate refuses it and points to its pointwise ``cb()``: with interval- or left-censored rows the NPMLE converges at :math:`n^{1/3}` to a non-Gaussian limit, where the plain bootstrap is not consistent (Groeneboom and Wellner, 1992; Kosorok, 2008).

The asymptotic formulas all rest on large-sample theory for counts that were actually observed. When that is doubtful (small samples, or Turnbull estimates built from expected counts) the non-parametric bootstrap is the robust alternative: ``cb(method='bootstrap')`` resamples the original observations with replacement, refits the same estimator to each resample and reports the percentile interval of the refitted curves at each requested time.

The coverage of these pointwise bounds and bands measured in the weekly calibration studies, by estimator, censoring and sample size, is tabulated in :doc:`Coverage` (:doc:`coverage/non-parametric-estimators`).

Quantiles, the median and the mean
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Because the estimate is a step function, its quantile is defined as the smallest observed value at which the estimated CDF reaches the requested probability, :math:`\hat{q}(p) = \min\{x_i : \hat{F}(x_i) \geq p\}`, and the median is :math:`\hat{q}(0.5)`. SurPyval allows :math:`10^{-9}` of round-off in that comparison, so that a curve which reaches :math:`p` exactly on paper, such as the Kaplan-Meier of 1 to 30 at 15, is not put a step late. With right censoring the estimate may never reach :math:`p` (the curve stops above :math:`1-p`), in which case the quantile is undefined and SurPyval returns ``nan`` rather than guess. A confidence interval for a quantile is found by the Brookmeyer-Crowley method [BrookmeyerCrowley1982np]_: invert the pointwise bounds, i.e. take all times at which the confidence interval for :math:`R(x)` contains :math:`1 - p`.

In SurPyval ``quantile_cb(p)`` returns, for each :math:`p`, the first observed time at which the lower bound of :math:`R` has fallen to :math:`1 - p` (the lower end of the interval) and the first observed time at which the upper bound of :math:`R` has fallen *below* :math:`1 - p` (the upper end). With heavy censoring the upper bound may never get that low, and the upper end is then ``nan``: the interval is open to the right, the data being consistent with the quantile lying beyond the last observation.

``median_cb()`` is that interval at :math:`p = 0.5`, the median survival time's, as R's ``print(survfit(...))`` reports it, and ``bound="lower"`` or ``"upper"`` (on it and on ``quantile_cb``) gives one end of the interval at twice ``alpha_ci``: the one-sided bound at ``alpha_ci``. With ``bound_type="log-log"`` (the default), ``"log"`` and ``"plain"`` the ends agree with R's ``quantile(survfit(..., conf.type = "log-log" / "log" / "plain"))`` on the lung data at every quartile. Where a pointwise upper bound is not monotone (it can rise a little after a late failure on the log scale), SurPyval ends the interval at the first time the bound is below :math:`1 - p`, which is where the set of times defining the interval ends; R's ``findq`` reads the bound as if it were sorted and can report a later time.

The mean is the area under the survival curve. With right censoring the curve does not reach zero, so the area to infinity is unknown; what can be estimated is the area up to a horizon :math:`\tau`, the *restricted* mean (see `Restricted mean survival time`_ below). SurPyval's ``mean()`` integrates the step function from 0 to :math:`\tau`, defaulting :math:`\tau` to the largest observed value; if the estimate reaches zero this is the ordinary mean of the estimated distribution. A :math:`\tau` beyond the last observation is refused while the estimate there is above zero: the area past it is not estimable.

No failures at all: success-run testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A common reliability test is to run :math:`n` items for a fixed duration (or demand) and hope that none fail. If none do, the Kaplan-Meier estimate is 1 with zero variance, which is true of the sample but useless as a statement about the population. The question is instead: what is the lowest reliability consistent with seeing :math:`n` successes in a row? If the true probability of success is :math:`R` and trials are independent, the chance of :math:`n` successes is :math:`R^n`. The smallest :math:`R` for which that chance is still at least :math:`\alpha` is the lower :math:`1-\alpha` confidence bound

.. math::

   R_L = \alpha^{1/n}.

For example, 59 successes demonstrate :math:`R \geq 0.95` at 95% confidence (:math:`0.05^{1/59} \approx 0.9505`), and 22 successes demonstrate :math:`R \geq 0.90` at 90% confidence. This is ``surpyval.success_run(n, alpha_ci=...)``; the exact (Clopper-Pearson) bounds of a ``Bernoulli`` fit, ``param_cb("p")``, give the same bound and extend it to tests with failures.

Nelson-Aalen Estimation
-----------------------

The Nelson-Aalen estimator [NA]_, instead of finding the probability, estimates the cumulative hazard function, and given that we know the relationship between the cumulative hazard function and the reliability function, the Nelson-Aalen cumulative hazard estimate can be converted to a survival curve.

A word on names, because the literature is not consistent. The survival curve :math:`e^{-\hat{H}}` built from the Nelson-Aalen cumulative hazard is called the *Breslow* estimator by some authors and, confusingly, the *Fleming-Harrington* estimator by others (R's ``survfit`` has used ``type="fleming-harrington"`` for it, and ``type="fh2"`` for the tie-corrected version). In SurPyval, ``NelsonAalen`` is :math:`e^{-\hat{H}}` with the plain Nelson-Aalen :math:`\hat{H}`, and ``FlemingHarrington`` is :math:`e^{-\hat{H}}` with the tie-corrected :math:`\hat{H}` described in `Fleming-Harrington Estimation`_ below. The two are identical when there are no tied failures.

The first step in computing the NA estimate is to convert your data to the x, r, d format. Once in this format the instantaneous hazard rate is found by:

.. math::

   h(x) = \frac{d_{x} }{r_{x}}

This estimate of the instantaneous hazard rate is the proportion of deaths/failures at a value, x, among those at risk there. Strictly, :math:`d_x/r_x` is the *increment* of the cumulative hazard at :math:`x` (a probability of failing at :math:`x` given survival to just before it), not a rate per unit time. Then to find the cumulative hazard rate for any x we simply take the sum of the instantaneous hazard rates for all the values below x. Mathematically:

.. math::
   H(x) = \sum_{i:x_{i} \leq x}^{} \frac{d_{i} }{r_{i}}

Then, since we know that the reliability, or survival function, is related to the cumulative hazard function, we can easily compute it.

.. math::
   R(x) = e^{-H(x)}

So we now have the survival/reliability function. One benefit of the Nelson-Aalen estimator is that it does not estimate a probability of 0 for the highest value (in a completely observed data set). This means that for a completely observed data set the whole estimation can be plotted on a transformed y-axis. The Fleming-Harrington estimate below has the same benefit, and is SurPyval's default plotting position (the Nelson-Aalen was, before v0.37).

**How it relates to the Kaplan-Meier.** Compare the factor each estimator applies at a failure time: Kaplan-Meier multiplies by :math:`1 - d_i/r_i`, Nelson-Aalen by :math:`e^{-d_i/r_i}`. Since :math:`e^{-u} \geq 1 - u` for all :math:`u`, the Nelson-Aalen survival estimate is always at least as large as the Kaplan-Meier. When :math:`d_i/r_i` is small (large risk set, few ties) the two factors are almost equal and so are the estimates; they separate when a large fraction of the risk set fails at once — with many ties, or in the tail where the risk set is small. In the worked example above, the survival at time 1 is 0.714 by Kaplan-Meier and 0.751 by Nelson-Aalen, and at the last value 0 versus 0.077.

**Variance.** The variance of :math:`\hat{H}` used by SurPyval for the Nelson-Aalen estimator is Aalen's (Poisson-type) estimator [Aalen1978np]_,

.. math::

   \widehat{Var}\left(\hat{H}(x)\right) = \sum_{i:x_{i} \leq x} \frac{d_{i}}{r_{i}^{2}},

which Klein [Klein1991np]_ recommends for its small-sample performance. Unlike Greenwood's formula it stays finite when :math:`d_i = r_i`, so Nelson-Aalen bounds are defined right up to the last observation. The bounds themselves are built exactly as described in `From a variance to confidence bounds`_.

Hazard rates and densities from a step function
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A non-parametric estimate of :math:`H` is a step function, and the derivative of a step function is zero almost everywhere and infinite at the steps, so the hazard *rate* :math:`h(x) = dH/dx` cannot be read off it directly. SurPyval offers two approximations. ``hf()`` differences the cumulative hazard between the points you ask for, so the answer is an *increment* over your grid, not a rate per unit time, and it depends on the grid you choose. (Two conventions of ``hf()`` are worth knowing: the first point has nothing before it to difference from and repeats the second point's value, and a zero increment, i.e. a gap in the grid with no failure, is replaced by the previous non-zero one. A single point returns the jump of the step it falls in.) ``df()`` is the drop in the survival over the same step, the probability the estimate puts there (:math:`S(1 - e^{-\Delta H})` for a step of :math:`\Delta H` starting at :math:`S`, close to :math:`h e^{-H}` for small steps), so it inherits the same grid dependence and conventions; it stays finite where a Kaplan-Meier estimate falls to zero, whose last ``hf()`` is infinite. The better estimate is ``smoothed_hf()``, which spreads each jump :math:`\Delta \hat{H}(x_i)` over a neighbourhood with an Epanechnikov kernel of bandwidth :math:`b`,

.. math::

   \hat{h}(t) = \frac{1}{b} \sum_{i} K\left( \frac{t - x_i}{b} \right) \Delta \hat{H}(x_i),
   \qquad K(u) = \tfrac{3}{4}(1 - u^2) \text{ for } |u| \leq 1,

with a correction near the ends of the data where part of the kernel falls outside the observed range (the sum is divided by the share of the kernel's mass that lies inside the range). The bandwidth trades bias (large :math:`b` flattens real features) against variance (small :math:`b` is noisy); the default of one eighth of the observed range is only a starting point. The estimate is ``nan`` outside the observed range, and an infinite jump (a Kaplan-Meier falling to zero at the last failure) is left out of the sum. See [KleinMoeschberger2003np]_ (section 6.2).

Fleming-Harrington Estimation
-----------------------------

The Fleming-Harrington estimator [FH]_, uses the same principle as the Nelson-Aalen estimator. That is, it finds the cumulative hazard function and then converts that to the reliability/survival estimate. However, the NA estimate assumes, for any given step, that the number of items at risk is the same for each of the tied deaths; the FH estimate changes this. If :math:`d` items fail "at the same time" they did not really fail at the same instant — the ties are an artefact of recording to finite precision — so the FH estimator imagines them failing one after another, with the risk set shrinking by one after each. Mathematically, the hazard rate is calculated with:

.. math::

   h(x) = \frac{1}{r_{x}} + \frac{1}{r_{x} - 1} + \frac{1}{r_{x} - 2} + ... + \frac{1}{r_{x} - (d_{x} - 1)}

Which can be summarised as:

.. math::

   h(x) = \sum_{j=0}^{d_x-1} \frac{1}{r_x - j}

The cumulative hazard rate therefore becomes:

.. math::
   H(x) = \sum_{i:x_{i} \leq x} \sum_{j=0}^{d_i-1} \frac{1}{r_i - j}

and, as for the Nelson-Aalen, :math:`R(x) = e^{-H(x)}`. You can see that the cumulative hazard rate will be slightly higher than the NA estimate since:

.. math::

   \underbrace{\frac{1}{r_{x}} + ... + \frac{1}{r_{x}}}_{d_x \text{ terms}} \leq \frac{1}{r_{x}} + \frac{1}{r_{x} - 1} + ... + \frac{1}{r_{x} - (d_{x} - 1)}

with equality exactly when there is a single death/failure at that time (:math:`d_x = 1`). So the Fleming-Harrington estimate is *identical* to the Nelson-Aalen when there are no tied failures, and differs from it only at tied failure times. There is also an ordering between all three estimators: since each term :math:`e^{-1/(r-j)} \geq 1 - 1/(r-j)` and :math:`\prod_{j=0}^{d-1}(1 - \frac{1}{r-j}) = 1 - \frac{d}{r}`, at every step

.. math::

   R_{KM}(x) \leq R_{FH}(x) \leq R_{NA}(x).

In the worked example the survival at time 1 (two tied failures among seven) is 0.714, 0.734 and 0.751 respectively. The Fleming-Harrington and Nelson-Aalen estimates are particularly useful for small samples, see [FH]_.

Which of them is right on average where failures are tied, and of what (the cumulative hazard or the reliability), and what the Fleming-Harrington has from each of the other two, is worked out with proofs in :doc:`Theorems 33 to 42 </proofs/nonparametric>`.

The variance of :math:`\hat{H}` uses the same tie-splitting as the estimator,

.. math::

   \widehat{Var}\left(\hat{H}(x)\right) = \sum_{i:x_{i} \leq x} \sum_{j=0}^{d_i-1} \frac{1}{(r_i - j)^2},

which is the variance used by R's ``survfit`` with ``ctype=2``, and reduces to the Nelson-Aalen variance :math:`\sum d_i/r_i^2` when there are no ties.

The Turnbull estimator (below) produces *expected*, and therefore fractional, death counts. SurPyval extends the tie-splitting ladder to a fractional :math:`d` by taking the whole terms :math:`1/r, 1/(r-1), \ldots` for the first :math:`\lceil d \rceil - 1` failures and a pro-rata share of the next term for the remainder, so the Fleming-Harrington estimator can be applied to a Turnbull ladder. For example :math:`d = 2.5` gives :math:`1/r + 1/(r-1) + 0.5/(r-2)`, and any :math:`d \leq 1` gives :math:`d/r`, the Nelson-Aalen term. This extension is SurPyval's own choice, not something from [FH]_. Counts that differ from a whole number only by floating-point round-off (the EM can produce :math:`1 + 2\times 10^{-16}`) are treated as that whole number, so they do not add a spurious extra term with a near-zero risk set.


Turnbull Estimation
-------------------

The Turnbull estimator is a remarkable non-parametric estimation method for data that can handle arbitrary censoring and truncation [TB]_. The Turnbull estimator can be found with a procedure of finding the most likely survival curve from the data, for that reason it is also known as the Non-Parametric Maximum Likelihood Estimator (NPMLE). The Kaplan-Meier is also a non-parametric maximum likelihood estimator, so is there a contradiction? No: for data that the Kaplan-Meier can handle (exact, right censored and left truncated observations), the Turnbull NPMLE *is* the Kaplan-Meier. Turnbull's contribution is the generalisation to data that the Kaplan-Meier cannot handle. (Whether SurPyval's ``Turnbull`` *output* equals the Kaplan-Meier depends on an option; see `Why a Turnbull fit need not equal the Kaplan-Meier`_.)

Every observation as an interval
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Turnbull estimate is really an estimate of the observed failures given censoring, and then the 'ghost' failures (as Turnbull describes it) due to truncation. Turnbull's estimate converts all failures to interval failures regardless of the censoring. This is because a left censored point is equivalent to an intervally censored observation in the interval -Inf to x, and a right censored point is equivalent to an intervally censored observation in the interval x to Inf. An exactly observed failure at :math:`x` is the degenerate interval :math:`[x, x]`.

SurPyval uses the standard :math:`(l, r]` convention for censoring intervals: an observation censored in :math:`(l, r]` failed strictly after :math:`l` and at or before :math:`r`. So an interval whose right end coincides with an exactly observed failure time *can* have failed at that time, and a left censored observation at :math:`x`, i.e. :math:`(-\infty, x]`, can have failed at :math:`x` itself. This matches Turnbull's paper, and the :math:`(t_l, x]` convention used for truncation windows.

Next the time axis is cut into pieces at every distinct endpoint: every observed value, every interval end and every truncation time, with an extra zero-width piece :math:`[x, x]` at each exactly observed time to hold the mass of that failure. Let :math:`p_j` be the (unknown) probability that a failure falls in piece :math:`j`; the survival curve is determined by these masses, so estimating the :math:`p_j` *is* estimating the curve. Then for all the pieces between negative infinity and infinity we find how many failures happened in each. This value need not be a whole number since a single observation could have failed across several pieces.

The self-consistency (EM) algorithm
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If we knew the curve we could say where each observation most likely failed; if we knew where each failed we could estimate the curve by counting. Turnbull's algorithm alternates between these two, which makes it an instance of the Expectation-Maximisation (EM) algorithm. Suppose observation :math:`i` (which may represent :math:`n_i` identical items) has censoring interval :math:`A_i` and truncation window :math:`B_i`, and write :math:`\alpha_{ij} = 1` if piece :math:`j` lies inside :math:`A_i` (the observation could have failed there) and 0 otherwise, and :math:`\beta_{ij} = 1` if piece :math:`j` lies inside :math:`B_i` (a failure there would have been observable) and 0 otherwise.

**E-step, observed failures.** Given the current masses :math:`p`, the expected number of observation :math:`i`'s failures that fell in piece :math:`j` is its count shared out over the pieces it could have failed in, in proportion to how likely each piece is:

.. math::
   \mu_{ij}(p) = n_i \frac{\alpha_{ij}p_j}{\sum_{k=1}^{m}\alpha_{ik}p_k}

where :math:`m` is the number of pieces. For a right censored observation this is exactly the redistribute-to-the-right idea from the Kaplan-Meier section; for an exact observation all the count lands on its own zero-width piece.

**E-step, ghosts.** If an observation is truncated, it was only a possible observation among others that would have been seen had the observation not been limited. If the probability of falling inside the window is :math:`P(B_i) = \sum_k \beta_{ik}p_k`, then for every item seen there were, on average, :math:`(1 - P(B_i))/P(B_i)` unseen 'ghost' items whose failures fell outside it. Spreading them over the pieces outside the window gives:

.. math::
   \nu_{ij}(p) = n_i \frac{(1 - \beta_{ij})p_j}{\sum_{k=1}^{m}\beta_{ik}p_k}

**M-step.** We can then estimate the probability of failure in each piece as the total expected failures in that piece divided by the total expected failures:

.. math::
   p_j = \frac{\sum_{i=1}^{N} \left( \mu_{ij} + \nu_{ij} \right)}{M(p)}
   \qquad\text{where}\qquad
   M(p) = \sum_{i=1}^{N} \sum_{j=1}^{m} \left( \mu_{ij} + \nu_{ij} \right)

Using this estimate of the masses, it can be input to the start of this procedure and it done again. This can then be repeated over and over until the values do not change; a solution that reproduces itself this way is called *self-consistent*. At this point we have reached the NPMLE estimate of the survival function!

It helps to see the M-step in xrd terms. Call :math:`d_j = \sum_i (\mu_{ij} + \nu_{ij})` the expected deaths in piece :math:`j` and :math:`r_j = \sum_{k \geq j} d_k` the expected number at risk just before it. The Kaplan-Meier on this *expected* ladder, :math:`\prod (1 - d_j/r_j)`, telescopes to a curve whose mass in piece :math:`j` is exactly :math:`d_j / M`. The M-step is therefore just a Kaplan-Meier applied to expected counts, which is why a fitted Turnbull model has ``r`` and ``d`` attributes like every other estimator, with fractional values.

In SurPyval the iteration stops when the largest change in any :math:`p_j` falls below ``tol`` (default :math:`10^{-10}`), or after ``max_iter`` iterations (default 1000), with a warning if the tolerance was not reached. The iteration starts from equal masses on every piece (under truncation, on every piece some observation could have failed in). With the Kaplan-Meier option and no truncation it starts instead on Turnbull's *innermost intervals*, the runs of pieces that begin where some observation's possible failure pieces begin and end where some observation's end, with no other beginning or end in between. Every other piece is dominated: any observation that could have failed there could also have failed in an innermost interval, so the NPMLE gives it no mass [TB]_. Starting there spares the EM from draining that mass away, which it does only slowly, leaving residues of around :math:`10^{-9}` that the confidence bounds are sensitive to (see below). Under left truncation the dominance argument fails in general (moving mass changes the windows' probabilities), but with only exact and right censored observations the delayed-entry Kaplan-Meier is an NPMLE with its mass on the innermost intervals, so the iteration starts there too; that also makes it return the Kaplan-Meier where the data leave the maximum not unique (see below). EM is reliable but can be slow, especially when many observations are censored far to the right or the data are interval censored; raising ``max_iter`` is the first thing to try. Without truncation SurPyval computes the same maximum, by default (``turnbull_algorithm='auto'``; ``'EM'`` runs the EM), by Wellner and Zhan's EM-ICM [WellnerZhan1997np]_, the algorithm of R's ``Icens::EMICM`` and ``icenReg::ic_np``: each iteration follows the EM step above with an *iterative convex minorant* step, a Newton step for each cumulative mass :math:`F_j` alone made monotone by weighted isotonic regression, halved until the likelihood does not fall. It stops when the Karush-Kuhn-Tucker conditions of the maximum hold to ``tol``: the derivative :math:`D_j` of the log-likelihood in the mass of each innermost interval is at most :math:`N` (with equality where there is mass), so :math:`\max_j D_j / N - 1` is 0 at the maximum, and since the log-likelihood is concave it is within :math:`N` times that of its maximum. The EM's own stopping rule measures how far one step moves, not how far the maximum is. On 1,000 random intervals the EM stops at ``max_iter`` with a warning and needs over 23,000 iterations to meet its ``tol``, still :math:`3 \times 10^{-7}` from the maximum, where the EM-ICM reaches it in tens of iterations. It computes the NPMLE (the Kaplan-Meier option's answer); with the Nelson-Aalen or Fleming-Harrington option that estimator is applied to the NPMLE's expected ladder, as under truncation. Under truncation SurPyval also intersects each observation's support with its own truncation window (an observed failure cannot have happened where it would not have been observed) and confines the mass to pieces that at least one observation could have failed in, which keeps the iteration away from meaningless solutions.

Why a Turnbull fit need not equal the Kaplan-Meier
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Some rows say nothing about the curve: a unit still running before the first failure, or a range as wide as the window that the unit was seen through. They stay in the data and in its printed counts, and the EM runs without them, so the estimate is that of the other rows. Whether there is a best curve, and only one (``npmle``, ``maximum_exists``), is said of all rows. If the curve gives such a window no chance, though units are known to have failed in it, a warning names the units and the range. The expected ladder does not count them either.

Once the EM has produced the expected ladder :math:`(r_j, d_j)`, SurPyval lets you choose how to turn it into a survival curve with ``turnbull_estimator``: ``'Kaplan-Meier'``, ``'Nelson-Aalen'`` or ``'Fleming-Harrington'`` (the default). Under truncation the EM always iterates with the Kaplan-Meier (self-consistency) update above and the chosen estimator is applied to the converged ladder; without truncation the chosen estimator's curve is also used within the iteration, i.e. the masses :math:`p_j` of the next E-step are the drops of the chosen estimator's curve. The Nelson-Aalen and Fleming-Harrington curves never reach zero, so in that case the drops add up to less than one and a small share of the right censored items' expected failures is placed beyond the last finite value (it shows up in :math:`r` but not in the reported :math:`d`). Either way:

- Only ``turnbull_estimator='Kaplan-Meier'`` gives the NPMLE. With it, on exact, right censored and left truncated data, ``Turnbull`` agrees with ``KaplanMeier`` for both the curve and the confidence bounds, to within the EM's tolerance (around :math:`10^{-9}`): with censoring or truncation the Turnbull fit is iterated to convergence rather than computed in closed form, so it is not equal to the last digit.
- The Nelson-Aalen and Fleming-Harrington options are :math:`e^{-H}` constructions on the expected ladder. They are not trying to maximise the likelihood, and they give a (usually slightly) higher survival curve, by the ordering shown in the Fleming-Harrington section. They are offered for the same reasons those estimators are preferred elsewhere: they do not drop to zero at the last failure and they behave better in the far tail.
- Because the ladder is an *expected* one — right censored items appear as fractional failures spread over later pieces, and truncation adds ghost failures — a Turnbull fit with the Fleming-Harrington option is not in general equal to ``FlemingHarrington.fit`` on the same data either, even where the latter can be used.

For example, with values 2, 3, 3, 4, 5, 6 and entry times 0, 0, 1, 1, 2, 2 the Turnbull estimate of survival at 2 is 0.750 with the Kaplan-Meier option (identical to ``KaplanMeier``), 0.765 with Fleming-Harrington and 0.779 with Nelson-Aalen. None of these is a mistake; they are different estimators. When comparing a Turnbull fit with a Kaplan-Meier fit, compare like with like.

Uncertainty in a Turnbull estimate
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The confidence bounds from ``cb()`` for a Turnbull model use the variance formula of the chosen estimator, but the choice of *ladder* matters:

- With no truncation and only exact and right censored observations (where Turnbull reduces to the Kaplan-Meier) the variance is computed from the *observed* counts, i.e. the ordinary Greenwood ladder. The EM's expected ladder would treat redistributed censored mass as extra observed failures and give intervals that are too narrow.
- With truncation, the variance ladder also uses observed counts: exact failures count once at their time, censored items leave the risk set at their censoring time, and each item is only at risk inside its own truncation window. Ghost failures, which are needed to get the *estimate* right, are not data and are excluded. Only genuinely interval or left censored items, whose failure time is unknown, are spread over their possible pieces.
- With interval or left censoring and no truncation the same observed counts are used, every item being at risk from the start: one still running leaves the risk set at its censoring time, and only the interval and left censored items are spread over their possible pieces, as though that were where they failed. This ignores the uncertainty in where those failures were, so the bounds are an approximation.

With interval or left censored items, and whenever you want calibrated intervals for a Turnbull estimate, use ``cb(method='bootstrap')``. The simultaneous bands of ``band()`` rest on the Kaplan-Meier process's limit, for exact and right-censored data: on a Turnbull estimate whose data have interval- or left-censored units they are refused, as there the NPMLE converges at :math:`n^{1/3}` to a non-Gaussian limit (Groeneboom and Wellner, 1992), and so they are with right truncation (``tr``), where the Turnbull estimate is not the Kaplan-Meier; the refusal points to the pointwise ``cb()``. On exact and right-censored data, left truncated or not, the Turnbull estimate with ``turnbull_estimator='Kaplan-Meier'`` is the Kaplan-Meier estimate, and its bands are kept; ``to_dict`` stores the counts, so a restored model does the same.

The variance at each value uses the same pieces as the estimate there: the expected failures in a piece :math:`(x_k, x_{k+1}]` enter both at :math:`x_{k+1}`, where the estimate drops, so where the estimate is still 1 the bounds are :math:`[1, 1]`. Expected counts that are equal, or zero, up to rounding error are treated as exactly so: at a last value where every item still at risk fails the variance is undefined, just as for exact data. One sensitivity remains. The width of the log(-log) interval on its own scale is roughly :math:`1/\sqrt{D}` for :math:`D` expected failures so far, so where the ladder holds only a tiny fraction of a failure the bounds are :math:`[0, 1]` even though the estimate is 1 to eight decimal places. That happens where the EM leaves a small residue of mass on a piece the NPMLE gives none, which it can with the Nelson-Aalen and Fleming-Harrington options or under truncation (the Kaplan-Meier option without truncation avoids it, as described above). ``bound_type='plain'`` or ``cb(method='bootstrap')`` avoid it too.

What the data cannot tell you: non-identifiability
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The NPMLE is a delicate object, and it is worth being clear about what it does *not* determine.

**Mass inside an interval.** The likelihood only depends on how much mass lies in each piece, not on where within the piece it lies. Within a piece where the estimate drops, every curve between the value at the left end and the value at the right end fits the data equally well. SurPyval's step function places each piece's drop at the piece's right end, which is a convention, not an estimate. The fitted model keeps both ends of that range: ``R_upper[k]`` is the estimate at ``x[k]`` (before the drop in the piece :math:`(x_k, x_{k+1}]`, and the same as ``R[k]``) and ``R_lower[k]`` the estimate at ``x[k+1]`` (after it), so every curve lying between them fits equally well. Evaluate Turnbull curves and bounds at piece boundaries (``model.bounds``, which also includes :math:`\pm\infty` and any truncation times) when precision matters.

**Mass outside the observation windows.** With truncation the estimate is conditional: with left truncation it describes survival *given survival to the earliest entry time*; with right truncation it describes the distribution *given failure before the latest truncation time*. There is no information below the smallest left truncation time or above the largest right truncation time, and in effect the estimate assumes that the first value, if left truncated, had a 100% chance of observation, and likewise for the last value if right truncated. Only a parametric model, by assuming a shape, can extrapolate into those regions.

**A likelihood with no maximum.** Under truncation each observation's likelihood is a ratio, the mass of the pieces it could have failed in (its *support*) over the mass of its truncation *window*. The supremum of such a product can lie where some windows carry no mass at all, a limit the parameter space does not contain: the NPMLE then *does not exist*, the EM climbs towards the boundary without settling, and raising ``max_iter`` does not help. ``Turnbull.fit`` refuses such data before the EM runs. Or the likelihood can be flat in some direction, so the maximum exists but is *not unique*. Which applies is a property of the data, not of the fit; the answer is ``model.npmle``, one of ``"exists"``, ``"not unique"`` or ``"undetermined"``.

The criterion (derived in full in ``surpyval/univariate/nonparametric/_turnbull_npmle.py``) comes from three results:

- *Existence.* Call a set of pieces *closed* if every observation whose window meets it has a support that meets it. If every non-empty closed set meets every window, the maximum is attained (compactness). The condition is checked exactly in :math:`O((N + M)\log M)`. It is a sample counterpart of Woodroofe's condition that every time carrying mass be observable with positive probability [Woodroofe1985np]_.
- *Exact observations.* When every support is a single point this condition is the strong connectivity of the graph of Vardi and Wang [Vardi1985np]_ [Wang1991np]_, with an edge from :math:`a` to :math:`b` when an observation observable at :math:`a` failed at :math:`b`. As they showed, if the windows fall into groups that do not overlap, each strongly connected, the NPMLE exists but is not unique (nothing links the groups' total masses); if a group is connected but not strongly connected, it does not exist.
- *One-sided truncation, any censoring.* With left truncation only, the likelihood is a polynomial in the discrete hazards, which always has a maximiser; the NPMLE exists unless every maximiser has a hazard of one before the last entry, where the survival would be zero before someone is observed. That can happen only at a *gap*: a time :math:`t`, before the last entry, such that nobody who had entered by :math:`t` is known to have survived past it. If some support containing the gap ends before the last support starts, raising the hazard at the gap always raises the likelihood and the NPMLE **does not exist**; otherwise the likelihood does not depend on the gap's hazard at all and the NPMLE exists but is **not unique**. With no gap it **exists**. Right truncation alone is the mirror image.

The first case of the last result is the collapse seen with left censoring and staggered entry: a left censored observation whose support reaches below the other observations' entry times, where their conditional likelihoods cannot see it. It also covers the delayed-entry Kaplan-Meier that falls to zero when every item at risk fails before the next item enters. The second needs a censored observation whose support runs across the gap: a left or interval censored one, or an item right censored before the next item enters (one item entering at 0 and censored at 1, another entering at 5 and failing at 6: nothing in the data says how much probability lies in :math:`(1, 5]`). With exact and right censored observations only, SurPyval returns the delayed-entry Kaplan-Meier, the maximiser that puts none there. Entering every unit at a common time removes both.

With windows truncated on both sides *and* censored observations none of these arguments applies in full, and existence can depend on the counts, not just on which observation could have failed where. SurPyval reports ``"exists"`` when the first condition holds, ``"does not exist"`` when it finds a piece whose mass always raises the likelihood, looks again without the observations and pieces that decide nothing, and otherwise says ``"undetermined"``, with a warning. For interval censored data with left truncation, Hudgens [Hudgens2005np]_ gives a necessary and sufficient condition for existence; the one-sided result above was derived and checked numerically on its own, not transcribed from that paper.

SurPyval refuses the data when the verdict is ``"does not exist"``, and warns when it is ``"not unique"`` or ``"undetermined"``. On 240 simulated samples of 30 left truncated observations with every kind of censoring, the verdict agreed with what the EM does every time: all 63 with ``"does not exist"`` drifted to the boundary (the smallest window mass shrinking tenfold or more between 1,000 and 10,000 iterations), the one ``"not unique"`` sample settled in different places from different starts with the same likelihood, and the 176 with ``"exists"`` did not drift. The share of the fitted mass on pieces that some observation gains from and none pays for, still reported as ``exploitable_mass``, ranged from 0.11 to 0.99 on the samples whose NPMLE does not exist, which is why it no longer decides the warning.

**A curve that is fixed only in part.** The conditions above do not see every free direction. Truncated data can have a ridge of maxima with the same likelihood; two of those 176 samples did. Three units are enough for one: one found failed at 2, one last seen running at 1, and one first watched at 1 and still running at 2. They say that half the units outlive 2, and nothing of the survival at 1 but that it is a half or more. (:doc:`Theorem 26 <proofs/nonparametric>` is the exact condition for a single best answer with late entry.) The likelihood depends on the curve only through a few products of its steps, and where other steps give the same products the curve is free. SurPyval looks for such steps at the maximum and then says ``"not unique"``, with the times at which the survival is free (Theorem 43 on that page, which Lean has not checked). With windows truncated on both sides and censored units it can stay open, and ``npmle`` is ``"undetermined"``. Without truncation there is none: the masses of the innermost intervals are the same at every maximum (on uniqueness see also [GentlemanGeyer1994np]_).

**How much is left open?** ``Turnbull.fit(..., solve=True)`` works out, at each age, the lowest and the highest survival among all the curves that are the most likely. In this example 55 units were watched from 0, and 50 of them had failed by 12.5. Of 82 watched from 4 on, 12 had failed by 6.5; and of 68 watched from 7.5 on, 12 had failed by 8.5:

.. code-block:: python

    import surpyval as surv

    model = surv.Turnbull.fit(
        x=[12.5, 12.5, [4, 6.5], 6.5, [7.5, 8.5], 8.5],
        c=[-1, 1, 2, 1, 2, 1],
        n=[50, 5, 12, 70, 12, 56],
        tl=[0, 0, 4, 4, 7.5, 7.5],
        solve=True,
    )
    print(model.solution.range()[["lower", "upper"]].round(4))

.. code-block:: text

           lower   upper
    age
    4.0   0.1293  1.0000
    6.5   0.1104  0.8537
    7.5   0.1104  0.8537
    8.5   0.0909  0.7030
    12.5  0.0909  0.0909

The survival at 12.5 is settled: 5 of 55. At 4 it can be anything from 0.13 to 1, because nobody looked at the first 55 units between 0 and 12.5. ``model.sf_range(x)`` gives the two ends at any ages. Some points to read it by:

- It is not a confidence interval. It says what *this* sample leaves open, and a confidence interval how far the estimate could be from the truth by the luck of the sample.
- It is the range of the curves that maximise the likelihood, those of ``turnbull_estimator="Kaplan-Meier"``. The default, Fleming-Harrington, is worked out from one of these and lies a little above it, so the model's own curve can be a little outside.
- Failures in an interval are counted at its end, as everywhere in the package.
- Where nobody was watched across some age, as between two groups of units with nothing in common, nothing says how many fail before it, and the range can be 0 to 1. An end that the best curves come near to and none reaches is marked in ``lower_reached`` and ``upper_reached``.
- For units truncated on both sides, some of them censored, only some of the best curves are known, and the option is refused.

:doc:`Theorems 44 to 46 <proofs/nonparametric>` have the argument, which Lean has not checked.

**Is the estimate the maximum?** ``model.maximum`` says what is known of the estimate among *all* distributions. ``"verified"`` is proven: no distribution has a log-likelihood more than ``model.maximum_gap`` (at most :math:`10^{-6}`) above the estimate's.

- A Kaplan-Meier estimate is the maximum by its formula, with or without late entry: at each failure time the share :math:`d / r` is the best chance of failing there, and it puts nothing in between. The exception is an estimate that reaches 0 before a later unit enters. Then there is no most likely distribution (``"no finite maximum"``), and the fit warns; the curve is the usual one, and can be used before it reaches 0.
- The Nelson-Aalen and Fleming-Harrington curves are not chosen to maximise the likelihood, so for them it is ``"not applicable"``. The same goes for a Turnbull estimate with either option, and the default is Fleming-Harrington.
- A Turnbull estimate with ``turnbull_estimator='Kaplan-Meier'`` is proven at the fit without truncation, with truncation on one side and any censoring, and with exact observations and any truncation. In each the likelihood is concave in the right coordinates (the masses, the steps of the cumulative hazard, or the logs of the masses), so there is one height and no second peak. An EM that stops short is taken on to the maximum.
- Censored observations truncated on *both* sides can have two peaks. There the estimate is ``"not proven"``: it is a peak, and a higher one may exist. Some such data can be simplified to one of the proven kinds, and are. With a few different windows (a study of two or three cohorts, say) ``model.maximum_check()``, described below, can tell.

**Two peaks: how to get the better curve.** The search for a Turnbull estimate climbs from equal probabilities to the peak it meets, and with censored units truncated on both sides that can be the lower of two. The fit does not go on to the higher one. ``model.maximum_check()`` looks for it. In seconds, mostly, it proves the estimate, or finds a better curve: its ``status`` is then ``"beaten"``, ``by`` is how much higher the log-likelihood is, and ``params`` is the better survival at the times ``model.x``. The model itself is not changed. Here 6 units failed in :math:`(3, 4]` and 7 in :math:`(2, 4]`, all seen only if they failed in :math:`(1, 4]`; 4 failed in :math:`(1, 3]`; and 2 in :math:`(0, 2]`, seen only if they failed in :math:`(0, 3]`:

.. code-block:: python

    import numpy as np
    import surpyval as surv

    inf = np.inf
    model = surv.Turnbull.fit(
        xl=[3, 2, 1, 0], xr=[4, 4, 3, 2], c=[2, 2, 2, 2], n=[6, 7, 4, 2],
        tl=[1, 1, -inf, -inf], tr=[4, 4, inf, 3],
        turnbull_estimator="Kaplan-Meier",
    )
    check = model.maximum_check()
    print(model.x, model.R.round(3))
    print(check.status, round(check.by, 3), check.params.round(3))

.. code-block:: text

    [0. 1. 2. 3. 4.] [1.   0.75 0.75 0.5  0.  ]
    beaten 0.098 [1.    1.    0.778 0.75  0.   ]

The better curve has no failures before 1 and hardly any between 2 and 3. With more than six different windows, as where each unit has its own, the check cannot tell and says ``"not known"``.

The theorems, with their proofs, are in :doc:`proofs/nonparametric`.

.. jupyter-execute::

    from surpyval import KaplanMeier, Turnbull

    mle = Turnbull.fit(
        xl=[1, 2, 3, 1, 9], xr=[5, 3, 6, 8, 10],
        turnbull_estimator='Kaplan-Meier',
    )
    print(mle.maximum, mle.maximum_gap < 1e-6)
    print(KaplanMeier.fit([2, 3, 3, 4], c=[0, 1, 0, 0]).maximum)

**A collapsed estimate.** If the iteration produces a non-finite update, or (under truncation) the survival estimate collapses to essentially zero across the region the data can identify, SurPyval warns and sets ``degenerate = True`` on the model. The fitted model also records ``converged`` and ``iters``. Treat any Turnbull estimate for which a warning was raised with suspicion: it is telling you that the data do not pin down a unique curve.

When to use it
^^^^^^^^^^^^^^

The Turnbull estimator is the only non-parametric method that can handle left censoring, interval censoring, and right truncation (and arbitrary combinations of censoring and truncation). Left truncation / delayed entry on its own is handled by the Kaplan-Meier, Nelson-Aalen and Fleming-Harrington estimators too, via the ``tl`` keyword; it is only the left/interval censoring and right truncation that require Turnbull. Turnbull must therefore be used to supply the plotting positions in the parametric package whenever such data is present. For data the simpler estimators can handle, prefer them: they are exact rather than iterative, and their confidence bounds rest on firmer ground.

On Surpyval's recommended estimator
-----------------------------------

The Fleming-Harrington estimator is the recommended choice, and the default
wherever surpyval has to choose for you: it gives the plotting positions of a
parametric probability plot (``how="MPP"`` and ``plot()``), and it is the
estimator applied to a Turnbull ladder. (Until v0.37 the plotting positions
were the Nelson-Aalen's; ``heuristic="Nelson-Aalen"`` still gives them.) For a
completely observed data set it never assigns probability 1 to the largest
value, and so plots cleanly on a transformed axis. And it does not depend on
how ties are pulled apart: move the failures tied at one time a little apart,
in any order, and the Nelson-Aalen estimate of the new data adds up to the
Fleming-Harrington estimate of the old. It is the only estimator of its kind
that does so and is the Nelson-Aalen without ties (Theorems 36 and 39 of
:doc:`proofs/nonparametric`). So it performs well where the Kaplan-Meier and
the Nelson-Aalen behave poorly.

The Kaplan-Meier, since its estimate of the probability of failure reaches 1 at the last failure of a completely observed sample, results in cases where it overstates the probability of failure in the tail: having seen every one of a finite sample fail says little about whether the population could last longer. (A related but distinct warning applies to competing risks: one minus a Kaplan-Meier that treats failures from other causes as censored overstates the probability of failing from the cause of interest, and the Nelson-Aalen construction has the same problem. Use the cumulative incidence methods described in :doc:`Competing Risks Analysis` there.) As an example, a comparison between a Nelson-Aalen and Kaplan-Meier estimate over time (I have plotted the Fleming-Harrington estimate for later discussion):

.. image:: images/km_na_high_comparison.png
    :align: center

On the contrary, the Nelson-Aalen estimate performs poorly with lots of ties. With many failures tied at one time, the factor :math:`e^{-d/r}` is much larger than :math:`1 - d/r`, so the Nelson-Aalen estimator understates the probability of failure (overstates survival) at the lower failure times. This is in contrast to the Kaplan-Meier estimator which does well with lots of tied values. For example:

.. image:: images/km_na_low_comparison.png
    :align: center

The Fleming-Harrington, plotted in red in the above two charts, optimises between these two estimators. The Fleming-Harrington estimate approaches the Nelson-Aalen under the conditions of where the Nelson-Aalen estimate performs well and the Kaplan-Meier does poorly. Fleming-Harrington also does well where the Nelson-Aalen estimate does poorly but the Kaplan-Meier does well. Both follow from its construction: without ties it *is* the Nelson-Aalen, and with ties its tie-splitting ladder brings it close to the Kaplan-Meier. Although the two examples provided are in the extreme, it is worth reaching for the Fleming-Harrington as a general-purpose non-parametric estimator since it is more flexible; it is for this reason that surpyval recommends it. This is not to say not to use KM or NA, but only when you are sure you are making the correct assumptions about what you are doing! In particular, reach for the Kaplan-Meier when you need the maximum likelihood estimate itself, or results that match other software's product-limit output, and remember that for large samples with few ties the three are practically indistinguishable.

Plotting positions
^^^^^^^^^^^^^^^^^^

Probability plotting, the traditional way to check and fit a distribution by eye (see :doc:`Parametric Estimation`), needs an estimate of :math:`F` at each observation. Any of the estimators above can supply one, but there is a long tradition of simpler rank-based formulas, called *plotting positions* or *heuristics*. For the :math:`i`-th smallest of :math:`N` values they have the form

.. math::

   \hat{F}_i = \frac{i - A}{N + B}

for constants :math:`A` and :math:`B`. The idea is that, whatever the true distribution, :math:`F(X_{(i)})` for the :math:`i`-th smallest value :math:`X_{(i)}` is distributed like the :math:`i`-th smallest of :math:`N` uniform values, a Beta(:math:`i, N-i+1`) variable. Its mean is :math:`i/(N+1)` (``'Mean'``), its mode :math:`(i-1)/(N-1)` (``'Modal'``), and its median, the *exact median rank*, has no closed form but is computed directly by ``'Exact'`` (also ``'Exact median'``): the inverse of the regularised incomplete beta function at 0.5. Benard's :math:`(i-0.3)/(N+0.4)` (``'Median'`` or ``'Benard'``) approximates it to within a few tenths of a percent, and Filliben's heuristic below is another approximation to it. Blom's constants instead make :math:`\Phi^{-1}(\hat{F}_i)` approximate the expected order statistics of a normal sample, and the rest are traditional compromises between these. Most of them keep :math:`\hat{F}` strictly between 0 and 1, which a transformed probability axis needs; the plain ``ECDF``, ``None``, ``Modal`` and ``DPW`` choices do not. Those available in ``surpyval.univariate.nonparametric.plotting_positions`` are:

================  =======  =======
Heuristic         A        B
================  =======  =======
Blom              0.375    0.25
Median            0.3      0.4
ECDF              0        0
ECDF_Adj          0        1
Modal             1        -1
Midpoint          0.5      0
Mean / Weibull    0        1
Benard            0.3      0.4
Beard             0.31     0.38
Hazen             0.5      0
Gringorten        0.44     0.12
Larsen            0.567    -0.134
Tukey             1/3      1/3
DPW               1        0
None              0        0
================  =======  =======

The names are the strings to pass as ``heuristic`` (``'Mean'`` and ``'Weibull'`` are the same formula, as are ``'Median'`` and ``'Benard'``). ``'Exact'`` is not of this form: it is the median of each Beta(:math:`i, N-i+1`) itself, ``scipy.special.betaincinv(i, N - i + 1, 0.5)``, which is what WeibullR's ``getPPP`` (``ppos = "beta"``) and its rank regressions use; SurPyval's ``'Exact'`` reproduces them to ten significant figures.

The Filliben heuristic [Filliben1975np]_ uses :math:`A = 0.3175, B = 0.365` for the interior values and :math:`1 - 0.5^{1/N}` and :math:`0.5^{1/N}` for the smallest and largest (those two are the exact medians). With right censored data the ranks :math:`i` of the failures (for every rank heuristic, ``'Exact'`` included) are replaced by adjusted (mean order number) ranks: each failure's rank is the previous adjusted rank plus :math:`(N + 1 - \text{previous rank}) / (1 + \text{number of items at or beyond the current position})`, which shares the "missing" ranks of censored items among the later failures, much as the Kaplan-Meier redistributes their mass. Filliben's end-point values go only to a failure whose adjusted rank is exactly 1 or :math:`N`. A first failure with censored items before it, or a last failure in a sample with any censored item, has an adjusted rank strictly between the two and takes the interior formula. The rank-based heuristics cannot handle truncation; the ``'Kaplan-Meier'``, ``'Nelson-Aalen'`` and ``'Fleming-Harrington'`` options handle left truncation; and left censoring, interval censoring or right truncation require ``'Turnbull'``.

Comparing two groups: the log-rank test
---------------------------------------

Having estimated a survival curve for each of several groups, the natural next question is whether the groups genuinely *differ*, or whether the separation between the curves is just sampling noise. The **log-rank test** answers this. At every distinct event time it compares the number of failures observed in each group with the number *expected* if all groups shared one common survival curve, where the expected count in a group is the total number of failures at that time apportioned by the group's share of the risk set. Summing the observed-minus-expected differences over all event times, and dividing by their variance, gives a statistic that is :math:`\chi^2` distributed with :math:`k - 1` degrees of freedom for :math:`k` groups (counting, as R's ``survdiff`` does, only groups with a positive expected number of failures; a group never at risk at a failure time carries no information). A small :math:`p`-value is evidence the groups differ.

Concretely, at event time :math:`t` let :math:`r_{gt}` and :math:`d_{gt}` be the number at risk and the number of failures in group :math:`g`, and :math:`r_t` and :math:`d_t` the pooled totals. Under the null hypothesis the failures at :math:`t` are shared out like a draw without replacement from the risk set, so the expected count in group :math:`g` is :math:`E_{gt} = d_t r_{gt}/r_t` with hypergeometric variance :math:`d_t \frac{r_t - d_t}{r_t - 1} \frac{r_{gt}}{r_t}\left(1 - \frac{r_{gt}}{r_t}\right)`. The test statistic is built from :math:`\sum_t w_t (d_{gt} - E_{gt})` and the corresponding (weighted) covariance, with one group dropped because the differences sum to zero. The test uses exact and right censored data.

The plain log-rank weights every event time equally (:math:`w_t = 1`), which makes it most sensitive to *proportional* differences in hazard. Weighted variants change that emphasis: the **Gehan-Breslow** (:math:`w_t = r_t`) and **Tarone-Ware** (:math:`w_t = \sqrt{r_t}`) weights, and the **Fleming-Harrington** family :math:`w_t = \hat{S}(t-)^{\rho}(1 - \hat{S}(t-))^{\gamma}` (with :math:`\hat{S}` the pooled Kaplan-Meier just before :math:`t`), up-weight early or late times so the test is more sensitive to differences concentrated there. Because the risk set is largest at the start, the Gehan-Breslow and Tarone-Ware weights emphasise early differences (Gehan more strongly), but they also depend on the censoring pattern, which the Fleming-Harrington weights do not. In the Fleming-Harrington family :math:`\rho > 0, \gamma = 0` emphasises early differences (:math:`\rho = 1` is close to the Peto-Peto test), :math:`\rho = 0, \gamma > 0` late ones, and :math:`\rho = \gamma = 0` is the plain log-rank. Choose the weighting *before* looking at the data: trying several and reporting the smallest :math:`p`-value inflates the false-positive rate. See [KleinMoeschberger2003np]_ (chapter 7). (These Fleming-Harrington *weights* are a different thing from the Fleming-Harrington *estimator* above; the same two authors are behind both.)

When a *nuisance* factor (a site, a batch) also affects survival, comparing groups while ignoring it can be misleading if the groups are unevenly distributed across its levels. The **stratified log-rank** accumulates the observed-minus-expected numerators and their variances *within* each stratum before forming the statistic, so groups are only ever compared against others in the same stratum — the same logic as stratification in a Cox model, applied to the two-sample test. The degrees of freedom are still :math:`k - 1`, and with Fleming-Harrington weights the pooled Kaplan-Meier behind the weights is computed within each stratum.

With sampling or propensity weights (``w=``) the numbers at risk and of failures are weighted, and the hypergeometric variance no longer applies: it would treat a weight of 2.5 as 2.5 units seen. The weighted test uses the design-based variance instead, the sum over the units of the squares of their weighted contributions to the numerator (each unit's score residual), which is the robust score test of a Cox model of the groups (see :doc:`Weighted Data`).

Restricted mean survival time
-----------------------------

A hazard ratio (from a log-rank test or a Cox model) only has a clean interpretation when the proportional-hazards assumption holds. When it does not — curves that cross, an effect that reverses over time — the **restricted mean survival time** (RMST) is an assumption-light summary. It is the area under the survival curve up to a horizon :math:`\tau`,

.. math::

    \text{RMST}(\tau) = \int_0^{\tau} S(t)\, dt,

which is exactly the average event-free time over the first :math:`\tau` units and is always well defined. For a non-parametric estimate the integral is a sum of rectangles under the step function. Its variance is

.. math::

    \widehat{Var}\left(\widehat{\text{RMST}}(\tau)\right) = \sum_{i: x_i \leq \tau} A_i^2 \, v_i

where :math:`A_i` is the area under the estimated curve from :math:`x_i` to :math:`\tau` and :math:`v_i` is the increment at :math:`x_i` of the estimator's variance of :math:`\hat{H}` (Greenwood's increment :math:`d_i / (r_i(r_i - d_i))` for the Kaplan-Meier, the corresponding increments for the Nelson-Aalen and Fleming-Harrington). For the Kaplan-Meier this is the standard estimator (see [KleinMoeschberger2003np]_, section 4.5); using the other estimators' increments is the natural analogue. A Turnbull model uses the increments of its variance ladder, so with left or interval censoring the standard error inherits the approximation described in `Uncertainty in a Turnbull estimate`_. Intuitively, uncertainty in the hazard at :math:`x_i` moves the whole curve after :math:`x_i`, and hence the area :math:`A_i`. Comparing two groups by the **difference** in their RMST gives an effect measured in the natural units of time, with the variance of the difference being the sum of the two (independent) variances, and needs no assumption about the shape of, or relationship between, the two hazards. SurPyval's intervals are the plain normal ones, :math:`\widehat{\text{RMST}} \pm z\,\widehat{SE}`, and the :math:`p`-value for the difference is the two-sided :math:`z`-test of a zero difference. The choice of :math:`\tau` matters: it should be a time of practical interest at which both curves are still supported by data.

For worked examples — fitting the Kaplan-Meier, Nelson-Aalen, Fleming-Harrington and Turnbull estimators, confidence bounds and bands, Turnbull diagnostics, plotting positions and success-run testing, and comparing groups with the log-rank test and RMST difference — see the :doc:`Non-Parametric SurPyval Modelling` page.

References
----------

.. [KM] Kaplan, E. L., & Meier, P. (1958). Nonparametric estimation from incomplete observations. Journal of the American statistical association, 53(282), 457-481.

.. [NA] Nelson, Wayne (1969). Hazard plotting for incomplete failure data. Journal of Quality Technology, 1(1), 27-52.

.. [FH] Fleming, Thomas R and Harrington, David P (1984). Nonparametric estimation of the survival distribution in censored data. Communications in Statistics-Theory and Methods, 13(20), 2469-2486.

.. [TB] Turnbull, Bruce W (1976). The empirical distribution function with arbitrarily grouped, censored and truncated data. Journal of the Royal Statistical Society: Series B (Methodological), 38(3), 290-295.

.. [Greenwood1926np] Greenwood, M. (1926). The natural duration of cancer. Reports on Public Health and Medical Subjects, 33, 1-26. London: His Majesty's Stationery Office.

.. [Aalen1978np] Aalen, O. (1978). Nonparametric inference for a family of counting processes. The Annals of Statistics, 6(4), 701-726.

.. [Klein1991np] Klein, J. P. (1991). Small sample moments of some estimators of the variance of the Kaplan-Meier and Nelson-Aalen estimators. Scandinavian Journal of Statistics, 18(4), 333-340.

.. [Efron1967np] Efron, B. (1967). The two sample problem with censored data. Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability, 4, 831-853.

.. [HallWellner1980np] Hall, W. J., & Wellner, J. A. (1980). Confidence bands for a survival curve from censored data. Biometrika, 67(1), 133-143.

.. [Akritas1986np] Akritas, M. G. (1986). Bootstrapping the Kaplan-Meier estimator. Journal of the American Statistical Association, 81(396), 1032-1038.

.. [Nair1984np] Nair, V. N. (1984). Confidence bands for survival functions with censored data: a comparative study. Technometrics, 26(3), 265-275.

.. [WellnerZhan1997np] Wellner, J. A. and Zhan, Y. (1997). A hybrid algorithm for computation of the nonparametric maximum likelihood estimator from censored data. Journal of the American Statistical Association, 92(439), 945-959.
.. [BorganLiestol1990np] Borgan, Ø. and Liestøl, K. (1990). A note on confidence intervals and bands for the survival function based on transformations. Scandinavian Journal of Statistics, 17(1), 35-41.

.. [BrookmeyerCrowley1982np] Brookmeyer, R., & Crowley, J. (1982). A confidence interval for the median survival time. Biometrics, 38(1), 29-41.

.. [KleinMoeschberger2003np] Klein, J. P., & Moeschberger, M. L. (2003). Survival Analysis: Techniques for Censored and Truncated Data (2nd ed.). Springer.

.. [Filliben1975np] Filliben, J. J. (1975). The probability plot correlation coefficient test for normality. Technometrics, 17(1), 111-117.

.. [Vardi1985np] Vardi, Y. (1985). Empirical distributions in selection bias models. The Annals of Statistics, 13(1), 178-203.

.. [Wang1991np] Wang, M.-C. (1991). Nonparametric estimation from cross-sectional survival data. Journal of the American Statistical Association, 86(413), 130-143.

.. [Woodroofe1985np] Woodroofe, M. (1985). Estimating a distribution function with truncated data. The Annals of Statistics, 13(1), 163-177.

.. [Hudgens2005np] Hudgens, M. G. (2005). On nonparametric maximum likelihood estimation with interval censoring and left truncation. Journal of the Royal Statistical Society: Series B, 67(4), 573-587.

.. [GentlemanGeyer1994np] Gentleman, R., & Geyer, C. J. (1994). Maximum likelihood for interval censored data: consistency and computation. Biometrika, 81(3), 618-623.
