
Parametric Estimation
=====================

Parametric modelling is the process of estimating the parameters of a particular distribution from a set of data. This is distinct from non-parametric modelling where we make no assumptions about the shape of the distribution. In parametric modelling we make some assumptions, explicit or implied, about the shape of the data that we have.

For this segment I will use the Weibull distribution as the example distribution. The Weibull distribution is a very useful distribution for one interesting reason. It is the distribution for the 'weakest link.' As the normal distribution is the limiting distribution of averages, the Weibull distribution is the limiting distribution for minimums. What does that mean? If we have a large number of sets of samples, the averages of these sets will be (approximately) normally distributed, whatever distribution with a finite variance the samples came from. If the samples come from something bounded below -- a strength or a lifetime can never be negative -- the minimums of these sets of samples will be (approximately) Weibull distributed. (Minimums of quantities with no lower bound, such as normally distributed ones, tend instead to the Gumbel distribution, which is also available in SurPyval as ``Gumbel``; its mirror image, the limit for *maximums*, is ``GumbelLEV``.) This is analogous to a chain. It is common wisdom that a chain is only as strong as its weakest link. The Weibull distribution enables us to model the strength of a chain based on the strength of the links.

The Weibull distribution can then be used in scenarios where we assume that the shape of the distribution will be due to a weakest link effect. This assumption holds in many scenarios, the strength of materials, the fielded life of equipment, the lifetime of animals, the time until another recession, or the time until germination of seeds. This example makes clear the assumption that we can make when using the Weibull distribution. Other distributions have differing processes that can result in their generation. If we know and understand these processes we can check them against the scenario we are analysing and choose a distribution from them. For example, a lognormal distribution can arise due to the combined effect of the product of random variables so in petroleum engineering the total recoverable oil is a product of the height, width, depth, features of the rock and an infinitude of other variables of the field. Therefore fields can be lognormally distributed. Similar considerations can be applied for many other types of distributions. Finally, If we don't know, or mind, what distribution we have, we can simply find the best fit amongst a set of distributions.

This page explains *how* the parameters are found. The companion page,
:doc:`Parametric SurPyval Modelling`, shows the code for every capability
described here and tabulates the distributions SurPyval provides, and the
API reference for each distribution is listed in :doc:`surpyval.parametric`.

.. rubric:: What a parametric model is

A parametric distribution is a family of curves indexed by a parameter
vector :math:`\theta`. For the Weibull, :math:`\theta = (\alpha, \beta)`: the
scale :math:`\alpha` stretches the curve along the time axis and the shape
:math:`\beta` bends it. Once :math:`\theta` is known, every quantity we care
about in survival analysis is known too, because they are all tied together:

- the CDF, or failure function, :math:`F(x) = P(X \leq x)` (``ff``);
- the survival, or reliability, function :math:`R(x) = 1 - F(x)` (``sf``);
- the density :math:`f(x) = \frac{d}{dx}F(x)` (``df``);
- the hazard rate :math:`h(x) = f(x) / R(x)` (``hf``), the instantaneous
  rate of failure among the units still surviving; and
- the cumulative hazard :math:`H(x) = \int_{0}^{x} h(u)\,du = -\ln R(x)`
  (``Hf``).

Any one of these determines all of the others. That is why, as the
:doc:`Parametric SurPyval Modelling` notes show, a completely new
distribution can be created from nothing more than its cumulative hazard
function. *Estimation* is the reverse problem: given data, which
:math:`\theta` should we believe?

.. rubric:: The data

Throughout, the data are written the way SurPyval stores them (see
:doc:`Types of Data` and :doc:`Conventions`). Observation :math:`i` has a
value :math:`x_{i}`, a censoring flag :math:`c_{i}`, a count :math:`n_{i}` of
how many units share that row, and a truncation window
:math:`(t_{l_{i}}, t_{r_{i}}]` inside which it had to fall to be recorded at
all. The censoring flag is

- :math:`c_{i} = 0`: observed exactly, the event happened at :math:`x_{i}`;
- :math:`c_{i} = 1`: right censored, the event happened *after* :math:`x_{i}`;
- :math:`c_{i} = -1`: left censored, the event happened at or *before*
  :math:`x_{i}`;
- :math:`c_{i} = 2`: interval censored, the event happened inside
  :math:`(x_{l_{i}}, x_{r_{i}}]`.

An untruncated observation has :math:`t_{l} = -\infty` and
:math:`t_{r} = \infty`. The total number of units is
:math:`N = \sum_{i} n_{i}`.

.. rubric:: The estimation methods

SurPyval offers users several methods for estimating parameters, these are:

- Method of Moments (MOM)
- Method of Probability Plotting (MPP)
- Mean Square Error (MSE)
- Maximum Likelihood Estimation (MLE)
- Maximum Product of Spacings (MPS)

There are other methods that can be used, e.g. L-moments or generalised method of moments. These are interesting, and may be added in future, but for now surpyval offers the above estimation methods. Surpyval is unusual in letting you choose the estimation technique; most other survival analysis packages fix the method for you. The advantage of this flexibility will become apparent. The method is chosen with the ``how`` argument of ``fit`` (``how='MLE'`` is the default).

Each method answers the question "which :math:`\theta` fits best?" with a
different definition of *best*, and so each accepts a different range of
data. The table below is a map of what the following sections explain; the
reasons for every entry are given there.

.. list-table:: What each method optimises and what it accepts
   :header-rows: 1
   :widths: 8 24 18 20 15 15

   * - ``how``
     - Chooses :math:`\theta` to...
     - Censoring
     - Truncation
     - Extras
     - Not available for
   * - MOM
     - match the sample moments
     - none
     - any, per observation
     - offset, ``fixed``
     - GeneralizedF
   * - MPP
     - fit a straight line on a probability plot
     - right with any heuristic; left and interval with ``'Turnbull'``
     - left with ``'Nelson-Aalen'``, ``'Kaplan-Meier'``,
       ``'Fleming-Harrington'`` or ``'Turnbull'``; right with ``'Turnbull'``
     - offset (no ``fixed``)
     - Gamma, GeneralizedGamma, GeneralizedF, ExpoWeibull, Gompertz,
       BirnbaumSaunders, InverseGaussian, Beta, Beta4, the discrete
       distributions, custom distributions
   * - MSE
     - minimise squared distance to the non-parametric CDF
     - right, left and interval
     - any, per observation, where it settles the non-parametric CDF
     - offset, ``fixed``
     -
   * - MLE
     - maximise the likelihood
     - all
     - any, per observation
     - offset, ``fixed``, ``lfp``, ``zi``, Wald and likelihood-ratio bounds
     - bounds of a Uniform with censored values
   * - MPS
     - maximise the geometric mean of the CDF spacings
     - all (with no exact failure it is the likelihood)
     - any, per observation
     - offset, ``fixed``
     - the discrete distributions

Asking a method for data, options or a distribution outside its row raises an
error rather than returning a quietly wrong answer. Whatever the method, the
fitted model has every function the distribution provides (``sf``, ``ff``,
``df``, ``hf``, ``Hf``, ``qf``, ...) and its log-likelihood and information
criteria.

As a rule of thumb: use **MLE** unless you have a reason not to. It takes
any data, it is the only method that can fit limited-failure and
zero-inflated models, and it is the only one whose fitted model carries a
parameter covariance, and so Wald and likelihood-ratio bounds (the others have
the case bootstrap, and MPP pivotal bounds). Reach for **MPS** when
a parameter sets where the support starts or ends (an offset, the Uniform's
end points) or when an MLE fit struggles. Use **MPP** when you want a quick,
visual, assumption-light fit, or a starting point. **MSE** and **MOM** are
useful cross-checks and fall-backs.

**Data that do not settle the line.** With ``heuristic="Turnbull"`` the plot goes through Turnbull's
estimate, and truncated data can have many such curves that are all the most likely (:doc:`Non-Parametric
Estimation`). Each has a line of its own, so the fit is refused. With ``solve=True`` SurPyval works out how
far these lines reach. Here 50 of 55 units watched from 0 had failed by 12.5, 12 of 82 watched from 4 had
failed by 6.5, and 12 of 68 watched from 7.5 had failed by 8.5:

.. code-block:: python

    model = surv.Weibull.fit(
        x=[12.5, 12.5, [4, 6.5], 6.5, [7.5, 8.5], 8.5],
        c=[-1, 1, 2, 1, 2, 1],
        n=[50, 5, 12, 70, 12, 56],
        tl=[0, 0, 4, 4, 7.5, 7.5],
        how="MPP", heuristic="Turnbull", solve=True,
    )
    print(model.solution.range()[["lower", "upper"]])

.. code-block:: text

                 lower      upper
    parameter
    alpha      0.03286  10.608201
    beta       0.14973        inf

These data say next to nothing about the line, and a single fit would have hidden it. The shape has no
upper limit: some of the best curves have next to no failures by 4, the log of their cumulative hazard there
falls without end, and the line gets steeper and steeper. The fit's warning says so, with the age. On other
data the range can be narrow, and the line is then as good as settled. How to read it:

- ``lower`` and ``upper`` are the ends that were found, and ``at_least`` and ``at_most`` what no line is beyond.
  They agree to about six digits unless the search ran out of its allowance of work; the true end is then
  between the two. ``lower_reached`` and ``upper_reached`` say whether some curve's line is at the end, or they
  only come near to it.
- The points are at the ages at which some best curve has failures. A curve without any at one of them counts
  as the limit of curves with fewer and fewer there.
- The line is drawn through the most likely curve itself, as with ``turnbull_estimator="Kaplan-Meier"``. The
  default, Fleming-Harrington, works another curve out from one of them. Where the data settle the curve the
  fit is the same as without ``solve=True``, and the range has no width.
- ``model.params`` are of one of the lines. It goes through the curve that would also be the most likely one if,
  at each of these ages, two more units had been watched, one that failed then and one that outlived it. (With
  right truncation: one that failed then and one that had failed before.) That rule names exactly one curve for
  any data, and the curve does not depend on where a search stopped. But it is a convention, and not something
  that the data say.
- It is for late entry or for right truncation, with ``rr="y"``, and for the families with a place and a spread, or a
  scale and a shape, on this paper. Anything else is refused with the reason. So are confidence bounds.

:doc:`Theorems 47 to 49 <proofs/nonparametric>` have the argument, which Lean has not checked. ``how="MLE"`` needs no
such curve, and is the better choice for data like these.

Method of Moments (MOM)
-----------------------

This method is the simplest (and least accurate) method to find parameters of a distribution. The intent of the Method of Moments (MOM) is to find the closest match of a distribution's moments to the moments of a sample of data. The intuition is that a distribution's moments summarise its shape -- the first is its centre, the second (about the mean) its spread, the third its skew -- so a distribution whose moments agree with the sample's should look like the sample.

For a given data set, or sample, the kth moment is defined as:

.. math::

	M_{k} = \frac{1}{n} \sum_{i=1}^{n}X_{i}^{k}

(with counts, each :math:`X_{i}^{k}` is simply repeated :math:`n_{i}` times,
so :math:`M_{k} = \frac{1}{N}\sum_{i} n_{i} x_{i}^{k}`).

If the distribution has only one parameter, like the exponential distribution, then the method of moments simply equates the sample moment to the distribution moment. For a continuous distribution the kth moment is defined as:

.. math::

	E[X^{k}] = \int_{-\infty}^{\infty}x^{k}f(x)dx

Where f(x) is the density function of that distribution. Therefore, for the exponential distribution, the moments can be computed (with some working) to be:

.. math::

	E[X^{k}] = \frac{k!}{\lambda^{k}}

Because there is only one parameter of the exponential distribution, we need to only match the first moment of the distribution (k=1) to the first moment of the sample. Therefore we get:

.. math::

	\frac{1}{n} \sum_{i=1}^{n}X_{i} = \frac{1}{\lambda}

This is to say that the method of moments solution for the parameter of the exponential is simply the inverse of the average. We can check that SurPyval agrees:

.. jupyter-execute::

    import numpy as np
    import surpyval as surv

    np.random.seed(4)
    x = surv.Exponential.random(200, 0.5)

    print("1 / mean(x)  :", 1 / x.mean())
    print("MOM estimate :", surv.Exponential.fit(x, how='MOM').params[0])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(surv.Exponential.fit(x, how='MOM').params[0],
                      1 / x.mean())

This is an easy result. When we extend to other distributions with more than one parameter, we need one equation per unknown: a distribution with :math:`k` free parameters is matched on its first :math:`k` moments, and an offset adds one more parameter and so one more moment. Such simple analytical solutions are not always available. A few distributions have them -- the Uniform, Beta, Gamma and Beta-Geometric solve their moment equations in closed form, and SurPyval uses those solutions directly when there is no offset and nothing is fixed; an offset LogNormal matches its mean, variance and skewness in closed form too -- but in general numeric optimisation is needed. SurPyval uses numeric optimisation to compute the parameters for these distributions. For a Weibull and a LogLogistic, with no offset and nothing fixed, that is not a search but one equation for the shape, solved to the last digit in a fixed number of steps whatever the data are (``model.optimizer`` is ``"direct"``).

Sometimes the mean and the standard deviation are all there is: two numbers in a
report, and no lives. ``from_moments`` makes the distribution that has them. It is a
model like that of ``from_params``, without data and so without bounds. The two
numbers do not say which family it should be, and the families that share them
differ most where it matters, in the age by which a tenth have failed:

.. jupyter-execute::

    for dist in (surv.Weibull, surv.Gamma, surv.LogNormal, surv.LogLogistic):
        given = dist.from_moments(mean=100, sd=40)
        print(f"{dist.name:12} mean {given.mean():.0f}, "
              f"sd {given.var() ** 0.5:.0f}, B10 {given.qf(0.1):.1f}")

``sd`` is the scatter of the lives, not the standard error of their mean, which is
smaller by the root of the number of units. With the lives at hand, fit them
instead. A LogNormal differs between the two: ``from_moments`` takes the mean and the
standard deviation of the lives, and ``how='MOM'`` matches those of their logs, as
the next paragraph says.

One closed form is SurPyval's own choice and worth knowing about: for the
LogNormal, ``how='MOM'`` matches the mean and variance of :math:`\ln x`, not
of :math:`x`. Those are exactly the parameters :math:`\mu` and
:math:`\sigma^{2}` of the underlying normal, so the answer is simple and
stable, but it is the same as the maximum likelihood estimate on complete data
rather than the textbook method of moments (which solves
:math:`E[X] = e^{\mu + \sigma^{2}/2}` and
:math:`\mathrm{Var}(X) = (e^{\sigma^{2}} - 1)e^{2\mu + \sigma^{2}}` for the
raw data and gives slightly different values).

That optimisation matches *central* moments — the variance, and the skew- and
kurtosis-like higher moments about the mean — rather than the raw moments
:math:`E[X^{k}]`, and scales each by the corresponding power of the standard
deviation before comparing. Concretely, writing :math:`\hat{m}_{1}` for the
sample mean, :math:`\hat{m}_{j}` (:math:`j \geq 2`) for the sample central
moments, :math:`\mu_{j}(\theta)` for the same quantities of the model and
:math:`\hat{s} = \sqrt{\hat{m}_{2}}` for the sample standard deviation, the
parameters minimise

.. math::

    \sum_{j=1}^{K} \left( \frac{\hat{m}_{j} - \mu_{j}(\theta)}{\hat{s}^{\,j}} \right)^{2},

where :math:`K` is the number of free parameters: the distribution's, plus one
for an offset, less any held with ``fixed``. Every term is dimensionless: the
first is the error in the mean measured in standard deviations, the second the
relative error in the variance, the third the error in the skewness.

The two are equivalent in exact arithmetic, since
one set is a binomial transform of the other, but they are not equally easy to
optimise. Raw moments of offset data are dominated by the offset: for data
sitting near :math:`\gamma`, every :math:`E[X^{k}]` is close to
:math:`\gamma^{k}`, so the moments grow like powers of the offset while the
differences that actually identify the shape parameters are swamped. Centring
removes that common term and the scaling puts each residual on a comparable
footing, which leaves the estimator far better conditioned on shifted data.

The moments of an offset distribution are themselves computed exactly. If
:math:`X = \gamma + Y`, the binomial theorem gives

.. math::

    E[X^{n}] = \sum_{k=0}^{n} \binom{n}{k} \gamma^{\,n-k} E[Y^{k}],

so only the moments of the un-shifted distribution are needed. Those come from
each distribution's closed form where one exists, and from numerical
integration otherwise, on the distribution's own scale so that the answer is
as accurate for data in thousandths as in thousands: the exponentiated Weibull
integrates over :math:`t = (x/\alpha)^{\beta}`, whose density does not depend
on :math:`\alpha`, and a ``CustomDistribution`` integrates
:math:`k x^{k-1} R(x)` (which needs no derivative of the cumulative hazard) in
pieces between its quantiles.

The optimiser (BFGS, on the rescaled search described in
:ref:`numerical-mle`) runs to a tight tolerance and, if the
moments are still not matched, polishes the answer with Nelder-Mead. The
scaling by :math:`\hat{s}` applies however many moments are matched -- with
one free parameter the objective is the error in the mean in standard
deviations -- so the mismatch, and the optimiser's stopping test with it, is
the same whatever units the data are in. Where the moment equations have a
solution the scaled mismatch above ends at about :math:`10^{-12}`. If it is
still larger than :math:`10^{-6}` (a moment off by :math:`10^{-3}` standard
deviations), SurPyval warns and names the moments that are off, with their
values and the sample's: the parameters are then the closest found, and not a
method of moments estimate. A family with two parameters nearly always reaches
two moments. A third is another matter: a sample's skewness is noisy, and
often no member of the family has it, above all with an offset, which must stay
below the first failure. A LogLogistic's search starts from the shape that has
the sample's coefficient of variation, as its variance exists only above a
shape of 2.
If the model's moments are not finite at all -- at the starting point, or
anywhere the search goes -- the objective is undefined and SurPyval raises a
``ValueError`` rather than return a fit; pass an ``init`` at which the moments
exist, or use MLE.

An offset LogNormal is not searched for at all when it can be solved. Its
skewness depends on :math:`\sigma` alone, :math:`(w + 2)\sqrt{w - 1}` with
:math:`w = e^{\sigma^{2}}`, so the sample's skewness gives :math:`\sigma`,
the variance :math:`e^{2\mu} w (w - 1)` then gives :math:`\mu` and the mean
the offset. The mismatch has a second, spurious minimum with the offset pressed
against the smallest observation, and a search could end in either depending
on its route. The optimiser takes over only when a parameter is fixed or
the solution does not exist -- a sample with no positive skew, or one whose
solution puts the offset at or above the smallest value.

Fixing a parameter (``fixed=``) reduces :math:`K`: a fixed parameter is known,
so it needs no equation of its own. A Weibull with :math:`\beta` fixed at 2,
for example, is fitted to the sample mean alone, with :math:`\alpha` the one
unknown, and matches it exactly.

**Truncated data.** A unit that came under observation at an age, or that would have been left out had it failed late, is not a fair sample of all units: units followed from age 5 on have a mean above that of the distribution. So with ``tl`` or ``tr`` each age is held against what the distribution gives *inside its own window*,

.. math::

    \sum_i x_i^{k} = \sum_i E\left[X^{k} \,\middle|\, a_i < X \le b_i\right] , \qquad k = 1, 2, \ldots

with :math:`a_i` the age at which unit :math:`i` came under observation (``tl``) and :math:`b_i` the age after which it would not be in the data (``tr``):

.. jupyter-execute::

    life = surv.Weibull.from_params([10, 2])
    rng = np.random.default_rng(3)
    entry = rng.uniform(0, 12, 2000)
    age = life.random(2000, random_state=rng)
    seen = age > entry
    x_late, tl = age[seen], entry[seen]
    print("Units seen     :", seen.sum())
    print("Entry left out :", surv.Weibull.fit(x_late, how='MOM').params.round(2))
    print("Entry used     :", surv.Weibull.fit(x_late, tl=tl, how='MOM').params.round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    used = surv.Weibull.fit(x_late, tl=tl, how='MOM')
    left_out = surv.Weibull.fit(x_late, how='MOM')
    assert np.allclose(used.params, [10, 2], rtol=0.1)
    assert left_out.params[0] > 11

For the Normal, LogNormal and Exponential these equations are those of maximum likelihood, and the two fits are the same.

Unlike without truncation, there need not be an answer. Ages in a window can be spread wider than any member of the family is there: a Weibull inside a window comes at most as near to a power law as its shape can fall. For a Weibull SurPyval works out from the ages and the windows whether there is an answer (:doc:`proofs/other_measures`, Theorems 37 and 38), and refuses the data with the reason where there is none:

.. jupyter-execute::

    try:
        surv.Weibull.fit([5.1, 5.1, 5.2, 5.2, 5.3, 15], tl=5, how='MOM')
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("it was fitted")

With one window for all units, late entries alone, or ends alone, there is never more than one answer. If one unit's window lies inside another's two Weibulls can match, which was seen only at shapes below 0.4; the fit then gives the one with the higher likelihood, and names the other in a warning.

With an offset as well (``offset=True``) a Weibull has three numbers to match in the windows: the mean, the spread and the skewness. With one window for all units an answer with a shape above 1 is the only one. With a shape below 1 there can be two, and no more: one that starts before the window and one that starts inside it. The fit gives the one with the higher likelihood and names the other in a warning (:doc:`proofs/moments_offset_windows`, Theorems 3, 4 and 8):

.. jupyter-execute::

    import warnings

    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        two = surv.Weibull.fit(
            [11, 12, 13, 14, 17, 19, 23, 67], n=[26, 8, 16, 13, 11, 9, 7, 3],
            tl=10, how='MOM', offset=True
        )
    print("Given:", round(two.gamma, 2), two.params.round(2))
    print(said[0].message)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert len(said) == 1 and round(two.gamma, 2) == 10.13

If the ages have the moments of an Exponential after the entry, every offset before it fits equally well, as an Exponential does not remember its past: these data are refused, and an Exponential is the fit to use. Where no offset Weibull has the three, the fit warns and gives one with the mean of the ages and, if it can, their spread. With one window for all units it also says what rules one out: the ages are spread too wide, or skewed too far to one side (Theorems 4 and 9). With windows of their own the answers are looked for along the offsets, and that all of them were found is not proven.

The method of moments, although interesting, can produce incorrect results, and it can only be used with units whose age at failure is known, so it cannot account for censoring. It is also statistically inefficient: higher sample moments are dominated by the few most extreme observations, so they are noisy, and for heavy-tailed distributions (a LogLogistic with a small shape, say) the higher moments may not even exist. With an offset, matching three moments to three parameters is close to unidentifiable, so treat offset MOM fits with care. But it is good to understand as it is one of the oldest methods used to estimate the parameters of a distribution, and it is a quick cross-check on complete data.

Method of Probability Plotting (MPP)
------------------------------------

Probability plotting is an extremely simple way to find the parameters of a distribution. This method has a long history because it is a simple activity to do while providing an easy to understand graphic. Further, probability plotting produces a good estimate for the parameters even with few data points. All this combined with the fact that probability plotting can be used for all types of data, observed, censored, and truncated, it is easy to understand why it is widely used.

It also has a property that no other method here has: it needs no initial guess. Apart from a few closed-form cases, every other estimator is solved by a numeric optimiser, and a numeric optimiser has to start somewhere. That makes probability plotting an excellent way to *seed* the other methods, and many SurPyval distributions (the Weibull, Normal, Gumbel, Logistic and LogLogistic among them) build the starting point for their other fits this way; others use a quick moment estimate instead. But the method itself can be sufficient for the majority of applications.

So how does it work?

Probability plotting works off the idea that a distribution's CDF can be made into a straight line if the data is transformed. This can be shown by rearranging the CDF of a distribution. For the Weibull:

.. math::

	F(x) = 1 - e^{-{(\frac{x}{\alpha}})^{\beta}}

If we negate, add one, and then take the log of each side we get:

.. math::

	\mathrm{ln}(1 - F(x)) = -{(\frac{x}{\alpha}})^{\beta}


Then take the log again:

.. math::

	\mathrm{ln}(-\mathrm{ln}(1 - F(x))) = \beta \mathrm{ln}(x) - \beta\mathrm{ln}(\alpha)

From here, we can see that there is a relationship between the CDF and x. That is, the log of the log of (1 - CDF) has a linear relationship with the log of x. Therefore, if we take the log of x, and take the log of the negative log of 1 minus the CDF and plot these, we will get a straight line whose slope is :math:`\beta` and whose intercept is :math:`-\beta\ln\alpha`. To make this work, we therefore need a method to estimate the CDF empirically. Traditionally, there have been heuristics used to create the CDF. However, we can also use the non-parametric estimate as discussed in the :doc:`Non-Parametric Estimation` section. Concretely, we can use the Kaplan-Meier, the Nelson-Aalen, Fleming-Harrington, or Turnbull estimates to approximate the CDF, F(x), transform it, plot, and then do the linear regression. By default SurPyval uses the Fleming-Harrington estimator for the plotting points; without tied failures it is the same as the Nelson-Aalen, which was the default before v0.37.

Other methods are available. The simplest estimate, for complete data, is the empirical CDF:

.. math::

	\hat{F}(x) = \frac{1}{n}\sum_{i=1}^{n}1_{X_{i} \leq x}

This equation says, that (for a fully observed data set) for any given value, x, the estimate of the CDF at that value is simply the sum of all the observations that occurred below that value divided by the total number of observations. This is a simple percentage estimate that has failed at any given point. This equation will therefore make a step function that increases from 0 to 1.

One issue with this is that the highest value is always 1. But if this is transformed as above, this will be an undefined number (:math:`\ln(-\ln 0)`). As such, you can adjust the value with a simple change:


.. math::

	\hat{F}(x) = \frac{1}{n+1}\sum_{i=1}^{n}1_{X_{i} \leq x}

By using this simple change, the highest value will not be 1, and will therefore be plottable, and not undefined. There are many different methods used to adjust the simple ECDF to be used with a plotting method to estimate the parameters of a distribution. For example, consider Blom's method:

.. math::

	\hat{F}_{k} = (k - 0.375)/(n + 0.25)

Where k is the rank of an observation k is in (1, 2, 3, 4.... n) for n observations. Using these methods we can therefore plot the linearised version above.

Fitting a distribution this way — the probability-plotting method with a chosen
heuristic — is nothing more than a straight-line fit through the transformed
points, and the slope and intercept give the parameters. For the Weibull the
line is :math:`y = \beta\ln x - \beta\ln\alpha`, so :math:`\beta` is the slope
and :math:`\alpha = e^{-\text{intercept}/\beta}`. We can do it by hand with
Blom's positions and check that SurPyval does the same thing:

.. jupyter-execute::

    np.random.seed(8)
    x = np.sort(surv.Weibull.random(20, 10., 2.))   # alpha = 10, beta = 2
    n = len(x)
    rank = np.arange(1, n + 1)
    F = (rank - 0.375) / (n + 0.25)               # Blom's plotting positions

    slope, intercept = np.polyfit(np.log(x), np.log(-np.log(1 - F)), 1)
    print("by hand  : alpha =", np.exp(-intercept / slope), " beta =", slope)

    model = surv.Weibull.fit(x, how='MPP', heuristic='Blom')
    print("how='MPP':", model.params)
    model.plot(heuristic='Blom')

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(model.params, [np.exp(-intercept / slope), slope])
    assert np.all(np.abs(model.params / [10.0, 2.0] - 1) < 0.15)

The two agree exactly, and with twenty points they land near the
:math:`\alpha = 10`, :math:`\beta = 2` used to simulate the data. On the plot
the axes are already transformed (a log scale for :math:`x`, and the
double-log scale labelled with CDF values), so the fitted Weibull is the
straight line and the points are the Blom positions. SurPyval has the option to use many different plotting methods, including the regular KM, NA, and FH non-parametric estimates. All you need to do is change the ``heuristic`` parameter; the rank-based ones SurPyval includes are:

.. list-table:: Plotting-position heuristics :math:`\hat{F}_{k} = (k - A)/(n + B)`
   :header-rows: 1
   :align: center

   * - Method
     - A
     - B
   * - Blom
     - 0.375
     - 0.25
   * - Median
     - 0.3
     - 0.4
   * - ECDF
     - 0
     - 0
   * - ECDF_Adj
     - 0
     - 1
   * - Mean
     - 0
     - 1
   * - Weibull
     - 0
     - 1
   * - Modal
     - 1
     - -1
   * - DPW
     - 1
     - 0
   * - Midpoint
     - 0.5
     - 0
   * - Benard
     - 0.3
     - 0.4
   * - Beard
     - 0.31
     - 0.38
   * - Hazen
     - 0.5
     - 0
   * - Gringorten
     - 0.44
     - 0.12
   * - Larsen
     - 0.567
     - -0.134
   * - Tukey
     - 1/3
     - 1/3
   * - None
     - 0
     - 0

Which is used with the general formula to estimate the plotting position heuristic:

.. math::

	\hat{F}_{k} = (k - A)/(n + B)

Some names are synonyms: ``'ECDF'`` and ``'None'`` are the raw empirical CDF
:math:`k/n`, and ``'Mean'``, ``'Weibull'`` and ``'ECDF_Adj'`` are all
:math:`k/(n + 1)`, the expected value of the :math:`k`-th uniform order
statistic. ``'Median'`` and ``'Benard'`` are both Benard's
approximation to the median rank, :math:`(k - 0.3)/(n + 0.4)`. The exact
median rank, the median of the :math:`k`-th of :math:`n` uniform order
statistics (a Beta(:math:`k, n - k + 1`) variable), is ``'Exact'`` (also
``'Exact median'``); it is what WeibullR's rank regressions use, and
Benard's formula is within a few tenths of a percent of it. Any point with :math:`\hat{F} = 0` or :math:`1` (the top point of
``'ECDF'``, for example) cannot be transformed and is left out of the fit.

One final option available is that of the Filliben estimate (``'Filliben'``),
an approximation to the *median* of each uniform order statistic:

.. image:: images/filiben.svg
  :align: center

The last group of options are the non-parametric estimators themselves:
``'Fleming-Harrington'`` (the default), ``'Kaplan-Meier'``, ``'Nelson-Aalen'``
and ``'Turnbull'`` (see :doc:`Non-Parametric Estimation`).

Censoring and truncation in a probability plot
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A right-censored unit has no failure time to plot, but it still matters: it
tells us that a unit survived past :math:`x_{i}`, so the units that fail
later must be ranked higher than their raw position suggests. The rank
heuristics above therefore adjust the ranks of the failures that follow a
censored unit (the "mean order number" adjustment), and the non-parametric
estimators handle right censoring natively through their risk sets.

Left- and interval-censored data do not have ranks at all, so they need the
Turnbull estimator (``heuristic='Turnbull'``), which spreads each censored
unit's probability over the times where it could have failed. Truncation
changes the risk set rather than the ranks, so left-truncated data needs one of
the estimators (``'Nelson-Aalen'``, ``'Kaplan-Meier'``,
``'Fleming-Harrington'`` or ``'Turnbull'``) and right-truncated data needs
``'Turnbull'``. With truncation the data can leave
Turnbull's curve open: there is no best one, or many are equally good. The line would
then depend on where a search stopped, so the fit is refused, and ``how='MLE'``, which needs
no such curve, is the one to use. The Turnbull estimator is expensive, so when
``heuristic='Turnbull'`` is asked for data with no left or interval censoring
and no right truncation, SurPyval uses the estimator named by
``turnbull_estimator`` (Fleming-Harrington by default) directly, which is
what Turnbull reduces to on such data. A pitfall: when *every* observation shares the same truncation
window, the non-parametric estimate cannot tell how much probability lies
outside that window, so a probability plot of such data runs from about 0 to
about 1 inside the window and the fitted line ignores the truncation. The
:doc:`Parametric SurPyval Modelling` notes show this and how MLE avoids it.

How many points a line needs
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A line through one point can have any slope, so failures at a single time say
nothing about the shape (or spread) of a two-parameter distribution. SurPyval
refuses such a fit: a plot needs as many distinct failure times as there are
parameters to find, counting an offset as one, since two points lie on a
straight line whatever the offset. Points at a probability of 0 or 1 are not on
the plot, so ``heuristic='Kaplan-Meier'``, which puts the last failure at 1,
needs one failure time more. With too few, hold a parameter at a value you know
and use maximum likelihood (``fixed={'beta': 2}``, say).

Details of the regression
^^^^^^^^^^^^^^^^^^^^^^^^^

Once the points are transformed, the line is found by least squares. By
default (``rr='y'``) the vertical distances are minimised, i.e. the
transformed CDF is regressed on the transformed x; ``rr='x'`` minimises the
horizontal distances instead. A plotting position at a time where nothing
failed (a time at which units were only censored, such as the end of a test)
carries no failure; ``on_d_is_0=False`` (the default) leaves such points out
of the regression and ``on_d_is_0=True`` keeps them.

An offset (``offset=True``, see below) cannot be read off a line, because
shifting :math:`x` bends the plot. SurPyval therefore searches for the shift
:math:`\gamma < \min(x)` that makes the transformed points *most* linear -- it
maximises their Pearson correlation -- and then fits the line to
:math:`x - \gamma`. The search is over the log of the distance below
:math:`\min(x)` measured in the data's mean spacing, so that it is the same
search whatever units the data are in, and it is finished by a bracketed
Brent search, because the correlation is very flat near its peak. (The Exponential and Rayleigh, whose plots stay straight
under a shift, read :math:`\gamma` off the line's intercept instead; should
that land at or past the first failure, the offset is set just below it and the
line refitted.) Here :math:`\min(x)` is the smallest value whose failure was
seen -- exact, left or interval censored -- so that every such observation
stays inside the support.

Probability plotting has real weaknesses. The transformation stretches the
tails, so a least-squares line gives the extreme points far more influence
than they deserve; the plotting positions are not independent, so the
regression carries no honest measure of uncertainty (the bounds of an MPP fit
are the pivotal and bootstrap ones); and parameters cannot be fixed. Some distributions have no
straight-line transform at all. The Gamma's CDF is the regularised incomplete
gamma function with the shape *inside* the special function, so the only
linearising axis depends on the shape you are trying to estimate; the same is
true of the other families that the table above says it is not available for.
SurPyval refuses ``how='MPP'`` for those rather than guess an axis, and it
refuses it for the discrete distributions too, whose step-shaped CDFs cannot be
linearised. (A fitted Gamma can still be *drawn* on a probability plot, since
by then the parameters are known.) A ``CustomDistribution`` knows only its
cumulative hazard, so it has no transform either: its plots use plain linear
axes, and ``how='MPP'`` is refused for it with a ``ValueError``.

Mean Square Error (MSE)
-----------------------

MSE is essentially the same as probability plotting. Instead of finding the minimum against the transformed data in the x and y axes. The parameters are found by minimising the distance to the non-parametric estimate without transforming the data to be linear. Mathematically, MSE find the parameters by minimising:

.. math::

  \Sigma \left( \hat{F} - F(x; \theta) \right )^{2}

This is the difference between the, untransformed, empirical estimate of the CDF and the parametric distribution.

More precisely, :math:`\hat{F}` is the Fleming-Harrington estimate of the CDF
(or, when there are left- or interval-censored observations, the Turnbull
estimate with Fleming-Harrington survival), evaluated at each distinct time
:math:`x_{j}` in the data, and the objective is

.. math::

    \sum_{j} \left( \hat{F}(x_{j}) - F(x_{j} - \gamma; \theta) \right)^{2},

with :math:`\gamma = 0` unless an offset is requested. The ``heuristic``
argument does not apply to MSE: it always uses this estimate. Each distinct
time contributes one term, however many units share it; the counts enter only
through the non-parametric estimate :math:`\hat{F}`.

Why bother, when probability plotting already fits a curve to the same
points? Because MSE works on the probability scale, where every point is
measured in the same units. The double-log transform of a Weibull plot turns a
CDF difference of 0.001 in the far tail into a large vertical gap; MSE sees it
as the 0.001 it is. MSE is therefore less driven by the few most extreme
points, and it works for any distribution with a CDF, including those that
have no probability-plot transform (Gamma, exponentiated Weibull, Beta) and
the discrete distributions.

Like MPP, MSE handles censoring through the non-parametric estimate, so right,
left and interval censoring are all accepted, and so is truncation (below).
Like MPP it carries
no likelihood-based measure of uncertainty: the bounds of an MSE fit are the
case bootstrap's (``method='bootstrap'`` or ``'bca'``). The minimisation is done with BFGS using the automatic gradient, on
the rescaled search described in :ref:`numerical-mle`, escalating to Newton-CG and then to the derivative-free Nelder-Mead if a method
fails.

On few points the sum of squares can have more than one valley: one distribution
rises slowly through all of the points, and another steeply through a few of
them. A search ends in the valley that it starts in, so SurPyval also looks at a
grid of positions and spreads over the points, and at the distributions through
each two of up to twelve of the points. It goes down from the sixteen best that
differ, and searches again where one of them ends lower than the first search:

.. jupyter-execute::

    import surpyval as surv

    model = surv.Gumbel.fit([3, 4, 5, 19], how="MSE")
    print(model.params.round(3), round(float(model.res.fun), 4))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (model.params.round(3) == [4.853, 1.416]).all()

The first search alone stops at a sum of 0.0729, with a location of 9.7. A
``Uniform``, a ``Beta4`` and a custom distribution have the first search only.

*Late entry and truncation.* The ages before anyone was watched, and those after
which no one could have been, are ages that the data say nothing of. The
non-parametric estimate is then of a chance *given* that a unit failed in the
window :math:`(a, b]` between, with :math:`a` the earliest entry (``tl``) and
:math:`b` the latest end (``tr``, or infinity if some unit has none), and the fit
holds the same chance of the distribution against it:

.. math::

    \sum_{j} \left( \hat{F}_w(x_{j}) -
    \frac{F(x_{j}; \theta) - F(a; \theta)}{F(b; \theta) - F(a; \theta)} \right)^{2} .

Each unit can have a window of its own. With entries alone :math:`\hat{F}_w` is the
Fleming-Harrington estimate with the numbers at risk; with ends it is Turnbull's,
which gives each failure the units that nobody saw as well. If there are ages
between at which nobody was under observation, the units before and after are two
groups, each with an estimate and a window of its own:

.. jupyter-execute::

    x = [12, 15, 17, 21, 24, 30, 33]
    late = surv.Weibull.fit(x, tl=10, how="MSE")
    plain = surv.Weibull.fit(x, how="MSE")
    print("entered at 10:     ", late.params.round(2))
    print("the entry left out:", plain.params.round(2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (late.params.round(2) == [19.45, 1.69]).all()
    assert (plain.params.round(2) == [23.49, 2.5]).all()
    assert late.maximum_check().status == "proven"

Leaving the entry out takes units that had to last to 10 to be seen at all for
ones that none failed before, and says too much of the early life. Some windows
do not settle the estimate: if two units were watched from 0 to 5 and from 4 to
9, and failed at 2 and 7, nothing says how likely the one age is against the
other. Such data are refused, with the reason; ``how="MLE"`` and ``how="MPS"``
need no estimate first.

The sum of squares can be lowest in a limit that no member of the family
reaches: a Weibull ever more concentrated at one age, say, on a few failures
after a withdrawal, or a LogNormal whose offset falls without bound, which
tends to a Normal. SurPyval works out those limits on the same points. A fit
without an offset that is not below them is searched once more from the maximum
likelihood fit, and where a fit ends no lower than its limits it warns "No best
least-squares fit was found" and names the limit.

For a Weibull with an offset, on units seen from the start, every offset, scale and shape is
looked at first. Cells that cover them all are bounded from below, and split until none can
hold a fit that is better by more than a millionth of the sum (:doc:`/proofs/other_measures`,
Theorem 42). Where there is a best fit that is usually the end of it, after about a twentieth
of a second. Should its offset be nearer the first failure than a number of the computer can be,
the nearest that one can be is given, and the fit can be off by more:
``model.maximum_check()`` states by how much at most. Where there is none the warning says why: the sum falls for as long as the offset
does, towards a Gumbel, or as the offset rises to the first age by which a unit is known to
have failed. The fit is then searched for as others are, which can take a few seconds. In two
cases ``model.maximum_check()`` says "not known", and the answer is the best of what was met:
where a law that jumps at one age or two is as near the points as any Weibull, as it can be
where every failure is known by an interval and all of them overlap, and where the work allowed runs out, as it can with ages that
span many powers of ten.

Units seen through windows (``tl``, ``tr``) are looked at in the same way (Theorem 48 of the same
page). The chance is then that of failing by an age given the window, and it changes its form as
the offset passes each start of a window, so there is more to look over: a fit takes
about a second, and some take several. The best offset can be the start of a window. There can be other laws that
the Weibulls come ever nearer to, and the warning names the one: a hazard that falls as one over
the age from the offset, say, where the shape falls to 0. ``maximum_check()`` says "not known" in
the two cases above, where a limit is as near the points as the best Weibull, and where the sum of squares of the
answer, worked out a second time in more digits, does not agree with the first. Two ages that are all but the same, as an entry just before a
failure, are told apart as far as their numbers are. The work runs out most often where
the windows have ends (``tr``); ``maximum_check()`` has ten times as much of it as the fit had.

Maximum Likelihood Estimation (MLE)
-----------------------------------

Maximum Likelihood Estimation (MLE) is the most widely used, and most flexible of all the estimation methods. Its relative simplicity (because of modern computing power) makes it the reasonable first choice for parametric estimation. What does it do? Essentially MLE asks what parameters of a distribution are 'most likely' given the data that we have seen. Consider the following data and distributions:

.. image:: images/mle-1.png
	:align: center

The solid lines are the densities of two different Weibull distributions. The dashed lines represent the data we have observed, their height is the density of the two distributions at the x value for each observation. Given the data and the two distributions, which one seems to explain the distribution of the data better? That is, which distribution is more likely to produce, if sampled, the dashed lines? It should be fairly intuitive that the red distribution is more likely to do so. For example, the observation just above 10, you can see the height to the black line and the height to the red line. The red line is taller than the black line, therefore this observation is more 'likely' to have come from the red distribution than the black one. Conversely, the value near 15 is more likely to have come from the black distribution than the red one because the height to the black line is greater than the height to the red line. To find the distribution of best fit then we need to find the parameters that best averages the height of all these lines.

MLE formalises this concept by saying that the most likely distribution is the one that has the highest (geometric) mean of the height of the density function for each sample of data. The height of the density at a particular observation is known as the likelihood. Mathematically, (for uncensored data) MLE then maximises the following:

.. math::

	L = {\left ( \prod_{i=1}^{n}f(x_{i} | \theta ) \right )}^{1/n}

f is the pdf of the distribution being estimated, x is the observed value, theta is the parameter vector, and L is the geometric mean of all the values. This is complicated, but a simplification is available by taking the log of this product yielding:

.. math::

	l = { \frac{1}{n}} \sum_{i=1}^{n} \ln f(x_{i} | \theta )

Therefore MLE simply finds the parameters of the distribution that maximise the average of the log of the likelihood for each point... One final transform that is used in optimisers is that we take the negative of the above equation so that we find the minimum of the negative log-likelihood.

Dividing by :math:`n` does not move the maximum, so it makes no difference to
the answer whether the average or the sum is maximised. SurPyval works with the
*sum*, the log-likelihood :math:`\ell(\theta) = \sum_{i} n_{i} \ln f(x_{i} \mid \theta)`
(counts simply multiply each term), and ``model.neg_ll()`` reports
:math:`-\ell(\hat{\theta})`, the total negative log-likelihood at the fitted
parameters. The sum is what the information criteria and the confidence bounds
below are built on.

Armed with the log likelihood we can then search for the parameter where the log likelihood is maximised. Using an Exponential distribution as an example, we can see the change in the value of the log likelihood as the exponential parameter changes. The following is a random sample of 100 observations with a parameter of 10. Then changing the value of the parameter 'lambda' from low to high we can see what the log-likelihood is and find the value at which it is maximized.

.. image:: images/mle-2.png
	:align: center

On the chart above you can see that the maximum is near 10. As we would expect given that we know that the answer is 10. It is this simple and intuitive approach that allows the parameters of distributions are estimated with the MLE.

Censored data
^^^^^^^^^^^^^

What about censored data?

All the equations above are for observed data. Handling the likelihood of censored data also has an intuitive understanding. What we know about the point when the data point is censored is that we know it is above or below the value at which we observed. So for a censored point, its contribution to the likelihood is the probability of what we *did* see: that the point was right censored (it survived to that time, the survival function), left censored (it had already failed, the CDF), or interval censored (it failed somewhere in the interval, the difference of two CDF values). Formally, the log-likelihood is a single sum over every observation, with each term chosen by that observation's censoring flag:

.. math::

    \ell(\theta) = \sum_{c_{i}=0} n_{i} \ln f(x_{i} \mid \theta)
                 + \sum_{c_{i}=1} n_{i} \ln R(x_{i} \mid \theta)
                 + \sum_{c_{i}=-1} n_{i} \ln F(x_{i} \mid \theta)
                 + \sum_{c_{i}=2} n_{i} \ln \left[ F(x_{r_{i}} \mid \theta) - F(x_{l_{i}} \mid \theta) \right]

It is one sum over all :math:`N` units, not an average taken separately
within each type of observation. (Averaging each group by its own size would
give a handful of censored units the same total weight as hundreds of
failures, and would move the maximum.)

This is not a special SurPyval formula: we can rebuild a fitted model's
likelihood by hand from the distribution functions and get exactly the number
the model reports.

.. jupyter-execute::

    x = [2, 4, 5, [6, 8], 9, 11, 12]
    c = [-1, 0, 0, 2, 0, 0, 1]
    model = surv.Weibull.fit(x, c)
    alpha, beta = model.params

    W = surv.Weibull
    ll = (np.log(W.df(np.array([4., 5., 9., 11.]), alpha, beta)).sum()  # observed
          + np.log(W.sf(12., alpha, beta))                                # right censored
          + np.log(W.ff(2., alpha, beta))                                 # left censored
          + np.log(W.ff(8., alpha, beta) - W.ff(6., alpha, beta)))        # interval
    print("by hand   :", -ll)
    print("neg_ll()  :", model.neg_ll())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(-ll, model.neg_ll(), rtol=1e-12)

An easy and intuitive way to understand this is to compare these two possibilities. With some randomly generated data with a few values made to be left censored, and a few to be right censored. We get:

.. image:: images/mle-3.png
	:align: center

In this example, again, we need to consider whether the red or black distribution is a more likely description of the observations, including some censored ones. Although the right censored point for the black distribution is very likely, this does not mean it is a good fit because the 'average' across all observations is poor. Therefore, it should be obvious that the red distribution is the better fit.

Truncated data
^^^^^^^^^^^^^^

Truncated data is handled with the same logic, but on the *conditional*
likelihood. A truncated observation was only observable because it fell inside
its truncation window :math:`(t_{l}, t_{r}]`, so each contribution is
renormalised by the probability of landing in that window:

.. math::

    \ell(\theta) = \sum_{i} n_{i} \ln \frac{f(x_{i} \mid \theta)}{F(t_{r_{i}} \mid \theta) - F(t_{l_{i}} \mid \theta)}

for exactly observed values (a censored value puts its own probability in the
numerator, as in the next section). This inflates the contribution of observations from a narrow window, correcting
for the units that could never have been seen — exactly the delayed-entry
(left-truncation) and right-truncation adjustments. With no right bound,
:math:`F(t_{r}) = 1` and the denominator is the survival :math:`R(t_{l})`; with
no left bound, :math:`F(t_{l}) = 0`. Because each observation carries its own
window, a late entry into a study (a different :math:`t_{l}` per unit) is
handled exactly.

A window in the upper tail (:math:`F(t_{l}) > 1/2`) is computed from the
survival function in log space, :math:`\ln R(t_{l}) + \ln(1 - R(t_{r}) / R(t_{l}))`,
rather than as a difference of two numbers near 1. Once :math:`F(t_{l})`
rounds to 1 that difference is 0: a LogNormal left-truncated at 1 with
:math:`\mu = -5, \sigma = 0.6` had a log-likelihood of :math:`+\infty` instead of
:math:`-23.73`, which could win a search, and truncated fits depended on the
units the data were recorded in. The same applies to an interval-censored
observation's window.

In the lower tail the difference :math:`F(t_{r}) - F(t_{l})` keeps its
digits, but the CDFs themselves underflow: a window whose probability is
below the smallest normal float (about :math:`2 \times 10^{-308}`) is
computed from the CDF in log space instead,
:math:`\ln F(t_{r}) + \ln(1 - F(t_{l}) / F(t_{r}))`. A Normal far above
truncated windows had log-likelihoods that were rounding (-9.67 where the
supremum is -10.03) or :math:`-\infty`, and windows of exactly 0 made the
truncation term NaN, which ended its searches.

Censored and truncated data
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The two combine. An observation can be *both* censored and truncated: a unit
that entered a study late and was still running when it ended, or the
right-truncated failure of an instrument that can only record events below some
threshold. Such a point must be conditioned on its own window, so a
right-censored observation inside :math:`(t_{l}, t_{r}]` contributes

.. math::

    \frac{F(t_{r} \mid \theta) - F(x \mid \theta)}
         {F(t_{r} \mid \theta) - F(t_{l} \mid \theta)},

and a left-censored one contributes the mirror image with
:math:`F(x) - F(t_{l})` on top. The numerator matters: it must be capped by the
truncation bound rather than run out to infinity as :math:`R(x)` does. A ratio
of :math:`R(x)` to the window probability is not a probability at all — it grows
without bound as the fitted distribution puts less and less mass inside the
window, so an optimiser can drive the likelihood arbitrarily high and return a
meaningless answer while reporting success.

SurPyval sidesteps this by *rewriting* the observation rather than special-casing
the likelihood. A right-censored point with a finite :math:`t_{r}` is recast as
the interval :math:`(x, t_{r}]`, and a left-censored point with a finite
:math:`t_{l}` as :math:`(t_{l}, x]`, before the likelihood is ever evaluated.
The expressions above are then just the ordinary interval-censored contribution,
already conditioned by the truncation denominator. Where the relevant bound is
infinite there is nothing to cap, and the point stays a plain censored
observation so that the numerically stable ``log_sf`` is used.

This rewriting happens inside surpyval's internal representation of the data.
The ``x``, ``c``, ``n`` and ``t`` arrays you passed to ``fit`` are unchanged, and
the model reports the data back to you exactly as you supplied it.

Exact solutions: closed-form MLE
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a few distributions the maximum can be found with pen and paper, and
SurPyval uses the exact answer instead of an optimiser whenever the data allow
it:

- **Exponential**, with exact and right-censored data (and any left
  truncation): setting the derivative of
  :math:`\ell = d \ln\lambda - \lambda \sum_{i} n_{i}(x_{i} - t_{l_{i}})` to zero gives

  .. math::

      \hat{\lambda} = \frac{d}{\sum_{i} n_{i} (x_{i} - t_{l_{i}})}
                    = \frac{\text{number of failures}}{\text{total time on test}},

  where :math:`d` is the number of exact failures and an untruncated unit
  enters at time zero. Left truncation only moves the start of each unit's
  exposure; left or interval censoring and right truncation make the equation
  transcendental, so those fits use the optimiser.
- **Normal**, with complete, untruncated data: :math:`\hat{\mu}` is the sample
  mean and :math:`\hat{\sigma}` the standard deviation dividing by :math:`N`
  (not :math:`N - 1`).
- **LogNormal**: the Normal solution applied to :math:`\ln x`.
- **Uniform**: :math:`\hat{a} = \min(x)` and :math:`\hat{b} = \max(x)`, for
  exactly observed data (truncated or not).

A request for an offset, a limited failure population, zero inflation or any
fixed parameter adds structure that these formulas do not solve, so such fits
always go to the optimiser. A closed-form fit reports ``optimizer`` as
``'closed-form'`` (so does a Uniform on failures with an end fixed, with weights
or with a limited share, whose free ends are still the first and the last):

.. jupyter-execute::

    x  = np.array([2., 3., 5., 8., 13.])
    c  = [0, 0, 1, 0, 1]      # three failures, two survivors
    tl = [0, 1, 1, 2, 0]      # late entries

    model = surv.Exponential.fit(x, c, tl=tl)
    print("fitted rate     :", model.params[0])
    print("failures / time :", 3 / np.sum(x - np.array(tl)))
    print("optimizer       :", model.optimizer)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(model.params[0], 3 / np.sum(x - np.array(tl)))
    assert model.optimizer == "closed-form"

**A Uniform with censored rows** is solved for too, in any mix of censoring and
truncation, and reports ``optimizer`` as ``'direct'``. Failures at 3, 5 and 9
and a unit still running at 12 give :math:`a = 3`, and the :math:`b` at which
:math:`\ln(b - 12) - 4 \ln(b - 3)` is highest:

.. jupyter-execute::

    import surpyval as surv

    model = surv.Uniform.fit([3, 5, 9, 12], c=[0, 0, 0, 1])
    print(model.params, model.maximum)

No start and no search is involved: whole regions of :math:`(a, b)` are ruled
out until what is left is the best answer, which is then ``"verified"``
(:doc:`proofs/uniform_any`). With truncation there can be more than one
separate best place, and ``model.solution.optima`` has them. Some data have no
best answer (the likelihood rises as the Uniform grows ever wider, say), and
some have many equally good ones; both are refused, saying which. Only the
estimates are known of such a fit. Its likelihood has corners at the best ends,
where none of the usual limits holds, so it has no standard errors and no bounds
of any kind. A mixture or a regression with a Uniform inside takes no censored
rows.

.. _numerical-mle:

How SurPyval finds the maximum
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Everywhere else the likelihood is maximised numerically, in six steps. It is
worth knowing what they are, because they explain the warnings you may see.

1. **A starting point.** Unless you pass ``init``, each distribution
   builds its own initial guess -- from a probability plot for many, from a
   quick moment estimate or a rule of thumb for others, and for a
   ``CustomDistribution``, which knows nothing about its parameters, from the
   best log-likelihood on a coarse grid of magnitudes. Interval-censored points
   are imputed at their midpoints and left-censored points half way to the
   smallest value, for this purpose only. An offset starts below the
   smallest value by the data's mean spacing (their range over
   :math:`n - 1`), a step that scales with the data, and the other parameters
   are seeded from the data shifted by that start; a limited-failure :math:`p` at the Nelson-Aalen
   estimate of the fraction failed (capped at 0.6), and a zero-inflation
   :math:`f_{0}` at the observed fraction of zeros.
2. **More than one start, when it matters.** Some likelihoods have more than
   one maximum, and the default start can lie nearer the worse one. For a
   limited failure population without zero inflation (where :math:`p` and the failure distribution
   trade off, see below) SurPyval also starts from the failures alone, fitted
   as a complete sample (an interval-censored failure at its interval's
   midpoint), with :math:`p` at the observed failure fraction; for a
   ``CustomDistribution`` it also tries the plain default of each parameter (1
   above a lower bound, the middle of a finite interval, 0 if unbounded). Each
   start is optimised and the fit with the best likelihood is kept. These
   alternatives are tried for an MLE fit without ``fixed``. An ``init`` you
   give is tried first and then the default start (and, where the answer is
   not verifiably a maximum, its alternatives), keeping the best likelihood:
   from a start far from the maximum the search can stall where the
   likelihood only looks level, so a poor ``init`` cannot return a worse
   model than no ``init`` would have.
3. **Removing the bounds.** Most parameters are constrained: a Weibull
   :math:`\alpha` must be positive, a probability must lie in :math:`(0, 1)`,
   an offset must sit below the smallest observation. Rather than use a
   constrained optimiser, SurPyval maps each parameter :math:`\theta` to an
   unbounded variable :math:`u` and searches that unbounded space:

   - bounded on one side, say :math:`\theta > L`: :math:`u = \ln(\theta - L)`
     close to the bound (:math:`\theta - L < 1`) and
     :math:`u = \theta - L - 1` further away, a smooth map that is logarithmic
     where the bound matters and linear where it does not (and the mirror
     image for an upper bound);
   - bounded on both sides, :math:`a < \theta < b`: a scaled inverse
     hyperbolic tangent,
     :math:`u = 10\,\mathrm{artanh}\left(2\frac{\theta - a}{b - a} - 1\right)`,
     for any finite interval (a probability's :math:`(0, 1)`, or whatever
     bounds a custom distribution declares);
   - unbounded: :math:`u = \theta`.

   The one-sided map is taken in units of each parameter's own starting
   distance from its bound -- :math:`u = \ln((\theta - L) / d_{0})` below
   :math:`d_{0} = \theta_{0} - L` and linear above it -- rather than in units
   of 1, so every such parameter starts at :math:`u = 0`. With a unit of 1 the
   switch sits at a fixed value, so the offset's distance below the smallest
   observation, or a scale, was searched as a log for data in thousandths and
   linearly for data in thousands: a different search at every scale, and
   along the ridge an offset fit has (below) not always one that found the
   same optimum. Offset fits made the change first; since v0.22 every fit
   does, and a fit to data in millionths and one to the same data in
   millions now take the same steps (the fitted quantiles agree to about
   1e-15, where they differed by up to 2e-6).

   The likelihood's gradient and Hessian come from automatic differentiation
   (``autograd``), which is why custom distributions must use
   ``autograd.numpy``.
4. **An optimiser ladder.** BFGS runs first; if its answer is not verifiably
   a maximum SurPyval tries TNC, then Newton-CG, then the derivative-free
   Nelder-Mead and Powell, each starting from the best point so far
   (Nelder-Mead also from the initial guess). It stops at the first rung
   after which the best point is a maximum: the gradient is zero (every
   component below :math:`10^{-4}` in the rescaled units described next) and
   the Hessian is positive definite. An optimiser's own "success" is not
   enough: from a start far from the maximum a gradient method reports it
   where the likelihood first looks flat -- a Weibull started at
   :math:`\alpha = 10^{7}` stopped at :math:`\beta = 0.099`, 40 below the
   maximum log-likelihood -- and BFGS often reports a loss of precision *at*
   the maximum. If no rung is verified the first rung that reported success
   is kept, as before.

   A likelihood with no finite maximum leaves the ladder nothing to verify:
   it keeps rising as a parameter runs off towards a limit no member of the
   family reaches (an ExpoWeibull whose :math:`\mu` grows without end
   approaches a Fréchet distribution; a Normal fitted to rows whose windows
   are all bounded above has a mean that grows without end). Each rung then
   ran until its own limit, and the fit ended "unverified" after all five:
   23 s for an ExpoWeibull on 60 interval censored rows. So, as the
   regression fits do, SurPyval checks the point a search reached -- after
   the first rung that stops short of a verified maximum, and in BFGS after
   100, 200, 400, ... iterations -- for a parameter along whose profile (the
   likelihood maximised over the others) Newton's method cannot converge,
   where that profile is flat to the verification's tolerance and the
   parameter is heading for an infinite end of its range. An offset fit
   whose offset runs down towards :math:`-\infty` (its shape making up for
   it) is heading for its family's limit there -- a Normal for the
   LogNormal and the Gamma, the smallest extreme value distribution
   (``Gumbel``) for the Weibull, the ``Logistic`` for the LogLogistic, and
   for the GeneralizedGamma and the GeneralizedF the law of the log of a
   GeneralizedGamma, on the times themselves (the log-gamma law, a Normal at
   :math:`Q = 0`) --
   and the likelihood may approach the limit's only as
   :math:`1 / |\gamma|`, never flat on the way; there the limit fitting the
   data at least as well as the point reached takes the place of
   flatness (an offset LogNormal and Gamma on data with a long left tail
   ran every rung for 4-17 s, and now stop after the first in 0.3 s). A
   later rung's point heading that way is checked too: the first rung can
   stop somewhere unrelated, and a later one run off. And where a rung
   ends unverified with the offset moved down and neither the point it
   reached nor any offset on the way there (a profile of the likelihood
   over the offset, read at up to eight offsets between the search's
   start and that point) fitting the data better than the limit, the
   offset is taken to be running off: far out, Newton's test reads
   derivatives that are rounding, and it missed an offset LogLogistic at
   :math:`\gamma = -6.9 \times 10^{4}` on a smallest extreme value sample.
   That ends the ladder at the rung that finds it (left skewed LogLogistic
   samples took 1,000 to 3,000 likelihood evaluations to reach the verdict
   at the end of the ladder, and now 200 to 400). A point, or an offset on
   the way, that fits better than the limit is never called a runaway,
   however flat the profile: the likelihood then has a maximum short of
   the limit, which an offset LogNormal 0.012 above the Normal had been
   denied. "Better" is beyond a relative tolerance of :math:`10^{-7}`,
   since far out the likelihood is computed to rounding. On truncated data
   the limit can have no maximum of its own to compare with. A LogLogistic
   whose offset is more than ten ranges of the data below them is then
   compared with what its limit, the Logistic, tends to in turn: inside the
   windows, an exponential law. If one is
   running off, the search stops there, the fit warns "No finite maximum",
   naming it (and the limit, where the family knows it), and ``maximum`` is
   ``'no finite maximum'``; that ExpoWeibull now takes 6 s. A verified
   answer is checked the same way, since a likelihood that flattens towards
   its supremum can pass the verification far out on the way to it. A
   parameter running onto a finite bound of its range (an Exponential's
   offset onto the first failure) is a maximum on the edge of the space,
   not a runaway. A rate, scale or shape falling to 0 is different where
   the family has no member there: a verified answer has no maximum where
   the data are fitted no worse at a tenth and at a thousandth of the
   value, and 0 itself has no likelihood. Truncated data can ask for that:
   an Exponential fitted to lives that are only seen if they end by
   :math:`t_r` has a best rate only where their mean is below :math:`t_r /
   2`; otherwise the likelihood rises as the rate falls to 0, where the
   lives are uniform between 0 and :math:`t_r`.

   A search can also stop, verified, at a peak that is not the highest,
   with a limit of the family above it. Three families are known to do so,
   and their fits are compared with that limit: an ExpoWeibull with the
   power law it tends to as :math:`\beta` grows and :math:`\mu` falls to 0
   (:doc:`univariate/expo_weibull`), a GeneralizedGamma with the Pareto law
   and the power law it tends to as :math:`Q` runs off
   (:doc:`univariate/generalized_gamma`), a GeneralizedF with those and with
   an asymmetric Laplace of the log time (:doc:`univariate/generalized_f`).
   With an offset, a GeneralizedGamma and a GeneralizedF are compared with
   the log-gamma law above, and with an exponential law of the times
   themselves cut off at one end. Where the limit is the more likely, the fit
   warns and names it, and the estimates are those of the peak. The warning is
   "A local maximum", and ``maximum`` is ``'local maximum'``. There are two
   exceptions. A GeneralizedF below the asymmetric Laplace, whose ``sigma`` and
   ``P`` mean nothing there, warns "No finite maximum". A GeneralizedGamma of
   failures alone, at known ages, is proven to have no maximum there, and is
   refused.

   A fit with an offset is compared in the same way with the law its family
   tends to as the offset runs to minus infinity (the Gumbel for a Weibull,
   the Normal for a LogNormal or a Gamma, the Logistic for a LogLogistic):
   on lives past the start of a window it can stop at a lower peak beside
   the first failure. It then warns of "A local maximum" too.

   So does a Gamma, a Beta or a Gompertz with a limited share and no exact
   failure, at a peak that is lower than the best law whose units all fail at
   one age or never, which none of them reaches. Data on which no law of any
   kind is more likely than that one have no best fit. They are refused where
   the search ends at no such peak.

   Truncated data are held to more. Inside its window a unit shows only a
   part of a distribution, so members far from the data can all look alike
   there. For a location and a scale, on the time (Normal, Logistic, Gumbel,
   GumbelLEV) or on its log (Weibull, LogNormal, LogLogistic), what they tend
   to as the parameters run off is one of three laws: every failure at one
   time; the failures inside each window equally likely all over it; or a
   density inside the windows that falls or rises exponentially (a power of
   the time, on the log). The best log-likelihood of the three on the data is
   worked out, and the fit is compared with it. One that is no higher is not
   the maximum: the search goes on from a member that is higher, where a look
   for one finds it, and else the fit warns "No finite maximum". One that is
   higher shows that there is a maximum, however level the likelihood looks,
   so it is not called a runaway. The ``DiscreteWeibull``, and ``Discretize``
   of the three on the log, are compared in the same way. The comparison
   takes the likelihood from formulas that hold far out, where a difference
   of two survival probabilities is rounding.

   Windows can also leave a likelihood with two peaks, and a search ends on
   one of them, which can be the lower. So after a search of truncated data
   that ends on a peak, for the same families, SurPyval looks at some 200
   other members, by the data and on the way to the best of the three laws.
   Where one is more likely than the peak, the search goes on from there: a
   LogNormal on seven units ended at a log-likelihood of -3.199, and now goes
   on to -3.179. The look takes 1 to 3 ms up to 1,000 rows. It is not made
   for a fit with an offset, ``zi``, ``lfp``, a fixed parameter or a known
   hazard ratio. Nor is it a proof: what the fit gives is the highest peak
   found, above every simpler law, not proven to be the highest.

   ``model.solution`` holds what is known of the fit's answer, apart from the
   life that the model describes. ``print(model.solution)`` says in a few
   lines what the search reached, whether a best answer exists and how many
   optima (here, peaks) are known; ``solution.optima`` lists them, the fit's
   own first. ``solution.count_optima()`` says how sure the number is:
   ``exactly 1, proven`` by a theorem that it names, or ``at least 3 found`` by
   a search, which can miss one. For a Weibull, Gumbel or GumbelLEV on
   truncated data it counts the peaks exactly, which takes from some
   milliseconds to seconds and is not done for every fit
   (:doc:`proofs/turning_count`). Where there are several,
   ``solution.compare(at=[50, 100])`` is a table with a column for each: its
   parameters, its log-likelihood and relative likelihood, whether it is
   inside the 95% likelihood region, and its B10, median, mean and survival at
   those ages. If those inside the region differ in what you need, the data
   do not settle it. Here are 200 units found failed or still running, some of
   them only in the data because they failed in a window:

   .. jupyter-execute::

    import warnings
    import surpyval as surv

    inf = float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(
            x=[[5, 5], [10, 10], [10, 10], [150, 150], [5, 250],
               [5, 250], [5, 5], [10, 10]],
            c=[-1, -1, -1, -1, 2, 2, 1, 1],
            n=[2, 20, 4, 60, 12, 7, 65, 30],
            tl=[0, 0, 0, 0, 0, 2, 2, 2],
            tr=[600, 30, 600, 600, 600, inf, inf, inf],
        )
    print(model.solution)
    print(model.solution.count_optima())
    model.solution.compare(at=100)

   The *relative likelihood* is how likely the data are under that optimum, as
   a share of the best: 0.50 is half as likely, and the 95% region of two
   parameters ends at 0.05. So the data do not rule out the second, by which
   46% live to 100 and not 8%. It is not the probability that an optimum is
   the right one.

   *Confidence bounds with several peaks.* A likelihood-ratio bound keeps
   the values that some parameters give which are nearly as likely as the
   fit's. Here those are in two ranges, one round each of two peaks.
   ``model.cb(100, method="lr")`` gives the one round the fit and warns that
   there is another. ``solution.bounds`` lists all of them, for a Weibull on
   truncated data:

   .. jupyter-execute::

    model.solution.bounds("sf", at=100)

   So with 95% confidence the share that lives to 100 is between 1% and 18%,
   or between 29% and 65%. The values between the two are ruled out, and the
   data cannot say which of the two ranges is right. ``optima`` names the
   peaks whose value is in a range, and ``checked`` says that both ends were
   shown to be ends, and every value between them to be kept. Take ``"qf"``
   for the age by which a share has failed,
   ``"ff"`` or ``"Hf"``, or ``"alpha"`` or ``"beta"``. A range can hold no peak
   at all: its parameters get more likely all the way to a simpler law that no
   Weibull is. The peaks and those laws are all that there is to start from, so
   no range is missed (:doc:`/proofs/every_range`), and where that could not be
   shown a warning says so.

   *The best of several peaks, without a search.* For a Weibull, a Gumbel, a
   GumbelLEV and a Gompertz, ``fit(..., solve=True)`` works the answer out,
   whatever the number of peaks and in any windows. It cuts the shapes into pieces, and for
   each piece works out a number that no likelihood on it passes. What is
   below a value already seen is dropped, and the rest is cut again, until
   nothing is left that could be higher by more than a millionth
   (:doc:`/proofs/solved_many_peaks`). Here are 9,140 units with seven peaks,
   the best of them at a shape of 28 million. A search ends next to it as well,
   and it hangs on the last digits of where it stopped whether it can tell that
   this is the best:

   .. jupyter-execute::

    import numpy as np

    rows = [(0, 1, 0, inf, 8100), (1, inf, 0, inf, 900)]
    for j in range(1, 8):
        size = 20.0**-j
        start, end = np.exp(-size), np.exp(9 * size)
        rows += [(start, 1, start, end, 10), (1, end, start, end, 10)]
    xl, xr, tl, tr, n = np.array(rows).T
    data = dict(xl=xl, xr=xr, tl=tl, tr=tr, n=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solved = surv.Weibull.fit(**data, solve=True)
    print(solved.params[1], solved.maximum, "within", solved.maximum_gap)

   What it gives is the proof. On most data it takes longer than a search,
   which finds the same answer: 0.2 seconds for 5 to 50 different rows where a
   search took 0.1, 0.4 to 0.8 for 200 where it took 0.06, 4 for 2,000 and 23
   for 10,000 where it took 0.1 to 0.2 (equal rows count as one). After
   about half a minute it stops, and it stops where rounding hides the rest,
   as with counts of :math:`10^9`, or for a Gumbel a window that ends at
   :math:`10^9` times the ages: the fit is then ``"not proven"``, with a
   warning that says how much higher another could be, or that nothing is
   shown of that. Peaks of the same height are all in
   ``solution.optima``. For all but the Gompertz the peaks are then counted, as
   ``count_optima()`` does, and one that had not been seen is worked out and
   listed with the others: ``print(model.solution)`` says ``exactly 7,
   proven``, ``solution.compare()`` sets them side by side, and a warning names
   those that fit as well or nearly as well. The count adds 0.1
   seconds on most data of up to 200 different rows, 0.4 for 1,000 and 4 for
   10,000. Where many rows have a ``tr`` as well as a ``tl`` it is about 0.2,
   2 and 40, and where peaks are close to each other it can take a few
   seconds on any data. Where no Weibull is found that is more likely than
   the simpler laws above, the fit is that of the search, with its warning or
   refusal, and a sentence of what is shown is added.
   For a Gompertz the shapes below 0, where the hazard falls and some units
   never fail, are in the same row as those above
   (:doc:`/proofs/solved_gompertz`). Its rate is that at the age 0. With ages
   far from 0 beside their spread that can be too large or too small for a
   number: the fit is then that of the search, and a warning says so.
   An ExpoWeibull and a GeneralizedGamma are solved for too, on data without
   truncation: at each shape there is one best answer, and the ceilings of
   :doc:`/proofs/larger_families` say what is left between the shapes. Of 60
   samples of 60 units, a quarter still running, 46 are proven to be the best
   this way, where a search proves none, in about 0.3 seconds each.
   The other 14 have no best answer, or one that is not shown, and are those of
   the search. Two answers that are as good as each other are both listed.
   ``solve=True`` is refused where only a search finds the answer: for most
   other distributions, with an offset (but for the Weibull below), ``lfp`` or
   a fixed parameter. Without
   it nothing changes, and ``model.maximum_check()`` uses the same method on
   request.

   *A Weibull with an offset.* Where the first failure is at a known age its
   likelihood has no highest point: with a
   shape below 1 it rises without limit as the offset closes on that
   failure. What can be found, and proven, is every peak, and that nothing
   with a shape of 1 or more is above the highest of them
   (:doc:`/proofs/offsets_mixtures`, Theorems 8 to 11b). ``fit(...,
   offset=True, solve=True)`` does that for data with any censoring and no
   truncation, and for failures and units still running with late entry
   (``tl``):

   .. jupyter-execute::

    x, n = [10, 11, 17.6, 21.6], [1, 66, 93, 45]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        solved = surv.Weibull.fit(x, n=n, offset=True, solve=True)
    print(solved.solution)
    print(solved.solution.compare())

   The offsets are cut into pieces. On each, the best scale and shape are
   followed, with a bound on how far they can move, which shows that the
   likelihood only rises there, only falls, or has one peak. Two laws are at
   the edges: a shape of 1 with the offset at the first failure, and a shape
   that grows without limit while the offset runs to minus infinity, which is
   a ``Gumbel``. Where the highest peak is above the best of both,
   ``solution.best_of`` names the shapes of which the fit is proven the best.
   Where it is not, a warning names the law that is better, and where there
   is no peak at all the refusal does.

   Where units were only looked at now and then, the first failure is known by
   an age alone. The likelihood then falls without limit as the offset closes on
   that age, so there is a best answer over every shape, or none but the
   ``Gumbel``, and ``solve=True`` proves which:

   .. jupyter-execute::

    looks = [[20, 22], [22, 24], [24, 26], [26, 28], [28, 30], [30, 32]]
    solved = surv.Weibull.fit(looks, n=[3, 8, 9, 6, 3, 1], offset=True, solve=True)
    print(solved.solution)

   With late entry the peaks with a shape of 1 or more are found and counted;
   there can be others with a shape below 1, and ``solution`` says so.

   It takes about 0.6 seconds on 5 to 30
   different ages, where a search takes 0.3, and 3 seconds on 1,000. After a
   search ``model.maximum_check()`` and ``solution.count_optima()`` say the
   same on request.

   A fit without ``solve=True`` looks for a higher peak as well. It reads the
   slope of the likelihood at some 50 offsets, from far below the data to
   close to the first failure, each with its best scale and shape, and goes to
   the highest peak that it sees. The highest can be a narrow one next to the
   first failure, which a search from farther out passes by: of 17 data sets
   with two peaks or more, made for the purpose, the search alone stopped
   short on 11, and with the look on none. It takes some 10 to 20 milliseconds on up to 300
   ages. Two peaks between the same two offsets are not seen, so nothing is
   claimed of it.

   An offset fit on lives entered late (``tl=``) can have two peaks too. A
   life counts by its survival past its entry time :math:`t_l`, and that is
   1 once the offset is beyond :math:`t_l`: the likelihood has a kink there,
   and can have a peak on each side. So the likelihood is also read at
   offsets on the other side of the entry times from the answer's, the other
   parameters at their best for each, and where it is higher at a peak
   there, the fit is searched again from it. (A search used to stop at
   whichever peak it came to, "verified": the lower one for 9 of 528 random
   fits, by up to 0.5 in deviance, and for 75 of 377 to evenly spaced lives
   with a shape near 1.) This takes about half of the fit's time again. A
   higher likelihood towards the family's limit, as the offset runs to
   :math:`-\infty`, is no peak, and such a fit stays where it is.

   For a Weibull seen in windows, which is right truncation (``tr=``) or late
   entry beside ranges, the peaks are not counted. There
   ``model.maximum_check()`` covers every offset before the first failure and
   every shape of 1 or more with cells, and works out the most that the
   likelihood can be on each, at any scale. It says whether the fit is the best
   of these to within a millionth, names the limit that is better than all of
   them where there is one (a Gumbel, an Exponential from the first failure on,
   or a law within the windows as the scale runs off), or says that it was not
   settled in the work allowed. It takes about a second for 20 rows, and a few
   for 100. A fit whose search ran off or ended without a peak is taken
   to that best one where it has a shape above 1
   (:doc:`/proofs/offsets_mixtures`, Theorems 11c to 11h).

   An offset running onto the first failure where the density at its
   origin is infinite (a Weibull, Gamma or LogLogistic shape below 1) is
   no maximum either: the likelihood is unbounded there. Data without
   truncation give it no way back, since with such a density every term
   of the likelihood rises as the offset moves up. A rung that gets there
   ends the ladder, and so does the first rung stopping on its way there
   (its line search failing on the steepening rise) with the offset moved
   up from its start: the ladder ends with the offset on the first
   failure, and the fit warns "No finite maximum" and recommends
   ``how='MPS'``. The remaining rungs used to follow it into the corner,
   in 5,000 to 15,000 likelihood evaluations (2-8 s), and ended
   "unverified", "MLE Failed" or "No finite maximum" as the last of them
   happened to stop. (An interior maximum, where there is one, has a shape
   above 1, since below 1 the likelihood rises with the offset
   everywhere. Where one start of a fit, the default or one given with
   ``init``, finds a verified maximum and another runs into the corner,
   the maximum is kept.)

   A parameter bounded at both ends -- a limited-failure :math:`p`, a
   zero-inflation :math:`f_{0}` -- reaches its bound in floating point long
   before its :math:`u` reaches infinity: :math:`p` is exactly 1 once
   :math:`u` passes about 190. There the likelihood no longer depends on
   :math:`u`, its gradient and curvature in it are zero or rounding, and the
   test of the gradient and Hessian says nothing about it. Such a parameter
   is judged on its bound instead: it is a maximum there when the likelihood
   (the other parameters as fitted) does not rise as it moves off the bound
   by more than the same tolerance, per observation, and the other
   parameters must pass the test without it. Where the likelihood rises off
   the bound at all, the fit is also started with that parameter at the
   middle of its range, and the better answer kept. Without this, a Weibull
   with ``lfp=True`` fitted to monthly return counts of a 3% defective
   sub-population ran :math:`p` to 1 and reported a verified maximum 3.8
   below the one at :math:`p = 0.059` (#579).

   Before BFGS runs, the search is
   rescaled coordinate by coordinate, each :math:`u` divided by the magnitude
   of its starting value, and the objective is divided by the number of
   observations. That does not move the optimum, but it makes the convergence
   test mean the same thing whether your data are measured in hours or
   seconds, and for ten observations or a million. A starting value near zero
   cannot set its own unit, so each coordinate has a floor that suits the
   space it is searched in: 1 for a bounded parameter, whose :math:`u` is
   (for values near the bound) the log of its distance from the bound and so
   already in relative units, and the data's standard deviation, capped at
   1, for an unbounded one, whose :math:`u` is the parameter itself, in the
   data's units. The result is that fits are *equivariant* under a change of
   units, in either direction: fitting :math:`k x` gives the fit to :math:`x`
   with every scale or location parameter multiplied by :math:`k` (a rate
   divided by it, a log-location shifted by :math:`\ln k`) and every shape
   parameter unchanged -- to five significant figures or better for any
   :math:`k` from :math:`10^{-4}` to :math:`10^{5}`. MPS, MSE and MOM search
   the same way, dividing by the objective's starting magnitude instead:
   their objectives are dimensionless, so that magnitude does not change with
   the data's units. Offset fits are equivariant too: their start and their
   search (step 3) are in the data's units, and the offset itself is
   multiplied by :math:`k`.
5. **Checks.** Before an MLE search, SurPyval refuses data whose likelihood
   is proven to have no maximum, and says why. :doc:`Proof Record` lists what
   the data need, for every model, with data on either side of each condition.
   An MLE fit refuses data that
   a single failure time explains completely -- an exact value at 0.5 and a
   value known only to be below 1, or the intervals :math:`(1, 3]` and
   :math:`(2, 4]` -- for the families that can concentrate on one point (a
   location or scale with a free shape, or any of them with an offset): a
   distribution ever more concentrated there explains the data ever better,
   and the fit used to return wherever the search stopped (a Weibull
   :math:`\beta` of 396, a Normal :math:`\sigma` of
   :math:`5 \times 10^{-324}`).

   For the Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel,
   GumbelLEV, Gamma, Beta, Gompertz and DiscreteWeibull (and a
   ``Discretize`` of them), with no offset, limited failure population, zero
   inflation, fixed parameter or truncation, two tests on the data decide:

   - *One failure time.* Read each row as the range of failure times it
     allows. If the latest start is not after the earliest end, one time
     explains every row and there is no maximum. Intervals that only touch,
     such as :math:`(1, 3]` and :math:`(3, 5]`, are refused too, and ages
     that differ only by rounding count as the same: one part in
     :math:`10^{12}`, or, for the Normal, Logistic, Gumbel and GumbelLEV,
     only the last digits that a double holds. Those four are placed freely
     along the ages, so how far the ages lie from 0 says nothing.
   - *Left and right censored rows only.* The units found failed must have a
     higher mean log age than those found working (the mean age itself for
     the Normal, Logistic, Gumbel and GumbelLEV, and the mean of
     :math:`\log(x / (1 - x))` for the Beta). Otherwise the likelihood keeps
     rising as the distribution flattens towards the same chance of failure at
     every age.

   There is a maximum exactly when both tests pass. So one failure at 100 with
   units still running at 40 and 150 has a best Weibull, and is fitted. The
   Gompertz has no such test for left and right censored data. It has a
   maximum where the share found failed at the youngest age is below the share
   over all ages, and none where the share found failed up to an age is never
   below it. In between, the fit runs, and reports "no finite maximum" unless
   it is more likely than the best such flat law.

   Some families turn into a simpler law as their parameters run off, and
   have a maximum where the likelihood rises from that law. An MLE fit works
   the slope out from the data, and a refusal names the law:

   - The BirnbaumSaunders has two: half of the units never fail, or half fail
     at once. It also needs the first test above.
   - The InverseGaussian tends to an infinite mean where too many units
     outlasted the failures. It needs the first test too.
   - The NegativeBinomial tends to a Poisson of :math:`x - 1` (on complete
     data, where the variance is not above the mean of :math:`x - 1`), and
     the BetaGeometric to a Geometric. Both also tend to a law whose units
     fail at 1 or never.
   - The Exponential and Rayleigh need a failure, and a unit that lasted past
     age 0. A Hypoexponential with two stages, on exact failures and running
     units, needs one failure.
   - Counts that are all 0 have no best Poisson, nor values that are all 1 a
     best Geometric, but they are fitted, with a warning: the estimate stands
     for a mean of 0 (a chance of 1), and the bound on its other side is
     right (``param_cb('mu', method='exact')``).

   Where the slope does not settle it, the fit runs and reports "no finite
   maximum" unless it is more likely than the simpler law.

   One option at a time (or ``lfp`` with ``zi``), without truncation, changes
   what the data must show:

   - With ``lfp=True`` and an exact failure, for the first seven families, the
     Gamma, the Beta and the Gompertz, one failure time must not explain every
     unit that failed: those still running may never fail. Then there is
     always a maximum. An Exponential and a Rayleigh need a failure, and with
     left and right censored rows only what the Gompertz needs above. For the
     first seven, with no exact failure the fit must instead beat the best law whose units
     fail at one age or never, which can be the same chance of failure at
     every age. If no law of any kind beats that one, the data are refused.
     So are data seen at only one or two ages: a whole curve of parameters
     fits them equally well, and there is no single best answer.
   - With ``zi=True``, for the Weibull, LogNormal and LogLogistic with an
     exact failure above 0, one failure time must not explain every row that
     cannot be a zero (left censored rows, and intervals from 0, can). Where
     no row but the zeros can be one, the zeros say nothing of the rest: the
     other rows need what they would without them, for every continuous family
     above, and with ``lfp=True`` too. Without an offset, some unit that did
     not fail at 0 must have been seen from the start (without a ``tl``):
     a unit that entered late is counted given that it had passed 0, so with
     none but zeros seen from the start their share would run to 1. Give it
     with ``fixed={'f0': ...}`` then.
   - With ``offset=True`` an Exponential or a Rayleigh needs a unit that
     lasted beyond the first failure, a Gompertz two distinct failure times,
     and an InverseGaussian on complete data at least three failures for each
     one at the first failure time.
   - With the spread fixed (``beta`` or ``sigma``), one unit must have failed
     and one lasted past some time. With the position fixed (``alpha`` or
     ``mu``), the fixed value must not itself explain every row, and where
     every row is left or right censored the chance of failure must rise
     with age about it.

   A unit whose time is kept in several rows (start-stop rows: ``x`` the stop
   and ``tl`` the start) is truncated in name only: the chance of lasting to a
   start cancels that of the row still running there. Where every start above
   0 meets such a row, and there is no ``tr``, an MLE fit is judged as that of
   the untruncated data it is, by the tests above. The model keeps the rows as
   given: its AIC, BIC, likelihood-ratio and Wald bounds are those of the units
   in one row each, while the bootstrap draws rows and the goodness-of-fit tests
   take each row from its entry. (Weighted rows are not joined; nor are those of
   a Normal, Logistic, Gumbel or GumbelLEV with a start at 0, which is late for
   them: leave the first ``tl`` of each unit at ``-np.inf``.)

   With truncation, an MLE fit of the first seven families above (Weibull to
   GumbelLEV) and the DiscreteWeibull, and of a ``Discretize`` of them, reads
   the rows and their windows. There is a maximum where four things hold: some
   unit without a left truncation is known to have been running at some time;
   some unit without a right truncation is known to
   have failed by some time; some unit is known to have been running at one
   time and to have failed by another (an exact failure is), in a window that
   is open on one side at least; and no single time explains every row. Three
   failures at 1 and two units that entered at 1 and still run at 5 are
   fitted, for instance, though they have one failure time between them:

   .. jupyter-execute::

       import surpyval as surv

       model = surv.LogNormal.fit([1, 5], c=[0, 1], n=[3, 2], tl=[0, 1])
       print(model.params.round(3), model.maximum)

   .. jupyter-execute::
       :hide-code:
       :hide-output:

       assert model.maximum == 'verified'
       assert (model.params.round(3) == [0.695, 1.362]).all()

   Rows that prove that there is none are refused: one time explains them all,
   with an exact failure at it or some room about it (under a window, ranges
   that only touch at a time prove nothing); or no unit is known to have failed
   between two times, no window has both ends, and the units without a window
   all had failed, or were all running, so that a distribution spread ever
   wider explains every row. So are, for a Weibull, LogNormal, Normal and Gumbel, units that all
   entered late, failed or still running, whose failures came early: with
   :math:`y` the age (its log for the first two) and :math:`y_l` the entry,
   where the failures' mean :math:`y` is below
   :math:`\sum(y^2-y_l^2)/(2\sum(y-y_l))` over all the units, the middle of the
   time watched. A law whose hazard is constant in :math:`y` then explains the
   data better than any member of the family, all of which tend to it as they
   spread out. Where the mean is above it there is a maximum, and no fit says
   otherwise, but where it is only just above, the maximum is far out and
   hardly higher than that law, and a fit that stops short of it warns that its
   parameters can be far from the best. (And a failure exactly at its own right truncation can raise the
   likelihood of some families without end, a GumbelLEV, a GeneralizedGamma or
   a Uniform among them: such data are refused too.) Units all seen through
   one window (one ``tl``, or none, and one ``tr``, or none) and looked at
   once, at one age, are refused as without a window, for every family of two
   parameters that is refused there (but a BetaGeometric with a ``tr``): the
   fit is as good on a whole curve of parameters, and there is no single best
   answer. Where the rows prove none
   of these, the fit runs, and is held to the laws of step 4. With a limited
   failure population or zero inflation the count below is passed over where
   the rows that neither can explain have the four properties: all but the
   units still running without a right truncation, and all but the zeros and
   the units found failed without a left one. A Gamma, Beta, BirnbaumSaunders
   and InverseGaussian are refused where a single time explains every row, or
   the units were all looked at once as above, and fitted otherwise. A Gompertz
   is fitted where no single time does and some unit without a right truncation,
   running after its entry, is known to have failed by a later time.

   Every other fit (another family, two options at once, an option or truncated
   data not named above, or MPS, MSE and MOM) needs at least as many distinct
   non-right-censored values as free parameters. Fixing a parameter needs one
   fewer. After fitting, a non-finite parameter is never
   returned (SurPyval raises a ``ValueError`` instead). If every optimiser
   fails SurPyval warns ("MLE Failed; returning the optimiser's starting point
   ...") and returns the starting point, which for many distributions is the
   probability-plot fit; if the answer kept is not verifiably a maximum it
   warns ("did not reach a verified maximum", with the optimiser's loss of
   precision as the reason where it reported one). The optimiser that found the answer is recorded in
   ``model.optimizer`` (``'closed-form'`` for the exact solutions above),
   and what it reached in ``model.maximum``: ``'verified'`` (the most that any
   others can be better by was worked out, or the answer is exact), ``'not proven'`` (the answer passes these checks, and SurPyval has
   no proof that no other parameter values fit better),
   ``'local maximum'`` (the likelihood is higher elsewhere: the fit warned
   that a limit of the family fits better, or, with an offset or a mixture,
   the likelihood has no highest point), ``'unverified'`` (it warned that it
   is not verifiably a maximum)
   or ``'no finite maximum'`` (it warned "No finite maximum"). Where a fit
   ends so though a best answer is shown to exist (``model.maximum_exists``),
   it is made again from other starts. If none ends higher it is
   ``'unverified'``, and its Wald bounds are ``nan``: the best may be hardly
   better than the limit, or was not found. A fit
   by another method, or a model built with ``from_params``, has
   ``'not applicable'`` (a fit by spacings that is proven to have the highest
   product of them has ``'verified'``). ``fit_best`` reads it to set such fits aside.
6. **Proof.** For the common families the fit is then proven to be the
   maximum, over every parameter value there is (`Proof of the maximum`_).
   A fit that is more than :math:`10^{-6}` short of it in log-likelihood is
   taken there by Newton's method first.

Proof of the maximum
^^^^^^^^^^^^^^^^^^^^

A zero gradient and a log-likelihood that curves down say that a fit is at *a*
peak, or on a stretch so flat that it passes for one. For many models more can
be shown, because their log-likelihood is *concave* in the right coordinates.
For a Weibull these are :math:`b = \beta` and :math:`a = -\beta \ln \alpha`: the
standardised log life :math:`z = a + b \ln x` is linear in them, an exact
failure adds :math:`\ln b + z - e^z` (and a constant), and every other row adds
the log of the probability of a range, which is concave in its two ends taken
together [Prekopa1973]_.

A concave function lies below each of its tangent planes, everywhere, and that
gives the proof:

- **A ceiling.** Take the tangent planes at a few points close around the fit,
  one more than there are parameters. Whichever way the parameters move, one
  of the planes falls. So the lowest of them has a highest point, and no
  parameter values have a higher log-likelihood than that.
- **There is a maximum.** The log-likelihood can be as high as at the fit only
  where every plane is: inside a small triangle around the fit (for two
  parameters). Where all its corners are valid laws, with a scale above 0, the
  triangle is a closed and bounded part of the parameter space, on which the
  log-likelihood is continuous. So it has a highest point, and it is in there.
  (On the edges of the parameter space a log-likelihood has to be closed as
  well as concave: its value there is what it tends to. The triangle keeps
  away from them.)
- **There is only one.** The log-likelihood is strictly concave there, so no
  search can have stopped at a lower peak.

The most that the fit can be short by is ``model.maximum_gap``, at most
:math:`10^{-6}`. A fit that is short by :math:`d` has each estimate within
about :math:`\sqrt{2d}` standard errors of the best one, here 0.0014, whatever
the sample size. For a fit with weights ``w`` the :math:`10^{-6}` is asked with
the weights scaled to a mean of 1, so that their size does not decide the word,
and ``maximum_gap`` is in the units of ``neg_ll()``, which has the weights as
given: at most :math:`10^{-6}` times their mean. The planes are placed by their
slopes alone, never by subtracting one log-likelihood from another, so the
proof is as sharp for a billion units as for ten.

.. jupyter-execute::

    from surpyval import Weibull

    model = Weibull.fit([90, 100, 40, 150], c=[0, 0, 1, 1])
    print(model.maximum, model.maximum_gap)

``"verified"`` means that the ceiling was worked out for this fit: how far any
other values can be above it. For some models the argument behind the ceiling
is a written theorem, for others it is still to be written out, and
``model.maximum_check()`` says which. :doc:`Proof Record` lists it for every
model, kind of data and measure: whether there is a best answer at all, whether
the fit is shown to be it, and by which theorem or argument.

The growth models have a proof of another kind, as their log-likelihood can have
two peaks. With the scale at its best it is a convex function less a convex
function of the shape, so on any range of shapes it lies below a straight line.
Ranges that cover every shape, each with its line no higher than the fit, are a
ceiling whatever the number of peaks. *Two* curves can then be the best: where
21 failures are counted between 1 and 3 in one system, and 50 by 5 in another,
two different ``GoelOkumoto`` curves are equally likely, and
``model.maximum_check()`` gives the other one.

A fit that is not ``"verified"`` can still be known to have a best answer:
``model.maximum_exists`` is then ``True``. It is ``False`` where there is shown
to be none, and ``None`` where neither is known.
``model.maximum_check()`` gives the reason, and where a model has a proof that
is too slow for every fit, it makes it:

.. jupyter-execute::

    from surpyval import DiscreteWeibull

    model = DiscreteWeibull.fit(
        [40, 90, 100, 120, 150, 170], c=[0, 0, 0, 1, 0, 1], tl=20
    )
    print(model.maximum, model.maximum_exists)
    print(model.maximum_check())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert (model.maximum, model.maximum_exists) == ("not proven", True)
    assert model.maximum_check().status == "proven"

A Normal or LogNormal fitted to failures and running units, of which some were
first watched at a late age, has a log-likelihood that is not known to be
concave. But it has *one peak* at most: for each :math:`\sigma` there is one best
:math:`\mu`, and along these the log-likelihood can only turn from rising to
falling, once. So a point where the slope is zero is the maximum, and the proof
is that there is one beside the fit. On a small circle around it (in standard
errors) the slope points inwards all round, by more than all rounding, which it
cannot do without being zero somewhere inside. Where the ages span less than a
thousandth of :math:`\sigma` the slope is only rounding, and nothing is proven.

**A ceiling over one number.** A Gamma with censored rows is a concave function
in its shape :math:`k` and :math:`k` times the log of its mean, but for a known
function of :math:`k` alone. With at least as many exact failures as censored
rows the failures make up for that, and planes prove the fit. With fewer, take
at each :math:`k` the best value over the rest: less the known function it is
concave in :math:`k`, so its values at a few dozen shapes bound it between them.
No parameter values are then above that ceiling, though the likelihood need not
be known to have one peak. The same holds of a ``GammaAFT`` and the other
regressions of a Gamma's life, of a Gompertz with any censoring and late entry
(whose likelihood can have two peaks: the ceiling tells the higher one), and of
an InverseGaussian with left censored or interval rows, each with a number and a
known function of its own. For a Beta with censored rows and failures at two
different ages the ceiling is over triangles in its two shapes. It takes from 5
to 30 milliseconds. Some samples need more work than a fit is given: a Beta's
from some hundreds of censored rows, a Gamma regression's from some two
thousand, and those of many thousands of units that were all looked at once. For
a single sample ``model.maximum_check()`` goes on.

For the cure regressions the coordinates are the latency's natural parameters
and one number that takes in the share: a unit still running then adds the log
of one less an integral of an exponential, which is concave. A Weibull has them
at each shape, and the shapes are covered by ceilings over ranges of them.

A fit with a parameter ``fixed`` is proven in the others, where the fixed value
is a linear equation in the coordinates (always, for the Weibull, LogNormal,
LogLogistic, Normal, Logistic, Gumbel and GumbelLEV; never by the one peak, nor for the regressions with a
share or a ``Distributional``, nor for the rate of a ``GammaAFT``). An exact
formula, such as the Normal's on complete data, is its own proof, and its
``maximum_gap`` is 0. So are, among the other models, a ``CrowAMSAA`` fit to
exact failures seen from age 0, a constant rate that changes at a given time,
``JelinskiMoranda``'s best whole number of faults, and a ``WienerProcess``
without stresses. A model fitted a cause (or a transition) at a time is proven
where each of those fits is, and its ``maximum_gap`` is the sum of theirs.

**Zeros and a limited share.** With one of these the log-likelihood need not be
concave, and it can have two peaks. The proof is another one.

- *Zeros* split off: their best share is their part of the units that were seen
  from the start, and the rest is the fit without them, with its proof.
- *A limited share* :math:`p`: a running unit adds :math:`\ln(1 - p F_b(c))`,
  which lies below its tangent in :math:`\ln (p F_b(c))`. For the Normal,
  LogNormal, Gamma, Beta, InverseGaussian, Exponential and Rayleigh, with
  failures and running units, what that leaves above the log-likelihood is
  concave and touches it at the fit, so there is one peak, and planes prove it.
- For the others, and other censoring, the pairs :math:`(a, b)` that matter are
  cut into triangles. On each a plane lies above the log-likelihood at every
  :math:`p`. A triangle is done where the highest corner of its plane is no
  higher than the fit, and is halved where it is not. Next to the fit the
  log-likelihood is concave, and planes do. If a higher member turns up on the
  way, the search goes on from there. It usually takes 10 to 30 milliseconds,
  and mostly saves more, as a fit that is proven needs no other starts. The
  proof is given up after some thousands of triangles, and is not tried with more
  than some 3,000 different ages: the fit is then ``'not proven'``.

A share that is ``fixed`` leaves a proof if it is that of the zeros.

For everything else the log-likelihood is not concave, or not known to be: with
an offset or a known hazard ratio, a limited share with truncation, for mixtures and
frailty, for the GeneralizedGamma with censoring, the
ExpoWeibull and the GeneralizedF, for most other truncated data, for
the other regressions, and for the other recurrent event, degradation, joint and
copula models whose fit is a search. Some of these do have two peaks. There the fit is only
checked where the search stopped: ``maximum`` is ``'not proven'`` (or
``'local maximum'``, as in step 5), and
``maximum_gap`` is ``None``. That is no fault of the fit, and nothing else about
the model changes with it: the same bounds and tests are offered, and
``fit_best`` ranks it as it does a proven fit.

On data that have no maximum [Silvapulle1986]_ there is no proof, and the fit is not
``'verified'`` even where its gradient is as good as 0. Units found failed by 10
and 30, and one still working at 20, are such data: the flatter the Weibull, the
better it fits. Where every unit was looked at once, all at one age, a whole
curve of laws shares the best value, so there is no *single* maximum, and no
proof either.

Offsets (threshold parameters)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Many lifetimes cannot begin at zero: a part is guaranteed to survive its
burn-in, a material has a minimum strength. An *offset* (or threshold, or
location) :math:`\gamma` shifts a distribution supported on
:math:`[0, \infty)` so that it starts at :math:`\gamma` instead:

.. math::

    F(x) = F_{b}(x - \gamma), \qquad f(x) = f_{b}(x - \gamma), \qquad x > \gamma,

where :math:`F_{b}` and :math:`f_{b}` are the CDF and density of the
un-shifted, *base* distribution (the subscript :math:`b` is used for the
base distribution throughout the next three sections). This is
how the "three-parameter Weibull" or "two-parameter exponential" are built:
``offset=True`` adds :math:`\gamma` as one extra parameter. Every term of the
likelihood simply uses :math:`x - \gamma` (and truncation bounds are shifted
the same way), and :math:`\gamma` is constrained to lie below the smallest
observation. Offsets only make sense on a half-line support: a distribution on
the whole real line (Normal, Gumbel, Logistic) is already free to move, and one
with a bounded support (Beta) would stop being a member of its family if only
one end moved -- use ``Beta4`` to estimate both ends instead. Offsets are
also a continuous-time idea: the discrete lifetimes below count cycles from
one, and ``offset=True`` is not supported for them.

An offset is available with every estimation method, and each handles it in
its own way (MPP by maximising the straightness of the plot, MOM with the
binomial expansion above, MPS and MSE by shifting the data). But threshold
parameters are statistically awkward. :math:`\gamma` trades off against the
shape and scale, so the likelihood is flat along a ridge, and for shapes that
make the density infinite at the origin (a Weibull with :math:`\beta < 1`)
the likelihood grows without bound as :math:`\gamma` approaches the smallest
observation -- the MLE is then not even defined. This is where MPS, below,
earns its place.

That is so on *any* data whose first failure has an exact age (and no unit was
found failed by then), since the fit may choose such a shape: for the Weibull,
Gamma, LogLogistic, LogNormal, BirnbaumSaunders, ExpoWeibull, GeneralizedGamma
and GeneralizedF the likelihood with an offset has no highest point at all.
What the fit reports is the peak away from that spike, where there is one. It
is the usual estimate, but it is a *local* maximum, and ``model.maximum`` says
so (``'local maximum'``). So does the printout. Nothing warns, and nothing is
wrong with the data. (The offset of an Exponential, a Rayleigh or a Gompertz
does no such thing.)

The regularity conditions behind the Wald approximation can fail for a
threshold too, so SurPyval holds :math:`\gamma` at its estimate when it computes
the Wald bounds of the other parameters. For :math:`\gamma` itself use
``param_cb('gamma', method='lr')``; it has a Wald bound only where they hold
(a Weibull, Gamma or LogLogistic with a shape above 2, and a LogNormal).

Limited failure populations
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Sometimes only part of a population can fail from the cause being studied: a
defect affects only the units that carry it, a disease only those susceptible.
No matter how long we wait the failure curve levels off below one. A *limited
failure population* (LFP), or *defective subpopulation*, model captures this
with a proportion :math:`p` of units that are susceptible [Meeker1987lfp]_:

.. math::

    F(x) = p\,F_{b}(x), \qquad R(x) = 1 - p + p\,R_{b}(x), \qquad f(x) = p\,f_{b}(x).

As :math:`x \to \infty` the survival levels off at :math:`1 - p`, the fraction
that never fails. The likelihood is built from these functions exactly as
before: an observed failure contributes :math:`\ln p + \ln f_{b}(x)`, a
survivor :math:`\ln(1 - p + p R_{b}(x))`. The last term is the heart of the
model: a unit still running at the end of the test is *either* a susceptible
unit that has not failed yet *or* one that never will, and the likelihood
weighs both possibilities.

``lfp=True`` adds :math:`p` as a parameter. Two cautions. First, :math:`p` is
only identifiable if the data are followed long enough for the failure curve
to be seen levelling off; with short follow-up a small :math:`p` with a short
life and a large :math:`p` with a long life explain the data equally well.
How long is long enough? The units still running say nothing of :math:`p` by
themselves; it is known only through the shape of the ages of those that failed.
Where 30% of the susceptible units have failed by the end of the test and
:math:`p = 0.5`, it takes about 4,500 failures of a Weibull before a 95%
interval for :math:`p` can be expected to end below 1; where 90% have, about 50.
The trade-off also shapes the likelihood surface. When the failures seen so
far are only the start of a slowly rising curve, :math:`F_{b}(x) \approx
(x/\alpha)^{\beta}` for a Weibull with a huge :math:`\alpha`, and
:math:`p F_{b}(x) \approx p\,\alpha^{-\beta} x^{\beta}` depends on
:math:`p` and :math:`\alpha` only through one combination. The likelihood then
has a long, nearly flat ridge on which the curve never levels off, and an
optimiser started on it can stop there. On Meeker's integrated-circuit data
(``surpyval.datasets.load_meeker_lfp``, 28 failures among 4156 units on a
1370-hour test) the default start is on that ridge and, on its own, stops at
:math:`p = 0.116` with a negative log-likelihood of 302.9, while the real
maximum, almost ten log-likelihood units better, is at :math:`p = 0.0067` with
a curve that does level off. That is why SurPyval starts an LFP fit from more
than one point (step 2 above) and keeps the better; the
:doc:`Parametric SurPyval Modelling` notes show both.

Second, because the model is written through its likelihood, only MLE can fit
it. Two consequences worth knowing: any quantile at or above :math:`p` is
infinite, because that proportion of units never fails; and for the same
reason the mean lifetime, ``mean()``, is infinite (as are ``var()`` and
``moment(n)``). ``mean(defective=True)`` is the *defective* mean
:math:`p\,E[X_{b}]` (plus the offset, if any, inside the expectation), in
which a never-failing unit contributes nothing. Neither is the mean life of
the susceptible units, which is the mean of the base distribution,
:math:`E[X_{b}]`.

Zero inflation
^^^^^^^^^^^^^^

The mirror image of units that never fail is units that have failed before we
start: dead on arrival, broken in shipping, seeds that never germinate. A
continuous distribution gives zero probability to failing at exactly zero, so
these units need their own mass. A *zero-inflated* (ZI) model puts a
proportion :math:`f_{0}` of the population at :math:`x = 0`. With both
features the general form SurPyval uses is

.. math::

    F(x) = f_{0} + (p - f_{0})\,F_{b}(x - \gamma), \qquad
    R(x) = 1 - f_{0} - (p - f_{0})\,F_{b}(x - \gamma),

so :math:`p` is the total proportion that ever fails (including the
:math:`f_{0}` that fail at once) and :math:`p - f_{0}` is the proportion that
fails from the continuous distribution. Without LFP, :math:`p = 1`; without
ZI, :math:`f_{0} = 0`; without an offset, :math:`\gamma = 0`. In the
likelihood, each observation at exactly :math:`x = 0` contributes
:math:`\ln f_{0}`, and every other observed failure
:math:`\ln\left[(p - f_{0}) f_{b}(x - \gamma)\right]`. So that ``df`` gives
the likelihood's terms, ``df(0)`` of a zero-inflated model is the mass
:math:`f_{0}` itself, a probability rather than a density;
``df(x, continuous=True)`` is the continuous part alone, which integrates to
:math:`p - f_{0}`. The zero mass sits at zero even for an offset model, and
nothing fails before zero. A unit known only to have failed by :math:`t`
(left censored at :math:`t`, or an interval :math:`[0, t]`) may have failed
at zero, so it contributes :math:`\ln\left[f_{0} + (p - f_{0})
F_{b}(t - \gamma)\right]`, the mass included (Moulton and Halsey 1995;
Braekers and Grouwels 2016); an interval that opens above zero leaves the
mass out. A left truncation at or below zero truncates nothing (see
:doc:`Conventions`). ``zi=True`` requires a distribution whose support starts at
zero, and like LFP it can only be fitted by MLE.

Discrete distributions
^^^^^^^^^^^^^^^^^^^^^^

Everything so far has assumed that time is continuous. Many lifetimes are
counts instead: the number of cycles, demands or inspections until failure.
For a lifetime :math:`T` on the integers the functions change meaning slightly,
and it is worth being precise because the continuous intuition misleads here:

- ``df`` is the probability *mass* :math:`P(T = k)`, not a density;
- ``sf`` is :math:`R(k) = P(T > k)`, so ``ff`` is :math:`P(T \leq k)`;
- ``hf`` is the discrete hazard :math:`h(k) = P(T = k) / R(k - 1)`, the
  probability of failing on cycle :math:`k` given survival of the first
  :math:`k - 1`; it is a probability, never more than one;
- ``Hf`` is still :math:`H(k) = -\ln R(k)`, which is *not* the sum of the
  discrete hazards: :math:`H(k) = -\sum_{j \leq k} \ln(1 - h(j))`.

.. jupyter-execute::

    k = np.arange(1, 6)
    p = 0.2   # a Geometric lifetime: each cycle fails with probability 0.2
    G = surv.Geometric

    print("P(T = k)          :", G.df(k, p))
    print("h(k)              :", G.hf(k, p))
    print("P(T = k)/R(k - 1) :", G.df(k, p) / G.sf(k - 1, p))
    print("H(k)              :", G.Hf(k, p))
    print("cumsum of h(k)    :", np.cumsum(G.hf(k, p)))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(G.hf(k, p), G.df(k, p) / G.sf(k - 1, p))
    assert np.allclose(G.Hf(k, p), -np.log(G.sf(k, p)))
    assert not np.allclose(G.Hf(k, p), np.cumsum(G.hf(k, p)))

The likelihood follows directly: an exact failure on cycle :math:`k`
contributes :math:`\ln P(T = k)`; a unit still working after cycle :math:`k`
(right censored) contributes :math:`\ln P(T > k)`; a left-censored one
:math:`\ln P(T \leq k)`; and an interval :math:`(a, b]` contributes
:math:`\ln\left[F(b) - F(a)\right] = \ln P(a < T \leq b)`. Truncation divides
by the probability of the window exactly as before.

MLE, MSE and MOM all work for the discrete distributions. For the
Beta-Geometric, whose moments are infinite unless the shape :math:`a` exceeds
the moment's order, MOM solves the two moment equations in closed form; a
solution exists only when the sample is more dispersed than a Geometric with
the same mean (the Beta mixing can only add dispersion), and SurPyval raises a
``ValueError`` otherwise. MPP does not work for any of them, since a
step-shaped CDF cannot be linearised, and MPS does not either: spacings are
increments of a continuous CDF, and repeated integer values make them
degenerate. The Geometric, Negative Binomial, discrete Weibull, Beta-Geometric
and discretised continuous distributions live on :math:`\{1, 2, \dots\}`, so
the value zero is free to carry a zero-inflation mass; the Poisson and Binomial
include zero in their support and so cannot be zero inflated.

Some models are simple enough to need no optimiser at all, and have their own,
narrower ``fit``:

- **Bernoulli**, a single pass/fail outcome with :math:`P(X = 1) = p`, and
  **FixedEventProbability**, a probability :math:`p` of the event with no
  time axis: :math:`\hat{p}` is the (count-weighted) proportion of ones.
- **Binomial**, the number of events in a known number of trials :math:`m`:
  :math:`\hat{p} = \sum_{i} n_{i} x_{i} / (m \sum_{i} n_{i})`.

  For these three the bounds on :math:`p` come from the :math:`k` events in
  :math:`N` trials. By default they are exact (Clopper and Pearson): the
  lower bound is the :math:`\alpha` quantile of
  :math:`\mathrm{Beta}(k, N - k + 1)` (0 when :math:`k = 0`) and the upper
  the :math:`1 - \alpha` quantile of :math:`\mathrm{Beta}(k + 1, N - k)`
  (1 when :math:`k = N`). With :math:`k = 0` the upper bound is
  :math:`1 - \alpha^{1/N}`, the success-run bound.
- **ExactEventTime**, an event known to occur at a single time :math:`T`,
  estimated from right-censored ("not yet") and left-censored ("already")
  observations: every :math:`T` between the latest "not yet" and the earliest
  "already" has likelihood one, and SurPyval reports the midpoint.
- **InstantlyOccurs** and **NeverOccurs** have no parameters at all; they are
  the degenerate limits (all mass at zero, all mass at infinity) that turn up
  as components of larger models.

Uncertainty: confidence bounds
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A point estimate is only half an answer; we also need to know how far to trust
it. The likelihood tells us. Near its maximum the log-likelihood is shaped
like an upside-down bowl: a sharply curved bowl means the data pin
:math:`\theta` down tightly, a flat one means many values fit almost equally
well. The curvature is measured by the Hessian (the matrix of second
derivatives) of the negative log-likelihood, the *observed information*
:math:`I(\hat{\theta})`, and large-sample theory says the estimate is
approximately normally distributed with covariance

.. math::

    \mathrm{Cov}(\hat{\theta}) \approx I(\hat{\theta})^{-1}.

SurPyval computes this Hessian by automatic differentiation in the unbounded
space the optimiser searched and maps it back to the parameters with the
*delta method*: if :math:`\theta = g(u)` then
:math:`\mathrm{Cov}(\hat{\theta}) \approx J\,\mathrm{Cov}(\hat{u})\,J^{T}`
with :math:`J` the Jacobian of :math:`g`. User-fixed parameters carry no
variance, the offset :math:`\gamma` is held at its estimate (see above), and
:math:`p` and :math:`f_{0}` are included. Only a likelihood fit has this
curvature to measure, so **Wald and likelihood-ratio bounds are available only
for models fitted by MLE** (including the closed forms). A fit by any other
method has the case bootstrap, and an MPP fit pivotal bounds too. The Uniform's
MLE sits on the edge of the support rather than at the top of a bowl, so it has
no covariance and no Wald bounds. Use ``method='lr'``.

**Wald bounds on a parameter** (``param_cb``, the default ``method='wald'``)
use the standard error :math:`se = \sqrt{\mathrm{Var}(\hat{\theta})}` and the
normal quantile :math:`z`. A symmetric interval
:math:`\hat{\theta} \pm z\,se` could stray outside a parameter's valid range,
so it is built on a scale where the parameter is unbounded and mapped back:
for a parameter bounded to :math:`(0, \infty)` on the log scale,
:math:`\hat{\theta}\exp(\pm z\,se/\hat{\theta})`; for one bounded to
:math:`(0, 1)`, such as :math:`p` and :math:`f_{0}`, on the logit scale; and
for any other parameter on the natural scale,
:math:`\hat{\theta} \pm z\,se` (which, for a parameter with some other
bound, can cross it).

.. jupyter-execute::

    np.random.seed(3)
    x = surv.Weibull.random(15, 10, 2)
    model = surv.Weibull.fit(x)

    beta = model.params[1]
    se = np.sqrt(model.covariance()[1, 1])
    z = 1.959964                      # the 97.5% normal quantile
    print("by hand   :", beta * np.exp(np.array([-z, z]) * se / beta))
    print("param_cb  :", model.param_cb('beta'))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.allclose(beta * np.exp(np.array([-z, z]) * se / beta),
                       model.param_cb('beta'), rtol=1e-6)

**Wald bounds on a function** (``cb``) apply the delta method once more, to a
function of the parameters: the variance of :math:`\hat{R}(x)` is
:math:`\nabla R\,\mathrm{Cov}(\hat{\theta})\,\nabla R^{T}`. The interval is
formed on the scale on which the distribution is a straight line in (log)
time -- its probability-plot scale -- which also keeps it inside
:math:`(0, 1)`: :math:`\ln H = \ln(-\ln R)` for the Weibull, Exponential,
Rayleigh and Gumbel, the normal quantile :math:`\Phi^{-1}(F)` for the Normal
and LogNormal, and the logit :math:`\ln(F/R)` for the Logistic, the
LogLogistic and every distribution with no such scale. For the Weibull,

.. math::

    R_{\text{bound}} = \exp\left(-\hat{H}
    \exp\left(\pm z\,se(\hat{R}) / [\hat{R}\hat{H}]\right)\right).

On the straight-line scale :math:`a\,s - b` (with :math:`s` the (log)
time) the band is the envelope of the lines of the parameters' Wald
ellipsoid, so it rises with time whenever the slope's -- the shape's -- own
Wald interval excludes 0. The logit scale used for every distribution
before v0.22 had no such property: on small samples its bound on
:math:`F` could fall in a tail, 0.39 at :math:`t = 5` and 0.00004 at
:math:`t = 10` on one six-point Weibull fit. With fewer failures than it
takes for the shape's interval to exclude 0, only the likelihood-ratio band
below is sure to be monotone.

Bounds on :math:`F` and :math:`H` follow from those on :math:`R`
(:math:`F = 1 - R`, :math:`H = -\ln R`), and bounds on the hazard and density
are formed on the log scale so they stay positive -- on the logit scale for a
discrete distribution, whose hazard :math:`h(k) = f(k)/R(k - 1)` and mass are
probabilities. Where the hazard or density is 0 (below an offset, say) both
bounds are 0.

A Wald bound needs a positive variance. Where the inverse of the observed
information has a negative or non-finite variance -- it is not positive
definite, typically because an estimate is on or near a boundary of the
parameter space -- or where an estimate sits on the edge of its support, no
Wald bound exists: ``param_cb`` and ``cb`` return ``nan`` there, with a
warning saying why. A likelihood-ratio bound (below) does not need the
variance.

**Likelihood-ratio (profile) bounds** (``method='lr'``) avoid the bowl
approximation altogether and read the interval straight off the likelihood.
For a parameter, the profile likelihood :math:`\ell_{p}(\theta_{j})` is the
best log-likelihood attainable with :math:`\theta_{j}` held at a given value
and the other parameters re-optimised; the interval is every value whose
deviance is small enough,

.. math::

    2\left[\ell(\hat{\theta}) - \ell_{p}(\theta_{j})\right] \leq \chi^{2}_{1, 1 - \alpha},

with :math:`\chi^{2}_{1, 1 - \alpha}` the :math:`\chi^{2}` critical value
with one degree of freedom. For a function such as :math:`R(x)` the bound at
each :math:`x` is the most extreme value of the function over all parameter
vectors inside that same likelihood region. These bounds are invariant to how
the model is parameterised, respect the parameter's range naturally, and are
usually better calibrated than Wald bounds in small or heavily censored
samples, which is why they are the reliability-engineering convention. They
cost more (every bound is an optimisation) and they need the original data.
For an offset, limited-failure-population or zero-inflated model the region is
over every fitted parameter, the offset :math:`\gamma`, the proportion
:math:`p` and the zero-inflation fraction :math:`f_0` among them, so their
uncertainty is in every bound, and they are bounded themselves.

:math:`p` and :math:`f_0` have a closed edge, :math:`p = 1` and
:math:`f_0 = 0`, where the model is the plain one, and their estimates can
sit on it. A side of the interval towards the edge is the edge itself
whenever the deviance there is within the critical value. When the truth is
on the edge, the deviance there is a 50:50 mixture of 0 and
:math:`\chi^{2}_{1}` asymptotically (Self and Liang, 1987), so a two-sided
interval covers it with probability :math:`1 - \alpha/2` and a one-sided
bound towards it with :math:`1 - \alpha`. With the estimate on the edge the
other side is found by walking out in the parameter itself, where the
deviance has curvature, rather than in its logit, which puts the edge at
infinity.

The offset :math:`\gamma` is a threshold: as it reaches the first failure
the likelihood is unbounded for a shape below 1 (Smith, 1985). Where the
deviance stays below the critical value all the way to the first failure,
the interval on :math:`\gamma` runs up to it, the region holds points of
any likelihood, and the bounds on functions of the model at that level are
``nan``, with a warning. The :math:`\chi^{2}_{1}` calibration also needs the
likelihood to be regular, as an offset Weibull's is for a shape above 2.

The interval is the stretch of values around the estimate whose deviance
stays below the critical value. Where the profile levels off below it on
the way to the edge of the parameter's space, no value out to the edge is
excluded, and the bound is the edge itself: 0, 1 or ``inf``. This happens
when the model tends to a simpler one at that edge. A NegativeBinomial
tends to a (shifted) Poisson as :math:`r \to \infty`; if the Poisson's
deviance from the fit is below the critical value, the upper bound on
:math:`r` is ``inf``. A band likewise reaches the edge of the function's
range (0 or 1 for :math:`R`) when the region reaches that far.

The region can also run out along a long, flat valley towards such an
edge (an ExpoWeibull's as :math:`\beta \to \infty` with :math:`\alpha` at
the largest observation, or as :math:`\alpha \to 0`), and a band's or a
quantile's extreme can lie far down it, or be approached only at the end
of the search's range for the parameter (where it is no longer a double
distinct from the edge). The search follows each parameter's profile down
such valleys before seeking the extreme there. Each bound is then taken
exactly onto the region's boundary from where the search ended, and along
the boundary to where the function is most extreme, so it is the
function's value at a point of the region: where the extreme is
reached at a point (inside the parameters' space, or on the edge of a
parameter's range such as a Uniform's smallest observation) the bound is
that extreme to about one part in :math:`10^{12}`. Where the extreme is
only approached down a valley, the bound is as close to it as the
parameters can be followed there in double precision: a few parts in
:math:`10^{9}` for a NegativeBinomial's Poisson limit, where :math:`1 - p`
is about :math:`10^{-8}`, and a few parts in :math:`10^{7}` for an
ExpoWeibull's. Where a search is still moving out when it stops, the
bound returned is the most extreme point of the region it found, with a
warning saying so.

Where such a simpler model fits better than the fit itself, the fit warns, and
the deviance is measured from the simpler model (with zero inflation, a limited
failure population or a known hazard ratio, from the fit). At a level whose
critical value is below the fit's own deviance the data reject the fit itself. A
parameter then has no interval around its estimate, and its bound is ``nan``. A
bound on a function is over the members that the level does allow, near the
simpler model, and can leave out the function's value at the fit. An
ExpoWeibull's search and a GeneralizedF's start among those members. Another
family's starts at the fit, so its bound can be short, and is ``nan`` where the
search finds nothing. All of these come with a warning. At a level that allows the fit too, the region
holds both peaks and a search can stop at the lower: every bound of an
ExpoWeibull below its power law says that it can be short.

The coverage of the Wald, likelihood-ratio and bootstrap bounds measured
in the weekly calibration studies, by family, kind of data and
sample size, is tabulated in :doc:`Coverage`.

.. _information-criteria:

Comparing models: information criteria
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The log-likelihood also lets us choose *between* models. A model with more
parameters will always fit at least as well, so the comparison must penalise
complexity. With :math:`k` the number of parameters of the model (the
distribution's own, plus :math:`\gamma`, :math:`p` and :math:`f_{0}` when the
model has them),

.. math::

    \mathrm{AIC} = 2k + 2\,\mathrm{nll}, \qquad
    \mathrm{AIC_{c}} = \mathrm{AIC} + \frac{2k^{2} + 2k}{d - k - 1}, \qquad
    \mathrm{BIC} = k \ln d + 2\,\mathrm{nll},

where :math:`\mathrm{nll} = -\ell(\hat{\theta})` is ``neg_ll()`` and
:math:`d` is the sample size of both corrections, defined by one rule used by
every model in SurPyval that reports a BIC or an :math:`\mathrm{AIC_{c}}`:

.. note::

    **The sample-size rule.** :math:`d` is the number of **observed
    failures**: the exact, left-censored and interval-censored observations,
    each weighted by its count ``n``. Right-censored observations, which have
    not failed, are left out. If there is no observed failure, :math:`d` is
    the number of observations (again weighted by ``n``) instead, so the
    criteria stay finite.

    - *Univariate parametric, mixture, Royston-Parmar and regression models* (including
      frailty and time-varying-covariate fits) count units. A
      time-varying-covariate subject is one unit however many intervals its
      follow-up is split into, and it counts as a failure when its last
      interval ends in one.
    - *Recurrent-event models* count observed events: each exact event, and
      every event in a left- or interval-censored count. The
      end-of-observation rows are not events.
    - *Copula models* count joint rows in which at least one series failed; a
      row right-censored in every series adds nothing.
    - *Semi-parametric models* -- Cox (including its stratified and
      time-varying fits and the cause-specific competing-risks model), Cox
      frailty and proportional odds -- count the events, as R's
      ``logLik.coxph`` does (its ``nobs`` is ``nevent``); a Fine-Gray model
      counts the events of its cause of interest, the terms of its
      weighted partial likelihood. Their criteria are on the partial (Cox),
      integrated (Cox frailty), profile (proportional odds) or weighted
      partial (Fine-Gray) likelihood, with :math:`k` the estimated
      coefficients (and a Cox frailty's ``theta``), so they compare models
      of the same kind fitted to the same data -- two sets of covariates,
      say -- not a semi-parametric model with a parametric one.

Using the failures rather than all units follows [Volinsky2000bic]_: a
censored unit carries less information than a failure. For exact and
right-censored data, :math:`d` is the number of exact failures. Counting only
exact failures, as some models once did, made :math:`d = 0` and the BIC
:math:`-\infty` for purely interval-censored data. Because every model
counts the same way, a univariate fit, a regression and a recurrent-event model
of the same data penalise with the same :math:`d`, and their criteria differ
only through their likelihoods and parameter counts.
:math:`\mathrm{AIC_{c}}` exists only for :math:`d > k + 1`; otherwise
``aic_c()`` returns ``nan``.

Lower is better. Because the likelihood is a property of the parameters and the
data, not of how they were found, these criteria are available after a fit by
*any* method (but not for a model built with ``from_params``, which has no
data). :math:`k` is the number of *estimated* parameters -- the
distribution's, plus ``gamma``, ``lfp_p`` and ``f0`` when they are fitted -- so a
parameter held with ``fixed`` is not counted: a Weibull with its shape fixed is
penalised as the one-parameter model it is, and scores exactly as the
equivalent Rayleigh does.

Every fitted model that reports these spells them the same way (#572):
``neg_ll()``, ``aic()``, ``aic_c()`` and ``bic()`` are methods, and
``log_likelihood``, where a model has it, is the number :math:`\ell(\hat{\theta})`.

Two pitfalls. Compare only models fitted to the *same* data. And do not compare
a discrete model with a continuous one this way: a probability mass and a
probability density are measured in different units, so their likelihoods are
not on the same scale.

Maximum Product of Spacings (MPS)
---------------------------------

Maximum product of spacings — also called maximum spacing estimation, after Cheng & Amin [Cheng1983mps]_ and, independently, Ranneby [Ranneby1984mps]_ — is a close cousin of MLE that repairs the situations where MLE misbehaves. Where MLE maximises the geometric mean of the density *heights* at each observation, MPS maximises the geometric mean of the *gaps between the CDF values* of the ordered data.

The intuition is this. If a distribution really did generate the data, then pushing the observations through its own CDF, :math:`u_{i} = F(x_{i} \mid \theta)`, should produce values that look uniformly spread across :math:`[0, 1]` — this is the probability integral transform. A good fit is therefore one whose ordered CDF values are spaced as *evenly* as possible, and MPS makes that precise by scoring the spacings between consecutive ordered CDF values.

Order the observations :math:`x_{(1)} \leq x_{(2)} \leq \dots \leq x_{(n)}` and define the spacings

.. math::

    D_{i}(\theta) = F(x_{(i)} \mid \theta) - F(x_{(i-1)} \mid \theta),
    \qquad i = 1, \dots, n + 1,

with the conventions :math:`F(x_{(0)}) = 0` and :math:`F(x_{(n+1)}) = 1` for the two end gaps. There are :math:`n + 1` spacings and, because :math:`F` runs from 0 to 1, they always sum to one. MPS chooses the parameters that maximise their geometric mean,

.. math::

    S(\theta) = \left( \prod_{i=1}^{n+1} D_{i}(\theta) \right)^{1/(n+1)},

or, taking logs and negating for the optimiser exactly as we did for MLE,

.. math::

    -\frac{1}{n + 1} \sum_{i=1}^{n+1} \ln D_{i}(\theta).

Because a geometric mean is largest when its terms are equal, this is maximised when the spacings are as uniform as possible — precisely the "evenly spread" condition above. We can look at the spacings of a fitted model directly; they always sum to one, and on a small sample they are far from equal, which is exactly the randomness the estimator has to average over:

.. jupyter-execute::

    np.random.seed(1)
    x = np.sort(surv.Weibull.random(8, 10, 2))
    model = surv.Weibull.fit(x, how='MPS')

    u = model.ff(x)
    D = np.diff(np.concatenate([[0], u, [1]]))
    print("spacings :", D.round(3))
    print("sum      :", D.sum())

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(D.sum(), 1.0)
    assert D.max() / D.min() > 10                 # "far from equal"

Why bother, when MLE already works so well? The answer is those two *end* spacings, :math:`D_{1} = F(x_{(1)}) - 0` and :math:`D_{n+1} = 1 - F(x_{(n)})`. They let MPS "see" the room beyond the smallest and largest observations — information MLE simply throws away. This matters most when a parameter controls where the distribution's support *starts or ends*: an offset (three-parameter) distribution, or a finitely bounded one such as the Uniform. There the likelihood is badly behaved, because MLE can drive the density to infinity by sliding the support boundary right up against the most extreme data point — a degenerate, unbounded likelihood. MPS cannot be fooled this way: pushing the boundary onto :math:`x_{(1)}` forces the first spacing :math:`D_{1}` to zero, and :math:`\ln 0 = -\infty` is the *worst* possible score, so the estimator is pulled back to a sensible interior solution. This is exactly why, in the :doc:`Parametric SurPyval Modelling` notes, ``how='MPS'`` places the Uniform's end points outside the sample instead of on its extremes, and fits an offset Log-Logistic to ten points on which the MLE fails.

Censoring, ties and truncation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Censoring, ties and truncation are folded in with the same reasoning used for the likelihood.

- **Censoring.** A unit whose age at failure is not known has no gap to a
  neighbour, but it has a probability: :math:`R(x)` for one still running at
  :math:`x`, :math:`F(x)` for one found failed at :math:`x`, and
  :math:`F(x_{r}) - F(x_{l})` for one that failed between two ages. That
  probability is its factor in the product, as in the likelihood.
- **Ties.** Units that failed at the same age leave no gap between them. The
  first of them has the gap; each other adds its density, so exact ties do not
  collapse a spacing to zero.
- **Truncation.** Every factor is conditional on what could have been seen: it
  is divided by the probability :math:`W_{i} = F(t_{r,i}) - F(t_{l,i})` of the
  window of its own unit.

Written out in full, SurPyval minimises

.. math::

    -\frac{1}{N}\left[
      \sum_{j=1}^{m} \ln \frac{F(x_{j}) - F(\max(x_{j-1}, t_{l,j}))}{W_{j}}
      + \ln \frac{F(t_{r,m}) - F(x_{m})}{W_{m}}
      + \sum_{\text{tied}} \ln \frac{f(x_{i})}{W_{i}}
      + \sum_{c_{i} \neq 0} \ln \frac{P_{i}}{W_{i}}
    \right],

where :math:`x_{1} < \dots < x_{m}` are the different ages at which a unit is
known to have failed (:math:`F(x_{0}) = 0`), :math:`P_{i}` is the probability
of what is known of a censored unit, inside its window, and each unit counts
``n`` times. With one window for every unit this is the usual definition: the
first two terms are the :math:`m + 1` spacings, over the window. With windows
of their own the gap before a failure is cut where that unit came under
observation, since it could not have been seen to fail earlier. Of units that
failed at the same age the first to enter has the gap, and of those the one
seen the longest. There is no last gap where the last failure is at the very
end of its unit's window. It is a single sum, so every unit carries the same
weight whatever kind of observation it is; dividing by :math:`N` only scales
the objective. With an offset, the data and the truncation bounds are shifted
together.

.. jupyter-execute::

    # Two failures, one unit still running, and two found failed between
    # inspections; the second and the last came under observation late
    model = surv.Weibull.fit(
        x=[[4, 4], [9, 9], [11, 11], [2, 6], [8, 12]],
        c=[0, 0, 1, 2, 2],
        tl=[0, 3, 0, 0, 5],
        how="MPS",
    )
    print(model.params.round(3), model.maximum)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    def _F(a):
        return model.ff(a) if a > 0 else 0.0

    _product = (
        np.log(_F(4))
        + np.log((_F(9) - _F(4)) / (1 - _F(3)))
        + np.log((1 - _F(9)) / (1 - _F(3)))
        + np.log(1 - _F(11))
        + np.log(_F(6) - _F(2))
        + np.log((_F(12) - _F(8)) / (1 - _F(5)))
    )
    from surpyval.univariate.parametric.fitters.spacings_in_a_window import (
        measured as _measured,
    )
    _data = {k: model.data[k] for k in ("x", "c", "n", "t")}
    _spaced = _measured(surv.Weibull, _data)
    assert np.isclose(
        -_spaced.total * _spaced.objective(surv.Weibull, model.params),
        _product,
    )
    assert model.maximum == "verified"

With no unit whose age at failure is known there are no gaps, and the product
*is* the likelihood: the fit is the maximum likelihood fit, and without an offset
it is refused where that one is. The more units are known by an interval alone, the
nearer the two fits.

A life kept in several rows, each entering (``tl``) at the age at which the one before
ended still running, is joined first, if every late entry is at such an age: the fit is
that of the whole lives. If some unit entered late at another age the rows are taken as
they are, and splitting a life then changes the fit, as its gap starts at its last entry.

The construction also sets MPS's limits. Spacings are increments of a
continuous CDF, so MPS is not available for discrete distributions. And MPS has
no likelihood curvature to offer, so the bounds of an MPS fit are the case
bootstrap's (``method='bootstrap'`` or ``'bca'``); its ``neg_ll`` and
information criteria are still available. On small samples it puts the shape of
a Weibull too low, where maximum likelihood puts it too high: over 1500
simulated samples of 20 exact failures, by 6% low and 8% high on average, with
the typical error of the two about the same (19% and 22%), and with 100
failures by 2% each way.

For a Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel or GumbelLEV
without an offset, a window or a fixed parameter there is no search. The log of
the product has one peak, and curves down everywhere on the way to it, so that
Newton's steps lead there from any start. ``model.optimizer`` is then
``"direct"``, ``model.maximum`` is ``"verified"``, and ``model.maximum_gap`` is
the most by which the log of the product can be higher at any other parameters.
In a window (``tl``, ``tr``) there can be more than one peak. Those of a Weibull,
Gumbel, GumbelLEV, Normal, LogNormal, Logistic and LogLogistic are looked for, as
those of a likelihood in windows are, and the fit is the highest: ``model.maximum`` is ``"verified"``
where that is shown, and ``model.other_peaks`` has the others.
For any other fit the objective is minimised with
BFGS with the automatic gradient, on the rescaled search described in
:ref:`numerical-mle`, escalating to Newton-CG and then to the
derivative-free Nelder-Mead if needed; if that too fails,
SurPyval warns ("MPS FAILED: Try alternate estimation method"). A start under
which some spacing is 0 to the last digit, as where the oldest unit failed at
several times the age of the one before, gives a search nothing to follow. The
search then starts from the best of a grid of the family's members over the data
(a custom distribution's from its maximum likelihood fit). The product
of spacings of an offset fit can have no finite maximum as the likelihood can:
on data skewed more to the left than any member of the family, the offset
runs down towards :math:`-\infty` and the family approaches its limit (the
Normal for the LogNormal and the Gamma, the ``Logistic`` for the
LogLogistic, the ``Gumbel`` for the Weibull). Where BFGS stops short with
the offset moved down and the limit's own MPS fit spacing the data at least
as well, the fit stops there and warns "No finite maximum", recommending the
limit. An offset also needs failures at three different ages, or one between two
ages later than the first. Failures at two ages are fitted equally well by every
offset before them; with a second failure at the later age a farther offset is
always better, and with a unit still running after it a nearer one.

For a Weibull with an offset and windows the product is the likelihood of other rows,
as without an offset, so what is known of an offset Weibull's likelihood in windows
(:ref:`numerical-mle`) holds of it (:doc:`/proofs/direct_moments_and_spacings`, Theorem 6a).
``model.maximum_check()`` compares the fit with every offset before the first failure and
every shape of 1 or more, at any scale. It says whether the fit is the best of these to
within a millionth, which limit is better than all of them, or that the work allowed did not
settle it. A search that ended at no peak, far out, or at a shape below 1 is held against the
best of these at the fit, and is taken to it where it is better; that takes 1 to 3 seconds.
Of shapes below 1 nothing is known. Where several units failed at the first age, and none is
known to have failed before it, the product has no upper limit as the offset closes on that
age, with windows or without, and the fit warns "No finite maximum".

Trading the density for spacings costs nothing asymptotically: under the usual regularity conditions MPS is consistent and asymptotically as efficient as MLE, attaining the same asymptotic variance. Its advantage is that it *stays* consistent in the awkward cases — J- or U-shaped densities, and distributions with unknown support — where the maximum likelihood estimate is inconsistent or fails to exist at all. In surpyval it is requested with ``how='MPS'`` and, like every other estimator, returns a fully-featured model (see the :doc:`Parametric SurPyval Modelling` notes for the code). This makes it a robust fall-back whenever an MLE fit struggles with an offset or a bounded support.

.. rubric:: References

.. [Cheng1983mps] Cheng, R. C. H. and Amin, N. A. K. (1983). Estimating parameters in continuous univariate distributions with a shifted origin. *Journal of the Royal Statistical Society: Series B (Methodological)*, 45(3), 394-403.

.. [Prekopa1973] Prekopa, A. (1973). On logarithmic concave measures and functions. *Acta Scientiarum Mathematicarum*, 34, 335-343.

.. [Silvapulle1986] Silvapulle, M. J. and Burridge, J. (1986). Existence of maximum likelihood estimates in regression models for grouped and ungrouped data. *Journal of the Royal Statistical Society, Series B*, 48(1), 100-106.

.. [Ranneby1984mps] Ranneby, B. (1984). The maximum spacing method. An estimation method related to the maximum likelihood method. *Scandinavian Journal of Statistics*, 11(2), 93-112.

.. [Meeker1987lfp] Meeker, W. Q. (1987). Limited failure population life tests: application to integrated circuit reliability. *Technometrics*, 29(1), 51-65.

.. [Volinsky2000bic] Volinsky, C. T. and Raftery, A. E. (2000). Bayesian information criterion for censored survival models. *Biometrics*, 56(1), 256-262.
