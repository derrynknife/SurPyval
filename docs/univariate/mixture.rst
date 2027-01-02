Mixture Models
==============

A population made of ``m`` sub-populations, each following the same
distribution family with its own parameters, mixed in proportions
(weights) ``w``: :math:`F(x) = \sum_i w_i F_i(x)`. Create the fitter
with ``MixtureModel(dist=Weibull, m=2)`` and call its ``fit``, which
fits in place -- the fitted parameters and weights are stored on the
object, which is then used as the model. Worked examples are in
:doc:`../Parametric SurPyval Modelling`.

Every peak of the likelihood
----------------------------

A mixture's likelihood has several peaks, as a rule: different ways to
split the failures into groups, each better than all that are near it. The
usual fit ends at one of them. ``solve=True`` looks for all of them::

    model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2, solve=True)
    model.solution.compare(at=100)   # a column for each peak
    model.solution.pick(2)           # the model at another of them

Read the table like this:

- ``below_best`` is how far the log-likelihood of a peak is below that of
  the fit, and ``relative_likelihood`` the same as a ratio. Peaks within
  about 2 of each other are hardly told apart by the data. See whether they
  differ in what you need: ``B10``, the median, the mean, and the survival at
  the ages that you give as ``at``.
- ``fewest_failures`` is the number of failures that the smallest group of a
  peak rests on: the sum of its shares in them, where failures at one known
  age count once. A peak is ``ordinary`` if that is at least the number of
  parameters of one group and its weight, three for a Weibull.

**The fit is the highest ordinary peak**, and not the highest of all. A group
can close on two failures that happen to be close together, and it makes the
likelihood as high as one likes the closer they are. Such a peak says
nothing of the units still to come. ``below_best`` is negative for one that
is higher than the fit. To take another peak is your choice, with what you
know of the failures: a group of three in one week can be a bad batch.

The list is of the peaks that were *found*. In trials with two Weibulls, on
135 random samples of 12 to 120 units, 250 climbs from random places each
found 3 more beside 2,018 that were in the list, none of the three an ordinary
one. With three groups there are far more peaks, and about one in thirteen
was missing (8 samples); none of them was the highest ordinary one.

Is there a mixture at all? More groups always fit better, so compare with a
single distribution by ``aic()`` or ``bic()``, and not by the likelihood.

.. automodule:: surpyval.univariate.parametric.mixture_model
   :members:
   :inherited-members:
