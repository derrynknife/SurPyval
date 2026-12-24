Exponentiated Weibull Distribution
==================================

A Weibull CDF raised to a power: parameters ``alpha`` (scale),
``beta`` and ``mu`` (shapes), with
:math:`F(x) = \left[1 - e^{-(x/\alpha)^\beta}\right]^{\mu}`. The
extra shape lets the hazard be bathtub-shaped or unimodal as well as
monotone; ``mu = 1`` is the Weibull. ``ExpoWeibull`` is an instance of the class
below: call its ``fit`` to estimate the parameters from data, or
``from_params`` for known parameters; both return a
:doc:`Parametric <parametric_class>` model.

When a power law fits better
----------------------------

As ``beta`` grows and ``mu`` falls to 0, with their product :math:`c` held,
the model tends to a power law that ends at a time :math:`b`,

.. math::
    F(x) = (x / b)^{c}, \qquad 0 \le x \le b,

which no ``ExpoWeibull`` reaches. On some data the power law fits better than
the estimates: the search for them stopped at a peak of the likelihood that is
not the highest. That was so for about one in ten of the fits to random samples
of 10 to 80 lives. The fit then warns "A local maximum", gives ``b``, ``c``
and both log-likelihoods, and ``model.maximum`` is ``"local maximum"``.

- **The estimates** are kept. They describe the data well, but not best, and the
  Wald and bootstrap bounds describe the likelihood around them only.
- **The likelihood-ratio bounds** are measured from the power law, the better
  fit. The search for one starts at the estimates, so it can leave out a part of
  what the level allows. Each says so, and gives the ``bound_check`` call that
  shows whether it did; with ``values=``, it says which values further out the
  level allows.
- **At a level that rejects the estimates themselves,** a bound on a
  reliability, a life or the mean is over the models that the level does allow,
  near the power law, and can leave out the estimate. A parameter has no
  interval there, and its bound is ``nan``. Both come with a warning.
- **With failures at 0, a limited-failure share or a known hazard ratio,** the
  likelihood-ratio bounds are measured from the estimates, and can be too wide
  as well. Each says so; ``bound_check`` then says "model not at a maximum".
- **Where the search runs all the way to the power law,** the fit warns "No
  finite maximum" instead. Its likelihood-ratio bounds can be short as well,
  those on a late life or past the last failure most, and say so. An upper
  bound of 0 on ``sf`` cannot be held itself: hold values above it.
- **What to do:** fit a model with fewer parameters, such as the ``Weibull``.
  If the lives do end somewhere, fit one with an upper limit, such as the
  ``Beta4``.

.. autoclass:: surpyval.univariate.parametric.distributions.expo_weibull.ExpoWeibull_
   :members:
   :inherited-members:
