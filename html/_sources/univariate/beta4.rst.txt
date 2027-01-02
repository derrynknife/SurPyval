Four-Parameter Beta Distribution
================================

The Beta distribution stretched from :math:`[0, 1]` to an interval
:math:`[a, b]`: shapes ``alpha`` and ``beta``, and support ends ``a``
and ``b``, all four fitted. For the unit interval see :doc:`beta`. ``Beta4`` is an instance of the class
below: call its ``fit`` to estimate the parameters from data, or
``from_params`` for known parameters (which requires ``a < b``); both
return a :doc:`Parametric <parametric_class>` model.

A caution: like a three-parameter Weibull, the likelihood is unbounded
when a shape parameter is below 1 and the matching end of the support
moves onto the most extreme observation (``alpha < 1`` with ``a`` at the
smallest value, or ``beta < 1`` with ``b`` at the largest), since the
density there is infinite. Unbounded means unbounded for every sample:
with the shape below 1 and the end on the observation the likelihood is
infinite, so the most a fit can find is a local maximum with both ends
outside the data. Where it finds one (``model.maximum`` is
``"verified"``), its bounds are about that maximum. Where the search runs
an end onto the extreme observation instead, the fit warns "No finite
maximum" and records it in ``model.maximum``; it is then not an
estimate, and every bound of it is refused, saying so, whatever its
``method=``: the Wald bound (the default), the likelihood-ratio bound
and the bootstrap's (and ``likelihood_contour``), because the fit is
where the search stopped and no interval about it has a meaning (#1862).
Its plot draws no band. Fit with ``how='MPS'``
(maximum product of spacings), which is not drawn to the edge, and use
its bootstrap bounds (``method='bootstrap'`` or ``'bca'``); or, where
the ends of the support are known, fix them
(``fixed={'a': ..., 'b': ...}``), which leaves an ordinary two-shape fit
with every bound.

.. autoclass:: surpyval.univariate.parametric.distributions.beta4.Beta4_
   :members:
   :inherited-members:
