Nested Frailty (Units That Differ Within Clusters That Differ)
==============================================================

A fleet on several sites, or of several makes, differs at two levels: the
sites differ, and so do the units of one site. A shared frailty
(:doc:`/counting/shared_frailty`) describes one of the two. With
``nested=True`` each cluster has an unobserved gamma frailty, and each of its
units one of its own that multiplies it; the variances ``theta_cluster`` and
``theta_item`` are estimated with the intensity and say how much of the
spread is at each level. It is fitted with ``frailty="gamma", cluster=...,
nested=True`` on ``CrowAMSAA.fit``, ``Duane.fit``, ``CoxLewis.fit``,
``SplineNHPP(...).fit``, ``ProportionalIntensityNHPP.fit`` and the software
reliability growth models; this is the model they return. A worked example is
on :doc:`/Recurrent Event Modelling with SurPyval`.

Both frailties are gamma: a unit's then integrates out in closed form, and
each cluster is left with one integral. Another family at both levels needs an
integral within an integral, and is refused. The fit needs a cluster with at
least two units, since a unit alone on its cluster does not tell its own
frailty from its cluster's.

A variance estimated at 0 leaves the shared-frailty model of the other level
(or, both at 0, the plain fit), and the fit says so. As with a shared frailty,
its Wald bounds are then ``nan``; the likelihood-ratio interval (``method="lr"``)
starts at 0.

The fitted model
----------------

.. autoclass:: surpyval.recurrent.nested_frailty.NestedFrailtyModel
   :members:
   :inherited-members:

A cluster's likelihood
----------------------

.. autofunction:: surpyval.recurrent.nested_frailty.nested_log_moment
