Cause-Specific Shared Frailty
=============================

Several kinds of recurrent event on each item (marks ``e``), whose rates go
up and down together because the item is good or bad as a whole: each event
type has its own baseline intensity and coefficients, as in
:doc:`CauseSpecificProportionalIntensity <cause_specific_proportional_intensity>`,
and one gamma frailty of the item (mean 1, variance ``theta``) multiplies all
of them. With one event type it is the
:doc:`shared-frailty process <shared_frailty>` with each item its own cluster;
at ``theta = 0`` it is the model without the frailty.

.. math::

    \lambda_k(t \mid Z, u_i) = u_i\,\lambda_{0k}(t)\,e^{\beta_k'Z}

An item with :math:`N` events of any type, whose cumulative intensities over
its observation add up to :math:`A`, has the marginal likelihood

.. math::

    \prod_{j=1}^{N} \lambda_{k_j}(t_j)\;
    \frac{\prod_{m=0}^{N-1}(1 + m\theta)}{(1 + \theta A)^{N + 1/\theta}},

so what the data say of the frailty is in each item's number of events and
its exposure, whatever the types.

A group of items without an event of some type has no finite coefficient for
it, and a type whose events all come at the end of what was watched has no
best shape. Such data are refused, naming the covariate and the event type.
``maximum`` says ``"verified"`` where the fit is proven to be the highest
point of its likelihood, which is tried at the fit with up to 100 items, and
``"not proven"`` where it passed its checks without such a proof. The worked
example is "Machines that are good or bad as a whole" in
:doc:`../Recurrent Event Regression Modelling with SurPyval`.

.. autoclass:: surpyval.recurrent.competing_risks.regression.cause_specific_frailty.CauseSpecificFrailty
   :members:
