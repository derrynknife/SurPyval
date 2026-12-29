:orphan:

Growth Models With Covariates
=============================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

This page is about ``ProportionalIntensityNHPP`` with a growth model as its
baseline: when there is a best fit, and when the likelihood only rises towards a
limit of the model. Without covariates that is the subject of the page *Proofs for
the Growth Models*, whose Lemma 3 is used once here.

In short: for ``GoelOkumoto``, ``YamadaDelayedS`` and ``RayleighDefects`` with
failures at known times the data decide it exactly (Theorem 1). Where every item was
watched over the same stretch, covariates change nothing in the answer, for any
baseline and for counts too (Theorem 2). For ``MusaOkumoto`` there is then a condition
that is enough for there to be none (Theorem 3).

The model
---------

An item with the covariates :math:`z` has events at the rate
:math:`h(t) \, e^{\alpha + s \, u(t) + \beta' z}`, with any :math:`\alpha`, and a shape
:math:`s > 0`:

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Model
     - :math:`u(t)`
     - :math:`h(t)`
     - :math:`s`
   * - GoelOkumoto
     - :math:`-t`
     - 1
     - :math:`b`
   * - YamadaDelayedS
     - :math:`-t`
     - :math:`t`
     - :math:`b`
   * - RayleighDefects
     - :math:`-t^2 / 2`
     - :math:`t`
     - :math:`1 / c^2`

:math:`\alpha` and the model's scale are one-to-one for each :math:`s`. As :math:`s`
falls to 0 the rate tends to :math:`h(t) \, e^{\alpha + \beta' z}`. That is the *limiting
process*, which no curve of the model is. On an ``EffortClock``
:math:`t` is the effort spent.

What was watched is made of *stretches* of time, each of one item, along which its
covariates do not change. They can start late, and change from stretch to stretch.

Failures at known times
-----------------------

**Theorem 1.** *Let every event have a known time, at the end of a stretch of positive
length, and let the limiting process have a best fit to the data. There is a best fit of
the model if and only if the slope in* :math:`s` *of the log-likelihood, at the best fit
of the limiting process, is above 0. It is the only one, but for combinations of the
covariates that are the same in every stretch watched.*

*Proof.* For every real :math:`s` the log-likelihood is

.. math::

    \ell(\alpha, s, \beta) = \sum_{\text{events}} \left[ \log h(x) + \alpha + s \, u(x) +
    \beta' z \right] - \sum_{\text{stretches}} \int h(t) \, e^{\alpha + s \, u(t) + \beta' z}
    \, dt ,

a linear function less integrals of exponentials of linear ones, so concave. Along a
direction :math:`(d_\alpha, d_s, d_\beta)` with :math:`d_s \ne 0` the exponent changes at all
times of a stretch but one at most, as :math:`u` is nowhere level. So there :math:`\ell` is
strictly concave. Let :math:`g(0)` be the value of the best limiting process and :math:`D` the
slope in :math:`s` there. The tangent plane at that point is level in :math:`\alpha` and
:math:`\beta`, so :math:`\ell \le g(0) + s D` everywhere.

*If* :math:`D \le 0`, then :math:`\ell \le g(0)` for every :math:`s > 0`, and :math:`\ell` comes as
near to :math:`g(0)` as one likes, as :math:`s` falls to 0 with the best :math:`\alpha` and
:math:`\beta` of the limit. If a point with :math:`s > 0` had :math:`\ell = g(0)`, then between
it and the best limiting process, a line with :math:`d_s \ne 0`, the strictly concave
:math:`\ell` would be above :math:`g(0)`, which it is not. So the least upper bound is not
reached.

*If* :math:`D > 0`, some points with :math:`s > 0` have :math:`\ell > g(0)`. Take a direction along
which :math:`\ell` does not go to :math:`-\infty`. Then :math:`d_\alpha + d_s u(t) + d_\beta' z` is not
above 0 anywhere watched, as an integral would grow as an exponential. So it is not above 0 at
an event, and then not below 0 at one either, as the sum over the events would fall without
bound. An event ends a stretch of its own item. Earlier in that stretch :math:`u` is higher,
so for :math:`d_s > 0` the sum would be above 0 there. So :math:`d_s \le 0`. If :math:`d_s = 0`
the direction is one of the limiting process. As that has a best fit, the exponent is 0 all over
what was watched, and nothing changes. So from a point with :math:`s > 0` and
:math:`\ell > g(0)`, every direction with :math:`d_s \ge 0` that changes anything leads to
:math:`-\infty`. The points with :math:`s \ge 0` that are at least as good are then closed and
bounded, but for the directions that change nothing, and :math:`\ell` has a highest value on them.
It is above :math:`g(0)`, so its :math:`s` is above 0. By strict concavity there is one such
:math:`s`, and at it one rate for each stretch. :math:`\blacksquare`

Where the limiting process has no best fit, a covariate separates the events from time watched
without one, and that is refused for itself. An event at the first instant that its item was
watched is refused with the data. Without covariates :math:`D > 0` says that the failures' mean
time (of its square, for ``RayleighDefects``) is before the one that the limiting process gives.

Items watched alike
-------------------

**Theorem 2.** *Let every item be watched over one stretch* :math:`W`, *the same for all, with
covariates that do not change, and let the events have known times or be counted over intervals.
Take any baseline* :math:`e^\alpha g_s(t)`. *Where the model without covariates has no best fit to
the events of all items together, the model with covariates has none.*

*Proof.* With :math:`N` events, and :math:`\alpha` at its best, the log-likelihood is a constant plus
:math:`B(\beta) + P(s)`, with

.. math::

    B(\beta) = \sum_{\text{events}} \beta' z - N \log \sum_{\text{items}} e^{\beta' z} , \qquad
    P(s) = \sum_i \log g_s(x_i) + \sum_k n_k \log \int_{I_k} g_s - N \log \int_W g_s ,

and :math:`P` is the same function without covariates. If it has no highest value, every
:math:`(s, \beta)` is beaten by one with the same :math:`\beta`. :math:`\blacksquare`

It has to be asked of each item by itself. One item watched from 0 to 5 and another from 5 to 10
are not watched alike, though together they were watched from 0 to 10.

For the three models of Theorem 1 :math:`P` is strictly concave, for counts too (Lemma 3 of the
page on the growth models). So its slope at the limiting process decides that end: there is none
where the events' mean of :math:`u`, a counted event at the mean that the limiting process gives it
in its interval, is not above the mean of :math:`u` that the limiting process gives over
:math:`W`. At the other end :math:`P` rises for ever if
every event was counted in the first interval watched.

**Theorem 3.** *Let the hypotheses of Theorem 2 hold for* ``MusaOkumoto``,
:math:`g_s(t) = 1 / (1 + s t)`, :math:`s > 0`, *with events at known times* :math:`x_i`, *and*
:math:`W` *from* :math:`a` *to* :math:`b`. *If for every* :math:`y` *in* :math:`(a, b]`

.. math::

    \frac{1}{N} \sum_i \max(y - x_i, 0) \le \frac{(y - a)^2}{2 (b - a)} ,

*there is no best fit.*

*Proof.* The right side is the mean of :math:`\max(y - t, 0)` over a time :math:`t` drawn evenly from
:math:`W`. Write :math:`E` for such a mean. :math:`\log(1 + s t)` rises and is concave, so on
:math:`W` it is a constant plus a mix, with weights not below 0, of the functions
:math:`\min(t, y) = y - \max(y - t, 0)` with :math:`y` in :math:`(a, b]`. So its mean over the events is
at least :math:`E \log(1 + s t)`. By Jensen's inequality, strictly, as :math:`t` is not constant,
:math:`E \log(1 + s t) > - \log E [1 / (1 + s t)]`. Together

.. math::

    P(s) = - \sum_i \log(1 + s x_i) - N \log E \left[ \frac{1}{1 + s t} \right] - N \log(b - a)
    < - N \log(b - a) = P(0)

for every :math:`s > 0`, and :math:`P(s) \to P(0)` as :math:`s \to 0`. So the model without covariates
has no best fit, and Theorem 2 gives the rest. :math:`\blacksquare`

At :math:`y = b` the condition says that the failures' mean time is not before the middle. It is
enough, and not exact. Between two failures the left side less the right is a line less a parabola,
highest where the slopes agree, so one value for each failure is all that has to be looked at.

What the code does
------------------

The best limiting process is a Poisson regression, solved by Newton's method. The sign of
:math:`D`, and the comparisons of Theorems 2 and 3, are taken as known where they are beyond an
allowance for rounding, :math:`10^{-13}` an event on the scale of the time that was watched, for the
last digit of the times themselves, and for what is left of the score. Times are measured from the
first that was watched, so that windows that are late and narrow keep their digits. The theorems are
asked of the package's own models alone: a subclass of a user's can have another rate. **That this bounds the error is not proven.** Within it nothing is decided.

Where nothing is decided the fit is made, and compared with the limit after. Where it is no likelier,
to within :math:`10^{-6}` in log-likelihood, the model says so with a warning. That is what the search
found, and no proof.

What is not proven
------------------

- A tie, to the allowance above.
- Counts over intervals where the items were watched over different stretches, but for a separating
  covariate.
- ``MusaOkumoto`` where Theorem 3 does not tell, and ``InflectionS``.
- Any of this with a frailty, or with right truncation.
