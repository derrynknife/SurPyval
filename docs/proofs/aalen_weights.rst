:orphan:

The Variance of Aalen's Additive Model With Weights
===================================================

This page is about the bounds of ``AalenAdditive.fit(..., w=w)``. Their variance is built
from the squares of residuals. At late ages, where few units are at risk, a residual can
be 0 or next to it whatever the data are, and the bounds then had no width, or far too
little. It is shown when that happens, how much is lost, and what stands in its place.

The setting
-----------

At an event time :math:`s` let :math:`X_i` be the covariates of unit :math:`i` with a
leading 1, for the units at risk; :math:`w_i > 0` its weight; :math:`P` the ridge penalty,
which is 0 by default; and :math:`dN_i` 1 if the unit fails at :math:`s`, else 0. With

.. math::

    A = \sum_i w_i X_i X_i' + P, \qquad g_i = w_i A^{-1} X_i, \qquad
    dB = \sum_i g_i\, dN_i, \qquad e_i = dN_i - X_i'\, dB ,

the estimate is :math:`B(t) = \sum_{s \le t} dB(s)`. The model stops before the first event
time at which :math:`A` is singular, so it has an inverse here. The *leverage* of unit
:math:`i` at :math:`s` is :math:`h_i = X_i' g_i`, the part of the unit's fitted hazard that
its own failure would make. Each unit adds :math:`d\psi_i = g_i e_i`, and

.. math::

    V(t) = \sum_i \psi_i(t) \psi_i(t)', \qquad \psi_i(t) = \sum_{s \le t} d\psi_i(s)

is the robust variance (that of R's ``timereg::aalen`` with ``robust = 1``). A row that
counts :math:`n` units is :math:`n` units, here and below.

**In expectation** the statements are about units whose failures are counting processes
:math:`N_i` with intensities :math:`\lambda_i(s)` given the past, no two of which fail at
one time. Who is at risk, the covariates and *the weights* are known just before
:math:`s`, so that :math:`g_i(s)` and :math:`h_i(s)` are as well. Weights that depend on
what happens to the unit later are not covered. *The model holds for every unit* where
:math:`\lambda_i(s) = X_i' b(s)`, with one :math:`b` for all.

What the squares of the residuals see
-------------------------------------

**Theorem 1.** (Two parts.) *For any data*

.. math::

    V(t) = \underbrace{\sum_{s \le t} \sum_i g_i g_i' e_i^2}_{(1)} +
    \underbrace{\sum_{s \ne u} \sum_i d\psi_i(s)\, d\psi_i(u)'}_{(2)} ,

*with both sums over event times up to* :math:`t`. *If the model holds for every unit and*
:math:`P = 0`, *part (2) has the mean 0, wherever the expectations exist.*

*Proof.* The first is the product of the two sums in :math:`\psi_i \psi_i'`, sorted by
whether the two times are the same. For the second let :math:`u < s`. Given the past at
:math:`s`, :math:`d\psi_i(u)` is known, and :math:`e_i(s)` has the rate
:math:`\lambda_i - X_i' \sum_j g_j \lambda_j`. With :math:`\lambda_j = X_j' b`,
:math:`\sum_j g_j X_j' b = A^{-1} (\sum_j w_j X_j X_j') b = b` as :math:`P = 0`, and the
rate is 0. So :math:`d\psi_i(s)` has the mean 0 given the past, and so has its product with
:math:`d\psi_i(u)`. :math:`\blacksquare`

What part (1) stands for is :math:`\sum g_i g_i' dN_i`, as Theorem 3 shows.

**Theorem 2.** *Let unit* :math:`j` *alone fail at* :math:`s`, *and* :math:`P = 0` *in (b)
and (d).*

*(a) Then* :math:`e_j = 1 - h_j`, *and* :math:`e_i = -X_i' g_j` *for the others.*

*(b)* :math:`0 < h_j \le 1`, *and* :math:`h_j = 1` *exactly if* :math:`X_j` *is not a mix of
the* :math:`X_i` *of the others at risk. Then* :math:`e_i = 0` *for every unit: the time adds
nothing to* :math:`V`, *neither to (1) nor to (2).*

*(c) If several units fail at* :math:`s` *and there is a* :math:`v` *with* :math:`X_i' v = 1`
*for each of them and* :math:`X_i' v = 0` *for each survivor, and* :math:`P = 0`, *then also*
:math:`e_i = 0` *for every unit.*

*(d) Let* :math:`m` *units have the same covariates and the same weight, and let these
covariates be no mix of those of the others at risk. Then* :math:`h = 1 / m` *for each, and
if one of them fails, what (1) has in the direction* :math:`g_j` *is* :math:`1 - 1/m` *times*
:math:`g_j g_j'`. *With two such units of the weights 1 and* :math:`\omega`, *of which the
second fails, it is* :math:`2 / (1 + \omega)^2` *times* :math:`g_j g_j'`.

*Proof.* (a) :math:`dB = g_j`. (b) Let :math:`A_- = A - w_j X_j X_j'`, the sum over the others.
If :math:`X_j` is a mix of the others, these span the whole space, as all together do, and
:math:`A_-` has an inverse. Then :math:`h_j = a / (1 + a)` with
:math:`a = w_j X_j' A_-^{-1} X_j > 0` (Sherman and Morrison), which is between 0 and 1. If it is
not, there is a :math:`v` with :math:`X_i' v = 0` for all others and :math:`X_j' v = 1`. So
:math:`A v = w_j X_j`, which is :math:`v = g_j`. Hence :math:`h_j = X_j' v = 1` and
:math:`X_i' g_j = 0` for the others, and by (a) every residual is 0. (c) :math:`A v` is the sum
of :math:`w_i X_i` over the units that fail, so :math:`dB = v`, and the residuals are
:math:`1 - 1` and :math:`0 - 0`. (d) Take :math:`v` with :math:`X' v = 1` at these covariates
and 0 for the others at risk. If the units there have the weights :math:`w_i` with the sum
:math:`S`, :math:`A v = S X_j`, so that :math:`g_i = (w_i / S) v` for each of them and
:math:`X_i' g_j = w_j / S`. For the units with other covariates the residual is
:math:`-X_i' g_j = 0`. So (1) is

.. math::

    \frac{v v'}{S^2} \Bigl\{ w_j^2 \Bigl(1 - \frac{w_j}{S}\Bigr)^2 +
    \frac{w_j^2}{S^2} \sum_{i \ne j} w_i^2 \Bigr\} ,
    \quad \text{and} \quad g_j g_j' = \frac{w_j^2}{S^2}\, v v' .

Their quotient is :math:`(1 - w_j / S)^2 + \sum_{i \ne j} w_i^2 / S^2`. With one weight it is
:math:`(1 - 1/m)^2 + (m - 1) / m^2 = 1 - 1/m`; with 1 and :math:`\omega`, both terms are
:math:`1 / (1 + \omega)^2`. :math:`\blacksquare`

So the loss is of the last units of a group and of a unit of great weight among few. It is in
the direction :math:`g_j` alone: with two groups, the failure of the last unit of one says
nothing of the bounds of the other. But :math:`B` adds up, so every later time lacks it too.

With weights of 1 and 100 the time keeps :math:`2 / 101^2`, two ten-thousandths, of its
variance, though there are two units at risk in the group and no rank falls.

What stands in its place
------------------------

Let :math:`D_i(s)` be 1 where :math:`h_i(s) > 1/2` and else 0. The failures with
:math:`D = 1` are *set aside*. The variance of SurPyval is

.. math::

    \widehat V(t) = \sum_i \tilde\psi_i(t) \tilde\psi_i(t)' +
    \sum_{s \le t} \sum_i D_i(s)\, g_i g_i'\, dN_i(s) ,

where :math:`\tilde\psi` is :math:`\psi` made of the failures that are not set aside: with
:math:`(1 - D_i) dN_i` in place of :math:`dN_i`, in :math:`dB` as well.

**Theorem 3.** (Its mean.) *Let* :math:`B^*(t) = \int_0^t \sum_i g_i \lambda_i\, ds`, *with*
:math:`g_i = 0` *for a unit that is not at risk, and let* :math:`g` *be bounded up to*
:math:`t`. *(Where the model holds for every unit and* :math:`P = 0`, :math:`dB^* = b\, ds`.)
*In both let* :math:`g = 0` *from the first event time on at which* :math:`A` *has no
inverse, where the fit stops, so that* :math:`dB^* = b\, ds` *up to there alone. Then*

.. math::

    E\bigl[(B - B^*)(B - B^*)'\bigr] = E \sum_{s \le t} \sum_i g_i g_i'\, dN_i .

*It is the sum of the same for the failures that are set aside and for the others, and the
second sum in* :math:`\widehat V` *has exactly the mean of the first of these.*

*Proof.* :math:`M_i = N_i - \int \lambda_i\, ds` (with :math:`\lambda_i = 0` when not at risk)
are martingales, two of which are uncorrelated given the past, as no two units fail at one
time, and :math:`B - B^* = \int \sum_i g_i\, dM_i`. As :math:`g_i` is known just before each
time and bounded, that is a martingale with the predictable variation
:math:`\int \sum_i g_i g_i' \lambda_i\, ds`, whose mean is that of the square, and
:math:`E \sum g_i g_i' dN_i = E \int \sum_i g_i g_i' \lambda_i\, ds` for the same reason. As
:math:`D_i` is known just before each time too, the same holds with :math:`g_i D_i` and with
:math:`g_i (1 - D_i)` in place of :math:`g_i`. The predictable covariation of those two parts
of :math:`B - B^*` is :math:`\int \sum_i g_i g_i' D_i (1 - D_i) \lambda_i\, ds = 0`, so that
their variances add. :math:`\blacksquare`

**Theorem 4.** *(a)* :math:`\widehat V(t)` *has no negative variance in any direction. (b) It is*
:math:`V(t)` *up to the first failure that is set aside. (c) It does not change when all
weights are multiplied by one number (and* :math:`P` *with them). (d) At a failure that is set
aside it grows by* :math:`g_j g_j'`, *which is what the variance of a fit without weights grows
by if all weights are 1.*

*Proof.* (a) Both sums are of products :math:`y y'`. (b) Up to there :math:`\tilde\psi = \psi` and
the second sum is empty. (c) :math:`A` is multiplied by the number, so that :math:`g_i`, and
with it :math:`h_i`, stays. (d) With :math:`j` alone at :math:`s`, and set aside, the failures
that are left at :math:`s` are none, and their :math:`dB` and residuals are 0. Without weights
the variance is :math:`\sum A^{-1} X_i X_i' A^{-1} dN_i`, the same with :math:`w = 1`.
:math:`\blacksquare`

What is not proven
------------------

- *The limit 1/2.* Theorem 3 holds with any limit. Above a half a unit has more of a say in its
  own fitted hazard than all others at risk have together (the sum of their shares is
  :math:`1 - h`, in which some can be below 0), and two units alike keep the
  residuals. That the bounds are then about right was seen in simulations alone (below).
- *Why not at every time.* With the limit 0 the variance would be that of Theorem 3 alone.
  That is right given the weights and the hazards of the units. But if units of a different
  weight have a different hazard at the same covariates, which is what weights are often for,
  part (2) of Theorem 1 does not have the mean 0. In simulations of that case the variance by
  counts alone came out 10 to 50% too large, at the middle and the late ages.
- *Units that fail at one time.* The theorems on the mean are of units that fail one at a time.
  For ties SurPyval sets aside each unit above the limit, and units that fail together where no
  survivor tells of their covariates (more than Theorem 2 (c) covers, as their residuals need
  not all be 0: that errs to the wide side). It gives each the variance of its own count, as the
  fit without weights does.
- *Ties of heavy units that a light one survives* still lose most of their variance. Of three
  units alike, two of the weight 100 that fail together and one of the weight 1 that survives,
  each has a leverage of 0.4975, and the residuals have :math:`3.7 \cdot 10^{-5}` where the
  counts have 0.495. This is a known limit. A rule for the units that fail together would also
  take in grouped ages, at which half of a thousand units can rightly fail at one inspection and
  the residuals are right.
- *Below the limit* the residuals keep leaving out the part :math:`h`. In simulations with 50
  units, at a fixed time before the middle, the variance of the estimate was 0.28, the mean of
  the residuals' variance 0.19, and that of this one 0.23.
- *With a penalty* :math:`B^*` is not the cumulative hazard but what the penalised fit is on
  average about, and the bounds are about that, as before.
- *Theorem 3 is of the mean of the variance*, and the bounds take the estimate as normal. With a
  few units at risk neither is close.

**Simulations.** The share of 95% Wald bounds on a covariate's cumulative effect (``plain``, on
its own scale) that held the true value. Hazards of 1 and 2 at the two levels of a covariate
(or :math:`1 + z` with :math:`z` even between 0 and 1), a part of the units withdrawn, weights
log-normal and independent of the hazard; in the lines "telling" the weights are 3 and 1 and
the hazards 1.6 and 0.4 times as large. There were 500 to 1,500 fits a line, 299 in the least.

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Units, covariate, time
     - Residuals alone
     - Counts at :math:`h = 1` alone
     - Counts above :math:`h = 1/2`
   * - 50, two levels, median event time
     - 0.93
     - 0.93
     - 0.93
   * - 50, two levels, first failure above 1/2
     - 0.76
     - 0.83
     - 0.95
   * - 50, two levels, last time
     - 0.70
     - 0.90
     - 0.95
   * - 200, two levels, last time
     - 0.71
     - 0.89
     - 0.94
   * - 50, a number, last time
     - 0.51
     - 0.88
     - 0.98
   * - 50, two levels, telling, last time
     - 0.75
     - 0.92
     - 0.95
   * - 200, two levels, telling, last time
     - 0.75
     - 0.94
     - 0.95

A failure with :math:`h = 1` was in 61 to 71% of the weighted fits of 20 to 200 units with one or
two covariates, nearly always one of the last few. One above 1/2 was in 85 to 99%. The event
times from it on were 19 to 41% of all with 20 units, 8 to 17% with 50 and 2 to 4% with 200.
