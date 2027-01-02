:orphan:

The Variance of a Cox Model's Curve With Weights
================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

This page is about the Wald bounds of the predicted curves of ``CoxPH.fit(..., w=w)`` and
``CoxPH.fit_tvc(..., w=w)``. Their variance was that of a fit without weights with a weight in
the place of a count. That is what R's ``survfit`` gives for a weighted ``coxph``. It changes
with the scale of the weights, and is wrong at every scale where the weights differ. Here is
the variance that stands in its place, and what is shown of it.

The setting
-----------

Unit :math:`i` has the covariates :math:`Z_i`, the weight :math:`w_i > 0`, enters at
:math:`l_i` and leaves at :math:`x_i`; :math:`dN_i(s)` is 1 where it fails at :math:`s`. With
:math:`\beta` the fitted coefficients let :math:`e_i = w_i e^{\beta' Z_i}`, and let
:math:`S_0(s)` and :math:`S_1(s)` be the sums of :math:`e_i` and :math:`e_i Z_i` over the units
at risk at :math:`s`. With Breslow's ties

.. math::

    d\Lambda(s) = \frac{\sum_i w_i\, dN_i(s)}{S_0(s)}, \quad E = \frac{S_1}{S_0}, \quad
    \hat H(t \mid z) = e^{\beta' z} \Lambda(t), \quad
    q(t) = \int_0^t (z - E)\, d\Lambda , \quad \Gamma(t) = \int_0^t \frac{d\Lambda}{S_0} .

The coefficients solve :math:`U(\beta) = \sum_i w_i U_i = 0` with
:math:`U_i = \int (Z_i - E)\, d\hat M_i` and
:math:`d\hat M_i = dN_i - Y_i e^{\beta' Z_i} d\Lambda`, :math:`Y_i` being 1 while the unit is at
risk; :math:`I` is the information, and it has an inverse. Let

.. math::

    D_i = w_i I^{-1} U_i , \qquad a_i(t) = \int_0^t \frac{w_i}{S_0}\, d\hat M_i .

:math:`D_i` is the unit's weighted dfbeta, the square of which makes up the robust covariance
:math:`\Sigma = \sum_i D_i D_i'` of the coefficients. The variance is

.. math::

    \widehat V(t \mid z) = e^{2 \beta' z} \sum_i \bigl\{ a_i(t) + q(t)' D_i \bigr\}^2 =
    e^{2 \beta' z} \bigl\{ A(t) + 2 q(t)' C(t) + q(t)' \Sigma\, q(t) \bigr\} ,

:math:`A = \sum a_i^2` and :math:`C = \sum a_i D_i`. A row that counts :math:`n` units is
:math:`n` units. With clusters (the rows of one unit in ``fit_tvc``) the terms of a cluster are
added before they are squared.

What it is
----------

**Theorem 1.** (Influence.) *The derivative of* :math:`\hat H(t \mid z)` *in the log of the
weight* :math:`w_i`, *the coefficients being fitted again, is*
:math:`e^{\beta' z} \{ a_i(t) + q(t)' D_i \}`.

*Proof.* :math:`U(\beta, w) = 0` has the derivative :math:`-I` in :math:`\beta`. In
:math:`\log w_i`, with :math:`\beta` held: :math:`U = \sum_j w_j \int Z_j dN_j - \int E\,
\sum_j w_j dN_j`, where the last has the derivatives :math:`\int E\, w_i dN_i` and, through
:math:`E`, :math:`\int e_i Y_i (Z_i - E) / S_0 \cdot \sum_j w_j dN_j = \int e_i Y_i (Z_i - E)\,
d\Lambda`. Together it is :math:`w_i \int (Z_i - E) d\hat M_i = w_i U_i`. So by the theorem on
implicit functions :math:`\partial \beta / \partial \log w_i = D_i`. With :math:`\beta` held
:math:`\Lambda(t)` has the derivative :math:`\int w_i dN_i / S_0 - \int e_i Y_i d\Lambda / S_0
= a_i(t)`. In :math:`\beta`, :math:`\Lambda(t)` has :math:`-\int E\, d\Lambda`, and
:math:`e^{\beta' z} \Lambda` has :math:`e^{\beta' z} (z \Lambda - \int E\, d\Lambda) =
e^{\beta' z} q(t)`. The chain rule gives the sum. :math:`\blacksquare`

*Efron's ties.* With :math:`m` failures at one time, of the mean weight :math:`\bar w`,
:math:`\Lambda` grows by :math:`\bar w \sum_{k < m} 1 / S_k`, :math:`S_k = S_0 - (k/m) D_0`, with
:math:`D_0` the sum of :math:`e_i` over the failures. The same steps give

.. math::

    a_i = \sum_s \Bigl[ \frac{w_i\, dN_i}{m} \sum_k \frac{1}{S_k} -
    e_i \bar w \sum_k \frac{Y_i - (k/m)\, dN_i}{S_k^2} \Bigr] ,

which is what SurPyval has for them, with Efron's :math:`U_i` and :math:`I`.

**Theorem 2.** (Scale.) *If all weights are multiplied by one number,* :math:`\widehat V` *stays
as it is. The variance*

.. math::

    e^{2 \beta' z} \Bigl\{ \int \frac{d\Lambda}{S_0} + q' \Sigma\, q \Bigr\}

*that it replaces does not: its first part is divided by the number.*

*Proof.* :math:`\beta`, :math:`E` and :math:`\Lambda` do not change, and :math:`S_0` and
:math:`I` are multiplied by the number :math:`\kappa`. So :math:`w_i / S_0`, :math:`a_i` and
:math:`D_i = w_i I^{-1} U_i` do not change, while :math:`\int d\Lambda / S_0` is divided by
:math:`\kappa`. :math:`\blacksquare`

**Theorem 3.** (Whose mean it has.) *Let the failures be counting processes, no two at one
time, with intensities* :math:`Y_i e^{\beta' Z_i} \lambda(s)` *given the past, for the one*
:math:`\lambda` *and the true* :math:`\beta`, *and let the weights and covariates be known just
before each time and* :math:`w_i / S_0` *and* :math:`w_i (Z_i - E)` *be bounded. With* :math:`\beta` *known, the variance of*
:math:`\Lambda(t) - \int_0^t \mathbb 1(S_0 > 0) \lambda\, ds` *is*

.. math::

    E \sum_i \int_0^t \Bigl(\frac{w_i}{S_0}\Bigr)^2 dN_i ,

*with* :math:`w_i^2` *and not* :math:`w_i`. *Its covariance with the score*
:math:`\sum_i \int w_i (Z_i - E) dM_i` *is*
:math:`E \int_0^t \sum_i Y_i w_i^2 e^{\beta' Z_i} (Z_i - E) \lambda / S_0\, ds`, *which is 0 if
all weights are the same.*

*Proof.* :math:`\Lambda(t) - \int \mathbb 1(S_0 > 0) \lambda ds = \sum_i \int (w_i / S_0) dM_i`,
as :math:`\sum_i w_i Y_i e^{\beta' Z_i} = S_0`. These are integrals of known, bounded functions
by martingales that are uncorrelated given the past, so that the variance is the mean of
:math:`\int \sum_i (w_i / S_0)^2 Y_i e^{\beta' Z_i} \lambda\, ds`, which is that of the sum over
the failures. The covariance is the mean of the integral of the products. With one weight
:math:`w` it is :math:`w^2 \sum_i Y_i e^{\beta' Z_i} (Z_i - E) = w\, (S_1 - E S_0) = 0`.
:math:`\blacksquare`

So unequal weights make the baseline and the coefficients depend on each other in a sample,
since :math:`\sum e_i w_i (Z_i - E)` is then not 0, and on average those that go with a
covariate do. :math:`C` cannot be left out.

The last ages
-------------

**Theorem 4.** *Let unit* :math:`j` *alone fail at* :math:`s`, *with the share*
:math:`h = e_j / S_0(s)` *of the risk. (a) What the time adds to* :math:`a_j` *is*
:math:`(1 - h)\, w_j / S_0`, *and to the* :math:`a_i` *of another unit at risk*
:math:`-(e_i / S_0)\, w_j / S_0`. *For* :math:`h = 1` *it adds nothing to any, whatever the data
are. (b) What it adds to the scores is no more than a multiple of* :math:`1 - h`:
:math:`Z_j - E = (1 - h) (Z_j - E_-)`, *with* :math:`E_-` *the mean over the others at risk.*

*Proof.* (a) There :math:`d\Lambda = w_j / S_0`, so that :math:`d\hat M_j = 1 - e_j / S_0` and
:math:`d\hat M_i = -e^{\beta' Z_i} w_j / S_0`. With :math:`h = 1` there is no other unit at risk.
(b) :math:`E = h Z_j + (1 - h) E_-`. The failure of :math:`j` adds
:math:`w_j (Z_j - E)(1 - h)` to its own weighted score and :math:`-e_i (Z_i - E) w_j / S_0` to
those of the others, whose shares :math:`e_i / S_0` add up to :math:`1 - h`.
:math:`\blacksquare`

So the residuals say nothing of the baseline's variance at such a failure, though Theorem 3
gives it :math:`(w_j / S_0)^2`, while the coefficients have nothing at stake there. A failure with :math:`h > 1/2` is therefore set aside: it has
:math:`(w_j / S_0)^2` in :math:`A`, and is left out of the :math:`a_i`, also in :math:`C`. So
are failures at one time that no unit survives. By Theorem 3, applied to the integrals over the
times and units with :math:`h > 1/2` alone (which is known just before each time), the mean of
these squares is the variance of that part, and the two parts are uncorrelated.

One pass
--------

**Theorem 5.** *While a unit is at risk* :math:`a_i(t) = K - e_i \Gamma_s(t)`, *with*
:math:`\Gamma_s(t)` *the sum of* :math:`d\Lambda / S_0` *from any event time* :math:`s` *of its
own on, and* :math:`K` *what* :math:`a_i` *was before* :math:`s`; *after it has left, it is
constant. A cluster's is a line* :math:`K - R\, \Gamma_s` *between the times at which one of
its rows enters or leaves. So* :math:`A(t)` *and* :math:`C(t)` *at every event time are had from the sums of*
:math:`K^2`, :math:`K R`, :math:`R^2`, :math:`K D` *and* :math:`R D` *over the stretches that
hold the time.*

*Proof.* Before it leaves a unit has :math:`-\int e_i d\Lambda / S_0` from its entry on, which
is what it had before :math:`s` and :math:`-e_i \Gamma_s`, and nothing is added after
:math:`x_i`. Sums of lines are lines. The rest is
:math:`(K - R \Gamma_s)^2 = K^2 - 2 \Gamma_s K R + \Gamma_s^2 R^2` and
:math:`(K - R \Gamma_s) D = K D - \Gamma_s R D`. :math:`\blacksquare`

SurPyval cuts the stretches into the pieces of a binary tree over the event times, and takes
:math:`s` as the first time of the piece. For a unit at risk both :math:`K \le 0` and
:math:`-e_i \Gamma_s \le 0`, so that nothing cancels, also where late entrants have a million
times the risk of those before them. It takes the rows times the logarithm of the number of event
times.

What is not proven
------------------

- *With estimated coefficients* Theorem 3 is not shown, nor that :math:`\widehat V` is close to
  the variance in large samples where hazards differ between units of different weights. The
  second is what a sum of squared influences is for (Lin and Wei 1989, for the coefficients).
- *Efron's ties* have Theorem 1's derivative, and Theorem 2, but not Theorem 3.
- *The limit 1/2*, and that the covariance of a failure that is set aside with the coefficients
  can be left out, rest on the simulations below.
- *Ties of heavy units that a light one survives* lose most of their variance still: no one of
  them has a share above 1/2, and a unit survives. This is a known limit. A rule for the units
  that fail together would also take in grouped ages, at which half of a thousand units can
  rightly fail at one inspection and the residuals are right.
- With two or three units at risk and none above 1/2 the residuals still leave out a part of the
  variance (a half for two alike), as every robust variance does.

**Simulations.** The share of 95% ``log-log`` bounds on the survival at :math:`z = 1` that held
the true value; hazards of 1 and 2.01 at the two levels of a covariate, some units withdrawn, 300
to 600 fits for each number. "Independent": log-normal weights, whose logs
have the standard deviation 0.7. "Telling": weights of 3 and 1 for
units whose hazards are 1.6 and 0.4 times as large; the true value is the curve that the fit
tends to in a population of 400,000.

.. list-table::
   :header-rows: 1
   :widths: 28 12 20 20 20

   * - Weights
     - Units
     - Median age
     - 5 at risk
     - Last age
   * - Independent
     - 50
     - 0.93
     - 0.92
     - 0.95
   * -
     - 200
     - 0.95
     - 0.94
     - 0.95
   * -
     - 800
     - 0.96
     - 0.91
     - 0.96
   * - Telling
     - 50
     - 0.93
     - 0.94
     - 0.95
   * -
     - 200
     - 0.95
     - 0.96
     - 0.95
   * -
     - 800
     - 0.95
     - 0.91
     - 0.96

The variance that it replaces held it 0.89, 0.85 and 0.84 of the time at the median age, for
independent weights and 50, 200 and 800 units.
