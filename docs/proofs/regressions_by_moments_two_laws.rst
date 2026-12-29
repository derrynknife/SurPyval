:orphan:

LogNormal and LogLogistic Regressions by Moments and by Spacings
================================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.*

- **The LogLogistic by moments** has one answer, found directly: the coefficients of
  every accelerated life by moments, and then the shape in four steps from the spread
  that is left (Theorem 1). Its shape is above 2, whatever the ages are (Theorem 2).
  Ages from a LogLogistic with a shape between 1 and 2 give one that goes to 2 as the
  number of units grows (Theorem 4).
- **The LogNormal by moments** is by those of the logs of the ages, as in SurPyval's fit
  of one sample: it is least squares, and the answer is that of maximum likelihood.
- **By spacings** the ages are brought to one value of the covariates, and the law is
  fitted to them. That has one answer too (Theorem 3). For these two laws SurPyval takes
  the coefficients from least squares on the logs of the ages, and not from the means.
  They are the more precise in large samples, for every :math:`\sigma` and every shape
  above 2 (Theorem 5), and need no mean.

This page goes on from :doc:`regressions_by_moments`, "the Weibull page", which has the
Weibull, the coefficients by moments and Newton's steps to them. The page
:doc:`direct_moments_and_spacings` is "the page on moments". Their theorems are used by
their numbers there.


The model
---------

As on the Weibull page: :math:`n_i` units failed at the age :math:`x_i > 0` with the
covariates :math:`z_i`, :math:`N = \sum n_i`, nothing is censored and there is no
window; :math:`u_i = (1, z_i)`, and by (R) no covariate is a mix of the others and a
constant. The ages are

.. math::

    x = e^{\eta} \, r , \qquad \eta = u' \theta ,

with :math:`r` from one law for all units: here a LogNormal with :math:`\mu, \sigma`,
or a LogLogistic with the scale :math:`\alpha` and the shape :math:`\beta`.
:math:`\theta = (\theta_0, \gamma)`, and SurPyval's coefficients are
:math:`-\gamma`.

**From the means.** :math:`\theta` solves

.. math::

    \sum_i n_i (r_i - 1) \, u_i = 0 , \qquad r_i = x_i e^{- u_i' \theta} . \qquad (1)

By Theorem 1 of the Weibull page there is exactly one solution, and by Theorem 3 there
Newton's steps reach it from any start. The law of :math:`r` does not come into either.

**From the logs.** :math:`\theta` makes :math:`\sum_i n_i (\log x_i - u_i'
\theta)^2` least. That is one linear system, and by (R) it has one answer.


By moments
----------

**The LogNormal.** ``LogNormal.fit(how="MOM")`` matches the mean and the variance of the
logs of the ages, and not of the ages. The same reading here asks that the logs have
nothing to do with any covariate about their fitted means: that is the answer from the
logs, with

.. math::

    \mu = \theta_0 , \qquad
    \sigma^2 = \frac1N \sum_i n_i \left( \log x_i - u_i' \theta \right)^2 .

It is the answer of maximum likelihood, as in every normal regression, with the same
:math:`N` below the sum. (The mean and the variance of the *ages* would give
:math:`\sigma^2 = \log(1 + V)`, :math:`V` as below, with the coefficients from the means.
That is another estimate, which SurPyval's regressions do not use: it is always below
:math:`\sqrt{\log N}`, as in the proof of Theorem 2, and its coefficients are less precise
by Theorem 5.)

**The LogLogistic.** Let :math:`r_i` be those of (1), and :math:`V = \frac1N \sum n_i
(r_i - 1)^2` their variance: the square of the relative spread, which the covariates do
not change.

**Theorem 1.** *Let the covariates not explain every age, which is* :math:`V > 0`
*(Theorem 4 of the Weibull page). Then exactly one LogLogistic regression has the
coefficients* :math:`\gamma`, *the mean* :math:`e^{\theta_0}` *at* :math:`z = 0` *and the
relative variance* :math:`V`:

.. math::

    \frac{\tan w}{w} = 1 + V , \quad \beta = \frac{\pi}{w} , \quad
    \alpha = e^{\theta_0} \frac{\sin w}{w} , \quad 0 < w < \frac{\pi}{2} .

*The four steps of Theorem 3 of the page on moments, with* :math:`p = V / (1 + V)`,
*bring* :math:`w^2` *within* :math:`1.7 \cdot 10^{-18}` *of itself but for rounding.*

*Proof.* The mean is :math:`\alpha w / \sin w`, and the mean square over the square of the
mean :math:`\tan(w) / w`, which is to be :math:`1 + V`, as shown there. Theorem 3 there is
for every :math:`p` in :math:`(0, 1)`. :math:`\blacksquare`

Without covariates this is the one-sample fit by moments.

**Theorem 2.** (What moments can never return.) *For* :math:`N \ge 2` *units*

.. math::

    V < N - 1 , \qquad \beta > 2 + \frac{8}{\pi^2 N} .

*Proof.* The :math:`r_i` are above 0 and by the first line of (1) sum to :math:`N`, each
counted :math:`n_i` times. So the sum of their squares is below :math:`N^2`, and
:math:`V = \frac1N \sum n_i r_i^2 - 1 < N - 1`. The page on moments shows :math:`\beta - 2
\ge 8 (1 - p) / \pi^2`, and :math:`1 - p = 1 / (1 + V) > 1 / N`. :math:`\blacksquare`


By spacings
-----------

Take :math:`\gamma` from the means or from the logs. The ages *brought to* the
covariates 0 are :math:`y_i = x_i e^{- \gamma' z_i}`. The law is fitted to them by the
product of spacings, as one sample.

**Theorem 3.** *Let there be* :math:`N \ge 2` *units. If the covariates do not explain
every age there is exactly one answer, and the steps of Theorem 5 of the page on moments
reach it from any start. If they do, all* :math:`y_i` *are the same and there is none. In other units of the ages or of the
covariates (Theorem 8 of the Weibull page) it is the same law at each unit.*

*Proof.* If all :math:`y_i` are the same, :math:`\log x_i = \log y + \gamma' z_i`: the
covariates explain every age. If they do, :math:`\log x_i = u_i' \theta_0`, then
:math:`\theta_0` solves (1) and makes the sum of the squares 0, so it is the one answer
of either way, and all :math:`y_i` are the same. Two different :math:`y_i` are failures
at two different ages, and the logs of a LogNormal and of a LogLogistic are two of the
seven families of the page on moments: Theorem 5 there, and Theorem 7 of the page on
other measures. At one age there is no best law, as in Theorem 5 of the Weibull page:
steeper with its median there is better without limit, as the mode of both densities is
their middle.

*Units.* For the means this is Theorem 8 of the Weibull page. For the logs, the mixes of
1 and the covariates are the same as before in other units of the covariates, and
another unit of the ages adds one number to all :math:`\log x_i`, which
:math:`\theta_0` takes up: so each :math:`\log x_i - u_i' \theta` stays what it is.
Either way all :math:`y_i` are multiplied by one number, and the law's scale with them.
:math:`\blacksquare`

Which coefficients
------------------

Let now the units be a random sample, :math:`n_i = 1`, :math:`x = e^{\gamma' z} T`, the
covariates bounded, with a variance matrix :math:`C` that has an inverse, and :math:`T`
independent of them. :math:`\hat \theta` is the answer from the sample.

**Theorem 4.** *(a) If* :math:`T` *has a mean* :math:`e^{\theta_0}`, *then from the
means* :math:`\hat \theta \to \theta = (\theta_0, \gamma)` *as* :math:`N` *grows, with
probability 1.*

*(b) If* :math:`T` *is LogLogistic with a shape above 1 and at most 2, then*
:math:`V \to \infty`, *and the shape by moments tends to 2.*

*Proof.* (a) With :math:`Q` of the Weibull page, :math:`Q(t) / N` tends to :math:`E[ u' t +
e^{u'(\theta - t)} ]` at each :math:`t`, with probability 1, and so at all :math:`t`
with rational entries at once. What is under :math:`E` is least, 1 more than :math:`u'
\theta`, only where :math:`u' t = u' \theta`. That this holds with probability 1 needs
:math:`t = \theta`, as :math:`C` has an inverse. Convex functions that converge at a
dense set of points to a finite convex one do so evenly on bounded sets. So on a small
sphere about :math:`\theta` :math:`Q / N` is in the end above its value at
:math:`\theta`, and its lowest point is inside.

(b) By (a) :math:`|u_i' (\hat \theta - \theta)| \le \delta` for all units, with a
:math:`\delta \to 0`, as the covariates are bounded. So :math:`r_i \ge e^{-\delta -
\theta_0} T_i`, and :math:`1 + V \ge e^{-2 \delta - 2 \theta_0} \frac1N \sum T_i^2`.
:math:`T^2` has no finite mean for a shape of at most 2, so this grows without end. Then
:math:`\tan(w) / w \to \infty`, :math:`w \to \pi / 2` and :math:`\beta \to 2`.
:math:`\blacksquare`

**Theorem 5.** *In large samples* :math:`\sqrt N` *times the error of the
coefficients* :math:`\gamma` *is normal with the variance matrix* :math:`\kappa \,
C^{-1}`, *with*

.. list-table::
   :header-rows: 1

   * - :math:`\kappa`
     - LogNormal
     - LogLogistic
   * - from the means
     - :math:`e^{\sigma^2} - 1`
     - :math:`\tan(w) / w - 1`, :math:`w = \pi / \beta`, for a shape above 2
   * - from the logs
     - :math:`\sigma^2`
     - :math:`\pi^2 / (3 \beta^2)`
   * - maximum likelihood
     - :math:`\sigma^2`
     - :math:`3 / \beta^2`

*The* :math:`\kappa` *of the logs is below that of the means at every* :math:`\sigma`
*and at every shape above 2.*

*Proof.* *The means.* The slope of :math:`Q / N` at :math:`\theta` is minus the mean of
:math:`(r_i - 1) u_i`, with :math:`r = e^{-\theta_0} T` independent of :math:`u`, of mean
1 and of variance :math:`\kappa`, the variance of :math:`T` over the square of its mean.
The variance matrix of that is :math:`\kappa \, E[u u'] / N`, and the matrix of second
slopes tends to :math:`E[r u u'] = E[u u']`, at :math:`\theta` and at points that tend to
it. So the error of :math:`\hat \theta` is normal with :math:`\kappa \, E[u u']^{-1} /
N`, whose block of the covariates is :math:`\kappa \, C^{-1} / N`. *The logs* are least
squares, with the variance of :math:`\log T` for :math:`\kappa`.

*Maximum likelihood.* :math:`\log x = m + \gamma' z + W / b`, with :math:`W` normal or
logistic and :math:`b = 1 / \sigma` or :math:`\beta`. Take the covariates about their
means, which changes :math:`m` only. The slope of the log-likelihood in :math:`\gamma`
is then :math:`z` times a function of :math:`W`, and those in :math:`m` and :math:`b` are
functions of :math:`W` alone. So their products have the mean 0, and the information on
:math:`\gamma` is by itself: :math:`b^2 E[h'(W)^2] \, C`, with :math:`h` the log of the
density of :math:`W`. :math:`E[h'^2]` is 1 for the normal and :math:`\frac13` for the
logistic. That the error is normal with one over the information is the classical result
for such families. It is not only quoted: for the LogNormal the most likely coefficients
are those of least squares, and for the LogLogistic the limit is proven in Lean (``TwoLawsLikelyLaw.lean``
in ``docs/proofs/lean``), as is every other row of the table.

*The logs below the means.* :math:`e^{\sigma^2} - 1 > \sigma^2`. The series of
:math:`\tan(w) / w - 1` starts with :math:`w^2 / 3` and has only terms above 0, so
it is above :math:`w^2 / 3 = \pi^2 / (3 \beta^2)`. :math:`\blacksquare`

At a shape of 2 or below the logs keep their :math:`\kappa`. The means have none, as the
variance of :math:`T` is infinite: Theorem 4 says that they arrive where there is a mean,
and not how fast. That they do worse there is by computation, below.

The precision of maximum likelihood that each way keeps, its :math:`\kappa` over
theirs:

.. list-table::
   :header-rows: 1

   * -
     - LogNormal, :math:`\sigma` = 0.5, 1, 2
     - LogLogistic, shape 2.5, 3, 6
   * - from the means
     - 0.88, 0.58, 0.075
     - 0.33, 0.51, 0.81
   * - from the logs
     - 1, 1, 1
     - 0.91 at every shape (:math:`9 / \pi^2`)

*Other laws.* The Weibull is not like these two. There maximum likelihood has
:math:`\kappa = 1 / \beta^2`, and the logs :math:`\pi^2 / (6 \beta^2)`, which keeps
:math:`6 / \pi^2 = 0.61` at every shape. The means keep 0.95 at shape 0.7, 1 at
shape 1 and 0.92 at shape 2.

*In small samples*, by computation, which proves nothing: 1,000 samples of 20, 60 and
200 units at each of seven values, with a group and a normal number as covariates.
The spread (standard deviation) of the estimates of the second coefficient from
samples of 60:

.. list-table::
   :header-rows: 1

   * -
     - Maximum likelihood
     - From the logs
     - From the means
   * - LogNormal, :math:`\sigma = 0.5`
     - 0.067
     - 0.067
     - 0.070
   * - LogNormal, :math:`\sigma = 1`
     - 0.134
     - 0.134
     - 0.159
   * - LogNormal, :math:`\sigma = 2`
     - 0.262
     - 0.262
     - 0.416
   * - LogLogistic, shape 0.8
     - 0.293
     - 0.304
     - 0.626
   * - LogLogistic, shape 1.5
     - 0.156
     - 0.165
     - 0.261
   * - LogLogistic, shape 3
     - 0.077
     - 0.081
     - 0.098
   * - LogLogistic, shape 6
     - 0.041
     - 0.043
     - 0.044

The shape of a LogLogistic by moments comes out too high where the true one is low
(:math:`\log \beta` too high by 0.40 at a shape of 1.5, from 200 units, and by 0.09 at a
shape of 3). By spacings with the logs the second parameter is about as close as by
maximum likelihood, and errs a little the other way: to a wider spread, where maximum
likelihood errs to a narrower one.


What is not proven
------------------

- That the fit by spacings in two steps is as good as one that would move the
  coefficients and the law together. It is not the highest point of any one measure.
- What the means do at a LogLogistic shape of 1 or below, where :math:`T` has no
  mean. Theorem 4 does not reach it.
- How small samples behave: the errors above are of large ones.
