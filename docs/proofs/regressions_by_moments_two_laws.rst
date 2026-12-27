:orphan:

LogNormal and LogLogistic Regressions by Moments and by Spacings
================================================================

*In plain words.*

- **By moments** both steps have one answer each, found directly. The
  coefficients are those of every accelerated life by moments. The spread that is
  left gives the second parameter: by a formula for the LogNormal, in four steps
  for the LogLogistic (Theorem 1).
- **What moments can never return** (Theorem 2). A LogLogistic by moments has a
  shape above 2, whatever the ages are, and a LogNormal fitted to :math:`N` units a
  :math:`\sigma` below :math:`\sqrt{\log N}`. Ages from a LogLogistic with a shape
  between 1 and 2 give one just above 2, the nearer the more units there are
  (Theorem 4).
- **By spacings** the ages are brought to one value of the covariates, and the law
  is fitted to them. That has one answer too (Theorem 3). The coefficients can be
  taken from the means or from the logs of the ages. For these two laws the logs
  are the better way at every value of the parameters, and the only one of the two
  that does not need a mean (Theorem 5).

The page :doc:`direct_moments_and_spacings` is "the page on moments", and its
theorems are used by its numbers.


The model
---------

Unit :math:`i` has the age :math:`x_i > 0`, the covariates :math:`Z_i` and stands
for :math:`n_i` units; :math:`N = \sum n_i`. All have failed, and no window cuts
anything off. The ages are

.. math::

    x_i = e^{Z_i^{\mathsf T} b} \, T_i ,

:math:`T_i` from one law: a LogNormal with :math:`\mu, \sigma`, or a LogLogistic
with the scale :math:`\alpha` and the shape :math:`\beta`. (SurPyval's coefficients
are :math:`-b`: its covariates speed the ageing up.) Let
:math:`z_i = (1, Z_i)`, and let the matrix of the rows :math:`z_i` have *full rank*:
no covariate is a combination of the others and a constant.

**The means.** :math:`\theta = (a, b)` solves

.. math::
    :label: means

    \sum_i n_i (r_i - 1) \, z_i = 0 , \qquad r_i = x_i e^{-z_i^{\mathsf T} \theta} :

the ages over their fitted means average 1 and are uncorrelated with every
covariate. These are the slopes of :math:`-Q`, :math:`Q(\theta) = \sum_i n_i
(z_i^{\mathsf T} \theta + r_i)`. Each term is strictly convex in
:math:`z_i^{\mathsf T} \theta` and grows without end both ways, so with full rank
:math:`Q` has one lowest point, and :eq:`means` one answer. The law of :math:`T`
does not come into it.

**The logs.** :math:`\theta = (a, b)` makes :math:`\sum_i n_i (\log x_i -
z_i^{\mathsf T} \theta)^2` least: one linear system, with one answer under the same
condition.


By moments
----------

Let :math:`r_i` be those of :eq:`means`, and :math:`v = \frac1N \sum n_i (r_i -
1)^2` their variance: the square of the relative spread, which the covariates do
not change.

**Theorem 1.** *Let the ranks be full and the ages not fitted exactly:*
:math:`v > 0`. *Then exactly one LogNormal regression, and exactly one LogLogistic
regression, has the coefficients* :math:`b`, *the mean* :math:`e^a` *at*
:math:`Z = 0` *and the relative variance* :math:`v`:

.. math::

    \sigma^2 = \log(1 + v) , \quad \mu = a - \tfrac12 \sigma^2 ; \qquad\quad
    \frac{\tan w}{w} = 1 + v , \quad \beta = \frac{\pi}{w} , \quad
    \alpha = e^a \frac{\sin w}{w} , \quad 0 < w < \frac{\pi}{2} .

*The four steps of Theorem 3 of the page on moments, with* :math:`p = v / (1 +
v)`, *bring* :math:`w^2` *within* :math:`1.7 \cdot 10^{-18}` *of itself but for
rounding.*

*Proof.* A LogNormal has the mean :math:`e^{\mu + \sigma^2 / 2}` and the mean
square :math:`e^{2 \mu + 2 \sigma^2}`: the second over the square of the first is
:math:`e^{\sigma^2}`, which is to be :math:`1 + v`. For the LogLogistic the mean is
:math:`\alpha w / \sin w` and the same ratio :math:`\tan(w) / w`, as shown there,
and Theorem 3 there is for every :math:`p` in :math:`(0, 1)`.
:math:`\blacksquare`

Without covariates this is the one-sample fit by moments: :math:`e^a` is then the
mean, and :math:`v` the variance over its square.

**Theorem 2.** (What moments can never return.) *For* :math:`N \ge 2` *units*

.. math::

    v < N - 1 , \qquad \sigma < \sqrt{\log N} , \qquad
    \beta > 2 + \frac{8}{\pi^2 N} .

*Proof.* The :math:`r_i` are above 0 and by the first line of :eq:`means` sum to
:math:`N`, each counted :math:`n_i` times. So the sum of their squares is below
:math:`N^2`, and :math:`v = \frac1N \sum n_i r_i^2 - 1 < N - 1`. So
:math:`\sigma^2 < \log N`. For :math:`\beta`, the page on moments shows
:math:`\beta - 2 \ge 8 (1 - p) / \pi^2`, and :math:`1 - p = 1 / (1 + v) > 1 / N`.
:math:`\blacksquare`

For 20, 60 and 200 units that is a :math:`\sigma` below 1.74, 2.03 and 2.31. It is
no fault of the steps: a sample of 20 cannot show a relative spread that a
LogNormal with :math:`\sigma = 2` has, 7.3.


By spacings
-----------

Take coefficients :math:`b`, from the means or from the logs. The ages *brought to*
:math:`Z = 0` are :math:`y_i = x_i e^{-Z_i^{\mathsf T} b}`. The law is fitted to
them by the product of spacings, as one sample.

**Theorem 3.** *With full rank, and two of the* :math:`y_i` *different, there is
exactly one answer, and the steps of Theorem 5 of the page on moments reach it from
any start. Let the covariates be written in another way,* :math:`Z_i' = A Z_i + d`
*with an* :math:`A` *that can be inverted, or the ages in another unit. Then the
answer gives each unit the same law as before, in that unit.*

*Proof.* The first part is that theorem: the logs of the ages of both laws are a
family with a place and a scale, with failures at two different ages. For the
second, the new :math:`z_i'` span the same columns and the constant is among them.
So :math:`z_i^{\mathsf T} \theta` stays what it is, by the one answer of the means
and of the logs, and another unit adds a constant to :math:`a`, as each
:math:`r_i`, or each :math:`\log x_i - z_i^{\mathsf T} \theta`, stays what it is.
The :math:`y_i` are :math:`e^{-Z_i^{\mathsf T} b}` times the ages, so all of them
are multiplied by one number :math:`k`, the same for all units. The product of the
spacings depends on the law only through the chances of the ages, and
:math:`T` has the chances of :math:`y_i` that :math:`kT` has of :math:`k y_i`. So
the one best law becomes that of :math:`kT`, and brought back to unit :math:`i`
the number :math:`k` drops out. :math:`\blacksquare`

Where all :math:`y_i` are the same the ages are fitted exactly, by either way, and
nothing is left for the second parameter: there is no answer.


Which coefficients
------------------

Let now the units be a random sample, :math:`n_i = 1`, the covariates bounded, with
a variance matrix :math:`C` that can be inverted, and :math:`T` independent of them.

**Theorem 4.** *(a) If* :math:`T` *has a mean, the coefficients from the means tend
to the true ones as* :math:`N` *grows, with probability 1.*

*(b) If* :math:`T` *is LogLogistic with a shape above 1 and at most 2, then*
:math:`v \to \infty`, *and the shape by moments tends to 2.*

*Proof.* (a) Let :math:`e^{a_0}` be the mean of :math:`T` and
:math:`\theta_0 = (a_0, b_0)`. :math:`Q / N` tends to
:math:`E[ z^{\mathsf T} \theta + e^{z^{\mathsf T}(\theta_0 - \theta)} ]` at each
:math:`\theta`, with probability 1, and so at all :math:`\theta` with rational
entries at once. What is under :math:`E` is least where
:math:`z^{\mathsf T} \theta = z^{\mathsf T} \theta_0`; that this holds with
probability 1 needs :math:`\theta = \theta_0`, as :math:`C` can be inverted. Convex
functions that converge at a dense set of points to a finite convex one do so evenly
on bounded sets; so on a small sphere about :math:`\theta_0` :math:`Q / N` is in the
end above its value at :math:`\theta_0`, and its lowest point is inside.

(b) By (a) :math:`|z_i^{\mathsf T} (\theta - \theta_0)| \le \delta` for all units,
with a :math:`\delta \to 0`. So :math:`r_i \ge e^{-\delta} e^{-a_0} T_i`, and
:math:`1 + v \ge e^{-2 \delta - 2 a_0} \frac1N \sum T_i^2`. :math:`T^2` has no
finite mean for a shape of at most 2, so this grows without end. Then
:math:`\tan(w) / w \to \infty`, :math:`w \to \pi / 2` and :math:`\beta \to 2`.
:math:`\blacksquare`

**Theorem 5.** *In large samples* :math:`\sqrt N` *times the error of the
coefficients* :math:`b` *is normal with the variance matrix* :math:`\kappa \,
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

*The* :math:`\kappa` *of the logs is below that of the means at every*
:math:`\sigma` *and every shape.*

*Proof.* *The means.* The slopes of :math:`Q / N` at :math:`\theta_0` are minus the
mean of :math:`(r_i - 1) z_i`, with :math:`r = e^{-a_0} T` independent of
:math:`z`, of mean 1 and of variance :math:`\kappa`, the relative variance of
:math:`T`. Their variance matrix is :math:`\kappa \, E[z z^{\mathsf T}] / N`, and
the matrix of second slopes tends to :math:`E[r z z^{\mathsf T}] = E[z z^{\mathsf
T}]`, at :math:`\theta_0` and at points that tend to it. So the error is normal with
:math:`\kappa \, E[z z^{\mathsf T}]^{-1} / N`, whose block of the covariates is
:math:`\kappa \, C^{-1} / N`. *The logs* are least squares, with the variance of
:math:`\log T` for :math:`\kappa`.

*Maximum likelihood.* :math:`\log x = z^{\mathsf T} \theta + W / s`, with
:math:`W` normal or logistic and :math:`s` one over the scale. Move the covariates
so that their means are 0, which changes :math:`a` only. The slope of the
log-likelihood in :math:`b` is then :math:`Z` times a function of :math:`W`, and
those in :math:`a` and :math:`s` are functions of :math:`W` alone. So their
products have the mean 0, and the information on :math:`b` is by itself: :math:`s^2
E[h'(W)^2] \, C`, with :math:`h` the log of the density of :math:`W`.
:math:`E[h'^2]` is 1 for the normal and :math:`\frac13` for the logistic.

*The logs below the means.* :math:`e^{\sigma^2} - 1 > \sigma^2`. The series of
:math:`\tan(w) / w - 1` starts with :math:`w^2 / 3` and has only terms above 0, so
it is above :math:`w^2 / 3 = \pi^2 / (3 \beta^2)`. :math:`\blacksquare`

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

By moments the second parameter comes out too low in a LogNormal of wide spread (1.52
on average for a :math:`\sigma` of 2, from 200 units), and too high in a LogLogistic
of a low shape (:math:`\log \beta` too high by 0.40 at a shape of 1.5, from 200). By
spacings with the logs it is about as close as by maximum likelihood, and errs a
little the other way: to a wider spread, where maximum likelihood errs to a narrower
one.


What is not proven
------------------

- That the fit by spacings in two steps is as good as one that would move the
  coefficients and the law together. It is not the highest point of any one measure.
- What the means do at a LogLogistic shape of 1 or below, where :math:`T` has no
  mean. Theorem 4 does not reach it.
- How small samples behave: the errors above are of large ones.
