:orphan:

Weibull Regressions by Moments and by Spacings
==============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.*

- **The coefficients by moments.** Divide each age by its fitted mean. The
  coefficients are those for which these ratios are 1 on average and have nothing
  to do with any covariate. There is exactly one such answer if every unit has
  failed, at an age above 0, and no covariate repeats the others (Theorem 1). One
  look at any place can tell how far off it is (Theorem 2), and Newton's steps,
  halved where they overshoot, reach it from any start (Theorem 3).
- **The shape by moments.** It comes from the spread of the ratios, by five steps.
  There is one unless the covariates explain every age exactly (Theorem 4).
- **By spacings.** The ages are brought to one value of the covariates with those
  coefficients, and the product of the spacings of these has one peak, on the same
  data (Theorem 5). The spacings are not used for the coefficients, as they have a
  peak of their own between each two values at which two units change places
  (Theorem 6).
- **Proportional hazards** are the same model, and so is the answer (Theorem 7).
  Another unit of time changes the scale alone, and other units of the covariates
  their coefficients (Theorem 8).

"The page on moments and spacings" is ``direct_moments_and_spacings``, "the page
on regressions" is ``regressions`` and "the page on other measures"
``other_measures``. Their theorems are used by their numbers there.

The model and the data
----------------------

There are :math:`n_i \ge 1` units that failed at the known age :math:`x_i > 0`
with the covariates :math:`z_i`; nothing is censored and there is no window.
:math:`N = \sum n_i` and :math:`u_i = (1, z_i)`. We ask that

  **(R)** *no mix of 1 and the covariates is 0 at every row, but the mix with
  every factor 0.*

A covariate that breaks (R) is left out of the fit. The model is

.. math::

    x = e^{\eta} \, r , \qquad \eta = u' \theta , \qquad
    E \, r = 1 ,

with :math:`r` from one law for all units: :math:`e^{\eta}` is the mean age at the
covariates :math:`z`. For ``WeibullAFT`` :math:`r` is a Weibull with the shape
:math:`\beta` and the mean 1. SurPyval writes the model as
:math:`H = (e^{c' z} x / \alpha)^{\beta}`, so that

.. math::

    c = -(\theta_1, \dots, \theta_p) , \qquad
    \alpha = \frac{e^{\theta_0}}{\Gamma(1 + 1 / \beta)} .

The coefficients
----------------

They are the :math:`\theta` with

.. math::

    \sum_i n_i \left( x_i e^{- \eta_i} - 1 \right) u_i = 0 . \qquad (1)

With :math:`r_i = x_i e^{- \eta_i}` the first line says that the mean of the
:math:`r_i` is 1, and each other one, with it, that they are uncorrelated with that
covariate. At the true coefficients the left side has the expectation 0 for every
law of :math:`r` with the mean 1, and not only for a Weibull.

**Theorem 1.** (One answer.) *Equation (1) has exactly one solution. It is the
lowest point of*

.. math:: Q(\theta) = \sum_i n_i \left( x_i e^{- \eta_i} + \eta_i \right) ,

*which is strictly convex, and rises without limit in every direction.*

*Proof.* The slope of :math:`Q` is minus the left side of (1), and the matrix of its
second slopes :math:`A = \sum n_i r_i u_i u_i'`. For :math:`v \ne 0`
:math:`v' A v = \sum n_i r_i (u_i' v)^2 > 0`, as :math:`r_i > 0` and by (R) some
:math:`u_i' v \ne 0`. Along :math:`\theta + t v`, :math:`t \to \infty`, the term of
row :math:`i` is :math:`n_i (r_i e^{-ts} + \eta_i + t s)`, :math:`s = u_i' v`. It is
constant if :math:`s = 0` and goes to infinity if :math:`s > 0`, and also if
:math:`s < 0`, as :math:`e^{t |s|}` outgrows :math:`t |s|`. A convex function that
goes to infinity along every line from a point has a lowest point, and a strictly
convex one has no second and no other place with the slope 0. :math:`\blacksquare`

*This is known.* :math:`-Q` is the log-likelihood of the Exponential regression,
``ExponentialAFT``, on the same data, and that it has one highest point is Theorem 6
of the page on regressions with the shape 1 known; there censored units are allowed
too. What is new to it here is only the reading: these are equations of moments, and
so they hold on average for every shape.

**Theorem 2.** (How far off.) *At any* :math:`\theta` *let* :math:`g` *be the slope of*
:math:`Q` *and*

.. math::

    \lambda = \sqrt{g' A^{-1} g} , \qquad
    K = \max_i \sqrt{u_i' A^{-1} u_i} , \qquad s = K \lambda .

*If* :math:`s < 1` *then at the solution* :math:`\theta^*` *every* :math:`\eta_i`
*differs from that at* :math:`\theta` *by at most* :math:`- \log (1 - s)`: *each fitted
mean is right to within a factor* :math:`1 / (1 - s)`. *In the length*
:math:`|v|_A = \sqrt{v' A v}` *the distance is at most* :math:`- \log(1 - s) / K`.

*Proof.* Let :math:`\theta^* = \theta + \tau v` with :math:`|v|_A = 1`,
:math:`\tau > 0`, and :math:`q(t) = Q(\theta + t v)`. By Schwarz's inequality
:math:`|u_i' v| \le \sqrt{u_i' A^{-1} u_i} \, |v|_A \le K`. So :math:`q''(t) = \sum n_i
r_i e^{-t u_i' v} (u_i' v)^2 \ge e^{-Kt}` for :math:`t \ge 0`, and :math:`q'(0) = g' v
\ge - \lambda`. Then :math:`0 = q'(\tau) \ge - \lambda + (1 - e^{-K \tau}) / K`, that is
:math:`\tau \le - \log(1 - s) / K`. And :math:`|u_i' (\theta^* - \theta)| \le K \tau`.
:math:`\blacksquare`

Bounds such as this one and those of the next theorem are known for convex functions whose third
slope is held by their second. They are written out here for this function, with its numbers.

**Theorem 3.** (Newton's steps arrive.) *Take from any start the steps*
:math:`\theta + t d`, :math:`d = - A^{-1} g`, *with* :math:`t = 1`, *halved until*
:math:`Q` *has gone down by at least* :math:`\frac14 t \lambda^2`. *Then*

*(a) a step with* :math:`t \le \min(1, 1/s)` *is always taken, so* :math:`t` *is never
below* :math:`\min(1, \frac{1}{2s})`;

*(b) once* :math:`s \le \frac14` *all steps are whole, and the next* :math:`s` *is at
most* :math:`e^{s} (e^{s} - 1 - s) \le 0.70 \, s^2`: *from* :math:`\frac14` *at most*
0.044, 1.1e-3, 5.2e-7, 1.9e-13 *and* 2.4e-26;

*(c)* :math:`s \le \frac14` *is reached after a finite number of steps, at most*
:math:`64 \, \overline K^2 (Q(\theta_0) - Q(\theta^*))`, *where* :math:`\overline K` *is
the largest* :math:`K` *at a place where* :math:`Q` *is not above its value at the start.*

*Proof.* Let :math:`a_i = u_i' d`. Then :math:`\sum n_i r_i a_i^2 = d' A d = \lambda^2`,
:math:`g' d = - \lambda^2`, and :math:`|a_i| \le K \lambda = s`. Let :math:`\phi(a) =
e^{-a} - 1 + a \ge 0` and :math:`c(s) = (e^s - 1 - s) / s^2`, which rises. For
:math:`|a| \le s`, :math:`\phi(a) \le c(s) a^2`, by the series.

(a) :math:`Q(\theta + t d) - Q(\theta) = - t \lambda^2 + \sum n_i r_i \phi(t a_i) \le - t
\lambda^2 + c(t s) \, t^2 \lambda^2`. If :math:`t s \le 1` and :math:`t \le 1` then
:math:`c(ts) \, t \le c(1) = e - 2 < \frac34`, so :math:`Q` goes down by
:math:`\frac14 t \lambda^2` at least.

(b) The whole step is taken by (a). As :math:`A d = - g`, the slope after it is

.. math::

    g^+ = \sum n_i \left( 1 - r_i e^{-a_i} \right) u_i = - \sum n_i r_i \phi(a_i) \, u_i .

For any :math:`v`, :math:`|v' g^+| \le \sqrt{\sum n_i r_i \phi(a_i)^2} \; |v|_A \le s \,
c(s) \lambda \, |v|_A`. The ratios have changed by factors of :math:`e^{-s}` at least, so
:math:`A^+ \ge e^{-s} A`. So the new :math:`\lambda` is at most :math:`e^{s/2} s \, c(s)
\lambda` and the new :math:`K` at most :math:`e^{s/2} K`. Multiply. :math:`e^s c(s)` rises
and is 0.699 at :math:`\frac14`.
The numbers are those of :math:`s \mapsto e^s (e^s - 1 - s)`, which rises, each put in
again with more digits than are printed: at most 0.04374, 0.0010145, :math:`5.2 \cdot 10^{-7}`
and so on.
(From 1.1e-3, which is rounded up more, the third would come out at 6.1e-7.)

(c) By Theorem 1 the places where :math:`Q \le Q(\theta_0)` are a closed and bounded set,
on which :math:`K` is continuous. All steps stay in it. While :math:`s > \frac14`,
:math:`Q` goes down by at least :math:`\frac14 \min(1, \frac1{2s}) \lambda^2 = \frac{1}{4
K^2} \min(s^2, \frac s2) \ge \frac1{64 K^2}`. :math:`\blacksquare`

By computation, on some 400 samples of 5 to 200 units with one to three covariates, seven steps
in the median and nine at most lead from the start :math:`\theta = (\log \bar x, 0, \dots, 0)`,
the covariates taken about their means, to :math:`s < 10^{-8}` and one step beyond.
:math:`K^2` is at most one over the least :math:`n_i r_i`, as :math:`A \ge
n_i r_i u_i u_i'`.

The shape by moments
--------------------

**Theorem 4.** *Let* :math:`r_i` *be the ratios at the solution of (1). Their mean is 1. Let*
:math:`V = \sum n_i (r_i - 1)^2 / N`. *If* :math:`V > 0` *there is exactly one shape*
:math:`\beta` *for which the variance of* :math:`r` *in the model is* :math:`V`, *the one
with* :math:`\log (1 + V) = \log \Gamma(1 + 2 / \beta) - 2 \log \Gamma(1 + 1 / \beta)`, *and
five steps give it.* :math:`V = 0`, *and there is none, exactly if* :math:`\log x_i = u_i'
\theta_0` *for some* :math:`\theta_0` *at every row: if the covariates explain every age.*

*Proof.* The first line of (1) says that the mean is 1. The variance of a Weibull over the
square of its mean is :math:`\Gamma(1 + 2 / \beta) / \Gamma(1 + 1 / \beta)^2 - 1`, and
Theorem 1 of the page on moments and spacings, with :math:`m = 1` and :math:`v = V`, has the
one root and the steps. If :math:`V = 0` every :math:`r_i = 1`, that is :math:`\log x_i =
\eta_i`. If :math:`\log x_i = u_i' \theta_0` at every row, :math:`\theta_0` makes every
:math:`r_i = 1` and so solves (1), and by Theorem 1 it is the solution. :math:`\blacksquare`

It is so whenever there are no more different rows of covariates than coefficients and the
constant, with one age in each. Maximum likelihood has no answer for the same data and for
no other (page on regressions, Theorem 1: with every age known a way out has :math:`D_i(x_i)
= 0` at every row, and by (R) :math:`s > 0`).

*Rounding.* :math:`V` of such data does not come out as 0. A log of an age is off by some
units in its last digit, and so is each :math:`\eta_i`, by the sizes of its terms. If every
:math:`|\log r_i|` is within that, the ages are taken as explained.

*Few units for many covariates.* The :math:`p + 1` equations (1) are solved by the data at
hand, which one expects to make the :math:`r_i` less spread than they are in the model, and the shape
too high on average, as by maximum likelihood. This is not proven. By simulation (2,000 samples each, two
covariates, true shape 2) the mean of the shape is 1.14 times the true one for 20 units, 1.04 for 60 and
1.01 for 200, and 1.16, 1.05 and 1.01 by maximum likelihood; by spacings it is 1.00, 0.98 and 0.99. With
ten covariates and 20 units it is 1.59 by moments, 1.38 by spacings and 1.79 by maximum likelihood.

The baseline by spacings
------------------------

With the :math:`\theta` of (1) let :math:`y_i = x_i e^{- \theta_1 z_{i1} - \dots - \theta_p
z_{ip}} = e^{\theta_0} r_i`, the age of unit :math:`i` brought to the covariates 0. The
baseline is the Weibull with the highest product of spacings of the :math:`y_i`, where an age
that several units have counts as on the page on moments and spacings.

**Theorem 5.** *It has one peak, which is its only highest point, and Newton's steps of that
page reach it from any start, exactly if the covariates do not explain every age (Theorem 4).
If they do, there is no best answer, or, for one unit alone, a whole line of them.*

*Proof.* The :math:`y_i` are all the same exactly if the :math:`r_i` are, which have the mean
1, so exactly if :math:`V = 0`. If two of them are different there are failures at two different
ages. Then there is one highest point by Theorem 7 of the page on other measures, and
Theorem 5 of the page on moments and spacings has the steps. If all are at one age, with the
rows made of them (one unit found failed by it, one still running at it, and the others
exact failures at it), the steeper the law with its median there the better if there is an
exact failure, without limit. With one unit alone, which (R) allows only without a
covariate, every law with its median at the age is as good. :math:`\blacksquare`

*Two units that agree but for rounding.* Two units with different covariates can have the same
:math:`y` in exact numbers, and a gap of :math:`10^{-16}` in the computer. It hardly matters
which of the two is believed: as that page shows, the chance of a narrow range is its width
times the density at some point inside, so its log is a number that is the same for every law
and what a tie adds. SurPyval takes ages that are closer than the rounding as tied, so that the
value of the measure means something too.

Why not the spacings of all units in one line
---------------------------------------------

One could think of choosing the coefficients too by the product of the spacings: for each
:math:`\gamma` bring the ages to the covariates 0, put them in order, and look for the
:math:`(\gamma, \mu, b)` with the highest product.

**Theorem 6.** *Let there be one covariate and* :math:`n \ge 2` *units, no two of which agree in both the
covariate and the age, and let the covariate not explain every age. On the log scale let*
:math:`e_i(\gamma) = \log x_i - \gamma z_i`, *in order* :math:`e_{(1)} \le \dots \le e_{(n)}`,
*let* :math:`F(w) = 1 - e^{-e^w}` *and*

.. math::

    M(\gamma, \mu, b) = \log F(b (e_{(1)} - \mu)) + \sum_{k=1}^{n-1} \log \left[ F(b (e_{(k+1)}
    - \mu)) - F(b (e_{(k)} - \mu)) \right] + \log \left[ 1 - F(b (e_{(n)} - \mu)) \right] .

*Let* :math:`\gamma_1 < \dots < \gamma_m` *be the different values of* :math:`(\log x_i - \log
x_j) / (z_i - z_j)` *over the pairs with* :math:`z_i \ne z_j`. *At each of them* :math:`M` *is
minus infinity for every* :math:`\mu` *and* :math:`b`, *and between each two neighbours it has a peak: a
place that is not lower than any other of that stretch. So there are at least* :math:`m - 1` *peaks.*

*Proof.* At :math:`\gamma_k` two units are at one place, and the chance between them is 0. Between two
neighbours no two are, as units with the same covariate never meet, and :math:`M` is finite and
continuous.

*A ceiling.* Let :math:`S = e_{(n)} - e_{(1)}` and :math:`w` the smallest of the :math:`n - 1` gaps.
:math:`F(v) \le e^v` and :math:`1 - F(v) \le e^{-v}`, as :math:`e^v \ge v`. So the first and the last
term together are at most :math:`- b S`. The density of :math:`F` is at most :math:`1 / e`, so the
term of the smallest gap is at most :math:`\log (b w / e)`. No term is above 0. So

.. math:: M \le \log w + \log b - b S - 1 \le \log \frac wS - 2 .

*A peak.* Let :math:`\gamma` go over the closed stretch between two neighbours. :math:`S` is
continuous and not 0 on it, as the covariate does not explain every age, so it is at least some
:math:`S_0 > 0`. The first bound goes to minus infinity as :math:`w \to 0`, which is where
:math:`\gamma` goes to an end, and as :math:`b \to 0` or :math:`b \to \infty`, whatever the others
do. With :math:`\gamma` and :math:`b` held between bounds, :math:`M` goes to minus infinity as
:math:`\mu \to \pm \infty`, by its first or its last term. So the places in the open stretch where
:math:`M` is at least some value that it has are a closed and bounded set, on which it reaches its
highest value. That is a peak, as the stretch is open. :math:`\blacksquare`

If no two of the slopes in the theorem are the same and all units have different covariates,
:math:`m = n (n - 1) / 2`: 44 peaks at least for 10 units, 189 for 20 and 779 for 40. In one
sample of 10 units with the true :math:`\gamma = 0.5` a peak was found in each of the 44 cells, and the
highest three, within 0.45 of each other in :math:`M`, are at 0.99, 0.57 and -0.12. With several
covariates it is the same in each bounded cell between the planes on which two units meet. If a tie is
given the density in the place of the gap, the measure jumps there, and still has these peaks.

Proportional hazards
--------------------

**Theorem 7.** *Let* :math:`(\alpha, \beta, c)` *be the answer for* ``WeibullAFT``, *by moments or by
spacings. Then* :math:`(\alpha, \beta, \beta c)` *is that for* ``WeibullPH``: *the same law at every*
:math:`z`.

*Proof.* :math:`(e^{c'z} x / \alpha)^\beta = e^{\beta c' z} (x / \alpha)^\beta`. The map is one to one, as
:math:`\beta > 0`. Both ways of fitting are stated by the law of the ages at given covariates: by its
mean, its variance over the square of the mean, and its chances of failure. So what one member
fulfils, or has as its measure, the same law under its other name does as well. :math:`\blacksquare`

Both signs are SurPyval's: a coefficient above 0 is a shorter life in either model.

Units
-----

**Theorem 8.** *(a) If all ages are multiplied by* :math:`k > 0`, :math:`\alpha` *is multiplied by*
:math:`k`, *and* :math:`\beta` *and* :math:`c` *do not change. (b) If* :math:`z` *is replaced by*
:math:`\tilde z = B z + h` *with a matrix* :math:`B` *that has an inverse, then* :math:`\tilde c =
B^{-\mathsf T} c`, :math:`\beta` *does not change, and* :math:`\tilde \alpha = \alpha \, e^{\tilde c' h}`.
*Both hold by moments and by spacings.*

*Proof.* (a) :math:`\theta_0 + \log k` with the other coefficients leaves every :math:`r_i` as it is, and
so solves (1). The :math:`r_i` give :math:`\beta`. The :math:`y_i` are multiplied by :math:`k`, and the
chances of all ranges of a Weibull stay the same if its scale is too; at a tie the density is
divided by :math:`k` for every member alike. (b) The mixes of 1 and the covariates are the same as before,
so each :math:`\eta_i` can be as it was, and (1) for all of them together says the same. With
:math:`\tilde c' \tilde z = c' z + \tilde c' h` the :math:`r_i` and :math:`\beta` are the same, and
:math:`H = (e^{\tilde c' \tilde z} x / \tilde \alpha)^\beta` at every :math:`z` gives :math:`\tilde \alpha`.
The :math:`y_i` are all multiplied by :math:`e^{\tilde c' h}`, which is (a). :math:`\blacksquare`

What is not here
----------------

- *Units still running, or windows.* The mean of the ratios is then not known from the data.
- *How good the estimates are.* That is for simulation. The page says that there is one answer and
  how to get to it.
- *Rounding* of the coefficients and the shape: **not proven**, but for what Theorem 2 of the page on
  moments and spacings says of the shape.
