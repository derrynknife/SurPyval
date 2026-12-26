:orphan:

Additive Hazards With a Weibull or Gompertz Baseline: a Ceiling Over All Members
================================================================================

The hazard of a unit is that of a Weibull life plus a constant that its covariates set. The log-likelihood has no
known form with one peak, and on some data no highest point. This page proves, for data on which the last unit
seen is balanced by another, that there is a highest point, and how the fit in hand is shown to be within
:math:`10^{-6}` of it, among every shape, scale and coefficient. The code is
``surpyval/univariate/regression/additive_hazards/_shape_ceiling.py``. It is asked for, and not part of a fit.

The last section does the same for a Gompertz baseline.

What makes it possible is Lemma 1: *at a fixed shape* the log-likelihood is concave in everything else. So only one number, the shape,
has to be searched.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Statement
     - What is known
   * - There is a highest point
     - Proven where the last unit and some earlier failure are balanced (Theorem 5). Else not known here.
   * - How many peaks
     - At a given shape one (Lemma 1). Over the shapes there can be more: Theorem 7 has two, on five rows. The most that there can be is not known.
   * - A climb gets there
     - *Not proven.*
   * - The fit in hand
     - Proven by Theorems 1 to 4, where the code ends with a gap: nothing is higher by more than that.

The model and the data
----------------------

Unit :math:`i` was seen until the age :math:`x_i > 0`, from 0 on. It failed there (:math:`i \in F`), or was still running. It has the
weight :math:`n_i > 0` and the covariates :math:`Z_i \in \mathbb{R}^p`. At least one unit failed. Units found failed, intervals, late entries
and windows are not covered. A unit that was still running at 0 adds nothing and is left out: the limits below are then fewer, and a ceiling
is no lower for it.

Let :math:`\bar x` be the last of all ages, :math:`y_i = \log(x_i / \bar x) \le 0`, :math:`s > 0` the shape and
:math:`t > 0` the baseline's cumulative hazard at :math:`\bar x`, which stands for the scale :math:`\alpha`:
:math:`t = (\bar x / \alpha)^s`. Then

.. math::

    H_i = t \, e^{s y_i} + x_i \beta' Z_i , \qquad
    h_i = \frac{s}{x_i} \, t \, e^{s y_i} + \beta' Z_i ,

.. math::

    \ell(s, t, \beta) = \sum_{i \in F} n_i \log h_i - \sum_i n_i H_i ,

on the *support*: :math:`h_i \ge 0` and :math:`H_i \ge 0` for every unit. (:math:`\ell = -\infty` where a failure has
:math:`h_i = 0`.)

**Lemma 1.** *At a fixed* :math:`s`, :math:`\ell` *is concave in* :math:`(t, \beta)`, *and the support is convex.*

*Proof.* :math:`h_i` and :math:`H_i` are linear in :math:`(t, \beta)`, and the log is concave. :math:`\blacksquare`

The ceiling at a shape
----------------------

**Theorem 1.** *Let* :math:`q_i \ge 0` *and* :math:`r_i \ge 0` *be numbers, one of each for every unit, with* :math:`q_i > 0` *for the
failures, such that*

.. math::
    :label: balance

    \sum_i q_i \frac{s \, e^{s y_i}}{x_i} + \sum_i r_i \, e^{s y_i} = \sum_i n_i \, e^{s y_i} , \qquad
    \sum_i q_i Z_i + \sum_i r_i x_i Z_i = \sum_i n_i x_i Z_i .

*Then for all* :math:`(t, \beta)` *of the support at the shape* :math:`s`

.. math::

    \ell(s, t, \beta) \le K(q) = - \sum_{i \in F} n_i \left( 1 + \log \frac{q_i}{n_i} \right) .

*The same holds if the first of* :eq:`balance` *has* :math:`\le` *in place of* :math:`=`.

*Proof.* :math:`\log v \le m v - 1 - \log m` for :math:`v \ge 0`, :math:`m > 0`. With :math:`v = h_i` and :math:`m = q_i / n_i`:
:math:`n_i \log h_i \le q_i h_i - n_i (1 + \log(q_i / n_i))`. For the other units :math:`0 \le q_i h_i`, and for all
:math:`0 \le r_i H_i`. Add everything:

.. math::

    \ell \le K(q) + \sum_i q_i h_i + \sum_i r_i H_i - \sum_i n_i H_i .

The last three sums are :math:`t` times the first of :eq:`balance`, left less right, plus :math:`\beta'` times the second, left
less right. The second is 0. The first is 0, or not above 0, and :math:`t > 0`. :math:`\blacksquare`

This is the duality of concave functions. The best :math:`q, r` at a shape give :math:`K` equal to the highest value of :math:`\ell` there, but
that is not needed: any that balance give a ceiling. The code gets them from Newton's steps on :math:`\ell` with
:math:`c \sum (\log h_i + \log H_i)` added, :math:`c` small. Where the slope of that is 0, :math:`q_i = (n_i 1_F + c) / h_i` and
:math:`r_i = c / H_i` balance, and are above 0. They cost at most :math:`10^{-7}` in :math:`K`. If the steps end somewhere else, the ceiling
is higher, and still one.

*Numbers next to 0.* At a large shape :math:`e^{s y_i}` can be :math:`10^{-50}` for an early unit, and sums with it cannot be worked out in doubles. The code
then adds :math:`10^{-8}` to every :math:`e^{s y_i}` on the left of the first of :eq:`balance`, and not on the right. Numbers that balance so
have the left side as it is below the right one, which the theorem allows. The ceiling is higher for it.

A range of shapes
-----------------

**Theorem 2.** *Let* :math:`I = [s_1, s_2]` *hold* :math:`s_0`. *Write* :math:`w = (q, r)` *in one column, and* :eq:`balance` *as*
:math:`G(s) w = g(s)`, :math:`p + 1` *equations. Let* :math:`w_0, w_1` *be any columns,* :math:`D` *any matrix with* :math:`p + 1` *columns and* :math:`M`
*any square one, and put*

.. math::

    w(s) = w_0 + (s - s_0) w_1 , \qquad \rho(s) = g(s) - G(s) w(s) .

*Suppose that for all* :math:`s \in I`, :math:`\| 1 - M G(s) D \| \le e < 1` *in the norm of the largest row sum. Let* :math:`\sigma` *be the largest
entry of* :math:`|M \rho(s)|` *over* :math:`I`. *Then for each* :math:`s \in I` *there is a* :math:`\lambda` *with*

.. math::

    G(s) \left[ w(s) + D \lambda \right] = g(s) , \qquad
    \max_j \left| \lambda_j - (M \rho(s))_j \right| \le \frac{e \, \sigma}{1 - e} .

*If the ranges of the entries of* :math:`w(s) + D \lambda` *that follow are at least 0, and above 0 for the* :math:`q` *of the failures, the highest value of*
:math:`K(q)` *over them is a ceiling for* :math:`\ell` *at every shape in* :math:`I`.

*Proof.* As :math:`\| 1 - M G D \| < 1`, :math:`M G D` can be inverted, and so can the square matrices :math:`M` and :math:`G D`. So
:math:`\lambda = (G D)^{-1} \rho` exists. From :math:`\lambda = M \rho + (1 - M G D) \lambda` its largest entry is at most
:math:`\sigma + e \max |\lambda_j|`, so at most :math:`\sigma / (1 - e)`, and :math:`\lambda - M \rho` has none above
:math:`e` times that. The rest is Theorem 1 at each :math:`s`. :math:`\blacksquare`

*Why it is close.* With :math:`w_0` balanced at :math:`s_0`, and :math:`w_1` chosen so that :math:`\rho'(s_0) = 0`, :math:`\rho` is of the order of
:math:`(s - s_0)^2`. :math:`K(q(s))` touches the highest value of :math:`\ell` at :math:`s_0` and is above it next to it, so both have the
same slope there. So the ceiling is off by the order of the square of the width of :math:`I`, and next to the fit few ranges are needed. The code takes
:math:`D` as the squares of the multipliers times :math:`G(s_0)'`, and :math:`M` as the inverse of :math:`G(s_0) D`, all in doubles; the theorem asks
nothing of them.

*Ranges.* :math:`\rho` and :math:`K(q(s))`, without :math:`D \lambda`, are functions of the one number :math:`s`. Their ranges over :math:`I` are taken from the
value and the slope at :math:`s_0` and the range of the second derivative over :math:`I`, by Taylor's theorem and Theorem 1 of
:doc:`general_prover`, with every rounding. What :math:`D \lambda` adds to :math:`-\log q` is at most :math:`|\delta| / (q - |\delta|)`, as
:math:`\log(q + \delta) \ge \log q - |\delta| / (q - |\delta|)`. :math:`y_i` is a range too, as it is a log.

Large shapes
------------

A *balance* is a set of units with numbers :math:`w_i > 0` such that :math:`\sum w_i Z_i = 0`. With one covariate a unit with
:math:`Z = 0` is one by itself, and two units with covariates of different sign are one, with :math:`w_i = |Z_j|` and :math:`w_j = |Z_i|`.

**Theorem 3.** *Let* :math:`k` *be a unit in a balance* :math:`B`, *seen no earlier than the last failure. Let* :math:`J` *be a set of failures* :math:`f`, *each
in a balance* :math:`B_f` *(with numbers* :math:`v`*) whose units were all seen before* :math:`x_k`, *and not empty. Let* :math:`\varrho_f > 0` *be the log of* :math:`x_k` *over the last age
in* :math:`B_f`, *and*

.. math::

    A_f = \sum_{i \in B_f} \frac{v_i}{v_f \, x_i} , \quad R = \sum_{f \in J} n_f \varrho_f , \quad N = \sum_{i \in F} n_i .

*Let* :math:`\theta_i = 1/2` *for a failure in* :math:`B` *that is not in* :math:`J`, *and 1 for every other failure not in* :math:`J`. *Let*

.. math::

    \kappa = \frac{w_k}{x_k} \min_{i \in B} \frac{n_i' x_i}{w_i} ,

*with* :math:`n_i' = n_i / 2` *for the failures with* :math:`\theta_i = 1/2` *and* :math:`n_i` *for the others in* :math:`B`. *Then for every shape*
:math:`s \ge S`, *if* :math:`S \ge \max(1, N / R)`,

.. math::

    \ell \le \sum_{f \in J} n_f \log A_f - R S - \sum_{i \in F \setminus J} n_i \log(\theta_i x_i)
    + \max\left\{ 0, \; N \log \frac{S N}{\kappa} - N \right\} .

*Proof.* Let :math:`T = t (x_k / \bar x)^s`, the baseline's cumulative hazard at :math:`x_k`. At an age :math:`x \le x_k` it is
:math:`T (x / x_k)^s \le T`.

(a) *A failure in* :math:`J`. The :math:`\beta' Z` cancel, and every :math:`h_i \ge 0`:

.. math::

    v_f h_f \le \sum_{B_f} v_i h_i = \sum_{B_f} v_i \frac{s}{x_i} T \left( \frac{x_i}{x_k} \right)^s
    \le v_f \, s T A_f e^{- s \varrho_f} .

(b) *Any other failure.* Let :math:`c = (s - 1) T (x_i / x_k)^s / x_i \ge 0`. Then :math:`H_i = x_i (h_i - c)`, so :math:`h_i \ge c`, and
:math:`\log h_i - \theta_i H_i = \log h_i - \theta_i x_i (h_i - c)`. Over :math:`h_i \ge c` that is highest at :math:`h_i = 1 / (\theta_i x_i)` if this is
above :math:`c`, with a value of :math:`-\log(\theta_i x_i) - 1 + \theta_i x_i c \le -\log(\theta_i x_i)`. Else it is highest at :math:`c`, where it is
:math:`\log c \le \log(s T) - \log x_i`. As :math:`\theta_i \le 1`, both are at most
:math:`-\log(\theta_i x_i) + \max(0, \log(s T))`.

(c) *The units of* :math:`B`. :math:`\sum_B (w_i / x_i) H_i = \sum_B (w_i / x_i) T (x_i / x_k)^s \ge (w_k / x_k) T`, as the
:math:`\beta' Z` cancel. Every :math:`H_i \ge 0`, so
:math:`\sum_B n_i' H_i \ge \kappa T`.

In :math:`\ell` use (a) for :math:`J`, (b) for the other failures with the part :math:`\theta_i` of their :math:`n_i H_i`, and (c) with what is left of the
:math:`n_i H_i` in :math:`B`. All other :math:`H_i` only take away. So

.. math::

    \ell \le \sum_J n_f \left[ \log A_f - s \varrho_f + \log(s T) \right] - \sum_{F \setminus J} n_i \log(\theta_i x_i)
    + \sum_{F \setminus J} n_i \max(0, \log(s T)) - \kappa T .

If :math:`s T \le 1` the terms with :math:`T` add to no more than 0. If not, they are :math:`N \log(s T) - \kappa T`, which is highest at
:math:`T = N / \kappa`, with the value :math:`N \log(s N / \kappa) - N`. So the formula holds with :math:`s` for :math:`S`. Its slope in :math:`s` is
:math:`-R`, or :math:`-R + N / s \le 0` for :math:`s \ge N / R`. So it is highest at :math:`S`. :math:`\blacksquare`

The code tries units seen no earlier than the last failure for :math:`k`, takes for :math:`J` the failures that are in a balance early enough, and
raises :math:`S` until the ceiling is below the fit. With one covariate a balance is read off. With more, a linear program says which units could be
in one. *Their weights are then solved for in fractions*, of the covariates as they are stored, and are taken only if they are all above 0. So a balance is exact.

Shapes next to 0
----------------

**Theorem 4.** *Let* :math:`q_i \ge 0`, *above 0 for the failures, have* :math:`\sum q_i Z_i = \sum n_i x_i Z_i`. *If*

.. math::

    \sum_i q_i \frac{s \, e^{s y_i}}{x_i} \le \sum_i n_i e^{s y_i} \quad \text{for all } s \in (0, \epsilon] ,

*then* :math:`\ell \le K(q)` *for every shape up to* :math:`\epsilon`.

*Proof.* Theorem 1 with :math:`r = 0`. :math:`\blacksquare`

The code takes the :math:`q` that is best at :math:`2 \epsilon`. As :math:`s` goes to 0 the left side does, and the right side does not. The second
equation is made exact by moving the :math:`q_i` as in Theorem 2, with :math:`M` and :math:`D` for its :math:`p` equations alone. They are then ranges that hold the right numbers, and have to be
above 0 for the failures.

There is a highest point
------------------------

**Theorem 5.** *Let no combination of the covariates be 0 for every unit. Suppose that a unit* :math:`k`, *seen no earlier than the last failure, is in a balance,
and that some failure is in a balance whose units were all seen before* :math:`x_k`. *Then* :math:`\ell` *has a highest point.*

*Proof.* Let :math:`\ell_0` be a finite value of :math:`\ell` (there is one: :math:`\beta = 0`). It is shown that the points with
:math:`\ell \ge \ell_0` are in a closed and bounded set of :math:`s > 0, t > 0, \beta`. As :math:`\ell` is continuous on the closed support, as a function with
values in :math:`[-\infty, \infty)`, it then has a highest value there.

*The shape is bounded above.* By Theorem 3 the ceiling goes to :math:`-\infty` with :math:`S`.

*The shape is bounded away from 0.* For :math:`s \le 1` (a) and (c) of that proof hold as they are. In (b) :math:`c \le 0`, and
:math:`\log h - \theta x (h - c)` is at most its value at :math:`h = 1 / (\theta x)`, which is at most :math:`-\log(\theta x)`. So, with constants
:math:`C` that depend on the data only, :math:`\ell \le C + N_J \log(s T) - \kappa T \le C + N_J \log s`, where :math:`N_J > 0` is the weight of
:math:`J`. That goes to :math:`-\infty` as :math:`s \to 0`.

*The scale.* Let :math:`s` be in a closed interval of :math:`(0, \infty)`. The same bounds give :math:`\ell \le C + N_J \log T + N \max(0, \log T) - \kappa T`,
with another :math:`C`. That goes to :math:`-\infty` as :math:`T \to 0` and as :math:`T \to \infty`. And :math:`T / t` is between two numbers above 0.

*The coefficients.* Let :math:`s` and :math:`t` be bounded so. Then :math:`x_i \beta' Z_i \ge -t` for every unit, as :math:`H_i \ge 0`. If :math:`|\beta| \to \infty`
along a sequence, some :math:`\beta' Z_i \to \infty` on a part of it, as no combination of the covariates is 0 throughout. That unit's part of
:math:`\ell`, at most :math:`n_i [\log(C + \beta' Z_i) - x_i \beta' Z_i]`, or without the log, goes to :math:`-\infty`, and those of the others are bounded above, by
(b) with :math:`\theta_i = 1`. :math:`\blacksquare`

This asks less than Theorem A3 of ``additive_distributional.rst`` does for a Weibull: only the unit :math:`k` has to be late, and not the others of its balance.

*Where the conditions fail* nothing is claimed here. There are such data without a highest point: a last unit that no other balances can have a
hazard near 0 after the baseline has gathered at the last failure before it.

The fit in hand
---------------

**Theorem 6.** *If the code reports a gap* :math:`g`, *no shape, scale and coefficient of the model is more than* :math:`g` *above the
fit's log-likelihood, and* :math:`g \le 10^{-6}`, *in units of a mean weight of 1.* (Sampling weights are scaled to that mean, and the gap is given back in
their own units.)

*Proof.* The code compares each ceiling with the lower end :math:`\underline{L}` of the range of :math:`\ell` at the fit. (On the edge of the support a fit
cannot be told from one that is past it by a rounding. Then :math:`\underline{L}` is of a point inside, at the fit's shape, and what the log-likelihood that the
package reports for the fit is short of it is added to :math:`g`, with :math:`10^{-9}` of its size for the rounding of that number. Of such a fit the theorem is about the number
reported.) The shapes from 0 to
:math:`\epsilon` have the ceiling of Theorem 4, those from :math:`S` on that of Theorem 3. The rest is cut into ranges that share their ends, and each has a ceiling by
Theorem 2 that is at most :math:`\underline{L} + 10^{-6}`, or is halved. :math:`g` is the largest of all these ceilings less :math:`\underline{L}`.
:math:`\blacksquare`

Two peaks
---------

**Theorem 7.** *The log-likelihood can have more than one peak.*

*Proof.* Five failures: at the ages 0.1, 1, 9, 10 and 10, with :math:`Z = 1, 0, 0, 0, 1` and the weights 4, 1, 2, 2 and 1. The unit at 10 with :math:`Z = 0` is a
balance, and so is the one at 1. So there is a highest point (Theorem 5), and by its proof the points with :math:`\ell \ge -23.39` are in a closed and bounded set.
At the shape 0.6 some point has :math:`\ell > -23.39`, and at 2.35 another. At the shape 1.2 every point has :math:`\ell < -23.8`, by Theorem 1. (Worked out in ranges.)
Take the highest point of :math:`\ell` over the shapes up to 1.2. It is above :math:`-23.39`, so its shape is below 1.2, and it is a peak of :math:`\ell`. The highest over the shapes
from 1.2 on is another. :math:`\blacksquare`

The peaks are at the shapes 0.60 and 2.35, and are as high as each other to within 0.003. In the first the baseline explains the early failures, and in the second the
coefficient does, with a baseline for the late ones. So a climb can stop at the lower one: that a fit is at a peak is not enough.

A Gompertz baseline
-------------------

Its hazard at the age :math:`x` is :math:`b \, e^{a x}`, with :math:`b > 0` and any number :math:`a`; :math:`a = 0` is a constant hazard, and is a member. With
:math:`t` the cumulative hazard at :math:`\bar x` again, the baseline's hazard and cumulative hazard are

.. math::

    h_0(x) = t \, \frac{a \, e^{a x}}{e^{a \bar x} - 1} , \qquad
    H_0(x) = t \, \frac{e^{a x} - 1}{e^{a \bar x} - 1} ,

at :math:`a = 0` their limits :math:`t / \bar x` and :math:`t x / \bar x`. **Lemma 1 and Theorems 1 and 2 hold as they stand**, with these functions of :math:`x` and
:math:`a` in the place of :math:`s e^{s y_i} / x_i` and :math:`e^{s y_i}` in :eq:`balance`: nothing else of them was used, but that :math:`h_i` and :math:`H_i` are linear in
:math:`(t, \beta)`, and that the functions have two derivatives in the shape. With :math:`r(v) = (1 - e^{-v}) / v` and :math:`r(0) = 1`, which has all derivatives, they are

.. math::

    \frac{e^{-|a| l}}{\bar x \, r(|a| \bar x)} \quad \text{and} \quad
    \frac{x \, r(|a| x)}{\bar x \, r(|a| \bar x)} \times \left( e^{-|a| l} \text{ if } a > 0 \right) ,
    \qquad l = \bar x - x \text{ for } a \ge 0 , \quad l = x \text{ for } a < 0 .

So the shapes from 0 up and from 0 down are two half lines, each with its own smooth form, both with the end 0. There is no gap at 0, so Theorem 4 is not needed. There are two far
ends.

**Theorem 8.** (rising far up) *Let* :math:`k`, :math:`B`, :math:`J`, :math:`B_f`, :math:`\theta_i`, :math:`\kappa` *and* :math:`N` *be as in Theorem 3, but*
:math:`\varrho_f > 0` *is* :math:`x_k` *less the last age in* :math:`B_f`, *and* :math:`V_f = \sum_{B_f} v_i / v_f`. *Let* :math:`R = \sum_J n_f \varrho_f`,
:math:`S \ge N / R`, *and* :math:`U = S x_k / (1 - e^{- S x_k})`. *Then for every* :math:`a \ge S`

.. math::

    \ell \le \sum_{f \in J} n_f \log \frac{V_f}{x_k} - R S - \sum_{i \in F \setminus J} n_i \log(\theta_i x_i)
    + \max\left\{ 0, \; N \log \frac{U N}{\kappa} - N \right\} .

*Proof.* Let :math:`T = H_0(x_k)` and :math:`C = 1 / (1 - e^{-a x_k})`. Then :math:`h_0(x) = T a C e^{-a (x_k - x)}`, which rises with :math:`x`. Put :math:`u = a C x_k T`.

(a) As in Theorem 3, for :math:`f \in J`: :math:`v_f h_f \le \sum_{B_f} v_i h_0(x_i) \le v_f V_f \, T a C e^{-a \varrho_f} = v_f (V_f / x_k) \, u \, e^{-a \varrho_f}`.

(b) For another failure let :math:`c = h_0(x_i) - H_0(x_i) / x_i`, so that :math:`H_i = x_i (h_i - c)`. As :math:`H_0` is convex and 0 at 0, :math:`c \ge 0`. (For :math:`c = 0`, at
:math:`a = 0`, the first of the two cases that follow is the one that holds.) And
:math:`c \le h_0(x_k) = u / x_k`. By the same two cases :math:`\log h_i - \theta_i H_i` is at most :math:`-\log(\theta_i x_i)` or :math:`\log c`. The second is at most
:math:`-\log(\theta_i x_i) + \log(\theta_i x_i u / x_k)`, where :math:`\theta_i x_i \le x_k`. So both are at most :math:`-\log(\theta_i x_i) + \max(0, \log u)`.

(c) As there, :math:`\sum_B (w_i / x_i) H_i = \sum_B (w_i / x_i) H_0(x_i) \ge (w_k / x_k) T`.

So :math:`\ell` is at most the terms without :math:`T`, with :math:`a` for :math:`S`, and :math:`N_J \log u + N_{F \setminus J} \max(0, \log u) - \kappa T`. That is not above 0 for :math:`u \le 1`,
and for :math:`u > 1` it is :math:`N \log u - \kappa T`, at most :math:`N \log(a C x_k N / \kappa) - N`. :math:`C` falls with :math:`a`, so it is enough to look at
:math:`-R a + N \log a`, which falls from :math:`N / R` on. :math:`\blacksquare`

**Theorem 9.** (falling far down) *Let* :math:`B` *be any balance, with numbers* :math:`w`. *Let* :math:`J` *be a set of failures, not empty, each in a balance* :math:`B_f`; *let*
:math:`m_f > 0` *be the first age in it, and* :math:`V_f` *as before. Let* :math:`R = \sum_J n_f m_f`, :math:`N_J = \sum_J n_f`, *and* :math:`S \ge N_J / R`. *Let*
:math:`\theta_i` *and* :math:`n_i'` *be as in Theorem 3, and*

.. math::

    \kappa = \min_{i \in B} \frac{n_i' x_i}{w_i} \sum_{i \in B} \frac{w_i}{x_i} \left( 1 - e^{- S x_i} \right) , \qquad C = \frac{1}{1 - e^{- S \bar x}} .

*Then for every* :math:`a \le - S`

.. math::

    \ell \le \sum_{f \in J} n_f \log(V_f C) - R S - \sum_{i \in F \setminus J} n_i \log(\theta_i x_i) + N_J \log \frac{S N_J}{\kappa} - N_J .

*Proof.* Let :math:`\alpha = -a \ge S` and :math:`t = H_0(\bar x)`. Then :math:`h_0(x) = t \alpha e^{- \alpha x} / (1 - e^{- \alpha \bar x}) \le C t \alpha e^{- \alpha x}` falls with
:math:`x`, and :math:`H_0(x) = t (1 - e^{- \alpha x}) / (1 - e^{- \alpha \bar x}) \ge t (1 - e^{- S x})`.

(a) For :math:`f \in J`, :math:`h_f \le V_f \, C t \alpha \, e^{- \alpha m_f}`. (b) For another failure :math:`c \le 0`, as :math:`H_0` is concave, and :math:`\log h - \theta x (h - c)` is highest at :math:`h = 1 / (\theta x)`, where it is
:math:`-\log(\theta x) - 1 + \theta x c \le -\log(\theta x)`. (c) :math:`\sum_B n_i' H_i \ge \min_B (n_i' x_i / w_i) \sum_B (w_i / x_i) H_0(x_i) \ge \kappa t`.

Together :math:`\ell` is at most :math:`\sum_J n_f [\log(V_f C) - \alpha m_f] - \sum_{F \setminus J} n_i \log(\theta_i x_i) + N_J \log(\alpha t) - \kappa t`. The last two terms are highest at
:math:`t = N_J / \kappa`. What is left falls with :math:`\alpha` from :math:`N_J / R` on. :math:`\blacksquare`

**Theorem 10.** *Theorem 5 holds for a Gompertz baseline, and so does Theorem 6.*

*Proof.* The ceilings of Theorems 8 and 9 go to :math:`-\infty` with :math:`S`, so the shape is bounded. (With :math:`J` in Theorem 9 the failures of Theorem 8's, and :math:`B` the balance of :math:`k`.) Let it be in a
closed interval. There :math:`h_0(x) \le C t` at all ages of the data, and :math:`H_0(x) \ge t / C`, for a number :math:`C`, as the functions of :math:`x` and :math:`a` are continuous and above 0. So (a) gives
:math:`h_f \le C t` for the failures of :math:`J`, (c) a loss of at least :math:`t / C`, and (b) at most :math:`C + \max(0, \log t)` for the others, with :math:`C` large enough: :math:`\ell \to -\infty` as :math:`t \to 0` and as
:math:`t \to \infty`. For the coefficients the step in Theorem 5 is the same. Theorem 6 is about what the code covers: the two half lines from 0 to their :math:`S`, and Theorems 8 and 9 beyond. :math:`\blacksquare`

What is not proven here
-----------------------

- That the code ends with a gap. Where another shape is higher it says "higher"; where the steps run out, "not settled".
- That the best answer is near the fit in its parameters, and that there is only one. The range of shapes whose ceiling is not below :math:`\underline{L}`
  says where another could be.
- What is trusted of the machine is as in :doc:`general_prover`.
