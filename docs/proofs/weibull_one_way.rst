:orphan:

The Weibull Fit Without a Search
================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemma 1; Theorems 1, 3 and 4. In Lean with limits:
Theorem 2 (left out: that the steps are quadratic in the end). Everything else is worked
out here, and Lean has not checked it, also where this page calls it proven. :doc:`/What
Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* The best Weibull for failures at known ages and units still running is found from one equation in
the shape. The equation has one root. Newton's method can be set up so that every step goes towards the root and
none passes it. So nothing has to be guessed well, and no step has to be checked and taken back. That holds for any
share of running units, however early they were stopped. The scale then has a formula.

The package itself takes a quicker way to the same root, a product with two ends (:doc:`weibull_direct_looks`, Theorem 7). It uses from this page how near the root an answer is (Theorem 4), and its
tests hold it to the steps of Theorem 2. That page also shows that no formula with roots exists.

Theorems 1 to 4 and Lemma 1 are checked by machine, with the constants given here (``OneWayWeibull.lean`` and ``OneWayNumbers.lean``): Lemma 1 as ``bendOf_ge`` and ``bendOf_low``; Theorem 1 as ``running_logLik``,
``running_best_iff``, ``running_root``, ``running_best_exists_iff``, ``running_bounds`` and ``one_over_mean``; Theorem 2 as ``one_way``, ``one_way_step`` and ``one_way_is_newton``; Theorem 3 as ``one_way_any``; Theorem 4 as ``stop_bound``.
Not checked so are "in the end quadratically", the number of steps and rounding.

The rows are failures at known ages and units still running, seen from the start: no windows, intervals or units
found failed. An offset, a limited share, zeros and a fixed parameter are not covered.

The equation
------------

There are failures at the ages :math:`x_i` and running units stopped at the ages :math:`x_i`, with counts or weights
:math:`n_i > 0`. :math:`F` is the set of the failures, :math:`r` their total weight, :math:`m` that of the running
units, :math:`N = r + m`. Put

.. math::

    u_i = \log x_i - \frac1r \sum_{j \in F} n_j \log x_j , \qquad v_i = b u_i , \qquad
    P(b) = \sum_i n_i e^{v_i} (v_i - 1) , \qquad Z(b) = \sum_i n_i e^{v_i} .

Sums without a set are over the units of both kinds. By the choice of the centre :math:`\sum_F n_i u_i = 0`. (A unit
still running at the age 0 says nothing and is left out.) :math:`M` is the largest :math:`u_i`, and :math:`n_M` the
weight of the units there.

**Theorem 1.** *(a) At each shape* :math:`b > 0` *the best scale is* :math:`\alpha = (\sum n_i x_i^b / r)^{1/b}`,
*and the log-likelihood there is, up to a constant,* :math:`\ell(b) = r (\log b - \log Z(b))`, *strictly concave in*
:math:`b`, *with* :math:`\ell'(b) = - r P(b) / (b Z(b))`.

*(b)* :math:`P` *rises strictly, unless every* :math:`u_i = 0`. *If* :math:`M > 0` *it has exactly one root* :math:`b^*`,
*the best shape. If* :math:`M \le 0` *it has none, and there is no best Weibull: the failures are all at one age and
no unit ran on past it.*

*(c)* :math:`1 / M \le b^* \le (1 + \log(N / n_M)) / M`.

*(d) Let* :math:`U(b) = \sum n_i u_i e^{v_i} / Z(b)`. *Where* :math:`P(b) \ge 0`, :math:`1 / U(b) \le b^*`. *Where*
:math:`P(b) \le 0` *and* :math:`U(b) > 0`, :math:`1 / U(b) \ge b^*`.

*Proof.* (a) With :math:`\theta = \alpha^{-b}` the log-likelihood is :math:`r \log \theta + r \log b + b \sum_F n_i \log x_i
- \theta \sum n_i x_i^b` less a constant. It is strictly concave in :math:`\theta`, highest at :math:`r / \sum n_i
x_i^b`. Put in, with the centre taken out, that is :math:`\ell`. :math:`\log Z` is convex, being the log of a sum of exponentials, and
:math:`\log b` strictly concave. The slope is :math:`r (1/b - U)`, and :math:`b U - 1 = P / Z`.

(b) :math:`P'(b) = b \sum n_i u_i^2 e^{v_i}`. At :math:`b = 0`, :math:`P = -N`. If :math:`M > 0` the terms of the largest
:math:`u_i` grow without limit, and every other is at least :math:`- n_i`, as :math:`e^v (v - 1) \ge -1`. If :math:`M
\le 0`, every :math:`v_i \le 0` and :math:`P < 0`. Then no failure is above the mean of the failures, so all are at it.

(c) At :math:`b < 1/M` every :math:`v_i < 1` and :math:`P < 0`. With :math:`R = N / n_M` and :math:`b = (1 + \log R) /
M`, :math:`P \ge n_M e R \log R - (N - n_M) \ge N (\log R - 1 + 1/R) \ge 0`.

(d) :math:`U` does not fall, being the slope of :math:`\log Z`, and :math:`U(b^*) = 1 / b^*`. If :math:`b \ge b^*`, :math:`U(b) \ge 1 / b^*`,
and if :math:`b \le b^*`, :math:`U(b) \le 1 / b^*`. :math:`\blacksquare`

So from any start below the root one step to :math:`1 / U`, or to the bound of (c), leads to a place not below it.

The steps
---------

For any number :math:`A`, :math:`Q(b) = e^{A b} P(b)` has the same root, and Newton's step on it is

.. math:: b \; \to \; b - \frac{P(b)}{P'(b) + A \, P(b)} ,

for :math:`A > 0` somewhat shorter than on :math:`P` itself. How large :math:`A` has to be depends only on how many running units there are.

**Lemma 1.** *Let* :math:`g_\kappa(v) = e^v \left[ v^3 + (1 + 2 \kappa) v^2 - (8 + 6 \kappa)(v - 1) \right]` *and*
:math:`h_\kappa = 3.64 + 4.36 \kappa`. *For every* :math:`\kappa \ge 0` *and every* :math:`v`

.. math::

    \text{(a)} \quad g_\kappa(v) \ge (1 + \kappa) v + h_\kappa , \qquad \qquad
    \text{(b)} \quad g_\kappa(v) \ge - \tfrac{1}{10} \, h_\kappa \, e^{-2 \min(\kappa, 8)} .

*Proof.* (a) Both sides are linear in :math:`\kappa`. So it is enough that

.. math:: e^v (v^3 + v^2 - 8 v + 8) - v \ge 3.64 , \qquad e^v (2 v^2 - 6 v + 6) - v \ge 4.36 .

These are inequalities in one number. The least values are 3.6449 at :math:`v = -3.311` and 4.3606 at :math:`v = 1.140`.

(b) For :math:`v \ge 1` the bracket is not below 0, as :math:`v^3 + v^2 - 8 v + 8 > 0` and :math:`2 v^2 - 6 v + 6 > 0` there. For
:math:`-1 - 2 \kappa \le v \le 1` both :math:`v^2 (v + 1 + 2 \kappa)` and :math:`-(8 + 6 \kappa)(v - 1)` are not below 0. That leaves
:math:`v = -1 - 2 \kappa - t` with :math:`t > 0`, where

.. math::

    - e^{2 \kappa} g_\kappa(v) = e^{-1 - t} \left[ a_2 \kappa^2 + a_1 \kappa + a_0 \right] , \quad
    a_2 = 4 (t - 3) , \; a_1 = 4 t^2 - 2 t - 28 , \; a_0 = t (1 + t)^2 - 8 (2 + t) .

Let first :math:`\kappa \le 8`. The right side has to be at most :math:`h_\kappa / 10`. If :math:`t \ge 3`, :math:`h_\kappa / 10` less the right side is concave in
:math:`\kappa`, and so least at an end. The ends are two inequalities in one number:

.. math::

    e^{-1-t} \left[ t (1 + t)^2 - 8 (2 + t) \right] \le 0.364 , \qquad
    e^{-1-t} \left[ t (17 + t)^2 - 56 (18 + t) \right] \le 3.852 .

The highest values are 0.3531 and 3.5878. If :math:`t < 3`, :math:`a_2 < 0` is left out, and what remains is linear in :math:`\kappa`. At :math:`\kappa
= 0` it is the first inequality. At :math:`\kappa = 8` it is :math:`e^{-1-t} (8 a_1 + a_0)`; :math:`8 a_1 + a_0` is negative up to :math:`t = 2.8` and at most 24, so this is
at most :math:`24 e^{-3.8} < 3.852`.

Let now :math:`\kappa > 8`. If :math:`t \ge 3` all three coefficients are at least 0, so the bracket is at most :math:`(\kappa / 8)^2` times what it is at 8.
As :math:`e^{-2 \kappa} (\kappa / 8)^2` falls from 8 on, :math:`-g_\kappa \le \frac{1}{10} h_8 e^{-16}`, and :math:`h_\kappa \ge h_8`. If :math:`t < 3`, :math:`a_1 \le 2` and
:math:`a_0 \le 8`, and the bracket is above 0 only for :math:`t > 2.6`. So :math:`-g_\kappa \le e^{-3.6} (2 \kappa + 8) e^{-2 \kappa}`, which falls in :math:`\kappa` and is at 8 below
:math:`0.7 e^{-16}`. :math:`\blacksquare`

The four inequalities in one number are held in ``test_direct_shape.py`` on two million points each, with a bound on the second derivative for
what lies between two points.

**Theorem 2.** *(One way.) Let* :math:`m \le 10 e^{16} \, r` *and* :math:`\kappa = \max(0, \frac12 \log \frac{m}{10 r})`. *From* :math:`b > b^*` *let one step be*

.. math:: b' = b - \frac{P(b)}{P'(b) + \kappa \, U(b) \, P(b)} .

*Then* :math:`b^* \le b' < b`, *and the steps tend to* :math:`b^*`, *in the end quadratically. With at most 10 running units to a failure* :math:`\kappa = 0`: *these are Newton's plain steps on* :math:`P`.

*Proof.* Let :math:`A = \kappa U(b)`, a fixed number for this step, and :math:`\beta \in [b^*, b]`. By Theorem 1 (d) :math:`\beta \ge b^* \ge 1 / U(b)`, so
:math:`\kappa' := A \beta \ge \kappa`. With :math:`v_i = \beta u_i`

.. math::

    \beta^2 e^{-A \beta} Q''(\beta) = \beta^2 (P'' + 2 A P' + A^2 P) = \sum n_i e^{v_i} \left[ v_i^3 + (1 + 2 \kappa') v_i^2 + \kappa'^2 (v_i - 1) \right]
    = \sum n_i \, g_{\kappa'}(v_i) + (8 + 6 \kappa' + \kappa'^2) P(\beta) .

The last term is not below 0. The failures add at least :math:`(1 + \kappa') \sum_F n_i v_i + r h_{\kappa'} = r h_{\kappa'}` to the sum, by (a). The running units take away at most
:math:`\frac{m}{10} h_{\kappa'} e^{-2 \min(\kappa', 8)}`, by (b). As :math:`\kappa \le \min(\kappa', 8)` that is at most
:math:`\frac{m}{10} e^{-2 \kappa} h_{\kappa'} \le r h_{\kappa'}`. So :math:`Q'' \ge 0` on :math:`[b^*, b]`. There also :math:`Q' = e^{A \beta} (P' + A P) > 0`. A convex function lies above its tangent at :math:`b`,
so it is not below 0 where the tangent is 0, which is at :math:`b'`: :math:`b' \ge b^*`. And :math:`b' < b`, as :math:`P(b) > 0`.

The steps fall and are bounded, so they have a limit :math:`\ge b^*`. The step is continuous in :math:`b` and tends to 0, so :math:`P` is 0 at the limit. Newton's method is quadratic at a simple
root; :math:`A` changes from step to step, but stays bounded. :math:`\blacksquare`

For failures alone a simpler inequality does, :math:`(v - 1)^2 (v + 3) + 1 > v e^{-v}`: added up it gives :math:`b^2 P'' \ge Z + 5 P`. This case is checked by machine
(``CompleteWeibull.lean``: ``cube_gt``, ``shapeP_bend``, ``shapeP_root``, ``complete_best_iff``, ``newton_from_above``, ``from_below``, ``shape_bounds``, ``two_ages``).

*Plain steps are not enough for every data.* With two failures at one age, a third 0.2 later in the log age, and 3,000 units stopped 1 earlier, Newton's plain step passes the root from some starts above it.

**Theorem 3.** *(Any number of running units.) Let* :math:`a = \min(0, \min_i u_i)`. *With* :math:`A = |a|` *Newton's steps on* :math:`Q` *go one way from any start above the root, whatever* :math:`m / r` *is.*

*Proof.* Put :math:`d_i = u_i - a \ge 0` and :math:`S_j = \sum n_i d_i^j`. Then :math:`Q(b) = \sum n_i e^{b d_i} (b u_i - 1)`, and as a power series in :math:`b` the coefficient of
:math:`b^j / j!` is :math:`c_j = \sum n_i d_i^{j - 1} (j u_i - d_i) = (j - 1) S_j - j |a| S_{j - 1}` for :math:`j \ge 1`, and :math:`c_0 = -N`. :math:`c_1 = - |a| N \le 0`. For :math:`j \ge 2` the sign
is that of :math:`S_j / S_{j - 1} - |a| j / (j - 1)`. The first does not fall in :math:`j` (Cauchy-Schwarz), the second does not rise. So the signs change once, at some :math:`J`: none of :math:`c_0, \dots, c_J` is above 0,
none of the later is below 0. Then

.. math::

    b Q' - J Q = \sum_j (j - J) \, c_j \frac{b^j}{j!} \ge 0 , \qquad b^2 Q'' - J (J - 1) Q = \sum_j \left( j (j - 1) - J (J - 1) \right) c_j \frac{b^j}{j!} \ge 0 .

So where :math:`Q \ge 0` also :math:`Q'' \ge 0` and :math:`Q' \ge 0`, and the last part of Theorem 2's proof holds. :math:`\blacksquare`

This is the simpler statement, and the slower method: a single unit stopped very early makes :math:`|a|` large. It covers more than :math:`10 e^{16} = 8.9 \cdot 10^7` running units to a failure, where Theorem 2 ends.

When to stop
------------

**Theorem 4.** *Let* :math:`p = P(b) / Z(b) > -1`. *Then* :math:`b^*` *is between* :math:`b` *and* :math:`b / (1 + p)`, *and no Weibull has a log-likelihood higher than the best one at the shape*
:math:`b` *by more than* :math:`r p^2 / (1 + p)`.

*Proof.* :math:`b / (1 + p) = 1 / U(b)`, so the first is Theorem 1 (d). :math:`\ell` is concave, so it rises from :math:`b` to :math:`b^*` by at most :math:`|\ell'(b)| \, |b^* - b| \le \frac{r |p|}{b} \cdot \frac{b |p|}{1 + p}`. :math:`\blacksquare`

So every look at the data says how far off the answer can be, whatever way led to it. The package gives this bound, or the rounding of the log-likelihood where that is more, as ``maximum_gap``.

How many steps
--------------

Not proven: how many steps are needed at most. The start is the shape whose Weibull has the spread of the log ages, :math:`\pi / \sqrt 6` over their standard deviation, or the bound of Theorem 1 (c) if that is
less, and one step by Theorem 1 (d) if it is below the root. Counted are the times that the sums over the data are taken, 5,000 random data sets each, and 20,000 of the last two kinds:

.. list-table::
   :header-rows: 1
   :widths: 60 14 14 12

   * - Data
     - Median
     - 99 in 100
     - Most
   * - 2 to 1,000 failures
     - 6
     - 7
     - 8
   * - 5 to 3,000 units, up to half of them running
     - 6
     - 8
     - 9
   * - 5 to 3,000 units, 90 to 99.9% of them running
     - 8
     - 14
     - 21
   * - 2 to 30 failures, up to 200 running units to each, stopped over twelve decades of age
     - 11
     - 21
     - 24
   * - 3 to 6 ages built to be hard, up to 10 million units at one of them, all failed
     - 7
     - 11
     - 12
   * - the same, some of the ages of running units
     - 9
     - 73
     - 127

The number grows with that of the running units to a failure. On samples built to be hard, 2 to 5 failures and running units at 1 to 4 ages, 3,000 for each ratio, the most was 22 at 100 to a failure, 37 at 1,000, 55
at :math:`10^4`, 82 at :math:`10^5`, 112 at :math:`10^6`, 146 at :math:`10^7` and 184 at :math:`8 \cdot 10^7`.

The product of the other page needs 3 or 4 looks in the median on all of these kinds, and 12 at most in all that was tried.

Against 50 digits the shape was right to :math:`3 \cdot 10^{-13}` of itself or better, in 600 data sets of all these kinds.

The same equation elsewhere
---------------------------

- **Gumbel**: the log of a Weibull's age. All holds with :math:`y_i` for :math:`\log x_i`, :math:`\sigma = 1 / b`.
- **GumbelLEV**: a Gumbel in :math:`-y`. A unit found failed (*left censored*) takes the place of a running one, so failures at known ages and units found failed are covered.
- **Exponential, Rayleigh**: the shape is known, and Theorem 1 (a) is the whole fit.
- **Not these**: with late entry the sum has terms of the other sign, :math:`-n_i e^{b w_i}` for the entry, and :math:`Z` need not be log-convex. A Gompertz has :math:`e^{b x} - 1` for
  :math:`e^{b x}`. A LogLogistic, a Gamma and a Weibull with units found failed or in intervals have no formula for the second parameter.
