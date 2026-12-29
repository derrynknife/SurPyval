:orphan:

Proofs for Regressions on Truncated Data
========================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 3, 4, 5, 6, 7, 8, 9 and 10; Lemmas
1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18 and 19; Corollaries 1, 2, 3
and 13. In Lean with limits: Lemma 20 (for ``WeibullPH``); Theorem 11 (for
``WeibullPH``); Theorem 14 (for ``WeibullPH``); Theorem 15 (for ``WeibullPH``, left out:
(c)); Theorem 16 (for ``WeibullPH``); Theorem 17 (for ``WeibullPH``); Theorem 18 (for
``WeibullPH``); Corollary 4 (for ``WeibullPH``); Corollary 6 (for ``WeibullPH``);
Corollary 8 (for ``WeibullPH``); Corollary 9 (for ``WeibullPH``, left out: its second
and third part); Corollary 11 (for ``WeibullPH``, left out: (b), (c)); Lemma 13 (left
out: for ``s = -∞`` that the slope used is the *steepest*; the ceiling, which is what a
proof uses, holds there too. The bound by trapezoids where the two ends are close);
Theorem 13 (left out: the cases that rest on Theorem 11). Everything else is worked out
here, and Lean has not checked it, also where this page calls it proven. :doc:`/What Is
Proven` says what the difference is.

.. (the end of what Lean has)

This page is about parametric regressions on units that are in the data only
because they failed inside a window, each its own: when there is a best answer,
how many peaks the likelihood can have, and how a fit in hand is shown to be the
best over every parameter value there is.

It builds on ``docs/Proofs That a Fit Has a Solution.rst``, *the first page*, and
on ``docs/proofs/truncated.rst``, *the one-sample page*, whose words are used here:
range, window, exact failure, starts inside, ends inside.

What is proven, in short
------------------------

- Where some units are in the data whatever their age, failed at known ages (or between two), and are enough to tell the covariates' effects apart, there
  is a best answer exactly when *no straight line through the (log) ages agrees with every row* (Corollary 1; with ranges alone, and no failure at a known age, this is enough and not known to be needed). Three weaker things are enough in general
  (Theorem 7), and two kinds of data have none (Theorem 6).
- There is one peak at most for a Weibull or a Gumbel on failures and running units with late entry, and for a LogNormal or a Normal on failures in any
  windows (Theorem 10). In general there can be two, and for the logistic laws any number (Theorem 12). For a Weibull or a Gumbel on units in groups, with late entry and units found failed, there can be as many as there are groups (Theorem 21).
- So a fit is proven by a ceiling over every parameter value, worked out for the data in hand (Theorems 1 to 4). It proves at the same time that
  there is a best answer. The same way it can be proven that there is none (Theorem 5).
- For the kinds of data with one peak the condition is exact, where every unit entered late too: the likelihood then also has to rise from the best
  law whose hazard is constant in the (log) age (Theorem 11).
- For a Weibull or a Gumbel with late entry and rows of any kind: if one unit that was watched from the start failed at a known age, there is a best answer exactly when
  no straight line explains every row and no mix of the covariates pushes every unit the way its row allows (Corollary 4). If every unit entered late that rise is still
  enough, and no longer needed (Theorem 15).
- With right truncation the same two laws can fit best with failures that are rare without limit. One failure in each group that is in the data whatever its age rules that out (Corollary 6). Without
  it one curve in the shape decides (Theorem 17).
- For the same two laws, whatever the rows and the windows, with covariates of full rank and unless a rule explains every row and some failure is at a known age (then there is no best answer): the likelihood can run off in three ways only, each to the limit of a smaller problem, and there is a best answer exactly
  when some fit is at least as good as the best of these limits (Theorem 18). So a rule that explains every row does not by itself rule out a best answer where no failure is at a known age (Corollary 11).
- The normal and the logistic laws have such a list too, with the same criterion (Theorems 19 and 20). There are data with failures in every group for which a LogNormal and a LogLogistic have no best answer (Corollary 12).
- A fit below the best limit is shown not to be the best answer. That there is no best answer at all takes more: a ceiling over every member, or an argument from the rows.
- What is not proven is in the last section: above all, how many peaks there are for most kinds of data, and that the search for a proof always ends.

The models and the data
-----------------------

Let :math:`v` be the log of the age, or the age itself for a law of any age, and
let :math:`x_i` be the covariates of unit :math:`i` with a 1 in front. In every
model here the unit's age has the law of

.. math::

    z = x_i' k + b v , \qquad b > 0 ,

where :math:`z` has one of three laws: the smallest value's (*Weibull*,
*Gumbel*), the normal (*LogNormal*, *Normal*) and the logistic (*LogLogistic*,
*Logistic*). An accelerated failure time model, proportional hazards with a
Weibull or a Gumbel, proportional odds with a LogLogistic or a Logistic, and an
accelerated life model whose (log) life is a sum of terms are all of this form,
and :math:`(k, b)` is a one-to-one smooth function of their parameters. So is an
*Exponential*, with :math:`v` the log age and :math:`b` held at 1. (The theorems about the data speak of it so. The ceiling is worked out for the same law in another way, with :math:`v` the age itself and a hazard that is constant in it.)

Row :math:`i`, of weight :math:`n_i > 0`, has the range :math:`[s, e]` in the window
:math:`[l, r]`, :math:`l \le s \le e \le r`, :math:`l < r`, or it is an exact
failure, :math:`s = e` finite and :math:`s > l`. A row whose range is its window
says nothing and is left out. The ages are moved and scaled so that every finite
one is in :math:`[0, 1]`, which changes :math:`\ell` by a constant and
:math:`(k, b)` by a linear map. The log-likelihood :math:`\ell` is the sum of

.. math::

    n_i \left[ \log P(s, e) - \log P(l, r) \right] ,

with the density at :math:`s` in the place of :math:`P(s, e)` for an exact failure.

*What is assumed of the fit.* The likelihood is this one: no penalty, no offset, no weights beyond counts,
no parameter held at a value, no link or bound of the user's own.

The ceiling over a cell
-----------------------

A *cell* is the set of all

.. math::

    \theta = \sum_j w_j P_j + \sum_j w_j' D_j , \qquad w, w' \ge 0 , \quad
    \sum_j w_j = 1 ,

for some points :math:`P_j` and some directions :math:`D_j`, one more in all than
there are coordinates, one point at least. A *plane* on it is given by a number
:math:`\pi_j` for each point and :math:`\pi_j'` for each direction, and is
:math:`\pi(\theta) = \sum w_j \pi_j + \sum w_j' \pi_j'`. It is a *ceiling* of a
function :math:`g` if :math:`g \le \pi` on the cell. Ceilings add: that of a sum is
the sum of those of its terms. If no :math:`\pi_j'` is above 0, the plane is
nowhere above the largest :math:`\pi_j`. If one is, the plane shows nothing.

**Lemma 1.** *Let* :math:`g` *be concave on a convex set that holds the cell, and*
:math:`\theta_0` *a point where it has a gradient* :math:`G`. *Then*
:math:`\pi_j = g(\theta_0) + G'(P_j - \theta_0)`, :math:`\pi_j' = G' D_j` *is a
ceiling.* (:math:`\theta_0` *need not be in the cell.*)

*Proof.* A concave function is below its tangent plane, which is linear.
:math:`\blacksquare`

**Lemma 2.** *Let* :math:`g` *be convex and closed on the cell, and*
:math:`g^\infty(D) = \lim_{t \to \infty} g(\theta + t D) / t`, *its steepest slope
along* :math:`D`, *which does not depend on* :math:`\theta`. *Then* :math:`\pi_j =
g(P_j)`, :math:`\pi_j' = g^\infty(D_j)` *is a ceiling.*

*Proof.* The slope of a convex function along a line rises to its limit, so
:math:`g(p + d) \le g(p) + g^\infty(d)`. By convexity :math:`g(\sum w_j P_j) \le
\sum w_j g(P_j)`, and :math:`g^\infty` is convex and :math:`g^\infty(t D) = t
g^\infty(D)` for :math:`t \ge 0`, so :math:`g^\infty(\sum w_j' D_j) \le \sum w_j'
g^\infty(D_j)`. (Where some :math:`g(P_j)` is infinite there is nothing to show.)
:math:`\blacksquare`

(*Closed* means that the value at a point is no higher than the limit of the values along a sequence that tends to it. The functions used below are continuous where they are finite, and
at :math:`b = 0`, where the integrals :math:`J` and :math:`I` can be infinite, they are closed by Fatou's lemma.)

**Lemma 3.** *(a) For a row that is not an exact failure* :math:`\pi = 0` *is a
ceiling. (b) If two planes are ceilings of a row, each may be used, whichever way
the choice is made, and so may any mix of them.*

*Proof.* The range is a part of the window. The second is plain. :math:`\blacksquare`

By (b) the points :math:`\theta_0` below, and which of several ceilings a row is
given, are the search's own business. A bad choice gives a high ceiling, never a
wrong one.

Write

.. math::

    J_{AB}(b) = \log \int_A^B e^{b v} \, dv , \qquad
    J_{-\infty, B}(b) = b B - \log b .

It is convex in :math:`b`, as the log of a mix of the functions :math:`e^{b v}`. Its
slope is the mean of :math:`v` under the density in proportion to :math:`e^{b v}`,
which rises to :math:`B` as :math:`b \to \infty`, so :math:`J^\infty = B` along
:math:`b`.

The logistic law
~~~~~~~~~~~~~~~~

The coordinates are :math:`(k, b)`, with :math:`\mu = x_i' k` and
:math:`z_v = \mu + b v`. Put :math:`\zeta(z) = \log(1 + e^z)`.

**Lemma 4.** *For finite* :math:`A < B`

.. math::

    \log P(A, B) = \mu + \log b + J_{AB}(b) - \zeta(z_A) - \zeta(z_B) ,

*and* :math:`\log P(-\infty, B) = z_B - \zeta(z_B)`, :math:`\log P(A, \infty) =
-\zeta(z_A)`; *the log of the density at* :math:`s` *is* :math:`\log b + z_s - 2
\zeta(z_s)`. *In a row the terms* :math:`\log b` *have the total weight 0 or 1.*

*Proof.* :math:`P(A, B) = (e^{z_B} - e^{z_A}) / ((1 + e^{z_A})(1 + e^{z_B}))`, and the
difference is the integral of :math:`b e^{\mu + b v}`. The others are plain. A window
with two finite ends takes one :math:`\log b` away. Then the range in it has two
finite ends too, or is an exact failure, and brings one. :math:`\blacksquare`

So a row is a linear function of :math:`(\mu, b)` with these added, each times a
positive number:

- :math:`-\zeta(z)`, concave, and :math:`\log b` and :math:`-J_{lr}`, concave:
  Lemma 1. The tangent of the first is
  :math:`-\zeta(z) \le -p z + p \log p + q \log q`, :math:`q = 1 - p`, which holds
  for every :math:`p` from 0 to 1, both ends included, as :math:`\zeta(z)` is the
  largest value that :math:`p z - p \log p - q \log q` has;
- :math:`\zeta(z)`, with :math:`\zeta^\infty = \max(z, 0)`, and :math:`J_{se}`,
  convex: Lemma 2.

Terms at the same age are put together first, so that a row whose range begins where
its window does has none there. With :math:`p = 1` where :math:`z` grows along the
directions and :math:`p = 0` where it falls, the slope along a direction with
:math:`b` still is a whole number times :math:`\mu`.

The smallest value's law
~~~~~~~~~~~~~~~~~~~~~~~~

The log of the hazard at :math:`v` is :math:`x_i' k + \log b + b v`. The coordinates
are :math:`(k, b)` with :math:`\log b` taken into the constant, so that it is
:math:`\mu + b v`. This is one-to-one for :math:`b > 0`. (For an Exponential the
hazard is constant in the age; :math:`v` is the age itself then, :math:`b` is held at
0, and :math:`J_{AB}(0) = \log(B - A)`.) The hazard between :math:`A` and :math:`B` is

.. math::

    H_{AB} = e^{t_{AB}} , \qquad t_{AB} = \mu + J_{AB}(b) ,

:math:`t` is convex, and :math:`H`, the exponential of a convex function, is too. Let

.. math::

    g(t) = \log(1 - e^{-e^t}) , \quad f(H) = \frac{H}{e^H - 1} = g'(t) , \quad
    \chi(H) = - \log \frac{1 - e^{-H}}{H} .

**Lemma 5.** *(a)* :math:`g` *rises, is concave, and* :math:`g(t) \le \min(0, t)`.
*(b)* :math:`\chi` *rises, is concave, and* :math:`\chi'(H) = 1 / H - 1 / (e^H - 1)`
*is between 0 and* :math:`\min(1/2, 1/H)`.

*Proof.* (a) :math:`f` is above 0, and falls: :math:`g''(t) = H f'(H) = - f(H) (H + f(H) - 1) < 0`, as :math:`H / (1 - e^{-H}) > 1`; :math:`1 - e^{-H}` is at
most 1 and at most :math:`H`. (b) :math:`e^{-\chi(H)}` is the integral of
:math:`e^{-H u}` over :math:`u` from 0 to 1, so :math:`\chi'` is the mean of
:math:`u` under that density. At :math:`H = 0` it is :math:`1/2`, and it falls, as
:math:`\chi''` is minus a variance. It is above 0, and below :math:`1/H` by the
formula. :math:`\blacksquare`

The row is :math:`[\mu + b s] - H_{ls} + [g(t_{se})] - [g(t_{lr})]`, the first for an
exact failure, the second for a range with :math:`e < \infty`, the third for a window
with :math:`r < \infty`; :math:`H_{ls} = 0` where :math:`s = l`. Each part has these
ceilings.

**Lemma 6.** *The hazard run through. For any* :math:`(\mu_0, b_0)` *with*
:math:`b_0 > 0`, *with* :math:`H_0` *and* :math:`t_0` *the hazard and its log there and*
:math:`m = J_{ls}'(b_0)`,

.. math::

    - H_{ls} \le - H_0 \left[ 1 + (\mu - \mu_0) + m (b - b_0) \right] ,

*and* :math:`-H_{ls} \le 0`. *If the hazard up to* :math:`s` *grows along one
direction of the cell and falls along another, the point with* :math:`H_0 = 1` *gives
an exact failure the slope* :math:`b (s - m)` *along each, from* :math:`\mu + b s` *and
this together.*

*Proof.* :math:`e^t \ge e^{t_0}(1 + t - t_0)`, and :math:`t - t_0` is at least its
tangent, as :math:`J` is convex. Along a direction :math:`(\mu, b)` the slope is
:math:`\mu + b s - H_0 (\mu + m b)`. :math:`\blacksquare`

(With any other :math:`H_0` the slope is
:math:`(1 - H_0)(\mu + b s) + H_0 b (s - m)`. Where :math:`b` is large at the point,
:math:`m` is next to :math:`s`, and the first part is above 0 along one of the two
directions. So the point with :math:`H_0 = 1` is needed there.)

**Lemma 7.** *A range,* :math:`e < \infty`. *(a) For any* :math:`t_0`, *with*
:math:`H_0 = e^{t_0}`, :math:`g(t_{se}) \le g(t_0) + f(H_0)(t_{se} - t_0)`, *a convex
function of* :math:`(\mu, b)`, *with the slope* :math:`f(H_0)(\mu + b e)` *along a
direction. (b)* :math:`g(t_{se}) \le 0`, *and* :math:`g(t_{se}) \le t_{se}`.

*(c) Let* :math:`s = -\infty`, *and let the cell have corners with* :math:`b = 0`, *at
which* :math:`t_{se}` *is infinite, but no direction with* :math:`b = 0`. *Take*
:math:`c > 0` *no larger than the least* :math:`b > 0` *at its points, and a linear
function* :math:`\lambda(b)` *that is at least* :math:`- \log b` *for all* :math:`b \ge
c` *in the cell. Let*

.. math::

    y = g(t_0) + f(H_0) \left[ \mu + b e + \lambda(b) - t_0 \right] .

*If* :math:`y \ge 0` *at each corner with* :math:`b = 0`, *and at the point with*
:math:`b = c` *of each edge from such a corner to a point or along a direction with*
:math:`b > 0`, *then* :math:`g(t_{se}) \le y` *on the whole cell.*

*Proof.* (a) The tangent of the concave :math:`g`, whose slope is not below 0, and
:math:`t` is convex. (b) Lemma 5. (c) Where :math:`b \ge c`, :math:`t_{se} = \mu + b e -
\log b` is at most what is in the brackets with :math:`t_0` added, and (a) gives
:math:`g \le y`. The part with :math:`b \le c` is bounded, as no direction leaves
:math:`b` at 0, and its extreme points are the corners with :math:`b = 0` and the points
named. So :math:`y`, which is linear, is at least 0 on it, and :math:`g \le 0`.
:math:`\blacksquare`

(The line is the one through :math:`-\log b` at :math:`c` and at the largest :math:`b` of
the cell, or level at :math:`-\log c` where the cell goes on for ever in :math:`b`.)

**Lemma 8.** *A window with an end,* :math:`r < \infty`. *Let* :math:`\tau = t_0 + (\mu -
\mu_0) + J_{lr}'(b_0)(b - b_0)` *be the tangent of* :math:`t_{lr}`, *and* :math:`H_0 =
e^{t_0}`. *(a)* :math:`-g(t_{lr}) \le -g(\tau)`, *a convex function, whose slope along a
direction is* :math:`\max(-\tau^\infty, 0)`, :math:`\tau^\infty = \mu + J_{lr}'(b_0) b`.
*(b) With* :math:`c = \chi'(H_0)`,

.. math::

    - H_{ls} - g(t_{lr}) \le - \tau + \chi(H_0) - c H_0 + c H_{sr} - (1 - c) H_{ls} ,

*where* :math:`H_{sr}` *is convex, with the slope 0 along a direction on which* :math:`\mu +
b r \le 0`, *and* :math:`-(1 - c) H_{ls}` *has* :math:`1 - c` *times the ceiling of Lemma 6.*

*(c) If* :math:`l = s = -\infty` *the terms in* :math:`\log b` *of (b) and of Lemma 7 (a)
are* :math:`(1 - f(H_0)) \log b` *together, which is concave.*

*Proof.* (a) :math:`-g` falls and is convex, and :math:`\tau \le t`. As :math:`\tau \to
\infty` it goes to 0, and as :math:`\tau \to -\infty` it is :math:`-\tau + o(1)`. (b)
:math:`-g(t) = -t + \chi(H)`, by the definition of :math:`\chi`. The first is at most
:math:`-\tau`, the second at most its tangent :math:`\chi(H_0) + c (H_{lr} - H_0)`, and
:math:`H_{lr} = H_{ls} + H_{sr}`. By Lemma 5 :math:`c \le 1/2`, so :math:`1 - c > 0`. (c)
:math:`-t_{lr}` holds :math:`+ \log b`, :math:`f t_{se}` holds :math:`- f \log b`, and
:math:`f \le 1`. :math:`\blacksquare`

**Lemma 9.** *An exact failure on a cell whose directions all leave* :math:`b` *alone. Let*
:math:`b_1` *be the largest* :math:`b` *at its points,* :math:`\rho =
e^{J_{lr}(b_1) - J_{ls}(b_1)}` *and* :math:`r < \infty`. *Whatever* :math:`\mu` *is, the row
is at most* :math:`b s - J_{lr}(b) + \chi(\rho) - \rho \chi'(\rho)`, *and if* :math:`\rho \le
2` *at most* :math:`b s - J_{lr}(b)`. *If* :math:`r = \infty` *it is at most* :math:`b s -
J_{ls}(b) - 1`. *These are concave in* :math:`b`, *and level along the directions.*

*Proof.* Put :math:`u = H_{lr}` and :math:`\rho_b = H_{lr} / H_{ls} = e^{J_{lr}(b) -
J_{ls}(b)}`. As :math:`\mu = \log u - J_{lr}`, the row is :math:`b s - J_{lr} + \chi(u) - u /
\rho_b`. By the tangent of :math:`\chi` at :math:`\rho_b`, :math:`\chi(u) - u / \rho_b \le
\chi(\rho_b) - \rho_b \chi'(\rho_b) + u (\chi'(\rho_b) - 1 / \rho_b)`, and the last term is not
above 0, by Lemma 5. The function :math:`\chi(\rho) - \rho \chi'(\rho)` rises, as its slope is
:math:`- \rho \chi''(\rho)`. And :math:`\rho_b` rises with :math:`b`: the slope of its log is
the difference of the mean of :math:`v` in the window and before :math:`s`. So :math:`b_1`
gives the most. If :math:`\rho_b \le 2`, :math:`\chi(u) \le u / 2 \le u / \rho_b`. If :math:`r =
\infty` the row is :math:`b s - J_{ls} + \log H - H`, and :math:`\log H - H \le -1`.
:math:`\blacksquare`

The normal law
~~~~~~~~~~~~~~

The coordinates are :math:`q = b^2` and :math:`\mu = b \, x_i' k`, linear in the new
coefficients :math:`b k`. This is one-to-one for :math:`b > 0`. The density of :math:`v` is in
proportion to :math:`e^{-(q v^2 / 2 + \mu v)}`. Let :math:`I_{AB}(\mu, q)` be the log of the
integral of that over :math:`(A, B)`. The row is :math:`I_{se} - I_{lr}`, or :math:`-(q s^2 / 2 +
\mu s) - I_{lr}` for an exact failure.

**Lemma 10.** :math:`I_{AB}` *is convex in* :math:`(\mu, q)`, *with the gradient minus the means of*
:math:`(v, v^2 / 2)` *in* :math:`(A, B)`. *Its steepest slope along* :math:`(\mu, q)` *is the largest
value of* :math:`-(q v^2 / 2 + \mu v)` *on* :math:`[A, B]`.

*Proof.* The log of an integral of exponentials of linear functions is convex, by Hölder's
inequality. Along :math:`\theta + t D` the integral is one of :math:`e^{t c(v)}`, :math:`c` that
function, times a fixed positive one, and the log of it over :math:`t` tends to the largest
:math:`c`. :math:`\blacksquare`

So an exact failure is concave (Lemma 1), and any other row has the tangent of :math:`-I_{lr}` and,
for :math:`I_{se}`, Lemma 2. Where a window has no upper end and the law spreads out,
:math:`I_{se}` can be infinite at a corner with :math:`q = 0`. For those rows there is another
ceiling. Let :math:`h` be the hazard of the standard normal.

**Lemma 11.** *(a)* :math:`h` *is convex and rises. (b)* :math:`h(z) - z h'(z) > 0` *for every*
:math:`z`.

*Proof.* Let :math:`R = 1/h`, which is :math:`\int_0^\infty e^{-z u - u^2/2} du`. Then :math:`R' = z R - 1`, minus the integral of :math:`u` times the same, so :math:`R' < 0` and
:math:`h' > 0`. And :math:`R'' = (1 + z^2) R - z`.

(a) :math:`h'' = (2 R'^2 - R R'') / R^3`, and the bracket is :math:`p(R) = (z^2 - 1) R^2 - 3 z R + 2`. (That it is above 0 is Sampford's inequality.) For :math:`z \le -1` the first two terms are not below 0. For :math:`z > -1` let :math:`\rho = \sqrt{z^2 + 8}` and
:math:`U = 4 / (3 z + \rho) > 0`. :math:`p` has the roots :math:`U` and :math:`4 / (3 z - \rho)`; the second is below 0 for :math:`z < 1`, above :math:`U` for :math:`z > 1`, and not there for :math:`z = 1`. As :math:`p(0) = 2`, :math:`p > 0` from 0 up to
:math:`U`, so :math:`R < U` is enough. The slope of :math:`(U - R) e^{-z^2/2}` is :math:`e^{-z^2/2} (U' - z U + 1)`, which has the sign of :math:`z^3 + 6 z - \rho (z^2 + 2)`. That is below 0: plainly for :math:`z \le 0`, and for :math:`z > 0` as
:math:`(z^2 + 8)(z^2 + 2)^2 - (z^3 + 6 z)^2 = 32`. So :math:`(U - R) e^{-z^2/2}` falls, to 0 at infinity, and is above 0.

(b) For :math:`z \le 0` it is a positive number and one not below 0. For :math:`z > 0` its slope is :math:`- z h'' < 0`, so it falls to its limit and is above it. The limit is 0: with :math:`h = z + K`, :math:`h - z h' = h (1 - z K)`, and :math:`K = z^{-1} - 2 z^{-3} + O(z^{-5})`.
:math:`\blacksquare`

**Lemma 12.** *A unit that ran from* :math:`l` *to* :math:`s`, *in a window without an upper end. For any
numbers* :math:`z_0(v)`,

.. math::

    \log \frac{P(s, \infty)}{P(l, \infty)} \le - \left( I_0 \sqrt q + I_1 \mu + I_2 q \right) ,

*with* :math:`I_0 = \int_l^s (h - z_0 h')(z_0(v)) \, dv > 0`, :math:`I_1 = \int_l^s h'(z_0(v)) \, dv`
*and* :math:`I_2 = \int_l^s v \, h'(z_0(v)) \, dv`. *The right side is convex, and its slope along a
direction* :math:`(\mu, q)` *is* :math:`-(I_1 \mu + I_2 q)`. *The same with the integrals taken over a
part of* :math:`(l, s)`.

*Proof.* The left side is minus the hazard, :math:`\int_l^s \sqrt q \, h(z) \, dv` with :math:`z = (\mu + q
v) / \sqrt q`. By convexity :math:`h(z) \ge h(z_0) + h'(z_0)(z - z_0)`, and :math:`\sqrt q \, z = \mu + q
v`. By Lemma 11 :math:`I_0 > 0`, and :math:`-\sqrt q` is convex and grows more slowly than any line. The
hazard is above 0, so leaving out a part of the stretch only raises the bound. :math:`\blacksquare`

**Lemma 13.** *A unit that failed between* :math:`s` *and* :math:`e < \infty`, *in a window without an
upper end, adds that of Lemma 12 and* :math:`\log(1 - e^{-H})`, :math:`H` *the hazard from* :math:`s` *to*
:math:`e`. *For any* :math:`H_0 > 0` *and* :math:`r_0 > 0`, *with* :math:`T = (r_0 + q / r_0) / 2` *and*
:math:`c = 1 / (e^{H_0} - 1)`,

.. math::

    \log(1 - e^{-H}) \le \log(1 - e^{-H_0}) - c H_0 + c K , \qquad
    K = \int_s^e T \, h \! \left( \frac{\mu + q v}{T} \right) dv = \frac{T^2}{q}
    \int_{(\mu + q s) / T}^{(\mu + q e) / T} h(z) \, dz ,

*and* :math:`K` *is convex. Its slope along a direction is the same formula with* :math:`T = q / (2
r_0)`, *or* :math:`\max(\mu, 0)(e - s)` *where* :math:`q = 0` *(which is 0 for* :math:`\mu \le 0` *also where* :math:`s = -\infty`).

*Proof.* :math:`\log(1 - e^{-H})` is concave in :math:`H`, with the slope :math:`c > 0` at :math:`H_0`. For
:math:`T > 0` the function :math:`T h(w / T)` is convex in :math:`(w, T)`, as the perspective of a convex
function, and its slope in :math:`T` is :math:`h - z h' > 0` at :math:`z = w / T`, by Lemma 11. As
:math:`\sqrt q \le T`, :math:`H \le K`; and :math:`w` and :math:`T` are linear in :math:`(\mu, q)`. The
perspective is its own steepest slope, and it tends to :math:`\max(w, 0)` as :math:`T \to 0`, since
:math:`h(z) \to 0` to the left and :math:`h(z) / z \to 1` to the right. :math:`\blacksquare`

(Where the two ends are close, :math:`K` is raised to :math:`(e - s) T` times the mean of :math:`h` at
them, which is no less, as :math:`h` is convex.)

**Theorem 1.** *On a cell, for each of the three laws, the sum over the rows of* :math:`n_i` *times a
ceiling of the lemmas is a ceiling of* :math:`\ell`. *If none of its slopes along the directions is
above 0,* :math:`\ell` *is nowhere on the cell above the plane's largest value at one of the points* :math:`P_j`.

*Proof.* Each row is the sum of the terms named, by Lemma 4, the definition of the hazard and Lemma 10,
and each term has a ceiling. :math:`n_i > 0`. :math:`\blacksquare`

The cells cover everything
--------------------------

The parameters are the half-space :math:`b \ge 0` (or :math:`q \ge 0`) of :math:`d`
coordinates; with :math:`b` held they are all of the :math:`d - 1` others, and what
follows holds without its first face. The points with :math:`b = 0` are its edge and no
parameters of the model.

The first cells are a box and what lies beyond it. The box is a parallelepiped with one
side, the *floor*, on :math:`b = 0`. It is cut into the :math:`d!` simplices that go from
one of its corners to the opposite one along the edges, in each order. Let :math:`o` be a
point inside the floor. For each simplex :math:`(u_1, \ldots, u_d)` on a side other than the
floor, in the order of its path, there are the :math:`d` cells with the points
:math:`u_1, \ldots, u_i` and the directions :math:`u_i - o, \ldots, u_d - o`.

**Theorem 2.** *These cells cover the half-space, and cutting a cell leaves nothing out.*

*Proof.* In the box's own coordinates, each from 0 to 1, a point lies in the simplex whose
order is that of its coordinates by size. Take a point :math:`\theta` outside the box. The
segment from :math:`o` to it leaves the box through a side, and not through the floor, as
:math:`o` is inside the floor and :math:`b \ge 0` all along. So :math:`\theta - o = t (f -
o)` with :math:`t \ge 1` and :math:`f = \sum \lambda_j u_j` on one of the simplices there.
Put :math:`c_j = t \lambda_j`, whose sum is at least 1, and let :math:`i` be the first with
:math:`c_1 + \ldots + c_i \ge 1`. With :math:`w_j = c_j` for :math:`j < i`, :math:`w_i = 1 -
\sum_{j < i} c_j`, :math:`w_i' = c_i - w_i \ge 0` and :math:`w_j' = c_j` for :math:`j > i`,
:math:`\theta = \sum_{j \le i} w_j u_j + \sum_{j \ge i} w_j' (u_j - o)`.

A cell is cut at a point of an edge. *Between two points,* at the middle :math:`M`: the
member with the weights :math:`w_1 \ge w_2` of the two is :math:`(w_1 - w_2) P_1 + 2 w_2 M`
and the rest. *Between a point and a direction,* at :math:`M = P + g D`, :math:`g > 0`:
:math:`w P + w' D` is :math:`(w - w'/g) P + (w'/g) M` if :math:`w' \le g w`, and :math:`w M +
(w' - g w) D` if not. *Between two directions,* at :math:`M = p D_1 + q D_2`, :math:`p, q >
0`: with :math:`m = \min(w_1' / p, w_2' / q)` it is :math:`m M` and what is left of one of
them. Each is in one of the two halves. :math:`\blacksquare`

Next to the fit
---------------

Close to its top the ceiling of a cell is above the fit unless the cell is very small. So the
last bit is done in another way. Let :math:`\hat\theta` be the point asked about, :math:`S` a
square root of the inverse of minus the second derivative there, near enough, and :math:`E`
the ellipsoid of all :math:`\hat\theta + S w`, :math:`|w| \le R`, all of it in :math:`b > 0`. A
linear function :math:`c'\theta` moves by at most :math:`R |S'c|` on it. A matrix :math:`N` that
is above :math:`\nabla^2 \ell` all over :math:`E` is put together from the rows.

For matrices, *above* means that the difference has no value below 0 as a quadratic form. For
vectors :math:`t = t_0 + u` with :math:`u = \delta e`, :math:`|\delta| \le \Delta`, and
any :math:`0 < \epsilon < 1`,

.. math::

    (1 - \epsilon) t_0 t_0' - (1/\epsilon - 1) \Delta^2 e e' \;\le\; t t' \;\le\;
    (1 + \epsilon) t_0 t_0' + (1 + 1/\epsilon) \Delta^2 e e' . \qquad (1)

**Lemma 14.** (*logistic*). *With* :math:`c = (x_i, v)` *and* :math:`\pi(z) = e^z / (1 + e^z)^2`,
*a term* :math:`w \zeta(z_v)` *has the second derivative* :math:`w \pi(z) c c'`. :math:`\pi`
*falls with* :math:`|z|`, *so over* :math:`E` *it is between its values at* :math:`|\hat z| + R
|S'c|` *and* :math:`\max(|\hat z| - R |S'c|, 0)`. :math:`\log b` *has* :math:`-1/b^2`, *and*
:math:`J_{AB}''` *is the variance of* :math:`v`, *which falls as* :math:`b` *grows.*

*Proof.* Only the last needs one. For a stretch of length :math:`w` and :math:`y = b w / 2` the
variance is :math:`w^2 (1/(4 y^2) - 1 / (4 \sinh^2 y))`. Its slope in :math:`y` has the sign of
:math:`\cosh y / \sinh^3 y - 1 / y^3`. That is not above 0 if :math:`\sinh y \, (\cosh y)^{-1/3} \ge y`. Both sides are 0 at 0, and with :math:`c = \cosh y`
the slope of the left one is :math:`c^{2/3} - (c^2 - 1) c^{-4/3} / 3 = \frac23 c^{2/3} + \frac13 c^{-4/3}`, which is at least :math:`(c^{2/3})^{2/3} (c^{-4/3})^{1/3} = 1`, a weighted mean being no less than the
geometric one. (The inequality is Lazarević's.) :math:`\blacksquare`

**Lemma 15.** (*smallest value*). *With* :math:`\Delta(v) = R |S'(x_i, v)|`:

*(a)* :math:`-H_{ls}` *has the second derivative* :math:`-\int_l^s e^{\mu + b v} (x_i, v)(x_i,
v)' dv`, *and over* :math:`E` *that is at most* :math:`e^{-\max(\Delta(A), \Delta(s))}` *times its
value at* :math:`\hat\theta` *with* :math:`A` *in the place of* :math:`l`, *for any* :math:`A` *from*
:math:`l` *to* :math:`s`.

*(b)* :math:`g(t)`, :math:`t = \mu + J(b)`, *has the second derivative* :math:`-f y \, \nabla t \nabla t' +
f J'' e_b e_b'`, *with* :math:`f = f(H)`, *which falls in* :math:`H`, *and* :math:`y = H + f(H) - 1`,
*which rises and is above 0. Over* :math:`E` *the hazard is between* :math:`e^{-m} \hat H` *and* :math:`e^m
\hat H`, :math:`m = \max(\Delta(A), \Delta(B))`, *or from the start with* :math:`m = \Delta(B)` *and times*
:math:`\hat b / b`. *So* :math:`f`, :math:`y`, :math:`J''` *and, by (1),* :math:`\nabla t \nabla t'` *are
each between two bounds, and the end of each is taken that makes* :math:`g(t_{se})`, *or*
:math:`-g(t_{lr})`, *bend up the most.*

*Proof.* (a) At each :math:`v` the matrix is not below 0, and :math:`e^{\mu + b v}` falls by at most the
factor :math:`e^{-\Delta(v)}`; :math:`\Delta` is convex in :math:`v`, as the length of a linear function,
so it is largest at an end. Leaving out a part of the stretch raises the bound. (b) :math:`g' = f`, and
:math:`dg'/dt = H f'(H) = f (1 - H - f)`. That :math:`y` rises: :math:`y = H - (1 - f)`, and :math:`1 - f(H) =
H/2 + 1 - (H/2)\coth(H/2)` has a slope of at most :math:`1/2`. :math:`J'` rises with :math:`b`, so it is
between its values at the ends of the range of :math:`b`; :math:`J''` falls, by Lemma 14.
:math:`\blacksquare`

**Lemma 16.** (*normal*). *The second derivative of* :math:`I_{AB}` *is the covariance matrix* :math:`C` *of*
:math:`F = (x_i v, v^2 / 2)` *in* :math:`(A, B)`. *Let* :math:`\omega(v)` *be the density there at*
:math:`\hat\theta` *and* :math:`D(v) = R |S'F(v)|`. *Then all over* :math:`E`

.. math::

    \int \int \underline\omega(v) \underline\omega(v') Q \, dv \, dv' \;\le\; 2 C \;\le\; \int \int
    \overline\omega(v) \overline\omega(v') Q \, dv \, dv' ,

:math:`Q = (F - F')(F - F')'`, :math:`\overline\omega = \omega e^D / \int \omega e^{-D}`,
:math:`\underline\omega = \omega e^{-D} / \int \omega e^D`.

*Proof.* The covariance matrix is half the mean of :math:`Q` over two draws. The exponent of the density at
:math:`v` moves by at most :math:`D(v)` over :math:`E`, and so does each number under the integral that it is
divided by. :math:`\blacksquare`

(The integrals are sums over 48 nodes. That is a computation, not a step of the proof: a density that is a
Gaussian cut to a stretch is integrated far beyond the digits needed.)

**Theorem 3.** *If* :math:`S' N S` *has no eigenvalue at or above 0,* :math:`\ell` *is strictly concave on*
:math:`E`. *Take* :math:`d + 1` *points in* :math:`E`, *with the values and slopes of* :math:`\ell` *there, such
that some mix of the slopes with weights above 0 is 0. Then the same mix of the tangent planes is a number that*
:math:`\ell` *does not exceed on* :math:`E`.

*Proof.* On the convex set :math:`E` a concave function is below each tangent plane, and so below any mix of
them. :math:`\blacksquare`

A fit that is the best answer
-----------------------------

**Theorem 4.** *Let a finite set of cells cover the half-space, and let* :math:`\hat\ell` *be the value at*
:math:`\hat\theta`, :math:`b > 0`. *Let each cell lie in* :math:`E` *or have a ceiling without a slope above 0,
and let* :math:`T` *be the largest of those ceilings and of Theorem 3's.*

1. :math:`\ell \le T` *at every parameter value. So the fit is short of the highest value there is by at most*
   :math:`T - \hat\ell`.
2. *If each cell that has a direction, or a point with* :math:`b = 0`, *has a ceiling below* :math:`\hat\ell`,
   *there is a highest point.*

*Proof.* The first is Theorems 1 and 3. For the second, let :math:`U` be the union of the cells without a
direction and with :math:`b > 0` at every point, and of :math:`E`. It is closed and bounded, as it is a union of
finitely many such sets, and in :math:`b > 0`, where :math:`\ell` is continuous. So :math:`\ell` has a highest
value on it. Everywhere else :math:`\ell < \hat\ell`, so :math:`\hat\theta` is in :math:`U`, and that value is the
highest of all. :math:`\blacksquare`

*Existence is part of what is proven here:* nothing about the data has to be known before. ``verified`` is said
where both hold and :math:`T - \hat\ell \le 10^{-6}`. Where only the first is had, the gap is given and
existence is "not known".

If a higher point is met on the way, the search goes on with that in the place of :math:`\hat\theta`. What was
settled stays settled, since the value only rises.

A likelihood without a highest point
------------------------------------

**Theorem 5.** *Let finitely many cells cover the half-space, and let* :math:`\theta_1` *be any point with*
:math:`b > 0`. *Suppose that each cell either has a ceiling below* :math:`\ell(\theta_1)`, *or there is a direction
along which the slope of* :math:`\ell` *is not 0 at any of its points with* :math:`b > 0`. *Then there is no highest
point.*

*Proof.* At a highest point :math:`\ell \ge \ell(\theta_1)` and, as :math:`b > 0` there is an open set, every
slope is 0. It would be in a cell of neither sort. :math:`\blacksquare`

The slopes on a cell are bounded in two ways.

**Lemma 17.** (*slopes as numbers*). *On a cell with* :math:`\mu` *of a row between two values and* :math:`b` *between
two, the row's slopes in* :math:`\mu` *and* :math:`b` *are between bounds that are found from these, for a row all of
whose finite ages are at least 0:*

- *logistic: sums of whole numbers times* :math:`e^z / (1 + e^z)`, *which rises with* :math:`z`; *in* :math:`b`
  *each times* :math:`v`, *with* :math:`1/b`, *and the means* :math:`J_{se}'` *less* :math:`J_{lr}'`, *which rise with*
  :math:`b`;
- *smallest value: 1 for an exact failure, less* :math:`H_{ls}`, *with* :math:`f(H_{se})` *less* :math:`f(H_{lr})`;
  *in* :math:`b` *each times its mean* :math:`J'`. :math:`H_{AB}` *rises with* :math:`\mu` *and, for* :math:`A \ge 0`,
  *with* :math:`b`; *from the start it is* :math:`e^{\mu + b B} / b`, *least at* :math:`b = 1/B`;
- *normal, a unit with* :math:`l \ge 0`: *the means of* :math:`v` *and* :math:`v^2/2` *in the window less those in
  the range. All fall as* :math:`\mu` *and* :math:`q` *grow. For a unit that ran on in a window without an end the slopes
  are* :math:`-\int_l^s h'(z) dv`, *between* :math:`-(s - l)` *and 0, and* :math:`-\int_l^s [v h' + (h - z h') / (2
  \sqrt q)] dv`, *with* :math:`h - z h'` *between 0 and 1.*

*Proof.* Each is the derivative of the row as written above. For the normal's means: the slope of the mean of
:math:`v` in :math:`\mu` is minus the variance, in :math:`q` minus the covariance of :math:`v` and :math:`v^2/2`, which is
not below 0 where both rise, that is for :math:`v \ge 0`; the same for :math:`v^2/2`. :math:`0 < h' < 1` is Sampford's.
:math:`h - z h'` is above 0 by Lemma 11, and its slope :math:`-z h''` makes it highest at 0, where it is
:math:`\sqrt{2/\pi}`. :math:`\blacksquare`

**Lemma 18.** (*slopes far out*). *Let a direction leave* :math:`b` *alone and move the predictor of the rows with the
covariates* :math:`x_g` *by* :math:`w_g = x_g' d`. *On the points at which each* :math:`\mu_g` *with* :math:`w_g \ne 0` *has
the sign of* :math:`w_g`, *or is 0,*

.. math::

    \text{slope along } d = \sum_g |w_g| \, e^{-|\mu_g|} \, c_g ,

*with* :math:`c_g` *between two bounds that depend on* :math:`b_0 \le b \le b_1` *and on the least* :math:`|\mu_g|` *only, for*

- *the logistic law, where the whole numbers that the slope tends to cancel in each group. A term is then* :math:`\pm 1`
  *times* :math:`e^{-|\mu|} e^{\mp b v} / (1 + e^{-|z|})`, *with* :math:`e^{-|z|}` *read as* :math:`e^{\mp z}`;
- *the smallest value's, for a hazard that falls to 0, in groups without a failure in a window without an upper end. The slope
  in* :math:`\mu` *is* :math:`F(H_{lr}) - F(H_{se}) - H_{ls}`, :math:`F = 1 - f`, *and* :math:`H/2 - H^2/12 \le F(H) \le
  H/2`.

*Proof.* The first is algebra. For the second, an exact failure adds :math:`1 - f(H_{lr})` and no :math:`F(H_{se})`, a range
:math:`f(H_{se}) - f(H_{lr})`; and :math:`F(H) = H/2 + 1 - (H/2) \coth(H/2)`, with :math:`1 \le u \coth u \le 1 + u^2/3`. Each
:math:`H` is :math:`e^\mu` times an integral that depends on :math:`b`. :math:`\blacksquare`

The slope is above 0 at every point of a cell if

- for one group :math:`j` the sum of :math:`|w_g| c_g e^{|\mu_j| - |\mu_g|}` is, with the least :math:`c_g` and the end of
  the range of the linear function :math:`|\mu_j| - |\mu_g|` that makes each term least; or
- the cell lies where :math:`|\mu_g| \ge m` for each group that moves and :math:`b_0 \le b \le b_1`, and for the groups
  that move to each side :math:`\sum_g |w_g| \underline c_g e^{\mp x_g' a} > 0` *for every* :math:`a`. With one covariate that is
  a sum in one number :math:`a`. On a stretch of :math:`a` a term with :math:`\underline c_g > 0` is above its tangent and
  the others above their chords; and beyond :math:`|a| = A`, over the exponential of the group at the end of the
  range, the others only shrink. So finitely many numbers decide it. With more covariates it is said only where no
  :math:`\underline c_g` is below 0.

Rounding
--------

- *What is exact.* The covariates are taken as the fractions that the numbers in memory are, and so are the directions of the cells.
  So the sign of each :math:`x_g' d` is exact for these, and a row's slope along a direction with :math:`b` still that is a whole number
  times it is exactly 0 where it should be. The points are rounded, once for each corner.
- *What is an estimate.* Every other plane is raised by :math:`1000 \cdot 2^{-52}` times the sum of the sizes of its terms, and
  :math:`\hat\ell` lowered by as much. This is an allowance, not a bound worked out step by step. It also stands for the
  points' rounding, by which two cells can miss each other by one part in :math:`10^{16}`, for the special functions
  (:math:`\Phi`, ``erfcx``), for the normal's hazard :math:`h = z + K` beyond 5, from 60 terms of :math:`K = 1/(z + 2/(z + 3/(z + \ldots)))`, and for the sums over 48 nodes that give the tangent of :math:`-I_{lr}`. *That it is enough is not proven.*
- "There is no highest point" needs in Theorem 5 a ceiling that is :math:`10^{-9}` below :math:`\ell(\theta_1)`, or a slope above
  :math:`10^{-9}` times the sum of the sizes of its terms, beyond that allowance. The directions that it is tried along are fractions as well, or a sum of a cell's own directions, or of its points, in
  rounded numbers. Of such a sum nothing is concluded where some :math:`x_g' d` is below :math:`10^{-5}` of the largest, unless each direction in it leaves the group still exactly. And where a row's slope has no bound, an :math:`x_i' d` that rounding cannot tell from 0
  counts as not 0. No refusal of data rests on it: it is
  said of a fit, on request.

When there is a best answer
---------------------------

Theorem 4 finds out for the data in hand. These say it from the rows.

A **rule** gives each unit a time that is linear in its covariates, :math:`t_i = x_i' \gamma`. It *explains every
row* if :math:`s_i \le t_i` for each row that starts inside its window and :math:`t_i \le e_i` for each that ends
inside. (For one sample a rule is one time.) The covariates have *full rank* if no :math:`\kappa \ne 0` has
:math:`x_i' \kappa = 0` for every row. Without that some coefficients cannot be told apart, and there is no single best
answer whatever the ages; those columns are to be left out first.

**Theorem 6.** (*there is none*). *There is no highest point*

*(a) if some rule explains every row and some row is an exact failure:* :math:`\ell` *has no upper limit. Nor if some rule
explains every row with* :math:`s_i < t_i` *for each that starts inside and* :math:`t_i < e_i` *for each that ends inside:*
:math:`\ell` *comes as near to 0 as one likes;*

*(b) if some* :math:`\kappa` *has* :math:`x_i' \kappa \le 0` *for each row that starts inside,* :math:`x_i' \kappa \ge 0` *for
each that ends inside, and not 0 for every row.*

*Proof.* (a) Take :math:`k = -b \gamma`, so that the mode of unit :math:`i` is at :math:`t_i`, and :math:`b \to \infty`. What a
row adds then depends on its own unit alone, and is what the proof of the one-sample page's Theorem 3 finds for a time
:math:`t_i` that explains it: an exact failure adds a number that grows without limit; a range adds :math:`o(1)` where
:math:`t_i` is at neither of the ends that it has inside its window, and a bounded amount where it is. If none is exact,
:math:`\ell \to 0`, and each row of each member adds less than 0.

(b) Go from any :math:`(k, b)` to :math:`(k + u \kappa, b)`, :math:`u > 0`. As :math:`\log \varphi` is strictly concave,
:math:`\varphi(z + \delta) / \varphi(z)` falls in :math:`z` for :math:`\delta > 0`: the law of a unit with :math:`x_i' \kappa > 0`
is multiplied by a function that falls with the age. That raises the share of its window that is before any time inside it. Such a
row does not start inside, so it ends inside, and gains. The mirror image holds for :math:`x_i' \kappa < 0`; an exact failure at the
end of its window gains too, as the density at every earlier age falls against that at the end. The other rows stay as they are.
So no point is the highest. :math:`\blacksquare`

**Lemma 19.** *There is a* :math:`C`, *for given data, such that an exact failure adds at most* :math:`n_i [C + \log(1 + b) + \log(1 +
|z_s|)]`.

*Proof.* If :math:`z_s \ge 0`, the mode is not after :math:`s`, and Lemma 3 of the one-sample page gives :math:`\log \max(b, 1/(s - l)) + C`.
If :math:`z_s < 0` and :math:`s < r`, its mirror image gives :math:`\log \max(b, 1/(r - s)) + C`. If :math:`z_s < 0` and :math:`s =
r`, take the stretch before :math:`s` of length :math:`1 / (b \max(1, h_1))` cut to the window, :math:`h_1` the slope of
:math:`\log \varphi` at :math:`z_s - 1`. The density falls on it by a factor of at most :math:`e`, so by Lemma 2 there the row adds at most
:math:`1 + \log \max(1/(s - l), b \max(1, h_1))`; and :math:`h_1` is at most 1 for the logistic and the smallest value's law, and :math:`1 +
|z_s|` for the normal. :math:`\blacksquare`

**Theorem 7.** (*enough*). *There is a highest point if these three hold.*

1. *For every* :math:`\kappa \ne 0` *some row has* :math:`x_i' \kappa > 0`, *no late entry* (:math:`l_i = -\infty`) *and a finite*
   :math:`s_i`; *or* :math:`x_i' \kappa < 0`, *no upper end of its window* (:math:`r_i = \infty`) *and a finite* :math:`e_i`.
2. *Some exact failure, or some range with two finite ends, has a window with an end open.*
3. *No rule explains every row.*

*Proof.* Take points :math:`(k, b)`, :math:`b > 0`, that leave every closed and bounded set of the half-space. As on the first page it
is enough that :math:`\ell \to -\infty` on a part of them. Let :math:`R = |(k, b)|`. By Lemma 19, and as a range adds at most 0, no row
adds more than :math:`n_i (C + 2 \log(1 + C R))`.

*R stays bounded.* Then :math:`b \to 0` on a part, and :math:`k \to k^*`. The row of 2 has a density, or a chance, of at most a constant times
:math:`b`, while the chance of its window tends to :math:`\Phi(x_i' k^*)`, to 1 less that, or to 1. It adds :math:`-\infty`, and no other row
grows.

*R grows without limit.* On a part :math:`(k, b) / R \to (\kappa, \beta)`, of length 1, :math:`\beta \ge 0`.

*If* :math:`\beta = 0`, :math:`\kappa \ne 0`. Take the row of 1. In the first case :math:`z_s = R (x_i' \kappa + o(1)) \to \infty`. So the
chance of its window, which has no start, tends to 1, and the chance of its range, or its density, is at most :math:`(1 + b) A' e^{-B z_s}`,
by Lemma 2 of the first page. It adds at most :math:`n_i (C + \log(1 + R) - c R)`, :math:`c > 0`. The second case is the mirror image.

*If* :math:`\beta > 0`, let :math:`\gamma = -\kappa / \beta`. By 3 it does not explain some row: say it starts inside at :math:`s_i > t_i = x_i'
\gamma`. Let :math:`c_i` be the later of :math:`l_i` and :math:`(t_i + s_i) / 2`. At every :math:`v \ge c_i`, :math:`z_v \ge R \beta (s_i - t_i)
/ 4 \ge 1` from some point on, so the log of the density falls by at least a fixed multiple of :math:`R` a unit. By Lemma 1 of the one-sample
page the row adds at most :math:`n_i (C - c R)`, :math:`c > 0`. A row that ends inside before :math:`t_i` is the mirror image.

In both cases one row falls by a multiple of :math:`R` and the others gain no more than a multiple of :math:`\log R`. So :math:`\ell \to
-\infty`. :math:`\blacksquare`

**Corollary 1.** (*exact both ways*). *Let some row be an exact failure, and let the units without a window that failed at a known age, or between
two known ages, have covariates of full rank. Then there is a highest point if and only if no rule explains every row.*

*Proof.* Each unit named has :math:`l = -\infty`, :math:`r = \infty` and finite :math:`s` and :math:`e`, and for every :math:`\kappa \ne 0` one of
them has :math:`x_i' \kappa \ne 0`. So 1 and 2 of Theorem 7 hold, and with Theorem 6 (a) the third decides. :math:`\blacksquare`

The other units may have any windows and be of any kind. In words: *some units that are in the data whatever their age, enough of them to tell
the covariates' effects apart, and no straight line through the (log) ages that every row agrees with.* Two such units with a covariate of
0 that failed at 2 and at 3, and one with a covariate of 1 that failed at 4, are just enough. Without the one that failed at 3 it is one too
few: the rule that gives 2 and 4 explains the other two.

**Corollary 2.** (*late entry only*). *Let no window have an upper end. There is a highest point if some failure has a known age, no rule explains every
row, and there is no* :math:`\kappa \ne 0` *with* :math:`x_i' \kappa \ge 0` *for each unit that failed by a known age and* :math:`x_i' \kappa \le 0` *for
each unit watched from the start that is not only known to have failed by some age.*

*Proof.* These are 1 to 3 of Theorem 7 for :math:`r_i = \infty`. :math:`\blacksquare`

**Corollary 3.** (*no windows*). *Let no unit have a window, and the covariates have full rank. If some row is an exact failure, there is a
highest point if and only if no rule explains every row and no* :math:`\kappa` *is as in Theorem 6 (b).*

*Proof.* If 1 of Theorem 7 fails for some :math:`\kappa \ne 0`, each row that starts inside, that is with a finite :math:`s_i`, has :math:`x_i' \kappa \le
0` and each that ends inside :math:`\ge 0`; with full rank that is Theorem 6 (b). :math:`\blacksquare`

**Theorem 8.** (*Exponential*). *With* :math:`b` *held at 1, 1 of Theorem 7 alone is enough for a highest point, and there is none in the case of Theorem 6 (b).
So without windows, and with full rank, there is one if and only if no* :math:`\kappa` *is as there.*

*Proof.* The case :math:`\beta = 0` of the proof of Theorem 7 with :math:`b = 1`; the proof of Theorem 6 (b), which leaves :math:`b` alone; and Corollary 3's.
:math:`\blacksquare`

**Theorem 9.** (*zero-inflated*). *Let a share* :math:`f_0(x)` *of the units fail at 0, with the logit, probit or complementary log-log of it linear in covariates,
and let each row say whether its unit did: no unit is only known to have failed by some age, or seen through a window with an upper end, unless it entered after 0.
Then the log-likelihood is* :math:`\ell_0 + \ell`: *that of the binary regression of "failed at 0" on the units that did not enter late, and that of this page on the
units that did not fail at 0, with no parameter in common. There is a highest point if and only if both have one, a fit is short of it by the sum of what each part is, and*
:math:`\ell_0` *is concave.*

*Proof.* A unit that failed at 0 adds :math:`\log f_0`, one that worked :math:`\log(1 - f_0)` and its row's term; for a unit that entered late :math:`1 - f_0` cancels. A
sum of functions of separate parameters is highest where each is. For :math:`\ell_0`, :math:`\log p` and :math:`\log(1 - p)` are concave in the predictor for each link: for
the logit and the probit as logs of a log-concave law's chances, for the third they are :math:`\log(1 - e^{-e^\eta})`, by Lemma 5, and :math:`-e^\eta`. :math:`\blacksquare`

How many peaks
--------------

**Theorem 10.** (*one at most*). *With covariates of full rank* :math:`\ell` *has at most one point with a slope of 0, and such a point is its only highest, if*

*(a) the law is the smallest value's, and each row is an exact failure or a unit still running, in a window without an upper end; or*

*(b) the law is the normal, and each row is an exact failure, in any window; or*

*(c) no unit has a window, and either some row is an exact failure, or no* :math:`(\kappa, \beta) \ne 0` *has* :math:`x_i' \kappa + \beta v = 0` *at every finite end* :math:`v` *of a row.*

(Without the last there can be a whole line of highest points: two units looked at once at the same age, one found failed and one still running.)

*Proof.* (a) In the coordinates of Lemma 6 a row is linear, :math:`\mu + b s` or 0, less :math:`H_{ls}`. The second derivative of :math:`H_{ls}` along
:math:`(\kappa, \beta)` is :math:`\int_l^s e^{\mu + b v} (x_i' \kappa + \beta v)^2 dv`, with :math:`s > l`. If that is 0 for every row, :math:`\beta = 0` and :math:`x_i'
\kappa = 0` for each, so :math:`\kappa = 0`: :math:`\ell` is strictly concave. (b) In those of Lemma 10 a row is linear less :math:`I_{lr}`, whose second derivative is the
variance of :math:`x_i' \kappa v + \beta v^2 / 2` in the window. It is 0 for each row only if :math:`\kappa = 0` and :math:`\beta = 0`. (c) In :math:`(k, b)` each row is
concave, by the first page's Lemma 1. Suppose that at the point halfway between two points, which differ by :math:`(\kappa, \beta)`, the value is the mean of the two. Then it is so for each row, and by that lemma :math:`x_i' \kappa + \beta v = 0` at each finite end of a
range. An exact failure gives :math:`\beta = 0` from :math:`\log b`, and then :math:`x_i' \kappa = 0` from :math:`\log \varphi`. So either way the equation holds at every finite end, and with an exact failure :math:`\beta = 0`. Every row has a finite end, as it says something, so then :math:`x_i' \kappa = 0` for each, and
:math:`\kappa = 0` by the full rank. Without one, the hypothesis gives :math:`(\kappa, \beta) = 0`. In each case the half-space :math:`b > 0` is convex, and the coordinates are one-to-one and smooth. :math:`\blacksquare`

**Corollary 13.** (*the shape is known, as an Exponential's is*). *Let* :math:`b` *be held at any value above 0, the covariates have full rank, and the law be the smallest value's. If each row is an exact failure or a unit still running, in a window without an
upper end, with* :math:`l < s` *as always, then* :math:`\ell` *is strictly concave in* :math:`k`. *So it has at most one point with a slope of 0, and such a point is its only highest.*

*Proof.* With :math:`b` held the coordinates of Lemma 6 are :math:`k` and a constant, :math:`\log b`, added to its first entry. In them a row is linear, :math:`\mu + b s` or 0, less :math:`H_{ls}`, as in the proof of Theorem 10 (a). The second derivative of :math:`H_{ls}` along
:math:`\kappa` is :math:`(x_i' \kappa)^2 \int_l^s e^{\mu + b v} dv`, with :math:`s > l`. If that is 0 for every row, :math:`x_i' \kappa = 0` for each, so :math:`\kappa = 0` by the full rank. :math:`\blacksquare`

(Whether there is a highest point is another question. For an Exponential without windows Theorem 8 says exactly when; with late entry it gives a condition that is enough, and a kind of data that has none. Without windows, for all rows, the corollary is on the page ``regressions``, Theorem 6.)

**Theorem 11.** (*exact both ways for these kinds, where every unit entered late too*). *Let the data be of the kind (a) or (b) of Theorem 10, with covariates of full rank. In the coordinates
used there, let* :math:`\ell` *be continued to* :math:`b = 0`, *or* :math:`q = 0`, *by its limit: the laws there are those with a hazard that is constant in* :math:`v` *for (a), and with a
density* :math:`e^{-\mu v}` *cut to the window for (b); a row whose window is open on the side where such a law has no end adds* :math:`-\infty`. *There is a highest point if and only if*

1. *no* :math:`\kappa` *is as in Theorem 6 (b);*
2. *no rule explains every row;*
3. *either every law at the edge adds* :math:`-\infty`, *or, at the best of them, the slope of* :math:`\ell` *in* :math:`b`, *or* :math:`q`, *is above 0.*

*For an Exponential and data of the kind (a), 1 alone is the condition.*

*Proof.* Without 1 there is none by Theorem 6 (b), as :math:`\kappa \ne 0` and the rank is full. Without 2 there is none by Theorem 6 (a) if some row is an exact failure. If none is, all are running units, and
:math:`-1` times the constant is a :math:`\kappa` as in Theorem 6 (b).

Let 1 and 2 hold. The continued :math:`\ell` is concave on the closed half-space, and its value at a point is no lower than its limit along any sequence there: for (a) a unit watched from the start has
:math:`H = e^{\mu + b s} / b \to \infty` as :math:`b \to 0`, and the others are continuous; for (b) :math:`I_{lr}` is continuous where it is finite and tends to infinity elsewhere. For such a function the points as good as a given one are a
closed and bounded set, if along every direction :math:`(\kappa, \beta) \ne 0`, :math:`\beta \ge 0`, the slope at infinity is below 0: otherwise some points :math:`\theta_m` of it have :math:`|\theta_m| \to \infty` with directions that tend to a
:math:`D`, and by concavity and closedness :math:`\ell` does not fall along :math:`D`.

*(a)* Write :math:`c_i = x_i' \kappa + \beta s_i`, the largest value of :math:`x_i' \kappa + \beta v` for :math:`v \le s_i`. If some :math:`c_i > 0` that row's hazard grows exponentially and the slope is :math:`-\infty`. If not, no hazard grows and the slope at infinity
is the sum of :math:`n_i c_i` over the exact failures. It is 0 only if :math:`c_i = 0` for each of these and :math:`c_i \le 0` for the running units. For :math:`\beta = 0` that is Theorem 6 (b); for :math:`\beta > 0` the rule :math:`-\kappa / \beta` explains
every row. Both are excluded.

*(b)* Let :math:`c_i(v) = x_i' \kappa \, v + \beta v^2 / 2`. By Lemma 10 the slope at infinity of row :math:`i` is the least value of :math:`c_i` in its window less :math:`c_i(s_i)`, which is not above 0. It is 0 for every row only if each :math:`s_i` is a lowest point of :math:`c_i`
in its window. For :math:`\beta > 0`, :math:`c_i` is lowest at :math:`t_i = -x_i' \kappa / \beta`, or at the window's nearest point to it: then :math:`s_i = t_i`, or :math:`s_i = r_i < t_i`, and the rule explains the row. (:math:`s_i = l_i` is excluded.) For :math:`\beta = 0` it means :math:`x_i' \kappa = 0`, or
:math:`x_i' \kappa < 0` and :math:`s_i = r_i`, which is Theorem 6 (b).

So :math:`\ell` has a highest value on the closed half-space, at one point only, by the strict concavity. (On the edge itself it is strictly concave in :math:`\mu` as well.) If every law at the edge adds :math:`-\infty`, that point is inside. If not, the laws at the edge have a best one, by the same argument, and :math:`\ell` has a slope there, 0
along the edge. (Under the normal law with a window open on one side, :math:`\ell` does not go on past the edge. But near its best point there :math:`\mu > 0` for each row whose window is open above and :math:`\mu < 0` for each whose is open below, so all means of :math:`v^m e^{-\mu v}` are finite, and the slope inwards exists and is linear in the direction.) A concave function that has at a point of the edge a slope of 0 along it and not above 0 inwards is highest there, so no point inside is as high, by strictness. If the slope inwards is above 0, points inside are higher than every one of the edge.

For an Exponential :math:`\ell` is concave in :math:`k` on the whole space, and :math:`\beta = 0`. :math:`\blacksquare`

In words, for units that all entered late: *besides the two conditions on the covariates and the ages, the likelihood has to rise from the best law whose hazard is constant in the (log) age.*

**Theorem 12.** (*more than one*). *For each of the three laws there are regressions with a covariate, on units seen through windows, whose likelihood has two peaks at least. For the
logistic there is no limit to their number.*

*Proof.* The one-sample page's Theorems 9a and 10 give data, and closed regions of :math:`(k_0, b)` that do not meet, in each of which :math:`\ell_1` is somewhere higher than
all over the border by some :math:`\delta > 0`. (For the highest point of Theorem 9a the region is that of the members nearly as good, which is closed and bounded.) Give those units the covariate 0, multiply their weights by
:math:`N`, and add an exact failure at :math:`s` without a window with the covariate 1 and the weight 1. Its term is :math:`\log b + \log \varphi(z)`, :math:`z = k_0 + k_1 + b s`. Take :math:`z` in the place of
:math:`k_1`, so that :math:`\ell = N \ell_1(k_0, b) + \log b + \log \varphi(z)`, and with each region the numbers :math:`|z| \le Z`. :math:`\log b` is bounded on the regions. So for a large :math:`N` the sum
is lower on the border of each region than somewhere in it, and for a large :math:`Z` it is lower at :math:`|z| = Z` than at the mode. Its highest value on each is inside, and is a peak. :math:`\blacksquare`

How many there can be for the smallest value's and the normal law is not known.

*The proportional odds of a Weibull* is not of this page's form, but late entry alone can give it two peaks as well. **This is a computation, not a proof.** Units with the covariates -0.3, 0.5, -1.0 and 0.1 failed at 11.5, 11.1, 4.0 and 4.2; units with -1.4, 1.3,
-1.3 and 0.1 were still running at 4.7, 20.3, 5.3 and 6.5. In the same order they entered at 5.4, 0, 1.7 and 0, and at 2.6, 0, 4.5 and 2.1. The negative log-likelihood has the slope 0, to the digits there are, and a second derivative above 0 at :math:`(\alpha, \beta, \gamma)` = (11.321, 1.651, 2.204), where it
is 12.3841, and at (5.332, 1.160, 5.392), where it is 12.2605.

Late entry, with units found failed and ranges
----------------------------------------------

Theorem 11 is about failures at known ages and running units. Here the rows are of any kind, under the smallest value's law
(``WeibullPH`` and ``WeibullAFT``, ``GumbelPH``), and no window has an upper end. The coordinates are those of Lemma 6: the hazard at
:math:`v` is :math:`e^{\mu_i + b v}` with :math:`\mu_i = x_i' k`, and :math:`\Lambda_i(p, q)` is its integral from :math:`p` to
:math:`q`. With :math:`l`, :math:`s` and :math:`e` for the entry and the ends of the range, a row adds :math:`n_i` times

.. math::

    \mu_i + b s - \Lambda_i(l, s) \;\text{ (an exact failure)} , \qquad
    - \Lambda_i(l, s) \;\text{ (running)} , \qquad
    - \Lambda_i(l, s) + \log \left( 1 - e^{-\Lambda_i(s, e)} \right) \;\text{ (a range; found failed:} \; s = l \text{)} .

A unit *was alive at some age* if its row starts inside (an exact failure, a unit still running, a range that starts after the entry). It *failed by
some age* if its row is not a unit still running. It was *watched from the start* if :math:`l = -\infty`, and *came late* if not.

What can go wrong here and not on the first page is that :math:`b \to 0` while the likelihood stays up.

**Definition.** *A* flat way *is a* :math:`\theta` *with*

- :math:`x_i' \theta \ge 1` *for each unit that was watched from the start and was alive at some age;*
- :math:`x_i' \theta \ge 0` *for each that came late and was alive at some age;*
- :math:`x_i' \theta \le 1` *for each that was watched from the start and was only found failed;*
- :math:`x_i' \theta \le 0` *for each other that failed by some age.*

These are linear inequalities, so for given data a linear programme says whether there is one.

**Theorem 14.** (*no flat way*). *Let no window have an upper end, the covariates have full rank, and let there be no flat way. (a) If no rule explains every row
and no* :math:`\kappa` *is as in Theorem 6 (b), there is a highest point. (b) If some failure is at a known age, there is one only then.*

*Proof.* (b) is Theorem 6. For (a) let :math:`(k_m, b_m)` be points with :math:`b_m > 0` that leave every closed and
bounded set of the half-space, and suppose that :math:`\ell` stays above some number. Go to a part on which :math:`b_m` tends
to some :math:`b` from 0 to :math:`\infty`. :math:`C` is a number that depends on the data and that bound alone, not the same at each place.

*What a row can add.* A running unit and a range add at most 0. For an exact failure let :math:`z = \mu + b s`. Then
:math:`\Lambda(l, s) \ge c \, e^z / (1 + b)` with a :math:`c > 0`: it is :math:`e^z / b` for a unit watched from the start, and
otherwise :math:`e^z (1 - e^{-b (s - l)}) / b` with :math:`1 - e^{-u} \ge u / (1 + u)`. So the row adds at most
:math:`n (C + \log (1 + b))`.

*Case 1:* :math:`b = 0`. No row adds more than :math:`C`, so none adds less than :math:`-C`. Let :math:`L = \log (1 / b_m) \to
\infty`. As :math:`b_m \to 0`, :math:`\Lambda(p, q) = e^{\mu} (q - p) (1 + o(1))` for finite :math:`p`, and
:math:`e^{\mu} (1 + o(1)) / b_m` for :math:`p = -\infty`. So

- a unit still running, and one with a range, has :math:`\Lambda(l, s) \le C`. So if it was alive at some age, :math:`\mu \le C`, and :math:`\mu \le C - L` if it was
  watched from the start;
- a range has :math:`\Lambda(s, e) \ge 1 / C`, or its logarithm is too low. So :math:`\mu \ge -C`, and only :math:`\mu \ge -C - L` where :math:`s = -\infty`, that is for a unit
  watched from the start and only found failed;
- an exact failure that came late adds at most :math:`n (\mu - e^\mu / C + C)`, so :math:`|\mu| \le C`. One that was watched from the start adds at most
  :math:`n (C + \log b_m)`, as :math:`z - e^z / b_m \le \log b_m - 1`. That is too low: with such a unit this case is out already.

Put :math:`\theta_m = - k_m / L`. Then :math:`\theta_m` satisfies each inequality of a flat way but for :math:`C / L \to 0`. A finite set of
linear inequalities that has no solution has none either when each is loosened by a small enough :math:`\epsilon`: by Farkas' lemma some mix
of them with factors that are not below 0 says :math:`0 \le -1`, and the same mix of the loosened ones says :math:`0 \le -1 + C' \epsilon`. As there is
no flat way this case does not happen.

*Case 2:* :math:`b > 0`, :math:`\infty` *included.* Then :math:`R = |(k_m, b_m)| \to \infty`. Go to a part on which
:math:`(k_m, b_m) / R \to (\kappa, \beta)`, of length 1, :math:`\beta \ge 0`. No row adds more than :math:`n (C + \log (1 + R))`, so none adds less than a
multiple of :math:`- \log R`. If a unit was alive at :math:`s` and :math:`x_i' \kappa + \beta s = c > 0`, its
:math:`\Lambda(l, s) \ge c' e^{R c / 2} / (1 + R)`, which is too much. So :math:`x_i' \kappa + \beta s \le 0` for each. If a unit failed by :math:`e` and
:math:`x_i' \kappa + \beta e = -c < 0`, then :math:`\Lambda(s, e) \le e^{\mu + b e} / b \le C e^{-R c / 2}`, as :math:`b_m` stays away from 0, and the
row adds at most :math:`n (C - R c / 2)`; an exact failure adds at most :math:`-n R c / 2`. So :math:`x_i' \kappa + \beta e \ge 0` for each. If
:math:`\beta > 0` the rule :math:`-\kappa / \beta` explains every row. If :math:`\beta = 0`, :math:`\kappa` is as in Theorem 6 (b), or :math:`x_i' \kappa = 0` for
every row and :math:`\kappa = 0` by the full rank. Neither is so.

So along such points :math:`\ell \to -\infty` on a part, and, as on the first page, there is a highest point. :math:`\blacksquare`

**Corollary 4.** (*one unit is enough*). *Let no window have an upper end, the covariates have full rank, and some unit that was watched from the start have
failed at a known age. There is a highest point if and only if no rule explains every row and no* :math:`\kappa` *is as in
Theorem 6 (b).*

*Proof.* For that unit a flat way would have :math:`x_i' \theta \ge 1` and :math:`x_i' \theta \le 0`. :math:`\blacksquare`

The other units can be of any kind and have come at any age, and nothing is asked of their covariates beyond the rank: this is where it goes further than Corollaries 1
and 2. For the "if" a range
from an age after the start does as well as the known age.

**Corollary 5.** (*units in groups*). *If the covariates say only to which of some groups a unit belongs, there is no flat way exactly if some
group has a unit that was watched from the start and was alive at some age, and a failure that is more than a unit watched from the start and
found failed: one at a known age, one between two ages, or one found failed that came late.*

*Proof.* Each group has a number :math:`\theta_g` of its own. The inequalities of one group have no solution only if they ask for
:math:`\theta_g \ge 1` and for :math:`\theta_g \le 0`. :math:`\blacksquare`

*With a flat way* :math:`\theta` *the shape 0 is not ruled out:* along :math:`b \to 0`, :math:`k = \theta \log b + k'`, every row tends to a finite
number. How high these limits are has then to be compared with the members. It is worked out here where every unit came late, and for all data in Theorem 18.

**Theorem 15.** (*every unit came late*). *Let no window have an upper end, every unit have come late, the covariates have full rank, no rule
explain every row and no* :math:`\kappa` *be as in Theorem 6 (b). Let* :math:`\ell(k, 0)` *be the log-likelihood of the laws with the
hazard* :math:`e^{\mu_i}`, *constant in* :math:`v`.

*(a)* :math:`\ell(k, 0)` *is strictly concave and has one highest point* :math:`k_0`. *With* :math:`E = \ell(k_0, 0)`, *there is a highest point with*
:math:`b > 0` *if and only if some member has* :math:`\ell \ge E`.

*(b) It is enough that the slope of* :math:`\ell` *in* :math:`b` *there is above 0:*

.. math::

    S = \sum_{\text{exact}} n_i s_i + \sum_{\text{ranges}} n_i q_i \frac{s_i + e_i}{2} - \sum_i n_i e^{\mu_i} \frac{s_i^2 - l_i^2}{2} > 0 , \qquad
    q_i = \frac{H_i}{e^{H_i} - 1} , \quad H_i = e^{\mu_i} (e_i - s_i) , \quad \mu_i = x_i' k_0 .

*(A unit found failed is a range with* :math:`s_i = l_i`.\ *)*

*(c) That is not needed. Without ranges and units found failed it is (Theorem 11).*

*Proof.* (a) :math:`\log (1 - e^{-H})` with :math:`H = e^{\mu} (e - s)` is strictly concave in :math:`\mu`, by Lemma 5 (a) and its proof, :math:`- e^\mu (s - l)`
is for :math:`s > l`, and :math:`\mu` is linear. So the sum is strictly concave in :math:`k`, by the full rank. :math:`\ell` is continuous on the closed half-space
:math:`b \ge 0`. The points of it at which :math:`\ell` is above a given number are bounded. Suppose that
such points :math:`(k_m, b_m)` run away. If :math:`b_m` does not stay bounded, case 2 of the last proof holds as it stands. If it does, every :math:`\Lambda(p, q)` here is between
:math:`e^\mu / C` and :math:`C e^\mu`, as no unit was watched from the start. So as in case 1 :math:`\mu_i \le C` for each unit alive at some age and :math:`\mu_i \ge -C` for each
that failed by some age. A limit :math:`\kappa` of :math:`k_m / |k_m|`, of length 1, has :math:`x_i' \kappa \le 0` for the first and :math:`\ge 0` for the second. By the full
rank it is not 0 for every row, so it is as in Theorem 6 (b), and there is none. So :math:`\ell` has a highest value on the closed half-space, and one on
:math:`b = 0`. If a member has :math:`\ell > E`, the highest value is not on the edge. If one has :math:`\ell = E` and none more, that member is a highest point. If all members are
below :math:`E`, none is the highest, as they come as near to :math:`E` as one likes.

(b) The slope of :math:`\log \Lambda(p, q)` in :math:`b` at 0 is the middle of :math:`p` and :math:`q`, and that of :math:`\log (1 - e^{-\Lambda})` in :math:`\log \Lambda` is
:math:`\Lambda / (e^\Lambda - 1)`. So :math:`S` is the slope, and with :math:`S > 0` some members are above :math:`E`.

(c) Take one sample, of units that all came at :math:`v = 0` or later: 10 found failed by 5 that came at 0; 10 still running at 4 that came at 2; one that failed at 3 and
came at 0. No time explains every row, as one failed at 3 and others were running at 4. For the hazard :math:`h`, constant in :math:`v`,

.. math:: \ell = 10 \log (1 - e^{-5 h}) - 20 h + \log h - 3 h ,

which is highest at :math:`h = 0.2571`, :math:`E = -10.51`. There :math:`q = 0.4913` and :math:`S = 3 + 10 \cdot 0.4913 \cdot 2.5 - 0.2571 \, (4.5 + 60) = -1.30`. The member with
the hazard :math:`9 \, e^{3 (v - 5)}`, :math:`b = 3`, has :math:`\Lambda(0, 5) = 3 (1 - e^{-15})`, :math:`\Lambda(2, 4) = 3 (e^{-3} - e^{-9}) = 0.1490`,
:math:`\Lambda(0, 3) = 0.0074`, and

.. math:: \ell = 10 \log (1 - e^{-3.0000}) - 1.490 + (\log 9 - 6) - 0.007 = -5.81 > E .

So there is a highest point, and :math:`S < 0`. :math:`\blacksquare`

What happens there: a law that gathers between 4 and 5 suits 20 of the 21 units. A shape a little above 0 does not help them, a large one does. In words, for units that all
entered late: *a likelihood that rises from the best law whose hazard is constant in the (log) age proves that there is a best answer. One that does not rise there leaves it open,
where units were found failed or failed between two ages. Then the highest value has to be compared with* :math:`E`.

Windows that end
----------------

The law is the smallest value's still, the rows are of any kind, and now a window may have an upper end: a unit is in the data only because it failed by
some age (*right truncation*), with late entry or without. The coordinates and the words are those of the last section.

What is new is that the scale can run off while the likelihood stays up. As :math:`\mu_i \to -\infty` failures become rare, and for a unit that is
known of only because it failed by :math:`r` the chance to fail by :math:`v` tends to one that is not 0 and that :math:`\mu_i` has no part in,

.. math:: \frac{e^{b v} - e^{b l}}{e^{b r} - e^{b l}} .

For ages, watched from the start, that is :math:`(x / r)^b`.

**Definition.** *A* rare way *is a* :math:`\kappa` *with* :math:`x_i' \kappa \le 0` *for each unit that was alive at some age,* :math:`\ge 0` *for each that failed by
some age and whose window has no upper end, and not 0 for every row.*

*A* flat way *is as in the last section, with two changes for a unit whose window has an upper end. If it was watched from the start and was alive at some age there is no flat way at all. If
it failed by some age, that asks for nothing.*

**Theorem 16.** (*neither way*). *Let the covariates have full rank, and let there be no rare way and no flat way. (a) If no rule explains every row, there is a highest
point. (b) If some failure is at a known age, there is one only then.*

*Proof.* (b) is Theorem 6 (a). For (a) take points as in the proof of Theorem 14. What a row adds is bounded above as there: a range adds at most 0, and an exact failure at most
:math:`n (C + \log (1 + b))`, by Lemma 19 (for this law :math:`h_1 \le 1` in its proof, so that :math:`\log (1 + |z_s|)` is not needed). For the rows whose windows have no end all
that was said there holds. Let a window end at :math:`r`, and write :math:`\Lambda_v = \Lambda(l, v)`.

*Case 1:* :math:`b \to 0`. *From the start and alive at* :math:`s`. An exact failure adds :math:`n` times :math:`\log b` and, with :math:`\rho = e^{b (s - r)} \to 1`, the log of
:math:`\rho \Lambda_r e^{-\rho \Lambda_r} / (1 - e^{-\Lambda_r})`, which is bounded. For a range the chance to be alive at :math:`s` is at most

.. math:: \frac{e^{-\rho \Lambda_r} - e^{-\Lambda_r}}{1 - e^{-\Lambda_r}} \le (1 - \rho) \, \frac{\Lambda_r e^{-\rho \Lambda_r}}{1 - e^{-\Lambda_r}} \le C b .

Both are too low. So with such a unit case 1 is out. *Late and alive at* :math:`s`. The chance to be alive there, and the density but for a factor :math:`e^\mu`, is at most :math:`e^{-\Lambda_s} / (1 - e^{-\Lambda_r})`, and :math:`\Lambda_s \ge e^\mu / C`.
So :math:`\mu \le C`. Nothing follows for the others. So :math:`- k_m / \log (1 / b_m)` satisfies each inequality of a flat way but for :math:`C / \log (1 / b_m)`, as before.

*Case 2:* :math:`b_m` *stays away from 0*, and :math:`(k_m, b_m) / R \to (\kappa, \beta)`. *Alive at* :math:`s`: by the same bound :math:`x_i' \kappa + \beta s \le 0`. *Failed by* :math:`e < r`, :math:`\beta > 0`: the
chance to fail by :math:`e` is at most :math:`\Lambda_e / (1 - e^{-\Lambda_r}) \le C (\Lambda_e + \Lambda_e / \Lambda_r)`, where :math:`\Lambda_e \le C e^{\mu + b e}` and
:math:`\Lambda_e / \Lambda_r \le e^{-b (r - e)}`. If :math:`x_i' \kappa + \beta e < 0` both fall exponentially in :math:`R`. The density at :math:`e` is at most
:math:`e^{\mu + b e} / (1 - e^{-\Lambda_r})`, for which the same holds but for a factor :math:`C (1 + R)`. So :math:`x_i' \kappa + \beta e \ge 0`.

Hence for :math:`\beta > 0` the rule :math:`- \kappa / \beta` explains every row, as a unit with a window that ends asks this of a rule only for :math:`e < r`. For :math:`\beta = 0` :math:`\kappa` is a rare way, or 0 by the full
rank. Neither is so. :math:`\blacksquare`

**Corollary 6.** (*some units that are not truncated*). *Let the covariates say only to which of some groups a unit belongs. Let each group have a unit that was alive at some age, and
one that failed by some age and whose window has no upper end; and let some unit that was watched from the start have failed at a known age. There is a highest point if and only if no rule
explains every row.*

*Proof.* A rare way would have a number :math:`\kappa_g` for each group, not above 0 by the one unit and not below 0 by the other. The last unit rules out a flat way. :math:`\blacksquare`

One failure at a known age that is in the data whatever its age does all that its group is asked for. So *one such unit in each group is enough*, however the others were cut off. Without it the units of a group
do not say how rare failures are in it. Then the next theorem decides.

**Theorem 17.** (*groups, any windows*). *Let the covariates say only to which of some groups a unit belongs, each group have a unit that was alive at some age, some unit that was watched from the start have
failed at a known age or in a range that starts later, and no rule explain every row. For a group* :math:`g` *with the hazard* :math:`\theta \, e^{b v}` *let* :math:`\ell_g(\theta, b)` *be what its rows add, with its limit at* :math:`\theta = 0`, *and*

.. math::

    p(b) = \sum_g \max_{\theta \ge 0} \ell_g(\theta, b) , \qquad
    G_g(b) = \sum_{i \in g} n_i \left[ \frac{e^{b r_i} + e^{b l_i}}{2} - \frac{e^{b e_i} + e^{b s_i}}{2} \right] ,

*where a unit still running has* :math:`e_i = r_i`, *and one whose window has no end adds* :math:`- n_i (e^{b s_i} - e^{b l_i})`. *Then* :math:`p` *has a highest value. There is a highest point if and only if at some*
:math:`b` *at which* :math:`p` *is highest*

.. math:: G_g(b) > 0 \quad \text{for each group in which no unit whose window has no upper end failed.}

*In the words of a row: for each of these groups the middles of the windows are, on the scale* :math:`\text{age}^b` *and on the whole, later than the middles of what is known. (A window without an end has no middle; its running unit counts with the hazard that it lived through, on the other side.)*

*Proof.* Write :math:`u = e^{b v} / b`. In :math:`u` the hazard is :math:`\theta`, a constant. So a row's part of :math:`\ell_g` is concave in :math:`\theta`: its second derivative is the variance of :math:`u`, or of nothing for an exact failure, in the range less that in
the window, and the variance of an exponential law cut to a stretch grows with the stretch (the one-sample page, on the law that falls). It is strictly concave but for a running unit in a window without an end, which adds a falling line. As :math:`\theta \to \infty` a unit alive at some
age adds :math:`-\infty`. As :math:`\theta \to 0` one that failed and whose window has no end does, and the law of each other tends to the even one in :math:`u`, or the chance to be alive to 1. So
:math:`\ell_g(0, b)` is finite where there is no such unit, its slope there is the mean of :math:`u` in the window less that in the range, summed, which is :math:`G_g(b) / b`, and there is one best :math:`\theta_g(b)`: 0 if :math:`G_g(b) \le 0`, and above 0 if not.

*There is a highest* :math:`p`. It is continuous. *As* :math:`b \to 0` it tends to :math:`-\infty`: the unit from the start adds at most :math:`n (\log b + C)`, a range too, whatever :math:`\theta` is, by case 1 above (with :math:`\log b - 1` for a window
without an end), and the others at most :math:`C`. *As* :math:`b \to \infty` as well: as no rule explains every row there is a group, a unit in it that was alive at :math:`s` and one that had failed by :math:`e`
before the end of its window, with :math:`e < s`. Let :math:`c` be the middle of the two and :math:`t` the mode of the group's law, :math:`\infty` for :math:`\theta = 0`. The slope of the log of the density at :math:`v` is
:math:`b (1 - e^{b (v - t)})`. If :math:`t \ge c` it is at least :math:`b / 2` for :math:`v` up to a fixed distance before :math:`c`, from some :math:`b` on, and by the mirror image of the one-sample page's Lemma 1 the second unit adds
at most :math:`C - C' b`, and :math:`C \log b` more for an exact failure. If :math:`t < c` it is at most :math:`-b / 2` from a fixed distance after :math:`c` on, and by the Lemma the same holds for the first. The others add at most :math:`C + C \log b`.

*The condition.* :math:`\sup \ell = \max p`, as :math:`\theta_g` can come as near to 0 as one likes. A highest point :math:`(\theta, b)` has :math:`\ell \le p(b) \le \max p`, so all are equal: :math:`p` is highest at :math:`b`, and each :math:`\theta_g > 0` is
the best, so :math:`G_g(b) > 0` where it is asked for. The other way round the best :math:`\theta_g(b)` are then all above 0, and are a member with :math:`\ell = \max p`. :math:`\blacksquare`

So the whole question is one curve in one number. :math:`G_g > 0` is asked for at its highest point alone.

**Corollary 7.** (*one sample, failures alone*). *Let every row be a failure at a known age* :math:`x_i`, *watched from the start and in the data because it came by* :math:`r_i`, *and let no single age explain every row. Put*

.. math:: b^* = \frac{\sum n_i}{\sum n_i \log (r_i / x_i)} .

*If* :math:`\sum n_i \left[ r_i^{b^*} / 2 - x_i^{b^*} \right] > 0` *there is a highest point. It is not needed.*

*Proof.* :math:`\ell(0, b) = \sum n_i [ \log b + b \log (x_i / r_i) - \log x_i ]` is highest at :math:`b^*`. The sum is :math:`G(b^*)`. If it is above 0, :math:`p(b^*) > \ell(0, b^*) \ge \ell(0, b)` for every :math:`b`. So at a highest
:math:`p(b)` the best :math:`\theta` is not 0, and Theorem 17 applies.

*Not needed:* 20 units failed at 9.5 and one at 5, all in the data because they failed by 10. No age explains them all. :math:`b^* = 12.22`, and the sum over :math:`10^{b^*}` is :math:`21 / 2 - 20 \cdot 0.5344 - 0.0002 = -0.19`. But for a constant,
:math:`\ell(0, b^*) = 21 \log 12.22 - 21 = 31.56`. The member with :math:`b = 30` and :math:`\Lambda = 5` at the age 10 has

.. math:: 21 \log 30 + 30 \, (20 \log 0.95 + \log 0.5) + 21 \log \frac{5}{1 - e^{-5}} - 5 \cdot 20 \cdot 0.95^{30} = 32.33 .

:math:`\blacksquare`

**Corollary 8.** (*the shape is held*). *Let the shape be held at* :math:`b`, *the covariates say only to which of some groups a unit belongs, and each group have a unit that was alive at some age. There is a
highest point if and only if* :math:`G_g(b) > 0` *for each group in which no unit whose window has no upper end failed.*

*Proof.* :math:`\ell` is the sum of the :math:`\ell_g(\theta_g, b)`, each with a :math:`\theta_g > 0` of its own. By the first part of the last theorem's proof, which uses neither the unit from the start nor the rule, such a function has a highest value at a :math:`\theta_g > 0`
if some failure in the group is in a window without an end, or if :math:`G_g(b) > 0`. If not, its highest value is at 0, is there alone, and is approached and not reached. :math:`\blacksquare`

A plain warning is in this: right truncated failures alone need not say anything of the scale. *Where at the highest point of* :math:`p` *the middles of what is known are, in some group whose failures are all right truncated, not before those of the windows, the best fit has failures
in that group that are rare without limit.*

Every limit
-----------

The last two sections ask that there be no flat way, or that every unit came late, or that there be no rare way. Here nothing of that kind is asked. The law is the smallest value's,
the rows are of any kind, in any windows, with any covariates of full rank. The likelihood can run off in three ways only. Each has a limit that is a smaller problem of the same sort, and there are
finitely many of them. The best of these limits is what a member has to reach.

If a rule explains every row and some row is an exact failure there is no highest point, by Theorem 6 (a). So *here let no row be an exact failure if a rule explains every row.*

A row's share when its failures are rare without limit is, with the weight,

.. math::

    c_i(b) = n_i \log \frac{e^{b e_i} - e^{b s_i}}{e^{b r_i} - e^{b l_i}} \;\text{ (a range)} , \qquad
    c_i(b) = n_i \log \frac{b \, e^{b s_i}}{e^{b r_i} - e^{b l_i}} \;\text{ (an exact failure)}

in a window with an upper end, and 0 for a unit still running in a window without one. At :math:`b = 0` it is the same with the lengths :math:`e_i - s_i`, 1 and :math:`r_i - l_i`.

**Definition.** *The three ways, and their limits.*

- *A* rare way :math:`\kappa` *is as in the last section. Its limit at* :math:`k` *and* :math:`b > 0` *is the sum of the usual terms of the rows with* :math:`x_i' \kappa = 0` *and of the* :math:`c_i(b)` *of the
  rows with* :math:`x_i' \kappa < 0`. *(A row with* :math:`x_i' \kappa > 0` *is of a unit only found failed, and adds 0.)*
- *A* flat way :math:`\theta` *is as in the last section;* :math:`\theta = 0` *is one if the inequalities allow it, as they do where every unit came late. Its limit at* :math:`k` *is the sum of*

  - :math:`- n_i e^{x_i' k}` *for each unit watched from the start and still running, and* :math:`n_i \log (1 - e^{- e^{x_i' k}})` *for each watched from the start and found failed in a window without
    an upper end, where* :math:`x_i' \theta = 1`;
  - *for the units that came late, the usual term at* :math:`b = 0`, *that is with the hazard* :math:`e^{x_i' k}`, *where* :math:`x_i' \theta = 0`, *and* :math:`c_i(0)` *where* :math:`x_i' \theta > 0`.

  *The other rows add 0.*
- *A* steep way :math:`\gamma` *is a rule that explains every row. Its limit at* :math:`k` *is the sum of* :math:`- n_i e^{x_i' k}` *for each row that starts inside its window at* :math:`s_i = t_i`,
  *and of* :math:`n_i \log (1 - e^{- e^{x_i' k}})` *for each that ends inside at* :math:`e_i = t_i`. *The other rows add 0.*

A limit depends on the way only by which of the inequalities are equalities, and which are not. So there are finitely many, and for each choice a linear programme says whether there is such a way.

**Lemma 20.** (*the way behind a sequence*). *Let* :math:`a_1, \ldots, a_N` *be vectors and* :math:`w_m` *points such that each* :math:`a_j' w_m` *tends to a finite number* :math:`c_j`, *for* :math:`j` *in a set* :math:`F`, *or to*
:math:`+\infty` *or* :math:`-\infty`. *Then some* :math:`w` *has* :math:`a_j' w = 0` *for* :math:`j` *in* :math:`F` *and* :math:`a_j' w > 0` *or* :math:`< 0` *for the others, as their limit is* :math:`+\infty` *or* :math:`-\infty`. *And some*
:math:`w'` *has* :math:`a_j' w' = c_j` *for* :math:`j` *in* :math:`F`.

*Proof.* Let :math:`w'_m` be the shortest vector with :math:`a_j' w'_m = a_j' w_m` for :math:`j` in :math:`F`. It is a linear function of these numbers, so it tends to a :math:`w'`, with :math:`a_j' w' = c_j`. As the
:math:`w'_m` stay bounded, :math:`a_j' (w_m - w'_m)` has the sign of the limit for each other :math:`j` from some :math:`m` on, and it is 0 for :math:`j` in :math:`F`. Take :math:`w = w_m - w'_m` for such an :math:`m`. :math:`\blacksquare`

**Theorem 18.** (*every limit*). *Let the law be the smallest value's, the covariates have full rank, and no row be an exact failure if a rule explains every row.*

*(a) The limit of each way at each* :math:`k`, *and* :math:`b` *for a rare way, is the limit of* :math:`\ell` *along members.*

*(b) If members leave every closed and bounded set of the half-space* :math:`b > 0`, *then on a part of them* :math:`\ell \to -\infty`, *or* :math:`\ell` *tends to the limit of some way at some* :math:`k` *(and* :math:`b`\ *).*

*(c) Let* :math:`L^*` *be the least upper bound of all these limits,* :math:`-\infty` *if there is no way. There is a highest point if and only if some member has* :math:`\ell \ge L^*`.

*Proof of (b).* Go to a part on which :math:`b_m` tends to some :math:`b` from 0 to :math:`\infty`, both included, and every number named below tends to a limit, :math:`\pm \infty` included. An exact failure adds at most :math:`n_i (C + \log (1 + b))` (case 1 of
Theorem 14 and the proof of Theorem 16), any other row at most 0. Two bounds are used throughout. With :math:`\Lambda_v = \Lambda(l, v)`, *the chance to be alive at* :math:`s` *is at most* :math:`e^{-\Lambda_s}`, as
:math:`(x - y) / (1 - y) \le x` for :math:`y \le x \le 1`. *The chance to have failed by* :math:`e < r` *is at most* :math:`\Lambda_e + \Lambda_e / \Lambda_r`, as :math:`1 / (1 - e^{-y}) \le 1 + 1 / y`; the second term is 0 for :math:`r = \infty`. An exact failure's density at
:math:`s` is :math:`e^{\mu + b s} e^{-\Lambda_s} / (1 - e^{-\Lambda_r})`.

*Case A:* :math:`0 < b < \infty`. The numbers are :math:`\mu_i = x_i' k_m`. For a unit alive at :math:`s`, :math:`\mu_i \to \infty` makes its row, exact or not, add :math:`-\infty`, by the first bound. For a unit that failed by :math:`e` and whose window has no end so does
:math:`\mu_i \to -\infty`, by the second. The others stay below a number. So if :math:`\ell` does not tend to :math:`-\infty`, neither happens. Lemma 20 for the vectors :math:`x_i` gives a :math:`\kappa` with :math:`x_i' \kappa \le 0` for the first units, :math:`\ge 0` for the second, and a :math:`k` with
:math:`\mu_i \to x_i' k` where :math:`x_i' \kappa = 0`. If :math:`x_i' \kappa = 0` for every row, :math:`k_m \to k` by the full rank, and the members do not leave every closed and bounded set. So :math:`\kappa` is a rare way. A row with :math:`x_i' \kappa = 0` tends to its
term at :math:`(k, b)`. One with :math:`x_i' \kappa < 0` has :math:`\mu_i \to -\infty`. If its window has an end the row tends to :math:`c_i(b)`, and if not the unit is still running and :math:`\Lambda_s \to 0`. One with :math:`x_i' \kappa > 0` was not known to be alive at any age, so it was
found failed, with :math:`\Lambda_e \to \infty`, and adds :math:`o(1)`.

*Case B:* :math:`b = 0`. Let :math:`L_m = \log (1 / b_m) \to \infty`. The numbers are :math:`\lambda_i = x_i' k_m + L_m` for the units watched from the start, :math:`\mu_i = x_i' k_m` for those that came late, and :math:`L_m`.

*From the start:* :math:`\Lambda_v = e^{\lambda_i + b_m v}`. An exact failure adds :math:`-\infty`, by case 1 of Theorem 14 or of Theorem 16. So does a unit alive at :math:`s` whose window has an end, by the latter. So does a range that starts at :math:`s` in a window without one: its chance is at most
:math:`e^{-\Lambda_s} (\Lambda_e - \Lambda_s) = e^{-\Lambda_s} \Lambda_s (e^{b_m (e - s)} - 1) \le C b_m`. With one of these :math:`\ell \to -\infty`, and there is no flat way. A unit still running tends to :math:`- e^{\lambda_i}`, and to :math:`-\infty` if
:math:`\lambda_i \to \infty`. One found failed, no end to its window, tends to :math:`\log (1 - e^{-e^{\lambda_i}})`, and to :math:`-\infty` if :math:`\lambda_i \to -\infty`. One found failed whose window ends at :math:`r` has a chance between :math:`\Lambda_e / \Lambda_r = e^{-b_m (r - e)} \to 1`
and 1, whatever :math:`\lambda_i` does.

*Late:* :math:`\Lambda(p, q) = e^{\mu_i} (q - p) (1 + o(1))`. As in case A a unit alive at :math:`s` adds :math:`-\infty` if :math:`\mu_i \to \infty`, and one that failed by some age in a window without an end if :math:`\mu_i \to -\infty`. If :math:`\mu_i` tends to a finite number the row tends to its
term at :math:`b = 0`. If :math:`\mu_i \to -\infty` it tends to :math:`c_i(0)`, or 0 for a running unit in a window without an end; if :math:`\mu_i \to \infty`, to 0.

Suppose that :math:`\ell` does not tend to :math:`-\infty`. Lemma 20 for the vectors :math:`(x_i, 1)`, :math:`(x_i, 0)` and :math:`(0, 1)` and the points :math:`(k_m, L_m)` gives a :math:`w` whose last coordinate is above 0. Divide by it and write :math:`w = (-\theta, 1)`. Then
:math:`\lambda_i` tends to :math:`\infty`, a finite number or :math:`-\infty` as :math:`x_i' \theta` is below 1, 1, or above 1, and :math:`\mu_i` as it is below 0, 0, or above. So what was found is that :math:`\theta` is a flat way. The lemma's :math:`w' = (k', c')` has
:math:`\lambda_i \to x_i' k' + c'` and :math:`\mu_i \to x_i' k'` for the rows with finite limits. With :math:`k = k' + c' \theta` both are :math:`x_i' k`, as :math:`x_i' \theta` is 1 for the first and 0 for the second. So :math:`\ell` tends to the limit of :math:`\theta` at
:math:`k`.

*Case C:* :math:`b = \infty`. *First let no rule explain every row.* Then there is a :math:`\delta > 0` such that for each :math:`\gamma` some row has :math:`s_i \ge x_i' \gamma + \delta` and starts inside, or :math:`e_i \le x_i' \gamma - \delta` and ends inside, by Farkas' lemma as in the proof of Theorem 14. Take
:math:`\gamma_m = - k_m / b_m`, and a part on which it is always the same row. If it starts inside, :math:`y = e^{\mu + b_m s} \ge e^{\delta b_m}`, and :math:`\Lambda_s \ge y (1 - e^{-b_m (s - l)}) / b_m \ge y / (2 b_m)` from some :math:`m` on. The chance is at most
:math:`e^{-\Lambda_s}` and the density at most :math:`2 y e^{-y / (2 b_m)}`: the row adds less than :math:`- n_i b_m^2`, say. If it ends inside, :math:`\Lambda_e \le e^{-\delta b_m} / b_m` and
:math:`\Lambda_e / \Lambda_r \le e^{-b_m (r - e)}`, so the chance is at most :math:`e^{-c b_m}` with a :math:`c > 0`, and the density at :math:`e` is the chance's bound times at most :math:`2 b_m`. The row adds at most :math:`n_i (C + \log b_m - c b_m)`. The others add at most
:math:`C + C \log b_m`. So :math:`\ell \to -\infty`.

*Now let some rule explain every row.* Then no row is an exact failure, and each adds at most 0. The numbers are :math:`\zeta_i(a) = x_i' k_m + b_m a - \log b_m`, for :math:`a = s_i` if the row starts inside and :math:`a = e_i` if it ends inside. :math:`\Lambda(l, a) = e^{\zeta(a)} (1 + o(1))` for
:math:`a > l`. So :math:`\ell \to -\infty` if some :math:`\zeta_i(s_i) \to \infty`, by the first bound, or some :math:`\zeta_i(e_i) \to -\infty`, by the second, as :math:`\Lambda_e / \Lambda_r \le e^{-b_m (r - e)} \to 0`. Suppose that neither happens. As the covariates have a 1 in front, :math:`\zeta_i(a)` is :math:`(x_i, a)' w_m` where
:math:`w_m` is :math:`(k_m, b_m)` with :math:`\log b_m` taken off the constant. Lemma 20 with the vector :math:`(0, 1)` added gives a :math:`w = (\kappa, \beta)`, :math:`\beta > 0`. Let :math:`\gamma = - \kappa / \beta` and :math:`t_i = x_i' \gamma`. As :math:`(x_i, a)' w = \beta (a - t_i)`,

- each :math:`s_i \le t_i`, with :math:`\zeta_i(s_i)` finite in the limit if they are equal and :math:`\to -\infty` if not;
- each :math:`e_i \ge t_i`, with :math:`\zeta_i(e_i)` finite in the limit if they are equal and :math:`\to \infty` if not.

So :math:`\gamma` explains every row. For the finite ones the lemma's :math:`w' = (k', c')` gives :math:`\zeta_i \to x_i' k' + c' t_i = x_i' k` with :math:`k = k' + c' \gamma`.

What does each row tend to? Its chance is 1 less the chance, in its window, to fail before :math:`s` and less that to fail after :math:`e`. The first is :math:`(1 - e^{-\Lambda_s}) / (1 - e^{-\Lambda_r})`. If :math:`s = t`, the later :math:`\zeta(r) = \zeta(s) + b_m (r - s) \to \infty`, and
it tends to :math:`1 - e^{-e^{x_i' k}}`. If :math:`s < t` it is at most :math:`\Lambda_s + \Lambda_s / \Lambda_r \to 0`. The second is at most :math:`e^{-\Lambda_e}`, which tends to 0 if :math:`t < e`; if :math:`e = t`, :math:`\Lambda_r \to \infty` and it tends to :math:`e^{-e^{x_i' k}}`.
So the row tends to what the definition says; as :math:`s < e`, not both ends are at :math:`t`.

*Proof of (a).* Go along :math:`(k + T \kappa, b)`, :math:`T \to \infty`, for a rare way; :math:`k - \theta \log (1 / b)`, :math:`b \to 0`, for a flat way; :math:`k - b \gamma` with :math:`\log b` added to the constant, :math:`b \to \infty`, for a steep way. Then the numbers of the cases A, B and C tend to what they do there, and so do the
rows.

*Proof of (c).* By (a) :math:`\ell` comes as near to :math:`L^*` as one likes. So if every member is below :math:`L^*` none is the highest. Let a member have :math:`\ell \ge L^*`. If none is higher, it is a highest point. If :math:`\ell(\theta_1) > L^*` for some :math:`\theta_1`, take members whose :math:`\ell` tends to the
least upper bound of :math:`\ell`. By (b) they stay in a closed and bounded set of the half-space, as each way's limit is at most :math:`L^* < \ell(\theta_1)`. There :math:`\ell` is continuous and reaches that bound. :math:`\blacksquare`

So the question *is there a best answer?* has become: *how high are finitely many smaller likelihoods?* Each has fewer rows, or fewer numbers to find, or a shape of 0. The theorems before are cases of it: without a way :math:`L^* = -\infty`
(Theorems 14 and 16), and :math:`E` of Theorem 15 is the limit of the flat way 0. A fit that is above :math:`L^*` *proves that there is a best answer,* and not that the fit is it. One below :math:`L^*` is not the best.

Three plain uses follow.

**Corollary 9.** (*units in groups, whenever they came*). *Let the covariates say only to which of some groups a unit belongs, and each group have a unit that was alive at some age. Let* :math:`p` *and* :math:`G_g` *be as in Theorem 17. There is a highest point
if and only if at some* :math:`b > 0`

.. math:: p(b) \ge p(b') \;\text{ for every } b' > 0 , \qquad G_g(b) > 0 \;\text{ for each group in which no unit whose window has no upper end failed.}

*If no rule explains every row,* :math:`p(b) \to -\infty` *as* :math:`b \to \infty`. *If every unit came late,* :math:`p(b)` *tends as* :math:`b \to 0` *to* :math:`p(0)`, *its value for the laws whose hazard is constant in* :math:`v`. *So then it is the highest point of one curve on* :math:`b \ge 0` *that has to be looked at,
and whether it is at 0.*

*Proof.* The first part is the last step of the proof of Theorem 17. It uses only what is said there of :math:`\ell_g` at one :math:`b`, and that needs a unit alive at some age in each group and no more. The second is case C, which holds whatever :math:`k` is. For the third every :math:`\ell_g(\theta, b)` is continuous on :math:`\theta \ge 0`,
:math:`b \ge 0`, with the value :math:`-\infty` at :math:`\theta = 0` where a unit whose window has no upper end failed, and the unit alive at some age keeps the best :math:`\theta` bounded for :math:`b` near 0. :math:`\blacksquare`

**Corollary 10.** (*one covariate that is a number*). *Let the covariates be 1 and a number* :math:`z_i` *that takes two values or more, every unit have been alive at some age, and no rule explain every row.*

*(a) There is no rare way if units whose window has no upper end failed at two values of* :math:`z`, *or at one that is neither the smallest nor the largest of the data. If there is no flat way either, as with one failure at a known age watched from the start, there is a highest point.*

*(b) Let every row be a failure whose window has an upper end, and let there be no flat way. Then the rare ways have three limits: every failure is rare; every one but those of the largest* :math:`z`; *every one but those of the smallest. With* :math:`\ell_z(\theta, b)` *for what the rows of one* :math:`z` *add*

.. math::

    L^* = \sup_{b > 0} \max \left[ \max_{\theta \ge 0} \ell_{z_{\max}}(\theta, b) + \sum_{z_i < z_{\max}} c_i(b) , \;
    \max_{\theta \ge 0} \ell_{z_{\min}}(\theta, b) + \sum_{z_i > z_{\min}} c_i(b) \right] ,

*two curves in the shape. There is a highest point if and only if some member reaches it.*

*(c) In (b) it is enough that at a* :math:`b` *where* :math:`L^*` *is reached, by the first curve say,* :math:`G > 0` *for the largest* :math:`z` *and for the next; or that* :math:`\sum_z G_z(b) \, e^{c z} > 0` *for some number* :math:`c`, *if it is reached with* :math:`\theta = 0`. *This is not needed.*

*Proof.* (a) A rare way :math:`(\kappa_0, \kappa_1)` has :math:`\kappa_0 + \kappa_1 z \le 0` at every :math:`z` of the data, and :math:`= 0` where such a unit failed. A line that is 0 at two places is 0, and so is one that is 0 at an inner point and nowhere above it. Then Theorem 16.

(b) A line that is nowhere above 0 at the values of :math:`z`, and not 0 at all of them, is 0 at none, or at the largest only, or at the smallest only. Each limit is that of the definition. The first is the case :math:`\theta = 0` of both others. By case C and case 1 of Theorem 16, or Theorem 18, nothing else is there.

(c) At a fixed :math:`b` the term of a row with a small :math:`e^{\mu}` is :math:`c_i(b) + n_i e^{\mu} g_i / b + O(e^{2 \mu})`, where :math:`\sum n_i g_i` over the rows of a :math:`z` is :math:`G_z(b)` (the proof of Theorem 17). Take the best :math:`\theta > 0` for :math:`z_{\max}`, and the line that has it there and falls towards the smaller
:math:`z` with a slope :math:`T`. As :math:`T \to \infty` the largest of what the others add beyond :math:`c_i` is that of the next :math:`z`, which has the sign of its :math:`G`. So some members are above :math:`L^*`. If :math:`\theta = 0`, take :math:`\mu = c z - T`: what is added is :math:`e^{-T} (\sum_z G_z e^{c z} / b + o(1))`.

*Not needed.* Let :math:`v` be the log of the age, every unit be watched from the start and in the data because it failed by 10. At :math:`z = -1` five units failed at 2 and five at 4, at :math:`z = 1` the same, and one at :math:`z = 0` failed at 9. No rule explains
them, as two at one :math:`z` failed at two ages. By the symmetry the two curves are one, and it is highest at :math:`b = 1.436`, with :math:`\Lambda = 5.30` at the age 10 for the group that is not rare: :math:`L^* = -21.83`. There :math:`G / 10^b = 0.5 - 0.9^{1.436} = -0.36` for :math:`z = 0`, the next. But the member with :math:`b = 2` and
:math:`\Lambda = 8` at the age 10 for every :math:`z` has :math:`\ell = -14.97`. :math:`\blacksquare`

So for a covariate that is a number there is an exact answer, as a comparison. But there is no exact one from a sign at the best limit, as Theorem 17 has it for groups. The reason is that groups can become rare one by one, and the points of a line cannot: the unit in the middle stands in the way, and past it is a higher place.

**Corollary 11.** (*a rule, and no failure at a known age*). *Let some rule explain every row and no row be an exact failure.*

*(a) If some rule does so with none of the* :math:`s_i` *and* :math:`e_i` *that it has to respect at* :math:`t_i`, *there is no highest point.*

*(b) If no unit has a window, there is none either, unless every row is of a unit found failed by, or still running at, just its* :math:`t_i`. *Then there may be a highest point, and never a single one.*

*(c) With late entry there can be a best answer, and neither the rule nor the lack of a known age is a reason to refuse the data.*

*Proof.* (a) is Theorem 6 (a): the limit is 0, and each member is below it.

(b) Take a member :math:`(k, b)`. Where :math:`s_i = t_i` its :math:`\Lambda_s` is :math:`e^{x_i' k + b t_i} / b = e^{x_i' k^*}`, with :math:`k^* = k + b \gamma` less :math:`\log b` in the constant, and the same holds where :math:`e_i = t_i`. So such a row adds at most what it adds to the limit of :math:`\gamma` at :math:`k^*`, and less if it is a
range with a start and an end. Every other row adds less than 0. So the member is below :math:`L^*`, unless every row is as said. Then :math:`\ell(k, b)` is a function of :math:`k^*` alone, the same for :math:`(k - (b' - b) \gamma + \log (b' / b), b')` for every :math:`b'`, the last in the constant.

(c) *One sample.* 10 units watched from the start were found failed by 2; 10 that came at 1 were running at 2; one that was watched from the start failed between 2 and 3. The time 2 explains every row, and no other does. There is no flat way, by the last unit, and no rare way. So
:math:`L^*` is the limit of that rule, the highest of :math:`10 \log (1 - e^{-h}) - 11 h`:

.. math:: L^* = 10 \log \tfrac{10}{21} + 11 \log \tfrac{11}{21} = -14.53 .

The Weibull with :math:`\Lambda(t) = 2.5 \, (t / 2)^{0.06}` has :math:`\ell = -0.857 - 1.018 - 5.318 = -7.19`. A hazard that falls suits the units that came at 1 and are still alive, and the rule does not see it.

*A covariate.* Seven units with :math:`z = 0` came at 8 and were running at 32. One with :math:`z = 1` was found failed by 16, watched from the start. Four with :math:`z = 2` came at 2 and failed between 8 and 32. In the log to the base 2 a rule has :math:`t \ge 5` at :math:`z = 0`, :math:`t \le 4` at 1 and :math:`t \ge 3` at 2, so it is
:math:`5 - z`. The limit is that of :math:`-7 h_0 + \log (1 - e^{-h_1}) - 4 h_2` with :math:`h_1^2 = h_0 h_2`. For a given :math:`h_1` the best :math:`7 h_0 + 4 h_2` is :math:`q h_1`, :math:`q = 2 \sqrt{28} = 10.583`, so the highest is :math:`- \log (1 + q) - q \log (1 + 1 / q) = -3.4051`. The member of ``WeibullPH`` with
:math:`\alpha = 78`, :math:`\beta = 3` and the coefficient 2.35 has :math:`\ell = -0.4758 - 2.4473 - 0.4671 - 0.0023 = -3.3924`. And no other limit is higher: a flat way has :math:`\theta_0 \ge 0` and
:math:`\theta_0 + 2 \theta_1 = 0`, for the units of :math:`z = 0` and 2, so the four add their term with a hazard constant in the log of the age, :math:`4 \log [e^{-2 h} (1 - e^{-2 h})] \le 4 \log \tfrac14 = -5.545`, and the others at most 0. There is no rare way: it would have
:math:`\kappa_0 + 2 \kappa_1 = 0`, :math:`\kappa_0 \le 0` and :math:`\kappa_0 + \kappa_1 \ge 0`, so be 0. So :math:`L^* = -3.4051` and there is a highest point. :math:`\blacksquare`

Every limit, normal and logistic
--------------------------------

The same question for the other two laws. :math:`\Phi` is the law of :math:`z = \mu_i + b v`, :math:`\mu_i = x_i' k`, and :math:`S = 1 - \Phi`. The rows are of any kind, in any windows, the covariates of full rank, and *again no row is an exact failure if a rule explains every
row* (Theorem 6 (a)). Two bounds hold for each law: *the chance to be alive at* :math:`s` *is at most* :math:`S(z_s) / S(z_l)`, *the chance to have failed by* :math:`e` *at most* :math:`\Phi(z_e) / \Phi(z_r)`.

A *steep way* :math:`\gamma` is, as before, a rule that explains every row. Its limit at :math:`k` is here the sum of :math:`n_i \log S(x_i' k)` for each row that starts inside its window at :math:`s_i = t_i`, and of :math:`n_i \log \Phi(x_i' k)` for each that ends inside at
:math:`e_i = t_i`; the other rows add 0.

**The logistic law.** Its density falls exponentially on both sides. So the law of a unit seen through a window can tend to one that falls, or that rises, exponentially, while the shape stays as it is.

**Definition.** *For the logistic law*

- *a* tail way *is a* :math:`\kappa` *with* :math:`x_i' \kappa \le 0` *for each unit that was watched from the start and was alive at some age,* :math:`\ge 0` *for each that failed by some age and whose window has no upper end, and not 0 for every row. Its limit at* :math:`k`
  *and* :math:`b > 0` *is the sum of the usual terms where* :math:`x_i' \kappa = 0`; *of* :math:`n_i` *times the log of the share of the range in the window under the density* :math:`e^{b v}` *where* :math:`x_i' \kappa < 0` *and the window has an upper end; and of the same under* :math:`e^{- b v}`
  *where* :math:`x_i' \kappa > 0` *and the unit came late. The other rows add 0. (For an exact failure the density at* :math:`s_i`, *cut to the window, is in the place of the share.)*
- *the* flat way *is there if each unit without a window is only known to be still running or found failed; each that came late, in a window without an upper end, is still running; and each that was watched from the start, in a window with an end, is only found failed. Its limit at* :math:`k` *is the sum
  of* :math:`n_i \log S(x_i' k)` *for the first units if still running, and* :math:`n_i \log \Phi(x_i' k)` *if found failed; and, where the window has two finite ends, of* :math:`n_i \log [(e_i - s_i) / (r_i - l_i)]`, *with 1 for* :math:`e_i - s_i` *for an exact failure.*

**Theorem 19.** (*every limit, logistic*). *(a) Each of these limits is the limit of* :math:`\ell` *along members. (b) If members leave every closed and bounded set of the half-space, then on a part of them* :math:`\ell` *tends to* :math:`-\infty` *or to a number not above the least upper bound* :math:`L^*` *of the limits.
(c) There is a highest point if and only if some member has* :math:`\ell \ge L^*`.

*Proof.* (b) Go to a part on which :math:`b_m` tends to some :math:`b`, 0 and :math:`\infty` included, and every number named below to a limit. An exact failure adds at most :math:`n_i (C + \log (1 + b))`, by the proof of Lemma 19, where :math:`h_1 \le 1`; any other row at most 0.

*Case A:* :math:`0 < b < \infty`. The numbers are :math:`\mu_i`. If :math:`\mu_i \to \infty` for a unit watched from the start and alive at :math:`s`, its row adds :math:`-\infty`: :math:`S(z_s)` and the density at :math:`s` tend to 0, and :math:`S(z_l) = 1` and :math:`\Phi(z_r) \to 1`. In the mirror image so does one that failed by :math:`e` in a window without an end if :math:`\mu_i \to -\infty`. If neither happens, Lemma 20 for the :math:`x_i` gives a :math:`\kappa`, a tail way or 0 for every row, and in the last case :math:`k_m` stays bounded. The rows with :math:`x_i' \kappa = 0` tend to
their terms at the lemma's :math:`k`. The density is :math:`b e^{-z} (1 + e^{-z})^{-2}`. So for :math:`\mu_i \to \infty` it is :math:`b e^{-\mu_i} e^{-b_m v}` times a factor that tends to 1, uniformly at :math:`v \ge l`, if :math:`l` is finite: the share tends to that under :math:`e^{-b v}`. If :math:`l = -\infty` the unit was only found failed, and
:math:`\Phi(z_e) \to 1`. The case :math:`\mu_i \to -\infty` is the mirror image.

*Case B:* :math:`b = 0`. The hazard :math:`b_m \Phi(z)` is at most :math:`b_m`, and so is :math:`b_m S(z)`, the slope of :math:`\log \Phi(z)` in :math:`v`. So a unit that came late, in a window without an end, has a chance of at most :math:`b_m (e - l)` to have failed by :math:`e`, a density of at most :math:`b_m`, and one of at least :math:`e^{-b_m (s - l)}` to be alive at
:math:`s`. The mirror image holds for a window with an end and no start. A unit without a window has a density of at most :math:`b_m`. So if the flat way is not there, :math:`\ell \to -\infty`. If it is, the second and the third kind of its units add :math:`o(1)`. In a window with two finite ends the slope of the log of the density is at most :math:`b_m` in size, so the law tends to the
even one, whatever :math:`\mu_i` does. The units without a window add :math:`\log S(\mu_i + b_m s)` or :math:`\log \Phi(\mu_i + b_m e)`. If :math:`\ell` does not tend to :math:`-\infty`, these stay bounded, so they differ by :math:`o(1)` from :math:`\log S(\mu_i)` and :math:`\log \Phi(\mu_i)`, whose sum with the rest is the flat way's limit at :math:`k_m`.

*Case C:* :math:`b = \infty`. *If no rule explains every row,* then as in Theorem 18 some :math:`\delta > 0` and some row, the same on a part, have :math:`z_s \ge \delta b_m` for a unit alive at :math:`s`, or the mirror image. On the stretch before :math:`s` of length :math:`\delta / 2`, cut to the window, :math:`z \ge \delta b_m / 2`, so the log of the density falls there by at least
:math:`b_m / 2` a unit from some :math:`m` on, and by Lemma 1 of the one-sample page the row adds at most :math:`n_i (C - c \, b_m)`, :math:`c > 0`.
The others add at most :math:`C + C \log b_m`. *If a rule explains every row,* each row adds at most 0. The numbers are :math:`z_i(a) = x_i' k_m + b_m a`, for :math:`a = s_i` if the row starts inside, and :math:`a = e_i` if it ends inside. If :math:`z_i(s_i) \to \infty`, :math:`S(z_s) / S(z_l) \to 0`, as :math:`z_s - z_l = b_m (s - l) \to \infty` and the slope of :math:`- \log S` is
at least :math:`1/2` above 0. So this does not happen, nor does :math:`z_i(e_i) \to -\infty`. Lemma 20 for the vectors :math:`(x_i, a)` and :math:`(0, 1)` gives, as in Theorem 18, a rule :math:`\gamma` that explains every row, with :math:`z_i(a)` finite in the limit, and tending to :math:`x_i' k`, where :math:`a = t_i`; :math:`z_i(s_i) \to -\infty` where :math:`s_i < t_i`, and
:math:`z_i(e_i) \to \infty` where :math:`e_i > t_i`. The chance in the window to fail before :math:`s` is :math:`[\Phi(z_s) - \Phi(z_l)] / [\Phi(z_r) - \Phi(z_l)]`. For :math:`s = t` it tends to :math:`\Phi(x_i' k)`, as :math:`l < t < r`. For :math:`s < t` it is at most :math:`\Phi(z_s) / \Phi(z_r) \to 0`. The mirror image holds for the chance to fail after :math:`e`. So each row tends to what the
definition says.

(a) Go along :math:`(k + T \kappa, b)`; along :math:`(k, b)`, :math:`b \to 0`; and along :math:`(k - b \gamma, b)`, :math:`b \to \infty`. (c) is as in Theorem 18. :math:`\blacksquare`

**The normal law.** Its tail falls faster and faster, so with the shape as it is a window's law gathers at one end when :math:`\mu_i` runs off. It tends to an exponential law only as the shape goes to 0, and then each unit has a rate of its own.

If some :math:`\kappa` is as in Theorem 6 (b) there is no highest point. So let there be none.

**Definition.** *For the normal law an* exponential way *is a vector* :math:`h`, *0 included, with*

- :math:`x_i' h \le 0` *for each unit without a window that is still running and* :math:`\ge 0` *for each that was found failed; if any unit without a window failed at a known age, or between two, there is no such way;*
- :math:`x_i' h > 0` *for each unit that came late and failed by some age in a window without an upper end;*
- :math:`x_i' h < 0` *for each unit that was watched from the start and was alive at some age, in a window with an upper end.*

*Its limit at* :math:`k` *is the sum of*

- :math:`n_i \log S(x_i' k)` *or* :math:`n_i \log \Phi(x_i' k)` *for the units without a window, still running or found failed, with* :math:`x_i' h = 0`;
- :math:`n_i` *times the log of the share of the range in the window under the density* :math:`e^{- x_i' h \, v}`, *where that density has a finite integral over the window (and as before for an exact failure).*

*The other rows add 0.*

**Theorem 20.** (*every limit, normal*). *Let no* :math:`\kappa` *be as in Theorem 6 (b). Then (a), (b) and (c) of Theorem 19 hold for the normal law, with the exponential and the steep ways.*

*Proof.* (b) By the proof of Lemma 19 an exact failure adds at most :math:`n_i [C + \log (1 + b + b |z_s|)]`, so at most :math:`C + C \log [1 + b (1 + |k| + b)]`. Any other row adds at most 0. The slope of the log of the density is :math:`- b z`. As no :math:`\kappa` is as in Theorem 6 (b), and the :math:`\kappa` of length 1 are a closed and bounded set, there is a :math:`c > 0` such that *for each* :math:`\kappa` *some row
starts inside and has* :math:`x_i' \kappa \ge c |\kappa|`, *or ends inside and has* :math:`x_i' \kappa \le - c |\kappa|`. Go to parts as before.

*Case A:* :math:`b_m \to b < \infty` *and* :math:`b_m |k_m| \to \infty`. (That is so if :math:`b > 0`, as :math:`|k_m| \to \infty` then.) Take the row for :math:`\kappa = k_m`, always the same on a part. If it starts inside at :math:`s`, :math:`z \ge c |k_m| / 2` at every age from :math:`l` on, or from :math:`s - 1` on for :math:`l = -\infty`. So the log of the density falls there by at least :math:`c \, b_m |k_m| / 2` a unit, and by Lemma 1 of the one-sample page the row adds at most
:math:`n_i (C + C \log (1 + b_m |k_m|) - c' b_m |k_m|)`. The mirror image holds for the other kind. The others add at most :math:`C + C \log (1 + b_m |k_m|)`. So :math:`\ell \to -\infty`.

*Case B:* :math:`b_m \to 0` *and* :math:`b_m k_m \to h`. Let :math:`H_i = x_i' h`. On each bounded set the slope of the log of the density, :math:`- b_m (\mu_i + b_m v)`, tends to :math:`- H_i`, uniformly.

- *Two finite ends:* the law tends to that with the density :math:`e^{-H_i v}`.
- *Late, no end.* If :math:`H_i > 0` the slope is below :math:`- H_i / 2` at every :math:`v \ge l` from some :math:`m` on, as it falls with :math:`v`. So the integrals converge and the law tends to the same. If :math:`H_i \le 0`, the density at each :math:`v` of :math:`[l, l + D]` is at most :math:`1 + \epsilon` times that at every later one there, for every :math:`D` and :math:`\epsilon`, from some :math:`m` on. So the density at :math:`e` and the chance to have failed by :math:`e`
  tend to 0, the latter being at most :math:`C (e - l) / D`: a unit that failed adds :math:`-\infty`, one still running :math:`o(1)`.
- *From the start, with an end:* the mirror image.
- *No window.* The density is at most :math:`b_m`, so a known age, or two finite ends, add :math:`-\infty`. A unit still running adds :math:`\log S(\mu_i + b_m s)`, which tends to :math:`-\infty` if :math:`H_i > 0` and to 0 if :math:`H_i < 0`, as :math:`\mu_i = (H_i + o(1)) / b_m`. Found failed: the mirror image.

So if :math:`\ell` does not tend to :math:`-\infty`, :math:`h` is an exponential way. The units without a window and with :math:`H_i = 0` add what they do in the definition at :math:`k = k_m`, but for :math:`o(1)`: for a unit still running :math:`\log S(\mu_i + b_m s)` stays above some number, so :math:`\mu_i` stays below one, and there the slope of :math:`\log S` is bounded, while :math:`b_m s \to 0`; found failed is the mirror image. All others tend to what the definition says.

*Case C:* :math:`b_m \to \infty`. *If no rule explains every row,* let :math:`\gamma_m = - k_m / b_m`, :math:`t_i = x_i' \gamma_m`. Some row starts inside at :math:`s_i \ge t_i + \rho`, or ends inside at :math:`e_i \le t_i - \rho`, with :math:`\rho = c' (1 + |\gamma_m|)` and a fixed :math:`c' > 0`: for large :math:`|\gamma_m|` by the :math:`c` above, as the ages are in :math:`[0, 1]`, and for the others by the :math:`\delta` of Theorem 18. In the first case
:math:`z = b_m (v - t_i) \ge b_m \rho / 2` for :math:`v` from :math:`s - \rho / 2` on, cut to the window. There the log of the density falls by at least :math:`b_m^2 \rho / 2` a unit, on a stretch before :math:`s` that is not shorter than a fixed length. So by Lemma 1 again the row adds at most :math:`n_i (C + C \log (b_m (1 + \rho)) - c'' b_m^2 \rho)`, and the others at most :math:`C + C \log (b_m (1 + \rho))`. The second case is the mirror
image. *If a rule explains every row,* the last proof holds as it stands: of the law it uses that the slopes of :math:`- \log S` above 0 and of :math:`\log \Phi` below 0 are at least a fixed number in size.

(a) Go along :math:`(h / b + k, b)`, :math:`b \to 0`, and along :math:`(k - b \gamma, b)`, :math:`b \to \infty`. (c) is as in Theorem 18. :math:`\blacksquare`

*How hard the limits are.* The steep ways' limits are concave in :math:`k`, for both laws: a binary regression with the link of the law on the rows whose end is at :math:`t_i`. So is the flat way's. For the normal law the exponential ways with the same units at :math:`x_i' h = 0` have a limit that is concave in :math:`h` and in :math:`k`, which are apart in it: the second derivative of
a row in :math:`x_i' h` is the variance of the age in the range less that in the window, for an exponential law, and the one-sample page has that it is not above 0. A tail way's is a smaller likelihood of the logistic law, and can have many peaks.

What "none" needs
-----------------

**Remark.** *A fit in hand that is below* :math:`L^*` *is not the best answer. One above* :math:`L^*` *proves that there is a best answer, and not that the fit is it. To say that there is* none *takes more: that no member at all reaches* :math:`L^*`. A search that finds none does not show it. A ceiling over every member does (Theorem 5), or an argument from the rows, as in Theorems 6, 11 and 17 and in
the next corollary. And what a climb finds for a limit is a number that :math:`L^*` is not below. That is enough for the first statement and not for the second, where :math:`L^*` itself has to be known, or a ceiling on it.

**Corollary 12.** (*failures in every group, and no best answer*). *There are data with two groups, each of ten failures at known ages, for which neither* ``LogNormalAFT`` *nor the accelerated failure time model of a LogLogistic* (``AFT(LogLogistic)``) *has a highest point, though no rule explains every row.*

*Proof.* In the first group ten units were taken over at the age 10; nine failed at 11 and one at 1000. In the second ten were taken over at 20; nine failed at 22 and one at 2000. Two ages in one group are not explained by one time. Every row is an exact failure that came late in a window without an end. With :math:`v` the log of the age *less that at the takeover*, which changes :math:`\mu` of each
group by a number of its own and no more, nine failed at :math:`q = \log 1.1 = 0.0953` and one at :math:`\log 100`, in each. Let :math:`T = 9 q + \log 100 = 5.463`.

*LogNormal.* These are failures alone, the kind (b) of Theorem 11. An exponential way needs a rate :math:`H_g > 0` for each group, and its limit is the sum of :math:`10 \log H_g - H_g T`, highest at :math:`H_g = 10 / T = 1.831` for both: :math:`L^* = 2 \, (10 \log 1.831 - 10) = -7.908`. The exponential law of rate :math:`H` has the mean square :math:`2 / H^2`. The slope of :math:`\ell` in :math:`q = b^2` there is, as in the one-sample page's
Theorem 8,

.. math:: \tfrac12 \sum_i \left( \frac{2}{H^2} - v_i^2 \right) = \tfrac12 \, (11.94 - 42.58) < 0 ,

and by 3 of Theorem 11 there is no highest point.

*LogLogistic.* With :math:`w = e^{-\mu} > 0` for a group, a failure at :math:`v` of a unit that came at 0 adds

.. math:: \log b - b v + \log (1 + w) - 2 \log (1 + w e^{-b v}) .

So a group adds :math:`g(b) = 10 \log b - b T`, which is at most :math:`10 \log (10 / T) - 10 = -3.954`, and :math:`10 \log (1 + w) - 18 \log (1 + w e^{-b q}) - 2 \log (1 + w / 100^{b})`. If :math:`1.8 \, e^{-b q} \ge 1`, that is for :math:`b \le \log 1.8 / q = 6.167`, the latter is below 0, as :math:`(1 + y)^{1.8} > 1 + 1.8 y` for :math:`y > 0`. For a larger :math:`b`, as :math:`1 + w \le e^{b q} (1 + w e^{-b q})`, it is at most :math:`10 b q`. Then the group adds at most
:math:`10 \log b - 4.510 \, b`, which falls from :math:`b = 2.22` on and is :math:`-9.62` at 6.167. So each group adds less than :math:`-3.954`, and every member is below :math:`-7.908`. The tail way with :math:`x_i' \kappa > 0` for both groups has that value for its limit at :math:`b = 10 / T`. So :math:`L^* \ge -7.908`, and there is no highest point. :math:`\blacksquare`

What the data say: nearly all failed soon after the takeover, and the last one lived a hundred times as long. That is a hazard that falls faster than one over the age. In the log of the age the hazard of a LogNormal and of a LogLogistic rises, so after the takeover neither can do better than one that is constant there, a power law of the age. That is a limit of both, and a member of neither.

Late entry only: how many peaks
-------------------------------

For one sample there is no limit to the number of peaks already: Theorem 8 of ``docs/proofs/counting_peaks.rst`` has data for it, some of them in windows shut at both ends. Here no window has an upper end, every unit came late, and the peaks are counted by the groups.

**Theorem 21.** (*as many as there are groups, with late entry only*). *For every* :math:`K` *there are data on* :math:`K` *groups, with failures at known ages, units found failed and units still running, every unit came late and no window with an upper end, for which the
likelihood under the smallest value's law* (``WeibullPH``, ``WeibullAFT``, ``GumbelPH``) *has a highest point and* :math:`K` *peaks at least.*

*Proof.* *One group.* Take units that all came at :math:`v = 0` or later: 10 found failed by 5 that came at 0; :math:`n` still running at 4 that came at 2; one that failed at 3 and came at 0. Let :math:`P(b)`, :math:`b \ge 0`, be the highest value of its log-likelihood over :math:`\mu`. At each :math:`b` the log-likelihood is strictly concave in :math:`\mu`
with a second derivative that is not 0, and it is smooth in :math:`(\mu, b)` at :math:`b = 0` too, as :math:`\Lambda` is the integral of :math:`e^{\mu + b v}` over a bounded stretch. So :math:`P` is smooth. Its slope at 0 is :math:`S` of Theorem 15: 0.113 for :math:`n = 4` and :math:`-0.211` for :math:`n = 5`. It is continuous in :math:`n`, and a weight need not be a
whole number: *take an* :math:`n` *between 4 and 5 with* :math:`P'(0) = 0`. Then :math:`|P(x) - P(0)| \le C x^2` for :math:`x \le x_0`. More running units do not raise :math:`P(0)`, so it is at most its value for :math:`n = 4`, :math:`-6.77`. The member of Theorem 15 (c) with the hazard :math:`9 \, e^{3 (v - 5)}` has at least its value for :math:`n = 5`,
:math:`-0.511 - 0.745 - 3.803 - 0.007 = -5.07`. So :math:`P(3) > P(0)`. No single time explains the rows, so :math:`P(b) \to -\infty` as :math:`b \to \infty`. Hence :math:`P` is highest at some :math:`\beta^* > 0`, and there are :math:`\beta_0 < \beta^* < \beta_1` with :math:`P(\beta_0), P(\beta_1) \le P(\beta^*) - \delta`, :math:`\delta > 0`,
and :math:`P(\beta^*) \ge P(0) + \delta`. And :math:`|P(x) - P(0)| \le C (1 + x)`: from above by Lemma 19, and from below by the member with the hazard :math:`e^{x (v - 4)}`, whose rows add at least :math:`- C (1 + x)`.

*Many groups.* For :math:`j = 0, \ldots, K - 1` let group :math:`j` be this one with every :math:`v` multiplied by :math:`c^j` and every weight by :math:`w_j = (\epsilon / c)^j`. At the shape :math:`b` its best value over its own :math:`\mu` is :math:`w_j P(b c^j)` but for a constant. So the highest value over all the coefficients at :math:`b` is, but for a constant,

.. math:: p(b) = \sum_j w_j \left[ P(b c^j) - P(0) \right] .

Look at :math:`b = \beta c^{-j}` for :math:`\beta` in :math:`[\beta_0, \beta_1]`. The part of group :math:`j`, over :math:`w_j`, is :math:`P(\beta) - P(0)`. That of a group :math:`i < j` is at most

.. math:: \left( \frac{c}{\epsilon} \right)^{j - i} C \left( \beta_1 c^{-(j - i)} \right)^2 = C \beta_1^2 \, (\epsilon c)^{-(j - i)}

in size, if :math:`\beta_1 / c \le x_0`, and that of a group :math:`i > j` at most :math:`(\epsilon / c)^{i - j} \, C (1 + \beta_1 c^{i - j}) \le C (1 + \beta_1) \, \epsilon^{i - j}`. Choose :math:`\epsilon` small, and then :math:`c` large, so that all these together are below :math:`\delta / 3`, :math:`c \ge \beta_1 / x_0` and :math:`c > \beta_1 / \beta_0`. Then :math:`p` is higher at
:math:`\beta^* c^{-j}` than at both ends of :math:`[\beta_0 c^{-j}, \beta_1 c^{-j}]`. So it has a highest value on this stretch inside it. With the best coefficients there, that is a point which no other point of the strip is higher than: a peak of :math:`\ell`. The :math:`K` stretches have no point in common.

*A highest point.* No rule explains every row, as none does in one group. For :math:`j = 0` what was shown gives :math:`p(\beta^*) > p(0) = 0`. So by Corollary 9 there is one: each group has a unit whose window has no upper end and that failed. :math:`\blacksquare`

*Two groups, in whole numbers.* In the first 100 units that came at 0 were found failed by 0.25, 50 that came at 0.1 were still running at 0.2, and 10 that came at 0 failed at 0.15. In the second 10 that came at 0 were found failed by 5, 5 that came at 2 were running at 4, and one that came at 0 failed at 3. These are logs of ages for a Weibull, ages for a
Gumbel. By computation there are two peaks, at the shapes 2.76 and 23.0, the second 1.83 lower than the first.

So with late entry alone no fixed number of starts finds every peak of every regression. That is a statement about units found failed (or ranges): with failures at known ages and running units alone there is one peak at most, however many the groups (Theorem 10).

Fewer limits to look at
-----------------------

The ways of one kind that are given by inequalities are many. Not all have to be looked at. This is about the rare and the flat ways of the smallest value's law, the tail ways of the logistic law and the steep ways of all three. The logistic law's flat way is one alone, and
the normal law's exponential ways have a limit that changes with :math:`h` itself: the lemma does not speak of these two.

Of the inequalities of the rows call that of row :math:`i` *an equality* for a way if :math:`x_i' \kappa = 0` (rare and tail ways), :math:`x_i' \gamma = s_i` or :math:`e_i` for an end that the rule has to respect (steep ways), or :math:`x_i' \theta = 1` for a unit watched from the start and 0 for one that came late (flat ways of the smallest value's law; there a unit watched from the start, found failed, in a
window with an end is left out, as it adds 0 whatever :math:`\theta` is). For :math:`\kappa` that is asked of every row, whether an inequality binds it or not. The equalities of a way are a set of rows, and for the steep ways of rows and ends.

**Definition.** *A* corner *is a way such that no other of its kind has all its equalities and one more.*

**Lemma 21.** (*the corners are enough*). *For each of these kinds the least upper bound of the limits of all ways is that of the corners' limits. A corner of the rare or the tail ways has* :math:`p - 1` *independent covariate vectors among its equalities,* :math:`p` *the number of coefficients, and is given by them but for its length and
sign. A corner of the steep ways has* :math:`p` *and is given by them, and so has one of the flat ways if the covariates of the rows that are not left out have full rank.*

*Proof.* Let :math:`u` be a way that is not a corner, and :math:`v` one with all its equalities and more. The ways of one kind, with the vector 0 for the rare and the tail ways, are a convex set, as they are given by linear inequalities that hold with equality or not. Go from :math:`u` straight to :math:`v`. On the way the equalities of :math:`u` stay. Stop at the first point :math:`u_1` at which another row, or end, becomes an equality. This comes at :math:`v` at the latest. Up to there
no other row has changed its side. :math:`u_1` *is a way:* for rare and tail ways it is not 0 for every row, or else :math:`v` is a multiple of :math:`u`, with the same equalities.

*The limits of* :math:`u` *are limits of those of* :math:`u_1`. Let :math:`d = u - u_1`. It is 0 on the equalities of :math:`u`. On those that :math:`u_1` has besides, it is on the side on which :math:`u` is. Take the limit of :math:`u_1` at :math:`k + T d` for the rare and the tail ways, with the same :math:`b`, and at :math:`k - T d` for the flat and the steep ways, and let :math:`T \to \infty`. The rows on which both are equalities add the same at each :math:`T`. The rows on
which neither is add the same in both limits. For a row that is an equality of :math:`u_1` alone the predictor runs off to the side on which :math:`u` has it, and its term tends to what it adds to the limit of :math:`u`. That is what the cases of the proofs of Theorems 18 to 20 say of one row, at the shape :math:`b`, at 0, or for the terms with :math:`e^{x_i' k}`, :math:`S` and :math:`\Phi`, which tend to 0. So the least upper bound for
:math:`u_1` is not below that for :math:`u`. If :math:`u_1` is not a corner go on from it. Each step adds an equality, so this ends.

*How many equalities.* Let the equalities of a rare or a tail way :math:`u` have fewer than :math:`p - 1` independent vectors. Then some :math:`d`, no multiple of :math:`u`, is orthogonal to them. As the covariates have full rank :math:`d` is not 0 for every row, so along :math:`u + \tau d` for :math:`\tau` of one sign some row becomes an equality. At the first such :math:`\tau` it is a way with all the equalities of :math:`u` and one more, and not 0. So :math:`u` is not a corner. For the steep and the
flat ways the same holds with fewer than :math:`p`, with any :math:`d \ne 0` orthogonal to them; for steep ways each row has an end that the rule has to respect, as a range that is its whole window is left out. :math:`\blacksquare`

So with :math:`N` different rows the choices of :math:`p - 1` or :math:`p` of them, or of their ends, give every corner, and there are at most as many as such choices, twice for the rare and the tail ways. In Corollary 10 (b) the corners are two: every unit is rare but those of the largest :math:`z`, or but those of the smallest. The third limit there, with every unit rare, need not be looked at.

A climb
-------

**Theorem 13.** *Let the data be of a kind in Theorem 10 and have a highest point. Then a climb, as defined on the first page, reaches it from any start if 1 to 3 of Theorem 7 hold or, under Theorem 11, if every law at the edge
adds* :math:`-\infty`; *and in the other cases of Theorem 11 from any start that is better than the best law at the edge.*

*Proof.* The points as good as the start are a closed and bounded set of :math:`b > 0`, by the proof of Theorem 7 or of Theorem 11, and there is one point there with a slope of 0. The first page's Theorem 4
says the rest. :math:`\blacksquare`

For other data it is false: by Theorem 12 there are data with a lower peak, from which a climb does not leave. So for those a fit is not known to be the best answer until Theorem 4 has been worked out for it.

What is open
------------

- *A condition on the rows alone.* Theorems 18 to 20 say that there is a best answer exactly if some member is at least as good as the best limit. When that is so is read off the rows only for some kinds of data (Theorems 6, 7, 11, 14, 16 and 17). Theorem 4 or 5 decides many others, one at a time.
- *How high a limit is.* Each is a smaller likelihood. Those of the steep ways are concave, and so are those of the flat ways where no unit that came late is in a window with an end. A rare way's, and a flat way's with such windows, can have more than one peak, for all that is proven here. So can a tail way's of the logistic law. The other limits of Theorems 19 and 20 are concave.
- *That the search ends.* Theorem 4 is about a finite set of cells. That cutting cells comes to such a set whenever there is one highest point is not proven. The code stops after a number of cells and says "not known".
- *The number of peaks* for the smallest value's and the normal law with windows that end, units found failed or ranges. For the smallest value's law it is not bounded, for one sample in some windows (``docs/proofs/counting_peaks.rst``, Theorem 8) and for groups with late entry alone (Theorem 21). For late entry alone and a given number of groups no bound is proven here.
- *Models that are not of this form:* the proportional odds of a Weibull, whose baseline is not of a family that the odds move within; a Normal in accelerated failure time, where covariates multiply the age and the
  place adds to it; a cure share with late entry; zero-inflated rows that do not say whether their unit failed at 0.
