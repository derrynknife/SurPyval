:orphan:

Proofs for Regressions on Truncated Data
========================================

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
  windows (Theorem 10). In general there can be two, and for the logistic laws any number (Theorem 12).
- So a fit is proven by a ceiling over every parameter value, worked out for the data in hand (Theorems 1 to 4). It proves at the same time that
  there is a best answer. The same way it can be proven that there is none (Theorem 5).
- For the kinds of data with one peak the condition is exact, where every unit entered late too: the likelihood then also has to rise from the best
  law whose hazard is constant in the (log) age (Theorem 11).
- For a Weibull or a Gumbel with late entry and rows of any kind: if one unit that was watched from the start failed at a known age, there is a best answer exactly when
  no straight line explains every row and no mix of the covariates pushes every unit the way its row allows (Corollary 4). If every unit entered late that rise is still
  enough, and no longer needed (Theorem 15).
- With right truncation the same two laws can fit best with failures that are rare without limit. One failure in each group that is in the data whatever its age rules that out (Corollary 6). Without
  it one curve in the shape decides (Theorem 17).
- What is not proven is in the last section: above all, data of other kinds in which every unit entered late.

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
number. How high these limits are has then to be compared with the members. It is worked out here where every unit came late.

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

A climb
-------

**Theorem 13.** *Let the data be of a kind in Theorem 10 and have a highest point. Then a climb, as defined on the first page, reaches it from any start if 1 to 3 of Theorem 7 hold or, under Theorem 11, if every law at the edge
adds* :math:`-\infty`; *and in the other cases of Theorem 11 from any start that is better than the best law at the edge.*

*Proof.* The points as good as the start are a closed and bounded set of :math:`b > 0`, by the proof of Theorem 7 or of Theorem 11, and there is one point there with a slope of 0. The first page's Theorem 4
says the rest. :math:`\blacksquare`

For other data it is false: by Theorem 12 there are data with a lower peak, from which a climb does not leave. So for those a fit is not known to be the best answer until Theorem 4 has been worked out for it.

What is open
------------

- *Data on which 1 of Theorem 7 fails and Theorem 6 does not apply.* Then a direction :math:`\kappa` is held only by rows whose window is shut on the side that matters. As the parameters run off along it, the law of
  each such unit tends to one that falls or rises exponentially, or to the odds of a logistic law, and :math:`\ell` to a finite limit. There is a best answer if some member is at least as good as the best such limit.
  For one sample the one-sample page has the limits and, for some rows, an exact condition (its Theorems 1, 2, 7 and 8). For a regression Theorem 11 has it for its two kinds of data, and Theorems 14 and 15
  for the smallest value's law with late entry alone, but where there is a flat way and some unit was watched from the start, or a rule that explains every row and no failure at a known age. Theorems 16 and 17
  have it for the same law with windows that end where there is neither way, and for groups that each have a unit alive at some age, with a unit from the start as Theorem 17 asks and no rule that explains every row. So groups in which every unit came late, where some window ends, are open, and so is a rule that explains every row with no failure at a known age. With other covariates and a rare way the limits can leave some units rare and others not; that comparison is not worked out here. For all others *the limits
  are not listed here, and no condition on the rows is proven*: so for a regression in which all units entered late, if the law is logistic or normal with units found failed or ranges, or windows end (but for failures under the normal law).
  Theorem 4 or 5 still decides many of them, one at a time.
- *Data on which 2 fails*: every failure at a known age, and every range with two finite ends, has a window that is shut on both sides.
- *A rule that explains every row, some* :math:`t_i` *at an end, and no exact failure.*
- *That the search ends.* Theorem 4 is about a finite set of cells. That cutting cells comes to such a set whenever there is one highest point is not proven. The code stops after a number of cells and says "not known".
- *The number of peaks* for the smallest value's and the normal law with windows that end, units found failed or ranges.
- *Models that are not of this form:* the proportional odds of a Weibull, whose baseline is not of a family that the odds move within; a Normal in accelerated failure time, where covariates multiply the age and the
  place adds to it; a cure share with late entry; zero-inflated rows that do not say whether their unit failed at 0.
