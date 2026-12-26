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
*Exponential*, with :math:`v` the log age and :math:`b` held at 1.

Row :math:`i`, of weight :math:`n_i > 0`, has the range :math:`[s, e]` in the window
:math:`[l, r]`, :math:`l \le s \le e \le r`, :math:`l < r`, or it is an exact
failure, :math:`s = e` finite and :math:`s > l`. A row whose range is its window
says nothing and is left out. The ages are moved and scaled so that every finite
one is in :math:`[0, 1]`, which changes :math:`\ell` by a constant and
:math:`(k, b)` by a linear map. The log-likelihood :math:`\ell` is the sum of

.. math::

    n_i \left[ \log P(s, e) - \log P(l, r) \right] ,

with the density at :math:`s` in the place of :math:`P(s, e)` for an exact failure.

*What is assumed of the fit.* The likelihood is this one: no penalty, no offset,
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

*Proof.* (a) :math:`f` falls in :math:`H` and is above 0; :math:`1 - e^{-H}` is at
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

*Proof.* (a) :math:`h' = h (h - z)`, which is above 0, as :math:`h(z) > z`. For
convexity: :math:`1/h(z)` is :math:`\int_0^\infty e^{-z u - u^2/2} du`, the moment integral of
:math:`e^{-zu}`; write :math:`R` for it. :math:`h'' = (2 R'^2 - R R'') / R^3`, and :math:`2 R'^2 > R R''`
is Sampford's inequality (*Annals of Mathematical Statistics* 24, 1953). (b) For :math:`z \le 0` it is a
positive number and one not below 0. For :math:`z > 0` its slope is :math:`- z h'' \le 0`, so it falls to
its limit, and that is 0: :math:`h(z) = z + 1/z + O(z^{-3})`, so :math:`h' = h (h - z) = 1 + O(z^{-2})`
and :math:`h - z h' = O(1/z)`. As :math:`h'' > 0`, it is above the limit. :math:`\blacksquare`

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
r_0)`, *or* :math:`\max(\mu, 0)(e - s)` *where* :math:`q = 0`.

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
above 0,* :math:`\ell` *is nowhere on the cell above its largest value at a point of it.*

*Proof.* Each row is the sum of the terms named, by Lemma 4, the definition of the hazard and Lemma 10,
and each term has a ceiling. :math:`n_i > 0`. :math:`\blacksquare`
