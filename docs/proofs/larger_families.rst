:orphan:

Proofs: the Larger Families
===========================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 2, 3, 4 and 7; Theorems 5, 6, 8, 9, 10 and
11. In Lean with limits: Lemma 1 (left out: the GeneralizedF); Theorem 1 (left out: the
GeneralizedF. For the other two nothing: the limit laws are written out in the theorem);
Theorem 2 (left out: shown of any set of laws that is closed under moving and stretching
the log age; that the GeneralizedGamma (every ``Q``) and the ExpoWeibull are such sets
is ``gg_laws`` and ``ew_laws`` (``LargerFamiliesLaws``). The GeneralizedF is not shown
yet); Theorem 3 (left out: the GeneralizedF); Theorem 4 (left out: the formula ``c'' = 1
/ k - ψ'(k + 1)``); Lemma 5 (left out: the value at ``Q = 0`` itself (the formula
divides by ``Q``). It is shown for all other ``Q`` up to 1 in size, where the page has
1/4); Lemma 6 (left out: the series of ``g`` (its integral is what is used), and that of
``c_w''`` in the sum); Theorem 7 (left out: the mirrored case (the Pareto law, ``Q <
0``) is this one on the reversed ages and is not written out. That the program's rate is
the best one is an assumption (``LastLaw.rate``); the page's step for a rate known to a
part in 10⁷ is not in); Theorem 12 (left out: the same step for the rate). Everything
else is worked out here, and Lean has not checked it, also where this page calls it
proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

What is proven of the maximum likelihood fits of the ``GeneralizedGamma``, the
``ExpoWeibull``, the ``GeneralizedF`` and the ``Beta4``, on data without
truncation and with every parameter free. For each: whether there is a best
answer, how many peaks there can be, whether a climb finds the best, and how the
fit in hand is proven to be it. A step that is not proven says so in its place,
and the last section lists them.

.. contents::
   :local:
   :depth: 1

The data and three facts
------------------------

:math:`y` is the log of the age. A row with the count or weight :math:`n_i > 0`
is a range :math:`[l_i, r_i]` of :math:`y`: a failure at a known age
(:math:`l_i = r_i`), a unit still running (:math:`r_i = \infty`), one found
failed (:math:`l_i = -\infty`), or an interval with two finite ends. A row that
allows every age is left out. A failure adds :math:`n_i` times the log of the
density of :math:`y`, any other row :math:`n_i` times the log of the chance of
its range. (Densities of the age itself add a constant.) :math:`N` is the sum of
the :math:`n_i` and :math:`E` that of the failures at known ages. *One age
explains every row* if it is in every range. If none does,

.. math::

    d = \max_i l_i - \min_i r_i > 0 .

*Log-concave* means that the log is concave.

**Fact 1** (Prekopa 1973). *If* :math:`g(x, t)` *is log-concave in both together,
then* :math:`\int g(x, t) \, dt` *is log-concave in* :math:`x`. In particular the
log of the chance that a log-concave density gives to :math:`[p, q]` is concave in
:math:`(p, q)`, and strictly where the density is strictly log-concave (Lemma 1 of
the page *Proofs That a Fit Has a Solution*, "the first page" below).

**Fact 2** (convergence of types). *If the laws of* :math:`X_n` *tend to that of*
:math:`X`, *and those of* :math:`(X_n + a_n) / \rho_n` *to a law* :math:`F`, *and
neither limit is a single point, then* :math:`F` *is the law of*
:math:`(X + a) / \rho` *with* :math:`a_n \to a` *and* :math:`\rho_n \to \rho > 0`.

**Fact 3.** *Let* :math:`f` *be a log-concave density with the highest value*
:math:`M`, *at* :math:`t`. *Where* :math:`|y - t| = D > 2 / M`,

.. math::

    f(y) \le M e^{-D M / 2} , \qquad \text{and the chance past } y \text{ is at
    most } 2 e^{-D M / 2} .

*Proof.* If :math:`f(y) > M / 2`, the density is above :math:`M / 2` all the way
from :math:`t` to :math:`y`, whose chance is then above :math:`D M / 2 > 1`. So
:math:`f(y) \le M / 2`. Between the two :math:`\log f` is above its chord, whose
exponential has the integral :math:`D (M - f(y)) / \log(M / f(y))`. That is at most
1, so :math:`\log (M / f(y)) \ge D M / 2`. Past :math:`y` the log falls at least as
fast as the chord, at :math:`M / 2` or more, which gives the chance.
:math:`\blacksquare`

When there is a best answer: one theorem for three families
-----------------------------------------------------------

The GeneralizedGamma, the ExpoWeibull and the GeneralizedF have strictly
log-concave densities of :math:`y` (shown for each below). A *limit law* is one
that is not a member, is not a single point, and is the limit of members.

**Theorem 1.** *Let no age explain every row, and let some row be a failure at a
known age or an interval. Let* :math:`B` *be the highest log-likelihood among the
limit laws, a density that jumps counted at its higher side. Suppose that members
come as near as one likes to each limit law's log-likelihood. Then there is a best
answer if and only if some member's log-likelihood is at least* :math:`B`.

*Proof.* Take members whose log-likelihood tends to its least upper bound.
Let :math:`M_n` be the highest value of the density of each and :math:`t_n` its
place.

- :math:`M_n` *stays bounded.* One of the rows with the latest start and the
  earliest end is at least :math:`d / 2` from :math:`t_n`. By Fact 3 it adds at
  most its weight times :math:`\log M_n + \log 2 - d M_n / 4`. The others add at
  most :math:`E \log^+ M_n`. The sum falls without end as :math:`M_n` grows.
- :math:`M_n` *stays above some positive number.* A failure adds at most
  :math:`n_i \log M_n`, an interval :math:`n_i \log (M_n (r_i - l_i))`, and no
  other row more than 0.
- :math:`t_n` *stays bounded.* Else by Fact 3 the failure or the interval has a
  density or a chance that falls to 0.

So by Fact 3 the laws are tight, and some of them converge to a law. It is
log-concave (a property that limits keep), and as the densities are bounded it has
a density :math:`f`. Chances of ranges converge. Log-concave densities converge at
every inner point of the support of :math:`f`, and to 0 outside. At an end
:math:`c` of the support take :math:`y_1 < y_2 < c` inside: by concavity
:math:`f_n(c) \le f_n(y_2) (f_n(y_2) / f_n(y_1))^{(c - y_2) / (y_2 - y_1)}`. Let
:math:`n` grow, and then :math:`y_2 \to c`: the limit is at most :math:`f(c-)`. So
the least upper bound is at most the log-likelihood of :math:`f`, a member or a
limit law. If :math:`f` is a member, it is a best answer, and it is at least
:math:`B`, to which members come near. If :math:`f` is a limit law, the least
upper bound is :math:`B`, and it is reached exactly by the members that have
:math:`B`. :math:`\blacksquare`

**Theorem 2.** *If one age explains every row there is no best answer, but where
every finite end is that one age and there are both units found failed and units
still running: then a whole curve of laws is the best.*

*Proof.* For the age :math:`t` go from a member at :math:`Y` to the law of
:math:`t + (Y - t) / s`, :math:`s > 1`, a member too. No range that holds
:math:`t` loses chance, and one with a finite end other than :math:`t` gains. A
failure at :math:`t` gains :math:`n_i \log s`. So no member is the best if there is
a failure or such an end. If every end is :math:`t`, only :math:`F(t)` counts: with
both kinds of row every member with :math:`F(t) = n_F / N` is best
(:math:`n_F` the units found failed), with one kind :math:`F(t)` can be brought
nearer to 0 or 1 without end. :math:`\blacksquare`

**Theorem 3.** *Let every row be a unit found failed, at the ages* :math:`u_i`, *or
one still running, at the ages* :math:`v_j`, *and let no age explain them all. If
the mean of the* :math:`u_i` *(by weight) is not above that of the* :math:`v_j`,
*there is no best answer. If it is, Theorem 1 holds, with the laws that give the same
chance of failure at every age among the limits; the best of them has the
log-likelihood* :math:`V = n_F \log(n_F / N) + n_R \log(n_R / N)`.

*Proof.* Let a member have :math:`F(y_0) = n_F / N` and the density :math:`f_0`
there. :math:`\log F` and :math:`\log (1 - F)` are strictly concave (Fact 1), so
they lie below their tangents at :math:`y_0`, and

.. math::

    \sum_F n_i \log F(u_i) + \sum_R n_j \log (1 - F(v_j)) \le V + N f_0 \,
    (\bar u - \bar v) ,

with equality only if every age is :math:`y_0`, which would explain every row. So
where :math:`\bar u \le \bar v` every member is below :math:`V`, which the members
with an ever larger spread and that :math:`F(y_0)` come near.

For the other half go through the proof of Theorem 1. :math:`M_n` stays bounded as
before. If :math:`M_n \to 0`, :math:`F` changes by at most :math:`M_n` times the
range of the ages between any two of them, and the limit of the log-likelihood is at
most :math:`V`. If not, :math:`t_n` stays bounded, as a law that leaves on either
side brings the chance of one of the two kinds of row to 0. The rest is as there.
:math:`\blacksquare`

Tools for a ceiling
-------------------

All three families have, beside their one or two shapes, a place and a spread.
Write a member as :math:`w = \rho y - a`, :math:`\rho > 0`, with a density of
:math:`w` that depends on the shapes only. A failure adds
:math:`n_i (\log \rho + \log g(w_i))`.

**Lemma 1.** *At fixed shapes the log-likelihood is concave in*
:math:`(\rho, a)`, *and strictly where the rows have two different finite ends or a
failure at a known age.*

*Proof.* Fact 1, as Theorem 1 of the first page.
:math:`\blacksquare`

**Lemma 2.** (One shape.) *Let* :math:`\ell` *be concave in the plane. Let*
:math:`p_j = r v_j`, *with* :math:`v_1, v_2, v_3` *of length 1 and 120 degrees
apart, and let the slope of* :math:`\ell` *at* :math:`p_j` *be*
:math:`-r v_j + e_j` *with* :math:`|e_j| \le \eta r`, :math:`\eta \le 1/2`. *Then
everywhere* :math:`\ell \le \max_j \ell(p_j) + r^2 (1 + \eta)`.

*Proof.* Let :math:`x = \tau u`, :math:`|u| = 1`, :math:`\tau \ge 0`. Some
:math:`v_j` is within 60 degrees of :math:`u`, so :math:`u \cdot v_j \ge 1/2`. By
the tangent plane at :math:`p_j`

.. math::

    \ell(x) - \ell(p_j) \le \tau (-r u \cdot v_j + u \cdot e_j) + r^2 - r v_j \cdot
    e_j \le \tau r (\eta - \tfrac12) + r^2 (1 + \eta) . \quad \blacksquare

It is used in coordinates in which the curvature at the best point found is about
:math:`-1`. It holds in any that are linear in :math:`(\rho, a)`, however the point
was found.

**Lemma 3.** (Between shapes.) *Let the best log-likelihood over* :math:`\rho` *and*
:math:`a` *at the shape* :math:`k` *be* :math:`\Lambda(k) = C(k) + \Phi(k)`, *with*
:math:`\Phi` *concave and* :math:`C` *convex. Between two shapes* :math:`k_1 < k_2`
:math:`\Phi` *is below the line through its values at two shapes up to*
:math:`k_1`, *and below the line through those at two shapes from* :math:`k_2` *on.
So* :math:`\Lambda` *is at most* :math:`C` *plus the lower of the two lines, whose
highest value is at* :math:`k_1`, *at* :math:`k_2` *or where the lines cross.*

*Proof.* A concave function is below a chord's line outside the chord. On either
side of the crossing :math:`C` plus one line is convex, and highest at an end.
:math:`\blacksquare`

The values of :math:`\Phi` are known from below (a member) and from above (Lemma
2), and each line is taken with the ends that make it highest.

**Lemma 4.** (A range whose law changes.) *Let* :math:`h(x, t)` *be twice continuously
differentiable, with* :math:`h_{tt} < 0`, *and let* :math:`t_1(x) < t_2(x)` *be
linear in the number* :math:`x`. *Then*

.. math::

    \frac{d^2}{dx^2} \log \int_{t_1}^{t_2} e^{h} \, dt \;\le\; \text{the mean of }
    \; \sup_v \left[ h_{xx} + 2 h_{xt} v + h_{tt} v^2 \right] = h_{xx} -
    \frac{h_{xt}^2}{h_{tt}} ,

*the mean by the density* :math:`e^h` *on the range. It holds with an open end too
where the integrals of* :math:`h_x^2`, :math:`h_{xx}` *and the right side against*
:math:`e^h` *converge, evenly for* :math:`x` *near the one in question.*

*Proof.* Take the derivative at :math:`x = 0`. Choose :math:`v` on
:math:`[t_1(0), t_2(0)]` with

.. math::

    (v e^{h})' = (c - h_x) e^{h} , \qquad v(t_1) = t_1' , \quad v(t_2) = t_2' :

the first two fix :math:`v`, and the constant :math:`c` the last. For small
:math:`x` the map :math:`t \mapsto t + x v(t)` takes the range at 0 onto the one at
:math:`x`. So the integral is that of :math:`e^{H}` over the fixed range, with
:math:`H(x, t) = h(x, t + x v) + \log (1 + x v')`, and

.. math::

    H_x = h_x + h_t v + v' = c , \qquad H_{xx} = h_{xx} + 2 h_{xt} v + h_{tt} v^2 -
    (v')^2 \quad \text{at } x = 0 .

The second derivative of the log of the integral is the mean of :math:`H_{xx}`
plus the variance of :math:`H_x`. That is a constant, and has none. For an open end
take a finite one that does not move, and let it run off: the second derivatives
converge. :math:`\blacksquare`

The GeneralizedGamma
--------------------

With :math:`Q > 0`, :math:`k = 1 / Q^2` and :math:`G` a Gamma variable of shape
:math:`k`, a member is :math:`y = \mu + \sigma w`, :math:`Q w = \log(G / k)`.
:math:`Q = 0` is the Normal, and :math:`Q < 0` is the member with :math:`-Q` for
:math:`-y`. So all that is said for :math:`Q > 0` holds for :math:`Q < 0` with the
ages reversed. The density of :math:`\log G` is
:math:`e^{k z - e^z} / \Gamma(k)`, strictly log-concave.

**Its limit laws** are the power law that stops at an age, :math:`F = e^{r (y -
m)}` for :math:`y \le m`, and the Pareto law that begins at one,
:math:`1 - F = e^{-r (y - m)}` for :math:`y \ge m`. *Proof.* Let members tend to a
law that is not a single point. If their :math:`k` has a finite positive limit, or
runs off (:math:`w` tends to the Normal), the limit is a member by Fact 2. If
:math:`k \to 0`, take :math:`u = k \log(G / k)`, whose log density is

.. math::
    :label: ggu

    c(k) + u - k (e^{u / k} - 1) , \qquad c(k) = k \log k - k - \log \Gamma(k + 1) .

It tends to :math:`u` for :math:`u < 0` and to :math:`-\infty` for :math:`u > 0`, and
Fact 2 gives the power law. Members come near its log-likelihood: with
:math:`u = r (y - m) - \sqrt k` every chance and every density converges, that at
:math:`m` included, as :math:`k e^{-1 / \sqrt k} \to 0`. :math:`\blacksquare`

1. Existence: the GeneralizedGamma
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Theorems 1, 2 and 3. There is a best answer *exactly when* some age does not explain
every row, the rise of Theorem 3 is there if every row is one-sided, and some member
is as likely as each of the two limit laws and, for one-sided rows, as :math:`V`.
There is no shorter condition known: a member has to be found or ruled out, which
the ceiling below does.

The best limit law is worked out from a finite list, and no such law is above the
number that the slopes at the best one give: at fixed :math:`m` the log-likelihood
is concave in :math:`r`, and the bound is the one of Theorem 5 for :math:`k = 0`.

2. How many peaks: the GeneralizedGamma
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*More than one, the most not known.* Three intervals of one unit each, from 1/4 to
1/2, from 1/2 to 2 and from 2 to 4, have a peak near each of :math:`Q = -3.2`, 0 and
3.2. The best log-likelihoods at :math:`Q = 3.2`, 1.4 and 0.1 are -4.26293, -4.29036
and -4.25265 (densities do not enter), and the best limit law's is -4.26319, which
is what remains as :math:`Q` grows. So there is a peak on either side of 1.4. The
numbers are bounds by Lemma 2, to the digits given.

*What is proven of their number.* At each shape there is one peak (Lemma 1), so the
peaks of the log-likelihood are those of :math:`\Lambda`, a function of the shape alone.
By Theorem 4 below :math:`\Lambda'' \le N c''` in :math:`k`. So a peak that stands
:math:`\delta` above a valley is at least :math:`\sqrt{2 \delta / (N \max c'')}` from
it, with the largest :math:`c''` between the two: at the valley the slope is 0, and
from there :math:`\Lambda` rises by at most :math:`N \max c'' \, (k - k_0)^2 / 2`.
On a closed range of :math:`k > 0` there are finitely many, or :math:`\Lambda` is
constant there: it is analytic, as the best place and spread are where an analytic function
has the slope 0 and a second derivative below 0 in every direction. (For a failure that is
plain. For a range, Lemma 4 with :math:`h = \log g` bounds it by the mean of
:math:`h_{tt} v^2`, and :math:`v` is not 0 where an end moves.) For a range of :math:`Q`
that holds 0 this is *not proven*: there :math:`\Lambda` is smooth, but :math:`c_w` is
not analytic. The same holds for the ExpoWeibull by Theorems 8 and 9.

*Two can be equally good.* On ages whose logs lie evenly about a middle,
:math:`Q` and :math:`-Q` are equally likely, so a best answer with
:math:`Q \ne 0` has a twin. There are such data: 5 failures at each of 1/2 and 2, one
unit in each of the intervals from 1/8 to 1/4 and from 4 to 8, two in the one from 1/2
to 2, ten running at 2 and ten found failed at 1/2. The member with the best place and
spread at :math:`Q = 2.572` is above the best Normal by 0.111 and above the best limit
law by 0.0599.

3. Convergence: the GeneralizedGamma
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

False: there can be lower peaks. At a fixed :math:`Q` it is true, by Lemma 1 and
the proof of Theorem 4 of the first page.

4. The fit in hand: the GeneralizedGamma
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Theorem 4.** *For* :math:`Q > 0` *and* :math:`u = \rho y - a` *the log-likelihood is*
:math:`N c(k)` *plus a jointly concave function of* :math:`(k, \rho, a)`, *for
failures, running units, units found failed and intervals.* :math:`c` *is convex.*

*Proof.* :math:`k (e^{u / k} - 1)` is the perspective of the convex
:math:`e^x - 1`, so jointly convex in :math:`k > 0` and :math:`u`. A failure's term
less :math:`c(k)` is :math:`\log \rho + u - k (e^{u/k} - 1)` with :math:`u` linear in
:math:`(\rho, a)`. Any other row's less :math:`c(k)` is the log of the integral over
:math:`u` of a log-concave function of :math:`(k, u)` on the convex set
:math:`\rho l - a \le u \le \rho r - a`: Fact 1. And
:math:`c'' = 1 / k - \psi'(k + 1) > 0`. :math:`\blacksquare`

(With late entry or a window this is false: such a row takes off the log of a
chance.)

So Lemma 3 holds with :math:`C = N c`. :math:`c(0) = 0`, and :math:`\Phi` has a limit
at 0 from above, which is the best limit law's log-likelihood or more. Below the
least shape looked at, :math:`\Phi` is below the line through it and the next one,
which covers all of :math:`0 < k \le k_1`. That leaves :math:`|Q| \le Q_0 = 1/4`,
where :math:`N c(k)` bends without end in :math:`\log k`.

**Lemma 5.** *The log of the highest density of* :math:`w` *is* :math:`c_w(Q) = \log
|Q| + k \log k - k - \log \Gamma(k)`. *For* :math:`|Q| \le 1/4` *its second
derivative in* :math:`Q` *is* :math:`c_w'' \le -1/6 + Q^4 / 12`.

*Proof.* By Binet's formula :math:`c_w = -\frac12 \log 2 \pi - J`,
:math:`J = \int_0^\infty \varphi(t) e^{-k t} dt`, with
:math:`\varphi(t) = (1 / (e^t - 1) - 1 / t + 1/2) / t`. The second derivative of
:math:`e^{-t / Q^2}` in :math:`Q` is :math:`(4 t^2 / Q^6 - 6 t / Q^4) e^{-t / Q^2}`.
With :math:`t = Q^2 s`

.. math::

    J'' = \int_0^\infty \varphi(Q^2 s) \, (4 s^2 - 6 s) \, e^{-s} ds .

The partial fractions of :math:`1 / (e^t - 1)` give, with :math:`b_n = 2 \pi n`,

.. math::

    \varphi(t) = \sum_{n \ge 1} \frac{2}{t^2 + b_n^2}
    = \frac{1}{12} - \frac{t^2}{720} + t^4 q(t) , \qquad
    q(t) = \sum_{n \ge 1} \frac{2}{b_n^4 (t^2 + b_n^2)} .

The first two terms give :math:`(8 - 6) / 12 = 1/6` and
:math:`-Q^4 (96 - 36) / 720 = -Q^4 / 12`. What is left is
:math:`Q^8 \int s^4 q(Q^2 s) (4 s^2 - 6 s) e^{-s} ds`, and has to be at least 0.
:math:`q` is above 0 and falls, and :math:`q(t) \ge q(0) \, 4 \pi^2 / (t^2 + 4
\pi^2)`, as :math:`b_n^2 / (t^2 + b_n^2)` rises with :math:`n`. The part with
:math:`s < 3/2` is at least

.. math::

    -q(0) \int_0^{3/2} (6 - 4 s) s^5 ds = -q(0) \left( \frac{3^6}{2^6} -
    \frac{4}{7} \cdot \frac{3^7}{2^7} \right) > -1.63 \, q(0) .

On :math:`3 \le s \le 5`, :math:`s^5 e^{-s}` rises and is at least :math:`243 e^{-3}
> 12`, :math:`4 s - 6 \ge 6`, and :math:`Q^2 s \le 5/16`, so that :math:`q \ge 0.99 \,
q(0)`. That part alone is above :math:`2 \cdot 6 \cdot 12 \cdot 0.99 \, q(0) > 142 \,
q(0)`, and the rest with :math:`s > 3/2` is above 0. :math:`\blacksquare`

**Lemma 6.** *Let* :math:`f_Q` *be the log density of* :math:`w`, *and* :math:`\lambda
= f_Q'(w) = (1 - e^{Q w}) / Q`. *The highest value over* :math:`w` *of*
:math:`f_Q(w) - m w` *is* :math:`c_w(Q) + m^2 g(m Q)`, *for* :math:`m Q < 1`,

.. math::

    g(x) = \sum_{j \ge 2} \frac{x^{j - 2}}{j (j - 1)} = \int_0^1 \frac{1 - t}{1 - x
    t} \, dt , \qquad g''(x) \le \tfrac16 \max \left( 1, (1 - x)^{-2} \right) .

*So its second derivative in* :math:`Q` *is* :math:`c_w'' + m^4 g''(m Q)`.

*Proof.* At the best :math:`w`, :math:`e^{Q w} = 1 - m Q`, and the value is
:math:`c_w + (x + (1 - x) \log (1 - x)) / Q^2` with :math:`x = m Q`, whose series is
the one above. :math:`g''(x) = \int_0^1 2 t^2 (1 - t) / (1 - x t)^3 dt` rises on
:math:`x < 1` and is 1/6 at 0. For :math:`0 \le x < 1` compare series:
:math:`g'' = \sum_{j \ge 0} \frac{(j + 2)(j + 1)}{(j + 4)(j + 3)} x^j` and
:math:`(1 - x)^{-2} / 6 = \sum_j (j + 1) x^j / 6`, and :math:`6 (j + 2) \le (j + 4)
(j + 3)`, that is :math:`j^2 + j \ge 0`. :math:`\blacksquare`

**Theorem 5.** (Next to the Normal.) *Take a cell* :math:`[Q_a, Q_b]` *on one side of 0
within* :math:`|Q| \le 1/4`, *its middle* :math:`Q_m`, *and the three points*
:math:`x_j` *of Lemma 2 at* :math:`Q_m`. *Hold the slope* :math:`m` *of each row in
each finite end of its range, in* :math:`w`, *as it is at* :math:`x_j`. *Let*
:math:`s_i(Q)` *be the highest value over its ends of the row's term less* :math:`m`
*times the ends. Then with*

.. math::

    D_j(Q) = \sum_i n_i s_i(Q) + (\text{terms that do not depend on } Q) , \qquad
    D_j(Q_m) = \ell(Q_m, x_j) ,

*the best log-likelihood at every* :math:`Q` *of the cell is at most*
:math:`\max_j D_j(Q) + r^2 (1 + \eta)`. *Also* :math:`D_j(Q) \ge \ell(Q, x_j)`, *and*
:math:`s_i''` *is at most the mean over the row's range, at the best ends, of*
:math:`c_w'' + \lambda^4 g''(\lambda Q)`.

*Proof.* A row's term is concave in its ends, so at every :math:`Q` it is at most
:math:`s_i(Q)` plus :math:`m` times the ends, with equality at :math:`Q_m` and
:math:`x_j`. For the failures :math:`\log \rho \le \log \rho_j + \rho / \rho_j - 1`.
The sum is :math:`D_j(Q)` plus the slope of :math:`\ell(Q_m, \cdot)` at :math:`x_j`
times :math:`x - x_j`. For any :math:`x` the proof of Lemma 2 has a :math:`j` for
which that is at most :math:`r^2 (1 + \eta)`. At :math:`x = x_j` it is 0, which gives
the second claim.

For a failure :math:`s_i''` is Lemma 6. For another row :math:`s_i` is the highest
value over the ends of a function that is strictly concave in them, so
:math:`s_i''` is the highest value, over the velocities of the ends, of the second
derivative of the term along a line. Lemma 4 bounds each of those by the same
number, with :math:`h = f_Q(t)`. And :math:`h_{QQ} - h_{Qt}^2 / h_{tt}` is the second
derivative of :math:`\sup_t (f_Q(t) - \lambda t)` at the slope :math:`\lambda` held,
Lemma 6. :math:`\blacksquare`

If :math:`D_j'' \le K` on the cell, then for :math:`e > 0` and :math:`0 \le \tau`

.. math::

    D_j(Q_m + \tau) \le D_j(Q_m) + \frac{\tau}{e} \left( D_j(Q_m) - D_j(Q_m - e) \right)
    + \frac{K}{2} \tau (\tau + e) ,

as :math:`D_j - K Q^2 / 2` is concave, and there :math:`D_j(Q_m - e)` may be replaced
by :math:`\ell(Q_m - e, x_j)`, which is no higher. The other side is the same.

**Lemma 7.** (The number :math:`K`.) *For a row with the slopes* :math:`m` *held, the
mean of* :math:`\lambda^4 \max(1, (1 - \lambda Q)^{-2})` *over its range is, at every
shape from 0 to* :math:`Q \le 1/4`, *at most the following.*

- *A failure:* :math:`m^4 / \min(1, 1 - m Q)^2`.
- *A range that begins at* :math:`w_0 \ge 0` *and has no end, with* :math:`h = |m|`:
  :math:`R(h) = 3 Q e_3 + 3 e_2 + h^4`, :math:`e_2 = 1 + h Q + h^2`, :math:`e_3 = 2 Q
  e_2 + 2 h + h^3`.
- *One that ends at* :math:`w_0 \le 0` *and has no beginning, with* :math:`h = |m|` *and*
  :math:`p = 1 - h Q > 0`:

  .. math::

      L(h) = \frac{3 + 2 Q^2}{(1 - Q^2)(1 - 2 Q^2)} \left( 1 + \frac{h Q}{p} + \frac{h
      Q}{p^2} \right) + \frac{h Q + 3 h^2 + h^4}{p^2} .

- *One that* :math:`w = 0` *is in: the larger of* :math:`3 + 9 a Q + 6 Q^2 + 6 a Q^3`
  *and* :math:`[(3 + 2 Q^2)(1 + 4 b Q) + 2 b Q] / [(1 - Q^2)(1 - 2 Q^2)]`, *with*
  :math:`a` *the hazard of* :math:`w` *at 0 for* :math:`Q = 1/4` *and*
  :math:`b = 1 / \sqrt{2 \pi}`.
- *An interval on one side of 0: the least of the bounds above for the range without
  the end that is further from 0, and the largest value of the function that its two
  slopes allow.*

*Proof.* With :math:`G = k e^{Q w}`, :math:`\lambda = (k - G) / \sqrt k` and
:math:`1 - \lambda Q = G / k`. The function is :math:`(G - k)^4 / k^2` for
:math:`G > k` and :math:`(k - G)^4 / G^2` for :math:`G < k`, and grows both ways from
:math:`G = k`.

*To the right.* Let :math:`H = h \sqrt k` be the hazard of :math:`\log G` at
:math:`g`. Integrating the derivative of :math:`G^k e^{-G} p(G)` gives, over
:math:`G > g`, that the mean of :math:`(G - k) p(G)` is that of :math:`G p'(G)` plus
:math:`H p(g)`. So the means :math:`E_j` of :math:`(G - k)^j` have

.. math::

    E_1 = H , \qquad E_j = (j - 1)(E_{j - 1} + k E_{j - 2}) + H (g - k)^{j - 1} .

The hazard of a log-concave density is at least minus the slope of its log, so
:math:`g - k \le H`. That gives :math:`E_4 / k^2 \le R(h)`, which rises with
:math:`h` and :math:`Q`.

*To the left* the weight :math:`G^{-2}` turns the shape :math:`k` into :math:`k - 2`.
Let :math:`J_j` be the integral of :math:`q^j`, :math:`q = k - G`, over
:math:`G < g` by that density, :math:`\Delta = g^{k - 2} e^{-g} / \Gamma(k - 2)` and
:math:`q_g = k - g`. In the same way

.. math::

    J_1 = 2 J_0 + \Delta , \qquad J_{j + 1} = j (k J_{j - 1} - J_j) + 2 J_j + \Delta
    q_g^j ,

    J_4 = (3 k^2 + 2 k) J_0 + \Delta \left( 3 k (1 + q_g) - 2 k - q_g^2 + q_g^3 \right) .

The mean is :math:`J_4 / ((k - 1)(k - 2) F_k(g))`. By parts :math:`J_0 = F_{k - 2}(g)
= F_k(g) (1 + H / g + H (k - 1) / g^2)`, with :math:`H` now the reversed hazard, and
:math:`\Delta = (k - 1)(k - 2) F_k(g) H / g^2`. With :math:`0 \le q_g \le H`, and so
:math:`g \ge k (1 - h Q)`, that is :math:`L(h)`.

*Both sides of 0.* The mean over the range is at most the larger of those over its two
parts, and each rises as its part grows. So it is at most the larger of the means over
all :math:`w > 0` and all :math:`w < 0`: the same formulas at :math:`g = k`. The hazard
at 0 is :math:`f(0)` over the integral to the right, which rises with :math:`Q`, as
the density over its value at 0 is :math:`\exp(-(e^{Q w} - 1 - Q w) / Q^2)` and
:math:`(e^x - 1 - x) / x^2` rises. The reversed one is at most :math:`2 b`: the
density at 0 is at most :math:`b` (Lemma 5: :math:`J > 0`), and :math:`G \le k` has a
chance of at least 1/2, as the median of a Gamma law is below its mean.

*An interval* :math:`0 \le w_1 < w_2` with the slopes :math:`m_1 < 0 < m_2`. The mean
rises with :math:`w_2`, and the hazard at :math:`w_1` for the range without an end is at
most :math:`|m_1|`: that is :math:`R(|m_1|)`. Also, the slopes are minus and plus the
densities at the ends over the chance, so :math:`m_1 + m_2` is the mean of
:math:`\lambda`, which is at most 0 here. The density falls, so the width is at most
:math:`1 / m_2`, and :math:`|\lambda|`, whose derivative is :math:`e^{Q w} = 1 + Q
|\lambda|`, is at :math:`w_2` at most :math:`x` with :math:`x \le |m_1 + m_2| + (1 + Q
x) / m_2`. :math:`w_1 < w_2 \le 0` is the same from the other side, with
:math:`e^{Q w} \le 1`. The sign of :math:`m_1 + m_2` tells the two apart.
:math:`\blacksquare`

**Theorem 6.** (The ceiling.) *If the bounds of Lemma 3 on* :math:`|Q| \ge 1/4`,
*down to* :math:`k = 0` *on both sides, and those of Theorem 5 on a cover of*
:math:`|Q| \le 1/4`, *are all at most* :math:`\ell(\text{fit}) + \epsilon`, *then no
parameter values are above the fit by more than* :math:`\epsilon`. *If the fit is
also above both limit laws, and above* :math:`V` *for one-sided rows, there is a best
answer.*

*Proof.* Theorem 4 and Lemma 3 bound every member with :math:`|Q| \ge 1/4`, and Theorem 5
those with :math:`|Q| \le 1/4`, 0 included, as it is an end of two cells. The rest is
Theorems 1 and 3. :math:`\blacksquare`

**Theorem 7.** (There is none.) *Let the best power law that stops at an age,* :math:`F =
e^{r (y - m)}`, *stop at the last failure* :math:`m = y_T`, *let every range that is
not a failure begin before* :math:`m`, *and let it be at least as likely as the other
limit laws. Let* :math:`\lambda_T`, *of the proof, be below 1. There is a* :math:`k_0 > 0`, *given in the proof, such that every member
with* :math:`0 < k < k_0` *is less likely. So if the ceiling over the other members is
below it, there is no best answer.*

*Proof.* Let :math:`n_T` be the failures at :math:`m`. For the ends of the rows take
the slopes that the log-likelihood of the law has, on the scale :math:`v = r (y - m)`:
1 for a failure or a unit found failed before :math:`m`; :math:`-t`,
:math:`t = e^v / (1 - e^v)`, at the beginning :math:`v` of a range that :math:`m` is in;
:math:`-t` and :math:`1 + t` at the ends of an interval before :math:`m`, :math:`v` now
the difference of its ends; and one number :math:`\lambda_T` for the failures at
:math:`m` that makes the sum, by weight, 0. Where no range ends at :math:`m`,
:math:`\lambda_T \le 1` says that :math:`m` is the best place to stop. Where one does,
:math:`\lambda_T` can be above 1, and the theorem says nothing. That :math:`r` is the best rate says that the slopes times
the places add up to :math:`-E`.

For a member :math:`u = \rho y - a` the slopes times :math:`u` add up to
:math:`\rho / r` times that, as the slopes add up to 0. So its log-likelihood is at
most the sum of the highest values of each row's term less its slopes times
:math:`u`, plus :math:`E \log \rho - E \rho / r`, which is highest at
:math:`\rho = r`. For the law itself (:math:`k = 0`) there is equality. Now compare
the rows. For :math:`0 < k \le 1` the density of :math:`u` is at most
:math:`e^{\gamma k + u - e^{u/k}}`, as :math:`-\log \Gamma(1 + k) \le \gamma k`
(Euler's constant), and the chance past 0 is at most :math:`e^{\gamma k} k / e`. So
over its value for the law a row's highest value is higher by at most

- :math:`\gamma k` for a failure or a unit found failed before :math:`m`;
- :math:`\gamma k + k \bar h (\log (k \bar h) - 1)`, :math:`\bar h = 1 - \lambda_T`,
  for one at :math:`m`: the highest value of :math:`\bar h u - e^{u / k}`;
- :math:`\gamma k + (1 + t) k / e` for any other row with a beginning, where
  :math:`k t \le 1` and :math:`k / e \le e^{s}`, :math:`s = t \log t - (1 + t) \log (1
  + t)`. For a beginning :math:`v < 0` the chance is at most :math:`e^{\gamma k} (1 +
  k / e - e^v)`, and the log of that less :math:`-t v` is highest at :math:`s + (1 + t)
  \log (1 + k / e)`. For one past 0 the chance is at most :math:`k / e` and falls at a
  rate of at least :math:`1 / k \ge t`.

With :math:`A = n_T \bar h` and :math:`C` the sum by weight of the :math:`\gamma` and
the :math:`(1 + t) / e`, the member is above the law by at most
:math:`k (A \log (k A / n_T) - A + C)`, which is below 0 for :math:`k < k_0 = (n_T /
A) e^{1 - C / A}` (and within the two conditions). :math:`\blacksquare`

The best rate is known to within a part in :math:`10^7` (the slope in :math:`r`
changes sign there). :math:`A` rises and :math:`C` falls with the rate, and
:math:`d \log k_0 / dA = (C / A - 1) / A`. Where :math:`C > A` the lower end of that
stretch gives the least :math:`k_0`; where :math:`C < A` the difference is far less than
the hundredth that is taken off.

The ExpoWeibull
---------------

:math:`F = (1 - e^{-v})^\mu`, :math:`v = (x / \alpha)^\beta = e^z`. The log density of
:math:`z` is

.. math::

    f(z) = \log \mu + (\mu - 1) l + z - v , \qquad l = \log (1 - e^{-v}) .

Let :math:`\kappa = l' = v / (e^v - 1)` and :math:`c = v - 1 + \kappa`, both above 0.
Then :math:`l'' = -\kappa c`, :math:`f' = (\mu - 1) \kappa + 1 - v` and :math:`V := -f''
= (\mu - 1) \kappa c + v`. As :math:`2 v \le e^v - e^{-v}`, :math:`\kappa c \le v / 2`
and also :math:`\kappa c \le v - c`, so :math:`V \ge (1 + \min(\mu, 1)) v / 2 > 0`:
strictly log-concave. (:math:`\kappa c \le 1 - \kappa` is :math:`v^2 e^v \le (e^v -
1)^2`, that is :math:`\sinh (v / 2) \ge v / 2`, and :math:`1 - \kappa = v - c`.)

**Its limit laws** are the power law that stops at an age, as :math:`\mu \to 0`, and
the Frechet law, :math:`F = \exp(-e^{-w})`, :math:`w = \rho y - a`, as
:math:`\mu \to \infty`. *Proof.* For :math:`\mu \to 0` let :math:`z = u / \mu`. The
density of :math:`u` is :math:`(1 - e^{-v})^{\mu - 1} v e^{-v}`, :math:`v = e^{u /
\mu}`, which tends to :math:`e^u` for :math:`u < 0` and to 0 past it. For
:math:`\mu \to \infty`, with :math:`\lambda = \log \mu` and :math:`w = \lambda (z - \log
\lambda)`, it tends to the Frechet law's by :eq:`eww` below. Fact 2 does the rest, and
members come near each as for the GeneralizedGamma. :math:`\blacksquare`

1. Existence: the ExpoWeibull
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Theorems 1, 2 and 3 with these two laws: *exactly when* some member is as likely as
both, and as :math:`V` for one-sided rows. *Left open in practice:* where the Frechet
law is the best limit and no member is found above it. Members with ever larger
:math:`\mu` are then as near to it as one likes, from above or below, and which of the
two is not proven. So "none" is never said there.

2. How many peaks: the ExpoWeibull
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*More than one, the most not known.* A failure at 1/4, a unit in the interval from 1/2 to
1, five running at 1/2 and five found failed at 1/2 have a peak on either side of
:math:`\mu = 0.5`: the best log-likelihoods at :math:`\mu` = 1/64, 0.2, 0.5, 2.5 and 16
are -7.56496, -7.56384, -7.56536, -7.56358 and -7.56523, bounds by Lemma 2 to the digits
given. Whether two can be equally good is not known.

3. Convergence: the ExpoWeibull
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

False: there can be lower peaks. At a fixed :math:`\mu` it is true, by Lemma 1.

4. The fit in hand: the ExpoWeibull
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Theorem 8.** *Put* :math:`z = u / \mu + \log \mu`, :math:`u = \rho y - a`. *The
log-likelihood is* :math:`N (\mu \log \mu - \mu)` *plus a jointly concave function of*
:math:`(\mu, \rho, a)`, *for every kind of row.*

*Proof.* The log density of :math:`u` is :math:`f(z) - \log \mu`. By Fact 1, as in
Theorem 4, it is enough that its second derivative along every line in
:math:`(\mu, u)` is at most :math:`1 / \mu`. With :math:`\mu' = 1` and :math:`u'' = 0`,
:math:`z'' = -2 z' / \mu + 1 / \mu^2`, and as :math:`f_{\mu \mu} = -1 / \mu^2` and
:math:`f_{\mu z} = \kappa` the second derivative is

.. math::

    2 (\kappa - f' / \mu) z' - V z'^2 + f' / \mu^2 \;\le\; \frac{1}{\mu^2} \left(
    \frac{c^2}{V} + f' \right) ,

as :math:`\kappa - f' / \mu = c / \mu`. So it is to be shown that :math:`c^2 \le V (\mu
- f')`. Let :math:`m = \mu - 1 > -1` and :math:`s = 1 - \kappa = v - c`. The right side
is :math:`(m \kappa c + v)(m s + v)`. At :math:`m = -1` it is :math:`(v - \kappa c) c`,
at least :math:`c^2` as :math:`\kappa c \le s`. Its derivative in :math:`m` rises, and
at :math:`m = -1` is :math:`\kappa c (v - s) + s (v - \kappa c) \ge 0`.
:math:`\blacksquare`

**Theorem 9.** *For* :math:`\mu \ge 1` *the best log-likelihood* :math:`\Lambda(\mu)`
*over* :math:`\rho` *and* :math:`a` *has* :math:`\Lambda'' \le N (1.5 + 0.25 \log \mu) /
\mu^2`: :math:`\Lambda + N (1.75 \log \mu + \frac18 \log^2 \mu)` *is concave.*

*Proof.* Let :math:`p(\mu) = 0.5 + 0.25 \log \mu` and :math:`z_0` the peak of :math:`f`.

*An inequality:* :math:`c^2 / V + p (z - z_0) f' \le 1` *at every* :math:`z`. *Below*
:math:`z_0`, :math:`f' \ge 0`, so the second term is at most 0. And :math:`V = (\mu - 1)
\kappa c + v \ge (v - 1) c + v`, as :math:`(\mu - 1) \kappa \ge v - 1` there, which is at
least :math:`c^2 = (v - 1) c + \kappa c`, as :math:`\kappa c \le v / 2`.
*Above it* let :math:`v_0 = e^{z_0}`, :math:`\alpha = v_0 - 1 = (\mu - 1) \kappa(v_0)`,
:math:`s = v - v_0`, :math:`B = (\mu - 1) \kappa(v)`, :math:`t = p (z - z_0)` and
:math:`g = -f' = v - 1 - B \ge 0`. Then :math:`V = c B + v`, and it is to be shown that

.. math::

    V - c^2 + t g V = v - c \kappa - g c + t g (c B + v) \ge 0 .

It is so where :math:`t B \ge 1`, as :math:`c \kappa \le v / 2`. Elsewhere put in these
bounds, each of which makes the left side no larger:

- :math:`c \le v (v + 1) / (v + 2)` and :math:`\kappa \le 6 / (6 + 3 v + v^2)`, from the
  first terms of :math:`e^v`;
- :math:`t \ge (\alpha + 2) s / (4 \alpha + 4 + 2 s)`, as :math:`\log \mu \ge \alpha` and
  :math:`\log (v / v_0) \ge 2 s / (2 v_0 + s)`.

What is left is a concave quadratic in :math:`B`, not below 0 at the smaller of
:math:`v - 1` and :math:`1 / t`. As :math:`\kappa(v) e^v / (v + 2)` rises, :math:`B \ge
\alpha \frac{v + 2}{\alpha + 3} e^{-s}`, so it is enough to look there, and with any number
:math:`w \le e^{-s}` in the place of :math:`e^{-s}`: :math:`1 - s + s^2 / 2 - s^3 / 6` up
to :math:`s = 1`, then lines just below the tangents at 3/2, 7/4, 5/2 and 7/2, and 0 from
:math:`s = 4` on. Times its denominators that is a polynomial in :math:`\alpha \ge 0` and
:math:`s`. On each of the nine stretches of :math:`s` that 1/4, 1/2, 1, 5/4, 3/2, 2, 3 and
4 make, it is a sum of squares and of products that are not below 0. These sums are
written out, and checked, in ``LargerFamiliesExpoCells.lean``.

*Paths between two members.* Take two shapes :math:`1 \le \mu_1 < \mu_2`, a member at each,
:math:`\hat p = p(\mu_2)` and :math:`\hat z = z_0(\mu_1)`. For an age :math:`y` let
:math:`z(\mu)` run from its place under the first to that under the second along the
solution of

.. math::

    z'' = -\frac{2 z'}{\mu} + \frac{\hat p (z - \hat z)}{\mu^2} ,

that is with :math:`z - \hat z` a sum of two powers of :math:`\mu`, whose exponents are the
roots of :math:`x^2 + x = \hat p`. At each :math:`\mu` between, :math:`z` is linear in
:math:`y` with a rate :math:`A > 0`, so that is a member. With :math:`f_{\mu \mu} = -1 /
\mu^2`, :math:`f_{\mu z} = \kappa` and :math:`\kappa - f' / \mu = c / \mu`, along a path

.. math::

    (\log A + f)'' \le \frac{1}{\mu^2} \left( \hat p + \frac{c^2}{V} + \hat p (z - \hat z)
    f' \right) \le \frac{1 + \hat p + \hat p (\mu_2 - \mu_1) \mu_2}{\mu^2} .

The last step is the inequality above: :math:`(z - z_0) f' \le 0` and :math:`p \le \hat p`;
:math:`0 \le z_0 - \hat z \le \mu_2 - \mu_1`, as :math:`z_0` rises by no more than
:math:`\mu`; and :math:`f' \le \mu`. Write :math:`K / \mu^2` for it. A failure's term plus
:math:`K \log \mu` is therefore concave along the path. So is that of a range: at a shape
between, :math:`z = \hat z + w_1 (z_1 - \hat z) + w_2 (z_2 - \hat z)` with :math:`w_1` and
:math:`w_2` above 0, and after a change of scale of :math:`z_1` and :math:`z_2` this is
Fact 1. So :math:`\Lambda + N K \log \mu` is concave from :math:`\mu_1` to :math:`\mu_2`.
As the two shapes come together :math:`K` tends to :math:`1 + p`. So for every
:math:`\epsilon > 0`, :math:`\Lambda + N (1.75 \log \mu + \frac18 \log^2 \mu) + \epsilon
\log \mu` is concave next to every :math:`\mu \ge 1`, and hence on all of them; let
:math:`\epsilon` fall to 0. :math:`\blacksquare`

The program uses the bound for :math:`\log \mu` up to 156, as the last :math:`L` that it
tries is 150; the theorem holds past that. A test of the package checks the inequality in
cells as well, up to 160 (``test_the_second_bound_holds_in_every_cell``).

So Lemma 3 holds with :math:`C = N (\mu \log \mu - \mu)` on :math:`\mu > 0`, from
:math:`\mu = 0` on, and with :math:`C = -N (1.75 \log \mu + \frac18 \log^2 \mu)`, whose
second derivative is the bound of Theorem 9, on :math:`\mu \ge 1`.

**Theorem 10.** (Beyond a large :math:`\mu`.) *Let* :math:`L \ge 15`, :math:`K = e^{L -
1} / 2` *and* :math:`s_1(w) = L (e^{w / L} - 1)`. *Put*

.. math::

    \log \bar g(w) = -(1 - e^{-L}) e^{-s} - s + \tfrac1L \log(1 + e^w) , \quad s = w \;
    (w \ge 0) , \; s_1(w) \; (w < 0) ,

    \log \bar F(w) = -e^{-s_1(w)} , \qquad \log \bar S(w) = \log \left( 1 - (1 - e^{-w -
    L})^{e^L} \right) \; (0 \text{ for } w \le -L) .

*Every member with* :math:`\mu \ge e^L` *has a log-likelihood of at most the larger of two
numbers. One is* :math:`N e^{-K}` *above the highest value over* :math:`(\rho, a)` *of the
log-likelihood with* :math:`\bar g`, :math:`\bar F` *and* :math:`\bar S` *in place of the
member's density, chance up to* :math:`w` *and chance past it, and the integral of*
:math:`\bar g` *for an interval; that is concave in* :math:`(\rho, a)` *where every failure,
every unit found failed and every beginning of an interval has* :math:`w \ge -L \log L`.
*The other is* :math:`E \log \rho_0 - \nu (K - 1)`, *with* :math:`\nu` *the least weight of a
row and* :math:`\rho_0 = 15 (K + 3) / (14 d)`, *provided that* :math:`E \le \nu (K + 3)`.

*Proof.* The member's own law. Let :math:`\lambda = \log \mu \ge L`, :math:`w =
\lambda (z - \log \lambda)` and :math:`s = v - \lambda = \lambda (e^{w / \lambda} - 1)`.
The density of :math:`w` and its chances are

.. math::
    :label: eww

    g(w) = \left( 1 - \frac{e^{-s}}{\mu} \right)^{\mu - 1} e^{-s + w / \lambda} , \qquad
    F(w) = \left( 1 - \frac{e^{-s}}{\mu} \right)^{\mu} .

:math:`s` falls to :math:`w` as :math:`\lambda` grows, so :math:`w \le s \le s_1(w)`,
all of one sign.

*The bounds.* :math:`\chi(s) = (\mu - 1) \log (1 - e^{-s} / \mu) - s` has the derivative
:math:`(\mu - 1) e^{-s} / (\mu - e^{-s}) - 1`, which is above 0 for :math:`s < 0` and
below 0 for :math:`s > 0`. So :math:`\chi(s) \le \chi(s_1(w))` for :math:`w < 0` and
:math:`\chi(s) \le \chi(w)` for :math:`w \ge 0`. After that :math:`(1 - x)^{\mu - 1} \le
e^{-(\mu - 1) x}`, :math:`(\mu - 1) / \mu \ge 1 - e^{-L}`, and :math:`e^{w / \lambda} \le
(1 + e^w)^{1 / L}`: :math:`g \le \bar g`. :math:`F \le \exp(-e^{-s}) \le \bar F`. And
:math:`F \ge (1 - e^{-w} / \mu)^\mu` for :math:`w > -L`, which rises with :math:`\mu`:
:math:`1 - F \le \bar S`.

*They are log-concave.* :math:`\bar S` is the chance that the largest of :math:`e^L`
exponential variables is past :math:`w + L` (with a power that need not be whole), whose
density :math:`e^L (1 - e^{-x})^{e^L - 1} e^{-x}` is log-concave: so for every
:math:`w`. Let :math:`\delta = s_1' = e^{w / L}`, so :math:`s_1'' = \delta / L`.
:math:`(\log \bar F)'' = e^{-s_1} \delta (1 / L - \delta) \le 0` where
:math:`\delta \ge 1 / L`, that is :math:`w \ge -L \log L`. With :math:`q = 1 - e^{-L}` and
:math:`\pi = e^w / (1 + e^w)`, for :math:`w < 0`

.. math::

    (\log \bar g)'' = -q e^{-s_1} \delta (\delta - 1 / L) - \delta / L + \pi (1 - \pi) / L
    \le 0

there, as :math:`\pi (1 - \pi) \le e^w \le \delta`. For :math:`w > 0` it is :math:`-q
e^{-w} + \pi (1 - \pi) / L < 0`, as :math:`\pi (1 - \pi) \le e^{-w}`. At 0 the slope does
not jump. Cut off below :math:`-L \log L`, :math:`\bar g` stays log-concave, and Fact 1
gives the intervals.

*Two bounds from the member's own concavity.* For :math:`w \ge 0`, :math:`\log g \le -s +
w / \lambda \le -\frac{14}{15} w` and :math:`1 - F \le e^{-s} \le e^{-w}` (Bernoulli's
inequality). For :math:`w \le 0`, :math:`\log g \le 0`; and at :math:`w = -2`, :math:`s
\le s_1(-2) < -1.86`, so the slope of :math:`\log g` is at least :math:`((1 - e^{-L})
e^{1.86} - 1) e^{-2 / 15} > 1`. As :math:`\log g` is concave, it is at most :math:`w + 2`
for :math:`w \le -2`, and so for :math:`w \le 0`. And :math:`\log F` is concave, at 0 it
is :math:`\mu \log (1 - 1 / \mu) \le -1` with the slope :math:`1 / (1 - 1 / \mu) \ge 1`:
:math:`\log F \le w - 1` for :math:`w \le 0`. (:math:`\log g \le 0` everywhere:
:math:`\chi \le \chi(0) = (\mu - 1) \log (1 - 1 / \mu) \le -1 + 1/\mu` and
:math:`w / \lambda \le 0` for :math:`w \le 0`; and for :math:`w \ge 0` it is above.)

So no row adds more than 0 beside :math:`E \log \rho`, and a row whose range ends at
:math:`w < 0`, or begins at :math:`w > 0`, adds at most
:math:`n_i \min(0, 2 - \frac{14}{15} |w|)`, which is at most :math:`\nu` times the same.
Take the row with the earliest end and the one with the latest beginning. In :math:`w`
the second is :math:`\rho d` past the first, so the parts of the two that count add up
to at least :math:`\rho d`, and

.. math::
    :label: ewspread

    \ell \le E \log \rho + 4 \nu - \tfrac{14}{15} \nu \rho d .

*Members with a costly row.* Say that a failure or a unit found failed is costly if its
:math:`w` is below :math:`-L \log L`, and an interval if the integral of :math:`\bar g`,
cut off there, over it is below :math:`e^{-K}`. At :math:`w = -L \log L`, :math:`s_1 =
1 - L`. So below it :math:`F \le e^{-2 K}`, and :math:`\log g \le -(1 - e^{-L}) e^{L - 1}
+ L \le -K`; the chance of an interval is at most the integral of the cut-off
:math:`\bar g` plus :math:`e^{-2 K}`. A costly row therefore adds at most :math:`-n_i
(K - 1)`, and :math:`\ell \le E \log \rho - \nu (K - 1)`. For :math:`\rho \le \rho_0` that
is at most the second number. For :math:`\rho \ge \rho_0`
:eq:`ewspread` holds, which at :math:`\rho_0` is that number, and falls from there on,
as :math:`E \le \frac{14}{15} \nu d \rho_0`.

*The others.* Their failures, units found failed and running units are below the
functions of the theorem. For an interval with the integral :math:`I \ge e^{-K}`,
:math:`\log (I + e^{-2 K}) \le \log I + e^{-K}`. :math:`\blacksquare`

The highest value is bounded by Lemma 2, whose three points have to lie where the
functions are concave. As :math:`L` grows it tends to the best Frechet law's value.

**Theorem 11.** (The ceiling.) *If the bounds of Lemma 3 with Theorem 8 or Theorem 9 on*
:math:`0 < \mu \le e^L`, *and that of Theorem 10 past it, are at most*
:math:`\ell(\text{fit}) + \epsilon`, *no parameter values are above the fit by more
than* :math:`\epsilon`; *and if the fit is above both limit laws, and* :math:`V` *for
one-sided rows, there is a best answer.*

*Proof.* Every :math:`\mu` is in one of the two regions. In the first Lemma 3 holds with
:math:`C = N (\mu \log \mu - \mu)` by Theorem 8, down to :math:`\mu = 0`, and for
:math:`\mu \ge 1` with the other :math:`C` by Theorem 9. The rest is Theorems 1 and 3.
:math:`\blacksquare`

It needs the fit to be above the Frechet law: close to it no :math:`L` is large enough,
and the answer is "not proven".

**Theorem 12.** (There is none.) *Theorem 7 holds for the ExpoWeibull, with the same condition*
:math:`\lambda_T < 1`, *with* :math:`\mu` *in
the place of* :math:`k`, *with* 0 *in the place of* :math:`\gamma`,
:math:`2 / \sqrt e` *in that of* :math:`1 / e`, *and* :math:`e^{-e^{u / k} / 2}` *in that of*
:math:`e^{-e^{u / k}}`: *so* :math:`k_0 = \frac{n_T}{2 A} e^{1 - C / A}`, *with*
:math:`2 k t \le 1`.

*Proof.* With :math:`u = \mu z` the density is :math:`(1 - e^{-v})^{\mu - 1} v e^{-v}`,
:math:`v = e^{u / \mu}`. For :math:`\mu \le 1`, as :math:`1 - e^{-v} \ge v e^{-v / 2}`
(:math:`2 \sinh (v / 2) \ge v`), it is at most :math:`v^\mu e^{-(1 + \mu) v / 2} \le e^{u
- e^{u / \mu} / 2}`. Its integral past 0 is at most :math:`\mu \int_1^\infty v^{\mu - 1}
e^{-v / 2} dv \le 2 \mu / \sqrt e`. The rest of the proof is the same, with the highest
value of :math:`\bar h u - e^{u / \mu} / 2`, :math:`\mu \bar h (\log (2 \mu \bar h) -
1)`. :math:`\blacksquare`

The GeneralizedF
----------------

On the log age a member is :math:`z = \log (G_1 / G_2)`, placed and spread, with Gamma
variables of the shapes :math:`s_1` and :math:`s_2`: a log density of :math:`s_1 z - (s_1
+ s_2) \log (1 + e^z) - \log B(s_1, s_2)`, strictly concave.

**Its limit laws** are every GeneralizedGamma (:math:`s_2 \to \infty` for :math:`Q > 0`,
:math:`s_1 \to \infty` for :math:`Q < 0`, both for the Normal) with that family's own
limit laws, and the laws with two exponential tails, :math:`y = m - X_1 / r_1 + X_2 /
r_2` with exponential variables :math:`X_1` and :math:`X_2` (both shapes to 0).
*Proof.* If one shape has a positive limit and the other runs off, :math:`\log G_2 -
\log s_2 \to 0`, and the law tends to that of :math:`\log G_1`. If one tends to 0 and the
other does not, :math:`s_1 \log G_1` tends to minus an exponential variable and the
other part, times :math:`s_1`, to 0. If both tend to 0, both parts do so. Fact 2 does
the rest. Members come near each as before; at a corner of the two-tailed law, or at
an end, the place is moved by the square root of the spread. :math:`\blacksquare`

1. Existence: the GeneralizedF
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Theorems 1, 2 and 3 with these laws. In the code "there is one" is shown where the fit is
above every GeneralizedGamma (Theorem 6, whose ceiling takes in that family's limit
laws) and above every law with two tails (Theorem 13). "There is none" is shown only by
Theorems 2 and 3.

**Theorem 13.** *Let* :math:`p = s_1 / (s_1 + s_2)`, :math:`s = s_1 + s_2`. *With*
:math:`p` *held, the log-likelihood in* :math:`u = s z = \rho y - a` *is* :math:`N C(s)`
*plus a jointly concave function of* :math:`(s, \rho, a)`, *with* :math:`C = -\log B(s_1,
s_2) - \log s` *convex. As* :math:`s \to 0` *it tends to that of the laws with two tails,
whose best* :math:`T(p)` *at* :math:`p` *has:* :math:`T - N \log p` *never rises, and*
:math:`T - N \log (1 - p)` *never falls.*

*Proof.* The log density of :math:`u` is :math:`C(s) + p u - s \log (1 + e^{u / s})`, a
perspective again, so the first claim is as Theorem 4. :math:`s^2 C'' = G(s) - G(s_1) -
G(s_2)`, :math:`G(x) = x^2 \psi'(x + 1)`. With :math:`q = 1 / x`

.. math::

    \frac{G(x)}{x} = x \int_0^\infty \frac{\tau e^{-(x + 1) \tau}}{1 - e^{-\tau}} d\tau =
    \int_0^\infty y e^{-y} \, \frac{q}{e^{q y} - 1} \, dy ,

and :math:`q / (e^{q y} - 1)` falls with :math:`q`. So :math:`G(x) / x` rises, and
:math:`G(s) = (s_1 + s_2) G(s) / s \ge G(s_1) + G(s_2)`.

On the scale on which its tails are :math:`e^{p z}` and :math:`e^{-(1 - p) z}`, the
two-tailed law has the density :math:`p (1 - p)` at its peak, :math:`z = 0`. Its log is
concave with a corner there. At the best place and spread 0 is among the slopes: every
row has a mean slope, where a failure at the corner may take any value from
:math:`-(1 - p)` to :math:`p`, such that they add up to 0 in both directions. For the
spread that says :math:`p A + (1 - p) A' = 1`, with :math:`A` and :math:`A'` the means,
over the units and each one's range, of :math:`\max(-z, 0)` and :math:`\max(z, 0)`; a
row at the corner has :math:`z = 0` and adds nothing. The slope of the log-likelihood in
:math:`p` at a held place and spread is :math:`N (1 / p - 1 / (1 - p) - A + A')`. It is
highest at :math:`A = 0`, where it is :math:`N / p`, and least at :math:`A' = 0`, where it
is :math:`-N / (1 - p)`. The one-sided slopes of :math:`T` are the highest and the least
of these over the best places and spreads at :math:`p`, all of which obey the identity.
:math:`\blacksquare`

So from two values of :math:`s` Lemma 3 bounds :math:`T(p)`. Between two :math:`p` the
lower of the two bounds of Theorem 13 is highest where they cross, and past the last on
either side :math:`T` is at most its bound there less :math:`N` times the log of what is
left.

2. How many peaks, 3. Convergence, 4. The fit in hand: the GeneralizedF
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*How many peaks:* not known. For ages even about a middle, on the log scale, a best answer
with :math:`s_1 \ne s_2` has a twin. *Convergence:* not proven; at fixed shapes it is
true, by Lemma 1. *The fit in hand: not proven.* What is missing is a ceiling next to the
GeneralizedGammas (one shape running off). Their tails are the lighter there, so no
multiple of a GeneralizedGamma's density is above the members near it, as in Theorem 10;
and no change of coordinates holds the slopes of both tails still, as in Theorem 4.

The Beta4
---------

The density of the age is that of :math:`a + (b - a) X`, :math:`X` a Beta variable of
shapes :math:`\alpha` and :math:`\beta`, with all four numbers free. Ranges are of the age
itself here.

1. Existence: the Beta4
~~~~~~~~~~~~~~~~~~~~~~~

**Theorem 14.** *The likelihood has no upper limit if and only if some failure is at a known
age and either no row's range ends before the first such age* :math:`x_1`, *or none
begins after the last.*

*Proof that it has none.* In the first case let :math:`n_1` be the failures at
:math:`x_1` and :math:`m` the other rows whose range ends there. Take :math:`0 <
\alpha < \min(1, n_1 / (n_1 + m))`, :math:`\beta = 1`, :math:`b` past every age and :math:`a = x_1 -
\delta`. As :math:`\delta \to 0` each of the :math:`n_1` adds :math:`(\alpha - 1) \log
\delta` and a number that stays bounded, each of the :math:`m` adds :math:`\alpha \log
\delta` and such a number, and every other row tends to a finite one, as its range holds
ages between :math:`x_1` and :math:`b`. The sum is :math:`((\alpha - 1) n_1 + \alpha m)
\log \delta` and a bounded number, which grows without end. The second case is the
mirror image.

*Proof that it has one otherwise.* If no failure is at a known age every row adds at most
0. Else some row's range ends at an age :math:`e < x_1`, and some row's begins at an age
:math:`g` past the last failure. Their chances are above 0 only if :math:`a < e` and
:math:`b > g`. So every failure is further than some :math:`\eta > 0`, read from the data,
from both ends of the support. Consider the density at a failure :math:`x`.

- Both shapes below 1: the density is convex, so its value at :math:`x` is at most its
  mean over :math:`[x - \eta, x + \eta]`, at most :math:`1 / (2 \eta)`.
- :math:`\alpha \le 1 \le \beta`: it falls all the way, so it is at most its mean over
  :math:`[x - \eta, x]`, at most :math:`1 / \eta`. :math:`\beta \le 1 \le \alpha` is the
  mirror image.
- Both at least 1: it is log-concave. Let :math:`M` be its highest value. By Fact 3 one of
  the two rows above adds at most its weight times :math:`\log 2 - (g - e) M / 4` once
  :math:`M > 4 / (g - e)`, and the failures at most :math:`E \log M`. The sum has an
  upper limit over :math:`M`. :math:`\blacksquare`

So with a failure at a known age there is *no best answer*, but for data that also have a
unit known to have failed before the first such age and one known to have lasted past
the last. For those, and with no failure at a known age, whether the upper limit is
reached is *not proven*.

2. How many peaks, 3. Convergence, 4. The fit in hand: the Beta4
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*How many peaks:* not known. *Convergence:* false where the likelihood has no upper limit.
*The fit in hand:* there, a fit whose ends are away from the data is at a peak of its own
and is never the highest point, as there is none. At best it is the highest of a part of
the family. SurPyval calls it a local maximum.

What the code assumes
---------------------

The theorems are of exact numbers. The code bounds the rounding of each value, slope and
known function, and adds it to the side that makes a claim harder. Those bounds rest on
*one thing that is measured and not proven*: the relative error of the log of a chance.
It is taken as :math:`4 \cdot 10^{-13}` for the GeneralizedGamma, :math:`10^{-13}` for the
ExpoWeibull, :math:`10^{-12}` for the functions of Theorem 10 and :math:`10^{-11}` for
the GeneralizedF, each a few times the largest error found against arithmetic with many
more digits. The chance of an interval is the difference of two such chances, with their
errors, or, where the interval is narrow on the scale of the density, an integral by 24
nodes, whose error is measured too. A fit said to be proven rests on these numbers.

What is not proven here
-----------------------

- Truncation, offsets, limited failure populations, zero inflation, a known hazard ratio
  and parameters held at a value.
- The most peaks that any of the four can have.
- *GeneralizedGamma and ExpoWeibull:* whether there is a best answer where the best
  limit law stops between two ages or at the end of a range and no member is found above
  it; and near a tie with a limit law.
- *ExpoWeibull:* the same where the Frechet law is the best limit.
- *GeneralizedF:* that a fit is the highest, and "none" beyond Theorems 2 and 3.
- *Beta4:* whether an upper limit is reached.
- The relative errors of the last section.
