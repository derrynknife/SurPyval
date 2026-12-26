:orphan:

Recurrent Events: Systems That Differ
=====================================

This page proves when the recurrent-event models with a frailty, and
``pooled_rate``, have a best answer, how many peaks their likelihoods can have,
when a climb reaches the best, and what the package shows of the fit in hand.
The last section lists what is not proven.

The likelihood
--------------

There are :math:`G` clusters. Cluster :math:`g` had :math:`n_g` events, and
:math:`n = \sum n_g \ge 1`. Its intensities are multiplied by an unseen factor
:math:`u > 0`, drawn anew for each cluster from a law with the parameter
:math:`\theta \ge 0`; at :math:`\theta = 0`, :math:`u = 1`.

- *Gamma*: mean 1 and variance :math:`\theta`.
- *Log-normal*: :math:`\log u` is Normal, mean 0 and variance :math:`\theta`.
- *Inverse Gaussian*: mean 1 and variance :math:`\theta`.

Write :math:`v` for the log of the age (``CrowAMSAA``, ``Duane``) or the age
(``CoxLewis``). An item with covariates :math:`z` has, per unit of :math:`v`, the
intensity :math:`u \, e^{w \cdot \phi}`, where :math:`w = (1, v, z)` and
:math:`\phi = (a, b, \gamma)`. For a power law :math:`b > 0` is its shape. The
parameters of each model are one-to-one with :math:`\phi` and smooth both ways.
An item is watched over finitely many windows of :math:`v`; a window that starts
at age 0 has the lower end :math:`-\infty` for a power law. No event is at the
lower end of its window. With

.. math::

    A_g(\phi) = \int_{\text{watched in } g} e^{w \cdot \phi} \, dv , \qquad
    S = \sum_{\text{events}} w , \qquad
    \psi(n, A, \theta) = \log E \left[ u^n e^{-u A} \right] ,

the log-likelihood is, but for a constant,

.. math::

    L(\phi, \theta) = S \cdot \phi + \sum_g \psi(n_g, A_g(\phi), \theta) .

(An item is not in the data because of its events, so late entry adds no term.)
Two points :math:`\phi` that give the same intensity everywhere watched are the
same point: a covariate that is a combination of the others has been left out.

**Lemma 1.** :math:`\log A_g` *is convex in* :math:`\phi`.

*Proof.* Hölder's inequality:
:math:`\int e^{w \cdot (\lambda \phi + (1 - \lambda) \phi')} \le
(\int e^{w \cdot \phi})^{\lambda} (\int e^{w \cdot \phi'})^{1 - \lambda}`.
:math:`\blacksquare`

**Lemma 2.** *At a given* :math:`\theta`, :math:`\psi(n, e^l, \theta)` *is
concave in* :math:`l` *and strictly falls as* :math:`l` *rises. So*
:math:`L(\cdot, \theta)` *is concave.*

*Proof.* It falls because :math:`e^{-u A}` does for every :math:`u > 0`. For
concavity write :math:`w = \log u`. The density of :math:`w` is, but for a
constant, :math:`\exp(w / \theta - e^w / \theta)`,
:math:`\exp(-w^2 / 2 \theta)` or
:math:`\exp(-w / 2 - (\cosh w - 1) / \theta)`: the exponential of a concave
function. So :math:`E[u^n e^{-u A}]` is the integral over :math:`w` of the
exponential of a function concave in :math:`(w, l)` together, as
:math:`e^{w + l}` is convex. By Prekopa's theorem (1973) its logarithm is concave
in :math:`l`. A concave function that falls, of a convex function, is concave,
and :math:`S \cdot \phi` is linear. :math:`\blacksquare`

**Lemma 3.** *For* :math:`m \ge 0` *let* :math:`J(n, m, \theta)` *be the
supremum of* :math:`\psi(n, e^l, \theta) + m l` *over* :math:`l`. *Then, with*
:math:`0 \log 0 = 0`,

.. math::

    J(n, m, \theta) \le m \log m - m + \log E[u^{n - m}] .

*Proof.* :math:`e^{m l} E[u^n e^{-u e^l}] = E[u^{n - m} (u e^l)^m e^{-u e^l}]`,
and :math:`x^m e^{-x} \le m^m e^{-m}` for :math:`x > 0`. :math:`\blacksquare`

The moments :math:`E[u^r]` are finite and continuous in :math:`\theta` on
:math:`[0, \Theta]` for every :math:`r` (log-normal, inverse Gaussian), or for
:math:`r > -1 / \Theta` (gamma). So there is a :math:`c > 0` with
:math:`J(n_g, m, \theta)` bounded over :math:`0 \le m \le n_g + c` and
:math:`\theta \le \Theta`.

What the data need
------------------

A *direction* is a :math:`d = (d_a, d_b, d_\gamma) \ne 0` with
:math:`w \cdot d = 0` at every event and :math:`w \cdot d \le 0` everywhere
watched (so :math:`d_b \ge 0` if something is watched from
:math:`v = -\infty`). There is one where a covariate separates the events from
time watched without one, such as a group without an event, or where every event
is at the end of all that was watched with its covariates.

**Theorem 1.** *If there is a direction there is no best answer, whatever the
law of the frailty.*

*Proof.* Go from :math:`(\phi, \theta)` to :math:`(\phi + d, \theta)`.
:math:`S \cdot \phi` stays, as each event's term does. No :math:`A_g` rises, and
one falls, or :math:`w \cdot d` would be 0 everywhere watched and the two the
same point. By Lemma 2 :math:`L` rises. (:math:`b` stays above 0: if nothing is
watched from :math:`-\infty` and :math:`d_b < 0`, take a small multiple of
:math:`d`.) :math:`\blacksquare`

**Lemma 4** (no way out at a bounded variance). *Let there be no direction, and
let* :math:`|\phi_k| \to \infty` *with* :math:`0 \le \theta_k \le \Theta`.
*Then* :math:`L(\phi_k, \theta_k) \to -\infty`.

*Proof.* It is enough to show it for a part of any part of the sequence. Take one
on which :math:`\phi_k / |\phi_k| \to d`. Let :math:`s_g` be the supremum of
:math:`w \cdot d` over what was watched in :math:`g`. It is finite: for a window
from :math:`-\infty`, :math:`b_k > 0` and so :math:`d_b \ge 0`. For any
:math:`\varepsilon > 0` the part of it with
:math:`w \cdot d > s_g - \varepsilon` contains a bounded stretch of some length,
on which :math:`w \cdot \phi_k \ge |\phi_k| (s_g - 2 \varepsilon)` from some
:math:`k` on. So :math:`\log A_g(\phi_k) \ge |\phi_k| (s_g - 2 \varepsilon) - C`.

By Lemma 3, :math:`L \le C + S \cdot \phi - \sum m_g \log A_g` for any
:math:`m_g` between 0 and :math:`n_g + c`. Take :math:`m_g = n_g + c` where
:math:`s_g > 0` and :math:`m_g = 0` elsewhere. Then

.. math::

    L(\phi_k, \theta_k) \le C + |\phi_k| \Big( \sum_g \Big[
    \sum_{e \in g} w_e \cdot d - m_g s_g \Big] + C \varepsilon \Big) .

Each event has :math:`w_e \cdot d \le s_g`. So a bracket is at most
:math:`-c \, s_g < 0` where :math:`s_g > 0`, and at most
:math:`n_g s_g \le 0` elsewhere. If all are 0 then no :math:`s_g` is above 0 and
every event has :math:`w_e \cdot d = 0`: a direction. So the sum is below 0, and
a small :math:`\varepsilon` leaves it there. :math:`\blacksquare`

**Lemma 5** (a rate for each cluster). *Suppose that some event is before the end
of its window. Then*

.. math::

    M = \sup_\phi \Big[ S \cdot \phi - \sum_{n_g > 0} n_g \log A_g(\phi) \Big]
    < \infty .

*Proof.* The bracket is the sum over the events :math:`e` of
:math:`w_e \cdot \phi - \log A_g`. Let :math:`e` be at :math:`v_e` in the window
from :math:`p_e` to :math:`q_e`. As :math:`A_g` is at least the integral over
that window, its term is at most
:math:`-\log \int_{p_e}^{q_e} e^{b (v - v_e)} dv`, whatever :math:`a` and
:math:`\gamma` are.

- :math:`b < 0`. The integral is at least that over the part before
  :math:`v_e`, so at least :math:`v_e - p_e > 0` (or infinite).
- :math:`b \ge 0`, :math:`v_e < q_e`. It is at least
  :math:`\int_{v_e}^{q_e} e^{b (v - v_e)} dv`, which is at least
  :math:`q_e - v_e`, and grows with :math:`b` as
  :math:`e^{b (q_e - v_e)} / b`.
- :math:`b \ge 0`, :math:`v_e = q_e`. It is
  :math:`(1 - e^{-b (q_e - p_e)}) / b`, so the term is at most
  :math:`\log^+ b + C`.

So every term is bounded for bounded :math:`b` and for :math:`b < 0`. As
:math:`b \to \infty` the terms of the last kind grow by at most
:math:`n \log b`, and the one event of the second kind takes off
:math:`b (q_e - v_e) - \log b`. A line beats a logarithm.
:math:`\blacksquare`

**Theorem 2** (enough, gamma and log-normal). *Let there be no direction, and let
some event be before the end of its window. For a power law, let something be
watched from age 0. Then there is a best answer, with a finite variance.*

*Proof.* *Large* :math:`\theta`. For the log-normal the density of :math:`w` is
at most :math:`(2 \pi \theta)^{-1/2}`, and
:math:`\int e^{n w - A e^w} dw = \Gamma(n) A^{-n}`. So for :math:`n \ge 1`

.. math::

    \psi(n, A, \theta) \le \log \Gamma(n) - n \log A
    - \tfrac12 \log(2 \pi \theta) .

For the gamma, :math:`\psi(n, A, \theta) \le J(n, n, \theta) - n \log A`, and by
Lemma 6 below :math:`J(n, n, \theta) = \sum_{k < n} \log(1 + k \theta) + n \log n
- (n + 1 / \theta) \log(1 + n \theta)`, which is :math:`-\log \theta + O(1)`.
For :math:`n = 0`, :math:`\psi \le 0`. So
:math:`L(\phi, \theta) \le M + h(\theta)` with
:math:`h(\theta) \to -\infty`, as some :math:`n_g \ge 1`. By Lemma 5 there is a
:math:`\Theta` past which :math:`L` is below its value at some fixed point.

*Bounded* :math:`\theta`. By Lemma 4 the points with :math:`\theta \le \Theta`
that are as good as that point are bounded. :math:`L` is continuous there, also
as :math:`\theta \to 0`. For a power law, as :math:`b \to 0` with :math:`\phi`
bounded, the :math:`A_g` of a window from :math:`-\infty` tends to infinity,
:math:`\psi` to :math:`-\infty`, and no other term grows. So these points are
also closed, and :math:`L` has a highest value on them. :math:`\blacksquare`

**Theorem 3** (needed, gamma and log-normal). *If every event is at the last*
:math:`v` *that was watched in its own cluster, and some cluster has two events
or more, then* :math:`L` *has no upper bound.*

*Proof.* Let :math:`v_g` be the last :math:`v` of cluster :math:`g`,
:math:`v_0` the least of them, :math:`x_g = v_g - v_0 \ge 0`, and :math:`I_g`
its number of windows. Take :math:`b \ge 1`, :math:`\gamma = 0` and
:math:`a = -b v_0`. Then :math:`A_g \le I_g e^{b x_g} / b`, and the events of
:math:`g` add :math:`n_g b x_g`.

*Gamma*, :math:`\theta = b`. By Lemma 6,
:math:`\psi = \sum_{k < n} \log(1 + k \theta) - (n + 1/\theta) \log(1 + \theta
A)`. As :math:`\log(1 + I e^{b x}) \le \log(1 + I) + b x`, the cluster adds at
least

.. math::

    \sum_{k < n_g} \log(1 + k b) - x_g - (n_g + 1) \log(1 + I_g) .

This is bounded below for :math:`n_g = 0`, and at least
:math:`(n_g - 1) \log b - C` for :math:`n_g \ge 1`.

*Log-normal*, :math:`\theta = b^2`. Let :math:`l = \log I_g + b x_g - \log b`,
so that :math:`\log A_g \le l`. For :math:`n_g \ge 1` keep only
:math:`-l - 1 \le w \le -l` of the integral: there :math:`e^{n w - A e^w} \ge
e^{-n (l + 1) - 1}`, and the density is at least
:math:`(2 \pi)^{-1/2} b^{-1} e^{-(|l| + 1)^2 / 2 b^2}`, whose exponent is
bounded. So the cluster adds at least :math:`n b x - n l - \log b - C
= (n - 1) \log b - C'`. For :math:`n_g = 0`, :math:`E e^{-u A} \ge e^{-1}
P(w \le -l)`, and :math:`l / b` is bounded, so it is bounded below.

The sum grows as :math:`\sum_{n_g \ge 1} (n_g - 1) \log b`.
:math:`\blacksquare`

What is left, without a direction, are the data where every event is at the end of
its window, and Theorem 3 does not apply. They are open.

**Theorem 4** (inverse Gaussian, exact). *Let something be watched from age 0 if
the process is a power law. There is a best answer if and only if there is no
direction.*

*Proof.* Theorem 1 is one half. For the other let :math:`\kappa = 1 / \theta`
and take the scale of :math:`u` into the level: :math:`u = \kappa s` and
:math:`\tilde a = a + \log \kappa`. The density of :math:`s` is
:math:`(2 \pi)^{-1/2} s^{-3/2} \exp(\kappa - \kappa^2 s / 2 - 1 / 2 s)`, so with
:math:`\tilde A_g = A_g(\tilde \phi) = \kappa A_g(\phi)`

.. math::

    L = S \cdot \tilde \phi + G \kappa + \sum_g \Lambda_{n_g} \left(
    \tilde A_g + \kappa^2 / 2 \right) , \qquad
    \Lambda_n(q) = \log \int_0^\infty \frac{s^{n - 3/2}}{\sqrt{2 \pi}}
    e^{-q s - 1 / 2 s} ds .

:math:`\Lambda_n` falls, and is smooth for :math:`q > 0`. As :math:`q \to 0` it
is bounded for :math:`n = 0`, and :math:`-(n - \frac12) \log q + O(1)` for
:math:`n \ge 1`; as :math:`q \to \infty` it falls as :math:`-\sqrt{2 q}`. So
:math:`\Lambda_n(q) + m \log q` is bounded above for every
:math:`m \ge n - \frac12` if :math:`n \ge 1`, and every :math:`m \ge 0` if
:math:`n = 0`. The proof of Lemma 4 then holds for
:math:`0 \le \kappa \le \kappa_0`, with :math:`m_g = n_g + 1` where
:math:`s_g > 0`, and elsewhere :math:`m_g = n_g - \frac12`, or 0 for
:math:`n_g = 0`: such a bracket is at most :math:`\frac12 s_g`. It is 0 only
where :math:`s_g = 0` and the events have :math:`w_e \cdot d = 0`. (The lower
bound of :math:`\log(\tilde A_g + \kappa^2 / 2)` by :math:`\log \tilde A_g` is
the one needed, as :math:`m_g \ge 0`.)

So with :math:`\kappa = 0` allowed, and Lemma 4 itself for
:math:`\theta \le 1 / \kappa_0`, the points as good as a given one are closed and
bounded (:math:`b \to 0` is left out as in Theorem 2), and :math:`L` has a
highest value. It is not at :math:`\kappa = 0`: from
such a point, with :math:`\tilde \phi` held, :math:`L` changes by
:math:`G \kappa + O(\kappa^2) > 0`. (Each :math:`\tilde A_g > 0`, where
:math:`\Lambda` is smooth.) :math:`\blacksquare`

**Theorem 5** (a power law, everything watched late). *Let nothing be watched
from age 0, and let the other hypotheses of Theorem 2 or 4 hold. Then* :math:`L`
*is defined and continuous for every real* :math:`b`, *and has a highest value
on* :math:`b \ge 0`. *Let* :math:`E` *be its supremum on* :math:`b = 0`. *There is
no best answer (with* :math:`b > 0`) *if at every* :math:`\theta` *either*
:math:`L < E` *for all* :math:`b \ge 0`, *or some point with* :math:`b < 0` *is
higher than every point with* :math:`b \ge 0`.

*Proof.* Every window is bounded, so the integrals exist for every :math:`b`, and
the proofs of Theorems 2 and 4 hold with :math:`b \ge 0` closed. Suppose that
:math:`(\phi^*, \theta^*)` is best among those with :math:`b > 0`. Points near
the line :math:`b = 0` are as near to :math:`E` as we like, so
:math:`L^* \ge E`, and the first case does not hold at :math:`\theta^*`. In the
second, let :math:`f(b)` be the highest of :math:`L(\cdot, \theta^*)` at a given
:math:`b`: a concave function (Lemma 2). There is a :math:`b' < 0` with
:math:`f(b') > f(b)` for every :math:`b \ge 0`. So :math:`f` falls somewhere
between :math:`b'` and 0, and, being concave, falls strictly from 0 on. Then
:math:`f(b^* / 2) > f(b^*)`, and :math:`(\phi^*, \theta^*)` was not best.
:math:`\blacksquare`

There is a best answer in the other case that the package tells: where the
supremum over :math:`b \le 0` is below the value at some point with
:math:`b > 0`.

How many peaks
--------------

**Theorem 6.** *At a given* :math:`\theta` *there is one best* :math:`\phi`,
*where there is no direction, and no other point where the slope in*
:math:`\phi` *is 0.*

*Proof.* There is one by Lemma 4 (with :math:`\theta` held; for a power law
with something watched from age 0, or on :math:`b \ge 0`). It is enough that the
second derivative of :math:`L` is below 0 along every :math:`x \ne 0`. With
:math:`l_g = \log A_g`, :math:`m_g = -\partial \psi / \partial l_g > 0` and
:math:`V_g = -\partial^2 \psi / \partial l_g^2`, minus that derivative is

.. math::

    \sum_g \left[ m_g v_g(x) + V_g e_g(x)^2 \right] ,

with :math:`e_g` and :math:`v_g` the mean and the variance of :math:`w \cdot x`
over what was watched in :math:`g`, by the weight :math:`e^{w \cdot \phi}`.
:math:`V_g > 0`: at :math:`\theta = 0` it is :math:`A_g`; for the gamma see Lemma
8; and for the others :math:`V = E x - \operatorname{Var} x` for
:math:`x = u A` given the data, whose :math:`w` has the density :math:`e^{-H}`
with :math:`H'' = x + c''(w) / \theta`, :math:`c'' \ge 1`, so that the
inequality of Brascamp and Lieb (1976) gives :math:`\operatorname{Var} x \le
E[x^2 / H''] < E x`. So the sum is 0 only if :math:`w \cdot x = 0` everywhere
watched, and then :math:`x = 0`. :math:`\blacksquare`

Over :math:`\theta` as well there can be more than one.

**Theorem 7.** *The gamma likelihood of* ``CrowAMSAA``, ``Duane``, ``CoxLewis``,
``RecurrentCoxFrailty`` *and of* ``pooled_rate`` *for rates can have two peaks:
one at a variance of 0 and a higher one above 0.*

*Proof.* Let one cluster have :math:`N = 100` events at an exposure (the
:math:`A_g` at a rate of 1) of 100; five have 2 events, and ninety-five none, at
an exposure of 0.1 each. For the processes this is a cluster of 1,000 items and
a hundred of one item, all watched over the same ages, the events at any ages
of which one is before the end. The likelihood is then that of the counts, with
the number :math:`m` expected at an exposure of 1 and :math:`A_g = m T_g`, times
that of the ages given the counts, which has :math:`b` in it (or the shares of
the jumps) but neither :math:`m` nor :math:`\theta`. So look at the counts alone. There are 110 events at an
exposure of 110. At :math:`\theta = 0` the best rate is :math:`m = 1`.

*A peak at 0.* The slope of :math:`L` in :math:`\theta` at
:math:`\theta = 0` is :math:`\frac12 \sum [(n_g - A_g)^2 - n_g]`
(from Lemma 6). At :math:`m = 1` that is
:math:`\frac12 [-100 + 5 (1.9^2 - 2) + 95 (0.1)^2] < 0`. At :math:`\theta = 0`
the likelihood is strictly concave in :math:`\log m`, so in a small enough
neighbourhood of :math:`(1, 0)` it is below its value there.

*A higher point.* At :math:`m = 1` and :math:`\theta = 1`, less the value at
:math:`(1, 0)`, a cluster adds :math:`\log n_g! - (n_g + 1) \log(1 + A_g) +
A_g`. For the large one, by :math:`N! \ge \sqrt{2 \pi N} (N / e)^N` and
:math:`N \log(1 + 1/N) \le 1`, this is at least
:math:`\frac12 \log(2 \pi N) - \log(N + 1) - 1 > -2.40`. For one with two events
it is :math:`\log 2 - 3 \log 1.1 + 0.1 > 0.507`, and for one with none
:math:`0.1 - \log 1.1 > 0.0046`. The sum is above
:math:`-2.40 + 2.53 + 0.43 > 0`.

By Theorem 2, 10 or 15 there is a best answer. It is as high as the second point,
so it is not :math:`(1, 0)`, nor any point with :math:`\theta = 0`. It is another
peak. :math:`\blacksquare`

The most peaks there can be is not known, nor how many can be equally good.
Whether the log-normal and the inverse Gaussian likelihoods can have two is not
proven here. With the same exposure in every cluster and a constant rate the
gamma has one: a variance of 0 where :math:`\sum (n_g - \bar n)^2 \le \sum n_g`,
and one above 0 otherwise (Levin and Reeds 1977).

Convergence
-----------

A *climb* is that of the page "Proofs That a Fit Has a Solution".

**Theorem 8.** *At a given* :math:`\theta`, *where there is no direction (and for
a power law something is watched from age 0), a climb in* :math:`\phi` *converges
to the best one from any start. Over* :math:`\theta` *as well a climb can be held
at a peak that is not the best: with the data of Theorem 7 there are a ball around*
*the lower peak and a level* :math:`\ell_0` *below it, such that no climb that is
held at* :math:`\theta \ge 0`, *starts in the ball above* :math:`\ell_0`, *never
falls, and takes steps shorter than half the ball's radius leaves the ball. Nor
does a continuous one.*

*Proof.* The points as good as the start are closed and bounded (Lemma 4), and
one point has a slope of 0 (Theorem 6). The proof of Theorem 4 on that page uses
no more.

For the second let :math:`q` be the lower peak in all the coordinates: the point
:math:`(1, 0)` of Theorem 7 with the best :math:`b`, or the best shares of the
jumps, of the other factor of the likelihood, which has one strict peak of its own.
Let :math:`r` be such that :math:`L < L(q)` at every other point with
:math:`\theta \ge 0` within :math:`r` of :math:`q`, and that the higher point is
not among them. On the points with
:math:`\theta \ge 0` whose distance from :math:`q` is from :math:`r / 2` to :math:`r`, a closed
and bounded set, :math:`L` has a highest value :math:`\ell_0 < L(q)`. A step
shorter than :math:`r / 2`, or a continuous path, out of the ball of radius
:math:`r / 2` comes to a point of that set first, where :math:`L \le \ell_0`. A
climb that started above :math:`\ell_0` is never there. :math:`\blacksquare`

The fit in hand
---------------

Let :math:`P(\theta)` be the highest of :math:`L(\cdot, \theta)`. The package
solves for it at a few variances, and proves from each a ceiling on
:math:`P` at all the others.

**Lemma 6** (gamma). *With* :math:`d = n - m`, *for* :math:`1 + d \theta > 0`,

.. math::

    \psi = \sum_{k < n} \log(1 + k \theta)
    - (n + \tfrac{1}{\theta}) \log(1 + \theta A) ,
    \qquad
    J = \sum_{k < n} \log(1 + k \theta) + m \log m
    - (n + \tfrac{1}{\theta}) \log(1 + n \theta)
    + (d + \tfrac{1}{\theta}) \log(1 + d \theta) .

*With* :math:`f(x) = (x - \log(1 + x)) / x^2` *the derivative of* :math:`J` *in*
:math:`\theta` *is*

.. math::

    d^2 f(d \theta) - \sum_{k < n} \frac{f(\theta / (1 + k \theta))}
    {(1 + k \theta)^2} .

*The first term falls with* :math:`\theta` *if* :math:`d > 0` *and rises if*
:math:`d < 0`. *The sum falls.*

*Proof.* :math:`\psi` is the gamma integral, with
:math:`\Gamma(n + 1/\theta) / \Gamma(1/\theta) = \theta^{-n} \prod (1 + k
\theta)`. In :math:`\psi + m l` the best :math:`l` has
:math:`\theta e^l = m \theta / (1 + d \theta)`; put in, it gives :math:`J`. The
derivative of :math:`(c + 1/\theta) \log(1 + c \theta)` is
:math:`c^2 f(c \theta)`. And :math:`n^2 f(n \theta) - \sum k / (1 + k \theta)` is
the sum in the statement: with :math:`y_k = \theta / (1 + k \theta)` both are 0
for :math:`n = 0`, and going from :math:`n` to :math:`n + 1` each grows by
:math:`[y_n - \log(1 + y_n)] / \theta^2`, as
:math:`1 + y_n = (1 + (n + 1) \theta) / (1 + n \theta)`.
:math:`f(x) = \int_0^1 t / (1 + t x) \, dt` is positive and falls on
:math:`x > -1`. So :math:`f(d \theta)` falls or rises with the sign of
:math:`d`; and :math:`y_k` rises with :math:`\theta`, so each term of the sum is
a product of two positive functions that fall. :math:`\blacksquare`

At :math:`\theta = 0` the derivative is :math:`(d^2 - n) / 2`, as
:math:`f(0) = \frac12`.

**Theorem 9** (one ceiling for every variance). *Let* :math:`p_1, \dots, p_r` *be
points, and* :math:`G_j` *the slope of* :math:`L(\cdot, \theta_i)` *at*
:math:`p_j`. *Let weights* :math:`\omega_j \ge 0` *that add up to 1 have*
:math:`\sum \omega_j G_j = 0`. *Let* :math:`m_{gj} = A_g E[u \mid \text{data}]`
*at* :math:`p_j` *and* :math:`\theta_i`, *and* :math:`\bar m_g = \sum_j \omega_j
m_{gj}`. *With* :math:`T = \sum_j \omega_j [L(p_j, \theta_i) - G_j \cdot p_j]`,

.. math::

    P(\theta) \le T + \sum_g \left[ J(n_g, \bar m_g, \theta)
    - J(n_g, \bar m_g, \theta_i) \right]
    \qquad \text{for every } \theta .

*For the log-normal and the inverse Gaussian also, where* :math:`\theta_i > 0`,
*for every* :math:`\theta > 0`, *with* :math:`\sigma = \sum_j \omega_j \, \partial L /
\partial \theta (p_j, \theta_i) + G / 2 \theta_i`,

.. math::

    P(\theta) \le T + \sigma (\theta - \theta_i)
    - \frac{G}{2} \log \frac{\theta}{\theta_i} .

*Proof.* *The first.* By the definition of :math:`J`,
:math:`L(\phi, \theta) \le S \cdot \phi - \sum_g \bar m_g \log A_g(\phi) + \sum_g
J(n_g, \bar m_g, \theta)`. By Lemma 1, :math:`\log A_g(\phi) \ge \log A_g(p_j) +
\nabla \log A_g(p_j) \cdot (\phi - p_j)`. Multiply by
:math:`\omega_j m_{gj} \ge 0` and add over :math:`j`. As :math:`-m_{gj}` is the
derivative of :math:`\psi` in :math:`\log A` at :math:`p_j`,
:math:`S - \sum_g m_{gj} \nabla \log A_g(p_j) = G_j`. The terms in :math:`\phi`
are :math:`\sum_j \omega_j G_j \cdot \phi = 0`, and what is left is

.. math::

    \sum_j \omega_j \Big[ S \cdot p_j - \sum_g m_{gj} \log A_g(p_j)
    - G_j \cdot p_j \Big] + \sum_g J(n_g, \bar m_g, \theta) .

:math:`\psi` is concave in :math:`\log A`, so its value at :math:`p_j` is
:math:`J(n_g, m_{gj}, \theta_i) - m_{gj} \log A_g(p_j)`. So the first sum is
:math:`T - \sum_j \omega_j \sum_g J(n_g, m_{gj}, \theta_i)`. As a supremum of
functions linear in :math:`m`, :math:`J` is convex in :math:`m`, so
:math:`\sum_j \omega_j J(n_g, m_{gj}, \theta_i) \ge J(n_g, \bar m_g,
\theta_i)`.

*The second.* The density of :math:`w = \log u` is
:math:`(2 \pi \theta)^{-1/2} e^{-c(w) / \theta}` times :math:`1` or
:math:`e^{-w / 2}`, with :math:`c = w^2 / 2` or :math:`\cosh w - 1`. The second
derivatives of :math:`c(w) / \theta` are :math:`c'' / \theta`,
:math:`-c' / \theta^2` and :math:`2 c / \theta^3`, with the determinant
:math:`(2 c c'' - c'^2) / \theta^4`. For the first :math:`c` that is 0, and for
the second :math:`(\cosh w - 1)^2 / \theta^4`. So :math:`c(w) / \theta` is convex
in :math:`(w, \theta)`, and by Prekopa's theorem
:math:`\psi + \frac12 \log \theta` is concave in :math:`(l, \theta)` together. As
in Lemma 2, :math:`L + \frac G2 \log \theta` is concave in
:math:`(\phi, \theta)`. It is below its tangent plane at each
:math:`(p_j, \theta_i)`; mix these with the weights. :math:`\blacksquare`

:math:`T` is at most :math:`L(p, \theta_i)` and a little, for :math:`p` the point
where the solver stopped: :math:`L(p_j) \le L(p) + \nabla L(p) \cdot (p_j - p)`,
as in the proofs of the other models.

**Lemma 7** (next to a variance of 0). *Let* :math:`\theta_i = 0`, *where*
:math:`m_g = A_g`, *and* :math:`d = n - m`.

(a) *Log-normal:* :math:`\partial J / \partial \theta \le \frac12 [d^2 - m / (1 +
\theta m) + e]` *where* :math:`\beta = \theta / (1 + \theta m)^2 < 1`, *with*
:math:`e = \frac{\theta m^2}{1 + \theta m} \cdot \frac{\beta}{1 - \beta}`.

(b) *Inverse Gaussian: let* :math:`q = n (n - 1) / 2`, *and let*
:math:`F(B, \theta) = -B - n \log(1 + \theta B) + q \theta / (1 + \theta B) + m
\log(B + \theta B^2 / 2)`. *Then* :math:`J(n, m, \theta) - J(n, m, 0) \le
\sup_B F(B, \theta) - \sup_B F(B, 0)`.

*Proof.* (a) The density of :math:`N(0, \theta)` solves the heat equation, so
:math:`E = e^{n l} E[u^n e^{-u e^l}]`, a function of :math:`l` smoothed by it,
has :math:`\partial_\theta E = \frac12 \partial_l^2 E`. For :math:`\psi = \log E
- n l` that is :math:`\partial_\theta \psi = \frac12 [\psi_{ll} + (n +
\psi_l)^2]`. At the best :math:`l` of :math:`J`, :math:`\psi_l = -m`, and the
derivative of :math:`J` is that of :math:`\psi` there: :math:`\frac12 (d^2 - V)`
with :math:`V = -\psi_{ll} = E x - \operatorname{Var} x` for :math:`x = u A`
given the data, where :math:`E x = m`. Given the data, :math:`w` has the density
:math:`e^{-H}`, :math:`H'' = x + 1/\theta`. With :math:`\kappa = 1/\theta` the
inequality of Brascamp and Lieb (1976) gives
:math:`\operatorname{Var} x \le E[x^2 / (x + \kappa)]`. The concave
:math:`x / (x + \kappa)` is below its tangent at :math:`m`,
:math:`m^2 / (m + \kappa)^2 + \beta x`, with :math:`\beta = \kappa / (m +
\kappa)^2`, the one above. So :math:`\operatorname{Var} x \le m^2 / (m + \kappa)
+ \beta \operatorname{Var} x`, that is,
:math:`\operatorname{Var} x \le \frac{\theta m^2}{1 + \theta m} \frac{1}{1 -
\beta}`, and :math:`V \ge m / (1 + \theta m) - e`.

(b) With :math:`B = (\sqrt{1 + 2 \theta A} - 1) / \theta`, so that
:math:`A = B + \theta B^2 / 2`, the integral is
:math:`e^{-B} (1 + \theta B)^{-n} y_{n-1}(s)`, :math:`s = \theta / (1 + \theta
B)`, where :math:`y_N(s) = \sum_k \frac{(N + k)!}{(N - k)! \, k!} (s/2)^k` is a
Bessel polynomial (1 for :math:`n = 0`). As
:math:`(N + i)(N + 1 - i) \le N (N + 1)` for :math:`i \ge 1`,
:math:`(N + k)! / (N - k)! \le (N (N + 1))^k`, and
:math:`y_N(s) \le e^{N (N + 1) s / 2}`. With :math:`N = n - 1` that is
:math:`e^{q s}`. So :math:`\psi + m l \le F`, with equality at
:math:`\theta = 0`. :math:`\blacksquare`

In (a) the bound is integrated in closed form, with :math:`\beta \le
\min(\theta, 1 / 4 m)`. In (b) the derivative of the right side is
:math:`\partial F / \partial \theta` at a best :math:`B` *of* :math:`F`, which
solves

.. math::

    B = m + m \frac{\theta B / 2}{1 + \theta B / 2}
    - n \frac{\theta B}{1 + \theta B} - q \frac{\theta B}{(1 + \theta B)^2}
    \cdot \theta .

So :math:`0 \le B \le 2 m`; and bounds on :math:`B`, over a range of
:math:`\theta`, put into the right side give bounds again.

*The cover* (a computation). The variances :math:`0 = \theta_0 < \theta_1 < \dots
< \theta_K` are solved at. Past :math:`\theta_K` the bound :math:`M + h(\theta)`
of Theorem 2, which falls, is below the fit's :math:`L`; or for the inverse
Gaussian :math:`L_\infty + G / \theta`, with :math:`L_\infty` the best at
:math:`\kappa = 0` in Theorem 4. :math:`M` and :math:`L_\infty` are bounded by
tangent planes as :math:`T` is. Between two neighbours the lower of their two
ceilings is shown to be below the fit's :math:`L` plus :math:`10^{-6}`: for the
second form of Theorem 9, which is convex, from the ends of each part of the
range; for the gamma, on each part from its values at the ends and the bounds
that Lemma 6 gives of its derivative over the part. Together with
:math:`\theta_0 = 0` and Lemma 7 that is every :math:`\theta \ge 0` and every
:math:`\phi`. So :math:`L` is nowhere more than :math:`10^{-6}` above the fit.

*Rounding.* The arithmetic is ordinary double precision, not intervals. What
rounding can take from the sums, :math:`32` units in the last place of the sizes
of their terms, is left free, and where it is above :math:`10^{-7}` nothing is
proven. (The gap that is reported is without that allowance.) The slopes
:math:`G_j` have to differ from each other as the second derivative says, to
half their size.

A computed slope is not the true one. For the height :math:`T` that is allowed
for as in Theorem 6 of the page "Proofs That a Fit Has a Solution": in standard
errors, with the points at the distance :math:`\eta` and slopes off by
:math:`\rho = \eta / 4 d` at most, some weights :math:`\omega'` cancel the true
slopes, and :math:`T \le L(p) + \max_j (|G_j - G_0| + 2 \rho) |p_j - p|`, with
:math:`G_0` the slope at :math:`p`. The :math:`\bar m_g` are mixed with the
weights :math:`\omega` that cancel the computed slopes. By Theorem 9 those of
:math:`\omega'`, :math:`\bar m'_g`, give a bound. As :math:`J` is convex in
:math:`m`, and its derivative there is the best :math:`l`, :math:`l^*(m,
\theta)`, the two bounds differ by at most

.. math::

    \sum_g |\bar m'_g - \bar m_g| \cdot
    | l^*(\bar m'_g, \theta) - l^*(\bar m_g, \theta_i) | .

If the slopes are off by :math:`\rho_1` the weights differ by about
:math:`4 d \rho_1 / \eta` at most in all, so the first factors add up to no more
than that times the sum over :math:`g` of :math:`\max_j |m_{gj} - \bar m_g|`.
The code adds this to the height with :math:`\rho_1 = 10^{-12}`, or
:math:`10^{-11}` for the log-normal, whose slopes have the error of its rule too,
and with the larger of 40 and :math:`4 \theta_i` in the place of the second
factor. Both are *assumptions*: that the slopes are right to so much in standard
errors (for :math:`n` events a sum is off by some :math:`10^{-16} n`, and a
standard error is some :math:`1 / \sqrt n`), and that no best :math:`l` moves by
more. For :math:`\sigma`, which is mixed with the weights too, the second factor
is :math:`|\theta - \theta_i|`, and that is no assumption: a ceiling of the second
form is not used further than that from its :math:`\theta_i`.

That these allowances are enough is not
proven: it is an estimate of the error of a sum, not a bound of every operation.
The log-normal integral is by the trapezoidal rule, with an error of about
:math:`10^{-12}`, also estimated and not enclosed.

``pooled_rate``
---------------

**Rates.** Source :math:`g` had :math:`x_g` events in the time :math:`T_g > 0`.
This is the gamma likelihood above with :math:`A_g = m T_g`, :math:`\phi = \log
m`, and :math:`\theta` one over the population's shape.

**Theorem 10.** *There is a best answer if and only if some source had an event.*

*Proof.* Without an event :math:`L = -\sum \frac1\theta \log(1 + \theta m T_g)`
rises as :math:`m` falls to 0, which no population has. With one, there is no
direction (:math:`w = 1`, and an event asks for :math:`d = 0`), and
:math:`S \cdot \phi - \sum x_g \log(m T_g) = -\sum x_g \log T_g` is constant, so
Lemma 5 holds as it stands. The proof of Theorem 2 then does.
:math:`\blacksquare`

There can be two peaks (Theorem 7). Theorems 8 and 9 hold as they stand.

**Probabilities.** Source :math:`g` had :math:`x_g` events in :math:`N_g`
trials. With the mean :math:`\mu` and :math:`\theta = 1 / (a + b)` the
beta-binomial log-likelihood is, but for a constant, the sum over the sources of

.. math::

    \sum_{k < x} \log(\mu + k \theta)
    + \sum_{k < N - x} \log(1 - \mu + k \theta)
    - \sum_{k < N} \log(1 + k \theta) , \qquad 0 < \mu < 1 , \; \theta \ge 0 .

**Theorem 11.** *Let some trial be an event and some not. There is a best answer
if and only if some source had both, or every source had one trial.*

*Proof.* *Some source had both.* As :math:`\mu + k \theta \le 1 + k \theta`, and
the same for :math:`1 - \mu`, the likelihood is at most :math:`N_1 \log \mu + N_0
\log(1 - \mu) + h(\theta)`, with :math:`N_1 \ge 1` the sources that had an event,
:math:`N_0 \ge 1` those that had a trial without one, and :math:`h` the sum over
the sources of

.. math::

    \sum_{0 < k < x} \log(1 + k \theta) + \sum_{0 < k < N - x} \log(1 + k \theta)
    - \sum_{0 < k < N} \log(1 + k \theta) .

That is 0 where :math:`x = 0` or :math:`x = N`. Elsewhere it is
:math:`\sum_{0 < k < x} \log \frac{1 + k \theta}{1 + (N - x - 1 + k) \theta} -
\log(1 + (N - 1) \theta)`: no term rises, and the last tends to
:math:`-\infty`. So the likelihood tends to :math:`-\infty` as
:math:`\mu \to 0`, as :math:`\mu \to 1` and as :math:`\theta \to \infty`, each
whatever the other parameter does. The points as good as a given one are closed
and bounded, and there is a highest.

*None had both.* Then the likelihood is the sum over the sources with only events
of :math:`\log \mu + \sum_{0 < k < N} \log \frac{\mu + k \theta}{1 + k \theta}`,
and over the others of the same with :math:`1 - \mu`. If some :math:`N > 1`,
every such fraction rises strictly with :math:`\theta`, as :math:`\mu < 1`: from
any point a larger :math:`\theta` is better, and there is no best. If every
:math:`N = 1`, :math:`\theta` is not in it, and :math:`N_1 \log \mu + N_0 \log(1 -
\mu)` has its highest at :math:`\mu = N_1 / (N_1 + N_0)`, with every
:math:`\theta` equally good. :math:`\blacksquare`

**Theorem 12.** *Let some trial be an event and some not. At a given*
:math:`\theta` *there is one peak in* :math:`\mu`. *Over both there can be two.*

*Proof.* The sum is strictly concave in :math:`\mu`. For the second part take the
data of Theorem 7 with :math:`R T_g` trials in the place of the exposure
:math:`T_g`, for a whole number :math:`R` that is a multiple of 10 (so that these
are whole), and look at the likelihood in
:math:`(m, t)`, where :math:`\mu = m / R` and :math:`\theta = m t / R`. A source
adds, less the constant :math:`-x \log R`,

.. math::

    x \log m + \sum_{k < x} \log(1 + k t) + \sum_{k < R T - x} \log \left( 1 -
    \frac{m}{R} + \frac{k m t}{R} \right) - \sum_{k < R T} \log \left( 1 +
    \frac{k m t}{R} \right) .

As :math:`R \to \infty` the last two sums tend to :math:`-\int_0^T \frac{m \, dr}{1 +
m t r} - x \log(1 + m t T) = -(x + 1/t) \log(1 + m t T)`, uniformly with their
derivatives for :math:`(m, t)` in a bounded set with :math:`m` away from 0. So the
whole tends to the gamma likelihood of Theorem 7, with :math:`t` as its variance.
There :math:`(1, 0)` has a slope below 0 in :math:`t` and a second derivative below
0 in :math:`m`: for a large :math:`R` there is a peak near it with :math:`t = 0`. The
point :math:`(1, 1)` stays higher than it. By Theorem 11 there is a highest point,
elsewhere. :math:`\blacksquare`

**Theorem 13** (the fit in hand). *Let* :math:`\mu_i` *be any mean, and*
:math:`\lambda(\theta)^2 = L_\mu^2 / (-L_{\mu \mu})` *at*
:math:`(\mu_i, \theta)`. *Where* :math:`\lambda < 1`,
:math:`P(\theta) \le L(\mu_i, \theta) - \lambda - \log(1 - \lambda)`.

*Proof.* As a function of :math:`\mu`, :math:`F = -L` is a sum of minus logs of
linear functions, each with the weight 1. For one of them, :math:`-\log t`,
:math:`|f'''| = 2 f''^{3/2}`, and as :math:`\sum a^{3/2} \le (\sum a)^{3/2}`,
:math:`|F'''| \le 2 F''^{3/2}`. So :math:`F''^{-1/2}` changes by at most 1 for
each unit of :math:`\mu`, and :math:`t = |\mu - \mu_i|` away
:math:`F'' \ge \delta^2 / (1 + \delta t)^2`, with
:math:`\delta^2 = F''(\mu_i)`. Integrated twice, from the slope at
:math:`\mu_i`: :math:`F(\mu) - F(\mu_i) \ge -\lambda \delta t + \delta t -
\log(1 + \delta t)`, whose least value is :math:`\lambda + \log(1 - \lambda)`.
:math:`\blacksquare`

The cover is as above: past some :math:`\theta_K` the bound of Theorem 11, and
between the solved ones, on each part of the range, bounds from the sums at its
ends. Each sum has terms that all fall or all rise with :math:`\theta`:
:math:`\frac{\partial}{\partial \theta} \log \frac{\mu + k \theta}{1 + k
\theta} = \frac{k (1 - \mu)}{(\mu + k \theta)(1 + k \theta)}`, and
:math:`\log(1 + k \theta)` with the weight that is left.

``CauseSpecificFrailty``
------------------------

Each item has one :math:`u` for all its types of event, each type with a baseline
and coefficients of its own, or a constant rate. The log-likelihood is as above
with a :math:`\phi` for each type side by side, and :math:`A_g` the sum of the
types' integrals: :math:`w` is that of the type, with zeros for the others.
Lemmas 1 to 4 and Theorems 1, 6, 8 and 9 hold as they stand.

**Theorem 14** (enough). *Let there be no direction, and let each type whose
baseline has a* :math:`b` *have an event before the end of its item's window. Let
each power law have something watched from age 0. Then there is a best answer.*

*Proof.* As for Theorem 2, with Lemma 5 for each type: an event's term is
bounded by the integral of its own type over its own window, so by the
:math:`b` of that type alone. For a constant rate it is minus the log of the
window's length. :math:`\blacksquare`

The converse is not proven. Theorem 7 shows two peaks, with one type.

``RecurrentCoxFrailty``
-----------------------

The baseline is a jump :math:`h_k > 0` at each event time, or, with Efron's ties,
:math:`m` jumps for :math:`m` events at one time, a row that has its event there
at risk of the :math:`j`-th with the weight :math:`1 - j / m`,
:math:`j = 0, \dots, m - 1`. So :math:`\phi = (\log h, \beta)`, and
:math:`A_g` is a finite sum of exponentials: of :math:`w \cdot \phi` with
:math:`w = (e_k, z)`, over the rows of :math:`g` at risk at jump :math:`k`. A
cluster that is at risk at no jump has no event and adds nothing; it is left out,
so that every :math:`A_g > 0`. The
events add the sum of :math:`\log h_k` over them, and of :math:`\beta \cdot z`.

**Theorem 15.** *For a gamma or a log-normal frailty there is a best answer, with
a finite variance, if and only if there is no direction. (That is the condition
of* ``AndersenGill``: *the partial likelihood, with the same ties, has a
maximum.)*

*Proof.* Theorem 1 is one half. For the other, Lemmas 1 to 4 hold for finite
sums as for integrals. In the place of Lemma 5: the :math:`n_g` events of
:math:`g` are among the terms of :math:`A_g`, each with a weight :math:`r_e \in
(0, 1]`. A sum of :math:`n_g` terms is at least :math:`n_g` times their geometric
mean, so :math:`n_g \log A_g \ge n_g \log n_g + \sum_{e \in g} (w_e \cdot \phi +
\log r_e)`, and

.. math::

    S \cdot \phi - \sum_{n_g > 0} n_g \log A_g \le - \sum n_g \log n_g
    - \sum_e \log r_e < \infty .

The proof of Theorem 2 then holds.

As for the partial likelihood: at :math:`\theta = 0` the best :math:`h` for a
given :math:`\beta` is explicit, and gives it. By Lemma 4 at
:math:`\theta = 0` and Theorem 1 both have a maximum exactly where there is no
direction. :math:`\blacksquare`

There is one peak at a given :math:`\theta` (Theorem 6) and there can be two over
all for the gamma (Theorem 7). Theorem 8
holds. For the fit in hand Theorem 9 is used with one point in the place of the
planes, as there is a parameter to each event time.

**Theorem 16.** *Let* :math:`H` *be minus the second derivative of*
:math:`L(\cdot, \theta)` *at* :math:`p`, *positive definite, and*
:math:`\lambda^2 = \nabla L \cdot H^{-1} \nabla L`. *Let* :math:`W^2 \ge w \cdot
H^{-1} w` *for every* :math:`w` *in some* :math:`A_g`. *Let* :math:`V_g > 0` *be
minus the second derivative of* :math:`\psi` *in* :math:`l_g = \log A_g`, *and*
:math:`|\partial \log V_g / \partial l_g| \le K` *within* :math:`2 \lambda W` *of
its place. If* :math:`2 \lambda W (4 + K) \le \frac12`, *then the best point is
within* :math:`2 \lambda` *of* :math:`p` *in the length* :math:`|x|^2 = x \cdot H
x`, *and at most* :math:`\lambda^2` *higher.*

*Proof.* Take a :math:`\delta` with :math:`|\delta| = 1`, and go from
:math:`p` to :math:`p + t \delta`, :math:`t \le 2 \lambda`. Every
:math:`|w \cdot \delta| \le W`, so each :math:`l_g`, whose derivative is a mean
of :math:`w \cdot \delta` with the weights of the terms, moves by at most
:math:`t W`. Along any :math:`x` minus the second derivative of :math:`L` is
:math:`Q = \sum_g [m_g v_g(x) + V_g e_g(x)^2]`, with :math:`e_g` and
:math:`v_g` the mean and the variance of :math:`w \cdot x` under those weights,
and :math:`m_g = -\partial \psi / \partial l_g`. As :math:`t` grows,
:math:`m_g` changes at the rate :math:`V_g \, dl_g / dt \le m_g W`
(:math:`V \le m`, Lemma 8); :math:`v_g` at the rate of a third central moment,
at most :math:`2 W v_g`; :math:`V_g` at most :math:`K W V_g`; and
:math:`e_g` at the rate of the covariance of :math:`w \cdot x` and
:math:`w \cdot \delta`, at most :math:`\sqrt{v_g} W`, so that
:math:`V_g e_g^2` changes by it at most :math:`2 V_g |e_g| \sqrt{v_g} W \le
W (V_g e_g^2 + m_g v_g)`. In all :math:`|dQ / dt| \le (4 + K) W Q`. So within
:math:`2 \lambda` of :math:`p`, :math:`Q \ge e^{-1/2} |x|^2 > \frac12 |x|^2`.

Then at :math:`p + t \delta`, :math:`L - L(p) < \lambda t - t^2 / 4`, for
:math:`0 < t \le 2 \lambda`, whose highest value is :math:`\lambda^2`, at
:math:`t = 2 \lambda`. The slope along :math:`\delta` there is below
:math:`\lambda - \frac12 \cdot 2 \lambda = 0`, so as :math:`L` is concave it is
lower beyond. :math:`\blacksquare`

The code asks for :math:`2 \lambda W \le 0.005` as well: its bounds on
:math:`\bar m_g` and :math:`V_g` within that distance rest on it.

**Lemma 8.** *For the gamma* :math:`K = 1` *will do, and* :math:`0 < V \le m`.
*For the log-normal* :math:`0 < V \le m` *and* :math:`|\partial V / \partial l|
\le 4 m + (2 + m)(m + m^2) + 3 m (m + m^2) + 2 m^3`.

*Proof.* Gamma: with :math:`p = \theta A / (1 + \theta A)`,
:math:`m = (n + 1/\theta) p`, :math:`V = (n + 1/\theta) p (1 - p)` and
:math:`\partial V / \partial l = V (1 - 2 p)`. Log-normal: for :math:`x = u A`
given the data, :math:`V = E x - \operatorname{Var} x > 0`, by Theorem 6, so
:math:`\operatorname{Var} x \le m` and :math:`E x^2 \le m + m^2`. The derivative
in :math:`l` of a mean :math:`E g(x)` is :math:`E[x g'] - \operatorname{Cov}(g,
x)`. So :math:`V' = m - 3 \operatorname{Var} x + E (x - m)^3`. The density of
:math:`y = w + l` is, but for a constant, :math:`e^{n y - e^y - (y - l)^2 / 2
\theta}`, whose ratio for a larger :math:`l` to a smaller one rises with
:math:`y`: so means of rising functions of :math:`x = e^y` rise with :math:`l`.
For :math:`x^2` that says :math:`2 E x^2 - \operatorname{Cov}(x^2, x) \ge 0`, so
:math:`E x^3 \le (2 + m) E x^2`. Put these into
:math:`|V'| \le m + 3 m + E x^3 + 3 m E x^2 + 2 m^3`. :math:`\blacksquare`

:math:`W` is bounded from the block of :math:`H` of the jumps: with
:math:`q_{gk}` the share of jump :math:`k` in :math:`A_g`, that block is
:math:`\sum_g [m_g \operatorname{diag}(q_g) - (m_g - V_g) q_g q_g^{\mathsf T}]`,
which is at least :math:`\sum_g V_g \operatorname{diag}(q_g)`, as
:math:`q_g q_g^{\mathsf T} \le \operatorname{diag}(q_g)` where the shares add up
to 1.

The exact best point :math:`p^*` has :math:`\nabla L = 0`, so Theorem 9 holds
with it alone. Its :math:`m^*_g` are those at :math:`p` times a factor between
:math:`e^{\pm 2 \lambda W}`, and what that can add is worked out and added: for
the gamma from :math:`\partial J / \partial \log m = m \log \frac{m}{1 + (n -
m) \theta}`.

*The end.* The bound of Theorem 15 is far too high at a variance of 100, so two
others are used with it. (i) The supremum on its left side is worked out by
Newton's method and Theorem 16, over the cells (jump, cluster) that can have a
share where it is reached. (Leaving a cell out lowers an :math:`A_g`, so the
result is a bound whichever are left out.) (ii) For the gamma, with :math:`\log h` moved by :math:`\log \theta`,
:math:`L = T(\theta) + [\text{linear in } \phi] - \sum (n_g + 1/\theta) \log(1 +
B_g(\phi))`, with :math:`T(\theta) = \sum_g \sum_{k < n_g} \log(1 + k \theta) - n
\log \theta`, which falls. The highest over :math:`\phi` of the rest is convex in
:math:`1 / \theta`, as a supremum of linear functions. So between a :math:`1 /
\theta` where it is known and a smaller one where it is bounded it is below the
line between the two. For the log-normal the rest, with
:math:`T = -\frac G2 \log \theta`, is a supremum of sums of
:math:`\log \int e^{(\cdot) - w^2 / 2 \theta} dw`, convex in
:math:`1 / \theta` by Hölder's inequality.

``SplineNHPP``
--------------

The log of the cumulative intensity is :math:`s(\log t)`, a spline linear in its
coefficients. Let every item be watched from age 0 without a break, with
covariates that stay as they are.

**Theorem 17.** *With or without covariates and a frailty, the log-likelihood is
concave at a given* :math:`\theta`, *and Theorem 9 holds with* :math:`S \cdot
\phi` *replaced by the events' log intensities.*

*Proof.* An item adds :math:`e^{s(\log T) + \gamma \cdot z}` to :math:`A_g`, the
exponential of a linear function, so Lemma 1 holds. An event at :math:`t` adds
:math:`s(\log t) + \log s'(\log t) + \gamma \cdot z - \log t`, which is concave.
In the proof of Theorem 9 it is below its tangent planes, whose slopes are part of
the :math:`G_j`. :math:`\blacksquare`

Whether there is a best answer is proven only fit by fit: where the ceilings
cover every variance, they are planes that bound the points as good as the fit,
so these are a bounded set. The set of the coefficients is that with
:math:`s' > 0` at each event. A spline that falls between two events is a member,
though it is no cumulative intensity; so a bound over all members is one over the
splines that rise, and the fit in hand has to be one of these. The set is open
where an :math:`s'` tends to 0, and :math:`L \to -\infty` there, so that the
points as good as the fit are a closed set. It is a condition on the fit and not
on the data.

Nested frailty
--------------

An item :math:`j` of cluster :math:`c` has the factor :math:`v_c \, u_{cj}`,
both gamma with mean 1 and the variances :math:`\theta_c` and
:math:`\theta_i`.

**Theorem 18** (enough). *Let there be no direction, let some event be before the
end of its window, and for a power law let something be watched from age 0. Then
there is a best answer, with both variances finite.*

*Proof.* Let :math:`M` be that of Lemma 5 with each item a cluster of its own.

*Large* :math:`\theta_i`, *any* :math:`\theta_c`. Given :math:`v`, an item adds
at most :math:`e^{J(n, n, \theta_i)} (v A)^{-n}` to the likelihood beside its
events' :math:`v^n`. The powers of :math:`v` cancel, so
:math:`L \le M + \sum_j J(n_j, n_j, \theta_i)`, which tends to
:math:`-\infty` by Theorem 2.

*Large* :math:`\theta_c`, :math:`\theta_i \le \Theta`. With :math:`\alpha = 1 /
\theta_c` the density of :math:`y = \log v` is highest at :math:`y = 0`, where it
is :math:`\rho = \alpha^\alpha e^{-\alpha} / \Gamma(\alpha) \to 0`. In a cluster
with an event take one item with :math:`n \ge 1` events. Bound the others as
above, by at most :math:`e^{J(n_j, n_j, \theta_i)} \le n_j^{n_j} e^{-n_j}`
(Lemma 3) times :math:`(v A_j)^{-n_j}`. The cluster's integral is then at most
:math:`\rho \, C \prod_{\text{others}} A_j^{-n_j}` times
:math:`\int e^{n y} E[u^n e^{-u e^y A}] \, dy = \Gamma(n) A^{-n}`. So
:math:`L \le M + C' + C_1 \log \rho`, with :math:`C_1 \ge 1` clusters that had an
event, and this tends to :math:`-\infty`.

*Both bounded.* The bound of Lemma 3 for a cluster is
:math:`\log E[\prod_j u_j^{n_j} e^{-u_j A_j}] \le \sum_j (m_j \log m_j - m_j - m_j
\log A_j) + \log E \prod_j u_j^{n_j - m_j}` with :math:`u_j = v u_{cj}`, by the
same step for each :math:`j`. The last is finite and bounded for :math:`0 \le m_j
\le n_j + c`, with a small :math:`c > 0`. So the proof of Lemma 4 holds with the
items in the place of the clusters, and the rest is as for Theorem 2.
:math:`\blacksquare`

At given variances the log-likelihood is concave in :math:`\phi`: the cluster's
integral over :math:`y` is of the exponential of a function concave in
:math:`(y, \phi)`. With :math:`\theta_i = 0`, or :math:`\theta_c = 0`, it is the
shared gamma frailty, and Theorem 7 shows two peaks in that part of its range;
whether the whole likelihood keeps both as peaks is not proven.

What is not proven
------------------

- *Gamma and log-normal*: data where every event is at the end of its window, and
  Theorem 3 does not apply. ``CauseSpecificFrailty`` and nested frailty: the
  converses of Theorems 14 and 18.
- *A power law with everything watched late*: a condition in the ages alone for
  Theorem 5. It is decided for each sample, by the ceilings.
- *Peaks*: the most there can be, for any of these models; whether there can be
  two for the log-normal and the inverse Gaussian; how many can be equally good.
- *Nested frailty*: that a fit is the best. A ceiling has to cover two
  variances.
- *Positive stable frailty*: everything. The law of :math:`\log u` has a
  log-concave density only for an index of a half or less (Simon 2012), so
  Lemma 2 does not hold as it stands.
- ``JointFrailty``: at given :math:`\theta` and :math:`\alpha` the log-likelihood
  is concave in the rest, by the proof of Lemma 2, as
  :math:`e^{\alpha w + l}` is convex in :math:`(w, l)`. No condition on the data
  is proven, nor any ceiling over :math:`\theta` and :math:`\alpha`. Without a
  bound on the terminal shape there may be no best answer: as it runs off with
  :math:`\alpha`, the terminal ages tend to a log-normal law.
- ``SplineNHPP`` *with late entry, or covariates that change*: the start of a
  window gives back :math:`e^{s}`, which is convex.
- *Rounding*: the allowances above are estimates.
