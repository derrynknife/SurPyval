:orphan:

Recurrent Events: Systems That Differ
=====================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1, 2, 3, 4, 5, 8 and 10; Theorems 1, 2, 3,
4, 5, 6, 7, 9, 10, 11, 13, 14, 18, 19, 20, 21, 23, 25 and 26. In Lean with limits:
Theorem 8 (left out: first half: a baseline of jumps); Lemma 6 (left out: the slope at
``θ = 0`` itself: its formula is ``gammaJ'_zero``, but that it is the one-sided slope
there is not said. "Falls" and "rises" are proved as "does not rise" and "does not
fall"); Lemma 7 (left out: (a): the integral in closed form; that ``J`` has a slope is
not needed. Brascamp and Lieb's inequality is proved for this use, by parts; (b): the
equation of the best ``B``, below the lemma); Theorem 12 (left out: second half: other
data than the page's); Theorem 15 (left out: that the condition is that of
``AndersenGill``); Theorem 16 (left out: the bound on ``W`` from the jumps' block, below
Lemma 8; "The end"); Theorem 17 (left out: the paragraph after it, on fits with a best
answer); Lemma 9 (left out: the integral for ``F' - 1 / a``: it is a series there, from
which it falls); Theorem 22 (left out: the size of ``L - B`` next to ``B``; that the
third central moment is ``-2 zeta(3)`` (that it is below 0 is proved)); Theorem 24 (left
out: the size of ``L - B`` next to ``B``); Theorem 27 (left out: khovanskii's theorem,
which the page quotes: it is not proven, but a hypothesis with a name and its number
(``KhovanskiiNumber``), for two equations in the plane. No code uses Theorem 27).
Everything else is worked out here, and Lean has not checked it, also where this page
calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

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

A system watched late is not selected: it is in the data whatever happened before its
watch, and late entry adds no term. (Where it is there because it had no event
before, this is not its likelihood. Give its record from age 0 instead.)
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

**Lemma 4.** (no way out at a bounded variance). *Let there be no direction, and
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

**Lemma 5.** (a rate for each cluster). *Suppose that some event is before the end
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

**Theorem 2.** (enough, gamma and log-normal). *Let there be no direction, and let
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

**Theorem 3.** (needed, gamma and log-normal). *If every event is at the last*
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
its window, and Theorem 3 does not apply. Theorems 19 to 22 are on them.

**Theorem 4.** (inverse Gaussian, exact). *Let something be watched from age 0 if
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

**Theorem 5.** (a power law, everything watched late). *Let nothing be watched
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

Where there is none a fit is not always refused. The likelihood can still have an
ordinary peak: a :math:`\theta`, 0 among them, at which :math:`P(\theta)`, the
highest value over :math:`\phi`, is higher than next to it. The package then looks
for one at 71 variances from 0 to 1,000, and gives the highest it finds as a "local
maximum", with the reason why the likelihood has no highest point. It refuses the
data where it finds none. (A peak that is narrower than the steps, or beyond them,
is not found.) Data with a direction have none: at no :math:`\theta` is there a
best :math:`\phi`. Nor have the data of Theorem 11 in ``pooled_rate``: at any mean,
more spread makes both "all" and "none" more likely.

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

Over all data there is no limit to the peaks, for any of the three laws (Theorem
26). How many can be equally good is not known. With the same exposure in every cluster and a constant rate the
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

**Lemma 6.** (gamma). *With* :math:`d = n - m`, *for* :math:`1 + d \theta > 0`,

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

**Theorem 9.** (one ceiling for every variance). *Let* :math:`p_1, \dots, p_r` *be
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

**Lemma 7.** (next to a variance of 0). *Let* :math:`\theta_i = 0`, *where*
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

**Theorem 13.** (the fit in hand). *Let* :math:`\mu_i` *be any mean, and*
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

**Theorem 14.** (enough). *Let there be no direction, and let each type whose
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

**Theorem 18.** (enough). *Let there be no direction, let some event be before the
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

Every event at an end
---------------------

Theorems 2 and 3 leave out the data in which every event is at the very end of
its window. Here the covariates are the same all through a cluster. Let
:math:`v_g` be the last :math:`v` watched in cluster :math:`g`, :math:`I_g` the
number of its windows that end there, :math:`\ell` the shortest of all those
windows (infinite where they are from age 0 on a power law), and
:math:`x_g = (1, z_g)`. Let :math:`E` be the clusters with an event.

**Theorem 19.** (enough, gamma and log-normal). *Let there be no direction, let
some event be before* :math:`v_g` *in its cluster, and for a power law let
something be watched from age 0. Then there is a best answer, with a finite
variance.*

*Proof.* It is enough that Lemma 5 holds, for then the proof of Theorem 2 does.
For :math:`b < 0`, and at bounded :math:`b`, the terms are bounded as there. For
:math:`b \ge 0` compare an event at :math:`v_e` with a window of its cluster that
ends at :math:`v_g`, of length :math:`\ell_g`; as the covariates are the same, its
term is at most :math:`-b (v_g - v_e) - \log \int_0^{\ell_g} e^{-b s} ds \le
-b (v_g - v_e) + \log^+ b + C`. One of the :math:`v_g - v_e` is above 0.
:math:`\blacksquare`

What is left is every event at the :math:`v_g` of its cluster. With two or more
in one cluster there is no best answer (Theorem 3). So let each cluster have one
event at most, :math:`m` in all.

**Theorem 20.** (gamma, exact). *Let there be no direction, let every event be at
the* :math:`v_g` *of its cluster, with one at most to a cluster, and for a power
law let something be watched from age 0. Let*

.. math::

    T = \min_\eta \Big\{ \sum_g (v_g + x_g \cdot \eta)_+ \; : \;
    v_e + x_e \cdot \eta \ge 0 \text{ for } e \in E \Big\} , \qquad
    B = -m \log \frac Tm - m - \sum_{e \in E} \log I_e .

*There is a best answer if and only if* :math:`L \ge B` *at some point. If every
window is from age 0 on a power law and every* :math:`I_g = 1`, *then*
:math:`L < B` *wherever* :math:`\theta \ge 2 G`.

*Proof.* *T is above 0.* It is the value of a linear programme that is bounded
below, so it is reached. Were it 0, the direction :math:`b = 1` with the reached
:math:`\eta` would have :math:`w \cdot d = 0` at every event and at most 0
everywhere watched.

*A ceiling.* Let :math:`b > 0`, :math:`\delta = 1 - e^{-b \ell}` and
:math:`y_g = \log(\theta I_g \delta / b) + w_g \cdot \phi`, with :math:`w_g` at
the end :math:`v_g`. Then :math:`\theta A_g \ge e^{y_g}`. As
:math:`\psi(1, A, \theta) = -(1 + 1/\theta) \log(1 + \theta A)` and
:math:`\psi(0, A, \theta) = -\log(1 + \theta A) / \theta`,

.. math::

    L \le -m \log \frac{\theta \delta}{b} - \sum_E \log I_e
    - \sum_E \log(1 + e^{-y_e}) - \frac 1\theta \sum_g (y_g)_+ .

Let :math:`\eta_0` be the lowest :math:`y_e` over :math:`E`, and :math:`T_b` the
:math:`T` of the ends :math:`v_g + \log I_g / b`. The :math:`(y_g - \eta_0) / b`
are such ends plus an :math:`x_g \cdot \eta`, and not below 0 on :math:`E`. So
:math:`\sum_g (y_g - \eta_0)_+ \ge b T_b`.

- :math:`\eta_0 \ge 0`: :math:`\sum (y_g)_+ \ge b T_b + m \eta_0`. The last two
  sums take off at least :math:`b T_b / \theta + \log(1 + e^{-\eta_0}) + m \eta_0
  / \theta`. For :math:`\theta \ge 2 m` the last two terms are least at
  :math:`\eta_0 = \log(\theta / m - 1)`, where they are
  :math:`H(m / \theta)`, with :math:`H(p) = -p \log p - (1 - p) \log(1 - p)`.
- :math:`\eta_0 < 0`: :math:`\sum (y_g)_+ \ge b T_b - G |\eta_0|`, and
  :math:`\log(1 + e^r) - G r / \theta`, whose slope in :math:`r \ge 0` is at least
  :math:`\frac12 - G / \theta`, is at least :math:`\log 2 \ge H(m / \theta)`
  for :math:`\theta \ge 2 G`.

So for :math:`\theta \ge 2 G` and :math:`b > 0`

.. math::

    L \le -m \log \frac{\theta \delta}{b} - \frac{b T_b}{\theta}
    - \sum_E \log I_e - H(m / \theta) .
    \qquad (*)

As :math:`-m \log t - b T_b / \theta` with :math:`t = \theta / b` is at most
:math:`-m \log(T_b / m) - m`, this is at most
:math:`B + m \log(T / T_b) - m \log \delta - H(m / \theta)`. With
:math:`\delta = 1` and :math:`I_g = 1`, :math:`T_b = T`: the last statement.

*Nothing is above B but at bounded points.* Let :math:`(\phi_k, \theta_k)` be a
sequence with no bounded part. Where :math:`\theta_k` is bounded,
:math:`L \to -\infty` by Lemma 4. Where :math:`\theta_k \to \infty` and
:math:`b_k` is bounded above, the bracket of Lemma 5 is bounded (its proof), and
:math:`L \to -\infty` as in Theorem 2; and so it does where :math:`b \to 0` for a
power law and all else is bounded. Where both tend to infinity,
:math:`\delta \to 1`, and :math:`T_b \to T`: the value of the programme is a
convex and finite function of the ends (raise the first coordinate of
:math:`\eta` to meet any), so continuous. By :math:`(*)`,
:math:`\limsup L \le B`.

*B is approached.* Take an :math:`\eta` with :math:`v_e + x_e \cdot \eta > 0` on
:math:`E` and a sum as near to :math:`T` as we like, :math:`\phi = b (\eta, 1)`
(the slope last) and :math:`\theta = b T / m`. With :math:`s_g = v_g + x_g \cdot
\eta`, as :math:`b \to \infty` :math:`A_g = (I_g + o(1)) e^{b s_g} / b`. So an
event adds :math:`-\log(T / m) - \log I_g - m s_g / T + o(1)` and a cluster
without one :math:`-m (s_g)_+ / T + o(1)`.

So the supremum of :math:`L` is at least :math:`B`. If some point reaches
:math:`B`, then either the supremum is above :math:`B`, and points near it are
bounded and :math:`L` reaches it, or it is :math:`B`, and is reached. If none
does, the supremum is :math:`B` and is not reached. :math:`\blacksquare`

Without covariates :math:`T` is the sum of :math:`(v_g - v_0)_+` over all the
clusters, with :math:`v_0` the lowest end of a cluster with an event.

*In the fit.* :math:`T` is computed, and known to lie between two numbers. Each of
the two answers takes the one that is on its safe side; between them nothing is
said. The best answer exists if the log-likelihood in hand is above
:math:`B`. It does not if the ceilings of Theorem 9 are below :math:`B` up to some
:math:`\Theta \ge 2 G`, and :math:`(*)` is from there on. For the second let
:math:`I` be the largest :math:`I_g`. A shift by :math:`\log I / b` gives
:math:`b T_b \ge b T - G \log I`. Let :math:`R(\theta)` be the supremum over
:math:`b > 0` of :math:`-m \log(\theta \delta / b) - b T / \theta`, which is
concave in :math:`b`, less :math:`-m \log(T / m) - m`; let it be reached at
:math:`\hat b`. If at :math:`\Theta` both :math:`\hat b \ell \ge \log 2` and

.. math:: R(\Theta) + G \log I / \Theta < H(m / \Theta) ,

then the same holds at every :math:`\theta > \Theta`: :math:`\theta H(m /
\theta)` rises, as :math:`H` is concave with :math:`H(0) = 0`; and
:math:`\theta R(\theta)` falls. To see that, write
:math:`t = \theta / b`: :math:`R` is the supremum over :math:`t` of a number that
is at most 0 and does not depend on :math:`\theta`, less
:math:`m \log(1 - e^{-\ell \theta / t})`. At :math:`\hat t = \theta / \hat b`,
:math:`\hat t - \ell \theta / (e^{\ell \theta / \hat t} - 1) = T / m`; the left
side rises with :math:`\hat t` and with :math:`\theta`, so :math:`\hat t` falls,
and :math:`\hat b \ell \ge \log 2` stays. And :math:`-x \log(1 - e^{-x})` falls
for :math:`x \ge \log 2`. At :math:`b \le 0` (``CoxLewis``) the first bound holds
with :math:`\delta / b` replaced by :math:`\ell` and without its last sums, so
that :math:`L \le -m \log(\theta \ell) - \sum_E \log I_e`; that this is below
:math:`B` at :math:`\Theta` is checked too.

These conditions are hardest at the higher of the two numbers for :math:`T`, so
where they hold for it they hold for :math:`T` itself. By the envelope
:math:`\partial R / \partial T = m / T - \hat b / \theta`, and
:math:`\hat b T / \theta \le m`, as :math:`\hat b` is where
:math:`m - \hat b T / \theta = m \hat b \ell / (e^{\hat b \ell} - 1) \ge 0`: so
:math:`R` rises with :math:`T`. :math:`\hat b` falls with it, and so does
:math:`B`.

**Theorem 21.** (log-normal, exact). *Let the data be as in Theorem 20. Let*
:math:`B` *be the supremum, over* :math:`\eta` *and* :math:`\rho > 0`, *of the
log-likelihood of a Normal regression of the ends,*

.. math::

    \sum_{g \in E} \Big[ \log \frac{\varphi(s_g / \rho)}{\rho} - \log I_g \Big] +
    \sum_{g \notin E} \log \Phi(-s_g / \rho) , \qquad
    s_g = v_g + x_g \cdot \eta .

*There is a best answer if and only if* :math:`L \ge B` *at some point.*

*Proof.* Let :math:`q = 1 / b`, :math:`\rho = \sqrt \theta / b`, and
:math:`\eta` be the rest of :math:`\phi` times :math:`q`, with :math:`q \log q`
added to its first coordinate. If one window of a cluster is from
:math:`-\infty`, :math:`A_g = e^{s_g / q}`, and the cluster adds the log density
(with an event) or the log of the chance to be above 0 (without) of
:math:`-s_g - \rho z + q \epsilon`, taken at 0, with :math:`z` Normal and
:math:`e^\epsilon` exponential. In general :math:`A_g = e^{(s_g + r_g) / q}` with
:math:`r_g / q \to \log I_g` as :math:`q \to 0`: the same with :math:`s_g + r_g`,
and an event's term less :math:`\log I_g + o(1)`.

As in Theorem 20, only sequences with :math:`q \to 0` are left. Let
:math:`\varepsilon = \max(q, \rho)`. The density is at most
:math:`C / \varepsilon`. The two parts in units of :math:`\varepsilon` have
exponential moments up to an order of a half at least, and one of them is of size
1. So the density at 0 is at most
:math:`(C / \varepsilon) e^{-|s_g| / C \varepsilon}`, and the chance at most
:math:`C e^{-(s_g)_+ / C \varepsilon}`.

- :math:`\varepsilon \to \infty`: :math:`L \to -\infty`, as there is an event.
- :math:`\varepsilon \to 0`: the largest of the :math:`|s_e|` on :math:`E` and the
  :math:`(s_g)_+` has a least value over :math:`\eta`, above 0, or there would be
  a direction with :math:`b = 1`. So :math:`L \to -\infty`.
- :math:`\varepsilon` between two bounds, :math:`|\eta| \to \infty`, and
  :math:`\eta / |\eta| \to d`. If :math:`x_e \cdot d \ne 0` for an event or
  :math:`x_g \cdot d > 0` for a cluster without one, :math:`L \to -\infty`.
  Otherwise :math:`d` with :math:`b = 0` is a direction.
- All bounded: along a part :math:`\rho` has a limit above 0, and :math:`L` tends
  to the regression's value there, at most :math:`B`.

Each value of the regression is a limit of :math:`L` in the same way. The end of
the proof is that of Theorem 20. :math:`\blacksquare`

**Theorem 22.** (enough, log-normal). *In Theorem 21 let there be no covariates,
let every cluster have an event, one window, and be watched from age 0 on a power
law, and let the ends* :math:`v_g` *not be all the same. If*
:math:`\sum_g (v_g - \bar v)^3 < 0`, *there is a best answer.*

*Proof.* :math:`B` is reached at the mean :math:`\bar v` and the variance
:math:`s^2` of the ends. For a small :math:`q` take the point at which
:math:`-\rho z + q \epsilon` plus its centre has the same mean and variance. Its
third central moment is :math:`q^3 \mu_3`, with :math:`\mu_3 = -2 \zeta(3) < 0`
that of :math:`\epsilon`. So its density at :math:`v` is the Normal one times
:math:`1 + q^3 \mu_3 (\zeta^3 - 3 \zeta) / 6 s^3 + O(q^4)`, with
:math:`\zeta = (v - \bar v) / s`. As :math:`\sum \zeta_g = 0`,

.. math:: L - B = \frac{q^3 \mu_3}{6 s^6} \sum_g (v_g - \bar v)^3 + O(q^4) ,

which is above 0 for a small :math:`q`. Theorem 21 does the rest.
:math:`\blacksquare`

``JointFrailty``
----------------

A unit's recurrent events have the intensity of a power law times :math:`e^w`,
and its terminal event at the age :math:`t` the hazard of a Weibull law of the
shape :math:`k` times :math:`e^{\alpha w}`. :math:`w` is Normal with mean 0 and
variance :math:`\theta`. There are no covariates, every unit is watched from age
0, and *every unit's terminal event is seen*. Let :math:`y_g` be the log of its
age. Write :math:`w = \sigma z`, :math:`q = 1 / k` and
:math:`\rho = \alpha \sigma / k`, with :math:`\sigma` of either sign.

Let :math:`P_0` be the best log-likelihood of the recurrent events alone as a
power law without a frailty, and :math:`P_1` that with the covariate
:math:`y_g`. Let :math:`N` be the best log-likelihood of the terminal ages as
log-normal ones, and :math:`\Lambda` the supremum of that with a log-normal
frailty of their own, over :math:`\rho`, :math:`q > 0` and the scale.

**Theorem 23.** (exact). *Let some recurrent event be before the end of its unit,
let the recurrent events with the covariate* :math:`y_g` *have no direction, and
let the* :math:`y_g` *not be all the same. There is a best answer if and only if
some point reaches the larger of* :math:`B = P_1 + N` *and* :math:`B' = P_0 +
\Lambda`.

*Proof.* Per unit of log age, with the terminal scale's log :math:`c`, a unit adds

.. math::

    \log \int \varphi(z) R_g(\sigma z) \frac 1q
    f\Big( \frac{y_g - c + \rho z}{q} \Big) dz , \qquad
    R_g(w) = e^{S_g \cdot \phi + n_g w - A_g(\phi) e^w} , \quad
    f(e) = e^{e - e^e} .

:math:`f \le 1/e` is the density of :math:`\epsilon` above. Where
:math:`n_g \ge 1`, both :math:`\sup_w R_g` and :math:`\int R_g \, dw` are a
constant times :math:`e^{S_g \cdot \phi} A_g^{-n_g}`, and :math:`R_g \le 1` where
:math:`n_g = 0`. By Lemma 5 the products of these over the units are bounded in
:math:`\phi`. Take a sequence along which :math:`L` is bounded below.

*The terminal part.* So :math:`L \le C + \sum_g \log` of the density of
:math:`c - \rho z + q \epsilon` at :math:`y_g`. With
:math:`\varepsilon = \max(q, |\rho|)` it is bounded as in Theorem 21. As the
:math:`y_g` differ, :math:`\varepsilon` lies between two bounds above 0 and
:math:`c` is bounded.

*The recurrent part,* :math:`|\sigma| q \to \infty`. In a unit with an event use
:math:`f / q \le 1 / e q` and :math:`\int R_g(\sigma z) dz = \int R_g / |\sigma|`.
It adds :math:`-\log |\sigma| q` to a bounded sum: :math:`L \to -\infty`.

*The same with* :math:`\sigma q` *bounded and* :math:`(\phi, \sigma)` *not.* As
:math:`x^m e^{-x} \le C`, :math:`R_g(\sigma z) \le C e^{S_g \cdot \phi - m \log
A_g + (n_g - m) \sigma z}` for :math:`m \ge 0`. Only :math:`m` next to
:math:`n_g` are used: :math:`|n_g - m| \le c'` for a small :math:`c' < 1`.

- If :math:`\sigma` is bounded, the integral of :math:`e^{(n_g - m) \sigma z}` is
  too: against :math:`f / q \le 1 / e q` if :math:`q` is bounded below, and
  otherwise in the variable :math:`\epsilon`, with :math:`dz = q \, d\epsilon /
  |\rho|`, as :math:`\varphi(z) e^{\kappa z}` is bounded for a bounded
  :math:`\kappa`.
- If :math:`\sigma` is not, :math:`q \to 0`, and :math:`|\rho|` is bounded below.
  With :math:`z = z_g + q \epsilon / \rho`, :math:`z_g = (c - y_g) / \rho`, the
  integral is at most :math:`C e^{(n_g - m) \sigma z_g} E[e^{t \epsilon}]`, with
  :math:`t = (n_g - m) \sigma q / \rho`. The mean is :math:`\Gamma(1 + t)`, and
  finite only for :math:`t > -1`. As :math:`\sigma q / \rho` is bounded, a small
  :math:`c'` keeps :math:`|t| \le \frac12`, whatever the signs of
  :math:`\sigma` and :math:`\rho`.

What is left is a bound as in the proof of Lemma 4, for the recurrent events with
the covariate :math:`z_g` and its coefficient :math:`\sigma`:
:math:`\sum_g [S_g \cdot \phi + n_g \sigma z_g - m_g (\log A_g + \sigma z_g)]`,
with :math:`|n_g - m_g| \le c'`. The proof goes through with these. Let
:math:`d` be the limit of the direction of :math:`(\phi, \sigma)`, and
:math:`s_g` the supremum of :math:`w \cdot d` over what was watched of :math:`g`,
the covariate in it. Take :math:`m_g = n_g + c'` where :math:`s_g > 0`. Where
:math:`s_g \le 0` take :math:`m_g = n_g - c'`, or 0 if :math:`n_g = 0`. The bracket
of :math:`g` there, :math:`\sum_{e \in g} w_e \cdot d - m_g s_g`, is at most
:math:`(n_g - m_g) s_g`: that is :math:`-c' s_g < 0` where :math:`s_g > 0`, and
where :math:`s_g < 0` it is :math:`c' s_g < 0`, or 0 without an event. If every
bracket is 0, then no :math:`s_g` is above 0, each :math:`g` with an event has
:math:`s_g = 0`, and its events have :math:`w_e \cdot d = 0`: a direction. (If
:math:`\sigma` is bounded it has no part in :math:`\sigma`.) A direction with
:math:`z_g` is one with :math:`y_g`, as :math:`c` and :math:`1 / \rho` are bounded.
There is none, so :math:`L \to -\infty`.

*What is left* is bounded. Take a part that converges. The recurrent shape does
not tend to 0, as in Theorem 2. If :math:`q \to 0`, then :math:`\rho` tends to a
number other than 0, :math:`z` to :math:`z_g`, and :math:`L` to

.. math:: \sum_g \log \frac{\varphi(z_g)}{|\rho|} + \sum_g \log R_g(\sigma z_g) ,

the log-likelihood of a Normal law of the :math:`y_g` plus that of the recurrent
events with a covariate linear in :math:`y_g`: at most :math:`B`, and
:math:`B` is its highest value, as the two share no parameter that is not free in
each. If :math:`q` and :math:`\rho` stay off 0 and :math:`\sigma \to 0`,
:math:`L` tends to the log-likelihood of the recurrent events without a frailty
plus that of the terminal ages with one: at most :math:`B'`. Otherwise the limit
is a point of the model, where :math:`L` is continuous. Both suprema are limits of
:math:`L` at points of the model. The end is that of Theorem 20.
:math:`\blacksquare`

**Theorem 24.** (enough). *Let the data be as in Theorem 23, and let* :math:`\mu_g` *be the expected counts of the best
fit of the recurrent events with the covariate* :math:`y_g`, *whose coefficient is
not 0. If*

.. math:: \sum_g (n_g - \mu_g)^2 > \sum_g \mu_g ,

*some point is above* :math:`B`. *There is then a best answer, but for the case
that* :math:`\Lambda` *is reached at a* :math:`\rho \ne 0` *with*
:math:`\sum_g (n_g - A_g) E[z \mid y_g] = 0`, :math:`A_g` *being the expected
counts of the best fit without the covariate.*

*Proof.* *Next to B.* Let :math:`h_g(z) = \varphi(z) R_g(\sigma z)` at the best
point of :math:`B`. For a small :math:`q` keep that point but for the scale, which
moves to take off the mean of :math:`q \epsilon`. The variance of
:math:`\epsilon` is :math:`\pi^2 / 6`, so

.. math::

    L - B = \frac{\pi^2 q^2}{12 \rho^2} \sum_g \frac{h_g''(z_g)}{h_g(z_g)}
    + O(q^3) .

:math:`h'' / h = (\log h)'^2 + (\log h)''`, with :math:`(\log h_g)' = -z_g +
\sigma (n_g - \mu_g)` and :math:`(\log h_g)'' = -1 - \sigma^2 \mu_g`. At the best
point :math:`\sum z_g^2 = G`, and :math:`\sum z_g (n_g - \mu_g) = 0`, the score of
the covariate. So the sum is :math:`\sigma^2 \sum_g [(n_g - \mu_g)^2 - \mu_g] >
0`.

*Next to B'.* If :math:`\Lambda` is not reached, it is a limit with
:math:`q \to 0` (the terminal part above), so :math:`\Lambda = N` and
:math:`B' = P_0 + N \le B`. If it is reached at :math:`\rho = 0`, :math:`B'` is
reached at a variance of 0. If at a :math:`\rho \ne 0`, the slope of :math:`L` in
:math:`\sigma` there is :math:`\sum_g (n_g - A_g) E[z \mid y_g]`. Where it is not
0 a small :math:`\sigma` of its sign is a point of the model above :math:`B'`. In
each case Theorem 23 gives a best answer. :math:`\blacksquare`

In words: with every unit followed to its terminal event, there is a best answer
where the counts differ more than Poisson counts would from what the units'
terminal ages lead one to expect. The converse is not proven: where they differ
less, :math:`L` is below :math:`B` next to it, and may be above it elsewhere.

:math:`E[z \mid y]` is monotone in :math:`y`, as :math:`f` has a log-concave
density. So by summation by parts the slope is not 0 where the partial sums of
:math:`n_g - A_g`, in the order of the :math:`y_g`, are never of both signs and
not all 0; they end at 0. The package asks for that.

The nested fit in hand
----------------------

Let there be :math:`C` clusters and :math:`N` items, and let
:math:`P(\theta_c, \theta_i)` be the highest log-likelihood at held variances.
There the log-likelihood is concave in :math:`\phi`, so tangent planes give a
number just above :math:`P`, as in Theorem 9. With :math:`a = 1 / \theta` let
:math:`c(a) = a \log a - \log \Gamma(a)`, and let :math:`F` be the digamma
function.

**Lemma 9.** (between). :math:`P - C \, c(1 / \theta_c) - N c(1 / \theta_i)` *is
convex in* :math:`(1 / \theta_c, 1 / \theta_i)`. *So for* :math:`a_1 \le 1 /
\theta_c \le a_2` *and* :math:`b_1 \le 1 / \theta_i \le b_2`, :math:`P` *is at
most its highest value at the four corners plus*

.. math::

    \frac{(a_2 - a_1)^2}{8} C \Big( F'(a_1) - \frac 1{a_1} \Big) +
    \frac{(b_2 - b_1)^2}{8} N \Big( F'(b_1) - \frac 1{b_1} \Big) .

*Proof.* The log :math:`y` of a gamma factor has the log density
:math:`c(a) + a (y - e^y)`. So the likelihood is
:math:`e^{C c(a) + N c(b)}` times the integral, over all the factors' logs, of a
number that is not negative and does not depend on :math:`(a, b)`, times
:math:`e^{a s + b t}`, with :math:`s` and :math:`t` sums of :math:`y - e^y`. By
Hölder's inequality the log of that integral is convex in :math:`(a, b)`, at each
:math:`\phi`. The supremum over :math:`\phi` of convex functions is convex. A
convex function on a rectangle is at most the bilinear mean of its values at the
corners. In that mean the :math:`c` make up their chords.
:math:`c'' = 1 / a - F'(a)` is below 0, so :math:`c` is above its chord, by at most
the square of the length over 8 times the largest :math:`|c''|`. By
:math:`F'(a) - 1 / a = \int_0^\infty e^{-a t} \big( \frac t{1 - e^{-t}} - 1 \big)
dt` that is at the lower end. :math:`\blacksquare`

**Lemma 10.** (next to 0). *Let* :math:`\kappa(\theta) = \log(1 / \theta) - F(1 /
\theta)`, *which is above 0 and tends to 0 with* :math:`\theta`. *For*
:math:`\theta_c \le \delta` *and any* :math:`\theta_i`, :math:`P(\theta_c,
\theta_i) \le P(\delta, \theta_i) + n \kappa(\delta)`. *The same holds for*
:math:`\theta_i`, *and for both with both terms.*

*Proof.* Let :math:`0 < \theta < \delta`. A gamma variable of shape
:math:`1 / \delta` is one of shape :math:`1 / \theta` times an independent beta
variable. So the factor of variance :math:`\delta` is that of variance
:math:`\theta` times an independent :math:`\beta` of mean 1, and
:math:`E \log \beta = \kappa(\theta) - \kappa(\delta)`.

Take one factor, that of a cluster or of an item, with :math:`k` events under it.
Let :math:`h(\epsilon)` be the log of the integral with the factor multiplied by
:math:`e^\epsilon` in the exponents :math:`e^{-u A}` alone. With :math:`x` the sum
of the :math:`u A` under the factor, :math:`h' = -E x` and
:math:`h'' = \operatorname{Var} x - E x \ge -E x = h'`, given the data. So
:math:`-h'(\epsilon)` is at most :math:`-h'(0) e^\epsilon` for
:math:`\epsilon \ge 0` and at least that for :math:`\epsilon \le 0`, and in both
cases

.. math:: h(\epsilon) \ge h(0) + h'(0) (e^\epsilon - 1) .

The likelihood at :math:`\delta` is the mean over :math:`\beta` of
:math:`\beta^k e^{h(\log \beta)}`. By Jensen's inequality its log is at least
:math:`k E \log \beta + h(0) + h'(0) E(\beta - 1) = h(0) + k E \log \beta \ge h(0)
- k \kappa(\delta)`. Do this for one factor of the level after the other: the
:math:`k` add up to :math:`n`. It holds at each :math:`\phi`, so for the suprema,
and as :math:`\theta \to 0` for a variance of 0. :math:`\blacksquare`

**Theorem 25.** (the fit in hand). *Let there be a best answer by Theorem 18. If
no best answer has a variance of 0, then for every* :math:`\epsilon > 0`
*finitely many ceilings show that nothing is more than* :math:`\epsilon` *above a
fit that is best.*

*Proof.* *Large variances.* By the proof of Theorem 18 there are
:math:`\Theta_c` and :math:`\Theta_i` past which :math:`L` is below the fit. The
bounds there are numbers that fall as the variance grows: in :math:`a = 1 /
\theta`, with :math:`k(a) = \log a - F(a)`, which falls, the slope of
:math:`J(n, n, \theta)` is :math:`k(a) - k(a + n) \ge 0`, and that of
:math:`\log \rho` is :math:`k(a) > 0`.

*The rest.* Cut :math:`[0, \Theta_c] \times [0, \Theta_i]` into cells. A cell off
0 has the bound of Lemma 9; one that has a side at 0 has the term :math:`n
\kappa` of Lemma 10 in the place of that of Lemma 9, and the corners on the other
side alone. Split a cell whose bound is above the fit by more than
:math:`\epsilon`. Every corner is at most as high as the fit but for the height of
its planes, which is as small as we like. Off 0 the term of Lemma 9 tends to 0
with the size of the cell. At a side at 0, :math:`P` is below the fit by a fixed
number, as it is continuous and no best variance is 0, and :math:`\kappa(\delta)
\to 0`. So the splitting ends. :math:`\blacksquare`

It takes a few hundred ceilings as a rule, and some thousands at times, on request;
where 6,000 are not enough nothing is said. The integral over a cluster's factor
is by the trapezoidal rule with steps of 0.15 at most in its log. For each cluster
:math:`10^{-11}` is left free for that, which is an estimate and not a bound. Where a best variance is 0 it does
not end: :math:`P` falls from there more slowly than :math:`n \kappa` rises, or
may. That a nested fit at a variance of 0 is the best is not proven.

How many peaks, over all data and for given data
------------------------------------------------

**Theorem 26.** (no limit over all data). *For every* :math:`K` *there are data
without covariates for which the log-likelihood has* :math:`K` *peaks or more at
variances above 0: for* ``CrowAMSAA``, ``Duane`` *and* ``CoxLewis`` *with a gamma, a
log-normal or an inverse Gaussian frailty, for* ``RecurrentCoxFrailty`` *with a
gamma or a log-normal one, and for both kinds of* ``pooled_rate``.

*Proof.* As in Theorem 7 let every item be watched over the same ages, with a
cluster of :math:`T_g` items. The likelihood is a product of one of the ages
(which has one peak, reached if the ages are not all at the end, and does not hold
:math:`\theta`) and one of the counts :math:`D_g`, with the exposures
:math:`T_g` and one level :math:`l`. So it is enough to find peaks of the second in
:math:`(l, \theta)`.

*The data.* Let :math:`B > 4 K`, :math:`R` a whole number, :math:`a_j = R^j` and
:math:`t_j^2 = B a_j`, :math:`j = 1, \dots, K`. For a whole number :math:`M` let
:math:`e = 1 / M R^K`. For each :math:`j` take two clusters of
:math:`T = 1 / e a_j = M R^{K - j}` items, with :math:`D` the whole numbers nearest
to :math:`T e^{t_j \sqrt e}` and :math:`T e^{-t_j \sqrt e}`.

*The limit.* Write :math:`l = m \sqrt e` for the log of the rate,
:math:`\theta = e s` and :math:`w = x \sqrt e` for the log of the factor. A
cluster adds a constant and the log of the mean over :math:`x` of
:math:`\exp[-D h(w + l - \log(D / T))]`, :math:`h(y) = e^y - 1 - y`. As
:math:`e \to 0`, :math:`D e \to 1 / a_j`, and rounding moves
:math:`\log(D / T)` by the order :math:`e`. So the exponent tends to
:math:`-(x + m \mp t_j)^2 / 2 a_j`. The law of :math:`x` tends to the Normal with
the variance :math:`s`: for the log-normal it is that; and
:math:`(w - e^w + 1) / \theta` and :math:`-w / 2 - (\cosh w - 1) / \theta` tend to
:math:`-x^2 / 2 s`. All of these are concave in :math:`x`, and densities whose logs
are concave and converge at each point, to one with a finite integral above 0, have
integrals that converge; also along any sequence of :math:`(m, s)` with a limit,
:math:`s > 0`. So the cluster adds, but for a constant,

.. math:: -\tfrac12 \log(a_j + s) - \frac{(m \mp t_j)^2}{2 (a_j + s)} ,

uniformly for :math:`(m, s)` in a closed and bounded set with :math:`s > 0`. The
sum over the clusters is highest at :math:`m = 0`. As each side is concave in
:math:`m`, the highest values over :math:`m` converge too, uniformly for
:math:`s` in a closed range above 0, to

.. math:: F(s) = -\sum_j \Big[ \log(a_j + s) + \frac{t_j^2}{a_j + s} \Big] .

*The peaks of F.* :math:`-s F'(s)` is the sum of :math:`s / (a_j + s)` less that of
:math:`s t_j^2 / (a_j + s)^2`. At :math:`s = a_i` the first is below :math:`K` and
the second at least :math:`B / 4 > K`, so :math:`F' > 0`. At
:math:`s = a_i \sqrt R` the first is at least :math:`\frac12`, and the second at
most :math:`B \sum_j \min(a_j / s, s / a_j) \le 2 B R^{-1/2} / (1 - 1 / R)`, below
:math:`\frac12` for a large :math:`R`: :math:`F' < 0`. So :math:`F` is higher
somewhere between :math:`a_i` and :math:`a_i \sqrt R` than at both, for each
:math:`i`. For a small :math:`e` so is :math:`P(\theta)`, which has a peak between.
It is one of :math:`L`: the best :math:`l` is continuous in :math:`\theta`, and no
other :math:`l` is higher.

*The other models.* For ``RecurrentCoxFrailty`` take the events at different times
(Efron's weights for ties would change the :math:`A_g`), and a covariate that is
constant, which is left out. Every item is at risk at every jump, so that :math:`A_g` is :math:`T_g` times the sum of the jumps, and the shares
of the jumps split off as the ages do. For ``pooled_rate`` for rates :math:`T_g` is
the exposure. For probabilities let :math:`R'` be the factor on the trials in the
proof of Theorem 12: as it grows the likelihood tends to that of the counts,
uniformly on bounded sets with the level off 0, and a finite number of peaks,
each higher than a closed curve about it, stay. :math:`\blacksquare`

**Theorem 27.** (a ceiling for given data). *Let the likelihood of the counts be as
in Theorem 26, with a gamma frailty:* :math:`G'` *different exposures, and*
:math:`n` *the most events of a cluster. It has at most*

.. math:: 1 + 3 (n + 3) (n + 13)^{2 G' + 2} \, 2^{(G' + 1)(2 G' + 1)}

*peaks.*

*Proof.* Let :math:`x` be the log of the level, :math:`\theta = e^y`, and
:math:`T_1, \dots, T_{G'}` the exposures. Take the chain :math:`X = e^x`,
:math:`Y = e^y`, :math:`r_g = 1 / (1 + T_g X Y)`, :math:`f_g = \log(1 + T_g X Y)`.
The derivatives of each in :math:`x` and in :math:`y` are polynomials in those up to
it, of degree 4 at most: :math:`\partial r_g = -T_g X Y r_g^2` and
:math:`\partial f_g = T_g X Y r_g`. So it is a Pfaffian chain of the length
:math:`2 G' + 2` on the whole plane. With :math:`\Delta = \prod_{k < n} (1 + k Y)`,

.. math::

    \frac{\partial L}{\partial x} = \sum_g \big[ n_g - (1 + n_g Y) T_g X r_g
    \big] , \qquad
    Y \Delta \frac{\partial L}{\partial y} = \Delta \sum_g \Big[ \sum_{k < n_g}
    \frac{k Y^2}{1 + k Y} + f_g - (1 + n_g Y) T_g X Y r_g \Big]

are polynomials in the chain, of the degrees 3 and :math:`n + 3` at most
(:math:`\Delta` has the degree :math:`n - 1`, and the :math:`k = 0` term is 0). By
Khovanskii's theorem (1991) two such equations of the degrees :math:`\beta_1` and
:math:`\beta_2`, with a chain of the length :math:`r` and the degree
:math:`\alpha`, have at most :math:`2^{r (r - 1) / 2} \beta_1 \beta_2 (2 \alpha +
\beta_1 + \beta_2 - 1)^r` solutions at which their Jacobian is not 0. That is the
number in the statement, less 1.

Peaks need not be such solutions. By the proof of Theorem 6 there is one best
:math:`x` at each :math:`y`, at which the second derivative in :math:`x` is below 0;
so it is analytic in :math:`y`, and so is :math:`P`. A peak at :math:`\theta > 0` is
a point where :math:`P'(y) = 0`. :math:`P` is not constant, as it tends to
:math:`-\infty` with :math:`\theta` (Lemma 6, and some :math:`n_g \ge 1`). So these
points are apart from each other, and each peak is strict. Take any finite number
:math:`N` of them, with neighbourhoods apart from each other on whose edges
:math:`L` is lower. Add :math:`\epsilon_1 x + \epsilon_2 y` to :math:`L`.
For small :math:`\epsilon` each neighbourhood still holds a highest point, off its
edge. By Sard's theorem, for almost every :math:`\epsilon` every point with slope 0
has a second derivative that is not singular. The two equations gain
:math:`\epsilon_1` and :math:`\epsilon_2 Y \Delta`, and no degree. So
:math:`N` is at most Khovanskii's number. One more peak can be at
:math:`\theta = 0`. :math:`\blacksquare`

The number is finite and far from sharp: it is no help in a search. With windows
that differ, or covariates, the exposures are not fixed multiples of one level, and
no ceiling is worked out here.

What is not proven
------------------

- *Gamma and log-normal*: data where every event is at the end of its window and
  the covariates change within a cluster; for the gamma and the log-normal, a
  condition for Theorems 20 and 21 in the ages alone (it is decided for each
  sample, by the ceilings, for the gamma, and not for the log-normal but where
  Theorem 22 does). ``CauseSpecificFrailty`` and nested frailty: the converses of
  Theorems 14 and 18.
- *A power law with everything watched late*: a condition in the ages alone for
  Theorem 5. It is decided for each sample, by the ceilings.
- *Peaks*: a ceiling on their number for given data beyond those of Theorem 27; how
  many can be equally good.
- *Nested frailty*: that a fit with a variance of 0 is the best.
- *Positive stable frailty*: everything. The law of :math:`\log u` has a
  log-concave density only for an index of a half or less (Simon 2012), so
  Lemma 2 does not hold as it stands.
- ``JointFrailty``: at given :math:`\theta` and :math:`\alpha` the log-likelihood
  is concave in the rest, by the proof of Lemma 2, as
  :math:`e^{\alpha w + l}` is convex in :math:`(w, l)`. Not proven: any condition
  where some terminal events are not seen, with covariates, with late entry or
  with a gamma frailty; that data have no best answer, for any sample; and a
  ceiling over :math:`\theta` and :math:`\alpha`.
- ``SplineNHPP`` *with late entry, or covariates that change*: the start of a
  window gives back :math:`e^{s}`, which is convex.
- *Rounding*: the allowances above are estimates.
