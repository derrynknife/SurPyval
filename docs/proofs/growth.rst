:orphan:

Proofs for the Growth Models
============================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

This page proves, for the models of reliability growth, the four statements of
:doc:`/Proofs That a Fit Has a Solution`: when there is a best answer, how many peaks
there can be, whether a climb reaches the best, and how the fit in hand is
proven. A step that
rests on a computation says so, and a step that is not proven says that.

The answers in short, for data without right truncation:

- *Failures at known times*, with one shape: there is a best curve exactly when
  the failures' mean time (or mean log or mean square of it) is on the right side
  of one number, which the time watched gives. It is the only peak, and every
  climb reaches it (Theorem 2). ``MusaOkumoto`` is not of this kind (Theorem 5).
- *Counts, every system watched over the same time*: the same (Theorem 3).
- *Counts, systems watched over different times*: two different curves can be
  equally good, for every one of these models (Theorem 4). A climb can then end
  at one or the other. There is a ceiling for the number of peaks (Theorem 4a), the
  list of the limits is complete (Theorem 5), and there is a ceiling over every curve
  (Theorem 6).

The data and the scale
----------------------

There are :math:`N \ge 1` events. Some have known times :math:`x_i`. The others
were counted, :math:`n_k \ge 1` of them in the interval :math:`I_k` from
:math:`l_k` to :math:`r_k > l_k`. The systems were watched over the stretches
:math:`W_j` from :math:`s_j \ge 0` to :math:`e_j > s_j`, finitely many. Two
stretches of one system of which the second starts as the first ends are taken as
one, and every event is in a stretch of its own system. An interval in which
nothing was seen only adds to what was watched.

A model has the rate :math:`A \, g_s(t)`, with a scale :math:`A > 0` and a shape
:math:`s` (one number, or two). For a Poisson process the log-likelihood is, but
for a constant,

.. math::

    \ell(A, s) = \sum_i \log \left[ A g_s(x_i) \right]
    + \sum_k n_k \log \int_{I_k} A g_s - A \, G(s), \qquad
    G(s) = \sum_j \int_{W_j} g_s .

**Theorem 1.** *Let every term be finite at* :math:`s`. *Over* :math:`A`,
:math:`\ell` *is highest at* :math:`A = N / G(s)` *and there only. With*
:math:`\rho = A G(s) / N`

.. math::

    \ell(A, s) = P(s) + N \log N - N - N (\rho - 1 - \log \rho) , \qquad
    P(s) = \sum_i \log g_s(x_i) + \sum_k n_k \log \int_{I_k} g_s - N \log G(s) .

*Proof.* Put :math:`A = \rho N / G(s)` into :math:`\ell`. And
:math:`\rho - 1 - \log \rho` is above 0 for every :math:`\rho > 0` but 1.
:math:`\blacksquare`

So there is a best fit exactly when :math:`P` has a highest point, and only
:math:`P` is looked at from here on. Multiplying :math:`g_s` by a number that
depends on :math:`s` does not change :math:`P`.

On an ``EffortClock`` the rate is that of the model at the effort spent, times the
rate of spending. The second does not depend on the parameters. So everything here
holds with the effort in the place of the time.

One shape
---------

In these models :math:`g_s(t) = h(t) \, e^{s z(t)}`. (Times are in any unit.)

.. list-table::
   :header-rows: 1
   :widths: 28 20 20 32

   * - Model
     - :math:`z(t)`
     - :math:`h(t)`
     - :math:`s`
   * - GoelOkumoto
     - :math:`-t`
     - 1
     - :math:`b > 0`
   * - YamadaDelayedS
     - :math:`-t`
     - :math:`t`
     - :math:`b > 0`
   * - RayleighDefects
     - :math:`-t^2 / 2`
     - :math:`t`
     - :math:`1 / c^2 > 0`
   * - CrowAMSAA, Duane
     - :math:`\log t`
     - :math:`1 / t`
     - the exponent, above 0
   * - CoxLewis
     - :math:`t`
     - 1
     - :math:`\beta`, any number

and ``MusaOkumoto`` has :math:`g_s(t) = 1 / (1 + s t)`, with
:math:`s = \lambda_0 \theta > 0`. For a fixed shape the other parameter is
one-to-one with :math:`A`.

For the power law (``CrowAMSAA``, ``Duane``) no failure is at the time 0. For the
others, not every event is an exact failure at the first instant that any system
was watched. For ``MusaOkumoto`` no failure is at 0, nor for ``YamadaDelayedS`` and
``RayleighDefects``, whose rate is 0 there: every curve would have a likelihood of
0. These are assumed below.

Lemmas
^^^^^^

Write :math:`E_s^J` for the mean over a set :math:`J` of times with the weights
:math:`g_s`, and :math:`V_s^J` for the variance.

**Lemma 1.** *Let* :math:`g_s = h e^{s z}`. *Then*
:math:`\log \int_J g_s` *has the slope* :math:`E_s^J z` *in* :math:`s` *and the
second derivative* :math:`V_s^J z`. *It is convex, strictly if* :math:`z` *is
not constant on* :math:`J`. *As* :math:`s \to \infty` *the slope rises to the
greatest value of* :math:`z` *on* :math:`J`, *its supremum.*

*Proof.* Differentiate under the integral, which is allowed where it is finite in
a neighbourhood. For the limit: let :math:`z^*` be the supremum and
:math:`c < c' < z^*`. The weight where :math:`z < c` is at most
:math:`e^{s c} \int_J h` (or, where that is infinite, as for the power law
from 0, :math:`e^{(s - 1) c} \int_J h e^{z}` for :math:`s > 1`), and where
:math:`z > c'` it is at least
:math:`e^{s c'} \int_{J, z > c'} h`, which is more by a factor that grows without
bound. So the mean comes above every :math:`c`. :math:`\blacksquare`

**Lemma 2.** *For each* :math:`t \ge 0`, :math:`- \log(1 + s t)` *is convex in*
:math:`s \ge 0`, *and* :math:`- \log(s + t)` *in* :math:`s > 0`. *If*
:math:`g_s(t)` *is log-convex in* :math:`s` *for every* :math:`t`, *so is every
integral and every sum of integrals of it over* :math:`t`.

*Proof.* The second derivatives are :math:`t^2 / (1 + s t)^2` and
:math:`1 / (s + t)^2`. If :math:`g` at the point halfway between :math:`s_0` and
:math:`s_1` is at most :math:`\sqrt{g_{s_0} g_{s_1}}` at every time, then its
integral is at most :math:`\sqrt{\int g_{s_0} \int g_{s_1}}`, by the
Cauchy-Schwarz inequality. :math:`\blacksquare`

**Lemma 3.** *Let* :math:`f` *be a log-concave density on an interval* :math:`J`
*of times, and* :math:`I` *an interval within* :math:`J`. *The variance of the
time given that it is in* :math:`I` *is at most that over* :math:`J`, *and less
if* :math:`J` *is bounded and* :math:`I` *the shorter. If* :math:`J` *has no start,
it is less if* :math:`I` *has one.*

*Proof.* It is enough to cut off one end, the upper one say, and then the other.
Let :math:`F` be the distribution function of :math:`f`,
:math:`G(c) = \int^c F` and :math:`H(c) = \int^c G`. For the time :math:`X` given
:math:`X \le c`, with the mean :math:`m` and the variance :math:`v`, integration
by parts gives

.. math::

    c - m = \frac{G(c)}{F(c)} , \qquad v + (c - m)^2 = \frac{2 H(c)}{F(c)} ,
    \qquad \frac{dv}{dc} = \frac{f(c)}{F(c)} \left[ (c - m)^2 - v \right] .

The integral up to :math:`c` of a log-concave function :math:`f` is log-concave in
:math:`c`. For let :math:`u'` be the slope of :math:`\log f`, which does not rise.
Then

.. math::

    f(c) = f(\text{start}) + \int^c u' f \ge u'(c) F(c) ,

so :math:`F f' \le f^2`, which is what log-concave means for :math:`F`. In the same
way :math:`G` and :math:`H` are log-concave, and :math:`H F \le G^2`. So
:math:`v = 2 H / F - (c - m)^2 \le 2 G^2 / F^2 - (c - m)^2 = (c - m)^2`, and
:math:`v` does not fall as :math:`c` rises.

If the start is finite, the first inequality is strict: either
:math:`f(\text{start}) > 0`, or :math:`\log f` comes from :math:`-\infty` there and
:math:`u'` is not constant. So the slope of :math:`\log F` falls strictly, and by
the same step twice more :math:`H F < G^2`. Then :math:`v` rises strictly. For
:math:`J` without a start, cut the lower end first: seen from the other side the
start is then the upper end, which is finite, and the change is strict. What
follows does not raise the variance. :math:`\blacksquare`

Failures at known times
^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`\bar z` be the mean of :math:`z(x_i)`, :math:`W` all that was watched
(each stretch as often as it was), and

.. math::

    \mu = E_0^W z = \frac{\sum_j \int_{W_j} z h}{\sum_j \int_{W_j} h} ,

the mean of :math:`z` under the limiting rate :math:`h`, a constant rate for
``GoelOkumoto``, one in proportion to time for ``YamadaDelayedS`` and
``RayleighDefects`` and :math:`c / t` for the power law. For the power law with a
system watched from 0, :math:`\mu = -\infty`.

**Theorem 2.** *Let every event have a known time.*

- *GoelOkumoto, YamadaDelayedS, RayleighDefects: there is a best fit if and only
  if* :math:`\bar z > \mu`.
- *CrowAMSAA, Duane: if and only if* :math:`\bar z > \mu` *and some failure is
  before the last instant that any system was watched.*
- *CoxLewis: if and only if some failure is after the first instant watched and
  some failure (the same one or another) before the last.*

*It is the only one, and there is no other point with a slope of zero. A climb (as
in the page Proofs That a Fit Has a Solution, in* :math:`\log A` *and* :math:`s`
*) converges to it from every start that is better than every limiting process; for
CoxLewis, and for the power law with a system watched from 0, from every start.*

(For one system watched from 0 to :math:`T` the first condition is that the
failures' mean time is below :math:`T / 2` (``GoelOkumoto``) or
:math:`2 T / 3` (``YamadaDelayedS``), or the mean of its square below
:math:`T^2 / 2` (``RayleighDefects``).)

*Proof.* Here :math:`P(s) = N s \bar z - N \log G(s)`. By Lemma 1 it is strictly
concave, with the slope :math:`N (\bar z - E_s^W z)`. That falls strictly, from
:math:`N (\bar z - \mu)` as :math:`s \to 0` (for the power law from 0,
:math:`E_s z \to -\infty` as :math:`s \to 0`) to :math:`N (\bar z - z^*)`,
:math:`z^*` the supremum of :math:`z` over :math:`W`. For the first three models
:math:`z^*` is the value at the first instant watched, and :math:`\bar z < z^*`,
as not every failure is there. For the power law :math:`\bar z < z^*` is the
second condition. So if both conditions hold, the slope is 0 at one :math:`s > 0`,
and there :math:`P` is highest. If :math:`\bar z \le \mu`, the slope is below 0 at
every :math:`s > 0`, and :math:`P` rises as :math:`s \to 0`, where the model is
not. If :math:`\bar z = z^*` it rises for ever. For CoxLewis :math:`s` is any
number, and the same holds at both ends.

*Convergence.* In :math:`(\log A, s)`

.. math::

    \ell = N \log A + N s \bar z - e^{\log A + \log G(s)} ,

and :math:`e` to a convex function is convex. So :math:`\ell` is concave. It is
strictly so: along a line on which :math:`s` changes the exponent is strictly
convex, and along one on which only :math:`A` does it is linear and not
constant. The points as good as the start have :math:`P(s)`
at least some number that is above the limit of :math:`P` at each end that is
finite (an end at which :math:`P \to -\infty` needs nothing). So :math:`s` is in a
closed bounded part of its range, and by Theorem 1 so is :math:`\log A`. Theorem 4
of the page :doc:`/Proofs That a Fit Has a Solution` needs only this and that one point has
a slope of zero. :math:`\blacksquare`

Counts, every system watched over the same time
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Theorem 3.** *Let the model be one of the table, the events counted, or some
counted and some with known times. Let every system be watched over one stretch,
the same for all, and let not every event be counted over the whole of it. For the
power law watched from 0, let some event not be counted from 0. Then*
:math:`P` *is strictly concave. There is a best fit if and only if*

- *(not for CoxLewis)*
  :math:`\sum_i z(x_i) + \sum_k n_k E_0^{I_k} z > N \mu`: *the condition of
  Theorem 2 with each counted event put at the mean that the limiting process
  gives it in its interval (for the power law from 0 it is met, as some event is not
  counted from 0); and*
- *some event has a time, or an interval, that does not reach the instant at which*
  :math:`z` *is greatest (the first watched for GoelOkumoto, YamadaDelayedS and
  RayleighDefects, the last for the power law and CoxLewis); and for CoxLewis some
  event has one that does not reach the first either.*

*It is the only peak, and a climb converges to it as in Theorem 2. If every event
is counted over the whole stretch, every shape is as good as every other.*

*Different stretches.* The same holds, but for the last sentence, for all but ``YamadaDelayedS`` where
systems are watched over *different* stretches, if no counted interval is wider
than the shortest stretch and something is narrower. The width is measured on the
scale of :math:`t` for ``GoelOkumoto`` and ``CoxLewis``, of :math:`t^2` for
``RayleighDefects`` and of :math:`\log t` for the power law. So for a power law it
holds whenever every system was watched from 0 and some event is not counted from 0.

*A power law with every system watched from 0 and every event counted from 0* has
:math:`P(s) = s \sum_k n_k \log r_k - N \log \sum_j e_j^s`. It is concave, by Lemma
1, strictly if the :math:`e_j` are not all the same. There is a best fit if and only
if the geometric mean of the :math:`r_k` (by events) is above that of the
:math:`e_j` (by systems), and some :math:`r_k` is below the greatest :math:`e_j`:
these are the slopes at the two ends. If the :math:`e_j` are the same, there is none where some :math:`r_k` is below them, and
where none is every shape is as good as every other.

*Proof.* By Lemma 1

.. math::

    P''(s) = \sum_k n_k V_s^{I_k} z - N \, V_s^{W} z .

Take :math:`\tau = t`, :math:`t^2 / 2` or :math:`\log t`, so that
:math:`z = \pm \tau`. On the scale of :math:`\tau` the weight is
:math:`e^{s z}`, or for ``YamadaDelayedS`` :math:`t e^{-s t}`. Both are
log-concave. So by Lemma 3 every :math:`V_s^{I_k} z \le V_s^W z`, and an exact
failure has 0 in its place. One of them is less, so :math:`P'' < 0`.

For the slope at the ends, Lemma 1 again: as :math:`s \to 0` it tends to the
difference of the two sides of the first condition. (For the power law from 0 it
tends to :math:`\infty`: from 0 to :math:`r` :math:`E_s \log t = \log r - 1 / s`,
so :math:`W` has :math:`N / s` in :math:`P'` and the events less than that, as one is
not counted from 0.) As :math:`s \to \infty` it tends to
:math:`\sum_i z(x_i) + \sum_k n_k \sup_{I_k} z - N z^*`, which is below 0 or, if
every event reaches the instant of :math:`z^*`, 0. In that case the slope, which
falls, is above 0 throughout, and there is no highest point. In the other cases
the argument of Theorem 2 holds.

Convergence: a point with a slope of zero has :math:`A = N / G(s)`, and then
:math:`P'(s) = 0`, so there is one only. The points as good as the start are
closed and bounded, as in Theorem 2.

For different stretches: the variance over :math:`W` is at least the mean of the
variances over its parts, so at least the least of them. Where the weight is
:math:`e^{s z}`, the variance over a stretch depends on its width alone, and rises
with it, by Lemma 3. A power law's stretch from 0 has an infinite width, and
:math:`V = 1 / s^2`. :math:`\blacksquare`

Two best answers
^^^^^^^^^^^^^^^^

**Theorem 4.** *Without the same stretch for all, each of the seven models can
have two different curves that are equally likely and better than all others.*
Let :math:`n_1` events be counted from 1 to 3 in a system watched over just that
time, and :math:`n_2` by 5 in a system watched from 0 to 5:

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 30

   * - Model
     - :math:`n_1`
     - :math:`n_2`
     - :math:`q(s)` first below, then above, then below
   * - GoelOkumoto, CoxLewis
     - 21
     - 50
     - 0.400, 0.430, 0
   * - MusaOkumoto
     - 41
     - 100
     - 0.400, 0.415, 0
   * - YamadaDelayedS
     - 4
     - 9
     - 0.320, 0.559, 0
   * - RayleighDefects
     - 4
     - 9
     - 0.320, 0.543, 0
   * - CrowAMSAA, Duane
     - 3
     - 8
     - 0, 0.400, 0

*Proof.* Let :math:`q(s)` be the rise of the curve from 1 to 3 over that from 0 to
5. Then

.. math::

    P(s) = n_1 \log q(s) - (n_1 + n_2) \log \left[ 1 + q(s) \right] ,

which depends on :math:`s` through :math:`q` alone, and is highest where
:math:`q = n_1 / n_2` and only there. :math:`q` is continuous. The table gives
its limit at the lower end of the shapes (for CoxLewis, its value at
:math:`\beta = 0`), its value in between, and its limit at the upper end (the
lower, for CoxLewis), each easily checked: at :math:`b = 0.3` for ``GoelOkumoto``
:math:`(e^{-0.3} - e^{-0.9}) / (1 - e^{-1.5}) = 0.430`; for ``MusaOkumoto`` at
:math:`s = 0.2`, :math:`\log(1.6 / 1.2) / \log 2 = 0.415`; at :math:`b = 1` for
``YamadaDelayedS``; at :math:`1 / c^2 = 0.2` for ``RayleighDefects``; and
:math:`(3 - 1) / 5 = 0.4` for the power law with the exponent 1. Between them
:math:`q` takes the value :math:`n_1 / n_2` at least twice. All the curves at which
it does are equally likely, and all others are less so. :math:`\blacksquare`

What this means: no climb is sure to find the best, as there is no "the" best, and
a climb can end at either.

How many peaks
^^^^^^^^^^^^^^

**Lemma 6.** *A sum of terms* :math:`p_j(s) e^{\lambda_j s}`, *the* :math:`\lambda_j`
*all different and the* :math:`p_j` *polynomials that are not 0, of the degrees*
:math:`d_j`, *has at most* :math:`\sum_j (d_j + 1) - 1` *real zeros.*

*Proof.* By induction over the number of terms. One term has the zeros of its
polynomial, at most :math:`d_1`. With more, divide by :math:`e^{\lambda_1 s}`, which has
no zero, and differentiate :math:`d_1 + 1` times. The first term goes. Each other one
keeps its exponent, :math:`\lambda_j - \lambda_1 \ne 0`, and its degree: the highest
coefficient is multiplied by that number each time. So the sum that is left is not 0
everywhere, and the induction holds for it. By Rolle's theorem a differentiation takes
away at most one zero. :math:`\blacksquare`

**Theorem 4a.** *Let there be* :math:`K` *different counted intervals and* :math:`J`
*different stretches. For GoelOkumoto, CoxLewis, RayleighDefects, CrowAMSAA and Duane*
:math:`P` *is the same at every shape, or it has at most* :math:`2^{K + 1} J` *peaks,
and at most* :math:`2^{K + 2} J - 1` *points with a slope of zero. For YamadaDelayedS
these are at most* :math:`(K + 3) 2^{K + 1} J - 1` *points.*

*Proof.* On the scale :math:`z` the integral of the rate over an interval is
:math:`E / s` with :math:`E = \pm (e^{s z(r)} - e^{s z(l)})`, and for the power law from
0 with :math:`E = e^{s \log r}`. So

.. math::

    P'(s) = \sum_i z(x_i) + \sum_k n_k \left( \frac{E_k'}{E_k} - \frac1s \right)
    - N \left( \frac{D'}{D} - \frac1s \right) ,

:math:`D` the sum of the :math:`E` over the stretches, each times the systems watched
over it. Multiply by :math:`s D \prod_k E_k`, which is not 0 for :math:`s \ne 0`. The
result is a sum of terms :math:`(\alpha + \beta s) e^{\lambda s}`. :math:`E_k` and
:math:`E_k'` have the same two exponents at most, :math:`D` and :math:`D'` the same
:math:`2 J`. So there are at most :math:`M = 2^{K + 1} J` different :math:`\lambda`, and
by Lemma 6 at most :math:`2 M - 1` zeros. (For CoxLewis the product is 0 at
:math:`s = 0` too, so a zero of :math:`P'` there is among those counted.) Between two
peaks there is a lowest point, with a slope of zero as well, and :math:`P` is analytic,
so its zeros of slope are apart: with :math:`q` peaks :math:`2 q - 1 \le 2 M - 1`.

For ``YamadaDelayedS`` an integral is :math:`E / s^2` with :math:`E = (1 + s l) e^{-s l}
- (1 + s r) e^{-s r}`. :math:`E` and :math:`E'` have the degree 1, so the product has at
most the degree :math:`K + 2`. :math:`\blacksquare`

It is a ceiling *for given data*, and a high one. Whether the number of peaks grows with
the data is open. So is how many can be equally good. For ``MusaOkumoto`` a ceiling
that depends on :math:`K`, :math:`J` and the number of failures alone follows from
Khovanskii's theorem on Pfaffian functions (*Fewnomials*, 1991):
:math:`1 / (1 + s t)`, :math:`\log(1 + s t)` and one over each integral are a chain of
such functions, and :math:`P'` is a polynomial in them. No number is worth printing.

When there is a best curve
^^^^^^^^^^^^^^^^^^^^^^^^^^

**Theorem 5.** *Let the data be any mix, over any stretches, and*
:math:`(0, S)` *the shapes of the model (for CoxLewis, the whole line). As the
shape goes to an end of its range* :math:`P` *tends to a number or to*
:math:`\pm \infty`, *as in this list. There is a best fit if and only if some curve
has a* :math:`P` *that is at least as high as both limits.*

- *As* :math:`s \to 0`: *the value of* :math:`P` *at the limiting rate* :math:`h`,
  *constant, in proportion to time or* :math:`c / t`. *For* ``MusaOkumoto`` *a
  constant rate. For the power law with* :math:`J \ge 1` *systems watched from 0:*
  :math:`-\infty`, *if some event is not counted from 0; if all are,*
  :math:`- N \log J`.
- *As* :math:`s \to \infty` *(for CoxLewis, each way), for all but*
  ``MusaOkumoto``: *let*
  :math:`d = \sum_i [z^* - z(x_i)] + \sum_k n_k [z^* - \sup_{I_k} z]`. *If*
  :math:`d > 0`:
  :math:`-\infty`. *If* :math:`d = 0` *and every event was counted, each in an interval
  that begins (or ends) at the instant of* :math:`z^*`: :math:`- N \log J`, *with*
  :math:`J` *the systems that were watched at that instant. The curve does it all at
  once. If* :math:`d = 0` *and* :math:`m \ge 1` *failures have that instant for their
  time:* :math:`+\infty`, *as* :math:`m \log s`. *There is no best fit then.*
- ``MusaOkumoto`` *as* :math:`s \to \infty`: *with every system watched from
  after 0, the value at the rate* :math:`c / t`. *With* :math:`J \ge 1` *watched
  from 0:* :math:`-\infty`, *if some event is not counted from 0; if all are,*
  :math:`- N \log J`.

*Proof.* :math:`P` is continuous between the ends. If it is at some :math:`s_0` at
least as high as both limits, either some point is higher than both, and the points
as high as that one are a closed bounded set, on which :math:`P` has a highest
value; or none is, and :math:`s_0` is a highest point. If at no point it is, then
no point is the highest, as :math:`P` comes higher than it near one end.

*The limits at 0.* For all but the power law the integrals converge, as
:math:`g_s \to h` between fixed bounds. For the power law
:math:`\int_0^r t^{s - 1} dt = r^s / s`, and the other integrals tend to
:math:`\log(r / l)`. With :math:`N_0` events counted from 0, :math:`P = N \log s
- N_0 \log s - N \log J + c + o(1)`, with :math:`c = 0` if :math:`N_0 = N`.

*The limits far out.* By Lemma 1 the slope of :math:`P` tends to :math:`-d`. If
that is not 0, :math:`P \to -\infty`. If it is,
the share of a curve's rise after the instant (before it, where :math:`z` rises)
that lies in any interval next to the instant tends to 1, and what the systems not
watched at that instant see, to 0 of that. So :math:`P \to - N \log J`. For a failure at the instant itself the rate
over the integral after (before) it is :math:`s` times a number, but for :math:`1 +
o(1)`, as the integral of :math:`e^{-s |z - z^*|}` over :math:`z` is :math:`1 / s`.

*Musa-Okumoto far out.* :math:`s \, g_s(t) \to 1 / t`, and integrals that do not
begin at 0 converge. One that does is :math:`\log(1 + s r)`, and
:math:`\log(1 + s r) / \log s \to 1`. So with :math:`J \ge 1`
:math:`P = N_0 \log \log s - N \log(J \log s) + c + o(1)`, with :math:`c = 0` if
:math:`N_0 = N`. :math:`\blacksquare`

The condition of the theorem is met, for all but the power law from 0 and CoxLewis,
if the first condition of Theorem 3 holds, with :math:`\mu` over all the
stretches, and :math:`d > 0`: then :math:`P` rises from its first limit, and falls
to :math:`-\infty` at the other end. (For ``MusaOkumoto``: if
:math:`\sum_i x_i + \sum_k n_k (l_k + r_k) / 2 < N \mu`, with :math:`\mu` the mean
time watched, and some system is watched from 0 and some event is not counted from
0.) That is *enough* and not needed. For exact failures ``MusaOkumoto`` has a best
fit at some data whose mean time is a little later than :math:`T / 2`: with one
system watched from 0 to 1 and as many failures close to 0 as to 1,

.. math::

    \frac{P'(s)}{N} \to - \frac{1}{2 (1 + s)} + \frac{1}{s}
    - \frac{1}{(1 + s) \log(1 + s)} = \frac{s}{12} + O(s^2) .

So :math:`P` rises from its limit though the mean time is the middle, and by
continuity where it is just after the middle.

The ceiling
^^^^^^^^^^^

**Theorem 6.** *For each model of this section* :math:`P = C - D` *with* :math:`C`
*and* :math:`D` *convex in the shape (for* ``MusaOkumoto`` *in* :math:`s` *from 0
to 1 over the last time, and beyond in* :math:`1 / s` *). On an interval of shapes
from* :math:`a` *to* :math:`b`, *with the middle* :math:`m`,

.. math::

    P(s) \le \max \left\{ C(a) + D'(m) \frac{b - a}{2} , \;
    C(b) - D'(m) \frac{b - a}{2} \right\} - D(m) .

*Proof.* :math:`C` is the sum of the logs at the failures and of the logs of the
integrals, :math:`D` is :math:`N \log G`. Lemma 1, or Lemma 2 with
:math:`g_s = 1 / (1 + s t)`, and with :math:`1 / (\sigma + t)` for
:math:`\sigma = 1 / s`, says that they are convex. So :math:`C` is below its chord
and :math:`D` above its tangent at :math:`m`. Their difference is below a line,
which is highest at an end. :math:`\blacksquare`

**Theorem 7.** *(The ends.)* *Let* :math:`S > 0`.

1. *If* :math:`\sum_i z(x_i) + \sum_k n_k \sup_{I_k} z \le N E_S^W z`, *then*
   :math:`P(s) \le P(S)` *for* :math:`s \ge S`.
2. *If every event was counted in an interval that begins (ends) at the instant of*
   :math:`z^*`, *with* :math:`J` *systems watched there, the shortest of them over
   the stretch* :math:`W_0`, *then for* :math:`s \ge S`
   :math:`P(s) \le - N \log [J \, q(S)]`, :math:`q(s)` *the share of*
   :math:`\int g_s` *over all times after (before) the instant that lies in*
   :math:`W_0`.
3. *Power law, some system watched from 0, times over the last one. For* :math:`s
   \le S \le 1`, *with* :math:`K` *the counted intervals that begin after 0 and*
   :math:`M` *the events not counted from 0,*

   .. math::

       P(s) \le - \sum_i \log x_i + \max \left\{ 0, S \left( \sum_i \log x_i + \sum_{k \notin K}
       n_k \log r_k \right) \right\} + M \log S
       + \max_{s \in \{0, S\}} \sum_{k \in K} n_k \log \int_{I_k} t^{s - 1} dt
       - N \log \sum_{s_j = 0} e_j^S .

4. *MusaOkumoto,* :math:`\sigma = 1 / s \le S`, *times over the last one, some*
   :math:`J \ge 1` *systems watched from 0, the shortest up to* :math:`e`. *Let*

   .. math::

       u = \frac{N e / (S + e)}{\log(1 + 1 / S) + \frac1J \sum_{s_j > 0}
       \log(e_j / s_j)} , \qquad
       v = S \sum_i \frac{1}{x_i} + S \sum_{k \in K} \frac{n_k}{l_k}
       + \frac{N_0}{\log(1 + r / S)} ,

   *with* :math:`N_0` *the events counted from 0 and* :math:`r` *the least end of
   such an interval. If* :math:`u > v`, *then* :math:`P` *at* :math:`\sigma` *is at
   most that at* :math:`S`. *In any case it is at most*

   .. math::

       - \sum_i \log x_i + \sum_{k \in K} n_k \log \log \frac{r_k}{l_k}
       + N_0 \log \frac{\log(1 + 1 / S)}{\log(1 + e / S)}
       - (N - N_0) \log \log(1 + e / S) - N \log J .

*Proof.* (1) :math:`E_s^{I_k} z \le \sup_{I_k} z` and :math:`E_s^W z \ge E_S^W z`.
So :math:`P' \le 0` from :math:`S` on.

(2) Let :math:`Q(s)` be the integral of :math:`g_s` over all times after the
instant. Each :math:`\int_{I_k} g_s \le Q`, and :math:`G \ge J q Q`. By Lemma 1
:math:`q` rises with :math:`s`: the slope of its log is the mean of :math:`z` over
:math:`W_0` less that over all, and :math:`z` is greatest near the instant.

(3) A failure has :math:`\log g_s(x_i) = s \log x_i - \log x_i`, and the second part does
not depend on :math:`s`. :math:`\int_0^r t^{s - 1} dt = r^s / s`, and :math:`G \ge \sum_{s_j = 0}
e_j^s / s` with :math:`e_j^s \ge e_j^S`, as :math:`e_j \le 1`. The powers of
:math:`s` come to :math:`M \log s \le M \log S`. The terms linear in :math:`s` are
at most the first, and those of :math:`K` are convex in :math:`s`, so highest at an
end.

(4) The slopes in :math:`\sigma`, times :math:`\sigma`. For :math:`-D` it is
:math:`N \sum_j [\sigma / (\sigma + s_j) - \sigma / (\sigma + e_j)] / \sum_j
\log[(\sigma + e_j) / (\sigma + s_j)]`. A system from 0 adds
:math:`e_j / (\sigma + e_j) \ge e / (\sigma + e)` above, and at most
:math:`\log(1 + 1 / \sigma)` below, the others at most :math:`\log(e_j / s_j)`
below. So it is at least :math:`u` with :math:`\sigma` in the place of :math:`S`.
In the same way that of :math:`C` is at least :math:`-v` with :math:`\sigma` in
the place of :math:`S`: for :math:`k \in K` use :math:`\log(1 + y) \ge y / (1 + y)`.
That :math:`u > v` at :math:`S` gives the same at every :math:`\sigma \le S`:
multiply both by the denominator :math:`\Lambda` of :math:`u`. The left side is
then :math:`N e / (\sigma + e)`, which falls with :math:`\sigma`. On the right
:math:`\sigma \Lambda` rises with :math:`\sigma`, and so does
:math:`\Lambda / \log(1 + r / \sigma)`, because
:math:`\log(1 + y) / \log(1 + r y)` falls with :math:`y` for :math:`r \le 1`: the
slope of its log is :math:`[\phi(y) - \phi(r y)] / y`, with :math:`\phi(y) =
y / [(1 + y) \log(1 + y)]`, which falls. So :math:`P` rises up to :math:`S`.

For the second bound take each part at its greatest: :math:`x_i + \sigma \ge x_i`,
:math:`(r_k + \sigma) / (l_k + \sigma) \le r_k / l_k`, and
:math:`G \ge J \log(1 + e / \sigma)`. Of the :math:`N` logs of that, :math:`N_0`
go with the events counted from 0, whose ratio
:math:`\log(1 + 1 / \sigma) / \log(1 + e / \sigma)` rises with :math:`\sigma`, by
the same :math:`\phi`; the others are at most their value at :math:`S`.
:math:`\blacksquare`

*What the code does.* It takes an :math:`S` far enough out, and where the near end
has no value one near enough, for Theorem 7 to give a ceiling below :math:`P` at
the fit. It covers what is between by intervals, closed ones, that begin at 0 where
the limit there is a number. An interval is halved until its ceiling (Theorem 6) is
at most :math:`P` at the fit plus :math:`10^{-6}`, and below :math:`P` at the fit
where it holds a limit. If this ends, no curve is better by more than the greatest
ceiling says: that is ``model.maximum_gap``. It is a proof of existence too, by
Theorem 5. It need not end: where a limit is as good as the fit, for one, it
cannot. Then nothing is said.

.. _growth-rounding:

*What is assumed, and not proven:* that each computed :math:`C`, :math:`D` and
:math:`D'` is off by less than 32 units in the last place of the sum of the sizes of
the terms it is made of. The ceilings are raised by that much. It is the usual
estimate for sums of logs and exponentials of this length, and no interval
arithmetic was used. This is assumed for every cover on this page.

That there is none
^^^^^^^^^^^^^^^^^^

Where the condition of Theorem 2 or 3 fails, the data are refused by it. Elsewhere
a refusal rests on this:

**Theorem 8.** *Let the limit of* :math:`P` *as* :math:`s \to 0` *be a number*
:math:`L`, *and* :math:`H > 0`. *If* :math:`C'(H) < D'(0)`, *then*
:math:`P < L` *on* :math:`(0, H]`. *If besides every interval of a cover of the
shapes from* :math:`H` *on, and the end beyond it, has a ceiling below* :math:`L`,
*there is no best fit.*

*Proof.* :math:`C'` and :math:`D'` rise with :math:`s`. So on :math:`(0, H]`
:math:`P' \le C'(H) - D'(0) < 0`. The rest is Theorem 5. :math:`\blacksquare`

For ``MusaOkumoto`` :math:`P'(0) = 0` is possible: the events' mean time is just
that of a constant rate. That is decided in fractions, and then :math:`P'' < 0` is
shown on :math:`(0, h]`. With :math:`g = 1 / (1 + s t)` the second derivative of
:math:`\log \int g` is :math:`2 E(t^2 g^2) - E(t g)^2`, :math:`E` the mean with the
weights :math:`g`. For times up to 1 and :math:`s \le h`, :math:`g` is between
:math:`1 / (1 + h)` and 1, so each mean is within a factor of :math:`1 + h` of that
at a constant rate, and

.. math::

    P'' \le \sum_i x_i^2
    + \sum_k n_k \left[ 2 (1 + h) M_2^{I_k} - \frac{(M_1^{I_k})^2}{(1 + h)^4}
    \right]
    - N \left[ \frac{2 M_2^{W}}{(1 + h)^3} - (1 + h)^2 (M_1^W)^2 \right] ,

:math:`M_1` and :math:`M_2` the means of :math:`t` and :math:`t^2` at a constant
rate.

Two shapes: InflectionS
-----------------------

The rate is :math:`a b (1 + \psi) e^{-b t} / (1 + \psi e^{-b t})^2` with
:math:`b > 0` and :math:`\psi > -1`. With
:math:`y(t) = e^{b t / 2} + \psi e^{-b t / 2}` it is a multiple of
:math:`1 / y^2`, and :math:`y'' = \beta y` with :math:`\beta = b^2 / 4`. Times are
over the last one, and :math:`s` is the first instant watched.

**Lemma 4.** *Let* :math:`y(u; \beta, \sigma)` *solve* :math:`y'' = \beta y`,
:math:`y(0) = 1`, :math:`y'(0) = \sigma`, *and* :math:`S(u; \beta)` *the same with*
:math:`S(0) = 0`, :math:`S'(0) = 1`. *For every* :math:`u > 0`, :math:`\log y`
*is concave in* :math:`(\beta, \sigma)` *together, and* :math:`\log S` *in*
:math:`\beta`, *over* :math:`\beta, \sigma \ge 0`. *And*
:math:`\int_l^r dt / y^2 = S(r - l) / [y(l) \, y(r)]`.

*Proof.* Take a line :math:`(\beta_0 + w \beta_1, \sigma_0 + w \sigma_1)` through a
point with :math:`\beta_0, \sigma_0 \ge 0`, and
:math:`Y(w) = y(u; \beta_0 + w \beta_1, \sigma_0 + w \sigma_1)`, for complex
:math:`w`. As
:math:`y = \cosh(\sqrt\beta u) + \sigma \sinh(\sqrt\beta u) / \sqrt\beta`,
:math:`Y` is an entire function of order at most :math:`1/2`. Let
:math:`Y(w) = 0`. The solution :math:`v` on :math:`[0, u]` then has
:math:`v(u) = 0`. Multiply :math:`v'' = \beta v` by the conjugate of :math:`v` and
integrate by parts:

.. math::

    \int |v'|^2 + \sigma_0 |v(0)|^2 + \beta_0 \int |v|^2
    + w \left( \sigma_1 |v(0)|^2 + \beta_1 \int |v|^2 \right) = 0 .

The first three terms are real, with a sum above 0. So the bracket is not 0, and it
is real: :math:`w` is real. An entire function of order below 1 is, by Hadamard's
theorem, :math:`Y(0) \prod_k (1 - w / w_k)`, over its zeros, here all real. Between
two neighbouring zeros the log of each factor's size is concave in :math:`w`, and
so is their sum. For :math:`\beta, \sigma \ge 0` :math:`y` is at least 1, so there
is no zero on that part of the line. :math:`S` is the case :math:`v(0) = 0`.

:math:`(S(t - l) / y(t))' = y(l) / y(t)^2`, as
:math:`S'(t - l) y(t) - S(t - l) y'(t)` has the slope 0 and is :math:`y(l)` at
:math:`t = l`. :math:`\blacksquare`

**Lemma 5.** *With* :math:`m = \log \psi`, :math:`L(t) = \log(e^{b t} + e^m)` *is
convex in* :math:`(b, m)`, *and up to a factor that does not depend on* :math:`t`
*the rate is* :math:`\exp(b t - 2 L(t))` *and its integral from* :math:`l` *to*
:math:`r` *is*
:math:`\exp(b l - L(l) - L(r)) \, (e^{b (r - l)} - 1) / b`. *The log of the last
factor is convex in* :math:`b`.

*Proof.* :math:`L` is the log of a sum of exponentials of linear functions. The
last factor is :math:`\int_0^{r - l} e^{b y} dy`. The integral is seen by
differentiating. :math:`\blacksquare`

**Theorem 9.** *(The limits, a complete list.)* *Every curve of the model is in one of
two charts: the early one,* :math:`(\beta, \sigma)` *with* :math:`\beta > 0`,
:math:`0 \le \sigma`, *and* :math:`\sigma < \sqrt\beta \coth(\sqrt\beta s)`,
*which has all* :math:`\psi \le 1`; *and the late one,* :math:`(b, m)` *with*
:math:`b > 0, m \ge 0`. *A sequence of curves along which no subsequence tends to
a curve of the model has one along which*

1. :math:`\beta \to 0`, *with* :math:`\sigma` *bounded: the rate tends to*
   :math:`1 / (1 + \sigma (t - s))^2`, *constant for* :math:`\sigma = 0`;
2. :math:`\sigma \to \sqrt\beta \coth(\sqrt\beta s)`, :math:`s > 0`:
   :math:`\psi \to -1`, *the rate* :math:`1 / \sinh^2(b t / 2)`; *or, with*
   :math:`\beta \to 0` *too,* :math:`1 / t^2`;
3. :math:`\sigma \to \infty`, :math:`s = 0`, :math:`\beta` *bounded: everything at
   the time 0;*
4. :math:`m \to \infty`, :math:`b` *bounded: an exponentially rising rate*
   :math:`e^{b t}`;
5. :math:`b \to \infty`.

*There is a best fit if some curve is more likely than the upper limit of* :math:`P`
*along each of these.*

*Proof.* :math:`\psi \le 1` is :math:`y'(0) \ge 0`, at the time 0, and then
:math:`y' \ge 0` at :math:`s` too, as :math:`y'' > 0` where :math:`y > 0`. And
:math:`y(0) > 0`, at the time 0, is
:math:`\cosh(\sqrt\beta s) > \sigma \sinh(\sqrt\beta s) / \sqrt\beta`. With
:math:`\psi \ge 1`, :math:`m \ge 0`. In a chart, a sequence with :math:`b` bounded
and the second number bounded has a limit in the closed chart, which is a curve of
the model or on the edge: 1 or 2, or in the late chart :math:`b = 0` with
:math:`m` bounded, a constant rate. The others are 3, 4 and 5. The second statement
is the argument of Theorem 5. :math:`\blacksquare`

A late chart with :math:`b \to 0` and :math:`m` bounded is among 1: a constant rate.

*Peaks:* the likelihood can have more than one, as for ``GoelOkumoto``; the most is
not known. By Khovanskii's theorem the set where both slopes are 0 has a number of
separate pieces that is bounded in terms of the number of rows. *An exact condition on
the data* in plain words is not known. Theorem 9 is one that a computation decides.
This one is enough:

**Theorem 9a.** *Let every system be watched from 0, and the failures have known times,
two of them different and none 0. Let* :math:`L_1` *be the greatest* :math:`P` *of the
rates* :math:`1 / (1 + \sigma t)^2`, :math:`\sigma \ge 0`, *and* :math:`L_2` *that of
the rates* :math:`e^{b t}`, :math:`b > 0`. *There is a best fit if one of these holds:*

- :math:`L_1 \ge L_2`, *and at a* :math:`\sigma` *that gives* :math:`L_1`,
  *with* :math:`G(t) = t^2 (3 + \sigma t) / [6 (1 + \sigma t)]`,

  .. math::

      2 \sum_i G(x_i) < N \, \frac{\sum_j F(e_j) \left[ G(e_j) - e_j^2 / 6 \right]}
      {\sum_j F(e_j)} , \qquad F(t) = \frac{t}{1 + \sigma t} ;

- :math:`L_2 > L_1`, *and at a* :math:`b` *that gives* :math:`L_2`,

  .. math::

      2 \sum_i e^{b x_i} < N \, \frac{\sum_j (e^{b e_j} - 1) (e^{b e_j} + 1)}
      {\sum_j (e^{b e_j} - 1)} .

*In words: at the best of the limits, the failures' mean of* :math:`G(t)` *(of*
:math:`e^{b t}` *) is below the one that the limit itself expects.* (The right sides are
that, times :math:`2 N`.) For one system watched to :math:`T` whose best
limit is a constant rate the first says that the failures' mean square time is below
:math:`T^2 / 3`: they are bunched about the middle.

*Proof.* Every failure is in the longest stretch, from 0 to some :math:`e`. In the
proof of Theorem 11, part 1, take that stretch for every one of them: :math:`G` is at
least the integral over it, so the bound holds with :math:`w_i = e` and with
:math:`d_i(\nu)` the distance of :math:`x_i` from the point :math:`\nu'` of
:math:`[0, e]` that is nearest to :math:`\nu`. That is one point for all, so the sum of
the :math:`d_i` is at least the distance of two different failure times, and
:math:`P \to -\infty` for steep curves. As some event is not counted from 0, so it does
for :math:`\sigma \to \infty` (part 3).
With :math:`s = 0` there is no edge :math:`\psi = -1` but at :math:`\sigma \to
\infty`. So the limits are the two kinds of rates named, and it is enough that some curve
is above the greater of :math:`L_1` and :math:`L_2`. From the point :math:`\beta = 0` with
that :math:`\sigma` go to :math:`\beta > 0`. There :math:`\partial C / \partial \beta =
t^2 / 2` and :math:`\partial S / \partial \beta = t^3 / 6`, so :math:`\partial \log y /
\partial \beta = G(t)` and :math:`\partial \log S / \partial \beta = t^2 / 6`. The
integral up to :math:`e_j` is :math:`S / y = F(e_j)` at :math:`\beta = 0`. So
:math:`\partial P / \partial \beta` is the right side less the left, and above 0. From
the rate :math:`e^{b t}` go to :math:`q = 1 / \psi > 0`: a failure has the slope
:math:`-2 e^{b x}`, and the integral up to :math:`e_j`, in proportion to
:math:`e^{b e_j} - 1`, has :math:`-(1 + e^{b e_j})`. :math:`\blacksquare`

**Theorem 10.** *(The ceiling.)* *On a triangle of either chart* :math:`P` *is at most
the highest of three numbers, made as follows. The log of the rate at a failure,
and of its integral over an interval, is a convex function plus a concave one (Lemma
5, or 4). Its upper plane is the plane through the corners of the first plus the
tangent plane at the middle of the second; its lower plane, the tangent plane of the
first plus the plane through the corners of the second. Add up the upper planes of
the events. Take off* :math:`N` *times the tangent plane at the middle of the log
of the sum, over the stretches, of the exponentials of the lower planes. The
numbers are the values of the result at the corners.*

*Proof.* A convex function is below the plane through the corners and above its
tangent plane, a concave one the other way. So the planes are above and below. The
log of a sum of exponentials of planes is convex, and so above its tangent plane.
A plane is highest at a corner. :math:`\blacksquare`

**Theorem 11.** *(Beyond the charts' covered parts.)*

1. *Steep curves.* *Let the event* :math:`i` *be at* :math:`x_i`, *or from*
   :math:`l_i` *to* :math:`r_i`, *in its own system's stretch, of the width*
   :math:`w_i`. *For a time* :math:`\nu` *let* :math:`d_i(\nu)` *be its distance
   from the point of that stretch that is nearest to* :math:`\nu`. *With*
   :math:`c_i(b) = \max\{4, 1 / (1 - e^{-b l_i})\} / (1 - e^{-b w_i / 2})`
   *(* :math:`l_i = x_i` *for a failure), every curve with this* :math:`b` *has*

   .. math::

       P \le \sup_\nu \left[ \sum_{\text{timed}} \left( \log b + \log c_i
       - b d_i(\nu) \right) + \sum_{\text{counted}} n_i \min \left( 0,
       \log c_i - b d_i(\nu) \right) \right] ,

   *and the right side does not rise with* :math:`b` *from* :math:`B` *on, if*
   :math:`B \inf_\nu \sum_{\text{timed}} d_i(\nu)` *is at least the number of
   timed failures.*

2. *Late curves.* *If* :math:`m \ge b + M`, *then* :math:`P` *is at most that of
   the rate* :math:`e^{b t}` *plus* :math:`2 N \log(1 + e^{-M})`.

3. *Early curves.* *Let* :math:`J \ge 1` *systems be watched from* :math:`s = 0`,
   *the shortest up to* :math:`e`, *and* :math:`N'` *events not be counted from 0.
   For* :math:`\sigma \ge \Sigma` *and* :math:`\beta \le \beta_1`

   .. math::

       P \le - 2 \sum_i \log x_i + \sum_{l_k > 0} n_k \log \left( \frac{1}{l_k}
       - \frac{1}{r_k} \right) + N \log \left( 1 + \frac{\sqrt{\beta_1}
       \coth(\sqrt{\beta_1} e)}{\Sigma} \right) - N \log J - N' \log \Sigma .

*Proof.* (1) Let :math:`\psi > 0` and :math:`\nu = \log(\psi) / b`. The rate is a
multiple of :math:`4 / (e^{z / 2} + e^{-z / 2})^2`, :math:`z = b (t - \nu)`, which
is between :math:`e^{-|z|}` and :math:`4 e^{-|z|}`. Let :math:`\nu'` be the point of
the event's stretch nearest to :math:`\nu`. For :math:`t` in the stretch
:math:`|t - \nu| = |t - \nu'| + |\nu' - \nu|`. The stretch has at least
:math:`w_i / 2` on one side of :math:`\nu'`, so the integral over it is at least
:math:`e^{-b |\nu' - \nu|} (1 - e^{-b w_i / 2}) / b`. Divide: a failure adds at most
:math:`\log b + \log c_i - b d_i`. A counted event has a share of at most 1, and,
where :math:`d_i > 0`, of at most the integral of the same bound beyond
:math:`d_i`. As :math:`G` is at least the integral over the event's own stretch,
the sum is a bound of :math:`P`.

Let :math:`-1 < \psi \le 0` and :math:`q = -\psi`. With :math:`y = e^{b t / 2} -
q e^{-b t / 2}` and a stretch from :math:`l` to :math:`r = l + w`, the rate at
:math:`x` over the integral is
:math:`y(l) y(r) b / [2 y(x)^2 \sinh(b w / 2)]`. As
:math:`1 - q e^{-b t}` rises with :math:`t`,
:math:`y(l) / y(x) \le e^{-b (x - l) / 2}` and
:math:`y(r) / y(x) \le e^{b (r - x) / 2} / (1 - e^{-b x})`. The product is at most
:math:`b e^{-b (x - l)} / [(1 - e^{-b w}) (1 - e^{-b x})]`, which is the bound with
:math:`\nu = l`; the nearest point of the stretch to :math:`\nu = 0` is :math:`l`.
For a counted event, integrate from :math:`l_i` on.

The :math:`c_i` fall as :math:`b` grows. The rest has, for each :math:`\nu`, the
slope (number timed) :math:`/ b - \sum d_i(\nu)` in :math:`b`, or less.

(2) The rate is :math:`e^{b t - 2 m} (1 + e^{b t - m})^{-2}`, and
:math:`e^{b t - m} \le e^{-M}` for :math:`t \le 1`. So it is between
:math:`(1 + e^{-M})^{-2}` and 1 times :math:`e^{b t - 2 m}`. The first is used in
:math:`G` and the second at the events.

(3) With :math:`y = C + \sigma S \ge \sigma S` and :math:`S(t) \ge t`, a failure adds
at most :math:`- 2 \log(\sigma x_i)`. An interval from :math:`l_k > 0` has
:math:`\int y^{-2} \le \sigma^{-2} \int S^{-2} \le \sigma^{-2} (1 / l_k - 1 /
r_k)`. One from 0 has :math:`S / y \le 1 / \sigma`. And
:math:`G \ge J S(e) / y(e) = J / (\sigma + \sqrt\beta \coth(\sqrt\beta e))`, where
the last term rises with :math:`\beta`. The powers of :math:`\sigma` are
:math:`-2` for :math:`N'` events and :math:`-1` for the rest, and :math:`+N`.
:math:`\blacksquare`

The rate :math:`e^{b t}` is that of a ``CoxLewis``, and is covered by Theorems 6 and
7. So the two charts are left with bounded parts, which triangles cover as the
intervals did above. An event that is a failure at the only time at which all can
have happened, and others like it, make the bound in part 1 useless; then the code
says nothing. With :math:`s > 0` the same cover includes the edge
:math:`\psi = -1`, which has no curve of the model: a ceiling there is below the
fit, or nothing is said.

**Theorem 12.** *(No best fit.)* *Let* :math:`L` *be the greatest value of* :math:`P`
*at* :math:`\beta = 0` *and for the exponentially rising rates. Let every curve be in
one of finitely many regions, and for each region one of these be shown:* :math:`P <
L` *all over it; or* :math:`\partial P / \partial \beta < 0` *all over it; or, with*
:math:`q = 1 / \psi`, :math:`\partial P / \partial q < 0` *all over it, at a fixed*
:math:`b`. *Then there is no best fit.*

*Proof.* A curve of the first kind is not the best, as :math:`P` comes as near to
:math:`L` as one likes. The curves of the model are an open set in :math:`(\beta,
\sigma)`, and in :math:`(b, q)`. So near one of the second or third kind there is a
curve with a little less :math:`\beta`, or :math:`q`, and a higher :math:`P`.
:math:`\blacksquare`

The bounds are those of each part at two corners. For :math:`\beta`:
:math:`\partial \log y / \partial \beta` falls with :math:`\beta`, by Lemma 4. It
falls with :math:`\sigma` too: with :math:`y = C + \sigma S`,
:math:`\partial_\beta \partial_\sigma \log y = \partial_\beta (S / y) = - (S / y)^2 \,
\partial_\beta (C / S)`, and :math:`C / S = \sqrt\beta \coth(\sqrt\beta u)`
rises with :math:`\beta`. The slope of
:math:`\log S` falls with :math:`\beta`. For :math:`q`: a failure has
:math:`-2 e^{b x} / (1 + q e^{b x})`, an integral
:math:`- \sum e^{b t} / (1 + q e^{b t})` over its two ends, and
:math:`e^{b t} / (1 + q e^{b t})` rises with :math:`b` and falls with :math:`q`.

A change at a time: ChangePoint
-------------------------------

One system is watched from :math:`s` to :math:`T`, and its failures have known
times. Up to :math:`\tau` the model is ``GoelOkumoto`` or ``CoxLewis``, and after it
the clock runs at another pace. The rate is a multiple of :math:`e^{-b t}` before
and falls by :math:`c = b \cdot` ratio in every unit of time after. There are
:math:`n_1 \ge 1` failures up to :math:`\tau` and :math:`n_2 \ge 1` after it,
:math:`n` in all. With :math:`v = b (\tau - s) + c (T - \tau)`,
:math:`A_1 = \sum (\min(x_i, \tau) - s)` and :math:`A_2 = \sum_{x_i > \tau} (x_i -
\tau)`, the log-likelihood at the best scale is, but for :math:`n \log n - n`,

.. math::

    P = n_1 \log b + n_2 \log c - b A_1 - c A_2 - n \log(1 - e^{-v}) .

**Theorem 13.** *For fixed* :math:`b, c > 0`, *P is convex in* :math:`\tau` *between
two failures. So over all changes in a stretch between two failures, it is no higher
than at the greater of its two ends: just after the first failure (at it, as a
failure at* :math:`\tau` *counts before the change) and, as a limit, just before the
second.*

*Proof.* There :math:`n_1` and :math:`n_2` stay as they are, and :math:`A_1`,
:math:`A_2` and :math:`v` are linear in :math:`\tau`. :math:`-\log(1 - e^{-v})` has
the second derivative :math:`e^{-v} / (1 - e^{-v})^2 > 0`. For a rate that rises
:math:`-\log(e^v - 1) = -v - \log(1 - e^{-v})` is in its place, and for a constant one
:math:`-\log v`: both are convex. :math:`\blacksquare`

SurPyval takes the last number below the failure for "just before". In exact
numbers the best is then approached and not reached, if it is at such an end.

**Theorem 14.** *Put* :math:`b (\tau - s) = v p`, :math:`c (T - \tau) = v (1 - p)`,
:math:`a_1 = A_1 / (\tau - s)`, :math:`a_2 = A_2 / (T - \tau)`. *At a given*
:math:`\tau` *the highest* :math:`P` *over* :math:`p` *is, but for a constant,*
:math:`h(v) + n w(v)` *with*

.. math::

    h(v) = \max_{0 < p < 1} \left[ n_1 \log p + n_2 \log(1 - p)
    - v (p a_1 + (1 - p) a_2) \right] , \qquad
    w(v) = - \log \frac{1 - e^{-v}}{v} ,

:math:`h` *convex and* :math:`w` *concave in* :math:`v \ge 0`. *From*
:math:`V = n / \min(a_1, a_2)` *on it falls.*

*Proof.* The terms :math:`n \log v` from the first two logs and from :math:`w`
cancel as written. :math:`h` is the highest of functions that are linear in
:math:`v`; the maximum is reached, as both counts are at least 1, at one
:math:`p`, as the bracket is strictly concave. :math:`(1 - e^{-v}) / v = \int_0^1
e^{-v y} dy` is log-convex, by Lemma 1. The slope of :math:`h` is
:math:`-(p a_1 + (1 - p) a_2) \le - \min(a_1, a_2)`, and that of :math:`w` is
:math:`1 / v - 1 / (e^v - 1) < 1 / v`. :math:`\blacksquare`

**Theorem 15.** *At a given* :math:`\tau`, *and over all* :math:`\tau` *between the
failures that are allowed (its limits just before a failure included):*

- *CoxLewis has a best fit at a given* :math:`\tau` *if and only if some failure is
  before* :math:`\tau` *itself. (One at* :math:`\tau` *counts before the change, and
  if all early ones are there the likelihood has no upper bound.) Over many times it
  has one if this holds at each, and if at each limit just before a failure some
  failure is later than that one.*
- *GoelOkumoto, if at each limit just before a failure some failure is later than that
  one: if and only if some* :math:`P` *with* :math:`v > 0` *is at least as high as the
  greatest* :math:`P` *at* :math:`v = 0`, *that of a constant rate that changes. (At a
  given* :math:`\tau` *nothing is asked. Without it* :math:`P` *has no upper bound at
  that limit: it rises as* :math:`n_2 \log v`.*) It is enough that at the best such change*
  :math:`n_1^2 u_1 + n_2^2 u_2 < (n_1^2 + n_2^2) / 2`, *with* :math:`u_1` *and*
  :math:`u_2` *how far on average the failures are through their part of the time
  watched, from 0 to 1.*

*Proof.* By Theorems 13 and 14 there are finitely many continuous functions of
:math:`v` on :math:`[0, V]`, each with a highest point, if :math:`a_1` and
:math:`a_2` are above 0. With :math:`u_1` and :math:`u_2` as in the statement,
:math:`a_1 = n_1 u_1 + n_2` and :math:`a_2 = n_2 u_2`. The first is above 0, and the
second is, as some failure is after :math:`\tau`; at a limit just before a failure, by
the hypothesis. (If :math:`a_2 = 0`, take :math:`p = n_1 / (v a_1)` in the bracket of
:math:`h`: :math:`P` is :math:`n_2 \log v` and a bounded part.) For CoxLewis with a rate that falls
:math:`v = 0` is :math:`\beta = 0`, a constant rate with a change, which the model
has. With one that rises, :math:`P` has the same form with :math:`n - a_1` and
:math:`n - a_2` in the place of :math:`a_1` and :math:`a_2`, because
:math:`\log(e^v - 1) = v + \log(1 - e^{-v})`. Now :math:`n - a_2 = n_1 + n_2 (1 -
u_2) > 0`, and :math:`n - a_1 = n_1 (1 - u_1)` is above 0 if some early failure is
before :math:`\tau`. If none is, take :math:`1 - p = n_2 / [v (n - a_2)]` in the
bracket of :math:`h`: it is :math:`-n_2 \log v` and a bounded part, while
:math:`n w(v)` is :math:`n \log v` and a part that tends to 0. So :math:`P` is
:math:`n_1 \log v` and a bounded part, without an upper bound.

For GoelOkumoto :math:`v = 0` needs :math:`a = \infty`, so it is a limit, and the
argument of Theorem 5 holds. At :math:`v = 0` the best :math:`p` is :math:`n_1 / n`
and the slope is :math:`n / 2 - (n_1 a_1 + n_2 a_2) / n`, which is above 0 exactly
under the condition. :math:`\blacksquare`

An estimated ``tau`` asks for failures at three different times on each side of the
change, so the conditions of both then hold.

*The ceiling* is Theorem 6 with :math:`h` for :math:`C` and :math:`-n w` for
:math:`D`, on intervals of :math:`v` from 0 to :math:`V`, for each of the times.
*That there is none* is Theorem 8. *Peaks:* a convex function plus a concave one can
have several, and over :math:`\tau` there is one or more for each stretch. The most
at a given :math:`\tau` is not known. *Convergence* over :math:`\tau` is false, as
:math:`P` jumps at each failure; every stretch is searched.

*YamadaDelayedS and RayleighDefects.* Let :math:`k` be 1 for the first and 2 for the
second, and :math:`w(v) = v e^{-v^k / k}`. The rate is a multiple of :math:`b \, w(b x)`
up to :math:`\tau`, and of :math:`c \, w(b \tau + c (x - \tau))` after it. No failure is at
the time 0. Put

.. math::

    b = \rho \, \frac{1 - p}{\tau} , \qquad c = \rho \, \frac{p}{T - \tau} , \qquad
    r = \frac{\rho^k}{k} , \qquad 0 < p < 1 , \; r > 0 .

The clock then ends at :math:`\rho`, and a failure is at :math:`\rho z_i`, with
:math:`z_i = (1 - p) x_i / \tau` before the change and :math:`z_i = 1 - p + p (x_i -
\tau) / (T - \tau)` after it. With :math:`\sigma = (1 - p) s / \tau` the log-likelihood at
the best scale is, but for what does not depend on :math:`p` and :math:`r`,

.. math::

    P(r, p) = 2 n_1 \log(1 - p) + n_2 \log p + \sum_{x_i > \tau} \log z_i
    - r \sum_i z_i^k - n \log \int_\sigma^1 z e^{-r z^k} dz .

(The powers of :math:`\rho` are 2 for each failure, before the change from :math:`b^2`
and after it from :math:`c` and :math:`v`, and :math:`-2 n` from the integral.) At
:math:`r = 0` it is that of a rate in proportion to time that changes its pace, which
no parameters have, as the scale would be infinite.

**Theorem 15a.** *Let* :math:`n_1, n_2 \ge 1`, *and let some failure be later than every*
:math:`\tau` *considered. Let* :math:`P` *stand for the whole log-likelihood at the best
scale, with what depends on* :math:`\tau` *alone:* :math:`\sum_{x_i \le \tau} \log x_i -
2 n_1 \log \tau - n_2 \log(T - \tau)`. *Over the changes from just after one failure to just before the
next, both ends counted in, and all* :math:`p` *and* :math:`r \ge 0`, :math:`P` *has a
highest value, and it is reached at one of the two ends.*

*Proof.* *It is reached.* The terms in :math:`\tau` alone are finite and continuous over
the closed stretch. Let :math:`p`, :math:`r` leave every closed bounded part of
:math:`0 < p < 1`, :math:`r \ge 0`. The part :math:`- r \sum z_i^k - n \log \int` is at
most :math:`C + 2 n \log(1 + r) - r (\sum_i z_i^k - n \sigma^k)`, as :math:`1 - \sigma` is
at least a number above 0. No :math:`z_i` is below :math:`\sigma`, and the latest
failure's is above it by an amount that is above 0 for all :math:`p` from 0 to 1 and all
:math:`\tau` considered: it is linear in :math:`p`, :math:`1 - s / \tau` at :math:`p = 0` and
:math:`(x - \tau) / (T - \tau)` at :math:`p = 1`. So the part is at most a constant, and tends to
:math:`-\infty` as :math:`r \to \infty`. The other terms are at most 0, and tend to
:math:`-\infty` as :math:`p` goes to 0 or 1. So :math:`P \to -\infty`.

*It is reached at an end.* Let the highest point be at a :math:`\tau` between them. Take
:math:`b`, :math:`c` and :math:`\tau` for the coordinates, with :math:`w(v) = v` if
:math:`r = 0`. (Then the likelihood is the same for all :math:`b`, :math:`c` with one
ratio. The point is the highest of those with :math:`r = 0` too, and what follows is said
within these.) If :math:`b = c` there is no change, and the value is the same at every
:math:`\tau`, the ends too. Let :math:`b \ne c`. Write :math:`h(v)` for the slope
:math:`1 / v - v^{k - 1}` of :math:`\log w` (:math:`1 / v` for :math:`r = 0`), which falls,
:math:`v_i` for the failures' places on the clock, :math:`V` for its end, :math:`M` for the
integral of :math:`w` from :math:`b s` to :math:`V`, and :math:`g = n w(V) / M`. The slopes
in :math:`\tau` and in :math:`\log b` are 0:

.. math::

    (b - c) \Big[ \sum_{x_i > \tau} h(v_i) - g \Big] = 0 , \qquad
    \sum_{x_i \le \tau} \left[ 1 + v_i h(v_i) \right] + b \tau \sum_{x_i > \tau} h(v_i)
    = g \, b \tau - \frac{n \, w(b s)}{M} \, b s .

By the first the sum of the late :math:`h` is :math:`g > 0`. Put into the second, it
leaves :math:`\sum_{x_i \le \tau} [1 + v_i h(v_i)] \le 0`. But some late :math:`h` is above 0,
and the early :math:`v_i` are less, so their :math:`h` are above 0 as well, and every term
is above 1. That is a contradiction. :math:`\blacksquare`

**Theorem 15b.** *(The ceiling.)* *At a given* :math:`\tau`:

1. *for every* :math:`p` *P is concave in* :math:`r`;
2. *for every* :math:`r` *it is a concave function of* :math:`p` *less a concave one,*
   :math:`n \log \int_\sigma^1 z e^{-r z^k} dz`;
3. *let* :math:`a \le p \le b`, :math:`m = (a + b) / 2`, *and* :math:`r_m \ge 0`. *Let the
   slope of P in r at* :math:`r_m` *be from* :math:`g_-` *to* :math:`g_+` *for these*
   :math:`p`, *let it be below 0 for all of them at* :math:`r_h > r_m`, *and above 0 for all
   of them at* :math:`r_l < r_m`, *or* :math:`r_l = 0`. *Then for these* :math:`p` *and
   every* :math:`r \ge 0` :math:`P(r, p)` *is at most the higher of the values at a and b
   of the tangent at m of the concave part of* :math:`P(r_m, \cdot)` *plus the other part,
   and*

   .. math::

       \max \left\{ 0, \; g_+ (r_h - r_m) , \; - g_- (r_m - r_l) \right\}

   *more.*

*There is a best fit if and only if some* :math:`P(r, p)` *with* :math:`r > 0` *is at least
as high as every* :math:`P(0, p)`, *some failure being after* :math:`\tau`. *It is enough
that at the best p for r = 0 the failures' mean of* :math:`z^k` *is below*
:math:`2 (1 - \sigma^3) / [3 (1 - \sigma^2)]` *(Yamada) or* :math:`(1 + \sigma^2) / 2`
*(Rayleigh), what that limit expects.*

*Proof.* (1) A linear function less the log of an integral of exponentials in :math:`r`,
which is convex (Lemma 1).

(2) :math:`\log(1 - p)`, :math:`\log p` and the :math:`\log z_i` are concave, and so is
:math:`- z_i^k`, as :math:`z_i` is linear in :math:`p`. The density :math:`z e^{-r z^k}` is
log-concave, so its integral from :math:`\sigma` to 1 is log-concave in :math:`\sigma` (as in
the proof of Lemma 3, seen from the other side), which is linear in :math:`p`.

(3) At :math:`r_m` the concave part is below its tangent, and minus the log of the integral
is below its chord. The sum of the two is a line, highest at an end. For a given :math:`p`
the best :math:`r` is between :math:`r_l` and :math:`r_h`, by (1). From :math:`r_m` to it
:math:`P` gains at most its slope at :math:`r_m` times the way, again by (1).

*Existence.* By the first part of the proof of Theorem 15a the points as good as a given
one are closed and bounded, with :math:`r = 0` counted in. The rest is the argument of
Theorem 5. The slope in :math:`r` at 0 is :math:`n` times the mean of :math:`z^k` with the
weights :math:`z` from :math:`\sigma` to 1, less :math:`\sum z_i^k`. :math:`\blacksquare`

The code covers :math:`p` from 0 to 1 at both ends of every stretch between failures that
is allowed. The slopes in :math:`r` over a range of :math:`p` are bounded by the ends of
:math:`\sigma`, as the mean of :math:`z^k` rises with it, and by the least and the greatest of
:math:`\sum z_i^k`, which is linear or quadratic in :math:`p`. A range in which :math:`r = 0`
can be the best has to be below the fit. *That there is none* is said where every range
is either below the greatest :math:`P(0, p)` or has a slope in :math:`r` at 0 that is nowhere
above 0: there each curve is below the limit with its own :math:`p`.

A fit with ``tau`` given is proven as it is made for GoelOkumoto and CoxLewis. For the
other two, and wherever ``tau`` is estimated, ``maximum_check()`` makes the proof.

For the other models with ``tau`` estimated nothing is proven here.

LittlewoodVerrall
-----------------

The gaps :math:`t_1, \dots, t_n`, :math:`n \ge 2`, are followed by the time
:math:`t_{n + 1} \ge 0` since the last failure. The gap :math:`i` has the density
:math:`\alpha \psi_i^\alpha / (t + \psi_i)^{\alpha + 1}`, with :math:`\alpha > 0`
and :math:`\psi_i > 0` linear in a known :math:`g_i` that rises from
:math:`g_1 = 0` to :math:`g_{n + 1} = 1`.

**Theorem 16.** *If a gap is 0 the likelihood has no upper bound.*

*Proof.* Let :math:`k \ge 1` of the gaps be 0. Put every :math:`\psi_i =
\varepsilon` and :math:`\alpha < k / n`, fixed. As :math:`\varepsilon \to 0` a gap
of 0 has the density :math:`\alpha / \varepsilon`. The others, and the time since
the last failure, have at least a constant times :math:`\varepsilon^\alpha`: there
are at most :math:`n - k + 1 \le n` of them. The product is at least a constant times
:math:`\varepsilon^{n \alpha - k} \to \infty`. :math:`\blacksquare`

Now let every gap be above 0. Over :math:`\alpha` the log-likelihood is highest at
:math:`n / \sum_{i \le n + 1} \log(1 + t_i / \psi_i)`. Let :math:`c` be the mean gap,
measure times in it, and let :math:`x_0 : x_1 : x_2 = \psi_1 : \psi_{n + 1} : c`
with :math:`x_0 + x_1 + x_2 = 1`. With :math:`m_i = x_0 (1 - g_i) + x_1 g_i` what is
left is, but for a constant,

.. math::

    P(x) = - \sum_{i \le n} \log(m_i + x_2 t_i) - n \log A(x) , \qquad
    A(x) = \sum_{i \le n + 1} \int_0^{t_i} \frac{du}{m_i + x_2 u} .

**Theorem 17.** *The models are the points of the triangle with* :math:`x_0`,
:math:`x_1`, :math:`x_2` *above 0. At its edges:*

- :math:`x_2 = 0`: *the limit as* :math:`\alpha \to \infty`, *exponential gaps with
  means in proportion to* :math:`m_i`; :math:`P` *is continuous there where*
  :math:`x_0, x_1 > 0`.
- :math:`x_0 = 0` *(with both corners)*: :math:`P \to -\infty`.
- :math:`x_1 = 0`, :math:`x_0 > 0`: :math:`P \to -\infty` *if* :math:`t_{n + 1} > 0`.
  *If it is 0,* :math:`P` *is continuous there: the limit of a* :math:`\psi` *that
  falls to 0 at the next gap.*

*So there is a best fit if and only if some model is at least as likely as every
point of the first side and, where no time has passed since the last failure, of
the last.*

*Proof.* :math:`A` is infinite exactly where some :math:`m_i = 0` with
:math:`t_i > 0`. That is :math:`m_1` for :math:`x_0 = 0` and :math:`m_{n + 1}` for
:math:`x_1 = 0`. Elsewhere all is continuous. As :math:`x` comes to a point with
:math:`x_0 = 0`, :math:`A \to \infty`, and the first sum stays bounded above unless
some :math:`m_i + x_2 t_i \to 0`. For :math:`i > 1` that would need
:math:`x_1, x_2 \to 0` too, but the three have the sum 1. For :math:`i = 1` it is
the corner :math:`x_1 = 1`. There let :math:`r = x_0 + x_2 t_1`. As
:math:`A \ge t_1 / r`,

.. math::

    P \le (n - 1) \log r - n \log t_1 - \sum_{1 < i \le n} \log(x_1 g_i)
    \to -\infty .

For :math:`x_1 = 0`, with :math:`x_0 > 0`, the first sum is bounded:
:math:`m_i \ge x_0 (1 - g_i) > 0` for :math:`i \le n`. The triangle is closed and
bounded, and the last statement is the argument of Theorem 5.
:math:`\blacksquare`

**Theorem 18.** *(The ceiling.)* *Both* :math:`-\log(m_i + x_2 t_i)` *and*
:math:`\log A` *are convex in* :math:`x`. *So on a triangle* :math:`P` *is at most
the highest, over its corners, of the first sum's value there less* :math:`n`
*times the tangent plane of* :math:`\log A` *at the middle.*

*Proof.* Minus the log of a linear function is convex, so :math:`1 / (m_i + x_2 u)`
is log-convex, and by the Cauchy-Schwarz step of Lemma 2 so is the sum of its
integrals. :math:`\blacksquare`

The corner :math:`x_1 = 1` is cut off by the bound in the proof of Theorem 17. The
rest is covered by triangles, each halved until its ceiling is at most :math:`P` at
the fit plus :math:`10^{-6}`, and below it where the triangle meets an edge that is a
limit.

**Theorem 19.** *(No best fit.)* *From a point of the side* :math:`x_2 = 0` *with the*
:math:`m_i` *go along the line to the corner* :math:`x_2 = 1`. *The* :math:`m_i`
*stay as they are, to a scale. With* :math:`h = x_2 / (x_0 + x_1)` *the slope of*
:math:`P` *is, all the way from 0 to* :math:`h`, *at most*

.. math::

    - \sum_{i \le n} \frac{t_i}{m_i + h t_i}
    + n \, \frac{\sum_{i \le n + 1} t_i^2 / (2 m_i^2)}
    {\sum_{i \le n + 1} t_i / m_i} .

*Where this is below 0,* :math:`P` *there is below its value on the side. If the
rest of the triangle has ceilings below the highest value on the side, there is no
best fit.*

*If no time has passed since the last failure, go in the same way from a point of the
side* :math:`x_1 = 0` *to the corner* :math:`x_1 = 1`. *With* :math:`w = x_2 / (x_0 +
x_2)`, :math:`\mu_i = (1 - w) (1 - g_i)` *and* :math:`h = x_1 / (x_0 + x_2)` *the slope
is at most*

.. math::

    - \sum_{i \le n} \frac{g_i}{\mu_i + w t_i + h g_i}
    + n \, \frac{\sum_{i \le n} g_i t_i / [\mu_i (\mu_i + w t_i)]}
    {\sum_{i \le n} \log(1 + w t_i / \mu_i) / w} ,

*and the same holds, the highest value on the two sides in the place of that on the
first.*

*Proof.* Both slopes are of a convex function: of the first sum of :math:`P`, whose slope
rises, so that up to :math:`h` it is at most that at :math:`h`; and of :math:`\log A`,
which is convex by Theorem 18, so that :math:`-A' / A` is greatest at 0. There, on the
first line, :math:`A = \sum t_i / m_i` and :math:`-A' = \sum_i \int_0^{t_i} u \, du /
m_i^2`. On the second :math:`A = \sum_i \int_0^{t_i} du / (\mu_i + w u)` and
:math:`-A' = \sum_i \int_0^{t_i} g_i \, du / (\mu_i + w u)^2`, and :math:`\mu_i > 0` for
:math:`i \le n`. A point with a slope below 0 all the way from the side is below the
value there. :math:`\blacksquare`

On a triangle the code takes each term at the least or the greatest of the
:math:`m_i`, or of the :math:`\mu_i` and :math:`w`, that the triangle has.

**Theorem 19a.** *(Enough for a best fit.)* *Let time have passed since the last failure. Let*
:math:`m_i` *be the means, linear in* :math:`g_i`, *of the most likely exponential gaps,
so that* :math:`\sum_{i \le n + 1} t_i / m_i = n`. *There is a best fit if*

.. math::

    \sum_{i \le n + 1} (t_i / m_i)^2 > 2 \sum_{i \le n} t_i / m_i ,

*that is, if the gaps are more scattered about a steadily changing mean than exponential
ones would be.* If no time has passed it is enough too, where the best point of the side
:math:`x_2 = 0` is above every point of the side :math:`x_1 = 0`.

*Proof.* On the side :math:`x_2 = 0` :math:`P` tends to :math:`-\infty` at both ends, so
it has a highest point there, which is these means but for their scale. The slope of
:math:`P` in :math:`h` there is the expression of Theorem 19 at :math:`h = 0`, exactly:
:math:`- \sum_{i \le n} t_i / m_i + n \sum_{i \le n + 1} t_i^2 / (2 m_i^2) / n`, above 0. So
some model is above the greatest limit, and Theorem 17 gives the rest.
:math:`\blacksquare`

At :math:`h = 0`, with no time since the last failure, the slope is below 0 where the
gaps are less scattered about their means than exponential ones would be: the mean
square of :math:`t_i / m_i` is below twice the square of the mean. *Peaks:* a convex function less a convex one can have several.
Whether :math:`P` can, inside the triangle, is not known, and with it
convergence is not proven.

Failures and trials by stage
----------------------------

Stage :math:`i` of :math:`K \ge 2` has :math:`F_i` failures and :math:`S_i`
successes, :math:`N_i \ge 1` trials in all.

**Theorem 20.** *(LloydLipow.)* *With the reliability* :math:`R_\infty - \alpha / s_i`
*at the stage* :math:`s_i`, *with* :math:`\alpha \ge 0` *(growth) and* :math:`R_\infty \le 1`, *there is always one
best fit, and only one. There is no other peak. No fit is better than the one in
hand by more than the greatest of* :math:`\nabla \ell(\theta)^{\mathsf T} (\kappa -
\theta)` *over the corners* :math:`\kappa` *in* :math:`(0, 0)`, :math:`(1, 0)`,
:math:`(1, s_1)`, *where* :math:`\nabla \ell` *is finite.*

*Proof.* The parameters that give every stage a chance in :math:`[0, 1]` are that
triangle, which is closed and bounded. :math:`\ell = \sum_i S_i \log R_i + F_i
\log(1 - R_i)` is a concave function of the :math:`R_i`, strictly, as each stage has
a trial, and they are linear in the parameters and with two stages fix them. So
:math:`\ell` is strictly concave. It is below :math:`\infty`, continuous where it
is finite, tends to :math:`-\infty` elsewhere, and is finite inside. The last
statement is that it is below its tangent plane, which is highest at a corner.
:math:`\blacksquare`

A climb inside the triangle converges to the best if that is inside. If it is on the
edge, a climb has to be kept in the triangle, and that is not proven here.

**Theorem 21.** *(CrowAMSAADiscrete.)* *Let* :math:`T_i` *be the trials to the end of
configuration* :math:`i`. *The chance of failure in it is* :math:`f_i = \lambda
(T_i^\beta - T_{i - 1}^\beta) / N_i`, *with* :math:`\lambda, \beta > 0` *such that
no* :math:`f_i` *is above 1. There is a best fit if and only if some failure is after
the first configuration and some failure before the last.*

*Proof.* *Without any failure* :math:`\lambda \to 0` brings :math:`\ell` to 0, which no
model has. *With some, but none after the first*, let :math:`\beta \to 0` with
:math:`f_1` fixed. Then :math:`f_i \to 0` for :math:`i > 1`, and :math:`\ell` tends
to the first configuration's binomial log-likelihood, whose highest value (at
:math:`f_1 = F_1 / N_1`) is a ceiling of :math:`\ell`. A model has it only with
:math:`f_i = 0` for :math:`i > 1`, or with all else equal: every later configuration
has a success, so a chance above 0 costs something. So it is not reached. *Without a
failure before the last*, let :math:`\beta \to \infty` with :math:`f_K` fixed, and
the same holds.

*With both*, take a sequence of parameters on which :math:`\ell` stays above some
number. :math:`\log f_i` is then bounded for every :math:`i` with a failure. If
:math:`\beta \to 0`, :math:`f_i / f_1 \to 0` for :math:`i > 1`, and as
:math:`f_1 \le 1` a failure after the first costs without bound. If
:math:`\beta \to \infty`, :math:`f_i / f_K \to 0` for :math:`i < K`, and one before
the last does. So :math:`\beta` stays in a closed bounded part of
:math:`(0, \infty)`, and so does :math:`\lambda`, as a :math:`f_i` with a failure
is between two numbers above 0. The set with every :math:`f_i \le 1` is closed, and
on it :math:`\ell` is continuous, or tends to :math:`-\infty` where a configuration
with a success has :math:`f_i = 1`. So there is a highest point.
:math:`\blacksquare`

*The best can be on the edge.* It is where a configuration in which every trial
failed has the chance 1. With failures 1 and 2 of 3 and 2 trials,
:math:`f = (1/3, 1)` is the most that any two chances can do, and
:math:`(5 / 3)^\beta = 3` gives it. There the slope is not 0, and standard errors
mean nothing. Whether there can be more than one peak is not known.

**Theorem 22.** *(The ceiling.)* *Let* :math:`x = \log f_1 \le 0` *and*
:math:`u_i = T_i / T_1`. *For* :math:`i > 1`

.. math::

    \log f_i = x + \log \beta + \log \int_{u_{i - 1}}^{u_i} u^{\beta - 1} du
    + \log(N_1 / N_i) ,

*a concave function of* :math:`(x, \beta)` *plus a convex one. On a triangle let*
:math:`\bar l_i` *and* :math:`\underline l_i` *be the upper and the lower plane of
Theorem 10. Then* :math:`\ell \le \sum_i F_i \bar l_i + S_i \, \Lambda_i`,
:math:`\Lambda_i` *the tangent plane, at any* :math:`l < 0`, *of*
:math:`\log(1 - e^l)` *taken at* :math:`l = \underline l_i`. *Where*
:math:`S_i = 0`, *any multiple* :math:`k \ge 0` *of* :math:`\underline l_i` *can be
taken off. If some* :math:`\underline l_i` *is above 0 at all three corners, no model
is in the triangle.*

*Proof.* The integral is log-convex in :math:`\beta`, by Lemma 1.
:math:`\log(1 - e^l)` falls with :math:`l` and is concave, so it is at most its value
at :math:`\underline l_i`, or its tangent's: a tangent with a slope below 0 only
rises if :math:`l_i` is replaced by something lower. In a model
:math:`\underline l_i \le \log f_i \le 0`. :math:`\blacksquare`

Beyond a rectangle, with every :math:`\log(1 - f_i) \le 0`: for :math:`\beta` below
some :math:`\beta_0`, :math:`\log f_i` is at most its value at :math:`x = 0` and
:math:`\beta_0`, as :math:`u_i^\beta - u_{i - 1}^\beta` rises with :math:`\beta`.
For :math:`\beta` above one, :math:`f_i \le f_i / f_K`, which falls with
:math:`\beta`, by Lemma 1. For :math:`x` below one, :math:`\log f_i` is at most
:math:`x` plus the rest at the greatest :math:`\beta`. The rest is covered by
triangles.

Least squares
-------------

The fit minimises :math:`\sum_i (y_i - a F_s(t_i))^2` over the scale :math:`a > 0`
and the shape, :math:`y_i \ge 0`, not all 0, the mean cumulative function at the time
:math:`t_i` and :math:`F_s(t) = \int_0^t g_s`.

**Theorem 23.** *With* :math:`a` *at its best the squared error is*
:math:`\sum_i y_i^2 - e^{2 Q(s)}`, *with*
:math:`Q = \log \sum_i y_i F_s(t_i) - \frac12 \log \sum_i F_s(t_i)^2`. *For the
models with one shape* :math:`Q` *is a convex function less a convex function of the
shape, and Theorem 6 holds for it. For InflectionS Theorem 10 does, with the sum of
the* :math:`y_i F(t_i)` *below that of the exponentials of the upper planes, itself
below the plane through its corners.*

*Proof.* The best :math:`a` is :math:`\sum y F / \sum F^2`, above 0. By Lemma 2
:math:`F_s(t)` is log-convex in the shape, and so are its square and the two sums.
The log of a sum of exponentials of planes is convex. :math:`\blacksquare`

*Existence:* there is a closest curve if some curve is closer than each limit of
Theorem 5 or 9, by the same argument. That is a computation; no condition on the
data in plain words is proven, but this one: *an MCF that some curve of the model
fits exactly has a closest curve.* With two times and
:math:`0 < y_1 < y_2` ``InflectionS`` can have infinitely many that do, as it has three
numbers for them, and then there is no one closest. *Peaks:* there can be several,
and the most is not known.

What is not proven
------------------

- Right-truncated data, for any of these models. Theorem 1 is false there.
- An exact condition on the data, in plain words, for ``MusaOkumoto``, for
  ``InflectionS``, for counts over different stretches, for ``LittlewoodVerrall`` and
  for the change points of ``GoelOkumoto``: only conditions that are enough. In each there is the exact statement
  "some curve is at least as good as every limit", with the list of the limits
  complete. A computation decides it for the data at hand, by finding such a curve or
  by a cover.
- The greatest number of peaks, wherever this page says so. That there are finitely many,
  with a ceiling that depends on the number of rows alone, follows for the models with two
  shapes from Khovanskii's theorem, for the pieces of the set where both slopes are 0.
- That the covers end. They do on nearly all data, and where not, nothing is said.
- The rounding of the covers rests on the assumption named :ref:`above
  <growth-rounding>`.
- ``GompertzGrowth``, ``ModifiedGompertzGrowth``, the projections of
  ``maturity_projection`` and the change points of the other models, or of several systems.
