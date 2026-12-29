:orphan:

Proofs for the Copulas
======================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
14 and 15; Lemmas 1, 2, 3, 4, 5, 6, 7, 8 and 9. In Lean with limits: Theorem 1 (left
out: (b): ``zero_limit``: for ``S = 0`` the limit is the sum of the logs of the rows'
own, by the weights; those are in ``lemma2_seen``, ``lemma2_none`` and ``ranges_limit``.
For the Gaussian this sum is not a theorem; the paragraph on truncation: ``windows_up``,
``windows_none``, ``windows_best``, ``gauss_windows_up`` in ``CopulasWindows.lean`` say
it for one end, and ``gauss_windows_best``, ``frank_windows_best`` in
``CopulasWindowsTwo.lean`` for the Gaussian and the Frank with their two ends).
Everything else is worked out here, and Lean has not checked it, also where this page
calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

This page proves when a copula fit has a best answer, says how many peaks its
likelihood can have, and gives the ceiling by which a fit is proven to be the
best one. It follows the page *Proofs That a Fit Has a Solution*, called "the first
page" below: a condition counts
as proven only where the proof is written out, and a step that is believed and
not proven is called "not proven" in its place.

.. list-table:: What is proven here
   :header-rows: 1
   :widths: 24 28 24 24

   * - Fit
     - Existence
     - Peaks
     - The fit in hand
   * - Clayton, Gumbel, Joe, any number of series; Frank, three or more
     - Theorem 1, for all data without truncation: a condition on the data, both ways, but where the powers of the rows cancel. There it compares values
     - A ceiling that depends on the number of rows alone (Theorem 3). Two can be
       equally good
     - Theorem 5, but for the rounding of the values
   * - Frank and Gaussian, two series
     - Theorem 1, the same, at both ends
     - The same; the Gaussian at most two where every row is seen in both series
     - Theorem 5, but for the rounding of the values
   * - AMH
     - Always
     - The same; at most :math:`(3 K + 2) / 2` for :math:`K` different rows, where every row is
       seen in both series
     - Theorem 5, but for the rounding of the values
   * - Gaussian, three series or more
     - Theorem 6. Enough
     - More than one, the most not known. One best answer under Theorem 7
     - Theorems 7 and 8, but for the rounding of the slopes
   * - Student-t, two series
     - Theorems 9 and 15: none, or one with the Gaussian counted in. Data between are open
     - More than one at a fixed :math:`\nu`; otherwise not known
     - Not proven
   * - Vines
     - Only where every later tree is independence (Theorem 10)
     - More than one, the most not known
     - The same case
   * - Dependence with covariates
     - Theorems 11 and 12
     - More than one, the most not known
     - Theorem 13, but for the rounding of the values
   * - Margins and copula together
     - Theorem 14. Enough
     - Not known
     - Not proven

The data and the likelihood
---------------------------

In all but the last section the margins are fitted first and held. Each age is
then a probability. A row :math:`i`, with the count or weight :math:`n_i > 0`, says
of each of the :math:`D` series one of

- its probability :math:`u`, with :math:`0 < u < 1`: the series is *seen*;
- a *range* for it, a closed interval of positive length in :math:`[0, 1]`. A
  running unit gives :math:`[u, 1]`, one found failed :math:`[0, u]`, an interval
  :math:`[u, u']`. The range :math:`[0, 1]` says nothing.

The likelihood of the row is the density of the series seen, times the chance,
given them, that the others are in their ranges. It is above 0 and continuous
in the parameters inside their range, as the densities of the families are.
:math:`\ell` is the sum of :math:`n_i` times the logs. The densities of the
margins are a constant and are left out. A row seen in one series at most, all
the rest of it saying nothing, does not depend on the copula and is left out too.
There is no truncation, unless it is named.

A seen series counts below as the range :math:`[u, u]`. A row is *ruled out* by
perfect dependence if no single probability is in all its ranges. It *has room*
if it is seen in no series and its ranges share an interval of positive length,
or if it is seen in some, all at one probability :math:`u`, and :math:`u` is inside
each other range and not at an end of it (0 and 1 are not reached, so an end
there does not count). A row that is neither only *touches*: what was seen, or the one
probability that its ranges share, is an end of some range.

**The families with one number.** The Clayton has :math:`\theta \ge 0`, the Gumbel
and the Joe :math:`\theta \ge 1`; the Frank any :math:`\theta` for two series and
:math:`\theta \ge 0` for more; the AMH :math:`-1 \le \theta \le 1`; the Gaussian of
two series :math:`-1 < \rho < 1`. The value that gives independence belongs to the
range (0, or 1 for the Gumbel and the Joe). For the Clayton and the Frank it is the
limit :math:`\theta \to 0`, at which :math:`\ell` is continuous. Whoever leaves it
out of the Clayton has to say "no best answer" where the best is there.

A family turned (one series, or both, read as :math:`1 - u`) is the family itself
on data turned the same way. Everything below then holds for the turned
data. For two series the Frank with :math:`-\theta` is the Frank with
:math:`\theta`, and the Gaussian with :math:`-\rho` that with :math:`\rho`, one series
turned. So their other end, towards :math:`u + v = 1`, is perfect dependence for
the data turned.

Bounds on the densities
-----------------------

Put each probability on the scale :math:`t` of its family, and write :math:`x_j` for

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Family
     - :math:`x_j`
     - :math:`t_j`
   * - Clayton
     - :math:`-\log u_j`
     - :math:`x_j`
   * - Gumbel
     - :math:`-\log u_j`
     - :math:`\log x_j`
   * - Joe
     - :math:`-\log(1 - u_j)`
     - :math:`x_j`
   * - Frank
     - :math:`u_j`
     - :math:`x_j`

**Lemma 1.** *Let* :math:`k \ge 2` *series be seen, and let the series 0 have the
largest* :math:`t_j` *for the Clayton and the Gumbel, and the smallest for the Joe
and the Frank. Let* :math:`\delta = \sum_j |t_j - t_0|`. *The density* :math:`c_\theta`
*of the* :math:`k` *series satisfies*

.. math::

    \text{Clayton:} \quad & \log c \le \sum_{i=1}^{k-1} \log(1 + i \theta)
    - \theta \delta + \sum_{j \ne 0} x_j \\
    \text{Gumbel:} \quad & \log c \le \sum_{i=1}^{k-1} \log(i \theta - 1 + k x_0)
    - (\theta - 1) \delta - (k - 1) \log x_0 + \sum_{j \ne 0} x_j \\
    \text{Joe:} \quad & \log c \le \log (k-1)! + (k - 1) \log \theta
    - (\theta - 1) \delta + (k - 1) x_0 \\
    \text{Frank:} \quad & \log c \le \log (k-1)!
    + (k - 1) \log \frac{\theta}{1 - e^{-\theta}} - \theta \delta
    \qquad (\theta > 0) .

*Each right side is concave in* :math:`\theta`.

*Proof.* Each copula is :math:`\psi(\sum_j \psi^{-1}(u_j))` for a generator
:math:`\psi`, and so is the copula of any of its series, with the same
:math:`\psi`. The density is :math:`|\psi^{(k)}(T)| \prod_j |d \psi^{-1}(u_j) / d u_j|`,
with :math:`T = \sum_j \psi^{-1}(u_j)`.

*Clayton.* :math:`\psi(t) = (1 + \theta t)^{-1/\theta}` and
:math:`|d\psi^{-1}/du| = u^{-1-\theta} = e^{(1 + \theta) x}`. With
:math:`E = 1 + \theta T = \sum_j e^{\theta x_j} - (k - 1)`,

.. math::

    |\psi^{(k)}(T)| = \prod_{i=1}^{k-1} (1 + i \theta) \; E^{-1/\theta - k} .

As :math:`e^{\theta x_j} \ge 1`, :math:`E \ge e^{\theta x_0}`. So
:math:`\log c \le \sum_i \log(1 + i\theta) + (1 + \theta) \sum_j x_j - x_0 - k \theta
x_0`, which is the bound.

*Gumbel.* :math:`\psi(t) = e^{-t^{1/\theta}}` and
:math:`|d\psi^{-1}/du| = \theta x^{\theta - 1} e^x`. Let :math:`A = T^{1/\theta}`, so
that :math:`A^\theta = \sum_j x_j^\theta` and :math:`x_0 \le A \le k^{1/\theta} x_0 \le k
x_0`. Then :math:`|\psi^{(k)}(T)| = \theta^{-k} e^{-A} T^{-k} q_k(A)` with
:math:`q_1 = A` and, as :math:`dA/dT = A / (\theta T)`,

.. math::

    q_{k+1} = (k \theta + A) \, q_k - A \, q_k' .

The coefficient of :math:`A^j` in :math:`q_{k+1}` is :math:`k \theta - j` times that
in :math:`q_k`, with :math:`1 \le j \le k`, plus that of :math:`A^{j-1}`. As
:math:`\theta \ge 1`, no coefficient is negative. Every power of :math:`A` in
:math:`q_k` is at least 1, so :math:`A q_k' \ge q_k` and
:math:`q_{k+1} \le (k \theta - 1 + A) q_k`. Therefore
:math:`q_k \le A \prod_{i<k} (i\theta - 1 + A)`, and

.. math::

    \log c \le -A + (1 - k \theta) \log A + \sum_{i=1}^{k-1} \log(i\theta - 1 + A)
    + (\theta - 1) \sum_j \log x_j + \sum_j x_j .

Put :math:`x_0` for :math:`A` in the first two terms, which fall with :math:`A`, and
:math:`k x_0` in the third.

*Joe.* :math:`\psi(t) = 1 - (1 - e^{-t})^{1/\theta}` and, with
:math:`\bar u = 1 - u = e^{-x}`,
:math:`|d\psi^{-1}/du| = \theta \bar u^{\theta - 1} / (1 - \bar u^\theta)`. Let
:math:`p = e^{-T} = \prod_j (1 - \bar u_j^\theta)` and :math:`z = p / (1 - p)`. As
:math:`dz/dT = -z (1 + z)`, :math:`|\psi^{(k)}(T)| = (1 - p)^{1/\theta} P_k(z) / \theta`
with :math:`P_1 = z` and

.. math::

    P_{k+1} = z (1 + z) P_k' - \frac{z}{\theta} P_k .

The coefficient of :math:`z^j` in :math:`P_{k+1}` is :math:`j` times that in
:math:`P_k` plus :math:`j - 1 - 1/\theta` times that of :math:`z^{j-1}`, which is there
from :math:`j = 2` on. So none is negative. :math:`P_k` has degree :math:`k`, so
:math:`z P_k' \le k P_k` and :math:`P_{k+1} \le k (1 + z) P_k`. Therefore
:math:`P_k \le (k-1)! \, z (1 + z)^{k-1} = (k-1)! \, p \, (1 - p)^{-k}`, and

.. math::

    c = \theta^{k-1} (1 - p)^{1/\theta} \, \frac{P_k}{p} \prod_j \bar
    u_j^{\theta-1} \le (k-1)! \, \theta^{k-1} (1 - p)^{1/\theta - k} \prod_j \bar
    u_j^{\theta - 1} .

As :math:`1 - p \ge \bar u_0^\theta` and :math:`1/\theta - k < 0`, the power of
:math:`1 - p` is at most :math:`\bar u_0^{1 - k\theta}`. Take logs.

*Frank.* Let :math:`g_j = 1 - e^{-\theta u_j}` and :math:`G = 1 - e^{-\theta}`.
:math:`\psi(t) = -\frac{1}{\theta} \log(1 - G e^{-t}) = \frac{1}{\theta} \sum_{m \ge 1}
\frac{(G e^{-t})^m}{m}` and
:math:`|d\psi^{-1}/du| = \theta e^{-\theta u} / g`. With :math:`p = G e^{-T} = G \prod_j
(g_j / G)`,

.. math::

    \theta \, |\psi^{(k)}(T)| = \sum_{m \ge 1} m^{k-1} p^m = \frac{p \, E_{k-1}(p)}{(1 -
    p)^k} ,

where :math:`E_{k-1}` is the Eulerian polynomial. Its coefficients are not negative
and add up to :math:`(k-1)!`, so :math:`E_{k-1}(p) \le (k-1)!`. As :math:`g_j \le G`,
:math:`p \le g_0` and :math:`1 - p \ge e^{-\theta u_0}`. So

.. math::

    c = \theta^{k-1} G^{1-k} \, \frac{E_{k-1}(p)}{(1 - p)^k} \prod_j e^{-\theta u_j}
    \le (k-1)! \left( \frac{\theta}{G} \right)^{k-1} e^{-\theta \sum_j (u_j - u_0)} .

*Concave.* The logs of :math:`1 + i\theta`, :math:`i\theta - 1 + k x_0` and
:math:`\theta` are. The second derivative of :math:`\log(\theta / (1 -
e^{-\theta}))` is :math:`-1/\theta^2 + 1/(4 \sinh^2(\theta/2)) \le 0`.
:math:`\blacksquare`

**Lemma 2.** *Let* :math:`\gamma(u)` *be* :math:`u` *for the Clayton,*
:math:`-u \log u` *for the Gumbel,* :math:`1 - u` *for the Joe and 1 for the Frank. Let
a row have* :math:`k` *series seen, all at* :math:`u`, :math:`a` *with the range*
:math:`[0, u]` *and* :math:`b` *with* :math:`[u, 1]`; *of any others it says nothing.* *As* :math:`\theta \to \infty`, *the
likelihood of the row over what follows tends to 1:*

.. math::

    k \ge 1 : \quad & \frac{(k-1)!}{k^k} \left( \frac{\theta}{\gamma(u)}
    \right)^{k-1} \chi , \qquad \chi = \sum_{j=0}^{b} (-1)^j \binom{b}{j} \left(
    \frac{k}{k + a + j} \right)^k , \quad 0 < \chi \le 1 ; \\
    k = 0, \; a, b \ge 1 : \quad & \frac{\gamma(u)}{\theta} \, \omega , \qquad
    \omega = -\sum_{j=0}^{b} (-1)^j \binom{b}{j} \log(a + j) > 0 .

*Proof.* Let :math:`\tau = \psi^{-1}(u)`. The chance that some series are at most
:math:`u` is :math:`\psi` of :math:`\tau` times their number, and "at least
:math:`u`" is "any" less "at most". So the likelihood is

.. math::

    \left| \frac{d \psi^{-1}}{du} \right|^k \sum_{j=0}^b (-1)^j \binom{b}{j} \,
    |\psi^{(k)}((k + a + j) \tau)| .

*For* :math:`k \ge 1` it is enough to show, for a fixed :math:`\lambda \ge k`, that

.. math::

    \text{(i)} \;\; \frac{|\psi^{(k)}(\lambda \tau)|}{|\psi^{(k)}(k \tau)|} \to \left(
    \frac{k}{\lambda} \right)^k , \qquad \text{(ii)} \;\; \text{the density } c \text{ is }
    \frac{(k-1)!}{k^k} \left( \frac{\theta}{\gamma(u)} \right)^{k-1} (1 + o(1)) .

The notation is that of Lemma 1, and all :math:`x_j` are :math:`x`.

- *Clayton.* :math:`\theta \tau = u^{-\theta} - 1 \to \infty`. (i) is
  :math:`[(1 + k \theta \tau) / (1 + \lambda \theta \tau)]^{k + 1/\theta}`. And
  :math:`c = \prod_{i<k} (1 + i\theta) \, E^{-k - 1/\theta} e^{(1 + \theta) k x}` with
  :math:`E = k e^{\theta x} (1 + o(1))` and :math:`o(1)` of the order :math:`e^{-\theta x}`,
  so :math:`c = (k-1)! \, \theta^{k-1} k^{-k} e^{(k-1) x} (1 + o(1))`.
- *Gumbel.* :math:`|\psi^{(k)}(T)|` is :math:`\theta^{-k} T^{-k} e^{-A} q_k(A)` with
  :math:`A = (\lambda \tau)^{1/\theta} = \lambda^{1/\theta} x \to x`. As :math:`q_k` has no
  negative coefficient and degree :math:`k`, its values at two :math:`A` whose ratio tends to 1 have a
  ratio that tends to 1. That is (i). The coefficient of :math:`A` in :math:`q_k` is
  :math:`\prod_{i<k} (i\theta - 1)`, and that of :math:`A^j` is of the order
  :math:`\theta^{k-j}`, so :math:`q_k(A) = (k-1)! \, \theta^{k-1} x \, (1 + o(1))` and :math:`c = e^{-A} A^{-k\theta}
  q_k(A) \, x^{k (\theta - 1)} e^{kx} = (k-1)! \, \theta^{k-1} k^{-k} x^{1-k} e^{(k-1)
  x} (1 + o(1))`.
- *Joe.* With :math:`\bar u = 1 - u`, :math:`\tau = -\log(1 - \bar u^\theta)` and
  :math:`1 - p = 1 - e^{-\lambda \tau}` are :math:`\bar u^\theta` and
  :math:`\lambda \bar u^\theta`, times :math:`1 + o(1)`. :math:`z \to \infty`, the coefficients of
  :math:`P_k` are bounded, and that of :math:`z^k` is :math:`\prod_{i<k} (i - 1/\theta)`. So
  :math:`|\psi^{(k)}|` is :math:`(1 - p)^{1/\theta - k} (k-1)! / \theta`, times :math:`1 + o(1)`. That is
  (i), as :math:`(\lambda/k)^{1/\theta} \to 1`; and :math:`c = \theta^{k-1} (k-1)! \, (k \bar
  u^\theta)^{1/\theta - k} \bar u^{k (\theta - 1)} (1 + o(1))`, which is (ii).
- *Frank.* :math:`\tau = \log(G / g)`, so :math:`1 - p = 1 - G e^{-\lambda \tau}` is
  :math:`\lambda e^{-\theta u} (1 + o(1))`, and :math:`E_{k-1}(p) \to (k-1)!`. That is (i), and
  the formula for :math:`c` in Lemma 1's proof gives (ii).

*That* :math:`\chi > 0`: it is the mean of :math:`e^{-as} (1 - e^{-s})^b` for :math:`s`
with the density :math:`k^k s^{k-1} e^{-ks} / (k-1)!`.

*For* :math:`k = 0`,

.. math::

    \psi(\lambda \tau) = u - \frac{\gamma(u)}{\theta} \log \lambda + o(1/\theta) .

*Clayton:* :math:`\psi(\lambda \tau) = u \, [\lambda (1 - u^\theta) + u^\theta]^{-1/\theta}`.
*Gumbel:* :math:`\exp(-\lambda^{1/\theta} x)`. *Joe:* :math:`1 - (1 - e^{-\lambda
\tau})^{1/\theta} = 1 - \bar u \, [\lambda (1 + o(1))]^{1/\theta}`. *Frank:*
:math:`-\frac1\theta \log(1 - p) = u - \frac1\theta \log(\lambda (1 + o(1)))`. In the sum the
:math:`u` cancel, as :math:`b \ge 1`. And :math:`\omega = \int_0^\infty e^{-as} (1 -
e^{-s})^b \, ds / s > 0`. :math:`\blacksquare`

**Lemma 3.** *In each of the four families a row that is ruled out has a likelihood
of at most* :math:`C (1 + \theta)^D e^{-\theta d}`, *with* :math:`d > 0` *and*
:math:`C` *that depend on the row alone. Any other row has one of at most*
:math:`C (1 + \theta)^{D-1}`.

*Proof.* The second sentence: the density of the series seen is at most that by
Lemma 1, as :math:`\delta \ge 0`, or 1 for one series, and the rest is a chance.

The first: intervals on a line that share no point have two among them that are
apart (the one with the highest lower end and the one with the lowest upper end).
There are three cases.

- *Two series are seen, at different probabilities.* Then :math:`\delta > 0` in
  Lemma 1, and the rest of the row is a chance.
- *Some series are seen, all at* :math:`u`, *and a range* :math:`J` *does not hold*
  :math:`u`. The likelihood is at most the integral over :math:`v \in J` of the
  density of those seen and of :math:`v`. Use Lemma 1 for these :math:`k + 1`
  series. :math:`\delta` is at least the distance on the scale :math:`t` from
  :math:`u` to :math:`J`. What does not fall with :math:`\theta` is at most a constant
  times :math:`(1 + \theta)^k` over the whole of :math:`J`. *Clayton:* the largest
  :math:`x_j` is not in the last sum, and the others are at most :math:`-\log u`.
  *Gumbel:* the same, and :math:`(i\theta - 1 + (k+1) x_0) / x_0 \le i\theta / x_0 + k +
  1` with :math:`x_0 \ge -\log u`. *Joe:* the smallest :math:`x_j` is at most
  :math:`-\log(1 - u)`. *Frank:* there is nothing to bound.
- *No series is seen, and one range is in* :math:`[0, s]` *and another in*
  :math:`[s', 1]`, *with* :math:`s < s'`. The likelihood is at most the integral of
  the density of the two series over :math:`u \le s`, :math:`v \ge s'`. In Lemma 1
  with :math:`k = 2`, :math:`\delta` is at least the distance from :math:`s` to
  :math:`s'`, and the rest is bounded there: for the Clayton :math:`e^{x_j} = 1/v \le
  1/s'` for the smaller :math:`x_j`; for the Gumbel the same, and :math:`(\theta - 1 + 2
  x_0) / x_0 \le \theta / x_0 + 2` with :math:`x_0 \ge -\log s`; for the Joe
  :math:`e^{x_0} = 1 / (1 - u) \le 1/(1 - s)`.

If series are seen and two ranges are apart, then one of them does not hold what
was seen, which is the second case. :math:`\blacksquare`

**Lemma 4.** *For the Gaussian of two series, with* :math:`e = 1 - \rho^2` *and* :math:`a`,
:math:`b` *the normal scores of* :math:`u`, :math:`v`,

.. math::

    \log c = -\tfrac12 \log e - \frac{\rho (a - b)^2}{2 e} + \frac{\rho (a^2 +
    b^2)}{2 (1 + \rho)} .

*As* :math:`\rho \to 1`, *a row that is ruled out has a likelihood of at most*
:math:`C e^{-1/2} \exp(-d / e)` *with* :math:`d > 0`. *A row seen in both series at one
probability has* :math:`e^{-1/2} \, e^{a^2/2} (1 + o(1))`; *one seen in one series, at an end of the
range of the other, tends to* :math:`\frac12`; *and one with the ranges* :math:`[0, u]` *and*
:math:`[u, 1]` *has* :math:`\frac{1}{2\pi} \, e^{1/2} \, e^{-a^2/2} (1 + o(1))`. *Any other is at most 1.*

*Proof.* The formula is the ratio of the normal densities, with
:math:`\rho^2 (a^2 + b^2) - 2 \rho a b = \rho (a - b)^2 - \rho (1 - \rho) (a^2 +
b^2)`. It gives the rows seen in both series. Given :math:`a`, the other score is
normal with the mean :math:`\rho a` and the variance :math:`e`; a range that does not
hold :math:`u` stays a positive distance from :math:`\rho a`, so its chance is
at most :math:`e^{-d/e}`. For two ranges apart, up to :math:`\alpha` and from
:math:`\beta > \alpha`, the difference of the scores is normal with the variance
:math:`2 (1 - \rho)` and has to be :math:`\beta - \alpha` or more. Given :math:`a`, the
chance of a score below :math:`a` is :math:`\Phi((1 - \rho) a / \sqrt e) \to \frac12`. The
chance of the last kind of row is 0 at :math:`\rho = 1`, and its slope in :math:`\rho` is minus
the density at :math:`(a, a)` (Plackett 1954), so it is :math:`\frac{1}{2\pi} \int_\rho^1 (1 - t^2)^{-1/2}
e^{-a^2/(1 + t)} \, dt`, and :math:`\int_\rho^1 (1 - t^2)^{-1/2} dt = \arccos \rho = \sqrt e \, (1 +
o(1))`.
:math:`\blacksquare`

Existence for one number
------------------------

**Theorem 1.** *Take the Clayton, Gumbel, Joe or Frank of* :math:`D \ge 2` *series, or
the Gaussian of two, and the end of perfect dependence* (:math:`\theta \to \infty`,
:math:`\rho \to 1`).

*A row that is not ruled out has a* power: :math:`k - 1` *if it is seen in* :math:`k \ge 1`
*series;* :math:`-1` *if it is seen in none and its ranges share one point only; 0 if it is seen in none
and has room. Let* :math:`S` *be the sum of the powers, each times its* :math:`n_i`.

*(a)* *If some row is ruled out,* :math:`\ell \to -\infty`.

*(b)* *If none is,* :math:`\ell \to \infty` *for* :math:`S > 0`, :math:`\ell \to -\infty` *for*
:math:`S < 0`, *and* :math:`\ell` *tends to a finite limit for* :math:`S = 0`.

*(c)* *If every row has room and power 0, and each is seen in one series, or has only ranges of the form*
:math:`[0, w_j]`, *or only of the form* :math:`[w_j, 1]`, *then* :math:`\ell` *is everywhere below its
limit.*

*Let* :math:`B^*` *be that limit; for the Frank and the Gaussian of two series, the higher of the limits at
their two ends. There is a best answer if and only if* :math:`\ell \ge B^*` *at some parameter. So there is
one if* :math:`B^* = -\infty`, *and none if* :math:`B^* = \infty` *or in case (c). Where* :math:`B^*` *is finite the values decide.*

*Proof.* (a) By Lemma 3 the row's log-likelihood is at most :math:`C + D \log(1 +
\theta) - \theta d` and all the others add at most a constant times :math:`1 + \log(1
+ \theta)`. A line beats a logarithm. For the Gaussian, Lemma 4 gives :math:`-d/e`
against :math:`\log(1/e)`.

(b) Take a row that is not ruled out. Let :math:`u` be what was seen, or the single point shared.
Replace each range that has :math:`u` for its upper end by :math:`[0, u]`, each that has it for its lower end by
:math:`[u, 1]`, and each that has it inside by :math:`[0, 1]`. Each range has then grown by one or two
intervals that do not come up to :math:`u`, and the likelihood by at most the sum of those of the rows in which
such an interval is the range of its series. Each of these rows is ruled out: by :math:`u`, if a series was seen; and if
none was, by a range :math:`[0, u]` or :math:`[u, 1]` of another series, on the other side of :math:`u` from the interval,
as there is one of each. So by Lemma 3 the likelihood has grown by at most :math:`C (1 + \theta)^D e^{-\theta d}`. That is
nothing against the terms of Lemma 2, which are powers of :math:`\theta`. So the row's log-likelihood is its power times
:math:`\log \theta`, and a constant, and :math:`o(1)`.

If no series is seen and the ranges share an interval: the chance that two series are on different sides of
a gap :math:`(s, s')` tends to 0, by the third case of Lemma 3. So the copula tends to that of a single probability shared by
all series, and the likelihood to the length shared.

The sum is :math:`S \log \theta` and a constant and :math:`o(1)`. For the Gaussian, Lemma 4 gives the same with
:math:`e^{-1/2}` in the place of :math:`\theta`.

(c) A row seen in one series is a chance below 1, as its other ranges do not take in
everything and the density is above 0 everywhere, and it tends to 1. A row seen in
none, with the ranges :math:`[0, w_j]`, is at most the chance of the smallest
:math:`w_j`, which is the length shared; it is below it, as the density is above 0
where that series is in its range and another is not. It tends to it. (If no other
range says anything, the row does not depend on :math:`\theta` and was left out.) The
same holds for :math:`[w_j, 1]`.

*The last statement.* :math:`\ell` is continuous on its range, a closed end included. If :math:`B^* = \infty` there is no best
answer, and no parameter reaches it. Let :math:`B^* < \infty`. If :math:`\ell > B^*` at some point, the points at least as good
as that one are closed and bounded, and there is a best answer. If
:math:`\ell \le B^*` everywhere, a point with :math:`\ell = B^*` is a best answer, and
without one there is none, as the values come near :math:`B^*`. :math:`\blacksquare`

**Corollary.** *Let every row be seen in two series or more. The
Clayton, Gumbel and Joe, and the Frank of three or more series, have a best answer if
and only if some row is ruled out. The Frank and the Gaussian of two series have one
if and only if some row has* :math:`u \ne v` *and some row, the same or another, has*
:math:`u + v \ne 1`.

*Proof.* If none is ruled out, each has the power 1 or more, so :math:`S > 0`. :math:`\blacksquare`

*For two series*, take one end, and let no row be ruled out there. Let :math:`n_=` be the weight of the rows seen in both
series (at one probability), and :math:`n_|` that of the rows seen in neither whose two ranges share
one probability only. Then :math:`S = n_= - n_|`. A row seen in one series and censored in the other at the same probability has the
power 0, and changes nothing. So:

- the Clayton, Gumbel and Joe have none for :math:`n_= > n_|`, and one for :math:`n_= < n_|`;
- the Frank and the Gaussian have two ends, and the count is made at each, for the other end with one series turned. There is none if
  :math:`n_= > n_|` at either end. There is one if at each end a row is ruled out or :math:`n_= < n_|`. One end is not enough: one row seen
  at :math:`(\frac12, \frac12)`, and a weight of 2 on the ranges :math:`[0, 0.3]` and :math:`[0.3, 1]`, have :math:`S = -1` towards :math:`u =
  v`. With the second series turned the ranges are :math:`[0, 0.3]` and :math:`[0, 0.7]`, which have room, so :math:`S = 1` there, and there is no
  best answer.

*Where* :math:`S = 0` the theorem gives no condition on the data that could be read off them, but in case (c). It says which number to compare :math:`\ell`
with. By Lemma 2 the limit is the sum of :math:`n_i` times the log of

- :math:`(k-1)! \, k^{-k} \, \gamma(u)^{1-k} \, \chi` for a row seen in :math:`k \ge 1` series, all at :math:`u`;
- :math:`\gamma(u) \, \omega` for one seen in none whose ranges share :math:`u` only;
- the length shared, for one seen in none that has room.

For the Gaussian they are :math:`e^{a^2/2}`, 1 or :math:`\frac12`, :math:`e^{-a^2/2} / (2\pi)` and the length, by Lemma 4.

**Truncation.** The mass of a window, a range for each series, divides the likelihood of its row. It is at most 1, so for
:math:`S > 0` and no row ruled out :math:`\ell` still has no bound. And (a) holds where the ranges of every window share an interval of positive
length: by the proof of (b) each mass then tends to that length, and it is above 0 and continuous before, so from independence to that end it is at least
some number above 0, and the windows add at most a constant there. For the other end of the Frank and the Gaussian of two series the same is asked with one
series turned: :math:`[0, 0.3]` in both share an interval towards :math:`u = v` and nothing towards :math:`u + v = 1`.

*Open:* (a) for a window whose ranges share no interval, as its mass falls too; and with any window, :math:`S < 0`, :math:`S = 0` and (c).

**The share of a window that a row is.** Let one series of a row have the window :math:`W = [a, b]`, a range of its own probabilities, and let the row say of
it that it is in :math:`B \subseteq W`, of length :math:`|B| > 0`. *With the margins held, the log likelihood of the row is a function of the copula's parameters
plus* :math:`\log(|B| / |W|)`, *which does not depend on them. Leaving that number out changes no best answer, no peak, no difference of two values of*
:math:`\ell` *and no slope.*

*Proof.* Let :math:`g_\theta(v)` be the likelihood of what the row says of the other series, together with the density of this one at :math:`v`, and :math:`h_\theta(v)`
the same for the windows of the others in the place of what is said of them. The likelihood of the row is :math:`\int_B g_\theta \, / \int_W h_\theta`, which is

.. math::

   \frac{|B|^{-1} \int_B g_\theta}{|W|^{-1} \int_W h_\theta} \cdot \frac{|B|}{|W|} .

The ends of :math:`B` and :math:`W` are values of the margin alone, so the last factor is the same at every :math:`\theta`. The logs add, and a number added to
:math:`\ell` moves none of the four. :math:`\blacksquare` *A series that is seen has the density of its margin for* :math:`|B|`, *by the same step.*

It is left out where it is so small that the sum would lose the other rows. A sum of doubles near :math:`-10^{13}` holds them to :math:`10^{-3}` only. The
likelihood that a fit reports has it.

**Theorem 2.** *The AMH always has a best answer.*

*Proof.* Its range is closed and bounded, and :math:`\ell` is continuous on it:
:math:`1 - \theta (1 - u)(1 - v) > 0` for :math:`u, v > 0`. :math:`\blacksquare`

*With truncation* it holds too, as the mass of a window is above 0 and continuous.

How many peaks, for one number
------------------------------

**Theorem 3.** *For each of the families with one number, and each kind of data
(windows included) there is a ceiling on the number of peaks that depends only on the number of
different rows and of series, unless* :math:`\ell` *is the same at every parameter.*

*Proof.* A *Pfaffian chain* on an interval is a list of functions
:math:`f_1, \ldots, f_r` such that each :math:`f_j'` is a polynomial in the variable
and :math:`f_1, \ldots, f_j`. A function that is a polynomial in them, and not 0
everywhere, has a number of isolated zeros below a ceiling that
depends only on :math:`r` and on the degrees (Khovanskii, *Fewnomials*, 1991). His theorem counts the zeros at which
the slope is not 0. That is enough: let :math:`f` have :math:`q` isolated zeros. For a small
:math:`\epsilon > 0` each of them gives a zero of :math:`f - \epsilon` or of :math:`f + \epsilon` close by, and
for almost every such :math:`\epsilon` no zero of either has the slope 0 (Sard). Both functions have the
same chain and degrees, so :math:`q` is at most twice his ceiling. It is
enough to write :math:`\ell'` so, with :math:`r` and the degrees given by the
number of rows. As :math:`\ell'` is analytic, its zeros are isolated unless it is 0
everywhere. Between two peaks there is a zero, and so is every peak that is not at an end.

If :math:`f` is in a chain and not 0, then :math:`1/f` can be added, as
:math:`(1/f)' = -f' (1/f)^2`; so can :math:`\log f` where :math:`f > 0`, as its slope is
:math:`f' \cdot (1/f)`; and :math:`e^g`, for :math:`g` a polynomial in the chain. The
variable is :math:`\theta`, and :math:`1/\theta` is added. So the chain is one on :math:`\theta > 0`. For the Frank of two series
there is another on :math:`\theta < 0`: add the two ceilings, and one peak for 0 itself. A closed end adds one more. All the
functions whose log is taken below (:math:`E`, :math:`T`, :math:`1 - p` and each :math:`P_i`) are above 0.

- *Clayton, Gumbel, Joe, Frank.* The powers :math:`u^{\pm\theta}`, :math:`x^\theta`,
  :math:`\bar u^\theta`, :math:`e^{-\theta u}` are of the form :math:`e^{\lambda \theta}`. Then come
  :math:`E`, :math:`T` or :math:`1 - p`, their reciprocals and logs, and
  :math:`e^{\pm \log(\cdot) / \theta}`. By the proof of Lemma 1, the density of any of
  the series, given any limits on the others, is a sum with signs of polynomials in these. For no
  series seen it is :math:`\psi` itself, which is one more log for the Frank. So the
  likelihood :math:`P_i` of each row is in a chain, with :math:`1/P_i`, and
  :math:`\ell' = \sum_i n_i P_i' / P_i`.
- *AMH.* The likelihoods are rational in :math:`\theta`.
- *Gaussian*, with :math:`z = \operatorname{artanh} \rho` for the variable. The chain
  has :math:`e^z`, :math:`e^{-z}`, :math:`1 / \cosh z`, and for scores :math:`a, b` the function
  :math:`w = b \cosh z - a \sinh z` and :math:`e^{-w^2/2}`. Then
  :math:`\Phi(w)`, whose slope is :math:`w' e^{-w^2/2} / \sqrt{2\pi}`, is the
  chance of one series given the other, and :math:`C`, whose slope is
  :math:`e^{-(a^2 + w^2)/2} / (2 \pi \cosh z)` (Plackett 1954), that of two ranges.
  :math:`\blacksquare`

The ceiling of that proof is far too high to be of use. *Not proven:* whether the
number of peaks grows with the number of rows. Where all rows are seen, two families
have a ceiling that can be used:

**Theorem 4.** *Let every row be seen in both series.*

*(a)* *The Gaussian has at most two peaks.*

*(b)* *The AMH has at most* :math:`(3 K + 2) / 2`, *for* :math:`K` *different rows, unless* :math:`\ell` *is the same at every parameter.*

*(c)* *For each of the six families there are data with two peaks, and data with two
that are equally good and the best.*

*Proof.* (a) With :math:`N = \sum n_i`, :math:`A = \sum n_i (a_i^2 + b_i^2)` and
:math:`B = \sum n_i a_i b_i`, Lemma 4 gives

.. math::

    (1 - \rho^2)^2 \, \frac{d\ell}{d\rho} = N \rho (1 - \rho^2) + B (1 + \rho^2) - A
    \rho ,

a cubic, not 0 everywhere. Three peaks would need two valleys between them: five zeros.

(b) With :math:`m = (1 - u)(1 - v)`, :math:`p = uv` and :math:`\Delta = 1 - \theta m`,

.. math::

    c = \frac{1 - \theta}{\Delta^2} + \frac{2 \theta p}{\Delta^3} , \qquad
    \Delta^4 c' = Q(\theta) = (2m + 2p - 1) + 2 m (2p - m) \theta + m^2 \theta^2 .

So :math:`c'/c` is :math:`Q` over a cubic, and :math:`\ell'` is a polynomial of degree at
most :math:`2 + 3 (K - 1)` over a product of cubics that are above 0. With :math:`q`
peaks there are :math:`q - 1` zeros between them and :math:`q - 2` or more at peaks that are
not at an end: :math:`2q - 3 \le 3K - 1`.

(c) *Gaussian.* One row :math:`(\tfrac12, v)` with the score :math:`0 < |b| < 1`. Then
:math:`A = b^2` and :math:`B = 0`, the zeros are :math:`0` and :math:`\pm \sqrt{1 -
b^2}`, and :math:`\ell` is the same at :math:`\rho` and :math:`-\rho`: these two are the best.

*Frank.* One row :math:`(\tfrac12, 0.49)`. As :math:`c_{-\theta}(u, v) = c_\theta(1 -
u, v)`, :math:`\ell` is the same at :math:`\theta` and :math:`-\theta`. It is 0 at
:math:`\theta = 0` and :math:`\log 1.0463\ldots` at :math:`1.5`, and tends to
:math:`-\infty` at both ends. So the best is at some :math:`\theta \ne 0` and at
:math:`-\theta`.

*The others* rest on this. **Swap.** *Let* :math:`\theta_0` *be the closed end of the
range. Let a row move along a path, with* :math:`\ell` *normed to 0 at*
:math:`\theta_0`, *its slope there below 0 all along, and* :math:`\ell \to -\infty` *at
the other end evenly along the path. If* :math:`\ell < 0` *for all* :math:`\theta >
\theta_0` *at the start and* :math:`\ell > 0` *for some at the finish, then somewhere on the path*
:math:`\theta_0` *and another point are equally good and the best.* For there is one
:math:`\epsilon` with :math:`\ell < 0` on :math:`(\theta_0, \theta_0 + \epsilon]` all along the
path. The highest value from :math:`\theta_0 + \epsilon` on is continuous along the
path, starts below 0 and ends above it.

*Frank, with* :math:`\theta \ge 0` *only,* as for three series or more. Take the row :math:`(u, 1 - u)` with :math:`u` from
:math:`\frac14` up to 0.49. The slope of :math:`\log c` at 0 is :math:`\frac12 (1 - 2u)(1 - 2v) = -\frac12 (1 - 2u)^2 <
0` all along. At the start :math:`\delta = \frac12`, and :math:`\theta / (1 - e^{-\theta}) < e^{\theta/2}`, as :math:`e^{\theta/2} -
e^{-\theta/2} > \theta`. So Lemma 1 gives :math:`\log c < 0` for every
:math:`\theta > 0`. At the finish :math:`c_{1.5} = 1.0459\ldots > 1`. The fall is even by Lemma 1, as :math:`\delta \ge 0.02`.

*Clayton.* The slope of :math:`\log c` at 0 is :math:`(1 - x_1)(1 - x_2)`, from
:math:`\log E = \theta (x_1 + x_2) - \theta^2 x_1 x_2 + O(\theta^3)`. Take
:math:`x_2 = 1.05` fixed and :math:`x_1` from 0 up to 0.92. The slope is
negative all along. At :math:`x_1 = 0`, :math:`\log c = \log(1 + \theta) - 1.05 \, \theta`, which is
below 0 for :math:`\theta > 0`. At the finish :math:`c_1 = 2 (uv)^{-2} (1/u + 1/v -
1)^{-3} = 1.2348\ldots > 1`. By Lemma 1 the fall is even:
:math:`\log c \le \log(1 + \theta) - 0.13 \, \theta + 1`. (The start, with :math:`u = 1`,
is a limit of rows; the same holds a short way on from it, by continuity.)

*Joe.* With :math:`a = 1 - u`, :math:`b = 1 - v` and :math:`S = a^\theta + b^\theta -
(ab)^\theta`, :math:`\log c = (1/\theta - 2) \log S + (\theta - 1) \log(ab) +
\log(\theta - 1 + S)`. Its slope at 1 is :math:`\log(ab) - \log S + 1/S`, with
:math:`S = a + b - ab`. Take :math:`a = \tfrac14` and :math:`b` from 1 down to
:math:`\tfrac12`. In :math:`b` this slope has the derivative :math:`1/b - \tfrac34 / S -
\tfrac34 / S^2`. Times :math:`b S^2` it is :math:`S^2 - \tfrac34 b S - \tfrac34 b =
\tfrac{1}{16} - \tfrac{9}{16} b < 0`. So the slope is highest at the finish, where it is
:math:`\log \tfrac18 - \log \tfrac58 + \tfrac85 = 1.6 - \log 5 < 0`. At the start
:math:`\log c = \log \theta - (\theta - 1) \log 4 < 0` for :math:`\theta > 1`. At the
finish :math:`S = 0.296875` for :math:`\theta = 2`, and :math:`c_2 = 0.125 \cdot 1.296875 \cdot
S^{-3/2} = 1.0021\ldots > 1`. The fall is even by Lemma 1, as :math:`\delta \ge \log 2`.

*Gumbel.* Take :math:`x_1 = 1.05`, and :math:`x_2 = y` from near 0 up to 0.435. The
slope of :math:`\log c` at 1 is

.. math::

    s(y) = T \log T - x_1 \log x_1 - y \log y + \log(x_1 y) - 2 \log T + 1/T , \qquad T =
    x_1 + y ,

with :math:`s'(y) = \log(T/y) + 1/y - 2/T - 1/T^2 \ge 1.2 + 2.2 - 2/1.05 - 1/1.05^2 > 0`. So
:math:`s \le s(0.435) = -0.0029\ldots < 0` all along. At the start: by the formula in the proof of
Lemma 1 with :math:`k = 2`,

.. math::

    \log c = -A + x_1 + y + (\theta - 1) \log(x_1 y) + (1 - 2\theta) \log A + \log(\theta
    - 1 + A) .

As :math:`A \ge x_1`, the last three terms are at most :math:`(\theta - 1)
[\log(y / x_1) + 1/x_1]`. And :math:`A = T` at :math:`\theta = 1`, with
:math:`-dA/d\theta = A H / \theta^2`, where :math:`H \le \log 2` is the entropy of the shares
:math:`x_j^\theta / A^\theta`. So the first three are at most :math:`(\theta - 1) \, T
\log 2`. The sum is below 0 for every :math:`\theta > 1` where
:math:`\log(x_1 / y) > T \log 2 + 1/x_1`, as for :math:`y` near 0. At the finish
:math:`c_{1.25} = 1.0022\ldots > 1`. The fall is even by Lemma 1, once the path starts at such a
:math:`y > 0`.

*AMH.* One row with :math:`v = 0.65` and :math:`u` from 0.40 to 0.45. In (b)
:math:`Q(0) = 2 (m + p) - 1 = (1 - 2u)(1 - 2v) < 0`, :math:`Q` opens upwards, and
:math:`Q(-1) = Q(0) + m (3m - 4p) < 0`. So on :math:`[-1, 1]` :math:`c` falls, and then
rises or not: no point between is as good as the better end. :math:`c_{-1} = 2 (1 + m)^{-2} - 2p (1 +
m)^{-3}` and :math:`c_1 = 2p (1 - m)^{-3}` are 1.0725 and 1.0547 at the start and
1.0614 and 1.1110 at the finish. So somewhere between they are equal.
:math:`\blacksquare`

The same data, with series added of which nothing is said, show two peaks for more
series, and two best answers: for the Frank those of the row :math:`(u, 1 - u)`.

*What follows.* No change of parameter makes :math:`\ell` concave: that keeps the
number of peaks.

**Convergence is false.** A climb can stop at the lower of two peaks, and which one it
stops at depends on the start. So each fit needs the ceiling below.

The fit in hand, for one number
-------------------------------

**Lemma 5.** *Let* :math:`\ell'' \le K` *on* :math:`[x, x + s]`, :math:`\ell(x) \le T` *and*
:math:`\ell'(x) \le G`. *Then* :math:`\ell(x + r) \le T + G r + K r^2 / 2` *for* :math:`0
\le r \le s`, *and* :math:`\ell'(x + s) \le G + K s`. *And if* :math:`\ell'' \le K` *with* :math:`K
\ge 0` *on* :math:`[x - h, x]`, *then*

.. math::

    \ell'(x) \le \frac{\ell(x) - \ell(x - h)}{h} + \frac{K h}{2} .

*Proof.* Integrate :math:`\ell''` twice. For the last,
:math:`\ell(x - h) = \ell(x) - h \ell'(x) + \int_0^h r \, \ell''(x - h + r) \, dr \le \ell(x) - h
\ell'(x) + K h^2 / 2`. :math:`\blacksquare`

**Lemma 6.** *Let* :math:`P(\theta) = \int P_s(\theta) \, ds` *over a set that does not depend on*
:math:`\theta`, *with* :math:`P_s > 0`, *and let it be allowed to differentiate twice under the integral.
Then* :math:`(\log P)''` *is at most the highest* :math:`(\log P_s)''` *plus a quarter of the square of the length of the range of* :math:`(\log
P_s)'`.

*Proof.* With the shares :math:`P_s / P` for a law of :math:`s`, :math:`(\log P)''` is the
mean of :math:`(\log P_s)''` plus the variance of :math:`(\log P_s)'`. A
variance is at most a quarter of the square of the range. :math:`\blacksquare`

For the copulas here it is allowed: near each :math:`\theta`, :math:`P_s` and its first two
derivatives are below functions of :math:`s` alone that can be integrated.

**Lemma 7.** *For* :math:`\theta_1 < \theta_2` *in one of the four families of Lemma 1, with*
:math:`\theta_1 \ge 0`,
*the chances* :math:`P(\text{all } U_j \le u_j)` *and* :math:`P(\text{all } U_j > u_j)` *are at
least as large with* :math:`\theta_2` *as with* :math:`\theta_1`. *For the Gaussian of two series the same holds in* :math:`\rho`, *and for the AMH in* :math:`\theta`.

*Proof.* Each generator is the Laplace transform of a law of some :math:`V > 0`, and the
copula is that of :math:`U_j = \psi(E_j / V)` with independent standard exponential
:math:`E_j`. Let :math:`V_1` belong to :math:`\theta_1`, which is not independence, and
:math:`\phi = \psi_1^{-1} \circ \psi_2`. With :math:`r = \theta_1 / \theta_2 < 1`,

- Clayton: :math:`\phi(t) = ((1 + \theta_2 t)^r - 1) / \theta_1`; Gumbel: :math:`\phi(t) = t^r`.
  Both are 0 at 0, and their slopes are completely monotone. So :math:`e^{-v
  \phi}` is completely monotone for every :math:`v > 0`, and by Bernstein's theorem it is the
  Laplace transform of a law :math:`G_v`;
- Joe: :math:`e^{-\phi(t)} = 1 - (1 - e^{-t})^r`; Frank: :math:`e^{-\phi(t)} = [1 - (1 - c_2
  e^{-t})^r] / c_1`, with :math:`c_i = 1 - e^{-\theta_i}`. Both are power series in :math:`e^{-t}`
  without negative coefficients, and 1 at :math:`t = 0`. :math:`V_1` is a whole number here, and a
  whole power of such a series is one too: again the transform of a law :math:`G_v`.

Draw :math:`V_1`, then :math:`V_2` from :math:`G_{V_1}`, and set :math:`U_j = \psi_2(E_j / V_2)`.
The transform of :math:`V_2` is :math:`\psi_1(\phi) = \psi_2`, so this is the copula with
:math:`\theta_2`. Given :math:`V_1 = v`,
:math:`P(U_j \le u) = e^{-v \phi(\psi_2^{-1}(u))} = e^{-v \psi_1^{-1}(u)}`, which is what it is with
:math:`\theta_1`, where the :math:`U_j` are independent given :math:`v`. Here they are independent given :math:`V_2`, and each
:math:`P(U_j \le u_j \mid V_2)` falls as :math:`V_2` rises. The mean of a product of functions that
all fall is at least the product of their means (Chebyshev). So given
:math:`v` the chance that all are below is at least that with :math:`\theta_1`; now take the
mean over :math:`V_1`. For "all above" the functions all rise. For :math:`\theta_1` at independence,
let it tend there.

The Gaussian: the slope of :math:`C` in :math:`\rho` is a density (Plackett). The AMH:
:math:`C = uv / (1 - \theta (1-u)(1-v))`. And :math:`P(U > u, V > v) = 1 - u - v + C`.
:math:`\blacksquare`

For the Frank of two series and :math:`\theta < 0`, turn one series.

**Lemma 8.** *Let a series be seen at* :math:`u`, *and let a range* :math:`[0, v]` *or*
:math:`[v, 1]` *not hold* :math:`u`. *With* :math:`d` *the distance of* :math:`u` *and* :math:`v` *on the
scale* :math:`t`, *its chance given* :math:`u` *is at most*

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Family
     - :math:`[0, v]`, :math:`v < u`
     - :math:`[v, 1]`, :math:`v > u`
   * - Clayton
     - :math:`e^{-(1 + \theta) d}`
     - :math:`(1 + 1/\theta) \, e^{-\theta d}`
   * - Gumbel
     - :math:`e^{-(\theta - 1) d}`
     - :math:`(1 - 2 \log(u) / \theta) \, e^{-\theta d}`
   * - Joe
     - :math:`e^{-(\theta - 1) d}`
     - :math:`2 e^{-\theta d}`
   * - Frank
     - :math:`e^{-\theta d}`
     - :math:`e^{-\theta d}`

*Proof.* Let :math:`x`, :math:`y` belong to :math:`u`, :math:`v`, and let :math:`h` be the chance of
:math:`[0, v]`.

*Clayton.* :math:`h = (1 + w)^{-(1 + 1/\theta)}` with :math:`w = e^{\theta (y - x)} - e^{-\theta x} \ge 0`.
For :math:`y > x`, :math:`1 + w \ge e^{\theta (y - x)}`. For :math:`y < x`, :math:`1 - h \le (1 +
1/\theta) w`.

*Gumbel.* :math:`h = \exp(-x (e^W - 1) - (\theta - 1) W)` with :math:`W = \log(A / x)`. For :math:`y > x`,
:math:`W \ge \log(y/x)`. For :math:`y < x`, :math:`W = \log(1 + (y/x)^\theta) / \theta` is at most
:math:`e^{-\theta d} / \theta` and at most :math:`\log 2`, so :math:`e^W - 1 \le 2 W`, and :math:`1 -
h \le x (e^W - 1) + (\theta - 1) W \le (2x + \theta) W`.

*Joe.* With :math:`a = 1 - u`, :math:`b = 1 - v`: :math:`h = a^{\theta - 1} (1 - b^\theta) S^{1/\theta
- 1}`, and :math:`S \ge \max(a, b)^\theta`. For :math:`b > a`, :math:`h \le (a/b)^{\theta - 1}`. For :math:`b < a`,
:math:`S = a^\theta (1 + \tau)` with :math:`\tau \le (b/a)^\theta`, so :math:`h \ge (1 - b^\theta)(1 -
\tau)` and :math:`1 - h \le b^\theta + \tau \le 2 (b/a)^\theta`.

*Frank.* With :math:`\Delta = e^{-\theta u} + e^{-\theta v} - e^{-\theta(u + v)} - e^{-\theta}`,
:math:`h = e^{-\theta u} (1 - e^{-\theta v}) / \Delta`. For :math:`v < u`,
:math:`\Delta - e^{-\theta v} (1 - e^{-\theta v}) = e^{-\theta u} - e^{-\theta} + e^{-\theta v}
(e^{-\theta v} - e^{-\theta u}) \ge 0`. For :math:`v > u`, :math:`1 - h = (e^{-\theta v} -
e^{-\theta}) / \Delta` and :math:`\Delta \ge e^{-\theta u} (1 - e^{-\theta (1 - u)}) \ge e^{-\theta u} (1 -
e^{-\theta (1 - v)})`. :math:`\blacksquare`

**Theorem 5.** *Let* :math:`p` *be the fit and let* :math:`M \ge \ell(p)`. *Suppose that on each side of*
:math:`p` *there are points* :math:`p = x_0, x_1, \ldots, x_m` *going outwards and numbers* :math:`K_j` *with*
:math:`\ell'' \le K_j` *between* :math:`x_j` *and* :math:`x_{j+1}`, *such that the bounds of Lemma 5,
started at* :math:`p` *and started again from values of* :math:`\ell` *at as many points as wanted, stay at
most* :math:`M`. *Suppose that* :math:`x_m` *is the closed end of the range, or that* :math:`\ell \le M` *from*
:math:`x_m` *on. Then* :math:`\ell \le M` *everywhere.*

*Proof.* The cells and what lies past :math:`x_m` cover the range. In each cell Lemma 5
bounds :math:`\ell`. :math:`\blacksquare`

*What the code puts into it.*

- *The numbers* :math:`K_j` rest on a computation: interval arithmetic on formulas for the slope and
  the second derivative of each row's log-likelihood, over the whole cell. For a row seen in
  the series that matter these are the formulas of Lemma 1's proof, whose polynomials have no negative
  coefficients, so that their ranges are their values at the ends. A row known to an interval, and rows
  gathered in a box, use Lemma 6. A chance of ranges is a sum of :math:`2^m` such terms with signs, or, with
  :math:`s_i` the length of the range of series :math:`i` on the scale of :math:`\psi^{-1}`, the
  integral of the positive terms :math:`\prod_i s_i \, |\psi^{(k+m)}(T_0 + \sum_i z_i s_i)|` over
  :math:`z \in [0, 1]^m`, to which Lemma 6 applies. The lower ceiling is taken. The mass in the
  denominator is between its values at the ends of the cell where Lemma 7 covers it (for two series: all four corners of the square, as each is
  :math:`C`, :math:`u - C`, :math:`v - C` or :math:`1 - u - v + C`). Elsewhere it is above the lines from its values at the two ends of the cell, with the steepest slopes that
  the range of its derivative allows.
- *Past* :math:`x_m` each kind of row has a bound, and the sum of the bounds does not rise from :math:`x_m` on.

  - *Seen in two series or more.* The sum of Lemma 1's right sides is concave, so it falls from any point at
    which its slope is not above 0. (For two series the code takes slightly different constants, by the same steps.) For the Gaussian the sum in
    :math:`\eta = \operatorname{artanh} \rho \ge 0` is, by the form of Lemma 4 in Theorem 12, at most a constant plus :math:`N \eta - \frac18 [A
    e^{2\eta} + B e^{-2\eta}]`, with :math:`A` and :math:`B` the sums of :math:`(a - b)^2` and :math:`(a + b)^2`, as :math:`\log \cosh \eta \le \eta`. That
    is concave too. For :math:`\eta < 0` turn one series.
  - *Seen in one.* It is at most Lemma 8's bound for any one of its other ranges :math:`[0, v]` or :math:`[v, 1]`, and at most 1. For
    the Gaussian the chance is :math:`\Phi(w)`, with :math:`w = b \cosh \eta - a \sinh \eta` or minus that, and :math:`w` falls from
    where its slope is below 0 and stays so.
  - *Seen in none.* A row is at most as likely as what it says of some of its series, or with a range made larger. So it is at most the length of the
    range of one series; and with a range :math:`[0, u]` or :math:`[u', u]` in one series and :math:`[v, 1]` or
    :math:`[v, v']` in another it is at most :math:`P(U \le u, V \ge v) = u - C(u, v)`, which falls, as :math:`C` rises by Lemma 7: at most its value at
    :math:`x_m`. For two series and ranges that all start at 0, or all end at 1, it is at most the length shared. Nothing else is used: of
    a row with intervals or mixed ranges it is not said which way it goes.
  - *The mass of a window* divides, so it needs a bound from below. If the window is open at the same side in every series, the mass rises by Lemma 7 and is
    at least its value at :math:`x_m`. If not, it is at least 1 less the mass outside, series by series, where that is above 0; for two series and
    one turned it is at least its limit :math:`u - v`, where that is. For two series with a window that has a right end nothing is proven.
- *Rounding.* Each value of :math:`\ell` is given an allowance, added to :math:`T` and to :math:`G`. The
  theorem then holds if no computed value is off by more. *That the allowance is enough is not proven.* It is
  a multiple of the size of each row's terms. The interval operations are widened by
  16 units in the last place, which is enough if the library's :math:`\exp` and :math:`\log` are within 7:
  assumed as well.
- :math:`M` is the fit's value plus at most :math:`10^{-6}`. A point found higher than that is taken as the new
  start. Where the bounds do not get through within the work allowed, nothing is said.

The Gaussian of several series
------------------------------

:math:`R` is a correlation matrix without a zero eigenvalue. A row has the vector :math:`z` of its normal
scores. Of the rows, :math:`N` (by weight) are seen in every series. Let :math:`W` be the matrix of the mean
products of their scores, :math:`P` the weight of the others seen in at least two series, and
:math:`C \ge P` that of all the others. The :math:`N` rows add, but for a constant,

.. math::

    -\frac{N}{2} f(R) , \qquad f(R) = \log \det R + \operatorname{tr}(R^{-1} W) .

**Theorem 6.** *If* :math:`N > 0` *and* :math:`W` *is not singular, there is a best answer, over all*
:math:`R` *and over the exchangeable ones (all correlations equal), whatever the other rows say.*

*Proof.* A row seen in the set :math:`S` of two series or more is at most the density of those:
:math:`-\frac12 \log \det R_S + \frac12 |z|^2`. For a matrix with ones on its diagonal
:math:`\det R \le \det R_S` (Fischer). The other rows are at most 0. Let :math:`\epsilon` be the least eigenvalue of :math:`R`
and :math:`\omega > 0` that of :math:`W`. The eigenvalues of :math:`R` are at most :math:`D`. So

.. math::

    \ell \le \text{constant} + \frac{N + P}{2} \, D \log \frac{1}{\epsilon} - \frac{N \omega}{2 \epsilon} .

As :math:`\epsilon \to 0` this tends to :math:`-\infty`. The matrices with :math:`\epsilon` at least a
given number are a closed and bounded set, and so are the exchangeable ones among them, and :math:`\ell` is continuous there.
:math:`\blacksquare`

*Open:* :math:`W` singular. For two series Theorem 1 settles it: there is none for rows all at
:math:`a = b` or all at :math:`a = -b`, and there is one for all at :math:`a = 2b`. Truncation is open too.

*Peaks.* There can be more than one. Let all rows be seen, one at each choice of signs of the scores
:math:`(\pm \sqrt s, \ldots, \pm \sqrt s)`, with :math:`s < \frac12`. Then :math:`W = s I`, and at least two matrices are the
best. For the second derivative of :math:`f` at :math:`R = I` along any :math:`E` is :math:`(2s - 1) \operatorname{tr} E^2 < 0`, by
the formula below. So the best, which exists, has some correlation that is not 0. Turn the sign of one of its two series:
:math:`W` stays the same, so the new matrix is as good, and it is another one. The most that there can be is not known.

**Theorem 7.** *Let every row be seen in every series and* :math:`W` *not be singular. Let* :math:`m_j` *be the
eigenvalues of* :math:`R_0^{-1} W` *at the fit* :math:`R_0`, *and* :math:`d = \sum_j (m_j - \log m_j - 1)`. *If*
:math:`d < \log 2 - \tfrac12`, *then all* :math:`R` *at least as good as* :math:`R_0` *are in a convex set on
which* :math:`\ell` *is strictly concave. So there is one best answer.*

*Proof.* Let :math:`E` be a direction, :math:`M = R^{-1/2} E R^{-1/2}` and :math:`A = R^{-1/2} W R^{-1/2}`. Then

.. math::

    \frac{d^2}{dt^2} f(R + t E) = \operatorname{tr} \left( M (2 A - I) M \right) .

(Zwiernik, Uhler and Richards 2017.) It is above 0 for :math:`E \ne 0` where all eigenvalues of :math:`A`,
which are those of :math:`R^{-1} W`, are above :math:`\frac12`. That is where :math:`2 W - R` is positive definite, a convex set. And
:math:`f(R) = \log \det W + \sum_j (m_j - \log m_j)`. If :math:`f(R) \le f(R_0)`, then :math:`\sum_j (m_j - \log m_j - 1) \le
d`. No term is negative, so each is at most :math:`d`. The function :math:`m - \log m - 1` falls up to 1 and is
:math:`\log 2 - \frac12` at :math:`\frac12`. So every :math:`m_j > \frac12`. Two best answers would have a
better one between them. :math:`\blacksquare`

It holds for the exchangeable matrices too, as they are linear in the correlation. For these :math:`W` may first
be averaged over the orders of the series, which does not change :math:`f`.

**Lemma 9.** *Let any of the series of a row be known to ranges, and let* :math:`P` *be the integral of the normal
density over them. Along* :math:`R + tE`, :math:`(\log P)'' \le \frac12 \operatorname{tr} M^2`.

*Proof.* Let :math:`l` be the log of the density at :math:`z` and :math:`q = R^{-1/2} z`. Then
:math:`l' = \frac12 (q^{\mathsf T} M q - \operatorname{tr} M)` and :math:`l'' = \frac12 \operatorname{tr} M^2 -
q^{\mathsf T} M^2 q`. As in Lemma 6, :math:`(\log P)''` is the mean of :math:`l''` plus the variance of :math:`l'`, under the law of
the censored scores :math:`z_c` given what the row says. This law has a density on a box, :math:`e^{-V}` with the second derivative
:math:`H = (R^{-1})_{cc}` of :math:`V`. By the inequality of Brascamp and Lieb (1976) the variance is at most the mean of
:math:`g^{\mathsf T} H^{-1} g`, with :math:`g` the gradient of :math:`l'` in :math:`z_c`. With :math:`J` the matrix that picks the censored
series, :math:`g = J^{\mathsf T} R^{-1/2} M q` and :math:`H = J^{\mathsf T} R^{-1} J`. So

.. math::

    g^{\mathsf T} H^{-1} g = (M q)^{\mathsf T} \, \Pi \, (M q) , \qquad \Pi = R^{-1/2} J (J^{\mathsf T} R^{-1} J)^{-1}
    J^{\mathsf T} R^{-1/2} ,

and :math:`\Pi` is a projection. So it is at most :math:`|M q|^2 = q^{\mathsf T} M^2 q`, which cancels the term in :math:`l''`.
:math:`\blacksquare`

**Theorem 8.** *Let* :math:`W` *not be singular and* :math:`m_0 > \frac12 (1 + C/N)`. *If at every* :math:`R` *at least as good as the
fit all eigenvalues of* :math:`R^{-1} W` *are at least* :math:`m_0`, *then these* :math:`R` *are in a convex set on which*
:math:`\ell` *is strictly concave, and there is one best answer.*

*Proof.* On the convex set where :math:`W - m_0 R` has no negative eigenvalue, the :math:`N` rows add at most :math:`-\frac{N}{2} (2 m_0 - 1)
\operatorname{tr} M^2` to the second derivative. By Lemma 9 the others add at most :math:`\frac{C}{2} \operatorname{tr} M^2` (a row
seen in some series has the density as :math:`P`; one of which nothing is censored is in :math:`N`). The sum is
negative. :math:`\blacksquare`

*How the hypothesis is shown.* Let :math:`g(m) = m - s \log m` with :math:`s = 1 + P/N`, least at :math:`s`.

1. A row seen in :math:`k \ge 2` series is at most :math:`-\frac12 \log \det R + \frac12 |z|^2 (1 - 1/k)`, as no eigenvalue of :math:`R_S` is above
   :math:`k`. The rows seen in fewer have a constant ceiling. As :math:`\log \det R = \log \det W - \sum_j \log m_j`, this gives
   :math:`\ell(R) \le \kappa - \frac{N}{2} \sum_j g(m_j)`. So where :math:`\ell(R) \ge \ell(R_0)`, each :math:`g(m_j) - g(s)` is at most a known number, and each
   :math:`m_j` is between two known numbers.
2. Take the :math:`R` whose least :math:`m_j` is in :math:`[a, a']`, and the others at most :math:`b`. Then :math:`W / b \le R \le W / a` as matrices,
   and so for the blocks. With :math:`V = W_S`, a row seen in :math:`k` series is at most :math:`\frac12 (k \log b - \log \det V - a \, z^{\mathsf T} V^{-1}
   z + |z|^2)`. And the normal density with :math:`R` is at most :math:`(\prod_j m_j / a^D)^{1/2}` times that with :math:`W / a`, as
   :math:`R^{-1} \ge a W^{-1}`; so the same holds for the integral over any ranges. As
   :math:`m_1 \le a'` for the least and :math:`m_j \le b` for the others, that factor is at most :math:`(a' b^{D-1} / a^D)^{1/2}`. With the lower of these for each row as a constant, :math:`\ell(R) \le \kappa' -
   \frac{N}{2} \sum_j (m_j - \log m_j)`, and :math:`\sum_j (m_j - \log m_j - 1)` is at most a known number. For :math:`a' < 1` the least :math:`m_j` takes
   :math:`a' - \log a' - 1` of it or more. What is left lowers :math:`b`, and the step is made again. If nothing is left, no such :math:`R` is as good as the
   fit.
3. When the ranges :math:`[a, a']` so ruled out cover everything from the lowest number of step 1 up to :math:`m_0`, the hypothesis holds. As step 2 needs
   :math:`a' < 1`, this can show it for an :math:`m_0 < 1` only, so with :math:`C < N`.

*The ceiling.* In the convex set of Theorem 7 or 8, Theorems 5 and 6 of the first page bound :math:`\ell` from the slopes at a few points of
the set. Outside it nothing is as good as the fit. *Assumed:* the rounding of the slopes, as there.

*Convergence* is false in general, as there can be several peaks. Under Theorem 7 or 8 a climb from a start at least as good as :math:`R_0`
converges to the best, by Theorem 4 of the first page: the points as good as the start are closed and bounded (Theorem 6), and one has a slope of zero.

The Student-t of two series
---------------------------

The numbers are :math:`\rho` and :math:`\nu > 0`; :math:`e = 1 - \rho^2`. A row seen in both series is *tied* if :math:`u = v`, *opposite* if
:math:`u + v = 1`, and *plain* if neither. (One at :math:`(\frac12, \frac12)` is both of the first two.) With :math:`x`, :math:`y` the scores,
:math:`k_\nu` the density of the Student law at 0, and

.. math::

    b = 1 + \frac{(y - \rho x)^2}{(\nu + x^2) \, e} , \qquad
    c = \frac{1}{2 \pi k_\nu^2} \; e^{-1/2} \; b^{-(\nu + 2)/2} \left( 1 + \frac{y^2}{\nu} \right)^{\nu/2} \sqrt{\frac{\nu + y^2}{\nu
    + x^2}} .

This is the density of :math:`y` given :math:`x` over that of :math:`y`. The two series can change places.

**Theorem 9.** *Let there be no truncation in (b). Let* :math:`T`, :math:`O` *and* :math:`L` *be the weights of the tied, the opposite and the plain
rows, and let* :math:`F` *be the weight of the rows that are ruled out (by* :math:`u = v` *) and* :math:`H` *that of the rows seen in no series whose ranges share one point only.*

*(a)* *If* :math:`T > F + H`, *then* :math:`\ell` *has no bound, and there is no best answer. The same holds for the opposite rows, one series
turned.*

*(b)* *If* :math:`L > T` *and* :math:`L > O`, *then* :math:`\ell` *has a highest point over the Student-t copulas and the Gaussian ones* (:math:`\nu = \infty`).
*It is at a finite* :math:`\nu` *if some Student-t copula is better than every Gaussian one.*

*Proof.* (a) Fix :math:`\nu` with :math:`F (\nu + 1) + H < T`, and let :math:`\rho \to 1`. A tied row has :math:`b \to 1` and :math:`c \ge \gamma \, e^{-1/2}`, with
some :math:`\gamma > 0`. For scores in a bounded set :math:`b \le \text{constant} / e`, so :math:`c \ge \gamma \, e^{(\nu + 1)/2}`; integrated over a part of
its ranges, any row has a likelihood of at least that. A row of :math:`H`, with the ranges up to :math:`w` and from
:math:`w`, holds all points within :math:`\sqrt e` of :math:`(w, w)` on the right sides of it (as scores). There :math:`b` is bounded and
the density is at least :math:`\gamma \, e^{-1/2}`, on an area of the order of :math:`e`: at least :math:`\gamma \, e^{1/2}`. The others tend to numbers
above 0: the law gathers at :math:`u = v`, and a row seen in one series at an end of the range of the other tends to
:math:`\frac12`, as :math:`y - \rho x` over its scale has a symmetric law and the end is at :math:`(1 - \rho) x`, which over the scale tends to 0. So
:math:`\ell \ge \frac12 [T - F (\nu + 1) - H] \log(1/e) - \text{constant} \to \infty`. (The mass of a window is at most 1, and divides.)

(b) Rows not seen in both series are chances, at most 0 in the log. Take any sequence :math:`(\rho_n, \nu_n)`; it is enough that along a part of
it :math:`\ell \to -\infty`, or :math:`(\rho_n, \nu_n)` tends to a point with :math:`|\rho| < 1` and :math:`0 < \nu \le \infty`, where :math:`\ell` is
continuous. (At :math:`\nu = \infty`: the scores and densities tend to the normal ones, evenly for :math:`|\rho|` away from 1.) There are two
ways off, after a choice of the sign of :math:`\rho`: say :math:`\rho_n \ge 0`.

*First,* :math:`\rho_n \to 1` *and* :math:`\nu_n \to \nu^* \in (0, \infty]`. Take :math:`0 < \nu_0 < \nu^*`. The factors of :math:`c` other than :math:`e^{-1/2}` and the
power of :math:`b` are bounded. A row that is not tied has :math:`x \ne y` in the limit, so :math:`(y - \rho x)^2 (\nu + 2) / (2 (\nu + x^2)) \ge \eta > 0` from some :math:`n` on.
With :math:`\mu = (\nu + 2)/2`, :math:`b^{-\mu} \le (1 + \eta / (\mu e))^{-\mu}`. This falls as :math:`\mu` grows, so it is at most its value at
:math:`(\nu_0 + 2)/2`, and :math:`c \le \text{constant} \cdot e^{(\nu_0 + 1)/2}`. A tied row has :math:`c \le \text{constant} \cdot e^{-1/2}`. So
:math:`\ell \le \text{constant} + \frac12 [T - (\nu_0 + 1) L] \log(1/e) \to -\infty`.

*Second,* :math:`\nu_n \to 0`. Then :math:`k_\nu^2 / \nu \to \frac14`, so the first factor of :math:`c` is at most :math:`\text{constant} / \nu`. A score is 0 for :math:`u = \frac12`. For a score :math:`x > 0` with the
chance :math:`\alpha < \frac12` above it, :math:`\alpha = \frac12 (1 + o(1)) \, x^{-\nu}`, so

.. math::

    \log x = \frac{1}{\nu} \left( \log \frac{1}{2 \alpha} + o(1) \right) .

So :math:`(1 + y^2/\nu)^{\nu/2}` is bounded. For a plain row, name the series so that :math:`|x| > |y|`. The two chances :math:`\alpha` differ, so
:math:`|y| / |x| \le e^{-d/\nu}` with some :math:`d > 0` (:math:`y = 0` included), and the root in :math:`c` is at most a constant times :math:`e^{-d/\nu}`. From some
:math:`n` on, :math:`b \ge 1/(2e)`: where :math:`e \ge \frac12` the right side is at most 1, and where :math:`e < \frac12`, :math:`b = 1 + (1 - e)(1 + o(1)) / e`, as
:math:`y / x \to 0` and :math:`\nu / x^2 \to 0`; that is :math:`1/e` less :math:`o(1)/e`. So a plain row has :math:`c \le \frac{\text{constant}}{\nu} \, e^{1/2} e^{-d/\nu}`. A tied row has
:math:`b \ge 1` and :math:`c \le \frac{\text{constant}}{\nu} \, e^{-1/2}`. An opposite row that is not tied has :math:`b \ge 1` and, as :math:`y = -x`, :math:`b \ge 1 + (1 + \rho) / (2 (1 -
\rho)) \ge 1/(2e)`, so :math:`c \le \frac{\text{constant}}{\nu} \, e^{1/2}`. Together, with :math:`N` the weight of the rows seen in both,

.. math::

    \ell \le \text{constant} + N \log \frac{1}{\nu} - \frac{L d}{\nu} + \frac12 (T - L) \log \frac1e \;\to\; -\infty .

For :math:`\rho_n \le 0` turn one series: :math:`O` takes the place of :math:`T`. So the points as good as a given one are closed and bounded, with
:math:`\nu = \infty` counted in. The last sentence is clear. :math:`\blacksquare`

**Theorem 15.** *Let there be no truncation. If the rows are those of Theorem 1(c), towards* :math:`u = v` *or, with one series turned, towards* :math:`u + v = 1`, *no
Student-t copula is the best.*

*Proof.* Each row is a chance: that of a range given one series, or that both series are in their ranges. The density is above 0 everywhere, so the
steps of Theorem 1(c) hold word for word at every :math:`\nu`: each row is below its limit, which is 1 or the length shared and does not depend on
:math:`\nu`. At a fixed :math:`\nu`, as :math:`\rho \to 1`, the other score given :math:`x` has the centre :math:`\rho x` and a scale that tends to 0
as :math:`\sqrt e`. So the law gathers at :math:`u = v`, and every row tends to its limit. The sum comes near the sum of the limits and is
below it everywhere. :math:`\blacksquare`

*Open.* Data that neither (a) nor (b) covers, and truncation in (b). A best answer at a finite :math:`\nu` where the Gaussian is as good as any
that the search found: *not proven* either way. Three series or more: nothing is proven.

*Peaks.* At a fixed :math:`\nu` there can be two that are equally good. For the row :math:`(\frac12, v)`, :math:`x = 0` and :math:`c` depends on :math:`e` alone, as :math:`e^{-1/2} (1
+ y^2 / (\nu e))^{-(\nu + 2)/2}`, which is best at :math:`e = y^2 (\nu + 1) / \nu` where that is below 1, so at two values of
:math:`\rho`. With both numbers free, how many there can be is not known. *Convergence* is false at a fixed :math:`\nu` for that
reason, and not known otherwise. *The fit in hand:* there is no ceiling. The scores move with :math:`\nu`, and a bound on how fast they do is
missing.

Vines
-----

The likelihood of a vine is a sum with one term for each pair. The arguments of a pair in a later tree depend on the parameters of the
earlier ones.

**Theorem 10.** *Let every pair after the first tree be the independence copula, and every row be seen in every series. Then there is a best answer if and only if
each pair of the first tree has one, and it is these together. If each pair's fit is proven within* :math:`g_j` *of its best, the
vine's is within* :math:`\sum_j g_j`.

*Proof.* The later terms are 0. The rest is a sum of functions of separate parameters. :math:`\blacksquare`

*Open:* every other vine, in all four statements. A proof for each pair in turn, the earlier ones held, is not one for the vine: the
search goes on over all parameters together, and that sum of best values is no ceiling. More than one peak is
possible, as it is for one pair, and so convergence is false.

A dependence that follows covariates
------------------------------------

Row :math:`i` has its own parameter, at :math:`\eta_i = w_i^{\mathsf T} g`, with :math:`w_i` its row of the design (the intercept included) and
:math:`g` the :math:`q` coefficients. The regressions of the margins are held. A link takes :math:`\eta` to the parameter, one-to-one. For the Frank it is
:math:`\theta = \eta`, for the Gaussian :math:`\rho = \tanh \eta`. For the Clayton, Gumbel and Joe independence is at
:math:`\eta \to -\infty`. Without a covariate on the dependence these are the theorems for one number, with each row at its own margins.

**Theorem 11.** *Let the design have as many different rows as columns, and full rank. Then there is a best answer if and only if each group of equal
rows, on its own, has one at a finite* :math:`\eta`. *Ceilings of the groups add up.*

*Proof.* The :math:`\eta` of the groups are a one-to-one linear function of :math:`g`, so they are free of each other, and
:math:`\ell` is a sum of one function of each. :math:`\blacksquare`

So for the Clayton, Gumbel and Joe a group whose best is independence, and only that, leaves no best answer.

**Theorem 12.** *For the Frank and the Gaussian, let the design of the rows that are seen in both series, with* :math:`u \ne v` *and* :math:`u
+ v \ne 1`, *have full rank. Then there is a best answer.*

*Proof.* Every row not seen in both series is at most 0. For the Frank, :math:`k = 2` in Lemma 1 and its mirror image, with
:math:`\theta / (1 - e^{-\theta}) \le 1 + \theta`, give :math:`\log c \le \log(1 + |\eta|) - |\eta| d`, with :math:`d = \min(|u - v|, |u + v - 1|)`. For the Gaussian, Lemma
4 in :math:`\eta` reads

.. math::

    \log c = \log \cosh \eta - \tfrac18 \left[ (a - b)^2 e^{2 \eta} + (a + b)^2 e^{-2 \eta} \right] + \tfrac14 (a^2 + b^2)
    \le |\eta| - \tfrac14 \eta^2 d + \tfrac14 (a^2 + b^2) ,

with :math:`d = \min((a - b)^2, (a + b)^2)`, as :math:`e^{2x} \ge 2 x^2` for :math:`x \ge 0`. Rows with :math:`d_i = 0` are covered, without the falling term.

*Frank.* :math:`\sum n_i d_i |w_i^{\mathsf T} g|` is a norm of :math:`g`, as the rows with :math:`d_i > 0` have full rank. So :math:`\ell \le C + N \log(1 + c |g|) - \epsilon |g|`, with :math:`\epsilon > 0`.
*Gaussian.* :math:`\sum n_i d_i \eta_i^2` is at least :math:`\epsilon |g|^2` for the same reason, against at most :math:`c |g|`. In both :math:`\ell \to -\infty` as
:math:`|g| \to \infty`, and :math:`\ell` is continuous. :math:`\blacksquare`

**Theorem 13.** *On a box* :math:`B` *of coefficients around* :math:`g_0` *let* :math:`K_i` *be at least the second derivative of row* :math:`i` *in*
:math:`\eta_i`, *wherever* :math:`g \in B`. *Let* :math:`M = \sum_i n_i K_i w_i w_i^{\mathsf T}` *and* :math:`G = \nabla \ell(g_0)`. *Then for* :math:`g_0 + h \in B`

.. math::

    \ell(g_0 + h) \le \ell(g_0) + G^{\mathsf T} h + \tfrac12 h^{\mathsf T} M h ,

*and if all eigenvalues of* :math:`M` *are negative, this is at most* :math:`\ell(g_0) + \frac12 G^{\mathsf T} (-M)^{-1} G`.

*Proof.* Taylor's formula along the line from :math:`g_0`, on which :math:`\ell'' = \sum n_i \ell_i'' (w_i^{\mathsf T} h)^2`. Then the
highest value of a quadratic. :math:`\blacksquare`

*The ceiling for a fit of the Frank or the Gaussian.* Theorem 12's bounds give a box outside which everything is below the fit. Inside it, one
box around the fit has the second bound, and the rest is split into boxes until the bound of Theorem 13 on each, or that of Theorem
12, is below the fit's value. The :math:`K_i` rest on a computation, as in Theorem 5, and the allowance for rounding is assumed as there. With rows known to an
interval nothing is said.

*Peaks and convergence.* With an intercept alone it is the fit of one number: two peaks are possible, and convergence is false. The most that there can be is
not known. *Open:* the Clayton, Gumbel, Joe and AMH with a covariate that is not a group.

Margins and copula fitted together
----------------------------------

Two series. Each margin has a location :math:`\mu_d` and a scale :math:`\sigma_d > 0`, both free, on :math:`y = x` or :math:`y = \log x`: :math:`z_d = (y_d - \mu_d) /
\sigma_d` has the density :math:`\varphi` and the distribution function :math:`\Phi`, *of the same kind for both series*, one of the four laws of the first
page. Rows are seen in both series, or censored in any way in one or both. There is no truncation.

**Theorem 14.** *Let* :math:`N` *be the weight of the rows seen in both series, and* :math:`m` *the most weight of these on one line of the* :math:`(y_1,
y_2)` *plane. If* :math:`N > 2 m`, *there is a best answer over the four parameters of the margins and that of the copula, for*

1. *the Clayton, Gumbel, Joe and AMH, also with both series turned, with any of the four laws;*
2. *the Frank and the Gaussian, and any of the others with one series turned, with the normal or the logistic law.*

*Proof.* It takes five steps. :math:`C` and :math:`\kappa` are numbers above 0 that do not depend on the parameters, not the same
at each place. For a score :math:`z` let :math:`p = \min(\Phi(z), 1 - \Phi(z))`.

*Step 1: the laws.* For each of the four,

.. math::

    p \le C e^{-\kappa |z|} , \qquad \kappa \, p \le \varphi \le C p \, (1 + \log(1/p)) .

For the first, Lemma 2 of the first page. For the second, in the lower tail :math:`\varphi / \Phi` tends to 1 for the Weibull's law and the logistic; is :math:`e^{-z} = \log(1 / \Phi)`
for the GumbelLEV's; and for the normal is at least :math:`|z|` and at most :math:`|z| + 1/|z|`, with :math:`\log(1/p) \ge z^2/2`. The upper tails are the
same with the first and third law changing places, and between the tails all is bounded and above 0.

So powers of :math:`1 + \log(1/p)` do not matter: they are at most :math:`C p^{-\epsilon}` for any :math:`\epsilon > 0`. Let :math:`p_1`, :math:`p_2` belong to :math:`z_1`,
:math:`z_2`, and let :math:`Z = |z_1 - z_2|`.

*Step 2: the copulas.* *For every parameter, or for each sign of it for the Frank and the Gaussian,*

.. math::

    \sum_i n_i \log c(u_i, v_i) \le C + N \log^+ \frac{1}{\Delta} + \sum_i n_i E_i , \qquad \Delta = \max_i \delta_i ,

*with*

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Family
     - :math:`\delta`
     - :math:`e^E`
   * - Clayton
     - :math:`|\log u - \log v|`
     - :math:`1 / \max(u, v)`
   * - Joe
     - :math:`|\log(1-u) - \log(1-v)|`
     - :math:`1 / \max(1 - u, 1 - v)`
   * - Gumbel
     - :math:`|\log(-\log u) - \log(-\log v)|`
     - :math:`\max(1, 1/x_0) / \max(u, v)`
   * - Frank, :math:`\theta \ge 0`
     - :math:`|u - v|`
     - 1
   * - Gaussian, :math:`\rho \ge 0`
     - :math:`|a - b|`
     - :math:`e^{(a^2 + b^2)/4}`

Here :math:`x_0 = -\log \min(u, v)`. Let :math:`\tau = \theta - \theta_0 \ge 0`, with :math:`\theta_0` the value of
independence. By Lemma 1 with :math:`k = 2`, :math:`\log c \le \log(1 + \tau) - \tau \delta + E + C`. (For the Gumbel, :math:`(\tau + 2 x_0) / x_0 \le 2 (1 + \tau) \max(1, 1/x_0)`.) As
:math:`\sum n_i \delta_i \ge \kappa \Delta`, the sum is at most :math:`N \log(1 + \tau) - \kappa \tau \Delta + \sum n_i E_i + C`, and the highest value of this over :math:`\tau \ge 0` is as said. For
the Gaussian and :math:`\rho \ge \frac12`, Lemma 4 gives at most :math:`\frac{N}{2} \log \frac1e - \frac{\kappa \Delta^2}{e} + \sum n_i E_i`, with the same highest value; for
:math:`0 \le \rho \le \frac12` the first term is bounded. For negative parameters turn the second series: the law is symmetric, so :math:`1 - \Phi(z_2) = \Phi(-z_2)`, and
:math:`-z_2` takes the place of :math:`z_2`.

For the AMH, by Theorem 4(b)'s formula, :math:`c \le 3 / \max(u, v)`: for :math:`\theta \ge 0`, :math:`\Delta_\theta = 1 - \theta (1-u)(1-v)` is at least :math:`1 - \theta`, at least
:math:`\max(u, v)` and at least :math:`\sqrt{uv}`; for :math:`\theta < 0` it is at least 1, and :math:`c \le 2`. So it is the Clayton's line without the term in :math:`\Delta`.

*Step 3: one row.* *For every* :math:`0 \le r < 2`

.. math::

    \max(1, \delta^{-r}) \; \varphi(z_1) \, \varphi(z_2) \, e^E \le C \min(Z, 1)^{-r} (p_1 p_2)^\kappa .

Let :math:`u < v`, so :math:`z_1 < z_2`. The median is :math:`z^*`.

(i) *Both in the upper half,* :math:`u \ge \frac12`, so :math:`p_1 \ge p_2`. As :math:`-\log(p_2 / p_1) = \int_{z_1}^{z_2} \varphi / (1 - \Phi) \ge \kappa Z`,

.. math::

    v - u = p_1 - p_2 \ge p_1 (1 - e^{-\kappa Z}) \ge \kappa \, p_1 \min(Z, 1) .

*Clayton and Frank:* :math:`\delta \ge v - u` and :math:`e^E \le 2`. By step 1 the left side is at most :math:`C \min(Z, 1)^{-r} p_1^{1-r} p_2` times powers of :math:`1 + \log(1/p)`. And
:math:`p_1^{1-r} p_2 = (p_1 p_2)^{1 - r/2} (p_2/p_1)^{r/2} \le (p_1 p_2)^{1 - r/2}`, a positive power, as :math:`r < 2`. (The factor :math:`\max(1, \cdot)` is the case :math:`r = 0`.)
*Gumbel:* :math:`-\log \Phi \le 2 (1 - \Phi)` here, so :math:`\delta = \int \varphi / (\Phi \cdot (-\log \Phi)) \ge \kappa Z`. And :math:`e^E \le C / p_1`, as :math:`x_0 \ge 1 - u =
p_1`. The left side is at most :math:`C \min(Z, 1)^{-r} p_2` times logs, and :math:`p_2 \le (p_1 p_2)^{1/2}`.

(ii) *One in the lower half,* :math:`u < \frac12`. *Clayton:* :math:`\delta = \int_{z_1}^{z_2} \varphi / \Phi`, and :math:`\varphi / \Phi \ge \kappa` up to :math:`z^* + 1`, so :math:`\delta \ge \kappa
\min(Z, 1)`. If :math:`v \ge \frac12`, :math:`e^E \le 2` and the left side is at most :math:`C \min(Z, 1)^{-r} (p_1 p_2)^{1/2}`. If :math:`v < \frac12`, :math:`\varphi(z_2) / v \le C (1 + \log(1/p_2))` and
:math:`p_1 \le p_2`, so it is at most :math:`C \min(Z, 1)^{-r} p_1^{1/2}`, and :math:`p_1^{1/2} \le (p_1 p_2)^{1/4}`.
*Gumbel:* :math:`x_0 \ge \log 2`, so :math:`e^E \le 2/v`. In :math:`\delta` there is :math:`-\log \Phi \le -\log u` more in the denominator: :math:`\delta \ge \kappa \min(Z, 1) / (1 + \log(1/p_1))`, one more log.
*Frank:* if :math:`v < \frac12` too, it is (i) seen from the other side. If not, :math:`[z_1, z_2]` holds :math:`z^*`, near which :math:`\varphi \ge \kappa`, so :math:`\delta \ge \kappa \min(Z, 1)`.

(iii) *The Joe* is the Clayton with :math:`1 - u`, :math:`1 - v` for :math:`u`, :math:`v` and the mirrored law, which is one of the four.

(iv) *Gaussian.* :math:`p = 1 - \Phi(|a|) \le \frac12 e^{-a^2/2}`, so :math:`e^{a^2/4} \le C p^{-1/2}`, and :math:`\varphi \varphi e^E` is at most :math:`(p_1 p_2)^{1/2}` times
logs. The slope of :math:`a` in :math:`z` is :math:`\varphi(z)` over the normal density at :math:`a`, which is at most :math:`C p (1 + \log(1/p))`: so it is at least :math:`\kappa / (1 +
\log(1/p))`. Between :math:`z_1` and :math:`z_2`, :math:`p \ge \min(p_1, p_2)`. So :math:`\delta \ge \kappa Z` over logs.

(v) *AMH:* :math:`r = 0` in the Clayton's.

*Step 4: rows on and off a line.* Take any sequence of parameters. :math:`z_1 - z_2` is a linear function of :math:`(y_1, y_2)`, with the coefficients :math:`1/\sigma_1` and
:math:`-1/\sigma_2`. Let :math:`s` be the larger of :math:`1/\sigma_1`, :math:`1/\sigma_2`. Along a part of the sequence, :math:`(z_1 - z_2)/s` tends to a linear function that is not
constant, or its constant term is unbounded and it is unbounded at every row. So there is a line such that every row off it has :math:`Z \ge \kappa s` from some point on. Let
:math:`Q` be the rows off it. Their weight is :math:`N_Q \ge N - m > N/2`. Put :math:`r = N / N_Q < 2`. As :math:`\Delta \ge \delta_i` for each,

.. math::

    N \log^+ \frac1\Delta = \sum_{i \in Q} n_i \, r \log^+ \frac1\Delta \le \sum_{i \in Q} n_i \, r \log^+ \frac{1}{\delta_i} .

Use step 3 with this :math:`r` for the rows in :math:`Q` and with :math:`r = 0` for the others, and :math:`\log p \le C - \kappa |z|`. For every parameter of the
copula

.. math::

    \ell_{\text{seen}} \le C + N \log^+ \frac1s - N \log \sigma_1 - N \log \sigma_2 - \kappa \sum_i n_i \left( |z_{i1}| + |z_{i2}| \right) .

A row seen in one series adds at most :math:`C - \kappa |z_d| - \log \sigma_d` times its weight, one seen in none at most 0. Let :math:`N'` be the weight of the first kind.

*Step 5: every way off.* Let :math:`\sigma_1 \le \sigma_2`, or change the series; so :math:`s = 1/\sigma_1`. Go on to a part of the sequence along which :math:`\sigma_1`, :math:`\sigma_2`,
:math:`\mu_1`, :math:`\mu_2` tend to limits, infinity among them.

- :math:`\sigma_1 \to 0`. The logs add at most :math:`(2N + N') \log(1/\sigma_1) + C`. Two of the :math:`N` rows have different :math:`y_1`, as they are not all on one line. For these
  :math:`|z_{i1}| + |z_{j1}| \ge |y_{i1} - y_{j1}| / \sigma_1`. So :math:`\ell \to -\infty`.
- :math:`\sigma_1 \to \infty`. Then :math:`N \log^+(1/s) - N \log \sigma_1 = 0`, and :math:`-N \log \sigma_2 \to -\infty`. The rows seen in one series add nothing that grows.
- :math:`\sigma_1` *tends to a number above 0*. If :math:`\sigma_2 \to \infty`, :math:`-N \log \sigma_2 \to -\infty`. If :math:`\sigma_2` has a finite limit and some :math:`|\mu_d| \to \infty`, then
  :math:`|z_{id}| \to \infty` for every row.
- *All four tend to finite limits, with* :math:`\sigma_1, \sigma_2 > 0`. Then the copula's parameter leaves every closed and bounded part of its range, or the sequence stays in such a
  part. In the limit the rows off one line have :math:`u \ne v` (:math:`u + v \ne 1` at the negative end), so :math:`\ell \to -\infty` as in Theorem 1(a), evenly for margins near
  their limits, as the constants of Lemmas 1 and 4 are continuous.

So :math:`\ell` tends to :math:`-\infty` along a part of every sequence that leaves the closed and bounded sets, and it is continuous.
:math:`\blacksquare`

*For the AMH the two laws may be of different kinds.* The term in :math:`\Delta` is absent, so step 4 needs no line, and step 3 is wanted for
:math:`r = 0` only: for :math:`u < v < \frac12`, :math:`\varphi_1(z_1) \le C p_1 (1 + \log(1/p_1))` and :math:`\varphi_2(z_2) / v \le C (1 +
\log(1/p_2))` with :math:`p_1 \le p_2`, each by its own law; and for :math:`v \ge \frac12` the bound :math:`1/v \le 2` is enough.

**The condition cannot simply be dropped.** *The Clayton with Weibull margins has no best answer for the three log ages* :math:`(0, 0)`, :math:`(1, 1)`, :math:`(2, 2.05)`, *where*
:math:`N = 3` *and* :math:`m = 2`.

*Proof.* Take both scales :math:`\frac12` and both locations such that :math:`e^{z} = \log \theta` for the age 2. Let :math:`\theta \to \infty`. With :math:`\lambda = \log \theta`, the six values of :math:`e^z`
are :math:`e^{-4} \lambda` twice, :math:`e^{-2} \lambda` twice, and :math:`\lambda` and :math:`e^{0.1} \lambda`; and :math:`1 - u = \theta^{-e^z / \lambda}`. The densities :math:`\varphi = e^z e^{-e^z}` multiply to a power of
:math:`\lambda` times :math:`\theta^{-2 e^{-4} - 2 e^{-2} - 1 - e^{0.1}}`. For the first two rows :math:`u = v`, and :math:`c = (1 + \theta) \, u^{-2 - 2\theta} (2 u^{-\theta} - 1)^{-2 - 1/\theta} \ge (1 +
\theta) / 8`. For the third :math:`u^{-\theta} \to e` and :math:`v^{-\theta} \to 1`, so :math:`c / \theta \to e \cdot e^{-2}`. The likelihood is therefore at least a constant times a power of :math:`\lambda`
times :math:`\theta^{2 - 2 e^{-4} - 2 e^{-2} - e^{0.1}}`, and the exponent is above 0.58. :math:`\blacksquare`

*Open.* :math:`N \le 2m` in general; two margins of different kinds; the Frank, the Gaussian and one series turned with the Weibull's or GumbelLEV's law; truncation; margins with a third parameter or covariates; three
series or more; the Student-t.

*Peaks, convergence, and the fit in hand:* not known, not known, and not proven. The likelihood is not concave in the copula's parameter (Theorem 4), and no
ceiling over all five is known.

What the code does with the conditions
--------------------------------------

Probabilities are computed. Two count as different where they are more than :math:`10^{-12}` apart, and as one only where they
are the same number, neither cut off next to 0 or 1 nor rounded in turning a series. Where they are neither, nothing is said. A fit is refused
only where Theorem 1 with :math:`S > 0`, or 1(c), or Theorem 9(a), shows that there is no best answer. A refusal is the
theorem's answer for the computed numbers: where only the margins' rounding made two probabilities equal, the exact ones could have
a best answer. For :math:`S = 0` the fit is compared with bounds on what lies further out, as past :math:`x_m` above, and where these are not low
enough ``maximum_exists`` answers ``None``, as it does wherever neither side is proven.

Sources
-------

- H. J. Brascamp and E. H. Lieb (1976), On extensions of the Brunn-Minkowski and Prékopa-Leindler theorems, *J. Functional Analysis* 22.
- A. G. Khovanskii (1991), *Fewnomials*, American Mathematical Society.
- R. L. Plackett (1954), A reduction formula for normal multivariate integrals, *Biometrika* 41.
- P. Zwiernik, C. Uhler and D. Richards (2017), Maximum likelihood estimation for linear Gaussian covariance models, *J. Royal Statistical Society B* 79.
