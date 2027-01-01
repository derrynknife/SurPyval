:orphan:

Moments and Spacings Without a Search
=====================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorem 6a. In Lean with limits: Lemma 1 (for
``Weibull``, left out: the formulas with the digamma function, the slopes at 0 and their
bounds, that `G` is strictly convex, and the sign of the third slope: the Lean proof
goes by a product instead); Lemma 2 (for ``Weibull``, left out: that it is strictly so;
the slope at 0); Theorem 1 (for ``Weibull``, left out: rounding; rounding); Theorem 5
(for ``Weibull``, left out: that both eigenvalues of the matrix of second slopes are
below 0. The climb halves its step until the measure gains enough, and takes any
matrices whose eigenvalues stay between two numbers above 0: that those of the page's
steps do so, that the whole step is taken from some step on, and that the distance is
then squared, are not proven. Lemma 5 is not in these files); Theorem 6 (for
``Weibull``, left out: the rows are as they are given to the measure: that the package
first joins the stays of a life is not in it). Everything else is worked out here, and
Lean has not checked it, also where this page calls it proven. :doc:`/What Is Proven`
says what the difference is.

.. (the end of what Lean has)

*In plain words.*

- **Moments.** The Weibull and the LogLogistic whose mean and variance are those
  of the ages are found by solving one equation for the shape. Written in the
  right way, Newton's steps go to its root from one side only, and the number of
  steps is known beforehand: **five** for a Weibull and **four** for a
  LogLogistic bring the shape within :math:`10^{-16}` of itself but for rounding,
  whatever the ages are (Theorems 1 and 3). The scale is a formula. Nothing has
  to be guarded, and there is nothing to wait for.
- **Spacings.** For seven families, on data with failures at two different ages (or
  two at one age, or some range, and a unit that is known to have failed before that
  age or after it), the measure has one peak, and curves down strictly in every direction at every
  point. So Newton's steps, halved where
  they overshoot, reach that peak from any start (Theorem 5). How far the
  measure can still rise at the end is worked out there. How many steps it takes
  is not proven.
- **Spacings in windows.** Whether there is one window for all units or one of its
  own for each, they are the likelihood of the same made-up rows, each seen in the
  window of its unit (Theorem 6). So what finds and proves the highest peak of a
  likelihood in windows does so for them.

"The likelihood page" is :doc:`/Proofs That a Fit Has a Solution`, and "the
page on other measures" is ``proofs/other_measures``. Their theorems are used by
their numbers there. :math:`m` is the mean of the ages and :math:`v > 0` their
variance: the ages are above 0 and not all the same. There is no offset, no
parameter held and, but for Theorem 6, no window. That each pair of equations has
exactly one solution is Theorem 4 of the page on other measures. It is proven here
again on the way.


Moments: the Weibull
--------------------

Let :math:`t = 1 / \beta`, one over the shape. The mean is
:math:`\alpha \Gamma(1 + t)` and the mean square
:math:`\alpha^2 \Gamma(1 + 2t)`. So the two equations are

.. math::

    G(t) = c , \qquad
    G(t) = \log \Gamma(1 + 2t) - 2 \log \Gamma(1 + t) , \qquad
    c = \log \left( 1 + \frac{v}{m^2} \right) > 0 ,

and :math:`\alpha = m / \Gamma(1 + t)`.

**Lemma 1.** *For* :math:`t > 0`

.. math::

    G'(t) = \psi(t + \tfrac12) - \psi(t + 1) + 2 \log 2 , \qquad
    G''(t) = \int_0^\infty \frac{s \, e^{-(t + 1/2) s}}{1 + e^{-s/2}} \, ds .

*So* :math:`G'' > 0` *and* :math:`G''' < 0`. *Also* :math:`G(0) = G'(0) = 0`,
:math:`G''(0) = \pi^2 / 3`, :math:`G(1) = \log 2`, *and* :math:`0 < G' < 2 \log
2`.

*Proof.* :math:`G' = 2 \psi(1 + 2t) - 2 \psi(1 + t)`. The duplication formula
:math:`\psi(2z) = \frac12 \psi(z) + \frac12 \psi(z + \frac12) + \log 2` at
:math:`z = t + \frac12` gives the first form. From
:math:`\psi'(z) = \int_0^\infty s e^{-zs} / (1 - e^{-s}) \, ds`,

.. math::

    G''(t) = \psi'(t + \tfrac12) - \psi'(t + 1)
    = \int_0^\infty s \, e^{-(t + 1/2) s} \,
    \frac{1 - e^{-s/2}}{1 - e^{-s}} \, ds ,

and :math:`1 - e^{-s} = (1 - e^{-s/2})(1 + e^{-s/2})`. What is integrated is
above 0. Under the integral sign, which is allowed as :math:`e^{-s/2}` times any
power of :math:`s` has a finite integral, each further slope in :math:`t` brings
a factor :math:`-s`: so :math:`G''' < 0`. By its definition :math:`G(0) = 0` and
:math:`G'(0) = 2 \psi(1) - 2 \psi(1) = 0`, and
:math:`G''(0) = 4 \psi'(1) - 2 \psi'(1) = \pi^2 / 3`.
:math:`G(1) = \log 2! - 2 \log 1!`. :math:`G'` rises from 0, and
:math:`\psi(t + 1) - \psi(t + \frac12)` is above 0. :math:`\blacksquare`

**Lemma 2.** :math:`H = \sqrt G` *is strictly concave on* :math:`t > 0`, *with*
:math:`H(0) = 0` *and* :math:`H'(0) = \pi / \sqrt 6`.

*Proof.* :math:`4 G^{3/2} H'' = 2 G G'' - G'^2 = -N`. :math:`N(0) = 0`, and
:math:`N' = 2 G' G'' - 2 G' G'' - 2 G G''' = -2 G G''' > 0`. So :math:`N > 0`.
Near 0, :math:`G = \pi^2 t^2 / 6 + O(t^3)`. :math:`\blacksquare`

So :math:`G` lies between a line and a parabola in this sense: it is convex, and
its root is concave. The first keeps Newton's steps for :math:`\sqrt G = \sqrt c`
long, and the second keeps them from going too far.

**Theorem 1.** (Five steps.) *There is exactly one root* :math:`t^* > 0` *of*
:math:`G(t) = c`. *Let*

.. math::

    t_0 = \max \left( \frac{\sqrt{6 c}}{\pi} , \; \frac{c}{2 \log 2} \right) ,
    \qquad
    t_{k+1} = t_k + \frac{2 \sqrt{G(t_k)} \, \left( \sqrt c - \sqrt{G(t_k)}
    \right)}{G'(t_k)} .

*Then* :math:`\frac12 t^* \le t_0 \le t_1 \le \dots \le t^*`, *and with*
:math:`e_k = 1 - t_k / t^*`

.. math::

    e_{k+1} \le \frac{e_k^2}{2 - e_k} , \qquad
    e_k \le \frac12 , \; \frac16 , \; \frac1{66} , \; \frac1{8646} , \;
    \frac1{149\,497\,986} , \; 2.3 \cdot 10^{-17}
    \quad (k = 0, \dots, 5) ,

*for every* :math:`c > 0`: *whatever the ages are and however many.*

*Proof.* :math:`G` rises strictly from 0, and without limit as it is convex. So
there is one root.

*The step* is Newton's for :math:`H(t) = \sqrt c`, as
:math:`H' = G' / (2 \sqrt G)`. Let :math:`0 < t < t^*`. :math:`H` is concave, so
:math:`\sqrt c = H(t^*) \le H(t) + H'(t) (t^* - t)`: the step from :math:`t` is
at most :math:`t^* - t`, and above 0. So all steps go up and none passes
:math:`t^*`.

*It is long enough.* Let :math:`\rho = \sqrt{G(t) / c} < 1`. :math:`G` is convex,
so :math:`G'(t) \le (c - G(t)) / (t^* - t)`, and the step is at least

.. math::

    \frac{2 \sqrt G \, (\sqrt c - \sqrt G)}{c - G} \, (t^* - t)
    = \frac{2 \sqrt G}{\sqrt c + \sqrt G} \, (t^* - t)
    = \frac{2 \rho}{1 + \rho} \, (t^* - t) .

What is left of the way is at most :math:`(1 - \rho) / (1 + \rho)` of it. As
:math:`H` is concave and :math:`H(0) = 0`, :math:`\rho = H(t) / H(t^*) \ge
t / t^*`. With :math:`e = 1 - t / t^*` that share is at most
:math:`e / (2 - e)`, and :math:`e / (2 - e)` of :math:`e` is left.

*The start is not above* :math:`t^*`. By Lemma 2 :math:`\sqrt G \le \pi t /
\sqrt 6`, and by Lemma 1 :math:`G \le 2 t \log 2`. At :math:`t^*` these say that
both numbers in :math:`t_0` are at most :math:`t^*`.

*It is at least half of it.* If :math:`t^* \ge 1`: :math:`G` is convex with
:math:`G(0) = 0` and :math:`G(1) = \log 2`, so :math:`c = G(t^*) \ge t^* \log 2`
and :math:`c / (2 \log 2) \ge t^* / 2`. If :math:`t^* \le 1`: :math:`H` is
concave with :math:`H(0) = 0` and :math:`H(1) = \sqrt{\log 2}`, so
:math:`\sqrt c \ge t^* \sqrt{\log 2}` and
:math:`\sqrt{6 c} / \pi \ge 0.649 \, t^*`.

*The numbers.* :math:`e^2 / (2 - e)` rises with :math:`e`, and is
:math:`1 / (n (2n - 1))` at :math:`e = 1 / n`. From :math:`n = 2` this gives 6,
66, 8646, 149 497 986 and :math:`4.46 \cdot 10^{16}`. (Where a step starts at
:math:`t^*` itself it stays there.) :math:`\blacksquare`

Computation, which proves nothing, found the start never below 0.58 of the root,
and four steps leaving at most :math:`1.1 \cdot 10^{-15}` of it. The fifth costs
four gamma functions and rests on no such finding.

**As a product.** From :math:`\Gamma(1 + z) = \prod_n (1 + 1/n)^z / (1 + z/n)`

.. math::

    \frac{\Gamma(1 + 2t)}{\Gamma(1 + t)^2} = \prod_{n \ge 1}
    \frac{(1 + t/n)^2}{1 + 2t/n}
    = \prod_{n \ge 1} \left( 1 + \frac{t^2}{n (n + 2t)} \right) .

Each factor rises with :math:`t`, as :math:`t^2 / (n + 2t)` does: a second proof
that there is one answer. All its terms are above 0, so that nothing cancels.
That is how :math:`G` is worked out for a small :math:`t`, where the two logs
nearly cancel: the first factor by itself, and for the others the sum in the next
lemma.

**Lemma 3.** *For* :math:`0 \le t < 1`

.. math::

    G(t) = \log \left( 1 + \frac{t^2}{1 + 2t} \right)
    + \sum_{k \ge 2} (-1)^k \left( \zeta(k) - 1 \right) \frac{2^k - 2}{k} \, t^k .

*After the term* :math:`k` *the rest is at most*
:math:`2 t^{k+1} / (1 - t)` *in size.*

*Proof.* For :math:`n \ge 2` and :math:`2t < n`,
:math:`2 \log(1 + t/n) - \log(1 + 2t/n) = \sum_{k \ge 2} (-1)^k (2^k - 2)
t^k / (k n^k)`: the terms with :math:`k = 1` cancel. The sum over
:math:`n \ge 2` and :math:`k` of the sizes is finite, so the order can be
changed, and :math:`\sum_{n \ge 2} n^{-k} = \zeta(k) - 1`. This is at most
:math:`2^{-k} + \int_2^\infty x^{-k} dx = 2^{-k} (k + 1) / (k - 1)`, so that
term :math:`k` is at most :math:`(k + 1) t^k / (k (k - 1)) \le 2 t^k` in size.
:math:`\blacksquare`

**What rounding does.**

**Theorem 2.** *The root moves with* :math:`c` *by*
:math:`\frac12 \le d \log t^* / d \log c \le 1`. *So if* :math:`c` *is wrong by a
part* :math:`\varepsilon` *of itself, and* :math:`G` *is worked out to within a
part* :math:`\varepsilon'`, *the root is wrong by at most a part*
:math:`\varepsilon + \varepsilon'` *of itself, but for terms of second order.*

*Proof.* The slope is :math:`G / (t G')` at :math:`t^*`. :math:`G` is convex with
:math:`G(0) = 0`, so :math:`t G' \ge G`. :math:`H` is concave with
:math:`H(0) = 0`, so :math:`t H' \le H`, which is :math:`t G' \le 2 G`.
:math:`\blacksquare`

No data are hard, then. For ages that nearly agree :math:`c` is small, and it has
to be worked out from the ages less their mean: :math:`v` as the mean square less
the square of the mean would lose the digits that Theorem 2 asks for. A mistake of
:math:`\delta` in every age less the mean makes one of :math:`2 \delta / \sqrt v`
in :math:`v`, in parts of itself: ages of 1000 that differ by
:math:`10^{-9}`, held to 16 digits, say what their spread is to four digits, and
no method can say more of the shape.


Moments: the LogLogistic
------------------------

The mean and the variance exist for a shape :math:`\beta > 2`. With
:math:`w = \pi / \beta` in :math:`(0, \pi / 2)`, :math:`E X = \alpha w / \sin w`
and :math:`E X^2 = \alpha^2 \, 2w / \sin 2w`, so that
:math:`1 + v / m^2 = \tan(w) / w`. Let :math:`s = w^2`, in
:math:`(0, \pi^2 / 4)`, and turn both sides over:

.. math::

    P(s) = p , \qquad P(s) = 1 - \sqrt s \cot \sqrt s , \qquad
    p = \frac{v}{m^2 + v} \quad \text{in } (0, 1) .

Then :math:`\beta = \pi / \sqrt s` and :math:`\alpha = m \sin(w) / w`.

**Lemma 4.** *For* :math:`0 \le s < \pi^2`

.. math::

    P(s) = 2 \sum_{n \ge 1} \frac{s}{n^2 \pi^2 - s}
    = 2 \sum_{k \ge 1} \zeta(2k) \left( \frac{s}{\pi^2} \right)^k .

*It rises strictly and is convex, and* :math:`P''` *rises.* :math:`P(0) = 0`,
:math:`P'(0) = \frac13`, :math:`P(\pi^2 / 4) = 1`, *and*
:math:`P'' \le 2 P' / (\pi^2 - s)`.

*Proof.* The first sum is the expansion
:math:`w \cot w = 1 + 2 \sum_n w^2 / (w^2 - n^2 \pi^2)`. Each of its terms is
:math:`\sum_k (s / n^2 \pi^2)^k`, which gives the second. All of its coefficients
are above 0, so :math:`P`, :math:`P'` and :math:`P''` rise. :math:`P'(0) =
2 \zeta(2) / \pi^2`, and :math:`\cot(\pi / 2) = 0`. With :math:`N = n^2 \pi^2`
the term :math:`s / (N - s)` has the slope :math:`N / (N - s)^2` and the second
slope :math:`2 N / (N - s)^3`, which is :math:`2 / (N - s) \le
2 / (\pi^2 - s)` times the first. :math:`\blacksquare`

**Theorem 3.** (Four steps.) *There is exactly one root* :math:`s^*` *of*
:math:`P(s) = p` *in* :math:`(0, \pi^2 / 4)`. *Let*

.. math::

    s_0 = \min \left( 3 p , \; \frac{\pi^2}{4} \right) , \qquad
    s_{k+1} = s_k - \frac{P(s_k) - p}{P'(s_k)} .

*Then* :math:`s_0 \ge s_1 \ge \dots \ge s^*`, *and with*
:math:`\delta_k = s_k / s^* - 1`

.. math::

    \delta_{k+1} \le \frac{\delta_k^2}{3} , \qquad
    \delta_k \le 0.216 , \; 0.0156 , \; 8.1 \cdot 10^{-5} , \;
    2.2 \cdot 10^{-9} , \; 1.7 \cdot 10^{-18}
    \quad (k = 0, \dots, 4) ,

*for every* :math:`p` *in* :math:`(0, 1)`.

*Proof.* :math:`P` rises from 0 to 1 on that range, so there is one root. It is
convex with :math:`P'(0) = \frac13`, so :math:`P(s) \ge s / 3` and
:math:`s^* \le 3p`: the start is not below the root. It is below its chord from 0
to :math:`\pi^2 / 4`, so :math:`p \le 4 s^* / \pi^2`. Then
:math:`s_0 / s^* \le 3 p / s^* \le 12 / \pi^2 = 1.2159`.

Let :math:`s \ge s^*`. As :math:`P` is convex its tangent at :math:`s` is nowhere
above it, so it reaches :math:`p` at or after :math:`s^*`: a step goes down and
does not pass the root. By Taylor's formula there is a :math:`\xi` in
:math:`[s^*, s]` with

.. math::

    s_{\text{next}} - s^* = \frac{P''(\xi)}{2 P'(s)} (s - s^*)^2
    \le \frac{P''(s)}{2 P'(s)} (s - s^*)^2 \le \frac{(s - s^*)^2}{\pi^2 - s}
    \le \frac{4}{3 \pi^2} (s - s^*)^2 ,

as :math:`P''` rises and :math:`s \le \pi^2 / 4`. Divide by
:math:`s^* < \pi^2 / 4`: the factor is at most :math:`\frac13`.
:math:`\blacksquare`

**Theorem 4.** *The root moves with* :math:`p` *by*
:math:`8 / \pi^2 \le d \log s^* / d \log p \le 1`.

*Proof.* The slope is :math:`P / (s P')`. It is at most 1, as :math:`P` is convex
with :math:`P(0) = 0`. Its inverse is
:math:`s P' / P = \sum_k k \zeta(2k) r^k / \sum_k \zeta(2k) r^k` with
:math:`r = s / \pi^2`: a weighted mean of :math:`k`, whose weights move to larger
:math:`k` as :math:`r` rises. So it rises, up to its value at
:math:`s = \pi^2 / 4`. There :math:`P = 1` and :math:`P' = \frac{1}{2w}
(w / \sin^2 w - \cot w) = \frac12`, so it is :math:`\pi^2 / 8`.
:math:`\blacksquare`

*A shape near 2.* Nothing goes wrong there: :math:`P` and its slopes are finite at
the end of the range, :math:`s = \pi^2 / 4`. It is where the ages scatter very
much, :math:`p \to 1`. :math:`P` is convex, with :math:`P = 1` and
:math:`P' = \frac12` there, so :math:`p \ge 1 - \frac12 (\pi^2 / 4 - s^*)`. That
is :math:`s^* \le \frac{\pi^2}{4} (1 - 8 (1 - p) / \pi^2)`, and as
:math:`(1 - y)^{-1/2} \ge 1 + y / 2`

.. math::

    \beta - 2 \ge \frac{8}{\pi^2} (1 - p) , \qquad
    1 - p = \frac{m^2}{m^2 + v} .

For :math:`n` ages above 0, with their number :math:`n` below the sum of squares in
:math:`v`, :math:`v < (n - 1) m^2`, so that :math:`1 - p > 1 / n`: by moments no
LogLogistic fitted to :math:`n` ages has a shape nearer to 2 than
:math:`0.8 / n`. The shape is right to the last digits. The distance from 2 is a
small difference of two numbers, and loses some of its own.

*The sum* in Lemma 4 is how :math:`P` is worked out. With its term for
:math:`n = 1` by itself it is :math:`2 r / (1 - r) + 2 \sum_k (\zeta(2k) - 1)
r^k`, :math:`r = s / \pi^2 \le \frac14`. All terms are above 0 and nothing
cancels. :math:`\zeta(2k) - 1 \le 3 \cdot 4^{-k}` (as in the proof of Lemma 3),
so each term is below :math:`3 \cdot 16^{-k}`.


The other families with two moments given
-----------------------------------------

``from_moments`` makes a distribution from a mean :math:`m` and a standard
deviation :math:`\sqrt v` that were given, and not worked out from ages. It takes
the families for which the two fix the parameters.

**Theorem 7.** *For each family below there is exactly one member with the mean*
:math:`m` *and the variance* :math:`v > 0`, *for just the pairs named, and it is
the one given. Write* :math:`c = v / m^2`.

.. list-table::
   :header-rows: 1
   :widths: 18 24 34 24

   * - Family
     - Pairs
     - Why there is one
     - Parameters
   * - Weibull
     - :math:`m > 0`
     - Theorem 1
     - Theorem 1
   * - LogLogistic
     - :math:`m > 0`
     - Theorem 3
     - Theorem 3
   * - LogNormal
     - :math:`m > 0`
     - :math:`c = e^{\sigma^2} - 1` rises from 0 without limit
     - :math:`\sigma^2 = \log(1 + c)`, :math:`\mu = \log m - \sigma^2 / 2`
   * - Gamma (rate :math:`\beta`)
     - :math:`m > 0`
     - :math:`m = \alpha / \beta`, :math:`c = 1 / \alpha`
     - :math:`\alpha = 1 / c`, :math:`\beta = \alpha / m`
   * - InverseGaussian
     - :math:`m > 0`
     - :math:`m = \mu`, :math:`c = \mu / \lambda`
     - :math:`\mu = m`, :math:`\lambda = m / c`
   * - BirnbaumSaunders
     - :math:`m > 0`, :math:`c < 5`
     - below
     - below
   * - Normal
     - all
     - :math:`m = \mu`, :math:`v = \sigma^2`
     - themselves
   * - Logistic
     - all
     - :math:`m = \mu`, :math:`v = \pi^2 \sigma^2 / 3`
     - :math:`\sigma = \sqrt{3 v} / \pi`
   * - Gumbel, GumbelLEV
     - all
     - :math:`v = \pi^2 \sigma^2 / 6`, :math:`m = \mu \mp \gamma_e \sigma`
     - :math:`\sigma = \sqrt{6 v} / \pi`, :math:`\mu = m \pm \gamma_e \sigma`
   * - Uniform
     - all
     - :math:`m = (a + b) / 2`, :math:`v = (b - a)^2 / 12`
     - :math:`m \mp \sqrt{3 v}`
   * - Beta
     - :math:`0 < m < 1`, :math:`v < m (1 - m)`
     - with :math:`T = \alpha + \beta`: :math:`m = \alpha / T`,
       :math:`v = m (1 - m) / (T + 1)`, which falls from :math:`m (1 - m)` to 0
     - :math:`T = m (1 - m) / v - 1`, :math:`\alpha = m T`,
       :math:`\beta = (1 - m) T`
   * - NegativeBinomial (from 1 on)
     - :math:`m > 1`, :math:`v > m - 1`
     - :math:`m - 1 = r (1 - p) / p`, :math:`v = (m - 1) / p`
     - :math:`p = (m - 1) / v`, :math:`r = (m - 1) p / (1 - p)`
   * - BetaGeometric (from 1 on)
     - :math:`m > 1`, :math:`v > m (m - 1)`
     - :math:`m - 1 = b / (a - 1)`, :math:`v = m (m - 1) \, a / (a - 2)` for
       :math:`a > 2`, which falls from infinity to :math:`m (m - 1)`
     - with :math:`k = v / (m (m - 1))`: :math:`a = 2k / (k - 1)`,
       :math:`b = (a - 1)(m - 1)`

*A family with one parameter is fixed by its mean, which rises or falls strictly
with it: Exponential* (:math:`m = 1 / \lambda`, :math:`v = m^2`), *Rayleigh*
(:math:`m = \sigma \sqrt{\pi / 2}`, :math:`v = (4 / \pi - 1) m^2`), *Poisson*
(:math:`m = \mu`, :math:`v = m`) *and Geometric* (:math:`m = 1 / p`,
:math:`v = m (m - 1)`, :math:`m > 1`). *Another variance than that has no member.*

*Proof.* In each line the third column gives the moments by the parameters, and
the fourth undoes them. For a BirnbaumSaunders with :math:`a = \alpha^2`,
:math:`m = \beta (1 + a / 2)` and :math:`v = \beta^2 a (1 + 5a / 4)`, so

.. math::

    c = \frac{a (1 + 5a/4)}{(1 + a/2)^2} , \qquad
    \frac{dc}{da} = \frac{(1 + 5a/2)(1 + a/2) - a (1 + 5a/4)}{(1 + a/2)^3}
    = \frac{1 + 2a}{(1 + a/2)^3} > 0 :

:math:`c` rises from 0 to 5, which it does not reach. Then
:math:`\frac{5 - c}{4} a^2 + (1 - c) a - c = 0`, whose roots have a product below 0.
The one above 0 is

.. math::

    a = \frac{2 (c - 1 + \sqrt{1 + 3c})}{5 - c}
    = \frac{2c}{1 - c + \sqrt{1 + 3c}} , \qquad \beta = \frac{m}{1 + a/2} ,

the second form for :math:`c \le 1` and the first above it, so that neither
cancels. :math:`\blacksquare`

**Theorem 8.** (What a sample's moments can say.) *Let* :math:`m` *and* :math:`v` *be
the mean and the variance, with their number* :math:`N \ge 2` *below it, of ages
above 0, counts included. Then* :math:`c = v / m^2 < N - 1`. *So the LogNormal with
these two moments has* :math:`\sigma < \sqrt{\log N}`, *and the Weibull a shape above*
:math:`\min(1, \log 2 / \log N)`, *whatever the ages are.*

*Proof.* The ages over their mean, :math:`r_i`, sum to :math:`N` and are above 0, so
:math:`\sum r_i^2 < (\sum r_i)^2 = N^2` and :math:`c = \sum r_i^2 / N - 1 < N - 1`.
Then :math:`\sigma^2 = \log(1 + c) < \log N`. For the Weibull
:math:`G(t) = \log(1 + c) < \log N`; if :math:`t \ge 1`, :math:`G(t) \ge t \log 2`, as
in the proof of Theorem 1. :math:`\blacksquare`

So :math:`\sigma` is below 1.74 with 20 ages and below 2.31 with 200. A sample from a
law that scatters more than that cannot show it by its mean and variance. (A LogNormal
fitted with ``how="MOM"`` is not concerned: it takes the moments of the logs.)

A known offset :math:`\gamma` moves the mean alone: :math:`m - \gamma` takes the place
of :math:`m`. A family with three parameters or more has whole curves of members with
the same two moments. For a Gompertz and a DiscreteWeibull nothing is shown here.


Spacings
--------

By Theorem 6 of the page on other measures the measure is the log-likelihood
:math:`\ell(a, b)` of made-up rows, :math:`b = 1 / \sigma > 0` and
:math:`a = \mu / \sigma`: with failures at the ages :math:`x_1 < \dots < x_k`, one
unit found failed at :math:`x_1`, one that failed between each two neighbours, one
still running at :math:`x_k`, :math:`n_j - 1` exact failures at :math:`x_j`, and
the censored units as they are, ranges among them. It is strictly concave for the seven families
unless every row ends at one age. To take Newton's steps something more is needed:
that the matrix of second slopes is nowhere singular. A strictly concave function
can be flat to the second order at a point, as :math:`-x^4` is at 0.

Let :math:`h = \log \varphi`, :math:`h'' < 0`, as on the likelihood page, and for
:math:`p < q` let :math:`g(p, q) = \log \int_p^q \varphi`.

**Lemma 5.** *Move the ends at the speeds* :math:`p'` *and* :math:`q'`. *Then the
second slope of* :math:`g` *along the way is*

.. math::

    g'' = - E \left[ \theta'(W)^2 - h''(W) \, \theta(W)^2 \right] , \qquad
    \theta(w) = \frac{(1 - r(w)) \, \varphi(p) \, p' + r(w) \, \varphi(q) \, q'}
    {\varphi(w)} ,

*where* :math:`W` *has the density* :math:`\varphi / \int_p^q \varphi` *between*
:math:`p` *and* :math:`q`, *and* :math:`r` *is its distribution function. It is
below 0 unless* :math:`p' = q' = 0`. *With* :math:`p = -\infty` *it is so with*
:math:`\varphi(p) p' = 0`, *and is below 0 unless* :math:`q' = 0`; *with*
:math:`q = \infty` *likewise.*

*Proof.* Let :math:`I = \int_p^q \varphi`, :math:`A = \varphi(p) / I`,
:math:`B = \varphi(q) / I` (0 for an infinite end) and
:math:`D = B q' - A p'`. From :math:`g' = D`,

.. math::

    g'' = B h'(q) q'^2 - A h'(p) p'^2 - D^2 .

Write :math:`f = \varphi / I` for the density of :math:`W`. Then
:math:`f \theta = (1 - r) A p' + r B q' = A p' + r D`, and as :math:`r' = f`,
:math:`(f \theta)' = f D`, that is :math:`\theta' = D - h' \theta`. So

.. math::

    \left( f h' \theta^2 \right)' = (f \theta)' h' \theta + f \theta h'' \theta
    + f \theta h' \theta' = f \left[ D h' \theta + h'' \theta^2
    + h' \theta (D - h' \theta) \right] ,

and

.. math::

    f \left( \theta'^2 - h'' \theta^2 \right) + \left( f h' \theta^2 \right)'
    = f \left[ D^2 - 2 D h' \theta + h'^2 \theta^2 + 2 D h' \theta
    - h'^2 \theta^2 \right] = f D^2 .

Integrate from :math:`p` to :math:`q`. :math:`\theta(p) = p'` and
:math:`\theta(q) = q'`, so that

.. math::

    E \left[ \theta'^2 - h'' \theta^2 \right] = D^2 - B h'(q) q'^2
    + A h'(p) p'^2 = - g'' .

For an infinite end the boundary term :math:`f h' \theta^2` has to go to 0
there. Let :math:`p = -\infty`. Then
:math:`f \theta = r D`, and :math:`f h' \theta^2 = D^2 r^2 h' / f`. As :math:`h`
is concave with a finite integral of :math:`e^h`, :math:`h'` tends to a limit
:math:`L \in (0, \infty]` and falls from it. For :math:`x \le w`,
:math:`h(x) \le h(w) + h'(w) (x - w)`, so once :math:`h'(w) > 0`,
:math:`r(w) \le f(w) / h'(w)`. The term is at most :math:`D^2 r \to 0`. The other
end is the same seen in a mirror.

*Below 0.* What :math:`E` is taken of is not below 0, and :math:`-h'' > 0`. It is
0 only if :math:`\theta` is 0 throughout. Then its values at the finite ends are 0.
:math:`\blacksquare`

This is Lemma 1 of the likelihood page to the second order: :math:`\theta` is the
speed at which its map :math:`T` starts to move the points of the interval.

**Theorem 5.** *Let there be, for one of the seven families, failures at two
different ages; or failures at one age* :math:`x`, *two or more of them or some
range, and a unit found failed before* :math:`x`, *still running after it, or in a
range that ends before it or starts after it. Then the matrix of second slopes of* :math:`\ell`
*has both eigenvalues below 0 at every* :math:`(a, b)` *with* :math:`b > 0`.
*Take from any start the steps*

.. math::

    \theta + s \, d , \qquad d = - \left( \nabla^2 \ell \right)^{-1} \nabla \ell ,

*with* :math:`s = 1`, *halved until* :math:`b > 0` *and* :math:`\ell` *has gone up
by at least* :math:`\frac{s}{4} \nabla \ell^{\mathsf T} d`. *They converge to the
one best answer. From some step on* :math:`s = 1`, *and then the distance from it
after a step is at most a constant times the square of that before.*

*Proof.* *The matrix.* Move :math:`(a, b)` at the speed :math:`(a', b') \ne 0`.
An exact failure at :math:`y` adds :math:`-b'^2 / b^2 + h'' \cdot (b' y - a')^2`,
which is below 0: if :math:`b' = 0` then :math:`a' \ne 0`. For a range Lemma 5
says that it adds less than 0 unless :math:`b' e - a' = 0` at each of its finite
ends :math:`e`, and 0 then. If there is an exact failure among the rows that is
all. If not, there are failures at two ages, or a range, and so ends at two
different times: :math:`b' e - a'` cannot be 0 at both.

*The steps.* By Theorem 7 of the page on other measures there is one best answer,
and the proof of Theorem 2 of the likelihood page shows that the points at which
:math:`\ell` is at least its value at the start are a closed and bounded set
:math:`K` in :math:`b > 0`. On :math:`K` the eigenvalues of the matrix are
continuous and below 0, so they lie between two numbers below 0. So
:math:`P = -(\nabla^2 \ell)^{-1}` is as a climb needs it, and Theorem 4 of the
likelihood page says that the steps converge.

*Near the end.* :math:`\nabla^2 \ell` has bounded slopes on :math:`K` and a little
around it, so :math:`\ell(\theta + d) - \ell(\theta) = \nabla \ell^{\mathsf T} d -
\frac12 d^{\mathsf T} P^{-1} d + O(|d|^3) = \frac12 \nabla \ell^{\mathsf T} d +
O(|d|^3)`. As :math:`\nabla \ell^{\mathsf T} d = d^{\mathsf T} P^{-1} d` is at
least a constant times :math:`|d|^2`, this is more than a quarter of it once
:math:`|d|` is small, and the whole step is taken. That the distance is then
squared is Newton's theorem. :math:`\blacksquare`

With one failure alone among the units (the third case of Theorem 7 there) the
steps would have to start from a point that is better than every flat law. That
case, and data with no best answer, are left to the search as before.

**The fit in hand** is proven by Theorems 5 and 6 of the likelihood page on the
made-up rows: three points around the answer whose slopes cancel give the most by
which :math:`\ell` can be higher anywhere. This is of the log of the product of
the spacings. SurPyval's own measure is minus this, divided by the number of
units.

**Rows that are narrow.** The chance of a range is worked out by its log, so that a
start far away does not make it 0. Where a range is narrow its chance is a small
difference of two large ones, and its slopes are differences of numbers of the
size of one over its width. There

.. math::

    \int_p^q \varphi(w) \, dw = \int_{y_p}^{y_q} b \, \varphi(b y - a) \, dy ,

*a range is a mean of exact failures.* With :math:`\lambda(y) = \log b + h(b y -
a)` and :math:`Y` the age inside the range,

.. math::

    \nabla g = E \left[ \nabla \lambda(Y) \right] , \qquad
    \nabla^2 g = E \left[ \nabla^2 \lambda(Y) \right]
    + \operatorname{Var} \left[ \nabla \lambda(Y) \right] ,

in which nothing cancels as the width goes to 0: the variance goes to 0 by itself.
The three means are taken by a rule with a few points.


Spacings in windows
-------------------

A unit seen in the window :math:`(l, r]` would not be in the data had it failed
outside it. With one window for all units the measure takes every chance and every
density over the window's chance :math:`F(r) - F(l)`. Units can have windows of
their own: :math:`(l_i, r_i]`, with :math:`l_i` the age at which the unit came
under observation. Then each factor belongs to a unit, and is a chance given that
unit's window:

- For each age :math:`x_j` at which a unit is known to have failed, one of the
  :math:`n_j` units has *the gap*: the first of them to come under observation, and
  of those the one with the latest end. Let its window be :math:`(l, r]`. It was
  seen to fail neither before :math:`l` nor by :math:`x_{j-1}`, the age of the
  failure before. So the gap starts at :math:`p_j = \max(x_{j-1}, l)`, and at
  :math:`l` for the first, and the factor is

  .. math::

      \frac{F(x_j) - F(p_j)}{F(r) - F(l)} .

- The unit that has the last gap, at :math:`x_k`, also has the one after it,
  :math:`(F(r) - F(x_k)) / (F(r) - F(l))`, if :math:`r > x_k`. At the very end of
  its window there is no room for one, and it is left out.
- Every other unit that failed at :math:`x_j` adds the density
  :math:`f(x_j) / (F(r_i) - F(l_i))` in its own window.
- Every other unit adds the chance of what is known of it, over the chance of its
  own window: :math:`F(r_i) - F(x)` if it was still running at :math:`x`,
  :math:`F(x) - F(l_i)` if it was found failed at :math:`x`, and
  :math:`F(q) - F(p)` if it failed between :math:`p` and :math:`q`.

With one window for all this is the measure above. The choice of the unit that has
the gap makes the measure the same whatever the order of the rows.

*A life in several rows.* A row that comes under observation at the very age at which
another was last seen running is read as the same unit going on, if that is so of every
row that starts late: then no window is left, and the measure is that of the joined
lives. (The likelihood is the same either way. The spacings are not: the gap of a unit
that came late starts no earlier than it came.) One late start that meets no such end
and all the rows are taken as they are.

**Theorem 6.** *The log of the product of spacings in windows is the log-likelihood
of made-up rows: one that failed in* :math:`(p_j, x_j]` *for each* :math:`j`,
*seen in the window of the unit that has the gap; one still running at*
:math:`x_k` *in the window of its unit, if that has room;* :math:`n_j - 1` *exact
failures at* :math:`x_j`, *each in its own window; and the censored units as they
are, each in its own window. This is so for any family. Each made-up row but the
exact failures has a chance of at most 1. Without a failure at a known age the
measure is the likelihood of the data.*

*Proof.* Term by term: each factor is the chance or the density of one made-up row,
given that it is in its window. A row's range is inside its window, as
:math:`l \le p_j < x_j \le r`, so its chance is at most the window's. Without a
failure at a known age there are no gaps, and the rows are the data.
:math:`\blacksquare`

A row that fills its window has a chance of 1 under every law that gives the window a
chance. It is left out, unless all do.

**Theorem 6a.** (With an offset.) *Let the laws be Weibulls with an offset*
:math:`\gamma`, *a scale and a shape, and let any row have a window with or without a
start and with or without an end.*

1. *Theorem 6 holds as it is for every such law under which every window has a chance,
   wherever its offset is: the product of spacings is the likelihood of the same made-up
   rows. The first gap of a unit watched from the start has no start of its own.*
2. *So a ceiling over the cells of* :doc:`offsets_mixtures`, *Theorem 11h, for the
   made-up rows is one for the product of spacings of every Weibull with an offset and a
   shape of 1 or more under which every window has a chance; and if the log product of a
   Weibull with an offset is within a number of it, none of these is above that Weibull
   by more than that number.*
3. *If two units or more failed at the first age at which, or by which, a unit is known to
   have failed, the product has no upper limit, and there is no best answer. (A unit still
   running is known to have failed by the end of its window, if it has one.)*

*Proof.* 1. The proof of Theorem 6 says nothing of the law: each factor is the chance or
the density of one made-up row, given its window, and a gap without a start is the chance
to have failed by its end. 2. The made-up rows, but for those that fill their window, are
rows of that page: a gap ends at an age after its start and in the window of its unit. So
its Theorem 11h is of them, and by part 1 the likelihood that it is about is the product;
the rows left out have a chance of 1. (The offset has to be before the end of their windows
too, or the units could not have been seen: the first known age, up to which the cells
go, is that of every made-up row, and these count.) 3. Of the units that failed at that age
:math:`x_1` one has the gap, and each other is a made-up failure at :math:`x_1` itself.
Every age by which a made-up row is known to have failed is :math:`x_1` or later. So
Theorem 5 of that page is of the made-up rows. :math:`\blacksquare`

In windows the measure is no longer concave in general, without an offset either, and can
have more than one peak.
Those of a Weibull, a Gumbel, a GumbelLEV, a Normal and a LogNormal are followed as
the peaks of any likelihood in windows are, and the ceiling over all parameters that
shows a fit to be the highest is the one used there
(:doc:`/proofs/counting_peaks`). So are those of a Logistic and a LogLogistic
(:doc:`/proofs/logistic_peaks`).


What is not proven
------------------

- How many steps the spacings take. Theorem 5 says that they arrive and that the
  last ones are quick. On random samples it was four to six.
- How closely the slopes of the spacings are computed: the assumption named under
  Theorem 6 of the likelihood page.
- Anything about a parameter held, for which the search is used as before, or about the
  steps in a window. With an offset and windows nothing is known of shapes below 1, but
  for part 3 of Theorem 6a and for data that one age explains
  (:doc:`offsets_mixtures`, Theorem 11c).
