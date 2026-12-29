When a Fit Has a Solution: the Mathematics
==========================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1 and 2; Theorems 1, 2, 3 and 5. In Lean
with limits: Theorem 4 (left out: that a start better than every flat law exists is
inside the proof of `looked_best_iff` and has no theorem of its own); Theorem 6 (left
out: that each slope is computed to within `ρ` is the premise, as on the page: it is
about rounding). Everything else is worked out here, and Lean has not checked it, also
where this page calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

:doc:`When a Fit Has a Solution` says which data have a solution, model by
model. This page works out why, for the location and scale families, and the
pages in ``docs/proofs`` do so for the other models. (SurPyval's answers call this
page by the name of its file, "Proofs That a Fit Has a Solution".)

Every case is written out, so that anyone can follow it with pencil and paper, and
it can still be wrong. No number of random samples shows that it is right: samples
are used to look for mistakes, here and in the code that uses it.

Four statements are wanted for each model and fitting method:

1. **Existence.** The condition on the data under which there is a best answer,
   and why there is none without it.
2. **Uniqueness.** There is one best answer, and no lower peak to be stopped at.
   Not every model has this.
3. **Convergence.** A search that climbs gets to the best answer. The argument has
   to say from which starts, and which kind of search.
4. **The fit in hand.** A computer rounds, and stops after finitely many steps.
   So whether the numbers it returned are the best answer is a question for each
   fit, and needs an argument of its own.

This page has them for the location and scale families, on any mix of
failures, running units, units found failed and intervals, without truncation:
the first in Theorems 2 and 3, the second in Theorem 1, the third in Theorem 4
and the last in Theorems 5 and 6. Theorem 4 is about one kind of climb, from any
start, or, where every unit was only found failed or still running, from a start
better than the same chance of failure at every age. SurPyval's own searches are
not shown to be of that kind, and nothing rests on it: each fit is held to
Theorems 5 and 6, or to one for its own way of fitting, however it was found, on the
one assumption about computed slopes that is named there.

The families and the data
-------------------------

Write :math:`y` for the log of the age (Weibull, LogNormal, LogLogistic) or for
the age itself (Normal, Logistic, Gumbel, GumbelLEV). In each family

.. math::

    y = \mu + \sigma W , \qquad \sigma > 0 ,

where :math:`W` has a density :math:`\varphi` that does not depend on the
parameters. Let :math:`\Phi` be its distribution function and
:math:`h = \log \varphi`:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Family
     - :math:`h(w)`
   * - LogNormal, Normal
     - :math:`-w^2 / 2 - \log \sqrt{2 \pi}`
   * - LogLogistic, Logistic
     - :math:`w - 2 \log(1 + e^w)`
   * - Weibull, Gumbel
     - :math:`w - e^w`
   * - GumbelLEV
     - :math:`-w - e^{-w}`

In all four :math:`\varphi` is above 0 everywhere, and :math:`h''` is continuous
and below 0 everywhere: :math:`h` is *strictly concave*. Nothing else is used of
them below.

Change the parameters to

.. math::

    a = \mu / \sigma , \qquad b = 1 / \sigma > 0 , \qquad
    \text{so that} \quad W = b y - a .

This is one-to-one and smooth both ways, so a highest point in
:math:`(a, b)` is one in :math:`(\mu, \sigma)`, or in the Weibull's
:math:`(\alpha, \beta)`, and the other way round.

There are finitely many rows. Row :math:`i`, with the count or weight
:math:`n_i > 0`, says that its unit failed in the range from :math:`l_i` to
:math:`r_i`, on the scale of :math:`y`, with
:math:`-\infty \le l_i < r_i \le \infty`, or is an exact failure, with the finite
time :math:`l_i = r_i = y_i`. A row that allows every time says nothing and is left
out. (So is a unit still running at age 0, where :math:`y` is the log age:
:math:`l_i = -\infty` and :math:`r_i = \infty`.) A DiscreteWeibull's failure at
the count :math:`k` is the range from :math:`\log(k - 1)` to :math:`\log k`.
Some row is left. The log-likelihood is, but for a constant,

.. math::

    \ell(a, b) = \sum_{\text{exact}} n_i \left[ \log b + h(b y_i - a) \right]
    + \sum_{\text{ranges}} n_i \log \left[ \Phi(b r_i - a) - \Phi(b l_i - a)
    \right] .

It is finite and continuous for every :math:`a` and every :math:`b > 0`.

Two lemmas
----------

**Lemma 1.** *For* :math:`p < q` *let*
:math:`g(p, q) = \log \int_p^q \varphi(w) \, dw`. *Then* :math:`g` *is concave
in* :math:`(p, q)`. *At the point halfway between* :math:`(p_0, q_0)` *and*
:math:`(p_1, q_1)` *it is the mean of its values at the two only if*
:math:`p_0 = p_1` *and* :math:`q_0 = q_1`. *The same holds where* :math:`p` *is*
:math:`-\infty` *in both, or* :math:`q` *is* :math:`\infty` *in both.*

*Proof.* Let :math:`I_0` and :math:`I_1` be the two integrals. Let :math:`T` map
the first interval onto the second, rising, such that

.. math::

    \frac{1}{I_0} \int_{p_0}^{w} \varphi = \frac{1}{I_1} \int_{p_1}^{T(w)}
    \varphi , \qquad \text{so} \qquad T'(w) = \frac{I_1}{I_0} \,
    \frac{\varphi(w)}{\varphi(T(w))} .

Then :math:`S(w) = (w + T(w)) / 2` maps the first interval onto the one halfway.
There :math:`S' = (1 + T') / 2 \ge \sqrt{T'}`, and
:math:`\varphi(S) \ge \sqrt{\varphi(w) \, \varphi(T(w))}`, as :math:`h` is
concave. The integral over the interval halfway is therefore

.. math::

    \int \varphi(S(w)) \, S'(w) \, dw \;\ge\; \int \sqrt{\varphi(w) \,
    \varphi(T(w))} \sqrt{\frac{I_1}{I_0} \frac{\varphi(w)}{\varphi(T(w))}} \, dw
    = \sqrt{\frac{I_1}{I_0}} \int_{p_0}^{q_0} \varphi = \sqrt{I_0 I_1} .

So :math:`g` halfway is at least the mean of its two values, and a continuous
function for which this holds is concave. If the two sides are equal, so are
the two continuous functions under the integrals, at every :math:`w`. As
:math:`h` is strictly concave, :math:`\varphi(S) = \sqrt{\varphi(w)
\varphi(T(w))}` needs :math:`T(w) = w`. Then the two intervals are the same.
:math:`\blacksquare`

**Lemma 2.** *There are* :math:`A, B > 0` *with*
:math:`\varphi(w) \le A e^{-B |w|}` *for every* :math:`w`. *So an interval whose
points all have* :math:`|w| \ge D` *has a chance of at most*
:math:`(2 A / B) e^{-B D}`.

*Proof.* :math:`h` is concave, and :math:`e^h` has a finite integral over the
whole line. So :math:`h` falls somewhere on the right and rises somewhere on the
left, and it lies below its tangent at each of those points. The two tangents
are lines that go to :math:`-\infty` to the right and to the left.
:math:`\blacksquare`

Concavity and uniqueness
------------------------

**Theorem 1.** :math:`\ell` *is concave on* :math:`b > 0`. *It is strictly
concave if some row is an exact failure, or if the finite ends of the ranges are
not all the same time. Then it has at most one highest point, no other peak,
and no other point at which its slope is zero.*

*Proof.* :math:`\log b` is concave. :math:`b y_i - a`, :math:`b l_i - a` and
:math:`b r_i - a` are linear in :math:`(a, b)`. A concave function of linear
functions is concave (for the ranges, Lemma 1), and so is a sum.

Suppose that at the point halfway between :math:`(a, b)` and :math:`(a', b')`
the value is the mean of the two. Then this is so for every row. An exact
failure gives :math:`b = b'` from :math:`\log b`, and then
:math:`b y_i - a = b' y_i - a'` from :math:`h`, so :math:`a = a'`. A range gives
:math:`b e - a = b' e - a'` at each of its finite ends :math:`e`, by Lemma 1. Two
such ends at different times give :math:`b = b'` and :math:`a = a'`. So the two
points are the same one, which is strict concavity.

A strictly concave function is below its tangent plane at every other point.
Where its slope is zero that plane is level, so the point is the highest, and
the only one. :math:`\blacksquare`

Existence
---------

A finite time :math:`t` *explains every row* if :math:`l_i \le t \le r_i` for all
:math:`i`.

**Theorem 2.** *Suppose that some row is an exact failure or a range with two
finite ends. Then* :math:`\ell` *has a highest point if and only if no single
time explains every row. There is only one.*

(Only one: a range with two finite ends has ends at two times, so Theorem 1
applies in either case.)

*Proof that there is none if a time* :math:`t` *explains every row.* From any
:math:`(a, b)` go to :math:`(a + s t, \, b + s)`, with :math:`s > 0`. An end
:math:`e` of a range moves from :math:`b e - a` to
:math:`(b e - a) + s (e - t)`. As :math:`l_i \le t \le r_i`, lower ends do not
rise and upper ends do not fall: no range loses any chance. A range with two
finite ends has an end that is not :math:`t`, and gains. An exact failure is at
:math:`t`, so :math:`b y_i - a` stays as it is, and :math:`\log b` rises. So
:math:`\ell` is higher at the new point. No point is the highest.

*Proof that there is one if no time does.* Take any sequence of points
:math:`(a_k, b_k)` with :math:`b_k > 0` that leaves every closed and bounded set
of the plane that lies in :math:`b > 0`. It is enough to show that :math:`\ell \to -\infty` along a part
of it. For then the points at which :math:`\ell` is at least its value at some
fixed point form a closed and bounded set, and on such a set a continuous
function has a highest value.

Let :math:`N` be the weight of the exact failures and :math:`M` the largest
value of :math:`\varphi`. An exact failure adds at most
:math:`n_i (\log b_k + \log M)`, a range at most 0. Go to a part of the sequence
on which :math:`b_k` tends to some :math:`b` from 0 to :math:`\infty`, and
:math:`m_k = a_k / b_k` to some :math:`m` from :math:`-\infty` to
:math:`\infty`, both ends included. There are three ways out.

- :math:`b = 0`. *The law flattens.* An exact failure adds at most
  :math:`n_i (\log b_k + \log M) \to -\infty`. A range with two finite ends has
  a chance of at most :math:`M b_k (r_i - l_i) \to 0`. There is one or the
  other, and no row adds anything that grows.
- :math:`0 < b < \infty`. *The law moves away.* Then
  :math:`|a_k| \to \infty`. For an exact failure
  :math:`|b_k y_i - a_k| \to \infty`, and for a range with two finite ends both
  go to infinity on the same side. By Lemma 2 its density or its chance goes to
  0. No other row grows.
- :math:`b = \infty`. *The law gathers at the time* :math:`m`. Some row's range
  does not hold :math:`m`: if :math:`m` is finite, because no time explains every
  row, and if not, because the exact failure or the range with two finite ends
  does not. So there is a :math:`\delta > 0` such that, from some :math:`k` on,
  every time in that range is at least :math:`\delta` from :math:`m_k`. As
  :math:`W = b_k (y - m_k)`, every :math:`w` in it has
  :math:`|w| \ge b_k \delta`. By Lemma 2 this row adds at most
  :math:`n_i (C + \log^+ b_k - B \delta b_k)`, with a constant :math:`C`. All the
  others add at most :math:`N (\log b_k + |\log M|)`. A line beats a logarithm:
  the sum goes to :math:`-\infty`. :math:`\blacksquare`

**Theorem 3.** *Suppose that every row is a unit found failed*
(:math:`l_i = -\infty`) *or a unit still running* (:math:`r_i = \infty`). *Let*
:math:`\bar u` *be the mean* :math:`y` *of the first and* :math:`\bar v` *that of
the second, by weight. Then* :math:`\ell` *has a single highest point if and
only if no single time explains every row and* :math:`\bar u > \bar v`.

(With rows of one kind only, some time explains every row, and the means are not
needed.)

*Proof.* If a time :math:`t` explains every row, the step in the proof of Theorem
2 loses nothing, and gains where some end is not :math:`t`: then no point is the
highest. If every end is :math:`t`, then :math:`\ell` depends on
:math:`b t - a` alone: either no point is the highest (only one kind of row), or
a whole line of them is.

Now let no time explain every row. Then there are rows of both kinds, and a unit
found failed at an earlier time than one was still running. With :math:`n_F` and
:math:`n_R` the weights of the two kinds and :math:`n = n_F + n_R`,

.. math::

    \ell(a, b) = \sum_F n_i \log \Phi(b u_i - a)
    + \sum_R n_i \log \left[ 1 - \Phi(b v_i - a) \right] ,

which is finite, smooth and, by the proof of Theorem 1, strictly concave for
*every* :math:`a` and :math:`b`, also where :math:`b \le 0`. On the line
:math:`b = 0`, where all ages have the same chance of failure, it is highest at
the :math:`a_0` with :math:`\Phi(-a_0) = n_F / n`. There the slope in :math:`a`
is 0, and the slope in :math:`b` is

.. math::

    \sum_F n_i u_i \, \frac{\varphi(-a_0)}{n_F / n}
    - \sum_R n_i v_i \, \frac{\varphi(-a_0)}{n_R / n}
    = n \, \varphi(-a_0) \, (\bar u - \bar v) .

*If* :math:`\bar u \le \bar v`: a strictly concave function is below its tangent
plane, so for :math:`b > 0`

.. math::

    \ell(a, b) < \ell(a_0, 0) + b \, n \, \varphi(-a_0) \, (\bar u - \bar v)
    \le \ell(a_0, 0) ,

while :math:`\ell(a_0, b) \to \ell(a_0, 0)` as :math:`b \to 0`. The flat law is
approached and never reached. There is no highest point.

*If* :math:`\bar u > \bar v`: look at :math:`b \ge 0`, the line
:math:`b = 0` included. No row adds more than 0. Along a sequence that leaves
every bounded part, either :math:`b_k` stays bounded and
:math:`|a_k| \to \infty`, and one of the two kinds of row has a chance that
goes to 0; or :math:`b_k \to \infty`, and the third case of Theorem 2 holds
(:math:`m = \infty` is not in the range of a unit found failed, nor
:math:`-\infty` in that of a running one). So :math:`\ell \to -\infty`, and it
has a highest point on :math:`b \ge 0`. It is not on the line :math:`b = 0`: the
best point there is :math:`(a_0, 0)`, from which :math:`\ell` rises into
:math:`b > 0`. So it has :math:`b > 0`. By Theorem 1 it is the only one.
:math:`\blacksquare`

Convergence
-----------

A *climb* goes from a point :math:`\theta` to
:math:`\theta + s P \nabla \ell(\theta)`. :math:`P` is a symmetric matrix, which
may change from step to step, with all its eigenvalues between two fixed numbers
:math:`0 < \lambda \le \Lambda` (the unit matrix, or what a Newton or
quasi-Newton method puts there while it stays within such bounds). The step :math:`s` starts at 1 and is halved until
:math:`b > 0` and :math:`\ell` has gone up by at least a quarter of
:math:`s \, \nabla \ell^{\mathsf T} P \nabla \ell`.

**Theorem 4.** *Where Theorem 2 gives a highest point, a climb converges to it
from any start with* :math:`b > 0`. *Where Theorem 3 does, a climb converges to
it from any start that is better than every flat law, that is, above*
:math:`\ell(a_0, 0)`. *So does a climb in other parameters of the law, if they are
one-to-one with* :math:`(a, b)` *and smooth both ways.*

*Proof.* Let :math:`K` be the points at which :math:`\ell` is at least its value
at the start. It is closed and bounded, and all of it has :math:`b > 0`: for
Theorem 2 its proof says so, and for Theorem 3 the points with :math:`b \ge 0`
that are as good as the start are a closed and bounded set, which the line
:math:`b = 0` does not meet. (There is such a start: a short way from
:math:`(a_0, 0)` into :math:`b > 0`, as the slope there is positive.) Every step
goes up, so the climb stays in :math:`K`. Let :math:`d > 0` be such that all points within
:math:`d` of :math:`K` still have :math:`b > 0`, :math:`L` the largest curvature
of :math:`\ell` within :math:`d` of :math:`K`, and :math:`G` its steepest slope on
:math:`K`. For :math:`s \Lambda G \le d` the whole step is within :math:`d`, and

.. math::

    \ell(\theta + s P \nabla \ell) - \ell(\theta) \;\ge\;
    s \nabla \ell^{\mathsf T} P \nabla \ell
    - \frac{L s^2}{2} |P \nabla \ell|^2 \;\ge\;
    s \nabla \ell^{\mathsf T} P \nabla \ell \left( 1 - \frac{L s \Lambda}{2}
    \right) .

So every :math:`s` below :math:`1 / (L \Lambda)` and :math:`d / (\Lambda G)` is
accepted, and the halving stops at some :math:`s \ge s^*`, with one
:math:`s^* > 0` for the whole climb. Each step then gains at least
:math:`s^* \lambda |\nabla \ell|^2 / 4`. The gains add up to a finite number, as
:math:`\ell` has a highest value. So :math:`\nabla \ell \to 0`. Every point that
the climb gathers at is in :math:`K` and has a slope of zero, and by Theorem 1
only one point has. A sequence in a closed and bounded set that can gather at
one point only converges to it.

The proof uses only that :math:`K` is closed and bounded and that one point has a
slope of zero. Both carry over to other smooth parameters, with the open set that
they range over in the place of :math:`b > 0`.
:math:`\blacksquare`

The fit in hand
---------------

Theorem 4 is about exact arithmetic without end. A search on a computer stops
after some steps, on rounded numbers. What it returned is therefore proven
afterwards, whatever way it was found.

**Theorem 5.** *Let* :math:`\ell` *be concave, and let*
:math:`\theta_0, \theta_1, \theta_2` *be points whose slopes* :math:`g_j` *have 0
in the triangle that they span:* :math:`\sum_j c_j g_j = 0` *with*
:math:`c_j \ge 0` *and* :math:`\sum_j c_j = 1`. *Then for every* :math:`\theta`
*with* :math:`b > 0`

.. math::

    \ell(\theta) \le \sum_j c_j \left[ \ell(\theta_j)
    - g_j^{\mathsf T} \theta_j \right] .

*Proof.* Each tangent plane is a ceiling:
:math:`\ell(\theta) \le \ell(\theta_j) + g_j^{\mathsf T} (\theta - \theta_j)`.
Add them up with the weights :math:`c_j`. The terms in :math:`\theta` cancel.
:math:`\blacksquare`

SurPyval takes the points close around the fit :math:`\theta_0'`, all with
:math:`b > 0`, and does not subtract log-likelihoods, which on many rows would
leave few digits. By concavity
:math:`\ell(\theta_j) \le \ell(\theta_0') + g_0'^{\mathsf T} (\theta_j -
\theta_0')`, with :math:`g_0'` the slope at the fit. Put into Theorem 5, this
gives for every :math:`\theta` with :math:`b > 0`

.. math::

    \ell(\theta) - \ell(\theta_0') \;\le\; \sum_j c_j \, (g_0' - g_j)^{\mathsf T}
    (\theta_j - \theta_0') .

The right side needs slopes only.

**What rounding can do.** The slopes are computed, so they are not quite those of
:math:`\ell`, and slopes that cancel as computed need not cancel. Write
:math:`\theta = \theta_0' + S p`, with a matrix :math:`S` that can be inverted. The
code takes one for which :math:`S S^{\mathsf T}` is the covariance of the fit, so
that :math:`p` counts standard errors; the proof holds for any. The slopes become
:math:`S^{\mathsf T} \nabla \ell`. With :math:`d` parameters the code takes
:math:`d + 1` points :math:`p_j = \hat g_0 + \eta \, e_j`. The :math:`e_j` are the
corners of a regular simplex, each of length 1, :math:`\eta` is :math:`10^{-4}`,
or :math:`10^{-5}` or :math:`5 \cdot 10^{-4}` where the points fail the check below, and
:math:`\hat g_0` is the computed slope at the fit. It accepts the points only if
the computed slopes there satisfy
:math:`|\hat g_j + \eta e_j| < \eta / (2 d)`.

**Theorem 6.** *Let every computed slope be within* :math:`\rho < \eta / (2 d)`
*of the true one, in these units. Then* :math:`\ell` *is nowhere more than*

.. math::

    \max_j \; \left( |\hat g_0 - \hat g_j| + 2 \rho \right) \, |p_j|

*above its value at the fit.*

*Proof.* A closed convex set contains the ball of radius :math:`r` around 0 if
and only if, for every direction :math:`u` of length 1, some point :math:`x` of
it has :math:`u^{\mathsf T} x \ge r`. The simplex with the corners
:math:`-e_j` contains the ball of radius :math:`1 / d`. So for every :math:`u`
some :math:`j` has :math:`-u^{\mathsf T} \eta e_j \ge \eta / d`, and then
:math:`u^{\mathsf T} g_j > \eta / d - \eta / (2 d) - \rho > 0` for the true slope
:math:`g_j`. So 0 is a mix :math:`\sum_j c_j g_j` of the true slopes, with
:math:`c_j \ge 0` and :math:`\sum_j c_j = 1`. The bound above holds with those
:math:`c_j`, and a mix of numbers is at most the largest of them:

.. math::

    \sum_j c_j \, (g_0 - g_j)^{\mathsf T} p_j \le \max_j |g_0 - g_j| \, |p_j|
    \le \max_j \left( |\hat g_0 - \hat g_j| + 2 \rho \right) |p_j| .
    \quad \blacksquare

**Corollary.** *Let* :math:`B` *be that number and*
:math:`r = \eta / d - \max_j |\hat g_j + \eta e_j| - \rho`, *which is above 0. Then*
:math:`\ell` *is lower than at the fit wherever* :math:`|p| > B / r`.

*Proof.* The proof above shows that for every :math:`u` of length 1 some :math:`j`
has :math:`u^{\mathsf T} g_j \ge r`. Take :math:`u = -p / |p|`. The tangent plane at
that :math:`\theta_j` is at most :math:`B` above the fit at :math:`p = 0`, and has
fallen by :math:`r |p| > B` at :math:`p`. :math:`\blacksquare`

So where that ball lies in the parameter space, :math:`\ell` has a highest point,
and it is in the ball. The code checks this as well, for a simplex that holds the
ball. For other models whose log-likelihood is concave, and with slopes computed as
well as assumed here, it shows that there is a highest point even where no condition
on the data is proven.

The number of Theorem 6, with :math:`\rho = \eta / (4 d)`, is reported as
``model.maximum_gap`` (raised to the last digit that the log-likelihood itself is
held to, where that is more). Where it is at most :math:`10^{-6}` the fit is
``"verified"``.

*What is assumed, and not proven:* that each slope is computed to within
:math:`\eta / (4 d)`. For two parameters that is about :math:`10^{-5}` standard
errors, and :math:`10^{-6}` where the closest points were needed. A slope is a sum
over the rows. With terms of some 15 correct digits its rounding is of the order of
:math:`10^{-15} \sqrt n` standard errors for :math:`n` rows. It is more where large
terms cancel, where a narrow interval has a chance that is a small difference of
two large ones, and where a parameter is so many standard errors from 0 that the
points themselves are rounded. The check on the slopes above notices errors that
differ from point to point. An error that is the same at them all it cannot notice.

What the code does with the conditions
--------------------------------------

Before a search, Theorems 2 and 3 are applied to the ages as given, with one
addition: ages are held to about 16 digits, so two that differ by less than one
part in :math:`10^{12}` count as the same age (for the Normal, Logistic and
Gumbels, ages that differ in their last digits only). So do the ends of two ranges
that differ by less than that part of the narrower one's width, and two means that
differ by as little count as equal. A refusal is the theorem's answer for the ages
rounded so. Failures at 1 and at :math:`1 + 5 \cdot 10^{-13}`, taken as exact
numbers, do have a best Weibull, and are refused.

What is not proven here
-----------------------

- Truncation, covariates, offsets, limited failure populations, zero inflation,
  a known hazard ratio, a parameter held at a value, and the other families and
  models. The other page says what is known of each.
- For many of them Theorem 1 is false: the likelihood can have several peaks, so
  that no climb is sure to find the highest, and Theorem 4 fails with it. There
  the first and the last of the four statements are what can be had: a condition
  on the data, and a ceiling over every parameter value for the fit in hand.

How many peaks can there be? :doc:`proofs/number_of_peaks` proves that for most
models the number is limited for data of a given size, whatever the data, and
names a model for which three units can give infinitely many.

The proofs for other models
---------------------------

Each page has the theorems of one group of models, and says what is not proven.

.. toctree::
   :maxdepth: 1
   :glob:

   proofs/*
