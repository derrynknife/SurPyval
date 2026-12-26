:orphan:

Counting the Peaks of One Likelihood
====================================

*In plain words.* A likelihood with two parameters is a landscape, and a search can stop on the
wrong hill. For some families the second parameter has one best value at each value of the first. Then
the landscape has a ridge, the ridge is a curve in one number, and the hills of the landscape are the
humps of the curve. A curve can be followed from end to end. So for *one* set of data the peaks can be
counted, and the count can be proven.

This page says when that is so (Theorem 1), for which families and rows (Theorem 2 and the table),
and how a count is proven (Theorems 4 and 5), with a script that does it for one kind of data. It says
nothing of how many peaks a family can have on all data: that is on the page on the number of peaks.

Other pages are named here by their files in ``docs/proofs``. Not all of them are merged at the
time of writing.

The ridge
---------

:math:`\ell(b, a)` is a log-likelihood, continuous on :math:`b \in I`, :math:`a \in J`, two open
intervals. A *peak* is a point with a neighbourhood in which every other point is lower, a *top* one with
a neighbourhood in which none is higher. The hypothesis is

**(H)** *For every* :math:`b`, :math:`\ell(b, \cdot)` *either rises strictly up to some* :math:`a(b) \in J`
*and falls strictly from there on, or it is strictly monotone on all of* :math:`J`.

:math:`R \subseteq I` is the set of the :math:`b` of the first kind. For these let :math:`\ell^*(b) = \ell(b, a(b))`.
At the others there is no best :math:`a`: the highest value is approached at an end of :math:`J` and not
reached. (A strictly concave :math:`\ell(b, \cdot)` is of one of the two kinds.)

**Theorem 1.** *Let (H) hold. (a)* :math:`R` *is open, and* :math:`a(b)` *and* :math:`\ell^*` *are continuous on
it. (b)* :math:`(b, a)` *is a peak of* :math:`\ell` *if and only if* :math:`b \in R`, :math:`a = a(b)`, *and*
:math:`b` *is a peak of* :math:`\ell^*`. *The same holds for tops. So the peaks are one to one with those of the
curve. (c) If* :math:`\ell` *has two continuous derivatives and* :math:`\ell_{aa} < 0` *wherever*
:math:`\ell_a = 0`, *then on* :math:`R`

.. math::

    \ell^{*\prime}(b) = \ell_b , \qquad \ell^{*\prime\prime}(b) = \ell_{bb} - \frac{\ell_{ab}^2}{\ell_{aa}}
    \qquad \text{at } (b, a(b)) ,

*and the points at which the slope of* :math:`\ell` *is zero are one to one with the zeros of*
:math:`\ell^{*\prime}`. *(d) If* :math:`\ell` *is analytic as well,* :math:`\ell^*` *is, on each stretch of* :math:`R`,
*either level or has no level piece, and in the second case every top of* :math:`\ell` *over that stretch is a peak.*

*Proof.* (a) Let :math:`b_0 \in R` and :math:`\epsilon > 0` be small. :math:`\ell(b_0, a(b_0) \pm \epsilon) <
\ell(b_0, a(b_0))`. By continuity :math:`\ell(b, a(b_0) \pm \epsilon) < \ell(b, a(b_0))` for every :math:`b` near
:math:`b_0`. So :math:`\ell(b, \cdot)` is not monotone: :math:`b \in R`, and its highest point is
within :math:`\epsilon` of :math:`a(b_0)`, as it rises before that point and falls after it. So :math:`a(b)` is continuous, and
:math:`\ell^*` is.

(b) Let :math:`(b, a)` be a top. Then :math:`a` is a top of :math:`\ell(b, \cdot)`, so :math:`b \in R` and :math:`a = a(b)`.
For :math:`b'` near :math:`b`, :math:`a(b')` is near :math:`a(b)`, so :math:`\ell^*(b') = \ell(b', a(b')) \le \ell(b, a) =
\ell^*(b)`, with :math:`<` for a peak and :math:`b' \ne b`. The other way round let :math:`b` be a top of :math:`\ell^*`. For
:math:`b'` near :math:`b` and every :math:`a'`, :math:`\ell(b', a') \le \ell^*(b') \le \ell^*(b)`. If :math:`b` is a peak of
:math:`\ell^*` the second is strict for :math:`b' \ne b`, and for :math:`b' = b` the first is for :math:`a' \ne a(b)`.

(c) :math:`\ell_a(b, a(b)) = 0`. So :math:`a(b)` has a continuous derivative :math:`- \ell_{ab} / \ell_{aa}`, and
:math:`\ell^{*\prime} = \ell_b + \ell_a a' = \ell_b`. One more derivative gives the second. A point with :math:`\ell_a = 0` is a peak of
:math:`\ell(b, \cdot)`, as :math:`\ell_{aa} < 0` there, and so on the ridge.
(d) :math:`a(b)` is then analytic, by the theorem on implicit functions, and so is :math:`\ell^*`. If it is not level on a
stretch the zeros of its slope are isolated, and a top between two of them is a peak. :math:`\blacksquare`

*The edges.* The highest value over :math:`a` can be continued to the :math:`b` outside :math:`R`, with the limit at the
end of :math:`J`. That curve can have a hump there, or at an end of :math:`R`. It is no peak of :math:`\ell`. But it can be higher than all of
them, and then there is no best answer: *a count of peaks does not say that the highest is the best.*

One best value of the second parameter
--------------------------------------

**Lemma 1.** *Let* :math:`U` *have a log-concave density on an interval. The variance of* :math:`U`, *given that it is in a
stretch, does not fall as the stretch grows. It rises strictly, unless the stretch runs on without an end on one side, there with an
exponential law, and only its other end moves.*

*Proof.* Let the stretch be from :math:`p` to :math:`q`, :math:`q` finite, :math:`\mu` and :math:`V` the mean and variance in
it. As :math:`q` moves out, :math:`V` has the slope

.. math:: \frac{f(q)}{P} \left[ (q - \mu)^2 - V \right] .

:math:`Z = q - U \ge 0` has a log-concave density, so the chance :math:`S(z)` that it is above :math:`z` is log-concave (it is the integral of a
log-concave function over a half line), and the mean of what is left, :math:`\int_z^\infty S / S(z)`, does not rise with
:math:`z`. So it is at most :math:`E Z`, and :math:`E Z^2 = 2 \int_0^\infty \int_z^\infty S \le 2 E Z \int S = 2 (E Z)^2`. So :math:`V = E
Z^2 - (E Z)^2 \le (E Z)^2 = (q - \mu)^2`. It is an equality only if what is left has the same mean at every :math:`z`, that is for an exponential law
of :math:`Z` without an end. The other end is the mirror image. A stretch without an end is the limit of those with one.
:math:`\blacksquare`

A row says that a unit's age is in a range :math:`E`, given that it is in a window :math:`F \supseteq E`, or that it is
exactly at an age in :math:`F`. Every kind of row is of this form: failures, running units (:math:`E` without an end), units found failed
(:math:`E` from the start of the window), intervals, and late entry, right truncation or both, with a window for each row. A row with
:math:`E = F` says nothing and is left out.

**Theorem 2.** *At a given value of the first parameter let the density of the age* :math:`y` *be*
:math:`g(y) e^{\eta \, T(y)} / Z(\eta)`, *with* :math:`T` *strictly monotone and* :math:`\eta` *in an open interval,
one to one with the second parameter. (a) If every row is an exact failure, the log-likelihood is strictly concave in*
:math:`\eta`, *in any windows. (b) If* :math:`T` *has a log-concave density, the same is true of all rows in all windows, but where
no row is more than a unit still running in a window without an end and the law of* :math:`T` *is exponential; then it is linear and not
level. So (H) holds in both cases.*

*Proof.* The derivatives of :math:`\log \int_F g e^{\eta T}` in :math:`\eta` are the mean and the variance of :math:`T` given
:math:`F`. So a range has the second derivative :math:`\text{Var}(T | E) - \text{Var}(T | F)`, and an exact failure
:math:`- \text{Var}(T | F) < 0`. That is (a). In (b) it is at most 0 by Lemma 1, as :math:`T` turns ranges into stretches, and below 0 but in the
exception there. For that one the slope is the mean of :math:`T` in :math:`F` less that in :math:`E`, which has the same sign for each such row.
:math:`\blacksquare`

What that gives:

.. list-table::
   :header-rows: 1
   :widths: 20 18 22 40

   * - Family
     - Held
     - Free
     - One best value at most, for
   * - Weibull
     - shape :math:`b`
     - :math:`\theta`, the cumulative hazard is :math:`\theta x^b`
     - **all rows, all windows.** :math:`T = -x^b` is exponential
   * - Gumbel
     - spread
     - the like, :math:`T = -e^{a y}`
     - **all rows, all windows**
   * - GumbelLEV
     - spread
     - the like, :math:`T = -e^{-a y}`
     - **all rows, all windows**
   * - Gompertz
     - :math:`b`, any sign
     - :math:`\theta`, the hazard is :math:`\theta e^{b x}`
     - **all rows, all windows.** :math:`T = -(e^{b x} - 1) / b`; see below for :math:`b < 0`
   * - Normal, LogNormal
     - :math:`\sigma`
     - :math:`\mu`
     - **all rows, all windows.** :math:`T` is the age or its log, with a normal law
   * - Gamma
     - rate :math:`r`
     - shape
     - **all rows, all windows.** :math:`T = \log x` has the density :math:`e^{k T - r e^T}`, log-concave
   * - Gamma
     - shape :math:`k \ge 1`
     - rate
     - **all rows, all windows.** :math:`T = -x`
   * - Gamma
     - shape :math:`k < 1`
     - rate
     - failures in all windows (Theorem 2 (a)); all rows without windows (``gamma_beta_gompertz``, Theorem 7a). The
       rest is **not known**
   * - Beta
     - one shape, 1 or more
     - the other
     - **all rows, all windows.** :math:`T` is :math:`\log x` or :math:`\log (1 - x)`
   * - Beta
     - one shape below 1
     - the other
     - failures in all windows. The rest is **not known**
   * - LogLogistic, Logistic
     - spread
     - place
     - all rows without windows (the first page, Lemma 1); failures and running units that all entered at one age
       (``truncated``, Theorem 7a). **Not true** with several ages of entry (Theorem 3), nor with windows that
       are shut at both ends (``truncated``, Theorem 10: at a held spread the peaks there are in the place)
   * - LogLogistic, Logistic
     - place
     - spread
     - **not known**

*A Gompertz with* :math:`b < 0`. The cumulative hazard stays below :math:`\theta / |b|`, and some units never fail. Let :math:`T` go on beyond
:math:`-1 / |b|` with its exponential law, and call it "never" there. Then a unit still running is again a range without an end, and all is
as before.

*Which to hold* is a choice: a Gamma has the property for all rows with the rate held and not with a shape below 1 held. The peaks are the same
ones, on two different curves.

**Theorem 3.** *For a Logistic with the spread held there can be two peaks in the place, with failures and late
entry alone.*

*Proof.* Let the spread be 1 and :math:`w = e^\mu`. A failure at :math:`y` seen from :math:`l` adds :math:`y - 2 \log(e^y + w) + \log(e^l +
w)`, but for a factor that does not depend on :math:`w`; its slope in :math:`w` is :math:`1 / (e^l + w) - 2 / (e^y + w)`. Take one failure at 5 seen from
0, and three at 40 seen from 30. The slope of the sum is

.. math::

    \frac{1}{1 + w} - \frac{2}{e^5 + w} + 3 \left( \frac{1}{e^{30} + w} - \frac{2}{e^{40} + w} \right) .

At :math:`w = e^2` the first two are above 0.1 and the rest is above 0. At :math:`w = e^{15}` the first two are below
:math:`- 0.9 e^{-15}` and the rest below :math:`3 e^{-30}`. At :math:`w = e^{35}` the first two are above :math:`- e^{-35}` and the rest
above :math:`2.9 e^{-35}`. As :math:`w \to \infty` it is :math:`-4 / w`. So the signs are :math:`+, -, +, -`, and there is a
highest point between the first two and one between the last two. :math:`\blacksquare`

So for the Logistic with several ages of entry the way of this page is shut at the first step, with the place free.

**When there is a best value.** For the four families with an exponential :math:`T` write :math:`u = -T \ge 0`, so that the law of :math:`u` is
:math:`\theta e^{-\theta u}`, and let a row have its range from :math:`u_p` and its window from :math:`u_l`. The slope in
:math:`\theta` is the sum of the mean of :math:`u` in the window less that in the range. As :math:`\theta \to \infty` it tends to
:math:`- \sum n (u_p - u_l)`. As :math:`\theta \to 0` a window with an end gives the difference of the two middles (an exact failure being its own
middle), a unit still running in a window without an end :math:`-(u_p - u_l)`, and a unit known to have failed in a window without an end
:math:`+\infty`. The slope falls. So there is a best :math:`\theta` *exactly if some range starts after the start of its window, and the sum at*
:math:`\theta \to 0` *is above 0.* If it is not, the best is approached as :math:`\theta \to 0`: that is the edge.

Failures and running units through windows
------------------------------------------

The family is a Gompertz with the hazard :math:`\theta e^{b t}`, :math:`b` any number. A unit is seen from :math:`l_j \ge 0` to :math:`x_j > l_j`, with the
weight :math:`n_j`, and then it failed or was still running. A failure may also be in the data only because it came by an age :math:`r_j \ge x_j`, one of its own
for each unit. Let :math:`O` be the failures without such an end, of the weight :math:`n_O`, and :math:`U` those with one.

*A Weibull is the same on the log of the age.* With :math:`y = \log t` the hazard :math:`\theta b t^{b - 1} dt` is :math:`\theta b \, e^{b y} dy`. So all
below holds with logs for ages, :math:`l_j = -\infty` for a unit watched from the start, and :math:`b > 0`; :math:`\theta b` is one to one with :math:`\theta` at
each :math:`b`, so the peaks are the same.

Let :math:`A(b) = \sum_j n_j \int_{l_j}^{x_j} e^{b t} dt` over all units, and :math:`\mu` and :math:`V` the mean and variance of :math:`t` under that weight, that is
under :math:`n(t) e^{b t}`, :math:`n(t)` being the number watched at :math:`t`. For :math:`i \in U` let :math:`A_i = \int_{l_i}^{r_i} e^{b t} dt`, :math:`\mu_i` and
:math:`V_i` the mean and variance there, :math:`d_i = \mu_i - \mu`. In the place of :math:`\theta` use :math:`c = \theta A(b)`, and :math:`w_i = c A_i / A`. Put

.. math::

    m(u) = \frac{1}{1 - e^{-u}} - \frac1u , \qquad \psi(w) = w \, m(-w) = 1 - \frac{w}{e^w - 1} , \qquad \chi(w) = w^2 m'(w) = 1 - \left(
    \frac{w / 2}{\sinh (w / 2)} \right)^2 .

:math:`m` is the mean of :math:`s` under the weight :math:`e^{u s}` on :math:`0 < s < 1`, and :math:`m'` the variance. :math:`m` and :math:`\psi` rise, from 0 to 1 and from
:math:`-\infty` to 1, :math:`\psi(0) = 0`; :math:`\chi` rises with :math:`|w|` from 0 to 1.

**Theorem 4.** *(a) There is a best* :math:`\theta` *at* :math:`b` *exactly if* :math:`n_O > 0` *or* :math:`\sum_U n_i A_i > 2 A`. *There*

.. math:: c = n_O + \sum_U n_i \psi(w_i) > 0 ,

*and the slope of the curve is*

.. math::

    g(b) = \sum_O n_i (x_i - \mu) + \sum_U n_i \left[ x_i - \left( 1 - \psi(w_i) \right) \mu_i - \psi(w_i) \, \mu \right] .

*(b)* :math:`\mu` *and all* :math:`\mu_i` *rise with* :math:`b`. *So if*

.. math:: \sum_O n_i (x_i - \mu) + \sum_U n_i \left[ x_i - \min(\mu, \mu_i) \right] < 0 \quad \text{at } b_1 ,

*then* :math:`g < 0` *at every* :math:`b \ge b_1` *at which there is a best* :math:`\theta`. *And if the same sum with* :math:`\max` *for* :math:`\min` *is above 0 at*
:math:`b_0`, *then* :math:`g > 0` *at every such* :math:`b \le b_0`. *There is such a* :math:`b_1` *unless one time explains every row, and for a Gompertz there is always
such a* :math:`b_0`.

*(c) For a Weibull let there be no* :math:`O`, *a unit watched from the start up to the log age* :math:`Y`, *and no failure of* :math:`U` *watched from the start. There is no best*
:math:`\theta` *at any* :math:`b \le b_0` *if, with* :math:`n_Y` *for the weight of that unit,*

.. math:: \sum_U n_i \, b_0 (r_i - l_i) \, e^{b_0 (r_i - Y)^+} < 2 \, n_Y .

*(d) The derivative of the slope is*

.. math::

    g'(b) = - n_O V - \sum_U n_i \left[ (1 - \psi_i) V_i + \psi_i V - (\psi_i - \chi_i) d_i^2 \right] + \frac{\left( \sum_U n_i d_i (\psi_i - \chi_i)
    \right)^2}{n_O + \sum_U n_i \chi_i} .

*Proof.* A failure in :math:`O` adds :math:`\log \theta + b x - \theta \int_l^x e^{b t} dt`, a running unit the last term, and one in :math:`U` also
:math:`- \log(1 - e^{-w})`. Written with :math:`c`,

.. math::

    \ell = \sum_O n_i \left[ b x_i + \log c - \log A \right] + \sum_U n_i \left[ b x_i - \log A_i + \log \frac{w_i}{1 - e^{-w_i}} \right] - c .

The slope of :math:`\log A` in :math:`b` is :math:`\mu` and that of :math:`\mu` is :math:`V`, and so for :math:`A_i`. The slope of :math:`\log [w / (1 - e^{-w})]` in
:math:`\log w` is :math:`1 - w / (e^w - 1) = \psi`, and that of :math:`\psi` is :math:`\psi - \chi`. :math:`\log w_i` has the slope :math:`d_i` in :math:`b` and
:math:`1 / c` in :math:`c`. So

.. math::

    \ell_c = \frac{n_O + \sum_U n_i \psi_i}{c} - 1 , \qquad \ell_b = \sum_{O, U} n_i x_i - n_O \mu - \sum_U n_i \mu_i + \sum_U n_i \psi_i d_i ,

.. math::

    \ell_{cc} = - \frac{n_O + \sum_U n_i \chi_i}{c^2} , \quad \ell_{bc} = \frac{\sum_U n_i d_i (\psi_i - \chi_i)}{c} , \quad \ell_{bb} = - n_O V - \sum_U n_i
    V_i + \sum_U n_i \left[ (V_i - V) \psi_i + d_i^2 (\psi_i - \chi_i) \right] .

(a) :math:`\ell` is strictly concave in :math:`c` (Theorem 2). As :math:`c \to \infty` its slope tends to :math:`-1`. As :math:`c \to 0` it tends to :math:`\infty` if :math:`n_O >
0`, and else to :math:`\sum_U n_i A_i / (2 A) - 1`, as :math:`\psi(w) / w \to \frac12`. :math:`g` is :math:`\ell_b` there (Theorem 1). (b) The slopes of the means are variances, and
:math:`0 < \psi_i < 1` as :math:`c > 0`. As :math:`b \to \infty`, :math:`\mu` tends to the last age :math:`v^*` at which a unit was watched and :math:`\mu_i` to :math:`r_i`. The sum tends to
:math:`\sum n_i (x_i - \min(v^*, r_i))`. No term is above 0, and all are 0 only if each failure is at :math:`v^*` or at the end :math:`r_i \le v^*` of its own window: then
:math:`v^*` explains every row. As :math:`b \to -\infty` for a Gompertz, :math:`\mu` tends to the earliest :math:`l_j` and :math:`\mu_i` to :math:`l_i`, and :math:`x_i > l_i`. (c)
:math:`A_i \le (r_i - l_i) e^{b r_i}` and :math:`A \ge n_Y e^{b Y} / b`. So :math:`\sum_U n_i A_i / A` is at most the left side over :math:`n_Y`, which rises with
:math:`b_0`. Use (a). (d) Theorem 1 (c). :math:`\blacksquare`

For a Weibull a :math:`b_0` is found by (b) or (c) if some unit was watched from the start: by (b) if one of :math:`O` or :math:`U` was or :math:`n_O > 0`, as :math:`\mu \to -\infty` as :math:`b
\to 0`; by (c) if not. If all entered late, nothing runs off at :math:`b = 0`, and the count begins there.

The count
---------

**Theorem 5.** *Let* :math:`b_0 < b_1` *be as in Theorem 4. Where* :math:`n_O = 0` *let* :math:`c` *go on below 0 as the root of* :math:`\ell_c = 0` *with* :math:`\ell_c`
*continued; the formulas for* :math:`g` *and* :math:`g'` *hold there. Let* :math:`[b_0, b_1]` *be cut into steps, each of one of these kinds:*

1. *nowhere on the step is there a root* :math:`c > 0`;
2. :math:`g \ne 0` *all over it;*
3. :math:`g' \ne 0` *all over it,* :math:`g \ne 0` *at both ends, and if* :math:`g` *has different signs there,* :math:`c > 0`
   *all over it.*

*Then the likelihood has exactly as many peaks as there are steps of the third kind with* :math:`g > 0` *at the left end and* :math:`g < 0` *at the
right. It has no other tops, and as many points with a slope of zero that are no peaks as there are steps with the signs the other way
round.*

*Proof.* By Theorem 4 no zero of :math:`g` with :math:`c > 0` is outside :math:`[b_0, b_1]`. On a step of the first kind there is no member on the ridge, and on one of the
second no zero. On one of the third :math:`g` is strictly monotone. So it has one zero if the signs differ and none if not. No zero with :math:`c > 0` is at the
end of a step: it would be a zero on that step, inside for the third kind. At a zero at which :math:`g` falls the curve has a peak, at one at
which it rises the lowest point near it. Theorem 1. :math:`\blacksquare`

*How the steps are checked.* The means rise with :math:`b`, so their ranges over a step are those of the two ends, and as :math:`m` rises and :math:`m'(|u|)` falls the
ranges of the means and variances follow. The logs of :math:`A` and :math:`A_i` are taken at the middle, with the means for their slopes. For :math:`c` two numbers are
guessed, and it is checked that :math:`\ell_c > 0` at the lower and :math:`< 0` at the upper *all over the step*. Then :math:`g` and :math:`g'` follow from the
formulas, and :math:`g` once more from its value at the middle and :math:`g'`. A step that is shown to be of no kind is cut. If :math:`g' \ne 0` at each zero, each gets a step in
the end. The cutting has no end only if :math:`g` and :math:`g'` are both 0 somewhere, or :math:`g = 0` just where :math:`c = 0`. Then the script stops
at a limit and says that the count is *not settled*. It says the same where rounding is in the way.

**Examples.** The script ``research/best_answer/counting_peaks/count_peaks.py``, with every number an interval rounded outwards, gives for failures at 1, 2, 2, 6, 19, 21, 28
and a last one:

.. list-table::
   :header-rows: 1
   :widths: 40 14 28 18

   * - Data
     - Family
     - Peaks, exactly
     - Evaluations
   * - last at 50, all truncated at 200
     - Gompertz
     - 2, at :math:`b = -0.05151` and :math:`0.00067`
     - 367
   * - the same
     - Weibull
     - 1, at :math:`b = 0.8741`
     - 66
   * - last at 60, all truncated at 200
     - Gompertz
     - 2, at :math:`b = -0.04239` and :math:`-0.00900`
     - 426
   * - the same
     - Weibull
     - 1, at :math:`b = 0.8315`
     - 73
   * - last at 70, all truncated at 200
     - Gompertz
     - 1, at :math:`b = -0.03492`
     - 188
   * - the same
     - Weibull
     - 1, at :math:`b = 0.7950`
     - 69
   * - last at 50, truncated at 40, 60, 200, 200, 90, 200, 45, 200
     - Gompertz
     - 2, at :math:`b = -0.04383` and :math:`-0.00420`
     - 340
   * - the same
     - Weibull
     - 1, at :math:`b = 0.8392`
     - 66
   * - and seen from 0, 0, 1, 0, 5, 10, 0, 20, with units running at 30 (from 0) and 60 (from 25)
     - Gompertz
     - 0
     - 48
   * - the same
     - Weibull
     - 1, at :math:`b = 0.5551`
     - 164

**These counts rest on a computation**, and on the assumption that ``exp``, ``expm1`` and ``log`` are right to four units of the last digit. For a Weibull
the logs of the ages, as the computer has them, are taken for the data.

*What it costs.* An evaluation goes over all rows once, as one of the likelihood and its slope does. The number of evaluations depends on how close the data are to having one
peak more or less. The count is a search of its own over the whole range of :math:`b`, and not something that is known before one. "Before any optimisation" it says how many
peaks there are only in the sense that it does not need a fit.

What is open
------------

- *Units found failed, intervals and running units in a window that ends,* for the Weibull and the Gompertz. Theorems 1 and 2 hold for them. Their slopes are not of the form in Theorem 4,
  and ends :math:`b_0, b_1` are **not proven**.
- *The Normal, the LogNormal and the Gamma.* Theorems 1 and 2 hold, and steps can be checked in the same way with Theorem 1 (c). What is missing is the like of Theorem 4 (b): a proven end on each
  side beyond which the curve has no zero.
- Whether a Weibull can have two peaks on failures with right truncation: **not known**.
- The Logistic and the LogLogistic with several ages of entry or shut windows. With the spread held it fails (Theorem 3); with
  the place held it is not known.
- The Gamma with a shape below 1 held, and the Beta with one below 1 held, for rows that are not exact, in windows. For the Gamma
  the rate can be held in its place.
- Models with three parameters or more, and with covariates. There the ridge is over more than one number.
