:orphan:

Counting the Peaks of One Likelihood
====================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 3, 4, 7, 8, 9, 10, 10a, 10b, 11,
12, 16, 17 and 19; Lemma 1. In Lean with limits: Theorem 13 (for ``Normal``,
``LogNormal``, left out: a regression, with more than one mean; left out: a regression);
Theorem 14 (for ``Normal``, ``LogNormal``; left out: that chords find the highest of the
sum in 15); Theorem 15 (for ``Normal``, ``LogNormal``, left out: that chords find the
highest of the sum; left out: that chords find the highest of the sum in 15); Theorem 18
(for ``Weibull``, left out: a count that begins at the shape 0; left out: the arithmetic
of the program); Theorem 5 (left out: the script's arithmetic, and so the counts in the
table of examples); Theorem 6 (left out: the last remark there (Kronecker, Picard),
which the page quotes). Everything else is worked out here, and Lean has not checked it,
also where this page calls it proven. :doc:`/What Is Proven` says what the difference
is.

.. (the end of what Lean has)

*In plain words.* A likelihood with two parameters is a landscape, and a search can stop on the
wrong hill. For some families the second parameter has one best value at each value of the first. Then
the landscape has a ridge, the ridge is a curve in one number, and the hills of the landscape are the
humps of the curve. A curve can be followed from end to end. So for *one* set of data the peaks can be
counted, and the count can be proven.

*Is there an expression for the number of peaks?*

- For failures at known ages and units still running, with late entry or without, a Weibull and a Gumbel have **one peak or none**, and
  an inequality between two means says which. It is given after Theorem 8.
- For data in general the number is an **integral** over the ridge (Theorem 6). It is exact, but it has the best second parameter at each value of the
  first in it, so it is worked out by following the ridge from end to end.
- There is **no number that holds for all data**: for every :math:`K` there are data on which a Weibull has :math:`K` peaks (Theorem 8). An example with
  three is in Theorem 7.

The search that a fit makes for other peaks (``model.other_peaks``) is not a count: it follows the ridge from point to point and can miss one that is small and narrow. ``model.solution.count_optima()`` counts them, by Theorems 16 to 19, where they apply.

A fit can be proven the best without a count: by a ceiling on the ridge, for all rows in all windows (Theorems 10 to 12, and 13 to 15 for the
Normal and the LogNormal).

The page says when there is a ridge (Theorem 1), for which families and rows (Theorem 2 and the table), and how a count is proven for one set of
data (Theorems 4 and 5), with a script that does it for failures and running units, and for all rows (Theorems 16 to 18), as
``model.solution.count_optima()`` does it.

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
:math:`\eta`, *in any windows. (b) If* :math:`T` *has a log-concave density, the same is true of all rows in all windows, unless for every row the law of* :math:`T` *is exponential on the window, and the range and the
window both run on without an end on one side. Then the log-likelihood is linear, and not level if that is the same side for all rows. So (H) holds in both cases, but where such rows of the two sides are
all there is. For the families named below there is one such side at most, and the rows of that case are units still running for the Weibull, the Gumbel and the Gompertz, and units
found failed, not seen late, for the GumbelLEV.*

*Proof.* The derivatives of :math:`\log \int_F g e^{\eta T}` in :math:`\eta` are the mean and the variance of :math:`T` given
:math:`F`. So a range has the second derivative :math:`\text{Var}(T | E) - \text{Var}(T | F)`, and an exact failure
:math:`- \text{Var}(T | F) < 0`. That is (a). In (b) it is at most 0 by Lemma 1, as :math:`T` turns ranges into stretches, and below 0 but in the
exception there. For that one the slope is the mean of :math:`T` in :math:`E` less that in :math:`F`: the distance between the two ends, with the sign of the side, and the same at every :math:`\eta`.
:math:`\blacksquare`

*Two sides.* A law can be exponential on both. With the density :math:`e^{-|t|}` of :math:`T` and :math:`-1 < \eta < 1`, a unit with the range below :math:`-2` in the window below :math:`-1` adds
:math:`-(1 + \eta)`, and one with the range above 2 in the window above 1 adds :math:`-(1 - \eta)`. Together they are level.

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
:math:`+\infty`. (For the GumbelLEV, where :math:`u = e^{-a y}` falls with the age, read found failed for still running, still running for failed, and the start for the end.) The slope falls. So there is a best :math:`\theta` *exactly if some range starts after the start of its window, and the sum at*
:math:`\theta \to 0` *is above 0.* If it is not, the best is approached as :math:`\theta \to 0`: that is the edge.

Failures and running units through windows
------------------------------------------

The family is a Gompertz with the hazard :math:`\theta e^{b t}`, :math:`b` any number. A unit is seen from :math:`l_j \ge 0` to :math:`x_j > l_j`, with the
weight :math:`n_j`, and then it failed or was still running. At least one failed. A failure may also be in the data only because it came by an age :math:`r_j \ge x_j`, one of its own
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
:math:`b_0`, *then* :math:`g > 0` *at every such* :math:`b \le b_0`. *There is such a* :math:`b_1` *unless each failure is at the last age* :math:`v^*` *at which a unit was watched, or at the end of its own window, and for a Gompertz there is always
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
:math:`\sum n_i (x_i - \min(v^*, r_i))`. No term is above 0, and all are 0 only if each failure is at :math:`v^*` or at the end :math:`r_i \le v^*` of its own window: that is the
case left out. (On the page ``truncated`` one says that one time then explains every row: a failure at the end of its own window counts as explained by every later time.) As :math:`b \to -\infty` for a Gompertz, :math:`\mu` tends to the earliest :math:`l_j` and :math:`\mu_i` to :math:`l_i`, and :math:`x_i > l_i`. (c)
:math:`A_i \le (r_i - l_i) e^{b r_i}` and :math:`A \ge n_Y e^{b Y} / b`. So :math:`\sum_U n_i A_i / A` is at most the left side over :math:`n_Y`, which rises with
:math:`b_0`. Use (a). (d) Theorem 1 (c). :math:`\blacksquare`

For a Weibull a :math:`b_0` is found by (b) or (c) if some unit was watched from the start: by (b) if one of :math:`O` or :math:`U` was or :math:`n_O > 0`, as :math:`\mu \to -\infty` as :math:`b
\to 0`; by (c) if not. If all entered late, nothing runs off at :math:`b = 0`, and the count begins there.

The count
---------

**Theorem 5.** *Let* :math:`b_0 < b_1` *be as in Theorem 4, or* :math:`b_0 = 0` *for a Weibull whose units all entered late. Where* :math:`n_O = 0` *let* :math:`c` *go on below 0 as the root of* :math:`\ell_c = 0` *with* :math:`\ell_c`
*continued, which there is as long as* :math:`\sum_U n_i A_i > A`; *the formulas for* :math:`g` *and* :math:`g'` *hold there. Let* :math:`[b_0, b_1]` *be cut into steps, each of one of these kinds:*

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

The count as an integral
------------------------

**Theorem 6.** *Let* :math:`[s_0, s_1]` *be a stretch of* :math:`R`, *in any analytic variable* :math:`s` *with a slope above 0* *in the place of* :math:`b`, *and*
:math:`G(s)` *the slope of* :math:`\ell^*` *there, analytic and not 0 at the two ends. The number of its different zeros between them is*

.. math::

    N = \frac{1}{\pi} \left\{ \left[ \arctan \frac{G'}{G} \right]_{s_0}^{s_1} + \int_{s_0}^{s_1} \frac{G'^2 - G \, G''}{G^2 + G'^2} \, ds
    \right\} .

*If all zeros are simple the number of peaks on the stretch is*

.. math:: \tfrac12 \left( N + [G(s_0) > 0] - [G(s_1) > 0] \right) ,

*with 1 for what is true and 0 for what is not. So it is* :math:`(N + 1) / 2` *where* :math:`G > 0` *at the left end and* :math:`G < 0` *at the right.*

*Proof.* Between two zeros :math:`\arctan(G' / G)` is smooth, with the slope :math:`(G G'' - G'^2) / (G^2 + G'^2)`. At a zero :math:`z` of the order
:math:`k`, :math:`G = \gamma (s - z)^k (1 + \ldots)`, so :math:`G' / G = k / (s - z) + O(1)`: the arc tangent goes to :math:`- \pi / 2` from the left and to
:math:`\pi / 2` from the right. The fraction under the integral tends to :math:`1 / k` there, so it is bounded. Adding up over the pieces between the zeros, the integral of the slope is the
difference at the two ends less :math:`\pi` for each zero. That is the formula. At a simple zero the sign of :math:`G` changes. So zeros of falling and of rising sign take turns, the
first is a falling one if :math:`G(s_0) > 0`, and the last one if :math:`G(s_1) < 0`. Those at which :math:`G` falls are the peaks. :math:`\blacksquare`

- *At a double zero* :math:`N` still counts it once, but it is no peak and no pass that a search would see: :math:`G` does not change its sign, and the second formula is wrong by a half.
- *The ends.* For the data of Theorem 4 take :math:`[b_0, b_1]`, or each piece of it on which there is a best :math:`\theta`. Beyond the ends there is no zero. Where there is no best
  :math:`\theta` the curve is not a part of the likelihood, and :math:`G` is not its slope. A piece that begins where :math:`c = 0` has to have :math:`G \ne 0` there.
- *As a proof* the integral has to be known to within :math:`\pi / 2`, *with a bound of the error*. The steps of Theorem 5 are the easier way to that. The arc tangent
  is what makes the count one expression, and not something that can be read off from the data: :math:`G` holds the best :math:`\theta` at each :math:`b`.
- *Without the ridge.* Zeros of a pair :math:`(\ell_b, \ell_a)` in a region can be counted by an integral over its edge, but each with the sign of :math:`\ell_{aa}
  \ell_{bb} - \ell_{ab}^2`: that gives peaks less passes (Kronecker). Picard's third function, :math:`\zeta (\ell_{aa} \ell_{bb} - \ell_{ab}^2)` with a third variable
  :math:`\zeta`, makes all signs :math:`+`, and the integral is then over the edge of a region in three dimensions. It is in the rows alone. *Quoted, not proven here.*

A Weibull with three peaks
--------------------------

**Theorem 7.** *The likelihood of a Weibull has at least three peaks on these 200 units:*

.. list-table::
   :header-rows: 1
   :widths: 40 40 20

   * - What is known
     - In the data only because
     - Units
   * - failed by 5
     - it failed by 600
     - 2
   * - failed by 10
     - it failed by 30
     - 20
   * - failed by 10
     - it failed by 600
     - 4
   * - failed by 150
     - it failed by 600
     - 60
   * - failed between 5 and 250
     - it failed by 600
     - 12
   * - failed between 5 and 250
     - it was alive at 2
     - 7
   * - running at 5
     - it was alive at 2
     - 65
   * - running at 10
     - it was alive at 2
     - 30

*Proof.* **This proof rests on a computation.** At a given shape :math:`b` the log-likelihood is strictly concave in the rate, so it is below each of its tangents. Two rates close together with slopes of
different signs give a ceiling over the whole line. With the ages in units of 20:

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - The line at the shape 0.02
     - below
     - -59.16
   * - a point at the shape 0.1289
     - above
     - -42.43
   * - the line at 0.385
     - below
     - -46.43
   * - a point at 0.9037
     - above
     - -41.74
   * - the line at 2
     - below
     - -49.53
   * - a point at 4.572
     - above
     - -46.56
   * - the line at 15
     - below
     - -58.87

(``more_examples.py``, with intervals rounded outwards.) In the strip between two lines the log-likelihood goes to :math:`- \infty` as the rate goes to 0, by the units known to have failed by 250 without
an upper end to their window, and as it goes to infinity, by those still running; evenly in :math:`b`, which is bounded there. So it has a highest value on the closed strip. That is above both lines, so it is inside. The
curve :math:`\ell^*` is analytic on the strip and not level, so its highest point is a peak. Theorem 1. :math:`\blacksquare`

That there are *no more* than three follows from Theorems 16 to 18.

No limit
--------

**Theorem 8.** *For every* :math:`K` *there are data on which the likelihood of a Weibull has at least* :math:`K` *peaks. The same is true of the Gumbel, the GumbelLEV, the Normal and the LogNormal. For the
Logistic and the LogLogistic there are data with* :math:`K` *strips of the half-plane that do not meet, each with a point inside that is as high as any in the closed strip, and higher than its edges. The rows are units
found failed and units still running, some of them in windows shut at both ends, with whole counts.*

*Proof.* Let :math:`y` be the log of the age for the Weibull, the LogNormal and the LogLogistic, and the age for the others. The law is :math:`\Phi(a y + b)`, :math:`a > 0`, with a density :math:`\varphi` that is continuous and above
0. (For the Weibull :math:`a` is the shape and :math:`\Phi(b) = 1 - e^{-\theta}`.) Take :math:`c, d > 0`, :math:`q_0 = c / (c + d)`, fractions :math:`p_0 \ne q_0` in (0, 1) and
:math:`p` strictly between the two.

*The data.* (i) :math:`N` units looked at once, at :math:`y = 0`: :math:`N p_0` found failed, the others running. (ii) For :math:`j = 1, \ldots, K`, with :math:`s_j = \rho^{-j}`: :math:`n` units that are in the data only because they failed in the
window from :math:`- c s_j` to :math:`d s_j`, also looked at once at :math:`y = 0`: :math:`n p` found failed, the others not yet.

*The line* :math:`b = \beta_0`. (i) adds :math:`N k(b)`, :math:`k = p_0 \log \Phi(b) + (1 - p_0) \log(1 - \Phi(b))`, *whatever* :math:`a` *is*. It is strictly highest at the :math:`\beta_0` with :math:`\Phi(\beta_0) = p_0`, and goes to
:math:`- \infty` as :math:`b \to \pm \infty`. At :math:`b = \beta_0` the group :math:`j` adds :math:`\Psi(a s_j)`,

.. math::

    \Psi(\tau) = n \left[ p \log q(\tau) + (1 - p) \log (1 - q(\tau)) \right] , \qquad q(\tau) = \frac{\Phi(\beta_0) - \Phi(\beta_0 - c
    \tau)}{\Phi(\beta_0 + d \tau) - \Phi(\beta_0 - c \tau)} .

:math:`q` is continuous on :math:`\tau > 0`. It tends to :math:`q_0` as :math:`\tau \to 0`, as the density at :math:`\beta_0` is above 0, and to :math:`p_0` as :math:`\tau \to \infty`. So :math:`q(\tau^*) = p` for some :math:`\tau^*`. There
:math:`\Psi` has the value :math:`\Psi^*`, above both its limits :math:`\Psi_0` and :math:`\Psi_\infty` at 0 and infinity, as :math:`p \log q + (1 - p) \log(1 - q)` is strictly highest at :math:`q = p`.

*Points and separating lines.* Let :math:`a_j = \tau^* \rho^j` and :math:`e_j = \rho^{j + 1/2}`, :math:`j = 0, \ldots, K` for the second. For a large :math:`\rho`, :math:`e_{j-1} < a_j < e_j`. As :math:`\rho \to \infty`, :math:`a_j s_i` tends to infinity for
:math:`i < j`, is :math:`\tau^*` for :math:`i = j` and tends to 0 for :math:`i > j`; and :math:`e_j s_i` tends to infinity for :math:`i \le j` and to 0 for :math:`i > j`. So the sum :math:`g(a)` of the :math:`K` groups on the line
:math:`b = \beta_0` tends

- at :math:`a_j` to :math:`(j - 1) \Psi_\infty + \Psi^* + (K - j) \Psi_0`,
- at :math:`e_j` to :math:`j \Psi_\infty + (K - j) \Psi_0`.

The first is above the second at :math:`j` by :math:`\Psi^* - \Psi_\infty` and above that at :math:`j - 1` by :math:`\Psi^* - \Psi_0`. Fix a :math:`\rho` so large that :math:`g(a_j)` is above :math:`g(e_{j-1})` and :math:`g(e_j)` for every :math:`j`.

*All places.* At :math:`a = e_j` the groups add to :math:`N k(b)` a function of :math:`b` that is continuous and at most 0, and :math:`g(e_j)` at :math:`\beta_0`. So as :math:`N \to \infty` the highest value over :math:`b`, less :math:`N k(\beta_0)`, tends to
:math:`g(e_j)`: away from :math:`\beta_0`, :math:`N (k(b) - k(\beta_0))` goes to :math:`- \infty` evenly. So for a large :math:`N`, which can be chosen with :math:`N p_0` whole, the value :math:`N k(\beta_0) + g(a_j)` at :math:`(a_j, \beta_0)` is
above everything on the two lines :math:`a = e_{j-1}` and :math:`a = e_j`.

*The strips.* On the closed strip between these lines the log-likelihood is at most :math:`N k(b)`, so it goes to :math:`- \infty` as :math:`b \to \pm \infty`, evenly in :math:`a`, and it has a highest value there. It is reached inside. The strips
of :math:`j = 1, \ldots, K` have no inner point in common. For the five families first named (H) holds for all rows by Theorem 2, at each :math:`a` there is a best value of the other parameter, as the log-likelihood goes to :math:`- \infty` both ways, and it is
analytic. So the ridge runs through the whole strip, analytic and not level, and its highest point there is a peak (Theorem 1). :math:`\blacksquare`

The two parameters of a row are all that is needed: a window around the age 1 on each of :math:`K` scales, so narrow or so wide that only one of them has a say at a given spread. It takes units found failed, units still
running, *and* windows shut at both ends. The page ``truncated`` has the like for the Logistic with exact failures through windows (its Theorem 10).

**What is known by the kinds of rows,** for the Weibull:

.. list-table::
   :header-rows: 1
   :widths: 62 38

   * - Rows
     - Peaks, at most
   * - all kinds, without windows
     - 1 (the first page)
   * - failures at known ages and running units, with late entry
     - 1 (``truncated``, Theorem 7)
   * - the same with units found failed
     - 2 or more: there are data with two (``truncated``, Theorem 9a)
   * - failures at known ages, all truncated at one age
     - **not known**; one at most among those with :math:`c \ge 3` (Theorem 9)
   * - failures at known ages, windows of other kinds
     - **not known**
   * - units found failed and running, some in windows shut at both ends
     - no limit (Theorem 8)

For a given number of rows there is a limit (the page on the number of peaks), but no useful number is known for it. The data of Theorem 8 have :math:`2 K + 2` different rows for :math:`K` peaks.

*Where the count is a plain formula.* For failures at known ages and running units, on :math:`y` the log of the age for a Weibull and the age for a Gumbel, ``truncated``, Theorem 7, gives it. Unless one time explains every
row there is one peak if some unit was watched from the start. If all entered late, at :math:`l_i`, and were last seen at :math:`p_i`, there is

.. math::

    \text{one peak if} \quad \bar y > \frac{\sum n_i (p_i^2 - l_i^2)}{2 \sum n_i (p_i - l_i)} , \quad \text{and none if not,}

:math:`\bar y` being the mean of the failures.

One right truncation
--------------------

**Theorem 9.** *Let failures at* :math:`0 < x_i \le T`, *two of them different, all be in the data because they failed by* :math:`T`, *for a Weibull. Then* :math:`c`, *the cumulative hazard at* :math:`T`, *rises with the shape along the ridge, and
where* :math:`c \ge 3` *the slope* :math:`g` *falls at each of its zeros. So at most one peak has* :math:`c \ge 3`, *that is a chance of at least* :math:`1 - e^{-3} = 0.95` *to fail by* :math:`T`, *and there is exactly one if* :math:`g > 0` *where*
:math:`c = 3`.

*Proof.* Put :math:`v_i = b \log(T / x_i) \ge 0`, :math:`u_i = e^{-v_i} = (x_i / T)^b`, and a bar for the mean over the failures. :math:`c = \theta T^b`, and with :math:`M = \bar u`,

.. math:: \frac{\ell}{n} = \log b - \bar v + \log \frac{c}{1 - e^{-c}} - c M

but for a constant. So :math:`m(-c) = M` on the ridge. :math:`M` falls strictly in :math:`b`, so :math:`c` rises. With :math:`M_1 = \overline{v e^{-v}}` and :math:`M_2 = \overline{v^2 e^{-v}}`, :math:`b \, dM / db = - M_1`, :math:`b \, dM_1 / db = M_1 - M_2` and
:math:`b \, dc / db = M_1 / m'(c)`. So

.. math::

    \frac{b g}{n} = 1 - \bar v + c M_1 , \qquad \frac{b}{n} \frac{d (b g)}{db} = - \bar v + c (M_1 - M_2) + \frac{M_1^2}{m'(c)} = -1 - c M_2 +
    \frac{M_1^2}{m'(c)} \quad \text{at } g = 0 .

By the inequality of Cauchy and Schwarz :math:`M_1^2 \le M M_2`, and as :math:`- u \log u` is concave :math:`M_1 \le - M \log M`. So this is at most

.. math:: -1 + (M \log M)^2 \left( \frac{1}{m'(c)} - \frac{c}{M} \right) , \qquad M = m(-c) ,

a function of :math:`c` alone (the bracket is above 0, as :math:`\chi < \psi`). It is below 0 for :math:`c \ge 3`: with :math:`E = e^c`, :math:`M = 1/c - 1/(E - 1) \le 1/c < 1/e`, so :math:`- M \log M \le \log(c) / c`, and what is left is

.. math:: \log^2(c) \; c \, (E - 1) (c E - E + 1) < (E - 1 - c) \left( (E - 1)^2 - c^2 E \right) .

Put :math:`c = 3 + y`. Then :math:`\log c \le 1.0987 + y / 3` and :math:`E = 20.08 \, (1 + y + y^2/2 + y^3/6 + y^4/24) + t` with a :math:`t \ge 0`. With that bound for :math:`\log c` the right side less the left is a polynomial in :math:`y` and :math:`t`, and all its coefficients are above 0, as are those of the two
factors on the right. (Enclosures in ``more_examples.py`` say the same for :math:`3 \le c \le 20`.) Two zeros of
falling sign in a row are not possible, and :math:`g < 0` in the end (Theorem 4 (b)). :math:`\blacksquare`

For :math:`c < 3` the bound is not enough, and :math:`g` can rise at a zero there. Whether two peaks are possible is **not known**.

A ceiling on the ridge
----------------------

A count needs every zero of the slope. To prove that a fit is the best takes less: a number that :math:`\ell^*` does not pass, for each piece of the shapes. Pieces with a number
below the fit are done with, whatever peaks they hold. This works for all rows in all windows of a law with a rate in front.

The law is the Weibull, on the log :math:`y` of the age: the cumulative hazard is :math:`\theta e^{b y}`, :math:`b > 0`. A row says that a unit failed in :math:`(p, q]`, or just at :math:`p = q`, seen only if it did
in :math:`(l, r]`. For a stretch :math:`J` let :math:`z_J` be the hazard that adds up over it, and :math:`z_0, z_1, z_2` those over :math:`(l, p]`, :math:`(p, q]` and :math:`(l, r]`. With :math:`\eta(z) = z / (e^z - 1) = 1 - \psi(z)` a row adds

.. math::

    - z_0 + \log(1 - e^{-z_1}) - \log(1 - e^{-z_2}) , \quad \text{or} \quad - z_0 + \log(b \theta) + b p - \log(1 - e^{-z_2}) \text{ at a known age.}

With :math:`\varphi = \log \theta` the slopes of these are

.. math::

    \frac{\partial}{\partial \varphi} : \; - z_0 + \psi(z_2) - \psi(z_1) \;\; (\psi(z_1) = 0 \text{ at a known age}) , \qquad \frac{\partial}{\partial b} \log z_J = q_J + \frac{\eta(b (q_J - p_J))}{b}

for a stretch from :math:`p_J` to :math:`q_J`, :math:`q_J` alone if it is from the start.

**Theorem 10.** *Let* :math:`[u, v]` *be a piece,* :math:`m` *in it, and* :math:`\varphi(b) = \varphi_0 + \varphi_1 (b - m)` *any line. Let* :math:`D` *be the slope of*
:math:`\ell(b, \varphi(b))` *in* :math:`b`, *and*

.. math::

    W \ge \ell(m, \varphi_0) + \max_{\xi, b \in [u, v]} D(\xi) (b - m) , \qquad S^+ \ge \ell_\varphi(b, \varphi(b)) , \quad S^- \ge - \ell_\varphi(b, \varphi(b)) , \quad S^\pm \ge 0 ,

*all over the piece;* :math:`\xi` *and* :math:`b` *go over it each by itself. If for some* :math:`f > 0` :math:`\ell_\varphi(b, \varphi(b) + f) < 0` *all over it, then there*

.. math:: \ell^*(b) \le U = W + \max \left( S^+ (e^f - 1) , \; S^- \kappa \right) ,

*with* :math:`\kappa = 1 - e^{-f}` *if also* :math:`\ell_\varphi(b, \varphi(b) - f) > 0` *all over it, and* :math:`\kappa = 1` *if not.* :math:`\ell^*` *is here the highest value over* :math:`\theta`, *or its limit
as* :math:`\theta \to 0` *where there is no best. If the bounds* :math:`W` *and* :math:`S^\pm` *are off by no more than a constant times the square of the length* :math:`h` *of the piece, and* :math:`\varphi_0` *is best at* :math:`m`, *then* :math:`U`
*is above the highest value of* :math:`\ell^*` *on the piece by no more than a constant times* :math:`h^2`.

*Proof.* By the mean value theorem :math:`\ell(b, \varphi(b)) = \ell(m, \varphi_0) + D(\xi)(b - m)` with a :math:`\xi` between :math:`m` and :math:`b`, which is at most :math:`W`. At a given :math:`b`, :math:`\ell` is concave in :math:`\theta` (Theorem 2), so with :math:`\theta_0 = e^{\varphi(b)}` it is at most
:math:`W + \theta_0 \ell_\theta (\theta / \theta_0 - 1)`, and :math:`\theta_0 \ell_\theta = \ell_\varphi`. As it falls at :math:`\theta_0 e^f`, the highest value is approached at some
:math:`\theta / \theta_0` between 0 and :math:`e^f`, and above :math:`e^{-f}` if it rises there. That is the bound. For the last claim: :math:`D(b) = \ell^{*\prime}(m) + O(h)`, so :math:`W` is within :math:`O(h^2)` of the larger of
:math:`\ell^*(m) \pm |\ell^{*\prime}(m)| h'` at the end concerned, and :math:`\ell^*` is as near to that. :math:`\ell_\varphi` is 0 at :math:`m` and :math:`O(h)` on the piece, and so is the :math:`f` that is needed. :math:`\blacksquare`

The line is a guess, by plain numbers, and need not be right: a bad one makes :math:`U` larger, never wrong. Where the best :math:`\theta` is 0, or next to it, the line is held at a small :math:`\theta`.

**Theorem 10a.** (Sharper, with one more derivative.) *Let the hazard be* :math:`\theta e^{b y}`, :math:`\varphi = \log \theta`, *and take the piece and the line of Theorem 10, with* :math:`|b - m| \le h` *on the piece.
For a stretch* :math:`J` *let* :math:`s_J` *be* :math:`\varphi_1` *and the mean of* :math:`y` *in it under* :math:`e^{b y}`, *and* :math:`v_J` *the variance there. For a stretch from* :math:`- \infty` *to* :math:`q`, *where* :math:`b > 0`, *these are* :math:`q - 1/b` *and* :math:`1 / b^2`. *With* :math:`\gamma = \psi - \chi` *the
row of a range has, along the line,*

.. math::

    D = - z_0 s_0 + \eta(z_1) s_1 - \eta(z_2) s_2 , \qquad D' = - z_0 (s_0^2 + v_0) + \eta(z_1) v_1 - \gamma(z_1) s_1^2 - \eta(z_2) v_2 + \gamma(z_2) s_2^2 ,

.. math::

    S = \ell_\varphi = - z_0 + \psi(z_2) - \psi(z_1) , \qquad S' = - z_0 s_0 + \gamma(z_2) s_2 - \gamma(z_1) s_1 .

*For a failure at the known age* :math:`p` *the terms with* :math:`z_1` *are left out, and* :math:`D` *has* :math:`\varphi_1 + p` *more. Let* :math:`K \ge D'` *and* :math:`K' \ge |S'|` *on the piece, for the sums over all rows. Then Theorem 10 holds with*

.. math:: W = \ell(m, \varphi_0) + |D(m)| \, h + \tfrac12 \max(K, 0) \, h^2 , \qquad S^\pm = \max(\pm S(m), 0) + K' h ,

*and, if* :math:`K < 0`, *with* :math:`W = \ell(m, \varphi_0) + D(m)^2 / (2 |K|)` *as well. A stretch without an end has* :math:`z = \infty`, *and its terms in the four sums are 0, but for* :math:`\psi = 1`. *(For* :math:`b < 0` *too: what is left of the hazard counts as "never", as after Theorem 2.)*

*Proof.* On the line :math:`\log z_J` has the slope :math:`s_J`, whose slope is :math:`v_J`. The slope of :math:`\log(1 - e^{-z})` in :math:`\log z` is :math:`\eta(z)`, and that of :math:`\psi = 1 - \eta` is :math:`\gamma` (proof of Theorem 4). That gives the four formulas. The bounds are Taylor's: :math:`\ell(b, \varphi(b)) \le \ell(m, \varphi_0) +
D(m) \delta + \frac12 K \delta^2` with :math:`\delta = b - m`. For :math:`K < 0` the right side is highest at :math:`\delta = D(m) / |K|`. :math:`\blacksquare`

The last form is what settles the piece with the peak: if :math:`m` is close to it, :math:`D(m)` is next to 0, and the piece need not be short.

**Theorem 10b.** (What a better rate adds, in the rate itself.) *Take a* :math:`b` *of the piece, the rate* :math:`\theta_0` *of the line there, and* :math:`x = \theta / \theta_0`. *Let* :math:`P` *be the ranges with an end,* :math:`Q` *the windows with one, and* :math:`N` *the weight of the exact failures and of* :math:`P`
*less that of* :math:`Q`. *As a function of* :math:`x` *the log-likelihood is concave with the slope* :math:`S = \ell_\varphi` *at 1, and minus its second derivative is*

.. math:: \frac{1}{x^2} \left[ N + \sum_Q n \, \chi(x z_2) - \sum_P n \, \chi(x z_1) \right] , \qquad N \ge 0 .

*Let* :math:`f > 0`, *and let* :math:`\zeta_2` *be no more than* :math:`z_2` *and* :math:`\zeta_1` *no less than* :math:`z_1` *anywhere on the piece. For* :math:`x > 0` *with* :math:`|x - 1| \le f` *that is at least*

.. math::

    \mu = \frac{N + \sum_Q n \, \chi((1 + f) \zeta_2)}{(1 + f)^2} - \sum_P n \min \left( \frac{\chi((1 - f) \zeta_1)}{(1 - f)^2} , \; \frac{\zeta_1^2}{12} \right) ,

*the first of the two left out for* :math:`f \ge 1`. *If* :math:`|S| \le s` *on the piece,* :math:`\mu > 0` *and* :math:`s \le f \mu`, *then* :math:`\ell^*` *is at most* :math:`s^2 / (2 \mu)` *above the value on the line. And if* :math:`S \le 0` *on the piece, at most* :math:`\max (-S)` *above it.*

*Proof.* The second derivative of :math:`\log(1 - e^{-v})` is :math:`- e^{-v} / (1 - e^{-v})^2 = (\chi(v) - 1) / v^2`, and that of :math:`\log x` is :math:`- 1 / x^2`. That gives the first formula. Every window with an end is that of an exact failure or of a range with an end, so :math:`N \ge 0`. :math:`\chi` rises and
:math:`\chi(v) / v^2 = m'(v)` falls, from :math:`1/12`. So :math:`\chi(x z) / x^2` falls in :math:`x` and rises in :math:`z`, which gives :math:`\mu`. Away from 1 on either side the gain at the distance :math:`t \le f` is at most :math:`s t - \mu t^2 / 2 \le s^2 / (2 \mu)`, and the slope outwards at :math:`t = f` is at most :math:`s - \mu f \le 0`. By concavity nothing is gained
beyond. For :math:`f \ge 1` there is no end on the left but :math:`x \to 0`, and the bound of the gain holds up to that limit. If :math:`S \le 0` only :math:`x < 1` can gain, and by the tangent at most :math:`- S (1 - x)`. :math:`\blacksquare`

In :math:`\log \theta` the like bound is poor where the best rate goes to 0, as there is no end that way.

**Theorem 11.** *(The ends.) (a) On* :math:`(0, v]` *the bound of Theorem 10 holds with* :math:`\ell` *itself bounded in the place of* :math:`W`, *and a* :math:`\varphi` *that does not move. The rows have limits as* :math:`b \to 0`, *in the scale of* :math:`\theta` *if a unit watched from
the start was not simply found failed, and in that of* :math:`\theta b` *if there is none; in the second case units watched from the start add at most 0 and are left out.*

*(b) Let no failure be at a known age, and* :math:`\tau` *an age such that every row with* :math:`q < r` *and* :math:`q \le \tau` *is called early, and every other with* :math:`p > l` *and* :math:`p \ge \tau` *late. Let* :math:`\tilde \ell` *be the log-likelihood in which an early row is only known
to have failed by* :math:`q`, *seen by* :math:`r`, *a late one only to have run to* :math:`p`, *seen from* :math:`l`, *and the others are left out. Then for every* :math:`b \ge B` :math:`\ell^*(b) \le \tilde \ell^*(B)`.

*(c) Let there be* :math:`N` *failures at known ages. Let* :math:`E` *be rows with the same* :math:`q < r`, *and* :math:`F` *rows with the same* :math:`p > l`, *of the weights* :math:`n_E` *and* :math:`n_F`, :math:`q < p` *on the log age,* :math:`G = (p - q) / 2`, *and* :math:`\kappa(x) = 1 - e^{-B
x}`. *Put* :math:`g = \min(G / 2, \min_E (r - q))`, :math:`\zeta = \kappa(\min_F (p - l)) \, e^{3 B G / 2}` *and* :math:`C = N \log B - \sum_{\text{exact}} n_i \log \kappa(p_i - l_i)`. *If* :math:`B g n_E > N`, :math:`\zeta \ge 2` *and* :math:`\frac32 B G (\zeta - 1) n_F > N`, *then
for every* :math:`b \ge B` :math:`\ell^*(b)` *is at most the larger of*

.. math::

    C + \sum_E n_i \left[ \log 1.6 - B g - \log \kappa(r_i - l_i) \right] \quad \text{and} \quad C - n_F (\zeta - \log \zeta - 0.46) .

*(The ages at which failures are known count on the log scale: a constant is left out.)*

*Proof.* (a) Theorem 10's proof, with a bound of :math:`\ell` on the line in the place of :math:`W`. That the rows have limits: :math:`z_J / \theta` tends to 1 for a stretch from the start, and :math:`z_J / (\theta b)` to :math:`q_J - p_J` for another. The bounds are taken from the ratio
:math:`z_1 / z_2`, in which :math:`\theta` and :math:`b` cancel.

(b) For :math:`0 \le e \le x \le y`, :math:`(x - e) / (y - e) \le x / y`. So an early row has at most the chance :math:`(1 - e^{-\Lambda(q)}) / (1 - e^{-\Lambda(r)})`, :math:`\Lambda` being the cumulative hazard, and a late one at most :math:`e^{- \Lambda(p) + \Lambda(l)}`. Others
add at most 0. Hold :math:`\Lambda(\tau)`; then :math:`\log \Lambda(x)` has the slope :math:`x - \tau` in :math:`b`. The log of the first has the slope :math:`\eta(\Lambda(q)) (q - \tau) - \eta(\Lambda(r)) (r - \tau)`. That is at most 0 if :math:`r \ge \tau`, and also if :math:`q < r < \tau`,
as :math:`\eta` falls. The second has :math:`- \Lambda(p) (p - \tau) + \Lambda(l) (l - \tau) \le 0`, as :math:`p \ge \tau` and :math:`\Lambda(p) \ge \Lambda(l)`. So at each :math:`\Lambda(\tau)` the bound falls in :math:`b`, and so does its highest value.

(c) An exact failure at :math:`p` adds the log of :math:`b \Lambda(p) e^{-(\Lambda(p) - \Lambda(l))} / (1 - e^{-(\Lambda(r) - \Lambda(l))})`. With :math:`\kappa = 1 - e^{-b (p - l)}` and :math:`z = \kappa \Lambda(p) = \Lambda(p) - \Lambda(l) \le \Lambda(r) - \Lambda(l)` it is at most
:math:`(b / \kappa) \, z / (e^z - 1) \le b / \kappa`. That is :math:`C`, with :math:`b` for :math:`B`; ranges add at most 0. Let :math:`\tau` be the middle of :math:`q` and :math:`p`. *If* :math:`\Lambda(\tau) \le e^{b G / 2}`, then :math:`\Lambda(q) \le e^{-b G / 2}`. As :math:`1 - e^{-x} \ge
\min(1, x) / 1.582`, a row of :math:`E` has at most the chance :math:`1.582 \max(\Lambda(q), \Lambda(q) / \Lambda(r)) \le 1.6 \, e^{- b g}`, and an exact one :math:`b / \kappa(r - l)` times that. *If not,* :math:`\Lambda(p) - \Lambda(l) \ge \zeta`, and a row of :math:`F` adds at most :math:`- \zeta`, or, if it is exact,
:math:`\log (b / \kappa) + \log \zeta - \zeta + 0.46`. The two sums fall in :math:`b` from :math:`B` on by the three conditions. :math:`\blacksquare`

*The walk.* Find a high point by any search. Shrink :math:`v` in (a) and raise :math:`B` in (b) or (c) until both are below it. Cut what lies between into pieces, and those whose :math:`U` is not below it into two, until none is left. Then *no Weibull is above the point found by more than the margin asked
for* (:math:`10^{-6}` here), however many peaks there are. If one time explains every row, or if the best is approached at the shape 0 or at a rate of 0, the walk has no end without the margin, as it should: there is no best Weibull, and the script says *not proven*.

*With a margin the walk alone does not show that there is a best Weibull.* The point found can be within it of the highest value while the likelihood goes on rising, by less than the margin, towards a law that no Weibull is: a spike at the one age that every row allows, a law with the same share of failures at every log
age of a window, or a power of the age. So the package calls such a fit the best only where the rows rule out every such limit, or where its log-likelihood is above that of the best of them by more than rounding.

.. list-table::
   :header-rows: 1
   :widths: 34 18 16 14 18

   * - Data
     - Highest at the shape
     - Search
     - Pieces
     - Proof
   * - Theorem 7, 200 units
     - 0.90575
     - 0.2 s
     - 588
     - 1.1 s
   * - Theorem 8, :math:`K = 3`, :math:`\rho = 40`, :math:`N = 2000`
     - 23,862
     - 0.2 s
     - 186
     - 1.2 s
   * - :math:`K = 5`, :math:`\rho = 40`, :math:`N = 5000`
     - 1,017,800
     - 0.5 s
     - 290
     - 1.9 s
   * - :math:`K = 7`, :math:`\rho = 20`, :math:`N = 9000`
     - 28,160,000
     - 1.3 s
     - 368
     - 2.1 s

(``ceiling.py``, with the bounds of Theorem 10 and not yet those of 10a. For the last three :math:`p_0 = 0.9`, :math:`p = \frac12`, :math:`c = 1`, :math:`d = 9`, :math:`n = 20`. They have few different rows. The logs of the ages, as the computer has them, are taken for the data. **The result for one set of data rests on a computation**, with the assumption on ``exp``, ``expm1`` and
``log`` made above; the bound in (c) is worked out in plain numbers with a margin of :math:`10^{-9}` of its size, and so is the
value at the point found.)

*The other families.* All of this is about the hazard :math:`\theta e^{b y}`, up to a constant in :math:`\theta`. The Gumbel has it on the age, and the GumbelLEV on minus the age, with starts and ends exchanged. A Gompertz has it on the age with :math:`b` of any sign, and every
window starts somewhere. Theorem 10 holds for it as it stands, with a slope of :math:`\log z_J` that is the mean of :math:`y` in the stretch under :math:`e^{b y}`, for :math:`b \le 0` as well. So do Theorem 11 (b) and (c). In the place of (a) it has another end.

**Theorem 12.** *For a Gompertz let* :math:`l_0` *be the earliest start of a window and* :math:`B > 0`. *Let* :math:`I` *be the rows that start inside their windows and end,* :math:`l < p \le q < \infty`, *exact failures included,* :math:`F` *those found failed,* :math:`p = l`, :math:`r =
\infty`, *and* :math:`H` *those still running at* :math:`p`, *seen from* :math:`l_0`, :math:`r = \infty`. *Let* :math:`B (p - l) \ge 1` *for each exact failure. Then for every* :math:`b \le - B` :math:`\ell^*(b)` *is at most*

.. math::

    \sum_I n_i \left[ - B d_i - \log(1 - e^{- B d_i}) + \epsilon_i \log B \right] + \sup_{\Lambda > 0} \left\{ \sum_F n_i \log \left( 1 - \exp(- \Lambda e^{- B (l_i - l_0)}) \right) - \Lambda
    \sum_H n_i \left( 1 - e^{- B (p_i - l_0)} \right) \right\} ,

*with* :math:`d_i = p_i - l_i`, *and* :math:`\epsilon_i = 1` *for an exact failure and 0 for a range.*

*Proof.* Let :math:`\beta = |b| \ge B`, and let :math:`\Lambda = \theta e^{- \beta l_0} / \beta` be the hazard that adds up from :math:`l_0` on for ever. From an age :math:`x` on it is :math:`\Lambda e^{- \beta (x - l_0)}`. For a row write :math:`z` for that from :math:`l` on; up to :math:`x` it is then :math:`z (1 - e^{- \beta (x - l)})`.

*Rows of* :math:`I`. With :math:`c = 1 - e^{- \beta d}`, a unit passes :math:`p` with the chance :math:`e^{- z c}`, and the hazard after :math:`p` is :math:`z e^{- \beta d}` in all. So the chance of the range is at most :math:`z e^{- \beta d} e^{- z c}`, and that of the window at least :math:`1 - e^{- z c}`, as :math:`r \ge p`. The row has at most
:math:`e^{- \beta d} z / (e^{z c} - 1) \le e^{- \beta d} / c`. An exact failure has the hazard :math:`\beta z e^{- \beta d}`, and so :math:`\beta` times that. Both fall in :math:`\beta` from :math:`B` on, the second as :math:`\beta d \ge 1`.

*Rows of* :math:`F` have at most the chance :math:`1 - e^{- z}`, and :math:`z = \Lambda e^{- \beta (l - l_0)}` falls in :math:`\beta`. *Rows of* :math:`H` have :math:`e^{- \Lambda (1 - e^{- \beta (p - l_0)})}`, which falls in :math:`\beta` too. All other rows add at most 0. So at each :math:`\Lambda` the bound at :math:`\beta` is at most that at
:math:`B`. :math:`\blacksquare`

The highest value over :math:`\Lambda` is that of a concave function of one number, and is enclosed by two tangents, as in Theorem 7. If :math:`F` or :math:`H` is empty it is 0.

A ceiling for the Normal and the LogNormal
------------------------------------------

The age, or its log for a LogNormal, is :math:`y`, normal with the mean :math:`\mu` and the spread :math:`\sigma`. Put :math:`k = 1 / \sigma^2` and :math:`\eta = \mu / \sigma^2`. For a stretch :math:`S` let

.. math:: A_S(k, \eta) = \log \int_S e^{\eta y - k y^2 / 2} \, dy .

A row in the range :math:`E` and the window :math:`F` adds :math:`A_E - A_F`, a failure at a known age :math:`y` adds :math:`\eta y - k y^2 / 2 - A_F`. At a held :math:`k` this is strictly concave in :math:`\eta` (Theorem 2 with :math:`T = y`). **In a regression**
:math:`\eta_i = x_i' \kappa`, one :math:`\kappa` for all rows, it is concave in :math:`\kappa`. (The page ``ph_one_curve``, Theorem 7, has that and when there is a highest point.)

Take a line :math:`\kappa(k) = \kappa_0 + \kappa_1 (k - m)`. Along it the exponent of row :math:`i` changes at the rate :math:`f_i(y) = x_i' \kappa_1 \, y - y^2 / 2`. So every derivative along the line, in :math:`\eta`, or mixed, is a joint cumulant of :math:`f_i` and :math:`y` under the law cut to the stretch, that
of the range less that of the window (a known age has the value of :math:`f` and :math:`y` itself for the first, and 0 for all others). With :math:`E_S`, :math:`\text{Var}_S`, :math:`\text{Cov}_S` for the law cut to :math:`S`, and sums over the rows with their weights,

.. math::

    D = \sum \left( E_E f - E_F f \right) , \quad D' = \sum \left( \text{Var}_E f - \text{Var}_F f \right) , \quad s = \sum x_i \left( E_E y - E_F y \right) , \quad s' = \sum x_i \left( \text{Cov}_E(y, f) -
    \text{Cov}_F(y, f) \right) ,

.. math:: J = - \ell_{\kappa \kappa} = \sum x_i x_i' \left( \text{Var}_F y - \text{Var}_E y \right) .

**Theorem 13.** *Let* :math:`|k - m| \le h` *on a piece, and let* :math:`D, D', s, s'` *be taken at* :math:`m`. *Let* :math:`C \ge |D''|` *and* :math:`c \ge |s''|` *all over it. Let* :math:`J` *be at least* :math:`M`, *a positive definite matrix, at every* :math:`k` *of the piece and every*
:math:`\kappa` *with* :math:`|\kappa - \kappa(k)|_M \le \rho`, *where* :math:`|v|_M^2 = v' M v`. *Put* :math:`S = |s|_* + h |s'|_* + \frac12 h^2 c`, *with* :math:`|v|_*^2 = v' M^{-1} v`, *the norm in which* :math:`c` *is taken too. If* :math:`\rho \ge 2 S`, *then on the piece*

.. math::

    \ell^*(k) \le \ell(m, \kappa_0) + \max_{|\delta| \le h} \left( D \delta + \tfrac12 D' \delta^2 \right) + \tfrac16 C h^3 + \tfrac12 S^2 .

*Proof.* The first three terms bound :math:`\ell` on the line, by Taylor. :math:`S` bounds the slope of :math:`\ell` in :math:`\kappa` on the line, in the norm :math:`|\cdot|_*`, in the same way. At a held :math:`k` go from :math:`\kappa(k)` along a ray, to the distance :math:`t` in :math:`|\cdot|_M`. Up to :math:`\rho` the
gain is at most :math:`S t - t^2 / 2`, which is at most :math:`S^2 / 2`, and at most 0 at :math:`t = 2 S \le \rho`. The function is concave, and from there on it stays below 0. :math:`\blacksquare`

*Bounds over the piece.* Let :math:`\tilde f` and :math:`\tilde y` be :math:`f` and :math:`y` less their means at :math:`(m, \kappa_0)`. The law at :math:`k = m + \delta` and at a distance :math:`\epsilon` from the line in :math:`\eta` has the density :math:`e^{\delta \tilde f + \epsilon \tilde y}` over that at the middle, but for a constant. The
integral of that is at least 1, by Jensen's inequality. For :math:`g \ge 0` the integral of :math:`e^{\delta \tilde f + \epsilon \tilde y} g` is convex in :math:`(\delta, \epsilon)`, so it is highest at a corner of the box. So the mean of :math:`g` anywhere in the box is at most the highest of
four integrals under the law at the middle. With :math:`g = |\tilde f|^3, |\tilde y|^3, \tilde f^2, \tilde y^2` that bounds the third cumulants, by Hoelder's inequality, once the shift of the two means is added, which is an integral of variances. And those bound :math:`C`, :math:`c` and how far :math:`J` can fall from its value at the middle.

**Theorem 14.** *(Small spreads, one mean.) (a) Without known ages Theorem 11 (b) holds, with* :math:`k` *for* :math:`b`: *for a* :math:`\tau` *an early row becomes "failed by* :math:`q`, *seen by* :math:`r`", *a late one "ran to* :math:`p`, *seen from* :math:`l`", *the others are left out, and what is left at* :math:`K` *has a
highest value over the mean that* :math:`\ell^*(k)` *does not pass for* :math:`k \ge K`.

*(b) Let each known age be inside its window,* :math:`l < x < r`. *Let* :math:`E` *be rows with the same* :math:`q < r`, :math:`F` *rows with the same* :math:`p > l`, :math:`q < p`, :math:`G = (p - q) / 2`, *and* :math:`\delta_i = \min(r_i - q, G / 2)` *on* :math:`E`, :math:`\min(p - l_i, G / 2)` *on* :math:`F`. *A range of
one of the two has the term* :math:`- z_i`, :math:`z_i = K G \delta_i / 2`, *a known age* :math:`\log(K G / 2) - \log(e^{z_i} - 1)`, *and every known age that is not in the one looked at* :math:`\frac12 + \log \max(\sqrt K, 1 / \min(x - l, r - x))`. *If for each of the two the sum of* :math:`n_i z_i` *over it is above the
weight of its known ages and half that of the others, then* :math:`\ell^*(k)` *is for* :math:`k \ge K` *at most the larger of the two sums.*

*Proof.* (a) With :math:`\Lambda` replaced by the place: hold :math:`u = \sqrt k (\tau - \mu)`, so that an age :math:`x` is at :math:`u + \sqrt k (x - \tau)`. With :math:`\lambda = \varphi / \Phi`, which falls, the log of :math:`\Phi(q) / \Phi(r)` has in :math:`\sqrt k` the slope :math:`\lambda_q (q - \tau) - \lambda_r (r - \tau) \le 0`, by the two cases of
Theorem 11 (b). A late row is the mirror image.

(b) :math:`\mu` is at or after the middle of :math:`q` and :math:`p`, or at or before it. Take the first; the second is the mirror image. On :math:`E` the density rises on the way from :math:`q` to :math:`q + \delta`, at a rate of at least :math:`k (G - \delta) \ge k G / 2` =: :math:`\rho_0`. So a known age has at most :math:`\rho_0 / (e^{\rho_0 \delta} - 1)` over the
chance of its window. For a range :math:`\log \Phi(q) - \log \Phi(q + \delta)` is minus the integral of :math:`\lambda \ge |z|`, at most :math:`- k \delta G / 2`. Any other known age has at most :math:`e^{1/2} \max(\sqrt k, 1 / \min(x - l, r - x))` (Lemma 3 of ``truncated`` and its mirror image), and ranges add at most 0. In :math:`\log k` the sum has at most the slope
:math:`\frac12 n + n_E - \sum n_i z_i`, with :math:`n` the other known ages and :math:`n_E` those in :math:`E`. By the condition it falls from :math:`K` on. :math:`\blacksquare`

**Theorem 15.** *(Large spreads, one mean.) Let the finite ages be moved and scaled to lie in* :math:`[0, 1]`. *For every* :math:`0 < k' \le k` *each of these bounds* :math:`\ell^*(k')`, *where it is finite.*

*(a) Let every window without a start belong to a unit found failed. Leave these rows out. Theorem 13 holds for the others on the piece* :math:`[0, k]`, *with* :math:`m = 0`, *a* :math:`\kappa_0 < 0` *if some window has no end, and corners* :math:`\delta = 0` *and* :math:`k` *in the bounds. The mirror image: every window without an end belongs to a unit still running, and* :math:`\kappa_0 > 0`.

*(b) With* :math:`c = \mu / \sigma`, :math:`t = \sqrt k` *and* :math:`\alpha` *the hazard of the standard normal, the highest value over* :math:`c` *of the sum of*

- :math:`\log \Phi(t q - c)` *for a unit found failed,* :math:`\log \Phi(c)` *for one still running, both without a window;*
- :math:`\log(t \, w \, \varphi(0)) - \frac12 \max(-c, c - t, 0)^2` *for other rows without a window;*
- :math:`\log(t \, w \, \alpha(t - c))` *for a row with a finite* :math:`q` *in a window that has only a start, with* :math:`w = q - l` *for a range;* :math:`\log(t \, w \, \alpha(c))` *for one with a finite* :math:`p` *in a window that has only an end, with* :math:`w = r - p`;
- *for a window* :math:`[l, r]` *shut at both ends,* :math:`\log(w / (r - l)) + (t Z + k)(r - l)` *where* :math:`|c| \le Z`, *and beyond* :math:`Z` *0 for a range and* :math:`\log(1 / (r - l) + t |c| + k)` *for a known age;*

*with* :math:`w = 1` *for a known age and the length of the range otherwise, and 0 for all other rows.*

*Proof.* (a) A row that is left out adds at most 0. At :math:`k = 0` the integrals are finite for the :math:`\kappa` named, and all that Theorem 13 uses is the form of :math:`A_S`. For the ranges of :math:`f` and :math:`y` only :math:`\delta \ge 0` is asked for.

(b) At :math:`k'` an age :math:`y` is at :math:`z = \sqrt{k'} y - c` with :math:`0 \le \sqrt{k'} y \le t`. The first line follows, as :math:`\Phi` rises. A density is at most :math:`\sqrt{k'} \varphi` at the point of :math:`[-c, t - c]` next to 0. After the start of a window a unit fails at the hazard :math:`\sqrt{k'} \alpha(z)`, which rises with :math:`z`; a range has at
most its length, from the start of the window on, times the highest hazard. Before an end it is the mirror image. In a shut window the log density has a slope of at most :math:`t |c| + k` in size. So a range or a known age is within the factor :math:`e^{(t |c| + k)(r - l)}` of its share of the length, and a density that falls at a rate of at most :math:`v` on both sides is at most
:math:`v / (1 - e^{- v (r - l)}) \le v + 1 / (r - l)` over its chance. :math:`\blacksquare`

Each sum in (b) is concave in :math:`c` on each of the three stretches :math:`|c| \le Z`, :math:`c \ge Z`, :math:`c \le -Z` (:math:`\log \Phi` and :math:`\log \alpha` are, the second because the slope of :math:`\log \alpha` is :math:`\alpha(z) - z` and :math:`\alpha' < 1`, Sampford 1953), so its highest value is found by a search and bounded by chords.

*The walk* is that of Theorem 11. At a large spread a unit found failed without a start of its window, or one still running without an end, can be next to certain, with huge bends that cancel. So on a piece where the ceiling fails, it is taken once more with one kind of these rows left out.

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Data
     - Search
     - Pieces
     - Proof
   * - 60 failures, seen from 0 to 3
     - 0.3 s
     - 84
     - 0.1 s
   * - found failed, running, in intervals and windows, 6 different rows
     - 1.8 s
     - 112
     - 1.1 s
   * - Theorem 8, :math:`K = 3`, :math:`\rho = 40`, :math:`N = 2000`
     - 7.3 s
     - 1,418
     - 14.9 s

(``normal_ceiling.py``. **These rest on a computation in plain numbers**, not in intervals: a margin of :math:`10^{-12}` of the size of all terms is added to each ceiling. The means come from one Gauss rule with 120 points, whose own error is far below the rounding for these integrands, polynomials of degree 8 at most times the density. (:math:`|f|^3` and :math:`|y|^3` have a kink, where the rule is good to
:math:`10^{-6}` only. So :math:`E |f|^3 \le \sqrt{E f^2 \, E f^4}` is used, and the same for :math:`y`.) A stretch is cut where the density has fallen by
:math:`e^{-45}`, no piece is taken whose corners raise it by more than :math:`e^{20}` anywhere, and the bounds of the third cumulants are widened by :math:`10^{-6}` for what was cut. Rows with the same window
share its work, so many failures seen through one window cost no more than one.)

**For a regression** Theorem 13 holds as it is written. Theorems 14 and 15 are for one mean. Ends for several values of the covariates are **not proven**.

The count for all rows
----------------------

Theorem 5 counts for failures and running units. Here is the count for *all rows in all windows*, for the Weibull, the Gumbel and the GumbelLEV. The steps between two ends are as there, with
enclosures of the slopes in the place of the formulas of Theorem 4 (Theorem 18). What is new is the two ends (Theorems 16 and 17).

The hazard is :math:`k e^{b y}`, :math:`b > 0`, on the log :math:`y` of the age for the Weibull, the age for the Gumbel and minus the age for the GumbelLEV, with starts and ends exchanged there. A row :math:`i` of the weight :math:`n > 0`
says that a unit failed in :math:`(p, q]`, or just at :math:`p = q` (*exact*, :math:`p > l`), in the data because it did in :math:`(l, r]`, with :math:`l \le p \le q \le r`. A unit still running has :math:`q = r`, the end of its window or
:math:`\infty`. The rows that say nothing (:math:`p = l`, :math:`q = r`) are left out. (For a GumbelLEV, whose ages are turned round, :math:`p > l` leaves out a failure at the very end of its
window, and the code gives no count for data with one.) A row is *known to have failed* if :math:`q < \infty`. For a stretch :math:`J` let :math:`z_J = k \int_J e^{b y} dy` and :math:`m_J` the mean of
:math:`y` in it under :math:`e^{b y}`; :math:`z_0, z_1, z_2` and :math:`m_0, m_1, m_2` are those of :math:`(l, p]`, :math:`(p, q]` and :math:`(l, r]`. As before :math:`\eta(z) = z / (e^z - 1)`, which falls from 1 to 0. :math:`\Lambda(x) = k
e^{b x} / b`.

*Slopes with the hazard at one age held.* With :math:`c = \log k` and any number :math:`\tau` put

.. math::

    F_\tau = \ell_b - \tau \, \ell_c = \sum n \left[ - z_0 (m_0 - \tau) + \epsilon (p - \tau) + \eta(z_1) (m_1 - \tau) - \eta(z_2) (m_2 - \tau) \right] , \qquad
    \ell_c = \sum n \left[ - z_0 + \epsilon + \eta(z_1) - \eta(z_2) \right] ,

:math:`\epsilon = 1` for an exact failure, whose term with :math:`z_1` is left out, and 0 for others; a stretch without an end has :math:`\eta = 0`. (The slope of :math:`\log z_J` in :math:`b` is :math:`m_J`.) *At a point where both slopes are zero,*
:math:`F_\tau = 0` *for every* :math:`\tau`. So there is none where :math:`\ell_c \ne 0`, or :math:`F_\tau \ne 0` for some :math:`\tau`, which can be chosen anew at each point.

These are used below. (i) :math:`\eta(z) \ge 1 - z / 2`, and :math:`\eta(z) = \frac{z / 2}{\sinh(z / 2)} e^{- z / 2} \le e^{- z / 2}`. (ii) For a stretch from :math:`a` to :math:`e`, :math:`m = e - \frac1b + \frac{d}{e^{b d} - 1}` with :math:`d = e - a`, the last term 0 for
:math:`a = - \infty`. So :math:`e - \frac1b \le m \le e`. (iii) :math:`\int_{- \infty}^p (\tau - y) \, k e^{b y} dy = \Lambda(p) (\tau - p + \frac1b)`. (iv) A row known to have failed adds at least 0 to :math:`\ell_c + \sum n z_0`, as :math:`z_1 \le
z_2`, and at most :math:`n`; a unit still running with :math:`r = \infty` adds 0.

**Theorem 16.** *(Large* :math:`b`.) *Let* :math:`P` *be the largest* :math:`p` *of the rows with* :math:`p > l`, *and let some row have* :math:`q < P` *and* :math:`q < r`. *Let* :math:`N` *be the weight of the rows known to have failed, and with* :math:`B > 0`

.. math:: w^* = \frac{N}{\sum_{p = P > l} n \left( 1 - e^{- B (P - l)} \right)} , \qquad g = \min \{ q - P : P < q < \infty \} \; (\infty \text{ if there is none}) , \qquad \omega = e^{- B g / 2} .

*Let* :math:`B (r - P) > 1` *for each finite* :math:`r > P`. *For a row known to have failed in a window that ends, and a number* :math:`\eta_0`, *put*

.. math::

    \rho(\eta_0) = \begin{cases} - \eta_0 \left( r - q - \frac1B \right) & q < r , \; r - q \ge \frac1B \\ \frac1B - (r - q) & q < r , \; r - q < \frac1B \\ (q - p) / (e^{B (q - p)} - 1) & q = r , \text{ not exact} \\
    \frac1B & q = r , \text{ exact} \end{cases}

*with 1 in the place of* :math:`\eta_0` *for an exact failure. Suppose that*

*(a)*

.. math::

    w^* \sum_{p > l} n \, e^{- B (P - p)} \left( P - p + \tfrac1B \right) + \sum_{P < q < \infty} n \, (q - P) \, e^{- \zeta / 2} - \sum_{q \le P < r} n \, \eta_0 \, (P - q) + \sum_{q \le r \le P} n \, \rho(\eta_0) \; < \; 0 ,

*with* :math:`\eta_0 = \eta(w^* e^{- B (P - q)})`, *or 1 for an exact failure, and* :math:`\zeta = e^{B (q - P - g / 2)} (1 - e^{- B (q - p)})`; *and (b), if* :math:`g < \infty`, *one of these two holds, T being the largest of P and all finite q and r:*

.. math::

    \sum_{r = \infty , \, \text{exact}} n + \eta(\omega) \sum_{r = \infty, \, q \le P , \, \text{not exact}} n \; > \; \omega \sum_{p > l} n , \qquad \text{or} \qquad \omega \sum_{p > l} n \, e^{- B (P - p)} \left( T - p + \tfrac1B \right) +
    \sum_{q \le r < \infty} n \, \rho(\eta_1) \; < \; 0 ,

*with* :math:`\eta_1 = \eta(\omega)` *for* :math:`q \le P` *and 0 for* :math:`q > P`. *Then the two slopes of the log-likelihood are zero together at no point with* :math:`b \ge B`. *And there is such a* :math:`B`.

*Proof.* Let :math:`b \ge B` and both slopes be zero at :math:`(b, k)`. Put :math:`w = \Lambda(P)`. By :math:`\ell_c = 0` and (iv) :math:`\sum n z_0 \le N`. The rows with :math:`p = P > l` have :math:`z_0 = w (1 - e^{- b (P - l)})`. So :math:`w \le w^*`.

*The case* :math:`w \ge e^{- b g / 2}`, *or* :math:`g = \infty`. Take :math:`\tau = P`. By (iii) the terms with :math:`z_0` add at most :math:`\sum n \Lambda(p) (P - p + \frac1b)`, and :math:`\Lambda(p) = w e^{- b (P - p)}`. Take the others row by row, for rows known to have failed.

- :math:`P < q < \infty`: :math:`\eta(z_1) (m_1 - P) \le \eta(z_1) (q - P)`, and :math:`z_1 = w e^{b (q - P)} (1 - e^{- b (q - p)}) \ge \zeta`. Use (i). Its window, if it ends, ends at :math:`r > P`, and :math:`m_2 \ge r - \frac1b > P`: that term is below 0.
- :math:`q \le P < r`: the window adds at most 0 in the same way. :math:`\eta(z_1)(m_1 - P) \le - \eta(z_1) (P - q)`, and :math:`z_1 \le \Lambda(q) \le w^* e^{- b (P - q)}`. An exact failure adds :math:`- (P - p)`.
- :math:`q \le r \le P`: :math:`\eta(z_1) (m_1 - P) - \eta(z_2) (m_2 - P) = \eta(z_1) (m_1 - m_2) - (\eta(z_1) - \eta(z_2)) (P - m_2) \le \eta(z_1) (m_1 - m_2)`, as :math:`m_2 \le P`. For :math:`q < r`, :math:`m_1 - m_2 \le q - r + \frac1b`, and for :math:`q = r` it is at most :math:`d / (e^{b d} - 1)`
  with :math:`d = q - p`, both by (ii). An exact failure has :math:`- (P - p) + \eta(z_2) (P - m_2) \le - (P - p) + P - r + \frac1b`. That is :math:`\rho` with :math:`b` for :math:`B`.

A unit still running with :math:`r = \infty` has only its :math:`z_0`; in a window that ends it is a row with :math:`q = r`. So :math:`F_P` is at most the left side of (a), with :math:`b` in the place of :math:`B` (and in :math:`w^*`). Each term of that does not rise in :math:`b`: :math:`x e^{- b x}`, :math:`1 / b`, :math:`d / (e^{b d} - 1)` and :math:`w^*` fall, :math:`\zeta` and
:math:`\eta_0` rise, and :math:`\rho` falls through its first two cases. So :math:`F_P < 0`.

*The case* :math:`w < e^{- b g / 2}`. Then :math:`w < \omega`. Every :math:`z_0 \le \Lambda(p) \le w`. A range with :math:`q \le P` has :math:`z_1 \le w`. If the first inequality of (b) holds, :math:`\ell_c > 0` by (iv): an exact failure in a window without an end adds :math:`n`, a range there with :math:`q \le P` at least :math:`n \eta(\omega)`. If the
second does, take :math:`\tau = T`. The terms with :math:`z_0` are as before, with :math:`T - p`. In a window without an end a row known to have failed adds at most 0, as :math:`m_1 \le q \le T`. In one that ends, with :math:`m_2 \le T`, all is as in the third point above with :math:`T` for :math:`P`, for an exact failure
:math:`- (T - p) + \eta(z_2) (T - m_2) \le p - r + \frac1b`. So :math:`F_T < 0`. The terms do not rise in :math:`b`, as before.

*There is such a B.* As :math:`B \to \infty`, :math:`w^*` tends to a number and :math:`\omega \to 0`. In (a) all terms above 0 tend to 0 (:math:`\zeta \to \infty` as :math:`q - P \ge g`), and :math:`\eta_0 \to 1` for :math:`q < P`. The row with :math:`q < P`, :math:`q < r` adds in the end no more than :math:`- n (P - q)` or
:math:`- n (r - q)`, up to a term that goes to 0. In (b), if that row has :math:`r = \infty`, the left side of the first inequality is at least near :math:`n` and the right side goes to 0. If it has :math:`r < \infty`, the second sum tends to at most :math:`- n (r - q)`. :math:`\blacksquare`

The hypothesis is that *no one age explains every row*. If one does, the likelihood tends to a limit as :math:`b \to \infty` at a fixed :math:`\Lambda` there, and its slope to 0: no end is shown for such rows.

**Theorem 17.** *(Small* :math:`b`.) *Let some row have* :math:`l = - \infty` *and* :math:`p > - \infty`; *call these* :math:`R`. *Let* :math:`B |y| \le \frac12` *for every finite end y in the data, and with* :math:`x^+ = \max(x, 0)`, :math:`x^- = \max(-x, 0)` *put*

.. math:: u^* = \frac{N}{\sum_R n \, e^{- B p^-}} .

*Give each row the sum of those of these numbers whose description it meets (it can meet more than one): (1) for a row of R,* :math:`u^* e^{B p^+} B |p|` *for having run to p, and for a row with* :math:`- \infty < l < p`, :math:`u^* B (p - l) e^{B p^+} (1 + B |p|)`; *(2) for* :math:`l = - \infty` *and* :math:`r < \infty`, :math:`B |r|`; *(3) for* :math:`p = - \infty` *and* :math:`q < \infty`, :math:`B |q|`;
*(4) for a row known to have failed in a window with* :math:`l` *and* :math:`r` *finite,* :math:`B (r - l)`; *(5) for a row with* :math:`p > - \infty` *known to have failed that is not of the kind (4), exact:* :math:`- (1 - B |p|)`, *and not exact:*

.. math:: - \left( 1 - \tfrac12 z \right) \left( 1 - B \max(|p|, |q|) \right) , \qquad z = u^* B (q - p) \, e^{B q^+} < 2 .

*If the sum over all rows of* :math:`n` *times these numbers is below 0, the two slopes are zero together at no point with* :math:`0 < b \le B`. *There is such a B if and only if some row is of the kind (5).*

*Proof.* Let both be zero at :math:`(b, k)`, :math:`b \le B`, and put :math:`u = k / b = \Lambda(0)`. By :math:`\ell_c = 0` and (iv) :math:`\sum_R n \Lambda(p) \le N`, and :math:`\Lambda(p) = u e^{b p} \ge u e^{- B p^-}`. So :math:`u \le u^*`. The slope in :math:`\log b` with :math:`u` held is :math:`G = b \, \ell_b + \ell_c = 0`. In it each :math:`z_J` has the slope of its log
:math:`s_J = 1 + b \, m_J`; for a stretch from :math:`- \infty` to :math:`e` that is :math:`b e` by (ii). An exact failure adds :math:`1 + b p`. It is shown that each row adds at least minus its number.

(1) For :math:`R`, :math:`- z_0 s_0 = - \Lambda(p) \, b p`. For :math:`l > - \infty`, :math:`z_0 = u (e^{b p} - e^{b l}) \le u b (p - l) e^{b p^+}` and :math:`0 \le s_0 \le 1 + b p^+`. (2) and (3): :math:`0 \le \eta \le 1`, and :math:`s = b r` or :math:`b q`. (5) There is no window with two ends here, and that of a row with :math:`l = - \infty` is in (2). The exact failure is
clear. For a range :math:`z_1 \le u b (q - p) e^{b q^+} \le z`, (i), and :math:`s_1 \ge 1 - b \max(|p|, |q|) > 0`. (4) With :math:`s_1 \ge 0` and :math:`\eta(z_1) \ge \eta(z_2)`, :math:`\eta(z_1) s_1 - \eta(z_2) s_2 \ge \eta(z_2) (s_1 - s_2) \ge - b (r - l)`, as both means are in the window; and :math:`1 + b p - \eta(z_2) s_2
\ge b (p - m_2)` for an exact failure.

The numbers do not fall as :math:`B` grows, so :math:`G > 0` at every :math:`b \le B`. As :math:`B \to 0` those of (1) to (4) go to 0 and those of (5) to :math:`-1`. :math:`\blacksquare`

*Where every window starts somewhere* (:math:`l > - \infty` in every row) all is smooth at :math:`b = 0`, and the count begins there. *Not covered* are rows of which none is of :math:`R` though some have :math:`l = - \infty`, and those without a row of the kind (5): units looked at once, say, and others known only within windows with two ends. There the likelihood has
a limit as :math:`b \to 0`, and the sign of its slope is a question of the next order in :math:`b`.

**Theorem 18.** *(A strip.) Let* :math:`[b_1, b_2]` *be a strip,* :math:`m` *in it,* :math:`c(b) = c_0 + \varphi (b - m)` *any line for* :math:`\log k`, *and* :math:`x = k / e^{c(b)}`.

*(a) Let* :math:`|\ell_c| \le s` *on the line, and* :math:`- \ell_{xx} \ge \mu > 0` *for* :math:`|x - 1| \le f`, *all over the strip, with* :math:`f < 1` *and* :math:`\delta = s / \mu \le f`. *Then at each b of the strip there is a best k, with* :math:`|x - 1| \le \delta`.

*(b) Let* :math:`D = \ell_b + \varphi \, \ell_c`, *and let the ranges Q and C hold the second derivative of* :math:`\ell` *along the line's direction* :math:`(1, \varphi)` *and the derivative of D in c, at all b of the strip and all x with* :math:`|x - 1| \le \delta`. *Then the slope of the curve is, all over the strip, in*

.. math:: D(m, c_0) + [b_1 - m, b_2 - m] \; Q + \left[ - \tfrac{\delta}{1 - \delta} , \; \delta \right] C ,

*and the slope of that in* :math:`Q + \left[ 0, \; \max C^2 / ((1 - \delta)^2 \mu) \right]`.

*(c) Let* :math:`[b_0, B]` *be cut into strips, each of one of these kinds: (1) no point of it has both slopes zero; (2) the first range of (b) does not hold 0; (3) the second does not, and the first, for the strip that is its one end alone, does not at either end. Let there be no point with both slopes zero for* :math:`0 < b < b_0` *or* :math:`b > B`. *Then the
likelihood has exactly as many peaks as there are strips of the third kind with a slope above 0 at the left end and below 0 at the right.*

*(d) Let every row known to have failed have a window that ends. A strip is of the kind (1) if all over it*

.. math:: \sigma = \sum n \left( \tfrac12 E_2 - \tfrac12 E_1 - E_0 \right) < 0 , \qquad E_J = \int_J e^{b y} dy , \; E_1 = 0 \text{ for an exact failure, and } E_1 = E_2 = 0 \text{ for a unit with } r = \infty ,

*or if for some* :math:`K > 0`, *which may be a multiple of* :math:`e^{- \varphi b}`, *all over it* :math:`\ell_c < 0` *at* :math:`k = K`, *and* :math:`F_\tau \ne 0`, *for some one* :math:`\tau`, *for all k with* :math:`0 < k \le K`.

*Proof.* (a) At a given :math:`b`, :math:`\ell` is concave in :math:`x` (Theorem 2), with the slope :math:`\ell_c` at :math:`x = 1`. Going up the slope by :math:`t \le f`, it has fallen by :math:`\mu t` at least. So it changes its sign within :math:`s / \mu`, and as :math:`f < 1` that is at a :math:`k > 0`.

(b) At the best :math:`k`, :math:`\ell_c = 0`, so the slope of the curve, :math:`\ell_b` there (Theorem 1), is :math:`D`. From :math:`(m, c_0)` go along the line to :math:`b`: :math:`D` changes by the second derivative along it. Then go in :math:`c` to the best: by :math:`\log x`, which is between :math:`\log (1 - \delta) \ge - \delta / (1 - \delta)` and :math:`\log(1 + \delta) \le
\delta`. All the points passed have :math:`|x - 1| \le \delta`. The second derivative of the curve is :math:`\ell_{bb} - \ell_{bc}^2 / \ell_{cc}` (Theorem 1), which is the same in the coordinates :math:`(b, c - \varphi b)`: :math:`Q - C^2 / \ell_{cc}`. At the best :math:`k`, where :math:`\ell_x = 0`, :math:`\ell_{cc} = x^2 \ell_{xx} \le - (1 - \delta)^2 \mu`.

(c) A peak of the likelihood, which is smooth, has both slopes zero. So it is in a strip of the third kind. There every :math:`b` has a best :math:`k`, by (a), and the points with both slopes zero are those of the curve's slope (Theorem 1). It is strictly monotone, and not 0 at the ends: one zero if the signs differ, and none if not. A zero at which it falls is a peak and one at
which it rises is none (Theorem 1 (b)). Two strips share no zero, as none is at an end.

(d) By Theorem 2 :math:`\ell` is concave in :math:`k > 0`. There are as many rows with a :math:`\log z_1` or a :math:`\log k` as with a :math:`\log z_2`, so :math:`\ell` is smooth in :math:`k` down to 0, with the slope :math:`\sigma` there: :math:`\log(1 - e^{- k E}) = \log k + \log E - \frac12 k E + \ldots`. If :math:`\sigma < 0` the slope in :math:`k` is below 0 at every
:math:`k > 0`. In the other case it is below 0 from :math:`K` on, by concavity, and up to :math:`K` it is :math:`F_\tau` that is not 0. :math:`\blacksquare`

*How the steps are checked.* The ranges are those of the ceiling (Theorems 10a and 10b), with outward rounding: :math:`Q` and :math:`C` are its :math:`D'` and :math:`S'`, and :math:`\mu` its :math:`\mu`, over the :math:`k` between as well. A strip of no kind is cut in two. The cutting can go on without end: where the slope of the curve and the slope of that are both 0 somewhere, where the best :math:`k` at a peak is
next to 0 (then (a) does not reach it, and (d) cannot hold), or where a zero lies on a cut. It stops at a limit of the work, and the answer is *not known*, never another number. The sums of Theorems 16 and 17 are worked out in plain numbers, and called below 0 only by :math:`10^{-9}` of the size of all their terms.

*The data of Theorem 7 have exactly three peaks,* and those on their strips: the shape at them is 0.90575, 0.12885 and 4.5777. **That rests on a computation** (``surpyval/univariate/parametric/fitters/_curve_count.py``), of some 0.2 s.

**Theorem 19.** *(One parameter.) For an Exponential let* :math:`u = x`, *and for a Rayleigh* :math:`u = x^2`, *so that the cumulative hazard is* :math:`\theta u`. *On any rows in any windows that say something, the likelihood has one peak at most. It has one, and that is the best answer, if and only
if both of these hold:*

1. *some row has* :math:`p > l`;
2. *a unit known to have failed has* :math:`r = \infty`, *or*

   .. math:: \sum_{r < \infty} n \left( \frac{l + r}{2} - \frac{p + q}{2} \right) - \sum_{r = \infty} n \, (p - l) > 0 ,

*all ends being values of* :math:`u`.

*Proof.* The law of :math:`T = -u` is as in Theorem 2 (b), with :math:`\eta = \theta` and no other parameter. So the log-likelihood is strictly concave in :math:`\theta`, or linear and not level. Then it has one highest point if its slope is above 0 as :math:`\theta \to 0` and below 0 as :math:`\theta \to \infty`, and none if
not. The two limits of the slope are worked out after Theorem 3: :math:`- \sum n (p - l)` as :math:`\theta \to \infty`, and as :math:`\theta \to 0` infinity where a unit is known to have failed in a window without an end, and else the sum above. :math:`\blacksquare`

What a list of pieces has to hold
---------------------------------

A walk leaves a list that can be checked without the search. For the hazard :math:`\theta e^{b y}` (Theorem 10):

1. the rows; the value :math:`v` to beat; and :math:`b_0 < b_1`;
2. for each end what its theorem asks for:

   - *Theorem 11 (a), the shapes in* :math:`(0, b_0]`: fractions :math:`\varphi` and :math:`f`, and the inequalities of item 4 on this piece, with :math:`\varphi_1 = 0`, a bound of :math:`\ell` itself in the place of :math:`W`, and :math:`\theta` or
     :math:`\theta b`, whichever the theorem names, as the rate that is held;
   - *Theorem 11 (b), and Theorem 12:* the place :math:`\tau`, or :math:`B`, and one or two rates; the bound there is one concave function of the rate, or of :math:`\Lambda` in Theorem 12 (*not* always of its log), and the tangent at the one, or the two tangents where they cross, are below :math:`v`;
   - *Theorem 11 (c):* the rows :math:`E` and :math:`F`, the three conditions at :math:`B = b_1`, and the two closed bounds below :math:`v`;

3. numbers :math:`b_0 = u_0 < u_1 < \ldots < u_n = b_1`, all fractions;
4. for each piece fractions :math:`m, \varphi_0, \varphi_1, f`, and the four inequalities: :math:`W + \max(S^+ (e^f - 1), S^- \kappa) < v`, the bounds :math:`W` and :math:`S^\pm`, and the sign of :math:`\ell_\varphi` at :math:`\varphi(b) + f`, and at :math:`\varphi(b) - f` if :math:`\kappa < 1`.

Then: *every shape is in an end or in a piece, so no member is at* :math:`v` *or above it.* Nothing on the way to the list needs to be believed. :math:`z_J` *need not be monotone over a piece*, so its values at the two ends do not bound it. For a stretch of the length :math:`w` that ends at :math:`q`

.. math:: \log z_J = (\varphi + b q) + \log w + \log \frac{1 - e^{-b w}}{b w} , \qquad \text{or } (\varphi + b q) - \log b \text{ from the start} .

On the line the first term is linear in :math:`b`, and the last falls. So each is between its values at the ends of the piece, and the sum of the least and the sum of the largest bound :math:`\log z_J`. :math:`\eta(z)`, :math:`\psi(z)` and :math:`\log(1 - e^{-z})` are monotone in :math:`z`, and the mean of :math:`y` in a
stretch rises with :math:`b`; so their ranges follow from ends, and those of products from corners. What is left are inequalities between finitely many numbers made from fractions with :math:`+, -, \times, /`, :math:`\exp` and :math:`\log`.

What is open
------------

- *A Gompertz with units found failed, intervals or running units in a window that ends.* Theorems 1, 2, 16 and 18 hold for it, with :math:`b` of any sign in the last. An end on the side of :math:`b < 0` is **not
  proven**, as it is not for a Weibull on the rows that Theorem 17 leaves out, or on rows that one age explains.
- *The Normal, the LogNormal and the Gamma.* Theorems 1 and 2 hold, and steps can be checked in the same way with Theorem 1 (c). What is missing is the like of Theorem 4 (b): a proven end on each
  side beyond which the curve has no zero.
- Whether a Weibull can have two peaks on failures with one right truncation, or on failures through any windows: **not known**.
- A useful upper limit for a given number of rows.
- A limited share, or a share of units that failed at 0: not looked at.
- The Logistic and the LogLogistic with several ages of entry or shut windows. With the spread held it fails (Theorem 3); with
  the place held it is not known.
- The Gamma with a shape below 1 held, and the Beta with one below 1 held, for rows that are not exact, in windows. For the Gamma
  the rate can be held in its place.
- Models with three parameters or more, and with covariates. There the ridge is over more than one number.
