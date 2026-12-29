:orphan:

One Curve for a Weibull Regression
==================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 3, 5a and 7. In Lean with limits: Theorem
1 (left out: (c)); Corollary 1 (for ``WeibullPH``). Everything else is worked out here,
and Lean has not checked it, also where this page calls it proven. :doc:`/What Is
Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* A Weibull regression has a shape, a rate and one coefficient for each covariate. Hold the shape. If the likelihood then has one best set
of all the others, every peak of the whole likelihood lies on one curve, with the shape running along it, however many covariates there are. The hills can then be
looked for along a line, and counted. This page says for which data that is so.

- **No right truncation** (late entry is allowed, and failures, running units, units found failed and intervals): one curve for any covariates, or no best answer at any shape (Theorem 2).
- **Right truncation:** a row whose range is, on the scale :math:`t^\beta`, not in the earlier half of its window does no harm. That is exact for the
  row (Theorem 3). If every row is so at some shape, there is a shape, worked out from the ages alone, up to which there is one curve for any covariates (Corollaries 1 and 1a). Rows with the same covariates can
  make up for each other (Theorem 4). Without that, two best answers at one shape are possible with three failures (Theorem 5), also with
  the shape free: then no one curve in the shape has all the best answers (Theorem 5a).
- **Covariates that name groups**, each with a rate of its own: always one curve, any rows, any windows; it is the sum of the groups' curves (Theorem 6).
- **A LogNormal or a Normal** regression has none of these exceptions: one curve in the spread for any rows, any windows and any covariates, or no best answer at any spread (Theorem 7). What the
  curve tends to at its two ends is known in most cases (Theorems 7a and 7b).
- **More groups than coefficients:** with right truncation, and without the inequality of Theorem 4, one curve is no longer certain, already with one group more. The sum of the groups' curves is then a ceiling (Theorem 6a).
- **Other baselines in proportional hazards** (LogLogistic, LogNormal): Theorems 2, 3, 4 and 6 carry over with *both* numbers of the baseline held, so the peaks lie on a surface over those two. With the
  shape alone held it is false, with failures alone and no windows (Theorems 9 and 10).

*The rule for right truncation, by eye.* A unit failed at 10, was watched from the start, and is in the data only because it failed before some age. It does no harm up to this shape:

.. list-table::
   :header-rows: 1

   * - in the data because it failed before
     - 11
     - 15
     - 20
     - 40
   * - no harm up to the shape
     - 7.27
     - 1.71
     - 1
     - 0.50

The number is :math:`\log 2 / \log(r / a)`. At the shape 1 it says: the unit failed in the later half of its window. So an end of the window just after the failure is harmless, and one far beyond it is what can do harm.
Beyond the shape in the table two best answers are possible, not certain.

*Already known,* from ``truncated_regressions``: with failures and running units and late entry alone, and without windows, there is one peak at most over everything (its Theorem
10 (a) and (c)). The curve has one hump then. What is new is about the other rows.

Pages are named by their files in ``docs/proofs``; *the counting page* is ``counting_peaks``.

The model
---------

The cumulative hazard of unit :math:`i` at age :math:`t` is :math:`e^{s_i} t^\beta`, :math:`s_i = x_i' k`, where :math:`x_i` is its covariates with a 1 in front and :math:`k = (\log
\lambda, \gamma)` has :math:`m = p + 1` numbers. Proportional hazards has these parameters as they are. An accelerated failure time model and an accelerated life model whose log life is a sum of terms
have others, but at each :math:`\beta` theirs are one to one with :math:`k`, by a map that is continuous both ways and in :math:`\beta` as well. So the peaks are the same. A Gumbel is the same
on :math:`e^{y}` for an age :math:`y`.

A row has the range :math:`[a, b]` in the window :math:`[l, r]`, :math:`0 \le l \le a \le b \le r \le \infty`, or it is an exact failure, :math:`a = b > l`. A row whose range is its window says
nothing and is left out. The window *ends* if :math:`r < \infty`. A row *starts inside* if :math:`a > l`, and *ends inside* if :math:`b < r`. The covariates have full rank: no :math:`\kappa \ne 0` has
:math:`x_i' \kappa = 0` for every row. Row :math:`i` has the weight :math:`n_i > 0`. The likelihood is the rows' own: no penalty, no parameter held, no limit or link of the user's own.

Write :math:`\theta = e^s`, and at a held :math:`\beta`

.. math::

    A = a^\beta - l^\beta , \qquad B = b^\beta - a^\beta , \qquad C = r^\beta - l^\beta .

But for numbers that do not depend on :math:`s`, a row adds

.. math::

    \rho(s) = [\, s \,] - \theta A + [\, g(\theta B) \,] - [\, g(\theta C) \,] , \qquad g(w) = \log(1 - e^{-w}) ,

the first for an exact failure, the second for a range with :math:`a < b < \infty`, the third if the window ends.

One curve, with several numbers free
------------------------------------

**Theorem 1.** *Let* :math:`I` *be an interval,* :math:`J \subseteq \mathbb R^m` *open and convex, and* :math:`\ell` *continuous on* :math:`I \times J`, *with* :math:`\ell(\beta, \cdot)` *strictly concave for
each* :math:`\beta`. *Let* :math:`R` *be the set of the* :math:`\beta` *at which it has a highest point,* :math:`k(\beta)`, *and* :math:`\ell^*(\beta) = \ell(\beta, k(\beta))`.

*(a)* :math:`R` *is open in* :math:`I`, *and* :math:`k(\beta)` *and* :math:`\ell^*` *are continuous on it. (b)* :math:`(\beta, k)` *is a peak of* :math:`\ell` *if and only if* :math:`\beta \in R`,
:math:`k = k(\beta)` *and* :math:`\beta` *is a peak of* :math:`\ell^*`. *The same for tops. (c) If* :math:`\ell` *has two continuous derivatives and* :math:`\ell_{kk}` *is negative definite, then on* :math:`R`

.. math::

    \ell^{*\prime} = \ell_\beta , \qquad \ell^{*\prime\prime} = \ell_{\beta\beta} - \ell_{\beta k} \, \ell_{kk}^{-1} \, \ell_{k \beta} ,

*and the points at which the slope of* :math:`\ell` *is zero are one to one with the zeros of* :math:`\ell^{*\prime}`. *(d) If* :math:`\ell` *is also analytic, so are* :math:`k(\beta)` *and* :math:`\ell^*` *on* :math:`R`.
*On a stretch of* :math:`R` *on which* :math:`\ell^*` *is not level, every top is then a peak.*

*Proof.* (a) Let :math:`\beta_0 \in R`, and let the closed ball of radius :math:`\epsilon` around :math:`k_0 = k(\beta_0)` lie in :math:`J`. On its surface, which is closed and bounded, :math:`\ell(\beta_0, \cdot)` is at most
:math:`\ell(\beta_0, k_0) - 2 \delta` for some :math:`\delta > 0`. By continuity, on this closed and bounded set, :math:`\ell(\beta, \cdot) < \ell(\beta, k_0) - \delta` on the surface for all :math:`\beta` near
:math:`\beta_0`. A concave function that is lower on the whole surface than at the middle is lower at every point outside too: on the segment from the middle to such a point it is no lower at the surface than the lesser of
the ends. So its highest value is that on the ball. It is reached, and by strictness at one point, inside. So :math:`\beta \in R` and :math:`|k(\beta) - k_0| < \epsilon`. Then :math:`\ell^*` is continuous as well.

(b) Let :math:`(\beta, k)` be a top. Then :math:`k` is a top of the strictly concave :math:`\ell(\beta, \cdot)`, so its one highest point. The rest is the proof of Theorem 1 (b) of the counting page word for word, with (a) for its (a).

(c) :math:`\ell_k(\beta, k(\beta)) = 0`, and :math:`\ell_{kk}` can be inverted, so :math:`k(\beta)` has the continuous derivative :math:`-\ell_{kk}^{-1} \ell_{k\beta}`. Then :math:`\ell^{*\prime} = \ell_\beta + \ell_k' k' =
\ell_\beta`, and once more for the second. Where :math:`\ell_k = 0` the point is the highest at its :math:`\beta`, by concavity.

(d) The theorem on implicit functions, for analytic functions. The zeros of the slope of an analytic function that is not level are isolated, so next to a top it rises strictly before and falls strictly after. :math:`\blacksquare`

In all that follows, but for the baseline of Theorem 9, (c) and (d) can be used at each :math:`\beta > 0` (or :math:`\sigma > 0`): the likelihoods are analytic in all their numbers, and each proof of strict concavity shows that :math:`\ell_{kk}` is negative definite. (a) and (b) use nothing about :math:`I` but that it is a set in
some :math:`\mathbb R^q`. So they hold as well with several numbers held.

(As on the counting page, a count of peaks does not say that the highest is the best answer: the curve can be higher at an end.)

Rows without the end of a window
--------------------------------

Let :math:`f(w) = w / (e^w - 1)`, :math:`f(0) = 1`, and

.. math::

    G(w) = f(w) \left( w + f(w) - 1 \right) = \frac{w \, (w - 1 + e^{-w})}{2 (\cosh w - 1)} , \qquad G(0) = 0 .

In :math:`s = \log \theta` the slope of :math:`g(\theta B)` is :math:`f(\theta B)`, and the second derivative is :math:`w f'(w) = -G(w)` at :math:`w = \theta B`. So

.. math:: \rho''(s) = - \theta A - G(\theta B) + G(\theta C) , \qquad (1)

with the second term for a range with :math:`b < \infty` (it is 0 for an exact failure) and the third for a window that ends.

**Lemma 1.** *For* :math:`w > 0`: :math:`0 < G(w) < w / 2` *and* :math:`G'(w) < 1/2`.

*Proof.* :math:`w - 1 + e^{-w} > 0`. The second inequality is :math:`w - 1 + e^{-w} < \cosh w - 1`, that is :math:`w < \sinh w`. For the third, :math:`e^w f = f + w`, so with
:math:`q(w) = \frac{w / 2}{\sinh(w / 2)}`, :math:`q^2 = \frac{w^2 e^w}{(e^w - 1)^2} = f \cdot e^w f = f (f + w)`, and :math:`G = f w + f^2 - f = q^2 - f`. As :math:`w f' = -G`,

.. math:: G'(w) = (q^2)'(w) + \frac{G(w)}{w} < 0 + \frac12 ,

since :math:`\sinh(u) / u` rises, so :math:`q` falls. :math:`\blacksquare`

**Theorem 2.** *Let no window end. (a) At each* :math:`\beta > 0` *the log-likelihood is strictly concave in* :math:`k`. *(b) It has a highest point there if and only if no*
:math:`\kappa \ne 0` *has* :math:`x_i' \kappa \le 0` *for each row that starts inside and* :math:`x_i' \kappa \ge 0` *for each that ends inside. This does not depend on* :math:`\beta`. *So either there is a best*
:math:`k(\beta)` *at every shape, and every peak lies on the one curve* :math:`(\beta, k(\beta))`, :math:`0 < \beta < \infty`; *or there is one at none, and the likelihood has no top at all.*

*Proof.* (a) By (1) and Lemma 1 :math:`\rho'' < 0` for every row: it starts inside, :math:`A > 0`, or it ends inside and :math:`B > 0`. The second derivative of the sum along :math:`\kappa` is :math:`\sum n_i (x_i' \kappa)^2 \rho_i''(s_i)`,
which is 0 only if :math:`x_i' \kappa = 0` for each row.

(b) A strictly concave function on :math:`\mathbb R^m` has a highest point if and only if its slope at infinity is below 0 along every direction. (If it is, the points as good as a given one are a closed and bounded set. If not, it does not fall along some
line, and by strictness rises along all of it, from every point.) As :math:`s \to \infty` the slope of :math:`\rho` tends to :math:`-\infty` if :math:`A > 0`, and to 0 if :math:`A = 0`, as :math:`f \to 0`. As :math:`s \to -\infty` it tends to 1 if the
row is an exact failure or a range with :math:`b < \infty`, as :math:`f(0) = 1`, and to 0 if not. So along :math:`\kappa` a row that starts inside has the slope :math:`-\infty` at infinity if :math:`x_i' \kappa > 0`, and one that ends inside
has :math:`x_i' \kappa` if that is below 0. In all other cases it is 0. The sum is 0 if and only if neither happens for any row. Then the likelihood rises strictly along :math:`\kappa` from every point, at every :math:`\beta`, and no point is a top.
The rest is Theorem 1. :math:`\blacksquare`

The condition is that of Theorem 6 (b) of ``truncated_regressions``: there is no separation by the covariates.

*How many humps* the curve has is not said. With units found failed or intervals and late entry it can have two already without a covariate (``truncated``, Theorem 9a).

**The ends of the curve.** Let :math:`v` be the log of an age, :math:`d_i = v_{a_i} - v_{l_i}` for the rows that start inside (:math:`\infty` for one watched from the start), and :math:`d` the least of them. A *rule* gives unit :math:`i` the log age
:math:`x_i' c`. It *misses* a row by :math:`\delta` if the row starts inside at :math:`v_a \ge x_i' c + \delta` or ends inside at :math:`v_b \le x_i' c - \delta`. If it misses none by any :math:`\delta > 0`, it *explains* every row.

**Lemma 2.** *With the density taken in the log of the age, an exact failure adds at most* :math:`n_i [ \log \beta - 1 - \log(1 - e^{-\beta d_i}) ]` *whatever* :math:`k` *is, and any other row at most 0. If the rule* :math:`-k / \beta` *misses a row by*
:math:`\delta > 0`, *it adds at most* :math:`n_i` *times the largest of*

.. math::

    \log^+ \beta - \beta \delta , \qquad \log^+ \beta + \beta \delta - e^{\beta \delta} (1 - e^{-\beta d_i}) ,

*the second only once* :math:`e^{\beta \delta} (1 - e^{-\beta d_i}) \ge 1`.

*Proof.* Let :math:`z_v = s_i + \beta v`, so that the cumulative hazard is :math:`e^{z_v}` and the rule's time is where :math:`z = 0`. An exact failure adds :math:`\log \beta + z - e^z (1 - e^{-\beta d_i})` at :math:`v_a`; the highest value over :math:`z` is the
first bound. A row that starts inside and is missed has :math:`z \ge \beta \delta` at :math:`v_a`. The hazard that it ran through is :math:`e^z (1 - e^{-\beta d_i})`; for an exact failure the expression falls in :math:`z` from where :math:`e^z(1 - e^{-\beta d_i}) = 1` on, and any
other row adds at most minus that hazard. A row that ends inside and is missed has :math:`z \le -\beta \delta` at :math:`v_b`. An exact failure adds at most :math:`\log \beta + z`, another a log of a chance of at most :math:`e^z`. :math:`\blacksquare`

**Theorem 2a.** *Let no window end, and let there be a curve. (a) If no rule explains every row, there is a* :math:`\delta > 0` *by which each rule misses some row, and* :math:`\ell^*(\beta) \to -\infty` *as* :math:`\beta \to \infty`, *by Lemma 2 with numbers known. (b) If some unit
watched from the start failed at a known age or between two,* :math:`\ell^*(\beta) \to -\infty` *as* :math:`\beta \to 0`. *(c) So with (a) and (b) there is a best answer. (d) If all units entered late, the curve goes on to* :math:`\beta = 0`: *there* :math:`\ell^*` *tends to the
likelihood of the best law whose hazard is constant in the log of the age. With (a) there is then a best answer if and only if* :math:`\ell^*(\beta)` *is at least that for some* :math:`\beta > 0`.

*Proof.* (a) The most by which a rule misses a row, taken as below 0 where it misses none, is the largest of finitely many linear functions of :math:`c`. As it is bounded from below by 0 it has a least value (linear programming), and that is above 0. Each
:math:`k` has a rule :math:`-k / \beta`, so for each some row is under the second part of Lemma 2, which falls like :math:`-\beta \delta`, while the others add at most :math:`\sum n_i \log^+ [\beta / (1 - e^{-\beta d})]`. (b) That unit adds at most :math:`n (\log \beta - 1)` if it failed at a known
age. If between :math:`a` and :math:`b`, its chance is :math:`e^{-\theta a^\beta} - e^{-\theta b^\beta} \le (b^\beta - a^\beta) \, \theta e^{-\theta a^\beta} \le ((b / a)^\beta - 1) / e \to 0`. The first bound of Lemma 2 tends to :math:`-1 - \log d_i` for a failure that entered late,
so no row grows. (c) :math:`\ell^*` is continuous. (d) Put :math:`\mu_i = s_i + \log \beta`, again a one-to-one change of :math:`k` at each :math:`\beta`. The hazard between two log ages is :math:`\int e^{\mu + \beta v} dv`, which is continuous down to :math:`\beta = 0`, and there
the likelihood is concave by the same proof, with :math:`v_a - v_l`, :math:`v_b - v_a` for :math:`A, B`, and has a highest point under the same condition. So Theorem 1 holds on :math:`I = [0, \infty)`. If :math:`\ell^*(\beta) \ge \ell^*(0)` for some
:math:`\beta > 0`, the highest value over :math:`[0, \infty)` is reached at one above 0. If not, every member is below a value that the likelihood comes near to. :math:`\blacksquare`

*Not worked out:* the end at :math:`\beta = 0` where some units were watched from the start, but none of them as in (b).

Rows in windows that end
------------------------

**Theorem 3.** (*the middle rule*) *At a held* :math:`\beta` *a row in a window that ends is concave in* :math:`s` *if and only if*

.. math:: a^\beta + b^\beta \ge l^\beta + r^\beta , \qquad (2)

*that is, if the middle of its range is not before the middle of its window, on the scale* :math:`t^\beta`. *(An exact failure is its own middle.) It is then strictly concave.*

*Proof.* (2) is :math:`C \le 2 A + B`. By (1) and as :math:`G(w) = w / 2 + O(w^2)`, :math:`\rho'' = \theta (C / 2 - A - B / 2) + O(\theta^2)`: without (2) it is above 0 for a small :math:`\theta`. With (2), :math:`C > B`, since the row is not its window. By Lemma 1
:math:`G(\theta C) - G(\theta B) < \theta (C - B) / 2 \le \theta A`, so :math:`\rho'' < 0`. :math:`\blacksquare`

A unit still running, whose range goes on to the end of its window, always has (2). A unit found failed, whose range starts with its window, never has.

**Corollary 1.** *(a) For each row the shapes with (2) are all, none, or those up to some* :math:`\bar\beta_i`. *For an exact failure at* :math:`a` *watched from the start,* :math:`\bar\beta_i = \log 2 / \log(r / a)`. *(b) Let* :math:`\bar\beta` *be the least of them over the rows whose windows end, taken as 0 if one of these rows has (2) at no shape. For* :math:`0 <`
:math:`\beta \le \bar\beta` *the log-likelihood is strictly concave in* :math:`k`, *for any covariates. It has a highest point there if and only if no* :math:`\kappa \ne 0` *has* :math:`x_i' \kappa \le 0` *for each row that starts inside and* :math:`x_i' \kappa \ge 0` *for each that ends inside a window that does not
end; that does not depend on* :math:`\beta`. *So all peaks with a shape below* :math:`\bar\beta` *lie on one curve.*

*Proof.* (a) Over :math:`\beta`, :math:`A - (C - A - B)` is :math:`\int_l^a t^{\beta - 1} dt - \int_b^r t^{\beta - 1} dt`. Over :math:`a^{\beta}`, the first integral does not rise with :math:`\beta`, as :math:`t \le a` in it, and the second does not fall, as :math:`t \ge b \ge a`. So the difference changes its sign once at
most, from :math:`+` to :math:`-`. For :math:`l = 0` and :math:`a = b` it is 0 where :math:`2 a^\beta = r^\beta`. (b) Theorem 3 and the proof of Theorem 2. In a window that ends the slope as :math:`s \to -\infty` is 0, as :math:`-g(\theta C)` takes off the 1 that the row has; as :math:`s \to \infty` it is :math:`-\infty` if :math:`A > 0`, and 0 if not. Theorem 1 on
:math:`I = (0, \bar\beta]`, whose inner points are open in it. :math:`\blacksquare`

**Corollary 1a.** (*which rows have a shape*) *A row in a window that ends has (2) at some shape if and only if* :math:`l = 0 < a`, *or* :math:`l > 0` *and* :math:`a b > l r`.

*Proof.* By Corollary 1 (a) the shapes with (2) are all those up to some shape, if there are any. So it is asked for :math:`\beta \to 0`. Let :math:`D(\beta) = a^\beta + b^\beta - l^\beta - r^\beta`. If :math:`l = 0 < a`, :math:`D \to 1`. If :math:`l = a = 0`, :math:`D = b^\beta - r^\beta < 0`, as the row is not its window. If :math:`l > 0`,
:math:`D = \beta \log \frac{a b}{l r} + O(\beta^2)`, which settles it unless :math:`a b = l r`. Then with :math:`\log a = m - u`, :math:`\log b = m + u`, :math:`\log l = m - v`, :math:`\log r = m + v`, :math:`0 \le u < v`, and :math:`D = 2 e^{\beta m} (\cosh \beta u - \cosh \beta v) < 0`. :math:`\blacksquare`

So a range that starts with its window, as that of a unit found failed, has (2) at no shape; and an exact failure that entered late can have none: one at 5 that entered at 4, in a window to 10. With one such row in the data :math:`\bar\beta = 0`, and Corollary 1 says nothing.

**Theorem 4.** (*rows with the same covariates*) *At a held* :math:`\beta` *let, for each value of the covariates in the data, the rows with that value have*

.. math::

    \sum_{\text{windows that end}} n_i \left( l_i^\beta + r_i^\beta - a_i^\beta - b_i^\beta \right) \; \le \; 2 \sum_{\text{the others}} n_i \left( a_i^\beta - l_i^\beta \right) . \qquad (3)

*Then the log-likelihood is strictly concave in* :math:`k`, *for any covariates, and has a highest point under the condition of Corollary 1 (b). If the other rows are failures at known ages and running units, (3) is also needed for the sum of the rows with one value to be concave in* :math:`s`.

*Proof.* For a row whose window ends, :math:`\rho'' < \theta (C - B - 2 A) / 2` by Lemma 1, and :math:`C - B - 2 A` is what is summed on the left. For another, :math:`\rho'' \le -\theta A`. So the rows of one value add at most :math:`\theta / 2` times the left side less the right side of (3), and less than that if one of their windows
ends; and if none does, less than 0 by Theorem 2. The other way round (1) gives equality to the first order in :math:`\theta`, as :math:`G(\theta B)` does not come up in the others. :math:`\blacksquare`

So right truncated failures early in their windows do no harm if enough other units with the same covariates were watched for long enough. (3) can be asked at any shape, but Corollary 1 (a) does not hold for it: whether the shapes with (3) are one stretch is not said.

**Theorem 5.** (*two best answers at one shape*) *Three failures and one numeric covariate are enough for a likelihood that at a held shape has two highest points.*

*Proof.* Hold :math:`\beta = 1` (an Exponential). Let :math:`\epsilon = e^{-4}`. Units with the covariate :math:`-1` and :math:`1` failed at :math:`\epsilon`, and are in the data because they failed by 1. One with the covariate 0 failed at 1, without a window. With :math:`u = \log \lambda` and the coefficient :math:`\gamma`,

.. math::

    \ell = u - e^u + \varphi(u + \gamma) + \varphi(u - \gamma) , \qquad \varphi(s) = s - \epsilon e^s - \log(1 - e^{-e^s}) .

It is the same for :math:`\gamma` and :math:`-\gamma`. It has a highest point. For :math:`w = e^s`, :math:`\varphi = \log[w / (1 - e^{-w})] - \epsilon w`, which is bounded from above, by some :math:`M`, and tends to :math:`-\infty` as :math:`s \to \infty`. So the points as good as a given one have :math:`u - e^u` bounded from below, so
:math:`|u|` bounded, and then :math:`|\gamma|`, as the larger of :math:`u \pm \gamma` is bounded.

At :math:`u = 0`, :math:`\gamma = 4`: :math:`\varphi(4) > 4 - 1 = 3` and :math:`\varphi(-4) > 0`, since :math:`w / (1 - e^{-w}) > 1 + w / 2 > e^{\epsilon w}` for :math:`w = e^{-4}`. So :math:`\ell > 2`. At :math:`\gamma = 0`, :math:`\ell = u - e^u + 2 \varphi(u)`. For :math:`u \le 0`,
:math:`\varphi(u) < \log[1 / (1 - e^{-1})] < 0.46`, as :math:`w / (1 - e^{-w})` rises, so :math:`\ell < -1 + 0.92 + \max(u - e^u + 1) = -0.08`. For :math:`u \ge 0`, :math:`\varphi(u) < u + 0.46`, so :math:`\ell < 3 u - e^u + 0.92 \le 3 \log 3 - 3 + 0.92 < 1.3`. So no highest point has :math:`\gamma = 0`, and with :math:`\gamma`
its mirror image :math:`-\gamma` is one as well. :math:`\blacksquare`

**Theorem 5a.** (*with the shape free as well*) *The likelihood of the three failures of Theorem 5, in the shape, the rate and the coefficient, has a highest point, and has two at one shape:* :math:`(\beta, u, \gamma)` *and* :math:`(\beta, u, -\gamma)`, :math:`\gamma \ne 0`. *So with right truncation the best answers need not
lie on one curve* :math:`(\beta, k(\beta))`.

*Proof.* With :math:`q = \epsilon^\beta = e^{-4 \beta}` the log-likelihood is, for the ages :math:`\epsilon, \epsilon, 1`,

.. math::

    \ell = 3 \log \beta - 8 \beta + 8 + u - e^u + \varphi(u + \gamma) + \varphi(u - \gamma) , \qquad \varphi(s) = s - q e^s - \log(1 - e^{-e^s}) .

*It has a highest point.* As :math:`w / (1 - e^{-w}) \le 1 + w`, :math:`\varphi(s) \le \log(1 + e^s) - q e^s`. That is at most :math:`\log 2 + \max(s, 0)`; and at most :math:`- \log q - 1 + q \le 4 \beta`, the highest value of :math:`\log(1 + w) - q w` over :math:`w`. Let :math:`\gamma \ge 0`. The second for :math:`u + \gamma` and the first for :math:`u - \gamma \le u` give

.. math:: \ell \le 3 \log \beta - 4 \beta + 8 + \log 2 + u + \max(u, 0) - e^u .

This tends to :math:`-\infty` as :math:`\beta \to 0`, :math:`\beta \to \infty`, :math:`u \to -\infty` and :math:`u \to \infty`. So the points as good as a given one have :math:`\beta` and :math:`u` in a closed and bounded set, :math:`\beta > 0`. There :math:`q` is bounded from below, so :math:`\varphi(u + \gamma) \to -\infty` as :math:`\gamma \to \infty`, and :math:`\gamma` is bounded as well.

*It does not have* :math:`\gamma = 0`. At :math:`\beta = 3/4`, :math:`u = 0`, :math:`\gamma = 3`, :math:`q e^3 = 1`, so :math:`\varphi(3) > 3 - 1 = 2`. With :math:`w = e^{-3} = q`, :math:`\varphi(-3) = \log[w / (1 - e^{-w})] - w^2 > \log(1 + w / 2) - w^2 > 0`. So there :math:`\ell > 3 \log \frac34 - 6 + 8 - 1 + 2 = 3 + 3 \log \frac34 > 2.13`.

At :math:`\gamma = 0`, with :math:`w = e^u`, :math:`\ell = A(\beta) + h_{1 + 2 q}(w)`, where

.. math:: A(\beta) = 3 \log \beta - 8 \beta + 8 , \qquad h_c(w) = 3 \log w - 2 \log(1 - e^{-w}) - c w .

:math:`A` is concave and highest at :math:`3/8`, with :math:`5 + 3 \log \frac38 < 2.06`. The height of :math:`h_c` falls as :math:`c` grows. In :math:`\log w` its slope is
:math:`3 - 2 f(w) - c w`, which does not rise for :math:`c \ge 1`, as :math:`f' \ge -1 / 2`. So :math:`h_c` is concave in :math:`\log w` and lies below each of its tangents. For :math:`c = 1` those at :math:`w = 2.5` and :math:`w = 2.6`, one rising and one falling, cross below 0.43. For :math:`c = 1.18` those at 2.0 and 2.1 cross below 0.02. For :math:`\beta \ge 0.6`, :math:`A \le A(0.6) < 1.67`, so :math:`\ell < 2.10`. For :math:`\beta < 0.6`, :math:`q > e^{-2.4} > 0.09`, so :math:`\ell < 2.06 + 0.02 = 2.08`. So no highest point has :math:`\gamma = 0`, and with :math:`\gamma` its mirror image
is one as well. No function :math:`k(\beta)` has both. :math:`\blacksquare`

(By computation again, the two are at :math:`\beta = 0.733`, :math:`u = 0.052`, :math:`\gamma = \pm 2.851`, with :math:`\ell = 2.161`; the highest with :math:`\gamma = 0` is 1.758. The matrix of second derivatives has the eigenvalues -22.7, -1.29 and -0.16 there, so they stand alone: both are peaks.)

Here :math:`\bar\beta = \log 2 / 4`, or 0.17, far below these shapes. So for such data the highest over :math:`k` at a held shape is itself a search with several hills, and the peaks need not lie on one curve. What is always left is this: at each :math:`(\beta, \gamma)`
there is one best :math:`\lambda` at most. (With :math:`\gamma` held, :math:`\theta_i = \lambda e^{x_i' \gamma}` is linear in :math:`\lambda`, and each row is concave in it, by Theorem 2 of the counting page.) So the peaks lie on a surface in :math:`1 + p` numbers.

Groups
------

**Theorem 6.** *Let the rows of covariates have* :math:`m = p + 1` *different values,* :math:`J` *groups with* :math:`J = m`. *Let* :math:`\ell_j(\beta, \theta)` *be the log-likelihood of the rows of group* :math:`j` *with the rate* :math:`\theta`. *In any windows and for any rows, every peak lies on the curve on which each group has its own best rate*
:math:`\theta_j(\beta)`; *it is there for the* :math:`\beta` *at which each group has one, an open set* :math:`R = \bigcap R_j`, *and on it*

.. math:: \ell^*(\beta) = \sum_j \ell_j^*(\beta) , \qquad \ell^{*\prime} = \sum_j \ell_j^{*\prime} .

*Proof.* With full rank the :math:`J` different rows :math:`x_j` are linearly independent, so :math:`k` and :math:`(s_1, \ldots, s_J)` are one to one and linear, and :math:`\theta_j = e^{s_j}` can be any numbers above 0. By Theorem 2 (b) of the counting page :math:`\ell_j(\beta, \cdot)` is strictly concave in :math:`\theta`, or, if all of
the group's rows are running units in windows without an end, it falls. In the second case, at any point, the likelihood rises as that :math:`\theta_j` falls: there is no top, and :math:`R_j` is empty. If no group is of that kind the sum is strictly concave in :math:`(\theta_1, \ldots, \theta_J)`, and has a highest point exactly
if each term has. Theorem 1. The slopes add. :math:`\blacksquare`

- Which :math:`\beta` are in :math:`R_j`: the counting page says it after its Theorem 3. With windows that end :math:`R` need not be one stretch. At its ends some group's rate goes to 0.
- For failures and running units in any windows, :math:`\ell_j^{*\prime}` and its derivative are given by that page's Theorem 4, and its Theorem 5 counts the peaks with the sums in the place of :math:`g` and :math:`g'`.
- A sum of curves with one hump each can have several.

**Theorem 6a.** (*more groups than coefficients*) *Let the rows of covariates have* :math:`J > m` *different values. (a) At each* :math:`\beta`

.. math:: \sup_k \ell(\beta, k) \; \le \; \sum_j \sup_\theta \ell_j(\beta, \theta) .

*If each group has a best rate and some* :math:`k` *has* :math:`x_j' k = \log \theta_j(\beta)` *for every* :math:`j`, *the two are equal and that* :math:`k` *is the one highest point. If each group has a best rate and no* :math:`k` *has that, each* :math:`k` *is below the right side. (b) If each group has (3), there is
one curve all the same, or no best answer (Theorem 4). (c) Without (3) Theorem 6 is false from the first group too many on: for each* :math:`p \ge 1` *there are data with* :math:`p + 2` *groups and two highest points at one shape.*

*Proof.* (a) :math:`\ell(\beta, k) = \sum \ell_j(\beta, e^{x_j' k})`, and each term is at most its highest value, with equality only at :math:`\theta_j(\beta)`. By the full rank only one :math:`k` can have all the equalities. (c) For :math:`p = 1` it is Theorem 5: three groups, two coefficients. For :math:`p > 1` give each of the
three units 0 for :math:`p - 1` further covariates, and for each of these add one failure at 1, without a window, that has 1 for it and 0 for all others. Its rate is :math:`e^{u + \gamma_j}`, with a :math:`\gamma_j` that is in no other row. It adds at most :math:`-1`, reached at :math:`\gamma_j = -u` alone, whatever the other
numbers are. So the highest points are those of Theorem 5 with these :math:`\gamma_j`. :math:`\blacksquare`

So with more groups than coefficients the sum of the groups' curves is no longer the curve, but it is a ceiling over the whole likelihood that needs a search along one line only.

The LogNormal and the Normal
----------------------------

**Theorem 7.** *Let the (log) age of unit* :math:`i` *be normal with the mean* :math:`x_i' c` *and the spread* :math:`\sigma` *(a LogNormal in accelerated failure time, a Normal or LogNormal accelerated life model whose (log) life is a sum of terms). For any rows, any windows and any covariates of full rank, the
log-likelihood at a held* :math:`\sigma` *is strictly concave in* :math:`c`. *It has a highest point there if and only if no* :math:`\kappa \ne 0` *has* :math:`x_i' \kappa \ge 0` *for each row that starts inside and* :math:`x_i' \kappa \le 0` *for each that ends inside. This does not depend on* :math:`\sigma`. *So every peak lies on one
curve,* :math:`0 < \sigma < \infty`, *or there is no top.*

*Proof.* With :math:`\eta_i = x_i' c / \sigma^2` the density of the (log) age :math:`y` is in proportion to :math:`e^{-y^2 / (2 \sigma^2)} e^{\eta_i y}`. The first factor is log-concave, and not exponential on any stretch. So by Theorem 2 (b) of the counting page each row is strictly concave in :math:`\eta_i`, which is linear in
:math:`c`; the exception there needs an exponential law. By the full rank the sum is strictly concave.

The slope of a row in :math:`\eta` is the mean of :math:`y` in its range less that in its window. As :math:`\eta \to \infty` the law in a stretch gathers at its upper end, or, without one, its mean differs from :math:`\sigma^2 \eta` by a number that tends to 0. So the slope tends to 0 if the row does not end inside, and to :math:`b - r < 0`, or to
:math:`-\infty`, if it does. The mirror image holds for :math:`\eta \to -\infty`. So the slope at infinity along :math:`\kappa` is below 0 if some row that ends inside has :math:`x_i' \kappa > 0`, or some that starts inside has :math:`x_i' \kappa < 0`, and 0 if none does. In that case the likelihood rises strictly along
:math:`\kappa` from every point. Theorem 1. :math:`\blacksquare`

So the regressions of the normal law need no search in several numbers with truncation: at each :math:`\sigma` one climb, safe from any start. For a logistic law it is false, already without a covariate (the counting page, Theorem 3).

**The ends of the curve.** Here an age is the (log) age, from :math:`-\infty` to :math:`\infty`, and each exact failure is inside its window, :math:`l < a < r`. Let there be a curve: no :math:`\kappa` is as in Theorem 7. A window is *open* if it has no end on either side. The numbers :math:`d_i > 0` are, for an
exact failure, the lesser of :math:`a - l` and :math:`r - a`.

**Lemma 3.** *Whatever* :math:`c` *is, an exact failure adds at most* :math:`- n_i \log \int_0^{d_i} e^{-u^2 / (2 \sigma^2)} du`, *which falls in* :math:`\sigma`, *and any other row less than 0.*

*Proof.* Let the mean be :math:`m \ge a`; the other case is the mirror image. With :math:`f` the normal density, for :math:`a \le y \le r`, :math:`(y - m)^2 - (a - m)^2 = (y - a)(y + a - 2 m) \le (y - a)^2`. So :math:`f(y) / f(a) \ge e^{-(y - a)^2 / (2 \sigma^2)}`, and the chance of the window is at least :math:`f(a)` times the integral over
:math:`[0, r - a]`. :math:`\blacksquare`

**Theorem 7a.** (:math:`\sigma \to \infty`) *(a) If a row with an open window is an exact failure, or a range with two finite ends,* :math:`\ell^*(\sigma) \to -\infty`. *It is at most* :math:`- n \log(\sigma \sqrt{2 \pi})`, *or* :math:`n \log[(b - a) / (\sigma \sqrt{2 \pi})]`, *for that row, and Lemma 3 for the others. (b) If no window is
open, then*

.. math:: \ell^*(\sigma) \; \to \; \ell^*(\infty) = \sup_\kappa \sum_i n_i L_i(x_i' \kappa) ,

*where* :math:`L_i(\eta)` *is what the row adds under the law with the density in proportion to* :math:`e^{\eta y}` *in the window. Where the window has no end and* :math:`\eta` *is such that this has no finite integral,* :math:`L_i = 0` *for a range that goes on without an end on that side, and* :math:`-\infty` *for all other rows.*
:math:`\ell^*(\infty)` *can be* :math:`-\infty`. *(c) If some windows are open, and all rows with one are ranges without an end on one side,* :math:`\ell^*(\sigma)` *has no limit point above* :math:`\ell^*(\infty)`, *with, for these rows,* :math:`L_i = 0` *on the closed half line towards the side without an end, and* :math:`-\infty` *on the other.*

*Proof.* (a) The normal density is at most :math:`1 / (\sigma \sqrt{2 \pi})`. (b) Write :math:`\kappa = c / \sigma^2`, one to one with :math:`c`, so that the density is in proportion to :math:`e^{\eta y - y^2 / (2 \sigma^2)}` with :math:`\eta = x_i' \kappa`, and :math:`L_{\sigma, i}(\eta)` for what the row adds.

*First: if* :math:`\sigma \to \infty` *and* :math:`\eta_\sigma \to \eta`, *then* :math:`L_{\sigma, i}(\eta_\sigma) \to L_i(\eta)`. Where :math:`e^{\eta y}` has a finite integral over the window, the integrals over range and window converge, being dominated by :math:`e^{\eta' y}` for an :math:`\eta'` near :math:`\eta`. Where it has not, the integral over the window
tends to infinity (Fatou), and that over each bounded part of it stays bounded. So an exact failure, or a range that is bounded, has :math:`L_{\sigma, i} \to -\infty`. A range that goes on to the side without an end leaves out only a bounded part of the window: its chance tends to 1.

*Second: if a row ends inside and* :math:`\eta_\sigma \to \infty`, *then* :math:`L_{\sigma, i}(\eta_\sigma) \to -\infty`. Take a finite :math:`r'` with :math:`b < r' \le r`, and let :math:`h = \eta_\sigma - \max(|b|, |r'|) / \sigma^2`, which tends to infinity. For :math:`y \le r'` the log of the density has the slope :math:`\eta_\sigma - y / \sigma^2 \ge h`. So with :math:`f(b)` for the density at :math:`b`, the range has at most :math:`f(b) / h`, and :math:`[b, r']` at least :math:`f(b) (e^{h (r' - b)} - 1) / h`. The chance is at most :math:`1 / (e^{h (r' - b)} - 1)`, and the density at an exact failure :math:`h / (e^{h (r' - b)} - 1)`. Both tend to 0. The mirror image: a row that
starts inside, and :math:`\eta_\sigma \to -\infty`.

*Now* take :math:`\sigma_j \to \infty` and points :math:`\kappa_j`. If they stay bounded, a part of them converges to some :math:`\kappa`, and by the first step the likelihoods converge to :math:`\sum n_i L_i(x_i' \kappa) \le \ell^*(\infty)` (no term tends to :math:`+\infty`, so the sum is safe). If not, a part of them has :math:`|\kappa_j| \to \infty` and
:math:`\kappa_j / |\kappa_j| \to \kappa \ne 0`. As :math:`\kappa` is not as in Theorem 7, there is a row that ends inside with :math:`x_i' \kappa > 0`, or one that starts inside with :math:`x_i' \kappa < 0`. By the second step it tends to :math:`-\infty`, and by Lemma 3 the others are bounded from above. So no limit point of :math:`\ell^*(\sigma_j)`
is above :math:`\ell^*(\infty)`. And :math:`\ell^*(\sigma) \ge \sum n_i L_{\sigma, i}(x_i' \kappa) \to \sum n_i L_i(x_i' \kappa)` for each :math:`\kappa`. (c) The first half of the same proof. For a range :math:`[a, \infty)` in an open window the chance tends to 0 if :math:`\eta < 0`, as the mean :math:`\sigma^2 \eta_\sigma \to -\infty` faster than
:math:`\sigma`, and it is at most 1 otherwise. :math:`\blacksquare`

**Theorem 7b.** (:math:`\sigma \to 0`) *A rule gives unit* :math:`i` *the age* :math:`x_i' c`; *misses and explains are as before Lemma 2. (a) If no rule explains every row, there is a* :math:`\delta > 0` *by which each misses some row, and* :math:`\ell^*(\sigma) \to -\infty`. *A row that starts inside and is missed by* :math:`\delta` *adds, with* :math:`d =
\min(\delta, a - l)`, *at most*

.. math:: n \left[ \log^+ \frac{\sigma \sqrt{2 \pi}}{d} + \log^+ \frac{2}{d} - \frac{3 d^2}{8 \sigma^2} \right] ,

*and one that ends inside the same with* :math:`r - b`. *(b) If a rule explains every row and some row is an exact failure,* :math:`\ell^*(\sigma) \to \infty`: *there is no best answer. (c) If no row is an exact failure and a rule explains every row with room (each range that starts inside starts before* :math:`x_i' c`, *and each that ends inside ends after it),*
:math:`\ell^*(\sigma) \to 0`, *which no member reaches: there is no best answer.*

*Proof.* (a) :math:`\delta` is there by the proof of Theorem 2a (a). Let the row start inside, with the mean :math:`m \le a - \delta`, and :math:`q = a - m \ge \delta \ge d`. The density at :math:`a + u` is at most :math:`f(a) e^{-u^2 / (2 \sigma^2)}`, so the range has at most :math:`f(a) \sigma \sqrt{\pi / 2}`. In :math:`[a - d, a - d / 2]`, which is in the window and not before
:math:`m`, the density is at least :math:`f(a - d / 2)`. So the chance is at most :math:`\sigma \sqrt{\pi / 2} \cdot \frac2d \cdot \frac{f(a)}{f(a - d / 2)}`, and the density of a failure :math:`\frac2d` times the last factor. That is :math:`e^{-[q^2 - (q - d / 2)^2] / (2 \sigma^2)}`, and :math:`q^2 - (q - d / 2)^2 = \frac d2 (2 q - \frac d2) \ge \frac{3 d^2}{4}`. The
others add by Lemma 3 at most a multiple of :math:`\log(1 / \sigma)` and a constant. (b) Take the rule for :math:`c`. An exact failure adds :math:`- n \log(\sigma \sqrt{2 \pi})` at least, as the chance of its window is at most 1. The law in a window gathers, as :math:`\sigma \to 0`, at the point of the window nearest to :math:`x_i' c`. For a range explained by the rule that
point is in the range. If it is inside the range, or :math:`x_i' c` is not in the window, or it is an end of both, the chance of the range tends to 1; if :math:`x_i' c` is an end of the range that is inside the window, to :math:`1/2`. So these rows stay bounded. (c) The same, with 1 for each. A range that is not its window has a chance below 1. :math:`\blacksquare`

**Corollary 2.** *Let there be a curve for the normal law, and let no rule explain every row. If some row with an open window is an exact failure or a range with two finite ends, there is a best answer. If no window is open, there is one if and only if* :math:`\ell^*(\sigma) \ge \ell^*(\infty)` *for some* :math:`\sigma`.

*Proof.* :math:`\ell^*` is continuous and tends to :math:`-\infty` as :math:`\sigma \to 0`. For the "only if": a best member is at least as high as what the likelihood comes near to. For the "if": if :math:`\ell^*(\sigma) > \ell^*(\infty)` for some :math:`\sigma`, the highest value of the curve is reached. If for none,
:math:`\ell^* \le \ell^*(\infty)` everywhere, and the :math:`\sigma` given has the highest value. :math:`\blacksquare`

*Not worked out:* an exact failure at an end of its window; :math:`\sigma \to 0` with ranges alone, where each rule that explains them all has one of them at an end; the limit itself in Theorem 7a (c).

A search along the curve
------------------------

What a program needs where there is one curve (Theorem 2, up to :math:`\bar\beta`, where (3) holds, Theorems 6 and 7):

**Theorem 8.** (*one step*) *Let* :math:`\beta_0 \le \beta \le \beta_1`, *let* :math:`k_0` *be a point,* :math:`S` *a matrix that can be inverted, and* :math:`E` *the ball* :math:`|S^{-1} (k - k_0)| \le \rho`. *Let* :math:`c > 0` *be such that* :math:`S' \ell_{kk} S + c` *has no eigenvalue above 0 on* :math:`E` *for these* :math:`\beta`, *and*
:math:`\tau = \max_\beta |S' \ell_k(\beta, k_0)| < c \rho`. *Then all these* :math:`\beta` *are in* :math:`R`, :math:`k(\beta) \in E` *with* :math:`|S^{-1}(k(\beta) - k_0)| \le \tau / c`, *and*

.. math:: \ell(\beta, k_0) \; \le \; \ell^*(\beta) \; \le \; \ell(\beta, k_0) + \frac{\tau^2}{2 c} .

*Proof.* Put :math:`h(u) = \ell(\beta, k_0 + S u)`, concave. Along a ray from 0 its slope at the distance :math:`t \le \rho` is at most :math:`\tau - c t`. At :math:`t = \rho` that is below 0, so by concavity :math:`h` falls from there on, along every ray. So
its highest value is that on the ball. It is reached there, at one point :math:`u^*`, inside. Along the ray to it the slope is 0 at :math:`|u^*|`, so :math:`\tau - c |u^*| \ge 0`, and :math:`h(u^*) \le h(0) + \int_0^{|u^*|} (\tau - c t) \, dt \le h(0) + \tau^2 / (2 c)`.
:math:`\blacksquare`

- *The highest.* A step on which the right side is below the best value found holds no better answer. :math:`\ell(\beta, k_0)` and :math:`\ell_k(\beta, k_0)` depend on one number there, :math:`\beta`, and their ranges over a step follow from the terms, each of which is monotone in the hazards, and these in :math:`\beta`.
- *The peaks.* With :math:`k(\beta)` in :math:`E`, the ranges of :math:`\ell_\beta` and of :math:`\ell_{\beta\beta} - \ell_{\beta k} \ell_{kk}^{-1} \ell_{k\beta}` over the step and :math:`E` hold those of :math:`\ell^{*\prime}` and :math:`\ell^{*\prime\prime}` (Theorem 1 (c)). A step on which one of them is not 0 is of one of the kinds of
  Theorem 5 of the counting page, whose proof uses nothing else.
- *The ends,* without windows that end: Theorem 2a, with the numbers of Lemma 2, as Theorem 8a has them. Where all entered late the steps begin at :math:`\beta = 0`, in :math:`\mu`.
  For the normal law Theorems 7a and 7b.
- *What it costs.* The number of steps does not grow with the covariates as cells do: one climb in :math:`p + 1` numbers a step, on a concave function.

That the steps come to an end is not proven: as on the counting page they do not where :math:`\ell^{*\prime}` and :math:`\ell^{*\prime\prime}` are both 0.

**Theorem 8a.** (*the two ends, and that there is a best answer*) *Let no window end in (a) to (d), and let* :math:`e_i(\beta)` *be the first bound of Lemma 2 for an exact failure, 0 for any other row.*

*(a) (far out) Let* :math:`m > 0` *be such that each rule misses some row by* :math:`m` *or more. Let* :math:`N` *be the weight of the exact failures together,* :math:`n` *the least weight of a row and* :math:`d` *the least* :math:`d_i` *of the rows that start inside. If* :math:`B \ge 1`, :math:`e^{B m} (1 - e^{-B d}) \ge 2` *and*
:math:`B m > 1 + N / n`, *then for each* :math:`\beta \ge B`

.. math:: \ell^*(\beta) \; \le \; \sum_i e_i(B) + \max_i \, [ \, n_i M_i(B) - e_i(B) \, ] ,

*with* :math:`M_i` *the larger of the two numbers of Lemma 2, with* :math:`m` *for* :math:`\delta`: *the first only for a row that ends inside, the second only for one that starts inside.*

*(b) (small shapes) For* :math:`0 < \beta \le v`: :math:`\ell^*(\beta) \le \sum_i e_i(v)`. *Theorem 8 holds for the* :math:`\beta` *from 0 to* :math:`v` *too, with* :math:`k_0` *held or with* :math:`k_0 + (\log \beta, 0, \dots, 0)` *held.*

*(c) (the least miss) Let some rows that start inside have* :math:`w_j = v_{a_j}`, :math:`z_j = x_j`, *and some that end inside* :math:`w_j = - v_{b_j}`, :math:`z_j = - x_j`. *If numbers* :math:`q_j > 0` *have* :math:`\sum q_j z_j = 0`, *each rule misses one of these rows by* :math:`\sum q_j w_j / \sum q_j` *or more, if that is above 0.*

*(d) (a best answer) Let the shapes above 0 be cut into those up to* :math:`v`, *steps from* :math:`v` *to* :math:`B`, *and those from* :math:`B` *on. If Theorem 8 holds on each step, and* :math:`\ell^*` *is on both ends at most a number below the log-likelihood of some member, there is a best answer.*

*(e) (groups) Let the covariates name as many groups as there are coefficients, and any windows end. The log-likelihood is at most the sum of ceilings of the groups' curves at the same* :math:`\beta`. *If in each group some row in a window that does not end is an exact failure or ends inside, and some row starts inside, then (d) holds
with such a sum below that of some member in the place of "Theorem 8 holds on each step".*

*Proof.* (a) Take a :math:`\beta \ge B` and any :math:`k`. Its rule misses some row :math:`i` by :math:`m` or more. By Lemma 2 (whose bounds fall in :math:`\delta` from where the second may be used) that row adds at most :math:`n_i M_i(\beta)` and each other :math:`e_j(\beta)`. So with :math:`U_i(\beta) = \sum_{j \ne i} e_j(\beta) + n_i M_i(\beta)` the log-likelihood
is at most :math:`\max_i U_i(\beta)`. Each :math:`U_i` falls from :math:`B` on: the slope of :math:`- \log(1 - e^{-\beta d_j})` is below 0, so that of :math:`e_j` is at most :math:`n_j / \beta`. The slope of the first number in :math:`M_i` is :math:`1 / \beta - m`. That of the second is
:math:`1 / \beta + m - e^{\beta m} [ m (1 - e^{-\beta d_i}) + d_i e^{-\beta d_i} ] \le 1 / \beta + m - 2 m`, as :math:`e^{\beta m} (1 - e^{-\beta d_i})` rises in :math:`\beta` and in :math:`d_i`. Together: at most :math:`(N + n_i) / \beta - n_i m`, below 0 where
:math:`\beta m > 1 + N / n_i`. :math:`U_i(B)` is what the formula has.

(b) The slope of :math:`\log \beta - \log(1 - e^{-\beta d})` is :math:`1 / \beta - d / (e^{\beta d} - 1) > 0`, as :math:`e^x - 1 > x`. So :math:`e_i` rises, and Lemma 2 gives the bound. For the second part: at each :math:`\beta` a shift of :math:`k` changes neither the concavity in :math:`k`, nor what the best :math:`k` gains, and Theorem 8 is proven at each :math:`\beta` by itself.

(c) A rule :math:`c` misses row :math:`j` by :math:`w_j - z_j' c`, where that is above 0. The mean of these under the weights :math:`q_j` is :math:`\sum q_j w_j / \sum q_j`, whatever :math:`c` is, and one of them is no less than their mean.

(d) By Theorem 8 each :math:`\beta` of a step has a best :math:`k`. So :math:`\ell^*` is continuous on :math:`[v, B]` (Theorem 1), and has a highest value there. The member named is higher than both ends, so its shape is in between, and that highest value is no less than its log-likelihood, and so above both ends.

(e) The first sentence is Theorem 6. For the second, a best :math:`s` at each :math:`\beta` is needed. In one group, as :math:`s \to - \infty`, the row in a window that does not end adds what tends to :math:`- \infty`, and no row grows without a bound: one that is no exact failure adds at most 0, and an exact failure
in a window that ends tends to :math:`\log(\beta / C)` of its window. As :math:`s \to \infty` the row that starts inside adds what tends to :math:`- \infty`; so does an exact failure, which starts inside as well; and the others add at most 0. So the log-likelihood of the group, continuous in :math:`s`, has a highest value. The rest is (d). :math:`\blacksquare`

*In a program* (a) and (b) are taken in plain numbers with a margin, and :math:`q_j` in (c) from a linear program, solved again as fractions: a wrong answer of the program gives none, or a smaller :math:`m`, not a wrong one.

Other baselines
---------------

**Theorem 9.** (*proportional hazards, the baseline held*) *Let the cumulative hazard of unit* :math:`i` *be* :math:`e^{x_i' k} H_0(t; \psi)`, *with a baseline that for each* :math:`\psi` *is 0 at the start of its range, continuous, strictly rising and without a bound, with a density. At a held* :math:`\psi` *Theorem 2, Theorem 3, Theorem 4 and Theorem 6 hold with*
:math:`H_0(t; \psi)` *in the place of* :math:`t^\beta`. *The middle rule is* :math:`H_0(a) + H_0(b) \ge H_0(l) + H_0(r)`. *If* :math:`\ell` *is continuous in* :math:`(\psi, k)`, *all peaks lie, under these conditions, on one surface* :math:`(\psi, k(\psi))` *over the numbers of the baseline, and are the peaks of* :math:`\ell^*(\psi)`.

*Proof.* The proofs use of :math:`t^\beta` that it rises strictly from 0 without a bound, so that :math:`A > 0` if and only if the row starts inside, and so on; and that an exact failure adds :math:`s` and a term that does not depend on :math:`k`, here :math:`\log h_0(a; \psi)`. Theorem 1 (a) and (b), with :math:`\psi` for :math:`\beta`. :math:`\blacksquare`

:math:`x_i` has a 1 in front only if the model has a number of its own for the level. If the baseline has a factor, :math:`H_0 = \lambda H_1`, that is this number, and it goes into :math:`k`. If it has none, :math:`k` is the coefficients alone, and the full rank and the directions :math:`\kappa` are those of the covariates without the 1. So what is left to
search, however many covariates there are, has

- no number for an Exponential baseline, and one for a Weibull, a Gumbel or a Gompertz whose hazard rises;
- two for a LogLogistic or a LogNormal baseline.

For a LogLogistic baseline, :math:`H_0 = \log(1 + (t / \alpha)^\beta)`, a failure at :math:`a` watched from the start has the middle rule if and only if :math:`r^\beta \le 2 a^\beta + a^{2 \beta} / \alpha^\beta`: wherever the Weibull with the same shape has it, and further.

**Theorem 10.** (*the shape alone is not enough*) *With a LogLogistic baseline at a held shape, and with a LogNormal baseline at a held spread, a proportional hazards regression can have two peaks in the scale and the coefficient, with failures at known ages alone and no windows.*

*Proof.* There is one covariate, 0 for one unit and 1 for :math:`n` others. By Theorem 9 there is one best coefficient :math:`\gamma` at each scale. (It exists: the units with a 1 start and end inside.) :math:`n` failures at the same age add :math:`n [\log h_0 + \gamma - e^\gamma H_0]`, which is highest at
:math:`e^\gamma = 1 / H_0`, with :math:`n [\log(h_0 / H_0) - 1]`. The peaks are those of what is left, a function of the scale, by Theorem 1.

*LogLogistic,* shape 1, :math:`w = 1 / \alpha`: :math:`H_0 = \log(1 + w t)`, :math:`h_0 = w / (1 + w t)`. Let :math:`n = 8` units fail at 1, and the one with a 0 at :math:`\epsilon = e^{-20}`. The slope in :math:`\log w` is

.. math::

    1 - \frac{2 \epsilon w}{1 + \epsilon w} + 8 \left[ \frac{1}{1 + w} - \frac{w}{(1 + w) \log(1 + w)} \right] .

As :math:`w \to 0` it tends to 1. At :math:`w = 4` it is below :math:`1 + 8 (0.2 - 0.8 / 1.61) < -1.3`. At :math:`w = e^{10}` it is above :math:`1 - 2 e^{-10} - 8 / 10 > 0.19`. As :math:`w \to \infty` it tends to :math:`-1`. So the signs are :math:`+, -, +, -`, and there is a highest point between the first two and one between the last two. Each is a peak, as the function is
analytic and not level.

*LogNormal,* spread 1, :math:`v = -\mu`. Let :math:`n = 128` units fail at the log age 0, and the one with a 0 at :math:`-40`. That one adds :math:`-(v - 40)^2 / 2` and a constant. With :math:`h` the hazard of the standard normal law and :math:`H` its cumulative hazard, :math:`h' / h = h - v`, so the slope in :math:`v` is

.. math:: 40 - v + 128 \left[ h(v) - v - h(v) / H(v) \right] .

As :math:`v \to -\infty`, :math:`h / H < |v| + 1 / |v| + 1` and :math:`h - v > |v|`, so it tends to :math:`+\infty`. At :math:`v = 0`, :math:`h = \sqrt{2 / \pi} < 0.798` and :math:`H = \log 2`, so it is :math:`40 + 128 \sqrt{2 / \pi} \, (1 - 1 / \log 2) < 40 - 45`. At :math:`v = 20`, :math:`20 < h < 20.05` and :math:`H > 200`, so it is above :math:`20 - 128 \times 0.101 > 7`. As :math:`v \to
\infty`, :math:`0 < h - v < 1 / v`, so it tends to :math:`-\infty`. The signs are the same. :math:`\blacksquare`

This says nothing against a fit with the shape free. It says that a search over the shape alone, with one climb in the rest at each, is not safe for these two; one over both numbers of the baseline is.

**Accelerated failure time.** There the covariates move the (log) age, and it is another question.

- *Weibull:* the same as proportional hazards at each shape; all of this page.
- *LogNormal:* Theorem 7, always one curve.
- *LogLogistic, no windows:* one curve in the spread. With the spread 1 and the place :math:`m = x_i' c`, a range from :math:`a` to :math:`b` (or a failure, :math:`a = b`) adds :math:`m - \log(e^a + e^m) - \log(e^b + e^m)`, a running unit :math:`- \log(1 + e^{a - m})` and one found failed :math:`- \log(1 + e^{m - b})`, but for constants. Each is strictly concave in
  :math:`m`, so the sum is in :math:`c`. It has a highest point if and only if no :math:`\kappa \ne 0` is as in Theorem 7:
  a row that starts inside tends to :math:`-\infty` as its place goes to :math:`-\infty`, so has a slope below 0 there, by concavity, and one that does not is bounded and has the slope 0 at infinity; the mirror image for the other side.
- *LogLogistic, with late entry:* false already without a covariate (the counting page, Theorem 3).

What is open
------------

- The largest number of humps for rows other than failures and running units.
- For shapes above :math:`\bar\beta` and without (3) the best answers can lie off every curve (Theorem 5a). Whether the data show beforehand when they do is not known. (3) is needed for the rows of one value by themselves; for the sum over several values it is only enough.
- The ends named as not worked out, and for the Weibull the ends with windows that end.
- For the baselines of Theorem 10: whether the whole likelihood, with the shape free as well, can have two peaks without windows.
