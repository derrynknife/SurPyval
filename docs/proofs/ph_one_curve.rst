:orphan:

One Curve for a Weibull Regression
==================================

*In plain words.* A Weibull regression has a shape, a rate and one coefficient for each covariate. Hold the shape. If the likelihood then has one best set
of all the others, every peak of the whole likelihood lies on one curve, with the shape running along it, however many covariates there are. The hills can then be
looked for along a line, and counted. This page says for which data that is so.

- **No right truncation** (late entry is allowed, and failures, running units, units found failed and intervals): always one curve, for any covariates (Theorem 2).
- **Right truncation:** a row whose range is, on the scale :math:`t^\beta`, not in the earlier half of its window does no harm. That is exact for the
  row (Theorem 3). So there is a shape, worked out from the ages alone, up to which there is one curve for any covariates (Corollary 1). Rows with the same covariates can
  make up for each other (Theorem 4). Without that, two best answers at one shape are possible with three failures (Theorem 5).
- **Covariates that name groups**, each with a rate of its own: always one curve, any rows, any windows; it is the sum of the groups' curves (Theorem 6).
- **A LogNormal or a Normal** regression has none of these exceptions: one curve in the spread for any rows, any windows and any covariates (Theorem 7).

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

*and the points at which the slope of* :math:`\ell` *is zero are one to one with the zeros of* :math:`\ell^{*\prime}`.

*Proof.* (a) Let :math:`\beta_0 \in R`, and let the closed ball of radius :math:`\epsilon` around :math:`k_0 = k(\beta_0)` lie in :math:`J`. On its surface, which is closed and bounded, :math:`\ell(\beta_0, \cdot)` is at most
:math:`\ell(\beta_0, k_0) - 2 \delta` for some :math:`\delta > 0`. By continuity, on this closed and bounded set, :math:`\ell(\beta, \cdot) < \ell(\beta, k_0) - \delta` on the surface for all :math:`\beta` near
:math:`\beta_0`. A concave function that is lower on the whole surface than at the middle is lower at every point outside too: on the segment from the middle to such a point it is no lower at the surface than the lesser of
the ends. So its highest value is that on the ball. It is reached, and by strictness at one point, inside. So :math:`\beta \in R` and :math:`|k(\beta) - k_0| < \epsilon`. Then :math:`\ell^*` is continuous as well.

(b) Let :math:`(\beta, k)` be a top. Then :math:`k` is a top of the strictly concave :math:`\ell(\beta, \cdot)`, so its one highest point. The rest is the proof of Theorem 1 (b) of the counting page word for word, with (a) for its (a).

(c) :math:`\ell_k(\beta, k(\beta)) = 0`, and :math:`\ell_{kk}` can be inverted, so :math:`k(\beta)` has the continuous derivative :math:`-\ell_{kk}^{-1} \ell_{k\beta}`. Then :math:`\ell^{*\prime} = \ell_\beta + \ell_k' k' =
\ell_\beta`, and once more for the second. Where :math:`\ell_k = 0` the point is the highest at its :math:`\beta`, by concavity. :math:`\blacksquare`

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
:math:`x_i' \gamma`. It *misses* a row by :math:`\delta` if the row starts inside at :math:`v_a \ge x_i' \gamma + \delta` or ends inside at :math:`v_b \le x_i' \gamma - \delta`.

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

*Proof.* (a) The most by which a rule misses a row, taken as below 0 where it misses none, is the largest of finitely many linear functions of :math:`\gamma`. As it is bounded from below by 0 it has a least value (linear programming), and that is above 0. Each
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

**Corollary 1.** *(a) For each row the shapes with (2) are all, none, or those up to some* :math:`\bar\beta_i`. *For an exact failure at* :math:`a` *watched from the start,* :math:`\bar\beta_i = \log 2 / \log(r / a)`. *(b) Let* :math:`\bar\beta` *be the least of them over the rows whose windows end. For*
:math:`\beta \le \bar\beta` *the log-likelihood is strictly concave in* :math:`k`, *for any covariates. It has a highest point there if and only if no* :math:`\kappa \ne 0` *has* :math:`x_i' \kappa \le 0` *for each row that starts inside and* :math:`x_i' \kappa \ge 0` *for each that ends inside a window that does not
end; that does not depend on* :math:`\beta`. *So all peaks with a shape below* :math:`\bar\beta` *lie on one curve.*

*Proof.* (a) Over :math:`\beta`, :math:`A - (C - A - B)` is :math:`\int_l^a t^{\beta - 1} dt - \int_b^r t^{\beta - 1} dt`. Over :math:`a^{\beta}`, the first integral does not rise with :math:`\beta`, as :math:`t \le a` in it, and the second does not fall, as :math:`t \ge b \ge a`. So the difference changes its sign once at
most, from :math:`+` to :math:`-`. For :math:`l = 0` and :math:`a = b` it is 0 where :math:`2 a^\beta = r^\beta`. (b) Theorem 3 and the proof of Theorem 2. In a window that ends the slope as :math:`s \to -\infty` is 0, as :math:`-g(\theta C)` takes off the 1 that the row has; as :math:`s \to \infty` it is :math:`-\infty` if :math:`A > 0`, and 0 if not. Theorem 1 on
:math:`I = (0, \bar\beta]`, whose inner points are open in it. :math:`\blacksquare`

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

Here :math:`\bar\beta = \log 2 / 4`, or 0.17, far below the shape held. So for such data the highest over :math:`k` at a held shape is itself a search with several hills, and the peaks need not lie on one curve. What is always left is this: at each :math:`(\beta, \gamma)`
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

*Not worked out:* what the curve tends to as :math:`\sigma \to 0` and :math:`\sigma \to \infty`.

A search along the curve
------------------------

What a program needs where there is one curve (Theorem 2, up to :math:`\bar\beta`, where (3) holds, Theorems 6 and 7):

**Theorem 8.** (*one step*) *Let* :math:`\beta_0 \le \beta \le \beta_1`, *let* :math:`k_0` *be a point,* :math:`S` *a matrix that can be inverted, and* :math:`E` *the ball* :math:`|S^{-1} (k - k_0)| \le \rho`. *Let* :math:`c > 0` *be such that* :math:`S' \ell_{kk} S + c` *has no eigenvalue above 0 on* :math:`E` *for these* :math:`\beta`, *and*
:math:`\gamma = \max_\beta |S' \ell_k(\beta, k_0)| < c \rho`. *Then all these* :math:`\beta` *are in* :math:`R`, :math:`k(\beta) \in E` *with* :math:`|S^{-1}(k(\beta) - k_0)| \le \gamma / c`, *and*

.. math:: \ell(\beta, k_0) \; \le \; \ell^*(\beta) \; \le \; \ell(\beta, k_0) + \frac{\gamma^2}{2 c} .

*Proof.* Put :math:`h(u) = \ell(\beta, k_0 + S u)`, concave. Along a ray from 0 its slope at the distance :math:`t \le \rho` is at most :math:`\gamma - c t`. At :math:`t = \rho` that is below 0, so by concavity :math:`h` falls from there on, along every ray. So
its highest value is that on the ball. It is reached there, at one point :math:`u^*`, inside. Along the ray to it the slope is 0 at :math:`|u^*|`, so :math:`\gamma - c |u^*| \ge 0`, and :math:`h(u^*) \le h(0) + \int_0^{|u^*|} (\gamma - c t) \, dt \le h(0) + \gamma^2 / (2 c)`.
:math:`\blacksquare`

- *The highest.* A step on which the right side is below the best value found holds no better answer. :math:`\ell(\beta, k_0)` and :math:`\ell_k(\beta, k_0)` depend on one number there, :math:`\beta`, and their ranges over a step follow from the terms, each of which is monotone in the hazards, and these in :math:`\beta`.
- *The peaks.* With :math:`k(\beta)` in :math:`E`, the ranges of :math:`\ell_\beta` and of :math:`\ell_{\beta\beta} - \ell_{\beta k} \ell_{kk}^{-1} \ell_{k\beta}` over the step and :math:`E` hold those of :math:`\ell^{*\prime}` and :math:`\ell^{*\prime\prime}` (Theorem 1 (c)). A step on which one of them is not 0 is of one of the kinds of
  Theorem 5 of the counting page, whose proof uses nothing else.
- *The ends,* without windows that end: Theorem 2a, with the numbers of Lemma 2. Where all entered late the steps begin at :math:`\beta = 0`, in :math:`\mu`.
- *What it costs.* The number of steps does not grow with the covariates as cells do: one climb in :math:`p + 1` numbers a step, on a concave function.

That the steps come to an end is not proven: as on the counting page they do not where :math:`\ell^{*\prime}` and :math:`\ell^{*\prime\prime}` are both 0.

What is open
------------

- The largest number of humps for rows other than failures and running units.
- Whether, for shapes above :math:`\bar\beta` and without (3), the peaks can lie off every curve in a way that the data show beforehand. (3) is needed for the rows of one value by themselves; for the sum over several values it is only enough.
- The two ends named as not worked out, and the ends with windows that end.
