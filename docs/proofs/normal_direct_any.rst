:orphan:

The Normal in Windows Without a Search
======================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* A Normal, or a LogNormal, is fitted to units that failed at known ages, each seen through a window of its own: it entered late, or is in the data only because it failed by some age, or both. Such data have one best answer at most, and when they have one is known. This page says how the steps of ``normal_direct`` find it: from one look at the data how far off the best can be (Theorem 1), and a climb that
gets there from any start (Theorem 2). Both rest on one bound on the third moment of a normal law in a window (Lemma 1).

*What is known already.* That the log-likelihood is concave in the unknowns used here, and exactly when it has a highest point: Theorem 8 of ``truncated``, called *the condition* here. Steps of Newton with halving: Boyd and Vandenberghe (2004), 9.5. Functions whose third slope is bounded by the 3/2 power of the second, and what one look says of them: Nesterov and Nemirovskii (1994). That a polynomial of a variable with a log-concave density has
all its moments bounded by its second is known in general as well. Lemma 1 is a short proof with a number, for this one use. Nothing on this page is claimed as new.

The unknowns
------------

:math:`y` is the age, for a LogNormal its log. Unit :math:`i` failed at :math:`y_i` in the window :math:`F_i`, an interval or half line or the whole line, and has the count or weight :math:`n_i > 0`. With

.. math:: h = \mu / \sigma^2 , \qquad k = 1 / \sigma^2 > 0 , \qquad \theta = (h, k)

minus the log-likelihood is, without what does not hang on :math:`\theta`,

.. math:: F(\theta) = \sum_i n_i \left[ A_i(\theta) - h y_i + \tfrac12 k y_i^2 \right] , \qquad A_i(\theta) = \log \int_{F_i} e^{h y - k y^2 / 2} \, dy .

For a direction :math:`d = (d_h, d_k)` put :math:`T_d = d_h y - \tfrac12 d_k y^2`. The first slope of :math:`A_i` along :math:`d` is the mean of :math:`T_d` under the law of :math:`y` in the window, the second its variance, and the third its third central moment. The variance is above 0 for :math:`d \ne 0`. So :math:`F` is strictly convex.

A bound on the third moment
---------------------------

**Lemma 1.** *Let* :math:`y` *have a log-concave density on an interval, let* :math:`T` *be a polynomial of* :math:`y` *of the degree 2 at most, and let* :math:`T` *have the mean 0 and the variance* :math:`v^2`. *Then* :math:`E |T|^3 \le C v^3` *with* :math:`C = 1620`.

*Proof.* Let :math:`f` be the density, :math:`G` its distribution function and :math:`I(p) = f(G^{-1}(p))`, :math:`0 < p < 1`. The slope of :math:`I` is that of :math:`\log f` at :math:`G^{-1}(p)`, which falls. So :math:`I` is concave, and it is at least 0.

Let :math:`\alpha = 1 / 2000`, :math:`\ell = \log((1 - \alpha) / \alpha) = 7.6004\ldots`, :math:`a = G^{-1}(\alpha)`, :math:`b = G^{-1}(1 - \alpha)` and :math:`L = b - a`.

*(1) The density between a and b.* For :math:`p \le 1 - \alpha` the number :math:`1 - \alpha` is :math:`w p + (1 - w) \cdot 1` with :math:`w = \alpha / (1 - p)`. As :math:`I` is concave and not below 0, :math:`f(b) = I(1 - \alpha) \ge w I(p)`, that is :math:`I(p) \le f(b) (1 - p) / \alpha`. So

.. math:: L = \int_\alpha^{1 - \alpha} \frac{dp}{I(p)} \ge \frac{\alpha}{f(b)} \int_\alpha^{1 - \alpha} \frac{dp}{1 - p} = \frac{\alpha \ell}{f(b)} ,

and :math:`f(b) \ge \alpha \ell / L`. Seen from the other end :math:`f(a) \ge \alpha \ell / L`. As :math:`I` is concave, :math:`f` is nowhere between :math:`a` and :math:`b` below the smaller of its values there. So :math:`f \ge \alpha \ell / L` on all of :math:`[a, b]`, and

.. math:: \frac1L \int_a^b T^2 \, dy \le \frac{1}{\alpha \ell} \int_a^b T^2 f \, dy \le \frac{v^2}{\alpha \ell} . \qquad (i)

*(2) The tails.* For :math:`p \ge 1 - \alpha`, by concavity again, :math:`I(p) \ge f(b) (1 - p) / \alpha`. So beyond :math:`b` the hazard :math:`f / (1 - G)` is at least :math:`f(b) / \alpha \ge \ell / L`. So :math:`y - b`, given that it is above 0, is for no :math:`x` more likely to be above :math:`x` than an exponential variable with the mean :math:`L / \ell`. The same holds before :math:`a`.

*(3) The polynomial.* With :math:`u = (y - (a + b) / 2) / (L / 2)` and Legendre's polynomials write :math:`T = \sum_{j \le 2} c_j \sqrt{2 j + 1} \, P_j(u)`. The mean of :math:`T^2` over :math:`[a, b]` is :math:`\sum c_j^2`. So by the inequality of Cauchy and Schwarz and (i)

.. math:: T^2 \le \frac{v^2}{\alpha \ell} K(u) , \qquad K(u) = 1 + 3 u^2 + \tfrac54 (3 u^2 - 1)^2 = \tfrac{45}{4} u^4 - \tfrac92 u^2 + \tfrac94 .

For :math:`|u| \le 1`, :math:`K \le 9`. For :math:`|u| \ge 1`, :math:`K \le \frac{45}{4} u^4`.

*(4) Together.* Between :math:`a` and :math:`b`, :math:`|T|^3 \le 3 v (\alpha \ell)^{-1/2} \, T^2`, which adds at most :math:`3 v^3 (\alpha \ell)^{-1/2} < 48.7 \, v^3`. Beyond :math:`b`, and before :math:`a`, a share :math:`\alpha` each, :math:`|u|` is by (2) no more likely to be above any number than :math:`1 + 2 X / \ell`, :math:`X` exponential with the mean 1. So the two add at most

.. math:: 2 \alpha \left( \frac{45}{4 \alpha \ell} \right)^{3/2} E \left( 1 + \frac{2 X}{\ell} \right)^6 v^3 , \qquad E \left( 1 + \frac{2 X}{\ell} \right)^6 = \sum_{j = 0}^6 \binom 6 j \left( \frac2\ell \right)^j j! ,

which is below :math:`1565.1 \, v^3`. The sum is below :math:`1614 \, v^3`. :math:`\blacksquare`

*How good that number is.* By trial the largest :math:`E |T|^3` of a normal law in a window is about :math:`12.8 \, v^3`, for an exponential law, to which the normal ones tend far out, and a polynomial with two terms that nearly cancel. The number is only used where the steps are about to end, and there it costs nothing (below).

How far off, from one look
--------------------------

Units with one and the same window count together here: let :math:`n` be the least that the weights of the units with one window add up to. Let :math:`\Lambda = C / \sqrt n`. Let :math:`G` be the slope of :math:`F` at :math:`\theta`, :math:`H` the matrix of its second slopes, :math:`\lambda = \sqrt{G' H^{-1} G}` and :math:`|d| = \sqrt{d' H d}`.

**Theorem 1.** *Let* :math:`u = \lambda \Lambda \le \frac12` *and* :math:`t^* = - \log(1 - u) / \Lambda`, *and let* :math:`t^* \sqrt{(H^{-1})_{kk}} < k`. *Then* :math:`F` *has exactly one lowest point* :math:`\theta^*` *with* :math:`k > 0`. *And*

.. math:: F(\theta) - F(\theta^*) \le \frac{u + (1 - u) \log(1 - u)}{\Lambda^2} , \qquad |\theta^* - \theta| \le t^* .

*Proof.* Let :math:`|d| = 1` and :math:`q(t) = F(\theta + t d)`. Where :math:`0 \le t \le t^*` the number :math:`k` changes by at most :math:`t^* \sqrt{(H^{-1})_{kk}}`, so it stays above 0. Let :math:`N_w` be the weight of the units with the window :math:`w` and :math:`V_w(t)` the variance of :math:`T_d` in it at :math:`\theta + t d`. Then :math:`q'' = \sum_w N_w V_w`, and by Lemma 1

.. math:: |q'''| \le \sum_w N_w C V_w^{3/2} = \sum_w \frac{C}{\sqrt{N_w}} (N_w V_w)^{3/2} \le \Lambda \Big( \sum_w N_w V_w \Big)^{3/2} = \Lambda \, q''^{\,3/2} .

So the slope of :math:`q''^{\,-1/2}` is at most :math:`\Lambda / 2` in size. It is 1 at 0, as :math:`q''(0) = |d|^2 = 1`. So :math:`q''(t) \ge (1 + \Lambda t / 2)^{-2} \ge e^{- \Lambda t}`. And :math:`q'(0) = G' d \ge - \lambda`. The rest is steps (2) and (3) of the proof of Theorem 3 of ``weibull_direct_regressions``. That there is one lowest point only, step (3) has from second slopes in every direction; here it is that :math:`F` is strictly convex on :math:`k > 0`. :math:`\blacksquare`

*What it costs.* The first bound is :math:`\lambda^2 (\frac12 + \frac u6 + \ldots)`: that of a function with a level second slope, but for a factor of at most 1.23. So a gap of :math:`10^{-6}` is shown by every place with :math:`\lambda` at most :math:`3 \cdot 10^{-4} \sqrt n` and at most :math:`1.27 \cdot 10^{-3}`, and the steps end at about :math:`10^{-10}`. The number :math:`C` only decides from where on the theorem says anything.

*Small weights.* A weight of :math:`10^{-6}` beside weights of 1, on a unit with a window of its own, makes :math:`\Lambda` a thousand times larger, 1.6 million. Then :math:`\lambda \le 3 \cdot 10^{-7}` is needed, which the steps still reach. From about :math:`10^{-13}` down they do not. There nothing is shown, and the fit is searched for.

The climb
---------

*The steps.* With :math:`s = - H^{-1} G` the step goes to :math:`\theta + r s`. :math:`r` is 1 at first, and is halved until :math:`F` falls by at least :math:`r \lambda^2 / 10`. Where the whole step would bring :math:`k` to 0 or below, call the step *cut*. At the first cut step a lower end is looked for, as follows. After that a cut step begins at the :math:`r` that is 0.9 of what would bring :math:`k` to 0, and any other at 1.

*The lower end.* Let :math:`\varphi(k) = \min_h F(h, k)`, and :math:`h(k)` where it is taken. From the :math:`k` of the cut step go to a tenth of it, find :math:`h(k)` by the same steps in :math:`h` alone, and look at the slope :math:`F_k(h(k), k)`. Do so until it is below 0. The climb goes on from the place :math:`(h(k), k)` where that is so, or from the place of the cut step if :math:`F` is no higher there.

**Theorem 2.** *Let the condition hold, so that* :math:`F` *has a lowest point* :math:`\theta^*` *with* :math:`k^* > 0`. *Then from any start with* :math:`k > 0` *the steps go to* :math:`\theta^*`. *The lower end is found in finitely many tenths. From some step on* :math:`r = 1`, *and each distance to* :math:`\theta^*` *is then at most a constant times the square of the one before.*

*Proof.* *(1) Bounded.* :math:`F` is strictly convex with a lowest point, so for every :math:`c` the set :math:`K_c` of the points with :math:`k > 0` and :math:`F \le c` is bounded: on a small circle about :math:`\theta^*` :math:`F` is above :math:`F(\theta^*)` by some :math:`\delta > 0` or more, and by convexity its rise beyond the circle is at least in proportion to the distance.

*(2) The curve.* At a held :math:`k` the points with :math:`F \le c` are a bounded and closed set of :math:`h`, as :math:`F` is continuous for :math:`k > 0`. So :math:`h(k)` exists, and it is one, by strict convexity. The steps in :math:`h` alone get there: their set of points not above the start is compact, and the proof of Theorem 2 of ``weibull_direct_regressions`` holds with one unknown and no edge. :math:`\varphi` is strictly convex, as the least over one unknown of a strictly convex function that is taken, and its slope is :math:`F_k(h(k), k)`. It has its lowest
value at :math:`k^*`. So its slope is below 0 for every :math:`k < k^*`, and the tenths end.

*(3) After a cut step.* Let :math:`k_0` be the lower end, :math:`\varphi'(k_0) < 0`, so :math:`k_0 < k^*`. The climb goes on from a place with :math:`F \le \varphi(k_0)`. For :math:`k < k_0`, :math:`\varphi(k) > \varphi(k_0)`. So every point that is not above that place has :math:`k \ge k_0`, and these points are a compact set in :math:`k > 0`. From there on the proof of Theorem 2 of ``weibull_direct_regressions`` holds word for word, with :math:`k` for its :math:`b`: the second slopes are bounded above and below on the set, each step falls by at least
a constant times :math:`|G|^2`, also where it begins at 0.9 of the way to :math:`k = 0`, and so :math:`G \to 0` and :math:`\theta \to \theta^*`.

*(4) Without a cut step.* Let no step be cut. If the places stay at :math:`k \ge \epsilon` for some :math:`\epsilon > 0`, they are in a compact set, and it is as in (3). Else some of them tend to a point :math:`\bar\theta = (\bar h, 0)`, as they are bounded. :math:`F` is finite there: by Fatou's lemma :math:`A_i(\bar\theta)` is at most the lower limit of the :math:`A_i`, and these are bounded from above, as :math:`F` is and each :math:`A_i - h y_i + \frac12 k y_i^2` is bounded from below on a bounded set. So for each window without an end to the right :math:`\bar h < 0`, for each
without one to the left :math:`\bar h > 0`, and no window is the whole line. Near such a point, for :math:`k \ge 0`, all the integrals of :math:`y^m e^{h y - k y^2 / 2}` converge uniformly. So :math:`F` and its first three slopes are continuous on a set :math:`U` of the points with :math:`k \ge 0` within some distance of :math:`\bar\theta`, and :math:`H` is positive definite on it, also at :math:`k = 0`, where the law in the window is not a single point. Take :math:`U` convex and compact, and :math:`m |s|^2 \le s' H s \le M |s|^2` on it.

Infinitely many places are in the half of :math:`U` nearer to :math:`\bar\theta`. From such a place either the whole step stays in :math:`U`, or a part of it does that is at least a constant long. As the step is not cut it has :math:`k > 0` all along. By Taylor :math:`F` falls by at least :math:`r \lambda^2 / 10` for every :math:`r \le m / M` for which :math:`\theta + r s` is in :math:`U`. So :math:`r` is not halved below a constant times :math:`\min(1, 1 / |s|)`, and :math:`|s|` is bounded on :math:`U`. So each such step falls by at least a constant times :math:`\lambda^2`. :math:`F` is bounded from below, so :math:`\lambda \to 0` along them,
and :math:`G(\bar\theta) = 0`. :math:`F` is convex on :math:`k > 0` with :math:`\bar\theta` added, so :math:`\bar\theta` is a lowest point of it: :math:`F(\bar\theta) \le F(\theta^*)`. But on the line from :math:`\bar\theta` to :math:`\theta^*` :math:`F` is strictly convex, and would be below both. That cannot be, as :math:`\theta^*` is the lowest. So there is no such :math:`\bar\theta`.

*(5) The end.* As :math:`\theta \to \theta^*`, :math:`F(\theta + s) = F(\theta) - \lambda^2 / 2 + O(\lambda^3)`, a fall by more than :math:`\lambda^2 / 10`. And :math:`|s| \to 0` while :math:`k^* > 0`, so no step is cut from some place on, and the whole step is taken. Whole steps of Newton's square the distance, but for a constant. :math:`\blacksquare`

*Where there is no best answer.* The steps are taken first, and the condition is not asked. Theorem 1 does not hold anywhere on the way, as it says that there is a best answer. So the steps report nothing, and the fit goes on as before this page: the data are refused, or searched for, and the fit says that there is no finite maximum. To lose no time :math:`\varphi'` is asked for once far down, at :math:`10^{-12}` of the first tenth, where that tenth is no lower end. It rises with :math:`k`, so where it is not below 0 there is no lower end above that place, and the steps stop. A best answer below it would be left to the search.

*What rounding does.* The theorems are of exact sums. :math:`h(k)` is found to rounding, so :math:`\varphi'(k_0) < 0` can be wrong where it is all but 0. Then it is not known that the climb arrives, but what is reported where it ends is by Theorem 1 all the same. The variances of narrow windows and of far tails are small differences, and have to be summed as such. The gap is not reported below the rounding of the log-likelihood, and that is worked out a second time by the family's own functions.

*What is not in here.* Units still running, found failed by an age or between two, together with windows: the log-likelihood is not concave then.

References
----------

- Boyd, S. and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Nesterov, Y. and Nemirovskii, A. (1994). *Interior-Point Polynomial Algorithms in Convex Programming*. SIAM.
