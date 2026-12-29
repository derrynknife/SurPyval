:orphan:

The Weibull Regression Without a Search
=======================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* A Weibull regression, as proportional hazards or as accelerated failure time, has one peak at most: in the right unknowns minus its log-likelihood is convex, for units found failed at a known age, by an age or between two, and for units still running. Newton's steps on all the unknowns together, halved while they do not go down enough, end at that peak from any start
(Theorems 1 and 2). And one look at the data, from wherever the steps are, says how far off the peak can be, in log-likelihood and in standard errors (Theorem 3). That is what the search is stopped by and what the fit reports. No unit has a truncation here.

*What is known already.* That these likelihoods are concave in these unknowns is known: Olsen (1978) for the Tobit model, Pratt (1981) for grouped and censored data, Burridge (1981) for the regression of log lifetimes. So are Newton's steps with halving (Boyd and Vandenberghe 2004, 9.5). Bounds on a convex function from a third slope that is at most a multiple of the second are used for the logistic regression by Bach (2010) and
in general by Sun and Tran-Dinh (2019). Which data have a peak at all is Theorem 1 of ``regressions``, and that there is one at most and that a climb gets there are its Theorems 2 and 4, for more families. This page needs a peak where it says so, and Theorem 3 proves it for the data in hand.

The unknowns
------------

Unit :math:`i` has the log age :math:`y_i`, the covariates :math:`z_i` and the count or weight :math:`n_i > 0`. The cumulative hazard of a Weibull regression at the log age :math:`y` is :math:`e^{\eta}` with

.. math:: \eta = b y + a + g' z , \qquad b > 0 .

:math:`b` is the shape and :math:`a = - b \log \alpha`. In proportional hazards :math:`g` are the coefficients, and in accelerated failure time :math:`g` is :math:`b` times the coefficients. Both are one-to-one, so the two models have one likelihood, and its peaks in :math:`\theta = (b, a, g)` are its peaks. With the row :math:`r = (y, 1, z)`, :math:`\eta = r' \theta`: it is linear in :math:`\theta`.

Let :math:`F(\theta)` be minus the log-likelihood, without what does not hang on :math:`\theta`. Let :math:`q(v) = - \log (1 - e^{-z})` with :math:`z = e^v`. A unit adds :math:`n` times

- *failed at a known age:* :math:`e^\eta - \eta - \log b`;
- *still running:* :math:`e^\eta`;
- *failed by an age:* :math:`q(\eta)`;
- *failed between two ages,* with :math:`\eta_1 < \eta_2` there and :math:`D = \eta_2 - \eta_1 = b \tau`: :math:`- \log (e^{-e^{\eta_1}} - e^{-e^{\eta_2}}) = e^{\eta_1} + q(w)`, :math:`w = \log (e^{\eta_2} - e^{\eta_1})`.

**Lemma 1.** *Let* :math:`\epsilon = z / (e^z - 1)`. *Then* :math:`q' = - \epsilon`, :math:`q'' = \epsilon (z + \epsilon - 1) > 0`, *and* :math:`- z \, q'' \le q''' \le q''`.

*Proof.* The slope of :math:`\epsilon` in :math:`v` is :math:`\epsilon (1 - z - \epsilon)`. So :math:`q''' = - \epsilon [ (z + \epsilon - 1)(z + 2 \epsilon - 1) - z ]`, and

.. math:: \frac{q'''}{q''} = 1 - (z + 2 \epsilon) + \frac{z}{z + \epsilon - 1} .

:math:`1 - z / 2 < \epsilon < 1`: the right side is :math:`e^z > 1 + z`; the left one, times :math:`e^z - 1`, is :math:`(1 - z/2) (e^z - 1) < z`, in which the coefficient of :math:`z^k` on the left is 1 for :math:`k = 1` and :math:`1 / k! - 1 / (2 (k - 1)!)` for :math:`k \ge 2`: 0 for 2 and below 0 from 3 on. So :math:`z / 2 < z + \epsilon - 1 < z`, which gives :math:`q'' > 0`, and that the last term is between 1 and 2. And :math:`z + 2 \epsilon` is above 2 and below :math:`z + 2`. So the
ratio is at least :math:`1 - (z + 2) + 1 = - z` and at most :math:`1 - 2 + 2 = 1`. :math:`\blacksquare`

**Lemma 2.** *Along a line on which* :math:`\eta_1` *and* :math:`D` *have the slopes* :math:`\eta_1'` *and* :math:`D'`, *the term of a unit that failed between two ages has the second slope*

.. math:: e^{\eta_1} \eta_1'^2 + q''(w) \, w'^2 + \epsilon(w) \, V(D) \, D'^2 , \qquad w' = \eta_1' + \frac{D'}{1 - e^{-D}} , \qquad V(D) = \frac{1}{4 \sinh^2 (D / 2)} ,

*and no part of it is below 0. It is 0 only for* :math:`\eta_1' = \eta_2' = 0`. *w is concave on the line.*

*Proof.* :math:`w = \eta_1 + \log (e^D - 1)`. The first slope of :math:`\log (e^D - 1)` in :math:`D` is :math:`1 / (1 - e^{-D})` and the second :math:`- e^D / (e^D - 1)^2 = - V(D)`. So :math:`w'' = - V D'^2 \le 0`, and :math:`q'(w) w'' = \epsilon V D'^2`. :math:`\blacksquare`

One peak
--------

Say that the rows *determine the unknowns* if no direction :math:`h \ne 0` has :math:`r' h = 0` for every row :math:`r`, both of them for a unit that failed between two ages.

**Theorem 1.** :math:`F` *is convex on* :math:`b > 0`. *Where the rows determine the unknowns it is strictly convex, and has one lowest point at most. Where they do not it has none or many.*

*Proof.* Along :math:`h` each term has a second slope of at least 0: :math:`e^\eta (r' h)^2`, and :math:`h_b^2 / b^2` more for a failure at a known age; :math:`q''(\eta) (r' h)^2`, with Lemma 1; or that of Lemma 2. One of them is above 0 unless :math:`r' h = 0` for every row. If it is so for some :math:`h \ne 0`, all but :math:`- \log b` for each failure at a known age is level along :math:`h`. If there is such a failure and :math:`h_b \ne 0`, :math:`F` has no lowest point, as :math:`b` can go to
infinity along :math:`h` or :math:`- h`. Else :math:`F` is level along :math:`h`. :math:`\blacksquare`

Newton's steps
--------------

Let :math:`G` be the slope of :math:`F` at :math:`\theta`, :math:`H` the matrix of its second slopes, :math:`h = - H^{-1} G` and :math:`\lambda = \sqrt{G' H^{-1} G}`. The step goes to :math:`\theta + s h`. :math:`s` is 1 at first, or 0.9 of what would bring :math:`b` to 0 where the whole step goes that far, and is halved until :math:`F` falls by at least :math:`s \lambda^2 / 10`.

**Theorem 2.** *Let the rows determine the unknowns, let* :math:`F` *have a lowest point* :math:`\theta^*`, *and let some unit have failed at a known age or between two. Then from any start with* :math:`b > 0` *the steps go to* :math:`\theta^*`. *From some step on* :math:`s = 1`, *and each distance to* :math:`\theta^*` *is then at most a constant times the square of the one before.*

*Proof.* Let :math:`K` be the points with :math:`F` not above that of the start. :math:`F` is strictly convex and has a lowest point, so :math:`K` is bounded. It is closed: a sequence in it cannot go to :math:`b = 0`, as there the term of a known age, :math:`e^\eta - \eta - \log b \ge 1 - \log b`, goes to infinity, and so does that of a unit between two ages: as :math:`D \to 0` in the bounded set, :math:`w \to - \infty` and :math:`q(w) \to \infty`. All other terms are at least 0. So
:math:`K` is compact, and :math:`m I \le H \le M I` on it for some :math:`0 < m \le M`.

From a point of :math:`K` let :math:`s_1` be the first :math:`s > 0` with :math:`F(\theta + s h) = F(\theta)`. There is one with :math:`b > 0`, or :math:`F` would be below its start all the way out of :math:`K`. Up to there the way is in :math:`K`, and the second slope along it is at most :math:`M |h|^2 \le (M / m) \lambda^2`. So :math:`F(\theta + s h) \le F(\theta) - s \lambda^2 + s^2 (M / m) \lambda^2 / 2`. For :math:`s \le m / M` that is a fall by at least :math:`s \lambda^2 / 2`, so :math:`s_1 > m / M`, and
:math:`b` is above 0 as far as that. So the :math:`s` that is taken is at least :math:`0.45 \, m / M`, and :math:`F` falls by at least :math:`0.045 \, (m / M) \lambda^2 \ge 0.045 \, (m / M^2) |G|^2` (known: Boyd and Vandenberghe 2004, 9.5.3). :math:`F` has a lowest value, so :math:`G \to 0`, and :math:`\theta^*` is the only point of :math:`K` with :math:`G = 0`. As :math:`\theta \to \theta^*`, :math:`F(\theta + h) = F(\theta) - \lambda^2 / 2 + O(\lambda^3)`, which is a
fall by more than :math:`\lambda^2 / 10`, so :math:`s = 1`. And whole steps of Newton's square the distance, but for a constant, as :math:`H` has continuous slopes. :math:`\blacksquare`

How far off, from one look
--------------------------

Let :math:`\bar H` be :math:`H` without the parts :math:`n \, q''(w) \, w'^2` of the units that failed between two ages. It is a sum of parts of one kind: a weight times the square of a linear function of the direction. Let :math:`\bar H` be positive definite. For a row :math:`r` let :math:`\kappa(r) = \sqrt{r' \bar H^{-1} r}`: how far :math:`r' \theta` can go in a move of the length 1, with lengths measured by :math:`|h| = \sqrt{h' \bar H h}`. Let :math:`\sigma = \sqrt{(\bar H^{-1})_{bb}} / b`,
and for a unit that failed between two ages let :math:`r_w` be the row with :math:`w' = r_w' h`: that of :math:`\eta_1` with :math:`\tau / (1 - e^{-D})` added to its :math:`y`. Let :math:`\Lambda` be the largest of

- :math:`2 \sigma`;
- :math:`\kappa(r)` for the units that failed at a known age or are still running, and for the first row of those that failed between two ages;
- :math:`\max (1, 1.72 z) \, \kappa(r)` for the units that failed by an age;
- :math:`(2 + D) \, \sigma + 1.72 \, z_w \, \kappa(r_w)` for the units that failed between two, :math:`z_w = e^w`;

and let :math:`T` be :math:`1 / \kappa` for the largest :math:`\kappa(r)` of the units that failed by an age and :math:`\kappa(r_w)` of those between two (infinite if there are none).

**Theorem 3.** *Let* :math:`\bar\lambda = \sqrt{G' \bar H^{-1} G}`, :math:`u = \bar\lambda \Lambda \le \frac12` *and* :math:`t^* = - \log (1 - u) / \Lambda \le T`. *Then* :math:`F` *has exactly one lowest point* :math:`\theta^*`. *And*

.. math:: F(\theta) - F(\theta^*) \le \frac{u + (1 - u) \log (1 - u)}{\Lambda^2} , \qquad |\theta^* - \theta| \le t^* .

*The first is* :math:`\bar\lambda^2 (\frac12 + \frac{u}{6} + \frac{u^2}{12} + \dots)`. *The second says that each unknown is within* :math:`t^*` *times* :math:`\sqrt{(\bar H^{-1})_{jj}}` *of its best value, which with* :math:`\bar H = H` *is* :math:`t^*` *standard errors.*

*Proof.* Let :math:`|h| = 1` and look at :math:`f(t) = F(\theta + t h)` for :math:`0 \le t \le t^*`. First, :math:`b` stays above 0: it falls by at most :math:`t^* \sigma b`, and :math:`t^* \sigma \le \frac12 t^* \Lambda = - \frac12 \log (1 - u) \le \frac12 \log 2 < 1`.

*(1) No part of* :math:`\bar H` *falls faster than* :math:`e^{- \Lambda t}`: *for every one,* :math:`\log` *of its weight at* :math:`t` *is at least that at 0 less* :math:`\Lambda t`.

- The weight :math:`e^\eta` changes by the factor :math:`e^{t r' h}`, and :math:`|r' h| \le \kappa(r)`.
- The weight :math:`1 / b^2`: with :math:`x = t h_b / b`, :math:`|x| \le \sigma t`, it changes by :math:`(1 + x)^{-2} \ge e^{- 2 |x|}`.
- The weight :math:`q''(v)`, :math:`v` moving by :math:`d = t r' h`, :math:`|d| \le t^* \kappa(r) \le 1`. By Lemma 1 its log falls by at most :math:`|d|` for :math:`d < 0`. For :math:`d > 0` it falls by at most :math:`\int_0^d z e^s ds = z (e^d - 1) \le z (e - 1) d`, as :math:`(e^d - 1) / d` rises. :math:`e - 1 < 1.72`.
- The weight :math:`\epsilon(w) V(D)` of :math:`\tau^2 h_b^2`. The log of :math:`\epsilon` has the slope :math:`1 - z - \epsilon`, between :math:`-z` and 0, so it falls only where :math:`w` rises. By Lemma 2 :math:`w` is concave on the line, so it rises by at most :math:`d = t \, |r_w' h| \le 1`, and the log of :math:`\epsilon` falls by at most :math:`z_w (e^d - 1) \le 1.72 \, z_w \kappa(r_w) t`. :math:`V` falls only where :math:`D` rises, to :math:`D (1 + x)`, :math:`0 \le x \le \sigma t`. The slope of its log in :math:`x` is :math:`- D \coth (D (1 + x) / 2)`. As
  :math:`s \coth s \le 1 + s`, that is at least :math:`- (2 + D (1 + x)) / (1 + x) \ge - (2 + D)`. So the log of :math:`V` falls by at most :math:`(2 + D) \sigma t`.

*(2)* The parts of :math:`H` that were left out are at least 0 everywhere. So :math:`f''(t) \ge e^{- \Lambda t} h' \bar H h = e^{- \Lambda t}`, and :math:`f'(0) = G' h \ge - \bar\lambda`. So

.. math:: f'(t) \ge - \bar\lambda + \frac{1 - e^{- \Lambda t}}{\Lambda} , \qquad f(t) \ge f(0) - \bar\lambda t + \frac{e^{- \Lambda t} + \Lambda t - 1}{\Lambda^2} .

The bound on the slope is 0 at :math:`t^*`, where :math:`e^{- \Lambda t^*} = 1 - u`. There the bound on :math:`f` is lowest, and is :math:`f(0)` less the number of the theorem. Beyond :math:`t^*` :math:`f' \ge f'(t^*) \ge 0`, as :math:`f` is convex as far as :math:`b > 0`. So :math:`F` is nowhere lower than :math:`F(\theta)` less that number.

*(3)* On the ball :math:`|\theta' - \theta| \le t^*`, which is compact and has :math:`b > 0`, :math:`F` has a lowest point, and by (2) nothing outside is lower than the best on its edge. So it is lowest of all. In the ball :math:`H \ge \bar H e^{- \Lambda t^*}` is positive definite, at the lowest point too, also if that is on the edge. So :math:`F` is strictly convex next to it, and a second lowest point anywhere would make :math:`F` level on the line between the two. :math:`\blacksquare`

*What it is worth.* Each step near the end squares :math:`\bar\lambda`, but for a constant, and :math:`\Lambda` hardly changes, so the condition holds a step or two before the steps end. The bound is as sharp as can be there: with :math:`u` small it is the gain of Newton's step itself. It fails where it has to. Where a coefficient runs off, :math:`F` falls as :math:`e^{-t}` along the way, for which :math:`\bar\lambda \Lambda = 1` everywhere: no point on the way ever passes for a peak.

*What rounding does.* The theorem is of exact sums. The code asks more of the numbers than it does: the unknowns are taken with the log ages about their middle and in units of their spread, and with sums of the covariates that are at right angles, so that a covariate far from 0, large, or nearly equal to another costs no digits; where the unknowns are told apart by less than one part in :math:`10^5` of their own length (the square root of :math:`10^{-10}`) no answer is given, and the fit is searched for. The gap
reported is not below the rounding of the log-likelihood, and that is worked out a second time, by the family's own functions, and has to agree.

*What is not in here.* A truncation: with one the term of its window is not convex. A unit still running at the age 0 says nothing and is left out. Where no unit is known to have failed at an age or between two, the best :math:`b` can be 0, which Theorem 2 leaves out, and the fit is searched for. Covariates that only name groups, with one equation for the shape, are not treated apart.

References
----------

- Bach, F. (2010). Self-concordant analysis for logistic regression. *Electronic Journal of Statistics* 4, 384-414.
- Boyd, S. and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Burridge, J. (1981). A note on maximum likelihood estimation for regression models using grouped data. *Journal of the Royal Statistical Society, Series B* 43, 41-45.
- Olsen, R. J. (1978). Note on the uniqueness of the maximum likelihood estimator for the Tobit model. *Econometrica* 46, 1211-1215.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association* 76, 103-106.
- Sun, T. and Tran-Dinh, Q. (2019). Generalized self-concordant functions: a recipe for Newton-type methods. *Mathematical Programming* 178, 145-213.
