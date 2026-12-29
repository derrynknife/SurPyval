:orphan:

Likelihood-Ratio Bounds Without a Search
========================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1, 2 and 3; Theorems 1, 2, 3 and 4. In Lean
with limits: Lemma 1a (left out: which equation a held parameter is (the list above the
lemma)). Everything else is worked out here, and Lean has not checked it, also where
this page calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* A likelihood-ratio bound is the furthest that a quantity goes among the members of a family that fit nearly as well as the best one. For the Weibull, the Gumbel, the GumbelLEV, the Normal, the LogNormal, the Logistic and the LogLogistic, for their regressions with an accelerated life, for the accelerated failure time of the Weibull, the LogNormal and the LogLogistic, for the proportional hazards of the Weibull and the Gumbel, for the proportional odds of the LogLogistic and the Logistic, for the distributional regressions of all of these laws with covariates on the location alone (for a Weibull and a LogLogistic on :math:`\alpha`, whose log is the location), and for the proportional hazards, the accelerated and the distributional regressions of the Exponential and the Rayleigh, which are Weibulls of one shape, those members are a convex set in the right unknowns, so in one piece; and where a unit is known to have failed at a time, or between two, the set has an end in every direction (Theorem 1). The standard value at a time is linear there, and the survival function falls with it. So its bound is where a convex set ends in one direction. From any place near that end, one line of arithmetic says how far beyond it anything in the set can be (Theorem 2). A quantile, or the location itself, is a ratio of two linear quantities, and the same line serves (Theorem 3). With a share of units that failed at once (zeros) the survival function goes by two such quantities, and its bounds are the ends of a convex figure in a plane, which is fenced in (Theorem 4). A bound is returned only where that distance was worked out and is small; how the place was found does not matter.

No unit has a truncation here and no coefficient has limits. In a regression, parameters can be held at values. Left to the searches are so: fits with a late entry or a window, with limits on coefficients, with a penalty, a known hazard ratio, an offset or a limited share, or without covariates and with a parameter held; fits that are not by maximum likelihood; regressions in which :math:`\eta` is not linear in the unknowns, such as an accelerated failure time of a family on the whole line, a life model that is not linear or is the user's own, covariates on a second parameter, additive hazards, and proportional hazards or odds of a law not named above with them; data of which no unit is known to have failed at a time or between two, where the shape is not held; zeros beside a unit of which it is not known whether it failed at 0, with none or nothing but zeros, with covariates on the spread, with a parameter held, or with lives of a law other than the Weibull, the LogNormal and the LogLogistic; densities, hazards and means; and any bound for which the number of Theorem 2, 3 or 4 was not small.

*What is known already.* That these log-likelihoods are concave: Pratt (1981) and Burridge (1981), from the theorem of Prékopa (1973), quoted here, that an integral of a log-concave function is log-concave. That a bound is the solution of the equations for a constrained extreme, to which Newton's steps go: Venzon and Moolgavkar (1988). That a multiplier bounds a constrained extreme from the far side is weak duality (Boyd and Vandenberghe 2004, 5.2), and that a ratio is maximised by a run of linear problems is Dinkelbach's (1967). Here they are put together, with a bound on what is left that needs nothing of a family but that its density is log-concave.

The unknowns
------------

The law has a density :math:`f_0` on the whole line, above 0, continuous, bounded and log-concave, with :math:`F_0` the chance to be below and :math:`S_0 = 1 - F_0`. For the Weibull and the Gumbel it is :math:`e^{v - e^v}`, for the GumbelLEV :math:`e^{-v - e^{-v}}`, for the LogNormal and the Normal the normal density, and for the LogLogistic and the Logistic :math:`e^v / (1 + e^v)^2`. Each has a second slope of its log that is below 0 everywhere.

Unit :math:`i` has the time :math:`y_i` (its log for the Weibull, the LogNormal and the LogLogistic), the covariates :math:`z_i` and the count :math:`n_i > 0`. With one over the scale :math:`b > 0`, its standard value is

.. math:: \eta_i = b y_i + a + g' z_i .

The location at the covariates :math:`z` is :math:`- (a + g'z) / b`. In an accelerated regression the coefficients, and those of a life model that is linear in them on this scale, are :math:`g / b` but for their signs; in the proportional hazards of a Weibull or a Gumbel they are :math:`g`, as :math:`\eta` is the log of the cumulative hazard there, to which a factor :math:`e^{\beta'z}` adds :math:`\beta'z`. In the proportional odds of a LogLogistic or a Logistic :math:`\eta` is the log of the odds of having failed; the factor :math:`e^{\beta'z}` is on the odds of having survived, so the coefficients are :math:`- g`. With covariates on the location alone of a distributional regression, :math:`\mu - \beta'z` or the same of the log of a scale, they are :math:`g / b`, as in the accelerated one. (A life that has the factor :math:`s^k` of a stress :math:`s`, as in Eyring's model, has :math:`k \log s` taken from its :math:`y`.) Write :math:`\theta = (b, a, g)`. The map from the parameters to :math:`\theta` is one-to-one, so a set of members is the same set in either. The log-likelihood :math:`\ell(\theta)` is the sum of :math:`n_i` times

- *failed at a known time:* :math:`\log f_0(\eta) + \log b`;
- *still running:* :math:`\log S_0(\eta)`;
- *found failed:* :math:`\log F_0(\eta)`;
- *failed between two times,* :math:`y` *and* :math:`y + \tau`: :math:`\log (F_0(\eta + b \tau) - F_0(\eta))`.

**Lemma 1.** :math:`\ell` *is concave on* :math:`b > 0`.

*Proof.* :math:`\eta` is linear in :math:`\theta`, and :math:`\log f_0` and :math:`\log b` are concave. The function of :math:`(u, s, h)` that is :math:`f_0(s)` for :math:`u < s < u + h` and 0 elsewhere is log-concave, as :math:`f_0` is and the set is convex. Its integral over :math:`s` is log-concave in :math:`(u, h)` (Prékopa), and that is :math:`F_0(u + h) - F_0(u)`, here at the linear :math:`u = \eta`, :math:`h = b \tau`. The same with :math:`s > u` alone, and with :math:`s < u`, gives :math:`S_0` and :math:`F_0`. :math:`\blacksquare`

Parameters that are held
------------------------

A regression's parameter can be held at a value :math:`v`. In :math:`\theta` that is one linear equation, by what the parameter is:

- the shape or the scale: :math:`b = v`, or :math:`1 / v`;
- the :math:`j`-th coefficient of proportional hazards or odds: :math:`g_j = \pm v`;
- the location, a coefficient of an accelerated life or one of a life model: :math:`g_j = \pm v b`, or :math:`a = - v b`, with :math:`v` the log where the parameter is a scale.

So the members with those values are :math:`\theta = \theta_0 + T \varphi`, with :math:`\varphi` the unknowns among :math:`b, a, g` that are left free, one column of :math:`T` for each. The Exponential is the Weibull with :math:`b = 1`, and the Rayleigh, :math:`H = (x / \sigma)^2 / 2`, that with :math:`b = 2` and :math:`\alpha = \sqrt 2 \, \sigma`: they are the first case, though their users held nothing.

**Lemma 1a.** *On that flat all of this page holds, with* :math:`\varphi` *in the place of* :math:`\theta`, :math:`\hat\theta` *the highest point on the flat, and* :math:`R` *the members on it. Where* :math:`b` *is held, Theorem 1 needs no unit that is known to have failed.*

*Proof.* A concave function is concave on a flat, so Lemma 1 holds. The standard values, :math:`b` and what is asked for are linear in :math:`\varphi` with a constant added. Lemma 2 and Theorems 2 and 3 use only that, and the tangents of :math:`\ell` on the flat. (In Theorem 3 the constants go into :math:`q` and into :math:`b` as they stand: its proof uses that :math:`Y b = q - m \cdot \theta` and not that :math:`b` is an unknown.) In Theorem 1, that :math:`b \ge b_0` on :math:`R` was shown for every :math:`\theta`, so for those on the flat; the rest is of a concave function with a highest point at which its second slopes are negative definite, now those in :math:`\varphi`. Where :math:`b` is held it has its value on all of :math:`R`, and :math:`\ell` is continuous on the whole flat, so :math:`R` is closed and :math:`b_0` is that value. Nothing else in the proof was said of the unit. :math:`\blacksquare`

The reference of the deviance is then the best fit with those values held, as it is in the searches. That a highest point is there at all is not taken from the data: Newton's steps end at one with negative definite second slopes, or nothing is solved. Covariates that are combinations of one another have no such point, but where the coefficients that the data cannot tell were set to 0 by the fit: they are then out of the problem. A location held at covariates of 0, in a search whose own covariates are about their means, is not one of the three equations, and is left to the searches.

The members that a bound allows
-------------------------------

Let :math:`\ell` (on the flat, where parameters are held) have a highest point :math:`\hat\theta`, at which the matrix of its second slopes is negative definite. A bound at a level is over the set

.. math:: R = \{ \theta : \ell(\theta) \ge \ell(\hat\theta) - d \} , \qquad d > 0 ,

with :math:`2 d` the chi-squared value of the level.

**Theorem 1.** *Let a unit be known to have failed at a time, or between two. Then for every* :math:`d` *the set R is convex, closed and bounded, and on it b is above a number that is above 0.*

*Proof.* Convex: Lemma 1. Let :math:`b \le 1`. Then :math:`\log b \le 0`, each term but one is at most :math:`n_i \log \max(1, \sup f_0)`, and the term of the unit named is at most :math:`n (\log \sup f_0 + \log b)`, or :math:`n \log(\tau b \sup f_0)`. So :math:`\ell \le C + n \log b` for all :math:`a` and :math:`g`. On :math:`R` that is at least :math:`\ell(\hat\theta) - d`, so :math:`b \ge b_0` there for a :math:`b_0` above 0 and at most 1, and as :math:`\ell` is continuous on :math:`b > 0`, :math:`R` is closed. A closed convex set that is not bounded holds a half-line from each of its points :math:`\theta`: take points of it that go to infinity, and a limit :math:`h` of the directions to them; for each :math:`t` the points at the distance :math:`t` from :math:`\theta` on the lines to them are in the set, and :math:`\theta + t h` is a limit of them. On one from :math:`\hat\theta` :math:`\ell` would be concave, with the slope 0 and a second slope below 0 at its start. So its slope is below 0 further on, it falls at least as fast from there, and leaves :math:`R`. :math:`\blacksquare`

*So nothing is open.* On a closed and bounded set a continuous function has its extremes. With such a unit, at any level, the bounds on :math:`S`, :math:`F` and :math:`H` at a time are never 0, 1 or infinite (at the start of the support, where every member has the same value, they are that value), those on a quantile or a location are finite, and those on the scale are above 0 and finite. A number printed as 0, 1 or infinite is then the nearest double. As :math:`R` is in one piece, the piece that holds the estimate is all of it.

*Where it is open.* Without such a unit, only times by which units had failed or were still running are known, and :math:`\ell` goes on to :math:`b = 0`: there :math:`\eta = a + g'z`, and the time makes no difference. Let :math:`R_0` be the points with :math:`b = 0` and :math:`\ell \ge \ell(\hat\theta) - d`. Where :math:`\ell` stays below :math:`\ell(\hat\theta) - d` on :math:`b = 0`, :math:`R_0` is empty and all of the above holds, as :math:`R` is then closed and bounded in :math:`b > 0`. Where :math:`R_0` is not empty, :math:`b` has no bound above 0, and as the time of the share :math:`p` is :math:`(q - a - g'z) / b`, :math:`q = F_0^{-1}(p)`, its upper bound is infinite if :math:`R_0` has a point with :math:`a + g'z < q`, and its lower bound is the start of the support if it has one with
:math:`a + g'z > q`. (Next to a point of :math:`R_0` there are members with a small :math:`b`: those on the lines from it to :math:`\hat\theta`, on which :math:`\ell` is concave and so not lower. And only then, but for a point with :math:`a + g'z = q` itself: members with :math:`b` going to 0 have a point of :math:`R_0` as a limit, and the sign of :math:`q - a - g'z` there is that of the time.) These data are not solved here: they are left to the searches.

How far the end can be
----------------------

Take unknowns :math:`x` that are linear in :math:`\theta`, with :math:`x = 0` at :math:`\hat\theta`, and measure :math:`\ell` from its height there: :math:`\ell(0) = 0`, and :math:`x` is in :math:`R` where :math:`\ell(x) \ge - d`. In the code :math:`\ell` falls from the top as :math:`- |x|^2 / 2`.

**Lemma 2.** *Let* :math:`x_1, \dots, x_m` *be places with* :math:`b > 0`, :math:`a_j = - \nabla \ell(x_j)` *and* :math:`e_j = \ell(x_j) + d + a_j \cdot x_j`. *Then each member of R has* :math:`a_j \cdot x \le e_j`. *Let further the* :math:`a_j` *span the space and* :math:`\sum \nu_j a_j = 0` *with all* :math:`\nu_j > 0`. *Then each* :math:`w` *is a* :math:`\sum \lambda_j a_j` *with all* :math:`\lambda_j \ge 0`, *and each member has* :math:`w \cdot x \le W(w) = \sum \lambda_j e_j`.

*Proof.* A concave function is below its tangents: :math:`- d \le \ell(x) \le \ell(x_j) - a_j \cdot (x - x_j)`. As the :math:`a_j` span the space, :math:`w = \sum \lambda^0_j a_j`, and with :math:`\lambda = \lambda^0 + t \nu` the sum is the same and, with :math:`t` large enough, no :math:`\lambda_j` is below 0. The rest is a sum of inequalities. :math:`\blacksquare`

The places are :math:`p + 1` for :math:`p` unknowns, at the corners of a simplex about the top, half of the way out again each time that the :math:`\nu_j` are not all above 0. Near the top :math:`a_j` is nearly :math:`x_j`, for which they are equal. One look at the data at each serves all the bounds of a level. The planes are a crude fence, often some times wider than :math:`R`. That is no loss: they are only asked for :math:`w` that are next to 0.

The :math:`\lambda_j` that are worked out give :math:`w` but for a rest :math:`\rho`, and :math:`\rho \cdot x \le |\rho| \varrho` is added, where no member is further from the top than :math:`\varrho`. That is had from the same planes: with :math:`W_i` the greater of the numbers for the unit direction :math:`i` and its opposite, and :math:`\epsilon` the longest of their rests, a member has :math:`|x_i| \le W_i + \epsilon |x|`, so :math:`|x| \le |W| + \sqrt p \, \epsilon |x|` and :math:`\varrho = |W| / (1 - \sqrt p \, \epsilon)`. Where :math:`\sqrt p \, \epsilon` is above a half nothing is solved.

**Theorem 2.** *Let x be a place with* :math:`b > 0`, :math:`v` *a direction,* :math:`\mu > 0` *and* :math:`r = \nabla \ell(x) + \mu v`. *Then each member* :math:`x'` *of R has*

.. math:: v \cdot x' \le v \cdot x + \frac{\ell(x) + d + W(r) - r \cdot x}{\mu} .

*And* :math:`s x`, *with* :math:`s = \min(1, d / (- \ell(x)))`, *is a member.*

*Proof.* As :math:`\ell` is below its tangent at :math:`x`, :math:`- d \le \ell(x') \le \ell(x) + (r - \mu v) \cdot (x' - x)`. So :math:`\mu v \cdot (x' - x) \le \ell(x) + d + r \cdot x' - r \cdot x`, and Lemma 2 bounds :math:`r \cdot x'`. The second: :math:`\ell(s x) \ge s \ell(x) + (1 - s) \ell(0) = s \ell(x) \ge - d`. :math:`\blacksquare`

So the end in the direction :math:`v` is between :math:`v \cdot s x` and the number of the theorem. At the end itself the slope of :math:`\ell` is along :math:`- v` and :math:`\ell = - d`, so both are the end; the code takes the :math:`\mu` for which :math:`r` is least. At the time :math:`t` and the covariates :math:`z`, :math:`\eta = b y + a + g'z` is linear in :math:`x` with a constant added, and :math:`S = S_0(\eta)` and :math:`H = - \log S_0(\eta)` fall and rise with it, :math:`F` rises. So two ends give all three. :math:`b`, the scale :math:`1 / b` and the coefficients of proportional hazards are read in the same way.

**Theorem 3.** *Let* :math:`Y(\theta) = (q - m \cdot \theta) / b`, *with m not acting on b. Let* :math:`x_0` *be a member of R,* :math:`Y_0 = Y(x_0)`, *and let* :math:`v` *be the direction of* :math:`- (Y_0 b + m \cdot \theta)`. *If every member has* :math:`v \cdot x' \le v \cdot x_0 + G` *and* :math:`b \ge b_0 > 0`, *then every member has* :math:`Y \le Y_0 + G / b_0`.

*Proof.* For a member :math:`\theta'` with :math:`b'` and :math:`Y'`, :math:`q = Y' b' + m \cdot \theta'`. So :math:`b' (Y' - Y_0) = q - Y_0 b' - m \cdot \theta'`, which is 0 at :math:`x_0` and so is :math:`v \cdot (x' - x_0) \le G`. If :math:`Y' > Y_0`, divide by :math:`b' \ge b_0`. :math:`\blacksquare`

The least :math:`Y` is the greatest :math:`- Y`, with :math:`- q` and :math:`- m`. :math:`G` is from Theorem 2, and so is :math:`b_0`, once for each level, from the direction in which :math:`b` falls. Where that comes out at 0 or below, nothing is shown of any ratio, and the search has it. The times of the shares, the location and the coefficients of an accelerated regression are such ratios (:math:`q = 0` but for the first), and the scale of a Weibull is the exponential of one.

A share that failed at once
---------------------------

Some units failed at the time 0, a share :math:`f_0` of all, and the others have lives with one of the laws above, on the log of the time. The share can have covariates :math:`w`, with coefficients of its own: :math:`l = c + h'w` is the log of the odds of having failed at 0. Of each unit it is known whether it did: no unit is only known to have failed by a time, and no range begins at 0. The covariates act on the lives through :math:`g` as before, and on nothing else.

A unit that failed at 0 adds :math:`\log F(l)` to the log-likelihood, :math:`F(l) = 1 / (1 + e^{-l})`. Any other adds :math:`\log (1 - F(l))` and, for what is known of its life, one of the terms of the list above. So

.. math:: \ell(\theta, c, h) = \ell_1(c, h) + \ell_2(\theta) ,

and both are concave, :math:`\ell_1` as :math:`\log F(l)` and :math:`\log(1 - F(l))` are concave in :math:`l`. Where :math:`\ell` has a highest point with second slopes that are negative definite, and one of the lives ended at a known time or between two, Theorem 1 holds as it stands, for the set R of the members :math:`(\theta, c, h)`: the terms of :math:`\ell_1` are at most 0. Lemma 2 and Theorems 2 and 3 are of any concave function. So the bounds on the parameters of the lives, on :math:`c` and with it on :math:`f_0`, and on :math:`h` are had as above.

The survival function at :math:`t > 0` is :math:`(1 - f_0) S_0(\eta)`, and with :math:`H_0 = - \log S_0`

.. math:: - \log S = f(l, \eta) = \log (1 + e^l) + H_0(\eta) .

Let :math:`K` be the set of the pairs :math:`(l, \eta)` of the members, at the covariates and the time asked for. It is the image of the convex, closed and bounded R under a linear map with a constant added, and so convex, closed and bounded. (At :math:`t = 0` only :math:`l` is left.)

**Lemma 3.** *f rises with each of l and* :math:`\eta` *and is convex.*

*Proof.* :math:`\log(1 + e^l)` has the slope :math:`F(l) > 0`, which rises. :math:`S_0` falls, and it is log-concave by the theorem of Prékopa, as in Lemma 1. :math:`\blacksquare`

For a direction :math:`u = (\cos \phi, \sin \phi)` let :math:`k(u)` be a number that :math:`u \cdot q` is not above for any :math:`q` in :math:`K`; Theorem 2 gives one, and a place of :math:`K` with it.

**Theorem 4.** (a) *Let* :math:`0 = \phi_0 < \dots < \phi_m = \pi / 2`, *and let* :math:`v_i` *be where the lines* :math:`u_i \cdot q = k(u_i)` *and* :math:`u_{i + 1} \cdot q = k(u_{i + 1})` *meet. Then* :math:`f(q) \le \max_i f(v_i)` *for all q in K.*

(b) *Let p be in K, with the slope* :math:`\nabla f(p) = s u'`, :math:`s > 0`, :math:`|u'| = 1`. *Then for all q in K and every direction u*

.. math:: f(q) \ge f(p) - s \left( k(-u) + u \cdot p + \max_{q' \in K} (u - u') \cdot (q' - p) \right) .

*Proof.* (a) Take :math:`q` in :math:`K`. All :math:`u_i \cdot q \le k(u_i)`. As every :math:`u_i` has no number below 0, there is a :math:`q^+` with both numbers at least those of :math:`q` for which all of these hold still and one is an equality: go from :math:`q` along :math:`(1, 1)` until the first is met. Let it be that of :math:`i`. On the line :math:`u_i \cdot q = k(u_i)`, for :math:`0 < i < m`, the number :math:`u_{i - 1} \cdot q` rises in one of its two ways, and :math:`u_{i + 1} \cdot q` in the other, as :math:`u_i` is between the two. It is :math:`v_{i - 1}` where the first reaches :math:`k(u_{i - 1})`, and :math:`v_i` where the second reaches :math:`k(u_{i + 1})`. At :math:`q^+` neither is passed. So :math:`q^+` is between :math:`v_{i - 1}` and :math:`v_i`, and as :math:`f` is convex, :math:`f(q^+) \le \max(f(v_{i - 1}), f(v_i))`. If :math:`i = 0`, the line is that of a constant first number, and :math:`q^+` is not above :math:`v_0` in the second; if :math:`i = m`, the same with the numbers changed about. :math:`f` rises with both, so :math:`f(q) \le f(q^+)`, and in these two cases at most :math:`f(v_0)` or :math:`f(v_{m - 1})`.

(b) A convex function is above its tangents: :math:`f(q) \ge f(p) + s u' \cdot (q - p)`, and :math:`u' \cdot (q - p) = u \cdot (q - p) - (u - u') \cdot (q - p) \ge - k(-u) - u \cdot p - \max_{q'} (u - u') \cdot (q' - p)`. :math:`\blacksquare`

*The greatest* :math:`f` is so between that at the best place found and that at the highest of the corners. Directions are added where a corner is above the best place, and near the end's own, until the two are next to each other: the corner of two directions that are :math:`\delta` apart is off the figure by about :math:`\delta^2`. *The least* is where the direction in which the place was found is that of the slope of :math:`f` there: in (b) :math:`u = u'` and :math:`k(-u) = - u \cdot p`. The direction is found by halving. What is left of :math:`u - u'` is taken times the size of the region, no member being further from the top than :math:`\varrho`. The ends of :math:`S`, :math:`F` and :math:`H` follow.

**Corollary.** *The time* :math:`q` *by which the share p has failed, 0 where* :math:`f_0 \ge p`, *is at most v at every member if and only if the least* :math:`f` *at v is at least* :math:`- \log(1 - p)`, *and at least v > 0 at every member if and only if the greatest* :math:`f` *at each time before v is at most that.*

*Proof.* At a member :math:`f` is continuous in the time and rises with it from :math:`- \log(1 - f_0)` on, without a bound. :math:`q \le v` if and only if :math:`f` at :math:`v` is at least :math:`- \log(1 - p)`; and :math:`q \ge v` if and only if it is at most that at each time before. :math:`\blacksquare`

So a quantile's end is a root in the time. It is given where (a) or (b) shows, next to it on either side, that it lies between. *The mean* :math:`(1 - f_0) \mu` is not had in this way: at the greatest and the least of it nothing here says that no other end is further, and the searches have it.

What the code does
------------------

*The top* is found by Newton's steps from the fit. Where the fit is lower than it by more than :math:`10^{-6}` the bounds are left to the searches. Where it is lower by less, that is added to :math:`d`, which leaves :math:`R` the members that fit as well as the level asks for, *beside the fit*.

*The steps to an end.* At :math:`x`, with :math:`h` minus the second slopes of :math:`\ell` there, the greatest :math:`v \cdot x` over the members of the quadratic with the same height, slope and second slopes is at :math:`x + h^{-1} (\nabla \ell + m v)`, :math:`m^2 = (2 (\ell(x) + d) + \nabla \ell' h^{-1} \nabla \ell) / (v' h^{-1} v)`. That is a Newton's step on the equations for the end. It is kept if the member that Theorem 2 makes of the new place is not less far out, and else shortened, after :math:`x` was brought into :math:`R`. *From within* :math:`R` *a step that is short enough is always kept, but at the end:* the quadratic at :math:`x` itself is at least :math:`- d`, so :math:`v` times the step is above 0 unless the step is 0, which it is only at the end; and if :math:`\ell(x) = - d`, the slope of :math:`\ell`
along the step :math:`u` is :math:`u' h u / 2` and above 0, so :math:`\ell` rises first. No theorem says how many steps it takes. It is three or four for most, and if after 80 looks nothing was shown, the search has the bound.

*Many units.* A look at a sample of 100,000 units takes far longer than everything else, and each end takes about three. Without covariates, and with no failure between two times, the steps are led by sums instead, from 10,000 rows of data on. Let :math:`\hat\eta_i` be the standard value of unit :math:`i` at the top and :math:`g_i(\eta)` what the unit adds to :math:`\ell`, but for the :math:`\log b` of the failures. With one unknown for the times and one for the middle, :math:`\eta_i = \hat\eta_i + u_i v + s`, and by Taylor's theorem

.. math:: g_i(\eta_i) - g_i(\hat\eta_i) = \sum_{j=1}^{J} \frac{g_i^{(j)}(\hat\eta_i)}{j!} (u_i v + s)^j + \frac{g_i^{(J+1)}(\xi_i)}{(J+1)!} (u_i v + s)^{J+1} .

So the sums :math:`\sum_i n_i g_i^{(j)}(\hat\eta_i) u_i^k` with :math:`k \le j \le J` give the polynomial for every :math:`v` and :math:`s` at once, and :math:`\log(b / \hat b)` is added as it is. The code has :math:`J = 8`. The derivatives come from one another: the slope :math:`h` of :math:`- \log S_0` is :math:`h' = h (h - \eta)` for the normal law and :math:`h' = h (1 - h)` for the logistic, and :math:`r = w / (e^w - 1)`, :math:`w = e^\eta`, that of a unit found failed under a Weibull, has :math:`r' = r (1 - w - r)`. The members that a bound allows are at a distance from the top that falls as one over the root of the number of units, and the rest with its :math:`J + 1`-th power. *How small the rest is, is not proven here, and nothing rests on it:* the steps on the polynomial only lead to a place, and Theorem 2 or 3 is then asked at that place with a look at every unit. Where that does not show the end, the steps go on from there as above. So a bound is known as well as without the sums, and each end is checked against every unit. Whether there are sums hangs on the data alone, so that a bound is the same whatever is asked for beside it.

*When a bound is given.* The steps end where the distance of Theorems 2 and 3 is below :math:`10^{-11}` of that from the estimate to the bound, or no longer falls. A bound is given if it is then below :math:`10^{-7}` of it. So "proven" is meant to that number.

*What rounding does.* The theorems are of exact sums. The logs of the units' chances are taken less those at the top, unit by unit, so that a sum of a million of them does not lose what they differ by. What is left is a few parts in the last place of each, and that, over :math:`\mu`, is added to the distance. It is an estimate and not an enclosure. The unknowns are taken with the times and covariates about their middles and at right angles; where two columns are the same but for one part in :math:`10^9`, nothing is solved. The chance of a failure between two times that are close to each other is worked out as the mean of the density, times their distance.

*Is it the model's likelihood?* The law is asked for by its class, and the model's own log-likelihood has to differ between the fit and one other member as :math:`\ell` does. That shows a penalty, a limit, or a function of the family that was replaced, for which this page says nothing.

*What is not in here.* The density, the hazard, the mean lives and the restricted means are not monotone in one linear quantity. A truncation adds a term that is not concave. Data in which no unit failed at a known time or between two, with :math:`b` free, are above. All of these are searched for as before.

References
----------

- Boyd, S. and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Burridge, J. (1981). A note on maximum likelihood estimation for regression models using grouped data. *Journal of the Royal Statistical Society, Series B* 43, 41-45.
- Dinkelbach, W. (1967). On nonlinear fractional programming. *Management Science* 13, 492-498.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association* 76, 103-106.
- Prékopa, A. (1973). On logarithmic concave measures and functions. *Acta Scientiarum Mathematicarum* 34, 335-343.
- Venzon, D. J. and Moolgavkar, S. H. (1988). A method for computing profile-likelihood-based confidence intervals. *Journal of the Royal Statistical Society, Series C* 37, 87-94.
