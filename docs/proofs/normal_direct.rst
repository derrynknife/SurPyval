:orphan:

The Normal and the LogNormal Without a Search
=============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* A Normal or a LogNormal fitted to units found failed at a known age, by an age or between two, and to units still running, has one best answer at most: in the right two unknowns minus the log-likelihood is convex (Theorem 1). Newton's steps, halved while they do not go down enough, end at it from any start (Theorem 2). And one look at the data, from wherever the steps are, says how far
off the best can be, and that there is one (Theorem 3). That is what the steps are stopped by and what the fit reports. No unit has a truncation here.

*What is known already.* That these likelihoods are concave in these unknowns: Olsen (1978) for the Tobit model, Pratt (1981) for grouped and censored data, Burridge (1981) for regressions. Newton's steps with halving: Boyd and Vandenberghe (2004), 9.5. That the slope of a function with a third slope bounded by its second says how far off the lowest point is: Bach (2010), Sun and Tran-Dinh (2019). Which data have a best answer is
Theorems 2 and 3 of :doc:`/Proofs That a Fit Has a Solution`. The bounds of Lemmas 1 and 3 with their numbers, and Theorem 3 for these likelihoods, are worked out here.

The unknowns
------------

:math:`y` is the age, for a LogNormal its log. The family is :math:`y = \mu + \sigma Z` with a standard normal :math:`Z`. With

.. math:: b = 1 / \sigma > 0 , \qquad a = \mu / \sigma , \qquad \eta = b y - a ,

the chance of a failure by :math:`y` is :math:`\Phi(\eta)`. :math:`\eta` is linear in :math:`\theta = (b, a)`, :math:`\eta = r' \theta` with the row :math:`r = (y, -1)`. The map from :math:`(\mu, \sigma)` is one-to-one and smooth both ways. Let :math:`F(\theta)` be minus the log-likelihood, without what does not hang on :math:`\theta`. With :math:`\psi(v) = - \log \Phi(v)` a unit with the count or weight :math:`n > 0` adds :math:`n` times

- *failed at a known age:* :math:`\eta^2 / 2 - \log b`;
- *still running:* :math:`\psi(- \eta)`; *failed by an age:* :math:`\psi(\eta)`;
- *failed between two ages,* :math:`\eta_1 < \eta_2` there, :math:`D = \eta_2 - \eta_1 = b \tau`: :math:`f = - \log P`, :math:`P = \Phi(\eta_2) - \Phi(\eta_1)`.

**Lemma 1.** *Let* :math:`h = \phi(v) / \Phi(v)` *and* :math:`m = v + h`. *Then* :math:`m > 0`, :math:`\psi' = - h`, :math:`0 < \psi'' = h m < 1`, :math:`0 < m' < 1` *and* :math:`- m \le (\log \psi'')' \le 0`.

*Proof.* :math:`Z` given :math:`Z < v` has the mean :math:`-h`, so :math:`U = v - Z \ge 0` has the mean :math:`m > 0`. :math:`E(Z^2) = 1 - v h` by parts, so :math:`U` has the variance :math:`s^2 = 1 - v h - h^2 = 1 - h m`, which is above 0. The slope of :math:`h` is :math:`- v h - h^2 = - h m`. So :math:`\psi'' = h m < 1` and :math:`m' = 1 - h m = s^2`, between 0 and 1. And

.. math:: (\log \psi'')' = \frac{h'}{h} + \frac{m'}{m} = - m + \frac{s^2}{m} \ge - m .

Of the units with :math:`U > u` the mean that is left, :math:`E(U - u \, | \, U > u)`, is :math:`m(v - u)`, at most :math:`m(v)`. So :math:`E(U^2) = 2 \int_0^\infty P(U > u) \, m(v - u) \, du \le 2 m \int_0^\infty P(U > u) \, du = 2 m^2`, and :math:`s^2 \le m^2`. :math:`\blacksquare`

**Lemma 2.** *For a unit that failed between two ages let* :math:`p_1 = \phi(\eta_1) / P`, :math:`p_2 = \phi(\eta_2) / P`, *and let* :math:`\bar z` *be the mean of* :math:`Z` *given* :math:`\eta_1 < Z < \eta_2`, :math:`e_1 = \bar z - \eta_1 > 0`, :math:`e_2 = \eta_2 - \bar z > 0`. *Along a line on which* :math:`\eta_1, \eta_2, D` *have the slopes* :math:`\eta_1', \eta_2', D'`

.. math:: f' = p_1 \eta_1' - p_2 \eta_2' , \qquad f'' = p_1 e_1 \, \eta_1'^2 + p_2 e_2 \, \eta_2'^2 + p_1 p_2 \, D'^2 .

*And* :math:`\bar z = p_1 - p_2`; *the variance* :math:`s^2 = 1 - p_1 e_1 - p_2 e_2` *is above 0 and at most* :math:`e_1^2` *and* :math:`e_2^2`; *and*

.. math::

    (\log p_1)' = e_1 \eta_1' - p_2 D' , \quad (\log p_2)' = - e_2 \eta_2' - p_1 D' , \quad e_1' = - s^2 \eta_1' + p_2 e_2 D' , \quad e_2' = s^2 \eta_2' + p_1 e_1 D' .

*Proof.* :math:`P' = \phi(\eta_2) \eta_2' - \phi(\eta_1) \eta_1'` gives :math:`f'`. By parts :math:`\bar z = p_1 - p_2` and :math:`E(Z^2) = 1 + \eta_1 p_1 - \eta_2 p_2`, so :math:`s^2 = 1 + \eta_1 p_1 - \eta_2 p_2 - \bar z (p_1 - p_2)`, which is what is said. :math:`(\log p_1)' = - \eta_1 \eta_1' + f' = (p_1 - \eta_1) \eta_1' - p_2 \eta_2' = (\bar z - \eta_1) \eta_1' - p_2 D'`, and
:math:`(\log p_2)' = - \eta_2 \eta_2' + f' = - (\eta_2 - \bar z) \eta_2' - p_1 D'` in the same way. Then

.. math:: f'' = p_1 (e_1 \eta_1' - p_2 D') \, \eta_1' + p_2 (e_2 \eta_2' + p_1 D') \, \eta_2' ,

in which the terms with :math:`D'` together are :math:`p_1 p_2 D'^2`. :math:`\bar z' = p_1' - p_2' = p_1 e_1 \eta_1' + p_2 e_2 \eta_2'`, and taking :math:`\eta_1'` from it, or it from :math:`\eta_2'`, gives the last two. With :math:`\eta_2` held :math:`e_1` falls as :math:`\eta_1` rises, as then :math:`e_1' = - s^2 - p_2 e_2`. So the mean that is left of :math:`Z - \eta_1` beyond any point is at most :math:`e_1`, and
:math:`s^2 \le e_1^2` as in Lemma 1; :math:`s^2 \le e_2^2` is the same seen from the other end. :math:`\blacksquare`

One best answer
---------------

Say that the rows *determine the unknowns* if there are two different ages among them (two for a unit that failed between two), or if there is a failure at a known age.

**Theorem 1.** :math:`F` *is convex on* :math:`b > 0`. *Where the rows determine the unknowns it is strictly convex, and has one lowest point at most.*

*Proof.* Along :math:`h = (h_b, h_a)` a failure at a known age has the second slope :math:`(r' h)^2 + h_b^2 / b^2`, which is 0 only for :math:`h = 0`. A unit still running or failed by an age has :math:`\psi'' \, (r' h)^2`, and one between two ages that of Lemma 2, which is 0 only where both its rows have :math:`r' h = 0`. Two different ages have :math:`y h_b - h_a = 0` together only for :math:`h = 0`. :math:`\blacksquare`

Which data have a lowest point is in Theorems 2 and 3 of the page named above. A fit asks that before it begins, and data without one are refused.

Newton's steps
--------------

Let :math:`G` be the slope of :math:`F` at :math:`\theta`, :math:`H` the matrix of its second slopes, :math:`h = - H^{-1} G` and :math:`\lambda = \sqrt{G' H^{-1} G}`. The step goes to :math:`\theta + s h`. :math:`s` is 1 at first, or 0.9 of what would bring :math:`b` to 0 where the whole step goes that far, and is halved until :math:`F` falls by at least :math:`s \lambda^2 / 10`.

**Theorem 2.** *Let* :math:`F` *have a lowest point* :math:`\theta^*`, *let the rows determine the unknowns and let some unit have failed at a known age or between two. Then from any start with* :math:`b > 0` *the steps go to* :math:`\theta^*`. *From some step on* :math:`s = 1`, *and each distance to* :math:`\theta^*` *is then at most a constant times the square of the one before.*

*Proof.* That of Theorem 2 of ``weibull_direct_regressions``. It uses that :math:`F` is strictly convex, smooth and has a lowest point, that every term is bounded from below on a bounded set, and that one goes to infinity where :math:`b \to 0` in a bounded set. The first is Theorem 1. A failure at a known age adds at least :math:`- \log b`; the other terms are at least 0. As :math:`b \to 0`, :math:`- \log b \to \infty`; and for a unit between two ages :math:`P \le D / \sqrt{2 \pi} \to 0`. :math:`\blacksquare`

How far off, from one look
--------------------------

Let :math:`H` be positive definite at :math:`\theta`, and measure lengths by :math:`|h| = \sqrt{h' H h}`. For a row let :math:`\kappa(r) = \sqrt{r' H^{-1} r}`, the most that :math:`r' h` is for :math:`|h| = 1`, and let :math:`\sigma_b = \sqrt{(H^{-1})_{bb}} / b`.

**Lemma 3.** *For a unit that failed between two ages, with the rows* :math:`r_1, r_2`, *let* :math:`M` *be the largest, at* :math:`\theta`, *of*

.. math::

    e_1 \kappa(r_1) , \quad e_2 \kappa(r_2) , \quad p_1 D \sigma_b , \quad p_2 D \sigma_b , \quad \frac{p_2 e_2}{e_1} D \sigma_b , \quad \frac{p_1 e_1}{e_2} D \sigma_b .

*In a move from* :math:`\theta` *by* :math:`t h`, :math:`|h| = 1`, :math:`12 M t \le \log 2`, *with* :math:`b > 0` *on the way, the logs of* :math:`p_1 e_1`, :math:`p_2 e_2` *and* :math:`p_1 p_2` *each fall by at most* :math:`5 M t`.

*Proof.* On the way :math:`|\eta_i'| \le \kappa(r_i)` and :math:`|D'| = \tau |h_b| \le D \sigma_b`, :math:`D` that at :math:`\theta`; these three bounds stay as they are. Let :math:`M(t)` be the largest of the six products with them and with :math:`p_i, e_i` as they are at :math:`t`. By Lemma 2 the log of :math:`p_i` changes at a rate of at most :math:`2 M(t)`. So does that of :math:`e_1`, as :math:`s^2 |\eta_1'| / e_1 \le e_1 \kappa(r_1)`, and that of
:math:`e_2`. Each of the six has at most three such factors, so its log changes at a rate of at most :math:`6 M(t)`. So :math:`M(t) \le M / (1 - 6 M t)` as long as :math:`6 M t < 1`. Each of the three weights has two factors, and its log falls by at most

.. math:: \int_0^t \frac{4 M}{1 - 6 M u} \, du = - \tfrac23 \log(1 - 6 M t) \le 5 M t ,

as :math:`- \log(1 - x) \le 1.24 \, x` up to :math:`x = \tfrac12 \log 2`. :math:`\blacksquare`

Let :math:`\Lambda` be the largest of :math:`2 \sigma_b`; of :math:`\kappa(r) \max(1, m(v) + \frac12)` for the units still running, :math:`v = - \eta`, and those failed by an age, :math:`v = \eta`; and of :math:`12 M` for those that failed between two ages.

**Theorem 3.** *Let* :math:`u = \lambda \Lambda \le \frac12` *and* :math:`t^* = - \log(1 - u) / \Lambda`. *Then* :math:`F` *has exactly one lowest point* :math:`\theta^*`. *And*

.. math:: F(\theta) - F(\theta^*) \le \frac{u + (1 - u) \log(1 - u)}{\Lambda^2} , \qquad |\theta^* - \theta| \le t^* .

*Proof.* Take :math:`|h| = 1` and :math:`0 \le t \le t^*`, so that :math:`\Lambda t \le \log 2`. :math:`b` falls by at most :math:`t \sigma_b b \le \frac12 \log 2 \; b`, so it stays above 0. :math:`H` is a sum of weights times squares of linear functions of the direction. The log of each weight falls by at most :math:`\Lambda t`:

- a failure at a known age has the weight 1 for :math:`(r' h)^2`, which stays, and :math:`1 / b^2` for :math:`h_b^2`, which changes by :math:`(1 + x)^{-2} \ge e^{- 2 |x|}`, :math:`|x| \le \sigma_b t`;
- the weight :math:`\psi''(v)`, :math:`v` moving by :math:`d`, :math:`|d| \le t \kappa(r) \le \log 2`, falls only where :math:`v` rises, by at most :math:`\int_0^d m(v + w) \, dw \le d \, m(v) + d^2 / 2 \le d \, (m(v) + \frac12)` (Lemma 1);
- the three weights of a unit between two ages: Lemma 3.

So along the line the second slope of :math:`F` is at least :math:`e^{- \Lambda t}`, and the first is at least :math:`- \lambda` at 0. The rest is steps (2) and (3) of the proof of Theorem 3 of ``weibull_direct_regressions``, word for word, with :math:`\bar H = H` and :math:`\bar \lambda = \lambda`. :math:`\blacksquare`

**Corollary 1.** (*a range with a far end*) *Let* :math:`\tilde F` *be* :math:`F` *with some units that failed between two ages taken as still running at the first, or as failed by the second. If Theorem 3 holds for* :math:`\tilde F` *at* :math:`\theta` *with the gap* :math:`g`, :math:`F` *has a lowest point, and is nowhere below* :math:`F(\theta) - g - \delta`, :math:`\delta = F(\theta) - \tilde F(\theta) \ge 0`.

*Proof.* The chance of a range is at most that of what is beyond its first age, or up to its second. So :math:`F \ge \tilde F`, and :math:`F(\theta') \ge \tilde F(\theta') \ge \tilde F(\theta) - g = F(\theta) - \delta - g`. :math:`\tilde F` is convex with one lowest point, so the points where it is not above a number are a bounded set, and so are those of :math:`F`. A unit that failed between two ages is among those of :math:`F`, or the two are the same, so :math:`F` goes to infinity where :math:`b \to 0` in a bounded set. So it has a lowest point. :math:`\blacksquare`

The numbers of Lemma 3 are far too large for a range whose second end is far out: :math:`e_2` is large, though nothing hangs on that end. The code takes a range so where the density at the end further out is below :math:`e^{-60}` of that at the other. Then :math:`\delta` is below :math:`n e^{-59}`, and so are the differences of the slopes: far below the rounding.

*What rounding does.* The theorem is of exact sums. The ages are taken from one of them, before their logs or any product, so that ages that agree to twelve digits keep what is left; and in units of their spread. :math:`m` is a small difference far below 0 and is taken from a series there; the numbers of Lemma 2 are taken from the end of the range that is nearer to the middle of the law, by a formula where that keeps its digits and by a sum over 24 places where it does not. The gap that is reported is
not below the rounding of the log-likelihood, and that is worked out a second time, by the family's own functions, and has to agree.

*What is not in here.* A truncation: with one the term of its window is not convex. Data in which no unit is known to have failed at an age or between two: the best :math:`b` can be 0, and Theorem 2 leaves them out. The steps are taken all the same; where they end, Theorem 3 says that they ended at the best, and where they do not the fit is searched for. Where every unit failed at a known age the formula for the mean and the spread stays. A LogNormal with a share of units that had failed at the age 0, the others failures and running units: the share is a formula, and the law is that of the others
(Theorem 7 of ``weibull_direct_late``, whose proof uses nothing of the Weibull).

References
----------

- Bach, F. (2010). Self-concordant analysis for logistic regression. *Electronic Journal of Statistics* 4, 384-414.
- Boyd, S. and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Burridge, J. (1981). A note on maximum likelihood estimation for regression models using grouped data. *Journal of the Royal Statistical Society, Series B* 43, 41-45.
- Olsen, R. J. (1978). Note on the uniqueness of the maximum likelihood estimator for the Tobit model. *Econometrica* 46, 1211-1215.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association* 76, 103-106.
- Sun, T. and Tran-Dinh, Q. (2019). Generalized self-concordant functions: a recipe for Newton-type methods. *Mathematical Programming* 178, 145-213.
