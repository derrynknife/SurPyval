:orphan:

The Logistic and the LogLogistic Without a Search
=================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemma 2; Theorems 2 and 4. In Lean with limits:
Lemma 1 (left out: the bounds on a third slope); Theorem 1 (for ``Logistic``; for
``LogLogistic``, ``AFT(LogLogistic)``, left out: that there is no lower peak; left out:
convexity is not said again: it is of the numbers of the line, `lineLogLik_concave` and
`lineLogLik_strictConcave`); Theorem 3 (left out: how fast the last steps are; left out:
the last sentence: that whole steps are taken from some step on, and how fast the
distances then fall). Everything else is worked out here, and Lean has not checked it,
also where this page calls it proven. :doc:`/What Is Proven` says what the difference
is.

.. (the end of what Lean has)

*In plain words.* The log odds of having failed by an age are a straight line in the age (a Logistic) or in its log (a LogLogistic), and in covariates if there are any. For units found failed at a known age, by an age or between two, and for units still running, minus the log-likelihood is convex in the numbers of that line. So there is one best answer at most (Theorem 1), and the data say when there is one (Theorem 2). Newton's steps, halved while they do not go
down enough, end at it from any start (Theorem 3). And one look at the data, from wherever the steps are, says how far off the best can be, and that there is one (Theorem 4). That is what the fit reports. No unit has a truncation here.

*What is known already.* That these likelihoods are concave: Pratt (1981) for grouped and censored data, Burridge (1981) for regressions. When a logistic regression has a best answer, and that separated data have none: Albert and Anderson (1984). Newton's steps for a logistic regression are its usual fit, and those with halving are in Boyd and Vandenberghe (2004), 9.5. That the slope of a function with a third slope bounded by its second says how far off the lowest point
is: Bach (2010), who has it for the logistic, and Sun and Tran-Dinh (2019). Which data without covariates have a best answer is Theorems 2 and 3 of :doc:`/Proofs That a Fit Has a Solution`. This page puts these together for all four kinds of row. Nothing on it is claimed as new.

**Checked by a machine.** Lemma 2 and Theorems 1, 2 and 4, for both laws and any covariates, are also proven in Lean, a program that checks every step of a proof, in the files of ``docs/proofs/lean`` in the source repository. So is Theorem 3, but for its last sentence, that from some step on the whole step is taken and how fast the distances then fall; and Lemma 1, with the bounds on how the second slopes change as what they come to over a whole step. The ``README.md`` there says which statement is which. What Lean checks is the mathematics, and not that the package's code does what the theorems speak of, nor its rounding.

The unknowns
------------

:math:`y` is the age, for a LogLogistic its log. With :math:`b > 0` and covariates :math:`Z` (or none)

.. math:: z = b y + a + \gamma' Z = r' \theta , \qquad \theta = (b, a, \gamma) , \quad r = (y, 1, Z) , \qquad F(z) = \frac{1}{1 + e^{-z}} , \quad S = 1 - F ,

and :math:`F(z)` is the chance of a failure by :math:`y`. A Logistic without covariates has :math:`\sigma = 1 / b` and :math:`\mu = - a / b`, a LogLogistic :math:`\beta = b` and :math:`\alpha = e^{- a / b}`: one-to-one, and smooth both ways. A unit that failed between two ages has the rows :math:`r_1` and :math:`r_2`, which differ in :math:`y` alone: with :math:`\tau = y_2 - y_1 > 0`

.. math:: D = z_2 - z_1 = b \tau > 0 .

Let :math:`G(\theta)` be minus the log-likelihood, without what does not hang on :math:`\theta`, and

.. math:: \psi(z) = - \log F(z) = \log(1 + e^{-z}) , \qquad q(D) = - \log(1 - e^{-D}) .

**Lemma 1.** *A unit with the count* :math:`n > 0` *adds* :math:`n` *times*

- *failed at a known age:* :math:`\psi(z) + \psi(-z) - \log b`;
- *still running:* :math:`\psi(-z)`; *failed by an age:* :math:`\psi(z)`;
- *failed between two ages:* :math:`\psi(z_2) + \psi(-z_1) + q(D)`.

*And* :math:`\psi'' = F S > 0` *with* :math:`|(\log \psi'')'| < 1`; :math:`q'' > 0` *with* :math:`- (1 + 2 / D) < (\log q'')' < 0`.

*Proof.* The density of :math:`y` is :math:`b F(z) S(z)`, and :math:`S(z) = F(-z)`. For the last kind, as :math:`F(z) = 1 / (1 + e^{-z})` and :math:`S(z_1) = e^{- z_1} F(z_1)`,

.. math:: F(z_2) - F(z_1) = F(z_1) F(z_2) \left( e^{-z_1} - e^{-z_2} \right) = S(z_1) F(z_2) \left( 1 - e^{-D} \right) .

:math:`\psi' = - S` and :math:`S' = - F S`, so :math:`\psi'' = F S`, the same at :math:`z` and :math:`-z`, and :math:`(\log F S)' = S - F`, between -1 and 1. :math:`q' = - 1 / (e^D - 1)` and :math:`q'' = e^D / (e^D - 1)^2 = 1 / (4 \sinh^2(D / 2))`, so :math:`(\log q'')' = - \coth(D / 2)`. This is below 0, and :math:`\coth x < 1 + 1 / x` for :math:`x > 0`, as :math:`\coth x - 1 = 2 / (e^{2x} - 1) < 1 / x`. :math:`\blacksquare`

So :math:`G` is a sum of convex functions of numbers that are linear in :math:`\theta`, each of one such number: the :math:`z`, the :math:`D`, and :math:`b`.

One best answer
---------------

Say that the rows *determine the unknowns* if :math:`h = 0` is the only direction :math:`h = (h_b, h_a, h_\gamma)` with :math:`r' h = 0` for every row, both of them for a unit that failed between two ages, and with :math:`h_b = 0` as well if a unit failed at a known age. Without covariates they do if there are two different ages among them, or a failure at a known age.

**Theorem 1.** :math:`G` *is convex on* :math:`b > 0`. *Where the rows determine the unknowns its second slopes are a positive definite matrix everywhere, it is strictly convex, and it has one lowest point at most and no other place where its slope is 0.*

*Proof.* Along :math:`h` the second slope of :math:`G` is, by Lemma 1, a sum of terms :math:`n F S (r' h)^2` over the rows, :math:`n h_b^2 / b^2` over the failures at known ages, and :math:`n q''(D) (\tau h_b)^2`. It is 0 only where each is, and then :math:`h = 0`. A convex function is lowest wherever its slope is 0, and a strictly convex one at one place at most. :math:`\blacksquare`

When there is one
-----------------

Say that a direction :math:`h \ne 0` *agrees with every row* if

- :math:`r' h = 0` for a unit that failed at a known age;
- :math:`r' h \le 0` for one still running, and :math:`r' h \ge 0` for one that failed by an age;
- :math:`r_1' h \le 0 \le r_2' h` for one that failed between two ages.

With :math:`h_b > 0` it is an age :math:`t(Z) = - (h_a + h_\gamma' Z) / h_b`, linear in the covariates, at which every unit can have failed. With :math:`h_b = 0` the covariates alone separate the rows.

**Theorem 2.** *Let the rows determine the unknowns.*

(a) *If a unit failed at a known age or between two,* :math:`G` *has a lowest point on* :math:`b > 0` *if and only if no direction with* :math:`h_b \ge 0` *agrees with every row.*

(b) *If all units are running or failed by an age,* :math:`G` *is finite and convex for every* :math:`\theta`, :math:`b \le 0` *included. It has a lowest point on* :math:`b > 0` *if and only if no direction, of any* :math:`h_b`, *agrees with every row and the one lowest point that it then has on the whole space has* :math:`b > 0`.

*Without covariates these are Theorems 2 and 3 of the page named above.*

*Proof.* Let :math:`h` agree with every row, :math:`h_b \ge 0`. Along :math:`\theta + s h`, :math:`s \ge 0`, no term of Lemma 1 rises: :math:`\psi` falls, :math:`z` stays the same for a failure at a known age, and :math:`- \log b` and :math:`q(b \tau)` do not rise with :math:`b`. So :math:`G` does not rise for ever along :math:`h` from any place with :math:`b > 0`. From a lowest point it would be level, against strict convexity. So there is none. In (b) the same holds for any
:math:`h_b`, on the whole space; and a lowest point on :math:`b > 0`, an open set, is lowest on the whole space, as :math:`G` is convex there.

Now let no such direction agree. Take places :math:`\theta_k` with :math:`|\theta_k| \to \infty` and :math:`\theta_k / |\theta_k| \to h`, :math:`|h| = 1`; in (a) :math:`h_b \ge 0`. Some row does not agree with :math:`h`. If it is a unit running, failed by an age or between two, a term :math:`\psi(z)` or :math:`\psi(-z)` of it is at least :math:`c \, |\theta_k|` from some :math:`k` on, with a :math:`c > 0`. If it is a failure at a known age, :math:`\psi(z) + \psi(-z) \ge |z| \ge c \, |\theta_k|`. All other terms are at least 0 but
for the :math:`- \log b_k \ge - \log |\theta_k|`. So :math:`G(\theta_k) \to \infty`, and the places at which :math:`G` is at most its value at some start are bounded. In (b) they are closed as well, and there is a lowest point, by strict convexity one. In (a) :math:`G \to \infty` also where :math:`b \to 0` and :math:`\theta` stays bounded, by :math:`- \log b` or by :math:`q(b \tau)`, while the other terms are at least 0. So these places are a closed and bounded part of :math:`b > 0`, and there is a lowest point.

*Without covariates.* A direction with :math:`h_b > 0` that agrees is a time :math:`t = - h_a / h_b` that explains every row. One with :math:`h_b = 0` has :math:`r' h = h_a \ne 0` for every row, and agrees only if all are running, or all failed by an age; then a late or an early enough :math:`t` explains them too. So (a) is Theorem 2 there. In (b), if :math:`h_b < 0` agrees, no unit was found failed after one that was running: the mean :math:`\bar u` of the first is then at most the mean :math:`\bar v` of the second, and Theorem 3 there says
that there is none as well. If no direction agrees, the lowest point has :math:`b > 0` exactly where :math:`\bar u > \bar v`: at the best place with :math:`b = 0` the slope of :math:`G` in :math:`b` is a number above 0 times :math:`\bar v - \bar u`, as is worked out there, and a strictly convex function has its lowest point on the side to which it falls, or there if it is level. :math:`\blacksquare`

A fit asks the questions of that page before it begins, and refuses as before. The steps are not what tells that there is no best answer.

Newton's steps
--------------

Let :math:`g` be the slope of :math:`G` at :math:`\theta`, :math:`H` the matrix of its second slopes, :math:`h = - H^{-1} g` and :math:`\lambda = \sqrt{g' H^{-1} g}`. The step goes to :math:`\theta + s h`. :math:`s` is 1 at first. If a unit failed at a known age or between two, it is 0.9 of what would bring :math:`b` to 0 where the whole step goes that far. If not, :math:`b` can go below 0 on the way. :math:`s` is halved until :math:`G` falls by at least :math:`s \lambda^2 / 10`.

**Theorem 3.** *Let the rows determine the unknowns and let* :math:`G` *have a lowest point* :math:`\theta^*` *on* :math:`b > 0`. *Then from any start with* :math:`b > 0` *the steps go to it. From some step on* :math:`s = 1`, *and each distance to* :math:`\theta^*` *is then at most a constant times the square of the one before.*

*Proof.* Let :math:`K` be the places at which :math:`G` is at most its value at the start. By the proof of Theorem 2 it is closed and bounded, in (a) a part of :math:`b > 0`, in (b) a part of the whole space. The steps stay in :math:`K`. On it :math:`H` is continuous and positive definite, so :math:`|h| \le R` for some :math:`R`. Let :math:`d > 0` be such that all places within :math:`d` of :math:`K` are still where :math:`G` is finite, let :math:`L` be the
largest and :math:`\ell > 0` the least that :math:`H` is there, over all directions of the length 1. For :math:`s R \le d`

.. math:: G(\theta + s h) \le G(\theta) - s \lambda^2 + \tfrac12 s^2 L |h|^2 \le G(\theta) - s \lambda^2 \left( 1 - \frac{s L}{2 \ell} \right) ,

as :math:`\lambda^2 = h' H h \ge \ell |h|^2`. So any :math:`s \le \min(d / R, \ell / L)` is taken. In (a) the first :math:`s` is not below :math:`\min(1, 0.9 \, d / R)`, as :math:`b` is more than :math:`d` on :math:`K`. So :math:`s` has a lower bound :math:`s_0 > 0`, and every step brings :math:`G` down by at least :math:`s_0 \lambda^2 / 10`. As :math:`G` is bounded from below on :math:`K`, :math:`\lambda \to 0`, so the slope goes to 0, and in the bounded :math:`K` only :math:`\theta^*` has the slope 0.
Near :math:`\theta^*` the whole step brings :math:`G` down by :math:`\lambda^2 / 2` but for a term in :math:`|h|^3`, so :math:`s = 1`, and Newton's steps have the last property where :math:`H` is smooth and positive definite. :math:`\blacksquare`

Why :math:`b` is let go below 0 for units that were only looked at: kept above it the steps could creep up to a place with :math:`b = 0`, where nothing holds them off.

How far off, from one look
--------------------------

Let :math:`H` be positive definite at :math:`\theta`, :math:`b > 0`, and measure lengths by :math:`|h| = \sqrt{h' H h}`. For a row let :math:`\kappa(r) = \sqrt{r' H^{-1} r}`, the most that :math:`r' h` is for :math:`|h| = 1`, and let :math:`\sigma_b = \sqrt{(H^{-1})_{bb}} / b`, the most that :math:`h_b / b` is. Let :math:`D_0` be the largest :math:`D` of the units that failed between two ages, 0 without any, and

.. math:: M = \max \left\{ \max_r \kappa(r) , \; (2 + D_0) \, \sigma_b \right\} , \qquad u = \lambda M ,

with :math:`r` over all rows, both of a unit that failed between two ages.

**Lemma 2.** *For* :math:`|h| = 1` *and* :math:`t \ge 0` *with* :math:`t \sigma_b < 1` *the second slope of* :math:`G` *along* :math:`h` *is at* :math:`\theta + t h` *at least* :math:`e^{-M t}`.

*Proof.* At :math:`t = 0` it is :math:`h' H h = 1`. It is a sum of the terms in the proof of Theorem 1, and it is enough that none falls faster. (i) :math:`F S (r' h)^2`: the log of :math:`F S` changes by at most :math:`|r' h| \, t \le \kappa(r) \, t`, by Lemma 1. (ii) :math:`h_b^2 / b^2`: with :math:`\beta = h_b / b`, :math:`|\beta| \le \sigma_b`, it is multiplied by :math:`(1 + \beta t)^{-2}`. This is at least 1 for :math:`\beta \le 0`, and at least :math:`e^{-2 \beta t}` for :math:`\beta > 0`, as :math:`1 + x \le e^x`.
(iii) :math:`q''(D) (\tau h_b)^2`: :math:`D` is multiplied by :math:`1 + \beta t`. For :math:`\beta \le 0` it falls and :math:`q''` rises. For :math:`\beta > 0` the log of :math:`q''` falls, by Lemma 1, by at most

.. math:: \int_D^{D (1 + \beta t)} \left( 1 + \frac{2}{x} \right) dx = D \beta t + 2 \log(1 + \beta t) \le (D + 2) \, \sigma_b \, t . \qquad \blacksquare

**Theorem 4.** *If* :math:`u \le 1/2`, *then* :math:`G` *has one lowest point* :math:`\theta^*` *on* :math:`b > 0`, *and with* :math:`t^* = - \log(1 - u) / M`

.. math:: 0 \le G(\theta) - G(\theta^*) \le \frac{u + (1 - u) \log(1 - u)}{u^2} \, \lambda^2 , \qquad |\theta^* - \theta| \le t^* .

*(For* :math:`u = 0` *the slope is 0,* :math:`\theta` *is the lowest point, and both are 0.)*

*Proof.* :math:`\sigma_b \le M / 2`, so :math:`t^* \sigma_b \le \tfrac12 \log 2 < 1`, and also a little beyond :math:`t^*` the places :math:`\theta + t h`, :math:`|h| = 1`, have :math:`b > 0`. The slope of :math:`G` along :math:`h` is at :math:`\theta` at least :math:`- \lambda`, so by Lemma 2 its slope at :math:`t` is at least :math:`- \lambda + (1 - e^{-M t}) / M`, which is 0 at :math:`t^*` and above 0 beyond it. So :math:`G` is higher at a :math:`t` a little beyond :math:`t^*` than at :math:`t^*`,
in every direction. The closed ball of that size about :math:`\theta` is in :math:`b > 0`, and :math:`G` has a lowest place in it. That is not on its edge, so it is a lowest point on all of :math:`b > 0`, as :math:`G` is convex. It is the only one by Theorem 1: the rows determine the unknowns, as a direction :math:`h \ne 0` along which every term there is 0 would have :math:`h' H h = 0`, and :math:`H` is positive definite. As this holds for each size beyond :math:`t^*`, it is within :math:`t^*`. And along the way to it, for :math:`0 \le t \le t^*`,

.. math:: G(\theta + t h) \ge G(\theta) - \lambda t + \frac{e^{-M t} - 1 + M t}{M^2} .

The right side is lowest at :math:`t^*`, where it is :math:`G(\theta) - \left[ u + (1 - u) \log(1 - u) \right] / M^2`. With :math:`M = u / \lambda` that is the bound. :math:`\blacksquare`

The bound is :math:`\lambda^2 / 2` times a factor between 1 and :math:`1.23` for :math:`u \le 1/2`. So a fit that ends with :math:`\lambda = 10^{-7}` is off by :math:`10^{-14}`, whatever :math:`M` is up to :math:`5 \cdot 10^6`.

Notes
-----

*Units.* A change of the unit of time, or of the columns to others that say the same, is a linear change of :math:`\theta`. It changes none of :math:`\lambda, \kappa, \sigma_b, D`, and so neither the steps nor the gap but for rounding. The steps are taken with each column on a scale with a middle of 0 and a spread of 1.

*Zeros.* For a LogLogistic with units that had failed at the age 0 the share of these splits off from the rest: Theorem 7 of ``weibull_direct_late``.

*What rounding does.* The theorems are of exact sums. On data without a best answer the condition of Theorem 4 is met nowhere, as it proves that there is one. The gap is not reported below the rounding of the log-likelihood. With :math:`D` worked out from :math:`\tau`, and not from two values of :math:`z`, a narrow range keeps its digits: :math:`F(z_2) - F(z_1)` is a difference of two nearly equal numbers, and the three terms of Lemma 1 are not.

*What is not in here.* Rows with a truncation, for which :math:`G` is a difference of convex functions and can have more than one low point.

References
----------

- Albert, A. and Anderson, J. A. (1984). On the existence of maximum likelihood estimates in logistic regression models. *Biometrika*, 71, 1-10.
- Bach, F. (2010). Self-concordant analysis for logistic regression. *Electronic Journal of Statistics*, 4, 384-414.
- Boyd, S. and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Burridge, J. (1981). A note on maximum likelihood estimation for regression models using grouped data. *Journal of the Royal Statistical Society B*, 43, 41-45.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association*, 76, 103-106.
- Sun, T. and Tran-Dinh, Q. (2019). Generalized self-concordant functions: a recipe for Newton-type methods. *Mathematical Programming*, 178, 145-213.
