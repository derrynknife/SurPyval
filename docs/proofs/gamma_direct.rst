:orphan:

The Gamma Without a Search
==========================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1 and 2; Theorems 1, 2 and 3; Corollaries 1
and 2. In Lean with limits: Lemma 3 (left out: (i): the twelve places and weights are
taken as a rule that is exact up to the degree 23 (``Rule``); that the numbers in the
program are such a rule is not shown). Everything else is worked out here, and Lean has
not checked it, also where this page calls it proven. :doc:`/What Is Proven` says what
the difference is.

.. (the end of what Lean has)

*In plain words.* A Gamma fitted to units that failed at a known age, and to units still running, is worked out directly. Where every unit failed, one equation for the shape is left, and Newton's steps from a stated start are within :math:`3 \cdot 10^{-17}` of its root, as a share of it, after five steps, whatever the data are (Theorem 1). With units still running there are two unknowns. The likelihood is not concave in
them, but it has one peak at most (:doc:`Theorem 19 <gamma_beta_gompertz>` of the page on the Gamma), and it falls without end on every way out of the range of the parameters. So a climb that gains enough at each step ends at the best answer from any start; the data that have none are told before it begins (Theorem 2). One look at the data, from where the climb ended, shows that there is a best answer
close by and how much higher the log-likelihood is there at most (Theorem 3), with what the sums for the running units can be off by allowed for (Lemma 3, Corollary 2). No unit has a truncation here.

*What is known already.* The equation for complete data and Newton's steps for it are old: Greenwood and Durand (1960), Choi and Wette (1969); Minka (2002) has faster steps. For censored data Wilk, Gnanadesikan and Huyett (1962) solve the two equations. Steps halved until they gain enough: Boyd and Vandenberghe (2004), 9.5. The number of steps in Theorem 1 with its proof, and Theorem 3, are worked out
here; that there is one peak is Theorem 19 of that page.

The unknowns
------------

The shape is :math:`k` and the rate :math:`r`; :math:`m = k / r` is the mean. The unknowns of the climb are

.. math:: \kappa = \log k , \qquad \theta = \log m .

Failures at :math:`x_i` have the counts or weights :math:`n_i > 0`, :math:`D = \sum n_i > 0`; units still running at :math:`c_j > 0` have :math:`w_j > 0`; :math:`W = D + \sum w_j`. For an age :math:`x` let

.. math:: w = \log x - \theta , \qquad e = e^w - 1 = \frac{x}{m} - 1 , \qquad P = k \, (e^w - 1 - w) \ge 0 .

Put into the density of :math:`\log x`, :math:`(r x)^k e^{- r x} / \Gamma(k)`, this gives

.. math:: \frac{e^{- P}}{N(k)} , \qquad N(k) = \int_{- \infty}^\infty e^{- P} \, dw = \Gamma(k) \, e^k k^{- k} .

So a failure adds :math:`- \log N - P - \log x` to the log-likelihood :math:`L`, and a unit still running :math:`\log T - \log N`, :math:`T` being the integral of :math:`e^{- P}` over :math:`w > \log c - \theta`.

Let :math:`\beta(k) = k (\log k - \psi(k))` and :math:`A(k) = k^2 \psi'(k) - k`. By Lemma 5 of the page on the Gamma :math:`A` falls from 1 to 1/2 as :math:`k` rises, and :math:`\psi'(k) = \int_0^\infty e^{-kt} t / (1 - e^{-t}) \, dt`. So with

.. math:: f(k) = \log k - \psi(k) = \int_0^\infty \eta(t) \, e^{- k t} \, dt , \qquad \eta(t) = \frac{1}{1 - e^{- t}} - \frac1t ,

(both sides go to 0 as :math:`k \to \infty` and have the same slope), where :math:`\eta` rises from 1/2 to 1, also :math:`\frac12 < \beta < 1`. And :math:`A = - k^2 f'(k)`.

**Lemma 1.** *The slopes of* :math:`g = - \log N - P` *at a given age* :math:`x` *are*

.. math::

    g_\kappa = \beta - P , \quad g_\theta = k e , \quad g_{\kappa \kappa} = \beta - A - P , \quad g_{\kappa \theta} = k e , \quad g_{\theta \theta} = - k (1 + e) ,

.. math:: g_{\kappa \kappa \kappa} = \beta - A - k A'(k) - P , \quad g_{\kappa \kappa \theta} = k e , \quad g_{\kappa \theta \theta} = - k (1 + e) , \quad g_{\theta \theta \theta} = k (1 + e) ,

*and* :math:`- \frac{1}{\sqrt{12}} \le k A'(k) \le 0`. *A unit still running has the slopes, by any one parameter along a line,*

.. math:: l' = E[g'] , \quad l'' = E[g''] + \text{Var}(g') , \quad l''' = E[g'''] + 3 \, \text{Cov}(g', g'') + E[(g' - E[g'])^3] ,

*the means being those of the law cut off to ages above* :math:`c`.

*Proof.* :math:`\log N = \log \Gamma(k) + k - k \log k` has the slope :math:`\psi - \log k` in :math:`k`, so :math:`- \beta` in :math:`\kappa`; and :math:`d \beta / d \kappa = \beta + k^2 f' = \beta - A`. In :math:`\kappa` the slope of :math:`P` is :math:`P`, and in :math:`\theta`, as :math:`w` falls by what :math:`\theta` rises, it is :math:`- k e`; that of :math:`e` is :math:`- (1 + e)`. The rest is these
taken again. By Lemma 5 of that page, :math:`- k A'(k) = \int_0^\infty e^{- v} v \, \frac{v}{k} \eta'(\frac{v}{k}) \, dv`, and :math:`0 < t \, \eta'(t) = \frac1t - \frac{t}{4 \sinh^2 (t / 2)}` is at most :math:`\frac1t` and, as :math:`\eta' \le \frac{1}{12}`, at most :math:`\frac{t}{12}`: so at most :math:`1 / \sqrt{12}`, and :math:`\int_0^\infty e^{- v} v \, dv = 1`. (:math:`\eta' \le \frac{1}{12}`:
:math:`\frac{1}{\sinh^2 y} \ge \frac{1}{y^2} - \frac13`.) A running unit adds the log of the integral of :math:`e^g` over the logs of the ages above :math:`c`, a range that does not move, so its slopes are the first three cumulants of :math:`e^{g(\tau + h) - g(\tau)}`. :math:`\blacksquare`

Every unit failed
-----------------

Let :math:`\bar x` be the mean of the failures and :math:`s = \log \bar x - \overline{\log x}`. :math:`s \ge 0`, and it is 0 only where all are at one age: then no Gamma is the best, as a law ever closer about that age is ever more likely.

**Theorem 1.** *Let every unit have failed, at two different ages at least. The best Gamma has the mean* :math:`\bar x` *and the one shape* :math:`k^*` *with* :math:`f(k^*) = s`. *Let* :math:`g(u) = f(1/u)`, :math:`u_0 = 2 s` *and*

.. math:: u_{j + 1} = u_j - \frac{g(u_j) - s}{g'(u_j)} , \qquad g'(u) = A(1 / u) .

*Then* :math:`u_0 \ge u_1 \ge u_2 \ge \dots \ge u^* = 1 / k^*`: *the steps never pass the root. And* :math:`e_j = u_j / u^* - 1` *has*

.. math:: e_0 \le 1 , \qquad e_{j + 1} \le 0.289 \, e_j^2 ,

*so* :math:`e_1, \dots, e_5` *are at most 0.29, 0.025,* :math:`1.8 \cdot 10^{-4}`, :math:`9 \cdot 10^{-9}` *and* :math:`3 \cdot 10^{-17}`. *At any* :math:`u \ge u^*` *let* :math:`\delta = g(u) - s \ge 0`. *If* :math:`2 \delta < u`, *the log-likelihood with the shape* :math:`1 / u` *and the mean* :math:`\bar x` *is below the highest by at most*

.. math:: \frac{2 D \, \delta^2}{u \, (u - 2 \delta)} .

*Proof.* For a given :math:`k` the sum of :math:`k e_i` is 0 at :math:`m = \bar x` alone, above 0 for a smaller and below 0 for a larger :math:`m`. There :math:`L` is :math:`- D \log N(k) - D k s` and what does not hang on :math:`k`, with the slope :math:`D (f(k) - s)`. :math:`f` falls from infinity to 0, so this is above 0 up to :math:`k^*` and below 0 from there.

:math:`g' = A(1/u)` is between 1/2 and 1 and rises with :math:`u`, by Lemma 5 of that page. So :math:`g` rises, is convex, and :math:`g(0) = 0`; :math:`\frac{u}{2} \le g(u) \le u`. From the first :math:`u^* \le 2 s = u_0`, and from the second :math:`u^* \ge s`, so :math:`e_0 \le 1`. From a point at or above the root of a convex function that rises, Newton's step goes down and does not pass
the root. By Taylor's formula

.. math:: u_{j + 1} - u^* = \frac{g''(\xi)}{2 g'(u_j)} (u_j - u^*)^2 , \qquad u^* \le \xi \le u_j .

:math:`g' \ge \frac12`, and :math:`u^* g''(\xi) \le \xi g''(\xi) = - k A'(k) \le 1 / \sqrt{12} < 0.289` at :math:`k = 1 / \xi` (Lemma 1). That is the bound on :math:`e_{j+1}`.

The slope of :math:`g` is at least 1/2, so :math:`u - u^* \le 2 \delta` and :math:`k^* - k = \frac1{u^*} - \frac1u \le \frac{2 \delta}{u (u - 2 \delta)}`. Between :math:`k` and :math:`k^*` the slope :math:`D (f - s)` is between 0 and :math:`D \delta`. :math:`\blacksquare`

This case is well known; the only news is that the number of steps has a limit that holds for all data.

Units still running
-------------------

**Theorem 2.** *Let one unit at least have failed. (i) There is a best Gamma exactly where the failures are at two different ages or more, or where some unit is still running at an age later than theirs. Then* :math:`L \to - \infty` *wherever* :math:`(\kappa, \theta)` *leaves every bounded set, and* :math:`L` *has one point with no slope,* :math:`z^*`, *the best answer; the second slopes there are those of
a strict peak.*

*(ii) Let there be a best answer. From any start let each step be taken so. Let* :math:`G` *be the slope of* :math:`L`, :math:`H` *minus the matrix of its second slopes, and* :math:`J = W \, \text{diag}(A, k)`. *Let* :math:`w_1, w_2` *and* :math:`V` *be the eigenvalues and the eigenvectors of* :math:`J^{-1/2} H J^{-1/2}`, *let* :math:`M` *be the matrix with the same eigenvectors and the eigenvalues*
:math:`\max(|w_i|, 10^{-9})`, *put back on the scale of* :math:`H`, *and let* :math:`h = M^{-1} G`, :math:`\lambda^2 = G' h`. *The step is* :math:`t h`, *where* :math:`t` *is 1, or less where one of the unknowns would move by more than 2, and is halved until* :math:`L` *has gained* :math:`t \lambda^2 / 10` *at least. Then the steps go to* :math:`z^*`. *Where the* :math:`w_i` *at* :math:`z^*` *are
above* :math:`10^{-9}`, *from some step on* :math:`t = 1`, :math:`M = H`, *and each distance to* :math:`z^*` *is at most a constant times the square of the one before.*

*Proof.* *(i)* Failures at one age :math:`a` and all others running at :math:`a` at most: the age :math:`a` explains every row, and there is no best answer (Theorem 1 of the page on the Gamma). Otherwise none explains every row, and Theorem 2 *(i)* of that page has the best answer; its proof shows that :math:`L \to - \infty` on every way out of the open quadrant of :math:`(k, r)`, and
these are the ways out of the plane of :math:`(\kappa, \theta)`. At the highest value the slope is zero. By Theorem 19 there is no other such point. By its proof (Lemma 8) the second slope of :math:`L` there along every direction :math:`(1, s)` in :math:`(k, \log r)` is below 0, and along :math:`\log r` alone too; where the slope is zero the second slopes in other unknowns are those with
the directions changed.

*(ii)* The points with :math:`L \ge L(\text{start})` are a closed and bounded set :math:`K`, by *(i)*, and the steps stay in it. On the bounded set of the points within 3 of :math:`K` the slopes are continuous and bounded, :math:`A` and :math:`k` are between two numbers above 0, and so are the eigenvalues of :math:`M`. So :math:`c_1 |G| \le |h| \le c_2 |G|` and :math:`\lambda^2 \ge c_3
|G|^2`. A step :math:`t h` with a small :math:`t` gains at least :math:`t \lambda^2 - c_4 t^2 |h|^2`, which is above :math:`t \lambda^2 / 10` for :math:`t` below some :math:`t_0 > 0`; so no :math:`t` that is used is below :math:`t_0 / 2`, or below 2 over the largest move of :math:`h`, which is bounded too. Each step gains :math:`c_5 |G|^2` at least, and :math:`L` is bounded on :math:`K`: so :math:`G \to
0`. Every limit of a part of the steps is in :math:`K` and has no slope, so it is :math:`z^*`; so the steps go there. Near :math:`z^*` the :math:`w_i` are above :math:`10^{-9}`, so :math:`M = H`: these are Newton's steps to a strict peak. A whole one gains :math:`\lambda^2 / 2`, but for a share of it that goes to 0, so :math:`t = 1` is taken, and the last claim is the known one. :math:`\blacksquare`

How far off, from one look
--------------------------

Let :math:`q = \max(1, k^{-1/2})`, :math:`\Pi = 1 + P` and :math:`h = \Pi^3 e^{\Pi / 100}`. For a failure let :math:`R = \Pi`. For a unit still running at :math:`c` let :math:`S = T / N` be its chance to run on so long, :math:`w_c = \log c - \theta`, and let :math:`R` be the smaller of

.. math::

    R_1 = E[h] \, e^{E[\Pi] / 100} , \qquad R_2 = \frac{e^{0.06 / S}}{S^3} \, \frac1N \int_{- \infty}^{w_c} h \, e^{- P} \, dw ,

the means in :math:`R_1` being those of the law cut off at :math:`c`. :math:`R_2` is next to nothing for a unit at an age that nearly all of its kind pass.

Lengths are measured by :math:`|h|^2 = A h_\kappa^2 + k h_\theta^2`, with :math:`A, k` those at the point looked from.

**Lemma 2.** *In a move from a point by* :math:`\tau h`, :math:`|h| = 1`, :math:`0 \le \tau \le \frac{1}{500 \, q}`, *the third slope of the log-likelihood of one unit along the line is at most* :math:`1030 \, q^3 R` *in size.*

*Proof.* Write :math:`a = h_\kappa`, :math:`b = \sqrt k h_\theta`, so that :math:`|a| \le \sqrt 2` and :math:`|b| \le 1`. A mark :math:`\tau` is for what belongs to the point on the way. :math:`k_\tau / k = e^{a \tau} \le 1.003`.

*(1)* :math:`k |e| \le 2 P + \sqrt{2 k P}`. For :math:`e > 0`, :math:`P / k = e - \log(1 + e) \ge \frac{e^2}{2 (1 + e)}` (at 0 both are 0, and the slopes are :math:`\frac{e}{1 + e}` and :math:`\frac{e (2 + e)}{2 (1 + e)^2}`), so :math:`e` is at most the root :math:`\frac Pk + \sqrt{\frac{P^2}{k^2} + \frac{2P}{k}}`. For :math:`e < 0`, :math:`P / k \ge e^2 / 2`. Also
:math:`\sqrt{2 P} \le 0.71 \, \Pi`.

*(2)* At a given age the slope of :math:`P_\tau` along the line is :math:`a P_\tau - \frac{b}{\sqrt k} k_\tau e_\tau`, of the size :math:`(1.42 + 2 q + 0.72) \Pi_\tau \le 4.2 \, q \, \Pi_\tau` at most. So :math:`\Pi_\tau` is within a factor :math:`e^{4.2 q \tau} \le 1.0085` of :math:`\Pi`, and :math:`|P_\tau - P| \le \Pi / 100`.

*(3)* With Lemma 1, :math:`|\beta - A| \le \frac12`, :math:`1 + |e| \le 1 + 2 \frac Pk + \sqrt{2 \frac Pk} \le 3.75 \, q^2 \Pi`, the slopes of :math:`g` along the line are at most

.. math:: |g'| \le 4.2 \, q \, \Pi_\tau , \qquad |g''| \le (2 + 7.8 + 3.8) \, q^2 \Pi_\tau \le 14 \, q^2 \Pi_\tau , \qquad |g'''| \le (2.9 + 16.5 + 16.2 + 3.8) \, q^3 \Pi_\tau \le 40 \, q^3 \Pi_\tau .

For a failure that is all: :math:`40 \cdot 1.0085 \le 1030`.

*(4)* For a unit still running, with means on the way, :math:`|\text{Cov}(g', g'')| \le E|g' g''| + E|g'| E|g''| \le 2 \cdot 58.8 \, q^3 E_\tau[\Pi_\tau^2]` and :math:`|E(g' - E g')^3| \le 8 E|g'|^3 \le 593 \, q^3 E_\tau[\Pi_\tau^3]`. As :math:`\Pi_\tau \ge 1`, all together with Lemma 1 is at most :math:`(40 + 353 + 593) \, q^3 E_\tau[\Pi_\tau^3] \le 986 \, q^3 E_\tau[\Pi_\tau^3]`.

*(5)* *With* :math:`R_1`. :math:`E_\tau` is the mean with the density :math:`e^{- P_\tau}` over the ages above :math:`c`, divided by its integral. By (2) :math:`e^{- P_\tau} \le e^{- P + \Pi / 100}`, and the integral is at least :math:`\int e^{- P - \Pi / 100} \ge e^{- E[\Pi] / 100} \int e^{- P}` (Jensen). So :math:`E_\tau[\Pi_\tau^3] \le 1.0085^3 R \le 1.0258 R`, and :math:`986 \cdot 1.0258 \le 1030`.

*(6)* *With* :math:`R_2`. The unit adds :math:`l = \log(1 - p)`, :math:`p` being the integral of :math:`e^g` over the ages up to :math:`c`. With :math:`E_b` for the mean by :math:`e^g` over these,

.. math:: p' = p \, E_b[g'] , \quad p'' = p \, E_b[g'' + g'^2] , \quad p''' = p \, E_b[g''' + 3 g' g'' + g'^3] ,

.. math:: l''' = - \frac{p'''}{1 - p} - \frac{3 \, p' p''}{(1 - p)^2} - \frac{2 \, p'^3}{(1 - p)^3} .

By (3) the three are at most :math:`4.2 \, q`, :math:`32 \, q^2` and :math:`291 \, q^3` times :math:`p` and the mean of :math:`\Pi_\tau`, :math:`\Pi_\tau^2` and :math:`\Pi_\tau^3`. As :math:`p \le 1`, and the products of these means are at most the mean of the cube, :math:`|l'''| \le (291 + 404 + 149) \, q^3 \, p \, E_b[\Pi_\tau^3] \, (1 - p)^{-3}`, all on the way.

There :math:`p \, E_b[\Pi_\tau^3] = \frac{1}{N_\tau} \int_b \Pi_\tau^3 e^{- P_\tau} \le \frac{1.0258}{N_\tau} \int_b h \, e^{- P}`. Over the whole line :math:`E[P] = \beta < 1`, as the mean of :math:`g_\kappa` is 0. So as in (5) :math:`N_\tau \ge e^{- 0.02} N`. And :math:`N_\tau \le e^{0.01} \int e^{- 0.99 P} = e^{0.01} N(0.99 k) \le 1.0203 \, N`, as :math:`k N(k)` rises with :math:`k`
(the slope of its log in :math:`\kappa` is :math:`1 - \beta > 0`). The mean of :math:`\Pi` beyond :math:`c` is at most :math:`2 / S`, so :math:`1 - p = T_\tau / N_\tau \ge S e^{- 0.02 / S} / 1.0203`. Together the number is at most :math:`844 \cdot 1.0258 \cdot 1.0203 \cdot 1.0203^3 \le 1030`, times :math:`R_2`. :math:`\blacksquare`

**Theorem 3.** *At a point let* :math:`G` *be the slope of* :math:`L` *and* :math:`H` *minus the matrix of its second slopes. Let* :math:`\mu` *be the least eigenvalue of* :math:`H` *on the scale of* :math:`\text{diag}(A, k)`, *and*

.. math:: \gamma = \sqrt{\frac{G_\kappa^2}{A} + \frac{G_\theta^2}{k}} , \qquad \Lambda = 1030 \, q^3 \sum n R .

*If* :math:`\mu > 0` *and* :math:`\rho = 5 \gamma / \mu` *is at most* :math:`\frac{1}{500 q}` *and* :math:`\frac{\mu}{2 \Lambda}`, *then there is a best answer, within the length* :math:`\rho`, *and* :math:`L` *is higher there by* :math:`\gamma^2 / \mu` *at most.*

*Proof.* Along a line from the point, :math:`|h| = 1`, let :math:`F(\tau) = - L`. :math:`F'(0) \ge - \gamma` and :math:`F''(0) \ge \mu`. By Lemma 2 :math:`F''(\tau) \ge \mu - \Lambda \tau \ge \frac{\mu}{2}` for :math:`\tau \le \rho`. So :math:`F(\tau) \ge F(0) - \gamma \tau + \frac{\mu}{4} \tau^2`, and at :math:`\tau = \rho` this is :math:`F(0) + \frac54 \frac{\gamma^2}{\mu}`, above :math:`F(0)` (where
:math:`\gamma = 0` the point is the answer itself). So the lowest value of :math:`F` over the points within :math:`\rho` is not at the rim: it is at a point with no slope. By Theorem 19 there is no other, and it is the best answer. The lowest value of :math:`- \gamma \tau + \frac{\mu}{4} \tau^2` is :math:`- \gamma^2 / \mu`. :math:`\blacksquare`

**Corollary 1.** *(fewer places to look at)* :math:`R_2` *rises with* :math:`w_c`. :math:`R_1` *rises with it above 0, and for* :math:`w_c \le 0` *it is at most*

.. math:: R_0 = \frac{I[h]}{I_0} \, \exp \frac{I[\Pi]}{100 \, I_0} ,

:math:`I` *being the integral with* :math:`e^{- P}` *over the whole line, and* :math:`I_0` *that of 1 from 0 on. So in Theorem 3 the* :math:`R` *of all the units still running of which the last is at* :math:`w_c` *can be replaced by the smaller of* :math:`R_2` *there and the larger of* :math:`R_0` *and, where* :math:`w_c > 0`, :math:`R_1` *there.*

*Proof.* Theorem 3 holds with a larger :math:`\Lambda`. In :math:`R_2` the integral rises and :math:`S` falls. Above 0 :math:`P` rises with :math:`w`, so the mean of a function that rises with :math:`P`, over what is beyond :math:`w_c`, rises with :math:`w_c`. For :math:`w_c \le 0` the integrals above :math:`w_c` of :math:`h` and :math:`\Pi` are at most those over the whole line, and that of 1 is at least the one above 0. :math:`\blacksquare`

The numbers are far larger than they need be. That costs nothing: where the steps end, :math:`\gamma` is some :math:`10^{-14} W`. Where :math:`\mu` is not above 0, or too small beside :math:`\gamma` or :math:`\Lambda`, the climb of Theorem 2 arrives all the same, but Theorem 3 says nothing.

The sums over the pieces
------------------------

The integrals for the running units are of :math:`e^{- P}` with :math:`1, \sigma = \beta - P, e` and their products, from :math:`w_c` on or up to it. The line is cut into pieces, by a net that has 0 among its places and by the :math:`w_c` themselves, and each piece is summed over the twelve places of Gauss. Beyond the ends of the net, where :math:`P \ge 60.5`, and on the right where :math:`P` is above that of the last
:math:`w_c` by as much, nothing is summed.

For a piece from :math:`a` to :math:`b` of the net let :math:`v = \frac{a + b}{2}`, :math:`\ell = \frac{b - a}{2}`, and for a :math:`\varrho > 1`

.. math:: X = \frac{\ell}{2} \left( \varrho + \frac1\varrho \right) , \quad Y = \frac{\ell}{2} \left( \varrho - \frac1\varrho \right) , \quad u = v + X , \quad Z = \sqrt{(|v| + X)^2 + Y^2} .

Let :math:`P_0` be the least :math:`P` on the line from :math:`v - X` to :math:`v + X`, :math:`P_1 \le P_2` those at the two ends of the piece, and

.. math::

    Q = 1 + k \min \left( \frac{Z^2}{2} \max(1, e^u) , \; e^u + 1 + Z \right) , \qquad F = \frac{\sqrt k}{q} \min \left( Z \max(1, e^u) , \; e^u + 1 \right) , \qquad M = \max(Q, F) ,

.. math:: \varepsilon(\varrho) = \frac{32}{15} \, \frac{\varrho^{-24}}{1 - \varrho^{-2}} \left( \frac{M}{1 + P_1} \right)^3 \exp \left( k e^u \min \left( 2, \frac{Y^2}{2} \right) + P_2 - P_0 + \frac{M}{100} \right) .

:math:`\varepsilon` is the largest over the pieces of the net, each with the best of some :math:`\varrho`. It is worked out for the net that is used, at the shape where the climb ends. With twelve places, and pieces of 0.4 in :math:`\sqrt{2 P}`, of 1.5 in :math:`P` where that is less, and of 1 in :math:`w` at most (longer below :math:`w = - 40`, where :math:`e^w` is nothing), it is some :math:`10^{-19}` or less.

**Lemma 3.** *Let* :math:`\varepsilon \le 10^{-6}`. *(i) Over each piece, or a shorter one inside it, the sum for* :math:`e^{- P}` *times* :math:`p` *factors out of* :math:`\sigma` *and* :math:`\sqrt k \, e / q`, :math:`p \le 2`, *is off by at most* :math:`\varepsilon` *times the integral of* :math:`\Pi^p e^{- P}` *over it, and that for* :math:`h \, e^{- P}` *by at most* :math:`\varepsilon` *times itself.*

*(ii) So for a unit still running, with the* :math:`R` *of Theorem 3 or a larger number and* :math:`\varepsilon' = \varepsilon + 10^{-20}`, *the slope is off by at most* :math:`75 \, q \, (\varepsilon' R + 10^{-20})` *in the length of* :math:`\gamma`, *and its part of* :math:`H`, *on the scale of* :math:`\text{diag}(A, k)`, *by at most* :math:`900 \, q^2 (\varepsilon' R + 10^{-20})` *as a matrix.*

*Proof.* *(i)* Every function here is entire. Let :math:`|f| \le K` on the ellipse with the half axes :math:`X, Y` about :math:`v`, whose foci are the ends of the piece. Then the Chebyshev coefficients of :math:`f` on the piece are at most :math:`2 K \varrho^{-j}` in size. Twelve places are exact up to the degree 23; the odd terms are 0 in the sum and in the integral, and an even one is at most 2 in the sum and :math:`\frac{2}{j^2 - 1}` in the integral, on the length 2. So the sum is off by at most :math:`\ell \, \frac{64}{15} K \frac{\varrho^{-24}}{1 - \varrho^{-2}}` (Trefethen 2013, Theorem 19.3).

At :math:`z = x + i y` in the rectangle about that ellipse

.. math:: \left| e^{- P(z)} \right| = e^{- P(x) + k e^x (1 - \cos y)} \le \exp \left( - P_0 + k e^u \min \left( 2, \frac{Y^2}{2} \right) \right) .

:math:`|e^z - 1 - z|` is at most :math:`\frac{|z|^2}{2} \max(1, e^x)` and :math:`e^x + 1 + |z|`, and :math:`|e^z - 1|` at most :math:`|z| \max(1, e^x)` and :math:`e^x + 1`. So :math:`|\sigma|` and :math:`|\Pi|` are at most :math:`Q` and :math:`\sqrt k |e| / q` at most :math:`F` there, and :math:`K = M^p \exp(\dots)`, for :math:`h` with :math:`p = 3` and :math:`e^{M / 100}` besides. On the piece :math:`\Pi^p e^{- P} \ge (1 + P_1)^p e^{- P_2}`, so its integral is at least
:math:`2 \ell` times that. As :math:`M \ge 1 + P_1`, the third power covers the lower ones: that is :math:`\varepsilon`. A piece inside, of the share :math:`\varsigma` of the length, has with the same :math:`\varrho` an ellipse of half axes :math:`\varsigma X, \varsigma Y`, whose centre is off by at most :math:`(1 - \varsigma) \ell \le (1 - \varsigma) X`: it is in the same rectangle, and both the error and the integral have the factor :math:`\varsigma`.

*(ii)* *What is not summed.* From a place :math:`w_1` away from 0 on, on either side, :math:`P` rises and its slope grows in size. So by the law :math:`e^{- P}` beyond :math:`w_1` the rise :math:`t = P - P(w_1)` has the density :math:`e^{- t}` times a falling function, and the mean of a rising function of it is at most that by :math:`e^{- t}`. With :math:`1 + P(w_1) + t \le (1 + P(w_1)) (1 + t)` for the powers, what is beyond :math:`t = 60.5` adds to
the integral of :math:`h` at most the share :math:`\int_{60.5}^\infty (1 + t)^3 e^{t / 100 - t} dt < 10^{-20} / 2` of :math:`h(w_1)` times that of 1. From :math:`w_1 = w_c > 0` that is a share of the integral of :math:`h`. From :math:`w_1 = 0` it is at most :math:`10^{-20} N / 2`, where the sums are over the whole line, or up to a :math:`w_c` with less than half of the law before it.

*The means.* By (1) in Lemma 2 :math:`\sqrt k |e| \le 2.71 \, q \, \Pi`, and :math:`|\sigma| \le \Pi`. Let :math:`E_p` be the mean of :math:`\Pi^p` beyond :math:`c`, or, where the sums are those up to :math:`c`, the integral of :math:`\Pi^p e^{- P}` up to there over :math:`T`; :math:`E_1^2 \le E_2`, as :math:`T` is then at least half of :math:`N` (the first is that of a law; in the second :math:`(\int \Pi)^2 \le \int 1 \int \Pi^2`). A sum over :math:`T`, both off by :math:`\varepsilon'`, is off by its two errors together, to a factor 1.001. So :math:`s = E[\sigma]` is off by at most :math:`2.01 \, \varepsilon' E_1` and
:math:`X_1 = \sqrt k E[e]` by :math:`3.72 \, q \, \varepsilon' E_1`. With :math:`A \ge \frac12` the slope is off by at most :math:`\sqrt{2 \cdot 2.01^2 + 3.72^2} \, q \, \varepsilon' E_1 \le 5 \, q \, \varepsilon' E_1`.

The entries of the unit's part of :math:`H`, on the scale of :math:`\text{diag}(1, k)`, are

.. math:: s + (E[\sigma^2] - A) - s^2 , \qquad X_1 + \sqrt k E[\sigma e] - s X_1 , \qquad (k E[e^2] - 1) - \frac{X_1}{\sqrt k} - X_1^2

with the other sign. In units of :math:`\varepsilon' E_2` the first is off by at most :math:`2.01 + 4.03 + 4.04 \le 10.1`; the second by :math:`q \, (3.72 + 3.72 + 9.18) \le 16.7 \, q`; the third by :math:`q^2 (10.4 + 3.72 + 20.3) \le 34.5 \, q^2` (the larger of the two ways to sum is taken in each). Divided by :math:`A`, :math:`\sqrt A` and 1, the root of the sum of the squares of the matrix is at most :math:`\sqrt{20.2^2 + 2 \cdot 23.7^2 + 34.5^2} \, q^2 \le 60 \, q^2`.

*By* :math:`R`. :math:`E_2 \le 14.5 \, R`: as :math:`k N(k)` rises, :math:`N(k / 2) \le 2 N(k)`, so over the whole line the mean of :math:`\Pi^2` is at most :math:`2 \max \Pi^2 e^{- P / 2} = 32 \, e^{- 3/2} \le 7.15`. Where the sums are up to :math:`c`, half of the law or more is beyond it: :math:`E_2 \le 14.3 \le 14.3 R_1`, and :math:`E_2 \le R_2`. Where they are beyond :math:`c`, :math:`S \le \frac12`: :math:`E_2 \le R_1`; and :math:`E_2 \le 7.15 / S`, while :math:`R_2 \ge \frac{e^{0.12}}{2 S^3}`,
so :math:`E_2 \le 4 R_2`. (Whether it is half is decided by the sums themselves, which moves these numbers by a share of :math:`10^{-5}` at most.) And :math:`5 \cdot 14.5 \le 75`, :math:`60 \cdot 14.5 \le 900`. :math:`\blacksquare`

**Corollary 2.** *Let* :math:`\gamma, \mu` *be what the sums give, and* :math:`\nu = (\varepsilon + 10^{-20}) \sum n R + 10^{-20} \sum w_j`. *Theorem 3 holds with* :math:`\gamma + 75 \, q \, \nu` *in the place of* :math:`\gamma` *and* :math:`\mu - 900 \, q^2 \nu` *in that of* :math:`\mu`. *The sums for* :math:`R` *itself are too small by a share below* :math:`10^{-3}` *and* :math:`10^{-15}` *a unit at most, by which* :math:`\sum n R` *is raised.*

*Proof.* The failures need no sums. The true :math:`\gamma` is not above the first number and the true :math:`\mu` not below the second (an eigenvalue moves by no more than the matrix), and Theorem 3 holds with a larger :math:`\gamma` and a smaller :math:`\mu`. A unit before the left end of the net has no sum for :math:`R_2`, which is then below :math:`10^{-19}`. In :math:`R_1` and :math:`R_2` there are products of six such sums at most, and exponentials of :math:`E[\Pi] / 100 \le 7` and of :math:`0.06 / S`; for :math:`S < 10^{-3}` :math:`R_2` is not the smaller one. :math:`\blacksquare`

How it is worked out
--------------------

*What rounding does.* It is kept small, but not bounded here: the theorems are of exact numbers, but for the sums over the pieces. In Theorem 1 the rounding of :math:`s` goes into :math:`k` with up to twice its share, as :math:`g' \ge \frac12`. The ages are taken from the mean of the failures before their logs, :math:`x = o (1 + d)`, so that ages that agree to twelve digits keep what is left. Then :math:`s` is the mean of :math:`d - \log(1 + d)`, all of whose terms are at least 0, and with :math:`\theta` counted from :math:`\log o` the failures need :math:`D` and :math:`s` alone:

.. math:: \frac{\sum n P}{D} = k \left( s + e^{- \theta} - 1 + \theta \right) , \qquad \frac{\sum n e}{D} = e^{- \theta} - 1 .

:math:`e^w - 1 - w`, :math:`\beta`, :math:`A` and :math:`\log N` are taken from their series where the closed forms are small differences (the last three from :math:`k = 12` on, with their known expansions in :math:`1 / k`, whose error is below the first term left out).

*The units still running.* All of them need integrals of the one function :math:`e^{- P}` of :math:`w`, with 1, :math:`P`, :math:`e` and their products, from their own :math:`w_c` on. So the sums over the pieces are added up from the far end. Every term of the chance and of the mean squares is at least 0, so nothing is lost there. The net is even in :math:`\pm \sqrt{2 P}`, in which :math:`e^{- P}` is a normal curve, whatever :math:`k` is, and then in :math:`P`. No formula for a small or a large shape is needed. The second slopes are differences of these means: for a unit far out,
where :math:`P` is large and hardly spreads, some :math:`10^{-16} P^2` of :math:`E[P^2] - E[P]^2` is lost. That is a part of :math:`H` alone, not of the slope: it is next to nothing beside its place in :math:`\Lambda`, where the unit has more than :math:`1030 \, P^3`, and :math:`P` is below 600.

*A unit that nearly all of its kind outlast.* Its chance is next to 1 and its slopes next to 0, as differences of numbers near 1: with two failures among a million units their rounding would be all that is left. So where less than half of the law is before :math:`w_c`, that part is summed, from its own end, and taken from the whole. Over the whole line, with :math:`\sigma = \beta - P`,

.. math:: E[\sigma] = E[e] = E[\sigma e] = 0 , \qquad E[\sigma^2] = A , \qquad E[e^2] = \frac1k

(the means of the slopes are 0, and those of their products are minus the means of the second slopes). With :math:`B[\cdot]` for the integral with :math:`e^{- P}` before :math:`w_c`, the means beyond are so :math:`- B[\sigma] / T`, :math:`- B[e] / T`, :math:`- B[\sigma e] / T`, :math:`E[\sigma^2] - A = (A B[1] - B[\sigma^2]) / T` and :math:`k E[e^2] - 1 = (B[1] - k B[e^2]) / T`, small numbers as sums of small
numbers.

*Many units.* With a thousand units still running or more, the climb is begun on groups of them, each at its mean log age. That only chooses the start, and any start will do (Theorem 2).

*What is not in here.* Units found failed by an age or between two, truncations, an offset, a share of units that never fail, parameters held, weights in the place of counts that differ. A unit still running at the age 0 says nothing and is left out.

References
----------

- Boyd, S. and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Choi, S. C. and Wette, R. (1969). Maximum likelihood estimation of the parameters of the gamma distribution and their bias. *Technometrics* 11, 683-690.
- Greenwood, J. A. and Durand, D. (1960). Aids for fitting the gamma distribution by maximum likelihood. *Technometrics* 2, 55-65.
- Minka, T. P. (2002). Estimating a Gamma distribution. Technical report, Microsoft Research.
- Trefethen, L. N. (2013). *Approximation Theory and Approximation Practice*. SIAM.
- Wilk, M. B., Gnanadesikan, R. and Huyett, M. J. (1962). Estimation of parameters of the gamma distribution using order statistics. *Biometrika* 49, 525-545.
