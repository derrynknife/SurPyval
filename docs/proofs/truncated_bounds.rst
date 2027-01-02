:orphan:

Likelihood-Ratio Bounds of a Weibull on Truncated Data
======================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* A likelihood-ratio bound is the furthest that a quantity goes among the members of a family that fit nearly as well as the best one. Where units entered late, or are in the data only because they failed by some age, those members need not be a convex set, nor in one piece. But once the quantity is held at a value, a Weibull has one number left. So the question whether any member has that value is a question about a function of one number, and the line on which that number lives can be covered: this page shows a ceiling over the log-likelihood on each piece of it (Theorem 1) and beyond the last pieces (Theorems 2 and 3). No member has the value just past the end that was found. A path of members from the estimate to just short of the end shows that the end is of the range round the estimate (Theorem 4). Where the range has no end on a side, a path to a limit of the family shows that (Theorem 5). A bound is given only where all that it needs was worked out, with every rounding counted. How the end was found does not matter.

*What is known already.* The functions of the windows are those of :doc:`/proofs/truncated`. The scheme is that of :doc:`/proofs/offset_bounds`; what is convex along the line there is not here, so its floor is replaced by a ceiling that asks for no shape.

The unknowns
------------

With :math:`b = \beta > 0` and :math:`\varphi = - \beta \log \alpha` the cumulative hazard at the age :math:`x` is :math:`H(x) = e^{\varphi + b y}`, :math:`y = \log x`; :math:`H(0) = 0` and :math:`H(\infty) = \infty`. The map from :math:`(\alpha, \beta)` to :math:`(b, \varphi)` is one-to-one and continuous both ways.

Row :math:`i` stands for :math:`n_i > 0` units. They are in the data because they failed after :math:`l_i \ge 0` and by :math:`r_i \le \infty`. Either they failed at the known age :math:`a_i`, :math:`l_i < a_i \le r_i`, or they are known to have failed after :math:`a_i` and by :math:`c_i`, :math:`l_i \le a_i < c_i \le r_i`. (A unit still running at :math:`a` has :math:`c = r`; one found failed at :math:`c` has :math:`a = l`.) With :math:`P(p, q) = e^{-H(p)} - e^{-H(q)}` the log-likelihood :math:`\ell`, less a number that is the same for every member, is the sum of :math:`n_i` times

- :math:`\log b + \varphi + b \log a_i - H(a_i) - \log P(l_i, r_i)` for the first kind,
- :math:`\log P(a_i, c_i) - \log P(l_i, r_i)` for the second, which is never above 0.

*The parts.* Let :math:`j(v) = \log((1 - e^{-v}) / v)` for :math:`v > 0`, and :math:`j(0) = 0`. For :math:`q < \infty` let :math:`D = H(q) - H(p)`. Then :math:`\log P(p, q) = - H(p) + \log D + j(D)`, and for :math:`p > 0`, with :math:`w = \log(q / p)`,

.. math:: D = H(q) (1 - e^{-b w}) , \qquad \log D = \varphi + b \log q + \log b + \log w + j(b w) ,

while for :math:`p = 0` :math:`\log D = \varphi + b \log q`. For :math:`q = \infty` :math:`\log P = - H(p)`. So

.. math:: \ell = M \log b + \sum_x Z_x (\varphi + b \log x) + \sum_x C_x H(x) + \sum_k K_k \left( j(D_k) + [p_k > 0] (j(b w_k) + \log w_k) \right) \qquad (1)

with whole numbers :math:`M, Z_x, C_x, K_k`, which are counts: :math:`C_x` is the units that entered at :math:`x` less those with :math:`a_i = x`; :math:`K_k` is the units known to have failed in the pair of ages :math:`k` less those with that window; :math:`Z_x` is the failures known to be at :math:`x` and the :math:`K` of the pairs that end there; and :math:`M` is the failures at known ages and the :math:`K` of the pairs with :math:`p > 0`. :math:`M \ge 0`: a window with :math:`l > 0` and :math:`r < \infty` takes one from a row, and every row that has one gives one, as its own range then starts above 0 and ends before infinity. In the same way :math:`\sum_x Z_x \ge 0`.

**Lemma 1.** :math:`j` *is continuous on* :math:`v \ge 0` *and falls;* :math:`v j'(v) = v / (e^v - 1) - 1` *falls from 0 to -1, and* :math:`v^2 j''(v) = 1 - v^2 e^v / (e^v - 1)^2` *rises from 0 to 1.*

*Proof.* :math:`v / (e^v - 1)` has a slope of the sign of :math:`e^v - 1 - v e^v`, which is 0 at 0 and has the slope :math:`- v e^v`. :math:`v^2 e^v / (e^v - 1)^2 = ((v/2) / \sinh(v/2))^2`, and :math:`\sinh(u) / u` rises. The limits are those of the series at 0 and of :math:`e^{-v}` at infinity. :math:`\blacksquare`

What is to be shown
-------------------

Let :math:`\hat\theta` be the estimate, :math:`\lambda = \ell(\hat\theta) - c / 2` the level, :math:`c > 0` the chi-squared value of the bound, and :math:`R` the members with :math:`\ell \ge \lambda`. For a quantity :math:`\psi`, continuous on the family, **the bound** is the end of the interval of :math:`\psi(R)` that holds :math:`\psi(\hat\theta)`: the first value, on the way out from the estimate, that the data reject. (That is what the searches and :doc:`/Trusting a Bound` mean. Two pieces of :math:`R` whose values overlap are one range of values; a piece whose values are apart from those round the estimate is not in the bound.)

**Proposition 1.** *Let* :math:`v > \psi(\hat\theta)` *and let no member with* :math:`\psi = v` *be in* :math:`R`. *Let there be a path in* :math:`R` *from* :math:`\hat\theta` *to* :math:`\theta_*`; *or paths in* :math:`R`, *the first from* :math:`\hat\theta`, *the last to* :math:`\theta_*`, *each after the first with a value of* :math:`\psi` *that the one before it has too. Then the bound is between* :math:`\psi(\theta_*)` *and* :math:`v`.

*Proof.* :math:`v` is not in :math:`\psi(R)`, so the interval of it that holds :math:`\psi(\hat\theta)` is below :math:`v`. The values of :math:`\psi` on a path are an interval, as it is connected, and intervals of which each meets the one before it make one interval. It is in :math:`\psi(R)`, and it holds :math:`\psi(\hat\theta)` and :math:`\psi(\theta_*)`. :math:`\blacksquare`

For a lower bound take :math:`- \psi`. In the code :math:`v` and :math:`\psi(\theta_*)` are each :math:`10^{-7}` of the distance of the end from the estimate past it and short of it. Distances are measured in these :math:`\psi`:

- :math:`\log H(t)` *at an age t*, of which the survival, the chance of failure and the cumulative hazard are functions that only rise or only fall. The members with the value :math:`v` are :math:`\varphi + b y = v + b (y - \log t)`, for all :math:`b > 0`;
- *the log of the age by which the share p has failed*. Those with the value :math:`\tau` have :math:`\varphi + b y = \log(- \log(1 - p)) + b (y - \tau)`, for all :math:`b > 0`. :math:`\log \alpha` is that with 0 in the place of the double log;
- :math:`\beta`: :math:`b` is held, and :math:`\varphi` is any number.

Each is a straight line in :math:`(b, \varphi)`, so along it :math:`\ell` is a function :math:`f(x)` of one number: :math:`x = b > 0` in the first two, :math:`x = \varphi` in the last.

A ceiling over a line
---------------------

**Theorem 1.** *Let f be twice differentiable on* :math:`[x_0 - h, x_0 + h]` *with* :math:`f'' \le \kappa` *there. Then on it*

.. math:: f \le f(x_0) + \max_{0 \le d \le h} \left( |f'(x_0)| d + \tfrac12 \kappa d^2 \right) .

*So the log-likelihood is below* :math:`\lambda` *all over a cell where the right side is.*

*Proof.* Taylor's theorem with the remainder of the second order. :math:`\blacksquare`

For :math:`\kappa < 0` the most is at most :math:`f'(x_0)^2 / (2 |\kappa|)`, so a cell that is centred on the highest place of the line, where :math:`f' = 0`, is settled by the value there. A cell that is not settled is cut in three, so that place stays a centre. *The second slope.* On a line :math:`b = b_0 + x b_1`, :math:`z_x = \varphi + b \log x` has a constant slope :math:`\dot z_x`, and by (1)

.. math:: f'' = - M \frac{b_1^2}{b^2} + \sum_x C_x \dot z_x^2 H(x) + \sum_k K_k \left( j''(D_k) \dot D_k^2 + j'(D_k) \ddot D_k + [p_k > 0] \, w_k^2 b_1^2 j''(b w_k) \right) ,

.. math:: \frac{\dot D}{D} = \dot z_q + \frac{w b_1}{e^{b w} - 1} , \qquad \frac{\ddot D}{D} = \dot z_q^2 + \frac{w b_1 (\dot z_q + \dot z_p)}{e^{b w} - 1} ,

as :math:`\dot D = \dot z_q H(q) - \dot z_p H(p)`, :math:`H(q) = D + H(p)`, :math:`H(p) / D = 1 / (e^{b w} - 1)` and :math:`\dot z_q - \dot z_p = w b_1`; for :math:`p = 0` the terms with :math:`w` are not there. Over a cell :math:`H`, :math:`e^{bw}` and the three functions of Lemma 1 have their ranges from the two ends of their arguments.

**Theorem 2.** *Let* :math:`x = b` *be free, with* :math:`\varphi + b \log x = v + b u_x` *and* :math:`v` *held.*

(a) *For* :math:`B > 0`, :math:`f(b) \le M \log B + \sup_{0 \le b \le B} (f(b) - M \log b)` *on* :math:`0 < b \le B`, *and* :math:`f - M \log b` *is continuous on* :math:`0 \le b \le B`.

(b) *For* :math:`b \ge B > 0`, :math:`f'(b)` *is at most the sum over the rows of* :math:`n_i` *times* :math:`s_1 + s_2 + s_3`, *each taken at B:* :math:`s_1`, *of* :math:`- H(a) + H(l)`, *is 0 if* :math:`a = l`, :math:`|u_a| H(a)` *if* :math:`u_a < 0`, *and* :math:`- (u_a H(a) - \max(u_l, 0) H(l))` *else;* :math:`s_2`, *of the window, is* :math:`\max(- u_r, 0)` *for* :math:`r < \infty` *and 0 else; and* :math:`s_3` *is* :math:`1 / B + u_a` *for a failure at a known age, 0 for a row with* :math:`c = \infty`, *and else, with* :math:`w = \log(c / a)` *and* :math:`e^{-Bw} = 0` *for* :math:`a = 0`,

.. math::
    u_c \max\left(1 - \tfrac12 H(c), 0\right) + w \frac{e^{-Bw}}{1 - e^{-Bw}} \quad (u_c \le 0), \qquad
    \frac{u_c + \max(-u_a, 0) e^{-Bw}}{1 - e^{-Bw}} \cdot \frac{D}{e^D - 1} \quad (u_c > 0) .

*So where that sum is below 0 and* :math:`f(B) < \lambda`, :math:`f < \lambda` *from B on.*

*Proof.* (a) :math:`M \ge 0`, and the other terms of (1) are continuous at :math:`b = 0` by Lemma 1, with :math:`D = 0` there for :math:`p > 0`.

(b) *First.* The slope of :math:`- H(a) + H(l)` is :math:`- u_a H(a) + u_l H(l)`, :math:`H(x) = e^{v + b u_x}`. If :math:`u_a < 0` then :math:`u_l < 0`, the second term is no more than 0, and the first falls as b grows. If :math:`u_a \ge 0`, a negative :math:`u_l` can be put to 0, and what is left, :math:`- (u_a H(a) - u_l^+ H(l))`, has the slope :math:`- (u_a^2 H(a) - (u_l^+)^2 H(l)) \le 0`.

*Second.* :math:`- \log P(l, r)` is :math:`H(l)`, counted in the first, and :math:`- \log(1 - e^{-D})`, whose slope is :math:`- \dot D / (e^D - 1)`. If :math:`u_r \ge 0` then :math:`\dot D = u_r H(r) - u_l H(l) \ge 0`, and it is at most 0. If :math:`u_r < 0`, :math:`- \dot D = |u_r| H(r) - |u_l| H(l) \le |u_r| D`, as :math:`|u_l| \ge |u_r|`, and :math:`D \le e^D - 1`.

*Third.* For a known age the slope of :math:`\log b + v + b u_a` is :math:`1 / b + u_a`. For a range it is that of :math:`\log (1 - e^{-D})`, :math:`D = H(c) - H(a)`, which is :math:`\dot D / (e^D - 1)`. Let :math:`u_c \le 0`. :math:`\dot D = u_c D + w H(a)`; :math:`D / (e^D - 1) \ge 1 - D / 2 \ge 1 - H(c) / 2`, which rises with b as :math:`H(c)` does not; and :math:`H(a) / (e^D - 1) \le H(a) / D = 1 / (e^{b w} - 1)`, which falls. Let :math:`u_c > 0`. Then :math:`\dot D > 0`, so D rises with b and :math:`D / (e^D - 1)` falls; and :math:`\dot D \le (u_c + \max(-u_a, 0) e^{-bw}) H(c)` with :math:`H(c) = D / (1 - e^{-bw})`, whose factor falls with b. :math:`\blacksquare`

**Theorem 3.** *Let* :math:`x = \varphi` *be free and b held. Let* :math:`S = \sum_x C_x H(x)`, *and N the failures at known ages.*

(a) *On* :math:`\varphi \le X` *f is at most the value at X of* :math:`M \log b + \sum_x Z_x (\varphi + b \log x) + \max(S, 0) + \sum_k \min(K_k, 0) j(D_k) + \sum_{p_k > 0} K_k (j(b w_k) + \log w_k)`.

(b) *If* :math:`S < 0` *at X and* :math:`N + S + \sum_k \max(K_k, 0) D_k / (e^{D_k} - 1) < 0` *there, f falls from X on.*

*Proof.* Every :math:`H` and :math:`D` is a number times :math:`e^{\varphi}`. (a) :math:`\sum Z_x \ge 0`; S keeps its sign and grows in size; :math:`\max(K_k, 0) j(D_k) \le 0`; and :math:`- j(D_k)` rises. (b) :math:`f' = \sum_x Z_x + S + \sum_k K_k D_k j'(D_k) = N + S + \sum_k K_k D_k / (e^{D_k} - 1)`, as :math:`\sum_x Z_x = N + \sum_k K_k`. The terms with :math:`K_k < 0` are at most 0, the others fall with :math:`\varphi` by Lemma 1, and so does S. :math:`\blacksquare`

A path of members
-----------------

**Theorem 4.** *Let f be twice differentiable on* :math:`[x_1, x_2]`, *with* :math:`f'' \le \kappa`, :math:`\kappa \ge 0`, *there, and let* :math:`e = \kappa (x_2 - x_1)^2`. *Then on it f is at least* :math:`\min(f(x_1), f(x_2)) - e / 8`, *and at least* :math:`\min(f(x_1), f(x_2))` *if* :math:`|f(x_1) - f(x_2)| \ge e / 2`.

*Proof.* :math:`f - \kappa x^2 / 2` is concave, so f is above its chord less :math:`\kappa (x - x_1)(x_2 - x) / 2`, which is at most :math:`e / 8`. Let :math:`f(x_1)` be the lower and :math:`x = x_1 + s (x_2 - x_1)`: f is at least :math:`f(x_1) + s (f(x_2) - f(x_1)) - s (1 - s) e / 2`, which is no less than :math:`f(x_1)` if the difference is at least :math:`e / 2`. :math:`\blacksquare`

The path is made of straight lines in :math:`(b, \varphi)` from the estimate to the place :math:`\theta_*`: one, or 4 or 16 through the best places on some of the lines between. Along each of them (1) is a function of one number as above.

Sides without an end
--------------------

**Theorem 5.** *Let there be a path in R from the estimate to* :math:`(b_1, \varphi_1)`.

(a) *Let* :math:`\sum_x Z_x = 0` *and let the members* :math:`(b_1, \varphi)`, :math:`\varphi \le \varphi_1`, *be in R. Then* :math:`\log H(t)` *has no lower bound, and the life by which a share has failed, and* :math:`\alpha`, *no upper one.*

(b) *Let* :math:`M = 0` *and let the members* :math:`(b, \varphi_1)`, :math:`0 < b \le b_1`, *be in R. Then the lower bound on* :math:`\beta` *is 0. Let also* :math:`\sum_x Z_x = \sum_x C_x = 0` *and* :math:`\sum_{p_k > 0} K_k \log w_k > \lambda`. *Then* :math:`\log H(t)`, *and the log of the life by which a share has failed, have no bound on either side.*

(c) *Let every* :math:`l_i > 0`, *and for a number* :math:`\nu` *let the members* :math:`(b, \nu - \log b)`, :math:`0 < b \le b_1`, :math:`\varphi_1 = \nu - \log b_1`, *be in R. Then the lower bound on* :math:`\beta` *is 0,* :math:`\log H(t)` *has no upper bound, and the life by which a share has failed, and* :math:`\alpha`, *go down to 0.*

*Proof.* The members named are a path in R that goes on from the one to :math:`(b_1, \varphi_1)`, and :math:`\psi` of a path is an interval. (a) :math:`\log H(t) = \varphi + b_1 \log t` goes to minus infinity and :math:`(q - \varphi) / b_1` to infinity, for every q. (b) b goes to 0. For the rest: for each :math:`\varphi`, as b goes to 0 each :math:`D_k` with :math:`p_k > 0` goes to 0 and :math:`H(x)` to :math:`e^\varphi`. :math:`M = 0` and :math:`\sum Z_x = 0`, and :math:`\sum_x Z_x - M` is the sum of N and all the K less that of N and the K with :math:`p_k > 0`. So those with :math:`p_k = 0`, whose :math:`D_k` all go to :math:`e^\varphi`, have K that add to 0, and (1) goes to :math:`\sum_{p_k > 0} K_k \log w_k`, evenly over every bounded range of :math:`\varphi`. So for each such range the members of it with b small enough are in R, they are in one piece with one another, and with the given ray. In them :math:`\varphi`, and so :math:`\log H(t) = \varphi + b \log t`, comes near to every number, and :math:`(q - \varphi) / b` with :math:`\varphi` below q or above it goes to infinity and to minus infinity. (c) :math:`\log H(t) = \nu - \log b + b \log t` goes to infinity, and :math:`(q - \nu + \log b) / b` to minus infinity. :math:`\blacksquare`

The limits are laws of their own, and no members of the family: in (a) a power law inside the windows, in (b) ages spread evenly in their log, and in (c) a Pareto law, whose hazard is :math:`e^\nu / x`. *How the members are shown to be in R.* In (a) by the value of (1) with S at its least and :math:`\max(K_k, 0) j(D_k)` at :math:`\varphi_1`, as both go to 0 from below. In (b) by the range of (1) over :math:`0 \le b \le b_1`, in which nothing is singular. In (c) too, by

.. math:: \sum_x C_x H(x) = e^\nu \sum_x C_x \log x \frac{e^{b \log x} - 1}{b \log x} , \qquad D_k = e^\nu w_k e^{b \log p_k} \frac{e^{b w_k} - 1}{b w_k} ,

in which :math:`\sum C_x = 0` was used, as every row has both an entry and an age a, and :math:`M \log b + \sum_x Z_x \varphi = M \nu`, as no pair begins at 0.

The whole region
----------------

This section is for a region with any cut c, and for the furthest values over all of its pieces. No bound that a user asks for comes from it. Write :math:`f_\varphi` for the slope of (1) in :math:`\varphi` with b held. Every unit that says nothing (one whose range is its window) is left out. By Theorem 2 of :doc:`/proofs/counting_peaks`, with the age to the power b as its T, (1) is a concave function of :math:`k = e^\varphi` at each b. So the members with a given b are one interval of :math:`\varphi`.

**Theorem 6.** *Let* :math:`P(b) = \sup_\varphi \ell(b, \varphi)`.

(a) *Let* :math:`\varphi_1 < \varphi_2`, *and at b let* :math:`f_\varphi \ge 0` *at the first and* :math:`\le 0` *at the second. Then P(b) is at most* :math:`\ell(b, \varphi_2) + |f_\varphi(b, \varphi_2)| (e^{\varphi_2 - \varphi_1} - 1)`, *and at most* :math:`\ell(b, \varphi_1) + f_\varphi(b, \varphi_1) (e^{\varphi_2 - \varphi_1} - 1)`. *With the second alone it is at most* :math:`\ell(b, \varphi_2) + |f_\varphi(b, \varphi_2)|`.

(b) *Let* :math:`y^*` *be the log of the greatest* :math:`a_i` *among the rows with* :math:`a_i > l_i`, *let* :math:`\varphi = v - b y^*`, *and let m be the sum of* :math:`n_i (1 - H(l_i) / H(a_i))` *at B over the rows with that* :math:`a_i`. *If* :math:`e^v m > \sum n_i`, *then* :math:`f_\varphi < 0` *there for all* :math:`b \ge B`, *and* :math:`|f_\varphi|` *is at most* :math:`\sum_{r_i < \infty} n_i + \sum_{a_i > l_i} n_i H(a_i)` *taken at B.*

(c) *The rows with* :math:`a_i = l_i = 0` *may be left out: it does not lower* :math:`\ell`.

*Proof.* (a) A concave function of k is below each of its tangents, and its slope in k is :math:`f_\varphi / k`. Its highest place is between :math:`k_1` and :math:`k_2`, so no further than :math:`k_2 - k_1` from either, and :math:`(k_2 - k_1) / k_2 \le (k_2 - k_1) / k_1`. With the second alone it is between 0 and :math:`k_2`. (b) A row adds to :math:`f_\varphi` the sum of :math:`- H(a) + H(l)`; of 1 for a known age, :math:`D / (e^D - 1) \le 1` for a range that ends, 0 for one that does not; and of a number from -1 to 0 for a window that ends, and 0 for one that does not. So :math:`f_\varphi \le \sum n_i - \sum n_i (H(a_i) - H(l_i))`, where no term of the last sum is below 0 and those with the greatest :math:`a_i` are :math:`e^v` times a number that does not fall with b. And :math:`f_\varphi \ge - \sum_{r < \infty} n_i - \sum n_i H(a_i)`, in which :math:`H(a_i) = e^{v + b (\log a_i - y^*)}` does not grow with b. (c) They are found failed, and add the log of a chance. :math:`\blacksquare`

On a cell of shapes (a) is used along two lines beside the best places, with the ceiling of Theorem 1 on each and the range of :math:`f_\varphi` over the cell. From B on it is (b), the second part of (a) and Theorem 2 (b). Next to 0 it is the second part of (a) on :math:`\varphi` held, where a unit was seen from the start and not found failed; and else, without the rows of (c), both parts on :math:`\varphi = \nu - \log b`, along which nothing is singular (Theorem 5); the cells of small shapes are asked along two such lines first. Shapes at which nothing was shown are taken to have members.

**Theorem 7.** *Let G be a set of shapes outside which there are no members. Let* :math:`\varphi = h(b)` *be a line, and at every b of G let* :math:`\ell(b, h(b)) < \lambda` *and* :math:`f_\varphi(b, h(b)) < 0`. *Then every member has* :math:`\varphi < h(b)`. *With* :math:`f_\varphi > 0` *every member has* :math:`\varphi > h(b)`.

*Proof.* At a b of G, :math:`\ell` is concave in k with a slope below 0 on the line, so it falls from there on, and is below :math:`\lambda` at every greater :math:`\varphi`. :math:`\blacksquare`

So with :math:`h(b) = v - b \log t` no member has :math:`\log H(t) \ge v`, and with :math:`h(b) = q - b \tau` and a slope above 0 none has the share by :math:`\tau` or later. The other two ends are the same with the sign turned. G is the pieces, and the ends of :math:`\beta` are its own. No path is asked for: a member anywhere shows how far the region goes at least.

What the code does
------------------

*Ranges.* Each of these numbers is the end of a range that holds the exact one, whatever the rounding (``surpyval.utils.enclosures``), from the ages as they are stored. The level is one too: the same (1) at the estimate as it is stored. The ages are divided by a power of 2 near their middle, which is exact, so the unit they are in does not matter.

*The end* is looked for from the estimate outwards. At each value of :math:`\psi` Newton's steps go to the best place on its line, and the next value is the one at which the root of twice the loss would be that of c if it were linear. Where the log-likelihood comes to the level there, other places on the line are looked at, and the way goes on from one that is a member. The end is then shown by one path, or by one in each of the pieces.

*What is not in a range.* The values of :math:`\psi` themselves: what they are off by is a few parts in :math:`10^{16}` of their size. Where an end is nearer to the estimate than :math:`10^{-6}` of the value there, it is left. That the likelihood here is the model's is checked at the fit and at one place beside it.

*What is left to the searches*, as if this had not been asked: the density, the hazard and the means, which do not go by one linear quantity; an offset, a limited share, zeros, a known hazard ratio, weights, or a parameter that is held; more than 50,000 different ages; and whatever was not shown. Data without truncation are those of :doc:`/proofs/direct_lr_bounds`.

*Another piece.* A piece of R whose values are apart from those round the estimate is not in the bound. Where the likelihood has another peak that the level allows, the fit has found it (:doc:`/proofs/solved_many_peaks`), and the bound comes with a warning that names it, as one of the searches does.
