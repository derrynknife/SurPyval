:orphan:

The Best Answer Where There Are Several Peaks
=============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1 and 2; Lemmas 1, 2, 3 and 4. In Lean
with limits: Lemma 5 (left out: see "The ceilings" below); Theorem 3 (left out: (a):
with ceilings other than those of Lemma 1, see below); Theorem 4 (left out: (b): the
second and the third kind are shown for ranges near enough to the true ones, and the
tests of the first for the true slopes; that outward rounding is near enough is not
said). Everything else is worked out here, and Lean has not checked it, also where this
page calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* With units found failed, intervals and windows, the likelihood of a Weibull can have any number of peaks. A search that climbs from a start finds one of them. Here the best answer is solved for without a start: ``fit(..., solve=True)``. At each shape there is one best scale, so the likelihood is one curve over the shapes. The shapes are cut into pieces, and for each piece a number is worked out that the curve does not pass on it. A piece whose number is below a value already seen
is dropped, the others are halved. It is proven that this ends for all data that have a best answer, but for those with an exact failure at the start of its own window (Theorem 1), how many looks it takes (Theorem 2), where the best shape is (Theorem 3), and when all peaks are found and not only the highest (Theorem 4).

**What is known.** A search by pieces with a ceiling for each is old: from a bound of the first slope (Piyavskii 1972, Shubert 1972), or of the second. So are Newton's method on intervals (Moore, Hansen) and the likelihood with the other parameters at their best. *These are named from memory and were not looked up. Nothing here is claimed as new.* What is worked out here is that the ceilings of this family do what such a search asks for, at the two ends of the shapes as well, and at a rate of 0.

The page ``counting_peaks`` is called *the counting page* here, and ``truncated`` *the page on windows*. Their theorems are named with their numbers.

The curve and the rows
----------------------

The cumulative hazard is :math:`\theta e^{b y}`, :math:`b > 0`: a Weibull on the log :math:`y` of the age, a Gumbel on the age, a GumbelLEV on minus the age with starts and ends exchanged. The ages are scaled so that :math:`|y| \le \frac12` for every finite end. A row says that a unit failed between :math:`p` and :math:`q`, or at :math:`p = q`, or was running at :math:`p`
(:math:`q = \infty`), and is seen only if it failed between :math:`l` and :math:`r`. It has the weight :math:`n > 0`. All rows in all windows are allowed, but for one case.

**(D)** *No exact failure is at the start of its own window. With* :math:`s^*` *the largest* :math:`p` *of the rows with* :math:`p > l` *and* :math:`e^*` *the least* :math:`q` *of those with* :math:`q < r`: :math:`s^* > e^*`, *or* :math:`s^* = e^*` *and no row is an exact failure.*

If the second part does not hold there is no best answer (the page on windows, Theorem 3), so for a likelihood that has one it asks for nothing.

:math:`\ell(b, \theta)` is the log-likelihood, and :math:`\ell^*(b)` its highest value over :math:`\theta`, or its limit as :math:`\theta \to 0` where that is higher than every member at this :math:`b`. By the counting page, Theorem 2, :math:`\ell(b, \cdot)` is strictly concave in :math:`\theta`, so there is one best :math:`\theta` at most. :math:`L` is the least upper bound of :math:`\ell`. So :math:`\ell^* \le L`. *A look* at a piece is one passage over the rows
for the value and slopes at its middle and for its ceiling.

A ceiling of the second order
-----------------------------

Write :math:`N_F` for the weight of the units known to have failed (a unit still running in a window that ends is one of these), and :math:`N_O` for the weight of those of them whose window has no end, :math:`r = \infty`. :math:`N_X \le N_O` is the weight of the *exact failures* whose window has no end.

**Lemma 1.** *Let* :math:`[b_0, B]`, :math:`0 < b_0 < B`, *be given. There are numbers* :math:`h_0 > 0` *and* :math:`C` *that depend on the rows,* :math:`b_0` *and* :math:`B` *only, and for every piece of it, with the middle m and the half length* :math:`h \le h_0`, *a ceiling*

.. math:: U = \ell^*(m) + |\ell_b| \, h + \tfrac12 C_P h^2 , \qquad C_P \le C ,

*with* :math:`\ell_b` *the slope in b at the best* :math:`\theta` *of m, such that*

.. math:: \sup_{\text{piece}} \ell^* \; \le \; U \; \le \; \sup_{\text{piece}} \ell^* + C h^2 , \qquad \ell^*(b) \ge \ell^*(m) + \ell_b (b - m) - \tfrac12 C_P (b - m)^2 \text{ on it} .

*Proof.* Let :math:`\theta_0 \ge 0` be the best rate at :math:`m`, or 0 for the limit. Let :math:`M \ge |\ell_{bb}|`, :math:`T \ge |\ell_{b \theta}|` and :math:`- \ell_{\theta \theta} \ge \mu > 0` hold at every b of the piece for the rates from the level line :math:`\theta = \theta_0` to the best ones. By Taylor's theorem :math:`\ell(b, \theta_0)` is within :math:`\frac12 M (b - m)^2` of :math:`\ell^*(m) + \ell_b (b - m)`. As :math:`\ell^*(b) \ge \ell(b, \theta_0)` that is the last claim, for any :math:`C_P \ge M`.

*What a better rate adds.* If :math:`\theta_0 > 0` then :math:`\ell_\theta(m, \theta_0) = 0`, so :math:`|\ell_\theta(b, \theta_0)| \le T h`, and by concavity :math:`\ell^*(b) - \ell(b, \theta_0) \le T^2 h^2 / (2 \mu)`. If :math:`\theta_0 = 0` then :math:`\ell_\theta(m, 0) \le 0`, so
:math:`\ell_\theta(b, 0) \le T h`, only larger rates are to be had, and the bound is the same. So :math:`U` with :math:`C_P = M + T^2 / \mu` is a ceiling. At that end of the piece to which :math:`\ell_b` points, :math:`\ell^* \ge \ell^*(m) + |\ell_b| h - \frac12 M h^2`. So :math:`U` is above the highest value by at most :math:`\frac12 (M + C_P) h^2 \le C_P h^2`.

*That there are such numbers.* Every hazard over a stretch is :math:`\theta` times a smooth function of :math:`b > 0`. If :math:`N_O = 0`, there are as many terms :math:`\log(1 - e^{-z})` or :math:`\log \theta` of ranges and exact failures as there are of windows, with the opposite sign, so the :math:`\log \theta` in them cancel, and :math:`\ell` is analytic for :math:`\theta \ge 0`, 0 included. :math:`- \ell_{\theta \theta} > 0` for :math:`\theta > 0` by the strict concavity, in the form of the counting page's Theorem
10b, and at 0 it is :math:`\frac{1}{12} \sum n (E_2^2 - E_1^2)`, with :math:`E_J = z_J / \theta = e^{b q_J} - e^{b p_J}` for the window and the range, from :math:`p_J` to :math:`q_J`, and :math:`E_1 = 0` for an exact failure. It is above 0 as by (D) some row has :math:`q < r`. The best rates are at most :math:`N_F / \sum_{p > l} n (e^{b p} - e^{b l})`, which is bounded on :math:`[b_0, B]`: at the best rate the hazards before the ranges add up to :math:`N_F` at most, as :math:`\ell_\varphi = 0` with :math:`\varphi = \log \theta` and the counting page's formula for
:math:`\ell_\varphi`. So all is on a closed and bounded set, on which :math:`M`, :math:`T` and :math:`1 / \mu` are bounded. If :math:`N_O > 0`, :math:`\ell_\varphi \to N_O` as :math:`\theta \to 0`, evenly on :math:`[b_0, B]`, so the best rates stay above a number above 0 too, and the same holds. :math:`\blacksquare`

**Lemma 2.** *(The numbers.) Let* :math:`N_X > 0` *and* :math:`\sigma = \frac12 + 1 / b_0`. *Then Lemma 1 holds with*

.. math:: h_0 = \frac{N_X}{7.2 \, \sigma N_F} , \qquad C = \sigma^2 N_F \left( 9.5 + 26 \, \frac{N_F}{N_X} \right) .

*Proof.* Use :math:`\varphi = \log k` with :math:`k = \theta b`, the factor of the hazard :math:`k e^{b y}`. At a held b that is the rate in another unit, so :math:`\ell^*` is the same, and the proof of Lemma 1 holds with :math:`k` in the place of :math:`\theta`. The formulas are those of the counting page's Theorem 10a (whose :math:`\theta` is this :math:`k`) on the level line, :math:`\varphi_1 = 0`. The mean of :math:`y` in a stretch, :math:`s_J`, is at most :math:`\frac12` in size for a stretch with two ends, and it is :math:`q - 1 / b` for one from :math:`- \infty` to :math:`q`: at most :math:`\sigma` in all cases. The variance is at most :math:`\frac{1}{12}`, or is :math:`1 / b^2`: at most :math:`\sigma^2`. :math:`0 \le \eta \le 1`, and :math:`0 \le \gamma \le 0.42` (``weibull_direct_any``, Lemma 2, which rests on a computation for this
number; :math:`\gamma < 1` is plain).

The hazards before the ranges, :math:`Z = \sum n z_0`, are at most :math:`N_F` at the middle, and the log of each changes at the rate :math:`s_0`. :math:`h \sigma \le 1 / 7.2`, so :math:`Z \le 1.15 N_F` on the piece. There are at most :math:`N_F` ranges and exact failures, and :math:`N_F` windows that end. So :math:`|\ell_{bb}| \le 2 \sigma^2 Z + 2 N_F (\sigma^2 + 0.42 \sigma^2) \le 5.2 \sigma^2 N_F`, and :math:`|\ell_{b \varphi}| \le \sigma Z + 0.84 \sigma N_F \le 2 \sigma N_F`.

With :math:`x = k / k_0`, :math:`k_0` that of the line, minus the second slope is at least :math:`N_X / x^2` at every :math:`x > 0`, by the counting page's Theorem 10b put row by row (Lemma 4 (a)): an exact failure in a window without an end adds :math:`n / x^2`, and no other row adds less than 0, as :math:`\chi(x z_2) \ge \chi(x z_1)` in one row and :math:`\chi \le 1`. (A unit found failed in a window without an end adds :math:`n x^{-2} (1 - \chi(x z_1))`, which can be next to 0. So :math:`N_X` stands here, and not :math:`N_O`.) Let :math:`S` be the slope in :math:`x` at 1, and :math:`u = S / N_X`. The gain at :math:`x` is at most :math:`S (x - 1) - N_X (x - 1 - \log x)`. For :math:`u < 1` that is highest at :math:`x = 1 / (1 - u)`, and is
:math:`N_X (- u - \log(1 - u))` there. :math:`|S| \le 2 \sigma N_F h`, so :math:`|u| \le 0.28`, and then :math:`- u - \log(1 - u) \le 0.63 u^2`. (It is :math:`u^2 / 2 + u^3 / 3 + \ldots \le \frac12 u^2 (1 + \frac23 u + \frac24 u^2 + \ldots)`, for :math:`u > 0` at most :math:`\frac12 u^2 (1 + \frac23 u / (1 - u))`, and at most :math:`\frac12 u^2` for :math:`u < 0`.) So the gain is at most :math:`2.6 \, \sigma^2 h^2 N_F^2 / N_X`, and :math:`C_P = 5.2 \sigma^2 N_F + 5.2 \sigma^2 N_F^2 / N_X` will do.
The numbers in the lemma are larger, and simpler to keep. :math:`\blacksquare`

*Where no exact failure has a window without an end,* :math:`N_X = 0`, *there is no such formula here.* The likelihood can be as good as level in the rate, and :math:`\mu` is what it is for the rows at hand: above 0, and as small as one likes for some data.

**Lemma 3.** *(A rate of 0.) Let* :math:`N_O = 0`, *and let* :math:`B^\infty` *be the best limit of the likelihood as the parameters run off (the page on windows, before its Theorem 1: a number that is known before the start). (a)* :math:`\ell(b, 0) \le B^\infty` *at every b. (b) On a piece let* :math:`\ell_\theta(b, 0) \le g`, *and with* :math:`E_1, E_2` *as in Lemma 1, for some* :math:`K > 0`, *let*

.. math:: \mu = \frac{1}{K^2} \sum n \, \chi(K \underline{E}_2) - \frac{1}{12} \sum n \, \overline{E}_1^2 , \qquad \underline{E}_2 \le E_2 , \; \overline{E}_1 \ge E_1 \text{ on the piece.}

*If* :math:`g \le 0`, *then* :math:`\ell^* \le B^\infty` *there. If* :math:`0 < g \le K \mu`, *then* :math:`\ell^* \le B^\infty + g^2 / (2 \mu)`.

*Proof.* (a) As :math:`\theta \to 0` at a held b the law in the windows tends to the one with the density :math:`e^{b y}`. That is the limit that rises exponentially, :math:`X_-(b)`, on the page on windows, and :math:`B^\infty` is at least its highest value over all b. (b) By the counting page's Theorem 10b with :math:`N = 0`, minus the second slope in :math:`\theta` is :math:`\sum n (\chi(\theta E_2) - \chi(\theta E_1)) / \theta^2`. :math:`\chi` rises and :math:`\chi(v) / v^2` falls from
:math:`\frac{1}{12}`. So it is at least :math:`\mu` for :math:`\theta \le K`. By concavity nothing is gained if :math:`g \le 0`, and else at most the highest value of :math:`g \theta - \frac12 \mu \theta^2`, which is at :math:`g / \mu \le K`. :math:`\blacksquare`

*The slope at a rate of 0.* With :math:`E_v` the same for the stretch from :math:`l` to :math:`p` and :math:`E_a` for that from :math:`q` to :math:`r`, :math:`E_2 = E_v + E_1 + E_a`. So

.. math:: \ell_\theta(b, 0) = \tfrac12 \sum_{r < \infty} n \, (E_a - E_v) - \sum_{r = \infty} n \, E_v ,

with the first sum over the rows whose window ends and the second over the units still running in the others. The form :math:`\frac12 (E_2 - E_1) - E_v` is the same number, but far out in the shapes a range can be all but the whole of its window, and then nothing is left of the difference in the digits of a computer.

So the shapes at which the best rate is 0 need no ceiling of their own.

**Lemma 4.** *(What a better rate adds, row by row.) Let* :math:`x = \theta / \theta_0` *on a piece, with* :math:`\theta_0` *that of a line. (a) Minus the second slope of* :math:`\ell` *in x is the sum over the rows known to have failed of* :math:`n x^{-2} (A - \chi(x z_1))`, *with* :math:`A = 1` *for a window without an end and* :math:`A = \chi(x z_2)` *for one with an end, and* :math:`\chi(x z_1)` *left out for an exact failure. No term is below 0. For* :math:`|x - 1| \le f` *and* :math:`\underline z \le z \le \overline z` *on the piece each is at least n times the
largest of 0,*

.. math:: \frac{\underline A}{(1 + f)^2} - \min \left( \frac{\chi((1 - f) \overline z_1)}{(1 - f)^2} , \frac{\overline z_1^2}{12} \right) , \qquad \text{and} \quad \frac{1 - \chi((1 + f) \overline z_1)}{(1 + f)^2} \text{ if the window has no end,}

*with* :math:`\underline A = 1` *or* :math:`\chi((1 + f) \underline z_2)`; *the first in the min is left out for* :math:`f \ge 1`. *The sum can be put for* :math:`\mu` *in Theorem 10b of the counting page. (b) Let* :math:`1 = x_0 < x_1 < \dots < x_m`, *let the slope of* :math:`\ell` *in* :math:`\log x` *be at most* :math:`S_i` *at* :math:`x_i` *and at least* :math:`-S^-` *at 1, all over the piece, and* :math:`S_m < 0`. *Then the best rate adds at most*

.. math:: \max \left( \sum_{i < m} \max(S_i, 0) \left( \frac{x_{i+1}}{x_i} - 1 \right) , \; \max(S^-, 0) \right) .


*Proof.* (a) The formula is that of Theorem 10b with its terms put beside the rows they belong to: each window that ends is that of a row known to have failed. :math:`z_1 \le z_2` in one row, and :math:`\chi \le 1` rises. The first bound is from that proof. In the second :math:`1 - \chi` falls and so does :math:`x^{-2}`. (b) At one shape :math:`\ell` is concave in :math:`x`, and its slope in :math:`x` at :math:`x_i` is that in :math:`\log x` over :math:`x_i`. So from :math:`x_i` to :math:`x_{i+1}` it rises by at most :math:`\max(S_i, 0) (x_{i+1} - x_i) / x_i`. Past :math:`x_m` it falls. For :math:`x < 1` the gain is at most :math:`S^- (1 - x)`. (Theorem 10 of the counting page is the case :math:`m = 1`.) :math:`\blacksquare`

*Why it is needed.* In the sum of Theorem 10b all ranges are taken at one end of the rates and all windows at the other. A unit simply found failed, of a very large hazard, adds next to nothing to the curvature, and is counted as :math:`(1 + f)^{-2} - (1 - f)^{-2} < 0`. If the true curvature is less than that, no length of the piece makes the bound come out above 0. That is so for one unit found failed at a late age among failures in windows that end, far out in the shapes. *And why (b):* between two ages far apart the likelihood can be all but level in the rate, over many factors of ten, so that the curvature is next to nothing. With each :math:`x_i` four times the one before, a slope that is known to within :math:`w` costs :math:`3 w` for each factor of 4, where the way to :math:`x_m` in one step costs :math:`w x_m`.

*The ceilings of the package* are those of Theorem 10a with Lemma 4, along a line in :math:`\log \theta`, or that of Lemma 3 if it is lower. They are not those of Lemma 1, but serve Theorem 1 as well. That theorem needs only this: *as pieces shrink to a shape* :math:`\bar b`, *the ceilings tend to no more than the larger of* :math:`\ell^*(\bar b)` *and* :math:`B^\infty`. (Then it is so evenly on a closed stretch, and :math:`H \ge B^\infty`.) If the best rate is above 0 at :math:`\bar b`, the line is one through the best rates, all ranges shrink to a
point, and the bound in (a) tends to the curvature there, which is above 0. If it is 0, :math:`\ell_\theta(\bar b, 0) \le 0`, so :math:`g` in Lemma 3 tends to 0 or less, and :math:`\mu` for a small K to a number above 0.

The two ends
------------

**Lemma 5.** *Let (D) hold. For* :math:`v > 0` *there is a number* :math:`E_0(v)`, *not below* :math:`\ell^*` *on* :math:`(0, v]`, *and for* :math:`B > 0` *a number* :math:`E_1(B)`, *not below* :math:`\ell^*` *on* :math:`[B, \infty)`, *with*

.. math:: \limsup_{v \to 0} E_0(v) \le \limsup_{b \to 0} \ell^*(b) , \qquad \limsup_{B \to \infty} E_1(B) \le \limsup_{b \to \infty} \ell^*(b) .

*They are those of the counting page's Theorem 11.*

*Proof.* *Large b.* Let :math:`s^* > e^*`. Take Theorem 11 (c), with :math:`E` the rows with :math:`e^* = q < r` and :math:`F` those with :math:`s^* = p > l`; its proof does not use that there is an exact failure, so it serves for :math:`N = 0` as well. As :math:`B \to \infty`, :math:`\kappa \to 1`, :math:`g` is held and :math:`\zeta` grows as an exponential, so its three conditions hold from some :math:`B` on, and both its bounds go to :math:`- \infty`: :math:`N \log B` is less than :math:`B g n_E` and than :math:`n_F \zeta`.

Let :math:`s^* = e^* = c`, without an exact failure. Take Theorem 11 (b) with :math:`\tau = c`. An early row has :math:`q \le c`, so :math:`q = c`, and a late one :math:`p = c`. Let :math:`u` and :math:`v` be their weights, :math:`\lambda` the hazard up to :math:`c`, :math:`R = e^{B \min (r - c)}` and :math:`\kappa = 1 - e^{- B \min (c - l)}` over these rows. The bound is at most the highest value over :math:`\lambda` of

.. math:: u \log \frac{1 - e^{- \lambda}}{1 - e^{- \lambda R}} - v \kappa \lambda .

The fraction is at most :math:`1.6 \max(\lambda, 1 / R)` (as in the proof of Theorem 11 (c)). So for a :math:`\lambda_1` small enough, all :math:`\lambda < \lambda_1` give less than :math:`T - 1` once :math:`R` is large, :math:`T = u \log \frac{u}{u + v} + v \log \frac{v}{u + v}`. For :math:`\lambda \ge \lambda_1` the denominator tends to 1 evenly, and what is left, :math:`u \log (1 - e^{- \lambda}) - v \kappa \lambda`, is at most :math:`T` in the limit. So :math:`\limsup E_1 \le T`, and there are members with :math:`b \to \infty` whose log-likelihood tends to :math:`T` (the page on windows, Theorem 1).

*Small b.* As in Theorem 11 (a) hold a rate :math:`\lambda` (one that may be the smaller, the smaller :math:`v` is). It is :math:`\theta` itself if some unit was watched from the start and running at some age, :math:`l = - \infty < p`, and it is :math:`\theta b` if none was. In the second case the rows with :math:`l = - \infty` have :math:`p = - \infty` too; they add at most 0 and are left out. (What they add goes to 0 as :math:`b \to 0`, as their hazards, :math:`\theta e^{b q} = \lambda e^{b q} / b`, go to infinity. So nothing is lost in the limit.)

Each other row has a limit as :math:`b \to 0` at a held :math:`\lambda > 0`, evenly for :math:`\lambda` in a closed and bounded set, and so has its slope in :math:`\lambda`. With :math:`\lambda = \theta`: a stretch from :math:`- \infty` has the hazard :math:`\theta e^{b q} \to \theta`, one with two ends :math:`\theta (e^{b q} - e^{b p})`, which goes to 0 as :math:`\theta b (q - p)`. So the row adds in the limit :math:`- \theta` for having run from the start to :math:`p`, :math:`\log (1 - e^{- \theta})` for a unit found failed, not seen late, in a window
without an end, :math:`\log ((q - p) / (r - l))` or :math:`- \log (r - l)` in a window with two ends, 0 if it has :math:`l = p = - \infty` and a window that ends, or if it entered late and was still running in a window without an end; and it goes to :math:`- \infty` in all other cases with a known failure. With :math:`\lambda = \theta b` every stretch that is left has the hazard :math:`\lambda (q - p)` in the limit, and the row adds what an exponential law gives it, which is never :math:`- \infty`.

*(i) Some row goes to* :math:`- \infty`. Hold any :math:`\lambda`. The slope in :math:`\log \lambda` at it is bounded on :math:`(0, v]`, and it is below 0 at :math:`\lambda e^f` for some :math:`f`, as the unit that was running at :math:`p` has the slope :math:`- \theta e^{b p}`. So the bound of Theorem 11 (a) goes to :math:`- \infty` with :math:`\ell` itself.

*(ii) None does.* Then the limit :math:`\ell_0(\lambda)` is concave, and it falls in the end: with :math:`\theta` by the same unit, and with :math:`\theta b` by a row with :math:`p > l`, which there is by (D), as it adds :math:`- \lambda (p - l)` and no other term rises faster than a logarithm. If it has a highest point take that for :math:`\lambda`, and an :math:`f` with :math:`\ell_0' (\lambda e^f) < 0`. The slope at :math:`\lambda` tends to 0 evenly, so what Theorem 11 (a) adds for a better rate goes to 0, and :math:`E_0 \to \ell_0(\lambda)`.
And :math:`\ell^*(b) \ge \ell(b, \cdot) \to \ell_0(\lambda)`. If it has none it falls all the way from a finite limit :math:`\ell_0(0)`. For every :math:`\epsilon' > 0` there is a :math:`\lambda` with :math:`\ell_0(0) - \ell_0(\lambda) < \epsilon'` and, by concavity, :math:`- \lambda \ell_0'(\lambda) < 2 \epsilon'` (the fall from :math:`\lambda` to :math:`2 \lambda` is at least :math:`- \lambda \ell_0'(\lambda)`; take :math:`\lambda` so small that all up to :math:`2 \lambda` is within :math:`2 \epsilon'`). There the bound tends to at
most :math:`\ell_0(\lambda) + 2 \epsilon'`, and :math:`\ell^*(b)` to no less than :math:`\ell_0(\lambda)`. :math:`\blacksquare`

The method, and that it ends
----------------------------

Let :math:`\epsilon > 0`. :math:`H` is the highest value of :math:`\ell^*` seen so far, at any shape, or the best limit :math:`B^\infty` if that is higher: it is known, and the likelihood comes as near to it as one likes, so :math:`B^\infty \le L`. Take two ends :math:`b_0 < B`, and the piece between them. Then in rounds:

1. look at each new piece: its middle can raise :math:`H`, and it gets a ceiling :math:`U`;
2. drop the pieces with :math:`U < H`;
3. if :math:`E_0(b_0) > H + \epsilon` put :math:`b_0 / 2` for :math:`b_0`, and what comes in is a new piece; if :math:`E_1(B) > H + \epsilon` put :math:`2 B` for :math:`B` in the same way;
4. if no end was moved and every piece left has :math:`U \le H + \epsilon`, stop; else halve every piece left.

More looks may be taken anywhere to raise :math:`H`: near the highest one a few of Newton's steps. *It matters that a piece is dropped only below* :math:`H`, *and not below* :math:`H + \epsilon`: so the piece with the best shape is never lost before the end.

**Theorem 1.** *Let (D) hold. The method stops for every* :math:`\epsilon > 0`, *with* :math:`L - \epsilon \le H \le L`. *So it does wherever there is a best answer (and no exact failure is at the start of its own window), and the answer is then within* :math:`\epsilon` *of the highest log-likelihood of all members. If H was seen at a rate of 0, or is the best limit, there are members as near to H as one likes.*

*Proof.* *It is right when it stops.* Every shape is beyond an end, in a dropped piece or in one that is left. So :math:`\ell^* \le H + \epsilon` everywhere, and :math:`H \le L` as :math:`\ell^* \le L`. The last sentence is what the limit means.

*It stops.* :math:`L < \infty`: near the ends :math:`\ell^*` is bounded by Lemma 5, and it is continuous between them. Suppose that the method went on without end. :math:`H` rises, and tends to some :math:`H_\infty \le L`. Let :math:`I` be the shapes that are between the two ends from some round on.

*On I* :math:`\ell^* \le H_\infty`. Let :math:`\hat b` be in it. If a piece with it is dropped, :math:`\ell^*(\hat b) \le U < H`. If none is, it is in a piece that is halved in every round, whose middle tends to :math:`\hat b`. The values there are at most H in the end, and :math:`\ell^*` is continuous.

*The ends stand still from some round on.* If the lower one moved for ever, all small shapes would be in I, so :math:`\limsup_{b \to 0} \ell^* \le H_\infty`, and by Lemma 5 :math:`E_0(b_0) \le H_\infty + \frac12 \epsilon \le H + \epsilon` from some round on. Then it does not move. The same holds for the upper one.

*So the pieces* are from then on those of finitely many, halved in each round, in one closed stretch. By Lemma 1 each has :math:`U \le H_\infty + C h^2`, which is at most :math:`H + \epsilon` from some round on. Then the method stops. :math:`\blacksquare`

**Whether there is a best answer** is another question than where the likelihood is high, and the method does not settle it alone: it stops too where the likelihood only comes near to :math:`L` and no member has it. By the page on windows there are three cases.

- *The rows decide it before the start.* There is none if one time explains every row (Theorem 3 there), or in the cases of its Theorems 4 and 4a. There is one if the four things of its Theorem 5 hold, which is so for most data with an exact failure (its corollaries).
- *The rows leave it to a number,* the best limit :math:`B^\infty` that the likelihood has as the parameters run off. It is known before the start. There is a best answer if and only if some member has :math:`\ell \ge B^\infty` (Theorem 2 there). So once a look has given :math:`H \ge B^\infty` at a rate above 0 there is one.
- *If the method stops and no look was above* :math:`B^\infty`, then :math:`H = B^\infty` and no member is higher by more than :math:`\epsilon`. What is not known then is whether some member is higher by less than :math:`\epsilon`. *No* :math:`\epsilon` *settles that where there is none.* The answer is "within :math:`\epsilon` of a limit that no member is; whether a member reaches it is not known". (Theorem 6 there settles some of these by a slope.)

How many looks
--------------

**Theorem 2.** *Let* :math:`[b_0, B]` *be the stretch at which the ends stand, of the length D, and* :math:`h_0`, *C the numbers of Lemma 1 for it. Let the best shape be inside it, with* :math:`\ell^* = L` *there, and let the pieces come from halving* :math:`[b_0, B]`.

*(a) The looks at pieces are at most*

.. math:: 1 + \frac{2 D}{h_0} + D \sqrt{\frac{6 C}{\epsilon}} .

*(b) Let L be reached at J shapes* :math:`b_j` *only, and let* :math:`c, r, \eta > 0` *be such that* :math:`\ell^*(b) \le L - \frac12 c (b - b_j)^2` *for* :math:`|b - b_j| \le r`, *and* :math:`\ell^* \le L - \eta` *farther than r from each of them. Then, for* :math:`\epsilon \le \eta`, *they are at most*

.. math:: 1 + \frac{2 D}{h_0} + D \sqrt{\frac{6 C}{\eta}} + 2 J \left( \sqrt{\frac{3 C}{c}} + 3 \right) \left( 1 + \tfrac12 \log_2 \frac{\eta}{\epsilon} \right) .

*(c) No number holds for all data. For every K and* :math:`\epsilon` *there are data of the counting page's Theorem 8, and a stretch* :math:`[b_0, B]`, *on which the method with the ceilings of Lemma 1 takes at least K looks.*

*Proof.* (a) Take a round in which the pieces have the half length :math:`h \le h_0`. The piece that holds the best shape :math:`b^*` was not dropped before, as its ceiling is not below :math:`L \ge H`. :math:`b^*` is a highest point, and the slopes of :math:`\ell` there are 0 (or that in :math:`\theta` is not above 0 at a rate of 0). So by the level line through the best rate of :math:`b^*` its middle has :math:`\ell^*(m) \ge L - \frac12 C h^2`: Lemma 1's last claim, taken from :math:`b^*`, with C for the whole
stretch. So :math:`H \ge L - \frac12 C h^2`. A piece on which :math:`\ell^*` is at most :math:`L - g` has :math:`U \le L - g + C h^2`. It is left only if :math:`U \ge H`, that is if

.. math:: g \le \tfrac32 C h^2 , \qquad (*)

and the method goes on only if some :math:`U > H + \epsilon`, so only if :math:`\frac32 C h^2 > \epsilon`. So every piece that is looked at comes from halving one of a half length above :math:`\min(h_0, \sqrt{2 \epsilon / (3 C)})`, and has more than half of that, or it is the first. There are at most :math:`D / (2 h)` pieces of the half length h, and the sum over the h of the rounds, each half of the one before, is at most :math:`D / h_{\min}`. That is at most :math:`2 D / h_0 + 2 D \sqrt{3 C / (2 \epsilon)}`.

(b) As long as :math:`\frac32 C h^2 \ge \eta` count as in (a), with :math:`\eta` for :math:`\epsilon`. After that, by (*), a piece that is left has a point with :math:`\ell^* \ge L - \frac32 C h^2 > L - \eta`, so within r of some :math:`b_j`, and there within :math:`h \sqrt{3 C / c}` of it. Pieces of the length 2h that meet a stretch of the length :math:`2 h \sqrt{3 C / c}` are at most :math:`\sqrt{3 C / c} + 2` in number, or one more for those that touch its end. Each is halved: two looks. The rounds have :math:`h^2` between :math:`2 \epsilon / (3 C)` and :math:`2 \eta / (3 C)`, a factor of 4 apart: at most :math:`1
+ \frac12 \log_2 (\eta / \epsilon)` of them.

(c) *A piece that holds a high top is short.* Let a piece have the ceiling :math:`U` of Lemma 1, and hold a shape :math:`t` at which :math:`\ell^*` has the slope 0. By Theorem 1 (c) of the counting page the second slope of :math:`\ell^*` is between :math:`- M` and :math:`M + T^2 / \mu`, so at most :math:`C_P` in size. It is shown that :math:`U - \ell^*(t) \ge \frac14 C_P h^2`. Let :math:`m = 0` and :math:`0 \le t \le h` (the other side is the mirror image), :math:`d = \ell_b`, and
:math:`q = \ell^{*\prime\prime}`. Then :math:`\int_0^t q = - d` and :math:`\ell^*(t) = \ell^*(0) + d t + \int_0^t (t - y) q(y) dy`. With :math:`|q| \le C_P` and its integral held the last integral is largest if :math:`q` is :math:`C_P` first and :math:`- C_P` from some place on. With :math:`w = d / C_P`, :math:`|w| \le t`, that place is :math:`(t - w) / 2`, and the integral is :math:`C_P (\frac14 t^2 - \frac12 t w - \frac14 w^2)`. So

.. math:: \frac{U - \ell^*(t)}{C_P} \ge |w| h + \tfrac12 h^2 - w t - \tfrac14 t^2 + \tfrac12 t w + \tfrac14 w^2 \ge \tfrac12 h^2 - \tfrac14 t^2 \ge \tfrac14 h^2 ,

as :math:`|w| h - \frac12 w t \ge 0`.

*So it holds no other.* When the method stops every piece, dropped or left, has :math:`U \le H + \epsilon \le L + \epsilon`. If it holds a top with :math:`\ell^*(t) \ge L - \epsilon`, then :math:`C_P h^2 \le 8 \epsilon`, and from :math:`t` no point of it is lower by more than :math:`\frac12 C_P (2 h)^2 \le 16 \epsilon`. So if between any two of K such tops there is a shape with :math:`\ell^* < L - 17 \epsilon`, no piece holds two of them, and there are at least K pieces.

*Such data.* In Theorem 8 take :math:`p_0 = 0.9`, :math:`c = 1`, :math:`d = 9`, so that :math:`q_0 = 0.1`, and :math:`p = \frac12`. Then the two limits there are the same, :math:`\Psi_0 = \Psi_\infty = \frac{n}{2} \log 0.09`, and :math:`\Psi^* = - n \log 2`. As :math:`\rho \to \infty`, and N with it, the highest points of the K strips all tend to :math:`N k(\beta_0) + (K - 1) \Psi_0 + \Psi^*`: they are at least that by the proof there, and no member has more, up to what goes to 0, as the K groups have at most
:math:`\Psi^*` in one strip and at the shapes of that strip the others tend to :math:`\Psi_0`. And the lines between the strips tend to :math:`N k(\beta_0) + K \Psi_0`, lower by :math:`\Psi^* - \Psi_0 = 0.51 \, n`. So for n large enough beside :math:`\epsilon`, and then :math:`\rho` and N, all K tops are within :math:`\epsilon` of L with a valley of more than :math:`17 \epsilon` between them. Take a stretch that holds them all. (In the last step no more than :math:`\limsup` of the sum over a strip is used, at
places :math:`b` near :math:`\beta_0`; away from it :math:`N (k(b) - k(\beta_0))` goes to :math:`- \infty`.) :math:`\blacksquare`

**What it says.**

- *More than two parts, and a better start.* Nothing changes if a piece is cut into more parts than two, but for the numbers, or if the first pieces are chosen after some looks, short by the places with high values and long away from them. That is only a way to be quick. The proof needs no such place to be right.

- *How C grows.* With a failure at a known age in a window without an end, Lemma 2 gives C from the rows: about the number of failures, times :math:`(\frac12 + 1 / b_0)^2`, with a factor :math:`N_F / N_X`, large where few of the failures are of this kind. It is a bound for the worst row at each place, and far above what is met. :math:`c`, the curvature at a peak, grows with the number of failures as well. So the ratio :math:`C / c` does not, for more data of the same kind.
- *The digits are cheap.* :math:`\epsilon` is in (b) through its logarithm only: a round more for each factor of 4. The root of :math:`C / \epsilon` is met only where the likelihood is level at its highest point, to more than the second order.
- *What costs is a rival.* A peak lower than the best by :math:`\eta`, or a stretch of shapes that is nearly as good, is looked at down to a length of about :math:`\sqrt{\eta / C}`.

Where the best shape is
-----------------------

**Theorem 3.** *Go on halving after the stop, with the ceilings of Lemma 1. (a) At any time every shape with* :math:`\ell^* = L` *is in a piece that is left, or beyond an end whose ceiling is not below H. Let the ends be moved until these are below H, which happens if* :math:`L` *is above the limits of the likelihood at both ends. Then the largest distance from a point of the pieces that are left to the nearest best shape tends to 0. If there is one best shape, the stretch from the first piece left to the last holds it, and its length tends to 0. That is so for a top that is level to a higher order as well.*

*(b) Let the best shapes be* :math:`b_1, \dots, b_J`, *each with* :math:`\ell^{*\prime\prime}(b_j) < 0` *and a best rate above 0. After finitely many rounds the pieces left lie in J stretches that do not meet, each of the third kind of the counting page's Theorem 18 (c), with one peak and no other point of slope 0. On such a stretch let* :math:`\ell^{*\prime\prime} \le - c < 0`. *Then for every b of it*

.. math:: |b - b_j| \le \frac{|\ell^{*\prime}(b)|}{c} , \qquad 0 \le \ell^*(b_j) - \ell^*(b) \le \frac{\ell^{*\prime}(b)^2}{2 c} ,

*and Newton's steps for the slope, each replaced by the middle of the stretch where it would leave it, with the stretch cut at each step by the sign of the slope, and halved where a step has not halved it, go to* :math:`b_j`.

*(c) If two peaks have the same height the method cannot say which is the higher, and gives both, each with its shape and value.*

*Proof.* (a) A piece with such a shape has :math:`U \ge L \ge H` and is not dropped; an end with one has a ceiling of L at least. A piece that is left has by (*) a point with :math:`\ell^* \ge L - \frac32 C h^2`. The sets of the shapes in :math:`[b_0, B]` with :math:`\ell^* \ge L - \delta` are closed, bounded, and shrink to the set of the best shapes as :math:`\delta \to 0`.

(b) By (a) and as each :math:`b_j` stands alone, the pieces that are left are close to the :math:`b_j`, in J groups. A group is one stretch or can be put into one, from its first to its last end, whose length tends to 0. It holds :math:`b_j` in its inside: the pieces on both sides of :math:`b_j` are left, if it is an end of two. On a strip that shrinks to :math:`b_j` the range of the second slope in Theorem 18 (b) tends to :math:`\ell^{*\prime\prime}(b_j) < 0`, as the best rate is above 0 and :math:`\mu > 0` there. So the slope falls all over it, is 0 at :math:`b_j`, and has the two signs at the ends.
The two inequalities are the mean value theorem, and Taylor's from :math:`b`. The stretch that holds :math:`b_j` is at least halved in every second step, so its ends come together there.

(c) Each has a value between a lower and an upper bound by (b), and the two ranges have a point in common however far one goes. :math:`\blacksquare`

*With the ceilings of the package* the theorem holds where :math:`L > B^\infty`. That of Lemma 3 is never below :math:`B^\infty`, so if the highest value *is* the best limit, a piece at which the best rate is 0 has a ceiling of at least H however short it is, and is never dropped. The method stops then all the same, by Theorem 1, with :math:`H = B^\infty`. The package names no best shape in that
case, as no member is shown to be as high as the limit.

So *two numbers are given with each best shape*: how far off it can be, and how much higher the likelihood can be. Where (b) does not hold, a top that is level to the second order, or one at which the best rate is 0, the first is the length of the stretch of (a).

*In the parameters of a Weibull* the shape is :math:`b` over the scale of the ages, and the best rate at a given b is within a proven distance by the counting page's Theorem 18 (a).

All the peaks
-------------

**Theorem 4.** *(a) The method above says nothing of other peaks: a piece that is dropped can hold any number of them, all below H. (b) If the pieces are settled by the slope and not by the ceiling, by the three kinds of the counting page's Theorem 18 (c), and the two ends by its Theorems 16 and 17, then the pieces of the third kind with a falling slope are one to one with the peaks. With Theorem 3 (b) on each the whole list is given, each with its shape and value to a proven distance. This ends in finitely many
rounds if (1) the rows have ends in the sense of these two theorems, (2) at every shape between the ends at which* :math:`\ell^{*\prime} = 0` *and the best rate is above 0,* :math:`\ell^{*\prime\prime} \ne 0`, *and (3) at every shape with* :math:`\ell_\theta(b, 0) = 0`, :math:`\ell_b` *is not 0 at the rate 0. (c) It does not end, and the count stays not known, where a peak and a pass have met (*:math:`\ell^{*\prime} = \ell^{*\prime\prime} = 0`), *where a point of slope 0 is at a rate of 0; and it does not begin for rows that one age explains or that Theorem 17 leaves out.*

*Proof.* (a) is plain: the ceiling asks for the value only. (b) That the count is right is Theorem 18 (c). It ends: suppose not. Then there are pieces that are not settled, ever shorter, and a shape :math:`\bar b` to which some of them shrink. If the best rate is above 0 at :math:`\bar b`, the ranges of Theorem 18 (b) tend to :math:`\ell^{*\prime}(\bar b)` and :math:`\ell^{*\prime\prime}(\bar b)`. If the first is not 0 the piece is of the second kind in the end. If it is, the other is not 0, and the piece is of the third kind,
unless the slope is 0 at one of its ends. There are finitely many zeros, and cutting not in the middle but at a share that moves keeps the ends off them, but for finitely many tries. If the best rate is 0 at :math:`\bar b` then :math:`N_O = 0`, so every failure has a window that ends, and :math:`\ell_\theta(\bar b, 0) \le 0`. If it is below 0 the piece is of the first kind by Theorem 18 (d), its first test. If it is 0 then the best rates near :math:`\bar b` are near 0 or 0, and by (3) and continuity
:math:`\ell_b \ne 0` for all rates up to some K beyond which the likelihood falls. That is the second test there, with the slope at a held :math:`\theta`. (c) At such a point all ranges hold 0 on every piece about it. :math:`\blacksquare`

*The cost.* The list needs the sign of the slope everywhere, and not only where the likelihood is high. So it takes pieces all along the shapes, and the ceilings do not help. For the best answer alone the ceilings do.

Rounding
--------

The ceilings and the slopes are worked out with outward rounding, on the assumption of the counting page: ``exp``, ``expm1`` and ``log`` are right to four units of the last digit. The logs of the ages, as the computer has them, are taken for the data. *That is the one allowance, and it is said here once.* *Two numbers are in plain arithmetic:* the ceiling of the upper end where failures are at known ages, with a margin of :math:`10^{-9}` of its size, and the best limit, with its own rounding taken off where it serves as H and added where it serves as a ceiling (Lemma 3). H has to be a value that the likelihood surely has: the look that raises it is taken once more with outward rounding, and its lower end is H. (In plain numbers it can be above the ceilings, for ages that differ in the last digits, and then the piece with the best shape would be dropped. That happened on data of Theorem 8 with six scales.) The rounding of H and of the ceilings is a part of :math:`U - H`, so the method does not stop if it is more than :math:`\epsilon`, and
says so. The shape is known to about :math:`\sqrt{\delta / c}` by the ceilings alone, with :math:`\delta` the rounding of the value, and to :math:`\delta' / c` by the slope, with :math:`\delta'` that of the slope.

"There is no best answer" is said only where the rows decide it, by comparisons between ages. It is never said because of a number that came out close to another.

In numbers
----------

By the package's own code (``fit(..., solve=True)``, ``research/best_answer/solved_many_peaks/examples.py``), with :math:`\epsilon = 10^{-6}`. *Nothing on this page rests on these.*

.. list-table::
   :header-rows: 1
   :widths: 38 24 12 12 14

   * - Data
     - Best shape
     - Looks
     - Rounds
     - Gap at most
   * - The counting page's Theorem 7, three peaks, 200 units
     - 0.90575284
     - 140
     - 2
     - 3.4e-7
   * - The same, every count times 100
     - 0.90575284
     - 113
     - 2
     - 1.6e-8
   * - Theorem 8, :math:`K = 3, \rho = 40, N = 2000`
     - 23,862.484
     - 233
     - 2
     - 2.2e-10
   * - :math:`K = 5, \rho = 40, N = 5000`
     - 1,017,800.3
     - 413
     - 2
     - 1.7e-7
   * - :math:`K = 7, \rho = 20, N = 9000`
     - 28,160,013
     - 675
     - 2
     - 3.1e-7

On each the best shape is shown to be the only peak on its stretch, and is known to the digits given (Theorem 3 (b)). The highest values were looked for first, on a grid of shapes, some hundreds of values without a ceiling; so the pieces are few, and the rounds two.

The looks do not grow with the number of units: the first data with every count a hundred times as large take about as many. That is the ratio :math:`C / c` of Theorem 2 (b).

The Normal and the LogNormal
----------------------------

The proofs of Theorems 1 to 3 use of the family that (H) of the counting page holds, that there is a ceiling of the second order on a closed stretch, and that the ceilings beyond the ends tend to no more than the limits of the likelihood there. The first is true for the Normal with one mean, by Theorem 2 of the counting page, and for the second its Theorem 13 has a ceiling that is off by a constant times :math:`h^2`. **The third is not proven here** for its Theorems 14 and 15. If it is, Theorems 1, 2 (a) and (b) and 3 (a) hold for the two with :math:`k = 1 / \sigma^2` in the place of b. Theorem 3 (b) needs besides a range of the second slope as in the counting page's Theorem 18, which is for the hazard laws.

What is open
------------

- The third point for the Normal and the LogNormal.
- A formula for C where no exact failure has a window without an end (:math:`N_X = 0`). It would need a bound from below of the curvature in the rate, from the rows.
- How far the ends have to go: Lemma 5 says that they stand still in the end, and not where.
- Whether another method could do with fewer looks. (c) of Theorem 2 is about this method with these ceilings, and not about all.
