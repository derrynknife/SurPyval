:orphan:

The Weibull Shape for Any Rows in Any Windows
=============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2 and 3; Lemmas 1 and 2. In Lean with
limits: Theorem 4 (left out: right: that the peaks are found only to within the error of
the steps; the end: that the ceilings of Theorem 10 of ``counting_peaks.rst`` are that
near, and how the two signs are shown: Lean takes the signs themselves). Everything else
is worked out here, and Lean has not checked it, also where this page calls it proven.
:doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* With units found failed, intervals, and windows that end, the likelihood of a Weibull can have any number of peaks (``counting_peaks``, Theorem 8). So no one sum or product can serve from a place that does not depend on where the peaks are. What can be said is *when a place is near enough to a peak*: from what is worked out at that one place it is shown that there is exactly
one peak in a stated range about it, and that Newton's steps go there, with the error after each (Theorems 1 and 2). Every peak at which the likelihood bends down in all directions has such places about it (Theorem 3). With the ceiling of the counting page a search that ends finds the highest ones, and proves it (Theorem 4).

Near enough
-----------

:math:`\ell` is a function of :math:`m` numbers with continuous third slopes on an open convex set :math:`D`. At a point :math:`p_0` let :math:`g` be its slope and :math:`J` minus the matrix of its second slopes, and let :math:`J` be positive definite. Lengths are measured by :math:`|v| = \sqrt{v' J v}`, always with the :math:`J` of :math:`p_0`; near a peak that is a distance in standard errors. Newton's
step is :math:`s = J^{-1} g`, and :math:`|s|^2 = g' J^{-1} g`. :math:`D^3 \ell(p)[u, v, w]` is the third slope at :math:`p` along three directions. One known fact is used: if :math:`|D^3 \ell(p)[v, v, v]| \le \Lambda |v|^3` for all :math:`v`, then :math:`|D^3 \ell(p)[u, v, w]| \le \Lambda |u| |v| |w|` (Banach 1938, for a symmetric form and a length that comes from a product).

**Theorem 1.** *Let* :math:`\rho \ge 2 |s|`, *let the ball* :math:`|p - p_0| \le \rho` *be in* :math:`D`, *and* :math:`|D^3 \ell(p)[v, v, v]| \le \Lambda |v|^3` *in it. If*

.. math:: \Lambda \, \rho \le \tfrac12 , \qquad \text{so that } q := \Lambda |s| \le \tfrac14 ,

*then (a) there is exactly one point* :math:`p^*` *in the ball at which the slope is 0. It is a peak, and* :math:`\ell` *is strictly concave in the ball. (b)* :math:`|p^* - p_0| \le 1.18 \, |s|`, *and* :math:`\ell(p^*) - \ell(p_0) \le |s|^2 / (2 (1 - 2 q)) \le |s|^2`. *(c) Newton's steps from* :math:`p_0` *stay in the ball and go to* :math:`p^*`. *With*
:math:`e_i = \Lambda |p_i - p^*|`: :math:`e_0 \le 0.295`, :math:`e_1 \le \frac12 e_0^2` *and* :math:`e_{i+1} \le 0.76 \, e_i^2`, *so* :math:`e_1, \dots, e_5` *are at most* 0.044, 0.0015, :math:`1.8 \cdot 10^{-6}`, :math:`2.5 \cdot 10^{-12}` *and* :math:`5 \cdot 10^{-24}`.

*Proof.* Let :math:`J(p)` be minus the matrix of second slopes at :math:`p`. By the bound :math:`|v' (J(p) - J) w| \le \Lambda |p - p_0| |v| |w|`, at most :math:`\frac12 |v| |w|` in the ball. So :math:`v' J(p) v \ge \frac12 |v|^2 > 0` there for :math:`v \ne 0`, and :math:`\ell` is strictly concave in the ball. There can be one zero of the slope at most, and it is a peak.

(a) Let :math:`T(p) = p + J^{-1} \nabla \ell(p)`. Its matrix of slopes is :math:`J^{-1} (J - J(p))`, which makes no vector longer than :math:`\Lambda |p - p_0|` times itself. So in the ball :math:`T` brings two points to at most half their distance, and :math:`|T(p) - p_0| \le |s| + \int_0^{|p - p_0|} \Lambda t \, dt \le \frac12 \rho + \frac12 \Lambda \rho^2 \le \frac34 \rho`. A map of a closed ball into itself that brings points
nearer by a fixed share has a fixed point. There the slope is 0.

(b) Let :math:`d = |p^* - p_0| \le \rho`. As :math:`p^* = T(p^*)`, :math:`d \le |s| + \frac12 \Lambda d^2`. So :math:`d` is not between the roots of :math:`\frac12 \Lambda d^2 - d + |s|`, which are :math:`(1 \mp \sqrt{1 - 2 q}) / \Lambda`. The larger one is more than :math:`1.7 / \Lambda \ge 3.4 \rho`. The smaller one is :math:`2 |s| / (1 + \sqrt{1 - 2 q}) \le 1.18 |s|`. On the way
from :math:`p_0` to :math:`p^*` the second slope is at most :math:`- (1 - 1.18 q) \le - (1 - 2 q)`, and the first is at most :math:`|s|` at the start. So the gain is at most the highest value of :math:`|s| t - (1 - 2 q) t^2 / 2`.

(c) From a point :math:`p` of the ball Newton's step goes to :math:`p + J(p)^{-1} \nabla \ell(p)`. With :math:`\epsilon = p - p^*`, :math:`\nabla \ell(p) = - \int_0^1 J(p^* + \tau \epsilon) \epsilon \, d\tau`, so what is left is :math:`J(p)^{-1} \int_0^1 (J(p) - J(p^* + \tau \epsilon)) \epsilon \, d\tau`. The integral is a slope of at most :math:`\frac12 \Lambda |\epsilon|^2`, and :math:`J(p)^{-1}` makes of it
a step of at most :math:`1 / (1 - \Lambda |p - p_0|)` times that length. So :math:`e_{i+1} \le \frac12 e_i^2 / (1 - \Lambda |p_i - p_0|)`. At first :math:`e_0 \le 1.18 q \le 0.295`, and :math:`e_1 \le \frac12 e_0^2`. From then on :math:`|p_i - p_0| \le |p^* - p_0| + |p_i - p^*|`, which is at most :math:`(1.18 + 0.18) |s|`, as :math:`|p_1 - p^*| \le \frac12 \Lambda (1.18 |s|)^2 \le 0.18 |s|` and the later ones are less. So
the points are in the ball, :math:`\Lambda |p_i - p_0| \le 0.34`, and :math:`\frac12 / 0.66 < 0.76`. :math:`\blacksquare`

This is a form of the theorem of Newton and Kantorovich. What is left to do is to find :math:`\Lambda` for a Weibull from one look.

The third slopes of a Weibull
-----------------------------

The place is :math:`p = (b, \varphi)`, the hazard :math:`e^{\varphi + b t}` on the log age :math:`t`. A row knows a unit to have failed between :math:`p` and :math:`q` in the window from :math:`l` to :math:`c`, or at an age. For a stretch :math:`S` of log age, of the length :math:`\tau`, perhaps from minus infinity on, let

.. math:: \zeta_S = \varphi + \log \int_S e^{b t} dt , \qquad z_S = e^{\zeta_S} .

The row adds :math:`- z_{(l, p)} + G(z_{(p, q)}) - G(z_{(l, c)})` with :math:`G(z) = \log (1 - e^{-z})`, the second :math:`\varphi + b t` for a failure at an age and left out for :math:`q = \infty`, the third left out for :math:`c = \infty`.

**Lemma 1.** *Let* :math:`m_S`, :math:`V_S` *and* :math:`K_S` *be the mean, the variance and the third central moment of* :math:`t` *in* :math:`S` *under* :math:`e^{b t}`. :math:`V_S` *falls as* :math:`b > 0` *rises, and* :math:`|K_S| \le \min(\tau, 2 / b) \, V_S`.

*Proof.* From minus infinity :math:`V = 1 / b^2` and :math:`K = - 2 / b^3`. Else let :math:`x = b \tau / 2`. :math:`V = \tau^2 f`, :math:`f = \frac14 (1 / x^2 - 1 / \sinh^2 x)`, and :math:`K` is the slope of :math:`V` in :math:`b`. The slope of :math:`f` in :math:`x` is :math:`\frac12 (\cosh x / \sinh^3 x - 1 / x^3)`, below 0 as :math:`(\sinh x / x)^3 > \cosh x`. (The log of the left side less that of the right is 0 at 0, and its slope is
:math:`3 \coth x - 3 / x - \tanh x`. That times :math:`x \sinh x \cosh x` is :math:`3 x \cosh^2 x - 3 \sinh x \cosh x - x \sinh^2 x = 2 x + x \cosh 2x - \frac32 \sinh 2 x`, a power series in :math:`x` with the coefficients :math:`2^{2 j} / (2j)! \, (1 - 3 / (2 j + 1)) \ge 0` of :math:`x^{2j+1}` for :math:`j \ge 1`, and 0 for :math:`x`.) So :math:`V` falls and :math:`K \le 0`. And :math:`x^2 f = \frac14 (1 - (x / \sinh x)^2)`
rises, so :math:`f' \ge - 2 f / x`, which is :math:`K \ge - 2 V / b`. Last, :math:`|t - m| \le \tau`. :math:`\blacksquare`

**Lemma 2.** *Let* :math:`\eta = z / (e^z - 1)`. *In* :math:`\zeta = \log z` *the slopes of* :math:`G` *are* :math:`G_1 = \eta`, :math:`G_2 = - \eta (z + \eta - 1)`, :math:`G_3 = \eta [ (z + \eta - 1)(z + 2 \eta - 1) - z ]`. :math:`0 < G_1 < 1` *and it falls;* :math:`|G_2| \le \min (z, \eta z, 0.42)`, :math:`|G_3| \le \min(z, 0.43)`, *and* :math:`|G_3| \le \eta z^2` *for* :math:`z \ge 1`.
:math:`\eta z` *falls from* :math:`z = 1.6` *on, and* :math:`\eta z^2` *from* 2.9 *on.*

*Proof.* The slope of :math:`\eta` in :math:`\zeta` is :math:`\eta (1 - z - \eta)`, which gives the formulas. :math:`1 - z / 2 \le \eta \le 1`, so :math:`0 \le z + \eta - 1 \le z` and :math:`1 \le z + 2 \eta - 1 \le z + 1`. So :math:`|G_2| \le \eta z \le z`, and :math:`G_3` is between :math:`- \eta z` and :math:`\eta (z (z + 1) - z) = \eta z^2`. For :math:`z \le 1` both are at most :math:`\eta z \le z`, and :math:`\eta z = z^2 / (e^z - 1) < 1` always. The slope of the
log of :math:`z^a / (e^z - 1)` in :math:`z` is :math:`a / z - 1 / (1 - e^{-z})`, below 0 from 1.6 on for :math:`a = 2` and from 2.9 on for :math:`a = 3`.

*The numbers 0.42 and 0.43 rest on a computation in plain numbers.* On 400,001 places of :math:`\zeta` from -12 to 4, :math:`4 \cdot 10^{-5}` apart, :math:`|G_2|` is at most 0.4126 and :math:`|G_3|` at most 0.4261. Between two of them they change by at most :math:`2 \cdot 10^{-5}` times the largest slope: :math:`|G_3| \le 1.5` by the above, and
:math:`|G_4| \le \eta (z^3 + 3 z^2 + 2 z) < 11`, from the same bounds. Beyond, both are at most :math:`z < 10^{-5}`, or :math:`\eta z^2 < 10^{-18}`. :math:`\blacksquare`

**Theorem 2.** *At* :math:`p_0 = (b, \varphi)` *let* :math:`J` *be positive definite,* :math:`\rho > 0`, :math:`\beta = \sqrt{(J^{-1})_{bb}}` *and* :math:`\underline b = b - \rho \beta > 0`. *For each stretch let* :math:`\overline V_S` *be* :math:`V_S` *at* :math:`\underline b`, *and*

.. math::

    A_S = \sqrt{w' J^{-1} w} + \rho \beta^2 \overline V_S , \; w = (m_S, 1) , \qquad C_S = \beta^2 \overline V_S , \qquad T_S = \beta^3 \min(\tau, 2 / \underline b) \overline V_S , \qquad z^\pm_S = z_S e^{\pm \rho A_S} .

*In the ball* :math:`|p - p_0| \le \rho` *the third slope of the log-likelihood along any direction of the length 1 is at most*

.. math:: \Lambda = \sum_{\text{before}} n \, z^+ (A^3 + 3 A C + T) + \sum_{\text{ranges, windows}} n \left( \gamma_3 A^3 + 3 \gamma_2 A C + \gamma_1 T \right)

*in size, where* :math:`\gamma_1, \gamma_2, \gamma_3` *are what Lemma 2 allows for* :math:`|G_1|, |G_2|, |G_3|` *between* :math:`z^-` *and* :math:`z^+`: :math:`\gamma_1 = \eta(z^-)`; :math:`\gamma_2` *the least of* 0.42, :math:`z^+` *and, if* :math:`z^- \ge 1.6`, :math:`\eta z` *at* :math:`z^-`; :math:`\gamma_3` *the least of* 0.43, :math:`z^+` *and, if* :math:`z^- \ge 2.9`, :math:`\eta z^2` *at* :math:`z^-`.

*Proof.* Let :math:`v = (v_b, v_\varphi)` have the length 1. Then :math:`|v_b| \le \beta`, so :math:`b` stays above :math:`\underline b` in the ball. Along :math:`v` the slopes of :math:`\zeta_S` are :math:`v_\varphi + v_b m_S`, :math:`v_b^2 V_S` and :math:`v_b^3 K_S`. By Lemma 1 the last two are at most :math:`C` and :math:`T` in size anywhere in the ball. The first is :math:`w' v`, at most :math:`\sqrt{w' J^{-1} w}` at :math:`p_0`, and
in the ball :math:`m_S` is off by at most :math:`\rho \beta \overline V_S`, so it is at most :math:`A`. So :math:`\zeta_S` moves by at most :math:`\rho A`, and :math:`z_S` stays between :math:`z^-` and :math:`z^+`. The third slope of a function :math:`h(\zeta)` along the line is :math:`h''' \zeta'^3 + 3 h'' \zeta' \zeta'' + h' \zeta'''`. For :math:`h = - e^\zeta` all three are :math:`-z`. For :math:`h = \pm G`
they are those of Lemma 2. The term :math:`\varphi + b t` of a failure at an age has none. :math:`\blacksquare`

So one look gives :math:`g` and :math:`J`, then :math:`s`, then :math:`\Lambda` with :math:`\rho = 2 |s|`, and the test is :math:`\Lambda |s| \le \frac14`. *A place that does not pass has shown nothing:* not that there is no peak near, and not that Newton's steps go wrong. It is to be left for a nearer one. That is so too where :math:`J` is not positive definite or :math:`\underline b \le 0`.

*For which data.* All rows and windows, late entry included, in which every stretch that is not from the start has a length; a row whose range is its window is left out. A Gumbel is the same on the age.

**Theorem 3.** *Let* :math:`p^*` *be a peak at which* :math:`J` *is positive definite. Then there are a* :math:`\rho_1 > 0` *and a neighbourhood of* :math:`p^*` *in which Theorem 1 holds with the* :math:`\Lambda` *of Theorem 2 for every* :math:`\rho` *from* :math:`2 |s|` *to* :math:`\rho_1`. *So every place in it passes the test.*

*Proof.* Near :math:`p^*` :math:`J` is continuous, and all numbers of Theorem 2 are bounded, for :math:`\rho` below a bound that keeps :math:`\underline b > 0` (the :math:`\gamma` jump at 1.6 and 2.9, but are never above 1, 0.42 and 0.43). So :math:`\Lambda` stays below a number :math:`\Lambda_1`. Take :math:`\rho_1` at most :math:`1 / (2 \Lambda_1)`, and the neighbourhood so small that :math:`2 |s| \le \rho_1`, as :math:`|s| \to 0`. :math:`\blacksquare`

The whole
---------

*The curve.* At each :math:`b` the log-likelihood has one best :math:`\varphi` at most, and all peaks lie on that curve (``counting_peaks``, Theorems 1 and 2). Its Theorem 10 gives for a piece :math:`[u, v]` of :math:`b`, a line :math:`\varphi(b)` and a number :math:`f` a ceiling :math:`U`, above every member of the piece. If the slope in :math:`\varphi` is shown to be below 0 at :math:`f` above the line, *and* above 0 at :math:`f` below it, all over the piece, then the best :math:`\varphi` is within :math:`f` of the line. The first alone is enough for :math:`U`, but not for that: the best :math:`\varphi` may then be far below, or there may be none. :math:`U` is above the
highest value of the piece by a constant times :math:`(v - u)^2` at most. Its Theorem 11 gives a ceiling for all shapes below a :math:`b`, and one for all above a :math:`b`.

**Theorem 4.** (A search that ends.) *Keep the highest value* :math:`h` *found so far. Take two ends, and cut the shapes between them into pieces. An end is settled if the ceiling of Theorem 11 for all shapes beyond it is below* :math:`h`. *If it is not it is moved outwards, the lower one to half and the upper one to twice its shape, and what comes in is a new piece. A piece is settled*

- *if its ceiling is below* :math:`h`, *or*
- *if both signs are shown on it for some* :math:`f`, *and for the place in its middle, on the curve, Theorem 1 holds with the least* :math:`\rho \ge 2 |s|` *for which all* :math:`(b, \varphi)` *with* :math:`b` *in the piece and* :math:`\varphi` *within* :math:`f` *of the line are in the ball. The peak of the ball is then found by its steps, and* :math:`h` *raised to its value if that is higher.*

*Other pieces are cut in two. Ends and pieces are taken in turn, until all are settled. If the highest value is reached, if the ceilings beyond the ends come below it when the ends are far enough out, if at every shape some* :math:`\varphi` *is best, and if* :math:`J` *is positive definite wherever the highest value is reached, then the search ends. Whenever it ends, the highest of the peaks found is the best Weibull; and every best one is among them, or is within the steps' error of one that is.*

*Proof.* *It is right when it ends.* Beyond the ends, and in a piece of the first kind, no member is as high as :math:`h`, which has only risen since. In one of the second kind there is a best :math:`\varphi` at every shape, within :math:`f` of the line, by the two signs. So the curve lies in the ball, in which :math:`\ell` is strictly concave with its one highest point at the peak that was found. So no member anywhere is above the highest of the peaks found, and one that is level with it is one of them.

*It ends.* Let :math:`h^*` be the highest value. From some place outwards the ceilings beyond the ends are below it, so once :math:`h` is near enough to :math:`h^*` the ends move no more; and until then they move out until every place with this value is between them. The places :math:`p^*` with this value on the curve between the ends are peaks at which :math:`J` is positive definite, so each stands alone, and as the set is closed and bounded there are finitely many. About each take the neighbourhood and the :math:`\rho_1` of Theorem 3. A piece that has its middle in it and is small enough lies with its box in the ball of the radius :math:`\rho_1`, as :math:`f` goes to 0 with its length; and both signs are shown there, as the slope in :math:`\varphi` falls strictly through 0 at :math:`p^*`. So it is settled, and once one that holds a :math:`p^*` is, :math:`h = h^*`. On the rest of the curve the value is at most :math:`h^* - \epsilon` for some :math:`\epsilon > 0`, and the ceilings are below :math:`h^*` once the pieces are small. :math:`\blacksquare`

*What the assumption leaves out:* a highest point at which the likelihood is level to the second order in some direction. There no test of this kind passes, and the search does not end but says where it is.

*In numbers.* On the three-peak data of the counting page (200 units) the test passes up to 0.09, 0.013 and 0.06 standard errors from the three peaks, in the worst direction, and from there four steps give all digits. That is near: it is for places that a search has come to, and not for those of a coarse grid. *Where two peaks nearly meet* the place has to be nearer: with 23 units in the place of 12 in the fifth row of those data the lowest peak, at the shape 0.239, and the pass beside it, at 0.267, differ by 0.007 in the log-likelihood, and the test passes up to 0.0018 standard errors. With 23.5 the two have met. There is no peak then, and along the curve the test
nowhere comes below :math:`q = 15` there. The bounds of Theorem 2 take each row at its worst and use nothing of how a range and its window cancel.

**Not proven:** the effect of rounding on :math:`q`; how many pieces are needed.
