:orphan:

The Weibull Shape With Late Entry
=================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 4, 5, 6, 7, 8 and 9; Lemmas 1 and
2. In Lean with limits: Theorem 3 (left out: the last digits of the bounds of ``q_3``,
``q_4``, ``q_5``: in Lean they are 1.9e-6, 2.7e-12, 5.4e-24). Everything else is worked
out here, and Lean has not checked it, also where this page calls it proven. :doc:`/What
Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* Units can come under watch when they already have some age. For failures at known ages and units still running, with any ages of entry, the best Weibull shape is again found by one equation. It says something plain: *weight every moment of watched time, on the log scale, by*
:math:`e^{b t}`; *the best shape is the one at which the mean of the watched log age is the mean log age of the failures* (Theorem 1). One look at the data at any shape tells how far off it is (Theorem 2), three to five steps from a place that is near enough give all digits but for rounding (Theorem 3),
and such a place is found in a number of looks known beforehand (Theorems 4 and 5). One rule serves for data with and without late entry. That is so for all data that have a best shape; by Theorem 1 the others are known beforehand.

The same holds for a Gompertz and for some processes of repairable systems (Theorem 6). Zeros split off (Theorem 7), and with all running units at one age it can be read from the plain fit, for seven families, whether a limited share says anything (Theorem 8). For a Weibull it can not: the plain fit can be a peak and another with a share below 1 be better (Theorem 9 and the example after it).

"The first page" is ``weibull_direct_looks``. What was known before is under "Earlier work" there and here.

The equation
------------

Unit :math:`i` (or :math:`n_i > 0` alike) is watched from the age :math:`a_i \ge 0` to :math:`x_i > a_i`, where it fails or is still running. There are :math:`r \ge 1` failures and :math:`N` units. All log ages :math:`t` are taken less the mean one of the failures: :math:`\lambda_i` for the entry, minus infinity for one at 0, and :math:`u_i` for the
end. Let :math:`n(t)` be the number under watch at :math:`t`, :math:`\sum n_i` over :math:`\lambda_i < t < u_i`, let :math:`n_0` be the number watched from the start, :math:`M` the largest :math:`u_i`, :math:`\alpha` the least of the finite :math:`\lambda_i` and :math:`u_i`, and :math:`R = M - \alpha`. Put

.. math:: I(b) = \int n(t) \, e^{b t} \, dt = \sum_i n_i \int_{\lambda_i}^{u_i} e^{b t} dt , \qquad F(b) = \frac{I'(b)}{I(b)} = E_b[t] ,

the mean of :math:`t` when the time under watch is weighted by :math:`e^{b t}`, for :math:`b > 0`, and if :math:`n_0 = 0` for every :math:`b`. :math:`\alpha \le 0`, as some failure is not later than the mean.

**Theorem 1.** *(a) At the shape* :math:`b` *and the scale that is best for it the log-likelihood is* :math:`- r \log I(b)` *and a number without* :math:`b`. *(b)* :math:`F` *rises strictly: its slope is the variance of* :math:`t` *under the same weights. So the best shape is the root of*

.. math:: F(b) = 0 , \qquad (1)

*and there is one peak at most. (c) If* :math:`n_0 > 0` *there is a best shape exactly if* :math:`M > 0`. *If all units entered late there is one exactly if* :math:`M > 0` *and* :math:`F(0) < 0`, *that is*

.. math:: \sum_i n_i (u_i^2 - \lambda_i^2) < 0 : \qquad (2)

*the middle of the time watched, on the log scale, is before the mean of the failures.*

*Proof.* (a) On this scale let the cumulative hazard be :math:`\theta e^{b t}`. The log-likelihood of the log ages is :math:`\sum_{\text{failed}} \log (\theta b \, e^{b u_i}) - \theta \sum n_i (e^{b u_i} - e^{b \lambda_i})`. The failures' :math:`u_i` add up to 0, and the last sum is :math:`b \, I(b)`. So it is :math:`r \log (\theta b) - \theta b \, I(b)`, highest at
:math:`\theta b = r / I(b)`, where it is :math:`r \log r - r - r \log I(b)`.

(b) :math:`\log I` has the slopes of the log of an integral of :math:`e^{b t}` over a measure: the mean and the variance, which is above 0.

(c) As :math:`b \to \infty` the weight gathers at :math:`M`, and :math:`F \to M`. With :math:`n_0 > 0` the integral of the units from the start, :math:`\int_{-\infty}^{u} e^{b t} dt = e^{b u} / b`, is all of :math:`I` in the limit as :math:`b \to 0`, and its mean :math:`u - 1/b` goes to minus infinity. So there is a root exactly if :math:`M > 0`. If :math:`n_0 = 0`, :math:`F` is continuous at 0, and there is a root above 0
exactly if :math:`F(0) < 0 < M`. :math:`F(0)` is :math:`\sum n_i (u_i^2 - \lambda_i^2) / (2 \sum n_i (u_i - \lambda_i))`. If :math:`F` has no root the likelihood goes on rising towards :math:`b \to 0` or :math:`b \to \infty`. :math:`\blacksquare`

With no late entry (1) is the equation of the first page: :math:`b \, I = \sum n_i e^{b u_i}`, so :math:`F = K' - 1 / b`.

One look
--------

**Lemma 1.** (The curvature changes slowly.) :math:`| F''(b) | \le (R + \frac{3}{b}) \, F'(b)` *for* :math:`b > 0`. *If all units entered late* :math:`| F''(b) | \le R \, F'(b)` *for every* :math:`b`.

*Proof.* Let :math:`m = F(b)`. :math:`F''` is the mean of :math:`(t - m)^3`, and :math:`F'` that of :math:`(t - m)^2`. So it is enough that on each part of the line the mean of :math:`|t - m|^3` is at most :math:`k = R + 3/b` times that of :math:`(t - m)^2`, and on a part with :math:`|t - m| \le k` this is plain. If all entered late, :math:`t` and :math:`m` are both in
:math:`[\alpha, M]`, and :math:`|t - m| \le R`.

If not, below :math:`\alpha` only the :math:`n_0` units are under watch, all of them. So there :math:`t = \alpha - y / b`, with :math:`y` of the exponential law with the mean 1.

*If* :math:`m \ge \alpha`, let :math:`d = m - \alpha \le R`. For :math:`t \ge \alpha`, :math:`|t - m| \le R`. Below, :math:`|t - m| = d + y / b`, and with :math:`g = 1/b` the means of its cube and square are :math:`d^3 + 3 d^2 g + 6 d g^2 + 6 g^3` and :math:`d^2 + 2 d g + 2 g^2`. The second times :math:`d + 3 g` is :math:`d^3 + 5 d^2 g + 8 d g^2 + 6 g^3`, not less than the first.

*If* :math:`m < \alpha`: :math:`m` is not below the mean of the part below :math:`\alpha`, which is :math:`\alpha - 1/b`. So for :math:`t \ge m` :math:`|t - m| \le R + 1/b`. Below :math:`m`, :math:`m - t` is :math:`1/b` times an exponential number again, as that law has no memory. The means of its cube and square are :math:`6 / b^3` and :math:`2 / b^2`. :math:`\blacksquare`

Let from here on

.. math:: k(b) = R + \frac{6}{b} \; \text{ if } n_0 > 0 , \quad k(b) = R \; \text{ if not}, \qquad q(b) = \frac{k(b) \, |F(b)|}{F'(b)} .

Where :math:`|b' - b| \le b / 2`, or always if :math:`n_0 = 0`,

.. math:: e^{- k(b) |b' - b|} \le \frac{F'(b')}{F'(b)} \le e^{k(b) |b' - b|} . \qquad (3)

For by Lemma 1 the log changes by at most :math:`R |b' - b| + 3 | \log (b' / b) |`, and :math:`|\log (1 + x)| \le 2 |x|` for :math:`|x| \le \frac12`.

**Theorem 2.** (How far off.) *If* :math:`q(b) \le \frac12`, :math:`F` *has a root* :math:`b^*`, *and*

.. math:: | b^* - b | \le \frac{- \log (1 - q(b))}{k(b)} \le 1.39 \, \frac{q(b)}{k(b)} .

*With units watched from the start that is at most* :math:`0.24 \, q(b)` *of* :math:`b`.

*Proof.* Go from :math:`b` a distance :math:`h = - \log (1 - q) / k` to the side on which :math:`F` comes nearer to 0. If :math:`n_0 > 0`, :math:`h \le 0.694 / k < b / 8`. By (3) :math:`F` changes on the way by at least :math:`F'(b) \int_0^h e^{- k s} ds = F'(b) (1 - e^{- k h}) / k = q F'(b) / k = |F(b)|`. So it passes 0. And :math:`- \log (1 - q) \le 2 q \log 2` for
:math:`q \le \frac12`, as it is convex, and :math:`1 / k \le b / 6`. :math:`\blacksquare`

(If all entered late the root can be 0 or below. Then there is no best Weibull, by Theorem 1.)

**Theorem 3.** (The steps.) *Let* :math:`b_{i+1} = b_i - F(b_i) / F'(b_i)`, *and* :math:`q_i = q(b_i)`. *If* :math:`q_0 \le \frac14` *then* :math:`q_{i+1} \le 0.73 \, q_i^2` *for all* :math:`i`, *and* :math:`b_i \to b^*`: :math:`q_1, \dots, q_5` *are at most* 0.046, :math:`1.6 \cdot 10^{-3}`, :math:`1.8 \cdot 10^{-6}`, :math:`2.4 \cdot 10^{-12}` *and*
:math:`5 \cdot 10^{-24}`.

*Proof.* Let :math:`q = q_i`, :math:`k = k(b_i)`. The step is :math:`q / k` long, at most :math:`q \, b_i / 6` if :math:`n_0 > 0`. On the way :math:`F'` differs from :math:`F'(b_i)` by at most :math:`F'(b_i) (e^{k s} - 1)` at the distance :math:`s`, by (3). With a slope that stayed the same :math:`F` would come to 0. So

.. math:: |F(b_{i+1})| \le F'(b_i) \int_0^{q/k} (e^{k s} - 1) ds = \frac{F'(b_i)}{k} (e^q - 1 - q) .

:math:`F'(b_{i+1}) \ge e^{-q} F'(b_i)`, and :math:`k(b_{i+1}) \le k / (1 - q / 6)`, as :math:`b_{i+1} \ge (1 - q / 6) b_i`. So :math:`q_{i+1} \le e^q (e^q - 1 - q) / (1 - q/6)`. That over :math:`q^2` rises with :math:`q` and is below 0.73 at :math:`\frac14`. The rest is Theorem 2. :math:`\blacksquare`

*As a product.* :math:`b^* = b_0 \prod_i (1 - F(b_i) / (b_i F'(b_i)))`. For a :math:`b^*` at or beside 0 with all units late a sum is the better picture, and :math:`k = R` does not see it.

A place that is near enough
---------------------------

**Lemma 2.** (Two ends.) *Let there be a best shape* :math:`b^*`. *Let* :math:`n_M` *units end at* :math:`M`, *and let* :math:`a \ge 0` *be the largest of their* :math:`\lambda_i`, *or 0. Let* :math:`c` *be the root of*

.. math:: (c M - 1) \, e^{c M} - (c a - 1) \, e^{c a} = \frac{N}{n_M} . \qquad (4)

*Then* :math:`b^* \le c`. *And* :math:`b^* \ge l`, *with*

.. math:: l = \min \left( \frac1R , \; \frac1M \sqrt{\frac{2 \, n_0}{e N}} \right) \text{ if } n_0 > 0 , \qquad l = \frac{4 \, |F(0)|}{R^2} \text{ if not} .

*Proof.* The left side of (4) is :math:`\int_{c a}^{c M} s e^s ds = c^2 \int_a^M t e^{c t} dt`, which rises from 0 without end. The parts of :math:`I'(b)` from :math:`t > 0` are at least :math:`n_M \int_a^M t e^{b t} dt`, and those from :math:`t < 0` at least :math:`- N \int_{-\infty}^0 |t| e^{b t} dt = - N / b^2`. So :math:`F(b) \ge 0` at :math:`b = c`.

*From the start.* The parts from :math:`t > 0` are at most :math:`N \int_0^M t e^{b t} dt \le \frac12 N M^2 e^{b M}`. As all :math:`n_0` are under watch below :math:`\alpha \le 0`, those from below add at most :math:`- n_0 \int_{- \infty}^{\alpha} |t| e^{b t} dt = - n_0 e^{b \alpha} (1 + b |\alpha|) / b^2`. So :math:`F(b) \le 0` if :math:`(b M)^2 e^{b R} \le 2 n_0 / N`, and with :math:`b R \le 1` if :math:`(b M)^2 \le 2 n_0 / (e N)`.

*All late.* :math:`t` lies in a range of the length :math:`R`, so :math:`F' \le R^2 / 4`, and :math:`F(l) \le F(0) + l R^2 / 4 = 0`. :math:`\blacksquare`

For units watched from the start to :math:`M` (4) gives the :math:`B / M` of the first page.

**Theorem 4.** (The search.) *Keep two ends of a range that holds* :math:`b^*`, *at first* :math:`l` *and* :math:`c`, *and start anywhere between them. After each look with* :math:`q > \frac14` *move the end that the sign of* :math:`F` *tells to the place of the look. Go next to Newton's place,* :math:`b - F / F'`, *if it is between the ends and the last look has at least halved the range; if not to the
middle. The length and the middle are taken on the log scale if* :math:`n_0 > 0`, *and on that of* :math:`b` *if not. Then* :math:`q \le \frac14` *after at most* :math:`2 h + 2` *looks, with*

.. math:: h = \left\lceil \log_2 \max \left( 1 , \; \tfrac{1}{0.214} (R c + 6) \log \tfrac{c}{l} \right) \right\rceil \text{ if } n_0 > 0 , \qquad h = \left\lceil \log_2 \max (1 , \; 4.5 \, R \, (c - l)) \right\rceil \text{ if not} ,

*and from there Theorem 3 holds.*

*Proof.* A look in the middle halves the range. If a look has not halved it, the next one is in the middle. So of any two looks in a row one halves it, and after :math:`2 h + 1` looks it is at most :math:`2^{-h}` times as long as at first. The next look, at :math:`b`, is in it. It is left to show that then :math:`q(b) \le \frac14`.

Let :math:`\delta = |b - b^*|`. If :math:`k(b) \, \delta \le \log \frac54`, (3) gives :math:`|F(b)| \le F'(b) (e^{k \delta} - 1) / k`, so :math:`q \le \frac14`. (If :math:`n_0 > 0`, :math:`\delta` is then at most :math:`0.224 \, b / 6`.) If :math:`n_0 = 0`, :math:`\delta \le (c - l) / (4.5 R (c - l))`, and :math:`1 / 4.5 < \log \frac54 = 0.2231`. If :math:`n_0 > 0`, the log length is at most :math:`w = 0.214 / (R c + 6)`, so
:math:`k(b) \delta \le (R b + 6)(e^w - 1) \le (R c + 6) \, w \, e^w \le 0.214 \, e^{0.036} < 0.2231`. :math:`\blacksquare`

**Theorem 5.** (Better steps, and still a bound.) *Let any other place be proposed after each look, by whatever means. In the rule of Theorem 4 go to it instead of Newton's place if it is between the ends and*

- *the last look has at least halved the range, or*
- *the last look has at least halved* :math:`|b F|` (*or* :math:`|F|`, *if all entered late*) *since the last look at which a proposal was taken, or was the first, and this has been the reason fewer than* :math:`J` *times;*

*and else to the middle. Then* :math:`q \le \frac14` *after at most* :math:`2 h + 2 + J` *looks.*

*Proof.* Take the looks before the range has been halved :math:`h` times. One that did not halve it is followed by one in the middle, which does, or by one of the at most :math:`J` of the second kind. So those that do not halve it are at most :math:`J + 1` more than those that do, and after :math:`2 h + 1 + J` looks it has been halved :math:`h` times. The rest is as before.
:math:`\blacksquare`

*Good proposals.* As for data without late entry, with :math:`S = b I`, :math:`1 + b F = b S' / S`. If :math:`n_0 > 0` and this is above 0, take Halley's step for :math:`h = \log (1 + b F)` in :math:`\log b`, the factor of the first page with :math:`m = F + 1/b`, :math:`K'' = F' - 1 / b^2` and :math:`K''' = F'' + 2 / b^3`.
If all entered late :math:`1 + b F = 1` at :math:`b = 0` whatever the data are, so nothing can be read from it there: take Halley's step for :math:`F` in :math:`b`, which is :math:`2 F F' / (2 F'^2 - F F'')`. :math:`F''` is the third central moment, from the same look. The same steps can be taken after :math:`q \le \frac14`, the one in :math:`\log b` only where :math:`|b F| \le \frac12`, and Newton's else. Theorem 2 tells after each look how far off the answer is.

*How fast Halley's step for* :math:`F` *gets better if all entered late.* From :math:`q \le \frac14` the next :math:`q` is at most :math:`1.72 \, q^2`: by the bound below 0.108, 0.0144, 2.2e-4, 4.5e-8 and 2e-15 after one to five steps. Let :math:`k = R` and :math:`a = F F'' / (2 F'^2)`. By Lemma 1 :math:`|a| \le q / 2`. The step is :math:`\delta = - (F / F') / (1 - a)`, so :math:`k |\delta| \le q' := q / (1 - q / 2)`. As
:math:`|F''| \le k F'`, :math:`F'` changes by a factor between :math:`e^{-q'}` and :math:`e^{q'}` on the way, and :math:`F` after the step differs from :math:`F + F' \delta = - F a / (1 - a)` by at most :math:`F' (e^{q'} - 1 - q') / k`. So the next :math:`q` is at most

.. math:: e^{q'} \left( e^{q'} - 1 - q' + \frac{q^2 / 2}{1 - q / 2} \right) ,

which is a power series in :math:`q` that begins with :math:`q^2` and has no term below 0; divided by :math:`q^2` it is largest at :math:`q = \frac14`, where it is 1.719. This is a bound for the worst case: near the answer the step triples the digits, as Halley's does.

*And for Halley's step in* :math:`\log b` *with units from the start.* Let :math:`q \le \frac14` and :math:`|b F| \le \frac12`. Then the next :math:`q` is at most :math:`0.94 \, q`, and at most :math:`0.6 \, q` if :math:`q \le \frac18`. So after :math:`12 + n` steps, each of them this one or Newton's, :math:`q \le \frac18 \, 0.6^n`. In outline: put :math:`x = b F`, :math:`y = b^2 F'`,
:math:`z = b^3 F''` and :math:`\beta = b k \ge 6`. Then :math:`\beta |x| = q y \le y / 4`, and :math:`|z| \le (\beta - 3) y` by Lemma 1. For such numbers the step leaves of the tangent of :math:`F`, that is of :math:`F + F' \delta`, at most :math:`0.364 \, |F|`. So :math:`p = k |\delta| \le 1.364 \, q`, and as above, with the :math:`k` of the new place, the next :math:`q` is at most

.. math:: \frac{e^p \left( 0.364 \, q + e^p - 1 - p \right)}{1 - p / 6} .

The bound on :math:`b F` is needed: the step's divisor has a zero near :math:`b F = -0.86`, and beside it the step has no limit. This is met: with :math:`5 \cdot 10^8` units running at 0, two failures at 1 and two at 3.187, one look with :math:`q = 0.248` has :math:`b F = -0.863`, and the step would take :math:`b` times :math:`2 \cdot 10^{-19}`. (That is outside the two ends, so it was never gone to.)
On 3.4 million samples made to be hard, of 40 to :math:`10^8` units and more, the condition changed the way in five and the answer in none by more than its last digit or two; no fit took a look more.

*In numbers.* A thousand failures from the start with :math:`R = 8` and :math:`c = 3`, :math:`l = 1/8` have :math:`h = 9`: at most 20 looks, and then five steps at the most. Such a bound is for the worst of all data. By computation, on 4,400 samples of 2 to 400 units, with late entry for none, some or all of them, with two groups, and with one failure a
thousand times later or a million times earlier, from the middle of the range, :math:`q \le \frac14` came after 2 to 4 looks in the median and 11 at most with Theorem 4. With Theorem 5, :math:`J = 10` and the proposals named, from the plain start :math:`\min \{ 1.28255 / \text{sd}(u), (1 + \log (N / n_M)) / M \}` moved into the range, 3 to 4 looks in the median and 6 at most were enough on 3,500 other such samples for :math:`|b F| \le 10^{-12}`
(:math:`|F|` if all entered late). The hardest data tried have few units from the start and up to :math:`10^7` late ones: there it was 5 in the median and 10 at most with Theorem 5, on 400 samples, and up to 26 with Theorem 4.

*An answer can be checked by itself.* However a shape was found, Theorem 2 says from one look how far it is from the best one. It needs :math:`R`, and nothing of the search.

Other laws with the same equation
---------------------------------

Let a hazard, or the rate of a repairable system's events, be :math:`\mu \, k(t) \, e^{\theta g(t)}` with a known :math:`k \ge 0` and :math:`g`. With :math:`r` events at the times :math:`t_f` and :math:`n(t)` units under watch the log-likelihood is, but for a number,

.. math:: r \log \mu + \theta \sum_f g(t_f) - \mu \int n(t) \, k(t) \, e^{\theta g(t)} dt . \qquad (5)

Let :math:`\bar g` be the mean of the :math:`g(t_f)`, and :math:`E_\theta` the mean over the time under watch, weighted by :math:`n k e^{\theta g}`.

**Theorem 6.** *Let* :math:`g` *lie between* :math:`\alpha` *and* :math:`M` *over the time under watch (where* :math:`n k > 0`), *no closer bounds being possible, with* :math:`R = M - \alpha` *finite and above 0. (a) At* :math:`\theta` *and the best* :math:`\mu` *(5) is* :math:`- r \log \int n k \, e^{\theta (g - \bar g)} dt` *and a number without* :math:`\theta`. *So the best* :math:`\theta` *among all real numbers is the one root of*

.. math:: F(\theta) = E_\theta[g] - \bar g = 0 ,

*and there is one exactly if* :math:`\alpha < \bar g < M`. *(b) It is above 0 exactly if* :math:`E_0[g] < \bar g`, *0 if they are equal, and else below. (c)* :math:`F' > 0` *and* :math:`|F''| \le R F'`, *so Theorems 2 and 3 hold with* :math:`k = R`, *on both sides of 0. And* :math:`|\theta^*| \ge 4 |F(0)| / R^2`.

*Proof.* (a) is as Theorem 1 (a). As :math:`\theta \to \infty` the weight gathers where :math:`g` is near :math:`M`, and as :math:`\theta \to - \infty` where it is near :math:`\alpha`; the mean is always strictly between. (b) :math:`F` rises. (c) :math:`F'` is the variance and :math:`F''` the third central moment of :math:`g`, which is within :math:`R` of its mean. The rest is as for units that
all entered late: (3) and the proofs of Theorems 2 and 3 use nothing else, and :math:`F' \le R^2 / 4`. :math:`\blacksquare`

A second end for the search is found by doubling :math:`4 |F(0)| / R^2` until the sign of :math:`F` changes; then the rules of Theorems 4 and 5 for :math:`n_0 = 0` do.

- *Gompertz,* the hazard :math:`\mu e^{\nu x}`: :math:`g` is the age. *The best* :math:`\nu` *is the one at which the mean age under watch, weighted by* :math:`e^{\nu x}`, *is the mean age of the failures.* There is one unless all failures are at the greatest age that anybody reached. (The mean age of the failures is above the least age under watch, as each unit was watched before it failed.) It is above 0, a rising hazard,
  exactly if the plain mean age under watch is below the failures' mean age,

  .. math:: \frac{\sum_i n_i (x_i^2 - a_i^2)}{2 \sum_i n_i (x_i - a_i)} < \bar x_{\text{failed}} .

  :math:`R` is at most the greatest age. *With* :math:`\nu \le 0` *the best answer is as good as any other:* at 0 it is the Exponential, and below 0 a law under which the share :math:`e^{- \mu / |\nu|}` of the units never fails. If only :math:`\nu > 0` is allowed there is then no best Gompertz: the likelihood falls from :math:`\nu = 0` on, and the best that is approached is the Exponential.
- *The log-linear Poisson process* (Cox and Lewis), the rate :math:`e^{\alpha + \beta t}` of one system or several, each watched from any time to any time: :math:`g` is the time, :math:`\bar g` the mean time of all events. A rising rate exactly if the events come later in the mean than the time under watch.
- *Goel and Okumoto's process*, the rate :math:`a b e^{- b t}`: the same with :math:`\theta = - b`, and only :math:`b > 0` allowed. There is a best one exactly if the events are earlier in the mean than the time under watch, for one system watched from 0 to :math:`T` earlier than :math:`T / 2`, and later than the first moment watched.
- *Yamada's delayed S-shaped process*, the rate :math:`a b^2 t e^{- b t}`: :math:`k(t) = t`. For one system from 0 to :math:`T`: exactly if the mean time is below :math:`\frac23 T`. *The Rayleigh process*, a rate in proportion to :math:`t e^{- \theta' t^2}`: :math:`g = t^2`, :math:`k = t`, exactly if the mean of the squares is below :math:`T^2 / 2`.
- *An Exponential with one covariate* :math:`z`, the hazard :math:`\mu e^{\theta z}`, in proportional hazards: :math:`g = z`, and the time under watch counts for its unit. There is a best :math:`\theta` exactly if the failures' mean covariate is strictly between the least and the greatest among the units.
- *A Weibull, a Gumbel, and the power-law process* (Crow, Duane) are the case of this page with :math:`g = \log t`, or :math:`t` from minus infinity on. If every system is watched from 0, :math:`\alpha = - \infty`, and Theorem 6 does not apply but Theorems 1 to 5 do. For one system from 0 to :math:`T` :math:`F = \log T - 1 / b - \bar g`, which gives the known :math:`b = r / \sum \log (T / t_f)`.

Zeros
-----

With *zero inflation* a unit has failed at the age 0 with the chance :math:`f_0`, and else follows the law: the chance to run beyond an age :math:`x > 0` is :math:`(1 - f_0) S(x)`.

**Theorem 7.** *Let the data be* :math:`z \ge 1` *zeros, failures at known ages above 0, and units still running, with entry at 0 or late, above 0. Let* :math:`n_s` *be the number of units watched from 0 that were not zeros, and* :math:`n_s \ge 1`. *Then the log-likelihood is*

.. math:: z \log f_0 + n_s \log (1 - f_0)

*and the log-likelihood of the law alone on the rows that are not zeros. So the best answers are* :math:`f_0 = z / (z + n_s)` *with the best answers of the law on those rows, whatever the law is.*

*Proof.* A zero adds :math:`\log f_0`. A unit watched from 0 adds :math:`\log (1 - f_0)` and what the law adds. One that entered at :math:`a > 0` is seen given that it ran beyond :math:`a`, and :math:`(1 - f_0) f(x) / ((1 - f_0) S(a))` is without :math:`f_0`; so for a unit still running. The two parts have no number in common. :math:`\blacksquare`

*Where it does not split:* a unit found failed by an age :math:`x`, whose chance is :math:`f_0 + (1 - f_0) F(x)`; a range from 0; and a window that ends. With no zeros :math:`f_0 = 0` is best, and with nothing else there is no law to fit.

A limited share, with all running units at one age
--------------------------------------------------

A share :math:`p \le 1` of the units can fail at all, with the chance :math:`F_\theta(x)` by the age :math:`x`. There are :math:`r \ge 1` failures at known ages, and :math:`m \ge 1` units still running, all at one age :math:`T` that no failure is beyond. :math:`N = r + m`. Let :math:`L_R(\theta) = \sum_f \log (f_\theta(x_f) / F_\theta(T))`, the log-likelihood of the failures
alone, given that they failed by :math:`T`.

**Theorem 8.** *(a) For every law and every* :math:`\theta`, *with* :math:`B(q) = r \log q + m \log (1 - q)`,

.. math:: \ell(\theta, p) = B(p F_\theta(T)) + L_R(\theta) ,

*and the best* :math:`p` *is* :math:`\frac{r}{N} / F_\theta(T)` *if that is at most 1, and else 1. (b) If* :math:`L_R` *has a highest point* :math:`\hat \theta` *and* :math:`F_{\hat \theta}(T) \ge r / N`, *then it is the best answer, with that* :math:`p`. *(c) Let* :math:`\theta_1` *be a best answer of the plain fit,* :math:`p = 1`. *If*

.. math:: F_{\theta_1}(T) > \frac rN \qquad (6)

*then* :math:`p = 1` *is not best. (d) For the Normal, LogNormal, Gamma, Beta, InverseGaussian, Exponential and Rayleigh:* :math:`(\theta_1, 1)` *is the best answer, and the only one, exactly if (6) is false. If (6) is true a best answer, where there is one, has* :math:`p = \frac rN / F_\theta(T) < 1` *and the* :math:`\theta` *of the failures alone.*

*Proof.* (a) A failure adds :math:`\log (p f)`, a running unit :math:`\log (1 - p F(T))`. Put :math:`p f = p F(T) \cdot f / F(T)`. :math:`B` rises up to :math:`r / N` and falls after it, and :math:`p F_\theta(T)` can be all numbers up to :math:`F_\theta(T)`.

(b) :math:`\ell \le B(r / N) + L_R(\hat \theta)` for every member, and this one reaches it.

(c) The slope in :math:`p` at :math:`(\theta_1, 1)` is :math:`B'(F) F` with :math:`F = F_{\theta_1}(T)`, below 0 by (6). So a :math:`p` a little less is better, and the plain fit is the best with :math:`p = 1`.

(d) If (6) is false the slope in :math:`p` at :math:`(\theta_1, 1)` is 0 or above, and that in :math:`\theta` is 0. By Theorem 5 of ``limited_share``, which is for these families in this case, such a member is the only highest point. If (6) is true the best has :math:`p < 1` by (c), so :math:`p F_\theta(T) = r / N` by (a), and :math:`\ell = B(r/N) + L_R` near it, so the slope of :math:`L_R` is 0 there.
:math:`L_R` has no other such place, being strictly concave in the numbers :math:`\theta` of that page. :math:`\blacksquare`

In words, for the families of (d): *fit the plain law. If it expects no more failures by* :math:`T` *than there were, the limited share is 1 and adds nothing. If it expects more, the share is below 1.*

**Theorem 9.** (The Weibull.) *Let there be failures at two different ages, all running units at* :math:`T`, *and let* :math:`b_1` *be the shape of the plain fit. Its chance of failure by* :math:`T` *is* :math:`1 - e^{-c_1}`, :math:`c_1 = r / (\sum_f (x_f / T)^{b_1} + m)`. *(a) A peak with* :math:`p = 1` *can only be the plain fit. It is one if* :math:`1 - e^{-c_1} < r / N`, *and none if* :math:`1 - e^{-c_1} > r / N`. *(If the two are equal it need not be one.) (b) If* :math:`r / N \ge 1 - e^{-3} = 0.9502` *there is one peak
in all: that one, also if the two are equal, or if* :math:`1 - e^{-c_1} > r / N` *one with* :math:`p < 1`.

*Proof.* Let :math:`t = \log (x / T) \le 0`, :math:`c` the cumulative hazard at :math:`T`, and :math:`\sigma(b) = \sum_f e^{b t_f}`. The plain log-likelihood is :math:`P(b, c) = r \log (b c) + b \sum t_f - c \, (\sigma(b) + m)`, and :math:`L_R = P + m c - r \log (1 - e^{-c})`. By Theorem 8 (a) the best over :math:`p` is :math:`P` for :math:`c \le c_0 := - \log (1 - r/N)`, and :math:`B(r/N) + L_R` for :math:`c \ge c_0`. The two and their slopes agree at
:math:`c_0`, where :math:`B' = 0`. At a given :math:`b` both are strictly concave in :math:`c`: for :math:`L_R` the second slope is :math:`- r / c^2 + r e^{-c} / (1 - e^{-c})^2 < 0`, as :math:`2 \sinh (c / 2) > c`. So there is one best :math:`c`, and all peaks lie on one curve over :math:`b`. The best :math:`c` is at most :math:`c_0` exactly if that of :math:`P`, :math:`r / (\sigma(b) + m)`, is. This rises with :math:`b`. So there is a :math:`b_0`, perhaps 0 or
infinity, with :math:`p = 1` on the curve for :math:`b \le b_0` and :math:`p < 1` beyond, and the curve's height has a continuous slope.

(a) For :math:`b \le b_0` the height is that of the plain fit, :math:`- r \log I(b)` with :math:`t` from the failures' mean, strictly concave by Theorem 1. So it has a peak below :math:`b_0` exactly if :math:`b_1 < b_0`, that is if :math:`c_1 < c_0`, and it is that of the plain fit. The slope at :math:`b_0` is that of the plain fit, so a peak at :math:`b_0` itself needs :math:`b_1 = b_0`; and with :math:`b_1 > b_0` none has :math:`p = 1`.
If :math:`b_1 = b_0` the slope is 0 there, and beyond it can rise. *An example:* 10 failures at 0.539876061381642, one at 0.00559339874858397, and 100 units still running at :math:`T = 1`. With the ages rounded so, the plain fit has the shape 1 to 10 digits, and :math:`F(T) = r / N = 11 / 111` to 12. The shape 1.01 with :math:`p = 0.7541` has a log-likelihood that is :math:`5.3 \cdot 10^{-5}` higher,
and 1.1 with :math:`p = 0.26853` one that is 0.0051 higher. (An earlier text of this page said that the plain fit is a peak there too. That was wrong.)

(b) :math:`c_0 \ge 3`. Beyond :math:`b_0` the height is that of failures with one right truncation, on which :math:`c \ge 3`: there its slope falls at each of its zeros (``counting_peaks``, Theorem 9). So once at 0 or below it is below 0 from there on. If :math:`b_1 \le b_0` the slope at :math:`b_0` is at most 0, so it is below 0 beyond, where there is no peak, and the plain fit is one. If :math:`b_1 > b_0` it is above 0 at :math:`b_0`, and there is one zero beyond at most, a peak. There is one, as the height goes to minus infinity with
:math:`b \to \infty`: it is at most :math:`B(r/N) + \max_c L_R`, and :math:`L_R \le r \log (b c) + b \sum t_f - c \sigma(b) + r \max(0, - \log(1 - e^{-c}))`, whose highest value over :math:`c \ge c_0` is at most :math:`r \log b + b (\sum t_f - r \max t_f)` and a number, and the bracket is below 0 with two different ages. :math:`\blacksquare`

**With fewer failed there can be two peaks, and the one with** :math:`p < 1` **can be the better.** Eleven failures at 90, one at 39, and 100 units still running at :math:`T = 100`. The plain fit has the shape 5.912 and the scale 144.53, with :math:`F(T) = 0.107126`, which is a little below :math:`r / N = 12 / 112 = 0.107143`: (6) is false, and by Theorem 9 (a) it is a peak, with the log-likelihood -82.3878. But the shape 12.640 and the scale 90.048 with
:math:`p = 0.10969` have -82.1502 (both worked out in 50 digits; anyone can put the second in and see that it is more likely than the plain fit, which by Theorem 1 is the best with :math:`p = 1`). So for a Weibull (6) is enough for :math:`p < 1`, but not needed. The failures seen are mostly close together and one is far below: a steep law for a few of the units, or a flatter one for all, whose failures are for the most part still to come.

*What to do for a Weibull,* unless :math:`r / N \ge 0.9503` (a little above :math:`1 - e^{-3}`): look for both. The plain fit counts if (6) is false; the failures alone, with a right truncation at :math:`T`, give the others, those of their peaks with :math:`F(T) > r / N`, each with :math:`p = \frac rN / F(T)`. The highest is the best answer, by the proof above.

*By computation,* on 20,000 made-up samples with failures at two to four ages for each of 47 shares :math:`r / N`: the two peaks came up in under 1 in 100 of them, at shares up to 0.90, and in most of those the one with :math:`p < 1` was the better. **Not proven:** that there are never two peaks with :math:`p < 1`; none was found.

Earlier work
------------

For data without late entry see "Earlier work" in ``weibull_direct_looks``: an error limit from one look, and halving from any start, are known there. For late entry this is what we have read ourselves:

- *Condition (2) is known for failures alone with one entry age* :math:`a` *for all.* Malevergne, Pisarenko and Sornette (2003, `arXiv:physics/0305089 <https://arxiv.org/abs/physics/0305089>`__, appendix A, (56)) give it as necessary and sufficient, and Kizilersü, Kreer and Thomas (*Austrian Journal of Statistics* 45(3), 2016, (10)) as needed: with :math:`y_i = \log (x_i / a)`,

  .. math:: 2 \, \bar y^2 > \overline{y^2} .

  That is (2) when all :math:`\lambda_i` are the same: then :math:`\lambda = - \bar y`, :math:`u_i = y_i - \bar y` and :math:`\overline{u^2} - \lambda^2 = \overline{y^2} - 2 \bar y^2`. In (2) the entry ages may differ, and units may still be running. The rule in :math:`y` is not to be used then, nor do they say that it is: failures at 12, 11, 21 and 14 with entries at 10, 10, 1 and 10 have a best Weibull,
  with the shape 2.8945 and the scale 14.282, where it says that there is none; and 30, 3, 3 and 3 with entries at 10, 2, 2 and 2 have none, where it says that there is one.
- *The equation (1) with any entry ages and units still running.* Kundu, Mitra and Ganguly (2020, `arXiv:2008.07966 <https://arxiv.org/abs/2008.07966>`__) have it for failures of two causes with one shape. With :math:`w(b) = b \, I(b)` they prove one peak if :math:`w w'' - w'^2 \ge 0` at every shape, and leave the other data open. Theorem 1 (b) needs no condition, as it is :math:`I` and not :math:`w` that is a sum of :math:`e^{b t}`
  over the time under watch. If all units entered late theirs never holds: :math:`w(b)` is then close to :math:`b \, I(0)` for a small :math:`b`, and :math:`w w'' - w'^2` to :math:`- I(0)^2`.

*Several causes with one shape.* If the cause of each failure is known, the log-likelihood with the best rate for each cause is that of Theorem 1 (a) and a number without :math:`b`, as the rates share out :math:`r / I(b)` by the numbers of failures. So Theorems 1 to 5 hold for them as they stand, for any number of causes with a failure each.

What is not here
----------------

- *Rounding.* The integrals over a short stretch are small differences, and have to be worked out as integrals and not from :math:`e^{b u} - e^{b \lambda}`. How far rounding can move :math:`q` is **not proven**.
- *Units found failed, intervals, and windows that end.* The likelihood is then not :math:`I` alone, and it can have several peaks.
- The bounds of the first page do not contain :math:`R`, which one very early failure makes large. Those here do. For data without late entry both hold.
