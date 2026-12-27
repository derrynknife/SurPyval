:orphan:

The Weibull Shape With Late Entry
=================================

*In plain words.* Units can come under watch when they already have some age. For failures at known ages and units still running, with any ages of entry, the best Weibull shape is again found by one equation. It says something plain: *weight every moment of watched time, on the log scale, by*
:math:`e^{b t}`; *the best shape is the one at which the mean of the watched log age is the mean log age of the failures* (Theorem 1). One look at the data at any shape tells how far off it is (Theorem 2), three to five steps from a place that is near enough give all digits but for rounding (Theorem 3),
and such a place is found in a number of looks known beforehand (Theorems 4 and 5). One rule serves for data with and without late entry. That is so for all data that have a best shape; by Theorem 1 the others are known beforehand.

"The first page" is ``weibull_direct_looks``.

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
If all entered late :math:`1 + b F = 1` at :math:`b = 0` whatever the data are, so nothing can be read from it there: take Halley's step for :math:`F` in :math:`b`, which is :math:`2 F F' / (2 F'^2 - F F'')`. :math:`F''` is the third central moment, from the same look. The same steps can be taken after :math:`q \le \frac14`, as Theorem 2 tells after each look how far off the answer is; only
for Newton's is it proven here how fast it gets better.

*In numbers.* A thousand failures from the start with :math:`R = 8` and :math:`c = 3`, :math:`l = 1/8` have :math:`h = 9`: at most 20 looks, and then five steps at the most. Such a bound is for the worst of all data. By computation, on 4,400 samples of 2 to 400 units, with late entry for none, some or all of them, with two groups, and with one failure a
thousand times later or a million times earlier, from the middle of the range, :math:`q \le \frac14` came after 2 to 4 looks in the median and 11 at most with Theorem 4. With Theorem 5, :math:`J = 10` and the proposals named, from the plain start :math:`\min \{ 1.28255 / \text{sd}(u), (1 + \log (N / n_M)) / M \}` moved into the range, 3 to 4 looks in the median and 6 at most were enough on 3,500 other such samples for :math:`|b F| \le 10^{-12}`
(:math:`|F|` if all entered late). The hardest data tried have few units from the start and up to :math:`10^7` late ones: there it was 5 in the median and 10 at most with Theorem 5, on 400 samples, and up to 26 with Theorem 4.

*An answer can be checked by itself.* However a shape was found, Theorem 2 says from one look how far it is from the best one. It needs :math:`R`, and nothing of the search.

What is not here
----------------

- *Rounding.* The integrals over a short stretch are small differences, and have to be worked out as integrals and not from :math:`e^{b u} - e^{b \lambda}`. How far rounding can move :math:`q` is **not proven**.
- *Units found failed, intervals, and windows that end.* The likelihood is then not :math:`I` alone, and it can have several peaks.
- The bounds of the first page do not contain :math:`R`, which one very early failure makes large. Those here do. For data without late entry both hold.
