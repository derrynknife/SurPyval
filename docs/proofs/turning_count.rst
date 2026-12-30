:orphan:

Counting the Peaks by Going Round Them
======================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean with limits: Theorem 1 (left out: functions that
are not polynomials, and how fast the error falls); Theorem 4 (left out: that a bracket
holds a level point, that a ring's N is the number of them, that the rings and what is
left reach from end to end, and which brackets are peaks); Theorem 5 (left out: (d); how
the slope follows from the sums; (b) and (c) are for one shape at a time; a Gumbel or
GumbelLEV); Theorem 7 (left out: (a), (c) and (d); (b) is for one shape at a time; a
Gumbel or GumbelLEV). Everything else is worked out here, and Lean has not checked it,
also where this page calls it proven. :doc:`/What Is Proven` says what the difference
is.

.. (the end of what Lean has)

*In plain words.* The likelihood of a Weibull can have more than one peak. :doc:`counting_peaks` turns the landscape into
one curve, whose humps are the peaks, and counts them by cutting the curve into strips. This page counts them from outside.
Let the shape be a complex number and go once round a stretch of shapes. The slope of the curve, seen as an arrow, turns round once for each
place inside at which it is 0. That is a whole number, so it is exact as soon as it is known to within a half, and no place is missed for lying between the points
that were looked at. A ring needs a few dozen points for that.

The page has seven theorems. Theorem 1 gives the number as a limit that is reached very fast. Theorems 2 to 4 make a proof of it for one set of data. Theorems 5 and 6 are for the two ends, shapes near 0 and
very large ones, for data on which Theorems 16 and 17 of :doc:`counting_peaks` say nothing. Theorem 7 is for the stretches that a ring does not settle, where the slope is as small as :math:`e^{-1000}` and its sign can still be known.
``model.solution.count_optima()`` uses 2 to 7.

What is counted
---------------

The rows are those of :doc:`counting_peaks`, *The count for all rows*: the hazard at the age :math:`y` is :math:`k e^{b y}`, :math:`b > 0`, on the log of the age for the Weibull, the age for the Gumbel and
minus the age for the GumbelLEV. A row of the weight :math:`n`, a whole number, says that a unit failed in :math:`(p, q]`, or just at :math:`p = q > l`, in the data because it did in :math:`(l, r]`. Here every
row is taken apart into **pieces**. A piece :math:`J` is a stretch :math:`(s, e]` with :math:`-\infty \le s < e < \infty`, of the length :math:`d = e - s`, and has a weight :math:`W`:

- *run through*: :math:`(l, p]` with :math:`W = n`, if :math:`p > l`. It adds :math:`- W z` to the log-likelihood :math:`\ell`;
- *failed in*: :math:`(p, q]` with :math:`W = n`, if the unit is known to have failed by :math:`q < \infty` and not just at an age, and the window :math:`(l, r]` with :math:`W = - n`, if :math:`r < \infty`. It adds :math:`W \log(1 - e^{-z})`.

An exact failure at :math:`p` adds :math:`n (c + b p)`; :math:`X` is the sum of the :math:`n` of these and :math:`A` that of the :math:`n p`. Here :math:`c = \log k` and

.. math::

    z = k E , \qquad E = \int_s^e e^{b y} dy = \frac{e^{b e}}{b} \left( 1 - e^{- b d} \right) , \qquad m = \frac{d \log E}{d b} = e - \frac1b + \delta , \qquad \delta = \frac{d}{e^{b d} - 1} ,

with :math:`\delta = 0` for :math:`s = - \infty`. :math:`m` is the mean of :math:`y` over the piece under :math:`e^{b y}`. It rises with :math:`b`, with the slope :math:`V = 1 / b^2 - \delta (\delta + d) \ge 0`, a variance.

**Lemma 1.** *Let* :math:`\eta(z) = z / (e^z - 1)` *and* :math:`\sigma(z) = (1 - \eta(z)) / z`, *with* :math:`\eta(0) = 1`, :math:`\sigma(0) = \frac12`. *For* :math:`z > 0` *both fall, to 0, and* :math:`0 \le - \eta' \le \frac12`. *With* :math:`D = z \, d / dz`,
:math:`D \eta = \eta (1 - \eta - z) = - z \eta (1 - \sigma)`. *And* :math:`\sigma'` *rises on* :math:`[0, 1]`, *from* :math:`- \frac1{12}`.

*Proof.* :math:`\sigma = \frac1z - \frac1{e^z - 1}`, and :math:`\sigma' = - \frac1{z^2} + \frac1{4 \sinh^2 (z / 2)} < 0`. The formula for :math:`D \eta` is the rule for a quotient, with :math:`e^z / (e^z - 1) = 1 + \eta / z`. :math:`\eta` is convex, as :math:`-\log(1 - e^{-z})`
has all its derivatives of alternating sign and :math:`\eta = z \sum_{j \ge 1} e^{- j z}`: directly, :math:`\eta'' = \frac{e^z}{(e^z - 1)^3} \left[ z (e^z + 1) - 2 (e^z - 1) \right]`, and the bracket is :math:`2 (e^z + 1) \left( \frac z2 - \tanh \frac z2 \right) > 0`. So :math:`- \eta'` falls from its value :math:`\frac12` at 0. Last,
:math:`\sigma' = - \frac1{12} + \frac{z^2}{240} - \frac{z^4}{6048} + \frac{z^6}{172800} - \ldots`, for :math:`|z| < 2 \pi`, whose terms are of alternating sign and fall on :math:`[0, 1]`, also after one more derivative. :math:`\blacksquare`

*The slopes.* With :math:`\psi = - z` for a piece run through and :math:`\psi = \eta(z)` for one failed in,

.. math::

    \ell_c = \sum W \psi + X , \qquad \ell_b = \sum W \psi \, m + A .

At each :math:`b` there is at most one :math:`k` with :math:`\ell_c = 0`, the best one, with :math:`\ell_c > 0` before it and :math:`\ell_c < 0` after it: :math:`\ell` is strictly concave in :math:`k` (:doc:`counting_peaks`, Theorem 2). Where there is one the curve is
:math:`\ell^*(b)`, the value there, and :math:`g(b) = \ell^{*\prime}(b)` is :math:`\ell_b` there. A *level point* is a :math:`b` with a best :math:`k` and :math:`g = 0`. The peaks of the likelihood are one to one with the level points at which :math:`g` goes from above 0 to below (:doc:`counting_peaks`, Theorem 1).

At a best :math:`k` **anything times** :math:`\ell_c` **can be added to** :math:`\ell_b`. So for every number :math:`\tau`, which can depend on :math:`b`,

.. math:: g = F_\tau = \ell_b - \tau \ell_c = \sum W \psi \, (m - \tau) + A - \tau X \qquad \text{at the best } k . \tag{1}

It does not matter in which numbers :math:`\ell` is written either: with :math:`u = k / b` or the hazard up to some age held in the place of :math:`k`, the slope in :math:`b` is :math:`g` at the best :math:`k`.

The number as a limit
---------------------

**Theorem 1.** *Let* :math:`G` *be analytic on a disc* :math:`|v| < \rho`, *with the zeros* :math:`a_1, \ldots, a_M` *in* :math:`|v| < R_1`, *each as often as it counts, and no other in the whole disc. Let* :math:`R_1 < R_2 < \rho` *and* :math:`A_N(R)` *be
the mean of* :math:`\log |G|` *over the N points* :math:`R e^{2 \pi i j / N}`. *Then*

.. math:: \frac{A_N(R_2) - A_N(R_1)}{\log (R_2 / R_1)} \; \longrightarrow \; M

*as* :math:`N \to \infty`, *with an error below a constant times* :math:`\lambda^N`, *for every* :math:`\lambda` *above* :math:`\max(R_2 / \rho, \, |a_i| / R_1)`. *For a polynomial with no zeros but these the error is exactly*

.. math:: \frac{1}{N \log(R_2 / R_1)} \sum_i \left( \log \left| 1 - (a_i / R_2)^N \right| - \log \left| 1 - (a_i / R_1)^N \right| \right) .

*Proof.* The numbers :math:`R \omega^j`, :math:`\omega = e^{2 \pi i / N}`, are the zeros of :math:`x^N - R^N`. So :math:`\prod_j (a - R \omega^j) = a^N - R^N`, and the mean of :math:`\log |R \omega^j - a|` is :math:`\frac1N \log |R^N - a^N|`. For :math:`|a| < R` that is :math:`\log R + \frac1N \log |1 - (a / R)^N|`.
Add this up over the zeros. That is the case of a polynomial. In general :math:`G = e^Q \prod_i (v - a_i)` with :math:`Q` analytic in the disc. The mean of :math:`\operatorname{Re} Q = \operatorname{Re} \sum q_j v^j` over the points is :math:`\operatorname{Re} \sum_{i \ge 0} q_{i N} R^{i N}`: the term with :math:`i = 0`
is the same for both rings, and the others are at most a constant times :math:`(R / \rho')^N`, for every :math:`\rho' < \rho`. :math:`\blacksquare`

This is Jensen's formula with a sum in the place of the integral. Here :math:`G` is the slope of the curve and the disc one about a stretch of :math:`b`: a product of a few slopes, divided by another, gives the number of level points. **An error that falls fast is not yet a proof**, as the bound needs :math:`\rho`, the distance to the next
zero outside. So the count below goes by the turning of :math:`G`, which is a whole number for finitely many points. *What makes it faster* is the same in both: divide by :math:`v - a` for each level point that a search has found. Then what is left has no zero nearby, and is nearly constant.

A ring
------

The variable is :math:`v` with :math:`b = \log(1 + e^v)`, which takes all real :math:`v` to :math:`b > 0`. A **ring** :math:`\Gamma` is an ellipse about a stretch of the axis,

.. math:: v(\theta) = \mu + h \cosh(s + i \theta) , \qquad \mu \text{ real}, \; h, s > 0 ,

and :math:`D` is what it holds, with the edge. Let the height :math:`h \sinh s` be below 3.1, or :math:`\mu - h \cosh s > 1`. Then :math:`b` and :math:`\log b` are analytic on :math:`D`, also a little beyond: in the first case :math:`1 + e^v` is on the half line :math:`(- \infty, 0]` for no v of it, and :math:`\log(1 + e^v)` is on
the side of the axis that :math:`v` is, or on it and above 0; in the second :math:`b = v + \log(1 + e^{-v})` has a real part above :math:`1 + \log(1 - e^{-1}) > 0`.

Let :math:`f = \log k` if every piece has a start, and :math:`f = \log (k / b)` if not. Let :math:`\varphi` be any polynomial in :math:`v` with real coefficients. (The closer it is to the log of the best scale the less there is to bound; nothing else is asked of it.) Write :math:`\ell_f, \ell_{ff}, \ell_{fff}` for the derivatives with :math:`b` held, and

.. math:: \mathcal A(v) = \ell_f \big( b(v), \varphi(v) \big) , \qquad \mathcal B(v) = \ell_{ff} \big( b(v), \varphi(v) \big) .

The hazard over a piece is :math:`z = \exp(f + \pi \log b + b e + \log d + L(b d))`, :math:`L(x) = \log((1 - e^{-x}) / x)`, with :math:`\pi` 1 or 0 as :math:`f` asks, and :math:`d` and :math:`L` left out where there is no start.

**Theorem 2.** *(The best scale inside a ring, from the ring alone.) Let* :math:`r > 0`, *and suppose that all along* :math:`\Gamma`

*(a)* :math:`|\arg b| < \frac \pi 2`; *(b) for each piece failed in, either* :math:`|\arg z| + r < \frac \pi 2` *at* :math:`f = \varphi` *all along it, or* :math:`|z| e^r \le 1` *all along it;*

*(c)* :math:`|\mathcal A| + \frac12 T r^2 < |\mathcal B| \, r`, *where* :math:`T(v) \ge |\ell_{fff}(b(v), \varphi(v) + u)|` *for all* :math:`|u| \le r`;

*(d)* :math:`\mathcal B` *turns round 0 no time in all as v goes round* :math:`\Gamma`.

*Then for every* :math:`v \in D` *there is exactly one* :math:`u(v)` *with* :math:`|u| < r` *and* :math:`\ell_f(b(v), \varphi(v) + u) = 0`. *It is analytic, and real on the axis, where* :math:`\varphi + u` *is the log of the best scale. If at a point of* :math:`\Gamma` *(c) holds with* :math:`r' < r` *in the place of r, then* :math:`|u| < r'` *there.*

*Proof.* :math:`\arg b` is the imaginary part of :math:`\log b`, so harmonic, and (a) holds on all of :math:`D`. So :math:`b d` has a real part above 0 there, :math:`(1 - e^{-x}) / x` is not 0 at it, and :math:`\log z` at :math:`f = \varphi` is analytic on :math:`D`. In the same way :math:`\arg z`, its imaginary part, and :math:`\log |z|`, its real part, are the largest on
:math:`\Gamma`. So for each piece failed in, for all :math:`v \in D` and :math:`|u| \le r`, :math:`z e^u` has a real part above 0 or a size of at most 1. It is not one of the poles :math:`\pm 2 \pi i, \pm 4 \pi i, \ldots` of :math:`\eta`, and :math:`\Phi(v, u) = \ell_f(b(v), \varphi(v) + u)` is analytic in both on :math:`D \times \{ |u| \le r \}`, and a
little beyond.

By (c) :math:`\mathcal B \ne 0` on :math:`\Gamma`, and by (d) it is not 0 in :math:`D`. Take a :math:`u` with :math:`|u| = r`. Then :math:`\Phi(v, u) / (\mathcal B(v) u) - 1` is analytic on :math:`D`. On :math:`\Gamma` it is :math:`(\Phi - \mathcal B u) / (\mathcal B u)`, and by Taylor's formula :math:`|\Phi - \mathcal A - \mathcal B u| \le \frac12 T r^2`. So by (c) its size is below 1 on :math:`\Gamma`, *and so on
all of* :math:`D`. Now hold :math:`v \in D` and let :math:`u` go once round :math:`|u| = r`. :math:`\Phi(v, u) / (\mathcal B(v) u)` stays within a distance below 1 of 1, so it does not turn round 0, and :math:`\Phi(v, u)` turns as often as :math:`u`, once. So :math:`\Phi(v, \cdot)` has one zero in :math:`|u| < r`, a simple one. It is analytic in :math:`v` by the theorem on implicit functions. For a real :math:`v` the
conjugate of the zero is one too, so it is real, and there is only one real :math:`f` at which :math:`\ell_f = 0`: the best. The last sentence is the argument on :math:`|u| = r'` at that one :math:`v`. :math:`\blacksquare`

**Theorem 3.** *(The count.) In the setting of Theorem 2 let* :math:`\mathcal L(v) = \ell(b(v), \varphi(v) + u(v))` *and* :math:`H(\theta) = \frac{d}{d \theta} \mathcal L(v(\theta))`. *If H is not 0 on* :math:`\Gamma`, *the number of level points in the ring, real ones and others, each as often as it counts, is*

.. math:: \big( \text{the number of times that H turns round 0 as } \theta \text{ goes from 0 to } 2 \pi \big) - 1 .

*Moreover* :math:`H(- \theta) = - \overline{H(\theta)}`, *so H is imaginary at* :math:`\theta = 0` *and* :math:`\pi`, *and the number of turns is that of half turns on the way from the one to the other. With* :math:`\tilde H` *the same slope for* :math:`\varphi` *in the place of* :math:`\varphi + u`,

.. math:: |H - \tilde H| \le |u| \; \sup_{|u'| \le |u|} \left| \sum W \, D \psi (z e^{u'}) \; \frac{d \log z}{d \theta} \right| .

*Proof.* :math:`\ell_f = 0` at :math:`\varphi + u`, so :math:`\mathcal L' (v) = \ell_b \, b'(v) = g(b(v)) \, b'(v)`, with :math:`g` continued from the axis, and :math:`b' = e^v / (1 + e^v)` is not 0. So :math:`H = v'(\theta) \, \mathcal L'(v)`, and the zeros of :math:`\mathcal L'` in the ring are the level points. :math:`v'(\theta) = i h \sinh(s + i \theta)` goes round 0 once, as
:math:`\sinh(s + i \theta) = \sinh s \cos \theta + i \cosh s \sin \theta`. :math:`\mathcal L'` turns as often as it has zeros inside (the argument principle; it has no poles). :math:`\overline{v(\theta)} = v(- \theta)`, :math:`v'(- \theta) = - \overline{v'(\theta)}`, and :math:`\mathcal L'` is real on the axis: that is the symmetry, and :math:`\arg H` changes over :math:`[- \pi, 0]` by as much as over
:math:`[0, \pi]`. For the last, :math:`H = \frac{d f}{d \theta} \ell_f + \frac{d b}{d \theta} \ell_b` at :math:`f = \varphi + u`, with *any* number for :math:`df / d \theta`, as :math:`\ell_f = 0`. Take :math:`d \varphi / d \theta`. This is :math:`\tilde H` at :math:`u = 0`. In :math:`u`, with :math:`b`, :math:`d b / d \theta` and :math:`d \varphi / d \theta` held, it is :math:`\sum W \psi (z e^u) \, d \log z / d \theta` and terms without
:math:`u`, whose derivative is the sum. :math:`\blacksquare`

*How few values do.* Cut the way from 0 to :math:`\pi` into arcs. On an arc of the half length :math:`\epsilon` about :math:`\theta_0`, :math:`\tilde H` is within :math:`\frac12 \epsilon^2 \sup |\tilde H''|` of the line :math:`\tilde H(\theta_0) + (\theta - \theta_0) \tilde H'(\theta_0)`. So :math:`H` is within a known number :math:`\rho` of it. Let the line stay farther than :math:`\rho` from 0 on every arc. Then
the whole number of turns is that of the lines joined up:

.. math:: \text{half turns} = \frac1\pi \sum \arg \frac{\text{next end}}{\text{end}} , \tag{2}

with principal values, over all the ends of the lines one after the other, from the point of the imaginary axis nearest to the first to that nearest to the last. For along an arc :math:`H` and the line can be joined without passing 0, and the line turns by less than a half turn. Where two arcs meet, the ends :math:`P, Q` of both lines are nearer to :math:`H` there than to 0, so :math:`H / P` and
:math:`Q / H` have a real part above 0 (:math:`|H / P - 1| < 1` and :math:`|H / Q - 1| < 1`), and the principal values of their arguments add up to that of :math:`Q / P`. At the two ends the same holds for :math:`H`, which is imaginary there. An arc on which the line does not stay away is cut in two. The turns of :math:`\mathcal B` in Theorem 2 (d) are had in the same way (:math:`\mathcal B` is real at 0 and
:math:`\pi`). The sum in (2) is a whole number, so a rounding error in it is of no account.

**Theorem 4.** *(From end to end.) Let* :math:`0 < b_0 < b_1`, *with* :math:`g \ne 0` *at both, and let points of* :math:`[b_0, b_1]` *be given with the sign of g proven at each. Let a* bracket *be two neighbours of different signs. Let rings be given, each with a count N of Theorem 3, and stretches that are* left, *with points for ends, such that the stretches of the axis in the rings and those
left cover* :math:`[b_0, b_1]`. *If each ring holds at least N brackets in full, each of these brackets holds exactly one level point, a simple one; no other level point of* :math:`[b_0, b_1]` *is outside what is left; and the peaks there are the brackets with* :math:`+` *before* :math:`-`.

*Proof.* On the axis inside a ring there is a best :math:`k` at each :math:`b` and :math:`g` is analytic (Theorem 2). So a bracket in it holds a level point, as many as it has brackets, and N in all. So each bracket has one, which counts once, and there is no other in the ring. What is left has points for ends, so a bracket is in it in full or not at all. One that is not in it, nor in full in a ring, cannot be: it has a level point, that is in some ring, and all of those are in brackets that the ring holds in full, while two brackets have no more than an end in common. :math:`\blacksquare`

A ring can reach beyond :math:`b_0` or :math:`b_1`. Its brackets out there count for the ring and are not told; :math:`b_0` and :math:`b_1` are points with a known sign if there is a bracket about them, so each is on one side.

So a level point that no point of the axis gives away is not lost: then the brackets are fewer than :math:`N`, and the ring is not settled. In the code more points are looked at then, and the stretch is cut in two.

*The bounds on an arc.* All that is needed on an arc are its middle and bounds of a few derivatives.

**Lemma 2.** *Let* :math:`v = x + i y`, *and* :math:`\varkappa = \cos(\frac12 y_1)` *with* :math:`|y| \le y_1 < \pi`, *or* :math:`\varkappa = \tanh(\frac12 x_0)` *with* :math:`x \ge x_0 > 0`. *With* :math:`\varsigma(x) = e^x / (1 + e^x)`,

.. math:: |b'| \le \frac{\varsigma(x)}{\varkappa} , \qquad |b''| \le \frac{\varsigma(x) (1 - \varsigma(x))}{\varkappa^2} =: \beta , \qquad |b'''| \le \frac{\beta}{\varkappa} , \qquad |b''''| \le \frac{2 \beta}{\varkappa^2} .

*Proof.* :math:`|1 + e^v|^2 = (1 + e^x)^2 - 4 e^x \sin^2 (y / 2) \ge (1 + e^x)^2 \cos^2 (y / 2)`, as :math:`4 e^x \le (1 + e^x)^2`; and :math:`|1 + e^v| \ge e^x - 1 = (1 + e^x) \tanh (x / 2)`. So :math:`|1 + e^v| \ge \varkappa (1 + e^x)`. With :math:`\varsigma = \varsigma(v)`, :math:`b' = \varsigma`, :math:`b'' = \varsigma (1 - \varsigma)`, :math:`b''' = b'' (1 - 2 \varsigma)` and
:math:`b'''' = b'' (1 - 6 \varsigma (1 - \varsigma))`. :math:`1 - 2 \varsigma = (1 - e^v) / (1 + e^v) =: - t` has a size of at most :math:`1 / \varkappa`, and :math:`1 - 6 \varsigma (1 - \varsigma) = (3 t^2 - 1) / 2` one of at most :math:`(3 / \varkappa^2 + 1) / 2 \le 2 / \varkappa^2`. :math:`\blacksquare`

**Lemma 3.** *Let w be complex,* :math:`D = w \, d / dw` *and* :math:`q = 1 - w - \eta(w)`. *Then* :math:`D \eta = \eta q` *and* :math:`D q = - w - D \eta`. *If* :math:`|\arg w| \le Y < \frac \pi 2` *and* :math:`t = |w| \cos Y`, :math:`|\eta| \le \frac{t}{(e^t - 1) \cos Y}` *and* :math:`|q| \le |w| / \cos Y`. *If* :math:`|w| \le 1`,
:math:`|\eta - 1|` *and* :math:`|D^j \eta|`, :math:`j = 1, \ldots, 4`, *are at most* :math:`|w| (\frac12 + c_j |w|)` *with* :math:`c_0, \ldots, c_4 = 0.0848, 0.1725, 0.357, 0.764, 1.736`.

*Proof.* The first two are Lemma 1. :math:`|e^w - 1| \ge e^{\operatorname{Re} w} - 1` and :math:`\operatorname{Re} w \ge t`. :math:`q = - w \, (1 - \sigma(w))`, and :math:`1 - \sigma(w) = \frac12 + \sum_{j \ge 1} \frac{2 w}{w^2 + 4 \pi^2 j^2}`. Each term is :math:`2 / (w + 4 \pi^2 j^2 / w)`, where both parts of the bottom are turned by at most :math:`Y`, so it is at most what it is at :math:`|w|`,
divided by :math:`\cos Y`. So :math:`|1 - \sigma(w)| \le (1 - \sigma(|w|)) / \cos Y \le 1 / \cos Y`. For :math:`|w| \le 1`, :math:`\eta = 1 - \frac w2 + \sum_{j \ge 1} \beta_j w^{2 j}` with :math:`\beta_j = B_{2 j} / (2 j)!`, and :math:`D^i w^{2 j} = (2 j)^i w^{2 j}`; :math:`c_i` is above :math:`\sum_j (2 j)^i |\beta_j|`. :math:`\blacksquare`

The derivatives :math:`D^j \eta` follow one from the other with the rule for a product, and so do their bounds. :math:`D L(x) = \eta(x) - 1`, so that the same lemma bounds the derivatives of :math:`\log z`.

Shapes near 0
-------------

:doc:`counting_peaks` has Theorem 17 for data in which a unit is known to have failed in a window without an end after it was seen to run (its kind (5)), and a unit was seen to run on from the start. These are the others. Take :math:`B > 0`; "for all :math:`b \le B`" is for :math:`0 < b \le B`.

With :math:`u = k / b` a piece from the start has :math:`z = u e^{b e}`, and one with a start :math:`z = u \cdot b E`. The slope of :math:`\log z` in :math:`b` with :math:`u` held is :math:`e` for the first and :math:`\frac1b + m` for the second. So the slope of :math:`\ell` in :math:`b` with :math:`u` held is

.. math::

    G = \frac{N}{b} + S , \qquad S = \sum_{s > - \infty} W \begin{cases} m - \sigma(z) \, u E (1 + b m) & \text{failed in} \\ - u E (1 + b m) & \text{run through} \end{cases} \; + \; \sum_{s = - \infty} W \begin{cases} \eta(z) \, e & \text{failed in} \\ - z \, e & \text{run through} \end{cases} \; + \; A , \tag{3}

where :math:`N = X + \sum W` over the pieces with a start that were failed in, as :math:`\eta (\frac1b + m) = \frac1b + m - \sigma z (\frac1b + m)` and :math:`z = u b E`. A row adds to :math:`N` its :math:`n`, if the unit was seen to run at some age or entered at one, :math:`p > - \infty`, and is known to have failed, and the window has not two ends; every other row adds 0. So :math:`N \ge 0`.

**Theorem 5.** *(a) Let every unit that is known to have failed be in a window that ends, and with* :math:`\theta = \frac12` *for a piece failed in and 1 for one run through let* :math:`\sum W \theta E > 0` *for all* :math:`b \le B`. *Then no* :math:`b \le B` *has a best k.*

*(b) Let* :math:`0 < u_1 < u_2`, *with* :math:`\ell_c > 0` *at* :math:`u_1` *and* :math:`\ell_c < 0` *at* :math:`u_2` *for all* :math:`b \le B`. *If* :math:`S > 0`, *or* :math:`\frac NB + S > 0`, *or* :math:`N = 0` *and* :math:`S < 0`, *for all* :math:`b \le B` *and* :math:`u_1 \le u \le u_2`, *no* :math:`b \le B` *is a level point.*

*(c) The same with k in the place of u, and* :math:`\ell_b = \sum W \psi m + A` *in the place of G.*

*(d) Let no piece from the start be run through, and* :math:`N = 0`. *Let* :math:`\kappa > 0` *be such that* :math:`T = \sum_{s > - \infty} W E \, (\sigma(k E) \text{ or } 1) > 0`, *with* :math:`\sigma` *for a piece failed in, for all* :math:`b \le B` *and* :math:`0 < k \le \kappa`, *and* :math:`\ell_c < 0` *at* :math:`\kappa`. *Let U be the units known to have failed by* :math:`q < \infty`
*in a window without an end. Let* :math:`u_0 > 0` *with* :math:`\sum_U n \, \eta(u_0 e^{B q^+}) > u_0 B \, T` *for these b and k. Let* :math:`y^+` *be the largest end of a piece from the start, or 0 if that is larger, and* :math:`T_1 = \sum_{s > - \infty} W E m \, (\sigma(k E) \text{ or } 1)`. *If for these b and k*

.. math:: R = T (1 - b y^+) + b \, T_1 > 0 \qquad \text{and} \qquad \sum_{s > -\infty, \text{ failed in}} W m + A \; < \; u_0 \, R ,

*no* :math:`b \le B` *is a level point.*

*Proof.* (a) There are as many :math:`\log k` with a plus as with a minus, so :math:`\ell` is smooth in :math:`k` down to 0, with the slope :math:`- \sum W \theta E` there, as :math:`\log(1 - e^{-z}) = \log z - \frac z2 + \ldots`. It is below 0, and by concavity the slope is below 0 at every :math:`k`.

(b), (c) The best :math:`u` lies between :math:`u_1` and :math:`u_2`, and :math:`g = G` there, by (1). :math:`N / b \ge N / B`.

(d) Let :math:`b \le B` have the best :math:`k`. It is below :math:`\kappa`. As :math:`\eta = 1 - \sigma z` and :math:`N = 0`, :math:`\ell_c = - k T + \sum_{s = - \infty} W \eta(z) = 0`. Among the pieces from the start those of a unit in :math:`U` add :math:`n \eta(u e^{b q}) \ge n \eta(u e^{B q^+})`, and the two of a row with :math:`l = - \infty`, :math:`r < \infty` add :math:`n (\eta(u e^{b q}) - \eta(u e^{b r})) \ge 0`. So
:math:`u b T = k T \ge \sum_U n \eta(u e^{B q^+})`. The left side is at most :math:`u B T`. If :math:`u \le u_0` the right side is at least :math:`\sum_U n \eta(u_0 e^{B q^+}) > u_0 B T`, which is more. So :math:`u > u_0`. In (3) the pieces from the start add :math:`\eta q \le \eta y^+` for a unit in :math:`U`, and for the others
:math:`(\eta(u e^{b q}) - \eta(u e^{b r})) q - \eta(u e^{b r}) (r - q) \le (\eta(u e^{b q}) - \eta(u e^{b r})) \, y^+`. Together at most :math:`y^+ k T = y^+ u b T`. The others add :math:`\sum W m`, over those failed in, and :math:`- u (T + b T_1)`. So :math:`g \le \sum W m + A - u R < 0`. :math:`\blacksquare`

*What each is for.* All of it is for *all* :math:`b \le B` at once, so ranges are put in: :math:`E` and :math:`m` over :math:`(0, B]`, :math:`\sigma` and :math:`\eta` at the ends of their ranges.

- *Some unit was seen to run on from the start:* (a) where every failure is in a window that ends (then :math:`\sum W \theta \, b E` tends to a number above 0), and else (b).
- *None was, and* :math:`N = 0`, *with every window ending:* all is of the size of :math:`b`. (a), where the pieces from the start have :math:`\sum W = 0`, so that :math:`E` can be read as :math:`E - \frac1b`, which is between :math:`e` and :math:`e \cdot e^{b e}`; or (b), with the signs of :math:`\ell_c / b`, in which :math:`(\eta(u e^{b e}) - \eta(u)) / b = e \, D \eta (x)` for some :math:`x` between :math:`u` and :math:`u e^{b e}`.
- *None was,* :math:`N = 0` *and some window has no end:* (d). The best :math:`k` goes to 0 as :math:`b \log \frac1b` does.
- *Otherwise* (c). A piece from the start has :math:`z \ge k_1 e^{- B |e|} / B`, and adds next to nothing: to :math:`\ell_c` at most :math:`|W| \eta(z)`, to :math:`\ell_b` at most :math:`|W| \eta(z) (|e| + \frac1b)`. The last is the largest at :math:`b = B` if :math:`\zeta \ge 2` there, for :math:`\zeta(b) = k_1 e^{- b |e|} / b \le z`: :math:`\zeta` falls with :math:`b`, :math:`\frac1b = \zeta e^{b |e|} / k_1`, and :math:`\zeta \eta(\zeta)` falls from 2 on.

The slope tends to a number as :math:`b \to 0`, in the right numbers, and some :math:`B` will do unless this number is 0. *That can be*, for data with a symmetry, and then the count says that it does not know.

Very large shapes
-----------------

:doc:`counting_peaks` has Theorem 16 for data that no single age explains: some unit had failed by an age before the last one that another was seen to run to. Here is the other case. *An age P explains every row* if the largest :math:`p` of the rows with :math:`p > l` is :math:`P`; there are no exact failures; and a unit found failed by :math:`q < P` was so in a window that ends at :math:`q` (it says no more than
that it was seen to run to :math:`p`, among those that had to fail by :math:`q`). With all the hazard next to :math:`P` such data are explained in the limit, and the curve flattens out. Let some row have :math:`q = P < r`.

Hold :math:`w = k e^{b P} / b`, the hazard from no start up to :math:`P`. A piece :math:`(s, e]` has :math:`z = w (e^{- b (P - e)} - e^{- b (P - s)})`. The pieces are of these kinds: those that end at :math:`P`; *early* ones, :math:`e < P`; and *late* ones, :math:`e > P`, all failed in. The early ones that were failed in are, for each end :math:`e`, of weights that add up to 0. Choose one start :math:`h` of the pieces that end at :math:`P`, or
:math:`h = - \infty`, and in (1) let :math:`\tau` be the mean age over :math:`(h, P]`, :math:`\tau = P - \frac1b + \delta_h`. Then :math:`g` is the sum of

- :math:`W \psi (\delta - \delta_h)` for the pieces that end at :math:`P`;
- :math:`W \left[ w (P - e) e^{- b (P - e)} - w (P - s) e^{- b (P - s)} + z \delta_h \right]` for an early one run through;
- :math:`\sum W \eta(z) \delta` over the early ones failed in, and what is at most :math:`\frac12 |W| \, w \, e^{- b (P - s)} (P - e + \delta_h)` for each of them;
- :math:`W \eta(z) (e - P + \delta - \delta_h)` for a late one.

(For the second, :math:`z (m + \frac1b) = w (e \, e^{- b (P - e)} - s \, e^{- b (P - s)})`. For the third, :math:`\sum W = 0` for each end, so :math:`\sum W \eta(z) (e - P - \delta_h) = (e - P - \delta_h) \sum W (\eta(z) - \eta(w e^{- b (P - e)}))`, and :math:`|\eta'| \le \frac12`.) All but the late ones are sums of terms :math:`e^{- b x}`, with :math:`x` a gap between two ages, times something that stays bounded.

**Theorem 6.** *(a) Let* :math:`0 < w_1 < w_2`, *with* :math:`\ell_c > 0` *at* :math:`w_1` *and* :math:`\ell_c < 0` *at* :math:`w_2` *for all* :math:`b \ge B`. *Let* :math:`x_0` *be the smallest of the gaps, and for each late piece let* :math:`z \ge 1 + x_0 / (e - P)` *at* :math:`b = B`, :math:`w = w_1`. *Then each late piece adds to* :math:`e^{b x_0} g` *at most*

.. math:: 1.6 \, |W| \, z_B \, e^{B x_0 - z_B} \left( e - P + \tfrac1B \right) , \qquad z_B = w_1 e^{B (e - P)} (1 - e^{- B d}) ,

*for all* :math:`b \ge B`. *If with this the sum above times* :math:`e^{b x_0}` *is above 0 for all* :math:`b \ge B` *and* :math:`w_1 \le w \le w_2`, *or below 0, no* :math:`b \ge B` *is a level point.*

*(b) Let* :math:`w_1` *and* :math:`w_2` *be as in (a), and all the pieces that end by P of one stretch* :math:`(h, P]`. *Let* :math:`e_1` *be the first end of a late piece,* :math:`s_1` *the last start of those that end there, and* :math:`w_1 e^{B (e_1 - P)} \ge 1`; *for the other late pieces let* :math:`\vartheta e^{B (e - e_1)} \ge 1`, :math:`\vartheta = 1 - e^{- B d}`; *and for all of them* :math:`z_B \ge 1`. *Then the sign of g at* :math:`b \ge B` *is that of*

.. math::

    \sum_{e = e_1} W \frac{1 - e^{- b d}}{1 - e^{- z}} \, e^{- w (e^{b (s_1 - P)} - e^{b (s - P)})} \, (m - \tau) \; + \; \sum_{e > e_1} W \, \epsilon \, \frac{m - \tau}{1 - e^{- z}} , \qquad 0 \le \epsilon \le \exp \left( B (e - e_1) - w_1 \left( \vartheta e^{B (e - P)} - e^{B (e_1 - P)} \right) \right) .

*Proof.* (a) The best :math:`w` is between :math:`w_1` and :math:`w_2`. For a late piece :math:`|m - \tau| \le e - P + \frac1b`, as :math:`0 \le \delta \le \frac1b`. For :math:`z \ge 1`, :math:`\eta(z) \le 1.6 z e^{-z}`, which falls with :math:`z`. For :math:`b \ge B`, :math:`z \ge \zeta(b) = z_B e^{(b - B)(e - P)}`, and :math:`e^{b x_0} \zeta e^{- \zeta}` has the slope :math:`x_0 + (e - P)(1 - \zeta)` of its log, at most 0. The rest is (1).

(b) With :math:`\tau` the mean over :math:`(h, P]` the pieces that end at :math:`P` add 0, and there are no others that end by it. So :math:`g = \sum W \eta(z) (m - \tau)` over the late ones. Put :math:`x = w e^{b (e_1 - P)}` and divide by :math:`x \exp(- x + w e^{b (s_1 - P)}) > 0`. For :math:`e = e_1`, :math:`z = x - w e^{b (s - P)} = x (1 - e^{- b d})`: that is the first sum. For
:math:`e > e_1`, :math:`z \le w e^{b (e - P)}` and :math:`z \ge w \vartheta e^{b (e - P)}`, so the quotient is at most :math:`\exp \left( b (e - e_1) - w (\vartheta e^{b (e - P)} - e^{b (e_1 - P)}) \right)` over :math:`1 - e^{-z}`, the last factor :math:`e^{- w e^{b (s_1 - P)}}` being below 1. The slope of the exponent in :math:`b` is
:math:`(e - e_1) - x \left( \vartheta e^{b (e - e_1)} (e - P) - (e_1 - P) \right) \le (e - e_1)(1 - x) \le 0`, and in :math:`w` it falls. :math:`\blacksquare`

In the code every factor is a range for all :math:`b \ge B`: :math:`x \, e^{- b (x - x_0)}`, :math:`1 / (1 - e^{- b x})` and :math:`\delta` fall with :math:`b`. In (b) :math:`e^{b (s_1 - P)} - e^{b (s - P)}` rises with :math:`b` if :math:`s_1 > P`; is between :math:`1 - e^{- B (s_1 - s)}` and 1 if :math:`s_1 = P`; and between 0 and :math:`e^{- B (P - s_1)}` if :math:`s_1 < P`. Two gaps that are the same to within
rounding are each tried as the smallest, and have to give the same sign. *Not covered:* data on which the sum has every coefficient 0 in the limit, as where two groups that joined at different ages failed by :math:`P` in exactly the same share.

Fine strips
-----------

Where a ring is not settled there are strips. Theorem 18 of :doc:`counting_peaks` cannot tell the sign of a slope of :math:`10^{-20}`, as it adds up numbers of the size of 1. But by (1) :math:`\tau` is free. Let it be the mean age :math:`m_h(b)` of *one of the pieces*, and use that the weights are whole numbers. Then all that is large cancels before anything is worked out.

Let :math:`h` be the piece held, with the end :math:`e_h`, and :math:`F(b, c) = \sum W \psi (m - m_h) + A - X m_h`.

**Lemma 4.** *(a)* :math:`m - m_h = (e - e_h) + (\delta - \delta_h)` *and* :math:`V - V_h = \delta_h (\delta_h + d_h) - \delta (\delta + d)`. *(b) For any set Q of the pieces failed in*

.. math:: \sum_Q W \eta(z) (m - m_h) = \sum_Q W (e - e_h) + \sum_Q W (\delta - \delta_h) - \sum_Q W z \sigma(z) (m - m_h) , \qquad \sum_Q W \eta(z) = \sum_Q W - \sum_Q W z \sigma(z) .

*(c) On a line* :math:`c = c_0 - \varphi (b - b')` *the slopes in b are*

.. math:: \ell_c : \; \sum W \, D \psi \, (m - \varphi) , \qquad F : \; \sum W \left[ D \psi \, (m - \varphi)(m - m_h) + \psi (V - V_h) \right] - X V_h ,

*and those in c* :math:`\sum W D \psi` *and* :math:`\sum W D \psi (m - m_h)`, *with* :math:`D \psi = - z` *for a piece run through.*

*Proof.* (a) is the formula for :math:`m`, and :math:`\delta' = - \delta (\delta + d)`. (b) :math:`\eta = 1 - z \sigma`. (c) The slope of :math:`\log z` along the line is :math:`m - \varphi`. :math:`\blacksquare`

In (b) :math:`Q` are the pieces with a small hazard up to :math:`e`. The first sum on the right is had for each end :math:`e` with whole numbers, :math:`\sum W` often being 0, and what is left is as small as the hazards and the :math:`\delta`. These, :math:`\eta(z)` for a large :math:`z` and :math:`z` for a small one are worked out times :math:`e^S`, for one :math:`S \ge 0` for each strip. That changes no sign.

**Theorem 7.** *Let* :math:`I = [b_1, b_2]` *be a strip,* :math:`b'` *in it, and* :math:`c(b) = c_0 - \varphi (b - b')` *a line. Write* :math:`\ell_{c \to b}`, :math:`F_{\to b}` *for the slopes along the line's direction.*

*(a) Let* :math:`- \ell_{cc} \ge \mu > 0` *and* :math:`|\ell_c(b, c(b))| \le \mu \, \omega` *for* :math:`b \in I`, :math:`|c - c(b)| \le R`, *with* :math:`\omega < R`. *Then each* :math:`b \in I` *has a best k, with* :math:`|\log k - c(b)| \le \omega`. *With*

.. math:: \gamma = \frac{F_c}{- \ell_{cc}} , \qquad \Theta = F_{\to b} + \gamma \, \ell_{c \to b} ,

*as ranges over these b and c (that of* :math:`\gamma` *is the quotient of the range of* :math:`F_c` *and that of* :math:`- \ell_{cc}`, *which need not be at the same point), g is in both of*

.. math:: F(b', c_0) + F_{\to b} \, [b_1 - b', b_2 - b'] + F_c \, [- \omega, \omega] , \qquad F(b', c_0) + \gamma \, \ell_c(b', c_0) + \Theta \, [b_1 - b', b_2 - b'] ,

*all over I, and* :math:`g'` *is in* :math:`\Theta`.

*(b) Let two lines be given,* :math:`c_-(b) < c_+(b)` *on I, with* :math:`\ell_c > 0` *on the first and* :math:`\ell_c < 0` *on the second. If* :math:`F \ne 0` *for all* :math:`b \in I` *and* :math:`c_- \le c \le c_+`, *I holds no level point.*

*(c) Let* :math:`X + \sum W = 0`, *the sum over the pieces failed in: every unit that is known to have failed is in a window that ends. Take a* :math:`K > 0`, *write* :math:`Z = K E` *and* :math:`k = x K`, *and put* :math:`\alpha(b, x) = - \sum W Z \, (\sigma(x Z) \text{ or } 1)`, *so that* :math:`\ell_c = x \alpha`. *Where* :math:`\alpha(b, 0) < 0` *there is no best k. Let* :math:`\alpha_x < 0` *for* :math:`0 \le x \le 1` *and* :math:`\alpha(b, 1) < 0`, *for* :math:`b \in I`. *Then at each*
:math:`b \in I` *with a best k, g is in*

.. math:: F(b', x') - \frac{F_x}{\alpha_x} \alpha(b', x') + \left( F_b - \frac{F_x}{\alpha_x} \alpha_b \right) [b_1 - b', b_2 - b'] , \qquad 0 \le x' \le 1 ,

*with ranges over* :math:`I \times [0, 1]`, :math:`F_x / \alpha_x` *the quotient of the two.*

*(d) Let* :math:`[b_0, B]` *be cut into strips such that each of them has no level point, by (a), (b) or (c), or is one as in (a) with* :math:`0 \notin \Theta` *and with* :math:`g \ne 0` *shown at both ends. Then there are as many peaks with* :math:`b_0 \le b \le B` *as strips of the second kind with* :math:`g > 0` *at the left end and* :math:`g < 0` *at the right one.*

*Proof.* (a) At a :math:`b \in I`, :math:`\ell_c` falls in :math:`c` by at least :math:`\mu` for each unit of :math:`c`, so it is 0 within :math:`\omega` of the line. From :math:`(b', c_0)` go along the line to :math:`b`, and then in :math:`c` to the best: :math:`g = F` there, and that is the first range. The best :math:`c^*(b)` has the slope :math:`- \varphi + \ell_{c \to b} / (- \ell_{cc})`,
as :math:`\ell_c` stays 0. So :math:`g' = F_{\to b} + F_c \, \ell_{c \to b} / (- \ell_{cc}) \in \Theta`. At :math:`b'`, :math:`c^* - c_0 = \ell_c(b', c_0) / (- \ell_{cc})` with :math:`\ell_{cc}` somewhere between, and :math:`g(b') = F(b', c_0) + F_c \, (c^* - c_0)`. That is the second.

(b) The best :math:`k` is between the lines, and :math:`g = F` there.

(c) :math:`\ell_c = \sum W \psi + X` with :math:`\eta = 1 - z \sigma(z)` and :math:`X + \sum W = 0` is :math:`x \alpha`. If :math:`\alpha(b, 0) < 0`, :math:`\ell_c < 0` for small :math:`x`, and by concavity for all. Else let :math:`x^*` be the best. It is below 1, as :math:`\alpha(b, 1) < 0`. On the segment from :math:`(b', x')` to :math:`(b, x^*)`, :math:`0 = \alpha(b', x') + \alpha_b (b - b') + \alpha_x (x^* - x')` and
:math:`g = F(b', x') + F_b (b - b') + F_x (x^* - x')`, with means of the derivatives over it. Put in :math:`x^* - x'` from the first.

(d) By (a) :math:`g` is strictly monotone on a strip of the second kind, so it has one zero there if the signs at the ends differ and none if not, and the zero is a peak if :math:`g` falls. No level point is at an edge. :math:`\blacksquare`

Here

.. math::

    \alpha_x = - \sum W Z^2 (\sigma'(x Z) \text{ or } 0) , \qquad \alpha_b = - \sum W Z m \, (\sigma(z) + z \sigma'(z) \text{ or } 1) , \qquad F_x = \sum W Z (m - m_h) \, (- \eta (1 - \sigma) \text{ or } - 1) ,

at :math:`z = x Z`, and :math:`F_b` has the term :math:`- X V_h` with the others. The code uses (c) only where every :math:`Z \le 1`, so that :math:`\sigma'` has its range from the two ends (Lemma 1). The sign of :math:`\alpha(b, 0) = - \sum W \theta Z`, :math:`\theta` as in Theorem 5, is also had age by age: :math:`b E = e^{b e} - e^{b s}`, so that
:math:`b \sum W \theta E = \sum_a C_a e^{b a}` over all the ages :math:`a` at which a piece starts or ends, with coefficients :math:`C_a` that are halves of whole numbers and add up without rounding.

*For (b)* the slope :math:`\ell_c` has to be known on a line where it can be :math:`10^{-7}` of the number of units. There the failures by one end :math:`e` are taken together: with the longest of them, :math:`z_1`, :math:`\sum W \eta(z) = \eta(z_1) \sum W + \sum W (\eta(z) - \eta(z_1))`, and :math:`|\eta(z) - \eta(z_1)| \le \log(z_1 / z) \, \max |D \eta|`, with :math:`z_1 / z = (1 - e^{- b d_1}) / (1 - e^{- b d})`.

How it is put together
----------------------

``surpyval/univariate/parametric/fitters/_curve_count.py`` does this:

1. *The ends.* A :math:`B` from which on there is no level point (Theorem 16 of :doc:`counting_peaks`, or Theorem 6), and one below which there is none (Theorem 17 there, or Theorem 5). Where no piece is from the start, 0 is a place like any other, and what is next to it is for the strips of Theorem 18 there, which take 0 in.
2. *Rings* between them (Theorem 4). A ring that is not settled is given up. Its stretch is cut in two, or left to the strips where it is short or at a large :math:`b`.
3. *Fine strips* on what is left (Theorem 7), and on what they leave the strips of Theorem 18 there.

The answer is the number, or *not known*, with the reason. It is never a number that was not shown.

*What is taken on trust.* The logs of the ages, and the lengths of the pieces, as the computer has them, are the data. The lengths are worked out from the ages, so the two can differ in their last digits: a gap between two ages is given room for that, and for the last digits that the logs had before they were scaled. Weights that are not whole numbers are multiplied by what makes them whole, which moves no peak. Those with nine decimals at most stay as they are, if what they add up to is then below :math:`2^{50}`. Others are multiplied by a power of 2 and taken to the nearest whole number, within :math:`10^{-15}` of what they add up to, and the count is of the data with these: so it is with ``w``, as a fit divides these by their mean. Where one of them is less than about :math:`10^{-9}` of what they add up to, there is no count. In the ends and the strips every number is a range that is rounded outwards. On a ring every number has a bound of its rounding error with it, operation by operation. numpy's ``exp``, ``expm1`` and ``log`` are taken to be within a stated distance of the exact value, for real numbers and for complex ones. The code compares
them with 60 digits at stored values (``surpyval/utils/_exact_values.py``) and does not use them where they are farther off than an eighth of that. That can find them wrong. It does not prove them right.

What is open
------------

- *Coincidences.* Where the slope tends to exactly 0 at an end in the numbers of Theorem 5 or 6, the next order decides, and it is not worked out. Two level points that fall together exactly are never settled, by any of these: the number of peaks then hangs on the last digit of the data.
- *The Gompertz*, where :math:`b` can have either sign, and *the Normal and the LogNormal*, whose curve is over the spread and has no pieces of this kind. Theorems 1 and 4 hold for them, and 2 and 3 with other bounds.
- How many rings are needed at most, for a given number of rows. Theorem 7 (d) comes to an end wherever :math:`g` and :math:`g'` are not 0 together, but no bound of the work is worked out.
