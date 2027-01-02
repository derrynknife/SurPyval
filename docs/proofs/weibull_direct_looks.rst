:orphan:

The Weibull Shape Without a Search
==================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 6 and 7. In Lean with limits: Lemma 1
(left out: (a)). Everything else is worked out here, and Lean has not checked it, also
where this page calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* The best Weibull for failures at known ages, with or without units still running, is found by solving one equation for the shape. Can the answer be written down instead?

- **Not with** :math:`+, -, \times, /` **and roots.** With failures at three different ages or more no such formula in the logs of the ages gives the best shape, whatever constants are in it (Theorems 1 and 2).
- **As a sum, yes.** The best shape is a convergent sum, whose terms are made of weighted power sums of the log ages. From the right one of some places known beforehand twenty terms are enough for *every* complete sample (Theorem 4), and for a complete sample there is a sum that converges from any
  place, though it is no way to work (Theorem 5).
- **As a product, faster.** From such a place each further factor doubles or triples the number of right digits, for all data (Theorem 6). From a plain start it can jump to and fro without end, as was found by computation. If two ends are kept it cannot, and the number of looks has a bound (Theorem 7).
- **And a search is not needed.** One exponential for each age, a number of passes over the data that is known before the first, and a formula: but for the rounding of the computer the result is within :math:`10^{-15}` of the best shape, in
  parts of itself, for *every* complete sample (Theorem 3). There is no condition on the data and nothing to wait for.

The equation
------------

At the log ages :math:`y_1 < \dots < y_k`, :math:`k \ge 2`, there are :math:`n_i` units, a whole number above 0, :math:`r_i \ge 0` of them failed there and the others still running. :math:`N = \sum n_i`,
:math:`r = \sum r_i \ge 1`, and :math:`u_i = y_i - \sum r_l y_l / r`, the log age less the mean one of the failures. :math:`M = \max u_i`. We ask that :math:`M > 0`: some unit is
older than the mean of the failures. (If not, all failures are at the greatest age, and there is no best shape.) With the scale at its best the slope of the log-likelihood in the shape :math:`b` is :math:`- r \, G(b)`,

.. math:: G(b) = K'(b) - \frac1b , \qquad K(b) = \log \sum_i n_i e^{b u_i} ,

so the best shape :math:`b^*` is the root of :math:`G`, which is that of

.. math:: \sum_i n_i (b u_i - 1) e^{b u_i} = 0 . \qquad (1)

The scale is then :math:`(\sum n_i x_i^{b} / r)^{1/b}`.

**Lemma 1.** *(a)* :math:`G` *has one root* :math:`b^* > 0`, *and rises by at least* :math:`1/b - 1/b'` *from* :math:`b` *to* :math:`b' > b`. *(b) For every* :math:`b > 0`

.. math:: \left| \frac{b}{b^*} - 1 \right| \le | b K'(b) - 1 | .

*(c) With* :math:`n_M` *units at the greatest age, and* :math:`W` *Lambert's function,* :math:`W e^{W} = x`,

.. math:: 1 < b^* M \le B := 1 + W \left( \frac{N - n_M}{e \, n_M} \right) .

*Proof.* (a) :math:`K''` is the variance of :math:`u` under the weights :math:`n_i e^{b u_i}`, above 0, so :math:`G' > 1 / b^2`. :math:`G \to - \infty` as :math:`b \to 0`, and :math:`G \to M > 0` as :math:`b \to \infty`.

(b) By (a) :math:`|G(b)| = |G(b) - G(b^*)| \ge |1 / b^* - 1 / b|`. Multiply by :math:`b`.

(c) :math:`1 / b^* = K'(b^*)` is a weighted mean of the :math:`u_i`, which are not all :math:`M`. So it is below :math:`M`. Let :math:`V = b^* M` and :math:`v_i = b^* u_i`. By (1)
:math:`n_M (V - 1) e^V = \sum_{u_i < M} n_i (1 - v_i) e^{v_i} \le N - n_M`, as :math:`(1 - v) e^v \le 1`. Divide by :math:`e \, n_M`: :math:`(V - 1) e^{V - 1} \le (N - n_M) / (e \, n_M)`, and :math:`W` rises. :math:`\blacksquare`

:math:`B` is 2.1 for ten ages, one unit at each, 5.4 for a thousand and 11.5 for a million.

No formula with roots
---------------------

**Theorem 1.** *If the log ages are algebraic numbers, for instance fractions,* :math:`b^*` *is transcendental. So no expression in the log ages made with* :math:`+, -, \times, /`, *roots and algebraic constants gives it on any
such sample.*

*Proof.* Let :math:`b^*` be algebraic. Then so are the numbers :math:`b^* u_i`, and they are all different. By the theorem of Lindemann and Weierstrass their exponentials are linearly independent over the algebraic numbers. The factors
:math:`n_i (b^* u_i - 1)` in (1) are algebraic, so they are all 0, and :math:`b^* u_i = 1` for every :math:`i`. But there are two different ones. An expression of the kind named is an algebraic number at algebraic log ages. :math:`\blacksquare`

This leaves formulas with other constants. For two ages there is one. (1) has there one unknown but for a factor, and with one failure at each :math:`b^* = 2.39936 / (y_2 - y_1)`, where the number is :math:`2 a` with
:math:`a \tanh a = 1`. For three ages there is none:

**Lemma 2.** *Let* :math:`f_1, \dots, f_p` *be algebraic functions of* :math:`t`, *analytic on an interval, and no difference* :math:`f_i - f_l`, :math:`i \ne l`, *constant. If* :math:`\sum a_i e^{f_i} = 0` *on the interval with algebraic functions* :math:`a_i`, *analytic there, then every* :math:`a_i = 0`.

*Proof.* If not, take such a sum, for any functions of this kind, with the fewest terms that are not 0. Divide it by its first one: it is :math:`1 + \sum_{i \ge 2} c_i e^{g_i} = 0` on a shorter interval, with :math:`g_i = f_i - f_1` and algebraic :math:`c_i`, none 0. There
is a second term, as 1 is not 0. The slope is :math:`\sum_{i \ge 2} (c_i' + c_i g_i') e^{g_i} = 0`, which has fewer terms, and the differences of its exponents are not constant either. So :math:`c_2' = - c_2 g_2'`, and :math:`c_2 e^{g_2}` is constant. Then :math:`e^{g_2}` is an algebraic function. But :math:`g_2` is algebraic and not
constant, so carried on in the complex plane it is infinite at some point, perhaps at infinity. There it is a series in a root :math:`\tau` of the distance with finitely many negative powers and at least one, and
:math:`e^{g_2}` has in :math:`\tau` infinitely many. An algebraic function has finitely many. :math:`\blacksquare`

**Theorem 2.** *Let* :math:`k \ge 3`. *On no open set of the* :math:`(y_1, \dots, y_k)`, *with the counts held, is* :math:`b^*` *an algebraic function of them. So no expression in the log ages made with* :math:`+, -, \times, /`, *roots and constants of any kind gives the best shape for all samples of an open set.*

*Proof.* Suppose it is one: :math:`A(y, b^*(y)) = 0` for a polynomial :math:`A \ne 0`, which we may take to have no factor in the :math:`y` alone. Hold all log ages but one at values in the open set at which :math:`A` is not 0 as a polynomial in the last two unknowns. Call the moving one :math:`t`, and its number :math:`m`.
:math:`b(t) = b^*` is analytic, by Lemma 1 (a) and the theorem on implicit functions, and algebraic. So are the :math:`f_i = b \, u_i`. Their differences are :math:`b \, (y_i - y_l)`. In (1) put the terms together whose exponents differ by a constant. By Lemma 2 each group adds up to 0 by itself. A term that is alone in its group
has :math:`b \, u_i = 1`. The mean of the failures, :math:`\bar y`, moves with :math:`t` at the rate :math:`r_m / r`.

*1. b is constant.* All ages but :math:`t` are in one group, and :math:`t` is alone. So :math:`u_m = t - \bar y` is constant, and it moves at the rate :math:`1 - r_m / r`. Then :math:`r_m = r`, and :math:`u_m = 0`, not :math:`1 / b`.

*2.* :math:`b = c / (t - y_j)` *for some* :math:`j` *and a constant* :math:`c \ne 0`. The ages :math:`t` and :math:`y_j` are one group. For any other :math:`i`, of which there is one at least, :math:`b (y_i - y_l)` is not constant for :math:`l \ne i`: for :math:`l \ne m` it is a constant over :math:`t - y_j`, and
:math:`b (y_i - t) = - c + c (y_i - y_j) / (t - y_j)`. So :math:`i` is alone, and :math:`u_i = 1 / b`. Two such :math:`i` would have the same :math:`u_i`, so there is one, and :math:`k = 3`. Then :math:`t - y_j = c (y_i - \bar y)` for all :math:`t`; both sides are linear in :math:`t`. At :math:`t = y_j` it says
:math:`y_i = \bar y`, where the other two ages are both :math:`y_j`: :math:`(r_m + r_j)(y_i - y_j) = 0`. So all failures are at :math:`y_i`, and :math:`u_i = 0`, not :math:`1 / b`.

*3. Neither.* Then no difference is constant, as :math:`b (y_i - y_l)` is constant only in case 1, or in case 2 with one of the two being :math:`t`. Every term is alone, and all :math:`u_i` are :math:`1 / b`. But they differ. :math:`\blacksquare`

**What this does not say.** Formulas with :math:`\exp` and :math:`\log`, of the log ages or of what is made of them, are **not excluded**, and nor are those in the ages and their logs together. Nothing here shows that there is one. Theorems 3 and 4 are as near as this page comes: they have one exponential for each age.

A fixed number of passes
------------------------

Let :math:`q = 8` and :math:`d = 16`. The numbers :math:`b_j = j / (q M)`, :math:`j = q, q + 1, \dots, J = \lceil q B \rceil`, go from below :math:`b^*` to it or beyond, by Lemma 1 (c).

1. *One exponential for each age:* :math:`w_i = e^{u_i / (q M)}`. The weights at :math:`b_j` are the powers :math:`w_i^j`, by multiplications.
2. *The place.* Find :math:`j < J` with :math:`G(b_j) \le 0 \le G(b_{j+1})`. As :math:`G` rises, halving does it, in at most :math:`\lceil \log_2 (J - q) \rceil` looks at the sign of :math:`\sum n_i (b_l u_i - 1) w_i^l`.
3. *The sums.* With :math:`v_i = b_j u_i`: :math:`m_l = \sum_i n_i w_i^j v_i^l` for :math:`l = 0, \dots, d + 1`.
4. *The answer.* :math:`\hat b = (1 + \delta) b_j`, with :math:`\delta` a root in :math:`[0, 1/j]` of the polynomial

   .. math:: P(\delta) = \sum_{l = 0}^{d} \frac{\delta^l}{l!} \left[ (1 + \delta) \, m_{l + 1} - m_l \right] ,

   or :math:`\delta = 1/j` if there is none. The data are not needed for it.

The number of passes depends on :math:`N / n_M` alone, through :math:`B`: with one unit at the greatest age, one for the exponentials, at most 6 looks for a thousand units and at most 7 for a million, a few multiplications for the powers, and 18 sums.

**Theorem 3.** *For all data with* :math:`M > 0`

.. math:: \left| \frac{\hat b}{b^*} - 1 \right| \le 9 \cdot 10^{-16} \, \frac{N}{r} + 2 \cdot 10^{-30} \, B ,

*but for rounding. For a complete sample* :math:`N / r = 1`.

*Proof.* :math:`G(b_q) < 0`, as :math:`b_q = 1 / M < b^*`, and :math:`G(b_J) \ge 0`, so there is a :math:`j`. For :math:`0 \le \delta \le 1/j` and :math:`b = (1 + \delta) b_j` let

.. math:: \Phi(\delta) = \sum_i n_i \left( (1 + \delta) v_i - 1 \right) e^{(1 + \delta) v_i} , \qquad D(\delta) = \sum_i n_i e^{(1 + \delta) v_i} .

Then :math:`b K'(b) - 1 = \Phi / D`, and by Lemma 1 (b) this bounds the error. :math:`P` is :math:`\Phi` with :math:`e^{\delta v}` cut after the power :math:`d`:

.. math:: \Phi(\delta) - P(\delta) = \sum_i n_i \left( (1 + \delta) v_i - 1 \right) e^{v_i} \, \rho(\delta v_i) , \qquad \rho(x) = \sum_{l > d} \frac{x^l}{l!} , \quad |\rho(x)| \le \frac{|x|^{p}}{p!} \max(1, e^x) ,

with :math:`p = d + 1 = 17`. So :math:`P(0) = \Phi(0) \le 0`. If :math:`P` has a root :math:`\delta` in :math:`[0, 1/j]`, :math:`|\Phi(\delta)|` is the size of this difference. If not, :math:`P < 0` at :math:`1/j`, where :math:`\Phi \ge 0`, and :math:`\Phi` is there at most the difference. So it is left to bound the difference over :math:`D`.

*Units with* :math:`v_i = - s < 0`. Each has at most

.. math::

    e^{-s} \left( 1 + (1 + \delta) s \right) \frac{(\delta s)^p}{p!} \le \delta^p \left[ \frac{1}{p!} \left( \frac{p}{e} \right)^p + \frac{1 + \delta}{p!} \left( \frac{p + 1}{e} \right)^{p + 1} \right] \le \delta^p \left[
    \frac{1}{\sqrt{2 \pi p}} + (1 + \delta) \sqrt{\frac{p + 1}{2 \pi}} \right] ,

as :math:`s^a e^{-s}` is highest at :math:`s = a`, and :math:`a! \ge \sqrt{2 \pi a} \, (a / e)^a`. With :math:`\delta \le 1/8` that is at most :math:`8^{-17} \cdot 2.01 < 9 \cdot 10^{-16}`. There are at most :math:`N` of them. The mean of :math:`v` over the failures is 0, so by Jensen's inequality :math:`D \ge \sum r_i e^{(1 + \delta) v_i} \ge r`.

*Units with* :math:`v_i \ge 0`. :math:`\delta v_i \le \delta b_j M = \delta j / q \le 1/8`, so :math:`|\rho| \le 8^{-17} e^{1/8} / 17!`. And :math:`|(1 + \delta) v_i - 1| \le \max(1, b M)`, with :math:`b \le b_{j+1} \le b^* + 1 / (q M)`, so at most :math:`B + \frac18 \le \frac98 B`. The sum of their :math:`n_i e^{v_i}` is at most :math:`D`. That is at most :math:`2 \cdot 10^{-30} B` in all. :math:`\blacksquare`

*The numbers 8 and 16.* Any others do: the error is of the order of :math:`q^{-(d + 1)}`. With 16 and 12 it is below :math:`4 \cdot 10^{-16} N / r`, with one look more and four sums fewer.

*What it is good for.* It is not a faster way. Newton's steps from a good start mostly need four to six exponentials for each age and few sums, and take less time. What it has is that the work is known beforehand, that every sample is covered, and that, but for rounding, the result needs no test.

The answer as a sum
-------------------

Let :math:`\nu = N / r`, which is 1 for a complete sample. Take now :math:`b_j = j / (Q M)` with a whole number :math:`Q \ge 64 \nu`, and :math:`j \ge Q` with :math:`G(b_j) \le 0 \le G(b_{j+1})`, found by halving as before. With :math:`v_i = b_j u_i` let

.. math::

    M_l = \frac{\sum_i n_i e^{v_i} v_i^l}{\sum_i n_i e^{v_i}} , \qquad X = \frac{1 - M_1}{M_2} , \qquad c_l = \frac{1}{l \, M_2} \left[ \frac{M_{l+1}}{(l-1)!} + \frac{M_l}{(l-2)!} \right] \; (l \ge 2) .

**Theorem 4.** *The best shape is*

.. math:: b^* = b_j \left( 1 + X + a_2 X^2 + a_3 X^3 + \dots \right) , \qquad a_2 = - c_2 , \quad a_3 = 2 c_2^2 - c_3 , \quad \dots ,

*where* :math:`\sum a_l X^l`, :math:`a_1 = 1`, *is the inverse of the power series* :math:`\delta + c_2 \delta^2 + c_3 \delta^3 + \dots` *The sum converges for all data with* :math:`M > 0`, *and what is left after* :math:`L` *terms with* :math:`X`, *in parts of* :math:`b_j`, *is at most*
:math:`0.21 \cdot 0.19^{L + 1}`: *less than* :math:`2 \cdot 10^{-16}` *for* :math:`L = 20`.

*Proof.* Let :math:`E` be the mean under the weights :math:`n_i e^{v_i}`, and :math:`\varphi(\delta) = E[((1 + \delta) v - 1) e^{\delta v}]`, an entire function. By (1) :math:`b^* = (1 + \delta^*) b_j` with :math:`\varphi(\delta^*) = 0`. Its slope is

.. math:: \varphi'(\delta) = (1 + \delta) \, E[v^2 e^{\delta v}] ,

so :math:`\psi(\delta) := (\varphi(\delta) - \varphi(0)) / M_2 = \delta + c_2 \delta^2 + \dots`, and :math:`\psi(\delta^*) = (1 - M_1) / M_2 = X`.

*Two bounds that hold for all data.* Let :math:`V = b_j M = j / Q \ge 1`. Then :math:`v_i \le V`, and :math:`0 \le \delta^* \le 1 / j = 1 / (Q V)`. For any :math:`b > 0`, with :math:`\omega_i = b u_i`, the sum of :math:`n_i e^{\omega_i}` is at least :math:`r`, as in Theorem 3. So under its weights a function :math:`g(-\omega) \ge 0` of the units with
:math:`\omega < 0` has a mean of at most :math:`\nu \sup_{s > 0} e^{-s} g(s)`.

*i.* :math:`M_2 \ge 0.91`. For :math:`b` from :math:`b_j` to :math:`b^*` let :math:`m = b K'(b)`, the mean of :math:`\omega`; it is at most 1. In :math:`\delta` it has the slope :math:`(m + \text{Var} \, \omega) / (1 + \delta) \le 1 + E \omega^2`. The units below 0 add at most :math:`\nu (2/e)^2 < 0.542 \nu` to the last. Those above add at most :math:`b^* M \le V + 1/Q` times
the mean of the positive part of :math:`\omega`, which is :math:`m` and that of the negative part, at most :math:`1 + \nu / e`. So

.. math:: 1 - M_1 \le \frac{1}{Q V} \left[ 1 + 0.542 \nu + (V + \tfrac1Q)(1 + 0.368 \nu) \right] \le \frac{1 + 0.542 + 1.016 \cdot 1.368}{64} < 0.046 ,

as :math:`V, \nu \ge 1`. And :math:`M_2 \ge M_1^2 > 0.91`.

*ii.* For complex :math:`\delta` with :math:`|\delta| \le t`, :math:`t \le 1 / (6 \nu V)`,

.. math:: |\psi'(\delta) - 1| \le \frac{1}{M_2} E \left[ v^2 \left( (1 + t) e^{t |v|} - 1 \right) \right] =: \eta(t) .

For the units with :math:`v \ge 0` the bracket is at most :math:`(1 + t) e^{t V} - 1 \le \frac76 e^{1/6} - 1 < 0.379`, and so is their part of :math:`\eta`. For :math:`v = - s` it is at most :math:`t (1 + s) e^{t s}`. With :math:`t \le \frac16` their part is at most

.. math:: \frac{\nu t}{0.91} \left[ \sup_s s^2 e^{- \frac56 s} + \sup_s s^3 e^{- \frac56 s} \right] \le \frac{\nu t}{0.91} \left[ \left( \frac{12}{5 e} \right)^2 + \left( \frac{18}{5 e} \right)^3 \right] < \frac{3.11}{6 \cdot 0.91} < 0.570 .

So :math:`\eta < 0.949` at :math:`t = \rho := 1 / (6 \nu V)`. :math:`\eta` is convex in :math:`t` and at :math:`t = 0` it is 0, so :math:`\eta(t) \le \eta(\rho) \, t / \rho`, and

.. math:: |\psi(\delta) - \delta| \le \int_0^{|\delta|} \eta(t) \, dt \le \tfrac12 \eta(\rho) \frac{|\delta|^2}{\rho} < 0.475 \, \frac{|\delta|^2}{\rho} . \qquad (2)

*The sum.* On the circle :math:`|\delta| = \rho` :math:`|\psi - \delta| < 0.475 \rho`. So for :math:`|x| < R := 0.525 \rho` the equation :math:`\psi(\delta) = x` has as many roots in the disc as :math:`\delta = x`, one (Rouché), and it is analytic in :math:`x`: it is :math:`\sum a_l x^l`, and :math:`|a_l| \le \rho / R^l` by Cauchy's bound.

:math:`\delta^* \le 1 / (64 \nu V) = \frac{6}{64} \rho`, inside the disc. By (2) :math:`X = \psi(\delta^*) \le \frac{6}{64} \rho \, (1 + 0.475 \cdot \frac{6}{64}) < 0.0980 \rho < 0.19 R`. So the sum converges at :math:`X`, to the one root in the disc, which is :math:`\delta^*`. What is left after :math:`L` terms is at most
:math:`\rho \sum_{l > L} 0.19^l \le \frac16 \cdot 0.19^{L+1} / 0.81`. :math:`\blacksquare`

*In words.* With :math:`X` alone this is one step of Newton's, and each further term adds a power to what is left. The place is chosen so that the whole sum converges, at a rate that is the same for all data. The looks for the place are as in Theorem 3, on a grid eight times as fine: at most three more of them for a complete sample. The numbers 64 and 20 are
what the proof needs, and are more than most samples do.

*An example, for a pocket calculator.* Failures at 12, 25, 31, 47 and 60. The mean of the logs is 3.4164524 and :math:`M = \log 60 - 3.4164524 = 0.6778922`. The best shape is between the places :math:`j = 64` and :math:`j = 110`, as :math:`64 B = 109.9`. Halving finds :math:`j = 97`: the sum in (1) is below 0 there and
above 0 at 98. So :math:`b_j = 97 / (64 M) = 2.2357906`, and

.. list-table::
   :header-rows: 1

   * - age
     - :math:`u`
     - :math:`v = b_j u`
     - :math:`e^v`
   * - 12
     - -0.931546
     - -2.082741
     - 0.124588
   * - 25
     - -0.197577
     - -0.441740
     - 0.642917
   * - 31
     - 0.017535
     - 0.039204
     - 1.039983
   * - 47
     - 0.433695
     - 0.969652
     - 2.637026
   * - 60
     - 0.677892
     - 1.515625
     - 4.552265

The weights add up to 8.996779, and the means under them are :math:`M_1 = 0.9952238`, :math:`M_2 = 1.5120951`, :math:`M_3 = 1.8975940`, :math:`M_4 = 3.1923862`. Then

.. math::

    X = \frac{1 - M_1}{M_2} = 0.00315868 , \quad c_2 = \frac{M_3 + M_2}{2 M_2} = 1.127472 , \quad c_3 = \frac{M_4 / 2 + M_3}{3 M_2} = 0.770187 ,

:math:`a_2 = -1.127472` and :math:`a_3 = 1.772198`. The sum gives, term by term,

.. list-table::
   :header-rows: 1

   * - up to
     - shape
     - off by, in parts of itself
   * - 1
     - 2.2357906
     - :math:`3 \cdot 10^{-3}`
   * - :math:`X`
     - 2.2428527
     - :math:`1 \cdot 10^{-5}`
   * - :math:`X^2`
     - 2.2428276
     - :math:`6 \cdot 10^{-8}`
   * - :math:`X^3`
     - 2.2428277239
     - :math:`3 \cdot 10^{-10}`

The best shape is 2.2428277232, and the scale :math:`(\sum x_i^b / 5)^{1/b} = 39.63706`.

**Theorem 5.** (From any place.) *Let the sample be complete and* :math:`b_0 > 0` *any number. Let* :math:`h(s) = \log ( b K'(b) )` *at* :math:`b = b_0 e^s`, *and let* :math:`s(y)` *be its inverse. For* :math:`a > 0` *put*

.. math:: w(t) = - \frac1a \log (1 - g t) , \qquad g = 1 - e^{-a} , \qquad \log \frac{b^*}{b_0} = \sum_{l \ge 1} \beta_l , \quad \sum_l \beta_l t^l = s \left( h(0) (1 - w(t)) \right) .

*There is an* :math:`a_0` *that depends on the data and* :math:`b_0`, *such that the sum converges for all* :math:`a > a_0`, *each time geometrically. Every* :math:`\beta_l` *is a finite expression in* :math:`a`, :math:`b_0`, :math:`h(0)` *and the sums* :math:`\sum n_i e^{b_0 u_i} u_i^p`, :math:`p \le l + 1`.

*Proof.* :math:`\sum n_i u_i = 0` for a complete sample, so :math:`K'(0) = 0`, and as :math:`K'' > 0`, :math:`K' > 0` for :math:`b > 0`. So :math:`h` is real analytic, and :math:`h' = 1 + b K'' / K' > 0`. By Lemma 1 there is an :math:`s^*` with :math:`h(s^*) = 0`. So the inverse is analytic in a neighbourhood, in the complex plane, of the closed segment between
:math:`h(0)` and 0, and :math:`s(0) = s^* = \log (b^* / b_0)`, :math:`s(h(0)) = 0`.

:math:`w(0) = 0`, :math:`w(1) = 1`. For :math:`|t| \le 1` the number :math:`z = 1 - g t` has :math:`e^{-a} \le |z| < 2` and :math:`|\arg z| < \pi / 2`. So :math:`- \log 2 / a < \text{Re} \, w \le 1` and :math:`|\text{Im} \, w| < \pi / (2 a)`. For a large enough :math:`a` all :math:`h(0)(1 - w(t))` are in that neighbourhood, and as it is open and the disc closed this is true on a somewhat larger disc. So
:math:`s(h(0)(1 - w(t)))` is analytic there, its power series converges geometrically at :math:`t = 1`, and its value there is :math:`s(0)`. The first :math:`l` terms of the series of :math:`s` about :math:`h(0)` need the first :math:`l` of :math:`h` about 0, which need the slopes of :math:`K` at :math:`b_0` up to the order :math:`l + 1`. :math:`\blacksquare`

*It says that there is such a sum, and is not a way to work.* :math:`a_0` is not known beforehand, and the larger :math:`a` is, the nearer :math:`g` is to 1 and the slower the sum, very soon hopelessly. How large :math:`a_0` is depends on how far from the real line :math:`h'` has its zeros and :math:`K'` its zeros and poles. **Not proven:** a bound for it from the data. With units still running :math:`K'` can be below 0 at small :math:`b`, and the theorem holds for the :math:`b_0` with :math:`K'(b_0) > 0`, by the same proof.

The answer as a product
-----------------------

In :math:`s = \log b` a step is a factor on :math:`b`. Let :math:`m = K'(b)`, and where :math:`m > 0`

.. math:: h = \log (b m) , \qquad h' = 1 + g , \quad g = \frac{b K''}{m} , \qquad h'' = g + \frac{b^2 K'''}{m} - g^2 ,

the slopes in :math:`s`. The best shape is where :math:`h = 0`. Newton's step and Halley's are the factors

.. math:: F = \left( \frac{1}{b m} \right)^{1 / (1 + g)} , \qquad F = \exp \left( - \frac{2 h h'}{2 h'^2 - h h''} \right) ,

and with either :math:`b^* = b_0 F_1 F_2 F_3 \cdots` where the product converges. After any factor Lemma 1 (b) says how far it is: :math:`| b / b^* - 1 | \le | b m - 1 |`.

**Theorem 6.** *Let* :math:`b_0 = b_j` *be the place of Theorem 4 on a grid with* :math:`Q \ge 128 \nu`. *Then both products converge to* :math:`b^*`, *for all data with* :math:`M > 0`. *After one, two, three and four factors* :math:`| \log (b / b^*) |` *is at most*

- :math:`7 \cdot 10^{-4}`, :math:`6 \cdot 10^{-6}`, :math:`4 \cdot 10^{-10}` *and* :math:`2 \cdot 10^{-18}` *with Newton's factors, and*
- :math:`2 \cdot 10^{-3}`, :math:`2 \cdot 10^{-5}`, :math:`2 \cdot 10^{-11}` *and* :math:`10^{-28}` *with Halley's.*

*Proof.* Let now :math:`E` be the mean under the weights at :math:`b^*`, :math:`w_i = b^* u_i`, :math:`V = b^* M > 1` and :math:`\rho = 1 / (6 \nu V)`. At :math:`b = (1 + \delta) b^*`

.. math:: b m = 1 + \frac{\Phi(\delta)}{A(\delta)} , \qquad \Phi = E[((1 + \delta) w - 1) e^{\delta w}] , \quad A = E[e^{\delta w}] .

:math:`E w = 1`, so :math:`\Phi(0) = 0`, and :math:`\mu := E w^2 \ge 1`. Take complex :math:`\delta` and write :math:`\kappa = |\delta| / \rho \le \frac12`.

*i. Four bounds.* Step ii of Theorem 4, with :math:`\mu \ge 1` in the place of 0.91, gives :math:`\eta(\rho) < 0.379 + 0.519 = 0.898`, so :math:`|\Phi / \mu - \delta| \le 0.449 \kappa |\delta|`. In the same way :math:`|A - 1| \le E[e^{|\delta| |w|} - 1]`, which is convex in :math:`|\delta|` and at :math:`\rho` at most
:math:`e^{1/6} - 1 + \nu \rho \, \sup_s s e^{-5s/6} < 0.182 + 0.074`; so :math:`|A - 1| \le 0.256 \kappa`. By step i there, :math:`\mu \le 0.542 \nu + V (1 + 0.368 \nu) \le 1.91 \nu V`, so :math:`\mu \rho < 0.319`. With :math:`x = \Phi / A` these give :math:`|x| \le 1.405 \, \mu |\delta| \le 0.449 \kappa < 0.225`.

*ii. h is nearly* :math:`\mu s`. :math:`|x / \mu - \delta| \le |\Phi / \mu - \delta| / |A| + |\delta| \, |1 / A - 1| \le (0.449 + 0.256) \kappa |\delta| / 0.872 \le 0.809 \kappa |\delta|`, and :math:`|\log (1 + x) - x| \le |x|^2 / (2 (1 - |x|)) \le 0.408 \, \mu \kappa |\delta|`. So :math:`h = \log(1 + x)` is analytic there, and
:math:`|h / \mu - \delta| \le 1.217 \kappa |\delta|`. Let :math:`s = \log (b / b^*)`, so :math:`\delta = e^s - 1`. For :math:`|s| \le 0.48 \rho`, which is at most 0.08, :math:`|\delta| \le 1.0412 |s|` and :math:`|\delta - s| \le 0.53 |s|^2 \le 0.089 |s|^2 / \rho`. So

.. math:: f(s) := \frac{h}{\mu} = s + s^2 q(s) , \qquad |q| \le \frac{1.41}{\rho} \quad \text{for } |s| \le 0.48 \rho .

Neither factor changes when :math:`h` is divided by :math:`\mu`. Measure :math:`s` in units of :math:`\rho` from here on, and let :math:`\theta = |s|`.

*iii. Newton's factor* takes :math:`s` to :math:`s - f / f' = s^2 (q + s q') / f'`, with :math:`f' = 1 + s (2 q + s q')` and, by Cauchy's bound, :math:`|q'| \le 1.41 / (0.48 - \theta)`. For :math:`\theta \le 0.05` :math:`\theta / (0.48 - \theta) < 0.117`, so the new :math:`\theta` is at most :math:`1.41 \cdot 1.117 \, \theta^2 / (1 - 1.41 \cdot 0.05 \cdot 2.117) < 1.86 \, \theta^2`.

*iv. Halley's factor* is Newton's step for :math:`f_2 = f / \sqrt{f'}`. For :math:`\theta \le 0.16` :math:`|f' - 1| \le 1.41 \cdot 0.16 \cdot 2.5 = 0.564`, so :math:`f_2` is analytic there, and :math:`|1 / \sqrt{f'} - 1| \le 0.436^{-1/2} - 1 < 0.515`. So :math:`|f_2 - s| \le |f - s| \cdot 1.515 + 0.16 \cdot 0.515 \le 0.138`. With :math:`f = s + q_0 s^2 + \dots` is :math:`f_2 = (s + q_0 s^2)(1 - q_0 s) + \dots`, which has no term in
:math:`s^2`. So by Schwarz's lemma :math:`f_2 = s + s^3 p(s)`, :math:`|p| \le 0.138 / 0.16^3 < 33.7`. The step takes :math:`s` to :math:`s^3 (2 p + s p') / f_2'`, :math:`f_2' = 1 + s^2 (3 p + s p')`, :math:`|p'| \le 33.7 / (0.16 - \theta)`. For :math:`\theta \le 0.0473` :math:`\theta / (0.16 - \theta) < 0.42`, and the new :math:`\theta` is at most
:math:`33.7 \cdot 2.42 \, \theta^3 / (1 - 0.0473^2 \cdot 33.7 \cdot 3.42) < 110 \, \theta^3`. For :math:`\theta \le 0.012` it is at most :math:`72 \, \theta^3`, in the same way.

*v. The start.* :math:`b_j \le b^* \le (1 + 1/j) b_j`, :math:`j \ge 128 \nu \, b_j M`, and :math:`V \le (1 + \frac{1}{128}) b_j M`. So at the start :math:`\theta \le 6 \nu V / j \le \frac{6}{128} (1 + \frac{1}{128}) < 0.0473`. Newton's factors give 0.0042, :math:`3.3 \cdot 10^{-5}`, :math:`2.1 \cdot 10^{-9}` and :math:`8.3 \cdot 10^{-18}`, and Halley's 0.0117, :math:`1.16 \cdot 10^{-4}`, :math:`1.2 \cdot 10^{-10}` and :math:`10^{-28}`.
:math:`|\log (b / b^*)| = \rho \theta \le \theta / 6`. From then on each new :math:`\theta` is less than a hundredth of the last. :math:`\blacksquare`

For the example above, from :math:`b_j = 2.2357906`, one factor of Newton's gives 2.2428248 and two 2.24282772322; one of Halley's gives 2.2428277215. The best shape is 2.24282772322.

**A start that is not safe.** On most data the product converges from the plain start :math:`b_0 = \min \{ 1.28255 / \text{sd}(u) , \; (1 + \log (N / n_M)) / M \}` too, which needs no grid. *Not on all.* Take 10,000 failures: one at the log age -10, 9,998 at 0 and one at 0.1, that is the ages 0.000045, 1 and 1.105. In units of :math:`1 / M`
Newton's factors give 1.295, 81.7, 1.00, 88.3, 1.00, 88.3 and so on, and Halley's 1.295, 41.0, 1.00, 56.2, 1.00, 56.2 (by computation, to 50 digits). With 400 failures, one at :math:`e^{-1}`, 398 at 1 and one at :math:`e^{0.05}`, Newton's go to and fro between 1.018 and 14.2, and Halley's converge.
Below :math:`b^*` :math:`m` is close to the level of the many, above it to :math:`M`, and in both places :math:`h' \approx 1`: a step goes to one over the level it is at, and that is far on the other side each time.

**Theorem 7.** (Any start, with two ends.) *Keep two numbers* :math:`l < b^* \le c`, *at first* :math:`l = 1 / M` *and* :math:`c = B / M`. *Start at any* :math:`b` *between them. At each look put* :math:`b` *in the place of* :math:`l` *if* :math:`b m \le 1`, *and else in that of* :math:`c`. *If* :math:`|b m - 1| \le 1 / (128 \nu B)`, *go on with the factors alone,
Newton's or Halley's. If not, the next* :math:`b` *is that of a factor if* :math:`m > 0`, *if it is between* :math:`l` *and* :math:`c`, *and if* :math:`|b m - 1|` *is at most half of what it was at the last look at which a factor was taken, if there was one; and else it is* :math:`\sqrt{l c}`. *For all data with* :math:`M > 0` *the factors go on alone after at most*

.. math:: 3 + \log_2 (128 \, \nu B^2) + \log_2 \max (1, \; 384 \, \nu^2 B^3 \log B)

*looks, and then the bounds of Theorem 6 hold for them.*

*Proof.* :math:`b m - 1` has the sign of :math:`G`, which rises, so :math:`l` and :math:`c` stay on their sides, and all :math:`b` are between them. Let :math:`\varepsilon = 1 / (128 \nu B)`, and count the looks with :math:`|b m - 1| > \varepsilon`.

*Those followed by a factor.* At the first, :math:`0 < b m \le b M \le B`, so :math:`|b m - 1| \le B`. It is at least halved from each to the next. So there are at most :math:`1 + \log_2 (B / \varepsilon)`.

*Those followed by a mean.* The look at :math:`\sqrt{l c}` moves one end there, so :math:`\log (c / l)` is at least halved. It was :math:`\log B` at first. With :math:`v = b u` the slope of :math:`b m` in :math:`\log b` is :math:`b m + \text{Var} \, v \le B + 0.542 \nu + B (B + 0.368 \nu) \le 3 \nu B^2`, by the bounds of step i of Theorem 4, which hold for every :math:`b`, with
:math:`b m \le b M \le B`. So after :math:`k` means :math:`|b m - 1| \le 3 \nu B^2 \, 2^{-k} \log B`. This is above :math:`\varepsilon` only for :math:`k < \log_2 (3 \nu B^2 \log B / \varepsilon)`, so there are at most :math:`1 + \log_2 (3 \nu B^2 \log B / \varepsilon)` if that logarithm is not below 0, and at most one else. With the look that ends it this is the number.

*Then* :math:`|b / b^* - 1| \le \varepsilon` by Lemma 1 (b), so :math:`|\log (b / b^*)| \le 1 / (127 \nu B)`. In the units of Theorem 6 that is :math:`\theta \le 6 \nu V / (127 \nu B) \le 6 / 127 < 0.0473`, as :math:`V \le B`, and steps iii to v of its proof go on from there. :math:`\blacksquare`

For a thousand complete failures at different ages the number is 31, and 37 for a million. By computation, 500 samples of ten kinds needed at most six looks in all with Newton's factors and four with Halley's, until :math:`|b m - 1|` was below :math:`10^{-25}`.

*Units still running.* There :math:`m` can be 0 or below at a small :math:`b`, where :math:`h` is not defined. That is always below :math:`b^*`, as :math:`m` rises and is :math:`1 / b^*` there. Theorem 7 takes the mean then; at the places of Theorem 6 it does not happen. Nor is :math:`m` below 0 at any place at or above :math:`b^*`, as :math:`B / M`; but a factor from there can lead to one where it is, and then the mean is taken.

*Steps that go one way,* from above :math:`b^*` down to it, are a product as well, with every factor between 0 and 1.

*Weibull data without scatter.* If the sums are means over the law of a Weibull itself, with the shape :math:`\beta`, :math:`b m = T(b / \beta)` with :math:`T(z) = z \, (\psi(1 + z) + \gamma)`, :math:`\psi` the digamma function and :math:`\gamma` Euler's number, and :math:`T(1) = 1`. So one factor, :math:`1 / T^{-1}(b m)`, is enough for them from any :math:`b`.

Earlier work
------------

This is what we have read ourselves. It is not a survey, and much more has been written about this equation.

- *An error limit from one look, and a way that ends from any start, are known for complete data.* Mao and Li (2009, `arXiv:0906.4823 <https://arxiv.org/abs/0906.4823>`__) show that the slope of :math:`G` is between :math:`1 / b^2` and :math:`1 / b^2 + \log^2 (x_{\max} / x_{\min})` (their Theorem A). So one look at any shape gives two ends with the best shape between them, and going to
  the middle at least halves the distance each time (their Theorem B). Lemma 1 (b) and Theorem 7 are of this kind. What they add is units still running, a limit in parts of :math:`b` without the range of the ages in it, and a number of looks that is known beforehand.
- *The step* :math:`b \to 1 / m(b)`. Kernane and Raizah (2009, `arXiv:0902.0117 <https://arxiv.org/abs/0902.0117>`__) use it for complete data, for units still running at one age, and for units taken away at failures. They prove that it stands still at one place only, the best shape, and not that it gets there. It need not: with failures at 1, 1.05, 1.1 and 10, and 52 units taken away at 1.1, the best shape is 1.790799, the slope of the step there is -3.91, and from a
  start 0.1 % above or below it a few steps lead to a shape below 0.
- *Steps that go one way from any start* are known for complete data. Li, Zhou, Lange and Tian (2022, `arXiv:2212.00797 <https://arxiv.org/abs/2212.00797>`__, 1.2.2 of the supplement) put in the place of the slope a bound that it never passes, and solve a quadratic equation at each step.

For late entry see "Earlier work" in ``weibull_direct_late``.

Rounding
--------

**Not proven:** the effect of rounding. The power :math:`w^j` has about :math:`j` times the relative error of :math:`w`, a few units in the 15th digit, and it differs from age to age. And nothing here is about units found failed, intervals or late entry.
