:orphan:

Proof by Boxes: a Ceiling for Any Likelihood
============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 2, 3, 4, 5 and 7. In Lean with limits:
Lemma 3 (left out: that a function meets the rules: the incomplete gamma and beta
functions; ``log Γ`` and ``log(1 + t) / t`` on a range that reaches the end of their
domain, or infinity (no fit's search has a function of these two); where the derivatives
rise and fall: where ``log Γ`` is lowest, used only for a range that reaches across it
(no fit has one)); Theorem 1 (left out: the slopes: a slope along a parameter in which
the box has no width, where the range has one end only; the second derivatives: where
they are not); Lemma 5 (left out: (a): the second derivatives of a power whose base
reaches 0, with an exponent of at least 2, in the turned parameters); Theorem 8 (left
out: more than one parameter: it needs the degree of Brouwer, which Mathlib does not
have. The code uses it only as a check on a count, and no fit uses the count).
Everything else is worked out here, and Lean has not checked it, also where this page
calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

For many models no change of parameters makes the log-likelihood concave, and
the log-likelihood can have several peaks. No climb is then sure to find the
highest. What can still be proven is the last of the four statements of
:doc:`/Proofs That a Fit Has a Solution`: that the fit in hand is the best
answer, over every parameter value there is. This page proves that the method
of ``surpyval/utils/box_proof.py`` does so.

**It is a computer-assisted proof, and not a search.** A search tries points,
and says nothing of the points between them. Here the parameter space is
divided into finitely many boxes, and for each box one inequality is
established that holds at *every* point of it, all of the infinitely many. Two
things make that possible. Theorem 1 turns a formula into such an inequality,
with every rounding error of the computer inside it. Theorem 4 shows that the
inequalities of the boxes together cover the region. The computer's part is a
finite number of additions, multiplications and comparisons, each with a proven
error. If a box cannot be settled the answer is "unfinished", and nothing is
claimed. No random number is used and no sample is drawn.

The statements, in the order in which other pages may want to cite them:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Name
     - What it says
   * - Theorem 1
     - What the computer works out over a box bounds the log-likelihood and its
       derivatives at every point of the box, rounding included.
   * - Theorem 2
     - Three ceilings for a box.
   * - Theorem 3
     - The box round the fit holds one peak; how close it is, and how much
       higher at most.
   * - Theorem 4
     - The boxes cover the region: a ceiling for all of it.
   * - Theorem 5
     - What "proven", "higher", "only_one" and "exists" each state.
   * - Theorem 6
     - What "local maximum" states.
   * - Theorem 7
     - How many peaks there are, exactly.
   * - Theorem 8
     - Peaks, pits and saddles balance: a check on the count.

What is assumed
---------------

**The machine.** Numbers are IEEE 754 double precision. :math:`+`, :math:`-`,
:math:`\times`, :math:`/` and the square root give the double nearest to the exact result, and results next
to 0 are not flushed to 0. Write
:math:`u = 2^{-53}`, and :math:`\eta = 2^{-1074}` for the smallest double above
0.

**Four functions.** ``exp``, ``expm1``, ``log`` and ``log1p``, as numpy has them,
are within 8 units in the last place of the exact value. This is *trusted, and
not proven here*. It is compared with stored exact values on the machine at
hand, and where that fails the code calls nothing proven; but a comparison at
some arguments is not a proof for all.

**Sums of products.** Products of matrices, and the lengths of vectors, are left to
numpy. They are taken to be sums of products, in any order, a product and a sum
rounded together or apart. With :math:`n` terms the error is then at most
:math:`n u` times the sum of the sizes (Jeannerod and Rump, 2013, as for Lemma 2). There are at
most :math:`d` terms, and the code allows at least :math:`128 u`. What is lost next to 0 is allowed for
by itself.

A routine for eigenvectors and one for the inverse of a matrix are also used, but nothing is taken from them: what
they give is only tried, and each theorem holds for any such matrix. Nothing else is taken from numpy's or
scipy's functions. A cosine is replaced by :math:`1 - b^2 / 2`, which is not larger, and whole powers are
multiplied out.

**The model.** The region :math:`R` is a box :math:`\{x : a_i \le x_i \le b_i\}`
with finite ends, in :math:`d` parameters. The log-likelihood :math:`L` is
written as a formula: a finite expression in the parameters and in constants,
made of :math:`+, -, \times, /` and the functions listed under Lemma 3. The
data are the doubles they are stored as.

The formula has a value in :math:`[-\infty, \infty]` at every point, by these
conventions. :math:`\log t` is :math:`-\infty` for :math:`t \le 0`,
:math:`\log(1 + t)` for :math:`t \le -1` and :math:`\log(1 - e^{-t})` for
:math:`t \le 0`. :math:`0 \times \infty = 0` and :math:`0^0 = 1`. A power
:math:`t^p` of a number :math:`t < 0` is taken as :math:`-|t|^p`, but for
:math:`t^0 = 1`. Functions
take their limits at :math:`\pm \infty`. Everything else that is not defined is
:math:`\infty`: :math:`1 / 0`, :math:`\infty - \infty`, and the other functions
outside their domains.

The convention for a power of a negative number costs nothing: over a box that reaches such numbers the code gives the
power every value and every slope. So a ceiling of such a box holds whatever the value there is, no such box is closed by a
slope of the power, and no answer rests on it. (For the exponent 0 itself, a constant, it gives the slope 0, which is that of 1.)

That the formula is the model's log-likelihood, and what holds *outside*
:math:`R`, is for the author of the model's own proof; Theorem 5 says exactly what
is needed of them.

Rounding
--------

**Lemma 1.** *Let* :math:`x` *be the exact result of one operation on two
doubles, and* :math:`r` *the double that the machine gives, finite. With*
:math:`\varphi = u (1 + 2 u)`, *what the machine gives for*
:math:`r + (\varphi |r| + \eta)` *is at least* :math:`x`, *and for*
:math:`r - (\varphi |r| + \eta)` *at most* :math:`x`. *For a sum or a difference
with* :math:`r = 0`, :math:`x = 0`.

*Proof.* Take the first; the second is its mirror image. Let :math:`e` be the
double that comes out for :math:`\varphi |r| + \eta`.

Let :math:`2^k \le |r| < 2^{k+1}` with :math:`r` a normal number. Then
:math:`|x - r| \le u 2^k`, half the distance between doubles of that size, and
the double after :math:`r` is at least :math:`2 u 2^k` above it, but for
:math:`r = -2^k`, where it is :math:`r + u 2^k`. It is enough that
:math:`e > u 2^k`. For then :math:`r + e` is beyond the point halfway to the
next double, and what comes out is at least that double, which is at least
:math:`x`; or, for :math:`r = -2^k`, it is beyond the double :math:`r + u 2^k`,
which is at least :math:`x`. If :math:`u 2^k` is a normal number, :math:`\varphi |r|
\ge u 2^k (1 + 2 u)`, which is the double after :math:`u 2^k`; rounding keeps
order, so :math:`e` is at least that. If it is not, :math:`u 2^k` is a multiple of
:math:`\eta` (or below :math:`\eta`), so :math:`\varphi |r|` rounds to at least
:math:`u 2^k`, rounded down to a multiple of :math:`\eta`, and adding
:math:`\eta`, exact for numbers so small, gives more than :math:`u 2^k`.

Let :math:`r` be 0 or below the normal numbers. Then
:math:`|x - r| \le \eta / 2 < e`, and :math:`r + e` is a multiple of
:math:`\eta` so small that it is exact. A sum of two doubles is a multiple of
:math:`\eta`; if it rounds to 0 it is 0. :math:`\blacksquare`

A result that overflows is replaced by the largest double where a lower end is
wanted, and is :math:`\infty` as an upper end. Both are right.

**Lemma 2.** *For* :math:`n` *finite doubles* :math:`x_j`, *added by the machine in any
order without overflow, the exact sum differs from the result by at most*
:math:`(n - 1) \, u \sum |x_j|`. *The code adds*
:math:`2 u (n + 8) \sum |x_j|`, *worked out by the machine, for* :math:`n < 2^{40}`;
*that is more.*

*Proof.* The first is a theorem of Jeannerod and Rump (2013, "Improved error
bounds for inner products in floating-point arithmetic", SIAM J. Matrix Anal.
Appl. 34, 338-344). By it, the machine's :math:`\sum |x_j|` is at least
:math:`(1 - n u)` times the exact one. The factor of 2 and the 8 further terms
cover that, the rounding of the product, and that of the last addition, which
is at most :math:`u` times about :math:`\sum |x_j|`. Where the result is
:math:`-\infty` though no term is, the sum is taken again of the terms times
:math:`2^{-40}`, which cannot overflow. :math:`\blacksquare`

A *range* is :math:`[p, q]` with :math:`-\infty \le p \le q \le \infty`. A result
of ``exp``, ``expm1``, ``log`` or ``log1p`` is off by at most :math:`16 u` of its
size, by the assumption. Its range goes :math:`18 u` of its size to either side, and
the two more cover the rounding of that step. (Each has :math:`16 \eta` more, for
results next to 0.)

Ranges for the functions
------------------------

**Lemma 3.** *For each function* :math:`f` *of the list below, and each range* :math:`U`
*of its argument, the code gives ranges that hold* :math:`f(t)` *for every* :math:`t`
*in* :math:`U`, *and* :math:`f'(t)` *and* :math:`f''(t)` *for every* :math:`t` *in*
:math:`U` *at which they exist. The functions are* :math:`e^t`, :math:`e^t - 1`, :math:`\log t`,
:math:`\log(1 + t)`, :math:`\log(1 - e^{-t})`, :math:`\log(1 + e^t)`,
:math:`t^2`, :math:`1/t`, :math:`t^p`, :math:`\log \Phi(t)`,
:math:`\log \Gamma(t)`, :math:`\log(1 + t) / t`, :math:`(1 - e^{-t}) / t`, *the log
of a sum of exponentials, the logs of the regularised incomplete gamma and
beta functions, and the log of* :math:`\Phi(b) - \Phi(a)`.

*Proof.* The way is the same for all. If a function rises on :math:`U`, its values
lie between those at the two ends; the same if it falls. So it is enough to know
where each function and derivative rises or falls, and to have a range for its
value *at a single number*.

*Where they rise and fall.*

- :math:`e^t`, :math:`e^t - 1`, :math:`\log t`, :math:`\log(1 + t)`, :math:`t^2`,
  :math:`1 / t`: by calculus, on each side of 0 for the last two.
- :math:`\log(1 - e^{-t})`, :math:`t > 0`, rises. Its slope :math:`1 / (e^t - 1)`
  falls. Its second derivative :math:`-1 / [(e^t - 1)(1 - e^{-t})]` rises.
- :math:`\log(1 + e^t)` rises, and so does its slope :math:`s = 1 / (1 + e^{-t})`. Its
  second derivative :math:`s (1 - s)` is even and falls away from 0.
- :math:`\log \Gamma`, :math:`t > 0`: its second derivative
  :math:`\sum_{k \ge 0} (t + k)^{-2}` falls and is above 0. So its slope rises, and it
  falls and then rises, with its lowest point between 1.4616321449683622 and
  1.4616321449683625.
- :math:`\log(1 + t) / t = \int_0^1 (1 + s t)^{-1} ds` for :math:`t > -1`, and
  :math:`(1 - e^{-t}) / t = \int_0^1 e^{-s t} ds`. Differentiated under the
  integral, each derivative has one sign, and that sign alternates. So the function
  falls, its slope rises and its second derivative falls.
- :math:`\log \Phi` rises. With :math:`h = \Phi' / \Phi` its slope, and :math:`Z`
  standard normal, :math:`E(Z \mid Z < t) = -h(t)`, and
  :math:`v(t) = \operatorname{Var}(Z \mid Z < t) = 1 - h (h + t)`. The second derivative
  is :math:`h' = -h (h + t) = v - 1`. As :math:`h + t = E(t - Z \mid Z < t) > 0`, the
  slope falls. And :math:`v' = h \, [(h + t)^2 - v]`. The time :math:`T = t - Z` given
  :math:`Z < t` has a log-concave density on :math:`T > 0`, so its survival function
  :math:`G` is log-concave (Lemma 1 of :doc:`/Proofs That a Fit Has a Solution`), and
  :math:`G(s + w) / G(s)` falls in :math:`s`. With :math:`m = E T`, therefore
  :math:`\int_s^\infty G \le m G(s)`, and
  :math:`E T^2 = 2 \int_0^\infty \int_s^\infty G \, ds \le 2 m^2`. So
  :math:`v = E T^2 - m^2 \le m^2 = (h + t)^2`, and :math:`v' \ge 0`: the second
  derivative rises.
- :math:`t^p`, :math:`t \ge 0`, in both arguments. With :math:`w = \log t` the function
  and its derivatives are made of :math:`w^k e^{p w}`, :math:`k = 0, 1, 2`. Its derivative
  in :math:`p` is :math:`w^{k+1} e^{p w}`, whose sign is that of :math:`w^{k+1}`. In
  :math:`w`, for :math:`p > 0`: :math:`e^{p w}` rises; :math:`w e^{p w}` falls to
  :math:`-1 / (e p)` at :math:`w = -1/p` and rises after; :math:`w^2 e^{p w}` rises to
  :math:`4 / (e p)^2` at :math:`-2/p`, falls to 0 at 0 and rises after. Where
  :math:`p` can be 0 or less the range is that of the product of the factors' ranges.

*A single number.* What is evaluated there is a formula in the operations above, in
ranges, or a series with a bound on what is left out.

- :math:`\Phi` *below* :math:`-2`. For :math:`t > 0` let
  :math:`I_n = \int_t^\infty (s - t)^n / n! \; \varphi(s) \, ds` and
  :math:`I_{-1} = \varphi(t)`, with :math:`\varphi = \Phi'`. By parts
  :math:`I_{n-1} = t I_n + (n + 1) I_{n+1}`. So :math:`y_n = I_{n-1} / I_n` has
  :math:`y_n = t + (n + 1) / y_{n+1}`, and :math:`y_n > t`. Put :math:`t` for
  :math:`y_N`, which is too small. Each step back turns "too small" into "too large"
  and the other way round. So starts at two neighbouring :math:`N` give one number
  below and one above :math:`y_1`, and :math:`\varphi(t) / \Phi(-t) = y_0 = t + 1 /
  y_1`. All is above 0 and added or divided, so that the relative rounding error
  grows by at most :math:`2 u` a step.
- :math:`\Phi` *from* :math:`-2` *to 2*:
  :math:`\Phi(t) - 1/2 = \varphi(t) \sum_k t^{2k+1} / (1 \cdot 3 \cdots (2k+1))`, as both
  sides are 0 at 0 and have the same derivative. The terms have one sign. After 40
  of them each is below 4/81 of the one before.
- :math:`\log \Gamma` *and its derivatives*: moved up to an argument of at least 12, or
  close below it, by :math:`\Gamma(t + 1) = t \Gamma(t)`, then Stirling's series. For
  real :math:`t > 0` what is left out has the sign of the first term left out and is
  smaller (`DLMF 5.11(ii) <https://dlmf.nist.gov/5.11#ii>`_). The same holds for the
  derivatives. By Binet's formula what the series stands for is
  :math:`\int_0^\infty e^{-t s} \beta(s) \, ds`, with
  :math:`\beta(s) = 2 \sum_{k \ge 1} (s^2 + 4 \pi^2 k^2)^{-1}`. Each term of
  :math:`\beta` lies between any two neighbouring partial sums of its geometric series in
  :math:`s^2`, at every :math:`s`. So does the integral, and so do its derivatives in
  :math:`t`, which only bring in powers of :math:`-s`.
- *The two averages* near 0: their power series. At :math:`|t| \le 1/16` the terms after
  the eighteenth add up to at most 64 times the next power of :math:`|t|`.
- *The incomplete gamma and beta functions*: Lemma 4.

*The log of* :math:`\Phi(b) - \Phi(a)` is made of the others in two ways, from the left tail and from the right, and what is
given is the overlap of the two ranges: each holds the value, or the derivative, so the overlap does. For the derivatives the code asks more
of an overlap, as Lemma 5 (a) needs it.

*The log of a sum of exponentials.* With :math:`z_r` the rows and
:math:`p_r = e^{z_r} / \sum_s e^{z_s}`, the slope is :math:`\sum p_r z_r'`, and as
:math:`\sum p_r = 1`, for any numbers :math:`k_i`,

.. math::

    \partial_i = k_i + \sum_r p_r (\partial_i z_r - k_i) , \qquad
    \partial_i \partial_j = \sum_r p_r \, \partial_i \partial_j z_r
    + \sum_r p_r (\partial_i z_r - k_i)(\partial_j z_r - k_j)
    - (\partial_i - k_i)(\partial_j - k_j) .

:math:`p_r` rises in :math:`z_r` and falls in the others, which gives its range.
:math:`\blacksquare`

**Lemma 4.** *Lemma 3 holds for the regularised incomplete gamma functions*
:math:`P(a, x)` *and* :math:`1 - P`, *and the incomplete beta function*
:math:`I_x(a, b)`, *with their first and second derivatives in every argument.*

*Proof.* Let :math:`t` follow the gamma law of shape :math:`a`, cut off above at
:math:`x`. Differentiating :math:`\log \int_0^x t^{a-1} e^{-t} dt` under the integral, its
slope in :math:`a` is :math:`E \log t`, and its second derivative
:math:`\operatorname{Var} \log t`. In :math:`y = \log x` the slope is
:math:`q = x^a e^{-x} / \int_0^x t^{a-1} e^{-t} dt`, the second derivative
:math:`q (a - x - q)`, and the mixed one :math:`q \, E \log (x / t)`. Above :math:`x`
the same holds with the signs that the other end of an integral has. For the
regularised functions the slope and the second derivative of
:math:`\log \Gamma(a)` are taken off. For the beta law, :math:`\log t` goes with
:math:`a` and :math:`\log(1 - t)` with :math:`b`, and the mixed derivative in
:math:`a` and :math:`b` is their covariance; :math:`\psi'(a + b)` comes in from the beta
function.

*Over ranges of the arguments.* Let two laws have densities whose ratio
:math:`f_2 / f_1` rises. Then :math:`E_2 g \ge E_1 g` for every :math:`g` that rises:
for two independent draws :math:`s, t` from the first law,

.. math::

    2 \left( E_2 g - E_1 g \right) = E_1 \left[ (g(s) - g(t))
    \left( \tfrac{f_2}{f_1}(s) - \tfrac{f_2}{f_1}(t) \right) \right] \ge 0 .

The ratio rises when :math:`a` grows (it is :math:`t` to a power), when :math:`b` falls
(:math:`1 - t` to a negative power), and when a cut from above or from below moves up (it
is 0 or infinite and then constant). So the mean of a function that rises, or falls,
over a box of :math:`(a, b, x)` is largest at one corner and smallest at the opposite
one. That is used for :math:`\log(X / t)`, its square, :math:`\log[(1 - t) / (1 - X)]`, its
square, and the product of the two, with :math:`X` the largest :math:`x` in the range:
each is at least 0 below :math:`X` and falls in :math:`t`. (Above a cut, for
:math:`\log(t / x)`: in :math:`w = \log(t / x) \ge 0` the density is a multiple of
:math:`e^{a w - x e^w}`, and the ratio rises when :math:`a` grows or :math:`x` falls. Below
a cut, for :math:`\log(x / t)`, it is :math:`e^{-a w - x e^{-w}}`, and rises when
:math:`a` falls or :math:`x` grows.) Variances and the covariance are differences of
such means, cut to where they are known to be: a variance is not below 0; that of a
log-concave law cut off on one side is not larger than the whole law's, as it grows as the cut moves
away (the step made for :math:`\Phi` in Lemma 3 needs only that the density is log-concave); the covariance of
a function that rises and one that falls is not above 0. The probabilities themselves
rise or fall in each argument. So does the slope :math:`q`: :math:`1/q` is the sum
:math:`\sum c_n` below, or an integral of the density in :math:`w` over its value at 0. For the beta function
the density at :math:`x`, times :math:`x (1 - x)`, over the probability is :math:`a` over the
second sum below. That sum over :math:`a` has the terms :math:`x^n (a + b) \cdots (a + b + n - 1) /
[a (a + 1) \cdots (a + n)]`, which rise with :math:`b` and with :math:`x`, and fall with
:math:`a`, as the log of one has the slope :math:`\sum_{k<n} 1 / (a + b + k) - \sum_{k \le n} 1 /
(a + k) < 0` in it.

*At a single point.*

.. math::

    \int_0^x t^{a-1} e^{-t} dt = x^a e^{-x} \sum_{n \ge 0} c_n , \quad
    c_n = \frac{x^n}{a (a + 1) \cdots (a + n)} , \qquad
    \int_0^x t^{a-1} (1 - t)^{b-1} dt = \frac{x^a (1 - x)^b}{a} \sum_{n \ge 0}
    \prod_{k < n} \frac{(a + b + k) \, x}{a + 1 + k} .

(By parts, over and over; `DLMF 8.7.1 <https://dlmf.nist.gov/8.7#E1>`_ and
`8.17.8 <https://dlmf.nist.gov/8.17#E8>`_.) The derivatives in :math:`a` and :math:`b` are
taken term by term. A term's log has the derivatives
:math:`\mp \sum 1 / (a + k)`, or sums of :math:`1/(a+b+k)` and
:math:`1/(a+b+k) - 1/(a+1+k)`, whose terms all have one sign, that of :math:`1 - b`
for the last. So every series is a sum of terms of one sign, or a difference of two
such, and its relative rounding error is at most a fixed number of :math:`u` a term.
The terms left out are at most :math:`\rho` times the one before from some term on
(:math:`\rho = 1/2` for the gamma function, and for the beta function the larger of
:math:`x` and the last ratio, as the ratios tend to :math:`x` from one side), and the sums
that multiply them grow by at most their last step. So what is left out is at most a
multiple of :math:`\sum_j \rho^j`, :math:`\sum_j j \rho^j` and :math:`\sum_j j^2 \rho^j`.
The other tail is 1 less this one, or for the beta function the same series with
:math:`(b, a, 1 - x)`.

For :math:`x \ge 5`, :math:`x \ge a` the upper gamma tail is
:math:`x^a e^{-x} \int_0^\infty e^{a w - x (e^w - 1)} dw`, and the means have
:math:`w` and :math:`w^2` in the integral. Up to an end :math:`W` it is worked out by the
rule of Gauss and Legendre with 16 points on each of 8 equal pieces. The function under
the integral is analytic everywhere. So on each piece, of half length :math:`H`, the
rule is off by at most :math:`\tfrac{64}{15} H M \rho^{-30} / (1 - \rho^{-2})`, with
:math:`M` its largest absolute value on the ellipse whose foci are the piece's ends and whose
half axes are :math:`H (\rho \pm \rho^{-1}) / 2` (Trefethen, 2013, *Approximation Theory
and Approximation Practice*, theorem 19.3). There, with :math:`w = \alpha + i \beta` and
:math:`|\beta| \le \beta_0 < \pi / 2`, the absolute value is at most
:math:`\exp(a \alpha - x e^{\alpha} \cos \beta_0 + x)`, a concave exponent whose highest
point is known, and :math:`\cos \beta_0 \ge 1 - \beta_0^2 / 2`, where :math:`\beta_0 \le 1.11`. Beyond :math:`W` the exponent is concave and falls faster than its
tangent at :math:`W`, which gives the rest.

*The rounding of the rule.* The 128 terms are above 0. Adding them, their weights and the exponentials make a
relative error under :math:`250 u`; :math:`320 u` are allowed. The exponent :math:`a w - x (e^w - 1)` is off by
that of its two parts, and by that of :math:`w`, which moves it by :math:`w |a - x e^w|` times the relative error. A
place on the line is a whole number plus or less a stored one, off by at most :math:`u (y + 1/2)` at
:math:`y`, in half lengths from 0. With the products after it that is under :math:`16 u` of :math:`w`, which is allowed for, but
at the first place, :math:`y = 0.0106`. There it is under :math:`52 u`, but :math:`w |a - x e^w| \le 0.04`, so that what is
missing is below :math:`2 u`, and is in the :math:`320 u`. In the exponent of :math:`M`, :math:`x` is
first taken off against :math:`x e^\alpha`, as :math:`x (e^\alpha - 1)`, and the rounding of what is left is added to
it.

*A sum that overflows* says of itself only that it is not below 0: its range is :math:`[0, \infty]`. That comes up for a shape next to
0, where the slopes are like :math:`1/a` and :math:`1/a^2`.

*Where* :math:`x` *and* :math:`1 - x` *are two rounded numbers*, the ends of the range of each are taken so that the
error goes outwards at each corner: the probability is a power of both times a series, or 1 less such a product, and the
corner takes the end that makes it smaller, or larger. :math:`\blacksquare`

A box
-----

**Theorem 1.** *Let* :math:`X \subset R` *be a box. The code works out a range*
:math:`[\,\cdot\,, U(X)]` *that holds* :math:`L(x)` *for every* :math:`x` *in*
:math:`X`; *ranges* :math:`D_i(X)` *that hold* :math:`\partial_i L(x)`, *and ranges*
:math:`H_{ij}(X)` *that hold* :math:`\partial_i \partial_j L(x)`, *for every* :math:`x`
*in* :math:`X` *at which they exist.*

*Proof.* By induction over the formula. A parameter :math:`x_i` lies in its side of the
box; its slope is 1 in itself and 0 in the others. A constant is its double. Let the
statement hold for the parts :math:`f` and :math:`g`. The ends of the range of a sum are
the sums of the ends. A product :math:`f g` lies between the smallest and the largest of
the four products of ends, as it is linear in each factor. Each end is moved outwards by
Lemma 1, or Lemma 2 for a sum over rows. For functions there is Lemma 3. The
derivatives of sums, products and functions of parts are

.. math::

    (f + g)_i = f_i + g_i , \quad (f g)_i = f_i g + f g_i , \quad
    (f g)_{ij} = f_{ij} g + f_i g_j + f_j g_i + f g_{ij} ,

.. math::

    \phi(f)_i = \phi'(f) f_i , \quad
    \phi(f)_{ij} = \phi'(f) f_{ij} + \phi''(f) f_i f_j ,

sums and products of things in known ranges. *A part that is infinite* on a whole piece (:math:`\log t` for :math:`t < 0`)
has no slope there, and still a function of it can have one: :math:`e^{\log t}` is 0 on it, with slope 0. Then the
function has a finite limit at that infinity. A function with a finite limit at infinity has slopes as close to 0 as one likes, far out, or
it would run off; the same holds for its second derivative. So the closed ranges of :math:`\phi'` and :math:`\phi''` hold 0, and so do
the products, as 0 times anything is 0. An end at :math:`\pm \infty` stands for
numbers as large as one likes; 0 times it is 0; and where an end cannot be known it is
set to infinity. :math:`\blacksquare`

The next lemma says how far the ranges of the slopes tell how :math:`L` moves. It has to
be careful, as :math:`L` need not be smooth: :math:`\log x` ends at 0,
:math:`\sqrt{x}` has no slope there, and a formula can jump.

Four operations can jump while the value of what is made of them stays bounded: :math:`1 / f` where
:math:`f` is 0; :math:`f^g` where both are 0; :math:`f g` where one is 0 and the other
infinite; and :math:`f + g` where one is :math:`\infty` and the other :math:`-\infty`. A function of the list, other than the
logs that are :math:`-\infty` outside their domains, can also jump at the end of its domain. *Where the ranges over a box allow one of the first three, or reach outside a
domain, or where the base of a power can be 0 and its exponent 0 or below, or one of the two as large as one likes, the code sets the ranges of the slopes of the result, in every parameter that it depends on, to*
:math:`[-\infty, \infty]`, *and those of its second derivatives.* For the fourth it does nothing. An example is

.. math::

    \frac{1}{1 + e^{-(\log y - \log x)}} = \frac{y}{x + y} ,

which at :math:`y = 0` is 0 for :math:`x > 0`, and by the conventions 1 at :math:`x = 0`. Lemma 5(b) shows that such a jump goes
the way that the slopes say.

**Lemma 5.** *Let* :math:`U(X) < \infty`.

(a) *If* :math:`D_i(X)` *is bounded for every* :math:`i` *in which* :math:`X` *has a width,
then on* :math:`X` :math:`L` *is continuous, or* :math:`-\infty` *throughout. In the first case it has at each
point of* :math:`X` *a slope in every such* :math:`i`, *on both sides if* :math:`R` *reaches to both, which lies in*
:math:`D_i(X)`.

(b) *If the lower end of* :math:`D_i(X)` *is* :math:`\delta > 0`, *and* :math:`x` *and*
:math:`x'` *are points of* :math:`X` *that differ in* :math:`x_i < x_i'` *alone, with*
:math:`L(x) > -\infty`, *then* :math:`L(x') \ge L(x) + \delta (x_i' - x_i)`. *If its upper end
is* :math:`-\delta < 0`, *the same with* :math:`x_i > x_i'` *and* :math:`|x_i' - x_i|`.

*Proof.* (a) If the slopes are bounded, each part is infinite throughout :math:`X` or nowhere in it, as shown now, so that
the fourth jump does not come up. Follow the formula upwards from the parameters. A function of the list has a
bounded range of slopes over a range of arguments only if that range is inside its
domain, away from each end at which it runs off (:math:`\log` and :math:`\log(1 +
\cdot)` at 0, :math:`\log(1 - e^{-t})` and :math:`\log \Gamma` at 0,
:math:`1/t` at 0, the incomplete functions at the ends of their arguments), or, for a
power, if its base reaches 0 with a power that is 1 or more. If a part has an
unbounded slope in a parameter, so has everything made of it: a range that holds
infinity, times one that holds a number other than 0, plus any range, is unbounded. (A
range that is exactly :math:`[0, 0]` says that the slope is 0 throughout: rounding widens every
other, and the code widens one that is left where two cancel, as in :math:`x - x`. The part is then constant in that parameter, whatever is made of it.) So no part of the formula
that depends on these parameters is at such an end or at a jump, anywhere in
:math:`X`, nor, as this is a matter of open conditions on the arguments, next to it.
There every operation is continuous and differentiable, and the chain rule holds. The
one exception, a power :math:`f^g` with :math:`f = 0` and :math:`g \ge 1` at a point, is
continuous there too. Along a line on which :math:`f` grows from 0 at the rate
:math:`k \ge 0`, :math:`f^g` divided by the way gone tends to :math:`k` if :math:`g = 1` and
to 0 if :math:`g > 1`, which is what the formula for its slope says with :math:`0^0 = 1`;
and with :math:`-|f|^g` for :math:`f < 0` the same holds on the other side of 0. If :math:`L` is :math:`-\infty` at a
point of :math:`X`, some part is; with bounded slopes this part does not depend on these
parameters, and is so throughout.

*An overlap of two ranges* can be bounded though neither is: :math:`e^{\log x}` and :math:`x + e^{\log(-x)}` are both
:math:`\max(x, 0)`, their slopes over :math:`[-1, 1]` come out as :math:`[0, \infty]` and :math:`[-\infty, 1]`, and there is
no slope at 0. So the code gives the overlap of two ranges of a derivative as bounded only where both are, and else as
:math:`[-\infty, \infty]`. Where one way has bounded ranges for all its derivatives and the other has not, the first way alone is a formula for the part, and
its derivatives are taken as they are.

(b) Take two points of :math:`X` that differ in :math:`x_i` alone, by :math:`\Delta > 0`, and for each part
:math:`f` of the formula its values :math:`f_1` and :math:`f_2` at the lower and the upper of the two.

*Claim.* *Either* :math:`f_1` *and* :math:`f_2` *are the same infinity, or*
:math:`(f_2 - f_1) / \Delta` *is in the range of slopes of* :math:`f` *in* :math:`x_i`, *an infinite quotient
included.*

For :math:`L` itself this is (b). Its range of slopes begins at :math:`\delta > 0`, :math:`L` is not :math:`\infty` on
:math:`X`, and :math:`L(x) > -\infty`; so :math:`L(x') - L(x) \ge \delta \Delta`. The other half is its mirror
image.

The claim holds for a parameter and a constant. Suppose that it does for the parts that go into an operation.

*Finite values.* For a sum the quotients add. For a product,

.. math::

    f_2 g_2 - f_1 g_1 = (f_2 - f_1) \, g_2 + f_1 \, (g_2 - g_1) ,

which over :math:`\Delta` is a slope of :math:`f` times a value of :math:`g`, plus the same with the two exchanged: that
is what the range is made of. For a function :math:`\phi` that is continuous between :math:`f_1` and :math:`f_2`, and
differentiable inside, the mean value theorem gives :math:`\phi(f_2) - \phi(f_1) = \phi'(\xi)(f_2 - f_1)`, with
:math:`\xi` in the range of :math:`f`. If :math:`\phi` runs to infinity at one of the two, an end of its domain,
:math:`\phi'` has no bound on that side, and the infinite quotient is in the range. A power is done in two steps, first
one argument and then the other. For the log of a sum of exponentials the mean value theorem along the straight line
from one set of rows to the other gives :math:`\sum_r p_r (z_{r,2} - z_{r,1})`, with :math:`p` at a point of the line. The logs that
are :math:`-\infty` outside their domain have the same infinity at two points outside; and at one inside and
one outside an infinite quotient, of the sign of :math:`f_2 - f_1`, which is in the range, as
:math:`\phi'` goes up to :math:`\infty` there. In every other case in which the range of :math:`f` reaches outside the domain, the slopes'
range is everything.

*Infinite values.* If :math:`f_1` or :math:`f_2` is infinite, there are finite numbers that tend to them, within the range of :math:`f`, whose
quotients are in the range of slopes. (If both are the same infinity, take :math:`\pm N` and :math:`\pm N + q \Delta` with a
number :math:`q` of the range. If not, the quotient :math:`\pm \infty` is in the range, so that it holds all large numbers of that
sign, and :math:`\pm N` does in the place of each infinite one.) For these the claim for the operation has been
shown, and the range is closed. So it holds in the limit wherever the operation is continuous. (:math:`\phi` at an infinite argument is its
limit.) Where it is not, it is one of the four. For the first three the range of slopes is everything, or the part that jumps
does not depend on :math:`x_i`.

If the range of :math:`f` is a single infinity (:math:`-\log y` at :math:`y = 0`), no finite numbers are in it, and
:math:`f_1 = f_2`. A function of it has the same limit at both points. If that is finite the quotient is 0, which is in the range of the
result, as that of :math:`\phi'` holds 0 (proof of Theorem 1). A product with it has the same infinity at both, unless the third jump is
allowed. For a sum the range is not used, and the numbers serve as before.

*The fourth.* At one of the two points let :math:`f = \infty` and :math:`g = -\infty`, so that :math:`f + g` is
:math:`\infty`. Let the numbers for :math:`f` go to their limits first, and then those for :math:`g`. At that point the sum tends to
:math:`\infty`, as it should. At the other it tends to :math:`f + g` too, unless :math:`f = -\infty` and :math:`g = \infty`
there. In that case the quotient of :math:`f` is one infinity and that of :math:`g` the other. Both are in the ranges, and
the range of the sum is everything. :math:`\blacksquare`

**Theorem 2.** *Let* :math:`X` *have centre* :math:`c` *and half widths* :math:`r_i`. *Each of
these is a ceiling for* :math:`L` *on* :math:`X`:

1. :math:`U(X)`;
2. :math:`L(c) + \sum_i r_i \max |D_i(X)|`;
3. *for any* :math:`p` *in* :math:`X`, *with* :math:`X` *reaching from* :math:`p_i - s_i` *to*
   :math:`p_i + t_i`, *and any* :math:`m \ge 0` *such that*
   :math:`\sum_{ij} v_i r_i M_{ij} r_j v_j \le m |v|^2` *for all* :math:`v` *and every matrix*
   :math:`M` *with its entries in* :math:`H(X)`:

   .. math::

       L(p) + \sum_i \max \left\{ t_i \, \partial_i L(p) + \frac{m t_i^2}{2 r_i^2} , \;
       - s_i \, \partial_i L(p) + \frac{m s_i^2}{2 r_i^2} \right\} .

*Proof.* The first is Theorem 1. The others say something only where the ranges in them are
bounded: the second where those of the slopes are, the third where those of the second derivatives are too. Then :math:`L` is
continuous on :math:`X`, with slopes, and for the third with slopes of these, that lie in the ranges (Lemma 5a). For the second ceiling go
from :math:`c` to a point of :math:`X` in a straight line, and use the mean value theorem. For the
third do the same to second order: with :math:`h = x - p`,

.. math::

    L(x) \le L(p) + \sum_i h_i \, \partial_i L(p) + \frac{m}{2} \sum_i
    \frac{h_i^2}{r_i^2} .

The right side is a sum of convex functions of one :math:`h_i` each. Each is highest at an end,
:math:`h_i = -s_i` or :math:`t_i`. :math:`\blacksquare`

The slopes' ranges are also cut to :math:`\partial_i L(c) \pm \sum_j r_j \max |H_{ij}(X)|` where they and those of the second
derivatives are bounded, by the same mean value theorem; where that is done, "bounded slopes" on this page may be read of the
ranges after the cut.

*How* :math:`m` *is found.* For any invertible :math:`V`, put :math:`v = V w` and let
:math:`T` be the range of :math:`V^{\mathsf T} (r M r) V`. Then
:math:`v^{\mathsf T} (r M r) v = w^{\mathsf T} T w \le \tau |w|^2`, with :math:`\tau` the
largest over the rows of the diagonal entry plus the absolute values of the others, as
:math:`2 |w_i w_j| \le w_i^2 + w_j^2`. If :math:`d` times the largest entry of :math:`V^{\mathsf T} V - 1` is at most
:math:`10^{-12}`, which is checked with the rounding of the product, so is its norm, and :math:`|w|^2` is :math:`|v|^2` to within
:math:`10^{-11}` of it, for any number of parameters.
:math:`V` is what a routine for eigenvectors gives. It need not be right: the bound holds for
any :math:`V`, and a poor one only makes it larger. Where :math:`\tau \le 0`, :math:`m = 0`,
:math:`L` is concave on :math:`X`, and the ceiling is its tangent plane.

*Rounding.* :math:`\partial_i L(p)` and :math:`L(p)` are ranges, by Theorem 1 for the box that is
the one point :math:`p`, and their worst ends are taken. Each of the few dozen operations
after that has a relative error of at most :math:`u`; the result is raised by
:math:`256 u` times the sum of the sizes of what was added.

The peak
--------

Let :math:`\hat\theta` be the fit, and :math:`B` a box round it, inside the parameter space. Some
of the parameters may be *held* at an end of the parameter space, where a fit can lie (a variance
of 0). The others are *free*, and :math:`\hat\theta` is inside :math:`B` in them.

**Theorem 3.** *Let* :math:`S` *be an invertible matrix in the free parameters. Suppose that*
:math:`-\infty < L(\hat\theta)` *and* :math:`U(B) < \infty`, *and that, by the ranges over* :math:`B`,

- *for each held parameter* :math:`L` *falls away from the end it is held at: its*
  :math:`D_i(B)` *is below 0 if that is the lower end, and above 0 if the upper;*
- *for every matrix* :math:`M` *in the range of the second derivatives in the free
  parameters,* :math:`\| S^{\mathsf T} M S + 1 \| \le e < 1`.

*Let* :math:`\gamma` *be at least the length of* :math:`S^{\mathsf T}` *times the slope of*
:math:`L` *at* :math:`\hat\theta` *in the free parameters. Then*

(a) :math:`L(x) \le L(\hat\theta) + \gamma^2 / [2 (1 - e)]` *for every* :math:`x` *in* :math:`B`;

(b) *there is exactly one point of* :math:`B` *at which* :math:`L` *is highest over* :math:`B`;

(c) *if* :math:`B` *holds every* :math:`\hat\theta + S u` *(u in the free parameters) with*
:math:`|u| \le \varrho = 2 \gamma / (1 - e)`, *and is wider than that in them, that point is one
of these. It is a local maximum of* :math:`L` *over the parameter space, and the only one in*
:math:`B`.

*Proof.* Take a point of :math:`B` and move its held parameters to their ends. By Lemma 5(b) :math:`L`
does not fall, and rises if anything was moved. So it is enough to look at the face
:math:`B_0` of :math:`B` on which the held parameters are at their ends. There write
:math:`x = \hat\theta + S u`. The second derivatives in :math:`u` are :math:`S^{\mathsf T} M S`,
and for a direction :math:`v` of length 1,
:math:`v^{\mathsf T} S^{\mathsf T} M S v \le -1 + e`. So

.. math::

    L(\hat\theta + S u) \le L(\hat\theta) + \gamma |u| - \frac{1 - e}{2} |u|^2 .

The right side is highest at :math:`|u| = \gamma / (1 - e)`, which is (a). On the convex set
:math:`B_0` :math:`L` is continuous and strictly concave. So it is highest at one point of it, and
has no other local maximum there: (b). For :math:`|u| > \varrho` the right side is below
:math:`L(\hat\theta)`. So the highest point has :math:`|u| \le \varrho`, and is inside
:math:`B` in the free parameters. In the held ones :math:`B` reaches from the end some way into the
parameter space. So all points of the parameter space next to it are in :math:`B`, and it is a
local maximum. Another one in :math:`B` would be on :math:`B_0`, by the first step, and there is no
other there. :math:`\blacksquare`

:math:`S` is taken as a root of the inverse of the information at the fit, so that
:math:`S^{\mathsf T} M S` is close to :math:`-1`; it need not be right, only the two conditions
have to hold. The code works out the second derivatives in :math:`u` itself, by Theorem 1 with
the slopes :math:`S` for the parameters, over ranges that hold all of :math:`B`. The norm is
bounded by the root of the sum of the squares of the entries. If :math:`B` is first cut into parts,
the ranges are joined over the parts. The code reports :math:`\gamma^2 / [2 (1 - e)]` as the
peak's ``gap`` and, for each parameter, the most that it changes over the :math:`u` in (c) as
``within``.

The region
----------

**The division.** Let :math:`B` be a box as in Theorem 3, or empty, and let :math:`T` be a number with
:math:`L \le T` on :math:`B`. The code covers the part of :math:`R` that is not in :math:`B` with at
most :math:`2 d` closed boxes: it cuts :math:`R` at the two ends of :math:`B` in the first parameter,
keeps the two outer pieces, and goes on with the middle one and the next parameter. What is
left in the middle at the end is in :math:`B`. Then, for each box :math:`X` in turn, one of four
things is done.

1. *Closed by a ceiling:* Theorem 2 gives a ceiling :math:`C(X) \le K`.
2. *Closed by a slope:* :math:`U(X) < \infty`, all slopes in the parameters in which :math:`X` has
   a width are bounded, and for some such :math:`i` :math:`D_i(X)` is above 0 and the upper end of
   :math:`X` in :math:`x_i` is not that of :math:`R`; or :math:`D_i(X)` is below 0 and the lower
   end of :math:`X` is not that of :math:`R`. *This is used only if* :math:`T \le K`.
3. *Cut to a face:* :math:`U(X) < \infty`, :math:`D_i(X)` is above 0 and the upper end of :math:`X`
   *is* that of :math:`R`: :math:`X` is replaced by its face there. The same downwards.
4. *Halved*, across one parameter, into two closed boxes that share the cut.

**Theorem 4.** *If the division ends with every box closed, and* :math:`C` *is the largest of the
ceilings in 1, then* :math:`L(x) \le \max(C, T)` *for every* :math:`x` *in* :math:`R`. *Outside*
:math:`B`, :math:`L(x) \le K`.

*Proof.* The division is a finite tree. Take any :math:`x` in :math:`R` that is not in :math:`B`. It is
in one of the first boxes. Go down the tree with it. At a halving go to a half that holds it (one of
them does, the ends included, as the halves are closed). At a cut to a face, replace it by the
point of the face straight ahead; by Lemma 5(b) :math:`L` is no lower there. So one arrives at a closed
box :math:`Y` and a point :math:`x'` of it with :math:`L(x') \ge L(x)`.

Let :math:`\sigma` be the smallest number that :math:`L` nowhere exceeds on :math:`R`, or
:math:`\infty`. Choose points :math:`x_n` of :math:`R` with :math:`L(x_n) \to \sigma`. If infinitely
many are in :math:`B`, then :math:`\sigma \le T`. If not, move each to its :math:`x_n'` as above. There
are finitely many boxes, so infinitely many of the :math:`x_n'` are in one closed box :math:`Y`.

*If* :math:`Y` *was closed by a ceiling,* :math:`\sigma \le C(Y) \le C`.

*If it was closed by a slope there is a contradiction.* :math:`Y` is closed and bounded, so some of the
:math:`x_n'` tend to a point :math:`z` of it. :math:`U(Y)` is finite, so :math:`\sigma` is, and :math:`L < \infty` on all of :math:`R`. By Lemma
5(a) :math:`L(z) = \sigma`, with a slope at :math:`z` in the parameter :math:`x_i`, along the face that
:math:`Y` is part of if it was cut to one. The slope is in :math:`D_i(Y)`: above 0, say. The upper end of
:math:`Y` in :math:`x_i` is not that of :math:`R`, so from :math:`z` one can go up in :math:`x_i` and
stay in :math:`R`. A little way on :math:`L` is above :math:`\sigma`. It is not.

So :math:`\sigma \le \max(C, T)`. If :math:`T \le K` that is at most :math:`K`. If :math:`T > K`, no box was
closed by a slope, and every :math:`x` outside :math:`B` has
:math:`L(x) \le L(x') \le C \le K`. :math:`\blacksquare`

*What was not used.* :math:`L` was not assumed to be continuous on :math:`R`, nor to reach
:math:`\sigma`. That the likelihood does not jump is needed only in a box that is closed by its
slope, and there Lemma 5 has proven it.

*The boxes in the computer* have doubles for their ends, and those are taken as exact. A box is
halved at a double, which is the upper end of one half and the lower end of the other, so that
nothing is lost between them.

*That the division ends* is not claimed. It is given a number of boxes, and where they do not suffice
the answer is "unfinished".

What the answers state
----------------------

Let :math:`\Theta` be the parameter space, :math:`R \subset \Theta` the region, and
:math:`\hat\theta` the fit, in :math:`R`. Let :math:`\Omega` be the number that the author of the
model's proof gives as ``outside``. The hypothesis on it:

.. math::
    :label: outside

    L(\theta) \le \Omega \quad \text{for every } \theta \text{ in } \Theta
    \text{ that is not in } R .

(:math:`\Omega = -\infty` if there are none.) Let :math:`\underline{L}` be the lower end of the range of
:math:`L(\hat\theta)`, :math:`\varepsilon` the figure asked for (:math:`10^{-6}`), :math:`B` and
:math:`T` the peak's box and the ceiling on it (Theorem 3a), and :math:`C` as in Theorem 4 for
:math:`K = \underline{L} + \varepsilon`.

**Theorem 5.** *Suppose* :eq:`outside`.

(a) *If the answer is* ``"proven"``, *then*
:math:`L(\theta) \le L(\hat\theta) + g` *for every* :math:`\theta` *in* :math:`\Theta`, *with*
:math:`g \le \varepsilon` *the reported* ``gap``.

(b) *If it is* ``"higher"``, *then* :math:`L > L(\hat\theta) + \varepsilon` *at the reported point. This does
not need* :eq:`outside`.

(c) *If* ``only_one`` *is true, there is exactly one point of* :math:`\Theta` *at which* :math:`L` *is highest, and it is
within the peak's* ``within`` *of* :math:`\hat\theta`.

(d) *If* ``exists`` *is true, there is a point of* :math:`\Theta` *at which* :math:`L` *is highest, provided that, where the
author gave* ``continuous=True``, :math:`L` *is continuous on* :math:`R` *as a function with values in*
:math:`[-\infty, \infty)`.

``"unfinished"`` *states nothing.*

*Proof.* (a) The answer is given only if the division ended, :math:`\Omega \le K`, and
:math:`g = \max(\Omega - \underline{L}, \; C - \underline{L}, \; \gamma^2 / [2 (1 - e)], \; 0)`, rounded up, is at
most :math:`\varepsilon`. In :math:`B` use Theorem 3(a). Outside :math:`R` use :eq:`outside`, and
:math:`\underline{L} \le L(\hat\theta)`. In the rest of :math:`R`, Theorem 4 gives
:math:`L \le \max(C, T)`; and :math:`T` is :math:`L(\hat\theta) + \gamma^2 / [2 (1 - e)]` but for the width of the
range of :math:`L(\hat\theta)`. That width does not come in: run the proof of Theorem 4 with the exact highest
value of :math:`L` on :math:`B` for :math:`T`.

(b) The lower end of the range of :math:`L` at the point, a box of one point, is more than
:math:`\varepsilon` above the upper end of that at :math:`\hat\theta`.

(c) It is said only if there is a peak's box with (c) of Theorem 3, and :math:`\Omega` and :math:`C` are below
:math:`\underline{L}`. Let :math:`\theta^*` be the highest point of :math:`L` on :math:`B`; then
:math:`L(\theta^*) \ge L(\hat\theta) \ge \underline{L}`. By :eq:`outside` and Theorem 4 nothing in :math:`\Theta` is higher
than :math:`\theta^*`. Let :math:`x` be another point as high. It is not outside :math:`R`, as
:math:`\Omega < \underline{L}`, and not in :math:`B`, by Theorem 3(b). So it goes down the tree to an :math:`x'` in a closed
box :math:`Y`, and :math:`L(x') = L(x)`, as nothing is higher. If :math:`Y` was closed by a ceiling,
:math:`L(x') \le C < \underline{L}`, which is false. If it was closed by a slope, :math:`L` is higher close to
:math:`x'`, as in the proof of Theorem 4, which is false.

(d) It is said only if :math:`\Omega \le \underline{L}`, and either there is a peak's box and :math:`C < \underline{L}`, or the author
gave ``continuous=True``. In the first case :math:`L` has a highest point on :math:`B`, by Theorem 3(b), and nothing is
higher than it, as in (c). In the second, a continuous function on the closed and bounded :math:`R` has a
highest point, with a value of at least :math:`L(\hat\theta) \ge \underline{L} \ge \Omega`. :math:`\blacksquare`

What the author of a model's proof has to see to, as the code cannot, is listed in the next section. Two
of the points are hypotheses above. One is
:eq:`outside`, for the formula that is searched, constants and weights included. The other is that
:math:`R \subset \Theta`, its ends included. The peak's box :math:`B` is in :math:`\Theta` if the ends of :math:`\Theta`
were given; (c) and (d) need that. If an end of :math:`R` is not a value of the model (a rate of 0),
(a) still holds with that end added to :math:`\Theta`, but the highest point in (c) and (d) may be on it, and the model
then has no best answer.

**Theorem 6.** *If* ``local_maximum`` *returns a peak, there is a local maximum of* :math:`L` *over the parameter
space in which each parameter differs from the fit by at most its* ``within``, *and no other in the peak's
box; and nowhere in that box is* :math:`L` *more than* ``gap`` *above the fit. The hypotheses are those of Theorem 3,
which the code checks, and that the ends of the parameter space were given wherever they come within the box.*

*Proof.* Theorem 3. The code returns a peak only if (c) of it applies. :math:`\blacksquare`

It says nothing of the rest of the parameter space, where :math:`L` may be higher, or have no ceiling. That is
what makes it the statement to use for a likelihood that is known to have none (mixtures, offsets).

What a model's author has to prove
----------------------------------

The theorems are about a formula, a region and the number :math:`\Omega`. That these belong to the model is proven on the
model's own page, and no code can check it.

.. admonition:: What a model's author has to prove

   *For every use of Theorem 5*

   1. *The formula.* At every point of the region it is the model's log-likelihood, up to one constant that depends on no
      parameter. If the parameter space is covered by several charts, this holds in each, with the *same* constant.
   2. *The ceiling outside.* :eq:`outside`: :math:`L(\theta) \le \Omega` for the same formula, its constants and weights
      included, at every point of the parameter space outside the region (or outside all charts). The argument names every way of
      leaving the region: each parameter past each of its ends, alone and together with the others.
      :math:`\Omega` is rounded up. :math:`\Omega = -\infty` is for a region that is the whole parameter space.
      *It is a proven ceiling*: from a formula, from a concave search with its gap, or from boxes over the edge. The best that a
      search or a grid found on an edge is a floor, and proves nothing here. The same holds for "there is a best answer, as some
      member of the model is at least as good as each edge": it needs a ceiling for the edge.
   3. *The region.* It lies in the parameter space, its ends included. If an end is not a value of the model, only (a) and
      (b) may be used, and not ``exists`` or ``only_one``, unless it is shown that the highest point is not on that end.
   4. *The data.* The doubles are the numbers meant. A change of units is worked out with ranges, or is by a power of 2.
   5. *The code of the formula.* It is made only of the functions of Lemma 3. The range of a parameter is not used as if it were a
      constant, as its derivative would be lost. A function of the author's own needs its own proof: its value and both
      derivatives are in the ranges it gives, for the whole box, and these have no bound where it jumps or its domain ends.

   *Only for* ``exists`` *with* ``continuous=True``

   6. :math:`L` is continuous on the region, with values in :math:`[-\infty, \infty)`. The places to look at are :math:`1/x` at
      0, :math:`x^p` where both are 0, a product of 0 and :math:`\infty`, and :math:`\infty - \infty`, as in
      :math:`\log x - \log y` where both are 0.

   *For* ``exists``, ``only_one``, *a local maximum (Theorem 6), and a fit on an edge*

   7. The ends of the parameter space are given as ``lower`` and ``upper``.

   *Only for the number of peaks (Theorem 7)*

   8. Outside the region, but inside the parameter space, the slope is nowhere zero, and there is no peak at which :math:`L` has no
      slope. Peaks on an edge of the parameter space are looked at by themselves.
   9. For the check of Theorem 8, :math:`L` falls away through every face of the region.

There is nothing to prove about how the fit was found, nor about the number of peaks, for Theorem 5.

How many peaks
--------------

This is for one data set, and answers another question than Theorem 5: not whether the fit is the highest point,
but how many peaks there are at all. It is done by ``surpyval/utils/_peak_count.py``, and no fit uses it. Call a point
at which :math:`L` is finite and every slope exists and is 0 a *level point*. A peak inside the parameter space, at
which :math:`L` has slopes, is one.

Let :math:`R` be a box as before, now with a width in every parameter. It is cut into boxes, and a box :math:`X` with
centre :math:`c` is dealt with in one of these ways.

1. *No level point.* :math:`U(X) < \infty`, all :math:`D_i(X)` are bounded, and one of them does not hold 0.
2. *A Newton step.* All ranges over :math:`X` are bounded. Take any invertible matrix :math:`Y`, and let
   :math:`N(X)` be the box with

   .. math::

       N(X)_i \supseteq c_i - (Y \nabla L(c))_i + \sum_j (1 - Y M)_{ij} (x_j - c_j)
       \quad \text{for all } x \in X \text{ and all } M \in H(X) .

   If :math:`N(X)` does not meet :math:`X`, there is no level point in it. Otherwise :math:`X` may be cut to
   :math:`X \cap N(X)`.
3. *At most one.* With the half widths :math:`r_j` of :math:`X`, :math:`\sum_j |(1 - Y M)_{ij}| \, r_j < r_i` for every
   :math:`i` and every :math:`M \in H(X)`. If then :math:`N(X)` is inside :math:`X`, away from its faces, there is exactly one.
4. *Halved.*

**Theorem 7.** *Each of the statements in 1 to 3 is true. Suppose that the division ends, every box being closed because it
has no level point, or because it lies in a box* :math:`W` *that has exactly one, whose place has been found to be inside*
:math:`R` *or outside. Then the level points of* :math:`L` *in* :math:`R` *are those found, one for each different one. If
moreover the slope of* :math:`L` *is nowhere zero in the parameter space outside* :math:`R`, *and* :math:`L` *has slopes at each of
its peaks there, the number of peaks inside the parameter space is the number of level points at which every eigenvalue of the
second derivative is below 0.*

*Proof.* 1. By Lemma 5(a) all slopes exist on :math:`X` and lie in their ranges.

2. Let :math:`x \in X` be a level point. The second derivatives are bounded on :math:`X`, so the slopes are continuous on the segment
from :math:`c` to :math:`x`, with derivatives in :math:`H(X)`, and

.. math::

    \nabla L(x) - \nabla L(c) = M (x - c) , \qquad M = \int_0^1 \nabla^2 L(c + s (x - c)) \, ds .

:math:`M` is in :math:`H(X)`, as an average of matrices whose entries are in given ranges has its entries in them. With
:math:`\nabla L(x) = 0`, :math:`x = c - Y \nabla L(c) + (1 - Y M)(x - c)`, which is in :math:`N(X)`.

3. In the norm :math:`\max_i |v_i| / r_i`, :math:`1 - Y M` makes every vector shorter. So :math:`Y M v = 0` only for
:math:`v = 0`, and :math:`M` can be inverted. Two level points :math:`x` and :math:`x'` of :math:`X` would have
:math:`M (x - x') = 0` for some :math:`M \in H(X)`: they are the same. The map
:math:`x \mapsto x - Y \nabla L(x)` is continuous, and by the calculation in 2 it takes :math:`X` into :math:`N(X)`. If that is in
:math:`X`, the map has a fixed point by Brouwer's theorem, and there :math:`Y \nabla L(x) = 0`. As :math:`Y` can be inverted
(:math:`Y M` can), it is a level point.

A point at which :math:`L` has no slope is in no closed box, as all slopes there are bounded. So if the division ends,
there is none in :math:`R`.

*The count.* No point of :math:`R` is lost in halving or in cutting to :math:`N(X)`, but for points that are not level. So each level
point of :math:`R` is in a closed box, and is one that was found. Two that were found are different points: their places are boxes
that do not meet. Where the code cannot tell two apart, or a point from the edge of :math:`R`, it gives no count.

*The peaks.* At a peak with slopes they are 0, so it is a level point, and in :math:`R`. There :math:`M = \nabla^2 L` can be inverted.
By Taylor's theorem it is a peak if all eigenvalues are below 0, and not if one is above. :math:`\blacksquare`

*The signs of the eigenvalues* are read from the range :math:`H` over the small box in which the point was found. If in
:math:`T = V^{\mathsf T} M V` each entry of the diagonal is larger in absolute value than the others of its row together, for all
:math:`M` in the range, :math:`T` can be inverted, and so can :math:`V`. Shrink the others to 0. On the way no eigenvalue passes 0. So
:math:`T` has as many above 0 as its diagonal has, and :math:`M` has as many as :math:`T` (Sylvester's law of inertia).

**Theorem 8.** *Suppose that* :math:`L` *is twice continuously differentiable on* :math:`R`, *and falls away through every face: its slope in*
:math:`x_i` *is above 0 on the whole face* :math:`x_i = a_i`, *and below 0 on* :math:`x_i = b_i`, *for each* :math:`i`. *If its second
derivative can be inverted at each level point, there are finitely many, and*

.. math::

    \sum_{\text{level points}} (-1)^{k} = 1 ,

*where* :math:`k` *is the number of eigenvalues of* :math:`\nabla^2 L` *above 0. With one parameter, peaks less pits are 1. With two,*

.. math::

    \text{peaks} + \text{pits} - \text{saddles} = 1 .

*Proof.* Level points are isolated, as :math:`\nabla^2 L` can be inverted there, and none is on the edge of :math:`R`. In a closed and
bounded set there are then finitely many. For :math:`0 \le s \le 1` let :math:`F_s(x) = -(1 - s) \nabla L(x) + s (x - c)`, with
:math:`c` the centre of :math:`R`. On the face :math:`x_i = b_i` the :math:`i`-th entries of :math:`-\nabla L` and of :math:`x - c` are both
above 0, and on :math:`x_i = a_i` both are below. So :math:`F_s` is not 0 on the edge of :math:`R` for any :math:`s`, and the degree of
Brouwer is the same for :math:`F_0` as for :math:`F_1`. That of :math:`F_1 = x - c` is 1. That of :math:`F_0 = - \nabla L` is the sum over its
zeros of the sign of the determinant of :math:`-\nabla^2 L`, which is :math:`(-1)^k`: each eigenvalue of
:math:`\nabla^2 L` above 0 is one of :math:`-\nabla^2 L` below 0. :math:`\blacksquare`

*From the region to the whole parameter space.* The count is that of all peaks inside the parameter space if the author of the
model shows this one line:

.. math::

    \text{at every } \theta \text{ inside } \Theta \text{ but outside } R, \text{ some } i \text{ has } \;
    \partial L / \partial \theta_i \ne 0 .

It is enough to do it one parameter at a time: with :math:`R = \{a_i \le \theta_i \le b_i\}`, that the slope in
:math:`\theta_i` is above 0 wherever :math:`\theta_i < a_i`, and below 0 wherever :math:`\theta_i > b_i`, whatever the others are.
If that holds on the faces too, it is also the hypothesis of Theorem 8 (where a parameter space ends at a face, only that face
is to be shown).

The sum comes with the count, and costs nothing. Where the hypothesis on the faces holds and it is not 1, there is a mistake. That
it is 1 is no proof that the count is right: a peak and a saddle that were both missed would not show.

*On data that come with the package.* Each row is the count for one region, and for no more than that:

.. list-table::
   :header-rows: 1
   :widths: 30 30 10 20 10

   * - Model and data
     - Region
     - Peaks
     - Other level points
     - Boxes
   * - Weibull with an offset, bearings (23 lives)
     - :math:`\alpha` 20 to 245, :math:`\beta` 0.37 to 4.5, offset 0.018 to 55 below the first failure
     - 1
     - none
     - 8,096
   * - Kijima I, the one system of Kaminskiy and Krivtsov (12 failures)
     - :math:`q` 0.001 to 22,000, :math:`\beta` 0.06 to 4.3
     - 1, at :math:`q = 17`
     - a saddle at :math:`q = 0.099`
     - 5,066
   * - Kijima I, the six systems of Mettas and Zhao
     - :math:`q` 0.001 to 22,000, :math:`\beta` 0.086 to 5.3
     - 1, at :math:`q = 0.11`
     - a saddle at :math:`q = 0.0019`
     - 32,585
   * - Weibull with a gamma frailty, kidney infections (38 patients)
     - :math:`\theta` 0.001 to 1, :math:`\beta` 0.21 to 7.2
     - no count
     - one peak found, at :math:`\theta = 0.35`
     - 500,000, then stopped

The third parameter makes the last one long: that the fit is the highest point (Theorem 5) took 39,644 boxes for it.

The edge :math:`q = 0`, at which a repair makes a unit as good as new, is not in the Kijima regions, and on both data sets it is a
peak of its own: with the best :math:`\beta` and scale at each :math:`q` the log-likelihood falls as :math:`q` leaves 0, by 0.009
down to the saddle for Mettas and Zhao, and by 1.29 for Kaminskiy and Krivtsov. (These two are values that were worked out, and
no proof.) The peak in the table is higher than the edge, by 0.13 and 0.73. For a user this means that a search which starts close to
:math:`q = 0` may end on that edge, and miss the best answer.

*What stops it.* If the second derivative at a level point *cannot* be inverted (:math:`-x^4` at 0, or a ridge, where the data do not
determine the parameters), no box that holds the point is ever closed: its slopes hold 0, and so does the determinant. Then there is no
count, and the code says so. It cannot say that a count is impossible, only that it has none. Such points are the exception. When the data
change little by little, a peak and a saddle meet at one and vanish; just before that they are close together, and the boxes
between them small.

*What it leaves out.* A peak on an edge of the parameter space itself (a frailty variance of 0) is not a level point. Nor is a peak at
which :math:`L` has a corner; near one the slopes have no bound, or it is not in the hypotheses.

What is not proven here
-----------------------

- That numpy's four functions are within 8 units in the last place.
- That a formula is the model's log-likelihood, and the ceiling outside the region. Each model's page proves those.
- That the method ends with an answer. Where the highest value is reached at two points as high as each other, or on a
  curve, it can still say "proven", but not ``only_one``; where the fit is less than :math:`10^{-6}` better than some
  limit, or the rounding of :math:`L` is more than that, it can say neither.
- That a climb finds the best answer. In general it does not. Theorem 5 is about the fit in hand, whatever way it was
  found.
