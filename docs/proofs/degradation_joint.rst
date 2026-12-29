:orphan:

Proofs: Degradation and Joint Models
====================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1, 2, 3, 4, 5, 6 and 7; Theorems 1, 4, 5,
6, 7, 8, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24 and 25. In Lean with
limits: Theorem 2 (left out: (b): the numbers of the page's own example, which are a
computation; those of Lean are other data, on which two answers are the best); Theorem 3
(left out: the climb is in ``(log alpha, log beta)``); Theorem 9 (left out: the page's
number 21.8926, a computation: Lean says that there is such a number between 12 and 60);
Theorem 26 (left out: the text under it: convergence: the climb is in ``(a, c, b)`` with
``a + c φ = -b log α``, which is the page's ``(-b log α₁, -b log α₂, b)`` but for a
linear change); Theorem 14 (left out: the numbers of the example (1.0028 at 2.87, and
the peak at 0), which are a computation). Everything else is worked out here, and Lean
has not checked it, also where this page calls it proven. :doc:`/What Is Proven` says
what the difference is.

.. (the end of what Lean has)

This page proves, for the degradation and joint models, what
``docs/Proofs That a Fit Has a Solution.rst`` proves for a location and scale
family: when a best answer exists, how many peaks there can be, whether a climb
gets to the highest, and the ceiling that the code works out for the fit in hand.
Theorems 1 to 6 of that page are cited as *Theorem P1* to *P6*. A step that rests
on a computation is marked so, and one that is not proven says *not proven*.

What is used throughout:

**Lemma 1.** *Let* :math:`f` *be continuous on a closed set* :math:`C` *of some*
:math:`\mathbb R^d`, *and let every sequence in* :math:`C` *that leaves every bounded
set have a part along which* :math:`f \to \infty`. *Then* :math:`f` *has a least
value, and* :math:`\{f \le f(x_0)\}` *is closed and bounded for every*
:math:`x_0`. *The same holds with an open set in the place of* :math:`C`, *for
sequences that leave every closed and bounded part of it.*

*Proof.* If :math:`\{f \le f(x_0)\}` were not bounded, or came next to the edge of the
open set, a sequence in it would leave every closed and bounded part, and
:math:`f \le f(x_0)` along it, which is false. It is closed as :math:`f` is
continuous. A continuous function has a least value on it. :math:`\blacksquare`

So a proof of existence is a proof that nothing is gained by running off. Go
always to a part of the sequence on which each of finitely many numbers tends to
a limit, :math:`\pm \infty` included.

**Lemma 2.** (Zeros of sums of exponentials.) *If the* :math:`\lambda_k` *are
different and not all* :math:`c_k` *are 0,* :math:`\sum_{k=1}^{T} c_k e^{\lambda_k
x}` *has at most* :math:`T - 1` *real zeros.*

*Proof.* True for :math:`T = 1`. Divide by :math:`e^{\lambda_1 x}`, which moves no
zero, and take the derivative: a sum of :math:`T - 1` terms, or 0. If it has at most
:math:`T - 2` zeros the sum has at most :math:`T - 1`, by Rolle. If it is 0 for every
:math:`x` the sum is a constant times :math:`e^{\lambda_1 x}`, with no zero.
:math:`\blacksquare`

A smooth function on a line with :math:`k` separate peaks has a lowest point between
each two, so its slope has at least :math:`2 k - 1` zeros.

The gamma process
-----------------

The increments :math:`y_j`, :math:`j = 1, \dots, n`, over the times :math:`t_j > 0` are
independent, :math:`y_j \sim \text{Gamma}(k_j, \beta)`, with the shape :math:`k_j =
\alpha t_j e^{g \cdot s_j}` at the stress :math:`s_j \in \mathbb R^q`, and the rate
:math:`\beta`. :math:`\alpha, \beta > 0` and :math:`g \in \mathbb R^q` are free;
:math:`q = 0` is a process without stress. *The stresses span*: no
:math:`(c, d) \ne 0` has :math:`c + d \cdot s_j = 0` for every :math:`j` (a fit
without that is refused, as :math:`g` means nothing). An increment recorded as 0 is
known to be at most :math:`\delta > 0`. Write :math:`A` for the increments above 0,
of which there is one at least, and :math:`Z` for the others.

:math:`w = (\log(\alpha / \beta), g)` is a *clock*, and :math:`m_j(w) = k_j / \beta =
t_j \exp(w \cdot (1, s_j))` the increment that is expected on it. The data are
**noise-free** if some clock has :math:`m_j = y_j` for every :math:`j \in A` and
:math:`m_j \le \delta` for every :math:`j \in Z`. They have a **standstill** if some
:math:`d \in \mathbb R^{1 + q}` has :math:`d \cdot (1, s_j) = 0` for :math:`j \in A`,
:math:`\le 0` for :math:`j \in Z`, and :math:`< 0` for some :math:`j \in Z`.

**Lemma 3.** *Let* :math:`\rho(\theta) = \log \Gamma(k) - k \log k + k` *at*
:math:`k = e^\theta`. *Its slope* :math:`k (\psi(k) - \log k)` *rises from -1 to
-1/2. So* :math:`\rho` *is convex and falls, tends to infinity as* :math:`\theta \to
-\infty`, *and* :math:`\rho(\theta) \ge - \theta / 2`.

*Proof.* By Binet's formula :math:`\log k - \psi(k) = \int_0^\infty e^{-k t} u(t) dt`
with :math:`u(t) = 1 / (1 - e^{-t}) - 1 / t`. Here :math:`u' = 1 / t^2 - 1 / (4
\sinh^2(t / 2)) > 0`, as :math:`\sinh x > x`, and :math:`u` rises from 1/2 to 1. By
parts, :math:`k (\log k - \psi(k)) = 1/2 + \int_0^\infty e^{-k t} u'(t) dt`, which falls
in :math:`k`, from 1 at 0 to 1/2 at infinity. So the slope of :math:`\rho(\theta) +
\theta / 2` is below 0, and by Stirling it falls to :math:`\log \sqrt{2 \pi} > 0`. As
:math:`\theta \to -\infty` the slope is below :math:`-1/2`, so :math:`\rho \to
\infty`. :math:`\blacksquare`

**Lemma 4.** (The likelihood in three parts.) *Let* :math:`K = \sum_A k_j`,
:math:`Y = \sum_A y_j`, :math:`p_j = k_j / K`, :math:`q_j = y_j / Y` *and* :math:`r =
\beta Y / K`. *But for the constant* :math:`\sum_A \log y_j` *the negative
log-likelihood is*

.. math::

    N = K D + \sum_A \rho(\log k_j) + K (r - 1 - \log r)
    - \sum_Z \log P(k_j, \beta \delta) , \qquad
    D = \sum_A p_j \log \frac{p_j}{q_j} ,

*with* :math:`P(k, x)` *the chance that a* :math:`\text{Gamma}(k, 1)` *is at most*
:math:`x`. *Each part but the second is at least 0.* :math:`D = 0` *only where*
:math:`p = q`.

*Proof.* An increment above 0 adds :math:`\log \Gamma(k_j) - k_j \log \beta - (k_j - 1)
\log y_j + \beta y_j`. Put in :math:`\log \beta = \log r + \log(K / Y)` and collect
terms. :math:`D` is a relative entropy, and :math:`r - 1 - \log r \ge 0`.
:math:`\blacksquare`

**Lemma 5.** *If* :math:`x < k` *then* :math:`- \log P(k, x) \ge k (v - 1 - \log v)`
*with* :math:`v = x / k`.

*Proof.* For :math:`h > 0`, :math:`P(k, x) \le e^{h x} E e^{- h X} = e^{h x} (1 +
h)^{-k}`. Take :math:`1 + h = k / x`. :math:`\blacksquare`

**Theorem 1.** (Existence.) *The gamma process has a best answer if and only if the data
are not noise-free and have no standstill.*

*Proof that there is none otherwise.* Noise-free: keep the clock and let :math:`\alpha \to
\infty`. Then :math:`D = 0` and :math:`r = 1` throughout, the second part of :math:`N`
tends to :math:`-\infty` by Lemma 3 and Stirling, and for :math:`j \in Z` the mean of
the increment is at most :math:`\delta` and its variance goes to 0, so its chance of being
at most :math:`\delta` tends to 1, or to 1/2 where the mean is just :math:`\delta` (the
central limit theorem). So :math:`N \to -\infty`.

Standstill: from any point move :math:`(\log \alpha, g)` along :math:`d`. The increments
above 0 keep their :math:`k_j`, no other :math:`k_j` rises, and one falls. :math:`P(k,
x)` falls strictly in :math:`k` (a gamma with a larger shape is the sum of the one and
another). So :math:`N` falls: no point is the best.

*Proof that there is one otherwise.* :math:`N` is continuous in :math:`(\log \alpha, \log
\beta, g) \in \mathbb R^{2 + q}`. Take a sequence that leaves every bounded set. By Lemma 1
it is enough that :math:`N \to \infty` along a part of it. Go to a part on which every
:math:`\log k_j`, :math:`\log m_j`, :math:`p_j`, :math:`\log K` and :math:`\log r` tends to
a limit, finite or not.

*Case 1:* :math:`K` *stays bounded.* All :math:`k_j`, :math:`j \in A`, do.

- *1a. Some* :math:`k_j \to 0`, :math:`j \in A`. Its :math:`\rho` goes to infinity, the
  others are bounded below, and the other parts are at least 0.
- *1b. Every* :math:`k_j`, :math:`j \in A`, *tends to a number above 0, and*
  :math:`\log \beta` *is not bounded.* Then :math:`r \to 0` or :math:`\infty`, and the
  third part goes to infinity.
- *1c. The same, and* :math:`\log \beta` *is bounded.* Then the points :math:`v =
  (\log \alpha, g)` leave every bounded set. If some :math:`k_j \to \infty`, :math:`j \in
  Z`, then :math:`P(k_j, \beta \delta) \to 0`. If none does, let :math:`v / |v| \to d`,
  :math:`|d| = 1`, on a part of the sequence. The :math:`v \cdot (1, s_j)` are bounded for
  :math:`j \in A` and bounded above for :math:`j \in Z`, so :math:`d \cdot (1, s_j)` is 0
  for the first and at most 0 for the second. It is not 0 for all of them, as the
  stresses span. That is a standstill, which there is none of.

*Case 2:* :math:`K \to \infty`. By Lemma 3, and as :math:`k_j \le K`,

.. math::

    N \ge K D + K (r - 1 - \log r) - \tfrac{n_A}{2} \log K - \sum_Z \log P(k_j, \beta
    \delta) ,

:math:`n_A` the number of increments in :math:`A`. It is enough that some part is at least
:math:`c K` with a fixed :math:`c > 0` from some place on.

- *2a.* :math:`r` *does not tend to 1.* The second is.
- *2b.* :math:`p` *does not tend to* :math:`q`. :math:`D` is continuous on the closed set
  of all shares :math:`p`, as every :math:`q_j > 0`, and is 0 at :math:`q` alone. So
  :math:`D` tends to a number above 0, and the first part is.
- *2c.* :math:`r \to 1` *and* :math:`p \to q`. Then :math:`m_j = p_j Y / r \to y_j` for
  :math:`j \in A`. *Some* :math:`j \in Z` *has a limit of* :math:`m_j` *above*
  :math:`\delta`. Suppose not. Let :math:`u_j` be the larger of :math:`\log m_j` and
  :math:`\log \delta` for :math:`j \in Z`; it tends to :math:`\log \delta`. The points
  :math:`((\log m_j)_A, (u_j)_Z)` are in the set of all :math:`((\log m_j(w))_A, (\log
  m_j(w) + e_j)_Z)` with a clock :math:`w` and :math:`e_j \ge 0`. That is the image of a
  polyhedron under a linear map (and a shift), so a polyhedron, and closed. So their limit
  :math:`((\log y_j)_A, (\log \delta)_Z)` is in it: some clock has :math:`m_j = y_j` on
  :math:`A` and :math:`m_j \le \delta` on :math:`Z`. The data would be noise-free. For
  the :math:`j` that there is, :math:`v = \delta / m_j` stays below a number under 1. By
  Lemma 5 its part is at least a multiple of :math:`k_j = m_j \beta = m_j r K / Y`, so of
  :math:`K`. :math:`\blacksquare`

*In plain words.* Without stress and without increments of 0 the theorem asks for two
increments with different rates :math:`y_j / t_j`, and that is all: one unit read three
times, or two units read twice. With increments of 0, and the others all of one rate, some
increment of 0 must have lasted long enough for that rate to give more than
:math:`\delta`. A standstill needs a stress.

**Theorem 2.** (Peaks.) *(a) Without stress and without increments of 0 there is one peak
at most, and no other point with a slope of 0. (b) With one covariate there can be more
than one; the most is not known.*

*Proof.* (a) In :math:`(\kappa, r)`, :math:`\kappa = \log K`, :math:`N` is
:math:`e^\kappa D + \sum \rho(\kappa + \log p_j) + e^\kappa (r - 1 - \log r)`, with
:math:`p_j = t_j / \sum t` and :math:`D` fixed. A slope of 0 in :math:`r` needs :math:`r =
1`. The rest is strictly convex in :math:`\kappa` if :math:`D > 0`, and falls strictly
if :math:`D = 0`. So at most one point has a slope of 0.

(b) *By computation, which a reader can repeat.* Increments 0.3, 341.4, 17.6 and 0.3 over
the times 1, 10, 10 and 1, at the stresses 2, 4, 3 and 0. With the best :math:`\alpha` and
:math:`\beta` at each :math:`g` the log-likelihood is -15.70 at :math:`g = 0.043`, -16.76
at 1.565 and -12.06 at 2.902. By Theorem 1 it goes to :math:`-\infty` both ways: two peaks.
Two can be equally good: with 1338.139... in the place of 341.4 they are both at -18.483, at
-0.132 and 4.260, with -22.83 between them. :math:`\blacksquare`

Open: how many peaks there can be with increments of 0 and no stress (whether more than one
is not known), and with several covariates.

**Theorem 3.** (Convergence.) *Without stress and without increments of 0, where the rates
are not all the same, a climb as in Theorem P4 converges to the best answer from any
start.*

*Proof.* The points as good as the start are closed and bounded (Lemma 1 and the
proof of Theorem 1), and one point has a slope of 0. The proof of Theorem P4 uses no more.
:math:`\blacksquare`

With stress this is false, by Theorem 2 (b): a climb that starts next
to the lower peak stays there.

**Theorem 4.** (The fit in hand, without stress and increments of 0.) *At any*
:math:`\kappa` *let* :math:`b = - \sum \rho'(\kappa + \log p_j)` *and* :math:`x = K D /
b`. *With* :math:`r = 1` *no parameters have a log-likelihood more than* :math:`b (x - 1 -
\log x)` *above the one there.*

*Proof.* :math:`\sum \rho` lies above its tangent :math:`R - b (\kappa' - \kappa)`. So
:math:`N(\kappa') \ge e^{\kappa'} D + R - b (\kappa' - \kappa)`, whose least value over
:math:`\kappa'`, at :math:`e^{\kappa'} D = b`, is :math:`R + b - b \log(b / (K D))`.
:math:`N(\kappa) = R + K D`. Subtract. :math:`\blacksquare`

**Theorem 5.** (The fit in hand, with stress, no increments of 0.) *With the best* :math:`r =
1`, *and at each* :math:`g` *the best* :math:`K`, *call the least value*
:math:`N^*(g)`. *Let a simplex of values of* :math:`g` *have the corners* :math:`v_i` *and the
centre* :math:`c`, :math:`\varrho` *the greatest* :math:`|v_i - c|`, :math:`w` *the greatest
distance of two stresses,* :math:`f_j = \log(p_j / q_j)` *at* :math:`c` *and* :math:`\omega =
\max f - \min f + \varrho w`. *Then on the simplex*

.. math::

    D(g) \ge l(g) = D(c) + \nabla D(c) \cdot (g - c)
    - \tfrac{w^2 \varrho^2}{8} \max(0, \omega - 1) ,

*and if* :math:`l > 0` *at every corner,* :math:`N^*` *is at least the least of*

.. math::

    a + b (1 - \log b + \kappa) + h \cdot (v_i - c) + b \log l(v_i) ,

*where* :math:`a`, :math:`-b` *and* :math:`h` *are the value and the slopes in*
:math:`\kappa` *and* :math:`g` *of* :math:`\sum \rho(\log k_j)` *at any* :math:`(\kappa, c)`.
*The same holds with any lower bound of* :math:`D` *that is linear in* :math:`g` *in the place
of* :math:`l`.

*Proof.* Along a direction :math:`u`, :math:`|u| = 1`, write :math:`\sigma_j = s_j \cdot u`,
and take means under :math:`p`. The slope of :math:`p_j` is :math:`p_j (\sigma_j -
\bar \sigma)` and that of :math:`f_j` is :math:`\sigma_j - \bar \sigma`. So that of :math:`D
= E f` is :math:`E (\sigma - \bar \sigma) f`, and its own slope is

.. math::

    E (\sigma - \bar \sigma)^2 (f - E f) + V \ge V - V (\max f - \min f) , \qquad V = E
    (\sigma - \bar \sigma)^2 \le w^2 / 4 .

On the simplex :math:`f_i - f_j` differs from its value at :math:`c` by at most
:math:`\varrho w`. So the second derivative is at least :math:`- (w^2 / 4) \max(0, \omega -
1)`, and Taylor's formula gives :math:`l`.

:math:`\log k_j = \kappa + \log t_j + g \cdot s_j - \log \sum t_i e^{g \cdot s_i}` is concave
in :math:`(\kappa, g)`, and :math:`\rho` is convex and falls (Lemma 3), so :math:`\sum \rho(\log
k_j)` is convex and lies above its tangent plane. So for every :math:`\kappa'` and :math:`g`

.. math::

    N \ge e^{\kappa'} l(g) + a - b (\kappa' - \kappa) + h \cdot (g - c) .

Its least value over :math:`\kappa'` is :math:`a + b (1 - \log b + \kappa) + h \cdot (g - c) +
b \log l(g)`. That is concave in :math:`g`, and on a simplex a concave function is least at a
corner. :math:`\blacksquare`

**Theorem 6.** (Far away.) *Group the increments by their stress, with* :math:`P_i` *and*
:math:`Q_i` *the sums of the* :math:`p_j` *and* :math:`q_j` *of a group. Let* :math:`0 < c_i <
Q_i`, *let* :math:`e` *be the least over the groups of* :math:`c_i \log(c_i / Q_i) + (1 - c_i)
\log((1 - c_i) / (1 - Q_i))`, *and* :math:`\tilde N(g)` *the least over* :math:`\kappa` *of*
:math:`e^\kappa e + \sum \rho(\log k_j)`. *Let a simplex hold a point* :math:`g_0` *at which every*
:math:`P_i \ge c_i`, *and on its whole boundary let some* :math:`P_i < c_i`, *and* :math:`\tilde N
\ge \max(L, \tilde N(g_0))`. *Then* :math:`N^* \ge L` *outside it.*

*Proof.* :math:`\log P_i` is concave in :math:`g`, so the points at which every :math:`P_i \ge
c_i` are a convex set. It has a point inside and none on the boundary, so none outside. There
some :math:`P_i < c_i`. Merging the shares into that group and the rest does not raise a
relative entropy, and that of two shares falls in the first up to :math:`Q_i`: so :math:`D \ge
e`, and :math:`N^* \ge \tilde N`. :math:`\tilde N` is convex, as the least over one variable of
a function that is convex in all. The line from :math:`g_0` to a point outside crosses the
boundary, where :math:`\tilde N` is no less than at :math:`g_0`; so it is no less beyond.
:math:`\blacksquare`

*What the code does (a computation).* It takes a simplex about the fit, checks Theorem 6 on its
boundary, cut into parts on which :math:`\log P_i` and :math:`\tilde N` are bounded by tangent
planes as in Theorem 5, and doubles it until that holds. It cuts the inside into simplices, and
halves each on which the bound of Theorem 5 is more than :math:`5 \cdot 10^{-7}` below the fit.
If all are done within the count allowed, the fit is proven. *Not proven:* that this always ends.
It says so when it does not.

**Theorem 7.** (The fit in hand, with increments of 0, without stress.) *Let* :math:`J_j = \log
\int_0^\delta e^{(\alpha t_j - 1) \log u - \beta u} du` *for* :math:`j \in Z`, *and let* :math:`C` *be*
:math:`N` *plus the sum of the* :math:`J_j`. :math:`C` *and every* :math:`J_j` *are convex in*
:math:`(\alpha, \beta)`. *So on a triangle* :math:`N` *is at least the least, over the corners*
:math:`v_i`, *of* :math:`C(c) + \nabla C(c) \cdot (v_i - c) - \sum_Z J_j(v_i)`. *And where the part of*
:math:`N` *from* :math:`A` *alone is at least* :math:`L` *on the boundary of a box that holds a point at
which it is below* :math:`L`, *then* :math:`N \ge L` *outside the box.*

*Proof.* :math:`\log \Gamma(\alpha t) - \alpha t \log \beta = \log \int_0^\infty e^{(\alpha t - 1)
\log u - \beta u} du`. The log of an integral of exponentials of functions that are linear in the
parameters is convex (Hölder). An increment above 0 adds that and a linear function; one of 0
adds that less :math:`J_j`. A convex function lies above its tangent plane, a concave one,
:math:`- J_j`, above the plane through its corners. The part from :math:`A` is convex, and the other
adds at least 0: the points where it is below :math:`L` are a convex set with a point inside the
box and none on its boundary. :math:`\blacksquare`

Open for the gamma process: a ceiling with increments of 0 and a stress. For readings off a gauge
(``gauge=``) all four statements are open.

The Wiener process
------------------

:math:`y_j \sim \text{Normal}(\mu \tau_j, \sigma^2 \tau_j)`, :math:`\tau_j = t_j e^{g \cdot s_j}`, with the
same :math:`t_j` and stresses that span. Let :math:`Y = \sum y_j`, and measure the stresses from their mean,
:math:`\sum s_j = 0`, which changes :math:`\mu` and :math:`\sigma` alone. A fit with :math:`Y \le 0` is refused,
though it can have a best answer: its drift is not above 0, and it need not reach the threshold. Below
:math:`Y > 0`.

**Lemma 6.** *At each* :math:`g` *the best* :math:`\mu` *and* :math:`\sigma^2` *are* :math:`Y / T` *and*
:math:`S / n`, *and twice the negative log-likelihood is then, but for a constant,*

.. math::

    Q(g) = n \log S(g) , \qquad S = A - Y^2 / T , \qquad A = \sum \frac{y_j^2}{t_j} e^{- g \cdot s_j} ,
    \qquad T = \sum t_j e^{g \cdot s_j} .

*If* :math:`S(g) = 0` *the likelihood has no upper limit.*

*Proof.* The usual weighted least squares: :math:`S = \sum (y_j - \mu \tau_j)^2 / \tau_j` at :math:`\mu = Y / T`.
The likelihood in :math:`\sigma` rises up to :math:`S / n` and falls after it. The term :math:`\sum \log \tau_j`
is a constant as :math:`\sum s_j = 0`. If :math:`S = 0` it rises without end as :math:`\sigma \to 0`.
:math:`\blacksquare`

**Theorem 8.** (Existence.) *Suppose that* :math:`S > 0` *everywhere (else there is no best answer, by Lemma 6). Let* :math:`F` *be the
increments that are not 0, and* :math:`G` *those of them,* :math:`j`, *for which some numbers* :math:`\lambda_i \ge 0`, :math:`i \in F`, *have*
:math:`\sum_F \lambda_i s_i = 0` *and* :math:`\lambda_j > 0`.

*(a) If* :math:`G` *is empty there is no best answer. That is so exactly if some* :math:`d` *has* :math:`d \cdot s_j > 0` *for every* :math:`j \in F`.

*(b) If* :math:`G = F` *there is one.*

*(c) Otherwise let* :math:`a^*` *be the least value of* :math:`A_G(g) = \sum_G (y_j^2 / t_j) e^{- g \cdot s_j}`, *which it has. There is a best
answer if and only if* :math:`S(g) \le a^*` *at some* :math:`g`.

(:math:`S(g) = 0` says that all :math:`y_j > 0` and that every increment is proportional to its step on some clock. If no increment is 0 then
:math:`G = F`, with every :math:`\lambda_i = 1`: so (a) and (c) need increments of exactly 0. Without stress every :math:`s_j` is 0 and (b) asks for
two increments with different rates.)

*Proof.* *Some* :math:`d_0` *has* :math:`d_0 \cdot s_j = 0` *on* :math:`G` *and* :math:`> 0` *on the rest of* :math:`F`. For each :math:`j` of the
rest there are no such :math:`\lambda`, so by Farkas' lemma some :math:`d` has :math:`d \cdot s_i \ge 0` on :math:`F` and :math:`d \cdot s_j > 0`.
Add these up. For :math:`j \in G`, :math:`\sum_F \lambda_i \, d_0 \cdot s_i = 0` with no term below 0, so :math:`d_0 \cdot s_j = 0`.

(a) If :math:`G` is empty, :math:`d_0` is above 0 on :math:`F`, and :math:`S(x d_0) \le A(x d_0) \to 0` as :math:`x \to \infty`: :math:`Q \to
-\infty`. If some :math:`d` is above 0 on :math:`F`, :math:`\sum \lambda_i \, d \cdot s_i = 0` leaves no :math:`\lambda_i > 0`.

:math:`T` *runs off with* :math:`g`. The :math:`s_j` have the sum 0 and span, so the greatest :math:`d \cdot s_j` is above 0 for each :math:`d` of
length 1, and so at least some :math:`\eta > 0` for all of them. So :math:`T(g) \ge t_{\min} e^{\eta |g|}`.

:math:`A_G` *has a least value* :math:`a^* > 0`, *if* :math:`G` *is not empty.* It depends on the part of :math:`g` in the span of the :math:`s_j`,
:math:`j \in G`, alone. Add up the :math:`\lambda` of all :math:`j \in G`: a sum :math:`\sum_G \lambda_i s_i = 0` with every :math:`\lambda_i > 0`
(those outside :math:`G` are 0). So for each :math:`u \ne 0` in that span some :math:`u \cdot s_i < 0`, and :math:`A_G \to \infty` as that part runs off.
Lemma 1.

*At infinity* :math:`S` *is no lower than* :math:`a^*`: :math:`S = A - Y^2 / T \ge a^* - Y^2 / T`, whose last term goes to 0.

(c) If :math:`S(g_1) \le a^*`, let :math:`I \le a^*` be the lower limit of all values of :math:`S`. If :math:`I = a^*`, :math:`g_1` has it. If
:math:`I < a^*`, a sequence with :math:`S \to I` stays bounded, and has a part with a limit, which has it. If :math:`S > a^*` everywhere: with
:math:`g^*` a best point of :math:`A_G`, :math:`S(g^* + x d_0) \le A(g^* + x d_0) \to a^*`. So :math:`S` comes as near to :math:`a^*` as one likes and
never has it.

(b) Here :math:`A = A_G`, and :math:`S(g^*) = a^* - Y^2 / T < a^*`, as :math:`Y > 0` throughout this section: as in (c). :math:`\blacksquare`

*Both happen in (c).* With one covariate take an increment :math:`\varepsilon` at the stress 0, two others above 0 at the stresses 1 and 2, and
increments of 0 at stresses below 0 that make the mean stress 0. :math:`S > a^*` says that :math:`A_H T > Y^2`, with :math:`A_H` the sum over the two. By Cauchy and
Schwarz :math:`A_H T` is above the square of their sum :math:`Y_H` at every :math:`g`, as :math:`T` has more terms, and goes to infinity both ways. So it
is above :math:`Y_H^2` by some fixed number, and :math:`S > a^*` everywhere for a small :math:`\varepsilon`: no best answer. With only the stress 1 in
the place of the two, :math:`A_H T` tends to :math:`Y_H^2 < Y^2` as :math:`g \to \infty`: there is one. The code decides (a). Without increments of 0 every fit is of kind (b). With them, and with one
covariate, it says that there is a best answer in (b), and in (c) where it finds a :math:`g` with :math:`S(g) < a^*`. It says "not known" for the others.

**Theorem 9.** (Peaks.) *Without stress there is one peak at most. With one covariate let* :math:`M` *be the number
of different values of* :math:`s_i - s_j + s_l`. *There are at most* :math:`M / 2` *peaks. There can be two.*

*Proof.* Without stress Lemma 6 gives the one point with a slope of 0. With one covariate each peak has the
best :math:`\mu` and :math:`\sigma` for its :math:`g`, so it is one of :math:`-Q`. :math:`S = (A T - Y^2) / T`, so the
slope of :math:`Q` is 0 where :math:`(A T - Y^2)' T - (A T - Y^2) T' = 0`. :math:`A T - Y^2` is a sum of
exponentials :math:`e^{(s_j - s_i) g}` (the constant with :math:`i = j`), and the left side one of
:math:`e^{(s_j - s_i + s_l) g}`, of which there are :math:`M`. If it is not 0 throughout it has at most :math:`M -
1` zeros by Lemma 2, so :math:`2 k - 1 \le M - 1` for :math:`k` peaks. If it is, :math:`Q` is level and has none.
Two peaks: *by computation*, increments 0.4, 0.2, 0.3, 0.6 and 363.4 over 2, 1, 10, 2 and 10 at the stresses 5, 0,
0, 1 and 2 have a log-likelihood of -27.93 at :math:`g = 0.443`, -28.28 at 1.137 and -24.79 at 5.556, and by Theorem
8 it falls without end both ways. Two can be equally good: with 21.8926... in the place of 363.4 both are at -13.659, at
0.404 and 2.698, with -14.248 between them. :math:`\blacksquare`

Two stresses give :math:`M = 4`: two peaks at most. With several covariates the most is not known.

**Convergence.** Without stress the answer is a formula. With stress a climb can end at a lower peak, by Theorem 9.

**Theorem 10.** (The fit in hand.) *Let* :math:`u = n \log A` *and* :math:`h = \log(A T / Y^2)`. *Both are convex, and*
:math:`Q = u + n \phi(h)` *with* :math:`\phi(h) = \log(1 - e^{-h})`. *On a simplex with the centre* :math:`c` *and the
corners* :math:`v_i` *let* :math:`u_i` *and* :math:`h_i` *be the values at* :math:`v_i` *of the tangent planes at*
:math:`c`. *If every* :math:`h_i > 0`, *then* :math:`Q \ge \min_i (u_i + n \phi(h_i))` *on it. And if on the whole boundary
of a simplex around* :math:`g_0` :math:`u \ge u(g_0)`, :math:`h \ge h(g_0)` *and* :math:`Q \ge L`, *then* :math:`Q
\ge L` *outside it.*

*Proof.* The log of a sum of exponentials of linear functions is convex. :math:`\phi` rises and is concave. So
:math:`Q` is at least the first tangent plane plus :math:`n \phi` of the second, which is concave on the simplex, and
least at a corner. Outside, the line from :math:`g_0` crosses the boundary at some :math:`x`. A convex function that is no
lower at :math:`x` than at :math:`g_0` is no lower beyond: so :math:`u \ge u(x)`, :math:`h \ge h(x)`, and :math:`Q \ge
Q(x) \ge L`. :math:`\blacksquare`

The code covers with it as for the gamma process (a computation).

*Rounding, for Theorems 4 to 7 and 10.* Each bound is lowered by 64 units in the last place of the sum of the sizes of the
terms that it is worked out from, and the value at the fit is raised by as much. *Assumed, and not proven:* that the
library's exponential, logarithm, gamma and digamma functions are as exact as that.

Destructive degradation
-----------------------

A unit is broken at the time :math:`x_i`. With :math:`\varphi_i = \varphi(x_i)` the time as transformed, and :math:`y_i` the
reading (its log for a LogNormal), :math:`y_i = \beta_0 + \beta_1 \varphi_i + \sigma W`, with :math:`W` as on the page cited. The transform
takes different values at different times.
A row says that :math:`y_i` is an exact value, or at least, or at most one. Put :math:`b = 1 / \sigma`, :math:`a = -
\beta_0 / \sigma`, :math:`c = - \beta_1 / \sigma`, so that :math:`W = a + c \varphi + b y`. For a direction :math:`d = (d_a,
d_c, d_b)` write :math:`d(i) = d_a + d_c \varphi_i + d_b y_i`. It is **free** if :math:`d_b \ge 0`, :math:`d(i) = 0` for exact
rows, :math:`\le 0` for readings known to be at least :math:`y_i` and :math:`\ge 0` for those at most :math:`y_i`, and either
some :math:`d(i) \ne 0` or :math:`d_b > 0` and some row is exact.

**Theorem 11.** *For a Normal, LogNormal, Logistic, Gumbel or GumbelLEV response, with units broken at two times or more:
(a) the log-likelihood is concave in* :math:`(a, c, b)`. *(b) With an exact row, there is a best answer if and only if no
direction is free, and only one. (c) With no exact row, and no* :math:`d \ne 0` *with* :math:`d(i) = 0` *for every row, there is
one if and only if no direction is free and the slope in* :math:`b` *at the best point with* :math:`b = 0` *is above 0.*

*Proof.* (a) As Theorem P1: :math:`W` is linear in :math:`(a, c, b)`.

*A free direction leaves none.* Along it no row's chance falls, and as in Theorem P2 a row that moves gains, or :math:`\log b`
of an exact row does.

(b) *Else there is one.* Let :math:`\theta_k` leave every closed and bounded part of :math:`b > 0`. If it stays bounded,
:math:`b \to 0`, and an exact row adds :math:`\log b` and a number bounded above: :math:`\to -\infty`. If not, let :math:`\theta_k
/ |\theta_k| \to d`, with :math:`d_b \ge 0`. If some exact row has :math:`d(i) \ne 0`, its :math:`|W|` grows as :math:`|\theta_k|`, and by
Lemma 2 of the page cited it adds at most :math:`C + \log |\theta_k| - B' |\theta_k|`. If a censored row has :math:`d(i)` of
the wrong sign, its chance is at most :math:`C e^{- B' |\theta_k|}`. The rest add at most :math:`N \log |\theta_k|` and a
constant. So the sum goes to :math:`-\infty` in both cases. If neither is so, then, as :math:`d` is not free, every
:math:`d(i) = 0` and :math:`d_b = 0`; then :math:`d_a + d_c \varphi_i = 0` at two times, and :math:`d = 0`, which is false. Only
one: suppose that the log-likelihood halfway between two points is the mean of the two. As in Theorem P1 the
exact row gives the same :math:`b`, and every row the same :math:`W`; two times give the same :math:`a` and :math:`c`.

(c) The proof of Theorem P3, word for word: the log-likelihood is strictly concave on all of :math:`\mathbb R^3`; a free
direction leaves no best; without one it goes to :math:`-\infty` on :math:`b \ge 0` (the second half of (b)), so it is highest
somewhere there, and at :math:`b = 0` only if the slope in :math:`b` at the best point of that plane is not above 0.
:math:`\blacksquare`

*In plain words.* Three or more exact readings, at two times or more, that do not all lie on one path are enough, whatever the
censored ones say: no :math:`d \ne 0` is then 0 at them all. Fewer than three rows never have a single best answer: three
unknowns and two equations leave a :math:`d \ne 0` with :math:`d(i) = 0` at both, and :math:`d` or :math:`-d` is free, or
moves no row and changes nothing.

*All at one time.* The likelihood depends on :math:`\beta_0 + \beta_1 \varphi` and :math:`\sigma` alone. By Theorems P2 and P3 for one
sample there is a best pair, and then a whole line of best answers, or none. If all rows are censored and some :math:`d` with
:math:`d_b > 0` has every :math:`d(i) = 0`, every :math:`\sigma` is as good, and there is a curve of them or none.

**Peaks and convergence.** One peak at most, by (a) and (b). A climb converges to it from any start with :math:`b > 0` in (b), and
from any start above the best with :math:`b = 0` in (c), by the proof of Theorem P4.

**The fit in hand.** Theorems P5 and P6 with :math:`d = 3`.

**Theorem 12.** (A Weibull or LogLogistic response.) *Here* :math:`W = b \log(y / \alpha)`, *and* :math:`\alpha = \beta_0 + \beta_1
\varphi` *itself follows the path, above 0 at every time in the data. (a) If a path is above 0 at all of them, passes through every
exact reading, of which there is one, and is at or above every reading known to be at least a value and at or below
those known to be at most one, there is no best answer. (b) If the exact readings are at two times or more and lie on no
one path, and no reading that is known only to be at most a value is at a time outside those of the exact ones, there is one.
(c) With two times in all, and an exact reading, there is one peak at most.*

*Proof.* (a) Keep the path and let :math:`b \to \infty`. An exact row adds :math:`\log b` and a constant. A censored one that the
path is off tends to a chance of 1, and one that it touches keeps its own.

(b) By Lemma 2 of the page cited an exact row adds at most :math:`C + \log b - B b |\log(y_i / \alpha_i)|`, others at most 0. Let
:math:`E` be the least of :math:`\sum |\log(y_i / \alpha_i)|` over the exact rows and over all paths. It is above 0: a
sequence of paths with a sum that tends to 0 has :math:`\alpha_i \to y_i`, so it tends to a path through all of them. So
:math:`n \log b - B b E` bounds the sum, up to a constant, and :math:`b \to 0` and :math:`b \to \infty` both lead to
:math:`-\infty`. With :math:`b` between two numbers above 0, :math:`\log \alpha_i` must stay bounded at the exact rows, or the
sum goes to :math:`-\infty`: so :math:`\alpha` stays between two numbers above 0 at two times, and :math:`(\beta_0, \beta_1)` in a
bounded set. The edge left is a path that tends to 0 at some time of the data. That is not between the exact rows' times,
where :math:`\alpha` is a mix of two values above 0. Outside there is only a reading known to be at least a value, and its
chance tends to 0. So Lemma 1 applies.

(c) At two times :math:`\alpha` can take any two values above 0, and :math:`(-b \log \alpha_1, - b \log \alpha_2, b)` any values with
:math:`b > 0`. In these :math:`W` is linear, and Theorem 11 (a) and (b) hold. (Without an exact reading there can be a whole curve of highest points:
"at least 5" and "at most 5" at one time, and "at least 3" and "at most 3" at the other.) :math:`\blacksquare`

**What Theorem 12 leaves out.** Below, a path is a line that is above 0 at every time in the data. A *closed* one is above 0 at some time and nowhere below 0, so it can be 0 at the first or at the last time
only, and explains a row there if its reading is known only to be at most a value. A time :math:`e` is an **open end** if it is the first or the last and every reading at it is known only to be at most a value. For an open end
let :math:`u_i = y_i / |\varphi_i - \varphi_e|` for the rows at other times, let :math:`M_e` be the best log-likelihood of these :math:`u_i`, with their censoring, as one sample of the family, less :math:`\sum \log |\varphi_i - \varphi_e|` over the
exact ones, and :math:`\hat m, \hat b` the scale and shape there. (All log-likelihoods are of the readings, with the same terms in each.) With :math:`\ell_i` the part of a row and :math:`\alpha_i = \hat m |\varphi_i - \varphi_e|` let

.. math::

    D_e = \sum_{i \text{ not at } e} \frac{1}{\alpha_i} \, \frac{\partial \ell_i}{\partial \log \alpha_i} ,

the slope at which the likelihood of the other rows rises as that path, which is 0 at :math:`e`, is lifted by the same amount everywhere.

**Theorem 26.** (A Weibull or LogLogistic response, any exact reading.) *Let one reading at least be exact, and units be broken at two times or more.*

*(a) If a closed path explains every row, there is no best answer.*

*(b) If all exact readings are at one time, and those at every later time are known only to be at least a value and those at every earlier time only to be at most one, or the other way round, there is none.*

*(c) If neither is so and there is no open end, there is one.*

*(d) If neither is so and there are open ends, each* :math:`M_e` *is reached, once, and there is a best answer if and only if some path and* :math:`b` *have a log-likelihood of at least every* :math:`M_e`.

*(e) In (d) let* :math:`e` *be an open end with the greatest* :math:`M_e`. *If* :math:`D_e > 0` *there is one, for a Weibull response, and for a LogLogistic one if* :math:`\hat b > 1`. *With* :math:`\hat b = 1` *there is one if* :math:`D_e`
*is above the sum of* :math:`1 / y` *over the readings at* :math:`e`. *With three times in all and both ends open* :math:`D_e > 0` *at each.*

*(f) In (d), with three times in all, there is none if* :math:`D_e \le 0` *at an open end* :math:`e`.

*Proof.* As in Theorem 12, :math:`W = b \log(y / \alpha)`, an exact row adds :math:`\log b + h(W)` with :math:`h` bounded above, and the chance of a censored row rises or falls strictly with :math:`\alpha`.

*(a)* Let the closed path be moved by as little as makes it a path, with :math:`b \to \infty` after that: for each :math:`b` so little that at the times where it was above 0 no :math:`W` moves by more than 1, and at :math:`e` that :math:`(y / \alpha)^b \to \infty`. Exact rows add :math:`\log b` and a bounded number, and no
chance goes to 0.

*(b)* Let the exact readings be at :math:`\varphi_0`. From any path, a small turn about its point at :math:`\varphi_0`, up on the side of the readings that are at least a value and down on the other, is a path, leaves the exact rows alone, and raises the chance of every other row. There is one, as there are two times. So no path is best.

*What is left at the edges.* Suppose now that (a) and (b) are not so, and let paths and :math:`b` leave every closed and bounded part of their set. Take a part of the sequence on which :math:`b` and each :math:`\alpha_i` have limits in :math:`[0, \infty]`.

- :math:`b \to 0`: the exact rows add :math:`\log b` and at most a constant, the others at most 0. The sum goes to :math:`- \infty`.
- :math:`b \to \infty`. Some row does not suit the limits of the :math:`\alpha_i`. For suppose that all do. At an exact row the limit is then its reading. If every limit is finite they are a closed path that explains every row, against (a). If not, there is one time
  :math:`\varphi_0` of exact readings, as lines with finite limits at two times have a finite one everywhere; and as the lines are above 0 at all times and one of them runs to :math:`\infty`, :math:`\varphi_0` is the first or the last time and the limits at all others are :math:`\infty`. So
  those rows are all known to be at least a value, which is (b). So a row is off by at least some :math:`\delta > 0` in :math:`\log(y / \alpha)`, on the wrong side, from some point on, and by Lemma 2 of the page cited it adds at most :math:`C + \log^+ b - B \delta b`. The others add at most a constant and a multiple of :math:`\log b`. The sum goes
  to :math:`- \infty`.
- :math:`b` *tends to a number above 0.* If :math:`\alpha_i` at an exact row tends to 0 or :math:`\infty`, that row goes to :math:`- \infty`. Else the limits are finite, or, as above, :math:`\infty` at every time but one, where, as (b) is not so, some reading is known to be at most a value, and its chance goes to 0. If they are finite,
  they are a closed path that is 0 at the first or the last time :math:`e`, as otherwise nothing has left. No exact reading is there, and if one there is known to be at least a value its chance goes to 0. So :math:`e` is an open end, the chances of its rows tend to 1, and the sum tends to that of the other rows with :math:`\alpha_i = m |\varphi_i - \varphi_e|`,
  :math:`m > 0`.

*(c)* So without an open end the log-likelihood goes to :math:`- \infty` at every edge. Lemma 1.

*(d)* With :math:`\alpha_i = m |\varphi_i - \varphi_e|`, :math:`W_i = b \log(u_i / m)`: one sample with the scale :math:`m` and shape :math:`b`. No one value of :math:`m` explains all :math:`u_i`, or the closed path :math:`m |\varphi - \varphi_e|` would explain every row. There is an exact row. So by Theorems P1 and P2 there is one best pair, and it gives :math:`M_e`. The
log-likelihood comes as near to :math:`M_e` as one likes. So a best answer is at least every :math:`M_e`. If on the other hand some point has a value :math:`L_0` of at least every :math:`M_e`, take a sequence whose values tend to the least upper limit. If a part of it stays in a closed and bounded part of the set, there is a best answer. If not, that limit is at most some
:math:`M_e`, so at most :math:`L_0`, and that point is best.

*(e)* Lift the path of :math:`M_e` by :math:`\varepsilon`, with :math:`\hat b` kept. The other rows change by :math:`D_e \varepsilon + O(\varepsilon^2)`. A row at :math:`e` loses :math:`- \log(1 - e^{-(y / \varepsilon)^{\hat b}})` for a Weibull response and :math:`\log(1 + (\varepsilon / y)^{\hat b})` for a LogLogistic one: less than any part of :math:`\varepsilon`, for
the second if :math:`\hat b > 1`; if :math:`\hat b = 1`, :math:`\varepsilon / y + O(\varepsilon^2)`. So a small :math:`\varepsilon` gives more than :math:`M_e`. Use (d). *Both ends open, three times:* every exact reading is at the middle one. Let :math:`S_1` and :math:`S_2` be the sums of
:math:`\partial \ell_i / \partial \log \alpha_i` at the middle time and at the end that is not :math:`e`. The readings at that end are known to be at most a value, so :math:`S_2 < 0`, and :math:`S_1 + S_2 = 0`, as :math:`\hat m` is best. So :math:`D_e = S_1 (1 / \alpha_1 - 1 / \alpha_2) > 0`, as the middle one is nearer to :math:`e`.

*(f)* Let :math:`\ell'` be the log-likelihood without the rows at :math:`e`. With one other time only, all exact readings are at it, and (b) is so. So there are two, at which let the path have the values :math:`\alpha_1, \alpha_2`. In :math:`p_1 = - b \log \alpha_1, p_2 = - b \log \alpha_2` and :math:`b` each :math:`W` is linear, so :math:`\ell'` is concave on all :math:`p_1, p_2, b > 0`, as in Theorem 12 (c).
The paths that are 0 at :math:`e` have one ratio :math:`\alpha_1 / \alpha_2 = r`: that is the plane :math:`p_1 - p_2 + b \log r = 0`, and those above 0 at :math:`e` lie on one side of it. On the plane :math:`\ell'` is highest, :math:`M_e`, at a point where its slope along the plane is 0. Its slope from there to the side of the paths has the sign of :math:`D_e`, so it is not above 0, and as :math:`\ell'` is
concave it is at most :math:`M_e` on that whole side. A row at :math:`e` has a chance below 1, so the log-likelihood is below :math:`M_e` everywhere. Use (d). :math:`\blacksquare`

*In plain words.* The only thing that can go wrong, but for a path through everything and a path that can turn freely, is readings at the first or the last time that are all known only to be at most a value, as below what can be detected. The best path may then want to be at 0 there or below, where a Weibull or LogLogistic law has none. With three times in all
and a Weibull response the rule is short: leave those readings out, and take the best value at each of the other two times by itself, with one shape for both. If the line through the two is above 0 at the time left out there is a best answer, and otherwise there is none. (If those two values are not reached, use the sign of :math:`D_e`.)

*An example.* The readings 10, 9 and 11 at time 1, 4.2, 3.6 and 5 at time 2, and one of at most 1 at time 3. For a Weibull response :math:`\hat b = 8.98` and :math:`D_e = -1.36`: none. With 6, 5.5 and 7 at time 2 and at most 4 at time 3 :math:`D_e = 1.24`: there is one. (Computations.) In 120 random sets of three times the best of a direct search was above :math:`M_e` where
:math:`D_e > 0`, 72 times, and not where :math:`D_e \le 0`, 48 times.

*Open:* with four times or more and :math:`D_e \le 0`, or a LogLogistic response with :math:`\hat b \le 1` and :math:`D_e > 0`, only the comparison in (d) decides, and it needs the highest value over all paths, of which there may be several peaks. *With no exact reading at all* there is no best answer if a closed path is strictly on the right side of every row, by :math:`b \to
\infty`: every chance tends to 1, and none is 1. Else it is open: there :math:`b \to 0` does not take the likelihood to 0. Also open: the number of peaks with three times or more; every other response, such as a
Gamma, whose likelihood is not one of a location and a scale. Convergence is proven where (c) and (b) of Theorem 12 both hold.

The path of a unit
------------------

:math:`m` different times :math:`x_i`, readings :math:`y_i`; least squares.

**Theorem 13.** (Paths that are linear in their parameters.) *There is always a best one. It is the only one if and only if the columns of
the design are independent. For the linear, logarithmic, Lloyd-Lipow and quadratic paths that is so exactly with readings at as
many different times as there are parameters.*

*Proof.* The nearest point of a flat; Vandermonde's determinant in :math:`x`,
:math:`\log x` or :math:`1 / x`. :math:`\blacksquare`

The answer is a formula, so the other statements need no more. (A spline needs
readings spread among its knots; the code looks at the rank.)

For the others write :math:`v(c)` for the values at the times of the path with the parameter :math:`c` that is not linear, and
:math:`\vartheta(c)` for the angle between :math:`y` and the line along :math:`v(c)`. The least sum of squares is
:math:`|y|^2 \sin^2 \vartheta(c)`.

**Theorem 14.** (Exponential and power paths.) *Let every reading be above 0, at* :math:`m \ge 2` *different times. There is a best path*
:math:`a e^{c x}`, *and at most* :math:`m (m - 1) / 2` *peaks of the fit; with* :math:`m = 2` *one. There can be more than one, and two that are equally good. The same for* :math:`a
x^c`, *with* :math:`\log x` *for* :math:`x`.

*Proof.* Let the :math:`n_i` readings at the time :math:`x_i` have the sum :math:`Y_i > 0`. The sum of squares is a constant less
:math:`G(c) = (\sum Y_i e^{c x_i})^2 / \sum n_i e^{2 c x_i}`. As :math:`c \to \infty`, with :math:`x_m` the last time and
:math:`\varepsilon = e^{-c (x_m - x_{m-1})}`, :math:`G = (Y_m + Y_{m-1} \varepsilon + o(\varepsilon))^2 / (n_m + O(\varepsilon^2))`,
which is above its limit :math:`Y_m^2 / n_m` for large :math:`c`. The same holds at the other end. So :math:`G` is above both
limits somewhere, and has a highest value. Its slope has the sign of :math:`\sum_{i, j} Y_i n_j (x_i - x_j) e^{c (x_i + 2 x_j)}`,
in which :math:`i = j` drops out: at most :math:`m (m - 1)` exponentials. By Lemma 2 it has at most :math:`m (m - 1) - 1` zeros, and :math:`k` peaks
need :math:`2 k - 1`.

Two: the readings 1, 0.05, 0.05, 0.05 and 1 at the times 1 to 5. Both limits of :math:`G` are 1, and by the above it is
higher than 1 at some :math:`c > 0` and at some :math:`c < 0`. At :math:`c = 0` it is :math:`2.15^2 / 5 < 1`. So there is a
peak on each side, and as the readings are the same in reverse, :math:`G(c) = G(-c)` with the last time as the first: the two
are equally good, 1.0028 at :math:`c = \pm 2.87`. (At 0 is a third, lower one, of 0.9245: a computation.) :math:`\blacksquare`

*In plain words.* Readings that fall and rise again are fitted as well by a path that falls as by one that rises. The
fit gives one of the two.

**Theorem 15.** *Let all times be above 0 for the first of these. Take the Michaelis-Menten path* :math:`a x / (b + x)`, :math:`b > 0`, *or the offset exponential* :math:`a + b e^{c x}`,
:math:`c \ne 0`. *There is a best path if some path has a smaller sum of squares than each limit: for the first the constant and the line through
0; for the second the straight line, and the two steps that are level but for the last or the first time. There can be no best path. The first has
at most* :math:`2 m - 3` *peaks,* :math:`(3 m - 4) / 2` *if the readings are above 0; the second at most* :math:`(m^2 (m + 1) + 2 m - 2) / 4`.

*Proof.* The sum of squares, with the linear parameters at their best, is continuous in :math:`\log b`, or in :math:`c \ne 0`, and tends
at the ends, and at :math:`c = 0`, to those of the limits: divide :math:`v` by its size. So a value below all of them is reached at a
least one. None: for the second, readings :math:`y_1, y_2, y_3` at three times whose middle one is the highest (the lowest is the same upside down). Such a path rises or
falls strictly, or is level. Among all values that do not fall one is the nearest: :math:`(y_1, u, u)`, :math:`u` the mean of :math:`y_2` and :math:`y_3`, if
:math:`y_1 < u`, and else the level one. Among those that do not rise it is :math:`(v, v, y_3)`, :math:`v` the mean of :math:`y_1` and :math:`y_2`, if :math:`y_3 < v`,
and else the level one. Not both are level: :math:`y_1 \ge u` and :math:`y_3 \ge v` add up to :math:`(y_1 + y_3) / 2 \ge y_2`. So the nearest of all is a step, nearer than
any level path. A path comes as near to it as one likes, and never is it.

Peaks: what is to be highest is :math:`P^2 / R`, with :math:`P` the product of :math:`v` and :math:`y` and :math:`R` that of :math:`v` with
itself. Its slope is 0 where :math:`P = 0` or :math:`2 P' R - P R' = 0`, so :math:`2 k - 1` is at most the number of zeros of both. For the first
multiply :math:`v` by :math:`\prod (b + x_j)`: :math:`P` is a polynomial in :math:`b` of degree :math:`m - 1`, :math:`R` one of degree :math:`2 m - 2`,
and the highest term of :math:`2 P' R - P R'` cancels, so its degree is at most :math:`3 m - 5`. Together :math:`4 m - 6`. If the readings are
above 0 so is :math:`P` for :math:`b > 0`, and :math:`3 m - 5` is left. For the second :math:`P = \sum (Y_i - n_i \bar y) e^{c x_i}` has :math:`m`
exponentials and :math:`R`, the sum of squares about the mean, at most :math:`m (m + 1) / 2`, so :math:`2 P' R - P R'` at most :math:`m^2 (m + 1) /
2`. By Lemma 2 the zeros are at most :math:`m^2 (m + 1) / 2 - 1 + m - 1`. :math:`\blacksquare`

**Theorem 16.** (The fit in hand.) *Let* :math:`X` *be the greatest difference of two times (of two* :math:`\log x` *for a power path), and*
:math:`\varrho` *the root of the last time over the first. Then* :math:`|\vartheta(c) - \vartheta(c')| \le \Lambda |c - c'|` *with*
:math:`\Lambda = X / 2` *for the exponential and power paths,* :math:`\frac12 (\varrho - 1) / (\varrho + 1)` *for Michaelis-Menten in*
:math:`c = \log b`, *and* :math:`X` *for the offset exponential, with the means taken out of* :math:`y` *and* :math:`v`.

*Proof.* The angle to a fixed vector changes by no more than the line along :math:`v` turns, and that turns at the rate :math:`|v'_\perp| /
|v|`, with :math:`v'_\perp` the part of :math:`v'` across :math:`v`. If :math:`v'_i = v_i e_i`, that is the standard deviation of the
:math:`e_i` with the weights :math:`v_i^2 / |v|^2`, at most half their range. For the exponential :math:`e_i = x_i`. For Michaelis-Menten
:math:`e_i = - b / (b + x_i)`, whose range over the times is greatest at :math:`b = \sqrt{x_{\min} x_{\max}}`, where it is
:math:`(\varrho - 1) / (\varrho + 1)`.

Offset exponential, :math:`v_i = e^{c x_i}`, :math:`c \ne 0`, :math:`\mu` the mean of :math:`v`. What counts of :math:`v' = (v_i x_i)` is its part
across both 1 and :math:`v`, no longer than :math:`v'` less any mix of the two. Take from :math:`v'_i = (v_i \log v_i) / c` the mix
:math:`(v_i \log \mu + v_i - \mu) / c`. What is left is :math:`\frac{\mu}{c} (r \log r - r + 1)`, :math:`r = v_i / \mu`. Now :math:`0 \le r
\log r - r + 1 \le |r - 1| |\log r|`: for :math:`r \ge 1` as :math:`\log r \le r - 1`, and for :math:`r < 1` the same after
:math:`-\log r \ge 1 - r`. And :math:`|\log r| \le |c| X`, as :math:`\mu` is between the least and the greatest :math:`v_i`. So each entry is
at most :math:`X |v_i - \mu|`, and the length at most :math:`X` times that of :math:`v` about its mean. At :math:`c = 0` the line along
:math:`v - \mu` is continued by that of :math:`x`. :math:`\blacksquare`

*What the code does (a computation).* It covers all :math:`c` up to where :math:`v` is within :math:`10^{-10}` of its limits by intervals, on
each of which :math:`\vartheta` is at least its value at the middle less :math:`\Lambda` times half the length. *Beyond them*, where every reading
not at the limit has a share of at most :math:`\delta = 10^{-10}` of the greatest, :math:`\vartheta` is off its value at the limit :math:`f` by at
most :math:`\arcsin(\delta \sqrt k / |f|)`, :math:`k` the number of those readings (:math:`f` is 1 at the last, or first, time and 0 at the
others, less its mean for the offset path); for a Michaelis-Menten path, :math:`b` at most :math:`\delta` times the first time or at least
:math:`1 / \delta` times the last, by at most :math:`\arcsin \delta`. For the sine of the angle between :math:`f` and :math:`w` is at most
:math:`|f - w| / |f|`. *So*, with :math:`m \ge 0` at most the least of all these, no path of the model has a sum of squares below :math:`|y|^2 \sin^2 m`, and
with :math:`m > 0` none has a log-likelihood more than :math:`n \log(h / \sin m)` above that of the fit, whose sum of squares is
:math:`h^2 |y|^2`. Where the fit's angle is below those at both limits by more than the above, and for the offset path below that of the
straight line, there is a best path. (:math:`y` less its mean for the offset path.) *A climb* can end at a lower
peak where there are two of different heights, as there are for an exponential path when one reading of the example under Theorem 14 is moved a little. With one peak, as
with :math:`m = 2` for the exponential path, it cannot.

*Open:* the Gompertz path, but that an exponential path is a limit of it that it does not reach, so that readings on one have no best Gompertz
path. A Michaelis-Menten path with :math:`b \le 0`.

The population of the paths (REML)
----------------------------------

:math:`N` units, :math:`y_i = X_i \theta_i + e_i`, :math:`\theta_i \sim \text{Normal}(\Gamma z_i, \Sigma)` in :math:`\mathbb R^p`, noise of variance
:math:`s`. :math:`z_i \in \mathbb R^r` holds 1 and the stresses of the unit (1 alone without stress, :math:`r = 1`); the :math:`z_i` span. Every :math:`X_i` has
independent columns. :math:`R` is the sum over the units of the squares about each one's own best path, on :math:`f = \sum (n_i - p)` degrees of freedom.

**Theorem 17.** *If* :math:`N > r` *and* :math:`R > 0` *the restricted likelihood has a highest point over* :math:`s > 0` *and all covariances*
:math:`\Sigma`, *singular ones included.*

*Proof.* The own best :math:`\hat \theta_i` are independent of the squares and of each other, with the covariances :math:`W_i = \Sigma + s G_i`, :math:`G_i =
(X_i' X_i)^{-1}`. Take :math:`N - r` orthonormal rows :math:`a_1, \dots` in :math:`\mathbb R^N` that are 0 on every column of the matrix of the :math:`z_i`.
But for a constant, minus twice the restricted log-likelihood is :math:`f \log s + R / s` plus that of the contrasts :math:`u_k = \sum_i a_{k i} \hat \theta_i`, whose
mean is 0: :math:`\log |V| + u' V^{-1} u`. For any vectors :math:`c_k`, with :math:`\eta > 0` the least eigenvalue of all :math:`G_i`,

.. math::

    \mathrm{Var} \Big( \sum_k c_k' u_k \Big) = \sum_i \Big( \sum_k a_{k i} c_k \Big)' W_i \Big( \sum_k a_{k i} c_k \Big)
    \ge \sum_k c_k' (\Sigma + s \eta I) c_k ,

as the rows are orthonormal. So :math:`|V| \ge |\Sigma + s \eta I|^{N - r}`, which with :math:`\nu` the largest eigenvalue of :math:`\Sigma` is at least
:math:`[(s \eta)^{p - 1} (s \eta + \nu)]^{N - r}`. So minus twice the restricted log-likelihood is at least

.. math::

    f \log s + R / s + (N - r) [ (p - 1) \log(s \eta) + \log(s \eta + \nu) ] .

Leave every closed and bounded part of the set with :math:`s > 0`. If :math:`s \to 0`, :math:`R / s` outweighs every :math:`\log s`, and the last term is no less than
:math:`\log(s \eta)`. If :math:`s` tends to a number above 0, :math:`\nu \to \infty`. If :math:`s \to \infty`, all logs of :math:`s` rise. In each case it goes to
infinity. Lemma 1. :math:`\blacksquare`

(:math:`R = 0` leaves none where :math:`f > 0`: :math:`s \to 0` with :math:`\Sigma` the unit matrix. The fit refuses it.) *Open:* how many peaks, convergence, and a
ceiling for the fit in hand; and with paths that are not linear, a stress on some of their parameters
only, or one that speeds up the clock, all four.

Joint models
------------

Item :math:`i` has :math:`n_i` readings of a marker, :math:`y_i = X_i \theta_i + V_i C + e_i`, with noise :math:`\sigma`, varying parameters
:math:`\theta_i \sim \text{Normal}(B z_i, \mathcal D)` in :math:`\mathbb R^q` and common ones :math:`C` (:math:`z_i` holds 1 and the covariates; shifts of
the common ones are taken into :math:`C`). Given its path, its lifetime adds :math:`\lambda_i(\theta, C) = h(T_i)^{\text{failed}} e^{-H(T_i)}`, or the
chance of an interval. An item still running at :math:`x` that is in the data only because it failed by its right truncation
:math:`t_r` is one that failed in the interval :math:`(x, t_r]`, here and wherever items are counted below. The Weibull hazard is multiplied, or its clock run faster, by :math:`e^{\eta}`, :math:`\eta` linear in the path's
value, slope or area (weighted, or with a lag) with the coefficients :math:`\zeta`. The likelihood is :math:`L = \prod L_i`,
:math:`L_i = \int p(y_i | \theta, C) \lambda_i \, \phi(\theta) d \theta`. An item that counts :math:`w` times is :math:`w` items.

This section is about :math:`L` itself, not about the numbers that a rule of integration gives for it.

**Theorem 18.** (None: a marker without noise.) *Suppose that there are* :math:`\theta_i` *and one* :math:`C` *with* :math:`y_i = X_i \theta_i + V_i C`
*for every item, and that some* :math:`n_i` *is above the rank* :math:`r_i` *of* :math:`X_i`. *Then* :math:`L` *has no upper limit. So too with late
entry and right truncation, and with several markers if one is so.*

*Proof.* Take that :math:`C`, :math:`\mathcal D` the unit matrix, any other values, and :math:`\sigma \to 0`. On the paths :math:`\theta` within a fixed
distance of :math:`\theta_i` and with :math:`|X_i (\theta - \theta_i)| \le \sigma`, whose volume is at least a multiple of :math:`\sigma^{r_i}`, the
readings' density is at least a multiple of :math:`\sigma^{-n_i}`, and :math:`\lambda_i \phi` is above a number above 0, as it is continuous
and never 0. So :math:`L_i \ge c \, \sigma^{r_i - n_i}`, and :math:`\sum (n_i - r_i) > 0`. The chance of being in the data divides by at most 1.
Another marker's density is bounded below there as well. :math:`\blacksquare`

**Theorem 19.** (None: separation, and one law.) *(a) Without late entry or truncation: if some* :math:`d` *has* :math:`d \cdot (1, z_i) = 0` *for every item that
failed at a known age, in an interval or by an age (found failed), and* :math:`\le 0` *for all others,* :math:`< 0` *for one that was seen past the age 0, there is no best answer. (b) If some item failed at a known age, and the hazard's covariates
and one Weibull law put every failure at its own age (or in its interval), and no item outlived the age that they give it, there is none.*

*Proof.* (a) Move :math:`(\log` of the hazard's level, its coefficients :math:`)` along :math:`d`. Given any path, the failed items' terms stay
and the others' survival does not fall, and rises for one, on every path. So :math:`L` rises. (b) With :math:`\zeta = 0` the likelihood is that of
the readings times that of a Weibull regression, which has no upper limit then (Theorem P2, the law that gathers). :math:`\blacksquare`

*Two stages.* A fit with ``how="two-stage"`` maximises another likelihood: that of the lifetimes, each given one path, which stage one predicts. *(a)* and *(b)* hold for
it. In (a) the failed items' terms stay and the others' rise on every path, so on the predicted ones. In (b) :math:`\zeta = 0` leaves the Weibull regression alone. With several
failure modes whose laws have no parameter in common what the lives add is, given the paths, a product, one for each mode, and one mode without a best answer is enough, in both ways of fitting: the
others are held, in *(b)* with no effect of the marker on them. An item that failed by another mode is one still running to this one; of one whose mode is not known *(a)* asks 0 as well. Theorem 18 is not
of a two-stage fit: stage one goes by moments, which need no noise.

**Lemma 7.** *Let the path be a polynomial of the age, or a spline whose slope is continuous (as the natural cubic one of the package), and* :math:`\log \alpha, \log \beta, \gamma, \zeta` *in a bounded set. Then*
:math:`\lambda_i(\theta, C) \le c \, (1 + |\theta| + |C|)` *for an item that failed at a known age, and* :math:`\le 1` *for any other.*

*Proof.* A chance is at most 1. On :math:`[T/2, T]` the log of the hazard, or of the clock's speed :math:`\psi`, changes with the age no faster
than :math:`\kappa = c_1 (1 + |\theta| + |C|)`. (With a lag :math:`\delta` between :math:`T/2`
and :math:`T` use :math:`[\delta, T]` in the place of :math:`[T/2, T]`: the path that is followed late starts at :math:`\delta`, where its value or slope may
jump. An item that failed at :math:`\delta` or before is not touched by it.) *Proportional hazards:* :math:`h(T - x) \ge h(T) e^{- \kappa x}`, so :math:`H(T) \ge h(T) (1 - e^{-\kappa T / 2}) / \kappa
\ge c_2 h(T) / (1 + \kappa)`, and :math:`h e^{- c_2 h / (1 + \kappa)} \le (1 + \kappa) / (c_2 e)`. *Accelerated:* the age used up :math:`A \ge c_2 \psi(T) / (1 +
\kappa)` in the same way, and :math:`h_0(A) \psi(T) e^{- H_0(A)} \le \beta \alpha^{-\beta} A^{\beta - 1} \psi(T) e^{-(A / \alpha)^\beta} \le \frac{1 +
\kappa}{c_2} \beta u e^{-u}`, :math:`u = (A / \alpha)^\beta`. *Several modes:* the hazard of one, with a survival that is at most its own; of
an unknown one, the sum. :math:`\blacksquare`

**Theorem 20.** (Only the lifetime's parameters can run off.) *Let the paths of all markers* :math:`l = 1, \dots, m` *be as in Lemma 7, with no late entry
and no truncation. Marker* :math:`l` *has the noise* :math:`\sigma_l`, *the common parameters* :math:`C_l`, *and* :math:`N_l` *readings in all. The varying
parameters* :math:`\theta_i` *of all markers have one covariance* :math:`\mathcal D`. *Let* :math:`\mathcal M` *be the items whose readings of every marker
determine their varying parameters (independent columns),* :math:`M` *their number,* :math:`F` *the number of items that failed at a known age, and*
:math:`k` *the number of those that are not in* :math:`\mathcal M`. *Suppose*

1. :math:`M > k`, *and* :math:`N_l > F` *for every marker;*
2. *the* :math:`z_i` *of* :math:`\mathcal M` *span;*
3. *for every marker the readings, with each item's own* :math:`\theta_i` *at its best, determine* :math:`C_l`, *and their sum of squares then,*
   :math:`R_l`, *is above 0.*

*Then, for the lifetime's parameters in a bounded set,* :math:`L \to 0` *as* :math:`(B, C, \mathcal D, \sigma)` *leaves every closed and bounded part of the
set of all* :math:`\sigma_l > 0` *and covariances* :math:`\mathcal D`, *singular ones included. So for them in a closed and bounded set there is a best answer.*

(With one marker and two readings or more of each item of :math:`\mathcal M`, :math:`N \ge 2 M > M + k \ge F`: the second part of 1 follows from the first.)

*Proof.* :math:`c` stands for numbers that do not depend on the parameters. Let :math:`X_{i l}` be the design of item :math:`i` in marker :math:`l`,
:math:`n_{i l}` its readings and :math:`q_l` its varying parameters; :math:`R_{i l}(C)` its sum of squares with :math:`\theta_i` at its best,
:math:`\hat \theta_i(C)`; :math:`\Gamma_i` the matrix with the blocks :math:`\sigma_l^2 (X_{i l}' X_{i l})^{-1}` on its diagonal; :math:`W_i = \mathcal D +
\Gamma_i`; :math:`\omega_i = |W_i^{-1/2} (\hat \theta_i - B z_i)|` and :math:`\omega` the largest; :math:`\hat \sigma` the largest :math:`\sigma_l`;
:math:`\chi_l = |C_l - C_{0 l}| / \sigma_l`, with :math:`C_0` the best common parameters, and :math:`\chi` the largest; :math:`\nu_l` the largest eigenvalue of the block of
:math:`\mathcal D` of marker :math:`l`, and :math:`\tau` the largest :math:`\nu_l / \sigma_l^2`.

*The readings of an item of* :math:`\mathcal M`. :math:`\int p \phi \, d \theta` is a multiple of :math:`\prod_l \sigma_l^{q_l - n_{i l}} e^{- R_{i l} / 2 \sigma_l^2}
\, |W_i|^{-1/2} e^{- \omega_i^2 / 2}`. And :math:`|W_i| = |\Gamma_i| \, |I + \Gamma_i^{-1/2} \mathcal D \Gamma_i^{-1/2}|`, where the second is at least 1 plus the largest
eigenvalue of :math:`\Gamma_i^{-1/2} \mathcal D \Gamma_i^{-1/2}`, which is at least that of each block, so at least :math:`c \tau`. So the powers :math:`\sigma_l^{q_l}`
cancel, and the integral is at most :math:`c \, (1 + \tau)^{-1/2} e^{- \omega_i^2 / 2} \prod_l \sigma_l^{- n_{i l}} e^{- R_{i l} / 2 \sigma_l^2}`.

*Its lifetime.* Given the readings, :math:`\theta` is normal with the mean :math:`\hat \theta_i + \Gamma_i W_i^{-1} (B z_i - \hat \theta_i)` and a covariance at most
:math:`\Gamma_i`. As :math:`W_i \ge \Gamma_i`, :math:`\Gamma_i^{1/2} W_i^{-1} \Gamma_i^{1/2} \le I`, so that mean is within :math:`c \, \hat \sigma \omega_i` of
:math:`\hat \theta_i`, and the mean of :math:`|\theta|` is at most :math:`c (1 + |C| + \hat \sigma + \hat \sigma \omega_i)`. Now :math:`|C| \le c (1 + \hat \sigma \chi)`.
So by Lemma 7 a failure at a known age multiplies the bound by at most :math:`c (1 + \hat \sigma) (1 + \chi) (1 + \omega)`, and any other item by at most 1.

*Any other item.* :math:`p \le c \prod_l \sigma_l^{- n_{i l}} e^{- R_{i l} / 2 \sigma_l^2}`, whatever :math:`\theta`. If it failed at a known age, Lemma 7 multiplies by at
most :math:`c (1 + |C| + |B z_i| + \sqrt \nu)`, :math:`\nu` the largest eigenvalue of :math:`\mathcal D`, at most :math:`\sum \nu_l \le m \tau \hat \sigma^2`. By 2
:math:`|B|` is at most a multiple of the largest :math:`|B z_j|`, :math:`j \in \mathcal M`, which is at most :math:`|\hat \theta_j| + |W_j^{1/2}| \, \omega \le c (1 + |C| +
\omega (\sqrt \nu + \hat \sigma))`. So the factor is at most :math:`c (1 + \hat \sigma) (1 + \tau)^{1/2} (1 + \chi) (1 + \omega)`.

*Together.* By 3, :math:`\sum_i R_{i l}(C) \ge R_l + c_0 |C_l - C_{0 l}|^2` with :math:`c_0 > 0`, which gives :math:`e^{- R_l / 2 \sigma_l^2 - c_0 \chi_l^2 / 2}`. Powers of
:math:`\chi` and :math:`\omega` are outweighed by a part of their exponentials. There are :math:`F` factors :math:`1 + \hat \sigma`, :math:`k` factors :math:`(1 +
\tau)^{1/2}` and :math:`M` factors :math:`(1 + \tau)^{-1/2}`:

.. math::

    L \le c \, e^{- c_1 (\chi^2 + \omega^2)} \, (1 + \tau)^{(k - M) / 2} \, (1 + \hat \sigma)^F \prod_l \sigma_l^{- N_l} e^{- R_l / 2 \sigma_l^2} .

Every factor of the product is bounded, and goes to 0 as its :math:`\sigma_l \to 0` or :math:`\infty`. With :math:`\hat \sigma = \sigma_l`, :math:`(1 + \hat \sigma)^F` times the
factor of that :math:`l` is bounded too, and goes to 0 as :math:`\hat \sigma \to \infty`, as :math:`N_l > F`. So everything after :math:`c` is bounded, and each of these alone
takes :math:`L` to 0, whatever the others do: some :math:`\sigma_l \to 0` or :math:`\infty`; :math:`\tau \to \infty`; :math:`\chi \to \infty`; :math:`\omega \to
\infty`. On a part of the sequence on which none happens, every :math:`\sigma_l` stays between two numbers above 0, so :math:`\nu \le m \tau \hat \sigma^2`, :math:`C` and, by the
bound above, :math:`B` stay bounded: nothing has left.

:math:`L` is continuous on that set, by dominated convergence (a singular :math:`\mathcal D` has its law on a flat). Lemma 1. :math:`\blacksquare`

This is the statement that the code uses. It asks for a little more: two readings or more of an item of :math:`\mathcal M`, and with several markers one more of each than its
varying parameters.

**Existence over all parameters.** Theorem 20 leaves the lifetime's parameters. As :math:`\zeta` and :math:`\beta` grow together the hazard tends to a
threshold, at which an item fails for sure when its marker gets there. Theorems 22, 23 and 25 find data for which that leaves no best answer, and Theorem 24 says why
no such argument can show that there is one. The paths here are :math:`a + b t`, with :math:`a` and :math:`b` normal over the items; there is one failure
mode, with a Weibull law; and the link holds the marker's value, without a lag, with a free coefficient :math:`\zeta`. Covariates, further markers and links, and more varying
parameters of the path are allowed: their coefficients, and the means and variances of the further ones, can be 0, or as near 0 as one likes, as
:math:`L` is continuous there (their markers' own parameters are held anywhere).

**Theorem 22.** (None: the last one failed.) *Let the hazard be proportional and the correlation of* :math:`a` *and* :math:`b` *be free. Let* :math:`T_0` *be
the last known age of a failure,* :math:`k \ge 1` *the number of items that failed at* :math:`T_0`, *and* :math:`n` *the number of those known to have
outlived* :math:`T_0`; *let no item be known only to have failed in an interval that starts at* :math:`T_0` *or later. If* :math:`2 k > n`, :math:`L` *has no upper limit. So too with late entry and right
truncation.*

*Proof.* All paths are made to pass almost through one point at the age :math:`T_0`. Let :math:`\nu \to 0`, :math:`\zeta = 1 / \nu`, :math:`\beta = 1 + \zeta`,
:math:`\sigma = 1`, and let :math:`V = a + b T_0` and :math:`b` be independent, normal with the means 0 and the variances :math:`\nu` and 1. (So the correlation of
:math:`a = V - b T_0` and :math:`b` tends to -1.) Let the hazard's level be such that

.. math::

    h(t) = \beta \, e^{\zeta (V + g_b(t))}, \qquad g_b(t) = \log(t / T_0) + b (t - T_0) .

:math:`g_b` is concave and 0 at :math:`T_0`. Below :math:`V` and :math:`b` stay in a bounded set, where the readings' density is above a
number above 0; :math:`c` stands for such numbers, which do not depend on :math:`\nu`, and :math:`\nu` is small.

*(i) An item that failed at* :math:`T_0`: :math:`L_i \ge c \, \nu^{-1/2}`. Take :math:`0 \le b \le 1` and :math:`-1 \le \zeta V \le 0`. Then :math:`g_b` rises at least
at the rate :math:`1 / T_0` up to :math:`T_0`, so :math:`H(T_0) \le \beta T_0 / \zeta \le 2 T_0`, and :math:`h(T_0) \ge \zeta / e`. The range of :math:`V` has the width :math:`1 / \zeta = \nu`,
and its density there is at least :math:`c \, \nu^{-1/2}`.

*(ii) One that failed at* :math:`T < T_0`: :math:`L_i \ge c`. Let :math:`b^* = - \log(T_0 / T) / (T_0 - T)`, the slope with :math:`g_{b^*}(T) = 0`. There :math:`g` rises:
:math:`g_{b^*}'(T) = 1 / T + b^* > 0`, as :math:`\log(T_0 / T) < T_0 / T - 1`. Call that rate :math:`2 \delta`. Take :math:`|V| \le \sqrt \nu`, whose chance does not depend on
:math:`\nu`, and the :math:`b` with :math:`-1 \le \zeta (V + g_b(T)) \le 0`. As :math:`g_b(T) = - (b - b^*)(T_0 - T)`, these are an interval of the width
:math:`\nu / (T_0 - T)`, and tend to :math:`b^*`. So :math:`g_b` rises at :math:`T` at the rate :math:`\delta` at least, and before it faster, being concave: :math:`H(T) \le \beta / (\zeta
\delta) \le 2 / \delta`. And :math:`h(T) \ge \zeta / e`, which outweighs the width.

*(iii) One that failed in an interval, or by an age:* :math:`\ge c`. The interval has ages below :math:`T_0`. Its :math:`L_i` is the integral of (ii) over them, at least, and
the :math:`c` of (ii) can be the same for all ages of a closed interval below :math:`T_0`. *One last seen running at* :math:`T_0` *or before:* :math:`\ge c`, by :math:`0 \le b \le 1`
and :math:`-\sqrt \nu \le V \le 0`, as in (i).

*(iv) One that was running at* :math:`s > T_0`: :math:`L_i \ge c \, \nu^{1/4}`. As :math:`\log r < r - 1` for :math:`r \ne 1`, some :math:`q > 0` has :math:`\log(t / T_0) \le (t - T_0) / T_0 - q
(t - T_0)^2` for :math:`0 < t \le s`. (The difference over :math:`(t - T_0)^2` is continuous and above 0, with the limit :math:`1 / 2 T_0^2` at :math:`T_0`, and grows without end at 0.) Take :math:`b = - 1 / T_0
+ \eta` with :math:`|\eta| \le (2 q)^{1/2} \nu^{1/4}`. Then :math:`g_b(t) \le \eta (t - T_0) - q (t - T_0)^2 \le \eta^2 / 4 q \le \sqrt \nu / 2`. With :math:`-2 \sqrt \nu \le V \le
-\sqrt \nu` the hazard is at most :math:`\beta e^{- 1 / 2 \sqrt \nu}` up to :math:`s`, so :math:`H(s) \to 0`. The chance of these :math:`V` does not depend on :math:`\nu`, and that of these
:math:`b` is at least :math:`c \, \nu^{1/4}`.

Together :math:`L \ge c \, \nu^{n / 4 - k / 2}`, without an upper limit. With late entry or truncation :math:`L` is divided by the chance of being in the data, at most 1. :math:`\blacksquare`

*In plain words.* The model is the default joint one: a Weibull life with a proportional hazard, a straight path whose start and slope both vary and are correlated, and the link on
the marker's value without a lag. Where every item failed at a known age, or the last one seen did, it has no best answer, whatever the readings
say; and none where one item outlived the last failure. With two or more it says nothing if no two items share the last age.
What runs off is of no use: a threshold that the paths all reach at the age of the last failure, and that failure as likely there as one likes. It is also
very far from the data. In an example of 8 items that all failed (a computation, with the other parameters held) the log-likelihood on that way was -155.5
at :math:`\nu = 10^{-10}`, that of the fit is -30.4, and each factor of 100 in :math:`\nu` adds 2.3: it passes the fit near :math:`\nu = 10^{-119}`. A fit is then a peak, the best of its
surroundings, and not the best of all, as with the mixture of two normal laws and the Weibull law with a free start.

**Theorem 23.** (None: ties.) *Let the hazard be proportional or the clock run faster, and the correlation be free. Let* :math:`k` *items have failed at one known age* :math:`T_0`, *any, and let*
:math:`m` *be the number of those that failed at another known age or in an interval (or by an age), or outlived* :math:`T_0`. *If* :math:`k > m`, :math:`L` *has no upper limit. So too with a constant hazard,*
:math:`\beta = 1`, *and with late entry and right truncation.*

*Proof.* With :math:`\beta = 1` the two models are one. Take :math:`V`, :math:`b`, :math:`\nu`, :math:`\zeta` and :math:`\sigma` as above, and the hazard :math:`h(t) = \zeta e^{\zeta (V + b (t - T_0))}`. For
:math:`b > 0`, :math:`H(t) \le h(t) / (\zeta b)`.

*An item that failed at* :math:`T_0`: by :math:`1 \le b \le 2` and :math:`-1 \le \zeta V \le 0`, :math:`H \le 1`, :math:`h \ge \zeta / e`, and :math:`L_i \ge c \, \nu^{-1/2}` as in (i). *One last seen running
at* :math:`T_0` *or before:* :math:`\ge c`, by the same :math:`b` and :math:`-\sqrt \nu \le V \le 0`.

*One that failed at* :math:`T \ne T_0`: :math:`\ge c \, \nu^{1/2}`. Take :math:`\sqrt \nu \le b \le 2 \sqrt \nu`, whose chance is at least :math:`c \sqrt \nu`, and the :math:`V` with :math:`-1 \le \zeta (V + b (T -
T_0)) - \log \sqrt \nu \le 0`. These have the width :math:`\nu`, and are within a multiple of :math:`\sqrt \nu` of 0, where the density of :math:`V` is at least :math:`c \, \nu^{-1/2}`. There
:math:`h(T)` is between :math:`\zeta \sqrt \nu / e` and :math:`\zeta \sqrt \nu`, so :math:`H(T) \le 1`. The product is :math:`\nu^{1/2} \cdot \nu \, \nu^{-1/2} \cdot \nu^{-1} \nu^{1/2}`. *In an interval:* the integral over a closed
part of it without :math:`T_0`.

*One that was running at* :math:`s > T_0`: :math:`\ge c \, \nu^{1/2}`. Take :math:`|b| \le \sqrt \nu` and :math:`V` between :math:`-(s + 2) \sqrt \nu` and :math:`-(s + 1) \sqrt \nu`. Then :math:`V + b (t - T_0) \le -\sqrt \nu` up to
:math:`s`, and :math:`H(s) \le s \zeta e^{-1 / \sqrt \nu} \to 0`.

Together :math:`L \ge c \, \nu^{(m - k) / 2}`. :math:`\blacksquare`

**Theorem 24.** (The threshold is never ruled out.) *On any data there are parameters with* :math:`\zeta \to \infty`, *and all others but* :math:`\beta` *and the hazard's level held, on which* :math:`L`
*stays above a number above 0. This holds with a proportional hazard, whether* :math:`a` *and* :math:`b` *are correlated or not.*

*Proof.* Let :math:`a` and :math:`b` be independent with the mean 0 and the variance 1, :math:`\sigma = 1`, :math:`\beta = 1 + \zeta` and :math:`h(t) = \beta e^{\zeta (\log t + a + b t)}`. Take :math:`0 \le b \le 1`. The
exponent rises up to an age :math:`T` at least at the rate :math:`\zeta / T`. *Failed at* :math:`T`: the :math:`a` with :math:`-1 \le \zeta (\log T + a + b T) \le 0` have the width :math:`1 / \zeta`, are bounded, :math:`h(T) \ge \zeta / e`
and :math:`H(T) \le \beta T / \zeta \le 2 T`. So :math:`L_i \ge c`. *In an interval:* the integral over a closed part of it. *Running at* :math:`s`: by :math:`- \log s - 2 - s \le a \le - \log s - 1 - s`, where :math:`H(s) \le 2 s`. :math:`\blacksquare`

**Theorem 25.** (None: one age of failure.) *Let the hazard be proportional and the correlation be free. If* :math:`k \ge 1` *items failed at a known age, all at the same* :math:`T_0`, *and no item is known to have failed
before* :math:`T_0` *or in an interval that starts at* :math:`T_0` *or later,* :math:`L` *has no upper limit, however many outlived* :math:`T_0`. *So too with late entry and right truncation.*

*Proof.* The paths now gather also about the one slope that suits the items that outlive :math:`T_0`. Let :math:`v \to 0`, :math:`\zeta = v^{-2}`, :math:`\beta = 1 + \zeta`, :math:`\sigma = 1`, and :math:`V` and :math:`b` independent, normal with the means 0 and
:math:`-1 / T_0` and the standard deviations :math:`v` and :math:`\sqrt v`. The hazard and :math:`g_b` are those of Theorem 22, :math:`b = -1 / T_0 + \eta`, and :math:`c` is as there.

*Failed at* :math:`T_0`: :math:`L_i \ge c \, v^{-1/2}`. Take :math:`\sqrt v \le \eta \le 2 \sqrt v`, whose chance does not depend on :math:`v`. The slope of :math:`g_b` at :math:`T_0` is :math:`\eta`, and :math:`g_b` is concave, so :math:`g_b(t) \le - \eta (T_0 - t)` before
:math:`T_0`, and :math:`H(T_0) \le \beta e^{\zeta V} / (\zeta \eta)`. Take the :math:`V` with :math:`-1 \le \zeta V - \log \eta \le 0`. There :math:`H(T_0) \le \beta / \zeta \le 2` and :math:`h(T_0) \ge \beta \eta / e \ge c \, v^{-2} v^{1/2}`. They have the
width :math:`v^2`, and are within a multiple of :math:`v^2 (1 + |\log v|)` of 0, so the density of :math:`V` there is at least :math:`c / v`. The product is :math:`v^2 \cdot v^{-1} \cdot v^{-2} \cdot v^{1/2}`.

*Last seen running, at any age* :math:`s`: :math:`\ge c`. With the :math:`q` of (iv) of Theorem 22, for :math:`0 < t \le \max(s, T_0)`, take :math:`|\eta| \le (2 q v)^{1/2}` and :math:`-2 v \le V \le -v`, whose chances do not depend on :math:`v`. Then :math:`g_b(t) \le \eta^2 / 4 q \le v / 2`,
and the hazard is at most :math:`\beta e^{-1 / 2 v}`, so :math:`H(s) \to 0`.

*Failed in an interval that starts at* :math:`l < T_0` *and ends at* :math:`T_0` *or later, or by such an age* (:math:`l = 0`): :math:`\ge c`. Take :math:`\sqrt v \le \eta \le 2 \sqrt v` and :math:`v \le V \le 2 v`. Up to :math:`l` the exponent :math:`\zeta (V + g_b)` is at most
:math:`\zeta (2 v - (T_0 - l) \sqrt v)`, so :math:`H(l) \to 0`. On the last stretch before :math:`T_0`, of the length :math:`v`, :math:`g_b` is above :math:`- 3 v^{3/2}` for small :math:`v`, so the hazard is at least :math:`\beta e^{1 / 2 v}`, and :math:`H(T_0) \to \infty`. So the chance to fail after :math:`l` and by
:math:`T_0` tends to 1.

Together :math:`L \ge c \, v^{-k / 2}`. :math:`\blacksquare`

*In plain words.* With one failure at a known age, or all of them at one age, and all other items still running, this model (that of Theorem 22) has no best answer.

*Which options.* Theorems 22 and 25 are of ``WeibullJointPH`` as it is by default, which is ``JointPH(Weibull, LinearPath)``, Theorem 23 of ``WeibullJointAFT`` too. None of the three is of ``random_effects="diagonal"``, a link on the slope or the area alone, a lag, a path with one varying parameter, several failure modes,
an exponential path, or ``how="two-stage"``.

By Theorem 24 the sets of parameters with at least a given likelihood are not all bounded, on any data, and Lemma 1 can give a best answer only by way of the likelihoods at the threshold: that some
member of the model is above every one of them.

**What is not closed.** *That there is a best answer is proven for no data.* These are the ways out that were found by hand, over which the likelihood does not go to 0, or is not known to, with a proportional hazard. The list is
not shown to be complete.

1. *The threshold,* :math:`\zeta \to \pm \infty` *with* :math:`\beta / |\zeta| \to \rho \ge 0`. For one law of the paths Theorem 24 shows that the likelihood stays above 0. That it has a finite limit while that law stays regular is *not proven* here. Whether a member is higher
   depends on the data, and is a comparison of two integrals: no rule in terms of the records was found.
2. *The threshold, with paths that gather in one point* (Theorems 22, 23 and 25). *Open* where :math:`2 k \le n` and some item failed before :math:`T_0` as well. The bound of Theorem 22 goes to 0 then
   (for :math:`2 k = n` it does not grow), but it is a bound from below.
3. *The marker's scatter goes to 0 as* :math:`\zeta` *grows, their product held.* The marker then tells nothing, and the hazard has a random level and slope of its own. Its likelihood was not worked out.
4. :math:`\beta \to \infty` *faster than* :math:`\zeta`: every failure at one age (Theorem 19 b). With failures at two ages or more a noise :math:`\sigma \to 0` or a :math:`\mathcal D` that becomes singular at the same time was not
   ruled out.
5. :math:`\sigma \to 0`, *or* :math:`\sigma \to \infty`, *or* :math:`\mathcal D \to \infty`, *with the lifetime's parameters bounded:* closed, for the data of Theorem 20. *Together with* 1 to 4: *open*, as Lemma 7 has no form in which :math:`\zeta` and
   :math:`\beta` are free. That is the missing step: a bound on a failure's density, over the paths that the readings allow, which holds for every :math:`\zeta` and :math:`\beta`.
6. *The level of the hazard, or its covariates' coefficients, alone:* the two ways of Theorem 19 (a).

With :math:`a` and :math:`b` not correlated the paths can gather in one point at :math:`T_0 > 0` only if they hardly vary at all, and the proofs of Theorems 22, 23 and 25 do not hold. A clock that the marker speeds up has no term :math:`\log t`, and the proofs of Theorems 22 and 25 do
not hold for it.

**Peaks, convergence:** *not known.* No bound is proven, and no data are shown to have two.

**The fit in hand.** *No ceiling is proven, and none of* :math:`10^{-6}` *can be with the likelihood as it is computed.* What is known is a number
:math:`\tilde \ell(\theta)` from a rule of integration, whose error is estimated by the difference of two rules and not bounded. What would follow from a bound:

**Theorem 21.** *Let* :math:`|\tilde \ell - \log L| \le \epsilon` *on a closed ball around the fit, and* :math:`\tilde \ell < \tilde \ell(\text{fit}) - 2 \epsilon`
*on its whole boundary. Then* :math:`\log L` *has a peak inside.*

*Proof.* On the boundary :math:`\log L \le \tilde \ell + \epsilon < \tilde \ell(\text{fit}) - \epsilon \le \log L(\text{fit})`. So the highest value of
:math:`\log L` on the ball, which is closed and bounded, is inside. :math:`\blacksquare`

For a log-likelihood that falls as :math:`\frac12 x^2` in standard errors the ball has the radius :math:`2 \sqrt \epsilon`. *Not proven, for any fit:* a value of
:math:`\epsilon`, and that :math:`\tilde \ell` is lower on the whole boundary and not only where it was worked out.

What is open
------------

- *Known here and not used by the code*, which says "not known": a gamma process with a stress, where increments of 0 speak against a clock on which the others are noise-free; a
  Wiener process in the tie of Theorem 8 with several covariates, or with one where no better clock was found.
- Gamma process: the number of peaks with increments of 0; a ceiling with increments of 0 and a stress; all of ``gauge=``.
- Wiener process: the most peaks with several covariates.
- Destructive degradation: a Weibull or LogLogistic response with no exact reading, or with readings at the first or last time that are all known only to be at most a value, where Theorem 26 (d) leaves a
  comparison: with four times or more, and with three for a LogLogistic response with :math:`\hat b \le 1`; its peaks with three times or more; every other response.
- Paths: Gompertz; whether two peaks do happen for Michaelis-Menten and the offset exponential.
- The population of paths: peaks, convergence, the fit in hand; all four with paths that are not linear, a stress on some of their parameters only, or on the clock.
- Joint models: existence over all parameters but for the data of Theorems 18, 19, 22, 23 and 25, which have no best answer; peaks, convergence and the fit in hand.
- That the covers always end, and that the library's functions are as exact as is assumed.
