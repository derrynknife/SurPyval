:orphan:

The Beta4 Over Its Two Ends
===========================

*In plain words.* A ``Beta4`` has two shapes and the two ends of its support. For failures at known ages, once the ends are given the best shapes are one exact solve. So all that is hard about the likelihood is a surface over two numbers. This page says what that surface is (Theorems 1 and 2), where it can be flat (Theorems 3 and 4), and how the likelihood-ratio
region stands on it (Theorem 5). Theorem 1 is well known, an exponential family; nothing here is claimed as new.

The setting
-----------

Failures at the ages :math:`x_i` with the counts :math:`n_i > 0`, :math:`n` in all, at two different ages at least; :math:`x_1` is the first and :math:`x_m` the last. The ends are :math:`a < x_1` and :math:`b > x_m`, :math:`w = b - a`, :math:`y_i = (x_i - a) / w`. A mean is over the failures, by their counts. With the
means :math:`s` of :math:`\log y` and :math:`t` of :math:`\log (1 - y)` the log-likelihood is

.. math:: \ell = n \left[ (\alpha - 1) s + (\beta - 1) t - \log B(\alpha, \beta) - \log w \right] .

:math:`\psi` is the slope of :math:`\log \Gamma`.

The shapes, given the ends
--------------------------

**Theorem 1.** *With* :math:`a` *and* :math:`b` *given* :math:`\ell` *is strictly concave in* :math:`(\alpha, \beta)` *and has one highest point, the only root of*

.. math:: \psi(\alpha) - \psi(\alpha + \beta) = s , \qquad \psi(\beta) - \psi(\alpha + \beta) = t .

*Both roots rise with* :math:`s` *and with* :math:`t`. *They have slopes of every order in* :math:`(a, b)`. *The shapes with* :math:`\ell \ge L` *are, for each* :math:`L`, *a closed, bounded and convex set, or none.*

*Proof.* That it is strictly concave, and that there is a highest point, are Theorems 7 and 2 of :doc:`gamma_beta_gompertz` (the :math:`y_i` are not all the same, so no age explains every row). By the proof of the second :math:`\ell \to -\infty` on every way out of the quadrant, which gives the last sentence. The matrix of second slopes of :math:`\log B` is

.. math:: \begin{pmatrix} \psi'(\alpha) - c & - c \\ - c & \psi'(\beta) - c \end{pmatrix} , \qquad c = \psi'(\alpha + \beta) > 0 ,

positive definite. The root is a smooth function of :math:`(s, t)`, and its slopes are the inverse of this matrix, whose entries are :math:`\psi'(\beta) - c`, :math:`\psi'(\alpha) - c` and twice :math:`c`, over the determinant: all above 0. :math:`\blacksquare`

The surface over the ends
-------------------------

Let :math:`P(a, b)` be :math:`\ell` with the best shapes for those ends.

**Theorem 2.** *With* :math:`m_1` *the mean of* :math:`1 / (x - a)`, :math:`m_2` *that of* :math:`1 / (b - x)`, *and the best shapes,*

.. math:: \frac{1}{n} \frac{\partial P}{\partial a} = - (\alpha - 1) m_1 + \frac{\alpha + \beta - 1}{w} , \qquad \frac{1}{n} \frac{\partial P}{\partial b} = (\beta - 1) m_2 - \frac{\alpha + \beta - 1}{w} .

*Proof.* The slopes of :math:`\ell` in the shapes are 0 at the best ones, so those of :math:`P` are those of :math:`\ell` with the shapes held: :math:`n s = \sum n_i \log(x_i - a) - n \log w`, and :math:`t` in the same way. :math:`\blacksquare`

:math:`P` goes to infinity as :math:`a \to x_1` and as :math:`b \to x_m` (Theorem 14 of :doc:`larger_families`). So it has no highest point. An *ordinary peak* is a place that is higher than all near it.

**Theorem 3.** *At every place where all four slopes of* :math:`\ell` *are 0 both shapes are above 1. With the harmonic means* :math:`h_1 = 1 / (w m_1)` *of* :math:`y` *and* :math:`h_2 = 1 / (w m_2)` *of* :math:`1 - y`, *and* :math:`h = h_1 + h_2`,

.. math:: \alpha = 1 + \frac{h_1}{1 - h} , \qquad \beta = 1 + \frac{h_2}{1 - h} .

*Proof.* By Theorem 2 :math:`\alpha - 1 = (\alpha + \beta - 1) h_1` and :math:`\beta - 1 = (\alpha + \beta - 1) h_2`. Added, :math:`(\alpha + \beta)(1 - h) = 2 - h`. A harmonic mean is less than the mean where two values differ, so :math:`0 < h < 1`. So :math:`\alpha + \beta - 1 = 1 / (1 - h)`. :math:`\blacksquare`

So a fit with a shape of 1 or less is at no peak. It is where a search stopped on its way to an end on a failure.

With one end given, say :math:`a`, only the second equation is left, and :math:`\beta - 1 = \alpha h_2 / (1 - h_2) > 0`: the shape at the free end is above 1.

**Theorem 4.** *At such a place, with* :math:`n_1` *the count of the failures at* :math:`x_1`,

.. math:: \log \frac{x_1 - a}{w} > - \frac{n}{n_1} \left[ \psi(1 + \beta) - \psi(1) \right] ,

*and the same at the other end.*

*Proof.* :math:`\psi(\alpha) - \psi(\alpha + \beta)` rises with :math:`\alpha`, as :math:`\psi'` falls. So by Theorem 3 :math:`s > \psi(1) - \psi(1 + \beta)`. And :math:`n s \le n_1 \log y_1`, as no :math:`\log y` is above 0. :math:`\blacksquare`

The likelihood region
---------------------

Let :math:`L` be a level, and :math:`A` a box of ends: :math:`a_0 \le a \le a_1 < x_1` and :math:`x_m < b_1 \le b \le b_0`. The *region* is the set of the four numbers with :math:`\ell \ge L` and the ends in :math:`A`, and its *piece* at an estimate in it is the largest connected part of it that holds the estimate.

**Theorem 5.** *Let* :math:`Q` *be the largest connected part of* :math:`\{(a, b) \in A : P(a, b) \ge L\}` *that holds the ends of the estimate, and* :math:`K(a, b)` *the shapes with* :math:`\ell \ge L` *at given ends. The piece is the set of all* :math:`(\alpha, \beta, a, b)` *with* :math:`(a, b)` *in* :math:`Q` *and* :math:`(\alpha, \beta)`
*in* :math:`K(a, b)`. *It is closed and bounded, so that a continuous function* :math:`g` *has a highest value on it, and this is the highest over* :math:`Q` *of the highest over* :math:`K(a, b)`. *If* :math:`g` *has a slope above 0 in* :math:`\alpha` *everywhere, or in* :math:`\beta`, *or below 0, every such place has* :math:`\ell = L`.

*Proof.* Call the set :math:`R`. It is connected: by Theorem 1 the best shapes move with the ends without a jump, so the places over :math:`Q` with the best shapes are connected, and each other place of :math:`R` is joined to one of them by a straight line in its convex :math:`K(a, b)`. And a connected part of the region that holds the estimate has ends that are a connected
set, on which :math:`P \ge L`: they are in :math:`Q`. :math:`Q` is closed and bounded, as :math:`P` is continuous. Over the closed and bounded :math:`A` the best shapes stay in a closed and bounded part of the quadrant. Take a circle of one small radius :math:`\rho` about each. By Theorem 1 :math:`\ell` is lower on it than at its middle by some :math:`d > 0`, the same for all of
:math:`A`, and as it is concave it falls by at least :math:`d r / \rho` at each distance :math:`r > \rho`. So all :math:`K(a, b)` are in one bounded set. And they are above some number above 0, as :math:`- \log B \to - \infty` where a shape goes to 0 and the other is bounded. So :math:`R` is closed and bounded. Where :math:`\ell > L` the shape can be moved either way and the place stays in the region, and in the piece. :math:`\blacksquare`

The survival at an age inside the support rises with :math:`\alpha` and falls with :math:`\beta`: the density at a larger :math:`\alpha` over that at a smaller is a number times a power of :math:`y` that rises, so it gives more to every range up to the end. So do the quantiles. And each shape is such a function itself.

**The furthest place has four conditions.** If it is inside :math:`A`, not at an edge, and is not itself a place where all four slopes of :math:`\ell` are 0, the slopes of :math:`g` there are a number :math:`1 / \lambda > 0` times those of :math:`- \ell`, and :math:`\ell = L`.

*Seen, and not proven.* That there is one ordinary peak at most. In 1260 samples of 20 to 1000 failures from six Betas there was never a second.
