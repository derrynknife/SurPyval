:orphan:

The Beta4 Over Its Two Ends
===========================

*In plain words.* A ``Beta4`` has two shapes and the two ends of its support. For failures at known ages, once the ends are given the best shapes are one exact solve. So all that is hard about the likelihood is a surface over two numbers. This page says what that surface is (Theorems 1 and 2), where it can be flat (Theorems 3 and 4), and how the likelihood-ratio
region stands on it (Theorem 5). That is what the package's quick likelihood-ratio bounds of a ``Beta4`` rest on, and the last section says what of them is proven and what is only checked. Theorem 1 is well known, an exponential family; nothing here is claimed as new.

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

What a quick bound rests on
---------------------------

The package's likelihood-ratio bound of a function of a ``Beta4`` is the extreme over the piece of the region at the estimate, with the ends no nearer to a failure than the ridge before the part without limit. (Where the level is past that ridge the region goes on to that part, and the package says so in a warning.) A place that meets the four conditions need not be the *furthest*: a connected region
can have several places that do, and a check of one of them passes at each. By Theorem 5 they can be told apart over two numbers.

*What is done.* The ages are first put in units of their range. :math:`P` is worked out on a grid of 160 by 160 pairs of ends over the box, up to 1000 ranges of the data away, and then twice more over the part that :math:`Q` takes. That is cheap: :math:`\log(x - a)` has a mean for each :math:`a` alone and :math:`\log(b - x)` for each :math:`b`. On 40 by 40 pairs of :math:`Q`,
and on 400 of each edge of the box, the edge of :math:`K(a, b)` is found in 24 directions, and :math:`g` there. At every pair of the fine grid in :math:`Q` :math:`g` is worked out at the best shapes, and how much further it comes within the level by its slopes there: by :math:`\sqrt{2 (P - L) \, d' H^{-1} d}`, with :math:`d` the slopes of :math:`g` in the shapes and
:math:`H` minus the second slopes of :math:`\ell`. In a thin part of :math:`Q` the shapes are few and this is close. From each place at which :math:`g` is higher than at its eight neighbours, on either grid, and comes near the furthest found, the four conditions are solved by Newton's steps.

*What is proven.* That the extreme is over :math:`Q` of the extreme on the edge of :math:`K`; that at the place found the conditions hold, as far as rounding allows.

*What is checked, and not proven.* That the place is the furthest: the function is higher there than at every point of the 40 by 40, than at every other place solved for, and than at the furthest place with an end held at an edge of the box: that is solved for too, wherever the points on the edge come near. And that :math:`Q` is laid out right: the fine grid has no second piece of :math:`\{P \ge L\}`. What could be missed is a rise between
the points of the fine grid that shows at none of them, in a part of :math:`Q` that comes near no edge.

*How far a proof got.* As the piece is connected, a function does not pass a value :math:`c` on it if :math:`\ell < L` wherever :math:`g = c` and the ends are in the box. That can be shown with cells, each with a ceiling for :math:`\ell`. For a shape, and for the survival or a quantile where one end is given or both, it was shown at 1e-6 of the distance past the place found
for 266 ends of 268, most of them in under a second. For the survival with no end given it was shown for 7 of 27, and took 14 seconds or more. It is not part of the package.

*When it is not used.* If any of these checks fails, or the fit is not at a place as in Theorem 3, or the furthest place is at an edge of the box (at the ridge, or with an end on its way to infinity), or a unit is not a failure at a known age, or there is a window. For a parameter, also where the ridge is no higher than 1.05 times the critical value. Then the package searches as it does for other families.

*Seen, and not proven.* That there is one ordinary peak at most. In 1260 samples of 20 to 1000 failures from six Betas there was never a second.
