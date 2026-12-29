:orphan:

The Peaks of a Logistic and a LogLogistic on Truncated Data
===========================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* For most families there is one best scale at each shape, and all peaks of the
likelihood lie on one curve (``counting_peaks``). For a LogLogistic with several ages of entry that is
false: at one shape there can be several best scales. This page counts them. There are no more than the
data allow by a simple rule: go through the ages in order, and count how often failures and entries
take turns. So a search can follow *every* best scale, and it knows when there is only one. And whether the
highest peak found is the best answer of all can be proven, for one set of data, by a ceiling over all
members (Theorems 4 to 8).

Other pages are named here by their files in ``docs/proofs``. Not all of them are merged at the time
of writing.

The likelihood
--------------

:math:`y` is the age for the Logistic, and its log for the LogLogistic. A member is :math:`z = b y -
a`, :math:`b > 0`, with the chance :math:`F = 1 / (1 + e^{-z})` of a failure by :math:`y`. For a Logistic
:math:`b = 1 / \sigma` and :math:`a = \mu / \sigma`; for a LogLogistic :math:`b = \beta` and :math:`a = \beta
\log \alpha`. A row has a range from :math:`p` to :math:`q`, a window from :math:`l` to :math:`r` with
:math:`l \le p \le q \le r`, and a weight :math:`n > 0`. An end can be infinite. A failure at a known age has :math:`p = q`.

With :math:`s(t) = \log(1 + e^t)`, and terms with an infinite end left out,

.. math::
    :label: range

    \log \left[ F(q) - F(p) \right] = - s(a - b q) - s(b p - a) + \log(1 - e^{-b (q - p)}) ,

the last term only where both ends are finite. *Proof.* With :math:`E = e^{b y}` and :math:`m = e^a`, :math:`F = E / (m +
E)`, and :math:`F(q) - F(p) = m (E_q - E_p) / ((m + E_q)(m + E_p)) = F(q) \, (1 - F(p)) \, (1 - E_p / E_q)`. An infinite end is the
limit. For a failure at a known age the density is :math:`b F (1 - F)`, so :math:`\log b` takes the place of the last
term. :math:`\blacksquare`

For an age :math:`y_j`, :math:`j = 1, \ldots, J`, in rising order, let

- :math:`c_j` be the weight of the ends of ranges at :math:`y_j` less that of the ends of windows there (a failure
  at a known age has two ends at its age), and
- :math:`v_j` the same for the ends :math:`p` and :math:`l` alone.

As :math:`s(t) = t + s(-t)`, the log-likelihood is, but for terms without :math:`a`,

.. math:: \ell = V a - \sum_j c_j \, s(a - b y_j) + \ldots , \qquad V = \sum_j v_j ,

and with :math:`E_j = e^{b y_j}`

.. math::
    :label: slope

    \ell_a = V - \sum_j c_j \frac{m}{m + E_j} = m \left[ \frac{V}{m + 0} - \sum_j \frac{c_j}{m + E_j} \right] .

How many best scales there are at one shape
-------------------------------------------

**Lemma 1.** *Let* :math:`0 \le e_1 < \ldots < e_K`, :math:`g_1, \ldots, g_K` *not 0, and* :math:`k \ge 1` *a whole number. Then*
:math:`h_k(m) = \sum_i g_i (m + e_i)^{-k}` *has on* :math:`m > 0` *no more zeros, each counted as often as it is one, than*
:math:`g_1, \ldots, g_K` *has changes of sign.*

*Proof.* By induction on the number :math:`S` of changes, for all :math:`k` at once. With :math:`S = 0` all terms have one sign
and there is no zero. With :math:`S \ge 1` let :math:`g_i` and :math:`g_{i+1}` have different signs, and take an :math:`e` between
:math:`e_i` and :math:`e_{i+1}`. :math:`f(m) = (m + e)^k h_k(m)` has the zeros of :math:`h_k`. As

.. math:: \frac{d}{dm} \left( \frac{m + e}{m + e_i} \right)^k = k \, (m + e)^{k - 1} \frac{e_i - e}{(m + e_i)^{k + 1}} ,

:math:`f'(m) = k (m + e)^{k - 1} \sum_i g_i (e_i - e) (m + e_i)^{-(k + 1)}`. The numbers :math:`g_i (e_i - e)` have the signs of :math:`-g_i` up to
:math:`i` and of :math:`g_i` after it, so one change of sign fewer. So :math:`f'` has at most :math:`S - 1` zeros, and by Rolle's theorem
:math:`f` has at most :math:`S`. :math:`\blacksquare`

**Theorem 1.** *Let* :math:`S` *be the number of changes of sign in* :math:`V, -c_1, \ldots, -c_J`, *numbers that are 0 left
out. (a) At every* :math:`b` *there are at most* :math:`S` *zeros of the slope* :math:`\ell_a`, *or it is 0 at every* :math:`a`, *and at most* :math:`(S + 1) / 2` *best*
:math:`a`. *(b) With* :math:`S = 1` *and the numbers first above 0 and then below, there is at each* :math:`b` *one best* :math:`a`, *and*
:math:`\ell` *rises strictly up to it and falls strictly after it, or* :math:`\ell` *is strictly monotone in* :math:`a`. *This is the hypothesis (H) of* ``counting_peaks``: *all peaks are on one curve.*
*(c) With* :math:`S = 0`, *or* :math:`S = 1` *and the numbers first below 0, there is no peak, at any* :math:`b`.

*(In (c), if all the numbers are 0* :math:`\ell` *does not depend on* :math:`a`: *there can be highest points, a whole line of them, but no peak, which is higher than every point near it.)*

*Proof.* (a) :math:`\ell_a / m` in :eq:`slope` is :math:`h_1` with :math:`e = 0` for :math:`V` and :math:`e = E_j` for :math:`-c_j`, in rising order at every
:math:`b > 0`. If all numbers are 0 so is the slope. Otherwise use Lemma 1. Between two best :math:`a` next to one another the slope goes from below 0 to above
it, and has a zero there that is neither. So :math:`k` best ones need :math:`2 k - 1` zeros. (b), (c) With :math:`S = 1` take :math:`e` between
the two that differ, as in the proof of the lemma: every :math:`g_i (e_i - e)` is at most 0 if the signs go from above to below, and one is not
0. So :math:`(m + e) h_1` falls strictly: it has one zero, at which it goes from above to below, or none. In the other order it rises strictly, and
a zero is a lowest point. At a peak of :math:`\ell` the slope in :math:`a` is 0 and :math:`a` a best one. :math:`\blacksquare`

*Read on the data.* Entries (:math:`l`), ends of windows (:math:`r`) count for a rise, failures and running units (:math:`p`, :math:`q`)
for a fall. If every unit entered before the first failure and the first unit left, whatever the ages of entry, and no window has an end,
:math:`S` is at most 1: one curve, or no peak. (It is 0 for units found failed alone, all watched from the start.) Two peaks at one shape need an entry (or the end of a window) *after* the end of a range.

**Theorem 2.** *The number* :math:`(S + 1) / 2` *is reached: for every* :math:`K` *there are failures at known ages with late entry, with* :math:`S =
2 K - 1` *and* :math:`K` *best* :math:`a` *at* :math:`b = 1`.

*Proof.* Let :math:`n_i` failures be at :math:`y = (2 i + 1) D`, seen from :math:`2 i D`, :math:`i = 1, \ldots, K`, with :math:`n_1 = 1` and
:math:`n_{i + 1} > n_1 + \ldots + n_i`. :math:`V = \sum (n_i - n_i) = 0`, and the ages in order have :math:`-c = n_1, -2 n_1, n_2, -2 n_2, \ldots`, so
:math:`S = 2 K - 1`. At :math:`b = 1` and :math:`D \to \infty` every :math:`m / (m + E_j)` with :math:`a = u D` tends to 1 for :math:`y_j < u D` and to
0 for :math:`y_j > u D`. So for :math:`u = 2 i + \frac12` the slope tends to :math:`n_i - (n_1 + \ldots + n_{i - 1}) > 0`, and for :math:`u = 2 i + \frac32` to
:math:`-(n_1 + \ldots + n_i) < 0`. For a large :math:`D` there is a best :math:`a` between the two, for each :math:`i`. :math:`\blacksquare`

*So many at one shape are not as many peaks:* a best scale at one shape can be higher at another one. For peaks of the likelihood itself see ``truncated``, Theorem 10
(any number of them, through windows with two ends) and the example below.

The curves
----------

**Theorem 3.** *(a) If* :math:`(b, a)` *is a peak, a is a zero of* :math:`\ell_a` *at* :math:`b`. *(b) Let* :math:`\ell_a = 0 > \ell_{aa}` *at* :math:`(b_0, a_0)`. *Then
near it the zeros of* :math:`\ell_a` *are one curve* :math:`a(b)`, *analytic, with the slope* :math:`- \ell_{ab} / \ell_{aa}`, *and* :math:`(b_0, a_0)` *is a peak of*
:math:`\ell` *if and only if* :math:`b_0` *is one of* :math:`\ell(b, a(b))`.

*Proof.* (a) :math:`\ell` is smooth. (b) The curve is the theorem on implicit functions. In a small neighbourhood :math:`\ell_{aa} < 0`, so :math:`\ell(b, \cdot)` is
highest there at :math:`a(b)` and nowhere else. The rest is the proof of ``counting_peaks``, Theorem 1 (b). :math:`\blacksquare`

So the peaks at which :math:`\ell_{aa} < 0` are humps of curves over :math:`b`, and at each :math:`b` there are at most :math:`(S + 1) / 2` such curves. A curve can start and end, where :math:`\ell_a = \ell_{aa} = 0`, so there can be
more of them in all. A peak with :math:`\ell_{aa} = 0` is on none of them; the search below does not look for one.

What a fit does
---------------

``fitters/_logistic_peaks.py``. For a grid of :math:`b`, between two of them given by Theorems 5 and 6 where they give one, every sign change of :math:`\ell_a` is looked for: with :math:`S \le 1` between the two ends of a long
stretch, as Theorem 1 (b) leaves one, and otherwise on a grid of :math:`a` with half the unit of the law for its step. Each best :math:`a` keeps the stretch between the
two lowest points about it, its hill. One that is no lower than the same hill at the :math:`b` next to it, on both sides, is climbed from, in :math:`b` and :math:`a` at
once, with :math:`a` measured from its own place. What the climbs reach is a peak if the matrix of second derivatives is negative definite there by more than rounding and Newton's step is next to 0.

*This is a search and not a proof* (that is the next section). It can miss a hump between two points of its grids, and of more than 150 different ages one that shows only with all of them apart. Peaks 50 and more below some member are not looked for.

*Example.* Ten failures at 15 seen from 10, and one at 4 seen from 1. :math:`c = -1, 2, -10, 20` at the ages 1, 4, 10, 15 and :math:`V = 0`, so :math:`S = 3`: at most two best
scales at a shape. The peaks found of the LogLogistic:

.. list-table::
   :header-rows: 1

   * - :math:`\alpha`
     - :math:`\beta`
     - Log-likelihood
   * - 14.029
     - 6.271
     - -29.3110
   * - 5.629
     - 2.769
     - -29.5142

**Where nothing is looked for.** Failures at known ages and units still running that were all seen from one age (or from the start) have at most one point with a slope of zero (``truncated``, Theorem
7a). The law is its own mirror image, so the same is true of failures at known ages and units found failed, all of which are in the data because they failed by one age. The fit does not look for another
peak there. It proves its answer by the ceiling below all the same.

A ceiling over all members
--------------------------

The ages are measured from a place :math:`y_*` of one's choice, with :math:`a - b y_*` for :math:`a`. That leaves every
:math:`a - b y_j` as it is. Write the log-likelihood out, with :math:`L(t) = \log(1 - e^{-t})`, :math:`N` the weight of the failures at known ages, the
ranges (of the weight :math:`m`, with a length :math:`d > 0`) and the windows (:math:`w`, :math:`e`) that have two finite ends, and :math:`V_1 = \sum v_j y_j`:

.. math::
    :label: whole

    \ell = N \log b + \sum m L(b d) - \sum w L(b e) + V a - b V_1 - \sum_j c_j \, s(a - b y_j) + \text{const} .

Let :math:`c^+` and :math:`c^-` be the :math:`c_j` above 0, and the size of those below. :math:`s` is convex. :math:`L` is concave and rises, with :math:`L'' (t) = -1 / (4 \sinh^2(t / 2))`.

A row whose window has a finite start has a range with one, and the like for the ends. So :math:`V \ge 0`, :math:`C = \sum c_j \ge V`, and :math:`K = N + \sum m - \sum w \ge 0`.

**Theorem 4.** *Let* :math:`|b - b_0| \le h < b_0` *and* :math:`|a - a_0| \le k` *on a box. (a) Let* :math:`f = N \log b + \sum m L(b d) + V a - b V_1 - \sum c^+_j s(a - b y_j)` *and*
:math:`g = - \sum w L(b e) + \sum c^-_j s(a - b y_j)`. *On the box* :math:`\ell` *is at most the highest value, at its four corners, of the tangent plane of* :math:`f` *at the middle plus* :math:`g`, *and the constant.*
*(b) Let* :math:`P_j^-` *and* :math:`P_j^+` *be the lowest and the highest value of* :math:`S(1 - S)`, :math:`S(t) = 1 / (1 + e^{-t})`, *for* :math:`|t - (a_0 - b_0 y_j)| \le k + h |y_j|`, :math:`b_\pm = b_0 \pm h`, *and*

.. math::

    p &= \sum_j y_j^2 (c^-_j P^+_j - c^+_j P^-_j) - \frac{N}{b_+^2} + \sum \frac{w e^2}{4 \sinh^2(b_- e / 2)} - \sum \frac{m d^2}{4 \sinh^2(b_+ d / 2)} , \\
    r &= \sum_j (c^-_j P^+_j - c^+_j P^-_j) , \quad q = \sum_j c_j y_j \frac{P^+_j + P^-_j}{2} , \quad \omega = \sum_j |c_j y_j| \frac{P^+_j - P^-_j}{2} .

*On the box* :math:`\ell` *is at most* :math:`\ell(b_0, a_0) + \max \{ \nabla \ell \cdot x + \frac12 x' J x \}` *over* :math:`|x_1| \le h`, :math:`|x_2| \le k`, *with* :math:`J` *the matrix with* :math:`p + \omega k / h` *and* :math:`r + \omega h / k` *on its diagonal and* :math:`q`
*beside it.*

*Proof.* (a) :math:`f` is a sum of concave functions of linear ones, so it is below its tangent plane. :math:`g` is convex, and so is its sum with a plane, which on a box is highest at a corner.
(b) By Taylor's formula along the line from the middle to a point :math:`x` away, :math:`\ell = \ell(b_0, a_0) + \nabla \ell \cdot x + \frac12 x' H x`, with :math:`H` the second derivatives at a point between, which is in the box.
From :eq:`whole`, :math:`\ell_{aa} = - \sum c_j P_j`, :math:`\ell_{ab} = \sum c_j y_j P_j` and :math:`\ell_{bb} = - N / b^2 + \sum m d^2 L''(b d) - \sum w e^2 L''(b e) - \sum c_j y_j^2 P_j`, with :math:`P_j = S (1 - S)` at :math:`a - b y_j`, which is between :math:`P_j^-` and
:math:`P_j^+`. :math:`\sinh` rises. So :math:`\ell_{bb} \le p`, :math:`\ell_{aa} \le r` and :math:`|\ell_{ab} - q| \le \omega`, and :math:`2 \omega |x_1 x_2| \le \omega (x_1^2 k / h + x_2^2 h / k)`. :math:`\blacksquare`

(:math:`S (1 - S)` falls with :math:`|t|`, so :math:`P^\pm_j` are at known points. The highest value of a parabola on a rectangle is inside, if it bends down every way and its top is there, or on an edge, where it is one of one number.)

**Theorem 5.** (Small :math:`b`.) *For* :math:`0 < b \le b_0 \le 1` *and every* :math:`a`

.. math::

    \ell \le K \log b_0 + \sum m \log d - \sum w \log e + V \log \frac{V}{C} + (C - V) \log \frac{C - V}{C}
    + b_0 \Big[ \tfrac12 \sum w e + |V_1| + \sum_j |c_j y_j| \Big] + \text{const} ,

*with* :math:`0 \log 0 = 0`, *and 0 for the two terms with* :math:`C` *if* :math:`C = 0`.

*Proof.* :math:`1 - e^{-t} \le t`, and :math:`(1 - e^{-t}) / t = e^{-t/2} \sinh(t / 2) / (t / 2) \ge e^{-t / 2}`. So :math:`L(b d) \le \log b + \log d` and :math:`-L(b e) \le - \log b - \log e + b e / 2`. The slope of :math:`s` is between 0 and 1, so :math:`-\sum c_j s(a - b y_j)
\le - C s(a) + b \sum |c_j y_j|`. :math:`V a - C s(a)` is concave, with the slope 0 where :math:`S(a) = V / C`, and its highest value or its limit is the one given. The sum has :math:`K \log b` and a term that rises with :math:`b`,
and :math:`K \ge 0`. :math:`\blacksquare`

**Theorem 6.** (Large :math:`b`.) *Let* :math:`T(u) = V u - V_1 - \sum c_j \max(u - y_j, 0)` *and* :math:`\tau` *the highest of* :math:`T(y_1), \ldots, T(y_J)`. *If* :math:`\tau < 0`, :math:`b_1 > 0` *and* :math:`b_1 \ge N / |\tau|`, *for* :math:`b \ge b_1` *and every* :math:`a`

.. math:: \ell \le N \log b_1 + b_1 \tau + \log 2 \sum c^-_j - \sum w L(b_1 e) + \text{const} .

*Proof.* :math:`\max(t, 0) \le s(t) \le \max(t, 0) + \log 2`. With :math:`a = b u` the terms with :math:`a` and :math:`V_1` are at most :math:`b T(u) + \log 2 \sum c_j^-`. :math:`T` is linear between the ages, with the slope :math:`V \ge 0` before them and :math:`V - C \le 0` after them, so
:math:`T \le \tau`. :math:`L \le 0` for the ranges. :math:`N \log b + b \tau` falls for :math:`b \ge N / |\tau|`, and so does :math:`-L(b e)`. :math:`\blacksquare`

(:math:`T(u)` is the sum over the rows of how fast the chance of each falls as the law gathers at :math:`u`. It is 0 for a row that a failure at :math:`u` explains. So :math:`\tau < 0` unless one age explains every row.)

**Theorem 7.** (Beside the boxes.) *Let* :math:`|b - b_0| \le h < b_0`, :math:`A > 0`, *and* :math:`a \le b y_1 - A` *or* :math:`a \ge b y_J + A`. *Let* :math:`f_1` *be the tangent of* :math:`N \log b + \sum m L(b d)` *at* :math:`b_0`. *Then* :math:`\ell` *is at most the highest value at*
:math:`b = b_0 \pm h` *of*

.. math::

    f_1(b) - \sum w L(b e) + e^{-A} \sum c_j^- + \text{const} + \begin{cases} V (b y_1 - A) - b V_1 & \text{below,} \\ - (C - V) (b y_J + A) + b \big( \sum c_j y_j - V_1 \big) & \text{above.} \end{cases}

*Proof.* Below, every :math:`t = a - b y_j \le -A`, and :math:`0 \le s(t) \le e^t`, so :math:`- \sum c_j s \le e^{-A} \sum c_j^-`; and :math:`V a \le V (b y_1 - A)`. Above, :math:`s(t) = t + s(-t)` with :math:`t \ge A`, so :math:`- \sum c_j s \le - C a + b \sum c_j y_j + e^{-A} \sum c_j^-`, and
:math:`(V - C) a \le (V - C)(b y_J + A)`. What is left is convex in :math:`b`, but for :math:`N \log b + \sum m L(b d)`, which is below its tangent. :math:`\blacksquare`

**Theorem 8.** *Let a fit have the log-likelihood* :math:`\ell_0`. *Let the bounds of Theorems 5 and 6 at some* :math:`b_0 < b_1` *be below* :math:`\ell_0`, *and that of Theorem 7 on strips that cover* :math:`[b_0, b_1]`, *with one* :math:`A`. *Let boxes cover all*
:math:`b_0 \le b \le b_1`, :math:`b y_1 - A \le a \le b y_J + A`, *each with one of the two bounds of Theorem 4 below* :math:`\ell_0 + \epsilon`. *Then there is a best answer, and no member is* :math:`\epsilon` *or more above the fit.*

*Proof.* Every member is in one of the parts, so none is as high as :math:`\ell_0 + \epsilon`. Those outside the closed and bounded set :math:`b_0 \le b \le b_1`, :math:`b y_1 - A \le a \le b y_J + A` are below :math:`\ell_0`, so the fit is in it. :math:`\ell` is continuous, and has a highest value on it.
:math:`\blacksquare`

*Ages that cancel.* An age with :math:`c_j = 0` can be left out in Theorems 6 to 8: it adds nothing to :math:`\ell` where :math:`v_j` is 0 too, or else only to :math:`V` and :math:`V_1`. So :math:`y_1` and :math:`y_J` can be the first and the last age with :math:`c_j \ne 0`, and
:math:`\tau` the highest of :math:`T` at such ages, as the proofs use the ages only through :math:`c_j`.

*In the fit* (``fitters/_logistic_ceiling.py``). An age with :math:`c_j = v_j = 0` is left out, and the ages are divided by their stretch, which changes :math:`\ell` by a number that is the same for all members. :math:`\epsilon = 10^{-6}`, and :math:`y_*` is the fit's own place. A box that is not settled is cut in two. For a few hundred samples of all kinds of rows 250 to 700 boxes were enough in most, for ten different ages
as for a thousand; with very unequal weights, or ages close together, it can take some thousands. A fit that ends a little short of its peak, as one to very many units can, is taken up to it first. A fit does it at once for up to about 1,000 different ages, and often for some thousands, and ``maximum_check()`` for more.

*It rests on a computation* in ordinary double precision. The ages, as the computer has them, are the data; the rounding of their logs is in the allowance. To every bound two things are added. One is a share of the sum of the sizes of its terms,
:math:`4 \cdot 10^{-15}` and a little more for each age, as a long sum can lose more. In 1,200 members, against 40 digits, the value was off by at most :math:`2 \cdot 10^{-16}` of that sum. The other is for the :math:`y_j`: one that is off by :math:`\delta` moves the value by at most
:math:`b \delta \max(|v_j|, |c_j - v_j|)`, and :math:`\delta` is taken as a unit in the last digit of the log and one of :math:`y_j`. The lengths :math:`d` and :math:`e` are taken from the ages themselves, and not from two rounded logs. The first of the two is an estimate, far above what is seen, and not a proof of
the rounding. Weights that differ from 0 by less than :math:`10^{-12}` of all units are taken for sums that cancel, and as 0. With some :math:`10^5` units and a large :math:`b` the allowance is more than the :math:`10^{-6}` to be shown. Then nothing is proven, and ``maximum_check()`` says that there are too few digits.

*Where it ends without an answer:* the best simpler law (a power law in the windows, or a law spread out over all ages) is next to as high as the fit. Then :math:`A` or the box of a small :math:`b` has no end.

Open
----

- A bound for the number of peaks by :math:`S`, or by the number of rows. Theorem 1 bounds how many curves there are at each :math:`b`, not in all, nor the humps on each.
- Whether one curve (:math:`S = 1`) with several ages of entry can have two humps.
- Whether all peaks are found. Theorem 8 shows that the highest is, not the others.
