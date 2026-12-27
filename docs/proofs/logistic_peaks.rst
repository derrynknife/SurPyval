:orphan:

The Peaks of a Logistic and a LogLogistic on Truncated Data
===========================================================

*In plain words.* For most families there is one best scale at each shape, and all peaks of the
likelihood lie on one curve (``counting_peaks``). For a LogLogistic with several ages of entry that is
false: at one shape there can be several best scales. This page counts them. There are no more than the
data allow by a simple rule: go through the ages in order, and count how often failures and entries
take turns. So a search can follow *every* best scale, and it knows when there is only one.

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

*Proof.* (a) :math:`\ell_a / m` in :eq:`slope` is :math:`h_1` with :math:`e = 0` for :math:`V` and :math:`e = E_j` for :math:`-c_j`, in rising order at every
:math:`b > 0`. If all numbers are 0 so is the slope. Otherwise use Lemma 1. Between two best :math:`a` next to one another the slope goes from below 0 to above
it, and has a zero there that is neither. So :math:`k` best ones need :math:`2 k - 1` zeros. (b), (c) With :math:`S = 1` take :math:`e` between
the two that differ, as in the proof of the lemma: every :math:`g_i (e_i - e)` is at most 0 if the signs go from above to below, and one is not
0. So :math:`(m + e) h_1` falls strictly: it has one zero, at which it goes from above to below, or none. In the other order it rises strictly, and
a zero is a lowest point. At a peak of :math:`\ell` the slope in :math:`a` is 0 and :math:`a` a best one. :math:`\blacksquare`

*Read on the data.* Entries (:math:`l`), ends of windows (:math:`r`) count for a rise, failures and running units (:math:`p`, :math:`q`)
for a fall. If every unit entered before the first failure and the first unit left, whatever the ages of entry, and no window has an end,
:math:`S = 1`: one curve. Two peaks at one shape need an entry (or the end of a window) *after* the end of a range.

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

So the peaks are the humps of at most :math:`(S + 1) / 2` curves over :math:`b`. The curves can start and end: where one does, :math:`\ell_a = \ell_{aa} = 0`.

What a fit does
---------------

``fitters/_logistic_peaks.py``. For a grid of :math:`b`, every sign change of :math:`\ell_a` is looked for: with :math:`S \le 1` between the two ends of a long
stretch, as Theorem 1 (b) leaves one, and otherwise on a grid of :math:`a` with half the unit of the law for its step. Each best :math:`a` keeps the stretch between the
two lowest points about it, its hill. One that is no lower than the same hill at the :math:`b` next to it, on both sides, is climbed from, in :math:`b` and :math:`a` at
once. What the climbs reach is a peak if the matrix of second derivatives is negative definite there by more than rounding and Newton's step is next to 0.

*This is a search and not a proof.* It can miss a hump between two points of its grids, and of more than 300 different ages one that shows only with all of them apart. The fit keeps the label "not proven".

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

**Where nothing is looked for.** Failures at known ages and units still running that were all seen from one age (or from the start) have one peak at most, on a
page of its own that is not merged at the time of writing. The law is its own mirror image, so the same is true of failures at known ages and units found failed, all of
which are in the data because they failed by one age. The fit does not search twice there.

Open
----

- A bound for the number of peaks by :math:`S`, or by the number of rows. Theorem 1 bounds the curves, not the humps on each.
- Whether one curve (:math:`S = 1`) with several ages of entry can have two humps.
- That the highest of the peaks found is the best answer, for one set of data: it needs a ceiling over all :math:`b` and :math:`a`.
