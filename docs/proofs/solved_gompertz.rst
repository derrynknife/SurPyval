:orphan:

The Best Gompertz Where There Are Several Peaks
===============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1 and 2; Theorem 1. In Lean with limits:
Theorem 2 (left out: where the best shape is: with the package's own ceilings it needs
``L > B^∞``, as on the first page). Everything else is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* A Gompertz has the hazard :math:`k e^{b y}` at the age :math:`y`. It rises for a shape :math:`b` above 0, falls for one below 0, where some units never fail, and is level at 0, where the law is the Exponential. The page ``solved_many_peaks`` solves for the best Weibull, Gumbel and GumbelLEV without a start, where only :math:`b > 0` is a member. Here it is shown that the same method serves for the Gompertz, with all shapes in one row: from :math:`- \infty` through 0 to :math:`\infty`. So the best
answer is the best of all, whether its hazard rises or falls. What is new is the end where the hazard falls ever faster (Lemma 2). The rest is what was proven there, read again for :math:`b \le 0`.

The page ``solved_many_peaks`` is called *the first page* here, ``counting_peaks`` *the counting page*, and ``truncated`` *the page on windows*. *Nothing here is claimed as new to the literature; none was looked up.*

The rows
--------

A row says that a unit failed between the ages :math:`p` and :math:`q`, or at :math:`p = q`, or was running at :math:`p` (:math:`q = \infty`), and is seen only if it failed between :math:`l` and :math:`r`. It has the weight :math:`n > 0`. A unit that was running at :math:`p` and is seen only if it failed by :math:`r < \infty` has :math:`q = r`. A life starts at the age 0, so **every window starts somewhere**: :math:`l \ge 0`, with 0 for a unit that did not enter late. *That is the one difference to the
first page that helps*: there is no stretch from :math:`- \infty`. The ages are moved and scaled so that :math:`|y| \le \frac12` for every finite end. That multiplies :math:`b` by a number above 0, and :math:`k` by one above 0 that hangs on :math:`b` only. Rows that say no more than their window (:math:`p = l`, :math:`q = r`) are left out.

For a stretch :math:`J` with two ends let :math:`E_J(b) = \int_J e^{b y} dy` and :math:`z_J = k E_J`. With :math:`z_0, z_1, z_2` those from :math:`l` to :math:`p`, from :math:`p` to :math:`q` and from :math:`l` to :math:`r` a row adds

.. math:: - z_0 + \log (1 - e^{-z_1}) - \log (1 - e^{-z_2}) , \quad \text{or} \quad - z_0 + \log k + b p - \log (1 - e^{-z_2}) \text{ at a known age,}

with the second term left out for :math:`q = \infty` and the last for :math:`r = \infty`. This holds for every :math:`b`. For :math:`b < 0` the hazard that is to come after an age is finite. A unit that uses it up never fails. It was running at every age, and a window without an end lets it through: so it is among those of :math:`q = \infty`, and of :math:`r = \infty`.

Of the rows it is asked for (D) of the first page: *no exact failure is at the start of its own window; and with* :math:`s^*` *the largest* :math:`p` *of the rows with* :math:`p > l` *and* :math:`e^*` *the least* :math:`q` *of those with* :math:`q < r`, :math:`s^* > e^*`, *or* :math:`s^* = e^*` *and no row is an exact failure.* If the second part does not hold there is no best answer (the page on windows, Theorem 16 (c)). In all that follows (D) holds.

:math:`\ell(b, k)` is the log-likelihood, :math:`\ell^*(b)` its highest value over :math:`k > 0`, or its limit as :math:`k \to 0` where that is higher, and :math:`L` the least upper bound of :math:`\ell`.

The limits
----------

By the page on windows, Theorem 16 (a), :math:`\ell` ends no higher than :math:`B^\infty` as the parameters run off: the best of three limits, each of which is reached, and each :math:`- \infty` where the rows rule it out.

1. :math:`T`, all failures gather at the age :math:`s^* = e^*`;
2. next to no failures: the density :math:`e^{b y}` in the windows, at any :math:`b`. It is there only if no row has :math:`q < r = \infty`. Its log-likelihood :math:`X(b)` is concave in :math:`b` (the page on windows), so its highest value is found by its slope. (Where it rises all the way as :math:`b \to - \infty`, all that failed did so since their entry in windows that end, and it tends to 0. Then :math:`R = 0` as well, and that is said by the rows);
3. :math:`R`, *failure at entry or never.* It is ruled out by a row with :math:`l < p \le q < \infty`, and by a unit still running (:math:`l < p`, :math:`q = r = \infty`) that entered before one found failed (:math:`p = l`, :math:`q < r = \infty`). If the last start of those found failed is the first of those running, then :math:`R = u \log \frac{u}{u + v} + v \log \frac{v}{u + v}`, with :math:`u` and :math:`v` the weights of the two kinds that entered at this age. Else :math:`R = 0`.

So :math:`B^\infty` is known before the start, and :math:`B^\infty \le L`.

Between the ends
----------------

**Lemma 1.** *(a) At every b*, :math:`\ell(b, \cdot)` *is strictly concave, and there is one best k at most. (b) Lemma 1 of the first page holds on every stretch* :math:`[b_0, B]`, :math:`- \infty < b_0 < B < \infty`, *0 inside it or not: there are numbers* :math:`h_0 > 0` *and C, and for every piece with the middle m and the half length* :math:`h \le h_0` *a ceiling U with* :math:`\sup \ell^* \le U \le \sup \ell^* + C h^2` *over the piece. (c) If some exact failure has a window without an end, with* :math:`N_X` *the weight of these and* :math:`N_F` *that of all
units known to have failed,*

.. math:: h_0 = \frac{N_X}{3.6 \, N_F} , \qquad C = N_F \left( 2.4 + 6.5 \, \frac{N_F}{N_X} \right)

*will do, on every stretch. (d) Lemmas 3 and 4 of the first page hold for pieces anywhere on the line.*

*Proof.* (a) is Theorem 2 of the counting page, with what follows it for :math:`b < 0`. It rests on this: with :math:`T = - \int_0^y e^{b t} dt` the law of :math:`T` is one with the density :math:`k e^{k T}`, at every :math:`b`.

(b) :math:`E_J(b)` is an analytic function of :math:`b` on the whole line, above 0 for a stretch of some length, and 0 is a point of it like any other. The first page's proof uses of :math:`b_0 > 0` only that these are smooth and above 0 on :math:`[b_0, B]`. It is gone through again. *Taylor and what a better rate adds:* no sign of :math:`b` is in them. *If every failure has a window that ends,* the terms with :math:`\log k` cancel, and :math:`\ell` is analytic for :math:`k \ge 0`, with
:math:`- \ell_{kk} = \frac{1}{12} \sum n (E_2^2 - E_1^2)` at :math:`k = 0`. That is above 0, as by (D) some row has :math:`q < r`. *If some failure has a window without an end,* :math:`\ell_\varphi`, :math:`\varphi = \log k`, tends to the weight of such failures as :math:`k \to 0`, evenly on :math:`[b_0, B]`, so the best k stay above a number above 0. *The best k are bounded:* they are at most :math:`N_F / \sum_{p > l} n E(l, p)`, a sum that is not empty by (D). So all is on a closed and bounded set.

(c) is the proof of Lemma 2 there with :math:`\sigma = \frac12`: the mean of :math:`y` over a stretch under :math:`e^{b y}` is at most :math:`\frac12` in size, and the variance, :math:`\frac{1}{b^2} - \frac{w^2}{4 \sinh^2 (b w / 2)}` for a stretch of the length :math:`w`, is at most :math:`\frac{w^2}{12} \le \frac{1}{12}`, at every :math:`b`. With :math:`\varphi = \log k` an exact failure adds :math:`\varphi + b p`, whose second derivatives are 0.

(d) Lemma 3 there: as :math:`k \to 0` at a held :math:`b` the likelihood tends to :math:`X(b) \le B^\infty`, for any sign of :math:`b`; the rest is about :math:`E_1` and :math:`E_2` only. Lemma 4 is about one :math:`b` at a time, and the numbers :math:`z`. :math:`\blacksquare`

*What the pieces of the package ask for.* Theorem 10a of the counting page takes the ranges of the mean and of the variance over a piece from its ends. The mean rises with :math:`b` on the whole line. The variance falls with :math:`|b|`, so that is right for a piece on one side of 0, and **0 is always an end of a piece**. For :math:`b < 0` the ages are turned round, and the piece has the size of :math:`b`.

The two ends
------------

*Large b.* A Gompertz that rises is a Gumbel (a smallest value) seen from the age 0 on. So the first page's :math:`E_1(B)`, the ceiling of Theorem 11 (b) and (c) of the counting page, holds with these windows, and by the first page's Lemma 5 it tends to no more than :math:`T`, or to :math:`- \infty` where :math:`T` is ruled out. *Its proof uses* :math:`l < c` *only, with* :math:`l = - \infty` *allowed and not asked for.*

*Shapes far below 0.* The counting page has a ceiling, Theorem 12, that weighs the units found failed against those still running that entered at the *first* age at which any window starts. That is a ceiling, but it need not tend to :math:`R`: if a row that says little has the first start, nothing is weighed at all, and the ceiling stays at 0. So the age is left free here.

**Lemma 2.** *Let* :math:`B > 0`, *let c be any age, and*

- *I the rows with* :math:`l < p \le q < \infty`, *exact failures included, with* :math:`d = p - l`, :math:`\epsilon = 1` *for an exact failure and 0 for another. Let* :math:`B d \ge 1` *for each exact failure;*
- *F the rows found failed with* :math:`p = l \ge c`, :math:`q < r = \infty`;
- *H the units still running with* :math:`l < p`, :math:`l \le c`, :math:`q = r = \infty`.

*Then for every* :math:`b \le - B`, :math:`\ell^*(b)` *is at most*

.. math::

    E_2(B) = \sum_I n \left[ - B d - \log (1 - e^{- B d}) + \epsilon \log B \right] + \sup_{\Lambda > 0} \left\{ \sum_F n \log \left( 1 - \exp (- \Lambda e^{- B (l - c)}) \right) - \Lambda \sum_H n \, e^{B (c - l)} \left( 1 - e^{- B (p - l)} \right) \right\} .

*If F and c are such that c is the last start of all rows found failed with* :math:`p = l`, :math:`q < r = \infty` *(any c if there are none), then* :math:`\lim_{B \to \infty} E_2(B) = R`, *or* :math:`- \infty` *where R is ruled out.*

*Proof.* Let :math:`\beta = |b| \ge B`. The hazard from an age :math:`x` on for ever is :math:`k e^{- \beta x} / \beta`. Let :math:`\Lambda` be that from :math:`c` on; from :math:`x` on it is :math:`\Lambda e^{- \beta (x - c)}`.

*A row of I.* Write :math:`z` for what is to come from :math:`l` on, and :math:`\kappa = 1 - e^{- \beta d}`. The unit passes :math:`p` with the chance :math:`e^{- z \kappa}`, and has :math:`z e^{- \beta d}` to come then. So the range has at most the chance :math:`e^{- z \kappa} z e^{- \beta d}`, and the window at least :math:`1 - e^{- z \kappa}`, as :math:`r \ge p`. The row has at most the log of :math:`e^{- \beta d} z / (e^{z \kappa} - 1) \le e^{- \beta d} / \kappa`. An exact failure has the hazard :math:`\beta z e^{- \beta d}` in the place
of the chance after :math:`p`, so :math:`\beta` times as much. Both fall in :math:`\beta` from :math:`B` on, the second as :math:`\beta d \ge 1`: the slope of :math:`\log \beta - \beta d` is at most 0.

*A row of F* has at most the chance to fail at all, :math:`1 - \exp (- \Lambda e^{- \beta (l - c)})`. As :math:`l \ge c` this does not rise with :math:`\beta` at a held :math:`\Lambda`. *A row of H* passes :math:`p` with the log chance :math:`- \Lambda e^{\beta (c - l)} (1 - e^{- \beta (p - l)})`. As :math:`l \le c` both factors do not fall in :math:`\beta`, so the row does not rise. All other rows add at most 0. So at each :math:`\Lambda` the sum at :math:`\beta` is at most what it is at :math:`B`, and the highest over :math:`\Lambda` too.

*The limit.* The supremum is never above 0. If I is not empty the first sum goes to :math:`- \infty`, as :math:`B d` beats :math:`\log B`, and :math:`R` is ruled out. Let I be empty. If F is empty then :math:`E_2 = 0`, and so is :math:`R`. Else all of F start at :math:`c`; let :math:`u` be their weight. If some unit of H entered before :math:`c`, the factor of :math:`- \Lambda` is some :math:`K` that goes to :math:`\infty` with :math:`B`, and :math:`u \log (1 - e^{- \Lambda}) - \Lambda K \le u \log \Lambda - \Lambda K \le u \log
\frac{u}{K}` goes to :math:`- \infty`; :math:`R` is ruled out. If those of H all entered at :math:`c`, that factor tends to their weight :math:`v` from below, and the highest value, which is continuous in it, to that of :math:`u \log (1 - e^{- \Lambda}) - \Lambda v`, which is :math:`R`. If H is empty the supremum is 0 and :math:`R = 0`. :math:`\blacksquare`

(With :math:`c` the first start of any window this is Theorem 12 of the counting page. Every :math:`c` gives a ceiling, so the least of a few does. That is what the package takes: with the first start, and with up to six ages at which a unit of F entered, the last among them. In what follows :math:`E_2` *is such a least one.*)

The method
----------

It is that of the first page, with the two ends :math:`b_0 < 0 < B`. :math:`H` is the highest value of :math:`\ell^*` seen, or :math:`B^\infty` if that is higher. In rounds: look at each new piece; drop those with :math:`U < H`; if :math:`E_2(|b_0|) > H + \epsilon`, with :math:`c` the last start of the units found failed (or the least over a few :math:`c`, this one among them), put :math:`2 b_0` for :math:`b_0`; if :math:`E_1(B) > H + \epsilon` put :math:`2 B` for :math:`B`; if nothing was moved and every piece left has :math:`U \le H + \epsilon` stop, else halve these. (The bound of an exact failure in Lemma 2 counts as :math:`\infty` as long as :math:`B d < 1`.)

**Theorem 1.** *Let (D) hold. The method stops for every* :math:`\epsilon > 0`, *with* :math:`L - \epsilon \le H \le L`: *no Gompertz, whether its hazard rises, falls or is level, has a log-likelihood above* :math:`H + \epsilon`.

*Proof.* That of the first page's Theorem 1. *It is right when it stops:* every real :math:`b` is beyond an end, in a dropped piece or in one that is left. *It stops:* :math:`L < \infty` by the ceilings and the continuity of :math:`\ell^*`. Let :math:`H_\infty` be the limit of :math:`H`. On the shapes that come between the ends at some time :math:`\ell^* \le H_\infty`, by the continuity of :math:`\ell^*`. *The ends stand still from some round on:* :math:`E_1` tends to :math:`T` at most, and :math:`E_2` to :math:`R`, and both of these are at most :math:`B^\infty \le H`. So from some
round on they are at most :math:`H + \epsilon`. (No values of :math:`\ell^*` are needed for that, as the limits are in :math:`H` from the start.) Then there are finitely many pieces in one closed stretch, halved in each round, and by Lemma 1 (b) their ceilings are at most :math:`H_\infty + C h^2 \le H + \epsilon` in the end. (With ceilings that are not of the second order, but tend to no more than the larger of :math:`\ell^*(\bar b)` and :math:`B^\infty` as pieces shrink to :math:`\bar b`, the same follows, as on the first page.) :math:`\blacksquare`

**Theorem 2.** *Theorem 2 (a) and (b), on the number of looks, and Theorem 3, on where the best shape is and how far off it can be, hold for the Gompertz as they stand on the first page, with* :math:`[b_0, B]` *any stretch of the line at whose ends the method stands.*

*Proof.* The proofs use of the family Lemma 1, that :math:`\ell^*` is continuous, that the slopes of :math:`\ell` are 0 at a best answer with a rate above 0, and Theorem 18 of the counting page. It is stated there for :math:`b > 0`, but its proof uses only that the likelihood is concave in the rate and smooth in :math:`b`, which is so here for every :math:`b`. :math:`\blacksquare`

*By Lemma 1 (c) the number C has no* :math:`1 / b_0` *in it here.* So on data with an exact failure in a window without an end pieces near 0 are no shorter than others.

**Whether there is a best answer.** By the page on windows, Theorem 16: there is one if and only if some member has :math:`\ell \ge B^\infty`. It has none if :math:`R = 0`: all rows are ranges then, so none adds more than 0, and those that say more than their window add less, at every member. Then :math:`L = 0`, and no look is needed. There is one for sure if :math:`s^* > e^*` and some unit in a window without an end failed at a known age, or was running at one after its entry and had failed by another. In the other cases it is a number that is compared: a member seen above
:math:`B^\infty` by more than rounding shows that there is one. If none is seen the method says only that no Gompertz is higher than the best limit by more than :math:`\epsilon`.

*What is not claimed.* That *all* peaks are found: the counting page's Theorems 16 and 17 have an end for the slopes on the side of :math:`b > 0` only.

Rounding
--------

As on the first page. The sum in Lemma 2 is worked out with outward rounding. Where :math:`e^{B (c - l)}` is out of the range of the numbers a smaller one is put for it, which gives a ceiling as well. The highest value over :math:`\Lambda` is that of a concave function: with a slope that is above 0 at :math:`a_1` and below 0 at :math:`a_2 > a_1` it is at most the value at :math:`a_1` and the slope there times :math:`a_2 - a_1`.
