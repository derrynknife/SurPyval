:orphan:

What the Direct Solutions Cost
==============================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* The best Weibull shape for failures at known ages and units still running is the root of one equation (``weibull_direct_looks`` and ``weibull_direct_late``). Its cost is counted in *looks*: one look works out a few sums over all the rows.

- *Nobody entered late.* The number of looks grows as the logarithm of the logarithm of the number of units, and as the logarithm of the share of units per failure (Theorem 1). For a million failures it is at most 12 looks to a place that is near enough, and four more for 16 digits.
- *No method can do with less than one look*, as each age matters (Theorem 2).
- *Late entry.* The number is again known beforehand, but it depends on the ages too, and the ends of the search have to (Theorems 3 and 4).
- *By moments* it is one pass over the data and a fixed number of steps that do not touch them (Theorem 5).

What is not known is under "Open".

**The model.** All numbers are real numbers, held without error. :math:`+, -, \times, /`, comparisons, roots, rounding to a whole number, :math:`\exp` and :math:`\log` cost one operation each, and for the moments the log of the gamma function, its slope, the sine and the cotangent too. The data are :math:`n \ge 2` rows, each with an age, a count or weight and whether it is a failure. Nothing is said about rounding. (Nor do the pages named: their errors are "but for rounding" each time.) So these are counts of steps, and
no statement on seconds. In doubles the sums are at the rounding after the number of looks for :math:`\varepsilon = 10^{-16}`.

*Nothing here is claimed as new.* Counting the steps of Newton's method to a relative error :math:`\varepsilon` as :math:`\log \log (1 / \varepsilon)`, halving, and the argument that every number has to be read are all common.

Letters are those of the first page: the log ages less the mean one of the failures are :math:`u_i`, :math:`M > 0` is the largest, reached by :math:`n_M` units; :math:`N` is the number of units (the sum of the counts), :math:`r` that of failures, :math:`\nu = N / r`, :math:`\bar\nu = N / n_M`.

Nobody entered late
-------------------

Put :math:`B' = 1 + \log \left( 1 + (N - n_M) / (e \, n_M) \right)`. As :math:`x = W e^W` gives :math:`1 + x \ge e^W` for :math:`x \ge 0`, :math:`W(x) \le \log (1 + x)`. So :math:`B' \ge B` of Lemma 1 (c) there, and :math:`b^* M \le B'`. With counts of at least 1, :math:`B' \le 1 + \log N`.

**Theorem 1.** *Let there be failures and units still running, all watched from the start, with* :math:`M > 0`. *A place from which Newton's factors converge as in Theorem 6 of* ``weibull_direct_looks`` *is found in at most*

.. math:: 9 + \log_2 \nu + \log_2 B' \le 9 + \log_2 \nu + \log_2 (1 + \log \bar\nu)

*looks (the last for* :math:`\bar\nu \ge 1.6` *). From there*

.. math:: \left\lceil \log_2 \max \left( 1 , \; \frac{\log (1 / \varepsilon)}{2.43} \right) \right\rceil

*further looks give* :math:`b` *with* :math:`| \log (b / b^*) | \le \varepsilon`. *Each look costs a number of operations in proportion to* :math:`n`, *and what comes before the first one does too. So the work is at most a constant times*

.. math:: n \left( 1 + \log \nu + \log \log N + \log \log \tfrac{1}{\varepsilon} \right)

*for counts of at least 1 (with* :math:`N \ge 3`, :math:`\varepsilon \le \frac1{16}`*), and* :math:`n \, ( \log \log N + \log \log \frac1\varepsilon )` *for a complete sample. The ages need not be sorted, nor equal ones put together.*

*Proof.* *Before the first look:* the logs, the mean, the largest :math:`u_i` and how many units have it. These are sums and one comparison for each row.

*The place.* Let :math:`Q = \lceil 128 \nu \rceil \le 129 \nu` and :math:`b_j = j / (Q M)` for :math:`j = Q, \dots, J = \lceil Q B' \rceil`. By Lemma 1 (c) :math:`b_Q = 1 / M < b^* \le b_J`. Keep two of the numbers :math:`j` with :math:`b^*` between their places, and look at the one in the middle, whose sign of :math:`G` says which of the two it replaces. They are neighbours after :math:`\lceil \log_2 (J - Q) \rceil` looks, and
:math:`J - Q \le Q (B' - 1) + 1 \le 129 \nu B'`, so after at most :math:`1 + \log_2 129 + \log_2 \nu + \log_2 B'` of them, :math:`\log_2 129 < 7.02`. (If :math:`J = Q + 1` there is no look.) The lower of the two is the place :math:`b_j` of Theorem 6. The second form: :math:`B' \le 1 + \log (1 + \bar\nu / e)`, and :math:`1 + \bar\nu / e \le \bar\nu` for :math:`\bar\nu \ge 1.6`.

*From there.* By steps iii and v of the proof of Theorem 6, :math:`| \log (b / b^*) | \le \theta / 6` with a :math:`\theta` that is at most 0.0473 at the place, and that a factor of Newton's takes to at most :math:`1.86 \, \theta^2`. So :math:`1.86 \, \theta \le 0.088^{2^k}` after :math:`k` factors, and :math:`\theta / 6 \le 0.088^{2^k}`. That is at most :math:`\varepsilon` if :math:`2^k \ge \log (1 / \varepsilon) / 2.43`, as :math:`\log (1 / 0.088) > 2.43`. Each factor
takes one look at :math:`\sum n_i e^{b u_i} u_i^p`, :math:`p = 0, 1, 2`, which is one exponential for each row and a few multiplications and additions. :math:`\blacksquare`

For a million complete failures at different ages, :math:`B' = 13.8`, that is at most 12 looks and, for :math:`\varepsilon = 10^{-16}`, four more. The guarded steps of Theorem 7 there have a limit of the same form, :math:`3 + \log_2 (128 \nu B^2) + \log_2 \max (1, 384 \nu^2 B^3 \log B)`: it grows as :math:`3 \log_2 \nu + 5 \log_2 B`, a larger multiple of the same logarithms. On data they need three to six looks. The theorem is about the worst of all data, and is not a reason to
work by halving.

**Theorem 2.** (Every age has to be read.) *Let a method be given the rows one by one, as it asks for them, on data as in Theorem 1 with* :math:`n \ge 2` *rows. Let* :math:`0 < \varepsilon < 1`.

*(a) If its answer* :math:`b` *is always within* :math:`(1 - \varepsilon) b^* \le b \le (1 + \varepsilon) b^*`, *it reads all* :math:`n` *rows, on all data. (b) If it draws random numbers, and is within that on each data set with a chance of at least* :math:`1 - \delta`, *it reads each row with a chance of at least* :math:`1 - 2 \delta`, *and at least* :math:`(1 - 2 \delta) n` *rows in the mean.*

*Proof.* Take any data and one row :math:`m`. Leave the other rows, its count and its kind as they are, and move its log age to :math:`t`. We show that :math:`b^*` can be brought as near to 0 as we like. Let :math:`r_m` be the failures of the row, 0 if it is still running.

*If* :math:`r_m < r`, let :math:`t \to \infty`. The mean of the failures moves by :math:`r_m / r` of that, so :math:`M`, which is reached at the row :math:`m` in the end, goes to infinity. The count there is :math:`n_m`, so :math:`B` of Lemma 1 (c) stays the same in the end, and :math:`b^* \le B / M \to 0`. *If* :math:`r_m = r`, all failures are in this row, and the others are still running. Let :math:`t \to - \infty`. The mean of the failures is :math:`t`, :math:`M` is the
greatest log age of the others less :math:`t`, and again :math:`b^* \le B / M \to 0` with a fixed :math:`B`.

(a) A method that does not read the row :math:`m` does the same and gives the same :math:`b > 0` on both data sets, for every :math:`t`. For a :math:`t` with :math:`(1 + \varepsilon) b^*(t) < b` it is wrong. (b) Let the same random numbers be drawn for both. Where the row is not read the answer is the same :math:`b`, and for a :math:`t` with :math:`(1 + \varepsilon) b^*(t) < (1 - \varepsilon) b^*` it is wrong for one of the two at least. So the chance that the row is not
read is at most :math:`\delta + \delta`. Add up over the rows. :math:`\blacksquare`

So for complete samples of :math:`N` different ages, at a fixed :math:`\varepsilon`, the work of Theorem 1 is within a constant times :math:`\log \log N` of the least there can be. Whether that factor is needed is open.

Late entry
----------

Units may come under watch at any age, as in ``weibull_direct_late``. There :math:`\alpha \le 0` is the least of the finite entries and ends, :math:`R = M - \alpha \ge M`, :math:`n_0` the number of units watched from the start, and :math:`a \ge 0` the largest entry of the :math:`n_M` units that end at :math:`M`, or 0. Let :math:`d = M - a`, :math:`0 < d \le M`: the shortest time, of those above the failures' mean, over which one of the oldest units was watched. Put

.. math:: S = 2 + \log \frac{\bar\nu M}{d} .

**Theorem 3.** *Let there be a best shape. With the ends of Lemma 2 of* ``weibull_direct_late`` :math:`c M \le S`, *and the search of Theorem 4 there is near enough, that is* :math:`q \le \frac14`, *after at most*

.. math::

    13 + 2 \log_2 \frac{R}{M} + 2 \log_2 S + 2 \log_2 \log \left( 1.17 \, S \, \frac{R}{M} \sqrt{\frac{N}{n_0}} \right) \; \text{ looks if } n_0 > 0 , \qquad 9 + 2 \log_2 \frac{R}{M} + 2 \log_2 S \; \text{ if all entered late.}

*Then* :math:`\lceil \log_2 \max (1, \log (1.37 / \varepsilon) / 1.7) \rceil` *steps of Newton's bring* :math:`q` *to* :math:`\varepsilon` *or below, and with units watched from the start* :math:`b` *is then within a share* :math:`0.24 \, \varepsilon` *of the best. Each look costs a number of operations in proportion to* :math:`n`, *and what comes before the first one does too: the ends, and* :math:`F(0)` *if all entered late. (The equation for* :math:`c` *has one unknown, and no row takes part in it.)*

*Proof.* *The upper end.* :math:`c` is the root of :math:`\int_{c a}^{c M} s e^s ds = \bar\nu`. If :math:`c M \le 2` nothing is to be shown, as :math:`\bar\nu M / d \ge 1`. Else let :math:`w = \min (1, c d) \ge d / M`, as :math:`c d = c M \cdot d / M`. Over the last stretch of the length :math:`w` :math:`s \ge c M - 1 \ge c M / 2 \ge 1` and :math:`e^s \ge e^{c M - 1}`. So :math:`\bar\nu \ge (d / M) \, e^{c M - 1}`, and :math:`c M \le 1 + \log (\bar\nu M / d) < S`.

*From the start.* Let :math:`\rho = R / M \ge 1`. In Theorem 4 there the number is :math:`2 h + 2` with :math:`h` the next whole number to :math:`\log_2 \max (1, (R c + 6) \log (c / l) / 0.214)`. As :math:`\rho S \ge 2`, :math:`R c + 6 \le \rho S + 6 \le 4 \rho S`. :math:`c / l` is :math:`c M` times the larger of :math:`\rho` and :math:`\sqrt{e N / (2 n_0)}`, so at most :math:`S \rho \cdot 1.17 \sqrt{N / n_0}`; let :math:`\Lambda \ge \log 2.34` be its logarithm. So
:math:`h \le 1 + \log_2 (18.7 \, \rho S \Lambda)`, what the logarithm is taken of being above 1, and :math:`2 h + 2 \le 4 + 2 \cdot 4.23 + 2 \log_2 (\rho S \Lambda)`.

*All late.* :math:`h \le 1 + \log_2 (4.5 \, R c) \le 1 + 2.17 + \log_2 (\rho S)`.

*The steps.* By Theorem 3 there :math:`0.73 \, q` is at most squared by each, from :math:`0.73 / 4 = 0.1825` on. So :math:`q \le 0.1825^{2^k} / 0.73` after :math:`k` of them, which is at most :math:`\varepsilon` if :math:`2^k \log (1 / 0.1825) \ge \log (1 / (0.73 \, \varepsilon))`, and :math:`\log (1 / 0.1825) > 1.7`, :math:`1 / 0.73 < 1.37`. By Theorem 2 there :math:`b` is off by at most :math:`- \log (1 - q) \, b / 6`, which for :math:`q \le \frac14` is at most :math:`\frac29 q \, b`, and that is at most :math:`0.24 \, q \, b^*`. *A look* has for each row at most the two exponentials of its ends and a fixed number of other operations.
:math:`\blacksquare`

So beside :math:`\log \log` of the numbers of units there is the logarithm of :math:`R / M`, and the logarithm of the logarithm of :math:`M / d`. **Neither is bounded by the number of units.** For :math:`d` that is no weakness of the ends chosen:

**Theorem 4.** *For data with late entry* :math:`b^* M` *is not bounded by any function of the number of units, not even for two units. So no two ends* :math:`l M` *and* :math:`c M` *that are worked out from the numbers of units alone hold it for all data.*

*Proof.* Let one unit be watched from the start and fail at the log age 0, and another be watched from :math:`M - d` to :math:`M` and be running then. The mean of the failures is 0. By (1) there, with :math:`\int_{-\infty}^0 t e^{b t} dt = - 1 / b^2`, the best shape is the one at which :math:`\int_{b (M - d)}^{b M} s e^s ds = 1`; there is one, as :math:`M > 0` and one unit was watched from the start. Let :math:`V = b^* M`. The integral is at most :math:`V \frac{d}{M} \cdot V e^V`. So

.. math:: V + 2 \log V \ge \log \frac{M}{d} ,

and :math:`V \to \infty` as :math:`d / M \to 0`. :math:`\blacksquare`

:math:`V` is 2.7, 13.3 and 60.9 for :math:`d / M = 10^{-2}, 10^{-8}` and :math:`10^{-30}`. It grows as :math:`\log (M / d)`, and the looks as the logarithm of that. *What is not shown:* that a search needs more looks because of it. The ends of Lemma 2 are worked out from :math:`d`, and they follow. And :math:`R / M` is in Theorem 3 through :math:`q`, which one early entry or end makes large, though such a unit hardly matters for the best shape. A better
measure might not have it.

**Theorem 5.** (Moments.) *The Weibull and the LogLogistic with the mean and the variance of the ages cost a number of operations in proportion to* :math:`n`, *and a fixed number more that depends on* :math:`\varepsilon` *alone: five steps for a Weibull and four for a LogLogistic for* :math:`\varepsilon = 10^{-16}`, *and* :math:`O(\log \log (1 / \varepsilon))` *in general.*

*Proof.* The mean and then the variance, from the ages less their mean, are two sums over the rows. The steps of Theorems 1 and 3 of ``direct_moments_and_spacings`` use these two numbers and no age. At their start, and then after each step, they are off by at most :math:`\frac12 , \frac16 , \frac1{66} , \dots` with :math:`e_{k+1} \le e_k^2 / (2 - e_k) \le e_k^2`, and :math:`0.216, \dots` with :math:`\delta_{k+1} \le \delta_k^2 / 3`, whatever the ages are. :math:`\blacksquare`

(The numbers are errors as a share of the root of the page named: one over the Weibull's shape, and :math:`\pi^2` over the square of the LogLogistic's. As a share of itself the shape is no further off. The scale follows from the shape by one formula. The Weibull's need the log of the gamma function and its slope, the LogLogistic's a sum that is cut after a number of terms in proportion to the digits. If its terms are counted that is :math:`O(\log (1 / \varepsilon))` for each step, or one cotangent.)

The code beside the theorems
----------------------------

- *Sorting.* The package sorts the ages and puts equal ones together before any fit, which costs a constant times :math:`n \log n` comparisons for ages that come in no order. So the whole of a fit is not within the limit of Theorem 1, though the solution is. It does not need it: it uses sums, a mean and the greatest age.
- *The rule* is that of Theorem 5 of ``weibull_direct_late`` with :math:`J = 10`, for all data: Halley's steps, held between two ends, and the middle where they do not get on. So it has the limit :math:`2 h + 2 + J`, ten more than that of Theorem 3 here (without late entry :math:`d = M`), and not the one of Theorem 1: one unit that failed or ended very early makes :math:`R / M` large. On ordinary data it takes three to five looks.
- *A stop at 300 looks* is in the code as well. It is a guard against a mistake, and no part of the proof. The limit for :math:`q \le \frac14` is below it for all data that doubles can hold, but for rounding: a log age is between -745 and 710, so :math:`R \le 1455`. Two different doubles differ by a share of at least :math:`1.1 \cdot 10^{-16}`, so for at most :math:`10^9` units :math:`M` and :math:`d` are at least :math:`10^{-26}`. Then :math:`R / M < 2^{97}`, :math:`S < 90` and the last logarithm in Theorem 3 is
  below 100, and the limit is at most :math:`13 + 194 + 13 + 14 + 10 < 250`. After that Newton's steps would need five more at most. The code goes on with Halley's, which are quicker on all data tried; with units watched from the start their speed there is not proven.

Open
----

- *Whether* :math:`\log \log N` *is needed* for a complete sample, or a constant number of looks does for all data.
- *Whether* :math:`\log \nu` *is needed* with units still running, and :math:`\log (R / M)` with late entry.
- *Maximum product of spacings.* Newton's steps with halving arrive from any start, and the last ones are quick (Theorem 5 of ``direct_moments_and_spacings``). How many there are is not known.
- *Weibull regressions.* The same (Theorem 2 of ``weibull_direct_regressions``). With :math:`p` covariates a step costs a constant times :math:`n p^2 + p^3`, and each halving a constant times :math:`n p`. How many there are is not known; it was four to seven on the samples tried. The usual counts for Newton's method (Boyd and Vandenberghe 2004, 9.5 and 9.6) have in them how far the start is below the peak, or constants of the data.
- *Any mix of rows in any windows.* The search that ends (Theorem 4 of ``weibull_direct_any``) has no limit here for the number of its pieces.
- *Rounding,* for all of them.
