:orphan:

Every Range of a Likelihood-Ratio Bound
=======================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* A likelihood-ratio test keeps every member of a family that fits nearly as well as the best one, and a bound on a quantity is what those members say of it. For a Weibull on truncated data they can be in several pieces, and the values that they give in several ranges. A piece of them has a highest place, which is a peak of the likelihood, or it has none, and then it runs on to a law at the edge of the family. There are four such laws (Theorem 1), and next to each of them there is one piece at most (Theorem 2). The peaks can be counted (:doc:`/proofs/turning_count`). So there is a short list of places of which every piece holds one, and the range round each of them is found as the one round the fit is (Theorem 3). No list of guesses is searched, and no range can be missed but for what the code says it could not settle.

*What is known already.* That the members may be in several pieces, and a bound then in several ranges, is well known. The four laws are those of Theorem 1 of :doc:`/proofs/truncated`, whose proof is used here; what is added is that they are found for a whole piece, and not for the highest value alone.

The unknowns
------------

The names are those of :doc:`/proofs/truncated_bounds`: :math:`b = \beta`, :math:`\varphi = -\beta \log \alpha`, :math:`H(x) = e^{\varphi + b \log x}`, the log-likelihood :math:`\ell` written as its (1), with the whole numbers :math:`M, Z_x, C_x, K_k`, and the rows, each with a window from :math:`l` to :math:`r` and a range from :math:`a` to :math:`c`, or a known age :math:`a`. Of a pair :math:`k` of ages :math:`w_k` is the log of their ratio. :math:`K_0` is the sum of the :math:`K_k` of the pairs that start at the age 0, and :math:`\rho = \sum_{p_k > 0} K_k \log w_k`. A *piece* of a set is a connected part of it that is not in a larger one.

As on :doc:`/proofs/truncated`, :math:`s^*` is the latest age at which a range starts inside its window and :math:`e^*` the earliest at which one ends inside its own, a known age before the end of its window being both. (One at the end of its window does not end inside it, as there.) **All through this page** :math:`s^* > e^*`, or :math:`s^* = e^*` and no failure is at a known age. Otherwise there is no highest likelihood (Theorem 3 of that page), no fit, and no bound.

The four limits
---------------

Each is a law to which members come near as they leave every closed and bounded set of :math:`(b, \varphi)`, :math:`b > 0`. It has one number :math:`x`, its *place*, and a *height*, which is its own log-likelihood.

.. list-table::
   :header-rows: 1
   :widths: 14 26 22 38

   * - Limit
     - Members near the place :math:`x`
     - Where
     - Height
   * - Power law
     - :math:`b` near :math:`x > 0`, :math:`\varphi` low
     - :math:`\sum Z_x = 0`
     - :math:`M \log x + x \sum_y Z_y \log y + \sum_{p_k > 0} K_k j(x w_k) + \rho`
   * - Flat
     - :math:`b` low, :math:`\varphi` near :math:`x`
     - :math:`M = 0`
     - :math:`K_0 \log(1 - e^{-h}) + h \sum C_y + \rho`, :math:`h = e^x`
   * - Pareto
     - :math:`b` low, :math:`\varphi + \log b` near :math:`x`
     - :math:`\sum C_y = 0`
     - :math:`M x + e^x \sum_y C_y \log y + \sum_{p_k > 0} K_k j(e^x w_k) + \rho`
   * - One age
     - :math:`b` high, :math:`\varphi + b \log s^*` near :math:`x`
     - :math:`s^* = e^*`
     - :math:`u \log(1 - e^{-h}) - v h`, :math:`h = e^x`

Here :math:`u` is the units of the ranges that end at :math:`s^*` inside their windows, and :math:`v` those of the ranges that start there inside theirs; both are above 0. *Near* is meant in the two numbers that the second column names: of the first :math:`(b, e^{\varphi})` near :math:`(x, 0)`, of the second :math:`(b, \varphi)` near :math:`(0, x)`, of the third :math:`(b, \varphi + \log b)` near :math:`(0, x)`, and of the last :math:`(1/b, \varphi + b \log s^*)` near :math:`(0, x)`. Each pair of numbers is a map of the family, one-to-one and continuous both ways, and the members within a small distance of a place are half a disk: they are in one piece.

*The conditions in words.* :math:`\sum Z = 0` says that no unit with a window without an end was seen to fail, at an age or by one. :math:`\sum C = 0` says that no unit watched from the age 0 is known to have outlived an age. :math:`M = 0` says that no row with :math:`0 < a` and :math:`c < \infty` has a window that is open at 0 or has no end. (Each of the three sums is that number of units, but for its sign: every other row adds to it with its range what it takes with its window.) Then :math:`K_0 \ge 0` where :math:`M = 0`: it is the units without a window that were found failed.

**Lemma 1.** *(a) As members come near to a place x of a limit,* :math:`\ell` *tends to the height at x. (b) Let* :math:`M = \sum C = 0`. *Then as* :math:`b \to 0`, :math:`\varphi \to \infty` *and* :math:`\varphi + \log b \to -\infty`, :math:`\ell \to \rho`, *which is the limit of the height of the flat law as* :math:`x \to \infty` *and of that of the Pareto law as* :math:`x \to -\infty`. *(c) Let* :math:`M = \sum Z = 0`. *Then as* :math:`b \to 0` *and* :math:`\varphi \to -\infty`, :math:`\ell \to \rho`, *which is the limit of the height of the flat law as* :math:`x \to -\infty` *and of that of the power law as* :math:`x \to 0`.

*Proof.* By (1) of :doc:`/proofs/truncated_bounds`. Remember that :math:`\sum Z_x = N + \sum_k K_k`, N the failures at known ages, and that M is N and the :math:`K_k` with :math:`p_k > 0`, so :math:`\sum Z - M = K_0`.

(a) *Power law.* :math:`\varphi \sum Z = 0`, and :math:`H` and every :math:`D_k` go to 0. *Flat.* :math:`M \log b = 0`, :math:`\varphi \sum Z = \varphi K_0`, :math:`H(x) \to h`; :math:`D_k \to 0` for :math:`p_k > 0`, and :math:`D_k \to h` for :math:`p_k = 0`, where :math:`\varphi + j(h) = \log(1 - e^{-h})`. *Pareto.* With :math:`\nu = b e^{\varphi}`, :math:`\sum C_y H(y) = \nu \sum C_y (e^{b \log y} - 1) / b \to \nu \sum C_y \log y`, :math:`D_k \to \nu w_k` for :math:`p_k > 0`; for :math:`p_k = 0` the rows that have the pair are units found failed, or a window that starts at 0 and whose range does too, and :math:`\log P \to 0` in both as :math:`H \to \infty`. Taken out of (1) with those, :math:`M \log b + \varphi \sum Z` is :math:`M (\log b + \varphi) = M \log \nu`. *One age.* This is case 4 of the proof of Theorem 1 of :doc:`/proofs/truncated`, and the part of it that shows that the limits are reached: a range that ends at :math:`s^*` inside its window has a share that tends to :math:`1 - e^{-h}`, one that starts there one that tends to :math:`e^{-h}`, and that of each other row tends to 1.

(b) As :math:`\sum C = 0`, every row with :math:`l = 0` has :math:`a = 0`. Its share is at least :math:`1 - e^{-H(c)}`, which tends to 1 as :math:`\varphi \to \infty`, :math:`b \to 0`. As :math:`M = 0`, the other rows have :math:`l > 0`, and either :math:`a = l` and :math:`c = r`, and add 0; or :math:`a > l` and :math:`c = r = \infty`, and add :math:`H(l) - H(a) = - e^\varphi (e^{b \log a} - e^{b \log l}) \to 0` as :math:`b e^{\varphi} \to 0`; or both :math:`a` and :math:`c` and both ends of the window are finite, and then :math:`H(r) - H(l) \to 0` in the same way and the share tends to that of the lengths in :math:`\log x`, which is what the row has in :math:`\rho`. The height of the flat law is :math:`K_0 \log(1 - e^{-h}) + \rho`, and that of the Pareto law has each of its other terms go to 0 with :math:`e^x`.

(c) As :math:`\sum Z = 0`, every row with :math:`r = \infty` has :math:`c = \infty`; its share is :math:`e^{-H(a) + H(l)} \to 1`. As :math:`M = 0`, a row with :math:`r < \infty` has :math:`l > 0`, or it has :math:`a = 0`. (Not :math:`0 < a` with :math:`l = 0`, as :math:`c \le r` is finite.) For :math:`l > 0` the share tends to that of the lengths, as in (b). For :math:`l = a = 0` it is :math:`(1 - e^{-H(c)}) / (1 - e^{-H(r)}) \to 1`, as :math:`H(c) / H(r) = (c / r)^b \to 1`. :math:`K_0 = 0`, so the height of the flat law is :math:`h \sum C + \rho`. Those of the power law have :math:`x \to 0`. :math:`\blacksquare`

Where a piece goes
------------------

**Theorem 1.** *Let* :math:`\lambda` *be any number, and* :math:`U` *a piece of the members with* :math:`\ell > \lambda`. *Then* :math:`U` *holds a member at which* :math:`\ell` *has a local maximum, or there are a limit and a place of it, with a height above* :math:`\lambda`, *such that all members near enough to that place are in* :math:`U`.

*Proof.* The set of all members with :math:`\ell > \lambda` is open, so :math:`U` is, and each of its points has a disk about it in :math:`U`. Let :math:`s > \lambda` be the least upper bound of :math:`\ell` on :math:`U`. (It is finite, or the sequence below shows a contradiction with Theorem 1 of :doc:`/proofs/truncated`, by which no sequence has :math:`\ell \to \infty`.) If a member of :math:`U` has :math:`\ell = s` it is a local maximum, as all near it are in :math:`U`. Else take members :math:`u_m` of :math:`U` with :math:`\ell(u_m) \to s`. No part of the sequence tends to a member :math:`u`: that would have :math:`\ell(u) = s > \lambda`, a disk about it would be among the members above :math:`\lambda`, it would hold some :math:`u_m`, and so :math:`u` would be in :math:`U`. So the sequence leaves every closed and bounded set.

The proof of Theorem 1 of :doc:`/proofs/truncated` goes through what a part of such a sequence can do. There :math:`a` is our :math:`b`, :math:`b` our :math:`\varphi`, and its :math:`H` our :math:`\nu = b e^\varphi`, for the law of the smallest value. As :math:`\ell(u_m)` does not go to :math:`-\infty`, one of these holds.

*Case 1:* :math:`b \to 0` and :math:`\varphi \to x`, finite. A row that adds :math:`-\infty` there is one that :math:`M = 0` rules out, so :math:`M = 0`, and the members come near to the place x of the flat law. *Case 2a:* :math:`b \to 0`, :math:`\nu \to e^x`, :math:`0 < e^x < \infty`. The rows with :math:`l = 0` have :math:`a = 0`, so :math:`\sum C = 0`: near to x of the Pareto law. *The mirror image of 2a:* :math:`b \to x`, :math:`0 < x < \infty`, and :math:`\varphi \to -\infty`. The rows with :math:`r = \infty` have :math:`c = \infty`, so :math:`\sum Z = 0`: near to x of the power law. *Case 4:* :math:`b \to \infty` and the mode tends to a finite age: that is :math:`s^* = e^*`, and a part of the sequence has :math:`\varphi + b \log s^* \to x`. Here :math:`x` is finite, as :math:`u` and :math:`v` are above 0, and the bound :math:`u \log \Phi + v \log(1 - \Phi)` of that case goes to :math:`-\infty` at both ends: near to x of the one age. In these four cases the height at x is :math:`s > \lambda` by Lemma 1 (a), and, again by it, all members near enough to x have :math:`\ell > \lambda`. They are in one piece, and some :math:`u_m` are among them. So they are in :math:`U`.

*Case 2b:* :math:`b \to 0`, :math:`\varphi \to \infty`, :math:`\nu \to 0`. The rows that add :math:`-\infty` there are those that :math:`\sum C = 0` and :math:`M = 0` rule out. So Lemma 1 (b) holds and :math:`s = \rho`. By it there are :math:`\varphi_0` and :math:`\epsilon` so that :math:`\ell > \lambda` for all members with :math:`\varphi > \varphi_0` and :math:`b e^{\varphi} < \epsilon`. These are in one piece, as each can be joined by a smaller b to those with a b as low as one likes and any :math:`\varphi > \varphi_0`. Some :math:`u_m` are among them, so they are in :math:`U`; and with them all that are near enough to a place :math:`x > \varphi_0` of the flat law, whose height is at least :math:`\lambda` there, and above it for x great enough, as it tends to :math:`s`. *The mirror image of 2b:* :math:`b \to 0`, :math:`\varphi \to -\infty`. In the same way with Lemma 1 (c), for the members with :math:`b < \epsilon` and :math:`\varphi < \varphi_0`.

In all other cases :math:`\ell(u_m) \to -\infty`. :math:`\blacksquare`

**Theorem 2.** *The height of each limit rises with its place up to a top, which can be at an end or none, and falls from there on. So the places with a height above* :math:`\lambda` *are an interval, and all members that are near enough to any of them are in one piece of those with* :math:`\ell > \lambda`.

*Proof.* The heights of the power law in :math:`x` and of the Pareto law in :math:`e^x` are the :math:`X_-` and the :math:`X_+` of :doc:`/proofs/truncated`, which are concave: the second slope is a sum of the variance of :math:`\log y` over each range less that over its window, for a law :math:`e^{-H \log y}` cut to them, which grows with the stretch. That of the flat law, in :math:`h`, has the second slope :math:`- K_0 e^h / (e^h - 1)^2 \le 0`, and that of the one age the same with :math:`u` for :math:`K_0`. A concave function rises, and then falls, and :math:`e^x` keeps the order.

Each place in the interval has half a disk of members near it with :math:`\ell > \lambda`, by Lemma 1 (a). Those of two places that are near enough to one another meet. An interval is connected, so all of these half disks together are. :math:`\blacksquare`

**Theorem 3.** *Let* :math:`R` *be the members with* :math:`\ell \ge \lambda`, *and* :math:`\psi` *a continuous quantity. Let no peak have the height* :math:`\lambda` *exactly. Let a list have every peak above* :math:`\lambda`, *and for each limit with a top above* :math:`\lambda` *one member that is joined within R to members as near to a place of it with a height above* :math:`\lambda` *as one likes. Then every piece of R holds a member of the list, and* :math:`\psi(R)` *is the union of the intervals of* :math:`\psi(R)` *that hold* :math:`\psi` *of the members of the list.*

*Proof.* Take a member u of R. If :math:`\ell(u) > \lambda` its piece of the members above :math:`\lambda` holds a peak, or all members near to a place of a limit, by Theorem 1. The member that the list has for that limit is then joined to that piece, by Theorem 2. If :math:`\ell(u) = \lambda` it is no peak, so there are members above :math:`\lambda` in every disk about it. They are in finitely many pieces, as the list is finite, so u is a limit of members of one of them, and a connected set with a limit of its members is connected. So the piece of R with u in it holds a member of the list, and its values of :math:`\psi` are an interval with :math:`\psi` of that member. :math:`\blacksquare`

So the values that the test keeps are found by going out from each member of the list to the two ends of its range, by Proposition 1 of :doc:`/proofs/truncated_bounds`, and putting together the ranges that meet. A value that is in none of them is rejected.

*Two limits that can be left out.* A power law whose top is at :math:`x = 0`, and a Pareto law whose top is at :math:`x = -\infty`, are there together with the flat law: the height of the first is :math:`M \log x` and terms that are bounded next to 0, so it has its top there only for :math:`M = 0`, and the same is so of the second with :math:`M x`. Their heights near those tops are near :math:`\rho`, and by Lemma 1 (b) and (c) the members near them are in one piece with those near the flat law at a high or a low place, which is above the level where they are. So the list need not have a member for them, and the code has none.

Sides without an end, and an end that is not reached
----------------------------------------------------

A side of a range on which it has no end is known by Theorem 5 of :doc:`/proofs/truncated_bounds`, by Theorem 4, or from the flat law alone: if its height at x is above :math:`\lambda`, the members :math:`(b, x)` with a low b are in R, and on them the log of the life at which :math:`\log H = q`, :math:`(q - x) / b`, goes to infinity for :math:`x < q` and to minus infinity for :math:`x > q`.

**Theorem 4.** *Let* :math:`s^* = e^* = t` *without a failure at a known age, and let* :math:`\varphi_1 + b_1 \log t = x`. *Then* :math:`\ell` *is at least the sum over the rows of* :math:`n_i` *times the number below, taken at* :math:`(b_1, \varphi_1)`, *at every member* :math:`(b, x - b \log t)` *with* :math:`b \ge b_1`:

- :math:`\log \left( 1 - e^{H(c)} H(a) / (H(c) - H(a)) \right)` *for a row with* :math:`c = r \le t`,
- :math:`\log \left( 1 - e^{-(H(c) - H(a))} \right)`, *with* :math:`- H(a)` *added if* :math:`a > l`, *for each other row.*

*Let these members be in R, with a path in R from the estimate to the first of them. Then* :math:`\beta` *has no upper bound, and* :math:`\log H` *at an age before t no lower one and at an age after t no upper one.*

*Proof.* On this line :math:`H(y) = e^x (y / t)^b` falls with b for :math:`y < t`, is level at :math:`t`, and rises for :math:`y > t`; and by the definition of :math:`s^*` and :math:`e^*` a row with :math:`a > l` has :math:`a \le t` and one with :math:`c < r` has :math:`c \ge t`.

*A row of the first kind.* What is lost is the share :math:`P(l, a) / P(l, r)`. :math:`P(l, a) \le e^{-H(l)} H(a) \le H(a)` and :math:`P(l, r) \ge P(a, c) \ge e^{-H(c)} (H(c) - H(a))`. :math:`H(c)` falls with b, or is level where :math:`c = t`, and :math:`a < c \le t`, so :math:`H(a) / (H(c) - H(a)) = 1 / ((c / a)^b - 1)` falls, or is 0. *Another row.* :math:`P(l, r) \le e^{-H(l)}`, so the share is at least :math:`e^{H(l) - H(a)} (1 - e^{-(H(c) - H(a))})`, whose first factor is 1 for :math:`a = l` and at least :math:`e^{-H(a)}`, :math:`a \le t`, else. That rises with b or is level. If :math:`a \le t` then :math:`c \ge t`, and :math:`H(c) - H(a)` does not fall; if :math:`a > t` it is :math:`H(a) ((c / a)^b - 1)`, and rises. The rest is as in the proof of Theorem 5 of that page. :math:`\blacksquare`

**Theorem 5.** *Let t be as in Theorem 4 and q a number, and let* :math:`\psi` *be the log of the life at which* :math:`\log H = q`. *Let all members* :math:`(b, x - b \log t)` *with* :math:`b \ge b_1` *be in R, with a path in R to the first of them from a member u, and let no member with* :math:`\psi = \log t` *be in R. Then the interval of* :math:`\psi(R)` *that holds* :math:`\psi(u)` *ends at* :math:`\log t`, *which is not in it: that is its upper end for* :math:`x > q`, *and its lower end for* :math:`x < q`.

*Proof.* The members with :math:`\psi = \log t` are those with :math:`\varphi + b \log t = q`, so :math:`x \ne q`. On the members named :math:`\psi = (q - x + b \log t) / b = \log t + (q - x) / b`, which comes to :math:`\log t` as b grows, from below for :math:`x > q` and from above for :math:`x < q`. The path and they are connected, so their values are an interval, with :math:`\psi(u)` in it and :math:`\log t` at one end; and :math:`\log t` is not in :math:`\psi(R)`. :math:`\blacksquare`

*That no member has the value* is shown as on :doc:`/proofs/truncated_bounds`, by a ceiling over the line on which :math:`H(t) = h = e^q` is held, but for the shapes past the last cell. There :math:`\ell` need not fall: it goes to the height of the one age at q. So there is a ceiling of its own.

**Theorem 6.** *Let t be as in Theorem 4. At every member with* :math:`H(t) = h` *and* :math:`b \ge B`, :math:`\ell` *is at most the sum over the rows of* :math:`n_i` *times*

- :math:`\log ((1 - e^{-h}) / P_B(l, r))` *for a row with* :math:`c = t < r`,
- :math:`\log (e^{-h} / P_B(l, r))` *for a row with* :math:`a = t > l`,

*each put to 0 where it is above it, and 0 for each other row;* :math:`P_B(l, r) = e^{-H(l)} - e^{-H(r)}` *at the member with* :math:`b = B`.

*Proof.* A share is at most 1. For a row of the first kind :math:`P(a, t) \le 1 - e^{-h}`, and for one of the second :math:`P(t, c) \le e^{-h}`. In both :math:`l < t < r`, so :math:`H(l) = h (l / t)^b` falls with b or is 0, :math:`H(r)` rises or is infinite, and :math:`P(l, r)` rises. :math:`\blacksquare`

What the code does
------------------

*The peaks* are counted by :doc:`/proofs/turning_count`, and each is known by a search that started next to it. Where the count is not ended, or finds another number than the search, the list is not known to have all, and a warning says so.

*The limits.* The conditions are on whole numbers and on which ages are equal. The top is found in plain numbers, and the height there is a range that holds the exact one. Where that is below the level the limit has no place above it (the height near its top is level, so where the top is a little off matters less than the margin that is kept, a part in :math:`10^{9}` of the level). Where it is above, a member near it is looked for with a floor under :math:`\ell` at it and at all members on the way to the limit: that of Theorem 5 of :doc:`/proofs/truncated_bounds`, or of Theorem 4. Where none is found the list is not known to have all.

*A level that is nearly the height of a peak*, to a part in :math:`10^{11}` of the size of :math:`\ell`, is not told from it, and the same is said. So is one that is nearly the height of a limit, to the part in :math:`10^9` above.

*The ends* are shown as on :doc:`/proofs/truncated_bounds`, or by Theorem 5. An end that was shown has next to it values that no member has. So no other range goes past it, and a step of the search that has gone over such values, to members of another piece, is taken back: the end is looked for again short of them. Where that does not show it, it is given as the search found it, and the table says that the range was not checked.

*Ranges that meet* are put together. The one that results is called checked only if its two ends were shown, and values that were shown to be kept run from the one to the other without a break.

*A range without a peak.* 41 units failed by 2.072 and one after it and by 6.396, each in the data because it failed by 6.396; 27 failed by 1.809 and 23 after it and by 9,095, in the data as they failed by 9,095. There is one peak, at :math:`\beta = 11.6`. The 95 % test keeps the :math:`\beta` from 7.02 to 16.6, and those from 0.049 to 0.141, which run on to a power law of a height 1.05 below the peak. No search for peaks finds that second range.
