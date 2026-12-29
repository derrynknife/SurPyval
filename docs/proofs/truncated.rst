:orphan:

Proofs for Fits to Truncated Data
=================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean with limits: Theorem 7 (for ``Weibull``; for
``LogNormal``); Theorem 7a (for ``Logistic``, ``LogLogistic``). Everything else is
worked out here, and Lean has not checked it, also where this page calls it proven.
:doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

A unit is *truncated* if it is in the data only because it failed inside a
window: after ``tl``, by ``tr``, or both. This page proves which truncated data
have a best answer, how many peaks the likelihood can have, and how a fit in
hand is shown to be the best. It is about fits of one sample, with any mix of
failures at known times, running units, units found failed and intervals, each
in a window of its own.

It follows the pattern of ``docs/Proofs That a Fit Has a Solution.rst``, called
*the first page* below, and uses its Lemmas 1 and 2 and its Theorem 4.

What is proven, in short
------------------------

*For the seven families of a place and a spread* (Weibull, LogNormal,
LogLogistic, Normal, Logistic, Gumbel, GumbelLEV):

- A law whose parameters run off can end in four ways only, once windows cut
  it: failures at one time, a flat law, a law that falls exponentially and one
  that rises exponentially (Theorem 1). There is a best answer exactly when some
  parameters are at least as good as the best of those four (Theorem 2).
- If one time explains every row there is none (Theorem 3).
- Four things are enough for a best answer (Theorem 5). Where some unit without a
  window failed at a known time they come to one: *no single time explains every
  row*, and that is exact both ways. The same holds where the only windows are
  late entry and some unit was watched from the start (its corollaries).
- Where every unit entered late there is an exact condition for failures and
  running units, for four of the seven (Theorem 7), and for the Normal and the
  LogNormal one for failures through any windows (Theorem 8). For the Logistic and the
  LogLogistic there is one of the same kind if all entered at one age (Theorem 7a). If not, and
  for the GumbelLEV, the exact condition is a comparison of two numbers (Theorems 7b and 7c).
- What is left open is named after Theorem 9.
- There is one peak at most for some kinds of data (Theorems 7, 8 and 8a), and there can
  be two for every family on others (Theorem 9a). The Logistic can have any number (Theorem 10).

- With zeros or a limited share the four things are enough too, once the rows that those can
  explain are taken away (Theorem 20). The refusals hold with a known hazard ratio (Theorem 21).

*For the others*: the four things are enough for the Gamma and the Beta
(Theorem 13), two are for the Gompertz (Theorem 16), and none is known that the
rows alone decide for the InverseGaussian and the BirnbaumSaunders (Theorems 14
and 15), but for failures at known times.

The families and the data
-------------------------

Write :math:`y` for the log of the age (Weibull, LogNormal, LogLogistic) or the
age itself (Normal, Logistic, Gumbel, GumbelLEV). A member of a family is

.. math::

    z = a y + b , \qquad a = 1 / \sigma > 0 , \qquad b = - \mu / \sigma ,

where :math:`z` has the density :math:`\varphi = e^h` of the first page, one of
the four laws there, with the distribution function :math:`\Phi`. In all four
:math:`h` is strictly concave and highest at :math:`z = 0`. The *mode* of a
member is the time :math:`m = -b / a`. In the four laws

.. list-table::
   :header-rows: 1
   :widths: 40 30 30

   * - Law
     - :math:`h'(z)`
     - as :math:`z \to \infty`
   * - normal
     - :math:`-z`
     - :math:`-\infty`
   * - logistic
     - :math:`1 - 2 \Phi(z)`
     - :math:`-1`
   * - smallest value (Weibull, Gumbel)
     - :math:`1 - e^z`
     - :math:`-\infty`
   * - largest value (GumbelLEV)
     - :math:`e^{-z} - 1`
     - :math:`-1`

*The mirror image* :math:`y \to -y`, :math:`z \to -z` swaps the last two and
keeps the first two. A proof that is given for all four laws and one side holds
for the other side as well.

Row :math:`i`, with the weight :math:`n_i > 0`, says that its unit failed in the
*range* :math:`E_i` from :math:`p_i` to :math:`q_i`, and that it is in the data
because it failed in the *window* :math:`F_i` from :math:`l_i` to :math:`r_i`,

.. math::

    -\infty \le l_i \le p_i \le q_i \le r_i \le \infty , \qquad l_i < r_i .

Either :math:`p_i < q_i`, or the row is an *exact failure*,
:math:`p_i = q_i = y_i`, finite. A unit still running has :math:`q_i = r_i`, one
found failed :math:`p_i = l_i`. An exact failure comes after the start of its
window, :math:`l_i < y_i` (SurPyval refuses other data), but may be at the very
end of it. A row whose range is its whole window says nothing and is left out.
Some row is left. The log-likelihood is, but for a constant,

.. math::

    \ell(a, b) = \sum_{\text{exact}} n_i \left[ \log a + h(a y_i + b) \right]
    + \sum_{\text{ranges}} n_i \log P(E_i) - \sum_i n_i \log P(F_i) ,

with :math:`P` the chance under the member. It is finite and continuous for
:math:`a > 0`. A range adds a negative number, as :math:`\varphi > 0`
everywhere.

A range *starts inside* its window if :math:`p_i > l_i`, and *ends inside* it if
:math:`q_i < r_i`. (An exact failure is a range here, with its density in the
place of its chance.) Let

- :math:`s^*` be the latest :math:`p_i` of the ranges that start inside,
  :math:`-\infty` if there are none;
- :math:`e^*` the earliest :math:`q_i` of those that end inside, :math:`\infty`
  if there are none.

A finite time :math:`t` **explains every row** if :math:`s^* \le t \le e^*`. With
every failure at :math:`t`, those that a window lets through are at its own
point nearest to :math:`t`, and that is what the comparison says: a range that
starts at its window's start holds that point also for a :math:`t` before it.
Without windows this is the first page's definition.

Three lemmas
------------

**Lemma 1.** *Let* :math:`f` *be a density,* :math:`\rho > 0`, *and*
:math:`l \le c < p`, :math:`c` *finite. Let* :math:`\log f` *fall by at least*
:math:`\rho` *a unit on the part of the window* :math:`[l, r]` *after*
:math:`c`. *Then*

1. *a range* :math:`E = [p, q]` *in the window has*
   :math:`P(E) \le e^{-\rho (p - c)} P(F)`;
2. *an exact failure at* :math:`p` *has*
   :math:`f(p) \le \frac{2}{p - c} e^{-\rho (p - c) / 2} P(F)`.

*Proof.* Move each :math:`x` of :math:`E` back by :math:`p - c`. It lands in
:math:`[c, q]`, in the window, and :math:`f` is at least
:math:`e^{\rho (p - c)}` times as high there. For the second, :math:`f` is at
least :math:`e^{\rho (p - c) / 2} f(p)` on the first half of :math:`[c, p]`.
:math:`\blacksquare`

**Lemma 2.** *If a stretch of length* :math:`\delta` *of the window has*
:math:`\log f \ge \log f(y) - C`, *then*
:math:`f(y) \le (e^C / \delta) P(F)`.

*Proof.* :math:`P(F)` is at least the integral of :math:`f` over the stretch.
:math:`\blacksquare`

**Lemma 3.** *Let* :math:`y` *be an exact failure and* :math:`m \le y` *the mode,
the window starting at* :math:`l < y`. *Then its density over the chance of its
window is at most* :math:`K \max(a, 1 / (y - l))`, *with* :math:`K = \varphi(0) /
\min(\varphi(-1), \varphi(1))`.

*Proof.* Take the stretch of length :math:`\min(1 / a, y - l)` that ends at
:math:`y`. On the part of it after the mode the density is at least that at
:math:`y`. On the part before the mode :math:`z \ge -1`, and it is at least
:math:`\varphi(-1) / \varphi(0)` times the highest. Lemma 2.
:math:`\blacksquare`

The limits
----------

These are the laws that a member can tend to inside the windows, and what the
log-likelihood tends to. A limit that rules some row out counts as
:math:`-\infty`.

**One time, touched from both sides.** Only where :math:`s^* = e^* = c` is
finite and no row is an exact failure. With :math:`u` the weight of the ranges
that end at :math:`c` inside their windows, and :math:`v` of those that start
there inside theirs,

.. math::

    T = u \log \frac{u}{u + v} + v \log \frac{v}{u + v} .

**Flat.** Only where no row with two finite ends (an exact failure included) has
a window with an end open. With :math:`|\cdot|` for length, 1 for the
length of an exact failure, :math:`n_F` the weight of the units without a window
that were found failed and :math:`n_R` of those still running,

.. math::

    A = \sum_{l_i, r_i \text{ finite}} n_i \log \frac{|E_i|}{|F_i|}
    + n_F \log \frac{n_F}{n_F + n_R} + n_R \log \frac{n_R}{n_F + n_R} ,

with :math:`0 \log 0 = 0`.

**Falling exponentially.** Only where no row with :math:`l_i = -\infty` has a
finite :math:`p_i`. It is the least upper bound, over :math:`H > 0`, of

.. math::

    X_+(H) = \sum_{l_i \text{ finite}} n_i \log
    \frac{\int_{E_i} e^{-H y} dy}{\int_{F_i} e^{-H y} dy} ,

with :math:`e^{-H y_i}` in the place of the upper integral for an exact failure.
All other failures are before every age in the data. :math:`X_+` is concave in
:math:`H`: its second derivative is a sum of the variance of :math:`y` over the
range less that over the window, and for a law :math:`e^{-Hy}` cut to a stretch
the variance grows with the length of the stretch.

**Rising exponentially.** The mirror image, :math:`X_-(H)`. Only where no row
with :math:`r_i = \infty` has a finite :math:`q_i`.

Let :math:`B` be the highest of the four, :math:`-\infty` if all are ruled out.

**Theorem 1.** *Let* :math:`s^* > e^*`, *or* :math:`s^* = e^*` *and no row be an
exact failure. For a GumbelLEV let no exact failure be at the end of its own
window. Let* :math:`(a_k, b_k)` *be members that leave every closed and bounded
set of the half-plane* :math:`a > 0`. *Then*
:math:`\limsup \ell(a_k, b_k) \le B`, *and there are such members for which*
:math:`\ell \to B`.

*Proof that nothing ends higher.* Every sequence has a part on which
:math:`a_k \to a`, :math:`b_k \to b` and :math:`m_k = -b_k / a_k \to m`, ends
included. It is enough to look at such parts. Write
:math:`\rho_k(y) = - a_k h'(a_k y + b_k)` for the rate at which the density falls
at :math:`y`. It rises with :math:`y`. In the mirror image an exact failure may
be at the *start* of its own window. So that one side is enough, that is allowed
in cases 2 and 5, for every law.

*Case 1:* :math:`a = 0` *and* :math:`b` *finite. The law flattens.* The density
is :math:`a_k (\varphi(b) + o(1))` on every bounded set. So a range with two
finite ends in a window with two finite ends adds :math:`n_i \log (|E_i| / |F_i|)
+ o(1)`, and an exact failure there :math:`- n_i \log |F_i| + o(1)`. A window
with an open end has a chance that tends to one of :math:`\Phi(b)`,
:math:`1 - \Phi(b)` and 1. So an exact failure or a range with two finite ends in
it adds :math:`-\infty`, a range that is open on the side of its window's only
open end adds :math:`o(1)`, and a unit without a window adds
:math:`n_i \log \Phi(b)` or :math:`n_i \log (1 - \Phi(b))`. The last two sum to
at most what the shares :math:`n_F` and :math:`n_R` are. The whole is at most
:math:`A`, or :math:`-\infty` where the flat law is ruled out.

*Case 2:* :math:`a < \infty` *and* :math:`b = \infty`. *Every age is far above
the mode.* From the table,

- normal: :math:`\rho_k(y) = a_k^2 y + a_k b_k`;
- logistic and largest value: :math:`\rho_k(y) \to a`;
- smallest value: :math:`\rho_k(y) = a_k (e^{a_k y + b_k} - 1)`.

So on a part of the sequence one of two things holds. Either :math:`\rho_k \to H`
with one finite :math:`H \ge 0`, the same at every :math:`y`, uniformly on bounded
sets; for the normal and the smallest value :math:`a = 0` then, and
:math:`H = \lim a_k b_k` or :math:`\lim a_k e^{b_k}`. Or :math:`\rho_k(y) \to
\infty` at every :math:`y`, and :math:`\rho_k(y') / \rho_k(y)` stays bounded for
any two ages: it tends to 1, or to :math:`e^{a (y' - y)}`.

First the rows with :math:`l_i = -\infty`. If :math:`p_i = -\infty` the row adds
at most 0. If :math:`p_i` is finite, the chance of the window tends to 1, as
:math:`a_k r_i + b_k \to \infty`, and that of the range, or
:math:`a_k \varphi(a_k y_i + b_k)`, to 0: the row adds :math:`-\infty`.

*2a:* :math:`0 < H < \infty`. For a row with a finite :math:`l_i` the density
over its value at :math:`l_i` tends to :math:`e^{-H (y - l_i)}`, uniformly on
bounded sets. Where the window has no end it is at most :math:`e^{-H (y - l_i) /
2}` from some :math:`k` on, as the rate rises with :math:`y`. So the integrals
converge, and the sum tends to :math:`X_+(H)`, or to :math:`-\infty` where a row
with :math:`l_i = -\infty` and a finite :math:`p_i` rules that out.

*2b:* :math:`H = 0`. In a window with two finite ends the law tends to the even
one. In one from a finite :math:`l_i` without an end, the density is level to
within a factor :math:`1 + o(1)` on :math:`[l_i, l_i + D]` for every :math:`D`.
So a stretch of a fixed length has at most :math:`O(1 / D)` of the window's chance,
which is as small as one likes: a row with a finite :math:`q_i` there adds
:math:`-\infty`. So the sum tends to :math:`-\infty` or stays below what
:math:`A` is with :math:`n_R = 0`; the rows with :math:`l_i = -\infty` are then
all found failed, and the flat law is not ruled out.

*2c:* :math:`\rho_k \to \infty`. Let :math:`y_0` be 1 less than the first finite
age and :math:`R_k = \rho_k(y_0)`. By Lemma 1, with :math:`c = l_i`, or
:math:`c = p_i - 1` where :math:`l_i = -\infty`, a row that starts inside adds at
most a constant less :math:`n_i R_k (p_i - c) / 2`. A failure at the start of its
own window adds at most :math:`n_i (\log R_k + C)`, by Lemma 2 on a stretch of
length :math:`1 / (C' R_k)`, over which the density falls by a bounded factor. All
others add at most 0. A line beats a logarithm. So the sum tends to
:math:`-\infty` if some row starts inside. One does: otherwise :math:`s^* =
-\infty`, and the hypothesis :math:`s^* \ge e^*` fails, as no range ends inside its
window at :math:`-\infty`. (In the mirror image: some row ends inside, as :math:`e^* =
\infty` is excluded.)

*Case 3:* :math:`b = -\infty`, :math:`a < \infty`: the mirror image of case 2.

*Case 4:* :math:`a = \infty` *and* :math:`m` *finite. The law gathers at*
:math:`m`. Let :math:`\kappa` be the lesser of :math:`-h'(1)` and
:math:`h'(-1)`. At more than :math:`1 / a_k` from :math:`m_k` the density falls
away from it by at least :math:`\kappa a_k` a unit. By Lemma 1, with :math:`c =
\max(l_i, (m + p_i) / 2)`, a row that starts inside after :math:`m` adds at most
a constant less a fixed multiple of :math:`a_k`. So does one that ends inside
before :math:`m`.

What can an exact failure gain? If it is neither of those two, it is at
:math:`m`, or it is at the end of its own window and at or before :math:`m`. By
Lemma 3 and its mirror image it adds at most :math:`n_i (\log a_k + C)`, but where
:math:`m_k \ge y_i = r_i`. There let :math:`z = a_k (y_i - m_k) \le 0`. On the
stretch before it of length :math:`1 / (a_k \max(1, h'(z - 1)))`, cut to the window,
the density falls by at most a factor :math:`e`, and Lemma 2 gives

.. math::

    n_i \left( \log a_k + \log \max(1, h'(z - 1)) + C \right) ,

which is at most :math:`n_i (2 \log a_k + C')`: :math:`h'` is at most 1 for the
logistic law and the smallest value's, and :math:`1 + |z|` for the normal, where
:math:`|z| \le C a_k`. (For the largest value's it is :math:`e^{|z| + 1} - 1`.
That is why the GumbelLEV has a hypothesis of its own.)

So the sum tends to :math:`-\infty` if some row starts inside after :math:`m` or
ends inside before :math:`m`. If none does, :math:`s^* \le m \le e^*`. By
hypothesis :math:`s^* = e^* = m` then, and no row is exact. A range that ends at
:math:`m` inside its window has :math:`l_i \le p_i < m < r_i`, so the chance of
its window tends to 1, and that of the range is at most :math:`\Phi(z_k)`,
:math:`z_k = a_k (m - m_k)`. One that starts there has at most
:math:`1 - \Phi(z_k)`. All others add at most 0. So the limit is at most the
highest of :math:`u \log \Phi + v \log (1 - \Phi)`, which is :math:`T`.

*Case 5:* :math:`a = \infty` *and* :math:`m = -\infty` (:math:`m = \infty` is the
mirror image). Then :math:`z = a_k (y - m_k) \to \infty` at every age, and
:math:`\rho_k(y) \ge \kappa a_k \to \infty`. As in 2c, each row that starts inside
adds at most a constant less a fixed multiple of :math:`\rho_k(y_0)`, and there is
one. A failure at the start of its own window adds at most
:math:`n_i (\log \rho_k(y_i) + C)` by Lemma 2, on a stretch of :math:`1 /
\rho_k(y_i)` for the normal and the two laws whose rate is at most :math:`a_k`,
where :math:`\rho_k(y_i) / \rho_k(y_0)` stays bounded. For the smallest value's
law it adds at most :math:`n_i (\log a_k + Z' + C)`, :math:`Z' = a_k (y_i -
m_k)`, while :math:`\rho_k(y_0) = a_k (e^Z - 1)`, :math:`Z = a_k (y_0 - m_k)`, and
:math:`Z' / Z \to 1`, :math:`Z \to \infty`. In each case the loss is the
greater without end.

*Case 6:* :math:`a` *finite and above 0,* :math:`b` *finite.* Then the sequence
does not leave every closed and bounded set.

*Proof that the four are reached.* :math:`T`: put :math:`a_k \to \infty` and
:math:`z_k = \Phi^{-1}(u / (u + v))`. The rows that end or start inside at
:math:`c` tend to their shares. For any other row the part of its window that is
outside its range lies, by :math:`s^* \le c \le e^*`, wholly at a distance from
the window's point nearest to :math:`c`, and by Lemma 1 it has a chance that tends
to 0 of the window's. :math:`A`: put :math:`a_k \to 0` and :math:`\Phi(b) =
n_F / (n_F + n_R)`; if one of the two is 0 let :math:`b \to \pm \infty` after
that. :math:`X_+(H)`: put :math:`a_k = H` and :math:`b_k \to \infty` for the
logistic and the largest value's law; :math:`a_k \to 0` with :math:`a_k b_k = H`
for the normal, and with :math:`a_k e^{b_k} = H` for the smallest value's.
:math:`\blacksquare`

**Corollary (likelihood-ratio bounds with no end).** *Let* :math:`\hat\ell` *be the least upper
bound of the log-likelihood, and let the law that falls exponentially not be ruled out, with*
:math:`X_+` *its least upper bound over* :math:`H`. *If* :math:`2 (\hat\ell - X_+)` *is below the
critical value of a level, then the values of* :math:`\mu` *that are allowed at that level have no
lower end (those of the* :math:`\alpha` *of a Weibull or a LogLogistic go down to 0), and those of the
spread of a Normal, a LogNormal, a Gumbel or a Weibull have no upper end (its* :math:`\beta` *goes
down to 0). In the mirror image, with* :math:`X_-`, *those of* :math:`\mu` *and* :math:`\alpha` *have
no upper end, nor have those of the spread for a Normal, a LogNormal and a GumbelLEV. At the same level the
time by which a given share has failed has no lower end (0 for a law of the log), and the chance to
survive a given time goes down to 0; in the mirror image the time has no upper end, and the chance
goes up to 1.*

*Proof.* The members at the end of the proof of Theorem 1, for an :math:`H` with :math:`X_+(H)` near
enough to :math:`X_+`, have a log-likelihood that tends to :math:`X_+(H)`, so from some
:math:`k` on they are allowed at the level. Along them :math:`b_k \to \infty` with :math:`a_k` at or
below :math:`H`, so :math:`\mu = - b_k / a_k \to -\infty`, and :math:`\alpha = e^{\mu} \to 0`; and for
the normal and the smallest value's law :math:`a_k \to 0`, so :math:`\sigma = 1 / a_k \to \infty`.
The time by which the share :math:`p` has failed is (its log is) :math:`(z_p - b_k) / a_k`, with
:math:`z_p` the law's own quantile, and :math:`b_k \to \infty` with :math:`a_k` bounded; and at a
given time :math:`a_k y + b_k \to \infty`. :math:`\blacksquare`

The allowed values need not be in one piece. The bound that is given ends at the first value outside
of them, seen from the estimate; it is given as open where the search met no such value on its way.

The mean of a law on the whole line is one of its quantiles. Of other functions, as the mean of a law of
the log or a hazard, nothing is proven here, and their bounds are searched for as those of other data.

The list is the same for the four laws. What differs is how fast each is
approached, and from which side.

**Theorem 2.** *Under the hypotheses of Theorem 1 the likelihood has a highest
point if and only if some member has* :math:`\ell \ge B`. *If* :math:`B =
-\infty` *it has one.*

*Proof.* If every member has :math:`\ell < B` none is the highest, as
:math:`\ell` comes as near to :math:`B` as one likes. Let some member have
:math:`\ell \ge B`. Either no member has more than :math:`B`, and that one is a
highest point. Or some member has :math:`\ell_1 > B`. The members with
:math:`\ell \ge \ell_1` are then a closed and bounded set of the half-plane, by
Theorem 1, and a continuous function has a highest value on it.
:math:`\blacksquare`

Where there is none
-------------------

**Theorem 3.** *If one time explains every row, and* :math:`s^* < e^*` *or some
row is an exact failure, there is no highest point. With an exact failure*
:math:`\ell` *has no upper limit; without one it comes as near to 0 as one likes
and never gets there.*

*Proof.* Take a finite :math:`t` with :math:`s^* \le t \le e^*`, strictly between
the two if :math:`s^* < e^*`. Put the mode at :math:`t` and let :math:`a \to
\infty`.

*Ranges.* If :math:`p_i > l_i` then :math:`p_i \le s^* \le t`, and if
:math:`q_i < r_i` then :math:`q_i \ge e^* \ge t`. Where neither is equal to
:math:`t`, the parts of the window outside the range have a chance that tends to
0 of the window's (Lemma 1), so the row adds :math:`o(1)`. Where one is equal,
the range has at least a fixed share of the chance beside :math:`t`, at least
:math:`\Phi(0) - o(1)` or :math:`1 - \Phi(0) - o(1)`, and the row adds a bounded
amount. That happens only if :math:`s^* = e^*`.

*Exact failures.* One before the end of its window both starts and ends inside,
so it is at :math:`t`, :math:`s^* = e^*`, and it adds at least
:math:`n_i (\log a + h(0)) \to \infty`. One at the end of its own window has
:math:`y_i \le t`. At :math:`y_i = t` the same holds. At :math:`y_i < t` the
density rises all over the window by :math:`\kappa a` a unit or more, from some
:math:`a` on, so the window has a chance of at most the density at :math:`y_i`
over :math:`\kappa a`, and the row adds at least :math:`n_i \log (\kappa a) \to
\infty`.

So with an exact failure :math:`\ell \to \infty`. Without one :math:`s^* < e^*`
and :math:`\ell \to 0`, while each row of each member adds less than 0.
:math:`\blacksquare`

**Theorem 4.** *Let* :math:`s^* = e^* = c` *without an exact failure. Suppose
that one window* :math:`(l^*, r^*]` *starts no later and ends no later than those
of all ranges that end at* :math:`c` *inside theirs, and starts no earlier and
ends no earlier than those of all ranges that start at* :math:`c` *inside theirs,
with* :math:`l^* < c < r^*`. *Then no member is above* :math:`T`. *There is no
highest point, unless every row fills one of the two sides of* :math:`c` *in that
one window. Then every member that gives them the shares* :math:`u` *and*
:math:`v` *is a highest point, and there is a whole curve of them.*

*Proof.* For :math:`e \ge 0` and :math:`x \le y`, :math:`(x - e) / (y - e) \le x /
y`. So the chance of :math:`(l, c]` in the window :math:`(l, r]` only rises when
:math:`l` falls, and when :math:`r` falls to a time not before :math:`c`. A
range that ends at :math:`c` therefore has at most the share :math:`w` that
:math:`(l^*, c]` has in :math:`(l^*, r^*]`, and by the mirror image one that starts
there at most :math:`1 - w`. All other rows add at most 0. So :math:`\ell \le u
\log w + v \log (1 - w) \le T`. If some row is another one, or some step is not
an equality, it is strict for every member. If not, :math:`\ell` depends on
:math:`w` alone, and every :math:`w` between 0 and 1 is that of a curve of
members. :math:`\blacksquare`

**Theorem 4a.** *Suppose that no window has two finite ends, no row has two
finite ends* :math:`p_i, q_i`, *and the units without a window all were found
failed, or all were running. Then there is no highest point.*

*Proof.* The flat law is not ruled out and :math:`A = 0`. Every member has
:math:`\ell < 0`. Theorem 2, or Theorem 3 where one time explains every row.
:math:`\blacksquare`

Four things that are enough
---------------------------

**Theorem 5.** *Suppose that*

1. *some unit whose window has no lower limit was running at some age*
   (:math:`l_i = -\infty`, :math:`p_i` *finite*);
2. *some unit whose window has no upper limit had failed by some age*
   (:math:`r_i = \infty`, :math:`q_i` *finite*);
3. *some unit was running at one age and had failed by another, or failed at a
   known age, in a window without a limit on one side at least;*
4. *no single time explains every row* (:math:`s^* > e^*`).

*For a GumbelLEV let no exact failure be at the end of its own window. Then there
is a highest point.*

*Proof.* The first rules out the law that falls, the second the one that rises,
the third the flat one, and the fourth :math:`T`. So :math:`B = -\infty`, and
Theorem 2 applies. (Each of the four is needed for :math:`B = -\infty`: without it
the limit that it rules out has a finite value.) :math:`\blacksquare`

One unit can do several of these. So the condition is exact on some kinds of data. For a
GumbelLEV the condition on failures at the end of their own windows stays in each.

**Corollary 1.** *Let some unit without a window have failed at a known time. There is a
highest point if and only if no single time explains every row.*

*Proof.* That unit does the first three of Theorem 5, which gives "if". As there is an exact
failure, Theorem 3 gives "only if". (Known to have failed between two times it does the first
three as well, and "if" holds.) :math:`\blacksquare`

**Corollary 2.** *Let every unit be without an upper limit, some failure be at a known time,
and some unit that was watched from the start be more than found failed. There is a highest
point if and only if no single time explains every row.*

*Proof.* The exact failure does the second and the third, the other unit the first. Theorem 3
again gives "only if". :math:`\blacksquare`

**Corollary 3.** *Let every unit be without a lower limit, some failure be at a known time, and
some unit without an upper limit have failed by some age. There is a highest point if and only
if no single time explains every row.*

*Proof.* The mirror image: the exact failure does the first and the third. :math:`\blacksquare`

"Watched from the start" means :math:`l_i = -\infty`. On the log of the age that is
a ``tl`` of 0 or none. For the Normal, the Logistic, the Gumbel and the GumbelLEV
it is none: a ``tl`` of 0 is a window like any other there.

Best answers beside a finite limit
----------------------------------

Where :math:`B` is finite the rows do not decide by comparisons alone. The next
theorem gives a number to work out from the data, whose sign decides in one
direction. Write :math:`\bar g(S)` for the mean of :math:`g(y)` under the limit
law cut to the stretch :math:`S`, and :math:`g(y_i)` for that of an exact failure.

**Theorem 6.** *Let the hypotheses of Theorem 1 hold and* :math:`B` *be finite.
There is a highest point in each of these cases.*

*(a)* :math:`B = X_+(H)` *with* :math:`0 < H < \infty`, *and*

.. math::

    D_+ = \sum_{l_i \text{ finite}} n_i \left[ \bar g(F_i) - \bar g(E_i) \right]
    - \lambda \sum_{l_i = -\infty} n_i \left[ e^{-H q_i} - e^{-H r_i} \right] > 0,

*with* :math:`g = y^2`, :math:`\lambda = 0` *for the normal and the smallest
value's law,* :math:`g = e^{-H y}` *with* :math:`\lambda = 1 / 2` *for the
logistic law and* :math:`\lambda = 1` *for the largest value's. The mirror image
holds for* :math:`X_-`.

*(b)* :math:`B = A`, *and for some* :math:`b`, *with* :math:`\Phi(b) = n_F / (n_F
+ n_R)` *where both are above 0 and any* :math:`b` *where both are 0,*

.. math::

    D_0(b) = h'(b) \sum_{\text{two finite limits}} n_i \left[ \bar y(E_i) - \bar
    y(F_i) \right] + \frac{\varphi(b)}{\Phi(b)} \sum_{l_i = p_i = -\infty} n_i
    (q_i - r_i') - \frac{\varphi(b)}{1 - \Phi(b)} \sum_{r_i = q_i = \infty} n_i
    (p_i - l_i') > 0 ,

*where* :math:`r_i'` *and* :math:`l_i'` *are the limits of the window, 0 where it
has none on that side.*

*(c)* :math:`B = A`, *every window has two finite limits, and*
:math:`\sum_i n_i [\overline{y^2}(F_i) - \overline{y^2}(E_i)] > 0`.

*Proof.* In each case there are members above :math:`B` next to the limit law, and
Theorem 2 applies.

*(a)* Take these members, for a small :math:`\varepsilon > 0`:

- logistic: :math:`a = H`, :math:`\varepsilon = 2 e^{-b}`. Then :math:`\log f =
  -H y - 2 \log (1 + e^{-b} e^{-H y})` but for a constant, that is
  :math:`-H y - \varepsilon e^{-H y} + O(\varepsilon^2)`;
- largest value: :math:`a = H`, :math:`\varepsilon = e^{-b}`, and :math:`\log f =
  -H y - \varepsilon e^{-H y}`;
- normal: :math:`a b = H`, :math:`\varepsilon = a^2 / 2`, and :math:`\log f = -H y
  - \varepsilon y^2`;
- smallest value: :math:`a e^b = H + a`, :math:`\varepsilon = a H / 2`, and
  :math:`\log f = a y - (H + a) (e^{a y} - 1) / a = -H y - \varepsilon y^2 +
  O(\varepsilon^2)`.

The remainders are uniform on bounded sets. In a window without an end they are
at most a polynomial of :math:`y` times :math:`e^{H y / 2}`, times
:math:`\varepsilon^2`, which :math:`e^{-H y}` makes integrable. So for a row with
a finite :math:`l_i` the log of the integral over a set changes by
:math:`-\varepsilon \bar g + o(\varepsilon)`. A unit found failed with
:math:`l_i = -\infty` adds :math:`n_i \log [\Phi(a q_i + b) / \Phi(a r_i + b)]`.
:math:`1 - \Phi(a y + b)` is :math:`\lambda \varepsilon e^{-H y} +
O(\varepsilon^2)` for the logistic and the largest value's law, and smaller than
any power of :math:`\varepsilon` for the other two, as :math:`b = H / a` and
:math:`e^b > H / a`. So :math:`\ell = B + \varepsilon D_+ + o(\varepsilon)`.

*(b)* Let :math:`a \to 0` with :math:`b` held. In a window with two finite limits
:math:`\log f = h(b) + a h'(b) y + O(a^2)`, and :math:`\Phi(a y + b) = \Phi(b) + a
\varphi(b) y + O(a^2)` gives the other two sums. So :math:`\ell = B + a D_0(b) +
O(a^2)`.

*(c)* Take :math:`b = 0`, where :math:`h' = 0` and :math:`h'' < 0`. Then
:math:`\log f = h(0) + h''(0) a^2 y^2 / 2 + O(a^3)`, and :math:`\ell = B +
\frac{1}{2} |h''(0)| a^2 \sum_i n_i [\overline{y^2}(F_i) - \overline{y^2}(E_i)] +
O(a^3)`. :math:`\blacksquare`

In words, for the normal and the smallest value's law: the times in the data are
less spread than the best exponential law, seen through the same windows, would
have them.

Where :math:`D` is below 0, members next to the limit are below :math:`B`. Others
farther from it may still be above. So the converse needs more, and it holds for
the following data.

Every unit entered late
-----------------------

Let every row be an exact failure or a unit still running, no window have an
upper limit, and every :math:`l_i` be finite. Let :math:`d > 0` be the weight of
the failures, :math:`\bar y` their mean, :math:`n(v)` the weight of the units
watched at :math:`v` (:math:`l_i < v < p_i`), :math:`\mathcal T = \int n(v) \, dv`, and
:math:`M = \int v \, n(v) \, dv / \mathcal T`, the *middle of the time watched*.

**Theorem 7.** *For the Weibull and the LogNormal (on the log of the age), the
Gumbel and the Normal (on the age) there is a highest point if and only if*
:math:`\bar y > M` *and no single time explains every row. For the Weibull and the
Gumbel* :math:`\ell` *has no more than one point with a slope of zero. That holds
as well where some* :math:`l_i = -\infty`, *and there is then a highest point if
and only if no single time explains every row.*

*Proof.* First the Weibull and the Gumbel. The hazard is :math:`C e^{a y}` with
:math:`C = a e^b`, and :math:`(a, C)` is one-to-one with :math:`(a, b)`. So

.. math::

    \ell = d \log C + a \, d \, \bar y - C e^{K(a)} , \qquad
    K(a) = \log \int n(v) e^{a v} dv .

For each :math:`a` this has one highest point in :math:`C`, :math:`C = d e^{-K}`,
and no other with a slope of zero. There it is :math:`G(a) = d \log d - d + d (a
\bar y - K(a))`. Every point with a slope of zero is therefore on this path, where
:math:`G' = 0`. :math:`K''` is the variance of :math:`v` under the weight
:math:`n(v) e^{a v}`, which is above 0. So :math:`G` is strictly concave, and
has at most one such point. It has one exactly if :math:`G'` changes sign on
:math:`a > 0`.

:math:`K'(a)` is the mean of :math:`v` under that weight. As :math:`a \to \infty`
it tends to the last time :math:`v^*` at which a unit was watched. No
:math:`p_i` is later. So :math:`G' < 0` in the end, unless every failure is at
:math:`v^*`, and then :math:`G' > 0` always; that is where :math:`v^*` explains
every row. For if one time :math:`t` does, every failure is at :math:`t` and no
:math:`p_i` is later. As :math:`a \to 0`, :math:`K' \to M` if every :math:`l_i` is
finite, and :math:`G' \to d (\bar y - M)`. If some :math:`l_i = -\infty`,
:math:`K' \to -\infty` and :math:`G' \to \infty`.

Now the Normal and the LogNormal, where every :math:`l_i` is finite. If
one time explains every row there is none (Theorem 3). If not, look at the
limits: there is an exact failure, in a window that is open on one side, so
:math:`T`, :math:`A` and :math:`X_-` are ruled out, and

.. math::

    X_+(H) = d \log H - H \mathcal T , \qquad B = d \log (d / \mathcal T) - d
    \quad \text{at} \quad H = d / \mathcal T .

*Let* :math:`\bar y > M`. Under :math:`e^{-H y}` cut to :math:`[c, \infty)` the
mean of :math:`y^2` is :math:`c^2 + 2 c / H + 2 / H^2`. So

.. math::

    D_+ = \sum_i n_i \left[ l_i^2 - p_i^2 + \frac{2 (l_i - p_i)}{H} \right]
    + \sum_{\text{exact}} n_i \left[ \frac{2 y_i}{H} + \frac{2}{H^2} \right]
    = -2 M \mathcal T - \frac{2 \mathcal T}{H} + \frac{2 d \bar y}{H} + \frac{2 d}{H^2}
    = 2 \mathcal T (\bar y - M) > 0 ,

and Theorem 6 (a) applies.

*Let* :math:`\bar y \le M`. The hazard :math:`\alpha(y)` of a normal law rises,
has a concave log and is strictly convex (Sampford 1953). So, by Jensen's
inequality twice,

.. math::

    \frac{1}{d} \sum_{\text{exact}} n_i \log \alpha(y_i) \le \log \alpha(\bar y)
    \le \log \alpha(M) < \log \bar \alpha , \qquad
    \bar \alpha = \frac{1}{\mathcal T} \int n(v) \alpha(v) dv ,

and :math:`\ell = \sum_{\text{exact}} n_i \log \alpha(y_i) - \mathcal T \bar \alpha < d \log
\bar \alpha - \mathcal T \bar \alpha \le B`. No member reaches :math:`B`. (The Weibull's
hazard has the same three properties, and this is a second proof for it.)

*Where some* :math:`l_i = -\infty` the last statement is Corollary 2.
:math:`\blacksquare`

**The mirror image.** Let every row be an exact failure or a unit found failed,
no window have a lower limit, and every :math:`r_i` be finite. Then the same holds
for the GumbelLEV, the Normal and the LogNormal, with the stretches from
:math:`q_i` to :math:`r_i` for the time watched and :math:`\bar y < M` for
:math:`\bar y > M`. An exact failure may be at the end of its own window here,
where it adds no time watched. For the GumbelLEV "no single time explains every
row" then has to be: *the mean of the failures is later than the earliest time*
:math:`v_*` *watched*, which is the sign of :math:`G'` as :math:`a \to \infty`.

For the Logistic, the LogLogistic and the GumbelLEV with late entry the hazard is
not convex, and the proof above does not carry over. The next section has their
condition.

For the Weibull with exact failures only that all entered at one age :math:`u` the
condition is known: Malevergne, Pisarenko and Sornette (2003, arXiv:physics/0305089,
equation 56) and Kızılersü, Kreer and Thomas (2016, Austrian Journal of Statistics
45(3), equation 10) give it as :math:`2 \, \overline{\log(x / u)}^{\, 2} >
\overline{\log^2 (x / u)}`, which is :math:`\bar y > M` for such data. What Theorem 7
adds are different entry ages, units still running and the other three families.

Every unit entered late, for the Logistic, the LogLogistic and the GumbelLEV
----------------------------------------------------------------------------

The data are those of Theorem 7: exact failures, one at least, and units still running, no
upper limits, every :math:`l_i` finite. Write :math:`p_i` for the last age of row :math:`i`,
which is :math:`y_i` for a failure. For the LogLogistic all ages are logs, so no unit may have
entered at the age 0 (one that did has :math:`l_i = -\infty`, and Corollary 2 is the condition).
Sums without a mark are over all rows. Put

.. math::

    N = \sum n_i , \qquad H = \frac{d}{\mathcal T} , \qquad L(a) = d \log a - a \mathcal T , \qquad
    B = L(H) = d \log \frac{d}{\mathcal T} - d ,

.. math::

    D(a) = \sum n_i \left( e^{-a l_i} - e^{-a p_i} \right) - \sum_{\text{exact}} n_i e^{-a y_i} ,
    \qquad D = D(H) .

*The ways out, and the limit of each.* As in the proof of Theorem 7, :math:`T`, :math:`A` and
:math:`X_-` are ruled out by an exact failure. So if no single time explains every row,
:math:`\ell \to -\infty` as :math:`a \to 0`, as :math:`a \to \infty`, and as the mode goes to
:math:`\infty`. One way is left: the mode goes to :math:`-\infty` with :math:`a` held. What the
density loses there the windows give back, the hazard tends to the constant :math:`a`, and
:math:`\ell \to X_+(a) = L(a)`. The best of these limits is :math:`B`, at :math:`a = H`.

In Theorem 6 (a), :math:`D_+ = D / 2` for the logistic law and for the largest value's. So
:math:`D > 0` is enough, and what is to be settled is :math:`D \le 0`.

**Theorem 7a.** *For the Logistic, and for the LogLogistic on the log of the age, let every unit
have entered at the same age* :math:`c`. *There is a highest point if and only if no single time
explains every row and*

.. math::

    \sum n_i \left( 1 - e^{-H (p_i - c)} \right) > \sum_{\text{exact}} n_i e^{-H (y_i - c)} ,

*which is* :math:`D > 0`. *And* :math:`\ell` *has at most one point with a slope of zero.*

*Proof.* A shift of the ages changes neither side, so let :math:`c = 0`. If one time explains
every row there is no highest point (Theorem 3). If none does and :math:`D > 0` there is one
(Theorem 6). There remain :math:`D \le 0` and the number of points with a slope of zero.

*A larger family.* Put :math:`w = e^{-b}`, :math:`q_i = a p_i > 0` and :math:`E_i = e^{q_i}`.
Given that it is above 0, a life has the chance to pass :math:`p_i` and the hazard there

.. math::

    X_i = \frac{1 + w}{E_i + w} , \qquad a Y_i , \quad Y_i = \frac{E_i}{E_i + w} .

Both have a meaning for every :math:`w > -1`, not only for :math:`w > 0`, and :math:`w = 0` is the
exponential law with the rate :math:`a`. Let :math:`\eta = \log a`, :math:`\theta = \log (1 + w)`,
and let :math:`\sum^*` be a sum over the rows with the weight :math:`n_i` for a running unit and
:math:`2 n_i` for a failure. As :math:`\log Y_i = q_i + \log X_i - \theta`,

.. math::

    \ell = d (\eta - \theta) + \sum_{\text{exact}} n_i q_i + \sum\nolimits^* \log X_i

for all :math:`a > 0`, :math:`w > -1`.

*Slopes.* :math:`\partial X_i / \partial \theta = X_i (1 - X_i)`, :math:`\partial X_i / \partial
\eta = - q_i X_i Y_i` and :math:`\partial Y_i / \partial \eta = q_i Y_i (1 - Y_i)`. So

.. math::

    \ell_\theta = \sum\nolimits^* (1 - X_i) - d , \qquad
    \ell_\eta = d + \sum_{\text{exact}} n_i q_i - \sum\nolimits^* q_i Y_i ,

.. math::

    \ell_{\theta \theta} = - \sum\nolimits^* X_i (1 - X_i) , \quad
    \ell_{\theta \eta} = \sum\nolimits^* q_i X_i Y_i , \quad
    \ell_{\eta \eta} = \sum_{\text{exact}} n_i q_i - \sum\nolimits^* \left[ q_i Y_i + q_i^2 Y_i (1 -
    Y_i) \right] .

*Where both slopes are zero, the second derivative is below 0 in every direction.* There
:math:`\sum_{\text{exact}} n_i q_i - \sum^* q_i Y_i = -d`, and :math:`d = \sum^* (1 - X_i)`. So minus
the second derivative along the direction :math:`(\eta, \theta) = (1, t)` is

.. math::

    \sum\nolimits^* \left[ t^2 X_i (1 - X_i) - 2 t q_i X_i Y_i + q_i^2 Y_i (1 - Y_i) + 1 - X_i
    \right] .

Each bracket is above 0 for every :math:`t` if :math:`q^2 X^2 Y^2 < X (1 - X) [q^2 Y (1 - Y) + 1 -
X]`. With :math:`1 - X = (E - 1) / (E + w)` and :math:`1 - Y = w / (E + w)`, and times :math:`(E +
w)^4 / (1 + w)`, that is

.. math::

    q^2 E^2 (1 + w) < (E - 1) \left[ q^2 E w + (E - 1)(E + w) \right] .

The first term on the right taken to the left leaves :math:`q^2 E (E + w) < (E - 1)^2 (E + w)`,
that is :math:`q < e^{q / 2} - e^{-q / 2} = 2 \sinh (q / 2)`, which is true for :math:`q > 0`. Along
:math:`(0, 1)` the second derivative is :math:`\ell_{\theta \theta} < 0`.

*One path.* For a given :math:`a` every :math:`X_i` rises with :math:`w`, from 0 to 1. So
:math:`\ell_\theta` falls, from :math:`\sum^* n - d = N > 0` to :math:`-d < 0`: there is one
best :math:`w(a) > -1`, smooth in :math:`a`. Every point with a slope of zero is on this path. Let
:math:`G(\eta) = \ell(a, w(a))`. Where :math:`G' = 0` both slopes are zero, and :math:`G''` is the
second derivative along some direction :math:`(1, t)`, so :math:`G'' < 0`. So :math:`G'` can go
through 0 only from above 0 to below 0, and does it once at most. That is the last statement of the
theorem.

*Let* :math:`D \le 0`. At :math:`w = 0`, :math:`X_i = e^{-q_i}`, :math:`Y_i = 1`, and

.. math::

    \ell_\theta = D(a) , \qquad \ell_\eta = d - a \mathcal T .

:math:`D(a) = \sum^* (1 - e^{-a p_i}) - d` rises with :math:`a`, from :math:`-d` to :math:`N`. Let
:math:`a_0` be its zero. :math:`D(H) \le 0` says :math:`H \le a_0`. Take a member, :math:`w > 0`.

- If :math:`a \le a_0`, :math:`\ell_\theta \le 0` at :math:`w = 0` and it is below 0 beyond. So
  :math:`\ell(a, w) < \ell(a, 0) = L(a) \le B`.
- At :math:`a_0`, :math:`w(a_0) = 0` and :math:`G' = d - a_0 \mathcal T \le 0`. By what was said of
  :math:`G'`, it is below 0 for all :math:`a > a_0`. So there :math:`\ell(a, w) \le G < \ell(a_0, 0)
  = L(a_0) \le B`.

No member reaches :math:`B`, and by Theorem 2 there is no highest point. (If one time explains
every row :math:`\ell` has no upper limit, so :math:`D > 0` there.) :math:`\blacksquare`

In words, for failures only: the mean of :math:`e^{-(y_i - c) / (\bar y - c)}` has to be below 1/2,
which is what it is for an exponential law. The mirror image is a Logistic with failures and units
found failed, no lower limits, and one age :math:`c` at which every window ends, with :math:`c - y`
in the place of :math:`y - c`.

**A shorter form of the condition.** :math:`D > 0` is :math:`H > a_0`, with :math:`a_0` the one
rate at which :math:`\sum^* e^{-a_0 (p_i - c)} = N`. With :math:`v = - \log (1 + w)`, the log of the
chance to have failed by the entry where :math:`v < 0`, the path of the proof is there at every
:math:`a > 0`, and :math:`a_0` is only where it crosses :math:`v = 0`, the exponential law of the rate
:math:`a_0` (for the LogLogistic a Pareto law). Where :math:`H \le a_0` a fit runs to the exponential
law of the rate :math:`H` from the entry on. For the LogLogistic that is a scale that falls to 0 with
the shape at :math:`H`, and the Pareto law of the index :math:`H`.

*What was known.* For the LogLogistic with failures only that all entered at one age Kreer,
Kızılersü, Guscott, Schmitz and Thomas (2022, arXiv:2210.15155) proved that there is a highest point
if :math:`H > a_0`. They state the converse too (their Corollary 1). What their proofs show for it is
that the limit law is then better than the members next to it. Whether there can be more than one
point with a slope of zero they leave open.

**Theorem 7b.** *Where the units entered at different ages,* :math:`D > 0` *is not needed for the
Logistic and the LogLogistic, with failures only. For the GumbelLEV it is not needed even where all
entered at one age.*

*Proof.* In each of these there is a member above :math:`B`, so there is a highest point by Theorem
2, and :math:`D < 0`.

.. list-table::
   :header-rows: 1
   :widths: 14 40 10 10 14 12

   * - Law
     - Data
     - :math:`B`
     - :math:`D`
     - Member
     - :math:`\ell`
   * - logistic
     - 1 failure at 0.2, seen from 0; 10 failures at 5, seen from 3
     - -17.69
     - -0.155
     - :math:`a = 2`, :math:`b = -10`
     - -15.66
   * - largest value
     - 15 failures at 1 and 1 unit still running at 10, all seen from 0
     - -22.66
     - -0.467
     - :math:`a = 1.6`, :math:`b = -1.6`
     - -22.24

In the first :math:`d = 11` and :math:`\mathcal T = 20.2`, in the second :math:`d = 15` and
:math:`\mathcal T = 25`. No single time explains the rows. For the LogLogistic the ages of the first
are logs. :math:`\blacksquare`

What happens in the first: the early failure fixes the sign of :math:`D`, as the members next to the
limit law lower the hazard most at the earliest ages. A member far from it lowers the hazard
between 3 and 5, where ten units were watched and none failed before the end, and gains more than the
early failure costs. So what happens next to the limit law does not decide. What does is a comparison
of :math:`B` with the highest value on a part of the half-plane that is closed and bounded, and that
the data give.

Let :math:`y_1` be the earliest failure and :math:`v^*` the latest :math:`p_i`. One time explains
every row exactly if :math:`y_1 = v^*`. If not, let :math:`n_1` be the weight of the failures at
:math:`y_1`, let :math:`n_2` and :math:`l^*` be the weight and the entry of a row with :math:`p_i =
v^*`, and put

.. math::

    \kappa = \min (n_1, n_2 / 2) , \qquad \delta = v^* - \max(l^*, y_1) > 0 , \qquad a_2 = \frac{2
    d}{\kappa \delta} \log \frac{2 \mathcal T}{\kappa \delta} .

Count the ages from the first entry, so that the least :math:`l_i` is 0. That changes neither
:math:`B` nor the sign of :math:`D`; let :math:`D` be the number with the ages so counted. Let
:math:`\omega` be :math:`e^{-b}` for the logistic law and :math:`e^{-b} / 2` for the largest value's.

**Theorem 7c.** *For the Logistic, the LogLogistic on the log of the age and the GumbelLEV, let no
single time explain every row and let* :math:`D < 0`. *Let* :math:`K` *be the members with*

.. math::

    \frac{H}{e} \le a \le a_2 , \qquad \omega \ge \omega_1 = \frac{d D^2}{72 N^3} , \qquad m = -
    \frac{b}{a} \le \bar y + \frac{1}{H} ,

*which is a closed and bounded set. Every member outside* :math:`K` *has* :math:`\ell < B`. *So there
is a highest point if and only if* :math:`K` *is not empty and*

.. math::

    \max_K \ell \ge B ,

*and it is then in* :math:`K`.

*Proof.* The hazard is :math:`a r`, with :math:`r = 1 / (1 + u)` for the logistic law and :math:`r =
u / (e^u - 1)` for the largest value's, :math:`u = e^{-(a y + b)}`. Both :math:`r` fall in :math:`u`
and lie between 0 and 1. As the log of the chance to pass an age is minus the integral of the hazard,

.. math::

    \ell = d \log a + \sum_{\text{exact}} n_i \log r(y_i) - a \int n(v) \, r(v) \, dv .

Two facts hold for both laws. *First,* :math:`r(y) \le e^{-a (m - y)^+}`: with :math:`u = e^{a (m -
y)}`, :math:`1 / (1 + u) \le 1 / u`, and :math:`u / (e^u - 1) \le e^{-u / 2}`, where for :math:`u \ge
1` :math:`u / 2 \ge (e / 2) \log u \ge \log u`. *Second,* :math:`r(y) \ge 1 / 2` for :math:`y \ge m`,
as :math:`u \le 1` there and :math:`1 / (e - 1) > 1 / 2`.

*Small* :math:`a`. The last two terms of :math:`\ell` are below 0. So :math:`\ell < d \log a \le B`
where :math:`a \le H / e`.

*Large* :math:`a`. By the first fact the failures at :math:`y_1` add at most :math:`- n_1 a (m -
y_1)^+` to the second term. By the second, the row that ends at :math:`v^*` adds at most :math:`- n_2
(a / 2) (v^* - \max(l^*, m))^+` to the third. Together that is at most :math:`- \kappa \delta a`: if
:math:`m \le l^*`, as :math:`v^* - l^* \ge \delta`; if not, as :math:`(m - y_1)^+ + (v^* - m)^+ \ge v^*
- y_1 \ge \delta`. So :math:`\ell \le d \log a - \kappa \delta a`. A logarithm is below its tangent, here
that at :math:`2 d / (\kappa \delta)`:

.. math::

    \ell - B \le d \log \frac{2 d}{\kappa \delta} - d + \frac{\kappa \delta a}{2} - \kappa \delta a - B
    = d \log \frac{2 \mathcal T}{\kappa \delta} - \frac{\kappa \delta a}{2} ,

below 0 for :math:`a > a_2`. (:math:`\kappa \delta \le \mathcal T / 2`, so :math:`a_2 > 0`.)

*A late mode.* By the first fact :math:`\ell < d \log a - d a (m - \bar y)`. That is at most
:math:`B` where :math:`m - \bar y \ge [\log (a / H) + 1] / a`. The right side is highest at :math:`a =
H`, where it is :math:`1 / H`.

*A mode far before the data.* Let :math:`w = e^{-b}`, so :math:`u = w e^{-a y}`, and let
:math:`\omega \le \omega_1`. From :math:`\ell` take away :math:`L(a)`:

.. math::

    \ell - L(a) = a \int n(v) (1 - r(v)) \, dv + \sum_{\text{exact}} n_i \log r(y_i) .

For the logistic law :math:`1 - r \le u` and :math:`- \log r = \log (1 + u) \ge u - u^2 / 2`. For the
largest value's :math:`1 - r \le u / 2`, as :math:`u \coth (u / 2) \ge 2`, and :math:`- \log r = u / 2 +
\log [\sinh (u / 2) / (u / 2)] \ge u / 2`. And :math:`a \int n(v) e^{-a v} dv = \sum n_i (e^{-a l_i} -
e^{-a p_i})`. So for both

.. math::

    \ell - L(a) \le \omega D(a) + \frac{\omega^2}{2} \sum_{\text{exact}} n_i e^{-2 a y_i} \le \omega D(a) +
    \frac{\omega^2 d}{2} .

Let :math:`\epsilon = |D| / (4 N)`, at most 1/4 as :math:`|D| \le d \le N`.

- *Where* :math:`|a / H - 1| \le \epsilon`. The slope of :math:`D(a)` is :math:`\sum n_i (p_i e^{-a p_i} -
  l_i e^{-a l_i}) + \sum_{\text{exact}} n_i y_i e^{-a y_i}`, in size at most :math:`2 N / (e a)`, as
  :math:`t e^{-a t} \le 1 / (e a)`. For :math:`a \ge 3 H / 4` that is below :math:`N / H`. So :math:`D(a)
  \le D + N \epsilon < D / 2`, and :math:`\ell - L(a) < \omega (D + \omega d) / 2 < 0`, as :math:`\omega_1 <
  |D| / d`. And :math:`L(a) \le B`.
- *Elsewhere.* With :math:`x = a / H`, :math:`B - L(a) = d (x - 1 - \log x)`, which is at least :math:`d
  \epsilon^2 / 3`: it is convex with its lowest point at 1, :math:`- \log (1 - \epsilon) - \epsilon \ge
  \epsilon^2 / 2`, and :math:`\epsilon - \log (1 + \epsilon) \ge \epsilon^2 / 2 - \epsilon^3 / 3`. And
  :math:`D(a) \le N`, :math:`\omega \le 1`, so :math:`\ell - L(a) \le 3 N \omega / 2`. For :math:`\omega <
  \omega_1` that is below :math:`d \epsilon^2 / 3 = d D^2 / (48 N^2)`.

So every member outside :math:`K` has :math:`\ell < B`. :math:`K` is closed, :math:`a` is bounded on it
above and away from 0, and :math:`b` lies between :math:`- a_2 (\bar y + 1 / H)^+` and a number set by
:math:`\omega_1`. A continuous function has a highest value on it. If that is at least :math:`B` there is
a highest point by Theorem 2, and it is in :math:`K`. If not, or if :math:`K` is empty, no member reaches
:math:`B`, and there is none. :math:`\blacksquare`

So the exact condition is a comparison of two numbers, and not a rule on the records. :math:`B` is a
formula. The other is the highest value of a smooth function on a set that the data give, and Theorem 12
says how to enclose it. That ends in a finite number of steps unless :math:`\max_K \ell` is
:math:`B` itself. Whether a shorter condition exists is **not proven** either way. For the GumbelLEV the
square in the last display falls away: :math:`\ell \le L(a)` wherever :math:`D(a) \le 0`, so only the
:math:`a` with :math:`D(a) > 0` need be looked at.

**Theorem 7d.** *Let no single time explain every row. (a) If all ages* :math:`l_i, p_i` *and weights
are fractions of whole numbers, on the scale on which the law has a place and a spread, then* :math:`D
\ne 0`. *(b) Let* :math:`D = 0`, *count the ages
from the first entry, and put*

.. math::

    C = \frac{H^2}{d} \left[ \sum n_i \left( p_i e^{-H p_i} - l_i e^{-H l_i} \right) + \sum_{\text{exact}}
    n_i y_i e^{-H y_i} \right]^2 + S ,

.. math::

    S = \sum_{\text{exact}} n_i e^{-2 H y_i} - R \text{ (logistic law)} , \qquad S = - \frac{1}{3}
    \Big[ \sum_{\text{exact}} n_i e^{-2 H y_i} + R \Big] \text{ (largest value)} ,

*with* :math:`R = \sum n_i (e^{-2 H l_i} - e^{-2 H p_i})`. *If* :math:`C > 0` *there is a highest point.
If* :math:`C < 0` *Theorem 7c holds with some other* :math:`\omega_1 > 0`.

*Proof.* (a) :math:`H` is a fraction too, and above 0. Gather the terms of :math:`D` with the same age:
:math:`D = \sum_j c_j e^{-H t_j}` with different fractions :math:`H t_j` and fractions :math:`c_j`. By the
theorem of Lindemann and Weierstrass such a sum is 0 only if every :math:`c_j` is. But the :math:`c_j` add
up to :math:`-d`.

(b) Let :math:`x = a / H - 1` and :math:`\omega` be small. :math:`L(a) = B - d x^2 / 2 + O(x^3)`. For the
logistic law :math:`1 - r = u - u^2 + \ldots` and :math:`\log r = - u + u^2 / 2 - \ldots`; for the largest
value's, with :math:`u = 2 \omega e^{-a y}`, :math:`1 - r = u / 2 - u^2 / 12 + \ldots` and :math:`\log r = -
u / 2 - u^2 / 24 + \ldots`. And :math:`a \int n(v) e^{-2 a v} dv = \frac{1}{2} \sum n_i (e^{-2 a l_i} - e^{-2 a
p_i})`. So, with :math:`D'` for the bracket, the slope of :math:`D(a)` at :math:`H`,

.. math::

    \ell = B - \frac{d x^2}{2} + \omega x H D' + \frac{\omega^2 S}{2} + O \left( (|x| + \omega)^3 \right) .

At :math:`x = \omega H D' / d` the three terms are :math:`\omega^2 C / 2`. If :math:`C > 0` members next to
the limit law are above :math:`B`, and Theorem 2 applies. If :math:`C < 0` the quadratic form is below 0
in every direction, so for some :math:`\epsilon > 0` every member with :math:`|x| \le \epsilon` and
:math:`\omega \le \epsilon` has :math:`\ell < B`. For :math:`|x| > \epsilon` the last part of the proof of
Theorem 7c holds as it stands. So do its other parts, which do not use :math:`D`. :math:`\blacksquare`

So with the Logistic and the GumbelLEV a tie :math:`D = 0` cannot come from ages written in
decimals and whole weights. The logs of the LogLogistic are not fractions, and (a) says nothing of
them. If :math:`C = 0` as well a later term would be needed: **not proven**, but for the Logistic and
the LogLogistic with one age of entry, where Theorem 7a settles :math:`D = 0`: there is none.
(So :math:`C > 0` cannot occur there with :math:`D = 0`.)

**Theorem 7e.** *With two entry ages* :math:`\ell` *can have two peaks for the LogLogistic, and so for
the Logistic on the logs, with failures only: ten units that entered at 10 and failed at 15, and one
that entered at 1 and failed at 4.*

*Proof.* **This step rests on a computation**, of the kind of that in Theorem 9a. Take the shape and
the scale for the parameters, and :math:`\ell` for the log of the age. With the shape from 2 to 3.6 and
the scale from 2 to 8.8, :math:`\ell` is above -1.048 at (2.77, 5.63) and below -1.089 on the whole
border. With the shape from 4.1 to 10 and the scale from 11.3 to 17 it is above -0.845 at (6.27, 14.03)
and below -1.011 on the border. So the highest value on each rectangle is inside it, and is a peak.
The rectangles do not meet. :math:`\blacksquare`

(The computation is in ``research/best_answer/loglogistic_one_entry/entry_ages.py``.) So the last
statement of Theorem 7a needs the one entry age. With units found failed, or failed in a range,
:math:`G` need not be concave even with one entry age, and whether there can be two peaks then is
**not known**.

Failures through any windows, for the Normal
--------------------------------------------

**Theorem 8.** *Let every row be an exact failure, in any windows, for the Normal
or the LogNormal, and let no single time explain every row. Then* :math:`\ell`
*has at most one point with a slope of zero, which is its highest. There is one if
and only if* :math:`B = -\infty` *or, with* :math:`H` *the rate, of either sign or
0, at which* :math:`B` *is reached,*

.. math::

    \sum_i n_i y_i^2 < \sum_i n_i \, \overline{y^2}(F_i) ,

*the mean on the right being that of the law* :math:`e^{-H y}` *cut to the
window.*

*Proof.* Put :math:`\eta = -a b` and :math:`k = a^2`. Then :math:`(\eta, k)` with
:math:`k > 0` is one-to-one and smooth with :math:`(a, b)`, and

.. math::

    \ell = \sum_i n_i \left[ \eta y_i - \frac{k y_i^2}{2} - A_i(\eta, k) \right] ,
    \qquad A_i = \log \int_{F_i} e^{\eta y - k y^2 / 2} dy .

:math:`A_i` is convex, strictly, as the second derivative along any direction is
the variance of :math:`y \, d\eta - y^2 dk / 2` over the window, which is not
constant. So :math:`\ell` is strictly concave. That gives the first statement.
It is concave and continuous also with the points of the edge :math:`k = 0` at
which every :math:`A_i` is finite: those are the exponential laws and the flat one,
and there :math:`\ell` is :math:`X_\pm` or :math:`A`. (:math:`T` is ruled out by the
exact failures. Where a window is open to the right, :math:`\eta < 0` there, where
one is open to the left :math:`\eta > 0`, and where both are found :math:`B =
-\infty`.) By Theorem 1, :math:`\ell` with this edge has a highest point
:math:`\theta^*`, the only one. There is a highest point with :math:`k > 0` exactly
if :math:`\theta^*` is not on the edge.

Let :math:`\eta^* = -H` be the best point of the edge. There :math:`\ell` has a
slope, 0 along the edge, and :math:`\frac{1}{2} \sum_i n_i [\overline{y^2}(F_i) -
y_i^2]` in :math:`k`. If that is above 0, points with :math:`k > 0` are higher. If
not, the tangent plane at :math:`\eta^*` is nowhere above :math:`B` for :math:`k \ge
0`, and :math:`\ell` lies below it, strictly but at :math:`\eta^*`.
:math:`\blacksquare`

A GumbelLEV with a failure at the end of its own window
-------------------------------------------------------

**Theorem 9.** *For a GumbelLEV let* :math:`s^* > e^*`, *and let some exact
failures be at the ends* :math:`x_i = r_i < e^*` *of their own windows. Put*

.. math::

    \Gamma = \sum_{x_i = r_i < e^*} n_i (e^* - x_i) -
    \sum_{p_i > l_i , \; p_i > e^*} n_i \left( p_i - \max(l_i, e^*) \right) .

*If* :math:`\Gamma \ge 0` *then* :math:`\ell` *has no upper limit. If*
:math:`\Gamma < 0`, *or if every failure at the end of its own window is at or
after* :math:`e^*`, *Theorems 1, 2, 5 and 6 hold as they stand.*

*Proof.* Only case 4 of Theorem 1 used the hypothesis. Let :math:`a_k \to \infty`
and :math:`m_k \to m`, finite.

*What each row adds.* The reversed hazard of the law is :math:`a e^{-z}`. So a
failure at the end :math:`x_i` of its own window adds :math:`n_i [\log a_k + a_k
(m_k - x_i)] + O(1)` where :math:`x_i < m`, and where :math:`x_i = m` at most
:math:`n_i [a_k (m_k - x_i)^+ + \log a_k + C]`, as :math:`m_k` can come to
:math:`m` from above as slowly as it likes. A row that starts inside after :math:`m` adds at most
:math:`n_i [-a_k (p_i - \max(l_i, m_k)) + C \log a_k]`: from :math:`m_k + (\log
a_k) / a_k` on the density falls by at least :math:`a_k - 1` a unit. Use Lemma 1,
and for an exact failure Lemma 2 on a stretch of :math:`1 / a_k`. A row that ends
inside before :math:`m` loses, by Lemma 1 with the rate :math:`a_k (e^{a_k (m_k -
c)} - 1)` at a time :math:`c` between the two, an exponential of :math:`a_k`,
which outweighs all these. So :math:`\ell \to -\infty` unless :math:`m \le e^*`.
Then :math:`\ell \le a_k \Gamma(m_k) + C \log a_k`, with

.. math::

    \Gamma(t) = \sum_{x_i = r_i} n_i (t - x_i)^+ - \sum_{p_i > l_i} n_i \left(
    p_i - \max(l_i, t) \right)^+ .

This is continuous and does not fall as :math:`t` rises, so its limit is at most
:math:`\Gamma(e^*) = \Gamma`. If :math:`\Gamma < 0`, :math:`\ell \to -\infty` in
case 4, which is what Theorem 1 needs. If no such failure is before :math:`e^*`,
:math:`\Gamma < 0` as well: the row at which :math:`s^* > e^*` is reached is in the
second sum.

*Let* :math:`\Gamma \ge 0`, *with a failure* :math:`x_i < e^*`. Put
:math:`m_k = e^*`. Every estimate above holds the other way round but for a
constant: :math:`\varphi(z) \ge e^{-z - 1}` and :math:`1 - \Phi(z) \le e^{-z}` for
:math:`z \ge 0`, and a range that ends or starts inside at :math:`e^*` has a
share that tends to :math:`e^{-1}` or :math:`1 - e^{-1}`. So :math:`\ell \ge a_k
\Gamma + (\log a_k) \sum_{\text{exact}} n_i - C \to \infty`.
:math:`\blacksquare`

The mirror image is a Weibull or a Gumbel with a failure at the *start* of its own
window, which the data cannot have.

What is left open
-----------------

For the seven families every set of data is settled by Theorems 3 to 9 except
those with a finite :math:`B` for which all of these hold:

- no member with :math:`\ell \ge B` is known;
- the number :math:`D` of Theorem 6 for the best limit is not above 0, or the best
  limit is :math:`T`;
- the data are not of the kinds in Theorems 4, 4a, 7, 7a and 8.

(For the kinds in Theorem 7c the first of these is settled by a computation on a set that is
closed and bounded, given beforehand.)

If :math:`D < 0`, or the best limit is :math:`T`, a computation can settle the data
in hand: it finds a member above :math:`B`, or Theorem 12 shows that there is none.
No condition on the data is known that says beforehand which of the two it will
be. If :math:`D = 0`, for the flat law in (c) as well as in (b), or two limits are
equally good, that computation does not end, and the next term of the expansion
would be needed. **Not proven.** (For the Normal with failures only, and for the
Weibull and the Gumbel with late entry, :math:`D = 0` is settled: there is none.)

How many peaks
--------------

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - Families
     - Data
     - Peaks
   * - Weibull, Gumbel, Normal, LogNormal
     - exact failures and running units, no upper limits
     - one (Theorems 7 and 8a)
   * - GumbelLEV, Normal, LogNormal
     - exact failures and units found failed, no lower limits
     - one (the mirror images)
   * - Logistic, LogLogistic
     - exact failures and running units, no upper limits, all entered at one age
     - one (Theorem 7a)
   * - Logistic, LogLogistic
     - exact failures, no upper limits, two entry ages
     - there can be two (Theorem 7e)
   * - Normal, LogNormal, Gamma, Beta, InverseGaussian
     - exact failures, any windows
     - one (Theorems 8, 13 and 14)
   * - Gompertz
     - exact failures and running units, no upper limits
     - one (Theorem 16)
   * - all
     - exact failures with late entry, running units and units found failed (Gompertz: also
       with some windows that have an end)
     - there can be two (Theorem 9a)
   * - Logistic, LogLogistic
     - exact failures, any windows
     - no limit (Theorem 10)

"One" means one at most, and no other point with a slope of zero. Between these lines the
most that there can be is **not known**.

**Theorem 8a.** *Let every row be an exact failure, one at least, or a unit still running, and
no window have an upper limit. For the Normal and the LogNormal* :math:`\ell` *then has at most
one point with a slope of zero, and such a point is its only highest one.*

*Proof.* Let :math:`\alpha = \varphi / (1 - \Phi)` be the hazard of the standard normal. Write
:math:`g = \alpha - v`, :math:`M = 1 / g`, :math:`N = dM / dv`,

.. math::

    e = \frac{M^2 (1 - N)}{1 + N} , \qquad K = M (1 + N) , \qquad x = v + M ,

and a dot for a slope in :math:`x`. These follow from :math:`\alpha' = \alpha g`:

.. math::

    N = M^2 - v M - 1 , \quad g' = -N g^2 , \quad \alpha'' = \alpha g^2 (1 - N) , \quad
    \frac{dx}{dv} = 1 + N ,

.. math::

    M \dot N = N - e , \qquad \dot K = 2 N - e , \qquad M \dot e = \frac{2 e (e - N^2)}{1 -
    N^2} .

*Step 1. At every* :math:`v`: :math:`0 < N < 1`, :math:`N^2 < e < N`, :math:`2 e > N` *and*
:math:`0 < \ddot K < 2 \dot N`. Each says that some :math:`d(v) > 0`. That holds everywhere if
it does for all large :math:`v` and if :math:`d' < 0` wherever :math:`d = 0`; for at its last
zero :math:`d` would go from 0 to above 0. For large :math:`v`, from :math:`(1 - \Phi) /
\varphi = 1/v - 1/v^3 + 3/v^5 - 15/v^7 + \ldots`,

.. math::

    N = 1 - \frac{2}{v^2} + \ldots , \quad N - e = \frac{2}{v^2} + \ldots , \quad e - N^2 =
    \frac{8}{v^4} + \ldots , \quad \Delta = \frac{48}{v^6} + \ldots ,

with :math:`\Delta = N - N^3 - e + 2 e N^2 - e^2`, for which :math:`\ddot K = 2 \Delta / (M (1 -
N^2))`. At the zeros, in this order:

- :math:`N = 0`: :math:`M \, dN / dv = -M^2 < 0`. :math:`1 - N = 0`: :math:`M \, dN / dv = 2`. So
  :math:`0 < N < 1`, :math:`e > 0`, and :math:`x` rises with :math:`v`, from :math:`-\infty` to
  :math:`\infty`. From here on slopes in :math:`x` will do.
- :math:`N - e = 0`: :math:`\dot N = 0` and :math:`M \dot e = 2 N^2 / (1 + N) > 0`. So
  :math:`\dot N > 0`.
- :math:`e - N^2 = 0`: :math:`\dot e = 0`, and the slope is :math:`-2 N \dot N < 0`. So
  :math:`\dot e > 0`.
- :math:`2 e - N = 0`: the slope times :math:`M` is :math:`N^2 (1 - 2 N) / (1 - N^2) - N / 2`,
  below 0 as :math:`3 N^2 - 2 N + 1 > 0`.
- :math:`\Delta = 0`: there :math:`\dot e = 2 \dot N`, and :math:`\dot \Delta = -\dot N (1 - N) (1
  + N + 4 e) < 0`. And :math:`\ddot K = 2 \dot N - \dot e < 2 \dot N`.

*Step 2. For a given* :math:`v_0`, *with a subscript 0 for the values there and* :math:`\tau = x -
x_0`, *let*

.. math::

    D = K - K_0 + e_0 \tau - 2 \tau N + \tau^2 N / M .

*Then* :math:`0 < D < \tau^2 / M` *at every other* :math:`v`.

*Above.* By Taylor's theorem with the integral form of the rest, :math:`K - K_0 = (2 N_0 - e_0)
\tau + \tau^2 \int_0^1 (1 - t) \ddot K dt` and :math:`N - N_0 = \tau \int_0^1 \dot N dt`, both
taken at :math:`x_0 + t \tau`. So

.. math::

    \frac{\tau^2}{M} - D = \frac{\tau^2 (1 - N)}{M} + \tau^2 \int_0^1 \left[ 2 \dot N - (1 - t)
    \ddot K \right] dt > 0 .

*Below, for* :math:`v > v_0`. :math:`K` is convex in :math:`x`, so :math:`D \ge \tau [\tau N / M -
2 (N - N_0)]`. With :math:`P = M / N`, :math:`P` times the bracket is :math:`W(v) - W(v_0)`,
:math:`W = v - M + 2 N_0 P`. As :math:`P' = (e (1 + N) - N) / N^2`, :math:`W' = 1 - N + 2 N_0
P'` is above 0 where :math:`P' \ge 0`, and where it is not, :math:`N_0 < N` gives :math:`W' > 1 -
N + 2 N P' = (1 + N) (2 e - N) / N > 0`.

*Below, for* :math:`v < v_0`. Put :math:`s = -\tau > 0`, :math:`J = K_0 - K + e_0 s`, above 0 as
:math:`\dot K = 2 N - e > 0`, and :math:`Q = P D = s^2 + 2 s M - P J`. Next to :math:`v_0`,
:math:`D = \tau^2 e_0 (1 - e_0) / ((1 - N_0^2) M_0) + \ldots > 0`. If :math:`Q` had a zero below
:math:`v_0`, then :math:`Q' \ge 0` at the last one. There

.. math::

    Q' = C - P' J , \qquad C = -2 s + (1 + N) P (e_0 - e) .

By convexity :math:`J \ge (2 N - e + e_0) s`. With :math:`s^2 + 2 s M = P J` and :math:`P N = M`
this gives :math:`s \ge P (e_0 - e)`, so :math:`C \le -(1 - N) s < 0`. If :math:`P' \ge 0` then
:math:`Q' < 0`, which is a contradiction. If :math:`P' < 0` let :math:`f = -P' > 0`. As :math:`1 -
f = (1 - N)(M^2 - N) / N^2` and :math:`M^2 - N = 1 + v M = \alpha M > 0`, :math:`f < 1`. From

.. math::

    C + J = (e_0 - e)(P + v) - 2 (1 - e_0)(v_0 - v) , \qquad P + v = \frac{(1 + N)(M^2 - N)}{M
    N} ,

:math:`-Q' = (1 - f)(-C) - f (C + J) \ge (e_0 - e) [(1 - f)(1 - N) P - f (P + v)] + 2 f (1 -
e_0)(v_0 - v)`. Here :math:`e_0 > e`, and the bracket is :math:`(M^2 - N) M / N` times :math:`(1
- N)^2 / N^2 - f (1 + N) / M^2`. That is not below 0 where :math:`P^2 (1 - N)^2 \ge f (1 + N)`,
which with :math:`M^2 (1 - N) = e (1 + N)` says :math:`2 e \ge N`. The last term is above 0, as
:math:`e_0 < N_0 < 1`. So :math:`Q' < 0` again.

*Step 3.* Write :math:`\beta` for :math:`a` and :math:`c` for :math:`b`, so :math:`z = \beta y +
c`. As :math:`\varphi = \alpha (1 - \Phi)` and :math:`1 - \Phi = \exp(-\int \alpha)`,

.. math::

    \ell = \sum_{\text{exact}} n_i \left[ \log \beta + \log \alpha(z_i) \right] - \int \alpha(v)
    \, d\nu(v) ,

:math:`\nu` counting the units watched at :math:`v = z`. For a given :math:`\beta` this is
strictly concave in :math:`c` (:math:`(\log \alpha)'' = g' < 0`, :math:`\alpha'' > 0`), and it
goes to :math:`-\infty` both ways. So it has one best :math:`c(\beta)`, smooth in :math:`\beta`,
and with :math:`G(\beta) = \ell(\beta, c(\beta))` the slope of :math:`\ell` is zero exactly where
:math:`c = c(\beta)` and :math:`G' = 0`. It is enough that :math:`G'' < 0` there: :math:`G'` then
goes from above 0 to below 0 at every zero, and has one at most.

:math:`G''` is the second derivative of :math:`\ell` along some direction :math:`(1, \gamma)`, in
which :math:`z` moves at the rate :math:`y + \gamma = (z - A) / \beta`, with :math:`A = c - \beta
\gamma`. Written out it is, times :math:`\beta^2`,

.. math::

    - \sum_{\text{exact}} n_i \, q(z_i) - \int \alpha \, (t^2 - q) \, d\nu , \qquad t = 1 + (v -
    A) g , \quad q = 1 - (v - A)^2 g' .

The slope being zero says :math:`\sum n_i g(z_i) = \int \alpha g \, d\nu` (in :math:`c`) and
:math:`\sum n_i (1 + z_i g(z_i)) = \int \alpha (1 + v g) \, d\nu` (:math:`\beta` times that in
:math:`\beta` and :math:`c` times that in :math:`c`). So :math:`\sum n_i w(z_i) = \int \alpha w
\, d\nu` for each :math:`w = g (\lambda_1 + \lambda_2 x)`. Take the :math:`v_0` with :math:`x_0 =
A`, :math:`\lambda_2 = e_0` and :math:`\lambda_1 = -K_0 - e_0 x_0`. Then

.. math::

    w + q = g D , \qquad t^2 - q - w = g \left( \tau^2 / M - D \right) ,

both above 0 but at :math:`v_0`, by step 2. So :math:`- \sum n_i q(z_i) \le \sum n_i w(z_i) = \int
\alpha w \, d\nu < \int \alpha (t^2 - q) \, d\nu`, strictly as some time is watched. That is
:math:`G'' < 0`. :math:`\blacksquare`

(The first terms of the expansions for large :math:`v` in step 1, up to that of :math:`\Delta`, were
worked out by a program for symbols and not by hand.)

**Theorem 9a.** *For every family on this page there are data on which* :math:`\ell` *has at least
two peaks. For all but the Gompertz they are exact failures seen from a late start, units found
failed, and units still running.*

*Proof.* First for all but the Gompertz. Take :math:`n_1` failures at 10, seen from :math:`l_1`, :math:`n_2` units without a window
found failed by 10, and :math:`n_3` still running at 10, seen from :math:`l_3`:

.. list-table::
   :header-rows: 1
   :widths: 30 26 22 22

   * - Family
     - :math:`(l_1, l_3; \, n_1, n_2, n_3)`
     - :math:`\ell` inside, above
     - :math:`\ell` on the border, below
   * - Normal
     - (9, 0; 2, 20, 1)
     - -3.92
     - -4.11
   * - LogNormal
     - (2, 9; 1, 5, 2)
     - -1.12
     - -1.30
   * - Gumbel
     - (5, 7; 5, 5, 5)
     - -15.13
     - -15.25
   * - Weibull
     - (9, 5; 2, 10, 1)
     - -0.19
     - -0.32
   * - Logistic
     - (9, 0; 1, 20, 1)
     - -4.99
     - -5.09
   * - LogLogistic
     - (2, 9; 1, 5, 2)
     - -2.08
     - -2.23
   * - GumbelLEV
     - (1, 9; 1, 5, 2)
     - -4.37
     - -4.41
   * - Gamma
     - (2, 0; 2, 50, 1)
     - -7.10
     - -7.55
   * - Beta (ages over 20)
     - (2, 0; 5, 50, 1)
     - -12.50
     - -13.93
   * - InverseGaussian
     - (5, 0; 1, 50, 1)
     - -4.47
     - -4.89
   * - BirnbaumSaunders
     - (9, 0; 5, 50, 1)
     - 9.87
     - 8.49

(For the four families on the age itself :math:`l_3 = 0` is a window from 0 on. For the others it is
none. The values leave out a constant.)

*There is a peak.* **This step rests on a computation.** In each case there is a rectangle of the
two parameters with a point inside at which :math:`\ell` is above the first number, while on the
whole border it is below the second. The border is cut into 16,000 pieces, and on each every term of
:math:`\ell`, which rises or falls with each of its arguments, is taken at the end where it is the
highest. So the highest value on the rectangle is inside it. (The rectangles are in
``research/best_answer/highest_peak/a_peak_beside_one_time.py``.)

*There are two.* The time 10 explains every row here. Now let the :math:`n_2` units be found failed
by :math:`10 - \epsilon`. On the rectangle :math:`\ell` changes by as little as one likes for a small
:math:`\epsilon`, so the peak in it stays. No single time explains every row any more: :math:`s^* =
10 > e^* = 10 - \epsilon`. The best limit :math:`B` stays below a number that does not depend on
:math:`\epsilon`, as :math:`T` is ruled out and the units found failed add at most 0 to the others.
And a member with its mode at 10 and a spread of the size of :math:`\epsilon` has :math:`\ell \ge n_1
\log (1 / \epsilon) - C`, as the other rows stay bounded there. So for a small :math:`\epsilon` there
is a highest point, far above every value on the rectangle, and it is a second peak.

Now the Gompertz. The data are failures at 5 (2 units) and 3 (3 units), seen from 2 to 9; at 4 (3),
seen from 2 to 5; at 1 (1), seen from 0 to 5; one unit that entered at 2 and was found failed by 6;
and 3 watched from 0 and still running at 5. There are two rectangles that do not meet, with the
hazard at 4 for the second parameter. One holds the hazard :math:`0.109 \, e^{-0.251 y}`, with
:math:`\ell > -16.05` there and :math:`\ell < -16.74` on its border; the other :math:`0.0348 \,
e^{0.595 y}`, with :math:`\ell > -16.49` there and :math:`\ell < -16.85` on its border. Both by the
same kind of computation. So there is a peak in each. :math:`\blacksquare`

**Theorem 10.** *For every* :math:`K` *there are data, exact failures seen through
windows, on which the likelihood of the Logistic has at least* :math:`K` *peaks.
There are data with two highest points.*

*Proof.* Take :math:`K` failures at :math:`j D`, :math:`j = 1, \ldots, K`, each in
the window from :math:`j D - 1` to :math:`j D + 1`, and :math:`N` failures at
:math:`(K + 1) D + \delta`, in windows from :math:`(K + 1) D` without an end, with
:math:`\delta = 1 / 4`. Let the mode be :math:`j D + s`, with :math:`(a, s)` in a
closed and bounded set, and :math:`D \to \infty`. Every other window is then far
from the mode, and the law in it tends to :math:`e^{\pm a y}`. So, uniformly,

.. math::

    \ell \to F(a, s) = N (\log a - a \delta) + (K - 1) E(a) + W(a, s) ,

.. math::

    E(a) = - \log \int_{-1}^{1} e^{a y} dy , \qquad
    W(a, s) = \log \frac{a \, \varphi(a s)}{\Phi(a (1 - s)) - \Phi(-a (1 + s))} ,

the same for every :math:`j`. At :math:`a = 4`, :math:`W(4, 0) = - \log \tanh 2 =
0.0366`, while :math:`E(4) = - \log (\sinh(4) / 2) = -2.61`. As :math:`|s| \to
\infty`, :math:`W(a, s) \to E(a)`, uniformly for :math:`a` between 3 and 5. The
first term is highest at :math:`a = 1 / \delta = 4`. Take a small :math:`\epsilon
> 0`, so that the rest of :math:`F` changes little for :math:`a` within
:math:`\epsilon` of 4, then :math:`S` so large that :math:`W(a, \pm S) < -2` there,
then :math:`N` so large that :math:`F(4 \pm \epsilon, s) < F(4, 0) - 1` for
:math:`|s| \le S`. On the border of the rectangle :math:`|a - 4| \le \epsilon`,
:math:`|s| \le S` then :math:`F < F(4, 0) - 1`, but for a change as small as one
likes. For a large :math:`D` the same holds of :math:`\ell`, so its highest value on
each of the :math:`K` rectangles is inside, and is a peak. The rectangles do not
meet.

*Two equally good.* Take :math:`K = 2` with the failures at :math:`\pm D`, windows from
:math:`\pm D - 1` to :math:`\pm D + 1`, and :math:`N` failures on *both* sides: at
:math:`3 D + \delta` in windows from :math:`3 D` without an end, and at :math:`-3 D -
\delta` in windows to :math:`-3 D` without a start. By Theorem 5 there is a highest point
(the failures on the left do the first and the third, those on the right the second, and no
single time explains the two in the middle). The data are their own mirror image. So if
the highest point has the mode :math:`m`, the member with the mode :math:`-m` and the same
:math:`a` is as good. It is enough to show that :math:`m \ne 0`.

At the member with :math:`a = 4` and the mode :math:`D`, :math:`\ell \to 2 N (\log 4 - 1) +
E(4) + W(4, 0)`. Now let the mode be 0, with any :math:`a`. A failure on the right adds

.. math::

    \log \left[ a \, e^{-a \delta} \, \frac{1 + e^{-3 a D}}{(1 + e^{-3 a D - a \delta})^2}
    \right] .

The fraction is at most 1 where :math:`a \delta \le \log 2`, and at most :math:`1 + e^{-3 a
D}` elsewhere, where :math:`a > 2`. So those :math:`2 N` add at most :math:`2 N (\log a - a
\delta) + o(1)`, for all :math:`a` at once. The two in the middle add at most :math:`2 \log
(K' \max(a, 1))`, by Lemma 3 with :math:`K'` for its :math:`K`. For :math:`a` away from 4 that
is less than the above, if :math:`N` is large. For :math:`a` within :math:`\epsilon` of 4 the
two in the middle tend to :math:`2 E(a)`, which is lower than :math:`E(4) + W(4, 0)` by more
than 2. So for a large :math:`N`, and then a large :math:`D`, no member with the mode 0 is the
highest point. :math:`\blacksquare`

On the log of the age this is a LogLogistic. A search on such data can stop at a
lower peak, so a slope of zero proves nothing for these two families.

Convergence
-----------

**Theorem 11.** *Let the data be of a kind for which one peak is proven above, and
have a highest point. Then a climb, as defined on the first page, reaches it from
any start with* :math:`\ell > B`, *and from any start at all if* :math:`B =
-\infty`.

*Proof.* By Theorem 1 the members as good as the start are a closed and bounded
set, and there is one point with a slope of zero. The proof of the first page's
Theorem 4 uses nothing else. :math:`\blacksquare`

From a start below :math:`B` it can fail: the climb may follow the likelihood up
towards a limit law. And it is false for data as in Theorems 9a and 10: a climb that starts beside
the lower peak ends there.

The fit in hand: the seven families
-----------------------------------

What follows is about the code's proof that nothing is higher than a fit by more
than a given amount. **It rests on a computation:** a cover of the half-plane by
boxes, with a ceiling on :math:`\ell` over each. The ages are moved and scaled so
that every finite one is from 0 to 1. A GumbelLEV is worked on as its mirror
image, so the laws are the normal, the logistic and the smallest value's, and
their mirror images in the lower tail.

**The ceiling of a box.** Let :math:`v = (v_1, v_2)` be smooth coordinates of the
members, and a box have the centre :math:`v_0` and half the sides :math:`R`. Let
:math:`Q` be at least the second derivative of :math:`\ell` at every point of the
box, along every step :math:`\Delta` with :math:`|\Delta_i| \le R_i`. By Taylor's
theorem, in all of the box,

.. math::

    \ell(v) \le \ell(v_0) + \sum_i |\partial_i \ell(v_0)| R_i + Q / 2 . \tag{1}

A range's row is replaced by 0 where its own part of the right side is not below
0: the row itself is at most 0, so that is a ceiling too, and a lower one.

Let :math:`\psi(y)` be the log density but for what does not depend on :math:`y`,
and :math:`f(y)`, :math:`X(y)` its first and second derivative along the step. For
a set :math:`S`,

.. math::

    \frac{d^2}{ds^2} \log \int_S e^{\psi} = E[X | S] + \mathrm{Var}[f | S] ,

so the second derivative of a row is

.. math::

    E[X | E] - E[X | F] + \mathrm{Var}[f | E] - \mathrm{Var}[f | F]
    \le \operatorname*{osc}_{F} X + \tfrac{1}{4} \left( \operatorname*{osc}_{E} f
    \right)^2 , \tag{2}

with osc the highest less the lowest value on the set: the two means of
:math:`X` are between the same two numbers, and a variance is at most a quarter of
the square of the range of the values. For an exact failure the last term is 0.
Another bound comes from the first page's Lemma 1: :math:`\log P(E)` is concave in
:math:`(a, b)`, as is :math:`\log a + h`. So the second derivative of a row in
:math:`(a, b)` is at most that of :math:`- \log P(F)`:

.. math::

    \left( \frac{da}{a} \right)^2 + E \left[ |h''(z)| \, dz^2 \, | \, F \right] ,
    \qquad dz = y \, da + db . \tag{3}

**The charts.** With :math:`Z` for a number from 1.5 to 6 that depends on the
law:

1. *Next to the ages*, :math:`(a, a c + b)` for some age :math:`c`. It holds
   :math:`b \le Z` and :math:`a + b \ge -Z`, for :math:`0 \le a \le A`. Here
   :math:`f = h' dz` and :math:`X = h'' dz^2`, whose slopes in :math:`y` are
   :math:`h' da + a h'' dz` and :math:`a h''' dz^2 + 2 h'' dz \, da`. With the
   highest of :math:`|h'|`, :math:`|h''|`, :math:`|h'''|` and :math:`|dz|` over the
   box this bounds (2). The lesser of (2) and (3) is taken. In (3) the mean of
   :math:`|h''|` is at most 1, 1/2, and :math:`e^{z_l} + 1` for the three laws (the
   last because :math:`e^z - e^{z_l}` is, beyond :math:`z_l`, a standard
   exponential, and an upper limit only lowers its mean). Where both ends of the
   window are out where :math:`|\varphi'|` falls outwards, (3) is replaced by
   :math:`-(\log P(F))''` written out with :math:`\varphi` and :math:`\varphi'` at
   the ends. A window with one limit has :math:`-(\log (1 - \Phi))''` or
   :math:`-(\log \Phi)''`, bounded by 1 (normal), 1/4 (logistic), and :math:`e^z`
   or 1/2 (smallest value). A row without a window adds a concave function, and
   counts as 0 in :math:`Q`.
2. *The upper tail*, :math:`b \ge Z`, :math:`a \le A`, with coordinates in which
   the exponential laws are an edge where :math:`\psi` is still smooth:

   - logistic and largest value: :math:`(a, e)`, :math:`e = e^{-b} \in [0, e^{-Z}]`,
     :math:`\psi = -a y - 2 \log (1 + e \, e^{-a y})` or :math:`-a y - e \, e^{-a
     y}`;
   - smallest value: :math:`(h, a)`, :math:`h = a e^b`, :math:`\psi = a y - h (e^{a
     y} - 1) / a`, on :math:`0 \le a \le h e^{-Z}`, :math:`h \le H`;
   - normal: :math:`(h, k) = (a b, a^2)`, :math:`\psi = -h y - k y^2 / 2`, on
     :math:`0 \le k \le h^2 / Z^2`, :math:`h \le H`.

   In each :math:`f` and :math:`X` are sums of a few terms :math:`y^j e^{\pm a y}`,
   bounded for :math:`y` from 0 to 1 at the ends of the box. For the normal
   :math:`X = 0`. Beyond the start :math:`p` of a range without an end the density
   falls there by at least :math:`\rho = h + k p` a unit, and more farther on, so
   :math:`t = y - p` is, in the order of chances to be larger, below an exponential
   of that rate, and :math:`E t^j \le j! / \rho^j` bounds the variance. For the
   other two a unit still running has :math:`\log P(E) / P(F)` equal to
   :math:`\log (1 - \Phi)` at one age less that at another, whose derivatives are
   bounded as in chart 1. A row whose window has no start adds at most the log of
   :math:`(1 - \Phi(Z)) / \Phi(Z)` if it was running, of :math:`\max \, a
   \varphi(Z) / \Phi(Z)` if it failed at a known time, and 0 if found failed.
3. *The lower tail*, :math:`a + b \le -Z`: the mirror image.

The three cover :math:`0 < a \le A` (with :math:`h \le H` in two of the tails): a
member with :math:`b > Z` is in the second, one with :math:`a + b < -Z` in the
third, every other in the first. A box is halved where its ceiling is too high,
at a number that both halves share, so together they cover it.

**Steep members,** :math:`a \ge A`, *by the place* :math:`m \in [m_1, m_2]` *of
their mode.* Take a row with :math:`p > c = \max(l, m_2)`; one with :math:`q` below
both is the mirror image. Then

(i)
    *a range has at most* :math:`\log (1 - \Phi(a (p - m_2))) - \log (1 - \Phi(a (c -
    m_2)))`. For :math:`P[p, r] / P[c, r] \le P[p, \infty) / P[c, \infty)`, by
    :math:`(x - e) / (y - e) \le x / y`. It is minus the integral from :math:`c` to
    :math:`p` of the hazard, :math:`a \alpha(a (y - m))`, which rises as :math:`m`
    falls below :math:`m_2`.
(ii)
    *an exact failure has at most* :math:`\log (2 / (p - c)) - [h(a (w - m_2)) -
    h(a (p - m_2))]`, *with* :math:`w` *half-way from* :math:`c` *to* :math:`p`:
    from :math:`c` to :math:`w` the density is at least that at :math:`w`.
(iii)
    *wherever the mode is before it, at most* :math:`\log K + \log \max(a, 1 / (p -
    l))`, by Lemma 3.
(iv)
    *either has at most its share of the stretch from* :math:`c` *on, at* :math:`a =
    A` *and* :math:`m = m_2`. That share is 1 over an integral (for a range, over 1 plus a
    ratio of integrals) of :math:`e^{\psi(y) - \psi(x)}` with :math:`c \le y \le p \le x`. The exponent
    is the integral of :math:`-a h'(a (t - m))` from :math:`y` to :math:`x`, which a
    larger :math:`a` and a mode farther off only raise.
(v)
    *a failure at the very start of its window* (it comes up in a mirror image) has
    :math:`a \alpha(z) / (1 - (1 - \Phi(z')) / (1 - \Phi(z)))`, :math:`z` and
    :math:`z'` for the ends of the window. The hazard is at most 1 for the logistic
    and the largest value's law, and :math:`e^z` for the smallest's, and at least
    :math:`k = \alpha(0)` above the mode. For the normal law Lemma 2, on a stretch of
    :math:`1 / (a (1 + z))`, gives :math:`1 + \log \max(1 / (r - p), a (1 + z))`.

*For every* :math:`a \ge A` *at once.* The losses in (i) and (ii) are integrals over
a stretch of :math:`a \, g(a t)` with :math:`t \ge 0` and :math:`g` above 0 and
rising. Their derivative in :math:`\log a` is at least themselves. The terms that
grow do so as :math:`n_i \log a` (twice that at most for the normal in (v)) or, in
(v) for the smallest value's law, as :math:`n_i a (p - m_1)`, whose derivatives in
:math:`\log a` are known. So where at :math:`a = A` the losses are at least the sum
of those derivatives, the ceiling does not rise from there on. *For a mode ever
farther off* (:math:`m_1 = -\infty`) the terms of (v) grow by at most :math:`a` a
unit of distance, and the losses by at least :math:`a` times themselves (smallest
value: the hazard is multiplied by :math:`e^{a t}`) or :math:`a \cdot a (p - c) / 2`
(normal: :math:`\alpha' \ge \alpha'(0) = 2 / \pi`). The code checks that the second
is the more.

*A tail beyond* :math:`h = H` is ended in the same way, with :math:`c = l`. For the
normal the density falls by at least :math:`h` a unit all over the ages, and Lemma 1
applies: a range that starts inside has at most :math:`-h (p - l)`, an exact failure at
most :math:`\log (2 / (p - l)) - h (p - l) / 2`. For the smallest value's law the hazard at
:math:`y` is :math:`h e^{a y}`, so its integral from :math:`l` to :math:`p` is at least
:math:`h (p - l)`, which gives the same for a range. For an exact failure put :math:`k = h
e^{a l}`, :math:`D = p - l` and :math:`t = a D`. Its density over the chance of :math:`[l,
p]` is

.. math::

    \frac{k e^t}{\exp \left( k D (e^t - 1) / t \right) - 1} \le \frac{k}{e^{k D} - 1} \le
    \frac{h}{e^{h D} - 1} \qquad \text{where } h D \ge 2 ,

as :math:`t \le k D [(e^t - 1) / t - 1]` then, and :math:`e^{x + t} - 1 \ge e^t (e^x - 1)`.
The code asks for :math:`H D \ge 2`. Two kinds of term rise: :math:`\log h` for an exact
failure, and for one at the start of its own window, at :math:`l`, also :math:`a l`, where
:math:`a` can rise with :math:`h`, as :math:`a \le h e^{-Z}`, until it is :math:`A`. Their
derivatives in :math:`h` are at most :math:`n_i / h` and :math:`n_i e^{-Z} l`, and the losses
fall by at least :math:`n_i (p - l)` a unit of :math:`h`. The code compares the two sums at
:math:`h = H`.

*Ranges that touch at* :math:`c`, *seen from both sides*, for a mode near
:math:`c`: with :math:`x` the chance that a member puts beyond the other ends of a
row's window, that row has at most :math:`\log \Phi(s)` or :math:`\log (1 -
\Phi(s))`, :math:`s = a c + b`, less :math:`\log (1 - x)`. As :math:`a` grows with
:math:`s` held, :math:`x` falls. So a bound at one :math:`a` holds for all larger.

**Theorem 12.** *Suppose that the special functions are right to the digits that
the code allows for. (a) If every box, stretch of modes and tail above has a
ceiling below* :math:`\ell_1 + \epsilon`, :math:`\ell_1` *being a lower bound of*
:math:`\ell` *at the fit, then* :math:`\ell` *is nowhere more than* :math:`\epsilon`
*above the fit. If also* :math:`\ell_1 \ge B` *there is a highest point, and the fit
is within* :math:`\epsilon` *of it. (b) If every part that does not begin at a
limit law has a ceiling below* :math:`B`, *and on each box that begins at an edge*
:math:`a = 0`, :math:`e = 0` *or* :math:`k = 0` *the slope of* :math:`\ell` *away
from that edge is below 0 all over the box, then no member reaches* :math:`B`, *and
there is no highest point.*

*Proof.* (a) The parts cover the half-plane, as shown above. The second statement
is Theorem 2. (b) In such a box :math:`\ell` at a member is below its value at the
point of the edge straight across, which is the value of a limit law, at most
:math:`B`. The box of the corner of two edges needs the slope along both, or, where
the chart ends at a curve through the corner (:math:`a \le h e^{-Z}`,
:math:`k \le h^2 / Z^2`), the slope in :math:`h` plus the positive part of the other
times the slope of that curve. :math:`\blacksquare`

*The slope over a box* in (b) is bounded by its value at the centre and what it can
change by: with :math:`g_1` the derivative of :math:`\psi` in that coordinate, the
slope of a row is :math:`E[g_1 | E] - E[g_1 | F]`, and its derivative along a step is

.. math::

    E[g_1' | E] - E[g_1' | F] + \mathrm{Cov}[g_1, f | E] - \mathrm{Cov}[g_1, f |
    F] , \tag{4}

each covariance being at most a quarter of the product of the two ranges of values.
(For the normal both covariances have one sign, and the larger is taken.)

*Rounding.* Each row's value and slopes come with a count of the last digits that
they can be off by, from the sizes of the terms they are sums of. That count times
the weight and times 40 units of the last digit is added to every ceiling and
subtracted from :math:`\ell_1`. **This is an assumption on the special functions**
(``erfcx``, ``log_ndtr``, ``expm1`` and the like), not a proof about them.

What the computation cannot do: a box has no slope below 0 next to a limit law with
:math:`D = 0`, so (b) never ends there; nor for :math:`T`, but by Theorem 4.

Gamma and Beta
--------------

For a Gamma write :math:`y` for the log of the age, for a Beta :math:`y = \log (x /
(1 - x))`. The density of :math:`y` is :math:`e^\psi` but for a constant, with

.. math::

    \text{Gamma: } \psi = u y - v e^y , \qquad
    \text{Beta: } \psi = u y - (u + v) \log (1 + e^y) , \qquad u, v > 0 .

:math:`u` is the shape and :math:`v` the rate, or :math:`u` and :math:`v` are the two
shapes. :math:`\psi` is strictly concave, with its highest point at :math:`m = \log
(u / v)`. Ranges and windows are on :math:`y`; the end 1 of the Beta's ages is
:math:`\infty` there.

**Theorem 13.** *(a) Theorem 1 holds for the Gamma and the Beta, with*
:math:`T` *and* :math:`A` *as they are, the law that falls being*
:math:`e^{-v e^y}` *for the Gamma and* :math:`(1 + e^y)^{-v}` *for the Beta,*
:math:`v > 0`, *and the law that rises* :math:`e^{u y}` *and* :math:`(1 +
e^{-y})^{-u}`, :math:`u > 0`, *with the same rows ruling them out. So Theorems 2, 3,
4, 4a and 5 and the corollaries hold too, without a condition on failures at the end
of their own windows. (b) If every row is an exact failure,* :math:`\ell` *is
strictly concave, with at most one point with a slope of zero. If no single time
explains every row, there is a highest point if and only if* :math:`B = -\infty`
*or* :math:`B` *is reached at a law with* :math:`v = 0 < u` *or* :math:`u = 0 < v`
*and the slope of* :math:`\ell` *there, in the parameter that is 0, is above 0.*

*Proof.* (a) Let :math:`(u_k, v_k)` leave every closed and bounded set of
:math:`u, v > 0`, on a part on which :math:`u_k`, :math:`v_k` and :math:`m_k`
converge, ends included.

*Both stay bounded.* Then at least one tends to 0.

- :math:`v_k \to 0`, :math:`u_k \to u > 0`. :math:`e^\psi \to e^{u y}` (Beta:
  :math:`(1 + e^{-y})^{-u}`), below a function with a finite integral over every
  window with an upper limit, and with an integral without end over those without.
  So a row in a window with an upper limit tends to its share under that law. In one
  without, a range or a density with a finite :math:`q_i` adds :math:`-\infty`, and
  a unit still running adds :math:`o(1)`.
- :math:`u_k \to 0`, :math:`v_k \to v > 0`: the mirror image in all that was used.
- Both to 0. :math:`e^\psi \to 1`, uniformly on bounded sets, and the integral over
  every window with an open end grows without end. So rows in windows with two
  limits tend to :math:`|E_i| / |F_i|`, a row with two finite ends in an open window
  adds :math:`-\infty`, and the units without a window have together at most the
  best split. (Every split is reached: the integral before 0 is :math:`1 / u_k +
  O(1)`, that after 0 is :math:`(v_k^{-u_k} - 1) / u_k + O(1)` for the Gamma, where
  :math:`v_k^{-u_k}` can tend to any number from 1 on, and :math:`1 / v_k + O(1)` for
  the Beta.)

*One grows without end, and* :math:`m` *is finite.* Then both do, at the same speed.
For the Gamma let :math:`w_k = u_k` and :math:`\omega_k = y - e^{y - m_k}`, for the Beta
:math:`w_k = u_k + v_k` and :math:`\omega_k = \theta_k y - \log (1 + e^y)`,
:math:`\theta_k = e^{m_k} / (1 + e^{m_k})`. Then :math:`\psi = w_k \omega_k`, and the second
derivative of :math:`\omega_k` is between two negative numbers on every bounded set. So
away from :math:`m` the density falls by a fixed multiple of :math:`w_k` a unit or more,
and case 4 of Theorem 1 goes through with :math:`w_k` in the place of :math:`a_k`: Lemma 1
gives the losses, and Lemma 2 the gain of an exact failure, at most :math:`n_i (\log w_k +
C)`, as the slope of :math:`\psi` is at most :math:`C w_k` on bounded sets. That holds at the end of its
own window too. The chance before :math:`c` and that after it sum to 1, which is all
that was used for :math:`T`.

*One grows without end, and* :math:`m = -\infty`. (:math:`m = \infty` is alike.)
Then :math:`v_k \to \infty` and :math:`u_k / v_k \to 0`. The density falls at
:math:`y` by :math:`v_k e^y - u_k = v_k (e^y + o(1))` a unit, for the Beta by
:math:`(u_k + v_k) (e^y / (1 + e^y) - o(1))`. That grows without end, and the ratio of
the rates at two ages stays bounded. This is case 2c.

*That the limits are reached* is seen as in Theorem 1. Theorem 3's proof uses only
that the law gathers at any time :math:`t`, with a density there that grows without
end, and Theorem 4's and 4a's that every member gives every stretch a chance above
0. For Theorem 4 the shares :math:`w` of the members take every value between 0 and
1 on a connected set, so there is more than one highest point there as well.

(b) :math:`\ell` is linear in :math:`(u, v)` less convex functions, the
logs of the integrals of :math:`e^\psi` over the windows, strictly convex as the
functions that :math:`u` and :math:`v` multiply in :math:`\psi` are not linear in
one another. It is concave and continuous also with the points of the edges at which
those integrals are finite, and by (a) it has a single highest point there,
:math:`\theta^*`. There is one inside exactly if :math:`\theta^*` is not on an edge.
At a point of an edge that is the best of it and not the corner, the slope along the
edge is 0. If the other is above 0, points inside are higher, and if not, the
tangent plane, and so :math:`\ell`, is nowhere higher. If the corner is better than
all else on both edges, both slopes there are at most 0 (all windows have two limits
then, so there are slopes), and the tangent plane is again nowhere higher.
:math:`\blacksquare`

With censored rows there can be two peaks (Theorem 9a). Theorem 6 has its like
here, with the slope in the parameter that is 0; it is enough and not known to be
necessary.

InverseGaussian
---------------

With :math:`y` the log of the age, :math:`u = \lambda / 2` and :math:`v = \lambda /
(2 \mu^2)`,

.. math::

    \psi = - u e^{-y} - v e^y - y / 2 , \qquad u, v > 0 .

**Theorem 14.** *(a) Let* :math:`s^* > e^*`, *or* :math:`s^* = e^*` *without an
exact failure. As the parameters leave every closed and bounded set of* :math:`u, v
> 0`, :math:`\ell` *ends no higher than the best of these, each of which is reached:*

1. :math:`T`;
2. :math:`v = 0 < u`: *a law with all of its chance at finite ages. No row rules it
   out;*
3. :math:`u = 0 < v`: :math:`e^{-y / 2 - v e^y}` *inside the windows, all other
   failures before every age. A row with* :math:`l_i = -\infty` *and a finite*
   :math:`p_i` *rules it out;*
4. :math:`u = v = 0`: :math:`e^{-y / 2}`, *in the same way.*

*There is a highest point if and only if some member is at least as good as the best.
(b) Theorems 3 and 4 hold. (c) If every row is an exact failure* :math:`\ell` *is
strictly concave. If moreover no single time explains every row, some unit had no
upper limit, and some unit was watched from the start, there is one highest point and
no other with a slope of zero.*

*Proof.* (a) *Both bounded.* :math:`e^\psi` converges. For :math:`u > 0` it is below
a function with a finite integral over the whole line, also with :math:`v = 0`, as
:math:`e^{-y / 2}` is over :math:`y > 0`. As :math:`u \to 0` the integral before any
age grows without end, whatever :math:`v` does, and those after it converge. This
gives the last three. *One grows without end.* With :math:`k = 2 \sqrt{u v}` and
:math:`m = \frac{1}{2} \log (u / v)`, :math:`\psi = -k \cosh (y - m) - y / 2`. If
:math:`m` stays finite :math:`k \to \infty`, and the argument for the Gamma with a
finite :math:`m` holds with :math:`k` in the place of :math:`w_k`; the term :math:`y
/ 2` changes rates by 1/2. If :math:`m \to -\infty` then :math:`v \to \infty`, and
the density falls by :math:`v e^y - u e^{-y} + 1 / 2 = v (e^y + o(1))` a unit: case
2c. :math:`m \to \infty` is the same with :math:`u e^{-y}`, for the rate at which it
rises. The rest is Theorem 2's proof.

(b) The laws gather at any time, as :math:`k \to \infty`.

(c) As in Theorem 13 (b), with the edges :math:`u = 0` and :math:`v = 0`. A failure in
a window from the start rules out :math:`u = 0`. On :math:`v = 0` the slope in
:math:`v` is :math:`\sum_i n_i (E[x | F_i] - x_i)`, :math:`x = e^y`, and the mean age
in a window without an upper limit is infinite there. So :math:`\ell` rises into
:math:`v > 0` from every point of that edge, and the best point is not on it.
:math:`\blacksquare`

For exact failures in other windows the rule of Theorem 13 (b) is exact: a highest
point exists if and only if :math:`\ell` rises inwards from the best point of the
edges. With censored rows existence is decided by a comparison with the best limit,
and no condition that the rows show by themselves is known: **open**. There can be two peaks
(Theorem 9a).

BirnbaumSaunders
----------------

Here :math:`z = u \sqrt{x} - v / \sqrt{x}` is a standard normal's, :math:`x` being the
age, with :math:`u = 1 / (\alpha \sqrt{\beta})` and :math:`v = \sqrt{\beta} / \alpha`.
The mirror image :math:`x \to 1 / x` swaps :math:`u` and :math:`v`.

**Theorem 15.** *(a) Let* :math:`s^* > e^*`, *or* :math:`s^* = e^*` *without an exact
failure. As the parameters leave every closed and bounded set of* :math:`u, v > 0`,
:math:`\ell` *ends no higher than the best of these, each of which is reached:*

1. :math:`T`;
2. :math:`v = 0 < u`: *half of the failures at the age 0, inside every window from the
   start, and the rest with* :math:`u \sqrt{x}` *half-normal. No row rules it out;*
3. :math:`u = 0 < v`, *its mirror image, with half after every age;*
4. :math:`u = v = 0`: *half at 0 and half after every age, and in a window with two
   limits a law of the density* :math:`(1 + c / x) / \sqrt{x}`, *with any*
   :math:`c = v / u` *from 0 to* :math:`\infty`. *A row with two finite ends, or an
   exact failure, in a window that is open on one side rules it out.*

*There is a highest point if and only if some member is at least as good as the best.
(b) Theorems 3 and 4 hold.*

*Proof.* (a) *Both bounded.* If one of them tends to a number above 0, :math:`z`
converges at every age above 0, and so do the chances, half of the normal law being
where :math:`z` tends to at 0 (or beyond every age). If both tend to 0, :math:`z \to 0`
at every age, the density of :math:`x` is :math:`\varphi(0) \, u (1 + c / x) / (2
\sqrt{x})` to within a factor :math:`1 + o(1)` on bounded sets away from 0, and the
chances before and after any age tend to 1/2. *One grows without end.* Work on
:math:`z`. The density of :math:`x` is :math:`\varphi(z) z'`, with :math:`z' = u (1 +
c / x) / (2 \sqrt{x})`, and :math:`z = 0` at :math:`x = c`. Let :math:`w \to \infty` be
the larger of :math:`u` and :math:`v`. If :math:`c` stays in a bounded set away from 0
and :math:`\infty`, or tends to 0 (then :math:`w = u`), then on any bounded set of ages
away from 0, :math:`z'` and the distance in :math:`z` between two ages are at most
:math:`C w` and at least :math:`w / C`. The case :math:`c \to \infty` is the mirror
image. So a row that starts inside after the limit of :math:`c`, at a distance
:math:`D \ge w / C` in :math:`z` from the later of that and its window's start, has by
Lemma 1 on :math:`z`, where the rate on the second half of that distance is at least
:math:`D / 2`, a chance of at most :math:`e^{-D^2 / 4}` of its window's, and an exact
failure at most :math:`(4 / D) z' e^{-D^2 / 8}`. An exact failure gains at most :math:`2
\log w + C`, by Lemma 2 on :math:`z` with a stretch of :math:`1 / (1 + |z|)`, and by
Lemma 3 where it has room towards the mode. So a row that the limit of :math:`c` does
not explain takes the sum to :math:`-\infty`, and the rest is case 4 of Theorem 1, or
2c where :math:`c \to 0`.

(b) The laws gather at any time as :math:`u v \to \infty`. :math:`\blacksquare`

Two of the limits are never ruled out. So the rows alone never decide, except where the
comparison is with :math:`T`: **open**. *Enough* is that :math:`\ell` rises inwards from
the best limit. An example: without windows, at :math:`v = 0`, each exact failure has the
slope :math:`1 / (u x) + u > 0` in :math:`v`, so data of exact failures without windows
that are not all at one time have a highest point. There can be two peaks (Theorem 9a).

Gompertz
--------

The hazard at the age :math:`y \ge 0` is :math:`h e^{a y}`, :math:`h > 0`, with any
:math:`a`. Every window starts at 0 or later here: a unit that was not truncated from below
has :math:`l_i = 0`. An exact failure is taken to be after the start of its window (a
failure at the age 0 itself is **left out**). For :math:`a < 0` some units never fail; a unit
still running in a window without an upper limit may be one of them. Write :math:`\Lambda(s,
t)` for the integral of the hazard from :math:`s` to :math:`t`.

**Theorem 16.** *Let* :math:`s^* > e^*`, *or* :math:`s^* = e^*` *without an exact
failure. (a) As* :math:`(h, a)` *leaves every closed and bounded set of* :math:`h > 0`,
:math:`\ell` *ends no higher than the best of these, each of which is reached:*

1. :math:`T`;
2. *next to no failures* (:math:`h \to 0`): *the density* :math:`e^{a y}`, *for any*
   :math:`a`, *inside the windows with an upper limit, and nothing ever fails in the
   others. A row with* :math:`r_i = \infty` *and a finite* :math:`q_i` *rules it out;*
3. *failure at entry or never* (:math:`a \to -\infty`): *every row that starts inside its
   window is of a unit still running without an upper limit, and none of these entered
   before a unit without an upper limit that was found failed. The value is 0, but where the
   last start among the units found failed, without an upper limit, is the first among
   those running: then it is the best split of the weights of the two kinds that entered at
   that age,* :math:`u \log (u / (u + v)) + v \log (v / (u + v))`.

*There is a highest point if and only if some member is at least as good as the best. (b)
There is one if* :math:`s^* > e^*` *and some unit without an upper limit failed at a known
age or was running at one after its entry and had failed by another. (c) Theorems 3 and 4
hold. (d) If every row is an exact failure or a unit still running and no window has an upper
limit,* :math:`\ell` *has at most one point with a slope of zero, and there is a highest point
if and only if some unit failed and no single time explains every row.*

*Proof.* (a) Take a part of the sequence on which :math:`a_k \to a` and :math:`h_k`
converge, ends included.

*1.* :math:`a` *finite,* :math:`h_k \to 0`. In a window with an upper limit
:math:`\Lambda \to 0` and the density over :math:`h_k` tends to :math:`e^{a y}`. In one
without, the chance to fail by any age tends to 0: a finite :math:`q_i` adds
:math:`-\infty`, and a unit still running :math:`o(1)`.

*2.* :math:`a` *finite,* :math:`h_k \to \infty`. The density falls by
:math:`h_k e^{a_k y} - a_k \to \infty` a unit, with bounded ratios between two ages. Case 2c
of Theorem 1: :math:`\ell \to -\infty`, as some row starts inside.

*3.* :math:`a = \infty`. This is a Gumbel, whose windows all start at 0 or later. Cases 4 and
5 of Theorem 1 hold, and the second of them in both directions. They give :math:`T` or
:math:`-\infty`.

*4.* :math:`a = -\infty`. Write :math:`g = -a_k \to \infty`, and :math:`\gamma_i = h_k
e^{-g l_i} / g` for the integral of the hazard from a unit's entry on, without end. Then
:math:`\Lambda(l_i, t) = \gamma_i (1 - e^{-g (t - l_i)})`.

- A window with an upper limit. The chance to fail in it is at least :math:`1 - e^{-\gamma_i
  / 2}` from some :math:`k` on. A range that starts inside has a chance of at most
  :math:`e^{-\Lambda(l_i, p_i)} \Lambda(p_i, r_i) \le e^{-\gamma_i / 2} \gamma_i e^{-g (p_i -
  l_i)}`. As :math:`\gamma e^{-\gamma / 2} \le 2 (1 - e^{-\gamma / 2})`, the row adds at most
  :math:`n_i [\log 2 - g (p_i - l_i)] \to -\infty`. An exact failure has a density of at most
  :math:`g` times that. A range that starts at the window's start has all but such a share, and
  adds :math:`o(1)`.
- A window without one. A row with :math:`p_i > l_i` and a finite :math:`q_i` has at most
  :math:`e^{-\gamma_i / 2} \gamma_i e^{-g (p_i - l_i)}`, or :math:`g` times that for an exact
  failure, which tends to 0 whatever :math:`\gamma_i` does. A unit still running adds :math:`-
  n_i \gamma_i (1 + o(1))`, and a unit found failed :math:`n_i \log (1 - e^{-\gamma_i (1 +
  o(1))})`.

So all rows that start inside must be of units still running without an upper limit. For two
starts :math:`l < l'`, :math:`\gamma / \gamma' = e^{g (l' - l)} \to \infty`. So there is one
age :math:`l^\circ` such that, on a part of the sequence, :math:`\gamma \to \infty` for all
earlier starts and :math:`\gamma \to 0` for all later ones. A unit still running with an
earlier start, or found failed with a later one, adds :math:`-\infty`. Those that start at
:math:`l^\circ` have the shares :math:`1 - e^{-\gamma}` and :math:`e^{-\gamma}`. That is the
third limit, and with :math:`h_k = \gamma g e^{g l^\circ}` it is reached.

The rest is the proof of Theorem 2.

(b) Such a row rules out the last two limits, and :math:`s^* > e^*` the first.

(c) The Gumbel's laws among them gather at any time :math:`t \ge 0`, and one that explains
every row can be taken from 0 on: if some range ends inside, :math:`e^* > 0`.

(d) As in Theorem 7, with :math:`C = h` and any :math:`a`: :math:`G(a) = d (a \bar y - K(a)) +
d \log d - d` is strictly concave on the whole line. :math:`K'` goes from the earliest time
watched to the last. Every failure is after its entry and no later than the last time watched.
So :math:`G' > 0` for :math:`a \to -\infty`, and :math:`G' < 0` for :math:`a \to \infty` unless
every failure is at the last time watched, which is then a time that explains every row.
:math:`\blacksquare`

With other rows there can be two peaks (Theorem 9a).

The fit in hand: the other families
-----------------------------------

**Theorem 17.** *Let* :math:`\mathcal A(S)` *be the log of the integral of*
:math:`e^\psi` *over* :math:`S`, *and on a triangle with the corners* :math:`\theta_j` *and
the centre* :math:`\theta_0` *let* :math:`\theta_j' = \theta_0 - \tau (\theta_j - \theta_0)`,
:math:`0 < \tau \le 1`. *(a) For the Gamma, the Beta and the InverseGaussian, all over the
triangle, a row is at most the plane whose value at the corner* :math:`j` *is*

.. math::

    \mathcal A(E)(\theta_j) - \mathcal A(F)(\theta_0) - \frac{\mathcal A(F)(\theta_0) -
    \mathcal A(F)(\theta_j')}{\tau} ,

*with* :math:`\psi(y_i)` *for* :math:`\mathcal A(E)` *of an exact failure. (b) For the
BirnbaumSaunders it is at most the plane whose value at the corner* :math:`j` *is*

.. math::

    \log P(E)(\theta_0) + \frac{\log P(E)(\theta_0) - \log P(E)(\theta_j')}{\tau} - \log
    P(F)(\theta_j) ,

*with the density for an exact failure. So* :math:`\ell` *on the triangle is at most the
highest, over its three corners, of the sum of those values.*

*Proof.* (a) :math:`\psi` is linear in :math:`(u, v)`, so :math:`\mathcal A(S)` is convex
(Hölder's inequality). On a triangle a convex function is at most the plane through its
corners, and at least any tangent plane. The tangent plane at :math:`\theta_0` has at
:math:`\theta_j` the value :math:`\mathcal A(\theta_0) + \nabla \mathcal A \cdot (\theta_j -
\theta_0)`. By convexity along the line through :math:`\theta_j'`, :math:`\theta_0` and
:math:`\theta_j`, the slope at :math:`\theta_0` is at least that from :math:`\theta_j'` to
:math:`\theta_0`. The three numbers so found are each at most the tangent plane's. So the
plane through them is below it on the triangle. (b) :math:`z` is linear in :math:`(u, v)`, so
:math:`\log P(S)` is concave, by the first page's Lemma 1, and so is :math:`\log z' - z^2 / 2`.
The same with the signs changed. A sum of planes is a plane, and is highest at a corner.
:math:`\blacksquare`

A range's row is replaced by 0 where that is less, as before. The statement holds on the edges
:math:`u = 0` and :math:`v = 0` too, wherever the integrals are finite there.

**Beyond the triangles**, Gamma, Beta and InverseGaussian. A larger :math:`u` or a smaller
:math:`v` multiplies :math:`e^\psi` by a rising function of :math:`y`, which moves the law in
any window later.

- :math:`v \ge V`, :math:`u \le U`. A range that starts inside has at most the chance after
  :math:`p_i` in its window, and an exact failure at most its density over the chance of the
  window up to it, :math:`1 / \int e^{\psi(y) - \psi(y_i)} dy`. Both are highest at :math:`(U,
  V)`.
- :math:`u \ge U`. Write :math:`\psi = u \, \omega(y) + w(y)`, :math:`\omega` having its highest
  point at :math:`m \in [m_1, m_2]` (:math:`w = -y / 2` for the InverseGaussian, else 0). For a
  row above :math:`c = \max(l_i, m_2)`, :math:`\omega` falls from :math:`c` on, and the faster
  the lower :math:`m`. So its share of the stretch from :math:`c` on is highest at :math:`u = U`,
  :math:`m = m_2`, as in (iv). With :math:`\Delta` what :math:`\omega` falls by from half-way to
  the row, the row is also at most :math:`\log (J / k) - u \Delta`, :math:`J` the integral of
  :math:`e^{\psi - \psi(p_i)}` over the range at :math:`U` (1 for an exact failure) and :math:`k`
  that of :math:`e^{w - w(p_i)}` over the first half. An exact failure that the mode may be at
  has at most :math:`\log \max(1 / \text{room}, \sqrt{u C}) + 3/4`, plus a small constant for
  :math:`w`, by Lemma 2, with :math:`C` a bound on :math:`|\omega''|` there. At the very end of
  its window it has at most the log of the steepest rise, :math:`u P' + 1 / 2`, less :math:`\log
  (1 - e^{-\text{that} \cdot (y_i - l_i)})`, :math:`P` being what :math:`u` multiplies in
  :math:`\psi`. The code checks that at :math:`U` the :math:`u \Delta` are at least what those
  terms grow by with :math:`\log u`. The first grow linearly, so that holds from there on.

**Beyond the triangles**, BirnbaumSaunders. Take :math:`c = v / u \le 1` and :math:`u \ge U`;
the rest is the mirror image. A range at the distance :math:`D` in :math:`z` from the later of
:math:`c` and its window's start has at most :math:`- \max(\alpha(0) D, D^2 / 2)`, as the
normal hazard is at least both :math:`\alpha(0)` and :math:`z` above 0. An exact failure has at
most :math:`\log (2 z' / D) - 3 D^2 / 8`, and :math:`z' / D` is the ratio of two linear functions
of :math:`c`, highest at an end of any stretch of :math:`c`. One that :math:`c` may be at has
:math:`\log z' + 1/2 + \log^+ (1 / \text{room})`, and one at the end of its window :math:`\log z'
+ 1 + \log \max(1 + |z|, 1 / L)`, :math:`L` being the window's length in :math:`z`. These grow at
most as :math:`2 \log u`, while :math:`D` grows as :math:`u`. *Next to the corner*
:math:`u = v = 0`, where :math:`\log P` has no tangent, :math:`|z| \le w` at every age for a small
:math:`w`, the density of :math:`z` is within a factor :math:`e^{-w^2 / 2}` of its highest, and
each row is bounded by a ratio of lengths in :math:`z`, again of two linear functions of
:math:`c`.

**Gompertz.** For :math:`a > 0` it is a Gumbel with windows that start at 0 or later, and
Theorem 12 applies. For :math:`a \le 0` the boxes are in :math:`(h, a)`, with :math:`\psi = \log h
+ a y - h (e^{a y} - 1) / a`, smooth through :math:`a = 0`, and bounded as in the smallest value's
tail. Beyond them, :math:`a \le -A` or :math:`h \ge H`, an exact failure at the distance :math:`D`
from its entry has at most :math:`\log k - \log (e^{k D} - 1)` and a range that starts inside and
ends, or whose window does, at most :math:`-k D`, with :math:`k = |a|`, or the hazard at the
failure. Both fall as :math:`k` grows.

**Theorem 18.** *Theorem 12 (a) holds for these five families with triangles, boxes and the
bounds above, and with the limits of Theorems 13 to 16 for* :math:`B`. *The integrals are taken
to be right to* :math:`10^{-11}` *in their logs.*

*Proof.* The triangles, boxes and what lies beyond them cover all the parameters, and each has a
ceiling by Theorem 17 or the bounds above. The rest is Theorem 2's proof, with the limits of the
family. :math:`\blacksquare`

The edges :math:`u = 0` and :math:`v = 0` are gone over once more, alone, with the fit's own value
as the ceiling to be under. That shows that the fit is above the limits there, and so that there
is a highest point. Where no unit fails between two known ages after its entry in a window without
an upper limit, the third limit of Theorem 16 is not under any bound above, and the computation
does not end.

Zeros and a limited share
-------------------------

**Zeros** (``zi=True``: a share :math:`f_0` fails at 0).

**Theorem 19.** *Let no unit be only found failed by some age, and no window that holds 0 have an
upper limit. Then* :math:`\ell` *is a function of* :math:`f_0` *alone plus the log-likelihood of
the rows above 0 without* :math:`f_0`. *So every statement of this page holds for the second, and
the best* :math:`f_0` *is the weight of the zeros over that of the units watched from the start.*

*Proof.* A unit that entered after 0 has its share of a window without 0, from which :math:`1 -
f_0` cancels. A unit watched from 0 on, without an upper limit, has :math:`f_0` if it is a zero,
and :math:`1 - f_0` times its chance or density if not. :math:`\blacksquare`

With a window from the start that has an upper limit, or a unit only found failed, the two do not
come apart: **open**.

**A limited share** (``lfp=True``: a share :math:`p` ever fails). Where every unit has a finite
``tr``, :math:`p` cancels from every row, so every :math:`p` is equally good and the rest is this
page's. Where some have none it does not cancel, and no complete list of limits is proven here. What
is proven is a condition that is enough, for the share, for zeros, and for both.

**Theorem 20.** *For the seven families let a share* :math:`w_0 \ge 0` *of the units fail at 0,
before every age, a share* :math:`w_\infty \ge 0` *never, and* :math:`w = 1 - w_0 - w_\infty > 0`
*by the law; one of the two may be known to be 0. Take away the units still running without an upper
limit, if* :math:`w_\infty` *is free, and the zeros and the units found failed without a lower one, if*
:math:`w_0` *is. If the rows that are left have the four things of Theorem 5 (for a GumbelLEV with its
condition), there is a highest point.*

*Proof.* A row that is taken away is the log of a chance, at most 0. A row that is left is of a range
without 0 and without "never", as far as those have a share. So it adds the log of

.. math::

    \frac{w P(E_i)}{w P(F_i) + w_0 [l_i = -\infty] + w_\infty [r_i = \infty]} \le
    \frac{P(E_i)}{P(F_i)} ,

or the same with a density for :math:`P(E_i)`. So :math:`\ell` is at most :math:`\ell'`, the
log-likelihood of the rows that are left without the shares. By Theorem 5 :math:`\ell' \to -\infty` as
:math:`(a, b)` leaves every closed and bounded set. While :math:`(a, b)` stays in one let :math:`w \to
0`. Then :math:`w_0` or :math:`w_\infty` stays above 1/3 on a part of the sequence. If it is
:math:`w_\infty`, the unit of the second thing, with :math:`r_i = \infty`, has a chance or a density of
at most :math:`3 w` times a bounded number, and if it is :math:`w_0` the unit of the first has. All
others are bounded above. So :math:`\ell \to -\infty`. The points at which :math:`\ell` is at least some
value of its own are therefore a bounded set, with :math:`w` above a positive number, and closed, as
:math:`\ell` is continuous, also where :math:`w_0` or :math:`w_\infty` is 0 (:math:`-\infty` counted as a
value). So :math:`\ell` has a highest value. :math:`\blacksquare`

A known hazard ratio
--------------------

With a hazard ratio :math:`\rho > 0` that is given (``hr=``) the chance to live past :math:`z` is
:math:`(1 - \Phi(z))^\rho`. What refuses data before a fit holds for it too:

**Theorem 21.** *With a known hazard ratio, Theorems 3, 4 and 4a hold for the seven families, and so
does this half of Theorem 7: there is no highest point where* :math:`\bar y \le M`. *A GumbelLEV with*
:math:`s^* > e^*` *has no upper limit where* :math:`\Gamma \ge 0`, *with the second sum in*
:math:`\Gamma` *multiplied by* :math:`\rho`, *and some failure at the end of its own window before*
:math:`e^*`.

*Proof.* Theorems 4 and 4a use only that every stretch has a chance above 0 and, for 4a, that each
row's chance can be brought as near to 1 as one likes. With :math:`b` held and :math:`a \to 0` a unit
still running adds :math:`\rho \log [(1 - \Phi(a p_i + b)) / (1 - \Phi(a l_i + b))] \to 0` in a window
from :math:`l_i`, one found failed by :math:`q_i` in a window up to :math:`r_i` adds :math:`o(1)` as
well, and the units without a window add as little as one likes as :math:`b \to \infty` or
:math:`-\infty`. For Theorem 4, :math:`T` is approached as without a ratio: gather at :math:`c` with
:math:`1 - (1 - \Phi(z_k))^\rho = u / (u + v)`. The other rows tend to 0 as the next paragraph says.

Theorem 3 uses that failures gather at :math:`t`. Put :math:`z = 0` at :math:`t`. After :math:`t` the
chances to live on are powers of those without a ratio, so ratios that tend to 0 still do. Before
:math:`t` the chance to have failed is :math:`1 - (1 - \Phi)^\rho`, and the density :math:`\rho \varphi (1
- \Phi)^{\rho - 1}`: both are :math:`\rho + o(1)` times those without a ratio, so the ratios there tend
to what they did. At :math:`t` the density is :math:`a` times a positive number. The sums go to the same
limits.

For Theorem 7 the hazard :math:`\rho \alpha` has a concave log and is strictly convex and rising, as
:math:`\alpha` is, and the proof that no member reaches :math:`B` is that one. :math:`B` is approached,
as the constant hazard :math:`H` is by members whose own hazard tends to :math:`H / \rho`. In Theorem 9 the density before the mode is as above, and
after it a row that starts inside at :math:`p_i` has :math:`e^{-\rho a (p_i - \max(l_i, e^*))}` times at
least a positive number, times :math:`a` for an exact failure. :math:`\blacksquare`

The end of a climb: regressions
-------------------------------

The best flat law of a regression is found by a climb, which ends at a point
:math:`k_0`, not at the top itself. What can be said from there?

Let :math:`f(k) = \sum_i n_i \varphi_i(x_i' k)`, every :math:`\varphi_i` concave,
:math:`s` the slope of :math:`f` at :math:`k_0` and :math:`B`, regular, minus its second
slope there. Put :math:`\lambda^2 = s' B^{-1} s`. For a direction :math:`d` write
:math:`\delta_i = x_i' d`, so that :math:`|\delta_i| \le (x_i' B^{-1} x_i)^{1/2} (d' B
d)^{1/2}`.

**Lemma E1.** *Let there be* :math:`c_i \ge 0` *with*

.. math::

    |\varphi_i''(x_i' k_0 + \delta)| \ge e^{-c_i |\delta|} |\varphi_i''(x_i' k_0)|
    \quad \text{where } c_i |\delta| \le \log 2 ,

*and* :math:`A = \lambda \max_i c_i (x_i' B^{-1} x_i)^{1/2} \le 1/2`. *Then* :math:`f`
*has a highest point* :math:`k^*`. *With* :math:`d = k^* - k_0`, :math:`c_i |\delta_i|
\le \log 2` *for every row*, :math:`(d' B d)^{1/2} \le 1.39 \lambda`, *and* :math:`f \le
f(k_0) + 1.39 \lambda^2` *everywhere.*

*Proof.* Let :math:`d \ne 0`, :math:`u = d' B d` and :math:`M = \max_i c_i |\delta_i|`, so that
:math:`M \le (A / \lambda) \sqrt u`. Where :math:`\sqrt u \le 2 \lambda \log 2`, then,
:math:`M \le \log 2`, and at :math:`k_0 + t d`, :math:`0 \le t \le 1`, the curvature along
:math:`d` is at least :math:`e^{-Mt} u`. So the slope along :math:`d` at :math:`t = 1` is at most

.. math::

    s' d - u \, \frac{1 - e^{-M}}{M} \le \lambda \sqrt u - \frac{u}{2 \log 2} ,

as :math:`(1 - e^{-M}) / M` falls in :math:`M`. That is 0 at :math:`\sqrt u = 2 \lambda \log
2`. So on every ray from :math:`k_0` the concave :math:`f` does not rise from there on, and
its highest value over the set :math:`\sqrt u \le 2 \lambda \log 2`, which is closed and
bounded as :math:`B` is regular, is its highest anywhere. :math:`2 \log 2 < 1.39`. By
concavity :math:`f(k^*) - f(k_0) \le s' d \le \lambda \sqrt u`. :math:`\blacksquare`

(If :math:`\lambda = 0`, :math:`k_0` is the top.) Concavity alone does not do: a slope can
be small at :math:`k_0` and the curvature vanish beyond it.

**The** :math:`c_i`. *They are, for* :math:`\eta = x_i' k_0`:

- *a flat Weibull or Gumbel: 1 for an exact failure or a running unit;* :math:`\max(1,
  2 r E)` *for a range of the length* :math:`E`, :math:`r = e^\eta`;
- *a flat LogNormal or Normal,* :math:`\eta > 0`: :math:`2 / \eta` *for an exact failure,*
  :math:`E + 2 / \eta` *for a range, 0 for a running unit;*
- *the law* :math:`e^{-\eta v}` *in a window: its width where it is shut,*
  :math:`2 / |\eta|` *where it is open at one end.*

*Proof.* Weibull, exact or running: :math:`\varphi'' = -w e^\eta`. A range adds
:math:`\log(1 - e^{-x})`, :math:`x = rE`. With :math:`q = x / (e^x - 1)` and :math:`p = x +
q - 1` its second slope in :math:`\eta` is :math:`-qp`, and :math:`dq/d\eta = -qp`,
:math:`dp/d\eta = x - qp`, so

.. math::

    \frac{d}{d\eta} \log(qp) = \frac{x}{p} - x - 2q + 1 .

It is at most 1: that says :math:`x \le p (x + 2q)`, and with :math:`m = q + x/2 = (x/2)
\coth(x/2) \ge 1` the difference is :math:`(m - 1)(x + 2m) \ge 0`. It is at least
:math:`-x`, as :math:`q \le 1` gives :math:`p \le x` and :math:`x/p + 1 \ge 2 \ge 2q`. So its size
is at most :math:`\max(1, x)`, and while :math:`|\delta| \le \log 2` the :math:`x` is at most
twice what it was. The time watched before the range adds a term with the ratio 1.

LogNormal, exact: :math:`|\varphi''| = 1/\eta^2`, and :math:`(1 + |\delta|/\eta)^{-2} \ge e^{-2
|\delta| / \eta}`. A range: :math:`|\varphi''| = E^2 / (4 \sinh^2 a)`, :math:`a = \eta E / 2`. It
grows where :math:`\eta` falls; and for :math:`h = E \delta / 2 > 0`, :math:`\sinh(a + h) /
\sinh a = e^h + \sinh(h) (\coth a - 1) \le e^h + h e^h / a \le e^{h + h/a}`, as
:math:`\sinh h \le h e^h` and :math:`\coth a - 1 \le 1/a`. Squared, that is
:math:`e^{E \delta + 2 \delta / \eta}`.

Windows: :math:`-\varphi''` is the variance of :math:`v`. Its slope in :math:`\eta` is
minus the third central moment, at most the width times the variance. Open at
one end, the variance is :math:`1/\eta^2`. :math:`\blacksquare`

A running unit under a flat LogNormal counts as a line where its rate is above 0 at
:math:`k_0`, and as nothing where it is below. That is nowhere less than its true term
:math:`-w \max(\eta, 0)`, so :math:`f(k_0) + 1.39 \lambda^2` is above every flat law.

**There is a maximum: one law is enough.** *If the flat laws are the only way out, and
some law has a log-likelihood above* :math:`f(k_0) + 1.39 \lambda^2`, *the likelihood has a
maximum.* *Proof.* That law is above every flat one, by Lemma E1. A sequence that
nears the least upper bound can then not run out. :math:`\blacksquare` The slope at the
top is not needed, and could not be had: for a LogNormal with units still running
:math:`\lambda` does not bound how far it is from the one at :math:`k_0`, as those units do
not bend :math:`f`.

**There is none: the slope at the top.** Let every row be an exact failure, the ages
:math:`v` lie on :math:`[0, 1]`, and :math:`T(k)` be the slope in :math:`b^2` from the
flat law :math:`k`:

.. math::

    T = \sum_i n_i \left[ \frac{s_i}{\eta_i} + \frac{1}{\eta_i^2} -
    \frac{s_i^2 - l_i^2}{2} - \frac{s_i - l_i}{\eta_i} \right]
    \quad \text{or} \quad
    T = \sum_i \frac{n_i}{2} \left[ E v^2 - s_i^2 \right]

for late entry alone, or for windows that end. Let :math:`S` be the sum of the sizes of
the terms, at :math:`k_0`.

**Lemma E2.** *Under Lemma E1, let* :math:`n_0 = \min(1, \min_i n_i)` *and* :math:`\kappa =
\lambda / \sqrt{n_0} \le 1/40`. *Then* :math:`|T(k^*) - T(k_0)| \le 5.4 \, \kappa S`.
*So* :math:`T(k_0) < -5.4 \, \kappa S` *proves* :math:`T(k^*) < 0`, *and where the flat
laws are the only way out, by the concavity in the proof of Theorem 8, which holds with
covariates, that there is no maximum.*

*Proof.* Let :math:`u = d' B d`, so :math:`\sqrt u \le 1.39 \lambda`. Two sums are used: with
:math:`a_i \ge 0`, :math:`\sum n_i a_i^2 \le (\sum n_i a_i)^2 / n_0`, as :math:`\max a_i \le
\sum n_i a_i / n_0`; and Cauchy and Schwarz.

*Late entry.* Here :math:`u = \sum n_i \rho_i^2`, :math:`\rho_i = |\delta_i| / \eta_i \le
\frac{1}{2} \log 2`. The row's part of :math:`T` that moves is :math:`l_i / \eta_i + 1 /
\eta_i^2`. It moves by at most

.. math::

    \rho_i \left[ \frac{l_i}{\eta_i (1 - \rho_i)} + \frac{2 - \rho_i}{(1 - \rho_i)^2 \eta_i^2}
    \right] \le 3.88 \, \rho_i a_i , \qquad a_i = \frac{s_i}{\eta_i} + \frac{1}{\eta_i^2} .

The sum is at most :math:`3.88 \sqrt u \, \sum n_i a_i / \sqrt{n_0} \le 5.4 \, \kappa S`.

*Windows.* Let :math:`V` be the variance of :math:`v` in the row's window and :math:`Q = E v^2`.
The slope of :math:`Q` in :math:`\eta` is :math:`-\mathrm{cov}(v, v^2)`, and

.. math::

    |\mathrm{cov}(v, v^2)| \le 2 \sqrt 2 \, \sqrt V \, Q .

For :math:`v \ge 0` (a window shut, or open to the right) that follows from :math:`E v^4 \le 6
Q^2`, which gives :math:`\mathrm{var}(v^2) \le 5 Q^2`. To see it: the density is
log-concave, so the chance :math:`G(x)` to be beyond :math:`x` is, with :math:`G(0) = 1`. Let
:math:`2 / a^2 = Q`. :math:`\log G(x) + a x` is concave and 0 at 0, so :math:`G - e^{-ax}` is
at least 0 up to some :math:`x_0` and at most 0 after it, and :math:`\int x (G - e^{-ax}) dx
= 0`, both integrals being :math:`Q / 2`. So :math:`\int (x^3 - x_0^2 x)(G - e^{-ax}) dx
\le 0`, which is :math:`E v^4 = 4 \int x^3 G \le 24 / a^4 = 6 Q^2`. In a window open to the
left, up to :math:`r`, with :math:`h = |\eta|`, :math:`V = 1/h^2`, :math:`Q = (r - 1/h)^2 +
1/h^2` and the covariance is :math:`2 (r - 2/h) / h^2` in size. As :math:`(r - 2/h)^2 \le 2
Q` and :math:`1/h^2 \le Q`, that is at most :math:`2 \sqrt 2 \, \sqrt V \, Q`.

On the way :math:`V` is at most twice what it was (for an open window :math:`(1 -
\rho_i)^{-2} \le 1.08`, as :math:`\rho_i \le \sqrt{u / n_i} \le 1.39 \kappa`). As
:math:`n_i V \delta_i^2 \le u` at :math:`k_0`, :math:`|\delta_i| \sqrt V \le 1.97 \kappa \le 0.05`
on the way. For :math:`v \ge 0` the constant is :math:`\sqrt 5` in place of :math:`2 \sqrt 2`, and
:math:`Q` grows to at most :math:`e^{0.12}` times what it was. So the row's part, :math:`n_i Q
/ 2`, moves by at most :math:`\frac{1}{2} \sqrt 5 \cdot \sqrt 2 \cdot e^{0.12} \, n_i
|\delta_i| \sqrt V Q \le 1.79 \, n_i |\delta_i| \sqrt V Q`. In a window open to the left it
is :math:`\frac{1}{2} \cdot 2 \sqrt 2 \cdot 1.04 \cdot e^{0.11} \le 1.65` times. The sum is at
most :math:`1.79 \sqrt u \sum n_i Q_i / \sqrt{n_0} \le 1.79 \cdot 1.39 \, \kappa \cdot 2 S \le
5 \kappa S`. :math:`\blacksquare`

Lemma E2 says nothing of ranges and of units still running. With covariates "there is
none" is said of those only by an argument that does not use the end of a climb.

*Rounding is outside of these lemmas.* The code takes :math:`8 \kappa` for :math:`5.4 \kappa`,
:math:`1.5` for :math:`1.39`, and :math:`10^{-6}` of the terms beside it; that this is
enough for rounding was compared, not proven.

*Units held at the rate 0.* The best flat LogNormal or Normal can give units still running a rate of
0, where their terms have a corner. The number that a fit has to beat is then computed and not
proven: the code asks that the pulls balance there, so that a step would gain next to nothing, but
nothing here bounds how much is missing.
