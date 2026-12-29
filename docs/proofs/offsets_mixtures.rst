:orphan:

Proofs: Offsets, a Known Hazard Ratio, Mixtures and a Cured Share
=================================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 2a, 3, 4, 5, 6, 7, 7a, 7b, 9, 10,
11, 12, 13, 14, 15, 16, 17 and 18. In Lean with limits: Theorem 8 (left out: the numbers
``m, k, B1, B2`` for given data are computed. Not in Lean, and not computation: that the
second slope of a row's log chance is monotone in ``z`` or a product of two monotone
factors, from which its range on a cell is taken). Everything else is worked out here,
and Lean has not checked it, also where this page calls it proven. :doc:`/What Is
Proven` says what the difference is.

.. (the end of what Lean has)

Four statements are proven, or marked as not proven, for each model: whether a
best answer **exists** on the data, **how many peaks** the likelihood can have,
whether a climb **converges** to the best answer, and what is worked out for
**the fit in hand**. The lemmas and theorems of the page "Proofs That a Fit Has a
Solution" are called *P.Lemma 1*, *P.Theorem 2* and so on.

.. list-table:: Where each stands
   :header-rows: 1
   :widths: 30 22 24 24

   * - Model and data
     - Best answer
     - Peaks
     - The fit in hand
   * - Exponential, Rayleigh, Gompertz with an offset
     - exactly when (Theorem 2)
     - one, where some row says so (Theorem 2); else level stretches can come too
     - proven
   * - InverseGaussian with an offset, failures only
     - exactly when, but for a tie (Theorem 3)
     - the most is not known
     - proven
   * - Weibull, LogNormal, LogLogistic, Gamma with an offset
     - never (Theorem 5)
     - no limit (6 to 7a); a Gamma: not known
     - the highest peak, or that there is none
   * - Known hazard ratio
     - as without it
     - one
     - proven
   * - Mixture of a one-parameter family
     - enough (Theorem 12)
     - no limit (Theorem 13); a Poisson: not known
     - proven where no further part is a gain
   * - Mixture of a family with a place and a scale, with an exact failure
     - never (Theorem 14)
     - no limit (Theorem 15)
     - a peak beside it
   * - Cured share without covariates on it
     - exactly when, for failures and running units (Theorem 17)
     - not known
     - some cases

Throughout, row :math:`i` has the count or weight :math:`n_i > 0`, and
:math:`N = \sum n_i`. :math:`R` is the count of the exact failures and
:math:`x_1` the first of their ages. A *peak* is a local maximum. There are
finitely many rows.

A known offset or hazard ratio
------------------------------

**Theorem 1.** *(a) With the offset* :math:`\gamma` *held, the likelihood is that
of the family without an offset on the ages less* :math:`\gamma`. *(b) With a
known hazard ratio* :math:`r > 0` *the log-likelihood of a Weibull, Gumbel,
LogNormal, Normal, LogLogistic, Logistic or GumbelLEV, on any rows without
truncation, is concave in the* :math:`(a, b)` *of P.Theorem 1.*

*Proof.* (a) Each term of the likelihood is a chance or a density at an age less
:math:`\gamma`. A unit last seen running by :math:`\gamma` has the chance 1, and
is left out.

(b) The survival function is :math:`S^r`, so :math:`z = b y - a` has the density
:math:`\varphi_r = r \varphi S^{r - 1}`. If its log is concave, P.Lemma 1 and the
first part of the proof of P.Theorem 1 hold word for word, as they use nothing
else of the density. For :math:`r \ge 1`, :math:`\log \varphi_r` is a constant
plus :math:`\log \varphi + (r - 1) \log S`. Both are concave, the second by
P.Lemma 1. For :math:`r < 1` it is a constant plus :math:`r \log \varphi + (1 - r)
\log (\varphi / S)`, and it is enough that the log of the hazard
:math:`\varphi / S` is concave. For the Weibull and Gumbel it is :math:`z`. For the
logistic law the hazard is the distribution function, and its log is concave by
P.Lemma 1. For the GumbelLEV it is :math:`w / (e^w - 1)` at :math:`w = e^{-z}`,
whose log has the slope :math:`w / (1 - e^{-w}) - 1` in :math:`z`; this rises with
:math:`w` and so falls with :math:`z`. For the normal law put :math:`m(z) =
\varphi / S - z`, the mean of what is left of a normal variable past :math:`z`,
which falls with :math:`z` (Theorem 16, step 1, by symmetry). The slope of the log
hazard is :math:`\varphi / S - z = m(z)`, which falls. :math:`\blacksquare`

For a BirnbaumSaunders, whose :math:`z` is normal, the same argument gives that it is concave in the
coordinates in which it is without a ratio. An
InverseGaussian on failures and running units with a ratio of 1 or more has the terms :math:`\log f + (r
- 1) \log S` and :math:`r \log S`: sums with weights above 0 of :math:`\log f` and :math:`\log S`. These
are concave in :math:`p = \sqrt \lambda > 0` and :math:`q = \sqrt \lambda / \mu`. The first is a constant plus
:math:`\log p - \tfrac12 (p / \sqrt t - q \sqrt t)^2`. And :math:`S(t)` is the chance that a Brownian path
:math:`W` stays below :math:`p - q u` for all :math:`u \le t`. The set of the :math:`(W, p, q)` with that is
convex, so by Prekopa's theorem, for the path at finitely many times and then in the limit, :math:`\log
S` is concave.

So the other three statements are those of the family without the option, on the
shifted ages or with the law :math:`\varphi_r`, which is above 0 everywhere, as
P.Theorems 2 to 6 ask. (P.Theorem 3 puts the numbers :math:`\varphi_r` and its
distribution function in place of those of :math:`\varphi`.)

An offset, where the likelihood has a limit
-------------------------------------------

**Theorem 2.** *With an offset* :math:`\gamma \le x_1` *and at least one exact
failure:*

*(a) An Exponential or a Rayleigh, on exact failures and running units, has a
highest point exactly where some unit was seen beyond* :math:`x_1`. *It is the only
peak.*

*(b) Take an Exponential on rows that are exact, still running, or ranges that start at*
:math:`x_1` *or later, any of them truncated (where a unit still running at* :math:`x`
*in a window that ends at* :math:`u` *is the range from* :math:`x` *to* :math:`u`,
*which has to start at* :math:`x_1` *or later), and no failure at* :math:`x_1` *in a window
that ends there; or a Gompertz on exact failures and running units, with any late entry.
For every member of the family there is one with the offset* :math:`x_1` *that is at least
as good. So there is a highest point exactly where the family without an offset has one on
the ages less* :math:`x_1`, *and it is that one. If some row without a late entry is a failure,
a range, or a unit seen running at* :math:`x_1` *or later, the peaks are those of the family
without an offset on the ages less* :math:`x_1`, *and no others. If every unit entered late, the
likelihood is level in the offset up to the first entry, and lower than at* :math:`x_1`: *where
the family has a peak with such an offset held, all the offsets before the first entry are
local maxima too.*

*Proof.* (a) Let :math:`b` be the rate, or :math:`1 / \sigma`, and :math:`z =
b (x - \gamma)`. A failure adds :math:`\log b - z`, or :math:`\log b + \log z - z^2
/ 2`; a running unit adds :math:`-z` or :math:`-z^2 / 2` for :math:`z > 0` and 0
for :math:`z \le 0`. In :math:`(m, b)`, :math:`m = b \gamma`, :math:`z = b x - m` is
linear and each of these is concave (for a running unit, a concave function that
does not rise, 0 up to 0). The set :math:`b > 0`, :math:`m \le b x_1` is convex. So
the sum is concave.

*Without a unit beyond* :math:`x_1` put the offset at the distance :math:`1 / b`
before :math:`x_1`. Every :math:`z` is at most 1 and the sum is at least :math:`R
\log b` less a constant. It has no upper limit.

*With one,* let :math:`D > 0` be the time by which it was seen beyond :math:`x_1`.
Every term is at most :math:`\log b` (a failure) or 0. As :math:`b \to 0` the sum
goes to minus infinity by :math:`R \log b`. That unit has :math:`z \ge b D`, so
that for :math:`b D \ge 1` its term is at most :math:`\log b + \log(b D) - b D / 2`
or, where it is running, :math:`-b D / 2`, and as :math:`b \to \infty` the sum goes to minus infinity too. For
:math:`b` between two positive numbers it does so as :math:`\gamma \to -\infty`,
as then the first failure's :math:`z \to \infty`. So the points at least as good as
any given one lie in a bounded set, closed as the sum is continuous where it is
finite and falls to minus infinity elsewhere (a Rayleigh's failure at :math:`z =
0`). There is a highest point.

*Only one.* Let the value halfway between two highest points be the same. Then each
row's is the mean of its two. From :math:`\log b - z` or :math:`\log b + \log z -
z^2 / 2` summed over the failures, :math:`\log b` has to be the mean, so :math:`b`
is the same for both. For the Rayleigh :math:`\log z - z^2 / 2` is strictly
concave, so :math:`z` and with it :math:`\gamma` are the same too. For the
Exponential with :math:`b` held the sum is, in :math:`\gamma`, :math:`b` times
the count of the units ahead of it, times :math:`\gamma`, plus a constant: it rises
strictly up to :math:`x_1`, so both have :math:`\gamma = x_1`. A concave function
has no peak but its highest points.

(b) An Exponential has no memory. Let a row's window (its truncation,
or everything) start at :math:`l`. Up to :math:`\gamma = l` the row's chance does
not depend on :math:`\gamma`. Beyond it, it is a constant times :math:`e^{b \gamma}
/ (1 - e^{-b (u - \gamma)})` for the window's end :math:`u > x_1`, or a constant times
:math:`e^{b \gamma}` where it has none: both rise strictly with :math:`\gamma`. A running
unit last seen before :math:`\gamma` has the chance 1. So with :math:`b` held each row's chance never
falls as :math:`\gamma` rises to :math:`x_1`. (In a window that ends at :math:`x_1` a failure
there has a chance without an upper limit as :math:`\gamma \to x_1`.) A Gompertz's hazard at the age
:math:`x` can be written :math:`B e^{\alpha x}`, whatever :math:`\gamma` is, if
:math:`B` takes up :math:`e^{-\alpha \gamma}`. It starts at :math:`\gamma`. For
the same :math:`(\alpha, B)` a later offset leaves the hazard at each failure as it
is and takes hazard away before it, from every row that is not entered later than that.

*The peaks.* Hold the other parameters, :math:`b` or :math:`(\alpha, B)`. By the above the
likelihood never falls as :math:`\gamma` rises to :math:`x_1`. So a local maximum among the
members with :math:`\gamma = x_1` is one among all: next to it, a member is no better than the one
with the same other parameters and :math:`\gamma = x_1`. A row of the kind named has a chance
that rises strictly at every :math:`\gamma < x_1`, so with one there is no other peak. If every
unit entered late, no chance depends on :math:`\gamma` up to the first entry. The failure at
:math:`x_1` entered before :math:`x_1`, and from its entry on its chance rises strictly, so the
likelihood is higher at :math:`x_1`. :math:`\blacksquare`

An example of the last: an Exponential on failures at 5, 7, 9, 14 and 20 that entered at 1, 2, 3, 2
and 1 has the log-likelihood -16.0960 at the rate 0.1087 and every offset up to 1, those before 1
local maxima, and -13.9588 at the best rate and the offset 5. A climb that starts at such an offset has no slope in it to follow. What is
known of a climb for the family without an offset is so for one with the offset put at :math:`x_1`.

*Convergence* in (a): the sum is concave, but not smooth where the offset passes
the age of a running unit, and its highest point can be at such a kink or on the
edge :math:`\gamma = x_1`. P.Theorem 4 is about smooth functions, and does not
cover it: **not proven**.

*The fit in hand* in (a). Inside the set, P.Theorem 5. On the edge or a kink:

**Theorem 2a.** *Let* :math:`k \le x_1` *be the offset, let* :math:`b_1 < b^* <
b_2`, *and let* :math:`E_j` *be the slope of the log-likelihood* :math:`\ell` *at*
:math:`(b_j, \gamma = k)` *along* :math:`b` *with the offset held. Let*
:math:`M_j^-` *and* :math:`M_j^+` *be its slopes in* :math:`m` *there towards an
earlier and a later offset. If* :math:`E_1 > 0 > E_2`, :math:`M_j^- > 0` *and*
:math:`M_j^+ < 0` *(or* :math:`k = x_1` *), then for every* :math:`(m, b)`

.. math::

    \ell(m, b) \le \ell(k b^*, b^*) + \tfrac32 (E_1 - E_2)
    \max(b^* - b_1, b_2 - b^*) .

*Proof.* Take the coordinates :math:`b` and :math:`u = m - b k`. On the side
:math:`u \le 0` a concave function is below each of its tangent planes,
:math:`\ell_j + E_j (b - b_j) + M_j^- u`. Mix the two with :math:`w_1 = -E_2 / (E_1
- E_2)` and :math:`w_2 = E_1 / (E_1 - E_2)`. The terms in :math:`b` cancel, and
:math:`(w_1 M_1^- + w_2 M_2^-) u \le 0`. On the other side it is so with
:math:`M^+`. So :math:`\ell` is at most :math:`H = \sum w_j (\ell_j - E_j b_j)`,
which is the mix at :math:`b^*` too. Let :math:`e` be the slope at :math:`b^*`
along :math:`b`, so :math:`E_2 \le e \le E_1`. By concavity :math:`\ell_j \le
\ell(k b^*, b^*) + e (b_j - b^*)`. So :math:`H` is above the fit by at most
:math:`w_1 (E_1 - e)(b^* - b_1) + w_2 (e - E_2)(b_2 - b^*)`, and :math:`w_1 (E_1 -
e) + w_2 (e - E_2) \le 2 E_1 |E_2| / (E_1 + |E_2|) + |e|`. The first is the harmonic
mean of :math:`E_1` and :math:`|E_2|`, at most half of :math:`E_1 - E_2`, and
:math:`|e|` is at most :math:`E_1 - E_2`. :math:`\blacksquare`

An offset on an InverseGaussian, failures only
----------------------------------------------

Let not all ages be the same. Write :math:`f` for the share of the units that
failed at :math:`x_1`, and measure ages from their mean in units of the distance
from it to :math:`x_1`: :math:`d_i \ge -1`, with the mean 0. Let :math:`s \in (0,
1)` stand for the offset at the distance :math:`1 / s` before the mean, so that an
age from the offset is :math:`(1 + s d) / s`. With :math:`E` the mean over the
units, put

.. math::

    D = -E \log(1 + s d), \qquad C = E \frac{d^2}{1 + s d}, \qquad
    P(s) = \tfrac32 D - \tfrac12 \log C .

**Theorem 3.** *With the offset held at* :math:`s` *the best* :math:`(\mu,
\lambda)` *is one point, and the log-likelihood of a unit there is* :math:`P(s)`
*plus a constant. So:*

*(a) if* :math:`f > 1/3` *there is no upper limit;*

*(b) if* :math:`f < 1/3` *there is a highest point exactly where* :math:`P(s) \ge
P(0)` *for some* :math:`s \in (0, 1)`.

*Proof.* Let :math:`w` be an age from the offset, :math:`A` the mean of the
:math:`w` and :math:`H` their harmonic mean. The mean log density is a constant
plus :math:`\tfrac12 \log \lambda - \tfrac32 E \log w - \tfrac{\lambda}{2} q`, with
:math:`q = E (w - \mu)^2 / (\mu^2 w) = A / \mu^2 - 2 / \mu + 1 / H`. This is least,
once, at :math:`\mu = A`, where it is :math:`1 / H - 1 / A > 0`. Then
:math:`\lambda = 1 / q` is best. Here :math:`A = 1 / s`. From :math:`1 / (1 + t) =
1 - t + t^2 / (1 + t)` with :math:`E d = 0` the mean of :math:`1 / (1 + s d)` is
:math:`1 + s^2 C`, so :math:`q = s^3 C`. And :math:`E \log w = -\log s - D`. Put
together: :math:`-\tfrac32 \log s - \tfrac12 \log C + \tfrac32 \log s + \tfrac32 D
- \tfrac12`.

As :math:`s \to 1`, with :math:`v = 1 - s`, :math:`D = -f \log v + O(1)` and
:math:`C = f / v + O(1)`. So :math:`P = \tfrac12 (3 f - 1) (-\log v) + O(1)`. For
:math:`f > 1/3` it goes to infinity, for :math:`f < 1/3` to minus infinity.
:math:`P` is continuous on :math:`[0, 1)`. For :math:`f < 1/3` it therefore has a
highest value on :math:`[0, 1)`. Where that is at some :math:`s > 0` it is a
highest point of the likelihood. Where it is at :math:`s = 0` alone, it is
approached as the offset runs off to minus infinity and not reached.
:math:`\blacksquare`

For :math:`f = 1/3` the two logs cancel and :math:`P` has a finite limit at the
first failure. The four statements are **not proven** for it here.

**How many peaks:** the most is not known. **Convergence:** not proven, as more
than one peak is not ruled out.

*The fit in hand.* The slope of :math:`P` is :math:`K = \tfrac32 s C - C' / (2 C)`,
as :math:`D' = s C`.

**Theorem 4.** *(a) Let* :math:`c = E[d^2 / (1 + s d); d > -1]`, *with* :math:`c \le
\bar c` *and* :math:`c' \ge \underline c'` *for* :math:`1 - e \le s \le 1`. *If*
:math:`g = f + \min(e^2 \underline c', 0) > 0` *and* :math:`\tfrac32 (f + e \bar c)
- g / (2 (f + e \bar c)) < 0`, *then* :math:`K < 0` *on* :math:`[1 - e, 1)`.
*(b) On a cell on which* :math:`K' \ne 0` *there is one turn of* :math:`P` *at most,
and it is there exactly where* :math:`K` *has different signs at the two ends.*

*Proof.* (a) With :math:`v = 1 - s \le e`, :math:`C = f / v + c` and :math:`C' = f
/ v^2 + c'`. So :math:`v K = \tfrac32 s (f + v c) - (f + v^2 c') / (2 (f + v c))`,
which is at most the number in the condition. (b) is clear. :math:`\blacksquare`

The terms of :math:`C`, :math:`C'` and :math:`C''` are each monotone in :math:`s`,
so their values at the ends of a cell bound :math:`K' = \tfrac32 C + \tfrac32 s C' -
C'' / (2 C) + (C' / C)^2 / 2`. Cells are halved until each has a sign of :math:`K` or
of :math:`K'`. As (a) has the rest of the range, all peaks are then known. *This
step is a computation*, with enclosures (last section). Next to a peak at
:math:`s^*` between :math:`s_1` and :math:`s_2`, :math:`P(s^*) \le P(s_1) + (s_2 -
s_1) \max |K|`. The largest of these, times :math:`N`, less the log-likelihood of the
fit is reported as ``maximum_gap``.

An offset, where the likelihood has no limit
--------------------------------------------

**Theorem 5.** *Without truncation, let there be an exact failure, and let every unit found
failed by an age, and every interval, end after* :math:`x_1`. *Then the likelihood of a Weibull,
LogNormal, LogLogistic or Gamma with an offset has no upper limit.*

*Proof.* Let the offset be :math:`x_1 - v`, :math:`v \to 0`, and :math:`n_1` the
count of the failures at :math:`x_1`.

*Weibull, LogLogistic, Gamma.* Hold the scale and a shape :math:`\beta < 1`. Near 0
the density is a positive constant times :math:`w^{\beta - 1}`, so the failures at
:math:`x_1` add :math:`n_1 (1 - \beta) \log(1 / v)` and a bounded term. Every other
row's chance or density tends to a finite number above 0: a later failure's density
at a positive age, a running unit's survival, and the chance of a range that ends
after :math:`x_1`. So the sum goes to infinity.

*LogNormal.* Put :math:`q = \log(1 / v)`, :math:`\mu = 0` and :math:`\sigma = q`. A
failure at :math:`x_1` adds :math:`-\log q + q - \tfrac12` and a constant. A later
one, at the age :math:`d` from :math:`x_1`, has :math:`\log(d + v) / q \to 0` and
adds :math:`-\log q` and a bounded term. A running unit's :math:`z = \log(w) / q`
tends to 0 and its chance to a half or more (it is 1 for one behind the offset), and
so does that of a unit found failed by an age. An interval's chance is at least a
constant over :math:`q`. So the sum is at least :math:`n_1 q - N \log q` less a
constant, which goes to infinity. :math:`\blacksquare`

So no best answer exists on any such data. What a fit can be is at a peak, and what
can be proven of the data is how many there are. Where a unit is known to have failed
by :math:`x_1` or before, the theorem does not apply, and nothing is claimed.

Let :math:`v > 0` be the distance of the offset from :math:`x_1`, and :math:`P(v)`
the highest log-likelihood with it held. For the first three families, on exact
failures, running units and units found failed that leave P.Theorem 2 a highest
point at each :math:`v`, that point is one, :math:`(a^*, b^*)(v)`, it is smooth in
:math:`v` while no running unit's age is passed (the implicit function theorem, as
the second derivative is not singular), and the peaks of the likelihood are the
peaks of :math:`P`.

How many peaks an offset can give
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Used below, and called **(B)**: *if continuous functions tend, uniformly on a closed
bounded box, to a limit that is higher at one inner point than anywhere on the box's
boundary, then from some point on each has a local maximum inside the box.* Counts
may be any numbers above 0: such a maximum survives a small change of them, so they
can be fractions, and multiplying all by one number moves no peak.

**Theorem 6.** *For every* :math:`K` *there are exact failures, and* :math:`K`
*running units last seen before the first of them, on which a Weibull with an offset
has at least* :math:`K` *peaks. The same holds for a LogLogistic.*

*Proof.* Let :math:`w` be the time from the offset to an age and :math:`z = a + b
\log w`.

*Step 1. Where the slope is 0,* :math:`b > 1` *(exact failures only).* The log
density of a failure has the derivative :math:`((b - 1) - b e^z) / w` in :math:`v`
for a Weibull and :math:`((b - 1) - 2 b G(z)) / w` for a LogLogistic, :math:`G` the
logistic distribution function. For :math:`b \le 1` each is below 0, and so is the
sum.

*Step 2. Data whose profile has a dip with* :math:`1 < b < 2`. Put a share
:math:`r` of the failures at the first age and the rest at fixed later ages, at
least two different ones, for which one law fitted to them alone, from the first age,
has a shape :math:`b_o > 1`. Put :math:`v = e^{-Q / r}`. With :math:`L_o(a, b)` the
log-likelihood of the rest at :math:`v = 0`, the log-likelihood tends, as :math:`r
\to 0`, to :math:`L_o(a, b) - (b - 1) Q`: the first failures add :math:`r (\log b +
a + b \log v - \log v)` and a term that tends to 0. This is uniform for :math:`Q` in
a closed range above 0 and :math:`(a, b)` in a closed box. The profile
:math:`p(Q)` of the limit is a maximum of functions linear in :math:`Q`, so convex,
with :math:`p' = -(b(Q) - 1)`. :math:`b(Q)` falls strictly and continuously from
:math:`b_o` to 0, as :math:`L_o` is strictly concave. So :math:`p` has its one
minimum where :math:`b(Q) = 1`. For a small :math:`r` the profile then has a local
minimum near it, with :math:`b` as near to 1 as we like, so below 2, and above 1 by
step 1. Fix such an :math:`r`. Call the place :math:`v^*` and the best values there
:math:`a^*, b^*`. The profile is analytic in :math:`v` and not constant, so near the
dip it is :math:`P^* + c u^{2 h} (1 + o(1))` with :math:`u = v - v^*`, :math:`c > 0`
and a whole number :math:`h \ge 1`.

*Step 3. Add running units.* Put unit :math:`l` where the offset reaches it at
:math:`u = t X_l`, :math:`t` small, with the count :math:`m_l = t^{2 h - b^*} S_l
e^{-a^*}`. While the offset is before it, by :math:`w = u - t X_l`, it adds
:math:`-m_l e^{a} w^{b} (1 + o(1))`; after that nothing. For :math:`u = t X` this is
:math:`-t^{2 h} S_l (X - X_l)_+^{b^*}`, but for a relative error that tends to 0. It
also moves the best :math:`(a, b)`: its slope in them is of the size :math:`t^{2 h}
|\log t|`, so the profile gains no more than the order :math:`t^{4 h} (\log t)^2`;
and that the best :math:`(a, b)` without it is not quite :math:`(a^*, b^*)` changes
it by the order :math:`t^{2 h + 1} |\log t|`. So, uniformly for :math:`X` in a closed
range,

.. math::

    \frac{P - P^*}{t^{2 h}} \to F(X) = c X^{2 h} - \sum_l S_l (X - X_l)_+^{b^*} .

*Step 4.* :math:`F` *can have* :math:`K` *strict local maxima.* With the first
:math:`l - 1` units in place :math:`F \to \infty`, as :math:`b^* < 2 \le 2 h`. So
there is an :math:`X_l > 0` beyond all local maxima so far where it is rising. Give
unit :math:`l` an :math:`S_l` so large that the new :math:`F` is lower at :math:`X_l
+ 1` than at :math:`X_l`. Nothing has changed below :math:`X_l`. The new :math:`F`
rises up to :math:`X_l` and is lower at :math:`X_l + 1`, so there is one more local
maximum between a point just below :math:`X_l` and :math:`X_l + 1`, higher than at
both ends. After :math:`K` units there are :math:`K`. By (B) the profile has them too
for a small :math:`t`. :math:`\blacksquare`

A LogLogistic on eight ages with three peaks, each just before the age of a running
unit, is in the tests (``test_three_peaks_of_a_loglogistic``).

**Theorem 7.** *For every* :math:`K` *there are exact failures at* :math:`K + 2`
*different ages on which a LogNormal with an offset has at least* :math:`K` *peaks.*

*Proof.* With :math:`y = \log(\text{age} - \text{offset})` the profile is, for a unit
and less a constant, :math:`P = -\operatorname{mean}(y) - \tfrac12 \log
\operatorname{var}(y)`.

*The data.* Let :math:`r` be small. Numbers :math:`A_0 = 1 > A_1 > \cdots > A_{K-1} >
0` and :math:`0 < D_1 < \cdots < D_{K-1}` are chosen below. Measured from the first
age, put a share :math:`r A_{K-1}` at 0, a share :math:`r (A_{j-1} - A_j)` at the
distance :math:`e^{-D_j / r}` for :math:`j = 1, \ldots, K - 1`, and half of the rest at
each of :math:`e^{-\sqrt{k / r}}` and :math:`e^{\sqrt{k / r}}`, with a fixed :math:`0
< k < 1/4`.

*The limit.* Let the offset be :math:`e^{-Q / r}` before the first age, :math:`Q` in a
closed range above 0. At the distance :math:`e^{-D / r}`, :math:`y = -\min(Q, D) / r`
but for :math:`\log 2` at most; at the last two places it is :math:`\mp \sqrt{k / r}`
but for errors that tend to 0. With :math:`T(Q)` and :math:`U(Q)` the sums over the
early ages of (share :math:`/ r`) times :math:`\min(Q, D)` and :math:`\min(Q, D)^2`,
:math:`\operatorname{mean}(y) = -T + o(1)` and :math:`r \operatorname{var}(y) = k + U
+ o(1)`. Hence, uniformly, :math:`P + \tfrac12 \log(1 / r) \to F(Q) = T - \tfrac12
\log(k + U)`.

*Its slope.* Let :math:`A(Q)` be the sum of (share :math:`/ r`) over the ages with
:math:`D > Q`: it is :math:`A_j` for :math:`D_j < Q < D_{j+1}`. Then :math:`T' = A`
and :math:`U' = 2 Q A`, so :math:`F' = A g / (k + U)` with :math:`g = k + U(Q) - Q`,
which is continuous. So :math:`F` has a local maximum wherever :math:`g` goes from
above 0 to below it.

*The choice.* For :math:`Q < D_1`, :math:`g = k + Q^2 - Q`: above 0, then below 0 (as
:math:`k < 1/4`), then above 0 again. That is one maximum. Given :math:`A_{j-1}`,
:math:`g \to \infty` where nothing else is changed, so take :math:`D_j` where it is
above 0. From there :math:`g = g(D_j) + A_j (Q^2 - D_j^2) - (Q - D_j)`, which for a
small enough :math:`A_j` goes below 0, and later rises for good. That is one maximum
more for each :math:`j`: in all :math:`K`, each strict. By (B) the profile has them
for a small :math:`r`. :math:`\blacksquare`

**Theorem 7a.** *For every* :math:`K` *there are exact failures alone on which a Weibull
with an offset has at least* :math:`K` *peaks. The same holds for a LogLogistic.*

*Proof.* A *dip* is a strict local minimum of the profile :math:`P(\gamma)`, here of a unit:
counts are shares that add to 1.

*A start.* Step 2 of Theorem 6 gives exact failures whose profile has a dip. It is strict, as
the profile is analytic and not constant. By step 1 there the shape is above 1 at any dip.

*One more failure.* Take data with a dip at :math:`\gamma^*`. The best shape
:math:`b(\gamma)` is continuous and :math:`b(\gamma^*) > 1`. So there is an age :math:`x`
just after :math:`\gamma^*`, and before the first failure, with :math:`P(x) > P(\gamma^*)`
and :math:`b(x) > 1`. Add failures at the age :math:`x`, as a share :math:`r` of all. The offset
now has to be below :math:`x`.

*What it does.* As :math:`r \to 0`, at a fixed offset below :math:`x` the new profile tends to
:math:`P`, uniformly on closed ranges below :math:`x`. So all strict peaks below
:math:`\gamma^*` are still there for a small :math:`r`. At the offset :math:`x - e^{-T / r}`,
:math:`T > 0` fixed, it tends to :math:`p(T)`, the highest value over :math:`(a, b)` of
:math:`L(a, b) - (b - 1) T`, with :math:`L` the old log-likelihood at the offset :math:`x`: step
2 of Theorem 6. (With two different ages :math:`L` falls without end as :math:`b \to 0`, where
:math:`-(b - 1) T \le T`, and at least as fast as linearly as :math:`b` grows,
as it is concave with a highest point. So the highest value is at a point.)

*A new peak.* :math:`p(0) = P(x)` and :math:`p'(0) = -(b(x) - 1) < 0`, so :math:`p(T) < P(x)`
for a small :math:`T > 0`. Fix it. :math:`P` is continuous at :math:`x`, so there is an offset
:math:`m` between :math:`\gamma^*` and :math:`x` with :math:`P(m)` above both :math:`p(T)` and
:math:`P(\gamma^*)`. For a small :math:`r` the new profile is then higher at :math:`m` than at
:math:`\gamma^*` and than at :math:`x - e^{-T / r}`. Between these two it has a local maximum,
which was not there before.

*A new dip.* As the offset closes on :math:`x` the likelihood has no upper limit (Theorem 5). So
beyond the new peak there is a local minimum. It is strict, and its shape is above 1, by step 1
of Theorem 6. The new data are such as the second step asks for. Each round leaves the peaks
below the old dip and puts one more below the new dip (peaks above the old dip may go). So after
:math:`K` rounds there are :math:`K` or more. :math:`\blacksquare`

A Weibull on failures at 10, 11, 17.6 and 21.6, of which 1, 66, 93 and 45, has two peaks, at the
offsets 0.0022 and 9.92; a LogLogistic on failures at 10, 11, 33.3 and 64.3, of which 1, 66, 138
and 21, at -80.9 and 9.988 (``test_two_peaks_on_failures_alone``).

**Theorem 7b.** *On given data without a running unit last seen before* :math:`x_1` *the number of
peaks is finite: for a Weibull, LogNormal or LogLogistic on exact failures, running units and units
found failed by an age after* :math:`x_1`, *and for a Gamma or InverseGaussian on exact
failures not all at one age (an InverseGaussian with other than a third of them at the first).*

*Proof.* Take the first three families. If one age explains every row (P.Theorem 2: no failure at
another age, no unit seen running later than it, none found failed by an earlier one), it does so
with every offset. Then the likelihood has no highest point in :math:`(a, b)` at any offset; as it is
concave there it has no local one either, and the number of peaks is 0. Else the peaks are those of
the profile, a function of one number. In the far chart it is
analytic on a neighbourhood of :math:`[0, 1]`: the log-likelihood is analytic in :math:`(a, b, s)`
there, also at :math:`s = 0`, and strictly concave in :math:`(a, b)` with a second derivative that
is not singular, so the best :math:`(a, b)` is analytic in :math:`s` (the implicit function
theorem). So it is in the near chart. An analytic function of one number that is not constant has
finitely many points with a slope of zero in a closed bounded interval. The profile is not
constant, by Theorem 5. It is left to show that no peaks gather at the first failure. In the
corner chart the best point and all the bounds of Theorem 8 are continuous for :math:`0 \le e \le
e_1`: at :math:`e = 0` the rows are failures at :math:`y = -1` and rows at :math:`y = 0`, of which
one at least is a failure or still running, as else :math:`x_1` would explain every row, so
P.Theorem 2 gives a highest point there. So Theorem 10 has a finite :math:`A`, and its condition holds for a small enough :math:`e_1`.

*InverseGaussian.* :math:`P` in Theorem 3 is analytic in :math:`s` on a neighbourhood of :math:`[0, 1 -
\epsilon]`, and next to :math:`s = 1` it only rises or only falls, by :math:`v K \to (3 f - 1) / 2
\ne 0` in the proof of Theorem 4. So it is not constant, and its slope is 0 at finitely many points.

*Gamma.* By the last argument of this section the slope of the profile has the sign of :math:`G(s) = D(s)
- l(1 / \tau(s))`, with :math:`l(k) = \log k - \psi(k)` and :math:`\tau = s^2 C / (1 + s^2 C)`, and next to
:math:`s = 1` there is one zero of :math:`G` at most. :math:`G` is analytic on :math:`(0, 1)`. So if it had
infinitely many zeros they would gather at :math:`s = 0` (or :math:`G` would be 0 everywhere). There
:math:`l` is not analytic, but as :math:`\tau \to 0` it has the asymptotic series (Stirling)

.. math::

    l(1 / \tau) \sim \hat l(\tau) = \frac{\tau}{2} + \sum_{m \ge 1} \frac{B_{2 m}}{2 m} \tau^{2 m} ,

and :math:`D` and :math:`\tau` are analytic at :math:`s = 0`. So :math:`G` has an asymptotic series in
:math:`s`, that of :math:`D - \hat l(\tau(s))`. If one of its coefficients is not 0, the first such gives
:math:`G` its sign next to 0, and no zeros gather there. Let all be 0. Then :math:`\hat l(\tau(s)) = D(s)`
as power series, and the right side converges for small :math:`s`. As :math:`C(0) = E d^2 > 0`,
:math:`\tau = r^2` with :math:`r = s \sqrt{C / (1 + s^2 C)}`, which is analytic at 0 with a slope that
is not 0. So :math:`s` is a convergent power series in :math:`r`, and :math:`\hat l(r^2)`, which is
:math:`D` of that series, converges for small :math:`r`. But :math:`|B_{2 m}| \ge 2 (2 m)! / (2 \pi)^{2 m}`,
so :math:`\hat l` converges for no :math:`\tau \ne 0`: a contradiction. :math:`\blacksquare`

With a running unit last seen before :math:`x_1` the profile is not analytic where the offset passes
its age, and that the number is finite is **not proven**.

**Not known:** the most for a Gamma; no data with two peaks are known for it.

**Convergence** is false: by Theorem 5 a climb can run to the first failure, and by
Theorems 6 to 7a it can stop at a lower peak.

A LogNormal's peak without a search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*What is known already.* With the mean and the spread at their best one equation in the offset is
left: Cohen (1951) and Hill (1963), for failures at known ages. Nothing of that is new here.

*What is solved.* Let the data be those of Theorem 5, of failures, running units, units found failed
and intervals, and let no one age explain every row. For an offset :math:`\gamma < x_1` let
:math:`w_i` be the age of a row from it, :math:`z = (\log w - \mu) / \sigma`, and :math:`r_i` the
slope of a row's term in :math:`\mu`, times :math:`\sigma`: :math:`z` for a failure, :math:`\phi(z) /
\Phi(-z)` for a running unit, :math:`-\phi(z) / \Phi(z)` for one found failed; an interval has one
such number at each end, :math:`p_1` and :math:`-p_2` of Lemma 2 of :doc:`/proofs/normal_direct`. The
slope of the log-likelihood in :math:`\gamma` with :math:`\mu` and :math:`\sigma` held is

.. math::

    S(\gamma) = \sum_{\text{failures}} \frac{n_i}{w_i} + \frac1\sigma \sum_{\text{ends}}
    \frac{n_i r_i}{w_i} .

(1) *At each offset there is one best* :math:`(\mu, \sigma)`. Whether one age explains every row does not
hang on the offset: a running unit whose age the offset passes never spoke against
:math:`x_1`, and an interval whose first age it passes is a unit found failed. So P.Theorem 2 gives a
best answer at each, and Theorem 1 of :doc:`/proofs/normal_direct` says that it is the only one. It
moves continuously with :math:`\gamma`, as the terms do (the one of a unit whose age the offset passes
tends to 0 with its slopes). (2) *The slope of the profile* :math:`P` *is* :math:`S` *at the best*
:math:`(\mu, \sigma)`, as the other two slopes are 0 there. There :math:`\sum n_i r_i = 0` too, so
:math:`1 / w_i` can be replaced by :math:`1 / w_i - 1 / (x_1 - \gamma)` in the second sum. Far out
that keeps the digits which :math:`S` as it stands loses. (3) *Where* :math:`P` *rises at one offset and
falls at a later one, the likelihood has a peak between them:* :math:`P` is continuous on the
closed stretch, and its highest value there is not at an end. At such a point
:math:`(\gamma^*, \mu^*, \sigma^*)` every point near it has a log-likelihood of at most
:math:`P(\gamma) \le P(\gamma^*)`.

The fit reads the sign of :math:`S` at offsets from 10,000 ranges of the ages before :math:`x_1` in
to about where only the rise of Theorem 5 is left, and more closely where :math:`S` comes near 0 without
passing it. It closes in on each turn from rising to falling, by secants and halving, and takes the
highest of the peaks that it finds so. An offset nearer to :math:`x_1` than about
:math:`10^{-8}` of the range counts as on the first failure: where the highest peak is there, the fit
is left to the search.

*What is not proven of it.* That it finds every peak, and so the highest. By Theorem 7 there is no limit to
their number, and two between neighbouring offsets can go unseen. The cover below counts them all on
the data in hand; a fit asks it only before data are refused for having no peak, and
``model.maximum_check()`` on request.

The peaks on the data in hand: a cover
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*Weibull, LogNormal and LogLogistic on exact failures, running units and units found
failed by an age after* :math:`x_1`. The whole range :math:`0 < v < \infty` is covered by three charts, with the
ages :math:`d` measured from :math:`x_1`:

- *far*: :math:`s = 1 / v \in [0, 1]`, :math:`z = a + b y`, :math:`y = \log(1 + s d) /
  s`, which is :math:`d` at :math:`s = 0`;
- *near*: :math:`q = -\log v \in [0, q_1]`, :math:`y = \log(d + v)`;
- *the corner*: :math:`e = 1 / q \in (0, 1 / q_1]`, :math:`y = e \log(d + v)`.

In each, :math:`(a, b)` is that of the family times a number that depends on the
chart's coordinate, a change of coordinates that moves no peak.

**Theorem 8.** (A cell.) *Let* :math:`L(t, s)`, :math:`t = (a, b)`, *be the
log-likelihood in a chart, smooth and concave in* :math:`t`. *Take any point*
:math:`t_0`, *any invertible* :math:`S`, *any* :math:`T`, *a cell* :math:`|s - s_0| \le
h`, *and* :math:`M(e, s) = L(t_0 + T (s - s_0) + S e, s)`. *Suppose that for all*
:math:`s` *of the cell and* :math:`|e| \le r`, :math:`b > 0`, :math:`-M_{ee} \ge m >
0`, :math:`|M_{es}| \le k` *and* :math:`B_1 \le M_{ss} \le B_2`. *Let* :math:`f \ge
|M_e(0, s_0)|` *and* :math:`(f + k h) / m < r`. *Then for each* :math:`s` *of the cell
the best* :math:`t` *is one point, within* :math:`(f + k h) / m` *of* :math:`e = 0`,
*and the profile* :math:`P` *has*

.. math::

    B_1 \le P'' \le B_2 + k^2 / m , \qquad |P'(s_0) - M_s(0, s_0)| \le k f / m .

*Proof.* :math:`|M_e(0, s)| \le f + k h`. On :math:`|e| = r`, :math:`e \cdot M_e(e, s)
\le e \cdot M_e(0, s) - m r^2 \le r (f + k h - m r) < 0`. So the highest point of
:math:`M(\cdot, s)` on the ball is inside it. It is the highest of all :math:`t`, and
the only one, as :math:`L` is concave in :math:`t`, strictly on the ball. There
:math:`0 = e^* \cdot M_e(e^*, s) \le |e^*| (f + k h) - m |e^*|^2`. By the implicit
function theorem :math:`P'(s) = M_s(e^*, s)` and :math:`P'' = M_{ss} + M_{se}
(-M_{ee})^{-1} M_{es}`, whose last term is between 0 and :math:`k^2 / m`. At
:math:`s_0`, :math:`|e^*| \le f / m`, and :math:`M_s` changes by at most :math:`k
|e^*|` on the way there. :math:`\blacksquare`

So :math:`P'` is known all over the cell to within its value at the middle and
:math:`h` times the bound on :math:`P''`. The numbers :math:`m, k, B_1, B_2` come from
the rows. For :math:`|e| \le r` and :math:`s` on the cell each row's :math:`z` is in
a range: in the far and near charts :math:`y` and its first two derivatives are monotone in
:math:`s` (the second, in the near chart, is :math:`\rho (1 - \rho)` for :math:`\rho = v / (d + v)`, highest at
a half), and :math:`z` moves along the line by at most :math:`h \max|z_s|` and across it
by :math:`r \max |S^{\mathsf T} (1, y)|`. The first derivative of a row's log chance in
:math:`z` falls, and the second is monotone, or a product of two monotone factors. In
the far chart, :math:`y`, :math:`-y'` and :math:`y''` are the means over :math:`u \in
(0, 1)` of :math:`d (1 + s d u)^{-1}`, :math:`d^2 u (1 + s d u)^{-2}` and :math:`2 d^3
u^2 (1 + s d u)^{-3}`, so smooth through :math:`s = 0`.

**Theorem 9.** (A running unit that the offset passes.) *Let* :math:`w` *be the time to
the age of a running unit, at most* :math:`W \le 1` *on the cell,* :math:`y = c \log w`,
*and* :math:`H = -(\log \bar G)'` *the hazard of* :math:`z`, *with* :math:`\bar G` *its
chance to be running. Let* :math:`Z` *be the most that* :math:`z` *is,* :math:`\kappa =
H'(Z) / H(Z)` *and* :math:`p = \kappa \, b_{\min} c_{\min}`. *Then* :math:`H(z) (\alpha +
\beta |\log w|) \le H(Z) (\alpha + \beta (|\log W| + 1 / (\mathrm{e} p)))` *for* :math:`\alpha,
\beta \ge 0`, *and for* :math:`p \ge 1`, :math:`H(z) / w \le H(Z) / W`. *The unit's term
only rises as the offset comes in, and is 0 once it is passed.*

*Proof.* For the three laws :math:`H' / H` falls as :math:`z` rises (Theorem 1), so
:math:`H(z) \le H(Z) e^{-\kappa (Z - z)}` for :math:`z \le Z`. Take for :math:`Z` the
largest :math:`a` plus :math:`b_{\min} c_{\min} \log W`. Then :math:`Z - z \ge b_{\min}
c_{\min} \log(W / w)`, and :math:`H(z) \le H(Z) (w / W)^p`. Now :math:`x^p \le 1` and
:math:`x^p \log(1 / x) \le 1 / (\mathrm{e} p)` for :math:`0 < x \le 1`, and :math:`x^{p - 1} \le
1` for :math:`p \ge 1`. The term is :math:`\log \bar G(z)`, :math:`z` falls with
:math:`w`, and it is 0 at :math:`w = 0`. :math:`\blacksquare`

(:math:`W \le 1` holds in both charts, as such a unit has :math:`d < 0`.) Such units are left out
of the sums of Theorem 8, where they only add to :math:`m`, and their slopes in :math:`t` and
:math:`s` are added to the errors. On a cell with one, :math:`L` is not smooth where it is passed.
There only a sign of :math:`P'` is claimed, never one of :math:`P''`: it holds at every offset but
the passing itself, where :math:`P` is continuous, so :math:`P` still rises or falls all over the
cell.

**Theorem 10.** (The corner.) *Let* :math:`n_1` *be the count of the failures at*
:math:`x_1`, *and* :math:`A \ge 0` *at least the slope in* :math:`e`, *for* :math:`0 < e
\le e_1 < 1/3`, *of the profile without the terms named in the proof. If* :math:`e_1 R -
n_1 + e_1^2 A < 0`, *the likelihood rises all the way from* :math:`e_1` *to the first
failure.*

*Proof.* The chart's :math:`b` is that of the family times :math:`1 / e`. So
:math:`\log b` of each failure gives :math:`R \log e` beside the chart's own, and
:math:`-\log w` gives :math:`n_1 / e` for the first failures and :math:`-\log(d + v)` for
a later one, whose slope in :math:`e` is :math:`-v / (e^2 (d + v)) \le 0`. So the slope
of the profile in :math:`e` is at most :math:`(e^2 A + e R - n_1) / e^2`, whose top is
below 0 for every :math:`e \le e_1` if it is for :math:`e_1`. And :math:`e` falls to 0 as
the offset comes to the first failure. :math:`\blacksquare`

:math:`A` is Theorem 8's bound on one cell :math:`[0, e_1]`. There :math:`y = -1` for the
first failures. For a later age :math:`y` is convex in :math:`e`, so highest at an end, and it is at
least :math:`\min(0, e_1 \log d)`, as :math:`d + v \ge d`; :math:`y' = \log w + v / (e w)` and :math:`0 \le y'' \le
v / (e^3 w)`, bounds that rise with :math:`e` while :math:`1 / e > 3 / (1 - v / w)`,
which :math:`1 / e \ge 4` and :math:`v / w \le 10^{-3}` make sure of.

**Theorem 11.** *If the cells of the far and near charts each have a sign of*
:math:`P'` *all over, or a sign of* :math:`P''` *all over and signs of* :math:`P'` *at
both ends, and Theorem 10 holds from the last, then every peak of the likelihood is
known: one on each cell of the second kind on which* :math:`P'` *goes from above 0 to
below, and no other. A fit is below the highest peak by at most*

.. math::

    \max_j \left( L_j + \frac{g_j^2}{2 B_j} + \frac{f_j^2}{2 m_j} \right) - \ell(\text{fit}),

*for a point* :math:`(t_j, s_j)` *on the cell of each peak* :math:`j`, *its
log-likelihood* :math:`L_j`, *the slope* :math:`g_j` *of the profile at* :math:`s_j` *and
the least* :math:`B_j` *that* :math:`-P''` *is on the cell.*

*Proof.* On a cell of the second kind :math:`P'` is monotone. The rest is Theorem 8:
:math:`P(s_j) \le L_j + f_j^2 / (2 m_j)`, as :math:`-M_{ee} \ge m_j` on the way to the
best :math:`t`, and :math:`P` rises from :math:`s_j` by at most :math:`g_j^2 / (2 B_j)`.
:math:`\blacksquare`

That the cells do cover the range on given data *is a computation*, with enclosures. It
can end with no answer, and then none is given. ``Model.fit`` refuses only where it ends
with no peak at all: by Theorem 5 there is then no best answer, and no local one either.

*A Gamma on exact failures.* In the notation of Theorem 3, the best rate at a given
offset is the shape :math:`k` over the mean, and :math:`\log k - \psi(k) = D`. The slope
of the log-likelihood in the offset has the sign of :math:`k / A - (k - 1) / H`. So it is
above 0 where :math:`k < 1 / \tau`, :math:`\tau = 1 - H / A = s^2 C / (1 + s^2 C)`, and,
as :math:`l(k) = \log k - \psi(k)` falls, exactly where :math:`J > 0` for

.. math::

    J = \frac{D}{s^2} - \Lambda(\tau) \, \frac{C}{1 + s^2 C} , \qquad \Lambda(\tau) =
    \frac{l(1 / \tau)}{\tau} .

By Binet's formula :math:`\Lambda(\tau) = \tfrac12 + 2 \tau \int_0^\infty \frac{x \,
dx}{(1 + \tau^2 x^2)(e^{2 \pi x} - 1)}`. As :math:`\int_0^\infty x / (e^{2 \pi x} - 1) \,
dx = 1/24` and :math:`\int_0^\infty x^3 / (e^{2 \pi x} - 1) \, dx = 1/240`, and
:math:`(1 - u) / (1 + u)^2 \ge 1 - 3 u`, its slope is between :math:`1/12 - \tau^2 / 40`
and :math:`1/12`. That bounds :math:`J'` on cells as in Theorem 4. Next to the first age
let :math:`q = -\log v`, :math:`v` the distance to it. :math:`D` rises with :math:`q` by
:math:`v (1 / H - 1 / A) \ge f - v / A`. :math:`1 - \tau = H / A` changes by a share of
itself of at most :math:`1 + v / A`, and :math:`l(1 / \tau)` changes with :math:`\tau` by
:math:`k^2 (\psi'(k) - 1 / k) < \tfrac12 + 1 / (6 k) \le 2/3`, from :math:`\psi'(k) < 1 /
k + 1 / (2 k^2) + 1 / (6 k^3)`. So where :math:`v / A` and :math:`H / A` are at most :math:`f / 4`, as they are from there on (:math:`v / A` rises with :math:`v`, and :math:`H / A`
has the slope :math:`(H / A) (H E[w^{-2}] - 1 / A) \ge 0` in :math:`v`, as :math:`E[w^{-2}] \ge
H^{-2}`), :math:`D - l(1 / \tau)` rises with :math:`q` by :math:`f - f / 4 - \tfrac23
\cdot \tfrac54 \cdot \tfrac f4 > \tfrac f4`. It passes 0 once at most, from below, so
there is no peak there. With the cells before it, all peaks are known.

Mixtures of a one-parameter family
----------------------------------

Exponential, Rayleigh, Geometric (exact, running, found failed, intervals) and Poisson
(exact counts), without truncation. In the rate :math:`\rho` (:math:`1 / (2 \sigma^2)`
with the squared age, :math:`-\log(1 - p)`, the mean) each row's likelihood is one or two
terms :math:`c \, t^k e^{-t}`, :math:`t = \rho x`. Let :math:`f_i(\rho)` be that of row
:math:`i`. It is continuous on the closed range :math:`[0, \infty]`. At :math:`\rho = 0`
it is 1 for a running unit and a Poisson count of 0, else 0. At :math:`\rho = \infty` it
is 1 for a unit found failed (and a Geometric failure at the count 1), else 0. These two
*ends* are no members of the family. For a fit :math:`M` with the row likelihoods
:math:`M_i > 0` put

.. math::

    D_M(\rho) = \sum_i n_i \frac{f_i(\rho)}{M_i} - N .

**Theorem 12.** *Let* :math:`D_M \le s` *for every* :math:`\rho \in [0, \infty]`.

*(a) No mixture, of any number of parts, is more than* :math:`s` *above* :math:`M` *in
log-likelihood.*

*(b) Let* :math:`\epsilon = \sqrt{2 s / \min n_i} < 1`. *If at both ends*

.. math::

    D_M(\text{end}) + \frac{1}{1 - \epsilon} \sqrt{2 s \sum_i n_i f_i(\text{end})^2 /
    M_i^2} < 0 ,

*then for each number* :math:`m` *of parts, from that of* :math:`M` *on, a most likely
mixture of at most* :math:`m` *members exists; and one of exactly* :math:`m`, *as a part can be split
into two equal ones.*

*Proof.* (a) For a mixture with the row likelihoods :math:`G_i`, :math:`\log x \le x - 1`
gives :math:`\sum n_i \log(G_i / M_i) \le \sum n_i (G_i / M_i - 1)`, which is the mean of
:math:`D_M` over its parts (Lindsay 1983).

(b) Weights and the closed range are compact and the :math:`f_i` continuous, so some
mixture :math:`G` of at most :math:`m` parts, ends allowed, is the most likely of those.
It is at least as likely as :math:`M`, which is one of them. With :math:`a_i = G_i / M_i`, by (a) :math:`\sum n_i (a_i - 1) \le s`,
and :math:`\sum n_i \log a_i \ge 0`. So :math:`\sum n_i (a_i - 1 - \log a_i) \le s`, in
which no term is below 0, and one with :math:`a_i < 1` is at least :math:`n_i (1 -
a_i)^2 / 2`. So :math:`1 - a_i \le \epsilon` for each, and with :math:`F_i =
f_i(\text{end}) / M_i`

.. math::

    D_G(\text{end}) - D_M(\text{end}) = \sum n_i F_i \left( \frac{1}{a_i} - 1 \right) \le
    \frac{1}{1 - \epsilon} \sum_{a_i < 1} n_i F_i (1 - a_i) \le \frac{1}{1 - \epsilon}
    \sqrt{\sum n_i F_i^2} \, \sqrt{2 s} .

So :math:`D_G < 0` at both ends. But at a part of :math:`G` with some weight :math:`D_G =
0`: the log-likelihood is highest in the weights, so its slopes :math:`\sum n_i
f_i(\rho_j) / G_i` are equal at all of them, and their mean is :math:`N`. So no part of
:math:`G` is at an end. :math:`\blacksquare`

The condition in (b) is enough, not necessary, and which data meet it for some :math:`M` is **not proven**. There are
data without a best answer: where units still running outlast all failures by far, the
best law has a share at :math:`\rho = 0`, a limited failure population, which no mixture
reaches. The fit then says so.

*The fit in hand* is Theorem 12, with :math:`s` from a cover. In :math:`u = \log \rho` a
term :math:`c t^k e^{-t}` has the slope :math:`k - t` times itself, the second derivative
:math:`(k - t)^2 - t` times itself and one peak, at :math:`t = k`; and :math:`(k - t)^2 -
t` is least at :math:`t = k + \tfrac12`. So :math:`D''` is bounded on a cell of :math:`u`
from its ends, and :math:`D` by a parabola. Past the last cells every row's likelihood
goes one way (:math:`t \ge \max(k, 1)` for all terms, or :math:`t \le 1`), so it is at most
its value there or its limit. *This is a computation*, with enclosures. Where :math:`D` is
above 0 somewhere a further part would be a gain, and nothing is claimed of the fit with
the number of parts asked for.

**Theorem 13.** *For every* :math:`K \ge 2` *there are* :math:`K` *exact failures on which
a mixture of two Exponentials has at least* :math:`K - 1` *peaks, not counting the two
parts' names. So too for Rayleighs.*

*Proof.* Ages :math:`x_j = \Omega^j`. Fix :math:`i < K`. Write part 2's rate as :math:`p /
x_i`, with the weight :math:`w`, and part 1's as :math:`\theta / x_K`, with :math:`1 -
w`; :math:`(w, p, \theta)` stays in a closed box inside :math:`(0, 1) \times (0,
\infty)^2`. As :math:`\Omega \to \infty`: for :math:`j \le i` part 1's density over part
2's is of the order :math:`x_i / x_K`, which tends to 0. For :math:`j > i` part 2's over
part 1's is of the order :math:`\Omega^{K - i} \exp(-p \Omega^{j - i})`, which tends to 0.
So, less a constant, the log-likelihood tends uniformly on the box to

.. math::

    i \log w + (K - i) \log(1 - w) + i \log p - p + (K - i) \log \theta - \theta ,

which is highest at :math:`w = i / K`, :math:`p = i`, :math:`\theta = K - i` and lower
everywhere else. By (B) there is a local maximum near it. For different :math:`i` the
boxes are apart once :math:`\Omega` is large. Rayleighs are Exponentials in the squared
age. :math:`\blacksquare`

For Geometrics too: take the counts :math:`\lceil B x_j \rceil` and the rates over :math:`B`. As
:math:`B \to \infty` the log-likelihood, plus :math:`K \log B`, tends uniformly on the box to that of the
Exponentials, and (B) gives the same peaks. For the Poisson the most is **not known**.

**Convergence** is false for these three: a climb can stop at any of these peaks.

Mixtures of a family with a place and a scale
---------------------------------------------

Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel and GumbelLEV, with :math:`z = a +
b y` and the laws of P (:math:`a` here has the other sign).

**Theorem 14.** *With an exact failure and two parts or more the likelihood has no upper
limit.*

*Proof.* Give one part the weight :math:`\tfrac12`, a fixed :math:`z_1` for the failure at
:math:`y_1` (:math:`a = z_1 - b y_1`), and :math:`b \to \infty`; share the rest among the
others, held still. The failures at :math:`y_1` have a density of at least :math:`\tfrac12 b
\varphi(z_1) \to \infty`. Every other row has at least the chance or density that the parts
held still give it, which is above 0 as :math:`\varphi` is above 0 everywhere.
:math:`\blacksquare`

Without an exact failure the likelihood is at most 1. Whether a best answer exists is then
**not proven**.

**Theorem 15.** *For every* :math:`K \ge 3` *there are* :math:`2 K` *exact failures on
which a mixture of two such laws has at least* :math:`K` *peaks, none of them a part shrunk
onto one failure.*

*Proof.* Take :math:`K` different places :math:`c_j` and failures at :math:`c_j \mp
\delta`. Fix :math:`j`. Part 2 has the place :math:`c_j + \delta \mu`, the scale
:math:`\delta \tau` and the weight :math:`w`; part 1 any place and scale; all in a closed
box with :math:`w` inside :math:`(0, 1)` and both scales above 0. As :math:`\delta \to 0`,
at the pair :math:`j` part 2's density is of the order :math:`1 / \delta` and part 1's is
bounded; at the others part 2's tends to 0 (P.Lemma 2) and part 1's stays above a positive
number. So, plus the constant :math:`2 \log \delta`, the log-likelihood tends uniformly to
:math:`2 \log w + (2 K - 2) \log(1 - w)` plus the log-likelihood of one law on :math:`-1`
and 1 and that of one law on the other :math:`K - 1` places, two failures at each. Each
has one highest point, by P.Theorems 1 and 2, as there are two different ages (:math:`K \ge
3`). By (B) there is a local maximum for each :math:`j`, and the boxes are apart.
:math:`\blacksquare`

**Convergence** is false, by both theorems.

*The fit in hand* can only be shown to be next to a peak.

**Theorem 16.** *Let* :math:`\ell` *be the log-likelihood in the logs* :math:`e_k` *of the
weights (the first held) and the parts'* :math:`a_k, b_k`, *on exact failures, running units
and units found failed. In coordinates* :math:`x` *with* :math:`\ell''(0) = -I` *at the fit
let* :math:`g = |\ell'(0)|`, *let the third derivative along every direction of length 1 be
at most* :math:`K` *in size for* :math:`|x| \le r`, *and* :math:`g + K r^2 / 2 < r`,
:math:`K r < 1`. *Then there is exactly one point with a slope of zero in* :math:`|x| < r`,
*it is a peak, and the fit is below it by at most* :math:`g^2 / (2 (1 - K r))`.

*Proof.* On :math:`|x| = r`, :math:`x \cdot \ell'(x) \le r g - r^2 + K r^3 / 2 < 0`: the
slope points inwards. By Brouwer's theorem it is zero somewhere inside. The third derivative is a
symmetric form in three directions, and such a form is nowhere larger than along one direction
taken three times (Banach 1938). So :math:`\ell''` changes by at most :math:`K |x|` in any direction.
For :math:`|x| \le r`, :math:`\ell''(x) \le -(1 - K r) I`, so :math:`\ell` is strictly concave there: that point
is the only one, a peak, and the bound is that for a function that curves down by :math:`1 -
K r`. :math:`\blacksquare`

*The number* :math:`K`. A row adds :math:`\log \sum_k \exp h_k`, :math:`h_k = e_k + \log
f_k`, less :math:`\log \sum_k \exp e_k`. The second is of the same form with :math:`h_k = e_k`, so what
follows is worked out for each of the two and their bounds are added. Along a direction, with the parts' chances
:math:`p_k` as weights of the mean :math:`E`, its third derivative is :math:`E h''' + 3
\operatorname{cov}(h', h'') + E (h' - E h')^3`. With :math:`|h_k'| \le A_k`, :math:`|h_k''|
\le B_k`, :math:`|h_k'''| \le C_k` that is at most :math:`E C + 3 (E A B + E A \, E B) + 8 E
A^3`. For :math:`|x| \le r`, :math:`p_k` is at most :math:`e^{2 r \max A}` times that at the
fit. And :math:`h_k'`, :math:`h_k''`, :math:`h_k'''` follow from how :math:`e_k`, :math:`z`
and :math:`\log b_k` move and from the derivatives in :math:`z` of the row's log:

1. *The normal law, a censored row:* :math:`\log G`, :math:`l = \varphi / G`, :math:`\omega =
   z + l`. The mean of :math:`Y = z - Z` given :math:`Y > 0`, for a normal :math:`Z`, is
   :math:`\omega > 0`, and its variance is :math:`V = 1 - l \omega`. The second derivative of
   :math:`\log G` is :math:`-l \omega`, between :math:`-1` and 0. The third is :math:`\Theta =
   l (\omega^2 + l \omega - 1) = \omega (l \omega) - l V`. The density of :math:`Y` is
   log-concave, so its hazard rises, and the mean :math:`\mu(y)` of what is left of :math:`Y`
   past :math:`y` falls. Hence :math:`E Y^2 = 2
   \int \Pr(Y > y) \mu(y) \, dy \le 2 \omega^2`, so :math:`V \le \omega^2`, and
   :math:`|\Theta| \le \omega (l \omega) \le \omega`. As :math:`\omega' = V > 0`, that is at
   most :math:`\omega(0) = \sqrt{2 / \pi}` for :math:`z \le 0`. For :math:`z > 0`,
   :math:`\Theta = l z^2 + 3 z l^2 + l (2 l^2 - 1)` with :math:`l \le 2 \varphi(z)` and
   :math:`l \le l(0) = \sqrt{2 / \pi}`. The first is at most :math:`4 \varphi(0) / \mathrm{e} <
   0.59`, the second at most :math:`12 z \varphi^2 < 0.82`, the third below 0.22. And
   :math:`\Theta \ge -l > -0.8`. So :math:`|\Theta| < 5/3`.
2. *The logistic law:* with :math:`G \in (0, 1)` those of :math:`\log G` are :math:`-G (1 -
   G)` and :math:`-G (1 - G)(1 - 2 G)`, at most :math:`1/4` and :math:`\sqrt 3 / 18`, and
   those of a failure twice that.
3. *The smallest extreme value law:* :math:`-e^z` twice for a failure or a running unit. For
   a unit found failed, :math:`\log(1 - e^{-t})` with :math:`t = e^z` has the first derivative
   :math:`\eta = t / (e^t - 1)`. From :math:`(t / 2) \coth(t / 2) \in [1, 1 + t^2 / 12]`, :math:`s
   = t + \eta - 1` is between :math:`t / 2` and :math:`t / 2 + t^2 / 12`. The second is
   :math:`-\eta s`. As :math:`e^t - 1 \ge t + t^2 / 2 + t^3 / 6 + t^4 / 24`, it is at most
   :math:`\tfrac12` in size if :math:`6 \le 12 / t + t^2 / 2`, whose right side is least at
   :math:`t^3 = 12`, where it is above 7. The third is :math:`\eta (s (s + \eta) - t)`. As
   :math:`s + \eta = 1 - t + 2 s \ge 1`, it is at least :math:`\eta (t / 2 - t) = -t^2 / (2
   (e^t - 1)) > -0.4`. As :math:`\eta \le 2 / (2 + t)`, :math:`s (s + \eta) - t \le t (t^3 +
   t^2 - t - 2) / (t + 2)^2`, and the third is below 1 if :math:`t^4 + t^3 \le (t + 2)^2 (1 +
   t / 2 + t^2 / 6 + t^3 / 24 + t^4 / 120)`. The right side less the left is :math:`4 + 6 t +
   \tfrac{11}{3} t^2 + \tfrac13 t^3 - \tfrac{19}{30} t^4 + \tfrac{3}{40} t^5 + \tfrac{1}{120}
   t^6`, and :math:`\tfrac13 t^3 + \tfrac{3}{40} t^5 \ge 0.316 t^4`, :math:`\tfrac{11}{3} t^2 +
   \tfrac{1}{120} t^6 \ge 0.349 t^4`, more than :math:`0.634 t^4` together. The largest extreme
   value law is the mirror image.

That a mixture is better than every single law of its family is said where its log-likelihood
is above the best one's by more than :math:`10^{-6}` and more than P.Theorem 6's bound.

A cured share
-------------

A share :math:`p \in (0, 1]` of the units can fail, by a life with :math:`y = x_i' \alpha +
\sigma W` (LogNormal, Weibull, LogLogistic) for covariates :math:`x_i` that include a 1; an
Exponential is a Weibull with :math:`\sigma = 1`. For a Gamma, :math:`y - x_i' \alpha` is the
log of a Gamma variable of the shape :math:`k` and rate 1. A failure has the density
:math:`p f`, and a running unit the chance :math:`1 - p F`. No covariate is on :math:`p` or on
the shape.

**Theorem 17.** *On exact failures and running units, let the covariates* :math:`x_i` *of the
failures span all directions.*

*(a) If no* :math:`\alpha` *has* :math:`y_i = x_i' \alpha` *for every failure, there is a
highest point, with* :math:`p \in (0, 1]`. *For the Exponential there always is.*

*(b) If some* :math:`\alpha` *has it, the others have no upper limit.*

*Proof.* (a) A running unit's term is at most 0. By P.Lemma 2 a failure's is at most
:math:`\log p + \log b + c - B |b y_i - x_i' a|`, :math:`b = 1 / \sigma`, :math:`a = b
\alpha`. Put :math:`\varrho(a, b) = \sum n_i |b y_i - x_i' a|` over the failures. It is
continuous, :math:`\varrho(\lambda a, \lambda b) = \lambda \varrho(a, b)` for :math:`\lambda >
0`, and it is 0 only at :math:`(0, 0)`: for :math:`b > 0` by the assumption of (a), for
:math:`b = 0` as the :math:`x_i` span. So :math:`\varrho \ge c_0 |(a, b)|` with :math:`c_0 >
0`, the least it is at length 1 with :math:`b \ge 0`. The log-likelihood is at most :math:`R
\log p + R \log b + c' - B c_0 |(a, b)|`. It goes to minus infinity as :math:`p \to 0`, as
:math:`b \to 0` and as :math:`|(a, b)| \to \infty`. So the points at least as good as a given
one are in a closed and bounded set with :math:`p > 0` and :math:`b > 0`, on which the
log-likelihood is continuous. With :math:`b = 1` held the same holds from the span alone.

*Gamma.* With :math:`u = y - x' \alpha - \log k` the log density of :math:`y` is :math:`k
\log k - k - \log \Gamma(k) - k (e^u - 1 - u)`, and by Binet's formula :math:`\log \Gamma(k)
\ge (k - \tfrac12) \log k - k + \tfrac12 \log 2 \pi`. So it is at most :math:`\tfrac12
\log(k / 2 \pi) - k \chi(u)`, :math:`\chi(u) = e^u - 1 - u \ge 0`, which is 0 only at 0 and at
least a constant times :math:`\min(|u|, u^2)`. As :math:`\alpha` runs over all vectors, so does
:math:`\alpha` with :math:`\log k` added to its constant. The largest :math:`|u_i|` over the
failures is at least a :math:`c_1 > 0`, and goes to infinity with :math:`|\alpha|`. So the sum is
at most :math:`\tfrac R2 \log k + c - c_2 k`, which goes to minus infinity as :math:`k \to 0` and
:math:`k \to \infty`, and for :math:`k` between two positive numbers it does so as
:math:`|\alpha| \to \infty`, by :math:`k \chi`.

(b) Hold :math:`p = \tfrac12`, take that :math:`\alpha` (for the Gamma less :math:`\log k` in
its constant) and let :math:`b \to \infty` or :math:`k \to \infty`. The failures add :math:`R
\log b`, or :math:`\tfrac R2 \log k`, and a bounded term. A running unit's chance is at least
:math:`\tfrac12`. :math:`\blacksquare`

Where the :math:`x_i` of the failures do not span, as in a group in which none failed, the
theorem does not apply, and which such data have a highest point is not proven here.

**The best share can be 1**, which is then a value like any other: the end of its range.

**Theorem 18.** *Let* :math:`t` *be the highest point of the life's own likelihood (the share
held at 1), and* :math:`w_i = F_i / (1 - F_i)` *for each running unit at* :math:`t`.

*(a) If every unit failed, the best share is 1.*

*(b) If* :math:`\sum n_i w_i > R` *over the running units, the best share is below 1.*

*(c) Let the life be Exponential, Gamma or LogNormal and let the covariates only name groups,
each with a life of its own and one shape for all. If in every group* :math:`g` *the sum*
:math:`W_g` *of its* :math:`n_i w_i` *is at most the count* :math:`R_g` *of its failures, the
best share is 1, and no point is more than* :math:`\max U - U(t)` *above* :math:`(t, 1)`,
*with the concave* :math:`U` *of the proof.*

*Proof.* (a) The log-likelihood is :math:`R \log p` plus the life's. (b) Its slope in
:math:`p` at :math:`(t, 1)` is :math:`R - \sum n_i w_i < 0`, and :math:`(t, 1)` is the highest
point with :math:`p = 1`. (c) A running unit adds :math:`\log(1 - e^\nu)`, :math:`\nu = \log p
+ \log F`, which is concave in :math:`\nu` and so below its tangent at :math:`(t, 1)`, whose
slope is :math:`-w_i`. So with a constant that makes the two equal at :math:`(t, 1)`

.. math::

    \ell \le \text{const} + \left( R - \sum n_i w_i \right) \log p + U, \qquad U =
    \sum_{\text{failed}} n_i \log f_i - \sum_{\text{running}} n_i w_i \log F_i .

The first bracket is at least 0 and :math:`\log p \le 0`. In the law's natural parameters
:math:`\log f = \text{stat}(x) \cdot \lambda - \mathcal A(\lambda) + c(x)` and :math:`\log F(x) =
\log \int_{u \le x} e^{\text{stat}(u) \cdot \lambda + c(u)} du - \mathcal A(\lambda)`, where both
:math:`\mathcal A` and the log of the integral are convex (Hölder). So group :math:`g` gives
:math:`U` a linear term, :math:`-(R_g - W_g) \mathcal A(\lambda_g)` and :math:`-n_i w_i` times
convex functions: :math:`U` is concave. The natural parameters of the groups (one shape for all)
fill a convex set. :math:`\blacksquare`

For a Weibull or LogLogistic, and where some :math:`W_g > R_g`, a best share of 1 is **not proven**
here. The fit then says ``"not proven"``, but for a Weibull with one life for all units, for which the
argument is in the code (``regression/distributional/_one_shape.py``) and not on this page.

**How many peaks:** not known. (With a covariate on the share alone an Exponential can have two:
``test_the_higher_of_two_peaks_is_found``.) **Convergence:** not proven.

*The fit in hand.* At a share of 1, Theorem 18 (c), with :math:`\max U` from P.Theorem 5, or (a)
with P.Theorem 5 for the life. Without any covariates, the bound for a distribution with a limited
share, whose proof is not on this page. With covariates in both, a numeric covariate, or a
LogLogistic, nothing is proven.

Which likelihood, and which edges
---------------------------------

Each theorem is about the likelihood that its section writes down, with every parameter free but for
those it names. A claim is made of a fit only where the fit has that likelihood:

- *A family* is known by its class: a user's own law under the same name is another one.
- *Offsets* (Theorems 2 to 11): no parameter held, no limited share, no zeros, no truncation but as
  Theorem 2 says. A hazard ratio is allowed as in Theorem 1 for a Weibull, and for a LogNormal and
  LogLogistic from 1 on without units found failed, where a failure is one failure and :math:`r - 1`
  running units; not for the others.
- *Mixtures* (Theorems 12 to 16): no truncation, every part free.
- *A cured share* (Theorems 17 and 18): the share free and without covariates, no penalty, every
  coefficient of the life free or held at 0, and none of its parameters held.
- Counts and weights are the :math:`n_i`, whole or not.

A best answer is said to exist only against the height of each edge as a formula: the Normal's
likelihood at :math:`\gamma \to -\infty` in Theorem 3, minus infinity in Theorems 2 and 17, and in
Theorem 12 a bound at both ends of the range. None of them is the best that a search found.

Rounding
--------

Theorems 2a, 4, 8 to 12 and the slope and height of a Gamma or InverseGaussian use numbers that
are worked out by a computer. Each is enclosed: every step gives a range that holds the exact
result, from the ages and counts as they are stored in double precision. For :math:`+, -, \times,
/` the two neighbours of the rounded result are taken, and for a sum of :math:`n` terms :math:`(n +
8)` units of the last place of the sum of their sizes. *What is assumed, and not proven,* is that
numpy's ``exp``, ``expm1``, ``log`` and ``log1p`` are within 8 units in the last place; they are
compared with stored exact values on each machine first, and where one is off nothing is called
proven. The normal law, the gamma function and its derivatives are series with a bound on what is
left out (``surpyval.utils.enclosures``). A distance from the first age is written as a sum of terms
above 0, :math:`1 + s d = (1 - s) + s (1 + d)`, so that ages next to one another lose no digits;
where ranges grow too wide for a sign, no sign is claimed.

A point like :math:`t_0`, :math:`S` or :math:`T` in Theorem 8 needs no such care: the theorem holds
for whatever numbers they are.

**Not proven:** Theorem 16, and the uses of P.Theorem 5 in Theorem 2 and in Theorem 18, allow for
rounding by 64 units in the last place of the sizes of the terms. That is an allowance and not a
bound.

What is not proven here
-----------------------

- Whether a mixture of a one-parameter family has a best answer, where Theorem 12 (b) does not
  show it; and a mixture without exact failures of the other families.
- An InverseGaussian with exactly a third of the failures at the first age; a Rayleigh with
  truncation, intervals or units found failed; a Gamma or InverseGaussian with an offset and
  censored rows; intervals and truncation with an offset for the other three; a mixture with
  truncation, and intervals in Theorem 16.
- The most peaks that a Gamma or InverseGaussian with an offset can have, a mixture of Poissons, and
  a model with a cured share.
- That the number of peaks on given data is finite, for a mixture, a cured share, and an offset that
  passes the age of a running unit.
- A cured share with covariates on it as well as on the life, or with a covariate that is a number;
  a best share of 1 for a Weibull or LogLogistic; and zero inflation of a Gamma.
