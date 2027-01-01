:orphan:

Proofs: Offsets, a Known Hazard Ratio, Mixtures and a Cured Share
=================================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 8a, 11a, 11b, 11c, 11d, 11e, 11f, 11g and
11h. In Lean with limits: Theorem 1 (for ``Weibull``, left out: (b)); Theorem 2a (for
``Exponential``); Theorem 5 (for ``Weibull``); Theorem 8 (for ``Weibull``); Theorem 9
(for ``Weibull``); Theorem 9a (for ``Weibull``); Theorem 9b (for ``Weibull``); Theorem
10 (for ``Weibull``); Theorem 10a (for ``Weibull``); Theorem 10b (for ``Weibull``);
Theorem 11 (for ``Weibull``). Everything else is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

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
   * - Weibull, LogNormal, LogLogistic, Gamma with an offset, the first failure at a known age
     - never (Theorem 5)
     - no limit (6 to 7a); a Gamma: not known
     - the highest peak, or that there is none
   * - Weibull with an offset, a shape of 1 or more
     - a finite upper limit: the highest of the peaks, the best Exponential with an offset
       and the best Gumbel (Theorem 11a)
     - all found, one by one (8 to 11b)
     - proven, where the highest peak is above the other two
   * - Weibull with an offset, a shape of 1 or more, in windows (``tr``, or ``tl`` beside ranges)
     - a finite upper limit wherever the cells close: the best of them, or a named limit
       (Theorem 11h); for some data none (Theorem 11c)
     - not counted
     - proven (Theorem 11h), or said not to be settled
   * - Weibull with an offset, a unit known to have failed before any failure at a known age, as on
       inspection data
     - where Theorem 10b holds, exactly when a peak is as high as the best Gumbel or higher
       (Theorem 11b)
     - all found, one by one (8 to 11b)
     - proven, over every shape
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
finitely many rows. In windows, a unit whose range is its whole window says nothing
and is left out. But the offset has to be before the end of that window, or the unit
could not have been seen: the first known age that the offset is kept before is that
of every unit, and this one counts.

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

*(c) An Exponential on exact failures, running units and ranges that end after* :math:`x_1`, *without
windows, has a highest point exactly where some unit was seen beyond* :math:`x_1` *(as an exact failure,
running, or running at the start of its range), and its log-likelihood is concave in the* :math:`(m, b)`
*of the proof.*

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
likelihood is higher at :math:`x_1`.

(c) A range from :math:`p` to :math:`q` adds :math:`\log \int_{z(p)}^{z(q)} f`, with :math:`f(t) = e^{-t}`
for :math:`t \ge 0` and 0 below. As :math:`f` is log-concave this is concave in :math:`(z(p), z(q))`
(Prekopa), which is linear in :math:`(m, b)`; for a unit found failed :math:`p = -\infty` and it is so in
:math:`z(q)`. The other terms are those of (a). The chance of a range is above 0 up to :math:`\gamma = x_1`, as
:math:`q > x_1`, so the sum is continuous on :math:`b > 0`, :math:`m \le b x_1`. A range adds at most 0, and
at most :math:`-z(p)` where :math:`z(p) \ge 0`. So the bounds in (a) hold, with the unit seen beyond
:math:`x_1` by :math:`D`, and there is a highest point as there. (Without such a unit there is none: with
:math:`\gamma = x_1` and :math:`b \to \infty` the failures add :math:`R \log b`, and the chance of every range tends
to 1.) :math:`\blacksquare`

An example of (b), where every unit entered late: an Exponential on failures at 5, 7, 9, 14 and 20 that entered at 1, 2, 3, 2
and 1 has the log-likelihood -16.0960 at the rate 0.1087 and every offset up to 1, those before 1
local maxima, and -13.9588 at the best rate and the offset 5. A climb that starts at such an offset has no slope in it to follow. What is
known of a climb for the family without an offset is so for one with the offset put at :math:`x_1`.

*Convergence* in (a): the sum is concave, but not smooth where the offset passes
the age of a running unit, and its highest point can be at such a kink or on the
edge :math:`\gamma = x_1`. P.Theorem 4 is about smooth functions, and does not
cover it: **not proven**.

*The fit in hand* in (a) and (c). Inside the set, P.Theorem 6. On the edge or a kink:

**Theorem 2a.** *Let* :math:`k \le x_1` *be the offset, let* :math:`b_1 < b^* <
b_2`, *and let* :math:`E_j` *be the slope of the log-likelihood* :math:`\ell` *at*
:math:`(b_j, \gamma = k)` *along* :math:`b` *with the offset held. Let*
:math:`M_j^-` *and* :math:`M_j^+` *be its slopes in* :math:`m` *there towards an
earlier and a later offset. If* :math:`E_1 > 0 > E_2`, :math:`M_j^- > 0` *and*
:math:`M_j^+ < 0` *(or* :math:`k = x_1` *), then for every* :math:`(m, b)`

.. math::

    \ell(m, b) \le \ell(k b^*, b^*) + \tfrac32 (E_1 - E_2)
    \max(b^* - b_1, b_2 - b^*) .

*Proof.* All that is used is that :math:`\ell` is concave, and has the slope :math:`E_j` both ways along
:math:`b` with the offset held, so that its one-sided derivative at :math:`(b_j, k)` is linear on each side. Take the
coordinates :math:`b` and :math:`u = m - b k`. On the side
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

**Theorem 5.** *Let there be an exact failure, and let every unit found failed by an age, and every
interval, end at* :math:`x_1` *or after. Then the likelihood of a Weibull, LogNormal, LogLogistic or Gamma
with an offset has no upper limit. That is so with truncation too, where a unit still running, or found
failed, inside a window is the interval up to the window's end, or from its start.*

*Proof.* Let the offset be :math:`x_1 - v`, :math:`v \to 0`, and :math:`n_1` the
count of the failures at :math:`x_1`.

*Weibull, LogLogistic, Gamma.* Hold the scale and a shape :math:`\beta < 1`. Near 0
the density is a positive constant times :math:`w^{\beta - 1}`, so the failures at
:math:`x_1` add :math:`n_1 (1 - \beta) \log(1 / v)` and a bounded term. The :math:`m` ranges that end at
:math:`x_1`, whose start the offset comes past, have a chance of a constant times :math:`v^\beta`, and add :math:`- m \beta \log(1 / v)`: together
that is above 0 for :math:`\beta < n_1 / (n_1 + m)`. Every other
row's chance or density tends to a finite number above 0: a later failure's density
at a positive age, a running unit's survival, and the chance of a range that ends
after :math:`x_1`. So the sum goes to infinity.

*LogNormal.* Put :math:`q = \log(1 / v)`, :math:`\mu = 0` and :math:`\sigma = q`. A
failure at :math:`x_1` adds :math:`-\log q + q - \tfrac12` and a constant. A later
one, at the age :math:`d` from :math:`x_1`, has :math:`\log(d + v) / q \to 0` and
adds :math:`-\log q` and a bounded term. A running unit's :math:`z = \log(w) / q`
tends to 0 and its chance to a half or more (it is 1 for one behind the offset), and
so does that of a unit found failed by an age (by :math:`x_1` itself it is that of :math:`z < -1`). An interval's chance is at least a
constant over :math:`q`. So the sum is at least :math:`n_1 q - N \log q` less a
constant, which goes to infinity.

*With windows* each row's likelihood is divided by the chance of its window, which is above 0, as the row's own
is, and at most 1. So the log-likelihood is at least that of the same rows without their windows.
:math:`\blacksquare`

So no best answer exists on any such data. What a fit can be is at a peak, and what
can be proven of the data is how many there are. Where a unit is known to have failed
before :math:`x_1`, the theorem does not apply: for a Weibull see Theorem 10b, and for the others
nothing is claimed.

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

(:math:`W \le 1` holds in both charts, as such a unit has :math:`d < 0`.) So Theorem 8 can be used on a
cell with such units. Let :math:`M = M^0 + E`, where :math:`E` is what they add, let :math:`m, k, f` be those of
:math:`M^0`, and let :math:`|E_e| \le \varepsilon` for :math:`|e| \le r` at every offset of the cell. If
:math:`(f + k h + \varepsilon) / m < r`, then on :math:`|e| = r` it is :math:`e \cdot M_e \le r (f + k h +
\varepsilon - m r) < 0`, so the highest point on the ball is inside it, and stationary; and there :math:`0 = e^*
\cdot M_e(e^*, s) \le |e^*| (f + k h + \varepsilon) - m |e^*|^2`, so it is within :math:`(f + k h +
\varepsilon) / m`. It is the best :math:`t`, as :math:`L` is concave in :math:`t`. Nothing is asked of the
curvature of :math:`E`. And :math:`P'(s) = M_s(e^*, s)` is :math:`M^0_s(0, s_0)` but for at most :math:`k |e^*| + h \max(|B_1|, |B_2|)`,
with the :math:`B` of :math:`M^0`, and the bound on :math:`E_s`. On a cell with one, :math:`L` is not smooth where it is passed.
There only a sign of :math:`P'` is claimed, never one of :math:`P''`: it holds at every offset but
the passing itself, where :math:`P` is continuous, so :math:`P` still rises or falls all over the
cell.

**Theorem 10.** (The corner.) *Let* :math:`n_1` *be the count of the failures at*
:math:`x_1`, *to which units found failed by* :math:`x_1` *do not count, and* :math:`A \ge 0` *at least the slope in* :math:`e`, *for* :math:`0 < e
\le e_1 < 1/3`, *of the profile without the terms named in the proof. If* :math:`e_1 R -
n_1 + e_1^2 A < 0`, *and the offset at* :math:`e_1` *is past every earlier age, the likelihood rises all the way
from there to the first failure.*

*Proof.* The chart's :math:`b` is that of the family times :math:`1 / e`. So
:math:`\log b` of each failure gives :math:`R \log e` beside the chart's own, and
:math:`-\log w` gives :math:`n_1 / e` for the first failures and :math:`-\log(d + v)` for
a later one, whose slope in :math:`e` is :math:`-v / (e^2 (d + v)) \le 0`. So the slope
of the profile in :math:`e` is at most :math:`(e^2 A + e R - n_1) / e^2`, whose top is
below 0 for every :math:`e \le e_1` if it is for :math:`e_1`. And :math:`e` falls to 0 as
the offset comes to the first failure. :math:`\blacksquare`

:math:`A` is Theorem 8's bound on one cell :math:`[0, e_1]`. There :math:`y = -1` for the
first failures and all that is known of :math:`x_1`. For a later age :math:`y` is convex in :math:`e`, so highest at an end, and it is at
least :math:`\min(0, e_1 \log d)`, as :math:`d + v \ge d`; :math:`y' = \log w + v / (e w)` and :math:`0 \le y'' \le
v / (e^3 w)`, bounds that rise with :math:`e` while :math:`1 / e > 3 / (1 - v / w)`,
which :math:`1 / e \ge 4` and :math:`v / w \le 10^{-3}` make sure of.

**Theorem 11.** *If the cells of the far and near charts each have a sign of*
:math:`P'` *all over, or a sign of* :math:`P''` *all over and signs of* :math:`P'` *at
both ends, if these signs agree wherever two cells meet, and if Theorem 10 holds from the last, then every peak of the likelihood is
known: one on each cell of the second kind on which* :math:`P'` *goes from above 0 to
below, and no other. A fit is below the highest peak by at most*

.. math::

    \max_j \left( L_j + \frac{g_j^2}{2 B_j} + \frac{f_j^2}{2 m_j} \right) - \ell(\text{fit}),

*for a point* :math:`(t_j, s_j)` *on the cell of each peak* :math:`j`, *its
log-likelihood* :math:`L_j`, *the slope* :math:`g_j` *of the profile at* :math:`s_j` *and
the least* :math:`B_j` *that* :math:`-P''` *is on the cell.*

*Proof.* On a cell of the second kind :math:`P'` is monotone. Where two cells meet :math:`P` is
continuous and :math:`P'` has one sign on both sides, so there is no peak there. (Without that there could be:
where an age is passed just there :math:`P'` can jump. A sign at an offset at which an age is passed is one of
the slopes on both sides.) The rest is Theorem 8:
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

Intervals and late entry
~~~~~~~~~~~~~~~~~~~~~~~~

*For a Weibull* the cover also takes three more kinds of data: units found failed between two ages :math:`p
< q` beside those above; units found failed by an age, or between two, before the first failure at a known
one, or with no failure at a known age at all, as on *inspection data*; and exact failures and running units
of which some entered late, at an age :math:`l` below their last (these without ranges). Here :math:`x_1` is
the *first known failure*: the first age at which a unit is known to have failed, or by which one is. The
far and near charts are as before. What is new is which :math:`(a, b)` is the best, what a row is when the
offset passes :math:`p` or :math:`l`, that there can be a peak just there, and what is known next to
:math:`x_1`.

*Intervals.* The term of a range is concave in :math:`(a, b)` (P.Lemma 1), so Theorem 8 holds as it stands.
Let :math:`z = a + b y(q)`, :math:`x = a + b y(p)` and :math:`w = z - x`, and

.. math::

    u = e^x , \quad D = e^z - e^x = e^z (1 - e^{-w}), \quad k = \frac{1}{e^w - 1} = \frac uD, \quad p_D = \frac{D}{e^D - 1}, \quad P_D =
    p_D + D ,

so that :math:`u` and :math:`u + D` are the cumulative hazards at the two ages. The term is :math:`-u +
\log(1 - e^{-D})`. With :math:`d \log D = dz + k \, dw`, :math:`dk = -k (1 + k) dw` and :math:`D \, p_D' =
-p_D (P_D - 1)` its first derivative in a direction and minus its second are

.. math::

    -u \, dx + p_D (dz + k \, dw) , \qquad u \, dx^2 + p_D (P_D - 1) (dz + k \, dw)^2 + k (1 + k) p_D \, dw^2 .

The second is a sum of squares, as :math:`P_D \ge 1`: nothing cancels in it, and the term is concave. With
:math:`z` and :math:`w` as the coordinates it is :math:`-\partial_{zz} = u + p_D (P_D - 1)`,
:math:`-\partial_{zw} = - k P_D (1 - p_D)` and :math:`-\partial_{ww} = k P_D (1 + k p_D)`. Here :math:`p_D`
falls from 1 to 0 as :math:`D` rises, :math:`P_D` rises from 1, and :math:`k` falls with :math:`w`. And
:math:`y(q) - y(p)` is worked out as one number: :math:`\log(1 + (q - p) / (p - \gamma))` in the near chart,
and :math:`q - p` times the mean of :math:`1 / (1 + s d)` between the ages in the far one.

**Theorem 8a.** (Late entry.) *On exact failures and running units, some of which entered late, let*
:math:`N(t)` *be the count of the units watched at the age* :math:`t`, *so that* :math:`N \ge 0`. *At an
offset* :math:`\gamma < x_1` *the log-likelihood of a Weibull has one stationary point* :math:`(a, \beta)`,
:math:`\beta > 0`, *at most. If there is one it is the highest point there. If*

.. math::

    G(\gamma) = \frac1R \sum_F n_i \log(x_i - \gamma) - \frac{\int_\gamma^\infty N(t) \log(t - \gamma) \, dt}{\int_\gamma^\infty
    N(t) \, dt}

*is below 0, that point has* :math:`\beta < 1`, *and if it is above 0 it has* :math:`\beta > 1`.

*Proof.* The cumulative hazard taken over all the rows is :math:`e^a A(\beta)`, with

.. math::

    A(\beta) = \sum n_i \left( (x_i - \gamma)_+^\beta - (l_i - \gamma)_+^\beta \right) = \beta \int_\gamma^\infty N(t) (t -
    \gamma)^{\beta - 1} dt > 0 ,

as the first failure was watched up to :math:`x_1 > \gamma`. The log-likelihood is :math:`R (a + \log \beta)
+ (\beta - 1) \sum_F n_i \log(x_i - \gamma) - e^a A(\beta)`. For each :math:`\beta` it has one best :math:`a
= \log(R / A)`, the only one where its slope in :math:`a` is 0, and there it is

.. math::

    Q(\beta) = (\beta - 1) \sum_F n_i \log(x_i - \gamma) - R \log \int_\gamma^\infty N(t) (t - \gamma)^{\beta - 1} dt + R \log R - R .

The integral is finite for :math:`\beta > 0`, and its log is strictly convex in :math:`\beta`: its second
derivative is the variance of :math:`\log(t - \gamma)` under the density proportional to :math:`N(t) (t -
\gamma)^{\beta - 1}`, which is above 0. So :math:`Q` is strictly concave and has one stationary point at
most, its highest. The stationary points of the log-likelihood are those of :math:`Q`, each with its
:math:`a`. And :math:`Q'(1) = R \, G(\gamma)`: as :math:`Q'` falls, it is above 0 where the point is beyond
1, and below 0 where it is before. :math:`\blacksquare`

So in Theorem 8 "the highest of all :math:`t`, and the only one" holds of these rows too, though :math:`L`
is not concave in :math:`t` everywhere: the point inside the ball is stationary, and Theorem 8a says that
there is no other. Its proof uses the concavity on the ball alone for the rest. (So does what is said below
Theorem 9 of an age that is passed.) An entry is a running unit
with the count :math:`-n_i`, which takes from the sum for :math:`m`.

No peak has the shape 1 itself, so those with a shape of 1 or more are those above it. For let there be one at
:math:`\gamma_0`. The best Exponential with the offset :math:`\gamma` has the height :math:`R (\log(R / \int_\gamma N)
- 1)`, which does not fall as :math:`\gamma` rises, and :math:`P` is at least that and at :math:`\gamma_0`
equal to it. So as :math:`P` is no higher just beyond :math:`\gamma_0` they are equal on a stretch, on which
:math:`N = 0` and :math:`G = 0`. But :math:`G` is analytic there in :math:`\gamma`, and so 0 in the
half-plane above the real line too; and near :math:`x_1` its first sum has no limit, while the integral has.

The integrals are sums over the ages: with :math:`\delta = 1` for the age at which a unit was last seen and
:math:`-1` for that at which it entered, or for the offset where it was there from the start or entered
before it,

.. math::

    \int N(t) \, y(t) \, dt = \sum \delta \, n \, \Psi , \qquad \Psi_{\text{near}} = w (\log w - 1) , \qquad \Psi_{\text{far}} = \int_0^d \frac{\log(1 + s
    x)}{s} dx = \frac{(1 + s d) \log(1 + s d) - s d}{s^2} ,

at the ages, each no earlier than the offset, where :math:`\Psi_{\text{near}} = 0` and
:math:`\Psi_{\text{far}} = 1 / s^2`. (:math:`y` in the far chart is :math:`\log(t - \gamma)` times :math:`1
/ s` and a constant, which :math:`G` does not see but for the factor.) On a cell each :math:`\Psi` is
monotone in the chart's coordinate, but for :math:`w (\log w - 1)`, which is least at :math:`w = 1`, and for
an age that the offset passes on it: that has its highest :math:`\Psi_{\text{far}}`, :math:`d^2`, at the
passing. At :math:`s = 0`, :math:`y = d`, and :math:`G < 0` says that the best :math:`b` of the Gumbels is
below 0.

**Theorem 9a.** (An age of entry, or the start of an interval, that the offset passes.) *An entry's term is
minus that of a running unit there: the bounds of Theorem 9 hold of it, and it only falls as the offset
comes in. For an interval, once the offset is past* :math:`p` *the unit is one found failed by* :math:`q`.
*Before that its term is that of such a unit and* :math:`E = \log\bigl(1 - (1 - e^{-u}) / (1 - e^{-u -
D})\bigr)`, *whose slope in* :math:`z(p)`, *with* :math:`z(q)` *held, is* :math:`-k_D u`, :math:`k_D = 1 /
(1 - e^{-D})`, *and in* :math:`z(q)`, *with* :math:`z(p)` *held, between 0 and* :math:`k_D u`. :math:`E \to
0` *as the offset comes to* :math:`p`.

*Proof.* The entry's term is :math:`+ H(l)`. For the interval, :math:`e^{-u} - e^{-u - D}` over :math:`1 -
e^{-u - D}` is :math:`1 - (1 - e^{-u}) / (1 - e^{-u - D})`. The slope of :math:`\log(e^{-u} - e^{-v})`,
:math:`v = u + D`, in :math:`\log u` is :math:`-u e^{-u} / (e^{-u} - e^{-v}) = -k_D u`, and the other term
has none. In :math:`\log v` it is :math:`v / (e^D - 1)`, less :math:`v / (e^v - 1)` of the other term:

.. math::

    \frac{v}{e^D - 1} - \frac{v}{e^v - 1} = \frac{v e^D (e^u - 1)}{(e^D - 1)(e^v - 1)} = k_D (e^u - 1) \frac{v}{e^v - 1} \le k_D u ,

as :math:`x / (e^x - 1)` falls and :math:`v \ge u`. And :math:`u \to 0` at the passing while :math:`D` tends
to the hazard up to :math:`q`, which is above 0. :math:`\blacksquare`

So with :math:`u` in the place of Theorem 9's :math:`H(z)` its bounds give the errors that the passing adds,
times :math:`k_D` at the least :math:`D` on the cell: to the slopes in :math:`(a, b)`, for the two ages
together, at most :math:`k_D u` in :math:`a` and :math:`k_D u (|y(p)| + |y(q)|)` in :math:`b`; and to the
slope in the chart's coordinate, by :math:`z(p)` upwards alone, as the offset comes in, and by :math:`z(q)`
either way. As for a running unit only a sign of :math:`P'` is claimed on such a cell, at every offset but
the passing.

**Theorem 9b.** (A peak at an age that the offset passes.) *On data without late entry let the offset pass
one age* :math:`p < x_1` *on a cell of a chart, inside it, at which units were last seen running or
intervals start. Let* :math:`L_0` *be the log-likelihood of the rows as they are beyond* :math:`p`, *without
those units and with those intervals as units found failed, and let its profile* :math:`P_0` *fall all over
the cell. (a) If before* :math:`p` *and at it every best shape is below 1, and* :math:`\partial_s^2 L > 0` *at the
best* :math:`(a, b)`, *then* :math:`P` *has on the cell exactly one peak, at* :math:`p`, *and one valley
before it if* :math:`P' < 0` *at the start of the cell, else none. (b) If before* :math:`p` *and at it every
best shape is above 1, and* :math:`P'' < 0` *before it*, *then* :math:`P` *has on the cell one peak, before* :math:`p`, *if*
:math:`P' > 0` *at its start, and else none.*

*Proof.* From :math:`p` on :math:`P = P_0` falls, and :math:`P` and the best :math:`(a, b)` are continuous at
:math:`p`. So close to it the best shapes stay away from 1. Before it let
:math:`w` be the time to :math:`p`, and :math:`X = L - L_0`. A running unit's part of :math:`X` is
:math:`-u`, :math:`u = e^a w^\beta`, whose slope in the offset is :math:`\beta e^a w^{\beta - 1}`; an
interval's is :math:`E` of Theorem 9a, with that times :math:`k_D \ge 1` and a part that tends to 0 with
:math:`u`. (a) :math:`P'' = \partial_s^2 L + c^T M^{-1} c \ge \partial_s^2 L > 0`, with :math:`M` minus the
second derivative in :math:`(a, b)`, which is positive definite, and :math:`c` the mixed one. So :math:`P'`
rises up to :math:`p`. As :math:`w \to 0` it tends to :math:`\infty`, as :math:`\beta < 1`. So :math:`P`
rises just before :math:`p`, and before that :math:`P'` has passed 0 once if it is below 0 at the start,
else not at all. (b) :math:`P'` falls up to :math:`p`, where it tends to :math:`P_0' < 0`, as
:math:`w^{\beta - 1} \to 0`. So it passes 0 once if it is above 0 at the start, else not at all.
:math:`\blacksquare`

*The bounds for it.* Let :math:`y(p) = c \log w` as in Theorem 9, with :math:`\beta = b c`, a prime for the
slope in the chart's coordinate, and let :math:`w \le W < 0.3` on the cell. With :math:`(a, b)` held

.. math::

    -\partial_s^2 u = u \beta \frac{w'^2}{w^2} (1 - \beta - \rho) , \qquad |\rho| \le \rho_1 + \beta \rho_2 ,

where in the near chart :math:`\rho_1 = W / v` and :math:`\rho_2 = 0`, as :math:`w' = -v` and :math:`w'' =
v`; and in the far one, where :math:`w = 1 + s d`, :math:`c = 1 / s` and so :math:`s d = -(1 - w)`, with
:math:`g = 1 / (1 - W)` and :math:`\lambda = g W |\log W|`, :math:`\rho_1 = 2 g W + 2 g W \lambda` and
:math:`\rho_2 = 2 \lambda + \lambda^2`. (:math:`w |\log w|` rises up to :math:`w = 1 / \mathrm e`.) And
:math:`|b y(p)'| \le \beta (|w'| / w) (1 + \lambda)`, :math:`\lambda = 0` in the near chart.

For an interval let :math:`E_x` be the slope of :math:`E` in :math:`x = \log u` and :math:`E_z` that in
:math:`z = \log(u + D)`, each with the other held. With :math:`V = u + D`, :math:`j = 1 / (e^D - 1)` and so
:math:`k_D = 1 + j`, Theorem 9a gives :math:`E_x = -k_D u` and :math:`0 \le E_z \le k_D u`. Once more,

.. math::

    E_{xx} = -k_D u (1 + j u) , \quad E_{xz} = k_D u \, j V , \quad |E_{zz}| \le u \, j (1 + j) V \bigl(1 + V (1 + 2 j)\bigr) ,

where the last is as :math:`E_{zz}` is the difference between :math:`D` and :math:`V` of :math:`V / (e^D -
1) - V^2 e^D / (e^D - 1)^2` with the factor :math:`V` held, whose slope in :math:`D` is :math:`-j (1 + j) V
+ V^2 j (1 + j)(1 + 2 j)`, and :math:`j` falls with :math:`D`. The second derivative of :math:`E` along the
chart is :math:`E_{xx} x'^2 + 2 E_{xz} x' z' + E_{zz} z'^2 + E_x x'' + E_z z''`. So over :math:`k_D u \beta
w'^2 / w^2` it is :math:`1 - \beta (1 + j u) - \rho`, with :math:`|\rho| \le \rho_1 + (1 + j u) \beta
\rho_2` and beside it at most

.. math::

    2 j V |z'| \frac{W}{|w'|} (1 + \lambda) + \frac{W^2}{\beta w'^2} \Bigl( |z''| + j (1 + j) V \bigl(1 + V (1 + 2 j)\bigr) z'^2 \Bigr) .

As :math:`u / w^2 = e^a w^{\beta - 2}` is least at :math:`w = W` for :math:`\beta < 2`, that bounds
:math:`\partial_s^2 X` from below in (a), where the bracket is above 0, and from above in (b), where it is
below 0. With :math:`\partial_s^2 L_0` over the cell this is (a). For (b) :math:`c^T M^{-1} c` has to be
bounded too (with :math:`c`, like :math:`\partial_s^2 L`, at a held :math:`(a, b)`, not along the line of
Theorem 8). The mixed derivatives of :math:`X` have the same factors, with :math:`w^{\beta - 1}` and
:math:`w^{\beta - 1} |\log w|` for which Theorem 9 has the bounds, :math:`p = \beta - 1`. And :math:`M` is
at least that of :math:`L_0` less :math:`u (1 + k_D) (da + y(q) \, db)^2` for each such interval: the least
over :math:`dw` of an interval's form is :math:`dz^2` times :math:`u + p_D (P_D - 1) - k P_D (1 - p_D)^2 /
(1 + k p_D)`, at least :math:`p_D (P_D - 1) - k_D u`, as :math:`k P_D = k_D u`; and :math:`p_D (P_D - 1)`
changes by at most :math:`u` between :math:`D` and :math:`V`. (It is :math:`S - p_D` with :math:`S = (h /
\sinh h)^2`, :math:`h = D / 2`. :math:`S` falls with :math:`D` by at most :math:`(h / \sinh h)(h \cosh h -
\sinh h) / \sinh^2 h \le h / (\cosh h + 1) \le 1/2`, as :math:`h \cosh h - \sinh h = \int_0^h r \sinh r \,
dr \le h (\cosh h - 1)`; and :math:`p_D` falls by at most :math:`1/2`.)

**Theorem 10a.** (Next to an exact first failure.) *(a) On the rows of Theorem 5 without windows let the
profile of a Weibull have* :math:`\beta^* \le \bar\beta < 1` *at every offset within* :math:`V` *of*
:math:`x_1`. *Let* :math:`m` *be the count of the ranges that end at* :math:`x_1`. *If*

.. math::

    n_1 (1 - \bar\beta) - m \bar\beta > V \bar\beta \sum \frac{n_i}{q_i - x_1} ,

*the sum over the units found failed by a later* :math:`q_i` *and the intervals up to such a* :math:`q_i`
*that start before* :math:`x_1`, *the likelihood rises all the way from there to the first failure. (b)*
:math:`\beta^* < \bar\beta` *at each of these offsets if there are numbers* :math:`a_1 < a_2` *such that, at
the shape* :math:`\bar\beta` *and each of these offsets, the slope of the log-likelihood in* :math:`a` *is
above 0 at* :math:`a_1` *and below 0 at* :math:`a_2`, *and its slope in* :math:`\beta` *is below 0 for
every* :math:`a` *between them. (c) With late entry, where* :math:`G < 0` *at every offset within* :math:`V`
*of* :math:`x_1`, *there is no peak with a shape of 1 or more there.*

*Proof.* (a) Hold the best :math:`(a, \beta)` and let the time :math:`v` from the offset to :math:`x_1`
grow. For a shape :math:`\beta < 1` the density :math:`f` falls with the age. So a later exact failure gets
less likely. A running unit's :math:`-H` falls, or is 0. A range whose start the offset has not reached gets
less likely, as its chance is the integral of :math:`f` over a stretch that moves away from the origin. A
range whose start the offset is past is a unit found failed by :math:`q`: it adds :math:`\log(1 - e^{-H})`,
:math:`H = e^a (q - \gamma)^\beta`, with the slope :math:`p_H \beta / (q - \gamma)`, at most :math:`\beta /
v` for :math:`q = x_1` and :math:`\beta / (q - x_1)` for a later one. (The two agree at the passing.) The
first failures add :math:`n_1 ((\beta - 1) \log v - e^a v^\beta)` and a constant, whose slope is at most
:math:`-n_1 (1 - \beta) / v`. So the slope of :math:`P` in :math:`v` is at most :math:`(-n_1 (1 - \beta^*) +
m \beta^*) / v + \beta^* \sum n_i / (q_i - x_1)`, which with :math:`\beta^* \le \bar\beta` and :math:`v \le
V` is below 0. (b) For the shape :math:`\bar\beta` the log-likelihood is concave in :math:`a`, so its best
:math:`a` is between the two. There its slope in :math:`\beta` is that of the highest value over :math:`a`,
which is concave in :math:`\beta`, as the log-likelihood is in :math:`(a, \beta)`. So the best shape is
lower. (c) Theorem 8a. :math:`\blacksquare`

In (b) the slopes are bounded over all the offsets at once, from the ages' times to the offset, which are
between :math:`d_i` and :math:`d_i + V`; the log of the first failures' is at most :math:`\log V`. That is
what makes the slope in :math:`\beta` fall below 0 as :math:`V` gets smaller.

**Theorem 10b.** (Next to a first failure known by an age alone.) *Let no unit be known to have failed at*
:math:`x_1` *exactly or before it, and* :math:`n_0 > 0` *by it; let no unit have entered late; and let there
be an exact failure or an interval that starts after* :math:`x_1`. *Let the offset be* :math:`v = e^{-q}`
*before* :math:`x_1`, *past every age before it, for every* :math:`q \ge Q \ge 1`, *and the best shape at
most* :math:`\bar\beta < 1` *there (Theorem 10a (b)). With the numbers below the likelihood falls all the
way from* :math:`Q` *to* :math:`x_1`, *to* :math:`-\infty`, *if*

.. math::

    C = K - \bar\beta \Lambda - Q e^{-Q} J > 0 .

*Proof.* Let :math:`(a, \beta)` be the best at such an offset, :math:`w_i` the time to an age, :math:`y_i =
\log w_i` and :math:`H_i = e^a w_i^\beta`. Beside the :math:`n_0`, with :math:`p_0 = p_{H}` at :math:`H =
e^a v^\beta`, there are exact failures (F), running units (S), units found failed by a later age (B; so is
an interval that starts before :math:`x_1`), intervals from :math:`x_1` (O) and from later ages (I). An
interval's slope in :math:`\beta` is :math:`(p_D - u) y(q) + k P_D (y(q) - y(p))`, as :math:`u + k p_D = k
P_D`, and that in :math:`v` is the same with :math:`\beta / w` in the place of :math:`y`. For O :math:`y(p)
= -q` and :math:`1 / w(p) = 1 / v`. Those of the running units that were last seen at :math:`x_1` itself, :math:`S_0`, have the hazard :math:`H = e^a
v^\beta` and :math:`y = -q`, and are left out of the sums over S below. Put :math:`N = n_0 p_0 - \sum_{S_0} n H -
\sum_O n k P_D`. The slope in :math:`\beta` is
0, which is

.. math::

    q N = \frac R\beta + \sum_F n (1 - H) y - \sum_S n H y + \sum_B n \, p_H y + \sum_{O, I} n (p_D - u) y(q) + \sum_O n k P_D y(q) + \sum_I n k P_D (y(q) - y(p)) ,

and :math:`v` times the slope of :math:`P` in :math:`v` is :math:`\beta N + v T`, with

.. math::

    T = - \sum_F n \frac{1 - \beta + \beta H}{w} - \sum_S \frac{n \beta H}{w} + \sum_B \frac{n \beta p_H}{w} + \sum_{O, I} \frac{n \beta (p_D - u)}{w(q)} + \sum_O \frac{n \beta k P_D}{w(q)} - \sum_I n \beta k P_D \Bigl( \frac{1}{w(p)} - \frac{1}{w(q)} \Bigr) .

The slope in :math:`a` is 0 too, so :math:`\sum_{F, S} n H + \sum_{O, I} n u \le N_k`, the count of all that
are known to have failed. Let :math:`Y_i` be at least :math:`|y_i|` for every :math:`v \le V = e^{-Q}`, and
:math:`Y` the most of them. All terms with a :math:`y` and no :math:`k` are together at least
:math:`-\Lambda`, with :math:`\Lambda = \sum_{F, B, O, I} n Y + N_k Y`. With :math:`\omega = \beta (y(q) -
y(p))`, :math:`k \omega = \omega / (e^\omega - 1)` is between :math:`1 - \omega / 2` and 1. So :math:`\beta
k P_D (y(q) - y(p)) \ge 1 - \omega / 2` in I; and in O :math:`\beta k P_D |y(q)| \le (1 + h) Y / (Q - Y)`,
if :math:`Q > Y`, where :math:`h` is the most that the cumulative hazard is at any of the ages, as
:math:`P_D \le 1 + D \le 1 + h`. So :math:`q \beta N \ge K - \bar\beta \Lambda`, with

.. math::

    K = R + \sum_I n \Bigl( 1 - \frac{\bar\beta}2 \log \frac{q_i - x_1}{p_i - x_1} \Bigr)_+ - \sum_O n (1 + h) \frac{Y}{Q - Y} .

(:math:`w(q) / w(p)` is at most that of the times from :math:`x_1`.) In :math:`T`, as :math:`\log(w(q) /
w(p)) \ge 1 - w(p) / w(q)`, the last sum is at most :math:`\sum_I n (1 + h) / w(p)`; so :math:`-T \le J`
with

.. math::

    J = \sum_F \frac{n}{x - x_1} + \frac{\bar\beta N_k}{\text{least time from } x_1 \text{ to a later age}} + \sum_I \frac{n (1 + h)}{p - x_1} .

So :math:`q v P'(v) \ge K - \bar\beta \Lambda - q e^{-q} J \ge C`, as :math:`q e^{-q}` falls from :math:`q =
1` on. The likelihood falls with :math:`q` by at least :math:`C / q`, whose integral has no limit. For
:math:`h`: the units that were seen running at an age :math:`t` or later, :math:`n(t)` of them, have
together at least :math:`n(t) H(t) \le N_k`, and :math:`H` rises from there to the last age by at most the
factor :math:`((t_{\max} - x_1) / (t - x_1))^{\bar\beta}`. :math:`\blacksquare`

**Theorem 11b.** *(a) On the data of this section, or of a Weibull on failures, running units and units found
failed by an age, if the cells of the far and near charts each have a sign
as in Theorem 11, or are as in Theorem 9b, and Theorem 10, 10a or 10b holds from the last, every peak of the
likelihood of a Weibull is known, as there: the signs of* :math:`P'` *agree wherever two cells meet, too. With
late entry a cell can also be one on which* :math:`G < 0`;
*then every peak with a shape of 1 or more is known, where each peak found has* :math:`G > 0` *or* :math:`G
< 0` *shown on a stretch that it is on. The bound of Theorem 11 on how far below the highest of them a fit
is holds, with that of the next paragraph for the peaks of Theorem 9b. (b) Where Theorem 10b holds, the
upper limit of the likelihood over the Weibulls with an offset, of every shape, is finite: it is the highest
of the peaks and of the best Gumbel (*:math:`s = 0`). *If a peak is above the best Gumbel, the highest of
them is the best Weibull with an offset.*

*Proof.* (a) As for Theorem 11, with Theorems 8a, 9a, 9b, 10a and 10b. Where :math:`G < 0` no stationary
point has a shape of 1 or more. The peaks of the likelihood are those of :math:`P`: at a peak :math:`(a,
\beta)` is the best one for its offset, as there it is stationary, and the best one moves continuously with
the offset. (The second derivative in :math:`(a, \beta)` is not singular there: Theorem 8, or with late
entry :math:`-e^a A < 0` in :math:`a` and :math:`Q'' < 0`; and where the offset passes an age, the row's
term and its slopes in :math:`(a, \beta)` tend to 0.) An offset at which an age is passed, on a cell with
one sign of :math:`P'`, is no peak, as :math:`P` is continuous. (b) No offset is at :math:`x_1` or after it,
where the chance of a unit found failed by :math:`x_1` is 0. :math:`P` is finite and continuous in the far
chart from :math:`s = 0` and in the near one, and falls from the last cell on. So its upper limit is the
highest value on a closed stretch: at :math:`s = 0`, which is a Gumbel, or at a peak. :math:`\blacksquare`

*The height of a peak of Theorem 9b.* One at :math:`p` is :math:`P_0` there, on rows whose offset passes
nothing: it is bounded as in Theorem 11, and by the size of :math:`P_0'` on the stretch that :math:`p` is
known to be on, as a number of the chart, times its width. In (b) :math:`P'` falls up to :math:`p`: so from
a point :math:`s'` before the peak, with :math:`P'(s') > 0`, the peak is above :math:`P(s')` by at most
:math:`P'(s')` times the distance to :math:`p`.

With late entry a peak can have a shape below 1, and those are not all looked for: the count is of the peaks
with a shape above 1, and says so.

The best Weibull with a shape of 1 or more
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The climb of Theorem 5 needs shapes below 1. Over the shapes of 1 or more the likelihood has an upper
limit, and it is known which laws it can be at. This is shown of more rows than the cover above has:
units can enter late and there can be ranges, both at once.

*The rows.* There is an exact failure; :math:`x_1` is the first, and :math:`n_1` its count. Every unit
found failed by an age, and every interval, ends at :math:`x_1` or after. A unit can have entered at an age
:math:`l_i` below its last age (:math:`l_i = -\infty`, and nothing is said of it below, for one that
was there from the start). No window closes. And

  **(C)** some exact failure, running unit, or interval that starts after its unit entered was seen
  running beyond :math:`x_1`: its age, or that at the start of the interval, is above :math:`x_1`.

*The laws.* The Weibull with the offset :math:`\gamma`, the shape :math:`\beta` and :math:`a \in
\mathbb R` has the cumulative hazard :math:`H(t) = e^a (t - \gamma)_+^\beta`, where :math:`u_+ =
\max(u, 0)`. Times its count a row adds

- for a failure at :math:`x`: :math:`a + \log \beta + (\beta - 1) \log(x - \gamma) - H(x) + H(l)`;
- for a unit running at :math:`x`: :math:`- H(x) + H(l)`, which is at most 0;
- for a range from :math:`p` to :math:`q` (:math:`p = -\infty` for a unit found failed), with
  :math:`p' = \max(p, l)`: :math:`\log(e^{H(l) - H(p')} - e^{H(l) - H(q)})`, which is at most 0.

With :math:`\beta = 1` it is an *Exponential with an offset*, for which :math:`\gamma = x_1` is allowed
too, with :math:`0 \log 0 = 0`. A *Gumbel* (of the smallest value) has :math:`H(t) = e^{a + b (t -
x_1)}`, :math:`b > 0`, and :math:`a + \log b + b (x - x_1)` for the terms of a failure before its
:math:`H`.

**Theorem 11a.** *On these rows the upper limit of the log-likelihood* :math:`\ell` *over the Weibulls
with* :math:`\gamma < x_1` *and* :math:`\beta \ge 1` *is finite, and is the highest of*

*(i)* :math:`\ell` *at the peaks with* :math:`\gamma < x_1` *and* :math:`\beta > 1`, *if there are any;*

*(ii) the upper limit of* :math:`\ell` *over the Exponentials with an offset* :math:`\gamma \le x_1`;

*(iii) the upper limit of* :math:`\ell` *over the Gumbels.*

*So no Weibull with an offset and a shape of 1 or more is above a law that is at least as high as every
peak, (ii) and (iii). On exact failures and running units (ii) is* :math:`R (\log(R / S) - 1)`, :math:`S = \sum n_i ((x_i -
x_1)_+ - (l_i - x_1)_+)`. *If all of them were there from the start every peak has* :math:`\beta > 1`; *if* :math:`G` *of Theorem 8a is
below 0 at* :math:`s = 0`, *which takes that all of them entered late, (iii) is at most (ii).*

*Proof.* Ages are measured from :math:`x_1`, as :math:`d = t - x_1`. A unit was *watched* from its entry
:math:`l_i` to :math:`x_i`, the age of an exact failure or running unit, or the start :math:`p_i` of an
interval that has :math:`p_i > l_i`. Let :math:`M` be a row with the greatest such age :math:`d_M`, :math:`n_M`
its count and :math:`\delta_M < d_M` the age at its entry. By (C) :math:`d_M > 0`. A sum :math:`\sum_F` is
over the exact failures, and

.. math::

    A = \sum n_i \left( (x_i - \gamma)_+^\beta - (l_i - \gamma)_+^\beta \right)

over all rows that were watched, whose terms are at least 0. As a range adds at most :math:`-(H(x_i) - H(l_i))`,
and at most 0 where it was not watched,

.. math::
    :label: offset-shape-top

    \ell \le R (a + \log \beta) + (\beta - 1) \sum_F n_i \log(x_i - \gamma) - e^a A .

(1) *Offsets with* :math:`v = x_1 - \gamma \in [0, 1]`. Extend :math:`\ell` to :math:`v = 0`: it is that of
the Exponential for :math:`\beta = 1`, and :math:`-\infty` for :math:`\beta > 1`. On :math:`[0, 1] \times [1,
\infty) \times \mathbb R \ni (v, \beta, a)` every :math:`(t - \gamma)_+^\beta` is continuous, as
:math:`\beta \ge 1`; the chance of a range is too, and is above 0, as :math:`q > \gamma` and so :math:`H(q) >
H(p')`, but for :math:`q = x_1` at :math:`v = 0`, where it tends to 0 and its log to the :math:`-\infty` that it is given; and of the logs of ages only that of :math:`v` has no finite limit, whose term :math:`n_1 (\beta - 1)
\log v \le 0` is upper semicontinuous with the values given. So :math:`\ell` is upper semicontinuous there.

It goes to :math:`-\infty` as :math:`|a| + \beta \to \infty`, whatever :math:`v` does. Let :math:`W = d_M + v`.
As :math:`0 \le u \le W` and :math:`\beta \ge 1` give :math:`W^\beta - u^\beta \ge W^\beta (1 - u / W)`,

.. math::

    A \ge n_M W^\beta \, \frac{W - (\delta_M + v)_+}{W} \ge c_1 W^\beta , \qquad c_1 = n_M \frac{\min(d_M -
    \delta_M, d_M)}{d_M + 1} > 0 .

Put this in :eq:`offset-shape-top`. At the best :math:`a` the right side is, with a constant :math:`c_2`,

.. math::

    R \log \beta - (\beta - 1) \sum_F n_i \log \frac{W}{x_i - \gamma} - R \log W + c_2 .

No failure is later than :math:`M`, so all these logs are at least 0, and that of the first failures is
:math:`\log((d_M + v) / v) \ge \log(1 + d_M) > 0`. And :math:`W \ge d_M`. So it goes to :math:`-\infty` as
:math:`\beta \to \infty`. While :math:`\beta` is bounded, :math:`(\beta - 1) \sum_F n_i \log(x_i - \gamma)` is bounded
above and :math:`A` is above a positive number, so :math:`R a - e^a A` takes :math:`\ell` to :math:`-\infty` as
:math:`a \to \pm \infty`. So the points at which :math:`\ell` is at least a given number are a closed and bounded
set, and :math:`\ell` has a highest point here.

(2) *Offsets with* :math:`s = 1 / v \in (0, 1]`. Let :math:`y(d) = \log(1 + s d) / s` where :math:`1 + s d > 0`,
and :math:`b = s \beta \ge s`. As :math:`t - \gamma = (1 + s d) / s`, moving :math:`a` by :math:`\beta \log s` makes
:math:`H = e^{a + b y}`, which is 0 where :math:`1 + s d \le 0`, and the terms of a failure before its :math:`H` are
:math:`a + \log b + b y - \log(1 + s d)`. With :math:`y = d` at :math:`s = 0` they are those of a Gumbel there. So :math:`\ell`
is defined, and continuous, on :math:`\{0 \le s \le 1, \; b \ge s, \; b > 0, \; a \in \mathbb R\}`: where :math:`1 + s d`
tends to 0 from above, :math:`e^{b y} = (1 + s d)^{b / s} \to 0`, as :math:`b / s \ge 1`.

An entry with :math:`1 + s \delta_M > 0` has :math:`y(d_M) - y(\delta_M) = \int 1 / (1 + s d) \ge \kappa = (d_M - \delta_M) /
(1 + d_M)`; without one nothing is taken off. So :math:`\sum n_i (H(x_i) - H(l_i))`, over the rows that were
watched, is at least :math:`n_M e^{a + b y(d_M)} (1 - e^{-b \kappa})`, with :math:`\kappa = \infty` for :math:`\delta_M = -\infty`. A failure's :math:`-\log(1 + s d)` is at most 0. So at the best :math:`a`,
as in (1),

.. math::
    :label: offset-shape-far

    \ell \le R \log b - R \log(1 - e^{-b \kappa}) - b \sum_F n_i (y(d_M) - y(d_i)) + c_3 ,

where the sum is at least :math:`n_1 y(d_M) \ge n_1 \log(1 + d_M)`, as :math:`y(d_M)` falls with :math:`s`. So :math:`\ell \to
-\infty` as :math:`b \to \infty`, and for :math:`b` between two positive numbers as :math:`a \to \pm \infty`, as in (1). Take
points along which :math:`\ell` tends to its upper limit in this part. Some of them tend to a point of it, and :math:`\ell` is
that limit there; or :math:`b \to 0` along them, and :math:`s \to 0` too, as :math:`s \le b`.

(3) *The case* :math:`b \to 0`. Then the limit is at most (ii). On the ages of the rows and their entries, :math:`y` tends to
:math:`d` and is bounded. A failure or running unit that was there from the start has nothing taken off its :math:`H = e^{a +
b y}`, which is :math:`e^a (1 + o(1))`; then :math:`\ell \le R (a + \log b) + o(1) - n_i e^a (1 + o(1))`, whose highest value
over :math:`a` goes to :math:`-\infty` with :math:`\log b`. So let all of these have entered late. Put :math:`h = b \, e^a`. The hazard at
:math:`d` is :math:`h \, e^{(b - s) y}`, within a factor :math:`e^{\pm \epsilon}`, :math:`\epsilon \to 0`, of :math:`h`. So what a unit
that entered late adds is at most what it adds with the constant hazard :math:`h' = e^{-\epsilon} h`, and
:math:`2 \epsilon` times its count: its :math:`H(x) - H(l)` or :math:`H(p') - H(l)` is at least :math:`h'` times the time, the
log of a failure's hazard is at most :math:`\log h' + 2 \epsilon`, and for a range :math:`\log(1 - e^{-u})`, :math:`u = H(q) - H(p')
\le e^{2 \epsilon} h' (q - p')`, rises with :math:`\log u` by at most 1 for 1. A unit found failed that was there from
the start adds at most 0. An interval of a unit that was there from the start has a chance of at most both :math:`e^{-H(p)}` and
:math:`H(q) - H(p) = \eta H(p)`, :math:`\eta = e^{b (y(q) - y(p))} - 1 \to 0`. The smaller of the two is at most the
highest value of :math:`\min(e^{-H}, \eta H)` over :math:`H > 0`, which tends to 0 with :math:`\eta`. What the units that
entered late add at the constant hazard :math:`h'` is at most :math:`R \log h' - h' T`, with :math:`T > 0` the time that
the exact failures among them were watched, and so at most a number that does not hang on :math:`h'`. So
:math:`\ell \to -\infty` if there is such an interval. If not, :math:`\ell` is at most :math:`2 \epsilon N` above
what the units that entered late add at the constant hazard :math:`h'`, whose upper limit over :math:`h'` is finite; and that sum is the limit of :math:`\ell` for the Exponentials of the rate :math:`h'` as :math:`\gamma \to -\infty`, as the
chance to be found failed tends to 1.

(4) So :math:`\ell` is bounded above over the Weibulls of the theorem. If the higher of the two upper limits is that of a
point in (1) or (2), it is one of these: :math:`\beta = 1`, an Exponential, (ii); :math:`s = 0`, a Gumbel, (iii); :math:`v =
0` and :math:`\beta > 1`, where :math:`\ell = -\infty`, which is not the limit; or :math:`0 < v < \infty` and :math:`\beta > 1`.
Then all laws near it are among those compared, so it is a peak, (i). If it is not that of a point it is at most (ii), by
(3). In the other direction none of the three is above the limit: a peak in (i) is one of the Weibulls; an
Exponential with :math:`\gamma < x_1` is one, and one with :math:`\gamma = x_1` is their limit; and a Gumbel is the
limit of those with :math:`b` held as :math:`s \to 0`, for which :math:`\beta = b / s \ge 1` in the end.

*The last sentences.* On exact failures and running units an Exponential's :math:`\ell` is :math:`R a - e^a T(\gamma)`, where :math:`T(\gamma)
= \int_\gamma^\infty N` is the time watched from the offset on, which falls as :math:`\gamma` rises. So its best offset is :math:`x_1`, where :math:`T = S > 0` by
(C), with the highest value :math:`R (\log(R / S) - 1)`. At :math:`s = 0` the log-likelihood with the best :math:`a` is strictly concave in :math:`b`, as :math:`Q` is in Theorem 8a, so
where its slope at :math:`b = 0` is below 0 it falls over :math:`b > 0`, from the value for a constant hazard over all the time watched, :math:`T(-\infty) \ge S`: at most (ii).
(A unit that was there from the start makes that slope :math:`+\infty`.) Without late entry, with :math:`\beta \le 1` and :math:`a` held :math:`\ell` rises strictly with :math:`\gamma < x_1`: a running unit's
:math:`-H(x)` rises or is 0, a failure's :math:`-H(x)` rises strictly, and :math:`(\beta - 1) \log(x - \gamma)` does not
fall. So there is no peak there. :math:`\blacksquare`

Without (C) there is no limit: all failures are at :math:`x_1` and nobody was seen running later, so a law of a high
shape can gather there: with :math:`v = x_1 - \gamma` held, :math:`e^a v^\beta = 1` and :math:`\beta \to \infty` the
failures add :math:`\log \beta` each less a constant, a running unit at least -1, and a range, which starts at
:math:`x_1` or before, or at its unit's entry, has a chance that stays above a positive number.

With Theorems 11 and 11b this is a check on the data in hand, for the rows of those theorems. There the peaks are known, each with a bound on its height; (ii)
is the formula above, or for units found failed and intervals the Exponential of Theorem 2 (c), which Theorem 2a or P.Theorem 6 proves; and
(iii) is the point :math:`s = 0` of the far chart, where Theorem 11's :math:`f^2 / (2 m)` bounds how far the point found is
below the best. Where the highest peak is above both, *no Weibull with an offset and a shape of 1 or more fits better*. If its
own shape is 1 or more it is the best of these, and ``fit(..., offset=True, solve=True)`` and ``model.maximum_check()`` say
that this is proven. As everywhere, that means to within a millionth in log-likelihood. (With units found failed or intervals a peak can have a
shape below 1; then it is said only that none with a shape of 1 or more fits better.) Where the peak is not above both, or
there is none, the better of the two is an upper limit that no such Weibull is above, and the fit names it.

The best Weibull with a shape of 1 or more, in windows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With right truncation, and with late entry beside ranges, the peaks are not counted: there can be several at a
held offset. What is found instead is the best law itself. The offsets and the shapes of 1 or more are covered
by cells, the likelihood has a ceiling on each, and the cells are cut until every ceiling is at most a millionth
above the law in hand. Theorems 11c to 11h are what that rests on. Lean has all of them, for exact numbers.
The program encloses its rounding; that it works out these numbers was read, and not proven.

*The rows.* A row :math:`(l, p, q, r)` with the count or weight :math:`n > 0` is a unit that is seen only if it
fails after :math:`l` and by :math:`r`, where :math:`-\infty \le l < r \le \infty`. Either it failed at the
known age :math:`x`, :math:`l < x \le r`, an *exact* row; or it failed after :math:`p` and by :math:`q`,
:math:`l \le p < q \le r`, a *range*. A unit still running at :math:`p` has :math:`q = r`. A range with
:math:`p = l` and :math:`q = r` says nothing, and there is none. At least one :math:`x` or :math:`q` is finite,
and :math:`e_0` is the least of them: *the first known age*. A cumulative hazard :math:`H` is continuous and
does not fall, with :math:`H(-\infty) = 0` and :math:`H(\infty) = \infty`. With :math:`L, P, Q, R` its values at
:math:`l, p, q, r`, and with :math:`h = H'`, the log-likelihood :math:`\ell` is the sum over the rows of
:math:`n` times

.. math::
    :label: offset-window-rows

    \text{exact:} \quad \log h(x) - (H(x) - L) - \log(1 - e^{-(R - L)}), \qquad
    \text{range:} \quad - (P - L) + \log(1 - e^{-(Q - P)}) - \log(1 - e^{-(R - L)}) .

The second is the log of :math:`(e^{-P} - e^{-Q}) / (e^{-L} - e^{-R})`, a chance, so it is at most 0; it is
:math:`-\infty` where :math:`P = Q`. The last term of each is 0 where :math:`r = \infty`. The Weibull has
:math:`H(t) = ((t - \gamma)_+ / \alpha)^\beta`. Its offset is before :math:`e_0`, or the row at :math:`e_0` has
no chance, or, for an exact one, a density of 0 (at :math:`\gamma = e_0` with :math:`\beta = 1` the density is
:math:`1 / \alpha`, and :math:`\ell` is at most its limit as :math:`\gamma \to e_0` from below).

**Theorem 11c.** *An age* :math:`T` *explains a row if (1)* :math:`T \le l` *and* :math:`p = l`; *or (2)*
:math:`l < T \le r` *and* :math:`p \le T \le q`, *or* :math:`T = x` *for an exact row; or (3)* :math:`T > r`
*and* :math:`q = r`, *or* :math:`x = r` *for an exact row.*

*(a) If one age explains every row and some row is exact, the likelihood over the Weibulls with an offset and a
shape of 1 or more has no upper limit.*

*(b) If an age that is none of the* :math:`l, p, q, r` *explains every row and no row is exact, the upper limit
of* :math:`\ell` *over them is 0. It is reached exactly where* :math:`q = r` *on every row and the greatest*
:math:`p` *is before* :math:`e_0`: *by every Weibull whose offset is from that* :math:`p` *on and before*
:math:`e_0`. *Shapes below 1 do no better: of the Weibulls of every shape with an offset before* :math:`e_0`
*none is above 0, and those that reach it are the ones with the offsets just named; and under one with an offset
from* :math:`e_0` *on, the data have no chance at all.*

*(c) Let* :math:`n_e` *be the count of the exact rows with* :math:`x = r = e_0`, *and* :math:`n_h` *that of the
ranges with* :math:`q = e_0 < r`. *If* :math:`n_e > n_h`, *the likelihood over them has no upper limit.*

*Proof.* (a), (b) Take an offset :math:`\gamma` below :math:`T` and all the finite ages,
:math:`\alpha = T - \gamma`, and let :math:`\beta \to \infty`. Then :math:`H(T) = 1`, :math:`H(t) \to 0` for
:math:`t < T` and :math:`H(t) \to \infty` for :math:`t > T`. A range of (1) has the chance
:math:`(1 - e^{-(Q - L)}) / (1 - e^{-(R - L)}) \ge 1 - e^{-(Q - L)}`. Here :math:`L \ge 1` and
:math:`Q / L = ((q - \gamma) / (l - \gamma))^\beta \to \infty`, so :math:`Q - L \to \infty` and the chance tends
to 1. One of (2) has at least :math:`e^{-P} - e^{-Q}`. As :math:`P` tends to 0, or to 1 if :math:`p = T`, and
:math:`Q` to :math:`\infty`, or to 1 if :math:`q = T`, and not both are :math:`T`, this tends to 1,
:math:`1 / e` or :math:`1 - 1 / e`, and to 1 if :math:`T` is neither. One of (3) has
:math:`e^{-(P - L)} (1 - e^{-(R - P)}) / (1 - e^{-(R - L)})` with :math:`R \to 0` and :math:`P / R \to 0`, so it
tends to 1. An exact row at :math:`x = T` adds at least :math:`\log h(T) - 1 = \log(\beta / (T - \gamma)) - 1`,
and one of (3), as :math:`1 - e^{-(R - L)} \le R`, at least
:math:`\log(h(x) / R) - R = \log(\beta / (r - \gamma)) - R`. Both go to :math:`\infty` as :math:`\log \beta`
does. So with an exact row :math:`\ell \to \infty`, as the others stay above a number; that is (a). Without one,
and with :math:`T` none of the ages, :math:`\ell \to 0`, and no :math:`\ell` is above 0. A range has the chance
1 exactly if the law has nothing on :math:`(l, p]` and on :math:`(q, r]`. As :math:`\gamma < e_0 \le q`, it has
something on :math:`(q, r]` if :math:`q < r`; so :math:`q = r`, then :math:`p > l`, and nothing on
:math:`(l, p]` is :math:`p \le \gamma`. That holds for any shape, and with :math:`\gamma \ge e_0` a range with
:math:`q = e_0` has :math:`P = Q = 0`, so no chance. That is (b).

(c) Take :math:`\beta = 1`, :math:`\alpha = 1`, and :math:`v = e_0 - \gamma \to 0`. So
:math:`H(t) = (t - \gamma)_+`, and every age before :math:`e_0` has :math:`H = 0` in the end. An exact row with
:math:`x = r = e_0` adds :math:`-v - \log(1 - e^{-v}) = \log(1 / v) + O(v)`. A range with :math:`q = e_0 < r`
adds :math:`\log(1 - e^{-v})` less a number with a finite limit: :math:`-\log(1 / v) + O(1)`. One with
:math:`q = r = e_0` has the chance 1 in the end. All other rows have a finite limit: an exact one the density 1
and :math:`R > L` in the limit, and a range with :math:`q > e_0` has :math:`P < Q` there. So
:math:`\ell = (n_e - n_h) \log(1 / v) + O(1)`. :math:`\blacksquare`

*Coordinates.* Let :math:`m > e_0`, and let :math:`u > 0` be a unit of age. An age :math:`t` is written
:math:`d = (t - m) / u`, so that :math:`d_0 < 0` is that of :math:`e_0`. A Weibull with :math:`\gamma < e_0` is
given by

.. math::

    s = \frac u {m - \gamma} \in (0, s_\infty), \quad s_\infty = - \frac 1 {d_0}, \qquad b = s \beta, \qquad a = \beta \log \frac{m - \gamma} \alpha, \qquad H = e^{a + b\, y(d; s)},

where :math:`y(d; s) = \int_0^d dv / (1 + s v) = \log(1 + s d) / s`, which is :math:`d` at :math:`s = 0`, and
:math:`-\infty` where :math:`1 + s d \le 0`: there the offset is at the age or *past* it, and :math:`H = 0`. A
shape of 1 or more is :math:`c = b - s \ge 0`. The density, for the unit :math:`u`, is
:math:`h = e^{a + \log b + c\, y}`. At :math:`s = 0` the law is the Gumbel with :math:`H = e^{a + b d}`. As
:math:`1 / (1 + s v)` falls in :math:`s` for :math:`v > 0` and rises for :math:`v < 0`, :math:`y(d; s)` *falls
in* :math:`s` *for every* :math:`d \neq 0`. The *log of a stretch* from :math:`l` to :math:`t`,
:math:`\log((H(t) - H(l)) / e^a)`, is, with :math:`w = b (y(t) - y(l)) > 0`,

.. math::

    \zeta = b\, y(t) + \log(1 - e^{-w}) , \qquad \text{and } b\, y(t) \text{ from the start, } H(l) = 0 .

*The functions in it.* With :math:`z > 0` let :math:`\eta(z) = z / (e^z - 1)`, which falls from 1 to 0,
:math:`\eta_2(z) = \eta (1 - z - \eta)`, which is below 0 as :math:`(1 - z) e^z < 1`, and
:math:`\chi(z) = 1 - ((z / 2) / \sinh(z / 2))^2`, which rises from 0 to 1. The derivative of :math:`\log(1 - e^{-z})` in :math:`\log z` is :math:`\eta`, that of :math:`\eta` is
:math:`\eta_2`, and

.. math::
    :label: offset-window-chi

    - \frac{d^2}{dx^2} \log(1 - e^{-x z}) = \frac{1 - \chi(x z)}{x^2} , \qquad \frac{\chi(x z)}{x^2} \le \frac{z^2}{12} .

**Theorem 11d.** *(A ceiling on a cell.) Let* :math:`\Omega` *be a rectangle of points*
:math:`\omega = (\omega_1, \omega_2)`, *and for* :math:`x > 0`

.. math::

    f(\omega, x) = N \log x + \varphi(\omega) + \sum_j n_j T_j \left( x e^{\zeta_j(\omega)} \right) ,

*where each* :math:`T_j(z)` *is* :math:`- z`, :math:`\log(1 - e^{-z})` *or* :math:`- \log(1 - e^{-z})`, *each*
:math:`n_j \ge 0`, *and* :math:`f` *is concave in* :math:`x` *at every* :math:`\omega`. *Let* :math:`\varphi`
*and the* :math:`\zeta_j` *have a continuous gradient. Let* :math:`F = f(\cdot, 1)` *and*
:math:`S = \partial f / \partial x` *at* :math:`x = 1`. *Take a point* :math:`\omega^0 \in \Omega`, *and put*
:math:`D = \nabla F(\omega^0)`, :math:`S_0 = S(\omega^0)`, *and* :math:`\delta = \omega - \omega^0`. *Let*
:math:`\mathcal K` *be a set of symmetric matrices (an interval for each entry), so that along every segment in*
:math:`\Omega` *with the direction* :math:`\delta` *the second derivative of* :math:`F` *is, at all but finitely
many points, at most a* :math:`\delta^{\mathsf T} K \delta` *with* :math:`K \in \mathcal K`. *Let*
:math:`|\partial S / \partial \omega_i| \le \kappa_i` *on* :math:`\Omega`. *Let* :math:`\mu > 0` *and*
:math:`\rho > 0` *be such that* :math:`- \partial^2 f / \partial x^2 \ge \mu` *for every*
:math:`\omega \in \Omega` *and* :math:`x > 0` *with* :math:`|x - 1| \le \rho`.

*(a) If* :math:`|S| \le \rho \mu` *on* :math:`\Omega`, *or* :math:`\rho \ge 1` *and* :math:`S \le \rho \mu`
*there, then for every* :math:`\omega \in \Omega` *and* :math:`x > 0`

.. math::
    :label: offset-window-top

    f(\omega, x) \le F(\omega^0) + \max_{\omega \in \Omega, \, K \in \mathcal K} \left\{ D \cdot \delta + \tfrac12 \delta^{\mathsf T} K \delta + \frac{(|S_0| + \kappa_1 |\delta_1| + \kappa_2 |\delta_2|)^2}{2 \mu} \right\} .

*(b) If* :math:`S \le 0` *on* :math:`\Omega`, *then*
:math:`f(\omega, x) \le F(\omega^0) + \max_{\omega, K} \{ D \cdot \delta + \tfrac12 \delta^{\mathsf T} K \delta \} + \max_\Omega (- S)`.

*(c) Let* :math:`1 = x_0 < x_1 < \dots < x_m` *and* :math:`1 = y_0 > y_1 > \dots > y_k = 0`, *and let*
:math:`u_i \ge 0` *be at least* :math:`x \, \partial f / \partial x` *at* :math:`x = x_i` *and*
:math:`v_i \ge 0`, :math:`i < k`, *at least* :math:`- x \, \partial f / \partial x` *at* :math:`x = y_i`, *for every*
:math:`\omega \in \Omega`. *If* :math:`\partial f / \partial x \le 0` *at* :math:`x_m` *on* :math:`\Omega`,
*then*

.. math::

    f(\omega, x) \le F(\omega^0) + \max_{\omega, K} \left\{ D \cdot \delta + \tfrac12 \delta^{\mathsf T} K \delta \right\}
    + \max \left\{ \sum_{i < m} u_i \frac{x_{i + 1} - x_i}{x_i}, \; \sum_{i < k} v_i \frac{y_i - y_{i + 1}}{y_i} \right\} .

*(d) The derivatives in it are, with* :math:`z_j = e^{\zeta_j}`, *sums over* :math:`j` *of* :math:`n_j` *times:
for* :math:`T = - z`, :math:`- z \nabla \zeta` *in* :math:`\nabla F`,
:math:`- z (\nabla \zeta \nabla \zeta^{\mathsf T} + \zeta'')` *in* :math:`F''`, :math:`- z` *in* :math:`S` *and*
:math:`- z \nabla \zeta` *in* :math:`\nabla S`; *for* :math:`T = \log(1 - e^{-z})`, :math:`\eta \nabla \zeta`,
:math:`\eta \zeta'' + \eta_2 \nabla \zeta \nabla \zeta^{\mathsf T}`, :math:`\eta` *and*
:math:`\eta_2 \nabla \zeta`, *and minus these for the third kind; with* :math:`\nabla \varphi`,
:math:`\varphi''`, :math:`N` *and 0 besides.*

*Proof.* (a) Along the segment from :math:`\omega^0` to :math:`\omega` the slope of :math:`F` is the integral of
its second derivative, so :math:`F(\omega) = F(\omega^0) + D \cdot \delta + \int_0^1 (1 - t) F_2(t) \, dt` with
:math:`F_2(t)` its second derivative in :math:`t` at :math:`\omega^0 + t \delta`, and the integral is at most
half of the greatest :math:`\delta^{\mathsf T} K \delta`. Likewise
:math:`|S(\omega)| \le |S_0| + \sum \kappa_i |\delta_i|`. It is left that
:math:`\sup_x f(\omega, x) - F(\omega) \le S^2 / (2 \mu)`. Put :math:`g(x) = f(\omega, x)`. For
:math:`|x - 1| \le \rho`, :math:`g(x) \le g(1) + S (x - 1) - \tfrac12 \mu (x - 1)^2 \le g(1) + S^2 / (2 \mu)`.
If :math:`S \ge 0`, :math:`g'(1 + \rho) \le S - \mu \rho \le 0`, and as :math:`g` is concave it does not rise
after :math:`1 + \rho`, nor is it above :math:`g(1)` before 1. If :math:`S < 0` it is not above :math:`g(1)`
after 1. Before 1, either :math:`\rho \ge 1`, and all :math:`x \in (0, 1)` are within :math:`\rho`; or
:math:`g'(1 - \rho) \ge S + \mu \rho \ge 0`, and :math:`g` is no higher before :math:`1 - \rho` than there. (b)
As :math:`g` is concave, :math:`g(x) \le g(1) + S (x - 1)`, which is at most :math:`g(1) - S` for :math:`x > 0`
and :math:`S \le 0`. (c) Between :math:`x_i` and :math:`x_{i + 1}` the slope :math:`g'` is at most that at
:math:`x_i`, which is at most :math:`u_i / x_i`, so :math:`g` gains at most
:math:`u_i (x_{i + 1} - x_i) / x_i` there, and nothing after :math:`x_m`. Going down from :math:`y_i` to
:math:`y_{i + 1}`, :math:`- g'` is at most that at :math:`y_i`. So :math:`g(x) - g(1)` is at most the one sum
for :math:`x > 1` and the other for :math:`x < 1`. (d) is the chain rule, with what is said of :math:`\eta`
above. :math:`\blacksquare`

*How it is used.* A cell is :math:`s_1 \le s \le s_2`, :math:`e_1 \le e \le e_2`, with
:math:`c = C + D s + e (A + B s)`, where :math:`e_1 \ge 0` and :math:`C + D s` and :math:`A + B s` are at least 0 there, and
:math:`\omega = (s, e)`. The lines :math:`C + D s` and :math:`A + B s` can be any: those on which the likely laws
of a strip lie take the fewest cells. In :math:`F''` the terms
:math:`- z \nabla \zeta \nabla \zeta^{\mathsf T}` and, for an age in a stretch,
:math:`\eta_2 \nabla \zeta \nabla \zeta^{\mathsf T}` are a square times a number of at most 0 along any
direction, so they can also be left out of :math:`\mathcal K`; the lower of the two ceilings is taken. The scale is :math:`e^a = x \, e^{P(\omega)}` for a
plane :math:`P(\omega) = a_0 + a_s s + a_e e`, *any* plane: the theorem is true of each, and the one that
follows the best scale to first order gives a low ceiling. So :math:`e^{\zeta_j}` of the theorem is :math:`e^P`
times a stretch, and :math:`\varphi = \sum n (P + \log b + c\, y(x))` over the exact rows. :math:`\ell` is
concave in :math:`x`: see :doc:`counting_peaks`, Theorem 2, or the next line. By :eq:`offset-window-chi`
:math:`- \partial^2 f / \partial x^2` is the sum over the rows of

- :math:`n / x^2` for an exact row with :math:`r = \infty`, and :math:`n \chi(x z_2) / x^2` for one in a window
  with :math:`R - L = x z_2`;
- :math:`n (1 - \chi(x z_1)) / x^2` for a range with :math:`q < r = \infty` and :math:`Q - P = x z_1`, and
  :math:`n (\chi(x z_2) - \chi(x z_1)) / x^2` for one with :math:`r < \infty`; a unit running on without a
  window's end adds 0.

All are at least 0, as :math:`z_1 \le z_2` and :math:`\chi` rises; that is where concavity comes from, and it is
what the rows of the next theorem have to keep. :math:`\mu` is the sum of the least of each over the cell and
:math:`|x - 1| \le \rho`. The same can be done with :math:`e^a / b` in the place of :math:`e^a`, *the hazard's
own multiplier*: :math:`\varphi` is then without :math:`\log b` and every :math:`\zeta` has :math:`- \log b`
more. It is only another name for the scale, so that a ceiling at every scale is one under either name. That keeps
the numbers small as :math:`b \to 0`.

**Theorem 11e.** *(Ages that the offset passes.) (a) For* :math:`0 \le L \le P < Q \le R \le \infty`

.. math::

    \frac{e^{-P} - e^{-Q}}{e^{-L} - e^{-R}} \le \frac{1 - e^{-Q}}{1 - e^{-R}} \le 1 \qquad \text{and} \qquad \frac{e^{-P} - e^{-Q}}{e^{-L} - e^{-R}} \le e^{-(P - L)} ,

*and the left side rises with* :math:`L` *up to* :math:`P` *and with* :math:`Q` *up to* :math:`R`. *The term of
an exact row in* :eq:`offset-window-rows` *rises with* :math:`L` *up to* :math:`H(x)` *while* :math:`L < R`,
*and is at most itself without* :math:`- (H(x) - L)`.

*(b) On a cell let each row have a set* :math:`V` *of ages, which can be another for each row, and for*
:math:`t \in V` *let* :math:`\hat H(t) = e^{a + b\, y(t; s_1)}`. *Then* :math:`H(t) \le \hat H(t)` *for every*
:math:`s \ge s_1`. *So* :math:`\ell` *is at most what it is when every row is changed as follows, in this order,
with the* :math:`V` *of that row:*

- :math:`L` *is* :math:`\hat L` *where* :math:`l \in V`, *and 0 where the offset is past* :math:`l` *all over
  the cell;*
- *a range with* :math:`p \in V`, *or with the offset past* :math:`p` *all over the cell, or with*
  :math:`l \in V` *and not* :math:`\hat L < P` *all over it, has* :math:`L = P = 0`, *and is left out if*
  :math:`q = r`;
- *an exact row with* :math:`x \in V` *has* :math:`c\, y(x; s_1)` *for* :math:`c\, y(x; s)`; *and the*
  :math:`- (H(x) - L)` *of a row with* :math:`x \in V`, *or with* :math:`l \in V` *and not*
  :math:`\hat L < H(x)` *all over the cell, is left out;*
- :math:`Q` *is* :math:`\hat Q` *where* :math:`q \in V`,

*provided that, for each row with* :math:`r < \infty` *that is not left out,* :math:`r \notin V`,
:math:`\hat L < R` *all over the cell if* :math:`l \in V` *and the row is exact, and* :math:`\hat Q \le R` *all
over it if* :math:`q \in V` *and* :math:`q < r`. *This is for laws whose offset is before every* :math:`x` *and*
:math:`q`. *The sum is then of the kind of Theorem 11d: where every age of a row that the offset reaches on the
cell, without being past it all over, is in the* :math:`V` *of that row, or is its* :math:`l`, *with*
:math:`\beta \ge 2` *all over the cell, as in (c), the logs of the stretches are smooth, and it is concave in
the scale. (So on one cell an age can be the* :math:`l` *of one row, kept as in (c), and the* :math:`p` *of
another, in the* :math:`V` *of that.)*

*(c) Let* :math:`s > 0` *and* :math:`\beta = b / s \ge 2` *all over the cell, and let* :math:`l` *have*
:math:`d_l < 0`. *Let a stretch from* :math:`l` *end at an age* :math:`t > l`: *one that the offset does not reach
on the cell, and then* :math:`B = b\, y(t; s)`; *or one that is held as in (b), with the offset before it at*
:math:`s_1`, *and then* :math:`B = b\, y(t; s_1)`. *With* :math:`W = (1 + s d_l)_+` *the log of the stretch is*

.. math::

    \zeta = B + \log(1 - \theta), \qquad \theta = W^\beta e^{-B} < 1 .

*Where* :math:`\theta \le \bar\theta < 1` *it has a continuous gradient, also where the offset passes*
:math:`l`, *and with* :math:`\sigma = W^{\beta - 2} e^{-B} / (1 - \theta)`, :math:`G = b\, y(l; s)` *and*
:math:`\Delta_i = W (\partial_i B - \partial_i G)`

.. math::

    \partial_i \zeta = \partial_i B + \sigma W \Delta_i , \qquad \partial_{ij} \zeta = \partial_{ij} B + \sigma \left( W^2 \partial_{ij} B - W^2 \partial_{ij} G \right) - \frac \sigma {1 - \theta} \Delta_i \Delta_j ,

*the* :math:`\sigma` *terms being 0 where* :math:`W = 0`. *(Along a segment the second
derivatives are these but at one point at most, where the offset comes to* :math:`l`: *there they can jump.) On a
closed cell there is such a* :math:`\bar\theta`, *and all of it is bounded, as*
:math:`W y(l; s) = W \log W / s`, :math:`W \partial_s y(l; s) = d_l / s - W \log W / s^2` *and*
:math:`W^2 \partial_s^2 y(l; s) = - d_l^2 / s - 2 d_l W / s^2 + 2 W^2 \log W / s^3` *are.*

*Proof.* (a) With :math:`A = e^L`, the left side is :math:`(A e^{-P} - A e^{-Q}) / (1 - A e^{-R})`, whose
numerator rises and whose denominator falls with :math:`A`. Raise :math:`Q` and the numerator rises. So it is at
most its value at :math:`L = P`, :math:`(1 - A' e^{-Q}) / (1 - A' e^{-R})` with :math:`A' = e^P \ge 1`. The
derivative of that in :math:`A'` has the sign of :math:`e^{-R} - e^{-Q} \le 0`, so it is at most its value at
:math:`A' = 1`; and :math:`Q \le R`. For the other, the left side is
:math:`e^{-(P - L)} (1 - e^{-(Q - P)}) / (1 - e^{-(R - L)})` with :math:`Q - P \le R - L`. An exact row has
:math:`L - \log(1 - e^{L - R})`, in which both parts rise with :math:`L`, and :math:`H(x) - L \ge 0`. (b)
:math:`y(t; \cdot)` falls, and :math:`b \ge 0`, :math:`c \ge 0`. The rows are changed one by one, and nothing of
one rests on the :math:`V` of another. Each change is one of (a), or raises the log of a density. A range with
:math:`\hat L < P` keeps :math:`L \le P` as :math:`L` is raised, and so an exact row;
where that is not known, (a) allows :math:`L = P = 0` for a range, and for an exact row :math:`H(x) - L` is left
out before :math:`L` is raised, after which the row has :math:`\log h - \log(1 - e^{L - R})`, which rises with
:math:`L` while :math:`L < R`. After the changes a range has :math:`L \le P < Q \le R` again, so that
:math:`Q - P \le R - L`, which is :math:`z_1 \le z_2`. An age at which :math:`1 + s d > 0` on the cell has a
:math:`y` with all its derivatives; :math:`y(t; s_1)` does not change with :math:`s`. (c) :math:`e^G = W^\beta`,
as :math:`b\, y(l; s) = (b / s) \log W`. As :math:`y(t; \cdot)` falls,
:math:`W^\beta < e^{b\, y(t; s)} \le e^{b\, y(t; s_1)}`, and where the offset is past a held :math:`t` it is past
:math:`l` too, with :math:`W = 0`; so :math:`\theta < 1`. What follows is the same for both :math:`B`. Where
:math:`W > 0`,
:math:`\partial_i \theta = \theta (\partial_i G - \partial_i B) = - \theta \Delta_i / W`, and
:math:`\partial_i (\theta / (1 - \theta)) = \partial_i \theta / (1 - \theta)^2`; put in
:math:`\theta = W^2 (1 - \theta) \sigma`. The three products with :math:`W` are those of the derivatives of
:math:`\log(1 + s d_l) / s`, and with them :math:`W \partial_i G` and :math:`W^2 \partial_{ij} G` are bounded.
As :math:`W \to 0`, :math:`\sigma` stays bounded for :math:`\beta \ge 2`, so
:math:`\partial_i \zeta - \partial_i B = \sigma W \Delta_i \to 0`, which is its value past :math:`l`, where
:math:`\zeta = B`. :math:`\blacksquare`

**Theorem 11f.** *(Large shapes.) Take offsets with* :math:`0 \le s_1 \le s \le s_2 \le s_\infty`,
:math:`s < s_\infty`, *and a number* :math:`b_0 > 0`. *Let* :math:`g(d) = y(d; s_1)` *for* :math:`d \le 0` *and*
:math:`y(d; s_2)` *for* :math:`d > 0`. *Every law has one place* :math:`T` *with* :math:`H(T) = 1`, *beyond its
offset. Let* :math:`T_0` *be beyond* :math:`e_0` *and before every other age after* :math:`e_0`, *and let*
:math:`J = (T_1, T_2]` *be a stretch of places with* :math:`T_0 \le T_1`, *or* :math:`J_0`, *the places from the
offset to* :math:`T_2 = T_0`. *With* :math:`k = - \log(1 - 1 / e)`, *let*

.. math::

    \pi = 1 - e^{- b_0 (g(x) - g(l))} \ \text{or} \ 1 - e^{- b_0 (g(p) - g(l))} \quad (1 \text{ where } l = -\infty \text{ or the offset is past } l \text{ for all } s \ge s_1),

*and let each row have the number* :math:`\tau`, *the fall* :math:`\phi \ge 0` *and the push* :math:`\psi \ge 0`
*of the first of these that it meets:*

- *exact,* :math:`x < T_1`, *with* :math:`r_1 = \min(T_1, r)` *and* :math:`\phi = g(r_1) - g(x)`:
  :math:`\tau = \log b_0 - \log \pi + \lambda - b_0 \phi`, *and* :math:`k` *more if* :math:`r < \infty`, *where*
  :math:`\lambda = \max_s (-\log(1 + s d_x))` *or, for* :math:`d_x < 0`,
  :math:`\lambda = s_2 (y(r_1; s_1) - y(r_1; s_2) - g(x))`, :math:`y(r_1; s_1) - y(r_1; s_2)` *being raised to 0
  if it is less; and* :math:`\psi = 0`;
- *exact,* :math:`x > T_2`: *with* :math:`z = \pi e^{b_0 (g(x) - g(T_2))}`, :math:`\psi = z - 1 + \eta(z)` *and*
  :math:`\phi = \psi (g(x) - g(T_2))`,
  :math:`\tau = \log b_0 - \log \pi + \max_s (- \log(1 + s d_x)) + \log \eta(z)`;
- *on* :math:`J_0`, *exact,* :math:`x = e_0 < r`:
  :math:`\tau = \log b_0 - \log \pi + k + \max_s (- \log(1 + s d_{T_0}))`, :math:`\phi = \psi = 0`; *the count
  of these is* :math:`N_0`;
- *exact otherwise:* :math:`\tau = \log b_0 - \log \pi + \max_s(- \log(1 + s d_x))`, :math:`\phi = \psi = 0`;
- *a range with* :math:`q < T_1`, :math:`q < r`: *with* :math:`\phi_1 = g(\min(T_1, r)) - g(q)` *and*
  :math:`z = e^{- b_0 \phi_1}`, :math:`\tau = \log(1 - e^{-z}) + k`, :math:`\phi = \eta(z) \phi_1`,
  :math:`\psi = 0`;
- *a range with* :math:`p > T_2`, :math:`p > l`: *with* :math:`z = \pi e^{b_0 (g(p) - g(T_2))}`,
  :math:`\tau = - z`, :math:`\phi = z (g(p) - g(T_2))`, :math:`\psi = z`;
- *any other:* :math:`\tau = \phi = \psi = 0`.

*If* :math:`b_0 \sum n \phi \ge N_x`, *the count of the exact rows, and for* :math:`J_0` *also*
:math:`b_0 \sum n \psi \ge s_2 N_0`, *then* :math:`\ell \le \sum n \tau` *for every law with such an* :math:`s`,
:math:`b \ge b_0`, :math:`b \ge s` *and its place in* :math:`J`, *for a density in the unit* :math:`u`. *(On a
strip that ends at* :math:`s_\infty` *the first* :math:`\lambda` *is infinite for* :math:`x = e_0`, *and the other
for* :math:`r_1 = e_0`: *where both are, this says nothing.)*

*Proof.* As :math:`1 / (1 + s v)` is least at :math:`s_1` for :math:`v < 0` and at :math:`s_2` for
:math:`v > 0`, :math:`y(t; s) - y(t'; s) \ge g(t) - g(t')` for :math:`t > t'`, with :math:`-\infty` for the
:math:`y` of an age that is passed. Let :math:`G` stand for such a gap in :math:`y`.
:math:`H(t) = e^{b (y(t) - y(T))}`. As :math:`H(x) - L = H(x) \pi_s` with
:math:`\pi_s = 1 - e^{-b G(x, l)} \ge \pi` for :math:`b \ge b_0`, and :math:`h(x) = b H(x) / (1 + s d_x)`.

*Exact,* :math:`x \le T`. :math:`\log H(x) = - b G(T, x)`. If :math:`r = \infty` the row adds at most
:math:`\log b - \log(1 + s d_x) - b G(T, x)`. If :math:`r \ge T`, :math:`R - L \ge 1 - L \ge \pi_s`, and if
:math:`r < T`, :math:`R - L \ge R \pi_s` with :math:`R = e^{- b G(T, r)} \le 1`. As
:math:`1 - e^{-v} \ge (1 - 1 / e) v` for :math:`v \le 1`,
:math:`- \log(1 - e^{-(R - L)}) \le k - \log \pi + b G(T, \min(T, r))`. So in all three cases it adds at most
:math:`\log b - \log \pi + k' - \log(1 + s d_x) - b G(r_T, x)`, with :math:`r_T = \min(T, r)` and :math:`k' = k`
or 0. For :math:`T \ge T_1`, :math:`G(r_T, x) \ge g(r_1) - g(x)`. For :math:`d_x < 0`,
:math:`- \log(1 + s d_x) = - s\, y(x; s)`, and, as :math:`b \ge s` and :math:`y(r_T; s) \ge y(r_1; s)`,

.. math::

    - s\, y(x) - b G(r_T, x) = - (b - s) G(r_T, x) - s\, y(r_T) \le - (b - s) \phi - s\, y(r_1; s) \le - b \phi + s \left( g(r_1) - g(x) - y(r_1; s) \right) ,

and :math:`g(r_1) - y(r_1; s) \le \max(y(r_1; s_1) - y(r_1; s_2), 0)`; the bracket is at least 0, so :math:`s_2`
can stand for :math:`s`.

*Exact,* :math:`x \ge T`. Let :math:`\xi = H(x) - L = \pi_s H(x)`. The row adds
:math:`\log b - \log(1 + s d_x) - \log \pi_s + \log \xi - \xi - \log(1 - e^{-(R - L)})`, and as
:math:`R - L \ge \xi` the last three are at most :math:`\log(\xi / (e^\xi - 1)) = \log \eta(\xi)`, which is at
most 0 and falls in :math:`\xi`. For :math:`x > T_2 \ge T`, :math:`\xi \ge z`. An :math:`x` in :math:`J` is
before or after :math:`T`; both bounds are at most :math:`\log b - \log \pi + \max(- \log(1 + s d_x))`, and
:math:`k` more in the first if :math:`r < \infty`. (That :math:`k` is not needed: if :math:`x \le T` then
:math:`\xi = H(x) - L \le 1`, and the row adds the same as in this case, as nothing in it used :math:`x \ge T`.)

*Ranges.* By Theorem 11e (a) the chance is at most :math:`(1 - e^{-Q}) / (1 - e^{-R})` and at most
:math:`e^{-(P - L)}`. For :math:`q < T`: if :math:`r \ge T` the first is at most
:math:`(1 - e^{-Q}) / (1 - 1 / e)`; if :math:`r < T`, :math:`Q = \rho R` with :math:`\rho = e^{-b G(r, q)}`, and
the log of :math:`(1 - e^{-\rho R}) / (1 - e^{-R})` has the slope :math:`(\eta(\rho R) - \eta(R)) / R \ge 0` in
:math:`R`, so that it is at most its value at :math:`R = 1`. In both cases :math:`(1 - e^{-z'}) / (1 - 1 / e)`
with :math:`z' = e^{-b G(r_T, q)} \le e^{-b \phi_1}`. For :math:`p > T`,
:math:`P - L = \pi_s H(p) \ge \pi e^{b G(p, T_2)}`.

*All* :math:`b \ge b_0`. Put :math:`b` for :math:`b_0` in the numbers :math:`\tau`, but for :math:`\pi`, which
can stay: that is what was shown. The slope of :math:`\log b` is at most :math:`1 / b_0`. The others fall in
:math:`b` at least as fast as :math:`\phi`: with :math:`z = \pi e^{b G}`, :math:`- \log \eta(z)` has the slope
:math:`(z - 1 + \eta(z)) G` and :math:`z` the slope :math:`z G`, which both grow with :math:`b`; and with
:math:`z = e^{-b \phi_1}`, :math:`- \log(1 - e^{-z})` has the slope :math:`\eta(z) \phi_1`, which grows as
:math:`z` falls. So the sum has a slope of at most :math:`N_x / b_0 - \sum n \phi \le 0` for :math:`b \ge b_0`.

*The places* :math:`J_0`. Let :math:`j = y(T_0) - y(T) \ge 0`. A row with :math:`x = e_0 < r` has
:math:`r \ge T_0`. If :math:`x \le T`, by the line above it adds at most
:math:`\log b - \log \pi + k - (b - s) G(T, x) - s\, y(T)`; if :math:`x > T`, at most
:math:`\log b - \log \pi - s\, y(x)`, and :math:`y(x) \ge y(T)`. So at most
:math:`\log b - \log \pi + k - \log(1 + s d_{T_0}) + s j`. Each row after :math:`T_0` has a gap to :math:`T` of
:math:`j` more than to :math:`T_0`, and adds at least :math:`b j \psi` less, as the slopes above grow with the
gap. So :math:`\ell \le \sum n \tau + j (s_2 N_0 - b_0 \sum n \psi)`, with :math:`\tau` at :math:`b`, and the
last is at most 0. :math:`\blacksquare`

The places :math:`J_0` and finitely many :math:`J`, the last with :math:`T_2 = \infty`, are all. So the greatest
of their sums is a ceiling for the strip :math:`s_1 \le s \le s_2` and every :math:`b \ge b_0`.

**Theorem 11g.** *(The corner.) Take the laws with* :math:`0 \le s \le s_2` *and* :math:`0 < b \le b_0`. *(a)
and (b) are for ages that the offset does not reach for these* :math:`s`; *in (c) it can reach some. A term whose
count is 0 is 0:* :math:`0 \log 0 = 0`.

*(a) An exact row with* :math:`l = -\infty` *adds at most* :math:`\log b_0 - \log(1 + s d_x)`, *and 1 less if*
:math:`r = \infty`; *one with* :math:`l > -\infty` *at most*
:math:`\log(1 / (y(x; s) - y(l; s)) + b_0) - \log(1 + s d_x)`; *a range with* :math:`l = -\infty < p` *and*
:math:`q < \infty` *at most* :math:`\log(e^{b_0 (y(q; s) - y(p; s))} - 1)`, *and every range at most 0. So*
:math:`\ell` *is at most the sum of* :math:`n` *times these. If an exact row, or a range with*
:math:`p > -\infty` *and* :math:`q < \infty`, *has* :math:`l = -\infty`, :math:`\ell \to -\infty` *as*
:math:`b_0 \to 0` *and* :math:`s_2 \to 0`. *(Not so for a unit still running,* :math:`q = \infty`: *beside one
found failed,* :math:`\ell` *stays above a number.)*

*(b) If there is no such row, let* :math:`\kappa` *be the hazard's own multiplier,*
:math:`H = \kappa\, e^{b y} / b`. *Then* :math:`H(t) \ge \kappa\, e^{- b_0 \max(-y(t; s), 0)} / b_0`. *If
ranges* :math:`(-\infty, -\infty, q, \infty)` *of the count* :math:`n_1` *and units*
:math:`(-\infty, p, \infty, \infty)` *of the count* :math:`n_2` *are among the rows,* :math:`|y| \le \bar y` *at
all these* :math:`q` *and* :math:`p`, *and* :math:`0 \le \vartheta < 1`, *they add together at most*

.. math::

    n_1 \log \frac{n_1}{n_1 + n_3} + n_3 \log \frac{n_3}{n_1 + n_3} - \vartheta \sum n H(p) , \qquad n_3 = (1 - \vartheta) n_2 e^{- 2 b_0 \bar y} ,

*the sum being over the units of* :math:`n_2`.

*(c) If there is no such row, a cell* :math:`0 \le s \le s_2`, :math:`s \le b \le b_0`, *with*
:math:`b = 0` *on it or not, has a ceiling too. Let* :math:`V` *be a set of ages with every age in it that the
offset reaches on the cell. In what follows* :math:`y(t)` *of a start* :math:`t = l` *or an end* :math:`t = q`
*that is in* :math:`V`, *and of an* :math:`x \in V` *in* :math:`c\, y(x)`, *is held at*
:math:`y(t; 0) = d_t`, *and for two ages* :math:`t < t'` *or held ones*

.. math::

    \Delta(t, t') = \frac{e^{b\, y(t')} - e^{b\, y(t)}}{b} , \qquad \text{and its limit } y(t') - y(t) \text{ at } b = 0 .

*Let* :math:`f` *be a number* :math:`E` *and the sum over the rows of* :math:`n` *times*

- *for an exact row*
  :math:`\log \kappa + c\, y(x) - \kappa \Delta(l, x) - \log(1 - e^{- \kappa \Delta(l, r)})`, *the third term
  being left out if* :math:`x \in V`, *or if* :math:`l \in V` *and not* :math:`y(l) < y(x; s)` *all over the
  cell;*
- *for a range with* :math:`l > -\infty`, :math:`p \notin V` *and, if* :math:`l \in V`, :math:`y(l) < y(p)` *all
  over the cell,*
  :math:`- \kappa \Delta(l, p) + \log(1 - e^{- \kappa \Delta(p, q)}) - \log(1 - e^{- \kappa \Delta(l, r)})`;
- *for a unit* :math:`(-\infty, p, \infty, \infty)` *with* :math:`p \notin V`, *still running and watched from
  the start,* :math:`- \vartheta \, \kappa \, e^{- b_0 \max(-y(p; s_2), 0)} / b_0`;
- *0 for every other range,*

*where a log is 0 if its* :math:`q` *or* :math:`r` *is* :math:`\infty`, *and the first term of a range if*
:math:`p = l`. *Either* :math:`\vartheta = 1` *and* :math:`E = 0`, *or* :math:`0 \le \vartheta < 1`, *no*
:math:`q` *of the ranges of* :math:`n_1` *is in* :math:`V`, *and* :math:`E` *is the first two terms of (b), with*
:math:`n_2` *the count of the units of the third kind and* :math:`|y| \le \bar y` *at all these* :math:`q`
*and* :math:`p` *on the cell. Let the proviso of Theorem 11e (b) hold for the rows of the first two kinds, with*
:math:`y` *in the place of* :math:`H`. *Then*

- :math:`\ell \le f` *at* :math:`\kappa = b e^a` *for every law of the cell with* :math:`b > 0` *whose offset is
  before every* :math:`x` *and* :math:`q`, *at every scale;*
- *with* :math:`\kappa = x \, e^{P(\omega)}`, :math:`P` *any plane, this* :math:`f` *is of the kind of Theorem 11d,
  smooth on the whole cell,* :math:`b = 0` *included, and concave in the scale:*
  :math:`\varphi = E + \sum n (P + c\, y(x))` *over the exact rows, and each* :math:`\zeta` *is* :math:`P` *and
  the log of a* :math:`\Delta`, *or of the number that* :math:`\kappa` *is multiplied by in the third kind.*

*So a ceiling of Theorem 11d on* :math:`f` *is one on* :math:`\ell` *for all these laws.*

*Proof.* (a) With :math:`l = -\infty` an exact row adds
:math:`\log b - \log(1 + s d_x) + \log H(x) - H(x) - \log(1 - e^{-R})`, where :math:`\log H - H \le -1`, and
:math:`\log H(x) - H(x) - \log(1 - e^{-R}) \le \log \eta(H(x)) \le 0` if :math:`r < \infty`. With
:math:`l > -\infty` it is as in Theorem 11f, :math:`\log b - \log(1 + s d_x) - \log(1 - e^{-b G})` and at most 0
more; and :math:`v / (1 - e^{-v}) \le 1 + v` at :math:`v = b G`. For the range put :math:`Q = (1 + \epsilon) P`,
:math:`\epsilon = e^{b (y(q) - y(p))} - 1`. As :math:`R \ge Q` its chance is at most
:math:`(e^{-P} - e^{-Q}) / (1 - e^{-Q}) \le \epsilon P e^{-P} / (1 - e^{-P}) = \epsilon\, \eta(P) \le \epsilon`.
(b) :math:`e^{b y} / b` is at least :math:`e^{- b_0 \max(-y, 0)} / b_0` for :math:`b \le b_0`. For the second,
let :math:`H_1` be the greatest :math:`H(q)`. Every :math:`H(p) \ge e^{-2 b_0 \bar y} H_1`. So the ranges and
the share :math:`1 - \vartheta` of the others add at most :math:`n_1 \log(1 - e^{-H_1}) - n_3 H_1`, which is
greatest at :math:`e^{-H_1} = n_3 / (n_1 + n_3)`. (c) Let :math:`b > 0` and :math:`\kappa = b e^a`. Then
:math:`e^a (e^{b\, y(t')} - e^{b\, y(t)}) = \kappa \Delta(t, t')`, so the first two kinds are the rows of
Theorem 11e (b) after its changes, with :math:`s_1 = 0` and
:math:`\log h(x) = \log \kappa + c\, y(x; s)`, and they are at least what the rows add. What a range adds is the
log of a chance, so at most 0, and it can be left out. No exact row has :math:`l = -\infty`, and a range with
:math:`l = -\infty < p` has :math:`q = r = \infty`. It adds :math:`- H(p)`, and by (b), as
:math:`y(p; s) \ge y(p; s_2)`, :math:`H(p) \ge \kappa \, e^{- b_0 \max(-y(p; s_2), 0)} / b_0`. That is the third
kind with :math:`\vartheta = 1`. With :math:`\vartheta < 1` these units and the ranges of :math:`n_1` add
together at most :math:`E - \vartheta \sum n H(p)`, by (b). For the second part,

.. math::

    \Delta(t, t') = e^{b\, y(t')} \, (y(t') - y(t)) \, g \left( b\, (y(t') - y(t)) \right) , \qquad g(w) = \frac{1 - e^{-w}}{w} , \quad g(0) = 1 ,

and :math:`g` is the sum of a power series, and above 0. So :math:`\log \Delta` has all its derivatives in
:math:`b` and the two :math:`y` where :math:`y(t) < y(t')`, and that holds all over the cell for every stretch
that is not left out: by what is asked of :math:`l \in V`, and as :math:`y(q; s) \le d_q`. The :math:`y` of an age
that the offset does not reach has all its derivatives in :math:`s`, at :math:`s = 0` too, and a held one does
not move. In :math:`x` the terms with :math:`- \kappa` are linear, and the others bend as the list before Theorem
11e says, with :math:`z_1 \le z_2` as there, since :math:`\Delta` is greater for a longer stretch, also at
:math:`b = 0`. :math:`\blacksquare`

The best law rests on (c) where every unit that failed at a known age, or between two, entered late: there (a)
does not take :math:`\ell` to :math:`-\infty`.

**Theorem 11h.** *(The best.) (a) Let the strips* :math:`[s^{k - 1}, s^k]` *cover* :math:`[0, s_\infty]`, *and
let each have a* :math:`b^k` *so that* :math:`\ell \le M` *on it for every* :math:`b \ge b^k` *and every scale
(Theorem 11f), and finitely many cells on which* :math:`\ell \le M` *for every scale (Theorems 11d, 11e and 11g)
and which cover its points with* :math:`c \ge 0` *and* :math:`b < b^k`. *Then no Weibull with an offset and a
shape of 1 or more has* :math:`\ell > M`. *If one of them has* :math:`\ell \ge M - \epsilon`, *none is above it
by more than* :math:`\epsilon`. *The laws meant are those under which every window has a chance: the offset is
before every* :math:`r`. *Under any other law some unit could not have been seen at all, and such a law has no
likelihood for these data.*

*(b) These laws are limits of such Weibulls, so if one of them has* :math:`\ell \ge M - \epsilon` *there are
Weibulls as close to that as one likes, and none above it by more than* :math:`\epsilon`:

- *the Gumbel* :math:`H = e^{a + b d}`, :math:`b > 0`, *as* :math:`s \to 0`;
- *if no exact row has* :math:`x = r = e_0`, *and no range* :math:`q = e_0 < r`, *the Exponential from*
  :math:`e_0` *on,* :math:`H = \kappa (t - e_0)_+`, *as* :math:`s \to s_\infty` *with* :math:`\beta = 1`. *There
  a range with* :math:`q = r = e_0` *adds 0;*
- *if* :math:`r < \infty` *for every exact row and every range with* :math:`q < r`, *as the scale runs off,*
  :math:`a \to -\infty`: *the law that gives an age in* :math:`(l, r]` *the density* :math:`E' / (E(r) - E(l))`,
  *where* :math:`E = (t - \gamma)_+^\beta` *with* :math:`\gamma < e_0` *and* :math:`\beta \ge 1`, *a power, which
  is level from the offset on for* :math:`\beta = 1`; *or* :math:`E = e^{b d}`, :math:`b > 0`, *growth by the
  same factor over equal times; or, if* :math:`l > -\infty` *for every row with* :math:`r < \infty`,
  :math:`E = t`, *level all over, which is the power with* :math:`\beta = 1` *and an offset before all the
  ages. There units still running without a window's end add 0.*

*Proof.* (a) Every Weibull with :math:`\gamma < e_0` and :math:`\beta \ge 1` is a point
:math:`0 < s < s_\infty`, :math:`c \ge 0` with a scale; one with :math:`\gamma \ge e_0` under which every window
has a chance has :math:`\ell = -\infty`, or is a limit of these. The chance of a window is
:math:`e^{-L} - e^{-R}`, which is 0 exactly where :math:`R = 0`, so where :math:`\gamma \ge r`. (b) At a held
:math:`a` and :math:`b > 0`, every :math:`H(t)` and :math:`\log h(t)` is continuous in :math:`s` at 0. With
:math:`\beta = 1`,
:math:`H(t) = (t - \gamma)_+ / \alpha` and :math:`h = 1 / \alpha` are continuous in :math:`\gamma` at
:math:`e_0`; a range with :math:`q = r = e_0` has a chance of 1 in its window once the offset is past its
:math:`p`. (If a range ends at :math:`e_0` and its window later, and no exact row has :math:`x = r = e_0`, the
limit is :math:`-\infty`, and that law is not among the best.) With :math:`H = e^a E` and :math:`a \to -\infty`,
:math:`(e^{-P} - e^{-Q}) / (e^{-L} - e^{-R}) \to (E(q) - E(p)) / (E(r) - E(l))` if :math:`r < \infty`, likewise
for a density, and :math:`e^{-(P - L)} \to 1`. For :math:`E = t` take :math:`\beta = 1` and an offset before all
the ages. :math:`\blacksquare`

*In the program.* The level of a law is worked out with an allowance for rounding, and so is every ceiling. A
first set of strips and cells is cut until (a) holds with :math:`M` at most :math:`8 \cdot 10^{-7}` above the
law that a search has found; if a higher law turns up on the way the walk starts again from that. The search
settles nothing, and a fit is said to be the best only by the ceilings. Theorem 11d takes the second derivatives
into account, so that about a peak a whole cell has a ceiling of about the peak's height, and the cutting ends.
The most cells are needed where sharp laws of many offsets and large shapes are nearly as likely as the best: with few rows, and
failures just before the end of their windows. If the work allowed is not enough, that is said, and nothing else.

*What is not covered.* Shapes below 1: for the data of Theorem 5, as where the first known age is that of an exact
failure and no range ends by then, the likelihood has no upper limit there; else nothing is said of them. How many
peaks there are. Rows that one age explains, if none is exact and that age is an end of one of them. Exact
failures at :math:`e_0` in windows that end there, if they are not more than the units found failed by then
(:math:`n_e \le n_h` in Theorem 11c (c)). And data that take more work than is allowed.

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

*The fit in hand.* At a share of 1, Theorem 18 (c), with :math:`\max U` from P.Theorem 6, or (a)
with P.Theorem 6 for the life. Without any covariates, the bound for a distribution with a limited
share, whose proof is not on this page. With covariates in both, a numeric covariate, or a
LogLogistic, nothing is proven.

Which likelihood, and which edges
---------------------------------

Each theorem is about the likelihood that its section writes down, with every parameter free but for
those it names. A claim is made of a fit only where the fit has that likelihood:

- *A family* is known by its class: a user's own law under the same name is another one.
- *Offsets* (Theorems 2 to 11b): no parameter held, no limited share, no zeros, no truncation but as
  Theorems 2, 5, 8a, 11a and 11b say (and of 11a a fit claims nothing on data with both late entry and ranges, as Theorem 11b does not know
  the peaks there). A hazard ratio is allowed as in Theorem 1 for a Weibull, and for a LogNormal and
  LogLogistic from 1 on without units found failed, where a failure is one failure and :math:`r - 1`
  running units; not for the others. Theorem 11a is claimed of a Weibull alone, and of the
  shapes that it names. A best answer of *all* offset Weibulls is claimed only by Theorem 11b (b), where a
  unit is known to have failed before any failure at a known age.
- *Mixtures* (Theorems 12 to 16): no truncation, every part free.
- *A cured share* (Theorems 17 and 18): the share free and without covariates, no penalty, every
  coefficient of the life free or held at 0, and none of its parameters held.
- Counts and weights are the :math:`n_i`, whole or not.

A best answer is said to exist only against the height of each edge as a formula: the Normal's
likelihood at :math:`\gamma \to -\infty` in Theorem 3, minus infinity in Theorems 2 and 17, the
best Exponential with an offset and the best Gumbel in Theorem 11a, and in
Theorem 12 a bound at both ends of the range. None of them is the best that a search found, but for two in
Theorem 11a, which are the best that Newton's method finds, each with a proven bound on how far below the
best it can be: the Gumbel, by Theorem 11's :math:`f^2 / (2 m)`, and the Exponential on units found failed and intervals, a
fit, by Theorem 2a or P.Theorem 6.

Rounding
--------

Theorems 2a, 4, 8 to 12, with 8a to 11b, and the slope and height of a Gamma or InverseGaussian use numbers that
are worked out by a computer. (So does the best Exponential of Theorem 11a on units found failed and intervals: its height, its
slopes, and with them the :math:`\rho` of P.Theorem 6.) Each is enclosed: every step gives a range that holds the exact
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

**Not proven:** Theorem 16 allows for rounding by 64 units in the last place of the sizes of the terms. The uses of P.Theorem 6
in Theorem 2, for the fit of an Exponential, Rayleigh or Gompertz with an offset itself, and in Theorem 18 take it that no slope is off by more than
:math:`\rho = \eta / (4 d)`, some 1e-5 standard errors. Both are allowances and not bounds.

What is not proven here
-----------------------

- Whether a mixture of a one-parameter family has a best answer, where Theorem 12 (b) does not
  show it; and a mixture without exact failures of the other families.
- An InverseGaussian with exactly a third of the failures at the first age; a Rayleigh with
  truncation, intervals or units found failed; a Gamma or InverseGaussian with an offset and
  censored rows; intervals and truncation with an offset for a LogNormal and LogLogistic, and for a Weibull a window's
  end, and intervals or units found failed together with late entry; a mixture with
  truncation, and intervals in Theorem 16.
- The most peaks that a Gamma or InverseGaussian with an offset can have, a mixture of Poissons, and
  a model with a cured share.
- That the number of peaks on given data is finite, for a mixture, a cured share, and an offset that
  passes the age of a running unit.
- A cured share with covariates on it as well as on the life, or with a covariate that is a number;
  a best share of 1 for a Weibull or LogLogistic; and zero inflation of a Gamma.
