:orphan:

Proofs: Additive and Excess Hazards, Spreads on Covariates, Lives on a Line
===========================================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

What is proven of the additive hazards models, of ``ExcessHazard``, of
``Distributional`` with covariates on the spread, and of ``AcceleratedLife`` with
a life that is a line in the stress, for maximum likelihood, in the four parts of :doc:`../Proofs That a Fit Has a
Solution`: existence, the number of peaks, convergence, and the fit in hand.

Additive hazards: the model and the data
----------------------------------------

There are :math:`N` rows. Row :math:`i` has the weight :math:`n_i > 0`, the
covariates :math:`Z_i \in \mathbb{R}^p` and a time :math:`x_i > 0`, at which its
unit failed (:math:`i \in F`) or was still running. Every unit was watched from
0. *This part covers no other rows*: units found failed, intervals, late entry
and windows are not in it. At least one unit failed. No combination of the
covariates is 0 in every row (a column that is one of others is left out of the
fit, and its coefficient reported as such).

The baseline has the hazard :math:`h_0 > 0` and the cumulative hazard
:math:`H_0 > 0`, which depend on the parameters :math:`\theta \in \Theta`. With
:math:`e_i = \beta' Z_i` the unit's own are

.. math::

    h_i = h_0(x_i) + e_i , \qquad H_i = H_0(x_i) + x_i e_i .

The *support* is the set of :math:`(\theta, \beta)` with :math:`h_i \ge 0` and
:math:`H_i \ge 0` in every row. On it

.. math::

    \ell(\theta, \beta) = \sum_{i \in F} n_i \log h_i - \sum_i n_i H_i ,

which is :math:`-\infty` where a failure has :math:`h_i = 0`. The support is
closed in :math:`\Theta \times \mathbb{R}^p`, and :math:`\ell` is continuous on
it as a function with values in :math:`[-\infty, \infty)`. It is finite
somewhere (:math:`\beta = 0`).

A fit with a parameter held at a value, or with covariates measured from their means, is of
another model, and the theorems below are not claimed for it. Weights are the
:math:`n_i`.

Baselines of a place and a spread are written with :math:`y`, the log of the
time (Weibull, LogNormal, LogLogistic) or the time (Gumbel, Normal, Logistic),
as

.. math::

    H_0(x) = G(s (y - m)) , \qquad h_0(x) = s \, g(s (y - m)) \, J(x) ,
    \qquad g = G' ,

with :math:`m \in \mathbb{R}` and :math:`s > 0`; :math:`J` is :math:`1 / x` or 1.
Only these facts of :math:`G` are used:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Baseline
     - :math:`G(z)`
     - Facts
   * - Weibull, Gumbel
     - :math:`e^z`
     - :math:`g = G`
   * - LogLogistic, Logistic
     - :math:`\log(1 + e^z)`
     - :math:`g \le 1`; :math:`\log g(z) \le z`; :math:`G(z) \ge z`
   * - LogNormal, Normal
     - :math:`-\log \Phi(-z)`
     - :math:`g(z) \le 1 + \max(z, 0)`; :math:`\log g(z) \le -z^2 / 2` for
       :math:`z \le 0`; :math:`G(z) \ge z^2 / 2` for :math:`z \ge 0`

In each :math:`g` is positive and rises with :math:`z`. (Normal:
:math:`g = \varphi / \Phi(-z)`. Its slope :math:`g (g - z)` is between 0 and 1,
and :math:`g(0) = \sqrt{2 / \pi} < 1`: the first fact. For :math:`z \le 0`,
:math:`\Phi(-z) \ge 1/2` and :math:`2 \varphi(0) < 1`: the second. The third is
:math:`\Phi(-z) \le e^{-z^2 / 2}`.)

When there is no highest point
------------------------------

**Theorem A1.** *Let* :math:`A` *be a time at which some unit was seen. Call the
units seen after* :math:`A` *late. Suppose that*

1. *for every time* :math:`r > A` *at which a unit was seen there is a*
   :math:`u_r \in \mathbb{R}^p` *with* :math:`u_r' Z_i = -1` *for the units seen
   at* :math:`r` *and* :math:`u_r' Z_i = 0` *for every other unit;*
2. *there is a* :math:`d \in \mathbb{R}^p` *with* :math:`d' Z_i \ge 0` *for every
   unit but, it may be, those seen at* :math:`A`. *A unit with* :math:`d' Z_i > 0` *is helped;*
3. *some unit failed at* :math:`A` *or later, and every failure before*
   :math:`A` *is helped.*

*Then* :math:`\ell` *has no upper limit, for a Weibull, Gumbel, Normal or Logistic
baseline whatever the late times are, for a LogLogistic if they are below*
:math:`e A`, *and for a LogNormal if they are below* :math:`e^2 A`.

*Proof.* Let :math:`s \to \infty` with :math:`m = y(A)`. By the table
:math:`H_0(x) \to 0` and :math:`h_0(x) \to 0` for :math:`x < A`,
:math:`H_0(A) = G(0)` stays put and :math:`h_0(A) \to \infty`, and
:math:`H_0(x) \to \infty` for :math:`x > A`. Take

.. math::

    \beta = d + \sum_{r > A} \frac{H_0(r)}{r} \, u_r .

*A late unit*, seen at :math:`r`, has :math:`e_i = d' Z_i - H_0(r) / r` by 1. So
:math:`H_i = r \, d' Z_i \ge 0` stays put, and

.. math::

    h_i = \left( \frac{r h_0(r)}{H_0(r)} - 1 \right) \frac{H_0(r)}{r} + d' Z_i .

With :math:`z = s (y(r) - y(A)) \to \infty`,
:math:`r h_0(r) / H_0(r) = r J(r) \, s \, g(z) / G(z)`. For the Weibull and Gumbel
that is :math:`r J(r) s \to \infty`. For the logistic law
:math:`z g(z) / G(z) \to 1`, and for the normal one it tends to 2, so the limit is
:math:`\kappa \, r J(r) / (y(r) - y(A))` with :math:`\kappa` of 1 or 2. On the age
itself that is :math:`\kappa r / (r - A) > 1`. On the log age it is
:math:`\kappa / \log(r / A)`, above 1 where :math:`r < e^{\kappa} A`. So
:math:`h_i \to \infty`.

*A unit seen at* :math:`A` has :math:`H_i \to G(0) + A \, d' Z_i`. Take a small enough
multiple of :math:`d` in its place, which changes no sign: then that is above 0, whatever
the sign of :math:`d' Z_i`, and :math:`h_i \to \infty`. *Any other unit* has
:math:`e_i = d' Z_i \ge 0`: it is in the support, and :math:`H_i` has a finite limit. A failure at :math:`A` has
:math:`h_i = h_0(A) + d' Z_i \to \infty`. A failure before :math:`A` has
:math:`h_i \ge d' Z_i > 0` by 3.

So every row's part of :math:`\ell` is bounded below, and that of the failures at
:math:`A` or later, of which there is one, goes to :math:`\infty`.
:math:`\blacksquare`

With :math:`A` the last failure of all, the late units are those that outlived it.
With no late units, condition 1 asks nothing. This is the case "no unit outlived
the last failure, and some coefficients add to the hazard of every failure before
it and take from none".

**Theorem A2.** (the baseline gathers at an earlier failure, and some failures
lose) *Let 1 and 2 of Theorem A1 hold, and let the baseline be a Weibull or a
Gumbel. Let* :math:`P` *be the failures before* :math:`A` *that are not helped,
and* :math:`L` *the late failures, not both empty. If*

.. math::

    \sum_{i \in L} n_i \left[ y(x_i) - y(A) \right] \;\ge\;
    \sum_{i \in P} n_i \left[ y(A) - y(x_i) \right] ,

*then* :math:`\ell` *has no upper limit.*

*Proof.* Take the same path. For a failure in :math:`P`, :math:`e_i = 0` and
:math:`\log h_i = s (y(x_i) - y(A)) + \log s + \log J(x_i)`. For one in
:math:`L`, with :math:`z = s (y(r) - y(A))`,

.. math::

    h_i = \left( s J(r) - \tfrac{1}{r} \right) e^z + d' Z_i ,
    \qquad \log h_i = z + \log s + O(1) .

A failure at :math:`A` adds at least :math:`n_i \log s + O(1)`, a helped one
before it at least a constant, and every :math:`H_i` has a finite limit. So
:math:`\ell` is at least :math:`s` times the left side less the right side of the
condition, plus :math:`\log s` times a weight that is above 0, plus
:math:`O(1)`. :math:`\blacksquare`

*Example.* Failures at 4 and 5 with :math:`Z = 0`, and three at 20 with
:math:`Z = 1`. Take :math:`A = 5`, :math:`u_{20} = -1` and :math:`d = 0`. The
failure at 4 is not helped. For a Weibull :math:`3 \log 4 \ge \log(5 / 4)`: there
is no highest point.

**More baselines.** Of the baseline, the proof of Theorem A1 uses only a path of its
parameters along which

(i) :math:`h_0(x) \to 0` and :math:`H_0(x) \to 0` for :math:`x < A`;

(ii) :math:`H_0(A)` has a finite limit :math:`H^* > 0`, and
:math:`h_0(A) \to \infty`;

(iii) for :math:`r > A`, below some :math:`\varrho A`, :math:`H_0(r) \to \infty` and
:math:`\liminf r h_0(r) / H_0(r) > 1`.

**Lemma A1.** *With (i) and (ii), and* :math:`H_0(r) \to \infty`, *(iii) holds at* :math:`r` *if the hazard rises
from* :math:`A` *to* :math:`r`. *It does so for a law with a log-concave density.*

*Proof.* If it rises, :math:`H_0(r) - H_0(A) \le (r - A) h_0(r)`, so
:math:`r h_0(r) / H_0(r) \ge \frac{r}{r - A} (1 - H_0(A) / H_0(r)) \to \frac{r}{r - A}
> 1`. For a log-concave density :math:`f`, :math:`f(x) / \int_0^\infty f(x + v) dv` rises
with :math:`x`, as each :math:`f(x + v) / f(x)` falls. :math:`\blacksquare`

These have such a path, each with :math:`\varrho = \infty` unless said:

- *Gompertz*, :math:`H_0(x) = H^* (e^{sx} - 1) / (e^{sA} - 1)`, :math:`s \to \infty`: (i)
  and (ii) are read off, and the hazard rises.
- *GumbelLEV*, place :math:`A`, :math:`s \to \infty`: with :math:`z = s (x - A)` the
  survival is :math:`1 - \exp(-e^{-z})`, which is constant at :math:`A`, and tends to 1
  before it and to 0 after. The hazard is :math:`s e^{-z} / (\exp(e^{-z}) - 1)`: of the
  order of :math:`s` at :math:`A`, and going to 0 before it. The density is log-concave.
- *Gamma*, shape :math:`a \to \infty`, mean :math:`A`; and *Beta*, :math:`(A \nu, (1 - A)
  \nu)`, :math:`\nu \to \infty`. Both have the mean :math:`A` and a variance that goes to
  0, so the survival tends to 1 before :math:`A` and to 0 after (Chebyshev), and to one
  half at it (a central limit theorem). By Stirling's formula the density at :math:`A` is of the order of
  :math:`\sqrt a` or :math:`\sqrt \nu`, and at another :math:`x` that times
  :math:`e^{-a I(x / A)}` or :math:`e^{-\nu I'}`, with :math:`I' > 0` the relative entropy
  of the chances :math:`A` and :math:`x`. Both densities are log-concave once the
  parameters are above 1.
- *BirnbaumSaunders*, median :math:`A`, :math:`\alpha \to 0`: :math:`H_0(x) = G(\xi(x) /
  \alpha)` with the normal :math:`G` and :math:`\xi = \sqrt{x / A} - \sqrt{A / x}`, which
  rises. (i) and (ii) are as for the Normal, and as :math:`z g(z) / G(z) \to 2`,
  :math:`r h_0(r) / H_0(r) \to 2 r \xi'(r) / \xi(r) = (r + A) / (r - A) > 1`.
- *InverseGaussian*, mean :math:`A`, :math:`\lambda \to \infty`: the mean and the variance
  give the survival's limits as above, and one half at :math:`A` by its distribution
  function, :math:`\Phi(0) + e^{2 \lambda / A} \Phi(-2 \sqrt{\lambda / A})`. The log of the density
  is :math:`-\lambda \psi(x) - \tfrac32 \log x + \tfrac12 \log \lambda` and a constant, with
  :math:`\psi = (x - A)^2 / (2 A^2 x)`, convex. From :math:`r > A` on it falls at least at the
  rate :math:`\lambda \psi'(r)`, so :math:`h_0(r) \ge \lambda \psi'(r)`. And the survival is at
  least the integral of the density over a short stretch after :math:`r`, so
  :math:`\limsup H_0(r) / \lambda \le \psi(r)`. So the limit in (iii) is at least
  :math:`r \psi'(r) / \psi(r) = (r + A) / (r - A)`.
- *ExpoWeibull* with :math:`\mu = 1` and *GeneralizedGamma* with :math:`Q = 1` are Weibulls,
  and *GeneralizedF* with :math:`Q = 0` and :math:`P = 1` is a LogLogistic: their paths, with
  its :math:`\varrho = e`.

So Theorem A1 holds for them, and Theorem A2 for a Gompertz, whose :math:`\log h_0(x)` on
this path is :math:`s (x - A) + \log s + O(1)`, with :math:`y` the time.

**Units found failed, intervals and windows.** Let now :math:`A` be the last failure at a
known time, and let a row say that its unit was still running at :math:`l_i \ge 0` and had
failed by :math:`b_i \le \infty`, perhaps given that it failed in a window from
:math:`l_i'` to :math:`b_i'`. Call every :math:`l` and :math:`l'` above 0, and every known
failure's time above 0, *alive*, and every finite :math:`b` and :math:`b'` *dead*. The support asks
:math:`H_i \ge 0` at all of them and :math:`h_i \ge 0` at the :math:`l_i` and
:math:`b_i` at which the unit was looked at.

A Normal, Gumbel, Logistic or GumbelLEV baseline starts below 0. With one of these a unit can have failed at 0,
or have been looked at then: a unit *seen at 0*. There :math:`H_i = H_0(0)`, whatever :math:`\beta` is, and
:math:`h_i = h_0(0) + \beta' Z_i`. No time is below 0, :math:`A` and every dead time are above 0.

**Theorem A11.** *Let the baseline have (i) to (iii). Suppose that*

1. *for each alive time* :math:`r > A`, *below* :math:`\varrho A`, *there is a*
   :math:`u_r` *with* :math:`u_r' Z = -1` *at the units alive at* :math:`r` *and 0 at
   every other alive time; at a dead time* :math:`b < r`, :math:`u_r' Z \ge 0`; *at one*
   :math:`b \ge r`, :math:`u_r' Z \ge -1`; *and the negative ones among the*
   :math:`u_r' Z` *of a dead time add to no less than -1. A dead time at which one is
   negative is below* :math:`\varrho A`. *At a unit seen at 0,* :math:`u_r' Z \ge 0`;
2. *some* :math:`d` *has* :math:`d' Z \ge 0` *at every alive time but* :math:`A` *and at every unit seen at 0, and*
   :math:`d' Z > 0` *at every failure before* :math:`A`, *one at 0 included, and at every dead time that is
   before* :math:`A`, *or at which some* :math:`u_r' Z = -1` *with* :math:`r = b`, *but for the dead times at which
   some* :math:`u_r' Z > 0`. *Of the other dead times nothing is asked.*

*Then* :math:`\ell` *has no upper limit.*

*Proof.* Put a small enough multiple of :math:`d` in its place, so that
:math:`H^* + A d' Z > 0` at the units seen at :math:`A`: no sign changes. Let
:math:`\gamma(x) = H_0(x) / x`, and take :math:`\beta = d + \sum_r
\gamma(r) u_r` along the path. At an alive time :math:`t` the limit of :math:`H_i` is
:math:`t d' Z` for :math:`t \ne A` and :math:`H^* + A d' Z` for :math:`t = A`, as in Theorem
A1, and failures at :math:`A` have :math:`h_i \to \infty`.

*A unit seen at 0* has :math:`H_i = H_0(0) \to 0` by (i), and :math:`h_i \ge d' Z + \sum_r \gamma(r) u_r' Z \ge d' Z`,
which is at least 0, and above 0 at a failure.

*At a dead time* :math:`b`, :math:`H_i(b) = b \, [\gamma(b) + d' Z + \sum_r \gamma(r) u_r'
Z]`. If :math:`b \le A` every :math:`u_r' Z \ge 0`. So :math:`H_i(b)` tends to
:math:`\infty`, and :math:`h_i(b)` with it, if one of them is above 0, or else to :math:`b d' Z > 0`, or for :math:`b = A` to :math:`H^* + A d' Z > 0`.
Let :math:`b > A`. By (iii) there is a :math:`\kappa > 1` with :math:`x h_0(x) / H_0(x) \ge
\kappa` from the first late :math:`r` to :math:`b`, from some point of the path on (it is
enough here that the bounds behind (iii) hold evenly there, as those above do). As
:math:`\gamma'(x) = (x h_0(x) / H_0(x) - 1) \gamma(x) / x`, :math:`\gamma(b) \ge (b /
r)^{\kappa - 1} \gamma(r)` for :math:`r < b`. If the unit has :math:`u_b' Z = -1`, no other
is negative, and :math:`H_i(b)` tends to :math:`b d' Z > 0` or to :math:`\infty`. Else let
:math:`\eta < 1` be minus its :math:`u_b' Z` (0 if there is none, or if it is above 0). The others that are
negative take at most :math:`(1 - \eta) (r / b)^{\kappa - 1} \gamma(b)`, with :math:`r < b`
the last of them, so :math:`H_i(b) \ge b (1 - \eta) (1 - (r / b)^{\kappa - 1}) \gamma(b) \to
\infty`, whatever :math:`d' Z` is, as that stays put. The hazard there is at least
:math:`(\kappa - 1) \gamma(b) + d' Z`, which goes to :math:`\infty`, or is not below 0 where the baseline is cancelled. (If none is
negative, that :math:`H_0(b) \to \infty` is all that is needed: the hazard is then at least
:math:`h_0(b) + d' Z`, and :math:`b \, h_0(b) / H_0(b)` has a limit above 0, so that goes to
:math:`\infty` too.)

*So every row's chance has a limit above 0.* It is :math:`e^{-H_i(l)} - e^{-H_i(b)}`. That is
plain if :math:`H_i(b) \to \infty` or if there is no :math:`l > 0`. Else :math:`l < b`, both
limits are finite, and the unit is alive at :math:`l`. Then :math:`u_b' Z = 0` by 1, so
:math:`b` is not one of the cancelled times, and :math:`b \le A`, :math:`l < A`. The limits
differ by :math:`(b - l) d' Z > 0`, or by that and :math:`H^*`. A window divides by a chance
that is at most 1, and has a limit above 0 for the same reason: that raises the row. The
failures at :math:`A` go to :math:`\infty`, and nothing goes to :math:`-\infty`.
:math:`\blacksquare`

The code looks for :math:`d` and the :math:`u_r` in doubles, and calls a number within
:math:`10^{-9}` of 0, in units of the largest, 0. The word ``"local maximum"`` of a fit rests
on that; no data are refused on it. ``maximum_exists`` says that there is no best answer only
where the conditions hold in exact arithmetic of the numbers as they were written: that no row
is moved the wrong way and that each :math:`u_r` cancels are worked out in fractions, and a
row counts as moved up only by more than :math:`10^{-6}` of the largest. Else it says that it is
not known, and so do the fit's warning and its printout.

**Which side is exact.** Theorems A1, A2 and A11 are *enough* for there to be none. They
are not shown to be necessary.

When there is a highest point
-----------------------------

A *balance* is a set :math:`B` of units with numbers :math:`w_i > 0` such that
:math:`\sum_{i \in B} w_i Z_i = 0`. A unit whose covariates are all 0 is one by
itself.

**Theorem A3.** *Suppose that some balance* :math:`B_1` *holds a failure, and that
another,* :math:`B_2`, *has all of its times after all those of* :math:`B_1`. *For
a Weibull or a Gumbel baseline suppose too that a unit of* :math:`B_2` *was seen at
or after the last failure of all. Then* :math:`\ell` *has a highest point, for each
of the six baselines above and for a Gamma.*

*Proof.*

**Step 1: a ceiling in the baseline alone.** Let :math:`c` stand for constants that
depend on the data only, not always the same one, and :math:`q^+` for
:math:`\max(q, 0)`.

(a) For a failure, :math:`\log h_i - \tfrac12 H_i \le c + (\log h_0(x_i))^+`. If
:math:`e_i \le h_0(x_i)` then :math:`h_i \le 2 h_0(x_i)` and :math:`H_i \ge 0`. If
:math:`e_i > h_0(x_i)` then :math:`h_i \le 2 e_i` and
:math:`H_i \ge x_i e_i`, and :math:`\log(2 e) - \tfrac12 x_i e` is bounded over
:math:`e > 0`.

(b) In :math:`B_1`, :math:`\sum w_i h_i = \sum w_i h_0(x_i)`, as the
:math:`e_i` cancel. Every :math:`h_i \ge 0`. So for the failure :math:`f` in it
:math:`\log h_f \le c + \log M_1`, with :math:`M_1` the largest :math:`h_0` at the
times of :math:`B_1`.

(c) In :math:`B_2`, :math:`\sum (w_i / x_i) H_i = \sum (w_i / x_i) H_0(x_i)`, and
every :math:`H_i \ge 0`. So :math:`\sum_{B_2} n_i H_i \ge 2 \kappa H_0(\bar x)`
for a :math:`\kappa > 0` that depends on the data only, with :math:`\bar x` the
last time in :math:`B_2`.

Use (b) for :math:`f`, (a) for every other failure, and (c) for the halves of
:math:`H_i` that (a) leaves over in :math:`B_2` (a running unit has its whole
:math:`H_i`). With :math:`X` the last failure,

.. math::
    :label: ceiling

    \ell \;\le\; c + n_f \log M_1 + \sum_{i \in F} n_i (\log h_0(x_i))^+
    - \kappa H_0(\bar x) .

**Step 2: a baseline of a place and a spread that runs off.** Take a sequence of
:math:`(m, s)` that leaves every closed and bounded set of
:math:`\mathbb{R} \times (0, \infty)`. It is enough that the right side of
:eq:`ceiling` goes to :math:`-\infty` along a part of it. Go to a part on which
:math:`s` has a limit in :math:`[0, \infty]`. Let :math:`y_1` be the last time of
:math:`B_1` on the scale of :math:`y`, :math:`y_2 > y_1` the first of :math:`B_2`,
:math:`y^*` halfway, and :math:`\delta = (y_2 - y_1) / 2`. As :math:`g` rises,
:math:`\log M_1 \le c + \log s + \log g(z_1)`, with :math:`z_1 = s (y_1 - m)`. Let
:math:`z_X` and :math:`\bar z` be the :math:`z` of :math:`X` and :math:`\bar x`.

*Case 1:* :math:`s \to \infty` *and* :math:`m \ge y^*` *(for infinitely many: go to
those).* Then :math:`z_1 \le -s \delta`, and
:math:`z_X \le c s`.

- Logistic law: the sum in :eq:`ceiling` is at most :math:`c + c \log s`, and
  :math:`\log M_1 \le c + \log s - s \delta`.
- Normal law: the sum is at most :math:`c + c \log s`, as
  :math:`g(z) \le 1 + z^+`, and
  :math:`\log M_1 \le c + \log s - s^2 \delta^2 / 2`.
- Weibull, Gumbel: the sum is at most :math:`c + c \log s + c \, z_X^+`, and
  :math:`\bar z \ge z_X`, so with the last term it is at most
  :math:`c + c \log s + c \, z_X^+ - \kappa e^{z_X^+} + \kappa \le c + c \log s`.
  And :math:`\log M_1 \le c + \log s - s \delta`.

*Case 2:* :math:`s \to \infty` *and* :math:`m < y^*`. Now
:math:`\bar z \ge z_2 = s (y_2 - m) \ge s \delta`, and :math:`z` at any time is at
most :math:`z_2 + c s \le c z_2`. So :math:`\log s \le c + \log z_2`.

- Logistic law: the first two terms are at most :math:`c + c \log z_2`, and the last
  is at most :math:`-\kappa z_2`.
- Normal law: the same, with :math:`-\kappa z_2^2 / 2`.
- Weibull, Gumbel: here :math:`\bar z` is at least the :math:`z` of every failure,
  and of every time in :math:`B_1`. The first two terms are at most
  :math:`c + c \log \bar z + c \bar z`, and the last is :math:`-\kappa e^{\bar z}`.

*Case 3:* :math:`s` *has a finite limit.* The :math:`z` of any two times differ by at
most a constant. Go to a part on which :math:`z_1` has a limit in
:math:`[-\infty, \infty]`. If it is :math:`\infty`, the first two terms are at most
:math:`c + c \log(1 + z_1)`, or :math:`c + c z_1` for the Weibull and Gumbel, and the
last is at most :math:`-\kappa G(z_1 - c)`, which outgrows that. If it is not
:math:`\infty`, every :math:`h_0(x_i)` is bounded, so the sum is, and
:math:`M_1 \to 0`: either :math:`s \to 0` with :math:`g` bounded, or :math:`s` has a
limit above 0, and then :math:`|m| \to \infty`, so that
:math:`z_1 \to -\infty` and :math:`g \to 0`.

In every case the right side goes to :math:`-\infty`.

**Step 3: a Gamma that runs off.** Let its shape be :math:`a` and its rate
:math:`b`. Write :math:`t = b x`, :math:`\Gamma(a, t) = \int_t^\infty u^{a-1} e^{-u}
du`. Then

.. math::

    h_0(x) = \frac{1}{x} \, \frac{t^a e^{-t}}{\Gamma(a, t)} , \qquad
    H_0(x) = -\log \frac{\Gamma(a, t)}{\Gamma(a)} .

Let :math:`I(r) = r - 1 - \log r`, which is 0 at 1 and above 0 elsewhere. These
hold:

(i) *for* :math:`a \ge 1`, :math:`h_0 \le b` (a Gamma's hazard rises to
:math:`b`); *for* :math:`a < 1`, :math:`h_0(x) \le (2 / x) (1 + t)`, as
:math:`\Gamma(a, t) \ge \int_t^{t+1} \ge (1 - 1/e) (t + 1)^{a - 1} e^{-t}`;

(ii) :math:`H_0(x) \ge t / 2 - a \log 2`, as
:math:`P(U > t) \le e^{-t/2} E e^{U / 2}`;

(iii) *for* :math:`r = t / a \ge 1`, :math:`H_0(x) \ge a I(r)` (Chernoff's bound);

(iv) *for* :math:`r = t / a \le 1` *and* :math:`a \ge 1`,
:math:`h_0(x) \le c \sqrt a \, e^{-a I(r)}`: by Stirling's formula
:math:`t^a e^{-t} / \Gamma(a) \le c \sqrt a \, e^{-a I(r)}`, and the chance of a
Gamma above its mean is at least a constant for :math:`a \ge 1` (it is above 0,
continuous in :math:`a`, and tends to one half).

Take a sequence of :math:`(a, b)` that leaves every closed and bounded set of
:math:`(0, \infty)^2`, and go to a part on which :math:`a` and :math:`b` have limits
in :math:`[0, \infty]`. Let :math:`x_1` be the last time of :math:`B_1`,
:math:`x_2` the first of :math:`B_2` and :math:`x^*` halfway.

- :math:`a \to \infty` and :math:`a / b \ge x^*`. By (i)
  the sum in :eq:`ceiling` is at most :math:`c + c (\log b)^+ \le c + c \log a`. At
  the times of :math:`B_1`, :math:`r \le x_1 / x^* < 1`, where :math:`I` falls with
  :math:`r`, so by (iv) :math:`\log M_1 \le c + \log a - a I(x_1 / x^*)`.
- :math:`a \to \infty` and :math:`a / b < x^*`. Then :math:`b \to \infty`, and the
  first two terms are at most :math:`c + c \log b`. At :math:`\bar x`,
  :math:`r = b \bar x / a \ge x_2 / x^* > 1`. :math:`I(r) / r` is above some
  :math:`\epsilon > 0` there (it is continuous, above 0, and tends to 1), so by (iii)
  :math:`H_0(\bar x) \ge a \epsilon r = \epsilon b \bar x`.
- :math:`a` has a finite limit and :math:`b \to \infty`. By (i) the first two terms
  are at most :math:`c + c \log b`, and by (ii)
  :math:`H_0(\bar x) \ge b \bar x / 2 - c`.
- :math:`a` has a limit above 0 and :math:`b \to 0`. Then :math:`t^a \to 0` and
  :math:`\Gamma(a, t)` is bounded away from 0: every :math:`h_0(x_i) \to 0`.
- :math:`a \to 0` and :math:`b` has a limit above 0, not :math:`\infty`. By (i) the
  first two terms are bounded. :math:`\Gamma(a, t)` is bounded and
  :math:`\Gamma(a) \to \infty`, so :math:`H_0(\bar x) \to \infty`.
- :math:`a \to 0` and :math:`b \to 0`. For :math:`t \le u \le 1`,
  :math:`u^{a - 1} \ge t^a / u`, so :math:`\Gamma(a, t) \ge e^{-1} t^a \log(1 / t)`
  and :math:`h_0(x) \le (e / x) / \log(1 / t) \to 0` at every time.

Again the right side of :eq:`ceiling` goes to :math:`-\infty` in every case.

**Step 4: the coefficients run off.** Let :math:`\theta` stay in a closed and bounded
set of :math:`\Theta` and :math:`|\beta| \to \infty`. As no combination of the
covariates is 0 in every row, :math:`|e_i| \to \infty` for some row, on a part of the
sequence. If :math:`e_i \to -\infty` then :math:`H_i < 0`: the sequence is not in the
support. If :math:`e_i \to \infty`, that row's part, at most
:math:`n_i [\log(h_0(x_i) + e_i) - x_i e_i]` or :math:`-n_i x_i e_i`, goes to
:math:`-\infty`, and the others are bounded above by (a).

**Step 5.** Let :math:`\ell_0` be a finite value of :math:`\ell`. By steps 2 to 4 the
points with :math:`\ell \ge \ell_0` are a bounded set that keeps away from the ends of
:math:`\Theta`: any sequence of them that left every such set would have
:math:`\ell \to -\infty` along a part. The set is closed, as the support is and
:math:`\ell` is continuous. So :math:`\ell` has a highest value on it, which is the
highest of all. :math:`\blacksquare`

For a Weibull less is enough: a unit of :math:`B_2` seen as late as the last failure, and that unit after all
those of :math:`B_1`. The others of :math:`B_2` can have any age (Theorem 5 of :doc:`additive_weibull`).

The three steps cover every path, straight or not: nothing is assumed of a sequence
but that it leaves the closed and bounded sets.

*In plain words.* Among units whose covariates are all 0, two failures at different
times, or a failure and a unit still running at a later time, are enough for a
Normal, LogNormal, Logistic, LogLogistic and Gamma. For a Weibull or a Gumbel one
such unit must also have been seen as late as the last failure of all.

**Theorem A4.** (a Weibull or a Gumbel, in groups) *Suppose that every unit has at
most one covariate that is not 0, and that one above 0. The units with covariate*
:math:`j` *are group* :math:`j`, *the others group 0. If two units of group 0 failed
at different times, and the units of every other group were not all seen at one time,
then* :math:`\ell` *has a highest point.*

*Proof.* Step 4 and step 5 above hold as they are. Let the baseline run off, with
:math:`v_i = s (y(x_i) - m)`, so that :math:`H_0(x_i) = e^{v_i}` and
:math:`\log h_0(x_i) \le c + \log s + v_i`.

*A group* :math:`j` *with* :math:`\beta_j \ge 0`. By (a) without the half, a failure
adds at most :math:`c`, or :math:`c + \log s + v_i - e^{v_i} \le c + \log s`: at
most :math:`c + (\log s)^+`.

*A group* :math:`j` *with* :math:`\beta_j < 0`. Then :math:`h_i \le h_0(x_i)`. Let
:math:`\sigma` be its first time, seen at a unit :math:`k`. The support asks
:math:`x_k |\beta_j| Z_{kj} \le H_0(\sigma)`, so a unit of the group at a later time
has

.. math::

    H_i \ge H_0(x_i) - c H_0(\sigma) = H_0(x_i) \left( 1 - c \, e^{-s (y(x_i) -
    y(\sigma))} \right) .

For :math:`s` above some :math:`s_0` that is at least
:math:`\tfrac12 H_0(x_i)`. Then a failure at a later time adds at most
:math:`c + \log s`. Those at :math:`\sigma` add at most
:math:`c + c \log s + c \, v^+`, :math:`v = s (y(\sigma) - m)`, and a unit at a later
time of the group takes at least
:math:`c^{-1} e^{v}` (of the half above, a quarter is enough for its own
:math:`v_i`). Together that is at most :math:`c + c \log s`. If
:math:`s \le s_0`, all that is said is that each failure adds at most
:math:`c + (\log h_0(x_i))^+`.

*Group 0.* Let two of its failures be at :math:`y_a < y_b`, of the weights
:math:`n_a` and :math:`n_b`. They add at most

.. math::

    c + (n_a + n_b) (\log s + v_b) - n_a s (y_b - y_a) - n_b e^{v_b} .

Any other unit of the group adds at most :math:`c + c (\log s)^+`.

If :math:`s \to \infty`: :math:`(n_a + n_b) v_b - n_b e^{v_b}` is bounded, and
:math:`\ell \le c + c \log s - n_a s (y_b - y_a) \to -\infty`. If :math:`s` has a
finite limit, the :math:`v_i` differ by at most a constant. Where
:math:`v_b \to \infty` on a part, all failures together add at most
:math:`c + c v_b`, and the failure at :math:`y_b` takes :math:`n_b e^{v_b}`. Else
the :math:`v_i` are bounded above, every other term is at most a constant, and
:math:`\log s + v_b \to -\infty` (as :math:`s \to 0`, or :math:`|m| \to \infty`
with :math:`s` away from 0). :math:`\blacksquare`

**Which side is exact.** Theorems A3 and A4 are *enough*. On data that meet none of
A1 to A4 it is not known whether there is a highest point.

Where the hazard is a line
--------------------------

For an Exponential baseline (:math:`h_0 = \lambda`) and a Rayleigh
(:math:`h_0 = \lambda x`), :math:`h_i` and :math:`H_i` are linear in
:math:`(\lambda, \beta)`, the support with :math:`\lambda \ge 0` is a closed cone
with flat sides, and :math:`\ell` is concave on it. (:math:`\lambda = 0` is no
Exponential: a fit whose highest point has it is reported as such.) Let no
combination of the covariates be the same in every row for the Exponential.

**Theorem A5.** *With* :math:`\lambda \ge 0` *allowed,* :math:`\ell` *has a highest
point: for an Exponential always, and for a Rayleigh if and only if no*
:math:`\beta` *has* :math:`\beta' Z_i = -x_i` *in every row. Every peak is a highest
point.*

*Proof.* A concave function that is continuous on a closed convex set, with values in
:math:`[-\infty, \infty)`, and that falls to :math:`-\infty` along every ray in the
set, has a highest point: its level sets are closed, convex and hold no ray, so they
are bounded. A ray goes in a direction :math:`(\dot\lambda, \dot\beta) \ne 0` in the
cone, along which every :math:`\dot h_i \ge 0` and :math:`\dot H_i \ge 0`. If some
:math:`\dot H_i > 0`, :math:`\ell` loses in proportion to the way gone and gains
at most logs of it. So a ray without a fall has every :math:`\dot H_i = 0`. For an
Exponential :math:`\dot H_i = x_i (\dot\lambda + \dot\beta' Z_i)`, so
:math:`\dot\beta' Z_i = -\dot\lambda` in every row, which the covariates rule out. For
a Rayleigh :math:`\dot\beta' Z_i = -\dot\lambda x_i / 2`; as the columns are
independent :math:`\dot\lambda > 0`, and :math:`\beta = 2 \dot\beta / \dot\lambda` is
the one of the theorem. With such a :math:`\beta` there is this ray from every point,
every :math:`\dot h_i = \dot\lambda x_i / 2 > 0`, no :math:`H_i` moves, and
:math:`\ell` rises without limit. A concave function has no peak that is not a highest
point. :math:`\blacksquare`

Exponential and Rayleigh, with every kind of row
------------------------------------------------

Now a row can be of more kinds, and a parameter can be held at a value. Unit :math:`i` entered at the age
:math:`e_i \ge 0` (0 if it was watched from the start) and was alive for certain until the age
:math:`a_i \ge e_i`. Then one of three things is known. It failed at :math:`a_i > e_i` (:math:`i \in F`); it was found
failed at :math:`b_i > a_i` (:math:`i \in G`; a unit found failed at its first look has :math:`a_i = e_i`); or nothing
more. (A row that was seen alive for no time and says nothing more has no term in :math:`\ell`, but its conditions
stay in :math:`S`, below: a unit still running at the age 0, say, asks that its hazard is not below 0 there.) No row has a window that ends (right truncation), but for Theorem A15. With

.. math::

    h_i(t) = \lambda g(t) + \beta' Z_i , \qquad H_i(t) = \lambda G(t) + t \beta' Z_i , \qquad G' = g , \; G(0) = 0 ,

:math:`g = 1` for the Exponential, :math:`g(t) = t` for the Rayleigh (:math:`\lambda = 1 / \sigma^2`),

.. math::
    :label: everyrow

    \ell = \sum_F n_i \log h_i(a_i) + \sum_G n_i \log\left(1 - e^{-u_i}\right) - \sum_i n_i \Lambda_i , \qquad
    \Lambda_i = H_i(a_i) - H_i(e_i) , \quad u_i = H_i(b_i) - H_i(a_i) .

The support :math:`S`, as the code has it: :math:`\lambda \ge 0`; :math:`h_i \ge 0` and :math:`H_i \ge 0` at :math:`a_i` and :math:`b_i`, of
every row, where only :math:`H_i \ge 0` is asked at an :math:`a_i` of a unit found failed that is the age of entry; and :math:`H_i(e_i) \ge 0`. These are
finitely many linear conditions. Suppose that :math:`\ell` is finite somewhere on :math:`S`. (With nothing held it is, at
:math:`\beta = 0`.)

**Lemma A2.** *On* :math:`S` *every* :math:`\Lambda_i \ge 0` *and* :math:`u_i \ge 0`, *and* :math:`\ell` *is concave.*

*Proof.* If :math:`H_i(a) \ge 0` at an age :math:`a > 0`, then for :math:`0 \le e \le a`

.. math::

    H_i(a) - H_i(e) \ge 0 .

For the Exponential this is :math:`(a - e) / a` times :math:`H_i(a)`. For the Rayleigh it is
:math:`(a - e) (\lambda (a + e) / 2 + \beta' Z_i)`, and :math:`H_i(a) \ge 0` says that
:math:`\beta' Z_i \ge - \lambda a / 2`, so it is at least :math:`(a - e) \lambda e / 2 \ge 0`. Taken at :math:`a_i` and
:math:`e_i`, and at :math:`b_i` and :math:`a_i`, that is the first part. (At :math:`a_i = 0`, :math:`\Lambda_i = 0`.)
:math:`h_i`, :math:`\Lambda_i` and :math:`u_i` are linear in the parameters, or a constant more where some are held;
:math:`\log h` is concave, and so is :math:`\log(1 - e^{-u})`, whose slope :math:`1 / (e^u - 1)` falls.
:math:`\blacksquare`

A *direction* is a :math:`d = (\dot\lambda, \dot\beta) \ne 0`, with 0 for what is held, that can be followed for ever
from any point of :math:`S`: :math:`\dot\lambda \ge 0`, and the conditions of :math:`S` hold for the hazards that
:math:`d` itself gives, :math:`\dot h_i(t) = \dot\lambda g(t) + \dot\beta' Z_i`. By Lemma A2 it has every
:math:`\dot\Lambda_i \ge 0` and :math:`\dot u_i \ge 0`.

**Theorem A12.** (exactly when) :math:`\ell` *has a highest point on* :math:`S` *if and only if there is no direction with*
:math:`\dot\Lambda_i = 0` *in every row, and* :math:`\dot h_i(a_i) > 0` *for a failure or* :math:`\dot u_i > 0` *for a unit
found failed. Every peak is a highest point, and all highest points give each failure the same hazard* :math:`h_i(a_i)`
*and each unit found failed the same* :math:`u_i`.

*Proof.* *None.* From a point where :math:`\ell` is finite, go along such a :math:`d`. No :math:`\Lambda_i` changes, no
:math:`h_i(a_i)` or :math:`u_i` falls, and one of them rises for ever. So :math:`\ell` rises all the way, from every such point,
and none is a highest.

*One.* Let :math:`A` take a point of :math:`S` to its numbers :math:`y = (h_i(a_i))_F, (u_i)_G, (\Lambda_i)`, all at least 0.
:math:`\ell` depends on :math:`y` alone, by :eq:`everyrow`: :math:`\ell = \varphi(y)`, and :math:`\varphi` is concave, and
continuous with values in :math:`[-\infty, \infty)`. :math:`S` is the convex hull of finitely many points plus the cone of
its directions (Minkowski and Weyl), so :math:`A(S)` is the hull of their images plus the cone of the images of the
directions, and is closed and convex. A ray in :math:`A(S)` goes along such an image :math:`\dot y \ne 0`, of a direction
:math:`d`. If some :math:`\dot\Lambda_i > 0`, :math:`\varphi` loses in proportion to the way gone, and gains at most logs of
it. If none is, some :math:`\dot h_i(a_i)` or :math:`\dot u_i` is above 0, as :math:`\dot y \ne 0`, which was ruled out. So
:math:`\varphi` falls to :math:`-\infty` along every ray. The set of :math:`y` in :math:`A(S)` with
:math:`\varphi(y) \ge \varphi(y_0)`, with :math:`\varphi(y_0)` finite, is closed, convex and holds no ray, so it is
bounded, and :math:`\varphi` has a highest value on it.

*Peaks.* A concave function has no peak that is not a highest point. Between two highest points :math:`\ell` is constant. If an
:math:`h_i(a_i)` or a :math:`u_i` were not the same at both, :math:`\ell` would be higher between them, as
:math:`\log h` and :math:`\log(1 - e^{-u})` are strictly concave and the rest is concave. :math:`\blacksquare`

In words: there is none exactly where some change, made for ever, costs no unit anything while it was known to be
alive, and makes some failure likelier.

**Theorem A13.** (enough, in words) *Let nothing be held, and call a row* watched *if* :math:`a_i > e_i`.
*Rows that are not watched were found failed at their first look, or have no term.*

(a) *Exponential.* :math:`\ell` *has a highest point if every row with a term is watched. More exactly, it has none if and only if
some* :math:`(\dot\lambda, \dot\beta)`, :math:`\dot\lambda \ge 0`, *has* :math:`\dot\lambda + \dot\beta' Z_i = 0` *in every
watched row, at least 0 in the others, and above 0 in one that was found failed at its first look.*

(b) *Rayleigh.* :math:`\ell` *has a highest point if every row with a term is watched, and either one of them has* :math:`e_i > 0` *or no*
:math:`\beta` *has* :math:`\beta' Z_i = -a_i` *in all of them.*

(c) *If moreover some* :math:`w_i \ge 0` *have* :math:`\sum w_i Z_i = 0` *and* :math:`w_i > 0` *for a failure or a unit found
failed, every highest point has* :math:`\lambda > 0`, *and is a member of the model.*

*Proof.* (a) :math:`\dot h_i = \dot\lambda + \dot\beta' Z_i =: r_i` at every age, :math:`\dot\Lambda_i = (a_i - e_i) r_i` and
:math:`\dot u_i = (b_i - a_i) r_i`. So a direction with every :math:`\dot\Lambda_i = 0` is one with :math:`r_i = 0` in the
watched rows, and the conditions of :math:`S` are :math:`\dot\lambda \ge 0` and :math:`r_i \ge 0` (at the age 0 it is
:math:`h_i` that asks it). Every failure is watched, so the one that gains is a unit found failed that is not. Theorem A12.

(b) In a watched row :math:`\dot\Lambda_i = 0` says :math:`\dot\beta' Z_i = -\dot\lambda (a_i + e_i) / 2`. Then
:math:`\dot H_i(a_i) = -\dot\lambda a_i e_i / 2`, which has to be at least 0. So with an :math:`e_i > 0`,
:math:`\dot\lambda = 0`; without one :math:`\dot\lambda > 0` would give :math:`\beta = 2 \dot\beta / \dot\lambda` with
:math:`\beta' Z_i = -a_i` in every watched row. So :math:`\dot\lambda = 0` and each of those has :math:`\dot\beta' Z_i = 0`: no
:math:`\dot h_i` or :math:`\dot u_i` is above 0. Theorem A12.

(c) At :math:`\lambda = 0` the hazard of row :math:`i` is :math:`\beta' Z_i` at every age, at least 0 on :math:`S`, and
:math:`\sum w_i \beta' Z_i = 0`. So it is 0 in the row of that failure, and :math:`\ell = -\infty`. :math:`\blacksquare`

For failures and units still running, watched from 0, (a) and (b) are Theorem A5. A group in which every unit was found
failed at its first look, with a covariate of its own, is what (a) is about: any higher hazard there explains it better.

**Theorem A14.** (the fit in hand) *Let* :math:`c_k(v) \ge 0` *be the conditions of* :math:`S`, *for the free parameters*
:math:`v`, *and* :math:`\hat v` *the fit. Let* :math:`p_j` *be points, in* :math:`S` *or not, at which every failure's* :math:`h_i(a_i)`
*and every* :math:`u_i` *of a unit found failed is above 0, with* :math:`s_j` *the slopes of* :eq:`everyrow` *there*,
*let* :math:`\hat s` *be the slope at* :math:`\hat v`, *and let* :math:`w_j > 0`, :math:`m_k > 0` *(for some of the* :math:`k`\ *) with*

.. math::
    :label: level

    \sum_j w_j = 1 , \qquad \sum_j w_j s_j + \sum_k m_k \nabla c_k = 0 .

*Then on all of* :math:`S`

.. math::

    \ell(v) \le \ell(\hat v) + \sum_j w_j (\hat s - s_j)' (p_j - \hat v) + \sum_k m_k c_k(\hat v) .

*Proof.* The formula :eq:`everyrow` is concave wherever those numbers are above 0, as they are linear in the parameters, and where
:math:`\ell` is finite on :math:`S` they are. A concave function is nowhere above its tangent planes, and :math:`m_k c_k(v) \ge 0`:

.. math::

    \ell(v) \le \sum_j w_j \left[ \ell(p_j) + s_j' (v - p_j) \right] + \sum_k m_k c_k(v) .

By :eq:`level` the right side is the same at every :math:`v`: take it at :math:`\hat v`. There
:math:`\ell(p_j) \le \ell(\hat v) + \hat s' (p_j - \hat v)`, again by concavity. :math:`\blacksquare`

*What the gap rests on.* The code (``_proof.py``) places the :math:`p_j` about the end of the next Newton step, and takes for
the :math:`c_k` those that hold the fit. :eq:`level` is a linear system :math:`C \omega = \tau` for
:math:`\omega = (w, m)`, which the computer solves only nearly. Let :math:`\tilde C` be the matrix it has, with
:math:`|C - \tilde C| \le E` in every entry, :math:`T` a matrix with :math:`\tilde C T = 1`, and

.. math::

    \kappa = |T| \left( |\tau - \tilde C \omega| + E \omega \right) .

*If* :math:`2 \kappa < \omega` *in every entry, there is an* :math:`\omega^* > 0` *with* :math:`C \omega^* = \tau` *and*
:math:`\omega^* \le \omega + 2 \kappa`. For the map :math:`\delta \to \delta + T (\tau - C (\omega + \delta))`, on the
:math:`\delta = T z`, is :math:`\delta \to T (\tau - C \omega) + T (\tilde C - C) \delta`. Where
:math:`|\delta| \le 2 \kappa < \omega` that is at most :math:`\kappa + |T| E \omega \le 2 \kappa`. So it takes the closed, bounded
and convex set of those :math:`\delta` into itself, and has a fixed point (Brouwer), where
:math:`T (\tau - C (\omega + \delta)) = 0`; and :math:`T z = 0` only for :math:`z = 0`. The terms that :math:`w` and :math:`m`
multiply in the theorem are not below 0, so the ceiling with :math:`\omega + 2 \kappa` in the place of :math:`\omega` is one,
and it is the gap that is reported. (For what
rounding does to one failure's hazard the code takes :math:`|T \, h'|`, with :math:`h'` the row that reads that hazard, in place of
:math:`|T| \, |h'|`: it is no larger, and bounds the same change.) The size of :math:`E` is an estimate of the rounding, and no bound
on it.

**Theorem A15.** (an Exponential in windows that end) *Let rows also have a window that ends at* :math:`f_i`, *with*
:math:`a_i \le f_i` *and* :math:`b_i \le f_i`, *so that only units that failed by* :math:`f_i` *were seen. With an Exponential
baseline* :math:`\ell` *is concave where every row's hazard is above 0.*

*Proof.* The hazard :math:`r = \lambda + \beta' Z_i` of a row is linear in the parameters, so it is enough that each row's term is
concave in :math:`r > 0`. Let :math:`D = f_i - e_i`. A failure has, with :math:`x = a_i - e_i`,

.. math::

    \log \frac{r e^{-r x}}{1 - e^{-r D}} = - r x - \log \int_0^D e^{-r s} \, ds ,

and the log of an integral of :math:`e^{-r s}` is convex in :math:`r` (Hölder). A unit that was found failed at
:math:`b_i`, or was still running at :math:`a_i` and failed by :math:`b_i = f_i`, has with :math:`\delta = b_i - a_i \le D`

.. math::

    - r (a_i - e_i) + \log\left(1 - e^{-r \delta}\right) - \log\left(1 - e^{-r D}\right) .

The second derivative of :math:`\log(1 - e^{-r \delta})` is
:math:`- [\delta / (2 \sinh(r \delta / 2))]^2`. As :math:`\delta / \sinh(r \delta / 2)` falls in :math:`\delta`, that is no higher than the same with
:math:`D`, and the difference of the two is not above 0. :math:`\blacksquare`

So there every peak is a highest point, and the fit in hand is shown to be one as in Theorems 5 and 6 of
:doc:`../Proofs That a Fit Has a Solution`, whose ceilings ask only that :math:`\ell` is concave. The code leaves a fit
on the edge of the model without a proof. *With a Rayleigh baseline this is not known*: the hazard of a row is then two numbers and
not one, and the terms need not be concave in both. The code gives no proof for it.

**Theorem A16.** (an Exponential in windows, groups) *Let nothing be held, and let the covariates name groups: the rows of*
:math:`Z` *that differ are 0 and vectors none of which is a combination of the others. What is known of a failure is a* range:
*its age,* :math:`b_i = a_i`; :math:`a_i` *to* :math:`b_i`, *for a unit found failed; or* :math:`a_i` *to* :math:`b_i = f_i`, *for one
still running* (:math:`f_i = \infty` *where the window does not end). Leave out the rows whose range is their window, which
say nothing (the group is there, so their conditions ask nothing new), and let each group have a row left. Write for a group* :math:`g`

.. math::

    M_g = \sum_{f_i < \infty} n_i \left( \frac{e_i + f_i}{2} - \frac{a_i + b_i}{2} \right) - \sum_{f_i = \infty} n_i (a_i - e_i) .

*There is a best answer in the model, with every hazard above 0, if and only if in every group*

(a) *some unit was seen alive for a time* (:math:`a_i > e_i`), *and*

(b) *some unit whose window does not end failed or was found failed, or* :math:`M_g > 0`.

*Its hazards are then the only ones, and its coefficients too if the columns of* :math:`Z` *are independent.*

*Proof.* The hazards :math:`r_g > 0` of the groups can be chosen freely, one by one (:math:`\lambda` is that of the group at 0), and
:math:`\ell = \sum_g \ell_g(r_g)`. So take one group. By the proof of Theorem A15 each row's term is concave in :math:`r`. It is
strictly so but for a unit still running whose window does not end, :math:`- n_i r (a_i - e_i)`: the difference of the second
derivatives there is below 0 as :math:`b_i - a_i < f_i - e_i`, and a failure's is less the variance of a law on its window, or
:math:`-1 / r^2`. If a group has only such running units, :math:`\ell_g` falls everywhere and has no highest
point, and (b) fails, as :math:`M_g < 0`. Else :math:`\ell_g` is strictly concave.

*As* :math:`r \to \infty`, a row with :math:`a_i > e_i` falls to :math:`-\infty` in proportion to :math:`r`, but for a log, and a row with
:math:`a_i = e_i` rises to 0. So with (a) :math:`\ell_g` falls in the end, and without it :math:`\ell_g` rises for ever and has no
highest point.

*As* :math:`r \to 0`, a failure or a unit found failed whose window does not end has a term that falls to :math:`-\infty`, and no
other term rises without limit: then :math:`\ell_g` rises from 0 on. If there is none, :math:`\log[(1 - e^{-r \delta}) / r] = \log \delta - r \delta / 2 +
O(r^2)` gives each term with a window that ends a limit at :math:`r = 0`, and there the slope :math:`(f_i - e_i) / 2 - (a_i - e_i)` for a
failure, and :math:`(f_i - e_i) / 2 - (a_i - e_i) - (b_i - a_i) / 2` for the others: the middle of the window less that of the range. So
:math:`\ell_g` has the slope :math:`M_g` at 0. If :math:`M_g > 0` it rises at first, and if not it falls all the way, as it is strictly concave,
and is highest only in the limit of a hazard of 0.

With (a) and (b) it rises at first and falls in the end, so it has a highest point, and only one. :math:`\blacksquare`

In words: units that were seen only because they failed in time show a hazard above 0 only if they failed, on the whole, before the middle of
their windows. A group that falls short of (b)
can still have its highest point on the edge of the support, at a hazard of 0: one with covariates that are not 0, whose units are all
still running in windows that do not end, say. With other covariates it is not known here when a best answer exists.

How many peaks, and convergence
-------------------------------

- *Exponential, Rayleigh*: one (Theorems A5 and A12; for an Exponential in windows that end Theorem A15), or a flat set of
  equally good points. A
  climb converges as in Theorem 4 of :doc:`../Proofs That a Fit Has a Solution`
  where the highest point is inside the support and is the only one. On the
  support's edge that theorem does not apply: *not proven*.
- *The others*: the most is not known. That there is only one is *not proven* on any
  data. On the data of Theorems A1 and A2 a peak is never a highest point, and a
  climb that starts near the path in their proofs runs off. So no climb converges to
  a best answer from any start in general.

The fit in hand
---------------

For a Weibull, LogNormal, LogLogistic, Gumbel, Normal or Logistic baseline, with every
parameter searched. Let :math:`a = -s m`, so that :math:`z_i = a + s y_i`, and
:math:`u_i = h_0(x_i) = s \, g(z_i) J_i`. The support is left out here: with fewer
limits a ceiling is no lower.

**Theorem A6.** (a ceiling at every place and spread) *Let* :math:`\mu_i > 0`,
:math:`i \in F`, *have*

.. math::

    \sum_{i \in F} n_i \mu_i Z_i = \sum_i n_i x_i Z_i .

*Then for all* :math:`(a, s)` *and* :math:`\beta`

.. math::

    \ell \;\le\; C(a, s) = \sum_{i \in F} n_i (\mu_i u_i - 1 - \log \mu_i)
    - \sum_i n_i G(z_i) .

*Proof.* :math:`\log v \le \mu v - 1 - \log \mu` for :math:`\mu, v > 0`. Use it with
:math:`v = h_i = u_i + \beta' Z_i`. What is left of :math:`\beta` is
:math:`\beta' (\sum_F n_i \mu_i Z_i - \sum n_i x_i Z_i) = 0`.
:math:`\blacksquare`

(At one :math:`(a, s)` the :math:`\mu_i = 1 / h_i` at the best :math:`\beta` balance,
as that is where the slope in :math:`\beta` is 0, and the two sides are equal. So the
ceiling touches.)

**Theorem A7.** (over a box) *Let* :math:`(a_0, s_0)` *be the middle of a box with the
half sides* :math:`\alpha` *and* :math:`\tau < s_0`. *With* :math:`\mu` *as above, and
with* :math:`u_i^0`, :math:`z_i^0` *at the middle and* :math:`q = (\log g)'`, *no*
:math:`C` *in the box is above the largest, over the four corners*
:math:`(\dot a, \dot s) = (\pm \alpha, \pm \tau)`, *of*

.. math::

    \sum_F n_i \mu_i u_i^0 \exp\!\left[ \frac{\dot s}{s_0} + q(z_i^0) (\dot a +
    \dot s y_i) \right] - \sum_i n_i \left[ G(z_i^0) + g(z_i^0) (\dot a + \dot s
    y_i) \right] - \sum_F n_i (1 + \log \mu_i) .

*Proof.* :math:`\log u_i = \log s + \log g(z_i) + \log J_i` is concave in
:math:`(a, s)`, as :math:`\log g` is concave for the three laws (:math:`z`,
:math:`-\log(1 + e^{-z})`, and the log of the normal law's hazard, whose slope
:math:`g - z` falls as :math:`g' < 1`). So it is at most its tangent at the middle,
and :math:`u_i` at most the exponential of that. :math:`G` is convex, as :math:`g`
rises, so :math:`-G` is at most its tangent. The sum of an exponential of a linear
function and a linear function is convex, and a convex function over a box is highest
at a corner. :math:`\blacksquare`

**Theorem A8.** (far off) *Let* :math:`s_1 \le s \le s_2`.

1. *For* :math:`a \le A`, :math:`\ell \le \sum_F n_i (\mu_i \hat u_i - 1 - \log
   \mu_i)`, *with* :math:`\hat u_i` *the hazard with the factor* :math:`s_2` *and
   the largest* :math:`z_i` *over* :math:`a = A` *and the range of* :math:`s`.
2. *For* :math:`a \ge A`, *a Weibull or Gumbel, and a* :math:`\mu` *that balances:
   if* :math:`\sum_F n_i \mu_i u_i - \sum n_i G(z_i)` *is below 0 at* :math:`a = A`
   *for every such* :math:`s`, *then* :math:`C(a, s) \le C(A, s)`, *and it falls to*
   :math:`-\infty` *with* :math:`a`, *except for the constant of* :math:`C`.
3. *For* :math:`a \ge A` *and the other four: if, with every* :math:`z_i` *at its
   least over the range,*

   .. math::

       \sum_F n_i \mu_i J_i s_2 \, \bar b(z_i) < \sum_i n_i g(z_i) ,

   *where* :math:`\bar b` *is 1 for the normal law and* :math:`\min(1/4, e^{-z^+})`
   *for the logistic, then* :math:`C(a, s)` *falls with* :math:`a` *from* :math:`A`
   *on, at no less than a fixed rate.*

*Proof.* 1: :math:`u_i` rises with :math:`a`, and :math:`G \ge 0`. 2: every
:math:`u_i` and :math:`G(z_i)` is its value at :math:`A` times
:math:`e^{a - A}`, so :math:`C` is its constant and :math:`e^{a - A}` times a number
below 0. 3: the slope of :math:`C` in :math:`a` is
:math:`\sum_F n_i \mu_i J_i s g'(z_i) - \sum n_i g(z_i)`. :math:`g' \le 1` for the
normal law, and :math:`g' = g (1 - g) \le \min(1/4, e^{-z^+})` for the logistic. The
bounds on :math:`g'` do not rise with :math:`z`, and :math:`g` does not fall. So the
slope is at most its bound at the least :math:`z_i`, for all larger :math:`a` and
every :math:`s` in the range. :math:`\blacksquare`

**What the code works out.** A strip :math:`s_1 \le s \le s_2` is covered by the two
regions of Theorem A8 and boxes between them. A box whose corner is above the level
is halved. When none is left, no fit in the strip, at any :math:`a` and
:math:`\beta`, is above the level. The level is the fit's log-likelihood
:math:`L` and :math:`10^{-6}`. Strips are taken from the fit's :math:`s` down to 0
and up to an end :math:`S` that is reported. *This is a computation*, on doubles, in
the steps of Theorems A6 to A8. The largest of the terms' sizes times
:math:`64 \cdot 2.2 \cdot 10^{-16}` is added to each sum. :math:`\mu` that do not
balance quite are replaced by some that do: the change that is needed is bounded, and
added to the :math:`\mu_i` that multiply the :math:`u_i` and to the constant. *Assumed,
and not proven:* that the library's ``exp``, ``log`` and ``log_ndtr`` are right to
that share.

**Theorem A9.** (there is a peak) *Let the strips cover* :math:`0 \le s \le S` *with
the level* :math:`L + 10^{-6}`, *and let some ceilings on* :math:`0 \le s \le
\epsilon` *and at* :math:`s = S` *be below* :math:`L`. *Then* :math:`\ell` *on the
support has a peak with* :math:`s` *between* :math:`\epsilon` *and* :math:`S`, *at
most* :math:`10^{-6}` *above the fit.*

*Proof.* Let :math:`L^-  < L` be above those ceilings. Take a sequence of points of
the support with :math:`\epsilon \le s \le S` along which :math:`\ell` tends to its
upper limit on that set, which is at least :math:`L`. It is enough that it is bounded:
then it gathers at a point where :math:`\ell`, being continuous, has that value, and
:math:`s` is neither :math:`\epsilon` nor :math:`S` there, as :math:`\ell \le L^-`
at both. So the point is highest near itself: a peak.

If :math:`a \to \infty` on a part, Theorem A8 (2 and 3) gives
:math:`\ell \to -\infty`. If :math:`a \to -\infty`, every :math:`u_i \to 0` and
:math:`G(z_i) \to 0`. Then :math:`\ell` tends to no more than

.. math::

    K = \sup_\beta \left[ \sum_F n_i \log \beta' Z_i - \sum_i n_i x_i \beta' Z_i
    \right] ,

over the :math:`\beta` with every :math:`\beta' Z_i \ge 0`, up to a set that shrinks to that one, as
:math:`\ell` is highest over a bounded set of :math:`\beta` (step 4 of Theorem A3
bounds :math:`\beta` evenly while the :math:`h_0(x_i)` and :math:`H_0(x_i)` are
bounded). But for any :math:`s \le \epsilon`, letting :math:`a \to -\infty` with a
:math:`\beta` near the best comes as near to :math:`K`. So :math:`K \le L^-`. If
:math:`a` stays bounded, :math:`\beta` does, by step 4 of Theorem A3.
:math:`\blacksquare`

**Theorem A10.** (a peak beside the fit, by enclosures) *Let* :math:`L` *be twice
differentiable on a closed box around the fit* :math:`p_0`. *Write*
:math:`p = p_0 + T q`, *with* :math:`T T'` *near the inverse of the information. If
at every point of the box the matrix of second derivatives in* :math:`q` *is within*
:math:`e < 1` *of minus the unit matrix, in the norm, and the ball*
:math:`|q| \le 2 |\gamma| / (1 - e)` *is in the box, with* :math:`\gamma` *the slope
in* :math:`q` *at the fit, then there is exactly one point of slope 0 in the box, it
is a peak, and it is in that ball.*

*Proof.* In the box :math:`L \le L(p_0) + |\gamma| |q| - (1 - e) |q|^2 / 2` by
Taylor's formula. On the edge of the ball that is at most :math:`L(p_0)`, the value
at its middle, and outside the ball it is less. So either some point inside the ball is
above the edge, and the highest is inside, or nothing in the ball is above the fit, and
the fit is a highest point itself. Either way there is a point of slope 0 in the ball.
:math:`L` is strictly concave on the box, so it is the only one, and the highest in
the box. :math:`\blacksquare`

*What it needs of a likelihood:* a formula, for which a range of the value and of the
first and second derivatives can be worked out over a box, each operation rounded
outwards (``utils/enclosures.py``). *What it gives:* a peak near the fit, and that it is
the only one in the box. It says nothing of the rest: *the highest point* is not
proven by it. Together with the strips it gives: no fit with :math:`s \le S` is more
than :math:`10^{-6}` higher. The peak has to be one of the model with its support:
the code checks that every :math:`h_i` and :math:`H_i` is above 0 all over the
ball. Logs, quotients and sums of the data are worked out with ranges too, from the times
and covariates as given. A fit held at a hazard of 0 is not covered.

``ExcessHazard``
----------------

Unit :math:`i` has the weight :math:`n_i > 0`, the covariates :math:`Z_i`, the time
:math:`D_{ik}` watched in interval :math:`k`, and, if it is an event, the population's
rate :math:`p_i \ge 0` at it. With :math:`r_i = e^{\beta' Z_i}`, the log-likelihood
is a constant and :math:`\sum_k \ell_k(\lambda_k, \beta)`,

.. math::

    \ell_k = \sum_{i \in E_k} n_i \log(p_i + \lambda_k r_i) - \lambda_k \sum_i n_i
    D_{ik} r_i , \qquad \lambda_k \ge 0 ,

with :math:`E_k` the events in :math:`k`. In every interval some unit was watched.
Let every event have :math:`D_{ik} > 0` in its own interval.

**Lemma E1.** *At any* :math:`\beta`, :math:`\ell_k` *is concave in* :math:`\lambda_k`
*and has a highest point. It is at 0 exactly if*

.. math::

    \sigma_k(\beta) = \sum_{i \in E_k} \frac{n_i r_i}{p_i} - \sum_i n_i D_{ik} r_i
    \le 0 .

*It is the only one.*

*Proof.* It is a sum of logs of lines, and a line whose slope is below 0. So it is
concave, and falls to :math:`-\infty`. :math:`\sigma_k` is its slope at 0. If there
are events the slope falls strictly, and if not it is below 0 everywhere.
:math:`\blacksquare`

**Theorem E2.** (where an excess of 0 is best at every coefficient) *Suppose that for
every distinct row* :math:`\zeta` *of the covariates*

.. math::

    \sum_{i \in E_k, \, Z_i = \zeta} \frac{n_i}{p_i} \;\le\; \sum_{i : \, Z_i =
    \zeta} n_i D_{ik} .

*Then* :math:`\lambda_k = 0` *is best at every* :math:`\beta`. *If every interval is
so, the best answer is no excess anywhere, and no coefficient has an effect.*

*Proof.* :math:`\sigma_k(\beta)` is the sum over :math:`\zeta` of
:math:`e^{\beta' \zeta}` times the difference of the two sides. :math:`\blacksquare`

Call these intervals *settled*. They are the only ones that the code leaves out of a
proof.

**Theorem E3.** (no covariates, or groups) *Without covariates a best answer exists,
and it is each interval's own. With one interval, and covariates that give each of*
:math:`p + 1` *groups a rate of its own (their rows, with a 1 before each, are
independent), let* :math:`\sigma^g` *be a group's slope at a rate of 0. A best answer
exists if and only if every* :math:`\sigma^g > 0`, *or none is.*

(A group is made of units that were watched, for a time above 0.)

*Proof.* Without covariates each :math:`\lambda_k` is free: Lemma E1. With groups the
log-likelihood is a sum of functions as in Lemma E1, each of
:math:`\eta_g = \lambda e^{\beta' \zeta_g}`. The :math:`(\lambda, \beta)` with
:math:`\lambda > 0` give every vector :math:`\eta` of numbers above 0, once each, and
:math:`\lambda = 0` gives :math:`\eta = 0`. Each function has one highest point,
at 0 where :math:`\sigma^g \le 0` and above 0 elsewhere. If all are above 0, or all
are 0, some :math:`(\lambda, \beta)` gives them. If they are mixed, none does, and
numbers above 0 come as near to them as wanted: the upper limit is not reached.
:math:`\blacksquare`

**Theorem E4.** (covariates that separate) *Leave out the settled intervals. For an
interval* :math:`k` *and a distinct row* :math:`\zeta` *watched in it, let*
:math:`\sigma_k^\zeta` *be the left side less the right side in Theorem E2. Suppose
that numbers* :math:`\dot\theta_k` *and a* :math:`\dot\beta` *have*
:math:`\dot\theta_k + \dot\beta' \zeta = 0` *wherever* :math:`\sigma_k^\zeta > 0`,
*and* :math:`\le 0` *elsewhere. Suppose too that in some interval* :math:`k_0` *every
row has* :math:`\sigma > 0` *or moves down, with one of each kind. Then there is no
best answer.*

*Proof.* Move :math:`\log \lambda_k` by :math:`t \dot\theta_k` and :math:`\beta` by
:math:`t \dot\beta`. A row with :math:`\sigma_k^\zeta \le 0` has a part of the
log-likelihood that does not rise with its :math:`\lambda_k e^{\beta' \zeta}`, by
Lemma E1 for that row alone, and that number does not rise. The parts of the others
stay. So the log-likelihood never falls along the way. Suppose that
:math:`(\lambda, \beta)` were best. If :math:`\lambda_{k_0} > 0`: a row of
:math:`k_0` moves down, and has :math:`\sigma \le 0` and time watched, so its part is
strictly higher at a lower rate: a contradiction. If :math:`\lambda_{k_0} = 0`: go
along the way, which changes nothing in :math:`k_0` and lowers nothing elsewhere. The
slope :math:`\sigma_{k_0}` there, divided by the common factor of the rows that stay,
tends to the sum over the rows with :math:`\sigma > 0` of
:math:`e^{\beta' \zeta} \sigma_{k_0}^\zeta > 0`, as every other row's share goes to 0.
So far enough along, a small :math:`\lambda_{k_0} > 0` is better: a contradiction.
:math:`\blacksquare`

A row of :math:`k_0` with :math:`\sigma = 0` exactly may also stay still: it adds nothing to
that sum. The code lets a row stay that it cannot tell from 0, to :math:`10^{-9}` of its
terms. *That such a slope is not below 0 is assumed.*

**Which side is exact.** With several intervals, or covariates that are not groups,
Theorem E4 is *enough* for there to be none. When there is a best answer is known only
through Theorem E7 for one covariate, and through Theorem E5 for the fit in hand. Else
*open*.

**How many peaks.** *More than one, the most not known.* Events at the times 1, 8 and 4
with the covariate 0, 2 and 3 and the population rates 0.1, 0.1 and 0.01 have two peaks:
near :math:`\beta = -0.6`, where the log-likelihood is -6.2840 (but for the constant), and
near :math:`\beta = 1.92`, where it is -6.9246, with -6.9260 between them and the limits
-7.8078 and -6.9515. A peak can also be lower than a limit, and then there is no best
answer. Six units with one covariate have a peak and a higher limit as :math:`\beta \to \infty` (times 1.4, 1.7, 5.4, 2.1,
3.4, 1.8; running the third and fourth; covariate 3, 0, 1, 1, 2, 3; population rates
0.02, 0.02, 0.002, 0.002, 1, 0.2). So a climb does not reach the best answer from every
start. In the case of Theorem E5 every peak is a highest point.

**Theorem E5.** (concave data) *Let every event outside the settled intervals have*
:math:`p_i = 0` *or* :math:`p_i D_{ik} \ge 1`. *Let the fit have* :math:`\lambda_k = 0`
*in the settled intervals and in a set* :math:`V` *of others, and* :math:`\lambda_k =
e^{\theta_k}` *in the rest,* :math:`R`. *Let*

.. math::

    Q(\theta_R, \beta) = \sum_{k \in R} \ell_k(e^{\theta_k}, \beta)
    + \sum_{k \in V} \max_{\lambda \ge 0} \ell_k(\lambda, \beta) .

*Then* :math:`Q` *is concave, no value of the log-likelihood is above it (up to the
constant of the settled intervals), and where* :math:`\sigma_k(\beta) < 0` *for every*
:math:`k \in V` *it is the log-likelihood with* :math:`\lambda_k = 0` *in* :math:`V`,
*with the same slopes. So planes tangent to that log-likelihood at such points are
ceilings of the whole, and Theorem 5 of* :doc:`../Proofs That a Fit Has a Solution`
*applies to them.*

*Proof.* The part of one event in :math:`\eta = \theta_k + \beta' Z_i` is
:math:`\log(p_i + e^\eta) - D_{ik} e^\eta`. Its second derivative is
:math:`e^\eta \left[ p_i / (p_i + e^\eta)^2 - D_{ik} \right]`, not above 0 if
:math:`p_i = 0` or :math:`1 / p_i \le D_{ik}`. That of a unit without an event is
:math:`-D_{ik} e^\eta`. The time watched in earlier intervals is of the second kind.
So :math:`\ell_k(e^\theta, \beta)` is concave in :math:`(\theta, \beta)` together. The
upper limit of a concave function over some of its variables is concave in the others,
where it is finite. Over :math:`\theta \in \mathbb{R}` it is the
:math:`\max_{\lambda \ge 0}`, as :math:`\ell_k` is continuous at
:math:`\lambda = 0`. (An event with :math:`p_i = 0` makes it
:math:`-\infty` there, and then its maximum is not at 0.) So :math:`Q` is concave.
The settled intervals add the same at every :math:`\beta` by Theorem E2. Where
:math:`\sigma_k(\beta) < 0` the maximum is at 0 by Lemma E1, and so it is near that
:math:`\beta`, as :math:`\sigma_k` is continuous. :math:`\blacksquare`

It is not enough that the events in :math:`R` are concave, or that the intervals in
:math:`V` are best at 0 at the fit: with another :math:`\beta` one of them can be best
above 0, and higher than the fit. The code asks for the condition on every event
outside the settled intervals, and for :math:`\sigma_k < 0`, clear of rounding, at
every point at which it lays a plane.

**Theorem E6.** (one covariate, a ceiling over a range) *Let* :math:`P(\beta)` *be the
highest log-likelihood over the rates at one covariate's coefficient. For*
:math:`\beta \in [\beta_0 - \tau, \beta_0 + \tau]`

.. math::

    P(\beta) \le c + \sum_k \max_{\pm} \; \sup_{\lambda \ge 0} \left[ \sum_{E_k} n_i
    \log(p_i + \lambda \, r_i^0 e^{\pm \tau (Z_i - \bar z_k)}) - \lambda T_k \right] ,

*with* :math:`r_i^0 = e^{\beta_0 Z_i}`, :math:`T_k = \sum_i n_i D_{ik} r_i^0`
*and* :math:`\bar z_k` *the mean of* :math:`Z` *with the weights* :math:`n_i D_{ik}
r_i^0`.

*Proof.* Put :math:`\lambda e^{(\beta - \beta_0) \bar z_k}` in the place of
:math:`\lambda`, which ranges over the same numbers. Then
:math:`\ell_k` is, with :math:`h = \beta - \beta_0`,
:math:`\sum n_i \log(p_i + \lambda r_i^0 e^{h (Z_i - \bar z_k)}) - \lambda \sum n_i
D_{ik} r_i^0 e^{h (Z_i - \bar z_k)}`. By :math:`e^q \ge 1 + q` the last sum is at
least :math:`T_k`. The rest is convex in :math:`h`, as
:math:`\log(p + e^{q})` is convex in :math:`q`, so highest at an end.
:math:`\blacksquare`

(The code takes the larger of the two sums over :math:`k`, one for each sign. That is
also a ceiling: the sum over the intervals, each with a :math:`\lambda` of its own, is
convex in :math:`h`.) Each upper limit over :math:`\lambda` is bounded and not searched
for: for any :math:`c_i > 0`,
:math:`\log(p_i + \lambda a_i) \le \log c_i + (p_i + \lambda a_i) / c_i - 1`, and with
the :math:`c_i` large enough that :math:`\sum n_i a_i / c_i \le T_k` the right side less
:math:`\lambda T_k` is highest at :math:`\lambda = 0`.

**Theorem E7.** (one covariate, existence) *Let* :math:`P_+` *be the highest value over
the rates of the likelihood in which each interval keeps only its units with the
largest covariate* :math:`z_k^*` *watched in it, each other event adding*
:math:`n_i \log p_i`. *Then* :math:`P(\beta) \to P_+` *as* :math:`\beta \to \infty`,
*and likewise* :math:`P_-` *for* :math:`\beta \to -\infty`. *A best answer with some*
:math:`\lambda_k > 0` *exists if some* :math:`P(\beta) > \max(P_+, P_-)`, *and none
exists if* :math:`P(\beta) < \max(P_+, P_-)` *for every* :math:`\beta`.

*Proof.* Put :math:`\lambda_k e^{-\beta z_k^*}` in the place of :math:`\lambda_k`. The
units at :math:`z_k^*` keep :math:`r = 1`, and the others have
:math:`r_i = e^{\beta (Z_i - z_k^*)} \to 0`. At any fixed rates the likelihood tends to
the one named, so :math:`\liminf P \ge P_+`. The best rates stay bounded, as those
units' time watched is above 0, and on bounded rates the likelihood tends to its limit
evenly if every other event has :math:`p_i > 0`, so :math:`\limsup P \le P_+`. (If one
has :math:`p_i = 0` its part goes to :math:`-\infty` evenly, and :math:`P_+ = -\infty`.)
:math:`P` is continuous. If it is above both limits somewhere, it has a highest point,
and the rates are those of Lemma E1. They are not all 0: with all rates 0 the likelihood
is :math:`\sum n_i \log p_i` at every :math:`\beta`, and neither limit is below that, as a
limit is highest over rates that include 0. If it is below one of them everywhere, that limit
is its upper limit, and is not reached. :math:`\blacksquare`

**Theorem E8.** (one covariate, far off) *Let* :math:`B > 0`, *let* :math:`z_k^*` *be as in
Theorem E7 and* :math:`T_k^*` *the time watched, by weight, of the units at it in interval*
:math:`k`. *For* :math:`\beta \ge B`

.. math::

    P(\beta) \le c + \sum_k \sup_{\lambda \ge 0} \left[ \sum_{E_k} n_i \log \left(
    p_i + \lambda e^{B (Z_i - z_k^*)} \right) - \lambda T_k^* \right] .

*Let every event below its* :math:`z_k^*` *have* :math:`p_i > 0`. *For each lower value*
:math:`\zeta` *watched in* :math:`k` *let* :math:`\sigma_k^\zeta` *be as in Theorem E4. Suppose
that the nearest,* :math:`\zeta_1`, *has* :math:`\sigma_k^{\zeta_1} < 0`, *and, if some have*
:math:`\sigma_k^\zeta > 0`, *that*

.. math::

    B \, (\zeta_1 - \zeta_2) \ge \log \frac{\sum_\zeta \max(\sigma_k^\zeta, 0)}{-
    \sigma_k^{\zeta_1}} ,

*with* :math:`\zeta_2` *the highest of those. If this holds in every interval that has a lower
value, then* :math:`P(\beta) \le P_+` *for* :math:`\beta \ge B`, *and if* :math:`P < P_+` *somewhere then* :math:`P(\beta) < P_+` *for
every* :math:`\beta > B`. *The same holds on the other side.*

*Proof.* Put :math:`\lambda e^{-\beta z_k^*}` in the place of :math:`\lambda`. An event then has
:math:`\lambda e^{\beta (Z_i - z_k^*)}`, at most what it is at :math:`B`, as
:math:`Z_i \le z_k^*` (its unit was watched there). The units below :math:`z_k^*` have time
watched, and leaving it out only raises the sum. That is the first part. For the second,
:math:`\log(p + \lambda r) \le \log p + \lambda r / p` at the lower events. So
:math:`\ell_k` is at most its part from the units at :math:`z_k^*`, plus the
:math:`n_i \log p_i` of the lower events, plus

.. math::

    \lambda \sum_{\zeta < z_k^*} e^{\beta (\zeta - z_k^*)} \sigma_k^\zeta \;\le\; \lambda
    e^{\beta (\zeta_1 - z_k^*)} \left[ \sigma_k^{\zeta_1} + e^{-\beta (\zeta_1 - \zeta_2)}
    \sum_\zeta \max(\sigma_k^\zeta, 0) \right] \le 0 .

What is left, at its highest over the rates and added up, is :math:`P_+`. For
:math:`\beta > B` the last term is below 0 if :math:`\lambda > 0`. So :math:`P(\beta) = P_+`
only if the best rates there are 0 in every interval with a lower value. The parts of the
other intervals do not move with :math:`\beta`, so with the same :math:`\lambda` (measured
from :math:`z_k^*`) the value :math:`P_+` is had at every :math:`\beta`, and :math:`P` is
nowhere below it. :math:`\blacksquare`

"No best answer" is said where the higher limit is above :math:`P` everywhere: by the second
part from some :math:`B` on, or by the first, and by Theorem E6 between.

A tie of :math:`P` with a limit is left undecided by the code.

**The fit in hand.** ``"verified"`` is claimed where Theorem E2 holds of every
interval, where the rates share nothing (Theorem E3, each rate bracketed by the sign
of its slope), and where Theorem E5 gives a ceiling within :math:`10^{-6}`. On request,
``maximum_check()`` covers the line with Theorem E6 for one covariate: a computation on
doubles, with an allowance for rounding as above. With several covariates and data that
are not concave nothing is proven.

``Distributional``: a spread on covariates
------------------------------------------

The law of :math:`y`, the age or its log, has a place :math:`x_i' m` and a spread.
With :math:`b_i` one over the spread (a Weibull's shape)

.. math::

    z_i = b_i (y_i - x_i' m) , \qquad b_i = b_0 e^{w_i' g} , \quad b_0 > 0 .

:math:`x_i` has a 1 in it, :math:`w_i` has not, and is measured from its mean over the
failures, by weight. Rows are failures at known ages (:math:`F`, of the weight
:math:`R > 0`), units still running and units found failed, all watched from the
start. Put :math:`c = b_0 m`, so that :math:`z_i = e^{w_i' g} u_i` with
:math:`u_i = b_0 y_i - x_i' c`. As the :math:`w_i` of the failures add to 0,

.. math::

    \ell(b_0, c, g) = R \log b_0 + \sum_i n_i \, l_i(z_i) ,

where :math:`l_i` is the log density :math:`h`, or the log of the chance of being above
:math:`z`, or below it. The laws are the seven of :doc:`../Proofs That a Fit Has a
Solution`, whose :math:`h` is strictly concave and smooth, with its highest value at 0.
So every :math:`l_i` is strictly concave, and the logs of chances are below 0.

The theorems are of this likelihood: no penalty, both parameters under their usual links (the
log of a scale, a shape or a spread, a place itself), and no parameter held but coefficients at
0, which leave a column out. Nothing is claimed of other fits.

**Theorem D1.** (groups) *Let the rows of* :math:`w` *with a 1 before each be* :math:`G`
*distinct rows, independent, as many as there are parameters of the spread. Let*
:math:`X_s` *be the rows* :math:`x_i` *of the group* :math:`s`, *and let the ranks of the*
:math:`X_s` *add to the number of columns of* :math:`X`, *which are independent. Then
the likelihood is a product of one likelihood to a group, with no parameter in common.
There is a best answer if and only if each group has one, and it is made of theirs.*

*Proof.* The :math:`G` values of :math:`\log b` are any :math:`G` numbers, each choice
from one :math:`(b_0, g)`, as the matrix of the rows is square and invertible. The map
that takes :math:`m` to the vectors :math:`X_1 m, \ldots, X_G m` is one-to-one, as the
columns of :math:`X` are independent. It goes into the product of the column spaces,
whose dimension is the sum of the ranks, so the same as that of :math:`m`: it reaches
every element. So the choices in the groups are free of each other, and a sum of
functions of separate variables is highest where each is. :math:`\blacksquare`

(Each group is then a regression with one spread, or one law: Theorems 1 to 3 of
:doc:`../Proofs That a Fit Has a Solution` where it has a place alone.)

**Theorem D2.** (existence) *Suppose that for every direction* :math:`d \ne 0` *of*
:math:`g` *no* :math:`m` *has* :math:`y_i = x_i' m` *at all failures with*
:math:`w_i' d > 0`, *and that the* :math:`x_i` *of the failures span the whole space.
Then there is a best answer.*

*Proof.* There are :math:`A` and :math:`k > 0` with :math:`h(z) \le A - k |z|`
(Lemma 2 of that page). As the other rows add at most 0,

.. math::
    :label: spread

    \ell \le R \log b_0 + R A - k b_0 \sum_F n_i e^{w_i' g} |y_i - x_i' m| .

*Far off in* :math:`g`. Let :math:`|d| = 1`. There are
failures with :math:`w_i' d > 0`: with none, every :math:`m` would do. Let :math:`2 \epsilon` be the
least such :math:`w_i' d`. For directions :math:`d'` near :math:`d` those failures have
:math:`w_i' d' \ge \epsilon`. The least of :math:`\sum n_i |y_i - x_i' m|` over them, for
all :math:`m`, is reached (it is a distance to a linear space) and so is some
:math:`D > 0`. So at :math:`g = r d'`, :eq:`spread` is at most
:math:`R \log b_0 + R A - k b_0 e^{r \epsilon} D`, and at its best :math:`b_0`

.. math::

    \ell \le R \left[ \log \frac{R}{k D} - 1 + A \right] - R \, r \, \epsilon .

The directions are a closed and bounded set, so finitely many such neighbourhoods cover
them, and with the least :math:`\epsilon` and :math:`D` of these the bound holds for all.
So :math:`\ell \to -\infty` as :math:`|g| \to \infty`, whatever :math:`b_0` and :math:`c`
do.

*With* :math:`g` *bounded.* The sum in :eq:`spread` is at least some :math:`D' > 0`,
since the failures are on no plane. So :math:`\ell \to -\infty` if :math:`b_0 \to 0` or
:math:`b_0 \to \infty`. If :math:`b_0` stays between two numbers above 0 and
:math:`|c| \to \infty`, some failure has :math:`|x_i' c| \to \infty` on a part of the
sequence, and :math:`\ell \to -\infty`. The points as good as any given one are then a
closed and bounded set with :math:`b_0 > 0`. :math:`\blacksquare`

**Theorem D3.** (no upper limit) *Suppose that some* :math:`d \ne 0` *and* :math:`m`
*have: every failure with* :math:`w_i' d \ge 0` *is at* :math:`y_i = x_i' m`; *every
running unit with* :math:`w_i' d \ge 0` *has* :math:`y_i \le x_i' m`, *and every one
found failed* :math:`y_i \ge x_i' m`. *Then* :math:`\ell` *has no upper limit.*

*Proof.* Let :math:`\tau < 0` be above every negative :math:`w_i' d`. Keep :math:`m`, and
let :math:`g = r d`, :math:`b_0 = e^{-r \tau}`, so that :math:`b_i = e^{r v_i}` with
:math:`v_i = w_i' d - \tau`. If :math:`v_i > 0` then :math:`w_i' d \ge 0`: a failure has
:math:`z_i = 0`, and a unit running or found failed a chance of at least that at 0. If
:math:`v_i < 0` then :math:`z_i \to 0`, and every :math:`l_i(z_i) \to l_i(0)`. So
the sum over the rows is bounded below, and :math:`R \log b_0 = -R \tau r \to \infty`.
:math:`\blacksquare`

**Which side is exact.** D1 is exact, group by group. D2 and D3 are *enough*. Between
them are data in which a plane goes through the failures with :math:`w_i' d > 0` and not
through, or not rightly past, the units with :math:`w_i' d = 0`: not known in general.
(With one covariate on both the place and the spread, failures alone and running units,
``_no_ceiling.py`` claims more, that its test is exact. That is *not proven* here.)

**How many peaks.** At a given :math:`g`, one: :math:`\ell` is strictly concave in
:math:`(b_0, c)` under the hypotheses of Theorem D2. Over :math:`g` *more than one, the
most not known*: a Normal with one mean and a spread to each of two groups, with failures
at 0, 0.1, 0.2, 0.3 and at 4, 4.1, 4.2, 4.4, has two, near 0.153 and 4.17. With 4.3 in
the place of 4.4 the data are their own mirror image, and the two are equally good. So a
climb need not reach the best answer.

**Theorem D4.** (a ceiling at every :math:`g`) *Let* :math:`\psi_i(s) = \sup_z
[l_i(z) - s z]`, *and* :math:`P(g)` *the highest* :math:`\ell` *at* :math:`g`. *Let
numbers* :math:`s_i` *and a* :math:`g_0` *be such that* :math:`q_i = n_i s_i e^{w_i'
g_0}` *has* :math:`\sum q_i x_i = 0` *and* :math:`K = -\sum q_i y_i > 0`. *Then for every*
:math:`d`

.. math::

    P(g_0 + d) \le R \log \frac{R}{K} - R + \sum_i n_i \, \psi_i(s_i e^{-w_i' d}) .

*Proof.* :math:`l_i(z) \le s z + \psi_i(s)` for every :math:`s`. At
:math:`g_0 + d` take :math:`s = s_i e^{-w_i' d}`. As
:math:`z_i = e^{w_i' (g_0 + d)} u_i`, :math:`\sum n_i s_i e^{-w_i' d} z_i = \sum q_i u_i
= b_0 \sum q_i y_i - c' \sum q_i x_i = -K b_0`. And
:math:`R \log b_0 - K b_0 \le R \log(R / K) - R`. :math:`\blacksquare`

(With the :math:`s_i = l_i'(z_i)` at the best :math:`(b_0, c)` for :math:`g_0`, the
:math:`q_i` are level, :math:`K = R / b_0`, and the two sides are equal at
:math:`d = 0`.)

**Theorem D5.** (over a box) *With* :math:`t = w_i' d`, :math:`\psi_i(s_i e^{-t})` *is
convex in* :math:`t` *for a failure, and* :math:`\psi_i(s_i e^{-t}) + t^2 / 2` *is for a
unit running or found failed. So over a box of* :math:`d` *the ceiling of Theorem D4 is
at most its largest value over the corners, each with*
:math:`\tfrac12 \sum_{i \notin F} n_i (w_i' d)^2` *added.*

*Proof.* Let :math:`\sigma = s_i e^{-t}`, and :math:`z(\sigma)` the place with
:math:`l_i'(z) = \sigma`. :math:`\psi_i' (\sigma) = -z`, and :math:`z'(\sigma) = 1 /
l_i''(z)`. So the first derivative of :math:`\psi_i(s_i e^{-t})` in :math:`t` is
:math:`\sigma z`, and the second

.. math::

    -\sigma \frac{d (\sigma z)}{d \sigma} = \frac{l_i'(z)^2}{-l_i''(z)} - z \, l_i'(z) .

For a failure :math:`z \, l_i'(z) \le 0`, as :math:`h` is highest at 0 and concave. For
the log of a chance, with :math:`\varphi = e^h`,

.. math::

    z \, l_i'(z) = \frac{\int (v \varphi(v))' \, dv}{\int \varphi(v) \, dv}
    = \text{the mean of } 1 + v h'(v) \text{ over the range} \le 1 ,

the integrals being over the range whose chance it is, since :math:`v \varphi(v) \to 0`
at its infinite end. So the second derivative is at least 0, or at least
:math:`-1`. (At an end of the slopes that :math:`l_i` has, :math:`\psi_i` is infinite
or its limit, and stays convex in this sense.) A convex function over a box is highest at
a corner, and :math:`t^2 \ge 0`. :math:`\blacksquare`

**A Normal or LogNormal on failures alone.** Here the log of the spread is
:math:`g_0 + w_i' g`, so that :math:`g` has the other sign. With :math:`\kappa_i = n_i e^{-2 w_i'
g}` and :math:`Q(\kappa)` the least of :math:`\sum \kappa_i (y_i - x_i' m)^2`, the best
:math:`g_0` gives :math:`P(g) = -\tfrac{R}{2} (\log(Q / R) + 1)` and a constant.

**Theorem D6.** *Over a box of* :math:`d` *with every* :math:`w_i' d \le 1/2`,
:math:`Q` *at* :math:`g + d` *is at least the least, over the corners, of* :math:`Q` *with
the weights* :math:`\kappa_i (1 - 2 w_i' d)`.

*Proof.* :math:`e^{-2t} \ge 1 - 2t \ge 0`, and :math:`Q` does not fall as a weight rises.
:math:`Q` is the least of functions linear in the weights, so concave in them, and those
are linear in :math:`d`. A concave function over a box is least at a corner.
:math:`\blacksquare`

**The fit in hand.** Far off, the bound in the proof of Theorem D2, or for the Normal
:math:`P \le -\tfrac{R}{2} (\log(Q_S / R) + 1) - R r \epsilon` with :math:`Q_S` the least
sum over the failures :math:`S` that have :math:`w_i' d \le -\epsilon`, is below the fit
from some distance on. The directions are cut into finitely many pieces of the faces of a
cube, each with one :math:`S`. Inside, boxes are covered by Theorems D5 and D6, down to
the fit's log-likelihood and :math:`10^{-6}`. *This is a computation* on doubles, with the
allowance for rounding of the first part. *Assumed, and not proven:* the accuracy of the
library's functions; and where :math:`\psi` is a search (a Normal's and a GumbelLEV's
chances), that it brackets the top, which is tested by the sign of the slope on either
side.

``AcceleratedLife``: a life that is a line in one stress
--------------------------------------------------------

The law is a Weibull, an Exponential or a LogNormal, with its scale (the median of a
LogNormal) :math:`\alpha + \gamma S`, above 0 at every stress tested. Let :math:`w_i` be
the stress measured from the lowest, 0, to the highest, 1. The lines above 0 at both are

.. math::

    c \, \rho_i(t) , \qquad \rho_i(t) = (1 - t)(1 - w_i) + t w_i , \qquad c > 0 ,
    \; 0 < t < 1 ,

each once: the scale is :math:`c (1 - t)` at the lowest stress and :math:`c t` at the
highest. Then with :math:`y` the log age and :math:`r_i(t) = \log \rho_i(t)`

.. math::

    z_i = b (y_i - r_i(t)) - a , \qquad a = b \log c , \qquad \ell = R \log b
    + \sum_i n_i \, l_i(z_i)

and a constant, :math:`b` being 1 for an Exponential. Rows are failures (at least one),
running units and units found failed, all at ages above 0 and watched from the start.

**Theorem L1.** (a ceiling at every :math:`t`) *Let* :math:`P(t)` *be the highest*
:math:`\ell` *at* :math:`t`. *Let* :math:`\sum n_i s_i = 0` *and* :math:`K(t) = -\sum n_i
s_i (y_i - r_i(t)) > 0`. *Then* :math:`P(t) \le R \log(R / K(t)) - R + \sum n_i
\psi_i(s_i)`, *and with* :math:`b = 1` *held,* :math:`P(t) \le \sum n_i \psi_i(s_i) -
K(t)`, *whatever the sign of* :math:`K`.

*Proof.* :math:`l_i(z_i) \le s_i z_i + \psi_i(s_i)`, and :math:`\sum n_i s_i z_i = -b
K(t)`. The rest is as in Theorem D4. :math:`\blacksquare`

**Theorem L2.** (over a range of :math:`t`) *Let* :math:`q_j` *be the sum of the*
:math:`n_i s_i` *at the stress* :math:`j`, *with* :math:`r_j` *its* :math:`r`. *On* :math:`[t_1, t_2]` *with*
:math:`0 < t_1`, :math:`t_2 < 1`, :math:`K` *is at least the smaller of its two values at
the ends, with* :math:`q_j r_j(t)` *replaced by* :math:`q_j` *times a tangent of*
:math:`r_j` *wherever* :math:`q_j < 0`. *On* :math:`(0, t_2]` *the same holds if the
highest stress has* :math:`q_j \le 0` *and its* :math:`q_j r_j(t)` *is replaced by*
:math:`q_j r_j(t_2)`; *and likewise at 1 with the lowest.*

*Proof.* :math:`K(t) = -\sum n_i s_i y_i + \sum_j q_j r_j(t)`. :math:`r_j` is the log of
a linear function, so concave. For :math:`q_j > 0` so is :math:`q_j r_j`. For
:math:`q_j < 0`, :math:`r_j` is at most its tangent, so :math:`q_j r_j` is at least
:math:`q_j` times it, which is linear. The sum is concave, and least at an end. The
highest stress has :math:`r_j = \log t`, which rises, so for :math:`q_j \le 0`
:math:`q_j r_j(t) \ge q_j r_j(t_2)`. Every other :math:`r_j` is finite at 0.
:math:`\blacksquare`

**Theorem L3.** (existence) *Suppose that ceilings from Theorems L1 and L2 on* :math:`(0,
t_1]` *and on* :math:`[t_2, 1)` *are below* :math:`P(t)` *for some* :math:`t`, *and that*
:math:`[t_1, t_2]` *is covered by finitely many ranges on each of which some* :math:`s_i`,
*each inside the open range of slopes of its* :math:`l_i`, *have* :math:`\sum n_i s_i = 0`
*and* :math:`K > 0`. *Then there is a best answer.*

*Proof.* The points as good as the one given have :math:`t \in [t_1, t_2]`. Take one of
the ranges. Raise, or lower, the :math:`s` of a failure by so little that it stays in its
range and :math:`K \ge \kappa > 0`, with the same formula for :math:`K`. Then
:math:`\sum n_i s_i = \pm \epsilon`, and

.. math::

    \ell \le R \log b - \kappa b \mp \epsilon a + C ,

with both signs. So :math:`\ell \le R \log b - \kappa b - \epsilon |a| + C`, which goes to
:math:`-\infty` as :math:`b \to 0`, as :math:`b \to \infty` or as :math:`|a| \to \infty`.
So those points are a closed and bounded set with :math:`b > 0`. For an Exponential,
:math:`b = 1` and the same bound is used for :math:`a` alone. :math:`\blacksquare`

*This condition rests on a computation.* The next one is on the data alone.

**Theorem L4.** (existence, from the data) *Suppose that at the lowest stress and at the
highest some unit failed at a known age or was still running. Suppose that one failed at a
known age or was found failed at a stress above the lowest, and one (it may be the same) at a
stress below the highest. Suppose too, but for an
Exponential, that no* :math:`\alpha + \gamma S`, *0 or above at every stress tested, is the
age of every failure at its stress. Then there is a best answer.*

*Proof.* Let :math:`\alpha_0 = c (1 - t)` and :math:`\alpha_1 = c t` be the scales at the
lowest and the highest stress. They are any two numbers above 0, one pair for each
:math:`(c, t)`, and the scale of row :math:`i` is :math:`A_i = (1 - w_i) \alpha_0 + w_i
\alpha_1`, with :math:`z_i = b (y_i - \log A_i)`. A failure adds at most :math:`n_i (\log b
+ C)`, less :math:`k |z_i|` as in Lemma 2 of the other page, and any other row at most 0.
Take a sequence of :math:`(\alpha_0, \alpha_1, b)` that leaves every closed and bounded set
of numbers above 0, and go to a part on which all three have limits in :math:`[0,
\infty]`.

- :math:`b \to 0`: the failures add at most :math:`R (\log b + C) \to -\infty`.
- :math:`b` *has a limit between* (always so for an Exponential). If :math:`\alpha_0 \to 0`,
  the unit at the lowest stress has :math:`z \to \infty`: the log density of a failure, and
  the log of a running unit's chance, go to :math:`-\infty`. So too for
  :math:`\alpha_1 \to 0` at the highest. If neither does, one of them goes to
  :math:`\infty`: :math:`\alpha_1`, say, and with it every :math:`A_i` above the lowest stress.
  The unit of the second kind there has :math:`z \to
  -\infty`, and the log density of a failure, and the log of the chance of having failed,
  go to :math:`-\infty`. Nothing else grows.
- :math:`b \to \infty`. If some failure keeps :math:`|y_i - \log A_i| \ge \delta > 0` on a
  part, then :math:`\ell \le R (\log b + C) - k n_i \delta b \to -\infty`. If none does,
  every failure has :math:`A_i \to e^{y_i}`. If both limits of the scales are finite, the
  line through them is 0 or above, and is the age of every failure at its stress, which was
  ruled out. If one is :math:`\infty`, :math:`\alpha_1` say, the unit of the second kind above the
  lowest stress has :math:`A_i \to \infty`. It is not
  a failure, as :math:`e^{y_i}` is finite, so it was found failed: its log chance is at most
  :math:`C - k |z_i|` with :math:`|z_i| \ge b` from some point on (the chance of being below
  :math:`z < 0` falls at least so fast, by Lemma 2), which outweighs :math:`R \log b`.

So :math:`\ell \to -\infty` along a part of every such sequence, and the points as good as
any given one are a closed and bounded set. :math:`\blacksquare`

It is *enough*. What data have no best answer is *open*.

**How many peaks.** At a given :math:`t` one, as :math:`\ell` is concave in :math:`(a,
b)`. Over :math:`t` *more than one, the most not known*: Exponential failures at 0.048,
33.34, 0.8 and 0.252, one at each of the stresses 1, 3, 4 and 8, have two, near
:math:`t = 0.016` and :math:`t = 0.9988`. So a climb need not reach the best answer.

**The fit in hand.** :math:`(0, 1)` is cut into ranges, halved until the ceiling of
Theorems L1 and L2 is at most the fit's log-likelihood and :math:`10^{-6}`, and at the two
ends below the fit. *This is a computation* on doubles, with the allowance for rounding of
the first part. *Assumed, and not proven:* the library's accuracy, and that slopes that
are level only to rounding cost no more than four times their first-order effect.

What is open here
-----------------

- Additive hazards: data that meet none of Theorems A1 to A4 and A11; the number of peaks;
  a hazard of 0 that holds the fit; for a best answer and the ceilings, units found
  failed, intervals, late entry and windows; for the ceilings, a Gamma and the baselines of three and more
  parameters. (With a Weibull or a Gompertz baseline :doc:`additive_weibull` has a ceiling over every shape, which
  leaves fewer of these open.)
- ``ExcessHazard``: several covariates.
- ``Distributional``: the data between Theorems D2 and D3; intervals and windows; a Gamma
  with a shape on covariates.
- ``AcceleratedLife``: which data have no best answer, for a life on a line; several
  stresses in a life that is a sum; intervals and windows; a life model of the user's own.
