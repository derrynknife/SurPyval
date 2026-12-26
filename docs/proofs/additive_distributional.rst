:orphan:

Proofs: Additive Hazards and Excess Hazards
===========================================

What is proven of the additive hazards models and of ``ExcessHazard``, for
maximum likelihood, in the four parts of :doc:`../Proofs That a Fit Has a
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
   unit. A unit with* :math:`d' Z_i > 0` *is helped;*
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

*Any other unit* has :math:`e_i = d' Z_i \ge 0`: it is in the support, and
:math:`H_i` has a finite limit. A failure at :math:`A` has
:math:`h_i \ge h_0(A) \to \infty`. A failure before :math:`A` has
:math:`h_i \ge d' Z_i > 0` by 3.

So every row's part of :math:`\ell` is bounded below, and that of the failures at
:math:`A` or later, of which there is one, goes to :math:`\infty`.
:math:`\blacksquare`

With :math:`A` the last failure of all, the late units are those that outlived it.
With no late units, condition 1 asks nothing. This is the case "no unit outlived
the last failure, and some coefficients add to the hazard of every failure before
it and take from none".

**Theorem A2 (the baseline gathers at an earlier failure, and some failures
lose).** *Let 1 and 2 of Theorem A1 hold, and let the baseline be a Weibull or a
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

**Which side is exact.** Theorems A1 and A2 are *enough* for there to be none. They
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

The three steps cover every path, straight or not: nothing is assumed of a sequence
but that it leaves the closed and bounded sets.

*An earlier step.* That a failure in a balance has a bounded hazard, and that a later
balance has to pay for the baseline, is all that is used of the covariates.

*In plain words.* Among units whose covariates are all 0, two failures at different
times, or a failure and a unit still running at a later time, are enough for a
Normal, LogNormal, Logistic, LogLogistic and Gamma. For a Weibull or a Gumbel one
such unit must also have been seen as late as the last failure of all.

**Theorem A4 (a Weibull or a Gumbel, in groups).** *Suppose that every unit has at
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

How many peaks, and convergence
-------------------------------

- *Exponential, Rayleigh*: one (Theorem A5), or a flat set of equally good points. A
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

**Theorem A6 (a ceiling at every place and spread).** *Let* :math:`\mu_i > 0`,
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

**Theorem A7 (over a box).** *Let* :math:`(a_0, s_0)` *be the middle of a box with the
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

**Theorem A8 (far off).** *Let* :math:`s_1 \le s \le s_2`.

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

**Theorem A9 (there is a peak).** *Let the strips cover* :math:`0 \le s \le S` *with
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

**Theorem A10 (a peak beside the fit, by enclosures).** *Let* :math:`L` *be twice
differentiable on a closed box around the fit* :math:`p_0`. *Write*
:math:`p = p_0 + T q`, *with* :math:`T T'` *near the inverse of the information. If
at every point of the box the matrix of second derivatives in* :math:`q` *is within*
:math:`e < 1` *of minus the unit matrix, in the norm, and the ball*
:math:`|q| \le 2 |\gamma| / (1 - e)` *is in the box, with* :math:`\gamma` *the slope
in* :math:`q` *at the fit, then there is exactly one point of slope 0 in the box, it
is a peak, and it is in that ball.*

*Proof.* In the box :math:`L \le L(p_0) + |\gamma| |q| - (1 - e) |q|^2 / 2` by
Taylor's formula. On the edge of the ball that is at most :math:`L(p_0)`, and outside
it below it. So the highest point over the closed ball can be taken inside or, if on
the edge, the fit is as high; either way there is a point of slope 0 in the ball.
:math:`L` is strictly concave on the box, so it is the only one, and the highest in
the box. :math:`\blacksquare`

*What it needs of a likelihood:* a formula, for which a range of the value and of the
first and second derivatives can be worked out over a box, each operation rounded
outwards (``utils/enclosures.py``). *What it gives:* a peak near the fit, and that it is
the only one in the box. It says nothing of the rest: *the highest point* is not
proven by it. Together with the strips it gives: no fit with :math:`s \le S` is more
than :math:`10^{-6}` higher. The peak has to be one of the model with its support:
the code checks that every :math:`h_i` and :math:`H_i` is above 0 all over the
ball. A fit held at a hazard of 0 is not covered.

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

**Theorem E2 (where an excess of 0 is best at every coefficient).** *Suppose that for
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

**Theorem E3 (no covariates, or groups).** *Without covariates a best answer exists,
and it is each interval's own. With one interval, and covariates that give each of*
:math:`p + 1` *groups a rate of its own (their rows, with a 1 before each, are
independent), let* :math:`\sigma^g` *be a group's slope at a rate of 0. A best answer
exists if and only if every* :math:`\sigma^g > 0`, *or none is.*

*Proof.* Without covariates each :math:`\lambda_k` is free: Lemma E1. With groups the
log-likelihood is a sum of functions as in Lemma E1, each of
:math:`\eta_g = \lambda e^{\beta' \zeta_g}`. The :math:`(\lambda, \beta)` with
:math:`\lambda > 0` give every vector :math:`\eta` of numbers above 0, once each, and
:math:`\lambda = 0` gives :math:`\eta = 0`. Each function has one highest point,
at 0 where :math:`\sigma^g \le 0` and above 0 elsewhere. If all are above 0, or all
are 0, some :math:`(\lambda, \beta)` gives them. If they are mixed, none does, and
numbers above 0 come as near to them as wanted: the upper limit is not reached.
:math:`\blacksquare`

**Theorem E4 (covariates that separate).** *Leave out the settled intervals. For an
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

**Which side is exact.** With several intervals, or covariates that are not groups,
Theorem E4 is *enough* for there to be none. When there is a best answer is known only
through Theorem E7 for one covariate, and through Theorem E5 for the fit in hand. Else
*open*.

**How many peaks.** *More than one, the most not known.* Six units with one covariate
have a peak and a higher limit as :math:`\beta \to \infty` (times 1.4, 1.7, 5.4, 2.1,
3.4, 1.8; running the third and fourth; covariate 3, 0, 1, 1, 2, 3; population rates
0.02, 0.02, 0.002, 0.002, 1, 0.2). So a climb does not reach the best answer from every
start. In the case of Theorem E5 every peak is a highest point.

**Theorem E5 (concave data).** *Let every event outside the settled intervals have*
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

**Theorem E6 (one covariate, a ceiling over a range).** *Let* :math:`P(\beta)` *be the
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

**Theorem E7 (one covariate, existence).** *Let* :math:`P_+` *be the highest value over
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
and the rates are those of Lemma E1. If it is below one of them everywhere, that limit
is its upper limit, and is not reached. :math:`\blacksquare`

A tie of :math:`P` with a limit is left undecided by the code.

**The fit in hand.** ``"verified"`` is claimed where Theorem E2 holds of every
interval, where the rates share nothing (Theorem E3, each rate bracketed by the sign
of its slope), and where Theorem E5 gives a ceiling within :math:`10^{-6}`. On request,
``maximum_check()`` covers the line with Theorem E6 for one covariate: a computation on
doubles, with an allowance for rounding as above. With several covariates and data that
are not concave nothing is proven.

What is open here
-----------------

- Additive hazards: data that meet none of Theorems A1 to A4; the number of peaks; a
  hazard of 0 that holds the fit; units found failed, intervals, late entry and
  windows; for the ceilings, a Gamma, Gompertz and the baselines of three and more
  parameters.
- ``ExcessHazard``: several covariates.
- ``Distributional`` with covariates on the spread, and ``AcceleratedLife`` with a
  life that is a line in the stress: their arguments are in the docstrings of
  ``_by_groups.py``, ``_normal_spread.py``, ``_spread_lines.py`` and
  ``_linear_life.py``, and are still to be written out here.
