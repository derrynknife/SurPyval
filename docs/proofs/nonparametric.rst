:orphan:

Proofs: Non-Parametric Maximum Likelihood
=========================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemma 1; Theorems 1, 2, 3, 4, 5, 6, 7, 9, 10, 11,
19, 27, 28, 33, 35, 36 and 41. In Lean with limits: Theorem 18 (left out: that with no
events every best one is 0); Theorem 21 (left out: that pooling gives the isotonic
regression); Theorem 34 (left out: a hazard without an end); Theorem 37 (left out: that
independent lives give the binomial numbers); Theorem 39 (left out: the other two
estimates); Theorem 40 (left out: counts above 1, and that two of the bounds are
reached). Everything else is worked out here, and Lean has not checked it, also where
this page calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

This page is about the estimates that maximise a likelihood over every
distribution, or every mean function: ``KaplanMeier``, ``CompetingRisks``,
``MultiState``, ``Turnbull``, ``BivariateTurnbull`` and the panel-count models.
It proves on which data there is a best answer, when it is the only one, and how
far a fit in hand can be from it.

**Nothing here rests on an algorithm converging.** The theorems on the fit in
hand (3, 14, 15, 19, 25 and 31) hold for *any* masses or mean function, however they
were found. Theorems 4 and 17 say which of the package's searches are proven to
converge, and `What is not proven`_ which are not.

**Checked by a machine.** Lemma 1 and Theorems 1 to 7, 9 to 11, 18 (but for the last
sentence: that 0 is a best one with no events is proven, and not that there is no
other), 27, 28, 33 to 37 and 39 to 41 are also proven in Lean, a program that checks
every step of a proof, in the files of ``docs/proofs/lean`` in the source repository.
So are the ceiling of Theorem 19, and that a fit that meets its condition with
:math:`a = 1`, and expects as many events as there were, is a best one, and that the
isotonic regression of Theorem 21 is best, but not that pooling finds it. The
``README.md`` there says which statement is which theorem, and what of the text round
a theorem is left out. Theorems 8, 12 to 17, 20, 22 to 26, 29 to 32, 38 and 42 are
proven on this page only. Theorems 43 to 49 are worked out here, and nobody but who wrote
them has read them: nothing is called proven by them. What Lean checks is the mathematics, and not that the
package's code does what the theorems speak of, nor its rounding.

There are finitely many rows, each with a count or weight :math:`n_i > 0`, and
:math:`N = \sum_i n_i`. The logarithm of 0 is :math:`-\infty`.

Masses on sets
--------------

Each row says that what was observed is in a set :math:`B_i`: a point or an
interval of time (``Turnbull`` without truncation), a rectangle
(``BivariateTurnbull``), or a set of pairs of a time and a cause
(``CompetingRisks`` with interval censored rows). For a probability :math:`P`
the log-likelihood is :math:`\ell(P) = \sum_i n_i \log P(B_i)`.

**Lemma 1.** *For a point* :math:`x` *let* :math:`I(x)` *be the rows whose set
holds it. Take one point for each* :math:`I(x)` *that is not part of a larger
one. Then for every* :math:`P` *there is a* :math:`Q` *on those finitely many
points with* :math:`\ell(Q) \ge \ell(P)`.

*Proof.* There are finitely many different sets of rows. The mass of the points
with one of them, :math:`I(x)`, is moved to a chosen point whose set of rows
includes it. Each row that held the mass still does. :math:`\blacksquare`

So let the chosen points be :math:`1, \dots, K`, with :math:`A_{ik} = 1` where
row :math:`i` holds point :math:`k` and 0 elsewhere. The likelihood is

.. math::

    \ell(p) = \sum_i n_i \log (A p)_i , \qquad p_k \ge 0 , \quad
    \sum_k p_k = 1 .

For one lifetime the points stand for Turnbull's innermost intervals, for two
for the maximal intersections. Every row holds some point.

**Theorem 1.** *There is always a best answer.*

*Proof.* The masses form a closed and bounded set. :math:`\ell` is continuous on
it, as a function with values in :math:`[-\infty, 0]`, and finite where every
mass is above 0. :math:`\blacksquare`

**Theorem 2.** :math:`\ell` *is concave, so there is one height and no lower
peak. The probability* :math:`(A p)_i` *of each row is the same at every best
answer. The best answers are the* :math:`p \ge 0` *with those probabilities and
sum 1.*

*Proof.* A sum of logarithms of linear functions is concave, and a concave
function has no peak below its highest value. Halfway between two best answers
:math:`\ell` is at least the mean of its two values, so equal to it, and so is
each term. The logarithm is strictly concave, so :math:`(A p)_i` is the same at
both. Masses that share all of them share :math:`\ell`. :math:`\blacksquare`

**Theorem 3.** (The fit in hand.) *Let* :math:`p` *be any masses with*
:math:`\ell(p) > -\infty` *and* :math:`G_k = \sum_i n_i A_{ik} / (A p)_i`. *Then
for every distribution* :math:`P`

.. math::

    \ell(P) - \ell(p) \le \max_k G_k - N ,

*and the right side is 0 exactly at a best answer.*

*Proof.* By Lemma 1 take :math:`P` as masses :math:`q`. As :math:`\log x \le x -
1`, the left side is at most :math:`\sum_i n_i (A q)_i / (A p)_i - N = \sum_k
q_k G_k - N`, and the masses :math:`q` add to 1. Also :math:`\sum_k p_k G_k =
N`, so the right side is at least 0. If it is 0, :math:`p` is a best answer. If
:math:`G_k > N`, moving a little mass to :math:`k` raises :math:`\ell` at the
rate :math:`G_k - N`, and :math:`p` is not one. :math:`\blacksquare`

**Theorem 4.** (Convergence.) *Let* :math:`p^0` *have every mass above 0, and*
:math:`p^{t+1}_k = p^t_k G_k(p^t) / N` *(the EM, or self-consistency,
algorithm). Then* :math:`\ell(p^t)` *never falls, and for every best answer*
:math:`p^*`

.. math::

    \ell(p^*) - \ell(p^t) \le \frac{N}{t + 1} \sum_k p^*_k \log
    \frac{p^*_k}{p^0_k} .

*From equal masses the right side is at most* :math:`N \log K / (t + 1)`.

*Proof.* The masses always add to 1. *It never falls:* with :math:`p = p^t`,
:math:`p' = p^{t+1}` and :math:`u = A p`, Jensen's inequality gives

.. math::

    \log \frac{(A p')_i}{u_i} \ge \sum_k \frac{A_{ik} p_k}{u_i} \log
    \frac{p'_k}{p_k} , \quad \text{so} \quad \ell(p') - \ell(p) \ge N \sum_k
    p'_k \log \frac{p'_k}{p_k} \ge 0 .

*The rate:* let :math:`u^* = A p^*`. Where :math:`p^*_k > 0`, Theorem 3's
derivative is :math:`N` at :math:`p^*`, so the weights :math:`n_i A_{ik} / (N
u^*_i)` add to 1 over :math:`i`. By Jensen again

.. math::

    \log \frac{G_k(p)}{N} = \log \sum_i \frac{n_i A_{ik}}{N u^*_i}
    \frac{u^*_i}{u_i} \ge \sum_i \frac{n_i A_{ik}}{N u^*_i} \log
    \frac{u^*_i}{u_i} .

Multiply by :math:`p^*_k` and add over :math:`k`: with :math:`d_t = \sum_k p^*_k
\log (p^*_k / p^t_k)`, which is never below 0,

.. math::

    d_t - d_{t+1} = \sum_k p^*_k \log \frac{G_k(p^t)}{N} \ge \frac{1}{N}
    \left[ \ell(p^*) - \ell(p^t) \right] .

Add this over the first :math:`t + 1` steps. The left sides add to at most
:math:`d_0`, and the last shortfall is the least. :math:`\blacksquare`

**Theorem 5.** (One lifetime.) *Without truncation the masses of* ``Turnbull``'s
*innermost intervals are the same at every best answer.*

*Proof.* Number the intervals in their order and let :math:`F_k` be the mass of
the first :math:`k`. Each row holds a run of them, from :math:`a_i + 1` to
:math:`b_i` with :math:`a_i < b_i`, and by Theorem 2 fixes :math:`F_{b_i} -
F_{a_i}`. An innermost interval ends where some row's set ends, so every
:math:`k \ge 1` is some :math:`b_i`: :math:`F_k` is fixed once :math:`F_{a_i}`
is, with :math:`a_i < k`. As :math:`F_0 = 0`, all are, one after another.
:math:`\blacksquare`

Where *inside* its interval a mass lies is never determined: the likelihood does
not see it.

With two lifetimes, or causes that were not recorded, the masses themselves can
be free. Three units, failed from cause a at 1, from cause b at 5, and from an
unrecorded cause in :math:`(2, 3]`: the best answers give a third to each row,
and the third in :math:`(2, 3]` may be split between the causes in any way. By
Theorem 2 the best answers are the solutions of linear equations and
inequalities, which the package examines as such.

Exact formulas
--------------

**Theorem 6.** (Kaplan-Meier.) *The rows are failures at known times and running
units, some first watched at an entry time* :math:`e_i`, *whose likelihood is
that of its record given survival past* :math:`e_i`. *Let the failure times be*
:math:`x_1 < \dots < x_m`, *with* :math:`d_j` *failures and* :math:`r_j` *units
at risk. There is a best answer exactly when the Kaplan-Meier estimate is above
0 at every entry time. Then the estimate is one.*

*Proof.* Take any distribution that gives every row a chance above 0 and every
entry a survival above 0, and let :math:`h_j` be its chance of a failure at
:math:`x_j` for a unit that has survived until then. A unit's chance is a
product: over the failure times between its entry and its end a factor
:math:`1 - h_j`, at its own failure :math:`h_j`, and for not failing at any
other time a factor of at most 1. So

.. math::

    e^{\ell} \le \prod_j h_j^{d_j} (1 - h_j)^{r_j - d_j} \le \prod_j \left(
    \frac{d_j}{r_j} \right)^{d_j} \left( 1 - \frac{d_j}{r_j} \right)^{r_j -
    d_j} ,

as each factor is highest at its share :math:`d_j / r_j`, and only there. The
Kaplan-Meier estimate has those shares and no mass between the failure times (nor
before the end of any running unit after the last of them). If it is above 0 at
each entry, it reaches the product.

If it is not, some :math:`d_j = r_j` with an entry at or after :math:`x_j`. To
reach the product a distribution needs :math:`h_j = 1`, so no survival past
:math:`x_j`, and gives that entry a chance of 0, which is not allowed. But
:math:`h_j` close to 1, with the other shares as they are, comes as close to the
product as one likes. So the product is the least upper bound and nothing reaches
it. :math:`\blacksquare`

In plain words: *there is none exactly when, at some time, every unit being
watched fails, and another unit enters at that time or later.*

It is the only best answer up to what follows the last time watched, and up to
the times at which nobody is at risk: the shares are fixed at every failure
time, and mass may lie only where no factor below 1 results.

The curves :math:`\exp(-\sum_{x_j \le x} d_j / r_j)` (Nelson-Aalen) and
Fleming-Harrington's have shares below :math:`d_j / r_j` at a failure time, so
with any failure they are *not* a best answer. (Fleming-Harrington's is above
Nelson-Aalen's hazard and still below :math:`-\log(1 - d_j / r_j)`: its hazard
is :math:`\sum_{l < d} 1 / (r - l) \le \sum_{l < d} \log \frac{r - l}{r - l -
1}`, with :math:`\log \frac{s}{s - 1} > \frac{1}{s}`, and the right side adds to
:math:`\log \frac{r}{r - d}`.)

**Theorem 7.** (Aalen-Johansen.) *With the failures split by cause,*
:math:`d_{jk}` *of cause* :math:`k`, *the same holds of the pair of the time and
the cause, with the shares* :math:`h_{jk} = d_{jk} / r_j`: *the cumulative
incidences are a best answer, under the condition of Theorem 6.*

*Proof.* As before, with the factor :math:`\prod_k h_{jk}^{d_{jk}} (1 - \sum_k
h_{jk})^{r_j - d_j}`. By :math:`\log x \le x - 1`, applied to each share over its
best value, a product :math:`\prod_k h_k^{d_k}` with shares that add to 1 is
highest at :math:`h_k = d_k / \sum_l d_l`. :math:`\blacksquare`

**Theorem 8.** (Several states.) *For spells in the states of a Markov process,
each given the state that it was entered in, the Aalen-Johansen transition
probabilities are always a best answer.*

*Proof.* The parameters are now the chances :math:`h_{gh}(x)` of a move from
:math:`g` to :math:`h` at each time, for each state. The likelihood is at most
the product of Theorem 7's factors over the times and the states :math:`g`, each
with its own free chances, and the estimate reaches it. No row is divided by a
chance of having survived: a spell is given its state at its start. So no share
of 1 is excluded. :math:`\blacksquare`

Where nobody is at risk in a state its chances are free.

What the Nelson-Aalen and Fleming-Harrington estimates are the answer to
------------------------------------------------------------------------

By Theorem 6 neither is the most likely distribution. Each is the answer to another question. This section
says to which. The estimates and most of what follows are known; the names are from memory and not looked up: Nelson (1969, 1972), Altshuler (1970),
Aalen (1978), Johansen (1983), Fleming and Harrington (1984), and Rényi (1953) for Theorem 38. No source is claimed for the bound in Theorem 35 or
the integral in Theorem 37 (b).

The rows are those of Theorem 6. :math:`H` is a cumulative hazard: :math:`H \ge 0`, never falling, 0 at the start. Nelson and Aalen's
rises by :math:`d_j / r_j` at each failure time :math:`x_j`, and Fleming and Harrington's by

.. math::

    \frac{1}{r_j} + \frac{1}{r_j - 1} + \dots + \frac{1}{r_j - d_j + 1} ,

for whole numbers :math:`d_j`. (Running units and late entry are in :math:`r_j`; running units can have weights.) As the estimate of the survival each is :math:`e^{-H}`.

**Theorem 33.** (Balance.) *Of the cumulative hazards that rise at the failure times alone, Nelson and Aalen's is the only one that expects, up to every
failure time* :math:`t`, *as many failures as were seen:*

.. math::

    \sum_i n_i \left[ H(\min(x_i, t)) - H(\min(e_i, t)) \right] = \sum_{i \text{ failed}, \; x_i \le t} n_i .

*Proof.* Let :math:`a_j` be the steps. Unit :math:`i` gains :math:`a_j` where :math:`e_i < x_j \le x_i` and :math:`x_j \le t`. So the left side is
:math:`\sum_{x_j \le t} r_j a_j`, and the right side :math:`\sum_{x_j \le t} d_j`. They agree at every failure time exactly if :math:`r_j a_j =
d_j` for every :math:`j`. :math:`\blacksquare`

Agreement in total alone, over the whole time, is not enough to single it out. Nor is it the only one if :math:`H` may rise at other times too.

**Theorem 34.** (The Poisson form.) *For any cumulative hazard* :math:`H`, *as a measure, let a unit add* :math:`e^{-H(e_i, x_i]}` *to the likelihood, and a failure*
:math:`H\{x_i\}` *besides, each to the power* :math:`n_i`. *Nelson and Aalen's* :math:`H` *makes this highest, on all data. Any other that is as high has the same steps at
the failure times.*

*Proof.* With :math:`a_j = H\{x_j\}`, :math:`H(e_i, x_i]` is at least the sum of the :math:`a_j` with :math:`e_i < x_j \le x_i`. So the product is at most
:math:`\prod_j a_j^{d_j} e^{-r_j a_j}`, and equal to it if :math:`H` rises at the failure times alone. By :math:`\log x < x - 1` for :math:`x = a_j r_j / d_j \ne 1`
each factor is highest at :math:`a_j = d_j / r_j`, and only there. :math:`\blacksquare`

*How it differs from Theorem 6.* There a unit that lives past :math:`x_j` has the factor :math:`1 - h_j`, and one that fails at it :math:`h_j`: the chances of one
trial for each unit. Here they are :math:`e^{-a_j}` and :math:`a_j e^{-a_j}`, those of a Poisson count of 0 and of 1, as if a unit could fail more than
once. So this is not the likelihood of the rows under a distribution, and its best answer is not the best distribution. For small steps the two differ little:
:math:`1 - h` and :math:`e^{-h}` by :math:`h^2 / 2`. No condition on the entries is needed here, as a step of 1 or more leaves :math:`e^{-H}` above 0.

**Theorem 35.** (Order.) *At every time*

.. math::

    S_{KM} \le e^{-H_{FH}} \le e^{-H_{NA}} .

*Without ties, all* :math:`d_j = 1`, *the last two are the same. Up to a time by which* :math:`d_j < r_j` *at every failure time,*

.. math::

    e^{-H_{NA}} - S_{KM} \le e^{-H_{NA}} \sum_{x_j \le t} \frac{d_j^2}{2 r_j (r_j - d_j)} .

*Proof.* Step by step. Each of the :math:`d_j` terms :math:`1 / (r_j - l)` is at least :math:`1 / r_j`. And by the remark after Theorem 6 :math:`\sum_{l <
d} 1 / (r - l) \le -\log(1 - d / r)`. For the last claim let :math:`x = d_j / r_j < 1`. Then :math:`-\log(1 - x) - x = \sum_{k \ge 2} x^k / k \le \tfrac12 x^2 / (1 - x)`,
which is :math:`d_j^2 / (2 r_j (r_j - d_j))`. With :math:`g` the sum of these, :math:`S_{KM} \ge e^{-H_{NA}} e^{-g} \ge e^{-H_{NA}} (1 - g)`. :math:`\blacksquare`

**Theorem 36.** (Ties pulled apart.) *Move failures that are tied at one time to times of their own, in any order, so near that no entry, no last sight of a running unit and no
other failure changes its place among them. Running units last seen at the tied time stay at risk throughout. Then Nelson and Aalen's steps at the new times add to Fleming and Harrington's step at the old one.*

*Proof.* At the first of the :math:`d` new times all :math:`r` are at risk, at the next one fewer, and so on: the steps are :math:`1 / r, 1 / (r - 1), \dots, 1 / (r - d + 1)`. :math:`\blacksquare`

So the choice between the two is a choice of what a tie means. The next theorem says it with averages.

**Theorem 37.** (Averages.) *Let there be finitely many times. At time* :math:`j` *let* :math:`R_j` *units be at risk, however that came about, and let the number* :math:`D_j` *that fail be, given*
:math:`R_j`, *binomial with the chance* :math:`p_j` *for each. A step with nobody at risk is 0.*

*(a) Failures happen at set times only,* :math:`p_j` *being the hazard at time* :math:`j`. *Then*

.. math:: E \sum_j \frac{D_j}{R_j} = \sum_j p_j \Pr(R_j > 0) .

*(b) Lives are continuous,* :math:`a_j > 0` *of the cumulative hazard goes by in interval* :math:`j`, *so* :math:`p_j = 1 - e^{-a_j}`, *units enter and are withdrawn between the intervals only, and each failure is
recorded at the end of its interval. Then*

.. math::

    E \sum_j \sum_{l < D_j} \frac{1}{R_j - l} = \sum_j \int_0^{a_j} \Pr(\text{somebody is left when } u \text{ of } a_j \text{ has gone by}) \, du ,

*while* :math:`E (D_j / R_j) \le 1 - e^{-a_j} < a_j`.

*Proof.* (a) Given :math:`R_j = k > 0` the mean of :math:`D_j` is :math:`k p_j`.

(b) Let :math:`A_k` be the mean of :math:`\sum_{l < D} 1 / (k - l)` for a binomial :math:`D` of :math:`k` units with the chance :math:`p`. Give the number at risk one unit more. If :math:`D = l` among the first :math:`k`, the sum for
:math:`k + 1` units is :math:`\sum_{j < l} 1 / (k - j) + 1 / (k + 1)` where the new unit fails too, and less than that by :math:`1 / (k + 1 - l)` where it does not. So :math:`A_{k + 1} = A_k + \tfrac{1}{k + 1} - (1 - p) \, E
\tfrac{1}{k + 1 - D}`. As :math:`\binom{k}{l} / (k + 1 - l) = \binom{k + 1}{l} / (k + 1)`, the last term is :math:`(1 - p^{k + 1}) / (k + 1)`, the chance that not all of :math:`k + 1` fail, over :math:`k + 1`. So :math:`A_{k + 1} =
A_k + p^{k + 1} / (k + 1)`, and :math:`A_k = \sum_{i = 1}^{k} p^i / i`. On the other side, when :math:`u` has gone by, somebody of :math:`k` is left with the chance :math:`1 - (1 - e^{-u})^k`. The integral of this over :math:`[0, a]` is 0 for :math:`k =
0`, and grows by :math:`\int_0^a (1 - e^{-u})^k e^{-u} du = p^{k + 1} / (k + 1)` from :math:`k` to :math:`k + 1`. The two are the same. For the last claim use (a) and :math:`1 - e^{-a} < a`. :math:`\blacksquare`

So **where failures can only happen at set times, Nelson and Aalen's sum is right on average**, but for the chance that nobody is left. Fleming and Harrington's is then too high: :math:`\sum_{i \le k} p^i / i` for :math:`p`. **Where lives are
continuous and the ties come from rounding, Fleming and Harrington's is right on average**, but for the same chance, and Nelson and Aalen's too low. With 12 units, all watched from the start and none withdrawn, over three times (worked out exactly):

.. list-table::
   :header-rows: 1
   :widths: 40 20 20 20

   * - 
     - True sum
     - Nelson-Aalen
     - Fleming-Harrington
   * - Set times, :math:`p_j = 0.25`
     - 0.75
     - 0.7500
     - 0.8629
   * - Rounded, :math:`a_j = 0.3`
     - 0.90
     - 0.7775
     - 0.8998

**All of this is about the cumulative hazard, and not about the reliability.** In both worlds the true reliability at the times of the ties is :math:`\prod_j (1 - p_j)`, over the times until then;
where the ties come from rounding, :math:`1 - p_j = e^{-a_j}`. At set times that is not :math:`e^{-\sum p_j}` but less. So there too :math:`e^{-H}` of Nelson and Aalen is too high on average, although its :math:`H` is right on average.

Where every unit is watched from the start and followed to its failure or to the last time, Kaplan and Meier's estimate of the reliability is right on average, exactly: it is the number of units left over :math:`n`, and each is left with the
chance :math:`\prod_j (1 - p_j)`. By Theorem 35 the other two are nowhere below it, in any sample, and Nelson and Aalen's
nowhere below Fleming and Harrington's. So on average both are too high or right, and Fleming and Harrington's is no further from the truth than Nelson and Aalen's. With 20 units and four times, :math:`1 - p_j = e^{-0.6}`, the means are (worked out exactly):

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Time
     - 1
     - 2
     - 3
     - 4
   * - True reliability
     - 0.549
     - 0.301
     - 0.165
     - 0.091
   * - Kaplan-Meier
     - 0.549
     - 0.301
     - 0.165
     - 0.091
   * - Fleming-Harrington
     - 0.560
     - 0.319
     - 0.186
     - 0.114
   * - Nelson-Aalen
     - 0.641
     - 0.413
     - 0.269
     - 0.179

So where failures happen at set times Nelson and Aalen's is right on average for the *cumulative hazard*, and not for the reliability. This is about averages only: the typical error of one
estimate is another matter, and with few units and few failures it can be smallest for Nelson and Aalen's reliability.

**Theorem 38.** (Every unit followed to its failure.) *Let* :math:`n` *independent lives have the same continuous distribution, with the cumulative hazard* :math:`\Lambda`, *and let* :math:`X_{(i)}` *be the*
:math:`i`-*th failure. Then Nelson and Aalen's estimate at it is*

.. math:: \frac1n + \frac{1}{n - 1} + \dots + \frac{1}{n - i + 1} = E \, \Lambda(X_{(i)}) .

*Proof.* :math:`\Lambda` of a life has the chance :math:`e^{-u}` to be above :math:`u`. So :math:`\Lambda(X_{(i)}) > u` exactly if at most :math:`i - 1` of :math:`n` are below :math:`u`, and its mean is :math:`\sum_{l < i} \binom{n}{l} \int_0^\infty (1
- e^{-u})^l e^{-(n - l) u} du`. With :math:`v = 1 - e^{-u}` the integral is :math:`\int_0^1 v^l (1 - v)^{n - l - 1} dv = l! \, (n - l - 1)! / n!`, and times :math:`\binom{n}{l}` it is :math:`1 / (n - l)`. :math:`\blacksquare`

What Fleming and Harrington's estimate keeps of the other two
-------------------------------------------------------------

It is the default estimator of ``Turnbull``. The next four theorems say what it has from each of the others, and what it has not. In all of them the :math:`d_j` are whole numbers. No source is claimed for
Theorems 39 to 41, nor for (a) and (b) of Theorem 42.

**Theorem 39.** (What singles it out.) *Let the step of a cumulative hazard at a failure time be a number* :math:`f(r, d)` *that depends on the number* :math:`r` *at risk and the number* :math:`d` *that fail alone,*
:math:`1 \le d \le r`. *Let (i)* :math:`f(r, 1) = 1 / r`, *as Nelson and Aalen's without ties, and (ii)* :math:`f(r, d) = f(r, 1) + f(r - 1, d - 1)` *for* :math:`d \ge 2`: *the sum stays the same if one of the tied failures is put just before the others.
Then* :math:`f` *is Fleming and Harrington's step.*

*Proof.* Use (ii) :math:`d - 1` times: :math:`f(r, d) = f(r, 1) + f(r - 1, 1) + \dots + f(r - d + 1, 1)`, and by (i) this is :math:`\sum_{l < d} 1 / (r - l)`. That sum has (i) and (ii). :math:`\blacksquare`

Kaplan and Meier's step :math:`-\log(1 - d / r)` has (ii) and not (i): it starts from :math:`-\log(1 - 1 / r)`, and is infinite at :math:`d = r`. Nelson and Aalen's :math:`d / r` has (i) and not (ii).

*Recording ages more coarsely.* Let failure times :math:`x_1 < \dots < x_q` all be recorded as :math:`x_q`, and let no unit enter, and no running unit be last seen, from :math:`x_1` until just before :math:`x_q`. Then :math:`r_{j + 1} = r_j - d_j`, and at the one time
:math:`r_1` are at risk and :math:`d_1 + \dots + d_q` fail. By (ii) the step there is the sum of the :math:`q` steps. So from there on the estimate is what it was. The same is so of Kaplan and Meier's, and not of Nelson and Aalen's. If a unit
does enter or leave in between, all three can change.

**Theorem 40.** (It never says 0.) *Let there be* :math:`n` *units, that enter at* :math:`m` *different ages in all (*:math:`m = 1` *without late entry). Then at every age*

.. math:: e^{-H_{FH}} \ge e^{-m (1 + 1/2 + \dots + 1/n)} \ge \frac{1}{(e n)^m} ,

*and* :math:`e^{-H_{FH}} \ge e^{-D}` *with* :math:`D` *the number of failures until then.*

*Proof.* Pull the ties apart (Theorem 36). Now each failure adds one over the number at risk at it. From one age of entry to the next nobody comes in, so from one failure to the next the number at risk falls by 1 or more. So there those
numbers are different whole numbers from 1 to :math:`n`, and what they add is at most :math:`1 + 1/2 + \dots + 1/n \le 1 + \log n`. There are :math:`m` such stretches, the last without an end. And each failure adds at most 1. :math:`\blacksquare`

Kaplan and Meier's is 0 from the first time at which all at risk fail. With late entry that can be early, with most of the units still to come (this is when Theorem 6 has no best answer). By Theorem 35 Nelson and Aalen's estimate is above 0 too, and no lower. Two of the bounds are
reached: one unit after another, each failing before the next one enters, give :math:`e^{-D}`, and :math:`n` units from the start that all fail give the other.

**Theorem 41.** (More and more units.) *Let there be finitely many times. At time* :math:`j` *let* :math:`R_j` *units be at risk, however that came about, and let the number* :math:`D_j` *that fail be, given* :math:`R_j`, *binomial with the chance*
:math:`p_j < 1`. *Let the number of units grow, with the times and the* :math:`p_j` *held, so that every* :math:`R_j \to \infty` *in probability. Then, in probability,*

.. math:: S_{KM} \to \prod_j (1 - p_j) , \qquad e^{-H_{FH}} \to \prod_j (1 - p_j) , \qquad e^{-H_{NA}} \to e^{-\sum_j p_j} .

*The last is larger, if some* :math:`p_j > 0`.

*Proof.* Given :math:`R_j = r > 0` the variance of :math:`D_j / R_j` is at most :math:`1 / (4 r)`, so by Chebyshev :math:`D_j / R_j \to p_j`. This gives the first and the last. As :math:`1 / x` falls, comparing the sum with integrals gives for :math:`d < r`

.. math:: \log \frac{r + 1}{r + 1 - d} \le \sum_{l < d} \frac{1}{r - l} \le \log \frac{r}{r - d} ,

and with :math:`r \to \infty` and :math:`d / r \to p_j < 1` both ends go to :math:`-\log(1 - p_j)`. For the last claim, :math:`-\log(1 - p) > p` for :math:`0 < p < 1`. :math:`\blacksquare`

The true reliability is :math:`\prod_j (1 - p_j)`, both where failures happen at set times and where the ties come from rounding, with entries and withdrawals between the intervals only (after Theorem 37). So **with ties whose share does not shrink, Nelson and Aalen's
reliability does not come to the truth however many units there are, and Fleming and Harrington's does**, as Kaplan and Meier's.

**Theorem 42.** (The error, with every unit followed to its failure.) *Let* :math:`n` *independent lives have the same continuous distribution, with the reliability* :math:`S`, *and none be withdrawn. Let* :math:`H_k = 1 + 1/2 + \dots + 1/k` *and* :math:`H_0 = 0`.
*At an age at which* :math:`k` *of the units are left, Fleming and Harrington's estimate is* :math:`c_k = e^{H_k - H_n}`, *and Kaplan and Meier's* :math:`k / n`.

*(a) Over the whole curve, for every* :math:`n`,

.. math::

    E \int (S_{KM} - S)^2 \, dF = \frac{1}{6 n} , \qquad E \int (e^{-H_{FH}} - S)^2 \, dF < \frac{1}{6 n} - \frac{0.82}{6 n (2 n + 1)} .

*(b) At an age with the reliability* :math:`0 < s < 1`

.. math:: n^2 \left[ E (e^{-H_{FH}} - s)^2 - E (S_{KM} - s)^2 \right] \to \tfrac14 (1 - s) (1 - 5 s) .

*(c) Of all estimates that depend on* :math:`k` *alone,* :math:`(k + 1) / (n + 2)` *has the smallest mean of the integral in (a),* :math:`1 / (6 (n + 2))`.

*Proof.* The numbers at risk at the failures until then, ties pulled apart, are :math:`n, n - 1, \dots, k + 1`. That gives :math:`c_k`.

*What the integral is.* Let an estimate say :math:`a_k` where :math:`k` units are left. Given :math:`S = s` at an age, :math:`k` is binomial with the chance :math:`s`, and under :math:`dF` the reliability :math:`s` is uniform on 0 to 1. So the mean of the integral is

.. math:: \sum_{k = 0}^{n} \binom{n}{k} \int_0^1 s^k (1 - s)^{n - k} (a_k - s)^2 ds = \frac{1}{n + 1} \sum_{k = 0}^n \left[ (a_k - m_k)^2 + v_k \right] ,

as :math:`(n + 1) \binom{n}{k} s^k (1 - s)^{n - k}` is a beta density, with the mean :math:`m_k = (k + 1) / (n + 2)` and some variance :math:`v_k`. The variance of :math:`s`, :math:`1/12`, is the mean of the :math:`v_k` and the variance of :math:`m_k`, for :math:`k`
uniform on 0 to :math:`n`, which is :math:`n (n + 2) / 12` over :math:`(n + 2)^2`. So the mean of the :math:`v_k` is :math:`1 / (6 (n + 2))`. This is (c).

*Straight lines.* For :math:`b \ge 0` let :math:`a_k = (k + b) / (n + b)`. Then :math:`a_k - m_k = [(2 - b) k - (1 - b) n + b] / [(n + b)(n + 2)]`. As :math:`k` has the mean :math:`n / 2` and the variance :math:`n (n + 2) / 12`,

.. math:: \sum_k (a_k - m_k)^2 = \frac{n + 1}{(n + b)^2 (n + 2)} \left[ \frac{b^2 (n + 2)}{4} + \frac{(2 - b)^2 n}{12} \right] .

For :math:`b = 0`, Kaplan and Meier's, this is :math:`\frac{n + 1}{3 n (n + 2)}`, and with the mean of the :math:`v_k` the total is :math:`\frac{1}{6 n}`. For :math:`b = \frac12` it is :math:`\frac{n + 1}{(4 n + 2)(n + 2)}`, which is less by :math:`G = \frac{n + 1}{6 n (2 n + 1)}`.

*Fleming and Harrington's is close to the line with* :math:`b = \frac12`. Let :math:`\beta = 1 / (e - 1) = 0.58197 \dots` For :math:`0 \le k \le n`

.. math:: \frac{k + \frac12}{n + \frac12} \le c_k \le \frac{k + \beta}{n + \beta} .

For :math:`c_k` is the product of :math:`e^{-1 / i}` over :math:`i = k + 1, \dots, n`, and the line :math:`b` is that of :math:`(i - 1 + b) / (i + b)`. The first is at least the second exactly if :math:`b \le g(1 / i) + 1` with :math:`g(x) = 1 / (e^x - 1) - 1 / x`.
This :math:`g` rises for :math:`x > 0`, as its slope is :math:`1 / x^2 - 1 / (4 \sinh^2(x / 2)) > 0`; it goes to :math:`-\frac12` at 0, and :math:`g(1) + 1 = \beta`. So :math:`\frac12 < g(1 / i) + 1 \le \beta`.

*(a)* Let :math:`A_k` be :math:`(k + \frac12) / (n + \frac12) - m_k = (3 k - n + 1) / [2 (n + \frac12)(n + 2)]`, :math:`\delta = \beta - \frac12 < 0.082`, and :math:`\epsilon_k = \delta (n - k) / [(n + \frac12)(n + \beta)]`, the difference of the two lines. Then
:math:`c_k - m_k = A_k + e_k` with :math:`0 \le e_k \le \epsilon_k`, so

.. math:: \sum_k (c_k - m_k)^2 \le \sum_k A_k^2 + \sum_k \epsilon_k^2 + 2 \sum_{k : A_k > 0} A_k \epsilon_k .

The first sum is Kaplan and Meier's less :math:`G`. The second is :math:`\delta^2 n (n + 1) / [3 (n + \frac12)(n + \beta)^2] < 4 \delta^2 G`. For the third put :math:`u = n - k` and :math:`M = (2 n + 1) / 3`, so that :math:`(3 k - n + 1)(n - k) = 3 u (M - u)`. The sum of
:math:`u (M - u)` over the whole numbers :math:`0 \le u \le M` is at most :math:`M^3 / 6`: with :math:`M = q + z`, :math:`q` whole and :math:`0 \le z < 1`, it is :math:`q (q + 1)(q + 3 z - 1) / 6`, and :math:`6` times the difference is :math:`q (3 z^2 - 3 z + 1) + z^3 \ge 0`. So the third is at most

.. math:: \frac{\delta}{(n + \frac12)^2 (n + \beta)(n + 2)} \cdot \frac{(2 n + 1)^3}{54} = \frac{2 \delta (2 n + 1)}{27 (n + \beta)(n + 2)} = \frac{16 \delta}{9} \cdot \frac{n (n + \frac12)^2}{(n + \beta)(n + 1)(n + 2)} \, G < \frac{16 \delta}{9} \, G .

Together the last two are below :math:`(4 \cdot 0.082^2 + 16 \cdot 0.082 / 9) \, G < 0.173 \, G`. So the sum is below Kaplan and Meier's by more than :math:`0.82 \, G`. Divide by :math:`n + 1`.

*(b)* Let :math:`a_k = (k + \frac12) / (n + \frac12)`, with :math:`k` binomial. Its mean is :math:`s + \frac12 (1 - s) / (n + \frac12)` and its variance :math:`n s (1 - s) / (n + \frac12)^2`. Kaplan and Meier's has the mean :math:`s` and the variance :math:`s (1 - s) / n`. So :math:`n^2`
times the difference of the mean squared errors goes to :math:`\frac14 (1 - s)^2 - s (1 - s) = \frac14 (1 - s)(1 - 5 s)`. It is left to show that :math:`c_k` may stand for :math:`a_k`. By the series of the logarithm

.. math:: 0 < \log \frac{i + \frac12}{i - \frac12} - \frac1i \le \frac{C}{i^3} ,

here and below with some number :math:`C`, not always the same. Adding over :math:`i > k`, :math:`0 \le \log(c_k / a_k) \le C / (k + 1)^2`, so :math:`0 \le c_k - a_k \le C / [n (k + 1)]`. Now :math:`(k + 1)^{-2} \le 2 / [(k + 1)(k + 2)]`, whose mean is at most :math:`2 / [(n + 1)(n + 2) s^2]`. So the
mean of :math:`(c_k - a_k)^2` is at most :math:`C / (n^4 s^2)`, that of :math:`(a_k - s)^2` is at most :math:`C / n`, and by Cauchy and Schwarz the two mean squared errors differ by at most :math:`C / (n^{5/2} s) + C / (n^4 s^2)`. Times :math:`n^2` this goes to 0. :math:`\blacksquare`

*What (a) to (c) say.* The gain in (a) is there with any number of units, and small: worked out, 33% of the error with 1 unit, 9.4% with 5, 5.0% with 10, 1.0% with 50 and 0.05% with 1000. It is a gain over the whole curve and not at each age. By (b), with many units Fleming and Harrington's is the better one at ages with a reliability
above :math:`\frac15`, and Kaplan and Meier's below it. Worked out on a fine grid, the two change places at one reliability only: 0.183 with 10 units, 0.195 with 50 and 0.1998 with 1000. By (c) neither is the best of all. That :math:`(k + 1) / (n + 2)` is the best is known: Aggarwal (1955), *Some minimax invariant procedures for estimating a
cumulative distribution function*, from memory and from later papers that cite it, and not read.

*What is not said.* **Theorem 42 is for data without running units and without late entry.** With them nothing is proven here on the error of one estimate, Fleming and Harrington's or another: Theorem 41 is about more and more units, and Theorems 35 to 37 about order and averages.

**Is it the best of both, then?** In these senses, yes. Without ties it is Nelson and Aalen's. With ties it does not depend on how they were pulled apart. Under the conditions of Theorem 41 it comes to the truth with more
and more units, as Kaplan and Meier's does. And like Nelson and Aalen's it never says that nobody can live longer. It is not the best in every sense. It is not the most likely distribution: where there is one, that is
Kaplan and Meier's (Theorem 6). Where failures happen at set times its cumulative hazard is on average too high or right, and Nelson and Aalen's is right, but for the chance that nobody is left (Theorem 37). Its reliability is on
average too high or right where Kaplan and Meier's is right (after Theorem 37). And with many units, all followed to their failure, Kaplan and Meier's has the smaller mean squared error at ages with a reliability below
:math:`\frac15` (Theorem 42 (b)). With running units or late entry nothing is proven here on the error.

Turnbull with truncation: the setting
-------------------------------------

Row :math:`i` was seen only because its failure lay in a *window*
:math:`W_i`, and says that it lay in its *support* :math:`S_i \subseteq W_i`.
All times are cut into finitely many pieces, so that supports and windows are
runs of pieces. Mass in a piece inside no support only makes windows larger, so
the pieces kept, :math:`1, \dots, K`, are those inside some support. With masses
:math:`p` (whose common factor does not matter)

.. math::

    \ell(p) = \sum_i n_i \left[ \log p(S_i) - \log p(W_i) \right] ,

for those :math:`p \ge 0` with every :math:`p(W_i) > 0`. Those are the
distributions allowed: a row's record has a meaning only if it could have been
seen. The slope in the mass of :math:`k` is

.. math::

    D_k = \sum_{i : k \in S_i} \frac{n_i}{p(S_i)} - \sum_{i : k \in W_i}
    \frac{n_i}{p(W_i)} , \qquad \sum_k p_k D_k = 0 .

Existence
---------

A set :math:`A` of pieces is *closed* if every row whose window meets :math:`A`
has a support that meets :math:`A`.

**Theorem 9.** (Enough, for any censoring and any windows.) *If every closed set
that is not empty meets every window, there is a best answer. The masses with*
:math:`\ell(p) \ge c` *and sum 1 are then, for each* :math:`c`, *a closed set on
which every window has a mass above some number above 0.*

*Proof.* Take masses with sum 1 and :math:`\ell \ge c` that converge to
:math:`p^*`, and let :math:`A` be the pieces with :math:`p^*_k > 0`. If a window
met :math:`A` and its support did not, that row's ratio would go to 0 and, all
others being at most 1, :math:`\ell` to :math:`-\infty`. So :math:`A` is closed,
it is not empty, and every window meets it: every :math:`p^*(W_i) > 0`, and
every :math:`p^*(S_i) > 0` as :math:`A` is closed. There :math:`\ell` is
continuous, so :math:`\ell(p^*) \ge c`. A window's mass cannot come close to 0
on the set, or a sequence would show a limit with none. A continuous function has
a highest value on a closed and bounded set. :math:`\blacksquare`

**Theorem 10.** (Windows open on one side: exact.) *Let every window run to the
last piece (late entry), from* :math:`w_i`, *with the support from*
:math:`a_i` *to* :math:`b_i`. *Let* :math:`w^*` *be the last* :math:`w_i` *and*
:math:`a^*` *the last* :math:`a_i`. *Call a piece* :math:`k < w^*` *a* gap *if
every row with* :math:`w_i \le k` *has* :math:`a_i \le k`. *There is no best
answer exactly when some gap lies in the support of a row with* :math:`b_i <
a^*`. *If there are gaps, and none is of that kind, there is a best answer and it
is not the only one.*

*Proof.* Let :math:`h_k` be the share of the mass from :math:`k` on that is in
:math:`k`. The likelihood is

.. math::

    L(h) = \prod_i \Big[ \prod_{w_i \le k < a_i} (1 - h_k) \Big]^{n_i} \Big[ 1 -
    \prod_{a_i \le k \le b_i} (1 - h_k) \Big]^{n_i} ,

continuous on the cube :math:`0 \le h_k \le 1`, so it has a highest point
:math:`h^\circ` there, with :math:`L > 0`. Masses with every window above 0 are
the :math:`h` with :math:`h_k < 1` for every :math:`k < w^*` and :math:`h_K = 1`
in the last piece :math:`K`. (An :math:`h` can have its :math:`h_K` put at 1: no
support starts after :math:`K`, so no row has the factor :math:`1 - h_K`, and
nothing falls.)

At :math:`k < w^*` that is not a gap some row has the factor :math:`1 - h_k`, so
:math:`h^\circ_k < 1`. *With no gap* :math:`h^\circ` is allowed, and is a best
answer.

*Let a gap* :math:`k` *lie in the support of a row with* :math:`b_i < a^*`.
Take any allowed :math:`h` with :math:`L > 0`. No row has the factor :math:`1 -
h_k`, so no factor falls as :math:`h_k` rises. The row's bracket rises strictly
if :math:`h_j < 1` for the other :math:`j` in its support. For :math:`j < w^*`
that is so as :math:`h` is allowed. For :math:`w^* \le j < a^*` the row with the
support from :math:`a^*` has the factor :math:`1 - h_j`, and :math:`L > 0`. So a
larger :math:`h_k`, still below 1, is better, and no :math:`h` is the best.

*Let every support that holds a gap reach* :math:`a^*`. The row that enters at
:math:`w^*` has :math:`a_i \ge w^*`, so :math:`a^* \ge w^*`. In
:math:`h^\circ` put :math:`h_{a^*} = 1`: no support starts later, so no row has
the factor :math:`1 - h_{a^*}`, and nothing falls. The supports that hold a gap
hold :math:`a^*` too, so their brackets are now 1 whatever :math:`h` is at the
gaps. Put it there at any number from 0 to below 1. All these are allowed and
best, and they differ in how much mass lies before and after the gap.
:math:`\blacksquare`

In plain words: a gap is a time, before the last entry, that *no unit that had
entered by then is known to have outlived*. There is no best answer exactly when
some unit may have failed at such a time and is known to have failed before the
latest time that some unit is known to have reached. With units watched only up
to a time (right truncation) read time backwards.

With exact failures and running units alone this is Theorem 6's condition: a
running unit's support reaches the last piece, so the row in question is a
failure, at a time at which all being watched failed.

**Theorem 11.** (Exact failures, any windows; Vardi 1985, Wang 1991.) *Let every
support be one piece. Join two pieces if some window holds both, and call the
pieces joined, directly or through others, a* block. *There is a best answer
exactly when, in every block, every closed set that is not empty meets every
window of the block. It is the only one exactly when there is also one block.*

*Proof.* The rows of different blocks share no piece, so :math:`\ell` is a sum of
functions of the blocks' masses, each unchanged by a factor of its own. With two
blocks the share of mass of each is free. So take one block.

*Enough:* Theorem 9. *Necessary:* let :math:`A` be closed, not empty, and miss
some window. Take any allowed :math:`p` with :math:`\ell > -\infty`: every mass is above 0, as
every piece is a support. Multiply the masses in :math:`A` by a :math:`\lambda >
1`. A window that misses :math:`A` changes nothing. A window that meets it has
its failure in :math:`A`, and the ratio :math:`\lambda p(S_i) / [\lambda p(W_i
\cap A) + p(W_i \setminus A)]` does not fall, and rises if the window also holds
a piece outside :math:`A`. Some window does, or no piece of :math:`A` would be
joined to one outside. So no :math:`p` is the best.

*Only one:* in :math:`\theta_k = \log p_k`, with :math:`d_k` the failures in
piece :math:`k`,

.. math::

    \ell = \sum_k d_k \theta_k - \sum_i n_i \log \sum_{k \in W_i} e^{\theta_k} .

The log of a sum of exponentials is convex, and along a line it is linear only if
the direction is the same for every :math:`k` in the window. Between two best
answers :math:`\ell` is linear, so their :math:`\theta` differ by a constant on
each window, and so on the block: they are the same distribution.
:math:`\blacksquare`

In plain words: *however the pieces of a block are split into two groups, some
unit that failed in the one could have been seen failing in the other, and the
other way round.* For if a closed :math:`A` in the block, not empty, meets every
window of it, then every failure is in :math:`A`, and as every piece has one,
:math:`A` is the whole block. So the condition says that no smaller :math:`A` is
closed: for each, some unit that failed outside it has a window that meets it.

**Theorem 12.** (Leaving out what decides nothing.) *Make new rows and pieces from
the old by any number of these steps:*

*(a) leave out a row whose support is its window, and then the pieces inside
no support that is left;*

*(b) leave out a piece* :math:`a` *for another,* :math:`b`, *such that every
support that holds* :math:`a` *holds* :math:`b`, *and every window that holds*
:math:`b` *holds* :math:`a`.

*(i) The least upper bound of the likelihood stays the same. (ii) If the new rows
have no best answer, neither have the old. (iii) If the new rows have one, so have
the old, provided that each old row's support holds the support of a new row, or a
piece that lies in no window of an old row whose support is less than its window.
(iv) The old have none if some row with its support equal to its window has it on
pieces of which each lies in a window, and none in a support, of the rows whose
support is less than their window.*

*Proof.* *(b) moves mass safely.* Move the mass of :math:`a` to :math:`b`. No
support loses mass, and no window gains any: one that holds :math:`b` held
:math:`a`. No window loses all its mass: if :math:`W_i` holds :math:`a` and not
:math:`b`, then :math:`S_i` does not hold :math:`a` (or it would hold :math:`b`,
which is outside :math:`W_i`), so :math:`S_i`, which had mass, keeps it. So
:math:`\ell` does not fall.

*(i) The new bound is no lower.* Take allowed old masses, and follow the steps. In
(a) the row adds 0, and mass taken from pieces inside no support that is left
makes windows smaller, never below the mass of their supports. In (b) see above.
So they become allowed new masses that are no worse. *It is no higher.* Take
allowed new masses with :math:`\ell > -\infty`, as old ones. Add a mass
:math:`\epsilon` to every piece that is left, and to those left out masses that
are smaller the earlier the piece was left out, each a share :math:`\epsilon` of
that of the step after it. Let :math:`\epsilon \to 0`. A row that is left tends to
its new term. A row left out at some step had its support equal to its window on
the pieces that were there. Each of those has more mass, by a factor of at least
:math:`1 / \epsilon`, than each piece of its window that had been left out before.
So its ratio tends to 1.

*(ii)* A best answer of the old becomes, as in the first half of (i), allowed new
masses that are no worse. By (i) they are a best answer of the new.

*(iii)* Take a best answer of the new, as old masses. Put some mass on the pieces
that lie in no window of an old row whose support is less than its window: those
rows do not see it. By the condition every old support now has mass, as a best
answer has mass on every new support. So the masses are allowed. A row that is
left has its new ratio. For a row left out, its support was equal to its window on
the pieces that were there when it was, and those left out before have no mass in
its window, unless its support was its window from the start: its ratio is 1. So
:math:`\ell` is the bound.

*(iv)* By (i), with (a) alone, the bound is that of the rows whose support is less
than their window. Let :math:`p` be a best answer of the old. It has mass on some piece
:math:`k` of the support in question. Take all the mass of that support away. The
rows with something to say lose nothing in a support, and one of them has
:math:`k` in its window, whose mass falls and stays above 0 with its support's.
So their likelihood is above the bound, a contradiction. :math:`\blacksquare`

The smallest case of (iv): one unit that could only have been seen failing in the
first period, and one that failed in the second and could have been seen in both.
The second wants no mass in the first period and the first unit needs some.

**Theorem 13.** (Closed windows with censoring: the counts can decide.) *Take four
pieces and four kinds of rows, with the counts* :math:`1, 1, v, 4`: *support 1 in
the window 1 to 4; support 2 to 3 in the window 1 to 4; support 1 in the window 1
to 2; support 4 in the window 3 to 4. With* :math:`v = 1` *there is no best
answer, with* :math:`v = 30` *there is.*

*Proof.* Let the masses be :math:`a, c, b, d` in order, with sum 1, and allowed:
:math:`a + c > 0` and :math:`b + d > 0`. Then

.. math::

    e^\ell = a \, (c + b) \left( \frac{a}{a + c} \right)^v \left( \frac{d}{b +
    d} \right)^4 .

With :math:`b + d \to 0` and :math:`b / d \to 0` it comes as close as one likes
to :math:`a c (a / (a + c))^v` with :math:`a + c = 1`, whose highest value is
:math:`E_v = (1 + v)^{1 + v} / (2 + v)^{2 + v}`.

:math:`v = 1`, *where* :math:`E_1 = 4 / 27`. We show :math:`e^\ell < 4 / 27` for
all allowed masses with :math:`e^\ell > 0`. Let :math:`s = a + c < 1`, :math:`r =
b / (b + d)`, :math:`b = r (1 - s)`, and :math:`t = s + b`. Then :math:`c + b = t - a` and

.. math::

    e^\ell = \frac{a^2 (t - a)}{s} (1 - r)^4 .

For :math:`s \le 0.34`: as :math:`a \le s` and :math:`t - a \le t \le s + r`, it
is at most :math:`s (s + r) (1 - r)^4 \le s^2 + s \, r (1 - r)^4`. The last
product is at most :math:`0.082` (at :math:`r = 1/5`). That gives at most
:math:`0.1156 + 0.0279 < 4 / 27`.

For :math:`s \ge 0.34`: :math:`a^2 (t - a) \le 4 t^3 / 27`, so it is enough that
:math:`t^3 (1 - r)^4 < s`. With :math:`t = s + r (1 - s)` the derivative of
:math:`3 \log t + 4 \log(1 - r)` in :math:`r` has the sign of :math:`3 - 7 s - 7
r (1 - s)`. If :math:`s \ge 3 / 7` the left side is highest at :math:`r = 0`,
where it is :math:`s^3 < s`. If :math:`s < 3 / 7` it is highest at :math:`t = 3 /
7`, :math:`1 - r = 4 / (7 (1 - s))`, and is :math:`(27 / 343)(256 / 2401) / (1 -
s)^4 < 0.0084 / (4 / 7)^4 < 0.08 < s`.

:math:`v = 30`. Take :math:`a = 1/3, c = 0, b = 1/12, d = 7/12`: :math:`e^\ell =
\frac{1}{36} (7/8)^4 > 0.016`, and :math:`E_{30} = \frac{1}{32} (31/32)^{31} <
0.012`. Let masses with a value above 0.016 converge. If in the limit :math:`a +
c = 0`, then :math:`e^\ell \le a \to 0`. If :math:`b + d = 0`, then the limit of
:math:`e^\ell` is at most :math:`E_{30}`. Both are excluded, so the masses with a
value of at least 0.016 are a closed and bounded set of allowed ones, and there
is a highest. :math:`\blacksquare`

So no condition on which piece lies in which support and window can be both enough
and necessary for such data.

**Theorem 27.** (A piece that costs nothing.) *There is no best answer if a piece*
:math:`a` *lies in the support of every row whose window holds it, and in the
support of a row* :math:`r` *whose window, less its support, holds the whole
support of some row* :math:`j`.

*Proof.* Take allowed masses with :math:`\ell > -\infty`. Then :math:`p(S_j) > 0`,
so :math:`p(S_r) < p(W_r)`. Add a mass :math:`\epsilon > 0` to :math:`a`, and
divide by the new sum, which changes no ratio. A row whose window does not hold
:math:`a` keeps its ratio. Any other has :math:`\epsilon` added to :math:`p(S_i)`
and to :math:`p(W_i)`, so its ratio does not fall, and that of :math:`r`, which was
below 1, rises. So no masses are the best. :math:`\blacksquare`

**Theorem 28.** (How the condition of Theorem 9 is tested.) *Call a run of pieces*
stable *if it is not all of them, holds some support, and holds the window of every
row whose support it holds. (i) Every closed set that is not empty meets every
window exactly when there is no stable run. (ii) Join two pieces if some window
holds both, and call the pieces joined, directly or through others, a* block. *There
is a best answer exactly when each block, with its own rows, has one. With two
blocks or more it is then not the only one.*

*Proof.* *(i)* Let :math:`T` be a stable run, that holds :math:`S_j`. The pieces
outside :math:`T` are a set that is not empty and misses :math:`W_j`. It is closed:
a window that meets it is not inside :math:`T`, so its support is not either. The
other way round, let :math:`A` be closed, not empty, and miss :math:`W_j`. Begin
with :math:`T = W_j`, and as long as a support is inside :math:`T` and its window
is not, add the window. It overlaps :math:`T`, so :math:`T` stays a run. It stays
clear of :math:`A`: the support misses :math:`A`, so the window does, as :math:`A`
is closed. This ends, with a stable run.

*(ii)* Allowed masses have some in every block, as each block holds the window of a
row. A row's ratio stays the same if all the masses of its block are multiplied by
one number. So :math:`\ell` is a sum of one function for each block, of the masses
in it divided by their sum, and any such choice in each block, with any shares
above 0 for the blocks, gives allowed masses. The sum is highest exactly where each
is, whatever the shares. :math:`\blacksquare`

How many peaks, and the fit in hand
-----------------------------------

**Theorem 14.** (Windows open on one side, any censoring.) *(i) Allowed masses
with no* :math:`D_k > 0`, *and* :math:`D_k = 0` *where* :math:`p_k > 0`, *are a
best answer. So every peak is one. (ii) Let* :math:`c_k` *be the count of the rows with* :math:`w_i \le
k < a_i`, *which are known to have outlived* :math:`k`. *For any numbers*
:math:`y_i \ge 0` *with*

.. math::

    \sum_{i : k \in S_i} n_i y_i \le c_k \quad \text{for every } k ,

*every allowed* :math:`p` *has* :math:`\ell(p) \le \sum_i n_i g(y_i)`, *with*
:math:`g(y) = y \log y - (1 + y) \log(1 + y)` *and* :math:`g(0) = 0`. *(iii)
At the masses of (i) the* :math:`y_i = p(\text{after } S_i) / p(S_i)` *meet the
condition and the two sides are equal.*

*Proof.* Let :math:`m` be the last piece with mass, and :math:`\ell(p) > -\infty`.
Let :math:`u_k = -\log(1 - h_k)`, with :math:`h` as in Theorem 10, be the step of
the cumulative hazard in :math:`k`: finite for :math:`k < m`, infinite for
:math:`k = m`, and put 0 after it. No support starts after :math:`m`, so
:math:`c_k = 0` for :math:`k \ge m`. With :math:`s_i = \sum_{k \in S_i} u_k`

.. math::

    \ell = \sum_i n_i f(s_i) - \sum_k c_k u_k , \qquad f(s) = \log(1 - e^{-s}) ,
    \quad f(\infty) = 0 ,

where the terms with :math:`c_k = 0` are 0. As :math:`f'' < 0` and :math:`s_i` is
linear in :math:`u`, this is concave in :math:`u`.

*(ii)* For :math:`y > 0` the function :math:`f(s) - y s` is highest where
:math:`e^{-s} = y / (1 + y)`, and is :math:`g(y)` there. For :math:`y = 0` it is
at most 0. The condition at :math:`m` says that :math:`y_i = 0` for the rows whose
support holds :math:`m`, the only ones with an infinite :math:`s_i`. So

.. math::

    \ell \le \sum_i n_i \left[ g(y_i) + y_i s_i \right] - \sum_k c_k u_k =
    \sum_i n_i g(y_i) + \sum_{k < m} u_k \Big( \sum_{i : k \in S_i} n_i y_i - c_k
    \Big) .

*(iii)* For :math:`k < m` a small rise of :math:`u_k` moves mass from the pieces
after :math:`k` to :math:`k`, in proportion. Those have :math:`p_j D_j = 0`, so the
slope of :math:`\ell` in :math:`u_k` is :math:`D_k` times :math:`p(\text{after }
k)`. It is also :math:`\sum_{i : k \in S_i} n_i f'(s_i) - c_k`, and :math:`f'(s_i) =
1 / (e^{s_i} - 1) = y_i`. So the condition holds at :math:`k < m`, with equality
where :math:`u_k > 0`. A support that holds a :math:`k \ge m` holds :math:`m`, as
it has mass, so its :math:`y_i` is 0 and the condition holds there. With this
:math:`y_i`, :math:`f(s_i) = g(y_i) + y_i s_i` (the last product being 0 if
:math:`s_i` is infinite), and the last sum above is 0: equality.

*(i)* By (iii) and (ii) no allowed masses are better. At a peak no small move of
mass to :math:`k` gains, so no :math:`D_k > 0`; as :math:`\sum_k p_k D_k = 0`,
:math:`D_k = 0` where :math:`p_k > 0`. :math:`\blacksquare`

*What the code does.* From the masses of the fit it takes the :math:`y_i` of
(iii), and multiplies each by the least of 1 and :math:`c_k / \sum_{i : k \in
S_i} n_i y_i` over the pieces :math:`k` of its support. The sum over each
:math:`k` then falls by at least its own factor, so the condition holds. The
ceiling is true for any masses, and as close as the masses are good. For windows
that all start at the first piece the pieces are taken in the reverse order, with
the mass before the support for that after it. Blocks of both kinds are added.

*The masses may still be free.* As :math:`f` is strictly concave the best answers
are the distributions that share :math:`s_i` for every row and :math:`\sum_k c_k
u_k`. There is only one exactly when no other distribution does: Theorem 26 says
when that is.

**Theorem 15.** (Exact failures, any windows.) *Every peak is a best answer. In one
block let* :math:`p` *have every mass above 0,* :math:`q_{ik} = p_k / p(W_i)`
*for* :math:`k \in W_i`, *and let* :math:`\phi_k = \sum_{j \le k} (d_j - \sum_i
n_i q_{ij})` *for* :math:`k < K`. *For each such* :math:`k` *choose a row*
:math:`i(k)` *whose window holds* :math:`k` *and* :math:`k + 1`, *and let*
:math:`m_k = n_{i(k)} / p(W_{i(k)})`. *If* :math:`|\phi_k| \le \frac{1}{2} m_k
\min(p_k, p_{k+1})` *for every* :math:`k`, *then for every allowed* :math:`p'`

.. math::

    \ell(p') - \ell(p) \le \sum_{k < K} \frac{2 \phi_k^2}{m_k} \left(
    \frac{1}{p_k} + \frac{1}{p_{k+1}} \right) .

*Proof.* :math:`\ell` is concave in :math:`\theta` (Theorem 11), which gives the
first sentence. Such a row exists, as in one block the windows, which are runs,
overlap from end to end. Let :math:`q'_i` be any distributions on the windows with
:math:`\sum_i n_i q'_{ik} = d_k` for every :math:`k`. By Jensen :math:`\log
\sum_{k \in W_i} e^{\theta_k} \ge \sum_k q'_{ik} (\theta_k - \log q'_{ik})`, so
for every :math:`\theta`

.. math::

    \ell \le \sum_i n_i \sum_k q'_{ik} \log q'_{ik} = \ell(p) + \sum_i n_i \sum_k
    q'_{ik} \log \frac{q'_{ik}}{q_{ik}} ,

the last by putting :math:`\log q_{ik} = \log p_k - \log p(W_i)`.

Choose :math:`q'` from :math:`q` by moving, for each :math:`k < K`, the amount
:math:`\phi_k / n_{i(k)}` from :math:`k + 1` to :math:`k` in row :math:`i(k)`.
Then :math:`\sum_i n_i q'_{ik}` changes by :math:`\phi_k - \phi_{k-1}`, which is
what was missing (:math:`\phi_0 = 0`, and :math:`\phi_K = 0` as both totals are
:math:`N`). Each :math:`n_i q_{ik} = n_i p_k / p(W_i)` takes at most two moves,
each at most half of it, so nothing falls below 0. As :math:`\log x \le x - 1`,
a term :math:`\sum_k q' \log(q' / q)` is at most :math:`\sum_k (q' - q)^2 / q`.
For a :math:`k` that takes the moves :math:`x` and :math:`y`, :math:`(x + y)^2
\le 2 x^2 + 2 y^2`. Adding up gives the bound. :math:`\blacksquare`

**Theorem 16.** (Closed windows with censoring: two peaks.) *Take four pieces and
19 units: 6 with support 4 and 7 with support 3 to 4, both in the window 2 to 4;
4 with support 2 to 3 in the window 1 to 4; 2 with support 1 to 2 in the window 1
to 3. The masses* :math:`(\frac14, 0, \frac14, \frac12)` *are a peak, and*
:math:`(0, \frac{8}{36}, \frac{1}{36}, \frac{27}{36})` *are better.*

*Proof.* At the first the slopes :math:`D_1, \dots, D_4` are :math:`0, -\frac43,
0, 0`. With no mass in 2, the 7 units with support 3 to 4 have all the mass of
their window in their support: they add 0 and can be left out (Theorem 12 (a)).
Every support left is one piece, and :math:`\ell` is concave in
the logs of the other three masses (Theorem 15): a level slope is the best among
those.
Near the point :math:`D_2 < D_k - 1` for the other :math:`k`, by continuity, so
masses near it with some in 2 are improved by moving it to 1. So nothing near it
is better. Its likelihood is :math:`(\frac23)^6 (\frac14)^4 (\frac12)^2 = 8.57
\ldots \times 10^{-5}`, and that of the other :math:`(\frac34)^6 (\frac79)^7
(\frac14)^4 (\frac89)^2 = 9.45 \ldots \times 10^{-5}`. :math:`\blacksquare`

``Turnbull`` ends at the first. The most peaks that such data can have is not
known.

**Theorem 17.** (Convergence.) *Let the condition of Theorem 9 hold, and let every
window be open on the same side, or every support be one piece. Let* :math:`p^0`
*have every mass above 0, and with* :math:`M = \sum_i n_i / p(W_i)` *let*
:math:`p^{t+1}_k = p^t_k (1 + D_k(p^t) / M(p^t))`, *the EM with truncation. Then*
:math:`\ell(p^t)` *never falls and tends to its highest value, and every limit of
the masses is a best answer.*

*Proof.* *It never falls.* The new masses are 0 or more with sum 1. Write
:math:`p'` for them, and :math:`e_k = \sum_{i : k \in S_i} n_i p_k / p(S_i) +
\sum_{i : k \notin W_i} n_i p_k / p(W_i)`, which is :math:`M p'_k`. By Jensen
:math:`\log [p'(S_i) / p(S_i)] \ge \sum_{k \in S_i} \frac{p_k}{p(S_i)} \log
\frac{p'_k}{p_k}`. For the window let :math:`V` be the mass outside it,
:math:`W = 1 - V`. The function :math:`-\log(1 - x) - \frac{V}{W} \log x` is
lowest at :math:`x = V`, so :math:`-\log (W' / W) \ge \frac{V}{W} \log (V' / V)`,
to which Jensen applies again. Adding,

.. math::

    \ell(p') - \ell(p) \ge \sum_k e_k \log \frac{p'_k}{p_k} = M \sum_k p'_k \log
    \frac{p'_k}{p_k} \ge 0 .

*Limits.* By Theorem 9 all :math:`p^t` lie in a closed and bounded set on which
the step is continuous, and :math:`M \ge N`. As :math:`\ell` rises to a finite
limit :math:`\ell_\infty`, :math:`\sum_k p'_k \log (p'_k / p_k) \to 0`, so
:math:`p^{t+1} - p^t \to 0`. So the set :math:`\Lambda` of limits is closed and
connected, :math:`\ell = \ell_\infty` on it, and each of its points is fixed by
the step: :math:`D_k = 0` where :math:`p_k > 0`.

*Every support one piece.* Then every mass stays above some number above 0, or
:math:`\ell` would go to :math:`-\infty`. All slopes are 0, in :math:`\theta`
too, and :math:`\ell` is concave there: every limit is a best answer.

*Windows open on one side.* (If they open to the first piece, read the pieces in
reverse.) Use :math:`u`, :math:`s_i`, :math:`y_i` and :math:`m` of Theorem 14, and
let :math:`D^u_k = \sum_{i : k \in S_i} n_i y_i - c_k`. At a point of
:math:`\Lambda`, as shown there, :math:`D^u_k = D_k \, p(\text{after } k)` for
:math:`k < m`: the two have the same sign. For :math:`k \ge m` neither is above 0:
:math:`D^u_k = -c_k = 0`; and a support that holds :math:`k` holds :math:`m`,
while a window that holds :math:`m` holds :math:`k`, so :math:`D_k \le D_m = 0`.

For a set :math:`J` of pieces let :math:`\Lambda_J` be the points of
:math:`\Lambda` with mass on no others that are the best of all such. A point of
:math:`\Lambda` with mass exactly on :math:`J` is in :math:`\Lambda_J`: it is
level in the :math:`u_k` with :math:`k` in :math:`J` before the last piece of
:math:`J`, which is the :math:`m` of all points with mass exactly on :math:`J`.
These :math:`u_k` are free and give all such points, and :math:`\ell` is concave in
them, so it is at least as good as all others with mass exactly on :math:`J`, and by continuity as good as
all with mass on :math:`J` alone. So the finitely many :math:`\Lambda_J` cover
:math:`\Lambda`. Each is closed. On each :math:`D^u` is constant, as all its points have the same
:math:`s_i`. For take two of them, and the line between them in :math:`u`. It is of
distributions with mass on :math:`J` alone, allowed, and :math:`\ell` on it is at
least the mean, so equal to it. As :math:`f` is strictly concave, two finite
:math:`s_i` are equal. If :math:`s_i` were infinite at one end alone, it would be so
on the whole line but for the other end, with :math:`f = 0` in place of a mean
below 0, and :math:`\ell` would be above the mean.

A connected set covered by finitely many closed sets, on each of which a function
is constant, has that function constant throughout. So :math:`D^u` is the same at
all of :math:`\Lambda`. Suppose that :math:`D^u_k > 0` for some :math:`k`. Then
:math:`D_k > 0` on :math:`\Lambda`, so :math:`p_k = 0` there, and :math:`p^t_k
\to 0`. But :math:`D_k(p^t)` is above some number above 0 from some step on, so
that :math:`p^{t+1}_k > p^t_k > 0`. The two exclude each other. So no slope is
above 0 anywhere on :math:`\Lambda`, and by Theorem 14 (i) its points are
best answers. :math:`\blacksquare`

``Turnbull``'s EM with truncation is this step, from equal masses on the pieces
inside a support. (With late entry, exact failures and running units alone it
starts on the innermost pieces only, where Theorem 6's answer lies; the theorem
then applies to those pieces, where the condition holds for them.) It stops when no mass moves by more than ``tol``,
which proves nothing about the distance to the highest value.

**Theorem 26.** (Windows open on one side: when there is only one.) *Let every
window run to the last piece, let there be a best answer, and let each piece lie
in some support, no two of them in the same supports and windows. With* :math:`a^*`
*the last* :math:`a_i`, *number the ends* :math:`1, \dots, a^*` *of the pieces, end*
:math:`k` *being where piece* :math:`k` *begins. Take the slopes* :math:`D_k`
*at one best answer* :math:`p`, *and draw arrows between the ends:*

*(a) both ways between* :math:`a_i` *and* :math:`b_i + 1`, *for each row with*
:math:`b_i < a^*`;

*(b) both ways between* :math:`k` *and* :math:`k + 1`, *for each* :math:`k < a^*`
*with* :math:`D_k < 0`;

*(c) from* :math:`k` *to* :math:`k + 1`, *for each* :math:`k < a^*` *with*
:math:`p_k = 0` *and* :math:`D_k = 0`.

*(i) It is the only best answer exactly when the arrows lead from every end to
every other. (ii) Leave out the rows whose support is their window. A piece*
:math:`k` *that lies in a window of the rest and in no support of theirs has*
:math:`D_k < 0`; *and so has one for which there is a piece* :math:`j`, *in every support that
holds* :math:`k` *and in one more, such that every window that holds* :math:`j`
*holds* :math:`k`. *(iii) No condition on the supports and windows alone is exact:
take the supports 1 to 2 and 2 to 3 in the window 1 to 3, once and* :math:`v`
*times, and the support 3 in the window 2 to 3, once. With* :math:`v = 2` *there
is only one best answer, with* :math:`v = 1` *there are many.*

*Proof.* *Where the mass is.* A support that holds a piece :math:`k > a^*` holds
:math:`a^*`, and so does every window. As the two pieces differ, some row holds
:math:`a^*` in its support and not :math:`k`. So a best answer has no mass in
:math:`k`: at :math:`a^*` it would raise that row's chance and lower none. The row
with the support from :math:`a^*` has a chance above 0, so there is mass in
:math:`a^*`, and it is the last piece with mass, the :math:`m` of Theorem 14, for
every best answer. So the best answers are given by their steps :math:`u_k`,
:math:`0 \le u_k < \infty`, for :math:`k < a^*`, any such steps are allowed masses,
and :math:`u_k = 0` exactly where :math:`p_k = 0`. The rows with :math:`b_i \ge
a^*` have :math:`s_i = \infty`, and

.. math::

    \ell = \sum_{i : b_i < a^*} n_i f(s_i) - \sum_{k < a^*} c_k u_k .

*Which steps are best.* Let :math:`u` be those of :math:`p`, and :math:`u + v`
those of another best answer. As :math:`\ell` is concave it is level between the
two, and as :math:`f` is strictly concave, no :math:`s_i` changes: :math:`\sum_{k
\in S_i} v_k = 0` for the rows with :math:`b_i < a^*`. So :math:`\sum_k c_k v_k =
0` too. The slope in :math:`u_k` is :math:`D^u_k = \sum_{i : k \in S_i} n_i y_i -
c_k`, with :math:`y_i = 0` where :math:`b_i \ge a^*`, and it has the sign of
:math:`D_k` (Theorem 14). Adding, :math:`\sum_k D^u_k v_k = 0`. No term is above
0: where :math:`p_k > 0` the slope is 0, and where :math:`p_k = 0` it is at most 0
and :math:`v_k \ge 0`. So every term is 0, and :math:`v_k = 0` where :math:`D_k <
0`.

The other way round, let :math:`v \ne 0` have :math:`\sum_{k \in S_i} v_k = 0` for
the rows with :math:`b_i < a^*`, :math:`v_k = 0` where :math:`D_k < 0`, and
:math:`v_k \ge 0` where :math:`p_k = 0`. Then :math:`\sum_k c_k v_k = - \sum_k
D^u_k v_k = 0`, and for a small :math:`\epsilon > 0` the steps :math:`u +
\epsilon v` are 0 or more, with the same :math:`\ell`: another best answer.

*(i)* Give end 1 the number 0 and end :math:`k + 1` the number :math:`t_{k + 1} =
t_k + v_k`. The :math:`v` just described are the :math:`t`, not all the same, with
:math:`t_{a_i} = t_{b_i + 1}` for (a), :math:`t_k = t_{k + 1}` for (b) and
:math:`t_k \le t_{k + 1}` for (c): numbers that do not fall along any arrow. If
the arrows lead from every end to every other, all the numbers are the same, and
there is no such :math:`t`. If they do not lead from some end :math:`e` to every
other, take 1 at the ends that they lead to from :math:`e`, and at :math:`e`, and
0 at the others: no arrow goes from a 1 to a 0. Less its value at end 1 that is
such a :math:`t`.

*(ii)* A row whose support is its window adds 0 to every :math:`D_k`. In the first
case only the windows are left in :math:`D_k`, and there is one. In the second,
:math:`D_j - D_k` is the sum of :math:`n_i / p(S_i)` over the supports with
:math:`j` and not :math:`k`, of which there is one, and of :math:`n_i / p(W_i)`
over the windows with :math:`k` and not :math:`j`. So :math:`D_k < D_j \le 0`.

*(iii)* As :math:`p_1 + p_2 = 1 - p_3`,

.. math::

    \ell = \log (1 - p_3) + \log p_3 + (v - 1) \log (p_2 + p_3) .

With :math:`v = 1` the best answers are all those with :math:`p_3 = \frac12`. With
:math:`v = 2` mass in 1 is better in 2, so :math:`p_1 = 0`, the last term is 0,
and :math:`p_2 = p_3 = \frac12` is the only one. :math:`\blacksquare`

In plain words: *the units known to have failed before the latest time that some
unit is known to have reached each tie the start of their interval to its end, and
the times at which failures would only lower the likelihood tie their own two ends.
There is one best answer if this ties all the ends together.* By (ii) much of that
is seen from the data alone, before any fit; by (iii) not all of it can be. The
three units of (iii) with :math:`v = 1` are one found failed at 2, one last seen
running at 1, and one first watched at 1 and still running at 2. The chance of the
three is :math:`[1 - S(2)] \, S(1) \, S(2) / S(1)`: it is highest where the
survival :math:`S(2)` is a half, whatever :math:`S(1)` is from a half to 1. With
units watched only up to a time read time backwards.

**Theorem 32.** (Any windows: when there are others, from the data alone.) *Let the
data have a best answer, and leave out rows and pieces by the steps of Theorem 12, but
keep in (a) the pieces that no window of a row that is left holds. Call a piece that is
left at the end and that no window of a row left holds* free. *When a piece* :math:`a`
*is left out for a* :math:`b` *that the rows left at that step hold with it, both in a
support or neither, and both in a window or neither, put* :math:`a` *and its class in
the* class *of* :math:`b`. *(A piece is in its own class.) Let each old row's support
hold a piece of the class of a free piece, or, for some row that is left, a piece of the
class of each piece in the support of that row. Then there is more than one best answer
if*

*(i) the pieces that are left come in two or more groups, no window of a row that is
left holding pieces of two; or*

*(ii) some free piece has another in its class.*

*Proof.* The new rows have a best answer (Theorem 12 (ii); any masses, if no row is
left). No row that is left sees a free piece, so let each of those have some mass. Share
the mass of every piece that is left equally among its class, and give the other pieces
none. *These masses are a best answer of the old rows.*

*A row that is left* holds, of each class, all or nothing in its support, and all or
nothing in its window: it was left at each step that made the class. So its ratio is
that of the new masses.

*A row* :math:`i` *that is left out* has the ratio 1 if its support has mass. For let
:math:`a`, in the class of a :math:`b` that is left at the end, be in its window. Then
:math:`a` is in its support: when the row was left out, its support and its window held
the same of the pieces left then. If :math:`a` was one of these, that is it. If not,
:math:`a` had been left out before for some :math:`a'`, with row :math:`i` still there,
which so holds :math:`a'` as it holds :math:`a`; and :math:`a'` was left then, or left out
in the same way for some :math:`a''` in the class, and so on, to a piece that was left
then, as :math:`b` was. That piece is in the window, so in the support, and with it
:math:`a`.

*Its support has mass* by the condition: a free piece has some and shares it, and so has
some piece in the support of every row that is left. So the likelihood is that of the new
rows, which is the bound (Theorem 12 (i)).

*(i)* Multiply the masses in one group of joined pieces, and those of their classes, by a
:math:`\lambda > 0`. No window that is left holds pieces of two groups, so no new ratio
changes: every :math:`\lambda` gives another best answer. Each group has mass, a free
piece by itself or a support of a row that is left. *(ii)* The mass of a free piece need
not be shared equally with its class: any shares above 0 do as well.
:math:`\blacksquare`

The smallest case: three units failed between 2 and 4, of those that were running at 1
and are watched to 4, and four by 1, of those that failed by 3. Failures between 1 and
3 would only make the first or the second less likely. Without those ages each unit is
certain, whatever share of the units fails by 1.

*What the fit says.* ``npmle`` is ``"not unique"`` in case (i), and in case (ii) if the
two were not held by the same rows until some other piece had been left out for being
worth less. If they were alike before, only the rows that say nothing cut them apart: the mass
is free within one interval, as it is in each innermost interval of an estimate without
truncation, and that is not reported. The steps cost the number of different rows times
the square of the number of pieces, so a large sample is only looked at in a quick way
first. If that does not settle it, it is left as it is, and
``model.maximum_check()`` does the work.

*The quick look.* Let the data have a best answer. The piece of a failure at a known
time has mass at it, and so has, at every step, the piece whose class has it: by Theorem
12 the masses that go with the steps are a best answer of the rows left. That piece is
only ever left out for one that is alike. While the row of the failure is left, no other
piece is in its support. After that, take away its mass, if it lies in a window that is
left and in no support, or move it to a piece that is not alike, as in (b): some
support gains or some window loses mass, and none the other way, so the likelihood would be
above the bound. A row with the piece in its window and not in its support
holds the class of it in the same way, so it is never left out. So if the windows of
these rows hold every piece, and join each piece of such a failure to the next, all the
pieces left at the end are in one group, and none is free: neither (i) nor (ii) holds.

*What it does not say.* The condition is not necessary: by Theorem 26 (iii) the counts can
decide it, and the fit is then looked at, by Theorem 43. ``maximum_check()`` says that
there is no other best curve where Theorem 5, Theorem 11 or Theorem 26 (i) with the arrows
of (a) and (ii) shows it, that there are others where this theorem or Theorem 10 does,
and otherwise what Theorem 43 gives at the fit, or that it is not known.

**Theorem 43.** (What the likelihood depends on.) *Let every window run to the last
piece, let there be a best answer, leave out the rows whose support is their window,
and let each piece lie in some support, no two of them in the same supports and
windows. Take the steps* :math:`u_k`, :math:`k < a^*`, *of Theorem 26, and let* :math:`M`
*be the matrix with a row of zeros and ones for each support with* :math:`b_i < a^*`,
*and a last row with the* :math:`c_k`.

*(a) The likelihood depends on* :math:`u` *through* :math:`M u` *alone: through the
product of the curve's steps* :math:`e^{-u_k}` *over each of those supports, and the
product of all of them, each to the power* :math:`c_k`.

*(b) With a best* :math:`u`, *the best ones are the* :math:`u + v` *with* :math:`M v = 0`
*and no step below 0. So there is another exactly when some* :math:`v \ne 0` *has*
:math:`M v = 0` *and* :math:`v_k \ge 0` *wherever* :math:`u_k = 0`.

*(c) If there is such a* :math:`v`, *there is one with entries -1, 0 and 1.*

*Now let the windows be any. (d) Masses* :math:`q` *that give every row a chance above 0
are as likely as the masses* :math:`p` *if* :math:`q(S_i) / q(W_i) = p(S_i) / p(W_i)` *for
every row; and if* :math:`q(A) = p(A)` *for every run* :math:`A` *of pieces of which the
count as a support is not its count as a window.*

*(e) Let* :math:`p` *have* :math:`p_k D_k = 0` *and* :math:`D_k \le 0` *for every*
:math:`k`, *and let*

.. math::

    Q(v) = \sum_i n_i \left[ \Big(\frac{v(S_i)}{p(S_i)}\Big)^2 -
    \Big(\frac{v(W_i)}{p(W_i)}\Big)^2 \right]

*be above 0 for every* :math:`v`, *no multiple of* :math:`p`, *on the pieces with*
:math:`D_k = 0`. *Then no other distribution near* :math:`p` *is as likely.*

*Argument.* (Lean has not checked it, and it is not called proven.) *(a)* is the formula
for :math:`\ell` in the proof of Theorem 26.

*(b)* If :math:`M v = 0`, every :math:`s_i` and the last sum are as they were, and so is
:math:`\ell`, whatever :math:`u` is. The other way, in that proof no :math:`s_i` differs
between two best answers, as :math:`f` is strictly concave. As :math:`\ell` is the same,
so is :math:`\sum_k c_k u_k`. That is :math:`M v = 0`. If :math:`v_k \ge 0` wherever
:math:`u_k = 0`, then :math:`u + \epsilon v` has no step below 0 for a small
:math:`\epsilon > 0`.

*(c)* By (b) there is more than one best answer, so by Theorem 26 (i) the arrows do not
lead from every end to every other. Its proof gives numbers :math:`t`, 0 or 1 at each end
and not all the same, that do not fall along any arrow. Their steps :math:`v_k = t_{k+1} -
t_k` are -1, 0 or 1, and it shows that :math:`\sum_{k \in S_i} v_k = 0` for the supports
of :math:`M`, that :math:`\sum_k c_k v_k = 0`, and that :math:`v_k \ge 0` where
:math:`u_k = 0`.

*(d)* The first is the formula for :math:`\ell`. For the second, gather the terms of
:math:`\ell` by run: :math:`\log p(A)` has the count of :math:`A` as a support less that
as a window, and a run for which this is 0 drops out.

*(e)* Let :math:`q = p + \delta` have the same total as :math:`p`. Let :math:`\beta` be
:math:`\delta` on the pieces with :math:`D_k = 0`, and :math:`\gamma` on the others, where
:math:`p_k = 0`, so that :math:`\gamma \ge 0`. To second order :math:`\ell(q) - \ell(p) =
\sum_k D_k \delta_k - \frac12 Q(\delta)`. The first sum is at most :math:`-d |\gamma|`
for some :math:`d > 0`. :math:`\beta` differs by no more than a multiple of
:math:`|\gamma|` from one of total 0, which is no multiple of :math:`p`, so :math:`Q(\beta)
\ge h |\beta|^2 - C |\gamma| |\delta|` for some :math:`h > 0` and :math:`C`, and
:math:`Q(\delta)` differs from :math:`Q(\beta)` by at most a multiple of :math:`|\gamma|
|\delta|`. So the difference is at most :math:`-d |\gamma| - \frac12 h |\beta|^2 + C'
|\gamma| |\delta| + o(|\delta|^2)`, which is below 0 for every small :math:`\delta \ne
0`. :math:`\blacksquare`

An example. Let 55 units be watched from 0, of which 50 failed by 12.5 and 5 outlived it;
82 from 4, of which 12 failed by 6.5 and 70 outlived it; and 68 from 7.5, of which 12
failed by 8.5 and 56 outlived it. The chance of the data is that of three shares:
:math:`S(12.5)`, :math:`S(6.5) / S(4)` and :math:`S(8.5) / S(7.5)`. The curve has five
values, and two are free.

*What the fit does.* It is asked only where nothing above settles the matter. The masses
are first taken on to the maximum. With windows open on one side the arrows of Theorem 26
are drawn, a slope counting as 0 down to a millionth of the units and a step as 0 where
fewer than one in 10,000 of those alive fail. If they join all ends there is one best
curve. If not, they give a :math:`v` as in (c), and :math:`\sum_k c_k v_k = 0` is a sum
of whole numbers: that the likelihood is the same along :math:`v` has no rounding in it,
and holds from any curve. So a slope that was taken for 0 and is not is found out, and the
fit then says ``"undetermined"``. With windows closed on both sides and censored rows a
:math:`q` as in (d) is looked for by linear algebra, and its likelihood is worked out. The
answer is ``"not unique"`` if it is as high and the maximum is known, ``"exists"`` if
:math:`Q` is above 0 as in (e), and ``"undetermined"`` otherwise.

How far the best curves lie apart
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Where there are many best curves ``Turnbull.fit(..., solve=True)`` gives, at each age, the
lowest and the highest survival among them all, and ``solve=True`` of a probability plot
through Turnbull's estimate how far the lines of these curves reach. Theorems 44 to 49 are
worked out here. Lean has not checked them, and they are not called proven.

**Theorem 44.** (The range, with its certificate.) *Let* :math:`M` *be a matrix with no
entry below 0, with a row for each of finitely many* :math:`i` *and a column for each of
finitely many* :math:`k`. *Let* :math:`P` *be the set of the* :math:`u \ge 0` *with*
:math:`M u = b`, *with some* :math:`u` *in it, and let* :math:`g` *be any numbers. Call a
column of zeros* free.

*(a)* :math:`\sum_k g_k u_k` *has no upper limit on* :math:`P` *exactly when* :math:`g_k >
0` *for some free* :math:`k`. *If it has one, some* :math:`u` *in* :math:`P` *attains the
highest value.*

*(b) Let* :math:`|b_i - \hat b_i| \le \delta_i`, *and let* :math:`u_k \le U_k` *for every*
:math:`u` *in* :math:`P` *and every* :math:`k` *that is not free. If* :math:`g_k \le 0`
*for every free* :math:`k`, *then for any numbers* :math:`y_i` *and every* :math:`u` *in*
:math:`P`

.. math::

    \sum_k g_k u_k \le \sum_i y_i \hat b_i + \sum_i |y_i| \delta_i + \sum_{k \text{ not
    free}} \max\Big(0, g_k - \sum_i y_i M_{ik}\Big) U_k .

*(c) With* :math:`M`, :math:`c` *and the best* :math:`u` *of Theorem 43 and* :math:`H_j =
\sum_{k < j} u_k`, *the survival* :math:`e^{-H_j}` *at the start of piece* :math:`j \le a^*`
*takes, over the best curves, every value from* :math:`e^{-\max H_j}` *to* :math:`e^{-\min
H_j}` *and no other. If* :math:`H_j` *has no upper limit the lower end is 0, which no best
curve has.*

*Argument.* *(a)* If column :math:`k` is free and :math:`g_k > 0`, let :math:`u_k` grow:
:math:`M u` stays as it is. For the other way let no such :math:`k` be. Setting :math:`u_k =
0` for the free :math:`k` keeps :math:`u` in :math:`P` and does not lower the sum. What is
left of :math:`P` is closed, and bounded: a :math:`k` that is not free has some :math:`M_{ik}
> 0`, and :math:`u_k \le b_i / M_{ik}` as no term of :math:`\sum_l M_{il} u_l = b_i` is below
0. So the sum has a highest value there.

*(b)* :math:`\sum_k g_k u_k = \sum_i y_i b_i + \sum_k (g_k - \sum_i y_i M_{ik}) u_k`. The
first sum is at most :math:`\sum_i y_i \hat b_i + \sum_i |y_i| \delta_i`. In the second a
free :math:`k` adds :math:`g_k u_k \le 0`, and any other at most its term in the bound, as
:math:`0 \le u_k \le U_k`.

*(c)* By Theorem 43 (b) the best :math:`u` are :math:`P` with :math:`b = M u^*`. :math:`P` is
convex and :math:`H_j` linear, so its values are an interval. It holds its ends where it has
them by (a), for :math:`H_j` and for :math:`-H_j`, which is at most 0. :math:`\blacksquare`

**Theorem 45.** (How far a fit in hand can be from what the best curves share.) *In the
setting of Theorem 43 let* :math:`\hat u \ge 0` *be any steps whose sums* :math:`\hat s_i`
*over the supports with* :math:`b_i < a^*` *are above 0,* :math:`w_i = n_i / (e^{\hat s_i} -
1)`, *and let* :math:`D_k = \sum_{i : k \in S_i} w_i - c_k` *be the slopes there. Let*
:math:`e_0, e_i` *be numbers with* :math:`|e_0| < 1` *such that*

.. math::

    D'_k = D_k + \sum_{i : k \in S_i} e_i + e_0 c_k

*is at most 0 for every* :math:`k`, *and 0 where* :math:`\hat u_k > 0`. *Let* :math:`0 < r_i <
\hat s_i` *and*

.. math::

    h_i = \frac{\sqrt{n_i}}{2 \sinh((\hat s_i + r_i) / 2)} , \quad
    A_i = \frac{n_i / (e^{\hat s_i - r_i} - 1) + |e_i|}{1 - |e_0|} , \quad
    R^2 = \sum_i \Big( \frac{|e_i| + |e_0| A_i}{h_i} \Big)^2 .

*If* :math:`R < r_i h_i` *for every* :math:`i`, *then for the steps* :math:`u` *of every best
curve*

.. math::

    \Big| \sum_{k \in S_i} u_k - \hat s_i \Big| \le \frac{R}{h_i} , \quad
    \Big| \sum_k c_k (u_k - \hat u_k) \Big| \le \sum_i \frac{A_i R}{h_i} , \quad
    \sum_k |D'_k| u_k \le \sum_i (|e_i| + |e_0| A_i) \frac{R}{h_i} .

*Argument.* Let :math:`u` be a best one, :math:`v = u - \hat u`, :math:`\sigma_i = \sum_{k \in
S_i} v_k`, :math:`\gamma = \sum_k c_k v_k`, and :math:`u^t = \hat u + t v` for :math:`0 \le t
\le 1`. :math:`\ell` is concave in the steps, and highest at :math:`t = 1`. So along :math:`v`
it does not fall at any :math:`t`: its slope :math:`\sum_i \sigma_i f'(\hat s_i + t \sigma_i)
n_i - \gamma` is at least 0. At :math:`\hat u` the slope along :math:`v` is

.. math::

    \sum_k D_k v_k = \sum_k D'_k u_k - \sum_i e_i \sigma_i - e_0 \gamma ,

as :math:`D'_k \hat u_k = 0`, and the first sum is at most 0. The difference of the two slopes
is

.. math::

    \sum_i n_i \sigma_i [f'(\hat s_i) - f'(\hat s_i + t \sigma_i)] = \sum_i n_i
    |f''(\xi_i)| t \sigma_i^2 , \qquad |f''(\xi)| = \frac{1}{4 \sinh^2(\xi / 2)} ,

with :math:`\xi_i` between :math:`\hat s_i` and :math:`\hat s_i + t \sigma_i`. Let :math:`t` be
such that :math:`t |\sigma_i| \le r_i` for every :math:`i`. Then :math:`n_i |f''(\xi_i)| \ge
h_i^2`, and

.. math::

    t^2 \sum_i h_i^2 \sigma_i^2 \le \sum_i |e_i| \, t |\sigma_i| + |e_0| \, t |\gamma| .

Also :math:`\ell(u^t) - \ell(\hat u)` is at least 0, and at most :math:`t` times the slope at
:math:`\hat u`, so at most the right side. It is :math:`\sum_i n_i [f(\hat s_i + t \sigma_i) -
f(\hat s_i)] - t \gamma`, and :math:`f'` is at most :math:`1 / (e^{\hat s_i - r_i} - 1)` on the
way. So :math:`t |\gamma| \le \sum_i [n_i / (e^{\hat s_i - r_i} - 1) + |e_i|] t |\sigma_i| +
|e_0| t |\gamma|`, which is :math:`t |\gamma| \le \sum_i A_i t |\sigma_i|`. Put this in. With
:math:`\alpha_i = h_i t |\sigma_i|` it says :math:`\sum_i \alpha_i^2 \le \sum_i \alpha_i (|e_i|
+ |e_0| A_i) / h_i \le R (\sum_i \alpha_i^2)^{1/2}`, so that :math:`t |\sigma_i| \le R / h_i <
r_i`.

If some :math:`|\sigma_i| > r_i`, take the largest :math:`t` with :math:`t |\sigma_i| \le r_i`
for every :math:`i`. It is below 1 and has :math:`t |\sigma_i| = r_i` for some :math:`i`, which
was just shown not to be. So :math:`t = 1` will do, and the first two bounds are shown. For the
third, :math:`\sum_k D_k v_k \ge 0` gives :math:`\sum_k |D'_k| u_k \le \sum_i |e_i| |\sigma_i| +
|e_0| |\gamma|`. :math:`\blacksquare`

*How it is used.* :math:`D` is :math:`M'` times the numbers :math:`w_i` and :math:`-1` (for the
row of the :math:`c_k`), and so are its entries in a set :math:`J` of pieces for the columns
:math:`M_J`. So some :math:`e` makes :math:`D'` 0 on :math:`J`, with a length of at most that
of :math:`D_J` over the smallest singular value of :math:`M_J` above 0 (and the same with the
rows of :math:`M` scaled). :math:`J` is the pieces where :math:`\hat u_k > 0` or the slope is
next to 0, and it is made larger until the others have a slope below 0 by more than :math:`e`
can change it. At a fit polished to its last digits that gives sums that are known to some
:math:`10^{-12}`, and they are the :math:`\delta_i` of Theorem 44 (b). Rounding is counted in
the slopes. The singular values themselves are those of a library, and what they say of the
rank is not proven.

**Theorem 46.** (What decides nothing, and groups.) *Let the data have a best answer, with any
windows. Leave out, one after another and as long as there are any, (i) rows whose support and
window hold the same of the pieces left, and (ii) pieces that lie in the window of some row
left and in the support of none. Call the rest the rows and pieces* left.

*(a) The best answers of the data are the best answers of the rows left, on the pieces left,
that give every row left out a chance above 0.*

*(b) Let the pieces left be in groups* :math:`1, \dots, G`, *each a run of pieces, such that
the window of every row left lies in one group and no group can be parted so, and a piece that
no such window holds is a group. The best answers of the rows left are the* :math:`\sum_g
\lambda_g q^g` *with* :math:`\lambda_g \ge 0` *of sum 1,* :math:`\lambda_g > 0` *for the groups
with a row, and* :math:`q^g` *any best answer of the rows of group* :math:`g`, *with the sum
1.*

*(c) At the end of a piece of group* :math:`g` *let* :math:`q^g` *leave from* :math:`\underline
S` *to* :math:`\overline S` *of its mass for later. Over the best answers of the data the
survival there has the greatest lower bound* :math:`\underline S` *if* :math:`g` *is the first
group, and 0 if not; and the least upper bound* :math:`\overline S` *if* :math:`g` *is the
last, and 1 if not.*

*Argument.* *(a)* Let :math:`p` be a best answer of the data, and suppose that it is one of
the rows left so far, and no piece left out so far has mass in it. A row as in (i) has the
chance 1 at all masses that give its window some, so the others have the same likelihood as
all, at those. If some :math:`q` were better for the others, so would :math:`(1 - \epsilon) q +
\epsilon p` be for a small :math:`\epsilon > 0`, which gives every row left out a chance, and
:math:`p` would not be best. So :math:`p` is best for the others. If a piece as in (ii) had
mass in it, without that mass the chance of no row left would be lower, and that of the row
with the window higher. So it has none. The other way, a best answer of the rows left that
gives the rows left out a chance is as likely on all rows as :math:`p`.

*(b)* A row's chance is a ratio of masses in one group, so it is that under :math:`q^g`. The
log-likelihood is the sum of those of the groups, and each is highest by itself.

*(c)* The survival is :math:`\sum_{g' > g} \lambda_{g'} + \lambda_g S^g` with :math:`S^g` what
:math:`q^g` leaves. It is at least :math:`\underline S` if no group is before :math:`g`, and at
most :math:`\overline S` if none is after. Put all but :math:`\epsilon` of the mass in the
groups before :math:`g` or after it, or in :math:`g` if there are none, and take the
:math:`q^g` at the end wanted: the survival comes as near to the bound as is asked. That every
row left out has a chance changes nothing: mix in :math:`\epsilon` of :math:`p`, which in a
group :math:`g` is a mixture of best answers in the steps :math:`u` of Theorem 43 (where the
best ones are a convex set), or, with one :math:`q^g`, none at all. :math:`\blacksquare`

*In plain words.* Where nothing was watched across some age, nothing says how many fail before
it, and the survival on its far side can be anything from 0 to 1. Each group by itself is
settled by its own rows: by Theorem 44 if all its windows end, or all start, with the group; and
by Theorem 11, as one curve, if all its failures are at known ages. For a group of another kind
only some of the best curves are known (Theorem 43 (d)), and ``solve=True`` refuses.

*What is a convention.* Pieces beside each other that the same rows left hold are one, and where
in it a failure lies is free, as in every Turnbull estimate. The survival is given as if it lay
at the end. Pieces in no support have no mass, also where no window holds them: the survival is
that of a unit that has reached the first age at which a failure could have been seen.

*The example of Theorem 43.* :math:`S(12.5) = 5/55` is settled. :math:`S(4)` can be anything from
0.1293 to 1, :math:`S(6.5)` from 0.1104 to :math:`70/82`, and :math:`S(8.5)` from 0.0909 to
0.7030.

*A check by other means* (``research/best_answer/turnbull_range/trial.py``). On random data with
many best curves every curve that an EM from 24 random starts ended at was in the range, and at
each end there was a curve as likely as the best of those.

**Theorem 47.** (Heights on the paper.) *Let* :math:`G` *be a distribution with a density*
:math:`g > 0` *on the whole line, and* :math:`\psi(H) = G^{-1}(1 - e^{-H})` *for* :math:`H >
0`. *Then* :math:`\psi` *rises from minus to plus infinity. If* :math:`r = g / (1 - G)` *does not
fall,* :math:`\psi` *is concave. If* :math:`g / G` *does not rise,* :math:`-G^{-1}(e^{-H})` *is
concave too. Both hold for the smallest extreme value, the largest extreme value, the logistic
and the normal law, and* :math:`-G^{-1}(e^{-H})` *is the* :math:`\psi` *of the law of minus the
variable: that of the other extreme value for the first two, and its own for the last two.*

*Argument.* With :math:`z = \psi(H)`, :math:`1 - G(z) = e^{-H}`, so :math:`dz / dH = e^{-H} /
g(z) = 1 / r(z)`, which is above 0 and does not rise with :math:`z`, nor so with :math:`H`. The
variable with its sign changed has the law :math:`1 - G(-z)`, whose hazard at :math:`z` is
:math:`g(-z) / G(-z)`, and :math:`-G^{-1}(e^{-H})` solves :math:`G(-z) = e^{-H}`: it is that
law's :math:`\psi`. The hazards: :math:`e^z` for the smallest extreme value; :math:`G(z)` for the
logistic; :math:`1 / (e^{w} - 1) \cdot w` with :math:`w = e^{-z}` for the largest, which falls
with :math:`w`; and for the normal law :math:`r' = r (r - z) \ge 0`, as :math:`r(z)` is the mean
of the part of the law beyond :math:`z`. Two are their own mirror images, and the extreme values
each other's. :math:`\blacksquare`

Let now :math:`P` be the best curves :math:`u \ge 0` with :math:`M u = b` of Theorem 44 (c), in the
steps of the cumulative hazard (or, with right truncation, in those read from the last age to the
first). Let :math:`x_1 \le \dots \le x_n`, not all the same, be the ages on the paper's axis at
which some curve in :math:`P` has a step, but for an age by which all have failed in every one,
and :math:`H_i(u)` the sum of the steps up to :math:`x_i`. (With right truncation take
:math:`-x_i` and Theorem 47's second :math:`\psi`, which turns the line half round and leaves its
slope as it is.) Let :math:`P^\circ` be the curves with every one of these steps above 0. Their
line by least squares has the slope :math:`\beta` and meets the height 0 at :math:`\mu`:

.. math::

    \beta(u) = \sum_i a_i \psi(H_i) , \quad a_i = \frac{x_i - \bar x}{\sum_j (x_j - \bar x)^2} ,
    \qquad \mu(u) = \bar x - \frac{1}{\beta(u)} \frac1n \sum_i \psi(H_i) .

**Theorem 48.** (Ends that are not there.) *Let* :math:`\psi` *be concave, and rise from minus to
plus infinity.*

*(a)* :math:`\beta > 0` *on* :math:`P^\circ`. *It has no upper limit there if* :math:`H_1` *can come
to 0 on* :math:`P`, *or if for some* :math:`j > 1` *a free step is in* :math:`H_j` *and not in*
:math:`H_{j-1}`. *In all other cases it has one.*

*(b) Let some free step be in every* :math:`H_i`. *Then the greatest lower bound of* :math:`\beta`
*is* :math:`\psi'(\infty)` *times the least of* :math:`\sum_i a_i H_i` *on* :math:`P`, *and no curve
is at it unless* :math:`\psi` *is a straight line from some point on.*

*(c) Let* :math:`\psi(H)` *with* :math:`H \to 0`, *or with* :math:`H \to \infty`, *go to infinity so
that* :math:`\psi(H') / \psi(H) \to 1` *when* :math:`H' / H` *stays between two numbers above 0, and
as* :math:`H' - H` *is bounded for the second. If only* :math:`H_1, \dots, H_j` *go to 0 along a
straight line in* :math:`P`, :math:`\mu` *goes to* :math:`\bar x - (j / n) / \sum_{i \le j} a_i`; *if
only* :math:`H_j, \dots, H_n` *go to infinity by a free step, it goes to* :math:`\bar x - ((n - j +
1) / n) / \sum_{i \ge j} a_i`.

*(d) Let* :math:`J` *be the pieces in which some curve in* :math:`P` *has a step. There is exactly one
curve in* :math:`P` *at which* :math:`\sum_{k \in J} [\log(1 - e^{-u_k}) - u_k]` *is highest. Its steps
in* :math:`J` *are above 0.*

*Argument.* *(a)* Let :math:`A_i = \sum_{l \le i} a_l`. It is 0 for :math:`i = n` and below 0 for
:math:`i < n`, as the :math:`a_i` rise and sum to 0 without being all 0. So :math:`\beta = \sum_{i < n} (-A_i) [\psi(H_{i+1}) - \psi(H_i)]`, in which no
term is below 0, and those with a step are above 0. If :math:`H_1` goes to 0 along a line from a
curve of :math:`P^\circ`, some :math:`H_i` stays above 0 or all go to 0. The second cannot be unless
all steps are free, as :math:`M u = b`; then hold :math:`H_n`. So some difference
:math:`\psi(H_{i+1}) - \psi(H_i)` goes to infinity. If :math:`H_j` grows and :math:`H_{j-1}` stays, so
does :math:`\psi(H_j) - \psi(H_{j-1})`. Else every :math:`H_i` that matters is between two numbers
above 0, or all of them go up by the same free steps, by which no difference grows, as
:math:`\psi` is concave.

*(b)* Let :math:`t` be that step. Each difference above is :math:`\int \psi'` over a stretch of a fixed
length that moves up with :math:`t`. :math:`\psi'` does not rise, so the difference does not, and its
limit is :math:`\psi'(\infty) (H_{i+1} - H_i)`. So for the other steps as they are the greatest lower
bound is :math:`\psi'(\infty) \sum_i a_i H_i`, in which :math:`t` drops out, and then the least over
these is taken.

*(c)* In :math:`\frac1n \sum_i \psi(H_i)` and in :math:`\sum_i a_i \psi(H_i)` the terms that go to
infinity do so as one of them does, so the ratio goes to :math:`(j / n) / \sum_{i \le j} a_i`, and
likewise at the other end.

*(d)* :math:`\log(1 - e^{-u}) - u` is strictly concave, and goes to minus infinity at 0 and at
infinity. The mean of one curve for each piece of :math:`J` with a step there is a curve at which the
sum is finite. So the sum is highest at some curve, and by strict concavity the steps in :math:`J` are
the same at any two; those outside are 0. :math:`\blacksquare`

**Theorem 49.** (The ends by boxes.) *Let* :math:`c_1, \dots, c_n` *be any numbers and* :math:`0 \le
l_i \le h_i \le \infty`, *both rising with* :math:`i`.

*(a) For* :math:`u` *in* :math:`P^\circ` *with* :math:`l_i \le H_i \le h_i` *let* :math:`y_i =
\psi(H_i)`. *Then, for any points* :math:`t > 0`,

.. math::

    y_i \le \psi(t) + \psi'(t) (H_i - t) , \quad
    y_i \ge \psi(l_i) + \kappa_i (H_i - l_i) \text{ if } l_i > 0 , \quad
    y_i \le \psi(h_i) \text{ if } h_i < \infty ,

.. math::

    \psi'(h_{i+1}) (H_{i+1} - H_i) \le y_{i+1} - y_i \le \psi'(l_i) (H_{i+1} - H_i) , \quad 0 \le
    y_{i+1} - y_i ,

*where* :math:`\kappa_i` *is the slope of the chord over* :math:`[l_i, h_i]`, *or*
:math:`\psi'(\infty)` *for* :math:`h_i = \infty`, *and the bounds with* :math:`l_i = 0` *or*
:math:`h_{i+1} = \infty` *are left out. So* :math:`\sum_i c_i \psi(H_i)` *is at most the highest*
:math:`\sum_i c_i y_i` *of the linear program with* :math:`M u = b`, :math:`u \ge 0` *and these rows, and
so at most what any multipliers of its dual program give, as in Theorem 44 (b).*

*(b) Let the boxes cover* :math:`P`. *If in every one the bound of (a) with* :math:`c_i = a_i` *is at
most* :math:`B`, *no* :math:`u` *in* :math:`P^\circ` *has* :math:`\beta(u) > B`; *with* :math:`c_i = -a_i`
*none has* :math:`\beta(u) < -B`.

*(c) With* :math:`c_i = \frac1n + (m - \bar x) a_i`, :math:`\sum_i c_i \psi(H_i) = \beta(u) (m -
\mu(u))`. *So if in every box the bound with these* :math:`c_i` *is at most 0, no* :math:`\mu(u)` *is
below* :math:`m`; *with* :math:`-c_i`, *none is above* :math:`m`. *A box for which that holds at* :math:`m`
*need not be looked at again for a lower* :math:`m` *(with* :math:`-c_i`, *a higher). If the bounds are
at most* :math:`E > 0`, *and* :math:`\beta \ge \beta_0 > 0` *on* :math:`P^\circ`, *then no* :math:`\mu(u)` *is
below* :math:`m - E / \beta_0`, *or above* :math:`m + E / \beta_0`.

*Argument.* *(a)* A concave function is below its tangents and above its chords; with no end to the
box, its slope is nowhere below :math:`\psi'(\infty)`. The difference of two heights is the slope
between them times the difference of the hazards, and the slope is between those at the two ends of
the boxes. :math:`\psi` rises, and :math:`H_{i+1} \ge H_i`. *(b)* is (a) for the formula of the slope.
*(c)* The identity is that of :math:`\mu`, multiplied by :math:`\beta`. For :math:`\mu(u) < m` the
right side is above 0. For a fixed :math:`u` it rises with :math:`m`, as :math:`\beta(u) > 0`. And
:math:`\beta(u) (m - \mu(u)) \le E` is :math:`\mu(u) \ge m - E / \beta(u)`. :math:`\blacksquare`

*In plain words.* The slope is a sum of heights, some of them taken away, so it is neither concave nor
convex and a climb could end at a lower peak. In a small box of the hazards each height is all but a
straight line, and the highest sum is a linear program. Boxes that cannot hold a better line than one in
hand are done with, and the others are cut in two. The parameters of a family follow: for a Weibull the
shape is :math:`\beta` and the scale :math:`e^\mu`, and for a Normal the spread is :math:`1 / \beta` and the
mean :math:`\mu`.

*What the fit does.* ``Weibull.fit(..., how="MPP", heuristic="Turnbull", solve=True)`` looks for each end
until no line is beyond it by more than a millionth of the slope, or of the spread of the ages on the
paper, and stops after 3,000 linear programs. That a box holds no best curve is shown by multipliers too, and
not taken from the solver: where they do not show it, the box is bounded by the ends of its heights. ``at_least`` and ``at_most`` are what no line is beyond, so
that they say how far it came. Where the search ends at a limit of (c), the line of no curve is there. The
model's own line is that of the curve of (d): the best curve that would also be the most likely one if, at
each of the ages, two more units had been watched, of which one failed then and one outlived it. Rounding
is counted in the bounds as if the heights were no larger than those at the ends of the boxes; it is an
allowance, and not a proof.

*An example.* On the data of Theorem 43 some best curves have next to no failures by 4. So the shape of the
Weibull has no upper limit (a), while it is at least 0.1497; and the scale is between 0.0329 and 10.61.

*A check by other means* (``research/best_answer/turnbull_range/trial_line.py``). On random data a walk over
the best curves that an EM ends at met no line outside the range, and the curves given for the ends that are
reached are there, and as likely as the best.

A ceiling for a few windows
~~~~~~~~~~~~~~~~~~~~~~~~~~~

What is left is censored rows with windows closed on both sides. Let :math:`V_1,
\dots, V_d` be the different windows that are not all the pieces, :math:`N_j` the
count of the rows with the window :math:`V_j`, and let every sum of masses be 1:

.. math::

    \ell(p) = \sum_i n_i \log p(S_i) - \sum_{j \le d} N_j \log p(V_j) .

Only the second sum is not concave, and it sees :math:`p` through the :math:`d`
numbers :math:`p(V_j)`. For given :math:`0 \le l_j < u_j \le 1` call the masses with
:math:`l_j \le p(V_j) \le u_j` for every :math:`j` a *box*. For a set :math:`R` of
rows with the window :math:`V_j` let :math:`B(R)` be a number that :math:`\sum_{i
\in R} n_i \log [p(S_i) / p(V_j)]` is never above: 0, or the ceiling of Theorem 3
for the masses :math:`p_k / p(V_j)`, and :math:`B_j` that of all such rows.

**Theorem 29.** (The ceiling of a box.) *Let* :math:`G` *be a set of windows that
holds each with* :math:`l_j = 0`. *For* :math:`j \notin G` *let* :math:`a_j + b_j
x` *be the line through* :math:`-\log x` *at* :math:`l_j` *and* :math:`u_j`. *Take
any* :math:`s_i > 0` *for the rows with no window in* :math:`G`, *and any*
:math:`y_j, z_j \ge 0`, *with* :math:`z_j = 0` *where* :math:`l_j = 0`. *Then
every* :math:`p` *in the box has*

.. math::

    \ell(p) \le \sum_{j \in G} B_j + \sum_{i : W_i \notin G} n_i (\log s_i - 1) +
    \sum_{j \notin G} N_j a_j + \sum_j (y_j u_j - z_j l_j) + \max_k g_k ,

*with* :math:`g_k = \sum_{i : W_i \notin G, k \in S_i} n_i / s_i + \sum_{j \notin
G, k \in V_j} N_j b_j - \sum_{j : k \in V_j} (y_j - z_j)`.

*Proof.* The rows with a window in :math:`G` add at most :math:`\sum_G B_j`. For
the others :math:`\log p(S_i) \le \log s_i - 1 + p(S_i) / s_i`, and :math:`-\log
p(V_j) \le a_j + b_j p(V_j)`, as a convex function is below its chord. Add
:math:`y_j (u_j - p(V_j)) \ge 0` and :math:`z_j (p(V_j) - l_j) \ge 0`. The terms in
:math:`p` are :math:`\sum_k p_k g_k \le \max_k g_k`. :math:`\blacksquare`

**Theorem 30.** (Near the fit.) *Let every* :math:`l_j > 0`, *and let* :math:`\hat
p` *be allowed masses in the box, with the slopes* :math:`D_k`. *Let* :math:`C`
*be a convex set of masses in the box that holds* :math:`\hat p` *and every*
:math:`p` *of the box with* :math:`\ell(p) \ge \ell(\hat p)`. *On* :math:`C` *let*
:math:`p(S_i) \le m_i`. *Let* :math:`O` *be pieces with* :math:`\hat p_k = 0` *and*
:math:`D_k < 0`, *and on* :math:`C` *let* :math:`p_k \le e_k` *for these, with*
:math:`e_k > 0`. *If every* :math:`v` *with the sum 0 has*

.. math::

    \sum_j N_j \left( \frac{v(V_j)}{l_j} \right)^2 \le \sum_i n_i \left(
    \frac{v(S_i)}{m_i} \right)^2 + 2 \sum_{k \in O} \frac{|D_k|}{e_k} v_k^2 ,

*then every* :math:`p` *of the box has* :math:`\ell(p) \le \ell(\hat p) + \max(0,
\max_{k \notin O} D_k)`.

*Proof.* Let :math:`\ell(p) \ge \ell(\hat p)`, or there is nothing to show. Then
:math:`p` and the points between it and :math:`\hat p` are in :math:`C`. With
:math:`v = p - \hat p`, for some point :math:`q` between them

.. math::

    \ell(p) = \ell(\hat p) + \sum_k D_k v_k + \frac12 \left[ \sum_j N_j \left(
    \frac{v(V_j)}{q(V_j)} \right)^2 - \sum_i n_i \left( \frac{v(S_i)}{q(S_i)}
    \right)^2 \right] ,

and the bracket is at most the same with :math:`l_j` and :math:`m_i` in place of
:math:`q(V_j)` and :math:`q(S_i)`, so at most :math:`2 \sum_O |D_k| v_k^2 / e_k`. As
:math:`\sum_k \hat p_k D_k = 0`, the middle term is :math:`\sum_k D_k p_k`. In
:math:`O` it is :math:`p_k = v_k \le e_k`, so :math:`D_k p_k \le - |D_k| v_k^2 /
e_k`, which pays for the bracket. The rest is at most the greatest of the other
:math:`D_k`, or 0. :math:`\blacksquare`

**Theorem 31.** (All the boxes.) *Let* :math:`\hat p` *be allowed masses, and let
finitely many boxes hold every* :math:`p` *with* :math:`\ell(p) \ge \ell(\hat p)`.
*Let* :math:`\ell` *be at most* :math:`h` *in a box, a number for each. (i) No
masses have* :math:`\ell` *above the greatest* :math:`h`, *and* :math:`\ell(\hat p)`.
*(ii) If* :math:`h \le \ell(\hat p)` *for every box with some* :math:`l_j = 0`,
*there is a best answer. (iii) If* :math:`\ell(p) \ge c`, *then*

.. math::

    n_i \log \frac{p(S_i)}{p(V_j)} \ge c - \sum_{j' \ne j} B_{j'} - B(R)

*for a row* :math:`i` *with the window* :math:`V_j` *and* :math:`R` *the other
rows with that window.*

*Proof.* *(i)* is what is said of the boxes. *(ii)* The masses in the boxes with
every :math:`l_j > 0` are a closed and bounded set, on which :math:`\ell` is
continuous, with values in :math:`[-\infty, 0]`. If the set is not empty it has a
highest point there. That or :math:`\hat p` is a best answer, as no masses outside
the set are above :math:`\hat p`. *(iii)* The rows with no such window add at most
0, those of :math:`V_{j'}` at most :math:`B_{j'}`, and those of :math:`R` at most
:math:`B(R)`. :math:`\blacksquare`

*What the code does.* This is too slow for every fit: ``model.maximum_check()``
does it, for up to six windows and a fixed amount of work, which is counted and not
timed, so that the answer is the same on any computer. With two or three windows
and up to 100 units it mostly takes seconds, at times 20; it stops after about half
a minute and says that the search reached its limit. The first box has the
:math:`l_j` that (iii) gives: it says :math:`p(S_i) \ge \rho_i p(V_j)` with a
number :math:`\rho_i`, and the least :math:`p(V_j)` under such conditions has a
bound as in Theorem 29. One box about the fit is settled by Theorem 30. There
:math:`C` is where the concave function :math:`\sum_i n_i \log p(S_i) + \sum_j N_j
[a_j + b_j p(V_j)]`, which is at least :math:`\ell`, is at least :math:`\ell(\hat
p)`, and the :math:`m_i` and :math:`e_k` are bounds as in Theorem 29, with one
multiplier more for that condition. The other boxes are cut in two till Theorem 29
puts them below the fit. The numbers :math:`s_i`, :math:`y_j` and :math:`z_j` come
from linear programs, whose errors only make the ceiling less close: it is worked
out from them in the closed form. The rounding of that has a bound for Theorem 29's
ceilings; for Theorem 30 it is an estimate, which no "there is a best answer" rests
on. Its condition is asked only of the :math:`v` that change some support, window or
piece of :math:`O`, as both sides are 0 for the others. Those directions are told
apart by their singular values, and none is close to 0: with :math:`t_k` the sum of
the first :math:`k` of the :math:`v`, a run of pieces has the sum of :math:`t` at one
end less :math:`t` at the other. So the matrix is that of the edges of a graph with
:math:`K` nodes, and the least eigenvalue above 0 of a graph's Laplacian is at least
:math:`4 / K^2`. A :math:`v` at right angles to those that change nothing is no
longer than any other with the same changes, such as that of :math:`t` less its mean
over each connected part of the graph, and that is at most twice as long as this
:math:`t`. So the least singular value above 0 is at least :math:`1 / K`. If better masses
are met on the way the answer is that the fit is beaten, as it is on the data of
Theorem 16. With :math:`v = 30` the data of Theorem 13 are shown to have a best
answer, which no condition here on the windows alone can show.

Panel counts: the mean function
-------------------------------

Unit :math:`i`, with the weight :math:`w_i > 0`, is inspected at its own times.
Its mean count by :math:`t` is :math:`w_i \Lambda(t)`, with :math:`\Lambda \ge 0`
non-decreasing. (Without covariates :math:`w_i = 1`.) The *likelihood*
(``how="MLE"``) takes the counts between its inspections as independent Poisson
counts; the *pseudo-likelihood* (``how="pseudo"``) takes its total count at each
inspection as a Poisson count of its own. Let :math:`\delta_k \ge 0` be the steps
of :math:`\Lambda` over the cells between the inspection times. Both are, but for
a constant,

.. math::

    \ell(\delta) = \sum_r n_r \log \sum_{k \in C_r} \delta_k - \sum_k R_k
    \delta_k ,

with a run of cells :math:`C_r` for each count :math:`n_r > 0`, and :math:`R_k >
0` the weight of the units (of the inspections, for the second) seen in cell
:math:`k` or later: some unit is inspected at the end of the last cell.

**Theorem 18.** *There is always a best mean function, and no lower peak. With no
events it is 0.*

*Proof.* :math:`\ell` is concave. As a logarithm grows slower than a line and
every :math:`R_k > 0`, :math:`\ell \to -\infty` as any step grows. So the
:math:`\delta \ge 0` with :math:`\ell \ge c` are bounded, and closed, as
:math:`\ell` is continuous with values in :math:`[-\infty, \infty)`.
:math:`\blacksquare`

**Theorem 19.** (The fit in hand.) *Let* :math:`\delta` *be any steps with*
:math:`D_r = \sum_{k \in C_r} \delta_k > 0` *for each* :math:`r`, :math:`G_k =
\sum_{r : k \in C_r} n_r / D_r`, *and* :math:`a \ge \max_k G_k / R_k`,
:math:`a > 0`. *With* :math:`E = \sum_r n_r`, *for every* :math:`\delta'`

.. math::

    \ell(\delta') - \ell(\delta) \le E (\log a - 1) + \sum_k R_k \delta_k .

*Proof.* :math:`\log x \le x / a - 1 + \log a` for every :math:`x \ge 0`. With
:math:`x = D'_r / D_r` the left side is at most :math:`\sum_k \delta'_k (G_k / a -
R_k) + E (\log a - 1) + \sum_k R_k \delta_k`, and every bracket is at most 0.
:math:`\blacksquare`

At a best answer :math:`G_k \le R_k`, with equality where :math:`\delta_k > 0`,
so :math:`\sum_k R_k \delta_k = E` and with :math:`a = 1` the right side is 0.

**Theorem 20.** *The best mean function is the only one at the ends of the runs*
:math:`C_r`, *at the inspections just before them, and at each unit's last
inspection (for the pseudo-likelihood, at every inspection).*

*Proof.* Let two be best, and :math:`v` be their difference at those times. Halfway
between them :math:`\ell` is as high, and it is constant along the line through
both. So :math:`v` is the same at the two ends of each run, as the logarithm is
strictly concave. It is the same at two times at which the function halfway is
equal: neither of the two falls between them, so neither rises. It is 0 at time 0,
and where the function halfway is 0, as both are then.

Suppose :math:`v \ne 0` at some time. Collect all times joined to it by these two
relations; :math:`v` is the same at all of them, and not 0. The function halfway
is above 0 there, and there is room between its values there and at the times
just outside. So the whole collection can be moved up or down a little by itself.
That changes no :math:`D_r`, and changes :math:`\sum_k R_k \delta_k` by the
weight of the units whose last inspection is among those times, times the move. As
no move is better, there is none. So some time of the collection is the end of a
run, or the inspection before one, and the run has both its ends in it. Now
stretch the values over the collection away from the lowest, by a small factor.
There is room, no last inspection moves, and that run's :math:`D_r` grows: better
than the best. So :math:`v = 0`. :math:`\blacksquare`

At other inspections of ``how="MLE"``, where a unit is only passing with no event
since, :math:`\Lambda` may be anything between its neighbours.

**Theorem 21.** *For the pseudo-likelihood the isotonic regression of the mean
counts, weighted by* :math:`w`, *is the best mean function, in finitely many
steps.*

*Proof.* At time :math:`l` let :math:`T_l` be the total count and :math:`U_l` the
weight inspected then. The regression pools neighbouring times into blocks with
the value :math:`\sum T / \sum U`, rising from block to block, and in each block
the later part has a mean of at most the block's value (or the block would have
been cut there). With :math:`\Lambda` that function, :math:`G_k - R_k = \sum_{l
\ge k} (T_l / \Lambda_l - U_l)`, with 0 for :math:`T_l / \Lambda_l`
where both are 0. Over a whole block with an event the sum is 0, and over the
later part of one at most 0. A block without events can only be the first; its
value is 0, so it has no step, and the sum over it, or over a part of it, is minus
the weight there. So :math:`G_k \le R_k`, with equality at the start of every block
with an event, the only cells with a step. Take
:math:`a = 1` in Theorem 19: :math:`\sum_k R_k \delta_k = \sum_l U_l \Lambda_l =
E`. :math:`\blacksquare`

Panel counts: the regression
----------------------------

Now :math:`w_i = e^{\beta' z_i}`. The likelihood gains :math:`\sum_i N_i \beta'
z_i` (with a term for each inspection, for the pseudo-likelihood). Columns that
the others and a constant give are left out: no :math:`d \ne 0` has :math:`d'
z_i` the same for every unit.

**Theorem 22.** (A bounded set of best answers: exact.) *Some unit counted an event. The best answers
are a bounded set, not empty, unless there is a* :math:`d \ne 0` *such that for
every inspection time* :math:`t`, *each unit that had counted an event by*
:math:`t` *has* :math:`d' z` *at least as high as every unit inspected at*
:math:`t` *or later. If there is such a* :math:`d`, *there is no best answer, or
the coefficients of the best answers run to infinity. There is none if, for such
a* :math:`d`, *a unit that had counted no event by its last inspection, at*
:math:`t`, *has* :math:`d' z` *below that of every unit that had counted one by*
:math:`t`, *and there are such units.*

*Proof.* Let :math:`v_i = d' z_i`. *With such a* :math:`d`. Let
:math:`g(t)` be minus the least :math:`v_i` among the units with an event by
:math:`t`; before the first event, minus the largest :math:`v` of all. (:math:`g`
does not fall: the least runs over more units as time goes on.) Move
:math:`\beta` to :math:`\beta + s d` and :math:`\Lambda(t)` to :math:`\Lambda(t)
e^{s g(t)}`, :math:`s > 0`, still non-decreasing. At an
inspection by which unit :math:`i` had an event, :math:`v_i` is at least the
least and, as it is inspected then, at most the least: :math:`g(t) + v_i = 0`,
and its mean stays. At any other inspection of any unit :math:`g(t) + v_i \le 0`:
its mean does not rise. A mean between two inspections with an event in it does
not fall: its later end stays and its earlier end does not rise. So neither
likelihood falls, for any :math:`s`. From a best answer the whole ray is of best
answers.

*There is none.* Let unit :math:`i` be the one without an event by its last
inspection, at :math:`t`. Its terms add to minus its mean there for the
likelihood, and to minus the sum of its means for the pseudo-likelihood. An answer
with :math:`\ell > -\infty` has :math:`\Lambda(t) > 0`, as some unit had an event
by :math:`t`. As :math:`v_i` is below the least of those with an event by
:math:`t`, :math:`g(t) + v_i < 0`: along :math:`d` its mean at :math:`t` falls, so
its terms rise, and no others fall. So no answer is the best.

*Without such a* :math:`d` *there is a bounded set of best answers.* Take answers
with :math:`\ell \ge c`. The terms of each unit are bounded above, so each unit's
are bounded below too. So, at each inspection of the pseudo-likelihood, and at a
unit's last inspection for the likelihood, its mean :math:`e^{\beta' z_i}
\Lambda(t)` is bounded above, as :math:`N \log m - m \to -\infty`; and the mean
between two inspections with an event in it is bounded away from 0, so that at
the end of it, and at every later inspection of the unit, the mean is too.

If the :math:`\beta` are bounded, :math:`\Lambda` is bounded at each unit's last
inspection, so everywhere. The set of answers with :math:`\ell \ge c` is closed
(:math:`\ell` is continuous with values in :math:`[-\infty, \infty)`), and there
is a best one. If not, take answers with :math:`|\beta| \to \infty`,
:math:`\beta / |\beta| \to d`, and :math:`\log \Lambda(t) / |\beta| \to g(t)` in
:math:`[-\infty, \infty]`, which does not fall. At an inspection of a unit with
an event by then :math:`g(t) + v_i = 0`. At any other inspection of a unit,
:math:`g(t) + v_i \le 0`: its mean is at most that at its last inspection. So a unit
with an event by :math:`t`, inspected at :math:`t`, and one inspected at :math:`t'
\ge t` have :math:`-v_i = g(t) \le g(t') \le -v_j`. (If the first is not inspected at
:math:`t`, use its last inspection before it, by which it had an event.) As
:math:`|d| = 1` this is a :math:`d` of the kind excluded. :math:`\blacksquare`

In plain words: *no combination of the covariates puts every unit that has
counted an event at or above all the units inspected with it or after it.*

This is exact for a *bounded set* of best answers, not for *a* best answer. With
such a combination there can be best answers, without end: let one unit with
:math:`z = 1` be inspected at 1 with 3 events, and one with :math:`z = 0` at 2
with 5. Every :math:`\beta \ge \log (3/5)` meets both counts, with :math:`\Lambda(1)
= 3 e^{-\beta}` and :math:`\Lambda(2) = 5`, so every one of them is best. The fit
refuses data that are proven to have such a combination because there is then no
*single* best fit, though there may be best ones.

**Theorem 23.** (One height.) *In* :math:`\alpha_t = \log \Lambda(t)` *and*
:math:`\beta` *both likelihoods are concave. So every peak is a best answer, and
the highest value over all mean functions at a given* :math:`\beta`,
:math:`P(\beta)`, *is concave.*

*Proof.* The mean between two inspections has the log :math:`\beta' z_i +
\alpha_t + \log(1 - e^{-(\alpha_t - \alpha_{t'})})`: a linear function and a
concave one (:math:`f` of Theorem 14) of a linear one. Minus an exponential of a
linear function is concave. The condition :math:`\alpha_{t'} \le \alpha_t` is
linear. (Where :math:`\Lambda(t) = 0`, :math:`\alpha_t = -\infty`, and the values
are limits of those beside it.) For the last: halfway between :math:`(\alpha,
\beta)` and :math:`(\alpha', \beta')` the value is at least the mean of the two;
take the best :math:`\alpha` for each. :math:`\blacksquare`

In the steps :math:`\delta` and :math:`\beta` together they are not concave.

**Theorem 24.** (The error of a slope.) *At a given* :math:`\beta` *let* :math:`m`
*be the means (of each unit at its last inspection, or at each inspection for the
pseudo-likelihood) under a mean function whose* :math:`\ell` *is at most*
:math:`\epsilon` *below* :math:`P(\beta)`. *Then* :math:`g = \sum_i (N_i - m_i)
z_i` *differs from a slope of* :math:`P` *at* :math:`\beta`, *along any direction
with* :math:`v_i` *the covariates along it, by at most* :math:`\sqrt{2 \epsilon
Q} + \frac23 \epsilon V`, *where* :math:`Q = \sum_i m_i v_i^2` *and* :math:`V =
\max_i |v_i|`.

*Proof.* Let :math:`m^*` belong to the best mean function (Theorem 18). The
function of :math:`(\alpha, \beta)` lies below its tangent at the best
:math:`\alpha`, whose slope in :math:`\alpha` is not above 0 in any direction
allowed. So :math:`P(\beta') \le P(\beta) + g^{*\prime} (\beta' - \beta)` with
:math:`g^* = \sum_i (N_i - m^*_i) z_i`: a slope of :math:`P`. Going from the best
:math:`\alpha` to the one in hand, at the same :math:`\beta`, the terms other
than the exponentials stay below their tangents, so the shortfall is at least
that of the exponentials alone:

.. math::

    \sum_i \left[ m^*_i \log \frac{m^*_i}{m_i} - m^*_i + m_i \right] \le \epsilon .

(Where :math:`m_i = 0 < m^*_i` the same holds of :math:`\alpha` cut off at a
large negative number, and the left side would be infinite: this does not
happen.) For :math:`x \ge 0`, :math:`3 (x - 1)^2 \le (2 x + 4)(x \log x - x + 1)`:
at :math:`x = 1` both sides and their first two derivatives agree, and the
difference has the second derivative :math:`4 (\log x + 1 / x - 1) \ge 0`. So
each term is at least :math:`\frac{3 (m^*_i - m_i)^2}{2 m^*_i + 4 m_i}`. With
:math:`X = \sum_i |m^*_i - m_i| |v_i|` Cauchy's inequality gives

.. math::

    X^2 \le \frac{\epsilon}{3} \sum_i (2 m^*_i + 4 m_i) v_i^2 \le
    \frac{\epsilon}{3} (6 Q + 2 V X) ,

so :math:`X \le \frac23 \epsilon V + \sqrt{2 \epsilon Q}`. :math:`\blacksquare`

**Theorem 25.** (The fit in hand.) *Let there be* :math:`D` *covariates, in units
in which lengths are measured (the code takes standard errors). Let* :math:`c_0,
\dots, c_D` *be directions of length 1,* :math:`\rho > 0`, *and* :math:`\hat
\beta` *the fit. Let* :math:`g` *be the slope of Theorem 24 at* :math:`\hat\beta`
*and* :math:`g_j` *that at* :math:`\hat\beta + \rho c_j`, *each wrong by at most*
:math:`\eta`, *and let the mean function of the fit be at most* :math:`\epsilon`
*short. If the simplex with the corners* :math:`g_j` *holds the ball of radius*
:math:`r > \eta` *about 0, then there is a best answer, and for every*
:math:`\beta` *and mean function*

.. math::

    \ell \le \ell(\text{fit}) + \epsilon + \rho \max_j (g - g_j)' c_j + 2 \rho
    \eta .

*Every best* :math:`\beta` *is within* :math:`[\rho \max_j (g - g_j)' c_j + 2 \rho
\eta] / (r - \eta)` *of the fit's.*

*Proof.* Let :math:`g^*, g^*_j` be the exact slopes. The least plane at the
points is, at :math:`\hat\beta + x`,

.. math::

    \min_j \left[ P(\hat\beta + \rho c_j) + g_j^{*\prime} (x - \rho c_j) \right] \ge
    P(\hat\beta + x) .

As :math:`P(\hat\beta + \rho c_j) \le P(\hat\beta) + \rho g^{*\prime} c_j`, the
bracket is at most :math:`P(\hat\beta) + \rho (g^* - g^*_j)' c_j + g_j^{*\prime}
x`. The first two terms are at most :math:`P(\hat\beta) + H`, with :math:`H =
\rho \max_j (g - g_j)' c_j + 2 \rho \eta`. For the last: that the simplex holds
the ball says :math:`\min_j g_j' x \le -r |x|` for every :math:`x`, so
:math:`\min_j g_j^{*\prime} x \le -(r - \eta) |x| \le 0`. So :math:`P(\hat\beta +
x) \le P(\hat\beta) + H - (r - \eta) |x|`. This is the bound, with
:math:`P(\hat\beta) \le \ell(\text{fit}) + \epsilon`. It also shows that
:math:`P` is below :math:`P(\hat\beta)` outside a ball, in which a finite concave
function, which is continuous, has a highest value; with Theorem 18 there is a
best answer. A best :math:`\beta` has :math:`P \ge P(\hat\beta)`, so :math:`(r -
\eta) |x| \le H`. :math:`\blacksquare`

With the :math:`c_j` the corners of a regular simplex and :math:`P` close to a
parabola, :math:`g_j \approx g - \rho c_j` and :math:`r \approx \rho / D`: the
ceiling is about :math:`\rho^2` above the fit and the best coefficients within
about :math:`D \rho` standard errors of it. The code takes :math:`\rho = 5 \times
10^{-4}`, and works out :math:`r` and every slope; where the hypothesis fails it
proves nothing.

Several causes counted at the same inspections have a likelihood that is the sum
of the causes', with no parameter in common, so all of this holds for each and
the bounds add.

The arithmetic
--------------

*Assumed of the computer:* each addition, multiplication, division and logarithm
is right to a unit in the last place, and numpy adds :math:`m` numbers that lie
together in memory in pairs of sums, so that a sum of numbers of one sign is
right to a share of :math:`25 + \log_2 m` such units.

*Step resting on a computation.* The code adds numbers of one sign only in every
sum on which a condition rests (Theorem 14's condition, Theorem 19's :math:`a`),
and makes the :math:`y_i` smaller, or :math:`a` larger, by more than the error, so
that the condition holds of the numbers used. The ceilings are true for whatever
numbers those are. What is left is the rounding of the two totals that are
compared, whose bound is added to ``maximum_gap``. In Theorem 15 the rounding of
the :math:`\phi_k` is added to their size.

What is not proven
------------------

- **``Turnbull``, censored rows with windows closed on both sides**, where
  Theorem 12 leaves such rows. Theorem 9 is enough for a best answer; no condition
  that is also necessary is known, and by Theorem 13 none on the windows alone can
  be. There can be more than one peak (Theorem 16); the most is not known. The fit
  is ``"not proven"``. With few different windows ``model.maximum_check()`` can
  prove it, or find a better one (Theorems 29 to 31); with many, as where each
  unit has a window of its own, nothing is known.
- **Convergence of the other searches:** the EM-ICM of ``Turnbull`` without
  truncation; the accelerated EM of ``CompetingRisks``; the EM, iterative convex
  minorant and Newton steps of the panel counts; and the searches that finish a
  fit that stopped short. Theorem 4 does not cover them. Each keeps the likelihood
  from falling, which alone does not show that it reaches the top.
- **Theorem 17 where Theorem 9's condition fails** and there is a best answer all
  the same (gaps, or several blocks).
- **Panel counts with very many events**, where the error of the slopes is larger
  than what separates them and the hypothesis of Theorem 25 fails: from about
  :math:`10^6` events on.
