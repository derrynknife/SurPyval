:orphan:

Regression With a Free Baseline
===============================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

This page is about ``IntervalCoxPH``, ``CoxPH`` where it uses the full
likelihood (intervals, right truncation), and ``ProportionalOdds``. Their
baseline is a step function that the data choose. The Cox partial likelihood,
which has no baseline, is treated only in one point, the accuracy of its slopes
with exact ties (Theorem 10).

"Lemma 1" without more is that of the page *Proofs That a Fit Has a Solution*:
for a strictly log-concave density, the log of the chance of an interval is concave
in its two ends taken together, and halfway between two intervals it is the mean
of the two values only if the intervals are the same. It is used with the
density :math:`e^{w - e^w}`, whose log has the second derivative
:math:`-e^w < 0`.

What is proven
--------------

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Model and data
     - Existence
     - One peak
     - The fit in hand
   * - Hazards, one cause, no truncation
     - exact (Theorem 1)
     - yes; there can be a segment of best answers (Theorem 1)
     - Theorem 7
   * - Hazards, one cause, late entry, failures at known ages
     - exact (Theorem 2)
     - yes (Theorem 2)
     - Theorem 7
   * - Hazards, one cause, late entry and intervals, no entry inside a failure's
       interval
     - enough (Theorem 5)
     - yes (Theorem 3)
     - Theorem 7
   * - Hazards, one cause, an entry inside a failure's interval
     - enough (Theorem 5)
     - false
     - Theorem 9, one or two covariates
   * - Hazards, several causes, each failure in one step or in steps of its
       cause alone
     - enough (Theorem 5), of the steps of the fit
     - yes, of the steps of the fit (Theorem 3)
     - Theorem 7, where no failure of another cause may lie in the interval of a
       failure (Theorems 3a, 3b)
   * - Hazards, several causes that share an interval; right truncation
     - enough (Theorem 5)
     - not proven
     - not proven
   * - Odds, no entry after the first failure
     - exact (Theorem 4)
     - yes (Theorem 4)
     - Theorem 8
   * - Odds, late entry
     - enough (Theorem 6)
     - false
     - not proven

The two parts that every concave case shares
--------------------------------------------

Let :math:`x` be the parameters, :math:`D` a closed convex set given by finitely
many linear inequalities, and :math:`M` a matrix. Let

.. math::

    \ell(x) = F(M x), \qquad F(u) = \sum_c F_c(u) ,

where each :math:`F_c` depends on one or two coordinates of :math:`u`, is
concave, may be :math:`-\infty` at some :math:`u`, and is *closed*: the
:math:`u` with :math:`F(u) \ge t` are a closed set for every :math:`t`. Some
:math:`x` in :math:`D` has a finite :math:`\ell`. Call a direction :math:`w`
*open* if :math:`x + s w` stays in :math:`D` for every :math:`x` in :math:`D`
and :math:`s \ge 0`.

**Lemma A.** *Suppose that for every open* :math:`w` *with* :math:`M w \ne 0`
*there is a point of* :math:`D` *with a finite* :math:`\ell` *from which*
:math:`\ell` *goes to* :math:`-\infty` *along* :math:`w`. *Then* :math:`\ell`
*has a highest value on* :math:`D`. *If* :math:`F` *is strictly concave where it
is finite, then* :math:`M x` *is the same at every highest point, and there is
one highest point if* :math:`M w = 0` *only for* :math:`w = 0`.

*Proof.* The image :math:`M D` of a set given by finitely many linear
inequalities is one too (eliminate the variables one at a time), so it is
closed. By the same elimination the directions in which :math:`M D` goes on for
ever are the :math:`M w` with :math:`w` open. Let :math:`u_0 = M x_0` have a
finite :math:`F`, and :math:`K` be the points :math:`u` of :math:`M D` with
:math:`F(u) \ge F(u_0)`. :math:`K` is closed and convex.

If :math:`K` were unbounded, take :math:`u_k` in :math:`K` with
:math:`|u_k| \to \infty` and a limit :math:`q` of the directions from
:math:`u_0` to :math:`u_k`. The segments from :math:`u_0` to :math:`u_k` are in
:math:`K`, and :math:`K` is closed, so the half-line from :math:`u_0` along
:math:`q` is in :math:`K`. Then :math:`q = M w \ne 0` with :math:`w` open, and
:math:`F` is at least :math:`F(u_0)` along that half-line. A closed concave
function that does not fall below some number along one half-line does not go to
:math:`-\infty` along any parallel one that starts where it is finite. (Let it
start at :math:`u_1`. The points :math:`(1 - 1/s) u_1 + (1/s)(u_0 + s r q)` tend
to :math:`u_1 + r q` as :math:`s` grows, and :math:`F` there is at least the
mean, with these weights, of :math:`F(u_1)` and :math:`F(u_0)`, which tends to
:math:`F(u_1)`; as :math:`F` is closed, :math:`F(u_1 + r q) \ge F(u_1)`.) That is
against the hypothesis. So :math:`K` is closed and bounded, and a closed
function has a highest value on it.

If :math:`F` is strictly concave, two highest points with different :math:`M x`
would have a higher one halfway. :math:`\blacksquare`

**Lemma B.** *Let* :math:`\ell` *be concave on the closed convex set* :math:`D`,
*and finite and twice continuously differentiable near every point where it is
finite. Let the points as good as the start be a closed and bounded set*
:math:`K`. *Step from* :math:`x` *to the point* :math:`x^+` *of* :math:`D` *that
is nearest to* :math:`x + s \nabla \ell(x)`, *with* :math:`s` *halved from 1
until* :math:`\ell(x^+) \ge \ell(x) + |x^+ - x|^2 / (4 s)`. *Then*
:math:`\ell(x)` *tends to the highest value, and* :math:`x` *to the highest point
where there is only one.*

*Proof.* As :math:`x^+` is the nearest point of a convex set that holds
:math:`x`, :math:`\nabla \ell(x) \cdot (x^+ - x) \ge |x^+ - x|^2 / s`. Let
:math:`\ell` be finite within :math:`r` of :math:`K`, with a curvature of at most
:math:`L` there and slopes of at most :math:`G` on :math:`K`. For
:math:`s \le \min(1/L, r/G)` the step is no longer than :math:`r`, and
:math:`\ell(x^+) - \ell(x) \ge |x^+ - x|^2 (1/s - L/2) \ge |x^+ - x|^2 / (2 s)`.
So the halving stops at some :math:`s \ge s^* > 0`, one number for the whole
climb. The gains add up to a finite number, so :math:`|x^+ - x| \to 0`. At a
point :math:`x` where the climb gathers, some step length :math:`s \ge s^*` then
leaves :math:`x` where it is, which says that :math:`\nabla \ell(x) \cdot (y -
x) \le 0` for every :math:`y` in :math:`D`. By concavity :math:`\ell(y) \le
\ell(x)`. The values only rise, so they tend to :math:`\ell(x)`, the highest.
:math:`\blacksquare`

*What the package runs is not this climb.* It takes Newton steps in the
increments of the baseline, holding some at 0, or on the profile of the
coefficients. That these always arrive is **not proven**. Lemma B says that a
climb can get there from any start. For the search as it is run, the fit is
proven afterwards (Theorems 7 to 9).

Proportional hazards, one cause, no truncation
----------------------------------------------

Unit :math:`i` has the covariates :math:`z_i`, the count :math:`n_i > 0` and the
cumulative hazard :math:`\Lambda(t) e^{\beta' z_i}`. It is known to have failed
after :math:`l_i` and not after :math:`r_i`: for a running unit
:math:`r_i = \infty`, for one found failed :math:`l_i` is the start, where
:math:`\Lambda = 0`, and for a failure at a known age :math:`l_i` is just before
it. Rows that allow every age are left out. Its chance is

.. math::

    e^{-\Lambda(l_i) e^{\beta' z_i}} - e^{-\Lambda(r_i) e^{\beta' z_i}} .

**The steps.** Put all the ends in order of age, a left end at an age after the
right ends at it, with the start first and :math:`\infty` last. The chances fall
as :math:`\Lambda` rises at a left end, and rise as it does at a right end. Cut
the list wherever a left end is followed at once by a right end. Between two cuts
stand some right ends and then some left ends. Set :math:`\Lambda` at all of them
to one number between its value at the last of these right ends and that at the
first of the left ends: the right ends rise, the left ends fall, and the order is
kept. No row loses, at any :math:`\beta`. So only curves with one value
:math:`\Lambda_k` for each such block, :math:`k = 1, \ldots, m`, need be looked
at. Before the first cut there are only left ends, at the start's value 0, and
after the last only right ends, at :math:`\infty`. Block :math:`k` holds a right
end and a left end. So some row's chance is 0 if :math:`\Lambda_1 = 0` and some
row's is if :math:`\Lambda_m = \infty`, and all :math:`\Lambda_k` are above 0 and
finite wherever the likelihood is above 0. (With no block, every row is certain,
whatever the coefficients: nothing is estimated of them.)

Let :math:`\theta_k = \log \Lambda_k`. The parameters are
:math:`x = (\beta, \theta)` with :math:`\theta_1 \le \cdots \le \theta_m`. Write
:math:`a_i` and :math:`b_i` for the blocks of the two ends of row :math:`i`, where
they are not the start or :math:`\infty`, and

.. math::

    p_i = \theta_{a_i} + \beta' z_i , \qquad q_i = \theta_{b_i} + \beta' z_i .

A variable :math:`W` with the density :math:`e^{w - e^w}` has :math:`P(W > w) =
e^{-e^w}`. So the chance of row :math:`i` is :math:`P(p_i < W \le q_i)`, with
:math:`p_i = -\infty` for a unit found failed and :math:`q_i = \infty` for one
still running, and

.. math::

    \ell = \sum_i n_i \log P(p_i < W \le q_i) .

**Definition.** For a direction :math:`d` of the coefficients let
:math:`v_i = d' z_i`. It *separates* if there are numbers
:math:`g_1 \le \cdots \le g_m` with :math:`g_{a_i} + v_i \le 0` and
:math:`g_{b_i} + v_i \ge 0` for every row, at the ends that it has. It does so
*strictly* if these can be chosen with one of the inequalities strict.

**Lemma C.** :math:`d` *separates exactly if* :math:`v_i \ge v_j` *whenever unit*
:math:`i` *is known to have failed by an age at which unit* :math:`j` *is known
to have been running*, that is, whenever :math:`b_i \le a_j`.

*Proof.* If it separates, :math:`-v_i \le g_{b_i} \le g_{a_j} \le -v_j`. If the
comparisons hold, let :math:`g_k` be the largest :math:`-v_i` over the rows with
:math:`b_i \le k`; there is such a row for every :math:`k`. It rises with
:math:`k`, is at least :math:`-v_i` at :math:`b_i`, and at :math:`a_j` it is some
:math:`-v_i` with :math:`b_i \le a_j`, which is at most :math:`-v_j`.
:math:`\blacksquare`

A direction :math:`d` is *level* if there are numbers :math:`g_k`, in any order,
with :math:`g_{a_i} + v_i = 0` and :math:`g_{b_i} + v_i = 0` for every row, at the
ends that it has.

**Theorem 1.** *The likelihood has a highest point if and only if no direction
separates strictly. Every highest point gives every row the same chance, and
there is only one if no direction but* :math:`d = 0` *is level. There is no lower
peak in any case: a point from which* :math:`\ell` *rises in no direction within
the order of the* :math:`\theta_k` *is a highest one. The climb of Lemma B
converges where there is one highest point.*

*Proof that there is none if* :math:`d` *separates strictly.* From any point with
a finite :math:`\ell` go to :math:`(\beta + s d, \theta + s g)`, :math:`s > 0`. The
order of the :math:`\theta_k` is kept, no :math:`p_i` rises, no :math:`q_i`
falls, and one of them moves. The density is above 0 everywhere, so that row's
chance grows and none falls.

*Proof that there is one otherwise.* :math:`\ell = F(M x)` with :math:`M x` the
list of all :math:`p_i, q_i`. By Lemma 1 :math:`F` is strictly concave where it
is finite. It is closed, as a chance goes to 0 where :math:`q_i - p_i` does.
Finite points exist: :math:`\beta = 0` and any rising :math:`\theta`. An open
direction is a :math:`(d, g)` with :math:`g` not falling. If some :math:`g_{a_i} +
v_i > 0`, then :math:`p_i \to \infty` along it and the chance of row :math:`i`
goes to 0; if some :math:`g_{b_i} + v_i < 0`, then :math:`q_i \to -\infty`, and
it does too. No row's log-likelihood is above 0, so :math:`\ell \to -\infty`. If
neither happens :math:`d` separates, and not strictly, so all these numbers are
0: :math:`M (d, g) = 0`. That is the hypothesis of Lemma A.

*One point.* By Lemma A two highest points have the same :math:`M x`, and so the
same chance for every row. Their difference is a :math:`(d, g)` with
:math:`M (d, g) = 0`: :math:`d` is level. As every block has a right end,
:math:`d` gives every :math:`g_k`, so :math:`d \ne 0` if the points differ.

*No lower peak* is concavity, on a convex set. :math:`\blacksquare`

*There can be a whole segment of highest points.* Let three units with
:math:`z = 0` have failed by 1, in (1, 3], and be running at 3, and two with
:math:`z = 1` have failed by 2 and be running at 2. The first three are fitted
best by :math:`\Lambda_1 = \log 1.5` and :math:`\Lambda_3 = \log 3`, and the other
two by :math:`\Lambda_2 e^\beta = \log 2`. Every :math:`\Lambda_2` between
:math:`\Lambda_1` and :math:`\Lambda_3` allows that, so every :math:`\beta` from
-0.460 to 0.536 is as good. (Neither sign of :math:`d` separates: the failure by 1
is compared with the unit running at 2, and the failure by 2 with the one running
at 3.) No proof is claimed of such a fit by Theorem 7, whose planes do not span
the space.

**Corollary.** *Let a covariate have the same value in every two units that are
compared, one known to have failed by an age at which the other is known to be
running. Then its coefficient drops out: with any value of it the best
log-likelihood over the rest is the same.*

*Proof.* By Lemma C its direction :math:`d` and :math:`-d` both separate, with
some :math:`g` and :math:`g^-`. From any point the step along
:math:`(d, g)` lowers no row's chance, at any length, and so does the step along
:math:`(-d, g^-)`. So the best log-likelihood at one value of the coefficient is
at least that at any other, both ways round. :math:`\blacksquare`

The same holds with late entry, several causes and right truncation where a
covariate has, for each step, one value :math:`z^{(j)}` in all the units whose
chance depends on the hazard in that step. Adding :math:`s` to its coefficient,
for every cause, and multiplying the hazards in step :math:`j` by
:math:`e^{-s z^{(j)}}` changes no unit's hazard anywhere. The fit reports such a
coefficient as aliased, ``nan``.

In words: a maximum is missing exactly when some covariate, or some combination
of them, is at least as high in each unit known to have failed by an age as in
each unit known to be running then, and not all of these comparisons can be held
level by the curve. A group in which nothing failed is the common case.

*What the fit refuses.* It refuses where a separating direction is proven in
exact arithmetic (``_baseline_runoff.curve_rows``, ``cox_separation``), and says
"no finite maximum" where that is strict and "no single best fit" where it could
not show that. With one covariate both signs are looked at, each exactly, so in
the second case no direction separates strictly and by Theorem 1 a best answer
exists. With more covariates another direction may, and nothing is said.

Proportional hazards, late entry, failures at known ages
---------------------------------------------------------

Unit :math:`i` entered at :math:`t_i`, and its chance is given that it had not
failed by then. Failures are at known ages, and the other units are running. Let
:math:`d_j \ge 0` be the rise of :math:`\Lambda` at the :math:`j`-th failure age.
A rise anywhere else lowers the chance of every unit that runs through it and
raises none, so there is none. A unit *ran through* age :math:`j` if it had
entered before it and was still running at it, or failed later. An infinite
:math:`d_j` is allowed only where no unit enters after age :math:`j`, as no unit
is left to enter. The log-likelihood is the sum, over the failure ages, of

.. math::

    - d_j \sum_{\text{ran through } j} n_i e^{\beta' z_i}
    + \sum_{\text{failed at } j} n_i \log \left( 1 - e^{- d_j e^{\beta' z_i}}
    \right) .

**Theorem 2.** *(a) If no unit ran through some failure age and a unit entered
after it, there is no highest point. (b) Otherwise leave out the failure ages
that no unit ran through. There is a highest point if and only if no direction*
:math:`d` *has, at each of the remaining failure ages, every failure's* :math:`v`
*at least that of every unit that ran through it, with one of these comparisons
strict. (c) There is no lower peak.*

*Proof.* (a) A larger :math:`d_j` raises the chance of the failures at :math:`j`
and lowers none, and it may not be infinite. (b) With no unit through it and none
after it, an age has its best rise at :math:`\infty`, whatever
:math:`\beta`: its part is then 0, the most it can be. For the others let
:math:`\eta_j = \log d_j` and :math:`s_{ij} = \eta_j + \beta' z_i`. The parts are
:math:`-e^s` and :math:`\log(1 - e^{-e^s})`, the logs of the chances that
:math:`W > s` and that :math:`W \le s`. Both are strictly concave (Lemma 1), and
go to :math:`-\infty` as :math:`s \to \infty` and as :math:`s \to -\infty`. A rise
of 0 at a failure age gives the chance 0. The parameters :math:`(\beta, \eta)` are
free, so :math:`D` is the whole space. Along :math:`(d, h)` nothing goes to
:math:`-\infty` exactly if at each age :math:`h_j + v_i \le 0` for the units that
ran through and :math:`h_j + v_i \ge 0` for the failures. Such an :math:`h_j`
exists exactly if every failure's :math:`v` there is at least that of every unit
that ran through. If one comparison is strict, one of the :math:`s_{ij}` moves,
its part rises and none falls: no point is the highest. If none is, all
:math:`s_{ij}` stay, so :math:`M (d, h) = 0`, and Lemma A gives a highest point.
(c) The whole is concave. :math:`\blacksquare`

Here every :math:`(d, h)` with :math:`M (d, h) = 0` has level comparisons, so
there is one highest point exactly if no direction :math:`d \ne 0` is level at
every remaining age. Lemma B applies then.

Data as in (a) are refused by the check of the Turnbull estimate, exactly
(Theorem 5a).

Proportional hazards, the general concave case
----------------------------------------------

There are causes :math:`c = 1, \ldots, C`, each with a hazard
:math:`u_{cj} = d_{cj} e^{\beta_c' z}` in step :math:`j`, late entry, and no right
truncation. In a step the causes share the failures as their hazards, so a unit
that reaches step :math:`j` fails there of cause :math:`c` with the chance
:math:`(u_{cj} / \lambda_j)(1 - e^{-\lambda_j})`, :math:`\lambda_j = \sum_c
u_{cj}`. The last step's hazard may be infinite, and the causes then have shares
of it.

Cut each cause's steps into *runs*, with a cut at each step at which a unit
entered. Let :math:`\theta_{cj}` be the log of cause :math:`c`'s hazard gathered
from the start of step :math:`j`'s run to the end of step :math:`j`, and
:math:`s_{cj} = \theta_{cj} + \beta_c' z_i`.

**Theorem 3.** *Suppose that every failure is of one of these kinds:*

  - *(i) of a known cause, or of the only cause there can be, in steps of one run
    in which no other cause may strike;*
  - *(ii) of a known cause* :math:`c`, *where of the steps in its interval cause*
    :math:`c` *may strike only in one, at which a run of every cause that may strike
    in it starts;*
  - *(iii) as (ii), in a step with an infinite hazard.*

*Then the log-likelihood is concave in* :math:`(\beta, \theta)`, *so it has no
lower peak.*

*Proof.* From its entry on a unit met whole runs, and the first steps of one that
it left early, of each cause. Its chance to run through them is the product of
:math:`e^{-e^s}` over these, one :math:`s` for each: the log is a sum of
:math:`-e^s`, concave.

(i) The chance is that of reaching the interval, and then of :math:`p < W \le
q`, with :math:`p` and :math:`q` the :math:`s` before the first and after the last
step of the interval, in one run, divided by the chance :math:`e^{-e^p}` to run
through what comes before in that run. That factor cancels with the one for the
first steps of the run. What is left is the log of the chance of an interval
(Lemma 1) and terms :math:`-e^s` of whole runs.

(ii) The log-chance in the step is :math:`s_c + G(y)`, with :math:`y = \log \sum_c
e^{s_c}` and :math:`G(y) = \log(1 - e^{-e^y}) - y`. :math:`G` is concave, by
Lemma 1 and as :math:`y` is linear. It falls: :math:`G' = \lambda / (e^\lambda -
1) - 1 < 0` with :math:`\lambda = e^y`. And :math:`y` is convex in the
:math:`s_c` (the log of a sum of exponentials). A concave function that falls, of
a convex one, is concave.

(iii) The log of the share is :math:`s_c - \log \sum_c e^{s_c}`, linear less
convex.

All :math:`s` are linear in :math:`(\beta, \theta)`. The order of the
:math:`\theta` within a run is a convex condition.

*No lower peak* follows from concavity where all :math:`\theta` are finite. A
peak can also have the first increments of a run at 0, where :math:`\theta =
-\infty` is no point of the space. Let :math:`x^*` be such a peak, with the
finite parameters :math:`y^*` and increments :math:`w = 0` held inside runs, and
take any :math:`x = (y, w)` with all its :math:`\theta` finite. Let :math:`x_K` be
:math:`x^*` with :math:`-K` for the infinite ones. By concavity

.. math::

    \ell(x) \le \ell(x_K) + g(x_K) \cdot (y - y^*) + h(x_K) \cdot w
    + \sum_k \Lambda_k \frac{\partial \ell}{\partial \Lambda_k} (\theta_k + K) ,
    \qquad \Lambda_k = e^{-K} .

As :math:`K \to \infty` the last sum goes to 0, as :math:`K e^{-K}` does (the
derivatives are bounded near :math:`x^*`, where no failure lies in those steps
alone), and :math:`\ell(x_K) \to \ell(x^*)`. At a peak the first-order part
:math:`g \cdot (y - y^*) + h \cdot w` is at most 0. So :math:`\ell(x) \le
\ell(x^*)`. Points with infinite :math:`\theta` are limits of such :math:`x`.
:math:`\blacksquare`

**What the steps leave out.** Theorem 3, and all that follows on several causes,
is over baselines that rise at the steps that the fit gives each cause, with the
causes in fixed proportion inside a step: without
truncation, the ends of the innermost intervals of that cause's failures and the
running units. For one cause no other baseline does better (Theorem 1, first
part). For several causes one can: a failure of cause 2 inside an interval of
cause 1 gains if cause 1 rises after it, and the failures of cause 1 gain if it
rises before.

**Theorem 3a.** *Let no failure of another cause, or of an unknown one, possibly
lie in the interval of any failure whose age is not known. Then without
truncation no baselines have a higher likelihood than the best that rise at the
steps of the fit.*

*Proof.* A failure of cause :math:`c` at a known age gains from a rise of
:math:`\Lambda_c` at that age, and one of unknown cause at a known age from a rise of
any of them there. All other rises of :math:`\Lambda_c` that help some
row are inside the interval of a failure of cause :math:`c`, and the rest can be
left out. Take a stretch of ages covered by such intervals that overlap. No
failure of another cause may lie in it, so the other baselines need not rise
there. A failure of another cause lies before the stretch, and then its chance
does not depend on :math:`\Lambda_c` in it, or after the stretch, and then its
chance depends on the whole rise of :math:`\Lambda_c` over it alone. The other rows are those of cause :math:`c` and
the running units: within the stretch their chances rise with
:math:`\Lambda_c` at right ends and fall with it at left ends, as for one cause. So
the block argument before Theorem 1 holds within the stretch, with the total rise
over it kept, and gives a curve with rises at the innermost intervals of these
rows alone. :math:`\blacksquare`

**Theorem 3b.** *The same holds with late entry, where the fit keeps for each cause
every step that an interval of one of its failures covers.*

*Proof.* A row's chance, given its entry, depends only on the hazards after its
entry. A rise of :math:`\Lambda_c` outside the intervals of the failures of cause
:math:`c`, and away from the known ages of failures that are or may be of it, only
lowers such chances: take all of these away. Cut what is left at every entry, and at
every end of a row. The fit has one step for each piece. By the condition no two
causes have a piece of positive length in common, and no row enters, begins or ends
inside a piece. So every row's chance depends on the rises of :math:`\Lambda_c`
inside a piece by their total alone. Put that total at the fit's step in the piece:
no chance changes. :math:`\blacksquare`

Only fits of several causes that meet this condition are said to be proven.

*Where the kinds fail nothing is claimed*: a cut inside a failure's interval, or
two causes in the steps of one interval. With a cut inside, the hazard of the
interval is a sum of two gathered hazards, and :math:`\log(1 - e^{-e^y})`, which
rises, of a convex :math:`y` need not be concave.

Whether the condition of Theorem 1 is exact here too is **not proven**. Enough
data for a highest point are in Theorem 5.

Proportional odds
-----------------

``ProportionalOdds`` maximises the likelihood of Murphy, Rossini and van der
Vaart, with failures at the ages :math:`t_1 < \cdots < t_m` and units still
running. :math:`G_k` are the baseline odds of having failed after :math:`t_k`, and
:math:`g_k = G_k - G_{k-1}` with :math:`G_0 = 0`. Let :math:`\theta_k = \log G_k`,
:math:`\eta_i` be linear in the coefficients, and :math:`s_i = \theta_{k(i)} +
\eta_i` for a unit last seen at step :math:`k(i)`. A failure adds
:math:`\log(g_{k(i)} e^{\eta_i}) - 2 \log(1 + e^{s_i})` and a running unit
:math:`-\log(1 + e^{s_i})`, times :math:`n_i`. Units last seen before :math:`t_1`
add nothing and are left out, as are coefficients that move every :math:`\eta_i`
by one number, which the baseline takes up. With :math:`D_k` failures at step
:math:`k`, and :math:`w_k = \theta_k - \theta_{k-1}`,

.. math::

    \ell = \sum_{\text{failed}} n_i \left[ s_i - 2 \log(1 + e^{s_i}) \right]
    - \sum_{\text{running}} n_i \log(1 + e^{s_i})
    + \sum_{k \ge 2} D_k \log \left( 1 - e^{-w_k} \right) .

**Theorem 4.** *With no entry after the first failure, there is a highest point
if and only if no direction* :math:`d \ne 0` *of the* :math:`\eta` *has*
:math:`v_i \ge v_j` *for every failure* :math:`i` *and every unit* :math:`j` *last
seen at its age or later, failing or not. It is then the only one, no other point
has a slope of zero, and a climb converges to it from any start.*

*Proof.* The three functions :math:`s - 2 \log(1 + e^s)`, :math:`-\log(1 + e^s)`
and :math:`\log(1 - e^{-w})` have second derivatives below 0. :math:`\ell = F(M
x)` with :math:`M x` the list of all :math:`s_i` and :math:`w_k`; :math:`F` is
strictly concave, and closed, as it goes to :math:`-\infty` where a :math:`w_k`
goes to 0. Let :math:`D` be :math:`w_k \ge 0` for all :math:`k`.

Along an open :math:`(d, g)`, :math:`g` not falling, the first function goes to
:math:`-\infty` if :math:`g_{k(i)} + v_i \ne 0`, the second if :math:`g_{k(i)} +
v_i > 0`, and the third never does. So :math:`\ell` does not go to
:math:`-\infty` exactly if

.. math::

    g_{k(i)} + v_i = 0 \text{ in every failure}, \qquad
    g_{k(i)} + v_i \le 0 \text{ in every running unit} .

Such a :math:`g` exists exactly if :math:`v_i \ge v_j` in the comparisons named:
each age has a failure, so :math:`g_k` is :math:`-v` of the failures at it, which
have to agree (they are compared both ways), and :math:`g` does not fall exactly
if later failures are not higher.

If there is such a :math:`d \ne 0`: along it no part falls. If all :math:`g_k`
were the same number and every running unit had :math:`g + v = 0`, then :math:`d`
would move every :math:`\eta_i` by one number, which is left out. So some
:math:`w_k` grows or some running unit's :math:`s` falls, and :math:`\ell` rises
from every point: none is the highest.

If there is none, Lemma A gives a highest point. :math:`M (d, g) = 0` makes all
:math:`g_k` equal and :math:`v` one number, so :math:`d = 0` and then
:math:`g = 0`: there is one point. At it every :math:`w_k > 0`. So the points as
good as the start are a closed and bounded set inside :math:`w_k > 0`, where
:math:`\ell` is smooth, and a slope of zero is the highest point by concavity.
Lemma B gives the climb. :math:`\blacksquare`

Existence without concavity: enough
-----------------------------------

Now anything may be mixed: intervals, late entry, several causes, right
truncation (a unit known only because it failed by :math:`\tau_i`, whose chance is
divided by that of failing between its entry and :math:`\tau_i`).

Every row's chance is at most 1. So on a sequence of parameters along which
:math:`\ell` stays above some number, every row's chance stays above some
:math:`\epsilon > 0`.

**Theorem 5.** *Suppose that*

1. *no step that a failure may lie in, and that no unit ran through, is followed
   by an entry;*
2. *for each cause* :math:`c`, :math:`d = 0` *is the only direction with*
   :math:`d'(z_i - z_j) \ge 0` *for every failure* :math:`i` *of cause* :math:`c`
   *without right truncation and every unit* :math:`j` *that ran, after its entry,
   through every step in which* :math:`i` *may have failed of* :math:`c`; *and*
3. *the interval from entry to* :math:`\tau_i` *of each right-truncated unit
   holds the whole interval of some failure without right truncation.*

*Then there is a highest point. With one covariate, 2 can be replaced by: some
failure of cause* :math:`c` *without right truncation has, at each step in which
it may lie, a unit that ran through it with a strictly higher* :math:`z`; *and
some such failure has at each step one with a strictly lower* :math:`z`.

*Proof.* A step in which no failure may lie and that no unit ran through has a
hazard that enters the chances of windows alone, by which the rows are divided. At
0 it makes each of those smallest. So let it be 0 from the outset. Take a sequence
along which :math:`\ell` tends to its least upper bound, which is finite.

*Hazards that were run through are bounded.* A unit that ran through step
:math:`j` has a chance of at most :math:`e^{-u_{cj}}`, and with right truncation of
at most :math:`e^{-u_{cj}} / (1 - e^{-u_{cj}})`, as its window holds step
:math:`j`. So :math:`u_{cj} \le U` for one number :math:`U`.

*A failure has a hazard that is not small.* The chance of a failure of cause
:math:`c`, without right truncation, is at most the sum of its :math:`u_{cj}` over
its steps. So one of them is at least some :math:`\epsilon' > 0`.

*The coefficients are bounded.* In that step :math:`j`, a unit :math:`j'` that ran
through it has :math:`e^{\beta_c'(z_i - z_{j'})} = u_{cj}(i) / u_{cj}(j') \ge
\epsilon' / U`. So :math:`\beta_c'(z_i - z_{j'}) \ge -R` for every pair in 2, with
one number :math:`R`. If :math:`|\beta_c|` were unbounded, a limit :math:`d` of
:math:`\beta_c / |\beta_c|` would have :math:`d'(z_i - z_{j'}) \ge 0` for all of
them, against 2. With one covariate and :math:`\beta_c \to +\infty`, the failure
named has :math:`u_{cj}(i) = u_{cj}(j') e^{-\beta_c (z_{j'} - z_i)} \le U
e^{-\beta_c \delta}` at every step, with :math:`\delta > 0` the least difference:
all go to 0, which cannot be.

*The rest is a compact set.* Go to a part of the sequence on which
:math:`\beta_c` converges, each step's total hazard converges in
:math:`[0, \infty]`, and the causes' shares of it converge. A total is infinite
only in steps that no unit ran through, and by 1 no unit enters after those. The
chance to run through steps and that to fail in a step, :math:`(u_c / \lambda)(1
- e^{-\lambda})`, are continuous in these. So is a row's chance divided by that
of its window, if the latter does not go to 0. By 3 it does not: the window holds
all the steps of some failure without right truncation, so the hazards in them,
for that failure, add up to at least :math:`\epsilon'`. For the truncated unit
they are those times a ratio that is bounded, as the coefficients are. A unit
that is running at its entry then fails in its window with a chance of at least 1
less :math:`e` to minus that sum. So :math:`\ell` at the limit is the least upper
bound. :math:`\blacksquare`

*In the code*, 2 is shown by weights: for each coordinate and sign, numbers
:math:`\mu \ge 0` with :math:`|\sum \mu (z_i - z_j) \mp e_k|_1 \le 1/2` in units of
each covariate's largest difference. Then a :math:`d` with all :math:`d'(z_i -
z_j) \ge 0` has :math:`\pm d_k \ge -|d|_\infty / 2` for all :math:`k`, so
:math:`|d|_\infty \le |d|_\infty / 2` and :math:`d = 0`. Condition 1 is secured
by the check of the Turnbull estimate, which every such fit passes first:

**Theorem 5a.** *If* ``npmle_existence`` *answers "exists", condition 1 holds. With
late entry and failures at known ages it answers "does not exist" exactly on the
data of Theorem 2 (a).*

*Proof.* That check calls a set :math:`A` of steps *closed* if every unit whose
window (the steps from its entry to its truncation) meets :math:`A` has a support
(the steps it may have failed in, or after its last age all of them) that meets
:math:`A`. It answers "exists" only if in each group of overlapping windows every
closed set that is not empty meets every window, and there is one group.

Suppose that no unit ran through step :math:`k`, and some unit entered after it.
Let :math:`A` be the steps up to :math:`k`. A unit whose window meets :math:`A`
had entered by :math:`k`. It did not run through :math:`k`, so its support starts
at :math:`k` or before, and not before its entry: it meets :math:`A`. So :math:`A`
is closed, and it misses the window of the unit that entered later. If that unit is
in the same group, the condition fails, and if not, there are two groups. Either
way the answer is not "exists".

Now let the failures be at known ages, with late entry alone. The check then
answers "does not exist" exactly if some step :math:`k` before the last entry, with
every unit that had entered by it having its support start by it (no unit ran
through it), is in a support that ends before the last start of a support. In
(a), :math:`k` is a failure age that no unit ran through and a unit entered after.
The support of that failure is :math:`k` alone, and the support of the later unit
starts after :math:`k`. So the answer is "does not exist". The other way round, the
support of a running unit reaches the last step, so the support that ends too early
is that of a failure: it is :math:`k` alone, a failure age that no unit ran
through, before an entry. That is (a). :math:`\blacksquare`

*What is left open.* Data that fail 2 and in which no separation is proven. Their
answer is "not known".

**Theorem 6.** *For proportional odds with late entry there is a highest point if*
:math:`d = 0` *is the only direction with* :math:`d'(z_i - z_j) \ge 0`, *in terms
of* :math:`v` *as in Theorem 4, for every failure* :math:`i` *and every unit*
:math:`j` *that had entered before the first failure and was seen at the age of*
:math:`i` *or later.*

*Proof.* A failure at step :math:`k`, entered after :math:`r < k` steps, has the
part :math:`g_k e (1 + G_r e) / (1 + G_k e)^2`, with :math:`e = e^{\eta_i}`. It is
at most :math:`g_k e / (1 + G_k e) \le G_k e / (1 + G_k e)`, which is at most 1. A
running unit's part, :math:`(1 + G_r e) / (1 + G_k e)`, is at most 1. So along a
sequence with :math:`\ell` bounded below every part is at least some
:math:`\epsilon > 0`. For a failure that gives :math:`G_k e \ge \epsilon`. For a
unit that entered before :math:`t_1` it gives :math:`1 / (1 + G_k e) \ge
\epsilon`, so :math:`G_k e \le 1 / \epsilon`. The first at :math:`k`, the second
at some :math:`k' \ge k`, and :math:`G_k \le G_{k'}`, bound :math:`\eta_i -
\eta_j` below, and the coefficients as in Theorem 5.

*The baseline.* :math:`e` is now between two numbers above 0. A failure at step
:math:`k` has :math:`g_k e \ge \epsilon`, so :math:`g_k` is bounded below. If
:math:`G_{k-1}` is bounded, so is :math:`G_k`: with :math:`G_r \le G_{k-1}`, the
part is at most :math:`(1 + G_{k-1} e) / (1 + G_k e)`, which goes to 0 as
:math:`G_k \to \infty`. With :math:`G_0 = 0`, all are bounded. So the sequence
stays in a closed and bounded set on which :math:`\ell` is continuous.
:math:`\blacksquare`

Two peaks
---------

**Proportional odds with late entry, by hand.** One unit with :math:`z = 0` fails
at age 1, watched from the start. Four fail at age 2, having entered in between:
two with :math:`z = 1` and two with :math:`z = 2`. Let :math:`\eta = \gamma z`,
:math:`G = G_1` and :math:`g = g_2`. The parts are

.. math::

    \frac{G}{(1 + G)^2} \le \frac14 , \qquad
    \frac{A B}{(A + B)^2} \le \frac14 \quad \text{with} \quad
    A = 1 + G e^{\gamma z} , \; B = g e^{\gamma z} .

So :math:`\ell \le -5 \log 4`, with equality only if :math:`G = 1` and
:math:`A = B`, that is :math:`g = 1 + e^{-\gamma z}`, for :math:`z = 1` and for
:math:`z = 2`. At :math:`\gamma = 0` that is so with :math:`g = 2`. For
:math:`\gamma \ne 0` it cannot be. For each :math:`\gamma` a best baseline exists
(the last part of the proof of Theorem 6), so the profile
:math:`P(\gamma) = \max_{G, g} \ell` is below :math:`-5 \log 4` for every
:math:`\gamma \ne 0`. But with :math:`G = g = 1`, :math:`B / A = 1 / (1 +
e^{-\gamma z}) \to 1` as :math:`\gamma \to \infty`, so :math:`P(\gamma) \to -5
\log 4`. The profile is highest at 0, falls, and rises to the same height again.
It has a lowest point in between, at some :math:`\gamma_1 > 0`. A climb of the
profile that starts beyond it, and whose steps are short enough not to pass over
it, never gets to 0.

**Hazards, one cause, an entry inside a failure's interval.** Seven units, with
their ages, covariate and entry:

.. list-table::
   :header-rows: 1

   * - Known
     - :math:`z`
     - Entered
   * - running at 5
     - -1.03
     - 4
   * - running at 4
     - 1.40
     - start
   * - failed in (5, 7]
     - 0.36
     - 4
   * - failed in (1, 4]
     - 1.76
     - 0
   * - running at 6
     - 0.31
     - 5
   * - failed in (3, 5]
     - 0.32
     - start
   * - running at 4
     - 0.21
     - start

*This one rests on a computation.* At a coefficient of 0.42 the profile is at
least -2.70479, at 0.5 at most -2.70712, and at 10.56 at least -1.80303. The two
lower bounds are values of the likelihood at one baseline each, and the upper one
is the dual bound of Theorem 9 at a single coefficient, all in floating point,
where rounding is about :math:`10^{-14}`. So the profile falls between two higher
places.

The fit in hand
---------------

**Theorem 7.** (Tangent planes, with increments held at 0.) *Let* :math:`\ell` *be
concave on a convex set, in parameters* :math:`(y, w)` *with* :math:`w \ge 0`.
*Let points* :math:`(y_j, 0)`, :math:`j = 0, \ldots, n`, *have values*
:math:`\ell_j` *and slopes* :math:`(g_j, h_j)`, *and let* :math:`c_j > 0` *add up
to 1 with* :math:`\sum c_j g_j = 0` *and* :math:`\sum c_j h_j \le 0`. *Then for
every* :math:`y` *and every* :math:`w \ge 0`

.. math::

    \ell(y, w) \le \sum_j c_j \left( \ell_j - g_j \cdot y_j \right) .

*If the* :math:`g_j` *span the space of* :math:`y`, *there are* :math:`n + 1` *of
them for* :math:`n` *parameters, and every part of* :math:`\sum c_j h_j` *is below
0, the points as good as a given one are a bounded set.*

*Proof.* :math:`\ell(y, w) \le \ell_j + g_j \cdot (y - y_j) + h_j \cdot w` for
each :math:`j`. Take the mean with the weights :math:`c_j`: the terms in
:math:`y` cancel, and that in :math:`w` is at most 0. For the second part, where
:math:`\ell \ge t` every plane is at least :math:`t`. The mean of the planes is a
number less a positive multiple of each part of :math:`w`, so :math:`w` is
bounded. Then each :math:`g_j \cdot y` is bounded below, and as :math:`\sum c_j
g_j = 0` with :math:`c_j > 0` also above; the :math:`g_j` span the space, so
:math:`y` is bounded. :math:`\blacksquare`

*How it is used.* :math:`y` are the coefficients and one :math:`\theta` for each
stretch of equal ones, and :math:`w` the rises inside a stretch, which the fit has
at 0. The other conditions of order are dropped. This only adds points, on which
the parts are still concave, or the chance is 0. The points are the corners of a
small regular simplex about the fit. :math:`\ell_j` itself is bounded by the plane
at the fit, so no two log-likelihoods are subtracted.

*A run's first increments at 0* have :math:`\theta = -\infty`, and are left out of
:math:`y` and :math:`w`. This loses nothing. Take any point :math:`x` with those
:math:`\theta` finite, and :math:`x_K` the point :math:`(y_j, 0)` with
:math:`-K` in their place. Then

.. math::

    \ell(x) \le \ell(x_K) + g(x_K) \cdot (y - y_j) + h(x_K) \cdot w
    + \sum_k \Lambda_k \frac{\partial \ell}{\partial \Lambda_k} (\theta_k + K) ,
    \qquad \Lambda_k = e^{-K} .

At the point the :math:`\Lambda_k` are 0 and :math:`\ell` is finite, so no failure
lies in those steps alone, and the derivatives in :math:`\Lambda_k` are bounded
near it. As :math:`K \to \infty` the last sum goes to 0, as :math:`K e^{-K}` does.
What is left is the plane in :math:`(y, w)`.

*Steps that no unit ran through.* For one cause, an infinite hazard there is the
best at any coefficients, and each failure that may lie in it is then certain once
it is reached. *Steps that never help.* For one cause, let step :math:`i` be in
the interval of every failure that step :math:`j` is in, and be run through by no
unit that did not run through :math:`j`. Then moving the hazard of :math:`j` to
:math:`i` leaves the hazard of every such interval at least as it was, and lowers
that which any unit ran through, or leaves it. So neither lowers the likelihood.
*An increment* below :math:`10^{-9}` of its run's hazard is taken as 0.
The fit is compared with the changed point by the log-likelihoods of the two, and
the difference is added to the ceiling. For several causes only the first is used,
where the failures that may lie in the step can lie in no other of their cause.

*Rounding.* The slopes are computed in floating point. The code asks that they
differ from one another as the second derivative says, to within
:math:`0.5 / n`, before it uses them, and that a held rise's slope be below 0 by
more than 64 places of its terms. **That these tests bound every error of
rounding is not proven.** In exact arithmetic the theorem is complete.

**Theorem 8.** (Proportional odds, from one point.) *In the setting of Theorem 4,
let* :math:`H` *be minus the second derivative at the fit, positive definite. Let*
:math:`\lambda` *be the length of the Newton step,* :math:`\lambda^2 = g'
H^{-1} g` *for the slope* :math:`g`; :math:`R` *the largest* :math:`|s_i'|` *or*
:math:`|w_k'|` *over the directions of length 1 in* :math:`H`; :math:`C = 2 /
\sqrt{\min_k D_k}`; *and* :math:`t_0 = 0.2 / \max(R, C)`. *If* :math:`\lambda <
0.67 \, t_0`, *then no parameter values have a log-likelihood more than*
:math:`\lambda^2 / 1.34` *above the fit's.*

*Proof.* Go from the fit along a direction of length 1, and let :math:`y(t)` be
minus the second derivative of :math:`\ell` at the distance :math:`t`:
:math:`y(0) = 1`. All :math:`s_i` and :math:`w_k` are linear in :math:`t`, with
slopes of at most :math:`R` in size. For :math:`f(s) = \log(1 + e^s)`,
:math:`f''' = f'' (1 - 2 f')` and :math:`0 < f' < 1`, so :math:`|f'''| \le f''`.
For :math:`q(w) = -\log(1 - e^{-w})`,

.. math::

    q'' = \frac{1}{4 \sinh^2(w / 2)} , \qquad
    |q'''| = q'' \coth(w / 2) \le q'' \left( 1 + 2 \sqrt{q''} \right) ,

as :math:`\coth x \le 1 + 1 / \sinh x`. The part of :math:`y` from step :math:`k`
is :math:`y_k = D_k q'' w_k'^2`, and its derivative is at most :math:`R y_k + 2
y_k^{3/2} / \sqrt{D_k}` in size. The sum of the :math:`y_k^{3/2}` is at most
:math:`y^{3/2}`. So :math:`y' \ge -(R y + C y^{3/2})`, up to the edge of the
parameter space if the line meets it (beyond, :math:`\ell` is
:math:`-\infty`). For :math:`x = y^{-1/2}` this is :math:`x' \le (R x + C) / 2`
with :math:`x(0) = 1`, hence

.. math::

    x(t) \le e^{R t / 2} + C \, \frac{e^{R t / 2} - 1}{R} .

For :math:`t \le t_0` the first is at most :math:`e^{0.1} < 1.106`, and the second,
as :math:`(e^x - 1)/x \le 1.052` for :math:`x \le 0.1`, at most :math:`1.052 \, C
t_0 / 2 \le 0.106`. So :math:`x < 1.22` and :math:`y > 0.67`. The slope of
:math:`\ell` along the line is at most :math:`\lambda` at the fit (Cauchy and
Schwarz), so at :math:`t \le t_0` it is at most :math:`\lambda - 0.67 t`, which is
below 0 at :math:`t_0`, and by concavity from there on. The gain is at most the
highest value of :math:`\lambda t - 0.67 t^2 / 2`, which is :math:`\lambda^2 /
1.34`. :math:`\blacksquare`

*Rounding.* The code adds to :math:`\lambda` an allowance of 64 places of the
terms of the slope, each times its standard error, and more for the arguments, and
gives no proof where the same allowance for :math:`H` is above a hundredth. The
allowance is taken as enough. **That it bounds every operation is not proven.**

**Theorem 9.** (A cover of the coefficients, for one cause without right
truncation.) *Fix* :math:`\beta`, *and let* :math:`r_i = e^{\beta' z_i}` *and*
:math:`y_i = r_i \sum_{j \in I_i} d_j` *be the hazard of failure* :math:`i` *over
its interval* :math:`I_i`. *For any* :math:`k_i > 0` *with*

.. math::

    P_j = \sum_{\text{failures}, \, j \in I_i} n_i k_i r_i \;\le\;
    Q_j = \sum_{\text{ran through } j} n_i r_i \qquad \text{at every step } j ,

*every baseline has* :math:`\ell \le \sum_{\text{failures}} n_i \psi(k_i)`,
*with* :math:`\psi(k) = k \log k - (1 + k) \log(1 + k)` *and*
:math:`\psi(0) = 0`. *(So* :math:`k_i = 0` *does too.) At the best baseline,
where it is reached,* :math:`k_i = 1 / (e^{y_i} - 1)` *gives equality.*

*Proof.* :math:`\log(1 - e^{-y})` is concave with the slope
:math:`1 / (e^y - 1)`. Its tangent where the slope is :math:`k`, at
:math:`y = \log(1 + 1/k)`, is :math:`k y + \psi(k)`. So

.. math::

    \ell = \sum n_i \log(1 - e^{-y_i}) - \sum_j d_j Q_j
    \le \sum n_i \psi(k_i) + \sum_j d_j (P_j - Q_j) ,

and :math:`d_j \ge 0`. At the best baseline the tangents touch, and its
conditions are :math:`P_j \le Q_j`, with equality where :math:`d_j > 0`.
:math:`\blacksquare`

*On a box* of coefficients :math:`\beta + \delta`, :math:`|\delta_c| \le h_c`, take
:math:`k_i(\delta) = \exp(l_i + a_i' \delta - \sigma)` with any numbers
:math:`l_i, a_i` and one :math:`\sigma \ge 0`.

- Without :math:`\sigma`, :math:`P_j(\delta)` is a sum of exponentials of linear
  functions, and so convex. So is :math:`Q_j(\delta)`, which is therefore above
  its tangent plane :math:`T_j` at :math:`\delta = 0`. So :math:`P_j - Q_j \le P_j -
  T_j`, convex, whose highest value :math:`\omega_j` on the box is at a corner. With
  :math:`Q_j \ge \underline{Q}_j = \sum n_i r_i e^{-\sum_c |z_{ic}| h_c}`,
  :math:`P_j / Q_j \le 1 + \max(\omega_j, 0) / \underline{Q}_j`. So
  :math:`\sigma = \log(1 + \max_j \max(\omega_j, 0) / \underline{Q}_j)` makes
  :math:`P_j \le Q_j` at every step, all over the box.
- As a function of :math:`u = \log k`, :math:`\psi` has the slope
  :math:`k \log(k / (1 + k))` and the second derivative :math:`k [\log(1 - x) + x]
  < 0`, :math:`x = 1 / (1 + k)`. So :math:`\sum n_i \psi(k_i(\delta))` is concave in
  :math:`\delta`, below its tangent plane at 0, whose highest value on the box is
  its value at 0 and :math:`\sum_c h_c` times the size of its slope in
  :math:`\delta_c`.

That is the ceiling on the box, whatever :math:`l_i` and :math:`a_i` are. (Those
of the best baseline at the centre, and their derivatives, make it a close one.)

*Outside every box.* Let unit :math:`j` have run through every step that failure
:math:`i` may lie in, and :math:`q = z_j - z_i`. With :math:`U` the hazard of
:math:`j` there, :math:`y_i = e^{-\beta' q} U`. As no part is above 0 and the counts
are at least 1, :math:`\ell \le \log(e^{-\beta' q} U) - U \le -\beta' q - 1`. With
one covariate and :math:`\beta \ge 0` the units may differ from step to step: with
:math:`q > 0` the least of theirs, :math:`y_i \le e^{-\beta q} \sum U`, and the
same follows; so for :math:`\beta \le 0` with the signs turned. Where, for each
coordinate and sign, a sum of the :math:`q` with weights :math:`\mu \ge 0` is that
coordinate, :math:`\ell \ge t` gives :math:`|\beta_c| \le (-1 - t) \sum \mu`: one box
holds everything as good as :math:`t`.

*The cover.* That box is halved, and each part again, until its ceiling is at most
:math:`10^{-6}` above the best value met. The parts cover it, whatever they are.
So when the halving ends, nothing is higher than that value by more than
:math:`10^{-6}`. It is limited to a number of boxes, and where that is reached
nothing is claimed.

*This is a proof by computation.* What is enclosed is the ceiling of each box. An
allowance of 256 places of the terms is added to each. **That it bounds every
operation is not proven.** Steps that no unit ran through are taken as in
Theorem 7.

Cox regression with exact ties: the slopes
------------------------------------------

With ``tie_method="exact"`` the likelihood of :math:`d` tied failures, with the
scores :math:`a_j = e^{\beta' z_j}` beside a total :math:`W` of the others at risk,
is an integral. In :math:`u = \log t`, with :math:`c_j = a_j / W`,

.. math::

    L = \int_{-\infty}^\infty f(u) \, du , \qquad
    f(u) = e^{u - e^u} \prod_{j=1}^d \left( 1 - e^{-c_j e^u} \right) ,

and the slope of :math:`\log L` is made of the means :math:`q_j / L`, with
:math:`q_j` the integral of :math:`f_j = f \cdot c_j e^u / (e^{c_j e^u} - 1)`. The
code takes these by the trapezoid rule with a step :math:`h`.

**Theorem 10.** *Over the whole line, the trapezoid rule with the step* :math:`h`
*gives* :math:`L` *and each* :math:`q_j` *with an error of at most* :math:`\epsilon
L`, *for every* :math:`\alpha` *between 0 and* :math:`\pi / 2`, *with*

.. math::

    \epsilon = \frac{2 \, (\cos \alpha)^{-(d + 1)}}{e^{2 \pi \alpha / h} - 1} .

*Proof.* :math:`f` and :math:`f_j` have no singular point: in :math:`f_j` the
factor :math:`1 - e^{-x}` cancels against :math:`x / (e^x - 1) = x e^{-x} / (1 -
e^{-x})`. For a function that is analytic for :math:`|\operatorname{Im} u| \le
\alpha`, goes to 0 at both ends of that strip, and has :math:`\int |f(u \pm i
\alpha)| \, du \le N`, the error is at most :math:`2 N / (e^{2 \pi \alpha / h} -
1)` (the classical bound for the trapezoid rule on the line: the sum is that of
the Fourier transform at the multiples of :math:`2 \pi / h`, each at most
:math:`N e^{-2 \pi \alpha k / h}`). It is left to bound :math:`N`. At :math:`u + i
\alpha` let :math:`\xi = c_j e^{u + i \alpha}`, whose real part is
:math:`|\xi| \cos \alpha`. Then

.. math::

    |1 - e^{-\xi}| = \left| \xi \int_0^1 e^{-s \xi} ds \right|
    \le \frac{1 - e^{-|\xi| \cos \alpha}}{\cos \alpha} , \qquad
    |\xi e^{-\xi}| = \frac{|\xi| \cos \alpha \, e^{-|\xi| \cos \alpha}}
    {\cos \alpha} ,

and :math:`|e^{u + i \alpha} e^{-e^{u + i \alpha}}| = e^u e^{-e^u \cos \alpha}`.
Put :math:`v = u + \log \cos \alpha`. The product of these bounds is
:math:`(\cos \alpha)^{-(d + 1)} f(v)` for :math:`f`, and the same with
:math:`f_j`. So :math:`N \le (\cos \alpha)^{-(d + 1)} L`, as :math:`q_j \le L`.
:math:`\blacksquare`

*The ends.* The rule is taken over 401 points that cover the ages at which
:math:`\log f` is within 60 of its highest value on a coarse grid. Let :math:`F` be
the highest value of :math:`f` at the points, and :math:`f` be :math:`e^{-s} F` at
one end, a distance :math:`B` from there. :math:`\log f` is concave, so beyond that
end it falls by at least :math:`s / B` a unit, and what the rule leaves out there is
at most :math:`F e^{-s} \sum_{k \ge 1} h e^{-k h s / B} \le F e^{-s} B / s`. The
same holds for :math:`f_j \le f`. Let :math:`\tau` be the two ends' sum of these, as
a share of the sum that the rule takes. That sum is at most
:math:`(1 + \epsilon) L`, so the ends add at most :math:`\tau (1 + \epsilon) L`.

*The slope.* So :math:`L` and each :math:`q_j` are off by at most
:math:`\epsilon' L`, :math:`\epsilon' = \epsilon + \tau (1 + \epsilon)`. As
:math:`0 \le q_j / L \le 1`, each mean is off by at most
:math:`2 \epsilon' / (1 - \epsilon')`, where :math:`\epsilon' < 1`. The slope of
:math:`\log L` is :math:`\sum_j (q_j / L) (z_j - \bar z)`, with :math:`\bar z` the
mean of the others at risk, weighted by their scores. So it is off by at most
that times :math:`\sum_j |z_j - \bar z|`, in each coefficient.

*What it means for the ceiling.* The tangent planes at points a distance
:math:`\eta` apart, in standard errors, still give a ceiling where each slope is
within :math:`\eta / (4 d)` of the true one, with :math:`d` the number of
coefficients now (Theorem 6 of the page *Proofs That a Fit Has a Solution*). The code
works out the bound above from the step it used, at the fit and at every point,
adds it over the ages of failure, and turns it into standard errors. Unless it is
below :math:`\eta / (8 d)`, for the smallest :math:`\eta` in use, nothing is called
proven. No number that the fit reports depends on it. With the step of an ordinary
fit, :math:`h = 0.06`, the ends make up nearly all of the bound, and
:math:`2 \epsilon'` is about :math:`4 \times 10^{-27}`.

The other :math:`\eta / (8 d)`, some :math:`10^{-6}` standard errors, is left for the
rounding of the sums. An estimate: in three fits of 60 to 300 units with one to three
covariates, the slopes were within :math:`10^{-15}` standard errors of those worked
out with 40 digits. **That the rounding always stays below what is left for it is not
proven.**

What is not proven
------------------

- That the searches as they are run always arrive (after Lemma B).
- The exact condition for late entry with intervals, for several causes, for right
  truncation, and for proportional odds with late entry. Theorems 5 and 6 are
  enough, and separation is proven to leave none.
- Any ceiling, or one peak, for right truncation, for causes that share an
  interval, and for proportional odds with late entry; for an entry inside an
  interval, any ceiling with three covariates or more.
- That the allowances for rounding in Theorems 7, 8 and 9 bound every operation,
  and that the rounding of the slopes with exact ties is below what their ceiling
  allows.
