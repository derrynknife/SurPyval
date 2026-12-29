:orphan:

Proofs: Competing Risks and Multi-State Models
==============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1 and 2; Theorems 2, 5, 6, 7, 8, 9, 10, 11,
13, 14, 15, 16, 17, 18, 21, 22, 24 and 26. In Lean with limits: Theorem 23 (left out:
what rests on a computation: the integrals are taken by quadrature; left out: that the
four integrals of the number are finite is asked for); Theorem 1 (left out: after it:
the climb; that a late entry is counted from the entry; that the Rayleigh is the
Exponential in the squares of the ages); Theorem 3 (left out: the remark that it is
false with a way out not known); Theorem 4 (left out: the climb; that the code's linear
programme finds the direction); Theorem 12 (left out: rounding, and the search for the
highest point in the share); Theorem 19 (left out: windows without an end (the package
refuses them, and the page's proof asks for an end too)); Theorem 20 (left out: part 1:
the Beta, the Beta4 and the Uniform (see below); part 2: as part 1); Theorem 25 (left
out: part 2: laws whose support starts at an age that the move changes (an offset), and
laws with a density of 0 in the middle of their support; part 3: as part 2). Everything
else is worked out here, and Lean has not checked it, also where this page calls it
proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

This page is about models in which a unit can fail in several ways, or move
between several states, and some of the moves are not seen as they happen: a unit
is found to have moved between two visits, or a failure is known only to lie in a
window. (Where every time is known the likelihood is a product, one factor for
each cause or move, and each factor is a likelihood of
:doc:`/Proofs That a Fit Has a Solution`, called *the first page* here.) It proves,
model by model, which data have a best answer, how many peaks there can be, whether
a climb gets to the best one, and that the ceiling SurPyval works out for a fit is
one.

What is not proven stands at the end.

A rate can be 0 in the models of states: a move that is not made is a member of the
model. It cannot be infinite. A state is *left* if a move out of it is allowed, and
*final* if none is. *Chance* stands for a density too, where a time is known.

Two lemmas
----------

For :math:`w > 0` and any real :math:`\kappa` let

.. math::

    K_w(\kappa) = \log \int_0^w e^{-\kappa u} \, du .

This is the log of the chance, but for a factor, of a time that is Exponential and
cut off at :math:`w`. Differentiating under the integral, :math:`-K_w'(\kappa)` is
the mean :math:`m` of :math:`u` under the density proportional to
:math:`e^{-\kappa u}` on :math:`(0, w)`, and :math:`K_w''(\kappa)` its variance
:math:`V > 0`.

**Lemma 1.** *(a) For* :math:`\kappa > 0`, :math:`\kappa m < 1` *and*
:math:`\kappa V \le m`. *(b) For every* :math:`\kappa`,
:math:`V \le w^2 / 12`.

*Proof.* (a) With :math:`y = \kappa w` the integral is
:math:`(1 - e^{-y}) / \kappa`, and so

.. math::

    \kappa m = 1 - \frac{y}{e^y - 1} < 1 , \qquad
    \kappa^2 V = 1 - \frac{y^2 e^y}{(e^y - 1)^2} .

So :math:`\kappa^2 V \le \kappa m` says that :math:`y e^y / (e^y - 1) \ge 1`, or
:math:`1 - y \le e^{-y}`, which is true. (b) Put :math:`z = y / 2`. By the last
formula, and by continuity where :math:`z = 0`,
:math:`V = \tfrac{w^2}{4} (1 / z^2 - 1 / \sinh^2 z)`. The partial fractions of
:math:`1 / \sinh^2` give

.. math::

    \frac{1}{z^2} - \frac{1}{\sinh^2 z} = \sum_{k \ge 1} \frac{2 (k^2 \pi^2 -
    z^2)}{(k^2 \pi^2 + z^2)^2} \le \sum_{k \ge 1} \frac{2}{k^2 \pi^2} =
    \frac{1}{3} ,

as :math:`(A - B) A \le (A + B)^2` for :math:`A, B \ge 0`. :math:`\blacksquare`

**Lemma 2.** *Let* :math:`D_k > 0` *with the sum* :math:`D`. *Among all shares*
:math:`\pi_k \ge 0` *with the sum 1,* :math:`\sum_k D_k \log \pi_k` *is highest at*
:math:`p_k = D_k / D` *and nowhere else. It is there higher than at*
:math:`\pi` *by* :math:`\sum_k D_k (r_k - \log(1 + r_k))`, :math:`r_k = \pi_k /
p_k - 1`.

*Proof.* The difference is :math:`-\sum D_k \log(\pi_k / p_k)`, and
:math:`\sum D_k r_k = D \sum (\pi_k - p_k) = 0` can be added. Each term
:math:`r - \log(1 + r)` is 0 at :math:`r = 0` and above 0 elsewhere.
:math:`\blacksquare`

Constant hazards, the same for every unit
-----------------------------------------

A unit leaves by one of the ways (causes) :math:`k = 1, \dots, K`, with the
constant hazards :math:`\lambda_k > 0`, :math:`\Lambda` in all. There are finitely
many rows, with weights :math:`n_i > 0`. Row :math:`i` knows its unit to have stayed
for a time :math:`T_i \ge 0`, and then says one of four things:

- *still there*, with the chance :math:`e^{-\Lambda T}`;
- *left by* :math:`k` *at that time*: :math:`\lambda_k e^{-\Lambda T}`;
- *left by* :math:`k` *in the* :math:`w` *after it*, :math:`w > 0`:
  :math:`\int_0^w \lambda_k e^{-\Lambda (T + u)} du`;
- *left in the* :math:`w` *after it by a way not known*:
  :math:`e^{-\Lambda T} (1 - e^{-\Lambda w})`.

A failure found at the first look is a window with :math:`T = 0`. A unit that
entered late adds only its time since then, as constant hazards have no memory: so
:math:`T` is counted from the entry. For a Rayleigh, whose hazard is constant in the
square of the age, the squares are put for the ages. A row that is still there with
:math:`T = 0` says nothing and is left out. Let :math:`D_k` be the weight of the rows
that are known to have left by :math:`k`. A cause with :math:`D_k = 0` is not fitted,
so let every :math:`D_k > 0`.

**Theorem 1.** *There is a best answer if and only if some unit is known to have
stayed for some time:* :math:`\sum_i n_i T_i > 0`. *It is then the only point at which
the slope is zero.*

*Proof.* Put :math:`\pi_k = \lambda_k / \Lambda`. The third chance is
:math:`\pi_k e^{-\Lambda T} (1 - e^{-\Lambda w})`. So
:math:`\ell = \sum_k D_k \log \pi_k + g(\Lambda)`, with

.. math::

    g(\Lambda) = \sum_{\text{known times}} n_i \log \Lambda + \sum_{\text{windows}}
    n_i \log(1 - e^{-\Lambda w_i}) - \Lambda \sum_i n_i T_i .

:math:`(\pi, \Lambda)` and :math:`\lambda` are one-to-one and smooth both ways. The
first sum has one point of zero slope, its highest (Lemma 2; it is strictly concave
in :math:`\pi`). The second derivatives of :math:`\log \Lambda` and
:math:`\log(1 - e^{-\Lambda w})` are :math:`-1 / \Lambda^2` and :math:`-w^2
e^{-\Lambda w} / (1 - e^{-\Lambda w})^2`, below 0, and as some unit left there is such
a term: :math:`g` is strictly concave, and goes to :math:`-\infty` as
:math:`\Lambda \to 0`. If :math:`\sum n_i T_i > 0` it does so as
:math:`\Lambda \to \infty` too, as :math:`\log \Lambda` grows more slowly than any line
falls. So it has one highest point, and no other of zero slope. If
:math:`\sum n_i T_i = 0`, :math:`g` rises for ever, and there is no best answer.
:math:`\blacksquare`

**One peak; a climb gets there.** By Theorem 1 there is one peak. As :math:`\ell` goes
to :math:`-\infty` at every edge (some :math:`\pi_k \to 0`, :math:`\Lambda \to 0`,
:math:`\Lambda \to \infty`), the points as good as a given start are a closed and bounded
set inside the parameter range, and it has one point of zero slope. That is all that
the proof of Theorem 4 of the first page uses: its climb, in the logs of the hazards,
gets to the best answer from any start.

**Theorem 2.** *At the hazards* :math:`\lambda` *of a fit let* :math:`r_k = \pi_k D /
D_k - 1`. *The log-likelihood is nowhere higher than at the fit by more than*
:math:`\sum_k D_k (r_k - \log(1 + r_k)) + \sup g - g(\Lambda)`.

*Proof.* Lemma 2, and :math:`\ell` is the sum of the two parts. :math:`\blacksquare`

The last difference is of a concave function of one number: Theorem 6 of the first page
bounds it, from slopes. No term of the sum is below 0, so that nothing cancels in it, and
rounding is a few units in the last place of its size.

Constant hazards with covariates
--------------------------------

Now :math:`\log \lambda_{ik} = \eta_{ik} = d_{ik}^{\mathsf T} \theta + o_{ik}`, linear in
the parameters :math:`\theta`, with given :math:`d_{ik}` and :math:`o_{ik}`: proportional
hazards or accelerated life with an Exponential, hazards that differ by period, or
coefficients that causes share. *Every way out is known*: there is no row of the fourth
kind.

**Theorem 3.** :math:`\ell` *is concave in* :math:`\theta`.

*Proof.* It is enough that each row's term is concave in its :math:`\eta`, as a concave
function of a linear one is concave. A row still there adds :math:`-T \sum_j e^{\eta_j}`,
and one that left by :math:`k`

.. math::

    \eta_k - \Lambda T + K_w(\Lambda) , \qquad \Lambda = \sum_j e^{\eta_j} ,

without :math:`K` if the time is known. Let :math:`m = T - K_w'(\Lambda)` be the mean
time stayed, given what was seen, and :math:`V = K_w''(\Lambda)` its variance (0 without
a window). The slope by :math:`\eta_j` is :math:`\delta_{jk} - \lambda_j m`, and minus the
second derivative is the matrix

.. math::

    m \, \mathrm{diag}(\lambda) - V \lambda \lambda^{\mathsf T} .

For any :math:`v`, :math:`(\sum_j \lambda_j v_j)^2 \le \Lambda \sum_j \lambda_j v_j^2`
(Cauchy and Schwarz). So the matrix gives :math:`v` at least :math:`(m - \Lambda V) \sum_j
\lambda_j v_j^2`, which is not below 0 by Lemma 1 (a), as :math:`T \ge 0`.
:math:`\blacksquare`

So Theorems 5 and 6 of the first page, which ask only that :math:`\ell` be concave, bound
how far a fit is from the best.

**Where the way out is not known this is false.** Such a row alone adds
:math:`\log(1 - e^{-\Lambda w})`. With two hazards 1 and :math:`x = e^\eta` this is
:math:`c_0 + c_1 x + c_2 x^2 + \dots` with :math:`c_1 > 0`, whose second derivative by
:math:`\eta` is :math:`c_1 x` and less: above 0 for :math:`x` small. *Not proven*: anything
for covariates with such rows.

**Theorem 4.** *Call a direction* :math:`\delta` *of the parameters safe if, with*
:math:`e_{ik} = d_{ik}^{\mathsf T} \delta`,

1. *for a row still there,* :math:`T > 0`: *every* :math:`e_{ij} \le 0`;
2. *for one that left by* :math:`k`, *at a known time or in a window,* :math:`T > 0`:
   *every* :math:`e_{ij} \le 0` *and* :math:`e_{ik} = 0`;
3. *for one that left by* :math:`k` *in a window with* :math:`T = 0`: :math:`e_{ik} \ge 0`
   *and* :math:`e_{ik} \ge e_{ij}` *for every* :math:`j`.

*Let no unit have left at a known time* :math:`T = 0`. *There is a best answer if and only if in
every safe direction all these hold with equality.*

*Proof.* First, along a direction that is not safe :math:`\ell` goes to :math:`-\infty`, from any
start. Every row's term is bounded above: the chances of the first and the third kind are at most 1,
and that of the second is at most :math:`1 / T`. So it is enough that the term of the row that makes
the direction unsafe goes to :math:`-\infty`:

- :math:`T > 0` and some :math:`e_{ij} > 0`: :math:`\Lambda T` grows exponentially, and
  :math:`\eta_{ik}` at most along a line;
- :math:`T > 0`, every :math:`e_{ij} \le 0` and :math:`e_{ik} < 0`:
  :math:`\eta_{ik} \to -\infty`, and :math:`K_w(\Lambda) \le \log w`;
- :math:`T = 0`, the chance being :math:`(\lambda_k / \Lambda)(1 - e^{-\Lambda w})`: if
  :math:`e_{ij} > e_{ik}` for some :math:`j`, the first factor goes to 0; if not, and
  :math:`e_{ik} < 0`, every :math:`e_{ij} < 0`, :math:`\Lambda \to 0`, and the second does.

Second, along a safe direction no term falls, and one that does not hold with equality
rises, strictly, from every start. This is plain for the first two kinds. For the third the
slope along :math:`\delta` is, with :math:`m = -K_w'(\Lambda)`,

.. math::

    e_k - m \sum_j \lambda_j e_j \ge e_k (1 - m \Lambda) \ge 0 ,

by :math:`e_j \le e_k` and Lemma 1 (a). The first is strict if some :math:`e_j < e_k`, and
the second if :math:`e_k > 0`. So if a safe direction does not have equality throughout,
:math:`\ell` rises strictly along it from every point, and no point is best.

Third, suppose that every safe direction has equality throughout. Those directions form a
linear space :math:`E`, along which :math:`\ell` does not change. On the space at right
angles to it take any point :math:`\theta_0`. The points there with :math:`\ell \ge
\ell(\theta_0)` are closed and convex. If they were not bounded, they would hold a half
line from :math:`\theta_0`; its direction would be safe, by the first part, so in
:math:`E`, and it is not. So they are closed and bounded, and :math:`\ell`, continuous,
has a highest point among them. :math:`\blacksquare`

A unit that left at the very time of its entry adds :math:`\eta_{ik}` alone, which has no upper bound.
A direction in which it rises, safe for all other rows, still shows that there is no best answer. That
there is no such direction then shows nothing, and the code says "not known".

The conditions are linear in :math:`\delta`. Whether there is a safe direction without
equality is a linear programme. SurPyval solves it in floating point, and says that there
is no best answer only after it has moved the direction found to one that satisfies
every condition in fractions, exactly. That there is one rests on the programme's own
answer, a computation.

*In words*, for one covariate that marks two groups and coefficients of its own for each
cause: in each group a unit must have failed from each cause, and in each group a unit
must be known to have stayed for some time.

**One peak; a climb gets there.** By Theorem 3 every point of zero slope is a best one. If
the best answers are more than one they differ by a direction in :math:`E`: covariates
that the data cannot tell apart, which give every row the same hazards. Where :math:`E` is 0
the first page's climb gets to the best answer from any start.

Moves only into final states, seen at visits
--------------------------------------------

Now units are seen at visits. Between two visits, a time :math:`t` apart, nothing is seen of
them, but for moves whose time is known. The rates are constant. Suppose that every move
allowed ends in a final state.

**Theorem 5.** *Let the rates be the same for every unit at every time. There is a best
answer if and only if, for every state that a unit was seen to leave, some unit was seen to
stay in it from one visit to the next or left it at a known time after a visit. A rate whose
move was never seen is 0 in it; but if no gap starts in a state, the rates out of it enter no
chance: any values of them are as good, and they are 0 in some best answers, not in all.*

*Proof.* A gap between visits that starts in a final state has the chance 1. One that starts
in the state :math:`r` has a chance that depends only on the rates out of :math:`r`, and is
a row of the kind above: still there, with :math:`T = t`; left by a known way in a window of
width :math:`t`, with :math:`T = 0`; or left at a known time. So :math:`\ell` is a sum with
a part for each state left. A rate out of :math:`r` whose move was never seen enters only
through :math:`\Lambda`, and each term falls as :math:`\Lambda` grows with the other rates
held (:math:`\log \lambda_k - \Lambda T + K_w(\Lambda)`, :math:`K_w' < 0`): it is best at 0.
To the others Theorem 1 applies, state by state. A state that nobody was seen to leave has
all its rates best at 0. :math:`\blacksquare`

With covariates or periods the rows are those of Theorems 3 and 4, but for a gap in which a
unit moved and in which the rates change, whose row is of neither kind: *not proven*. Number of
peaks, climb and ceiling are as above.

Any states, seen at visits
--------------------------

Let the moves allowed be any. The chance of being in state :math:`b` a time :math:`t` after
:math:`a` is an entry of the matrix :math:`e^{Q t}`, :math:`Q` the matrix of the rates.

**Theorem 6.** *Put the gaps into groups, each of one length and with one matrix* :math:`Q`
*(the same covariates and periods). Let* :math:`n_{gab}` *count the gaps of group* :math:`g`
*from* :math:`a` *to* :math:`b`, *and* :math:`n_{ga}` *those from* :math:`a`. *Whatever the
rates,* :math:`\ell \le \sum n_{gab} \log(n_{gab} / n_{ga})`, *and with equality only where
every chance is the share seen.*

*Proof.* The chances of a group from :math:`a` are not below 0 and add to 1. Use Lemma 2 for
each. :math:`\blacksquare`

So rates that give the shares seen are best, and a fit is short of the best by at most what
it is short of that sum. This says nothing where no rates give the shares: then the ceiling
is above every member.

**Theorem 7.** (No way back.) *Suppose that no state can be come back to, that the rates are
the same for every unit at every time, and that no time of a move is known. If every state
that is left, and that a unit can have been in, was seen at some visit that is not its unit's
first, there is a best answer.*

*Proof.* A state that no unit can have been in has rates that enter no chance, and is left
out. Every chance is at most 1. So it is enough that wherever the largest total rate
:math:`\Lambda_r` of leaving a state grows without end, the chance of some gap goes to 0: then
the points as good as all rates 1, where every chance is above 0, lie in a set in which every
rate is at most some :math:`L`. That set is closed and bounded, the rates of 0 included, and
the chances are continuous on it.

Take any sequence of rates in which some :math:`\Lambda_r \to \infty`, and pass to a part of it
in which each rate, and each total, tends to a limit in :math:`[0, \infty]`, the same
:math:`r` throughout. A unit was seen in :math:`r` at the end of a gap of some length
:math:`t`, from a state :math:`a`. If :math:`a = r` it stayed, as there is no way back, and the
chance is :math:`e^{-\Lambda_r t} \to 0`. If not, it came to :math:`r` by one of finitely many
paths. On one of them it entered :math:`r` at a time :math:`U`, the sum of the times in the
states before, independent and Exponential. As :math:`U \le t` and it stayed since, for every
:math:`\epsilon` with :math:`0 < \epsilon < t` the chance is at most

.. math::

    e^{-\Lambda_r \epsilon} + P(t - \epsilon \le U \le t) .

The first goes to 0. Each time in the sum tends in law to 0, to infinity, or to an
Exponential, as its rate tends to infinity, to 0, or to a number between. So :math:`U` tends
in law to a :math:`U^*` that has no single value but 0 and infinity with a chance above 0. The
second is therefore in the limit at most :math:`P(t - \epsilon \le U^* \le t)`, and this goes to
0 with :math:`\epsilon`. :math:`\blacksquare`

A visit that says only that the unit was in one of several states does no harm: the chance of what was seen is then
a sum over the states that it can have been in, and in each term the part up to the visit that saw :math:`r` goes to 0.

**Where times are known, or the rates change at given times,** ask more: for every such state,
and in every period, a unit was seen in it at both ends of a gap that reaches into the period.
Then there is a best answer. *Proof.* That unit stayed, and its chance is at most
:math:`e^{-\Lambda a}`, :math:`\Lambda` the state's total rate in the period and :math:`a > 0` the
time of the period in the gap. A row whose time is known adds a density that is at most the
largest total rate :math:`M` of all: the sum over the states before of the chance of being
there and the rate of the move. So with :math:`N` such rows and :math:`a` the least of the times,
:math:`\ell \le N \log M - a M`, which goes to :math:`-\infty` with :math:`M`, and the rest is as
before. :math:`\blacksquare`

The condition is enough, and not needed: a move that is never made out of a state that nobody
stayed in can have the rate 0, for one. The next theorem has a part of the other half.

**Theorem 8.** (A state seen only at first visits, or not at all.) *Let the state* :math:`r`
*be left only for final states, let no visit but a unit's first have seen it, and let no move
into the states it is left for have a known time, but for one made for certain from another state. Let* :math:`p` *be the last period at the end
of whose gaps a unit can have been in one of those states after being in* :math:`r`. *(Without
periods this is all the time there is.) If over some gap that ends in* :math:`p` *a unit went
from a state to another with no way between them but through* :math:`r` *(from* :math:`r` *itself
is one such), there is no best answer.*

*Proof.* Take any rates, with :math:`\ell > -\infty`, as others are not best (all rates 1 are better). Let
:math:`\Lambda` be the total rate out of :math:`r` in the period :math:`p`, and :math:`\sigma_k` the share in it of
the move to :math:`k`, one of :math:`m`. First let :math:`\Lambda > 0`. Change only these rates: to the total
:math:`c \Lambda` and the shares :math:`(1 - \epsilon) \sigma_k + \epsilon / m`, with :math:`c > 1` and
:math:`0 < \epsilon < 1`.

A gap that ends in none of the states that :math:`r` is left for keeps its chance: a unit that was in :math:`r` during
it would have ended there or in one of those, and nobody was seen in :math:`r` at the end of a gap. One that ends in one
of them before the period :math:`p` keeps it too. A move at a known time from another state keeps its chance, as that unit was not in :math:`r`
then or before (a unit in it goes on to final states only). In one that ends so in :math:`p`, at :math:`x`, the histories that
leave :math:`r` before :math:`p`, or never are there, keep their chance. Given the time :math:`v` from which a unit is in
:math:`r` and in :math:`p`, the chance of having left it for :math:`k` by :math:`x` was
:math:`\sigma_k (1 - e^{-\Lambda (x - v)})` and is

.. math::

    \{(1 - \epsilon) \sigma_k + \epsilon / m\} \left( 1 - e^{-c \Lambda (x - v)} \right) .

The ratio :math:`(1 - e^{-c z}) / (1 - e^{-z})` falls in :math:`z > 0`, so that over all gaps it is least at the longest
:math:`x - v`, and there it tends to a number above 1 as :math:`c \to \infty`. So with :math:`c` large and then
:math:`\epsilon` small the second is above the first, for every :math:`k` and :math:`v`. No chance falls. That of the gap
named rises strictly: its histories all go by way of :math:`r`, its chance is above 0, and so is that of being in
:math:`r` at some time of :math:`p` before :math:`x`, as who enters it earlier can still be there at finite rates.

If :math:`\Lambda = 0`, give every move out of :math:`r` in :math:`p` some rate above 0. Before, no history that was in
:math:`r` in :math:`p` led to anything that was seen, so again no chance falls, and that of the gap named rises.
:math:`\blacksquare`

(With covariates, or rates shared between units, the shares are left as they are: all are above 0 then, and :math:`c` alone
does it.)

It holds with covariates, as each move has a rate of its own in each period.

**Healthy, ill and dead without recovery** then has these cases, for rates that are the same for
every unit and no known times: healthy units found healthy and ill units found ill at later
visits: there is a best answer. Nobody found ill at a later visit, but some unit that had been
seen ill found dead: none. Nobody ever found ill: to die by way of the illness only takes longer,
:math:`(1 - p) F + p G` with :math:`G \le F` in the notation below, so the best share of it is 0,
and Theorem 5 says the rest. Nobody found healthy at a later visit, but some found ill: *not
proven* by a condition; the ceilings below decide.

Two states, each left for the other
-----------------------------------

Let the rates be :math:`\lambda` from the first state and :math:`\mu` from the second,
:math:`s = \lambda + \mu`, :math:`\pi = \lambda / s` and :math:`F = 1 - e^{-s t}`. After a gap
:math:`t` a unit has moved from the first state with the chance :math:`\pi F`, and from the
second with :math:`(1 - \pi) F`. For a gap of length :math:`t` let :math:`n_{11}, n_{12}, n_{21},
n_{22}` count the units by the states at its ends.

**Theorem 9.** *(a) With* :math:`s` *held,* :math:`\ell` *is concave in* :math:`\pi`. *So each
peak has another* :math:`s`, *but for peaks that are joined.*

*(b) Let all gaps have one length, some starting in each state. There is a best answer if and only
if the share of the units in the first state found in the second and the share of those in the
second found in the first add to less than 1. It is then the only peak.*

*Proof.* (a) Each term is the log of a function that is linear in :math:`\pi`. (b) In the chances
:math:`p = \pi F` and :math:`q = (1 - \pi) F`,

.. math::

    \ell = n_{12} \log p + n_{11} \log(1 - p) + n_{21} \log q + n_{22} \log(1 - q) .

The rates correspond one-to-one, and continuously both ways, to the pairs with
:math:`p, q \ge 0` and :math:`p + q < 1`: :math:`s = -\log(1 - p - q) / t` and
:math:`\pi = p / (p + q)` (both rates 0 at :math:`p = q = 0`). Over all pairs in the square
:math:`\ell` is concave and highest at the shares :math:`(\hat p, \hat q)` alone (Lemma 2 for
two shares). If :math:`\hat p + \hat q < 1` that is a member. If not, a peak among the members
would be a peak in the square, as members have members all around them there. A peak of a concave
function is a highest point, and the only one is no member. So there is no peak, and no best
answer. :math:`\blacksquare`

Now let the gaps have several lengths. Let :math:`N_1` and :math:`N_2` be the numbers of all gaps
that end in the first and in the second state, :math:`\hat\pi = N_2 / (N_1 + N_2)`, and
:math:`B = N_1 \log(1 - \hat\pi) + N_2 \log \hat\pi` (with :math:`0 \log 0 = 0`). For a length
:math:`t` let

.. math::

    c_t(\pi) = n_{11} \frac{\pi}{1 - \pi} + n_{22} \frac{1 - \pi}{\pi} - n_{12} - n_{21} .

**Theorem 10.** *(a) There is a best answer if and only if some rates have* :math:`\ell \ge B`.

*(b) If* :math:`c_{t_0}(\hat\pi) > 0` *for the shortest gap* :math:`t_0`, *there is one: that is, if
after the shortest gap the units found where they were, each counted with the odds of being found in the
other state, outnumber those that moved. For gaps of one length this is the condition of Theorem 9.*

*(c) If every gap ends in the same state and some unit moved, there is none.*

*Proof.* (a) Take rates with :math:`s \to \infty`, and :math:`\pi` tending to some :math:`\pi^*`.
Every chance tends to that of a visit that says nothing of the next, and the limit of :math:`\ell` is at
most :math:`N_1 \log(1 - \pi^*) + N_2 \log \pi^* \le B`, by Lemma 2. If some unit moved,
:math:`\ell \to -\infty` as :math:`s \to 0`. (If none did, :math:`s = 0` is best, with
:math:`\ell = 0 \ge B`.) For :math:`s` between two positive numbers and :math:`0 \le \pi \le 1`,
:math:`\ell` is continuous on a closed and bounded set. So if some rates have :math:`\ell > B` there is a
best answer; if the most is :math:`B` and some rates have it, they are best. If there is a best answer it
is no lower than the limit :math:`B`, which is approached with :math:`\pi = \hat\pi`.

(b) First :math:`0 < \hat\pi < 1`, as :math:`c` is only then a number. At :math:`\pi = \hat\pi`, with
:math:`q_t = e^{-s t}`, :math:`1 - \pi F = (1 - \pi)(1 + q_t \pi / (1 - \pi))` and
:math:`\pi F = \pi (1 - q_t)`. So

.. math::

    \ell = B + \sum_t \left[ n_{11} \log\left(1 + q_t \tfrac{\hat\pi}{1 - \hat\pi}\right) + n_{22}
    \log\left(1 + q_t \tfrac{1 - \hat\pi}{\hat\pi}\right) + (n_{12} + n_{21}) \log(1 - q_t) \right] .

As :math:`s \to \infty`, :math:`q_t / q_{t_0} \to 0` for the other lengths, and :math:`(\ell - B) /
q_{t_0} \to c_{t_0}(\hat\pi)`. Where this is above 0, :math:`\ell > B` for :math:`s` large. For one
length, with :math:`N_2 = n_{12} + n_{22}` and :math:`N_1 = n_{11} + n_{21}`, multiplying out gives

.. math::

    N_1 N_2 \, c = (N_1 + N_2)(n_{11} n_{22} - n_{12} n_{21}) ,

and :math:`n_{11} n_{22} > n_{12} n_{21}` is :math:`\hat p + \hat q < 1`.

(c) Then :math:`B = 0`, a chance of 1 for every gap, and that of a unit that moved is at most
:math:`F < 1` at any rates. Use (a). :math:`\blacksquare`

**Theorem 11.** (No limit to the number of peaks.) *For every* :math:`J` *there are visits of two states,
of* :math:`J + 1` *lengths of gap, with a best answer and at least* :math:`J + 1` *peaks. And there are
visits of two lengths with two different best answers.*

*Proof.* Let :math:`R = 10^4`. Over a gap of length 1 let four units stay in each state and one move each
way. Over each of the gaps :math:`R, R^2, \dots, R^J` let four stay in each state and none move. The data do
not change if the names of the states are exchanged, so at a given :math:`s` the function of :math:`\pi`,
strictly concave because of :math:`\log \pi + \log(1 - \pi)`, is highest at one half. So a peak of
:math:`h(s) = \ell(s, \tfrac12)` that is lower on both sides is a peak of :math:`\ell`. Now

.. math::

    h(s) = 2 \log \frac{1 - e^{-s}}{2} + 8 \sum_{j=0}^{J} \log \frac{1 + e^{-s R^j}}{2} , \qquad
    s \, h'(s) = \frac{2 s}{e^s - 1} - 8 \sum_{j=0}^{J} \frac{y_j}{1 + e^{y_j}} , \quad y_j = s R^j .

- *At* :math:`s = R^{-j}`, :math:`1 \le j \le J`: the first term is below 2, and the :math:`j`-th of the sum,
  with :math:`y_j = 1`, takes off :math:`8 / (1 + e) > 2.15`. So :math:`h` falls.
- *At* :math:`s = R^{-i - 1/2}`, :math:`0 \le i \le J`: the first term is at least :math:`2 - s \ge 1.99`. For
  :math:`j \le i`, :math:`y_j / (1 + e^{y_j}) \le y_j / 2`, and these :math:`y_j` are 0.01 and less by a factor
  of :math:`R` each: they add to less than 0.0051. For :math:`j > i`, :math:`y_j \ge 100`, and the rest is below
  :math:`10^{-40}`. So less than 0.05 is taken off, and :math:`h` rises.
- *For* :math:`s` *large* :math:`s h'(s)` is :math:`2 s e^{-s} - 8 s e^{-s}` and less by any factor: :math:`h`
  falls.

In the order of :math:`s` this is: rises at :math:`R^{-J-1/2}`, falls at :math:`R^{-J}`, and so on, rises at
:math:`R^{-1/2}`, falls in the end. So there are :math:`J + 1` places between a rise and a fall, with a peak of
the analytic function :math:`h` in each. As :math:`\hat\pi = \tfrac12` and :math:`c_1 = 8 - 2 > 0`, there is a best
answer by Theorem 10 (b).

For the second statement take the same units over the gap 1, and over one other gap :math:`\tau \ge 10^4` let 25
stay in each state. Let :math:`A(\tau)` be the highest value of :math:`h` over :math:`s \le s^* = 0.01` and
:math:`C(\tau)` that over :math:`s \ge s^*`; both are continuous in :math:`\tau`. At :math:`\tau = 10^4`,
:math:`A \ge h(10^{-6}) > -29.4`, and :math:`C \le 50 \log\{(1 + e^{-100}) / 2\} < -34.6`. As :math:`\tau \to
\infty`, :math:`C \ge h(1) > -40.1`, while for :math:`s \le \tau^{-1/2}` the first term of :math:`h` goes to
:math:`-\infty`, and for :math:`s` between that and :math:`s^*` it is at most :math:`2 \log 0.005 < -10.5` and the
last at most :math:`50 \log\{(1 + e^{-\sqrt\tau}) / 2\} \to -34.65...`: so in the end :math:`A < C`. For some
:math:`\tau` the two are equal. At :math:`s^*` :math:`h` rises, as above, so that :math:`C > h(s^*)`; then
:math:`A > h(s^*)` too, and the two are reached at different :math:`s`. :math:`C` is reached, as :math:`h` is above its
limit for large :math:`s`. :math:`\blacksquare`

So a climb can stop at a lower peak: that it reaches the best answer from any start is *false* for gaps of several
lengths. For gaps of one length it is true by Theorem 9, in the chances :math:`(p, q)`.

**Theorem 12.** (The fit in hand.) *Let* :math:`0 < s_0 < s_1 < \infty`, :math:`s_m` *the middle, and
let* :math:`F_t(s) = 1 - e^{-s t}`. *For every* :math:`\pi` *and every* :math:`s` *from* :math:`s_0` *to*
:math:`s_1`, :math:`\ell(s, \pi)` *is at most the larger of the two numbers, for* :math:`e = 0` *and* :math:`1`,

.. math::

    \max_\pi \Big\{ \sum_t (n_{12} + n_{21}) \Big[ \log F_t(s_m) + \frac{t \, (s_e - s_m)}{e^{s_m t} - 1} \Big] +
    N_{12} \log \pi + N_{21} \log(1 - \pi) + \sum_t n_{11} \log(1 - \pi F_t(s_e)) + \sum_t n_{22} \log(1 - (1 - \pi)
    F_t(s_e)) \Big\} ,

*with* :math:`N_{12}, N_{21}` *the moves over all lengths. For* :math:`s \ge s_0` *it is at most the same maximum with*
:math:`s_0` *for* :math:`s_e` *and 0 for the square bracket. For* :math:`s \le s_1` *it is at most that with*
:math:`F_t = 0` *in the last two sums and* :math:`\log F_t(s_1)` *for the bracket.*

*Proof.* Hold :math:`\pi`. :math:`\log F_t` is concave in :math:`s`, so it is at most its tangent at :math:`s_m`, the
bracket with :math:`s` for :math:`s_e`. :math:`\log(1 - \pi F_t) = \log\{(1 - \pi) + \pi e^{-s t}\}` is the log of a
sum of exponentials of linear functions of :math:`s`, so it is convex (Hölder's inequality), and at most its chord
between :math:`s_0` and :math:`s_1`; and so is :math:`\log(1 - (1 - \pi) F_t)`. With tangents and chords in their
places :math:`\ell` is linear in :math:`s`, and so at most the larger of its values at the two ends, where the chords
are the functions themselves. Take the highest over :math:`\pi` of each. The other two use that every chance of a move
rises with :math:`s` and every chance of a stay falls. :math:`\blacksquare`

The function of :math:`\pi` in the braces is concave. The code halves an interval that holds its highest point, by the
sign of the slope, and takes the height at which the tangents at the two ends meet, or the higher end, whichever is
more: no less than the highest. It covers :math:`[0, \infty]` with ranges of :math:`s` and halves those whose ceiling
is more than :math:`10^{-6}` above the fit, until none is left or it gives up. If none is left the fit is proven to be
within that of the best. The range without end is asked to be *below* the fit; and :math:`\ell` is continuous on the
others, which are closed. So there is a best answer. Rounding is allowed for by 100 units in the last place of the
number of units and the log-likelihood together: an estimate, not a bound proven step by step.

**Theorem 13.** (None.) *Let* :math:`0 < \hat\pi < 1`, :math:`S > 0` *and* :math:`\delta > 0` *with* :math:`0 < \hat\pi - \delta`
*and* :math:`\hat\pi + \delta < 1`, *and let* :math:`\bar c_t` *be the larger of* :math:`c_t(\hat\pi \pm \delta)`. *There is no
best answer if*

1. :math:`\bar c_{t_0} + \sum_{t > t_0} e^{-S (t - t_0)} \max(\bar c_t, 0) < 0`;
2. :math:`U(\pi) = N_{12} \log \pi + N_{21} \log(1 - \pi) + \sum_t n_{11} \log(1 - \pi F_t(S)) + \sum_t n_{22} \log(1 - (1 -
   \pi) F_t(S))` *is below* :math:`B` *at* :math:`\hat\pi \pm \delta`;
3. *ceilings of Theorem 12 are below* :math:`B` *over ranges that cover* :math:`0 \le s \le S`.

*Proof.* By Theorem 10 (a) it is enough that :math:`\ell < B` everywhere. For :math:`s \le S` this is 3. Let
:math:`s \ge S`. For :math:`|\pi - \hat\pi| \le \delta` the formula in the proof of Theorem 10 (b), with :math:`\pi` for
:math:`\hat\pi`, and :math:`\log(1 + x) \le x` give :math:`\ell \le G(\pi) + \sum_t q_t c_t(\pi)`, :math:`G(\pi) = N_1
\log(1 - \pi) + N_2 \log \pi \le B`. :math:`c_t` is convex in :math:`\pi`, so it is at most :math:`\bar c_t`, and the sum is at most
:math:`q_{t_0}` times the left side of 1. For the other :math:`\pi`, :math:`\ell \le U(\pi)` by Theorem 12. :math:`U` is
concave, and :math:`U(\hat\pi) \ge G(\hat\pi) = B`, as :math:`F_t \le 1`. A concave function that is below :math:`B` at
:math:`\hat\pi \pm \delta` and not at :math:`\hat\pi` is below it beyond them. :math:`\blacksquare`

Data that meet neither 10 (b), (c) nor 13, and for which no rates above :math:`B` were found, are left open. In 1 to 3 the
code asks for a margin of 100 units in the last place. Gaps whose lengths differ only by the last places of the
times of their visits (0.1 to 0.2 and 0.2 to 0.3) are taken as of one length, and where those places are not tiny
beside a gap nothing is said.

Healthy, ill and dead without recovery
--------------------------------------

Let :math:`\lambda` be the rate of leaving the first state, :math:`p` the share of those who go to the second, and :math:`\mu` the
rate of leaving that. (:math:`p = 1` if there is no way past the second.) With :math:`g = \int_0^t e^{-\lambda u - \mu (t - u)}
du`, a time :math:`t` after a unit was seen in the first state it is seen

- there with the chance :math:`e^{-\lambda t}`;
- in the second with :math:`p E`, :math:`E = \lambda g`;
- in the last with :math:`A = 1 - e^{-\lambda t} - p E = (1 - p) F + p G`, :math:`F = 1 - e^{-\lambda t}` and :math:`G` the chance
  that both times are over;
- entering the last at just that time with the density :math:`f = (1 - p) \lambda e^{-\lambda t} + p \lambda \mu g`;

and after it was seen in the second: there with :math:`e^{-\mu t}`, in the last with :math:`1 - e^{-\mu t}`, entering it then with
:math:`\mu e^{-\mu t}`.

When there is a best answer is in Theorems 7 and 8.

**Theorem 14.** (More than one peak.) *Let the only moves be from healthy to ill and from ill to dead, and let* :math:`n` *units be
seen healthy, and then only their deaths, at the known times* :math:`t_1, \dots, t_n` *later. There is a best answer. If*
:math:`\sum t_i^2 / n > 1.5 \, (\sum t_i / n)^2`, *there are at least two, equally good.*

*Proof.* The density :math:`\lambda \mu g` is that of the sum of two Exponentials, and does not change if :math:`\lambda` and
:math:`\mu` are exchanged. So if :math:`(\lambda, \mu)` is best, :math:`(\mu, \lambda)` is too, and it is enough that no best answer has
:math:`\lambda = \mu`. With :math:`\sigma = (\lambda + \mu) / 2` and :math:`h = (\lambda - \mu) / 2`,

.. math::

    \log(\lambda \mu g) = \log(\sigma^2 - h^2) - \sigma t + \log t + \log \frac{\sinh h t}{h t} .

At :math:`h = 0` the sum over the units is highest at :math:`\sigma = 2 n / \sum t_i`. In :math:`h` it is, near 0, that value and :math:`h^2
(\sum t_i^2 / 6 - n / \sigma^2)`, as :math:`\log(\sinh x / x) = x^2 / 6 - \dots` The bracket is above 0 exactly under the condition named.
Then no point with :math:`h = 0` is a peak.

That there is a best answer: the density of a sum is at most the highest of that of either time, so the
log-likelihood is bounded above by :math:`n \log \min(\lambda, \mu)` and goes to :math:`-\infty` as either rate goes to 0. If both go to infinity
every density goes to 0, by the last bound of Theorem 16. If :math:`\mu`
stays, or tends to a limit :math:`\nu` above 0, and :math:`\lambda \to \infty`, :math:`\ell` tends to :math:`\sum (\log \nu - \nu t_i)`, at most its
value at :math:`\nu^* = n / \sum t_i`. But at :math:`\mu = \nu^*` and :math:`\lambda` large

.. math::

    \log(\lambda \mu g) = \log \nu^* - \nu^* t - \log(1 - \nu^* / \lambda) + \log(1 - e^{-(\lambda - \nu^*) t}) ,

in which the third term is at least :math:`\nu^* / \lambda` and the last is less than that by any factor. So :math:`\ell` is above every such limit
at some finite rates, and the points as good as those are a closed and bounded set. :math:`\blacksquare`

The ages 1 and 7 are such data. The most peaks that visits to these states can have is *not known*. A climb can so end in either of
two; which, is by the start.

**Theorem 15.** (A box of finite values.) *Let* :math:`c = (\lambda_c, \mu_c, p_c)` *be the middle of a box in the parameters, with the half widths*
:math:`r_1, r_2, r_3`, *every chance that is asked for above 0 at* :math:`c`. *In the box* :math:`\ell` *is at most* :math:`\ell(c) + \sum_i
|\partial_i \ell(c)| \, r_i` *and, for each unit,*

1. *seen in the second state after the first:* :math:`t^2 (r_1 + r_2)^2 / 24`;
2. *in the last after the first:* :math:`\{ p_c (|g_\lambda| r_1^2 + |g_\mu| r_1 r_2) + r_3 \max |E - E_c| \} / A_c`;
3. *entering the last from the first at a known time:* :math:`\rho / f_c`, *with*

.. math::

    \rho = (1 - p_c + r_3) \tfrac12 |k''| r_1^2 + (p_c + r_3) \left( \tfrac12 |\phi_{\lambda\lambda}| r_1^2 + \tfrac12
    |\phi_{\mu\mu}| r_2^2 + |\phi_{\lambda\mu}| r_1 r_2 \right) + r_3 r_1 (|k'_c| + |\phi_{\lambda,c}|) + r_3 r_2 |\phi_{\mu,c}| ,

:math:`k = \lambda e^{-\lambda t}`, :math:`\phi = \lambda \mu g`, *and the second derivatives at their largest size in the box.*

*Proof.* The log of a chance lies below the tangent plane at :math:`c` where it is concave: :math:`-\lambda t`, :math:`-\mu t`, :math:`\log(1 -
e^{-\mu t})`, :math:`\log \lambda`, :math:`\log \mu`, :math:`\log p`. There is no remainder.

*In the second state:* :math:`\log(p \lambda g)`, and :math:`\log g = -\mu t + K_t(\lambda - \mu)`. By Taylor's formula and Lemma 1 (b) this is
above its tangent plane by at most :math:`\tfrac12 \cdot \tfrac{t^2}{12} (r_1 + r_2)^2`.

*In the last:* :math:`\log A \le \log A_c + (A - A_c) / A_c`. Write :math:`\Delta` for the change of a number from :math:`c`. In

.. math::

    A - A_c = -\Delta(e^{-\lambda t}) - p_c \Delta E - \Delta p \, E_c - \Delta p \, \Delta E

the first term is concave, at most its linear part. The third is linear. The last is at most :math:`r_3 \max |E - E_c|`. In the second, :math:`g` is
an integral of exponentials of linear functions, and convex: :math:`g \ge g_c + g_\lambda \Delta\lambda + g_\mu \Delta\mu`, the slopes at
:math:`c`. As :math:`\lambda \ge 0`, :math:`-p_c \lambda g \le -p_c (\lambda_c + \Delta\lambda)(g_c + g_\lambda \Delta\lambda + g_\mu
\Delta\mu)`, whose parts of the second order are at most :math:`p_c (|g_\lambda| r_1^2 + |g_\mu| r_1 r_2)`.

*At a known time:* :math:`\log f \le \log f_c + (f - f_c) / f_c`, and :math:`f = (1 - p) k + p \phi`. Taylor's formula for :math:`k` and for
:math:`\phi`, with :math:`1 - p \le 1 - p_c + r_3` and :math:`p \le p_c + r_3`, gives the first two parts of :math:`\rho`, and the products of
:math:`\Delta p` with the linear parts of :math:`k` and :math:`\phi` the others. :math:`\blacksquare`

The sizes used are: :math:`g` falls in both rates, so that in the box :math:`\lambda_0 g_1 \le E \le \lambda_1 g_0`, :math:`g_0` at the
lowest rates and :math:`g_1` at the highest; :math:`|k''| \le t (2 + \lambda_1 t) e^{-\lambda_0 t}`; and, as each derivative of
:math:`g` brings a factor of at most :math:`t` under the integral, :math:`|\phi_{\lambda\lambda}| \le \mu_1 (2 t + \lambda_1 t^2) g_0`, :math:`|\phi_{\mu\mu}|
\le \lambda_1 (2 t + \mu_1 t^2) g_0` and :math:`|\phi_{\lambda\mu}| \le (1 + \lambda_1 t)(1 + \mu_1 t) g_0`.

**Theorem 16.** (Any box.) *For* :math:`\lambda_0 \le \lambda \le \lambda_1`, :math:`\mu_0 \le \mu \le \mu_1`, :math:`p_0 \le p \le p_1`, *with ends
that can be 0 or infinite,*

1. :math:`e^{-\lambda t} \le e^{-\lambda_0 t}`, :math:`e^{-\mu t} \le e^{-\mu_0 t}`, :math:`1 - e^{-\mu t} \le 1 - e^{-\mu_1 t}`;
2. :math:`p E \le p_1 \min\{F(\lambda_1) - G(\lambda_0, \mu_0), \; \lambda_1 g(\lambda_0, \mu_0)\}`;
3. :math:`A \le (1 - p_0) F(\lambda_1) + p_0 G(\lambda_1, \mu_1)`;
4. :math:`v e^{-v t}`, *for* :math:`v` *from* :math:`v_0` *to* :math:`v_1`, *is at most its value at the point of that range nearest to*
   :math:`1 / t`;
5. *the density* :math:`\lambda \mu g` *is at most each of* :math:`\lambda_1 \mu_1 g(\lambda_0, \mu_0)`; *for any* :math:`0 < s < t` *with*
   :math:`\mu_0 s > 1`, :math:`\lambda_1 e^{-\lambda_0 (t - s)} + \mu_0 e^{-\mu_0 s}`, *and the same with the two rates exchanged; and, with*
   :math:`m = \min(\lambda_0, \mu_0)` *and* :math:`m t > 2`, :math:`\max(2 m, 4 m^2 t) e^{-m t}`.

*Proof.* :math:`F` and :math:`G` are chances that times are over, and rise with the rates. :math:`E = F - G`, and :math:`g` falls in both. :math:`A =
F - p (F - G)` falls in :math:`p` as :math:`G \le F`, and rises in both rates. :math:`v e^{-v t}` rises up to :math:`1 / t` and falls after.

The density of the sum :math:`X + Y` at :math:`t`, :math:`X` with the rate :math:`\lambda` and :math:`Y` with :math:`\mu`, is an integral over
:math:`Y`. Where :math:`Y < s`, :math:`X` is between :math:`t - s` and :math:`t`, where its density is at most :math:`\lambda_1 e^{-\lambda_0 (t -
s)}`, and the density of :math:`Y` integrates to at most 1. Where :math:`Y \ge s`, its density is at most :math:`\mu e^{-\mu s}`, which falls in
:math:`\mu` beyond :math:`1 / s`, and that of :math:`X` integrates to at most 1.

For the last let :math:`\lambda \ge \mu`; the density is :math:`\lambda \mu (e^{-\mu t} - e^{-\lambda t}) / (\lambda - \mu)`. If :math:`\lambda \ge 2
\mu`, :math:`\lambda / (\lambda - \mu) \le 2`, and it is at most :math:`2 \mu e^{-\mu t}`. If not, it is at most :math:`\lambda \mu t e^{-\mu t} \le 2
\mu^2 t e^{-\mu t}`. Both fall in :math:`\mu` for :math:`\mu t \ge 2`, and :math:`\mu \ge m`. :math:`\blacksquare`

The code covers all rates from 0 to infinity and all shares by boxes, takes the lower of the two ceilings for each, and halves those that are more than
:math:`10^{-6}` above the fit. If none is left, the fit is that near to the best; the boxes without end are asked to be below the fit, and the others
are closed, so that there is a best answer. Rounding is allowed for as in Theorem 12: an estimate. :math:`F - G`, :math:`G`
and :math:`A` are differences, which can be far smaller than the last place of 1: 16 such places are added to each before
its log is taken, and for the chance of the last state at the fit, as a share of it, to the allowance.

Constant hazards, some moves known only to lie between two times
----------------------------------------------------------------

Here each move of a unit is seen (into which state, and in which order), at a known time or in an interval :math:`(a, a + w]`; intervals of one
unit do not overlap. Rates are the same for every unit. For the states :math:`r` that are left let :math:`D_r` count the moves out of :math:`r`,
:math:`\pi_h` be the share of the way :math:`h` among the rates out of its state, and :math:`T_r` the least time that the units can together have spent
in :math:`r`.

**Theorem 17.** *(a) With* :math:`\Lambda_r = 0` *for a final state,*

.. math::

    \ell = \sum_h D_h \log \pi_h + \sum_r (D_r \log \Lambda_r - B_r \Lambda_r) + \sum_k K_{w_k}(\Lambda_{r_k} - \Lambda_{s_k}) ,

*the last sum over the intervals, each of a move from* :math:`r_k` *to* :math:`s_k`, *and* :math:`B_r` *numbers that the data give.*

*(b) If every* :math:`D_r > 0` *and every* :math:`T_r > 0` *there is a best answer.*

*(c) With the conditions of (b), and if every interval ends in a final state,* :math:`\ell` *has one peak, by Theorem 1. If some do not it can have more than
one: two best answers that are equally good are possible, with every* :math:`D_r > 0` *and* :math:`T_r > 0`.

*(d) In a box of the* :math:`\Lambda_r` *with the middle* :math:`c` *and the half widths* :math:`\rho_r` *the part after the first sum is at most its value at*
:math:`c`, *and* :math:`\sum_r |\partial_r| \rho_r`, *and* :math:`\sum_k (\rho_{r_k} + \rho_{s_k})^2 w_k^2 / 24`. *In any box it is at most* :math:`\sum_r
\max (D_r \log \Lambda_r - T_r \Lambda_r) + \sum_k \log w_k`, *each maximum over the box's range.*

*Proof.* (a) The chance of a history with given times is the product of the rates of the moves and of :math:`e^{-\Lambda_r}` to the power of the time spent
in each :math:`r`. With a move at :math:`a + v`, the time in :math:`r` ends, and that in :math:`s` begins, :math:`v` later than at :math:`a`: a factor
:math:`e^{-(\Lambda_r - \Lambda_s) v}`, to be integrated over :math:`v` from 0 to :math:`w`. As the intervals do not overlap each integral is by itself.

(d) The logs are concave and lie below their tangents. For :math:`K` use Taylor's formula and Lemma 1 (b); its argument changes by at most :math:`\rho_r +
\rho_s`. For any box: at every value of the unknown times the units spend at least :math:`T_r` in :math:`r`, so that the integral is at most
:math:`e^{-\sum \Lambda_r T_r} \prod w_k`.

(b) By (d) the likelihood goes to 0 as any :math:`\Lambda_r` goes to 0 or to infinity, and by Lemma 2 as any share of a move that was seen goes to 0.
A share of a move that was not seen is best at 0.

(c) Let units be known to be in the state 1 until :math:`\epsilon`, to have moved to 2 at a time not known between :math:`\epsilon` and :math:`t_i -
\epsilon`, and to have left 2 for a final state at :math:`t_i`. Each has the chance :math:`e^{-\epsilon (\Lambda_1 + \Lambda_2)}` times the density of
Theorem 14 at :math:`t_i - 2 \epsilon`, which does not change if :math:`\Lambda_1` and :math:`\Lambda_2` are exchanged. As in that proof, with :math:`\sigma`
the mean of the two and :math:`h` half their difference, :math:`\sigma = 2 n / \sum t_i` is best at :math:`h = 0`, and it is no peak if :math:`\sum (t_i -
2 \epsilon)^2 / 6 > n / \sigma^2`. For the times 1 and 7 and :math:`\epsilon = 0.01` that is :math:`49.68 / 6 > 8`. By (b) there is a best answer, so there are
two. :math:`\blacksquare`

The most peaks is *not known*, and that a climb gets to the best answer from any start is false. The code adds the difference of Lemma 2 for the shares to the
ceilings of (d) over boxes that cover all rates, as above, with the same estimate for rounding. Where some :math:`T_r` is 0 it is *not proven* whether there is a best
answer.

Units seen only because they reached a state in time
----------------------------------------------------

Now every time is known, and some units are in the data only because they reached a state :math:`r` within a time :math:`c_i` of their entry. The likelihood of such a
unit is divided by the chance of that. Rates are the same for every unit.

**Theorem 18.** *Let there be, for each such unit, one way alone from the state it entered in to* :math:`r`, *with no state on it that can be come back to. Let*
:math:`D_h` *count the moves* :math:`h` *and* :math:`N_h \le D_h` *the units of that kind on whose way* :math:`h` *is. Then* :math:`\ell` *is concave in the rates, and
there is a best answer if rates of 0 are allowed. If* :math:`D_h > N_h` *for every* :math:`h`, *it is the only one, and has no rate of 0.*

*Proof.* Let the way go through the states :math:`1, \dots, m` by moves with the rates :math:`q_1, \dots, q_m`. The chance is

.. math::

    q_1 \cdots q_m \, I(\Lambda) , \qquad I(\Lambda) = \int_{u \ge 0, \, \sum u_k \le c} e^{-\sum_k \Lambda_k u_k} \, du ,

:math:`\Lambda_k` the total rate out of the state :math:`k`, linear in the rates. The unit made each of these moves, so that the logs of the :math:`q` cancel, and

.. math::

    \ell = \sum_h (D_h - N_h) \log q_h - \sum_k \Lambda_k T_k - \sum_i \log I_i(\Lambda) .

:math:`\log I_i` is convex (Hölder's inequality), so :math:`\ell` is concave. For existence, note that :math:`I` is at least the integral over the cube with every
:math:`u_k \le c / m`, so that :math:`-\log I \le \sum_k \log\{\Lambda_k / (1 - e^{-\Lambda_k c / m})\}`, which grows only as a log. Every state in which a unit was has
:math:`T_k > 0`. So :math:`\ell \to -\infty` as any rate grows without end; and it is continuous on the rest, with the value :math:`-\infty` where a :math:`q_h` with
:math:`D_h > N_h` is 0. If all :math:`D_h > N_h`, such a point is not best, and the logs make :math:`\ell` strictly concave. :math:`\blacksquare`

So there is one peak, or a set of equally good points that is convex, and Theorems 5 and 6 of the first page bound a fit that is not at a rate of 0. That can be the best
one: for one move, seen in units that all had to make it within :math:`c`, :math:`\ell = -q \sum t_i - n \log\{(1 - e^{-q c}) / q\}`, whose slope at :math:`q = 0` is
:math:`n c / 2 - \sum t_i`. The best rate is above 0 exactly if the mean time is less than half of :math:`c`.

Causes with a shape each, and windows
-------------------------------------

Now the causes have lives of the families of the first page: with :math:`y` the log of the age, or the age, cause :math:`k` has :math:`z_k = b_k y + a_k`, the
density :math:`b_k \varphi_k(z_k)` in :math:`y` and the survival :math:`S_k(z_k)`, :math:`\log \varphi_k` strictly concave. (:math:`a` is minus the first page's.)
Some causes can have a given slope :math:`b_k`: an Exponential or a Rayleigh. A failure from cause :math:`k` at a known age has the chance :math:`f_k(y) \prod_{j \ne k}
S_j(y)`; a unit still running, :math:`\prod_j S_j(y)`; a failure from :math:`k` in a window :math:`(y_1, y_2]`

.. math::

    I_k = \int_{y_1}^{y_2} f_k(y) \prod_{j \ne k} S_j(y) \, dy ,

and one in a window from a cause not known, :math:`\prod_j S_j(y_1) - \prod_j S_j(y_2)`. No unit entered late. (A failure at a known
age from a cause not known is not in this list: SurPyval refuses such a row, and Theorems 19 and 20 are not about it.)

*The rows of the cause* :math:`k` *alone* are: its own failures, as they are, and every other unit as still running, at its known age, or at the age at which its window
opened.

**Theorem 19.** (Enough.) *There is a best answer if for each cause* :math:`k`

1. *with a given slope: some row alone knows its unit to have been running for some time, and there is a failure from* :math:`k`;
2. *with a slope of its own: a failure from* :math:`k` *is at a known age or in a window that opens after the start, and no one age is allowed by every row alone.*

*An age is allowed by a failure at that age, by a window that holds it or ends at it or starts at it, and by a unit still running that was so then or before.*

*Proof.* As every :math:`S_j` falls and is at most 1, :math:`I_k \le \{S_k(y_1) - S_k(y_2)\} \prod_{j \ne k} S_j(y_1)`, and the chance for a cause not known is at most
:math:`\prod_j S_j(y_1)`. So :math:`\ell \le \sum_k \ell_k(a_k, b_k)`, :math:`\ell_k` the log-likelihood of the rows alone. If the slope is given :math:`\ell_k \to
-\infty` at both ends of :math:`a_k`: the chance of a failure goes to 0 at one, that of having run at the other. If not, :math:`\ell_k` has one highest point, by
the first page (Theorem 2: its rows are not all of units found failed or still running). It is concave, so a set of points with :math:`\ell_k \ge v` is bounded: if not, it
would, with the highest point, hold a half line from there on which :math:`\ell_k` does not rise, and being concave and bounded below, is constant, and the highest point would
not be alone. And it stays away from :math:`b_k = 0`, where the density at a known age, and the chance of a window with two finite ends, go to 0. So it is closed. Each
:math:`\ell_k` is bounded above, so that the points with :math:`\ell \ge v` are in a product of such sets, closed and bounded, and :math:`\ell` is continuous.
:math:`\blacksquare`

For an Exponential or a Rayleigh it holds for units that entered late as well: each chance is divided by that of reaching the entry, which is again a product over the causes, and :math:`\ell_k` still goes to :math:`-\infty` at both ends if some unit was known
to run on for a while after its entry. With a slope of its own a late entry is not covered.

It holds for any number of causes. It is *not* needed: a cause can fail it, and the causes together have a best answer, where its law, to gather, would have to do so in
another cause's window. SurPyval says that there is none only by

**Theorem 20.** (None.) *There is no best answer if, for some cause* :math:`k` *with a slope of its own, one of these holds:*

1. *its failures at a known age are all at one age* :math:`\tau` *inside the support of every cause, every row alone allows* :math:`\tau`, *a window of a cause not known allows it, and no window
   of another cause opens at* :math:`\tau` *or later;*
2. *it has no failure at a known age, all its windows open at one age* :math:`\tau_0`, *and there is a* :math:`\tau > \tau_0` *that all its windows hold, and those of a cause not
   known, which open at* :math:`\tau_0` *or before, hold too, while every other unit was last known to be running, or had its window end, at* :math:`\tau_0` *or before;*
3. *all its failures were found at a first look, no cause is not known, every other cause's windows open after the start, and the rows alone have no best answer by the second
   part of the first page's Theorem 3 (the units found failed have a mean* :math:`y` *not above that of those still running), their ages not all one.*

*For an Exponential or a Rayleigh there is none if every failure is in a window that opens at the start, from this cause or from one not known, and no unit is known to have run.*

*Proof.* Hold the laws of the other causes, whatever they are.

1. Let :math:`b_k \to \infty` with :math:`z_k = 0` at :math:`\tau`. The density at :math:`\tau` grows without limit. The chance of every other row stays above some number
   above 0: at an age before :math:`\tau` :math:`S_k \to 1` and after it :math:`S_k \to 0`, at :math:`\tau` it stays as it is, between 0 and 1. A unit running, or failed from
   another cause, at :math:`\tau` or before keeps at least that. Another cause's window opens before :math:`\tau`, and keeps the part before. One of cause :math:`k`, or of a
   cause not known, that holds :math:`\tau`, or has it as an end, holds a share of the law that does not go to 0, and the others' survival there. So
   :math:`\ell \to \infty`.
2. Let the law of :math:`k` gather at :math:`\tau`, and then :math:`\tau \to \tau_0`. Its own windows' chances tend to :math:`\prod_{j \ne k} S_j(\tau_0)`, those of a cause not
   known to :math:`\prod_{j \ne k} S_j(y_1)`, and every other row's to what it would be without :math:`k`. No law of :math:`k` gives any row more. And every law gives its own windows less,
   as it has a chance outside them. So with the others held, whatever they are, there is no best law of :math:`k`, and so no best answer.
3. By the first page the rows alone of :math:`k` have the highest value :math:`v` as the law tends to one by which a share fails at the start and the rest never, and no law reaches it.
   As it does so, the chance of each failure from :math:`k` tends to that share, as :math:`S_j = 1` at the start; and of each other row to the rest of the share times what it is
   without :math:`k`, as every other window opens after the start. That is the product in the proof of Theorem 19 with equality: :math:`\ell \to v + \sum_{j \ne k} \ell'_j`, the last
   the log-likelihood without :math:`k`. No law of :math:`k` reaches it, by that bound on :math:`k`'s factor alone. So there is no best law of :math:`k`.

For the last: as the rate grows without end each row's chance tends to 1. :math:`\blacksquare`

*Late entries.* Parts 1 and 2, and the last line, hold for units that entered late too, at :math:`\tau_0` or before in part 2 and at :math:`\tau` or before in part 1. Each chance is then divided by
:math:`S_k(a) \prod_{j \ne k} S_j(a)`, with :math:`a` the entry. As :math:`S_k(\tau_0) / S_k(a) \le 1`, no law of :math:`k` gives a row more than the limit does, and at the limit :math:`S_k(a) = 1`. An Exponential or a
Rayleigh is taken from each unit's own entry: a failure in a window that opens there has a chance that tends to 1. Part 3 is not used with a late entry.

**Theorem 25.** (All the laws at once.) *Let no failure be at a known age, no unit have entered after the start, and every cause have failures of its own.*

1. *Let every law be a location and a slope on one axis* :math:`y` *(all of the age, or all of its logarithm). If there is an age* :math:`\tau` *inside every window, every unit still running was last
   known to be so before* :math:`\tau`, *and some unit was still running after the start or has a window that is not the whole axis, there is no best answer.*
2. *Let every law be one that can be moved: its family has, with any law of a life* :math:`T`, *those of* :math:`r T` *for all* :math:`r > 0`, *or those of* :math:`T + r` *for all* :math:`r`; *and by which every unit fails in the end. Let every window go from
   the start to the one age* :math:`\tau`, *inside the support, and every unit still running have been last known to be so at* :math:`\tau`. *If no unit is still running there is no best answer. If some are, there
   are best answers, with any shapes of the laws; so more than one, if some family has a parameter besides the one that moves it. (Of a Gompertz, the shapes that are not negative: with a negative one a share never fails.)*
3. *Let every window be from the one age* :math:`\sigma` *to the one age* :math:`\tau`, *and every unit still running have been last known to be so at* :math:`\tau`. *Let every law be one as in 2 that starts at*
   :math:`\sigma` *or later, or a location and a slope on some axis, which gives a chance to the ages before* :math:`\sigma`; *and let there be one of these. Then there is no best answer.*

*Proof.* 1. Let :math:`Y_k` be independent with the laws of a member :math:`\theta`. For :math:`s > 0` the lives :math:`Y_k' = \tau + s (Y_k - \tau)` have the laws of another member, :math:`\theta_s`, with
:math:`b_k' = b_k / s`. The map is the same for all causes and rises, so the first of the :math:`Y_k'` is of the same cause as the first of the :math:`Y_k`. As :math:`s \to 0` they all tend to :math:`\tau`. So
the chance under :math:`\theta_s` of a failure from :math:`k` in a window that holds :math:`\tau` inside tends to :math:`P_\theta(k \text{ is first})`, of one from a cause not known to 1, and of a unit running at an
age before :math:`\tau` to 1. Under :math:`\theta` itself none of these chances is higher than that limit, and that of the unit the theorem asks for is lower, as the laws have a density above 0 on the
whole axis. So :math:`\ell(\theta_s) > \ell(\theta)` for a small :math:`s`, and :math:`\theta` is not best, whatever it is.

2. Let :math:`p_k` be the chance that the first failure is from :math:`k` and by :math:`\tau`, and :math:`P = \sum p_k = 1 - \prod S_k(\tau) < 1`. With :math:`n_k` failures from :math:`k`, :math:`u` from a cause not known
   and :math:`m` units running,

   .. math::

       \ell = \sum_k n_k \log p_k + u \log P + m \log (1 - P) ,

   which over all :math:`p_k > 0` with :math:`P \le 1` is highest at :math:`P = 1 - m / n` and :math:`p_k` in proportion to :math:`n_k`, and nowhere else.

   *Any* :math:`p_k > 0` *with* :math:`P < 1` *are reached, whatever the shapes.* Hold the shapes, and let each law move from "never" to "at once". This lowers its :math:`S_k` at every age, continuously, from 1
   to 0. It raises :math:`p_k`, continuously, from 0 to 1 minus the sum that the other :math:`p_j` have when :math:`k` is at "at once", and it lowers every other :math:`p_j`. Begin with every law at "never", and in turn, over and over, move each
   to where :math:`p_k` is as asked. There is such a place: with :math:`k` at "at once" every other :math:`p_j` is at most what it was, so at most what is asked of it (as the next sentence says), and all units have failed
   by :math:`\tau`; so :math:`p_k` is at least 1 minus the sum asked of the others, which is more than is asked of :math:`k`. After its turn a :math:`p_k` can only be lowered by the others' turns, so no :math:`p_k` is ever above what is asked, and every move is in the one direction. And
   :math:`S_k(\tau) \ge \prod S_j(\tau) = 1 - P` is at least 1 minus the sum asked, above 0. So each law's place tends to a limit that is not "at once". By continuity the :math:`p_k` there are the limits of the
   :math:`p_k`, each of which was as asked after every turn of its own. So they are as asked.

   If :math:`m > 0` the highest point is one of these, for each choice of the shapes. If :math:`m = 0` it has :math:`P = 1`, which no member has, and members come as near to it as one likes.

3. Let :math:`P_0 > 0` be the chance that the first failure is before :math:`\sigma`, and :math:`p_k` now that it is from :math:`k` and between :math:`\sigma` and :math:`\tau`. Then :math:`\ell` is as in 2 with
   :math:`1 - P - P_0` in place of :math:`1 - P`. So it is below the highest value :math:`H` of 2: if :math:`m > 0` as :math:`P_0 > 0`, and if :math:`m = 0` as :math:`P < 1`. It comes as near to :math:`H` as one likes:
   take :math:`p_k` that are asked with a sum below 1. By 2 there are, whatever the slopes :math:`b`, places of the laws by which the first failure is from :math:`k` and *before* :math:`\tau` with the chance :math:`p_k`,
   and :math:`S_k(\tau)` is at least 1 minus the sum asked. So :math:`z_k` at :math:`\tau` stays below some number, and at :math:`\sigma` it is lower by :math:`b_k (y_\tau - y_\sigma)`. As the slopes of the laws that
   give a chance to the ages before :math:`\sigma` grow without end, that chance goes to 0, and so does :math:`P_0`. The chances between :math:`\sigma` and :math:`\tau` then tend to what was asked. :math:`\blacksquare`

**Theorem 26.** (Inside the last window.) *Let there be two causes,* :math:`k` *and* :math:`j`, *each with a law that has a density above 0 on its whole axis, no unit have entered after the start, and the family of*
:math:`k` *have laws that gather at any age inside the support, as those of a location and a slope do. Let all the failures of* :math:`k`, *and at least one, be in one window* :math:`(L, R]`, :math:`R` *finite, and every other unit be one of
these: failed from* :math:`j`, *or from a cause not known, in the same window; failed from* :math:`j` *at* :math:`L` *or before, at a known age or in a window; or last known to be running at* :math:`L` *or before. Then there is no best
answer.*

*Proof.* Take any laws, and let :math:`p` and :math:`q` be the chances of a failure in :math:`(L, R]` from :math:`k` and from :math:`j`. As :math:`p = \int_L^R f_k S_j` and :math:`S_j` falls, :math:`p < S_j(L)`. And
:math:`q = \int_L^R f_j S_k < S_j(L) - S_j(R)`, and :math:`p + q < S_j(L)`. Let all of :math:`k` be at one age :math:`t` in the window. Its chance is then :math:`S_j(t)`, that of :math:`j` is
:math:`S_j(L) - S_j(t)`, and that of a failure there from either is :math:`S_j(L)`.

If :math:`p < S_j(R)` take :math:`t` near :math:`R`: the first is above :math:`p`, and the second as near as one likes to :math:`S_j(L) - S_j(R) > q`. If :math:`p \ge S_j(R)` there is a :math:`t`
in :math:`(L, R]` with :math:`S_j(t) = p`, and the second is :math:`S_j(L) - p > q`; a slightly earlier :math:`t` leaves it above :math:`q` and makes the first higher than :math:`p`. The third is above
:math:`S_j(L) S_k(L) - S_j(R) S_k(R)`, what it was. Every row from :math:`L` or before had a factor :math:`S_k \le 1`, at the age or within the window, which is now 1. So no row loses, and those of :math:`k` gain. The
laws of :math:`k` that gather at :math:`t` give chances that tend to all these, so one of them is better: the rows in the window are higher by some margin, and so are those before, if they had any factor below 1. If they had none, or
the gathering law leaves them one, their loss goes to 0 while the gain does not. So the laws taken are not best, whatever they are. :math:`\blacksquare`

With two other causes that both failed in the window this does not hold as it stands: the share of each there need not be kept by one age :math:`t`.

*Supports that start at different ages.* The support of :math:`k` can start later than that of another cause, as a Weibull's does beside a Normal. Part 2 of Theorem 20 and Theorem 26 then hold with every window that opens before the
support of :math:`k` read from its start on, and with units that entered by then: :math:`k` has no chance before, and what the window of another cause, or of a cause not known, has before does not depend on the law of :math:`k`.

*A law that gathers inside a window.* Where a cause alone has no best law and nothing is proven of the causes together, a fit in which that law, but for a thousandth, lies inside one window that holds all its failures is not
taken for an answer. This is a rule, and not a theorem.

*Near a limit.* Let every unit have been found failed, in windows that end and of which any two are the same or do not meet, and none have entered after the start. Let :math:`N_w` of the :math:`n` units be in the window
:math:`w`, and :math:`n_{wk}` of them known to have failed from :math:`k`, :math:`K_w = \sum_k n_{wk}`. The chances :math:`P_w` of the windows have a sum below 1 under every member, and a known cause has a share of :math:`P_w`, the shares with the sum 1. So :math:`\ell` is below

.. math::

    \sum_w \left\{ N_w \log \frac{N_w}{n} + \sum_k n_{wk} \log \frac{n_{wk}}{K_w} \right\} .

A search that comes to that number has not found a best answer: it is on its way to a limit.

*Not proven*: data that meet none of these theorems.

**Theorem 21.** (The ratio of the slopes held.) *Let there be two causes, no window of a cause not known, and* :math:`b_2 = \rho b_1` *with a given* :math:`\rho > 0`, *or both slopes given.
Then* :math:`\ell` *is concave in the parameters that are left.*

*Proof.* A failure at a known age adds :math:`\log b_k + \log \varphi_k(z_k) + \log S_j(z_j)`, and a unit running :math:`\sum \log S_j(z_j)`, each concave of linear functions. In
:math:`I_k` put :math:`z = z_k`; then :math:`z_j = a_j + (b_j / b_k)(z - a_k)`, and

.. math::

    I_k = \int_{a_k + b_k y_1}^{a_k + b_k y_2} \varphi_k(z) \, S_j\{a_j + (b_j / b_k)(z - a_k)\} \, dz .

With the ratio held the log of the function under the integral is concave in the parameters and :math:`z` together, and the ends are linear in the parameters. The proof of Lemma 1
of the first page then holds word for word, with this function in place of :math:`\varphi`: at the point halfway between two parameter values, and at :math:`(z + T(z)) / 2`, it is
at least the geometric mean of its two values. (This is a theorem of Prékopa's.) :math:`\blacksquare`

So for two causes of given slopes there is one peak. With slopes that are free it is *not known* how many peaks there can be.

**Theorem 22.** (A range of ratios.) *Let* :math:`\rho_0 \le b_j / b_k \le \rho_1`. *For* :math:`y_1 \le y \le y_2`

.. math::

    z_j(y) &\ge a_j + (b_j - \rho_0 b_k) y_1 + \rho_0 b_k y , \\
    z_j(y) &\ge a_j + (b_j - \rho_1 b_k) y_2 + \rho_1 b_k y ,

*and with either of the right sides in place of* :math:`z_j` *in every window,* :math:`\ell` *becomes a function* :math:`U \ge \ell` *that is concave in the parameters. For any* :math:`\nu
\ge 0`, :math:`U + \nu (b_j - \rho_0 b_k)` *and* :math:`U + \nu (\rho_1 b_k - b_j)` *are concave and at least* :math:`\ell` *where the ratio is in the range.*

*Proof.* The two say that :math:`(b_j - \rho_0 b_k)(y - y_1) \ge 0` and :math:`(\rho_1 b_k - b_j)(y_2 - y) \ge 0`. :math:`S_j` falls, so the integrals are no smaller. With :math:`b_k y = z -
a_k` the right sides are linear in the parameters and :math:`z`, and the proof of Theorem 21 applies. What is added is linear, and not below 0 in the range. :math:`\blacksquare`

Where a window opens at the start, :math:`y_1 = -\infty`, or :math:`\rho_1 = \infty`, the code puts 1 for :math:`S_j`, or uses the other bound. For each window it takes the one of
the two that is lower at the first point looked at, and keeps to it for the range, so that :math:`U` is one concave function. It finds the highest point of :math:`U` in the range,
with :math:`\nu` the multiplier there, and bounds :math:`U + \nu(\dots)` from above by Theorem 6 of the first page. Ranges that cover all ratios from 0 to infinity prove a fit whose
log-likelihood is at most :math:`10^{-6}` below every one of these numbers, if there is a best answer. But next to the fit that would need ranges without end, as :math:`U` is above :math:`\ell` by some multiple of the
width of the range, and :math:`\ell` below its peak only by the square of the distance. So

**Theorem 23.** (Next to the fit.) *Let* :math:`\theta = \theta_0 + S u`, *and let* :math:`Q` *be the box of all* :math:`u` *with every* :math:`|u_i| \le R`. *For a window let* :math:`g(y; \theta)` *be
the log of the function under its integral over* :math:`y`, *but for* :math:`\log b_k`, *and let* :math:`M(y)` *be at least the size of the change of* :math:`g` *from* :math:`\theta_0` *in* :math:`Q`,
:math:`e(y)` *a vector field at least as large, along each* :math:`v`, *as the change of its slope* :math:`v^{\mathsf T} g'` *there. Then in* :math:`Q` *minus the second derivative of the log
of the integral is, along* :math:`v`, *at least*

.. math::

    \frac{\int \min_Q (-v^{\mathsf T} g'' v) \, e^{g_0 - M}}{\int e^{g_0 + M}} - \frac{\int \left\{ (1 + \kappa) (v^{\mathsf T} (g_0' - m))^2 + (1 + 1 / \kappa) (v^{\mathsf T} e)^2 \right\}
    e^{g_0 + M}}{\int e^{g_0 - M}}

*for any* :math:`\kappa > 0` *and any vector* :math:`m` *that does not depend on* :math:`y`, *with* :math:`g_0 = g(\cdot; \theta_0)`.

*Proof.* The second derivative of :math:`\log \int e^g` is :math:`E(g'') + \mathrm{Cov}(g')`, for :math:`y` with the density proportional to :math:`e^g`. In :math:`Q` that density is between
:math:`e^{g_0 - M} / \int e^{g_0 + M}` and :math:`e^{g_0 + M} / \int e^{g_0 - M}`. As :math:`g` is concave in the parameters, :math:`-v^{\mathsf T} g'' v \ge 0`, and its mean is at least the first
fraction. The variance of :math:`v^{\mathsf T} g'` is at most the mean of :math:`(v^{\mathsf T}(g' - m))^2`, and :math:`(A + B)^2 \le (1 + \kappa) A^2 + (1 + 1 / \kappa) B^2`.
:math:`\blacksquare`

For the changes: :math:`z` changes in :math:`Q` by at most :math:`d(y) = R \sum_i |\partial z / \partial u_i|`. A concave :math:`h(z)` then changes by at most the larger of :math:`|h'(z)| d` and
:math:`h(z) - \min h(z \pm d)`, and :math:`h'`, which falls, by at most the larger of its changes at :math:`z \pm d`. For each of the laws :math:`-h''` is, over an interval, least at one of the
ends: it is constant, rises, or rises and then falls. (For the survival of a Normal it rises.) The change of the slope is that of two such terms, and the square of a sum of two is at most twice the sum of the
squares. To these the code adds the rows that are not windows, and the :math:`\log b_k` of every failure, whose second derivative is least at the largest :math:`b_k` in the box.

If the sum is positive definite for some :math:`R`, :math:`\ell` is concave in :math:`Q`, and Theorem 6 of the first page, with its points in :math:`Q`, bounds it there. Outside of :math:`Q` one of
the :math:`2 d` conditions :math:`\pm u_i \ge R` holds. So where the highest point of :math:`U` over a range is in :math:`Q`, the code bounds :math:`U` in each of those half spaces in its place, by
one more multiplier. All these numbers, of what is outside of :math:`Q`, are asked to be *below* the fit. So what is as good as the fit is in :math:`Q`, which is closed and bounded and in which every slope is above 0:
there is a best answer, and the fit is below it by no more than the ceiling in :math:`Q`.

*What rests on a computation.* The integrals are taken by quadrature, and are taken to be right to :math:`10^{-10}` of themselves, for each window: an estimate, which holds near the fit and not at every
parameter value (far off, where the other cause has ended all but every life before the window's own law starts, they can be worse), and which is added to the ceiling.
So are the ends beyond which an integral is cut, where less than :math:`e^{-40}` of it is left, the rounding of the matrix, and the integrals of the bounds of Theorem 23, whose functions have corners, and to which no error is added. These are not proven step by step.

*Covariates* that act on :math:`z_k` linearly (proportional hazards of a Weibull, accelerated life, proportional odds of a LogLogistic) change nothing in Theorems 21 to 23: :math:`a_k` is a linear function of
the parameters for each row.

Visits, with a distribution for each move
-----------------------------------------

Where every state left has *one* way out, into a final state, the units in it are lives known only to have ended between two visits, or not to have ended by the last. The likelihood is the product of those
of these lives, one factor for each state, and everything is on the first page (on the clock that runs on from the start, a unit first seen after it adds a window: a late entry).

Where a state is left by several ways, all into final states, on the clock that starts at the entry into the state, the rows are those of Theorems 19 to 23. A move at a known time and one between two visits have the
same form there. With constant hazards Theorem 5 holds, whichever the clock.

States recorded wrongly
-----------------------

Now each visit records a state that need not be the true one. The parameters are the rates, the chances :math:`e_{ab}` that a unit in :math:`a` is recorded as :math:`b`, and the chances of the
first states; those not allowed are 0.

**Theorem 24.** (Every peak twice.) *Let* :math:`r` *and* :math:`o` *be two states such that, with their names exchanged everywhere (in the moves that are allowed, in what a true state can be recorded as, in the
first states, and in which parameters are given or shared), the model is the same. For any parameters* :math:`\theta` *let* :math:`\theta'` *be those with the rates into and out of* :math:`r` *and* :math:`o`,
*the rows* :math:`e_{r \cdot}` *and* :math:`e_{o \cdot}` *and the first chances of the two exchanged. Then* :math:`\ell(\theta') = \ell(\theta)`. *So* :math:`\theta'` *is a peak if* :math:`\theta` *is, equally
high, and is another unless the two true states are alike in everything:* :math:`\theta' = \theta`.

*Proof.* The chance of what was recorded is a sum over all true histories. Exchange :math:`r` and :math:`o` in each history: this is one-to-one, and by the definition of :math:`\theta'` the term of a history under
:math:`\theta` is that of the exchanged one under :math:`\theta'`. The records are not changed. The exchange is linear in the rates and chances and is its own inverse, so it takes a neighbourhood of
:math:`\theta` to one of :math:`\theta'`. :math:`\blacksquare`

*In words*: the data cannot say which of the two hidden states has which name. "One best answer" can then only mean one pair, and the pair is told apart by a rule from outside the data. The rule here is that a state is
mostly recorded as itself. Of a pair in which each of the two states is mostly recorded as the other, SurPyval gives the other member. With more pairs of such states each doubles the number.

There can be other peaks besides: with no wrong records allowed Theorem 11 applies, and it is the edge of this model. A climb need not get to the best.

*When there is a best answer is not proven.* The chances :math:`e_{ab}` and the first chances are in a closed and bounded set, 0 and 1 included, and every chance of a record is at most 1. So the only edge that is
not a member is a rate that grows without end. No condition on the data is known here that rules it out. Nor is any ceiling proven: a fit is found from several starts, and says "not proven".

What is not proven
------------------

- *Covariates with a window or a gap whose way out is not known*, and rates that change within a gap in which a unit moved: anything.
- *Any states seen at visits, with a way back*, other than two: whether there is a best answer, and the fit, unless the shares seen are reached (Theorem 6). Three states that lead round in a circle can have peaks without end on
  three units: Theorem 4 of the page on the number of peaks. *No way back*, where a state was seen at no later visit and Theorem 8
  does not apply; and more than one state on the way to the last: a ceiling, unless Theorem 6 gives it. *With covariates*, unless every move ends in a final state: a ceiling, or that there is a best answer.
- *Moves between two times*: whether there is a best answer where the units can have spent no time in some state; with covariates or shapes, where such a move leads into a state that is left: anything.
- *Units seen only because they reached a state*, by several ways, with covariates, shapes, or moves at times not known: anything.
- *Three causes or more with a shape each, and windows*: a ceiling. *With a cause not known, or a late entry*: a ceiling.
- *States recorded wrongly*: when there is a best answer; a ceiling.
- The most peaks that the likelihood can have for healthy, ill and dead; for moves between two times; and for two causes with a shape each.
