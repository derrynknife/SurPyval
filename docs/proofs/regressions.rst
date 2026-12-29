:orphan:

Proofs for the Parametric Regressions
=====================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 13, 14
and 15; Lemmas 3, 4, 5 and 7. In Lean with limits: Corollary 1 (left out: the table of
examples after it; the two kinds of way out in words, after the Definition); Theorem 8
(left out: a coefficient held at a value); Theorem 11 (left out: that a linear programme
gives ``F``); Theorem 16 (left out: the two numbers -51.283 and -51.256: Lean shows that
the one is below the other, at ``a = 4``, ``b = 0.025``, ``γ = 0.34`` and not at the
page's place); Lemma 6 (left out: the table: the bounds ``M`` of the fourth derivatives;
the rounding of the table's own numbers). Everything else is worked out here, and Lean
has not checked it, also where this page calls it proven. :doc:`/What Is Proven` says
what the difference is.

.. (the end of what Lean has)

This page proves, for the parametric regressions without truncation, the four
statements of :doc:`/Proofs That a Fit Has a Solution`: when there is a best
answer, whether it is the only one, whether a climb gets to it, and that the fit
in hand is it. That page is called *the first page* here. Its notation is kept:
:math:`y` is the log of the age, or the age itself; :math:`\varphi`,
:math:`\Phi` and :math:`h = \log \varphi` belong to the law of :math:`W`; row
:math:`i` has the weight :math:`n_i > 0` and says that its unit failed between
:math:`l_i` and :math:`r_i`, equal for an exact failure; and rows that say
nothing are left out. Its Lemmas 1 and 2 are used by name.

Row :math:`i` also has a list of covariates :math:`x_i`. Throughout:

  **(R)** *no mix of the covariates is the same number at every row, but the
  mix with every factor 0.*

A covariate that breaks (R) is left out of a fit (its coefficient is ``nan``).

Throughout, too, the covariates act through :math:`e^{\beta' x}`, each coefficient can be
any number unless it is said to be held, and what is maximised is the likelihood itself.
Nothing here is about a fit with a penalty, with bounds on its coefficients or with another
function of the covariates: such a fit can have a best answer where the likelihood here has
none, and ``model.maximum_check()`` says "not known" of it.

.. contents::
   :local:
   :depth: 1

Part 1. Weibull, LogNormal and LogLogistic, and their like
----------------------------------------------------------

An accelerated failure time model multiplies the age by :math:`e^{\beta' x}`, so
it adds :math:`\beta' x` to the log age. With :math:`b = 1/\sigma`,
:math:`a = \mu/\sigma` and :math:`\gamma = b \beta`,

.. math::

    W = b y + \gamma' x - a .

.. list-table:: The models of this part
   :header-rows: 1
   :widths: 46 26 28

   * - Model
     - :math:`h(w)`
     - :math:`\gamma`
   * - ``WeibullAFT``; ``WeibullPH``, ``GumbelPH``, ``PH(DiscreteWeibull)``
     - :math:`w - e^w`
     - :math:`b \beta`; :math:`\beta`
   * - ``LogNormalAFT``
     - :math:`-w^2/2`, and a constant
     - :math:`b \beta`
   * - ``AFT(LogLogistic)``; ``PO(LogLogistic)``, ``LogisticPO``
     - :math:`w - 2 \log(1 + e^w)`
     - :math:`b \beta`; :math:`-\beta`

(For ``WeibullPH``: :math:`H = e^{\beta' x} (t/\alpha)^b`, and :math:`\log H =
b y - b \log \alpha + \beta' x` has the density :math:`e^{w - e^w}`. For the
odds, :math:`\log(F / (1 - F)) = b y - a - \beta' x`. A count :math:`k` of a
DiscreteWeibull is a range, as on the first page.) In each case the model's own
parameters are one-to-one with :math:`\theta = (b, a, \gamma)`, :math:`b > 0`,
and smooth both ways. But for a constant,

.. math::

    \ell(\theta) = \sum_{\text{exact}} n_i \left[ \log b + h(W_i) \right]
    + \sum_{\text{ranges}} n_i \log \left[ \Phi(W_i(r_i)) - \Phi(W_i(l_i))
    \right] ,

with :math:`W_i(t) = b t + \gamma' x_i - a`.

**Definition.** *A* way out *is a list* :math:`(s, \alpha, c) \ne 0` *with*
:math:`s \ge 0` *such that* :math:`D_i(t) = s t + c' x_i - \alpha` *has*
:math:`D_i(y_i) = 0` *at every exact failure and, at every other row,*
:math:`D_i(l_i) \le 0` *and* :math:`D_i(r_i) \ge 0` *where these ends are
finite.*

It is a direction in which to move :math:`(b, a, \gamma)`; :math:`D_i` is how
:math:`W_i` then moves. There are two kinds, and they are what one looks for in
data:

- :math:`s > 0`. *The law closes in.* Divide by :math:`s`: the times
  :math:`t_i = (\alpha - c' x_i)/s`, a constant and a mix of the covariates, have
  :math:`l_i \le t_i \le r_i` at every row. So the covariates and one law explain
  every row, as where each of two groups has one failure age.
- :math:`s = 0`. *The covariates separate the units.* Some mix
  :math:`c' x - \alpha`, not 0 at every row, is 0 at every exact failure and at
  every range with two finite ends, at most 0 at every running unit and at least
  0 at every unit found failed. A group in which nobody failed does this, with
  :math:`-1` in that group and 0 elsewhere.

**Theorem 1.** (Existence.) *Suppose that some row is an exact failure or a range
with two finite ends, and (R). Then* :math:`\ell` *has a highest point if and
only if there is no way out.*

*Proof that there is none with a way out.* From any :math:`\theta` go to
:math:`\theta + \tau (s, \alpha, c)`, :math:`\tau > 0`. Then :math:`b` does not
fall. At an exact failure :math:`W_i` stays and :math:`\log b` rises or stays. At
a range the lower end does not rise and the upper does not fall, so it loses no
chance. Suppose that no row gains. A finite end that moves gains, so
:math:`D_i = 0` at every finite end. If there is an exact failure,
:math:`s = 0`, as :math:`\log b` gains otherwise; if there is a range with two
finite ends, :math:`D_i = 0` at both gives :math:`s = 0`. Then
:math:`c' x_i = \alpha` at every row, as every row has a finite end. By (R)
:math:`c = 0`, so :math:`\alpha = 0`: not a way out. So some row gains, and
:math:`\theta` is not the highest point.

*Proof that there is one without.* As on the first page it is enough that
:math:`\ell \to -\infty` along part of any sequence :math:`\theta_k` that leaves
every closed and bounded part of :math:`b > 0`. Let :math:`M` be the largest value
of :math:`\varphi` and :math:`N` the weight of the exact failures. An exact
failure adds at most :math:`n_i (\log b_k + \log M)`, any other row at most 0.

- *A part with* :math:`b_k \to 0`. An exact failure adds
  :math:`-\infty` in the limit; a range with two finite ends has a chance of at
  most :math:`M b_k (r_i - l_i) \to 0`. There is one or the other, and nothing
  else grows.
- *Otherwise* :math:`b_k` stays above some positive number from some :math:`k`
  on, so :math:`\rho_k = |\theta_k| \to \infty`. Go to a part on which
  :math:`\theta_k / \rho_k` tends to some :math:`(s, \alpha, c)`. It has length 1
  and :math:`s \ge 0`. It is not a way out, so one row breaks the rules by some
  :math:`2 \delta > 0`. If that is an exact failure, :math:`|W_i| \ge \delta
  \rho_k` from some :math:`k` on, and by Lemma 2 it adds at most
  :math:`n_i (\log b_k + \log A - B \delta \rho_k)`. If it is a range, either its
  lower end is above :math:`\delta \rho_k` or its upper end below
  :math:`-\delta \rho_k`, and by Lemma 2 it adds at most
  :math:`n_i (\log(2A/B) - B \delta \rho_k)`. The others add at most
  :math:`N (\log b_k + |\log M|)`, and :math:`b_k \le \rho_k`. A line beats a
  logarithm: :math:`\ell \to -\infty`. :math:`\blacksquare`

**Theorem 2.** (One best answer.) :math:`\ell` *is concave. Under the condition of
Theorem 1 with no way out it is strictly concave: the highest point is the only
one, and the only point whose slope is zero.*

*Proof.* Each term is a concave function of numbers linear in :math:`\theta`
(Lemma 1 for the ranges). Suppose the value halfway between two points is the
mean of their values, and let :math:`(s, \alpha, c)` be their difference, taken
with the sign that makes :math:`s \ge 0`. By the strictness in Lemma 1 and of
:math:`h` and :math:`\log b`, :math:`D_i = 0` at every finite end. If the
difference is not 0 that is a way out. So the two points are the same. The rest is
as in Theorem 1 of the first page. :math:`\blacksquare`

**Theorem 3.** (Every unit looked at once.) *Suppose that every row is a unit found
failed or one still running, and (R). If there is a way out,* :math:`\ell` *has no
single highest point. If there is none, the likelihood of the flat laws,*
:math:`\ell(0, a, \gamma)`, *has one highest point* :math:`(a_0, \gamma_0)`, *and*
:math:`\ell` *has a single highest point with* :math:`b > 0` *if and only if its
slope in* :math:`b` *there,*

.. math::

    S = \sum_{\text{failed}} n_i r_i \frac{\varphi(w_i)}{\Phi(w_i)}
    - \sum_{\text{running}} n_i l_i \frac{\varphi(w_i)}{1 - \Phi(w_i)} ,
    \qquad w_i = \gamma_0' x_i - a_0 ,

*is above 0.*

*Proof.* Along a way out no row loses. If one gains no point is the highest, and
if none does :math:`\ell` is level along it. Let there be no way out. The formula
for :math:`\ell` holds for every :math:`b`, also :math:`b \le 0`, and there
:math:`\ell` is smooth and, by the proof of Theorem 2, strictly concave: a
difference of two points with every :math:`D_i = 0` is, with one of the two signs,
a way out. Take a sequence with :math:`b_k \ge 0` and :math:`|\theta_k| \to
\infty`. The second case above gives :math:`\ell \to -\infty`, without its
logarithms. So :math:`\ell` has a highest point on :math:`b \ge 0`, and one on
:math:`b = 0`, the latter single by strictness. The slope of :math:`\ell` at
:math:`(0, a_0, \gamma_0)` is 0 but in :math:`b`, where it is :math:`S`. If
:math:`S > 0` the highest point on :math:`b \ge 0` is not on :math:`b = 0`. If
:math:`S \le 0`, a strictly concave function is below its tangent plane:
:math:`\ell(\theta) < \ell(0, a_0, \gamma_0) + S b \le \ell(0, a_0, \gamma_0)` for
:math:`b > 0`, and that value is approached and not reached.
:math:`\blacksquare`

**Corollary 1.** (Units in groups.) *Let every row be a unit found failed or one still running, and let the
covariates say only to which of some groups a unit belongs. Let group* :math:`g` *have the weight* :math:`F_g` *found
failed, at the mean* :math:`\bar u_g` *of* :math:`y`, *and* :math:`R_g` *still running, at the mean*
:math:`\bar v_g`, *and* :math:`N_g = F_g + R_g`. *There is a single highest point if and only if*

1. *every group has units of both kinds;*
2. *in some group a unit was found failed at an earlier age than another was still running;*
3. :math:`S = \sum_g N_g \, \varphi(w_g) \, (\bar u_g - \bar v_g) > 0`, *where* :math:`\Phi(w_g) = F_g / N_g`.

*Proof.* Each group has a constant of its own, so a direction is an :math:`s \ge 0` and one number :math:`d_g` for each group, with
:math:`D_i(t) = s t + d_g`. With :math:`s = 0` it is a way out if :math:`d_g \ge 0` where some unit was found failed and
:math:`d_g \le 0` where some was running, not all 0: there is one exactly if 1 fails. With :math:`s > 0` it is one if the time
:math:`-d_g / s` is, in every group, not before the latest age at which a unit was running and not after the earliest at which one
was found failed: given 1, there is one exactly if 2 fails. The flat laws give group :math:`g` a chance :math:`\Phi(w_g)` of its
own, and the best is :math:`F_g / N_g`. So :math:`F_g \varphi(w_g) / \Phi(w_g) = R_g \varphi(w_g) / (1 - \Phi(w_g)) = N_g
\varphi(w_g)`, and :math:`S` of Theorem 3 is the sum in 3. :math:`\blacksquare`

(For the Weibull :math:`N_g \varphi(w_g) = R_g \log(N_g / R_g)`, and for the odds :math:`F_g R_g / N_g`.)

**None of the three conditions of Corollary 1 can go, and no comparison of all units at once can stand for the last.** Two groups A
and B show it, for each law on the log of the age. The numbers are ages, and "x 10" stands for ten units.

.. list-table::
   :header-rows: 1
   :widths: 27 27 46

   * - A
     - B
     - What there is
   * - failed by 5; running at 3
     - failed by 9; running at 8
     - No best answer. Only 2 fails: the ages 4 in A and 8.5 in B explain every row. Yet :math:`S > 0`, as in each group the one
       found failed was older.
   * - failed by 2 and 5; running at 3
     - running at 4
     - No best answer: 1 fails, as nobody in B was found failed. In A alone 2 and 3 hold.
   * - failed by 2; running at 3
     - failed by 2; running at 3
     - No best answer. Only 3 fails: in each group the one found failed was younger.
   * - failed by 2 and 4; running at 3 (x 10)
     - failed by 20 (x 5) and 40 (x 5); running at 30
     - No best answer: :math:`2 \cdot 4 < 3^2` and :math:`20 \cdot 40 < 30^2`, so both terms of :math:`S` are below 0. *But over all units
       those found failed have the higher mean log age,* 2.96 to 1.31.
   * - failed by 2 and 5; running at 3
     - failed by 20 and 50; running at 30 (x 10)
     - One best answer: :math:`2 \cdot 5 > 3^2` and :math:`20 \cdot 50 > 30^2`, and 2 failed before 3. *But over all units those found failed
       have the lower mean log age,* 2.30 to 3.19.
   * - failed by 2 and 5; running at 30 (x 10)
     - failed by 20 and 50; running at 3
     - No best answer: 1 and 2 hold, and :math:`S < 0` (-1.51, -4.18 and -2.18 for the Weibull, the LogNormal and the LogLogistic). *These are the units of the row above, in other groups.* So whatever is worked out from
       all units at once, without their groups, is the same for both.

*Units looked at at an age that the covariates give.* Where all units of each group are looked at at one age of the group's own, or
the (log) age is any other mix of a constant and the covariates, that age explains every row. So there is never a single best answer, however many units there are: the age
and the covariates cannot be told apart.

**Theorem 4.** (Convergence.) *Where Theorem 1 gives a highest point, a climb gets
to it from any start with* :math:`b > 0`; *where Theorem 3 does, from any start
above* :math:`\ell(0, a_0, \gamma_0)`. *So does one in the model's own
parameters.*

*Proof.* The points as good as the start are a closed and bounded set inside
:math:`b > 0`, by the proofs of Theorems 1 and 3, and only one point has a slope of
zero. The proof of Theorem 4 of the first page uses nothing else, and not the
number of parameters. :math:`\blacksquare`

**Theorem 5.** (The fit in hand.) *Let* :math:`\theta_0, \dots, \theta_{d}` *be*
:math:`d + 1` *points, d the number of parameters, whose slopes* :math:`g_j` *have*
:math:`\sum_j c_j g_j = 0` *with* :math:`c_j \ge 0` *and* :math:`\sum_j c_j = 1`.
*Then* :math:`\ell(\theta) \le \sum_j c_j [\ell(\theta_j) - g_j' \theta_j]` *for
every* :math:`\theta` *with* :math:`b > 0`.

*Proof.* That of Theorem 5 of the first page. :math:`\blacksquare`

Theorem 6 of the first page, which is for any number of parameters, then allows for the
rounding of the slopes. *Not proven,* as there: that each slope is computed to within the
error that it allows for.

**With the spread known.** ``ExponentialPH`` and ``ExponentialAFT`` have
:math:`b = 1`, ``PH(Rayleigh)`` and ``AFT(Rayleigh)`` :math:`b = 2`, with the
Weibull's :math:`h`; ``PH(Geometric)`` is an Exponential in ranges. So is any model
above with its spread held.

**Theorem 6.** *With* :math:`b` *known and (R),* :math:`\ell` *is strictly concave
in* :math:`(a, \gamma)` *and has a highest point if and only if there is no way out
with* :math:`s = 0`. *It is then the only one, and a climb gets to it from any start.*

*Proof.* The proofs of Theorems 1, 2 and 4 with :math:`s = 0` throughout. The case
:math:`b_k \to 0` does not arise, so that no exact failure or range with two finite
ends is needed. A :math:`(\alpha, c) \ne 0` moves some finite end, as :math:`c' x_i =
\alpha` at every row is ruled out by (R): so along a way out some row gains, and
the strictness needs no more. :math:`\blacksquare`

Part 2. The Gompertz's proportional hazards
-------------------------------------------

Rows are failures and running units. Unit :math:`i` is watched from an age
:math:`e_i \ge 0` to :math:`t_i > e_i`. Its hazard at age :math:`u` is
:math:`e^{w_i(u)}`, :math:`w_i(u) = a + s u + c' x_i`, with a shape :math:`s` of
either sign. The parameters :math:`\theta = (a, s, c)` are free, and

.. math::

    \ell = \sum_{\text{failed}} n_i w_i(t_i)
    - \sum_{\text{all}} n_i \int_{e_i}^{t_i} e^{w_i(u)} \, du .

**Theorem 7.** *Assume (R).* :math:`\ell` *is strictly concave. It has a highest
point, the only one, if and only if there is no* :math:`(\alpha, \sigma, \kappa)
\ne 0` *with* :math:`\sigma \ge 0` *such that* :math:`\delta_i(u) = \alpha +
\sigma u + \kappa' x_i` *is 0 at* :math:`t_i` *for every failure and at most 0
there for every running unit. A climb then gets to it from any start.*

*Proof.* Along :math:`(\alpha, \sigma, \kappa)` the second derivative is
:math:`-\sum n_i \int \delta_i^2 e^{w_i}`. It is 0 only if every
:math:`\delta_i` is 0 on an interval, so :math:`\sigma = 0` and
:math:`\kappa' x_i = -\alpha` at every row, and (R) gives 0.

*With such a direction there is no highest point.* Move along it. At a failure
:math:`w_i(t_i)` stays. As :math:`\sigma \ge 0`, :math:`\delta_i(u) \le
\delta_i(t_i) \le 0` for :math:`u \le t_i`, so that no integral rises, and one falls
unless every :math:`\delta_i` is 0, which was just ruled out.

*Without one there is.* Let :math:`\rho_k = |\theta_k| \to \infty` with
:math:`\theta_k / \rho_k \to (\alpha, \sigma, \kappa)`, of length 1. (i) If some
:math:`\delta_i` is above 0 somewhere on :math:`(e_i, t_i)`, it is above some
:math:`2 \eta > 0` on an interval of some length :math:`\lambda`, and that unit
loses at least :math:`n_i \lambda e^{\eta \rho_k}`, while the failures gain at most
a multiple of :math:`\rho_k`. (ii) If not, and :math:`\delta_i(t_i) = -2 \eta < 0`
at some failure, that failure adds at most :math:`-n_i \eta \rho_k`, and the others
at most :math:`\epsilon \rho_k` for any :math:`\epsilon > 0` from some :math:`k` on.
(iii) If neither, every failure has :math:`\delta_i(t_i) = 0` and every
:math:`\delta_i \le 0` on :math:`(e_i, t_i)`. If there is a failure, then
:math:`\sigma \ge 0`, as with :math:`\sigma < 0` its :math:`\delta_i` would be above
0 before :math:`t_i`; if there is none, :math:`(-1, 0, 0)` is a direction as in the
theorem. Either way there is one, against the hypothesis. So :math:`\ell \to
-\infty`. The parameters fill the whole space, so there is no other way to its
edge, and Theorem 4 of the first page applies. :math:`\blacksquare`

The same proof with :math:`s` and :math:`\sigma` left out, and :math:`du`
replaced by :math:`q'(u) \, du` for a rising :math:`q`, serves an Exponential
(:math:`q = u`) and a Rayleigh (:math:`q = u^2`) with late entry.

*Not proven:* units found failed, or failed between two ages.

Part 3. Laws on the whole line whose scale the covariates move
--------------------------------------------------------------

``NormalAFT``, ``LogisticAFT``, ``GumbelAFT`` and ``AFT(GumbelLEV)`` have
:math:`W = (e^{\beta' x} y - \mu) / \sigma`, with ages :math:`y` of any sign.
Suppose that *the covariates only name groups*: there is one more different row of
covariates than there are coefficients, and (R). Then :math:`\log r_g =
\beta' x_g - \log \sigma` takes any value in each group :math:`g` whatever it is in
the others, and :math:`\theta = (r_1, \dots, r_G, m)`, :math:`m = \mu / \sigma`,
:math:`r_g > 0`, is one-to-one with the parameters and smooth both ways:

.. math::

    W = r_g y - m .

**Theorem 8.** *Suppose that every group has an exact failure. Then* :math:`\ell`
*is strictly concave on* :math:`r > 0`, *and has a highest point, the only one, if
and only if there is no* :math:`(q_1, \dots, q_G, \nu) \ne 0`, *every*
:math:`q_g \ge 0`, *with* :math:`q_g y_i = \nu` *at the exact failures and*
:math:`q_g l_i \le \nu \le q_g r_i` *at the finite ends of the others. A climb
then gets to it from any start. In plain words there is none exactly where*

- *each group has an age that explains all its rows, and these ages are all above
  0 or all below 0; or*
- *the age 0 explains every row of some group.*

*Proof.* An exact failure adds :math:`\log r_g + h(r_g y_i - m)` and a range the
concave function of Lemma 1. If the value halfway is the mean, :math:`\log r_g` gives
the same :math:`r_g` in every group, and then :math:`h` the same :math:`m`.

*With such a direction:* no range loses, at an exact failure :math:`W` stays, and
:math:`\log r_g` rises where :math:`q_g > 0`. If every :math:`q_g` were 0 an exact
failure would give :math:`\nu = 0`. So :math:`\ell` rises, from any point.

*Without one:* let a sequence leave every closed and bounded part of
:math:`r > 0`. If :math:`\rho_k = |\theta_k|` stays bounded, some :math:`r_g \to 0`,
its exact failure adds :math:`-\infty` in the limit, and the rest is bounded above.
If :math:`\rho_k \to \infty`, go to a part on which :math:`\theta_k / \rho_k` has a
limit. It has length 1 and no :math:`q_g < 0`, so some row breaks the rules, and
by Lemma 2 it adds at most a constant, :math:`n_i \log^+ \rho_k` and
:math:`-n_i B \delta \rho_k`. The others add at most a multiple of
:math:`\log^+ \rho_k` and a constant.

*In plain words.* If :math:`\nu > 0`, every group has an exact failure, so every
:math:`q_g > 0`, and the age :math:`\nu / q_g > 0` explains the group. Conversely
such ages :math:`t_g > 0` give :math:`q_g = 1 / t_g`, :math:`\nu = 1`. The same with
:math:`\nu < 0` and ages below 0. If :math:`\nu = 0`, a group with
:math:`q_g > 0` has its exact failures at 0, :math:`l_i \le 0` and
:math:`r_i \ge 0`; conversely take :math:`q_g = 1` there and 0 elsewhere.

Convergence and the ceiling are as in Part 1. A coefficient held at a value
multiplies each unit's age by a known number, and the other covariates have to name
the groups. :math:`\blacksquare`

*Not proven:* a group without an exact failure (its :math:`r_g` can go to 0 with
the likelihood finite); and any of the four statements where a covariate is a
measurement. There the :math:`r` of the units are tied to each other, and the
argument for concavity fails.

Part 4. The other baselines: what the data need
-----------------------------------------------

Let :math:`v = b y - a`, with the law :math:`\Phi` of :math:`W`. Proportional
hazards and odds read an age through

.. math::

    \psi(v) = \log(-\log(1 - \Phi(v))) \quad \text{or} \quad
    \psi(v) = \log \frac{\Phi(v)}{1 - \Phi(v)} , \qquad
    z_i = \psi(v_i) + \gamma' x_i .

Where :math:`\psi` is a straight line the model is one of Part 1. This part is for

- *the odds* (``LogNormalPO``, ``NormalPO``: a normal law; ``WeibullPO``,
  ``GumbelPO``: a smallest extreme value; ``PO(GumbelLEV)``: a largest one;
  ``ExponentialPO`` and ``PO(Rayleigh)``: the Weibull's with :math:`b` known);
- *the hazards* (``LogNormalPH``, ``NormalPH``: a normal law; ``PH(LogLogistic)``,
  ``LogisticPH``: a logistic; ``PH(GumbelLEV)``: a largest extreme value).

An exact failure adds :math:`\log b + \lambda(v) + g_0(z)`, with
:math:`\lambda = \log \psi'`; a running unit :math:`g_1(z)`, a unit found failed
:math:`g_2(z)`, a unit failed between two ages the log of its chance. For the hazards
:math:`g_0 = z - e^z`, :math:`g_1 = -e^z`, :math:`g_2 = \log(1 - e^{-e^z})`; for the
odds :math:`g_0 = z - 2 \log(1 + e^z)`, :math:`g_1 = -\log(1 + e^z)`,
:math:`g_2 = z - \log(1 + e^z)`.

**Rows left out.** Let :math:`y_1` be the earliest age at which some unit failed or
was found failed (the later age of a range), and :math:`y_K` the latest at which some
unit failed or was still running (the first age of a range). A unit still running at
an age before :math:`y_1` adds at most 0, and so does one found failed by an age after
:math:`y_K`. For an upper limit they are left out. A range that begins before
:math:`y_1` then counts as found failed, one that ends after :math:`y_K` as running,
and one that does both is left out: none has a smaller chance for it. Let
:math:`y_1 < \dots < y_K` be the different ages in what is left,
:math:`u_k = \psi(b y_k - a)`, so that :math:`u_1 \le \dots \le u_K`, and
:math:`U = \max_k |u_k|`. *At least two ages, an exact failure and (R) for the rows
left are assumed throughout this part.*

**Definition.** *In this part a* way out *is* :math:`(m, \gamma) \ne 0`, *with a number*
:math:`m_1 \le \dots \le m_K` *for each age, such that* :math:`z_i = m_{k(i)} +
\gamma' x_i` *is 0 at every exact failure, at most 0 at every running unit and at
least 0 at every one found failed. A unit failed between two ages is a running one
at the first and a found failed one at the second.*

**Lemma 3.** (The shape of the curves.) *There is a constant* :math:`C` *with, for
all* :math:`v`,

- (a) :math:`|\psi(v)| \ge |v| - C` *for the odds, and for the hazards where*
  :math:`v \le 0`;
- (b) :math:`\lambda(v) \le C + \log(1 + |\psi(v)|)` *for the odds, and for the hazards
  where* :math:`v \le 1`;
- (c) *for the hazards and* :math:`v \ge 1`: :math:`|\psi(v) - \kappa \log v| \le C`
  *and* :math:`|\lambda(v) + \log v| \le C`, *with* :math:`\kappa = 2` *for the
  normal law and 1 for the other two;*
- (d) *for the hazards* :math:`\lambda(v) \ge -C` *where* :math:`v \le 1`.

*Proof.* For the normal law use :math:`1 - \Phi(v) \le \tfrac12 e^{-v^2/2}` and
:math:`v < \varphi / (1 - \Phi) \le v + 1` for :math:`v \ge 0`, and
:math:`-\log(1 - p) \le 2p` for :math:`p \le \tfrac12`.

*Odds.* :math:`\psi' = \varphi / (\Phi (1 - \Phi))`. Normal, :math:`v \ge 0`:
:math:`\psi \ge \log(\tfrac12 / (\tfrac12 e^{-v^2/2})) = v^2/2 \ge v - \tfrac12`,
and :math:`\psi' \le 2 (v + 1)`; :math:`v < 0` is the mirror image. Smallest extreme
value, :math:`w = e^v`: :math:`\psi = \log(e^w - 1)` and :math:`\psi' = w / (1 -
e^{-w}) \le 1 + w`. For :math:`v \ge 0`, :math:`\psi \ge w + \log(1 - 1/e) \ge
v - \tfrac12`, and :math:`1 + w \le |\psi| + \tfrac32`. For :math:`v \le 0`,
:math:`w \le e^w - 1 \le (e - 1) w`, so that :math:`v \le \psi \le v + 0.55`, and
:math:`\psi' \le 2`. The largest extreme value is the mirror image.

*Hazards,* :math:`H = -\log(1 - \Phi)`, :math:`\psi' = \varphi / ((1 - \Phi) H)`,
:math:`v \le 0`: here :math:`\Phi \le H \le 2 \Phi`, but for the logistic law use
:math:`H = \log(1 + e^v) \le e^v`. So :math:`\psi \le -v^2/2`; :math:`\psi \le v`;
:math:`\psi \le \log 2 - e^{|v|}` for the three laws. As :math:`H \ge \Phi`,
:math:`\psi' \le \varphi / (\Phi (1 - \Phi))`: at most :math:`2 (|v| + 1)`, 1, and
:math:`2 e^{|v|}` (:math:`1 - \Phi \ge \tfrac12`). That is (a) and (b), and between 0
and 1 everything is continuous. For (d): :math:`\psi' \ge \varphi / (2 \Phi (1 -
\Phi)) \ge \varphi / (2 \Phi)`, and :math:`\varphi / \Phi` falls with :math:`v` for the
normal and the largest; for the logistic :math:`\psi' \ge (1 + e^v)^{-1} \ge
\tfrac12`, as :math:`\Phi / H \ge \Phi e^{-v}`.

*Hazards,* :math:`v \ge 1`. Normal: from :math:`\varphi / (v + 1) \le 1 - \Phi \le
\tfrac12 e^{-v^2/2}`, :math:`v^2/2 \le H \le v^2/2 + \log(v + 1) + 1`, and
:math:`\psi'` is between :math:`v / H` and :math:`(v + 1) / H`. Logistic: :math:`v \le
H \le v + 1` and :math:`\psi' = \Phi / H`, with :math:`\Phi \ge \tfrac12`. Largest:
with :math:`q = e^{-v} \le 1`, :math:`1 - \Phi = 1 - e^{-q}` is between :math:`q/2` and
:math:`q`, so :math:`v \le H \le v + 1`, and :math:`\varphi / (1 - \Phi) = q / (e^q -
1)` is between :math:`\tfrac12` and 1. :math:`\blacksquare`

**Lemma 4.** (What the rows lose.) *Let* :math:`J(u, \gamma)` *be the sum of the*
:math:`n_i g(z_i)`. *If there is no way out there are* :math:`C` *and*
:math:`c > 0` *with* :math:`J \le C - c \, (U + |\gamma|)` *for every*
:math:`u_1 \le \dots \le u_K` *and* :math:`\gamma`.

(*The log chance of a unit failed between two ages is counted as at most*
:math:`g_1` *at the first and* :math:`g_2` *at the second, added.*)

*Proof.* That count is right: for the hazards the chance is :math:`e^{-p} - e^{-q} \le
e^{-p} (1 - e^{-q})`, and for the odds :math:`F_2 - F_1 \le (1 - F_1) F_2`.
Write :math:`z^+ = \max(z, 0)` and :math:`z^- = \max(-z, 0)`. For some
constant :math:`C'`, :math:`g_0 \le C' - |z|`, :math:`g_1 \le C' - z^+` and
:math:`g_2 \le C' - z^-`. (Hazards: :math:`2 z - e^z` is bounded above;
:math:`e^z \ge z`; :math:`1 - e^{-p} \le p`. Odds: :math:`\log(1 + e^z) \ge z^+`.) So
:math:`J \le C - L(u, \gamma)`, with :math:`L \ge 0` continuous and :math:`L(s u, s
\gamma) = s L(u, \gamma)` for :math:`s > 0`. :math:`L = 0` says that :math:`(u,
\gamma)` is a way out, or 0. On the closed and bounded set of the :math:`(u, \gamma)` with :math:`u_1 \le
\dots \le u_K` and :math:`U + |\gamma| = 1`, :math:`L` has a least value :math:`c`,
which is above 0. :math:`\blacksquare`

**Theorem 9.** (The odds: enough.) *If there is no way out,* :math:`\ell` *has a
highest point. With* :math:`b` *known the same holds, and one age is enough.*

*Proof.* Let :math:`N` be the weight of the exact failures, :math:`V = \max_k
|v_k|` and :math:`\Delta = y_K - y_1`. Then :math:`b \Delta = v_K - v_1 \le 2 V`, and
:math:`V \le U + C` by (a). By (b) and Lemma 4

.. math::

    \ell \le C - c (U + |\gamma|) + N \left[ \log \frac{2 (U + C)}{\Delta} + C +
    \log(1 + U) \right] .

Take a sequence that leaves every closed and bounded part of :math:`b > 0`. If
:math:`U + |\gamma|` is unbounded, :math:`\ell \to -\infty` along part of it. If it is
bounded, so is :math:`V`, and with two ages so are :math:`a` and :math:`b`. Then
:math:`b \to 0` along part of it, and the failures' :math:`N \log b` goes to
:math:`-\infty` while :math:`\lambda` and :math:`J` stay bounded above. With :math:`b`
known the logarithm of :math:`2 (U + C) / \Delta` is a constant, and only the first
case arises. :math:`\blacksquare`

The other half is *not proven*: with a way out there may be a highest point, as the
:math:`u` that the family has are not every rising list. One case is:

**Theorem 10.** (Separation.) *For the odds and the hazards, if some* :math:`\gamma`
*makes* :math:`\gamma' x_i` *0 at every exact failure and range, at most 0 at every
running unit and at least 0 at every one found failed, and not 0 at some row (of all
the rows, none left out), there is no highest point.*

*Proof.* Adding it to the coefficients lowers no row and raises that one, from any
point. :math:`\blacksquare`

For the hazards one more way is open. Let :math:`n_1` be the weight of the exact
failures at :math:`y_1`. For :math:`\theta \le 1` let :math:`F(\theta)` be the least
of

.. math::

    \sum_{\text{exact}} n_i z_i^- + \sum_{\text{found failed}} n_i z_i^- , \qquad
    z_i = \gamma' x_i + \begin{cases} \theta & \text{at } y_1 \\
    1 & \text{at later ages} \end{cases}

over the :math:`\gamma` with :math:`z_i \le 0` at every exact failure and running
unit; :math:`F(\theta) = \infty` if there is none. (A unit failed between two ages is
a running one at the first and a found failed one at the second.) :math:`F` is
convex, and a linear programme gives it. Units still running before :math:`y_1` are left
out of it as above; units found failed after :math:`y_K` are not, also as the second age
of a range: the coefficients can cost them.

**Theorem 11.** (The hazards: no upper limit.) *If* :math:`\kappa F(\theta) < n_1
\min(1, 1 - \theta)` *for some* :math:`\theta < 1`, *then* :math:`\ell` *has no upper
limit.*

*Proof.* Take such a :math:`\theta` and its :math:`\gamma`. Let :math:`\tau \to
\infty`, :math:`b = e^\tau`, the coefficients :math:`\kappa \tau \gamma`, and choose
:math:`a` such that :math:`v_1 = b^\theta` if :math:`\theta > 0`, and
:math:`\psi(v_1) = \kappa \theta \tau + \psi(0)` if :math:`\theta \le 0`. (:math:`\psi`
takes every value.) :math:`C` stands for bounds that do not depend on :math:`\tau`.

- :math:`u_1 = \kappa \theta \tau + O(1)`, by (c) for :math:`\theta > 0`. For
  :math:`\theta \le 0`, :math:`|v_1| \le C + C \tau` by (a).
- At a later age :math:`v_k = v_1 + b (y_k - y_1)`, which over :math:`b` tends to a
  positive number. By (c) :math:`u_k = \kappa \tau + O(1)` and :math:`\log b +
  \lambda(v_k) \ge -C`.
- At an age before :math:`y_1`, :math:`v = v_1 - b (y_1 - y)` is below
  :math:`-b (y_1 - y) / 2` from some :math:`\tau` on. By (a) its :math:`u` falls as
  :math:`-e^\tau`, faster than any multiple of :math:`\tau`.

So each :math:`z` of the likelihood is :math:`\kappa \tau z_i + O(1)`, with the
:math:`z_i` of the definition, or falls to :math:`-\infty` (before :math:`y_1`). A
running unit has :math:`z_i \le 0` and adds at least :math:`-C`. A unit found failed
adds at least :math:`-\kappa \tau z_i^- - C`, as :math:`1 - e^{-p} \ge p/2` for
:math:`p \le 1`. (One found failed by an age before :math:`y_1` there is not.) A unit
failed between two ages has the chance :math:`e^{-p} (1 - e^{-(q - p)})`, with
:math:`p \le C` and :math:`q = e^z` at the second, and :math:`p \le q / (1 + \eta)` for
some :math:`\eta > 0`, as their :math:`u` differ by at least a positive number: at two
later ages the difference tends to :math:`\kappa` times the log of a ratio above 1, and
otherwise it grows. So it adds at least :math:`-\kappa \tau z_i^- - C` too, with
:math:`z_i` at the second age. An exact failure at a later age adds at least
:math:`-\kappa \tau z_i^- - C`, and one at :math:`y_1`

.. math::

    \log b + \lambda(v_1) + g_0(z) \ge \min(1, 1 - \theta) \, \tau - \kappa \tau
    z_i^- - C ,

by (c) for :math:`\theta > 0` and by (d) for :math:`\theta \le 0`. The sum is at least
:math:`\tau [n_1 \min(1, 1 - \theta) - \kappa F(\theta)] - C`, which has no upper
limit. :math:`\blacksquare`

So data as plain as failures at 1, 5, 6, 7 and 8 with a covariate of 0, 1, 1.1, 1 and
1.1 have no best answer under ``LogisticPH``: with :math:`\theta = 0` and
:math:`\gamma = -1` the two at 1.1 lose 0.1 each, and :math:`1 \times 0.2 < 1`.

**Theorem 12.** (The hazards: enough.) *If there is no way out and* :math:`\kappa
F(\theta) > n_1 \min(1, 1 - \theta)` *for every* :math:`\theta < 1`, *then*
:math:`\ell` *has a highest point.*

*So for data with no way out the condition is exact, but for equality.*

*Proof.* *First, slopes.* At :math:`\theta = 1` it holds too: :math:`F(1) = 0` would make
:math:`m = 1` at every age, with some :math:`\gamma`, a way out. On :math:`\theta \le 1` the function :math:`\kappa F` is
convex and piecewise linear, and above :math:`n_1 \min(1, 1 - \theta)`, which is
concave. The gap does not go to 0 as :math:`\theta \to -\infty`: both are straight
there, the second level, and :math:`F \ge 0` does not fall as :math:`\theta` does. Both
have finitely many straight pieces, so the gap has a least value above 0. So
some line :math:`\kappa (P - Q \theta)` is at most :math:`\kappa F` and above the second
for every :math:`\theta \le 1`. From :math:`\theta \to -\infty`, :math:`\theta = 0` and
:math:`\theta = 1`: :math:`Q \ge 0`, :math:`\kappa P > n_1` and :math:`P \ge Q`.

The least of :math:`F(\theta) + Q \theta` over :math:`\theta \le 1` is a linear
programme, at least :math:`P`. Its dual gives a :math:`\mu \ge 0` (for :math:`\theta \le
1`) and slopes :math:`s_i`: at most 1 at an exact failure, at most 0 at a running unit,
from 0 to 1 at one found failed, with :math:`\sum n_i s_i x_i = 0` and, for the sums
:math:`S` of the :math:`n_i s_i` at :math:`y_1` and :math:`T` at all later ages,

.. math::

    S = Q + \mu \ge 0 , \qquad -T \ge P + \mu , \qquad \text{so that} \quad S + T \le 0
    , \quad \kappa |T| > n_1 .

(Where :math:`F = \infty` for every :math:`\theta \le 1`, Farkas' lemma gives such
slopes with :math:`S = \mu` and :math:`-T > \mu`, at most 0 at the exact failures and
running units and 0 at those found failed. Any multiple of them serves, and a large one
has :math:`\kappa |T| > n_1`.)

*Then the ceiling.* For such slopes each :math:`g_i(z) - s_i z` is bounded above. A range
is counted as in Lemma 4. As :math:`\sum n_i s_i x_i = 0`,

.. math::

    J \le C + \sum_i n_i s_i u_{k(i)} \le C + S u_1 + T u_2 + C \, (u_L - u_2) ,

with :math:`y_L` the latest age of all, that of the units found failed late included.

Lemma 4 gives another ceiling. Take :math:`1 - \epsilon` of the first and
:math:`\epsilon` of the second, with :math:`(1 - \epsilon) \kappa |T| > n_1`. Let
:math:`D = y_2 - y_1`, and let :math:`C` change from line to line. In the first two cases
below :math:`v_2 \ge b D / 2`, so that :math:`v_L / v_2 \le 1 + 2 (y_L - y_2) / D`. By (c),
if :math:`v_2 \ge 1`, :math:`u_L - u_2 \le C`. If :math:`v_2 < 1`, :math:`v_2 \ge 0` and
:math:`v_L \le C`, and the same holds. That term is a constant there.

- *Case* :math:`v_1 \ge 1`. As :math:`S + T \le 0` and :math:`u_1 \ge \psi(1)`,
  :math:`S u_1 + T u_2 \le C + T (u_2 - u_1)`, and by (c) :math:`u_2 - u_1 \ge
  \kappa \log(v_2 / v_1) - C \ge \kappa \log^+(b / v_1) - C`, as :math:`v_2 \ge v_1`
  and :math:`v_2 \ge b D`. A failure at :math:`y_1` adds at most :math:`\log(b / v_1) +
  C` beside its :math:`g_0`, a later one :math:`\log(b / v_i) + C \le C`. So
  :math:`\ell \le C - \epsilon c (U + |\gamma|)`.
- *Case* :math:`-b D / 2 \le v_1 < 1`. Then :math:`v_2 \ge b D / 2 > 0` and
  :math:`S u_1 \le C`. If :math:`b D \ge 2`, :math:`u_2 \ge \kappa \log b - C`; a
  failure at :math:`y_1` adds at most :math:`\log b + C + \log(1 + U)`, a later one
  :math:`C`. If :math:`b D < 2`, :math:`u_2 \ge \psi(0)`, :math:`\log b` is at most a
  constant, and each failure adds at most :math:`C + \log(1 + U)`. In both
  :math:`\ell \le C + N \log(1 + U) - \epsilon c (U + |\gamma|)`.
- *Case* :math:`v_1 < -b D / 2`. By (a) :math:`b \le 2 |v_1| / D \le C + C U`. A
  failure adds at most :math:`\log b + C + \log(1 + U)`, by (b), or by (c) where its
  :math:`v` is above 1. With Lemma 4 alone, :math:`\ell \le C + 2 N \log(1 + U) - c (U
  + |\gamma|)`.

In each case :math:`\ell \to -\infty` where :math:`U + |\gamma| \to \infty`. Where that
stays bounded, so does every :math:`v_k`, as :math:`|\psi(v)| \to \infty` with
:math:`|v|`, and so do :math:`a` and :math:`b`. A sequence that leaves every closed and
bounded part of :math:`b > 0` then has :math:`b \to 0`, and the failures' :math:`\log b`
takes :math:`\ell` to :math:`-\infty`. :math:`\blacksquare`

*Not proven:* what happens where the two sides are equal for some :math:`\theta` and more
for no other.

**How many peaks, and convergence.** For the hazards there can be more than one peak, and
a climb need not get to the highest; the two examples rest on a computation of the peaks.
The most that there can be is *not known*.

- Under ``LogisticPH`` the data after Theorem 11 have a peak, and no upper limit. A
  climb started near the peak stops there.
- Under ``PH(LogLogistic)``, failures at 8.9, 22.3, 10.2, 6.2, 14.9 and 7.6 with a
  covariate of 30, and at 12.7, 5.9, 14.3, 14.6, 6.8 and 9.5 with one of 31, have two
  peaks, with log-likelihoods of -34.2991 and -33.1935. A climb started near the lower
  one stops there.

For the odds there can be more than one too, and even more than one best answer:

**Theorem 16.** *Under* ``NormalPO``, *failures at the ages 10, 38, 39, 41, 42 and 70 with a
covariate of 30, and at the same six ages with one of 31, have at least two best answers,
equally good. A climb can start at a point with a slope of zero that is not one of them, and
stay there. The same holds for* ``LogNormalPO`` *and the ages* :math:`e^{10/c}, \dots,
e^{70/c}` *for any* :math:`c > 0`.

*Proof.* Moving every age by a constant, or dividing them all by one, changes only what
:math:`a` and :math:`b` stand for, and adds a constant to :math:`\ell`. So take the ages as
-30, -2, -1, 1, 2 and 30. All rows are exact failures.

*There is a best answer.* A way out has the same :math:`m` at an age for both groups, so
:math:`30 \gamma = 31 \gamma`: :math:`\gamma = 0`, and every :math:`m` is 0. Theorem 9
applies.

*The mirror.* For the normal law :math:`\psi(-v) = -\psi(v)` and :math:`\lambda(-v) =
\lambda(v)`, and :math:`g_0(-z) = g_0(z)`. Replace :math:`(a, b, \gamma)` by :math:`(-a, b,
-\gamma)` and look at the unit of the same group at the age :math:`-y`: its :math:`v` and
its :math:`z` have changed sign and no more. The ages of each group are the same six with
the opposite sign, so :math:`\ell` is the same at both points. They are the same point only
where :math:`a = 0` and :math:`\gamma = 0`. There :math:`\ell` is that of twelve ages from a
normal law about 0, and with the mean square :math:`905/3` at most

.. math::

    -6 \log (2 \pi e \cdot 905 / 3) < -51.283 , \quad \text{at } b = \sqrt{3 / 905} .

*A better point.* At :math:`a = 4.1`, :math:`b = 0.025` and :math:`\gamma = 0.354`,
:math:`\ell > -51.256` (one evaluation, with 40 digits). So no best answer is its own
mirror image, and the image of one is another.

*The climb.* At :math:`(0, \sqrt{3/905}, 0)` the slope in :math:`a` and in :math:`\gamma` is 0,
as :math:`\ell` is the same on both sides, and in :math:`b` it is 0 as that is the best
:math:`b`. :math:`\blacksquare`

What makes it so: far out on either side the normal law's :math:`\psi` bends little against
its slope, so that the model comes near to a logistic law, whose tails suit an age of 30
among ages of 1 and 2. It can go to either side; and a covariate that is nearly a constant,
as 30 and 31 are, lets it. ``model.maximum_check()`` says of the fit to these data, which is
the point in the middle, that others are better, and gives one.

The most peaks that there can be is *not known* for the odds either, nor any data with two
under the other baselines. What the proof of Theorem 4 of the first page still gives, where
Theorem 9 or 12 gives a highest point, is that the slope goes to zero along a climb. *Not
proven:* any condition on the data under which there is one peak.

Part 5. The other baselines: a ceiling for the fit in hand
----------------------------------------------------------

At given :math:`(a, b)`, :math:`\ell` is concave in :math:`\gamma`. What is left is a
ceiling over the half-plane :math:`b > 0`.

**Lemma 5.** *Let* :math:`s_i` *be numbers for which* :math:`g_i^*(s) = \sup_z [g_i(z)
- s z]` *is finite, with* :math:`\sum n_i s_i x_i = 0`. *Then for every* :math:`a, b,
\gamma`

.. math::

    \ell \le B_s(a, b) = \sum_{\text{exact}} n_i [\log b + \lambda(v_i)] + \sum_i n_i
    [g_i^*(s_i) + s_i \psi(v_i)] .

*If the* :math:`s_i` *are the slopes* :math:`g_i'(z_i)` *at the best* :math:`\gamma` *for
some* :math:`(a, b)`, *the two sides are equal there.*

*Proof.* :math:`g_i(z_i) \le g_i^*(s_i) + s_i z_i`, with equality at that slope, as
:math:`g_i` is concave. In the sum :math:`\gamma` cancels. At the best :math:`\gamma`
the slope of :math:`\ell` in it, :math:`\sum n_i g_i' x_i`, is 0.
:math:`\blacksquare`

A unit failed between two ages is a running row at the first, a found failed one at
the second and a term without :math:`\gamma`. With :math:`d = \psi(v_2) - \psi(v_1) >
0` and :math:`\omega = \log(1 - e^{-d})`, exactly:

.. math::

    \text{odds: } g_1(z_1) + g_2(z_2) + \omega ; \qquad
    \text{hazards: } g_1(z_1) + g_2(z_2 + \omega) .

**Theorem 13.** (A cell.) *Let* :math:`(a, b)` *move in a parallelogram,* :math:`(a, b)
= (a_0, b_0) + E \delta` *with* :math:`|\delta_1|, |\delta_2| \le 1`. *Let*
:math:`V_i \delta` *be how* :math:`v_i` *moves, and let* :math:`s_i(\delta) = s_i + D_i
\delta` *with* :math:`\sum n_i D_i x_i = 0`, *the* :math:`s_i` *being slopes at a*
:math:`\gamma_0` *for* :math:`(a_0, b_0)` *with* :math:`\sum n_i s_i x_i = 0`, *and every*
:math:`s_i(\delta)` *with a finite* :math:`g_i^*`. *Then, for rows other than ranges,*
:math:`\ell \le \ell_0 + G \delta + \tfrac12 \delta' M \delta` *in the whole
parallelogram and at every* :math:`\gamma`, *where* :math:`\ell_0` *and* :math:`G` *are
the value and the slope of* :math:`B_s` *at the middle and*

.. math::

    \delta' M \delta = \sum_i n_i \left[ (\bar\lambda_i + \bar\psi_i) (V_i \delta)^2 + 2
    \psi'(v_i) (V_i \delta)(D_i \delta) + \bar g_i (D_i \delta)^2 \right] -
    \frac{N}{\bar b^2} (e \delta)^2 .

*Here* :math:`\bar\lambda_i` *is at least* :math:`\lambda''` *(at an exact failure),*
:math:`\bar\psi_i` *at least* :math:`s \psi''` *and* :math:`\bar g_i` *at least the second
derivative of* :math:`g_i^*`, *over all* :math:`v_i` *and* :math:`s_i` *in the cell;*
:math:`e \delta` *is how* :math:`b` *moves and* :math:`\bar b` *its largest value.*

*Proof.* Lemma 5 holds at each :math:`\delta` with :math:`s(\delta)`. Expand each of
:math:`\lambda`, :math:`\log b`, :math:`g_i^*` and :math:`\psi` to second order, with the
second derivative at a point between. The product :math:`s_i(\delta) \psi(v_i)` gives
:math:`s_i(\delta) [\psi_i + \psi_i' V_i \delta] + \tfrac12 s_i(\delta) \psi''(V_i
\delta)^2`. The slope of :math:`g_i^*` at :math:`s_i` is :math:`-z_i`. So the terms in
:math:`D_i \delta` alone are :math:`n_i D_i \delta \, (\psi_i - z_i) = -n_i D_i \delta \,
\gamma_0' x_i`, and their sum is 0. :math:`\blacksquare`

**Lemma 7.** *The second derivative of* :math:`g_i^*` *is one over* :math:`|g_i''|` *at the
slope* :math:`s`, *and* :math:`|g_i''|` *as a function of* :math:`s` *rises, or falls, or
rises and then falls. So* :math:`\bar g_i` *is its value at an end of the cell's range of*
:math:`s_i`.

*Proof.* The first is the rule for the conjugate of a concave function. For the odds
:math:`|g''| = p (1 - p)` with :math:`p = |s|`, and for an exact failure :math:`2 p (1 - p)`
with :math:`p = (1 + s)/2`. For the hazards it is :math:`1 - s` for an exact failure and
:math:`-s` for a running unit. For a unit found failed, with :math:`w = e^z`,

.. math::

    s = \frac{w}{e^w - 1} , \quad q = w + s - 1 , \quad |g''| = s q , \quad
    \frac{d (s q)}{dz} = s \, [w - q (q + s)] .

:math:`s` is a convex function of :math:`w`, as :math:`s = \tfrac w2 \coth \tfrac w2 -
\tfrac w2` and :math:`(x \coth x)'' = 2 (x \coth x - 1) / \sinh^2 x \ge 0`; it is 1 with the
slope :math:`-\tfrac12` at 0. So :math:`q / w = 1 - (1 - s)/w` rises, from
:math:`\tfrac12`, and :math:`q + s = w + 2 s - 1`, whose slope is at least 0, does not fall,
from 1. Their product starts at :math:`\tfrac12`, has no limit and passes 1 once: there
:math:`s q` turns from rising to falling in :math:`z`, and :math:`s` falls with :math:`z`.
:math:`\blacksquare`

The most of a function of degree two on a square is at a corner, on a side or at its
own top, each a formula. Where the cell reaches :math:`b = 0`, :math:`\log b` is replaced
by its tangent at another :math:`b > 0`. For a range, :math:`\omega` is concave and rises
with :math:`d`; with :math:`d - d_0 = \xi + \eta`, :math:`\xi` linear in :math:`\delta` and
:math:`|\eta| \le \bar\eta`, and :math:`K` the least of :math:`-\omega''` in the cell, for
any :math:`0 < \epsilon < 1`

.. math::

    \omega(d) \le \omega_0 + \omega_0' (\xi + \eta) - \tfrac{K}{2} [(1 - \epsilon) \xi^2 -
    (1/\epsilon - 1) \bar\eta^2] ,

and the second derivative of :math:`d` along a line is :math:`(\psi''(v_2) -
\psi''(v_1)) V_1^2 + \psi''(v_2) (2 V_1 \Gamma + \Gamma^2)`, :math:`\Gamma = V_2 - V_1`,
whose bracket moves by at most :math:`\sup|\psi''''| (v_2 - v_1) |V_1| + \sup|\psi'''|
|\Gamma|`.

**Theorem 14.** (Far out.) *Let a wedge be the* :math:`v_i = r c_i`, :math:`r \ge r_0`,
*with* :math:`c = \sin(\phi) \, y + \cos(\phi)` *for angles* :math:`\phi` *between two in*
:math:`[0, \pi]`, *so that* :math:`b = r \sin \phi`. *If for one* :math:`s` *as in Lemma 5*
:math:`B_s` *is at most a number* :math:`\bar\ell` *on the arc* :math:`r = r_0` *and*

.. math::

    r \frac{\partial B_s}{\partial r} = N + \sum_{\text{exact}} n_i v_i \lambda'(v_i) +
    \sum_i n_i s_i F(v_i) \le 0 , \qquad F(v) = v \psi'(v) ,

*in the whole wedge, then* :math:`\ell \le \bar\ell` *in it at every* :math:`\gamma`.
*Rows of running and found failed units may be left out of* :math:`B_s`.

*Proof.* :math:`B_s` does not rise along any ray. The rows left out add at most 0 to
:math:`\ell`. :math:`\blacksquare`

On the arc, :math:`\psi` and :math:`\lambda` are taken at the end of the range of
:math:`v_i` where they are highest: :math:`\psi` rises, and :math:`\lambda`
falls (the hazards, and the largest under the odds), rises (the smallest under the odds)
or falls up to :math:`v = 0` and then rises (the normal under the odds), by the signs of
:math:`\lambda'` in Lemma 6. So the highest :math:`\lambda` is at an end too.

The inequality is shown for all :math:`r \ge r_0` at once in one of two ways.

*By size.* On each side of 0, :math:`F` is :math:`\pm |v|^p`, or :math:`\pm |v| e^{|v|}`,
or 0, and a rest in a known range, and :math:`v \lambda'(v)` is at most a known number, or
:math:`|v|` where :math:`F` has the exponential (Lemma 6). The powers together are
:math:`r^p` times a number; if that is at most 0 and makes up for the constants at
:math:`r_0`, it does so further out. For the exponentials, take the rows with a negative
term whose :math:`|c|` is nowhere in the wedge below that of a row with a positive one.
Over their sum every other term above 0 falls as :math:`r` grows, and a rest below 0 is
counted as 0. So the inequality at :math:`r_0` gives it for every :math:`r \ge r_0`. Where
:math:`F` has the exponential, a failure's :math:`v \lambda' \le |v|` is paid for by half
of its own term where that is negative: :math:`v (1 - c e^v) \le \max(\log(1/c), 0)`, a
number.

*By order.* :math:`F` rises, and :math:`v` rises with :math:`y`. Number the ages upwards
and let :math:`T_k` be the sum of :math:`n_i s_i` from age :math:`k` on. Then
:math:`\sum n_i s_i F^+(v_i) = \sum_k T_k (F^+(v_k) - F^+(v_{k-1}))`. If :math:`T_k \le
0` for every age whose :math:`v` can be above 0, this is at most :math:`\max_{k \le j}
T_k \cdot F^+(v_j)` for any :math:`j`, which falls with :math:`r`. Below 0 the same holds
from the other end. Where :math:`F` has the exponential, :math:`|v| \le 3 + e^{-3} |F|`.

**Theorem 15.** (The cover.) *Let finitely many cells and wedges cover* :math:`b > 0`, *and
let the ceiling of each be at most* :math:`\ell(\hat\theta) + \epsilon`. *Then no
parameters are better than* :math:`\hat\theta` *by more than* :math:`\epsilon`. *If also
some row is an exact failure and, at* :math:`\hat\theta`, *the best* :math:`\gamma` *for its* :math:`(a, b)` *is reached with
a strictly negative second derivative, and the ceilings of the wedges are at most*
:math:`\ell(\hat\theta)`, *then* :math:`\ell` *has a highest point.*

*Proof.* The first part is the definition of a ceiling. For the second: a direction in
:math:`\gamma` along which no row falls (as in Theorem 10) does not depend on
:math:`(a, b)`. If there were one, :math:`\ell` would not fall along it from
:math:`\hat\theta`'s best :math:`\gamma`, against strict concavity there. So at every
:math:`(a, b)` a best :math:`\gamma` is reached, it is bounded where :math:`(a, b)` is in a
closed and bounded set, and the best value :math:`P(a, b)` is continuous. Outside of the
wedges :math:`(a, b)` is bounded, and as :math:`b \to 0` there :math:`P \to -\infty` by the
failures' :math:`\log b`. So on what the wedges leave :math:`P` has a highest value, at
least :math:`\ell(\hat\theta)`, which the wedges do not exceed. :math:`\blacksquare`

The wedges are all of :math:`\phi \in [0, \pi]` beyond a distance each; the cells are the
halves, and halves of those, of a parallelogram around the polygon that they leave, but for
cells outside of the convex hull of that polygon.

**Lemma 6.** (The numbers of the curves.) *The bounds that Theorems 13 and 14 use on*
:math:`\psi''''`, :math:`\lambda''''`, *the rest of* :math:`F` *and* :math:`v \lambda'`,
*that* :math:`F` *rises, the sign of* :math:`\lambda'` *on each side of 0, and that*
:math:`v \lambda'` *falls for the hazards above 0.*

*Proof.* *For* :math:`|v|` *up to between 3 and 12, by the curve, this rests on a computation:* ball
arithmetic (Arb) with the mean value form encloses each quantity on intervals that cover the
range. A table of :math:`\psi''` and :math:`\lambda''` with cells of width :math:`1/32`
serves up to :math:`|v| = 64`: in a cell a function is at most the larger of its values at
the ends and :math:`1/8` of the width squared times a bound on its second derivative.
Beyond 64 no cell is used. (The table's own numbers are rounded; that is part of *Rounding*
below.)

*Further out, by hand.*

- *Smallest, odds* (:math:`w = e^v`; the largest is the mirror image). :math:`\psi' = w / (1
  - e^{-w}) \ge w`; the rest of :math:`F` for :math:`v > 0` is :math:`v w / (e^w - 1) \ge
  0`, and falls to 0. :math:`\lambda' = 1 - w / (e^w - 1)` is between 0 and 1. For
  :math:`v < 0`, :math:`1 < \psi' < 1 + w` and :math:`0 < \lambda' < w`.
- *Largest, hazards,* :math:`v < 0` (:math:`w = e^{-v}`, :math:`p = e^{-w}`,
  :math:`H = -\log(1 - p)`). :math:`\psi' = w p / ((1 - p) H) \ge w`, as :math:`H \le p /
  (1 - p)`; :math:`\lambda' = -1 + w (H - p) / ((1 - p) H) \ge -1`, as :math:`H \ge p`. As
  :math:`H \ge p + p^2/2`, what is left over is at most :math:`w p` in both, and
  :math:`\lambda' < 0`.
- *Logistic and largest, hazards,* :math:`v > 0`. :math:`H > v`, and :math:`\psi' = q / H`
  with :math:`q < 1`, so :math:`F < 1`. :math:`\lambda' = q'/q - q/H` with :math:`0 < q'/q
  \le e^{-v}`. So :math:`1 + v \lambda' > 1 - F > 0`, and :math:`v \lambda' < 0` as
  :math:`H e^{-v} < q`. And :math:`v \lambda' = v q'/q - F` falls where :math:`v \ge 12`:
  :math:`F` rises, as :math:`F' = F (1 + v \lambda')/v > 0`, and :math:`v q'/q` falls. For
  the logistic :math:`q'/q = 1/(1 + e^v)`. For the largest it is :math:`x/(1 - e^{-x}) - 1`
  with :math:`x = e^{-v}`, a convex function of :math:`x` that is 0 at 0, so that its log
  falls by at least 1 for each unit of :math:`v`, and that of :math:`v` rises by at most
  :math:`1/12`. *Logistic,* :math:`v < 0`: :math:`0 < 1 - \psi' < e^v` and :math:`0
  < -\lambda' < e^v`.
- *Normal,* :math:`v < 0`, :math:`m = |v| \ge 8`, :math:`\varphi / \Phi` between :math:`m`
  and :math:`m + 1/m - 2/m^3 + 10/m^5` (by the series :math:`1 - 1/m^2 + 3/m^4 - \dots` for
  :math:`m \Phi / \varphi` up to its term :math:`-945/m^{10}`, which is below it). For the
  odds and :math:`v \ge 8`, :math:`\lambda' > 1/v - 2/v^3 - \varphi / \Phi > 0`. The rest of :math:`F` is :math:`-m (\varphi / \Phi -
  m)`, between :math:`-1` and 0, and :math:`v \lambda'` the same number without the sign,
  both but for terms of the size of :math:`m^2 \varphi(m)`, below the room :math:`2/m^2 -
  10/m^4`.
- *Normal, hazards,* :math:`v \ge 8`. With :math:`\varphi / (1 - \Phi) = v + \rho` and
  :math:`H = v^2/2 + c`: :math:`1/v - 2/v^3 < \rho < 1/v` and :math:`c > 0.919 + \log v >
  2.99`. :math:`F = v (v + \rho) / H < 2` as :math:`v \rho < 1 < 2 c`. :math:`\lambda' =
  \rho - F/v < 0`. :math:`F' = F (1/v + \rho - F/v) > 12 / v^3 > 0`, and :math:`(v \rho)' <
  5 / v^3`, so that :math:`v \lambda'` falls.

*The fourth derivatives, further out, by hand.* The bounds used are, for :math:`\psi''''` and
:math:`\lambda''''`: 0.25 and 0.25 (normal and logistic, hazards), 0.5 and 1 (normal, odds),
and on a steep side :math:`1.25 + 2.5 e^{|v|}` and 4, on the other 1.25 and 4 (extreme
values). Write :math:`D` for the derivative by :math:`v`.

- *A power series in* :math:`G = e^{-w}`, :math:`w = e^{\pm v} \ge e^3`. :math:`D^4 e^{-u} =
  (u^4 - 6 u^3 + 7 u^2 - u) e^{-u}` for :math:`u = j w`, at most :math:`u^4 e^{-u}` in size,
  which is below :math:`3.2 \times 10^{-4}` at :math:`j = 1` and falls fast with :math:`j`.
  *Smallest, odds,* :math:`v \ge 3`: :math:`\psi = w + \log(1 - G)` and :math:`\lambda = v -
  \log(1 - G)`, so :math:`|\psi'''' - w|` and :math:`|\lambda''''|` are below
  :math:`4 \times 10^{-4}`. *Largest, hazards,* :math:`v \le -3`: :math:`\psi = -w + k(G)`
  with :math:`k = \log(-\log(1 - G) / G)`. For :math:`|G| \le \tfrac12`,
  :math:`|e^k - 1| \le 2 \log 2 - 1`, so :math:`|k| < \tfrac12`, and by Cauchy's inequality
  its coefficients are at most :math:`2^j / 2`. And :math:`\lambda = -v + \log(1 + G
  k'(G))`, where :math:`|G k'| < 0.23` for :math:`|G| \le \tfrac18`, so that the
  coefficients are at most :math:`0.27 \times 8^j`. So both rests are below :math:`10^{-3}`.
- *A power series in* :math:`x = e^{-|v|} \le e^{-12}`, *where* :math:`D^4 x^j = j^4 x^j`.
  *Smallest, odds,* :math:`v \le -12`: :math:`\psi = v + \log((e^x - 1)/x)`, :math:`\lambda =
  -\log((1 - e^{-x})/x)`; both logs are below 1.3 in size for :math:`|x| \le 1`, and so are
  their coefficients. *Logistic, hazards,* :math:`v \le -12`: :math:`\psi = v + k(-x)`, with
  the :math:`k` above but for a sign, and :math:`\lambda = \log \psi'`. All are below
  :math:`10^{-4}`.
- *Logistic and largest, hazards,* :math:`v \ge 12`. :math:`H = v + r(e^{-v})`, with
  coefficients of :math:`r` of at most 1.3 in size (:math:`r = \log(1 + x)`, or
  :math:`-\log((1 - e^{-x})/x)`). So :math:`H^{(k)}` is below :math:`10^{-4}` for :math:`k =
  2, \dots, 5` and within that of 1 for :math:`k = 1`. With :math:`h_k = H^{(k)} / H`

  .. math::

      (\log H)'''' = h_4 - 4 h_3 h_1 - 3 h_2^2 + 12 h_2 h_1^2 - 6 h_1^4 ,

  which is below :math:`6/12^4 + 10^{-4} < 10^{-3}`, and so is that of :math:`\lambda = \log
  H' - \log H`.
- *Normal,* :math:`|v| \ge 8`. Let :math:`v \ge 8` and let :math:`T > 0` have the density
  :math:`e^{-v t - t^2/2}` over its integral :math:`K = (1 - \Phi)/\varphi`. The derivatives of
  :math:`\log K` are, but for the sign, the cumulants :math:`\kappa_k` of :math:`T`. As
  :math:`E T^k \le (k! / v^{k+1}) / K` and :math:`v K \ge v^2 / (v^2 + 1)`: :math:`\kappa_1
  \le 1/v`, :math:`E T^2 < 0.032`, :math:`E T^3 < 0.012`, :math:`E T^4 < 0.006`. So
  :math:`\kappa_2 < 0.032`, :math:`|\kappa_3| \le E T^3 + \kappa_1^3 < 0.014`, and
  :math:`|\kappa_4| \le \max(E T^4 + \kappa_1^4, \, 3 \kappa_2^2) < 0.0063`. Now
  :math:`H = v^2/2 - \log K` and a constant, so that :math:`H' = v + \kappa_1`, :math:`H'' = 1 -
  \kappa_2`, :math:`H''' = \kappa_3` and :math:`H'''' = -\kappa_4`. *Hazards,* :math:`v \ge 8`:
  :math:`H \ge 32`, :math:`h_1 < 0.255`, :math:`h_2 \le 0.032`, and the formula above gives
  :math:`|\psi''''| < 0.06`; :math:`\lambda = \log H' - \psi`, :math:`\log H' = -\log K`, gives
  0.07. *Odds,* and *hazards for* :math:`v \le -8`: here :math:`\psi` and :math:`\lambda` are a
  function of degree two, :math:`\pm \log K` and a power series in a :math:`1 - \Phi(|v|)` below
  :math:`10^{-15}`, whose derivatives are below :math:`10^{-10}`. So both are below 0.01. :math:`\blacksquare`

**Rounding.** The best :math:`\gamma` is taken to where Newton's next step promises less
than :math:`10^{-20}`, and :math:`10^{-12}` of the sizes of the terms is added to each
ceiling. *Not proven:* that this bounds all rounding.

What is not proven here
-----------------------

- *Truncation*, but for late entry in Part 2.
- *Parts 1 to 3:* that the slopes are computed as closely as the ceiling allows for.
- *Part 3:* groups without an exact failure; covariates that are measurements.
- *Part 4:* what happens with a way out that is no separation; equality in Theorems 11 and
  12; the most peaks there can be, any condition for one peak; data without an exact
  failure.
- *Part 5:* a bound on all rounding.
- *Not treated:* a Gamma or a Gompertz baseline under the odds, a Gamma under the hazards, a
  DiscreteWeibull under the odds, and baselines of three parameters.
