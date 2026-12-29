:orphan:

The Cox Partial Likelihood
==========================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 3, 5, 6, 7 and 8; Lemmas D and E.
In Lean with limits: Theorem 4 (left out: CoxAalen: that the equations are this slope is
Theorem 22 of the page on the fits by other measures, which is not used or shown here).
Everything else is worked out here, and Lean has not checked it, also where this page
calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

This page says when the partial likelihood of ``CoxPH`` has a best answer, when
it has only one, and how a fit is proven to have reached it. It covers every way
of handling ties (``breslow``, ``efron``, ``exact`` and
``kalbfleisch-prentice``), strata, late entry, start-stop rows, counts and
weights, and the fits that maximise the same function: a case-cohort sample,
matched sets, a cause among several, ``FineGray``, ``CoxAalen`` where it
stratifies, and the penalised fits.

*What is known.* For failures at different ages the condition is Jacobsen's
(*Existence and Unicity of MLEs in Discrete Exponential Family Distributions*,
Scandinavian Journal of Statistics 16, 1989). It is quoted, as two conditions that are
the two halves of Theorem 2 (only 0 is level, and only 0 never falls), in section 3.1 of
H. Ye, X. Zhang and H. Zhou, *A Modern Theory for High-dimensional Cox Regression Models*, `arXiv:2204.01161
<https://arxiv.org/abs/2204.01161>`_. Jacobsen's paper itself was not at hand.
That the likelihood runs off where a covariate separates the failures is known as
monotone likelihood. Nothing here is claimed to be new. The proofs are written
out so that each can be compared with what the code does, ties and weights
included.

What is proven
--------------

.. list-table::
   :header-rows: 1
   :widths: 34 22 22 22

   * - Fit
     - Existence
     - One best answer
     - The fit in hand
   * - ``CoxPH``, any ties, strata, late entry, counts and weights
     - exact (Theorem 2)
     - exact (Theorem 2)
     - Theorem 7; Theorem 8 for exact ties
   * - Each cause of several; ``FineGray``; matched sets; ``CoxAalen`` where the
       additive covariates only divide the units into groups
     - exact (Theorem 4)
     - exact (Theorem 4)
     - Theorem 7; the root's own check for ``CoxAalen``
   * - A case-cohort sample by ``prentice``, ``lin-ying``, ``barlow`` and
       ``borgan-ii``
     - exact (Theorem 4)
     - exact (Theorem 4)
     - Theorem 7
   * - A case-cohort sample by ``self-prentice`` and ``borgan-i``
     - exact (Theorem 5)
     - exact (Theorem 5)
     - Theorem 7
   * - Penalised
     - exact (Theorem 6)
     - yes with some ridge on every column that is penalised; false in general
       for a lasso alone (Theorem 6)
     - not proven here

The likelihood
--------------

Row :math:`i` has the covariates :math:`z_i`, a stratum, and is watched after
:math:`l_i` and up to :math:`x_i`, where it fails or is still running. Several
rows can be stretches of one unit: nothing below asks whose a row is. A count
:math:`n` stands for :math:`n` equal rows. An *event* is a stratum with an age at
which something failed in it. Its *risk set* :math:`R` holds the rows of the
stratum with :math:`l_i < t \le x_i`. Of these, :math:`D` are the :math:`m` that
fail there, and :math:`S`, the *survivors*, are the others. Let
:math:`\eta_i = \beta' z_i`. The log partial likelihood :math:`\ell` is a sum of
one term for each event:

*Breslow's ties, and Efron's.*

.. math::

    \sum_{i \in D} w_i \eta_i - \sum_k c_k \log \sum_{i \in R} a_{ki} e^{\eta_i} ,
    \qquad \sum_k c_k = \sum_{i \in D} w_i ,

with every :math:`c_k > 0` and :math:`a_{ki} > 0`. For Breslow there is one
:math:`k` and :math:`a_i = w_i`. For Efron :math:`k = 0, \ldots, m - 1`,
:math:`c_k` is the mean weight of the deaths, and :math:`a_{ki}` is :math:`w_i`
for a survivor and :math:`(1 - k / m) w_i > 0` for a death. Weights are above 0
(the code refuses one that is not), and are 1 if none are given. The theorems hold with
strata and weights together, which the code does not take together.

*Kalbfleisch and Prentice's ties.*

.. math::

    \sum_{i \in D} \eta_i - \log \sum_{A \subset R, \, |A| = m}
    \exp \sum_{i \in A} \eta_i .

*Exact ties.* The log of the chance that all of :math:`D` come before all of
:math:`S`, for independent exponential lives with the rates :math:`e^{\eta_i}`.
With no survivor it is 0. The code takes these two without weights only.

With one death all four are the same.

Concave, and where it is level
------------------------------

For a direction :math:`d` of the coefficients let :math:`v_i = d' z_i`. Call
:math:`d` *level at an event* if

- (Breslow, Efron) :math:`v` is the same for every row of :math:`R`;
- (Kalbfleisch-Prentice, exact) the same, or :math:`S` is empty.

Call it *level* if it is so at every event.

**Theorem 1.** :math:`\ell` *is concave. If* :math:`d` *is level at an event, the
term of that event does not change along* :math:`d`, *from any* :math:`\beta`.
*If not, the term's second derivative along* :math:`d` *is below 0 everywhere.*

*Proof of it for the first three.* Let :math:`g(s) = \log \sum_i a_i e^{\eta_i + s v_i}`
with :math:`a_i > 0`. Its second derivative is the variance of :math:`v` under
weights that are all above 0. So it is at least 0, and it is 0 only if :math:`v`
is one number, and then at every :math:`s`. For Breslow and Efron, a term is
linear less a sum of such :math:`g`, each over :math:`R`. If :math:`v` is one
number :math:`u` on :math:`R`, the term moves by
:math:`u \sum_D w_i - u \sum_k c_k = 0`.

For Kalbfleisch and Prentice, :math:`g` is over the groups :math:`A` of
:math:`m` rows, with the sums of :math:`v` over them. With no survivor there is
one group, :math:`D`, and the term is 0. Else :math:`1 \le m < |R|`, and any two
rows of :math:`R` can be exchanged in a group that holds one of them and not the
other. So the sums are one number only if :math:`v` is.

*Proof of it for exact ties.* With no survivor the term is 0. Else let :math:`T` be the
first age among the survivors, which is exponential with the rate
:math:`e^\lambda = \sum_S e^{\eta_i}`, and :math:`w = \log (T e^{\lambda})`. Along
:math:`d` let :math:`b_j(s)` be :math:`\eta_j - \lambda` for a death :math:`j`,
and :math:`h(y) = \log (1 - e^{-e^y})`. The chance is

.. math::

    P = \int e^{-U} dw , \qquad U(w, s) = e^w - w - \sum_{j \in D} h(w + b_j(s)) .

With :math:`y = \log x`, :math:`h' = x / (e^x - 1)`, which lies between 0 and 1
and falls as :math:`x` grows. So :math:`h' > 0 > h''`. The first derivative
:math:`b_j' = v_j - \bar v` with :math:`\bar v` the mean of :math:`v` over the
survivors, weighted by their rates, and :math:`b_j'' = -V`, with :math:`V \ge 0`
the variance there. Let :math:`E` and :math:`\mathrm{Var}` be under the density
:math:`e^{-U} / P`, and write :math:`h_j` for :math:`h(w + b_j)`. Differentiating
twice under the integral (every factor that comes down is bounded, for :math:`s`
in a bounded range),

.. math::

    (\log P)'' = E \sum_j \left( h_j'' b_j'^2 - h_j' V \right)
    + \mathrm{Var} \, f , \qquad f = \sum_j h_j' b_j' .

Lemma D, below, bounds the variance by :math:`E (f_w^2 / U_{ww})`. With
:math:`p_j = -h_j'' > 0`, :math:`f_w = - \sum_j p_j b_j'` and
:math:`U_{ww} = e^w + \sum_j p_j`. By Cauchy and Schwarz
:math:`f_w^2 \le \sum_j p_j \, \sum_j p_j b_j'^2`. So

.. math::

    (\log P)'' \le - E \left( \frac{e^w}{e^w + \sum_j p_j} \sum_j p_j b_j'^2
    + V \sum_j h_j' \right) \le 0 .

It is 0 only if :math:`V = 0` and every :math:`b_j' = 0`: :math:`v` is one number
on :math:`S`, and each death has that number too. If it is so,
:math:`b_j` does not move, and neither does :math:`P`. :math:`\blacksquare`

**Lemma D.** *Let* :math:`\rho = e^{-U} / P` *be the density above at one*
:math:`s`, *and* :math:`f` *as above. Then* :math:`\mathrm{Var} \, f \le
E (f'^2 / U'')`. (This is the inequality of Brascamp and Lieb on a line.)

*Proof.* Take the mean off :math:`f`; :math:`f'` stays. Let
:math:`\psi = \rho^{-1} \int_{-\infty}^w f \rho`, so that
:math:`(\psi \rho)' = f \rho`, which is :math:`f = \psi' - U' \psi`. All of
:math:`f`, :math:`f'`, :math:`\psi` and :math:`\psi'` are bounded: as :math:`U`
is convex, the part of :math:`\rho` beyond :math:`w`, over :math:`\rho(w)`, is at
most :math:`1 / |U'(w)|` on the side where :math:`\rho` falls away, so
:math:`|U' \psi| \le \max |f|` far out on both sides, where :math:`|U'|` is at
least a number above 0 (it tends to :math:`m + 1` on the left and grows without
end on the right). And :math:`\rho` goes to 0 at both ends. So the terms at the
ends of the integrals by parts are 0:

.. math::

    E f^2 = \int f (\psi \rho)' = - E (f' \psi) .

As :math:`f' = \psi'' - U'' \psi - U' \psi'` and
:math:`\rho (\psi'' - U' \psi') = (\psi' \rho)'`, the same number is
:math:`E (U'' \psi^2) + E \psi'^2`. So :math:`E (U'' \psi^2) \le E f^2`, and

.. math::

    E f^2 = - E \left( \frac{f'}{\sqrt{U''}} \sqrt{U''} \psi \right)
    \le \sqrt{E (f'^2 / U'')} \sqrt{E f^2} . \qquad \blacksquare

Which directions rise for ever
------------------------------

Say that :math:`d` *never falls at an event* if

- (Breslow, Efron) the deaths all have the same :math:`v`, and no survivor has a
  higher one: :math:`\min_D v = \max_R v`;
- (Kalbfleisch-Prentice, exact) no survivor has a higher :math:`v` than any of
  the deaths, :math:`\min_D v \ge \max_S v`, or there is no survivor.

**Lemma E.** *If* :math:`d` *never falls at an event, that event's term does not
fall along* :math:`d`, *from any* :math:`\beta`. *If not, it goes to*
:math:`-\infty` *along* :math:`d`, *from any* :math:`\beta`. *Every term has an
upper bound that does not depend on* :math:`\beta`.

*Proof.* For :math:`g` as above, the slope :math:`g'(s)` is a mean of :math:`v`.
It rises to :math:`\max v` as :math:`s` grows.

*Breslow and Efron.* So the term's slope falls to
:math:`\sum_D w_i v_i - \sum_D w_i \max_R v = \sum_D w_i (v_i - \max_R v)`. This is
0 if every death is at the maximum, and then the slope is at least 0 everywhere. It
is below 0 if not. The bound: the sum in a log is at least
:math:`\min_i a_{ki} \, e^{\max_R \eta}`, so the term is at most
:math:`- \sum_k c_k \log \min_i a_{ki}`.

*Kalbfleisch and Prentice.* The limit is :math:`\sum_D v` less the largest sum of
:math:`v` over :math:`m` rows of :math:`R`. That is 0 if no survivor is above a
death. If one is, exchanging the two gives a larger sum, and the limit is below 0.
The bound is 0, as :math:`D` is one of the groups.

*Exact.* The bound is 0, as it is the log of a chance. Let :math:`M = \max_S v`. If
every death has :math:`v_j \ge M`, divide all the rates by :math:`e^{s M}`, which
changes no order. As :math:`s` grows the deaths' rates do not fall and the
survivors' do not rise, so the chance does not fall. If some :math:`v_j < M`, the
chance is at most the chance that :math:`j` comes before a survivor with
:math:`v_i = M`, which is :math:`1 / (1 + e^{\eta_i - \eta_j + s (M - v_j)})` and
goes to 0. :math:`\blacksquare`

A best answer, and only one
---------------------------

Let :math:`N` be the directions that never fall at any event, and :math:`L` the
level ones. :math:`L` is a linear space and lies in :math:`N`.

**Theorem 2.** *The partial likelihood has a best answer if and only if every
direction that never falls at any event is level at every event,* :math:`N = L`.
*If so, the best answers are one of them plus all of* :math:`L`, *so there is only
one if and only if* :math:`L = \{0\}`. *If not, there is none, and the likelihood
rises for ever along each direction in* :math:`N` *and not in* :math:`L`, *from
any coefficients.*

*Proof.* Let :math:`d` be in :math:`N` and not in :math:`L`. No term falls along
:math:`d`, and at least one has a second derivative below 0 everywhere. A function
that never falls and is strictly concave rises everywhere. So no
:math:`\beta` is best.

Let :math:`N = L`. By Theorem 1 :math:`\ell` does not change along :math:`L`, so
look at the :math:`\beta` at right angles to it. A direction :math:`d \ne 0` among
them is not in :math:`L`, so not in :math:`N`. By Lemma E some term goes to
:math:`-\infty` along it, and the others are bounded above. By Lemma A of
:doc:`semiparametric` there is a highest value. By Theorem 1 :math:`\ell` is
strictly concave there, as no :math:`d \ne 0` is level, so there is one highest
point. :math:`\blacksquare`

:math:`L = \{0\}` says that the differences :math:`z_i - z_j` of rows in one risk
set (for Kalbfleisch-Prentice and exact ties, of an event with a survivor), of all
events together, span the space of the coefficients.

**It is not enough that the covariates have full rank**, not even after their
means are taken off. ``CoxPH.fit([1, 2, 3], [[1], [0], [0]], c=[1, 0, 0])`` has a
covariate that varies, but its one unit with a 1 has left before the first
failure. Of the units at risk together at a failure none differ, and the
likelihood is the same at every :math:`\beta`. The same comes of a covariate that
marks the strata, and of late entry.

How ties change the answer
--------------------------

**Theorem 3.** *(a) Efron's condition is Breslow's, for existence and for one best
answer, and the weights enter neither. (b) So is that of the exact ties
Kalbfleisch and Prentice's. (c) If there is a best answer with the exact ties, there
is one with Breslow's, and if it is the only one there, so is Breslow's. (d) Neither
holds the other way round. (e) With no two failures of a stratum at one age all four
are the same.*

*Proof.* (a), (b): the definitions of :math:`N` and :math:`L` are the same and name no
weight. (e): with one death, and so :math:`\min_D v` that death's own, "never falls"
says the same in both; and with one death and no survivor :math:`v` is one number.

(c) Write :math:`N_B, L_B` and :math:`N_E, L_E` for the two. :math:`L_B \subset L_E`
and :math:`N_B \subset N_E`, by their definitions. Let :math:`N_E = L_E` and
:math:`d` be in :math:`N_B`. Then :math:`d` is in :math:`L_E`, so :math:`v` is one
number on every risk set with a survivor. On one without, :math:`R = D`, and
:math:`d` in :math:`N_B` says that the deaths have the same :math:`v`. So :math:`d`
is in :math:`L_B`, and :math:`N_B = L_B`. If :math:`L_E = \{0\}`, so is
:math:`L_B`.

(d) *Existence.* Units with the covariate 3, 2, 1 and 0. The first two fail at 2, and
the others are still running at 5 and 6. Both deaths are above both survivors, so
with the exact ties the coefficient runs off. They are not level: Breslow's and
Efron's terms go to :math:`-\infty` on both sides, and there is a best answer.
*One best answer.* Two units with the covariates 1 and 0 fail together, and nothing
else is at risk. Breslow's term is :math:`\beta - 2 \log (1 + e^\beta)`, highest at 0
alone. With the exact ties the likelihood is 1 at every :math:`\beta`.
:math:`\blacksquare`

In words: with the exact ties a failure has to be at or above every *survivor*. With
Breslow's or Efron's it has to be at or above everything at risk, the others that
fail with it included. So these two can hold a coefficient back only by comparing
units that failed together with each other, in an order the data do not tell.

The fits that use it
--------------------

**Theorem 4.** *Theorem 2 holds, word for word, for these, with the rows named.*

- *Start-stop rows* (``CoxPH`` with time-varying covariates). Each stretch is a row.
  Nothing above used that rows are different units.
- *One cause among several, by cause.* For each cause, a failure of another cause is a
  row still running at its age. The likelihood of all causes is the product, and each
  factor has coefficients of its own. So there is a best answer if and only if each
  cause has one.
- ``FineGray``. Breslow's term, where the risk set also holds every unit that failed
  of another cause before :math:`t`, with the weight :math:`G(t-) / G(x_i-)` in the
  sum, times its sampling weight. :math:`G` is the estimate of the chance of still
  being watched. The weight changes with the event, which :math:`a_{ki}` allows. It is
  above 0: :math:`G` drops to 0 only at an age at which everything still watched leaves,
  and then nothing fails later. In a stratified fit that is so in each stratum, with
  its own :math:`G` or one for all. (With late entry the weight has a second factor,
  for the entries, and the code refuses data in which either is 0 at an age where it is
  needed.) So each failure of another cause is a row that is at risk at every later
  event of its stratum.
- *Matched sets* (``fit_nested_case_control``). Each set is a stratum with one event,
  the cases against the controls. Its ``exact`` is the form of Kalbfleisch and Prentice.
  A set without a case has no event. One without a control is left out: with
  ``exact`` its term is 0, and with the two others leaving it out is a choice.
- ``fit_case_cohort`` by ``prentice``, ``lin-ying``, ``barlow`` *and* ``borgan-ii``.
  Breslow's or Efron's term, of the sampled rows with weights above 0. For
  ``prentice`` a case from outside the subcohort is at risk at its own event alone,
  which is a late entry.
- ``CoxAalen`` *where the additive covariates only divide the units into groups.* Its
  equations are the slope of a Cox likelihood stratified by the groups, with Breslow's
  ties (Theorem 22 of the page on the fits by other measures), over the failures up to
  the last age that it uses. A failure after that age is a row still running. So the
  equations have a root if and only if :math:`N = L`, and one root if and only if
  :math:`L = \{0\}` as well.

*Proof.* Each is a sum of terms of the form above, with every :math:`a_{ki} > 0` on
the risk set named. The proofs of Theorems 1 and 2 used nothing else. For
``CoxAalen``: a concave function with a continuous slope is highest exactly where the
slope is 0. :math:`\blacksquare`

A case that can be missing from its own risk set
------------------------------------------------

Self-Prentice's pseudo-likelihood compares each case with the subcohort at risk at its
age. A case from the subcohort is one of these. A case from outside it is not, and is in
no risk set at all. ``borgan-i`` does the same with weights by stratum. For case
:math:`i` let :math:`Q_i` be the subcohort at risk. The code refuses data where one is
empty. Then

.. math::

    \ell = \sum_i \left( \eta_i - \log \sum_{k \in Q_i} a_k e^{\eta_k} \right) ,

and the term of a case from outside can rise without end: its :math:`v_i` can be above
all of :math:`Q_i`. So one case can gain what another loses, and it is the sum that decides.
Let

.. math::

    A(d) = \sum_i \left( v_i - \max_{k \in Q_i} v_k \right) , \qquad v = d' z .

**Theorem 5.** *Let* :math:`L` *be the directions with* :math:`A(d) = 0` *and*
:math:`v` *one number on each* :math:`Q_i`. *There is a best answer if and only if*
:math:`A(d) < 0` *for every* :math:`d` *not in* :math:`L`. *If so, the best answers are
one of them plus all of* :math:`L`.

*Proof.* As in Theorem 1 :math:`\ell` is concave along :math:`d`, with a second
derivative that is 0 everywhere if :math:`v` is one number on each :math:`Q_i`, and
below 0 everywhere if not. As in Lemma E its slope falls to :math:`A(d)`. If
:math:`A(d) > 0`, :math:`\ell` goes to :math:`+\infty`. If :math:`A(d) = 0` and
:math:`d` is not in :math:`L`, the slope falls to 0 and is strictly falling, so it is
above 0 everywhere. In both cases there is no best answer. If :math:`A(d) < 0`,
:math:`\ell` goes to :math:`-\infty`. Along :math:`d` in :math:`L` the slope is
:math:`A(d) = 0` everywhere. :math:`L` is a linear space, as :math:`A` is linear where
:math:`v` is one number on each :math:`Q_i`. The rest is as in Theorem 2.
:math:`\blacksquare`

:math:`N` and :math:`L` cannot be read off one event at a time here. That no case is
below the highest of its :math:`Q_i`, and something is not level, is enough for there
to be no best answer. It is not needed. Eight units, the first five the subcohort of a
cohort of 40:

.. list-table::
   :header-rows: 1
   :widths: 28 9 9 9 9 9 9 9 9

   * - Age
     - 4
     - 7
     - 2
     - 8
     - 1
     - 6
     - 3
     - 5
   * - Covariate
     - 0
     - 2
     - 2
     - 2
     - 0
     - 2
     - 3
     - 3
   * - Known
     - runs
     - runs
     - failed
     - failed
     - failed
     - failed
     - failed
     - failed
   * - Less the highest at risk in the subcohort
     -
     -
     - 0
     - 0
     - -2
     - 0
     - 1
     - 1

The last row adds up to 0, so the likelihood rises for ever, though one case is
below three units of the subcohort.

A penalty
---------

The penalised fits maximise :math:`\ell - P`, with :math:`P` the sum over the columns
of :math:`\kappa_j (\alpha |\beta_j| + (1 - \alpha) \beta_j^2 / 2)`, in the units of
the covariates that the fit uses, or with :math:`\alpha` times a multiple above 0 of
the length of the coefficients of a group for a penalty by groups. A column with
:math:`\kappa_j = 0` is *free*. Let :math:`F` be the directions that move free columns
only.

**Theorem 6.** *There is a best answer if and only if every direction of* :math:`F` *in*
:math:`N` *is in* :math:`L`. *So there always is one where every column is penalised. If*
:math:`L \cap F = \{0\}` *and* :math:`\alpha < 1`, *there is only one. With*
:math:`\alpha = 1` *there is only one if* :math:`L = \{0\}`, *and there can be more if
not.*

*Proof.* :math:`\ell - P` is concave. Along a direction not in :math:`F`, :math:`P`
grows at least as fast as a multiple of the distance, and :math:`\ell` is bounded above
(Lemma E), so :math:`\ell - P` goes to :math:`-\infty`. Along one in :math:`F` the
penalty does not move, and :math:`\ell` does as in Theorem 2: it rises for ever if the
direction is in :math:`N` and not in :math:`L`, stays if it is in :math:`L`, and goes to
:math:`-\infty` if it is not in :math:`N`. So in the first case there is none. If not,
:math:`\ell - P` does not move along the linear space :math:`L \cap F`, goes to
:math:`-\infty` along every other direction, and has a highest value as in Theorem 2.

Let :math:`d \ne 0`. With :math:`\alpha < 1` and :math:`d` not in :math:`F` the
squares are strictly convex along :math:`d`. For :math:`d` in :math:`F` and not in
:math:`L`, :math:`\ell` is strictly concave along it. So with
:math:`L \cap F = \{0\}` no two points are both highest. With :math:`L = \{0\}`
:math:`\ell` is strictly concave alone. :math:`\blacksquare`

*An example of more than one.* A covariate given twice, with a lasso alone. Where the
best sum of the two coefficients is :math:`b > 0`, every :math:`(b_1, b - b_1)` with
:math:`0 \le b_1 \le b` has the same likelihood and the same penalty. The fit reports
one of them, and that it could not verify it. With any ridge the two are equal.

The ceiling behind "verified"
-----------------------------

Let :math:`\hat\beta` be where the search stopped, :math:`I` minus the second
derivative of :math:`\ell` there, positive definite, :math:`I^{-1} = K K'`, and
:math:`g` the slope. Let :math:`\lambda = |K' g|`. Let :math:`\rho` be the largest
difference between two of the numbers :math:`u' K' z_i`, over the rows and over every
:math:`u` of length 1, times :math:`m` for Kalbfleisch and Prentice's ties, with
:math:`m` the most deaths at one event.

**Theorem 7.** *For Breslow's, Efron's and Kalbfleisch and Prentice's ties, and for
Self-Prentice's form: if* :math:`y = \lambda \rho < 1`, *there is one best answer, and*
:math:`\ell` *is nowhere above its value at* :math:`\hat\beta` *by more than*

.. math::

    \frac{y + (1 - y) \log (1 - y)}{\rho^2} .

*Proof.* Go from :math:`\hat\beta` along :math:`K u`, and let :math:`q(t)` be
:math:`\ell` at the distance :math:`t \ge 0`. Then :math:`q''(0) = -1` and
:math:`q'(0) \le \lambda`. :math:`-q''` is a sum of variances, times numbers above 0, and
:math:`-q'''` the same sum of third central moments. A third central moment is in size
at most the variance times the range. So :math:`|q'''| \le \rho \, (-q'')`, which gives
:math:`-q''(t) \ge e^{-\rho t}`, and, integrating twice,

.. math::

    q(t) - q(0) \le \lambda t - \frac{e^{-\rho t} + \rho t - 1}{\rho^2} .

(For the groups of :math:`m` rows, two sums of :math:`m` numbers differ by at most
:math:`m` times the range.) The right side is highest where
:math:`e^{-\rho t} = 1 - y`, with the value stated. As :math:`y < 1`, it goes to
:math:`-\infty` in every direction at one rate, so :math:`\ell` has a highest point; and
it is the only one, as :math:`-q'' > 0` along every line through :math:`\hat\beta`, so
that no direction is level. :math:`\blacksquare`

So the ceiling proves existence too, whatever was asked of the data before. The bound on
the third moment is Bach's for the logistic likelihood, as the code says.

**Theorem 8.** *With the exact ties, Theorem 6 of the page* Proofs That a Fit Has a
Solution *holds of* :math:`\ell`, *with slopes that are as near to the true ones as
Theorem 10 of* :doc:`semiparametric` *says.*

*Proof.* That theorem asks that :math:`\ell` is concave on the whole space, which is
Theorem 1 here, and that the slopes are within a stated distance.
:math:`\blacksquare`

What the code asks, line by line
--------------------------------

*The rows* (``cox_separation._RiskSets``). A row is a survivor at the events of its
stratum with :math:`l_i < t \le x_i`, its own failure left out, and a death at its own.
That is :math:`S` and :math:`D`. Rows with a count of 0 are not there.

*The conditions* (``_holds``). For every survivor and all of its events, :math:`v` is
not above the lowest death. For Breslow and Efron, the deaths of an event are level. That
is "never falls" at every event. "Strict" is: some survivor is below the highest death
of an event where it is at risk. Where the conditions hold that is "not level":

- Breslow, Efron: the deaths are level and nothing is above them, so :math:`v` is one
  number on :math:`R` unless a survivor is below.
- Kalbfleisch-Prentice, exact: if every survivor of an event is at or above the highest
  death, and none is above the lowest, all are one number. If not, one is below the
  highest.

An event with no survivor is never strict. That is right: for the first two its deaths
are level, for the others it says nothing. With no survivor at all, no run-off is found,
and there is none.

*Coefficients that nothing tells* (``_cox_aliased``) are left out, before anything is
asked, and are reported as not estimated. The columns kept and :math:`L` together span
the space, and :math:`N + L = N`. So asking :math:`N = L` of the kept columns alone, among
which only 0 is level, is asking it of all. Which columns to leave out is decided from
the information at 0, which by Theorem 1 is level in the same directions as at any other
:math:`\beta`. The code compares it with rounding, so **that it is decided rightly for
covariates that differ by hardly more than rounding is not proven**.

*The refusal* (``proven_runoff``). A direction is refused on only if it meets the
conditions in whole numbers and fractions, the covariates read as the decimals they are
written as. So no data with a best answer are refused. The search for the direction is
in ordinary numbers, and is made where the ceiling below proves nothing, or where the
fit went so far that its derivatives may be rounding. **That it finds every one is not proven.** What it misses is not
called proven: by Theorem 7 the ceiling holds only where there is a best answer (up to
the rounding below), and such a fit ends as "no finite maximum", "unverified" or "not
proven".

*A fit with free columns* (``_refuse_unpenalised``) asks this of the free columns, the
others held. That is :math:`F \cap N` against :math:`F \cap L`, as in Theorem 6.

*Self-Prentice and* ``borgan-i``. The code first asks whether no single case is below the
highest of its :math:`Q_i`, with something not level (``case_cohort._refuse_separated``).
That is enough for there to be no best answer, and not all of Theorem 5. So where the
ceiling below proves nothing it asks for the sum (``_case_cohort_exists``). Let
:math:`s(d) = \sum_i (v_i - \bar v_i)`, with :math:`\bar v_i` the plain mean of
:math:`v` over :math:`Q_i`. A mean is at most the maximum, and equal to it only where
all are one number. So :math:`s(d) \ge A(d)`, and :math:`s(d) = A(d)` only if
:math:`v` is one number on each :math:`Q_i`. Of the directions with
:math:`A(d) \ge 0`, those with :math:`s(d) > 0` are therefore exactly those outside
:math:`L`. A linear programme makes :math:`s` as large as it can be where
:math:`A(d) \ge 0`, and data are refused only on a direction that meets both in
fractions. For the eight units above both are refused. The fit by ``prentice`` has a best
answer, 0.467. Its standard error is taken at
the Self-Prentice answer, and as there is none it is ``nan``, with a warning.

*The ceiling* (``maximum_proof.log_sum_exp_shortfall``). It is the number of Theorem 7.
:math:`\rho` is taken as twice the radius of a ball that holds every :math:`K' z_i`,
which is at least the :math:`\rho` above (times :math:`m` for Kalbfleisch and
Prentice's ties). For :math:`y < 10^{-3}` it uses
:math:`\lambda^2 (1 + y / 3 + y^2 / 5) / 2`. The series of the formula is
:math:`\lambda^2 \sum_{k \ge 2} y^{k - 2} / (k (k - 1))`, which is
:math:`\lambda^2 (1 + y / 3 + y^2 / 6 + y^3 / 10 + \cdots) / 2`. The terms from
:math:`y^3` on add up to at most :math:`y^3 / (10 (1 - y))`, less than
:math:`y^2 / 30`. So it is no lower. An allowance for rounding is added to
:math:`\lambda`, and where it would be more than a hundredth of the information nothing
is called proven. **That the allowance covers every rounding error is not proven.**

How it was tested
-----------------

``surpyval/tests/univariate/regression/test_cox_best_answer.py`` has the theorems
against the likelihood itself. With whole-number covariates and
:math:`e^\beta = X` a fraction, each likelihood is a fraction. In 300 random samples
of one covariate, with ties, late entry, strata and counts, for each of the four ways of
ties and both signs, it is compared at :math:`X = 2^{200}` and :math:`2^{201}`: it has
risen, stayed or fallen as Lemma E and Theorem 1 say, and its log curves down unless the
direction is level. The same is done for Theorem 5.

For two covariates, every direction in which two units at risk together are level, the
directions at right angles to these, and one between each two neighbours, are tried in
whole numbers, by code that shares nothing with the package. In 120 samples and each of
the four ways of ties, ``CoxPH.fit`` refuses the data exactly where one of them rises for
ever, is "verified" in all the others, and leaves out as many coefficients as Theorem 2
says cannot be told. A longer run of the same, 1,970 samples and 7,880 fits, had no
exception. Nor had 500 samples of matched sets by ``fit_nested_case_control``, with each
of its three ways of ties, tried once.

What is not proven
------------------

- That the searches as they are run always arrive. (Lemma B of :doc:`semiparametric`
  says that a climb with halved steps does, where there is a best answer.) The fit is
  proven afterwards.
- That the search for a direction (that for the sum of Theorem 5 included) finds every
  one, and that the columns to leave out are told rightly where they differ by hardly
  more than rounding.
- That the allowance for rounding in the ceiling covers every operation; and what
  :doc:`semiparametric` leaves open for the slopes with exact ties.
- A ceiling for the penalised fits, and for ``CoxAalen``.
- ``CoxAalen`` with other additive covariates, whose equations can have several roots.
