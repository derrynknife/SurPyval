:orphan:

Proofs: Imperfect Repair
========================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1, 2, 3, 4, 5 and 6; Theorems 1, 2, 3, 4,
5, 7, 9, 10, 11, 15, 16, 17, 18 and 20. In Lean with limits: Theorem 6 (left out: the
table of published data, whose numbers are a program's, and the formula for the slope at
``q = 0`` above it); Theorem 8 (left out: (1): that the two means are means of the rows'
own, where a failure is tied (its row has the weight 0)); Theorem 12 (left out: a
failure at age 0 under CoxLewis); Theorem 13 (left out: that the ranges of the search
hold every value: Theorem 5 (a) of the page on the general prover); Theorem 19 (left
out: khovanskii's theorem, which the page quotes: it is not proven, but a hypothesis
with a name (``Khovanskii``, RepairPfaff), for two equations in the plane and without
its number. No code uses Theorem 19). Everything else is worked out here, and Lean has
not checked it, also where this page calls it proven. :doc:`/What Is Proven` says what
the difference is.

.. (the end of what Lean has)

The models are ``GeneralizedRenewal`` (Kijima I and II), ``ARA``, ``ARI`` and
``GeneralizedOneRenewal`` (G1), and the four with covariates
(``ProportionalIntensityRenewal``, ``ProportionalIntensityARA``,
``ProportionalIntensityARI``, ``ProportionalIntensityG1Renewal``). For each: when
there is a best answer, how many peaks there can be, whether a climb gets to
the best, and what is proven of a fit in hand. The pattern, and the two lemmas
that G1 uses, are in :doc:`../Proofs That a Fit Has a Solution`.

.. list-table:: What is proven here
   :header-rows: 1
   :widths: 24 26 20 30

   * - Model, life or baseline
     - Best answer exists
     - Peaks
     - The fit in hand
   * - G1: Weibull, Exponential, Rayleigh, LogNormal, LogLogistic (with
       covariates: the first three)
     - Exactly when (Theorem 1)
     - One (Theorem 1)
     - Every fit (Theorem 2)
   * - ARA, any memory: Weibull, Rayleigh; any covariates
     - Exactly when (Theorem 3)
     - Weibull: more than one (Theorem 6); a bound for each number of rows, of no
       practical use, without covariates (Theorem 19). Rayleigh, memory
       1, no covariates: one (Theorem 7)
     - No covariates, or groups: Theorems 8 and 11. One number: with
       boxes (Theorem 13)
   * - Kijima I and II: Weibull, Rayleigh; any covariates
     - Exactly when (Theorems 4 and 5)
     - The same (Theorem 7: Kijima I)
     - The same, with Theorems 9 and 10 (Weibull) or 15 (Rayleigh)
   * - ARI, any memory: power law, Duane, CoxLewis; any covariates
     - Exactly when (Theorem 12)
     - More than one, the most not known
     - With boxes (Theorem 13)
   * - An Exponential life (ARA, Kijima)
     - Yes, for every repair alike
     - Not one: every repair is as good
     - Closed form (Theorem 18)
   * - Any other life
     - Not proven. Data with none: Theorems 1 (G1), 16 and 17
     - Not known
     - Not proven

"With boxes" means that it also rests on Theorem 5 of
:doc:`/proofs/general_prover`, the proof of the search in boxes
(:mod:`surpyval.utils.box_proof`).

The data and the likelihoods
----------------------------

Item :math:`i` is watched from new. Its rows, in order, are gaps
:math:`x_r \ge 0`: each ends in a failure, but for the last, which may end with
the item still running. The first gap of an item is above 0. A row with
:math:`x_r = 0` that ends without a failure says nothing and is left out.
:math:`F` is the set of rows that end in a failure and :math:`N \ge 1` their
number. :math:`z_r` are the covariates of the row's item, none or some; columns
that a constant and the others make up are left out, so that the vectors
:math:`(1, z_r)` over the rows span their space. Some row is not its item's
first: otherwise nothing depends on the repair, and every repair is as good.

The theorems are about exact numbers, and a gap is worked out as a difference of
two ages: of 12.3, 24.6 and 36.9 the third gap can come out as
12.299999999999997. So where a condition asks whether two ages or gaps are the same,
the code takes them as the same if they differ by less than :math:`2^{-50}` of the ages
that they come from. Data that near to having no best answer are refused as if they had
none: their likelihood is highest at a shape of :math:`10^{15}`.

**Ages.** In the Kijima and ARA models a row starts at the age :math:`v_r` that
the repairs left the item at, and ends at :math:`u_r = v_r + x_r`. With
:math:`T` the time of the last failure before the row,

- Kijima I: :math:`v_r = q T`, with :math:`q \ge 0`;
- Kijima II: :math:`v_r = q (v + x)`, of the row before;
- ARA with memory :math:`m`: put :math:`q = 1 - \rho`, from 0 to 1. With the
  failure times :math:`T_1 < \dots < T_p` before the row (equal where the item
  failed twice at once) and :math:`d = \min(m, p)`, :math:`v_r = T_p - (1 - q)
  \sum_{j=0}^{d-1} q^j T_{p-j}`.

**Lemma 1.** *In all three* :math:`v_r(q) = \sum_{j=1}^{d_r} c_{rj} q^j` *with*
:math:`c_{rj} \ge 0`. *For an item's first row* :math:`d_r = 0` *and*
:math:`v_r = 0`; *for every other* :math:`d_r \ge 1` *and the last coefficient*
:math:`a_r = c_{r d_r}` *is above 0. So* :math:`v_r` *rises strictly from 0 for*
:math:`q > 0`, *and* :math:`v_r', v_r'' \ge 0`.

*Proof.* Kijima I: :math:`d_r = 1` and :math:`a_r = T \ge` the first gap. Kijima
II, by induction: the :math:`p`-th row after the first has :math:`v = \sum_{j=1}^p
q^j x_{(p-j+1)}`, with :math:`x_{(l)}` the item's :math:`l`-th gap, and the last
coefficient is the first gap. ARA: collect the powers of :math:`q`,

.. math::

    v_r = \sum_{j=1}^{d-1} q^j (T_{p-j+1} - T_{p-j}) + q^d \, T_{p-d+1} ,

in which every bracket is a gap. :math:`\blacksquare`

**The life.** Its hazard is :math:`k t^{b-1}` at the age :math:`t`, with
:math:`k, b > 0`. For a Weibull :math:`k = b / \alpha^b` and :math:`b = \beta`,
one-to-one and smooth both ways. A Rayleigh has :math:`b = 2`, an Exponential
:math:`b = 1`. A covariate multiplies the hazard: write :math:`\log k_r =
\eta_r = a + \gamma^{\mathsf T} z_r`. With

.. math::

    J_r(q, b) = \int_{v_r}^{u_r} t^{b-1} dt = \frac{u_r^b - v_r^b}{b} , \qquad
    L = \sum_{r \in F} \left[ \eta_r + (b - 1) \log u_r \right]
    - \sum_r e^{\eta_r} J_r

:math:`L(q, b, a, \gamma)` is the log-likelihood. It is continuous, with values in
:math:`[-\infty, \infty)`, wherever no failure has :math:`u_r = 0` and
:math:`b \le 1`.

**Lemma 2** (a scale of its own). *Let item* :math:`i` *have* :math:`N_i`
*failures,* :math:`J_i` *the sum of its* :math:`J_r`. *What its rows add to*
:math:`L` *is at most 0 if* :math:`N_i = 0`, *and otherwise at most*

.. math::

    P_i = (b - 1) \sum_{r \in F_i} \log u_r - N_i \log J_i + N_i \log N_i - N_i .

*Without covariates, or where the items of a group share* :math:`z` *and every
group has a* :math:`\eta` *that is free, the same holds of all items, or of each
group, with equality at the best* :math:`\eta = \log(N_i / J_i)`.

*Proof.* :math:`N_i \eta - e^{\eta} J_i` is highest at that :math:`\eta`.
:math:`\blacksquare`

So without covariates :math:`L` has a highest point exactly when

.. math::

    P(q, b) = (b - 1) \sum_F \log u_r - N \log \sum_r J_r(q, b) + N \log N - N

has one, and the two have the same peaks. For groups :math:`P` is the sum of such
terms.

**Lemma 3.** *At each* :math:`q`, :math:`P` *is strictly concave in*
:math:`b`. *Its slope is* :math:`\sum_F \log u_r - N \, E[\log t]`, *with*
:math:`E` *the mean over the ages* :math:`t` *that the rows run through, with the
density* :math:`t^{b-1} / \sum J_r`. *(For groups: summed over them.)*

*Proof.* :math:`\sum_r J_r = \int e^{(b - 1) \log t} d\mu(t)`, with :math:`\mu` the
length of time spent at each age. The second derivative of the log of such an
integral in :math:`b` is the variance of :math:`\log t` under that density, and
it is above 0, as the ages run through an interval. :math:`\blacksquare`

G1
--

The :math:`j`-th gap of an item (:math:`j = 0, 1, \dots`) is a life times
:math:`(1 + q)^j`, with :math:`q > -1`. For a life whose log has a location and a
scale, put

.. math::

    w = a + b \log x + g j , \qquad g = -b \log(1 + q) .

A failure adds :math:`\log b + h(w)` and a constant, and the end of a watch
:math:`\log[1 - \Phi(w)]`, with :math:`h = \log \varphi` one of :math:`w - e^w`
(Weibull; Exponential with :math:`b = 1`; Rayleigh with :math:`b = 2`),
:math:`-w^2/2` (LogNormal) and :math:`w - 2 \log(1 + e^w)` (LogLogistic). For the
first three, covariates that multiply the hazard add
:math:`\gamma^{\mathsf T} z` to :math:`w`. The map from :math:`(q,` life,
:math:`\gamma)` to :math:`t = (a, b, g, \gamma)` is one-to-one and smooth both
ways, onto :math:`b > 0`. Write :math:`w_r = t \cdot X_r` (where :math:`b` is
known, less that coordinate, and with a constant more). A gap of 0 that ends in a
failure has no log and is refused.

The :math:`X_r` span their space: first gaps have :math:`j = 0` and some row has
not. For :math:`b` to be told apart they also need :math:`\log x` not to be a mix
of the other columns on all rows; if it is, some direction moves no row but
:math:`b`, and it is one of those in Theorem 1.

**Theorem 1.** *The G1 log-likelihood has a highest point if and only if there is
no direction* :math:`e = (e_a, e_b, e_g, e_\gamma)` *with* :math:`e_b \ge 0`,
:math:`e \cdot X_r = 0` *at every failure,* :math:`e \cdot X_r \le 0` *at every
row that ends without one, and either* :math:`e_b > 0` *or* :math:`e \cdot X_r <
0` *at some row. It is then the only one, there is no other peak, and no other
point with a slope of zero.*

(In words: no maximum if *the trend runs off*, as the gaps that ended in a failure
are told apart from those that did not by how many failures came before (and the
covariates), as where no item failed twice; or if *the life gathers on one time*,
as some :math:`q` (and :math:`\gamma`) stretches one life to every gap that ended in
a failure, and to none longer than one that did not.)

*Proof.* *None if there is such an* :math:`e`. From any :math:`t` go to
:math:`t + s e`, :math:`s > 0`. No failure's :math:`w` moves, no other's rises.
So no row falls, and :math:`\log b` rises or some :math:`\log[1 - \Phi(w)]` does.
No point is the highest.

*One if there is not.* :math:`h` is strictly concave, and so is
:math:`\log[1 - \Phi]` (Lemma 1 of the page named above). So the log-likelihood is
concave, and halfway between two points it is their mean only if no
:math:`w_r`, and not :math:`b`, differs between them. As the :math:`X_r` and
the coordinate :math:`b` together span the space, it is strictly concave. That
gives the last sentence, as in Theorem 1 there. For a highest point take a
sequence :math:`t_k` that leaves every closed and bounded set of
:math:`\{b > 0\}`. If :math:`t_k` is bounded, :math:`b_k \to 0` along a part of
it, and :math:`N \log b_k \to -\infty` while no other term grows. If not, go to a
part on which :math:`|t_k| \to \infty` and :math:`t_k / |t_k| \to e`, with
:math:`e_b \ge 0`. Either some failure has :math:`e \cdot X_r \ne 0`. Then
:math:`|w_r| \ge \kappa |t_k|` in the end, and by Lemma 2 there it adds at most
:math:`C - B \kappa |t_k|`. Or some running row has :math:`e \cdot X_r > 0`, and
the same lemma bounds the chance of passing :math:`w_r`. The rest adds at most
:math:`C + N \log b_k \le C + N \log |t_k|`, so the sum goes to
:math:`-\infty`. Or neither: then :math:`e` is a direction as in the theorem,
unless :math:`e_b = 0` and no row moves, which the span rules out.
:math:`\blacksquare`

**Convergence.** By Theorem 1 the points as good as a start are a closed and
bounded set in :math:`b > 0`, and one point has a slope of zero. So Theorem 4 of
the page named above holds, with its proof: a climb of the kind described there
converges to the best answer from every start.

**Theorem 2.** (the fit in hand). *Let* :math:`t_0, \dots, t_n` *be points in*
:math:`b > 0`, *and weights* :math:`\omega_i > 0` *adding up to 1 with*
:math:`\sum \omega_i \nabla L(t_i) = 0`. *Then nowhere is* :math:`L` *above*
:math:`\sum_i \omega_i [L(t_i) - \nabla L(t_i) \cdot t_i]`.

*Proof.* By concavity :math:`L(t) \le L(t_i) + \nabla L(t_i) \cdot (t - t_i)`.
Take the weighted sum. :math:`\blacksquare`

``maximum_proof.ceiling`` works this out from the slopes at points close to the
fit. How it allows for the rounding of the slopes is in that module, and is not
proven here.

**Other lives.** Nothing above shows concavity. The "none" half of Theorem 1
holds where it uses no concavity: for any life, if the trend runs off
(:math:`e_b = 0`, no constant: a larger or a smaller :math:`q` raises the chance
of every running row, or leaves it at 1 for a life with a threshold, and leaves the
failures alone, which must then all be first gaps: no point is then the only
highest one, and none is the highest where some chance rises); and for a life that can gather around any one time with a share of the
units on each side that does not go to 0, if the second case holds. The converse
is not proven.

ARA
---

Say that a failure is *tied* if its gap is 0: the item failed twice at one time.
*The covariates separate* if there are :math:`(\alpha, \gamma)` with
:math:`\alpha + \gamma^{\mathsf T} z_r = 0` at every failure, at most 0 at every
row, and below 0 at some row. (A group of items without a failure does. Without
covariates it never happens, as :math:`N \ge 1`.) *One age explains the data at*
:math:`q` if there are :math:`(\alpha, \gamma)` with

.. math::

    \log u_r(q) = \alpha + \gamma^{\mathsf T} z_r \text{ at every failure,}
    \qquad
    \log u_r(q) \le \alpha + \gamma^{\mathsf T} z_r \text{ at every row.}

Without covariates: every failure is at one age, and no row ends at a higher one.

**Theorem 3.** *ARA with a Weibull life, any memory and any covariates, has a
highest point if and only if*

1. *no failure is tied,*
2. *the covariates do not separate, and*
3. *at no* :math:`q` *from 0 to 1 does one age explain the data.*

*With a Rayleigh life it has one if and only if the covariates do not separate.*

*Proof that each is needed.*

*1.* Let row :math:`s` be tied. Hold :math:`b = 1/2`, :math:`a` and
:math:`\gamma`, and let :math:`q \to 0`. By Lemma 1 :math:`u_s = v_s \to 0`, so
:math:`(b - 1) \log u_s \to \infty`. The other failures have :math:`u_r` bounded
above, so what they add is bounded below, and the :math:`J_r` stay bounded. So
:math:`L \to \infty`. (A perfect repair takes the item to age 0, where a falling
hazard is infinite.)

*2.* From any point move by :math:`s (\alpha, \gamma)` in :math:`(a, \gamma)`,
:math:`s > 0`. No failure's :math:`\eta` moves, no row's rises, and some row's
falls. That row has :math:`J_r > 0`, or is a tied failure, which cannot be, as its
:math:`\eta` does not move. So :math:`L` rises. No point is the highest.

*3.* At that :math:`q` take :math:`\eta_r = \log b - b (\alpha + \gamma^{\mathsf
T} z_r)`. Then

.. math::

    L = N \log b - \sum_F \log u_r - \sum_r e^{b (\log u_r - \alpha -
    \gamma^{\mathsf T} z_r)} \left[ 1 - (v_r / u_r)^b \right] ,

and the last sum is at most the number of rows. So :math:`L \to \infty` as
:math:`b \to \infty`.

*Proof that the three are enough.* Take any sequence of points. It is enough to
show that a part of it has :math:`L \to -\infty`, or a limit in the parameter
space. For then the points as good as some fixed one are a closed and bounded
set, on which :math:`L` is continuous. Go to a part with :math:`q_k \to q^*` in
:math:`[0, 1]` and :math:`b_k \to b^*` in :math:`[0, \infty]`. By 1 every gap is
above 0. Let :math:`\xi` be the smallest and :math:`\bar U` a bound on all ages,
and :math:`X_r = (1, z_r)`.

- :math:`b^* = 0`. *The life has no scale left.* An item with a failure has
  :math:`J_i \ge x^b / b`, with :math:`x` its first gap, and its :math:`\log u_r`
  are bounded. By Lemma 2 it adds at most :math:`C + N_i \log b_k \to -\infty`,
  and every other item at most a constant.
- :math:`0 < b^* < \infty`. Every :math:`J_r` tends to a number above 0. If
  :math:`(a_k, \gamma_k)` is bounded, a part of the sequence has a limit. If not,
  go to a part with :math:`(a_k, \gamma_k) / |(a_k, \gamma_k)| \to e`. If
  :math:`e \cdot X_r < 0` at a failure, or :math:`> 0` at any row, that row's
  :math:`\eta_r - e^{\eta_r} J_r`, or :math:`-e^{\eta_r} J_r`, goes to
  :math:`-\infty`, and the others are bounded above. If neither, then
  :math:`e \cdot X_r = 0` at every failure and :math:`\le 0` at every row. It is not 0 at
  every row, as the :math:`X_r` span the space and :math:`e \ne 0`. So the
  covariates separate, which 2 rules out.
- :math:`b^* = \infty`. *The life gathers on one age.* For :math:`b \ge 1`,
  :math:`1 - (v_r / u_r)^b \ge x_r / u_r \ge \delta = \xi / \bar U`. Write
  :math:`\eta_r = \log b - b \, y_r`, so that :math:`y_r = e_k \cdot X_r` with
  one vector :math:`e_k`, and :math:`w_r = \log u_r - y_r`. Then

  .. math::

      L \le N \log b + C + \sum_F b w_r - \delta \sum_r e^{b w_r} ,

  and for each failure :math:`b w_r - \delta e^{b w_r}` is bounded above. If a
  part of :math:`e_k` has a limit, so has every :math:`w_r`, some :math:`w_r^*`.
  By 3 there is a failure with :math:`w_r^* \ne 0` or a row with :math:`w_r^* >
  0`. That row's term is at most :math:`-c b` for some :math:`c > 0`, in the end,
  and beats :math:`N \log b`. If :math:`|e_k| \to \infty`, go to a part with
  :math:`e_k / |e_k| \to e`. As under the case before, 2, used for the direction
  :math:`-e` in :math:`(a, \gamma)`, gives a failure with
  :math:`e \cdot X_r \ne 0` or a row with :math:`e \cdot X_r < 0`, whose term is
  at most :math:`-c b |e_k|`.

*The Rayleigh.* Here :math:`b = 2`, and only the middle case is left. Tied
failures have :math:`J_r = 0`. They change nothing: the item's first gap is not
tied, has the same :math:`X_r`, and ended in a failure. Where a tied failure has
:math:`u_r \to 0`, :math:`\log u_r \to -\infty`. The proof that 2 is needed is as
above. :math:`\blacksquare`

Kijima I and II
---------------

Now :math:`q` has no upper end. As it grows, :math:`v_r` is close to
:math:`a_r q^{d_r}`. Hold :math:`c = (b - 1) \log q`: then :math:`b \to 1`, the
hazard is close to :math:`k_r e^{c d_r}`, and the model tends to one with a
*constant rate over each gap*, with the log-likelihood

.. math::

    F(a, \gamma, c) = \sum_{r \in F} (\eta_r + c \, d_r) - \sum_r x_r
    e^{\eta_r + c d_r} .

For Kijima I that is one rate for first gaps and another for all later ones. For
Kijima II the rate is multiplied by :math:`e^c` at every repair. No member of the
model is this law, but where :math:`c = 0`. Call :math:`B` the highest value of
:math:`F`. For Kijima I without covariates, with :math:`n_1` and :math:`n_2` the
failures that end first and later gaps and :math:`X_1, X_2` the time in each,

.. math::

    B = n_1 \log \frac{n_1}{X_1} + n_2 \log \frac{n_2}{X_2} - N .

**Lemma 4.** *Let no failure be tied, the covariates not separate, and some item
have failed twice. Then* :math:`F` *has a highest point, the points where it is
above any number are a bounded set, and*

- :math:`L` *comes as close to* :math:`B` *as asked for;*
- *along any sequence with* :math:`q_k \to \infty`, *the upper limit of*
  :math:`L` *is at most* :math:`B`.

*Proof.* *F.* It is concave. Take :math:`|(a_k, \gamma_k, c_k)| \to \infty` with
direction :math:`(e, \kappa)`, and :math:`D_r = e \cdot X_r + \kappa d_r`. As in
Theorem 3 (middle case) :math:`F \to -\infty`, unless :math:`D_r = 0` at every
failure and :math:`D_r \le 0` at every row. Then the item that failed twice has
:math:`e \cdot X = 0` from its first failure, and so :math:`\kappa = 0` from the
next, where :math:`d \ge 1`. What is left is :math:`e \cdot X_r = 0` at failures
and :math:`\le 0` at every row, and the covariates separate.

*The approach.* Let :math:`(a, \gamma, c)` be the highest point. If :math:`c =
0`, take :math:`b = 1`: then :math:`J_r = x_r`, and :math:`L = F = B` at every
:math:`q`. If not, take :math:`q \to \infty` and :math:`b = 1 + c / \log q`. In a
row with :math:`d_r \ge 1` put :math:`t = q^{d_r} s`. Then :math:`s` runs from
:math:`v_r / q^{d_r}` to :math:`u_r / q^{d_r}`, which both tend to
:math:`a_r > 0`, and :math:`t^{b-1} = e^{c d_r} s^{b-1}` with :math:`s^{b-1} \to
1`. So :math:`J_r \to x_r e^{c d_r}` and :math:`(b - 1) \log u_r \to c d_r`. In a
first row :math:`J_r = x_r^b / b \to x_r`. So :math:`L \to F(a, \gamma, c) = B`.

*The upper limit.* Go to a part with :math:`\varepsilon_k = b_k - 1 \to
\varepsilon^*` in :math:`[-1, \infty]`, and :math:`c_k = \varepsilon_k \log q_k`.

- :math:`\varepsilon^* = 0`. As above :math:`J_r = x_r e^{c_k d_r} (1 + o(1))`
  and :math:`\sum_F (b_k - 1) \log u_r = c_k \sum_F d_r + o(1)`, whether
  :math:`c_k` is bounded or not. So :math:`L \le \sum_F (\eta_r + c_k d_r) -
  (1 - o(1)) \sum_r x_r e^{\eta_r + c_k d_r} + o(1) \le B - N \log(1 - o(1)) +
  o(1)`.
- :math:`\varepsilon^*` between -1 and :math:`\infty`, not 0. Then
  :math:`J_r \ge \kappa x_r e^{c_k d_r}` with one :math:`\kappa > 0`, and
  :math:`L \le C + F(a_k + \log \kappa, \gamma_k, c_k)`. As :math:`|c_k| \to
  \infty`, this goes to :math:`-\infty`.
- :math:`\varepsilon^* = -1`. By Lemma 2, with :math:`J_i \ge x^b / b` and
  :math:`\log u_r` bounded below (so that :math:`(b - 1) \log u_r` is bounded above,
  as :math:`b < 1`), an item with a failure adds at most
  :math:`C + N_i \log b_k`.
- :math:`\varepsilon^* = \infty`. Let :math:`U_i` be the highest age that ends a
  row of item :math:`i`, :math:`\xi` the smallest gap. That row alone gives
  :math:`J_i \ge (U_i^b / b)[1 - (1 - \xi / U_i)^b] \ge (U_i^b / b) \, \xi / U_i`.
  So by Lemma 2 the item adds at most

  .. math::

      (b - 1) \sum_{r \in F_i} \log \frac{u_r}{U_i} + N_i \log b
      + N_i \log \frac{1}{\xi} + C .

  No term of the first sum is above 0. An item that failed twice has
  :math:`U_i \ge a q` with some :math:`a > 0`, and its first failure stays where
  it is: for it the sum is at most :math:`-(b - 1)(\log q - C)`. This beats
  :math:`N \log b`. :math:`\blacksquare`

**Theorem 4.** (some item failed twice). *Kijima I or II with a Weibull life and
any covariates has a highest point if and only if*

1. *no failure is tied,*
2. *the covariates do not separate,*
3. *at no* :math:`q \ge 0` *does one age explain the data, and*
4. *the log-likelihood is at least* :math:`B` *at some parameter values.*

*Proof.* That 1 to 3 are needed is shown as in Theorem 3. Let them hold. *If 4
fails,* :math:`L < B` everywhere and :math:`L` comes as close to :math:`B` as
asked for (Lemma 4): no point is the highest. *If 4 holds,* take a point with
:math:`L \ge B`. Either it is the highest, or there is one with
:math:`L_1 > B`. On a sequence of points with :math:`L \ge L_1`, :math:`q_k`
is bounded, by Lemma 4. Then the proof of Theorem 3 applies, which used of
:math:`q` only that it stays in a closed and bounded range. :math:`\blacksquare`

Condition 4 compares two numbers, of which the first is the highest value of the
likelihood itself. *Enough for it, from the data alone:* let
:math:`(a^*, \gamma^*, c^*)` be the highest point of :math:`F`, and

.. math::

    \Delta = \sum_{r \in F} l_r - \sum_r x_r e^{\eta_r^* + c^* d_r} \, l_r' ,

with :math:`l_r = \log a_r` and :math:`l_r' = \log a_r` where :math:`d_r \ge 1`,
and :math:`l_r = \log x_r` and :math:`l_r' = \log x_r - 1` for a first row.

**Corollary.** *Given 1 to 3, there is a highest point if* :math:`c^* = 0` *or*
:math:`c^* \Delta > 0`.

*Proof.* If :math:`c^* = 0`, :math:`L = B` at :math:`b = 1`. If not, go along
:math:`\varepsilon = c^* / \log q`, with :math:`(a^*, \gamma^*)` held. There
:math:`L = B + \varepsilon \Delta + O(\varepsilon^2)`: the slope in
:math:`\varepsilon` of :math:`\varepsilon \log(u_r / q^{d_r})` is
:math:`l_r`, that of :math:`J_r e^{-c^* d_r}` is :math:`x_r l_r'`, and what is
left out of the ages is of the order of :math:`1 / q = e^{-c^* /
\varepsilon}`. The sign of :math:`\varepsilon` is that of :math:`c^*`. So
:math:`L > B` for a large :math:`q`. :math:`\blacksquare`

Where :math:`c^* \Delta \le 0` the data alone, in this form, do not say. Then it
is settled by a point above :math:`B`, which proves a maximum, or by a ceiling
below :math:`B` (Theorems 8 to 10), which proves that there is none.

**Theorem 5.** (no item failed twice). *Let* :math:`G(b, a, \gamma)` *be the
log-likelihood of the first gaps alone and* :math:`B'` *its least upper bound for*
:math:`0 < b \le 1`. *Kijima I or II with a Weibull life has a highest point if
and only if the covariates do not separate, one age does not explain the data
at* :math:`q = 0`, *and the renewal process* (:math:`q = 0`) *has, with some*
:math:`b \ge 1`, *a log-likelihood of at least* :math:`B'`. *Then the best repair
is perfect,* :math:`q = 0`.

*Proof.* The rows after a failure add only :math:`-e^{\eta_r} J_r < 0`. In
:math:`q`, :math:`J_r` rises for :math:`b > 1`, stays for :math:`b = 1` and falls
to 0 for :math:`b < 1`, as :math:`0 \le J_r \le x_r v_r^{b-1}`. So for
:math:`b \le 1` :math:`L < G \le B'` (strictly, as some row is not its item's
first and has :math:`J_r > 0`), and :math:`L \to G` as :math:`q \to \infty`
for :math:`b < 1`: :math:`B'` is the least upper bound over :math:`b \le 1`, and
is not reached there. (It is finite, by Lemma 2.) For :math:`b \ge 1`
:math:`L` is highest at :math:`q = 0`, where the proof of Theorem 3, for one
:math:`q` and :math:`b \in [1, \infty]`, gives a highest point. If one age
explains the data at some :math:`q` it does at 0, as only rows without a failure
are lower there. That separation and one age rule out a maximum is shown as in
Theorem 3. :math:`\blacksquare`

Without covariates, if the first gaps alone have their best shape at 1 or below,
:math:`B'` is the highest value of :math:`G`, which :math:`L` never reaches: there
is no maximum. *With a falling hazard and no second failure, the older a repair
leaves an item the better.*

**The Rayleigh life.** *If no failure is tied there is a highest point if and only
if the covariates do not separate.* For :math:`q \to \infty` this is the second
case of Lemma 4 (:math:`\varepsilon^* = 1`) where some item failed twice, and
otherwise :math:`q = 0` is best at every :math:`(a, \gamma)`. *With ties*, and no
covariates, let :math:`D` be the highest :math:`d_r` among the rows with
:math:`x_r > 0` and :math:`\bar d` the mean over the failures. As :math:`q \to
\infty`, :math:`P(q, 2) = N (\bar d - D) \log q + O(1)`. So there is a highest
point if :math:`\bar d < D` and none if :math:`\bar d > D`. If they are equal
:math:`P` tends to a finite number, and there is one if and only if some
:math:`q` does as well as that number. (The code says "not known" there.)

**Theorem 18.** (an Exponential life). *The ARA and Kijima likelihoods of an
Exponential life do not depend on* :math:`q`. *They have a highest value if and only if
the covariates do not separate, and it is reached at every* :math:`q`. *Without
covariates it is* :math:`N \log(N / \sum x_r) - N`, *at* :math:`k = N / \sum x_r`.

*Proof.* :math:`b = 1`, so :math:`J_r = u_r - v_r = x_r` and :math:`(b - 1) \log u_r =
0`: :math:`L = \sum_F \eta_r - \sum_r e^{\eta_r} x_r`. If the covariates separate no
point is the highest, as in Theorem 3. If they do not, the case of :math:`b` between
0 and :math:`\infty` in the proof of that theorem gives a highest point. (A tied
failure has :math:`J_r = 0`, and :math:`\eta_r` alone has no upper limit. But the
item's first gap has the same :math:`X_r`, is above 0 and ended in a failure, so
that its :math:`-e^{\eta_r} x_r` outweighs both.) Lemma 2 gives the value. :math:`\blacksquare`

**Other lives.** Say that a life *gathers* if for every time :math:`\tau` some
members of it have a density at :math:`\tau` that grows without limit, a chance of
passing :math:`\tau` of at least some :math:`\kappa > 0`, and one of passing any
earlier time that tends to 1. A Normal, LogNormal, Logistic, LogLogistic,
GumbelLEV, Gamma, Gompertz, BirnbaumSaunders and InverseGaussian do, and what has
one of these or a Weibull among its members (ExpoWeibull, GeneralizedGamma,
GeneralizedF).

**Theorem 16.** (one age, other lives). *Let the life gather, no failure be tied, and
some* :math:`q` *(from 0 to 1 for ARA) put every failure at one age* :math:`\tau`
*and no row past it. Then the ARA or Kijima likelihood, without covariates, has no
upper limit.*

*Proof.* Hold that :math:`q` and take those members. A row that ends in a failure
adds :math:`\log f(\tau) - \log S(v_r) \ge \log f(\tau) \to \infty`. Any other
adds :math:`\log S(u_r) - \log S(v_r) \ge \log S(\tau) \ge \log \kappa`.
:math:`\blacksquare`

**Theorem 17.** (a very old item). *Take Kijima I or II without covariates, and a
LogNormal* :math:`(g = 1/2)` *or LogLogistic* :math:`(g = 1)` *life. (a) Let no failure
be tied, every first gap that ended in a failure be the same,* :math:`x_1`, *and no
first gap be longer. With* :math:`n_1` *the number of these failures, the likelihood
has no upper limit if* :math:`g \, n_1 > \sum (d_r - 1)`, *summed over the later
failures. (b) If no item failed twice, there is no best answer.*

(In (a), for Kijima I the sum is 0. So with one item, that failed at least once, there is
never a best answer, whatever the data. Several items rarely share a first gap.)

*Proof.* (a) *LogNormal.* Put :math:`\mu = \log x_1` and :math:`\sigma^2 = \log q / q`,
and let :math:`q \to \infty`. A first failure adds :math:`-\log(\sigma x_1 \sqrt{2
\pi}) = \frac{1}{2} \log q - \frac{1}{2} \log \log q + C`, and a first gap without
one at least :math:`\log \frac{1}{2}`. In a later row the ages are :math:`t = a_r
q^{d_r} (1 + o(1))`, with :math:`y = \log(t / x_1) / \sigma \to \infty`. The hazard
there is :math:`y / (\sigma t)` times :math:`1 + o(1)`, that is

.. math::

    \frac{\log(t / x_1)}{\sigma^2 t} (1 + o(1)) = \frac{d_r}{a_r} q^{1 - d_r} (1 +
    o(1)) .

As :math:`d_r \ge 1` its integral over the gap is bounded, and its log at a failure
is :math:`-(d_r - 1) \log q + O(1)`. All together :math:`[n_1 / 2 - \sum (d_r - 1)]
\log q - (n_1 / 2) \log \log q + O(1) \to \infty`. *LogLogistic.* Put the median at
:math:`x_1` and the shape at :math:`\beta = q`. A first failure adds :math:`\log(q /
4 x_1)`, a first gap without one at least :math:`\log \frac{1}{2}`, and the hazard
in a later row is :math:`(q / t) (1 + o(1)) = q^{1 - d_r} / a_r \, (1 + o(1))`.

(b) A first gap does not depend on :math:`q`. A later row, of which there is one, ended
without a failure and adds :math:`-\int h` over the ages from :math:`v_r` to
:math:`v_r + x_r`, which is below 0, as :math:`h > 0` at every age above 0. With the
life held and :math:`q \to \infty`, :math:`v_r \to \infty`. The hazard of these lives
goes to 0 with age, so each of these integrals goes to 0. So at any parameter values
the likelihood is higher with the same life and some larger :math:`q`: none is the
highest. :math:`\blacksquare`

ARA has no such way out, as its :math:`q` ends at 1. That there is a maximum for these
lives on other data is *not proven*.

How many peaks
--------------

**Theorem 6.** *Without covariates, let no failure be tied, and put*

.. math::

    S(q) = \sum_{r \in F} \log u_r(q) - \frac{N}{\sum_r x_r} \sum_r \left[ u_r
    \log u_r - v_r \log v_r - x_r \right]

*(with* :math:`0 \log 0 = 0`*), the slope of* :math:`P` *in* :math:`b` *at*
:math:`b = 1`. *If* :math:`S(0)` *and* :math:`S(1)` *have opposite signs, and one
age explains the data at no* :math:`q` *from 0 to 1, the Weibull ARA likelihood has
at least two peaks. The Kijima likelihood has one peak with* :math:`q < 1`, *and
beyond it another, or its least upper bound there is that of the edge*
:math:`q \to \infty`: :math:`B` *if some item failed twice, and* :math:`B'` *of
Theorem 5 if none did.*

*Proof.* At :math:`b = 1`, :math:`P(q, 1) = H = N \log(N / \sum x_r) - N` for
every :math:`q`: a constant hazard does not see the age. Let :math:`\hat b(q)` be
the best shape and :math:`p(q) = P(q, \hat b(q))`. They are continuous
(:math:`P` is, and is strictly concave in :math:`b`, so shapes either side of
:math:`\hat b` with slopes of opposite signs keep them nearby). By strict
concavity :math:`p(q) \ge H`, with equality only where :math:`\hat b(q) = 1`, and
:math:`\hat b - 1` has the sign of :math:`S`. So there is a :math:`q^*` strictly
between 0 and 1 with :math:`p(q^*) = H`, and :math:`p(0), p(1) > H`. On
:math:`[0, q^*]` and on :math:`[q^*, 1]` :math:`p` has a highest point, neither of
them :math:`q^*`: these are two peaks of :math:`p`, and so of :math:`L`. For
Kijima the same holds on :math:`[0, q^*]`. No :math:`q > 1` lets one age explain
the data either: if an item failed twice, its second failure is then at
:math:`v + x > x_1`, with :math:`x_1` its first gap, so at another age than its
first; and if none did the failures all end first gaps, and :math:`q = 0` would do
as well. So on every closed and bounded part of :math:`[q^*, \infty)` :math:`p` is
continuous, and it has a highest point there or its least upper bound is its upper
limit as :math:`q \to \infty`. That is :math:`B` by Lemma 4 if some item failed
twice. If none did it is :math:`B'`. For :math:`b < 1` :math:`L`
tends to :math:`G` from below. Where :math:`b_k \ge 1` along a sequence with
:math:`q_k \to \infty`, either :math:`b_k \to 1` along a part of it, and
:math:`L \le G(b_k)`, whose highest value tends to that at :math:`b = 1`, at most
:math:`B'`; or :math:`b_k \ge 1 + \kappa`, and a row :math:`r` after a failure
has :math:`J_r \ge x_r v_r^{b-1}`, so that :math:`P \le (b_k - 1) \sum_{s \in F}
\log(x_s / v_r) + C \to -\infty`. :math:`\blacksquare`

*Data that have them.* One item with the gaps 1, 1, 5, 5, and running for 4 more.
At perfect repair :math:`\sum_F \log u_r = 2 \log 5 = 3.22`, and the second term
is :math:`(4 / 16)(10 \log 5 + 4 \log 4 - 16) = 1.41`: :math:`S(0) = 1.81`. At
minimal repair the failures are at 1, 2, 7 and 12, :math:`\sum_F \log u_r = \log
168 = 5.12`, and the second term is :math:`4 (\log 16 - 1) = 7.09`:
:math:`S(1) = -1.97`. No :math:`q` puts the first two failures, at 1 and :math:`1
+ q`, at one age but 0, and there the third is at 5. So a search can stop at the
lower of two peaks. How many there can be is not known but for the bound of
Theorem 19, nor whether two can be equally good.

*Published data that have them.* A repair as good as new, :math:`q = 0`, can be a peak
of its own beside one inside the range. By Lemma 5 the slope of :math:`p` there is,
where :math:`\hat b > 1`, :math:`(\hat b - 1) (\sum_F v_r' / x_r - N E[v' / t])`.
Kijima I:

.. list-table::
   :header-rows: 1

   * - Data
     - At :math:`q = 0`: :math:`\hat b`, slope, log-likelihood
     - Lowest between
     - The other peak
   * - Six systems (Mettas and Zhao, 2005)
     - 1.141, -50.08, -210.4366
     - -210.4455, :math:`q = 0.0019`
     - -210.3065, :math:`q = 0.106`
   * - Kaminskiy and Krivtsov (2010)
     - 1.500, -46.47, -45.9865
     - -47.2805, :math:`q = 0.098`
     - -45.2553, :math:`q = 17.0`

**Theorem 7.** *With a Rayleigh life and no covariates, Kijima I and ARA with
memory 1 have one peak, no other point with a slope of zero in* :math:`q`, *and so
one best answer (where there is one).*

*Proof.* :math:`v_r = q T_r`, and :math:`T_r = 0` for the :math:`n_1 \ge 1`
failures that end a first gap. For the others let :math:`\alpha_r = x_r / T_r`.
As :math:`\sum_r J_r = \sum_r (x_r^2 / 2 + q T_r x_r) = A (q + \beta)`, with
:math:`A = \sum T_r x_r > 0` (some row after a failure has :math:`x_r > 0`; if
none has, :math:`P` rises for ever) and :math:`\beta = \sum x_r^2 / 2 A`,

.. math::

    (q + \beta) \, p'(q) = \sum_{\text{later}} \frac{q + \beta}{q + \alpha_r} - N
    = g(q) - n_1 , \qquad
    g(q) = \sum_{\text{later}} \frac{\beta - \alpha_r}{q + \alpha_r} .

In :math:`-g' = \sum (\beta - \alpha_r) / (q + \alpha_r)^2` the terms above 0 have
:math:`1 / (q + \alpha_r) > 1 / (q + \beta)` and those below 0 the opposite. So
:math:`-g' \ge g / (q + \beta)`: where :math:`g > 0`, it falls. As :math:`n_1 >
0`, :math:`g - n_1` changes sign at most once, from above 0 to below.
:math:`\blacksquare`

For a Rayleigh life with Kijima II, a longer memory or covariates the number of
peaks is not known.

**Theorem 19.** (there is a bound on the peaks). *Take Kijima I or II, or ARA with
any memory, with a Weibull life, no covariates and no tied failure. The number of
strict peaks of the likelihood is at most a number that depends only on how many rows
there are, whatever their times.*

(A strict peak is a point that is higher than every other near it. The number is far
too large to be of use to a search: it says that the peaks are finitely many, and not
that they are few. No code uses this theorem or the next.)

*Quoted from memory of* Khovanskii, *Fewnomials* (1991), and not compared with it; the
proof needs only that the number depends on nothing but :math:`m`, :math:`\ell` and
the degrees. On
:math:`\mathbb R^m` let :math:`f_1, \dots, f_\ell` be a *Pfaffian chain* of degree
:math:`\alpha`: smooth functions of which each slope :math:`\partial f_i / \partial
x_j` is a polynomial of degree at most :math:`\alpha` in :math:`x` and :math:`f_1,
\dots, f_i`. Let :math:`g_1, \dots, g_m` be polynomials in :math:`x` and the chain, of
degrees :math:`\beta_1, \dots, \beta_m`. Then :math:`g_1 = \dots = g_m = 0` has at most
:math:`2^{\ell (\ell - 1) / 2} \beta_1 \cdots \beta_m (\min(m, \ell) \alpha + \sum
\beta_j - m + 1)^\ell` solutions at which the matrix of the slopes :math:`\partial g_i
/ \partial x_j` can be inverted.

*Proof.* *The chain.* Let :math:`n` be the number of rows. Put :math:`q = e^s` and
:math:`b = e^t`, with :math:`(s, t)` in :math:`\mathbb R^2`. Take first :math:`q` and
:math:`b`; then for each :math:`y` among the :math:`u_r`, and the :math:`v_r` that are
not 0 throughout, :math:`1 / y`, :math:`\log y` and :math:`y^b`. These :math:`y` are
polynomials in :math:`q` of degree at most :math:`n`, above 0 by Lemma 1. The slopes in
:math:`s` are :math:`q`, 0, :math:`-q y' (1/y)^2`, :math:`q y' (1/y)` and :math:`b q y'
(1/y) y^b`, and those in :math:`t` are 0, :math:`b`, 0, 0 and :math:`b \log y \, y^b`.
So this is a Pfaffian chain, whose length is at most :math:`6 n + 2` and whose degree
is at most a number that depends on :math:`n` alone.

*The slopes.* With :math:`M = \sum_r (u_r^b - v_r^b) > 0`,

.. math::

    M \, \partial_s P = q (b - 1) M \sum_F \frac{u_r'}{u_r} - N \, \partial_s M ,
    \qquad
    M \, \partial_t P = b M \sum_F \log u_r - N \, \partial_t M + N M .

Both are polynomials in the chain, with degrees that depend on :math:`n` alone. For
any numbers :math:`c_1, c_2` so are :math:`g_1 = M (\partial_s P + c_1)` and
:math:`g_2 = M (\partial_t P + c_2)`, and their degrees are at most numbers that do
not depend on :math:`c_1, c_2`.

*From peaks to solutions.* A strict peak of :math:`L` is one of :math:`P`: at its
:math:`(q, b)` the :math:`a` is the best, as :math:`L` is strictly concave in it, and
near by the best :math:`a` is near too (it is continuous in :math:`q` and :math:`b`),
so that :math:`P` is lower there. Take any :math:`k` strict peaks with :math:`q > 0` (for ARA
also :math:`q < 1`). Around each take a closed disc, so small that no two meet and that
:math:`P` is lower on its edge than at its centre: by at least some :math:`\delta > 0`,
the same for all. If :math:`c_1, c_2` are small enough, :math:`P + c_1 s + c_2 t` is
still lower on every edge than at the centre, so that it has a highest point inside
each disc, where its slopes are 0. By Sard's theorem, for almost all :math:`(c_1,
c_2)` the matrix of the second derivatives of :math:`P` can be inverted at every point
at which the slopes of :math:`P` are :math:`(-c_1, -c_2)`. Take such a pair. At a common
zero of :math:`g_1` and :math:`g_2` the matrix of their slopes is :math:`M` times that
matrix, so it can be inverted too. So there are at least :math:`k` solutions of the kind
that the quoted theorem counts, and :math:`k` is at most its number.

*The edges.* At :math:`q = 0`, and for ARA at :math:`q = 1`, :math:`P` is strictly
concave in :math:`b` (Lemma 3), and a peak there is one along the edge too. So each
edge has at most one. :math:`\blacksquare`

**Theorem 20.** (the valleys at a constant rate). *Take Kijima I, or ARA with memory
1, with a Weibull life, no covariates and no tied failure. Let* :math:`k` *be the number
of rows after a failure. Then the best shape* :math:`\hat b(q)` *is 1 at no more than*
:math:`2 k + 1` *values of* :math:`q > 0`.

(There :math:`p` has the least value it can have, :math:`H`, that of a constant rate
(Theorem 6). So this bounds the valleys that go down to :math:`H`. It is no bound on
the peaks: between two such values there can be more than one, as far as is known.)

*Proof.* By Theorem 6 :math:`\hat b(q) - 1` has the sign of :math:`S(q)`. In a row after
a failure :math:`v_r = q T_r` and :math:`u_r = T_r (q + a_r)`, with :math:`a_r = x_r /
T_r > 0` (a row of length 0 is a tied failure, or is left out). With :math:`X = \sum_r x_r`

.. math::

    S''(q) = - \sum_{\text{later failures}} \frac{1}{(q + a_r)^2} +
    \frac{N}{X} \sum_{\text{later rows}} \frac{x_r}{q (q + a_r)} .

Over the denominator :math:`q \prod (q + a_r)^2`, of degree :math:`2 k + 1`, each term
has a numerator of degree at most :math:`2 k - 1`. The sum is not 0 throughout: as
:math:`q \to -a_r` for a later failure it goes to :math:`-\infty` like :math:`-1 / (q +
a_r)^2`, and without a later failure it is above 0 for :math:`q > 0`. So :math:`S''` has
at most :math:`2 k - 1` zeros with :math:`q > 0`, and by Rolle's theorem, twice,
:math:`S` has at most :math:`2 k + 1`. :math:`\blacksquare`

**Convergence.** With two peaks a climb does not reach the best from every start.
Nor is it proven here that it reaches one: for :math:`b < 2` the likelihood is not
twice differentiable at :math:`q = 0`, and the proof of Theorem 4 of the page
named above needs that. Nothing rests on it. A fit is proven by what follows,
however it was found.

The fit in hand: no covariates, or groups
-----------------------------------------

Here :math:`P(q, b)` is the sum over the groups of Lemma 2's terms, each group
having a failure. (Without covariates there is one group.) The life is a Weibull,
or :math:`b` is known.

**Lemma 5.** *For* :math:`q > 0`, :math:`p` *has the slope*

.. math::

    p'(q) = (\hat b - 1) \, G(q, \hat b) , \qquad
    G(q, b) = \sum_{\text{groups}} \Big( \sum_{r \in F} \frac{v_r'}{u_r} - N
    \, E\Big[ \frac{v'}{t} \Big] \Big) ,

*with* :math:`E` *as in Lemma 3, and* :math:`v' = v_r'` *in row* :math:`r`.

*Proof.* :math:`\partial J_r / \partial q = v_r' (u_r^{b-1} - v_r^{b-1}) = (b - 1)
\int_{v_r}^{u_r} v_r' \, t^{b-2} dt`. That gives the slope of :math:`P` in
:math:`q`. :math:`\hat b` is where a smooth slope with a derivative that is not 0
(Lemma 3) is zero, so it is smooth in :math:`q`, and what it adds to the slope of
:math:`p` is 0 times its own. :math:`\blacksquare`

**Lemma 6** (what moves which way). *In one row let* :math:`t` *have the density*
:math:`t^{b-1}` *on* :math:`[v, v + x]`, *with* :math:`x > 0`. *Every chance*
:math:`\Pr(t > \tau)` *rises with* :math:`v` *and with* :math:`b`. *So the mean of a
function that falls with* :math:`t` *falls with both. The mean of*
:math:`v / t` *rises with* :math:`v`, *and falls with* :math:`b`. *For a fixed*
:math:`T` *that no age passes,* :math:`T^{-b} \int_v^{v+x} t^{b-1} dt` *falls
with* :math:`b`; *it rises with* :math:`v` *for* :math:`b \ge 1` *and falls for*
:math:`b \le 1`. :math:`v`, :math:`v'` *and* :math:`q v' / v` *rise with*
:math:`q`.

*Proof.* In :math:`b`: the ratio of the densities for two values of :math:`b`
rises with :math:`t`. In :math:`v`: the laws for :math:`v_1 < v_2` have the same
density up to a constant on the overlap, the first has the rest of its chance
below it and the second above. The mean of :math:`v / t`: with :math:`\lambda = v
/ (v + x)`, which rises with :math:`v`, it is

.. math::

    \frac{b}{b - 1} \, \frac{\lambda (1 - \lambda^{b-1})}{1 - \lambda^b} .

For :math:`b > 1`, with :math:`t = v + y`, :math:`v / (v + y)` rises with
:math:`v` at each :math:`y` and falls with :math:`y`, and the density :math:`(v +
y)^{b-1}` of :math:`y` moves to lower :math:`y` as :math:`v` grows. For :math:`b =
1` its density does not move. For :math:`b < 1` put :math:`y = \lambda^b` and
:math:`m = 1/b - 1 > 0`: the mean is a positive number times :math:`y (1 - y^m) /
(1 - y)`, whose log has the slope :math:`1 / (y (1 - y)) - m y^{m-1} / (1 -
y^m)`. This is at least 0 if :math:`y^{-m} \ge 1 + m (1 - y)`, and
:math:`y^{-m} = e^{-m \log y} \ge 1 - m \log y \ge 1 + m (1 - y)`. The integral:
its integrand :math:`(t / T)^{b-1} / T` falls with :math:`b` as :math:`t \le T`;
its slope in :math:`v` is :math:`((v + x)^{b-1} - v^{b-1}) T^{-b}`. The ages: Lemma
1; and :math:`q v' / v` is the mean of the powers :math:`j` with the weights
:math:`c_j q^j`, whose ratios favour higher ones as :math:`q` grows.
:math:`\blacksquare`

**Theorem 8.** (cells). *Let* :math:`0 \le q_1 < q_2`.

1. *Bounds on the slopes of* :math:`P` *in* :math:`b` *and of Lemma 5's*
   :math:`G`, *valid for all* :math:`q` *in* :math:`[q_1, q_2]` *(and all*
   :math:`b` *in* :math:`[b_1, b_2]`*), follow from Lemma 6 and values at*
   :math:`q_1, q_2, b_1, b_2`.
2. *If the slope in* :math:`b` *is above 0 at* :math:`b_1` *and below 0 at*
   :math:`b_2` *for all these* :math:`q`, *then* :math:`\hat b(q)` *is between
   them.*
3. *If then* :math:`(b - 1) G` *has one sign over the box,* :math:`p` *is highest
   at one end of* :math:`[q_1, q_2]`. *If not, for any* :math:`q_0` *in it and*
   :math:`b_0` *in* :math:`[b_1, b_2]`, *with* :math:`M` *a bound on*
   :math:`|(b - 1) G|`,

   .. math::

       p(q) \le P(q_0, b_0) + |\partial_b P(q_0, b_0)| (b_2 - b_1) + M \max(q_2 -
       q_0, q_0 - q_1) .

4. *Let cells cover* :math:`[0, Q]`. *Then* :math:`p` *is nowhere on it above the
   largest of the bounds of 3 over the cells without a sign, and of* :math:`p` *at
   those ends of cells that both neighbours rise to, or the one there is, at 0
   and at* :math:`Q`.

*Proof.* 1. The mean over all rows of a function is a mean of the rows' own means
with weights :math:`J_r / \sum J_r`. With each :math:`J_r` between :math:`J^-` and
:math:`J^+` and each row's mean between :math:`f^-` and :math:`f^+`, for any
number :math:`m`

.. math::

    E[f] - m \le \frac{\sum_r [J_r^+ (f_r^+ - m)^+ - J_r^- (m - f_r^+)^+]}
    {\sum_r J_r^{\mp}} ,

with the lower sum below if what is above is positive, else the higher, and in
the same way from below. By Lemma 6 the ends of the box give all these numbers.
(Where the ages are long beside the gaps the code bounds :math:`q G` in place of
:math:`G`, through :math:`q v' / t = (q v' / v)(v / t)`.) 2. Lemma 3. 3. The first
part is Lemma 5 with :math:`p` continuous at 0. For the second,
:math:`p(q_0) \le P(q_0, b_0) + |\partial_b P(q_0, b_0)| \, |\hat b(q_0) - b_0|`
by concavity, and then the mean value theorem. 4. The highest point of
:math:`p` on :math:`[0, Q]` is in some cell. In one without a sign its bound
holds. In one where :math:`p` rises strictly it is the upper end; the next cell
then holds it too, and either bounds it, or rises, and the point is not the
highest, or falls. :math:`\blacksquare`

For ARA :math:`Q = 1` is all there is. For Kijima take :math:`s = \log Q`.

**Theorem 9.** (the tail). *Let some item have failed twice and no failure be tied.
Write* :math:`F(c)` *for* :math:`F` *at the best* :math:`(a, \gamma)`, *and*
:math:`\lambda_r = \log t - d_r \log q` *for an age* :math:`t` *of row*
:math:`r`. *Let* :math:`m_r(q, b)` *be the mean of* :math:`\lambda` *in row*
:math:`r`, *and let* :math:`K` *be at least* :math:`|\sum_F \lambda_r(u_r) -
\sum_{\text{groups}} N \sum_r \omega_r m_r(q, b)|` *for all* :math:`\log q \ge s`,
:math:`|b - 1| \le 1/2` *and all weights* :math:`\omega_r \ge 0` *that add up to 1
over the rows of each group. If*

.. math::

    F(\pm s / 2) + K / 2 < F(0) , \qquad \pm F'(\pm s / 2) + K / s < 0 ,

*then for all* :math:`\log q \ge s`: :math:`p(q) \le \max_c [F(c) + |c| K / s]`.

*Proof.* Let :math:`\theta = \log q`, :math:`\varepsilon = b - 1` and :math:`c =
\varepsilon \theta`. At :math:`\varepsilon = 0`, and in general with every
:math:`\lambda` put at 0, :math:`P = F(c)`. The slope of :math:`P - F(\varepsilon
\theta)` along :math:`\lambda \to \tau \lambda` (:math:`\tau` from 0 to 1) is
:math:`\varepsilon` times a bracket as in the definition of :math:`K`: the mean over
the rows' integrals of :math:`e^{c d + \varepsilon \tau \lambda}` is, row by row, that
of :math:`\lambda` at the shape :math:`1 + \tau \varepsilon` and the same :math:`q`,
with some weights of the rows. So :math:`|P - F(c)| \le |\varepsilon| K = |c| K /
\theta \le |c| K / s` for :math:`|\varepsilon| \le 1/2`. At :math:`\varepsilon =
\pm 1/2` :math:`|c| = \theta / 2 \ge s / 2`. By the second condition and concavity
:math:`F(c)` is no higher there than at :math:`\pm s / 2`, so by the first
:math:`P < F(0) = P(q, 1)`. By Lemma 3 :math:`\hat b` is then between 1/2 and 3/2,
where the bound holds. :math:`\blacksquare`

Bounds on :math:`\lambda`: for a first row :math:`\lambda(u_r) = \log x_r` and a
mean between :math:`\log x_r - 2` and :math:`\log x_r - 2/3`, as it is
:math:`\log x_r - 1 / b`. For another both are between :math:`\log a_r` and
:math:`\log(u_r / q^{d_r})`, which falls to :math:`\log a_r` as :math:`q` grows,
so its value at :math:`\log q = s` will do. A mean with any weights is between the
lowest and the highest of the rows' means.

**Theorem 10.** (which way the tail goes). *Let* :math:`c^* \ne 0` *be the highest
point of* :math:`F(c)`, *and* :math:`c_1 < c^* < c_2` *of one sign, with*
:math:`e = \max |c_i| / s \le 1/2`. *Let* :math:`\Delta(q, b) = \sum_F \lambda_r(u_r) -
\sum N E[\lambda]` *and* :math:`H(q, b) = \sum_F d_r - \sum N E[d]`. *Suppose that
for all* :math:`\log q \ge s`

1. :math:`H \ge h_1 > 0` *where* :math:`(b - 1) \log q = c_1`, *and* :math:`H \le
   -h_2 < 0` *where it is* :math:`c_2`, *with*
   :math:`s h_1 + \Delta > 0` *and* :math:`-s h_2 + \Delta < 0` *there;*
2. :math:`\Delta` *has one sign, and* :math:`|\Delta| \ge \Delta_0 > 0`, *where*
   :math:`(b - 1) \log q` *is between* :math:`c_1` *and* :math:`c_2`;
3. :math:`\Delta_0 / s > N \max_r d_r x_r^+`, *with* :math:`x_r^+ =
   u_r / (a_r q^{d_r}) - 1` *at* :math:`\log q = s`, *and* :math:`s \ge 1`.

*Then* :math:`p` *rises for all* :math:`\log q \ge s` *if* :math:`c^* \Delta < 0`,
*toward* :math:`B`, *and falls if* :math:`c^* \Delta > 0`.

*Proof.* As :math:`\log t = d \log q + \lambda`, the slope of :math:`P` in
:math:`b` is :math:`\theta H + \Delta`. By 1 it is above 0 at :math:`c_1` and
below 0 at :math:`c_2`, for every :math:`\theta \ge s`, as :math:`\theta h_i \ge s
h_i`. So :math:`\hat c =
(\hat b - 1) \theta` is between them, has the sign of :math:`c^*`, and there
:math:`H = -\Delta / \theta`. By Lemma 5 the slope of :math:`p` in :math:`\theta`
is :math:`(\hat b - 1)(H - R)`, with :math:`R = \sum_F (d_r - q v_r' / u_r) - \sum
N E[d - q v' / t]`. As :math:`d_r / (1 + x_r^+) \le q v_r' / t \le d_r`
(:math:`q v'` is at least :math:`d_r a_r q^{d_r}`, and at most :math:`d_r v_r`),
:math:`|R| \le N \max d_r x_r^+(\theta)`. That is at most :math:`e^{-(\theta -
s)}` times its value at :math:`s`, and :math:`1 / \theta` falls more slowly for
:math:`\theta \ge 1`. So by 3 :math:`|R| < |\Delta| / \theta`, and the slope has
the sign of :math:`-c^* \Delta`. :math:`p \to B` by Lemma 4. :math:`\blacksquare`

**Theorem 15.** (the tail of a Rayleigh life). *Let* :math:`b = 2`. *For a group let*
:math:`\Gamma(q)` *be the largest* :math:`\log(u_r / (a_r q^{d_r}))` *of its rows with*
:math:`d_r \ge 1` *and* :math:`x_r > 0` *(0 without one), and* :math:`\bar d(q)` *the
lowest mean of* :math:`d_r` *with a weight for each row between* :math:`x_r a_r
q^{d_r}` *and* :math:`e^{\Gamma_r}` *times that,* :math:`\Gamma_r` *the row's own log
(for a first row,* :math:`x_r^2 / 2`*). If at some* :math:`Q > 0`

.. math::

    \sum_{r \in F} d_r - \sum_{\text{groups}} N e^{-\Gamma(Q)} \, \bar d(Q) < 0 ,

*then* :math:`p` *falls for all* :math:`q \ge Q`.

*Proof.* By Lemma 5, as :math:`b - 1 = 1`, the slope of :math:`p` in :math:`\log q` is
:math:`\sum_F q v_r' / u_r - \sum N E[q v' / t]`. As :math:`v_r = \sum_j c_j q^j` with
:math:`c_j \ge 0`, :math:`j \le d_r` and :math:`c_{d_r} = a_r`, :math:`d_r a_r q^{d_r}
\le q v_r' \le d_r v_r`. So :math:`q v_r' / u_r \le d_r`. And in a row with
:math:`x_r > 0`, for :math:`t \le u_r`, :math:`q v_r' / t \ge d_r a_r q^{d_r} / u_r \ge
e^{-\Gamma} d_r`. The weight of a row in :math:`E` is :math:`J_r = x_r (v_r + x_r /
2)`, between :math:`x_r a_r q^{d_r}` and :math:`x_r u_r`. So :math:`E[q v' / t] \ge
e^{-\Gamma(q)} \bar d(q)`, and at :math:`Q` the slope is below 0. For a larger
:math:`q` :math:`\Gamma` is no larger, as each :math:`u_r / (a_r q^{d_r})` falls. And
:math:`\bar d` is no smaller: the weights allowed at :math:`q` are weights allowed at
:math:`Q`, each times :math:`(q / Q)^{d_r}`, and a factor that rises with
:math:`d_r` raises the mean of :math:`d_r`. :math:`\blacksquare`

(For a large :math:`q` :math:`\Gamma \to 0` and :math:`\bar d \to` the highest
:math:`d_r` watched, so such a :math:`Q` is found wherever :math:`\sum_F d_r` is below
:math:`N` times that, summed over the groups.)

**Theorem 11.** (the two together). *Let* :math:`V` *be the bound of Theorem 8 on*
:math:`[0, Q]`.

1. *If Theorem 9 bounds the tail by* :math:`V'`, *or Theorem 10, or Theorem 15 for a Rayleigh life, says that* :math:`p`
   *falls there* (:math:`V' = V`), *or rises* (:math:`V' = B`), *then no
   parameter values have a log-likelihood above* :math:`\max(V, V')`. *A fit within*
   :math:`10^{-6}` *of that is proven.*
2. *If* :math:`p` *rises in the tail and* :math:`V < B`, *there is no maximum
   (Theorem 4).*
3. *If* :math:`p` *falls in the tail, there is one.*

*Proof.* (Where :math:`b` is known it is its own best, :math:`b_1 = b_2 = b` in
Theorem 8, and part 2 there is not asked.) The two ranges cover :math:`q \ge 0`. In the second case every value is
below :math:`B`. In the third :math:`p` is continuous on :math:`[0, Q]`, as a
function that may be :math:`-\infty` at 0 (and is :math:`\infty` nowhere, as
:math:`V` is finite), so it has a highest value there, and
beyond :math:`Q` it is lower than at :math:`Q`. :math:`\blacksquare`

*What is not proven.* That the cells come to an end with a bound this close, for
every data set: the code gives up after a fixed number, and the fit is then "not
proven". (They do where every peak that is as high as the best is one at which
:math:`p` bends, as the bounds of Theorem 8 close in with the width.)

**Theorem 14.** (rounding). *Let* :math:`\epsilon = 2^{-53}`. *Suppose that a sum,
difference, product or quotient of two numbers is right to a share*
:math:`\epsilon` *of itself, and* :math:`\exp`, :math:`\log`, ``expm1`` *and*
``log1p`` *to a share* :math:`4 \epsilon`, *with no number too small or too large to
hold. Let* :math:`J` *be the most repairs before a row,* :math:`n` *the number of
rows,* :math:`\Lambda` *the largest of* :math:`|\log u_r|`, :math:`|\log v_r|` *and*
:math:`|\log \delta_r|`, :math:`\delta_r = \log(u_r / v_r)`, *in the cell (those that
are finite), and* :math:`A = 1 + b + |\log b|`. *Put*

.. math::

    \pi = \epsilon \, [1024 (J + 1) A (1 + \Lambda) + 8 n]

*with* :math:`(J + 1)^2` *for* :math:`J + 1` *in the slope in* :math:`q`. *Where*
:math:`\pi < 10^{-3}` *the bounds of Theorem 8 hold for the exact numbers, if every
weight and every value of a row is widened by the share* :math:`\pi` *before the means
are taken (a value of* :math:`\log(T / t)` *by* :math:`\pi` *more), and what comes out
is widened by* :math:`\pi` *of the sums that it is made of. Elsewhere the code gives no
bound.*

*Proof.* The gaps are taken as the numbers given. Count in :math:`E = 8 \epsilon (J
+ 1)(1 + \Lambda) \ge 16 \epsilon`, for :math:`J \ge 1`, and leave out products of
two errors: with :math:`\pi < 10^{-3}` they add less than a hundredth. "Right to"
is of a log absolute, and of other numbers a share.

- *Logs of the gaps.* :math:`x \le u`, and :math:`x \ge v \delta`, so :math:`|\log
  x| \le 2 \Lambda`: right to :math:`8 \epsilon \Lambda + \epsilon \le E`. (Units
  of time add the :math:`\epsilon`.)
- *Logs of* :math:`v`. All terms are above 0, so errors as shares do not grow in a
  sum. *Memory 1 and Kijima I:* a sum of at most :math:`J` gaps, right to :math:`J \epsilon`, whose log is at most
  :math:`\Lambda + \log J` in size, plus :math:`\log q`: :math:`\epsilon [J + 4
  (\Lambda + \log J) + \Lambda] \le E`. *Kijima II, ARA without end:* one step,
  :math:`\log(v + x)` and then :math:`+ \log q`, keeps the larger of the two errors
  and adds at most :math:`8 \epsilon + 2 \epsilon \Lambda`: after :math:`J` steps at
  most :math:`E`. *Other memories:* the oldest gaps are such a sum, and Horner's rule adds at most
  :math:`6 \epsilon` a step to a share, and :math:`4 \epsilon \Lambda` in the log: at most :math:`E`.
- :math:`\delta = \log(1 + x / v)`. Its slope in :math:`\log x - \log v` is
  :math:`1 - e^{-\delta} \le \min(1, \delta)`. With an error of :math:`2 E + 3
  \epsilon \Lambda` there and :math:`9 \epsilon` of its own it is right to a share
  :math:`4.2 E`, and to :math:`3 E`; its log to :math:`4.5 E` (below :math:`x / v =
  e^{-37}` that ratio's log is taken, which is right to :math:`\epsilon`). And
  :math:`\log u = \log v + \delta`, an average of the errors of both and the
  rounding, to :math:`2 E`.
- *The log of a row's integral* is, over :math:`T^b`, :math:`b (\log u - \log T) +
  \log \delta + \log \varphi(b \delta)`, :math:`\varphi(z) = (1 - e^{-z}) / z`.
  :math:`T` may be any number, so its own error does not count (where Lemma 6 asks
  that no age passes :math:`T`, all rows are off by one factor of at most :math:`2 (1
  + b) E`). The log of :math:`\varphi` moves by at most the share that :math:`z` does.
  What is added up is at most :math:`5 (1 + b)(1 + \Lambda)` in size, with
  :math:`|\log b|` for a first row. In all :math:`2 b E + 4.5 E + 4.2 E` and at most
  :math:`2 A E` of rounding, so at most :math:`11 A E`, and with the last exponential
  too.
- *The mean of* :math:`\log(T / t)` *in a row* is :math:`\log(T / u) + D(b \delta) / b`.
  The share of :math:`D(z) = 1 - z / (e^z - 1)` moves by at most that of :math:`z`,
  :math:`4.3 E`. The difference is taken for :math:`z \ge 0.1`, where :math:`D \ge
  0.048`: a share of :math:`125 \epsilon \le 8 E`. Below, a series is used whose first
  term left out is less than :math:`\epsilon` of it. So: :math:`2.2 E`, and a share
  :math:`13 E` of the second term.
- *The mean over the rows.* The exact weights are within :math:`11 A E`, and the exact
  values within :math:`13 E` and :math:`2.2 E`, of those worked out. Both are within
  :math:`\pi`. So they are between the widened ones, and Theorem 8 (1) holds with
  these, whatever the number :math:`m`. (A bound can move by more than its values do:
  their error is multiplied by the ratio of the highest to the lowest weights. That is
  why they are widened first.) A weight too small to hold is worked out as 0; the code
  adds :math:`10^{-300}` of the largest to every highest weight. What is left is the
  rounding of the sums, whose terms are of one sign in each, :math:`(n + 6) \epsilon` of
  each: at most :math:`6 (n + 6) \epsilon` of the bound and :math:`m`, and :math:`m` is no
  higher than the upper bound. (A lower bound below 0 does no harm, as 0 is a bound as
  well.) The failures' own logs are right to :math:`2.2 E` each. In all :math:`(2.2 +
  3) E + 6 n \epsilon` of :math:`N (E[\log (T / t)] + 1) + \sum_F \log(T / u_r)`, within
  :math:`\pi`.
- *The value* has :math:`N` times the log of a sum right to :math:`11 A E + n
  \epsilon`, and :math:`|b - 1|` times the failures' logs: at most :math:`14 N A E`
  and the rounding of sums that the code adds, 16 :math:`\epsilon` of their sizes.
  It allows :math:`2 N \pi` and that.
- *The slope in* :math:`q`. The log of :math:`v'`. For Kijima II it is :math:`v' = (v +
  x)_{\text{before}} \, o`, with :math:`o_k = 1 + o_{k-1} w_k` and :math:`w = v / (v +
  x)`, right to :math:`2.7 E`. As :math:`o_{k-1} w_k / o_k < 1`, each step adds at most
  that: :math:`o` is right to :math:`2.7 J E`, and :math:`v'` to :math:`(2.7 J + 2) E`.
  The other kinds are within that. :math:`v' / u` adds :math:`2.5 E`. The mean of
  :math:`u / t` is :math:`\varphi((b - 1) \delta) / \varphi(b \delta)`, whose log
  moves with :math:`\delta` by at most the share (:math:`b \ge 1`) or the size
  (:math:`b < 1`) of its error: with the rounding :math:`9.5 E`. A value is so right to
  :math:`(2.7 J + 14) E`, and a weight to :math:`13 A E`: both within :math:`14 (J + 1) A
  E = 112 \epsilon (J + 1)^2 A (1 + \Lambda)`, and so within :math:`\pi`. The mean over
  the rows is as before.
  :math:`\blacksquare`

The numbers of the tail (Theorems 9 and 10) are few sums over the rows. They are
compared with a room of :math:`10^{-10}` of their size, more than :math:`10^5
\epsilon`. What the supposition says of the functions is what the library states of
itself, not proven here.

**The height of the edges.** "There is a best answer" is said only where a member is
above a proven ceiling of each edge. :math:`b \to 0` and :math:`b \to \infty`: the
likelihood goes to :math:`-\infty` there, by the proofs of Theorems 3 to 5, or has no
upper limit (one age). :math:`q \to \infty`: the height is :math:`B`, the highest value
of a concave function of :math:`c`. The code takes the value at the :math:`c` that it
found and adds the slope there times a distance at both ends of which the slope points
back. ("There is none" is said where every value is below the value found, without
that addition.) :math:`B'` is the highest value of a concave function of :math:`b`, with the same
addition, or its value at :math:`b = 1`.

ARI
---

The baseline intensity is :math:`k \varphi_b(t)`, with :math:`\varphi_b(t) =
t^{b-1}`, :math:`b > 0`, for a power law (CrowAMSAA, and Duane with :math:`b` its
:math:`\alpha`), and :math:`e^{b t}`, any :math:`b`, for CoxLewis. An item's age is
the time since it was new. After failures at :math:`T_1 \le \dots \le T_p` its
intensity is :math:`k I(t)^+`, with :math:`d = \min(m, p)`, :math:`s = 1 - \rho` in
:math:`[0, 1]` and

.. math::

    I(t) = \varphi_b(t) - (1 - s) \sum_{j=0}^{d-1} s^j \varphi_b(T_{p-j}) .

A failure needs :math:`I > 0`. Let :math:`E_i(s, b)` be the integral of :math:`I^+`
over the time that item :math:`i` was watched, :math:`M_i` the last of its ages, and
:math:`\log k_i = \eta_i = a + \gamma^{\mathsf T} z_i`:

.. math::

    L = \sum_{\text{failures}} [\eta_i + \log I(t)] - \sum_i e^{\eta_i} E_i ,

which is :math:`-\infty` where :math:`I \le 0` at some failure.

**Theorem 12.** *The ARI likelihood with a power law baseline, any memory and any
covariates, has a highest point if and only if*

1. *the covariates do not separate, and*
2. *it is not so that every failure is at its item's last age* :math:`M_i` *and
   some* :math:`(\alpha, \gamma)` *has* :math:`\log M_i = \alpha + \gamma^{\mathsf
   T} z_i` *for every item with a failure and* :math:`\log M_i \le \alpha +
   \gamma^{\mathsf T} z_i` *for every item.*

*With CoxLewis: the same with* :math:`M_i` *for* :math:`\log M_i`. *Without covariates 2 says: not every failure is at the last age
that anyone was watched to. (With a constant baseline 1 alone.)*

(A failure at age 0, which only CoxLewis could take, is left out here, as every
first gap is above 0. If every failure is at age 0 there is no highest point (the
end of the first half of the proof). With some there and some not, *not proven*.)

*Proof that each is needed.* 1: as in Theorem 3; every :math:`E_i > 0`, as nothing
is taken off before the first failure. 2: at :math:`s = 1` it is a Poisson process
with :math:`E_i = M_i^b / b`. With :math:`\eta_i = \log b - b (\alpha +
\gamma^{\mathsf T} z_i)`, :math:`L = N \log b - \sum \log M_i - \sum_i e^{b(\log M_i
- \alpha - \gamma^{\mathsf T} z_i)} \to \infty`. For CoxLewis :math:`E_i \le e^{b
M_i} / b` and the same holds. If every failure is at age 0, let :math:`b \to
-\infty`, :math:`\eta = \log |b|`: :math:`E_i \le 1 / |b|`, and :math:`L \ge N \log
|b| - C`.

*Proof that they are enough.* What is taken off is never below 0, so
:math:`I \le \varphi_b`. Take any sequence, :math:`s_k \to s^*`, :math:`b_k \to
b^*`.

- :math:`b^*` *inside the range.* On it :math:`E_i` tends to a number above 0, by
  its first gap. If :math:`(a_k, \gamma_k)` is not bounded, :math:`L \to -\infty` by
  1, as in Theorem 3, since :math:`\log I` is bounded above. If it is, the
  sequence has a limit point; there :math:`L` is continuous, with the value
  :math:`-\infty` where :math:`I \le 0` at a failure. (So it is upper
  semicontinuous, which is enough for a highest point on a closed and bounded
  set; at :math:`s = 1` it is finite.)
- :math:`b^* = 0` *(power law).* The first gap gives :math:`E_i \ge x^b / b`. An
  item with failures adds at most :math:`C + N_i \log b_k` (Lemma 2's argument).
- :math:`b^* = -\infty` *(CoxLewis).* :math:`E_i \ge (1 - e^{b x}) / |b|`. Such an
  item adds at most :math:`b \sum t + N_i \log |b| + C`, the sum over its failures.
  Some failure is at an age above 0, and :math:`b \sum t` beats the logs.
- :math:`b^* = \infty`. Item :math:`i`'s last row with :math:`x_r > 0` runs from some
  :math:`V_i < M_i` to :math:`M_i`. What is taken off in it is at most
  :math:`\varphi_b(V_i)`: :math:`I` just after a failure is not below 0 for a
  rising baseline, as :math:`I(t) = [\varphi_b(t) - \varphi_b(T_p)] +
  \sum_{j=1}^{d-1} s^j [\varphi_b(T_{p-j+1}) - \varphi_b(T_{p-j})] + s^d
  \varphi_b(T_{p-d+1})`. So

  .. math::

      E_i \ge \int_{V_i}^{M_i} [\varphi_b(t) - \varphi_b(V_i)] dt \ge \delta M_i^b
      / b

  for some :math:`\delta > 0` and all large :math:`b` (CoxLewis: :math:`\delta e^{b
  M_i} / b`). Put :math:`\eta_i = \log b - b y_i` with :math:`y_i` linear in
  :math:`(1, z_i)`, :math:`w_i = \log M_i - y_i`, and :math:`\sigma \ge 0` the sum
  over the failures of :math:`\log(M_i / t)`. Then

  .. math::

      L \le N \log b + C - (b - 1) \sigma + \sum_{\text{failures}} b w_i - \delta
      \sum_i e^{b w_i} .

  If :math:`\sigma > 0`, every :math:`b w_i - \delta e^{b w_i}` summed over an
  item's failures is bounded above, and :math:`-(b - 1) \sigma` beats the log. If
  :math:`\sigma = 0`, every failure is at its item's last age, and by 2 and 1 the
  last case of Theorem 3 applies word for word. CoxLewis: the same with
  :math:`M_i - t`. :math:`\blacksquare`

**Peaks.** *More than one, the most not known.* Without covariates and with memory
1, on the line :math:`b = 1` of a power law :math:`I = s` after a failure and 1
before. One item that failed at 1, 2, 4, 8 and 16 and still runs at 32 has
there, with the best :math:`k`,

.. math::

    4 \log s - 5 \log(1 + 31 s) + 5 \log 5 - 5 \;\le\; 4 \log \tfrac{4}{31} - 5 =
    -13.19 ,

its value at :math:`s = 4 / 31`. At :math:`s = 1, b = 1/2` it has
:math:`-5 \log 2 - 5 \log(2 \sqrt{32}) + 5 \log 5 - 5 = -12.55`. At :math:`s = 0,
b = 1.1` the intensities at the later failures are :math:`T^{0.1} (2^{0.1} - 1)`,
with :math:`T = 1, 2, 4, 8`, and :math:`E = [1 + (2^{1.1} - 2.1) \sum_{j=0}^{4}
2^{1.1 j}] / 1.1 = 2.44`: the value is :math:`-11.54`. By the proof of Theorem 12
the likelihood has a highest point on :math:`0 < b \le 1` and one on
:math:`b \ge 1`. Both are above every value on the line :math:`b = 1`, so neither
is on it: they are two peaks.

**Convergence** from every start is false with two peaks. That a climb reaches one
is not proven: :math:`L` is not smooth where the intensity reaches 0 just as a
watch ends.

The fit in hand, by a search in boxes
-------------------------------------

For ARI, and for a Kijima or ARA fit with one covariate that is more than a name of
groups, the scale is put at its best and the rest is two or three numbers.

**Theorem 13.** *Let* :math:`\mathcal R` *be a closed box of the parameters that
are left, on which* :math:`L \le V`, *and let* :math:`L \le V'` *outside it. Then a
fit within* :math:`10^{-6}` *of* :math:`\max(V, V')` *is proven, and if some point
of* :math:`\mathcal R` *has* :math:`L \ge V'` *there is a highest point.*

*Proof.* :math:`L` is upper semicontinuous on a closed and bounded
:math:`\mathcal R`. :math:`\blacksquare`

:math:`V` comes from :mod:`surpyval.utils.box_proof`, a computation with ranges
that hold every value. That it holds, with the rounding, is Theorem 5 (a) of
:doc:`/proofs/general_prover`, whose :math:`\Omega` is :math:`V'` here, and
:math:`R` is :math:`\mathcal R`. :math:`V'` is worked out below.

- *ARI, large* :math:`b`. With each value of :math:`z` given a scale of its own (no
  less likely, Lemma 2), :math:`E \ge (M^b / b) \, [1 - r^b - b (1 - r) r^{b-1}]`,
  with :math:`r = V / M` for a row that ends at the group's last age. The bracket
  rises with :math:`b \ge 1`: its slope is :math:`r^{b-1} [-\log r \, (r + b (1 -
  r)) - (1 - r)]`, and :math:`-\log r \ge 1 - r`, :math:`r + b (1 - r) \ge 1`. So
  past :math:`b = \max(1, N / \sigma)` the bound :math:`-(b - 1) \sigma + N \log b`
  and the rest falls, and its value at one :math:`b` holds for all larger ones.
  CoxLewis: :math:`E \ge (e^{b M} / b) [1 - (1 + w) e^{-w}]` with :math:`w = b (M -
  V)`, which rises.
- *ARI, small* :math:`b`. :math:`E \ge \sum \min(1, x^{b_0}) / b` over the first gaps
  for :math:`b \le b_0`, and :math:`(b - 1) \log t` is at most the larger of its
  values at :math:`b = 0` and :math:`b_0`: the bound rises with :math:`b`.
  CoxLewis: :math:`-|b| \sum t + N \log |b|` falls past :math:`|b| = N / \sum t`.
- *The coefficient* :math:`g`. :math:`L` is concave in it, with the slope
  :math:`\sum_F z - N E[z]`, :math:`E` with the weights :math:`e^{g z_i} E_i`. The
  mean rises with :math:`g`. With each :math:`E_i` anywhere in its range over the box
  of the others, a :math:`g` at which the slope points inward for every choice is
  found, and beyond it nothing is higher.
- *Kijima and ARA, extreme* :math:`b`. With a scale for each value of :math:`z`,
  :math:`P` is concave in :math:`b` (Lemma 3). If at some :math:`b` it is at most
  :math:`V'` and falls, at every :math:`q` (Theorem 8's cells), it is at most
  :math:`V'` beyond.
- *Kijima, large* :math:`q`. Theorems 8 and 9 for the same :math:`P`. Where its
  tail is above the fit, nothing is proven.

What is open
------------

- Lives other than the Weibull, Rayleigh and Exponential in the Kijima and ARA
  models: that there is a best answer (Theorems 16 and 17 give data with none),
  peaks and ceiling.
- The most peaks that a likelihood of this page can have, but for G1 and Theorem 7:
  Theorem 19 gives a bound for the Weibull without covariates, too large to be of use.
- Condition 4 of Theorem 4 as a statement about the data alone, where
  :math:`c^* \Delta \le 0`.
- A ceiling with two or more covariates that are numbers, and for Kijima with one
  where the bound outside the box is too loose.
- Where there is no best answer the fit is kept at an ordinary peak, the highest that
  a grid of :math:`q` meets. That it is the highest of them, and that there always
  is one, is not proven.
- That the cells always end.
