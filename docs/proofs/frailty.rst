:orphan:

Proofs: Shared Frailty
======================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

This page proves what SurPyval says of the shared frailty fits:
``WeibullFrailty``, ``ExponentialFrailty``, ``CompetingRisksFrailty``,
``CoxFrailty`` and, for one random intercept, ``CoxMixedEffects``. For each: on
which data there is a best answer, whether there is only one, whether a climb
finds it, and what is worked out to show that the fit in hand is it. What is
not proven is said in its place, and gathered at the end.

**What is fitted must be the likelihood below.** Units are counted whole (``n``
copies of a row are ``n`` units of the group; the fits take no other weights). With
a *penalty* on the coefficients none of the theorems is about the fit. With the
*variance given*, Theorems 1, 2, 7 and 8 are, and what is said over all variances
is not. A law of the user's own is not a Weibull, whatever its name. In each of
these cases, and on the rows listed at the end, the fits say "not known".

The likelihood
--------------

Units come in groups :math:`g = 1, \dots, G`. The units of a group share a
frailty :math:`u_g > 0` that multiplies their hazards. The frailties are
independent, from a law with one parameter :math:`\theta \ge 0`:

.. list-table::
   :header-rows: 1
   :widths: 22 58 20

   * - Law
     - Density of :math:`w = \log u`, or the law
     - :math:`\theta` runs over
   * - Gamma
     - :math:`\frac{\nu^\nu}{\Gamma(\nu)} e^{\nu (w - e^w)}`,
       with :math:`\nu = 1 / \theta`
     - :math:`[0, \infty)`
   * - Lognormal
     - :math:`\sqrt{\nu / 2 \pi} \; e^{-\nu w^2 / 2}`
     - :math:`[0, \infty)`
   * - Inverse Gaussian
     - :math:`\sqrt{\nu / 2 \pi} \; e^{-w / 2 - \nu (\cosh w - 1)}`
     - :math:`[0, \infty)`
   * - Positive stable
     - :math:`E[e^{-s u}] = e^{-s^\alpha}`, with :math:`\alpha = 1 - \theta`
     - :math:`[0, 1)`

At :math:`\theta = 0` every frailty is 1: the model without a frailty. For the
first three laws :math:`\nu` is :math:`1 / \theta` all through.

Every unit is a failure, or was still running when last seen, and was watched
from the start. The cumulative hazards, at a frailty of 1, are exponentials of
linear functions of the parameters :math:`\phi \in \mathbb{R}^d`. A group has
*atoms* :math:`m \in g`, with known :math:`y_m` in :math:`\mathbb{R}^d` and
:math:`o_m`, and

.. math::

    H_g(\phi) = \sum_{m \in g} e^{y_m \cdot \phi + o_m} .

- *Weibull, of shape* :math:`b` *and scale* :math:`\alpha`: a unit of age
  :math:`x > 0` with covariates :math:`z` is one atom, :math:`\phi = (a, b,
  \beta)`, :math:`y = (1, \log x, z)`, :math:`a = -b \log \alpha`.
- *Exponential*: the same with :math:`b = 1` held: :math:`\phi = (a, \beta)`,
  and :math:`\log x` is in :math:`o_m`.
- *Several causes*: a unit is one atom for each cause, each cause with
  coordinates of its own in :math:`\phi`.
- *Cox, with Breslow's ties*: :math:`\phi = (\log h_1, \dots, \log h_K,
  \beta)`, with a jump :math:`h_k` of the baseline at each failure time. A unit
  is one atom, :math:`y = (e_k, z)`, for each failure time at which it was at
  risk. A group never at risk has no atom. It says nothing and is left out.

A failure :math:`f` is one of the atoms of its group: that of its cause, and for
Cox that of its own time. Some coordinates of :math:`\phi` are *shapes*
:math:`b_k > 0` (one for each Weibull cause). With :math:`D_g` the failures of
the group, whole numbers, and up to a constant, the log-likelihood is

.. math::

    \ell(\phi, \theta) = \sum_f \left[ y_f \cdot \phi + \log b_{k(f)} \right]
    + \sum_g \psi_\theta(D_g, H_g(\phi)) , \qquad
    \psi_\theta(D, H) = \log E[u^D e^{-u H}] ,

where :math:`\log b` is there only for a cause with a shape. There is at least
one failure, and the vectors :math:`y_m` span :math:`\mathbb{R}^d`. (If they do
not, some direction changes nothing: a coefficient is aliased, and is left out
before the fit.)

It helps to write this in another way. Let
:math:`\chi_\theta(D, H) = \psi_\theta(D, H) + D \log H =
\log E[(u H)^D e^{-u H}]`. Then

.. math::
    :label: split

    \ell(\phi, \theta) = \sum_f \left[ \log b_{k(f)} + y_f \cdot \phi
    + o_f - \log H_{g(f)} \right] + \sum_g \chi_\theta(D_g, H_g) - \sum_f o_f .

As a failure is an atom of its own group,
:math:`y_f \cdot \phi + o_f \le \log H_{g(f)}`.

A lemma for every law
---------------------

**Lemma 1.** *Let* :math:`\theta` *range over* :math:`[0, \Theta]` *(for the
positive stable, over* :math:`0 \le \theta \le 1 - \alpha_0` *with*
:math:`\alpha_0 > 0`). *There are numbers* :math:`C` *and* :math:`c > 0` *such
that for all those* :math:`\theta` *and all* :math:`H > 0`

.. math::

    \chi_\theta(D, H) \le C - c \, |\log H| \quad (1 \le D \le \max_g D_g) ,
    \qquad \chi_\theta(0, H) \le C - c \max(\log H, 0) .

*Proof.* Take :math:`0 < c \le 1`. For :math:`D \ge 1` the function
:math:`z^D e^{-z}` is at most :math:`K z^c` and at most :math:`K z^{-c}` for all
:math:`z > 0`, with some :math:`K`. So with :math:`z = u H`

.. math::

    e^{\chi_\theta(D, H)} \le K \min\left( H^c E[u^c], \; H^{-c} E[u^{-c}]
    \right) .

For :math:`D = 0`, :math:`e^{-z} \le \min(1, K z^{-c})` does the same. It
remains to choose :math:`c` so that :math:`E[u^c]` and :math:`E[u^{-c}]` are
bounded over the range of :math:`\theta`.

- *Gamma, inverse Gaussian.* :math:`E[u] = 1`, so :math:`E[u^c] \le 1`. For the
  inverse Gaussian :math:`E[1 / u] = 1 + \theta`, so :math:`E[u^{-c}] \le 1 +
  \Theta`. For the gamma :math:`E[u^{-c}] = \nu^c \Gamma(\nu - c) /
  \Gamma(\nu)`, which with :math:`c = \min(1/2, 1 / (2 \Theta))` is continuous
  on :math:`\nu \ge 1 / \Theta` and tends to 1 as :math:`\nu \to \infty`.
- *Lognormal.* :math:`E[u^{\pm c}] = e^{c^2 \theta / 2}`.
- *Positive stable.* :math:`E[u^c] = \Gamma(1 - c / \alpha) / \Gamma(1 - c)`
  for :math:`c < \alpha`, for negative :math:`c` too. Take
  :math:`c = \alpha_0 / 2`. :math:`\blacksquare`

Existence
---------

A direction :math:`v \in \mathbb{R}^d` *separates* if

- :math:`v \cdot y_f = 0` for every failure :math:`f`, and
  :math:`v \cdot y_m \le 0` for every atom :math:`m`;
- no shape falls along it; and
- some shape rises along it, or :math:`v \cdot y_m < 0` for some atom.

For a Cox fit this is a combination of the covariates that is, at every failure
time, the same for those that fail and nowhere larger among those at risk, and
somewhere smaller: what the Cox fit without a frailty is refused for.

**Theorem 1.** *If some direction separates,* :math:`\ell` *has no highest point,
over all parameters or at any one* :math:`\theta`.

*Proof.* Go from any :math:`(\phi, \theta)` to :math:`(\phi + t v, \theta)`,
:math:`t > 0`. No :math:`H_g` rises, no shape falls, and the terms
:math:`y_f \cdot \phi` stay. Either some :math:`\log b` with a failure rises, or
some :math:`H_g` falls, and :math:`\psi_\theta` falls strictly with
:math:`H`. (A shape without a failure is not in the model: a cause is one that
some unit failed from.) So no point is the highest. :math:`\blacksquare`

**Theorem 2.** *Suppose that no direction separates. Let* :math:`(\phi_n,
\theta_n)` *be a sequence with* :math:`\theta_n` *in the range of Lemma 1, along
which* :math:`|\phi_n| \to \infty` *or some shape tends to 0. Then*
:math:`\ell(\phi_n, \theta_n) \to -\infty`. *So* :math:`\ell` *has a highest
point over all* :math:`\phi` *and those* :math:`\theta`, *and at each one of
them.*

*Proof.* Suppose not. Then on a part of the sequence :math:`\ell \ge -M`. Every
bracket in :eq:`split` is at most :math:`\log b`, and every :math:`\chi` at most
:math:`C`.

*If* :math:`|\phi_n|` *is bounded on a further part,* a shape tends to 0. Its
:math:`\log b \to -\infty`, with a failure to carry it, and nothing else grows:
:math:`\ell \to -\infty`, a contradiction.

*Otherwise* let :math:`r_n = |\phi_n| \to \infty`, and pass to a part on which
:math:`\phi_n / r_n \to v`, :math:`|v| = 1`. As each :math:`\log b \le
\log r_n`, the other terms of :eq:`split` add up to at least
:math:`-M' - N \log r_n`, with :math:`N` the number of failures. Each of them is
bounded above, so each is at least :math:`-M'' - N \log r_n`. This and Lemma 1
give :math:`|\log H_g| \le C' (1 + \log r_n)` in every group with a failure, and
:math:`\log H_g \le C' (1 + \log r_n)` in the others. Hence
:math:`y_m \cdot \phi_n \le C'' (1 + \log r_n)` for every atom, and for a failure
:math:`y_f \cdot \phi_n \ge \log H_g - M'' - N \log r_n - o_f`. Divide by
:math:`r_n`: :math:`v \cdot y_m \le 0` for every atom and
:math:`v \cdot y_f = 0` for every failure. No shape falls along :math:`v`, as
shapes are above 0. As the :math:`y_m` span :math:`\mathbb{R}^d` and
:math:`v \ne 0`, :math:`v \cdot y_m \ne 0` for some atom, and then it is below 0.
So :math:`v` separates, a contradiction.

For the last sentence: :math:`\ell` is continuous in :math:`\phi` and
:math:`\theta` together, :math:`\theta = 0` included, as
:math:`u^D e^{-u H}` is a bounded continuous function of :math:`u` for
:math:`H > 0`, and the laws of :math:`u` change continuously. So the points at
least as good as a given one are a closed and bounded set.
:math:`\blacksquare`

What is left is :math:`\theta` at the end of its range. Call a direction
:math:`v` *gathering* if no shape falls along it, some shape rises, and
:math:`v \cdot y_f \ge v \cdot y_m` for every failure :math:`f` and every atom
:math:`m` of its group: along it the failures of each group move to the end of
their group.

**Lemma 2.** *If no direction is gathering, then*
:math:`A(\phi) = \sum_f [\log b_{k(f)} + y_f \cdot \phi + o_f -
\log H_{g(f)}]` *is bounded above.*

*Proof.* If not, take :math:`\phi_n` with :math:`A \ge 0` and
:math:`A \to \infty`. The largest shape :math:`b_n` then goes to infinity; pass
to a part on which it is always the same coordinate. Each term is at least
:math:`-N \log b_n` and :math:`\log H_g \ge y_m \cdot \phi + o_m`, so with
:math:`w_n = \phi_n / b_n`

.. math::

    (y_f - y_m) \cdot w_n \ge -\varepsilon_n , \qquad
    \varepsilon_n = \frac{N \log b_n + \max o - \min o}{b_n} \to 0 ,

for every failure and every atom of its group; the shapes in :math:`w_n` are at
least 0 and one of them is 1. This is a finite system of linear inequalities. If
it had no solution with 0 in place of :math:`\varepsilon_n`, then by Farkas'
lemma some combination of its lines, with weights at least 0, would read
:math:`0 \ge \delta` with :math:`\delta > 0`. The same combination with a small
:math:`\varepsilon_n` still would be a contradiction, so it would have no
solution then either. So it has one with 0, which is a gathering direction.
:math:`\blacksquare`

**Theorem 3.** *(Gamma, lognormal, positive stable.)* *If no direction separates and
none is gathering,* :math:`\ell` *has a highest point over all* :math:`\phi` *and
all* :math:`\theta`. *Its* :math:`\theta` *is 0 or finite (below 1 for the
positive stable).*

*Proof.* By :eq:`split`, :math:`\ell \le A(\phi) + \sum_g \chi_\theta(D_g, H_g)
+ \text{const}`, and :math:`\chi_\theta(0, H) \le 0`. For :math:`D \ge 1`:

- *Gamma and lognormal.* The density of :math:`w` is at most :math:`M_\theta`,
  its value at :math:`w = 0`: :math:`\nu^\nu e^{-\nu} / \Gamma(\nu)`, and
  :math:`\sqrt{\nu / 2 \pi}`. So

  .. math::

      e^{\chi_\theta(D, H)} \le M_\theta \int_{-\infty}^{\infty}
      (e^w H)^D e^{-e^w H} \, dw = M_\theta \, \Gamma(D) ,

  whatever :math:`H` is, and :math:`M_\theta \to 0` as
  :math:`\theta \to \infty`.
- *Positive stable.* With :math:`s = H^\alpha`, :math:`e^{\chi} = e^{-s}
  \sum_{j=1}^{D} c_{D,j} s^j`, where :math:`c_{1,1} = \alpha` and
  :math:`c_{d+1,j} = \alpha c_{d,j-1} + (d - j \alpha) c_{d,j}` (differentiate
  :math:`e^{-H^\alpha}`; :math:`c_{d,0} = 0`). By induction
  :math:`0 \le c_{D,j} \le \alpha D!`. As :math:`s^j e^{-s} \le j!`,
  :math:`e^{\chi} \le \alpha D! \sum_{j \le D} j!`, which goes to 0 with
  :math:`\alpha`.

With Lemma 2, :math:`\ell \to -\infty` as :math:`\theta` goes to its end,
whatever :math:`\phi` does. So the points as good as a given one have
:math:`\theta` in a range of Lemma 1, and Theorem 2 finishes the proof.
:math:`\blacksquare`

**Theorem 4.** *(No highest point.)* *Take the same three laws. Let a direction*
:math:`v` *be gathering, with a rising shape for every cause. If there are more
failures than groups with a failure, the likelihood has no upper limit.*

*Proof.* Adding one number to the level of every cause adds it to every
:math:`v \cdot y_m`, and :math:`v` stays gathering. So let :math:`T_g`, the
largest :math:`v \cdot y_m` in the group, be at least 0. Take
:math:`\phi = t v` with :math:`t \to \infty`, and :math:`\theta = t^2` for the
lognormal, :math:`\nu = 1 / t` for the gamma, :math:`\alpha = 1 / t` for the
positive stable. In what follows :math:`c > 0` and :math:`C` are numbers that do
not depend on :math:`t`. The shapes give :math:`N \log t - C`. In a group with
:math:`D \ge 1` all failures have :math:`v \cdot y_f = T_g`, and
:math:`H_g \le C e^{t T_g}`. With :math:`z = u e^{t T_g}` its factor is at least
:math:`E[z^D e^{-C z}]`, times a constant.

- *Gamma, lognormal.* :math:`z^D e^{-C z} \ge c` where
  :math:`|\log z| = |w + t T_g| \le 1`. There the density of :math:`w` is at
  least :math:`c / t`: the lognormal's is :math:`(2 \pi)^{-1/2} t^{-1}
  e^{-w^2 / 2 t^2}` with :math:`|w| \le t T_g + 1`; the gamma's has
  :math:`\nu w \ge -T_g - 1`, :math:`\nu e^w \le e`, and
  :math:`\nu^\nu / \Gamma(\nu) \ge c \nu`. So the factor is at least
  :math:`c / t`.
- *Positive stable.* Here :math:`s = H_g^{1/t}` lies between
  :math:`e^{T_g} c` and :math:`C e^{T_g}`, and
  :math:`c_{D,1} = \alpha \prod_{d=1}^{D-1} (d - \alpha) \ge c / t`. So
  :math:`e^\chi \ge c / t`, and the factor is that but for a constant.

A group without a failure has a factor of at least a constant:
:math:`e^{-C}` times the chance that :math:`w \le -t T_g`, which is at least
:math:`c` for the first two (the densities above are at least :math:`c / t` over
a stretch of length :math:`t`), and :math:`e^{-s} \ge c` for the third. So

.. math::

    \ell(t v, \theta(t)) \ge (N - G_+) \log t - C ,

with :math:`G_+` the groups with a failure. :math:`\blacksquare`

**Theorem 5.** *(Inverse Gaussian.)* *If no direction separates,* :math:`\ell` *has a
highest point, at a* :math:`\theta` *that is 0 or finite.*

*Proof.* By Theorem 2 there is a best point with :math:`\theta \le 1`. For
:math:`\theta \ge 1` put :math:`\kappa = 1 / \theta \in (0, 1]` and
:math:`u = \kappa y`. With :math:`S_g = \kappa H_g`, which only moves the level
of each cause (or every :math:`\log h_k`), the :math:`\kappa^D` of the frailties
cancels against that of the failures, and a group adds

.. math::

    \kappa + \log \int_0^\infty y^D e^{-S y - \kappa^2 y / 2} \, p(y) \, dy ,
    \qquad p(y) = \frac{y^{-3/2} e^{-1 / (2 y)}}{\sqrt{2 \pi}} .

:math:`p` is a density, of the positive stable law with :math:`\alpha = 1/2` but
for scale. This is defined at :math:`\kappa = 0` too. The integral times
:math:`S^D` is at most :math:`E[(S y)^D e^{-S y}]`, and :math:`E[y^{\pm 1/4}]`
is finite, so the bounds of Lemma 1 hold for all
:math:`\kappa \in [0, 1]` with :math:`c = 1/4`. The proof of Theorem 2 used
nothing else. So there is a best point over :math:`\kappa \in [0, 1]`.

It is not at :math:`\kappa = 0`. At fixed :math:`S_g > 0` the slope in
:math:`\kappa` of a group's part is :math:`1 - \kappa E[y]`, the mean taken with
the weight :math:`y^D e^{-S y - \kappa^2 y / 2} p(y)`. That mean stays bounded as
:math:`\kappa \to 0`, as :math:`S > 0`. So the slope tends to 1 for each group,
and to :math:`G` for all: from any point with :math:`\kappa = 0` the
log-likelihood rises. The better of the two best points is the highest of all.
:math:`\blacksquare`

**Theorem 6.** *(One group.)* *With* :math:`G = 1` *and any of the four laws, every*
:math:`(\phi, \theta)` *with* :math:`\theta > 0` *is lower than some point with*
:math:`\theta = 0`.

*Proof.* Moving all levels (or all :math:`\log h_k`) by one number changes
:math:`H` to any value we like and nothing else in the brackets of
:eq:`split`. At :math:`\theta = 0`, :math:`\chi = D \log H - H`, which at
:math:`H = D` is :math:`D \log D - D`, the largest value of
:math:`\log(z^D e^{-z})`, taken at :math:`z = D` alone. At any
:math:`\theta > 0`, :math:`\chi` is the log of a mean of :math:`z^D e^{-z}` over
more than one value of :math:`z`, which is lower. :math:`\blacksquare`

**Units inspected.** The rest of this section is about a Weibull or an Exponential
baseline with one cause, where units may also be *inspected*: found to have failed
between the ages :math:`L < R`. With :math:`L = 0` a unit is *found failed*. Write
:math:`y_x` for the atom of a unit at the age :math:`x`. A failure has one atom,
:math:`y_f`, a unit still running one, and a unit inspected two, :math:`y_L` and
:math:`y_R` (:math:`y_R` alone where :math:`L = 0`). Call the atoms of the running
units and the :math:`y_L` *floors* (their hazard may only be small) and the
:math:`y_R` *roofs*. All of them span :math:`\mathbb{R}^d`. Given its frailty a unit
has, with :math:`H_m = e^{y_m \cdot \phi + o_m}`, the likelihood
:math:`b \, u H_f e^{-u H_f}` but for a constant, :math:`e^{-u H}`, or
:math:`e^{-u H_L} - e^{-u H_R}`.

A direction :math:`v` now *separates* if :math:`v \cdot y = 0` for every failure,
:math:`v \cdot y \le 0` for every floor and :math:`v \cdot y \ge 0` for every roof,
no shape falls, and one of these is strict or a shape with a failure rises. For
failures and running units this is the definition above.

**Theorem 16.** *(Units inspected, a variance in a bounded range.)* *Take the gamma,
lognormal or inverse Gaussian. (a) If some direction separates,* :math:`\ell` *has
no highest point, over all parameters or at any one* :math:`\theta`. *(b) If none
does, and for a Weibull some unit is a failure or was inspected with* :math:`L >
0`, *then* :math:`\ell` *has a highest point at each* :math:`\theta` *and over each
range* :math:`[0, \Theta]`.

*Proof.* (a) Go along :math:`v`. Given the frailties no unit's likelihood falls:
:math:`H_f` stays, floors fall, roofs rise. One rises strictly, at every
:math:`u > 0`, or :math:`\log b` does. So the mean over the
frailties rises.

(b) Take :math:`(\phi_n, \theta_n)` with :math:`\theta_n \le \Theta`,
:math:`\ell \ge -M`, and :math:`r_n = |\phi_n| \to \infty`, and pass to a part with
:math:`\phi_n / r_n \to v`. No shape falls along :math:`v`. Every unit's
likelihood given :math:`u` is at most a constant, times :math:`b \le r_n` for a
failure. Suppose that :math:`v` breaks one of the conditions, by :math:`\delta >
0`, at some unit. With the :math:`c` of Lemma 1's proof for this :math:`\Theta`, for which
:math:`E[u^{\pm c}]` is bounded, and a constant :math:`K`, that unit's likelihood is
at most

- :math:`K b \min((u H_f)^c, (u H_f)^{-c})` for a failure;
- :math:`e^{-u H} \le K (u H)^{-c}` for a floor (for :math:`y_L` too, as
  :math:`e^{-u H_L} - e^{-u H_R} \le e^{-u H_L}`);
- :math:`1 - e^{-u H_R} \le (u H_R)^c` for a roof (:math:`c \le 1`).

The mean is at most :math:`K' r_n e^{-c \delta r_n / 2}` for large :math:`n`, and all
the other units together add at most a power of :math:`r_n`. So :math:`\ell \to
-\infty`, a contradiction. Hence :math:`v` keeps every condition. As the atoms span
and :math:`v \ne 0`, some :math:`v \cdot y \ne 0`, and that condition is strict:
:math:`v` separates, a contradiction. So the points as good as a given one are
bounded. A Weibull's shape stays away from 0 on them: as :math:`b \to 0` with
:math:`\phi` bounded, a failure's :math:`\log b \to -\infty`, and
:math:`H_R - H_L \to 0` for a unit inspected with :math:`L > 0`, whose likelihood is
at most :math:`(u (H_R - H_L))^c`, with a mean that goes to 0 evenly in
:math:`\theta`. As in Theorem 2, :math:`\ell` is continuous, and there is a best point.
:math:`\blacksquare`

*Where a Weibull has only running units and units found failed,* the best shape can be
0, which is no Weibull: *open here*.

What is left is a variance without end. A group is *held* if it has a failure, or
a floor and a roof (of one unit or of two). A group that is not held has only
running units, or only units found failed, and a frailty near 0 or a very large one
explains it whole. Let :math:`U` be the directions that keep the shape and along
which, in each held group, all atoms move alike (:math:`v \cdot y` is one number for
the group). Call :math:`v` *gathering* if it is not in :math:`U`, no shape falls
along it, and in every held group no floor is above a roof, no failure below a floor
and none above a roof, in :math:`v \cdot y`, and the failures are level. (For
failures and running units a gathering direction as defined above is one here.)

**Theorem 17.** *(Units inspected, gamma and lognormal, a variance without end.)*
*If no direction separates and none is gathering, some group is held, and for a
Weibull some unit is a failure or was inspected with* :math:`L > 0`, *then*
:math:`\ell` *has a highest point over all* :math:`\phi` *and* :math:`\theta`, *at
a* :math:`\theta` *that is 0 or finite.*

*Proof.* By Theorem 16 it is enough that :math:`\ell(\phi_n, \theta_n) \to -\infty`
whenever :math:`\theta_n \to \infty`. A group that is not held adds at most 0. As
the density of :math:`w` is at most :math:`M_\theta \to 0` (Theorem 3), a held one
has at most the likelihood :math:`M_\theta J_g(\phi)`, :math:`J_g` the integral of
its likelihood over all :math:`w`. That does not change along :math:`U`: adding one
number to all :math:`y_m \cdot \phi` of a group only moves :math:`w`. So let
:math:`\phi_n'` be :math:`\phi_n` less its part in :math:`U`, and
:math:`r_n = |\phi_n'|`. The shape is the same in both, so :math:`b \le r_n`.

For a failure alone the integral is :math:`b` but for a constant; for a floor
:math:`H` and a roof :math:`H'` it is

.. math::

    \int_{-\infty}^{\infty} e^{-e^w H} (1 - e^{-e^w H'}) \, dw = \log\left( 1 +
    \frac{H'}{H} \right) ,

and for the unit with both, :math:`e^{-u H_L} - e^{-u H_R}`, it is
:math:`\log(H_R / H_L)`, less than that. With the other units of the group at most a
constant, or that times :math:`b` for a failure, :math:`J_g \le K (1 + r_n)^{N}`,
:math:`N` the units.

*If* :math:`r_n` *is bounded on a part,* so is every :math:`J_g`, and
:math:`\ell \to -\infty` with :math:`\log M_\theta`. *Otherwise*
:math:`\phi_n' / r_n` tends on a part to some :math:`v` of length 1, at right angles
to :math:`U` and so not in it, along which no shape falls. It is not gathering, so in some
held group it breaks a condition by :math:`\delta > 0`. If a floor is above a roof,
:math:`J_g` is at most :math:`K r_n^N \log(1 + e^{-\delta r_n / 2})`. If a failure is
below a floor, or above a roof, :math:`u H_f e^{-u H_f} e^{-u H} \le u H_f e^{-u H}`
has the integral :math:`H_f / H`, and :math:`u H_f e^{-u H_f} (1 - e^{-u H'}) \le u^2
H_f H' e^{-u H_f}` has :math:`H' / H_f`. If two failures are not level, :math:`u^2 H_f
H_{f'} e^{-u (H_f + H_{f'})}` has at most :math:`\min(H_f, H_{f'}) / \max(H_f,
H_{f'})`. All go to 0 faster than any power of :math:`r_n`, while the other
:math:`J_g` grow by powers of it at most. So :math:`\ell \to -\infty`.
:math:`\blacksquare`

*For failures and running units* Theorem 17 asks for more than Theorem 3, and does not
replace it: a covariate alone can be gathering here, with no shape that rises. It is
enough that no direction with a rising shape is gathering wherever every held group
has a failure:

**Theorem 17a.** *(Every held group with a failure.)* *Let the baseline be a Weibull
and take Theorem 17, with a failure in every held group. Then its claim holds if no
direction is gathering along which the shape rises. For an Exponential it holds with
no condition on gathering directions.*

*Proof.* By Theorem 16 it is enough that :math:`\ell \to -\infty` along any
:math:`(\phi_n, \theta_n)` with :math:`\theta_n \to \infty`. Suppose that
:math:`\ell \ge -M` on a part. In a held group with the failures :math:`D_g \ge 1` all
other factors are at most 1, so :math:`J_g \le K b^{D_g}` (:math:`b = 1` for the
Exponential). If :math:`b_n` is bounded on a part, :math:`\log M_\theta \to -\infty`
decides. Otherwise :math:`b_n \to \infty` on a part. As :math:`M_\theta \to 0`, each
:math:`J_g` is then at least a constant times a power of :math:`1 / b_n`. By the bounds
in the proof of Theorem 17 each of the conditions of a gathering direction is broken by
:math:`\phi_n` by no more than :math:`C (1 + \log b_n)`: with
:math:`v = \phi_n / b_n` by no more than :math:`\varepsilon_n \to 0`. As in Lemma 2,
Farkas' lemma gives a solution with 0 in place of :math:`\varepsilon_n` and the shape
1: a gathering direction with a rising shape, a contradiction. :math:`\blacksquare`

**Theorem 18.** *(Units inspected, inverse Gaussian.)* *If no direction separates,
for a Weibull some unit is a failure or was inspected with* :math:`L > 0`, *and every
group has a unit that is not one found failed, then* :math:`\ell` *has a highest
point, at a* :math:`\theta` *that is 0 or finite.*

*Proof.* As Theorem 5. With :math:`\kappa = 1 / \theta`, :math:`u = \kappa y` and
every :math:`S = \kappa H`, which only moves the level, a group adds
:math:`\kappa + \log \int_0^\infty \mathcal{L}_g(y) \, e^{-\kappa^2 y / 2} \, p(y) \,
dy`, :math:`\mathcal{L}_g(y)` its likelihood given :math:`y` with :math:`S` in place
of :math:`H`. The weight beside :math:`p` is at most :math:`e`, and
:math:`E[y^{\pm 1/4}]` under :math:`p` is finite, so the proof of Theorem 16 (b) holds
for all :math:`\kappa \in [0, 1]`, and there is a best point over them. It is not at
:math:`\kappa = 0`: the slope there of a group's part is the limit of :math:`1 -
\kappa E[y]`, the mean given the data. A unit that is a failure, still running or
inspected with :math:`L > 0` puts a factor :math:`e^{-S y}`, :math:`S > 0`, in
:math:`\mathcal{L}_g`, so that mean stays bounded and the slope is 1. With Theorem 16
for :math:`\theta \le 1` the better of two best points is the highest of all.
:math:`\blacksquare`

A group in which every unit was found failed is left out for a reason: there
:math:`E[y]` grows as :math:`1 / \kappa`, and the slope is :math:`1 - 1 / P`, with
:math:`P < 1` the chance of its data at :math:`\kappa = 0`: below 0. With enough of
such groups the likelihood may be highest where the variance has no end: *open*.

**Late entry, by groups.** With ``entry_selects="groups"`` a group is in the data
because all its units had survived to their entries :math:`\tau_i`. Its likelihood is
divided by :math:`E[e^{-u A_g}]`, :math:`A_g` the sum of the cumulative hazards at the
entries. Let the baseline be a Weibull or an Exponential with one cause, the units
failures or still running, and :math:`\tau_i < x_i`. A unit has an *exit atom*
:math:`y_{x_i}` and, if it entered late, an *entry atom* :math:`y_{\tau_i}`. The atoms
span :math:`\mathbb{R}^d`.

**Lemma 6.** *Let* :math:`u` *be a gamma or an inverse Gaussian frailty of mean 1 and
variance* :math:`\theta`. *Then*

.. math::

    \frac{E[u^D e^{-u H}]}{E[e^{-u A}]} = m^D \, E\left[ \tilde u^D e^{-\tilde u \, m (H -
    A)} \right] ,

*with* :math:`\tilde u` *of the same law, of mean 1 and variance* :math:`\tilde\theta`:
*for the gamma* :math:`m = 1 / (1 + \theta A)`, :math:`\tilde\theta = \theta`; *for the
inverse Gaussian* :math:`m = (1 + 2 \theta A)^{-1/2}`, :math:`\tilde\theta = \theta m`.

*Proof.* The left side is the mean of :math:`u^D e^{-u (H - A)}` under the law whose
density is in proportion to :math:`e^{-u A}` times that of :math:`u`. For the gamma
this is :math:`u^{\nu - 1} e^{-(\nu + A) u}`, the law of :math:`m \tilde u`. For the
inverse Gaussian it is :math:`u^{-3/2} e^{-(\nu + 2 A) u / 2 - \nu / 2 u}`; the law of
:math:`m \tilde u` with :math:`\tilde\nu = 1 / \tilde\theta` has :math:`u^{-3/2}
e^{-\tilde\nu u / 2 m - \tilde\nu m / 2 u}`, the same where :math:`\tilde\nu m = \nu` and
:math:`\tilde\nu / m = \nu + 2 A`. :math:`\blacksquare`

So a group watched from its entries is one of the kind above with
:math:`m (H - A)` for its hazard. For a direction :math:`v` let :math:`\delta_g` be the
largest :math:`v \cdot y` of the group's exit atoms, and :math:`\alpha_g` the larger of 0
and the largest of its entry atoms. Say that :math:`v \ne 0` *escapes* if no shape
falls along it and in every group :math:`\delta_g \le \alpha_g`, and where the group
has a failure :math:`\delta_g \ge 0` and :math:`v \cdot y_f = \delta_g` for all of
them. Without late entry this is a direction that separates.

**Theorem 20.** *(Late entry by groups, a variance in a bounded range.)* *Take the
gamma or the inverse Gaussian. If no direction escapes, and for a Weibull some
failure was watched from the start, then* :math:`\ell` *has a highest point over each
range* :math:`[0, \Theta]` *of the variance.*

*Proof.* By Lemma 6 a group adds, but for a constant,

.. math::

    \sum_f \log \frac{b H_f}{H - A} + \chi_{\tilde\theta}(D, H') , \qquad
    H' = m (H - A) ,

:math:`\chi` as in Lemma 1, which holds for all :math:`\tilde\theta \le \Theta`. As
:math:`H - A \ge H_f - A_f`, the first terms are at most :math:`\log [b / (1 - (\tau_f /
x_f)^b)] \le \log [C (1 + b)]`, and at most :math:`\log b` where the failure was watched
from the start. Suppose that :math:`\ell(\phi_n, \theta_n) \ge -M` with :math:`r_n =
|\phi_n| \to \infty`, and pass to a part with :math:`\phi_n / r_n \to v`. As
:math:`\log b \le \log r_n`, every term is at most :math:`C (1 + \log r_n)`, so each is at least :math:`-C' (1 + \log r_n)`. For the
failure watched from the start this gives :math:`b_n \ge r_n^{-C''}`.

As :math:`H - A = \sum_i H_i (1 - (\tau_i / x_i)^b)`, with factors between
:math:`c \min(1, b)` and 1, :math:`\log(H - A) / r_n \to \delta_g`. And :math:`0 \le
-\log m \le \log(1 + 2 \Theta A)`, so on a part :math:`-\log m / r_n` tends to some
:math:`s_g` between 0 and :math:`\alpha_g`, and :math:`\log H' / r_n \to \delta_g - s_g`.
In a group with a failure Lemma 1 gives :math:`|\log H'| \le C (1 + \log r_n)`, so
:math:`\delta_g = s_g`, in :math:`[0, \alpha_g]`; and the first terms give
:math:`v \cdot y_f \ge \delta_g`, so they are equal. In a group without one Lemma 1 gives
:math:`\log H' \le C (1 + \log r_n)`, so :math:`\delta_g \le s_g \le \alpha_g`. No shape
falls along :math:`v`. So :math:`v` escapes, a contradiction. The points as good as a
given one are therefore bounded, and :math:`b` stays away from 0 on them, as
:math:`\log b` at the failure watched from the start would go to :math:`-\infty`. As
:math:`\ell` is continuous, there is a highest one. :math:`\blacksquare`

*For an Exponential without covariates* the only directions are the level up and the
level down. Down does not escape, as :math:`\delta_g < 0` with a failure. Up escapes if
and only if every group has a unit that entered late. *So one group watched from the
start is enough there.*

**Theorem 21.** *(The gamma, a variance without end.)* *If moreover no direction is
gathering, in the sense of Lemma 2 with the exit atoms, then* :math:`\ell` *has a
highest point over all* :math:`\phi` *and* :math:`\theta`.

*Proof.* As in Theorem 3, :math:`\chi_\theta(D, H') \le \log [M_\theta \Gamma(D)]` for
:math:`D \ge 1`, whatever :math:`H'` is, and :math:`\chi_\theta(0, H') \le 0`. It remains
that :math:`\sum_f \log [b H_f / (H - A)]` is bounded above. Where :math:`b \le 1` each
term is, by the proof of Theorem 20. Where :math:`b \ge 1`, :math:`H - A \ge c \sum_i H_i`,
and Lemma 2 bounds what is left. So :math:`\ell \to -\infty` as :math:`\theta \to
\infty`, evenly in :math:`\phi`, and Theorem 20 finishes the proof.
:math:`\blacksquare`

**Theorem 22.** *(Every group entered late.)* *Take the gamma, and let every group have
a unit that entered late. Move the level alone:* :math:`t = e^{-a}`, *every*
:math:`H_g = \bar H_g / t` *and* :math:`A_g = \bar A_g / t`. *As* :math:`t \to 0` *the
log-likelihood tends to a finite number, with the slope in* :math:`t`

.. math::

    \nu \sum_g \left( \frac{\nu}{\bar A_g} - \frac{D_g + \nu}{\bar H_g} \right) .

*Where this is below 0 it rises to that number as the level goes up without end.*

*Proof.* A group adds :math:`\nu \log(\nu + A) - (D + \nu) \log(\nu + H)` and
:math:`\log h_f` for each failure, but for what depends on :math:`\nu` alone. With
:math:`h_f = \bar h_f / t` the powers of :math:`t` cancel, and :math:`\nu \log(\nu t + \bar
A) - (D + \nu) \log(\nu t + \bar H)` is left, smooth at :math:`t = 0` as
:math:`\bar A > 0`. :math:`\blacksquare`

*An example without a highest point* (computed). Ten groups of one unit each entered at
the age 1 and failed after another 0.05, 0.1, 0.1, 0.2, 0.3, 0.5, 1, 3, 20 and 60. For
an Exponential of rate :math:`\lambda` with a gamma frailty the time after the entry has
the survival :math:`(1 + y / \kappa)^{-\nu}`, :math:`\kappa = 1 + \nu / \lambda`: a Lomax law
with :math:`\kappa > 1`. Its best log-likelihood at :math:`\kappa` falls all the way from
:math:`-20.644` at :math:`\kappa = 1`, which is :math:`\lambda = \infty`, through
:math:`-22.10` at 2 and :math:`-24.37` at 5. So from any
parameters the best at a smaller :math:`\kappa` are better, and as :math:`\kappa \to
1` their rate :math:`\nu / (\kappa - 1)` grows without end: no rate is the best.
The data ask for more spread than a frailty can leave among groups that were all still
running at one age.

**Hazards of some groups alone.** Let there be several causes :math:`k`, the gamma,
entry by groups, and baselines :math:`e^{a_k} \Lambda_k(t)`, :math:`\Lambda_k` with a
shape of its own or none. The hazard of cause :math:`k` for a unit with covariates
:math:`z` is in proportion to :math:`e^{a_k + z \cdot \beta_k}`. A *way* is a vector
:math:`w = (a_k, d_k)_k \ne 0`, and on it the parameters go from :math:`\phi` to
:math:`\phi + s w`, :math:`s \to \infty`. The log hazard of cause :math:`k` at
:math:`z` *grows* at the rate :math:`r_k(z) = a_k + d_k \cdot z`. Let :math:`G_g` be
the largest rate of a cause and a unit of group :math:`g`, and :math:`H'_g` and
:math:`A'_g` the sums :math:`H_g` and :math:`A_g` at :math:`\phi` over those causes and
units alone whose rate is :math:`G_g`.

**Theorem 23.** *(a) Let every failure of each group have the rate* :math:`G_g`, *let*
:math:`G_g \ge 0` *in each group with a failure, and* :math:`A'_g > 0` *where*
:math:`G_g > 0`. *Then the log-likelihood tends to a number*
:math:`\ell_w(\phi, \theta)`: *a group with* :math:`G_g > 0` *adds*

.. math::

    \sum_f \log h_f - D \log (\theta H'_g) - \frac{1}{\theta} \log \frac{H'_g}{A'_g} +
    \sum_{j < D} \log (1 + j \theta) ,

*one with* :math:`G_g = 0` *what it adds in the model with* :math:`H'_g` *and*
:math:`A'_g` *for* :math:`H_g` *and* :math:`A_g`, *and one with* :math:`G_g < 0`
*nothing. Otherwise the log-likelihood tends to* :math:`-\infty`.

*(b) The ways that meet the conditions of (a) in the groups with a failure, those on*
:math:`A'_g` *left out, and have* :math:`G_g \le 0` *in each group with neither a failure
nor a late entry, are a closed convex cone given by linear equations and
inequalities. Each is a sum, with weights above 0, of its rays: of the extreme rays of
its part across the lines that it holds, and of vectors of a basis of these lines and
their negatives. And if the way meets the condition on* :math:`A'_g` *in the groups with a
failure, so does each of these rays.*

*(c) Let such a* :math:`w` *be a sum with the ray* :math:`\rho` *in it. Let*
:math:`\bar\ell_\rho` *be* :math:`\ell_\rho` *without the groups that have no failure.
Then* :math:`\sup \ell_w \le \sup \bar\ell_\rho`. *If* :math:`r_k(z) > 0` *on*
:math:`w` *for some* :math:`k`, *then so it is on some ray in it. If on every ray all
causes have one rate at* :math:`z`, *a group with no failure whose units all have the
covariates* :math:`z` *may be kept in* :math:`\bar\ell_\rho`, *for such* :math:`w` *and*
:math:`\rho`.

*Proof.* (a) A group adds :math:`\sum_f \log h_f + \sum_{j < D} \log(1 + j \theta) - (D +
1/\theta) \log(1 + \theta H_g) + (1/\theta) \log(1 + \theta A_g)`. Along the way :math:`H_g =
e^{s G_g} (H'_g + o(1))`, and :math:`A_g = e^{s G_g} (A'_g + o(1))`; the failures add
:math:`s \sum_f r_f` more, at most :math:`s D G_g`. Let :math:`G_g > 0`. If :math:`A'_g > 0`
and every :math:`r_f = G_g`, the terms in :math:`s` are :math:`s D G_g - (D + 1/\theta) s G_g
+ s G_g / \theta = 0`, and what is left tends to the number above. If some :math:`r_f <
G_g` or :math:`A'_g = 0`, then :math:`\log(1 + \theta A_g) \le s G_g + O(1)` with less than
that in the second case, and the terms fall without end. If :math:`G_g = 0`, the
hazards with a rate below 0 go to 0, and the sum tends to the number said, but to
:math:`-\infty` if a failure has a rate below 0. If :math:`G_g < 0`, :math:`H_g` and
:math:`A_g` go to 0 and the failures, if any, to :math:`-\infty`. No group's term tends to
:math:`+\infty`, so one that tends to :math:`-\infty` takes the sum there.

(b) For a group with a failure :math:`f` the conditions say :math:`r_f = r_{f'}` for its
other failures, :math:`r_f \ge r` for every cause and unit of it, and :math:`r_f \ge 0`,
with equality if it has no late entry; for a group with neither, :math:`r \le 0`. All
are linear in :math:`w`. A closed convex cone that such conditions give is its lines and
its part across them, which holds no line and is made by its extreme rays (Minkowski
and Weyl). Let :math:`w = \sum_i \lambda_i \rho_i`,
:math:`\lambda_i > 0`, and let in a group with a failure the rate of a late entry, of some
cause, be :math:`r_f` on :math:`w`. On each :math:`\rho_i` it is at most :math:`r_f`, so it is
equal on each.

(c) Leave out the groups with no failure: each has a likelihood of at most 1, so
:math:`\ell_w \le \bar\ell_w`. In the others the rate of a unit and a cause is
:math:`G_g` on :math:`w` if and only if it is on every :math:`\rho_i`, as in (b), and
:math:`G_g(w) = \sum_i \lambda_i G_g(\rho_i)`. So first along :math:`\rho`, then along
:math:`w' = w - \lambda \rho`, with :math:`\lambda` its weight, the same terms are left as along
:math:`w`:

.. math::

    \bar\ell_w(\phi, \theta) = \lim_{s \to \infty} \bar\ell_\rho(\phi + s w', \theta) \le
    \sup \bar\ell_\rho .

(In a group with :math:`G_g(\rho) = 0` that is (a) for the way :math:`w'`; in one with
:math:`G_g(\rho) > 0` the number of (a) for :math:`\rho` has its powers of :math:`e^s` cancel, as
there.) :math:`r_k(z)` is linear in :math:`w`, so with a sum above 0 it is above 0 on some
ray. Last, let all units of a group with no failure have the covariates :math:`z`, and
the causes one rate there. Then every hazard in it has the same rate, above 0, on
:math:`w` and on :math:`\rho`. So it adds :math:`-(1/\theta) \log (H_g / A_g)`, the sums over
all of it, on both; and along :math:`w'` its hazards change by one factor, which leaves
that as it is. :math:`\blacksquare`

So let :math:`c` be the log-likelihood at the edge of a likelihood region. If
:math:`\sup \ell_\rho > c` on a ray whose hazards at :math:`z` grow, and whose groups with no
failure meet (a) too, the region holds hazards at :math:`z` of any size, and an upper
bound on them has no end. If :math:`\sup \bar\ell_\rho < c` on every ray whose hazards at
:math:`z` grow, it holds none on any way. Without groups that have no failure the
two are the same number, and one or the other is the case.

**Theorem 24.** *(The incidence there.) Let the hazard of some cause at* :math:`z` *grow
on a way* :math:`w`, *and let the cumulative hazards of the baselines be in proportion to*
:math:`t^{b_k}`, :math:`b_k = 1` *for an Exponential. Let* :math:`J` *be the causes with
the largest* :math:`r_j(z) / b_j`. *As* :math:`s \to \infty` *the chance to have failed by
any age* :math:`t > 0` *tends to 1, and the incidence at* :math:`t` *of a cause outside*
:math:`J` *to 0. That of a cause in* :math:`J` *tends to 1 if it is alone there, and to its
hazard at* :math:`z` *over the sum of those of* :math:`J` *if these have one shape.*

*Proof.* Let :math:`v` be that largest number, above 0. Given the frailty :math:`u`, the
cumulative hazard of cause :math:`j` at the age :math:`e^{-s v} y` is :math:`u \, e^{s (r_j -
b_j v)}` times what it is at :math:`y` for :math:`\phi`. For the causes in :math:`J` that
does not depend on :math:`s`, and for the others it goes to 0. So on the scale of
:math:`y` the age and the cause of the failure have a law in the limit, that of the causes
of :math:`J` alone, in which every unit fails; and :math:`t` is at :math:`y = e^{s v} t \to
\infty`. The share of a cause in it is 1 if it is alone. With one shape the hazards of
:math:`J` are in one proportion at every age, and the share is that of its own. Neither
depends on :math:`u`, so the average over :math:`u` is the same. :math:`\blacksquare`

So the extremes of the incidence over a likelihood region that holds
hazards on :math:`w` include those of this share over the :math:`\phi` and :math:`\theta`
with :math:`\ell_w(\phi, \theta) > c`.

**Baselines that no parameter scales** (an argument, not one of the numbered theorems). A
multiple of the hazard of a LogNormal, a LogLogistic or a Gamma is not one of its family.
Let every group have a late entry and let the covariates not be able to multiply the
hazards of a group by themselves (no combination of them is the same in all of a group).
Then hazards without bound come from the baselines alone, and the number that the
log-likelihood tends to is that of Theorem 23 with every rate 1, at the shapes that the
cumulative hazards :math:`H` tend to, one divided by another:

- LogNormal: :math:`H = -\log \bar\Phi(z)`, :math:`z = (\log t - \mu) / \sigma`. It is large
  only where :math:`z` is, and then :math:`H \sim z^2 / 2`. So the shape is
  :math:`\log(t / c)_+^2`, :math:`c = e^\mu` as :math:`\sigma \to 0`; with :math:`\mu \to
  -\infty` it is a constant, which is the same with :math:`c \to 0`.
- LogLogistic: :math:`H = \log(1 + e^w)`, :math:`w = \beta \log(t / \alpha)`, is large only
  where :math:`w` is, and then :math:`H \sim w`. So the shape is :math:`\log(t / c)_+`,
  :math:`c = \alpha`.
- Gamma: :math:`H = -\log Q(\alpha, \beta t)`. It is large with :math:`\beta t / \alpha > 1` and
  :math:`\alpha \to \infty`, where :math:`H \sim \alpha (t / c - 1 - \log(t / c))` with :math:`c =
  \alpha / \beta`; with :math:`\beta \to \infty` and :math:`\alpha` bounded, where :math:`H \sim
  \beta t` if :math:`\alpha` stays above 0; and with :math:`\alpha \to 0`, where
  :math:`Q(\alpha, y) \sim \alpha E_1(y)` and :math:`H \sim -\log \alpha + \beta t`. So the
  shape is :math:`(t - c - c \log(t / c))_+` for a :math:`c \ge 0`, or :math:`t + d` for a
  :math:`d \ge 0`.

The last of these has no greater likelihood only where the data do not ask for a hazard that
is level from the start: in the twelve units of the tests (``_LATE_TWELVE``) two Gamma causes
have a deviance of 0.615 with it for one of the causes, and of 1.777 without it. Members of the
family come to it: with a :math:`\beta` of 250 the deviance is 0.640.

**What this says of each model.**

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Model
     - There is a best answer
   * - ``ExponentialFrailty``; ``CompetingRisksFrailty`` with Exponential causes
     - If and only if no direction separates (Theorems 1, 3 and 5: without a
       shape no direction is gathering).
   * - ``CoxFrailty`` with Breslow's ties: gamma, inverse Gaussian, positive
       stable
     - If and only if no direction separates: exactly where the Cox fit without a
       frailty has one.
   * - Inverse Gaussian with Weibull causes
     - If and only if no direction separates.
   * - ``WeibullFrailty`` and Weibull causes, with the gamma, lognormal or
       positive stable
     - If no direction separates and none is gathering. None if one separates,
       or if one is gathering with a rising shape for every cause and there are
       more failures than groups with one. *Open:* the other data with a
       gathering direction.
   * - Weibull or Exponential, one cause, gamma, with
       ``entry_selects="groups"``
     - If no direction escapes, none is gathering, and for a Weibull some failure was
       watched from the start (Theorem 21).
   * - Weibull or Exponential, one cause, with units inspected
     - None if a direction separates (Theorem 16). Enough for one: Theorems 17,
       17a and 18. ``maximum_exists`` says so by 16, 17 and 18.

Without covariates, a Weibull has a gathering direction exactly where all
failures of every group are at the group's last age. (With
:math:`v = (v_a, 1)`, :math:`v \cdot y_f \ge v \cdot y_m` says
:math:`x_f \ge x_m`.) For several Weibull causes it is enough that from each of
them some unit failed before the last age of its group: that unit's atom for the
same cause at the last age has a larger :math:`\log x`, so that cause's shape
cannot rise along a gathering direction, whatever the other causes do.

One best answer, or more
------------------------

**Theorem 7.** *Hold* :math:`\theta`. *For the gamma, the lognormal and the
inverse Gaussian,* :math:`\ell` *is strictly concave in* :math:`\phi`. *So where
no direction separates it has one highest point there, no other peak, and no
other point with a slope of zero.*

*Proof.* Let :math:`v \ne 0`. In group :math:`g` give atom :math:`m` the share
:math:`p_m = e^{y_m \cdot \phi + o_m} / H_g`, and let :math:`\mu_g` and
:math:`\sigma_g^2` be the mean and the variance of :math:`v \cdot y_m` under
these shares. Then :math:`\log H_g` has the first derivative :math:`\mu_g` and
the second :math:`\sigma_g^2` along :math:`v`. With :math:`x = u H_g`, and means
and variances of :math:`x` taken given the data (the weight
:math:`u^D e^{-u H}` times the law),

.. math::

    \frac{\partial \psi}{\partial \log H} = -E[x] , \qquad
    \frac{\partial^2 \psi}{\partial (\log H)^2} = -V , \quad
    V = E[x] - \mathrm{Var}(x) .

So the second derivative of :math:`\ell` along :math:`v` is

.. math::

    - \sum_f \frac{v_{b_{k(f)}}^2}{b_{k(f)}^2}
    - \sum_g \left( E[x_g] \, \sigma_g^2 + V_g \, \mu_g^2 \right) .

:math:`V > 0`: at :math:`\theta = 0`, :math:`V = H`. Otherwise the density of
:math:`w` given the data is proportional to :math:`e^{F(w)}`, with
:math:`-F''(w) = x + \gamma(w)` and :math:`\gamma = \nu e^w`, :math:`\nu` or
:math:`\nu \cosh w` for the three laws, all above 0. The inequality of Brascamp
and Lieb (1976), :math:`\mathrm{Var}(q) \le E[q'^2 / (-F'')]`, with
:math:`q = x`, :math:`q' = x`, gives

.. math::

    \mathrm{Var}(x) \le E\left[ \frac{x^2}{x + \gamma} \right] , \qquad
    V \ge E\left[ \frac{x \gamma}{x + \gamma} \right] > 0 .

So the second derivative is 0 only if every :math:`\sigma_g` and :math:`\mu_g`
is, that is if :math:`v \cdot y_m = 0` for every atom, which spanning vectors do
not allow. :math:`\blacksquare`

For the positive stable the same holds if :math:`\alpha \le 1/2` or no group has
more than one failure and *it is false in general that each group's term is
concave*: for two failures the second derivative of :math:`\psi` in
:math:`\log H` is, with :math:`c = \alpha / (1 - \alpha)` and
:math:`s = H^\alpha`,

.. math::

    \alpha^2 s \left[ \frac{c}{(1 + c s)^2} - 1 \right] ,

above 0 for small :math:`s` if :math:`c > 1`. (For one failure
:math:`\psi = \log \alpha - (1 - \alpha) \log H - H^\alpha`, which is concave.
For :math:`\alpha \le 1/2` and more than two failures it rests on a theorem of
Simon (2011) that the log of such a variable has a log-concave density.) Whether
the likelihood as a whole can then have two peaks at one :math:`\alpha` is *not
known*.

**Theorem 15.** *(Units inspected.)* *Take a Weibull or an Exponential baseline
with one cause, and let units be failures, still running, or inspected: found to
have failed between two ages* :math:`L < R`, :math:`L = 0` *among them. Hold*
:math:`\theta`, *for the gamma, lognormal or inverse Gaussian. Then*
:math:`\ell` *is concave in* :math:`\phi`: *every peak is a highest point, and so
is every point with a slope of zero.*

*Proof.* Given the frailty :math:`u = e^w`, the log of the cumulative hazard of a
unit at the age :math:`x` is :math:`\eta_x = w + a + b \log x + z \cdot \beta`,
linear in :math:`(w, \phi)`. A unit inspected has the likelihood

.. math::

    \exp(-e^{\eta_L}) - \exp(-e^{\eta_R}) = \int_{\eta_L}^{\eta_R} e^{t - e^t} \, dt ,

with :math:`\eta_L = -\infty` where :math:`L = 0`. The integrand is log-concave, and
the :math:`(t, w, \phi)` with :math:`\eta_L < t < \eta_R` are a convex set. So the
integral is log-concave in :math:`(w, \phi)`, by the theorem of Prékopa: a
log-concave function with some of its variables integrated out is log-concave in
the others (Brascamp and Lieb 1976). A failure adds :math:`\log b + \eta_x -
e^{\eta_x}` and a unit still running :math:`-e^{\eta_x}` to the log, both concave.
Given the frailties a group's likelihood is the product, log-concave in
:math:`(w, \phi)`. At :math:`\theta = 0`, where :math:`w = 0`, that is the claim.
Otherwise the density of :math:`w` is log-concave for the three laws (their logs
are :math:`\nu (w - e^w)`, :math:`-\nu w^2 / 2` and :math:`-w / 2 - \nu (\cosh w -
1)` but for constants), and :math:`w` is integrated out: Prékopa's theorem again.
The sum over the groups is concave. :math:`\blacksquare`

That there is only one highest point is not claimed: this is concave, and Theorem 7
is strictly concave.

**Over** :math:`\theta` **too, there can be two peaks.** Twelve units in six pairs
failed at the ages

.. math::

    (12, 10), \; (5, 6), \; (9, 11), \; (2, 4), \; (1, 3), \; (8, 7) ,

with the covariate

.. math::

    (-0.6, -0.5), \; (1.1, 0.9), \; (0.2, 0), \; (0.3, 0.3), \; (0.5, -1.7), \;
    (0.8, 0.8) .

For the Cox fit with a gamma frailty the best log-likelihood at :math:`\theta`,
less that at 0, is

.. list-table::
   :widths: 25 15 15 15 15 15

   * - :math:`\theta`
     - 0
     - 0.05
     - 0.2
     - 1.4413
     - 5
   * -
     - 0
     - -0.0359
     - -0.0908
     - 0.0629
     - -0.6522

Each entry is computed: it is the highest value of a concave function (Theorem
11), and Lemma 3 at the point found leaves less than :math:`10^{-11}` above it. So
the function falls from 0, where there is a peak, and rises to a higher one.

There can be any number of them.

**Theorem 14.** *Take an Exponential baseline, no covariates, and a gamma, lognormal
or inverse Gaussian frailty. For every* :math:`K` *there are* :math:`2 K` *groups for
which the best log-likelihood at* :math:`\theta` *has at least* :math:`K` *peaks in*
:math:`\theta > 0`. *Each is a peak of* :math:`\ell` *over all parameters too.*

*Proof.* A group is its failures :math:`D` and its total time watched :math:`T`.
With :math:`l` the log of the rate, :math:`D (w + l) - T e^{w + l}` is highest at
:math:`w + l = \log(D / T)`. So the group adds, but for a constant, the log of the
mean over :math:`w` of :math:`\exp(-D \, h(w + l - \log(D / T)))`,
:math:`h(y) = e^y - 1 - y`.

*The data.* Let :math:`R` and :math:`B` be numbers to be chosen,
:math:`a_j = R^j` and :math:`t_j^2 = B a_j` for :math:`j = 1, \dots, K`. For a small
:math:`e > 0` take, for each :math:`j`, two groups with :math:`T = 1 / (e a_j)` and
with :math:`D` the whole numbers nearest to :math:`T e^{\pm t_j \sqrt e}`. The
rounding moves :math:`\log(D / T)` by the order of :math:`e`, and
:math:`D / T \to 1` as :math:`e \to 0`.

*The limit.* Put :math:`\theta = e s`, :math:`l = \sqrt e \, m`,
:math:`w = \sqrt e \, x`. As :math:`e \to 0` the law of :math:`x` tends to the normal
with variance :math:`s`: the lognormal's is that, and for the other two
:math:`\nu (w - e^w + 1)` and :math:`-w / 2 - \nu (\cosh w - 1)` tend to
:math:`-x^2 / 2 s`. The exponent of a group tends to
:math:`-(x + m \mp t_j)^2 / 2 a_j`. Both factors are log-concave in :math:`x`, and
log-concave functions that converge at each point to one with a finite integral
above 0 have integrals that converge. So a group adds, but for a constant,

.. math::

    -\tfrac12 \log(a_j + s) - \frac{(m \mp t_j)^2}{2 (a_j + s)}

in the limit, uniformly for :math:`(m, s)` in closed bounded sets with
:math:`s > 0`. The two groups of each :math:`j` mirror each other, so :math:`m = 0` is
best in the limit. Each log-likelihood is concave in :math:`m`, so the best values
converge too, uniformly for :math:`s` in a closed range above 0, to

.. math::

    F(s) = - \sum_{j=1}^{K} \left[ \log(a_j + s) + \frac{t_j^2}{a_j + s} \right] ,
    \qquad
    -s F'(s) = \sum_{j=1}^{K} \left[ \frac{s}{a_j + s} - \frac{s \, t_j^2}
    {(a_j + s)^2} \right] .

*The peaks of* :math:`F`. At :math:`s = a_i` the first terms add up to less than
:math:`K`, and the second term of :math:`j = i` is :math:`B / 4`. Take
:math:`B > 4 K`: there :math:`F' > 0`. At :math:`s = a_i \sqrt R` the first term of
:math:`j = 1` is at least :math:`1/2`, and the second terms add up to at most
:math:`B \sum_j \min(a_j / s, s / a_j) \le 2 B R^{-1/2} / (1 - 1 / R)`. For a large
:math:`R` that is below :math:`1/2`: there :math:`F' < 0`. So between :math:`a_i` and
:math:`a_i \sqrt R`, for each :math:`i`, :math:`F` has a point higher than at both, and
for a small :math:`e` so has the best log-likelihood at :math:`\theta`.

*Peaks of the whole.* At each :math:`\theta` the log-likelihood is strictly concave
in :math:`l` (Theorem 7), with one best :math:`l` that moves continuously with
:math:`\theta`. So a peak of the best values, with its :math:`l`, is one of
:math:`\ell`. :math:`\blacksquare`

For the Weibull and the Cox baselines, and for the positive stable, the most that
there can be is *not known*.

Convergence
-----------

**Theorem 8.** *Hold* :math:`\theta`, *for the gamma, lognormal or inverse
Gaussian. Where no direction separates, a climb as in*
:doc:`/Proofs That a Fit Has a Solution` *converges to the best* :math:`\phi` *from
any start.*

*Proof.* The proof of Theorem 4 of that page uses that the points as good as the
start are a closed and bounded set inside the parameter range, here by Theorem
2, and that one point only has a slope of zero, here by Theorem 7.
:math:`\blacksquare`

*A climb in* :math:`\phi` *and* :math:`\theta` *together need not find the best
answer:* the example above has two peaks, and it can stop at the lower. So the
fits compare what they found with the best fit without a frailty, and the next
section says when what they return is the highest.

The fit in hand: a ceiling over every variance
----------------------------------------------

The best log-likelihood at one variance, as a function of :math:`\nu = 1 /
\theta`, comes in two parts:

.. list-table::
   :header-rows: 1
   :widths: 24 32 44

   * - Law
     - :math:`C(\nu)`
     - :math:`P(\nu)`
   * - Gamma
     - :math:`\sum_g \log \frac{\Gamma(D_g + \nu)}{\Gamma(\nu)}`
     - :math:`\max_\phi \{ \sum_f [\log b + y_f \cdot \phi] -
       \sum_g (D_g + \nu) \log(1 + H_g) \}`
   * - Lognormal, inverse Gaussian
     - :math:`\frac{G}{2} \log \nu`
     - :math:`\max_\phi \{ \sum_f [\log b + y_f \cdot \phi] +
       \sum_g \log \int e^{D_g w - H_g e^w + r(w) - \nu q(w)} dw \}`

with :math:`q = w^2 / 2`, :math:`r = 0` or :math:`q = \cosh w - 1`,
:math:`r = -w / 2`.

**Theorem 9.** *With* :math:`C` *and* :math:`P` *of this table,* :math:`P` *is
convex,* :math:`C` *is concave, and the best log-likelihood at* :math:`\theta =
1 / \nu` *is* :math:`C(\nu) + P(\nu)`, *up to a constant.*

*Proof.* For the gamma, :math:`E[u^D e^{-u H}] = \frac{\Gamma(D + \nu)}
{\Gamma(\nu)} \nu^{-D} (1 + H / \nu)^{-(D + \nu)}`. Put
:math:`H = \nu H'`, which moves the levels by :math:`\log \nu`; the powers of
:math:`\nu` cancel. For the other two the density has the factor
:math:`\sqrt{\nu}`. Now :math:`C`: the second derivative of the first is
:math:`\sum_g [\psi_1(D_g + \nu) - \psi_1(\nu)] \le 0`, as the trigamma function
:math:`\psi_1` falls. And :math:`P`: at fixed :math:`\phi` what is in the braces
is linear in :math:`\nu` for the gamma. For the others the integral is
log-convex in :math:`\nu` by Hölder's inequality, as :math:`\nu` enters by
:math:`e^{-\nu q(w)}`. The largest of convex functions is convex.
:math:`\blacksquare`

For the gamma this used that the levels can be moved, as the baselines of this
page allow. A baseline without a level needs another :math:`P`:

**Theorem 9a.** *(Any baseline, and units inspected.)* *Let* :math:`H_g(\phi)` *be
any cumulative hazards, and* :math:`h_f(\phi)` *the hazards of the failures. The
best log-likelihood at* :math:`\theta = 1 / \nu` *is again* :math:`C(\nu) +
P(\nu)` *up to a constant, with* :math:`P` *convex and* :math:`C` *concave: for the
lognormal and the inverse Gaussian with those of Theorem 9* (:math:`\log h_f` *in
place of* :math:`\log b + y_f \cdot \phi`), *and for the gamma with the same*
:math:`C` *and*

.. math::

    P(\nu) = \max_\phi \Big\{ \sum_f \log h_f + \sum_g \left[ \nu \log \nu -
    (D_g + \nu) \log(\nu + H_g) \right] \Big\} .

*Where units were inspected, let* :math:`L_g(u, \phi)` *be the likelihood of a
group with the frailty* :math:`u`. *Then for the gamma*

.. math::

    C(\nu) = G [\nu \log \nu - \log \Gamma(\nu)] , \qquad
    P(\nu) = \max_\phi \sum_g \log \int L_g(e^w, \phi) \, e^{-\nu (e^w - w)} \,
    dw ,

*and for the other two* :math:`C = \frac{G}{2} \log \nu` *and the same*
:math:`P` *with* :math:`r(w) - \nu q(w)` *of Theorem 9 in place of*
:math:`- \nu (e^w - w)`.

*Proof.* For the lognormal and the inverse Gaussian the proof of Theorem 9 holds
as it stands: :math:`\nu` enters by :math:`e^{-\nu q(w)}`, whatever
:math:`H_g` is. For the gamma :math:`E[u^D e^{-u H}] = \frac{\Gamma(D + \nu)}
{\Gamma(\nu)} \nu^\nu (\nu + H)^{-(D + \nu)}`, which gives the form above. At a
fixed :math:`\phi` the bracket has the second derivative

.. math::

    \frac{1}{\nu} - \frac{2}{\nu + H} + \frac{D + \nu}{(\nu + H)^2}
    = \frac{H^2 + \nu D}{\nu (\nu + H)^2} \ge 0 ,

and the largest of convex functions is convex. Units inspected: the densities of
:math:`w` give the three forms. The integrals are log-convex in :math:`\nu` by
Hölder's inequality, as :math:`\nu` enters by the exponential of a multiple of
itself and :math:`L_g \ge 0`. The second derivative of :math:`\nu \log \nu - \log
\Gamma(\nu)` is :math:`1 / \nu - \psi_1(\nu) < 0`, as :math:`\psi_1(\nu) =
\sum_{k \ge 0} (\nu + k)^{-2} > \int_\nu^\infty x^{-2} dx`.
:math:`\blacksquare`

The Corollary below holds for these too. What is missing for them is a ceiling
:math:`\bar P_i` at one variance, and the two ends.

**Corollary.** *Let* :math:`\nu_1 < \nu_2`, *let* :math:`\bar P_i \ge P(\nu_i)`,
*and let* :math:`\nu_0 > 0`. *At every* :math:`\nu \in [\nu_1, \nu_2]` *and every*
:math:`\phi` *the log-likelihood is at most*

.. math::

    \max_{i = 1, 2} \left[ \bar P_i + C(\nu_0) + C'(\nu_0) (\nu_i - \nu_0)
    \right] .

*Proof.* :math:`P` lies below its chord and so below the line through
:math:`(\nu_i, \bar P_i)`; :math:`C` lies below its tangent at :math:`\nu_0`.
Their sum is linear, and is highest at an end. :math:`\blacksquare`

For the inverse Gaussian the form in the proof of Theorem 5 gives a second pair:
:math:`G \sqrt{\mu}` is concave, and the rest convex, in
:math:`\mu = \nu^2 \ge 0`. The Corollary holds for it word for word, with
:math:`\mu_1 = 0` allowed.

*The numbers* :math:`\bar P_i`. They come from one point near the best
:math:`\phi`, by a ceiling on a concave function.

- *Lognormal and inverse Gaussian*: tangent planes at :math:`d + 1` points whose
  slopes have 0 inside the simplex that they span. This is Theorem 5 of
  :doc:`/Proofs That a Fit Has a Solution`, whose proof is the same for more
  points.
- *Gamma*: the next lemma.

**Lemma 3.** *Let* :math:`f` *be concave,* :math:`\phi_0` *a point, and measure
lengths by* :math:`|v|^2 = -v^{\mathsf T} \nabla^2 f(\phi_0) v`. *Suppose that in
every direction* :math:`v` *of length 1 minus the second derivative of*
:math:`f(\phi_0 + t v)` *is at least* :math:`e^{-R t}` *for all* :math:`t \ge 0`
*up to the edge of the range of* :math:`\phi`. *(It is so where the third
derivative along every line is at most* :math:`R |v|` *times minus the second.)
Let* :math:`\lambda` *be the largest slope of* :math:`f` *at* :math:`\phi_0` *over
directions of length 1. If* :math:`y = \lambda R < 1`, *then everywhere*

.. math::

    f(\phi) \le f(\phi_0) + \frac{y + (1 - y) \log(1 - y)}{R^2} ,

*and at a distance* :math:`t` *from* :math:`\phi_0` *it is at most*
:math:`f(\phi_0) + \lambda t - (e^{-R t} + R t - 1) / R^2`.

*Proof.* Integrate twice for the second claim. (For the remark in brackets: minus
the second derivative is 1 at :math:`t = 0`, and its log falls at a rate of at most
:math:`R`.)
The bound is highest where :math:`e^{-R t} = 1 - y`, which gives the first.
:math:`\blacksquare`

For the braces of the gamma's :math:`P`: along :math:`v`, the second and the
third derivative of :math:`\log(1 + H_g)` are the variance and the third central
moment of :math:`v \cdot y_m` under the shares of the atoms, with an atom of
value 0 for the 1. The third is at most the range of the values times the
variance, and the range is at most
:math:`2 \max_m |v \cdot y_m|`, so minus the second derivative of each such term
falls off no faster than :math:`e^{-R t}`. The second derivative of
:math:`\log b` falls off as :math:`(1 + t v_b / b)^{-2} \ge e^{-2 t |v_b| / b}`. What each term obeys
their sum does. So
:math:`R = 2 \max(\max_m |v \cdot y_m|, |v_b| / b)`, over :math:`|v| = 1`, will
do.

**Theorem 10.** *(The two ends.)*

*(a) A variance without end. For the gamma, the Corollary holds with*
:math:`\nu_1 = 0` *and* :math:`\bar P_1 \ge P(0) = \sup_\phi \{ \sum_f [\log b +
y_f \cdot \phi] - \sum_g D_g \log H_g \}`. *For the lognormal the log-likelihood
is at most*

.. math::

    \frac{G_+}{2} \log \frac{\nu}{2 \pi} + \sum_{D_g \ge 1} \log \Gamma(D_g)
    + P(0) .

*(b) A variance next to 0. Let* :math:`\ell_0(\phi) = \ell(\phi, 0)`,
:math:`\phi_0` *a point,* :math:`B` *a closed bounded convex set around it, and*
:math:`\theta_1 > 0`. *Let* :math:`F \ge \partial \ell / \partial \theta` *on*
:math:`B` *for all* :math:`\theta \in [0, \theta_1]`, *and* :math:`\ell(\phi_0,
\theta) \ge \ell_0(\phi_0) - \theta q` *for those* :math:`\theta`. *If on the edge
of* :math:`B`

.. math::

    \ell_0(\phi) < \ell_0(\phi_0) - \theta_1 \max(F + q, 0) ,

*then for every* :math:`\phi` *and every* :math:`\theta \in [0, \theta_1]`:
:math:`\ell(\phi, \theta) \le \max \ell_0 + \theta_1 \max(F, 0)`.

*Proof.* (a) *Gamma:* the braces at :math:`\nu = 0` are :math:`-\sum_g D_g
\log(1 + H_g)` with the rest; replacing :math:`1 + H_g` by :math:`H_g` raises
them, and letting the levels grow brings the two together, so the suprema agree.
:math:`P` is convex on :math:`[0, \infty)` where that is finite. *Lognormal:*
the proof of Theorem 3, with :math:`M_\theta = \sqrt{\nu / 2 \pi}`.

(b) On the edge :math:`\ell(\phi, \theta) \le \ell_0(\phi) + \theta F <
\ell_0(\phi_0) - \theta q \le \ell(\phi_0, \theta)`. At each :math:`\theta`,
:math:`\ell` is concave in :math:`\phi` (Theorem 7) and higher at
:math:`\phi_0`, inside, than anywhere on the edge. So its best point is inside
:math:`B`, where :math:`\ell(\phi, \theta) \le \ell_0(\phi) + \theta F`.
:math:`\blacksquare`

If :math:`F \le 0` there, *no frailty is better than any variance up to*
:math:`\theta_1`. The set :math:`B` is a ball in the length of Lemma 3, whose
second claim bounds :math:`\ell_0` on its edge. (For the gamma the code finds the
set in another way: it holds every :math:`\phi` that is as good as the fit at
some :math:`\theta \le \theta_1`, by the same lemma for
:math:`\ell_0`'s and a second majorant,
:math:`\log \prod_{k < D} (1 + k \theta_1) - \log(1 + \theta_1 H) / \theta_1` in
place of :math:`\psi_\theta`. That is one, as
:math:`\log(1 + \theta H) / \theta` falls with :math:`\theta`. The conclusion is
the same.) The bounds :math:`F` add up over the groups:

- *Gamma.* The slope of :math:`\psi` in :math:`\theta` is

  .. math::

      \sum_{k < D} \frac{k}{1 + k \theta} - \frac{D H}{1 + \theta H}
      + \int_0^H \frac{h \, dh}{(1 + \theta h)^2}
      \le \frac{D (D - 1)}{2} - \frac{D H}{1 + \theta_1 H} + \frac{H^2}{2} .

- *Inverse Gaussian.* With :math:`\rho = \sqrt{1 + 2 \theta H}`,

  .. math::

      \psi = -\frac{2 H}{1 + \rho} - D \log \rho + \log Q\left(
      \frac{\theta}{2 \rho} \right) , \qquad
      Q(s) = \sum_{k < D} C_k s^k , \quad
      C_k = \frac{(D - 1 + k)!}{k! \, (D - 1 - k)!} .

  (For :math:`D = 0` the sum is empty, and :math:`Q` is 1.) The first term has the
  slope :math:`2 H^2 / (\rho (1 + \rho)^2) \le H^2 / 2`,
  the second :math:`-D H / (1 + 2 \theta H)`. As :math:`(k + 1) C_{k+1} = C_k
  (D (D - 1) - k (k + 1))`, the log of :math:`Q` rises by at most
  :math:`D (D - 1)` for each unit of :math:`s`, and :math:`s` by at most
  :math:`1/2` for each of :math:`\theta`. So the bound is that of the gamma with
  :math:`2 \theta_1` in the middle term.
- *Lognormal.* The normal density obeys :math:`\partial p / \partial \theta =
  \frac12 \partial^2 p / \partial w^2`. Two integrations by parts give the slope
  :math:`\frac12 E[(D - x)^2 - x]`, given the data, with :math:`x = H e^w`, or

  .. math::

      \tfrac12 \left( D^2 - (2 D + 1) H E[e^w] + H^2 E[e^{2 w}] \right) .

  Given the data the density of :math:`w` is that of a normal of mean
  :math:`D \theta` and variance :math:`\theta`, times the falling function
  :math:`e^{-H e^w}`, which lowers the mean of a rising function. So
  :math:`E[e^w] \le e^{\theta (D + 1/2)}` and
  :math:`E[e^{2 w}] \le e^{2 \theta (D + 1)}`. By parts once,
  :math:`E[w] = \theta E[D - x] \ge \theta (D - H e^{\theta (D + 1/2)})`, and
  :math:`E[e^w] \ge e^{E[w]}`.

The numbers :math:`q`: for the gamma and the inverse Gaussian
:math:`\sum_g D_g H_g(\phi_0)`, as only the middle terms of the slope are below
0. For the lognormal Jensen's inequality gives :math:`\psi \ge E[D w - H e^w] =
-H e^{\theta / 2}`, so :math:`q = \sum_g H_g(\phi_0) (e^{\theta_1 / 2} - 1) /
\theta_1`.

**Why the regions cover everything.** :math:`\theta \in [0, \theta_1]` is (b).
:math:`\nu \in (0, 1 / \theta_1]` is cut at finitely many points, and the
Corollary covers each piece; the first piece begins at 0, or for the lognormal
at the :math:`\nu` below which (a) is no higher than the fit. In each piece the
bound holds for every :math:`\phi`. ``maximum_gap`` is the highest of all these
bounds less the log-likelihood of the fit, and the fit is ``"verified"`` where it
is at most :math:`10^{-6}`. The lognormal fit works out its log-likelihood by 30
Gauss-Hermite nodes, which are far off at a large variance, and the ceilings by the
rule of Lemma 4. What the two differ by at the fit is added to ``maximum_gap``: a
fit whose own numbers are off is not ``"verified"``.

**The lognormal's integral** is the trapezoid rule with a step :math:`h`, for
:math:`f(w) = \exp(D w - H e^w - \nu w^2 / 2)`.

**Lemma 4.** *Let* :math:`\omega = H e^{w_0}` *at the highest point* :math:`w_0`
*of* :math:`f`, :math:`K = \nu + \omega` *and* :math:`h \le \min(0.33 / \sqrt K,
0.12)`. *The rule over the whole line is off by less than* :math:`10^{-18}` *of
the integral. So is the rule for* :math:`D + 1` *and* :math:`D + 2` *in place of*
:math:`D` *with the same* :math:`h`.

*Proof.* :math:`f` is analytic. For any :math:`d > 0` for which the integrals of
:math:`|f|` along :math:`\mathrm{Im} \, w = \pm d` are at most :math:`M`, the
error is at most :math:`2 M / (e^{2 \pi d / h} - 1)` (Trefethen and Weideman
2014, theorem 5.1). Let :math:`0 < d \le 1`. Then
:math:`|f(w \pm i d)| = e^{\nu d^2 / 2} \exp(D w - H \cos(d) e^w - \nu w^2 / 2)`.
The integral :math:`I(H)` of :math:`f` has
:math:`-\partial \log I / \partial \log H = E[x]`, which rises with :math:`H`
(:math:`V > 0`, Theorem 7). So with :math:`m = E[x]` at :math:`H`

.. math::

    \frac{M}{I} \le \exp\left( \frac{\nu d^2}{2} + m \log \frac{1}{\cos d}
    \right) \le \exp\left( 0.62 \, d^2 (\nu + m) \right) .

Next, :math:`m \le \omega + \sqrt \nu`. For :math:`D - \omega = \nu w_0` and
:math:`D - m = \nu E[w]`, so :math:`m - \omega = \nu (w_0 - E[w])`; and with
:math:`g = -\log f`, by parts, :math:`1 = E[(w - w_0) g'(w)] \ge \nu E[(w -
w_0)^2]`, so :math:`|E[w] - w_0| \le \nu^{-1/2}`. Hence
:math:`\nu + m \le K + \sqrt K`.

If :math:`\sqrt K \ge 6` take :math:`d = 6 / \sqrt K`: :math:`2 \pi d / h \ge
114`, and the exponent above is at most :math:`0.62 \cdot 36 \cdot 7 / 6 < 27`.
If :math:`\sqrt K < 6` take :math:`d = 1`: :math:`2 \pi / h \ge
\max(19 \sqrt K, 52.3)`, and less :math:`0.62 (K + \sqrt K)` that is at least 45
throughout. So the error is below :math:`3 e^{-45} I`.

For :math:`D' = D + j`, :math:`j \le 2`: from :math:`D - \omega = \nu w_0` the
highest point moves up and :math:`\omega' \le \omega + j`, so
:math:`K' \le K + 2`. The same sums then leave at least 43, and
:math:`3 e^{-43} < 10^{-18}`. :math:`\blacksquare`

The rule is cut off at both ends. With :math:`t` the distance from :math:`w_0`,
:math:`\log f` has fallen by :math:`\omega (e^t - 1 - t) + \nu t^2 / 2`. The left
end is at :math:`t = -9.5 / \sqrt \nu`, a fall of at least 45. The right end is
where the fall is at least :math:`45 + 2 t`: at the :math:`t` with
:math:`K t^2 / 2 = 45 + 2 t`, or at :math:`3 + \log(1 + 100 / \omega)` if that is
sooner. There :math:`\omega e^t = e^3 (\omega + 100)` is above 2000, and
:math:`\omega (e^t - 1 - t) \ge 1900`. What is cut off is at most

.. math::

    e^{-45} \max(1, \sqrt K) \left( \frac{0.22}{\sqrt \nu} + \frac{T}{21}
    \right)

of the integral, :math:`T` the right end, for :math:`D`, :math:`D + 1` and
:math:`D + 2` alike. For let :math:`f` be 1 at its peak, and
:math:`j = 0, 1, 2` the power of :math:`e^t` that multiplies it. For
:math:`0 \le t \le 1` the fall is at most :math:`0.72 K t^2`, so the integral is
at least :math:`0.48 \min(1, 1 / \sqrt K)`. On the left :math:`e^{j t} \le 1`, and
what is cut off is at most :math:`e^{-45} / (9.5 \sqrt \nu)`. On the right the fall
less :math:`2 t` is convex, 0 at :math:`t = 0` and at least 45 at :math:`T`: past
:math:`T` it grows by at least :math:`45 / T` for each unit, and what is cut off is
at most :math:`e^{-45} T / 45`. (The second of the right ends is long
enough for :math:`\omega \ge 10^{-300}`, or for :math:`\nu \ge 0.01`; elsewhere the
code gives no number, and nothing is proven.) The rule
is a sum: past an end, where what is summed falls, it is at most the integral
there and one step :math:`h \le 0.12` times the value at the end, at most
:math:`e^{-45}`. Both ends together add at most :math:`0.5 \, e^{-45} \max(1, \sqrt
K)` of the integral to the bound above. The factor grows
without end as :math:`\nu \to 0`, where Theorem 10 (a) takes over from the rule.

**Units inspected: next to a variance of 0, and the integral.** What follows is
for a Weibull or an Exponential baseline with one cause, some of the units inspected
(Theorems 15 to 18). ``maximum_check()`` rests on it for the gamma and the lognormal.
Let
:math:`\mathcal{L}(u)` be a group's likelihood given its frailty at some
:math:`\phi`, a product with a factor :math:`u H_f e^{-u H_f}` for each failure (times
:math:`b / x_f`, left out), :math:`e^{-u H}` for each running unit and
:math:`e^{-u H_L} - e^{-u H_R}` for each unit inspected.

**Theorem 19.** *(Next to a variance of 0, units inspected.)* *For the gamma and the
inverse Gaussian let* :math:`M` *be at least* :math:`|\mathcal{L}^{(4)}|` *on*
:math:`u \ge 0`. *Then*

.. math::

    E[\mathcal{L}(u)] \le \mathcal{L}(1) + \frac{\theta}{2} \mathcal{L}''(1) +
    \frac{\mu_3}{6} \mathcal{L}^{(3)}(1) + \frac{\mu_4}{24} M ,

*with* :math:`\mu_3 = 2 \theta^2`, :math:`\mu_4 = 3 \theta^2 + 6 \theta^3` *for the
gamma and* :math:`\mu_3 = 3 \theta^2`, :math:`\mu_4 = 3 \theta^2 + 15 \theta^3` *for
the inverse Gaussian. For the lognormal let the derivatives be those of* :math:`w
\mapsto \mathcal{L}(e^w)`, *at 0, and* :math:`M` *at least the size of its fourth:
then the same holds with* :math:`\mu_3 = 0`, :math:`\mu_4 = 3 \theta^2`. *With*
:math:`-M` *in place of* :math:`M` *the right side is a lower bound.*

*Proof.* Taylor's formula at 1 (at 0 for :math:`w`) with the remainder of the fourth
order, and the central moments of the laws: the mean is 1 (0) and the variance
:math:`\theta`. :math:`\blacksquare`

*The numbers* :math:`M`. The derivatives of a product are sums over its factors by
Leibniz's rule, so :math:`M` is 24 times the coefficient of :math:`t^4` in the product
of :math:`\sum_j c_j t^j / j!`, :math:`c_j` at least the size of the factor's derivative
of order :math:`j`. In :math:`u`: :math:`c_j = H^j` for a running unit,
:math:`H_f^j (e^{-1} + j)` for a failure, and :math:`H_R^j` for a unit inspected, whose
derivative lies between :math:`-H_R^j` and :math:`H_L^j`, but for the sign. In
:math:`w` a derivative turns :math:`z^k e^{-z}`, :math:`z = u H`, into :math:`(k z^k -
z^{k+1}) e^{-z}`, and :math:`z^k e^{-z} \le (k / e)^k`: numbers that do not depend on
:math:`\phi`, twice those of a running unit for a unit inspected with :math:`j \ge 1`,
and 1 for :math:`j = 0`.

These :math:`M` take the worst of every frailty at once, and leave only a very
small range of :math:`\theta`. Near 1 much less will do:

**Theorem 19a.** *(The same, with the fourth derivative near 1 only.)* *Let* :math:`t`
*be* :math:`u - 1` *for the gamma and* :math:`w` *for the lognormal,*
:math:`\mathcal{L}` *a function of it, and* :math:`0 < r < 1`. *Let* :math:`M_r` *be at
least* :math:`|\mathcal{L}^{(4)}|` *for* :math:`|t| \le r`, :math:`\mathcal{L} \le e^{-D}`
*everywhere* (:math:`D` *the failures of the group*), :math:`\mu_8 = \theta^4 (105 +
2380 \, \theta + 7308 \, \theta^2 + 5040 \, \theta^3)` *for the gamma and* :math:`105
\, \theta^4` *for the lognormal, and* :math:`P = 2 e^{-r^2 / (2 \theta (1 + r))}`
*for the gamma and* :math:`2 e^{-r^2 / 2 \theta}` *for the lognormal. Then*
:math:`E[\mathcal{L}]` *differs from*

.. math::

    \mathcal{L}(0) + \frac{\theta}{2} \mathcal{L}''(0) + \frac{\mu_3}{6}
    \mathcal{L}^{(3)}(0)

*(the derivatives in* :math:`t`) *by at most*

.. math::

    \frac{\mu_4}{24} M_r + P e^{-D} + \sqrt{\mu_8 P} \left( \frac{\mathcal{L}(0)}{r^4}
    + \frac{|\mathcal{L}'(0)|}{r^3} + \frac{|\mathcal{L}''(0)|}{2 r^2} +
    \frac{|\mathcal{L}^{(3)}(0)|}{6 r} \right) .

*Proof.* Let :math:`T(t)` be Taylor's polynomial of the third order. Where
:math:`|t| \le r`, :math:`|\mathcal{L} - T| \le M_r t^4 / 24`. Where :math:`|t| > r`,
:math:`0 \le \mathcal{L} \le e^{-D}`, as :math:`z e^{-z} \le e^{-1}` for a failure and
the other factors are at most 1; and :math:`|t|^j \le t^4 / r^{4 - j}` for
:math:`j \le 3`, with :math:`E[t^4 ; |t| > r] \le \sqrt{\mu_8 \, \Pr(|t| > r)}`.
So it remains that :math:`\Pr(|t| > r) \le P` and that :math:`\mu_8` is the eighth
central moment. The first: Chernoff's bound for the gamma is :math:`e^{-\nu (r -
\log(1 + r))}` above and :math:`e^{-\nu (-r - \log(1 - r))}` below, with :math:`r -
\log(1 + r) \ge r^2 / 2 (1 + r)` and :math:`-r - \log(1 - r) \ge r^2 / 2`; for the
normal it is :math:`e^{-r^2 / 2 \theta}` on each side. The second: the cumulants of the
gamma are :math:`\kappa_k = (k - 1)! \, \theta^{k - 1}`, and

.. math::

    \mu_8 = 105 \kappa_2^4 + 210 \kappa_4 \kappa_2^2 + 280 \kappa_3^2 \kappa_2 +
    56 \kappa_5 \kappa_3 + 28 \kappa_6 \kappa_2 + 35 \kappa_4^2 + \kappa_8 .
    \quad \blacksquare

*The numbers* :math:`M_r`. With :math:`\ell_k` at least the size of the derivative
of order :math:`k` of :math:`\log \mathcal{L}` for :math:`|t| \le r`,

.. math::

    M_r = \mathcal{L}(0) \, e^{r \ell_1} \left( \ell_1^4 + 6 \ell_1^2 \ell_2 + 3
    \ell_2^2 + 4 \ell_1 \ell_3 + \ell_4 \right) .

They add up over the rows. In :math:`u` a failure has :math:`1 / u - H`, :math:`-u^{-2}`,
:math:`2 u^{-3}`, :math:`-6 u^{-4}`, and a running unit :math:`-H` and three times 0. A
unit inspected has the same numbers as a failure but for :math:`H`, and adds
:math:`-\kappa_1, \kappa_2, -\kappa_3, \kappa_4`: the cumulants of a variable
:math:`\tau` between :math:`A = H_L` and :math:`B = H_R` with a density in proportion to
:math:`e^{-u \tau}`, as :math:`e^{-u A} - e^{-u B} = u \int_A^B e^{-u \tau} d \tau`. With
:math:`\Delta = B - A`: :math:`A \le \kappa_1 \le \min(B, A + 1 / u)`,
:math:`\kappa_2 \le \min(u^{-2}, \Delta^2 / 4)`, and with :math:`Y = \tau - A`, whose
moments are at most those of an exponential variable, :math:`|\kappa_3| \le
E|\tau - E \tau|^3 \le \min(\Delta \kappa_2, 4 E[Y^3] + 4 E[Y]^3) \le \min(\Delta
\kappa_2, 28 u^{-3})`, and :math:`|\kappa_4| \le E(\tau - E \tau)^4 + 3 \kappa_2^2`, the
first at most :math:`\min(\Delta^2 \kappa_2, 3 E[Y^4]) \le \min(\Delta^2 \kappa_2, 72
u^{-4})`. (:math:`E(Y - \mu)^4 \le E Y^4 - 4 \mu E Y^3 + 6 \mu^2 E Y^2`, and
:math:`E Y^3 \ge \mu E Y^2`, so it is at most :math:`E Y^4 + 2 \mu^2 E Y^2 \le 3 E
Y^4`.) In :math:`w`, with :math:`k_j = u^j \kappa_j`, the four are :math:`1 - k_1`,
:math:`-k_1 + k_2`, :math:`-k_1 + 3 k_2 - k_3` and :math:`-k_1 + 7 k_2 - 6 k_3 + k_4`; a
failure has :math:`1 - u H` and three times :math:`-u H`, a running unit
:math:`-u H` four times.

*The slope at 0.* Given :math:`u = 1`, let :math:`\tau_i` be an exponential variable of
mean 1 known to lie between the :math:`H_L` and the :math:`H_R` of the unit
:math:`i` inspected. As :math:`e^{-u A} - e^{-u B} = u \int_A^B e^{-u t} dt`, the log of
that factor has the first derivative :math:`-E[\tau_i] + 1` and the second
:math:`\mathrm{Var}(\tau_i) - 1` at :math:`u = 1`. With :math:`m` the failures and the
units inspected of the group, and :math:`X` the sum of the :math:`H` of its failures
and running units,

.. math::

    \frac{\mathcal{L}''(1)}{\mathcal{L}(1)} = \Big( m - X - \sum_i E[\tau_i] \Big)^2
    - m + \sum_i \mathrm{Var}(\tau_i) ,

and for the lognormal :math:`m - X - \sum_i E[\tau_i]` is added. Without a unit
inspected these are the slopes of Theorem 10 (b).

*How it is used.* Let :math:`B` be a simplex about a point :math:`\phi_0`, on which
the shape stays above 0. (Next to a shape of 0 a unit inspected has
:math:`\mathcal{L}(1) \to 0`, and there is no bound.) Theorem 19 or 19a says that
:math:`E[\mathcal{L}] \le \mathcal{L}(1) (1 + \theta x_g(\phi, \theta))` and
:math:`\ge \mathcal{L}(1) (1 + \theta y_g(\phi, \theta))`. Let :math:`F` be at least
:math:`\sum_g x_g` on :math:`B` for all :math:`\theta \le \theta_1`, and
:math:`y_g \le y_g(\phi_0, \theta)` for those :math:`\theta`, with :math:`1 + \theta_1
y_g > 0`. As :math:`\log(1 + t) \le t`,

.. math::

    \ell(\phi, \theta) \le \ell_0(\phi) + \theta F \quad (\phi \in B) , \qquad
    \ell(\phi_0, \theta) \ge \ell_0(\phi_0) - \theta q , \quad
    q = \sum_g \max\left( 0, - \frac{\log(1 + \theta_1 y_g)}{\theta_1} \right) ,

the second as :math:`-\log(1 + \theta y) / \theta` rises with :math:`\theta` where
:math:`y < 0`.

*The numbers at* :math:`\theta_1` *serve for every smaller variance.* Hold
:math:`r` in Theorem 19a at the value taken for :math:`\theta_1`. What
:math:`x_g` adds to :math:`\frac12 \mathcal{L}''(0) / \mathcal{L}(0)` is then made of
:math:`\mu_3 / \theta`, :math:`\mu_4 / \theta`, :math:`P / \theta` and
:math:`\sqrt{\mu_8 P} / \theta`, times numbers that do not depend on
:math:`\theta`. The first two rise with it. With :math:`P = 2 e^{-c / \theta}`,
:math:`c = r^2 / 2 (1 + r)` for the gamma and :math:`r^2 / 2` for the lognormal, the
last two rise as long as :math:`\theta \le c`: the slope of :math:`-c / \theta -
\log \theta` is :math:`(c / \theta - 1) / \theta`, and :math:`\mu_8` has a power of 4
to spare. The code takes :math:`\theta_1 \le 0.1` and :math:`r = \min(0.9, \sqrt{120
\, \theta_1})`, so :math:`c \ge \min(0.21, 31 \, \theta_1) > \theta_1`. So
:math:`x_g(\phi, \theta) \le x_g(\phi, \theta_1)`, and in the same way
:math:`y_g(\phi, \theta) \ge y_g(\phi, \theta_1)`.

The proof of Theorem 10 (b) needs no more than these two and the
concavity in :math:`\phi`, which is Theorem 15. For :math:`B` take :math:`d + 1`
tangent planes of :math:`\ell_0` whose slopes have 0 inside their simplex, a number
:math:`\delta > 0`, and the points where all the planes are at least
:math:`\ell_0(\phi_0) - \delta`: a simplex, whose corners are known. On its edge
:math:`\ell_0 \le \ell_0(\phi_0) - \delta`. So if the :math:`F` and :math:`q` that are
worked out on it give :math:`\theta_1 \max(F + q, 0) < \delta`, the condition of
Theorem 10 (b) holds, and :math:`\ell \le \max \ell_0 + \theta_1 \max(F, 0)` for
all :math:`\phi` and all :math:`\theta \le \theta_1`.

*The bounds on* :math:`B`. An :math:`H` is an exponential of a linear function and
:math:`\mathcal{L}(1)` is log-concave in :math:`\phi`, so the first is highest and
lowest, and the second lowest, at a corner. :math:`E[\tau_i]` rises with both ends,
and :math:`\mathrm{Var}(\tau_i) = 1 - \Delta^2 e^{-\Delta} / (1 - e^{-\Delta})^2` with
:math:`\Delta = H_R - H_L`. The third derivative over :math:`\mathcal{L}` is
:math:`s_1^3 + 3 s_1 s_2 + s_3`, with :math:`s_k` the derivatives of :math:`\log
\mathcal{L}`: :math:`s_1` is the bracket above, :math:`-m \le s_2 \le 0`, and
:math:`|s_3| \le 2 m + \sum_i \Delta_i`, as the third cumulant of a variable in a range
of :math:`\Delta` with a variance of at most 1 is at most :math:`\Delta`.

**Lemma 5.** *(The integral, units inspected.)* *Let* :math:`f(w) = \mathcal{L}(e^w)
e^{\nu (w - e^w)}` *for the gamma, or* :math:`\mathcal{L}(e^w) e^{-\nu w^2 / 2}` *for the
lognormal, let* :math:`w_0` *be its highest point, and put*

.. math::

    K = m + \nu \quad \text{(gamma)}, \qquad K = m + \nu + \nu \max(-w_0, 0) +
    \sqrt \nu \quad \text{(lognormal)}, \qquad h \le \min(0.33 / \sqrt K, 0.12) .

*The trapezoid rule with the step* :math:`h` *over the whole line is off by less than*
:math:`3 e^{-45}` *of the integral. Cut off on each side where* :math:`f` *has fallen
to* :math:`e^{-45}` *of its highest value or less, at the distance* :math:`T`, *it
loses at most* :math:`1.01 \, e^{-45} (1 + 45 h / T)` *of the integral on each.*

*Proof.* Let :math:`0 < d \le 1`, :math:`z = e^{w \pm i d}`, :math:`u = |z|` and
:math:`\delta = -\log \cos d`. For a unit inspected

.. math::

    \left| e^{-z A} - e^{-z B} \right| = \Big| z \int_A^B e^{-z t} dt \Big|
    \le u \int_A^B e^{-u t \cos d} dt = \frac{e^{-u A \cos d} - e^{-u B \cos d}}
    {\cos d} ,

and for a failure :math:`|z e^{-z H}| = (\cos d)^{-1} (u \cos d) e^{-u H \cos d}`. So
:math:`|\mathcal{L}(z)| \le (\cos d)^{-m} \mathcal{L}(e^{w - \delta})`. Put
:math:`w = x + \delta` in the integral of :math:`|f(w \pm i d)|`.

- *Gamma.* The size of :math:`e^{\nu (w \pm i d - z)}` is :math:`e^{\nu (w - e^w \cos
  d)} = e^{\nu \delta} e^{\nu (x - e^x)}`. So the integral is at most :math:`(\cos
  d)^{-(m + \nu)}` times :math:`I`, that of :math:`f`.
- *Lognormal.* The size of the density is :math:`e^{\nu d^2 / 2 - \nu (x +
  \delta)^2 / 2}`, so the integral is at most :math:`(\cos d)^{-m} e^{\nu d^2 / 2 - \nu
  \delta^2 / 2} E[e^{-\nu \delta x}] \, I`, the mean under :math:`f / I`. As
  :math:`-(\log f)'' \ge \nu`, the variance of :math:`x` is at most :math:`1 / \nu`
  under that law and under it times any :math:`e^{s x}` (Brascamp and Lieb), so
  :math:`E[e^{-\nu \delta (x - E x)}] \le e^{\nu \delta^2 / 2}`. And
  :math:`E[x] \ge w_0 - \nu^{-1/2}`, as in the proof of Lemma 4. What is left is at
  most :math:`(\cos d)^{-m} \exp(\nu d^2 / 2 + \nu \delta (\max(-w_0, 0) +
  \nu^{-1/2}))`.

As :math:`\delta \le 0.62 \, d^2`, both are at most :math:`\exp(0.62 \, d^2 K)`.
The error is at most :math:`2 / (e^{2 \pi d / h} - 1)` times this and :math:`I`
(Trefethen and Weideman). If :math:`\sqrt K \ge 6` take :math:`d = 6 / \sqrt K`: the
exponents leave :math:`114 - 0.62 \cdot 36 > 45`. If not, :math:`d = 1`:
:math:`\max(19 \sqrt K, 52.3) - 0.62 K \ge 45` for :math:`\sqrt K \le 6`.

*The ends.* :math:`\log f` is concave (proof of Theorem 15). Let it have fallen by
:math:`\Delta \ge 45` at the distance :math:`T`. Up to there :math:`f` is at least
:math:`f(w_0) e^{-\Delta t / T}`, so :math:`I \ge f(w_0) (1 - e^{-\Delta}) T /
\Delta`. Past it :math:`f` is at most :math:`f(w_0) e^{-\Delta t / T}`, whose integral
is :math:`f(w_0) e^{-\Delta} T / \Delta`; the sum has at most one step times
:math:`f(w_0) e^{-\Delta}` more. Divide, and note that :math:`\Delta e^{-\Delta}` falls.
:math:`\blacksquare`

The slopes in :math:`\phi` are integrals of the same kind: a factor
:math:`e^{-u A} - e^{-u B}` becomes :math:`u A e^{-u A}` or :math:`u B e^{-u B}`, a
running unit's :math:`e^{-u H}` becomes :math:`u H e^{-u H}`, and a failure's a power of
:math:`u` more. Each is log-concave and adds at most 1 to :math:`m`. Its highest point
is its own. Of what multiplies :math:`f`, only :math:`x / (e^x - 1)`,
:math:`x = u (B - A)`, falls with :math:`w`, at a rate of at most :math:`x`; as
:math:`(\log f)'' \le -\nu` for the lognormal, that moves the highest point down by at
most :math:`x_0 / \nu`, :math:`x_0` its value at :math:`w_0`. So :math:`m + 1 + \max
x_0` in place of :math:`m` in :math:`K` will do for all of them. *The ends.* On the left
:math:`x / (e^x - 1)` grows by at most :math:`(e^{x_0} - 1) / x_0 \le e^{x_0}`, and
the others fall; on the right a factor :math:`u H` or :math:`x / (1 - e^{-x})` grows
by at most :math:`e^t` at the distance :math:`t`. So where :math:`f` has fallen by
:math:`50 + x_0` on the left and :math:`50 + t` on the right, each of these has fallen
by 50 from its value at :math:`w_0`, and so from its own highest. The errors are a
share of each part, not of their sum.

The inverse
Gaussian's integral with units inspected is *not covered* by this lemma.

**The Cox fit with a gamma frailty.** It has as many parameters as failure times,
and with Efron's ties it is not a likelihood of the form above. ``CoxFrailty``
maximises the *integrated* likelihood of Therneau, Grambsch and Pankratz (2003),
which with Breslow's ties is the likelihood above with the best jumps put in. Let
:math:`PL(\beta, \omega)` be the log partial likelihood with the linear
predictor :math:`z \cdot \beta + \omega_g`.

*With Breslow's ties the two are the same* but for a constant, for the gamma. The
function :math:`(D + \nu) \omega - (\nu + H) e^\omega` is highest at
:math:`e^\omega = (D + \nu) / (\nu + H)`, so

.. math::

    -(D + \nu) \log(\nu + H) = \max_\omega \left[ (D + \nu) \omega - (\nu + H)
    e^\omega \right] + D + \nu - (D + \nu) \log(D + \nu) .

Put this in the log-likelihood for every group. At given :math:`\beta` and
:math:`\omega` the best jumps are the failures at each time, :math:`d_k`, over the
sum of :math:`e^{z \cdot \beta + \omega_g}` over those at risk. With them the failures'
hazards less the cumulative ones are :math:`PL(\beta, \omega) - N + \sum_k d_k
\log d_k`, and what is left is the :math:`C` and the penalty of the next theorem.

**Theorem 11.** *The criterion at* :math:`\theta = 1 / \nu` *is*
:math:`C(\nu) + P(\nu)` *with*

.. math::

    P(\nu) = \max_{\beta, \omega} \Big[ PL(\beta, \omega) - \nu \sum_g
    (e^{\omega_g} - 1 - \omega_g) \Big] , \qquad C = \sum_g c_{D_g} ,

.. math::

    c_D(\nu) = \log \frac{\Gamma(D + \nu)}{\Gamma(\nu)} + \nu \log \nu
    - (D + \nu) \log(D + \nu) + D .

*What is in the brackets is concave in* :math:`(\beta, \omega)`. :math:`P` *is
convex and falls,* :math:`P \le 0`, :math:`C` *is concave and rises to 0. If no
combination of the covariates separates, there is a best point, at a*
:math:`\theta` *that is 0 or finite; if one does, there is none.*

*Proof.* :math:`PL` is a sum of linear functions less logs of sums of
exponentials of linear functions with weights that are not negative (Efron's
too), so it is concave; the penalty is convex. A term of :math:`PL` is the log of
a share of a risk set, or with ties at most that, so :math:`PL \le 0`. The
brackets are linear in :math:`\nu` with a slope that is not above 0, so
:math:`P` is convex and falls. The second derivative of :math:`c_D` is
:math:`[\psi_1(D + \nu) - 1 / (D + \nu)] - [\psi_1(\nu) - 1 / \nu]`. As
:math:`\psi_1(\nu) - 1 / \nu = \int_0^\infty e^{-\nu t} (\frac{t}{1 - e^{-t}} - 1)
dt` falls with :math:`\nu`, it is not above 0. By Stirling's formula
:math:`c_D \to 0` as :math:`\nu \to \infty`, and a concave function with a limit
there rises.

*That the two forms agree.* At the best :math:`\omega` the slopes in the
:math:`\omega_g` are 0. Added up, those of :math:`PL` are 0, as it does not
change where all :math:`\omega_g` move alike. So :math:`\nu \sum_g (1 -
e^{\omega_g}) = 0`: the :math:`e^{\omega_g}` add up to :math:`G`, and
:math:`-\sum_g (e^{\omega_g} - 1 - \omega_g) = \sum_g \omega_g`, the form in the
fit's own documentation.

*Existence.* Take a sequence along which the criterion stays above some
:math:`-M`. As :math:`\nu \to 0`, :math:`c_D(\nu) \to -\infty` for
:math:`D \ge 1` (:math:`\Gamma(\nu) \to \infty`) while the rest is at most 0; so
:math:`\nu` stays away from 0. Then the penalty keeps :math:`\omega` bounded, and
where :math:`\nu \to \infty` it takes it to 0. If :math:`|\beta_n| \to \infty`,
let :math:`\beta_n / |\beta_n| \to v` on a part. Every term of :math:`PL` is
bounded above, so each is bounded below, and so is
:math:`(z_f - z_j) \cdot \beta_n` for every failure :math:`f` and every unit
:math:`j` at risk with it (Efron's weights of tied failures are above 0). So
:math:`(z_f - z_j) \cdot v \ge 0`; tied failures have this both ways and are
level. If all are 0, :math:`v` changes nothing (an aliased direction, left out);
otherwise :math:`v` separates. So the sequence is bounded in :math:`\beta`,
:math:`\omega` and :math:`1 / \nu`, on which the criterion is continuous, and
there is a best point. If some :math:`v` separates, :math:`PL` rises along it at
every :math:`\omega` and :math:`\nu`. :math:`\blacksquare`

The Corollary to Theorem 9 therefore holds with this :math:`C` and :math:`P`.
Lemma 3 gives the :math:`\bar P_i`: the third derivatives are as for the gamma
above, and that of the penalty is :math:`v_g` times its second. The second
derivative need not be inverted: with :math:`\mathcal{C}` its block of the
:math:`\omega`, which is at least :math:`\nu \, \mathrm{diag}(e^\omega)`,
:math:`\mathcal{B}` the cross block, :math:`\mathcal{S}` what is left of the
block of :math:`\beta` after :math:`\omega`, a row :math:`y = (z, e_g)` has

.. math::

    y^{\mathsf T} \begin{pmatrix} \mathcal{A} & \mathcal{B}^{\mathsf T} \\
    \mathcal{B} & \mathcal{C} \end{pmatrix}^{-1} y
    = (\mathcal{C}^{-1})_{gg} + s^{\mathsf T} \mathcal{S}^{-1} s
    \le \frac{1}{\nu e^{\omega_g}} + s^{\mathsf T} \mathcal{S}^{-1} s , \qquad
    s = z - \mathcal{B}^{\mathsf T} \mathcal{C}^{-1} e_g .

**Theorem 12.** *(Cox gamma, next to a variance of 0.)* *Let* :math:`\hat\beta` *be
the best without a frailty, and* :math:`r_g` *the slope of* :math:`PL` *in*
:math:`\omega_g` *at* :math:`(\hat\beta, 0)`: *the failures of the group less
those expected. For* :math:`\nu > \max_g (-r_g)`

.. math::

    P(\nu) \le PL(\hat\beta, 0) + \sum_g \left[ (\nu + r_g) \log\left( 1 +
    \frac{r_g}{\nu} \right) - r_g \right] ,

*and the right side is convex in* :math:`\nu`.

*Proof.* :math:`PL` lies below its tangent plane at :math:`(\hat\beta, 0)`, whose
slope in :math:`\beta` is 0. So :math:`P(\nu) \le PL(\hat\beta, 0) + \sum_g
\max_\omega [r_g \omega - \nu (e^\omega - 1 - \omega)]`. The maximum is at
:math:`e^\omega = 1 + r_g / \nu`. It is the largest of linear functions of
:math:`\nu`, so it is convex. :math:`\blacksquare`

The Corollary applies to this function on a grid up to a :math:`\nu` past which
:math:`(1 + t) \log(1 + t) - t \le t^2` (as :math:`\log(1 + t) \le t`) leaves at
most :math:`\sum_g r_g^2 / \nu`. With :math:`C`, the slope in :math:`\theta` at 0 is :math:`\frac12 \sum_g
(r_g^2 - D_g)`: the bound is right to first order, and where that is below 0 it
shows that no frailty is better than any small variance. For :math:`\nu` down to
0, :math:`P(0)` is at most the maximum of :math:`PL` over :math:`\beta` and an
effect for each group with a failure, without the units of the others, as leaving
a unit out of a risk set only raises :math:`PL`.

One random intercept, by Laplace's approximation
------------------------------------------------

``CoxFrailty`` with the lognormal, and ``CoxMixedEffects`` with one random
intercept of standard deviation :math:`s`, maximise

.. math::

    \ell_I(s) = \max_{\beta, b} \left[ PL(\beta, b) - \frac{b \cdot b}{2 s^2}
    \right] - \tfrac12 \log \det(I + s^2 \mathcal{I}) ,

:math:`\mathcal{I}` being minus the second derivative of :math:`PL` in :math:`b` at
the best :math:`(\beta, b)`. This is not a likelihood, but a function of its own.

**Theorem 13.** *If no combination of the covariates separates, and some failure
has units of two groups at risk, then* :math:`\ell_I` *has a highest point, at an*
:math:`s` *that is 0 or finite.*

*Proof.* At each :math:`s` the bracket is strictly concave and has one best point
(the argument of Theorem 11), which moves continuously with :math:`s`, to
:math:`b = 0` as :math:`s \to 0`. So :math:`\ell_I` is continuous on
:math:`[0, \infty)`, and it is enough that it goes to :math:`-\infty` as
:math:`s \to \infty`. Suppose that :math:`\ell_I(s_n) \ge -M` with
:math:`s_n \to \infty`. The bracket is at most 0 and the determinant at least 1.
So the bracket stays above :math:`-M`, and the determinant below some :math:`C`.
As :math:`\det(I + X) \ge 1 + \mathrm{tr} X`, :math:`\mathrm{tr} \, \mathcal{I}
\le C / s_n^2`.

:math:`\mathcal{I}` is a sum over the terms of :math:`PL`, each with the shares
:math:`p_g` of the groups in its risk set and the trace :math:`\sum_g p_g (1 -
p_g)`. So in every term one group has a share of at least
:math:`1 - C' / s_n^2`. As the terms of :math:`PL` are bounded below, a failure's
own group has a share that is bounded away from 0, and so it is that group
(tied failures of two groups cannot both be, and are a contradiction already).
The slope of :math:`PL` in :math:`b_g` is the failures of :math:`g` less its
shares, added up over the terms: at most :math:`C'' / s_n^2` in size. At the best
point it is :math:`b_g / s_n^2`. So :math:`|b_g| \le C''`, and :math:`b` is
bounded. By the argument of Theorem 11 :math:`\beta` is then bounded too. But with
both bounded, the shares in the risk set of a failure with units of two groups
are bounded away from 0 and 1, and so is :math:`\mathrm{tr} \, \mathcal{I}` from
0: a contradiction. :math:`\blacksquare`

**Theorem 13a.** *(None where one separates.)* *If a combination of the covariates
separates, there is no best* :math:`(\beta, b)` *at any variances, and so no fit:
with one random effect or several, of any covariance, with strata and with late
entry.*

*Proof.* What is maximised in :math:`(\beta, b)` is :math:`PL(\beta, b)` less a
penalty on :math:`b` alone. Let :math:`v` separate. From any :math:`(\beta, b)` go
to :math:`(\beta + t v, b)`: the penalty stays. A term of :math:`PL` is the log of
a share, the failures' :math:`z \cdot \beta` less logs of weighted sums of
:math:`e^{z_j \cdot \beta + \dots}` over those at risk, the weights above 0 or,
for tied failures with Efron's ties, above 0 too. The failures at that time have
the same :math:`z \cdot v`, and nobody at risk a larger one. So no term falls, and
one with a smaller :math:`z_j \cdot v` at risk rises strictly. No
:math:`(\beta, b)` is the best. :math:`\ell_I` is defined by the best one, at each
:math:`s`, and is defined at none. :math:`\blacksquare`

With one group, :math:`PL` does not depend on :math:`b`, :math:`b = 0` is best and
:math:`\mathcal{I} = 0`: :math:`\ell_I` is the same at every :math:`s`, and every
variance is as good as any other.

Rounding
--------

The theorems are about exact numbers. What the computer adds to a ceiling for
rounding is this. A sum of :math:`n` terms is off by at most :math:`(n - 1)
\epsilon` times the sum of their sizes, :math:`\epsilon = 2^{-53}`, to first order
(Higham 2002, section 4.2). The gamma and the Cox proofs add :math:`(64 + n) \, 2
\epsilon` times that sum to every :math:`\bar P_i`, the same share to the slope
:math:`\lambda` of Lemma 3, and take what the second derivative can have lost off
it. The planes of the lognormal and the inverse Gaussian are
accepted only where the slopes at their points differ from each other as the
second derivative says (:doc:`/Parametric Estimation`, "Proof of the maximum").

*Not proven:* that the exponentials, logarithms and gamma functions of the
libraries are right to a few units in the last place, that the terms beyond first
order do not matter, and, for the lognormal and the inverse Gaussian, a bound on
the rounding of the slopes.

What is not proven here
-----------------------

- *Weibull with a gathering direction*, but for the case of Theorem 4: with as
  many failures as groups with one, whether there is a best answer.
- *Late entry.* With ``entry_selects="units"`` an Exponential depends only on the
  time that each unit was watched, :math:`x` less its entry, and all of the above
  holds with that in place of :math:`x`. For a Weibull with it Theorem 9a holds,
  and Theorem 7 is not shown. With ``"groups"`` neither is, and there are data
  with two peaks: an Exponential with a gamma frailty can have a peak at
  :math:`\theta = 0` and another at 0.64. Theorems 20 and 21 say when there is a best
  answer, and ``maximum_exists`` says so by 21 for the gamma. For the inverse Gaussian
  it is known over each bounded range of the variance, and not over all. Where every group entered late (Theorem
  22) a fit that ran off, or whose far end is higher, says so, and no fit is shown to
  be the best.
- *Units inspected* (intervals, and units found failed): Theorems 9a and 15 hold,
  so at each variance a climb has one height to reach, and a ceiling over all
  variances can be had. Theorems 16 to 18 say on which data there is a best answer;
  with a gathering direction it is not known. A fit in hand is shown to be the best
  for the gamma and the lognormal, by ``maximum_check()``. For the inverse Gaussian
  the error of the integrals is not written out.
- *Other baselines*, the Gamma and the LogNormal among them: the hazards are not
  exponentials of linear functions. Theorem 9a holds, and nothing else is shown.
- *How many peaks* there can be over the variance, but for the Exponential of
  Theorem 14: more than one for the Cox gamma, and the most is not known.
- *The positive stable*: one peak at a given :math:`\alpha > 1/2` with two
  failures in a group; and a ceiling over :math:`\alpha`. No fit is
  ``"verified"``.
- *Cox with the inverse Gaussian or the positive stable*, and *Laplace's
  approximation*: a ceiling for the fit in hand. More than one random effect:
  nothing is shown.

References
----------

- Brascamp, H. J. and Lieb, E. H. (1976). On extensions of the Brunn-Minkowski
  and Prékopa-Leindler theorems, including inequalities for log concave
  functions, and with an application to the diffusion equation. *Journal of
  Functional Analysis* 22, 366-389.
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms*, 2nd
  edition. SIAM.
- Simon, T. (2011). Multiplicative strong unimodality for positive stable laws.
  *Proceedings of the American Mathematical Society* 139, 2587-2595.
- Therneau, T. M., Grambsch, P. M. and Pankratz, V. S. (2003). Penalized survival
  models and frailty. *Journal of Computational and Graphical Statistics* 12,
  156-175.
- Trefethen, L. N. and Weideman, J. A. C. (2014). The exponentially convergent
  trapezoidal rule. *SIAM Review* 56, 385-458.
