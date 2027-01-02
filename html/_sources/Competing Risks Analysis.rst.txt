Competing Risks Analysis
========================

Competing risks analysis addresses situations where a subject is at risk of
experiencing more than one type of event, but only one event can occur first
and doing so removes the subject from further observation. A subject "competes"
among several possible failure causes.

Classic examples:

- A patient may die from cancer, heart disease, or another cause; the first
  to occur ends their observation period.
- A mechanical component may fail by fatigue, corrosion, or overload; which
  failure mode occurs first determines both the failure time and its cause.
- A customer may churn, upgrade, or downgrade; the event that happens first
  changes the analysis for the remaining outcomes.

Competing risks require special treatment because treating the competing
events as ordinary independent censoring gives a quantity that cannot be
interpreted as a real-world probability. A deeper subtlety is the
**identifiability problem**: from competing-risks data alone the *marginal*
(net, latent) distribution of each cause — the distribution that would be seen
if the other causes were removed — cannot be identified without an untestable
assumption about the dependence between causes [Tsiatis1975cr]_. This is why
the observable, well-defined target is the cumulative incidence function
rather than a marginal cause-specific survival.

This page builds the theory from first principles: what the data look like,
the two quantities that *can* be estimated (the cause-specific hazard and the
cumulative incidence function), why the tempting shortcut of "one minus
Kaplan-Meier with the other causes censored" is wrong, and then the
non-parametric, parametric and regression estimators SurPyval provides. Every
method described here has a runnable example on the
:doc:`Competing Risks SurPyval Modelling` page, and the full API is on the
:doc:`surpyval.competing_risks` reference page.

Relationship to Univariate Analysis
-------------------------------------

Standard survival methods (Kaplan-Meier, parametric MLE) applied to a
single cause — ignoring others — estimate the *cause-specific* survival
function. Naïvely applying KM while censoring the competing events yields a
quantity that cannot be interpreted as the probability of experiencing the
event in the real world because the competing events are not truly independent
censoring mechanisms. The subsections below make this precise.

The data: a time and a cause
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ordinary (univariate) survival analysis each unit contributes a time
:math:`x_i` and a flag saying whether that time is an observed failure or a
censoring time. Competing-risks data adds one more piece of information to each
*observed* failure: its **cause** (also called the failure mode or event type).
Write

- :math:`T` for the time of the *first* event of any kind,
- :math:`K \in \{1, \dots, m\}` for the cause of that event, where :math:`m`
  is the number of distinct causes,
- :math:`C` for the censoring time, so that we observe
  :math:`x = \min(T, C)` and, if :math:`T \leq C`, the cause :math:`K`.

A censored unit therefore has *no* cause: we only know that none of the
:math:`m` events had happened by :math:`x`. In SurPyval the cause is passed
as the array ``e`` (any hashable labels: integers, strings, ...), and a
missing cause (``None`` or ``NaN``) marks a censored row.

Throughout, censoring is assumed to be **independent**: :math:`C` carries no
information about :math:`(T, K)` (for the regression models, conditionally on
the covariates). This is the same assumption the Kaplan-Meier estimator makes;
it is about the *censoring*, not about the causes, and it says nothing about
whether the causes are independent of each other.

The cause-specific hazard
~~~~~~~~~~~~~~~~~~~~~~~~~

The natural building block is the rate at which cause :math:`k` strikes units
that are still event-free. The **cause-specific hazard** is

.. math::

    h_k(t) = \lim_{\Delta t \to 0}
             \frac{P(t \leq T < t + \Delta t,\; K = k \mid T \geq t)}{\Delta t},
    \qquad k = 1, \dots, m.

Intuitively :math:`h_k(t)\,\Delta t` is the probability that a unit which has
survived everything up to :math:`t` fails from cause :math:`k` in the next
small interval. Because a unit can fail from only one cause at a time, the
all-cause hazard is the sum of the cause-specific hazards, and so the
all-cause survival function (the probability of being free of *every* event)
is

.. math::

    h(t) = \sum_{k=1}^{m} h_k(t), \qquad
    S(t) = P(T > t) = \exp\!\Big(-\sum_{k=1}^{m} H_k(t)\Big),

where :math:`H_k(t) = \int_0^t h_k(u)\,du` is the cumulative cause-specific
hazard. The cause-specific hazards are *identifiable*: they can be estimated
from competing-risks data without any assumption about how the causes depend
on one another, because each one only involves units that are observed to be
still at risk.

The cumulative incidence function
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The correct marginal quantity of interest is the **Cumulative Incidence
Function (CIF)**, also called the sub-distribution function. For
cause :math:`k`:

.. math::

    F_k(t) = P(T \leq t,\; K = k)

where :math:`T` is the event time and :math:`K` is the event type. In words:
the probability that a unit has failed *from cause* :math:`k` by time
:math:`t`, in the real world where all the other causes are also operating.
It is built from the cause-specific hazard by asking, at each instant, "is the
unit still event-free, and does cause :math:`k` strike now?":

.. math::

    F_k(t) = \int_0^t h_k(u)\, S(u^-)\, du .

The integrand :math:`f_k^{\text{sub}}(t) = h_k(t)S(t^-)` is the
*sub-distribution density* (SurPyval calls it the instantaneous incidence
function, ``iif``). Two properties follow immediately:

- The CIFs sum to the overall failure probability:

  .. math::

      \sum_{k=1}^{m} F_k(t) = F(t) = 1 - S(t).

- Each CIF is **improper**: it plateaus at the eventual probability of that
  cause, :math:`F_k(\infty) = P(K = k) < 1`, rather than rising to one. A
  unit that fails from cause 2 can never go on to fail from cause 1.

Notice that :math:`F_k` depends on *all* the cause-specific hazards through
:math:`S`. Raising the hazard of cause 2 lowers the incidence of cause 1,
even if :math:`h_1` is untouched, simply because fewer units survive long
enough to fail from cause 1. This is the single most important idea in
competing risks, and it is why the regression section below distinguishes
models for the hazard from models for the incidence.

Why one minus Kaplan-Meier of one cause is wrong
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The tempting shortcut is to analyse cause :math:`k` on its own: treat failures
from every other cause as censored and compute a Kaplan-Meier curve
:math:`\hat{S}_k^{\text{KM}}`. This estimates

.. math::

    1 - S_k(t) = 1 - \exp\{-H_k(t)\},

which is the probability of failing from cause :math:`k` by :math:`t` in a
*hypothetical* world where cause :math:`k` is the only cause in operation (the
"net" probability). Two things are wrong with reading it as a real-world
probability:

1. **It overstates the incidence.** Since :math:`S(u) \leq S_k(u)`,
   :math:`F_k(t) = \int_0^t h_k S \, du \leq \int_0^t h_k S_k\, du
   = 1 - S_k(t)`. Treating competing failures as censored pretends those
   units could still go on to fail from cause :math:`k`, when in reality they
   never can. Summed over the causes, the "one minus KM" curves can exceed one.
2. **It is only meaningful under an untestable assumption.** The hypothetical
   world "with the other causes removed" corresponds to the distribution of a
   *latent* failure time :math:`T_k`, and it equals :math:`S_k` only if the
   latent times of the different causes are independent. Competing-risks data
   cannot confirm or refute that independence [Tsiatis1975cr]_.

A small example makes the first point concrete. Six units are followed; the
fourth is censored and the rest fail from cause A or B:

.. list-table::
   :header-rows: 1

   * - time :math:`x`
     - 1
     - 2
     - 3
     - 4
     - 5
     - 6
   * - cause
     - A
     - B
     - A
     - censored
     - B
     - A
   * - at risk :math:`r`
     - 6
     - 5
     - 4
     - 3
     - 2
     - 1
   * - all-cause KM :math:`\hat{S}(x)`
     - 5/6
     - 4/6
     - 3/6
     - 3/6
     - 1/4
     - 0

By time 6 every unit has either failed or been censored. The Aalen-Johansen
estimator described next gives :math:`\hat{F}_A(6) = 7/12` and
:math:`\hat{F}_B(6) = 5/12`, which sum to :math:`1 - \hat{S}(6) = 1`. The
naive "1 - KM with B censored" for cause A instead reaches **1** at time 6
(the last unit at risk fails from A), and the naive curve for B reaches 0.6:
together they claim a total failure probability of 1.6. The naive curve for A
says that every unit eventually fails from A, when in fact 5/12 of the
incidence was due to B. The same numbers are reproduced with code on
the :doc:`Competing Risks SurPyval Modelling` page.

Net and crude probabilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The two quantities above have traditional names. The CIF :math:`F_k` is the
**crude** probability: it is what actually happens, and it is always
identifiable. :math:`1 - S_k` is the **net** probability: what would happen if
cause :math:`k` acted alone. In reliability engineering the net quantity is
sometimes exactly what is wanted — "if we eliminate the corrosion failure mode
by a design change, what will the fatigue life look like?" — but that is a
counterfactual question and its answer relies on the causes acting
independently. SurPyval exposes both; the CIF (``cif``) should be the default
answer to "how likely is failure from this cause?", and the net quantities
(``ff``/``sf`` with an ``event``) should be used knowingly.

Non-Parametric CIF Estimation
------------------------------

The Aalen-Johansen estimator
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The non-parametric estimate replaces every quantity in
:math:`F_k(t) = \int_0^t h_k(u) S(u^-) du` with its empirical counterpart, in
exactly the way the Nelson-Aalen and Kaplan-Meier estimators do for
single-cause data (see :doc:`Non-Parametric Estimation`). Order the distinct
observed times :math:`x_1 < x_2 < \dots < x_J` and at each :math:`x_j` let

- :math:`r_j` be the number at risk (units with an observed or censored time
  :math:`\geq x_j`),
- :math:`d_{k,j}` be the number of cause-:math:`k` events at :math:`x_j`, and
  :math:`d_j = \sum_k d_{k,j}` the number of events of any cause.

The empirical CIF for cause :math:`k` is then estimated from the
cause-specific hazard rates:

.. math::

    \hat{F}_k(t) = \sum_{x_j \leq t} \hat{h}_k(x_j)\, \hat{S}(x_{j}^-)
                 = \sum_{x_j \leq t} \frac{d_{k,j}}{r_j}\,\hat{S}(x_{j-1})

where :math:`\hat{h}_k(x_j) = d_{k,j} / r_j` is the cause-specific hazard
increment at event time :math:`x_j`, and
:math:`\hat{S}(x_j^-) = \hat{S}(x_{j-1})` is the all-cause Kaplan-Meier
survival just before :math:`x_j`,

.. math::

    \hat{S}(t) = \prod_{x_j \leq t}\left(1 - \frac{d_j}{r_j}\right),
    \qquad \hat{S}(x_0) = 1 .

This is the **Aalen-Johansen** estimator [AalenJohansen1978cr]_. Read each term
as "the fraction of the population still event-free just before
:math:`x_j`" times "the fraction of those at risk that fail from cause
:math:`k` at :math:`x_j`". With a single cause and no censoring it reduces to
the empirical CDF, and with a single cause and censoring to
:math:`1 - \text{KM}`.

Two details of the formula are easy to get wrong, and both matter:

- **Weight by** :math:`\hat{S}(x_j^-)`, **not** :math:`\hat{S}(x_j)`. The
  hazard at :math:`x_j` acts on the units alive just *before* :math:`x_j`.
  Using the survival after the jump removes the units failing at
  :math:`x_j` before they have been counted, and makes the CIFs
  systematically too small (with one cause and
  no censoring the total incidence stops well short of one).
- **Use the product-limit (Kaplan-Meier) survival as the weight.** Only it
  satisfies the telescoping identity
  :math:`\hat{S}(x_{j-1}) - \hat{S}(x_j) = \hat{S}(x_{j-1})\,d_j/r_j`, which
  is what makes the estimated CIFs sum *exactly* to :math:`1 - \hat{S}(t)`.
  Pairing the discrete increments :math:`d_{k,j}/r_j` with the exponential
  (Nelson-Aalen) survival :math:`e^{-\hat{H}}` instead inflates the CIFs and
  can push the total incidence above one in small samples.

The worked example above is this formula applied by hand: for cause A,
:math:`\hat{F}_A(6) = 1 \cdot \tfrac{1}{6} + \tfrac{4}{6} \cdot \tfrac{1}{4}
+ \tfrac{1}{4} \cdot \tfrac{1}{1} = \tfrac{7}{12}`.

What SurPyval computes
~~~~~~~~~~~~~~~~~~~~~~

SurPyval estimates the non-parametric CIF for each cause with the
:class:`~surpyval.univariate.competing_risks.nonparametric.competing_risks.CompetingRisks`
class, which uses this cause-specific-hazard construction directly. The
incidence increments are always weighted by the Kaplan-Meier :math:`\hat{S}(x_j^-)`,
whichever ``how`` (``"Kaplan-Meier"``, the default, or ``"Nelson-Aalen"``)
is requested; the shared helper
:func:`~surpyval.univariate.competing_risks.aalen_johansen.aalen_johansen_iif`
implements the weighting once for the non-parametric CIF, the cause-specific
Cox CIF and the per-group CIFs inside Gray's test. So ``cif`` and ``iif`` do not
depend on ``how``.

Alongside the CIFs, the fitted model also carries the cause-specific
hazard quantities. ``hf`` returns the hazard increment
:math:`d_{k,j}/r_j` at the most recent observed time (a jump size, not a
rate; zero if no cause-:math:`k` failure occurred there). The survival
functions follow ``how``:

.. list-table::
   :header-rows: 1

   * - ``how``
     - ``sf(t, event=k)``
     - ``Hf(t, event=k)``
   * - ``"Kaplan-Meier"`` (default)
     - :math:`\prod_{x_j \leq t} (1 - d_{k,j}/r_j)`
     - :math:`-\log` of that product
   * - ``"Nelson-Aalen"``
     - :math:`\exp\{-\hat{H}_k(t)\}`, with
       :math:`\hat{H}_k(t) = \sum_{x_j \leq t} d_{k,j}/r_j`
     - :math:`\hat{H}_k(t)`

so that ``sf == exp(-Hf)`` and ``ff == 1 - sf`` for either method. With an
``event`` these are the *net* quantities discussed above (cause :math:`k`
acting alone, the other causes treated as censoring); without one they refer
to all causes combined, using :math:`d_j` in place of :math:`d_{k,j}`. By
the product limit the all-cause ``sf`` and the CIFs add up to one at every
time (they are the most likely distribution of the time and the cause:
Theorem 7 of :doc:`proofs/nonparametric`); with ``how="Nelson-Aalen"`` they
add up to more, and with many failures at one time to much more. If every
unit still watched at the last time failed there, the product limit is 0 from
then on and its ``Hf`` infinite, where the Nelson-Aalen survival stays above
0. The
two methods differ little while the risk sets are large: since
:math:`e^{-h} \geq 1 - h`, the Nelson-Aalen survival is never below the
product limit, and the gap grows in the tail, where the risk sets are small
and each increment is large. All of these are step
functions, equal to zero (or one, for survival) before the first observed
time. The fitted all-cause survival at the distinct times is also stored as
the attribute ``S``.

Confidence bounds
~~~~~~~~~~~~~~~~~

.. seealso:: The coverage of these bounds measured in the calibration studies: :doc:`coverage/competing-risks` (and :doc:`Coverage` for how to read it).

``cb(x, event)`` gives pointwise confidence bounds on :math:`\hat{F}_k`. The
variance is Aalen's estimate [Aalen1978cr]_, the one R's ``cmprsk::cuminc``
reports (SurPyval's agrees with it to rounding):

.. math::

    \widehat{\mathrm{Var}}\,\hat{F}_k(t) = \sum_{x_j \leq t}
        \frac{\hat{S}(x_{j-1})^2}{r_j^2} \left[
        d_{k,j} \Big(1 + \frac{\hat{F}_k(x_j) - \hat{F}_k(t)}{\hat{S}(x_j)}\Big)^2
        + (d_j - d_{k,j}) \Big(\frac{\hat{F}_k(x_j) - \hat{F}_k(t)}{\hat{S}(x_j)}\Big)^2
        \right],

with a correction for tied events (each count :math:`m > 1` is multiplied
by :math:`(r_j - m)/(r_j - 1)`). Both kinds of failure enter: a cause-:math:`k`
failure moves :math:`\hat{F}_k` directly, and a failure from another cause
moves it through the survival :math:`\hat{S}` that weights the later
increments. By default the interval is formed on the :math:`\log(-\log)`
scale, :math:`\hat{F}_k^{\exp(\pm z \hat\sigma / (\hat{F}_k \log \hat{F}_k))}`,
which keeps it inside :math:`[0, 1]` and covers better in small samples than
the plain :math:`\hat{F}_k \pm z\hat\sigma` (``bound_type="plain"``)
[Choudhury2002cr]_. Before the cause's first failure the estimate is exactly 0
with no variance, and so are both bounds.

Censoring and truncation
~~~~~~~~~~~~~~~~~~~~~~~~

Censoring enters the Aalen-Johansen estimator only through the risk sets
:math:`r_j`: a unit censored at :math:`x_i` counts as at risk at every event
time up to and including :math:`x_i` and then leaves, exactly as in the
Kaplan-Meier estimator. The Aalen-Johansen estimator takes **right
censoring** only: with an interval-censored failure of known cause the
unit's contribution to :math:`F_k` has to be spread across the interval
using all of the cause-specific hazards. Given left- or interval-censored
rows (``c`` of ``-1`` or ``2``), ``CompetingRisks.fit`` uses the
non-parametric maximum-likelihood estimate of Hudgens, Satten and Longini
[Hudgens2001cr]_ instead (see :doc:`Competing Risks SurPyval Modelling`).

Left truncation (delayed entry) enters the same way. A unit that comes under
observation at :math:`\tau_i` counts as at risk only for
:math:`\tau_i < t \le x_i`, so :math:`r_j` is the number that have entered
before :math:`t_j` and not yet left (Andersen, Borgan, Gill and Keiding,
1993, IV.4). The non-parametric ``CompetingRisks`` takes the entry times as
``tl``; its estimates are then conditional on surviving to the earliest entry,
and Aalen's variance above, a function of :math:`r_j` and the failures only,
carries over unchanged. ``ParametricCompetingRisks`` takes ``tl`` too, as the
next section explains, and so does the cause-specific Cox model
(`Delayed entry in the regressions`_) and the Fine-Gray model, with weights
for the truncation; Gray's test refuses it.

Parametric Competing Risks
---------------------------

The latent-failure-time picture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A parametric competing risks model specifies a separate parametric
distribution for each cause. The most intuitive way to picture it is the
*latent failure time* model: each cause :math:`k` has its own clock
:math:`T_k` with distribution :math:`F_k^{\text{net}} = 1 - S_k`, the unit
fails at :math:`T = \min_k T_k`, and the cause is whichever clock ran out
first. The overall survival function is the product of the cause-specific
survival functions (assuming independent latent failure times):

.. math::

    S(t) = \prod_{k=1}^{m} S_k(t)

The overall density is:

.. math::

    f(t) = \sum_{k=1}^{m} f_k(t) \prod_{j \neq k} S_j(t)

The term inside the sum is
the sub-distribution density of cause :math:`k`: the density of a cause-:math:`k`
failure at :math:`t` multiplied by the probability that no other cause has
struck first. Integrating it gives the model's cumulative incidence,

.. math::

    F_k(t) = \int_0^t f_k(u) \prod_{j \neq k} S_j(u)\, du
           = \int_0^t h_k(u)\, S(u)\, du ,

and the eventual probability of each cause is :math:`F_k(\infty)`.

A more careful — and assumption-free — reading of the same model is that it
specifies the *cause-specific hazards* parametrically: :math:`h_k(t)` is the
hazard of the chosen distribution for cause :math:`k`, and
:math:`S_k = e^{-H_k}` is just a convenient way of writing
:math:`\exp(-\int h_k)`. Under that reading the fitted CIFs, the all-cause
survival and the simulated ``(time, cause)`` pairs are all valid whether or not
the latent times are independent. Only the *net* interpretation of each
:math:`S_k` ("the life if the other causes were removed") needs independence.

Why the fit separates by cause
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

SurPyval provides the
:class:`~surpyval.univariate.competing_risks.parametric.parametric_competing_risks.ParametricCompetingRisks`
class for this model. Write :math:`\delta_{ik} = 1` if unit :math:`i` was
observed to fail from cause :math:`k` and 0 otherwise (a censored unit has
:math:`\delta_{ik} = 0` for every :math:`k`). The likelihood of a unit is its
cause-specific hazard at the failure time (if it failed) times the probability
of surviving all causes until :math:`x_i`:

.. math::

    L = \prod_i \Big[\prod_k h_k(x_i)^{\delta_{ik}}\Big]\, S(x_i)
      = \prod_{k=1}^{m} \Big[\prod_i h_k(x_i)^{\delta_{ik}}\, S_k(x_i)\Big].

Each bracket on the right is an ordinary right-censored likelihood for
cause :math:`k`'s distribution in which failures from cause :math:`k` are the
observed events and *everything else* — failures from the other causes and
genuinely censored units — is right-censored. Under the independent-latent-times
assumption (or, equivalently, with the cause-specific hazards parametrised
separately) the joint likelihood therefore separates, so each cause's
distribution is fitted independently by MLE with the *other* causes' events
treated as right-censored. This is not an approximation: it is the exact
maximum-likelihood estimate of the joint model, and its log-likelihood, AIC and
BIC are the sums of the per-cause values.

It is worth being clear about how this squares with the warning against
"1 - KM of one cause". Treating the other causes as censored is the correct
way to *estimate* each cause-specific hazard; it is only wrong to read
:math:`1 - S_k` as the probability of failing from cause :math:`k`. The
parametric model gets its CIFs right by recombining the fitted hazards through
the formula for :math:`F_k` above.

The same factorisation extends to **left truncation**. A unit that enters
observation at age :math:`\tau_i` contributes
:math:`\prod_k h_k(x_i)^{\delta_{ik}}\, S(x_i)/S(\tau_i)`, and because
:math:`S(x)/S(\tau) = \prod_k S_k(x)/S_k(\tau)` this also splits into one
left-truncated, right-censored likelihood per cause. That is why
``ParametricCompetingRisks.fit`` takes the entry ages as ``tl``: its fit is
the same as fitting each cause's distribution with them and combining the
fits with ``ParametricCompetingRisks.from_fitted``, and the how-to page shows
it. (Interval censoring does *not* factorise in this way, because the
probability of a cause-:math:`k` failure inside an interval involves every
cause's survival across the interval. With such rows
``ParametricCompetingRisks`` and ``ParametricCompetingRisksRegression`` fit
every cause's parameters together.)

Computing the model's quantities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Most model quantities are closed-form combinations of the per-cause models:
the all-cause survival is :math:`\prod_k S_k(t)`, the all-cause hazard is
:math:`\sum_k h_k(t)`, and the instantaneous incidence of cause :math:`k` is
:math:`f_k(t)\prod_{j\neq k} S_j(t)`. The CIF integral generally has no closed
form, so SurPyval evaluates it numerically, on the cause's own probability
scale: substituting :math:`p = F_k(u)`,

.. math::

    \mathrm{CIF}_k(t) = \int_0^{F_k(t)} \prod_{j\neq k}
    S_j\big(F_k^{-1}(p)\big)\,dp ,

an integral over a finite interval of a bounded, monotone function, which
adaptive quadrature evaluates to about ten significant digits for each
requested time. It stays accurate when the requested times span many orders of
magnitude, when a density is infinite at zero (a Weibull shape below one) and
for very heavy-tailed causes, and :math:`F_k(\infty)` is the same integral
up to :math:`F_k(\infty)` (1, or the cure fraction), with no finite horizon to
choose. The CIFs of the causes sum to the all-cause ``ff`` to that accuracy.

Because the parametric model is a full generative model, it can also be
**simulated**: draw a latent time from every cause's distribution and keep the
earliest, together with its cause. The per-cause models need not be from the
same family, and a cause may carry a cure (limited-failure-population)
fraction, in which case some units never fail from that cause; if every cause
has a cure fraction some units never fail at all and the probabilities of the
causes sum to less than one.

When to prefer a parametric model: when you need smooth CIFs, extrapolation
beyond the last observed failure, a compact description of each failure mode
(e.g. a Weibull shape telling wear-out from random failures), or simulation for
Monte-Carlo studies. The non-parametric estimator makes no shape assumption and
is the right first look — and a good check of the parametric fit.

Regression: Fine-Gray and Cause-Specific PH
--------------------------------------------

When covariates :math:`Z` (a row vector per unit: treatment, load, material,
...) are available there are two fundamentally different things one can
model, mirroring the two quantities defined above: the cause-specific hazards,
or the cumulative incidence directly. Two main regression approaches are used
in competing risks:

**Cause-specific proportional hazards** — fits a separate Cox or parametric
PH model for each cause, with all other cause events treated as censored:

.. math::

    h_k(t \mid Z) = h_{k,0}(t)\, e^{Z \beta_k}

This estimates the effect of covariates on the hazard of each cause
independently.

**Fine-Gray sub-distribution hazards** — models the effect of covariates
directly on the CIF via a proportional hazards model on the sub-distribution
hazard:

.. math::

    h_k^*(t \mid Z) = h_{k,0}^*(t)\, e^{Z \gamma_k}

This is the natural choice when the scientific question is about the
probability of a cause occurring in the presence of competing risks (e.g.
clinical risk scores).

SurPyval provides the ``FineGray`` and
``CompetingRisksProportionalHazards`` classes, and
``ParametricCompetingRisksRegression`` for a parametric regression of each
cause's hazard. The subsections below explain each model, how it is estimated
and how to read its coefficients.

Cause-specific proportional hazards in detail
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Here :math:`h_{k,0}(t)` is an unspecified baseline hazard for cause :math:`k`
and :math:`\beta_k` a vector of coefficients for that cause (one per column of
:math:`Z`). By the same factorisation as in the parametric case, the partial
likelihood separates by cause, so each :math:`\beta_k` is estimated by an
ordinary Cox model in which cause-:math:`k` failures are events and all other
rows are censored. :math:`e^{\beta_{k,p}}` is a cause-specific hazard ratio:
the multiplicative change in the *rate* of cause :math:`k` among units still
event-free, per unit increase of covariate :math:`p`.

``CompetingRisksProportionalHazards`` with ``model="Cox"`` fits one ``CoxPH``
model per cause (see :doc:`regression/cox_ph`) and keeps each cause's
baseline cumulative hazard :math:`\hat{\Lambda}_{k,0}`. Its ``tie_method``
argument is each Cox fit's own, ``"efron"`` by
default as for ``CoxPH``, and the baseline follows it (Efron's tie correction
after an Efron fit, Breslow's estimator otherwise; the two agree when no
failure times are tied). The CIF at a covariate vector :math:`Z` is then
assembled step by step from the covariate-specific hazard increments
:math:`\Delta\hat{\Lambda}_l(x_j \mid Z) = \Delta\hat{\Lambda}_{l,0}(x_j)
e^{Z\hat{\beta}_l}`, with :math:`\Delta\hat{\Lambda}(x_j \mid Z)` their sum
over the causes:

.. math::

    \hat{F}_k(t \mid Z) = \sum_{x_j \leq t}
        \hat{S}(x_{j-1} \mid Z)\,
        \frac{\Delta\hat{\Lambda}_k(x_j \mid Z)}{\Delta\hat{\Lambda}(x_j \mid Z)}
        \Big(1 - e^{-\Delta\hat{\Lambda}(x_j \mid Z)}\Big),
    \qquad
    \hat{S}(t \mid Z) = \exp\Big(-\sum_{l=1}^{m}
        \hat{\Lambda}_{l,0}(t)\, e^{Z\hat{\beta}_l}\Big).

The formula shows the catch in interpreting cause-specific coefficients: the
incidence of cause :math:`k` depends on *every* cause's coefficients through
:math:`\hat{S}(t \mid Z)`. A covariate can raise the hazard of cause :math:`k`
(:math:`\beta_k > 0`) and yet lower its incidence, if it raises a competing
cause's hazard even more.

The same dependence is why the incidence's bounds are not one cause's: ``cb``
of ``CompetingRisksProportionalHazards`` resamples the units and refits every
cause to each resample. A coefficient's bounds (``param_cb``), and those of one
cause's net curves, are its own Cox model's.

Each step is the Aalen-Johansen step with the transition probabilities of the
matrix exponential of that step's hazards, which is how R's ``survival``
computes the state probabilities of a multi-state ``coxph``; SurPyval matches
it to rounding. A unit still event-free before the step fails over it with
probability :math:`1 - e^{-\Delta\hat{\Lambda}}`, and each cause takes its
share of that. The increments telescope, so the cause-specific CIFs sum to
exactly :math:`1 - \hat{S}(t \mid Z)`, the model's ``ff``, and never exceed
one, even at a covariate value far from the data, where a step's total hazard
increment can exceed one (a small risk set times a large multiplier). The
plain product limit :math:`\prod (1 - \Delta\hat{\Lambda})` would need a
clip there, and would not be the survival ``sf`` reports.

Delayed entry in the regressions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When units come under observation late (a patient enrolled at diagnosis, a
machine entered when the records began), the cause-specific Cox model only
needs the risk sets right: a unit counts as at risk at time :math:`t` once
it has entered, :math:`\tau_i < t \leq x_i`, exactly as in ``CoxPH``. Each
cause's partial likelihood and its Breslow (or Efron) baseline are built on
those risk sets, so ``CompetingRisksProportionalHazards.fit(x, Z, e,
tl=entry)`` is R's ``coxph(Surv(entry, x, cause == k) ~ Z)`` for every
cause, and the CIF formula above, fed with those baselines, is the
multi-state ``survfit`` with the same entry times. The estimates are then
conditional on being event-free at the earliest entry.

The Fine-Gray model does not extend so simply. Its subdistribution risk set
keeps the units that have already failed from a competing cause, weighted by
the censoring distribution :math:`G(t)/G(x_i)`. With delayed entry the units
that failed from a competing cause before they would have entered are not
in the data at all, so the weights must also undo the truncation, with an
estimate of the entry-time distribution [Geskus2011cr]_. A unit under
observation, :math:`\tau_i < t \leq x_i`, has weight 1; a unit that failed
from a competing cause at :math:`x_i` has, at a later time :math:`t`,

.. math::

   w_i(t) = \frac{\hat{G}(t^-)\,\hat{H}(t^-)}
                 {\hat{G}(x_i^-)\,\hat{H}(x_i^-)},
   \qquad
   \hat{G}(t) = \prod_{u \leq t}
       \left(1 - \frac{c_u}{\#\{\tau_j < u \leq x_j\}}\right),
   \qquad
   \hat{H}(t) = \prod_{s > t}
       \left(1 - \frac{l_s}{\#\{\tau_j \leq s < x_j\}}\right),

with :math:`c_u` the units censored at :math:`u` and :math:`l_s` those
entering at :math:`s`. :math:`\hat{G}` is the Kaplan-Meier estimate of the
censoring survival with delayed entry, and :math:`\hat{H}` estimates the
distribution function of the entry times, a Kaplan-Meier estimate in
reversed time: looking back from :math:`s`, a unit under observation there
"fails" when its entry is reached. With these weights and no covariates the
estimate, in product-limit form, is exactly the Aalen-Johansen estimate with
delayed entry [Geskus2011cr]_; SurPyval's tests check that identity. Entry
is assumed independent of the failure and censoring times.

``FineGray.fit(..., tl=entry)`` and ``model="Fine-Gray"`` use these weights,
which are those of R's ``survival::finegray`` with ``Surv(entry, time,
cause)``. Each unit's influence on the coefficients has three parts: Lin and
Wei's score residual on the weighted risk sets, Fine and Gray's term for the
estimated :math:`\hat{G}`, and the like term for the estimated
:math:`\hat{H}`, the derivative of its factors :math:`1 - l_s / \#\{\cdot\}`
in the unit's own weight; the robust covariance is the sum of their squares.
No reference software reports that variance (``coxph`` on ``finegray``'s
data holds the weights fixed), so it is checked against the estimator's own
empirical influence function, to which it is equal when nothing is
censored, and by a coverage study. Gray's test, whose risk set is the same,
still refuses ``tl`` where an entry is after the first time, and its message
names what to use instead.

Interval-censored and truncated data: Cox's full likelihood
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**In plain words.** Often a failure is not seen when it happens: an
inspection finds a unit failed, from a known cause, somewhere since the last
inspection that found it working. The partial likelihood above needs each
failure's time, to know who else was at risk then, so it cannot use such a
row. ``CoxPH.fit(x, Z, c=c, e=causes)`` takes any row anyway: given an
interval (``c = 2``), a failure before the first inspection (``c = -1``) or
right truncation (``tr``), it fits the same cause-specific model -- each
cause's hazard is its baseline times :math:`e^{\beta_k' Z}` -- by its full
likelihood, with every cause's baseline left to the data and estimated
together with all the coefficients in one fit. The model it returns says so
in ``method``; data with exact times and right censoring only (with or
without delayed entry) still get the partial likelihood, so their numbers
do not change.

What the data can say is limited in two ways, and the model says so rather
than guessing:

- Inside an interval the data do not say when the failures happened, so the
  curves (survival, each cause's incidence) stay level through an interval
  and move at its end, as the Turnbull estimate's do.
- With right truncation (a unit is in the data only because it failed by
  some time :math:`t_r`, as in a registry of cases reported by a date), the
  data cannot tell how many units would have failed after the largest
  :math:`t_r`. When every row is right truncated, the fit takes every unit
  to fail by then (Turnbull's convention), warns that it has done so, and
  every curve is ``nan`` after that time. A parametric model is the way to
  extrapolate.

**The likelihood.** Write :math:`S(t \mid Z) = \exp(-\sum_k \Lambda_k(t \mid
Z))` for the probability of no event of any cause by :math:`t`. A unit that
failed from cause :math:`k` somewhere in :math:`(l, r]` contributes the
probability of exactly that,

.. math::

    \int_l^r S(t^- \mid Z)\, d\Lambda_k(t \mid Z),

an exact time is the limit of a short interval, a failure before the first
inspection is the interval :math:`(0, r]`, a right-censored row contributes
:math:`S(l \mid Z)`, and a failure whose cause was not recorded (accepted
with ``masked="include"``) contributes the sum of the causes' terms. A row
with an observation window :math:`(t_l, t_r]` -- delayed entry, right
truncation or both -- is divided by the probability of being seen,

.. math::

    S(t_l \mid Z) - S(t_r \mid Z).

That denominator is the *all-cause* survival because entry and truncation
select units on their first event of any cause: a unit enters at
:math:`t_l` only if no event of any cause has happened by then, and is in a
right-truncated sample only if its event, of whichever cause, happened by
:math:`t_r`. This is the truncated competing-risks likelihood of Hudgens,
Satten and Longini [Hudgens2001cr]_. A design in which only one cause's
events are sampled is a different likelihood, which SurPyval does not
offer.

Each baseline :math:`\Lambda_{0k}` is a step function with jumps
:math:`d_{kj} \ge 0` on the Turnbull intervals of the data (with
truncation, every piece some row can cover [Turnbull1976cr]_; without it,
the innermost intervals of the rows that can hold cause :math:`k`, a
cause's mass placed at the interval's end). Within an interval the causes'
hazards act in proportion, so a unit still event-free at the interval's
start fails there from cause :math:`k` with probability :math:`S_j \,
(u_{kj} / \lambda_j)(1 - e^{-\lambda_j})`, :math:`u_{kj} = d_{kj}
e^{\beta_k' Z}` and :math:`\lambda_j = \sum_k u_{kj}`, the step of the
partial-likelihood model above, so the causes' incidences again sum to
:math:`1 - S`. Every baseline jump and every coefficient is fitted at once
by a projected Newton method with the exact Hessian, the jumps held at or
above 0.

**What it reduces to.** With one cause it is ``IntervalCoxPH``; with no
covariates it is the non-parametric estimate of the cumulative incidences
of interval-censored data [Hudgens2001cr]_ (and, with one cause, the
Turnbull estimate, truncation included). With exact and right-censored data
it is close to, but not the same as, the partial-likelihood fit: it treats
each event time as a drop of a step survival curve (the grouped-data model
of Prentice and Gloeckler), where the partial likelihood treats the baseline
as a continuous hazard. Both are consistent, and on 400 units the two sets
of coefficients differed by less than a tenth of a standard error.

**Uncertainty.** The coefficients' standard errors come from the curvature
of the profile likelihood, the baselines re-fitted at each point (as for
``IntervalCoxPH``); ``param_cb`` also gives profile likelihood-ratio and
bootstrap intervals. The curves' bounds (``cb``) are by the case bootstrap
and approximate: the baselines converge more slowly than the coefficients,
and for current-status data the plain bootstrap of them is not consistent.
In a calibration study (200 units, two causes, every failure found between
inspections, half the units entering late; 300 replicates) the 90% Wald
intervals of the four coefficients covered 0.887, 0.860, 0.900 and 0.887 of
the time: close to nominal, a little under it.

The Fine-Gray model in detail
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Fine and Gray [FineGray1999cr]_ asked a different question: is there a hazard
whose proportional-hazards model acts *directly* on the CIF, the way the
ordinary hazard acts on the survival function? The answer is the
**sub-distribution hazard**

.. math::

    h_k^*(t) = \lim_{\Delta t \to 0}
        \frac{P\big(t \leq T < t + \Delta t,\, K = k \;\big|\;
              T \geq t \;\text{or}\; (T < t,\, K \neq k)\big)}{\Delta t}
      = \frac{f_k^{\text{sub}}(t)}{1 - F_k(t)} .

The conditioning event is the peculiar part: units that have *already failed
from a competing cause* are kept "at risk" for cause :math:`k` — they will
never fail from :math:`k`, which is exactly what makes :math:`1 - F_k(t)` the
right denominator. Because :math:`h_k^*` is the hazard of the improper
distribution :math:`F_k`, we get the familiar relation
:math:`F_k(t) = 1 - \exp\{-\Lambda_k^*(t)\}` with
:math:`\Lambda_k^* = \int h_k^*`. The proportional sub-distribution hazards
model :math:`h_k^*(t \mid Z) = h_{k,0}^*(t) e^{Z\gamma_k}` therefore gives

.. math::

    F_k(t \mid Z) = 1 - \exp\big\{-\Lambda_{k,0}^*(t)\, e^{Z\gamma_k}\big\},

so a positive coefficient *always* raises the incidence of cause :math:`k`,
and :math:`e^{\gamma_{k,p}}` is a sub-distribution hazard ratio. (In the code
and on the how-to page the Fine-Gray coefficients are called ``beta``.)

**Estimation with censoring.** Without censoring the sub-distribution risk set
at time :math:`t` is simply "everyone who has not failed from cause :math:`k`
by :math:`t`". Under right censoring we do not know whether a unit that failed
from a competing cause at :math:`x_i < t` *would* still have been under
observation at :math:`t`. Fine and Gray keep it in the risk set with the
inverse-probability-of-censoring weight

.. math::

    w_i(t) = \begin{cases}
       1 & x_i \geq t \quad \text{(still under observation)},\\[2pt]
       \hat{G}(t^-)/\hat{G}(x_i^-) & x_i < t \text{ and failed from a competing cause},\\[2pt]
       0 & \text{otherwise (censored, or failed from cause } k \text{, before } t),
    \end{cases}

where :math:`\hat{G}(t)` is the Kaplan-Meier estimate of the *censoring*
survival function :math:`P(C > t)` (the censored rows play the role of
"events"; everyone with :math:`x_j \geq s` is at risk of censoring at
:math:`s`) and :math:`\hat{G}(t^-)` its value just before :math:`t`.
:math:`\hat{G}(t^-)/\hat{G}(x_i^-)` is the estimated probability that the
unit would have remained uncensored from :math:`x_i` to :math:`t`. One
:math:`\hat{G}` is estimated from the whole sample, which assumes the
censoring does not depend on the covariates.

Taking :math:`\hat{G}` just before each time settles ties: when a censoring
and an event happen at the same recorded time, the event is taken to come
first, so the censorings at :math:`t` do not yet reduce the weights at
:math:`t`, and the censorings at :math:`x_i` do not count against a unit that
failed from a competing cause at :math:`x_i`. This is the weight of R's
``cmprsk::crr``, :math:`\hat{G}(t^-)/\hat{G}(x_i^-)` with :math:`\hat{G}`
the reverse Kaplan-Meier (``crr`` reads its censoring curve at
``ftime*(1 - 100*.Machine$double.eps)``), and SurPyval's coefficients and
likelihood reproduce a transcription of ``crr``'s code on data with such ties.
When no censoring time equals an event time the left limits are simply
:math:`\hat{G}(t)` and :math:`\hat{G}(x_i)`. (SurPyval 0.20 and earlier used
:math:`\hat{G}(t)/\hat{G}(x_i)` and so differed slightly from ``crr`` on
tied data. R's ``survival::finegray`` also evaluates
:math:`\hat{G}` just before each time, but it removes the failures at a tied
time from the censoring risk set there, so on tied data its weights can
differ slightly from ``crr``'s and SurPyval's.) The
coefficients maximise the weighted partial log-likelihood

.. math::

    \ell(\gamma) = \sum_{i:\,K_i = k} n_i \Big[ Z_i\gamma
        - \log \sum_j w_j(x_i)\, n_j\, e^{Z_j\gamma} \Big],

with :math:`n_i` the count of each row. (Tied event times are handled by
this Breslow form: each tied event sees the same weighted risk set.) SurPyval's
``FineGray`` maximises this by Newton-Raphson and estimates the baseline by
the Breslow-type increments :math:`\Delta\hat{\Lambda}_{k,0}^*(t) = d_k(t) / \sum_j w_j(t)\,
n_j\, e^{Z_j\hat{\gamma}}`. The fitted CIF is a step function, flat before
the first and after the last cause-:math:`k` event time. In time order the
weighted risk set at :math:`t` is a suffix of the rows (:math:`x_j \geq t`)
plus :math:`\hat{G}(t^-)` times a prefix of the competing failures, each
weighted :math:`1/\hat{G}(x_j^-)`, so every sum is a cumulative sum and a fit
takes time and memory linear in the number of rows (after a sort): about a
second at :math:`10^5` rows and three covariates.

**Standard errors.** The weights :math:`w_i(t)` are not known: they are
built from :math:`\hat{G}`, itself estimated from the same data. The
curvature of :math:`\ell` alone treats them as known, and treats the rows
of the weighted risk sets as independent, which they are not (a unit that
failed from a competing cause appears in every later risk set). Fine and
Gray therefore derived a *robust*, or sandwich, variance, which adds up each
unit's whole influence on the estimate: its own events and time at risk,
and what it contributes to :math:`\hat{G}`. This is the variance SurPyval
reports by default, and the one R's ``cmprsk::crr`` reports (its ``var``):
``covariance()``, ``standard_errors()``, ``p_values`` and ``summary()`` all
use it. The *model-based* variance, the inverse of the curvature of
:math:`\ell` (``crr``'s ``invinf``), is ``covariance(robust=False)``,
``standard_errors(robust=False)`` and ``summary(robust=False)``; it was the
only one before version 0.27. The robust standard errors are mostly the
smaller, but not always: on the reference data sets 17 of 22 are smaller,
and they range from 25% smaller to 17% larger than the model-based ones.

In symbols, with :math:`\hat{A} = -\partial^2 \ell / \partial\gamma\,
\partial\gamma'` the information at :math:`\hat\gamma`, the model-based
covariance is :math:`\hat{A}^{-1}` and the robust one

.. math::

    \widehat{\operatorname{var}}(\hat\gamma) = \hat{A}^{-1}
        \Big[ \sum_i n_i\, (\hat\eta_i + \hat\psi_i)
        (\hat\eta_i + \hat\psi_i)' \Big] \hat{A}^{-1} .

:math:`\hat\eta_i` is unit :math:`i`'s score residual over its time in the
weighted risk sets, with :math:`\bar{Z}(t)` the weighted mean covariate of
the risk set at :math:`t` and :math:`\delta_i = 1` for a failure from
cause :math:`k`:

.. math::

    \hat\eta_i = \delta_i \{Z_i - \bar{Z}(x_i)\}
        - \sum_{t} w_i(t)\, e^{Z_i\hat\gamma}\,
        \{Z_i - \bar{Z}(t)\}\, \Delta\hat{\Lambda}_{k,0}^*(t) .

:math:`\hat\psi_i` is the unit's part through :math:`\hat{G}`. Let
:math:`Y(u)` be the number of units with :math:`x_j \geq u`,
:math:`d^c(u)` the number censored at :math:`u`, and

.. math::

    \hat{q}(u) = \sum_{t \geq u} \Delta\hat{\Lambda}_{k,0}^*(t)
        \sum_{j:\, x_j < u,\ \text{competing}} w_j(t)\, n_j\,
        e^{Z_j\hat\gamma}\, \{Z_j - \bar{Z}(t)\},

how much of the score at the later events is carried by the units that
failed from a competing cause before :math:`u`, whose weights the censoring
at :math:`u` scales. Then

.. math::

    \hat\psi_i = \frac{\hat{q}(x_i)}{Y(x_i)}\, 1\{i \text{ censored}\}
        - \sum_{u \leq x_i} \frac{\hat{q}(u)\, d^c(u)}{Y(u)^2},

the sum over the censoring times. With no censoring :math:`\hat\psi_i = 0`
and the robust covariance is the usual sandwich of the score residuals
(Lin and Wei's, for the Cox model). SurPyval computes every term with
cumulative sums, in time linear in the rows, and reproduces ``crr``'s
``var`` to about :math:`10^{-7}` (relative) on tied, counted and uncensored
reference data. For a fit with weights ``w`` the robust covariance leaves
:math:`\hat\psi` out (see :doc:`Weighted Data`), and there is no
model-based one.

Parametric regression of each cause
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The cause-specific Cox model leaves each cause's baseline hazard
unspecified. That is its strength inside the data, and its limit outside:
the baseline is estimated only at the observed event times, so the
cumulative incidence is a step function that is not defined after the
last one. Giving every cause a *parametric* regression model instead --
a hazard :math:`h_k(t \mid Z; \theta_k)` that is a formula of time and
covariates, such as the Weibull proportional hazards model
:math:`(\beta_k/\alpha_k)(t/\alpha_k)^{\beta_k - 1} e^{Z\gamma_k}` --
makes every quantity of the model a smooth function defined at all times.

The argument of "Why the fit separates by cause" carries over with the
covariates in place: the likelihood of a unit that failed from cause
:math:`k` at :math:`x` with covariates :math:`Z` is

.. math::

    h_k(x \mid Z; \theta_k) \prod_j \exp\{-H_j(x \mid Z; \theta_j)\},

and of a censored unit the product alone. Each :math:`\theta_k` appears
in its own factor only, so the maximum-likelihood estimate of cause
:math:`k`'s parameters is the ordinary fit of its regression with every
other cause's failures treated as censored, the estimates of different
causes are asymptotically independent (their covariance is
block-diagonal), and delayed entry at :math:`t_l` divides each cause's
factor by its own :math:`\exp\{-H_k(t_l \mid Z)\}`. The cumulative
incidence at covariates :math:`Z` is then

.. math::

    \mathrm{CIF}_k(t \mid Z) = \int_0^t h_k(u \mid Z)\,
        \exp\Big\{-\sum_j H_j(u \mid Z)\Big\}\,du ,

computed as for the model without covariates, and its confidence bounds
come from the delta method over every cause's parameters, on the logit
scale.

When is it the right choice? When a prediction is needed beyond the
follow-up, or a smooth curve, a quantile or a mean life at given
covariates, and there is reason to believe a parametric shape for each
cause (wear-out as a Weibull, say). The price is that shape: inside the
data it can be checked against the cause-specific Cox model and each
cause's diagnostics; beyond the data it cannot, and the extrapolation is
only as good as the assumed hazards. As with every cause-specific model,
a covariate's effect on a cause's *hazard* is not its effect on that
cause's *incidence*, which also depends on what the covariate does to the
other causes; read incidence effects from ``cif`` at the covariate values
of interest. A parametric model of the incidence itself (a parametric
counterpart of Fine-Gray) is a different model, and is not built.

Choosing between them
~~~~~~~~~~~~~~~~~~~~~

The two models answer different questions and are complementary rather than
competing [Latouche2013cr]_:

- **"What drives the rate of this failure mode?"** — aetiology, physics of
  failure, mechanism. Use cause-specific hazards. The coefficients have the
  usual hazard-ratio meaning among units still at risk.
- **"Who is most likely to end up failing from this mode?"** — prognosis,
  risk scores, warranty or spares forecasting. Use Fine-Gray. The coefficients
  map monotonically onto the incidence.

The two coincide only in special cases (for instance, when the covariate does
not affect the competing causes at all). Two practical caveats of Fine-Gray:
the model is fitted one cause at a time, and separate Fine-Gray fits for
different causes are not constrained to be mutually consistent (their CIFs can
sum to more than one); and the sub-distribution hazard itself has no direct
physical meaning, so interpret the model through its CIFs. In SurPyval,
``CompetingRisksProportionalHazards`` with ``model="Fine-Gray"`` fits the
Fine-Gray model for every cause at once.

Comparing incidence across groups: Gray's test
----------------------------------------------

The log-rank test compares survival curves; its competing-risks analogue is
**Gray's test** [Gray1988cr]_, which compares the *cumulative incidence
functions* of a chosen cause across groups. The distinction matters. A
cause-specific log-rank compares the cause-specific *hazards* — the
instantaneous rate of the cause among those still at risk — whereas Gray's
test compares the CIFs themselves, i.e. the actual *incidence* of the cause in
a population that is also being depleted by the competing causes.

Gray's test achieves this by modifying the risk set. Instead of removing
subjects who fail from a competing cause (as a cause-specific analysis would),
it keeps them in the **subdistribution risk set**, which Gray estimates within
each group :math:`g` as

.. math::

    R_g(t) = \frac{Y_g(t)\,\{1 - \hat{F}_g(t^-)\}}{\hat{S}_g(t^-)},

with :math:`Y_g` the number at risk in the group, :math:`\hat{F}_g` its
Aalen-Johansen CIF of the cause and :math:`\hat{S}_g` its all-cause
Kaplan-Meier survival. Since :math:`Y_g(t)/\hat{S}_g(t^-)` estimates the
group's size times its probability of still being uncensored, this is the
inverse-probability-of-censoring weighted risk set of the Fine-Gray model
(below), with a censoring distribution estimated separately in every group:
subjects who have already failed from a competing cause continue to count —
with a weight that decays as the group's censoring accrues — which is
precisely what makes the comparison one of incidence rather than of
instantaneous rate. Under the null hypothesis of equal CIFs the resulting
statistic is approximately :math:`\chi^2` distributed with :math:`G - 1`
degrees of freedom for :math:`G` groups. Reach for it when the question is
"how many fail of this cause", and for the cause-specific log-rank when the
question is "how fast".

The statistic
~~~~~~~~~~~~~

SurPyval computes Gray's statistic [Gray1988cr]_. At each distinct time
:math:`\tau` at which the cause of interest occurs, let :math:`R = \sum_g
R_g`, :math:`d_g(\tau)` be the number of cause-of-interest events in group
:math:`g` and :math:`d = \sum_g d_g`. Under the null hypothesis that every
group has the same CIF, the events should be shared out in proportion to the
subdistribution risk sets, so the test accumulates observed-minus-expected
counts

.. math::

    U_g = \sum_\tau W(\tau)\Big[d_g(\tau) - d(\tau)\frac{R_g(\tau)}{R(\tau)}\Big].

Its variance is not the hypergeometric variance of an ordinary log-rank test:
the risk sets :math:`R_g` are themselves estimates, built from each group's
incidence and survival, so failures from the *competing* causes add
variability too. Gray linearises :math:`U` in each group's counting-process
martingales, of the cause and of the competing causes, under the null
hypothesis. With :math:`n_g(\tau) = Y_g(\tau)/\hat{S}_g(\tau^-)` (the group
size times its censoring survival), :math:`n = \sum_g n_g`, and
:math:`\hat{F}^0` the pooled CIF of the cause, which steps by
:math:`d(\tau)/n(\tau)`, this gives

.. math::

    V_{gh} = \sum_r \sum_u \Big[A_{gr}(u)\,A_{hr}(u)\,w_r(u)
             + B_{gr}(u)\,B_{hr}(u)\,w^{c}_r(u)\Big],

.. math::

    A_{gr}(u) &= a_{gr}(u) + \Big(1 - \frac{1 - \hat{F}^0(u)}{\hat{S}_r(u)}\Big)
                Q_{gr}(u), \qquad
    B_{gr}(u) = \frac{1 - \hat{F}^0(u)}{\hat{S}_r(u)}\,Q_{gr}(u), \\
    Q_{gr}(u) &= \sum_{\tau > u} a_{gr}(\tau)\,
                 \frac{d(\tau)/n(\tau)}{1 - \hat{F}^0(\tau^-)}, \qquad
    a_{gr}(\tau) = W(\tau)\,n_g(\tau)\Big[\delta_{gr}
                 - \frac{n_r(\tau)}{n(\tau)}\Big],

where the martingale variances are the failures from the cause that group
:math:`r` is expected to have under the null hypothesis,
:math:`w_r(u) = d(u)/\{n(u)\,n_r(u)\}`, and those it had from the competing
causes, :math:`w^c_r(u) = d^c_r(u)\,\{\hat{S}_r(u^-)/Y_r(u)\}^2`, each times
a correction for tied failures (:math:`1 - (d - 1)/(n \hat{S}_r(u^-) - 1)` and
:math:`1 - (d^c_r - 1)/(Y_r - 1)`). Dropping one group to make :math:`V`
invertible, the statistic :math:`U^{\top} V^{-1} U` is referred to a
:math:`\chi^2` distribution with (number of groups :math:`- 1`) degrees of
freedom. The weight :math:`W(\tau) = \{1 - \hat{F}^0(\tau^-)\}^{\rho}`; the
default :math:`\rho = 0` (every event time weighted equally) is the standard
test, and :math:`\rho > 0` down-weights late event times, making the test
more sensitive to differences in early incidence.

This is the test R's ``cmprsk::cuminc`` computes, step for step: SurPyval's
statistic agrees with ``cuminc``'s to rounding, with ties and for any
:math:`\rho`. The subdistribution risk set :math:`R_g(t)` is formed from
the number at risk at :math:`t` and the survival just before :math:`t`, so
a censoring tied with a failure counts after it, the same ordering as the
Fine-Gray weights above. Because every group's risk set carries its own
censoring estimate, the test does not need the groups to be censored alike;
the how-to page checks its size by simulation, with groups censored very
differently.

A useful way to see the difference from a cause-specific log-rank: imagine two
groups with *identical* cause-1 hazards but a much larger cause-2 hazard in the
second group. The cause-specific log-rank for cause 1 sees no difference (the
rates are equal), while Gray's test correctly reports that far fewer units in
the second group ever fail from cause 1. Both answers are right; they answer
different questions. The how-to page runs exactly this experiment.

For worked examples of estimating cumulative incidence functions, fitting the
Fine-Gray and cause-specific proportional hazards models, and comparing groups
with Gray's test, see the :doc:`Competing Risks SurPyval Modelling` page. For
*repeated* events with several failure modes (the recurrent-events analogue of
competing risks) see :doc:`Recurrent Event Analysis`.


Further Reading
---------------

- Prentice, R. L., Kalbfleisch, J. D., Peterson, A. V., Flournoy, N.,
  Farewell, V. T., & Breslow, N. E. (1978). The analysis of failure times in
  the presence of competing risks. *Biometrics*, 34(4), 541–554.
- Gray, R. J. (1988). A class of K-sample tests for comparing the cumulative
  incidence of a competing risk. *The Annals of Statistics*, 16(3), 1141–1154.
- Fine, J. P., & Gray, R. J. (1999). A proportional hazards model for the
  subdistribution of a competing risk. *JASA*, 94(446), 496–509.
- Pintilie, M. (2006). *Competing Risks: A Practical Perspective*. Wiley.
- Putter, H., Fiocco, M., & Geskus, R. B. (2007). Tutorial in biostatistics:
  competing risks and multi-state models. *Statistics in Medicine*, 26(11),
  2389–2430. An accessible introduction to cause-specific hazards, the CIF and
  the Aalen-Johansen estimator.

.. [Hudgens2001cr] Hudgens, M. G., Satten, G. A., & Longini, I. M. (2001).
   Nonparametric maximum likelihood estimation for competing risks survival
   data subject to interval censoring and truncation. *Biometrics*, 57,
   74-80.

.. [Turnbull1976cr] Turnbull, B. W. (1976). The empirical distribution
   function with arbitrarily grouped, censored and truncated data.
   *Journal of the Royal Statistical Society B*, 38, 290-295.

.. [Tsiatis1975cr] Tsiatis, A. (1975). A nonidentifiability aspect of the
   problem of competing risks. *Proceedings of the National Academy of
   Sciences*, 72(1), 20–22.

.. [AalenJohansen1978cr] Aalen, O. O., & Johansen, S. (1978). An empirical
   transition matrix for non-homogeneous Markov chains based on censored
   observations. *Scandinavian Journal of Statistics*, 5(3), 141–150.

.. [Aalen1978cr] Aalen, O. (1978). Nonparametric estimation of partial
   transition probabilities in multiple decrement models. *The Annals of
   Statistics*, 6(3), 534–545.

.. [Choudhury2002cr] Choudhury, J. B. (2002). Non-parametric confidence
   interval estimation for competing risks analysis: application to
   contraceptive data. *Statistics in Medicine*, 21(8), 1129–1144.

.. [FineGray1999cr] Fine, J. P., & Gray, R. J. (1999). A proportional hazards
   model for the subdistribution of a competing risk. *Journal of the American
   Statistical Association*, 94(446), 496–509.

.. [Geskus2011cr] Geskus, R. B. (2011). Cause-specific cumulative incidence
   estimation and the Fine and Gray model under both left truncation and
   right censoring. *Biometrics*, 67(1), 39–49.

.. [Gray1988cr] Gray, R. J. (1988). A class of K-sample tests for comparing the
   cumulative incidence of a competing risk. *The Annals of Statistics*,
   16(3), 1141–1154.

.. [Latouche2013cr] Latouche, A., Allignol, A., Beyersmann, J., Labopin, M., &
   Fine, J. P. (2013). A competing risks analysis should report results on all
   cause-specific hazards and cumulative incidence functions. *Journal of
   Clinical Epidemiology*, 66(6), 648–653.
