Design Principles
=================

These are the rules every part of SurPyval keeps, whichever model you use.
They exist so that what you learn about one model holds for the others, and
so that a contributor or reviewer can check a change against a fixed list
rather than against memory. :doc:`Conventions` gives the details of several
of them (the data format, missing values, seeds, saving and loading).

A principle is only as good as its check, so each one names the tests that
enforce it. Most are **properties**: general statements checked for every
registered model by the conformance suite (``surpyval/tests/conformance``,
see :doc:`Contributing`), or on generated data by the property-based tests
(``surpyval/tests/properties``). Where a model is known to break a
principle, the test marks it as a strict expected failure naming the issue
that tracks the fix, so the suite stays green and turns red the day the fix
lands.

Each principle is marked **checked** (every model it applies to is tested),
**partly checked** (tested for some models or some cases; the gap is named),
or **judgement** (a matter of review that no test can fully decide).

Inputs
------

1. **One data model.** Every fitter reads data through the same letters
   with the same meanings (:doc:`Data Model`): the time ``x`` (or a range
   ``xl``, ``xr``), the censoring flag ``c`` (0 observed, 1 right, -1 left,
   2 interval), the count ``n``, the truncation window ``t`` (``tl``,
   ``tr``), the unit ``i``, the event type or state entered ``e``, the state
   ``s``, the terminal flag ``a``, the measurements ``m``, the covariates
   ``Z`` and the weights ``w``. Intervals are :math:`(l, r]` and truncation
   windows :math:`(t_l, t_r]`. Every fitter's ``fit`` takes a
   ``SurpyvalData`` holding them, and the data is checked once, when it is
   built: a row giving both ``x`` and a range is left out with a warning
   naming it, and a row with no time, a unit's rows out of order or
   overlapping, and a row after the unit's terminal event are refused. A
   model takes the letters it can use and refuses the rest, naming the
   model that takes them; it never drops part of the data silently.

   *Checked* by ``conformance/test_data_forms.py``, for every registered
   model: its fixture is refitted with each letter and each censoring code it
   does not hold, one at a time (a row right, left or interval censored, the
   interval as a pair and as ``xl`` and ``xr``, which every fit that takes one
   takes both ways, counts, ``tl``, ``tr``, ``t``, weights, event types, unit
   ids, states, terminal flags, covariates, and the hazard ratio ``hr`` and
   the threshold ``offset`` where a fit has them). The fit must use it, giving
   another model than without it, or raise a ``ValueError`` that names the
   letter and a model that takes it, which the check makes sure that it does.
   ``fit(data)`` and ``fit_from_df`` are given the same and must do as ``fit``
   does. Where the same model is the right answer, or no model takes the data,
   the case is listed with its reason. Which model takes what is one table,
   ``surpyval/utils/ways_out.py``, that every refusal reads. Not checked: the
   letters under the options of a fit (``how="MPS"``) and by the other ways of
   fitting (``fit_tvc``, a formula). The property tests generate data in every
   form (mixed censoring, ties, counts, truncation, tiny
   samples) for the univariate, regression and recurrent fitters, and the
   reference tests check the conventions against R.
   ``conformance/test_fit_paths.py`` checks that
   every registered model's ``fit(data)`` gives the fit of its arrays, and
   ``utils/test_exact_or_range.py``, ``utils/test_terminal_flag.py``,
   ``utils/test_surpyval_data_states.py`` and ``utils/test_measurements.py``
   check the data's own rules.

2. **Invalid input raises a** ``ValueError`` **that names the argument and
   says how to fix it** -- never a ``TypeError``, an ``IndexError`` or a
   silently wrong answer.

   *Checked* by ``conformance/test_invalid_input.py``, for every
   registered model: its fixture is refitted with one argument made
   invalid at a time (an array of the wrong length, an empty data set, a
   censoring code that does not exist, a negative, zero or fractional
   count, a time that is not a number, missing, infinite, below the
   support or an interval the wrong way round, ``tl >= x``, ``tr < x``,
   ``tl >= tr``, a covariate that is not finite where rows cannot be
   dropped, a value no option takes), and its fitted model is called
   with a level outside (0, 1) on each uncertainty method, a query that
   is not numbers, covariate rows of the wrong shape and a cause it does
   not have. Each must raise a ``ValueError`` whose message names the
   argument. The inputs are derived from the registry, so a model is
   covered by being registered; an input that is valid for a model is
   listed with its reason (``EXEMPT``), and a refusal still missing is a
   strict expected failure (``KNOWN``). A keyword argument a fit does
   not have is Python's own ``TypeError`` naming it, which the check
   accepts: what it fails is a fit that swallows the keyword.
   ``properties/test_validation.py`` generates invalid data for the
   univariate, Cox, competing-risks and recurrent fitters.

   A question a model has no answer to is refused the same way.
   ``conformance/test_missing_bounds.py`` asks every registered model for
   the bounds it lacks (``cb``, ``param_cb``, ``quantile_cb``,
   ``mean_cb``, and any that another model has of a quantity this one has
   too): each is named, with the reason and what to use, and what it says
   to use has to be there (the list is ``surpyval/utils/ways_out.py``).
   ``conformance/test_missing_fit_bayes.py`` does it for the ``fit_bayes``
   of every public fitter, and ``test_not_available.py`` finds a refusal
   that is a ``NotImplementedError`` alone. Not checked:
   the alternate ways of fitting (``fit_from_df``, a formula,
   ``fit_tvc``), whose own tests refuse their inputs; that a message
   says how to fix the input (it is read in review); and ``method=`` on
   a bound method, which ``conformance/test_options.py`` checks.

3. **Missing values.** ``nan`` in, ``nan`` out at prediction. At fit, a row
   with a missing value is dropped with one warning where rows are
   independent, and refused where a row is part of one unit (a recurrent
   item, a degradation path). A probability outside [0, 1] given to any
   ``qf`` gives ``nan`` there, with one warning.

   *Checked* by ``conformance/test_missing.py`` (``qf_outside`` for
   ``qf``, #611).

4. **Order doesn't matter.** The order of the data rows never changes a fit,
   and permuting a query permutes the result. The one order the data keeps
   is within a unit: a unit's own rows are a history, given in time order,
   and rows out of order are refused, never reordered.

   *Checked* by ``conformance/test_metamorphic.py`` and
   ``conformance/test_vectorisation.py``, and on generated data by the
   property tests.

5. **Counts equal repetition.** ``n = k`` gives the same answer as ``k``
   identical rows. Weights ``w`` are not counts: multiplying every weight
   by a constant changes nothing, estimates or intervals, and a weighted
   fit's variance is the robust one (:doc:`Weighted Data`); with weights,
   ``n = k`` still equals ``k`` identical rows of the same weight.

   *Checked* by ``conformance/test_metamorphic.py``, and for weights by
   ``conformance/test_weights.py``, for every fitter that takes ``w``.

6. **Units don't matter.** Rescaling time rescales the answer and nothing
   else. Nor does a covariate's origin: with ``center=True`` every
   regression gives the same model when a constant is added to a
   covariate, and so do the defaults of Cox, Fine-Gray and the families
   whose baseline maps exactly between origins. Nor does a covariate's
   scale: multiplying a column by a constant divides its coefficient by it
   and leaves the maximised likelihood and every prediction as they were,
   whatever the covariate's scale (``1/T`` in kelvin is about 0.003).

   *Checked* by ``conformance/test_metamorphic.py``
   (``test_covariate_origin*``, and ``test_covariate_scale*`` with a
   column multiplied by 1/731, 731 and 1e-6, by ``fit`` and by
   ``fit_tvc``) and ``test_maximum.py``'s small- and large-scale (x1e4)
   fits (#577, #612). ``rescale_time``, which moves a fitted model to
   another unit or clock without refitting, is checked against the refit
   (predictions, covariance, bounds and likelihood) for every registered
   distribution and mixture by ``conformance/test_rescale_time.py``. One family is excepted:
   the Beta4's likelihood is unbounded, so its maximum-likelihood fit can
   depend on the units, and warns when it does; its MPS fit does not
   (#385).

Outputs
-------

7. **Shape in, shape out.** A scalar query gives a numpy scalar, a 1-D or
   2-D query a result of its shape, and an empty query an empty result of
   its shape; a two-sided confidence bound adds a last ``[lower, upper]``
   axis. With covariates the shape is that of the times, rows and times
   paired: one row for every time, or one time for every row; other
   counts raise. ``grid=True`` on the Cox and parametric regression
   functions, and on the survival tree and forest, gives the row-by-time
   grid, ``(n_rows,) + x.shape``.
   ``surpyval.utils.shapes`` applies the rule at every model's public
   methods.

   *Checked* by ``conformance/test_vectorisation.py`` and ``cb_shape`` in
   ``conformance/test_options.py``, for every registered model, and for
   the time-varying ``sf_tvc`` by ``conformance/test_tvc.py``.

8. **The functions of a model agree with each other.**
   :math:`S + F = 1`, :math:`H = -\log S`, :math:`f = h S`, ``qf`` inverts
   ``ff``, and the causes' cumulative incidences sum to :math:`1 - S`.

   *Checked* by ``conformance/test_identities.py``.

9. **Valid and accurate values.** Survival stays in :math:`[0, 1]` and
   never increases; cumulative quantities never decrease. The documented
   exception is the parametric additive hazards models, whose survival can
   exceed 1 where :math:`h_0 + \beta'Z < 0` (#376), and the multi-state
   models with such a transition, whose probabilities can be below 0 or above
   1 there: predictions at such times are ``nan``. The Lin-Ying model
   predicts with the running maximum of its estimate. The other is net
   survival (``RelativeSurvival``), a difference of hazards rather than a
   probability: it rises, and can exceed 1, where fewer units fail than
   the population rates expect, and is reported as it is. A distribution's
   functions are accurate to double
   precision wherever the value is representable, in the tails and at
   extreme parameters too.

   *Checked* by ``conformance/test_bounds.py``, and for accuracy by
   ``reference/test_tails.py`` against 50-digit mpmath values, for every
   distribution with a closed form.

10. **Covariate rows are independent.** Evaluating rows together gives the
    same as evaluating them one at a time.

    *Checked* by ``conformance/test_vectorisation.py``.

11. **Behaviour outside the data is defined and documented.** A parametric
    model is defined everywhere by its formula. An estimate with no formula
    for its shape -- a step estimate, a semi-parametric baseline -- starts
    at its initial value before the first time (survival 1, everything
    cumulative 0; at time 0 for the additive hazards model, whose
    covariate effect acts from time 0), and after the last time either
    holds its last value
    (the single-event estimates) or is ``nan`` (the recurrent mean
    cumulative functions), the same for all of a model's functions. A
    step-baseline Cox model's ``hf``, the baseline's increment, is 0
    strictly after the last time, where ``Hf`` is flat (#1623).
    ``set_support(lower, upper)`` gives a non-parametric estimate an explicit
    support: its start value from ``lower`` to the first time, its last
    value held up to ``upper``, and ``nan`` outside, for every function,
    ``interp`` and confidence bound.

    *Checked* by ``conformance/test_outside_data.py``, which also sets
    bounds on every non-parametric estimate, requires each to have
    ``set_support``, and requires every bound to be ``nan`` outside the
    data when none is set; and for time-varying covariates by
    ``conformance/test_tvc.py``, for a path that starts before 0, at 0 or
    later, and for queries at 0 and below.

Estimation
----------

12. **A fit returns what it claims:** the optimum of its stated estimator.
    If the estimator has no optimum on the data, the fit refuses or warns;
    it never returns a silent degenerate answer. Where the data do not
    determine a coefficient -- a covariate column that is constant where
    the model has an intercept or is one of the covariates about their means
    (``center=True``), or a combination of the others -- the fit
    says so: the coefficient is ``nan`` and listed in ``aliased``, with
    one warning naming the column, rather than an arbitrary value.

    *Partly checked.* The property tests check that parametric fits, on
    generated data with every kind of censoring and truncation, are local
    optima of a likelihood the test computes itself from the fitted
    model's functions (``properties/test_parametric.py``), and the
    reference tests compare fits with R, lifelines and scikit-survival;
    ``calibration/test_refit_registry.py`` refits every registered model
    to data drawn from itself (on demand, ``--run-calibration``). Data
    whose likelihood has no finite maximum are refused before the search
    wherever a proven test on the data can tell, and only on a proof: a
    plain univariate MLE of the main families is refused where one failure
    time explains every row (intervals that only touch, such as (1, 3] and
    (3, 5], among them), or where the rows are all left or right censored
    and the chance of failure does not rise with age, or where the
    likelihood does not rise from the simpler law that a family tends to
    (an InverseGaussian with an infinite mean, a NegativeBinomial that is
    a Poisson) and that settles it
    (``univariate/parametric/test_maximum_exists.py`` and
    ``test_maximum_exists_edges.py``, against a direct search on every
    small case); one to truncated data where the rows and their windows
    prove it (``test_truncated_maximum.py`` there, against a direct search
    too). The parametric proportional hazards, proportional
    odds and accelerated failure time regressions refuse data proven to
    have none before they search: a direction of the parameters that lowers
    no unit's likelihood and raises one, checked on every row in exact
    arithmetic (``univariate/regression/test_refused_no_maximum.py``
    compares it with every direction there can be on small samples), and
    so do the accelerated life models whose log life (or life) is a sum of
    terms (``univariate/regression/test_accelerated_life_no_maximum.py``);
    those fitted to units seen through windows under a Weibull, Gumbel,
    LogNormal or Normal law also where the law can spread out without end
    and it is proven that no law of the family is better
    (``univariate/regression/test_windowed_maximum.py``, against a direct
    search);
    the frailty, distributional, cure, zero-inflated, excess hazard, joint
    and time-varying accelerated failure time ones refuse covariates that
    separate the units, by the same check, and so do the competing-risks
    regressions fitted over every cause together, a cause at a time
    (``univariate/competing_risks/test_causes_no_maximum.py``). The cure and
    zero-inflated ones also refuse a latency that the covariates let tighten
    around every
    failure age, a cure model of units that all failed, and, where it can be
    proven, a follow-up too short to show units that never fail (that one
    after the search, whose answer the proof starts from;
    ``univariate/regression/test_proven_share_regressions.py``). The growth and
    repairable-system models refuse data on which the fitting method asked
    for is proven to have no best fit, before the search, each method by a
    test of its own (``recurrent/test_no_best_fit.py``: every small event
    history, against a likelihood and a squared error the test computes
    itself). Where no test tells, the fit runs, and warns if it is no
    better than a limit that its family does not reach: a univariate fit to
    data that bound no failure from one side, or to truncated data below a
    law that the family only tends to, and the regression, frailty,
    Fine-Gray, copula, mixture and degradation fits warn "No finite
    maximum" (#392; ``test_no_finite_maximum.py``).
    ``conformance/test_aliasing.py`` refits every registered model
    that has coefficients with a repeated covariate column, and with a
    constant one where it has an intercept, and requires the aliasing and
    otherwise the fit without the column; the time-varying fits are
    checked in ``univariate/regression/test_aliasing.py``, and those with
    ``center=True`` in ``test_centred_aliasing.py`` beside it. The
    derivatives a fit takes -- the gradient and Hessian with which it
    searches, verifies its maximum and computes its covariance -- agree
    with finite differences at the fit, for every registered model that
    takes them (``conformance/test_derivatives.py``, #562).

    A share or an offset whose best value is the end of its range is
    returned exactly there, not where the search stopped short of it
    (``univariate/parametric/test_ends_of_the_range.py``). So is a panel
    multi-state model's intensity or probability of 0, a maximum at the end
    of the range and not a parameter that runs off
    (``multistate/test_panel_at_an_end.py``).

13. **Failure is never silent.** An optimiser that does not converge warns,
    and a fit never quietly returns its starting values.

    *Checked* by ``conformance/test_convergence.py``: every iterative fit
    is starved (an iteration limit of 1, a start a million times the
    answer, or data with no maximum) and must warn, raise, or still reach
    the maximum; a closed-form or exact estimator is excluded, with the
    reason. A fit accepts an optimiser's answer only when it is a
    verified maximum (zero gradient, positive-definite Hessian), and a fit
    given ``init`` is also started from the default start. A likelihood
    with no finite maximum is refused where that is proven from the data,
    and otherwise warns so (#392), whatever the model (:doc:`Proof Record`
    states what the data need, and ``conformance/test_proof_record.py`` fits
    data on both sides of each condition). A Wald bound of a
    fit with none is ``nan``, with one warning, unless what it bounds does
    not depend on what ran off (``utils/wald_maximum.py``;
    ``test_wald_without_maximum.py`` compares those that stay with the fit
    of the data that are left). And by
    ``conformance/test_maximum.py``: every maximum-likelihood fit in the
    registry -- the univariate distributions, mixtures, the parametric and
    semi-parametric regressions, frailty, competing-risks, recurrence and
    copula models, and the degradation process and destructive models --
    records what it reached as its model's ``maximum``
    (``"verified"``, ``"not proven"``, ``"unverified"`` or ``"no finite
    maximum"``, or
    ``"local maximum"`` for an additive hazards fit, an offset fit, a
    mixture, a change point at an estimated time or a distributional
    regression on a likelihood with no highest point and for a distribution, an ``ExpoWeibull`` say, that a
    limit of its family fits better than), warns
    exactly when it did not reach a maximum, its fixture's fit, its
    starved fit and its time-varying-covariate fit alike; and a fit that
    says it is at a maximum passes an independent check at the reported parameters (the
    gradient of the model's own likelihood ~0 and its Hessian positive
    definite, a parameter on a boundary of its space held out where the
    likelihood does not rise off it, and a refit from off it finding
    nothing higher, #579). A fit whose maximum is on the boundary of its
    model's support, where no gradient is zero, records the observation
    that holds it there as ``model.held_at`` and warns; ``maximum`` says
    what is known of it all the same, a constrained search there finds
    nothing higher, and code that needs a stationary point asks
    ``no_maximum.ordinary_maximum``. "Zero gradient" has one tolerance
    everywhere, ``OPTIMUM_GTOL = 1e-4`` (``univariate/parametric/fitters``): each
    component of the gradient of the negative log-likelihood in the
    scale the check works in (the search's, for a univariate fit; for
    a likelihood not written for autograd, ``verified_maximum``'s: the
    log of the distance from a one-sided bound, the logit between two),
    times ``max(|u|, floor)`` for that component ``u`` (a floor of 1 by
    default, a covariate's unit for a regression coefficient) and
    divided by the number of observations ``n`` (of events, for a
    partial likelihood), is below it. To second order a point whose
    statistic is ``s`` is ``n s^2 / (2h)`` below the maximum in
    log-likelihood, ``h`` the curvature per observation in the same
    scaled units, so a point that passes is within ``n * gtol^2 /
    (2h)``: of order ``n * 1e-8`` where ``h`` is of order one, more for
    a weakly identified parameter. A parametric regression is held to a
    figure in log-likelihood as well, the same for any number of rows: Newton's
    method takes its answer on to the maximum, and it passes only where what
    that method says is left to gain is at most 1e-6, or the rounding of the
    log-likelihood where that is more, as it is from tens of millions of rows
    (``gain_tol``, ``univariate/regression/_fit_skeleton.py``; *checked* by
    ``univariate/regression/test_one_figure.py``). That is all that passing
    the checks says, to that tolerance and not to the last digit of the
    parameters (#1702), and on its own it is called ``"not proven"``.

    ``"Verified"`` claims more, and only with a *proof*: no parameter
    values, near or far, have a log-likelihood more than 1e-6 above the
    fit's. There is one where the log-likelihood is concave (or, for the
    Normal and LogNormal with late starts, has one peak): for most of
    the two-parameter families, for eleven parametric regressions, for most
    accelerated life models, for the Royston-Parmar splines, for most cure
    and zero-inflated regressions, for ``Distributional`` with covariates
    on the life alone, for ``CoxPH``, its case-cohort fits and ``FineGray``, for
    ``BinomialRegression`` and ``DiscreteTimeRegression`` and for the
    ``CrowAMSAA``, ``Duane``, ``CoxLewis`` and constant
    intensities, on the data listed in :doc:`Proof Record`, by the
    arguments under "Proof of the maximum" in :doc:`Parametric Estimation`. A fit with zeros or a limited share has a
    proof of its own there, though its log-likelihood is not concave
    (``fitters/share_proof.py``), and one without it is ``"not proven"``.
    The most the fit can be short by is kept as ``model.maximum_gap``
    (``None`` where there is no proof, 0 for a formula's answer). With
    weights ``w`` the 1e-6 is asked with the weights at a mean of 1, so that
    all of them times 100 gives the same word, and the ``maximum_gap`` is in
    the units of ``neg_ll()``, with the weights as given (*checked* by
    ``utils/test_weights.py``). Where the
    log-likelihood is concave, a distribution, a life regression or a
    ``CoxPH`` without a proof is ``"unverified"`` whatever its gradient
    (the others, an additive hazards fit and a Normal or LogNormal with
    late starts and running units among them, are ``"not proven"``), and a
    fit with one is never ``"no finite maximum"``. *Checked* by
    ``univariate/parametric/test_proven_maximum.py`` (a proof exactly where
    a maximum exists, on random small samples of the seven main families;
    no independent search above a ceiling; three answers enclosed in
    interval arithmetic; every listed likelihood concave in its
    coordinates), by ``univariate/parametric/test_one_peak.py``, by
    ``univariate/parametric/test_share_proof.py`` for
    zeros and a limited share (no independent search, and no random member,
    above a ceiling), and for the regressions by
    ``univariate/regression/test_proven_maximum_regression.py``,
    ``univariate/regression/test_proven_accelerated_life.py``,
    ``univariate/regression/test_proven_spline_and_rate.py``,
    ``univariate/regression/test_weighted_partial_proofs.py``,
    ``univariate/regression/test_additive_edge_record.py`` (additive
    hazards, on the boundary of the support too) and
    ``univariate/test_proven_glm.py``, and for the intensities by
    ``utils/test_intensity_proof.py``; and
    ``conformance/test_maximum.py`` checks of every registered model that
    it says ``"verified"`` exactly where it has a ``maximum_gap``. Every
    other fit that passes the checks is ``"not proven"`` by default: a
    higher peak elsewhere, or a likelihood that has none, can pass them.
    A new claim is called proven only where Lean has checked the theorem
    that it rests on; older ones that rest on a proof in words keep the
    word while they are put into Lean (``conformance/test_proof_record.py``,
    ``conformance/waiting_for_lean.toml``).
    The word changes nothing else: bounds, tests and ``fit_best`` treat it
    as ``"verified"``. Whether there is a maximum at all is a separate
    question, answered by ``model.maximum_exists`` (*checked* by
    ``conformance/test_maximum.py``: ``True`` wherever the fit is
    ``"verified"``, and no proof there that there is none), and what is
    known of each model, by which theorem, is in one record (*checked* by
    ``conformance/test_proof_record.py`` against what the fits say).

    A search's own report that it succeeded is not evidence. *Checked* by
    ``conformance/test_stopped_searches.py``: every scipy search of every
    registered fit is stopped after one step and says that it succeeded, and
    the fit has to find its answer wanting, or put it right. It says ``"no
    finite maximum"`` only from where a search came to rest or the
    likelihood is seen to rise on; and an offset fit, only where no offset
    fits better than the limit of its family.

14. **Entry points agree.** ``fit``, ``fit_from_df``, a formula,
    ``from_params`` and ``fit_tvc`` give the same model for the same data.

    *Checked* by ``conformance/test_fit_paths.py``, and for a regression
    model's attributes (every builder, ``from_dict`` included, gives the
    same declared attributes) by ``conformance/test_attributes.py``.

15. **Defaults are the statistically best standard choice, and the same
    everywhere.** For example, every Cox fit defaults to Efron's tie
    handling, which is far less biased than Breslow's.

    The first half is *judgement*, informed by the calibration studies and
    the literature. The second half is *checked* by
    ``conformance/test_defaults.py``: every entry point of a fitter gives
    a shared argument the same default, and the tie-handling default is
    the same across the Cox-based models.

16. **Conventions follow the established references** -- R's
    ``survival``, ``cmprsk`` and ``pec``, lifelines, scikit-survival --
    unless there is a documented reason to differ.

    *Checked* by ``surpyval/tests/reference``, which compares results with
    values those packages computed (regenerated by
    ``scripts/reference/regenerate.sh``).

Uncertainty
-----------

17. **Intervals achieve their stated coverage, and tests their stated
    size.**

    *Partly checked* by the calibration studies
    (``surpyval/tests/calibration``, run on demand), which cover the main
    parametric (every bound of the plain distributions by Wald, most by
    likelihood ratio and a few by bootstrap, in
    ``test_coverage_plain_families.py``, which lists what it leaves out;
    the Gamma's and LogNormal's by all three, the bootstrap on all but
    interval-censored data (which the parametric bootstrap it was written
    for refused; the case bootstrap that replaced it takes them), in
    ``test_coverage_gamma_lognormal.py``;
    the likelihood-ratio bounds of offset, limited-failure and
    zero-inflated models, with ``lfp_p`` on its edge),
    non-parametric, Cox, regression, degradation and recurrent bounds and
    the hypothesis tests, not every model. :doc:`Coverage Map` lists which
    declared bounds have a study, and ``test_coverage_map.py`` fails for
    one that has neither a study nor a place on the list of those that do
    not (``surpyval/tests/calibration/coverage_exemptions.json``).

18. **Intervals behave consistently.** Bounds contain the estimate and stay
    in the valid range; a one-sided bound is the matching end of the
    two-sided bound; a higher confidence level gives a wider interval.

    *Checked* by ``conformance/test_options.py``, over every uncertainty
    method, confidence level and option of every registered model.

Behaviour and API
-----------------

19. **One seed rule.** Every method that draws takes ``random_state``.
    ``None`` draws from numpy's global generator, so ``np.random.seed``
    reproduces it; an explicit seed gets its own stream and leaves the
    global one alone.

    *Checked* by ``conformance/test_seeds.py``, for every registered model
    that draws.

20. **Saving and loading.** Every model round-trips through strict JSON with
    identical predictions, stamped with the oldest schema version that can
    read it, and through ``pickle``, which process pools and the packages
    built on SurPyval use to move a fitted model between processes.

    *Checked* by ``conformance/test_serialisation.py``,
    ``conformance/test_pickle.py`` (#573) and
    ``properties/test_serialisation.py``, and for tuple and mixed
    ``str`` / ``int`` cause labels by ``conformance/test_labels.py``.

21. **Consistent names.** The same option has the same name, meaning and
    default everywhere (``alpha_ci``, ``bound``, ``on``, ``interp``,
    ``Z``, ``random_state``, ``n_boot``, ``tie_method``, ``event``, and
    ``x`` for the times and ``p`` for a quantile's probability), and so
    does the same attribute: every model's fitted values are ``params``,
    named entry by entry by the attribute ``parameter_names``, and every
    model with ``covariance()`` has ``standard_errors()``, the square roots
    of its diagonal; a regression coefficient is named by its covariate's
    column, else ``coef_j``, and the limited-failure proportion is
    ``lfp_p``. Every
    DataFrame entry point (``fit_from_df``, ``fit_tvc_from_df``,
    ``fit_tvc_timeline_from_df``) names a column argument after the ``fit``
    argument it fills with a ``_col`` suffix, ``_cols`` for a list of
    columns: ``x_col``, ``c_col``, ``n_col``, ``xl_col``, ``xr_col``,
    ``tl_col``, ``tr_col``, ``i_col``, ``e_col``, ``y_col``, ``Z_cols``.
    When a name changes, the old one keeps working for one release with a
    ``DeprecationWarning`` naming the new one.

    The quantities a model comparison reads -- ``aic``, ``bic``,
    ``neg_ll``, ``log_likelihood``, ``covariance`` -- are the same kind
    (a method or a value) on every model, and every full-likelihood fit
    offers ``aic`` and ``bic``.

    *Checked* by ``conformance/test_options.py``,
    ``conformance/test_params.py``, ``conformance/test_comparison.py``
    (standard errors, #613), ``conformance/test_repr.py`` (every fitter
    prints what it is, #614), for the column names,
    ``conformance/test_fit_paths.py``, and for the comparison quantities
    ``conformance/test_comparison.py`` and ``conformance/test_surface.py``
    (#572; the degradation process models, ``DestructiveDegradation``
    and ``CauseSpecificNHPP`` have them since #711). A fit with weights
    ``w`` maximises a pseudo-likelihood, not a full likelihood: its
    ``aic``, ``bic`` and ``aic_c`` refuse, saying so.

22. **Warnings and errors.** One warning per problem, with counts, saying
    what happened and what to do about it. No raw numpy warning escapes
    from package code.

    *Checked* by ``conformance/test_warnings.py``, which fails for any raw
    numerical warning raised inside SurPyval while fitting or predicting
    with a registered model.

23. **Documentation.** Every public item is documented with a runnable
    example, and every number quoted in the prose is checked.

    *Checked* for what exists: the documentation build runs every example
    and the hidden checks of the quoted numbers (see :doc:`Contributing`),
    and the docstring examples run as tests. *Checked* for completeness
    by ``conformance/test_documentation.py``: every public item has a
    docstring with an example, and a new one without fails.

24. **Simple by default; more as an option.** When a method reaches its
    limit -- data it cannot handle, an approximation that breaks down, a
    question that needs a heavier computation -- the new approach is added
    as an option beside it, not put in its place. The default stays the
    simple, standard method that serves the usual case, so a plain call
    stays fast and easy to explain, and its results do not move. A
    default changes only when it is wrong for the usual case (principle
    15; for example a band that did not hold its level, #390), not because
    a better method exists for a harder one. For example, trees split
    greedily by default and take conditional inference with
    ``selection="ctree"``; ``cb`` gives Wald bounds, and
    ``cb(method='bootstrap')`` resamples.

    *Judgement*, applied in review: a change to a default says which
    principle the old default broke.

Adding to the list
------------------

When a bug is fixed, ask which principle it broke. If the principle's check
did not catch it, extend the check -- a new property in the conformance
suite covers every model at once. If no principle covers it, it may be a new
one: add it here with its check.
