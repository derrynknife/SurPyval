
Regression Analysis
===================

The time until some event happens will, almost certainly, be impacted by factors. For example, when considering how long a machine will last before failure an engineer will want to account for the operational conditions. It may operate in a humid environment, or it may operate at a higher rate. A clinician asking how long patients stay free of a disease will, in the same way, want to account for age, dose and other conditions. The question is then, how do we account for these variations, or 'covariates', on the time until failure, or until any other event?

Regression analysis is the process of capturing the effect that covariates have on the item (the unit, or the subject). That is, we use data on other factors to 'regress' onto the survival distribution. The purpose of this type of regression is so that you can ask, and answer, questions like "what effect will increasing X have on the survival time?"

Survival regression differs from ordinary (least-squares) regression in two ways. First, the response is a *time* that is often not fully observed: an item still running when the test stopped (or a patient still alive when the study ended) is right censored, one that was only inspected occasionally is interval censored, and one that only entered the study after it had already survived a while is left truncated (see :doc:`Types of Data`). Second, the answer is a whole *distribution* of lifetimes for each covariate value, not a single predicted number. Every model on this page is therefore defined by how the covariates change a survival distribution, and every one is fitted by a likelihood that knows about censoring and truncation.

Surpyval covers five families of regression model, distinguished by *how* the covariates act on the distribution:

 - Proportional Hazards (they multiply the hazard),
 - Accelerated Failure Time (they scale the time axis),
 - Accelerated Life (they replace the life parameter with a physical stress-life relationship),
 - Proportional Odds (they multiply the odds of survival), and
 - Additive Hazards (they add to the hazard).

Around these sit a number of variations — semi-parametric versions that leave the baseline unspecified (Cox, Lin-Ying, Buckley-James), a random-effects (frailty) version for grouped data, stratified and time-varying-covariate versions, and tree-based predictors that make no structural assumption at all. There are special cases when several of these coincide, however, it is important to understand the difference between them in general. I detail the differences in the following sections; the worked, runnable versions of everything here are on the :doc:`Regression Modelling with SurPyval` page, and the complete API is under :doc:`surpyval.regression`.

**Notation.** Throughout, :math:`T` is the (random) lifetime and :math:`x` an observed time or an age at which a function is evaluated. The sections on the Cox model and later, which follow a process along the time axis, also write :math:`t` for a point on that axis and :math:`t_k` for the :math:`k`-th distinct failure time; truncation bounds are always subscripted, :math:`t_l` and :math:`t_r` (the ``tl``/``tr`` of surpyval's ``t``). The covariates of one unit are a row vector :math:`Z = (z_1, \dots, z_p)` and the coefficients a column vector :math:`\beta`, so :math:`\beta' Z = \beta_1 z_1 + \dots + \beta_p z_p` is a single number, the *linear predictor*. The survival function is :math:`S(x) = P(T > x)`, the CDF :math:`F = 1 - S`, the density :math:`f`, the hazard :math:`h = f / S` and the cumulative hazard :math:`H = -\log S`. A subscript :math:`0` marks the *baseline* — the distribution of a unit whose covariates are all zero. Censoring follows the surpyval convention: ``c = 0`` observed, ``c = 1`` right censored, ``c = -1`` left censored and ``c = 2`` interval censored.

The table below is the one-line summary of each family — what the covariates do, and how to read a coefficient. The sign convention matters: in the PH, AFT and additive families a *positive* coefficient means a *shorter* life, while in the proportional odds family it means a *longer* one, and in accelerated life the stress-life function is written directly in units of life.

.. list-table::
   :header-rows: 1
   :widths: 22 30 48

   * - Family
     - Definition
     - Reading a coefficient
   * - Proportional hazards
     - :math:`h(x \mid Z) = e^{\beta' Z} h_0(x)`
     - :math:`e^{\beta_j}` is the hazard ratio per unit of :math:`z_j`; positive shortens life.
   * - Accelerated failure time
     - :math:`S(x \mid Z) = S_0(e^{\beta' Z} x)`
     - :math:`e^{\beta_j}` is the factor by which a unit of :math:`z_j` speeds up ageing; positive shortens life.
   * - Accelerated life
     - :math:`\text{life} = \phi(Z)`, a stress-life model
     - The parameters of a physical law (activation energy, power-law exponent, ...).
   * - Proportional odds
     - :math:`\frac{S(x \mid Z)}{F(x \mid Z)} = e^{\beta' Z} \frac{S_0(x)}{F_0(x)}`
     - :math:`e^{\beta_j}` is the survival-odds ratio; positive *lengthens* life.
   * - Additive hazards
     - :math:`h(x \mid Z) = h_0(x) + \beta' Z`
     - :math:`\beta_j` is an absolute change in hazard (a rate); positive shortens life.

The families really are different, and the quickest way to see it is to look at the ratio of the hazard of a "treated" unit to the baseline hazard over time. The cell below takes one baseline (a log-normal) and applies a covariate effect of the same size through each of three families. Under proportional hazards the ratio is flat by definition; under proportional odds it starts at :math:`e^{-\beta' Z}` and fades to 1; under accelerated failure time it changes shape with the baseline:

.. jupyter-execute::

    import numpy as np
    import matplotlib.pyplot as plt
    from surpyval import LogNormal

    mu, sigma = 2.0, 0.5          # baseline log-normal
    phi = 2.0                     # the covariate effect, exp(beta'Z)
    x = np.linspace(0.5, 30, 300)
    S0, F0 = LogNormal.sf(x, mu, sigma), LogNormal.ff(x, mu, sigma)
    h0 = LogNormal.hf(x, mu, sigma)

    hr_ph = np.full_like(x, phi)                            # e^{b'Z} h0 / h0
    hr_aft = phi * LogNormal.hf(phi * x, mu, sigma) / h0    # phi h0(phi x) / h0
    hr_po = 1.0 / (F0 + (1 / phi) * S0)                     # odds of survival x 1/phi

    plt.plot(x, hr_ph, label='proportional hazards')
    plt.plot(x, hr_aft, label='accelerated failure time')
    plt.plot(x, hr_po, label='proportional odds')
    plt.axhline(1.0, color='grey', lw=0.5)
    plt.xlabel('x'); plt.ylabel('h(x | Z) / h0(x)'); plt.legend()
    plt.show()

(The proportional-odds curve uses a survival-odds multiplier of :math:`1/2` so that, like the other two, the covariate is harmful.) Deciding which of these shapes matches your data is the central modelling choice; the last section, `Validating a survival predictor`_, closes with a guide to making it.

Proportional Hazards Model
--------------------------

Every distribution can be described by its hazard rate :math:`h(x)` — the instantaneous risk of failing at age :math:`x`, given survival to :math:`x` — and the density, CDF and survival function all follow from it (see the :doc:`Handy References - Aide-mémoire` page). So a natural way to let covariates act on a lifetime is to let them act on the hazard. A proportional hazards model *multiplies* it:

.. math::

	h(x \mid Z) = \phi(Z)\, h_{0}(x),

where :math:`h_0` is the *baseline* hazard and :math:`\phi(Z) > 0` a function of the covariates. A concrete picture: pumps run at high load (:math:`z = 1`) wear twice as fast as pumps at low load (:math:`z = 0`), so :math:`\phi(1) = 2`, :math:`\phi(0) = 1`. At *every* age, a high-load pump is twice as likely to fail in the next hour as a low-load pump of the same age; the shape of the hazard over age — rising for wear-out, flat for random failures — is the same for both, only its level differs.

Which :math:`\phi`? The simplest idea, :math:`\phi(Z) = 1 + \beta' Z` (a linear *relative risk*), turns negative for a protective covariate with a large enough value, and a negative hazard is impossible, so its coefficients have to be constrained. The standard choice avoids that:

.. math::

	\phi(Z) = e^{\beta' Z} = e^{\beta_1 z_1 + \beta_2 z_2 + \dots + \beta_p z_p}.

It is positive for every :math:`\beta` and :math:`Z`; a positive coefficient raises the hazard and a negative one lowers it; and any number of covariates enter through the one linear predictor :math:`\beta' Z`. This *log-linear* form is used by the Cox model and by every pre-built parametric PH model in surpyval. Another function can be supplied when the subject matter calls for one (see the custom-covariate-function example on the :doc:`Regression Modelling with SurPyval` page), but the log-linear form is the one whose coefficients have the clean reading below.

**What a coefficient means.** Compare two units that differ by one unit in :math:`z_j` and agree on everything else. The ratio of their hazards is

.. math::

    \frac{h(x \mid z_j + 1)}{h(x \mid z_j)} = e^{\beta_j},

at *every* age :math:`x` — that is what "proportional" means. :math:`e^{\beta_j}` is the **hazard ratio**: :math:`\beta_j = 0.7` roughly doubles the instantaneous risk of failure, :math:`\beta_j = -0.7` roughly halves it. Because the hazards stay a constant multiple apart, the survival curves are powers of one another, :math:`S(x \mid Z) = S_0(x)^{e^{\beta' Z}}`, and so they never cross. The multiplier only has meaning relative to the baseline: the baseline is the unit with :math:`Z = 0`, so centring a covariate (subtracting its mean) changes the baseline but not :math:`\beta`.

For a *parametric* proportional hazards model (a known baseline such as the Weibull, with parameters :math:`\theta`) surpyval estimates :math:`\theta` and :math:`\beta` together by maximum likelihood. Integrating the hazard gives :math:`H(x \mid Z) = \phi(Z) H_0(x)`, and every other function follows:

.. math::

	f(x \mid Z) = \phi(Z)\, h_{0}(x)\, e^{-\phi(Z) H_{0}(x)} \\
	\\
	F(x \mid Z) = 1 - e^{-\phi(Z) H_{0}(x)} \\
	\\
	S(x \mid Z) = e^{-\phi(Z) H_{0}(x)}

These are all the likelihood of the next section needs. (The Cox model further down is *semi-parametric* — its baseline is left unspecified and its coefficients are estimated by a *partial* likelihood instead.) Pre-built versions exist for the Exponential, Weibull, Normal, Gumbel, Logistic, Log-Normal and Gamma baselines (``WeibullPH`` and friends), and the ``PH(distribution)`` factory builds one from other surpyval distributions; see :doc:`regression/parametric`.

The details on fitting proportional hazards model is detailed more in the :doc:`Regression Modelling with SurPyval` page.

Maximum likelihood with censoring and truncation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every *parametric* regression family in surpyval — proportional hazards, accelerated failure time, proportional odds, parametric additive hazards and accelerated life — is fitted by the same likelihood. The families differ only in the covariate-aware :math:`f(x \mid Z)`, :math:`S(x \mid Z)` and :math:`F(x \mid Z)` they plug in; the treatment of the data is shared, which is why all of them accept the same censoring and truncation.

Each row :math:`i` contributes the probability of what was actually seen, weighted by its count :math:`n_i`:

- observed at :math:`x_i` (``c = 0``): the density :math:`f(x_i \mid Z_i)`;
- right censored at :math:`x_i` (``c = 1``): :math:`S(x_i \mid Z_i)` — it was still working;
- left censored at :math:`x_i` (``c = -1``): :math:`F(x_i \mid Z_i)` — it had already failed;
- interval censored in :math:`(x_{l,i}, x_{r,i}]` (``c = 2``): :math:`F(x_{r,i} \mid Z_i) - F(x_{l,i} \mid Z_i)`.

If the row could only have been observed inside a truncation window :math:`(t_{l,i}, t_{r,i})` — for example a unit that entered the study at age :math:`t_{l,i}` having already survived that long — the contribution is divided by the probability of landing in the window, :math:`F(t_{r,i} \mid Z_i) - F(t_{l,i} \mid Z_i)`. Putting it together,

.. math::

    \log L(\theta, \beta) = \sum_i n_i \log \bigl[\text{contribution}_i\bigr]
    - \sum_{i \in \text{truncated}} n_i \log P\bigl(t_{l,i} < T \le t_{r,i} \mid Z_i\bigr).

The truncation term is where a naive analysis goes wrong: ignoring delayed entry treats every late entrant as if it had been watched from birth, so it over-represents long lives. For a window bounded on one side only, surpyval evaluates :math:`\log S(t_l \mid Z)` or :math:`\log F(t_r \mid Z)` directly rather than as a difference of CDFs, which keeps the term finite even when the probability underflows.

The estimate :math:`(\hat\theta, \hat\beta)` maximises :math:`\log L` numerically (the baseline parameters :math:`\theta` are optimised on a transformed scale that respects their support). Parameters can be held at known values with ``fixed=``, e.g. a Weibull shape known from experience. The information criteria reported with a fit, :math:`\text{AIC} = 2k - 2\log L` and :math:`\text{BIC} = k \log d - 2 \log L`, use :math:`d`, the number of observed failures (exact, left- and interval-censored, weighted by their counts; the number of units if there is none), as the sample size of the BIC, the rule of every SurPyval model (see :ref:`information-criteria`), and count as :math:`k` the parameters that were estimated — a parameter held at a known value with ``fixed`` is not counted.

**Covariates far from zero.** A log-linear family evaluates :math:`e^{\beta' Z}`, which overflows for a covariate far from zero — a calendar year, a date as a day count — and used to send the optimiser, silently, to a wrong answer. ``fit(..., center=True)`` fits every family on the covariates centred at their (count-weighted) means :math:`\bar Z` and reports the baseline there: the model keeps :math:`\bar Z` as ``center``, says so in its summary, and uses :math:`Z - \bar Z` in every prediction, so nothing depends on where the covariates' zero is. By default the baseline is reported at :math:`Z = 0`, as always. Where the baseline family is closed under the change the link makes between the two points, the fit still runs on centred covariates and moves the baseline to :math:`Z = 0` exactly, with :math:`s = \beta'\bar Z`: for proportional hazards the cumulative hazard at :math:`Z = 0` is :math:`e^{-s}` times that at the means, which a Weibull or Rayleigh scale, an Exponential rate or a Gumbel location absorbs; for accelerated failure time time is rescaled by :math:`e^{s}`, which every scale family absorbs (the Weibull, Exponential, Gamma, Log-Normal, Log-Logistic, Rayleigh and Exponentiated-Weibull scale, and both parameters of the Normal, Logistic and Gumbel); for proportional odds the survival odds are multiplied by :math:`e^{-s}`, which a Log-Logistic scale or a Logistic location absorbs. For these the model is the same wherever the covariates' zero is; if the baseline at :math:`Z = 0` cannot be represented (:math:`\alpha e^{s/\beta}` overflows for a Weibull PH with :math:`s` in the thousands), the fit refuses and says to pass ``center=True``. For the other pairs (a Log-Normal, Gamma, Normal or Logistic PH baseline, a PO baseline other than those two) the model with its baseline at the means is a different model from the one at :math:`Z = 0`, with a different maximum likelihood, so the default fit is at :math:`Z = 0` on the covariates as given, as before, and is not checked: on covariates far from zero it can fail or stop at a poor answer, and ``center=True`` is the way round that. The additive hazards models are fitted as defined too: :math:`h_0(x) + \beta'(Z - \bar Z)` is a different model from :math:`h_0(x) + \beta' Z`.

**Uncertainty.** The covariance of the estimates is approximated by the inverse of the observed information — the Hessian of :math:`-\log L` at the optimum (the exact one the fit computes, or a numerical one where it has none), :math:`\widehat{\text{Cov}} = \mathcal{I}(\hat\theta, \hat\beta)^{-1}` (fixed parameters get a zero row and column). From it:

- a Wald interval on a single parameter is formed on a scale that respects its support — the natural scale for an unbounded coefficient, the log of the distance from the bound for a positive parameter such as a Weibull scale — so the interval can never leave the parameter space;
- a band on a predicted curve at covariate :math:`Z` uses the **delta method**: the gradient :math:`g` of, say, :math:`S(x \mid Z)` with respect to all parameters gives :math:`\text{se} = \sqrt{g' \,\widehat{\text{Cov}}\, g}`, and the band is built on the baseline family's probability-plot scale — :math:`\log H` for a Weibull, Exponential, Rayleigh or Gumbel baseline, the normal quantile of :math:`F` for a Normal or LogNormal one, the logit of :math:`F` for the rest, as for the univariate models — from the cumulative hazard, with the bands on :math:`S`, :math:`F = 1 - S` and :math:`H = -\log S` read off from it, so that :math:`S` and :math:`F` stay in :math:`(0, 1)` and :math:`H` positive, and on the log scale for :math:`h` and :math:`f` (so they stay positive).

Both are large-sample approximations. They are least trustworthy with few failures or with a parameter near a boundary, in which case the information matrix may not be invertible and the covariance is reported as unavailable.

Semi-Parametric
^^^^^^^^^^^^^^^

Earlier pages covered 'parametric' and 'non-parametric' survival models, so what is 'semi-parametric'? A semi-parametric model is a survival model with a non-parametric baseline and a parametric function that acts on that baseline. Recall that a proportional hazards model is

.. math::

	h(x \mid Z) = \phi(Z)\, h_{0}(x).

The covariate function :math:`\phi` has to be parametric — it is what the coefficients describe — but nothing forces the baseline hazard :math:`h_0` to be: it can be left completely unspecified and estimated non-parametrically. A parametric covariate effect on a non-parametric baseline is a 'semi-parametric' model.

By far the most common of any regression model of any kind (parametric, non-parametric, and semi-parametric of all the accelerated life, proportional hazard, and accelerated time) is the Cox Proportional Hazard model [Cox1972reg]_, it is a semi-parametric model.

The Cox model is used in a wide variety of fields. It has been used in criminology to study the recidivism of parolees, in engineering to understand the factors affecting tire reliability, and in medical science to understand factors affecting cancer and other diseases, among many many other applications. The wide use of the model shows the utility the model has and the broad applicability to solve problems.

**The partial likelihood.** Cox's insight is that :math:`\beta` can be estimated without ever writing down :math:`h_0`. Order the distinct failure times :math:`t_1 < t_2 < \dots`, and at each one ask: *given* that exactly one unit failed at :math:`t_k`, what is the probability that it was the one that actually did? Every unit :math:`j` still at risk has hazard :math:`h_0(t_k) e^{\beta' Z_j}`, so that probability is

.. math::

    \frac{h_0(t_k)\, e^{\beta' Z_{(k)}}}{\sum_{j \in R_k} h_0(t_k)\, e^{\beta' Z_j}}
    = \frac{e^{\beta' Z_{(k)}}}{\sum_{j \in R_k} e^{\beta' Z_j}},

where :math:`Z_{(k)}` is the covariate of the unit that failed and :math:`R_k` is the **risk set** at :math:`t_k`. The unknown baseline cancels. Multiplying over failure times gives the partial likelihood,

.. math::

    \ell(\beta) = \sum_k \Bigl[\beta' Z_{(k)} - \log \sum_{j \in R_k} n_j\, e^{\beta' Z_j}\Bigr],

with counts :math:`n_j` as weights. Only the *order* of the failure times matters, which is why the Cox model cannot tell you anything about the shape of the baseline — and why it does not need to.

**Risk sets, censoring and delayed entry.** Censored units never appear in the numerator, but they do sit in the risk sets of every failure time up to their censoring time — that is how they contribute information. A unit that entered observation late (left truncation, ``tl`` in surpyval) is at risk only after it entered. surpyval uses the standard ``(entry, exit]`` convention: unit :math:`j` is in :math:`R_k` when :math:`t_{l,j} < t_k \le x_j`, so a unit entering exactly at a failure time is not at risk for it, and a unit is at risk at its own failure or censoring time. Right truncation cannot be expressed in this forward-in-time comparison. Nor can a left- or interval-censored observation, which does not say whether the unit was still at risk at each failure time. ``CoxPH.fit`` takes such rows (``tr``, ``c = -1`` and ``c = 2``) by the full likelihood instead, with the baseline hazard estimated as a step function along with :math:`\beta`. The weighted, stratified, penalised and time-varying fits are by the partial likelihood alone, and refuse them.

A tiny example makes the formula concrete. Four units fail in turn at times 1, 2, 3 and 4; the first and third are "exposed" (:math:`z = 1`). The partial log-likelihood at :math:`\beta = 0.3`, computed by hand, matches the value surpyval optimises, ``neg_ll_of(beta)``, the negative partial log-likelihood as a function of the coefficients (``neg_ll()`` is its value at the fit):

.. jupyter-execute::

    from surpyval import CoxPH

    x_toy = np.array([1.0, 2.0, 3.0, 4.0])
    z_toy = np.array([1.0, 0.0, 1.0, 0.0])
    b = 0.3

    by_hand = 0.0
    for k in range(4):                        # failure k: risk set is units k..3
        risk_set = z_toy[k:]
        by_hand += b * z_toy[k] - np.log(np.exp(b * risk_set).sum())

    cox_toy = CoxPH.fit(x=x_toy, Z=z_toy.reshape(-1, 1))
    print('by hand          :', round(by_hand, 6))
    print('surpyval (-neg_ll_of):', round(-cox_toy.neg_ll_of(np.array([b])), 6))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert np.isclose(by_hand, -cox_toy.neg_ll_of(np.array([b])))

**Tied failure times.** The argument above assumes one failure at each time. With ties (times rounded to days, inspections, genuinely discrete time) there are several conventions, chosen with ``tie_method=``:

- **Breslow** [Breslow1974reg]_ treats the :math:`d_k` tied units as if each failed against the full risk set: the log term becomes :math:`d_k \log \sum_{j \in R_k} n_j e^{\beta' Z_j}`. Simple and fast, but it biases :math:`\hat\beta` towards zero when ties are heavy.
- **Efron** [Efron1977reg]_ assumes the tied failures happened in some unknown order and removes, on average, a fraction of their weight from the risk set for each successive one. Writing :math:`\mathcal{R}_k = \sum_{j \in R_k} n_j e^{\beta' Z_j}` and :math:`\mathcal{D}_k` for the same sum over the tied failures, the term is :math:`\sum_{l=0}^{d_k - 1} \log\bigl(\mathcal{R}_k - \tfrac{l}{d_k}\mathcal{D}_k\bigr)`. It is much closer to the exact answer at almost no cost, and it is the default in R and lifelines.
- **Exact** (``'exact'``) sums the sequential contribution over every ordering of the tied failures — appropriate when the ties come from rounding a continuous time. surpyval evaluates the sum over orderings as the one-dimensional integral of DeLong, Guirguis and So [DeLong1994reg]_, :math:`\int_0^\infty \prod_{j \in D_k} \bigl(1 - e^{-t\, e^{\beta' Z_j} / W_k}\bigr)\, e^{-t}\, dt` with :math:`W_k` the total risk score of the units at risk that did not fail at :math:`t_k` (the form SAS uses for ``TIES=EXACT``), by quadrature, so its cost grows only linearly with the size of a tie group. Like the next method it needs integer counts ``n``, because each row is expanded into that many tied units.
- **Kalbfleisch-Prentice** (``'kalbfleisch-prentice'`` or ``'kp'``) is the exact *discrete-time* (conditional logistic) likelihood [KalbfleischPrentice2002reg]_, for time that really is discrete: the denominator sums the product of the risk scores over every subset of the risk set of size :math:`d_k`, :math:`\sum_{|D| = d_k,\, D \subseteq R_k} \prod_{j \in D} e^{\beta' Z_j}`. surpyval evaluates it, its score and its information by the recursion of Gail, Lubin and Rubinstein [Gail1981reg]_ (the method of R's ``coxph(ties="exact")``), in time proportional to :math:`|R_k|\, \min(d_k, |R_k| - d_k)` rather than by listing subsets, so it has no limit on the size of a tie group; it is still slower than Efron.

The first three estimate the same continuous-time hazard ratio and differ only in how well they approximate it; with light ties Breslow and Efron are close to the exact answer and Efron is the better of the two. Kalbfleisch-Prentice is a different *model*: in discrete time :math:`e^{\beta}` is an odds ratio of the per-period failure probabilities, which is larger in magnitude than the hazard ratio when many units fail per period, so its :math:`\hat\beta` is not directly comparable with the other three. With no ties all four are identical. Every ``CoxPH`` fit defaults to Efron.

**Estimation and uncertainty.** The score :math:`U(\beta) = \partial \ell / \partial \beta = \sum_k \bigl(Z_{(k)} - \bar Z_k\bigr)`, where :math:`\bar Z_k` is the risk-weighted mean covariate over :math:`R_k`, is solved for zero by Newton-Raphson with step-halving on the partial log-likelihood, the algorithm of R's ``coxph`` and lifelines (falling back to a root finder, and then a direct minimisation, should it fail). The observed information :math:`\mathcal{I}(\hat\beta) = -\partial^2 \ell / \partial\beta\,\partial\beta'` is the risk-weighted covariance of :math:`Z` summed over failures; its inverse is the covariance of :math:`\hat\beta`, and the reported ``p_values`` are the Wald tests :math:`2\bigl(1 - \Phi(|\hat\beta_j| / \text{se}_j)\bigr)`. A covariate that never varies inside a risk set, or that follows from the others, has no estimate: its coefficient and standard error are ``nan``, with a warning, and the other covariates are fitted without it.

**The baseline and predictions.** Once :math:`\hat\beta` is known the baseline is recovered non-parametrically by the Breslow estimator — at each distinct time, the number of failures divided by the total risk score at risk,

.. math::

    \hat h_0(t_k) = \frac{d_k}{\sum_{j \in R_k} n_j e^{\hat\beta' Z_j}}, \qquad
    \hat H_0(t) = \sum_{t_k \le t} \hat h_0(t_k), \qquad
    \hat S(t \mid Z) = \exp\bigl(-e^{\hat\beta' Z}\,\hat H_0(t)\bigr).

As R's ``coxph``, lifelines and scikit-survival do, surpyval computes all of this with the covariates centred on their (count-weighted) means :math:`\bar Z`: every :math:`Z` above is :math:`Z - \bar Z`. The partial likelihood depends on the covariates only through their differences within a risk set, so :math:`\hat\beta` and every prediction are unchanged by the shift, but a covariate far from zero — a calendar year, a date as a day count — can no longer overflow :math:`e^{\beta' Z}`. The baseline this gives is that of a unit at the means; by default it is reported at :math:`Z = 0`, :math:`\hat h_0 e^{-\hat\beta'\bar Z}` (R's ``basehaz(fit, centered = FALSE)``), with ``phi(Z)`` :math:`= e^{\hat\beta' Z}`, and predictions combine the two on the log scale. Where that baseline is not representable — covariates so far from zero that :math:`e^{-\hat\beta'\bar Z}` over- or underflows — the fit refuses and says to pass ``center=True``, which keeps the baseline at the means (``model.center``, R's ``basehaz(fit)``) and makes ``phi(Z)`` :math:`= e^{\hat\beta' (Z - \bar Z)}`, the hazard ratio against a unit there. The Fine-Gray fit does the same.

This is a step function that jumps only at observed failure times: it is 0 (so :math:`\hat S = 1`) before the first failure, and beyond the last observed time the curve is simply held flat, so a Cox model predicts only within the range of the data and cannot be used to extrapolate. A parametric PH model is the tool for that. Note too that the Cox model's ``hf`` is not a smooth hazard rate: it returns the *jump* of the step at the latest time :math:`\le t` on the fitted baseline's time grid, times :math:`e^{\hat\beta' Z}`. That grid holds every distinct observed time, censoring times included, and the jump at a censoring time is zero, so ``hf`` is :math:`\hat h_0(t_k) e^{\hat\beta' Z}` from a failure time :math:`t_k` up to the next observed time and 0 after it. After an Efron fit the baseline takes the same tie correction as the likelihood: the :math:`d_k` tied failures leave the risk set a fraction at a time, so the step at :math:`t_k` is :math:`\sum_{l=0}^{d_k - 1} 1 / \bigl(\mathcal{R}_k - \tfrac{l}{d_k}\mathcal{D}_k\bigr)` rather than :math:`d_k / \mathcal{R}_k`. It is the covariate-weighted form of the Fleming-Harrington estimator (see :doc:`Non-Parametric Estimation`), just as the Breslow estimator is the covariate-weighted Nelson-Aalen, and it is what R's ``survival`` uses after an Efron fit. The two baselines differ only at tied times; after any other tie method the baseline is Breslow's.

Accelerated Failure Time
------------------------

An accelerated failure time (AFT) model applies the covariate function somewhere else. Instead of multiplying the hazard, it multiplies *age*: a unit with covariates :math:`Z` that has been running for a time :math:`x` is as worn as a baseline unit that has been running for

.. math::

	x_{a} = \phi(Z)\, x,

its *accelerated age*. Think of a battery cycled at a higher temperature: each hour at 60 °C does the chemical damage of, say, three hours at 25 °C, so :math:`\phi = 3` and every quantity of the baseline is simply read off three times further along the time axis. It is called accelerated failure time because the covariates speed up (or slow down) the clock. The survival and CDF are the baseline's evaluated at the accelerated age; the density and hazard carry an extra :math:`\phi(Z)` factor — the Jacobian of the change of variables :math:`x \to \phi(Z) x`:

.. math::

	S(x \mid Z) = S_{0}(\phi(Z)\, x) \\
	\\
	F(x \mid Z) = F_{0}(\phi(Z)\, x) \\
	\\
	f(x \mid Z) = \phi(Z)\, f_{0}(\phi(Z)\, x) \\
	\\
	h(x \mid Z) = \phi(Z)\, h_{0}(\phi(Z)\, x)

surpyval fits these by the maximum likelihood of the previous section; pre-built versions are ``WeibullAFT``, ``LogNormalAFT`` and friends (Exponential, Normal, Gumbel, Logistic, Log-Normal, Gamma, Weibull), and ``AFT(distribution)`` builds one for any distribution.

**What a coefficient means.** surpyval uses :math:`\phi(Z) = e^{\beta' Z}`, so a unit with covariates :math:`Z` "ages" :math:`e^{\beta' Z}` times faster than the baseline: it reaches at time :math:`x` the state a baseline unit reaches at :math:`e^{\beta' Z} x`. Equivalently the lifetime itself is scaled, :math:`T = T_0\, e^{-\beta' Z}`, so every quantile — the median, the B10 life — is multiplied by the **time ratio** :math:`e^{-\beta' Z}`. As with PH, a positive coefficient shortens life. Taking logs,

.. math::

    \log T = \log T_0 - \beta' Z,

which is a linear regression of log-time on the covariates, with an error distribution fixed by the baseline: a log-normal baseline gives normal errors (censored linear regression on :math:`\log T`), a Weibull baseline gives extreme-value errors, a log-logistic one logistic errors. This is the most direct interpretation of any family — "this covariate costs you 20% of your life" — and the reason AFT is often preferred in engineering, where a stress speeding up a physical process is exactly the mechanism.

**Where AFT and PH meet.** For a Weibull baseline with shape :math:`k`, :math:`H_0(x) = (x / \alpha)^k`, so

.. math::

    H(x \mid Z) = H_0\bigl(e^{\beta_{AFT}' Z} x\bigr) = e^{k\,\beta_{AFT}' Z} H_0(x),

which is a proportional hazards model with :math:`\beta_{PH} = k\,\beta_{AFT}`. The Weibull (and its special case the Exponential) is the *only* distribution that is both PH and AFT [Bagdonavicius]_: a Weibull PH fit and a Weibull AFT fit to the same data have the same likelihood and differ only in how the coefficients are scaled. For every other baseline — log-normal included — the two families are genuinely different models, and the hazard-ratio plot at the top of this page shows how.

Accelerated Life
----------------

An accelerated life model is, in many cases, simply the inverse of an accelerated time model. However, there are some cases where they are different. Consider an accelerated failure time model with a normal baseline:

.. math::

	F(x \mid Z) = \Phi\left(\frac{\phi(Z)\,x - \mu}{\sigma}\right)

where :math:`\Phi` is the CDF of the standard normal distribution. Here :math:`\mu` is the expected life of a baseline unit, and the covariates rescale time. But what we usually want to know is how the covariates change the expected life itself. So instead substitute the expected life directly:

.. math::

	F(x \mid Z) = \Phi\left(\frac{x - \phi(Z)}{\sigma}\right)

An accelerated life model is, therefore, simply a model where the life parameter of a distribution is substituted with a function of the covariates, that is, it 'accelerates' the expected life, as opposed to accelerating time as per an accelerated time model. This is the standard framework of accelerated life testing (ALT) [Meeker1998]_: units are tested at elevated stress — temperature, voltage, humidity, load — so that they fail quickly, and a physical stress-life relationship carries the result back to use conditions.

For each of the distributions in Surpyval their life parameter that varies is as per the following table. The built-in stress-life functions :math:`\phi(Z)` are written as a *life* (a time). For the Exponential, Gamma and Log-Normal, whose parameter is a rate or a log-location, surpyval converts the life to that parameter:

+------------------+---------------------------------------------------------------+
| **Distribution** | **Life Param**                                                |
+------------------+---------------------------------------------------------------+
| Weibull          | alpha                                                         |
+------------------+---------------------------------------------------------------+
| Exponential      | 1./lambda (``failure_rate`` is set to :math:`1/\phi(Z)`)      |
+------------------+---------------------------------------------------------------+
| Normal           | mu                                                            |
+------------------+---------------------------------------------------------------+
| LogNormal        | mu (set to :math:`\log \phi(Z)`, so :math:`\phi` is the       |
|                  | median life)                                                  |
+------------------+---------------------------------------------------------------+
| Gamma            | 1./beta (the rate ``beta`` is set to :math:`1/\phi(Z)`, so    |
|                  | :math:`\phi` is the scale and the mean life                   |
|                  | :math:`\alpha\,\phi(Z)`)                                      |
+------------------+---------------------------------------------------------------+
| Gumbel           | mu                                                            |
+------------------+---------------------------------------------------------------+
| Logistic         | mu                                                            |
+------------------+---------------------------------------------------------------+
| LogLogistic      | Not Avail                                                     |
+------------------+---------------------------------------------------------------+
| ExpoWeibull      | Not Avail                                                     |
+------------------+---------------------------------------------------------------+
| Uniform          | Not Avail                                                     |
+------------------+---------------------------------------------------------------+
| Beta             | Not Avail                                                     |
+------------------+---------------------------------------------------------------+

Given the simple substitution into the life parameter, surpyval uses MLE to calculate the parameters: the remaining distribution parameters (for a Weibull, the shape) are shared across all stress levels — the assumption that the failure *mechanism* is the same at every stress and only its speed changes — and the life-model parameters replace the life parameter. The life parameter itself is kept in the parameter vector as a fixed placeholder (reported as ``1.0``), since its value now comes from :math:`\phi(Z)`; it is not estimated, so it is not counted in the :math:`k` of the AIC and BIC, and an accelerated life model's AIC is directly comparable with that of any other parametric family. To start the search, surpyval fits the distribution separately at each distinct stress and regresses those lives on the stress, so the data need at least two distinct stress levels.

The built-in stress-life relationships, in ``surpyval.life_models`` (all are ``LifeModel`` instances, and a custom one can be written by subclassing ``LifeModel``). The letters are the parameter names surpyval reports; :math:`Z_1, Z_2` are the two columns of a two-stress ``Z``:

.. list-table::
   :header-rows: 1
   :widths: 26 34 40

   * - Life model
     - :math:`\phi(Z)`
     - Typical use
   * - ``Power``
     - :math:`a Z^{n}`
     - Mechanical load, voltage (with :math:`n < 0`)
   * - ``InversePower``
     - :math:`1 / (a Z^{n})`
     - The inverse power law of voltage endurance and fatigue
   * - ``Exponential``
     - :math:`b\, e^{a / Z}`
     - Arrhenius: temperature (in kelvin) with :math:`a = E_a / k_B`
   * - ``Arrhenius``
     - another name for ``Exponential``
     - A model built with it saves and loads as ``Arrhenius`` and is
       otherwise identical
   * - ``InverseExponential``
     - :math:`1 / (b\, e^{a / Z})`
     - Reciprocal of the above
   * - ``Eyring``
     - :math:`\frac{1}{Z} e^{-(b - a/Z)}`
     - Temperature, with a :math:`1/Z` pre-factor from reaction-rate theory
   * - ``InverseEyring``
     - :math:`Z\, e^{c - a/Z}`, the reciprocal of Eyring
     - Reciprocal of the above
   * - ``Linear``
     - :math:`a + b Z`
     - First-order approximation over a narrow stress range
   * - ``DualExponential``
     - :math:`c\, e^{a / Z_1} e^{b / Z_2}`
     - Two thermal-type stresses (e.g. temperature and humidity)
   * - ``DualPower``
     - :math:`c\, Z_1^{m} Z_2^{n}`
     - Two non-thermal stresses
   * - ``PowerExponential``
     - :math:`c\, e^{a / Z_1} Z_2^{n}`
     - One thermal and one non-thermal stress
   * - ``GeneralLogLinear``
     - :math:`c\, e^{\beta' Z}`, one :math:`\beta_j` per column of ``Z``
     - Any number of stresses (transformed as needed, e.g. :math:`1/T`)
   * - ``GeneralLinear``
     - :math:`a + \beta' Z`, one :math:`\beta_j` per column of ``Z``
     - Several covariates shifting a location (``Normal``, ``Gumbel``,
       ``Logistic`` ``mu``): a quantity with no natural zero

**Accelerated life versus AFT.** For a Weibull, substituting a log-linear life :math:`\alpha(Z) = e^{a + b' Z}` gives :math:`S(t \mid Z) = \exp\bigl(-(t e^{-b'Z} / e^{a})^{k}\bigr)`, which is exactly an AFT model with :math:`\beta = -b`. So for scale-family distributions the two coincide under a log-linear link, with opposite signs: an accelerated life coefficient says how much *life* a unit of stress buys, an AFT coefficient how much *faster* it ages. They part company for location-family distributions (Normal, Gumbel, Logistic), where accelerated life shifts the location but AFT rescales time, and whenever the stress-life relationship is not log-linear — which is the point of having physically motivated life models. The distinction follows [Bagdonavicius]_; see also :doc:`Handy References - Aide-mémoire`.

The practical caution is extrapolation. The fitted life model is used precisely *outside* the tested stresses, so its form is an assumption about physics that the data can only weakly check: Arrhenius and a power law can fit three test temperatures equally well and still disagree substantially at use conditions, and the disagreement grows the further the use stress is from the tested range. Compare candidate life models, and prefer the one with a mechanism behind it.

Proportional Odds
-----------------

A proportional odds model acts on the *odds* rather than on the hazard [Bennett1983reg]_. In surpyval it multiplies the odds of *survival* by time :math:`x`, :math:`O(x) = S(x) / F(x)`, by :math:`e^{\beta' Z}`:

.. math::

    \frac{S(x \mid Z)}{F(x \mid Z)} = e^{\beta' Z}\, \frac{S_{0}(x)}{F_{0}(x)}.

(Writing it for the odds of *failure*, :math:`F/S`, is the same model with the sign of :math:`\beta` flipped.) Solving for the survival function and differentiating,

.. math::

    S(x \mid Z) = \frac{e^{\beta' Z} S_0(x)}{F_0(x) + e^{\beta' Z} S_0(x)}, \qquad
    h(x \mid Z) = \frac{h_0(x)}{F_0(x) + e^{\beta' Z} S_0(x)} .

**What a coefficient means.** :math:`e^{\beta_j}` is the ratio of the odds of surviving past any given time, per unit of :math:`z_j`. Because it multiplies the odds of *survival*, a **positive** coefficient **lengthens** life — the opposite sign from the PH and AFT families. Keep this in mind when comparing fits: on the same data a PO model reports coefficients of the opposite sign to a PH model.

Its defining feature is that the covariate effect *decays* over time. The hazard ratio is

.. math::

    \frac{h(x \mid Z)}{h_0(x)} = \frac{1}{F_0(x) + e^{\beta' Z} S_0(x)},

which starts at :math:`e^{-\beta' Z}` when :math:`x` is small (:math:`S_0 \approx 1`) and tends to 1 as :math:`x \to \infty` (:math:`S_0 \to 0`). Two survival curves under a proportional odds model converge rather than staying a constant multiple apart. This makes it the natural choice when a treatment or covariate matters early but its influence fades, a pattern proportional hazards cannot represent.

Two baselines make it especially natural. With a log-logistic baseline the survival odds are :math:`(x/\alpha)^{-k}`, and multiplying by :math:`e^{\beta' Z}` is the same as rescaling :math:`\alpha` — so a log-logistic PO model is also an AFT model, the log-logistic's counterpart of the Weibull's PH/AFT coincidence. With a logistic baseline the survival odds are :math:`e^{-(x - \mu)/\sigma}`, and the multiplier shifts :math:`\mu` by :math:`\sigma \beta' Z` — a location shift of the whole distribution. Pre-built versions (``LogisticPO``, ``WeibullPO``, ...) and the ``PO(distribution)`` factory are fitted by the same censored and truncated likelihood as the other parametric families. The hazard depends only on the time and the current covariate, so a PO model can be fitted from time-varying data (``fit_tvc``) and evaluated exactly along a step covariate path (``sf_tvc`` / ``Hf_tvc``).

Additive Hazards
----------------

Where proportional hazards *multiplies* the baseline hazard, an additive hazards model *adds* to it:

.. math::

    h(x \mid Z) = h_{0}(x) + \beta' Z.

The covariate shifts the absolute hazard by a constant amount at every age, rather than scaling it. This is often the more natural scale for risk-difference questions (excess deaths per unit time attributable to an exposure), and for reliability settings where hazards from separate mechanisms genuinely add — a component exposed to an extra, age-independent shock process of rate :math:`\beta' Z` on top of its own wear-out. Integrating, the cumulative hazard is :math:`H(x \mid Z) = H_0(x) + x\, \beta' Z`, so :math:`S(x \mid Z) = S_0(x)\, e^{-x \beta' Z}`: the covariate multiplies survival by an exponential factor. A coefficient is a *rate*: :math:`\beta_j = 0.01` per hour means one extra failure per hundred unit-hours for each unit of :math:`z_j`, whatever the baseline is doing.

**The Lin-Ying estimator.** Like Cox, the Lin-Ying form [LinYing1994reg]_ leaves the baseline hazard unspecified, but unlike Cox it admits a *closed-form* estimator for :math:`\beta` — no iteration and nothing to converge. With :math:`Y_i(t)` the at-risk indicator, :math:`N_i(t)` the failure counting process and :math:`\bar Z(t)` the mean covariate among those at risk,

.. math::

    \hat\beta = A^{-1} b, \qquad
    A = \sum_i \int_0^{\tau} Y_i(t) \bigl(Z_i - \bar Z(t)\bigr)^{\otimes 2}\, dt, \qquad
    b = \sum_i \int_0^{\tau} \bigl(Z_i - \bar Z(t)\bigr)\, dN_i(t).

:math:`A` is the spread of the covariates in the risk set integrated over *time* — how long each covariate configuration was exposed — and :math:`b` compares the covariates of those who failed with those at risk. The variance is the Lin-Ying sandwich :math:`A^{-1} B A^{-1}`, with :math:`B = \sum_i \int (Z_i - \bar Z)^{\otimes 2} dN_i`, from which the standard errors and Wald ``p_values`` follow. The baseline cumulative hazard is a Breslow-type step sum corrected for the covariate drift, :math:`\hat H_0(t) = \sum_{t_k \le t} d_k / |R_k| - \int_0^t \bar Z(s)' \hat\beta\, ds`; the drift integral is evaluated continuously (:math:`\bar Z` is constant between the times at which the risk set changes), so a prediction :math:`H(t \mid Z) = \hat H_0(t) + t\, \hat\beta' Z` is the same however the covariates are centred. Because a step function has no rate, the hazard :math:`h(t \mid Z)` is reported with a kernel-smoothed baseline (an Epanechnikov kernel over the increments of :math:`\hat H_0`, bandwidth by a normal-reference rule unless you pass ``bandwidth=``), which is least accurate near the ends of the observed time range. The semi-parametric fitter handles observed and right-censored data.

**The parametric version.** ``AH(distribution)`` and the pre-built ``WeibullAH``, ``ExponentialAH``, ... use a parametric baseline, :math:`h(x \mid Z) = h_0(x; \theta) + \beta' Z`, and are fitted by the censored and truncated likelihood of the proportional hazards section. They give a smooth, extrapolatable version of the same model.

**The positivity caveat.** Nothing constrains :math:`h_0(x) + \beta' Z` to be positive. For a strongly protective covariate the additive hazard can go negative — impossible for a real hazard. The semi-parametric ``AdditiveHazards`` predicts with the running maximum of its cumulative-hazard estimate, so its survival stays in :math:`[0, 1]` and never rises; its fitted :math:`\hat H_0` is left as estimated. The parametric models predict with the model as fitted: where :math:`h_0(x) + \beta' Z` is negative the cumulative hazard falls, survival exceeds 1 and the density is negative, and each prediction there (``sf``, ``Hf``, ``cb``, ``sf_tvc``, ...) warns once that the values are the model's, not a distribution's. The parametric likelihood needs :math:`\log h` at every failure, so surpyval's optimiser treats any parameter value that makes the hazard non-positive at an observed failure as infeasible and stays inside the feasible region. When the data would prefer a negative hazard, the fit therefore returns a *feasible* model pressed against the boundary, with a near-zero hazard at the earliest failures of the protected units and a baseline distorted to compensate, and warns that it has done so. Where it is held on the boundary by an observation, ``model.held_at`` is the time of that observation, and its standard errors are approximate even when ``model.maximum`` says that nothing fits better (``"verified"``, which an Exponential and a Rayleigh baseline allow a proof of, or ``"not proven"``). It is ``"unverified"`` where the fit may have stopped short of the best point on the boundary. The fit raises an error only if the optimiser ends at an infeasible point. When effects are strongly protective, the exponential link of proportional hazards, which keeps the hazard positive by construction, is the safer choice.

**Cox-Aalen: both at once.** ``CoxAalen`` [ScheikeZhang2002reg]_ lets some covariates act multiplicatively (hazard ratios, as in Cox) and others additively with effects that change over time (as in Aalen): :math:`h(x \mid Z) = \{X'\alpha(x)\}\, e^{\beta' Z}`, with ``additive=`` naming the columns of ``X``. With only the baseline additive it is Cox's model with Breslow ties, and with every covariate additive Aalen's. A covariate that fails Cox's proportional-hazards check can be moved into the additive part while the others keep their hazard ratios. See :doc:`regression/cox_aalen`.

Semi-Parametric — Buckley-James
-------------------------------

Cox leaves the baseline *hazard* unspecified; Buckley-James [BuckleyJames1979reg]_ is the accelerated-failure-time counterpart that leaves the *error distribution* unspecified. It fits an AFT model by iterating between imputing the censored failure times from the current fit (using the Kaplan-Meier residual distribution) and re-estimating the coefficients by least squares on the completed data. The result is a semi-parametric AFT: covariate effects on the log-time scale without committing to a parametric family for the baseline.

In detail, write the model as :math:`\log T = \gamma' Z + \varepsilon` with :math:`\varepsilon` from an arbitrary distribution. If there were no censoring, least squares of :math:`y_i = \log x_i` on :math:`Z_i` would be the obvious estimator. A censored :math:`y_i` is only a lower bound, so Buckley-James replaces it by its conditional expectation given that it is at least that large:

.. math::

    \hat y_i = \delta_i\, y_i + (1 - \delta_i)\Bigl[\gamma' Z_i + \frac{\sum_{e_k > e_i} e_k\, \Delta \hat F(e_k)}{\hat S(e_i)}\Bigr],

where :math:`e_i = y_i - \gamma' Z_i` are the residuals, :math:`\hat S` is their Kaplan-Meier survival function and :math:`\Delta\hat F(e_k)` its jumps. The two steps — impute, then refit :math:`\gamma` by least squares on the :math:`\hat y_i` — alternate until :math:`\gamma` stops moving. Some details matter in practice:

- the largest residual is treated as a failure (Efron's tail correction), so the residual distribution is proper and every conditional mean is finite;
- the intercept is not identified separately from the error distribution, so only the slopes are estimated and the location lives in the residual distribution;
- the imputed values jump where two residuals change places, so the equations need not have a solution, and the iteration can go round a cycle rather than settle, a known property of the estimator; of two values surpyval reports the middle, with ``converged=False`` (and a warning that says how far apart they are where that is more than 0.01 standard errors), unless the middle is itself a solution or lies where the equations jump from one side of 0 to the other;
- there is no likelihood, so by default uncertainty comes from a percentile bootstrap. ``param_cb(method="wald")`` uses Buckley and James's own standard errors, which are not known to be consistent.

surpyval reports the coefficients as :math:`\beta = -\gamma`, in the same sign convention as ``WeibullAFT`` (positive shortens life), and predicts with the residual distribution directly, :math:`S(t \mid Z) = \hat S_\varepsilon(\log t + \beta' Z)` — a step function, like a Kaplan-Meier. The fitter accepts observed and right-censored data with positive times.

Semi-Parametric — rank-based AFT (Gehan and log-rank)
------------------------------------------------------

``RankAFT`` fits the same model as Buckley-James by a different route. Once the coefficients are right, the residual log times of all the units come from one distribution, so no covariate should help to predict which unit fails first. The rank estimator compares each failure with the units still at risk at its residual, as a log-rank test compares groups, and solves for the coefficients at which the failures' covariates look like those of the units at risk [Tsiatis1990reg]_ [Jin2003reg]_. It uses only the order of the residuals, and censoring enters as it does in the log-rank test.

In symbols, with residuals :math:`e_i = y_i - \gamma' Z_i` it solves :math:`\sum_i \delta_i \phi(e_i)\{Z_i - \bar Z(e_i)\} = 0`, where :math:`\bar Z(e)` is the mean covariate of the units whose residual is at least :math:`e`. Gehan's weight :math:`\phi` is the number at risk, which makes this the gradient of the convex loss :math:`\sum_{i,j}\delta_i\{e_j - e_i\}^+` (a linear programme, so any solution is a global one); the log-rank weight is 1, more efficient for Weibull-like errors but with an estimating function that is not monotone, solved by refitting weighted Gehan fits from the Gehan estimate. Standard errors come from induced smoothing [BrownWang2007reg]_: each indicator :math:`1(e_j \ge e_i)` is replaced by a normal probability with the estimate's own spread, which gives the smooth derivative a sandwich variance needs. Predictions read the Kaplan-Meier estimate of the residuals, as Buckley-James's do. See :doc:`regression/rank_aft` for the details and how the implementation was checked.

Checking a proportional hazards fit
-----------------------------------

Every proportional hazards model rests on one assumption: that a covariate multiplies the baseline hazard by a *constant* factor for all time. If that is false — a treatment that helps early but not late, a covariate whose effect drifts — the single coefficient the model reports is a time-average that can be misleading.

The assumption is checked with the **Schoenfeld residuals**. At each event time the Schoenfeld residual for a covariate is the observed covariate value of the subject who failed minus the risk-weighted mean covariate value over everyone still at risk. If proportional hazards holds, these residuals have no trend in time; if the effect is drifting, they trend. The **Grambsch-Therneau test** [GrambschTherneau1994reg]_ formalises this by regressing the *scaled* Schoenfeld residuals on a transform of time and testing for a non-zero slope, both per covariate and jointly. A small :math:`p`-value is evidence *against* proportional hazards.

**The precise definitions.** For the unit failing at :math:`t_k` the Schoenfeld residual is

.. math::

    r_k = Z_{(k)} - \bar Z(t_k), \qquad
    \bar Z(t_k) = \frac{\sum_{j \in R_k} n_j e^{\hat\beta' Z_j} Z_j}{\sum_{j \in R_k} n_j e^{\hat\beta' Z_j}},

(for an Efron fit the mean is averaged over the Efron-reduced risk sets of the tie group, so the residuals are consistent with the likelihood that was maximised). Grambsch and Therneau showed that, if the coefficient is really a function of time :math:`\beta_j(t)`, the **scaled** residual :math:`r^*_k = \hat\beta + d\, V r_k` — with :math:`d` the number of failures and :math:`V = \mathcal{I}^{-1}` the coefficient covariance — has expectation approximately :math:`\beta(t_k)`. Plotting :math:`r^*_k` against time is therefore a picture of how the coefficient changes, centred on the fitted constant. For a time transform :math:`g` (``transform=`` in ``diagnose()``: ``"km"``, the default, uses :math:`g(t) = 1 - \hat S_{KM}(t^-)`, one minus the left-continuous Kaplan-Meier estimate from all the data; ``"rank"`` the average rank of each time among all the observations; ``"identity"`` and ``"log"`` use :math:`t` and :math:`\log t`), the test asks whether the time-dependent term :math:`Z_j\, g(t)` belongs in the model. At the fitted :math:`\hat\beta`, with a zero coefficient for the added term, its score is :math:`U_j = \sum_k (g_k - \bar g)\, r_{kj}`, and with :math:`W_k` the risk-set variance of :math:`Z` summed over the failures at :math:`t_k`, the information of the enlarged model (covariates :math:`Z` and :math:`Z g(t)`) is

.. math::

    \mathcal{I} = \sum_k \begin{pmatrix} W_k & g_k W_k \\ g_k W_k & g_k^2 W_k \end{pmatrix}.

The score test :math:`T = (0, U)'\, \mathcal{I}^{-1} (0, U)` of adding every term is :math:`\chi^2_p` (the ``GLOBAL`` row), and the test of adding :math:`Z_j g(t)` alone is :math:`\chi^2_1`: the tests of R's ``cox.zph`` since version 3.0, which surpyval reproduces. Grambsch and Therneau's original form replaces each :math:`W_k` by the average variance, :math:`\mathcal{I}_{11} / d`, which gives, with :math:`u = \sum_k (g_k - \bar g)\, r_k` and :math:`s = \sum_k (g_k - \bar g)^2`,

.. math::

    T_{\text{global}} \approx \frac{d}{s}\, u' V u, \qquad
    T_j \approx \frac{d\, (V u)_j^2}{s\, V_{jj}};

lifelines and R before version 3.0 compute these, and SurPyval did until v0.24. They agree closely in large samples and can differ in small ones, most under heavy ties. The ``"km"`` transform is the usual choice: it spreads the failures evenly and is not dominated by a few long times. The per-covariate tests are screens; with several covariates, look at the global test and at the plots.

When the test rejects, the usual remedies are to **stratify** on the offending covariate (if it is a nuisance), to let its effect change over time by including an interaction with a function of time as a time-varying covariate, or to move to a family whose effect is not constant in time (AFT, proportional odds).

SurPyval exposes several other residuals for a fitted Cox model, each answering a different question: **martingale** residuals (observed minus expected events, :math:`M_i = \delta_i - e^{\hat\beta' Z_i}\bigl(\hat H_0(x_i) - \hat H_0(t_{l,i})\bigr)`, where :math:`\delta_i = 1` for a failure; an Efron fit credits a tied failure with only its share of the baseline step at its own time) reveal non-linear covariate functional form when plotted against a covariate; **deviance** residuals, a symmetrised transform of the martingale residuals, highlight poorly-predicted individuals; **score** residuals are each observation's contribution to :math:`U(\hat\beta)`, and **dfbeta** residuals (score residuals times :math:`V`) approximate how much each observation moves :math:`\hat\beta`. The Schoenfeld, score and martingale residuals all sum to zero at the maximum of the partial likelihood. All of them respect delayed entry. They follow the tie method of a Breslow or Efron fit; after an ``'exact'`` or ``'kalbfleisch-prentice'`` fit they are computed with the Breslow forms, so under heavy ties they will not sum exactly to zero there. See [TherneauGrambsch2000reg]_ for a thorough treatment.

Cluster-robust standard errors
------------------------------

The model-based standard errors assume every observation is independent. When the data are *clustered* — repeated events on the same subject, several failures from one machine, grouped sampling — that assumption is wrong and the naive errors are too small. The **Lin-Wei sandwich** [LinWei1989reg]_ (or "robust") variance corrects for it. Writing :math:`H` for the information matrix and :math:`s_c` for the sum of a cluster's score contributions, the robust covariance is

.. math::

    V_{\text{robust}} = H^{-1} \left( \sum_{c} s_c s_c^{\top} \right) H^{-1},

which reduces to the usual variance when there is one observation per cluster and there is no within-cluster correlation. Since the dfbeta residual of an observation is its score residual times :math:`H^{-1}`, this is the same as summing the dfbeta residuals within each cluster, :math:`D_c = H^{-1} s_c`, and forming :math:`\sum_c D_c D_c^{\top}` — which is how surpyval computes it.

The intuition for why clustering matters: if every observation were accidentally entered twice, a naive analysis would think it had twice the data and shrink the standard errors by :math:`\sqrt 2`; declaring each pair a cluster tells the sandwich that the copies carry no new information, and the error returns to its correct size. For a start-stop (time-varying-covariate) Cox fit the rows of one subject are correlated by construction, so the robust variance clusters by subject unless told otherwise. Counts ``n`` are *frequency* weights here as everywhere in surpyval: a row with ``n = 3`` is three independent observations (three clusters, unless ``cluster=`` groups them), so the robust errors — like the fit, the proportional-hazards test's ranks and the Buckley-James bootstrap — are exactly those of the data written out one row per observation.

Shared frailty
--------------

Cluster-robust errors *correct* for within-cluster correlation but do not *model* it. A **shared-frailty** model does the opposite: it introduces the correlation explicitly through an unobserved random effect [Hougaard2000reg]_. Each group :math:`g` (a manufacturing lot, a site, a repairable unit) is given a **frailty** :math:`u_g` — a random multiplier shared by every member of the group — acting on the hazard:

.. math::

    h\bigl(t \mid Z, u_g\bigr) = u_g \, h_0(t) \, e^{\beta' Z},

with the frailties drawn once per group from a Gamma distribution of mean 1 and variance :math:`\theta`. The frailty is the survival analogue of a random intercept: it absorbs whatever unmeasured feature makes a whole group fail faster or slower than its covariates predict, and :math:`\theta` measures that between-group variability (:math:`\theta = 0` recovers ordinary proportional hazards). This is the *conditional* / random-effects counterpart of the *marginal* cluster-robust correction above — same within-group correlation, modelled rather than merely accounted for.

Because the frailty multiplies the *cumulative* hazard, a Gamma frailty integrates out of a group's likelihood in closed form. Writing :math:`D_g` for the number of events in group :math:`g` and :math:`H_g = \sum_{j \in g} e^{\beta' z_j} H_0(t_j)` for the sum of its members' cumulative hazards, the group contributes

.. math::

    \sum_{\text{events}} \log\!\bigl(h_0 \, e^{\beta' Z}\bigr)
    - \tfrac{1}{\theta}\log\theta - \log\Gamma\!\bigl(\tfrac{1}{\theta}\bigr)
    + \log\Gamma\!\bigl(D_g + \tfrac{1}{\theta}\bigr)
    - \bigl(D_g + \tfrac{1}{\theta}\bigr)\log\!\bigl(H_g + \tfrac{1}{\theta}\bigr)

to the marginal log-likelihood, which is maximised jointly over the baseline parameters, :math:`\beta`, and :math:`\theta`. The same conjugacy makes the **posterior** frailty of an observed group a closed form, :math:`\hat u_g = (D_g + 1/\theta)/(H_g + 1/\theta)` — an empirical-Bayes estimate shrunk toward 1, larger for groups that fail early. Standard errors come from the Hessian of the marginal likelihood (exact; numerical where the variance sits at its limit of 0 and the exact one is singular); the Wald interval for :math:`\theta` (and for the positive baseline parameters) is formed on the log scale so it stays positive. The frailty can also be log-normal (integrated numerically), inverse Gaussian or positive stable (``family=``), and the *baseline* any continuous surpyval distribution, via ``Frailty(distribution)``. Left- and interval-censored rows and late entry are taken too, but for left- and interval-censored rows with a positive stable frailty.

The distinction between the two curves the model can draw matters. Integrating the frailty out gives the **marginal** (population-averaged) survival of a unit from an *unknown* group, :math:`S(t \mid Z) = (1 + \theta \, e^{\beta' Z} H_0(t))^{-1/\theta}` — a Laplace transform of the frailty distribution, and always heavier-tailed than the baseline. Conditioning on a value :math:`u` gives :math:`S(t \mid Z, u) = e^{-u \, e^{\beta' Z} H_0(t)}`, used with :math:`\hat u_g` to predict a *new* member of an *already-observed* group. That is a plug-in of the posterior *mean*: the group's frailty is still uncertain after its data (its posterior is a Gamma with shape :math:`D_g + 1/\theta` and rate :math:`H_g + 1/\theta`), and averaging over that posterior instead gives :math:`\bigl(1 + \theta\, e^{\beta' Z} H_0(t) / (1 + \theta H_g)\bigr)^{-(D_g + 1/\theta)}`, which has a slightly heavier tail. The two agree closely for a group with many events, whose frailty is well determined. A subtle consequence is that a mixture of groups makes the **population** hazard bend down over time even when every group's hazard rises, because the frail groups fail first and leave robust survivors — so an apparent decreasing hazard can be a heterogeneity artifact rather than a real one. Identification requires within-group replication: with a single group, or one observation per group, :math:`\theta` is confounded with the baseline shape and cannot be estimated.

The same selection effect changes what the coefficients mean. The marginal hazard is

.. math::

    h(t \mid Z) = \frac{e^{\beta' Z} h_0(t)}{1 + \theta\, e^{\beta' Z} H_0(t)},

so the *population* hazard ratio between two covariate values starts at :math:`e^{\beta}` and shrinks towards 1 over time, even though *within* every group it is exactly :math:`e^{\beta}`. :math:`\beta` in a frailty model is a within-group (conditional) effect, and it is typically larger in magnitude than the coefficient an ordinary PH fit reports on the same data. The cell below shows the bending for a baseline whose hazard increases, with :math:`\theta = 1`:

.. jupyter-execute::

    from surpyval import Weibull

    t = np.linspace(0.01, 30, 300)
    h0, H0 = Weibull.hf(t, 10, 1.5), Weibull.Hf(t, 10, 1.5)
    for theta in [0.0, 0.5, 1.0]:
        plt.plot(t, h0 / (1 + theta * H0), label=f'theta = {theta:g}')
    plt.xlabel('t'); plt.ylabel('population (marginal) hazard'); plt.legend()
    plt.show()

Every group's hazard is the rising :math:`\theta = 0` curve times its own :math:`u_g`, yet the population hazard for :math:`\theta = 1` rises and then falls. As :math:`\theta \to 0` the marginal cumulative hazard :math:`\log(1 + \theta e^{\beta' Z} H_0)/\theta` tends continuously to the proportional-hazards one, :math:`e^{\beta' Z} H_0(t)`, and surpyval's marginal predictions switch to that limit when :math:`\theta` is numerically zero. Because :math:`\theta` cannot be negative, data with no between-group heterogeneity push the estimate onto that boundary, where the Wald interval is no longer meaningful (the log-scale interval degenerates to :math:`[0, \infty)` or to a single point). A :math:`\hat\theta` at or very near zero says the grouping explains nothing beyond the covariates, and the frailty fit then reproduces the ordinary proportional-hazards fit — same baseline, coefficients and likelihood: fit and report that model instead.

Stratification
--------------

When proportional hazards fails for a *nuisance* covariate — a study site, a batch, a device generation you would rather not model — the standard remedy is **stratification**: allow a separate baseline hazard :math:`h_{0,g}(t)` for each stratum :math:`g` while sharing the coefficients :math:`\beta`. Because the partial likelihood is summed *within* strata, risk sets never cross a stratum boundary and the nuisance factor is removed from the comparison without ever estimating its effect. The Cox partial likelihood factorises across strata, so this is a small change to the estimation with a large gain in robustness:

.. math::

    \ell(\beta) = \sum_{g} \ell_g(\beta),

each :math:`\ell_g` being the ordinary partial likelihood of stratum :math:`g` alone. There is one Breslow baseline per stratum, so a prediction must say which stratum it is for. The price is that the stratifying variable gets no coefficient — you learn nothing about its effect, which is the point when it is a nuisance and a loss when it is not. ``diagnose()`` and ``summary(robust=True)`` take a stratified fit too.

Time-varying covariates
-----------------------

A covariate can change *during* a subject's follow-up — a dose is raised, a treatment begins, a machine is moved to a harsher environment. Such a covariate path is represented in the **counting-process (start-stop) format**: each subject contributes one row per interval :math:`(x_l, x_r]` on which its covariate vector is constant, and only the interval ending at the subject's event carries the terminal status. surpyval writes this with its usual vocabulary — the subject id ``i``, the interval bounds ``xl`` / ``xr``, and the censoring flag ``c`` (``0`` event, ``1`` right-censored interval end). A subject's rows may not overlap, it may have at most one event, and that event must be on its last interval; gaps between intervals are allowed for the hazard-based families (the subject is simply not at risk in the gap). Equivalently the path can be given as a **timeline** — one row per covariate change, each value holding until the next row, with the first time the entry and the last row carrying the exit time and status — which surpyval expands into the same intervals.

**Fitting.** Whether a subject's episodes can be fitted as if they were independent observations depends on the family. Where the cumulative hazard is *additive over disjoint intervals* — proportional hazards, additive hazards, proportional odds, and (semi-parametric) Cox — a subject splits **exactly** into one left-truncated (delayed-entry) observation per constant-covariate interval:

.. math::

    H\bigl(x_r \mid Z\bigr) - H\bigl(x_l \mid Z\bigr)

is the interval's contribution and the subject's likelihood is the product over its intervals, so the ordinary maximum-likelihood fitter recovers the same estimate from the reshaped rows (the *episode-splitting identity*). Accelerated failure time is different: the covariate rescales the *time axis*, so the baseline is evaluated at the subject's accumulated **accelerated age** :math:`\psi = \sum_k e^{\beta' z_k}\,(b_k - a_k)`, and the episode entry ages in that sum depend on :math:`\beta`. The episodes therefore do not separate into independent rows, and AFT is fitted with a dedicated accumulated-age likelihood that re-accumulates :math:`\psi` per subject on each optimiser step.

For AFT the subject's contribution is

.. math::

    \bigl[e^{\beta' z_{\text{last}}}\, h_0(\psi)\bigr]^{\delta}\, e^{-H_0(\psi)},
    \qquad \psi = \int_0^{T} e^{\beta' Z(u)}\, du ,

with :math:`\delta = 1` for a subject whose last interval ends in failure. The integral runs from time zero, which has a consequence: the accelerated age accumulated *before* a subject entered observation, or during a gap in its record, depends on covariate values that were never observed. Rather than guess them, surpyval's AFT time-varying fit requires each subject's intervals to start at 0 and to be contiguous, and refuses delayed entry and gaps with an error that points to the Cox time-varying fit, whose risk-set likelihood never needs the unobserved history. Information criteria for this fit count subjects, not interval rows.

**Evaluation.** Given an already-fitted model and a covariate path :math:`Z(t)`, the survival :math:`S(t \mid Z(\cdot))` is exact when the path is **piecewise-constant** (a step function). For proportional and additive hazards and proportional odds (and Cox) it is the sum of the per-segment cumulative-hazard increments; for AFT it is the baseline evaluated at the accumulated accelerated age. A continuously-varying covariate would break the exactness of these segment sums, so the step-valued requirement is a correctness precondition, not a convenience. Unlike some packages, surpyval is willing to evaluate a model along a *future* covariate path — because that path is *supplied* as a plan or hypothesis (mission phases, a duty cycle, a scheduled load), making :math:`S(t \mid Z(\cdot))` a well-posed conditional question rather than a claim to know the future.

Two details of the evaluation are worth knowing. For Cox, the baseline hazard jumps at observed event times, and a jump that falls exactly on a covariate change time is weighted by the *old* covariate — the same ``(x_l, x_r]`` convention as the fit, where a unit is still at risk at the end of its interval. And conditional survival — the probability of surviving to :math:`x` for a unit already known to have survived to age :math:`g` along the same path — is

.. math::

    S(x \mid T > g, Z(\cdot)) = \exp\bigl(-[H(x \mid Z(\cdot)) - H(g \mid Z(\cdot))]\bigr), \qquad x \ge g .

**Identifiability.** A time-varying covariate's effect is estimated from contrast between units at the same time: at each failure, did the unit that failed carry a different covariate value from the others still at risk? If every unit follows the same covariate path on the same clock, the covariate is perfectly confounded with time and its coefficient cannot be separated from the baseline. Staggered starts, different schedules and idle periods are what make the effect measurable.

Validating a survival predictor
-------------------------------

Information criteria (AIC, BIC) compare how well models fit the data they were trained on. To judge how well a model *predicts*, it must be scored on held-out data, and the metrics must account for censoring. Two right-censored-standard measures are used, both handling censoring by inverse-probability-of-censoring weighting (IPCW):

- The **Brier score** :math:`BS(t)` is the weighted mean squared error between the predicted survival :math:`S(t \mid Z)` and the survival indicator :math:`\mathbb{1}(T > t)`; the **integrated Brier score** averages it over a time grid. Lower is better, and a useful model scores below the marginal Kaplan-Meier reference.
- The **time-dependent AUC** (Uno's cumulative/dynamic estimator) measures discrimination as a function of the horizon — the probability that a subject who has failed by :math:`t` was assigned a higher risk than one still event-free. 0.5 is chance, 1.0 is perfect.

IPCW works by up-weighting the subjects whose outcome is known at :math:`t` by the inverse of their probability of not having been censored yet, estimated by a Kaplan-Meier of the *censoring* times, so the scored sample stands in for the full one. A subject still event-free at :math:`t` gets weight :math:`1/\hat G(t)`; an event at :math:`x_i \le t` gets :math:`1/\hat G(x_i-)`, the probability of being uncensored just before :math:`x_i`. An event and a censoring at the same time are recorded as an event, so the censoring Kaplan-Meier takes the event to come first (it is not at risk of being censored at its own time) and a censoring tied with an event does not count against it. The metrics are model-agnostic: they take a matrix of predicted survival probabilities, so parametric, semi-parametric and tree-based predictors can be compared on the same footing (see :doc:`comparison_and_validation`).

Concordance
^^^^^^^^^^^

The oldest discrimination measure is **Harrell's concordance index** [Harrell1982reg]_. It asks, over every *comparable* pair of subjects, whether the model ranked them correctly: the one that failed first should have the higher risk score. A pair is comparable when the earlier time is an observed failure — if the earlier subject was censored we do not know who failed first. Then

.. math::

    C = \frac{\#\{\text{concordant pairs}\} + \tfrac12\, \#\{\text{pairs with tied scores}\}}{\#\{\text{comparable pairs}\}},

with 0.5 for a random ranking and 1 for a perfect one. Ties in *time* need conventions. A failure and a censoring at the same time form a fully comparable pair, because the censored subject is known to have outlived the failure (so a lower score for the failure counts 0, not 0.5), and two censorings at the same time are not comparable. Two failures at the same time are where the conventions differ. By default surpyval follows Therneau, as R's ``survival::concordance`` and lifelines do (``ties="therneau"``): neither subject outlived the other, so the pair is not comparable. Harrell's original definition (``ties="harrell"``) counts the pair, 1 if the scores tie and 0.5 otherwise. The two agree on data without tied failure times; for a Cox model of the lung data on age, sex and ECOG score, whose 28 pairs of tied deaths make the difference, Therneau's gives 0.6371 (R and lifelines too) and Harrell's 0.6369. For a proportional hazards model the linear predictor :math:`\beta' Z` is a natural risk score. :math:`C` measures ranking only — a model can have an excellent :math:`C` and badly miscalibrated survival probabilities, which is what the Brier score is for. A four-subject example shows the counting:

.. jupyter-execute::

    from surpyval.metrics import concordance_index as score

    x_c = [1.0, 2.0, 3.0, 4.0]
    c_c = [0, 1, 0, 0]              # the second subject is censored at 2
    risk = [0.9, 0.2, 0.5, 0.1]     # higher score = expected to fail earlier
    # comparable pairs: (1,2) (1,3) (1,4) (3,4); (2,*) are not, 2 was censored
    # all four are ranked correctly
    score(x_c, c_c, risk)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert score(x_c, c_c, risk) == 1.0
    # the lung numbers quoted above (R survival 3.5.8: 0.637135493)
    import surpyval as _sp
    from surpyval.datasets import load_lung as _load_lung
    _lung = _load_lung().dropna(subset=["ph.ecog"])
    _lung["censored"] = 1 - _lung["status"]
    _cox = _sp.CoxPH.fit_from_df(_lung, x_col="time", c_col="censored",
                                 Z_cols=["age", "sex", "ph.ecog"])
    assert round(_cox.concordance(), 4) == 0.6371
    assert round(_cox.concordance(ties="harrell"), 4) == 0.6369
    _ev = _lung["time"][_lung["censored"] == 0].value_counts()
    assert (_ev * (_ev - 1) // 2).sum() == 28

**How sure is C, and Uno's version.** A C computed from a sample is an estimate, and the
question that follows is how far it could move with another sample. ``concordance``
gives it a standard error and a confidence interval, as R's ``survival::concordance``
reports its ``var``: the *infinitesimal jackknife* asks how much :math:`C` changes when one
subject's weight is nudged, and adds up the squares of those changes. With :math:`N_i` the
subject's share of the concordant pairs (a tied score counting half), :math:`M_i` its share of
the comparable pairs and :math:`M` all comparable pairs,

.. math::

    d_i = \frac{N_i - C\, M_i}{M}, \qquad \widehat{\operatorname{var}}(C) = \sum_i d_i^2 .

Harrell's :math:`C` has a quieter weakness: censoring decides which pairs are comparable.
When many subjects are censored early, the comparable pairs are mostly early failures, so
:math:`C` mostly describes how well the score ranks early failures, and two studies with the
same model but different follow-up get different values. **Uno's C** (Uno, Cai, Pencina,
D'Agostino and Wei, 2011) weights each comparable pair by how unlikely it was to survive the
censoring, :math:`1 / \hat G(t_i-)^2`, where :math:`\hat G` is the Kaplan-Meier estimate of
the chance of being still uncensored and :math:`t_i` the pair's failure time. The late pairs
that censoring thinned out then count as much as they would have without it, and the estimate
no longer depends on the censoring pattern (if censoring is independent of the score). Because
:math:`\hat G` falls towards 0 at the end of follow-up, the weights blow up there, so Uno's C is
used up to a horizon :math:`\tau` where enough subjects remain: ``tau=`` keeps only the pairs
whose failure is at or before it (R's ``ymax``):

.. math::

    C_\tau = \frac{\sum_{i,j} \delta_i\, \hat G(t_i-)^{-2}\, I(t_i < t_j,\ t_i \le \tau)
        \left[I(r_i > r_j) + \tfrac12 I(r_i = r_j)\right]}
        {\sum_{i,j} \delta_i\, \hat G(t_i-)^{-2}\, I(t_i < t_j,\ t_i \le \tau)} .

Two models scored on the same subjects have correlated C's, so their difference cannot be
tested as if they were independent; ``compare_concordance`` uses the subjects' influences on
both, :math:`\widehat{\operatorname{var}}(C_a - C_b) = \sum_i (d_{a,i} - d_{b,i})^2`, and a
normal test, as ``survival::concordance(fit_a, fit_b)`` does. These reproduce R's estimates
and standard errors (``timewt = "n"`` for Harrell, ``"n/G2"`` for Uno) to rounding:

.. jupyter-execute::

    import surpyval as sp
    from surpyval.datasets import load_lung
    from surpyval.metrics import compare_concordance

    lung = load_lung().dropna(subset=["ph.ecog"])
    lung["censored"] = 1 - lung["status"]
    cox = sp.CoxPH.fit_from_df(lung, x_col="time", c_col="censored",
                               Z_cols=["age", "sex", "ph.ecog"])
    harrell = cox.concordance()
    uno = cox.concordance(weighting="uno", tau=500)
    print("Harrell: %.4f (SE %.4f)" % (harrell.estimate, harrell.se))
    print("Uno, tau = 500 days: %.4f (SE %.4f)" % (uno.estimate, uno.se))

    # does the ECOG score alone rank the patients as well as the model?
    lp = lung[["age", "sex", "ph.ecog"]].to_numpy() @ cox.beta
    compare_concordance(lung["time"], lung["censored"], lp, lung["ph.ecog"])

.. jupyter-execute::
    :hide-code:
    :hide-output:

    # R survival 3.8.12: concordance(coxph(...)) 0.637135, sqrt(var) 0.025068
    assert round(harrell.estimate, 4) == 0.6371
    assert round(harrell.se, 4) == 0.0251

**A concordance free of censoring, and D.** Under proportional hazards the model itself says
how likely each pair is to be concordant: of two subjects with linear predictors
:math:`\eta_i > \eta_j`, the first fails first with probability
:math:`1 / (1 + e^{-(\eta_i - \eta_j)})`, whatever the baseline. **Gönen and Heller's
concordance probability** (2005) averages that over every pair,

.. math::

    K = \frac{2}{n (n - 1)} \sum_{i < j} \frac{1}{1 + e^{-|\eta_i - \eta_j|}},

so it needs no event times and no censoring weights, and does not change with the follow-up as
Harrell's C does; the price is that it is only as right as the proportional hazards model.
``gonen_heller_concordance`` takes a fitted ``CoxPH`` model (or ``Z``, ``beta`` and ``cov``
from any proportional hazards fit) and gives Gönen and Heller's asymptotic standard error,
which includes the uncertainty of :math:`\hat\beta`, as R's ``CPE::phcpe(fit, CPE.SE = TRUE)``.
A pair of equal scores counts one half. When the score has only a few levels most pairs are tied,
and that pulls K towards one half however well the levels are separated; ``ties="exclude"`` leaves
those pairs out (``out.ties = TRUE`` in ``CPE``), with a standard error of its own.

**Royston and Sauerbrei's D** (2004) measures how far apart a score puts the subjects: it ranks
them by the score, replaces the ranks with the expected order statistics of a standard normal,
and fits a Cox model of the times on those. D, the coefficient times :math:`\sqrt{8/\pi}`, is
the log hazard ratio between the halves of the score split at its median, and
:math:`R^2_D = (D^2 / \kappa^2) / (\pi^2/6 + D^2/\kappa^2)` (:math:`\kappa^2 = 8/\pi`) is the
share of the variation of the log hazard that the score explains. Only the ranks count, so
``royston_d(x, c, risk)`` takes any model's risk score and new data, as
``survival::royston`` does:

.. jupyter-execute::

    import numpy as np
    from surpyval.metrics import gonen_heller_concordance, royston_d

    gh = gonen_heller_concordance(cox)
    print("Gönen-Heller K: %.4f (SE %.4f)" % (gh, gh.se))
    d = royston_d(lung["time"], lung["censored"], lp)
    print("D: %.4f (SE %.4f), R2_D: %.4f" % (d.D, d.se, d.r2))

.. jupyter-execute::
    :hide-code:
    :hide-output:

    # R 4.3.3: CPE 1.6.3 phcpe(fit, CPE.SE = TRUE) 0.624251, 0.021158;
    # survival 3.5-8 royston(fit) D 0.739598, se(D) 0.137660, R.D 0.115505
    assert round(float(gh), 4) == 0.6243 and round(gh.se, 4) == 0.0212
    assert round(d.D, 4) == 0.7396 and round(d.r2, 4) == 0.1155

Survival trees and forests
^^^^^^^^^^^^^^^^^^^^^^^^^^

All the families above impose a structure — a link function, a linear predictor. A **survival tree** imposes none: it recursively splits the data on one covariate at a time, at the threshold that best separates the survival of the two halves, and fits a survival model in each leaf [LeBlancCrowley1993reg]_. A prediction for a new unit drops it down the tree to a leaf and returns that leaf's distribution. Trees find interactions and thresholds by themselves ("high temperature matters, but only for the old design"), at the cost of being step functions of the covariates and of being unstable — a slightly different sample can grow a different tree.

surpyval's trees couple the split rule with the leaf model (``kind=``):

- ``"non-parametric"`` scores a candidate split by the standardised **log-rank** statistic between the two children,

  .. math::

      L = \frac{\sum_j \bigl(d_{j,L} - Y_{j,L}\, d_j / Y_j\bigr)}
      {\sqrt{\sum_j \frac{Y_{j,L}}{Y_j}\Bigl(1 - \frac{Y_{j,L}}{Y_j}\Bigr)\frac{Y_j - d_j}{Y_j - 1}\, d_j}},

  summed over the pooled distinct times, with :math:`d` deaths and :math:`Y` numbers at risk (left child and total). The at-risk counts use the same ``(entry, exit]`` convention as everywhere else, so left truncation is handled; the leaves are Nelson-Aalen estimates.

  A risk-set statistic only exists for observed and right-censored data. For left- and interval-censored data the tree uses the score form of the same test instead [Finkelstein1986reg]_: at each node it fits the pooled Turnbull estimate :math:`\hat S` once, gives each unit whose event lies in :math:`(L, R]` the log-rank score

  .. math::

      c_i = \frac{\hat S(L)\log \hat S(L) - \hat S(R)\log \hat S(R)}{\hat S(L) - \hat S(R)}

  (so :math:`\log \hat S(L)` if right censored at :math:`L`, :math:`1 + \log \hat S(t)` if observed at :math:`t`, and the :math:`L \to 0` limit if left censored), and scores a split by the standardised sum of the left child's scores, :math:`|\sum_{i \in L} c_i - n_L \bar c| / \sqrt{\tfrac{n_L n_R}{n(n-1)}\sum_i (c_i - \bar c)^2}`, with its permutation variance. :math:`\hat S` is taken as :math:`e^{-\hat H}`, where :math:`\hat H` is the Nelson-Aalen hazard of the Turnbull estimate's expected risk sets and events; this keeps every score finite (a Kaplan-Meier type estimate reaches zero at a last observed failure, whose score would be :math:`-\infty`). On right-censored data the scores are then exactly the log-rank scores :math:`\delta_i - \hat H(x_i)`, whose sum over a child is the log-rank numerator, so the two splits agree asymptotically. The leaves are Turnbull estimates. The same split is used for right-truncated data, whose units are seen only because they failed in time and so have no risk sets either. A unit observable only if its event falls in a window :math:`(t_l, t_r]` contributes the conditional likelihood :math:`P(L < T \le R)/P(t_l < T \le t_r)`, and its score is the score of that: with :math:`g(a, b)` the score above for an event in :math:`(a, b]`,

  .. math::

      c_i = g\bigl(\max(L, t_l), \min(R, t_r)\bigr) - g(t_l, t_r),

  with :math:`\hat S` from the Turnbull estimate fitted with the truncation. Under left truncation the window term is :math:`\log \hat S(t_l)`, so on observed and right-censored data the scores are the delayed-entry martingale residuals :math:`\delta_i - [\hat H(x_i) - \hat H(t_{l,i})]` [FuSimonoff2017reg]_. Subtracting the window's score is what keeps the test honest when the truncation depends on a covariate: a score of a conditional likelihood has mean zero given the window, so a covariate that only delays entry, or brings forward the right-truncation time, is not mistaken for one that changes survival (in simulations, without the window term such a covariate was significant at the 5% level in 39% of data sets with delayed entry and 49% with right truncation; with it, in 0.5% and 3%). Under right truncation the data only identify the distribution of failures before the largest truncation time, and that is the distribution whose proportional-hazards alternative the split tests.
- ``"weibull"`` (the default) and ``"exponential"`` score a split by the gain in the maximised full log-likelihood of a Weibull (or exponential [DavisAnderson1989reg]_) model in each child. Because it uses the full likelihood of the proportional hazards section, this works for every kind of censoring and truncation; the leaves are the fitted Weibull or exponential models. On observed and right-censored data each child's maximum is found directly rather than by an optimiser: the exponential rate is :math:`\hat\lambda = r / \sum_i n_i x_i` (:math:`r` the failures), and at a fixed Weibull shape :math:`\beta` the likelihood is maximised by :math:`\hat\alpha^\beta = \sum_i n_i x_i^\beta / r`, which leaves the concave one-dimensional profile :math:`\ell_p(\beta) = r \log\beta - r \log(\sum_i n_i x_i^\beta / r) + (\beta - 1)\sum_{\text{failures}} n_i \log x_i - r`, maximised by Newton steps. Any split, even of pure noise, raises the in-sample likelihood, so these trees keep splitting until their leaves are too small: what a forest of deep trees wants, but not a single tree. A split adds the working model's :math:`k` parameters (1 for the exponential, 2 for the Weibull), and ``min_split_gain`` asks for a gain :math:`\ell_L + \ell_R - \ell` above a number, above :math:`k` (``"aic"``: the split lowers Akaike's criterion) or above :math:`k \log(d) / 2` (``"bic"``, :math:`d` the node's failures). Neither is a test, since the split is the best of many cuts; the conditional-inference stop below is.

Choosing the split by the best cut over every covariate (``selection="greedy"``, the default) has two known faults. A covariate with many distinct values offers many more cuts than one with a few, so by chance alone its best cut looks better: greedy search prefers continuous covariates whether or not they matter. And it always finds a cut, so the tree has to be stopped by its size. **Conditional inference** (``selection="ctree"``) separates choosing the covariate from choosing its cut [Hothorn2006reg]_. At each node every unit gets a score from the node's split statistic, computed once: the log-rank scores above for ``"non-parametric"`` (with delayed entry :math:`\delta_i - [\hat H(x_i) - \hat H(t_{l,i})]`, whose sum over a child is again :math:`O - E`), and for ``"exponential"`` and ``"weibull"`` each unit's contribution to the score :math:`\partial \ell_i / \partial \theta` of the working model at the node's pooled estimate (one score for :math:`\log \lambda`, two for :math:`(\log \alpha, \log \beta)`), as in model-based recursive partitioning [Zeileis2008reg]_. For a cut leaving :math:`m` of :math:`N` units on the left, the sum :math:`T_m` of the left child's centred scores has permutation covariance :math:`\frac{m(N-m)}{N(N-1)}\sum_i (h_i - \bar h)(h_i - \bar h)^\top`, and :math:`Q_m = T_m^\top \Sigma_m^{+} T_m` is maximised over the covariate's allowed cuts: the maximally selected statistic [LausenSchumacher1992reg]_, which, like the tree, depends on a covariate only through the order of its values. Its p-value accounts for the number of cuts: the standardised statistics at successive cuts form, asymptotically, a Gauss-Markov chain with correlation :math:`\sqrt{m_{k-1}(N - m_k)/(m_k(N - m_{k-1}))}` between neighbours, and surpyval computes the probability that the chain's maximum exceeds the observed one exactly for that chain, by quadrature, rather than by the Hunter-Worsley bound of ``maxstat`` [HothornLausen2003reg]_, which is about twice too large for a continuous covariate. One cut gives the plain :math:`\chi^2` p-value, many close cuts not much more than a few independent ones. The covariate with the smallest p-value is chosen, and the node is split, at that covariate's best cut by the kind's criterion, only if the p-value times the number of covariates tested (Bonferroni) is below ``alpha_split`` (0.05 by default); otherwise the node is a leaf. On data with no effect the tree then usually stays a single leaf, and a covariate with two values competes on equal terms with continuous noise.

A **random survival forest** [Ishwaran2008reg]_ averages many trees, each grown on a bootstrap resample of the data and allowed to consider only a random subset of the covariates at each split. The averaging trades the high variance of a single deep tree for a little bias, and usually predicts much better. The forest's survival curve is the average of the trees' leaf survival curves (or, optionally, the survival implied by their averaged cumulative hazards), and its risk score for concordance is the leaf cumulative hazard summed over the evaluation times. Because every tree is grown without about a third of the rows, each row can be scored by the trees that never saw it: the forest's out-of-bag log-likelihood is the mean of those rows' full likelihoods (density, survival, failure or interval probability, over the truncation probability), an estimate of how well it predicts new data for every kind of censoring, and shuffling one covariate among the out-of-bag rows and measuring the drop gives its permutation importance [Breiman2001reg]_. In surpyval both live in ``surpyval.ml`` (see :doc:`surpyval.ml`).

Choosing a model
^^^^^^^^^^^^^^^^

There is no universally best family, but the questions below settle most cases.

- **Is the effect a constant multiple of the risk?** Fit a Cox model and run the Grambsch-Therneau test. If it passes, proportional hazards is a defensible and very interpretable default, and a Cox fit makes no assumption about the baseline.
- **Do you need to extrapolate in time, or predict the full distribution?** Cox cannot predict beyond the observed times. Use a parametric family, and choose the baseline by likelihood (AIC/BIC) and by comparing the fitted curves with non-parametric estimates.
- **Is the mechanism "the covariate speeds the clock up"?** Use AFT — a stress that accelerates a physical process — or, when the covariate is a controlled stress with a known physical law and you must extrapolate to use conditions, accelerated life. Remember that for a Weibull, AFT and PH are the same model.
- **Does the effect fade over time?** Proportional odds represents exactly that; a PH model forced onto such data reports a time-averaged hazard ratio.
- **Is the question about excess risk?** Additive hazards reports risk differences, in units of failures per unit time.
- **Are units grouped?** For honest standard errors, cluster-robust errors; to model and quantify the between-group variation (and to predict for a known group), a shared frailty; for a nuisance grouping that violates PH, stratification.
- **Do covariates change during follow-up?** The start-stop format, with Cox, PH, AH, PO or AFT.
- **Is the covariate structure unknown or strongly non-linear?** A random survival forest, validated on held-out data, and compared against a simpler model on the same metrics.

Whatever the choice, check it: residuals and the PH test for the assumption, information criteria for the fit, and held-out Brier scores, AUC and concordance for prediction. For worked examples on how to do regression analysis — including checking the proportional hazards assumption, robust and stratified fits, and validating predictions — see the :doc:`Regression Modelling with SurPyval` page.

.. rubric:: References

.. [Cox1972reg] Cox, D.R., 1972. Regression models and life-tables. *Journal of the Royal Statistical Society: Series B*, 34(2), pp.187-220.

.. [Breslow1974reg] Breslow, N., 1974. Covariance analysis of censored survival data. *Biometrics*, 30(1), pp.89-99.

.. [Efron1977reg] Efron, B., 1977. The efficiency of Cox's likelihood function for censored data. *Journal of the American Statistical Association*, 72(359), pp.557-565.

.. [DeLong1994reg] DeLong, D.M., Guirguis, G.H. and So, Y.C., 1994. Efficient computation of subset selection probabilities with application to Cox regression. *Biometrika*, 81(3), pp.607-611.

.. [Gail1981reg] Gail, M.H., Lubin, J.H. and Rubinstein, L.V., 1981. Likelihood calculations for matched case-control studies and survival studies with tied death times. *Biometrika*, 68(3), pp.703-707.

.. [KalbfleischPrentice2002reg] Kalbfleisch, J.D. and Prentice, R.L., 2002. *The Statistical Analysis of Failure Time Data*, 2nd ed. Wiley.

.. [Bennett1983reg] Bennett, S., 1983. Analysis of survival data by the proportional odds model. *Statistics in Medicine*, 2(2), pp.273-277.

.. [LinYing1994reg] Lin, D.Y. and Ying, Z., 1994. Semiparametric analysis of the additive risk model. *Biometrika*, 81(1), pp.61-71.

.. [ScheikeZhang2002reg] Scheike, T.H. and Zhang, M.-J., 2002. An additive-multiplicative Cox-Aalen regression model. *Scandinavian Journal of Statistics*, 29(1), pp.75-88.

.. [BuckleyJames1979reg] Buckley, J. and James, I., 1979. Linear regression with censored data. *Biometrika*, 66(3), pp.429-436.
.. [Tsiatis1990reg] Tsiatis, A. A., 1990. Estimating regression parameters using linear rank tests for censored data. *Annals of Statistics*, 18(1), pp.354-372.
.. [Jin2003reg] Jin, Z., Lin, D. Y., Wei, L. J. and Ying, Z., 2003. Rank-based inference for the accelerated failure time model. *Biometrika*, 90(2), pp.341-353.
.. [BrownWang2007reg] Brown, B. M. and Wang, Y.-G., 2007. Induced smoothing for rank regression with censored survival times. *Statistics in Medicine*, 26(4), pp.828-836.

.. [GrambschTherneau1994reg] Grambsch, P.M. and Therneau, T.M., 1994. Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, 81(3), pp.515-526.

.. [TherneauGrambsch2000reg] Therneau, T.M. and Grambsch, P.M., 2000. *Modeling Survival Data: Extending the Cox Model*. Springer.

.. [LinWei1989reg] Lin, D.Y. and Wei, L.J., 1989. The robust inference for the Cox proportional hazards model. *Journal of the American Statistical Association*, 84(408), pp.1074-1078.

.. [Hougaard2000reg] Hougaard, P., 2000. *Analysis of Multivariate Survival Data*. Springer.

.. [Harrell1982reg] Harrell, F.E., Califf, R.M., Pryor, D.B., Lee, K.L. and Rosati, R.A., 1982. Evaluating the yield of medical tests. *JAMA*, 247(18), pp.2543-2546.

.. [LeBlancCrowley1993reg] LeBlanc, M. and Crowley, J., 1993. Survival trees by goodness of split. *Journal of the American Statistical Association*, 88(422), pp.457-467.

.. [Finkelstein1986reg] Finkelstein, D.M., 1986. A proportional hazards model for interval-censored failure time data. *Biometrics*, 42(4), pp.845-854.

.. [FuSimonoff2017reg] Fu, W. and Simonoff, J.S., 2017. Survival trees for left-truncated and right-censored data, with application to time-varying covariate data. *Biostatistics*, 18(2), pp.352-369.

.. [Breiman2001reg] Breiman, L., 2001. Random forests. *Machine Learning*, 45(1), pp.5-32.

.. [DavisAnderson1989reg] Davis, R.B. and Anderson, J.R., 1989. Exponential survival trees. *Statistics in Medicine*, 8(8), pp.947-961.

.. [Ishwaran2008reg] Ishwaran, H., Kogalur, U.B., Blackstone, E.H. and Lauer, M.S., 2008. Random survival forests. *The Annals of Applied Statistics*, 2(3), pp.841-860.

.. [Hothorn2006reg] Hothorn, T., Hornik, K. and Zeileis, A., 2006. Unbiased recursive partitioning: a conditional inference framework. *Journal of Computational and Graphical Statistics*, 15(3), pp.651-674.

.. [Zeileis2008reg] Zeileis, A., Hothorn, T. and Hornik, K., 2008. Model-based recursive partitioning. *Journal of Computational and Graphical Statistics*, 17(2), pp.492-514.

.. [LausenSchumacher1992reg] Lausen, B. and Schumacher, M., 1992. Maximally selected rank statistics. *Biometrics*, 48(1), pp.73-85.

.. [HothornLausen2003reg] Hothorn, T. and Lausen, B., 2003. On the exact distribution of maximally selected rank statistics. *Computational Statistics & Data Analysis*, 43(2), pp.121-137.
