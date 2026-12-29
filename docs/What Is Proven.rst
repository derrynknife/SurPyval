What Is Proven
==============

*In short.* For many models SurPyval does not search for the best fit. It works the
answer out, and says how much better any other parameters could be for your data. For
some of these models the mathematics is **proven**: every step of it has been checked by
`Lean <https://lean-lang.org>`__, a program that accepts a proof only if nothing is
missing. Only that is called proven on this page.

Why that matters
----------------

A fit asks for the parameters that are best by some measure, most often the
likelihood. The usual way to find them is a search: start somewhere, and climb until
no step gains anything. A search can go wrong without a sign of it. It can stop too
soon. It can stop on a peak that is not the highest. And on some data there is no best
answer at all, so that what comes back is only the place where the search gave up.

So a SurPyval model says what is known of its own fit:

- **Whether it is the best.** ``model.maximum`` is ``"verified"`` only where it was worked
  out, for this fit, how much better any other parameters could be: by at most a
  millionth in the log-likelihood (times the mean weight, if units have weights; for each
  cause, if a model is fitted a cause at a time; and for ``how="MPS"`` in the log of the
  product of the spacings). The number is ``model.maximum_gap``.
- **Whether there is a best answer.** Data that are known to have none are refused with the
  reason, or fitted with a warning. With an offset, and for a mixture, there often is none
  (a Weibull or a LogNormal with a failure at a known age, say). Then nothing warns:
  ``model.maximum`` is ``"local maximum"`` and ``model.maximum_exists`` is ``False``.
- **What is not known.** Any other word in ``model.maximum`` means that the fit was not
  shown to be the best (``"not applicable"``: it does not maximise a likelihood or a
  product of spacings). ``model.maximum_check()`` tries harder on request.

.. jupyter-execute::

    import surpyval as surv

    x = [17.88, 28.92, 33, 41.52, 42.12, 45.6, 48.4, 51.84,
         51.96, 54.12, 55.56, 67.8, 68.64, 68.64, 68.88, 84.12,
         93.12, 98.64, 105.12, 105.84, 127.92, 128.04, 173.4]
    model = surv.Weibull.fit(x)
    print(model.maximum)
    print(model.maximum_gap)

One failure at 100, and a unit still running at 40, have no best Weibull. The higher
the shape, the likelier the data, without end:

.. jupyter-execute::

    import textwrap

    try:
        surv.Weibull.fit([100, 40], c=[0, 1])
    except ValueError as why:
        print(textwrap.fill(str(why), 80))

Proven
------

Checked by Lean, for any data of the kind named:

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 24 34 42

   * - Model
     - Data
     - What is proven
   * - Weibull, LogNormal, LogLogistic, DiscreteWeibull, Normal, Logistic, Gumbel,
       GumbelLEV
     - Any censoring, any weights
     - Which data have a best answer; that there is only one, and no lower peak; that a
       climb with halved steps gets to it; and how much better any other parameters can be
       than those of a fit in hand, however it was found. That is how a fit that was
       searched for is ``"verified"``; those that are solved each have a rule of their own.
   * - Weibull
     - Failures and units still running, watched from the start or from a later age
     - Which data have a best answer; that there is only one, and no lower peak; that the
       search comes near it and the last steps go to it; and how much more likely any other
       parameters can be than those it stops at
   * - Gompertz
     - The same
     - The same
   * - Gumbel; and GumbelLEV on failures and units found failed
     - The same; for a GumbelLEV watched up to an age of their own
     - The same
   * - Normal, LogNormal
     - Any censoring
     - That the method ends at the best answer; and how much better any other can be when
       it stops. For failures alone the fit is a plain formula, and is the best.
   * - Normal, LogNormal
     - Failures at known ages, each seen through any window of its own
     - That the method ends at the best answer where there is one, that it finds out by one
       look whether there is, and how much better any other can be. Which data have one is
       proven for a LogNormal on failures and units still running that entered late.
   * - Gamma
     - Failures and units still running
     - Exactly which data have a best answer; that there is only one, and no lower peak;
       that the method ends at it; and how much better any other parameters can be
   * - GeneralizedGamma, ExpoWeibull
     - Any censoring
     - Exactly which data have a best answer; and the limits that no likelihood on a part of
       the shapes can pass, by which the best answer is known with ``solve=True``
   * - Uniform
     - Failures, with any truncation
     - Which data have a best answer, and that it goes from the first failure to the last
   * - Uniform
     - Any censoring
     - Which data have a best answer; that there is only one; with truncation, that there
       is one where some Uniform is as good as every limit; and the limits that no
       likelihood on a part of the laws can pass. That the search leaves no part out is not
       in Lean.
   * - Logistic, LogLogistic
     - Any censoring
     - That the method ends at the best answer; and how far off it can still be when it
       stops
   * - Their regressions: ``AFT(LogLogistic)``, ``LogisticPO``, ``PO(LogLogistic)``
     - Any censoring, any weights; covariates that are not combinations of one another
     - Which data have a best answer; that there is only one; that the method ends at it;
       and how far off it can still be when it stops
   * - ``WeibullPH``, ``WeibullAFT``
     - Any censoring, any weights; covariates that are not combinations of one another
     - The same
   * - ``GumbelPH``, ``LogNormalAFT``, ``PH(DiscreteWeibull)``; and the Exponential, the
       Rayleigh and the Geometric with covariates
     - The same
     - Which data have a best answer; that there is only one; that a climb with halved
       steps gets to it; and how much better any other parameters can be than those of a
       fit in hand
   * - ``PH(Gompertz)``
     - Failures and units still running, entered late or not
     - The same
   * - ``NormalAFT``, ``LogisticAFT``, ``GumbelAFT``, ``AFT(GumbelLEV)``
     - Any censoring; covariates that only name groups, and a failure at a known age in each
     - The same
   * - Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic, LogLogistic by product
       spacing, ``how="MPS"``
     - Failures at two different ages or more, with any censored units
     - That there is one best answer, and that the method ends at it
   * - Fits by moments, ``how="MOM"``
     - Failures
     - For each of 14 distributions, that there is an answer and only one (for a
       BirnbaumSaunders only where the variance is below 5 times the square of the mean): one
       member has the mean and the variance of the ages, or, with one parameter, their mean;
       and for a Weibull and a LogLogistic that a few steps give it
   * - ``WeibullPH``, ``WeibullAFT``, ``LogNormalAFT`` and ``AFT(LogLogistic)`` by moments
     - Failures, with any covariates
     - When there is an answer, that there is only one, and that the steps end at it
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV, Gamma, Beta
     - Any censoring, any truncation
     - Four things that are enough for a best answer, and data that have none
   * - The seven of a position and a spread, a Gamma and a Beta, with a limited share,
       ``lfp=True``
     - Any censoring
     - Which data have a best answer: known from the rows with a failure at a known age, else
       exactly where some member is as good as the best single step
   * - Normal, LogNormal, Exponential, Rayleigh, Gamma, Beta and InverseGaussian, with a
       limited share
     - Failures and units still running
     - That there is only one best answer, and no lower peak; and how much better any other
       can be than the one found
   * - ``WeibullPH``, ``WeibullAFT``, ``GumbelPH``, ``LogNormalAFT``, ``AFT(LogLogistic)``,
       ``LogisticPO``
     - Any censoring, any truncation
     - Three things that are enough for a best answer, and data that have none; and that a
       fit which ``model.maximum_check()`` shows to be the best by covering the parameters
       is so
   * - Proportional odds and proportional hazards of the other baselines (a LogNormal, say)
     - Any censoring, with a failure at a known age
     - What is enough for a best answer, and data that have none; for the hazards, also
       when the likelihood grows without end; and that a fit which
       ``model.maximum_check()`` shows to be the best is so, where no unit is only known to
       have failed between two ages
   * - ``CoxPH`` and the models that maximise the same likelihood: by cause, ``FineGray``,
       recurrent events, matched sets, case-cohort samples
     - Any that they take, with any ties
     - Exactly which data have a best answer, and when there is only one; and how much
       better any other coefficients can be than those of a fit in hand
   * - Poisson, Geometric, NegativeBinomial, BetaGeometric, Hypoexponential, and
       ``Discretize`` of a Weibull, a LogNormal or a LogLogistic
     - Any censoring
     - Which data have a best answer; for the Poisson, the Geometric and ``Discretize`` that
       there is only one; for the others (a Hypoexponential of two stages) that a fit shown
       to be the best is so
   * - NegativeBinomial, BetaGeometric
     - Any censoring, any truncation
     - Which data have a best answer; and that a fit shown to be the best is so
   * - ``PromotionTime`` of a Gamma, a LogNormal, a Rayleigh, an InverseGaussian or a Weibull
     - Failures and units still running
     - Which data have a best answer; that there is only one, and no lower peak (not of a
       Weibull); and how much better any other can be than a fit in hand
   * - ``ExponentialAH``, ``AH(Rayleigh)``
     - Any censoring, entered late or not
     - Which data have a best answer, that every peak is one, and how much better any other
       can be
   * - Repairable systems: renewal and imperfect repair with a Weibull life
     - Failures and items still running
     - Exactly which data have a best answer; and that a fit which ``model.maximum_check()``
       shows to be the best, by covering all the parameters with boxes, is so
   * - ``GammaProcess``, ``WienerProcess``, ``DestructiveDegradation``
     - With or without stresses
     - Which data have a best answer; and how much better any other can be (not with a
       Weibull or a LogLogistic response)
   * - Recurrent events with a frailty
     - Watched from the start
     - What is enough for a best answer, and how much better any other can be
   * - A shared frailty (gamma, log-normal, inverse Gaussian, positive stable), with a
       Weibull or an Exponential baseline; ``CoxFrailty``
     - Failures and units still running
     - What is enough for a best answer; and for a gamma and a log-normal how much better
       any other can be
   * - Equivalent time scales, and service ageing at an exponential rate
     - Most kinds (:doc:`Proof Record`)
     - Which data have a best answer, and how much better any other can be
   * - An offset
     - A failure at a known age before every other unit's end
     - That a Weibull, a LogNormal, a LogLogistic and a Gamma have no best answer then: the
       likelihood grows without end; and which data have one for an Exponential, a Rayleigh
       and a Gompertz
   * - Weibull, Gompertz, Gumbel and GumbelLEV with ``solve=True``
     - Any censoring, any truncation
     - That the method ends, as near as one likes to the most that the likelihood can be; and
       the limits that no likelihood on a piece of the shapes can pass
   * - Exponential, Rayleigh
     - Any censoring, any truncation
     - That there is one peak at most
   * - LogNormal
     - Failures and units still running, entered late
     - Which data have a best answer
   * - Copulas of two series; Clayton, Gumbel, Frank, Joe and Gaussian copulas of more
     - Any censoring, given the fitted margins
     - Exactly which data have a best answer (of a Gaussian of more than two series, what is
       enough); that there can be more than one peak
   * - Copulas of two series with margins of one kind, ``how="MLE"``
     - Any censoring
     - What is enough for a best answer
   * - ``KaplanMeier``
     - Failures and units still running, entered late or not
     - Which data have a best answer, and that the curve is then the most likely of all
       distributions
   * - ``Turnbull`` with ``turnbull_estimator="Kaplan-Meier"`` (not the default)
     - Any censoring
     - That there is a best answer; how much more likely any other curve can be; and that
       the steps of the EM algorithm bring the likelihood to the best
   * - The same
     - Late entry with any censoring; or failures at known ages in any windows
     - Which data have a best answer; that every peak is one; and how much more likely any
       other curve can be
   * - ``PanelCountMCF``, ``PanelCountRegression``
     - Counts at any inspections, with any covariates
     - Without covariates, that there is always a best answer; with them, exactly when the
       best answers are a bounded set. That every peak is one; and how much more likely any
       other can be
   * - ``MultiState``
     - Moves between states at known times and units still in one, entered late or not
     - That there is always a best answer, and that the fit is one
   * - ``ParametricCompetingRisks`` with units found failed, or failures between two ages
     - A law of a position and a spread, an Exponential or a Rayleigh for each cause
     - What is enough for a best answer, and data that have none; and the limits that no
       likelihood on a part of the parameters can pass
   * - ``PanelMultiState`` and ``ParametricMultiState`` with constant rates
     - States seen at visits; or moves known only to lie between two times
     - What is enough for a best answer, and data that have none; that with a way back there
       can be any number of peaks; and the limits that no likelihood on a part of the rates
       can pass
   * - Aalen-Johansen (competing risks)
     - Failures of known causes and units still running, entered late or not
     - Which data have a best answer, and that the incidences are then the most likely
   * - Probability plot, ``how="MPP"``, without an offset
     - Points that rise with age
     - That one line is the best by least squares, and that it rises

*Any censoring* is any mix of failures at known ages, units still running, units found
failed, and failures between two ages. *Any truncation* is any late entry and any end of
the time watched, of each unit's own.

Most likelihood-ratio bounds of a Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic
and LogLogistic and of the regressions above are solved too, not searched for, on data
without truncation and with a unit known to have failed at an age or between two. That such
a bound is one, and how far it can be from the end of the region, is proven
(:doc:`/proofs/direct_lr_bounds`). Other bounds are searched for, and :doc:`Trusting a
Bound` says how to check one.

Solved, and not proven
----------------------

These too are worked out without a general search. The mathematics is written out in
full, and **Lean has not checked it**. These fits say how much better any other parameters
could be:

- Normal and LogNormal, on failures and units still running that entered late;
- Uniform, on any censoring and any truncation (much of it is proven, as above);
- ``fit(..., solve=True)``, without truncation, for an ExpoWeibull and a GeneralizedGamma,
  where there is a best answer clearly above the simpler laws that the family comes near
  to (the limits it uses are proven, as above). Else the fit is that of the search, and
  says so. Every ``solve=True`` gives up after about half a minute.

All other fits are searched for. Many of them are looked at afterwards in the same way,
and say ``"verified"`` where nothing can be better. For some of these the argument is not
written out yet, and ``model.maximum_check()`` says which. :doc:`Proof Record` says of every
model what is proven, with the names of the Lean theorems; what is worked out and not
checked by Lean; what is only argued; and what is open.

What this does not say
----------------------

- **It does not say that the model is right.** The best Weibull for your data is the best
  *Weibull*. Whether a Weibull describes them is another question: see
  :doc:`Model Diagnostics`.
- **The best answer is not the true one.** With few failures the best parameters can be far
  from those of the units still to come. The bounds show how far, at the level you ask for.
- **Some data are refused that may have a best answer**, by a rule of thumb.
  :doc:`When a Fit Has a Solution` says where.
- **Lean has checked the mathematics, and not the program.** That SurPyval works out the
  numbers which the theorems speak of was read and tested. The theorems are about exact
  numbers, and a computer rounds: the margin for it that goes into ``"verified"`` is an
  estimate, but for the fits whose numbers are enclosed, which :doc:`Proof Record` names.
- **What Lean has not checked can be wrong.** It has not been published or peer reviewed
  either. A mistake found in it is worth an
  `issue <https://github.com/derrynknife/SurPyval/issues>`__.

Where to read more
------------------

- `The Lean proofs <https://github.com/derrynknife/SurPyval/tree/main/docs/proofs/lean>`__:
  what each one says in plain words, and how to check them yourself.
- `SOLVED_MODELS.md <https://github.com/derrynknife/SurPyval/blob/main/SOLVED_MODELS.md>`__:
  each solved model with its Lean theorems on one sheet.
- :doc:`When a Fit Has a Solution`: for each model, which data have a best answer.
- :doc:`Proof Record`: every model, kind of data and way to fit.
