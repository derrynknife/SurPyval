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
     - Which data have a best answer; that there is only one; that a search between two ends
       comes near it, and Newton's steps go to it from there; and how far off a shape can
       still be (watched from the start, also how much likelihood that is). SurPyval's last
       steps are a quicker kind, not all covered. The answer does not rest on them: the last
       look says how far off the shape is.
   * - Gompertz
     - The same
     - Which data have a best answer; that there is only one; how far off a shape can still
       be; and that Newton's steps go to the best from a near one. How a near one is found
       is not covered, nor SurPyval's quicker last steps.
   * - Logistic, LogLogistic
     - Any censoring
     - That the method ends at the best answer; and how far off it can still be when it
       stops
   * - Their regressions: ``AFT(LogLogistic)``, ``LogisticPO``, ``PO(LogLogistic)``
     - Any censoring, any weights; covariates that are not combinations of one another
     - Which data have a best answer; that there is only one; that the method ends at it;
       and how far off it can still be when it stops
   * - ``WeibullPH``, ``WeibullAFT``
     - Any censoring, any weights, with at least one failure at a known age or between two
       ages; covariates that are not combinations of one another
     - That there is only one best answer; that the method ends at it; and how far off it
       can still be when it stops. For ``WeibullPH`` also which data have one, without such
       a failure too.
   * - Weibull with ``solve=True``
     - Any censoring, any truncation
     - The limits that no likelihood on a piece of the shapes can pass, by which the best
       of several peaks is known
   * - Weibull
     - Any censoring, any truncation
     - Which data have a best answer: comparisons of the ages say that there is one, or
       that there is none, and for all other data there is one exactly if some Weibull is as
       likely as a number that is worked out from the data. A fit that is proves that there
       is one; that none is, is left to a search that Lean has not checked
       (:doc:`proofs/truncated`)
   * - Weibull
     - Any censoring, any truncation
     - When there is more than one peak; what two equally high peaks must satisfy; and,
       for two groups that were each inspected once, exactly which data have two
       (:doc:`proofs/equal_peaks`)
   * - Weibull, Gumbel, GumbelLEV
     - Any censoring, any truncation
     - The rules by which the exact number of peaks is counted
       (:doc:`proofs/turning_count`)
   * - Weibull with an offset
     - Any censoring without truncation; or failures and units still running, entered late
       or not
     - That there is no best one of every shape if the first failure is at a known age. The
       rule by which all peaks of the likelihood are found, and how high each can be; and so
       how much better than the fit any other offset, scale and shape can be, with a shape
       (beta) of 1 or more. Where the first failure is known by an age alone the same holds
       over every shape
   * - Weibull with an offset
     - Any censoring, any truncation
     - How much better than the fit any other offset, scale and shape can be, with a shape
       (beta) of 1 or more; or which limit is better than all of them. Some data seen through
       windows are not settled, and the check says so. Where the first failure is at a known
       age there is no best one of every shape
   * - Weibull, by product of spacings, ``how="MPS"``
     - Any censoring
     - Which data have exactly one best answer, and that it is then the only peak; and that a
       climb with halved steps ends at it (where one failure at most is at a known age and no
       unit failed in an interval, from a start better than every flat law). How far off a
       fit can still be is worked out by a rule of its own that Lean has not checked. In
       windows: that the product is the likelihood of other rows, and so what is proven of
       those
   * - Weibull with an offset, by product of spacings
     - Any censoring, without truncation
     - Which data have a best answer, where some unit is known to have failed between two
       ages that are both later than the first age by which one had; and the rule for how
       much better than the fit any other offset, scale and shape can be
   * - Weibull with an offset, by product of spacings
     - Any censoring, any truncation
     - How much better than the fit any other offset, scale and shape can be, with a shape
       (beta) of 1 or more; or which limit is better than all of them. Some data seen through
       windows are not settled, and the check says so. If several units failed at the first
       age, and none is known to have failed before it, there is no best one
   * - Weibull, by moments, ``how="MOM"``
     - Failures at known ages, without truncation
     - Which data have an answer, and that there is only one; and that the five steps of the
       method find its shape
   * - Weibull, Exponential and Rayleigh, by moments
     - Failures at known ages, seen through windows, one for all or one for each
     - Which data have an answer, and that there is only one. For a Weibull this asks that
       the starts and the ends of the windows rise together, as late entries alone do; with
       other windows some data are known to have an answer, and that there is only one is
       not known
   * - Weibull, Exponential, Rayleigh, Gamma and LogNormal with an offset, by moments
     - Failures at known ages, without truncation
     - Which data have an answer, and that there is only one; and its offset, which has to be
       before the first failure
   * - Weibull with an offset, by moments
     - Failures at known ages, with one late entry for all
     - Which data have an answer, how many there are (two at most), and when every offset fits
       equally well
   * - Weibull with an offset, by moments
     - Failures at known ages, with one window for all that has an end
     - That there are two answers at most, and both only with shapes below 1. Limits of how wide
       the ages can be spread and how far skewed: past any of them there is no answer. Not that
       there is one for all other data
   * - Weibull, by least squares, ``how="MSE"``
     - Any plotted points at two ages or more, without truncation
     - Which plots have a best answer, and the rule for how much nearer the points than the
       fit any other Weibull can be
   * - Weibull with an offset, by least squares
     - Any plotted points, without truncation
     - How much nearer the points than the fit any other offset, scale and shape can be; or
       that there is no best one, and what the Weibulls come nearer to. The check says
       that it does not know where a law that jumps is as near as any Weibull, as with intervals
       that all overlap, and where the work allowed runs out, as it can with ages that
       span many powers of ten
   * - Weibull with an offset, by least squares
     - Units seen through windows, one for all or one for each, where they settle the
       non-parametric curve, with any censoring
     - How much nearer the points than the fit any other offset, scale and shape can be; or
       that there is no best one, and what the Weibulls come nearer to. The check says that it
       does not know where a simpler law is as near as any Weibull, where the work allowed runs
       out, and where the sum of squares worked out a second time is another
   * - Weibull, Gumbel, GumbelLEV, Exponential and Rayleigh, by least squares
     - Units seen through windows, one for all or one for each, where they settle the
       non-parametric curve, with any censoring
     - Which plots have a best answer, and the rule for how much nearer the points than the
       fit any other member can be
   * - Normal, LogNormal, Logistic and LogLogistic, by least squares
     - Units seen through windows, as above
     - Which plots have a best answer. Not that the fit is it
   * - Gompertz with ``solve=True``
     - Any censoring, any truncation
     - The same limits, over a strip of shapes and for hazards that fall steeply
   * - Exponential, Rayleigh
     - Any censoring, any truncation
     - That there is one peak at most
   * - LogNormal
     - Failures and units still running, entered late
     - Which data have a best answer
   * - ``KaplanMeier``
     - Failures and units still running, entered late or not
     - Which data have a best answer, and that the curve is then the most likely of all
       distributions
   * - ``Turnbull`` with ``turnbull_estimator="Kaplan-Meier"`` (not the default)
     - Any censoring
     - That there is a best answer; how much more likely any other curve can be; and that
       the steps of the EM algorithm bring the likelihood to the best
   * - Aalen-Johansen (competing risks)
     - Failures of known causes and units still running, entered late or not
     - Which data have a best answer, and that the incidences are then the most likely
   * - Probability plot, ``how="MPP"``, without an offset
     - Points that rise with age
     - That one line is the best by least squares, and that it rises
   * - Probability plot, ``how="MPP"``, of a Weibull, LogNormal or LogLogistic with an
       offset
     - Points that rise with age, at three different ages or more
     - Which plots have a best offset, the one with the highest correlation; the rule for how
       much higher that of any other offset can be than the fit's; and the rule by which a
       plot is known to have no best offset
   * - Bounds of a ``Weibull`` with ``method="guaranteed"``
     - Any censoring
     - That the region whose ends they are holds the true shape and scale in at least as many
       tests as the level says, 95% say, with any number of units. It asks that the life is
       that of a Weibull, and that until when a unit is watched has nothing to do with when
       any of them fails. (:ref:`guaranteed-bounds`)

*Any censoring* is any mix of failures at known ages, units still running, units found
failed, and failures between two ages. *Any truncation* is any late entry and any end of
the time watched, of each unit's own.

Solved, and not proven
----------------------

These too are worked out without a general search. The mathematics is written out in
full, and **Lean has not checked it**. These fits say how much better any other parameters
could be:

- Gumbel, on failures and units still running, entered late or not; and GumbelLEV, on
  failures and units found failed: which data have a best answer, and that there is only
  one, is proven, and the rule for the fit is not (without truncation);
- Normal and LogNormal, on any censoring (the same is proven of them), or on failures seen
  through any windows, or on failures and units still running that entered late;
- Gamma, on failures and units still running;
- Uniform, on any censoring and any truncation;
- ``fit(..., solve=True)`` for a Gumbel and a GumbelLEV; and, without truncation, for an
  ExpoWeibull and a GeneralizedGamma, where there is a best answer clearly above the
  simpler laws that the family comes near to. Else the fit is that of the search, and says
  so. Every ``solve=True`` gives up after about half a minute;
- fits by product spacing, ``how="MPS"``, for a Weibull, Gumbel, GumbelLEV, Normal,
  LogNormal, Logistic and LogLogistic (for the Weibull the table says what is proven).

These do not say it:

- fits by moments, ``how="MOM"``, for a LogLogistic (a Weibull's are proven);
- most likelihood-ratio bounds of a Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic
  and LogLogistic and of the regressions above, on data without truncation and with a unit
  known to have failed at an age or between two (:doc:`/proofs/direct_lr_bounds`);
- most likelihood-ratio bounds of a Weibull without an offset on truncated data, with any
  censoring: on ``alpha``, ``beta``, ``sf``, ``ff``, ``Hf`` and quantiles
  (:doc:`/proofs/truncated_bounds`; worked out there, and not checked by Lean). Where
  the values that the test keeps are in several ranges, ``model.solution.bounds`` lists
  them all (:doc:`/proofs/every_range`, not checked by Lean either). Other
  bounds are searched for, and :doc:`Trusting a Bound` says how to check one. How often a
  bound holds the truth has been checked by Lean for ``method="guaranteed"`` alone.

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
  from those of the units still to come. The bounds show how far, at about the level you ask
  for, and with ``method="guaranteed"`` at that level or more.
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
