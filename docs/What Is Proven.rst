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
  out, for this fit, how much better any other parameters could be: by less than a
  millionth in the log-likelihood. The number is ``model.maximum_gap``.
- **Whether there is a best answer.** Data that are known to have none are refused with the
  reason, or the model warns and says so.
- **What is not known.** Any other word in ``model.maximum`` means that the fit was not
  shown to be the best. ``model.maximum_check()`` tries harder on request, and names the
  mathematics that the answer rests on.

.. jupyter-execute::

    import surpyval as surv

    x = [17.88, 28.92, 33, 41.52, 42.12, 45.6, 48.4, 51.84,
         51.96, 54.12, 55.56, 67.8, 68.64, 68.64, 68.88, 84.12,
         93.12, 98.64, 105.12, 105.84, 127.92, 128.04, 173.4]
    model = surv.Weibull.fit(x)
    print(model.maximum)
    print(model.maximum_check())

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
   * - Weibull
     - Failures and units still running, watched from the start or from a later age
     - Which data have a best answer; that there is only one; that the method ends at it;
       and how far off it can still be when it stops
   * - Gompertz
     - The same
     - Which data have a best answer; that there is only one; how far off a shape is; and
       that the steps from a near one end at the best. How a near one is found is not.
   * - Logistic, LogLogistic
     - Any censoring
     - Which data have a best answer; that there is only one; that the method ends at it;
       and how far off it can still be when it stops
   * - Their regressions: ``LogisticPO``, ``PO(LogLogistic)``, ``AFT(LogLogistic)``
     - Any censoring
     - The same
   * - Weibull
     - Any censoring
     - Which data have a best answer, and that there is only one
   * - ``WeibullPH``
     - Any censoring
     - The same
   * - Weibull with ``solve=True``
     - Any censoring, any truncation
     - The limits that no likelihood on a piece of the shapes can pass, by which the best
       of several peaks is known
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
   * - ``Turnbull``
     - Any censoring
     - That there is a best answer, how far off a curve can be, and that the steps of the
       EM algorithm go to the best
   * - Aalen-Johansen (competing risks)
     - Failures of known causes and units still running, entered late or not
     - Which data have a best answer, and that the incidences are then the most likely
   * - Probability plot
     - Points that rise
     - That there is one best line

*Any censoring* is any mix of failures at known ages, units still running, units found
failed, and failures between two ages. *Any truncation* is any late entry and any end of
the time watched, of each unit's own.

Solved, and not proven
----------------------

These too are worked out without a general search, and the fit says how much better any
other parameters could be. The mathematics is written out in full, and **Lean has not
checked it**:

- on failures and units still running, entered late or not: Gumbel; and on failures and
  units found failed: GumbelLEV;
- Normal and LogNormal, on any censoring, or on failures seen through any windows, or on
  failures and units still running that entered late;
- Gamma, on failures and units still running;
- Uniform, on any censoring and any truncation;
- the steps by which a ``WeibullPH`` and a ``WeibullAFT`` are found, on any censoring;
- ``fit(..., solve=True)`` for a Gumbel, GumbelLEV and Gompertz, and, without truncation,
  for an ExpoWeibull and a GeneralizedGamma;
- fits by product spacing (Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic,
  LogLogistic) and by moments (Weibull, LogLogistic);
- most likelihood-ratio bounds of the Weibull, Gumbel, GumbelLEV, Normal, LogNormal,
  Logistic and LogLogistic, and of the regressions above (:doc:`Trusting a Bound`).

All other fits are searched for. Many of them are looked at afterwards in the same way,
and say ``"verified"`` where nothing can be better. :doc:`Proof Record` has every model.

What this does not say
----------------------

- **It does not say that the model is right.** The best Weibull for your data is the best
  *Weibull*. Whether a Weibull describes them is another question: see
  :doc:`Model Diagnostics`.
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
