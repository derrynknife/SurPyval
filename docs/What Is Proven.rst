What Is Proven
==============

*In short.* For many models SurPyval does not search for the best fit. It works the
answer out, and proves for your data that no other parameters fit better. Where it
cannot prove that, the model says so. The proofs are written out in full, and a
computer has checked many of them line by line.

Why that matters
----------------

A fit asks for the parameters that are best by some measure, most often the
likelihood. The usual way to find them is a search: start somewhere, and climb until
no step gains anything. A search can go wrong without a sign of it. It can stop too
soon. It can stop on a peak that is not the highest. And on some data there is no best
answer at all, so that what comes back is only the place where the search gave up.

SurPyval gives three guarantees against this:

- **A fit that says it is the best is the best.** ``model.maximum`` is ``"verified"``
  only where it was worked out, for this fit, how much better any other parameters
  could be: by less than a millionth in the log-likelihood. The number is
  ``model.maximum_gap``.
- **Data with no best answer are not passed off as a fit.** Where it is proven that
  there is none, the data are refused with the reason, or the model warns and says so.
- **What is not known is said.** Any other word in ``model.maximum`` means that the fit
  was not shown to be the best, and ``model.maximum_check()`` tries harder on request.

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

Fits that are solved
--------------------

These are worked out without a general search, and proven to be the best. The last
column says whether the mathematics has been checked by `Lean <https://lean-lang.org>`__,
a program that accepts a proof only if every step of it follows.

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 30 46 24

   * - Model
     - Data
     - Checked by computer
   * - **One distribution, by maximum likelihood**
     -
     -
   * - Weibull
     - Failures and units still running, watched from the start or from a later age
     - Yes
   * - Gompertz
     - The same
     - Yes, but for how a first shape is found
   * - Gumbel
     - The same
     - No. It is a Weibull on another scale of age.
   * - GumbelLEV
     - Failures and units found failed, also where units are in the data only because
       they failed by some age
     - No
   * - Normal, LogNormal
     - Any censoring; or failures seen through any windows; or failures and units still
       running that entered late
     - For the LogNormal with late entry, when there is a best answer
   * - Logistic, LogLogistic
     - Any censoring
     - Yes
   * - Gamma
     - Failures and units still running
     - No
   * - Uniform
     - Any censoring, any truncation
     - No
   * - **The best of several peaks,** ``fit(..., solve=True)``
     -
     -
   * - Weibull, Gumbel, GumbelLEV, Gompertz
     - Any censoring, any truncation
     - For the Weibull, and in part for the Gompertz
   * - ExpoWeibull, GeneralizedGamma
     - Any censoring
     - No
   * - **Regressions, by maximum likelihood**
     -
     -
   * - Weibull: ``WeibullPH``, ``WeibullAFT``
     - Any censoring
     - When there is a best answer, and that there is no more than one
   * - LogLogistic: ``AFT(LogLogistic)``, ``PO(LogLogistic)``; and ``LogisticPO``
     - Any censoring
     - Yes
   * - **Other ways to fit**
     -
     -
   * - Product spacing: Weibull, Gumbel, GumbelLEV, Normal, LogNormal, Logistic,
       LogLogistic
     - Failures, units still running and units found failed
     - No
   * - Moments: Weibull, LogLogistic
     - Failures
     - No

*Any censoring* is any mix of failures at known ages, units still running, units found
failed, and failures between two ages. *Any truncation* is any late entry and any end of
the time watched, of each unit's own. Units can come with counts. A fixed parameter, an
offset, a limited failure population, and weights that differ (but in the regressions)
are searched for.

- An Exponential has a plain formula on failures and units still running, entered late or
  not, and so have a Normal and a LogNormal on failures alone.
- Many fits that are searched for are proven to be the best afterwards. The search then
  finds the answer, and the proof is a separate step that does not depend on how it was
  found. :doc:`Proof Record` has them all.
- The Kaplan-Meier curve is proven, and checked by Lean, to be the most likely of all
  distributions, wherever it is above 0 at every age at which a unit enters. So are the
  Aalen-Johansen incidences of competing risks.
- Most likelihood-ratio bounds of the Weibull, Gumbel, GumbelLEV, Normal, LogNormal,
  Logistic and LogLogistic, and of their regressions above, are solved in the same way
  (:doc:`Trusting a Bound`).

What this does not say
----------------------

- **It does not say that the model is right.** The best Weibull for your data is the best
  *Weibull*. Whether a Weibull describes them is another question: see
  :doc:`Model Diagnostics`.
- **The proofs are about exact numbers, and a computer rounds.** The margin for rounding
  that goes into ``"verified"`` is an estimate, but for the fits whose numbers are
  enclosed, which :doc:`Proof Record` names.
- **The proofs have not been published or peer reviewed.** They are here to be read, and
  a mistake found in one is worth an
  `issue <https://github.com/derrynknife/SurPyval/issues>`__.

Where the proofs are
--------------------

- :doc:`When a Fit Has a Solution`: for each model, which data have a best answer.
- :doc:`Proof Record`: every model, kind of data and way to fit, with the theorems.
- :doc:`Proofs That a Fit Has a Solution`: the proofs, to be read with pencil and paper.
- `SOLVED_MODELS.md <https://github.com/derrynknife/SurPyval/blob/main/SOLVED_MODELS.md>`__:
  each solved model with its page and its Lean theorems on one sheet.
- `The Lean files <https://github.com/derrynknife/SurPyval/tree/main/docs/proofs/lean>`__,
  with how to run them.
