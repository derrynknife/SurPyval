The Scale of an Additive Model's Bounds
=======================================

``AalenAdditive``, ``CoxAalen`` and ``AdditiveHazards`` bound a unit's
survival from its estimated cumulative hazard :math:`\hat H` and the
standard error of it. ``bound_type=`` says on which scale, in ``cb`` and
``quantile_cb``:

- ``"log-log"`` puts the interval on :math:`\log H`:
  :math:`\hat H e^{\pm z\,\mathrm{se}/\hat H}`;
- ``"log"`` on :math:`H` itself: :math:`\hat H \pm z\,\mathrm{se}`, not
  below 0;
- ``"plain"`` on the survival: :math:`\hat S \pm z \hat S\,\mathrm{se}`,
  inside [0, 1];
- ``"mixed"``, the default, takes the lower end of the survival from
  ``"log-log"`` and the upper end from ``"log"``. Each is the outer one of
  the two at its end, so the interval holds both of the others.

``CoxPH`` offers the first three, and its default is ``"log-log"``.

**Why these models have a default of their own.** An additive hazard can
come near 0 for a unit at the edge of the covariates, while the error of its
estimate, which rests on all the units, does not shrink with it. The
logarithm of such an estimate is far from normal. An interval on
:math:`\log H` then reaches too high in :math:`H` and not low enough, and the
survival lies above the upper end that it is given. ``"log"`` has the
opposite fault, at ordinary units: its lower bound of the survival, the one a
reliability is read from, is too high.

**What was measured.** Samples were simulated from additive models (two arms,
a continuous covariate, or both; 50, 100 or 200 units; 30% censored; 2,000
samples of each design), and the 95% bounds, two-sided and one-sided, counted
that held the true survival, at 110 ages by which a unit's group has 5
failures or more on average. The table gives the share that did, on average over the ages, and
the lowest share at any of them in brackets.

.. list-table:: Coverage of 95% bounds of the survival
   :header-rows: 1

   * - Ages
     - Bound
     - ``"mixed"``
     - ``"log-log"``
     - ``"log"``
     - ``"plain"``
   * - a unit of low hazard, at the edge of a continuous covariate alone (12)
     - two-sided
     - 0.971 (0.941)
     - 0.853 (0.818)
     - 0.949 (0.882)
     - 0.910 (0.813)
   * -
     - lower
     - 0.991 (0.958)
     - 0.991 (0.958)
     - 0.969 (0.900)
     - 0.970 (0.905)
   * -
     - upper
     - 0.944 (0.925)
     - 0.812 (0.775)
     - 0.944 (0.925)
     - 0.899 (0.855)
   * - all others (98)
     - two-sided
     - 0.974 (0.946)
     - 0.952 (0.889)
     - 0.940 (0.895)
     - 0.935 (0.878)
   * -
     - lower
     - 0.961 (0.938)
     - 0.961 (0.938)
     - 0.920 (0.867)
     - 0.942 (0.880)
   * -
     - upper
     - 0.974 (0.947)
     - 0.943 (0.863)
     - 0.974 (0.947)
     - 0.945 (0.877)

**What it costs.** The two-sided interval of ``"mixed"`` is 1.18 times as
wide as that of ``"log-log"`` on average (over the 95 ages where both
cover 93% or more), and at most ages it holds the truth
more often than it says: a 95% interval held it in 97.4% of samples. Where a
unit lies well inside the data, or in an arm of its own, ``"log-log"`` keeps
its 95% with a narrower interval, and is one word away.

**Where no scale helps.** Before about 5 failures have been seen among units
like the one asked about, every scale can fall well short. At such ages the
lowest coverage of ``"mixed"`` was 0.678, for an arm with one failure
expected: 643 of the 645 misses were samples with no failure in the arm yet,
an estimate of 0 with a standard error of 0. The case bootstrap
(``method="bootstrap"``) has nothing to draw there either.

**How the default was chosen.** By rules written down before the simulations
were run. The first study compared the first three scales, and its rule
picked ``"log"``. That was set aside after its results were seen, because
the rule had not weighed the one-sided lower bound, which ``"log"`` took
below 93% at 60 of 77 ages where ``"log-log"`` was right. ``"mixed"`` was
thought of from those results, so a second study, with a rule of its own,
new seeds and one design more, judged all four. As ``"mixed"`` holds both of the
others, it cannot cover less than they do; what the study could have
refused is its width (the rule allowed 1.5 times that of ``"log-log"``).
Below 93% were, over the three kinds of bound at 110 ages, 1 for
``"mixed"``, 40 for ``"log-log"``, 97 for ``"log"`` and 104 for ``"plain"``.
R's ``timereg`` (version 2.0.7) draws the bands of its ``predict`` on the
plain scale.

Every age of the second study, as ``scripts/studies/additive_band_scale_2.py``
printed it (the first is ``scripts/studies/additive_band_scale.py``, with its
table beside it). ``failures`` is the number expected in the unit's group by
the age, ``no band`` the share of samples whose fit had stopped before it, and
``width`` the mean width of the two-sided bounds:

.. literalinclude:: ../../scripts/studies/additive_band_scale_2.txt
   :language: none
