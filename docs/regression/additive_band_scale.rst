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
- ``"mixed"``, the default, takes the upper end of the survival from
  ``"log"`` and the lower end from ``"log-log"``. Where :math:`\hat H` is
  below :math:`z\,\mathrm{se}`, the lower end is held at
  :math:`e^{-e z\,\mathrm{se}}`, the value it has at :math:`\hat H =
  z\,\mathrm{se}`.

``CoxPH`` offers the first three, and its default is ``"log-log"``.

**Why these models have a default of their own.** An additive hazard can
come near 0 for a unit at the edge of the covariates, while the error of its
estimate, which rests on all the units, does not shrink with it. The
logarithm of such an estimate is far from normal, and log-log then fails at
both ends:

- The upper end of the survival is too low: the truth lies above it.
- The lower end says nothing. The upper end of :math:`H`,
  :math:`\hat H e^{z\,\mathrm{se}/\hat H}`, is least at :math:`\hat H =
  z\,\mathrm{se}` and grows without limit as :math:`\hat H` falls to 0: with
  an estimated survival of 0.985 the band can be 0 to 1. The lower end of a
  quantile, read from the same curve, is then the first failure or so.

``"log"`` has neither fault, and one at ordinary units: its lower bound of the
survival, the one a reliability is read from, is too high.

**What was measured.** Samples were simulated from additive models (two arms,
a continuous covariate, both, or a covariate of three levels; 50, 100 or 200
units; 30% or none censored; 2,000 samples of each design), and the 95%
bounds, two-sided and one-sided, counted that held the true survival, at 132
ages by which a unit's group has 5 failures or more on average. The table
gives the share that did, on average over the ages, and the lowest share at
any of them in brackets.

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
     - 0.963 (0.919)
     - 0.851 (0.826)
     - 0.949 (0.882)
     - 0.911 (0.810)
   * -
     - lower
     - 0.983 (0.942)
     - 0.991 (0.962)
     - 0.969 (0.891)
     - 0.970 (0.896)
   * -
     - upper
     - 0.945 (0.926)
     - 0.812 (0.783)
     - 0.945 (0.926)
     - 0.899 (0.857)
   * - all others (120)
     - two-sided
     - 0.972 (0.918)
     - 0.952 (0.875)
     - 0.939 (0.879)
     - 0.935 (0.867)
   * -
     - lower
     - 0.958 (0.916)
     - 0.958 (0.916)
     - 0.919 (0.865)
     - 0.941 (0.872)
   * -
     - upper
     - 0.974 (0.949)
     - 0.945 (0.865)
     - 0.974 (0.949)
     - 0.945 (0.876)

Over the three kinds of bound at the 132 ages, 8 are below 93% for
``"mixed"``, 44 for ``"log-log"``, 124 for ``"log"`` and 114 for ``"plain"``.
Of all the predictions above 0.9, at every time of every fitted curve, 8.6% of
the ``"log-log"`` bands have a lower end below 0.01, and fewer than 0.05% of
the others' (in the study's samples, of 50 to 200 units). For the median life
of the unit of low hazard in the design of three levels (100 units, none
censored), by ``CoxAalen``, the lower end of ``quantile_cb`` is 0.48 of the
true median in the middle sample, and 0.03 of it by ``"log-log"``.

**What it costs.** The two-sided interval of ``"mixed"`` is 1.16 times as
wide as that of ``"log-log"`` on average (over the 117 ages where both cover
93% or more), and at most ages it holds the truth more often than it says: a
95% interval held it in 97.1% of samples. It is most cautious where few have
failed: of 90% intervals of ``AdditiveHazards`` for one of two arms, 200 units
in all, about 97% held the truth at the age by which 5% of the arm have failed
(94% by ``"log-log"``), and 91% at its median life (89%), in 400 samples.
Where a unit lies well inside the data, or in an arm of its own, the two-sided
``"log-log"`` interval keeps its 95% and is narrower, and is one word away.
(Its one-sided upper bound of the survival can fall short there too: 0.900 to
0.922 at four ages of ``AdditiveHazards`` in two arms.)

**Where no scale helps.** Before about 5 failures have been seen among units
like the one asked about, every scale can fall well short. At such ages the
lowest coverage of ``"mixed"`` was 0.664, for an arm with one failure
expected: nearly all of the misses were samples with no failure in the arm
yet, an estimate of 0 with a standard error of 0. The case bootstrap
(``method="bootstrap"``) has nothing to draw there either.

**How the default was chosen.** In three studies, each with a design and a
rule written down before it was run, and each of the later two because of
what the one before had not asked:

1. The first compared ``"log-log"``, ``"log"`` and ``"plain"``, and its rule
   picked ``"log"``. That was set aside after its results were seen, because
   the rule had not weighed the one-sided lower bound, which ``"log"`` took
   below 93% at 60 of 77 ages where ``"log-log"`` was right.
2. The second added the lower end of ``"log-log"`` with the upper end of
   ``"log"``, and its rule picked that. Its lower end still said nothing where
   the estimate is just above 0, which no coverage shows.
3. The third added two ways to end this and counted such bands, and its rule
   picked the one that ``"mixed"`` is.

R's ``timereg`` (version 2.0.7) draws the bands of its ``predict`` on the
plain scale.

Every age of the third study, as ``scripts/studies/additive_band_scale_3.py``
printed it. In this table ``held`` is what ``bound_type="mixed"`` is, and
``mixed`` and ``joined`` are the two forms that were not taken (the script
says what they are). ``failures`` is the number expected in the unit's group
by the age, ``no band`` the share of samples whose fit had stopped before it,
and ``width`` the mean width of the two-sided bounds. (The first two studies
are ``scripts/studies/additive_band_scale.py`` and
``additive_band_scale_2.py``, with their tables beside them.)

.. literalinclude:: ../../scripts/studies/additive_band_scale_3.txt
   :language: none
