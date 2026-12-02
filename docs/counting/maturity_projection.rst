Maturity Projection (AMPM, AMPM-Stein, discrete AMPM-Stein)
===========================================================

A development test surfaces failure modes, and fixes then remove part of
each seen mode's rate: its fix-effectiveness factor (FEF), a fraction from
0 (no effect) to 1 (the mode is gone). Fixing what has been seen cannot
remove the rate of the modes the test has not surfaced yet. A maturity
projection estimates that hidden part from how often the seen modes
repeated, and so gives the reliability to expect once the fixes are in
(MIL-HDBK-189C sections 6.3.4 to 6.3.6).

In plain words: if most modes turned up several times, the test has
probably found most of what there is to find; if most turned up once,
much is still hidden. Each model treats the modes' rates (or, for one-shot
items, their chances of failing a trial) as a sample from a population,
in the limit of very many small modes, as in a complex system, and reads
that population's spread from the repeats.

- :func:`~surpyval.recurrent.ampm_projection`, the AMSAA maturity
  projection model (AMPM), uses the first occurrence of each mode to be
  fixed (a B mode). It does not matter when the fixes went in.
- :func:`~surpyval.recurrent.ampm_stein_projection`, AMPM-Stein, uses each
  mode's failure count. It shrinks every mode's observed rate towards the
  average (Stein's estimate), which also gives the modes not seen their
  share. No mode needs to be classed A (not to be fixed) or B, though
  ``a_modes`` can say which are A modes. Several systems tested to the same
  end are pooled.
- :func:`~surpyval.recurrent.adpm_stein_projection` is the same idea for
  one-shot items: the chance a trial succeeds once the seen modes are
  fixed.

Each refuses data from which the hidden part cannot be judged: no mode seen
more than once (the Stein models), or first occurrences that do not thin
out (the AMPM). Use :meth:`CrowAMSAA.projection
<surpyval.recurrent.parametric.crow_amsaa.CrowAMSAA.projection>` (the
AMSAA-Crow projection) there.

.. code:: python

    from surpyval.recurrent import ampm_projection, ampm_stein_projection

    x = [15, 42, 60, 98, 130, 171, 205, 260, 310, 345, 390, 400]
    modes = ["b1", "a1", "b2", "b1", "b3", "a2", "b2", "b4", "b1",
             "a1", "b5", None]
    c = [0] * 11 + [1]                      # the last row ends the test
    fef = {"b1": 0.8, "b2": 0.7, "b3": 0.75, "b4": 0.6, "b5": 0.7}

    ampm_projection(x, modes, fef, c=c).projected_mtbf        # 50.12
    ampm_stein_projection(x, modes, fef, c=c).projected_mtbf  # 52.2

Before the fixes the MTBF is 400 / 11 = 36.4; once the five B modes are
fixed both models project about 50, short of what removing those modes'
observed failures alone would suggest, because part of the rate is in
modes not seen yet (about 27% by the AMPM).

These are the many-modes forms, the ones the handbook recommends for
complex systems. The finite forms and the moments estimates are below.

*Checked against the handbook:* MIL-HDBK-189C's TABLE XV (56 failures in
400 hours), analysed by the AMPM with every BC and BD mode a B mode at the
BD modes' mean factor 0.72, as in MIL-HDBK-00189A section 7.6.8 (TABLE
XIX), gives the handbook's growth potential MTBF, 15.24, exactly, and a
projected MTBF of 10.68 against its 10.75 (0.7% apart). The handbook's
figure came from a program option for fixes made during the test whose
formula it does not give; the growth potential, which uses the same
:math:`\lambda_A`, :math:`\lambda_B` and mean factor, agrees.

*Checked against:* the maximum of each model's own likelihood found by a
general optimiser (the AMPM's first-occurrence likelihood, to 1e-6; the
logarithmic-series likelihood of the counts behind AMPM-Stein's shrinkage,
to 1e-7; and, for the discrete model, the exact beta-binomial likelihood of
200,000 modes, to 1e-3), and simulations of the models' assumptions
(20,000 modes with gamma rates, or with beta chances, every seen mode
fixed): the projections average within 6% (continuous) and 0.01
(discrete reliability) of the true unseen part.

A finite number of modes, and moments estimates
-----------------------------------------------

Each function also takes ``k``, the number of modes in the population,
seen or not (for the AMPM, the B modes; for AMPM-Stein with ``a_modes``,
the B modes too). With ``k`` the modes are that many, their rates a gamma
sample (their chances a beta sample), and the modes not seen are the rest
of the ``k`` (MIL-HDBK-189C sections 6.3.4.7 and 6.3.6; MIL-HDBK-00189A
section 7.7.5). Each model is then fitted by maximum likelihood to the
same data as before: the AMPM to the first occurrences, each a Lomax
variate with the ``k - m`` modes not seen censored at the end of the test;
AMPM-Stein to the negative binomial counts of all ``k`` modes; the
discrete form to their beta-binomial counts. Each Stein estimate shrinks a
mode's rate towards the mean, ``N / (k T)``, rather than towards 0, so the
modes not seen share ``(k - m)`` of it.

.. code:: python

    ampm_projection(x, modes, fef, c=c, k=8).projected_mtbf           # 54.31
    ampm_stein_projection(x, modes, fef, c=c, k=20).projected_mtbf    # 51.57

The handbook says ``k`` cannot be judged from the data, so the choice is
an engineering one: the number of failure modes the design could have. As
``k`` grows each result tends to the many-modes one (at ``k = 10**6``
within 1e-4), and the many-modes form stays the default.

A finite ``k`` needs more spread in the data than the many-modes form.
The Stein models need the counts more spread than one rate (or chance)
for every mode would give, :math:`k > N^2 / \sum N_i (N_i - 1)` (for the
discrete form, times :math:`1 - 1/T`); the AMPM needs the first
occurrences to thin out more than its many-modes condition. Where the
data fall short, the call refuses and names the least ``k`` that would
do.

``estimator="moments"`` (AMPM-Stein and the discrete form) estimates the
shrinkage by the method of moments instead (MIL-HDBK-00189A section
7.7.6; MIL-HDBK-189C section 6.3.6.7.2): the counts' mean and mean square
matched to the population's, so for AMPM-Stein :math:`\beta T = [\sum N_i
(N_i - 1) - N^2 / k] / N`, with many modes :math:`\sum N_i (N_i - 1) /
N`. It needs no search and exists under the same conditions. The AMPM has
no moments estimate in the handbook, so it takes no ``estimator``.

The bounds below take the same ``k`` and estimator: each simulated test
is drawn from the ``k`` modes of the fitted population and estimated the
same way. With ``k`` modes the discrete form's realised bounds draw each
mode not seen, so they take time in proportion to ``k``, and its maximum
likelihood fit, a search in two parameters, makes its bounds the slowest
(about ten seconds for 1,000 replicates).

*Checked against the handbook:* every estimate solves the handbook's own
equations as printed: the AMPM's equation for ``K`` and both maximum
likelihood equations for its gamma shape (MIL-HDBK-189C section 6.3.4.7;
the record's ``shape`` is the handbook's :math:`\alpha_K + 1`), AMPM-Stein's
likelihood equation and moments estimate (MIL-HDBK-00189A eqs. 7.7-62 and
7.7-102), and the discrete form's moments estimate, shrinkage
:math:`\theta_k = 1 / [(n / T)(1 - 1/k) + 1]` and projection (MIL-HDBK-189C
section 6.3.6.7.2; MIL-HDBK-00189A eqs. 7.8-11 to 7.8-22) and its
many-modes likelihood equation. The handbook has no worked numbers for the
finite forms; its simulation of the discrete form (MIL-HDBK-00189A section
7.8.3, TABLE XX: 50 modes, 350 trials) does. Run again on its design (300
tests; the factors' law, not given beyond its mean of 0.8, as Beta(4, 1)),
the finite forms average 0.9738 (moments) and 0.9754 (maximum likelihood)
against the handbook's 0.9738 and 0.9756, with the realised reliability
0.9761 against its 0.9763. Its many-modes columns (0.9786 and 0.9784) are
not those of its own equations 7.8-16 and 7.8-25: here those average
0.9736 and 0.9755 (3,000 tests), within 0.0003 of the finite forms, as
the handbook's rule (``k`` above five times the modes seen) says they
should be. Counting the modes not seen as :math:`\exp[-(1 - \theta) N /
(k T)]`, the finite form's share of one mode with ``k = 50``, in place of
:math:`\exp[-(1 - \theta) N / T]` gives 0.9789 and 0.9785, the printed
columns' 0.0048 and 0.0028 above the finite forms (0.0051 and 0.0029
here; 0.0051 and 0.0029 again with another seed): the table was computed
with that slip, and the package keeps the printed equations, which are
the finite forms' limit. ``scripts/studies/maturity_table_xx.py`` runs
it.

Two of the handbook's printed formulas are taken as misprints:
MIL-HDBK-189C's finite-``k`` moments projection raises
:math:`1 - (1 - \theta_\infty) N / T` to the power ``k - m``, which tends to
0 as ``k`` grows, against its own limit; the code uses its maximum
likelihood twin, :math:`1 - (1 - \theta_k) N / (k T)`. MIL-HDBK-00189A eq.
7.8-14 has :math:`(1 + \theta_k)` for :math:`(1 - \theta_k)` (eq. 7.8-15
has it right).

*Checked against:* the maximum of each finite-``k`` likelihood found by a
general optimiser (to 1e-6, or 1e-7 for AMPM-Stein); the moments
estimates against their equations in exact arithmetic, and the fitted
beta-binomial's mean and variance against the counts'; each finite form at
``k = 10**6`` against the many-modes form; and simulated tests of finite
populations (40 B modes with gamma rates, about 15 seen; 30 modes with
beta chances in 40 trials; 200 tests each). AMPM-Stein's projections
averaged within 1% (maximum likelihood) and 3% (moments) of the realised
intensity, and the discrete maximum likelihood projection within 0.005 of
the realised reliability.

Two miss the realised value on average, and both are properties of
the estimators, not faults:

- The AMPM averaged 21% above the realised intensity on tests seeing
  about 15 modes (0.1088 against 0.0902; its median, 0.0884, close). This
  is the small-sample bias of a maximum likelihood fit to few first
  occurrences: the estimates solve the handbook's equations, the
  projection at the population's own parameters is its expected value
  exactly, the many-modes AMPM is as high on such tests, and with ten
  times the modes (some 150 first occurrences) the bias falls to 2.5%.
  Read a projection from a few first occurrences as likely high.
- The discrete moments projection averaged 0.0106 below the realised
  reliability (0.7711 against 0.7817). The handbook's own simulation finds
  the same (TABLE XX: "the finite k approach providing a slight
  underestimate"). Part of it is the Stein projection's own: worked out
  from the chances themselves (MIL-HDBK-00189A eq. 7.8-7, what the
  estimates are for) it averaged 0.7784, and the moments estimate is
  within 0.0072 of that. The moments projection is conservative; the
  maximum likelihood one is closer.

The bootstrap bounds on the same designs (100 tests of 200 replicates;
the discrete maximum likelihood form 50 tests of 100), two-sided 90%,
covered their realised and expected targets in 98% and 93% of tests
(AMPM), 95% and 90% (AMPM-Stein), 85% and 85% (discrete, moments) and
88% and 88% (discrete, maximum likelihood).

Bounds
------

Each result has parametric bootstrap bounds:
``projected_intensity_cb`` and ``projected_mtbf_cb`` (and, for the AMPM,
``intensity_cb(t)`` and ``mtbf_cb(t)`` at any time, ``t=inf`` for the
growth potential), and ``projected_reliability_cb`` for one-shot items.
They take ``alpha_ci``, ``bound`` (``"two-sided"``, ``"lower"`` or
``"upper"``), ``n_boot`` and ``random_state`` as the package's other
bootstrap bounds do.

In plain words: the bootstrap runs the test again many times, each time on
a system drawn from the fitted mode population: which modes surface, how
often and (for the AMPM) when, each mode given a fix-effectiveness factor
drawn from the ones assessed. Each simulated test is then projected again
the same way, and the spread of those projections gives the bounds. The
assessed factors themselves are held fixed: they are engineering
judgements, not results of the test, so the bounds show the test's
sampling variation given those judgements, not doubt about the judgements.

There are two things a bound can be about, chosen with ``target``:

- ``target="realised"`` (the default): the intensity (or reliability) that
  this system will have once its seen modes are fixed. That value is
  itself uncertain, because nobody knows how large the unseen modes are,
  or exactly how large the seen ones are, so this is a prediction
  interval. Each simulated system's own realised value is drawn too, and
  the bounds come from the simulated projections' errors (on the log of
  the intensity, or of minus the log of the reliability).
- ``target="expected"``: the model's projected quantity, its average over
  tests like this one, the quantity the AMPM's formula estimates. For the
  AMPM and the discrete form these are the percentiles of the simulated
  projections. For AMPM-Stein they come, as the realised bounds do, from
  the simulated projections' errors on the log of the intensity, each
  against the fitted model's own expected value: its projection's error
  is skewed to the low side on that scale (in the calibration design, its
  10th percentile 0.36 below 0 against a 90th 0.30 above), so the
  percentiles put the upper bound too low (84.5% for a nominal 90% in the
  study's 400 tests), where the bootstrap of the error matched the
  simulated tests' own error to about 0.01 at the 5th, 10th, 90th and
  95th percentiles (1,000 tests of another seed).

The two behave differently as a test goes on. The Stein models learn each
seen mode's rate from its repeats, so their realised bounds close up
(above, from about 80% of the projection wide at 300 hours to 7% at
30,000). The expected bounds do not, because one test only ever shows one
draw of the mode population, and the population's average stays as
uncertain as that draw. The AMPM uses only first occurrences, not
repeats, so neither of its bounds closes up. Its estimate of the B modes'
total intensity comes from how quickly new modes appear, and a longer
test does not sharpen that. Where the failure counts are known,
AMPM-Stein gives the tighter answer.

.. code:: python

    result = ampm_stein_projection(x, modes, fef, c=c)
    result.projected_mtbf_cb(bound="lower", random_state=1)   # 24.4

A simulated test that cannot be projected in the usual way is projected at
its limit, not dropped. That happens when the first occurrences do not
thin out (the AMPM, which then shows no growth) or no mode is seen twice
(the Stein models, which then give no credit for the fixes). There are no
Wald or likelihood-ratio bounds: asking for one is refused. The
projection's estimates sit on the edge of their range for tests only a
little smaller than the one seen, which is exactly where those
approximations fail.

*Checked against:* simulated tests of 20,000 modes (factors 0.5, 0.7 or 0.9
drawn independently of the rates; about 20 B modes and 60 failures a
continuous test, 9 modes and 20 failures in 40 one-shot trials), 100 tests
of 200 replicates, seed 1126. The two-sided 90% bounds covered their
targets in 92% (AMPM, realised), 87% (AMPM, expected), 90% and 89%
(AMPM-Stein) and 90% and 92% (discrete) of tests. The unseen modes' draws
match their exact means and variances. The full study (400 tests of 400
replicates, one-sided bounds too) runs with ``--run-calibration``.

Reference
---------

.. autofunction:: surpyval.recurrent.ampm_projection

.. autoclass:: surpyval.recurrent.AMPMProjection
   :members:

.. autofunction:: surpyval.recurrent.ampm_stein_projection

.. autoclass:: surpyval.recurrent.SteinProjection
   :members:

.. autofunction:: surpyval.recurrent.adpm_stein_projection

.. autoclass:: surpyval.recurrent.DiscreteSteinProjection
   :members:
