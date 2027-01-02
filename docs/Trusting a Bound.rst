How Far to Trust a Confidence Bound
===================================

A confidence bound can be wrong in two different ways:

- **The method may suit your data badly.** The number is worked out as it
  should be, but intervals made that way hold the true value less often than
  they claim: a "95%" interval that holds it 88% of the time. This is the
  method's *coverage*.
- **The calculation may stop short.** Most bounds are not a formula. A
  likelihood-ratio bound is found by a search, and a search can miss. (For some models, on
  data without truncation, most are worked out without one, and for a ``Weibull`` on
  truncated data too: :doc:`What Is Proven`.)

SurPyval is tested for both, and warns where it knows that a bound is in
doubt. It cannot promise a perfect bound for every model, every data set and
every level: no package can. This page says what is tested, what the main
warnings mean, what they cannot see, and how to check a bound yourself.

In short
--------

- **From 80% to 99%, a likelihood-ratio bound is right to within 0.1%, or it
  comes with a warning.** The exceptions are under `Known limits`_. Past 99% you still get the bound, with a
  warning to check it: see `What is tested`_.
- **With few failures (under about 20), use** ``method="lr"``. The default,
  ``method="wald"``, is quick, and at its weakest there.
- **Read a warning before you use the number.** It says which side is in doubt
  and what to use instead on that fit.
- **A side at 0, at infinity or at the edge of a parameter's range is an
  answer**, not a failure: the data cannot say how small (or how large) the
  value might be. The exception is a side that a warning says could not be
  settled.
- **If a decision rests on the number, check it.** Ask for the bound by a
  second method, and see `Checking a bound yourself`_.

The kinds of bound
------------------

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - ``method=``
     - What it is
     - When to use it
   * - ``"wald"``
     - The estimate, plus and minus a multiple of its standard error, on a
       scale that suits it (the log, for something positive).
     - The default: instant, and good with plenty of failures. It is weakest
       with few failures, in a tail the data barely reach, and near the edge
       of a parameter's range.
   * - ``"lr"``
     - Every value the data do not reject by a likelihood-ratio test at that
       level.
     - With few failures, skewed estimates, or a tail. It takes longer, and
       needs the data the model was fitted to.
   * - ``"bootstrap"``, ``"bca"``
     - The model refitted to the units redrawn at random, 1,000 times
       unless you ask for another number, and the spread of the answers.
     - Where there is no likelihood-ratio bound, or as a second opinion. With
       about 30 units it runs a few points under its level; ``"bca"`` is the
       better of the two there. Above 95%, ask for more refits (``n_boot=``):
       see `Known limits`_.
   * - ``"exact"``
     - From a distribution that is known exactly.
     - Wherever it is offered. Few models have one.
   * - ``"guaranteed"``
     - The likelihood-ratio bound with a wider cut-off, worked out from the
       data so that the bound holds the true value with a chance of **at
       least** its level, with any number of units.
     - For a Weibull, when a bound that is right less often than it says
       would do harm. With 20 units or more it is about twice as wide as
       ``"lr"``, and with fewer wider still for the quantiles. See
       :ref:`guaranteed-bounds`.
   * - a Bayesian fit's credible interval
     - The middle of the posterior.
     - When there is something to say before the data. It is only as good as
       the prior.

:doc:`Bounds Matrix` lists which model offers which. A kind that a model does
not offer is refused with a ``ValueError`` that says why and what to use
instead.

What is tested
--------------

**What SurPyval stands behind.** From 80% to 99% confidence (``alpha_ci`` from
0.2 to 0.01), a likelihood-ratio bound is within 0.1% of where it should be, or
SurPyval warns you, apart from the `Known limits`_ below. A bound that breaks
this is a fault: please
`report it <https://github.com/derrynknife/SurPyval/issues>`_.

*Where it should be* is the end of the range of values around the estimate that
the method defines. How often such a range holds the truth is another matter,
the method's coverage. All of this is said of a fit that reached its maximum
(``model.maximum`` is ``"verified"`` or ``"not proven"``, or, for an offset, a
mixture, a change point at an estimated time or a ``Distributional`` fit,
``"local maximum"``, whose printout says why), and that is not held on the boundary of its support
(``model.held_at``, for an additive hazards model). Where the fit itself
warned, take that as a warning about its bounds too.

Where the fit found no finite maximum (``model.maximum`` is
``"no finite maximum"``), a Wald bound has nothing to come from: it is worked
out from how the likelihood curves at its highest point, and there is none. It
is ``nan``, with a warning that says what to use instead. For a regression in
which one group had no failures, the bounds of the group's own coefficient and
curves are ``nan``, and those of the rest are the bounds of the fit without
that group. (A few models cannot tell the two apart, and give ``nan`` for all.)

*Is it the maximum?* For the common models that is proven, not only checked,
and ``model.maximum`` is ``"verified"``: ``model.maximum_gap`` is the most by
which the log-likelihood of any other parameter values can be above the fit's,
and it is at most 0.000001 (times the mean weight, for a fit with weights
``w``). Each estimate is then within 0.0014 standard errors
of the best one. For the other models it is ``"not proven"``, and
``maximum_gap`` is ``None``. Their fits are checked where the search stopped (a
zero gradient, and a log-likelihood that curves down in every direction; for a
parametric regression also that no more than 0.000001 is left to gain there, or
the rounding of the log-likelihood with tens of millions of rows), which
cannot rule out a better fit far away. :doc:`Parametric Estimation` lists which
are which, under "Proof of the maximum".

This was measured on random data, against a separate calculation of each range.
Without truncation, none of 14,100 ends of bounds on 539 fits (13
distributions, seven regression models) was found wrong with no warning, except
that 23 were a huge number where there is no end. Truncated data (``tl=``,
``tr=``) are searched a second time. On 593 fits of nine distributions to random
truncated samples, 32 had a wrong end with no warning before that search was
added, and none since, except for tiny or huge numbers where there is no end.
Both are the first entries of the `Known limits`_.

It stops at 99% for two reasons. That is where the tests are. And further out
the method itself is a rough approximation at the sample sizes most people
have: the answer rests on the shape of the model where there are no data. Past
99% you still get the bound, and a warning that says how to check it.

**The calculation.** Every model in the test suite that has bounds is asked
for them at 80%, 95% and 99%, two-sided and one-sided, and each answer is
checked for what any bound must do: hold the estimate, widen as the level
rises, agree between its one-sided and two-sided forms, and agree between
functions (a bound on ``ff`` is one minus the bound on ``sf``). Where several
models share a method, some kinds of bound are checked this way on one of them
only. Many are also compared with an independent answer: R, a published table,
or the same bound worked out another way. The marks ``r`` in
:doc:`Bounds Matrix` show where.

**The method.** For many designs, hundreds of data sets (a thousand or more
in about a third of the results) are drawn from a known model, and the share
of the intervals that hold the truth is counted, mostly at 90% and 95%.
:doc:`Coverage` has the results, the ones that fall short included.

**What is not tested:**

- *Levels above 99%.* Some bounds there are right to many digits, others are
  not. Every likelihood-ratio bound asked for there says that it is past the
  tested levels.
- *Every combination.* Each model is tested on its own kind of data, with a
  few variations. A fit that combines, say, an offset, truncation, weights and
  covariates may be the first of its kind.
- *Your data.* The designs are examples. A data set far from all of them, with
  three failures or a covariate that hardly varies, is not covered by any of
  this.

What a warning means
--------------------

These are the main warnings. Several of them speak of the *region*: all the
values that the data do not reject at the level you asked for. A
likelihood-ratio bound is the end of it.

.. list-table::
   :header-rows: 1
   :widths: 30 36 34

   * - It says
     - It means
     - What to do
   * - ... *is not confirmed as the region's extreme*
     - A check made after the search found a value further out that the data do
       not reject either, or could not be run. The bound returned is probably
       too close to the estimate; the warning does not say by how much.
     - Do the check the warning names: a ``bound_check`` call, wherever it
       takes the bound. Elsewhere, compare the bound with the method named.
   * - ... *can be short of the region's extreme*
     - The search is known to go wrong at times on this model, or on a fit like
       this one, and nothing showed whether it did here.
     - The same.
   * - ... *this level also allows a separate range further out* (an
       ``ExpoWeibull``, or a model with two parameters on truncated data)
     - The bound is the end of the range around the estimate, as it should be.
       Values past a gap are not rejected either: a simpler model that the
       family tends to (or, on truncated data, another shape of the same
       model) fits the data about as well.
     - Where it gives a ``bound_check`` call, do it to see the range. If the
       further values matter to your decision, plan for them too.
   * - ... *are tested up to 99%, and this one is at* ...
     - You asked for a level past 99%. The bound may well be right, but nothing
       has checked it so far out.
     - The same. Or ask for 99%, if that is enough for your decision.
   * - ... *could not be found; nan is returned*
     - The search failed. There is no number to use.
     - Another ``method=``, or a time or level less far out.
   * - ... *the fit is not the maximum of the likelihood, and is outside the
       region at this level* (a parameter)
     - A simpler model that the family tends to fits so much better that, at
       this level, the data reject the fit itself. There is no interval around
       it.
     - Fit the model that the fit's own warning names. At a higher level the
       fit may be inside the region again, and have a bound.
   * - ... *is at a level that rejects the fit itself* (a reliability, a life
       or a mean)
     - The same. The bound is over the models that the level does allow, near
       the simpler one, so it can leave out the value at the fit. Where the
       warning adds that it can be short, the search started from the fit and
       may have missed some of them.
     - The same.
   * - ... *is the edge of its space*
     - The data cannot say how large (or how small) the value might be, at this
       level.
     - Report it as open. A larger ``alpha_ci`` or more failures may close it.
   * - ... *no upper* (or *lower*) *end that could be shown*, and *the bound is
       open*
     - The search could not tell where this side ends, so it is left open. That
       is the calculation's limit, not an answer from the data.
     - Compare with another method.
   * - ... *bootstrap refits* had no maximum, or were left out
     - Some of the redrawn data sets could not be fitted, or gave no value, and
       the bound may rest on the others.
     - A few in a few hundred matter little. With many, use
       ``method="lr"`` where the model offers it.
   * - *No finite maximum* (when the model was fitted)
     - The fit ran off without settling: the data do not determine this model.
       (Data proven to do so are refused with an error that begins the same
       way, and there is no model.)
       ``model.maximum`` says so. Its Wald bounds are ``nan``, but for those
       that do not depend on what ran off, and some others are refused.
     - Do not use a bootstrap bound here. A likelihood-ratio bound,
       where it is offered, can still say which values the data rule out. Or
       fit a simpler model: hold a parameter (``fixed=``), drop the offset or
       the covariate that ran off, or use the family the warning names.
   * - *A local maximum* (when the model was fitted)
     - The fit settled, but a simpler model that the family tends to fits
       better. The estimates are sensible, not the best there are.
       ``model.maximum`` says ``"local maximum"``.
     - Fit the simpler model that the warning describes, or one with fewer
       parameters, and compare. A Wald or a bootstrap bound describes the
       reported fit only. A likelihood-ratio bound says that it can be short:
       check it with ``bound_check``. A regression on truncated data says
       this where its likelihood is higher from another start, and names that
       start. All its bounds are measured from the fit reported, and none of
       them says so: fit it with that ``init=`` too, and compare. Such a fit
       may not settle, as the likelihood can go on rising from there. Not
       every higher place is found (8 of the 12 known were), so a fit that
       does not say this can still have one.
   * - *The Wald bound on the quantile is not to be trusted at every p*
     - The model says that only a share of the units ever fails, or that a
       share failed at 0, and the ``p`` asked for is within that share's own
       error. The quantile may be infinite there (or 0), and the default bound
       does not allow for it.
     - ``method="lr"`` on a distribution, ``method="bootstrap"`` on a
       regression, as the warning says.
   * - *The mean is not defined* at some rows
     - For those covariates the model is not a distribution (an additive hazard
       that falls below 0).
     - Do not use the model at those rows.
   * - Anything else
     - The message says what is in doubt.
     - What the message says to use.

A bound can also be refused: a ``ValueError``, not a number. That is
deliberate. SurPyval refuses a bound it knows to be wrong for the fit in hand,
and the message names what to use instead.

What the warnings cannot see
----------------------------

The check after a likelihood-ratio search is a good test of the search, and no
more than that. A Wald or a bootstrap bound has no such check, so its silence
says less.

- **It looks near the bound.** It steps outwards from the bound along the edges
  of the region. If the region has a second piece, away from the first, the
  check does not find it.
- **An interval is one piece.** Sometimes two separate ranges of values both
  fit the data, and the interval reports only the one around the estimate. It
  is found by walking out from the estimate to the first value that is rejected
  on each side, as R's ``profile`` and ``confint`` report it. A Kijima-II fit's
  ``alpha`` on a small data set has the 90% set [2.8, 6.9] and [11.25, 17.92],
  and the interval [11.25, 17.92]. Finding every piece would need a global
  search, which is not done. A bound on a function (``cb``, ``quantile_cb``,
  ``mean_cb``) is one piece of that function's values in the same way: two
  ranges that overlap in those values are one piece, though the parameters
  behind them are far apart. An ``ExpoWeibull`` fitted to few lives can have a
  second range near a simpler model, a power law. Where the two overlap, the
  bound goes to the end of both; where values between them are rejected, a
  warning says that there is a second, and gives its ends where it can. A bound
  on one of its parameters ends at the first value rejected as well (#2091).
  On truncated data the same is said where the search had stepped over the
  rejected values into a second range and was brought back. That finds about
  half of such cases. A search that stops at the gap by itself has not seen a
  second, and says nothing.
- **It looks outwards only.** A bound that is too far from the estimate is not
  noticed. (``bound_check``, below, does notice.)
- **It says nothing about coverage.** A bound can be exactly what its method
  defines, and the method can still suit your data badly.

Checking a bound yourself
-------------------------

**Ask for it by a second method.** This is the quickest check. Here is the life
that 10% of the units fail before (B10), from 22 units of which 19 failed:

.. jupyter-execute::

    import surpyval as surv

    x = [26, 48, 130, 93, 28, 73, 79, 38, 117, 31, 68, 84, 73, 93, 118,
         150, 54, 103, 110, 56, 150, 150]
    c = [0] * 15 + [1] + [0] * 4 + [1, 1]
    model = surv.Weibull.fit(x, c=c)

    print("estimate ", model.qf(0.1))
    print("wald     ", model.quantile_cb(0.1))
    print("lr       ", model.quantile_cb(0.1, method="lr"))
    print("bca      ", model.quantile_cb(0.1, method="bca", random_state=1))

Methods that agree do not prove each other right, but methods that disagree
show how much the answer depends on the choice. Here the lower end is 19.9
(Wald), 17.2 (likelihood ratio) and 20.9 (BCa), and the upper 54.4, 49.7 and
47.2. A bootstrap bound also moves with its ``random_state``: 10,000 refits
instead of the default 1,000 give 20.2 to 47.5. Ask for more refits before
reading much into a difference of that size.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    _w = model.quantile_cb(0.1)
    _l = model.quantile_cb(0.1, method="lr")
    _b = model.quantile_cb(0.1, method="bca", random_state=1)
    assert [round(float(v[0]), 1) for v in (_w, _l, _b)] == [19.9, 17.2, 20.9]
    assert [round(float(v[1]), 1) for v in (_w, _l, _b)] == [54.4, 49.7, 47.2]

**Have the fit confirm it.** ``bound_check`` holds what is bounded at its
bound, fits everything else again, and says whether the fit gets worse by as
much as it should there. None of the code that searched for the bound takes
part, so this is a second, independent calculation. Here it is for the lower
and upper bounds on the B10 life above:

.. jupyter-execute::

    check = model.bound_check(0.1, on="quantile")
    print(check)

*Agrees* means that the bound is where it should be; *short* that it is too
close to the estimate, and *past* that it is too far. A side that is open is
not judged. ``values=`` holds it at further values of your own, which
is how to look for a second piece of the region beyond the bound.
:doc:`Coverage`, "Checking one bound yourself", explains each verdict.

Ask for the bound as you did the first time: ``bound_check("beta")`` for a
parameter (``param_cb``), ``bound_check(100, on="sf")`` for a function at a
time (``cb``: ``sf``, ``ff``, ``Hf``, ``hf`` or ``df``), ``on="quantile"`` and
``on="mean"``, with the same ``alpha_ci``, ``bound`` and ``method``, and on a
regression the covariate row (``Z=``). It checks one time, probability or row a
call. A call takes from a fraction of a second to some seconds; the
distributions of three parameters or more can take longer.

It takes the parametric distributions, with an offset, a limited-failure
proportion or zero inflation too, and the parametric regressions. It does not
take ``rmst_cb``, ``mrl_cb``, ``cs_cb`` or ``cb_tvc``, a quantile of a discrete
distribution (check ``ff`` at the count), a fit with weights, or any other kind
of model.

*Agrees* is said only of a best fit that was confirmed. Where the best fit is
infinitely far away, as for some sides of a ``LogNormal`` with an offset, that
may not be possible, and the answer is *not confirmed*: neither right nor
wrong. (Where the bound is measured from a limit of the family that fits better
than the fit, as an ``ExpoWeibull``'s and a ``GeneralizedF``'s can be, so is
the check.) And the refit starts from several points but cannot try every one,
so on a model of three parameters or more a *past*, or in rare cases an
*agrees*, can come from a fit that is not the best there is. *Short* is always
shown by a fit that is inside the region.

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert check.status == ["agrees", "agrees"], check

**Measure its coverage at your design.** ``coverage_check`` takes your fitted
model as the truth, simulates data sets like yours from it, and counts how often
the bound holds:

.. code-block:: python

    print(model.coverage_check(0.1, on="quantile", bound="lower",
                               method="lr", random_state=1))

:doc:`Coverage` explains the result. On this fit, the Wald lower bound on the
B10 life that claims 95% holds the truth 90% of the time.

**Refit without the part in doubt.** When a warning names a parameter (an
offset, a shape, a coefficient), fit the model again with it held at a value you
can defend (``fixed=``), or without it. If the bound you care about hardly
moves, the doubt does not matter for your question. If it moves a lot, the
answer rests on that parameter, and the data say little about it.

Known limits
------------

These are the shortfalls known today, and the exceptions to what is said under
`What is tested`_. A number is the open issue's.

**The number can be short, or meaningless.** Each of these gives a warning when
it can matter, unless its entry says otherwise:

- *A mixture at a lower peak* (``MixtureModel``). Its likelihood has several
  peaks, and the bounds are those of the one that the fit is at, with no
  warning where another fits the lives much better. They can be far too wide
  then. ``model.plot()`` shows it: the line runs past a bend or a step of the
  points. It is less common with more lives, and not unknown with 200.
- *Truncated data* (``tl=``, ``tr=``). The data can also allow a simpler model
  that the family only tends to (a Pareto for a ``Weibull``, say), and the
  values it adds can lie far from the estimate, or in a second piece of the
  region. For a ``Weibull`` without an offset or a parameter held, most bounds on
  ``alpha``, ``beta``, ``sf``, ``ff``, ``Hf`` and quantiles are worked out without a
  search: each is the first value, on the way out from the estimate, that no Weibull
  allowed at this level has, and a side is open only where the values were followed to
  a limit of the family. They mean what a searched bound means. A second range past
  rejected values is left out, and a warning names the likelihood's other peak where
  the level allows it (:doc:`/proofs/truncated_bounds`).
  ``model.solution.bounds("sf", at=100)`` lists every range (:doc:`/proofs/every_range`).
  The other bounds are searched
  for. The search used to stop short of them, with no warning, on about one
  fit in 50. On a distribution, or a regression other than additive hazards,
  the likelihood is now followed out to there, and a bound that is short is
  taken out to where it belongs. Where the likelihood can no longer be computed
  on the way, the bound is as far as it could be followed, with a warning, or
  with none where it is a tiny number in place of 0. That second look is not
  taken with an offset, a limited-failure proportion or zero inflation: compare
  those bounds with ``method="bootstrap"`` (#2100).
  A regression's region can also run along a long, narrow ridge, where a
  coefficient and the baseline run off together, or have further parts that the
  search does not see from the first. A bound on a quantile, of ``cb`` on any
  function, or on the baseline's shape (a ``Weibull``'s ``beta``, a
  ``LogNormal``'s ``sigma``), of a proportional hazards or proportional odds
  regression, or of an accelerated failure time one on a log-time baseline, is
  therefore looked at again in coordinates in which such a ridge is straight.
  With one or two covariates, a far more thorough look past 1,140 such ends, on
  55 random truncated fits, found one that was short, and that one had a warning
  (#2043).
  With three covariates or more the region can have dozens of parts. On 26
  random fits with three to five, none of 237 ends without a warning was short by
  more than 0.1%, and five of the 86 with one were. A look can still miss a part,
  though, and such a bound can take minutes. It warns where a look finds the
  likelihood to be higher than at the estimates, which are then of a lower peak:
  fit again from the ``init=`` that it names.
  All this covers the ``Exponential``, ``Rayleigh``, ``Weibull``, ``Gumbel``,
  ``LogNormal``, ``Normal``, ``Logistic`` and ``LogLogistic`` baselines. A
  ``LogNormalPH``, ``NormalPH`` or ``LogisticPH`` can also tend to a hazard that
  starts at a threshold, just before the first failure, and the likelihood can
  then grow without limit. The region has no end that means anything there: the
  bound is the one near the estimate, with a warning.
  Another bound of a regression on truncated data (``mean_cb``, ``rmst_cb``, a
  coefficient, along a covariate path, a ``Gamma`` baseline) can stop short along
  such a ridge, often with no warning. Compare these with
  ``method="bootstrap"``, or use ``quantile_cb`` or ``cb`` instead, where it
  matters.
- *A huge number for "no bound", or a tiny one for 0.* Where the data set no
  limit on one side, the search can stop at a very large number (from a hundred
  times the estimate to the largest there is, 1.8e308) or at a tiny one (0.007
  for a shape). Read these as no upper or no lower bound. There is not always a
  warning. With three parameters or more on truncated data (a regression's
  quantile, say) some such bounds on a function are infinity, or 0, instead.
  An upper bound on a quantile or the mean of a truncated regression that is
  still a million times the estimate, and the largest value in the data, says
  that it may be one with no end, unless the region is seen to end there. A
  distribution's, on truncated data, that is 1e100 times the largest time or
  more is given as infinite where that can be shown, and has a warning where it
  cannot.
- *Additive hazards regressions, at covariates where the failure rate might,
  within its uncertainty, be negative, which is impossible.* Part of the
  default (Wald) interval then belongs to no distribution. ``cb``,
  ``quantile_cb``, ``mean_cb``, ``rmst_cb``, ``cs_cb``, ``rmst``,
  ``rmst_diff`` and, along a covariate path, ``cb_tvc`` say so. Compare with
  ``method="bootstrap"``.
- *A covariate path given as a function,* with a jump away and back that is very
  brief. Such a pulse can be missed whole, and its share of the cumulative
  hazard with it: on one example the 95% bounds moved by up to 0.9%. A
  regression's call along the path says when it has missed one, unless the
  pulse is briefer than about 1/2,500 of the time asked. A fit on such a path,
  and a multi-state model along one, do not say so. Give the times at which the
  path jumps (``CovariatePath.from_callable(..., breakpoints=...)``).
- *ExponentialAH with a constant among its covariates* (an intercept, say, or an
  indicator for every group) *that the fit needs.* The baseline's rate is a
  constant too, so the column is left out of the fit, with a warning, wherever
  the best fit is the same without it, and the bounds are right: those of the
  model with the constant, which can be wider than those of a fit you make
  without the column. The best fit is not the same where the failure rate at
  covariates of 0 would be negative: a covariate that runs from 5 to 10, say.
  The column is kept there, and where the fit is not a verified maximum, and the
  search for a likelihood-ratio bound can stop short. Every such bound says so.
  Fit with ``center=True``, which never needs the column (#2049).
- *Bootstrap bounds at 99% and above.* The models make 1000 refits unless you
  ask for more. A two-sided 99% bound then has about five refits beyond each
  end, and moves more from one ``random_state`` to another than a 95% one;
  2000 leaves about ten. A 99.9% bound rests on the single most extreme refit
  at each end; at a higher level it is still that refit, and stops growing.
  Every bound that rests on so few says so, and names the ``n_boot`` to ask
  for: 20000 at 99.9%.
  Below 99% a bound says so where the refits you ask for are so few that it
  is the most extreme one: a two-sided 95% bound from fewer than 40.
- *Panel multi-state models.* A likelihood-ratio bound on a function (``cb``,
  ``sojourn_cb``, ``length_of_stay_cb``) can stop short of its region, and every
  one that took a search says that it may. Without covariates this is rare: two
  ends were found, 1.4% short at 99% and 0.8% at 80%, besides 696 that were not
  short. With covariates and few subjects it is more common: in 42 simulated studies
  of 25 to 45 subjects, 5 of 1,512 ends were short, one of them 0.540 where the
  region reaches 0.572. Compare the bound with ``method="bootstrap"`` (#2029).
- *ChangePoint.* A likelihood-ratio bound on a function (``expected_events_cb``,
  ``cif_cb``, ``iif_cb`` and the others) can stop short of its region where that
  has no end in the shape of the curve, as on left-truncated (``tl=``) failures
  of a power law (``CrowAMSAA``, ``Duane``), on right-truncated data (``tr=``)
  and on a base model of your own. Every such bound says that it may. An upper
  bound on the expected events is then often a large number where there is no
  limit. Compare it with ``method="parametric_bootstrap"`` (#1922).
- *InflectionS on right-truncated data.* The bounds of any other
  ``InflectionS`` fit are worked out over the whole of its likelihood-ratio
  region, which is often long, curved and open. With right truncation the best
  ``a`` has no closed form, and they come from the same search as other models',
  which can stop short in such a region: on data with no truncation by up to a
  third, and by a quarter with no warning. With several systems, compare them
  with ``method="bootstrap"``; one system's right-truncated data have no
  bootstrap (#2043).
- *A distribution with an offset, at a level whose likelihood-ratio region
  reaches the first failure.* The likelihood is unbounded there, and a bound on
  a parameter can stop short of the region. Every one that is a number, and not
  the edge of the parameter's range, says so, but for one on the offset itself
  of a model with no limited-failure proportion or zero inflation, which was
  right wherever checked. The bounds on a function are
  ``nan`` there, with a warning (#2075).
- *Joint models of few items* (``WeibullJointPH`` and its kind). The search for
  a likelihood-ratio bound on a function (``cb``) at 99% can wander without
  end, so it is stopped after it has tried 20,000 sets of parameter values a
  side, which takes some minutes. The bound is then the furthest point it had
  found, and may be short: compare it with ``method="bootstrap"``.
- *ModifiedGompertzGrowth.* A likelihood-ratio bound on a stage's reliability
  can stop short of its region, with no warning: on 48 simulated tests 3 of 576
  ends did, by 0.3% to 4%. Compare it with ``method="parametric_bootstrap"``
  (#1831).
- *The 4-parameter Beta* (``Beta4``), *most often on interval-censored data.* A
  likelihood-ratio bound on a function can stop short: on 60 values known to
  0.1, whose likelihood is highest with the upper end at infinity, the 80%
  upper bound on a survival was 0.747 where the region goes past 0.78. It can
  on other data too, where fits with an end of the support near infinity go
  further than those near the estimate: on 40 times censored on both sides, the
  99% upper bound on the mean was 105.695 where the region goes to 105.702.
  Or the other way round, where it is the estimate that has an end near
  infinity: on 40 times, some left-censored, the 80% lower bound on ``beta`` was
  1.68 where the region goes to 1.29.
  Unless both ends are held, every likelihood-ratio bound of a ``Beta4`` says
  that it can be short. ``bound_check`` can show that it is, but cannot confirm
  that it is not: it can miss the same part of the region, so it says *not
  confirmed* there. Compare with ``method="bootstrap"`` (#1872).
- *The 4-parameter Beta,* where the data cannot rule out a shape below 1. The
  likelihood is then unbounded, with an end of the support on the smallest or
  the largest observation. A bound on a function (``cb``, ``quantile_cb``,
  ``mean_cb``) or on a parameter is then over the fits on the estimate's side of
  that degenerate one, which is left out: values past the bound can fit as well.
  Each of them says so. Hold the ends if you know them, or fit with
  ``how="MPS"`` and use its bootstrap bounds (#1872).
- *ExpoWeibull,* a fit that warned of a power law that fits better ("A local
  maximum", or "No finite maximum" where it ran all the way there). A
  likelihood-ratio bound on a function is searched for near the power law and far
  from it, and can still miss a part of what the level allows. On random samples
  of few lives, none of 576 ends was found short, and in a second study one of
  546 was, an upper bound on a hazard, by 0.17%. With failures at 0, a
  limited-failure share, a known hazard ratio or truncated data, less is
  searched, and more can be missed. Every such bound says that it can be short,
  and ``bound_check`` shows whether it is. It cannot hold an upper bound of 0
  itself (``sf`` past the last failure): there, hold values above it with
  ``values=`` (:doc:`univariate/expo_weibull`).

**Slow:**

- *RoystonParmarPO.* A likelihood-ratio ``mean_cb`` takes minutes: about four
  for 20 lives, and on one data set it was not back after an hour. A bound on
  a function at a time, or on a quantile, takes seconds.

**Refused,** because the bound was found wrong, or could not be checked against
an independent answer: see the entries marked refused in :doc:`Bounds Matrix`.
The widest case is the likelihood-ratio bounds of additive hazards regressions,
which are offered on the ``Exponential``, ``Rayleigh``, ``Weibull`` and
``Gompertz`` baselines only.

If you meet a bound that looks wrong and is not on this list, please
`report it <https://github.com/derrynknife/SurPyval/issues>`_ with the data and
the call.
