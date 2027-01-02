When a Fit Has a Solution
=========================

A fit looks for the parameters that are best by some measure: the most likely
ones, say. For some data there are none. The likelihood of a Weibull with one
failure at 100 and one unit still running at 40 rises for ever as the shape
grows, and whatever a search returns there is only where it stopped.

**The aim.** For every model, and for any combination of observations,
censoring and truncation, SurPyval should know the condition on the data that
guarantees that the fitting method has a solution, one or more. Then:

- data that meet the condition are fitted;
- data that do not are refused, with the reason;
- nothing is refused, or let through, by a rule of thumb.

This page gives the conditions known so far, and says for each model what is in
the package and on what grounds, and what is open. It is not finished.

A claim here is **proven** only where `Lean <https://lean-lang.org>`__, a program that
accepts a proof only if nothing is missing, has checked the whole of it. It is
**worked out, not checked by Lean** where it names theorems that are written out in this
documentation, on :doc:`Proofs That a Fit Has a Solution` or a page like it: they can be
wrong. It is **argued** where the reasoning is only in the code's documentation.
:doc:`What Is Proven` has the first kind on one page, and :doc:`Proof Record` has every row
in detail.

What counts as a solution
-------------------------

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 18 40 42

   * - Fitting method
     - A solution is
     - There may be none because
   * - Maximum likelihood (``how="MLE"``, the default)
     - parameters that no others beat in likelihood
     - the likelihood keeps rising as the parameters run off to the edge of
       their range
   * - Partial likelihood (Cox models)
     - coefficients that no others beat
     - the covariates separate the units that failed from those that did not
   * - Spacings (``how="MPS"``)
     - parameters that no others beat in the product of the spacings
     - as for the likelihood
   * - Least squares (``how="MSE"``)
     - the curve closest to the plotted points
     - ever steeper or ever flatter curves can come closer than any member
   * - Probability plot (``how="MPP"``)
     - the line closest to the plotted points
     - without an offset, only where there are not failures at two ages
   * - Moments (``how="MOM"``)
     - parameters whose moments are the sample's
     - no member of the family has those moments
   * - Estimating equations (``AdditiveHazards``, ``BuckleyJames``, ...)
     - a root of the equations
     - the equations need not have a root, or can have several

There can be more than one solution:

- *Two answers can be equally good.* Both are solutions, and a fit returns one.
  A Weibull's fit has the other in ``model.other_peaks`` and warns of it.
  :doc:`proofs/equal_peaks` says for which data two Weibulls tie, with an example to
  check by hand.
- *A whole curve of answers can be equally good.* Units all looked at once, at
  one age, say only what share had failed by then, and a Weibull of every shape
  can give that share. The data cannot choose, so SurPyval refuses them too. The
  conditions on this page are for a solution that is not one of a curve.

*A lower peak* is not a solution, though a search can stop there. A fit whose
``maximum`` is ``"verified"`` was found to be a solution: no parameters are more
likely (by more than :math:`10^{-6}` in the log-likelihood).
:doc:`proofs/number_of_peaks` says how many peaks there can be.
For a mixture of Weibulls, :doc:`proofs/mixture_highest_peak` shows how the highest
peak could be found and be known to be the highest; no fit does so yet.

One description for all data
----------------------------

Observations, censoring and truncation can be mixed in any way because every
row says the same two things: the *range* in which its unit failed, and the
*window* in which it had to fail to be in the data at all.

.. list-table::
   :header-rows: 1
   :class: wrap-cells
   :widths: 34 26 20 20

   * - The row
     - Given as
     - Range of the failure time
     - Window
   * - Failed at :math:`x`
     - ``c=0``
     - :math:`x` alone
     - every time
   * - Still running at :math:`x` (right censored)
     - ``c=1``
     - after :math:`x`
     - every time
   * - Found failed at :math:`x` (left censored)
     - ``c=-1``
     - up to :math:`x`
     - every time
   * - Failed between :math:`a` and :math:`b` (interval censored)
     - ``c=2``
     - :math:`a` to :math:`b`
     - every time
   * - Any of these, entered late at :math:`l` (left truncated)
     - ``tl``
     - as above
     - after :math:`l`
   * - Any of these, known only because it failed by :math:`r` (right
       truncated)
     - ``tr``
     - as above
     - up to :math:`r`
   * - Any of these, with both
     - ``tl``, ``tr``
     - as above
     - :math:`l` to :math:`r`

The likelihood of a row is the chance of its range (the density, for a single
time) divided by the chance of its window. A count ``n``, or a weight above 0,
repeats a row, and changes no condition that asks only whether there is a row
of some kind.

So a condition need not be given for each combination. It is a statement about
ranges and windows, and holds for every mixture of them.

How a condition is found
------------------------

As parameters run off to the edge of their range, a family tends to a few
simpler laws, its *limits*. A Weibull can gather at one age (its shape without
end), or flatten until the chance of having failed is the same at every age
(its shape to 0). On given data the likelihood tends to some highest value on
the ways to each limit, often 0. (Not always to one value: with a failure at 100
and a unit running at 40 a law that gathers at 100 can have any density there.)

    **There is a solution exactly when some member of the family is at least
    as likely as the highest value that the likelihood tends to on any way to
    the edge.**

(The likelihood is continuous, so if those values are all beaten by some member, the
search can be confined to a closed and bounded set of parameters, and there is
a highest point in it.) So the work for a model is to list its limits, every
way to the edge accounted for, and to say in terms of the ranges and windows
which data each of them explains too well. Three outcomes are possible:

- the rows alone tell, by a condition such as "no single time explains every
  row". It is checked before the search;
- the rows do not settle it, but the best limit can be worked out. Then the fit
  has to beat it: a fit that does proves that there is a solution, and one that
  does not reports ``"no finite maximum"``;
- the limits are not known, or not all. Then nothing is known either way.

Whether there is a solution is the first question. The second is whether the
answer returned is one: see "Proof of the maximum" in
:doc:`Parametric Estimation`.

The conditions for one sample
-----------------------------

By maximum likelihood, without covariates or options. "One time explains every
row" means that some single failure time lies in the range of each: an exact
failure at 0.5 and a unit found failed at 1, say, or the intervals 1 to 3 and 2
to 4. Ranges that only touch at a time share it.

*Found failed* covers more than ``c=-1``. An interval that starts at 0, for a
family of ages, says no more than that the unit had failed by its end, and nor
does a discrete family's failure at the count 1. Each counts as a unit found
failed, here and in the table.

.. list-table:: Any mix of failures and censoring, no truncation
   :header-rows: 1
   :class: wrap-cells
   :widths: 30 70

   * - Family
     - What the data need
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV,
       DiscreteWeibull
     - No single time explains every row. With no exact failure and no
       interval, also: the units found failed have a higher mean log age than
       those still running (the mean age itself for the Normal, Logistic,
       Gumbel and GumbelLEV). A DiscreteWeibull's failure at the count :math:`k`
       is read as one between :math:`k - 1` and :math:`k`, so failures at 4 and
       5 touch at 4 and are not enough. *Exact.*
   * - Gamma, Beta
     - The same (for the Beta, the mean of :math:`\log(x / (1 - x))`).
       *Exact.*
   * - Exponential, Rayleigh
     - Some unit is known to have failed, and some unit to have lasted past
       age 0. One exact failure does both. *Exact.*
   * - Poisson, Geometric
     - Some unit is known to have failed, and some unit to have lasted past
       the first possible value (0 for the Poisson, 1 for the Geometric).
       *Exact*, but counts that are all at the first value are fitted, with a
       warning: the limit, a mean of 0 or a chance of 1, is a law of its own.
   * - BirnbaumSaunders
     - No single time explains every row, and the likelihood rises from both
       other limits: half of the units never fail, and half fail at once. The
       slope from each is worked out from the data. Failures at two ages are
       enough. *Exact.*
   * - InverseGaussian
     - No single time explains every row, and the likelihood rises from the
       law with an infinite mean, which it does unless too many units outlast
       the failures. *Exact* for failures and running units, *enough* for
       other rows.
   * - Gompertz
     - No single time explains every row, and some row is an exact failure or
       an interval. With neither, it is enough that the share found failed at
       the youngest age is below the share over all ages. *Enough.* None where
       one time explains every row, or, with neither, where the share found
       failed among the units looked at up to an age is never below the share
       over all ages.
   * - Hypoexponential of two stages, on failures and running units
     - One failure after age 0. *Exact.*
   * - GeneralizedGamma, on failures without weights
     - Some member is more likely than both the best power law that ends at
       the last failure and the best Pareto law from the first. The fit works
       it out over every parameter value; there is no simpler condition on the
       ages, and small samples often fall short. *Exact.*
   * - GeneralizedGamma on other rows, ExpoWeibull
     - No single time explains every row, and some member is more likely than
       each law that the family tends to: the best power law that stops at an
       age, and the best Pareto law from one (GeneralizedGamma) or the best
       Frechet law (ExpoWeibull). With no exact failure and no interval, also:
       the units found failed have a higher mean log age than those still
       running, and the member is more likely than the same chance of failure
       at every age. *Exact.* Two different failures can be enough. Where the
       search ends at a peak below such a law, the peak is kept as a ``"local
       maximum"``, with a warning; other data without a solution are refused.
   * - Beta4
     - *None* with an exact failure: the likelihood has no upper limit, as an
       end of the support can close on one. (But for a unit known to have failed
       before the first of them together with one that lasted past the last:
       then, as without an exact failure, it is not known.)
   * - NegativeBinomial, BetaGeometric
     - The likelihood rises from the simpler law that the family tends to (a
       Poisson of :math:`x - 1`, a Geometric), and, where no unit is known to
       have failed after 1, from a law whose units fail at 1 or never. For a
       NegativeBinomial on failures alone the first is that the variance of
       :math:`x` is above the mean of :math:`x - 1`. *Enough*, and for a
       NegativeBinomial on failures alone *exact*.
   * - ``Discretize`` of a continuous family above
     - What that family needs, with a failure at the count :math:`k` read as
       one between :math:`k - 1` and :math:`k`: failures at 4 and 5 are not
       enough (they touch at 4), failures at 4 and 6 are. *Exact* where the
       family's own condition is.
   * - Uniform
     - On failures, two ages: the answer is the first and the last. With other
       rows, no single time that explains every row; and with no failure at a
       known age and no interval, also a higher mean age of the units found
       failed than of those still running. *Exact*.

*Exact*: there is a solution exactly when the data are so. *Enough*: when they
are so there is a solution, and otherwise there may still be one. The grounds
of each are in the tables under "What is in the package" and in
:doc:`Proof Record`.

.. list-table:: With truncation, on any mix of failures and censoring
   :header-rows: 1
   :class: wrap-cells
   :widths: 30 70

   * - Family
     - What the data need
   * - Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV,
       DiscreteWeibull
     - Four things are *enough*:

       1. some unit without a left truncation is known to have been running
          at some time;
       2. some unit without a right truncation is known to have failed by some
          time;
       3. some unit is known to have been running at one time and to have
          failed by another (an exact failure is), in a window open on one
          side at least;
       4. no single time explains every row.

       An interval that starts where its own window does says only that the unit
       failed by its end, and one that ends where its window does only that it
       was running at its start. For a GumbelLEV no failure may be exactly at
       its own ``tr`` either: it can raise the likelihood without limit.

       Where they do not all hold there can still be a solution: the fit has
       to beat the best limit. There is *none* where one time explains every
       row, with an exact failure at it or some room about it (ranges that only
       touch settle nothing under a window); where no unit is known to have
       failed between two times, no window has both ends, and the units without
       a window all had failed, or were all running; and, for a Weibull, LogNormal, Normal and Gumbel whose units all entered late
       and then failed or are still running, where the failures come too
       early: their mean :math:`y` is below
       :math:`\sum (y^2 - l^2) / (2 \sum (y - l))` over all the units, with
       :math:`y` the age (its log for the first two) and :math:`l` its value at
       entry.
   * - Exponential, Rayleigh
     - No condition is worked out in advance, but every fit that has a
       solution is shown to be it, by an argument.
   * - Gompertz
     - No condition is worked out in advance. With late entry, on failures and
       running units, a fit that has a solution is shown to be it, by an argument.
       In other windows, or with other rows, a ceiling shows it for most data.
   * - Gamma, Beta, BirnbaumSaunders, InverseGaussian
     - Not known. *None* where one time explains every row, or where the units
       were all seen through one window and looked at once, at one age.
   * - Uniform
     - On failures, two ages, and the first of them not exactly at its own
       ``tr``: the likelihood would rise without limit there. With other rows,
       some Uniform as likely as every law that it tends to as an end runs off,
       or comes up to the end of a window; the fit settles which. *Exact.*
   * - The others
     - Not known.

Three examples:

.. jupyter-execute::

    import surpyval as surv

    # One failure, and a unit still running at a later age: enough
    model = surv.Weibull.fit([100, 40, 150], c=[0, 1, 1])
    print(model.params.round(2), model.maximum)

.. jupyter-execute::

    # One failure, and a unit still running at an earlier age: one time (100)
    # explains both rows
    try:
        surv.Weibull.fit([100, 40], c=[0, 1])
    except ValueError as error:
        print(error)

.. jupyter-execute::

    # An exact failure, a unit found failed, one still running, an interval,
    # and late entries, all in one sample
    model = surv.Weibull.fit(
        [[8, 8], [12, 12], [15, 15], [6, 11]],
        c=[0, -1, 1, 2],
        tl=[5, 0, 9, 0],
    )
    print(model.params.round(2), model.maximum)

.. jupyter-execute::
    :hide-code:
    :hide-output:

    assert surv.Weibull.fit([100, 40, 150], c=[0, 1, 1]).maximum == "verified"
    assert model.maximum == "verified"
    try:
        surv.Weibull.fit([100, 40], c=[0, 1])
    except ValueError as error:
        assert "no maximum" in str(error)
    else:
        raise AssertionError("data with no maximum were fitted")

What is in the package
----------------------

In the tables below:

- **Condition checked**: before the fit, the condition is checked on the data.
  Data that have no solution by it are refused, and there is one for the data
  that are fitted. (For a regression a direction is refused only once it is
  confirmed in exact arithmetic. One that is not is left to the fit, which then
  says that it ended without a finite maximum.)
- **Condition mostly checked**: the rows settle it for most data. For the rest,
  the fit has to beat the best limit, or it reports ``"no finite maximum"``.
  *That label alone does not settle it.* It says that the fit ended at the limit of its
  parameters, and is no better than that limit. That there is no solution is
  shown only where ``model.maximum_exists`` is ``False``, or the data were
  refused.
- **Fit shown to be the best**: the numbers returned are shown to be a
  solution, each time, by a ceiling over every parameter value or by a formula,
  and ``model.maximum`` is ``"verified"``. On a few samples the ceiling can fall
  short, and the fit then says ``"not proven"``. "Fit argued" is short for the
  same, with an argument for the ceiling and no written theorem.
- **No solution**: there is none on such data, and ``model.maximum_exists`` says
  so. A fit that ends at a peak is a ``"local maximum"``.
- **Open**: neither. The fit is checked to be at a peak, and ``model.maximum`` is
  ``"not proven"``. Some data that have no solution may still be refused.

Each is followed by its grounds: *proven* or *worked out, not checked by Lean*, with
the theorems that it rests on, or *argued*. Where a table names no theorem for what
the data need, that is argued.

"Fit argued" with no word of a condition means that there is a solution wherever
the fit says ``"verified"``, but that nothing says so before the fit.

One sample
^^^^^^^^^^

.. include:: solution_tables/without.inc

.. include:: solution_tables/with.inc

With a window, the ceiling for a Weibull, Gumbel, GumbelLEV or Gompertz takes
longer with more different rows. The fit works it out up to about 100 different
rows for a Weibull and a Gumbel, and about 50 for a GumbelLEV and a Gompertz;
the exact number depends on the data. With more, the fit says ``"not proven"``:
call ``model.maximum_check()``, which works it out in a second or so for 1,000
different rows.

For a Normal and a LogNormal it is the different ranges and windows that count,
up to about 100. Failures at known ages that share a window count once, so the
ceiling takes no longer for thousands of them than for ten.

For a Logistic and a LogLogistic it is the different ages, those of entry
among them, up to about 1,000 for certain and often some thousands.

.. include:: solution_tables/options.inc

.. include:: solution_tables/methods.inc

Models with covariates
^^^^^^^^^^^^^^^^^^^^^^

Here a new way to the edge opens: a coefficient can run off. For the
regressions whose rows read a unit's age through one number, linear in the
coefficients, one condition covers every kind of row:

    **There is no direction in which the parameters can be moved for ever that
    never makes a row less likely and makes some row likelier.**

The two cases to look for are *a group in which nobody failed*, whose
coefficient runs off, and *failure ages that the covariates explain exactly*,
such as one failure age in each group (not for an Exponential, which cannot
gather at an age). A linear programme looks for a direction, and data are
refused only on one that is confirmed in exact arithmetic.

.. include:: solution_tables/covariates.inc

Recurrent events
^^^^^^^^^^^^^^^^

.. include:: solution_tables/recurrent.inc

Other models
^^^^^^^^^^^^

.. include:: solution_tables/others.inc

Where a count still stands in for a condition
---------------------------------------------

Where no condition is known, SurPyval asks for at least as many different
values, not counting units still running, as there are free parameters. That is
a rule of thumb, not a proof, and it errs both ways. It refuses some data that
have a solution: a Hypoexponential of two stages on a unit that failed between 2
and 5 and others still running at 3, 4 and 6, say. And it lets some through that
have none. It is still used for:

- every family with ``how="MPS"``, ``"MSE"`` and ``"MOM"``, unless the data are
  shown to have a best answer, as a ``Weibull``'s and most others' are by ``"MPS"``;
- GeneralizedF and Beta4, and an ExpoWeibull with a window or an option; a
  GeneralizedGamma with censored rows or an ExpoWeibull without them, where
  nothing is shown of the data and the search ends at no peak; a Hypoexponential with units found failed, intervals or
  more than two stages;
- truncated data, for every family but the seven from Weibull to GumbelLEV,
  the DiscreteWeibull, Gamma, Beta, BirnbaumSaunders, InverseGaussian and Uniform,
  and, on most data, the Gompertz; and truncated data with any option, unless the
  rows that the option cannot explain settle that there is a solution;
- a known hazard ratio (``hr``) with a family whose condition is not for one: the
  BirnbaumSaunders, InverseGaussian, GeneralizedGamma, Hypoexponential,
  NegativeBinomial and BetaGeometric; and ``Discretize`` of a Beta;
- the options, wherever the table of options does not say that the condition is
  checked: most families with an offset or with a parameter fixed; a limited
  share for the InverseGaussian, BirnbaumSaunders and every family that the table
  leaves open, and without an exact failure for the Gamma, Beta and Gompertz;
  zeros where a unit found failed can have been one, for all but a Weibull,
  LogNormal or LogLogistic with an exact failure above 0; and two options at once
  other than a limited share with zeros;
- ``JelinskiMoranda`` on one failure, though its condition is known, and
  ``DestructiveDegradation`` on fewer than three units; ``ChangePoint`` where
  its time is estimated, and ``SplineNHPP`` where its knots are not given (it
  needs the failures to place them).

Each condition found takes one of these off the list.

Written, and being checked
--------------------------

For the models below an argument has been written, and is being checked by
someone who did not write it. None of it is in the package yet, and what does
not pass the check will not be.

.. include:: solution_tables/checking.inc

What is asked of a claim
------------------------

A claim is called *proven* only where Lean has checked the whole of it. One that is
*worked out, not checked by Lean* has all of this:

1. the condition or the ceiling as a theorem, written out with its reasons, every
   way to the edge of the parameters' range named, and what it does not cover
   said;
2. an allowance for rounding wherever two numbers are compared. (For a fit it may
   be an estimate of the rounding; :doc:`Proof Record` says where the numbers are
   enclosed instead. Refusing data asks for more: exact arithmetic, or a margin
   far beyond any rounding);
3. a reading of the mathematics, step by step, by someone who did not write it,
   and then of the code: does it do what the theorem says?

None of that makes it certain. Random samples do not either: they are used to look for
mistakes, in the mathematics and in the code.

Data are refused only on one of these grounds, or an argument, that they have no solution. Where
neither settles a sample, the fit runs, and says ``"not proven"``.
