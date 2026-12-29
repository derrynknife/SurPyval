:orphan:

What a Row of Data Means
========================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

Every proof about a fit begins with its rows: a unit failed at an age, or was
still running at one, or had failed by one, or failed between two; and it may be in the
data only because it failed inside a window. This page is about the step before that:
from what is typed (``x`` or ``xl`` and ``xr``, ``c``, ``n``, ``t`` or ``tl`` and
``tr``, ``w``, ``Z``) to those rows. It proves that ``SurpyvalData`` hands the
likelihood exactly the chance of what is known, given the window, and says what may be
done to the rows without changing it.

It is about the data, not about any law of failure: a *law* here is any way for a life
:math:`X` to be spread over the ages, continuous or on whole numbers, with
:math:`S(x) = P(X > x)`, :math:`S(-\infty) = 1` and :math:`S(\infty) = 0`. (Where only a
share of the units can fail, the life of the others is :math:`\infty`, which lies in
:math:`(l, \infty]`; all below holds as it stands.) All of it is
simple, and none of it is claimed to be new.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Theorem
     - What it says
   * - 1
     - Each row that is taken adds the log of the chance of what is known given its
       window, times its count; a row that cannot have been seen is refused.
   * - 2
     - Order, equal rows put together or taken apart, a life cut into stays, joining,
       saving and another clock: what they do to the likelihood and to the other
       measures.
   * - 3
     - What the table of the numbers at risk (``to_xrd``) keeps of the rows, and what it
       loses.
   * - 4
     - Which rows say nothing, for a family of laws.
   * - 5
     - They change nothing if and only if each result is that of the other rows alone; for
       which measures the formula sees to that, and for which it does not.
   * - 6
     - The covariates follow their rows: Theorem 1 for a regression.

The end says what is not proven, which models do not take their rows from here, and where
a row that says nothing is used all the same. The
tests are in ``surpyval/tests/test_rows_mean_what_the_proofs_say.py``.

What a row is
-------------

A row has a window :math:`(l, r]`, with :math:`-\infty \le l < r \le \infty` (no window
is :math:`l = -\infty`, :math:`r = \infty`), a count :math:`n`, and one of four things
that are known:

.. list-table::
   :header-rows: 1
   :widths: 26 30 22 22

   * - Known
     - Typed
     - The set :math:`K`
     - Legal where
   * - failed at :math:`x`
     - ``x``, ``c=0``; or ``xl = xr = x``
     - :math:`\{x\}`
     - :math:`l < x \le r`
   * - running at :math:`x`
     - ``x``, ``c=1``; or ``[x, inf]``
     - :math:`(x, r]`
     - :math:`l \le x < r`
   * - failed by :math:`x`
     - ``x``, ``c=-1``; or ``[-inf, x]``
     - :math:`(l, x]`
     - :math:`l < x \le r`
   * - failed between :math:`a` and :math:`b`
     - ``[a, b]``, ``c=2``
     - :math:`(a, b]`
     - :math:`l \le a < b \le r`

:math:`K` is what is known together with the window: a unit that is in the data only
because it failed by :math:`r`, and was running at :math:`x`, failed in :math:`(x, r]`,
and not merely after :math:`x`. So where :math:`K` is not a single age a row adds

.. math::

    n \left[ \log P(X \in K) - \log P(l < X \le r) \right] ,

and a unit failed at :math:`x` has the density :math:`f(x)` (the chance of :math:`x`,
for a law on whole numbers) in the place of :math:`P(X \in K)`. An interval is open on
the left and closed on the right throughout, which a law on whole numbers can tell.

The rule in the last column says that :math:`K` is what the ages typed say, and not
empty. It leaves out one kind of row that could have been seen: a range that starts
before its window or ends after it. SurPyval refuses such a row on purpose, and says
why in the message: the entry age that was typed is then most often not the one the unit
had to outlive to be seen.

Theorem 1: the likelihood has the right terms
---------------------------------------------

**Lemma 1.** *What* ``SurpyvalData`` *does with a row depends on its flag and on the
order of its four ages, with ties, and on which of them are infinite; on nothing else of
the ages. Each age in a term is one of the ages typed.*

*Proof.* These are all the steps between the arrays typed and the terms, in
``surpyval/utils/data_formats.py`` and ``surpyval/utils/surpyval_data.py``, and what
each does with an age:

- ``exact_or_range`` and ``_xcnt_x`` copy the ages into one column or two, look for
  blanks, and compare the two ends of a range;
- ``_check_interval_flags`` and ``_xcnt_censoring`` compare the two ends;
- ``format_truncation`` copies the window, and ``xcnt_handler`` compares its two ends;
- ``_one_sided_rows`` asks which ends are infinite, and copies the other end;
- ``_check_truncation_bounds`` compares the ages with the window's, and asks which of
  the window's are infinite;
- ``_split_to_observation_types`` asks which of the window's ages are infinite, and
  copies ages into the terms.

None does arithmetic on an age. (The sorting takes the middle of a range, and the lesser
end of a window, to say in which order the rows are kept; the terms are a sum, in which
the order has no say.) So let :math:`g` be an increasing function that leaves
:math:`-\infty` and :math:`\infty` where they are. Every comparison has the same answer
for the ages :math:`g(a), g(b), g(l), g(r)` as for :math:`a, b, l, r`, so the same
branches are taken, and the terms are the same with :math:`g` of each age. :math:`\blacksquare`

**Lemma 2.** *The terms of many rows are the terms of each, added up; where there are
weights, each times its weight and the one scale* :math:`k = \sum n / \sum n w`\ *. And many rows are
refused if and only if one of them is. A row typed with both an age in* ``x`` *and a range
in* ``xl``\ *,* ``xr`` *is left out first, with a warning, and is not one of the rows.*

*Proof.* Each step above is a mask over the rows, and each check asks whether any row
breaks it, but for three steps that see all rows at once. Where no row is a range, two
columns with equal ends become one: the ages are the same. And rows equal in ``x``,
``c``, ``t`` (and ``w``) are put together, with their counts added, as are the windows
equal in both ends: equal rows have equal terms, so their sum has the added counts.
And the weights are multiplied by one number, :math:`k`, worked out from all rows; the
added counts leave it as it is.
:math:`\blacksquare`

**Theorem 1.** *Let the ages typed be numbers, or infinite where a range or a window is
open, and let the counts be whole numbers above 0, and the weights above 0. If*
``SurpyvalData`` *takes the rows, the terms it gives the likelihood,*

.. math::

    \sum_{\text{x\_o}} n \log f(x) + \sum_{\text{x\_r}} n \log S(x)
    + \sum_{\text{x\_l}} n \log P(X \le x)
    + \sum_{\text{x\_il, x\_ir}} n \log P(a < X \le b)
    - \sum_{\text{windows}} n \log P(l < X \le r) ,

*with* :math:`n k w` *in the place of* :math:`n` *where there are weights, are, for every
law that gives each window a chance above 0, the sum over the rows of the log of the chance of what is known,
given the window. It refuses the rows if one is not legal, and then only, but for two
kinds of row:*

- *a unit running at its own entry age (which says nothing, Theorem 4) is refused;*
- *the flag must go with the ages:* ``c=2`` *is for two ages, and a range of two finite
  ages has no other flag.*

(Blanks, other counts and other weights are refused too, and a row typed in two ways is
left out, as in Lemma 2.)

*Proof.* By Lemma 2 it is enough to look at one row, alone and beside a range (which
keeps the two columns). By Lemma 1 it is enough to look at one row for each order of its
ages: four ages have at most four finite values, so with :math:`-\infty, 1, 2, 3, 4,
\infty` every order, every tie and every choice of infinite ages is there. That is
:math:`6^4` rows for each of the five flags (none, -1, 0, 1, 2), and six ways to type
them (one column; two; ``xl`` and ``xr``; the window as ``t``; two columns beside a range;
``x`` with ``xl`` and ``xr``). ``test_every_order_of_a_rows_ages`` goes through all of
them, and compares the terms with the table above, which it takes from this page and not
from the code. All are right: 322 legal rows in two columns, 110 in one. (The terms are
compared as ages, not as numbers of some law, so the result is for every law.)
:math:`\blacksquare`

What the check cannot show is that the code is as Lemma 1 says it is, which was read.
Two tests stand by it: the terms are the same for ages next to each other in the
computer's numbers, for the smallest and the largest it has, and for negative ones; and
the 322 legal rows in one data set, each with a count of its own, give the 322 rows'
terms, and are refused as soon as one impossible row is put among them.

The last step is the likelihood's: that ``log_df``, ``log_sf``, ``log_ff`` and the
difference of two values are the chances named in the theorem.
``test_the_likelihood_is_the_chance_given_the_window`` compares all legal rows with the
chances worked out by hand, for a Weibull and for a Poisson, to ten digits.

**A single infinite age** is no age, and the theorem does not speak of it.
``SurpyvalData`` takes one in a one-column ``x``, with any flag, where the same row typed
as ``[inf, inf]`` is refused. A unit running at :math:`\infty` is one that never fails:
Kaplan-Meier's estimate reads it so on purpose, and counts it at risk at every age. A
unit failed by :math:`\infty`, or running at :math:`-\infty`, says nothing. A Weibull
takes the first and refuses the second, a Normal the other way round; where it is taken
the estimate is right, with a needless warning. The others have the chance 0, and the
fits refuse them.

Theorem 2: what may be done to the rows
---------------------------------------

Write :math:`\ell` for the log-likelihood of the rows at any one law.

**Theorem 2.**

*(a) The order of the rows does not change* :math:`\ell`\ *, nor does putting equal rows
together or taking a row with a count* :math:`n` *apart into* :math:`n` *rows.*

*(b) A life may be cut into stays: a unit seen from* :math:`l` *on, with no upper end to
its window, that failed at* :math:`x` *or was running there, may be typed as one running
at* :math:`s`\ *, entered at* :math:`l`\ *, and one failed at* :math:`x` *or running
there, entered at* :math:`s`\ *, for any* :math:`l < s < x`\ *. Without weights that does
not change* :math:`\ell`\ *. With weights (both stays with that of the unit) it does not
change* :math:`\ell / k`\ *, with the scale* :math:`k` *of (c), nor the best answer.*

*(c) Without weights the* :math:`\ell` *of joined data is the sum of the two. With
weights, let* :math:`k = \sum n / \sum n w` *be the scale of each data set and of the
two joined. Then* :math:`\ell / k` *is what adds up.*

*(d) Saved and loaded, the rows are the same to the last digit.*

*(e) Let* ``rescale_time(factor)`` *divide every age by* :math:`q > 0`\ *, and let the
divided ages keep the order of the ages. If* :math:`X` *has the law* :math:`\theta`\ *,
let* :math:`X / q` *have the law* :math:`\theta_q`\ *. Then*

.. math::

    \ell_{\text{new}}(\theta_q) = \ell(\theta) + m \log q ,

*with* :math:`m` *the units failed at a known age where the law has a density, counted as
the likelihood counts them. The best answer of the new data is that of the old, on the new clock,
and so is each region of the likelihood ratio.*

*Proof.* (a) :math:`\ell` is a sum over units, by Theorem 1. The scale of the weights is
made of sums over units too. (b) The two terms are
:math:`\log S(s) - \log S(l)` and what is known at :math:`x` less :math:`\log S(s)`.
But the data have a row more, so with weights :math:`k` is another number.
(c) The likelihood weighs a unit by :math:`k w`; so :math:`\ell / k` is
:math:`\sum n w \log(\cdot)`, a sum over rows without any scale. (d) A number is
written with the digits that single it out among the computer's numbers, the infinite
ends by name, and the rows are read back without being changed. (e) The chance that
:math:`X / q` falls in :math:`(a / q, b / q]` is the chance that :math:`X` falls in
:math:`(a, b]`, so all terms but the densities are equal; the density of :math:`X / q`
at :math:`x / q` is :math:`q f(x)`. The rest is the same number for every law.
:math:`\blacksquare`

In (a) and (c) the numbers are added in another order, which can change a last digit,
and a search that begins from there can stop at another last digit.

In (e) the family must hold :math:`\theta_q` with :math:`\theta`: one with a scale does,
and one that lives on whole numbers, or on 0 to 1, does not. The order is kept but for
ages next to each other: divided by a factor, two neighbours among the computer's
numbers can come out as one. A range between two such ages is then empty, and has the
chance 0. The rows are not looked at again.

The other measures
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Measure
     - Order, equal rows
     - Stays
     - Joining
     - Another clock
   * - Likelihood
     - same
     - same; with weights :math:`\ell / k` (b)
     - adds up; with weights :math:`\ell / k` (c)
     - plus :math:`m \log q`
   * - Numbers at risk; Kaplan-Meier, Nelson-Aalen
     - same
     - same
     - the numbers at risk of the two add up, at all ages of both
     - same, at the new ages
   * - Spacings (``MPS``)
     - same
     - refused: one window for all
     - no rule
     - same, but for ties
   * - Plotted points (``MPP``, ``MSE``)
     - same
     - ``MPP``: see below; ``MSE``: refused, no windows
     - no rule
     - same points on the new clock
   * - Moments (``MOM``)
     - same
     - refused: no windows
     - the moments are means over both
     - moments of the new clock

*Why.* The numbers at risk are counts of units (Theorem 3), which gives the second line;
a stay that ends at :math:`s` and one that enters there are never both counted at an
age. The table has the age of the cut more, and the numbers at the other ages are the
same. The spacings, the plotted points and the moments are functions of the
different ages and of how many units are at each, which is the first column. Plotted
points that come from a Kaplan-Meier or a Nelson-Aalen estimate are the same when a life
is cut into stays, but for the age of the cut; positions that take the number of units
refuse a stay, as it has an entry age. Neither the spacings nor the
plotted points are sums over units, so there is no rule for joined data. On another
clock no chance changes, so the spacings do not, but units failed at the same age count
by their density, which gives :math:`\log q` for each of them, as in (e).

Theorem 3: the numbers at risk
------------------------------

``to_xrd`` is for units failed at a known age or running at one, perhaps entered late,
with no upper end to a window. (For other rows it gives the numbers of a Turnbull
estimate, which are not counts, and this theorem is not about them.) Let
:math:`x_1 < \dots < x_m` be the different ages of the rows, and put

.. math::

    d_j = \#\{ \text{failed at } x_j \}, \quad
    q_j = \#\{ \text{running at } x_j \}, \quad
    e_j = \#\{ x_j \le l < x_{j+1} \} ,

with :math:`x_{m+1} = \infty`: :math:`e_j` counts the units that entered from
:math:`x_j` on and before the next age.

**Theorem 3.**

*(a)* ``to_xrd`` *gives the ages, the* :math:`d_j`\ *, and*
:math:`r_j = \#\{ l < x_j \le x \}`\ *: a unit is at risk from after its entry up to and
with its last age.*

*(b)* ``from_xrd`` *refuses the table if and only if* :math:`e_j > q_j` *for some*
:math:`j`\ *. Otherwise it gives* :math:`d_j` *units failed at* :math:`x_j` *and*
:math:`q_j - e_j` *running there, entered at no known age.*

*(c) So it gives back the counts at each age, failed and running, if and only if every unit entered before
the first age* :math:`x_1`\ *, and the rows themselves if and only if none entered late.*

*(d) Where it does not refuse, the Kaplan-Meier and the Nelson-Aalen estimate, their
variances, and every other function of the* :math:`(x_j, r_j, d_j)` *with*
:math:`d_j > 0`\ *, are the same for the rows it gives as for the rows it came from.*

*Proof.* (a) The code takes the units entered before :math:`x_j` and takes away those
that left before it, :math:`\sum_{i < j} (d_i + q_i)`. A unit that left before
:math:`x_j` had entered before it too, as :math:`l < x`, so what is left is
:math:`\#\{l < x_j \le x\}`. (b) From :math:`x_j` to :math:`x_{j+1}` the units failed
and running at :math:`x_j` leave, and :math:`e_j` come:

.. math::

    r_{j+1} = r_j - d_j - q_j + e_j , \qquad r_{m+1} = 0 .

``from_xrd`` calls :math:`r_j - d_j - r_{j+1} = q_j - e_j` the units running at
:math:`x_j`, and refuses if it is below 0. (c) The counts are the same if and only if
all :math:`e_j = 0`; what is lost even then is the entry age, if there was one. (d) The
rows it gives have at :math:`x_j` the number at risk

.. math::

    \sum_{i \ge j} (d_i + q_i - e_i) = r_j - r_{m+1} = r_j

by the same line; and an age goes only where :math:`d_j = 0` and :math:`q_j = e_j`.
:math:`\blacksquare`

**What does not survive, and is not told.** By (b) the loss is seen only where more
units came than left running. Take two units running at 2 that entered at 1, and two
failed at 6 that entered at 2: ``SurpyvalData([2, 6], c=[1, 0], n=[2, 2], tl=[1, 2])``.
The numbers at risk are 2 and 2. ``from_xrd`` reads them as two units, both failed at 6
and seen from the start, and says nothing.

For a parametric fit no reading of the table could do better. Let the two enter at 5 and
not at 2: the table is the same. The rate of an ``Exponential`` is the failures over the
ages lived in sight, :math:`2 / (2 \cdot 1 + 2 \cdot 4) = 0.2` in the first case,
:math:`2 / (2 \cdot 1 + 2 \cdot 1) = 0.5` in the second, and :math:`2 / 12` for the rows
that ``from_xrd`` gives. The table says how many were at risk at its ages, and nothing
of the time between them.

Theorem 4: rows that say nothing
--------------------------------

**Definition.** *A row says nothing, for a family of laws, if for every law of the family
the chance of what is known is the chance of its window.* Then it adds 0 to the
log-likelihood, whatever the parameters. A failure at a known age adds a density and not
a chance, and always says something. (On whole numbers it is a chance: a failure at 3
seen through the window :math:`(2, 3]` says nothing.)

**Theorem 4.** *Let the laws of a family live above an age* :math:`x_0` *(which may be*
:math:`-\infty`\ *), and let every law give a chance to every range above*
:math:`x_0`\ *. A legal row whose window reaches above* :math:`x_0`\ *, not a failure at a
known age, says nothing if and only if* :math:`K` *and the window are the same above*
:math:`x_0`\ *.*

(A window that ends at :math:`x_0` or before has no chance at all under any law of the
family: such a row cannot be in the data of one, and its term is no number.)

*Proof.* The window without :math:`K` is what the two chances differ by. If it lies below
:math:`x_0` it has none. If some of it lies above, it holds a range there, as :math:`K`
and the window are ranges, and that range has a chance. :math:`\blacksquare`

These are, in words:

.. list-table::
   :header-rows: 1
   :widths: 46 27 27

   * - Row
     - Says nothing of
     - ``SurpyvalData``
   * - Running at :math:`x_0` or before, seen from there or before; so running at 0
     - a family of lifetimes; not of a Normal
     - takes it
   * - Running at its own entry age ``tl``
     - any family
     - refuses it
   * - A range as wide as its window
     - any family
     - takes it
   * - Found failed by the end of its window ``tr``
     - any family
     - takes it
   * - A range from :math:`-\infty` to :math:`\infty`
     - any family
     - refuses it

The family decides, and not the number 0. With zero inflation a unit running at 0 was not
among those that failed at 0, and says so. With an offset that can be below 0, some laws
of the family give a chance to the ages before 0. With only a share of the units that can
fail nothing changes: the unit outlived 0 with the chance 1. An estimate without a law
has no family to go by. For Kaplan-Meier's and the others that count units at risk, a
unit running at 0 says nothing where no unit failed at 0 or before. (At the age of such a
failure it would be among the units at risk.) Turnbull's puts a chance on the ages up to 0 where some row lets it (a unit
found failed by 5, with no ``tl``, may have failed before 0), and there a unit running
at 0 says something. It says nothing where every row lies above 0.

With windows, a curve without a law can give a window no chance at all, which no law of
the theorem does. Of such a curve a row that fills its window does say something: that
the window has a chance. It says nothing only beside the curves that give the window a
chance above 0. ``Turnbull`` gives the curve of the other rows all the same. Whether there
is a best curve, and whether it is the only one, it says of all rows; and where its curve
gives the window no chance, a warning names the units and their range.

Theorem 5: the result of the other rows alone
---------------------------------------------

A row that says nothing stays in the data, as it was given. What it may do to a result is
another question. Let :math:`D` be the data and :math:`D_0` the rows of it that say
something, and :math:`T` anything worked out from data: an estimate, a bound, a test, a
score.

**Theorem 5.** *Adding rows that say nothing, or taking them away, never changes*
:math:`T` *if and only if* :math:`T(D) = T(D_0)` *for all data with some row in*
:math:`D_0`\ *.*

*Proof.* If nothing changes, take away the rows of :math:`D` that say nothing, one after
the other: :math:`T(D) = T(D_0)`. If :math:`T(D) = T(D_0)` for all data, two data sets
that differ in such rows only have the same :math:`D_0`. :math:`\blacksquare`

So what a result has to be is settled: that of the rows that say something. A computation
can leave the others out, which always gives it. Or it can use them, where its formula
gives the same with them as without. For each measure:

**(a) The likelihood.** The terms are 0, so with and without them it is the same function
of the parameters, and so are its best answer, its regions and its curvature. In the
computer the derivative of a term that is 0 need not be, at the start of a support;
``surpyval/utils/silent_rows.py`` proves the likelihood without a unit running there the
same, and leaves the row out. With weights the scale :math:`k` of Theorem 2 has the row in
it: the log-likelihood is another multiple of itself, with the same best answer.

**(b) The numbers at risk.** Let every failure be above 0. A unit running at 0 is at risk
at no age above 0. So at each age of a failure :math:`r_j` and :math:`d_j` are the same, and with them Kaplan-Meier's,
Nelson-Aalen's, Fleming-Harrington's and Aalen-Johansen's estimates, their variances,
the log-rank statistics, and the partial likelihood of a Cox model. The table has an age
more, 0, where nothing happened.

**(c) Turnbull's estimate.** Let every row lie above 0, but for those running at 0, and let
the estimate give every window a chance above 0. The
estimate gives each row's units to the ages in the row, in proportion
to the estimate :math:`p` itself, and takes the new :math:`p` in proportion to the
counts. A row that says nothing is given to all ages in proportion to :math:`p` (with a
window, together with the units that the window kept out). Let :math:`D_j(p)` be the
counts of the other rows, and :math:`\lambda` what the silent ones add. At rest
:math:`p_j` is in proportion to :math:`D_j(p) + \lambda p_j`, which it is if and only if
it is in proportion to :math:`D_j(p)`. So the masses at rest on the same pieces are the
same. (A silent row with a window can bring new ages, the ends of the window. A new age
inside a piece cuts it in two, and the mass of the piece is then split evenly, as nothing
tells the parts apart. The curve is the same at the old ages, and can be another one at
the new age and up to the end of the piece.) Let there
:math:`D_j = \nu p_j`. The numbers reported are

.. math::

    d_j = (\nu + \lambda) \, p_j , \qquad r_j = (\nu + \lambda) \sum_{i \ge j} p_i .

*Kaplan-Meier's* :math:`1 - d_j / r_j` *and Nelson-Aalen's* :math:`d_j / r_j` *don't see*
:math:`\lambda`\ *; Fleming-Harrington's does.* It takes the units that failed at one age
as failing one after the other,

.. math::

    h_j = \frac{1}{r_j} + \frac{1}{r_j - 1} + \dots \quad (d_j \text{ terms, the last in part}) ,

which depends on the size of :math:`d_j` and :math:`r_j` and not on their share alone. As
:math:`\lambda` grows the sum becomes the area under :math:`1 / u` from
:math:`r_j - d_j` to :math:`r_j`, and

.. math::

    h_j \to - \log \left( 1 - \frac{d_j}{r_j} \right) , \qquad
    e^{-h_j} \to 1 - \frac{d_j}{r_j} :

with many silent rows in it Fleming-Harrington's estimate becomes Kaplan-Meier's. For
failures at 3, 5, 8 and 9 and one between 4 and 7, :math:`S(8)` is 0.277; with 300 units
running at 0 among the counts it is 0.201; Kaplan-Meier's is 0.2. Fleming-Harrington is the
default there.

*The bounds see* :math:`\lambda` *for every one of the three.* The variance adds up
:math:`d_j / (r_j (r_j - d_j))` or :math:`d_j / r_j^2`, each in proportion to
:math:`1 / (\nu + \lambda)`, or for Fleming-Harrington's the squares of the terms of
:math:`h_j`, which come to that proportion as the counts grow: the silent units are
counted as if they had
told of the failures. In the example Kaplan-Meier's :math:`S(5.5)` is 0.4 throughout,
with 95% bounds of 0.052 and 0.753; with 40 units running at 0 among the counts they are
0.258 and 0.538, and with 3,000 of them 0.382 and 0.417.

*So* ``Turnbull`` *leaves the silent rows out,* and gives the estimate and the bounds of the
others: 0.277, and 0.052 and 0.753, whatever number of units ran at 0. (Up to version 0.36 it
counted them, and gave the other numbers above.)

This is the step of the likelihood, which the fit takes by its default algorithm, and for
data with windows by both. With ``turnbull_algorithm="EM"`` and no windows it repeats
the step with the estimate asked for. For Nelson-Aalen's and Fleming-Harrington's that
is no step of the likelihood, the masses at rest are not in proportion to the counts,
and both move.

**(d) Plotting positions.** Those from (b) are the same. The others are
:math:`(i - A) / (N + B)`, where :math:`N` is the number of units and :math:`i` a rank
that is adjusted for the units running: after a failure with :math:`r` units left at
risk, itself included, the rank :math:`i'` becomes :math:`i' + (N + 1 - i') / (1 + r)`.
So :math:`N + 1 - i` is multiplied by :math:`r / (1 + r)` at each failure, and

.. math::

    i = (N + 1) \, G , \qquad G = 1 - \prod \frac{r}{1 + r} ,

where :math:`G` has the failures and the units at risk there in it, and no silent row.
The position :math:`((N + 1) G - A) / (N + B)` is free of :math:`N` for every :math:`G`
if and only if :math:`A = 0` and :math:`B = 1`. So the positions ``Mean``, ``Weibull``
and ``ECDF_Adj`` don't see the silent rows, and every other one does (``Blom``,
``Median``, ``Benard``, ``Hazen``, ``Filliben``, ``Exact`` and the rest). A fit with
``how="MPP"``, its plot and its pivotal bounds therefore rank the other rows alone.
``plotting_positions`` called directly is given no law, and ranks all the rows it is given.

**(e) Spacings.** A unit running at 0 adds :math:`\log S(0) = 0` to the sum of the log
spacings. The mean is over all units, so it is another multiple of the same function.

**(f) Moments** are of the ages of the failures and take no other rows. A silent row makes
the fit refuse.

**(g) The size of the sample** in AIC\ :sub:`c` and BIC is the number of failures, exact
or in a range; where there is none, the number of units. A range as wide as its window,
and a unit found failed by its ``tr``, look like failures, though nothing is known
of when or whether they would have failed but what the window says of every unit; and with
no failure at all a unit running at 0 would be counted. The parametric fits, their mixtures, the
parametric regressions, ``RoystonParmar`` and the fits of ``CoxPH`` to ranges leave such rows
out. The other models count them.

**(h) Drawing again** (a bootstrap, a jackknife, a permutation, a forest's trees). A
silent row that is drawn takes the place of one that says something, so that these are
fewer than there were, and a random number of them. The spread between the draws is then
another one. Only a draw from :math:`D_0` has the same.

**(i) What is worked out from all covariates** (their mean and spread, the most that a
penalty weighs against, the cut points of a split) sees the covariates of a silent row.
A mean over :math:`D_0` does not.

The list of the places is at the end of the page.

**Rows that only look silent.** What a row says depends on what its ages are. In
``life_table`` an age is the start of an interval, and a row there means "during that
interval": a unit withdrawn at 0 was seen for a part of the first interval, and is
counted as at risk for half of it. With ``x=[0, 0, 2, 2]``, ``c=[0, 1, 0, 1]``,
``n=[77, 2, 71, 3]`` and ``intervals=[0, 2, 3]`` the 2 units withdrawn at 0 make the
number at risk 152, and not 151 or 153. That row says something, and must stay in the
computation. In a regression on counts (``DiscreteTimeRegression``) an age is a count that
the unit survived: running at 0 is before the first count, and says nothing. No other
function in the list below takes an age as the start of an interval.

Theorem 6: the covariates follow their rows
-------------------------------------------

**Theorem 6.** *Theorem 1 holds for a regression, with the law of each row that of its
own covariates.*

*Proof.* With covariates the rows are neither sorted nor put together
(``group_and_sort`` is off). ``add_covariates`` cuts ``Z`` with the five masks that
``_split_to_observation_types`` cut the rows with (``mask_o``, ``mask_r``, ``mask_l``,
``mask_i`` and ``truncated_mask``), kept from there, so the :math:`k`-th covariates of a
part are those of its :math:`k`-th row. The windows are not put together in a
regression: ``regression_neg_ll`` takes ``x_tl``, ``x_tr``, ``n_t`` and ``Z_t``, one for
each row with a window. The rest is Theorem 1, for each row on its own. :math:`\blacksquare`

``test_the_covariates_follow_their_rows`` numbers the 322 rows by their covariate and
finds each number at its own ages, and ``test_a_regressions_likelihood_is_each_rows_own``
compares a ``WeibullPH`` with the 322 likelihoods of one row each.

What is not proven here
-----------------------

- That the ages typed are the ones meant: a number is taken as the computer's number
  nearest to it, and two ages closer than that are one.
- What other doors do before they come to ``SurpyvalData`` (``from_dataframe``,
  ``from_items``, ``from_histories``, ``from_observations`` and the wide layouts).
- What a fit does with its data before the likelihood: starts, refusals, and the fits
  that do not search the likelihood of the split. The next section names them.
- That the rows of several units are independent, and that a window is why a unit is in
  the data. The likelihood takes both for granted.

.. _rows-of-their-own:

Models that read their rows themselves
--------------------------------------

The theorems hold for what is fitted by the split: the parametric fits by ``MLE``, with
their mixtures, limited shares, zero inflation and offsets; the parametric regressions;
and the Bayesian fits and PyMC models that use its terms. These
read ``c``, ``x`` and the window themselves, and Theorem 1 says nothing of them. The list
was made by reading, and is not complete: some 360 functions of the package compare a
censoring code, and those named are the ones seen to make the terms, the numbers at risk,
a count or a verdict.

*Univariate parametric, beside the split*

.. list-table::
   :widths: 40 60

   * - ``univariate/parametric/optimised_fit.py``
     - ``neg_mean_D`` (``MPS``)
   * - ``univariate/parametric/_fit_inputs.py``
     - ``_rows_as_read``, ``_row_sets``, ``_point_mass_region``, ``_check_inside_support``, ``_initial_guess``
   * - ``univariate/parametric/_maximum_exists.py``
     - ``failure_ranges``
   * - ``univariate/information_criteria.py``
     - ``ic_sample_size``
   * - ``univariate/parametric/_start_stop.py``
     - ``joined_rows``
   * - ``univariate/parametric/_bootstrap.py``
     - ``_log_likelihood``
   * - ``univariate/parametric/_lr_constant_chance.py``
     - ``_pooled``
   * - ``univariate/parametric/parametric.py``
     - ``_offset_upper``, ``_zeros_apart``
   * - univariate/parametric/_exact.py, _pivotal.py, weibayes.py
     - ``_chi2_design``, ``_lawless_rows``, ``_units``, ``weibayes``
   * - ``univariate/parametric/fitters/``
     - ``_truncated_maximum.rows_of``, ``mle._seed_data``, ``one_peak._rows``
   * - ``univariate/parametric/distributions/``
     - ``_closed_form_mle`` of ``exponential``, ``inverse_gaussian`` and ``uniform``; ``uniform._lr_triangle``; ``exact_event_time.fit``; ``_exponential_region.OffsetRegion``; ``_limits.mapped``; ``gompertz._has_limit_at_0``

*Without a law, univariate*

.. list-table::
   :widths: 40 60

   * - ``univariate/nonparametric/``
     - ``nonparametric_fitter.fit``, ``turnbull.turnbull``, ``at_risk._data_bounds``, ``_weighted.WeightedLadder``, ``life_table._counts``
   * - univariate/nonparametric/ (tests)
     - ``logrank._risk_table``, ``logrank._weighted_u_v``, ``logrank_permutation.logrank_scores``, ``maxstat.maxstat_logrank``, ``interval_logrank._pooled_scores``
   * - ``univariate/pseudo.py``
     - ``pseudo_regression``

*Regressions*

.. list-table::
   :widths: 40 60

   * - ``univariate/regression/proportional_hazards/``
     - ``cox_likelihood.CoxRiskSets``, ``_weighted_cox.WeightedCox``, ``cox_firth._BreslowSums``, ``case_cohort._Sample``, ``cox_npmle.parse``, ``../_baseline_exists.odds_exist``, ``interval_cox._validate``, ``time_interaction.fit_time_interaction``, ``tvc.handle_tvc``
   * - ``univariate/regression/proportional_odds/proportional_odds.py``
     - ``_POLikelihood``
   * - ``univariate/regression/additive_hazards/``
     - ``aalen_additive._estimate``, ``additive_hazards.estimating_equations``
   * - ``univariate/regression/cox_aalen/cox_aalen.py``
     - ``_pieces``
   * - ``univariate/regression/frailty/``
     - ``frailty_fitter.grouped_rows``, ``FrailtyFitter._neg_ll_natural``, ``_entry_interval.EntryIntervalRows``, ``cox_frailty._CoxFrailtyEM``, ``cox_mixed_effects._prepare``
   * - ``univariate/regression/distributional/zero_inflated.py``
     - ``_zero_inflated_rows``, ``row_kinds``
   * - ``univariate/regression/accelerated_failure_time/aft_tvc_fit.py``
     - ``_grouped_episodes``
   * - univariate/regression/ (others)
     - ``buckley_james.fit``, ``quantile_regression.fit``, ``rank_aft.fit``
   * - ``univariate/discrete_time_regression.py``
     - ``_person_period``
   * - ``univariate/landmark/_data.py``
     - ``Lives``
   * - ``univariate/joint/joint_ph.py``
     - ``_records``
   * - ``univariate/relative/``
     - ``excess_hazard._Problem``, ``net_survival._estimate_data``
   * - ``univariate/equivalence.py``
     - ``_Data``, ``_Data._index_terms``; in ``_equivalence_proof.py``: ``maximum_exists``
   * - ``univariate/_service_data.py``
     - ``ServiceData``

*Several causes and states*

.. list-table::
   :widths: 40 60

   * - ``univariate/competing_risks/parametric/``
     - ``parametric_competing_risks._fit_arrays``, ``_interval_likelihood.prepare``, ``bayes.fit``
   * - ``univariate/competing_risks/regression/``
     - ``parametric_competing_risks_regression._fit_arrays``, ``_interval_likelihood.JointRegression``, ``fine_gray._fit_cause``, ``fine_gray._entry_risk_sets``, ``bayes.fit``
   * - ``univariate/competing_risks/``
     - ``nonparametric/competing_risks.CompetingRisks.fit``, ``nonparametric/_ic_data.read_rows``, ``aalen_johansen.weighted_aalen_johansen``
   * - ``multistate/_entry.py``
     - ``_checked``

*Several lives*

.. list-table::
   :widths: 40 60

   * - ``multivariate/parametric/``
     - ``data.MultivariateSurpyvalData.dimension``; in ``copula/``: ``copula.Copula._closed_windows``, ``elliptical_nd._rows_loglik``, ``_small_windows._log_factor``, ``_inference.margin_rows``, ``_regression_engine.SeriesAt``, ``_perfect._limits``, ``vine._zarg``, ``_existence.rules_out``, ``_proof_gaussian.Rows``, ``_proof_nd.groups_of``, ``elliptical_nd._proven``, ``copula._perfect_dependence``
   * - ``multivariate/nonparametric/``
     - ``dabrowska.Dabrowska.fit``, ``lin_ying._LinYingGrid``, ``bivariate_turnbull._boxes``

*Repeated failures (rows of another kind: a unit has many)*

.. list-table::
   :widths: 40 60

   * - ``utils/event_history_data.py``
     - ``split_for_nhpp_likelihood``, ``to_xrd``
   * - ``utils/recurrent_utils.py``
     - ``_check_observation_windows``
   * - ``recurrent/``
     - ``parametric/crow_amsaa._closed_form_mle``, ``regression/recurrent_cox._layout``, ``regression/tvc.rows_as_event_times``, ``shared_frailty._Layout``, ``joint_frailty._prepare``, ``renewal/generalized_renewal.VirtualAgeLikelihood``, ``nonparametric/terminal_mcf.read_histories``, ``software/jelinski_moranda._campaign``, ``competing_risks/parametric/cause_specific_nhpp.cause_rows``

*Bayes, losses, trees, degradation*

.. list-table::
   :widths: 40 60

   * - ``bayes/``
     - ``_given_window.terms_given_window``, ``cox.Stratum``, ``frailty.FrailtyTarget``, ``engines/conjugate.solve``
   * - ``torch/``
     - ``loss._log_observed``, ``survival_losses.discrete_time_nll``
   * - ``ml/forest/``
     - ``log_rank_split``, ``turnbull_score_split.log_rank_scores``, ``deviance_split._exp_theta0``, ``deviance_split.split_gain_threshold``, ``node.TerminalNode.model``, ``forest._cause_outcomes``, ``oob.RowTerms``
   * - ``degradation/``
     - ``destructive._neg_ll``, ``_bounds._life_loglik``

The plots, scores and diagnostics (``surpyval.diagnostics``, ``surpyval.metrics`` and the
residuals) read their rows themselves too, and are not in this list.

Where a row that says nothing is used
-------------------------------------

Found by adding units running at 0, with other covariates, to small data (and, where
there is a window, ranges as wide as it and units found failed by its end), and comparing
each result with that without them. Files are under ``surpyval/univariate``, functions
as they are named there. This is a list of places found, and not a proof that there are
no others.

*The result is another one*

.. list-table::
   :header-rows: 1
   :widths: 42 26 32

   * - File
     - Function
     - Why
   * - ``nonparametric/plotting_positions.py``, ``rank_adjust.py``, ``filliben.py``
     - ``plotting_positions``, ``rank_adjust``, ``filliben``
     - (d), called directly, but for ``Mean``, ``Weibull``, ``ECDF_Adj``
   * - ``information_criteria.py``
     - ``ic_sample_size``, for the models that (g) does not name
     - (g)
   * - ``nonparametric/_bands.py``
     - ``band``, ``_band_sample_size``
     - the number of units
   * - ``nonparametric/nonparametric.py``
     - ``smoothed_hf``
     - the default bandwidth starts from the first age, 0
   * - ``nonparametric/interval_logrank.py``
     - ``_pooled_scores``, ``interval_logrank``
     - the variance over all units
   * - ``nonparametric/logrank_permutation.py``
     - ``_blocks``, ``permutation_logrank``
     - (h)
   * - ``nonparametric/maxstat.py``
     - ``maxstat_logrank``
     - (i): the cut points allowed, and their variance
   * - ``pseudo.py``
     - ``_jackknife``, ``pseudo_survival`` and the others
     - (h): the number of units
   * - ``parametric/_bootstrap.py``, ``nonparametric/_bands.py``, ``regression/_bootstrap.py``, ``../_bootstrap.py``, ``../utils/data_ops.py``
     - ``Resample`` and ``resample``
     - (h)
   * - ``regression/_penalised_fit.py``, ``regression/proportional_hazards/cox_penalised.py``
     - ``fit_parametric_penalised``, ``fit_cox_penalised`` and the weighted and stratified ones
     - (i): the spread of the covariates, and the likelihood per unit
   * - ``regression/_fit_skeleton.py``
     - ``center=True``
     - (i): the baseline is at another mean; the coefficients are the same
   * - ``../ml/forest``
     - ``RandomSurvivalForest.fit``, the splits
     - (h), (i)

*The data are refused for a row that says nothing*

.. list-table::
   :header-rows: 1
   :widths: 42 26 32

   * - File
     - Function
     - Row
   * - ``../utils/data_formats.py``
     - ``_check_truncation_bounds``, ``_one_sided_rows``
     - running at its ``tl``; a range from :math:`-\infty` to :math:`\infty`
   * - ``parametric/_fit_inputs.py``
     - ``_check_censoring_for_method``, ``_check_mps_data``
     - moments: running at 0; spacings, least squares: a range or a window of its own
   * - ``parametric/_exact.py``
     - ``_chi2_design``, ``_complete``, ``_lawless_rows``, ``_poisson_design``
     - running at 0, beside complete data
   * - ``parametric/royston_parmar.py``
     - ``RoystonParmar_.fit``
     - running at 0: the log of the age
   * - ``regression/buckley_james/buckley_james.py``, ``regression/rank_aft/rank_aft.py``, ``regression/quantile/quantile_regression.py``
     - ``fit``
     - running at 0: the log of the age
   * - ``nonparametric/nonparametric_fitter.py``, ``nonparametric/plotting_positions.py``
     - ``NonParametricFitter.fit``, ``plotting_positions``
     - a range as wide as its window, found failed by ``tr``: ages and windows that these do not take
   * - ``../utils/data_formats.py``
     - ``_handled_xcnt_to_xrd``
     - the same

*Nothing changed* in the parametric fits by likelihood, with a share, an offset or a
mixture, with their Wald and likelihood-ratio bounds; the fits with ``how="MPP"`` and their
pivotal bounds; the ``Turnbull`` estimate with its bounds, for each estimator and both
algorithms; the Kaplan-Meier, Nelson-Aalen and
Fleming-Harrington estimates with their variances and means; the log-rank, trend and
max-combo tests; ``CoxPH`` with its robust variance and Firth's penalty, ``CoxAalen``,
``AalenAdditive``, ``AdditiveHazards``, ``ProportionalOdds``, the Weibull regressions
of the four kinds, ``DiscreteTimeRegression``, the two frailty models, ``FineGray``,
the Aalen-Johansen estimate, the parametric competing risks and a Bayesian fit.
