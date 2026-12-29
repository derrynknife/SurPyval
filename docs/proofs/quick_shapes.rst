:orphan:

Proofs: Likelihood-ratio Bounds of Two Shape Families
=====================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

What is proven of the likelihood-ratio bounds of an ``ExpoWeibull`` and a
``GeneralizedGamma`` on the chance to be alive at an age, the chance to have
failed, the cumulative hazard and the quantiles, on data without truncation and
with every parameter free. *Larger families* is the page
:doc:`larger_families`, whose notation is used here: :math:`y` is the log of the
age, a row :math:`i` has the weight :math:`n_i > 0`, and a member of the family is
:math:`w = \rho y - a` with a law of :math:`w` that hangs on one shape.

.. contents::
   :local:
   :depth: 1

What a bound is
---------------

:math:`\ell(\theta)` is the log-likelihood of the member :math:`\theta`, and
:math:`h` is a number, the *level*. The *region* :math:`R` is the set of the members
with :math:`\ell(\theta) \ge h`. All that follows holds for any level. (The package
has :math:`h = \ell^* - \chi / 2`, with :math:`\chi` the critical value of the deviance and
:math:`\ell^*` the reference that every likelihood-ratio bound of the fit is measured from:
the log-likelihood of the fit, or that of a limit law where the package found on its way that
this is higher. Where a limit law is higher and that was not taken, the level is lower and
the bound wider than with the highest value over the family and its limits.) The
upper bound on the chance to be alive at the age :math:`t` is the least number that
no member of :math:`R` is above. Where no member has it, some come as near to it as
one likes. That holds where the members of :math:`R` have every value between the estimate's and
that number. Where they leave some of them out, a bound in this package is the end of the range
of values about the estimate, and this page does not give it (Theorem 5 tells the two apart).

Write :math:`S_\theta(t)` for the chance to be alive at :math:`t` and
:math:`F_\theta = 1 - S_\theta`. Both are strictly between 0 and 1 for every member and
every age :math:`t > 0`. The page speaks of :math:`\psi_\theta(t) = \log S_\theta(t)`.
For :math:`\log F_\theta(t)` everything is the same, with "found failed at"
in the place of "still running at".

One more unit
-------------

**Theorem 1.** *Let* :math:`m > 0`, *and let* :math:`C` *be a number that no member's
log-likelihood is above on the rows of the data and one more: a unit of the weight*
:math:`m` *still running at* :math:`t`. *Then every member of* :math:`R` *has*

.. math:: \psi_\theta(t) \le \frac{C - h}{m} .

*Proof.* A unit still running at :math:`t` adds the log of its chance times its
weight. So the log-likelihood on those rows is :math:`\ell(\theta) + m
\psi_\theta(t)`, at most :math:`C`; and :math:`\ell(\theta) \ge h`.
:math:`\blacksquare`

Nothing is asked of the family or of the data. It is the easy half of Lagrange's
duality. What it needs is a number :math:`C`, and that is where the families come in.

**The numbers C.** Theorems 4, 5, 6, 8, 9, 10 and 11 of *Larger families* bound the
log-likelihood of every member on rows of the four kinds (failures at known ages,
units still running, units found failed, intervals). *They hold for weights that are any
numbers above 0*, so for the row with the weight :math:`m`:

- Theorems 4, 5 and 8 and Lemma 7 are sums over the rows of :math:`n_i` times a bound
  that is of the row alone, with :math:`N = \sum n_i`; a concave function times
  :math:`n_i > 0` is concave.
- Lemma 2 is of any concave function. Lemma 3 is of :math:`C(k)` and :math:`\Phi(k)`,
  with :math:`N` as it is.
- Theorem 9 bounds the second derivative by a weighted sum of one bound for each unit
  of weight, and the best :math:`\rho` and :math:`a` of the rows make the weighted sum of
  the means of :math:`f'` 0. The new rows have a best :math:`\rho` and :math:`a` at each
  :math:`\mu`, or need none: no age explains every row of the data, so none explains one row
  more. With a failure at a known age or an interval there is one at every :math:`\mu`. With
  one-sided rows only there is one at every :math:`\mu` if the mean of :math:`y` over the
  units found failed is above that over the units running (Theorem 3 there); if not, the best
  value is :math:`V` at every :math:`\mu`, and its second derivative is 0.
- Theorem 10 has the least weight of a row, :math:`\nu`, and the weight of the failures,
  :math:`E`. With the new row :math:`\nu` is the least of :math:`m` and the others, and the
  :math:`d` there is that of all the rows.
- Theorems 6 and 11 are put together from these.

A new row may be a unit running from after the last failure, or found failed before the
first: no theorem above asks where the rows lie. (*That there is a best answer* on the
new rows is not needed, and not said.)

**Where C is no more than is needed.** Let :math:`\hat\theta` be in :math:`R` with
:math:`\ell(\hat\theta) = h`, and let it be the best member for the new rows. Then
:math:`C = h + m \psi_{\hat\theta}(t)` will do, and the theorem gives
:math:`\psi_{\hat\theta}(t)`: the end itself. Such an :math:`m` need not exist, as the
likelihood is not concave in the shape. That is what the next theorem is for.

**Theorem 2.** (Shapes in parts.) *Let the shapes be covered by finitely many
stretches* :math:`A_j`. *For each let there be an* :math:`m_j \ge 0` *for which no member
with a shape in* :math:`A_j` *has* :math:`\ell + m_j \psi(t) \ge h + m_j T`. *Then no
member of* :math:`R` *has* :math:`\psi(t) \ge T`.

*Proof.* Take a member of :math:`R` with a shape in :math:`A_j`. If :math:`m_j > 0` and
:math:`\psi(t) \ge T`, then :math:`\ell + m_j \psi(t) \ge h + m_j T`. If :math:`m_j =
0` it would have :math:`\ell \ge h`, which no member with such a shape has.
:math:`\blacksquare`

The bounds of Lemma 3 of *Larger families* are for a stretch between two shapes, that of
Theorem 5 for a cell, and that of Theorem 10 for all shapes past one. So the ceiling over
the shapes of :math:`A_j` alone is the greatest of the bounds of the stretches that meet
:math:`A_j`. The shapes that the lines of Lemma 3 go through may lie outside
:math:`A_j`, as the lemma is of every shape for which its :math:`C` holds: those on the same side
of :math:`Q = 0`, and with Theorem 9 those with :math:`\mu \ge 1`.

An end that no member has
-------------------------

As the shape goes to its edge the members tend to a power law that stops at an age,
:math:`F(y) = e^{r (y - c)}` for :math:`y < c` and 1 past it (*Larger families*); for the
GeneralizedGamma with :math:`Q < 0` it is the same on the reversed ages, a Pareto law. If
the best of them is above the level, the region runs to the edge, and the furthest value
of :math:`\psi` can be that of such a law.

**Theorem 3.** *Let* :math:`P` *be a power law with* :math:`\ell(P) \ge h`, *let the best power
law of the same rows be above* :math:`h`, *and let* :math:`\psi_P(t)` *be finite. Then members of*
:math:`R` *have a* :math:`\psi(t)` *as near to* :math:`\psi_P(t)` *as one likes, or beyond it.*

*Proof.* In :math:`(r, r c)` the log-likelihood of the power laws is concave on the convex set
where it is finite: a failure adds :math:`\log r + r y - r c` where :math:`y \le c`, a range the
log of the chance that the log-concave density :math:`e^u`, :math:`u < 0`, gives to it. So a law
on the way from :math:`P` to the best one, however near to :math:`P`, is above :math:`h`; its
rate and end are as near to those of :math:`P` as one likes, and so is its
:math:`\psi(t)`, which is continuous in them where it is finite. Some members tend to that law with their
log-likelihoods tending to its (*Larger families*, the limit laws of the family), and
convergence of laws without a jump at :math:`t` gives :math:`\psi(t)`.
:math:`\blacksquare`

That no member is beyond it is shown by Theorems 1 and 2 as before. The small shapes can be
bounded there by the limit laws themselves: for the rows with the new unit let :math:`P'` be the
best power law and :math:`k_0` the number of Theorem 7 (for the ExpoWeibull Theorem 12), where
its conditions are met. Then every member with :math:`0 < k < k_0` is less likely than
:math:`P'`. If :math:`\ell(P') + m \psi_{P'}(t) < h + m T`, the shapes below :math:`k_0` are
one of the stretches :math:`A_j` of Theorem 2. (The part of Theorem 7 used here does not ask
that :math:`P'` is at least as likely as the other limit laws; that is for its last sentence.) Where
the conditions are not met, the line of Lemma 3 down to :math:`k = 0` is all there is.

Quantiles
---------

**Theorem 4.** *Let* :math:`0 < p < 1`, *and let* :math:`q_\theta` *be the age by which the share*
:math:`p` *has failed. If no member of* :math:`R` *has* :math:`S_\theta(t) \ge 1 - p`, *all
have* :math:`q_\theta < t`. *If none has* :math:`F_\theta(t) \ge p`, *all have*
:math:`q_\theta > t`.

*Proof.* :math:`S_\theta` falls strictly and :math:`S_\theta(q_\theta) = 1 - p`. The second is the same with
:math:`F_\theta`. :math:`\blacksquare`

So an end :math:`\hat t` of the bound on a quantile is shown by Theorem 2 at an age a little past
:math:`\hat t`, with :math:`T = \log(1 - p)` or :math:`\log p`. There is no such way to the
parameters: they are not the chance of an age.

One range of values
-------------------

**Theorem 5.** *Let two members of* :math:`R` *have the same shape. Then every value of*
:math:`S(t)` *between theirs is that of a member of* :math:`R`, *and so is every value of*
:math:`q` *between theirs. In Theorem 3 the same holds of the values between that of the best power
law and that of* :math:`P`.

*Proof.* At one shape :math:`\ell` is concave in :math:`(\rho, a)` (Lemma 1), so :math:`R` has all
members on the line between the two, along which :math:`S(t)` and :math:`q` are continuous. For
the power laws the line is that in the proof of Theorem 3. Every law on it but :math:`P` is above the
level, and so are members near it, with values as near as one likes on either side of it; two of
those with the same shape have its value between theirs. :math:`\blacksquare`

So take some shapes, and at each the stretch from the value of one of its members in :math:`R` to
that of another. If the stretch that has the estimate's value and that which has the end's are
joined by stretches that overlap, no value between the two is left out.
(For an end at a power law the code takes the best member at :math:`k = 10^{-5}` for the best law.)

What the code does
------------------

``_shape_bounds`` has all of it but the numbers :math:`C`, which are those of
``_expo_weibull_maximum.ceiling`` and ``_generalized_gamma_censored.ceiling``, asked with the rows
and one more, and with the shapes of one stretch (``between``).

*The end* is found by Newton's method on its conditions: the slope of
:math:`\ell + m \psi(t)` is 0, and :math:`\ell = h`; for a quantile also :math:`\psi(t) = T`, with
:math:`t` unknown. Slopes in the shape are differences. *Nothing rests on how it was found.* What
is given is :math:`\psi` of a member whose :math:`\ell` is within :math:`10^{-8}` of the level.
Where the furthest is a power law, the end is that of the best one for the rows with a unit of
the weight :math:`m`, and :math:`m` is found by halving, for which :math:`\ell = h`. The law that is
found can be off the level by a :math:`\delta`, at most :math:`10^{-4}`; then
:math:`\psi + \delta / m` is taken, which is the end but for a share of
:math:`\delta^2`: at the best law the slope of :math:`\ell` is :math:`-m` times that of
:math:`\psi`. Where neither is shown to be the furthest, the ends of the members with one shape alone
are found at some fifty shapes, then at more and more of them about the best. Where a law that the
level allows has :math:`F(t) = 1` or :math:`S(t) = 1`, that is the end: no chance is higher.

*That it is the furthest.* With :math:`g` the distance of the end from the estimate, in
:math:`\log S` or :math:`\log F`, or for a quantile in the log of the age, Theorem 2 is asked for
:math:`T = \psi + 10^{-6} g`, first with one stretch and the :math:`m` of the end. If instead a
member is met that is too high, let :math:`k'` be its shape. Among the members with that shape alone
the likelihood is concave, and Newton's method gives their own end and its :math:`m'`; where none
of them is allowed, :math:`m' = 0`. If that end is beyond :math:`T` it is the better one, and
all starts again from it. Else the shapes are cut in two between :math:`k'` and the end's, the
part with :math:`k'` is asked with :math:`m'`, and each part can be cut again. A bound is given
only where every part was shown. For the others, and where 15,000 shapes were not enough,
the bound is that of the searches (``surpyval._likelihood_ratio``). So "proven" is to a
part in a million of the distance from the estimate.

*Is it the model's likelihood?* The family is asked for by its class. A model with an offset, a
limited share, zeros, a hazard ratio, a parameter held fixed or a row seen through a window is
left to the searches. The log-likelihood used here has to be the model's own at the fit, to a
part in :math:`10^9`. The reference is that of the searches.

*What rounding does* is as on the page *Larger families*: each value has a bound on its rounding
that rests on a measured error of the logs of the chances, a share of :math:`4 \cdot 10^{-13}`
(:math:`10^{-13}` for the ExpoWeibull, and :math:`3 \cdot 10^{-10}` for a GeneralizedGamma with
:math:`|Q| > 1000`). They are measured and not proven.

What is not proven
------------------

- *That the values are one range* is shown by Theorem 5 or not at all: where the stretches at some
  seventy shapes leave a gap, the search has the bound.
- *That Newton's method finds the end*, and that finitely many parts are always enough. Where
  they are not, nothing is said.
- *An end at the third kind of limit.* With one-sided rows only, the laws with the same chance of
  failure at every age are limits too. Where their :math:`V` is above the level the region runs
  there, and Theorem 3 does not speak of it.
- *An end at a Frechet law* (an ExpoWeibull with :math:`\mu` without limit). No finite :math:`L`
  in Theorem 10 brings its number down to that law's. The searches have it.
- *The parameters, the density, the hazard and the mean lives.* None is the chance of an age.
- *Late entry and windows.* Theorems 4 and 8 of *Larger families* are false with them.
- Everything about the ``GeneralizedF`` and the ``Beta4``. Theorem 1 holds for them too, but
  there is no number :math:`C` for them in the package.

References
----------

- Boyd, S. and Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Prékopa, A. (1973). On logarithmic concave measures and functions. *Acta Scientiarum
  Mathematicarum* 34, 335-343.
