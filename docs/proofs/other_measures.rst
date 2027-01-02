:orphan:

Proofs for the Measures Other Than the Likelihood
=================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 3, 28, 30, 34, 40, 41, 41a, 42, 43,
44, 45, 46, 47, 48, 37, 38, 39, 35, 36, 36a, 36b, 36c and 36d. In Lean with limits:
Theorem 27 (left out: its second half); Theorem 5 (for ``Weibull``, ``Exponential``,
``Rayleigh``, ``Gamma``, ``LogNormal``); Theorem 6 (for ``Weibull``, left out: the rows
are as they are given to the measure: the package first joins the stays of a life, if
every late entry is at the end of one; the climb of case 3 is in `(alpha, beta)`, that
of the others in the coordinates of the page too; that each slope is computed to within
`ρ` is the premise: it is about rounding); Theorem 7 (for ``Weibull``); Theorem 4 (for
``Weibull``, left out: (3): that the search lands on it is in
`direct_moments_and_spacings_weibull.md`); Lemma C (for ``Weibull``); Theorem 16 (for
``Weibull``, left out: the last remarks, on the GumbelLEV, the Logistic and the Normal.
In case 4 the condition for the Weibull is that some Weibull reaches a number, not one
on the ages; one age above 0. Other plotting positions, and units found failed or in
ranges: there the theorems hold for the points, not from the rows); Theorem 18 (for
``Weibull``, left out: rounding; the smallest extreme value (the Weibull and the Gumbel)
only: not 0.61, 0.17, nor the GumbelLEV's 0.60); Theorem 11 (for ``Weibull``); Theorem
12 (for ``Weibull``); Theorem 13 (for ``Weibull``, left out: rounding); Theorem 14 (for
``Weibull``); Theorem 15 (for ``Weibull``, left out: rounding). Everything else is
worked out here, and Lean has not checked it, also where this page calls it proven.
:doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

This page is about the best answer of a fit by ``how="MPP"``, ``"MOM"``,
``"MPS"`` or ``"MSE"``, and of the regressions that solve estimating equations.
For each it gives the statements of :doc:`/Proofs That a Fit Has a Solution`:
when there is a best answer, how many peaks the measure can have, whether a
climb gets there, and what proves the fit in hand. A step that is not proven is
marked **Not proven**, in its place. The last section lists them. Theorems 25
to 48, 34a, 36a to 36d, 41a and Lemma D were written after the others, and stand where they belong.

"The likelihood page" is :doc:`/Proofs That a Fit Has a Solution`. Its Lemmas 1
and 2 and its Theorems 1 to 6 are used by those names. As there, :math:`\Phi` is
the distribution function of a family's standard law, :math:`\varphi` its
density and :math:`h = \log \varphi`, strictly concave; and :math:`y` is the age
or its log. *The seven families* are the Weibull, LogNormal, LogLogistic,
Normal, Logistic, Gumbel and GumbelLEV.

One fact is used again and again.

**Lemma A.** *Let* :math:`w_i > 0`, *and let* :math:`(X_i, Y_i)` *be points of
which none has a larger* :math:`X` *and a smaller* :math:`Y` *than another. If
some two points differ in both, then*
:math:`\sum w_i (X_i - \bar X)(Y_i - \bar Y) > 0`, *with the weighted means.*

*Proof.* With :math:`w = \sum w_i` the sum is :math:`\frac{1}{2 w} \sum_i \sum_j
w_i w_j (X_i - X_j)(Y_i - Y_j)`, as multiplying out shows. No term is below 0,
and one is above. :math:`\blacksquare`

If :math:`Y` never falls as :math:`X` rises, and neither is constant, the first
and the last point differ in both.


Probability plots (``MPP``)
---------------------------

The plotted points are :math:`(X_i, Y_i)`: the age, or its log, and the plotting
position on the family's scale, :math:`i = 1, \dots, n`. The positions rise
strictly from one age of failure to the next.

Without an offset
~~~~~~~~~~~~~~~~~

The line :math:`Y = s X + c` is fitted by
:math:`S(s, c) = \sum_i (Y_i - s X_i - c)^2`. (With ``rr="x"`` change the names
of :math:`X` and :math:`Y`.)

**Theorem 1.** *Let there be failures at two different ages.* :math:`S` *has one
lowest point, no other point with a slope of zero, and there* :math:`s > 0`, *so
that the line is a member of the family. This holds too if the ages of units
still running are plotted with the position of the failure before them*
(``on_d_is_0=True``; *one still running before the first failure has a chance of
failure of 0, which is at minus infinity on the scale of a family with two
numbers, and is not plotted*). *For any* :math:`(s, c)` *with residuals*
:math:`e_i = Y_i - s X_i - c`

.. math::

    S(s, c) - \min S = n \bar e^{\,2}
    + \frac{\left\{ \sum_i (X_i - \bar X) \, e_i \right\}^2}
    {\sum_i (X_i - \bar X)^2} .

*With failures at one age no single member is best. For the Exponential and the
Rayleigh, whose line goes through the origin,* :math:`Y = s X`, *failures at one
age above 0 are enough for all of this, with*
:math:`S(s) - \min S = (\sum X_i e_i)^2 / \sum X_i^2`.

*Proof.* *Two ages.* Changing :math:`(s, c)` changes :math:`e` by a mix of the
vectors :math:`(1, \dots, 1)` and :math:`(X_i - \bar X)_i`. These are at right
angles, and neither is 0 with two different ages. The least of :math:`|e|^2`
over such changes is reached once, by taking away the parts of :math:`e` along
the two. The squares of those parts are the right side. The best :math:`s` is
:math:`\sum (X_i - \bar X)(Y_i - \bar Y) / \sum (X_i - \bar X)^2`, above 0 by
Lemma A.

*One age.* If only the failures are plotted, the second vector is 0, and every
line through one point of the plot is as good. If units still running are
plotted beside them all positions are the same: the best line has :math:`s = 0`,
which is no member, or with ``rr="x"`` every line through the mean point is as
good. The fit is refused.

*Through the origin.* :math:`S` is a parabola in :math:`s`, with one lowest
point at :math:`s = \sum X_i Y_i / \sum X_i^2`. The positions of these families
are minus the log of a chance of survival, or its root. That of a failure is
above 0, and that of a unit still running is 0 (before the first failure) or
above. The :math:`X_i` are above 0. So :math:`\sum X_i Y_i > 0` and
:math:`s > 0`. The difference is completing the square. :math:`\blacksquare`

*An offset of the Exponential and the Rayleigh.* The line is that of Theorem 1
against the age, and the offset is where it crosses 0, :math:`\gamma = -c / s`.
If that is not below :math:`E`, the earliest age by which some unit is known to
have failed, there is no best offset. For the lines with :math:`s E + c > 0` are
a half plane without its edge, the only point with a slope of zero is outside,
and so the best point of the closed half plane is on the edge.

There is nothing to climb: the line is a formula. The equation is also the
ceiling for the fit in hand, exact but for rounding.

With an offset
~~~~~~~~~~~~~~

For a Weibull, LogNormal or LogLogistic :math:`X_i = \log(x_i - \gamma)`. The
fit takes the offset :math:`\gamma` at which the correlation :math:`r(\gamma)`
of :math:`X` and :math:`Y` is highest, and then the line of Theorem 1. The
offset has to be below :math:`E`, the earlier of :math:`x_1`, the first plotted age, and the
first age by which some unit is known to have failed. So :math:`E = x_1` or is less.

Let :math:`m` be any number above :math:`E`, :math:`d_i = x_i - m` and
:math:`s = 1 / (m - \gamma)`. Then
:math:`(\log(x_i - \gamma) - \log(m - \gamma)) / s` is

.. math::

    y_s(d_i) = \frac{\log(1 + s d_i)}{s} = \int_0^{d_i} \frac{dv}{1 + s v} ,
    \qquad y_0(d) = d .

A correlation does not see a shift or a stretch. So :math:`r(\gamma)` is that of
:math:`u(s) = (y_s(d_i))_i` and :math:`Y`, and it is continuous in :math:`s`
from 0 to :math:`1 / (m - E)`. At :math:`s = 0`, where :math:`\gamma = -\infty`,
it is :math:`r_0`, the correlation of :math:`Y` with the ages themselves.

**Theorem 2.** *Let there be plotted failures at three different ages or more.*

1. *If* :math:`E = x_1` *there is a best offset if and only if some offset has*
   :math:`r(\gamma) \ge r_0`.
2. *If* :math:`E < x_1` *there is one if and only if some offset has*
   :math:`r(\gamma) \ge \max(r_0, r(E))`.
3. *Enough for 1: the least-squares parabola* :math:`Y \approx A + B x + C x^2`
   *through the plot against the ages themselves has* :math:`C < 0`. *The plot
   bends down.*

*In each case the best line has a slope above 0.*

*Proof.* The offsets are the :math:`s` in :math:`(0, 1/(m - E))`, and :math:`r`
is continuous there. So its least upper bound is reached, or is the limit at one
of the two ends. At :math:`s = 0` the limit is :math:`r_0`. If :math:`E < x_1`
the limit at the other end is :math:`r(E)`. That proves 2. (If the bound is a
limit's, and some offset is as good, that offset is best.)

*The other end for* :math:`E = x_1`. Put
:math:`\varepsilon = 1 / |\log(x_1 - \gamma)|`, which goes to 0. Let :math:`I_i`
be 1 at the first age and 0 at the later ones, whose set is :math:`B`. Then
:math:`\varepsilon X = -I + \varepsilon w`, where :math:`w` is 0 at the first
age and :math:`\log(x_i - x_1)` in :math:`B`, but for an error of the order of
:math:`e^{-1/\varepsilon}`. Let :math:`v` be :math:`Y` about its mean and
:math:`u_0` be :math:`-I` about its mean. The slope of the cosine of the angle
of :math:`u_0 + \varepsilon w` and :math:`v` at :math:`\varepsilon = 0` is
:math:`\langle w', v \rangle / (|u_0| \, |v|)`, with :math:`w'` what is left of
:math:`w` when its parts along the constant vector and along :math:`I` are taken
away. These two span the vectors that are constant at the first age and constant
on :math:`B`. So :math:`w'` is 0 at the first age and :math:`w` less its mean
over :math:`B` on :math:`B`, and

.. math::

    \langle w', v \rangle = \sum_{i \in B} \left( \log(x_i - x_1) - \text{mean}
    \right) \left( Y_i - \bar Y_B \right) > 0

by Lemma A, as :math:`B` has two different ages. So :math:`r` rises as the
offset leaves the first failure, and its least upper bound is not the limit
there. That leaves :math:`s = 0`, which proves 1.

*3.* The slope of :math:`y_s(d)` in :math:`s` at 0 is :math:`-d^2 / 2`. As
above, the slope of :math:`r` at 0 has the sign of
:math:`-\langle (d^2)', v \rangle`, with :math:`(d^2)'` what is left of
:math:`d^2` when its parts along the constant vector and :math:`d` are taken
away, not 0 with three ages. The coefficient of the parabola is
:math:`C = \langle (d^2)', v \rangle / |(d^2)'|^2`, the same as against
:math:`x`. If it is below 0, :math:`r` rises from :math:`r_0`, and some offset
is above it.

*The slope.* :math:`r_0 > 0` by Lemma A, so the best :math:`r` is above 0.
:math:`\blacksquare`

With two different ages :math:`X` takes two values, whatever the offset, and
another offset only shifts and stretches it. So the correlation is the same for
all, and all are equally good.

**How many peaks.** *More than one, but with three ages one at most (Theorem
30); the most is not known (Theorem 31).* Failures at 0.4,
0.5, 9.5, 209.4, 351.4 and 837.2 on a LogLogistic plot, with the positions
:math:`(i - 0.3)/(n + 0.4)`, give a correlation with three peaks: 0.93343 at an
offset of -67.1, 0.94243 at -0.436 and 0.94699 at 0.392, with 0.93322 and
0.94204 at the lowest points between them. **Convergence** is therefore false: a
climb can stop at a lower peak.

**Theorem 3.** (The fit in hand.) *Take a piece* :math:`[s_0, s_1]` *of the*
:math:`s`, *of length* :math:`T`, *with* :math:`s_1` *before the end if* :math:`E = x_1`.
*Let* :math:`A` *be* :math:`u(s_0)` *and*
:math:`B` *be* :math:`u(s_1) - u(s_0)`, *each about its mean. Let* :math:`R`
*have the elements* :math:`\frac{T}{4} | y'_{s_1}(d_i) - y'_{s_0}(d_i) |`, *as
they are: no mean is taken from* :math:`R`, *and* :math:`|R|` *is its plain
length. Let* :math:`\theta` *be the least angle between* :math:`Y`, *about its
mean, and* :math:`A + k B`, :math:`0 \le k \le 1`, *and* :math:`\ell` *the least
length of* :math:`A + k B`. *If* :math:`|R| < \ell`, *then on the whole piece*

.. math::

    r \le \cos \max \left( 0, \; \theta - \arcsin \frac{|R|}{\ell} \right) .

*Proof.* :math:`1 / (1 + s v)` is convex in :math:`s` for each :math:`v`. So
:math:`y_s(d)` is convex in :math:`s` for :math:`d > 0`, and concave for
:math:`d < 0`, where the integral runs backwards. A convex function :math:`g` on
:math:`[0, T]` is above its tangents at both ends, so its chord is above it by
at most

.. math::

    \left( 1 - \frac{t}{T} \right) \left( -g'(0) \, t \right) + \frac{t}{T} \,
    g'(T) (T - t) = \frac{t (T - t)}{T} \left( g'(T) - g'(0) \right) \le
    \frac{T}{4} \left( g'(T) - g'(0) \right) .

So :math:`u(s)` is within :math:`R`, element by element, of :math:`A + k B` with
:math:`k = (s - s_0)/T`, and taking its mean away does not lengthen that
difference, so it is at most :math:`|R|` long. (About its mean :math:`R` would
be shorter, and would not do.) A vector of length :math:`\ell` or more that is
moved by at most :math:`|R|` turns by at most :math:`\arcsin(|R| / \ell)`.
Angles add up. :math:`\blacksquare`

(Lean has this for the ceilings by the code's formulas, and what follows on this page: the
last piece, the pieces together and that there is none. Outside it are the program that
cuts the pieces, and rounding.)

The angle :math:`\theta` has a formula. With :math:`p, b` the products of
:math:`A, B` with :math:`Y / |Y|`, and :math:`q, \rho, t` those of :math:`A`
with :math:`A`, :math:`A` with :math:`B` and :math:`B` with :math:`B`, the slope
of the cosine in :math:`k` has the sign of
:math:`(b q - p \rho) + k (b \rho - p t)`, which is 0 at one :math:`k` only. The
highest cosine is there or at an end.

*The last piece, up to* :math:`E = x_1`. Every :math:`y_s(d)` falls as :math:`s`
rises, since its slope is :math:`-\int_0^d v / (1 + s v)^2 dv`. So here the
element of the first age is that at :math:`s_0` less some :math:`k \ge 0`, and
every other one moves by at most :math:`|u(s_1) - u(s_0)|`. The same argument
holds with :math:`B` the direction :math:`-I`, all :math:`k \ge 0`, and
:math:`R` those moves, again as they are.

*What the code does.* The pieces cover all :math:`s` from 0 to the end. A piece
whose ceiling is above the best offset met by more than :math:`5 \cdot 10^{-8}`
is halved. When none is left, no offset has a correlation higher than the best
one met by more than that, and the fit's is within :math:`1.5 \cdot 10^{-7}`. If
the best one met is also above both ends, Theorem 2 gives existence.

*That there is none.* The slope of :math:`r` in :math:`s` has the sign of
:math:`N(s) = \langle u', v \rangle |u|^2 - \langle u, v \rangle \langle u, u'
\rangle`, with :math:`|v| = 1`. On a first piece :math:`[0, s_1]` each element
of :math:`u` and of :math:`u'` goes one way, so :math:`u` moves by at most
:math:`d_1 = |u(s_1) - u(0)|` and :math:`u'` by at most
:math:`d_2 = |u'(s_1) - u'(0)|`, both plain lengths, with no mean taken away.
With :math:`U = |u(0)| + d_1` and :math:`V = |u'(0)| + d_2` the first product
changes by at most :math:`d_2 U^2 + 2 d_1 U V`, and so does the second. If
:math:`N(0) + 2 d_2 U^2 + 4 d_1 U V < 0`, :math:`r` falls all over the piece and
is below :math:`r_0` there. With every other piece's ceiling below :math:`r_0`,
no offset is best.

*Best* is the highest correlation. With *y on x* the line at that offset has the least sum
of squares of all lines and offsets too, as it is :math:`(1 - r^2)` times that of :math:`Y`
about its mean. With *x on y* it need not have: that sum is of the
size of the spread of :math:`X`, and tends to 0 as the offset falls below the ages.

**Not proven:** how far rounding can move these ceilings. They are worked out
from sums of numbers with some 15 correct digits, so that it is of the order of
:math:`10^{-15}`. The code says that there is none only where they are below
:math:`r_0` by more than :math:`10^{-11}`. The correlation of the fit itself is less exact
where the offset is far below the ages: in trials it was off by up to :math:`10^{-11}`, which is
little beside :math:`5 \cdot 10^{-8}`.

The line and the truth
~~~~~~~~~~~~~~~~~~~~~~

So far the plot was given. Here the ages come from a member of the family:
:math:`y = u + b Z`, with :math:`Z` of the standard law :math:`\Phi`,
:math:`b > 0`, and :math:`\Phi` one of the seven families' or the Exponential's or
the Rayleigh's. :math:`Q` is the inverse of :math:`\Phi`, and a position :math:`p`
is plotted at :math:`q = Q(p)`. The fitted line :math:`Y = s X + c` is the member
with :math:`\hat b = 1 / s` and :math:`\hat u = -c / s`. With *y on x* (``rr="y"``)
:math:`\sum (Y_i - s X_i - c)^2` is least, and with *x on y* (``rr="x"``)
:math:`\sum (X_i - \hat u - \hat b Y_i)^2`.

**Theorem 27.** (The pivot.) *Let the positions and the choice of the points depend on
the order of the rows and on which of them failed, and on nothing else. Then*
:math:`(\hat u, \hat b)` *of the ages* :math:`u + b z_i` *is*
:math:`(u + b \, U^*, \; b B^*)`, *with* :math:`(U^*, B^*)` *that of the* :math:`z_i`,
*for either direction of the line. If moreover the rows of a sample from*
:math:`(u, b)` *have the law of* :math:`u + b` *times those of a sample from*
:math:`(0, 1)`, *with the same failures, then the laws of*

.. math::

    \frac{\hat b}{b} = B^* , \qquad \frac{\hat u - u}{\hat b} = \frac{U^*}{B^*} ,
    \qquad \frac{\hat u - (u + b z)}{\hat b} = \frac{U^* - z}{B^*}

*are free of* :math:`u` *and* :math:`b`, *for every number* :math:`z`. *That is so*

1. *for a complete sample;*
2. *for one that ends at its* :math:`r`-*th failure* (*type II*), :math:`r` *set beforehand;*
3. *where after each failure a number of units set beforehand, chosen at random among those
   left, is taken away* (*progressive type II*).

*An interval read from the* :math:`j`-*th smallest of* :math:`m` *simulated values of one of these, drawn by the same
plan and fitted in the same way, then has a chance of exactly* :math:`j / (m + 1)` *to be missed on that side, whatever*
:math:`m`, *with two plotted ages or more.*

*Proof.* The ages :math:`u + b z_i` are in the order of the :math:`z_i`, so the points and the
:math:`q_i` are the same. For x on y :math:`\hat b = \sum (q_i - \bar q) X_i / \sum (q_i - \bar q)^2`, and for y on x
:math:`\hat b = \sum (X_i - \bar X)^2 / \sum (q_i - \bar q) X_i`. Either is multiplied by :math:`b` when :math:`X` is
moved by :math:`u` and stretched by :math:`b`. In both :math:`\hat u = \bar X - \hat b \, \bar q`, which becomes
:math:`u + b U^*`. The three ratios follow, and with the second hypothesis the :math:`z_i` have a law without
:math:`u` and :math:`b`.

*The plans.* 1 and 2 choose the rows by their ranks, and a change from :math:`Z` to :math:`u + b Z` keeps ranks. So
does 3: who is taken away is a matter of ranks and of a draw made without looking at the ages.

*The interval.* The value of the data and the :math:`m` simulated ones are independent and have one law. If that law
has no single value of a chance above 0, each of the :math:`m + 1` is equally likely to be the :math:`j`-th smallest of all,
and the value of the data is below the :math:`j`-th smallest simulated one with the chance :math:`j / (m + 1)`. The law has
none: each ratio is an analytic function of the plotted :math:`z_1 < z_2 < \dots`, which have a density. Where such a
function has one value on a set of a size above 0 it is constant, and it is not. :math:`B^*` doubles with the :math:`z_i`.
Add a number :math:`a` to all of them: :math:`(U^* - z) / B^*` changes by :math:`a / B^*`. :math:`\blacksquare`

For the Exponential and the Rayleigh, through the origin, the same holds with :math:`b` in the place of both:
:math:`\hat b` is :math:`\sum X_i^2 / \sum q_i X_i` or :math:`\sum q_i X_i / \sum q_i^2`, and :math:`\hat b / b` has a law
free of :math:`b`.

*From the pivot to the bounds.* The second ratio gives an interval for :math:`u`, the first for :math:`b`, and the third
for the age :math:`u + b z` by which a share :math:`\Phi(z)` has failed. For the chance of failure by an age :math:`y`
let :math:`v = (\hat u - y) / \hat b`. As :math:`B^* > 0`, :math:`U^* - v B^* \le z` says the same as
:math:`(U^* - z) / B^* \le v`. With :math:`z = (y - u) / b`, the true one, :math:`v` is the third ratio of the data. So
the simulated :math:`U^* - v B^*` that are at most :math:`z` are as many as the simulated third ratios that are at most
that of the data, and the bounds are as exact as the others.

**Where it does not hold.**

- *An end at an age set beforehand* (*type I*). The end :math:`L` is at :math:`(L - u) / b` on the scale of
  :math:`Z`, which depends on the truth. The law of :math:`\hat b / b` does too. Take two units of a Weibull, both failed by
  :math:`L`. The line goes through both points, and :math:`\hat b / b = |Z_1 - Z_2| / (q_2 - q_1)`. For a large :math:`L` the mean of
  :math:`|Z_1 - Z_2|` is that of the size of a logistic number, :math:`2 \log 2 = 1.39`. For a small one, given that both
  failed, :math:`(L - u) / b - Z` tends to the exponential law with the mean 1, and the mean of :math:`|Z_1 - Z_2|` to 1.
- *Units still running at ages of their own*, by the same reason, unless their law is moved and stretched with the truth.
- *Units found failed, intervals and windows,* whose ends are ages set by something else.
- *Ages rounded to a grid*: ties come the more often the smaller :math:`b` is beside the step.
- *An offset*: :math:`\log(x - \gamma)` is no change of place and scale of :math:`\log x`.

*What the package does.* ``method="pivotal"`` refuses units found failed, intervals, windows and an offset. It does not
refuse units running at their own ages, where the guide calls the bounds approximate, or ties, which it says are simulated as untied. Nor does it
refuse an end at an age, of which the guide says nothing. Two things matter in its simulation:

- *Units taken away between failures.* It draws a full sample and takes its order statistics at the ranks that the failures
  have among all rows. In plan 3 the units taken away do not fail before the next failure: from one failure to the next the
  cumulative hazard grows by an exponential number of the mean 1 divided by the units still on test, whatever went before.
  A full sample's grows by one such number for each rank between, with one unit fewer each time. These differ as soon as a
  unit is taken away before the last failure. Drawn by the units on test, the interval is exact for plan 3, and the same as now
  for 1 and 2.
- *Units still running that are plotted* (``on_d_is_0=True``). With plan 2 they are plotted at the age of the last failure.
  So they have to be in the simulation. SurPyval 0.36 plotted them there at the ages at which they would have failed, and its interval was not exact.

**Theorem 28.** (The two directions.) *For one plot let* :math:`r` *be the correlation of* :math:`X` *and* :math:`Y`.
*The slope of the line by y on x is* :math:`r^2` *times that by x on y. Both go through the mean point. So the shape of a
Weibull or a LogLogistic by* ``rr="y"`` *is never larger than that by* ``rr="x"``, *and the spread* :math:`\hat b` *never smaller; they are the
same exactly if the points are on a line. Through the origin the same is true, with* :math:`r^2 = (\sum X Y)^2 / (\sum X^2
\sum Y^2)`.

*Proof.* With the sums of products about the means the first slope is :math:`S_{XY} / S_{XX}` and the second
:math:`S_{YY} / S_{XY}`, as the line is :math:`X = (S_{XY} / S_{YY}) \, Y + \dots`, and :math:`S_{XY} > 0`. Their ratio is
:math:`S_{XY}^2 / (S_{XX} S_{YY})`. :math:`\blacksquare`

**Lemma D.** (The positions.) *Let* :math:`R` *failures at different ages be plotted among* :math:`n` *units, some of
them perhaps still running at ages between. Let* :math:`Y_j` *be the number of units on test just before the* :math:`j`-*th
failure, itself included, and* :math:`p_j` *its position. There is a* :math:`0 < \kappa \le 1` *that depends on the rule alone, such that*

.. math:: \kappa \, \frac{j}{n} \le p_j \le 1 - \kappa \, \frac{R - j + 1}{R} ,

*for Nelson-Aalen,* :math:`p_j = 1 - e^{-H_j}`, :math:`H_j = \sum_{i \le j} 1 / Y_i`; *for Fleming-Harrington, which is the same without ties; for
Kaplan-Meier, but for a last failure plotted at 1, which is left out; and for* :math:`p_j = (\rho_j - A) / (n + B)` *with* :math:`A < 1`,
:math:`A + B > 0`, *and* :math:`\rho_j` *the mean order number* (*Blom, Benard, Hazen and their like*).

*Proof.* :math:`Y_i \le n`, and :math:`Y_i \ge R - i + 1`, as the later failures are still on test.

*Nelson-Aalen.* :math:`H_j \ge j / n`, so :math:`p_j \ge 1 - e^{-j/n} \ge (1 - e^{-1}) j / n`. And :math:`H_j \le
\sum_{i \le j} 1 / (R - i + 1) \le 1 + \log (R / (R - j + 1))`, so :math:`1 - p_j \ge e^{-1} (R - j + 1) / R`.

*Kaplan-Meier.* :math:`1 - p_j = \prod_{i \le j} (1 - 1 / Y_i) \le e^{-H_j}`, so the first bound is as before. For
:math:`j < R` the product is at least :math:`\prod (1 - 1/(R - i + 1)) = (R - j) / R \ge \frac12 (R - j + 1) / R`. For :math:`j = R` it is 0
with :math:`Y_R = 1`, and that point is left out, and else at least :math:`\frac12` of the one before, or :math:`\frac12` if there is none.

*Mean order numbers.* :math:`\rho_j` goes up from :math:`\rho_{j-1}` by :math:`(n + 1 - \rho_{j-1}) / (Y_j + 1)`, with :math:`\rho_0 = 0`. So
:math:`n + 1 - \rho_j = (n + 1) \prod_{i \le j} Y_i / (Y_i + 1)`. The step is at least 1, since :math:`n + 1 - \rho_{j-1} \ge Y_j + 1`: that
is true at the start, and :math:`n + 1 - \rho_j \ge (Y_j + 1) Y_j / (Y_j + 1) = Y_j \ge Y_{j+1} + 1`. So :math:`\rho_j \ge j`, and
:math:`\rho_j - A \ge (1 - \max(A, 0)) \, j`. On the other side :math:`\log(1 + 1/Y_i) \le 1 / Y_i`, so :math:`(n + 1 - \rho_j) / (n + 1) \ge e^{-H_j} \ge e^{-1} (R - j + 1) / R`, and
:math:`n + 1 - \rho_j \ge Y_j \ge 1`, so :math:`1 - p_j = (n + 1 - \rho_j + A + B - 1) / (n + B) \ge \min(1, A + B) (n + 1 - \rho_j) / (n + B)`. As
:math:`n / (n + B)` and :math:`(n + 1) / (n + B)` are above a positive number for all :math:`n \ge 1`, both bounds hold.
:math:`\blacksquare`

**Theorem 29.** (The line goes to the truth.) *Let the ages of* :math:`n` *independent units come from* :math:`(u, b)`, *and let the positions be those of
Lemma D. As* :math:`n \to \infty` :math:`\hat u \to u`, :math:`\hat b \to b`, *for both directions, and the correlation of the plot goes to 1, all
with probability 1,*

1. *for complete samples;*
2. *for samples that end at the* :math:`r_n`-*th failure, if* :math:`r_n / n` *stays above some number above 0;*
3. *for samples that end at an age* :math:`L`, *the same for all* :math:`n`, *with* :math:`\Phi((L - u) / b) > 0`;
4. *where each unit has an age* :math:`C` *at which it is taken off if it still runs, independent of its age of failure* :math:`T`, *all*
   :math:`(T, C)` *independent and of one law, with* :math:`P(T \le C) > 0`.

*Proof.* By Theorem 27's first half the change :math:`y = u + b z` moves the line with the data. So let :math:`u = 0`, :math:`b = 1`: the plotted points are
:math:`(z_j, Q(p_j))`, :math:`j \le R`. We show

.. math:: \frac1n \sum_{j \le R} \left( z_j - Q(p_j) \right)^2 \to 0 . \qquad (*)

*This is enough.* In all four cases :math:`\frac1n \sum_j g(z_j)`, for :math:`g = 1, z, z^2`, has a limit :math:`\int g \, d\mu`: :math:`\mu` is the law
of the :math:`Z` that are seen to fail, of a mass :math:`\pi > 0` and with a density, so with a variance above 0. By :math:`(*)` and the
Cauchy-Schwarz inequality the sums with one or two :math:`z_j` replaced by :math:`Q(p_j)` have the same limits. So :math:`S_{XX} / n`, :math:`S_{XY} / n`
and :math:`S_{YY} / n` go to one number above 0 and the two means to one number. Then :math:`s \to 1`, :math:`c \to 0` and :math:`r \to 1`. (In case 2 this is true for each
part of the sequence on which :math:`r_n / n` goes to some :math:`\pi`, and every part has such a part. So it is true for the whole.)

*Cases 1 to 3 as case 4.* 1 is :math:`C = \infty`, 3 is :math:`C = L`. For 2 the points are the first :math:`r_n` of a complete
sample, with the same :math:`p_j`: up to the last failure the numbers on test are those of the complete one. (A mean order number depends on the units on test and :math:`n` alone.)
So the sum in :math:`(*)` is part of that of case 1, and the limits are over the :math:`Z` up to :math:`Q(\pi)`.

*The proof of* :math:`(*)` *in case 4.* :math:`Q(p_j)` is between :math:`Q(\kappa j / n)` and :math:`Q(1 - \kappa (R - j + 1) / R)` by Lemma D. Let :math:`0 < \delta < \frac14`.

*The two tails,* :math:`j \le \delta R` and :math:`j > (1 - \delta) R`. On the first, :math:`Q(p_j)^2 \le Q(\kappa j / n)^2 + Q(1 - \kappa (1 - \delta))^2`, and the sum over :math:`j`, divided by :math:`n`,
is at most :math:`2 \int_0^{\delta} Q(\kappa t)^2 dt + \delta \, Q(1 - \kappa (1 - \delta))^2 + o(1)`; here a single term :math:`Q(\kappa / n)^2 / n` goes to 0, and where :math:`\kappa j / n` is small enough
:math:`Q^2` falls, so each other term is less than the integral over the step before it. The second tail is the same with the other bound and
:math:`t = (R - j + 1) / R`, as :math:`p_j \ge \kappa (1 - \delta) \pi / 2` there for large :math:`n`. As :math:`\int_0^1 Q^2 < \infty`, both go to 0 with :math:`\delta`: a logistic, a normal and an extreme value have a second moment. The :math:`z_j` of
the tails are at most :math:`2 \delta n + 2` of :math:`n` independent numbers. For any :math:`M` their squares add up to at most :math:`(2 \delta n + 2) M^2 + \sum_{|Z_i| > M} Z_i^2`, which divided by
:math:`n` goes to :math:`2 \delta M^2 + E[Z^2; |Z| > M]`. Choose :math:`M` first, then :math:`\delta`: that is as small as we please.

*The middle.* Let :math:`N(z)` be the number of failures up to :math:`z` and :math:`Y(z)` that on test at :math:`z`. By the theorem of Glivenko and Cantelli
:math:`N / n \to F_1` and :math:`Y / n \to \bar G`, both uniformly, with :math:`F_1(z) = P(T \le z, T \le C)`, continuous, and :math:`\bar G(z) = P(T \ge z, C \ge z)`. The middle failures are, for large :math:`n`, on a stretch :math:`[a_1, a_2]` with :math:`F_1(a_1) > 0` and
:math:`F_1(a_2) < F_1(\infty)`. So :math:`\bar G(a_2) > 0`, and :math:`\Phi` is between two numbers inside :math:`(0, 1)` on it. For :math:`z \le a_2`

.. math::

    H(z) = \int_{-\infty}^{z} \frac{dN}{Y} \to \int_{-\infty}^z \frac{dF_1}{\bar G} = \int_{-\infty}^z \frac{P(C \ge t) \, d\Phi(t)}{(1 - \Phi(t)) \, P(C \ge t)} = - \log (1 - \Phi(z)) ,

uniformly: :math:`n / Y` goes to :math:`1 / \bar G` uniformly there, and :math:`\int (1 / \bar G) \, d(N / n - F_1)` is at most :math:`2 / \bar G(a_2)` times the largest :math:`|N / n - F_1|`, by parts, as
:math:`1 / \bar G` rises. So Nelson-Aalen's :math:`p_j` goes to :math:`\Phi(z_j)`, uniformly over the middle. For the others :math:`- \log(1 - 1/Y_i)` and :math:`\log(1 + 1/Y_i)` are within :math:`1 / Y_i^2` of
:math:`1 / Y_i` for :math:`Y_i \ge 2`, and :math:`\sum 1 / Y_i^2` over the ages up to :math:`a_2` is of the order of :math:`1 / n`; and :math:`A, B` add another :math:`1 / n`. :math:`Q` is uniformly continuous between two numbers inside
:math:`(0, 1)`, so :math:`Q(p_j) - z_j \to 0` uniformly, and the middle part of :math:`(*)` goes to 0 for each :math:`\delta`. :math:`\blacksquare`

For the Exponential and the Rayleigh the proof is the same, with sums that are not about the means.

*If the family is wrong.* For complete samples of a continuous law :math:`G` with a second moment on the scale of :math:`X` the same proof gives the line of the points :math:`(G^{-1}(t), Q(t))`, :math:`t` spread evenly over
:math:`(0, 1)`. By x on y that is the member with the least :math:`\int_0^1 (G^{-1} - \hat u - \hat b \, Q)^2 dt`: the nearest one to :math:`G` by the distance between quantiles.

The theorem is about plots of the failures alone. With ``on_d_is_0=True`` the units still running are points too, and it does not speak of those.

**Not proven:** the theorem for late entry, where the failures that are left need not be on test at an earlier failure and Lemma D's second bound fails; and with
censoring for the positions with :math:`A + B = 0` or :math:`A = 1`, and the exact median ranks.

How many peaks over the offset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Theorem 30.** (Three ages.) *Let the plotted ages be* :math:`x_1 < x_2 < x_3`, *each perhaps of several points, and* :math:`\bar q_1 < \bar q_2 < \bar q_3` *the means of*
:math:`Y` *at them. Then* :math:`r(\gamma)` *has one peak at most, at the* :math:`\gamma` *with*

.. math:: \rho(\gamma) := \frac{\log (x_3 - \gamma) - \log (x_2 - \gamma)}{\log (x_2 - \gamma) - \log (x_1 - \gamma)} = \frac{\bar q_3 - \bar q_2}{\bar q_2 - \bar q_1} =: \rho^* ,

*where the line goes through all three mean points. There is such a* :math:`\gamma < E` *exactly if* :math:`\rho(E) < \rho^* < (x_3 - x_2) / (x_2 - x_1)`, *with*
:math:`\rho(x_1) = 0`. *Otherwise there is no best offset.*

*Proof.* :math:`\rho` is :math:`\int_{x_2}^{x_3} w \, dv / \int_{x_1}^{x_2} w \, dv` with :math:`w = 1 / (v - \gamma)`. As :math:`\partial w / \partial \gamma = w^2`, the slope of its log in :math:`\gamma` is the mean of :math:`w` over the
later stretch, under the weight :math:`w`, less that over the earlier one. :math:`w` falls in :math:`v`, so it is below 0. :math:`\rho` falls strictly, from the ratio of the lengths at
:math:`\gamma = -\infty` to 0 at :math:`x_1`.

The vectors that depend on the age alone, about their mean, are a plane. In :math:`\langle X, Y \rangle` only the part of :math:`Y` in it counts, :math:`V`, with the values :math:`\bar q_i` less the mean. So :math:`r` is :math:`|V| / |Y|` times the cosine of the angle from
:math:`X` to :math:`V`. But for a shift and a stretch, :math:`X` has the values :math:`(0, 1, 1 + \rho)`. Its direction is that of :math:`e_1 + \rho e_2`, where :math:`e_1`, :math:`e_2` are :math:`(0, 1, 1)` and :math:`(0, 0, 1)` about their means, two directions less than half a turn apart. It turns one way as :math:`\rho` changes, and stays between them. :math:`V` is between them
too, at :math:`\rho^*`. So the angle to :math:`V` falls until :math:`\rho = \rho^*` and rises after it, and stays below half a turn, where the cosine falls. :math:`\blacksquare`

**Theorem 31.** (A most for each number of ages.) *For plots of* :math:`k \ge 3` *different ages the number of peaks of* :math:`r(\gamma)` *is below a number that depends on* :math:`k` *alone: not on the ages, the positions or the family.*

*Proof.* Let :math:`L_i = \log(x_i - \gamma)` for the ages. The slope of :math:`r` in :math:`\gamma` has the sign of

.. math:: g(\gamma) = \langle X', Y \rangle \, |X|^2 - \langle X, Y \rangle \, \langle X, X' \rangle ,

all about the means, with :math:`X = (L_i)` and :math:`X' = (-1 / (x_i - \gamma))`. That is a sum of products of at most two of the :math:`L_i`, each with a rational function of :math:`\gamma` before it, whose degree is bounded in terms of :math:`k` and whose poles are at the
:math:`x_i`. (Points at one age are one term, with their number and the mean of :math:`Y` as numbers.) On :math:`\gamma < x_1` :math:`g` is analytic, and not 0 everywhere, as :math:`r` rises next to :math:`x_1` (the proof of Theorem 2). A peak is a zero of :math:`g`.

*Claim.* A sum :math:`g = \sum_m R_m m`, over products :math:`m` of at most :math:`d` of the :math:`L_i`, with rational :math:`R_m` of degree at most :math:`D`, that is not 0 everywhere, has on any open interval below :math:`x_1` without a pole of the :math:`R_m` at most a number of zeros that
depends on :math:`k, d, D` and nothing else. By induction on the number of products of the highest degree in the sum, and on that degree. If only :math:`m = 1` is left, :math:`g` is rational and has at most :math:`D` zeros. If not, let :math:`m_0` be a
product of the highest degree with :math:`R_{m_0} \ne 0`. It has at most :math:`D` zeros, which cut the interval into at most :math:`D + 1`. On each of these :math:`h = g / R_{m_0}` has the zeros of :math:`g`. In its slope

.. math:: h' = \sum_m \left[ \left( \frac{R_m}{R_{m_0}} \right)' m + \frac{R_m}{R_{m_0}} \, m' \right]

:math:`m_0` itself does not appear, and :math:`m'` is a sum of products of one factor fewer times :math:`-1 / (x_i - \gamma)`. So :math:`h'` has one product of the highest degree fewer, no new one of that degree, and rational functions of a degree bounded in terms of :math:`D` and :math:`k`, without
poles on the piece. If :math:`h'` is 0 everywhere, :math:`h` is a constant other than 0 and has no zero. If not, :math:`h` has at most one zero more than :math:`h'` (Rolle), and the claim holds for :math:`h'`. With the at most :math:`D` cuts themselves the claim follows for :math:`g`. There are finitely many
products, so the induction ends. :math:`\blacksquare`

The number that this proof gives is enormous, and has not been worked out. **Not known:** the most for any :math:`k \ge 4`, and whether the Weibull's positions, which are those of an extreme value, allow fewer than the others. The example above has three peaks on six ages for a LogLogistic.


Moments (``MOM``)
-----------------

The sample has no censored units. :math:`m`, :math:`v` and :math:`g` are its
mean, variance and skewness, with :math:`v > 0`. The equations ask for a member
with the same moments, as many as there are free parameters.

Without an offset
~~~~~~~~~~~~~~~~~

**Theorem 4.** *If the ages are not all the same, the equations of the mean and
the variance have exactly one solution for*

1. *the Normal, Logistic, Gumbel, GumbelLEV and Uniform;*
2. *the Gamma and InverseGaussian on ages above 0, the LogNormal (whose
   equations are of the log of the age), and the Beta on ages inside (0, 1);*
3. *the Weibull and the LogLogistic on ages above 0.*

*For the BirnbaumSaunders, on ages above 0 that are not all the same, they have
one if* :math:`v < 5 m^2`, *and none otherwise. With six units or fewer it is
always so. For the Exponential and the Rayleigh the equation of the mean has
exactly one solution on any ages above 0, also if they are all the same.*

*Proof.* *1.* The mean is :math:`\mu + \sigma e` and the variance
:math:`\sigma^2 V`, with fixed :math:`e` and :math:`V > 0`. The second gives
:math:`\sigma`, the first then :math:`\mu`. (A Uniform's are
:math:`m \mp \sqrt{3 v}`.)

*2.* The Gamma has :math:`\alpha = m^2 / v`, the InverseGaussian
:math:`\lambda = m^3 / v`. A Beta with the mean :math:`m` has the variance
:math:`m (1 - m) / (a + b + 1)`, so that :math:`a + b = m (1 - m) / v - 1`. This
is above 0, as :math:`v + m^2`, the mean of the :math:`x_i^2`, is below the mean
of the :math:`x_i`. The LogNormal's equations are those of a Normal.

*3.* *Weibull.* With :math:`u = 1 / \beta`,

.. math::

    1 + \frac{v}{m^2} = \frac{\Gamma(1 + 2 u)}{\Gamma(1 + u)^2} .

The slope of its log is :math:`2 \{ \psi(1 + 2u) - \psi(1 + u) \} > 0`, as
:math:`\psi` rises. It is 1 at :math:`u = 0`. It is also :math:`1 / \{ (2u + 1)
\int_0^1 (t (1 - t))^u dt \} \ge 4^u / (2 u + 1)`, which has no limit. So each
value above 1 is taken once. The mean then gives the scale.

*LogLogistic.* :math:`E X^k = \alpha^k \, k w / \sin(k w)` with
:math:`w = \pi / \beta`, for :math:`k w < \pi`. So
:math:`1 + v / m^2 = \tan(w) / w` for :math:`w` in :math:`(0, \pi / 2)`. Its
slope has the sign of :math:`w - \sin w \cos w > 0`, and it goes from 1 to
infinity.

*BirnbaumSaunders.* With :math:`a = \alpha^2` the mean is
:math:`\beta (1 + a / 2)` and the variance :math:`\beta^2 a (1 + 5 a / 4)`. The
slope of :math:`v / m^2 = a (1 + 5a/4) / (1 + a/2)^2` has the sign of :math:`(1
+ 5a/2)(1 + a/2) - a (1 + 5a/4) = 1 + 2a > 0`. It goes from 0 to
:math:`(5/4) / (1/4) = 5` and does not reach it. For :math:`n` ages above 0
:math:`\sum x_i^2 < (\sum x_i)^2`, so that :math:`v + m^2 < n m^2`: with
:math:`n \le 6`, :math:`v < 5 m^2`.

*One parameter.* The mean is :math:`1 / \lambda` (Exponential) or
:math:`\sigma \sqrt{\pi / 2}` (Rayleigh), which takes each value above 0 once.
:math:`\blacksquare`

The solution of a Uniform need not reach over all the ages. The equations do not
ask for it.

With an offset
~~~~~~~~~~~~~~

**Lemma B (van Zwet).** *Let* :math:`X` *have a density above 0 on an interval
and none outside it, and a finite third moment, and let* :math:`k` *be
increasing and convex on the interval and not a straight line, with*
:math:`k(X)` *of finite third moment. Then* :math:`k(X)` *is more skewed than*
:math:`X`.

*Proof.* Shifting and stretching change nothing, so let :math:`X` and
:math:`k(X)` both have mean 0 and variance 1. The function
:math:`\delta(x) = k(x) - x` is convex, not 0 throughout, with
:math:`E \delta(X) = 0`, so it changes sign. Suppose it did so only once, at
:math:`c`. As :math:`k(x) + x` increases,
:math:`\delta(x) \{ k(x) + x - k(c) - c \}` would have one sign, and

.. math::

    0 = E \left[ k(X)^2 - X^2 \right] = E \left[ \delta(X) \{ k(X) + X \} \right]
    = E \left[ \delta(X) \{ k(X) + X - k(c) - c \} \right] \ne 0 .

So it changes sign twice, at some :math:`c_1 < c_2`, and is above 0 outside them
and below 0 between, as it is convex. Let :math:`F` and :math:`H` be the
distribution functions of :math:`X` and :math:`k(X)`. As :math:`H(k(y)) = F(y)`
and :math:`k(c_i) = c_i`, :math:`F - H` is at least 0 outside :math:`[c_1, c_2]`
and at most 0 between. Integrating by parts, equal means and variances say that
:math:`\int (F - H) dx = \int x (F - H) dx = 0`, so

.. math::

    E \left[ k(X)^3 \right] - E \left[ X^3 \right] = 3 \int x^2 (F - H) \, dx
    = 3 \int (x - c_1)(x - c_2)(F - H) \, dx > 0 . \qquad \blacksquare

**Theorem 5.** *Let the ages not all be the same, and let* :math:`g_0` *be 0 for
the LogNormal, LogLogistic and Gamma, and the skewness of the Gumbel of smallest
values,* :math:`-12 \sqrt 6 \, \zeta(3) / \pi^3 \approx -1.1395`, *for the Weibull.
The equations of the mean, the variance and the skewness have exactly one
solution with an offset if* :math:`g > g_0`, *and none otherwise. For the
Exponential and the Rayleigh those of the mean and the variance always have
exactly one: it starts at* :math:`m - \sqrt v` *and at*
:math:`m - \sqrt{v \pi / (4 - \pi)}`.

*So there is a member with the sample's moments that starts before the first
failure if and only if there is a solution and its offset, a function of*
:math:`m`, :math:`v` *and* :math:`g`, *is below the first age.*

*Proof.* The offset moves the mean alone, and the scale does not change the
skewness. So the skewness has to give the shape, the variance then the scale and
the mean the offset.

*The skewness rises strictly.* The laws of scale 1 are :math:`W^u` with
:math:`W` a unit Exponential and :math:`u = 1/\beta` (Weibull),
:math:`e^{\sigma N}` with :math:`N` a unit Normal, and :math:`e^{u L}` with
:math:`L` a unit Logistic and :math:`u = 1 / \beta < 1/3`, which the third
moment needs. That of a larger :math:`u` is a power above 1 of that of a smaller
one: increasing, convex and not a line. Lemma B applies. A Gamma's skewness is
:math:`2 / \sqrt \alpha`.

*It starts from* :math:`g_0`. Let :math:`T` be the law for :math:`u = 1`. As
:math:`u \to 0`, :math:`(T^u - 1) / u \to \log T`, and it is at most
:math:`|\log T| (1 + T^u)` in size, whose third moment stays bounded. So the
skewness tends to that of :math:`\log T`: a Gumbel of smallest values, a Normal
or a Logistic, the last two symmetrical.

*It has no upper limit.* A LogNormal's is
:math:`(e^{\sigma^2} + 2) \sqrt{e^{\sigma^2} - 1}`. A LogLogistic's third moment
grows without limit as :math:`u \to 1/3`, and its first two do not. For the
Weibull write :math:`M_k = \Gamma(1 + k u)`.
:math:`M_1^2 / M_2 \le (2 u + 1) / 4^u \to 0`, as in Theorem 4. By Stirling's
formula :math:`M_3 / M_2^{3/2}` grows like :math:`(3/2)^{3u} u^{-1/4}`. The
skewness is :math:`(M_3 - 3 M_1 M_2 + 2 M_1^3) / (M_2 - M_1^2)^{3/2}`, and grows
with it.

It is continuous in :math:`u`, so each value above :math:`g_0` is taken once,
and no other. The Exponential's mean and standard deviation above its offset are
equal; a Rayleigh's are in the ratio :math:`\sqrt{\pi / (4 - \pi)}`.
:math:`\blacksquare`

Failures at 2, 4 and 4 have :math:`m - \sqrt v = 2.391`: the only Exponential
with their mean and variance starts after the first of them. Failures at 1 and 3
have :math:`m - \sqrt v = 1`, the first failure itself. That Exponential does
give them both a density. Whether the offset is below, at or above the first age
cannot be told there after rounding, and the code says "not known".

**How many peaks.** The equations have one solution at most. What the search
lowers is the sum of the squared differences of the moments. **Not proven:**
that this has no other low point, so that a search gets to the solution
(**convergence**).

**The fit in hand.** The mismatch of the moments is worked out at the fit, and
the fit is called proven where a solution exists and the sum of the squared
differences is at most :math:`10^{-6}`, in standard deviations and their powers.
**Not proven:** how far the parameters can then be from those of the solution.

Units seen through windows
~~~~~~~~~~~~~~~~~~~~~~~~~~

With late entry (``tl``) or truncation on the right (``tr``) unit :math:`i` is in the data only because it
failed in its window :math:`(a_i, b_i]`, with :math:`0 \le a_i < x_i \le b_i \le \infty`. Its age has the mean of the
law *given the window*. So the equations of the moments are

.. math::

    \sum_i x_i^k = \sum_i E[X^k | a_i < X \le b_i] , \qquad k = 1, 2 .

Without windows these are the ones above. Let :math:`m` be the mean of the ages and :math:`m_2` that of their
squares. The Weibull has the cumulative hazard :math:`H(x) = c x^\beta`, with :math:`c = \alpha^{-\beta}`. :math:`E_i` and
:math:`\operatorname{Cov}_i` are taken given the window of unit :math:`i`, and :math:`M_k` is the mean over the
units of :math:`E_i X^k`.

The *power law* with the exponent :math:`k`, any real number, has the density :math:`\propto x^{k - 1}` in each
window. In a window from 0 it has all of its mass at 0 if :math:`k \le 0`. In one without an end that starts after 0 it needs
:math:`k < 0`, and has a mean if :math:`k < -1` and a mean square if :math:`k < -2`; else they are infinite. In a window
:math:`(0, \infty)` only exponents :math:`k < -1 / e` are counted: with a higher one the means of the Weibulls that tend to it go to infinity, and with
:math:`-1 / e` itself they need not go to 0.

**Theorem 37.** (One answer at most.) *For a Weibull and each* :math:`\beta` *there is at most one* :math:`c` *with*
:math:`M_1 = m`. *There is one for no* :math:`\beta` *if every unit failed at the end of its window, and else for all those above some
number (0 if some window has no end). Let the windows have an order in which their starts and their ends both rise (or stay). Then on these*
:math:`\beta` :math:`M_2`, *with this* :math:`c`, *strictly falls as* :math:`\beta` *rises. So at most one Weibull solves the equations.*

(One window for all the units is such a case. So are late entries alone, ends alone, and a stretch of the calendar in which units
of different ages were watched.)

*Proof.* *The scale.* The slope of :math:`E_i T(X)` in :math:`c` is :math:`-\operatorname{Cov}_i(T, q)` with
:math:`q = x^\beta`. So :math:`M_1` strictly falls in :math:`c`. As :math:`c \to \infty` the laws gather at the starts
of their windows, and :math:`M_1` goes to the mean of the :math:`a_i`, which is below :math:`m`. As
:math:`c \to 0` it goes to infinity if some window has no end. If not it goes to the mean of the power
law with :math:`k = \beta`, which strictly rises in :math:`k`, to the mean of the :math:`b_i`. So there is a :math:`c` for all
:math:`\beta`, or for those at which that mean is above :math:`m`.

*The slope.* The slope of :math:`E_i T(X)` in :math:`\beta` is :math:`\operatorname{Cov}_i(T, s)` with
:math:`s = (1 - c x^\beta) \log x`. Hence, with :math:`M_1` held, the slope of :math:`M_2` in :math:`\beta`
has the sign of

.. math::

    D = \sum_i \operatorname{Cov}_i(X, q) \sum_i \operatorname{Cov}_i(X^2, s)
    - \sum_i \operatorname{Cov}_i(X^2, q) \sum_i \operatorname{Cov}_i(X, s) .

As a function of :math:`q`, :math:`s = (1 - c q) \log(q) / \beta` has the slope
:math:`r = (1 / q - c - c \log q) / \beta`, which strictly falls.

*One window.* By Andréief's identity the :math:`2 \times 2` determinant of the covariances of
:math:`(X, X^2)` with :math:`(q, s)` is a sixth of the mean, over three independent ages, of the product of
the determinants of :math:`(1, x, x^2)` and of :math:`(1, q, s)` at the three. For three ages in order the first is above 0, and the second
below 0 as :math:`s` is a strictly concave function of :math:`q`. Both change sign together. So it is below 0.

*Several windows.* By Hoeffding's formula, for functions :math:`g` and :math:`h` of the age,

.. math::

    \operatorname{Cov}_i(g, h) = \iint K_i(u, v) \, dg(u) \, dh(v) , \qquad
    K_i(u, v) = F_i(\min(u, v)) \{ 1 - F_i(\max(u, v)) \} .

Let :math:`P_i = \operatorname{Cov}_i(X, q) > 0`, and divide :math:`K_i(u, v) \, du \, dq(v)` by it to get a law of two
ages :math:`(u, v)`. Under it let :math:`\kappa_i` be the mean of :math:`2 u`, :math:`\sigma_i` that of :math:`r(v)`
and :math:`\varepsilon_i` the covariance of the two. Then the other three covariances are :math:`P_i \kappa_i`
:math:`(X^2, q)`, :math:`P_i \sigma_i` :math:`(X, s)` and :math:`P_i (\kappa_i \sigma_i + \varepsilon_i)` :math:`(X^2, s)`.
The determinant of one window is :math:`P_i^2 \varepsilon_i`, so :math:`\varepsilon_i < 0`. And multiplied out

.. math::

    D = \sum_i P_i \sum_i P_i \varepsilon_i + \sum_{i < j} P_i P_j (\kappa_j - \kappa_i)(\sigma_j - \sigma_i) .

It is left to show that :math:`\kappa_i \le \kappa_j` and :math:`\sigma_i \ge \sigma_j` if window :math:`j` starts and ends no
earlier than window :math:`i`. The density of :math:`u` is :math:`\propto \operatorname{Cov}_i(1[X > u], q) =
\int_u^{b} (q - \bar q) \, dF_i`, with :math:`\bar q = E_i q`. Move the start from :math:`a` to :math:`a' > a`, before the end, and with it
:math:`\bar q` to :math:`\bar q' > \bar q`. The new density over the old is 0 before :math:`a'`, and after it proportional to

.. math::

    1 - \frac{\bar q' - \bar q}{E[q | u < X \le b] - \bar q} ,

which rises in :math:`u`. So is it with the end moved from :math:`b` to :math:`b'`, by the same integral from the other side,
:math:`\int_a^u (\bar q - q) \, dF_i`: the new over the old is proportional to
:math:`1 + (\bar q' - \bar q) / (\bar q - E[q | a < X \le u])`, which rises up to :math:`b`, and the old density is 0
after it. A density that rises relative to another has the higher mean of every rising function: :math:`\kappa` rises with
either end. (If the new window starts at the end of the old one or after it all of its ages are later.) The law of :math:`v` has the density
:math:`\propto \operatorname{Cov}_i(X, 1[X > v])` with respect to :math:`q(v)`. So with :math:`x` in the place of
:math:`q` it moves to later ages too, and the mean of the falling :math:`r` falls. :math:`\blacksquare`

**Theorem 38.** (When there is one.) *For a Weibull let some unit have failed neither at the last age nor at the end of its
window. Then* :math:`M_1 = m` *with just one power law or with none, and there is none if and only if some windows are*
:math:`(0, \infty)`, *the others all have an end, and the mean of the others' parts at* :math:`k = -1 / e`, *over all the units, is no more than*
:math:`m`. *Let* :math:`W` *be the* :math:`M_2` *of that power law, and infinite if there is none, or if some window is*
:math:`(0, \infty)` *and its exponent* :math:`k \ge -2 / e`.

1. *If* :math:`m_2 < W` *some Weibull solves the equations. So it is if some Weibull with* :math:`M_1 = m` *has an*
   :math:`M_2 \ge m_2`.
2. *If* :math:`m_2 \ge W` *and the windows have the order of Theorem 37, none does.*

*If each unit failed at the last age or at the end of its window, none does.*

*With one late entry* :math:`a` *for all units* :math:`W` *is infinite if* :math:`m \ge 2 a` *and else* :math:`a^2 m / (2 a - m)`.
*With one end* :math:`b` *it is* :math:`b^2 m / (2 b - m)`.

*Proof.* Let :math:`V(\beta)` be :math:`M_2` with the :math:`c` of Theorem 37. It is continuous.

*Large* :math:`\beta`. Let :math:`\alpha \to \alpha^*` in :math:`[0, \infty]` on a part of a sequence with :math:`\beta \to \infty`.
Given its window the age goes in probability to :math:`\alpha^*` if that is inside, to the end if it is at or after it, and to the start if it is at or before
it. This is :math:`t_i = \min(\max(\alpha^*, a_i), b_i)`. Without an end the hazard rises if :math:`\beta \ge 1`, and then the time beyond :math:`a_i` has a third moment
of at most 6 times the cube of its mean, which is bounded as :math:`M_1` is held. So the mean squares go along, :math:`V \to` the mean of the
:math:`t_i^2`, and the mean of the :math:`t_i` is :math:`m`. Of all numbers in the ranges :math:`[a_i, b_i]` with the mean :math:`m` these have the
least mean square, and no others have it. So :math:`m_2` is above it, unless :math:`x_i = t_i` for each :math:`i`. As :math:`x_i > a_i`, that
is :math:`x_i = \min(\alpha^*, b_i)`: each age is the last one or the end of its window. In that case every Weibull with :math:`M_1 = m`
has an :math:`M_2` above the mean of the :math:`(E_i X)^2`, and so above :math:`m_2`.

*The other end, if all windows have one.* The mean of the power laws rises in :math:`k` from that of the starts to that of the ends, so just one
has the mean :math:`m`. If its :math:`k` is above 0 the shapes of Theorem 37 are those above :math:`k`, and as :math:`\beta \to k`
is :math:`c \to 0`, and the laws tend to the power law. If :math:`k \le 0` all shapes have a :math:`c`. On the scale of :math:`y = \log x` the
density is :math:`\propto \exp(\beta y - c e^{\beta y})`, with the slope :math:`\beta (1 - c e^{\beta y})` of its log. On a part of a sequence with :math:`\beta \to 0` let
:math:`\beta (1 - c)` go to :math:`k'` in :math:`[-\infty, 0]`. Then the slope goes to :math:`k'` at each :math:`y`, and the law to the power law with
:math:`k'`. (In a window from 0 the density falls or is all but level on any stretch before a given age, in the end, so the share of the mass after that
age goes to 0.) Its mean is :math:`m`, so :math:`k' = k`. In both cases :math:`V \to W`, as the ages are bounded.

*If some window has no end* each shape has a :math:`c`. Let :math:`\beta \to 0` and :math:`\beta c \to \lambda` in :math:`[0, \infty]`. In a window
:math:`(a, \infty)` with :math:`a > 0` the chance to outlive :math:`x` is :math:`\exp \{-c (x^\beta - a^\beta)\} \to (x / a)^{-\lambda}`, and at most
:math:`(x / a)^{-\beta c a^\beta}`. So the law tends to the power law with :math:`k = -\lambda`, with its mean if :math:`\lambda > 1`, with its mean
square if :math:`\lambda > 2`, and else these go to infinity, by Fatou's lemma. In a window :math:`(0, \infty)` the mean is :math:`c^{-1/\beta} \Gamma(1 + 1 / \beta)`. By Stirling's
formula its log is, but for what goes to 0,

.. math::

    - \frac 1 \beta \left\{ 1 + \log(\beta c) \right\} + \frac 12 \log \frac{2 \pi}{\beta} ,

and that of the mean square :math:`-\frac 2 \beta \{ 1 + \log(\beta c / 2) \} + \frac 12 \log(4 \pi / \beta)`. So the mean goes to 0 if :math:`\lambda > 1 / e` and to infinity if it is below, and the mean
square goes to 0 if :math:`\lambda > 2 / e` and to infinity if it is below.

- *Some window* :math:`(a, \infty)`, :math:`a > 0`. :math:`M_1` is held, so :math:`\lambda > 1`, and it is finite, as :math:`\infty` would give the mean of the starts, which is below :math:`m`. The mean of the power laws rises from that of the starts to infinity on
  :math:`k < -1`. So just one has the mean :math:`m`, :math:`\lambda = -k`, and :math:`V \to W`.
- *If not*, the windows without an end are :math:`(0, \infty)`, and :math:`\lambda \ge 1 / e`, and it is finite as before. If the power law with :math:`k = -1 / e` has a mean above
  :math:`m`, just one with a lower :math:`k` has the mean :math:`m`, :math:`\lambda = -k`, and :math:`V \to W` if :math:`\lambda \ne 2 / e`. At :math:`2 / e` the
  other windows hold :math:`\beta c` within a multiple of :math:`\beta` of its limit, as their means change with the slope and the bend of the log density, so the term with
  :math:`\log(4 \pi / \beta)` decides, and :math:`V \to \infty`. If that mean is at most :math:`m`, :math:`\lambda = 1 / e`, as with a larger one
  :math:`M_1` would tend to less than :math:`m`. Then :math:`V \to \infty`.

*1.* :math:`V` is above :math:`m_2` near the lower end, or at least it at the shape of that Weibull, and below it for large :math:`\beta`, and continuous. *2.* By Theorem 37
:math:`V` falls strictly from :math:`W`, and is below it. *The two cases.* The power law :math:`k = -\lambda` on :math:`(a, \infty)` has the mean
:math:`a \lambda / (\lambda - 1)` and the mean square :math:`a^2 \lambda / (\lambda - 2)`, and that on :math:`(0, b]` has :math:`b k / (k + 1)` and
:math:`b^2 k / (k + 2)`. :math:`\blacksquare`

*If one window lies inside another* :math:`V` can rise for a while, and there can be two answers. One unit watched from age 0 to 89.15 and ten from
0.0122 to 8.303, with the mean 1 and the mean square 6, are an example: the shapes 0.051 and 0.316 both solve the equations. It was seen only at shapes below 0.5. The fit
looks for others there, takes the one with the highest likelihood and names the rest. That it finds them all is **not proven**.

**Theorem 39.** (One parameter.) *For an Exponential, a Rayleigh, or a Weibull with its shape held at* :math:`\beta`, *the equation of the mean has just one solution if some window has no end, or if the
power law with* :math:`k = \beta` *has a mean above* :math:`m`. *Else it has none.*

*Proof.* This is the first part of the proof of Theorem 37. :math:`\blacksquare`

*The Exponential, the Normal and the LogNormal* (whose moments are those of the logs) need no theorem of their own. The log-likelihood of ages in windows has for them, in their natural parameters, the slopes
:math:`\sum_i (T(x_i) - E_i T)`, with :math:`T` the age, or the age and its square, or the same of its log. So the equations of the moments are those of the highest likelihood, and the
two fits are one. (Lean has this for the Exponential alone. For the Normal and the LogNormal the package calls it argued.)

*The fit in hand.* For a Weibull the answer is found by halving and Newton's steps on :math:`V`, and its moments, worked out as integrals over the hazard or the chance of failure by nodes that crowd at both ends, are compared with those of
the ages. **Not proven:** a bound on the error of these integrals and on their rounding. Where the two sides of a condition of Theorem 38 or 39 are equal but for their last digits (1e-9 of them, and 1e-14), and where every unit failed
at the end of its window but for those, it is said neither that there is a fit nor that there is none: one that is found is given, and called not known, and else it is said that none was found. The Exponential, the Rayleigh and a Weibull with its shape held are worked out in the same way, by Theorem 39, and the Normal and the LogNormal by the highest likelihood. For the other families the equations are solved by a search, and that there is a solution where none was found is left open.


Spacings (``MPS``)
------------------

Let the exact failures be at the ages :math:`x_1 < \dots < x_k`, :math:`n_j` of
them at :math:`x_j`. The measure is the sum of

- :math:`\log F(x_1)`, :math:`\log \{ F(x_{j+1}) - F(x_j) \}` for :math:`j < k`,
  and :math:`\log \{ 1 - F(x_k) \}`;
- :math:`(n_j - 1) \log f(x_j)`;
- :math:`\log \{ 1 - F \}` for each unit still running, :math:`\log F` for
  each found failed, and :math:`\log \{ F(q) - F(p) \}` for each known to have
  failed between the ages :math:`p < q`, a *range*. (One from the start of the
  support is a unit found failed at :math:`q`, and one without an end a unit
  still running at :math:`p`.)

Units seen in windows are in Theorem 6 of
:doc:`/proofs/direct_moments_and_spacings`.

**Theorem 6.** *This is the log-likelihood of made-up rows: one unit found
failed at* :math:`x_1`, *one that failed between each two neighbours, one still
running at* :math:`x_k`, :math:`n_j - 1` *exact failures at* :math:`x_j`, *and
the censored units as they are. With no exact failure it is that of the censored
units alone.*

*Proof.* Term by term. :math:`\blacksquare`

So whatever is proven of the likelihood of every data set holds of the spacings.
Without an offset, a unit still running at the start of the support, at 0 for a
life, adds a factor of 1 whatever the law. It is left out of the rows here and
wherever there is no offset. (With one below 0 it does tell something.)

Without an offset
~~~~~~~~~~~~~~~~~

**Theorem 7.** *For the seven families, with some exact failure:*

1. *With failures at two different ages there is exactly one best answer.*
2. *With all the failures at one age* :math:`x`, *and two or more of them or
   some range, there is one if some unit was found failed before* :math:`x`,
   *was still running after it, or failed in a range that ends before*
   :math:`x` *or starts after it. Otherwise there is none: a range that only
   touches* :math:`x`, *as one from* :math:`x` *on, does not count.*
3. *With one failure, at* :math:`x`, *and no range, let* :math:`\bar u` *be the mean*
   :math:`y` *of the failure and the units found failed, and* :math:`\bar v`
   *that of the failure and the units still running. There is exactly one best
   answer if some unit was found failed before* :math:`x` *or still running
   after it, and also* :math:`\bar u > \bar v`. *There is a whole line of them
   if every unit is at* :math:`x`. *Otherwise there is none.*

*Proof.* *1.* The made-up rows have a range with two finite ends. A time that
explains every row is at most :math:`x_1`, for the unit found failed there, and
at least :math:`x_k`, for the one still running. There is none, and Theorem 2 of
the likelihood page applies. *2.* The rows have an exact failure at :math:`x`,
or a range with two finite ends, so that Theorem 2 applies again. One made-up
row was found failed at :math:`x` and one was still running there, so
:math:`x` is the only time that could explain them all. It does unless there is
a unit of the kinds named, whose row it does not explain.
*3.* Every row is found failed or still running, with one of each at :math:`x`.
A time that explains them can only be :math:`x`, and Theorem 3 of the likelihood
page applies: if :math:`x` does not explain every row the condition is on the
means. If it does, no point is the highest, unless every end is :math:`x`: the
measure then depends on :math:`F(x)` alone, and is highest wherever that is the
share of the rows that were found failed. :math:`\blacksquare`

**One peak and convergence.** By Theorem 1 of the likelihood page the measure is
strictly concave unless every row ends at one age. So there is one peak at most,
and a climb reaches it from any start in cases 1 and 2, and in case 3 from any
start better than every flat law (Theorem 4 there). **The fit in hand** is
proven by Theorems 5 and 6 there, on the made-up rows.

**Theorem 8.** *For the Exponential and the Rayleigh there is a best answer if
and only if some unit is known to have failed (exactly or by some age) and some
unit to have lasted past an age above 0, as one exact failure at an age above 0
shows of both. There is then exactly one, the only peak. (A unit known to have
failed by age 0 is refused.)*

*Proof.* Let :math:`y` be the age, or half its square, and :math:`\lambda > 0`
with :math:`1 - F = e^{-\lambda y}`. Among the made-up rows of Theorem 6 a unit
found failed adds :math:`\log(1 - e^{-\lambda y})`, one still running
:math:`-\lambda y`, a range from :math:`p` to :math:`q`
:math:`-\lambda p + \log(1 - e^{-\lambda (q - p)})`, and an exact failure
:math:`\log \lambda - \lambda y` and a constant. All are concave in
:math:`\lambda`. An exact failure gives a row found failed and one still
running, both at its age.

*If both are there.* The row found failed is strictly concave, and goes to
:math:`-\infty` as :math:`\lambda \to 0`, while no other term grows. As
:math:`\lambda \to \infty` the row still running past :math:`y > 0` adds
:math:`-\lambda y`, and nothing else grows faster than :math:`\log \lambda`. So
there is a highest point, and only one.

*If not,* there is no exact failure. If no unit is known to have failed, the
measure is :math:`-\lambda` times a sum of ages: it rises as
:math:`\lambda \to 0`, or is 0 throughout. If none is known to have lasted past
an age above 0, every row that says anything is one found failed, and rises with
:math:`\lambda`. :math:`\blacksquare`

**Theorem 9.** *For a Uniform on* :math:`N` *failures alone, with the range*
:math:`r > 0`, *there is exactly one best answer: it reaches*
:math:`r / (N - 1)` *beyond the first and the last age.*

*Proof.* With :math:`p` and :math:`q` the room before the first and after the
last, the measure is a constant and
:math:`\log p + \log q - (N + 1) \log(r + p + q)`: each of the spacings and tied
densities has the width once in its denominator, and there are :math:`N + 1` of
them. For a given :math:`t = p + q`, :math:`p q` is highest where :math:`p = q`.
The slope in :math:`t` of :math:`2 \log(t / 2) - (N + 1) \log(r + t)` is
:math:`2 / t - (N + 1) / (r + t)`, above 0 below :math:`t = 2 r / (N - 1)` and
below 0 above it. :math:`\blacksquare`

That formula also gives the exact distance of any fit from the best, where no
window was given. With all the failures at one age there is no best Uniform if
:math:`N > 1`, as the measure is :math:`(1 - N) \log t` along :math:`p = q`, and
a whole line of them if :math:`N = 1`.

**Theorem 25.** (A window.) *Let the ages of an Exponential or a Rayleigh be
seen only between* :math:`t_l` *and* :math:`t_r`. *Let* :math:`y` *be the age,
or half its square, and* :math:`y_l < y_r \le \infty` *its values at the two
ends, and let there be some exact failure before* :math:`t_r`. *The measure has
one peak at most. If* :math:`y_r = \infty` *there is exactly one best answer. If not, there
is exactly one if the mean, over the made-up rows, of the middle of the range
of* :math:`y` *that each row allows is below* :math:`(y_l + y_r) / 2`, *and none
otherwise.*

*Proof.* With :math:`W = y_r - y_l` and :math:`k(w) = \log(1 - e^{-\lambda w})`,
a range from :math:`p` to :math:`q` inside the window adds
:math:`-\lambda (p - y_l) + k(q - p) - k(W)`, and an exact failure
:math:`\log \lambda - \lambda (y - y_l) - k(W)`. The second derivative of
:math:`k(w)` in :math:`\lambda` is

.. math::

    - \frac{1}{\lambda^2} \, m(\lambda w) , \qquad m(x) = \left( \frac{x / 2}{\sinh(x / 2)} \right)^2 ,

and :math:`m` falls from 1 to 0. So that of a range is :math:`-\{ m(\lambda (q -
p)) - m(\lambda W) \} / \lambda^2 < 0` for :math:`q < \infty`, as
:math:`q - p < W`. (For :math:`q = y_r = \infty` it is 0.) That of an exact
failure :math:`-\{ 1 - m(\lambda W) \} / \lambda^2 < 0`. The row of the first
failure is a range with finite ends, so the sum is strictly concave.

As :math:`\lambda \to \infty` it goes to :math:`-\infty`: a range adds
:math:`-\lambda (p - y_l)` or less but for something that goes to 0, and the
made-up row still running at the last failure has :math:`p > y_l`, or, where that
failure is at :math:`t_r` and has no such row, the range that ends there has; the exact
failures add no more than multiples of :math:`\log \lambda`. As
:math:`\lambda \to 0` with :math:`y_r = \infty`, a range with two finite ends
has a chance that goes to 0, and the row of the first failure is one; nothing
grows. So there is a highest point. With :math:`y_r` finite, :math:`k(w) =
\log(\lambda w) - \lambda w / 2 + O(\lambda^2)`, and each row's slope at
:math:`\lambda = 0` is :math:`-(p - y_l) - (q - p) / 2 + W / 2`: the middle of
the window less the middle of the row. The measure is concave down to 0. If the
sum of those slopes is above 0 it rises from there, and has a highest point; if
not it falls all the way. :math:`\blacksquare`

The code does not use that condition. It proves the fit in hand, by the planes,
and then there is a best answer.

*A parameter held at a value.* The members left are those on a line of the
:math:`(a, b)` for each family above but the Uniform, or a part of one: a held
:math:`\beta` or :math:`\sigma` fixes :math:`b`, and a held :math:`\mu` or
:math:`\log \alpha` gives :math:`a = \mu b`. A concave function on a line is
concave, so Theorems 5 and 6 of the likelihood page prove the fit on that line.
When there is a best answer with a parameter held is not proven on this page.

For the BirnbaumSaunders, Gamma, Beta and Gompertz, Theorem 6 hands the question
to the likelihood of the made-up rows. This page adds nothing for them.

An Exponential or a Rayleigh with an offset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Theorem 10.** *With failures at two different ages there is exactly one best
answer, the only peak.*

*Proof.* Write :math:`z = b (x - \gamma) = b x - a` with :math:`b > 0`. The law
of :math:`z` has the density :math:`e^{-z}`, or :math:`z e^{-z^2 / 2}`, on
:math:`z > 0`, and both have a concave log there. The parameters have
:math:`z > 0` at the first age :math:`t_0` by which some unit is known to have
failed. That is a convex set of :math:`(a, b)`. On it every row is concave, by
the first part of the proof of Lemma 1 of the likelihood page, and so is a unit
still running, which adds :math:`-\max(z, 0)`, or minus half its square. So is a
range that starts before the offset: that part of the proof holds as well for the
density continued by 0 to :math:`z \le 0`, whose log, :math:`-\infty` there, is
concave on the whole line.

*There is a highest point.* Take a sequence that leaves every closed and bounded
set of these parameters. Let :math:`z_1` and :math:`z_k` belong to the first and
the last failure. If :math:`b \to \infty` on a part of it, then
:math:`z_k \ge b (x_k - x_1)`, and the last row adds :math:`-z_k` or less. The
tied failures add at most multiples of :math:`\log b`, so the sum goes to
:math:`-\infty`. If :math:`b \to 0`, a range between two failures has a chance
of at most a constant times :math:`b`, whose log goes to :math:`-\infty`, and
nothing grows. If :math:`b` stays between two numbers above 0 and
:math:`\gamma \to -\infty`, then :math:`z_k \to \infty`, and the last row goes
to :math:`-\infty`. If :math:`\gamma \to t_0`, the chance of failure by
:math:`t_0` goes to 0, and it bounds some row's.

*Only one.* Suppose that halfway between two points the measure is the mean of
its values there. Then so is each row. For the Rayleigh the log of the density
is strictly concave, and Lemma 1 gives the same :math:`z` at two ages. For the
Exponential the first row, :math:`\log(1 - e^{-z_1})`, gives the same
:math:`z_1`, and the next, :math:`-z_1 + \log(1 - e^{-b (x_2 - x_1)})`, the same
:math:`b`. :math:`\blacksquare`

A climb reaches it from any start, by the proof of Theorem 4 of the likelihood
page, if it is at a point where the measure is smooth. An Exponential's best
offset can be the age of a unit still running, where there is a kink. **The fit
in hand** there: for any :math:`0 \le \lambda \le 1`,
:math:`-\max(z, 0) \le -\lambda z`, and the two are equal at :math:`z = 0`. With
:math:`-\lambda z` in its place the measure is no lower anywhere, smooth and
concave. For the :math:`\lambda` that makes its slope 0 at the fit, the fit is
its highest point, and so the measure's. **Not shown here:** the same where the
best offset is the earlier end of a range.

A Weibull, LogNormal or LogLogistic with an offset
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Now :math:`z = \alpha + \beta \log(x - \gamma)`, where :math:`\beta > 0` is the
slope. Let :math:`t_0` be the earliest age by which some unit is known to have
failed, of the failures, the units found failed and the later ends of the
ranges, so that :math:`\gamma < t_0 \le x_1`.

**Theorem 11.** *If two or more units failed at the first age* :math:`x_1` *and
none is known to have failed by an age before it, the measure has no upper limit,
and there is no best answer.*

*Proof.* Let :math:`x_1 - \gamma = \varepsilon \to 0` with
:math:`L = |\log \varepsilon|`, :math:`\beta = 1 / L` and :math:`\alpha = 0`.
Then :math:`z` is -1 at :math:`x_1` and tends to 0 at every later age. The
chance of failure by :math:`x_1` is fixed, and that between :math:`x_1` and
:math:`x_2` and that of lasting past :math:`x_k` tend to numbers above 0. The
other spacings, the ranges that start after :math:`x_1`, and the densities at
later ties, are at least a constant over :math:`L`. The chance of a range that
starts at :math:`x_1` or before it tends to a number above 0. So the measure is at least :math:`-C \log L - C`, with a constant
:math:`C`, and the ties at :math:`x_1`. Each of these adds :math:`\log \{
\varphi(-1) \beta / \varepsilon \} = L - \log L + \log \varphi(-1)`. :math:`L`
beats its logarithm. (If :math:`x_1` is the only age of failure the same holds,
with fewer terms.) :math:`\blacksquare`

As in the section on plots put :math:`s = 1 / (m - \gamma)` and
:math:`z = a + b \, y_s(x - m)`, so that :math:`\beta = b / s`. At
:math:`s = 0`, :math:`z = a + b (x - m)`: a Gumbel, a Normal or a Logistic, the
*limit laws*. By Theorem 7 the best of them exists if there are failures at two
ages, and it says when otherwise. Let :math:`M_0` be its measure.

**Theorem 12.** *Let the best limit law exist, and let some unit be known to have
failed between two ages* :math:`p < q` *that are both later than* :math:`t_0`:
*a range, or the one between two neighbouring failures. Let the case of Theorem
11 not hold. Then there is a best answer if and only if some member's measure is
at least* :math:`M_0`.

(There is such a unit if there are three different ages among those of the
failures and :math:`t_0`.)

*Proof.* Take members whose measure tends to its least upper bound over the
members, which is at least :math:`M_0`, as members come as near to the best
limit law as we like. All constants below, :math:`C` and :math:`\delta > 0`, are
for the whole sequence.

*(i) Every row's chance, and every tied density, stays bounded away from 0, and
the tied densities are bounded.* Let a tied failure be at :math:`x_j`, and
:math:`t'` the age before it in the list of the failures' ages and :math:`t_0`.
There is one, as the case of Theorem 11 does not hold. With :math:`h = x_j - t'`
and :math:`\Delta = z(x_j) - z(t')`,

.. math::

    \Delta = \beta \log \left( 1 + \frac{h}{t' - \gamma} \right) \ge
    \frac{\beta h}{x_j - \gamma} , \qquad \text{so that} \qquad
    f(x_j) = \varphi(z(x_j)) \, \frac{\beta}{x_j - \gamma} \le
    \varphi(z(x_j)) \, \frac{\Delta}{h} .

Let :math:`\Delta` be the largest of these for the ties, and suppose that it
grew without limit on a part of the sequence. The ties add at most
:math:`C + C \log \Delta`. Either :math:`z(x_j) \ge \Delta / 2`, and the chance
of lasting past :math:`x_k` is at most :math:`C e^{-B \Delta / 2}` by Lemma 2.
Or :math:`z(t') \le -\Delta / 2`, and so is the chance of failure by :math:`t'`,
which bounds that of the first row, or of the unit known to have failed by
:math:`t_0`.
A line beats a logarithm, and the measure would go to :math:`-\infty`. So the
tied densities are bounded, every term is bounded above, and as the sum is
bounded below so is each term.

*(ii)* So :math:`-C \le z(t_0) < z(p) \le C`: a unit is known to have failed by
:math:`t_0`, and the one between :math:`p` and :math:`q` lasted past :math:`p`.
And :math:`z(q) - z(p) \ge \delta`, as :math:`\varphi` is bounded.

*(iii) The offset stays away from* :math:`t_0`. Otherwise
:math:`\log(t_0 - \gamma) \to -\infty` on a part of the sequence, while
:math:`\beta \{ \log(p - \gamma) - \log(t_0 - \gamma) \} \le 2 C`. So
:math:`\beta \to 0`, and :math:`z(p)` and :math:`z(q)` would come together,
against (ii).

*(iv)* Go to a part of the sequence on which :math:`\gamma` tends to some
:math:`\gamma^* < t_0`, or to :math:`-\infty`. In both, :math:`s` has a limit,
:math:`b = \{ z(p) - z(t_0) \} / \{ y_s(p - m) - y_s(t_0 - m) \}` is at most some
number, :math:`b = \{ z(q) - z(p) \} / \{ y_s(q - m) - y_s(p - m) \}` is at least
some number above 0, and :math:`a` is bounded. So on a part of it
:math:`(a, b, s)` tends to a member, or to a limit law, and the measure is
continuous there (a unit still running at or before the offset adds 0, and near
it next to 0; the chance of a range that starts at or before the offset is that
of failure by its later end, and near it next to that). So the least upper bound is some member's measure, or a limit
law's, which is at most :math:`M_0`.

If it is a member's, that member is the best, and is at least :math:`M_0`. If it
is not, it is :math:`M_0`, and no member is as good. :math:`\blacksquare`

A condition that can be worked out from the best limit law alone, and is
*enough*: the slope of the measure in :math:`s` at that law is above 0. For then
some member is above it.

Without such a unit the failures at known ages are at one age :math:`x` after
:math:`t_0` at most.

**Theorem 34.** (Too few ages for an offset.) *For a Weibull let no unit be known to
have failed between two ages that are both later than* :math:`t_0`, *let some failure be at a
known age* :math:`x > t_0`, *and let the case of Theorem 11 not hold.*

1. *With one failure at* :math:`t_0`, *one at* :math:`x`, *and besides them only
   units that were still running when they left: each offset before* :math:`t_0`
   *that is not before any of their ages has a best answer, and all of these are
   equally good.*
2. *Let two or more units have failed at* :math:`x`, *or let one unit or more have
   been still running at an age between* :math:`t_0` *and* :math:`x`, *been found
   failed at one after* :math:`x`, *or failed in a range from* :math:`t_0` *to one
   after* :math:`x`. *If all rows but those end at* :math:`t_0` *and* :math:`x` *only,
   a farther offset is always better, and there is no best answer.*
3. *Let one unit have failed at* :math:`x`, *and let one unit or more have been still
   running at an age after* :math:`x`, *or been known to have failed by an age
   between* :math:`t_0` *and* :math:`x`, *in a range that starts at* :math:`t_0` *or
   before it if in one. If all rows but those end at* :math:`t_0` *and* :math:`x` *only,
   or are of units still running at an age before* :math:`t_0`, *or of ranges from such
   an age to* :math:`t_0` *or* :math:`x`, *a nearer offset is always better, and there
   is no best answer.*

*Proof.* Hold :math:`z(t_0) = A` and :math:`z(x) = B` and move the offset. With
:math:`s = 1 / (t_0 - \gamma)`, which rises as the offset comes nearer, an age
:math:`t > \gamma` has

.. math::

    z(t) = A + (B - A) \, r(t) , \qquad
    r(t) = \frac{\log \{1 + s (t - t_0)\}}{\log \{1 + s (x - t_0)\}} .

The slope of :math:`\log |\log(1 + s d)|` in :math:`s` is :math:`g(s d) / s` with
:math:`g(u) = u / \{(1 + u) \log(1 + u)\}`, which falls, as
:math:`(1 + u) \log(1 + u)` is convex and 0 at 0, from above 1 for :math:`u < 0` to
below it for :math:`u > 0`. So :math:`r(t)`, and with it the chance
of failure by :math:`t`, rises with :math:`s` for :math:`t` between :math:`t_0` and
:math:`x`, and falls for :math:`t` before :math:`t_0` (until it is 0) and after
:math:`x`. The density at :math:`x` is :math:`\varphi(B) (B - A) / (x - t_0)` times
:math:`u / \{(1 + u) \log(1 + u)\} = g(u)` at :math:`u = s (x - t_0)`, and falls as
:math:`s` rises.

The made-up rows, but for the densities of tied failures, hang on the chances of
failure by :math:`t_0` and by :math:`x` only, and so do all rows that end there. Of the
rows named in part 2 each is better for a smaller :math:`s`, and of those in part 3
each for a larger one, but for those that say something of an age before
:math:`t_0`, which are no worse. So from every member one goes to a better one. In part 1
the measure is :math:`\log \{p \, (q - p) (1 - q)\}` with the chances :math:`p` by
:math:`t_0` and :math:`q` by :math:`x`, as the chance of failure at the offset or before
it is 0. It is highest where :math:`p = 1/3` and :math:`q = 2/3`, which one member has
for each offset. :math:`\blacksquare`

**Theorem 34a.** *The same holds for a LogNormal and a LogLogistic.*

*Proof.* That of Theorem 34. It asks of the law only that its chance of failure rises
from 0 to 1 and has a density. :math:`\blacksquare`

**Left open:** data with a row of part 2 beside one of part 3 or one that says
something of an age before :math:`t_0`, or with a unit that failed in a range from
before :math:`t_0` to after :math:`x`, which pull both ways; data with one failure at
:math:`x`, no row of part 2 or 3, and not as in part 1, where many offsets are equally
good but it is not said whether there is a best answer; and data with no failure at a
known age after :math:`t_0`.

**Corners.** The measure is smooth but for the offsets at which :math:`\gamma`
passes the age of a unit still running or the earlier end of a range. There it
can have a corner, and the best offset can be such an age: before it the chance of
failure by it is lost to the range, and from there on that chance is 0. With
:math:`\beta < 1` it falls to 0 as steeply as can be. The slope in the offset need
not be 0 at such a best answer, nor be there at all.

**How many peaks.** For a given :math:`s` the measure is strictly concave in
:math:`(a, b)`, by Theorem 1 of the likelihood page, so every peak lies on the
path of the best :math:`(a, b)` for each :math:`s`. **Not proven:** how many
there can be on it. One can be there though the measure falls as the offset
leaves :math:`-\infty`. LogNormal: one failure at 3.5, one at 8.7, 30 at 10.5
and 31 at 30.6. The measure is -230.871 for the best Normal, falls to -230.910
at an offset of -113, and rises to -230.513 at -4.84. So **convergence** is
false: a climb from an offset below -113 runs off, though there is a best
answer.

**Theorem 13.** (The fit in hand.) *Take a piece* :math:`[l, h]` *of the*
:math:`s` *and write* :math:`t = b (s - l) / (h - l)`. *There is a function*
:math:`U(a, b, t)`, *concave where* :math:`b > 0` *and* :math:`t \ge 0`, *that
is at least the measure at every member with* :math:`s` *in the piece. At*
:math:`t = 0` *it is the measure at* :math:`s = l`, *if no offset of the piece is
at or past the age of a unit still running, or the earlier end of a range, but for
those that the offset at* :math:`s = l` *has reached already.*

*Proof.* On the piece :math:`0 \le t \le b`. (Where a linear function below that
bounds a width or a slope is not above 0, :math:`U` is :math:`-\infty`. The
points where it is above 0 are a convex set, and every member is in it.) *The
place of a row.* :math:`y_s(d)` is convex or concave in :math:`s` (Theorem 3),
so it lies between its tangent at :math:`l` and its chord. Times :math:`b` these
are

.. math::

    b \, y_l(d) + t \, (h - l) \, y'_l(d) \qquad \text{and} \qquad
    b \, y_l(d) + t \, \{ y_h(d) - y_l(d) \} ,

linear in :math:`(a, b, t)`. So each :math:`z` lies between two linear
functions, which are equal at :math:`t = 0` and in the same order for all
:math:`t \ge 0`.

*The width of a range.* :math:`y_s(d') - y_s(d) = \int_d^{d'} dv / (1 + s v)` is
convex in :math:`s`, and so is :math:`1 / (1 + s d)`. So the width of a range on
the scale of :math:`z`, and the slope :math:`b / (1 + s d)` of :math:`z` at a
tied failure, are at most their chords, linear in :math:`(b, t)`.

*The rows.* :math:`\log \{ \Phi(p + w) - \Phi(p) \}` is concave in
:math:`(p, w)`, by Lemma 1, and rises with :math:`w`. Put the linear width in
the place of :math:`w`, and take the highest value over :math:`p` between the
two linear functions. The highest value of a jointly concave function over a
convex set of one of its variables, given the others, is concave in the others.
For a tie do the same with :math:`h(z)`, and add the log of the linear slope. A
unit found failed is bounded by the upper function, a unit still running by the
lower one, and one that some offset of the piece reaches by 0, on the whole
piece. A range whose earlier end some offset of the piece reaches is bounded,
on the whole piece, by the chance of failure by its later end, as a unit found
failed there. One that starts before :math:`t_0` and is not reached can also be
bounded with its two ends apart, by :math:`\log \{ \Phi(u) - \Phi(v) \}` with the
upper function :math:`u` of its later end and the lower function :math:`v` of its
earlier one: the chance rises with the one and falls with the other, and Lemma 1
says that this is concave. (Near a corner the width of such a range has no
useful chord.) Each is concave and at least the row. Where the bounds meet, at
:math:`t = 0`, each is equal to its row, but for those that some offset of the
piece reaches, which are above theirs. If the offset at :math:`s = l` has reached
such an age already, the unit still running has a chance of 1 there and the range
that of failure by its later end, which are the bounds. :math:`\blacksquare`

*The last piece*, up to :math:`s = 1 / (m - t_0)`, has no chord for an age at
:math:`t_0`. If :math:`t_0 = x_1`, the first two spacings are bounded by the
chances of failure by :math:`x_1` and by :math:`x_2`, for which upper functions
are at hand. (The one of :math:`x_1` is its tangent, as :math:`x_1 < m`.) With
failures at :math:`x_1` alone it is the first and the last, and the last is
bounded by 0. If :math:`t_0` is the later end of a range, some offset of the piece
reaches its earlier one. A unit still running at :math:`t_0`, and a range that starts
there, are taken as reached: the one is bounded by 0, and the other by the chance of
failure by its later end.

*Corners.* A piece with a corner inside is cut there, before it is halved. Then
the corner itself is met as the start of a piece, where the ceiling is the measure
if the piece ends before the next corner.

*The number.* Inside the piece :math:`0 \le t \le b`. So :math:`\kappa_0 t +
\kappa_1 (b - t) + \kappa_2 t (b - t) / b`, with the :math:`\kappa \ge 0`, is
not below 0 there, and it is concave. Added to :math:`U` it gives a concave
function that is still a ceiling. Theorem 5 of the likelihood page, with four
points that have :math:`b > 0` and :math:`t \ge 0`, bounds it by one number. The
pieces cover all :math:`s` from 0 to the end. Those with a ceiling above the
best member met by more than :math:`5 \cdot 10^{-7}` are halved. When none is
left, no member is better than the best one met by more than that, and if that
one is above :math:`M_0` Theorem 12 gives existence.

**Theorem 14.** (That there is none.) *Let no offset of the first piece, from*
:math:`s = 0`, *be at or past the age of a unit still running or the earlier end of
a range, and let*
:math:`(a_0, b_0)` *be the best limit law. If the slope of* :math:`U` *in*
:math:`t` *at* :math:`(a_0, b_0, 0)` *is below 0, every member with* :math:`s`
*in the piece has a measure below* :math:`M_0`. *With every other piece's
ceiling below* :math:`M_0` *there is no best answer.*

*Proof.* At :math:`t = 0`, :math:`U` is the limit laws' measure, whose slope in
:math:`(a, b)` is 0 at the best. In a direction with :math:`t` rising, a row
whose value rises with its place moves with the upper linear function, and one
whose value falls with the lower one. (A range taken by its two ends apart moves
with both.) So the slope of :math:`U` in the direction
:math:`(\dot a, \dot b, \dot t)`, :math:`\dot t \ge 0`, is linear in it, and is
:math:`g \, \dot t` with :math:`g < 0`. A concave function rises from a point no
faster than its slope there: :math:`U \le M_0 + g t`, and members have
:math:`t > 0`. Then Theorem 12. :math:`\blacksquare`

The best limit law is known only to some digits, and the slope is wanted at the
very best. The next theorem bounds it from slopes taken near by.

**Theorem 15.** *Let* :math:`\theta^* = (a_0, b_0)` *be the best limit law and*
:math:`g` *the slope of Theorem 14.*

1. *Let* :math:`p_1, p_2, p_3` *be three points* :math:`(a, b)` *at which the
   slopes* :math:`g_j` *of the limit laws' measure have 0 inside their triangle.
   Then* :math:`\theta^*` *is in the triangle* :math:`K` *of all* :math:`\theta`
   *with* :math:`g_j^{\mathsf T} (\theta - p_j) \ge 0` *for each* :math:`j`.
2. *Put each range and each tied failure on one of its two linear functions: the
   upper one if its value rises with its place at* :math:`\theta^*`, *the lower
   one if it falls. (A range taken by its two ends apart stays as it is.) Let*
   :math:`V` *be the sum so made. Then for any* :math:`q`
   *and any* :math:`\tau > 0` *for which* :math:`V` *is finite at*
   :math:`(q, -\tau)`

   .. math::

       g \le V_t(q, -\tau) + \frac{1}{\tau} \max_{\theta \in K}
       V_{ab}(q, -\tau)^{\mathsf T} (\theta - q) ,

   *with* :math:`V_{ab}` *and* :math:`V_t` *its slopes in* :math:`(a, b)` *and
   in* :math:`t`. *The highest value is at a corner of* :math:`K`.

*Proof.* For a concave function :math:`f` and two points :math:`x, y` the
tangent planes at both give :math:`(\nabla f(x) - \nabla f(y))^{\mathsf T} (x -
y) \le 0`.

*1.* Take the limit laws' measure, :math:`x = p_j` and :math:`y = \theta^*`,
where the slope is 0. As 0 is inside the triangle of the :math:`g_j`, no
direction has :math:`g_j^{\mathsf T} u \ge 0` for all three, so :math:`K` is
bounded, and it is a triangle.

*2.* Each row of :math:`V` is a concave function of linear functions, for
:math:`t` below 0 as well. At :math:`t = 0` the two linear functions of a row
are equal, so there :math:`V` is the limit laws' measure, and its slope in
:math:`(a, b)` at :math:`\theta^*` is 0. By the proof of Theorem 14 its slope in
:math:`t` there is :math:`g`. With :math:`x = (q, -\tau)` and
:math:`y = (\theta^*, 0)`

.. math::

    V_{ab}(x)^{\mathsf T} (q - \theta^*) - \tau \left( V_t(x) - g \right) \le 0 ,

which is the claim, as :math:`\theta^*` is in :math:`K`. :math:`\blacksquare`

The code takes :math:`q` near the best for :math:`t = -\tau`, where
:math:`V_{ab}` is next to 0, so that little is lost. Whether the value of a row
rises with its place depends on whether the place is below its best one, and
both are found at the corners of :math:`K`, between which they are linear or go
one way. Where :math:`K` leaves it open, both linear functions are tried, and
the higher bound is kept: at :math:`\theta^*` one of them is the right one.

*Rounding.* :math:`b_0 g` does not depend on the unit of age. It is a sum over
the rows of terms with some 15 correct digits, so its rounding is of the order
of :math:`10^{-15}` for each unit in the data. "None" is said only where the
bound on it is below :math:`-10^{-9}` for each unit, a million times more, and
where every other piece's ceiling is below :math:`M_0` by as much. Closer than
that the answer is "not known". A first piece whose offsets reach a unit still
running, or the earlier end of a range, is halved until they do not. **Not proven:** the size of the rounding,
which is an estimate and no enclosure.


Least squares (``MSE``)
-----------------------

The measure is :math:`S = \sum_i w_i \{ F(x_i) - p_i \}^2`, to be made small.
The ages are different, :math:`y_1 < \dots < y_k` with :math:`k \ge 2`, and the
plotted chances have :math:`0 \le p_1 \le \dots \le p_k < 1`. (Points at one age
share one :math:`F`. They count as one at their mean, with their number for the
weight; the rest of their squares is a constant.) For the seven families
:math:`F(x) = \Phi(b y - a)`.

When there is a best answer
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A *flat law* has the same chance :math:`c` of failure at every age,
:math:`0 \le c \le 1`. A *step at* :math:`y_j` has the chance 0 before it, any
:math:`q` at it and 1 after it.

**Lemma C.** *There is a best answer if and only if some member is no worse than
every flat law and every step.*

*Proof.* Take members whose :math:`S` tends to the bound. On a part of the
sequence each :math:`z_i = b y_i - a` tends to a limit, finite or not, and these
do not fall with :math:`i`. If two of them are finite, :math:`b` and :math:`a`
have limits. If :math:`b \to b^* > 0`, the members tend to a member, which has
the lowest :math:`S`; if :math:`b \to 0`, to a flat law. If one or none is
finite, they tend to a step, or to the same chance, 0 or 1, at every age. So the
bound is reached by a member, or is the :math:`S` of a flat law or a step, and
then a member that is no worse has it.

The other way round, every flat law and every step is a limit of members, so a
best answer is no worse than any. :math:`\blacksquare`

**Theorem 16.** *For the seven families:*

1. *If all the* :math:`p_i` *are the same there is no best answer.*
2. *If they are not, and* :math:`p_1 > 0`, *there is one.*
3. *If* :math:`p_1 = \dots = p_{k-1} = 0 < p_k` *there is none.*
4. *Otherwise* :math:`p_1 = \dots = p_{j-1} = 0 < p_j` *with*
   :math:`2 \le j < k`. *There is a best answer if and only if some member has*
   :math:`S \le S_j = \sum_{i > j} w_i (1 - p_i)^2`. *That is so for every
   GumbelLEV; for a LogLogistic or Logistic if*
   :math:`y_{j+1} - y_j < 2 \, (y_j - y_{j-1})`; *and for a LogNormal or Normal
   if* :math:`y_{j+1} - y_j < \sqrt 2 \, (y_j - y_{j-1})`.

*The first plotted chance is above 0 where the first age in the data is that of
a failure.*

*Proof.* *1.* The flat law with that chance has :math:`S = 0` (if it is 0, the
law with no chance of failure). A member gives different chances to different
ages, between 0 and 1. So none has :math:`S = 0`, and Lemma C applies.

*2, the flat laws.* The best has :math:`c = \bar p`, the weighted mean, in (0,
1). Let :math:`\Phi(z_c) = c`. The member with :math:`z = z_c + b (y - \bar y)`
tends to it as :math:`b \to 0`, and there

.. math::

    \frac{dS}{db} = - 2 \varphi(z_c) \sum_i w_i (y_i - \bar y)(p_i - \bar p) < 0

by Lemma A. So some member is better than every flat law. This holds in 3 and 4
as well.

*2, the steps.* The best step at :math:`y_j` has :math:`q = p_j`. A step between
two ages is one of these with :math:`q` 0 or 1, and no better. Take the member
with :math:`F(y_j) = p_j`, which is above 0, and let :math:`b \to \infty`. Let
:math:`\delta_i` be :math:`F(y_i)` for :math:`i < j` and :math:`1 - F(y_i)` for
:math:`i > j`. They are above 0 and go to 0. Compared with the step :math:`S`
changes by

.. math::

    \sum_{i < j} w_i (\delta_i^2 - 2 p_i \delta_i)
    + \sum_{i > j} w_i \left( \delta_i^2 - 2 (1 - p_i) \delta_i \right) ,

in which every term is below 0 once :math:`\delta_i < 2 p_i`, or
:math:`2 (1 - p_i)`. So some member is better than every step.

*3.* The step at :math:`y_k` with :math:`q = p_k` has :math:`S = 0`, and every
member has :math:`F(y_1) > 0`, so :math:`S > 0`.

*4.* A step before :math:`y_j`, at :math:`y_i` with :math:`p_i = 0`, has
:math:`S \ge w_j (1 - p_j)^2 + S_j > S_j`. For a step at :math:`y_i` with
:math:`i > j` take the member with :math:`F(y_i) = p_i` as before. The terms of
the ages at 0 are :math:`w \delta^2` with a :math:`\delta` of at most
:math:`\delta_j`. The one of :math:`y_j` is
:math:`-2 w_j p_j \delta_j + w_j \delta_j^2`, and beats them when
:math:`\delta_j` is small. So only the step at :math:`y_j` is left, with
:math:`S_j`, and Lemma C gives the condition.

Against that step take the member with :math:`F(y_j) = p_j`,
:math:`z(y_j) = z_j`, and :math:`b \to \infty`. The change of :math:`S` is at
most :math:`C \, \delta_{j-1}^2 - 2 w_{j+1} (1 - p_{j+1}) \delta_{j+1} + w_{j+1}
\delta_{j+1}^2` and other terms below 0. It is below 0 in the end if
:math:`\delta_{j-1}^2 / \delta_{j+1} \to 0`. With :math:`A = y_{j+1} - y_j` and
:math:`B = y_j - y_{j-1}`:

- *GumbelLEV,* :math:`\Phi(z) = \exp(-e^{-z})`: :math:`\delta_{j+1}` is of the
  order of :math:`e^{-b A}`, and :math:`\delta_{j-1} = \exp(-e^{b B - z_j})`,
  which is smaller than any power of it.
- *Logistic:* :math:`\delta_{j+1}` is of the order of :math:`e^{-b A}` and
  :math:`\delta_{j-1}^2` of :math:`e^{-2 b B}`.
- *Normal:* :math:`-\log \delta_{j+1}` grows like :math:`b^2 A^2 / 2` and
  :math:`-\log \delta_{j-1}^2` like :math:`b^2 B^2`.

*The last sentence.* With no unit withdrawn before the first failure, the
estimate of the chance of failure at that age is above 0. :math:`\blacksquare`

In case 4 with the other distances, and for a Weibull or Gumbel, whose
:math:`\delta_{j+1} = \exp(-e^{z_j + b A})` is the smaller one, whether some
member beats the step depends on the ages and has to be shown by the fit. **Not
proven:** a condition read from the data for these.

**Theorem 17.** *For a Gamma, cases 1, 2 and 3 of Theorem 16 hold, and in case 4
there is a best answer if and only if some member has* :math:`S \le S_j`.

*Proof.* Let :math:`F(x)` be the chance that a unit Gamma of shape
:math:`\alpha` is below :math:`\lambda x`. Take members whose :math:`S` tends to
its bound, and a part of the sequence on which :math:`\alpha` has a limit.

*Inside* :math:`(0, \infty)`: :math:`\lambda` has a limit too. If it is inside
:math:`(0, \infty)` the members tend to a member; if not, to the chance 0 or 1
at every age. *Infinity*: the variance of the log of the age is
:math:`\psi'(\alpha) \to 0`, so the law gathers at one place on the scale of the
log: a step. *0*: for :math:`x < x'`

.. math::

    F(x') - F(x) = \int_{\lambda x}^{\lambda x'} \frac{t^{\alpha} e^{-t}}{\Gamma(\alpha)} \frac{dt}{t}
    \le \log \frac{x'}{x} \; \frac{\alpha}{\Gamma(1 + \alpha)} \left( \frac{\alpha}{e} \right)^{\alpha} \to 0 ,

so the limit is flat. Lemma C holds therefore, but for whether every limit is
one of members, which its use below shows where it is needed.

*From the best flat law* :math:`S` *falls.* Let :math:`\bar\ell` be the weighted
mean of :math:`\log x_i` and choose :math:`\lambda` with :math:`\lambda^\alpha
e^{\alpha \bar \ell} = \bar p \, \Gamma(1 + \alpha)`. As :math:`\alpha \to 0`,
:math:`\lambda` goes to 0 faster than any power of :math:`\alpha`, and
:math:`F(x) = (\lambda x)^\alpha (1 + O(\lambda)) / \Gamma(1 + \alpha) = \bar p
\{ 1 + \alpha (\log x - \bar \ell) \} + O(\alpha^2)`. So :math:`S` changes by
:math:`-2 \alpha \bar p \sum w_i (\log x_i - \bar \ell)(p_i - \bar p) +
O(\alpha^2)`, below 0 in the end by Lemma A.

*The steps.* For each :math:`\alpha` there is a :math:`\lambda` with
:math:`F(x_j) = p_j > 0`, and as :math:`\alpha \to \infty` these members tend to
the step at :math:`x_j`. The proof of cases 2, 3 and 4 uses nothing else, and in
case 1 the flat law has :math:`S = 0` and no member has. :math:`\blacksquare`

**Theorem 26.** *For the Exponential and the Rayleigh, with one plotted age or
more, there is a best answer if and only if some* :math:`p_i` *at an age above 0
is above 0.*

*Proof.* Let :math:`y` be the age, or half its square, and
:math:`F = 1 - e^{-\lambda y}`. At an age of 0 every member has :math:`F = 0`,
so such a point adds a constant and is left out: all :math:`y_i > 0`. :math:`S`
is continuous in :math:`\lambda` on :math:`(0, \infty)`. As
:math:`\lambda \to 0` it goes to :math:`\sum w_i p_i^2`, with a slope there of
:math:`-2 \sum w_i p_i y_i`. If some :math:`p_i > 0` that is below 0, and some
member is better than this limit. As :math:`\lambda \to \infty`, :math:`S` goes
to :math:`\sum w_i (1 - p_i)^2`, and with :math:`\delta_i = e^{-\lambda y_i}` it
differs from that by :math:`\sum w_i \{ \delta_i^2 - 2 (1 - p_i) \delta_i \}`,
below 0 once the :math:`\delta_i` are small. So neither limit is the greatest
lower bound, and a member has it. If all :math:`p_i = 0`, :math:`S` goes to 0 as
:math:`\lambda \to 0` and no member has :math:`S = 0`. :math:`\blacksquare`

These too can have more than one valley. An Exponential on the ages 1 and 100
with the chances 0.4 and 0.41 has one with :math:`S = 0.348` at a rate of 0.51
and a lower one with :math:`S = 0.156` at 0.0054. The ceiling for the fit in
hand is Theorem 18 with one number, :math:`\log \lambda`, in the place of
:math:`(u, v)`: every :math:`z_i` is that number and a constant.

**How many valleys.** *More than one; the most is not known.* A Gumbel on
failures at 3, 4, 5 and 19, with the chances 0.2212, 0.4420, 0.6615 and 0.8755,
has a valley with :math:`S = 0.0729` at :math:`\mu = 9.71, \sigma = 10.35`, and
a lower one with :math:`S = 0.0162` at :math:`\mu = 4.85, \sigma = 1.42`. So
**convergence** is false: from the first a search that only goes down does not
leave.

The fit in hand
~~~~~~~~~~~~~~~

*Two ages.* If :math:`0 < p_1 < p_2 < 1` one member passes through both points:
:math:`b (y_2 - y_1) = \Phi^{-1}(p_2) - \Phi^{-1}(p_1)`. It has :math:`S = 0`
and is the only best answer, and the fit's :math:`S` is itself the distance from
it.

*More.* Let :math:`(u, v)` be the :math:`z` of the first and the last age. The
members are the :math:`u < v`, and :math:`z_i = (1 - \rho_i) u + \rho_i v` with
fixed :math:`0 \le \rho_i \le 1`.

**Theorem 18.** *Let* :math:`K` *be a rectangle of* :math:`(u, v)`.

1. *For ranges* :math:`[\underline z_i, \overline z_i]` *that hold the*
   :math:`z_i` *of every member in* :math:`K`,

   .. math::

       S \ge \sum_i w_i \left[ \max \left( 0, \; \Phi(\underline z_i) - p_i, \; p_i -
       \Phi(\overline z_i) \right) \right]^2 \quad \text{on } K .

2. *Let* :math:`c` *be the middle of* :math:`K`,
   :math:`J_i = (1 - \rho_i, \rho_i)`, :math:`D_i` *the most that* :math:`z_i`
   *moves from its value at* :math:`c`, *and* :math:`Q_i` *at least*
   :math:`3 |\varphi \varphi'| + |\varphi''|` *over that range. With*

   .. math::

       H = 2 \sum_i w_i \left\{ \varphi^2 + (\Phi - p_i) \varphi' - D_i Q_i \right\} J_i J_i^{\mathsf T} ,

   *taken at* :math:`c`, :math:`S(\theta) \ge S(c) + \nabla S(c)^{\mathsf T}
   (\theta - c) + \frac 12 (\theta - c)^{\mathsf T} H (\theta - c)` *on*
   :math:`K`.
3. *If* :math:`H` *is positive definite,* :math:`S \ge S(c) - \frac 12 \nabla
   S(c)^{\mathsf T} H^{-1} \nabla S(c)` *on* :math:`K`.

*Proof.* *1.* :math:`F(x_i)` lies between :math:`\Phi(\underline z_i)` and
:math:`\Phi(\overline z_i)`. *2.* The second derivative of :math:`S` is :math:`2
\sum w_i \{ \varphi^2 + (\Phi - p_i) \varphi' \} J_i J_i^{\mathsf T}`. The slope
of the braces in :math:`z` is
:math:`3 \varphi \varphi' + (\Phi - p_i) \varphi''`, at most :math:`Q_i` in
size, as :math:`|\Phi - p_i| \le 1`. So on :math:`K` the braces are at least
those in :math:`H`, and the second derivative less :math:`H` is a mix of the
:math:`J_i J_i^{\mathsf T}` with weights of at least 0. Taylor's formula with
the remainder in the second derivative gives the rest. *3.* That is the least
value of the parabola. :math:`\blacksquare`

*The cover.* The plane of :math:`(u, v)` is cut into rectangles, some without
end. All but the corner where :math:`u < u_1 \le -1` and :math:`v > v_1 \ge 1`
are bounded by 1, and the small ones by 2 as well. In that corner :math:`z` is 0
between the first and the last age, and :math:`b \ge (v_1 - u_1) / (y_k - y_1)`.
It is covered by rectangles of the age :math:`m` with :math:`z = 0`, between
:math:`y_1` and :math:`y_k`, and of :math:`b` from that number to infinity, and
bounded by 1. Around the fit 3 is used. A rectangle whose bound is within a
millionth of :math:`S` at the best member met (or :math:`10^{-12}`) is done, and
the others are halved. When none is left, no member is lower than the best one
met by more than that. Whether there is a best answer is a question for Theorem
16.

*This is a proof by computation.* **Not proven:** a bound on its rounding. The
numbers :math:`Q_i` are at most the highest value of
:math:`3 |\varphi \varphi'| + |\varphi''|` over the line, taken as 0.61
(Normal), 0.17 (Logistic) and 0.60 (the Gumbels). These were worked out
numerically and rounded up, not enclosed.

A Weibull with an offset
~~~~~~~~~~~~~~~~~~~~~~~~

Here the chance of failure by the age :math:`x` is :math:`1 - \exp \{-((x - \gamma) / \alpha)^\beta\}`, and 0
up to the offset :math:`\gamma`. Let :math:`E` be the first age by which a unit is known to have failed: the
offset has to be below it. The points are at ages :math:`x_i`, with chances :math:`p_i` and weights
:math:`w_i > 0`, and :math:`m > E` is the last of the ages. Write

.. math::

    u_i = \frac{m - x_i}{m - E} \ge 0 , \qquad
    N_i(s) = \int_v^{u_i} \frac{dt}{1 - s t} \quad \text{where } s u_i < 1 , \qquad
    G(z) = 1 - e^{-e^z} ,

with :math:`v = u_k < 1` for one of the points, *the pivot* :math:`k`. So :math:`u_i = 0` at the last age,
1 at :math:`E`, and more at an age before it. :math:`N_i(s)` is
:math:`\frac 1s \log \frac{1 - s v}{1 - s u_i}`, and :math:`u_i - v` at :math:`s = 0`. For numbers
:math:`b`, :math:`\lambda \ge 0` and :math:`0 \le s \le 1` let

.. math::

    F_i(b, \lambda, s) = G \left( b - \lambda N_i(s) \right) \quad \text{where } s u_i < 1 ,
    \quad \text{and 0 elsewhere,} \qquad
    S(b, \lambda, s) = \sum_i w_i (F_i - p_i)^2 .

**Theorem 40.** (The box.)

1. *The Weibulls with an offset below* :math:`E` *are the points of the box with* :math:`b` *any number,*
   :math:`\lambda > 0` *and* :math:`0 < s < 1`, *each once, by*

   .. math::

       s = \frac{m - E}{m - \gamma} , \qquad \lambda = \beta s , \qquad
       b = \beta \log \frac{x_k - \gamma}{\alpha} ,

   *and* :math:`F_i` *is the chance of failure by* :math:`x_i`.
2. *The side* :math:`s = 0`, *with* :math:`\lambda > 0`, *is all Gumbels, and the side* :math:`s = 1` *all
   Weibulls with the offset* :math:`E`, *with the shape* :math:`\lambda`. *These are no members, but*
   :math:`S(b, \lambda, s)` *goes to* :math:`S(b, \lambda, 0)` *as* :math:`s \to 0` *and to*
   :math:`S(b, \lambda, 1)` *as* :math:`s \to 1`.
3. *For* :math:`u_i > v` :math:`F_i` *rises with* :math:`b` *and falls as* :math:`\lambda` *and as* :math:`s`
   *rise, until it is 0 from* :math:`s u_i = 1` *on. For* :math:`u_i < v` *it rises with all three, and for* :math:`u_i = v` *it is* :math:`G(b)`. *So over a
   cell* :math:`b_0 \le b \le b_1`, :math:`\lambda_0 \le \lambda \le \lambda_1 \le \infty`,
   :math:`s_0 \le s \le s_1` *it lies between its values* :math:`l_i \le h_i` *at two corners (with* :math:`\lambda_1
   = \infty` *the lower is 0 in the first case, and the higher 1 in the second), and*

   .. math::

       S \ge \sum_i w_i \left[ \max (0, \; l_i - p_i, \; p_i - h_i) \right]^2 .

4. *Points at one age can be taken together. Let* :math:`W` *be the sum of their weights and* :math:`\bar p` *the mean
   of their chances with these weights. Then their part of* :math:`S` *is* :math:`W (F_i - \bar p)^2` *and a sum*
   :math:`\sum_j w_j (p_j - \bar p)^2` *that no law changes.*

*Proof.* *1.* :math:`x_i - \gamma = (m - \gamma) - (m - x_i) = (m - \gamma)(1 - s u_i)`. So :math:`x_i > \gamma`
exactly if :math:`s u_i < 1`, and then :math:`\beta \log \{(x_i - \gamma) / \alpha\} = b + \beta \log \{(1 - s
u_i) / (1 - s v)\} = b - \lambda N_i(s)`. From :math:`s` one has :math:`\gamma`, then :math:`\beta`, then
:math:`\alpha`. *2.* At :math:`s = 0` :math:`b - \lambda (u_i - v)` is a line in the age that rises. At
:math:`s = 1` the formulas of 1 give :math:`\gamma = E` and :math:`\beta = \lambda`. Each :math:`N_i` is continuous in :math:`s` where :math:`s u_i < 1`, and if
:math:`u_i = 1` it goes to infinity as :math:`s \to 1`, so :math:`F_i` goes to 0, which it is at
:math:`s = 1`; if :math:`u_i > 1` it is 0 from :math:`s = 1 / u_i` on. *3.* :math:`1 / (1 - s t)` is above 0 and
rises with :math:`s`. So :math:`N_i` has the sign of :math:`u_i - v`, and its size rises with :math:`s`; where
:math:`u_i > v` the chance goes to 0 as :math:`s u_i \to 1` and stays there. *4.* They have one
:math:`F_i`, and :math:`\sum_j w_j (p_j - \bar p) = 0`. :math:`\blacksquare`

So from here on the points can be at different ages, :math:`u_1 > u_2 > \dots > u_n`, and the fixed sum is a part of each
:math:`S` and of each bound of it. (The theorems do not ask for that, but for Theorem 41a.)

**Theorem 41.** (A parabola below.) *Let all sides of a cell be finite, let* :math:`c` *be its middle, and let*
:math:`R` *be the sum of Theorem 40, 3 over the points with* :math:`s_1 u_i \ge 1`. *Let* :math:`S^*` *be the sum
of the squares of the others.*

1. :math:`N_i' = \int_v^{u_i} t / (1 - s t)^2 \, dt` *and* :math:`N_i'' = \int_v^{u_i} 2 t^2 / (1 - s t)^3 \, dt`
   *have the sign of* :math:`u_i - v`, *and grow in size with* :math:`s`. *With* :math:`z = b - \lambda N_i`,
   :math:`g = e^{z - e^z}` *and a step* :math:`(\dot b, \dot \lambda, \dot s)` *the second derivative of*
   :math:`S^*` *along it is*

   .. math::

       2 \sum_i w_i \left\{ \left( g^2 + (F_i - p_i) g (1 - e^z) \right) \dot z^2
       + (F_i - p_i) g \, \ddot z \right\} , \qquad
       \dot z = \dot b - N_i \dot \lambda - \lambda N_i' \dot s , \quad
       \ddot z = - 2 N_i' \dot \lambda \dot s - \lambda N_i'' \dot s^2 .

   *So each entry of the matrix of second derivatives lies between two numbers over the cell, which the
   ranges of* :math:`z`, :math:`\lambda`, :math:`N_i`, :math:`N_i'` *and* :math:`N_i''`, *each between its values at
   two corners, give.*
2. *Measure each side from* :math:`c` *in halves of it, so that the cell is* :math:`[-1, 1]^3`. *Let* :math:`q` *be the
   slopes of* :math:`S^*` *at* :math:`c`, *let the entries of the matrix of second derivatives be within* :math:`D_{jl}` *of*
   :math:`M_{jl}` *over the cell, and* :math:`T = M - \operatorname{diag} ( \sum_l D_{jl} )`. *Let* :math:`\mu \ge 0` *be such
   that* :math:`T_\mu = T + \mu I` *has no eigenvalue below 0. Then for any* :math:`e` *in* :math:`[-1, 1]^3`, *with*
   :math:`r = q + T_\mu e`,

   .. math::

       S \ge R + S^*(c) + q^{\mathsf T} e + \tfrac 12 e^{\mathsf T} T_\mu e
       - \sum_j \left( |r_j| + r_j e_j \right) - \tfrac 32 \mu \qquad \text{on the cell.}

*Proof.* *1.* The slope of :math:`G` is :math:`g`, and that of :math:`g` is :math:`g (1 - e^z)`. *2.* For a step
:math:`y` in :math:`[-1, 1]^3` the second derivative along it is at least :math:`y^{\mathsf T} M y - \sum_{jl} D_{jl}
|y_j| |y_l| \ge y^{\mathsf T} T y`, as :math:`2 |y_j| |y_l| \le y_j^2 + y_l^2` and :math:`D` is symmetric. So by
Taylor's formula :math:`S^*(c + y) \ge S^*(c) + q^{\mathsf T} y + \frac 12 y^{\mathsf T} T_\mu y - \frac 12 \mu |y|^2`,
and :math:`|y|^2 \le 3`. The parabola with :math:`T_\mu` is convex, so above its tangent at :math:`e`, which is
:math:`q^{\mathsf T} e + \frac 12 e^{\mathsf T} T_\mu e + r^{\mathsf T} (y - e)`, and :math:`r_j (y_j - e_j) \ge
- |r_j| - r_j e_j`. :math:`\blacksquare`

**Theorem 41a.** (Steep laws, and those far out.) *Let* :math:`\Lambda > 0` *and* :math:`B > 0`, *and write* :math:`y^+`
*for* :math:`\max(y, 0)`.

1. *At a member with* :math:`\lambda \ge \Lambda` :math:`S` *is at least the least of the numbers*

   .. math::

       \sum_{j \le m} w_j \left[ \left( p_j - G(-\Lambda (u_j - u_m) - a) \right)^+ \right]^2
       + \sum_{i > m} w_i \left[ \left( G(\Lambda (u_{m + 1} - u_i) + a') - p_i \right)^+ \right]^2

   *over* :math:`m = 0, \dots, n` *and, with* :math:`d = \frac 12 \Lambda (u_m - u_{m + 1})` *(0 if* :math:`m` *is 0 or*
   :math:`n`), *over* :math:`(a, a') = (d, 0)` *and* :math:`(0, d)`.
2. *At a member with* :math:`\lambda \le \Lambda` *and* :math:`b \ge B`, :math:`F_i \ge G(B - \Lambda N_i(1)^+)`, *with*
   :math:`N_i(1) = \infty` *for* :math:`u_i \ge 1`, *where that is 0. At one with* :math:`\lambda \le \Lambda` *and* :math:`b \le -B`, :math:`F_i \le G(-B +
   \Lambda (-N_i(1))^+)`. *So* :math:`S` *is at least* :math:`\sum_i w_i [(G(B - \Lambda N_i(1)^+) - p_i)^+]^2` *in the
   first case, and* :math:`\sum_i w_i [(p_i - G(-B + \Lambda (-N_i(1))^+))^+]^2` *in the second.*

*Proof.* *1.* Let :math:`z_i = b - \lambda N_i(s)`, and :math:`-\infty` where :math:`s u_i \ge 1`, so that :math:`F_i =
G(z_i)`. For :math:`u_j > u_i` is :math:`z_i - z_j \ge \Lambda (u_j - u_i)`, as :math:`1 / (1 - s t) \ge 1` for
:math:`t \ge 0`. So the :math:`z_i` rise with the age. Let :math:`m` be how many are at most 0. Then :math:`z_j \le
z_m - \Lambda (u_j - u_m)` for :math:`j \le m`, :math:`z_i \ge z_{m + 1} + \Lambda (u_{m + 1} - u_i)` for
:math:`i > m`, and :math:`z_m \le 0 < z_{m + 1}`. These two are :math:`2 d` or more apart, so :math:`z_m \le -d` or
:math:`z_{m + 1} \ge d`. *2.* :math:`\lambda N_i(s)` is at most :math:`\Lambda N_i(1)^+` and at least :math:`-\Lambda
(-N_i(1))^+`, by what Theorem 40, 3 says of :math:`N_i`. :math:`\blacksquare`

**Theorem 42.** (The fit in hand.) *Let* :math:`S > f` *at every member whose* :math:`b` *is outside* :math:`[b_0, b_1]`, *and let
finitely many cells cover the box* :math:`[b_0, b_1] \times [0, \infty] \times [0, 1]` *of* :math:`(b, \lambda, s)`.
*(The first is so where* :math:`w_k (G(b) - p_k)^2 > f` *for each such* :math:`b`, *or by Theorem 41a, which also gives
cells from* :math:`\Lambda` *to* :math:`\infty` *with* :math:`S > f` *at each member.)*

1. *If* :math:`S \ge f` *at every member in every cell, no member has an* :math:`S` *below* :math:`f`, *and one
   within* :math:`\varepsilon` *of* :math:`f` *is within* :math:`\varepsilon` *of every other.*
2. *If some member has an* :math:`S` *of at most* :math:`f`, *and every cell that reaches* :math:`\lambda = 0`,
   :math:`\lambda = \infty`, :math:`s = 0` *or* :math:`s = 1` *has* :math:`S > f` *at each of its members, there is a best
   answer.*
3. *Let* :math:`f` *be the* :math:`S` *of a law of the side* :math:`s = 0` *or* :math:`s = 1`. *Let each cell be of one
   of two kinds:* :math:`S > f` *at each of its members; or at each of its members* :math:`S` *rises with* :math:`s`, *or
   at each it falls. Then there is no best answer: for every member there is a better one.*
4. *Over a cell with finite sides the slope of* :math:`S^*` *in* :math:`s` *is within* :math:`\sum_l B_l d_l` *of that at*
   :math:`c`, *with* :math:`d_l` *half the sides and* :math:`B_l` *the largest size of the second derivative by* :math:`s` *and
   the* :math:`l` *th. If* :math:`s_1 = 1`, :math:`s_0 > 0` *and* :math:`\lambda_0 \ge 1`, *the square of a point with*
   :math:`u_i = 1` *has a slope in* :math:`s` *of at most*

   .. math::

       2 w_i p_i \lambda_1 e^{b_1} \frac{(1 - s_0)^{\lambda_0 - 1}}{s_0 (1 - v)^{\lambda_0}} ,

   *and that of a point with* :math:`u_i > 1` *and* :math:`p_i = 0` *never rises.*
5. *Let* :math:`p_i > 0` *for some point with* :math:`u_i = 1`. *Then for each law of the side* :math:`s = 1` *with*
   :math:`0 < \lambda < 1` *there is a member with a lower* :math:`S`. *So in 2 nothing need be asked of the cells
   with* :math:`\lambda_0 > 0`, :math:`\lambda_1 < 1` *and* :math:`s_0 > 0`, *also if* :math:`s_1 = 1`.

*Proof.* *1.* A member is in a cell, or has an :math:`S` above :math:`f`. *2.* The other cells are
closed, bounded and inside the box, where :math:`S` is continuous: at :math:`s u_i = 1` by the limit in Theorem 40, 2. So it has a lowest value
there, unless there are none; and every member with an :math:`S` of at most :math:`f` is in one of them, of which there is one. *3.* Members
come as near to :math:`f` as one likes, by Theorem 40, 2. So for a member with :math:`S > f` there is a better one, and a member
outside all cells is one of these. In the second kind a member with a slightly lower, or a slightly higher, :math:`s` is better:
as :math:`0 < s < 1` there is one. *4.* The first is the mean value theorem. For the second, the slope is
:math:`2 w_i (p_i - F_i) g \lambda N_i' \le 2 w_i p_i e^z \lambda N_i'`, and with :math:`N_i = \frac 1s \log \frac{1 - s v}{1 - s}`

.. math::

    e^z = e^b \left( \frac{1 - s}{1 - s v} \right)^{\lambda / s} \le e^{b_1} \frac{(1 - s)^{\lambda_0}}{(1 - v)^{\lambda_0}} ,
    \qquad
    N_i' \le \frac 1s \cdot \frac 1{1 - s} ,

as :math:`\lambda / s \ge \lambda_0`. With :math:`p_i = 0` the square is :math:`w_i F_i^2`, and :math:`F_i` does not rise with
:math:`s`. *5.* Hold :math:`b` and :math:`\lambda` and let :math:`s = 1 - t` with :math:`t \to 0`. The chance at a point with
:math:`u_i = 1` goes to 0 as a constant above 0 times :math:`t^\lambda`, by the formula for :math:`e^z` above, so
its square, which has :math:`p_i > 0`, falls by as much; those with :math:`p_i = 0` rise by :math:`t^{2 \lambda}`. The other points add no more than a constant
times :math:`t`: the chance is 0 near :math:`s = 1` where :math:`u_i > 1`, and has a slope in :math:`s` where :math:`u_i < 1`. As
:math:`\lambda < 1` the first is the largest. For 2, take those cells with the others that are closed and bounded.
On them :math:`S` is continuous, by Theorem 40, 2, so it has a lowest value. A law of the side :math:`s = 1` does not
have it: a member with a lower :math:`S` would have one below :math:`f`, and so be in one of these cells too.
:math:`\blacksquare`

*The cover.* The box is first cut at each :math:`s = 1 / u_i`, where the offset comes to an age before :math:`E`: as the
chance at that age leaves 0 there as a power, :math:`S` can have a corner, and its lowest value in it. :math:`\Lambda`, and :math:`B` where the pivot does not bound :math:`b`, are doubled until Theorem 41a puts all beyond
them above the best met. The cells are halved until each is done, or an allowance is used up, and then nothing is said. Where the best
met is a member, a cell that reaches no side, or only the one that part 5 is of, is done when its bound is within a millionth of that
:math:`S` (or :math:`10^{-13}`), and any other when its bound is above that :math:`S` by a share of :math:`10^{-9}`. Where a law of a
side is the best met, each cell has to be above it by that share, or have a slope in :math:`s` that is nowhere 0.
The offset that is given back is a number of the computer below :math:`E`, and the best can be nearer to :math:`E` than the last of them.
So the sum is worked out again at what is given back, and what it is above the one that the cover was for is added to the gap that is stated.

*Where nothing is said.* A law that jumps from 0 to 1 at one age, or one with the same chance at every age after some
offset, can be as good as the best Weibull or better: then no cover ends. That takes few ages of failure, as a
rule one or two, and a fit refuses most such data, as they have fewer ages than parameters; or intervals that all overlap. The
allowance can also be used up: ages that span many
powers of ten, or two that are all but the same, can take more cuts than it holds. Of 2,000 random samples
that were looked at, with every kind of censoring and ties, 10 were not settled, all for the first reason.

*Where a side has the best law.* With :math:`s = 0` it is a Gumbel, and no offset is best: a farther one is always better. With
:math:`s = 1` it is a Weibull that starts at :math:`E`: the squares fall for as long as the offset comes nearer to that age. Of 120
random samples of 4 to 24 failures from Weibulls with a shape of 0.7 to 4 the first was so in 16 and the second in 10.

*This is a proof by computation.* **Not proven:** a bound on its rounding.

Units seen through windows
~~~~~~~~~~~~~~~~~~~~~~~~~~

With late entry (``tl``) or truncation on the right (``tr``) the plotted chance at an age
is one *given a window* :math:`(a, b]`, and so is that of the law:

.. math::

    F_w(x) = \frac{F(x) - F(a)}{F(b) - F(a)} , \qquad a < x \le b .

:math:`a` is the earliest age at which any unit came under observation, and :math:`b` the
latest at which one could have been seen to fail, infinite if some unit has no such end. If
there are ages between at which no unit was under observation, the units fall into groups,
each with a curve and a window of its own, and :math:`S` is the sum over the points of them
all. So each point has a window :math:`(a_i, b_i]`. (By :math:`x` the age or its log is
meant, so a unit watched from age 0 has :math:`a_i = -\infty` on the log scale. A point with
:math:`x_i = b_i` has :math:`F_w = 1` under every law and adds a constant, and is left out.)

**Theorem 35.** (When there is a best answer.) *There is one if and only if some member is no
worse than every limit law. For every family here but the Exponential and the Rayleigh the
steps are limits: 0 before some age, any* :math:`q` *at it, the same for all points there,
and 1 after it; with the age before or after all of them the chance is 1, or 0, at each.
The others are:*

1. *For a Weibull or Gumbel, with* :math:`H(x) = e^{\beta (x - m)}` *on the scale of*
   :math:`x`: *the even hazard,*

   .. math::

       F_w = \frac{1 - e^{-\lambda (x - a)}}{1 - e^{-\lambda (b - a)}} ,
       \qquad 0 \le \lambda \le \infty ,

   *and for points without a start the chance* :math:`1 - e^{-h}` *if they have no end and 1
   if they have, with one* :math:`h` *for all (if* :math:`\lambda > 0` *it is infinite); and
   the power law*

   .. math::

       F_w = \frac{e^{\beta x} - e^{\beta a}}{e^{\beta b} - e^{\beta a}} ,
       \qquad 0 < \beta < \infty ,

   *which is 0 without an end. For a GumbelLEV they are the same with the ages turned round
   and* :math:`1 - F_w` *for* :math:`F_w`.
2. *For an Exponential or a Rayleigh the limits are two: the power law with their own*
   :math:`\beta` *(1 and 2 on the log scale), and the chance 1 at every age.*
3. *For a Normal, Logistic, LogNormal or LogLogistic the tilts*

   .. math::

       F_w = \frac{e^{k (x - a)} - 1}{e^{k (b - a)} - 1} , \qquad -\infty < k < \infty ,

   *with one* :math:`k` *for all points, and* :math:`(x - a) / (b - a)` *for* :math:`k = 0`.
   *Without an end it is* :math:`1 - e^{k (x - a)}` *for* :math:`k < 0` *and else 0; without a
   start* :math:`e^{k (x - b)}` *for* :math:`k > 0` *and else 1; with neither 1 for*
   :math:`k < 0`, *0 for* :math:`k > 0`, *and for* :math:`k = 0` *any number* :math:`c` *from 0 to 1,
   one for all such points.*

*Proof.* Take members whose :math:`S` tends to the bound. If a part of the sequence tends to a
member at every point, that one has the lowest :math:`S`. If not, a part of it tends to a
limit law, and a member that is no worse has it. The other way round, every limit law is a
limit of members (a step by :math:`\beta \to \infty`, or :math:`s \to 0`, with the chance at its age
held at :math:`q`, and the others by the sequences below), so a best answer is no worse than
any. It is left to show what the limits are.

*1.* Let :math:`P` be the last age and :math:`A` the first start, and :math:`h = H(P) - H(A)`.
Then :math:`H(x_i) - H(a_i) = h \rho_i` and :math:`H(b_i) - H(a_i) = h \sigma_i` with

.. math::

    \rho_i = \frac{e^{\beta x_i} - e^{\beta a_i}}{e^{\beta P} - e^{\beta A}} , \qquad
    \sigma_i = \frac{e^{\beta b_i} - e^{\beta a_i}}{e^{\beta P} - e^{\beta A}} , \qquad
    F_i = \frac{1 - e^{-h \rho_i}}{1 - e^{-h \sigma_i}} .

The members are the :math:`0 < h, \beta < \infty`. On a part of the sequence both converge in
:math:`[0, \infty]`.

- :math:`\beta \to 0`. If :math:`A` is finite :math:`\rho_i \to (x_i - a_i) / (P - A)`, and the
  same with :math:`b_i`: the even hazard with :math:`\lambda = \lim h / (P - A)`. If not,
  :math:`\rho_i \to 1` for a point without a start, and for one with a start
  :math:`\rho_i / \beta \to x_i - a_i`. So with :math:`\lambda = \lim h \beta` the points with
  a start tend to the even hazard, and those without to what is stated;
  :math:`\lambda > 0` needs :math:`h \to \infty`.
- :math:`h \to 0` and :math:`\beta \to \beta^*` in :math:`(0, \infty)`: :math:`F_i \to \rho_i /
  \sigma_i`, the power law.
- :math:`h \to \infty` and :math:`\beta \to \beta^*`: the chance 1, as :math:`\rho_i > 0`.
- :math:`\beta \to \infty`. Let :math:`m \to m^*` in :math:`[-\infty, \infty]`. For
  :math:`x_i > m^*` is :math:`H(x_i) - H(a_i) = H(x_i) \{1 - e^{-\beta (x_i - a_i)}\} \to
  \infty`, and :math:`F_i \to 1`. For :math:`x_i < m^*` it goes to 0. So :math:`F_i \to 0`
  if the hazard to the end does not go to 0, and if it does :math:`F_i` goes as
  :math:`\rho_i / \sigma_i`, which tends to 0 as :math:`x_i < b_i`. For
  :math:`x_i = m^*` the hazard to the end goes to infinity, and :math:`F_i` tends to
  :math:`1 - e^{-H}` with the limit of :math:`H(m^*)`, one number for all points there. This
  is a step.

*2.* As in 1 with :math:`\beta` held: what is left is :math:`h \to 0` and :math:`h \to
\infty`.

*3.* The standard density is :math:`e^{\psi}` with :math:`\psi'(z) = -z` for the Normal and
:math:`-\tanh(z / 2)` for the Logistic. The slope of the log density of a member with the
location :math:`m` and the spread :math:`s` is :math:`\psi'((x - m) / s) / s`, which falls. Let
:math:`I` be a bounded interval that holds all ages and all ends of windows that are finite. On
a part of the sequence :math:`s` and :math:`m` converge in the wide sense. If :math:`s \to s^*`
in :math:`(0, \infty)` and :math:`m` has a finite limit, the members tend to a member. If
:math:`s \to 0` and :math:`m \to m^*`, finite, the slope goes to :math:`\infty` on each
closed part of :math:`I` before :math:`m^*` and to :math:`-\infty` on each after it. Else a
part of the sequence has a slope that goes to one :math:`k` in :math:`[-\infty, \infty]`,
evenly on :math:`I`: for the Normal it is :math:`(m - x) / s^2` and goes as
:math:`m / s^2`, with :math:`s \to \infty` or :math:`|m| \to \infty`; for the Logistic it
goes to 0 if :math:`s \to \infty`, and to :math:`\pm \lim 1 / s` if :math:`m \to \pm \infty`.

*A finite* :math:`k`. The density over that at a point :math:`c` of :math:`I` tends to
:math:`e^{k (x - c)}` evenly on :math:`I`, which gives the tilt for a window with two ends. For
one without an end take the density beyond :math:`a`, over that at :math:`a`. It tends to
:math:`e^{k (x - a)}` at each age (:math:`I` can be made longer). If :math:`k < 0` it lies
below :math:`e^{k' (x - a)}` with a :math:`k' < 0`, in the end, as the log density is concave.
So its integrals converge, and :math:`F_w \to 1 - e^{k (x - a)}`. If :math:`k \ge 0` the
integral beyond any age goes to infinity by Fatou's lemma, and :math:`F_w \to 0`. Without a
start it is the same the other way round.

*A point with neither* has the chance :math:`\Phi((x - m) / s)`. With a finite :math:`k` that is not 0,
:math:`|m| / s \to \infty`, with the sign of :math:`k`: for the Logistic :math:`1 / s` is bounded
away from 0 and :math:`m \to \pm \infty`, and for the Normal a finite :math:`k` needs
:math:`s \to \infty`, as a bounded :math:`s` with :math:`|m| \to \infty` has an infinite one, and with it
:math:`|m| / s = s |m| / s^2 \to \infty`. So the chance goes to 0, or to 1. With :math:`k = 0` is :math:`s \to \infty`, as a bounded :math:`s` with
:math:`|m| \to \infty` has another :math:`k`. Then :math:`(x - m) / s` tends to the limit of
:math:`-m / s`, one for all such points, and any :math:`c` is reached with :math:`k = 0`: by
:math:`m = -s \, \Phi^{-1}(c)` if :math:`0 < c < 1`, and 1 and 0 by :math:`m = \mp s^{3/2}` for the Normal
and :math:`m = \mp s^2` for the Logistic.

*An infinite slope.* If the slope between two ages :math:`x < x'` is above a number
:math:`K`, and so before them, the chance of failure before :math:`x` is at most
:math:`e^{-K (x' - x)} / (1 - e^{-K (x' - x)})` times that between them. As
:math:`K \to \infty` the chance of failure by :math:`x` therefore goes to 0 as a share of
that by :math:`x'`. So :math:`F_w \to 0` at every age below :math:`m^*`, or at all of them
if :math:`k = \infty` (points at the end of their window were left out), and the other way
round :math:`F_w \to 1` at those above. An age at :math:`m^*` lies inside its window, all of
the mass of which gathers there, and :math:`F_w` tends to the limit of
:math:`\Phi((m^* - m) / s)`, one number for all. This is a step. :math:`\blacksquare`

A point can have neither a start nor an end beside others with a window: units watched from
the start and last seen at 5, and others watched from 8 on.

**Theorem 36.** (The fit in hand.) *For the laws of parts 1 and 2 of Theorem 35, with*
:math:`h`, :math:`\rho_i` *and* :math:`\sigma_i` *as in its proof, for points that lie before the end
of their window:*

1. :math:`F_i` *rises with* :math:`h`. *If* :math:`a_i = A` *and* :math:`b_i \ge P` *it falls as*
   :math:`\beta` *rises. In any case it rises with* :math:`h \sigma_i` *and with*
   :math:`\rho_i / \sigma_i`, *and the second falls as* :math:`\beta` *rises; without an end it
   rises with* :math:`h \rho_i`. *And with* :math:`h` *held it rises with* :math:`\rho_i` *and falls as*
   :math:`\sigma_i` *rises. So over a rectangle
   of* :math:`(h, \beta)` *it lies between two numbers* :math:`l_i \le u_i`: *in the first case its values at two
   corners, and else what numbers between which* :math:`\rho_i`, :math:`\sigma_i` *and* :math:`\rho_i / \sigma_i`
   *lie over the side of* :math:`\beta` *give with the two ends of the side of* :math:`h`. *And*

   .. math::

       S \ge \sum_i w_i \left[ \max \left( 0, \; l_i - p_i, \; p_i - u_i \right) \right]^2 .

2. *Over a rectangle with the middle* :math:`c` *and half the sides* :math:`d_1` *and*
   :math:`d_2`, *on which the second derivatives of* :math:`S` *are at least* :math:`A_1` *(by*
   :math:`h`) *and* :math:`A_2` *(by* :math:`\beta`) *and the mixed one at most* :math:`B` *in size,*

   .. math::

       S \ge S(c) - |S_h| d_1 - |S_\beta| d_2
       - \tfrac 12 A_1^- d_1^2 - \tfrac 12 A_2^- d_2^2
       - \left( B - \sqrt{A_1^+ A_2^+} \right)^+ d_1 d_2 ,

   *with the slopes at* :math:`c`, :math:`v^+ = \max(v, 0)` *and* :math:`v^- = \max(-v, 0)`. *So it is with any*
   :math:`c` *of it that is no further than* :math:`d_1` *and* :math:`d_2` *from the others.*
3. *Let rectangles of* :math:`(h, \beta)`, *and for both large of* :math:`m` *and*
   :math:`\beta`, *cover all members, and let* :math:`S` *be at least* :math:`f` *on each,
   by 1 or 2. Then no member has an* :math:`S` *below* :math:`f`, *and a member within*
   :math:`\varepsilon` *of* :math:`f` *is within* :math:`\varepsilon` *of the best there is. Let them cover all but
   a part* :math:`K`. *If* :math:`K` *is a closed and bounded rectangle of* :math:`h \ge 0` *and* :math:`\beta \ge 0`, *and holds a member with an*
   :math:`S` *of at most* :math:`f`, *and no more than that of any limit in* :math:`K`, *there is a best answer, and one is in* :math:`K`.
   *(The limits in* :math:`K` *are its points with* :math:`h` *or* :math:`\beta` *at 0. There are none if both are above 0 in it.)
   If a limit has an* :math:`S` *below* :math:`f`, *and every member in* :math:`K` *is above it, there is no best answer.*
4. *Let* :math:`K` *reach* :math:`h = 0`, *with the second derivatives on it at least* :math:`A_1` *and* :math:`A_2 > 0` *and
   the mixed one at most* :math:`B` *in size. At a member* :math:`(h, \beta)` *in it with*

   .. math::

       \tfrac 12 A_1 h^2 - |S_h| h - \frac{\left( |S_\beta| + B h \right)^2}{2 A_2} > 0

   :math:`S` *is below that of every limit in* :math:`K` *with* :math:`h = 0`. *With* :math:`\beta` *held the last term
   falls away. The same holds with* :math:`h` *and* :math:`\beta` *changed about.*

*Proof.* *1.* Write :math:`r = \rho_i \le \sigma_i = t`. The slope of :math:`\log F_i` in
:math:`h` is :math:`r / (e^{h r} - 1) - t / (e^{h t} - 1) \ge 0`, as
:math:`v / (e^{h v} - 1)` falls in :math:`v`. With :math:`E = h t` and :math:`q = r / t \le 1` is
:math:`F_i = (1 - e^{-E q}) / (1 - e^{-E})`, which rises with :math:`q`, and with :math:`E` by
what was just said. :math:`\rho_i / \sigma_i = (e^{\beta x_i} - e^{\beta a_i}) / (e^{\beta b_i} -
e^{\beta a_i})` is the chance of failure by :math:`x_i` of a density :math:`\propto e^{\beta x}` on
the window, which moves to later ages as :math:`\beta` rises. If :math:`a_i = A`,
:math:`\rho_i` is the same with :math:`P` for :math:`b_i`, and falls, and :math:`\sigma_i` is one over the
same with :math:`P` for :math:`x_i` and rises. :math:`F_i = (1 - e^{-h r}) / (1 - e^{-h t})` rises
with :math:`r` and falls with :math:`t`. (With another start :math:`\rho_i` can rise and then fall, and the
highest chance be at no corner. With the first start 1 and the last age 10 the chance by age 6 from age 4, without an end,
is 0.410, 0.487 and 0.455 at :math:`\beta = 0`, 1 and 2 and :math:`h = 3`, :math:`e^{\beta x}` being :math:`x^\beta` of the ages.)

*2.* By Taylor's formula with the remainder in the second derivative :math:`S` is at least
:math:`S(c) - |S_h| d_1 - |S_\beta| d_2 + \frac 12 (A_1 e_1^2 + A_2 e_2^2 - 2 B |e_1 e_2|)` at a
distance :math:`|e_1| \le d_1`, :math:`|e_2| \le d_2` from :math:`c`, and :math:`A_1^+ e_1^2 +
A_2^+ e_2^2 \ge 2 \sqrt{A_1^+ A_2^+} |e_1 e_2|`.

*3.* Every member is in some rectangle. In the second case :math:`S` is continuous on :math:`K` and has a lowest value
there, at most :math:`f`. If that is at a limit the member named is as low, and so the lowest. In the third every member is above a limit, which members come as near to as one likes.

*4.* By Taylor's formula from the member to a limit :math:`(0, \beta + e)` in :math:`K` the second is higher by at least
:math:`-|S_h| h - |S_\beta| |e| + \frac 12 A_1 h^2 - B h |e| + \frac 12 A_2 e^2`, and
:math:`\frac 12 A_2 e^2 - (|S_\beta| + B h) |e|` is at least the last term. :math:`\blacksquare`

(The same holds from a point of :math:`K` with :math:`\beta = 0`, which is itself a limit: there only :math:`e \ge 0` counts, and where :math:`S_\beta > 0`, :math:`-S_\beta` takes the place of :math:`|S_\beta|`. When every member in :math:`K` is above a limit, as the last sentence of 3 asks, is in Theorem 36c, 1.)

**Theorem 36a.** (The ranges.) *Let* :math:`\kappa(t) = \log \{(1 - e^{-t}) / t\}` *for* :math:`t > 0`, *and* :math:`\kappa(0) = 0`.

1. *The slope of* :math:`\kappa` *is* :math:`\kappa'(t) = 1 / (e^t - 1) - 1 / t`, *and the slope of that is*
   :math:`\kappa''(t) = 1 / t^2 - 1 / \{4 \sinh^2(t / 2)\}`; *at 0 they are* :math:`-\frac 12` *and* :math:`\frac 1{12}`. *For*
   :math:`t \ge 0` :math:`\kappa` *falls from 0*, :math:`\kappa'` *rises from* :math:`-\frac 12` *to 0*, :math:`\kappa''` *falls from*
   :math:`\frac 1{12}` *to 0*, :math:`t \kappa'(t)` *falls from 0 to -1, and* :math:`t^2 \kappa''(t)` *rises from 0 to 1.*
2. (Part by part.) *Let* :math:`u < v` *be two ages, or ends of a window, with* :math:`A \le u` *and* :math:`u, A \ge -\infty`, *and*

   .. math::

       r(\beta) = \frac{e^{\beta v} - e^{\beta u}}{e^{\beta P} - e^{\beta A}} .

   *With* :math:`u = a_i` *it is* :math:`\rho_i` *for* :math:`v = x_i` *and* :math:`\sigma_i` *for* :math:`v = b_i`. *Let*
   :math:`0 \le \beta_0 \le \beta \le \beta_1 \le \infty` *with* :math:`0 < \beta < \infty`, *and* :math:`g_\beta(d) = 1 - e^{-\beta d}`,
   *which is 1 for* :math:`d = \infty`, *at* :math:`\beta = 0` *too, and for* :math:`\beta = \infty`. *Then*

   .. math::

       \min_{k = 0, 1} e^{\beta_k (v - P)} \; \frac{g_{\beta_0}(v - u)}{g_{\beta_1}(P - A)} \; \le \; r(\beta) \; \le \;
       \max_{k = 0, 1} e^{\beta_k (v - P)} \; \frac{g_{\beta_1}(v - u)}{g_{\beta_0}(P - A)} .

   *At* :math:`\beta_1 = \infty` :math:`e^{\beta_1 (v - P)}` *is 0, 1 or infinite, as* :math:`v` *is before, at or after* :math:`P`; *and where*
   :math:`\beta_0 = 0` *and* :math:`A` *is finite the upper number is infinite.*
3. (By the slope.) *The slope of* :math:`\log r` *in* :math:`\beta` *is, for a finite* :math:`A`,

   .. math::

       s(\beta) = v - P + (v - u) \, \kappa'(\beta (v - u)) - (P - A) \, \kappa'(\beta (P - A)) .

   *For* :math:`A = -\infty` *and a finite* :math:`u` *the last term is* :math:`+ 1 / \beta`, *and for* :math:`u = A = -\infty` *is*
   :math:`s = v - P`. *It lies between the numbers* :math:`s_0 \le s_1` *that come of putting* :math:`\beta_0` *for* :math:`\beta` *in the
   second term and* :math:`\beta_1` *in the last one for* :math:`s_0`, *and the other way round for* :math:`s_1` *(at infinity* :math:`\kappa'` *and* :math:`1 / \beta` *are 0);
   and for* :math:`u = A` *and* :math:`v = P` *it is 0. So for* :math:`\beta_1 < \infty`

   .. math::

       r(\beta_0) \, e^{\min(s_0, 0) (\beta_1 - \beta_0)} \; \le \; r(\beta) \; \le \; r(\beta_0) \, e^{\max(s_1, 0) (\beta_1 - \beta_0)} ,

   *where* :math:`r(0)` *is the limit:* :math:`(v - u) / (P - A)` *for a finite* :math:`A`, *and for* :math:`A = -\infty` *1 if* :math:`u = -\infty` *and 0 if
   not. (In this last case* :math:`s_1` *is infinite, and there is no upper number.) So the narrower of the two ranges holds, of 2 and of 3. For*
   :math:`u = A` :math:`r` *falls if* :math:`v \le P` *and rises if* :math:`v \ge P`, *and lies between its values at the two ends of the side.*
4. (The chance.) *Over a rectangle* :math:`h_0 \le h \le h_1`, :math:`\beta_0 \le \beta \le \beta_1`, *the sides of which may be 0 and infinite, let*
   :math:`\rho_i` *lie between* :math:`\rho^- \ge 0` *and* :math:`\rho^+`, *and* :math:`\sigma_i` *between* :math:`\sigma^- \ge 0` *and* :math:`\sigma^+`. *Let* :math:`q^-` *and*
   :math:`q^+` *be* :math:`\rho_i / \sigma_i` *at* :math:`\beta_1` *(0 at infinity) and at* :math:`\beta_0` *(at 0 its limit,* :math:`(x_i - a_i) / (b_i - a_i)`, *or 1 without a start), and* :math:`G(E, q) = (1 - e^{-E q}) / (1 - e^{-E})`, *with*
   :math:`G(0, q) = q` *and* :math:`G(\infty, q) = 1`. *Then*

   .. math::

       \max \left\{ G(h_0 \sigma^-, q^-) , \; \frac{1 - e^{-h_0 \rho^-}}{1 - e^{-h_0 \sigma^+}} \right\} \; \le \; F_i \; \le \;
       \min \left\{ G(h_1 \sigma^+, q^+) , \; \frac{1 - e^{-h_1 \rho^+}}{1 - e^{-h_1 \sigma^-}} , \; 1 \right\} .

   *For* :math:`h_0 = 0` *the fraction on the left is* :math:`\rho^- / \sigma^+`, *and that on the right does not count where* :math:`h_1` *or* :math:`\rho^+` *is infinite, or*
   :math:`\sigma^-` *is 0. Without an end is* :math:`1 - e^{-h_0 \rho^-} \le F_i \le 1 - e^{-h_1 \rho^+}`.
5. (Steep laws.) *Let* :math:`H(y) = e^{\beta (y - m)}` *with* :math:`-\infty \le m_0 \le m \le m_1` *and* :math:`0 < \beta_0 \le \beta \le \beta_1 \le \infty`. *Then*
   :math:`H(v)` *is at least* :math:`H^- = e^{\beta_0 (v - m_1)}` *if* :math:`v \ge m_1`, *and else* :math:`H^- = e^{\beta_1 (v - m_1)}`, *and at most*
   :math:`H^+ = e^{\beta_1 (v - m_0)}` *if* :math:`v > m_0`, *and else* :math:`H^+ = e^{\beta_0 (v - m_0)}`; *and* :math:`H(v) - H(u)` *lies between*
   :math:`H^- g_{\beta_0}(v - u)` *and* :math:`H^+ g_{\beta_1}(v - u)`. *With such numbers* :math:`D^\pm` *for* :math:`H(x_i) - H(a_i)`, :math:`C^\pm` *for*
   :math:`H(b_i) - H(x_i)` *and* :math:`E^\pm` *for* :math:`H(b_i) - H(a_i)` *is*

   .. math::

       \max \left\{ \frac{1 - e^{-D^-}}{1 - e^{-D^- - C^+}} , \; G(E^-, q^-) \right\} \; \le \; F_i \; \le \;
       \min \left\{ \frac{1 - e^{-D^+}}{1 - e^{-D^+ - C^-}} , \; G(E^+, q^+) \right\} ,

   *and without an end* :math:`1 - e^{-D^-} \le F_i \le 1 - e^{-D^+}`.

*So for every rectangle there are numbers* :math:`l_i` *and* :math:`u_i`, *worked out from its sides, the ages and the windows alone, with which the bound of Theorem 36, 1
holds: those of 4 with the ranges of 2 and 3, or for* :math:`a_i = A` *and* :math:`b_i \ge P` *the values of* :math:`F_i` *at two corners, and for steep laws those of 5.*

*Proof.* *1.* The slope of :math:`\log (1 - e^{-t})` is :math:`1 / (e^t - 1)`, and the slope of that is :math:`-e^t / (e^t - 1)^2 = -1 / \{4 \sinh^2(t / 2)\}`.
Next to 0 is :math:`\kappa(t) = -\frac t2 + \frac{t^2}{24} + O(t^4)`, so that the numbers at 0 are the limits, and the slopes there. Let :math:`t > 0` and
:math:`s = t / 2`. As :math:`\sinh s > s` is :math:`\kappa'' > 0`. So :math:`\kappa'` rises; it goes to 0 at infinity, so that it is below 0, and :math:`\kappa` falls. The slope of
:math:`\kappa''` is :math:`(s^3 \cosh s - \sinh^3 s) / (4 s^3 \sinh^3 s) < 0`: with :math:`w = (\cosh s)^{1/3}` the slope of :math:`w^{-1} \sinh s - s`, which is 0 at 0, is
:math:`(w^2 - 1)^2 (2 w^2 + 1) / (3 w^4) > 0`. And :math:`t \kappa'(t) = t / (e^t - 1) - 1` and :math:`t^2 \kappa''(t) = 1 - (s / \sinh s)^2`, where :math:`(e^t - 1) / t` and
:math:`\sinh(s) / s` rise from 1 to infinity, as the terms of their series do.

*2.* :math:`r(\beta) = e^{\beta (v - P)} g_\beta(v - u) / g_\beta(P - A)`. As :math:`\beta` rises the first factor rises or falls, by the sign of :math:`v - P`, and
:math:`g_\beta` rises.

*3.* For :math:`0 < d < \infty` is :math:`g_\beta(d) = \beta d \, e^{\kappa(\beta d)}`. So for a finite :math:`A`

.. math::

    \log r(\beta) = \beta (v - P) + \kappa(\beta (v - u)) - \kappa(\beta (P - A)) + \log \frac{v - u}{P - A} ,

at :math:`\beta = 0` too; for :math:`A = -\infty < u` the last two terms are :math:`\log \beta + \log (v - u)`, and for :math:`u = A = -\infty` is :math:`\log r = \beta (v - P)`.
This gives the slopes, and by 1 each term of :math:`s` lies between its values at the two ends of the side. For :math:`u = A` and :math:`v = P` is :math:`r = 1`. :math:`r` is
continuous down to :math:`\beta = 0`, and where :math:`r(\beta_0) > 0` is :math:`\log r(\beta) - \log r(\beta_0) = s(t) (\beta - \beta_0)` with a :math:`t` between them: at least
:math:`\min(s_0, 0) (\beta_1 - \beta_0)`, and at most :math:`\max(s_1, 0) (\beta_1 - \beta_0)`. Where :math:`r(\beta_0) = 0` the lower number is 0. The last sentence is from the proof
of Theorem 36, 1.

*4.* By Theorem 36, 1 :math:`F_i = G(h \sigma_i, \rho_i / \sigma_i)` rises with both, and :math:`q^- \le \rho_i / \sigma_i \le q^+`. And :math:`F_i` rises with :math:`h`, and is at
:math:`h_0` and at :math:`h_1` a fraction that rises with :math:`\rho_i` and falls as :math:`\sigma_i` rises. For :math:`h_0 = 0` is :math:`\rho^- / \sigma^+ \le \rho_i / \sigma_i`
for each :math:`\beta` of the side, and so :math:`\le q^-`. No chance is above 1.

*5.* :math:`\beta (v - m)` is least at :math:`m = m_1`, with the :math:`\beta` that its sign asks for, and greatest at :math:`m_0`; and :math:`H(v) - H(u) = H(v) \, g_\beta(v - u)`.
With :math:`D`, :math:`C` and :math:`E` for the three hazards is :math:`F_i = (1 - e^{-D}) / (1 - e^{-D - C})`, which rises with :math:`D` and falls as :math:`C` rises, and
:math:`F_i = G(E, \rho_i / \sigma_i)`. :math:`\blacksquare`

(The package works with the logs of these numbers, and measures the ages from the last one in units of their range, and :math:`\beta` in one over it, which changes
none of them. It also takes the numbers :math:`r(\beta_0)` and :math:`r(\beta_1)` into each range, which lie in it as they are. Next to 0 it has two short forms:
:math:`q \{1 + (E - E q) / 2\}` for :math:`G(E, q)` where :math:`E < 10^{-8}`, which is at most :math:`\frac 14 q E^2` away from it, and :math:`-\frac t2 + \frac 1{24} t^2` for :math:`\kappa(t)` where
:math:`t < 10^{-5}`, which is above it by less than :math:`10^{-23}`. What these leave out, and the series for :math:`\kappa'` and :math:`\kappa''` where :math:`t < \frac 14`, which are right to 16 digits, is
no more in the bounds than the rounding is.)

**Theorem 36b.** (The second derivatives.) *Let the points be as in Theorem 36, and* :math:`\kappa`, :math:`\kappa'` *and* :math:`\kappa''` *as in Theorem 36a. Write*
:math:`F`, :math:`\rho`, :math:`\sigma`, :math:`x`, :math:`a`, :math:`b`, :math:`p` *and* :math:`w` *for those of a point* :math:`i`, *and* :math:`u = h \rho` *and*
:math:`v = h \sigma`. *An index* :math:`h` *or* :math:`\beta` *stands for the slope in it, and two for a second derivative.*

1. (A point.) *Let* :math:`R'` *and* :math:`R''` *be the first and the second slope of* :math:`\log \rho` *in* :math:`\beta` *(the first is that of Theorem 36a, 3). For a finite* :math:`A` *is*

   .. math::

       R' = x - P + (x - a) \, \kappa'(\beta (x - a)) - (P - A) \, \kappa'(\beta (P - A)) , \qquad
       R'' = (x - a)^2 \kappa''(\beta (x - a)) - (P - A)^2 \kappa''(\beta (P - A)) .

   *For* :math:`A = -\infty` *the last terms are* :math:`+ 1 / \beta` *and* :math:`- 1 / \beta^2` *if the point has a start, and if not is* :math:`R' = x - P` *and* :math:`R'' = 0`.
   *Those of* :math:`\log \sigma`, :math:`T'` *and* :math:`T''`, *are the same with* :math:`b` *for* :math:`x`. *Without an end is*

   .. math::

       F_h = \rho \, e^{-u} , \quad F_\beta = u e^{-u} \, R' , \quad F_{hh} = -\rho^2 e^{-u} , \quad
       F_{h \beta} = \rho \, e^{-u} \, R' (1 - u) , \quad F_{\beta \beta} = u e^{-u} \left\{ R'' + R'^2 (1 - u) \right\} .

   *With an end is* :math:`F = e^L` *with* :math:`L = \kappa(u) - \kappa(v) + \log (\rho / \sigma)`, *and*

   .. math::

       F_h = F L_h , \quad F_\beta = F L_\beta , \quad F_{hh} = F (L_{hh} + L_h^2) , \quad
       F_{h \beta} = F (L_{h \beta} + L_h L_\beta) , \quad F_{\beta \beta} = F (L_{\beta \beta} + L_\beta^2) .

   *Each slope of* :math:`L` *is the number below less the same one with* :math:`\sigma`, :math:`v`, :math:`T'` *and* :math:`T''` *for* :math:`\rho`, :math:`u`, :math:`R'`
   *and* :math:`R''`:

   .. math::

       L_h : \; & \rho \, \kappa'(u) , \qquad L_\beta : \; u \kappa'(u) \, R' + R' , \qquad L_{hh} : \; \rho^2 \kappa''(u) , \qquad
       L_{h \beta} : \; R' \left\{ \rho \, \kappa'(u) + h \, \rho^2 \kappa''(u) \right\} , \\
       L_{\beta \beta} : \; & u \kappa'(u) \left( R'^2 + R'' \right) + u^2 \kappa''(u) \, R'^2 + R'' .

   *For a point with a start where* :math:`A = -\infty` *the slopes of* :math:`\rho` *itself are, for* :math:`k = 1` *and 2,*

   .. math::

       \rho^{(k)} = (x - P)^k e^{\beta (x - P)} - (a - P)^k e^{\beta (a - P)} ,

   *and those of* :math:`\sigma` *the same with* :math:`b` *for* :math:`x`. *By them is, without an end,*

   .. math::

       F_\beta = h \rho^{(1)} e^{-u} , \qquad F_{h \beta} = \rho^{(1)} e^{-u} (1 - u) , \qquad
       F_{\beta \beta} = \left\{ h \rho^{(2)} - (h \rho^{(1)})^2 \right\} e^{-u} ,

   *and with one the slopes of* :math:`L` *are also such differences of these numbers, where* :math:`l' = x - P + (x - a) \, \kappa'(\beta (x - a))` *and*
   :math:`l'' = (x - a)^2 \kappa''(\beta (x - a))`, *in those of* :math:`\sigma` *with* :math:`b` *for* :math:`x`:

   .. math::

       L_\beta : \; \kappa'(u) \, h \rho^{(1)} + l' , \qquad L_{h \beta} : \; \rho^{(1)} \left\{ \kappa'(u) + u \, \kappa''(u) \right\} , \qquad
       L_{\beta \beta} : \; \kappa''(u) \, (h \rho^{(1)})^2 + \kappa'(u) \, h \rho^{(2)} + l'' .

   *All this holds for* :math:`h \ge 0` *and* :math:`\beta \ge 0`, *at 0 with the limits that* :math:`\rho`, :math:`\sigma`, :math:`\rho / \sigma` *and* :math:`F` *have there; but what has* :math:`1 / \beta`
   *in it, by* :math:`R'`, :math:`R''`, :math:`T'` *or* :math:`T''`, *only for* :math:`\beta > 0`.

2. (The sum.) *With the sums over the points is*

   .. math::

       S_h &= 2 \sum w (F - p) F_h , \qquad S_\beta = 2 \sum w (F - p) F_\beta , \qquad
       S_{hh} = 2 \sum w \left\{ F_h^2 + (F - p) F_{hh} \right\} , \\
       S_{h \beta} &= 2 \sum w \left\{ F_h F_\beta + (F - p) F_{h \beta} \right\} , \qquad
       S_{\beta \beta} = 2 \sum w \left\{ F_\beta^2 + (F - p) F_{\beta \beta} \right\} .

3. (Over a rectangle.) *Let* :math:`0 \le h_0 \le h \le h_1` *and* :math:`0 \le \beta_0 \le \beta \le \beta_1` *with* :math:`h_1` *and* :math:`\beta_1` *finite and above 0, and for each
   point let* :math:`\rho`, :math:`\sigma` *and* :math:`F` *lie between* :math:`\rho^- \ge 0` *and* :math:`\rho^+`, :math:`\sigma^- \ge 0` *and* :math:`\sigma^+`, *and* :math:`F^-`
   *and* :math:`F^+` *for all members in it, as they do with the numbers of Theorem 36a. Then each factor of 1 lies between two ends:* :math:`h`, :math:`\rho`, :math:`\sigma` *and*
   :math:`F` *between these, and*

   - :math:`u`, :math:`1 - u`, :math:`e^{-u}`, :math:`\kappa'(u)`, :math:`\kappa''(u)`, :math:`u \kappa'(u)` *and* :math:`u^2 \kappa''(u)` *between their values at* :math:`u = h_0 \rho^-` *and*
     :math:`u = h_1 \rho^+`, *and* :math:`u e^{-u}` *as the product of* :math:`u` *and* :math:`e^{-u}`, *but at most* :math:`1 / e`;
   - :math:`\rho \, \kappa'(h \rho)` *between* :math:`\rho^+ \kappa'(h_0 \rho^+)` *and* :math:`\rho^- \kappa'(h_1 \rho^-)`, *and* :math:`\rho^2 \kappa''(h \rho)` *between*
     :math:`(\rho^-)^2 \kappa''(h_1 \rho^-)` *and* :math:`(\rho^+)^2 \kappa''(h_0 \rho^+)`; *all this also with* :math:`\sigma` *for* :math:`\rho`;
   - *each term of* :math:`R'`, :math:`R''`, :math:`T'`, :math:`T''`, :math:`l'`, :math:`l''`, :math:`\rho^{(k)}` *and* :math:`\sigma^{(k)}` *between its values at* :math:`\beta_0` *and*
     :math:`\beta_1`, *where* :math:`1 / \beta` *and* :math:`1 / \beta^2` *have no upper end if* :math:`\beta_0 = 0`. *(For* :math:`a = A > -\infty` *and* :math:`x = P` *is* :math:`\rho = 1`,
     *and* :math:`R' = R'' = 0`, *and so it is with* :math:`\sigma`, :math:`T'` *and* :math:`T''` *for* :math:`b = P`.)

   *Put these together by 1 and 2: the range of a sum, or of a difference, is from the least to the greatest that the ends of its parts give; that of a product from the least to the
   greatest of the four products of an end of the one factor and an end of the other, with 0 for 0 times infinity; and that of a square from the lesser to the greater of the squares
   of the two ends, or from 0 if 0 lies between them. Where 1 gives a slope of* :math:`F` *in two ways, take of the two ranges the greater lower end and the lesser upper one.*

   *Then each slope of* :math:`F` *and of* :math:`S` *lies in its range over the whole rectangle, also where* :math:`h` *or* :math:`\beta` *is 0. So the lower end of that of* :math:`S_{hh}`, *the
   lower end of that of* :math:`S_{\beta \beta}`, *and the greater size of the two ends of that of* :math:`S_{h \beta}`, *where they are finite, are numbers* :math:`A_1`, :math:`A_2` *and* :math:`B`
   *as Theorem 36, 2 and 4, asks for.*

*Proof.* *1.* :math:`\log \rho` and :math:`\log \sigma` are in the proof of Theorem 36a, 3, with :math:`x` and with :math:`b` for its :math:`v`, and :math:`a` for its :math:`u`. That gives :math:`R'`, :math:`R''`,
:math:`T'` and :math:`T''`. And for a point with a start where :math:`A = -\infty` is :math:`\rho = e^{\beta (x - P)} - e^{\beta (a - P)}`, which has the slopes :math:`\rho^{(k)}`. Without an end is :math:`F = 1 - e^{-u}`, where :math:`u` has the slope
:math:`\rho` in :math:`h`, and in :math:`\beta` the slope :math:`u R' = h \rho^{(1)}`, which has itself the slope :math:`u (R'^2 + R'') = h \rho^{(2)}`. With an end is
:math:`F = (1 - e^{-u}) / (1 - e^{-v}) = (\rho / \sigma) \, e^{\kappa(u) - \kappa(v)}`, as :math:`1 - e^{-t} = t \, e^{\kappa(t)}`, and the slopes of :math:`\log (\rho / \sigma) = \log \rho - \log \sigma` in :math:`\beta` are
:math:`R' - T'` and :math:`R'' - T''`. In these the terms with :math:`P - A`, and those with :math:`1 / \beta`, fall out, which leaves the differences of the :math:`l'` and of the :math:`l''`, for :math:`\beta = 0` too. The rest is the chain
rule. As :math:`\kappa` has its slopes at 0 as well, all of it holds for :math:`h = 0`, and for :math:`\beta = 0` where no :math:`1 / \beta` stands.

*2.* This is the chain rule once more.

*3.* By Theorem 36a, 1 :math:`\kappa'(t)` and :math:`t^2 \kappa''(t)` rise for :math:`t \ge 0`, and :math:`\kappa''(t)` and :math:`t \kappa'(t)` fall. So with :math:`h` held :math:`\rho \, \kappa'(h \rho)
= u \kappa'(u) / h` falls in :math:`\rho`, and with :math:`\rho` held it rises with :math:`h`; and :math:`\rho^2 \kappa''(h \rho) = u^2 \kappa''(u) / h^2` goes the other way in both. (For :math:`h = 0` they are
:math:`-\frac 12 \rho` and :math:`\frac 1{12} \rho^2`.) :math:`u e^{-u}` is highest at :math:`u = 1`. And :math:`t^k e^{\beta t}` rises in :math:`\beta` or falls, by the signs of :math:`t` and :math:`t^k`.
So each factor lies between its two ends. If two numbers lie in two ranges, their sum, their difference and their product, and the square of one, lie in the range that the rules give: a product is least, and
greatest, at an end of the one factor whatever the other is, and so at an end of both. So for a member in the rectangle, with :math:`h` and :math:`\beta` above 0, each slope of :math:`F` lies in its range, and in
both where there are two, and by 2 each slope of :math:`S`. A point of the rectangle with :math:`h = 0` or :math:`\beta = 0` is the limit of members in it, as :math:`h_1` and :math:`\beta_1` are above 0. There
:math:`F` and its slopes are continuous, by 1, and a range holds its ends. :math:`\blacksquare`

(The slopes of :math:`\log \rho` have no bound next to :math:`\beta = 0` for a point with a start where :math:`A = -\infty`, and those of :math:`\rho` itself have one: that is what the second way is for. The
package leaves it out where :math:`e^{\beta b}` could be past the numbers of the computer. Where :math:`\beta` is
held, as for the Exponential and the Rayleigh, is :math:`\beta_0 = \beta_1`, and :math:`S_{hh}` alone counts. A chance that is below :math:`10^{-308}` over a whole rectangle can be 0 to the computer,
and is then taken to be 0 all over it, with no slopes: that changes :math:`S` by less than :math:`3 \cdot 10^{-308}` for each unit of weight.)

**Theorem 36c.** (What the limits settle.) *Let the points be as in Theorem 36, and the limits those of Theorem 35.*

1. (No best answer.) *Let a limit* :math:`(h^*, 0)` *lie in a closed and bounded rectangle* :math:`K` *of* :math:`h \ge 0` *and* :math:`\beta \ge 0`, *in which no* :math:`h` *is
   further than* :math:`d` *from* :math:`h^*`, *and no* :math:`\beta` *above* :math:`t`. *Let* :math:`A_1`, :math:`A_2` *and* :math:`B` *be bounds of the second derivatives on* :math:`K` *as in
   Theorem 36, 2, and* :math:`S_h` *and* :math:`S_\beta` *the slopes at the limit. Let one of these hold:*

   .. math::

       S_\beta > B d + \tfrac 12 A_2^- t , \qquad \text{or} \qquad
       A_2 > 0 , \quad A_1 A_2 \ge B^2 , \quad S_\beta > 0 \quad \text{and} \quad 2 A_2 |S_h| < B S_\beta .

   *(The last is not asked for if* :math:`B = 0`, *nor if* :math:`h^* = 0` *and* :math:`S_h \ge 0`.) *Then every member in* :math:`K` *has an* :math:`S` *above that of some limit in* :math:`K`.
   *If besides* :math:`S` *is at least* :math:`f` *at every member outside* :math:`K`, *with an* :math:`f` *above* :math:`S(h^*, 0)`, *there is no best answer. The same holds for a limit*
   :math:`(0, \beta^*)`, *with* :math:`h` *and* :math:`\beta` *changed about. With* :math:`\beta` *held, for the limit* :math:`h = 0` *and a* :math:`K` *that goes up to* :math:`h = t`, *it is enough that*
   :math:`S_h > 0` *there, and that* :math:`A_1 > 0` *or* :math:`S_h > \frac 12 A_1^- t`.
2. (There is a best answer.) *Let* :math:`s` *be a number that the* :math:`S` *of some member is not above, and let it be at most*

   - *the* :math:`S` *of the step at each age of a point that has there the mean of the plotted chances at that age, by their weights;*
   - *for the power laws, the bound of Theorem 36, 1 over each of some ranges of* :math:`\beta` *that cover* :math:`0 \le \beta < \infty`. *Over a range* :math:`F_i` *lies between its values at the two
     ends, where it is* :math:`(x_i - a_i) / (b_i - a_i)` *at* :math:`\beta = 0`, *or 1 without a start, and 0 at* :math:`\beta = \infty`; *and it is 0 without an end;*
   - *if some point has a start, that bound over each of some ranges of* :math:`\lambda` *that cover* :math:`0 \le \lambda < \infty`, *for the even hazards, with the chance 1 for every point without a
     start. Here* :math:`F_i` *is* :math:`(x_i - a_i) / (b_i - a_i)` *at* :math:`\lambda = 0`, *or 0 without an end, and 1 at* :math:`\lambda = \infty`;
   - *if some point has no start, that bound over each of some ranges of* :math:`h` *that cover* :math:`0 \le h < \infty`, *with the chance* :math:`1 - e^{-h}` *for the points with neither a start nor an end, 1
     for those without a start that have an end, and for the others the one of the even hazard at* :math:`\lambda = 0`.

   *Then the* :math:`S` *of every limit is at least* :math:`s`, *and there is a best answer. With* :math:`\beta` *held it is enough that the* :math:`S` *of the member is not above that of either of the two limits.*
3. (A step through every point.) *For the laws of part 1 of Theorem 35 let the plotted chances be 0 at the points before some age, 1 at those after it, and one number at those at it, and let there be a point at it,
   and one at another age. Then* :math:`S` *is above 0 at every member, and members come as near to 0 as one likes. So there is no best answer.*

*For a GumbelLEV 1 and 2 are meant of the points with the ages turned round and* :math:`1 - p_i` *for* :math:`p_i`. *And points of one age in one window can be taken together before, as one with
their weights added and the mean of their plotted chances by these: that takes the same number off every* :math:`S`.

*Proof.* *1.* A member :math:`(h, \beta)` in :math:`K` has :math:`0 < \beta \le t`. Write :math:`e = |h - h^*| \le d`. The mixed derivative is at most :math:`B` in size, so at :math:`(h, 0)` the slope in
:math:`\beta` is at least :math:`S_\beta - B e`, and by Taylor's formula :math:`S(h, \beta) - S(h, 0)` is at least :math:`\beta (S_\beta - B e + \frac 12 A_2 \beta)`. In the first case that is
above 0, and in the second too where :math:`B e < S_\beta`. Else :math:`B > 0` and :math:`e > 0`, and from the limit itself, again by Taylor's formula,

.. math::

    2 A_2 \{ S(h, \beta) - S(h^*, 0) \} &\ge 2 A_2 \left\{ S_\beta \beta - |S_h| e + \tfrac 12 (A_1 e^2 + A_2 \beta^2 - 2 B e \beta) \right\} \\
    &= (B S_\beta - 2 A_2 |S_h|) \, e + (A_1 A_2 - B^2) \, e^2 + \{ A_2 \beta - (B e - S_\beta) \}^2 + (B e - S_\beta) \, S_\beta > 0 .

(For :math:`h^* = 0` is :math:`h - h^* = e`, and if :math:`S_h \ge 0` its term can be left out.) So each member in :math:`K` is above the limit :math:`(h, 0)` or above :math:`(h^*, 0)`. Of the limits
:math:`(h, 0)` in :math:`K` one is the lowest. It is below every member in :math:`K`, and below every other one as :math:`S(h^*, 0) < f`. Members come as near to it as one likes, so none is the best. With
:math:`\beta` held is :math:`S(h) - S(0) \ge h (S_h + \frac 12 A_1 h)`.

*2.* Under the power law :math:`F_i` is :math:`\rho_i / \sigma_i`, which falls as :math:`\beta` rises (Theorem 36, 1). Under the even hazard it is :math:`G(E, q)` of Theorem 36a, 4 with :math:`E = \lambda (b_i - a_i)` and
:math:`q = (x_i - a_i) / (b_i - a_i)`, or :math:`1 - e^{-\lambda (x_i - a_i)}` without an end, and rises with :math:`\lambda`; and :math:`1 - e^{-h}` rises with :math:`h`. So over each range :math:`F_i` lies between its values
at the two ends, and the bound holds. That is every limit of Theorem 35. Of the steps at one age the mean has the least :math:`S`; a step at an age of no point, and the chance 0 or 1 at every age, is at the points one
at an age of a point with the chance 0 or 1 there. An even hazard with :math:`0 < \lambda < \infty` has the chance 1 for points without a start, and is in the third list, or is 1 at every age if no point has a
start. With :math:`\lambda = \infty` it is 1 at every age. With :math:`\lambda = 0` and some :math:`h < \infty` it is in the fourth list, or in the third if every point has a start; and with :math:`h = \infty` it is the law of
:math:`\lambda = 0` in the third, or 1 at every age. The power laws are in the second list. So a member is no worse than any limit, and Theorem 35 gives the rest.

*3.* At the point of another age the plotted chance is 0 or 1, and that of a member lies between them. The step is a limit, with :math:`S = 0`. So members come as near to 0 as one likes, and nearer than any one of them.
For the last sentence: with the mean :math:`\bar p` of plotted chances :math:`p_j` by the weights :math:`w_j` is :math:`\sum w_j (F - p_j)^2 = (F - \bar p)^2 \sum w_j + \sum w_j (p_j - \bar p)^2`, and the last sum is the same for all
laws. :math:`\blacksquare`

*The cover.* The sides of the rectangles may be 0 and infinite, and those that end at infinity
are bounded by 1. Where :math:`h` is above 1 and :math:`\beta` large, :math:`m` takes the place of
:math:`h`. A rectangle around the lowest law met, on which the second derivatives show :math:`S` to be convex, or
to rise from the side where a limit lies, is left out, and the others are
halved until each is done. So with the lowest law found goes whether it is a member or a limit,
that no other is as low, and how far the one found can be from the bottom. That a member is the best answer rests
on Theorem 36, 3 and 4. That there is none, as a limit is lower than every member, rests on Theorem 36c, 1, with
the numbers of Theorem 36b for the rectangle around it. Where a step passes through every point there is none by Theorem 36c, 3, and no look is made.
If the work allowed is used
up first, the answer is "not known". So it is where the lowest law is any other step,
as no such rectangle is known around it. It can be so too, whichever law is the lowest, where points without a
start stand beside others with one. Far out in :math:`h` and next to :math:`\beta = 0` the first fail at once and
the others can have any even hazard, so that 1 bounds :math:`S` there by the first points alone, however often the
rectangle is cut. If that bound is below the lowest :math:`S` met, the answer is "not known". It is also where a limit
is as low as the lowest member to the last digit, as the cuts would go on without end, and where the lowest member
has an :math:`h` past :math:`10^{150}`, whose square is past the numbers of the computer. Where :math:`\beta` is free, and two ages, or an age and an
end of its window, are nearer each other than :math:`10^{-10}` of the range of the ages, no look is made, and the answer is "not
known": a place between them, for a steep law, is then not well told by the numbers of the computer. (Ages that differ only in
their last digits, as 0.3 and 0.1 + 0.2 do there, are taken for one.)
It is also "not known" where the lowest law is a limit from which :math:`S` has no slope towards the members. So
it can be where one unit is watched from new and fails before the others come in, and those have both a start and an end. Its
cumulative hazard is then put at 1 by the count of the units at risk, and with :math:`\beta = 0` and :math:`h = 1` the slope of
:math:`F_i` in :math:`\beta` is :math:`\frac 12 (h - 1) (b_i - x_i) (x_i - a_i) / (b_i - a_i) = 0` for each of the others.

*Two laws that are nearly as near.* The lowest law met can be a member without it being shown that every other one is
above it: another is as low to nine digits, or :math:`S` hardly rises around it, or the look would take more than a quarter of
the work allowed. Then the rectangles are asked for less, that no law is below it by more than a millionth of its :math:`S` (or :math:`10^{-10}`), and that
there is a best answer is shown by the limits alone, by Theorem 36c, 2. The ranges of :math:`\beta`, of
:math:`\lambda` and of :math:`h` are halved until over each the bound is above the :math:`S` of the member, and the steps are
worked out. The fit then says that there is a best answer, by that theorem, and how far off it can be, by Theorem 36, 3.

**Theorem 36d.** (A best answer by the limits, for the laws of part 3.) *Let the law be a Normal, Logistic, LogNormal or LogLogistic, the points as in Theorem 35, and* :math:`s` *the* :math:`S` *of a
member. Call the points with neither a start nor an end free. Let* :math:`s` *be at most*

- *the* :math:`S` *of the step at each age of a point that has there the mean of the plotted chances at that age, by their weights;*
- *the* :math:`S` *of the tilt with* :math:`k = 0` *that gives the free points the mean of their plotted chances, by their weights;*
- *the bound of Theorem 36, 1 over each of some ranges of* :math:`k`, *with ends that can be infinite, or 0, but with no 0 inside, that cover every* :math:`k \ne 0`. *Over a range* :math:`F_w` *lies between its
  values at the two ends, where it is 1 at* :math:`k = -\infty` *and 0 at* :math:`k = \infty`; *that of a free point is 1 over a range below 0, and 0 over one above it.*

*Then there is a best answer.*

*Proof.* :math:`F_w` falls as :math:`k` rises (without an end or a start it can also stay), for a tilt as for :math:`\rho_i / \sigma_i`. So over a range with no 0 inside it lies between its values at the two
ends, and the bound holds for every tilt with :math:`k \ne 0`. Of those with :math:`k = 0` the one with the mean has the least :math:`S`. Of the steps at one age the mean has the least; a step at an age of no
point, and the chance 0 or 1 at every age, is at the points one at an age of a point with the chance 0 or 1 there. That is every limit, and Theorem 35 gives the rest. :math:`\blacksquare`

*For the laws of part 3* the fit is searched for, and only that there is a best answer is shown, by Theorem 36d: the ranges of :math:`k` are halved until every one
is further from the points than the fit is. (A LogNormal and a LogLogistic give an age of 0 the chance 0, and so does every limit of theirs: such points add the same to every :math:`S`, and are left out first.) That the fit is
the best answer is **not proven**.

*These are proofs by computation.* **Not proven:** a bound on their rounding.

An offset, and units seen through windows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Here the two come together. The cumulative hazard is :math:`H(x) = \{(x - \gamma)^+ / \alpha\}^\beta`, with :math:`y^+` for
:math:`\max(y, 0)`, and :math:`x_i`, :math:`a_i` and :math:`b_i` are ages, not their logs. Point :math:`i` has the plotted chance
:math:`p_i`, a weight :math:`w_i > 0`, a start :math:`a_i < x_i` (:math:`-\infty` if it has none, with :math:`H(-\infty) = 0`) and an
end :math:`b_i > x_i` (:math:`\infty` if it has none). (A point at the start or the end of its window has the chance 0 or 1 by every
law, and adds a fixed number to the sum.) The chance of failure by :math:`x_i`, given the window, is

.. math::

    F_i = \frac{1 - e^{-D_i}}{1 - e^{-C_i}} , \qquad D_i = H(x_i) - H(a_i) , \quad C_i = H(b_i) - H(a_i) ,

and :math:`1 - e^{-D_i}` without an end. Let :math:`E` be the first age by which a unit is known to have failed: the offset has to be
below it. A unit whose window has an end is known to have failed by that end, so each finite :math:`b_i` is at least :math:`E`. Let
:math:`m` be the last of the :math:`x_i` and of the finite :math:`b_i`, and let some :math:`x_i` be after :math:`E`. The *place* of an
age :math:`y \le m` is

.. math::

    u(y) = \frac{m - y}{m - E} \ge 0 , \qquad u(-\infty) = \infty , \qquad u_i = u(x_i) ,

so that it is 1 at :math:`E`, and larger at an earlier age. For :math:`0 \le s \le 1` and places :math:`u \le u'` let

.. math::

    N(u, u') = \int_u^{u'} \frac{dt}{1 - s t} \quad \text{where } s u' < 1 , \quad \text{and } \infty \text{ elsewhere.}

One of the points with :math:`x_k > E` is *the pivot* :math:`k`. Write :math:`v = u_k < 1`, and for :math:`\lambda > 0`

.. math::

    e(y) = e^{-\lambda N(v, u(y))} \quad \text{for } u(y) \ge v , \qquad e(y) = e^{\lambda N(u(y), v)} \quad \text{for } u(y) < v .

So :math:`e(x_k) = 1`, and :math:`e(y) = 0` where :math:`s u(y) \ge 1`. A start :math:`a_i` is *passed* at :math:`s` if
:math:`s u(a_i) \ge 1`, as one at :math:`-\infty` always is, and else *ahead*; and an age :math:`x_i` is *reached* if :math:`s u_i \ge 1`.
An age that is reached has a start that is passed. For :math:`h \ge 0` let

.. math::

    \rho_i = \frac{e(x_i) - e(a_i)}{1 - e(a_k)} , \qquad \sigma_i = \frac{e(b_i) - e(a_i)}{1 - e(a_k)} , \qquad
    F_i(h, \lambda, s) = \frac{1 - e^{-h \rho_i}}{1 - e^{-h \sigma_i}} ,

without an end :math:`F_i = 1 - e^{-h \rho_i}`, for :math:`h = 0` and an end :math:`F_i = \rho_i / \sigma_i`, and :math:`F_i = 0` where
:math:`x_i` is reached. And :math:`S = \sum_i w_i (F_i - p_i)^2`.

**Theorem 43.** (The box.)

1. *The Weibulls with an offset below* :math:`E` *are the points with* :math:`0 < h < \infty`, :math:`0 < \lambda < \infty` *and*
   :math:`0 < s < 1`, *each once, by*

   .. math::

       s = \frac{m - E}{m - \gamma} , \qquad \lambda = \beta s , \qquad h = H(x_k) - H(a_k) .

   :math:`F_i` *is the chance of failure by* :math:`x_i` *given the window, and a start is passed if and only if it is not after*
   :math:`\gamma`.
2. *At* :math:`\lambda = 0`, *where no start is passed, let* :math:`\rho_i = N(u_i, u(a_i)) / N(v, u(a_k))` *and* :math:`\sigma_i =
   N(u(b_i), u(a_i)) / N(v, u(a_k))`. *Let* :math:`Z` *be the points with* :math:`\lambda = 0` *at which some start is passed. Then*
   :math:`S` *is continuous on the box* :math:`0 \le h < \infty`, :math:`0 \le \lambda < \infty`, :math:`0 \le s \le 1` *without*
   :math:`Z`, *and each point of this is a limit of members.*
3. *The points of the sides are no members, but limits of them. At* :math:`s = 0` *and* :math:`\lambda > 0`
   *the hazard rises as an exponential of the age, as a Gumbel's. At* :math:`s = 1` *and* :math:`\lambda > 0` *the law is a Weibull with the
   offset* :math:`E`. *At* :math:`\lambda = 0` *and* :math:`0 < s < 1` *the hazard falls as* :math:`1 / (x - \gamma)`. *At*
   :math:`h = 0` *the chance is 0 without an end, and with one it rises from 0 to 1 over the window as the cumulative hazard does.*
4. *Let no start be passed at* :math:`s`. *Then each* :math:`F_i` *at* :math:`(h, s, s)` *is the one at* :math:`(h, 0, 0)`: *the
   hazard is the same at every age, as that of a member with a shape of 1 is.*

*Proof.* *1.* As :math:`m - \gamma = (m - E) / s`, is :math:`y - \gamma = (m - \gamma)(1 - s u(y))` for each age :math:`y`. So :math:`y >
\gamma` exactly if :math:`s u(y) < 1`, and then

.. math::

    \left( \frac{y - \gamma}{x_k - \gamma} \right)^\beta = \left( \frac{1 - s u(y)}{1 - s v} \right)^{\lambda / s} = e(y) ,

as :math:`N(u, u') = \frac 1s \log \frac{1 - s u}{1 - s u'}`. So :math:`H(y) = H(x_k) e(y)` for every age, and :math:`h = H(x_k) (1 - e(a_k))` with
:math:`e(a_k) < 1`, as :math:`u(a_k) > v`. That makes :math:`D_i = h \rho_i` and :math:`C_i = h \sigma_i`. From :math:`s` one has :math:`\gamma`, then
:math:`\beta = \lambda / s`, then :math:`H(x_k) = h / (1 - e(a_k))` and with it :math:`\alpha`.

*2.* For :math:`\lambda > 0` each :math:`e(y)` is continuous in :math:`(\lambda, s)`: as :math:`s u(y) \to 1` it goes to 0, which it is from there on.
And :math:`1 - e(a_k) > 0`. Let :math:`x_i` not be reached. Then :math:`e(x_i) > e(a_i)`, and :math:`e(b_i) > e(x_i)`, so that :math:`\sigma_i > 0`, and
:math:`F_i` is continuous, at :math:`h = 0` too. As :math:`s` rises to :math:`1 / u_i` with :math:`u_i \ge 1`, :math:`\rho_i \to 0`; and :math:`\sigma_i` does not
go to 0, as :math:`u(b_i) < u_i`, so :math:`F_i \to 0`. At and near a point with :math:`\lambda = 0` at which no start is passed is
:math:`e(x_i) - e(a_i) = e(x_i) (1 - e^{-\lambda N(u_i, u(a_i))})`, which over :math:`\lambda` goes to :math:`N(u_i, u(a_i))`, and so with the others; and
no age is reached there. So :math:`F_i` is continuous. Near each point of the box there are members.

*3.* The density of :math:`1 - e(y)` by the place is :math:`\lambda (1 - s t)^{-1} e^{-\lambda N(v, t)}`, which is in proportion to :math:`(1 - s t)^{\lambda / s - 1}` for
:math:`s > 0` and to :math:`e^{-\lambda t}` for :math:`s = 0`, and over :math:`\lambda` has these limits at :math:`\lambda = 0`. As :math:`1 - s t` is in proportion to
:math:`x - \gamma`, with :math:`\gamma = m - (m - E) / s`, these are the hazards that are named; and at :math:`h = 0` is :math:`F_i = \rho_i / \sigma_i`. *4.* At
:math:`\lambda = s > 0` that density does not depend on :math:`t`, so :math:`\rho_i = (u(a_i) - u_i) / (u(a_k) - v)` and :math:`\sigma_i = (u(a_i) - u(b_i)) / (u(a_k) - v)`, and at :math:`s =
\lambda = 0` they are the same by 2. :math:`\blacksquare`

(:math:`Z` is left out as :math:`S` can jump there: as :math:`\lambda` falls to 0 with the offset ever nearer to an age, the chance of that age can go to any of many numbers.)

As with Theorem 40, 4, points at one age with one window can be taken together.

The box is cut at each :math:`s \le 1` at which a start or an age :math:`x_i` with :math:`u_i > 1` has its :math:`s u = 1`. In *a piece* between two such cuts, :math:`s^- \le s \le
s^+`, no start is passed and no age reached that was not from :math:`s^-` on, but for those that are at :math:`s^+` itself. *Of a piece and of the cells in it* a start is called passed if it is at
:math:`s^-`, and else ahead. If the start of the pivot is ahead, the
piece is cut once more, where :math:`\lambda = s`. So there are three kinds of pieces, each with a number :math:`c` in the place of :math:`\lambda`:

- *fast*: the pivot's start is ahead, :math:`\lambda \ge s`, and :math:`c = \lambda - s \ge 0`;
- *slow*: the pivot's start is ahead, :math:`\lambda \le s`, and :math:`0 \le c = 1 - \lambda / s \le 1` (at :math:`s = 0` each :math:`c` stands for :math:`\lambda = 0`);
- *passed*: the pivot's start is passed, and :math:`c = \lambda`.

*A cell* is a part :math:`h_0 \le h \le h_1`, :math:`c_0 \le c \le c_1`, :math:`s_0 \le s \le s_1` of a piece; :math:`h_1` can be infinite, and two ends can be the same. In it
:math:`\lambda` lies between :math:`\lambda_0` and :math:`\lambda_1`, which are :math:`c_0 + s_0` and :math:`c_1 + s_1` if it is fast, :math:`(1 - c_1) s_0` and :math:`(1 - c_0) s_1`
if it is slow, and else :math:`c_0` and :math:`c_1`.

**Theorem 44.** (The chances in a cell.) *Let* :math:`g(t) = (1 - s t)^{-1} e^{-\lambda N(v, t)}` *for places with* :math:`s t < 1`, *with* :math:`-N(t, v)` *for*
:math:`N(v, t)` *where* :math:`t < v`, *and for places* :math:`u < u'` *with* :math:`s u' \le 1` *let* :math:`J(u, u') = \int_u^{u'} g \, dt`.

1. *Where* :math:`\lambda > 0` *or* :math:`s u' < 1`, :math:`\lambda J(u, u')` *is the difference of* :math:`e` *at the two places. Let* :math:`u \le w \le u'` *and* :math:`s_1 u' \le 1`. *Over a cell the share* :math:`J(u, w) / J(u, u')` *lies between its
   values at two laws* :math:`(\lambda, s)`, *which are*

   - *for a fast cell* :math:`(c_0 + s_0, s_0)` *and* :math:`(c_1 + s_1, s_1)`;
   - *for a slow one* :math:`((1 - c_0) s_0, s_0)` *and* :math:`((1 - c_1) s_1, s_1)`;
   - *for a passed one, first* :math:`(\lambda_0 - s_1 + s_0, s_0)` *if* :math:`\lambda_0 \ge s_1` *and else* :math:`(\lambda_0, s_1)`, *and second*
     :math:`(\lambda_1 - s_0 + s_1, s_1)` *if* :math:`\lambda_1 \ge s_0` *and else* :math:`(\lambda_1, s_0)`.

2. *Write* :math:`A = a_k`. *At an age* :math:`x_i` *that is not reached* :math:`\rho_i` *is*

   .. math::

       \frac{J(u_i, u(A))}{J(v, u(A))} \cdot \frac{J(u_i, u(a_i))}{J(u_i, u(A))} , \qquad
       \frac{J(u_i, u(a_i))}{J(v, u(a_i))} \cdot \frac{J(v, u(a_i))}{J(v, u(A))}

   *if* :math:`A` *and* :math:`a_i` *are ahead, the first for* :math:`a_i \ge A` *and the second for* :math:`a_i < A`; :math:`e(x_i) \cdot (1 - e(A))^{-1}` *if only* :math:`A` *is ahead;*
   :math:`e(x_i) \cdot (1 - e^{-\lambda N(u_i, u(a_i))})` *if only* :math:`a_i` *is; and* :math:`e(x_i)` *if neither is.* :math:`\sigma_i` *is the same with* :math:`b_i` *for*
   :math:`x_i`. *Each factor that is made of* :math:`J` *is a share as in 1, or the remainder of one, or one over such, and lies between its values at the two laws of 1. Each other factor rises with*
   :math:`\lambda` *and with* :math:`s`, *or falls with both, and lies between its values at* :math:`(\lambda_0, s_0)` *and* :math:`(\lambda_1, s_1)`. *So* :math:`\rho_i` *lies between the product of the
   lower numbers and that of the higher ones.*
3. :math:`q_i = \rho_i / \sigma_i` *is* :math:`J(u_i, u(a_i)) / J(u(b_i), u(a_i))` *if* :math:`a_i` *is ahead, and lies between its values at the two laws of 1. Else it is*
   :math:`e^{-\lambda N(u(b_i), u_i)}`, *which falls as* :math:`\lambda` *and as* :math:`s` *rise.*
4. *With the ranges of 2 and 3 the numbers of Theorem 36a, 4 are* :math:`l_i \le F_i \le r_i` *at each point of the cell outside* :math:`Z` *with a finite* :math:`h`, *with* :math:`l_i = 0` *if* :math:`s_1 u_i \ge 1`, *and*
   :math:`l_i = r_i = 0` *if* :math:`s_0 u_i \ge 1`. *(For* :math:`h_1 = 0` *the last fraction of the right number is* :math:`\rho^+ / \sigma^-`, *as that of the left one is* :math:`\rho^- / \sigma^+`
   *for* :math:`h_0 = 0`; *and it does not count where* :math:`\sigma^- = 0`.) *So there*

   .. math::

       S \ge \sum_i w_i \left[ \max (0, \; l_i - p_i, \; p_i - r_i) \right]^2 .

*Proof.* *1.* The slope of :math:`e` in the place is :math:`-\lambda g`. The slope of :math:`\log g` is

.. math::

    \frac{s}{1 - s t} - \frac{\lambda}{1 - s t} = - \frac{\lambda - s}{1 - s t} .

If of two densities one has the higher slope of its log at each place, their ratio rises, and the share of a part that reaches down to the lower end is no larger for it than for the other. So it is
enough that over the cell the slope lies between those of the two laws at each place. For a fast cell it is :math:`-c / (1 - s t)`, which falls as :math:`c` and as :math:`s`
rise. For a slow one it is :math:`c s / (1 - s t)`, which rises with both. For a passed one it is at most, and at least, as follows. If :math:`\lambda_0 \ge s_1`,
:math:`\lambda - s \ge \lambda_0 - s_1 \ge 0`, and the slope is at most :math:`-(\lambda_0 - s_1) / (1 - s_0 t)`, that of the first law. If :math:`\lambda_0 < s_1`, the slope is at most that of
:math:`(\lambda_0, s_1)`: that one is above 0, and where :math:`\lambda < s` is :math:`(s - \lambda) / (1 - s t) \le (s_1 - \lambda_0) / (1 - s_1 t)`. If :math:`\lambda_1 \ge s_0`, :math:`\lambda - s \le
\lambda_1 - s_0`, and the slope is at least :math:`-(\lambda_1 - s_0) / (1 - s_1 t)`, that of the second law. If :math:`\lambda_1 < s_0`, each slope is above 0 and at least :math:`(s_0 - \lambda_1) / (1 - s_0 t)`. Where
:math:`\lambda = 0` or :math:`s u' = 1` the shares are the limits; if :math:`J(u, u')` is infinite the share is 0 for :math:`w < u'`, and 1 for :math:`w = u'`.

*2.* The products are :math:`\{e(x_i) - e(a_i)\} / \{1 - e(A)\}`, with :math:`e(a) = 0` for a start that is passed. For one that is ahead is :math:`s^+ u(a) \le 1`. In the first :math:`u_i < u(a_i) \le u(A)`, and in the second :math:`v < u(A) < u(a_i)`. Two
parts of one stretch that reach to the same end of it are as in 1, from that end. :math:`e(x_i)` rises with :math:`\lambda` and :math:`s` if :math:`u_i < v`, and falls with both if :math:`u_i > v`, as
:math:`N` rises with :math:`s`; and so :math:`1 - e(A)` and :math:`1 - e^{-\lambda N(u_i, u(a_i))}` rise with both.

*3.* So it is for :math:`q_i`. *4.* By Theorem 36, 1, the proof of which takes :math:`\rho_i` and :math:`\sigma_i` as any numbers, :math:`F_i` rises with :math:`h`, with :math:`h \sigma_i` and with
:math:`q_i`, and with :math:`h` held it rises with :math:`\rho_i` and falls as :math:`\sigma_i` rises: the proof of Theorem 36a, 4 asks for no more. An age that is reached at some points of the cell has
:math:`F_i = 0` there. :math:`\blacksquare`

**Theorem 45.** (Steep laws, and the pivot.) *Number the points so that* :math:`u_1 \ge u_2 \ge \dots \ge u_n`, *and let* :math:`\Lambda > 0`.

1. *For* :math:`H \ge 0` *let* :math:`B_i(H) = 1 - \exp \{-H (1 - e^{-\Lambda (u(a_i) - u_i)})\}`, *and let* :math:`T_i(H)` *be* :math:`1 - e^{-H}` *without an end, and else*

   .. math::

       T_i(H) = \frac{1 - e^{-H}}{1 - \exp \{-H e^{\Lambda (u_i - u(b_i))}\}} .

   *At a member with* :math:`\lambda \ge \Lambda` :math:`S` *is at least the least of the numbers*

   .. math::

       \sum_{j \le m'} w_j \left[ \left( p_j - T_j \left( e^{-\Lambda (u_j - u_{m'}) - a} \right) \right)^+ \right]^2
       + \sum_{i > m'} w_i \left[ \left( B_i \left( e^{\Lambda (u_{m' + 1} - u_i) + a'} \right) - p_i \right)^+ \right]^2

   *over* :math:`m' = 0, \dots, n` *and, with* :math:`d = \frac 12 \Lambda (u_{m'} - u_{m' + 1})` *(0 if* :math:`m'` *is 0 or* :math:`n`), *over* :math:`(a, a') = (d, 0)` *and* :math:`(0, d)`.
2. :math:`F_k \ge 1 - e^{-h}`, *and this is* :math:`F_k` *if the pivot has no end. So* :math:`S > f` *where* :math:`w_k [(1 - e^{-h} - p_k)^+]^2 > f`, *and if the pivot has no end where*
   :math:`w_k (1 - e^{-h} - p_k)^2 > f`.

*Proof.* *1.* Write :math:`H_i = H(x_i)`. Between two ages after :math:`\gamma` with the places :math:`u > u'` is :math:`\log H` higher at the second by :math:`\lambda N(u', u) \ge \Lambda (u - u')`, as :math:`1 / (1 - s t)
\ge 1`; and before :math:`\gamma` :math:`H` is 0. So the :math:`H_i` do not fall. Let :math:`m'` be how many are at most 1. Then :math:`H_j \le H_{m'} e^{-\Lambda (u_j - u_{m'})}` for :math:`j \le m'`,
:math:`H_i \ge H_{m' + 1} e^{\Lambda (u_{m' + 1} - u_i)}` for :math:`i > m'`, and :math:`H_{m'} \le 1 < H_{m' + 1}`. The logs of these two are :math:`2 d` or more apart, so :math:`H_{m'} \le e^{-d}` or
:math:`H_{m' + 1} \ge e^d`. Now :math:`F_i \ge 1 - e^{-D_i}`, and :math:`D_i = H_i - H(a_i) \ge H_i (1 - e^{-\Lambda (u(a_i) - u_i)})`, so :math:`F_i \ge B_i(H_i)`, which rises with :math:`H_i`. With an end is

.. math::

    1 - F_i = \frac{e^{-H_i} - e^{-H(b_i)}}{e^{-H(a_i)} - e^{-H(b_i)}} \ge \frac{e^{-H_i} - e^{-H(b_i)}}{1 - e^{-H(b_i)}} .

So :math:`F_i \le (1 - e^{-H_i}) / (1 - e^{-H(b_i)}) \le T_i(H_i)`, as :math:`H(b_i) \ge H_i e^{\Lambda (u_i - u(b_i))}`; and :math:`T_i` rises, by the first
line of the proof of Theorem 36, 1. *2.* :math:`D_k = h`. :math:`\blacksquare`

**Theorem 46.** (The second derivatives.) *Let* :math:`\kappa` *be as in Theorem 36a,* :math:`\psi(t) = 1 + t \kappa'(t) = t / (e^t - 1)`, *and let* :math:`N_i` *be* :math:`N(v, u_i)`, *or* :math:`-N(u_i, v)` *where* :math:`u_i < v`. *For
a start that is ahead let* :math:`M_i = N(u_i, u(a_i))`. *By* :math:`'` *at* :math:`N` *and* :math:`M` *the slope in* :math:`s` *is meant.*

1. *At an age that is not reached*

   .. math::

       \log \rho_i = - \lambda N_i + [\, a_i \text{ ahead} \,] \left\{ \log (\lambda M_i) + \kappa(\lambda M_i) \right\}
       - [\, a_k \text{ ahead} \,] \left\{ \log (\lambda M_k) + \kappa(\lambda M_k) \right\} ,

   *with 1 for a bracket that holds and 0 for one that does not. The slopes of* :math:`-\lambda N_i` *in* :math:`\lambda` *and* :math:`s` *are* :math:`-N_i` *and* :math:`-\lambda N_i'`, *and its second derivatives 0,*
   :math:`-N_i'` *and* :math:`-\lambda N_i''`. *With* :math:`M = M_i` *and* :math:`t = \lambda M` *those of* :math:`\log M + \kappa(\lambda M)` *are*

   .. math::

       M \kappa'(t) , \quad \frac{M'}{M} \psi(t) ; \qquad M^2 \kappa''(t) , \quad M' \psi'(t) , \quad
       \frac{M''}{M} \psi(t) - \left( \frac{M'}{M} \right)^2 \left( 1 - t^2 \kappa''(t) \right) ,

   *in the order* :math:`\lambda`, :math:`s`; :math:`\lambda \lambda`, :math:`\lambda s`, :math:`s s`. *Where just one of the brackets holds,* :math:`\pm \log \lambda` *is left, with the slope* :math:`\pm 1 / \lambda` *and the
   second derivative* :math:`\mp 1 / \lambda^2`. :math:`\log \sigma_i` *is the same with* :math:`b_i` *for* :math:`x_i`.
2. *As* :math:`s` *rises* :math:`N_i`, :math:`N_i'` *and* :math:`N_i''`, *which have the sign of* :math:`u_i - v`, *grow in size, and* :math:`M`, :math:`M'`, :math:`M' / M` *and* :math:`M'' / M`, *which are not below 0, rise.*
   :math:`\psi` *falls from 1 to 0, and* :math:`\psi'` *rises from* :math:`-\frac 12` *to 0. With* :math:`\lambda` *held* :math:`M \kappa'(\lambda M)` *falls as* :math:`M` *rises and* :math:`M^2 \kappa''(\lambda M)` *rises; with* :math:`M` *held the first rises with* :math:`\lambda` *and the second falls.
   So over a cell each term of 1 is a product of numbers each of which lies between two that the ends of* :math:`\lambda` *and* :math:`s` *give, which can be infinite at* :math:`\lambda = 0` *and where* :math:`s_1 u(a_i) = 1`.
3. *Let* :math:`L_j` *and* :math:`L_{jl}` *be the slopes and the second derivatives of* :math:`\log \rho_i` *in some numbers that* :math:`\lambda` *and* :math:`s` *are functions of, and* :math:`K_j` *and* :math:`K_{jl}` *those of*
   :math:`\log \sigma_i`. *Write* :math:`F`, :math:`p`, :math:`\rho`, :math:`\sigma`, :math:`D = h \rho` *and* :math:`C = h \sigma` *without the* :math:`i`. *Without an end half the slopes and the second derivatives of* :math:`(F - p)^2`
   *are, with* :math:`V = D e^{-D} + (F - p)(1 - D)`,

   .. math::

       (F - p) \rho e^{-D} , \quad (F - p) D e^{-D} L_j ; \qquad
       \rho^2 e^{-D} (p - 1 + 2 e^{-D}) , \quad \rho e^{-D} V L_j , \quad D e^{-D} \left\{ V L_j L_l + (F - p) L_{jl} \right\}

   *in the order* :math:`h`, :math:`j`; :math:`h h`, :math:`h j`, :math:`j l`. *With an end they are* :math:`F (F - p) Y_j` *and* :math:`F (2 F - p) Y_j Y_l + F (F - p) Y_{jl}` *for each two of the numbers, with*

   .. math::

       Y_h = \rho \kappa'(D) - \sigma \kappa'(C) , \qquad Y_j = \psi(D) L_j - \psi(C) K_j = D \kappa'(D) L_j - C \kappa'(C) K_j + (L_j - K_j) ,

   .. math::

       Y_{hh} = \rho^2 \kappa''(D) - \sigma^2 \kappa''(C) , \quad Y_{hj} = \rho \psi'(D) L_j - \sigma \psi'(C) K_j , \quad
       Y_{jl} = D \psi'(D) L_j L_l - C \psi'(C) K_j K_l + \psi(D) L_{jl} - \psi(C) K_{jl} ,

   *and the last two terms are* :math:`D \kappa'(D) L_{jl} - C \kappa'(C) K_{jl} + (L_{jl} - K_{jl})`.
4. *In* :math:`c` *and* :math:`s` *the slopes of a function of* :math:`\lambda` *and* :math:`s` *are, for a fast cell,* :math:`L_\lambda` *and* :math:`L_s + L_\lambda`, *and the second derivatives* :math:`L_{\lambda \lambda}`,
   :math:`L_{\lambda \lambda} + L_{\lambda s}` *and* :math:`L_{\lambda \lambda} + 2 L_{\lambda s} + L_{s s}`. *For a slow one they are, with* :math:`\theta = 1 - c`, :math:`-s L_\lambda` *and* :math:`L_s + \theta L_\lambda`, *and*
   :math:`s^2 L_{\lambda \lambda}`, :math:`-L_\lambda - s (L_{\lambda s} + \theta L_{\lambda \lambda})` *and* :math:`L_{s s} + 2 \theta L_{\lambda s} + \theta^2 L_{\lambda \lambda}`.
5. (A start that the offset comes to.) *Let* :math:`a` *be a start with* :math:`s^+ u(a) = 1`, *ahead in the piece. Put a number* :math:`\eta` *in the place of* :math:`e(a)` *in each* :math:`\rho_i` *and* :math:`\sigma_i` *that has it, and call what comes of*
   :math:`S` :math:`\tilde S(h, c, s, \eta)`. *So* :math:`S = \tilde S` *at* :math:`\eta = e(a)` *where* :math:`\lambda > 0`. *For a point with this start, and* :math:`\eta < e(x_i)`, *the slopes of* :math:`\log (e(x_i) - \eta)` *in* :math:`j` *and* :math:`\eta` *are, with* :math:`z_j` *and* :math:`z_{jl}` *those of*
   :math:`-\lambda N_i` *and* :math:`\tau = e(x_i) / (e(x_i) - \eta)`,

   .. math::

       \tau z_j , \quad - \frac{\tau}{e(x_i)} ; \qquad - \tau (\tau - 1) z_j z_l + \tau z_{jl} , \quad \frac{\tau^2}{e(x_i)} z_j , \quad - \frac{\tau^2}{e(x_i)^2}

   *in the order* :math:`j`, :math:`\eta`; :math:`j l`, :math:`j \eta`, :math:`\eta \eta`; *if the pivot has this start,* :math:`\log (1 - \eta)` *has the slope* :math:`-1 / (1 - \eta)` *and the second derivative* :math:`-1 / (1 - \eta)^2` *in*
   :math:`\eta`. *With* :math:`b_i` *for* :math:`x_i` *it is the same.* :math:`\tau` *rises with* :math:`\eta` *and falls as* :math:`e(x_i)` *rises.*

*Proof.* *1.* :math:`e(x_i) - e(a_i) = e^{-\lambda N_i} (1 - e^{-\lambda M_i})`, and :math:`1 - e^{-t} = t e^{\kappa(t)}`. The rest is differentiation, with :math:`\psi = 1 + t \kappa'` and :math:`\psi' = \kappa' + t \kappa''`. *2.* Write :math:`\mu_j =
\int (t / (1 - s t))^j (1 - s t)^{-1} dt` over the stretch of :math:`M`, so that :math:`M = \mu_0`, :math:`M' = \mu_1`, :math:`M'' = 2 \mu_2` and :math:`M''' = 6 \mu_3`. All rise with :math:`s`, as places are not below 0. The slope of :math:`M' / M` has the sign of
:math:`2 \mu_2 \mu_0 - \mu_1^2 \ge 0`, by Cauchy and Schwarz. That of :math:`M'' / M` has the sign of :math:`6 \mu_3 \mu_0 - 2 \mu_2 \mu_1 \ge 0`, as :math:`\mu_3 \mu_0 \ge \mu_2 \mu_1`: the two powers :math:`j = 2` and :math:`j = 1` of one number rise together.
:math:`(e^t - 1) / t` rises from 1, so :math:`\psi` falls. The sign of :math:`\psi''` is that of :math:`(t - 2) e^t + t + 2`, which is 0 at 0 with the slope :math:`(t - 1) e^t + 1 \ge 0`; so :math:`\psi'` rises, to 0. By Theorem 36a, 1 :math:`\kappa'` rises and :math:`\kappa''` falls, which is what is said of :math:`\lambda`; the slope of
:math:`M \kappa'(\lambda M)` in :math:`M` is :math:`\psi'(t) \le 0`, and :math:`M^2 \kappa''(\lambda M)` is :math:`t^2 \kappa''(t) / \lambda^2`. *3.* :math:`D_j = D L_j` and :math:`D_{jl} = D (L_j L_l + L_{jl})`, and half the second derivative of :math:`(F - p)^2` is :math:`F_j F_l + (F -
p) F_{jl}`. With an end :math:`\log F = \kappa(D) - \kappa(C) + \log \rho - \log \sigma`, and :math:`Y` stands for it. *4.* The second derivative of :math:`\lambda = s (1 - c)` by :math:`c` and :math:`s` is -1, and the others, and those of :math:`\lambda = c + s`, are 0. *5.* This is differentiation too.
:math:`\blacksquare`

**Theorem 47.** (A parabola below, and the way that the sum goes.) *Let the sides of a cell be finite, let* :math:`R` *be the part that the points with* :math:`s_0 u_i < 1 \le s_1 u_i` *have in the sum of Theorem 44, 4, and* :math:`S^\circ` *the sum of the squares of
the others, as a function of* :math:`(h, c, s)`, *or, for a cell with* :math:`\lambda_1 > 0`, *with the* :math:`\tilde S` *of Theorem 46, 5 of* :math:`(h, c, s, \eta)` *with* :math:`\eta` *between two numbers that* :math:`e(a)` *lies between over the cell. (So for a cell with* :math:`\lambda = 0`
*all over it is the first.) Let its second derivatives lie between finite numbers inside the ranges of these. Let* :math:`\nu` *be how many numbers they are, 3 or 4,* :math:`o` *the
middle of their ranges, and* :math:`\delta_l` *half of each range.*

1. *Measure the numbers from* :math:`o`, *in these halves. With* :math:`q`, :math:`M_{jl}`, :math:`D_{jl}`, :math:`T`, :math:`\mu` *and* :math:`r` *as in Theorem 41, 2, for this* :math:`S^\circ`, *and any* :math:`\epsilon` *in* :math:`[-1, 1]^\nu` *for the* :math:`e` *there,*

   .. math::

       S \ge R + S^\circ(o) + q^{\mathsf T} \epsilon + \tfrac 12 \epsilon^{\mathsf T} T_\mu \epsilon
       - \sum_j \left( |r_j| + r_j \epsilon_j \right) - \tfrac \nu 2 \mu

   *at each point of the cell outside* :math:`Z`.
2. *Inside the ranges each slope of* :math:`S^\circ` *is within* :math:`\sum_l B_{jl} \delta_l` *of that at* :math:`o`, *with* :math:`B_{jl}` *the largest size of the second derivative by the* :math:`j` *th and the* :math:`l` *th number; and it lies in the range that the formulas of Theorem 46, 3 give
   for it. The slopes of the sum of the squares of these points by* :math:`c` *and by* :math:`s` *are* :math:`\tilde S_j + \tilde S_\eta \, e(a)_j`, *with* :math:`e(a)_j` *in the range of 3, and the one by* :math:`h` *is* :math:`\tilde S_h`.
3. *For a place* :math:`u > v` *let* :math:`\zeta = (1 - s u)^+ / (1 - s v)` *and* :math:`\beta = \lambda / s`, *where* :math:`s > 0`. *Then the* :math:`e` *of an age with that place is* :math:`\zeta^\beta`, *but at* :math:`\lambda = 0` *with the age reached, where* :math:`0^0 = 1` *and* :math:`e = 0`: *such a point is in* :math:`Z`. *Where* :math:`s u < 1` *its slope in* :math:`c` *is* :math:`\zeta^\beta \log(1 / \zeta)` *in a slow cell and*
   :math:`-\zeta^\beta \log(1 / \zeta) / s` *in another, and its slope in* :math:`s` *is*

   .. math::

       - \beta \zeta^{\beta - 1} \frac{u - v}{(1 - s v)^2} , \qquad \text{with } \; + \frac{c}{s^2} \, \zeta^\beta \log \frac 1\zeta \; \text{ more if the cell is not slow.}

   *Here* :math:`\zeta` *falls as* :math:`s` *rises;* :math:`\zeta^\beta \log (1 / \zeta)` *falls as* :math:`\beta` *rises, and as a function of* :math:`\zeta` *it rises for* :math:`\beta > 0` *up to* :math:`\zeta = e^{-1 / \beta}`, *where it is* :math:`1 / (e \beta)`, *and then falls; and* :math:`\zeta^{\beta - 1}` *falls as* :math:`\beta` *rises.
   So with* :math:`\zeta_k` *the* :math:`\zeta` *at* :math:`s_k`, *and* :math:`\beta_0` *and* :math:`\beta_1` *being* :math:`1 - c_1` *and* :math:`1 - c_0` *in a slow cell,* :math:`1 + c_0 / s_1` *and* :math:`1 + c_1 / s_0` *in a fast and* :math:`c_0 / s_1` *and* :math:`c_1 / s_0` *in a passed one,* :math:`\zeta^\beta \log (1 / \zeta)` *lies between*

   .. math::

       \Lambda^- = \min_{k = 0, 1} \zeta_k^{\beta_1} \log \frac 1{\zeta_k} \qquad \text{and} \qquad
       \Lambda^+ = \begin{cases} 1 / (e \beta_0) & \text{if } \zeta_1 < e^{-1 / \beta_0} < \zeta_0 , \\[2pt]
       \max_{k = 0, 1} \zeta_k^{\beta_0} \log (1 / \zeta_k) & \text{if not,} \end{cases}

   *with 0 for* :math:`\zeta_k^\beta \log (1 / \zeta_k)` *at* :math:`\zeta_k = 0`, *and* :math:`\Lambda^+ = \infty` *if* :math:`\beta_0 = 0`; *and* :math:`\beta \zeta^{\beta - 1} (u - v) / (1 - s v)^2` *lies between*

   .. math::

       W^- = \beta_0 \min_{k = 0, 1} \zeta_k^{\beta_1 - 1} \, \frac{u - v}{(1 - s_0 v)^2} \qquad \text{and} \qquad
       W^+ = \beta_1 \max_{k = 0, 1} \zeta_k^{\beta_0 - 1} \, \frac{u - v}{(1 - s_1 v)^2} ,

   *with* :math:`\infty` *for* :math:`\zeta_k^{\beta - 1}` *at* :math:`\zeta_k = 0` *if* :math:`\beta < 1`. *The slope in* :math:`c` *lies in* :math:`[\Lambda^-, \Lambda^+]` *in a slow cell and in* :math:`[- \Lambda^+ / s_0, - \Lambda^- / s_1]` *in another; and that in* :math:`s`
   *in* :math:`[- W^+, - W^-]` *in a slow cell and in* :math:`[c_0 \Lambda^- / s_1^2 - W^+, \; c_1 \Lambda^+ / s_0^2 - W^-]` *in another. An end that is* :math:`0 / 0`, :math:`0 \cdot \infty` *or* :math:`\infty - \infty` *is no bound: it is taken as infinite.*
4. *Let the start of the pivot be passed. At a point of the cell outside* :math:`Z`, *that is with* :math:`\lambda > 0`, *at which* :math:`x_i` *is not reached, but is for a later* :math:`s` *of the cell, its chance has the slopes, without an end,* :math:`e^{-D_i} \rho_i` *in* :math:`h` *and* :math:`e^{-D_i} h \, e(x_i)_j` *in the others. With an end they are*

   .. math::

       F_i \left( \rho_i \kappa'(D_i) - \sigma_i \kappa'(C_i) \right) , \qquad
       e^{-D_i} \, \frac{C_i + \psi(C_i)}{\sigma_i} \, e(x_i)_j - F_i \psi(C_i) \, (\log \sigma_i)_j .

   *So the slopes of its square,* :math:`2 w_i (F_i - p_i)` *times these, lie between two numbers. Write* :math:`[A]` *for a range that* :math:`A` *lies in,* :math:`[A] [B]` *for that from the least to the greatest of the four products of an end of each, and* :math:`[A] - [B]` *for that from
   the lower end of the one less the upper of the other to the upper less the lower. The numbers are the ends, without an end of the window, of*

   .. math::

       2 w_i \, [F_i - p_i] \left( [\rho_i] [e^{-D_i}] \right) \text{ in } h , \qquad
       2 w_i \, [F_i - p_i] \left( [e^{-D_i}] \left( [h] [e(x_i)_j] \right) \right) \text{ in the others,}

   *and with one of*

   .. math::

       2 w_i \, [F_i - p_i] \left( [F_i] \left( [\rho_i \kappa'(D_i)] - [\sigma_i \kappa'(C_i)] \right) \right) , \quad
       2 w_i \, [F_i - p_i] \left( \left( [e^{-D_i}] \left[ \frac{C_i + \psi(C_i)}{\sigma_i} \right] \right) [e(x_i)_j] - \left( [F_i] [\psi(C_i)] \right) [(\log \sigma_i)_j] \right) .

   *Here* :math:`[\rho_i]` *and* :math:`[\sigma_i]` *are the ranges of Theorem 44, 2,* :math:`[F_i] = [l_i, r_i]` *that of Theorem 44, 4 (with* :math:`l_i = 0`), :math:`[F_i - p_i] = [l_i - p_i, r_i - p_i]`, :math:`[h] = [h_0, h_1]`, :math:`[e^{-D_i}] = [e^{-h_1 \rho^+}, e^{-h_0 \rho^-}]`,
   :math:`[\psi(C_i)] = [\psi(h_1 \sigma^+), \psi(h_0 \sigma^-)]`,

   .. math::

       [\rho_i \kappa'(D_i)] = \left[ \rho^+ \kappa'(h_0 \rho^+) , \; \rho^- \kappa'(h_1 \rho^-) \right] , \quad
       \left[ \frac{C_i + \psi(C_i)}{\sigma_i} \right] = \left[ \frac{h_0 \sigma^- + \psi(h_0 \sigma^-)}{\sigma^+} , \; \frac{h_1 \sigma^+ + \psi(h_1 \sigma^+)}{\sigma^-} \right] ,

   :math:`[\sigma_i \kappa'(C_i)]` *likewise,* :math:`[e(x_i)_j]` *that of 3 for a passed cell, and* :math:`[(\log \sigma_i)_j]` *that of Theorem 46, 1, 2 and 4. In these products* :math:`0 \cdot \infty` *is 0. One of the two numbers, or both, can be infinite: by* :math:`c` *where* :math:`s_0 = 0` *or* :math:`\lambda_0 = 0`, *and by* :math:`s` *where* :math:`s_0 = 0` *or*
   :math:`\lambda_0 < s_1`. *(Only a shape below 1 makes it so: then* :math:`\zeta^{\beta - 1}` *has no bound as* :math:`s u_i \to 1`. *The others come of how the numbers are worked out.)*

*Proof.* *1.* The proof of Theorem 41, 2 holds for any function with such second derivatives, with :math:`|y|^2 \le \nu` for 3. The law at :math:`(h, c, s)` with :math:`\lambda > 0` has one :math:`\eta` among those that the bound is for. All this is so inside the ranges. At a side of the cell where a start is just passed, or an age just reached, :math:`S^\circ` need not have slopes, and at :math:`\lambda = 0` there is no :math:`\tilde S`; but
each point there outside :math:`Z` is a limit of points inside with :math:`\lambda > 0` (or, in a cell with :math:`\lambda = 0` all over, of points inside), and :math:`S` is continuous. *2.* The first is the mean value theorem, and the last the chain rule. (A number that a slope is not below inside the ranges bounds the differences of the sum over the whole cell in the same way, as that is continuous.)
*3.* :math:`\zeta^\beta = e` by the formula in the proof of Theorem 43, 1. :math:`\beta` is :math:`1 - c` in a slow cell, :math:`1 + c / s` in a fast and :math:`c / s` in a passed one; and the slope of :math:`\zeta` in :math:`s` is :math:`-(u - v) / (1 - s v)^2`. As :math:`\zeta \le 1`, both fall as :math:`\beta` rises; the slope of
:math:`\zeta^\beta \log(1 / \zeta)` in :math:`\zeta` is :math:`\zeta^{\beta - 1} (\beta \log (1 / \zeta) - 1)`. *4.* The start of :math:`x_i` is passed, as is that of the pivot, so :math:`\rho_i = e(x_i)`, and a point with :math:`\lambda = 0` is in :math:`Z`. The first two are differentiation, and so are the others, with :math:`1 / (1 - e^{-C}) = (C + \psi(C)) / C`. :math:`C + \psi(C)` rises with :math:`C`, as :math:`\psi' \ge -\frac 12`; the other ranges are those of Theorem 46, 2. :math:`\blacksquare`

**Theorem 48.** (The fit in hand.) *Let* :math:`f < g`, *and let* :math:`S \ge g` *at each member with a* :math:`\lambda` *of at least* :math:`\Lambda > 1`, *or with an* :math:`h` *outside* :math:`[h^-, h^+]`, :math:`0 \le h^- < h^+ \le \infty` *(as by Theorem 45). Let* :math:`S \le f` *at some point of the box that is not
in* :math:`Z`. *Begin with cells that cover the part of each piece with* :math:`h^- \le h \le h^+` *and* :math:`\lambda \le \Lambda`, *and do with them, finitely many times, one of these:*

- *put a cell by;*
- *cut it in two across a side;*
- *if it has a finite* :math:`h_1`, *no point of* :math:`Z`, *and a side of some length by* :math:`j`, *one of* :math:`h`, :math:`c` *and* :math:`s`, *along which* :math:`S` *rises strictly all over it, with a slope above 0 at its lower face by* :math:`j` *unless that is at* :math:`h = 0` *or* :math:`s = s^-`: *put that face in its place if it is at* :math:`h = 0` *or*
  :math:`s = s^-`, *and nothing if not;*
- *if* :math:`S` *falls so instead, with a slope below 0 at its upper face by* :math:`j` *unless that is at* :math:`s = s^+` *or, in a slow cell, at* :math:`c = 1`: *put that face in its place if it is at one of these, and nothing if not;*
- *put in the place of a cell with* :math:`s_0 = s_1 = s^+` *one of another piece that has all its laws.*

*Let every cell be put by in the end. Call a point good if it is not in* :math:`Z` *and has a finite* :math:`h`, *and let* :math:`S^*` *be the largest number that no member has an* :math:`S` *below.*

1. *If* :math:`S \ge f - \delta` *at each good point of each cell that is put by, no member has an* :math:`S` *below* :math:`f - \delta`, *and one with an* :math:`S` *of* :math:`f + \varepsilon` *is at most* :math:`\varepsilon + \delta` *above every other.*
2. *If* :math:`S \ge g` *at each good point of each cell that is put by and reaches* :math:`h = 0`, :math:`h = \infty`, :math:`\lambda = 0`, :math:`s = 0` *or* :math:`s = 1`, *there is a best answer.*
3. *If* :math:`S \ge g` *at each good point of each cell that is put by and has a member in it, there is no best answer: for every member there is a better one.*
4. *Let* :math:`p_i > 0` *for some point with* :math:`x_i = E`, *and let no start be at* :math:`E`. *Then in 2 nothing need be asked of a cell of a passed piece that has* :math:`\lambda_1 < 1` *and reaches* :math:`s = 1`, *but none of the other sides that are named.*

*Proof.* By Theorem 43, 2 :math:`S \ge S^*` at each point of the box that is not in :math:`Z`, and so :math:`S^* \le f`. Take members whose :math:`S` tends to :math:`S^*`; if a member has :math:`S^*`, it can be this one each time. In the end their :math:`S` is below :math:`g`, so that they are in the first cells, and one of these has infinitely many. So has one of the
halves of such a cell, and so has the cell of another piece that is put in its place. Follow these cells until one is put by (*the first case*), or a third or a fourth step is made with one (*the second case*).

*The second case.* That cell :math:`K` is closed and bounded and has no point of :math:`Z`. So a part of the members tends to a point :math:`q` of it, and :math:`S(q) = S^*`. Let :math:`S` rise with :math:`j` over :math:`K`. Then :math:`q` is on the lower face by :math:`j`, as :math:`K` would have a lower :math:`S` if not. Let that face be neither at :math:`h = 0` nor at :math:`s
= s^-`. Then a point of the box that is not in :math:`Z` has a lower :math:`S`, which cannot be:

- by the slope one a little before :math:`q`, if there is one in the piece;
- and if not :math:`j = c` and the face is at :math:`c = 0`, and not in a passed cell, as that would be in :math:`Z`. So :math:`\lambda = s` at :math:`q`. In a slow cell is :math:`s > 0` there, as :math:`S` does not depend on :math:`c` at :math:`s = 0`, and :math:`S` falls as :math:`\lambda` rises from :math:`s`, to laws of the fast piece. In a fast one with :math:`s > 0` it falls as :math:`\lambda` falls from :math:`s`, to laws
  of the slow piece. In a fast one with :math:`s = 0` no start is passed at :math:`q`, as it is not in :math:`Z`. By Theorem 43, 4 :math:`S` is :math:`S^*` at :math:`(h, s, s)` for each small :math:`s` too, and its slope in :math:`\lambda` there goes to that at :math:`q` as :math:`s \to 0`, which is above 0. So with such an :math:`s` it is as before.

So that face is at :math:`h = 0` or :math:`s = s^-`, and it is put in the place of :math:`K` and has :math:`q`. Let :math:`S` fall with :math:`j` over :math:`K`. Then :math:`q` is on the upper face by :math:`j`, which is at :math:`s = s^+`, or at :math:`c = 1` in a slow cell, as there are points of the box a little after it if not; and it is put in the place of :math:`K` and has :math:`q`. From here on follow :math:`q`
itself: one of two halves has it, the face has it at a third or a fourth step for the same reasons, and so has the cell of another piece. So in the end a cell that has :math:`q` is put by.

*1.* :math:`S \ge f - \delta` at infinitely many of the members in the first case, and at :math:`q` in the second. So :math:`S^* \ge f - \delta`. *2.* As :math:`S^* \le f < g`, the cell that is put by is not one of those that are named, in either case. So it is bounded and has no point of :math:`Z`, and in the first case too it has a :math:`q` with :math:`S(q) = S^*`. It is at no side, so it is a member. *3.* If a member has
:math:`S^*`, take it each time. It is the :math:`q` of the second case. In both cases a cell that has it is put by, in which :math:`S \ge g > S^*` at each good point. That cannot be. *4.* If the :math:`q` of 2 is no member, it has :math:`s = 1`, :math:`0 < \lambda < 1` and :math:`0 < h < \infty`, and the start of the pivot is before :math:`E`. Hold :math:`h` and :math:`\lambda` and let :math:`s = 1 - t` with :math:`t \to 0`. At a point with
:math:`x_i = E` is :math:`\rho_i = e(E) = \{t / (1 - s v)\}^{\lambda / s}`, which goes to 0 as a constant above 0 times :math:`t^\lambda`, and so does :math:`F_i`. So the squares of these points with :math:`p_i > 0` fall by such a multiple of :math:`t^\lambda`, and those with :math:`p_i = 0` rise by one of :math:`t^{2 \lambda}`. An age before :math:`E` is reached by then, and a start before it is passed. With the other ages and starts the rest of :math:`S` has a
slope in :math:`s`, and adds no more than a constant times :math:`t`. As :math:`\lambda < 1`, there is a member with an :math:`S` below :math:`S^*`, which cannot be. :math:`\blacksquare`

*The cover.* The first cells are the pieces, with the :math:`h^-`, :math:`h^+` and :math:`\Lambda` that Theorem 45 gives, where :math:`\Lambda` is doubled until it does. (Where :math:`h^+` is infinite there is a cell from some :math:`h` to infinity, and only Theorem 44 is asked of it.) For each cell the number of Theorem 44, 4 is worked out first. Where it does not do, those of Theorem 47 are, by the :math:`\tilde S` of a start that
the offset comes to at the end of the cell: there the second derivatives in :math:`s` can have no bound, if the shape is below 2, and with :math:`e(a)` as a number of its own they have one. The best fit can be just there, as the sum has a corner at such an offset. A cell is put by when one of the two numbers is high enough, and a third or a fourth step is made when a slope has one sign all over it. Else it is cut in two, across the
side that the bound owes the most to. Where the best law met is a member, the numbers of a cell that reaches a side have to be above its :math:`S` by a share of :math:`10^{-9}`, and those of the others, and of the cells of part 4, no more than a millionth of it (or :math:`10^{-13}`) below. Where that law is of a side, the first is asked of each cell that has a member. If a cell has a lower law in its middle, the look begins again from there. Any point after :math:`E` can be the pivot, and how many cells it takes can differ much: what half of the work does not settle
is looked at with another pivot.

*The arithmetic.* Two ages can be next to each other: a start of a window just before an age, or an end just after one. Then the places of the two, as numbers of the computer, have lost how far they are apart, or are the same. So no place is worked out. A law is kept by how far its offset is before *the stop*, the start or the age that it comes to at the
end of the piece, :math:`d = (y^+ - \gamma) / (m - E)` with :math:`s^+ u(y^+) = 1`. From this :math:`1 / s = (m - y^+) / (m - E) + d`, and :math:`(1 - s u(y)) / s = (y - y^+) / (m - E) + d` for each later age :math:`y`, which is a sum of two numbers that are not below 0; and what lies between two ages is always the difference of the ages
themselves. Where the offset is a stop the law is taken as one of the next piece, in which that start is passed. What the last digits can make of a chance, of a difference of two slopes and of the numbers of the parabola is allowed for before a bound is used or a slope is said to have a sign, which is no proof that it is enough. And before anything is said :math:`S` is worked out a second
time at the best law, in 50 digits, from the ages and by other formulas: where that differs from the :math:`S` of the cover by more than the gap that is stated, or where the fit in hand is below what no member is to be below, nothing is said, for that reason.

The offset that is given back is a number of the computer. An offset that is a start or an age is given back as just that one. Another can be nearer to an age than the next of these numbers: then it is the best of those beside it, and for each one the sum is worked out again at what is given back, and what it is above that of the cover is added to the gap that is stated.

*Where nothing is said.* As without windows, a law that jumps at an age or two can be as good as the best Weibull, or one with :math:`\lambda = 0`, in which the units that were seen from :math:`\gamma` on or before it fail there or never, and one that was seen later and has an end by a chance that rises as the log of the age from :math:`\gamma`; and so can a limit that differs from the best member in no digit, as where two chances below 1 are met by both and the others are 1. Then no cover ends, and that is said without one, once a lower law has been looked for from more places. The work that is allowed can also run out. Of 987 random sets that were made to be awkward 935 were settled as a fit is made: 580 have a best Weibull and 355 have none. Of the others 3 had such a law, and for 49 the work ran out. In 512 of them there were few ages, ties, entries just before the first failure, units still running before it, intervals, ends of windows, two groups, shapes below 1, and ages in very small or large
units or moved far from 0. In the other 475 a start or an end of a window was next to an age, or two starts or two ages next to each other, by from the last digit of a number to :math:`10^{-9}` of the span of the ages, or the lives began at a start with a small shape; 443 of these were settled. A search of its own, by the distances from the first failure and from up to four starts or ages before it, the lowest that it found being
worked out again in 60 digits, found no Weibull that is below one that was called the best by more than the gap that is stated, and none below the limit where there is said to be no best one.

*This is a proof by computation.* **Not proven:** a bound on its rounding.


The fit and the truth
~~~~~~~~~~~~~~~~~~~~~

As for the plots the ages now come from a member: :math:`y = u + b Z`, with :math:`Z` of the standard law
:math:`\Phi` of one of the seven families. A member is :math:`(\hat u, \hat b)`, with
:math:`F = \Phi((y - \hat u) / \hat b)`. The points are the different ages in the data, those of units still running too, each with
the Nelson-Aalen (or Fleming-Harrington) chance of failure by then.

**Theorem 32.** (The pivot for least squares.) *Let the chances and weights depend on the order of the rows and on which of them failed, and on nothing
else. Then the best answers for the ages* :math:`u + b z_i` *are* :math:`(u + b \, U, \, b B)` *for the best answers* :math:`(U, B)` *for the* :math:`z_i`. *There are none for the one
exactly if there are none for the other, and as many. For the three plans of Theorem 27, complete, type II and progressive type II, with
two failures or more, there always is one. Let* :math:`(\hat u, \hat b)` *be the best answer, and of several that with the least* :math:`\hat b`. *Then the three ratios of Theorem 27
have laws free of the truth, and its intervals are exact for them.*

*Proof.* :math:`\Phi((u + b z_i - u - b U) / (b B)) = \Phi((z_i - U) / B)`. So :math:`S` is the same number for the member :math:`(U, B)` on the :math:`z_i` and for
:math:`(u + b U, b B)` on the :math:`u + b z_i`, and the members are matched one to one. That is the first claim. The rule that takes the least
:math:`\hat b` picks matched members. (It can: best answers cannot have a :math:`\hat b` that goes to 0, or an infinite one, and :math:`\hat u` cannot run off beside a :math:`\hat b` that does not, as they would tend to a step or a flat law
(that with the chance 0 or 1 at every age is one) with the same :math:`S`, which the proof of case 2 of Theorem 16 shows to be beaten. So they are a closed and bounded set, and two with one :math:`\hat b` can
be told apart by the least :math:`\hat u`.)

*There is one.* In the three plans the first age is that of a failure, and each age is. So :math:`0 < p_1 < \dots < p_k < 1`, and Theorem 16, 2 applies.

*The ratios.* With the plan's second property in Theorem 27 the :math:`z_i` have a law without :math:`u` and :math:`b`, so :math:`(U^*, B^*)` has too. For the interval it
is left to show that no single value has a chance above 0. Write the different ages as :math:`z_i = \alpha + \beta v_i` with :math:`v_1 = 0`, :math:`v_2 = 1`. They have a density, so given the :math:`v_i` the pair
:math:`(\alpha, \beta)` has one. By the first claim :math:`B^* = \beta B(v)` and :math:`U^* = \alpha + \beta U(v)`, where :math:`B(v) > 0` and :math:`U(v)` do not depend on :math:`(\alpha, \beta)`. So given the
:math:`v_i` neither :math:`\beta B(v)` nor :math:`(\alpha - z + \beta U(v)) / (\beta B(v))` has a value of a chance above 0. The rest is as there. :math:`\blacksquare`

For the Exponential and the Rayleigh the same holds with :math:`b` alone, by Theorem 26.

*What it asks for.* The best answer. A search that ends in a higher valley gives another number, and the theorem says nothing of it, unless its start and
its steps are moved and stretched with the ages too. Where ``maximum_check()`` proves the fit, no member is better by more than the gap that it reports.

*Where it does not hold.* As for Theorem 27: an end at an age set beforehand, units still running at ages of their own, found failed, in intervals or in windows, a grid and an
offset. A unit withdrawn before the first failure is of the second kind. Then :math:`p_1 = 0`, and there may be no best answer (Theorem 16, 3 and 4): by the first claim
whether there is one depends on the :math:`z_i` alone, so its chance is still free of the truth if their law is. Bounds would then have to be given on condition that there is
one, with the simulated samples that have none left out.

*Other measures.* The proof uses of :math:`S` only that the matched members are in the same order on the matched data. That is true of the likelihood, which changes by :math:`- \log b` for each failure at a known age (on the scale of :math:`y`; for the ages themselves by one more number that is the same for all members),
and of the spacings of ages that all differ, which do not change. So the ratios of those fits are pivots as well for these plans, where there is a best answer.

**Theorem 33.** (The best answer goes to the truth.) *Let* :math:`n` *independent units come from* :math:`(u, b)`, *in one of the four cases of Theorem 29. With probability 1 there is a best answer
from some* :math:`n` *on, and every choice of one for each* :math:`n` *goes to* :math:`(u, b)` *as* :math:`n \to \infty`. *So does every choice of members with* :math:`S / n \to 0`.

*Proof.* By Theorem 32 let :math:`u = 0`, :math:`b = 1`. Let :math:`x_i` be the different ages on this scale, at most :math:`n`, and :math:`F_\theta` a member's chances.

*The truth fits:* :math:`S(0, 1) / n \to 0`. In case 4, which has 1 and 3 in it, let :math:`\varepsilon > 0`. There is an :math:`a` with :math:`\bar G(a) > 0` and at most the chance :math:`\varepsilon` of an age above it: the last age that
can be, if it has a chance above 0, and else one a little before. The middle part of the proof of Theorem 29 shows that :math:`p` goes to :math:`\Phi` uniformly up to :math:`a`. The terms of the ages above :math:`a` are at
most 1 each, and at most about :math:`\varepsilon n` in number. So :math:`S(0, 1) / n` is below :math:`2 \varepsilon` in the end. In case 2 the points are some of those of the complete sample, with the same chances.

*What fits is near the truth.* Let :math:`\theta_n` have :math:`S(\theta_n) / n \to 0`. As :math:`(F_\theta - \Phi)^2 \le 2 (F_\theta - p)^2 + 2 (p - \Phi)^2`,

.. math:: \frac1n \sum_i \left( F_{\theta_n}(x_i) - \Phi(x_i) \right)^2 \le \frac2n \left( S(\theta_n) + S(0, 1) \right) \to 0 .

The failures have a continuous law of a mass above 0. (In case 2, on each part of the sequence on which :math:`r_n / n` has a limit.) So there are two stretches of ages, :math:`I` and :math:`I'`, bounded, with a gap between them, that each hold more than some share :math:`\eta n` of failures in the end, all at different ages.
In each there is then an age, :math:`x_n` and :math:`x'_n`, at which :math:`F_{\theta_n} - \Phi \to 0`, as the least square there is at most the sum over :math:`\eta n`. On the two stretches :math:`\Phi` is between two numbers inside :math:`(0, 1)`, and
in the end :math:`F_{\theta_n}(x_n)` and :math:`F_{\theta_n}(x'_n)` are between two others a little further out, where :math:`\Phi^{-1}` is uniformly continuous. So the line :math:`z = (x - \hat u) / \hat b` of :math:`\theta_n` has :math:`z(x_n) - x_n \to 0` and :math:`z(x'_n) - x'_n \to 0`. As :math:`x'_n - x_n` is at least the gap, its slope goes to 1, and then :math:`\hat u \to 0`.

*There is a best answer.* Take a closed disc about :math:`(0, 1)` in the half plane :math:`\hat b > 0`. If for infinitely many :math:`n` some member outside it had :math:`S \le S(0, 1)`, these would have :math:`S / n \to 0` and not go to the truth. So
from some :math:`n` on all members outside are worse than the truth, which is inside, where :math:`S` is continuous and has a least value. The best answers have :math:`S \le S(0, 1)`, and go to the truth. :math:`\blacksquare`

No moment is asked for: a square of a difference of chances is at most 1. For the Exponential and the Rayleigh one stretch is enough, and the proof is the same.

*Several valleys* do no harm to the best answer, but fits in another valley do not go to the truth if their :math:`S / n` stays above some number above 0. **Not proven:** that for large :math:`n` there is no other valley; and Theorem 33 for late entry, and for units found
failed, intervals and windows, whose chances are Turnbull's.



Regressions by estimating equations
-----------------------------------

AdditiveHazards and AalenAdditive
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lin and Ying's equations are :math:`A \beta = b`, with

.. math::

    A = \int \sum_{\text{at risk}} (Z_i - \bar Z(t)) (Z_i - \bar Z(t))^{\mathsf T} dt , \qquad
    b = \sum_{\text{events}} (Z_i - \bar Z(t_i)) .

**Theorem 19.** *They always have a solution. It is the only one if and only if*
:math:`A` *has full rank. The solutions are the lowest points of the parabola*
:math:`P(\beta) = \frac 12 \beta^{\mathsf T} A \beta - b^{\mathsf T} \beta`.
*With* :math:`A` *of full rank and* :math:`r = A \beta - b`, :math:`P(\beta) -
\min P = \frac 12 r^{\mathsf T} A^{-1} r`.

*Proof.* Let :math:`A d = 0`. Then :math:`d^{\mathsf T} A d = 0`, so at almost
every time all units at risk have the same :math:`d^{\mathsf T} Z`. A unit with
an event at :math:`t_i`, and all those at risk with it, were at risk for some
time just before. So :math:`d^{\mathsf T} (Z_i - \bar Z(t_i)) = 0` for each
event, and :math:`d^{\mathsf T} b = 0`. As :math:`A` is symmetric, a :math:`b`
at right angles to everything that :math:`A` takes to 0 is some :math:`A \beta`.
The rest is completing the square. :math:`\blacksquare`

The fit is the solution of a linear system, so there is nothing to climb, and
the last formula is the ceiling.

An AalenAdditive fit is, at each event time, the least-squares fit of the events
on the covariates of the units at risk: one answer if these have full rank, by
the same argument as Theorem 1. It stops before the first event time at which
they do not. It is a formula, and no more is checked of a fit.

RankAFT
~~~~~~~

Let :math:`e_i = Y_i - \gamma^{\mathsf T} Z_i` be the residuals,
:math:`d_{ij} = e_j - e_i`, :math:`r_{ij}^2 = (Z_i - Z_j)^{\mathsf T} \Gamma
(Z_i - Z_j)` with :math:`\Gamma` a fixed positive definite matrix, and
:math:`\Phi`, :math:`\varphi` those of a Normal. With Gehan weights the smoothed
loss is a sum, over each failure :math:`i` and each unit :math:`j`, with weights
above 0, of

.. math::

    \eta(d; r) = d \, \Phi(d / r) + r \, \varphi(d / r) = E \left[ (d + r N)^+ \right] .

No covariate, and no mix of them, is constant (the fit leaves such ones out).

**Theorem 20.** *The loss has a lowest point if and only if there is no
direction* :math:`c` *in which every failure has the lowest value of*
:math:`c^{\mathsf T} Z` *among all units, and some unit a higher one. There is
then exactly one, and no other point with a slope of zero.*

*Proof.* :math:`\eta` is increasing and convex in :math:`d`, goes to 0 as
:math:`d \to -\infty`, and is at least :math:`d`. (A pair with the same
covariates does not depend on :math:`\gamma` and is left out.) Along
:math:`\gamma + \lambda c`, :math:`d_{ij}` is linear in :math:`\lambda` with the
slope :math:`c^{\mathsf T} (Z_i - Z_j)`. *If there is such a* :math:`c`, no
slope is above 0 and one is below, so from every point the loss falls along
:math:`c`: none is the lowest. *If there is none*, take any :math:`c \ne 0`.
Some pair has a slope above 0. Otherwise every failure would have the lowest
value, and as no unit has a higher one :math:`c^{\mathsf T} Z` would be
constant. So the loss, a convex function, goes to infinity along every line from
a point. Then the points at which it is at most some number are a closed and
bounded set, and it has a lowest point.

*Only one.* The second derivative is the sum of :math:`(Z_i - Z_j)(Z_i -
Z_j)^{\mathsf T} \varphi(d_{ij} / r_{ij}) / r_{ij}` with weights above 0, over a
failure :math:`i` and all :math:`j`. A :math:`c` that it takes to 0 has
:math:`c^{\mathsf T} Z_j = c^{\mathsf T} Z_i` for every :math:`j`, so
:math:`c = 0`. It is positive definite, and the loss strictly convex.
:math:`\blacksquare`

By the proof of Theorem 4 of the likelihood page a climb (downhill) reaches it
from any start.

**Theorem 21.** (The fit in hand.) *Let* :math:`U` *be the slope and* :math:`H`
*the second derivative of the loss at a point,* :math:`k = -H^{-1} U` *and*
:math:`\kappa^2 = k^{\mathsf T} \Gamma^{-1} k`. *If*
:math:`\kappa \le 2.5 \cdot 10^{-5}` *and no pair has*
:math:`|d_{ij}| / r_{ij} > 1 / (1000 \kappa)`, *the loss is nowhere lower than
at the point by more than* :math:`0.51 \, U^{\mathsf T} H^{-1} U`.

*Proof.* The function :math:`\eta` lies above each of its tangents. As
:math:`\eta' = \Phi(d / r)` takes every value :math:`\lambda` in (0, 1), there
is one with each such slope. Give the pair :math:`i, j` the slope

.. math::

    \lambda = \Phi(q) + \varphi(q) \, \frac{x^{\mathsf T} k}{r} , \qquad q = \frac dr , \quad x = Z_i - Z_j .

The sum of :math:`\lambda x` with the weights is :math:`U + H k = 0`. So the sum
of these tangents does not depend on :math:`\gamma`: it is one number, and the
loss is nowhere below it. At the point a tangent of slope :math:`\lambda` is
below :math:`\eta` by

.. math::

    \int_{q'}^{q} \{ \Phi(\tau) - \lambda \} \, r \, d\tau \le \frac{r \, (\lambda - \Phi(q))^2}{2 \, \varphi_{\min}} , \qquad \Phi(q') = \lambda ,

with :math:`\varphi_{\min}` the least density between :math:`q` and :math:`q'`.
By the inequality of Cauchy and Schwarz
:math:`|x^{\mathsf T} k| / r \le \kappa`. While :math:`|q'' - q| \le 2 \kappa`
the log of :math:`\varphi` changes by at most :math:`2 \kappa (|q| + 2 \kappa)
\le 1 / 500 + 4 \kappa^2 < 1/490`. So over that length :math:`\Phi` changes by
more than :math:`\kappa \varphi(q)`: :math:`\lambda` is reached within it, is
inside (0, 1), and :math:`\varphi_{\min} \ge \varphi(q) (1 - 1/490)`. Added up,
the loss at the point is above the number by at most

.. math::

    \frac{1}{2 (1 - 1/490)} \sum \frac{\varphi(q)}{r} (x^{\mathsf T} k)^2 < 0.51 \, k^{\mathsf T} H k = 0.51 \, U^{\mathsf T} H^{-1} U . \qquad \blacksquare

**Not proven:** the case of a pair further out. It has :math:`|q| > 40` and
:math:`\varphi(q) < 10^{-347}`, which the code takes as 0. Nor is a bound on the
rounding of :math:`U` and :math:`H`.

*Log-rank weights.* The same direction :math:`c` as in Theorem 20 leaves the
smoothed equations without a root: the product of their function with :math:`c`
is a sum of terms :math:`c^{\mathsf T} (Z_i - Z_j) \le 0` with weights above 0,
and one below 0. **Not proven:** that there is a root otherwise, how many there
are, and that the iteration reaches one. The function is not known to be the
slope of a loss.

CoxAalen
~~~~~~~~

**Theorem 22.** *Let the additive covariates only divide the units into groups:
together with a constant they span every function of the group. (One covariate
with the values 0, 1 and 2 does not.) Then the equations for* :math:`\beta` *are
the slope of the log partial likelihood of a Cox model stratified by the groups,
with Breslow's rule for ties.*

*Proof.* At an event time let :math:`W` hold the
:math:`n_i e^{\beta^{\mathsf T} Z_i}` of the units at risk. The equations sum
:math:`Z_i - \tilde Z_i` over the events, where :math:`\tilde Z` is the
least-squares fit of :math:`Z` on the additive covariates and the constant, with
the weights :math:`W`. These span the vectors that are constant in each group.
So :math:`\tilde Z_i` is the mean of :math:`Z` with the weights :math:`W` over
the units at risk in the group of :math:`i`. That is the term of the stratified
score. :math:`\blacksquare`

So what is proven of a stratified Cox model holds: one peak at most, and the
ceiling of ``CoxPH``. When a Cox model has a best answer is not proven on this
page.

*With other additive covariates* there can be several roots. Ages 0.253, 0.42,
1.453, 2.703, 2.886 and 14.371, the first and the third still running, with the
additive covariate -1.6, -0.2, -1, 1.6, -0.4 and 2.1 and the multiplicative one
3.3, 0.5, 5.1, -0.4, 0.4 and -1.4, have roots at -0.310 and -2.981, among
others. So **convergence** to one answer is false. **Not proven:** when there is
a root, and how many there can be.

QuantileRegression
~~~~~~~~~~~~~~~~~~

At each level the coefficients minimise

.. math::

    G(\beta) = \sum_i a_i (y_i - x_i^{\mathsf T} \beta)^+ + c_i (y_i - x_i^{\mathsf T} \beta)^- + g^{\mathsf T} \beta ,

with :math:`a_i, c_i \ge 0` and :math:`g` from the levels before.

**Theorem 23.** *A level has a best answer if and only if there are* :math:`l_i`
*with* :math:`-c_i \le l_i \le a_i` *and* :math:`\sum l_i x_i = g`. *For any
such* :math:`l`, :math:`G \ge \sum l_i y_i` *everywhere, and for the best one*
:math:`\min G = \sum l_i y_i`. *The best answer is the only one if the*
:math:`x_i` *with* :math:`-c_i < l_i < a_i`, *for that best* :math:`l`, *have
full rank.*

*Proof.* Each term is at least :math:`l_i (y_i - x_i^{\mathsf T} \beta)`, as
this is a line through 0 with a slope between the two of the term. Added up, the
terms in :math:`\beta` cancel. So :math:`G` is bounded below if such an
:math:`l` exists. :math:`G` is the least value of a linear programme for each
:math:`\beta`, and a linear programme that is bounded below has a best answer.
If no such :math:`l` exists, the dual programme has no feasible point, and as
the first one has, it is unbounded. The equality is the duality of linear
programmes. At a best :math:`\beta` every term is equal to its line, which for
:math:`l_i` strictly between the two slopes needs
:math:`y_i = x_i^{\mathsf T} \beta`. With full rank these equations have one
solution. :math:`\blacksquare`

The difference :math:`G(\beta) - \sum l_i y_i` is the ceiling for a level of the
fit in hand. Where a level has no best answer the process stops.

*It is a proof level by level.* Several answers can be equally good: the median
of 1, 2, 3 and 4 is any number from 2 to 3. The levels after start from the one
chosen, and there is no one measure of which the whole process is the best.

BuckleyJames
~~~~~~~~~~~~

One round takes slopes :math:`\gamma`, puts in the place of each censored log
age its mean beyond that age under the Kaplan-Meier estimate of the residuals,
and fits a line, whose slopes are :math:`\gamma'`. A solution has
:math:`\gamma' = \gamma`.

**Theorem 24.** *While no two residuals change places* :math:`\gamma'` *is a
linear function of* :math:`\gamma`, *with a constant. So on such a piece the
solutions are those of one linear system that lie in the piece.*

*Proof.* The weights of the Kaplan-Meier estimate depend on the order of the
residuals alone. So the imputed values are mixes, with fixed weights, of
residuals, which are linear in :math:`\gamma` with a constant, and least squares
is linear in the values. :math:`\blacksquare`

Between pieces :math:`\gamma'` can jump, over :math:`\gamma` too. So the
equations can have no solution, or several.

- *None:* log ages of the times 5.96, 0.13, 0.92, 2.81, 3.92 and 1.97 with a
  covariate of 2, 1, 0, 2, 0 and 3, the first and the last two still running.
  The iteration goes round a cycle, and the fit reports its middle.
- *Two:* times 1.4, 0.81, 0.46, 0.68, 0.42, 1.11, 3.87 and 0.66 with a covariate
  of 2, 0, 1, 3, 1, 1, 1 and 2, the last still running, have the solutions
  :math:`\gamma` = 0.0169 and 0.0363. (SurPyval's coefficients are
  :math:`-\gamma`.)

With one covariate there are finitely many pieces, and either is checked by
solving one linear equation on each. So there is neither existence, nor one
answer, nor **convergence**. **Not proven:** a condition on the data under which
there is a solution. For the fit in hand the linear system of its own piece is
solved, and the distance between its solution and the fit is given.


What each theorem allows
------------------------

The fit names a theorem only where what was fitted is what the theorem speaks
of. Any other fit says "argued", or "not known".

- *Counts* :math:`n`: all of the theorems. A row with a count is that many
  units.
- *Weights* that are not counts: none. These methods and regressions refuse
  them.
- *A window* (``t``, ``tl``, ``tr``): Theorem 25 for the Exponential and the
  Rayleigh, one for all units, and none for a Uniform or any other family by
  spacings; and the
  plots of Theorems 1 to 3, which take the plotted positions as they are given.
  Least squares take one for all units or one of its own for each, by Theorems 35 and 36 in the place of
  16 to 18 and 26, and for a Weibull with an offset by Theorems 43 to 48 in the place of 40 to 42. So do moments, by Theorems 37 to 39 in the place of Theorem 4, without an offset.
- *An offset*: Theorems 2, 3, 5, 10 to 15, 30, 31, 34, 34a and 40 to 42, with 41a; and in windows 43 to 48.
- *Ranges* (interval censoring) by spacings: Theorems 6 to 8, 10 to 15, 34 and 34a.
- *A sample from a member of the family*: Theorems 27, 29, 32 and 33, for the plans that they name. They say nothing of one
  fit in hand. Theorem 28 is about any plot.
- *A parameter held at a value*: only that a fit by spacings is the best on what
  is left (Theorem 6 and the paragraph on it). That there is a best answer is
  then not claimed by a theorem.
- *Units withdrawn before the first failure*: Theorem 16 says when.
- *A penalty* on an AdditiveHazards fit: none.
- *Ties*: all. Theorem 22 is with Breslow's rule, which is the one that it uses.


What is not proven here
-----------------------

- *Plots:* the most peaks over the offsets of four ages or more; a bound on rounding in the ceilings; that
  the line goes to the truth with late entry, and with censoring for some positions.
- *Moments:* that the search has no other low point; how far the parameters are
  from the solution when the moments nearly match; a fixed parameter, but for the shape of a Weibull in
  windows; the families with three parameters or more; in windows, when there is a solution for the
  families but the Weibull, Exponential and Rayleigh, and those with the likelihood's equations (the
  Normal and the LogNormal), that a Weibull is the only one where one window lies inside another, and an offset.
- *Spacings:* the most peaks over the offsets; what Theorems 34 and 34a leave open of data with an
  offset; a bound on rounding in the ceilings; in a window with an offset, shapes below 1 and the data that the cells do not settle; of fits in a window without one, what is open of the
  likelihood of their made-up rows (:doc:`/proofs/truncated`); when there is a best answer with a parameter
  held at a value; the BirnbaumSaunders, Gamma, Beta and Gompertz, which are
  left to their likelihood; the families with three parameters or more.
- *Least squares:* the most valleys; that the best answer goes to the truth with late entry, and on Turnbull's chances; case 4 of Theorem 16 for the Weibull and
  the Gumbel by the ages alone (there is a best answer exactly if some member is no worse than the
  step), and for the others at the distances left open; rounding, and the
  numbers 0.61 and 0.17, and the GumbelLEV's 0.60 (Lean has that of the Weibull and the Gumbel); in
  windows, that the fit of a Normal, Logistic, LogNormal or LogLogistic is the best, and both of a Gamma; an offset of any
  family but the Weibull; the data on which no cover with an offset ends; a parameter held at a value; the
  families not named.
- *Regressions:* log-rank weights, a CoxAalen with additive covariates that are
  more than groups, and BuckleyJames: when there is a root, how many, and
  whether the iteration gets to one; the data for which a stratified Cox model
  has a best answer.