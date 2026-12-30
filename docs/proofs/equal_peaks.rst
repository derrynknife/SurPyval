:orphan:

When a Weibull Has Two Peaks, and When They Are Equally High
============================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean:** every theorem of this page. :doc:`/What Is Proven` says what that
means.

.. (the end of what Lean has)

*In plain words.* The likelihood of a Weibull can have more than one peak, and two of them can be *exactly*
equally high. Then two different Weibulls fit the data equally well, and nothing in the data says which to
take. This page says when. For two groups that were each inspected once, one watched from new and one that joined late, there is a rule to work out by hand
(Theorem 1). Where the second is known only because it failed, there is one with a maximum to find by computer (Theorem 2). For any mix of failures, censoring and truncation there is a test (Theorem 4), and five equations
that a tie has to satisfy (Theorem 5). Equal peaks are no accident of rounding: they are there for whole ranges of ordinary data.

A Weibull has the shape :math:`b` and the hazard up to the age :math:`t` is :math:`h t^b`, :math:`h > 0`. So the
chance to be working still at :math:`t` is :math:`e^{-h t^b}`, and the scale is :math:`h^{-1/b}`. A *peak* is a Weibull that is
more likely than every other near it, in both parameters at once. A *best answer* is one than which none is more likely.

An example to check by hand
---------------------------

- Group A: 32 units watched from new, and looked at once, at 4 years. 31 had failed.
- Group B: 20 units that were working at 1 year, when they joined, and looked at once, at 2 years. 10 had
  failed.

A Weibull that gives exactly the shares seen has :math:`h 4^b = \log 32 = 5 \log 2` and :math:`h (2^b - 1) = \log 2`.
With :math:`u = 2^b` that is :math:`u^2 = 5 (u - 1)`, so :math:`u = (5 \pm \sqrt 5) / 2`:

.. list-table::
   :header-rows: 1

   * -
     - Shape
     - Scale (years)
     - Failed by 4 years
     - Failed by 2, if working at 1
   * - One
     - 0.4667
     - 0.2789
     - 31/32
     - 1/2
   * - The other
     - 1.8552
     - 2.0469
     - 31/32
     - 1/2

Both give exactly the shares seen. No distribution of the age at failure, of any kind, can make these data more likely, if it is the same for all units and one unit says nothing of another. So both are
best answers, and their likelihoods are the same number.

Two inspected groups
--------------------

Group A is watched from new and looked at once, at the age :math:`y`. Group B was working at the age :math:`l > 0` when it
joined, and was looked at once, at :math:`x > l`. In both, some units had failed and some had not. Let

.. math::

    k = \frac{\log(\text{share of A still working})}{\log(\text{share of B still working})}, \qquad
    r = \frac{\log(x / l)}{\log(y / x)}, \qquad K = \frac{(1 + r)^{1 + 1/r}}{r},

:math:`r` and :math:`K` for :math:`y > x` only.

**Theorem 1.** (a) *For* :math:`y > x` *and* :math:`k > K` *there are exactly two peaks. They are equally high, both are best
answers, and both give each group exactly the share seen.* (b) *For* :math:`y > x` *and* :math:`k \le K` *there is exactly one peak. It
is the only best answer, and its shape is* :math:`\log(1 + r) / \log(x / l)`. (c) *For* :math:`y < x` *there is exactly one peak, and it is the
only best answer.* (d) *For* :math:`y = x` *the same holds if* :math:`k > 1`, *and if* :math:`k \le 1` *there is no peak and no best answer.*

*Proof.* Let :math:`z_A = h y^b` and :math:`z_B = h (x^b - l^b)` be the hazards that the two groups went through. The log-likelihood is
:math:`G_A(z_A) + G_B(z_B)`, where for :math:`f` units failed and :math:`s` still working :math:`G(z) = f \log(1 - e^{-z}) - s z`. Its slope is
:math:`(f + s - s e^z) / (e^z - 1)`, so it climbs strictly up to :math:`c = \log((f + s) / s)`, the hazard that gives the share seen, and
falls strictly after it. So :math:`k = c_A / c_B`. The slope is also :math:`f / (e^z - 1) - s`, which falls,
and :math:`G` goes to minus infinity at both ends. So the log-likelihood is strictly concave in :math:`h`, and each shape has exactly one best :math:`h`.

The ratio :math:`R(b) = z_A / z_B = y^b / (x^b - l^b)` does not depend on :math:`h`. *Of two shapes with* :math:`R` *on the same
side of* :math:`k`, *the one with* :math:`R` *nearer to* :math:`k` *has the higher best likelihood.* For, let :math:`p < q \le k` be the two ratios, and
:math:`z` any hazard of B at the first.

- If :math:`z < c_B`, take :math:`c_B` at the second: :math:`G_B` is higher, and :math:`p z < q c_B \le c_A`, so :math:`G_A` is too.
- If :math:`z \ge c_B` and :math:`q z \le c_A`, take :math:`z`: :math:`G_B` is the same and :math:`G_A` higher.
- If :math:`z \ge c_B` and :math:`q z > c_A`, take :math:`c_A / q`, which is below :math:`z` and at least :math:`c_B`: :math:`G_B` is higher, and :math:`G_A` at its
  highest.

So every value at the first shape is below some value at the second, and as each shape has a best :math:`h` the best at the first is
below the best at the second. For :math:`p > q \ge k` change the two groups over. In the same way a shape with :math:`R = k` is above every
other: there one :math:`h` gives both groups their highest value.

The slope of :math:`\log R` is :math:`[x^b \log(y / x) - l^b \log(y / l)] / (x^b - l^b)`.

- For :math:`y > x` it is below 0 for :math:`(x / l)^b < 1 + r` and above 0 for :math:`(x / l)^b > 1 + r`. So :math:`R` comes down from infinity, turns once, where it is
  :math:`K`, and goes back to infinity. If :math:`k > K` it passes :math:`k` twice, and the best likelihood at a shape climbs up to the first pass, falls to
  the turn, climbs up to the second pass and falls after it. If :math:`k \le K` it climbs up to the turn and falls after it.
- For :math:`y < x` it is below 0, and :math:`R` falls from infinity to 0. It passes :math:`k` once. For :math:`y = x` it falls from infinity to 1, which it
  does not reach. So it passes :math:`k` if :math:`k > 1`; and else the best likelihood climbs for ever.

The peaks of the likelihood are one to one with those of its best value at each shape (``counting_peaks``, Theorem 1).
:math:`\blacksquare`

**Units seen only because they failed.** Let group B be units that are in the data only because they had failed by the age :math:`t`.
Of them the share :math:`p_B` had failed by :math:`x < t`, and the rest had not, :math:`0 < p_B < 1`. Group A is as before, and :math:`p_A` is its share failed.

**Theorem 2.** (a) *A Weibull that gives both shares exactly is a best answer, and if there is one, every best answer
does.* (b) *For* :math:`y \ge x` *there is one at most.* (c) *For* :math:`y < x` *let* :math:`a = \log(x / y) / \log(t / x)` *and*

.. math::

    C = \max_{0 < v < -\log(1 - p_B)} v \, S(v)^{-a}, \qquad S(v) = \frac{1}{v} \left[ -\log \left( 1 - \frac{1 - e^{-v}}{p_B} \right) \right] .

*Then exactly two Weibulls give both shares if* :math:`-\log(1 - p_A) < C`, *exactly one if it is* :math:`C`, *and none if it is
above* :math:`C`. *So below* :math:`C` *there are exactly two best answers, equally high, and each is a peak.*

*Proof.* (a) The log-likelihood is :math:`G_A(h y^b) + G_B(-\log(1 - P))`, with :math:`P` the share that the Weibull gives group B. Each term is highest at
the share seen and nowhere else.

(c) Let :math:`v` and :math:`w` be the hazards at :math:`x` and at :math:`t`. Group B has its share if and only if :math:`1 - e^{-w} = (1 - e^{-v}) / p_B`. This gives
one :math:`w > v` for each :math:`v` below :math:`-\log(1 - p_B)`, and none for others. The shape is then :math:`b = \log(w / v) / \log(t / x)`, and the hazard of group A
is :math:`v (y / x)^b = v (w / v)^{-a}`. So the Weibulls wanted are one to one with the :math:`v` at which

.. math:: H(v) = (1 + a) \log v - a \log w

is :math:`\log(-\log(1 - p_A))`. As :math:`dw / dv = (e^w - 1) / (e^v - 1)`,

.. math:: v H'(v) = 1 + a - a D, \qquad D = \frac{(e^w - 1) / w}{(e^v - 1) / v} .

:math:`D > 1`, since :math:`(e^z - 1) / z` climbs. And :math:`D` climbs with :math:`v`: with :math:`m(z) = z / (1 - e^{-z}) - 1`, which is above 0 and climbs, :math:`v` times the
slope of :math:`\log D` is :math:`D m(w) - m(v) > 0`. So :math:`H'` is 0 at one :math:`v` at most. For :math:`a > 0`, :math:`H` goes to minus infinity at both ends: at 0 as :math:`H < \log
v`, and at the other end as :math:`w` grows without limit. So it has a highest value, :math:`\log C`. Every lower value is taken on both sides of it, and three times would give two places
with :math:`H' = 0`. The highest is taken once, for the same reason. With two such Weibulls, these are all the best answers, by (a). So near each of them every other
Weibull is less likely, and each is a peak.

(b) For :math:`a \le 0`, :math:`v H'(v) = 1 + a (1 - D) \ge 1`, and :math:`H` takes each value once at most. :math:`\blacksquare`

That no Weibull gives both shares does not mean that there is no best answer. The theorem says nothing of that, nor of other, lower peaks.

**Why late entry and cut-offs do it.** The Weibulls that give one group, looked at once, its share are a line in the plane of :math:`b` and :math:`\log h`. For units
watched from new, and in the data whether they failed or not, it is straight: :math:`\log h = \log c - b \log x`. Two different straight lines meet once at most. Late entry and cut-offs bend it, and a bent
line can meet another twice. That is why two such groups can tie. That there is never a second peak of any kind without late entry and cut-offs is Theorem 3 (b). (With a single age in the data, and no failure at a known age, there is no peak at all.)

When there is more than one peak: any data
------------------------------------------

The data are now any rows that make sense: failures at known ages, units still running, units found failed, failures in a range, each
with late entry, a cut-off, both or neither, and with any counts. The *window* of a unit goes from the age at which it came under watch to the age by which it had to fail to be in the data: without late entry it starts at 0, and
without a cut-off it has no end. Some row says more than that its unit is in its window. Let :math:`g(b)` be the highest
log-likelihood at the shape :math:`b`, over all scales.

**Theorem 3.** *There is one peak at most* (a) *for failures at known ages, one at least, and units still running, with or without late
entry, but without cut-offs, and* (b) *for any data without late entry and cut-offs, if a failure has a known age or if two different ages above 0 are in the
data.*

*Proof.* These are ``one_top_followed`` and
``one_top_no_windows`` in ``docs/proofs/lean``. :math:`\blacksquare`

A *hump* is three shapes :math:`b_1 < b_2 < b_3` with :math:`g(b_1) < g(b_2) > g(b_3)`, where every shape from :math:`b_1` to :math:`b_3` has a best scale.

**Theorem 4.** (a) *There is more than one peak if and only if there are two humps, one ending where the other starts or before.*
(b) *If every shape has a best scale, that is five shapes, from small to large, with* :math:`g` *low, high, low, high, low:*

.. math:: g(b_1) < g(b_2) > g(b_3) < g(b_4) > g(b_5) .

(c) *Every shape has one if some unit is known to have failed, in a window without an end, and some unit is known to have lived past
the start of its window.*

*Proof.* The peaks are one to one with those of :math:`g` over the shapes that have a best scale, an open set, and :math:`g` is analytic there (``counting_peaks``, Theorems 1 and 2; the best scale is, by the implicit
function theorem, as the second derivative in the rate is below 0). In a hump :math:`g` has a highest point, not at an end, and as it is not constant that is a peak. Two humps in turn give
two. The other way, a peak of :math:`g` has a hump around it, as narrow as one likes. Two peaks have two shapes (one best scale at each), so there are two humps that do not
overlap. For (b), five shapes are two humps with :math:`b_3` in both; and of the two shapes between two humps take the one where :math:`g` is lower. (c) is a part of Theorem 19 of
``counting_peaks``, with :math:`u = x^b`. :math:`\blacksquare`

So five numbers prove that there are at least two peaks, if every shape has a best scale. Each is the highest over *all* scales. For the data of Theorem 3 there is one peak at most. For others I know of no
formula in the data alone that counts the peaks, but for those of Theorem 1. (For those of Theorem 2 there are at least two peaks below :math:`C`.) Where (c) does not apply, some shapes may have no best scale, and (a) is the test.

*Without a best scale five shapes prove nothing.* Take 10 units that failed at 1 year and are known only because they had failed by 10 years, and 10 units watched from new that are still working at 1.2 years:

.. list-table::

   * - Shape
     - 0.2
     - 0.4343
     - 0.7
     - 7
     - 100
   * - :math:`g`
     - -20.70
     - -18.34
     - -19.36
     - -5.76
     - -146.27

That is low, high, low, high, low, but there is one peak, at the shape 7.01 (by computation, not proven). At the shape 0.4343 no scale is best: the likelihood climbs as the scale grows without end. For, with :math:`b = 1 / \log 10`,
its slope in :math:`h` at :math:`h = 0` is :math:`10 (e / 2 - 1) - 10 \cdot 1.2^b < 0`, and it is concave in :math:`h`.

When two peaks are equally high: any data
-----------------------------------------

Let row :math:`i` stand for :math:`n_i` units, and let :math:`L_i(w)` be what one of them adds to the log-likelihood of a Weibull :math:`w`.

A *level point* is a Weibull at which the likelihood has the slope 0 in every direction.

**Theorem 5.** *Two Weibulls* :math:`v` *and* :math:`w` *are both level points of the likelihood and equally high if and only if*

.. math::

    \sum_i n_i \, \partial L_i(v) = 0, \qquad \sum_i n_i \, \partial L_i(w) = 0, \qquad \sum_i n_i \left[ L_i(v) - L_i(w) \right] = 0 ,

*the first two each for the scale and for the shape: five equations, all of them linear in the counts. Every peak is a level point.*

*Proof.* The log-likelihood is :math:`\sum_i n_i L_i`. It has a slope everywhere, and at a peak that is 0. :math:`\blacksquare`

*Three or more* are equally high level points if and only if each is a level point and as high as the first: :math:`3 m - 1` equations for :math:`m` of them, all linear in the counts. There are
such data. The Weibulls with the scale 5 and the shapes 0.5, 1.5 and 4.5 are three equally high peaks, and the highest, for these weights:

.. list-table::
   :header-rows: 1

   * - Under watch from
     - In the data if failed by
     - Looked at, at the age
     - Failed
     - Weight
   * - 0
     - 8
     - 5
     - yes
     - 30.0482819632
   * - 0
     - 13
     - 5
     - yes
     - 174.664913893
   * - 0
     - (any)
     - 5
     - yes
     - 294.372269445
   * - 8
     - (any)
     - 13
     - yes
     - 37.9367524812
   * - 0
     - (any)
     - 2
     - no
     - 28.421695989
   * - 0
     - (any)
     - 4
     - no
     - 166.400050779
   * - 1
     - (any)
     - 4
     - no
     - 100.833891624
   * - 3
     - 13
     - 5
     - no
     - 134.623075433
   * - 3
     - 13
     - 6
     - no
     - 32.6990683939

(This is computed in 40 digits, not proven: the weights are the one solution of the eight equations that adds to 1000. Whole numbers near them do not tie.)

*Of several peaks any two or more can tie, and the others can be higher or lower.* The equations speak only of the Weibulls that are put into them. So they do not say that a tie is one of best answers: for that nothing else may be
higher, neither another peak nor what the likelihood climbs to towards an end that no Weibull reaches. Nor do they say that the Weibulls are peaks (a level point can be a pass between two). And they are a test of given Weibulls: to find them one
still has to search.

**Theorem 6.** *There are two kinds of tie.* (a) Row by row. *If every row is equally likely under* :math:`v` *and* :math:`w`, *these two are equally high for all
counts.* (b) Knife-edge. *If row* :math:`i` *is more likely under* :math:`v` *than under* :math:`w`, *and they are equally high, then with any more units in that row* :math:`v`
*is higher, and with any fewer* :math:`w` *is.* (c) *With all other rows held, there are countably many values of* :math:`n_i` *at most at which two best answers do not
agree on row* :math:`i`.

*Proof.* (a) and (b) are read off the sum. (c) Let :math:`v` be a best answer at a count :math:`m` and :math:`w` one at :math:`m' > m`. Add the two inequalities that say so:
:math:`(m' - m) [L_i(w) - L_i(v)] \ge 0`. So a best answer at a greater count makes the row no less likely. At each count in question the best answers leave a gap in the
values of :math:`L_i`, no two of the gaps overlap, and each holds a fraction. :math:`\blacksquare`

The counts are any numbers above 0 here, as weights are. Of whole numbers there are countably many anyhow, so (c) says something of weights alone.

*A tie of the first kind need not last.* The two Weibulls of (a) stay equally high, but at other counts they need not be the peaks any more, and the new peaks need not tie. The ties of Theorems 1 and 2 do last, for whole ranges
of counts: at the new counts there are two *other* Weibulls that give the new shares. A third group can end that. Take the two groups of the example, and 12 units that joined at 0.747813407402387 years and were looked at once, at
2.31154254594973 years. If 8 of them had failed, both Weibulls of the example give this group, too, its share, 2/3 (to all the digits given), and tie. With 7 or with 9 in place of 8, the log-likelihoods of the peaks are 0.0054 and 0.0038
apart, and in both cases the one with the lower shape is the higher. (This example is worked out in 40 digits, not proven.)

What it means for a fit
-----------------------

``Weibull.fit`` lists the other peaks in ``model.other_peaks`` and warns of one that fits as well, or nearly as well, as the fit. Two peaks count as equally high in the code if their log-likelihoods
are within 0.000001: the parameters are known to some 16 digits, and no computation can tell two heights apart that differ by less than it rounds. So a warning of two sets that fit "equally
well" can be of a tie, or of a difference too small for any data to matter.
