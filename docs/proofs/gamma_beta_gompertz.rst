:orphan:

Gamma, Beta, Gompertz and InverseGaussian
=========================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

This page proves, for these four families, what
:doc:`/Proofs That a Fit Has a Solution` proves for the families that are a
location and a scale: on which data there is a best answer, how many peaks the
likelihood can have, whether a climb gets to the best answer, and why a fit that
SurPyval calls ``"verified"`` is it. That page is called *the first page* here.
A step that is believed and not proven says *not proven*, in its place.

The likelihoods are not concave on every kind of data, and one of them can have
two peaks. So the last of the four statements carries the weight. It is a
ceiling over every parameter value that there is, worked out for the fit in hand.

The laws and the data
---------------------

An age is :math:`x > 0`, and for the Beta :math:`0 < x < 1`. Write
:math:`\bar x` for the end of the ages: :math:`\infty`, or 1 for the Beta. The
parameters used here are one-to-one with SurPyval's, and smooth both ways.

- **Gamma.** Shape :math:`k > 0`, rate :math:`r > 0`, density
  :math:`r^k x^{k-1} e^{-r x} / \Gamma(k)`.
- **Beta.** Shapes :math:`a, b > 0`, density
  :math:`x^{a-1} (1-x)^{b-1} / B(a, b)`.
- **Gompertz.** Hazard :math:`e^{\theta + s x}`, with :math:`s` and
  :math:`\theta` any numbers. The hazard sums up to :math:`H(x) = e^\theta W(0,
  x)`, with :math:`W(c, d) = \int_c^d e^{s t} dt`. For :math:`s < 0` some units
  never fail.
- **InverseGaussian.** The time at which a Brownian path with drift
  :math:`v = \sqrt\lambda / \mu > 0` first gets to the level
  :math:`h = \sqrt\lambda > 0`, with the density

  .. math:: f(x) = \frac{h}{\sqrt{2 \pi x^3}}
      \exp\left( - \frac{(h - v x)^2}{2 x} \right) .

There are finitely many rows. Row :math:`i`, of weight :math:`n_i > 0`, says that
its unit failed in the range from :math:`l_i` to :math:`r_i`, with
:math:`0 \le l_i < r_i \le \bar x`, or is an exact failure at the age
:math:`l_i = r_i`, inside the ages. A row that allows every age is left out. A
unit *found failed* has :math:`l_i = 0`, one *still running* has
:math:`r_i = \bar x`; both are *one-sided*. A range that is not one-sided is
*two-ended*. There is no truncation, but for late entry where that is said. An
exact failure adds the log of its density to the log-likelihood :math:`L`, a
range the log of its chance.

An age :math:`t` with :math:`0 \le t \le \bar x` *explains every row* if
:math:`l_i \le t \le r_i` for all :math:`i`. Say that the law *gathers at*
:math:`t` along a sequence of members if the chance of every closed set of ages
without :math:`t` goes to 0.

Four lemmas
-----------

**Lemma 1.** (Prekopa.) *Let* :math:`g(w, z) \ge 0` *be log-concave in the number*
:math:`w` *and the vector* :math:`z` *together. Then* :math:`\int g(w, z) \, dw`
*is log-concave in* :math:`z`. *So is the integral over the* :math:`w` *between
two ends that are linear in* :math:`z`.

*Proof.* Take :math:`z_0` and :math:`z_1` at which the integrals :math:`I_0` and
:math:`I_1` are above 0. Let :math:`T` be the rising map with
:math:`\frac{1}{I_0} \int_{-\infty}^{w} g(\cdot, z_0) = \frac{1}{I_1}
\int_{-\infty}^{T(w)} g(\cdot, z_1)`, so that :math:`T' = \frac{I_1}{I_0}
g(w, z_0) / g(T, z_1)`. At :math:`S = (w + T) / 2` and
:math:`z = (z_0 + z_1) / 2` we have :math:`g(S, z) \ge \sqrt{g(w, z_0) \, g(T,
z_1)}` and :math:`S' = (1 + T') / 2 \ge \sqrt{T'}`. So the integral at :math:`z`
is at least :math:`\int g(S, z) S' dw \ge \sqrt{I_1 / I_0} \int g(w, z_0) dw =
\sqrt{I_0 I_1}`. So the log of the integral, halfway between two points, is at least the mean
of its values at them. Every integral on this page is continuous in :math:`z`, and a continuous
function for which that holds is concave. A function that is 0 outside a convex set, and log-concave on it,
is log-concave: this is the second claim. :math:`\blacksquare`

**Lemma 2.** (A sharper law.) *Let* :math:`0 < t < \bar x`. *For every member of a
family, with the distribution function* :math:`F` *and the density* :math:`f`,
*there is another,* :math:`F_1` *and* :math:`f_1`, *with* :math:`F_1(t) = F(t)`,
:math:`F_1 < F` *before* :math:`t`, :math:`F_1 > F` *after it, and*
:math:`f_1(t) > f(t)`.

*Proof.* *Gamma.* Take the shape :math:`k + 1`. With the same rate the failure is
later (an exponential time is added), so :math:`F_1(t) < F(t)`; as the rate grows
without bound :math:`F_1(t) \to 1`. So some higher rate :math:`r_1` gives
:math:`F_1(t) = F(t)`. Then :math:`f_1 / f` is a constant times :math:`x
e^{-(r_1 - r) x}`, which rises from 0 and falls to 0 again.

*Beta.* Take :math:`a + 1`. With the same :math:`b` the ratio of the densities is
a constant times :math:`x`, so the failure is later, and as :math:`b \to \infty`
:math:`F_1(t) \to 1`. Some :math:`b_1 > b` gives :math:`F_1(t) = F(t)`, and
:math:`f_1 / f` is a constant times :math:`x (1-x)^{b_1 - b}`: up from 0, and down
to 0.

*InverseGaussian.* Take the level :math:`h + 1`. With the same drift it is passed
later, and as the drift grows :math:`F_1(t) \to 1`. Some :math:`v_1 > v` gives
:math:`F_1(t) = F(t)`, and :math:`\log(f_1 / f)` is a constant less
:math:`A / x + C x` with :math:`A, C > 0`: again up from 0 and down to 0.

In these three :math:`f_1 - f` is below 0, then above 0, then below 0: as both
have the integral 1, it cannot have one sign or change it once and the ratio go
to 0 at both ends. So :math:`F_1 - F` falls from 0, rises, and falls to 0. It is 0
inside at one age only, which is :math:`t`. That is in the stretch where it rises,
and not at an end of it, so :math:`f_1(t) > f(t)`.

*Gompertz.* Take :math:`s + 1`, and the :math:`\theta_1` with :math:`H_1(t) =
H(t)`. The ratio of the hazards is a constant times :math:`e^x`, so :math:`H_1 -
H` falls from 0 and then rises for ever, and is 0 at :math:`t`. So it is below 0
before :math:`t` and above 0 after, and the new hazard is the higher one at
:math:`t`. :math:`F = 1 - e^{-H}` and :math:`f(t)` is the hazard times
:math:`e^{-H(t)}`. :math:`\blacksquare`

**Lemma 3.** (One-sided rows.) *Let every row be one-sided, and let no age explain
every row. Let* :math:`x_1 < \dots < x_J` *be the ages of the rows,*
:math:`f_j` *the weight found failed by* :math:`x_j`, :math:`n_j` *that of all rows
at* :math:`x_j`, :math:`\hat p = \sum f_j / \sum n_j`, *and*

.. math:: E = \sum_j f_j \log \hat p + \sum_j (n_j - f_j) \log(1 - \hat p) .

*Then* :math:`0 < \hat p < 1`. *If* :math:`f_1 + \dots + f_j \ge \hat p \, (n_1 +
\dots + n_j)` *for every* :math:`j`, *every law whose distribution function rises
strictly has* :math:`L < E`.

*Proof.* Rows of one kind only would be explained by 0 or by :math:`\bar x`. So
there are both, and :math:`0 < \hat p < 1`. Write :math:`p_j = F(x_j)`. Row by row
:math:`\log` is concave, so with :math:`d_j = f_j - \hat p \, n_j`

.. math:: L \le E + \sum_j \left( \frac{f_j}{\hat p} -
    \frac{n_j - f_j}{1 - \hat p} \right) (p_j - \hat p)
    = E + \frac{1}{\hat p (1 - \hat p)} \sum_j d_j \, (p_j - \hat p) .

Let :math:`D_j = d_1 + \dots + d_j \ge 0`; :math:`D_J = 0`. Summing by parts, the
last sum is :math:`- \sum_{j < J} D_j (p_{j+1} - p_j) \le 0`. Equality in the first
step needs every :math:`p_j = \hat p`. There are at least two ages (one age would
explain every row) and :math:`p_1 < p_2`, so it is strict. :math:`\blacksquare`

**Lemma 4.** (A law that spreads out.) *Let* :math:`y` *be a rising function of the
age, onto the whole line, for which the density* :math:`g` *of* :math:`y` *is
strictly log-concave for every member of the family. Let every row be one-sided,
no age explain every row, and let* :math:`\bar u` *and* :math:`\bar v` *be the mean*
:math:`y`, *by weight, of the units found failed and of those still running. If*
:math:`\bar u \le \bar v`, *every member has* :math:`L < E`.

*Proof.* By Lemma 1 of the first page, :math:`\log F` and :math:`\log(1 - F)` are
strictly concave in :math:`y`. So with :math:`n_F` and :math:`n_R` the weights of
the two kinds

.. math:: L \le n_F \log F(\bar u) + n_R \log(1 - F(\bar v)) \le n_F \log F(\bar
    u) + n_R \log(1 - F(\bar u)) \le E .

If all three are equalities, all units found failed have one age, all those running
have one age, and the two are the same. It would explain every row.
:math:`\blacksquare`

Existence
---------

**Theorem 1.** *Let* :math:`t` *explain every row. Then no member is the best, in
any of the four families, but in one case: every row is one-sided at the same age*
:math:`t` *inside the ages, and there are rows of both kinds. Then a whole curve
of members is the best.*

*Proof.* Let :math:`0 < t < \bar x`. Go from any member to the sharper one of Lemma
2. A range has :math:`l \le t \le r`, so its chance :math:`F(r) - F(l)` does not
fall, and rises if it has an end that is none of 0, :math:`t` and
:math:`\bar x`. An exact failure is at :math:`t` and gains. If there is a row of
either kind no member is the best. Otherwise every row is one-sided at
:math:`t`, and :math:`L = n_F \log F(t) + n_R \log(1 - F(t))`. With both kinds it
is highest where :math:`F(t) = n_F / (n_F + n_R)`, which for each shape some scale
gives. With one kind it is higher the nearer :math:`F(t)` is to 1, or to 0.

If :math:`t = 0`, every row is a unit found failed. A higher rate, :math:`b`,
:math:`\theta` or drift raises :math:`F` at every age inside, and so every row. If
:math:`t = \bar x`, every unit is still running, and a lower one does.
:math:`\blacksquare`

**Theorem 2.** *A Gamma or a Beta, any rows. Let* :math:`y = \log x` *for the
Gamma and* :math:`y = \log(x / (1 - x))` *for the Beta.*

*(i) If some row is an exact failure or two-ended, there is a best answer exactly
when no age explains every row.*

*(ii) If every row is one-sided, there is one exactly when no age explains every
row and the units found failed have a higher mean* :math:`y` *than those still
running, but for the curve of Theorem 1.*

*Proof.* Theorem 1 is the case in which an age explains every row. Let none do so.

*The density of* :math:`y`. It is :math:`g = z^k e^{-z} / \Gamma(k)` at
:math:`z = r x` for the Gamma, and :math:`g = x^a (1-x)^b / B(a, b)` for the Beta.
Differentiating twice, :math:`(\log g)''` is :math:`-z` and
:math:`-N x (1 - x)`, with :math:`N = a + b`: strictly log-concave. Its highest
value :math:`M` is at :math:`z = k`, or :math:`x = m = a / N`. For the Gamma
:math:`z \le k` before it, so there :math:`g(y) \ge M e^{-k (y - y_m)^2 / 2}`,
and the integral of :math:`g` is 1: :math:`M \le \sqrt{2 k / \pi}`. For the Beta
:math:`x (1 - x) \le 1/4`, and in the same way :math:`M \le \sqrt{N / (8 \pi)}`.
Also :math:`M \le 1 / \Gamma(k)`, and :math:`M \le 1 / B(a, b)`, which go to 0 as
:math:`k \to 0`, and as :math:`a \to 0` or :math:`b \to 0` with :math:`N` bounded.

An exact failure adds :math:`n_i \log g(y_i)`, but for a constant. The chance of a
range is an integral of :math:`g`.

*The ways out.* Take a sequence of members that leaves every closed and bounded
set of the open quadrant of the parameters, and go to a part of it on which all that
is named below has a limit, :math:`\infty` allowed.

- *Sharp:* :math:`k \to \infty`, or :math:`N \to \infty`. The law gathers at the
  limit :math:`t` of its mean :math:`k / r`, or :math:`m`. For an age
  :math:`x \ne t`, with :math:`\rho = z / k`,

  .. math:: \log \frac{M}{g} = k (\rho - 1 - \log \rho) , \quad \text{or} \quad
      \log \frac{M}{g} = N \left( m \log \frac{m}{x} + (1 - m) \log
      \frac{1 - m}{1 - x} \right) \ge 2 N (m - x)^2 ,

  which grows at least as :math:`\delta k` or :math:`\delta N`, with some
  :math:`\delta > 0`. The slope of :math:`\log g` there is :math:`k - z`, or
  :math:`N (m - x)`, and :math:`g` is below the exponential of its tangent: the
  chance on the far side of :math:`x` is at most :math:`g` over the size of that
  slope. Some row does not hold :math:`t`, so it adds at most :math:`- \delta' k` or
  :math:`- \delta' N` in the end. No row adds more than :math:`n_i \log M`, half a
  logarithm. So :math:`L \to -\infty`.
- *Gamma,* :math:`0 < \lim k < \infty`. Then the rate goes to 0 or to infinity,
  and :math:`F` goes to 0 or to 1 at every age inside. As 0 and :math:`\infty` do
  not explain every row, some row that is a range has a chance that goes to 0, or
  an exact failure a :math:`z^k e^{-z}` that does. :math:`M` is bounded. So
  :math:`L \to -\infty`.
- *Flat:* :math:`k \to 0`, or :math:`N` bounded and :math:`a \to 0` or
  :math:`b \to 0`. Then :math:`M \to 0`, and exact failures and two-ended ranges
  (a chance of at most :math:`M` times the distance of their ends in :math:`y`) add
  terms that go to :math:`-\infty`.

There are no others. *(i)* So :math:`L \to -\infty` on every way out. The members
that are at least as good as a given one are a closed and bounded set, on which the
continuous :math:`L` has a highest value.

*(ii)* On the flat way out :math:`F(x') - F(x) \le M (y' - y) \to 0`, so :math:`F`
has the same limit :math:`p` at every age of a row. The limit of :math:`L` is
:math:`n_F \log p + n_R \log(1 - p) \le E` (Lemma 3). So a member with
:math:`L > E` proves a best answer, as in *(i)*.

Let :math:`\bar u > \bar v`. Take members with :math:`F(x_1) = \hat p` at the first
age, and :math:`k \to 0`, or :math:`a + b \to 0`. (There are such: for each
:math:`k` some rate; for each :math:`N` some :math:`m`, as :math:`F(x_1)` goes from
1 to 0 while :math:`m` goes from 0 to 1.) For the Gamma :math:`z \to 0` at
:math:`x_1`, as with :math:`z` bounded from below :math:`1 - F(x_1) \le \int_z^\infty
w^{k-1} e^{-w} dw / \Gamma(k) \to 0`. So the slope of :math:`\log g`, which is
:math:`k - z` or :math:`N (m - x)`, goes to 0 between the ages of the rows. With
:math:`\epsilon = g(y_1) \to 0` this gives :math:`F(x) = \hat p + \epsilon (y -
y_1) + o(\epsilon)`, and, as :math:`n_F / \hat p = n_R / (1 - \hat p) = n`, the
weight of all rows,

.. math:: L = E + \epsilon \left( \frac{n_F (\bar u - y_1)}{\hat p} -
    \frac{n_R (\bar v - y_1)}{1 - \hat p} \right) + o(\epsilon)
    = E + \epsilon \, n \, (\bar u - \bar v) + o(\epsilon) .

(:math:`\epsilon > 0`.) So some member has :math:`L > E`, and there is a best answer.

Let :math:`\bar u \le \bar v`. By Lemma 4 every member has :math:`L < E`, and the
members just used have :math:`L \to E`. None is the best. :math:`\blacksquare`

**Theorem 3.** *A Gompertz, any rows, none seen late.*

*(i) If some row is an exact failure or two-ended, there is a best answer exactly
when no age explains every row.*

*(ii) Let every row be one-sided and no age explain every row. There is a best
answer exactly when some member has* :math:`L \ge E`. *It is enough that the share
found failed at the youngest age,* :math:`f_1 / n_1`, *is below* :math:`\hat p`.
*There is none if the share among the rows up to an age,* :math:`(f_1 + \dots +
f_j) / (n_1 + \dots + n_j)`, *is never below* :math:`\hat p`.

*Not proven: which data between the last two have one. The ceiling (Theorem 12)
settles it for a fit in hand.*

*Proof.* Theorem 1 is the case in which an age explains every row. Let none do so.
An exact failure adds :math:`\theta + s x - H(x)`. Take a sequence of members as
in Theorem 2.

- *The limit of* :math:`s` *is finite.* Then :math:`\theta \to \pm \infty`, and
  :math:`H` goes to 0 or to infinity at every age inside. An exact failure goes to
  :math:`-\infty` either way. With none, some range has a chance that goes to 0, as
  0 and :math:`\infty` do not explain every row, and no row adds more than 0.
- :math:`s \to \infty`. Let :math:`\tau = (\log s - \theta) / s`, so that
  :math:`H(x) = e^{s (x - \tau)} (1 - e^{-s x})`, and let :math:`t` be the limit of
  :math:`\tau`, or 0 if that is below 0. An exact failure adds

  .. math:: \log H(x) - H(x) + \log \frac{s}{1 - e^{-s x}} \le \log s + C .

  Some row does not hold :math:`t`. If its last age :math:`r` is below :math:`t`,
  :math:`\log F(r) \le \log H(r) \le - \delta s` in the end; if its first age
  :math:`l` is above, :math:`H(l) \ge e^{\delta s} / 2`. For an exact failure
  :math:`\log H - H` is as low in either case. So :math:`L \to -\infty`.
- :math:`s \to -\infty`. Let :math:`\Lambda = e^\theta / |s|`, so that
  :math:`H(x) = \Lambda (1 - e^{-|s| x})`: between :math:`\Lambda / 2` and
  :math:`\Lambda` in the end. An exact failure adds at most :math:`\log \Lambda -
  \Lambda / 2 + \log |s| - |s| x`, which goes to :math:`-\infty`. A two-ended range
  has a chance of at most :math:`e^{-H(l)} (H(r) - H(l)) \le \Lambda
  e^{-\Lambda / 2} e^{-|s| l}`, which goes to 0. For one-sided rows
  :math:`H(x_i) / \Lambda \to 1`, so :math:`F` has one limit at all of the ages, and
  the limit of :math:`L` is at most :math:`E`.

*(i)* follows as in Theorem 2. *(ii)* If some member has :math:`L > E`, the members
at least as good as that one are a closed and bounded set, and there is a best one. If
none has, but one has :math:`L = E`, that one is the best. If every member has
:math:`L < E`, none is the best: with :math:`1 - e^{-\Lambda} = \hat p` and
:math:`s \to -\infty`, :math:`L \to E`.

Along those members :math:`H(x_j) = \Lambda - \Lambda e^{-|s| x_j}`. The slope of
:math:`L` in :math:`H(x_1)` at :math:`\Lambda` is :math:`f_1 (1 - \hat p) / \hat p
- (n_1 - f_1)`, and the other ages and the second order are of the size of
:math:`e^{-|s| x_2}` and :math:`e^{-2 |s| x_1}`. So

.. math:: L = E + \Lambda e^{-|s| x_1} \left( \frac{n_1 \hat p - f_1}{\hat p}
    + o(1) \right) ,

which is above :math:`E` in the end if :math:`f_1 < \hat p \, n_1`. The last claim is
Lemma 3. :math:`\blacksquare`

**Theorem 4.** *An InverseGaussian, any rows, of which no age explains every one.
Let* :math:`V(h)` *be the log-likelihood of the law with* :math:`v = 0` *(an infinite
mean, which no member has), for which* :math:`F_0(x) = 2 \Phi(-h / \sqrt x)`.
:math:`V` *is strictly concave in* :math:`\log h`, *and highest at one*
:math:`h_0`. *Let*

.. math:: \text{rise}(h) = \sum_{r_i < \infty} n_i - \sum_{r_i = \infty} n_i
    \frac{F_0(l_i)}{1 - F_0(l_i)} .

*(i) There is a best answer exactly when some member has* :math:`L \ge V(h_0)`.
*(ii) So there is one if* :math:`\text{rise}(h_0) > 0`, *and always if no unit is
still running. (iii) With exact failures and running units alone there is one
exactly when* :math:`\text{rise}(h_0) > 0`. *(iv) If* :math:`\text{rise}(h_0) \le
0`, *no member with* :math:`h \le h_0` *is above* :math:`V(h_0)`.

*Not proven: with units found failed or intervals beside running ones, whether*
:math:`\text{rise}(h_0) \le 0` *means that there is none. The ceiling (Theorem
14) settles it for a fit in hand.*

*Proof.* *The edge.* An age with :math:`v = 0` is :math:`h^2 / Z^2` with :math:`Z`
normal, so its log is :math:`2 \log h` and a time that does not depend on
:math:`h`. The density of :math:`w = -2 \log |Z|` is a constant times
:math:`\exp(-w / 2 - e^{-w} / 2)`, strictly log-concave. So each row is strictly
concave in :math:`\log h` (the first page, Lemma 1, with its :math:`b` held). As
:math:`h \to 0` the law gathers at 0, as :math:`h \to \infty` at :math:`\infty`,
and neither explains every row: :math:`V \to -\infty`.

*A bound.* With :math:`h > v x`, :math:`F(x) = \Phi(-\alpha) + e^{2 v h}
\Phi(-\beta)`, :math:`\alpha = (h - v x) / \sqrt x` and :math:`\beta = (h + v x) /
\sqrt x`. As :math:`\Phi(-z) \le e^{-z^2 / 2} / 2` and :math:`2 v h = (\beta^2 -
\alpha^2) / 2`, :math:`F(x) \le e^{-\alpha^2 / 2}`. With :math:`h < v x`,
:math:`1 - F(x) \le \Phi(\alpha) \le e^{-\alpha^2 / 2} / 2`.

*The ways out.* Take a sequence of members that leaves every closed and bounded
set of :math:`v, h > 0`, on which :math:`v` and :math:`h` have limits. An exact
failure adds at most :math:`\log h` and a constant.

- :math:`h \to 0` with :math:`v` bounded or not, or :math:`v \to \infty` with
  :math:`h` bounded: the law gathers at 0, and no exact failure grows.
- :math:`h \to \infty` with :math:`v` bounded: it gathers at :math:`\infty`. A row
  with :math:`r < \infty` has a chance of at most :math:`e^{-(h - v r)^2 / 2 r}`.
- Both to infinity, :math:`h / v \to t`: it gathers at :math:`t`. A row that does
  not hold :math:`t` has, by the bound, a chance (or an exact failure the
  exponential in its density) of at most :math:`e^{-\delta h^2}` if it is before
  :math:`t` and :math:`e^{-\delta v^2}` if it is after, where :math:`h \le (t + 1) v`.

In all of these :math:`L \to -\infty`, as a square beats a logarithm. What is left is
:math:`v \to 0` and :math:`h` to a number above 0, where :math:`L \to V(h) \le
V(h_0)`. *(i)* follows as in Theorem 3, *(ii)*.

*(ii)* The density is :math:`f = e^{v h} e^{-v^2 x / 2} f_0(x)`, with :math:`f_0`
that for :math:`v = 0`. So at :math:`v = 0` the log of the density, or of the
chance of a range with :math:`r < \infty`, has the slope :math:`h` in :math:`v`.
For a running unit the chance is :math:`1 - e^{v h} \int_0^l e^{-v^2 x / 2} f_0`,
and the slope of its log :math:`- h F_0 / (1 - F_0)`. So that of :math:`L` at
:math:`(0, h_0)` is :math:`h_0 \, \text{rise}(h_0)`. Where it is above 0 some member
is above :math:`V(h_0)`. Without running units it is the weight of all rows, times
:math:`h_0`.

*(iii)* By Theorem 7 :math:`L` is strictly concave on :math:`v \ge 0, h > 0`. (Some
row is an exact failure, as :math:`\infty` does not explain every row.) Its slope in
:math:`h` at :math:`(0, h_0)` is 0. If that in :math:`v` is at most 0,
:math:`(0, h_0)` is the only highest point of the half plane, and no member is as
good.

*(iv)* By the formulas in *(ii)* a row with :math:`r < \infty` is at most
:math:`v h` above its value at :math:`v = 0`. A running unit is concave in
:math:`v` (Theorem 7) and so below its tangent. Together :math:`L(v, h) \le V(h) +
v h \, \text{rise}(h)`. As :math:`F_0` falls with :math:`h`,
:math:`\text{rise}(h) \le \text{rise}(h_0) \le 0`. :math:`\blacksquare`

**Theorem 5.** *Let one of the two parameters of a Gamma, a Beta or a Gompertz
(its shape* :math:`s` *or its rate* :math:`e^\theta`) *be held at a value. There is
a best value of the other exactly when some row has* :math:`r_i < \bar x` *and some
row has* :math:`l_i > 0`. *An exact failure is both.*

*Proof.* As the other parameter goes to one end of its range the law gathers at 0,
and as it goes to the other at :math:`\bar x` (or, for the Gompertz, no unit fails
before any age), and :math:`F` moves strictly one way in between, at every age
inside. For the Gamma: the rate to infinity and to 0; the shape to 0 and to infinity.
For the Beta: :math:`b` to infinity and to 0; :math:`a` to 0 and to infinity. For
the Gompertz: :math:`\theta`, or :math:`s`, to infinity and to :math:`-\infty`.

If :math:`l_i = 0` in every row, there are only units found failed, and each is
likelier the nearer the law is to 0. If :math:`r_i = \bar x` in every row, the same
holds of the other end. No value is the best.

Otherwise at each end some row that is a range has a chance that goes to 0, or there
is an exact failure. Its density goes to 0 at both ends: :math:`z^k e^{-z} /
\Gamma(k)` with :math:`z = r x` does as either goes to 0 or to infinity and the other
is held; so does :math:`x^a (1 - x)^b / B(a, b)`, as :math:`1 / B(a, b)` goes to 0
with :math:`a` and grows only as a power of :math:`a` as :math:`a \to \infty`; and
:math:`\theta + s x - e^\theta W(0, x)` goes to :math:`-\infty`, as :math:`W` grows
exponentially with :math:`s`. So :math:`L \to -\infty` at both ends, as no row's
term has the limit :math:`\infty`, and the continuous :math:`L` has a highest value.
:math:`\blacksquare`

**Theorem 6.** *An InverseGaussian with a parameter held, any rows.*

*(i) With* :math:`\lambda` *held there is a best* :math:`\mu` *exactly when some row
has* :math:`l_i > 0` *and* :math:`\text{rise}(\sqrt\lambda) > 0`.

*(ii) With* :math:`\mu` *held, say that a row holds* :math:`\mu` *if* :math:`l_i \le
\mu \le r_i`. *There is a best* :math:`\lambda` *if some row has* :math:`l_i > 0` *and
some row does not hold* :math:`\mu`. *There is none if no row has* :math:`l_i > 0`. *And
there is none if every row holds* :math:`\mu`, *but in one case that is left over: no row
is an exact failure, and some range ends at just* :math:`\mu`.

*Not proven: whether there is one in the case that is left over. The fit then has to beat
the limit of the log-likelihood,* :math:`- \log 2` *times the weight of the ranges with an
end at* :math:`\mu`.

*Proof.* *(i)* :math:`h` is held, and :math:`v > 0` is free. By Theorem 13 the log
of each chance is concave in :math:`v`, and so are an exact failure's term and
:math:`L`. As :math:`v \to \infty` the law gathers at 0. If no row has :math:`l_i >
0`, every row is a unit found failed, and a higher :math:`v` is better. If some row
has, :math:`L \to -\infty`. Its slope at :math:`v = 0` is :math:`h` times the rise.
If that is above 0, :math:`L` is highest at some :math:`v > 0`. If not, the concave
:math:`L` does not rise; were it level from 0 on, it would be so everywhere, as it is
analytic, and it goes to :math:`-\infty`. So every :math:`v > 0` has a better one
nearer to 0.

*(ii)* :math:`v = h / \mu`, and :math:`h > 0` is free. As :math:`h \to 0` the law
gathers at 0, and as :math:`h \to \infty` at :math:`\mu`. If no row has :math:`l_i >
0`, every chance is below 1 and goes to 1 as :math:`h \to 0`: none is the best. If
some row has, and some row does not hold :math:`\mu`, then :math:`L \to -\infty` at
both ends (the bound in the proof of Theorem 4), and there is a best value.

Let every row hold :math:`\mu`. An exact failure is then at :math:`\mu`, with the
density :math:`h / \sqrt{2 \pi \mu^3}`, which has no limit; the chances go to 1, or
1/2 for a range that ends or starts at :math:`\mu`. So :math:`L \to \infty`. Without
one, and without a range that ends there, :math:`F(\mu) = \frac12 + e^{2 h^2 / \mu} \Phi(-2 h / \sqrt\mu) > \frac12`. So a
range that starts at :math:`\mu` has a chance below 1/2, its limit, and one with
:math:`\mu` inside a chance below 1, its limit. Every member is below the limit of
:math:`L`, and none is the best. :math:`\blacksquare`

How many peaks
--------------

**Lemma 5.** :math:`s(k) = k^2 \psi'(k) - k`, *with* :math:`\psi'` *the second
derivative of* :math:`\log \Gamma`, *falls strictly from 1 at* :math:`k = 0` *to 1/2
at infinity.*

*Proof.* :math:`\psi'(k) = \int_0^\infty e^{-k w} \frac{w}{1 - e^{-w}} dw` and
:math:`k = k^2 \int_0^\infty e^{-k w} dw`. So :math:`s(k) = \int_0^\infty e^{-w} w \,
\eta(w / k) \, dw` with :math:`\eta(w) = \frac{1}{1 - e^{-w}} - \frac1w`. This rises
strictly from 1/2 at 0 to 1: its derivative is :math:`\frac{1}{w^2} - \frac{1}{4
\sinh^2(w / 2)} > 0`. And :math:`\int e^{-w} w \, dw = 1`. :math:`\blacksquare`

For the Gamma write :math:`u = k \log(r / k)`, and let :math:`n` be the weight of
all rows and :math:`m` that of the ranges.

**Lemma 6.** *In* :math:`(k, u)`, *any numbers with* :math:`k > 0`, *the
log-likelihood of a Gamma is* :math:`L = Q + K`, *with* :math:`Q` *concave and*

.. math:: K(k) = n \, (k \log k - \log \Gamma(k)) - m \log k , \qquad
    K''(k) = \frac{m - n \, s(k)}{k^2} .

*Proof.* Put :math:`w = k \log x + u`. Then :math:`r x = k e^{w / k}`, and an exact
failure adds, but for :math:`- \log x`,

.. math:: k \log k - \log \Gamma(k) + w - k e^{w / k} .

:math:`k e^{w / k}` is convex in :math:`(k, w)`: its second derivative along
:math:`(dk, dw)` is :math:`e^{w / k} (dw - w \, dk / k)^2 / k`. And :math:`w` is
linear in :math:`(k, u)`. For a range, :math:`dx / x = dw / k` turns the chance into

.. math:: \frac{k^k}{k \, \Gamma(k)} \int_{k \log l + u}^{k \log r + u}
    \exp(w - k e^{w / k}) \, dw ,

whose integral is log-concave in :math:`(k, u)` by Lemma 1. (An end that is 0 or
:math:`\infty` is no end.) The rest is :math:`K`. :math:`\blacksquare`

**Theorem 7.** *In each of these cases the log-likelihood has no more than one point
at which its slope is zero, and that is the best answer.*

1. *A Gamma whose exact failures weigh at least as much as the other rows.*
2. *A Beta with exact failures at two different ages or more, and no other row.*
3. *A Gompertz with an exact failure, and otherwise exact failures and running units,
   with or without late entry.*
4. *An InverseGaussian with an exact failure, and otherwise exact failures and running
   units.*

*Proof.* In each it is strictly concave in some coordinates that are one-to-one with
the parameters and smooth both ways. A strictly concave function is below its
tangent plane, which is level where the slope is zero.

*Gamma.* :math:`m \le n / 2 < n \, s(k)`, so :math:`K'' < 0`, and :math:`L = Q + K`
is concave. If it is linear between two points, they have the same :math:`k`. There
is an exact failure, and at one :math:`k` its term :math:`w - k e^{w / k}` is strictly
concave in :math:`u`.

*Beta.* :math:`L = a \sum n_i \log x_i + b \sum n_i \log(1 - x_i) - n \log B(a, b)`,
and a constant. :math:`\log B` is the log of an integral of
exponentials of :math:`a \log x + b \log(1 - x)`. By Hoelder's inequality it is
convex, and strictly so, as no :math:`\log x \, da + \log(1 - x) \, db` is the same at
every age.

*Gompertz.* A unit first seen at :math:`c` (or at 0) and last at :math:`x` adds
:math:`- \int_c^x e^{\theta + s w} dw`, and :math:`\theta + s x` more if it failed.
Along any line in :math:`(\theta, s)` the exponent changes at every :math:`w` but one,
so the integral is strictly convex.

*InverseGaussian.* An exact failure adds :math:`\log h - (h - v x)^2 / (2 x)` and a
constant: strictly concave, by the first term where :math:`h` changes and by the second
where only :math:`v` does. A unit still running at :math:`l` is a path :math:`B` with
:math:`B(w) + v w < h` for all :math:`w \le l`. For finitely many :math:`w` this is a
set of :math:`(B, v, h)` that is convex, and the chance is the integral over
:math:`B` of a Gaussian density on it: log-concave in :math:`(v, h)`, by Lemma 1 once
for each :math:`w`. The limit over ever more :math:`w` is, too. This holds for every
:math:`v`, 0 and below as well. :math:`\blacksquare`

**Theorem 7a.** (A parameter held.) *Let a parameter be held, on any rows without late
entry. In each of these cases the log-likelihood has no more than one point at which its slope
in the other is zero, where there is a best answer (Theorems 5 and 6), and that is the best: a
Gamma with its shape or its rate held; a Beta with a shape held at 1 or more; a Gompertz
with its shape held; an InverseGaussian with* :math:`\lambda` *held.*

*Proof.* It is concave in some function of the free parameter that rises or falls strictly,
and analytic. If it had its highest value at two points it would be level between them, and so
everywhere; but by the proofs of Theorems 5 and 6 it falls to :math:`-\infty` at an end.

*A variance.* Let :math:`y` have a log-concave density, and be confined to a range that is moved
out. Let :math:`Z \ge 0` be the distance of :math:`y` from the end that moves, given the range,
:math:`S` the chance of more than a distance and :math:`\mu = E(Z)`. :math:`S` is log-concave
(Lemma 1), so the mean distance left, :math:`\int_z^\infty S / S(z)`, falls with :math:`z` from
:math:`\mu`. So :math:`E(Z^2) = 2 \int z S = 2 \int_0^\infty \int_z^\infty S \le 2 \mu \int S =
2 \mu^2`, and the variance is at most :math:`\mu^2`. The variance of :math:`y` given the range has
the slope (density at the end, over the chance) times :math:`\mu^2 - \text{Var}(y)`, by the same
sums as in the proof of Theorem 13, as the end moves out. So it rises. It is at most that of
:math:`y` with no range.

*Gamma, the rate held.* The chance of a range is :math:`\int e^{k y - r e^y} dy` over the range,
over the same over all :math:`y = \log x`. So its log has the second derivative
:math:`\text{Var}(y \,|\, \text{range}) - \text{Var}(y) \le 0` in :math:`k`, and an exact failure
:math:`- \text{Var}(y)`. *Beta,* :math:`b \ge 1` *held.* The same in :math:`a`, with :math:`y = \log
x < 0` and the log density :math:`a y + (b - 1) \log(1 - e^y)`, which is concave. With :math:`a`
held, :math:`y = \log(1 - x)`. *Gamma, the shape held:* Lemma 6 at one :math:`k`. *Gompertz, the
shape held:* the proof of Theorem 12 at one :math:`s`. *InverseGaussian:* Theorem 13 and the exact
failure's :math:`-(h - v x)^2 / (2 x)`. :math:`\blacksquare`

*Not proven: that there is one with a shape of a Beta held below 1 beside rows that are not exact
failures, the rate of a Gompertz or the mean of an InverseGaussian. For the last two the ceiling
(Theorems 12 and 14) settles a fit in hand.*

**Theorem 8.** *The likelihood of a Gompertz can have two peaks: on 50 units still
running at the age 1, 10 found failed by 5, 100 still running at 30 and 10 found
failed by 100, it has at least two, one with* :math:`s < 0` *and one with* :math:`s >
0`.

*Proof.* On the line :math:`s = 0` the hazard is a constant :math:`\nu`, and

.. math:: L = 10 \log(1 - e^{-5 \nu}) + 10 \log(1 - e^{-100 \nu}) - 3050 \, \nu
    \le 10 \log(500 \, \nu^2) - 3050 \, \nu ,

as :math:`1 - e^{-w} \le w`. The right side is highest at :math:`\nu = 20 / 3050`,
where it is :math:`-58.397`.

At :math:`s = -0.5`, :math:`e^\theta = 0.08` the hazard adds up to 0.062955, 0.146866,
0.160000 and 0.160000 by the four ages, and :math:`L = -58.171`. At :math:`s = 0.03`,
:math:`e^\theta = 0.0028` it adds up to 0.0028424, 0.0151045, 0.136230 and 1.781317,
and :math:`L = -57.612`. Both are above :math:`-58.397`.

No age explains every row. By the proof of Theorem 3 the limit of :math:`L` on any way
out is :math:`-\infty` or at most :math:`E = 20 \log(20 / 170) + 150 \log(150 / 170) =
-61.576`. So the points with :math:`s < 0` and :math:`L \ge -58.3` are a closed and
bounded set that does not come near :math:`s = 0`, and is not empty. On it :math:`L`
has a highest value, at a point with members all round it that are no higher: a peak.
The same holds for :math:`s > 0`. :math:`\blacksquare`

*Not proven.* The most peaks that a Gompertz can have with units found failed or
intervals. For a Gamma with fewer exact failures than other rows, by weight, and some of those
others found failed or intervals: that there is one (with running units alone, Theorem 19). (All of them but one are at shapes above the :math:`k^*` at which
:math:`s(k^*) = m / n`: up to there :math:`K'' \le 0` and :math:`L` is concave, by
Lemma 6.) For a Beta with rows that are not exact failures, and an InverseGaussian with
units found failed or intervals: that there is one, or what is the most.

**Lemma 8.** (More running units than failures.) *Let the rows of a Gamma be exact failures, one
at least, and units still running at ages above 0, with any weights. For a shape* :math:`k` *let* :math:`X` *have
the Gamma law with that shape and the rate 1,* :math:`Y = \log X`, *and let* :math:`\psi, \psi'` *be
the first two derivatives of* :math:`\log \Gamma` *at* :math:`k`. *For numbers* :math:`s, \alpha,
\lambda` *put*

.. math::

    W = Y - s X , \qquad
    e(x) = \psi' - 2 s + s^2 x - \alpha (\log x - \psi) + \lambda (k - x) .

*Suppose that for every* :math:`k > 0` *and every* :math:`s` *there are* :math:`\alpha, \lambda`
*with*

.. math::

    \text{(i)} \quad e(x) > 0 \text{ for every } x > 0 , \qquad
    \text{(ii)} \quad E[e(X) \,|\, X > q] \ge \text{Var}(W \,|\, X > q) \text{ for every } q > 0 .

*Then the log-likelihood has no more than one point at which its slope is zero, and if there is one it
is the best answer.*

*Proof.* Let :math:`\rho = \log r`.

*The slopes of a row.* An exact failure at :math:`x` adds :math:`g(x) = k (\rho + \log x) - e^\rho x -
\log \Gamma(k)`, and :math:`- \log x`. At a point :math:`(k, \rho)` measure the ages in the unit
:math:`1 / r`: write :math:`x` for :math:`r x`. Then the slopes of :math:`g` in :math:`k` and
:math:`\rho` are

.. math:: \log x - \psi , \qquad k - x ,

and minus its second derivative along :math:`(1, s)` is :math:`\psi' - 2 s + s^2 x`. A unit still
running at :math:`q` adds the log of the integral of :math:`e^g / x` over :math:`x > q`. So its
slopes are the means of those of :math:`g` under the law cut to :math:`X > q`, and its second derivative
is the mean of that of :math:`g`, plus the variance of the slope of :math:`g` along :math:`(1, s)`, which is
:math:`W` and a constant. So minus its second derivative along :math:`(1, s)` is

.. math:: E[\psi' - 2 s + s^2 X \,|\, X > q] - \text{Var}(W \,|\, X > q) .

*Where the slope of the whole is zero.* The sum over the rows, with their weights, of the slopes in
:math:`k` is 0 there, and so is that of the slopes in :math:`\rho`. Add :math:`- \alpha` times the
first sum and :math:`\lambda` times the second to minus the second derivative of the whole along
:math:`(1, s)`: that does not change it. Now a failure has the term :math:`e(x)`, above 0 by (i), and a
running unit :math:`E[e(X) | X > q] - \text{Var}(W | X > q)`, not below 0 by (ii). There is a failure.
So the second derivative along :math:`(1, s)` is below 0, for every :math:`s`.

*One path.* At a given :math:`k` the log-likelihood is strictly concave in :math:`\rho`: a failure's
term is, and a running unit's is concave (Lemma 6 at one :math:`k`). It goes to :math:`-\infty` both
ways: a failure's term does, and the others are below 0. So there is one best :math:`\rho(k)`, smooth
in :math:`k`, and every point with a slope of zero is on this path. Let :math:`G(k)` be the
log-likelihood along it. Its slope is zero exactly at those points, and there :math:`G''` is the second
derivative along the direction :math:`(1, \rho'(k))`: the bend of the path adds nothing, as the slope
in :math:`\rho` is 0. So :math:`G'' < 0` wherever :math:`G' = 0`. Then :math:`G'` can only go from
above 0 to below 0 at a zero, and has one at most. If it has one, :math:`G` is highest there, and so is
the log-likelihood. :math:`\blacksquare`

(As :math:`q \to 0`, (ii) becomes an equality: :math:`E[e(X)] = \psi' - 2 s + s^2 k = \text{Var}(W)`.)
Theorem 19 shows that there are such :math:`\alpha` and :math:`\lambda` for every :math:`k` and :math:`s`.

**Theorem 19.** *A Gamma with exact failures, one at least, and units still running, with any weights,
has a log-likelihood with no more than one point at which its slope is zero, and if there is one it is
the best answer.*

*Proof.* **This proof rests on a computation**: three inequalities are shown by enclosures over boxes,
as said where they come up. By Lemma 8 it is enough to find :math:`\alpha` and :math:`\lambda`.

**Part 1: shapes up to 2.** Take :math:`\alpha = 0` and :math:`\lambda = (2 s - \psi') / k`. Then
:math:`e(x) = c x` with :math:`k c = \psi' - 2 s + s^2 k`, above 0 for every :math:`s` as :math:`k
\psi' > 1` (Lemma 5). That is (i).

For (ii) let :math:`h = q^k e^{-q} / \int_q^\infty x^{k-1} e^{-x} dx`, let :math:`\mu` and :math:`V`
be the mean and the variance of :math:`\log(X / q)` given :math:`X > q`, and :math:`m = E[X - q | X >
q] > 0`. By parts :math:`E[X | X > q] = k + h`, so :math:`m = k - q + h`; the variance of :math:`X`
given :math:`X > q` is :math:`k + h - h m`, and its covariance with :math:`Y` is :math:`1 - h \mu`. So
the difference of the two sides of (ii) is

.. math::

    h m \, s^2 - 2 h \left( \mu + \frac{1}{k} \right) s + \psi' \left( 1 + \frac{h}{k} \right) - V ,

not below 0 for any :math:`s` if

.. math::

    J = m \left[ \psi' \left( 1 + \frac{h}{k} \right) - V \right] - h \left( \mu + \frac{1}{k}
    \right)^2 \ge 0 . \tag{J}

*For* :math:`q \ge 8`. Let :math:`w = X - q`. Its density above 0 is a constant times :math:`(1 + w /
q)^{k - 1} e^{-w}`, so its moments rise with :math:`k`. At :math:`k = 2` the mean is :math:`(q + 2) / (q
+ 1) \le 10/9` and the mean of :math:`w^2` is :math:`2 + 4 / (q + 1) \le 2.45`. At :math:`k = 1` the mean
is 1, and for every :math:`k > 0` it is at least its limit at 0, :math:`(\int_q^\infty e^{q - x} dx / x)^{-1}
- q \ge q / (q + 1) \ge 8/9`. And :math:`\mu \le m / q`, :math:`V \le 2.45 / q^2`, :math:`k^2 \psi' > k +
1/2` (Lemma 5). So :math:`k^3 J / q` is at least

.. math::

    m \left[ \left( k + \tfrac12 \right) \left( 1 + \tfrac{m}{q} \right) - \frac{2.45 \, k^3}{q^3}
    \right] - k \left( 1 + \frac{m - k}{q} \right) \left( 1 + \frac{k m}{q} \right)^2 .

This is a polynomial in :math:`k`, :math:`m` and :math:`1 / q \le 1/8`, and is above 0 for :math:`k \le
1`, :math:`8/9 \le m \le 1` and for :math:`1 \le k \le 2`, :math:`1 \le m \le 10/9`: *by enclosures.*

*For* :math:`q \le 1.2`. Let :math:`K(k) = \sum_{j \ge 0} q^j / ((k + 1) \cdots (k + j))`, for which
:math:`\int_0^q x^{k-1} e^{-x} dx = q^k e^{-q} K / k`, let :math:`\psi_1, \psi_1'` be :math:`\psi, \psi'` at
:math:`k + 1`, and :math:`y = \psi_1 - \log q`. The moments of :math:`Y` below :math:`q` are slopes of that
integral in :math:`k`. So those above :math:`q` are known too, and with

.. math::

    U = (K - 1)(y^2 - \psi_1') - 2 y K' + K'' , \qquad
    Z = 1 + k^2 (U + y^2) + h k (K y - K')^2 ,

.. math::

    \frac{k^3 J}{h (k + h)} = 1 + k^2 U + \frac{h k^2}{k + h} \left[ (K - 1) y - K' \right]^2 -
    \frac{q}{k + h} Z .

Nothing here is without a limit as :math:`k \to 0`. (:math:`-K'` and :math:`K''` are sums of terms above
0.)

If :math:`q \le 0.004`, then :math:`y \ge \psi(1) + 5.52 > 4.9`, so :math:`y^2 > \psi_1'` and :math:`U \ge 0`.
:math:`K - 1` and :math:`-K'` are at most 0.0041 and :math:`K''` at most 0.0082, so :math:`Z \le 1 + 1.01 \, k y^2
(k + h)`. :math:`k + h` is the mean of :math:`X` above :math:`q`, which rises with :math:`k`, and is at least
:math:`1 / \log(1 + 1/q)`, as :math:`\int_q^\infty e^{q - x} dx / x < \log(1 + 1/q)`. So the whole is at
least

.. math::

    1 - q \log(1 + 1/q) - 1.01 \cdot 2 \, q \, (0.923 + \log(1/q))^2 ,

whose two last terms rise with :math:`q` up to 0.004, where they come to less than 0.37.

*For* :math:`0.004 \le q \le 1.2` the right side, and for :math:`1.2 \le q \le 8` the number :math:`k^3 J`, is
above 0 for all :math:`0 < k \le 2`: *by enclosures.*

**Part 2: shapes from 2 on. The scale.** Put :math:`\epsilon = 1 / \sqrt k \le 0.7072`, and for an age
:math:`x`

.. math::

    z = \sqrt k \log \frac{x}{k} , \quad t = \frac{x}{k} = e^{\epsilon z} , \quad Q = \frac{t - 1}{\epsilon} ,
    \quad P = \frac{t - 1 - \log t}{\epsilon^2} .

The density of :math:`z` is a constant times :math:`f = e^{-P}`, and :math:`dP / dz = Q`, :math:`dQ / dz = t`.
Write :math:`s = (1 + \epsilon \sigma) / k`, :math:`\sigma` any number, and

.. math::

    \omega = P - \ell + \sigma Q , \qquad E = \sigma^2 + S + a (P - \ell) + b Q , \qquad \ell = k (\log k -
    \psi) , \quad S = k^2 \psi' - k .

:math:`P - \ell` and :math:`Q` have the mean 0. Then :math:`k (W - E[W]) = - \omega`, and with :math:`\alpha =
a / k` and :math:`\lambda = s^2 - (a + \epsilon b) / k^2` also :math:`k^2 e(x) = E`. So what is to be shown is, for every
:math:`\sigma`, that there are :math:`a, b` with :math:`E > 0` everywhere and, :math:`q` being on the scale of
:math:`z` from here on,

.. math::

    A_q := E[E \,|\, z > q] - \text{Var}(\omega \,|\, z > q) \ge 0 \text{ at every } q . \tag{ii'}

From the series of :math:`\psi` and :math:`\psi'`, whose errors have the sign of the next term, :math:`\frac12 \le
\ell \le \frac{13}{24}` and :math:`\frac12 \le S \le \frac{7}{12}`.

*Three kinds of direction.*

- :math:`\sigma \le -1`: :math:`a = b = 0`, and :math:`E = \sigma^2 + S > 0`.
- :math:`-1 \le \sigma \le 0.6`: on each of twelve stretches of :math:`\sigma` two numbers, :math:`a` from 0.11
  to 0.39 and :math:`b` from 0.05 to 0.64 (the list is in the script). As :math:`P \ge Q^2 / 2` where
  :math:`Q \le 0`, :math:`a P + b Q \ge -b^2 / (2 a)`, so :math:`E > 0` if :math:`\sigma^2 + S - a \ell > b^2 /
  (2 a)`, which is so on each.
- :math:`\sigma \ge 0.6`: let :math:`x_0 > 0` be the number with :math:`\frac{x_0}{1 - e^{-x_0}} = 1 + \epsilon
  \sigma`, let :math:`t_0 = e^{-x_0}`, :math:`N_0 = (1 - t_0) / \epsilon`, :math:`m_0 = 1 - \sigma t_0 / N_0`. At :math:`t =
  t_0`, :math:`P + \sigma Q = 0`. Take :math:`b = a N_0 / t_0` and the :math:`a` for which the least value of :math:`E`,
  which is at :math:`t_0`, is :math:`m_0^2 / 5`:

  .. math::

      a = \frac{\sigma^2 + S - m_0^2 / 5}{\ell + k (1 / t_0 - 1 + \log t_0)} .

  :math:`\frac12 \le m_0 \le 1`: :math:`1 - m_0 = (x_0 - 1 + e^{-x_0}) / (4 \sinh^2 (x_0 / 2))` falls from 1/2.
  So :math:`E > 0`.

*A tail.* Let :math:`A(q) = \int_{-\infty}^q (\omega^2 - E) f \, dz`. As :math:`\int (\omega^2 - E) f = 0` over all :math:`z`,

.. math::

    T := \bar F^2 A_q = \bar F \, A + \left( \int_q^\infty \omega f \, dz \right)^2 , \qquad \bar F = \int_q^\infty f \, dz .

So (ii') holds wherever :math:`A(q) \ge 0`.

**Part 3: far to the left.** *Let* :math:`\sigma \le 0.6` *and* :math:`z \le -4.2`. There :math:`P \ge 4` and, with
:math:`N = -Q > 0`, :math:`N \ge 1.3` and :math:`N \le \sqrt{2 P}`. For :math:`0 \le \sigma \le 0.6`

.. math::

    \omega \ge P - 0.55 - 0.6 \sqrt{2 P} , \qquad E \le 0.36 + 0.59 + 0.39 P .

At :math:`P = 4` the square of the first is above 3.0 and the second below 2.6, and the square rises faster. For
:math:`-1 \le \sigma \le 0`, :math:`\omega \ge P - 0.55` and :math:`E \le 1.59 + 0.39 P`. For :math:`\sigma \le -1`,
:math:`\omega \ge 3.4 + |\sigma|` and :math:`E \le \sigma^2 + 0.59`. So :math:`\omega^2 \ge E` all the way to the left,
and :math:`A(q) \ge 0`.

*Let* :math:`\sigma \ge 0.6` *and* :math:`z \le -3`. Here :math:`\omega` has a zero far to the left, and :math:`\omega^2 <
E` around it. Put

.. math::

    \beta = \frac{\sigma t}{N} - 1 , \qquad \delta = \frac{t}{N^2} , \qquad v = \omega - \beta , \qquad R =
    \frac{v^2}{2 N} .

As :math:`d \omega / dz = Q + \sigma t = N \beta`, :math:`dN / dz = -t` and :math:`d \beta / dz = \sigma t / N^2`
(:math:`t / N = 1 / N - \epsilon`),

.. math::

    \frac{1}{f} \frac{d}{dz} (R f) = \frac{dR}{dz} + N R = v \beta - \frac{v \sigma \delta}{N} + \frac{\delta v^2}{2}
    + \frac{v^2}{2} .

With :math:`\omega^2 = v^2 + 2 v \beta + \beta^2` this makes

.. math::

    \omega^2 - E - \frac{1}{f} \frac{d}{dz} (R f) = \Psi := \frac{\omega^2 + \beta^2}{2} + \frac{\sigma \delta}{N} v -
    \frac{\delta v^2}{2} - E .

*If* :math:`\Psi \ge 0` *for all* :math:`z \le -3`, *then* :math:`A(q) \ge R(q) f(q) \ge 0` *there, as* :math:`R f \to 0`
*as* :math:`z \to - \infty`. Now write :math:`x`
for :math:`- \epsilon z`, so that :math:`t = e^{-x}`, :math:`x \ge 3 \epsilon`. :math:`\Psi` is an elementary function of
:math:`(x, x_0, \epsilon)`.

- *For* :math:`x_0 \le 12` *and* :math:`x \le 18`, :math:`\Psi > 0` *by enclosures* over boxes in :math:`(x, x_0 / x,
  1 / N)`, and where :math:`x_0 > 10 x` in :math:`(x_0, x / x_0, 1 / N)`. The point :math:`\epsilon = 0` is in them.
- *The rest is done by hand,* next.

*The rest.* Let :math:`\nu = 1 - t`, :math:`\nu_0 = 1 - t_0`, :math:`\lambda_0 = \epsilon \sigma = x_0 / \nu_0 - 1 < x_0`,
:math:`w = x_0 - x`, :math:`\hat h = e^w - 1 - w`, :math:`c_0 = e^{x_0} - 1 - x_0` and :math:`D = \omega + \ell`. Then

.. math::

    D = k \left( x - x_0 \frac{\nu}{\nu_0} \right) , \quad E = \frac{m_0^2}{5} + a k \hat h , \quad a k \hat h \le
    (\lambda_0^2 k + 1) \frac{\hat h}{c_0} , \quad \frac{\sigma t}{N} = \frac{\lambda_0 t}{\nu} , \quad \delta =
    \frac{t \epsilon^2}{\nu^2} .

:math:`x^2 t / \nu^2 = (x / (2 \sinh (x / 2)))^2 \le 1` and :math:`\epsilon \le x / 3` give :math:`\delta \le 1/9`.

*(a)* :math:`x_0 \ge 12`, :math:`x \ge x_0 - 6`. Then :math:`t \le e^{-6}`, and :math:`|D| \ge 0.97 k |w|`, as :math:`|x_0 (t -
t_0) / \nu_0| \le 0.03 |w|`. :math:`\hat h \le 11.1 w^2`, as :math:`w \le 6`, and :math:`x_0^2 / c_0 \le 144 / (e^{12} - 13)`. So
:math:`a k \hat h \le 0.0106 D^2 / k \le 0.0053 D^2`. And :math:`-1 \le \beta \le -0.97`, :math:`\delta \le 0.0013`,
:math:`\sigma \delta / N \le 0.016`. So with :math:`|v| \le |\omega| + 1` and :math:`D^2 \le 2 \omega^2 + 0.6`

.. math:: \Psi \ge 0.47 - 0.2 - 0.03 + 0.48 \, \omega^2 - 0.016 \, |\omega| > 0 .

*(b)* :math:`x_0 \ge 12`, :math:`x < x_0 - 6`. Then :math:`D < 0`. :math:`\hat h / c_0 \le t`, as :math:`1 - (1 + w) e^{-w}` rises
with :math:`w`. First, :math:`|D| \ge 2.7 \, \lambda_0 \sqrt t / \epsilon`. For :math:`|D| \ge k (x_0 \nu - x)`, and
:math:`r = (x_0 \nu - x) / (x_0 \sqrt t \, \epsilon)` is

- for :math:`x \le 2.1`, by :math:`\epsilon \le x / 3`, at least :math:`3 \left( \frac{2 \sinh(x / 2)}{x} - \frac{e^{x /
  2}}{12} \right) \ge 3 \left( 1 + \frac{x^2}{24} - \frac{e^{x/2}}{12} \right) \ge 2.7`, the least value being
  where :math:`2 x = e^{x / 2}`;
- for :math:`2.1 \le x \le 6`, at least :math:`(\nu - x / 12) e^{x / 2} / 0.7072`, which rises, from 2.8;
- for :math:`x \ge 6`, where :math:`x_0 > x + 6`, at least :math:`(6 / (x + 6) - t) e^{x / 2} / 0.7072`, which rises, from 14.

So :math:`t \lambda_0^2 k \le 0.138 D^2`, and :math:`E \le 0.2 + t + 0.138 D^2`. Also :math:`\sigma t / N = \lambda_0 t / \nu \le
|D| \sqrt t \epsilon / (2.7 \nu) \le |D| / 8.1`, and :math:`\sigma \delta / N \le |D| \sqrt t \, \epsilon^3 / (2.7 \nu^3) \le 0.068
|D|`: for :math:`x \le 2.1` by :math:`\epsilon \le x / 3`, as :math:`\sqrt t (x / \nu)^3 = (x / (2 \sinh (x/2)))^3 e^x` rises to
4.8; beyond by :math:`\epsilon \le 0.7072`. As :math:`v = - (|D| + \ell - 1 + \sigma t / N)`, it is at most 1/2 and at least
:math:`-1.124 |D|`. So

.. math::

    \Psi \ge \frac{D^2 + \ell^2}{2} - 0.077 D^2 - \left( 0.071 D^2 + 0.014 \right) - 0.2 - t - 0.138 D^2 \ge 0.21 D^2 -
    0.09 - t .

:math:`|D| \ge 2.7 \cdot 11 \sqrt t / 0.7072`, more than :math:`41.9 \sqrt t`. For :math:`x \le 6` that makes
:math:`D^2 \ge 1700 t` and
:math:`D^2 \ge 4`. For :math:`x \ge 6`, :math:`|D| \ge k (x_0 \nu - x) \ge 11` and :math:`t \le 0.003`. So :math:`\Psi > 0`.

*(c)* :math:`x_0 \le 12`, :math:`x \ge 18`. Then :math:`|w| \ge 6`, and :math:`D \ge k (|w| - 1) \ge \frac56 k |w| \ge 10`, as
:math:`x_0 t_0 / \nu_0 \le 1`. With :math:`q_1 = \lambda_0 / x_0`, :math:`a = \frac{\sigma^2 + S - m_0^2 / 5}{\ell + \sigma^2 c_0
/ \lambda_0^2} \le 1.07`: :math:`c_0 / \lambda_0^2 = (c_0 / x_0^2) / q_1^2 \ge 1.09`, as :math:`c_0 / x_0^2` rises from 1/2 and
:math:`q_1` from 1/2 to 1, with :math:`q_1(2) < 0.657` and :math:`c_0 / x_0^2 > 1.09` at 2; and :math:`(S - m_0^2 / 5) / \ell \le
1.07`. :math:`\hat h \le |w|`, so :math:`a k \hat h \le 1.07 k |w| \le 0.13 D^2`. And :math:`\beta \le -0.99`, while :math:`\delta` and
:math:`\sigma \delta / N` are below :math:`10^{-5}`. So :math:`\Psi \ge \frac12 \omega^2 + 0.49 - 0.2 - 0.13 D^2 - 10^{-4} D^2 >
0`, as :math:`\omega \ge 0.94 D`.

**Part 4: far to the right.** Let :math:`z \ge z_1`, with :math:`z_1 = 3` for :math:`\epsilon \le 0.25`, 2.76 up to 0.4 and 2.62
beyond. Let :math:`p = P - P(q)`, given :math:`z > q`. Its density is a constant times :math:`e^{-p} / Q`, and :math:`Q` rises with
:math:`p`, so :math:`p` is below an exponential law with the mean 1 in the sense that all its chances to pass a value are smaller, and
:math:`E(p^2) \le 2`. As :math:`dQ / dP = t / Q = \epsilon + 1 / Q =: r` falls, :math:`Q \le Q(q) (1 + p \, r / Q)`, and :math:`E(p) \ge \int p
e^{-p} (1 - p \, r / Q) dp = 1 - 2 r / Q`. So

.. math:: \text{Var}(p) \le 2 - (1 - 2 r / Q)^2 ,

with :math:`r` and :math:`Q` at :math:`q`. :math:`\omega` has the slope :math:`1 + \sigma t / Q` in :math:`p`, in size at most :math:`G = 1 +
\sigma r` for :math:`\sigma \ge 0` and :math:`\max(1, |\sigma| r)` below. So :math:`\text{Var}(\omega | z > q) \le G^2 \, \text{Var}(p)`, while
the mean of :math:`E` is at least :math:`E` at :math:`q`, as :math:`a, b \ge 0`. From :math:`z_1` on :math:`2 r / Q`, at most
0.3 there, falls, so the bound of the variance falls
and :math:`E` rises. That :math:`E \ge G^2 [2 - (1 - 2 r / Q)^2]` at :math:`z_1` is shown *by enclosures* in :math:`(\epsilon,
\sigma)`.

**Part 5: between.** For :math:`z` from :math:`-4.2`, or from :math:`-3` if :math:`\sigma \ge 0.6`, to :math:`z_1`, :math:`T > 0` *by
enclosures.* With :math:`L_n = \int_{-\infty}^q P^n f \, dz / f(q)`, :math:`C_1 = L_1 - \ell L_0` and :math:`C_2 = L_2 - 2 \ell L_1 +
(\ell^2 - S) L_0`, by parts

.. math::

    \frac{T}{f(q)} = \bar F \left[ \sigma^2 (-Q - \epsilon) - 2 \sigma (P + 1 - \ell) + C_2 - a C_1 + b \right] + f(q) (\sigma -
    C_1)^2 ,

with :math:`f` scaled to a density in the last term and in :math:`\bar F`; and a like form with the integrals above :math:`q`, used for :math:`q \ge 0`. The
integrals are enclosed on a grid of :math:`q` for whole stretches of :math:`\epsilon`. From one point of the grid to the next :math:`d
(T / \bar F) / dq = f [(\omega - E[\omega | z > q])^2 - E] \ge - f E`, and that much is taken off. :math:`\epsilon = 0` is in the first stretch.
For :math:`\sigma \le -1`, :math:`T` is a quadratic in :math:`|\sigma|` whose coefficients are enclosed; for :math:`\sigma \ge 300`, :math:`T /
\sigma^2` is enclosed with :math:`1 / \sigma` from 0 to 1/300, :math:`0 \le a \le 1` and :math:`b \ge 0`.

Parts 3 to 5 cover every :math:`q` and :math:`\sigma`. :math:`\blacksquare`

*The computation.* The scripts are in ``research/best_answer/gamma_running``: ``small_shapes.py`` (part 1; half a minute),
``deep.py`` (part 3; seconds) and ``large_shapes.py`` (parts 4 and 5; about seven minutes on four cores). Every number in them is
an interval, rounded outwards, and every box is a ceiling or a floor over all of its points, never a value at one. A box on which the
sign is not shown is cut in two. **What is assumed** is that ``exp``, ``log`` and ``expm1`` are right to four units of the last digit.

So for these data there is a best answer exactly when no age explains every row (Theorem 2), and where there is one a climb
converges to it from any start: Theorem 9 holds as well.

Convergence
-----------

**Theorem 9.** *In the cases of Theorem 7, where there is a best answer, a climb (the
first page, Convergence) converges to it: for the Gamma, the Beta and the Gompertz
from any start, and for the InverseGaussian from any start with* :math:`L >
V(h_0)`.

*Proof.* The proof of Theorem 4 on the first page uses two things. The points that are
as good as the start have to be a closed and bounded set inside the range of the
parameters. For the first three :math:`L \to -\infty` on every way out (Theorems 2 and
3, *(i)*; there is an exact failure). For the InverseGaussian every way out leads to
:math:`-\infty` or to at most :math:`V(h_0)` (Theorem 4). And one point only may have a
slope of zero: Theorem 7. (For the Gompertz with late entry Theorem 3 says nothing, and
this one is about data without it.) :math:`\blacksquare`

It is false for a Gompertz with units found failed: on the data of Theorem 8 a climb
that starts at the lower peak stays there. For the Gamma, the Beta and the
InverseGaussian on other rows it is *not proven*. Where a fit in hand is proven by the
next theorems, none of this matters.

A limited share
---------------

With ``lfp=True`` only a share :math:`p` of the units, :math:`0 < p \le 1`, can ever fail
(:doc:`/proofs/limited_share`). A *failed* row is one whose unit is known to have failed: an
exact failure, or a range that the law gives :math:`p \, (F(r_i) - F(l_i))`. A unit still
running at :math:`l` has :math:`1 - p \, F(l)`. The law of a member is its share failed by
each age, :math:`p \, F(x)`. A *step* is a share that is 0 before one age of a row, some
:math:`v` at it, and :math:`w` after it, with :math:`0 \le v \le w \le 1`.

**Theorem 18.** *A Gamma, a Beta or a Gompertz with a limited share, any rows.*

*(i) Let some failed row be an exact failure or two-ended. If no age explains every failed row, there is a
best answer. If one does, and some failed row is an exact failure, there is none.*

*(ii) Let no failed row be an exact failure, and none have* :math:`r_i = \bar x`. *Let* :math:`S` *be the
highest log-likelihood of a step. There is a best answer exactly when some member has* :math:`L \ge S`.

*Proof.* *(i)* Let :math:`C` be the log-likelihood of the failed rows alone with :math:`p = 1`, and :math:`n_F`
their weight. By the proofs of Theorems 2 and 3, *(i)*, :math:`C \to -\infty` on every way out of the
parameters of the law, if no age explains every failed row. No running row adds more than 0, so :math:`L \le
n_F \log p + C`. The members at least as good as a given one have :math:`C` above some number, and so
parameters in a closed and bounded set, and :math:`p` above some :math:`p_0 > 0`. On such a set the
continuous :math:`L` has a highest value.

Now let :math:`t` explain every failed row, one of them an exact failure at :math:`t`. Hold :math:`p = 1/2`,
and take members that gather at :math:`t` with :math:`F(t) = 1/2`. There are such: for a Gamma for each
:math:`k` some rate, and :math:`k \to \infty`; for a Beta for each :math:`N` some :math:`m`, and :math:`N \to
\infty`; for a Gompertz for each :math:`s` some :math:`\theta`, and :math:`s \to \infty`. The density at
:math:`t` has no limit. For the Gompertz it is :math:`\frac12` times the hazard, :math:`H(t) \, s / (1 - e^{-s
t}) \ge s \log 2`. For the other two :math:`\log F` is concave in :math:`y`, so at any later age :math:`\log F
\le \log \frac12 + 2 g(y_t) (y - y_t)`. The left side tends to 0, so :math:`g(y_t)` is in the end at least
:math:`\log 2 / (3 (y - y_t))`, for every :math:`y > y_t`. A range that holds :math:`t` has a chance that tends
to at least 1/4, and a running row at least 1/2. So :math:`L \to \infty`.

*(ii)* :math:`L` is a continuous function, with :math:`-\infty` as a value, of the shares failed by the ages of
the rows. *Members come as near to a step as wanted:* take one with :math:`0 < v < w < 1` at the age
:math:`x_j`, :math:`p = w`, and members as in *(i)* that gather at :math:`x_j` with :math:`F(x_j) = v / w`. The
other steps are limits of these. So members come as near to :math:`S` as wanted, and if all are below it none is the
best.

*Members tend to nothing else.* Take a sequence that leaves every closed and bounded set of members, on which
:math:`p` and all shares have limits. If :math:`p \to 0` all shares go to 0. Else the parameters of the law go to
an end. By the proofs of Theorems 2 and 3 the law gathers at an age, or :math:`F` has one limit at every age of a
row. In each case the shares tend to a step. So the limit of :math:`L` is at most :math:`S`, and if some member is
above it, there is a best one, as in Theorem 3 *(ii)*. If one is level with it and none above, that one is.
:math:`\blacksquare`

On rows of three ages or more no member is level with :math:`S` where no law of any kind is above it, and then there is
no best answer. That is Theorem 9 of :doc:`/proofs/limited_share`, for that many ages: its proof uses of the family only
that the shares of a member rise strictly from one age to the next, between 0 and 1.

*A Beta of which some unit is only known to have failed by 1, or after an age* :math:`l` *(a range that ends at 1), with no
exact failure.* The share failed by 1 is :math:`p`. Read those rows as ranges that end at 1, and 1 as one more age of the
rows. Where the law gathers at an age, 0 and 1 included, the shares tend to a step, as above. But as :math:`a` and :math:`b`
go to 0 the law splits between 0 and 1: the shares at all ages inside tend to one number :math:`v`, and that by 1 is
:math:`p`. Then a unit that failed by 1 has the chance :math:`p`, one that failed after :math:`l` in the limit :math:`p - v`,
and no other row's depends on :math:`p`. So with :math:`p = 1`, which is a member's, no row is less likely, and the limits of
this kind are at most the best :math:`S'` of the same share :math:`v` at every age, for the rows with the first kind left out
and the second read as running at :math:`l`. If some member is above both :math:`S` and :math:`S'` there is a best answer, as
in the proof of *(ii)*. *Not proven:* that there is none where no member is.

*Not proven here.* An InverseGaussian: it can run to an infinite mean as well.

The fit in hand: a ceiling over one number
------------------------------------------

**Theorem 10.** *Let* :math:`L(s, u)` *be a function of a number* :math:`s` *in an open
interval and of a vector* :math:`u`, *on a convex set, and* :math:`L = Q + G` *with*
:math:`Q` *concave and* :math:`G` *a function of* :math:`s` *alone. Let*
:math:`P(s) = \sup_u L(s, u)`, *and let* :math:`s_1 < \dots < s_J` *be numbers with
known* :math:`\text{lo}_j \le P(s_j) \le \text{hi}_j`.

*(a)* :math:`q = P - G` *is concave. Between* :math:`s_j` *and* :math:`s_{j+1}` *it is
below the line through* :math:`\text{lo}_{j-1} - G(s_{j-1})` *at* :math:`s_{j-1}` *and*
:math:`\text{hi}_j - G(s_j)` *at* :math:`s_j`, *and below that through*
:math:`\text{hi}_{j+1} - G(s_{j+1})` *at* :math:`s_{j+1}` *and* :math:`\text{lo}_{j+2} -
G(s_{j+2})` *at* :math:`s_{j+2}`. *Where* :math:`G` *is convex on that gap,* :math:`P`
*is there at most the highest of three numbers: the lower of the two lines plus*
:math:`G`, *at each end and where the lines cross.*

*(b) Let* :math:`c = L` *at the fit. If* :math:`P \le c + \epsilon` *on every gap, and*
:math:`P < c` *before* :math:`s_1` *and beyond* :math:`s_J`, *then no point has a*
:math:`L` *above* :math:`c + \epsilon`.

*(c) If moreover* :math:`L` *is continuous (it may be* :math:`-\infty` *) and, for* :math:`s` *in* :math:`[s_1, s_J]`,
*either* :math:`u` *ranges over a closed set that is bounded over that interval, or over
all vectors, with* :math:`L(s_0, u) \to -\infty` *as* :math:`|u| \to \infty` *for one*
:math:`s_0` *in it, then there is a best point.*

*Proof.* *(a)* Take :math:`u, u'` at which :math:`Q(s, u)` and :math:`Q(s', u')` are
within :math:`\eta` of :math:`q(s)` and :math:`q(s')`. At the point halfway :math:`Q` is
at least their mean, so :math:`q` there is at least the mean of :math:`q(s)` and
:math:`q(s')` less :math:`\eta`, for every :math:`\eta > 0`. A concave function is, beyond
two points, below the line through them. That line's height at a point beyond
:math:`s_j` rises with its value at :math:`s_j` and falls with that at
:math:`s_{j-1}`, so an upper bound of the one and a lower bound of the other give a
higher line. The lower of two lines is one of them on either side of where they cross.
There the bound is a line plus a convex function, which is highest at an end.

*(b)* is clear. *(c)* The points with :math:`s` in :math:`[s_1, s_J]` and :math:`L \ge
c` are a closed set. It holds the fit and every better point. Let it not be bounded: it has points :math:`(s_i, u_i)` with :math:`|u_i| \to \infty`, and
:math:`Q` is at least some :math:`c'` at them, as :math:`G` is bounded there. Take any
:math:`u_0` with :math:`L(s_0, u_0) > -\infty`, and a part of the sequence on which :math:`(u_i - u_0) / |u_i - u_0|` tends
to some :math:`d`. The point at the distance :math:`R` from :math:`(s_0, u_0)` on the way
to :math:`(s_i, u_i)` has :math:`Q \ge \min(c', Q(s_0, u_0))`, and tends to :math:`(s_0,
u_0 + R d)`. So :math:`L(s_0, \cdot)` does not go to :math:`-\infty` along :math:`d`. So
the set is bounded, and the continuous :math:`L` has a highest value on it.
:math:`\blacksquare`

The code finds :math:`\text{lo}_j` and :math:`\text{hi}_j` by Theorem 16, halves every gap
whose bound is above :math:`c + 8 \cdot 10^{-7}`, adds shapes at either end until
the bound there is below :math:`c`, and says nothing (``None``) if it runs out of work.
What is left is what holds at the two ends.

**Theorem 11.** (Gamma.) *Theorem 10 holds for a Gamma on any rows with* :math:`s = k`,
*and* :math:`G(k) = K(k) - n k`. *Let* :math:`k^*` *be the shape at which*
:math:`s(k^*) = m / n`; :math:`k^* = \infty` *if* :math:`m \le n / 2`, *and 0 if*
:math:`m = n`. *Then* :math:`P` *itself is concave on* :math:`(0, k^*]`, *and on*
:math:`[k^*, \infty)` :math:`G` *is convex and falls. So, with* :math:`q_j` *for the
values less* :math:`G`:

1. *Before* :math:`k_1`: *if* :math:`k_2 \le k^*` *and* :math:`\text{hi}_1 \le
   \text{lo}_2`, *then* :math:`P \le \text{hi}_1`. *If* :math:`m = n`, :math:`P` *is at most
   the higher of* :math:`\text{hi}_1` *and the height at* :math:`k = 0` *of the line through*
   :math:`\text{hi}_1 - G(k_1)` *and* :math:`\text{lo}_2 - G(k_2)`.
2. *Beyond* :math:`k_J`: *if* :math:`k_J \ge k^*` *and* :math:`\text{hi}_J - G(k_J) \le
   \text{lo}_{J-1} - G(k_{J-1})`, *then* :math:`P \le \text{hi}_J`. *If* :math:`k^* =
   \infty` *and* :math:`\text{hi}_J \le \text{lo}_{J-1}`, *too.*

*The same holds with covariates on the log of the life: with* :math:`\log(r_i / k) =
X_i c`, *in* :math:`k` *and the vector* :math:`u = k c`.

*Proof.* :math:`L = Q + K` with :math:`Q` concave in :math:`(k, u)` by Lemma 6, where
with covariates :math:`w_i = k \log x_i + X_i u` is linear in :math:`(k, u)` too. A
linear term of :math:`k` can go to either part. By Lemma 5 :math:`K'' \le 0` up to
:math:`k^*`, so that :math:`L` is concave there, and :math:`P` with it (Theorem 10 (a) with
:math:`G = 0`). Beyond it :math:`K'' \ge 0`. There :math:`G' = n (\log k - \psi(k)) - m /
k`, which goes to 0 as :math:`k \to \infty` and rises, so it is not above 0.

*Before* :math:`k_1`, in the first case :math:`P` is concave up to :math:`k_2` and does
not fall from :math:`k_1` to :math:`k_2`, so it is no higher before. In the second
:math:`G = n (k \log k - k - \log \Gamma(k + 1))`, convex on all of :math:`k > 0`, tends to 0
at 0. :math:`P` is below a line plus :math:`G` on :math:`(0, k_1]`, which is highest at an end.

*Beyond* :math:`k_J`, :math:`q` is concave and does not rise from :math:`k_{J-1}` to
:math:`k_J`, so it is no higher after. Nor is :math:`G`, in the first case; in the second
the same is said of :math:`P`. :math:`\blacksquare`

(A cell of the grid that has :math:`k^*` inside is not used: :math:`k^*` is one of the
shapes. It is rounded down by a millionth. On that sliver :math:`G` is not convex, by a
second derivative of at most :math:`10^{-6} n / k^2`, which moves the bound by less than
:math:`10^{-18} n`, far inside the rounding that is allowed.)

**Theorem 12.** (Gompertz.) *Theorem 10 holds for a Gompertz on any rows, with late
entry, in* :math:`(s, \theta)`, *with*

.. math:: G(s) = \sum n_i \, \gamma(s (r_i - l_i)) , \qquad \gamma(w) = \log
    \frac{e^w - 1}{w} ,

*over the rows that are ranges with* :math:`r_i < \infty`. *There* :math:`l_i` *is the age at
which the unit was first seen, if nothing more is known than that it had failed by* :math:`r_i`. :math:`G` *is convex. Beyond* :math:`s_J`,
:math:`P \le \text{hi}_J` *if the slope of the line through the last two values of* :math:`q`
*and* :math:`\sum n_i (r_i - l_i)` *are below 0 together. Before* :math:`s_1`, :math:`P \le
\text{hi}_1` *if the line through the first two does not fall. And if every row is
one-sided, none was seen late, and* :math:`s_1 < 0`, *then before* :math:`s_1`

.. math:: L \le f \log p + R \log(1 - p) , \quad R = (1 - e^{s_1 x_1}) \, n_R ,
    \quad p = \frac{f}{f + R} ,

*with* :math:`f` *and* :math:`n_R` *the weights found failed and running, and* :math:`x_1`
*the youngest age.*

*With* :math:`\theta` *held the same holds of* :math:`L` *along that line in the place of*
:math:`P`, *and before* :math:`s_1` :math:`L` *is at most*
:math:`\sum_{\text{exact}} n_i (\theta + s_1 x_i) + \sum_{r_i < \infty} n_i \log(1 -
e^{-e^\theta W(0, r_i)})`, *at* :math:`s = s_1`.

*Proof.* A running unit and an exact failure are concave by the proof of Theorem 7. A
range from :math:`l` to :math:`r < \infty` of a unit first seen at :math:`c` adds
:math:`- e^\theta W(c, l) + M(z)` with

.. math:: M(z) = \log(1 - e^{-e^z}) , \quad z = \theta + \log W(l, r) = \theta + s l +
    \log(r - l) + \gamma(s (r - l)) .

With :math:`\zeta = e^z`, :math:`M' = \zeta / (e^\zeta - 1)` is between 0 and 1, and
:math:`M'' = M' \left( 1 - \zeta e^\zeta / (e^\zeta - 1) \right) \le 0`, as
:math:`e^\zeta - 1 \le \zeta e^\zeta`. The second derivatives of :math:`M(z)` are those of
:math:`M'' (dz)^2 + M' (r - l)^2 \gamma'' ds^2`, and :math:`\gamma`, the log of the mean of
:math:`e^{w \tau}` over :math:`\tau` in (0, 1), is convex. So :math:`M(z) - \gamma(s (r -
l))` is concave. That is the split.

*Beyond* :math:`s_J`: :math:`\gamma' < 1`, so the slope of :math:`G` is below :math:`\sum n_i
(r_i - l_i)`, and that of the line plus :math:`G`, which is above :math:`P`, below 0.
*Before* :math:`s_1`: :math:`G` rises with :math:`s`, as :math:`\gamma' > 0`, and so does the
line.

*One-sided rows.* For :math:`s \le s_1 < 0` let :math:`\Lambda = e^\theta / |s|`. Then
:math:`H(x) = \Lambda (1 - e^{s x})` is at most :math:`\Lambda`, and at least :math:`\Lambda
(1 - e^{s_1 x_1})` at any age of a row. So :math:`L \le f \log(1 - e^{-\Lambda}) - R
\Lambda`, which is highest over :math:`\Lambda` where :math:`1 - e^{-\Lambda} = p`.

*With* :math:`\theta` *held.* Theorem 10 is used with :math:`u` a single point. For
:math:`s < s_1` the hazard is lower at every age. So the chance of a failure by :math:`r_i`
is lower, that of one in a range is at most that, :math:`\theta + s x_i` is lower, and what
is left out is at most 0. :math:`\blacksquare`

The second derivatives of an InverseGaussian range
--------------------------------------------------

**Theorem 13.** *Let* :math:`P` *be the chance that an InverseGaussian age is between*
:math:`a` *and* :math:`b`, :math:`0 \le a < b \le \infty`. *Then for* :math:`v, h > 0`

.. math:: \frac{\partial^2 \log P}{\partial v^2} \le 0 , \quad
    \frac{\partial^2 \log P}{\partial h^2} \le 0 , \quad
    0 \le \frac{\partial^2 \log P}{\partial v \, \partial h} \le 1 .

*So* :math:`\log P - (v + h)^2 / 4` *is concave in* :math:`(v, h)`, *in any unit of
time.*

*Proof.* The last line first. Along :math:`(dv, dh)` the second derivative of
:math:`\log P` is at most :math:`2 \, dv \, dh \le (dv + dh)^2 / 2` where the two have one
sign, and at most 0 where they do not, or one is 0.

:math:`E`, :math:`\text{Var}` and :math:`\text{Cov}` are those of the age :math:`x` given
the range. Write :math:`m = E(x)`, :math:`\kappa = E(1/x)`, and :math:`\log f = v h -
\frac{h^2}{2 x} - \frac{v^2 x}{2} + \log h - \frac32 \log x` and a constant.
Differentiating under the integral, the three derivatives are

.. math:: v^2 \, \text{Var}(x) - m , \quad h^2 \, \text{Var}(1/x) - \kappa - 1 / h^2 ,
    \quad 1 + v h \, \text{Cov}(x, 1/x) .

:math:`\text{Cov}(x, 1/x) \le 0`, as one rises and the other falls. That is the "at most 1".
For the whole law (:math:`a = 0, b = \infty`) all three are 0: :math:`P = 1` for every
:math:`v` and :math:`h`.

*Four inequalities.* Let :math:`F = P`, now as a function of the ends, and :math:`\rho = F
/ f` with :math:`f` at the end that is named.

.. math::

    \text{(U1)} \quad (b - m) \left( \frac1\rho + \frac{1}{2 b} \right) \le 1 , \qquad
    \text{(U2)} \quad \left( \kappa - \frac1b \right) \left( \frac{b^2}{\rho} - \frac b2
    \right) \le 1 \qquad (f \text{ at } b)

.. math::

    \text{(D1)} \quad (m - a) \left( \frac1\rho - \frac{1}{2 a} \right) \le 1 , \qquad
    \text{(D2)} \quad \left( \frac1a - \kappa \right) \left( \frac{a^2}{\rho} + \frac a2
    \right) \le 1 \qquad (f \text{ at } a)

By parts, the left factor times :math:`F` is an integral :math:`I`: in turn
:math:`\int_a^b F(a, z) dz`, :math:`\int_a^b F(a, z) z^{-2} dz`, :math:`\int_a^b F(z, b) dz`
and :math:`\int_a^b F(z, b) z^{-2} dz`. The claim is :math:`I \le J = F^2 / g` wherever
:math:`g > 0`, with :math:`g` in turn :math:`f + \frac{F}{2 b}`, :math:`b^2 f - \frac{b
F}{2}`, :math:`f - \frac{F}{2 a}` and :math:`a^2 f + \frac{a F}{2}`. Where :math:`g \le 0`
the inequality holds, as its left side is not above 0.

Move the named end out from the other. *At the start both are 0.* If the other end is a
number above 0, :math:`F \to 0` and :math:`\rho \to 0` while :math:`f` does not. If it is
:math:`a = 0`: :math:`J \le 2 b F \to 0` in (U1), and in (U2) :math:`\rho / b^2 \to 2 /
h^2` as :math:`b \to 0`, so :math:`J = F (\rho / b^2) / (1 - \rho / 2 b) \to 0`. If it is
:math:`b = \infty`: :math:`J \le 2 F / a \to 0` in (D2), and in (D1) :math:`\rho \to 2 /
v^2` as :math:`a \to \infty`, so :math:`J = F \rho / (1 - \rho / 2 a) \to 0`.

*From there* :math:`J` *changes at least as fast as* :math:`I` *while* :math:`g > 0`. With
:math:`f'/f = - \frac{3}{2 z} + \frac{h^2}{2 z^2} - \frac{v^2}{2}` at the end :math:`z`, this
is, multiplied out,

.. math:: 1 - \rho D + \frac{\rho^2}{4 z^2} \ge 0 , \qquad D = \begin{cases}
    \frac{h^2}{2 b^2} - \frac{v^2}{2} - \frac1b & \text{(U1)} \\[2pt]
    \frac{h^2}{2 b^2} - \frac{v^2}{2} & \text{(U2)} \\[2pt]
    \frac1a + d & \text{(D1)} \\[2pt] d & \text{(D2)} \end{cases} \qquad
    d = \frac{v^2}{2} - \frac{h^2}{2 a^2} .

(If :math:`g` falls to 0, :math:`J` goes to infinity. If :math:`g` were above 0 again
further out, :math:`J` would come down from infinity there, and it cannot fall, as :math:`I`
rises.) The quadratic is not below 0 for any :math:`\rho > 0` where :math:`D \le 1 / z`. Let
:math:`D > 1 / z`.

- *(U1).* The slope of :math:`\log(z f)` in :math:`\log z` is :math:`-\frac12 + \frac{h^2}{2
  z} - \frac{v^2 z}{2}`, which falls with :math:`z` and is :math:`b D + \frac12 > 0` at
  :math:`b`. So :math:`F \le b f / (b D + \frac12)`, and :math:`\rho D < 1`.
- *(U2).* With :math:`\sigma = 1 / z`, :math:`f \, dz` is a constant times
  :math:`\sigma^{-1/2} e^{\Xi} d\sigma` for :math:`\sigma > 1 / b`, with :math:`\Xi = -
  \frac{h^2 \sigma}{2} - \frac{v^2}{2 \sigma}`, concave, and of the slope :math:`- b^2 D` at
  :math:`1 / b`. As :math:`\sigma^{-1/2} \le b^{1/2}`, :math:`\rho D \le 1`.
- *(D2).* The slope of :math:`\log(z f)` in :math:`\log z` at :math:`a` is :math:`- \frac12 -
  a d < 0`, so :math:`\rho \le a / (\frac12 + a d)` and :math:`\rho D < 1`.
- *(D1).* Here :math:`d > 0`. :math:`- \frac{v^2 z}{2} - \frac{h^2}{2 z}` is concave in
  :math:`z`, with the slope :math:`-d` at :math:`a`. So :math:`\rho \le \int_a^\infty (z /
  a)^{-3/2} e^{-d (z - a)} dz = a \, U(a d)`, with :math:`U(\xi) = \int_1^\infty w^{-3/2}
  e^{-\xi (w - 1)} dw`. The quadratic is not below 0 up to its smaller root, which is
  :math:`2 a (1 + \xi - S)` with :math:`\xi = a d` and :math:`S = \sqrt{\xi^2 + 2 \xi}`. It is
  left to show that :math:`U \le T = 2 (1 + \xi - S)`. By parts :math:`U' = (1 + \frac{1}{2
  \xi}) U - \frac1\xi`. Let :math:`\omega = T' - (1 + \frac{1}{2 \xi}) T + \frac1\xi`. Then
  :math:`((T - U) e^{-\xi} \xi^{-1/2})' = \omega e^{-\xi} \xi^{-1/2}`, and what is
  differentiated goes to 0 at infinity. So :math:`\omega \le 0` is enough. And :math:`S \omega
  = - (1 + 2 \xi) S + 2 \xi^2 + 3 \xi`, which is below 0 as :math:`(1 + 2 \xi)^2 (\xi + 2) -
  \xi (2 \xi + 3)^2 = 2`.

*What they say of an end that moves out.* As :math:`(b - m)' = 1 - (b - m) / \rho`, (U1) says
that :math:`(b - m)^2 / b` rises with :math:`b`. In the same way (D2) says that
:math:`(\frac1a - \kappa)^2 / \frac1a` rises as :math:`a` falls. The slope of :math:`(b - m)
(\kappa - \frac1b)` in :math:`b`, over the product, is :math:`\frac{1}{b - m} + \frac{1}{b^2
(\kappa - 1/b)} - \frac2\rho`, which is not below 0 by (U1) and (U2) together: the first is at
least :math:`\frac1\rho + \frac{1}{2b}`, the second :math:`\frac1\rho - \frac{1}{2 b}`. By (D1)
and (D2) the same holds of :math:`(m - a) (\frac1a - \kappa)` as :math:`a` falls.

*The three claims.* Let :math:`N` be :math:`P` times minus the first or the second derivative,
or times the third over :math:`v h`. It is 0 for an empty range, and its slope as an end
:math:`z` moves out is :math:`f(z)` times

.. math:: z - v^2 (z - m)^2 , \qquad \frac1z + \frac{1}{h^2} - h^2 \left( \frac1z - \kappa
    \right)^2 , \qquad \frac{1}{v h} - |z - m| \, \left| \frac1z - \kappa \right| .

- *First,* :math:`b` *moving up.* The sign changes at most once, from above 0 to below, as
  :math:`(b - m)^2 / b` rises. So :math:`N` is at least the smaller of 0 and its value at
  :math:`b = \infty`. That is a unit still running at :math:`a`, whose log chance is concave
  (Theorem 7): not below 0.
- *Second,* :math:`a` *moving down.* :math:`(\frac1a - \kappa)^2 / (\frac1a + \frac{1}{h^2})`
  rises, as :math:`\frac1a / (\frac1a + \frac{1}{h^2})` does. So the sign changes at most once,
  and :math:`N` is at least the smaller of 0 and its value at :math:`a = 0`, a unit found
  failed by :math:`b`. Its chance :math:`F_h(b)` is log-concave in :math:`h`: with
  :math:`X_h` the time to pass :math:`h`, and :math:`p, q > 0`, the path starts afresh when it
  has passed a level, so

  .. math:: \frac{F_{h+q}(b)}{F_h(b)} = E \left( F_q(b - X_h) \,|\, X_h \le b \right) .

  With :math:`h + p` for :math:`h` it is no higher: the ratio of the densities of
  :math:`X_{h+p}` and :math:`X_h`, a constant times :math:`e^{-(2 h p + p^2) / 2 x}`, rises, so
  given that both are by :math:`b` the first is the later one, and :math:`F_q(b - \cdot)` falls.
- *Third.* For :math:`b = \infty` move :math:`a` down from infinity. The sign changes at most
  once, from above 0 to below, and :math:`N = 0` at :math:`a = 0`, the whole law. So
  :math:`N \ge 0` for every :math:`(a, \infty)`. Now fix :math:`a` and move :math:`b` up: at
  most one change again, and :math:`N \ge 0` at the end. :math:`\blacksquare`

**Theorem 14.** (InverseGaussian.) *Let* :math:`m` *be the weight of the ranges with*
:math:`r_i < \infty`. *Theorem 10 holds for an InverseGaussian on any rows in* :math:`w = v +
h` *and* :math:`u = v - h`, *on* :math:`v \ge 0, h > 0`, *with* :math:`G(w) = m w^2 / 4`.
*Before* :math:`w_1`, :math:`P` *is at most the higher of* :math:`\text{hi}_1` *and the height
at* :math:`w = 0` *of the line through the first two values of* :math:`q`. *Every range with
the ends* :math:`a < b < \infty` *has*

.. math:: \log P \le \log \frac{(b - a) h}{\sqrt{2 \pi} \, a^{3/2}} - \frac{(h - v b)_+^2}{2 b}
    - \frac{(v a - h)_+^2}{2 a} \quad (a > 0) , \qquad \log P \le - \frac{(h - v b)_+^2}{2 b}
    \quad (a = 0) ,

*with* :math:`(\cdot)_+` *for the higher of a number and 0. Let* :math:`P_+(w)` *be the highest
value of* :math:`L` *with these in the place of the ranges' terms. If* :math:`P_+` *does not
rise from* :math:`w_{J-1}` *to* :math:`w_J`, *then* :math:`P \le P_+(w_J)` *beyond* :math:`w_J`.

*If all of these ends are below the fit, and no unit is still running or the fit is above*
:math:`V(h_0)` *(Theorem 4), there is a best member, and the fit is within* :math:`\epsilon` *of
it. With* :math:`\mu` *held, the same holds along the line* :math:`v = h / \mu`.

*Proof.* Exact failures and running units are concave (Theorem 7), and a range less
:math:`w^2 / 4` is (Theorem 13; at :math:`v = 0` by continuity). That is the split.
:math:`G` is convex, and so highest with a line at an end of :math:`(0, w_1]`.

*The bounds.* For :math:`a = 0` see the proof of Theorem 4. For :math:`a > 0`,
:math:`x^{-3/2} \le a^{-3/2}` in the range, and :math:`(h - v x)^2 / x` falls up to :math:`x =
h / v` and rises beyond, so it is at least its value at :math:`b` if :math:`h > v b`, and at
:math:`a` if :math:`h < v a`. The square of the positive part of a linear function is convex. So
with these bounds :math:`L` is concave, and :math:`P_+` is, by Theorem 10 (a) with :math:`G = 0`:
if it does not rise on the last gap it is no higher after.

*A best member.* For each :math:`w`, :math:`u` ranges over a closed and bounded set, with
:math:`L = -\infty` at :math:`h = 0` if there is a row with :math:`l_i > 0`. (Without one, all
are units found failed, and :math:`P` does not fall towards :math:`w = 0`, so the condition on
the first end is not met.) So there is a best point with :math:`v \ge 0`, by Theorem 10 (c). If it
has :math:`v = 0`, its value is at most :math:`V(h_0)`: below the fit, or, with no unit running,
below some member by Theorem 4 (ii). Neither can be. So :math:`v > 0`. :math:`\blacksquare`

:math:`V(h_0)` is bounded by the lines of Theorem 10 (a) in :math:`\log h`, with :math:`G = 0`.

The fit in hand: a Beta
-----------------------

**Theorem 15.** *Let a Beta have exact failures at two different ages or more, and any other
rows. Write* :math:`C(a, b)` *for the log-likelihood of the exact failures alone, and* :math:`c`
*for* :math:`L` *at the fit.*

*(a)* :math:`L \le C`. *The points with* :math:`C \ge c - 0.01` *are a closed and bounded convex
set in* :math:`a, b > 0`. *At each point where* :math:`C < c`, *the half plane in which the
tangent plane of* :math:`C` *is below* :math:`c` *has no point with* :math:`L \ge c`. *So a
polygon cut out by such half planes holds all points with* :math:`L \ge c`.

*(b) On a triangle with the corners* :math:`\nu_1, \nu_2, \nu_3`, *and for any point*
:math:`\bar\nu`,

.. math:: L \le \max_j \left( L(\nu_j) + n D(\nu_j, \bar\nu) \right) , \quad D(\nu, \bar\nu) =
    \log B(\nu) - \log B(\bar\nu) - (\nu - \bar\nu)^{\mathsf T} \nabla \log B(\bar\nu) ,

*with* :math:`n` *the weight of all rows. If triangles that cover the polygon each have a bound of at
most* :math:`c + \epsilon`, *no parameter values are more than* :math:`\epsilon` *above the fit,
and there is a best answer.*

*Proof.* *(a)* The other rows add logs of chances, at most 0. :math:`C` is concave (Theorem 7) and
goes to :math:`-\infty` on every way out (Theorem 2 (i), as no one age explains two exact
failures at different ages). A concave function is below its tangent plane.

*(b)* But for a constant, :math:`L = A + \sum n_i K_i`, with :math:`A = a \sum n_i \log x_i + b \sum
n_i \log(1 - x_i) - n \log B(a, b)`, the sums over the exact failures, and :math:`K_i = \log
\int_{l_i}^{r_i} x^{a-1} (1-x)^{b-1} dx` over the others. :math:`\log B` and each :math:`K_i` are
logs of integrals of exponentials of linear functions of :math:`(a, b)`, and so convex (Hoelder). So
:math:`A` is below its tangent plane at :math:`\bar\nu`, which is :math:`A(\nu) + n D(\nu,
\bar\nu)` at :math:`\nu`, and on the triangle :math:`K_i` is below the plane through its values at the
corners. The sum of the planes is highest at a corner. There is a best answer as :math:`L` is
continuous on the polygon, a closed and bounded set in :math:`a, b > 0`, and below :math:`c` outside.
:math:`\blacksquare`

The code draws the polygon at points where :math:`C = c - 0.01`, so that rounding does not move a
line across a point with :math:`L \ge c`. Without two exact failures at different ages nothing here
bounds the region, and nothing is proven of the fit.

The best value over the rest
----------------------------

**Theorem 16.** *Let* :math:`\phi(c)` *be concave, and known at* :math:`c_0` *with its slope*
:math:`g`.

*(a) One number* :math:`c`. *If the slope at* :math:`c_0` *is above 0 and that at a* :math:`c_1 >
c_0` *below 0,* :math:`\phi` *is nowhere higher than the point where the tangents at the two cross.*

*(b) Let* :math:`\phi(c) = \sum_i \phi_i(X_i c)`, *with concave* :math:`\phi_i`, *and let*
:math:`- \phi_i'' \ge W_i \ge 0` *wherever* :math:`|X_i (c - c_0)| \le \delta`. *Let* :math:`M = \sum
W_i X_i^{\mathsf T} X_i` *be positive definite, and* :math:`R^2 = g^{\mathsf T} M^{-1} g`. *If*
:math:`2 R \, (X_i M^{-1} X_i^{\mathsf T})^{1/2} \le \delta` *for every row,* :math:`\phi` *is nowhere
more than* :math:`R^2 / 2` *above* :math:`\phi(c_0)`, *and it goes to* :math:`-\infty` *as* :math:`|c|
\to \infty`.

*Proof.* *(a)* It is below both tangents. *(b)* Let :math:`e = c - c_0` have :math:`e^{\mathsf T} M e
\le 4 R^2`. Then :math:`|X_i e| \le 2 R (X_i M^{-1} X_i^{\mathsf T})^{1/2} \le \delta`, and so are all
points on the way from :math:`c_0`. So :math:`\phi(c) \le \phi(c_0) + g^{\mathsf T} e - \frac12
e^{\mathsf T} M e \le \phi(c_0) + R^2 / 2`. On the edge, where :math:`e^{\mathsf T} M e = 4 R^2`, it is
at most :math:`\phi(c_0) + 2 R^2 - 2 R^2 = \phi(c_0)`. A concave function that is no higher on the edge of
a convex set than at a point inside is no higher beyond. (If :math:`g = 0`, :math:`c_0` is the highest
point.)

Let :math:`\phi` not go to :math:`-\infty` along some ray from :math:`c_0`. Being concave, it then never
falls along it. Next to :math:`c_0` it is strictly concave, so it is above :math:`\phi(c_0)` where the ray
leaves the ellipsoid (or, if :math:`g = 0`, right away). It is not. So the closed convex sets on which
:math:`\phi` is above some number hold no ray, and are bounded. :math:`\blacksquare`

For the Gamma at the shape :math:`k`, with :math:`\zeta = r x` and :math:`c` the log of :math:`r /
k`, moving :math:`X_i c` by :math:`e` multiplies :math:`\zeta` by :math:`e^e`.

**Lemma 7.** *Let* :math:`U` *be a Gamma of the shape* :math:`k` *and the rate 1. While* :math:`X_i c`
*moves by at most* :math:`\delta`, *the size of the second derivative of a row's term is at least*

1. *for an exact failure,* :math:`\zeta e^{-\delta}`;
2. *for a unit still running, with* :math:`A` *the density of* :math:`\log U` *at* :math:`\log \zeta`
   *over the chance of* :math:`U > \zeta`, *and* :math:`q = A + k - \zeta`: :math:`A e^{-\delta \max(k,
   1)}` *times the higher of* :math:`q - \zeta (e^\delta - 1)` *and 1 if* :math:`k \ge 1`, *or the higher
   of* :math:`q e^{-\delta A}` *and* :math:`k` *if not (and no more than* :math:`q` *);*
3. *for one found failed, with* :math:`A` *that density over the chance of* :math:`U < \zeta`, *and*
   :math:`q = A + \zeta - k`: :math:`A e^{-\delta \zeta e^\delta} (q - \zeta (1 - e^{-\delta}))`, *or
   0;*
4. *for an interval from* :math:`\zeta_1` *to* :math:`\zeta_2`, *with* :math:`W` *the size at the start
   and* :math:`\omega = (\zeta_2 - \zeta_1) e^\delta`: :math:`W e^{-\delta} - \frac{(2 + \omega)
   \omega^2}{4} (1 - e^{-\delta})`, *or 0.*

*Proof.* A dash is a derivative in :math:`e`, for which :math:`\zeta' = \zeta`. The log of the density of
:math:`\log U` is :math:`k \log \zeta - \zeta` and a constant, with the slope :math:`k - \zeta`. The
exact failure's second derivative is :math:`-\zeta`.

*Running.* The slope of the term is :math:`-A`, and :math:`A' = A (k - \zeta + A) = A q`. By parts
:math:`E(U \,|\, U > \zeta) = k + A`. So :math:`q = E(U - \zeta \,|\, U > \zeta)`, the mean life left. One
over the hazard of :math:`U` is :math:`\int_0^\infty (1 + \xi / \zeta)^{k-1} e^{-\xi} d\xi`. For :math:`k \ge
1` it falls with :math:`\zeta`: the hazard rises, so :math:`\int_\zeta^\infty P(U > \xi) d\xi \le P(U >
\zeta)` over the hazard at :math:`\zeta`, which says that :math:`q` falls, from :math:`k` at 0 to 1. For
:math:`k < 1` all is the other way round, and it rises from :math:`k` to 1. So :math:`A' / A = q \le \max(k,
1)`. And :math:`q' = A' - \zeta = A q - \zeta`. For :math:`k \ge 1`, :math:`q` is lowest at the far end, and
:math:`q' \ge - \zeta`. For :math:`k < 1` it is lowest at the near end, and on the way down there :math:`q' \le A
q`, with :math:`A` no more than at the start, as it rises.

*Found failed.* The slope is :math:`A`, and :math:`A' = A (k - \zeta - A) = - A q`. By parts :math:`q = E(\zeta -
U \,|\, U < \zeta)`: between 0 and :math:`\zeta`, and it rises with :math:`\zeta`, as the distribution function
of :math:`U` is log-concave (its density falls if :math:`k \le 1`, and is log-concave if not). So :math:`A` is
lowest at the far end, where it has fallen by a factor of at least :math:`e^{-\delta \zeta e^\delta}`, and
:math:`q` at the near end, with :math:`q' = \zeta - A q \le \zeta`.

*Interval.* For a function :math:`\chi(U)`, given that :math:`U` is in the interval, :math:`E(\chi)' = E(\chi'
U) + \text{Cov}(\chi, k - U)`. The slope of the term is :math:`k - E(U)`, so the size of its second derivative is
:math:`W = E(U)' = E(U) - \text{Var}(U)`. In the same way :math:`\text{Var}(U)' = 2 \, \text{Var}(U) -
\kappa_3`, with :math:`\kappa_3` the third central moment, and :math:`W' = W - 2 \, \text{Var}(U) + \kappa_3`.
On the way :math:`U` is in an interval at most :math:`\omega` wide, so :math:`\text{Var}(U) \le \omega^2 / 4` and
:math:`|\kappa_3| \le \omega \, \text{Var}(U)`. So :math:`W` falls either way at a rate of at most :math:`W + (2 +
\omega) \omega^2 / 4`. :math:`\blacksquare`

For the Gompertz at one :math:`s` the summed hazard of the running units and the exact failures is proportional to
:math:`e^\theta`, and the other rows are concave: Theorem 16 (b) with :math:`\delta = 1/2`. For the
InverseGaussian at one :math:`w` an exact failure at :math:`x` has a second derivative in :math:`v - h` of at most
:math:`-(1/x + 2 + x) / 4` everywhere, so that no :math:`\delta` is needed.

Rounding
--------

What is above holds for exact numbers. The code adds to each upper bound, and takes from each lower one, a bound on
what rounding can do. That rests on one *assumption*, which is about the functions of the machine and not a theorem:
the log of a chance of a Gamma or a Beta, as computed, is within :math:`10^{-13}` of its value, as a share of its
size or of 1, whichever is more; that of an InverseGaussian within :math:`2 \cdot 10^{-13}`, and what the difference
of two nearly equal numbers loses besides, which the code adds. A sum, a product, a logarithm and an exponential are
taken to be within 64 last places of theirs.

**Theorem 17.** (Many ages.) *Let running units, or units found failed, of one Gamma have the ages* :math:`x_i`,
*with* :math:`d_i = \log x_i - \log \bar x` *at most* :math:`D` *in size. With* :math:`\ell(e)` *the log of the
chance at the age* :math:`\bar x e^e`, *the sum of their terms differs from*

.. math:: \sum_{j=0}^{8} \frac{\ell^{(j)}(0)}{j!} \sum_i n_i d_i^j

*by at most* :math:`T_8 \sum_i n_i |d_i|^9 / 9!`, *where* :math:`T_0 = A \, e^{D \beta}`, :math:`T_{j+1} =
\sum_{i \le j} \binom{j}{i} T_i \left( [i = j] \, \beta + [i < j] \, (\zeta e^D + T_{j-i}) \right)`, *with*
:math:`\beta = \max(k, 1)` *for running units and* :math:`\beta = \zeta e^D` *for units found failed.*

*The sum of their slopes in* :math:`e` *differs from the same sum with* :math:`\ell^{(j+1)}(0)` *for*
:math:`\ell^{(j)}(0)` *by at most* :math:`2 \, T_8 \sum_i n_i d_i^8 / 8!`.

*Proof.* The ninth derivative of :math:`\ell`, in size, times :math:`|d|^9 / 9!` bounds the rest of a Taylor sum. Let
:math:`\varrho = k - \zeta`. The slope of :math:`\ell` is :math:`-A` or :math:`A`, with :math:`A' = A (\varrho \pm A)`,
:math:`\varrho' = - \zeta` and :math:`\zeta' = \zeta` (the proof of Lemma 7). So the derivatives of :math:`A` follow by
Leibniz's rule from those of :math:`A` before and of :math:`\varrho \pm A`, whose derivatives of order 1 and more are
:math:`- \zeta \pm A^{(\cdot)}`. By Lemma 7 :math:`0 \le \varrho + A \le \max(k, 1)`, and :math:`0 \le A - \varrho \le
\zeta`. So over the group :math:`A` is at most :math:`T_0` and :math:`\zeta` at most :math:`\zeta e^D`, and by
induction :math:`T_j` is at least the size of the derivative of order :math:`j` of :math:`A`. For the slope the Taylor
sum up to :math:`j = 7` leaves out at most :math:`T_8 |d|^8 / 8!`, and the term :math:`j = 8` is no larger.
:math:`\blacksquare`

The rounding of that sum is bounded by the same recursion with every product taken as positive: a term of the order
:math:`j` is a sum of products of at most :math:`j` factors :math:`A`, each off by the share that its two logs are,
and of factors :math:`\zeta` and :math:`k`.
