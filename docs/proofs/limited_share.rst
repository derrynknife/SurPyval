:orphan:

Proofs: A Limited Share That Can Fail
=====================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

With ``lfp=True`` only a share :math:`p` of the units can ever fail. This page
proves which data have a best answer then, for the location and scale families,
the Exponential and the Rayleigh; that there is one peak for seven families on
failures and running units; and that the ceiling SurPyval works out for a fit is
one. Theorem 8 is about the Gamma and the Beta. It uses the notation, the lemmas and the theorems of
:doc:`/Proofs That a Fit Has a Solution`, called *the first page* here.

What is not proven stands at the end.

The model and the data
----------------------

A unit can fail with the chance :math:`p`, :math:`0 < p \le 1`, and then fails by
the time :math:`y` with the chance :math:`G(y)`, the distribution function of a
family. Otherwise it never fails. There are finitely many rows, none seen through
a window, each with a weight :math:`n_i > 0`:

- a *failed* row: an exact failure, or a unit known to have failed in a range from
  :math:`l_i` to :math:`r_i`, with :math:`r_i` finite and
  :math:`-\infty \le l_i < r_i` (found failed by :math:`r_i` where
  :math:`l_i = -\infty`). On its row the likelihood is that of the family times
  :math:`p`;
- a *running* row: a unit still running at a finite time :math:`c_j`, with the
  likelihood :math:`1 - p \, G(c_j)`.

A unit still running at the start of the family's support says nothing, and is left
out. Let :math:`n_F` be the weight of the failed rows, :math:`n_R` that of the running
ones, and :math:`C` the log-likelihood of the failed rows alone when every unit can
fail. Then

.. math::

    \ell = n_F \log p + C + \sum_j n_j \log \left[ 1 - p \, G(c_j) \right] .

For a location and scale family :math:`G(y) = \Phi(b y - a)`, with
:math:`b > 0` and :math:`y` the log of the age or the age, and :math:`C` is the
:math:`\ell(a, b)` of the first page for the failed rows.

A *member* is a set of parameters in range, with :math:`0 < p \le 1`. Each
gives :math:`\ell` a finite value, as :math:`0 < G < 1` at every time inside the
support.

Existence, for the location and scale families
----------------------------------------------

**Theorem 1.** *Let the family be the Weibull, LogNormal, LogLogistic, Normal,
Logistic, Gumbel or GumbelLEV, and let some failed row be an exact failure. Then
there is a highest point if and only if no single time explains every failed row.
If no failed row is an exact failure, but some is a range with two finite ends,
there is one if no single time explains every failed row.*

(The running rows have no say: their units may be ones that never fail.)

*Proof that there is one if no time does.* The first page's Theorem 2 applies to
the failed rows, and its proof shows that :math:`C \to -\infty` along every sequence
that leaves every closed and bounded set of :math:`b > 0`. So :math:`C` has a highest
value :math:`C^*`. Take any member, with the value :math:`L`. Consider the members
at which :math:`\ell \ge L`. As :math:`\log p \le 0` and no running row adds more than
0, they have :math:`C(a, b) \ge L`, which holds :math:`(a, b)` in a closed and bounded
set :math:`K` of :math:`b > 0`. And they have
:math:`n_F \log p \ge L - C^*`, so :math:`p \ge p_0` for some :math:`p_0 > 0`. On
:math:`K` times the interval from :math:`p_0` to 1 :math:`\ell` is continuous, and
that set is closed and bounded. So :math:`\ell` has a highest value on it, which is at
least :math:`L`, and no member outside it is as high.

*Proof that there is none if a time* :math:`t` *explains every failed row, one of them
an exact failure.* Hold :math:`p = 1/2`, and go from any :math:`(a, b)` to
:math:`(a + s t, \, b + s)`. As on the first page, no failed range loses any chance
as :math:`s` grows. An exact failure is at :math:`t`, so :math:`b t - a` stays as it
is, and it adds :math:`\log(b + s)` and a constant. A running row adds at least
:math:`n_j \log(1/2)`. So :math:`\ell \to \infty`, and no point is the highest.
:math:`\blacksquare`

**Without an exact failure.** Let :math:`e_1 < \dots < e_K` be the finite ends of all
the rows, the times :math:`c_j` among them. With no exact failure :math:`\ell` depends
only on the shares failed by those times, :math:`G_k = p \, \Phi(b e_k - a)`: a failed
range adds the log of a difference of two of them (or of one and 0), and a running row
:math:`\log(1 - G_k)`. So :math:`\ell` is defined, with values from :math:`-\infty` to
0, for any shares :math:`0 \le G_1 \le \dots \le G_K \le 1`, and it is continuous in
them. A *step* at :math:`e_s` is

.. math::

    G_k = 0 \;\; (k < s), \qquad G_s = v, \qquad G_k = w \;\; (k > s), \qquad
    0 \le v \le w \le 1 .

Let :math:`S` be the highest value of :math:`\ell` over all steps. There is one, as the
steps are a closed and bounded set.

**Theorem 2.** *Let the family be one of the same seven, and let no failed row be an
exact failure. Then there is a highest point if and only if some member has*
:math:`\ell \ge S`.

*Proof.* *The members come as near to* :math:`S` *as wanted.* Take a step. It is a limit
of steps with :math:`0 < v < w < 1`. For such a one put :math:`p = w`, let
:math:`b \to \infty`, and choose :math:`a` such that
:math:`\Phi(b e_s - a) = v / w`. Then the shares tend to that step. So :math:`\ell`
at the members comes as near to :math:`S` as wanted, by continuity. If every member is
below :math:`S`, none is the highest.

*The members tend to nothing but steps.* Let a sequence of members leave every closed and
bounded set of members. Go to a part of it on which :math:`p` tends to a number from 0 to
1, :math:`b` to one from 0 to :math:`\infty`, :math:`a` and :math:`a / b` to numbers
from :math:`-\infty` to :math:`\infty`, and each :math:`G_k` to a limit. One of these
holds:

- :math:`p \to 0`. Every :math:`G_k \to 0`: a step with :math:`v = w = 0`.
- :math:`p` tends to a number above 0, and :math:`b \to 0`. The numbers
  :math:`b e_k - a` differ from each other by :math:`b (e_k - e_i) \to 0`. So the
  :math:`G_k` have one common limit: a step at :math:`e_1` with :math:`v = w`.
- :math:`p` tends to a number above 0, :math:`b` to a finite one above 0, and
  :math:`|a| \to \infty`. The :math:`b e_k - a` go to :math:`\infty` together, or to
  :math:`-\infty` together: again one common limit.
- :math:`p` tends to a number above 0 and :math:`b \to \infty`. Let :math:`m` be the
  limit of :math:`a / b`. As :math:`b e_k - a = b (e_k - a / b)`, the share tends to 0
  at the times below :math:`m` and to the limit of :math:`p` at those above it. If
  :math:`m` is one of the times, its share tends to something between the two. That is
  a step (at :math:`m`; or, if :math:`m` is none of the times, at the first time above
  it with :math:`v = w`, or with :math:`v = w = 0` if there is none).

So along that part of the sequence :math:`\ell` tends to its value at a step, which is at
most :math:`S`.

*If some member has* :math:`\ell > S`, let :math:`L` be its value. The members with
:math:`\ell \ge L` do not leave every closed and bounded set, as along a sequence that
did, a part would tend to a value at most :math:`S < L`. So they are inside one, on which
:math:`\ell` is continuous, and there is a highest point. *If some member has*
:math:`\ell = S` *and none more*, that member is one. :math:`\blacksquare`

**Lemma 1.** *Let* :math:`e_m` *be the earliest of the ends* :math:`r_i` *of the failed
rows. If some failed row starts after it* (:math:`l_i > e_m`), *then*
:math:`S = -\infty`. *Otherwise the best step at* :math:`e_m` *has the value* :math:`S`.

*Proof.* Take a step at :math:`e_s` with :math:`\ell > -\infty`. The failed row that ends
at :math:`e_m` needs :math:`G_m > 0`, so :math:`s \le m`. A failed row needs a larger
share at its end than at its start, so none starts after :math:`e_s`, and none after
:math:`e_m`. That is the first sentence. For the second let :math:`s < m`, and compare
with the step at :math:`e_m` with :math:`v = w` and the same :math:`w`. A failed row ends
at :math:`e_m` or later. Its chance was at most :math:`w`. It starts at :math:`e_s` or
before, thus before :math:`e_m`, so its chance is :math:`w` now. A running row at
:math:`e_m` or later had :math:`1 - w`, as it has now, and one before :math:`e_m` now has
1. So no row lost. :math:`\blacksquare`

By Lemma 1, where there is a failed row, :math:`S` is the highest value of

.. math::

    v^{A} \, (w - v)^{B} \, w^{D} \, (1 - v)^{E} \, (1 - w)^{H} , \qquad
    0 \le v \le w \le 1 ,

in the log, where :math:`A` is the weight of the failed rows that end at
:math:`e_m`, :math:`B` of those that start there, :math:`D` of the other failed rows,
:math:`E` of the units running at :math:`e_m` and :math:`H` of those running later.
Its log is a sum of concave functions of linear functions of :math:`(v, w)`, so it has
no lower peak. This is the number that the code compares a fit with.

Existence, for the Exponential and the Rayleigh
-----------------------------------------------

Here :math:`G(x) = 1 - e^{-\lambda g(x)}` for an age :math:`x \ge 0`, with
:math:`g(x) = x` for the Exponential and :math:`g(x) = x^2 / 2` for the Rayleigh
(:math:`\lambda = 1 / \sigma^2`), and :math:`\lambda > 0`. Exact failures are at ages
above 0, and running units at ages above 0. A failed range starts at :math:`l_i \ge 0`;
one from 0 is a unit found failed.

**Theorem 3.** *Let there be some row. If some failed row is an exact failure, or a range that starts after age
0, there is a highest point. If there is no failed row, or if there is no running row and
every failed row is a range from 0, there is none.*

*Proof.* Let there be such a failed row. An exact failure adds
:math:`n_i [\log \lambda + \log g'(x_i) - \lambda g(x_i)]` to :math:`C`, which is bounded
above in :math:`\lambda`, and goes to :math:`-\infty` as :math:`\lambda \to 0` and as
:math:`\lambda \to \infty`. A range from :math:`l_i > 0` to :math:`r_i` has a chance of at
most :math:`\lambda (g(r_i) - g(l_i))` and of at most :math:`e^{-\lambda g(l_i)}`, so its
log goes to :math:`-\infty` at both ends too, and it is never above 0. No other row adds
more than 0. So :math:`C` is bounded above and goes to :math:`-\infty` at both ends of
:math:`\lambda`, and the proof of Theorem 1 holds with an interval of :math:`\lambda` in
the place of :math:`K`.

With no failed row :math:`\ell = \sum n_j \log[1 - p \, G(c_j)]` is below 0 at every
member, and tends to 0 as :math:`p \to 0`. With no running row and only ranges from 0,
:math:`\ell = \sum n_i \log[p \, G(r_i)]` is below 0 at every member, and tends to 0 at
:math:`p = 1` as :math:`\lambda \to \infty`. :math:`\blacksquare`

What is left are units found failed (ranges from 0) and units still running, with some of
each. At the ages :math:`e_1 < \dots < e_K` at which units were looked at, let
:math:`f_k` be the weight of those found failed and :math:`h_k` of those running. Let
:math:`n = n_F + n_R`, :math:`q = n_F / n`, and

.. math::

    L_0 = n_F \log q + n_R \log(1 - q) ,

the highest log-likelihood of a law with the same chance of failure at every age.

**Theorem 4.** *On such data:*

1. *there is a highest point if and only if some member has* :math:`\ell \ge L_0`;
2. *there is one if the share found failed at the youngest age is below the share over
   all:* :math:`f_1 / (f_1 + h_1) < q`;
3. *if, at every age, the share found failed among the units looked at up to it is at
   least* :math:`q`, *then no member is above* :math:`L_0`. *With two ages or more there is
   then no highest point. With one age a whole curve of members has the highest value.*

*Proof.* 1. Let a sequence of members leave every closed and bounded set of them. On a part
of it :math:`p \to 0` or :math:`\lambda \to 0`, and a unit found failed has a chance that
goes to 0, so :math:`\ell \to -\infty`; or :math:`\lambda \to \infty` with :math:`p` tending
to some :math:`p_1 > 0`. Then every :math:`p \, G(e_k) \to p_1`, and :math:`\ell` tends to
:math:`n_F \log p_1 + n_R \log(1 - p_1) \le L_0`. With :math:`p = q` that limit is
:math:`L_0`, so members come as near to :math:`L_0` as wanted. The rest is the end of the
proof of Theorem 2, with :math:`L_0` for :math:`S`.

2. Put :math:`p = q` and :math:`\varepsilon = e^{-\lambda g(e_1)}`. As
:math:`\lambda \to \infty`, :math:`\varepsilon \to 0`, and
:math:`e^{-\lambda g(e_k)} / \varepsilon \to 0` for :math:`k > 1`. So

.. math::

    \ell = L_0 + \varepsilon \left[ h_1 \frac{q}{1 - q} - f_1 \right] + o(\varepsilon) .

The bracket is above 0 exactly when :math:`f_1 (1 - q) < h_1 q`, that is when
:math:`f_1 / (f_1 + h_1) < q`. Then some member is above :math:`L_0`, and 1 applies.

3. Let :math:`G_k = p \, G(e_k)`, which rises with :math:`k`. The log is below its
tangents:

.. math::

    \ell - L_0 \le \sum_k (G_k - q) \, d_k , \qquad
    d_k = \frac{f_k}{q} - \frac{h_k}{1 - q} .

Let :math:`D_k = d_1 + \dots + d_k`. By hypothesis the units looked at up to
:math:`e_k` have a share found failed of at least :math:`q`, which says that
:math:`D_k \ge 0`. And :math:`D_K = n - n = 0`. So

.. math::

    \sum_k (G_k - q) \, d_k = \sum_k G_k \, d_k = \sum_{k < K} D_k (G_k - G_{k + 1}) \le 0 .

So no member is above :math:`L_0`. One that is level with it needs every tangent to be met
where it touches, :math:`G_k = q` for every :math:`k`. With two ages or more that is
impossible, as :math:`G_1 < G_2`, and by 1 there is no highest point. With one age it is the
one equation :math:`p \, G(e_1) = q`, which a curve of members solves. :math:`\blacksquare`

One peak, on failures and running units
---------------------------------------

Now let every failed row be an exact failure, and let the family be the Normal, LogNormal,
Gamma, Beta, InverseGaussian, Exponential or Rayleigh. Its density is, on the times
:math:`x` of its support,

.. math::

    f_\theta(x) = k(x) \, e^{\theta \cdot T(x) - A(\theta)} , \qquad
    A(\theta) = \log \int k(x) \, e^{\theta \cdot T(x)} dx ,

with :math:`k > 0` continuous and the *natural parameters* :math:`\theta`, which range over
an open convex set:

.. list-table::
   :header-rows: 1
   :widths: 24 34 42

   * - Family
     - :math:`T(x)`
     - :math:`\theta`
   * - Normal, LogNormal
     - :math:`(y, \; y^2)`, with :math:`y` the age or its log
     - :math:`(\mu / \sigma^2, \; -1 / (2 \sigma^2))`, the second below 0
   * - Gamma
     - :math:`(\log x, \; x)`
     - :math:`(\alpha, \; -\beta)`, with :math:`\alpha > 0` and :math:`\beta > 0`
   * - Beta
     - :math:`(\log x, \; \log(1 - x))`
     - :math:`(\alpha, \; \beta)`, both above 0
   * - InverseGaussian
     - :math:`(x, \; 1 / x)`
     - :math:`(-\lambda / (2 \mu^2), \; -\lambda / 2)`, both below 0
   * - Exponential, Rayleigh
     - :math:`g(x)`
     - :math:`-\lambda`, below 0

The map from the family's own parameters to :math:`\theta` is one-to-one and smooth both
ways.

**Lemma 2.** *For any time* :math:`c` *inside the support, and for* :math:`c = \infty`,
:math:`B_c(\theta) = \log \int_{x \le c} k(x) \, e^{\theta \cdot T(x)} dx` *is strictly
convex. So is* :math:`A = B_\infty`.

*Proof.* Hölder's inequality gives
:math:`B_c(s \theta + (1 - s) \theta') \le s B_c(\theta) + (1 - s) B_c(\theta')` for
:math:`0 < s < 1`. The two sides are equal only if
:math:`(\theta - \theta') \cdot T(x)` is constant on the times up to :math:`c`. In each line
of the table 1 and the components of :math:`T` are linearly independent on every interval,
so that needs :math:`\theta = \theta'`. :math:`\blacksquare`

A *peak* is a member that no member near it beats. Write :math:`\phi = \log p \le 0` and
:math:`F_j = F_\theta(c_j)` for the family's chance of failure by :math:`c_j`. Let
:math:`h(u) = \log(1 - e^u)` for :math:`u < 0`. It falls, and it is concave:
:math:`h'(u) = -e^u / (1 - e^u)` falls.

**Theorem 5.** *Let there be an exact failure and a running row, and let*
:math:`(\hat \theta, \hat \phi)` *be a peak. Then it is the only highest point, and there is
no other peak, nor any other member at which the slope in* :math:`\theta` *is 0 and the slope
in* :math:`\phi` *is 0, or at least 0 with* :math:`\phi = 0`.

*Proof.* At a peak the slopes are as in the last clause. So let
:math:`(\hat \theta, \hat \phi)` be any member at which they are. Let :math:`\hat F_j` be the
:math:`F_j` there, and

.. math::

    w_j = n_j \, \frac{\hat p \, \hat F_j}{1 - \hat p \, \hat F_j} , \qquad W = \sum_j w_j .

The slope of :math:`\ell` in :math:`\phi` is :math:`n_F - W`. So :math:`W \le n_F`, with
:math:`W = n_F` where :math:`\hat \phi < 0`. As :math:`h` is below its tangent, for every member

.. math::

    \ell(\theta, \phi) \;\le\; \text{const} + (n_F - W) \, \phi + U(\theta) , \qquad
    U(\theta) = \sum_i n_i \log f_\theta(x_i) - \sum_j w_j \log F_\theta(c_j) ,

with equality at :math:`(\hat \theta, \hat \phi)`. The middle term is at most what it is at
:math:`\hat \phi`: it is 0 throughout, or :math:`\hat \phi = 0` is the largest :math:`\phi`.
And as :math:`\log F_\theta(c) = B_c(\theta) - A(\theta)`,

.. math::

    U(\theta) = \theta \cdot \sum_i n_i T(x_i) - (n_F - W) A(\theta) - \sum_j w_j B_{c_j}(\theta)
    + \text{const} .

:math:`n_F - W \ge 0` and every :math:`w_j > 0`, so by Lemma 2 :math:`U` is strictly concave.
The slope of :math:`U` at :math:`\hat \theta` is that of :math:`\ell`, as the tangent touches
there: 0. So :math:`U(\theta) < U(\hat \theta)` for every other :math:`\theta`, and

.. math::

    \ell(\theta, \phi) \le \ell(\hat \theta, \hat \phi) ,

with equality only at :math:`\theta = \hat \theta`. There :math:`\ell` is strictly concave in
:math:`\phi`, as :math:`h` is, so it is equal only at :math:`\hat \phi`. The member is the only
highest point. As this holds of every member of the kind named, there is only one.
:math:`\blacksquare`

With no running row :math:`\ell` rises in :math:`p`, so :math:`p = 1` in every peak, and the rest
is the fit without a limited share: :math:`\theta \cdot \sum n_i T(x_i) - n_F A(\theta)`, which is
strictly concave too.

The fit in hand
---------------

**Theorem 6.** *Let the rows and the family be as in Theorem 5. Let* :math:`(\hat \theta, \phi_0)`
*be the numbers that a search returned. Take any* :math:`\phi_1 \le 0` *for which the weights*
:math:`w_j`, *worked out at* :math:`(\hat \theta, \phi_1)`, *have a sum* :math:`W \le n_F`. *Let*
:math:`\Delta` *be a number with* :math:`U(\theta) - U(\hat \theta) \le \Delta` *for every*
:math:`\theta`, *for the* :math:`U` *with those weights. Then no member has a log-likelihood that is
more than*

.. math::

    \Delta + (n_F - W) \, |\phi_1| + |s \, (\phi_1 - \phi_0)|

*above that at* :math:`(\hat \theta, \phi_0)`, *where* :math:`s` *is the slope of* :math:`\ell` *in*
:math:`\phi` *at* :math:`(\hat \theta, \phi_0)`.

*Proof.* The tangents of :math:`h` at :math:`(\hat \theta, \phi_1)` give, as in the last proof, for
every member

.. math::

    \ell(\theta, \phi) - \ell(\hat \theta, \phi_1) \le (n_F - W) (\phi - \phi_1)
    + U(\theta) - U(\hat \theta) .

As :math:`\phi \le 0` and :math:`n_F - W \ge 0`, the first term is at most
:math:`(n_F - W) |\phi_1|`. And :math:`\ell(\hat \theta, \phi)` is concave in :math:`\phi`, so
:math:`\ell(\hat \theta, \phi_1) - \ell(\hat \theta, \phi_0) \le s \, (\phi_1 - \phi_0)`.
:math:`\blacksquare`

This is the number that the code works out. :math:`\phi_1` is the best :math:`\phi` for
:math:`\hat \theta`, rounded down so that :math:`W` as computed is not above :math:`n_F`.
:math:`U` is concave, so :math:`\Delta` is the ceiling of Theorems 5 and 6 of the first page, taken
on :math:`U` in the natural parameters. (The simplex and the bound of its Theorem 6 are for any
number of parameters.) The sum of the three is reported as ``model.maximum_gap``.

*Rounding.* The code takes :math:`\phi_1` so low that the sum :math:`W` as computed is at most
:math:`n_F (1 - 10^{-12})`. The relative error of adding up some thousands of positive numbers is
less than that, so the exact sum of the weights *as computed* is at most :math:`n_F`. And a weight
as computed is the slope of the tangent of :math:`h` at a point a rounding error away. That tangent
is above :math:`h` as well, and differs from the one at the point itself by the square of the error.
It costs :math:`10^{-12} \, n_F |\phi_1|`, which is in the gap reported. *What is left as an
assumption* is that the slopes of :math:`U` are computed to the accuracy that Theorem 6 of the first
page asks for.

Where there can be more than one peak
-------------------------------------

For the Weibull, LogLogistic, Logistic, Gumbel and GumbelLEV, and for every family where some unit was
found failed or failed in a range, Theorem 5 is not proven. There the code covers the plane with
triangles.

**Theorem 7.** *Let the family be a location and scale family, and let* :math:`t = (a, b)` *range over a
triangle with the corners* :math:`t_1, t_2, t_3`, *in* :math:`b \ge 0`. *Let* :math:`t_0` *be a point with*
:math:`b > 0`, *let* :math:`\phi_1 \le 0`, *and for each running row let* :math:`u_j` *be any number
with* :math:`\phi_1 + u_j < 0`. *Let* :math:`w_j = n_j e^{\phi_1 + u_j} / (1 - e^{\phi_1 + u_j})`
*have a sum* :math:`W \le n_F`. *Then at every member with* :math:`(a, b)` *in the triangle*

.. math::

    \ell \;\le\; \max_{k = 1, 2, 3} \Big\{ C(t_0) + \nabla C(t_0) \cdot (t_k - t_0) + n_F \phi_1
    + (n_F - W) |\phi_1| \\
    + \sum_j n_j h(\phi_1 + u_j) - \sum_j w_j \left[ \log G_j(t_k) - u_j \right] \Big\} ,

*with* :math:`G_j(a, b) = \Phi(b c_j - a)`.

*Proof.* :math:`C` is concave (Theorem 1 of the first page), so it is below its tangent plane at
:math:`t_0`. :math:`\log G_j` is concave in :math:`(a, b)`, also at :math:`b = 0`, by Lemma 1 of the
first page. So inside the triangle it is at least the linear function :math:`\Lambda_j(t)` that has its
values at the corners. :math:`h` falls and is below its tangent, so

.. math::

    h(\phi + \log G_j(t)) \le h(\phi + \Lambda_j(t)) \le h(\phi_1 + u_j)
    - \frac{w_j}{n_j} \left[ \phi - \phi_1 + \Lambda_j(t) - u_j \right] .

(Here :math:`\phi + \Lambda_j(t) < 0`, as :math:`\Lambda_j \le \log G_j < 0`, so both
sides are defined.) Add up the rows.
The terms in :math:`\phi` are :math:`(n_F - W)(\phi - \phi_1) + n_F \phi_1`, at most
:math:`(n_F - W) |\phi_1| + n_F \phi_1`. What is left is linear in :math:`t`, and a linear function on a
triangle is highest at a corner. :math:`\blacksquare`

Triangles are needed only where a member can be as high as the fit. No running row adds more than 0 and
:math:`\log p \le 0`, so that is where :math:`C(a, b)` is at least the fit's log-likelihood, and
therefore where every tangent plane of :math:`C` is. The code takes tangent planes that leave a bounded
polygon of :math:`b \ge 0`, cuts it into triangles, and halves each one whose bound is more than
:math:`2.5 \cdot 10^{-7}` above the fit.

Close to the fit such bounds are not low enough, however small the triangles. There the code shows that :math:`\ell` is concave in all three parameters, and uses the first page's
Theorems 5 and 6. **That step, and an allowance for the rounding of the triangles' bounds that is proven
to be enough, are not written out here.** So a fit that is ``"verified"`` in this way is argued, and not
proven.

The Gamma and the Beta
----------------------

Here a failed range may also end where the support does (at 1, for the Beta): the unit failed at some
time after :math:`l_i`. It is not a running row, as a unit that never fails is no part of it. In
:math:`C`, where every unit can fail, it is the row of a unit running at :math:`l_i`.

**Theorem 8.** *Let the family be the Gamma or the Beta, and suppose of it that* :math:`C \to -\infty`
*along every sequence that leaves every closed and bounded set of parameters, if some failed row is an
exact failure or a range with both ends inside the support, and no single time explains every failed
row. Let some failed row be an exact failure. Then there is a highest point if and only if no single
time explains every failed row. If no failed row is an exact failure, but some is a range with both ends
inside the support, there is one if no single time explains every failed row.*

(What is supposed is a statement about the family without a limited share. It belongs on the family's own
page, and until it stands there Theorem 8 settles nothing by itself.)

*Proof that there is one if no time does.* The first half of the proof of Theorem 1 uses only that
:math:`C` is continuous and goes to :math:`-\infty` in that way, that no running row adds more than 0,
and that :math:`p \le 1`. So it holds here word for word.

*Proof that there is none if a time* :math:`t` *explains every failed row, one of them an exact
failure.* The exact failure is at :math:`t`, inside the support. Hold :math:`p = 1/2`, and take members
that gather at :math:`t` with :math:`F(t) = 1/2` in each: for the Gamma a shape that grows without end,
scaled so; for the Beta :math:`a + b \to \infty`, with their ratio such that it is so. With shapes of
at least 1 the densities are log-concave, and then so is :math:`F` (Lemma 1 of the first page, whose
proof uses nothing else of :math:`\varphi`). Let
:math:`s > 0`. As the mass gathers, :math:`F(t + s)` is above 3/4 from some member on. The slope of
:math:`\log F` falls, so at :math:`t` it is at least
:math:`\log(F(t + s) / F(t)) / s \ge \log(3/2) / s`, and the density at :math:`t` is at least
:math:`\log(3/2) / (2 s)`. As :math:`s` was any number, that density grows without end. Every other
failed row is an exact failure at :math:`t` too, or a range with :math:`t` in it or at one end, whose
probability tends to at least :math:`p / 2 = 1/4`. A running row has at least
:math:`1 - p = 1/2`. So :math:`\ell \to \infty`. :math:`\blacksquare`

Where no law of any kind is above S
-----------------------------------

Without an exact failure SurPyval refuses data for which no choice of the shares, by a law of any kind,
is above :math:`S`. No member is above it then. This is why none is level with it either, but on data of
one or two ages.

The ends :math:`e_1 < \dots < e_K` cut the times into cells: up to :math:`e_1`, from :math:`e_1` to
:math:`e_2`, and so on, and after :math:`e_K`, with "never" in the last. Let
:math:`q_0, \dots, q_K \ge 0` be their masses, with the sum 1. The probability :math:`P_i` of a row is
the sum of the masses of some neighbouring cells: for a running row, of all cells after its age.

**Theorem 9.** *Let no failed row be an exact failure, let there be a failed row, and let*
:math:`S > -\infty` *be the highest value of* :math:`\ell` *over all masses* :math:`q`. *Let*
:math:`(v, w)` *be the best step at* :math:`e_m`, *the earliest end of a failed row. With* :math:`K \ge 3`
*no member has* :math:`\ell \ge S`, *and there is no highest point. With* :math:`K = 2` *some member has
exactly when* :math:`m = 1` *and* :math:`0 < v < w < 1`, *and with* :math:`K = 1` *exactly when*
:math:`v < 1`. *Then a whole curve of members has it.*

*Proof.* No member is above :math:`S`, as its shares are one choice of :math:`q`. Suppose that one is
level with it. :math:`\ell` is a sum of :math:`n_i \log P_i`, strictly concave in each :math:`P_i`, and
the :math:`P_i` are linear in :math:`q`. Two best choices with a different :math:`P_i` would have a
better one halfway. So the member has the same :math:`P_i` as the best step. In a member
:math:`0 < G_1 < \dots < G_K < 1`, so all its masses are above 0. It is a highest point inside the set of
all :math:`q` with the sum 1, so the slope in :math:`q_k`, the sum of :math:`n_i / P_i` over the rows
that hold cell :math:`k`, is the same for every cell. From the cell before :math:`e_k` to the one after
it, that sum gains the rows that start at :math:`e_k` and loses those that end there. So at every
:math:`e_k` the sum of :math:`n_i / P_i` over the rows that start there is that over the rows that end
there. Some row starts or ends at each :math:`e_k`, so both sums are above 0: at every :math:`e_k` some
row starts, and some failed row ends.

As no failed row ends before :math:`e_m`, :math:`m = 1`. As :math:`S > -\infty`, no failed row starts
after :math:`e_1` (Lemma 1). So the rows that start at an :math:`e_k` with :math:`k \ge 2` are running
ones, and there is one. Its :math:`P_i` is :math:`1 - G_k` in the member and :math:`1 - w` in the step.
So :math:`G_k = w` for every :math:`k \ge 2`. As :math:`G_2 < G_3`, there is no third. That is the
statement for :math:`K \ge 3`.

Let :math:`K = 2`. As shown, a level member has :math:`m = 1` and :math:`G_2 = w`. A failed row that ends
at :math:`e_1` has :math:`P_i = G_1` in it and :math:`v` in the step, so :math:`G_1 = v`, and
:math:`0 < v < w < 1`. The other way round, let :math:`m = 1` and :math:`0 < v < w < 1`. For every
:math:`p` with :math:`w < p < 1` there is one pair :math:`b > 0` and :math:`a` with
:math:`\Phi(b e_1 - a) = v / p` and :math:`\Phi(b e_2 - a) = w / p`. Those members are level.

Let :math:`K = 1`. Then :math:`m = 1`, and every row is a unit found failed by :math:`e_1` or running at
it. So :math:`\ell` depends on :math:`G_1` alone and is highest at :math:`G_1 = v`, which is above 0.
In a member :math:`G_1` is any number between 0 and 1, and each is that of a whole curve of them.
:math:`\blacksquare`

*How the code knows that no choice is above* :math:`S`. Let :math:`P_i` be those of the best step, and
:math:`s_k` its slope in :math:`q_k`. For any masses :math:`q'`, with the probabilities :math:`P_i'`, as
:math:`\log x \le x - 1`,

.. math::

    \sum_i n_i \log \frac{P_i'}{P_i} \le \sum_i n_i \left( \frac{P_i'}{P_i} - 1 \right)
    = \sum_k q_k' s_k - n \le \max_k s_k - n ,

with :math:`n` the weight of all the rows. So :math:`S` is the highest of all if no :math:`s_k` is above
:math:`n`. And only then: where one is, a little mass moved to that cell gains. *Rounding:* data are refused on this,
so it is decided exactly or not at all. For counts, where no failed row starts at :math:`e_m`, :math:`v`
and :math:`w` are fractions, and so is each :math:`s_k`: those next to :math:`n` are compared as such.
Elsewhere an :math:`s_k` may be next to :math:`n` only in a cell where the best step has mass, where it is
:math:`n`: :math:`\sum_k q_k s_k = n`, and no mass can be moved to a gain among those cells, as every such
move gives a step again. Any other has to be below :math:`n` by at least :math:`10^{-9} n`, and by more
where some row has a very small part of the weight. Where that does not settle it the data are fitted, and
the fit is compared with :math:`S`.

What is not proven here
-----------------------

- *The Gamma and Beta: what Theorem 8 supposes of them,* that :math:`C \to -\infty` on every way out when
  no time explains the failed rows.
- *The Gompertz: which data have a best answer.* Both that, and that a law can gather at a time with the
  density there growing without end, are to be proven for it.
- *The InverseGaussian: which data have a best answer.* Nothing is said.
- *How many peaks* there can be where Theorem 5 does not apply.
- *Convergence.* Theorem 5 has only one peak, but the best share can be 1, at the end of its range, which a
  climb in :math:`p` or its logit does not reach in finitely many steps. Nothing is proven of climbs here.
- Late entry and other windows with a limited share, and a parameter held at a value.
