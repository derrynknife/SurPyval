:orphan:

Proofs for the Count Models
===========================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Lemmas 1, 2, 3, 4 and 5; Theorems 1, 2, 3, 4, 5,
5a, 7, 8, 9, 10, 11, 13, 14, 15, 15a, 15b, 15c, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
26, 26a, 27, 28, 29, 30 and 31. In Lean with limits: Theorem 6 (left out: (b): the
Geometric with ``p = 1`` and ``N_0``, ``N_1``, under which the data are impossible);
Theorem 12 (left out: the two log-likelihoods of the example, -55.29 and -53.31).
Everything else is worked out here, and Lean has not checked it, also where this page
calls it proven. :doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

This page is about the Poisson, the Geometric, the BetaGeometric, the
NegativeBinomial, the Hypoexponential and ``Discretize`` of a continuous family,
fitted by maximum likelihood without windows (no late entry and no right
truncation; the BetaGeometric with late entry too, where it says so), and about
the NegativeBinomial and the BetaGeometric in windows of any kind and ``PromotionTime``, each in a section of its own. For each it
gives what is proven of four statements: when there is a best answer, how many
peaks there can be, whether a climb gets to the best one, and the ceiling that
proves a fit in hand. A step that is not proven says so where it stands.

"The first page" is *Proofs That a Fit Has a Solution*. Its Theorems 4, 5 and 6
are used here.

The data and the words
----------------------

A count is :math:`k = 1, 2, \dots`, the trial of the failure. Write
:math:`y = k - 1 \ge 0`, the trials survived. (A Poisson's count is :math:`y`
itself.) There are finitely many rows. Row :math:`i`, with the weight
:math:`n_i > 0`, says that its count is in the set :math:`A_i` of consecutive whole
numbers from :math:`s_i` to :math:`b_i`:

- a count seen exactly has :math:`s_i = b_i`;
- a unit still running has :math:`b_i = \infty`;
- a unit found failed has :math:`s_i = 0`.

A row that allows every count says nothing and is left out. Some row is left. The
log-likelihood is

.. math::

    \ell = \sum_i n_i \log P(y \in A_i) \le 0 .

A row *ends* if :math:`b_i < \infty`, and *starts late* if :math:`s_i \ge 1`. A
row that does not start late ends, and one that does not end starts late.

A *member* is a law of the family. An *edge law* is a limit of members that is not
one itself. "Best answer" means a member at which :math:`\ell` is highest.

Three lemmas
------------

**Lemma 1. Edges.** *Let the parameters range over an open set* :math:`U`, *and
let* :math:`\ell` *be continuous there. Suppose that every sequence in* :math:`U`
*has a part along which either the parameters tend to a point of* :math:`U`, *or*
:math:`\ell` *tends to its value,* :math:`-\infty` *included, at a law of a set*
:math:`E` *of edge laws; and that every law in* :math:`E` *is such a limit. Then
there is a best answer if and only if some member is at least as likely as every
law in* :math:`E`.

*Proof.* Let :math:`M` be the supremum of :math:`\ell` over the members. As each
edge law is a limit, none is above :math:`M`. A best answer is therefore at least as
likely as all of them. Conversely let the member :math:`\theta_0` be at least as
likely as every edge law. If :math:`\ell(\theta_0) = M` it is a best answer. If not,
take a sequence with :math:`\ell \to M`. Along a part of it the parameters tend to a
point of :math:`U`, as the edge laws are at most :math:`\ell(\theta_0) < M`. By
continuity :math:`\ell` is :math:`M` there. :math:`\blacksquare`

**Lemma 2. Climbs.** *In Lemma 1 let* :math:`\ell` *be smooth, and let a climb (as
in Theorem 4 of the first page) start at a member more likely than every law in*
:math:`E`. *Then every point that it gathers at is a member at which the slope of*
:math:`\ell` *is zero. If there is only one such point as likely as the start or
more, the climb converges to it.*

*Proof.* The members as likely as the start or more form a closed and bounded set
inside :math:`U`: a sequence of them has a part that tends to a point of :math:`U`, as
the edge laws are less likely. The proof of Theorem 4 uses nothing else.
:math:`\blacksquare`

**Lemma 3. Variances.** *Let* :math:`Y` *have a mass function* :math:`f` *on
consecutive whole numbers with* :math:`f(y + 1) / f(y)` *not rising in* :math:`y`,
*and a finite variance. Let* :math:`A` *be a set of consecutive numbers of positive
chance. Then* :math:`\mathrm{Var}(Y \mid A) \le \mathrm{Var}(Y)`. *Where the ratio
falls strictly and* :math:`A` *leaves something out, the variance is strictly less.*

*Proof.* Take away one number at a time, at one end. Let :math:`W \ge 0` be the
distance from that end, so that :math:`W = 0` is taken away. The masses of
:math:`W` have the same property, from whichever end they are counted. Let :math:`h(w) =
P(W = w \mid W \ge w)`. As :math:`1 / h(w) = \sum_{i \ge 0} f(w + i) / f(w)` does not
rise, :math:`h` does not fall. Write :math:`\pi = h(0) < 1`, and let :math:`\mu` and
:math:`v` be the mean and the variance of :math:`W` given :math:`W \ge 1`.

Given :math:`W \ge 1`, :math:`P(W > j)` is at most :math:`(1 - \pi)^j`, so
:math:`\mu = \sum_{j \ge 0} P(W > j) \le 1 / \pi`. The mean of :math:`W - j` given
:math:`W > j` is a sum of products of the factors :math:`1 - h`, which do not rise, so
it is at most :math:`\mu`. Therefore, still given :math:`W \ge 1`,

.. math::

    \mathrm{E} \left[ \tfrac12 W (W + 1) \right]
    = \sum_{j \ge 0} P(W > j) \, \mathrm{E}[W - j \mid W > j]
    \le \mu \sum_{j \ge 0} P(W > j) = \mu^2 .

So :math:`v \le \mu^2 - \mu \le (1 - \pi) \mu^2`, the last because
:math:`\pi \mu \le 1`. Without the condition the variance is
:math:`(1 - \pi) v + \pi (1 - \pi) \mu^2 \ge (1 - \pi) v + \pi v = v`. If the ratio
falls strictly, :math:`h` rises strictly, so :math:`P(W > 1 \mid W \ge 1) = 1 - h(1) <
1 - \pi`, hence :math:`\pi \mu < 1` and all of it is strict.

Upper ends without end are taken away in the limit: the variance given
:math:`Y \le B` rises with :math:`B`, to that of :math:`Y`. :math:`\blacksquare`

The Poisson and the Geometric
-----------------------------

For the Poisson :math:`f(y) = e^{-\mu} \mu^y / y!` with :math:`\mu \ge 0`. At the end
:math:`\mu = 0` it is the law of a count that is always 0. For the Geometric
:math:`f(y) = p (1 - p)^y` with :math:`0 < p \le 1`. At the end :math:`p = 1` it is the
same law. In both the end is a member. The other end, :math:`\mu = \infty` or
:math:`p = 0`, is no law.

**Theorem 1.** *For the Poisson and for the Geometric:*

*(a) If no row starts late, the best answer is* :math:`\mu = 0`, *or*
:math:`p = 1`. *It is the only one.*

*(b) If no row ends, there is none.*

*(c) Else there is exactly one best answer, inside the range. It is the only point
at which the slope is zero, and there is no other peak.*

*Proof.* (a) Every row allows 0, so at the end every row is certain and
:math:`\ell = 0`. Elsewhere in the range every count has a chance above 0, and each
row leaves some count out, so :math:`\ell < 0`.

(b) Every row is :math:`y \ge s_i` with :math:`s_i \ge 1`. As :math:`\mu \to \infty`, or
:math:`p \to 0`, every such chance tends to 1 and :math:`\ell \to 0`, while
:math:`\ell < 0` at every member (at the end of the range it is :math:`-\infty`).

(c) Let :math:`t = \log \mu`, or :math:`t = \log(1 - p) < 0`. A row that starts late has
a chance that tends to 0 as :math:`t \to -\infty`, and one that ends as :math:`t` goes
to its other end. So :math:`\ell \to -\infty` both ways, and a continuous function that
does so has a highest point. (At the end of the range :math:`\ell = -\infty`.) It
remains to show that :math:`\ell` is strictly concave in :math:`t`.

*Geometric.* The chance of a row is :math:`e^{s t}` if it does not end, whose log is
linear, and :math:`e^{s t} (1 - e^{m t})` with :math:`m = b - s + 1` if it does. The
second derivative of the log of that is :math:`-m^2 e^{m t} / (1 - e^{m t})^2 < 0`, and
some row ends.

*Poisson.* The mass is :math:`e^{t y} / y!` over :math:`C(t) = \sum_y e^{t y} / y!`. The
second derivative of :math:`\log \sum_{y \in A} e^{t y} / y!` is
:math:`\mathrm{Var}(y \mid A)`, and that of :math:`\log C` is :math:`\mathrm{Var}(y)`. So
a row adds :math:`n_i [ \mathrm{Var}(y \mid A_i) - \mathrm{Var}(y) ]`, which is below 0
by Lemma 3, as :math:`f(y + 1) / f(y) = \mu / (y + 1)` falls strictly.
:math:`\blacksquare`

**Convergence.** In case (c) a climb in :math:`t` converges to the best answer from any
start inside the range, by Lemma 2 (the edges have :math:`\ell = -\infty`). In case (a)
the answer is known without a search.

**The fit in hand.** In case (a) the answer is exact. For counts seen exactly the slope
of the Poisson's :math:`\ell` is zero at :math:`\mu = \bar y`; for counts seen exactly
and units still running the Geometric's :math:`\ell` is :math:`F \log p + S \log(1 -
p)`, with :math:`F` failures and :math:`S` trials survived, and is highest at :math:`F /
(F + S)`. For other rows :math:`\ell` is concave in :math:`t`, and Theorems 5 and 6 of
the first page bound it over the whole range, on what they assume of computed slopes.

Units that were only found failed or still running
--------------------------------------------------

Let every row say either that a unit had failed by the count :math:`x_i \ge 1`, with the
chance :math:`F(x_i)`, or that it was still running then, with the chance
:math:`1 - F(x_i)`; and let there be both kinds. Let :math:`\bar p` be the share of the
weight that was found failed. Call the data *flat* if at every count :math:`x` the rows
with :math:`x_i \le x` have a share found failed of at least :math:`\bar p`.

**Theorem 2.** *Let the data be flat, with rows at two counts* :math:`x_i` *or more. Then
no NegativeBinomial and no BetaGeometric is a best answer. With all of the rows at
one count, a whole curve of members is best.*

*Proof.* Write :math:`F_i = F(x_i)` and :math:`\delta_i = 1` for a unit found failed, else
0. :math:`\ell` is a strictly concave function of the numbers :math:`F_i`, so with
:math:`F_i` in the place of :math:`\bar p` in every row

.. math::

    \ell(F) - \ell(\bar p) \le \sum_i n_i \left[ \frac{\delta_i}{\bar p} -
    \frac{1 - \delta_i}{1 - \bar p} \right] (F_i - \bar p)
    = \frac{1}{\bar p (1 - \bar p)} \sum_i n_i (\delta_i - \bar p) F_i ,

with equality only if every :math:`F_i = \bar p` (:math:`\sum n_i (\delta_i - \bar p) =
0`). Order the rows by :math:`x_i`, those of one count together, and write
:math:`G(x) = \sum_{x_i \le x} n_i (\delta_i - \bar p)`. Flat data have :math:`G \ge 0`,
and :math:`G = 0` at the last count. Summation by parts gives
:math:`\sum_i n_i (\delta_i - \bar p) F_i = - \sum G(x) \, [F(x') - F(x)] \le 0`, over
the counts :math:`x` that rows have and the next one, :math:`x'`. So no law of any kind is
above :math:`\ell(\bar p)`, and one that equals it has :math:`F(x_i) = \bar p` in every
row. A member's :math:`F` rises strictly from each count to the next. With two counts it
is below. But both families come as near as one likes, along members under which a unit
fails at its first trial with a chance that tends to :math:`\bar p` or else ever later
(the edge laws :math:`N_w` below, with :math:`w = 1 - \bar p`).

With one count :math:`x`, the members with :math:`F(x) = \bar p` are best. For every
:math:`r` some :math:`p`, and for every :math:`a + b` some :math:`a`, gives that, as
:math:`F(x)` runs over all of (0, 1). :math:`\blacksquare`

The NegativeBinomial
--------------------

The parameters are :math:`r > 0` and :math:`0 < p < 1`. Write :math:`q = 1 - p`,
:math:`a = r q`, :math:`\theta = 1 / r` and :math:`m = r q / p`, the mean of :math:`y`.
Then

.. math::

    f(0) = p^r = (1 - q)^{a / q} , \qquad
    \frac{f(y + 1)}{f(y)} = \frac{a + q y}{y + 1} .

Let :math:`N_w` be the law, for :math:`0 \le w \le 1`, under which :math:`y = 0` with the
chance :math:`1 - w`, and :math:`y` is above every number with the chance :math:`w`: the
unit fails at its first trial or never.

**Theorem 3. Existence.**

*(a) If no row starts late, or no row ends, there is no best answer.*

*(b) Else there is one if and only if some NegativeBinomial is at least as likely as
the best Poisson of* :math:`y` *and, where no row both starts late and ends, as the best*
:math:`N_w`.

*Proof.* Take members :math:`(a_k, q_k)`, and a part along which :math:`a_k \to a \in [0,
\infty]` and :math:`q_k \to q \in [0, 1]`. If :math:`0 < a < \infty` and :math:`0 < q <
1` the parameters tend to a member. Otherwise:

- :math:`a = \infty`. Every ratio :math:`f(y) / f(y + 1) \to 0`, so :math:`f(y) \to 0` for
  every :math:`y`. The limit is :math:`N_1`.
- :math:`0 < a < \infty`, :math:`q = 1`. Then :math:`f(0) = (1 - q_k)^{a_k / q_k} \to 0`
  and the ratios stay bounded. The limit is :math:`N_1`.
- :math:`q = 0`, :math:`a < \infty`. As :math:`-\log(1 - q_k) / q_k \to 1`,
  :math:`f(0) \to e^{-a}`, and :math:`f(y + 1) / f(y) \to a / (y + 1)`. The limit is the
  Poisson with mean :math:`a`.
- :math:`a = 0`, :math:`0 < q < 1`. :math:`f(0) \to 1`: the Poisson with mean 0.
- :math:`a = 0`, :math:`q = 1`. The ratio :math:`f(1) / f(0) = a_k \to 0` and the others
  stay bounded, so :math:`f(y) \to 0` for every :math:`y \ge 1`. Along a part,
  :math:`f(0)` tends to some :math:`1 - w`. The limit is :math:`N_w`.

The chance of a set of counts that ends is a finite sum of masses, and that of one that
does not is 1 less such a sum. So the chance of every row tends to its chance under the
limit, and :math:`\ell` to its value there. Every Poisson is such a limit, and so is
every :math:`N_w` (for :math:`0 < w < 1` take :math:`a_k = \log(1 - w) / \log(1 - q_k)`
with :math:`q_k \to 1`). Lemma 1 applies, with the Poissons and the :math:`N_w` as edge
laws.

(b) A row that starts late is impossible under the Poisson with mean 0, which is
:math:`N_0`; one that ends is under :math:`N_1`; and one that does both is under every
:math:`N_w`. The best of the Poissons exists by Theorem 1, and the best :math:`N_w`, where
one has a chance, has :math:`w` strictly between 0 and 1.

(a) If no row starts late, every row is certain under the Poisson with mean 0, so
:math:`\ell` comes as near to 0 as one likes. If no row ends, the same holds with
:math:`N_1`. But every member gives every count a chance above 0, so :math:`\ell < 0`.
:math:`\blacksquare`

For counts seen exactly the condition is one line. Let :math:`\bar y` be their mean and
:math:`s^2 = \sum n_i (y_i - \bar y)^2 / N` their variance, divided by :math:`N = \sum
n_i`.

**Theorem 4.** *Let every count be seen exactly. There is a best NegativeBinomial if and
only if* :math:`s^2 > \bar y`.

*Proof.* If every count is 0, :math:`s^2 = \bar y = 0`, and Theorem 3 (a) says that there
is none. Else :math:`\bar y > 0`. As a count above 0 starts late and ends, only the
Poisson has to be reached.

*If.* At a given mean :math:`m` the log mass is

.. math::

    \log f(y) = \sum_{j < y} \log(1 + j \theta) - \log y! + y \log m
    - \left( y + \frac{1}{\theta} \right) \log(1 + m \theta) ,

which is smooth in :math:`\theta` down to :math:`\theta = 0`, the Poisson. Its slope there
is :math:`y (y - 1) / 2 - y m + m^2 / 2 = [(y - m)^2 - y] / 2`. At :math:`m = \bar y`, the
best Poisson, the slopes add up to :math:`N (s^2 - \bar y) / 2 > 0`. So some
NegativeBinomial is more likely than the best Poisson.

*Only if.* The slope of :math:`\ell` in :math:`\log m` is :math:`\sum_i n_i (y_i - m) /
(1 + m \theta)`, so at every :math:`r` the best mean is :math:`\bar y`. Let :math:`P(r)`
be the log-likelihood there. Its slope is

.. math::

    P'(r) = \sum_i n_i \sum_{j < y_i} \frac{1}{r + j}
    - N \log \left( 1 + \frac{\bar y}{r} \right)
    = \int_0^\infty e^{-r u} \varphi(u) \, du ,

.. math::

    \varphi(u) = \sum_i n_i \frac{1 - e^{-y_i u}}{1 - e^{-u}}
    - N \, \frac{1 - e^{-\bar y u}}{u} ,

because :math:`1 / (r + j) = \int_0^\infty e^{-(r + j) u} du` and :math:`\log(1 + \bar y /
r) = \int_0^\infty e^{-r u} (1 - e^{-\bar y u}) / u \; du`. It is enough to show that
:math:`\varphi > 0` where :math:`s^2 \le \bar y`: then :math:`P` rises strictly with
:math:`r`, all the way to the Poisson, and every member is less likely than that. Then
Theorem 3 says that there is no best answer.

The function :math:`g(y) = (1 - e^{-u y}) / y = \int_0^u e^{-t y} dt` is convex and falls
in :math:`y > 0`. Give the count :math:`y_i` the weight :math:`n_i y_i / (N \bar y)`.
These add up to 1, and with them the mean of :math:`y` is :math:`(s^2 + \bar y^2) / \bar y
\le 1 + \bar y`. By Jensen's inequality

.. math::

    \frac1N \sum_i n_i \left( 1 - e^{-y_i u} \right)
    = \bar y \sum_i \frac{n_i y_i}{N \bar y} \, g(y_i)
    \ge \bar y \, g(1 + \bar y)
    = \frac{\bar y}{1 + \bar y} \left( 1 - e^{-(1 + \bar y) u} \right) .

So :math:`\varphi(u) > 0` follows from

.. math::

    \frac{\bar y}{1 + \bar y} \cdot \frac{1 - e^{-(1 + \bar y) u}}{u}
    > \frac{1 - e^{-u}}{u} \cdot \frac{1 - e^{-\bar y u}}{u} .

The left side is :math:`\int_0^{1 + \bar y} e^{-u z} \, \frac{\bar y}{1 + \bar y} \, dz`.
The right side is :math:`\int_0^{1 + \bar y} e^{-u z} \, T(z) \, dz`, with :math:`T(z)` the
length of the part of :math:`[0, 1]` in which :math:`x` has :math:`0 \le z - x \le \bar
y`. :math:`T` rises from 0 in a line, stays at :math:`\min(1, \bar y)` and falls to 0 in a
line, symmetric about :math:`(1 + \bar y) / 2`, and has the integral :math:`\bar y`, that of
the constant. So :math:`D(z) = \bar y / (1 + \bar y) - T(z)` is above 0 near both ends
and, as :math:`\bar y / (1 + \bar y) < \min(1, \bar y)`, below 0 between two points
:math:`z_1 < z_2`. Its integral is 0, and by symmetry so is that of :math:`z D(z)`. Let
:math:`L(z)` be the line that meets :math:`e^{-u z}` at :math:`z_1` and :math:`z_2`. As
:math:`e^{-u z}` is strictly convex it is below :math:`L` between them and above it
outside, just where :math:`D` is above 0. Therefore

.. math::

    \int_0^{1 + \bar y} e^{-u z} D(z) \, dz
    = \int_0^{1 + \bar y} \left[ e^{-u z} - L(z) \right] D(z) \, dz > 0 .
    \quad \blacksquare

With other rows Theorem 3 (b) is the condition. Theorem 2 names data without a best
answer. No shorter condition is proven.

**Theorem 5. One peak at each size.** *Let some row end and some row start late.
At a given* :math:`r`, :math:`\ell` *is concave in* :math:`\log(q / p)`. *It has one
highest point and no other point where its slope is zero.*

*Proof.* A NegativeBinomial is a Poisson count of mean :math:`\lambda G`, with :math:`G` a
Gamma variable of shape :math:`r` and scale 1, and :math:`\lambda = q / p`. Let
:math:`E_1 < E_2 < \dots` be the times of a Poisson process of rate 1. Then :math:`s \le y
\le b` exactly when :math:`E_s \le \lambda G < E_{b + 1}`, that is

.. math::

    \log E_s - \log G \le \log \lambda < \log E_{b + 1} - \log G

(without the left side for :math:`s = 0`, without the right for :math:`b = \infty`). This is
a convex set of :math:`(\log \lambda, \log G, \log E_s, \log E_{b + 1})`. The logs have a
log-concave joint density. For :math:`g = \log G` its log is :math:`r g - e^g` and a
constant. For :math:`x = \log E_s < z = \log E_{b + 1}` it is

.. math::

    s x + z + (b - s) \log \left( e^z - e^x \right) - e^z

and a constant, where :math:`\log(e^z - e^x) = z + \log(1 - e^{x - z})` is concave; one
of the two alone is the log of a Gamma variable again. The integral of a log-concave
function over some of its variables is log-concave in the others (Prékopa, 1973). So the
chance of each row is log-concave in :math:`\log \lambda`, and :math:`\ell` is concave.

As :math:`\log \lambda \to -\infty` a row that starts late has a chance that tends to 0, and
as :math:`\log \lambda \to \infty` one that ends does. So :math:`\ell` has a highest point.
Where the slope is zero a concave function is highest, so all of those points form an
interval on which :math:`\ell` is constant. But :math:`\ell` is analytic, and would be
constant everywhere. So the interval is one point. :math:`\blacksquare`

**Theorem 5a. One peak, for counts seen exactly.** *Let every count be seen exactly, with* :math:`s^2 > \bar y > 0`. *Write*
:math:`M = \lceil \bar y \rceil` *and* :math:`e = \frac1N \sum n_i \max(y_i - M, 0)`. *If* :math:`\bar y \le 1`, *or* :math:`\bar y`
*is a whole number, or* :math:`e \ge \frac12 (\bar y + 1 - M)^2`, *then* :math:`\ell` *has exactly one point at which its slope is
zero, the best answer.* (:math:`e \ge \frac12` is always enough.)

*Proof.* Write :math:`m = \bar y`. Where the slope is zero the mean is :math:`m`, and :math:`P'(r) = 0` with the :math:`P` of Theorem
4. There is such a point by Theorem 4. It is to be shown that :math:`P'` has at most one zero.

Let :math:`\phi(u) = \frac1N \sum n_i e^{-y_i u}`, and :math:`T(u) = 1 - (1 - e^{-u}) (1 - e^{-m u}) / u`. The formula of Theorem 4 is

.. math::

    P'(r) = N \int_0^\infty e^{-r u} \, \frac{T(u) - \phi(u)}{1 - e^{-u}} \, du .

:math:`\phi(u)` is the integral of :math:`e^{-u t}` over the mass that the counts put at each :math:`t`, and :math:`T(u)` that over a mass 1
at 0, less the length on [0, 1], plus the length on :math:`[m, m + 1]`. Both have the total 1 and the first moment :math:`m`. So their
difference, integrated twice from 0, is a continuous function :math:`K` that is 0 beyond some point, and :math:`\phi(u) - T(u) = u^2
\int_0^\infty e^{-u t} K(t) \, dt`. With E the mean and P the share over the counts,

.. math::

    K(t) = \mathrm{E} \max(t - y, 0) - t + B(t) - A(t) ,

where :math:`B(t) = t^2 / 2` up to 1 and :math:`t - \frac12` beyond, and :math:`A(t)` is 0 up to :math:`m`, :math:`(t - m)^2 / 2` on
:math:`[m, m + 1]` and :math:`t - m - \frac12` beyond.

*Sign changes.* If a function :math:`g` changes sign :math:`k` times on :math:`(0, \infty)`, then :math:`G(r) = \int_0^\infty e^{-r u} g(u) \,
du` has at most :math:`k` zeros in :math:`r > 0`, counted with their order. For :math:`k = 0` this is clear, if :math:`g` is not 0
throughout. For :math:`k \ge 1` let :math:`u_0` be a change. The derivative of :math:`e^{r u_0} G(r)` is :math:`-e^{r u_0} \int e^{-r u} (u -
u_0) g(u) \, du`, whose function changes sign :math:`k - 1` times. So it has at most :math:`k - 1` zeros, and by Rolle's theorem :math:`G`
at most one more. Used twice, from :math:`K` to :math:`T - \phi` and from that to :math:`P'`, this says that :math:`P'` has at most as many
zeros as :math:`K` has sign changes. So it is enough that :math:`K` changes sign once at most.

*The pieces of* :math:`K`. Let :math:`\pi = \mathrm{P}(y > 0) > 0`. On :math:`0 \le t \le \min(1, m)`, :math:`K = t (t / 2 - \pi)`: it is below 0 at
first, and once above 0 it stays so. On :math:`[m, m + 1]`, from 1 on, as :math:`\mathrm{E} \max(t - y, 0) = t - m + \mathrm{E} \max(y - t,
0)`,

.. math::

    K(t) = \mathrm{E} \max(y - t, 0) - \tfrac12 (m + 1 - t)^2 .

Between two whole numbers the first term is linear, so there :math:`K` is concave. Beyond :math:`m + 1`, :math:`K = \mathrm{E} \max(y - t, 0)
\ge 0`. At :math:`m + 1` from below the slope of :math:`K` is :math:`-\mathrm{P}(y \ge m + 1) \le 0`, and :math:`K \ge 0`. So on :math:`[M, m +
1]`, where there is no whole number inside, :math:`K` is concave, and at the right end it does not rise and is not below 0. Therefore: if
:math:`K(M) \ge 0` it is not below 0 there, and if :math:`K(M) < 0` it changes sign once, from below to above.

*First case,* :math:`m \ge 1`. On :math:`[1, m]`, :math:`K = \mathrm{E} \max(t - y, 0) - \frac12` does not fall. So on :math:`[0, m]`, :math:`K` is
below 0 at first and once above 0 stays so.

- If :math:`m` is a whole number, :math:`M = m`. If :math:`K(m) < 0`, :math:`K` was never above 0 before, and changes sign once after. If
  :math:`K(m) \ge 0` it is not below 0 after.
- If not, :math:`[m, M]` is one more piece, on which :math:`K` is concave. :math:`K(M) = e - \frac12 (m + 1 - M)^2`, which is at least 0 by
  hypothesis. So :math:`K` is not below 0 from :math:`M` on. If :math:`K(m) \ge 0`, it is not below 0 on :math:`[m, M]` either. If
  :math:`K(m) < 0`, it was never above 0 before, and on :math:`[m, M]` it changes sign once at most.

*Second case,* :math:`m < 1`. Then :math:`M = 1`. On :math:`[m, 1]`, :math:`K = t (m - \pi) - m^2 / 2`, which does not fall, as :math:`m \ge \pi`
for whole numbers. So on [0, 1], :math:`K` is below 0 at first and once above 0 stays so. If :math:`K(1) < 0` it was never above 0 before, and
changes sign once after. If :math:`K(1) \ge 0` it is not below 0 after. :math:`\blacksquare`

**How many peaks, over both.** For counts seen exactly with :math:`s^2 > \bar y`: one, by Theorem 5a, on the data that it covers. It leaves out
samples in which nearly every count is at most :math:`M` and the excess above is slight. That there is one peak for them too is Anscombe's
conjecture of 1950, for which proofs were published by Simonsen (1976, 1980), by Levin and Reeds (1977) and by Aragón, Eberly and Eberly
(1992). They are cited, and have not been checked for this page. With censored rows: not proven. No bound on the number of peaks is known here,
and no data with two.

**Convergence.** Where Theorem 3 gives a best answer, a climb from a member more likely
than the edge laws gathers only at points whose slope is zero (Lemma 2). For counts seen
exactly it then converges to the best answer where Theorem 5a holds, and on the rest if the cited theorem is granted. With
censored rows that it does so is not proven.

The NegativeBinomial in windows
-------------------------------

Now each unit could be seen only if its :math:`y` was in a window :math:`[e_i, d_i]`, with
:math:`0 \le e_i \le d_i \le \infty`: a unit that entered late has :math:`e_i \ge 1`, one that is
known only because it failed in time has :math:`d_i < \infty`. A row says that :math:`y` is in
:math:`A_i = [s_i, b_i]`, with :math:`e_i \le s_i \le b_i \le d_i`, and adds :math:`n_i \log P(y \in
A_i \mid e_i \le y \le d_i)`. A row that is all of its window says nothing and is left out; some row is left. A row
*ends* here if :math:`b_i < \infty`, and its window ends if :math:`d_i < \infty`.

With :math:`a = r q`, and the masses measured from that of the entry,

.. math::

    w_e(y) = \frac{f(y)}{f(e)} = \prod_{j = e}^{y - 1} \frac{a + q j}{j + 1} , \qquad
    P(y \in A \mid \text{window}) = \frac{\sum_{y = s}^{b} w_e(y)}{\sum_{y = e}^{d} w_e(y)} .

The masses make sense at the edges too: at :math:`q = 0` they are a Poisson's with the mean
:math:`a`; at :math:`a = 0` and :math:`e \ge 1` they are :math:`q^{y - e} e / y`, the *log-series* law;
at :math:`q = 1` their sum is finite only if the window ends.

**Theorem 16. No best answer.** *If every row has* :math:`s_i = e_i`, *or every row* :math:`b_i =
d_i`, *there is no best NegativeBinomial.*

*Proof.* Let :math:`a` and :math:`q` tend to 0. Every ratio :math:`(a + q j) / (j + 1)` does, and the sums
converge geometrically, so all of the mass of a window goes to :math:`e_i`. In the first case
:math:`\ell \to 0`. Let :math:`a \to \infty`. Every ratio does, so the chance of any number below
:math:`d_i` goes to 0. In the second case :math:`\ell \to 0`. But a member gives every number of the
window a chance above 0, and each row leaves one out, so :math:`\ell < 0`. :math:`\blacksquare`

**Theorem 17. Existence.** *In all other cases there is a best NegativeBinomial if and only if some
member is at least as likely, in the same windows, as every one of these edge laws:*

*(a)* *the Poissons with a mean above 0;*

*(b)* *if no row with* :math:`e_i = 0` *has* :math:`s_i \ge 1`: *the laws with* :math:`a = 0` *and* :math:`0 < q <
1`, *which are the log-series law in a window with* :math:`e_i \ge 1` *and gather at 0 in one with*
:math:`e_i = 0`;

*(c)* *if every row that ends has a window that ends: the laws with* :math:`q = 1` *and* :math:`0 < a <
\infty`, *under which a row that does not end is certain;*

*(d)* *if every row that ends has a window that ends, or has* :math:`e_i = s_i = 0`, *and no row with*
:math:`e_i = 0 < s_i` *ends: the laws under which a unit seen from the start in a window without an end fails at its first
trial with the chance* :math:`1 - w`, *or never; one seen from the start in a window that ends fails at the
first; and one that entered at* :math:`e_i \ge 1` *has masses in proportion to* :math:`1 / y` *in a window
that ends, and never fails in one that does not.*

*Proof.* Take a sequence of members, and a part along which :math:`a \to a^*` in :math:`[0, \infty]` and
:math:`q \to q^*` in :math:`[0, 1]`.

- :math:`a^* = \infty`: all mass goes to :math:`d_i`, or past every number. A row with :math:`b_i < d_i` has a
  chance that goes to 0, and there is one. So :math:`\ell \to -\infty`.
- :math:`a^* = 0` and :math:`q^* = 0`: all mass goes to :math:`e_i`. A row with :math:`s_i > e_i` has a chance
  that goes to 0, and there is one.
- :math:`q^* = 0`, :math:`0 < a^* < \infty`: the sums converge to those of (a).
- :math:`a^* = 0`, :math:`0 < q^* < 1`: the ratios have limits, and from some :math:`j` on are below a number
  less than 1. So the sums converge to those of (b). In a window from 0 the first ratio is :math:`a \to 0` and
  all mass goes to 0: a row with :math:`e_i = 0 < s_i` has a chance that goes to 0.
- :math:`q^* = 1`, :math:`0 < a^* < \infty`: a sum up to a finite number converges. One without an end grows
  without limit, as :math:`w_e(y)` tends to a product that is at least :math:`e / y` for :math:`e \ge 1`, and at
  least :math:`a^* / y` for :math:`e = 0`. So a row that ends, in a window without an end, has a chance that goes
  to 0, and one that does not end a chance that goes to 1. That is (c).
- :math:`a^* = 0`, :math:`q^* = 1`: for :math:`e \ge 1` as in the last case, with masses :math:`e / y`. For :math:`e
  = 0` every :math:`w_0(y)` with :math:`y \ge 1` goes to 0, as it has the factor :math:`a`. So in a window that ends
  all mass goes to 0, and a row with :math:`e_i = 0 < s_i`, which ends there, has a chance that goes to 0. In one without an end :math:`P(y = 0) = (1 - q)^{a / q}`, which along a part tends to some
  :math:`1 - w`, while any :math:`y \ge 1` has a chance that goes to 0. That is (d).

Where one of the conditions in (b), (c) and (d) fails, some row has no chance under any of those laws, and
:math:`\ell \to -\infty`. Every law listed is such a limit. Lemma 1 applies. :math:`\blacksquare`

No single peak at each :math:`r` is claimed, as Theorem 5 was without windows. Its proof does not carry over: the
log of the chance of the window is taken off. How many peaks there can be is not known here, and so not that a
climb reaches the best.

**Theorem 18. Two convex functions.** *Let* :math:`u = \log a` *and* :math:`v = \log q`, *with* :math:`v < 0`, *or*
:math:`v \le 0` *if every window ends. Then* :math:`\ell = C(u, v) - W(u, v)`, *with* :math:`C = \sum n_i \log \sum_{y \in
A_i} w_{e_i}(y)` *and* :math:`W = \sum n_i \log \sum_{y = e_i}^{d_i} w_{e_i}(y)` *both convex in* :math:`(u, v)` *together,
and both rising in* :math:`u` *and in* :math:`v`.

*Proof.* Each :math:`w_e(y)` is a product of factors :math:`(a + q j) / (j + 1)`, so a polynomial in :math:`a` and
:math:`q` with no coefficient below 0. A sum of terms :math:`c \, a^m q^n = c \, e^{m u + n v}` with :math:`c > 0` rises in
both, and its log is convex (the log of a sum of exponentials of linear functions; for infinite sums, as a limit).
:math:`\blacksquare`

**Theorem 19. The ceiling over a box.** *On the box* :math:`u_0 \le u \le u_1`, :math:`v_0 \le v \le v_1`:

*(a)* :math:`\ell \le \max_k [C(\kappa_k) - \Lambda(\kappa_k)]` *over its four corners* :math:`\kappa_k`, *for any plane*
:math:`\Lambda` *that is nowhere above* :math:`W`, *such as a tangent plane of it;*

*(b)* :math:`\ell \le C(u_1, v_1) - W(u_0, v_0)`, *and the same holds for the sum over some of the rows alone;*

*(c)* *the chance of* :math:`y \le b` *in a window is highest at* :math:`(u_0, v_0)`, *so* :math:`\ell` *is at most the sum over the
rows that end of* :math:`n_i \log P(y \le b_i)` *there.*

*The same holds for a box on an edge* (:math:`u_0 = -\infty` *or* :math:`v_0 = -\infty`), *with the plane in (a) level across
that side and tangent to* :math:`W` *on the edge itself, and with the corners on the far side.*

*Proof.* (a) :math:`\ell = C - W \le C - \Lambda`, a convex function, which is highest at a corner of a box. (b) Both rise;
and every row adds at most 0, so rows can be left out. (c) The ratio :math:`w(y + 1) / w(y) = (a + q y) / (y + 1)` rises with
:math:`a` and :math:`q` at every :math:`y`. So with a larger one the mass function in the window is the old one times a function
that rises with :math:`y`, and the chance of the lower part falls. On an edge :math:`W` is at least its value at the edge,
as it rises, so at least its tangent there; and :math:`C`, which rises, is at most its value at the far side, which is convex in
the other variable. :math:`\blacksquare`

The slopes of :math:`W` are not computed. For a convex function :math:`h` of one variable :math:`[h(x) - h(x - \eta)] / \eta \le
h'(x) \le [h(x + \eta) - h(x)] / \eta`. For each corner the code takes, in each variable, the one of these two slopes that makes
the plane lower there.

*Near* :math:`a = 0`, :math:`q = 1` *together*, where (d) of Theorem 17 lives, let :math:`w = P(y \ge 1)` for the units seen from the
start in a window without an end. Those of them that may have failed at the first trial have a chance of at most :math:`1 - w +
\delta`, with :math:`\delta` the sum of :math:`w_0(y)` from 1 to the largest :math:`b_i` of them, at the far corner; those running
after it at most :math:`w`. The best :math:`w` has the closed form given below for :math:`r` near 0. To this is added the ceiling (a), (b) or
(c) of the other rows that end, by themselves.

**Theorem 20. The cover.** *Leave out the data of Theorem 16. Let finitely many boxes cover* :math:`-\infty \le u \le \infty`,
:math:`-\infty \le v \le 0`, *and let a member have the log-likelihood* :math:`\ell_0`. *If one of the ceilings above is at most*
:math:`\ell_0` *on each box that touches an edge, and at most* :math:`\ell_0 + \delta` *on each of the others, there is a best answer, and none
is above* :math:`\ell_0 + \delta`.

*Proof.* Every member is in a box, which is the second part. An edge law is a limit of members that come to lie in the boxes that touch an edge, as
:math:`(u, v)` tends to one. So its log-likelihood is at most :math:`\ell_0`, and the member is at least as likely as every edge law. Theorem 17
gives the first part. :math:`\blacksquare`

**The fit in hand.** The code halves each box until its ceiling is low enough, with the fit's log-likelihood for :math:`\ell_0` and :math:`\delta = 9
\cdot 10^{-7}`. If this ends, the fit is within :math:`10^{-6}` of the best. If it does not within 20,000 boxes the answer is "not known".

This is a cover by computed ceilings: what is enclosed is :math:`C` and :math:`W` at points, as in *Rounding* above, and the tail of
the sums comes from the library's incomplete beta function, whose error is measured and not proven. For units that entered after many trials the terms of the logs are large and cancel, and
their size is counted. Two things more are: the log of a ratio near 1 is near 0, but its error is that of a number of size 1; and a running sum of up to 3,000 logs is
rounded at every step, by up to half a unit in the last place of what it has reached. The value 0 of :math:`a` or :math:`q` stands at :math:`e^{-200}`, where :math:`W` is higher than on
the edge by far less than the allowance. The best law on each edge, which
the warning of a fit without a best answer names, is found by a search. It is a floor and no ceiling, and "there is a best answer" is
never said on its strength.

The BetaGeometric
-----------------

The parameters are :math:`a, b > 0`. Write :math:`\pi = a / (a + b)` and :math:`\theta = 1 /
(a + b)`. A unit that has passed the trials :math:`0, \dots, j - 1` passes trial
:math:`j`, or fails on it, with the chances

.. math::

    \rho_j = \frac{1 - \pi + j \theta}{1 + j \theta} , \qquad
    1 - \rho_j = \frac{\pi}{1 + j \theta} .

Here a row may have a late entry: its unit is known to have passed the trials before
:math:`t_i`, and only what came after is counted. It passed those from :math:`t_i` to
:math:`s_i - 1` and, if the row ends, failed on one from :math:`s_i` to :math:`b_i`. Its
chance is

.. math::

    \prod_{t \le j < s} \rho_j \quad \text{or} \quad
    \prod_{t \le j < s} \rho_j \Big( 1 - \prod_{s \le j \le b} \rho_j \Big) .

**Theorem 6. Existence.**

*(a) Without late entry there is no best answer if no row ends, or if no row starts late.*

*(b) Let some row end, and let some unit seen from the start* (:math:`t = 0`) *be known to have
passed its first trial. Then there is a best answer if and only if some BetaGeometric is at
least as likely as the best Geometric and, where no row that ends has* :math:`s \ge 1`, *as
the best* :math:`N_w`.

*Proof.* (b) Members are the points with :math:`0 < \pi < 1` and :math:`0 < \theta < \infty`.
Add the edges :math:`\pi = 0`, :math:`\pi = 1`, :math:`\theta = 0` and :math:`\theta =
\infty`, where :math:`\rho_j = 1` for :math:`j \ge 1`. The larger set is closed and
bounded (measure :math:`\theta` by :math:`\theta / (1 + \theta)`), and every :math:`\rho_j`
is continuous on it: :math:`\rho_0 = 1 - \pi` throughout, and for :math:`j \ge 1`
:math:`1 - \rho_j = \pi / (1 + j \theta)`. So the chance of each row is continuous, and
:math:`\ell` tends to its value on the edge, :math:`-\infty` included. By Lemma 1 the edges
have to be reached, and:

- at :math:`\pi = 0` no unit ever fails, and a row that ends is impossible;
- at :math:`\pi = 1` no unit seen from the start passes its first trial, and one did;
- at :math:`\theta = 0` the law is the Geometric with :math:`p = \pi`, and there is a best one, with late entry too: a trial
  is passed with the same chance :math:`1 - p` whatever came before, so a row is one of Theorem 1 with its counts taken from
  its entry, and case (c) holds;
- at :math:`\theta = \infty` it is :math:`N_w` with :math:`w = 1 - \pi`, under which a
  failure after the first trial is impossible.

(a) If no row ends, :math:`\ell \to 0` as :math:`\pi \to 0`; if no
row starts late, :math:`\ell \to 0` as :math:`\pi \to 1`. Every member has :math:`\ell < 0`.
:math:`\blacksquare`

**Theorem 7.** *Let every count be seen exactly from the start, not all of them 0. If*
:math:`s^2 > \bar y (\bar y + 1)`, *there is a best BetaGeometric.* (With the mean
:math:`\bar k = \bar y + 1` of the counts themselves: a variance above :math:`\bar k (\bar k
- 1)`, that of the fitted Geometric.)

*Proof.* A count :math:`y \ge 1` starts late and ends, so only the Geometric has to be
reached. At a given :math:`\pi`, :math:`\log f(y) = \log \pi - \log(1 + y \theta) + \sum_{j <
y} [\log(1 - \pi + j \theta) - \log(1 + j \theta)]`. Its slope in :math:`\theta` at 0 is
:math:`-y + \frac{\pi}{1 - \pi} \cdot \frac{y (y - 1)}{2}`. The best Geometric has
:math:`(1 - \pi) / \pi = \bar y`. The slopes then add up to :math:`N [ (\overline{y^2} -
\bar y) / (2 \bar y) - \bar y ]`, which is above 0 exactly if :math:`\overline{y^2} > 2 \bar
y^2 + \bar y`, that is :math:`s^2 > \bar y^2 + \bar y`. So some member is more likely than
the best Geometric. :math:`\blacksquare`

This is enough and is not shown to be needed. Counts seen exactly with :math:`s^2 \le \bar
y (\bar y + 1)` are left open by it, and are settled by Theorem 6. Theorem 2 names data
without a best answer.

**Theorem 8. One peak at each** :math:`\theta`. *Under the hypotheses of Theorem 6 (b),*
:math:`\ell` *at a given* :math:`\theta` *is strictly concave in* :math:`\pi`, *and has one
highest point.*

*Proof.* :math:`\log \rho_j` is the log of a linear function of :math:`\pi` and a constant,
so concave. The product :math:`R = \prod_{s \le j \le b} \rho_j` is one of positive, falling,
linear functions of :math:`\pi`. Its second derivative is a sum of products of two slopes,
both below 0, and factors above 0, so :math:`R` is convex, :math:`1 - R` concave, and so is
its log. The unit seen from the start that passed its first trial adds :math:`\log(1 -
\pi)`, which is strictly concave. :math:`\ell \to -\infty` as :math:`\pi \to 0`, as some row
ends, and as :math:`\pi \to 1`. :math:`\blacksquare`

**How many peaks, over both:** not proven. No bound is known here, and no data with two.
**Convergence:** a climb from a member more likely than the edge laws gathers only at points
whose slope is zero (Lemma 2). That it reaches the best is not proven.

The Hypoexponential
-------------------

The life is a sum of :math:`k` independent Exponential stages with the rates
:math:`\lambda_1, \dots, \lambda_k > 0`. Ages are above 0. A row is a failure at a known age
:math:`x`, which adds its log density, a unit running at an age, or a failure in a range of
ages :math:`(l, r]`. The rows that say nothing are left out.

**Theorem 9. Existence.** *Let some unit have failed, and some row not allow a failure right
after age 0. Then there is a best law with* :math:`k \ge 2` *stages if and only if some such
law is at least as likely as every law with* :math:`k - 1` *stages.*

*Proof.* Take a sequence of rates, and a part along which each rate, in rising order, tends to
a limit in :math:`[0, \infty]`.

- *The smallest tends to 0.* The life is at least that stage, so the chance of a failure by any
  age tends to 0. The density is the mean of the density of that stage at the age less the
  other stages, which is at most its rate. A unit that failed adds a term that goes to
  :math:`-\infty`, and no term is unbounded above.
- *All tend to* :math:`\infty`. With :math:`\lambda` the smallest rate and :math:`R` the sum of
  the other stages, the density at :math:`x` is at most :math:`\lambda e^{-\lambda x / 2} +
  \lambda P(R > x / 2)`, and :math:`P(R > x / 2) \le k e^{-\lambda x / (2 k)}`. So it tends
  to 0 at every :math:`x > 0`, and so does the chance of outliving :math:`x`. The row that
  does not allow a failure right after age 0 adds a term that goes to :math:`-\infty`.
- *Some tend to* :math:`\infty`, *the others to finite rates above 0.* The former stages tend
  to 0, and the life in distribution to that with the latter alone. Its density is bounded, and
  continuous at ages above 0, so the density at :math:`x` tends to it too. The limit is a law
  with fewer stages.

By Lemma 1 the edges to reach are the laws with 1 to :math:`k - 1` stages, and those with fewer
than :math:`k - 1` are limits of those with :math:`k - 1`. :math:`\blacksquare`

**Theorem 10.** *With two stages, failures at known ages and units still running, at least one of
them a failure, there is always a best law.*

*Proof.* The laws with one stage are the Exponentials, and the best has a rate :math:`\lambda`.
Take the rates :math:`\lambda` and :math:`\lambda / \varepsilon`. For :math:`x > 0`

.. math::

    f(x) = \lambda e^{-\lambda x} \, \frac{1 - e^{-\lambda x (1 / \varepsilon - 1)}}
    {1 - \varepsilon} , \qquad
    S(x) = e^{-\lambda x} \, \frac{1 - \varepsilon e^{-\lambda x (1 / \varepsilon - 1)}}
    {1 - \varepsilon} .

As :math:`\varepsilon \to 0` both are the Exponential's times :math:`1 + \varepsilon +
o(\varepsilon)`. So :math:`\ell` is above the best Exponential's for a small
:math:`\varepsilon`, and Theorem 9 applies. (A failure at a known age is a row that does not allow
one right after 0.) :math:`\blacksquare`

For two stages write the rates as :math:`\mu (1 \pm c)` with :math:`\mu > 0` and :math:`0 \le c <
1`. With :math:`z = \mu x`

.. math::

    f(x) = \mu (1 - c^2) \, e^{-z} \, \frac{\sinh(c z)}{c} , \qquad
    S(x) = e^{-z} \left( \cosh(c z) + \frac{\sinh(c z)}{c} \right) .

**Theorem 11. One peak at each** :math:`c`. *Under the hypotheses of Theorem 9* :math:`\ell`
*is concave in* :math:`\log \mu` *at a given* :math:`c`, *and has one highest point.*

*Proof.* The life is :math:`X / \mu`, where the log of the density of :math:`v = \log X` is
:math:`v - e^v + \log \sinh(c e^v)` and a constant (at :math:`c = 0`, :math:`2 v - e^v`). With
:math:`w = c e^v` its second derivative is :math:`w \coth w - w^2 / \sinh^2 w - w / c`. As
:math:`c \le 1` that is at most

.. math::

    w \coth w - w - \frac{w^2}{\sinh^2 w}
    = \frac{2 w}{e^{2 w} - 1} \left( 1 - \frac{2 w}{1 - e^{-2 w}} \right) \le 0 ,

as :math:`1 - e^{-2 w} \le 2 w`. So the density of :math:`v` is log-concave. A failure at a known
age adds the log of it at :math:`\log x + \log \mu`. A range adds the log of its integral over an
interval that moves with :math:`\log \mu`, concave by Prékopa's theorem; a unit still running is a range without an upper
end. The first two cases of
the proof of Theorem 9 give :math:`\ell \to -\infty` both ways, and the end is that of Theorem 5.
:math:`\blacksquare`

**Theorem 12. More than one peak.** *Let the failures be at known ages, with the mean*
:math:`\bar x` *and the variance* :math:`s^2`, *divided by* :math:`N`. *Two equal stages with the
rate* :math:`2 / \bar x` *are a point of zero slope for any data. They are a peak if* :math:`s^2 /
\bar x^2 < 1/2`, *and none if it is above. There are data with two peaks or more: seven failures
at 1 and eleven at 11.*

*Proof.* :math:`\ell` is even in :math:`c`, so at :math:`c = 0` its slope in :math:`c` and the mixed
second derivative are 0. At :math:`c = 0` the slope in :math:`\log \mu` is :math:`\sum n_i (2 -
\mu x_i)`, zero at :math:`\mu = 2 / \bar x`, and the second derivative is below 0. From
:math:`\log(1 - c^2) = -c^2 + \dots` and :math:`\log[\sinh(c z) / (c z)] = c^2 z^2 / 6 + \dots` the
second derivative in :math:`c` is :math:`2 \sum n_i (z_i^2 / 6 - 1)`. With :math:`z_i = 2 x_i /
\bar x` it is below 0 exactly if :math:`\overline{x^2} / \bar x^2 < 3 / 2`.

For the seven and the eleven :math:`\bar x = 128 / 18` and :math:`\overline{x^2} = 1338 / 18`, whose
ratio :math:`\overline{x^2} / \bar x^2` is :math:`1.470 < 1.5`. So equal rates are a peak, with
:math:`\ell = 36 \log(2 / \bar x) + 11 \log 11 - 36 = -55.29`. The best Exponential has
:math:`\ell = -18 \log \bar x - 18 = -53.31`. By Theorem 10 there is a best law with two stages
that is above it: another peak. :math:`\blacksquare`

The most peaks that two stages can have is not known here. So a climb can stop at a peak that is
not the highest: started at equal rates it moves in :math:`\mu` alone, and never leaves :math:`c = 0`. Of three stages or more only
Theorem 9 is proven.

``Discretize``
--------------

``Discretize(F)`` is the law of :math:`K = \lceil T \rceil`, the whole number that a continuous life
:math:`T > 0` with the distribution function :math:`F` is rounded up to.

**Theorem 13.** *For every parameter value the log-likelihood of* ``Discretize(F)`` *is that of*
:math:`F` *itself, with a count seen exactly as* :math:`k` *read as a failure in the range* :math:`(k -
1, k]`, *and every other row as it stands. So whatever is proven of* :math:`F` *on ranges, on when
there is a best answer, how many peaks there are, where a climb goes and how good a fit in hand is,
holds for* ``Discretize(F)``.

*Proof.* :math:`K = k` exactly when :math:`k - 1 < T \le k`. :math:`K > k` exactly when :math:`T > k`.
:math:`K \le k` exactly when :math:`T \le k`. So each row is the same event. :math:`\blacksquare`

For a Weibull, a LogNormal and a LogLogistic these are Theorems 1 to 6 of the first page, in which no
row is then an exact failure. ``Discretize`` of an Exponential is the Geometric with :math:`p = 1 -
e^{-\lambda} < 1`: Theorem 1 holds, but in its case (a) there is no best answer, as :math:`p = 1` is no
member. For a Rayleigh:

**Theorem 14.** ``Discretize(Rayleigh)`` *has a best answer if and only if some row ends and some starts
late. It is the only one, and the only point of zero slope.*

*Proof.* With :math:`t = 1 / (2 \sigma^2)` a range :math:`(l, r]` has the chance :math:`e^{-l^2 t} -
e^{-r^2 t}`, whose log is :math:`-l^2 t + \log(1 - e^{-(r^2 - l^2) t})`: linear if :math:`r = \infty`,
and strictly concave if not. If some row ends and some has :math:`l > 0`, :math:`\ell \to -\infty` as
:math:`t \to 0` and as :math:`t \to \infty`, and is strictly concave. If no row ends :math:`\ell \to 0`
as :math:`t \to 0`, and if every :math:`l = 0` as :math:`t \to \infty`, and no member reaches 0.
:math:`\blacksquare`

The fit in hand, where the likelihood is not concave
----------------------------------------------------

For the NegativeBinomial, the BetaGeometric and two stages of a Hypoexponential one parameter, called
:math:`s` here, is settled by concavity at each value of the other, :math:`x`. The ceiling over both
rests on this.

**Theorem 15. The chord.** *Let* :math:`P(x) = \max_s L(x, s)` *for* :math:`x_0 \le x \le x_1`, *with*
:math:`L` *twice differentiable in* :math:`x`, *and let* :math:`K \ge 0` *be such that*
:math:`\partial^2 L / \partial x^2 \ge -K` *for every* :math:`x` *in the range and every* :math:`s`
*that is best at some* :math:`x` *in it. With* :math:`w = x_1 - x_0` *and* :math:`\lambda = (x - x_0) /
w`

.. math::

    P(x) \le (1 - \lambda) P(x_0) + \lambda P(x_1) + \tfrac12 K w^2 \lambda (1 - \lambda) .

*So on the range* :math:`P` *is at most* :math:`\max(P(x_0), P(x_1))` *if* :math:`d = |P(x_1) - P(x_0)|
\ge \tfrac12 K w^2`, *and else at most* :math:`\tfrac12 (P(x_0) + P(x_1)) + d^2 / (2 K w^2) + \tfrac18
K w^2`.

*Proof.* Let :math:`s^*` be best at :math:`x`. The function :math:`L(v, s^*) + \frac12 K v^2` of
:math:`v` is convex, so at :math:`x` it is at most its chord:

.. math::

    P(x) = L(x, s^*) \le (1 - \lambda) L(x_0, s^*) + \lambda L(x_1, s^*)
    + \tfrac12 K \left[ (1 - \lambda) x_0^2 + \lambda x_1^2 - x^2 \right] .

The bracket is :math:`w^2 \lambda (1 - \lambda)`, and :math:`L(x_j, s^*) \le P(x_j)`. The rest is the
highest point of a parabola on :math:`0 \le \lambda \le 1`. :math:`\blacksquare`

**Lemma 4. P from above.** *Where* :math:`L(x, \cdot)` *is concave, with the slope* :math:`g` *at*
:math:`s_0` *and one of the other sign, or zero, at* :math:`s_1`, :math:`P(x) \le L(x, s_0) + |g| \, |s_1
- s_0|`.

*Proof.* The best :math:`s` is between the two, and there :math:`L` is below its tangent at
:math:`s_0`. :math:`\blacksquare`

**Lemma 5. Sums.** *The log of a sum, or an integral, of positive functions* :math:`f_j(x)` *has a second
derivative of at least the mean of those of* :math:`\log f_j`, *weighted by* :math:`f_j`.

*Proof.* It is that mean and the variance of the first derivatives under the same weights.
:math:`\blacksquare`

The code halves ranges of :math:`x` until the ceiling of each is at most the fit's log-likelihood plus
:math:`9 \cdot 10^{-7}`, or says that the fit is not proven. The next three theorems say that this covers everything, and
give the constants :math:`K`.

**Theorem 15a. The NegativeBinomial.** *Under the hypotheses of Theorem 3 (b), let a member have a log-likelihood*
:math:`\ell_0` *above that of the best Poisson, and let the bound of (iii) below be under* :math:`\ell_0` *at some* :math:`r_* \le
1`. *Let the ceiling of Theorem 15 be at most* :math:`\ell_0 + \delta` *on each of a chain of ranges that covers* :math:`0 \le \theta \le
1`, *with* :math:`x = \theta` *and the* :math:`K` *of (i), and on each of one that covers* :math:`r_* \le r \le 1`, *with* :math:`x = r` *and
the* :math:`K` *of (ii). Then there is a best answer, and none is above* :math:`\ell_0 + \delta`.

*Proof.* The three parts cover every :math:`r > 0`, and at each :math:`r` Theorem 5 covers every :math:`p`. By (iii) the
member is above every :math:`N_w` too, so Theorem 3 says that there is a best answer. It remains to show the three bounds. Here :math:`N =
\sum n_i`.

(i) *From the Poisson to* :math:`r = 1`: :math:`x = \theta` *in* [0, 1], :math:`s = \log m`. In the formula for
:math:`\log f` above :math:`\frac1\theta \log(1 + m \theta) = \int_0^m du / (1 + u \theta)`. So

.. math::

    \frac{\partial^2 \log f}{\partial \theta^2} = - \sum_{j < y} \left( \frac{j}{1 + j \theta} \right)^2 +
    y \left( \frac{m}{1 + m \theta} \right)^2 - \int_0^m \frac{2 u^2 \, du}{(1 + u \theta)^3} .

On a range :math:`[\theta_0, \theta_1]`, with the best :math:`m` between :math:`m_0` and :math:`m_1`, Lemma 5
allows a :math:`K` that is the sum over the rows of :math:`n_i` times

.. math::

    \sum_{j < b} \left( \frac{j}{1 + j \theta_0} \right)^2 - s \left( \frac{m_0}{1 + m_0 \theta_1}
    \right)^2 + \int_0^{m_1} \frac{2 u^2 \, du}{(1 + u \theta_0)^3} .

For a unit still running :math:`b = \infty`, and the first sum is replaced by its mean over :math:`y \ge s`,
from above. As :math:`r \ge 1` the ratio :math:`(r + y) q / (y + 1)` does not rise with :math:`y`. By the
step on :math:`h` in Lemma 3, :math:`y - s` given :math:`y \ge s` is then no more likely to be above any
number than a new :math:`y` is. So with :math:`j = s + i`, the terms from :math:`s` on add in the mean at most

.. math::

    \mathrm{E} \sum_{i < y} (s + i)^2 = s^2 \mathrm{E} y + s \, \mathrm{E} [y]_2 + \tfrac13 \mathrm{E} [y]_3
    + \tfrac12 \mathrm{E} [y]_2 , \qquad
    \mathrm{E} [y]_2 = m^2 (1 + \theta) , \quad \mathrm{E} [y]_3 = m^3 (1 + \theta) (1 + 2 \theta) ,

with :math:`[y]_2 = y (y - 1)` and :math:`[y]_3 = y (y - 1) (y - 2)`; and also at most :math:`\mathrm{E} y /
\theta_0^2`. These rise with :math:`m` and :math:`\theta`, and are taken at :math:`m_1` and
:math:`\theta_1`.

*The best* :math:`m`. The slope of :math:`\ell` in :math:`\log m` is :math:`\sum n_i ( \mathrm{E}[y \mid A_i]
- m) / (1 + m \theta)`. As :math:`\mathrm{E}[y \mid A_i] \ge s_i`, the best :math:`m` is at least :math:`\sum
n_i s_i / N`. As :math:`\mathrm{E}[y \mid A_i] \le b_i`, and :math:`\le s_i + m` for a unit still running, it is
at most :math:`\sum n_i e_i / \sum_{\text{ends}} n_i`, with :math:`e_i` the last count known of the row. (A short
range has narrower limits: :math:`\mathrm{E}[y \mid A]` rises with :math:`r` at a given :math:`p` and with
:math:`q` at a given :math:`r`, as all the ratios :math:`f(y + 1) / f(y)` do. So at a mean :math:`M` it is, on all
of the range, at most what it is at :math:`r = 1 / \theta_0` and :math:`q / p = M \theta_1`. Where even then the
means are below :math:`M` on average, every best :math:`m` is.)

(ii) *Below* :math:`r = 1`: :math:`x = r`, :math:`s = \log(q / p)`. There :math:`\log f` is :math:`\sum_{j < y} \log(r +
j) + r \log p` and terms without :math:`r`, so its second derivative is :math:`-\sum_{j < y} (r + j)^{-2}`. On
:math:`[r_0, r_1]` take :math:`K` as the sum of :math:`n_i \sum_{j < b_i} (r_0 + j)^{-2}`, with the whole series
for a unit still running.

(iii) *Near* :math:`r = 0`. For :math:`y \ge 1` and :math:`r \le 1`, :math:`f(y) \le r \prod_{i = 1}^{y - 1} \frac{r +
i}{i + 1} \le r`. So a row that starts late and ends has a chance of at most :math:`\min(1, r (b - s + 1))`. Let :math:`w =
P(y \ge 1)`. The other rows that end have a chance of at most :math:`1 - w + r B`, with :math:`B` the largest
:math:`b_i` of them, and those that do not end of at most :math:`w`. With the weights :math:`n_E` and :math:`n_L` of these
two kinds, :math:`n_E \log(1 + r B - w) + n_L \log w` is highest at :math:`w = \min(1, (1 + r B) \, n_L / (n_E +
n_L))`. The sum of all of these logs, at that :math:`w`, does not fall as :math:`r` rises. So where it is below the fit's
log-likelihood at one :math:`r_*`, it is so at every smaller :math:`r`. There is such an :math:`r_*` if some row starts late
and ends, as its log goes to :math:`-\infty`; and if none does, exactly where the member is above every :math:`N_w`.
:math:`\blacksquare`

The code takes the fit's log-likelihood for :math:`\ell_0`, and checks each hypothesis. So where it says ``"verified"`` a best answer
exists, and the fit is within :math:`10^{-6}` of it. The ranges can run out before that: with a single failure among units still running
after many trials the limit :math:`m_1` is far above the best :math:`m`, and :math:`K` with it. Then the fit is not proven.

**Theorem 15b. The BetaGeometric.** *Under the hypotheses of Theorem 6 (b), let a member have a log-likelihood* :math:`\ell_0` *above that of the
best Geometric, and let the bound of (iii) below be under* :math:`\ell_0` *at some* :math:`\varphi_* \le 1`. *Let the ceiling of Theorem 15 be at
most* :math:`\ell_0 + \delta` *on each of a chain of ranges that covers* :math:`0 \le \theta \le 1`, *with* :math:`x = \theta` *and the*
:math:`K` *of (i), and on each of one that covers* :math:`\varphi_* \le \varphi \le 1`, *with* :math:`x = \varphi = 1 / \theta` *and that of (ii).
Then there is a best answer, and none is above* :math:`\ell_0 + \delta`.

*Proof.* The parts cover every :math:`\theta > 0`, and at each Theorem 8 covers every :math:`\pi`. By (iii) the member is above every
:math:`N_w` too, so Theorem 6 says that there is a best answer. In the bounds :math:`s = \pi`.

(i) *From the Geometric to* :math:`\theta = 1`: :math:`x = \theta`. A trial passed bends by :math:`-(j / (1 - \pi + j
\theta))^2 + (j / (1 + j \theta))^2`, and a trial failed by :math:`(j / (1 + j \theta))^2`. 

(ii) *Beyond*, in :math:`x = \varphi = 1 / \theta = a + b`: :math:`\rho_0 = 1 - \pi` does not bend, and for :math:`j \ge 1`, as :math:`\rho_j = ((1 -
\pi) \varphi + j) / (\varphi + j)` and :math:`1 - \rho_j = \pi \varphi / (\varphi + j)`, a trial passed bends by

.. math::

    - \left( \frac{1 - \pi}{(1 - \pi) \varphi + j} \right)^2 + \frac{1}{(\varphi + j)^2} ,

and a failure on it by :math:`-\varphi^{-2} + (\varphi + j)^{-2}`. A failure on trial 0 has the chance :math:`\pi` and
does not bend. The chance of a failure on one of several trials is the
sum of those of each. By Lemma 5 the row bends down by no more than it would with the most trials passed among the
terms below 0 and the fewest trials entered among those above. For the failure itself the term in :math:`\varphi` is
:math:`-\varphi^{-2} + (\varphi + b)^{-2}`, that of the last trial, which is the least of them. Each term is taken at the end
of the range where it is least.

*The best* :math:`\pi`. For a failure on a known trial :math:`i` the slope in :math:`\pi` is :math:`1 / \pi - \sum_{t \le
j < i} (1 - \pi + j \theta)^{-1}`, and for one of several trials a mean of such. So the slope of :math:`\ell` is at
most :math:`F / \pi - \sum_j U_j / (1 - \pi + j \theta)`, with :math:`F` the weight that failed and :math:`U_j` that
known to have passed :math:`j`. This falls with :math:`\pi` and rises with :math:`\theta`, so its root at the largest
:math:`\theta` of a range is above every best :math:`\pi` in it. With the latest trials instead of the earliest, its root
at the smallest :math:`\theta` is below them all.

(iii) *Near* :math:`\varphi = 0`. A failure on a trial from :math:`s \ge 1` to :math:`b` has a chance of at most
:math:`\varphi \sum_{j = s}^{b} 1 / j`, as :math:`1 - \rho_j \le \varphi / j`. Where there is no such row, one that ends has
at most :math:`\pi + \varphi \sum_{j = 1}^{b} 1 / j`, a unit from the start that passed its first trial at most :math:`1
- \pi`, and any other row at most 1. The bound is that of the NegativeBinomial with :math:`w = 1 - \pi`. :math:`\blacksquare`

**Theorem 15c. Two stages.** *Under the hypotheses of Theorem 9 with* :math:`k = 2`, *let a member have a log-likelihood* :math:`\ell_0` *above that
of the best Exponential,* :math:`\ell_1`. *Let* :math:`\varepsilon_* = 1 - e^{-(\ell_0 - \ell_1) / N}` *and* :math:`c_* = (1 - \varepsilon_*) / (1 +
\varepsilon_*)`. *Let the ceiling of Theorem 15, with* :math:`x = c`, :math:`s = \log \mu` *and the* :math:`K` *below, be at most* :math:`\ell_0 +
\delta` *on each of a chain of ranges that covers* :math:`0 \le c \le c_*`. *Then there is a best answer, and none is above* :math:`\ell_0 + \delta`.

*Proof.* Theorem 9 says that there is a best answer, and Theorem 11 covers every :math:`\mu` at each :math:`c`. :math:`\sinh(c z) / (c z)` is the mean of
:math:`e^{c z v}` for :math:`v` even over :math:`(-1, 1)`, and :math:`e^z S = \cosh(c z) + z \cdot \sinh(c z) / (c z)` a sum of
such exponentials with weights above 0. Their logs are convex in :math:`c`. So a unit still running does not bend down.
By Lemma 5 a failure, at a known age or in a range, bends down by no more than :math:`\log(1 - c^2)` does, and :math:`K =
F \cdot 2 (1 + c_1^2) / (1 - c_1^2)^2` serves on :math:`[c_0, c_1]`, with :math:`F` the weight that failed.

*Next to* :math:`c = 1`. With :math:`\lambda` the smaller rate and :math:`\varepsilon` its ratio to the larger, the
density is at most :math:`1 / (1 - \varepsilon)` times that of the Exponential with the rate :math:`\lambda` (Theorem 10),
and so is the chance of every row. So :math:`\ell \le \ell_1 - N \log(1 - \varepsilon)`, which rises with
:math:`\varepsilon` and is :math:`\ell_0` at :math:`\varepsilon_*`. The ratio of the rates is at most :math:`\varepsilon_*` where :math:`c \ge
c_*`. :math:`\blacksquare`

:math:`K` grows without limit as :math:`c_1 \to 1`. Where the fit's own rates are some thousands apart, or some hundreds
with many failures, the ranges run out and the fit is not proven.

**Rounding.** The log-likelihood is computed with sums of numbers above 0 and logs. For each value the code adds up the
sizes of the terms, takes a fixed number of units in the last place of that (32, or 16 for the Hypoexponential) as the
most that rounding can have done, and moves the value that way. *What is assumed, and not proven:* that this number is
enough, and that the functions of the library used for the tail of a NegativeBinomial are right to that. The ceilings
are computed on numbers so moved; the few operations that follow are not enclosed one by one, but the
:math:`10^{-7}` between the level used and :math:`10^{-6}` is left for them.

PromotionTime
-------------

Here :math:`S(x) = e^{-\theta F_0(x)}` with :math:`\theta > 0`: a share :math:`e^{-\theta}` never fails. The ages
are any numbers above 0. Every row is a failure at a known age :math:`x_i > 0` or a unit still running at
:math:`x_i > 0`, watched from the age :math:`e_i < x_i` on; *watched from new* is :math:`e_i = 0`. Write
:math:`d_i = n_i` for a failure and :math:`d_i = 0` for a running unit, :math:`R = \sum d_i > 0`, :math:`X = \max_i x_i`
and :math:`y = \log x`. With :math:`v(x) = \log(\theta f_0(x))`, the log of the hazard,

.. math::

    \ell = \sum_i d_i v(x_i) - \sum_i n_i \int_{e_i}^{x_i} e^{v(u)}\, du .

For four families :math:`v(x) = k + p\, a(x) - q\, g(x) + h(x)`, with the numbers :math:`(k, p, q)` free (there is no
:math:`p` for the Rayleigh):

.. list-table::
   :header-rows: 1

   * - :math:`F_0`
     - :math:`a`
     - :math:`g`
     - :math:`h`
     - :math:`p`, :math:`q`
     - members
   * - Rayleigh
     -
     - :math:`x^2`
     - :math:`\log x`
     - :math:`q = 1 / (2 \sigma^2)`
     - :math:`q > 0`
   * - Gamma
     - :math:`\log x`
     - :math:`x`
     - :math:`-\log x`
     - the shape, the rate
     - :math:`p > 0`, :math:`q > 0`
   * - LogNormal
     - :math:`\log x`
     - :math:`\log^2 x`
     - :math:`-\log x`
     - :math:`\mu / \sigma^2`, :math:`1 / (2 \sigma^2)`
     - :math:`q > 0`
   * - InverseGaussian
     - :math:`-1 / x`
     - :math:`x`
     - :math:`-\tfrac32 \log x`
     - :math:`\lambda / 2`, :math:`\lambda / (2 \mu^2)`
     - :math:`p > 0`, :math:`q > 0`

In each, :math:`k` is :math:`\log \theta` and a function of the other parameters, so it takes every value, and the
members are one to one with the points :math:`(k, p, q)` of the last column: an open convex set :math:`T`.

**Theorem 21. One peak.** *For these four families* :math:`\ell` *is strictly concave on* :math:`T`. *So there is at most
one best answer, no other point has a slope of zero, and where there is one a climb from a member more likely than every
edge law converges to it.*

*Proof.* The first sum is linear in :math:`(k, p, q)`. Along a direction the second derivative of :math:`\ell` is
:math:`-\sum n_i \int_{e_i}^{x_i} (\delta v)^2 e^v du`, with :math:`\delta v = \delta k + \delta p\, a - \delta q\, g`. The
functions 1, :math:`a` and :math:`g` are linearly independent on every interval, so :math:`\delta v` is zero on none unless
the direction is zero, and the second derivative is below 0. A point of zero slope of a strictly concave function is its
only highest point. Slopes of zero, and peaks, are the same in any smooth parameters that are one to one with these. The
climb is Lemma 2. :math:`\blacksquare`

For the next theorem let every unit be watched from new. Put :math:`L(k, p, q)` for the right hand side of :math:`\ell` on
the closed set :math:`q \ge 0` (and :math:`p \ge 0` for the Gamma and the InverseGaussian), with the value
:math:`-\infty` where an integral is infinite, and :math:`-\infty` outside this set. At :math:`q = 0` the law is no
member: the hazard is :math:`e^k x` for the Rayleigh, :math:`e^k x^{p - 1}` for the Gamma and the LogNormal, which is that
of a Weibull with the shape :math:`p`, and :math:`e^k e^{-p / x} x^{-3/2}` for the InverseGaussian.

**Theorem 22. Existence.** *Let every unit be watched from new, and let the failures be at two ages or more (one or more
for the Rayleigh). Then* :math:`L` *has a highest point* :math:`t` *among those with* :math:`q = 0`, *and only one. Let*
:math:`v_0` *be its* :math:`v`, *and*

.. math::

    s = \sum_i n_i \int_0^{x_i} g(u)\, e^{v_0(u)}\, du - \sum_i d_i\, g(x_i) .

*There is a best answer if and only if* :math:`s > 0`. *If* :math:`s \le 0` *every member is less likely than* :math:`t`,
*and members come as near to it as one likes.*

*Proof.*

*(i)* :math:`L` *has a highest point, and so it has on the part with* :math:`q = 0`. :math:`L` is concave. It is upper
semicontinuous: :math:`e^v` is continuous in :math:`(k, p, q)` at each age and never below 0, so by Fatou's lemma an
integral at a limit is at most the lower limit of the integrals. So the set :math:`\{L \ge c\}` is closed and convex.
Take :math:`c` such that it is not empty. If it were not bounded it would hold a ray from one of its points, in a direction
:math:`(\delta k, \delta p, \delta q) \ne 0`. The ray stays where :math:`L` is finite, so :math:`\delta q \ge 0`, and
:math:`\delta p \ge 0` for the InverseGaussian. If :math:`\delta v > 0` at some age below :math:`X`, it is so on an
interval, the integral over it for a unit seen to :math:`X` grows exponentially along the ray, the first sum changes
linearly, and :math:`L \to -\infty`. So :math:`\delta v \le 0` on :math:`(0, X)`, and up to :math:`X` by continuity. The
integrals are not below 0, so :math:`L \ge c` along the ray needs :math:`\sum d_i \delta v(x_i) \ge 0`, and so
:math:`\delta v = 0` at every failure.

- *Rayleigh:* :math:`\delta v = \delta k - \delta q\, x^2` is 0 at a failure. If :math:`\delta q > 0` it is above 0 before
  it, which cannot be. If :math:`\delta q = 0` then :math:`\delta k = 0`.
- *Gamma and LogNormal:* as a function of :math:`y`, :math:`\delta v` is :math:`\delta k + \delta p\, y` less
  :math:`\delta q\, e^y` or :math:`\delta q\, y^2`. If :math:`\delta q > 0` it is strictly concave and 0 at two ages, so above
  0 between them, which cannot be. If :math:`\delta q = 0` it is linear and 0 at two ages, so 0.
- *InverseGaussian:* :math:`\delta v = \delta k - \delta p / x - \delta q\, x`. If :math:`\delta p > 0` it is strictly concave in :math:`x` and 0 at two ages, so
  above 0 between them, which cannot be. If :math:`\delta p = 0` it is linear in :math:`x` and 0 at two ages, so 0.

So the set is bounded, and an upper semicontinuous function has a highest point on a closed and bounded set that is not
empty. Nothing changes with :math:`\delta q = 0` throughout, so the same holds on :math:`q = 0`. There
:math:`L` is strictly concave, as in Theorem 21, so :math:`t` is the only one.

*(ii) Where* :math:`p` *is at* :math:`t`. For the Gamma and the InverseGaussian :math:`L = -\infty` at :math:`p = 0`, as
:math:`x^{-1} e^{-q x}` and :math:`x^{-3/2} e^{-q x}` have no finite integral from 0; for the LogNormal at :math:`q = 0` it is so
where :math:`p \le 0`. So :math:`t` has :math:`p > 0`, it is inside the part with :math:`q = 0`, and the slopes of
:math:`L` there in :math:`k` and :math:`p` are 0.

*(iii) If* :math:`s \le 0`. Let :math:`m` be a member and :math:`\delta` the direction from :math:`t` to it, so
:math:`\delta q > 0`. For :math:`0 \le \epsilon \le \epsilon_0`, small, :math:`|\delta v|\, e^{v_0 + \epsilon \delta v}` is below
one function with a finite integral over :math:`(0, X)`: near 0, :math:`e^{\epsilon \delta v}` is at most a constant times
:math:`x^{-\epsilon |\delta p|}` for the Gamma and the LogNormal, where :math:`v_0` has the power :math:`p - 1 > -1`; for the
Rayleigh it is at most a constant; and for the InverseGaussian the exponent of the product has :math:`-(p + \epsilon \delta p) / x \le -p / (2 x)`. So the slope
of :math:`L` from :math:`t` towards :math:`m` can be taken under the integral. It is
:math:`0 \cdot \delta k + 0 \cdot \delta p + s\, \delta q \le 0`. :math:`L` is strictly concave on the segment, so
:math:`L(m) < L(t)`. The points of the segment next to :math:`t` are members and :math:`L` tends to :math:`L(t)` along
them. So the supremum over the members is :math:`L(t)`, and none reaches it.

*(iv) If* :math:`s > 0`. Raise :math:`q` alone from :math:`t`: the slope is :math:`s`, which is finite as :math:`g\, e^{v_0}` has a finite integral by the powers in (iii), and
above 0, so some member is above
:math:`L(t)`. By (i) :math:`L` has a highest point. It is above :math:`L(t)`, so it has :math:`q > 0`. By (ii) it has
:math:`p > 0` for the Gamma and the InverseGaussian. It is a member. :math:`\blacksquare`

**A Weibull F0.** With the shape :math:`b` and the scale :math:`\alpha`, put :math:`q = \alpha^{-b}` and
:math:`\kappa = \log(\theta q)`. As :math:`\theta f_0(x) = b\, x^{b - 1} e^{\kappa - q x^b}`, with :math:`w_i = x_i^b`

.. math::

    \ell = R \log b + (b - 1) \sum_i d_i y_i + \sum_i d_i (\kappa - q w_i)
    - \sum_i n_i \int_0^{w_i} e^{\kappa - q u}\, du .

Write :math:`L(\kappa, q; b)` for this with :math:`q \ge 0`, and :math:`P(b)` for its supremum over :math:`\kappa` and
:math:`q \ge 0`. At :math:`q = 0` the law is a Weibull, which is no member. Its best at the shape :math:`b` has
:math:`e^\kappa = c(b) = R / \sum n_i w_i`, and there the slope in :math:`q` is

.. math::

    s(b) = \tfrac12\, c(b) \sum_i n_i w_i^2 - \sum_i d_i w_i .

**Theorem 23. A Weibull F0.** *Let every unit be watched from new, and let the failures be at two ages or more.*

*(a) At each* :math:`b`, :math:`L` *is strictly concave in* :math:`(\kappa, q)` *and has one highest point. It is a
member if and only if* :math:`s(b) > 0`.

*(b)* :math:`P(b) \to -\infty` *as* :math:`b \to 0` *and as* :math:`b \to \infty`. *With* :math:`C = -\sum d_i y_i`

.. math::

    P(b) \le C + R (\log b - 1) .

*Let* :math:`Y` *be the log of a failure age that is not the first. Call a failure late if* :math:`y_i > Y`, *and early if
not. Let* :math:`r` *and* :math:`r_Y` *be the weights of the early failures and of those at* :math:`Y`, :math:`N` *that
of the units with* :math:`y_i \ge Y` *that are not late failures, and* :math:`D = \sum_{early} d_i (Y - y_i) > 0`. *Then*

.. math::

    P(b) \le C + R \log b - b D + r \log \frac rN - r + r \log \frac r{r_Y} - r + r_Y - (R - r) .

*(c)* :math:`P` *reaches its supremum, at some* :math:`b`, *with some* :math:`(\kappa, q)`.

*(d) Let* :math:`a` *be the shape of the best Weibull fit to the same rows. If* :math:`s(a) > 0` *there is a best answer.*

*(e) If there is a number* :math:`\ell_0`, *with* :math:`\ell_0 \le P(b')` *for some* :math:`b'`, *such that for each*
:math:`b` *either* :math:`P(b) < \ell_0` *or* :math:`s(b) \le 0`, *there is no best answer.*

*Proof.* (a) In the unit :math:`u = x^b` of age the law is that of an Exponential F0, and :math:`\delta v = \delta \kappa - \delta q\, u`.
The proof of Theorem 21, and of Theorem 22 for the Rayleigh with :math:`u` for :math:`x^2`, hold as they stand; one failure age is enough. The
integral of :math:`u\, c` to :math:`w_i` is :math:`c w_i^2 / 2`.

(b) Let :math:`q > 0`; the case :math:`q = 0` is its limit. A running unit adds at most 0. A failure adds
:math:`\log K + \log(f_0 / F_0) - K` with :math:`K = \theta F_0(x_i)`, and :math:`\log K - K \le -1`. With :math:`z = q x_i^b`,
:math:`f_0 / F_0 = (b / x_i)\, z / (e^z - 1) \le b / x_i`. The sum is the first bound. It goes to :math:`-\infty` as
:math:`b \to 0`.

For the second, let each late failure add at most :math:`\log b - 1 - y_i` as before. Let :math:`Z = q e^{b Y}` and
:math:`K = \theta (1 - e^{-Z})`, so that an early failure adds :math:`\log K + \log(f_0(x_i) / F_0(e^Y))` less an integral. The integral
is at least :math:`K` for each of the :math:`N` units and at least 0 for the others. So the terms in :math:`K` are at most
:math:`r \log K - K N \le r \log(r / N) - r`. Next, with :math:`z_i = Z e^{-b (Y - y_i)}`,

.. math::

    \log \frac{f_0(x_i)}{F_0(e^Y)} = \log b - y_i - b (Y - y_i) - z_i + \log \frac{Z}{1 - e^{-Z}} .

Leave out :math:`-z_i \le 0` but for the failures at :math:`Y`, where it is :math:`-Z`. As :math:`(1 + Z) e^{-Z} \le 1`,
:math:`Z / (1 - e^{-Z}) \le 1 + Z`. And :math:`r \log(1 + Z) - r_Y Z` is highest at :math:`1 + Z = r / r_Y \ge 1`, with
the value :math:`r \log(r / r_Y) - r + r_Y`. The sum of all is the second bound. It goes to :math:`-\infty` as
:math:`b \to \infty`.

(c) Let :math:`b_j`, and :math:`t_j = (\kappa_j, q_j)`, have :math:`L(t_j; b_j) \to \sup P`. By (b) the
:math:`b_j` stay in a closed interval inside :math:`(0, \infty)`, and a part tends to some :math:`b`. If the :math:`t_j` are
bounded, a part tends to some :math:`t`, and by Fatou's lemma, as in Theorem 22 (i), :math:`L(t; b) \ge \sup P`. If not, a part has :math:`|t_j| \to \infty` and
:math:`t_j / |t_j| \to \delta`. Let :math:`c` be a number below every :math:`L(t_j; b_j)` of it and every :math:`L(0; b_j)`; there is one, as
:math:`L(0; \cdot)` is continuous. For each :math:`\lambda > 0` and :math:`j` large, :math:`\lambda t_j / |t_j|` is between 0 and :math:`t_j`, so by concavity
:math:`L \ge c` there at :math:`b_j`, and in the limit :math:`L(\lambda \delta; b) \ge c`. That is a ray on which :math:`L(\cdot; b)`
does not go to :math:`-\infty`, and (a), by step (i) of Theorem 22, says that there is none.

(d) :math:`P(a) > L(\log c(a), 0; a)`, the log-likelihood of the best Weibull, by (a). So the highest point of (c) is above
every law with :math:`q = 0`. It has :math:`q > 0`: it is a member.

(e) A best answer with the shape :math:`b` would have :math:`\ell = P(b) = \sup P \ge \ell_0`: it is the highest point at its shape, and the members at :math:`b'` come as near to
:math:`P(b')` as one likes. So :math:`s(b) \le 0`, and by (a) the highest point at :math:`b` is not a member.
:math:`\blacksquare`

**How many peaks.** For the four families: one, by Theorem 21, with late entry too. For a Weibull: one at each shape, by (a). Over all
shapes that is not proven; no bound is known here, and no data with two.

**Theorem 24. The ceiling over the shapes.** *Under the hypotheses of Theorem 23:*

*(a) For* :math:`b_0 \le b \le b_1` *choose for each row a number* :math:`\beta_i \in [b_0, b_1]`, *and put*
:math:`w_i(b) = e^{\beta_i y_i} (1 + (b - \beta_i) y_i)`. *Let all of these be above 0 at* :math:`b_0` *and at* :math:`b_1`. *Let*
:math:`Q(w) = \sup_{\kappa,\, q \ge 0} \sum d_i (\kappa - q w_i) - \sum n_i \int_0^{w_i} e^{\kappa - q u} du`, *and let* :math:`Q_0` *and*
:math:`Q_1` *be no lower than* :math:`Q(w(b_0))` *and* :math:`Q(w(b_1))`. *Then*

.. math::

    P(b) \le R \log b + (b - 1) \sum_i d_i y_i + Q_0 + (Q_1 - Q_0) \frac{b - b_0}{b_1 - b_0}
    \quad (b_0 \le b \le b_1) .

*(b) Let* :math:`\ell_0` *be the log-likelihood of a member. Let finitely many intervals cover the shapes at which neither
bound of Theorem 23 (b) is below* :math:`\ell_0`, *and let the ceiling (a) be at most* :math:`\ell_0 + \delta` *on each. Then no
member has a log-likelihood above* :math:`\ell_0 + \delta`. *If moreover on each of these intervals either the ceiling (a) is
below* :math:`\ell_0`, *or* :math:`L(\log c(b), 0; b) < \ell_0` *throughout, there is a best answer.*

*(c) Let* :math:`|b - m| \le h`, :math:`\tau_i = h (Y - y_i)` *with* :math:`Y = \max_i y_i`, :math:`w_i = e^{m (y_i - Y)}`,
:math:`H_i = R w_i / \sum_j n_j w_j` *and* :math:`M = e^{\max \tau} \big( \sum_i n_i H_i (e^{\tau_i} - 1)^2 / R \big)^{1/2} < 1`. *If*

.. math::

    \sum_i d_i w_i e^{-\tau_i} > \frac{1}{2 (1 - M)} \sum_i n_i H_i w_i e^{2 \tau_i}

*then* :math:`s(b) < 0`.

*Proof.* (a) For a given :math:`(\kappa, q)` with :math:`q \ge 0` the function in :math:`Q` falls in each :math:`w_i`, and is
convex: the first sum is linear, and the integral has the slope :math:`e^{\kappa - q w_i}`, which does not rise, so less the
integral is convex. The supremum :math:`Q` of such functions falls in each :math:`w_i` and is convex. :math:`e^{b y_i}` is
convex in :math:`b` and so at least its tangent :math:`w_i(b)` at :math:`\beta_i`. So
:math:`Q(e^{b y}) \le Q(w(b))`. The :math:`w_i(b)` are linear in :math:`b`, so above 0 between two values above 0, and
:math:`Q(w(b))` is convex in :math:`b` and at most the straight line between its ends.

(b) Outside the intervals :math:`P < \ell_0`, and a member's log-likelihood is at most :math:`P` at its shape. For the last
part take the highest point of Theorem 23 (c). It is at least :math:`\ell_0`, so its shape is in an interval of the second kind, where a law with
:math:`q = 0` is below :math:`\ell_0`. So it is a member.

(c) :math:`s(b)` has the same sign in any unit of age: take :math:`e^Y`. The :math:`w_i` at :math:`b`, say :math:`w_i'`, is
between :math:`w_i e^{-\tau_i}` and :math:`w_i e^{\tau_i}`. As :math:`\sum n_j H_j = R`, the ratio
:math:`\sum n_j w_j' / \sum n_j w_j` is a mean of numbers :math:`w_j' / w_j \ge e^{-\tau_j} \ge 1 - (e^{\tau_j} - 1)` with the
weights :math:`n_j H_j / R`. By the Cauchy-Schwarz inequality it is at least :math:`1 - M`. So
:math:`c(b)\, w_i' \le H_i e^{\tau_i} / (1 - M)`, and :math:`s(b)` is at most the right hand side of the condition less the left.
:math:`\blacksquare`

**The fit in hand.** For the four families the first page's Theorem 5 applies in the numbers :math:`(k, p, q)`, by Theorem 21. For a
Weibull it is Theorem 24 (b): the ranges start about the fit's shape and are halved until each ceiling is within
:math:`9 \cdot 10^{-7}` of the fit's log-likelihood. :math:`Q_0` and :math:`Q_1` are each the value at the end of a Newton climb plus
twice the rise that one more step promises. *That this is no lower than* :math:`Q` *is a computation and is not enclosed.* That there
is none is Theorem 23 (e), with the ceiling of Theorem 24 (a) for :math:`P(b) < \ell_0`, and part (c) for :math:`s(b) \le 0`.

**Theorem 25. All failures at one age.** *Let* :math:`F_0` *be a Weibull, Gamma, LogNormal, InverseGaussian, LogLogistic,
BirnbaumSaunders, GeneralizedGamma or ExpoWeibull, with all its parameters free. Let every failure be at the one age*
:math:`x_1`, *the units being watched from new or from later on. Then* :math:`\ell` *has no upper limit, and there is no best answer.*

*Proof.* Take :math:`\theta = 1`. A running unit adds at least :math:`-1`. A failure adds :math:`\log f_0(x_1) - F_0(x_1)`, less at most
1 again, so it is enough that :math:`f_0(x_1)` can be as large as one likes. With the median :math:`x_1` it is, for a Weibull of the shape
:math:`b`, :math:`b \log 2 / (2 x_1)`; for a LogNormal :math:`1 / (\sigma x_1 \sqrt{2 \pi})`; for a LogLogistic of the shape
:math:`b`, :math:`b / (4 x_1)`; for a BirnbaumSaunders of the shape :math:`\alpha`, :math:`1 / (\alpha x_1 \sqrt{2 \pi})`. With the
mean :math:`x_1` it is, for an InverseGaussian, :math:`(\lambda / (2 \pi x_1^3))^{1/2}`; and for a Gamma of the shape :math:`p`,
:math:`p^p e^{-p} / (x_1 \Gamma(p))`, which is :math:`(p / 2 \pi)^{1/2} / x_1` times a number that tends to 1. The other two families hold every
Weibull. :math:`\blacksquare`

The code says so for failures in ranges too, where one is at a known age that all the ranges hold; that is not proven here. The Rayleigh is
not in the theorem: with one failure age Theorem 22 decides.

The BetaGeometric in windows
----------------------------

The rows and windows are those of the section on the NegativeBinomial in windows: :math:`y \in A_i = [s_i, b_i]`, seen only if
:math:`y \in [e_i, d_i]`. A row that is all of its window is left out, and some row is left. A window with :math:`d_i = \infty` is
*open*, and else *shut*; a row in a shut window ends. The parameters are here :math:`\alpha, \beta > 0` (the ``a`` and ``b`` of the
code), and

.. math::

    \rho_j = \frac{\beta + j}{\alpha + \beta + j} , \qquad R(s, t) = \prod_{j = s}^{t} \rho_j , \qquad
    P(y \in [s, t] \mid y \ge s) = 1 - R(s, t) ,

with :math:`R(s, \infty) = 0`, as :math:`\sum_j (1 - \rho_j) = \infty`. So a row adds :math:`n_i` times

.. math::

    \sum_{j = e_i}^{s_i - 1} \log \rho_j + [b_i < \infty] \log(1 - R(s_i, b_i)) - [d_i < \infty] \log(1 - R(e_i, d_i)) .

**Theorem 26. No best answer.** *(a) If every row has* :math:`s_i = e_i`, *or (b) if every row in an open window has* :math:`b_i =
\infty` *and every row in a shut one* :math:`e_i = s_i = 0`, *or (c) if every row with* :math:`e_i = 0` *has* :math:`s_i = 0` *and every row with* :math:`e_i \ge 1`
*is in an open window and has* :math:`b_i = \infty`, *there is no best BetaGeometric.*

*Proof.* Every member gives each number of a window a chance above 0, and each row leaves one out, so :math:`\ell < 0`.
(a) Let :math:`\alpha \to \infty` with :math:`\beta` held. Then :math:`\rho_j \to 0`, all mass goes to :math:`e_i`, and :math:`\ell \to 0`.
(b) Let :math:`\beta \to 0` and :math:`\alpha = \beta^2`. Then :math:`\rho_j \to 1` for every :math:`j`, so a unit in an open window passes any given
trials with a chance that goes to 1. In a shut window from 0 the mass at :math:`y \ge 1` is that at 0 times :math:`\rho_0 \cdots \rho_{y - 1}
(\alpha + \beta) / (\alpha + \beta + y) \to 0`. So :math:`\ell \to 0`.
(c) Let :math:`\alpha \to 0` and :math:`\beta = \alpha^2`. Then :math:`\rho_0 \to 0` and :math:`\rho_j \to 1` for :math:`j \ge 1`. A unit seen from the start fails on its first trial with a chance that
goes to 1, in a shut window as in (b), and one that entered later passes any given trials with a chance that goes to 1. So :math:`\ell \to 0`. :math:`\blacksquare`

**Theorem 26a. Units all looked at once.** *Let every row have the same shut window* :math:`[e, d]` *and be one of the two sets* :math:`[e, m]` *and* :math:`[m + 1, d]`, *both of them among
the rows, and let* :math:`\phi` *be the share of the weight in the first. Put* :math:`v = (m - e + 1) / (d - e + 1)`. *If* :math:`\phi > v` *the highest value of* :math:`\ell` *is reached on a whole
curve of members. If* :math:`\phi \le v` *no member is best.*

*Proof.* Let :math:`p` be the chance of :math:`[e, m]` in the window. With :math:`N` the sum of the weights :math:`\ell = N [\phi \log p + (1 - \phi) \log(1 - p)]`, which rises in
:math:`p` up to :math:`\phi` and falls from there, strictly. The ratio of the masses at :math:`y + 1` and :math:`y` is :math:`(\beta + y) / (\alpha + \beta + y + 1)`. It is below 1, so the masses fall with
:math:`y` and :math:`p > v` for every member. It rises with :math:`\beta`, so :math:`p` falls with :math:`\beta` at a given :math:`\alpha`, strictly and continuously, and as
:math:`\beta \to \infty` it tends to 1 and :math:`p \to v`. As :math:`\beta \to 0`, :math:`p` tends to 1 if :math:`e = 0`; if :math:`e \ge 1`, to a limit that is as near to 1 as one likes for :math:`\alpha`
large, as the ratios then go to 0. So if :math:`v < \phi < 1` there is, for every :math:`\alpha` from some number on, a :math:`\beta` with :math:`p = \phi`, and all of these are best. If :math:`\phi \le v`,
:math:`p > v \ge \phi` for every member, one with a larger :math:`\beta` is more likely, and none is best. :math:`\blacksquare`

**Theorem 27. Existence.** *In all other cases there is a best BetaGeometric if and only if some member is at least as likely, in the
same windows, as every one of these edge laws under which the data have a chance above 0:*

*(a) for a* :math:`0 < q \le 1`, :math:`\rho_j = q` *for all* :math:`j`: *a Geometric, or for* :math:`q = 1` *equal masses in a shut window and no failure
in an open one;*

*(b) for a* :math:`0 < \beta < \infty`, :math:`\alpha = 0`: *in a shut window masses in proportion to* :math:`1 / (\beta + y)`, *and no failure in an
open one;*

*(c) for a* :math:`0 < \alpha < \infty`, :math:`\beta = 0`: *a unit seen from the start fails on its first trial, and one that entered later has*
:math:`\rho_j = j / (\alpha + j)`;

*(d) for a* :math:`0 \le w \le 1`: *a unit seen from the start in an open window fails on its first trial with the chance* :math:`1 - w`, *or never; one
seen from the start in a shut window fails on the first; one that entered later has masses in proportion to* :math:`1 / y` *in a shut window, and
never fails in an open one.*

*Proof.* Take a sequence of members, and a part of it along which :math:`\alpha`, :math:`\beta` and :math:`q = \beta / (\alpha + \beta)` have limits, those of the
first two in :math:`[0, \infty]`. In a shut window from :math:`e` the masses are in proportion to

.. math::

    \mu(y) = \frac{1}{\alpha + \beta + y} \prod_{j = e}^{y - 1} \rho_j .

- *Both limits are finite and above 0:* the members tend to a member.
- :math:`\alpha + \beta \to \infty`: every :math:`\rho_j` tends to the limit of :math:`q`, and :math:`(\alpha + \beta) \mu(y) \to q^{y - e}`. With a limit above 0 that
  is (a); for :math:`q \to 1` a failure by any given trial in an open window has a chance that goes to 0. If :math:`q \to 0` all mass goes to :math:`e`, and
  as some row has :math:`s_i > e_i`, :math:`\ell \to -\infty`.
- :math:`\alpha \to 0` *and* :math:`\beta` *has a limit above 0:* :math:`\rho_j \to 1` and :math:`\mu(y) \to 1 / (\beta + y)`. That is (b).
- :math:`\beta \to 0` *and* :math:`\alpha` *has a limit above 0:* :math:`\rho_0 \to 0` and :math:`\rho_j \to j / (\alpha + j)`. That is (c).
- *Both go to 0:* :math:`\rho_0 = q`, which has a limit :math:`w`, and :math:`\rho_j \to 1` for :math:`j \ge 1`. In a shut window from 0,
  :math:`\mu(y) / \mu(0) \le (\alpha + \beta) / y \to 0` for :math:`y \ge 1`. In one from :math:`e \ge 1`, :math:`\mu(y) \to 1 / y`. That is (d).

In each case the chance of a row tends to its chance under the law named, :math:`\ell` to its value there, :math:`-\infty` included, and every law named is such
a limit. Lemma 1 applies. :math:`\blacksquare`

This covers data without windows too, and late entry with every early unit gone: the case that Theorem 6 leaves out.

**Three squares.** Divide :math:`\alpha`, :math:`\beta` and 1 by the largest of the three, and call the results :math:`A`, :math:`B` and :math:`T`. One of
them is 1 and the other two are between 0 and 1. So all members, and the edges with them, lie in three squares, one for each of the three that can be
the largest. Let :math:`(u, v)` be the logs of the two that are not. With :math:`g_j = B + j T` and :math:`h_j = A + B + j T`,

.. math::

    \rho_j = \frac{g_j}{h_j} , \qquad
    1 - R(s, t) = \frac{A \, M(s, t)}{h_s \cdots h_t} , \qquad
    M(s, t) = \sum_{y = s}^{t} g_s \cdots g_{y - 1} \, h_{y + 1} \cdots h_t .

(The term :math:`y` is the chance to pass the trials before :math:`y` and fail on it, over the common denominator.)

**Theorem 28. Two convex functions.** *On each square:*

*(a)* :math:`\log A`, :math:`\log g_j`, :math:`\log h_j` *and* :math:`\log M(s, t)` *are convex in* :math:`(u, v)` *together, and none falls in* :math:`u` *or in*
:math:`v`.

*(b) On a box in which* :math:`A / h_j \le k_j \le 1` *so is* :math:`\Psi_j = \log h_j - (1 - k_j) \log g_j`.

*(c) On a box in which also* :math:`R / (1 - R) \le K`, *with* :math:`R = R(s, t)`, *so is* :math:`G = -\log(1 - R) + K \sum_{j = s}^{t} \Psi_j`.

*(d)* :math:`R(s, t)` *rises with* :math:`\beta` *and falls with* :math:`\alpha`. *In the square where* :math:`\alpha` *is the largest it rises with both numbers; in the other
two it falls with* :math:`A` *and rises with the other. The chance* :math:`A / h_j` *does the opposite. So the highest value of each on a box is at a corner.*

*Proof.* (a) Each is 1, or a polynomial in :math:`e^u` and :math:`e^v` with no coefficient below 0. The log of a sum of exponentials of linear functions is convex.

Both (b) and (c) follow from this. Let :math:`F(r)` have :math:`0 \le F' \le K` and :math:`F'' \ge 0`, and let :math:`r = P - S` with :math:`P` and :math:`S` convex and
not falling. Then :math:`F(P - S) + K S` is convex and does not fall: along a line its second derivative is :math:`F'' (P' - S')^2 + F' P'' + (K - F') S'' \ge 0`, and its slope
in :math:`u` or :math:`v` is :math:`F' P' + (K - F') S' \ge 0`.

(b) :math:`-\log \rho_j = \log(1 + A / g_j)`. Take :math:`F(r) = \log(1 + e^r)`, :math:`P = \log A` and :math:`S = \log g_j`: :math:`F' = A / h_j \le k_j`. And
:math:`-\log \rho_j + k_j \log g_j = \Psi_j`. (c) Take :math:`F(r) = -\log(1 - e^r)`, :math:`P = \sum k_j \log g_j` and :math:`S = \sum \Psi_j`: :math:`P - S = \log R` and
:math:`F' = R / (1 - R) \le K`.

(d) :math:`\rho_j = 1 - A / h_j`. With :math:`A = 1` it is :math:`1 - 1 / (1 + B + j T)`; with :math:`B` or :math:`T` equal to
1, :math:`A / (A + g_j)` rises with :math:`A` and falls with the other number. :math:`\blacksquare`

So :math:`\ell = C - W` with both convex and neither falling, in more than one way. Add up the weights of the rows with a given set :math:`(s, t)` that ends, and take off those of the windows with
that set: let :math:`m_{st}` be the result. Then :math:`\ell = \sum p_j \log \rho_j + \sum m_{st} \log(1 - R(s, t))`, with :math:`p_j` the weight of the rows known to
have passed the trial :math:`j`. Each :math:`\log(1 - R)` is written either as :math:`\log A + \log M - \sum \log h_j`, *the first way*, or as :math:`-G + K \sum \Psi_j`, *the second*.
Each :math:`\log \rho_j` is :math:`\log g_j - \log h_j` or :math:`-\Psi_j + k_j \log g_j`, the one as far as what the first way leaves of :math:`\log h_j` cancels, and else the other. The :math:`\log M` and
:math:`G` go to :math:`C` or to :math:`W` by their signs, the :math:`\log g_j` to :math:`C`, and the :math:`\log h_j`, :math:`\Psi_j` and :math:`\log A` by the signs of the sums of their weights. The second way is for
a window that nearly every unit is sure to be seen in, or a unit that lived long: :math:`K` and :math:`k_j` are then small, and little that cancels is left on both sides.

**Theorem 29. The ceilings and the cover.** *Take a box* :math:`u_0 \le u \le u_1 \le 0`, :math:`v_0 \le v \le v_1 \le 0` *in a square, with* :math:`u_0` *or* :math:`v_0` *or both* :math:`-\infty` *where it
touches an edge. Let the first way be used for every set on a box that has* :math:`A = 0` *in it.*

*(a)* :math:`\ell \le \max_k [C(\kappa_k) - \Lambda(\kappa_k)]` *over the corners, with* :math:`\Lambda` *a tangent plane of* :math:`W`. *On an edge the corners are those of the far side, and* :math:`\Lambda`
*is tangent to* :math:`W` *on the edge and level across it. This is so where* :math:`W` *is finite on the edge, which it is but at* :math:`A = B = 0` *with some unit seen from the start in an open
window.*

*(b)* :math:`\ell \le C(u_1, v_1) - W(u_0, v_0)`, *under the same condition.*

*(c) On the box with* :math:`A = B = 0` *in it let* :math:`E` *and* :math:`L` *be the weights of the rows with* :math:`e_i = 0` *in an open window that have* :math:`s_i = 0` *and* :math:`s_i \ge 1`, :math:`b` *the largest*
:math:`b_i` *of the first, and* :math:`\delta = 1 - \prod_{j = 1}^{b} j / (e^{u_1} + j)`. *Then*

.. math::

    \ell \le \max_{0 \le w \le 1} [E \log(1 + \delta - w) + L \log w] + \ell' ,

*with* :math:`\ell'` *the ceiling (a) or (b) for the other rows and for those with* :math:`s_i \ge 1` *entered at 1 in place of 0.*

*(d) Leave out the data of Theorem 26. Let finitely many boxes cover the three squares, and let a member have the log-likelihood* :math:`\ell_0`. *If one of the ceilings is at most* :math:`\ell_0`
*on each box that touches an edge, and at most* :math:`\ell_0 + \delta'` *on each other box, there is a best answer, and none is above* :math:`\ell_0 + \delta'`.

*Proof.* (a), (b) As in Theorem 19: :math:`C - \Lambda` is convex, so highest at a corner; both functions do not fall, so on an edge :math:`W` is at least its value at the edge and
:math:`C` at most that at the far side. Where :math:`A = 0` is in the box the sum of the weights of :math:`\log A` is that of the rows that end in open windows, as each row in a shut window ends and has its window
taken off. It is not below 0, so :math:`\log A` is in :math:`C`. The rest of :math:`W` is made of :math:`\log M`, finite at the edges as the term :math:`y = s` of :math:`M` is a product of
:math:`h_j` with :math:`j \ge 1`; of :math:`G`, finite where :math:`A > 0`; of :math:`\Psi_j`, finite where :math:`g_j > 0`, and equal to :math:`\log h_j` where :math:`g_j = 0`, as :math:`k_j`
is 1 there; and of :math:`\log h_j`, finite but for :math:`h_0 = A + B` at :math:`A = B = 0`. There the first way is used, and the weight of
:math:`\log h_0` is minus that of the rows with :math:`e_i = 0` in open windows, as those in shut ones cancel.

(c) Let :math:`w = \rho_0`. A row with :math:`s_i \ge 1` has the chance :math:`w` times that of the same row entered at 1. One with :math:`s_i = 0` has :math:`1 - w R(1, b_i) \le 1 - w + [1 - R(1, b)]`, and
:math:`\rho_j \ge j / (\alpha + j)`.

(d) Every member is in a box. An edge law is a limit of members, and as finitely many boxes cover the squares, of members in one box, which touches the edge. So it is at most
:math:`\ell_0`. Theorem 27 gives the rest. :math:`\blacksquare`

**The fit in hand.** The code starts with 25 boxes in each square and halves them until each ceiling is low enough, with the fit's log-likelihood for :math:`\ell_0` and :math:`\delta' = 9
\cdot 10^{-7}`. It uses the second way for a set where :math:`R \le 1 / 3` on the box. The rounding is allowed for as below, and :math:`-\infty` stands at :math:`-200`: a number of :math:`e^{-200}` changes no
sum with a term of its usual size, and a :math:`\log A` or :math:`\log B` at the edge is taken in no :math:`W`. Of the fit itself it is ruled out that an edge law found by a search is as likely, which only saves a proof
that cannot succeed.

**How many peaks,** and so whether a climb gets to the best one, is not known.

Proportional odds of a DiscreteWeibull
--------------------------------------

With covariates :math:`z` the odds of a failure by the count :math:`k` are :math:`e^{\beta^{\mathsf T} z}` times those of the baseline, whose
survival is :math:`e^{-H(k)}` with :math:`H(k) = e^a k^b`, :math:`b > 0`:

.. math::

    \log \frac{1 - S(k)}{S(k)} = \beta^{\mathsf T} z + c(k) , \qquad c(k) = \log(e^{H(k)} - 1) .

(SurPyval's coefficients are :math:`-\beta`: there a positive one makes a failure less likely.)

**Theorem 30. One peak at each baseline.** *At a given* :math:`(a, b)` *the log-likelihood is concave in* :math:`\beta`, *for rows of any censoring without
windows. It is strictly concave if the* :math:`z` *of the rows that say something span the space.*

*Proof.* Let :math:`\Lambda(t) = 1 / (1 + e^{-t})`, the distribution function of the logistic law. A row says that the count is in :math:`(k_0, k_1]`, with :math:`k_0 =
0` or :math:`k_1 = \infty` allowed, and has the chance :math:`\Lambda(\beta^{\mathsf T} z + c(k_1)) - \Lambda(\beta^{\mathsf T} z + c(k_0))`: that of a logistic variable to be in an
interval that moves with :math:`t = \beta^{\mathsf T} z`. With :math:`c_0 < c_1` both finite it is

.. math::

    \frac{e^t (e^{c_1} - e^{c_0})}{(1 + e^{t + c_1})(1 + e^{t + c_0})} ,

and with :math:`k_0 = 0` or :math:`k_1 = \infty` it is :math:`e^{t + c_1} / (1 + e^{t + c_1})` or :math:`1 / (1 + e^{t + c_0})`. The log of each is a linear function of :math:`t` less one or two
of the form :math:`\log(1 + e^{t + c})`, which is strictly convex. A strictly concave function of :math:`\beta^{\mathsf T} z` is constant along no direction with :math:`\delta^{\mathsf T}
z \ne 0`. :math:`\blacksquare`

**Theorem 31. More than one peak.** *Take four units with* :math:`z` *2.9, 2.7, 2.1 and 2.3: found failed by 4, failed on 7, still running at 3, and found failed by 7. The log-likelihood
in* :math:`(a, b, \beta)` *has a local maximum within* :math:`10^{-7}` *of each of*
:math:`(-6.455723645,\ 3.724201223,\ 0.1422151957)`, *with a log-likelihood of -3.315089 to six places, and*
:math:`(-16.39652249,\ 5.13916332,\ 3.222911915)`, *with -3.394107.*

*Proof.* This is a computation in interval arithmetic with 40 digits (``research/best_answer/counts/po_two_peaks_enclosed.py``). Around a point next to each, a cube with sides of :math:`2 \cdot
10^{-10}` is taken, and the second derivatives are enclosed over all of it. The leading minors of :math:`-\ell'' - m I`, with :math:`m = 10^{-4}`, are above 0 throughout, so :math:`\ell` bends
down by at least :math:`m` in every direction. With :math:`g` the length of the slope at the middle, :math:`\ell` is below its value there at every distance :math:`d` with
:math:`g d < m d^2 / 2`, that is beyond :math:`2 g / m`. The slope is enclosed too, and :math:`2 g / m` is less than :math:`10^{-10}`. So the highest point of the cube is inside it, and is a local maximum.
:math:`\blacksquare`

So a climb can end at the lower of the two, and no concavity proves a fit. *Not proven:* how many peaks there can be, when there is a best answer (covariates that separate the units are refused), and a ceiling
over every baseline.

A law given as a function
-------------------------

Of a ``CustomDistribution`` the code can only ask for values. Nothing about a best answer follows from finitely many of them: a law with the same values at every parameter
that was asked for can be more likely by any amount at another. So nothing is claimed. Where the user declares coordinates in which the log-likelihood is concave, Theorems 5 and 6 of the first page
apply, and the proof rests on that declaration.

What is not proven here
-----------------------

- How many peaks a NegativeBinomial with censored rows or a BetaGeometric can have, and so that a climb reaches the best
  one. How many two stages of a Hypoexponential can have at most. The theorem cited for the NegativeBinomial on the
  counts seen exactly that Theorem 5a leaves out has not been checked.
- That there is *no* best answer where the fit runs to an edge law on data that Theorems 1 to 4 and 14 do not settle. The
  ceilings say only that nothing is more than :math:`10^{-6}` above the edge law.
- Whether a member can be exactly as likely as the best edge law and no more. In the "if and only if" theorems above such a
  member would be a best answer. The code asks for one that is more likely.
- Three stages or more: anything but Theorem 9. For more than three the best law with one stage fewer is itself not proven
  to have been found.
- The number of peaks of a NegativeBinomial in windows. That it has *no* best answer where the fit runs to an edge and Theorem 16
  does not say so.
- The number of peaks of a BetaGeometric in windows, and that it has *no* best answer where the fit runs to an edge and Theorem 26 does not say so.
- Windows for the Hypoexponential. One parameter held at a value. Zeros and limited shares.
- ``PromotionTime`` of a LogLogistic, BirnbaumSaunders, GeneralizedGamma or ExpoWeibull with failures at two ages or more. With
  rows found failed or failed in a range. When there is a best answer with late entry, and the fit in hand of a Weibull with late entry. The
  number of peaks of a Weibull over all shapes.
- Proportional odds of a DiscreteWeibull: anything but Theorems 30 and 31. A ``CustomDistribution``: anything.

References
----------

- Anscombe, F. J. (1950). Sampling theory of the negative binomial and logarithmic series distributions. *Biometrika* 37,
  358-382.
- Aragón, J., Eberly, D. and Eberly, S. (1992). Existence and uniqueness of the maximum likelihood estimator for the
  two-parameter negative binomial distribution. *Statistics & Probability Letters* 15, 375-379.
- Levin, B. and Reeds, J. (1977). Compound multinomial likelihood functions are unimodal: proof of a conjecture of I. J.
  Good. *The Annals of Statistics* 5, 79-87.
- Prékopa, A. (1973). On logarithmic concave measures and functions. *Acta Scientiarum Mathematicarum* 34, 335-343.
- Simonsen, W. (1976, 1980). On the solution of a maximum-likelihood equation of the negative binomial distribution.
  *Scandinavian Actuarial Journal*. (As cited by later papers.)
