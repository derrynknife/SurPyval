:orphan:

Likelihood-Ratio Bounds of a Model With an Offset
=================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

*In plain words.* A likelihood-ratio bound is the furthest that a quantity goes among the members of a family that fit nearly as well as the best one. With an offset those members are no longer a convex set. But at each offset they are one, and for what is bounded here one number is left there once the quantity is held. So the question whether any member goes further than the end that was found is a question about a line, the offsets, and a line can be covered: this page shows a floor under what a member loses on each piece of it (Theorem 2). Two offsets that no member has are the ends of the line (Theorem 1). And a path of members from the estimate to the end shows that the end is of the same piece of the set as the estimate (Theorem 3). A bound is given only where all three were worked out, with every rounding counted. How the end was found does not matter.

*What is known already.* That the log-likelihood at one offset is concave: Burridge (1981) and Pratt (1981), as in :doc:`/proofs/direct_lr_bounds`. The coordinates and the ranges are those of the proof that an offset's fit is the highest (:doc:`/proofs/offsets_mixtures`, Theorem 18).

The unknowns
------------

The law of :math:`z` has the density :math:`f_0` on the whole line, with :math:`F_0` the chance to be below and :math:`S_0 = 1 - F_0`: :math:`e^{z - e^z}` for the Weibull, the normal density for the LogNormal and :math:`e^z / (1 + e^z)^2` for the LogLogistic. Each is above 0 and highest at 0, and :math:`\log f_0`, :math:`\log F_0` and :math:`\log S_0` have a second derivative below 0 everywhere. Unit :math:`i` has the time :math:`x_i` and the count :math:`n_i > 0`. With an offset :math:`\gamma` below the first failure :math:`x_{(1)}`, a location :math:`m` (the log of the scale, for a Weibull and a LogLogistic) and a shape :math:`b > 0` (one over :math:`\sigma`, for a LogNormal), its standard value is

.. math:: z_i = b (\log (x_i - \gamma) - m) .

Minus the log-likelihood :math:`L` is the sum of :math:`n_i` times

- *failed at a known time:* :math:`\log (x_i - \gamma) - \log b - \log f_0(z_i)`;
- *still running:* :math:`- \log S_0(z_i)`, and 0 for one whose time is not after the offset;
- *found failed*, at a time that is not before the first failure: :math:`- \log F_0(z_i)`;
- *failed between two times* :math:`x_i < x_i'`: :math:`- \log P_i`, :math:`P_i = F_0(z_i + D_i) - F_0(z_i)`, with :math:`z_i` for the first time and :math:`D_i > 0` how far the standard value of the second is above it. The offset is before the first time.

There is a failure at a known time, no truncation, and nothing is held. :math:`N` is the number of failures at a known time.

Fix the offset. Then :math:`z_i` is linear in :math:`(a, b)`, :math:`a = - b m`, so :math:`L` is convex there, and strictly, as soon as two times differ or one failure is known, by :math:`- N \log b`. The map from :math:`(\gamma, a, b)` to the parameters is continuous both ways.

Let :math:`\hat\theta` be the fit, :math:`l` the level (the height of the fit that the searches measure from, and half the chi-squared value of the bound), and

.. math:: R = \{ \theta : L(\theta) \le l \} , \qquad L(\hat\theta) < l .

:math:`R` need not be in one piece: a Weibull's :math:`L` falls without end as :math:`\gamma` goes to the first failure with :math:`b < 1`. **The bound** on a quantity :math:`\psi` is its furthest value on :math:`C`, the piece of :math:`R` that holds :math:`\hat\theta`. (As :math:`C` is connected, :math:`\psi(C)` is an interval: its end is where the profile of :math:`L` over :math:`C`, on the way out from the estimate, first passes the level.)

What is to be shown
-------------------

**Proposition 1.** *Let* :math:`\gamma_1 < \hat\gamma < \gamma_2` *be two offsets, let* :math:`\psi` *be defined and continuous at every member of the family whose offset is between them, and let* :math:`v > \psi(\hat\theta)`. *Suppose that*

1. :math:`L > l` *wherever the offset is* :math:`\gamma_1` *or* :math:`\gamma_2`;
2. :math:`L > l` *wherever the offset is between them and* :math:`\psi = v` *(nothing is asked where no member of the family has that value);*
3. *there is a path in* :math:`R` *from* :math:`\hat\theta` *to a* :math:`\theta_*`.

*Then the bound is between* :math:`\psi(\theta_*)` *and* :math:`v`. *The same holds with* :math:`\gamma_1 = - \infty` *and the first condition for* :math:`\gamma_2` *alone.*

*Proof.* The offset is continuous on :math:`C`, which is connected, so by 1 no member of :math:`C` has an offset outside :math:`(\gamma_1, \gamma_2)`. On :math:`C` :math:`\psi` is then not :math:`v`, by 2, and it is below :math:`v` at :math:`\hat\theta`, so it is below :math:`v` on all of :math:`C`. The path is connected and holds :math:`\hat\theta`, so it is in :math:`C`, and so is :math:`\theta_*`. :math:`\blacksquare`

For a lower bound take :math:`- \psi`. If :math:`\psi` is the offset itself, 2 is what 1 says of :math:`v`, and the other side is not needed. In the code :math:`\psi(\theta_*)` and :math:`v` are each no further from the value that is given than :math:`10^{-7}` of that value's distance from the estimate.

*One number is left.* Condition 2 is asked for these :math:`\psi`, each with :math:`z_i = x g_i + h_i`, in which :math:`x` is free and :math:`g_i` and :math:`h_i` hang on the offset alone:

- *the standard value at a time* :math:`t`, *held at* :math:`z`, for the offsets below :math:`t`: :math:`x = b`, :math:`g_i = \log((x_i - \gamma) / (t - \gamma))`, :math:`h_i = z`. The survival, the chance of failure and the cumulative hazard at :math:`t` are functions of it that rise or fall throughout, so its bounds are theirs;
- *the time* :math:`t` *by which the share* :math:`p` *has failed*, held at :math:`t`: the members with it are those whose standard value at :math:`t` is :math:`F_0^{-1}(p)`, the same line. (It is after the offset of each of them.)
- *the location*, held at :math:`m`: :math:`x = b`, :math:`g_i = \log(x_i - \gamma) - m`, :math:`h_i = 0`;
- *the shape*, held at :math:`b`: :math:`x = a`, :math:`g_i = 1`, :math:`h_i = b \log (x_i - \gamma)`.

In the first three :math:`x > 0` and the :math:`- N \log b` of :math:`L` is :math:`- N \log x`; in the last it is a constant. So :math:`L` is convex in :math:`x`. The quantile, the location and the shape are defined for every member. The standard value at :math:`t` is so only for an offset before :math:`t`; a time that offsets of the stretch are past is below. The searches have those.

*Units that failed between two times.* Here :math:`D_i = x (g_i' - g_i)`, or :math:`b (\log(x_i' - \gamma) - \log(x_i - \gamma))` where the shape is held, so it is linear in :math:`x` as :math:`z_i` is. :math:`\log P_i` is concave in the two standard values together (:doc:`/proofs/direct_lr_bounds`, Lemma 1), so :math:`L` stays convex in :math:`x`, and in :math:`(a, b)` at one offset.

A floor at one offset
---------------------

**Theorem 1.** *Let* :math:`f` *be convex on an open convex set in the plane, twice differentiable, and* :math:`y_0` *a point of it with the slope* :math:`g`. *Let the disc of radius* :math:`r` *about* :math:`y_0` *be in the set, let no second slope in any direction be less than* :math:`\mu > 0` *on it, and let* :math:`|g| < \mu r / 2`. *Then* :math:`f \ge f(y_0) - |g|^2 / (2 \mu)` *on the whole set.*

*Proof.* On the disc :math:`f(y) \ge f(y_0) - |g| |y - y_0| + \mu |y - y_0|^2 / 2`, which is no less than :math:`f(y_0) - |g|^2 / (2 \mu)`. On its circle it is more than :math:`f(y_0)`. A point outside with a lower value than :math:`f(y_0)` would by convexity give one on the circle that is not above :math:`f(y_0)`. :math:`\blacksquare`

It is asked in :math:`(a, b)`, each in units of its own one over the root of the second slope, with :math:`a` taken at the middle of the times, so that the two hardly act on each other. For a matrix with :math:`h_{11}, h_{22} \ge \lambda` and :math:`|h_{12}| \le \epsilon` no second slope is below :math:`\mu = \lambda - \epsilon`. Units still running that the offset is near or past are left out, which only lowers the floor, as :math:`- \log S_0 \ge 0`. This gives condition 1, and the bounds on the offset.

A floor on a cell of offsets
----------------------------

Let :math:`s` be a coordinate of the offset, :math:`[s_0 - \eta, s_0 + \eta]` a cell, and :math:`f(s, x)` minus the log-likelihood with the quantity held, less the units left out. :math:`x_0` and :math:`T` are any numbers: the code takes the best :math:`x` at :math:`s_0`, and minus the ratio of the mixed second slope to that in :math:`x` there, which is how the best moves. Write :math:`\delta = s - s_0`, :math:`\xi = x - x_0 - T \delta` and :math:`F(\delta, \xi) = f(s_0 + \delta, x_0 + T \delta + \xi)`.

**Theorem 2.** *Let* :math:`r > 0`, *and let the x that are within* :math:`|T| \eta + r` *of* :math:`x_0` *be in the set on which f is defined. On the cell and for* :math:`|\xi| \le r` *let* :math:`F_{\xi\xi} \ge \mu > 0`, :math:`|F_{\delta\xi}| \le \kappa` *and* :math:`F_{\delta\delta} \ge \beta`. *Let* :math:`G = |F_\xi(0, 0)| + \kappa \eta < \mu r`. *Then for every s of the cell and every x*

.. math:: f(s, x) \ge f(s_0, x_0) - \frac{G^2}{2 \mu} - \max_{|\delta| \le \eta} \left( - F_\delta(0, 0) \delta - \tfrac12 \beta \delta^2 \right) .

*Proof.* Fix :math:`\delta`. :math:`|F_\xi(\delta, 0)| \le |F_\xi(0, 0)| + \kappa |\delta| \le G`. So for :math:`|\xi| \le r`, :math:`F(\delta, \xi) \ge F(\delta, 0) - G |\xi| + \mu \xi^2 / 2 \ge F(\delta, 0) - G^2 / (2 \mu)`. At :math:`\xi = r` the slope :math:`F_\xi` is at least :math:`- G + \mu r > 0`, and at :math:`- r` it is below 0, so as :math:`f` is convex in :math:`x`, :math:`F` is higher further out than at :math:`\pm r`, and the same floor holds for every :math:`x`. By Taylor's theorem :math:`F(\delta, 0) \ge F(0, 0) + F_\delta(0, 0) \delta + \beta \delta^2 / 2`. :math:`\blacksquare`

The last term is at most :math:`|F_\delta(0,0)| \eta + \max(-\beta, 0) \eta^2 / 2`, and where :math:`\beta > 0` at most :math:`F_\delta(0,0)^2 / (2 \beta)`. *It closes.* At the best :math:`x` :math:`F_\xi(0,0)` is 0 and with that :math:`T` so is :math:`F_{\delta\xi}(0, 0)`. So :math:`\kappa` is of the size of :math:`\eta`, the first loss of its fourth power, and at the end itself, where the profile over the offsets is lowest and curved, the second is of the square of the slope. A cell that is not above the level is halved.

With :math:`z' = T g + x g' + h'` and :math:`z'' = 2 T g' + x g'' + h''` along the way, and :math:`t` and :math:`u` the slope of a row's term of the log-likelihood in :math:`z` and minus its second slope,

.. math::

   F_{\xi\xi} = \sum n u g^2 + \frac{N}{x^2}, \quad
   F_{\delta\xi} = \sum n (u z' g - t g') + \frac{N T}{x^2}, \quad
   F_{\delta\delta} = \sum n (u z'^2 - t z'') + \frac{N T^2}{x^2} + c'' ,

with the terms in :math:`N` left out where the shape is held, and :math:`c` the sum of the logs of the failures' ages. The two coordinates are :math:`q`, minus the log of the gap :math:`x_{(1)} - \gamma`; and, for a gap of more than four times the range of the ages, one over the gap, :math:`s`, with :math:`y_i = \log(1 + s d_i) / s` for the :math:`d_i` that a time is after the first failure, and with :math:`x = b s`. In the second :math:`z_i - z = x (y_i - y_t)` and :math:`L = \sum n \log(1 + s d_i) - N \log x - \dots`, all of it finite at :math:`s = 0`, where the family goes to its limit (:doc:`/proofs/offsets_mixtures`). So with a standard value held the cells go out to an offset of minus infinity, and :math:`\gamma_1` is not needed where the region goes on that far.

With a parameter held a far offset has no member:

**Lemma 1.** *Let* :math:`v = \log(x_{(1)} - \gamma)`. *With the shape held at b,* :math:`L \ge N (v - \log b - \log \sup f_0)`. *With the location held at* :math:`m < v`, :math:`L \ge N (v + \log(v - m) - \log \sup_{w > 0} w f_0(w))`. *Both rise with v.*

*Proof.* The units that did not fail at a known time add 0 or more, as minus the log of a chance does, and a failure's age is at least :math:`e^v`. That is the first. For the second, :math:`z_i \ge b (v - m) = w > 0`, and :math:`f_0` falls from 0 on, so :math:`- \log f_0(z_i) - \log b \ge - \log f_0(w) - \log w + \log(v - m)`. :math:`\blacksquare`

The code has :math:`e^{-0.9}` for the first supremum (it is 0.368, 0.399 and 0.25) and :math:`e^{-1.38} = 0.2516` for the second (0.193, 0.242 and 0.224). From the offset on at which this passes the level no cell is needed, and :math:`\gamma_1` is not either: Proposition 1 holds with :math:`- \infty` for it.

A time that an offset can be past
---------------------------------

Let :math:`\gamma_1 < t \le \gamma_2`. A member with :math:`\gamma \ge t` has a survival of 1 at :math:`t`; take its standard value there as minus infinity, to which that of the members goes as :math:`\gamma` comes up to :math:`t`. With that it is continuous on the stretch, and the proof of Proposition 1 for an *upper* bound on it holds as it stands. Its *lower* bound is minus infinity, a survival of 1, if the path of Theorem 3 goes to an offset past :math:`t`: that is a member. A quantile held at :math:`t` is held by no member with :math:`\gamma \ge t`, as each of its lives is later. So condition 2 is asked for offsets before :math:`t` alone, with cells that get smaller as what is left to :math:`t` does. The last of them needs a floor of its own.

**Lemma 2.** *Let the standard value at t be held at z,* :math:`t < x_{(1)}`, *and let* :math:`0 < \epsilon < x_{(1)} - t`. *At every offset with* :math:`0 < t - \gamma \le \epsilon`, *whatever b,*

.. math:: L \ge \sum n_i \left( \log(x_i - t) + \log \log \frac{x_i - t}{\epsilon} + \kappa \right) , \qquad \kappa = \min_{c > 0} \left( - \log c - \log f_0(z + c) \right) ,

*the sum over the failures at a known time. For each* :math:`c_0 > 0` *with* :math:`\sigma = - (\log f_0)'(z + c_0) > 0`, :math:`\kappa \ge 1 + \log \sigma - \sigma c_0 - \log f_0(z + c_0)`.

*Proof.* The other units add 0 or more. A failure's age is above :math:`x_i - t`, and :math:`G_i = \log((x_i - \gamma) / (t - \gamma)) \ge \log((x_i - t) / \epsilon) > 0`. Its standard value is :math:`z + c` with :math:`c = b G_i`, and :math:`- \log b = \log G_i - \log c`. The second: :math:`- \log f_0` is convex, so it is above its tangent, :math:`- \log f_0(z + c) \ge - \log f_0(z + c_0) + \sigma (c - c_0)`, and :math:`- \log c + \sigma c` is least at :math:`c = 1 / \sigma`. :math:`\blacksquare`

It goes to infinity as :math:`\epsilon` goes to 0, so there is an :math:`\epsilon` from which on nothing is left to cover; :math:`c_0` is where the minimum is, about.

A unit that failed between two times
------------------------------------

Theorems 1 to 3 ask for the slopes of :math:`\log P`, :math:`P = F_0(z + D) - F_0(z)`, over ranges of :math:`z` and :math:`D`. Let :math:`s = (\log f_0)'`, which falls, :math:`u = - s' > 0`, :math:`p_1 = f_0(z) / P`, :math:`p_2 = f_0(z + D) / P`, :math:`s_1 = s(z)`, :math:`s_2 = s(z + D)`, and let :math:`E` and :math:`V` be the mean and the variance under the density :math:`f_0 / P` on :math:`(z, z + D)`.

**Lemma 3.** (a) *The slopes of* :math:`\log P` *in z and in D are* :math:`e = p_2 - p_1 = E s` *and* :math:`p_2`. *Minus its second derivatives are*

.. math:: k_{zz} = e (e - s_2) + p_1 (s_1 - s_2) = E u - V s , \quad k_{zD} = p_2 (e - s_2) , \quad k_{DD} = p_2 (p_2 - s_2) ,

*each 0 or more.* (b) *As z rises with D fixed,* :math:`p_1` *does not fall and* :math:`p_2` *and e do not rise; as D rises with z fixed, none of the three rises.* (c) :math:`s_2 \le e \le s_1`, :math:`0 \le s_1 - s_2 \le D \max u` *over the ages between, and* :math:`\min u - (s_1 - s_2)^2 / 4 \le k_{zz} \le \max u`.

*Proof.* (a) :math:`\partial_D P = f_0(z + D)`, :math:`\partial_z P = f_0(z + D) - f_0(z) = \int f_0' = P \, E s`. From these :math:`\partial_z p_2 = p_2 (s_2 - e)`, :math:`\partial_D p_2 = p_2 (s_2 - p_2)` and :math:`\partial_z p_1 = p_1 (s_1 - e)`, and :math:`- \partial_z e = - p_2 (s_2 - e) + p_1 (s_1 - e) = (p_2 - p_1)(e - s_2) + p_1 (s_1 - s_2)`. Also :math:`\partial_z \log P = \log'` of :math:`\int_0^D f_0(z + v) dv`, whose second derivative is :math:`E s' + V s`. As :math:`s` falls, :math:`s_2 \le E s \le s_1`, so :math:`k_{zz}` and :math:`k_{zD}` are 0 or more. For :math:`k_{DD}`: if :math:`s_2 \le 0` it is clear; else :math:`s > s_2` between the two, so :math:`f_0(z + D) - f_0(z) = \int f_0 s \ge s_2 P`, and :math:`p_2 \ge s_2 + p_1`. (b) The signs of the derivatives above are those of :math:`s_2 - e \le 0`, :math:`s_2 - p_2 \le 0`, :math:`s_1 - e \ge 0` and :math:`- k_{zz} \le 0`; and :math:`\partial_D p_1 = - p_1 p_2 < 0`, :math:`\partial_D e = \partial_z p_2 \le 0`. (c) The first two are from :math:`s` falling, with the slope :math:`- u`. A variable between :math:`s_2` and :math:`s_1` has a variance of at most a quarter of the square of their distance and at least 0. :math:`\blacksquare`

So over ranges of :math:`z` and :math:`D` the ends of :math:`p_1`, :math:`p_2` and :math:`e` are at the corners, and (c) keeps the ranges of the second slopes from growing where the two times are close. Along a way with the first derivatives :math:`(z', D')` and the second :math:`(z'', D'')` minus the second derivative of :math:`\log P` is :math:`k_{zz} z'^2 + 2 k_{zD} z' D' + k_{DD} D'^2 - e z'' - p_2 D''`, and so for two ways at once. These are added to the sums of Theorems 1 to 3, as :math:`n u z'^2 - n t z''` is for another unit.

With :math:`w = x_i - \gamma`, :math:`w' = x_i' - \gamma` and :math:`y` the coordinate of a time, the distance :math:`y' - y` is, in the coordinate :math:`q`, :math:`\log(w' / w)`, which rises with :math:`q`; with :math:`r = e^{-q} / w` and :math:`r' = e^{-q} / w'` its first derivative is :math:`r - r' = r (x_i' - x_i) / w'` and its second :math:`- (r - r')(1 - r - r')`. In the far coordinate it and its derivatives are the integrals over :math:`d` from the first time to the second of :math:`1 / (1 + s d)`, :math:`- d / (1 + s d)^2` and :math:`2 d^2 / (1 + s d)^3`: they are taken as differences, and as the width times the range of these, and what both allow is used.

:math:`\log P` itself is worked out as :math:`- e^z + \log(1 - e^{- e^z (e^D - 1)})` for a Weibull, as :math:`\log F_0(z + D) + \log S_0(z) + \log(1 - e^{-D})` for a LogLogistic, and for a LogNormal from the logs of :math:`F_0`, or of :math:`S_0`, at the two.

A path to the end
-----------------

**Theorem 3.** *Let* :math:`q_0 < q_1 < \dots < q_k` *be values of q, the first or the last that of the estimate. Let on each* :math:`[q_{j-1}, q_j]` :math:`(A, b)`, :math:`z_i = A + b (\log(x_i - \gamma) + q)`, *go in a straight line from one place to another and let* :math:`L \le l` *all along it. Let* :math:`\theta_*` *be a member at the offset of the other end. Then there is a path in R from the estimate to* :math:`\theta_*`.

*Proof.* At :math:`q_j` the end of one line and the start of the next are members at the same offset, and so are the estimate and the first place, and the last place and :math:`\theta_*`. There :math:`L` is convex in :math:`(A, b)`, which are linear in :math:`(a, b)`, so the straight line between two members is of members. :math:`\blacksquare`

On a cell of middle :math:`q_c` and half width :math:`\eta` a function with the value :math:`L_c` and the slope :math:`L_c'` at the middle and with no second slope above :math:`\beta` is at most :math:`L_c + |L_c'| \eta + \max(\beta, 0) \eta^2 / 2`. The places are about the best :math:`(A, b)` at the ends of the cell, which nothing hangs on. A unit still running that the offset comes near or passes on the cell is put at the most that it adds: :math:`- \log S_0` rises, and :math:`z_i` is at most what it is with the largest age and the largest :math:`A` that there are on the cell and that end of the range of :math:`b` which makes it most. (Such a unit's time is before the first failure, so :math:`\log(x_i - \gamma) + q < 0` and that is the smallest :math:`b`; the code takes the greater of the two.)

:math:`\theta_*` is the end that was found, moved towards the best of its offset by a part in :math:`10^{10}` to :math:`10^6` of the way, until :math:`L \le l` is shown there. Where that best is itself next to the level, as it is by an end of the stretch, the offset is moved by such a part of the way to the estimate's too. A place is only used if :math:`\psi` has moved there by no more than :math:`10^{-7}` of the distance. For the offset's own bound the path goes to an offset that is short of the end by :math:`10^{-7}` of its distance from the estimate.

An end that no member reaches
-----------------------------

In the far coordinate :math:`s = 1 / (x_{(1)} - \gamma)`, with :math:`\beta = b s`, :math:`z_i = A + \beta y_i` and :math:`y_i = \log(1 + s d_i) / s`, :math:`L` is a function of :math:`(s, A, \beta)` that is continuous at :math:`s = 0` too, where :math:`y_i = d_i`. That is the family's limit there: a location and scale law of the times themselves. It is not a member of the family.

**Proposition 2.** *Let there be a path as in Theorem 3, in* :math:`(s, A, \beta)`, *from the estimate to a place with s = 0, all along which* :math:`L \le l` *and* :math:`\beta > 0`, *with* :math:`L < l` *at one place of the limit. Then*

(a) *on C the offset has no lower bound, and b and m have no upper bound;*

(b) *let* :math:`\psi` *be the standard value at t, or the time of the share p, let* :math:`v > \psi(\hat\theta)` *be as in conditions 1 and 2 of Proposition 1, and let* :math:`(A_*, \beta_*)` *be a place of the limit with* :math:`\beta_* > 0` *and* :math:`L \le l`. *Then the bound on* :math:`\psi` *is between its value there,* :math:`A_* + \beta_* d_t`, *or* :math:`x_{(1)} + (F_0^{-1}(p) - A_*) / \beta_*`, *and v.*

*Proof.* The places of the path with :math:`s > 0` are members, joined to the estimate, so they are in :math:`C`. (a) As :math:`s` goes to 0 on it, :math:`\gamma = x_{(1)} - 1 / s` goes to minus infinity, :math:`\beta` stays above a number that is above 0, so :math:`b = \beta / s` goes to infinity, and as :math:`A = b (\log(1 / s) - m)` stays bounded, :math:`m = \log(1 / s) - A s / \beta` goes to infinity. (b) :math:`v` is Proposition 1's. At the limit :math:`L` is convex in :math:`(A, \beta)`. On the line from :math:`(A_*, \beta_*)` to the place where :math:`L < l`, all but the first are then places with :math:`L < l`. Near each of them, with a small :math:`s > 0`, there are members with :math:`L < l`, as :math:`L` is continuous, and those are in :math:`C`: at such an :math:`s` the slice of the region is convex and holds a place of the path. :math:`\psi` is continuous at :math:`s = 0`: the standard value at :math:`t` is :math:`A + \beta y_t`, and the time is where that is :math:`F_0^{-1}(p)`. So :math:`\psi` on :math:`C` comes as near as one likes to its value at each of these places, and so to that at :math:`(A_*, \beta_*)`. :math:`\blacksquare`

The cells of condition 2 start at :math:`s = 0`, so :math:`v` past an end at the limit is asked of the limit too. The code has two places of the limit with :math:`L \le l`, the end of the path and one next to :math:`(A_*, \beta_*)`; between them :math:`L < l`, as it is strictly convex there. The end itself is looked for there as the value at which the least :math:`L` is :math:`l`, one free number at a time. The path is Theorem 3's with the ceilings in the far coordinate from a gap of four times the range on.

What the code does
------------------

*Ranges.* Each of these numbers is the end of a range that holds the exact one, whatever the rounding (``surpyval.utils.enclosures``), from the times as they are stored. The ranges of :math:`t` and :math:`u` over a range of :math:`z` are those of :doc:`/proofs/offsets_mixtures`.

*What is not in a range.* The level: the height of the fit is a sum in double precision, by the model's own likelihood, and so are :math:`\psi(\hat\theta)`, :math:`\psi(\theta_*)` and :math:`F_0^{-1}(p)`. What they are off by is a few parts in :math:`10^{16}` of their size. That the likelihood here is the model's is checked at the fit and at the end that was found.

*The end* is looked for on a drawing of the region's edge: at 28 offsets the rays from the best of each, 16 of them, are followed to where they leave the slice, all at once, and from the highest places Newton's steps go to the highest one. A place that is not the highest is refused by Theorem 2.

*What is left to the searches*, as if this had not been asked: the density, the hazard and the means, which are not monotone in one linear quantity; a truncation; a unit that failed between two times of which the first is before an offset of the stretch; a limited share, zeros or a known hazard ratio beside the offset; a parameter that is held; a region that reaches the first failure; more than 5,000 rows of data, for which the searches are quicker; and whatever was not shown.

References
----------

- Burridge, J. (1981). A note on maximum likelihood estimation for regression models using grouped data. *Journal of the Royal Statistical Society, Series B* 43, 41-45.
- Pratt, J. W. (1981). Concavity of the log likelihood. *Journal of the American Statistical Association* 76, 103-106.
