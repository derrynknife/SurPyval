:orphan:

The Moments of an Offset Weibull Seen Through Windows
=====================================================

*In plain words.* A unit that came under observation late (``tl``), or that would not be in the data had it
failed later (``tr``), was seen through a window. The fit by moments (``how="MOM"``) of a Weibull with an
offset asks for the one whose ages, each given its window, have the mean, the spread and the skewness of
the data.

- **One window for all units.** If some Weibull with a shape of 1 or more has them, no other does, but for a
  shape of exactly 1: then every offset before the window gives the same ages, and nothing can tell them
  apart. With shapes below 1 there can be two: one that starts before the window and one that starts in it
  (Theorem 3).
- **One late entry for all units, and no end.** Whether there is an answer, and whether there are two, can be
  read off three numbers: the spread of the time since the entry over its mean, the skewness, and the age of
  the first failure (Theorem 4).
- **Windows of their own.** With each offset goes one Weibull with the mean and the spread, at most, if the windows
  have an order in which starts and ends both rise. The answers are where its skewness is that of the ages (Theorem 5). How many
  there can be is **not proven**.

The units :math:`i = 1, \dots, n` failed at the ages :math:`x_i`, which are not all the same, and :math:`x_{(1)}` is the
first of them. Unit :math:`i` was seen through the window :math:`(a_i, b_i]`, with :math:`-\infty \le a_i < x_i \le b_i \le \infty`. The
*members* are the Weibulls with an offset :math:`\gamma < x_{(1)}`, a scale :math:`\alpha > 0` and a shape
:math:`\beta > 0`: the hazard up to :math:`x > \gamma` is :math:`H(x) = c (x - \gamma)^\beta` with :math:`c = \alpha^{-\beta}`,
and 0 before. Given its window the age :math:`X` of unit :math:`i` has the distribution function

.. math::

    F_i(x) = \frac{1 - e^{-\{H(x) - H(a_i)\}}}{1 - e^{-\{H(b_i) - H(a_i)\}}} , \qquad a_i \le x \le b_i ,

with :math:`H(-\infty) = 0` and :math:`H(\infty) = \infty`. The denominator is above 0, as :math:`b_i \ge x_i > \gamma` and :math:`b_i > a_i`. An *answer* is a member with

.. math::

    \sum_i x_i^k = \sum_i E_i X^k , \qquad k = 1, 2, 3 .

A function *takes turns* at :math:`k` points :math:`z_1 < \dots < z_k` if it is not 0 at any of them and its sign at each is the other one than at the
last. If :math:`f` has a slope and takes turns at :math:`k` points, the slope takes turns at :math:`k - 1`: one between each
two. And if :math:`f` is 0 at a place before the first of them, or tends to 0 there, the slope has the sign of :math:`f(z_1)` somewhere before :math:`z_1`; likewise after the last,
with the other sign than :math:`f(z_k)`. This is the mean value theorem.

"The page on other measures" is ``proofs/other_measures``.


Two laws with the same moments
------------------------------

**Theorem 1.** *Let* :math:`F \ne G` *be two continuous distribution functions, of laws with a finite third moment, and* :math:`D = F - G`.

1. *If the means are the same,* :math:`D` *takes turns at two points. If it does not at three, and is first above 0 and then below, the mean square of*
   :math:`F` *is above that of* :math:`G`.
2. *If the means and the mean squares are the same it takes turns at three points. If it does not at four, and is first above 0, then below, and then above 0 again, the mean cube of* :math:`F` *is
   below that of* :math:`G`.
3. *If the mean cubes are the same too it takes turns at four points.*

*Proof.* For a function :math:`h` with a slope that grows no faster than :math:`x^2`, :math:`E_F h - E_G h = -\int h'(x) D(x) \, dx`, by parts: :math:`x^3 D(x)` goes to 0
at both ends as the third moments are finite. So if the means are the same :math:`\int D = 0`, and if the mean squares are :math:`\int x D = 0`, and so on. Let :math:`D` take turns at :math:`k`
points and at no more. Then there are :math:`u_1 \le \dots \le u_{k - 1}` such that :math:`D` has no sign but one before :math:`u_1`, none but the other
from :math:`u_1` to :math:`u_2`, and so on: let :math:`u_1` be the last number before which it has only the first sign, and go on from there. So
:math:`p(x) D(x)` with :math:`p(x) = (x - u_1) \dots (x - u_{k - 1})` has one sign, or is 0. It is continuous and not 0 throughout, so
:math:`\int p D \ne 0`. If the first :math:`k` moments were the same this would be 0, as :math:`p` has the degree :math:`k - 1`. That gives the number of turns in each part. With
:math:`k = 2` and :math:`D` above 0 first, :math:`(x - u_1) D \le 0`, so the mean square of :math:`F` less that of :math:`G`, which is
:math:`-2 \int (x - u_1) D`, is above 0. With :math:`k = 3`, :math:`p D \ge 0`, and the mean cube of :math:`F` less that of :math:`G` is :math:`-3 \int p D < 0`. :math:`\blacksquare`


Two offset Weibulls in one window
---------------------------------

**Theorem 2.** *Let* :math:`\gamma_1 \le \gamma_2` *and* :math:`\beta_i, c_i > 0`, *and for* :math:`x > \gamma_2`

.. math::

    N(x) = r_1(x) - r_2(x) , \qquad r_i(x) = \frac{\beta_i - 1}{x - \gamma_i} - c_i \beta_i (x - \gamma_i)^{\beta_i - 1} .

*(This* :math:`r_i` *is the slope of the log of the density* :math:`c_i \beta_i (x - \gamma_i)^{\beta_i - 1} e^{-c_i (x - \gamma_i)^{\beta_i}}`.)

1. :math:`N` *is 0 throughout only if* :math:`\beta_1 = \beta_2` *and* :math:`c_1 = c_2`, *and* :math:`\gamma_1 = \gamma_2` *or* :math:`\beta_1 = 1`. *Else it is not 0 on any stretch.*
2. :math:`N` *never takes turns at four points.*
3. *Let* :math:`\gamma_1 < \gamma_2`. *If* :math:`N` *takes turns at three points, then* :math:`\beta_1 > \beta_2 > 1`, *and it is below 0 at the first of them, or*
   :math:`\beta_1 < \beta_2 < 1`, *and it is above 0 at the first.*

*Proof.* *With* :math:`\gamma_1 < \gamma_2`. Write :math:`g = \gamma_2 - \gamma_1`, :math:`y = x - \gamma_2`, :math:`p_i = \beta_i - 1 > -1`, :math:`l_i = c_i \beta_i > 0` and :math:`t = y / (y + g)`, which rises from 0 to
1 with :math:`y`. Let :math:`A = N (y + g)^{-p_1}`, which has the sign of :math:`N`:

.. math::

    A = p_1 (y + g)^{-\beta_1} - \frac{p_2}{y} (y + g)^{-p_1} - l_1 + l_2 y^{p_2} (y + g)^{-p_1} .

Its slope times :math:`y^2 (y + g)^{p_1} > 0` is

.. math::

    Q = p_2 + p_1 p_2 t - p_1 \beta_1 t^2 + l_2 y^{\beta_2} (p_2 - p_1 t) = (p_2 - p_1 t) \left( 1 + p_1 t + l_2 y^{\beta_2} \right) + p_1 t (1 - t) .

Write :math:`q = 1 + p_1 t + l_2 y^{\beta_2}`, which is above :math:`1 + p_1 t > 0`.

- :math:`p_1, p_2 > 0`. Where :math:`p_2 \ge p_1 t` is :math:`Q > 0`. Where not, divide by :math:`t`: :math:`Q / t = -(p_1 - p_2 / t) q + p_1 (1 - t)`, which strictly falls, as :math:`p_1 - p_2 / t` and :math:`q` are above 0
  and rise. So :math:`Q` is above 0, or, if :math:`p_1 > p_2`, above 0 and then below.
- :math:`p_1 > 0 \ge p_2`. Here :math:`p_2 - p_1 t < 0` and :math:`q > 1 + p_1 t`, so :math:`Q < (p_2 - p_1 t)(1 + p_1 t) + p_1 t (1 - t) = p_2 (1 + p_1 t) - p_1 (1 + p_1) t^2 < 0`.
- :math:`p_1 \le 0 \le p_2`, *not both 0*. Here :math:`p_2 - p_1 t > 0`, so :math:`Q > p_2 (1 + p_1 t) - p_1 (1 + p_1) t^2 \ge 0`, by the same sum.
- :math:`p_1 = p_2 = 0`. Then :math:`Q = 0` and :math:`N = l_2 - l_1`.
- :math:`p_1 = 0 > p_2`. Then :math:`Q = p_2 q < 0`.
- :math:`p_1, p_2 < 0`. Where :math:`p_2 - p_1 t \le 0` is :math:`Q < 0`, as its last term is. Where not, :math:`p_2 / t - p_1` is above 0 and rises, and

  .. math::

      \frac Qt = \left( \frac{p_2}t - p_1 \right) l_2 y^{\beta_2} + \frac{p_2}t - p_1 (1 + p_1) t + p_1 p_2 ,

  where the first term rises and so do the others, as :math:`p_2 < 0` and :math:`p_1 (1 + p_1) < 0`. That :math:`p_2 - p_1 t` gets above 0 at all takes :math:`p_1 < p_2`. So :math:`Q` is below 0, or, if :math:`p_1 < p_2`, below 0 and then above.

So :math:`A` is a constant, if both shapes are 1; or it strictly rises, or strictly falls; or it rises and then falls, which takes :math:`\beta_1 > \beta_2 > 1`; or it falls and then rises, which
takes :math:`\beta_1 < \beta_2 < 1`. It takes turns at three points at most, and at three only in the last two cases, with the signs of part 3. If it is not a constant it is 0 at two places at most.

*With* :math:`\gamma_1 = \gamma_2` is :math:`y N = \beta_1 - \beta_2 - l_1 y^{\beta_1} + l_2 y^{\beta_2}`. If :math:`\beta_1 = \beta_2` this is :math:`(l_2 - l_1) y^{\beta_1}`, which has one sign, or is 0. If not, its slope
:math:`y^{\beta_1 - 1} (-l_1 \beta_1 + l_2 \beta_2 y^{\beta_2 - \beta_1})` is 0 once, so :math:`y N` turns once and takes turns at three points at most. :math:`\blacksquare`

**Theorem 3.** (One window for all units.) *Let* :math:`-\infty \le a < b \le \infty`, *and let two Weibulls with offsets* :math:`\gamma_1 \le \gamma_2 < b` *have the same mean, mean square and mean cube given the window*
:math:`(a, b]`. *Let them be different.*

1. *If* :math:`\gamma_2 \le a` *both have the shape 1 and the same scale.*
2. *In any case that is so, with* :math:`\gamma_2 \le a`, *or both shapes are below 1, and* :math:`\gamma_1 < \gamma_2`.
3. *If* :math:`b = \infty` *then* :math:`\gamma_1 < a`.

*So with one window for all units an answer whose shape is above 1, or is 1 with an offset after* :math:`a`, *is the only one. If one has the shape 1 and an offset of no more than* :math:`a`, *the answers are all the Weibulls with this shape and scale
and such an offset. And if there are neither, there is at most one with an offset of no more than* :math:`a`, *and with* :math:`b = \infty` *at most one with a larger offset.*

*Proof.* Let :math:`F_1` and :math:`F_2` be the distribution functions given the window, and :math:`D = F_1 - F_2`, which is continuous, and 0 at the
end :math:`b`, or goes to 0. The law :math:`i` begins at :math:`s_i = \max(a, \gamma_i)`, so that :math:`s_1 \le s_2`. After :math:`s_2` both have a density, :math:`f_1` and :math:`f_2`, above 0, and
:math:`D' = f_1 - f_2` has the sign of :math:`L = \log (f_1 / f_2)`, the slope of which is :math:`N` of Theorem 2.

*If* :math:`s_1 = s_2`, :math:`D` goes to 0 there as well. Let :math:`F_1 \ne F_2`. By Theorem 1 :math:`D` takes turns at four points, which lie after
:math:`s_2`. So :math:`D'` takes turns at five, one before the first of them and one after the last, and so does :math:`L`, and :math:`N` at four. By Theorem 2 it does not. So
:math:`F_1 = F_2`. Then :math:`N` is 0 throughout, and by Theorem 2, 1 the shapes and the scales are the same, and the offsets too or the shape is 1. As the two are different it is 1 and :math:`\gamma_1 < \gamma_2`, which with
:math:`s_1 = s_2` gives :math:`\gamma_2 \le a`. This is part 1, for which :math:`s_1 = s_2 = a`, and that of part 2 in which :math:`s_1 = s_2`.

*If* :math:`s_1 < s_2` then :math:`s_2 = \gamma_2 > a` and :math:`\gamma_1 < \gamma_2`. From :math:`s_1` to :math:`\gamma_2` is :math:`F_2 = 0 < F_1`, so :math:`D > 0`, at :math:`\gamma_2` too. So
:math:`F_1 \ne F_2`, and :math:`D` takes turns at four points, by Theorem 1. Those at which it is below 0 lie after :math:`\gamma_2`. If it is above 0 at the first, take :math:`\gamma_2` for that one if it is no
later than :math:`\gamma_2`. Then :math:`D'` is below 0 somewhere between the first and the second, and takes turns from there on at four points, one of them after the last. If it is below 0 at the first, :math:`D'` is below 0 somewhere between :math:`\gamma_2` and that, and then takes turns at four points
too. So :math:`L` takes turns at four points, after :math:`\gamma_2`, with the first below 0, and :math:`N` at three, with the first above 0. By Theorem 2, 3 is :math:`\beta_1 < \beta_2 < 1`.

*3.* Let :math:`b = \infty` and :math:`\gamma_1 \ge a`. If :math:`\gamma_1 = \gamma_2`, part 1 or 2 says that they are not different. If not, :math:`s_1 < s_2`. The window cuts nothing off, so the age is :math:`Q_i(S) = \gamma_i + \alpha_i S^{1 / \beta_i}` with :math:`S` the hazard at failure,
an Exponential of the mean 1. The slope of :math:`Q_1 - Q_2` has the sign of :math:`\log \frac{\alpha_1 \beta_2}{\alpha_2 \beta_1} + (\frac 1{\beta_1} - \frac 1{\beta_2}) \log s`, which changes once at most. So :math:`Q_1 - Q_2` takes turns at three points at most. But :math:`D` takes turns at four, as above. At one of these, :math:`x > \gamma_2`, let :math:`s` be the
hazard of the second law, :math:`x = Q_2(s)`. Then :math:`D(x) > 0` says that the hazard of the first is above :math:`s`, and so :math:`Q_1(s) < x = Q_2(s)`, and :math:`D(x) < 0` the other way round. And
if the first of the four is no later than :math:`\gamma_2`, :math:`Q_1 - Q_2` is below 0 next to :math:`s = 0`, where it goes to :math:`\gamma_1 - \gamma_2`. These :math:`s` are in the order of the :math:`x`, so that :math:`Q_1 - Q_2` takes turns at four points. That cannot be.

*The last part.* All units have the same law given the window, so two answers are two Weibulls with the same three moments. An Exponential with an offset of no more than :math:`a` has the same law given the window whatever the offset is: :math:`H(x) - H(a) = c (x - a)`. :math:`\blacksquare`


One late entry
--------------

Let every unit be seen through :math:`(a, \infty)` with a finite :math:`a`. Let :math:`m`, :math:`v` and :math:`g` be the mean, the variance and the skewness of the
ages, and :math:`r = \sqrt v / (m - a)`: the standard deviation of the time since the entry over its mean. Let :math:`S` be an Exponential of the mean 1. For :math:`t > 0` let :math:`W(t)` be the standard deviation of :math:`S^t` over its mean, and
:math:`K(t)` its skewness: those of a Weibull with the shape :math:`1 / t`. Both strictly rise: :math:`W` from 0 to infinity, and :math:`K` from -1.1395 (a Gumbel's) to infinity (Theorem 5 of the page on other measures). So there is one :math:`t_r` with
:math:`W(t_r) = r`, and it is 1 for :math:`r = 1`. Let :math:`K_r = K(t_r)`. Let

- :math:`G_r`, for :math:`r < 1`, be the skewness of :math:`\log(1 + w S)` with the one :math:`w > 0` for which its standard deviation is :math:`r` times its mean (a Gompertz law: a Gumbel seen from some age on);
- :math:`P_r`, for :math:`r > 1`, be the skewness of :math:`e^{w S} - 1` with :math:`w = (r^2 - 1) / (2 r^2)`, whose standard deviation is :math:`r` times its mean (a Lomax law): with :math:`\lambda = 1 / w` it is :math:`\frac{2 (1 + \lambda)}{\lambda - 3} \sqrt{\frac{\lambda - 2}{\lambda}}` for :math:`\lambda > 3`, and infinite else.

**Theorem 4.** (One late entry.) *Leave aside that an offset has to be below the first failure.*

1. *Let* :math:`r < 1`. *Then* :math:`G_r < K_r`, *and some Weibull with an offset before* :math:`a` *has the three moments of the ages if and only if* :math:`G_r < g < K_r`. *Its shape is above 1.*
2. *Let* :math:`r > 1`. *Then* :math:`K_r < P_r`, *and there is one before* :math:`a` *if and only if* :math:`K_r < g < P_r`. *Its shape is below 1.*
3. *Let* :math:`r = 1`. *There is one before* :math:`a` *if and only if* :math:`g = 2`, *and then it is an Exponential, with any such offset.*
4. *There is one that starts at* :math:`a` *or later if and only if* :math:`g \ge K_r`, *and then just one. Its shape is* :math:`1 / t` *with* :math:`K(t) = g`, *and its offset* :math:`m - \sqrt v / W(t)`, *which is* :math:`a` *for* :math:`g = K_r`.

*In 1 and 2 it is the only one before* :math:`a`, *by Theorem 3, and as* :math:`a < x_{(1)}` *it is an answer. That of 4 is one if its offset is below* :math:`x_{(1)}`. *So for* :math:`r < 1` *there is an answer if* :math:`G_r < g \le K_r`, *none if* :math:`g \le G_r`, *and for*
:math:`r > 1` *none if* :math:`g < K_r`, *and two if* :math:`K_r < g < P_r` *and the offset of 4 is below the first failure.*

*Proof.* *The laws.* For an offset before :math:`a` the time since the entry is

.. math::

    X - a = A \, R_{w, t}(S) , \qquad R_{w, t}(s) = (1 + w s)^t - 1 , \qquad A = a - \gamma , \quad w = (\alpha / A)^\beta , \quad t = 1 / \beta ,

as :math:`H(X) = H(a) + S`; and each :math:`A, w, t > 0` is such a law. Let also :math:`R_{\infty, t} = s^t`, which is an offset at :math:`a`, :math:`R_{w, 0} = \log (1 + w s)` and :math:`R_{w, \infty} = e^{w s} - 1`, the last with :math:`w < \frac 12` so that it has a
mean square. All are 0 at :math:`s = 0` and rise strictly.

*Two of them.* Let :math:`Q_1 = A_1 R_1` and :math:`Q_2 = A_2 R_2` be two such functions. The slope of the log of the slope of :math:`R` is :math:`(t - 1) w / (1 + w s)`, or :math:`(t - 1) / s`, :math:`-w / (1 + w s)` or :math:`w`. The difference of two of these, times what is
under the lines, is linear in :math:`s`, so it changes its sign once at most, or is 0 throughout. So :math:`\log Q_1' - \log Q_2'` takes turns at three points at most, and so does :math:`Q_1' - Q_2'`; and so does :math:`Q_1 - Q_2`, as it is 0 at
:math:`s = 0`. Where :math:`Q_1(s) < Q_2(s)` the distribution function of the first law is above that of the second at the ages between them, and the other way round; and where the distribution functions take turns so do :math:`Q_1` and :math:`Q_2`, in the same order. So for two with the same mean and mean square, if they
are not the same law, :math:`Q_1 - Q_2` takes turns at three points, by Theorem 1, and at no more. Let :math:`t_1 < t_2`. Then :math:`Q_1 - Q_2` is below 0 for large :math:`s`, so its signs are below, above and below 0, those of :math:`F_1 - F_2` are above, below and above, and the mean cube of the first is below
that of the second. So *with the mean and the standard deviation held the skewness strictly rises with* :math:`t`, *from 0 to infinity with both ends.* (If the second has no finite mean cube, as :math:`R_{w, \infty}` with :math:`w \ge \frac 13`, it is infinite.)

*One* :math:`t`. Let :math:`t \ne 1` be held, in :math:`[0, \infty)`, and :math:`w_1 < w_2 \le \infty` (below :math:`\infty` for :math:`t = 0`). The difference of the slopes above is :math:`(t - 1)` times one that is below 0. So :math:`\log Q_1' - \log Q_2'` strictly rises or strictly falls, and with the same mean :math:`Q_1 - Q_2` takes turns at two points and no more: for :math:`t > 1` first above
0 and then below. So :math:`F_1 - F_2` is first below and then above, and the mean square of the first is below that of the second. So :math:`C(w, t)`, the standard deviation of :math:`R_{w, t}(S)` over its mean, strictly rises with
:math:`w` for :math:`t > 1`, and for :math:`t < 1` it strictly falls. As :math:`w \to 0` :math:`R_{w, t} / (t w) \to s` (for :math:`t = 0`: :math:`R_{w, 0} / w \to s`), and :math:`C \to 1`. As :math:`w \to \infty`, for :math:`t > 0`, :math:`w^{-t} R_{w, t} \to s^t` and :math:`C \to W(t)`; and for :math:`t = 0` :math:`C \to 0`, as
:math:`\log(1 + w s) / \log(1 + w) \to 1`. (All that is under the mean is below a multiple of :math:`(1 + s)^{2 t + 2}`.) For :math:`t = 1` is :math:`C = 1`. And :math:`C(w, \infty) = (1 - 2 w)^{-1/2}`, which rises from 1 to infinity.

So for :math:`r < 1` just the :math:`t` with :math:`W(t) < r`, which are those below :math:`t_r`, have a :math:`w = w(t)` with :math:`C(w, t) = r`, and one each. For :math:`r > 1` they are those above :math:`t_r`. For :math:`r = 1` it is :math:`t = 1` alone, with any :math:`w`: that is part 3, as
the skewness of :math:`S` is 2. With :math:`w` and :math:`t` the mean gives :math:`A > 0`.

*The skewness.* Let :math:`k(t)` be that of :math:`R_{w(t), t}(S)`. It strictly rises with :math:`t`. It is continuous: :math:`C` is, and it goes one way in :math:`w`, so :math:`w(t)` is, and the first three moments of :math:`R_{w, t}(S)` are in both. It is left to find its limits. Take a sequence of :math:`t` on which :math:`w(t)` has a limit :math:`w_0` in
:math:`[0, \infty]`.

- :math:`t \to t_r`. If :math:`0 < w_0 < \infty` then :math:`C(w_0, t_r) = r = W(t_r)`, which the strict rise, or fall, towards :math:`W(t_r)` rules out. If :math:`w_0 = 0` then :math:`C \to 1 \ne r`. So :math:`w_0 = \infty`, and :math:`k \to K_r`.
- :math:`r < 1` *and* :math:`t \to 0`. If :math:`0 < w_0 < \infty` then :math:`R_{w, t} / t \to \log(1 + w_0 s)`, so :math:`w_0` is the :math:`w` of :math:`G_r`, and :math:`k \to G_r`. If :math:`w_0 = 0` then :math:`C \to 1`. If :math:`w_0 = \infty` then :math:`R_{w, t}(s) / R_{w, t}(1) \to 1` for each :math:`s > 0`: with
  :math:`l = \log(1 + w)` and :math:`q = \log(1 + w s) / l \to 1` it is :math:`(e^{t l q} - 1) / (e^{t l} - 1)`, and :math:`t l (q - 1) = t \log \frac{1 + w s}{1 + w} \to 0`. And it is at most :math:`\max(1, s)`, as :math:`R` is concave for :math:`t \le 1`. So :math:`C \to 0`. Neither is :math:`r`.
- :math:`r > 1` *and* :math:`t \to \infty`. For a held :math:`\omega < \frac 12` is :math:`R_{\omega / t, t} \to e^{\omega s} - 1` from below, and :math:`C(\omega / t, t) \to (1 - 2 \omega)^{-1/2}`. As :math:`C` rises with :math:`w`, :math:`t \, w(t)` goes to the :math:`\omega` for which this is :math:`r`. So the mean and the mean square go to those
  of :math:`e^{\omega S} - 1`, and the mean cube to its, or to infinity if that is infinite, by Fatou's lemma. So :math:`k \to P_r`.

As :math:`k` is continuous and strictly rises it takes just the values between its limits: :math:`G_r` and :math:`K_r` for :math:`r < 1`, and :math:`K_r` and :math:`P_r` for :math:`r > 1`. These are parts 1 and 2; the shape is :math:`1 / t`, and :math:`t_r < 1` for :math:`r < 1`.

*4.* An offset of :math:`a` or more leaves the law as it is without a window. The skewness gives :math:`t`, the standard deviation the scale, and the mean the offset :math:`\gamma = m - \sqrt v / W(t)`. That is at least :math:`a` if and only if :math:`W(t) \ge r`, that is, :math:`t \ge t_r`, or :math:`g \ge K_r`. :math:`\blacksquare`


Windows of their own
--------------------

**Theorem 5.** (Along the offsets.) *Let the windows have an order in which their starts and their ends both rise, or stay.*

1. *For each* :math:`\gamma` *at most one Weibull with this offset has the mean and the mean square of the ages,* :math:`\sum_i x_i^k = \sum_i E_i X^k` *for* :math:`k = 1, 2`. *Where there is one, let* :math:`T(\gamma)` *be its* :math:`\sum_i E_i X^3`. *The answers are the*
   :math:`\gamma < x_{(1)}` *with* :math:`T(\gamma) = \sum_i x_i^3`.
2. *Where there is one at an offset* :math:`\gamma < x_{(1)}` *there is one at all offsets near it, and* :math:`T` *is continuous there. So if there is one at each offset from one to another, and* :math:`T` *is above* :math:`\sum_i x_i^3` *at the one and below it at the other, there is an answer between them.*
3. *If all units have one window* :math:`(a, b]` *with a finite* :math:`a`, *then on a stretch of offsets of no more than* :math:`a` *at each of which there is one, none of them with the shape 1,* :math:`T` *strictly rises or strictly falls.*

*And for any windows, if an answer has the shape 1 and an offset of no more than each* :math:`a_i`, *every Weibull with this shape and scale and such an offset is an answer.*

*Proof.* *1.* The ages :math:`x_i - \gamma > 0` were seen through the windows from :math:`\max(a_i - \gamma, 0)` to :math:`b_i - \gamma`, which have the same order. So it is Theorem 37 of the page on other measures.

*2.* By that theorem, for each offset the shapes for which some scale gives the mean are all those above some number, and with this scale the mean square strictly falls in the shape. The moments are continuous in the offset, the scale and the shape, and the mean strictly falls in :math:`c`. So that scale is continuous in
the offset and the shape, where there is one, and there is one at all offsets and shapes near such. Let :math:`\beta` be the shape of the one at :math:`\gamma`, and :math:`\varepsilon > 0` small. At :math:`\gamma` the mean square is above :math:`\sum x_i^2` with :math:`\beta - \varepsilon` and below it with :math:`\beta + \varepsilon`. So it is at the
offsets near :math:`\gamma`, which so have one with a shape between the two. So the shape is continuous, the scale is, and :math:`T` is.

*3.* :math:`T` is continuous, by 2. If it had a value twice, two different Weibulls with offsets of no more than :math:`a` would have the same three moments in the window, and by Theorem 3, 1 both would have the shape 1.

*The last part.* Given its window the law of each age does not depend on the offset, as in Theorem 3. :math:`\blacksquare`

*What the package does.* With one late entry for all units it reads off Theorem 4 whether there is an answer, and looks for that before the entry between two offsets with the skewness on either side, by Theorem 5; that after it is the one of Theorem 4, 4. With another single
window it does the same up to the start of the window, and looks along the offsets after it if what it found has a shape below 1, or if it found none. With more than one window it looks along all offsets, to a million standard deviations before the mean: at the starts of the windows, at some offsets
between each two, and where the skewness turns next to that of the ages. An answer is taken if its mean, spread and skewness are those of the ages to :math:`10^{-6}` standard deviations. If there is more than one the fit gives the one with the highest likelihood, and names the others. Ages with the
moments of an Exponential, where no offset can be told, are refused.

**Not proven:** how many answers there can be with more than one window, or with one that has an end and shapes below 1, and that the look finds them all.
