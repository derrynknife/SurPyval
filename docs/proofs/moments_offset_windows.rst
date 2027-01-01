:orphan:

The Moments of an Offset Weibull Seen Through Windows
=====================================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean:** every theorem of this page. :doc:`/What Is Proven` says what that
means.

.. (the end of what Lean has)

*In plain words.* A unit that came under observation late (``tl``), or that would not be in the data had it
failed later (``tr``), was seen through a window. The fit by moments (``how="MOM"``) of a Weibull with an
offset asks for the one whose ages, each given its window, have the mean, the spread and the skewness of
the data.

- **One window for all units.** If some Weibull with a shape of 1 or more has them, no other does, but for a
  shape of exactly 1 with an offset no later than the start of the window: then every offset before the window
  gives the same ages, and nothing can tell them
  apart. With shapes below 1 there can be two, and no more: one that starts before the window and one that starts in it
  (Theorems 3 and 8).
- **One late entry for all units, and no end.** Whether there is an answer, and whether there are two, can be
  read off three numbers: the spread of the time since the entry over its mean, the skewness, and the time from the entry to
  the first failure over that mean (Theorem 4).
- **One window with an end.** Ages can be spread wider, or skewed further to either side, than those of every offset Weibull
  in the window. Each of the three limits can be worked out, and ages past one have no answer (Theorems 6, 7 and 9).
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
:math:`\log(1 + w s) / \log(1 + w) \to 1`. (All that is under the mean is below a multiple of :math:`(1 + s)^{2 t + 2}`, and for the mean cube, which is used below, of
:math:`(1 + s)^{3 t + 3}`; and for all :math:`t` up to some number by the same multiple, so that :math:`t` can move as well.) For :math:`t = 1` is :math:`C = 1`. And :math:`C(w, \infty) = (1 - 2 w)^{-1/2}`, which rises from 1 to infinity.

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

One window with an end
----------------------

Let all units have the window :math:`(a, b]`, with :math:`-\infty \le a < b < \infty` but in Theorems 7 and 8, where :math:`b` can be infinite. Let :math:`a < m < b`, and write :math:`d = b - m`. For
:math:`a \le h < m` and :math:`k = (m - h) / d > 0` let :math:`P_h` be the law on :math:`(h, b]` with the density in proportion to :math:`(x - h)^{k - 1}`. Then
:math:`(x - h) / (b - h)` has the mean :math:`k / (k + 1)`, so :math:`P_h` has the mean :math:`m`, and with :math:`b - h = (k + 1) d` its variance and its skewness are

.. math::

    V_h = d^2 \frac k{k + 2} = d^2 \frac{m - h}{m - h + 2 d} , \qquad \frac{2 (1 - k)}{k + 3} \sqrt{\frac{k + 2}k} .

:math:`V_h` strictly falls as :math:`h` rises. It is above all below :math:`d^2`, so for :math:`a = -\infty` let :math:`V_a = d^2`. Let :math:`T` be the law on :math:`(a, b]` with the density in proportion to :math:`e^{c x}` and with the one :math:`c` for which its mean is :math:`m`, and :math:`V_T` its variance. (The mean
strictly rises with :math:`c`, from :math:`a` to :math:`b`. For :math:`a = -\infty` is :math:`c = 1 / d` and :math:`V_T = d^2`.)

**Theorem 6.** (How wide the ages can be spread.) *Let a Weibull with an offset* :math:`\gamma < b` *have the mean* :math:`m` *given the window, and let* :math:`V` *be its variance.*

1. *If* :math:`\gamma \ge a` *then* :math:`V < V_\gamma \le V_a`.
2. *If* :math:`\gamma \le a` *then* :math:`V < V_T` *for a shape above 1,* :math:`V = V_T` *for a shape of 1, and* :math:`V > V_T` *for one below 1.*
3. *In any case* :math:`V < \max(V_a, V_T)`. *This is* :math:`V_a` *if* :math:`m` *is before the middle of the window, and* :math:`V_T` *if it is after it. (For* :math:`a = -\infty` *the two are the same.)*

*Proof.* *Two laws* :math:`F` *and* :math:`G` *on* :math:`(s, b]` *with the same mean.* Let the slope of :math:`\log(f / g)` be above 0 and then below, or have one sign, and not be 0 throughout. Then :math:`f / g` rises and then falls, so :math:`f - g` takes turns at three
points at most, and is below 0 at the first of three. As :math:`F - G` is 0 at both ends it takes turns at two at most, and is below 0 at the first. As the means are the same it takes turns at two, by Theorem 1, and the variance of :math:`F` is below that of :math:`G`.

*1.* The Weibull is a law on :math:`(\gamma, b]`, as :math:`P_\gamma` is. With :math:`y = x - \gamma` and :math:`k = (m - \gamma) / d` the slope of the log of the ratio of their densities, times :math:`y`, is
:math:`\beta - k - c \beta y^\beta`, which strictly falls. So :math:`V < V_\gamma`.

*2.* Here both :math:`F` and :math:`T` are laws on :math:`(a, b]`, and the slope of the log of the density of :math:`F` is :math:`r(x) = (\beta - 1) / (x - \gamma) - c \beta (x - \gamma)^{\beta - 1}`. It strictly falls if :math:`\beta > 1`, strictly rises if
:math:`\beta < 1`, and is :math:`-c` if :math:`\beta = 1`, when :math:`F` is a law with the density of :math:`T` and the same mean, so :math:`F = T`. That of :math:`T` does not change. So this is the above with :math:`G = T`, or for :math:`\beta < 1` with :math:`F` and :math:`T` in each other's place.

*3.* With :math:`\gamma \ge a` it is part 1. Let :math:`\gamma < a`, so that :math:`a` is finite. For :math:`\beta > 1` it is part 2. For :math:`\beta \le 1` the law :math:`F` is compared with :math:`P_a`: with :math:`k = (m - a) / d` the slope of the log of the ratio, times :math:`x - a`, is

.. math::

    (1 - k) - (1 - \beta) \frac{x - a}{x - \gamma} - c \beta \frac{x - a}{x - \gamma} (x - \gamma)^\beta ,

which strictly falls, as :math:`(x - a) / (x - \gamma)` rises. So :math:`V < V_a`. Last, the slope of the log of the ratio of the densities of :math:`P_a` and :math:`T` is :math:`(k - 1) / (x - a) - c`. It strictly falls if :math:`k > 1`, and strictly rises if :math:`k < 1`; and for
:math:`k = 1` both laws are even. So :math:`V_a < V_T` if :math:`k > 1`, which is :math:`m - a > b - m`, and :math:`V_T < V_a` if :math:`k < 1`. :math:`\blacksquare`

**Theorem 7.** (The order of the skewness.) *Let* :math:`b \le \infty`, *and let two different laws given the window have the same mean and mean square.*

1. *If they are Weibulls with offsets* :math:`\gamma_1 < \gamma_2 \le a`, *then* :math:`\beta_1 > \beta_2 > 1` *and the mean cube of the first is below that of the second, or* :math:`\beta_1 < \beta_2 < 1` *and it is above.*
2. *If they are Weibulls with offsets* :math:`\gamma_1 < \gamma_2`, *and* :math:`\gamma_2 > a`, *and if not* :math:`\beta_1 < \beta_2 < 1`, *then the mean cube of the first is below that of the second.*
3. *If the first is a Weibull with an offset and the second is a Gumbel, whose density goes as* :math:`e^{\kappa x - \mu e^{\kappa x}}` *with* :math:`\kappa, \mu > 0`, *then the mean cube of the first is above that of the second.*

*Proof.* Let :math:`F_1, F_2` be the distribution functions, and :math:`D`, :math:`L` and :math:`N` as in the proof of Theorem 3. By Theorem 1 :math:`D` takes turns at three points at least.

*1.* Here :math:`D` is 0 at both ends of the window. So if it takes turns at three points, :math:`L` does so at four and :math:`N` at three, and the signs of the first are: :math:`D` above 0, so :math:`L` above 0, so :math:`N` below 0; or :math:`D`, :math:`L` below 0 and :math:`N` above. By Theorem 2
:math:`N` does not take turns at four, so :math:`D` does not at four either. And by part 3 of it the first is so only if :math:`\beta_1 > \beta_2 > 1`, and the second only if :math:`\beta_1 < \beta_2 < 1`. The rest is Theorem 1, 2, for the second case with the two laws in each other's place.

*2.* In the proof of Theorem 3 it was shown that if :math:`D` takes turns at four points, or at three with the first below 0 (with :math:`\gamma_2` before them), then :math:`\beta_1 < \beta_2 < 1`. So it takes turns at three, is above 0 at the first, and Theorem 1, 2 gives the order.

*3.* Let :math:`y = x - \gamma`, :math:`p = \beta - 1`, :math:`l = c \beta` and :math:`\mu' = \kappa \mu e^{\kappa \gamma}`. The slope of :math:`L` is :math:`N = p / y - l y^p - \kappa + \mu' e^{\kappa y}`, for :math:`x` after :math:`s = \max(a, \gamma)`. Let :math:`A = N e^{-\kappa y}`. Its slope times :math:`y^2 e^{\kappa y}` is, with
:math:`z = \kappa y`,

.. math::

    Q = z^2 - p (1 + z) + l y^\beta (z - p) .

For :math:`p \le 0` this is above 0. For :math:`p > 0` and :math:`z \le p` it is :math:`-p + (z - p) (z + l y^\beta) < 0`, and for :math:`z > p` it has the sign of :math:`z - p / (z - p) + l y^\beta`, which strictly rises. So :math:`A` strictly rises, or it falls and then rises. So :math:`N` takes turns
at three points at most, and is above 0 at the first of three. So :math:`L` takes turns at four at most, and is below 0 at the first of four.

If :math:`\gamma \le a` then :math:`D` is 0 at both ends. If it takes turns at :math:`j` points :math:`L` does at :math:`j + 1`, with the same sign at the first. So :math:`j = 3`, and :math:`D` is below 0 at the first. If :math:`\gamma > a` then :math:`D < 0` from :math:`a` to :math:`\gamma`, and at :math:`\gamma` too. Put :math:`\gamma` before the points at which :math:`D` takes turns, if it is
above 0 at the first, and else for those no later than :math:`\gamma` (only the first can be). So :math:`D` takes turns at :math:`j \ge 3` points from :math:`\gamma` on, and is below 0 at the first. Then :math:`L` does at :math:`j`, after :math:`\gamma`, and is above 0 at the first. If :math:`j \ge 4` it would do so at four with the first above 0. So
:math:`j = 3`, and no point was put before them. So in both cases :math:`D` takes turns at three points and no more, and is below 0 at the first. By Theorem 1, 2, with the laws in each other's place, the mean cube of the first is above. :math:`\blacksquare`

**Theorem 8.** (From the start of the window on.) *Let* :math:`b \le \infty`, *and let two Weibulls with offsets* :math:`a \le \gamma_1 < \gamma_2` *have the same mean given the window.*

1. *If* :math:`\beta_1 \le \beta_2` *the variance of the first is above that of the second.*
2. *So if the variances are the same* :math:`\beta_1 > \beta_2`, *and the mean cube of the first is below that of the second.*

*So with one window for all units there is at most one answer with an offset of* :math:`a` *or more, and with Theorem 3 there are at most two in all, unless one has the shape 1 and an offset of no more than* :math:`a`. *If there are two then one offset is before* :math:`a` *and the other is not, and
both shapes are below 1.*

*Proof.* *1. With one shape* :math:`\beta`. First, :math:`c_1 < c_2`. For :math:`b = \infty` the mean is :math:`\gamma_i + c_i^{-1 / \beta} \Gamma(1 + 1 / \beta)`. For :math:`b < \infty` the density of :math:`v = (X - \gamma_i) / (b - \gamma_i)` goes as :math:`v^{\beta - 1} e^{-\theta v^\beta}` from 0 to 1, with
:math:`\theta = \theta_i = c_i (b - \gamma_i)^\beta`, and its mean :math:`M(\theta)` strictly falls in :math:`\theta`. As :math:`b - m = (b - \gamma_i) (1 - M(\theta_i))` and :math:`b - \gamma_1 > b - \gamma_2` is :math:`M(\theta_1) > M(\theta_2)`, so :math:`\theta_1 < \theta_2` and :math:`c_1 < c_2`.

Take :math:`N` and :math:`A` of Theorem 2 with :math:`p_1 = p_2 = p`. By its proof :math:`A` strictly rises if :math:`p > 0`, and strictly falls if :math:`p < 0`; and it goes to :math:`l_2 - l_1 > 0` as :math:`y \to \infty`. So for :math:`p < 0` is :math:`N > 0` throughout, for :math:`p = 0` is :math:`N = l_2 - l_1 > 0`, and for
:math:`p > 0` is :math:`N` above 0, or below and then above. So :math:`L` rises, or falls and then rises. So it never takes turns at three points with the first below 0.

As in the proof of Theorem 3 is :math:`D > 0` at :math:`\gamma_2` and before it from :math:`\gamma_1` on. So where :math:`D` takes turns it is above 0 at the first, or it would take turns at one more with :math:`\gamma_2` before them. If it took turns at three, above 0 at the first, :math:`L` would take turns at three with the first below 0. So :math:`D` takes turns
at two points, by Theorem 1, and no more, and is above 0 at the first. By Theorem 1, 1 the variance of the first law is above.

*With* :math:`\beta_1 < \beta_2`. By Theorem 37 of the page on other measures, as in Theorem 5, the shapes for which a Weibull with the offset :math:`\gamma_1` has the mean :math:`m` are all those above some number. So there is one with the shape :math:`\beta_2`, and its variance is below that of the first law. And by the above it is
above that of the second.

*2.* Part 1 gives :math:`\beta_1 > \beta_2`, and Theorem 7, 2 the order.

*The last part.* Two answers with offsets of :math:`a` or more would have the same mean cube. By Theorem 3, 1 two with offsets of no more than :math:`a` have the shape 1, and by its part 2 two others have shapes below 1. :math:`\blacksquare`

**Theorem 9.** (Ages that no offset Weibull has.) *Let* :math:`b < \infty`, *and let a Weibull with an offset* :math:`\gamma` *have the mean* :math:`m` *and the variance* :math:`V` *given the window.*

1. *Let* :math:`V < V_a`. *Then there is one* :math:`h > a` *with* :math:`V_h = V`: :math:`h = m - k d` *with* :math:`k = 2 V / (d^2 - V)`. *If* :math:`\gamma \ge a`, *or* :math:`\beta \ge 1`, *then* :math:`\gamma < h` *and the skewness is below that of* :math:`P_h`.
2. *Let* :math:`\gamma \le a`. *If a law on* :math:`(a, b]` *with a density in proportion to* :math:`(x - h)^{-q}` *has this mean and variance, with* :math:`q \ne 0` *and with* :math:`h < a`, *or* :math:`h = a` *and* :math:`q < 1`, *the skewness is below that of this law.*

*So with one window for all units, the mean* :math:`m`, *the variance* :math:`V` *and the skewness* :math:`g` *of the ages have no answer in each of these cases:*

- :math:`V \ge \max(V_a, V_T)`;
- :math:`V < V_T`, *and* :math:`g` *is no more than the skewness of a Gumbel with this mean and variance given the window;*
- :math:`V > V_T`, *and* :math:`g` *is below the skewness of the Weibull with the offset* :math:`a` *that has this mean and variance;*
- :math:`g` *is no less than each of these: if* :math:`V < V_a`, *the skewness of* :math:`P_h`, *or that of the Weibull with the offset* :math:`x_{(1)}` *and this mean and variance, if there is one (either will do); and if* :math:`V_a \le V < V_T` *or* :math:`V_T < V < V_a`, *that of a law of part 2 that has this mean and variance.*

*And there is at most one answer if* :math:`V < V_T`. *If* :math:`V > V_T` *there is none with an offset of no more than* :math:`a` *if* :math:`g` *is no less than the skewness of a law of part 2 with this mean and variance, and none with an offset of* :math:`a` *or more if* :math:`g` *is no less than one of the
two numbers named for* :math:`V < V_a`.

*Proof.* *1.* :math:`V_h` strictly falls in :math:`h` from :math:`V_a` to 0, and :math:`k / (k + 2) = V / d^2` gives :math:`k`. If :math:`\gamma \ge a` then :math:`V < V_\gamma` by Theorem 6, so :math:`\gamma < h`; else :math:`\gamma < a < h`. Compare the Weibull, as the law 1, with :math:`P_h`, as the law 2: the slope of the log of the ratio of their densities
after :math:`h` is :math:`N` of Theorem 2 with :math:`\gamma_2 = h`, :math:`p_2 = k - 1` and :math:`l_2 = 0`. With :math:`t = y / (y + g)` as there

.. math::

    Q = p_2 (1 + p_1 t) - p_1 (1 + p_1) t^2 = (1 + p_1 t) \left( p_2 - p_1 (1 + p_1) \frac{t^2}{1 + p_1 t} \right) ,

and :math:`t^2 / (1 + p_1 t)` strictly rises. If :math:`p_1 \ge 0` the last factor falls, or does not change, so :math:`A` rises and then falls, or goes one way: it never takes turns at three points with the first above 0. If :math:`p_1 < 0` then :math:`\gamma \ge a`. The density of the Weibull given the window goes as that of the power law with
:math:`(x - \gamma)^{\beta - 1}` times :math:`e^{-c (x - \gamma)^\beta}`, which falls; so its mean :math:`m` is below that of this power law, and :math:`\beta > (m - \gamma) / d > (m - h) / d = k`. So :math:`p_2 < p_1 < 0`. The last factor rises, and at :math:`t = 1` it is :math:`p_2 - p_1 < 0`. So :math:`Q < 0`, and :math:`A` strictly falls. So in no case does :math:`N` take
turns at three points with the first above 0. In the proof of Theorem 3 it was shown that :math:`N` does so if :math:`D` takes turns at four points, or at three with the first below 0. So it takes turns at three, is above 0 at the first, and by Theorem 1, 2 the mean cube of the Weibull is below.

*2.* Both laws are on all of :math:`(a, b]`, and :math:`D` is 0 at both ends. With :math:`y = x - \gamma` and :math:`g' = \gamma - h` the slope of the log of the ratio of the densities, times :math:`y`, is

.. math::

    \varphi(y) = p - l y^\beta + \frac{q \, y}{y + g'} , \qquad y + g' = x - h > 0 .

It is not 0 throughout. The ages of the law with :math:`q` have a density whose log has a slope :math:`-q / (x - h)` that rises if :math:`q > 0` and falls if :math:`q < 0`, so by the proof of Theorem 6 :math:`V > V_T` in the first case and :math:`V < V_T` in the second. So by Theorem 6, 2 is :math:`\beta < 1` if :math:`q > 0` and :math:`\beta > 1` if :math:`q < 0`. If :math:`q g' \le 0` then :math:`\varphi` strictly
falls. Else its slope is :math:`\frac{q g'}{(y + g')^2} - l \beta y^{\beta - 1}`, with :math:`q g' > 0`. For :math:`q < 0` both of its terms fall, so :math:`\varphi` rises and then falls. For :math:`q > 0` it has the sign of

.. math::

    \log \frac{q g'}{l \beta} + (1 - \beta) \log y - 2 \log (y + g') ,

which rises and then falls, and is below 0 next to :math:`y = 0`. So :math:`\varphi` falls, rises and falls, from :math:`p < 0` at :math:`y = 0`. So in each case :math:`\varphi` takes turns at three points at most, and is below 0 at the first of three. So :math:`D`, as it takes turns at three by Theorem 1, does so at no more, and is above 0 at the first. By Theorem 1, 2 the mean cube of the
Weibull is below.

*The list.* The first is Theorem 6, 3, and the second Theorem 7, 3. In the third :math:`\gamma \le a` goes with :math:`\beta < 1` by Theorem 6, 2, and Theorem 7, 1 says that the mean cube is no less than that with the offset :math:`a`; for :math:`\gamma > a` Theorem 8, 2 does. For the last let there be an answer, with the offset :math:`\gamma < x_{(1)}`. If :math:`\gamma \ge a` or :math:`\beta \ge 1`, and
:math:`V < V_a`, its skewness is below that of :math:`P_h` by part 1; and below that of the Weibull with the offset :math:`x_{(1)}`, if that has the mean and the variance, by Theorem 7, 2, as :math:`\beta_1 < \beta_2 < 1` is ruled out by Theorem 8, 2 for :math:`\gamma \ge a`, and by :math:`\beta \ge 1` else. If :math:`\gamma \ge a` then :math:`V < V_a`, by Theorem 6, 1. What is left is :math:`\gamma < a` with :math:`\beta < 1`, so that :math:`V_T < V < V_a` by Theorem 6, or
with :math:`\beta \ge 1` and :math:`V_a \le V \le V_T`. With :math:`\beta = 1` the law is :math:`T` with :math:`c < 0`, so its mean is before the middle of the window and :math:`V = V_T < V_a`, which is not
left. So it is part 2.

*How many.* By Theorem 8 two answers have both shapes below 1 and one offset before :math:`a`, or one has the shape 1 and an offset of no more than :math:`a`. By Theorem 6, 2 is :math:`V \ge V_T` in both. If :math:`V > V_T` an answer with :math:`\gamma \le a` has a shape below 1, so part 2 bounds its skewness; and one with
:math:`\gamma \ge a` was bounded above. :math:`\blacksquare`

*What the package does.* With one late entry for all units it reads off Theorem 4 whether there is an answer, and looks for that before the entry between two offsets with the skewness on either side, by Theorem 5; that after it is the one of Theorem 4, 4. With another single
window it does the same up to the start of the window, and, if what it found has a shape below 1 or if it found none, from there on, where the skewness rises by Theorem 8. If none is found it says that there is none where Theorem 9 does. With more than one window it looks along all offsets, to a million standard deviations before the mean: at the starts of the windows, or at six of them if there are more, at some offsets
between each two, and where the skewness turns next to that of the ages. An answer is taken if its mean, spread and skewness are those of the ages to :math:`10^{-6}` standard deviations. If there is more than one the fit gives the one with the highest likelihood, and names the others. Ages with the
moments of an Exponential, where no offset can be told, are refused.

**Not proven:** with more than one window, how many answers there can be, and that the look finds them all. With one window that has an end, that there is an answer wherever Theorem 9 does not say that there is none (so it was in each of the samples tried), and that there is a Gumbel, a Weibull with the offset :math:`a` and a law of its part 2 for each mean and variance that its list is used for (without one the package says nothing by that line of it).
