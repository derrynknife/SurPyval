The end of a climb: regressions
-------------------------------

The best flat law of a regression is found by a climb, which ends at a point
:math:`k_0`, not at the top itself. What can be said from there?

Let :math:`f(k) = \sum_i n_i \varphi_i(x_i' k)`, every :math:`\varphi_i` concave,
:math:`s` the slope of :math:`f` at :math:`k_0` and :math:`B`, regular, minus its second
slope there. Put :math:`\lambda^2 = s' B^{-1} s`. For a direction :math:`d` write
:math:`\delta_i = x_i' d`, so that :math:`|\delta_i| \le (x_i' B^{-1} x_i)^{1/2} (d' B
d)^{1/2}`.

**Lemma E1.** *Let there be* :math:`c_i \ge 0` *with*

.. math::

    |\varphi_i''(x_i' k_0 + \delta)| \ge e^{-c_i |\delta|} |\varphi_i''(x_i' k_0)|
    \quad \text{where } c_i |\delta| \le \log 2 ,

*and* :math:`A = \lambda \max_i c_i (x_i' B^{-1} x_i)^{1/2} \le 1/2`. *Then* :math:`f`
*has a highest point* :math:`k^*`. *With* :math:`d = k^* - k_0`, :math:`c_i |\delta_i|
\le \log 2` *for every row*, :math:`(d' B d)^{1/2} \le 1.39 \lambda`, *and* :math:`f \le
f(k_0) + 1.39 \lambda^2` *everywhere.*

*Proof.* Let :math:`d \ne 0`, :math:`u = d' B d` and :math:`M = \max_i c_i |\delta_i|`, so that
:math:`M \le (A / \lambda) \sqrt u`. Where :math:`\sqrt u \le 2 \lambda \log 2`, then,
:math:`M \le \log 2`, and at :math:`k_0 + t d`, :math:`0 \le t \le 1`, the curvature along
:math:`d` is at least :math:`e^{-Mt} u`. So the slope along :math:`d` at :math:`t = 1` is at most

.. math::

    s' d - u \, \frac{1 - e^{-M}}{M} \le \lambda \sqrt u - \frac{u}{2 \log 2} ,

as :math:`(1 - e^{-M}) / M` falls in :math:`M`. That is 0 at :math:`\sqrt u = 2 \lambda \log
2`. So on every ray from :math:`k_0` the concave :math:`f` does not rise from there on, and
its highest value over the set :math:`\sqrt u \le 2 \lambda \log 2`, which is closed and
bounded as :math:`B` is regular, is its highest anywhere. :math:`2 \log 2 < 1.39`. By
concavity :math:`f(k^*) - f(k_0) \le s' d \le \lambda \sqrt u`. :math:`\blacksquare`

(If :math:`\lambda = 0`, :math:`k_0` is the top.) Concavity alone does not do: a slope can
be small at :math:`k_0` and the curvature vanish beyond it.

**The** :math:`c_i`. *They are, for* :math:`\eta = x_i' k_0`:

- *a flat Weibull or Gumbel: 1 for an exact failure or a running unit;* :math:`\max(1,
  2 r E)` *for a range of the length* :math:`E`, :math:`r = e^\eta`;
- *a flat LogNormal or Normal,* :math:`\eta > 0`: :math:`2 / \eta` *for an exact failure,*
  :math:`E + 2 / \eta` *for a range, 0 for a running unit;*
- *the law* :math:`e^{-\eta v}` *in a window: its width where it is shut,*
  :math:`2 / |\eta|` *where it is open at one end.*

*Proof.* Weibull, exact or running: :math:`\varphi'' = -w e^\eta`. A range adds
:math:`\log(1 - e^{-x})`, :math:`x = rE`. With :math:`q = x / (e^x - 1)` and :math:`p = x +
q - 1` its second slope in :math:`\eta` is :math:`-qp`, and :math:`dq/d\eta = -qp`,
:math:`dp/d\eta = x - qp`, so

.. math::

    \frac{d}{d\eta} \log(qp) = \frac{x}{p} - x - 2q + 1 .

It is at most 1: that says :math:`x \le p (x + 2q)`, and with :math:`m = q + x/2 = (x/2)
\coth(x/2) \ge 1` the difference is :math:`(m - 1)(x + 2m) \ge 0`. It is at least
:math:`-x`, as :math:`q \le 1` gives :math:`p \le x` and :math:`x/p + 1 \ge 2 \ge 2q`. So its size
is at most :math:`\max(1, x)`, and while :math:`|\delta| \le \log 2` the :math:`x` is at most
twice what it was. The time watched before the range adds a term with the ratio 1.

LogNormal, exact: :math:`|\varphi''| = 1/\eta^2`, and :math:`(1 + |\delta|/\eta)^{-2} \ge e^{-2
|\delta| / \eta}`. A range: :math:`|\varphi''| = E^2 / (4 \sinh^2 a)`, :math:`a = \eta E / 2`. It
grows where :math:`\eta` falls; and for :math:`h = E \delta / 2 > 0`, :math:`\sinh(a + h) /
\sinh a = e^h + \sinh(h) (\coth a - 1) \le e^h + h e^h / a \le e^{h + h/a}`, as
:math:`\sinh h \le h e^h` and :math:`\coth a - 1 \le 1/a`. Squared, that is
:math:`e^{E \delta + 2 \delta / \eta}`.

Windows: :math:`-\varphi''` is the variance of :math:`v`. Its slope in :math:`\eta` is
minus the third central moment, at most the width times the variance. Open at
one end, the variance is :math:`1/\eta^2`. :math:`\blacksquare`

A running unit under a flat LogNormal counts as a line where its rate is above 0 at
:math:`k_0`, and as nothing where it is below. That is nowhere less than its true term
:math:`-w \max(\eta, 0)`, so :math:`f(k_0) + 1.39 \lambda^2` is above every flat law.

**There is a maximum: one law is enough.** *If the flat laws are the only way out, and
some law has a log-likelihood above* :math:`f(k_0) + 1.39 \lambda^2`, *the likelihood has a
maximum.* *Proof.* That law is above every flat one, by Lemma E1. A sequence that
nears the least upper bound can then not run out. :math:`\blacksquare` The slope at the
top is not needed, and could not be had: for a LogNormal with units still running
:math:`\lambda` does not bound how far it is from the one at :math:`k_0`, as those units do
not bend :math:`f`.

**There is none: the slope at the top.** Let every row be an exact failure, the ages
:math:`v` lie on :math:`[0, 1]`, and :math:`T(k)` be the slope in :math:`b^2` from the
flat law :math:`k`:

.. math::

    T = \sum_i n_i \left[ \frac{s_i}{\eta_i} + \frac{1}{\eta_i^2} -
    \frac{s_i^2 - l_i^2}{2} - \frac{s_i - l_i}{\eta_i} \right]
    \quad \text{or} \quad
    T = \sum_i \frac{n_i}{2} \left[ E v^2 - s_i^2 \right]

for late entry alone, or for windows that end. Let :math:`S` be the sum of the sizes of
the terms, at :math:`k_0`.

**Lemma E2.** *Under Lemma E1, let* :math:`n_0 = \min(1, \min_i n_i)` *and* :math:`\kappa =
\lambda / \sqrt{n_0} \le 1/40`. *Then* :math:`|T(k^*) - T(k_0)| \le 5.4 \, \kappa S`.
*So* :math:`T(k_0) < -5.4 \, \kappa S` *proves* :math:`T(k^*) < 0`, *and where the flat
laws are the only way out, by the concavity in the proof of Theorem 8, which holds with
covariates, that there is no maximum.*

*Proof.* Let :math:`u = d' B d`, so :math:`\sqrt u \le 1.39 \lambda`. Two sums are used: with
:math:`a_i \ge 0`, :math:`\sum n_i a_i^2 \le (\sum n_i a_i)^2 / n_0`, as :math:`\max a_i \le
\sum n_i a_i / n_0`; and Cauchy and Schwarz.

*Late entry.* Here :math:`u = \sum n_i \rho_i^2`, :math:`\rho_i = |\delta_i| / \eta_i \le
\frac{1}{2} \log 2`. The row's part of :math:`T` that moves is :math:`l_i / \eta_i + 1 /
\eta_i^2`. It moves by at most

.. math::

    \rho_i \left[ \frac{l_i}{\eta_i (1 - \rho_i)} + \frac{2 - \rho_i}{(1 - \rho_i)^2 \eta_i^2}
    \right] \le 3.88 \, \rho_i a_i , \qquad a_i = \frac{s_i}{\eta_i} + \frac{1}{\eta_i^2} .

The sum is at most :math:`3.88 \sqrt u \, \sum n_i a_i / \sqrt{n_0} \le 5.4 \, \kappa S`.

*Windows.* Let :math:`V` be the variance of :math:`v` in the row's window and :math:`Q = E v^2`.
The slope of :math:`Q` in :math:`\eta` is :math:`-\mathrm{cov}(v, v^2)`, and

.. math::

    |\mathrm{cov}(v, v^2)| \le 2 \sqrt 2 \, \sqrt V \, Q .

For :math:`v \ge 0` (a window shut, or open to the right) that follows from :math:`E v^4 \le 6
Q^2`, which gives :math:`\mathrm{var}(v^2) \le 5 Q^2`. To see it: the density is
log-concave, so the chance :math:`G(x)` to be beyond :math:`x` is, with :math:`G(0) = 1`. Let
:math:`2 / a^2 = Q`. :math:`\log G(x) + a x` is concave and 0 at 0, so :math:`G - e^{-ax}` is
at least 0 up to some :math:`x_0` and at most 0 after it, and :math:`\int x (G - e^{-ax}) dx
= 0`, both integrals being :math:`Q / 2`. So :math:`\int (x^3 - x_0^2 x)(G - e^{-ax}) dx
\le 0`, which is :math:`E v^4 = 4 \int x^3 G \le 24 / a^4 = 6 Q^2`. In a window open to the
left, up to :math:`r`, with :math:`h = |\eta|`, :math:`V = 1/h^2`, :math:`Q = (r - 1/h)^2 +
1/h^2` and the covariance is :math:`2 (r - 2/h) / h^2` in size. As :math:`(r - 2/h)^2 \le 2
Q` and :math:`1/h^2 \le Q`, that is at most :math:`2 \sqrt 2 \, \sqrt V \, Q`.

On the way :math:`V` is at most twice what it was (for an open window :math:`(1 -
\rho_i)^{-2} \le 1.08`, as :math:`\rho_i \le \sqrt{u / n_i} \le 1.39 \kappa`). As
:math:`n_i V \delta_i^2 \le u` at :math:`k_0`, :math:`|\delta_i| \sqrt V \le 1.97 \kappa \le 0.05`
on the way. For :math:`v \ge 0` the constant is :math:`\sqrt 5` in place of :math:`2 \sqrt 2`, and
:math:`Q` grows to at most :math:`e^{0.12}` times what it was. So the row's part, :math:`n_i Q
/ 2`, moves by at most :math:`\frac{1}{2} \sqrt 5 \cdot \sqrt 2 \cdot e^{0.12} \, n_i
|\delta_i| \sqrt V Q \le 1.79 \, n_i |\delta_i| \sqrt V Q`. In a window open to the left it
is :math:`\frac{1}{2} \cdot 2 \sqrt 2 \cdot 1.04 \cdot e^{0.11} \le 1.65` times. The sum is at
most :math:`1.79 \sqrt u \sum n_i Q_i / \sqrt{n_0} \le 1.79 \cdot 1.39 \, \kappa \cdot 2 S \le
5 \kappa S`. :math:`\blacksquare`

Lemma E2 says nothing of ranges and of units still running. With covariates "there is
none" is said of those only by an argument that does not use the end of a climb.

*Rounding is outside of these lemmas.* The code takes :math:`8 \kappa` for :math:`5.4 \kappa`,
:math:`1.5` for :math:`1.39`, and :math:`10^{-6}` of the terms beside it; that this is
enough for rounding was compared, not proven.
