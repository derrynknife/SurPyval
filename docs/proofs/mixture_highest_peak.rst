:orphan:

The Highest Peak of a Mixture of Weibulls
=========================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 2, 4, 5, 6 and 7; Lemma 1. In Lean with
limits: Theorem 1 (left out: (b): the 3.55 of the text, which is computed); Theorem 3
(left out: first sentence: that both cases happen, which is computed). Everything else
is worked out here, and Lean has not checked it, also where this page calls it proven.
:doc:`/What Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* The likelihood of a mixture has no upper limit: a part that shrinks onto one
failure makes it as large as one likes (Theorem 14 of ``offsets_mixtures``). Such a runaway is of no
use, and what one wants is the highest *peak*, a point that is better than all points around it. A mixture
can have many (Theorem 15 there), and a search finds one of them. This page shows how the highest
can be found, and be known to be the highest.

It takes three things. Where no two units failed at the same age, a part of a peak cannot be steeper than 3.7 divided by the gap between two
failures next to it, on the log scale, however many units there are. Ties raise the 3.7 (Theorem 1). So all peaks lie in a bounded set. That
set is cut into boxes. A box is put aside if the likelihood is nowhere in it above the best
peak known (Theorem 5), or if there can be no peak in it although the likelihood is higher, as on the
way to a runaway (Theorem 6). When no box is left, the best peak known is the highest (Theorem 7).

The highest peak need not be a sensible fit. A pair of failures that happen to be close together often
makes a peak with a steep part on the pair, and that can be the highest of all. The section "A trial" has an example.
This page says which peak is the highest, not whether it is the one to use.

SurPyval does not make this search yet. It climbs from a few starts, keeps the best peak that it
finds, and calls the fit a "local maximum".

The likelihood
--------------

:math:`y` is the log of an age. A part is a Weibull with the shape :math:`b > 0` and the log scale
:math:`a`. Write

.. math:: z = b (y - a) , \qquad x = e^z , \qquad c = a b .

A part has the log density :math:`\log \varphi = \log b + z - x` (in :math:`y`; in the age itself it is lower by
:math:`y`, the same for every part) and the log chance to be running :math:`\log S = -x`. The mixture
has the weights :math:`w_k > 0` with the sum 1. At the age :math:`y_i` there are :math:`n_i \ge 0`
failures and :math:`m_i \ge 0` units last seen running, not both 0. The :math:`y_i` are
different numbers, in rising order. The numbers :math:`n_i, m_i` can be weights, whole or not. With

.. math:: f_i = \sum_k w_k \varphi_{ik} , \qquad \bar S_i = \sum_k w_k S_{ik} , \qquad
    \ell = \sum_i n_i \log f_i + \sum_i m_i \log \bar S_i ,

the *share* of a part in a failure at :math:`y_i` is :math:`r_i = w \varphi_i / f_i`, and in a running unit
:math:`\rho_i = w S_i / \bar S_i`. :math:`N = \sum n_i`. The first and the last age of a failure are
:math:`y_1` and :math:`y_M`, and there are failures at two different ages at least.

A *peak* is a local maximum of :math:`\ell` with every weight above 0 and every :math:`a, b` finite. It need not
be strict. At a peak every first derivative is 0, and the second derivative along every smooth curve through
the point is at most 0.

**The turn about an age.** Hold every number but the :math:`(a, b)` of one part. Turn that part about an age
:math:`y_p`: let :math:`b = b_0 e^s` and keep :math:`z_p` as it is. With

.. math:: t_i = z_i - z_p = b (y_i - y_p)

:math:`z_i' = t_i` and :math:`z_i'' = t_i`, so that

.. math::
    :label: mixabout

    h = \log \varphi: \quad h' = 1 + t (1 - x) , \quad h'' = t (1 - x) - t^2 x ; \qquad\quad
    h = \log S: \quad h' = -t x , \quad h'' = -(t + t^2) x .

If only :math:`c` moves, :math:`h' = -(1 - x)` for a failure and :math:`x` for a running unit. As
:math:`\log f = \log \sum_k w_k e^{h_k}` with one :math:`h_k` that moves, a row adds :math:`r h'` to the first
derivative and

.. math::
    :label: mixsecond

    r \left[ (1 - r) h'^2 + h'' \right]

to the second. So at a peak, for each part and each :math:`p`,

.. math::
    :label: mixslope

    \sum_i n_i r_i (1 - x_i) = \sum_i m_i \rho_i x_i ,

.. math::
    :label: mixturn

    \sum_i n_i r_i \left[ 1 + t_i (1 - x_i) \right] = \sum_i m_i \rho_i t_i x_i .

At :math:`y_p` itself :math:`t = 0`: a failure there has :math:`h' = 1` and :math:`h'' = 0`, and a running unit adds
nothing at all. That is why it pays to turn about an age.

A limit for the shapes: failures only
-------------------------------------

**Theorem 1.** *Let all units have failed, and let* :math:`(a, b)` *be a part of a peak. The other parts can be
any laws at all.*

*(a) There is an age* :math:`y_p` *with* :math:`-1.35 \le z_p \le 0.8066`.

*(b) Let* :math:`y_p` *be such an age,* :math:`\delta` *its distance to the nearest other age, and* :math:`\nu` *the larger of 1 and
the number* :math:`n_p` *divided by the smallest* :math:`n_j` *of another age. Then* :math:`b \, \delta < \nu + 2.7`.

*Proof.* (a) The slope along :math:`\log b` with :math:`a` held is :math:`\sum n_i r_i g(z_i) = 0` with :math:`g(z) = 1 + z - z
e^z`. (It is :eq:`mixturn` plus :math:`z_p` times :eq:`mixslope`.) :math:`g' = 1 - e^z - z e^z` has the sign of :math:`-z`, so
:math:`g` rises up to :math:`g(0) = 1` and falls after it. It is below 0 at -1.35 and at 0.8066, hence outside of these two.
All :math:`r_i > 0`. So some :math:`g(z_i) \ge 0`.

(b) Suppose :math:`L = b \delta \ge \nu + 2.7`. Turn the part about :math:`y_p`. For the other ages :math:`|t_j| \ge L \ge 3.7`.
Put :math:`u_j = -h_j' = -1 - t_j (1 - x_j)` and :math:`P = n_p r_p`. By :eq:`mixturn`

.. math::
    :label: mixbalance

    P = \sum_{j \ne p} n_j r_j u_j .

*The* :math:`u_j` *are above 0.* Before :math:`y_p`, with :math:`\tau = -t_j \ge L`, :math:`u_j = \tau (1 - x_j) - 1` and
:math:`x_j \le e^{0.8066 - \tau}`, so :math:`u_j \ge 3.7 (1 - e^{-2.8934}) - 1 > 2.49`. After it :math:`x_j \ge e^{t_j - 1.35} \ge
e^{2.35} > 10.4`, so :math:`u_j = t_j (x_j - 1) - 1 > 9.4 \, t_j - 1 > 9.1 \, t_j`. So by :eq:`mixbalance`, as each term is at most the sum,

.. math::
    :label: mixsmall

    r_j u_j \le P / n_j \le \nu r_p < \nu .

:math:`x_p` *is not much above 1.* By :eq:`mixslope`, :math:`n_p r_p (x_p - 1) \le \sum_{j < p} n_j r_j (1 - x_j)`, the later ages having
:math:`x_j > 1`. For :math:`j < p`, :math:`1 - x_j = (u_j + 1) / \tau_j \le u_j (1 + 1 / 2.49) / 3.7`. With :eq:`mixbalance`, :math:`x_p - 1 \le
1.402 / 3.7 < 0.379`. So before :math:`y_p`, :math:`x_j \le 1.379 \, e^{-\tau_j}`.

*The second derivative.* By :eq:`mixsecond` it is

.. math:: P (1 - r_p) + \sum_{j \ne p} n_j r_j u_j \, B_j , \qquad B_j = u_j - r_j u_j - \frac{1 + u_j + t_j^2 x_j}{u_j} ,

as :math:`h_j'' = -(1 + u_j) - t_j^2 x_j`. By :eq:`mixsmall`, :math:`B_j > u_j - \nu - 1 - (1 + t_j^2 x_j) / u_j`. This is above 0:

- *before* :math:`y_p`, :math:`\tau e^{-\tau}` and :math:`\tau^2 e^{-\tau}` fall for :math:`\tau \ge 3.7`, so :math:`\tau x_j \le 0.1262` and :math:`\tau^2 x_j
  \le 0.4668`. Hence :math:`u_j \ge \tau - 1.1262 \ge \nu + 1.5738 \ge 2.5738`, and :math:`B_j > 0.5738 - 1.4668 / 2.5738 > 0.003`;
- *after it*, :math:`t^2 x = t (u + 1 + t)`, so :math:`B_j > u - \nu - 1 - t - (1 + t + t^2) / u`. With :math:`u > 9.1 \, t` and :math:`\nu \le t
  - 2.7` that is more than :math:`9.1 t - 2 t + 1.7 - (0.15 + 0.11 \, t) > 0`.

As :math:`r_p \le 1`, the second derivative along the turn is above 0. So the point is no peak. :math:`\blacksquare`

By (b), with no two failures at the same age every part has :math:`b \, d < 3.7`, where :math:`d` is the smallest gap between two
log ages. The number of units is not in it.

What the theorem says of a runaway: on the way from a peak to a part shrunk onto one failure the likelihood
goes through a pass, and beyond the shape of the theorem it can only rise along the turn once it is level.

*How good is it?* Take one failure at :math:`y_p` and one other age, and let the shares be what they like. Worked
out by a computer, and not proven, there is then still a point without an upward direction at :math:`b \, d = 3.55`,
and none above. So with this proof, which knows nothing of the other parts, 3.7 cannot be made much smaller.

**Theorem 2** (the other edges). *Let all units have failed, and let* :math:`(a, b)` *be a part of a peak. With* :math:`D
= y_M - y_1`

.. math:: y_1 < a < y_M \qquad \text{and} \qquad b D \tanh (b D / 4) \ge 1 , \quad \text{so} \quad b D > 2.087 .

*Proof.* Let :math:`E` be the mean over the units with the weights :math:`n_i r_i`. By :eq:`mixslope` :math:`E x = 1`. The :math:`x_i` are not all the same, so one
is below 1 and one above: the first claim. From :math:`\sum n_i r_i g(z_i) = 0`, :math:`E (x \log x - \log x) = 1`. The function :math:`x
\log x - \log x` is convex, and all :math:`z_i` lie in a stretch of the length :math:`\Lambda = b D`. So its mean is at most
that of the two-point law on the ends of the stretch with the same mean 1 of :math:`x`. Let that have the chance :math:`p` at the upper
end, and put :math:`q = p \, x_{upper}`, :math:`1 - q = (1 - p) \, x_{lower}`. Then its mean of :math:`x \log x - \log x` is :math:`\Lambda (q
- p)`, and :math:`q / (1 - q) = e^\Lambda p / (1 - p)`. With :math:`o = p / (1 - p)`, :math:`q - p` is largest at :math:`o = e^{-\Lambda / 2}`,
where it is :math:`\tanh (\Lambda / 4)`. The left side of the claim rises with :math:`b D`, and at 2.087 it is below 1. :math:`\blacksquare`

So on failures alone every part of every peak is in the bounded set

.. math:: G_0 = \{ y_1 \le a \le y_M , \; 2.087 / D \le b \le (\nu + 2.7) / d \} ,

with the largest :math:`\nu`, and in a much smaller part of it by Theorem 1 (b): at a shape :math:`b` it is within :math:`1.35 / b` of an age whose
gap is below :math:`(\nu + 2.7) / b`.

**What is at the edges that were cut off.** Neither of these is a peak:

- :math:`b \to \infty` holds the runaways;
- as a weight goes to 0 while the other part stays inside :math:`G_0`, the likelihood goes to that of one Weibull, and it is at most
  the best one's.

**Two equal parts**, :math:`(a_1, b_1) = (a_2, b_2)`, are no edge. They are one Weibull, at every weight. The slopes are all 0 only at the best single
Weibull, so there is one level line, and it can be a top:

**Theorem 3** (one Weibull as a mixture). *Let* :math:`h` *be the log density of one Weibull, or its log chance to be
running, as a function of* :math:`\theta = (b, c)`, *and let* :math:`\hat \theta` *be its best fit. Put* :math:`Q = \sum_{rows} \left(
\nabla h \nabla h' + \nabla^2 h \right)` *there. If* :math:`Q` *has an eigenvalue above 0, no point of the line of two equal parts with*
:math:`0 < w < 1` *is a peak, and there are mixtures of two parts, as near to it as one likes, that are better. If both eigenvalues are below 0, every point of
the line with* :math:`0 < w < 1` *is a local maximum.*

*Proof.* Let the parts be :math:`\theta_1 = \theta + (1 - w) \delta` and :math:`\theta_2 = \theta - w \delta`; every pair is of this form, with
the weighted middle :math:`\theta`. Then :math:`\sum_k w_k e^{h(\theta_k) - h(\theta)} = 1 + \tfrac12 w (1 - w) \, \delta' (\nabla h \nabla
h' + \nabla^2 h) \delta + O(|\delta|^3)`, as the terms with one :math:`\delta` cancel and :math:`w (1 - w)^2 + (1 - w) w^2 = w (1 - w)`. So
:math:`\ell = \ell_1(\theta) + \tfrac12 w (1 - w) \, \delta' Q(\theta) \, \delta + O(|\delta|^3)`, where :math:`\ell_1` is the log-likelihood of one
Weibull, highest at :math:`\hat \theta`, and :math:`Q(\theta)` is continuous. For the first claim put :math:`\theta = \hat \theta` and :math:`\delta` along the eigenvector. For
the second, near :math:`\hat \theta` both terms are at most 0 and the second outweighs the rest, for weights near the given one. :math:`\blacksquare`

Both cases happen, by a computation and not by a proof, but the second is rare: of 2,400 random sets of 10, 50 and 500 failures, half from one Weibull and half from two, two sets had both eigenvalues below 0, each with 500
failures from one Weibull. In the second case the height of the best single Weibull has to be counted among the peaks.

A limit for the shapes: running units too
-----------------------------------------

Here all parts have to be Weibulls. :math:`m = \sum m_i`.

**Lemma 1.** *Let* :math:`b` *be the largest shape of all parts. For that part, a failure at* :math:`y_p` *and a running unit last seen at*
:math:`y_j < y_p`, *with* :math:`\tau = b (y_p - y_j)`,

.. math:: \rho_j \le \frac{e^{x_p - 1}}{x_p (1 - e^{-\tau})} \, r_p .

*For running units last seen at both ages,* :math:`\rho_j \le e^{x_p} \rho_p`.

*Proof.* Let another part have the shape :math:`q b`, :math:`q \le 1`, and at :math:`y_p` the number :math:`X` in place of :math:`x`. Its density
at :math:`y_p` divided by its chance to be running at :math:`y_j` is :math:`q b X \exp(-X (1 - e^{-q \tau})) \le q b / (\mathrm{e} \, (1 - e^{-q
\tau}))`, as :math:`X e^{-X s} \le 1 / (\mathrm{e} \, s)`. That rises with :math:`q`, so it is at most :math:`b / (\mathrm{e} (1 - e^{-\tau}))`, and so is
the same ratio for the sum of all other parts. The odds of the part's share are

.. math:: \frac{\rho_j}{1 - \rho_j} = \frac{w S_j}{\sum_{others} w_k S_{kj}} , \qquad \frac{r_p}{1 - r_p} = \frac{w b x_p e^{-x_p}}{\sum_{others} w_k
    \varphi_{kp}} .

The first divided by the second is at most :math:`K = e^{x_p - 1} / (x_p (1 - e^{-\tau}))`, as :math:`S_j \le 1`. :math:`K \ge 1`, and for
such a :math:`K` odds that are at most :math:`K` times as large belong to a share that is at most :math:`K` times as large. For two running units
the others' chance falls with the age, so the ratio of the odds is at most :math:`S_j / S_p \le e^{x_p}`. :math:`\blacksquare`

**Theorem 4** (running units). *Let some units have failed and others be still running. Let* :math:`d` *be the smallest gap between any two different ages, of failures
or of units last seen,* :math:`n_0` *the smallest number above 0 of failures, or of running units, at one age, and* :math:`\nu` *the largest number of failures at
one age divided by* :math:`n_0`. *Then every part of every peak has* :math:`b \, d < L` *for every* :math:`L` *with*

.. math:: L \ge \nu + 3 \qquad \text{and} \qquad e^L \ge 8 \, (m / n_0) \, L^2 ,

*for example* :math:`L = \max(\nu + 3, \; 6 + 1.25 \log^+ (m / n_0))`.

*Proof.* It is enough to show it for the part with the largest shape. :math:`e^L / L^2` rises for :math:`L > 2`, so if :math:`b d` is not below :math:`L`, both conditions hold for :math:`L
= b d`. Let that be so, and let the point be a peak. Different ages have :math:`|t| \ge L \ge 4`.

*The age.* By :eq:`mixslope` some failure has :math:`x < 1`. Let :math:`y_p` be the last age, of a failure or a running unit, with :math:`x_p \le 3.6`. Then :math:`x_q > 3.6`
at all later ages. At earlier ages :math:`x_j = x_p e^{-\tau_j}`, :math:`\tau_j \ge L`, so :math:`x_j \le 3.6 \, e^{-4} < 0.066`. Turn about :math:`y_p`. With :math:`u = -h'` for
the failures at other ages, :math:`v = t x` for running units at later ages, :math:`P = n_p r_p`, and

.. math:: V = \sum_{j < p} m_j \rho_j \tau_j x_j ,

:eq:`mixturn` is

.. math::
    :label: mixbalance2

    P + V = \sum_{j \ne p} n_j r_j u_j + \sum_{q > p} m_q \rho_q v_q .

The :math:`u` are above 0: before :math:`y_p`, :math:`u_j = \tau_j (1 - x_j) - 1 > 2.73`; after it :math:`u_q = t_q (x_q - 1) - 1 > 2.6 \cdot 4 - 1`.

*Step 1. There is a failure at* :math:`y_p`. If not, :math:`P = 0` and :math:`m_p \ge n_0`. By Lemma 1 :math:`\rho_j \le e^{3.6} \rho_p < 36.6 \, \rho_p`, and :math:`\tau e^{-\tau}` falls, so
:math:`V \le 36.6 \, m \rho_p x_p L e^{-L}`. By :eq:`mixslope` :math:`\sum_{j < p} n_j r_j (1 - x_j) \ge m_p \rho_p x_p`, and :math:`u_j = (1 - x_j)(\tau_j - 1 / (1 - x_j)) \ge
(1 - x_j)(L - 1.08)`. So by :eq:`mixbalance2` :math:`36.6 \, m L e^{-L} \ge (L - 1.08) \, n_0 \ge 2.92 \, n_0`. But :math:`m L e^{-L} \le n_0 / (8 L) \le n_0 / 32`, so the left side is at most :math:`1.15 \, n_0`: a contradiction.

*Step 2.* :math:`V` *is small, and* :math:`x_p` *not much above 1.* By Lemma 1, for :math:`j < p`, :math:`\rho_j x_j \le r_p e^{x_p - 1} e^{-\tau_j} / (1 - e^{-L})`. So with :math:`\eta =
(m / n_p) e^{x_p - 1} e^{-L} / (1 - e^{-L})`

.. math:: V \le L \, \eta \, P , \qquad \sum_{j < p} m_j \rho_j \tau_j^2 x_j \le L^2 \eta \, P .

As :math:`x_p \le 3.6`, :math:`L^2 \eta \le 13.72 / 8`, so :math:`L \eta \le 0.429`. By :eq:`mixslope` :math:`P (x_p - 1) \le \sum_{j < p} n_j r_j (1 - x_j)`, and :math:`1 - x_j = (u_j + 1) / \tau_j \le
u_j (1 + 1 / 2.73) / 4`. With :eq:`mixbalance2`, :math:`x_p - 1 \le 1.429 \cdot 0.342 < 0.489`. Put this back in: :math:`L^2 \eta \le 1.0187 \, e^{0.489} / 8 < 0.2077`, :math:`L \eta < 0.052`, and
:math:`x_p - 1 \le 1.052 \cdot 0.342 < 0.36`.

*Step 3. The second derivative* along the turn is at least

.. math:: P (1 - r_p) + \sum_{j \ne p} n_j r_j u_j B_j + \sum_{q > p} m_q \rho_q v_q B_q' - L^2 \eta P ,

with :math:`B_j` as in Theorem 1 and :math:`B_q' = v_q - \rho_q v_q - 1 - t_q`: a running unit at :math:`y_p` adds 0, and one before it at least :math:`-\rho \tau^2 x`. By :eq:`mixbalance2` the numbers :math:`n_j
r_j u_j` and :math:`m_q \rho_q v_q` are each at most :math:`P + V`, so :math:`r_j u_j` and :math:`\rho_q v_q` are at most :math:`(1 + L \eta) \nu < \nu + 0.2077`,
as :math:`\nu < L` and so :math:`L \eta \nu < L^2 \eta`. And their sum is at least :math:`P`. So it is enough that each :math:`B > 0.2077`.

- *A failure before* :math:`y_p`. :math:`x_j \le 1.36 e^{-\tau}`, so :math:`\tau x_j \le 0.0997`, :math:`\tau^2 x_j \le 0.3986`, and :math:`u_j \ge \tau - 1.0997 \ge \nu + 1.9003 \ge 2.9003`. So :math:`B_j \ge 1.9003 - 1.2077 - 1.3986 / 2.9003 > 0.2103`.
- *A failure after it.* :math:`B_q \ge u - \nu - 1.2077 - (1 + t^2 x) / u`, :math:`u = t (x - 1) - 1`. Both parts of this rise with :math:`x`, so put :math:`x = 3.6`. With :math:`\nu \le t - 3` it is at least :math:`1.6 \, t + 0.79 - (1 + 3.6 \, t^2) / (2.6 \, t - 1)`. The last term is :math:`t + (1 + t + t^2) / (2.6 \, t -
  1)`, and :math:`1 + t + t^2 \le (0.5 \, t + 0.24)(2.6 \, t - 1)` for :math:`t \ge 4`. So :math:`B_q \ge 0.1 \, t + 0.55 \ge 0.95`.
- *A running unit after it.* :math:`B_q' \ge 3.6 \, t - \nu - 0.2077 - 1 - t \ge 1.6 \, t`.

So it is above 0, and the point is no peak.

*The example.* Let :math:`X = \log^+ (m / n_0)` and :math:`L = 6 + 1.25 X`. :math:`L - 2 \log L - X = 6 + 0.25 X - 2 \log(6 + 1.25 X)` is least at :math:`6 + 1.25 X = 10`, where it is :math:`6.8 - 2 \log 10 > 2.19 > \log 8`. :math:`\blacksquare`

**The other edges with running units.** At a peak every part has :math:`b \, (y_{last} - y_1) > 1`, :math:`y_{last}` the last age of all, and :math:`a > y_1`. *Proof.* By :eq:`mixslope` some failure has :math:`x < 1`. Further
:eq:`mixslope` says that :math:`\sum n_i r_i = X`, the sum of :math:`n_i r_i x_i` and :math:`m_i \rho_i x_i` over all rows, and :eq:`mixturn` plus :math:`z_p` times :eq:`mixslope` that :math:`\sum n_i r_i + \sum n_i r_i z_i = \sum (n_i
r_i + m_i \rho_i) x_i z_i`. Divided by :math:`X`: a mean of the :math:`z` of all rows is 1 more than a mean of the :math:`z` of the failures. The first is at most :math:`b (y_{last} - a)`, the second at least :math:`b (y_1 - a)`, and not both are
reached, as failures at two ages have weight in both. :math:`\blacksquare`

For :math:`a` there is no upper limit. A part with :math:`a \to \infty` never fails, and a mixture with such a part (a cured
share) can be more likely than every peak. It is an edge of the model, not a peak. The boxes then have to reach to :math:`a = \infty`, which Theorem 5 allows.

**Not covered:** units found failed by an age, and ranges. A part that shrinks onto an age inside a range gives the range a
chance that goes to a limit, neither to 0 nor to infinity. So nothing in such a row holds the shape from above, and a limit has to be
proven in another way.

The height of a box
-------------------

This is for any number of parts, and for every family with a place and a scale whose log density is concave in :math:`(b, c)`,
:math:`z = b y - c`: by P.Theorem 1 the Weibull, Gumbel, LogNormal, Normal, LogLogistic, Logistic and GumbelLEV, on failures, running units, units found failed
and ranges, without truncation. (P. is the page "Proofs That a Fit Has a Solution".) The parts may be of different families. Now :math:`i` counts the rows, :math:`n_i` is the number of units of a row, :math:`N`
their sum, :math:`h_{ik}(b, c)` the log of the density or chance that part :math:`k` gives row :math:`i`, and :math:`\ell = \sum n_i \log \sum_k w_k e^{h_{ik}}`.

**Theorem 5** (height). *For each part let* :math:`0 < b_0 \le b \le b_1`, :math:`a_0 \le a \le a_1`, *a* box. *Let* :math:`T_{ik}` *be the plane that touches*
:math:`h_{ik}` *at any one point* :math:`(b, c)` *with* :math:`b > 0`, *and* :math:`\mu_i > 0` *any numbers. (a) For all parts in their boxes and all weights*

.. math:: \ell \le \sum_i n_i \log \mu_i - N + \max_k \max_{corners} \sum_i \frac{n_i}{\mu_i} \, e^{T_{ik}} ,

*the corners being the four points* :math:`(b, c) = (b_0, a_0 b_0), (b_0, a_1 b_0), (b_1, a_0 b_1), (b_1, a_1 b_1)`. *(b) If the weights are kept
in a polygon, the* :math:`\max_k` *can be replaced by the largest, over its corners* :math:`w`, *of* :math:`\sum_k w_k` *times the inner maximum of part* :math:`k`. *(c) At a single
point in place of the boxes, with* :math:`\mu_i` *the mixture's own values at the best weights there, (a) is an equality.*

*Proof.* (a) :math:`\log f \le \log \mu - 1 + f / \mu` for all positive numbers. So :math:`\ell \le \sum n_i \log \mu_i - N + \sum_k w_k F_k` with :math:`F_k = \sum_i
(n_i / \mu_i) e^{h_{ik}}`, and the last sum is at most :math:`\max_k F_k`. A concave function is below its tangent planes, so
:math:`F_k` is at most the same with :math:`T_{ik}`. That is a sum of exponentials of functions linear in :math:`(b, c)`, so convex. In
:math:`(b, c)` the box is :math:`\{b_0 \le b \le b_1, \; a_0 b \le c \le a_1 b\}`, a convex set with the four corners named. A convex function
on it is highest at a corner. (b) :math:`\sum_k w_k F_k` with each :math:`F_k` replaced by its bound is linear in :math:`w`. (c) :math:`\ell` is concave in the weights. At the best ones, with
:math:`\mu_i = f_i`, moving weight towards part :math:`k` gains nothing: :math:`F_k - N \le 0`, and :math:`F_k = N` for a part with weight, as :math:`\sum w_k F_k = N`. So the bound is :math:`\sum n_i \log f_i`.
:math:`\blacksquare`

So at a point nothing is lost for the weights. What is lost on a box is of the second order, if the box is cut in the weights too:

*For a box of the parts and of the weights, all within a bounded set with every* :math:`b` *above a positive number, let* :math:`\kappa` *be its size, let the planes touch at points of the box, and let* :math:`\mu` *be the
mixture's own values at any one point of it, weight included. Then bound (b) with the box's own range of weights is at most*

.. math::
    :label: mixloss

    \max_{box} \ell + K \kappa^2 ,

*with a* :math:`K` *that depends on the set and the data alone.* *Proof.* Bound (b) is taken at one corner of each part's box and one corner of the range of weights. Together they are a point of the box. There the planes are above
the :math:`h_{ik}` by at most a constant times :math:`\kappa^2`. The mixture's :math:`f_i` differs from :math:`\mu_i` by at most a constant times :math:`\kappa`, relative to its size, so :math:`\log \mu_i - 1 + f_i / \mu_i` is above :math:`\log f_i` by at most a constant times :math:`\kappa^2`. So the
bound is above :math:`\ell` at that point by no more than the two together. :math:`\blacksquare`

For bound (a), with every weight at once, that is not so with such a :math:`\mu`: it gives the whole weight to the part whose sum rises most, and what is lost is of the first order. As a box shrinks to a point, (a) tends to the height at the *best* weight there, and (b) on a box cut
in the weights to :math:`\ell` itself.

*A box without an end in* :math:`a` (Weibull): take :math:`a_0` past the last age. For :math:`a \ge a_0` and :math:`b_0 \le b \le b_1` the log density at an age :math:`y` is at most :math:`\log b_1 - b_0 (a_0 - y)`, as
:math:`z - e^z < z \le b_0 (y - a_0)`, and the chance to be running is at most 1. These numbers take the place of the :math:`T_{ik}`, and there are no corners.

Where height is not enough
--------------------------

Inside the limits of Theorems 1 and 4 a part can be steep enough to be far on its way to a runaway, and higher than every
peak. So a box is also put aside if there is no peak in it. For that no bound on the likelihood is needed.

**Theorem 6** (no peak). *Take a box of the parts and a range* :math:`[w^-, w^+]` *of the weight of the first of two parts. Any one of the following is enough for it to hold no peak.*

*(a) A part's box has no point that Theorems 1, 2 or 4 leave.*

*(b) A first derivative of* :math:`\ell` *along a fixed direction is not 0 at any point of it with* :math:`0 < w < 1`.

*(c) With some fixed numbers* :math:`\lambda_1, \lambda_2, \ldots` *and a family of curves, one through each point,*

.. math:: \ell'' + \lambda_1 \partial_1 \ell + \lambda_2 \partial_2 \ell + \cdots > 0

*at all those points, where* :math:`\ell''` *is the second derivative along the curve and* :math:`\partial_j \ell` *first derivatives.*

*Where only part* :math:`k` *moves, both can be divided by* :math:`w_k`.

*Proof.* At a peak the first derivatives are 0 and :math:`\ell'' \le 0`. So neither (b) nor (c) can hold there. The point of the last sentence is
that the quotients have a limit as :math:`w_k \to 0`. :math:`\blacksquare`

*How they are worked out.* Let part :math:`k` alone move, and :math:`R_i = \varphi_{ik} / f_i`. Then a row adds

.. math:: R_i h_i' \quad \text{to } \ell' / w_k , \qquad R_i (h_i'' + h_i'^2) - w_k R_i^2 h_i'^2 \quad \text{to } \ell'' / w_k .

:math:`R = 1 / (w_k + (1 - w_k) \varphi_j / \varphi_k)` is monotone in the ratio of the densities, and in :math:`w_k` at a given ratio. So its range on the box follows from those of
the two log densities. And :math:`h', h''` follow from the ranges of :math:`z` and :math:`t` by :eq:`mixabout`. The second term, with bounds for its three
coefficients, is a concave function of :math:`R`, so it is lowest at an end of the range of :math:`R`. If both parts and the logit of the
weight move, by :math:`h_1', h_2'` and :math:`e`, a row adds :math:`r h_1'' + (1 - r) h_2'' + r (1 - r)(e + h_1' - h_2')^2`, again concave in the share :math:`r`
with bounds for the three, and the weights take off :math:`N w (1 - w) e^2`. The numbers :math:`\lambda` and the direction can be anything. Good ones are the direction in which :math:`\ell` curves up most in the middle of the
box, and :math:`\lambda` such that the rows' terms are as even as possible there.

The answer
----------

Let :math:`G` be a closed bounded set of :math:`(w, a_1, b_1, a_2, b_2)`, :math:`0 \le w \le 1`, that holds all peaks: for failures alone
:math:`[0, 1] \times G_0 \times G_0`, by Theorems 1 and 2. As the parts can change places, the half with :math:`b_1 \ge b_2` is enough. Let :math:`V` be the height of the best peak that is known.

(With running units :math:`G` has no end in :math:`a`. Then (a) and (b) below hold as they stand, with boxes without an end, and (c) is not claimed.)

**Theorem 7.** *(a) Let* :math:`\epsilon \ge 0`, *and let boxes that cover* :math:`G` *each have a bound of at most* :math:`V + \epsilon` *(Theorem 5) or hold no peak (Theorem 6). Then no peak is higher than*
:math:`V + \epsilon`.

*(b) Let a fit with the height* :math:`V` *have a ball round it as in Theorem 16 of* ``offsets_mixtures``, *and let every box be put aside by a bound of at most* :math:`V`, *or by Theorem 6, or as it lies in the ball. Then the
one peak in the ball is the highest peak there is.*

*(c) Let* :math:`\epsilon > 0`. *Call a point of* :math:`G` *with* :math:`\ell \ge V + \epsilon` *a* stop *if the slopes in* :math:`(a_k, b_k)`, *divided by* :math:`w_k`, *and the slope in* :math:`w` *are all 0 and no second derivative of Theorem 6, along
any direction, is above 0. If there is no stop, and boxes are halved so that all their sides shrink, all are put aside after finitely many steps.*

*Proof.* (a) A peak is in some box, and not in one of the second kind. (b) The peak in the ball is at least as high as the fit. Any other peak is in a box with a bound of at most :math:`V`.

(c) Let boxes shrink to a point of :math:`G`. The bound that is used is (b) of Theorem 5 on boxes cut in the weight too. If :math:`\ell < V + \epsilon` there, their bounds go to :math:`\ell` by :eq:`mixloss` and are below :math:`V + \epsilon` from some size on. If not, the point is no stop, so
some slope or some second derivative with the sign asked for is not 0 there. It is continuous, and the ranges worked out for it shrink to its value with the box. (The direction, if it is taken from the middle of the box, is one in which :math:`\ell` curves up most
there, and that second derivative is continuous.) So each point has a number :math:`r > 0` such that every box within the distance :math:`r` is put aside. As :math:`G` is closed and bounded, finitely many balls of half that size cover it, and
the smallest half serves everywhere. :math:`\blacksquare`

**What stops it.** A stop is one of these:

1. *A higher peak.* A climb from the box that will not go finds it. It is the new :math:`V`, and the boxes that were put aside stay so. Each time :math:`V` rises by :math:`\epsilon` at least, and :math:`\ell` is bounded on :math:`G`. So this happens
   finitely often. This is how the method *finds* the highest peak.
2. *One Weibull* that is itself a top (Theorem 3) and higher than :math:`V + \epsilon`. Then the mixture's best peak is worse than one Weibull, and one is told so.
3. *A degenerate point:* all slopes are 0, nothing curves up, something is level, and it is no peak. No example is known here. It takes an equation more than there are unknowns, so that data
   with one should be rare; that is **not proven**.

With :math:`\epsilon = 0`, as in (b), a second peak of exactly the same height is a stop too, and so is a point of the best Weibull's line at that height.

If no peak is known, put :math:`V = -\infty`. If all boxes are put aside then, the mixture has no peak at all on these data.

**How much work it is.** The cost of one box is a constant times :math:`N`.

*Next to a peak.* Let :math:`\ell \le V - \lambda \rho^2` at the distance :math:`\rho` from the best peak, :math:`\rho \le \rho_0`. By :eq:`mixloss` a box at the distance :math:`\rho` and of a size below :math:`\rho \sqrt{\lambda / K}` is put aside, and
next to the peak one of the size :math:`\sqrt{\epsilon / K}`. In a shell between :math:`\rho` and :math:`2 \rho` a number of boxes is enough that depends only on :math:`K / \lambda`, about :math:`(K / \lambda)^{5/2}`. So their number grows like
:math:`\log (1 / \epsilon)`. With more units of the same kind :math:`K` and :math:`\lambda` grow alike, and the number of boxes does not.

*The steep parts.* A box that a part at the shape :math:`b` needs has about a fixed size in :math:`\log b` and in :math:`b \, a`. In these units the set that Theorem 1 leaves to one part measures at most

.. math:: \sum_i \int \frac{2.16}{b} \, db \; \le \; 2.16 \sum_i \log^+ \frac{(\nu + 2.7) D}{2.087 \, \delta_i} ,

the integral over :math:`2.087 / D \le b \le (\nu + 2.7) / \delta_i`, :math:`\delta_i` the gap of the age :math:`i`. So a close pair costs only the *log* of its gap. Without the part of Theorem 1 that looks at each age by itself it would be :math:`D / d`. The number of boxes is at most
about the square of this sum, for two parts, times a constant. That is an estimate and not a theorem: the constant depends on how near other high points are. In the trials most of the steep boxes went at once by their height.

A trial
-------

``research/best_answer/mixture_highest_peak`` has a program for failures alone. It does not allow for rounding, so what it says is **no proof**.

*The limits.* On 856 random sets of 3 to 100 failures, some with ages as near as 0.0001, climbs ended at 3,614 peaks. The largest :math:`b \, \delta` was 2.99, with 3.7 as the limit. These had few ties. Ties do raise the shapes: with 30 failures at one age beside single ones there are peaks at :math:`b \, \delta = 31`, and with 15 at 16, so :math:`\nu` has to be in the limit. On 790
sets with running units, 1,812 peaks, it was 3.01.

*The whole method*, with :math:`\epsilon = 0.1`. The ages are drawn from one Weibull or from two, and rounded to 0.01. "Climbs" is the best peak of 60 climbs from random starts.

.. list-table::
   :header-rows: 1
   :widths: 25 15 15 25 20

   * - Failures
     - Climbs
     - Highest peak
     - Its shapes; weight of the first part
     - Boxes; time
   * - 6
     - 10.184
     - 10.184
     - 43.5, 62.4; 0.50
     - 18 thousand; 0.1 s
   * - 10
     - -8.767
     - -8.767
     - 85.3, 1.4; 0.18
     - 117 thousand; 1 s
   * - 20
     - -20.641
     - **-19.322**
     - 467, 1.5; 0.10
     - 2.1 million; 24 s
   * - 40, with early failures
     - -35.193
     - -35.193
     - 3.8, 2.7; 0.08
     - 16 million; 5 min
   * - 50, two parts close to each other
     - -45.621
     - **-42.526**
     - 1363, 1.9; 0.04
     - 12 million; 5 min
   * - 40, from one Weibull
     - -31.484
     - **-27.743**
     - 2370, 2.0; 0.05
     - 36 million; 12 min
   * - 80
     - -68.243
     - -68.243, the best known
     - 4.7, 2.9; 0.52
     - not done in 20 million

In the set of 20 the boxes would not go at one point. A climb from there ended at the peak at -19.322, which the 60 climbs had missed, and with it all boxes went. It is a steep part on
two failures whose log ages are 0.005 apart: two units of 20, and the shape 467. The same holds of the sets of 50 and of 40 from one Weibull, where a start on each close pair found it. **So the highest peak is often one that nobody would want.** Whoever uses this has to say what else a fit must
have, a least weight or a largest shape, say. A least weight or a smaller limit for the shape only makes the boxes fewer, but a point on such a limit is then no peak and has to be looked at by itself.

*Is the program right?* On 51 more sets of 5 to 12 failures it finished, and 60 further climbs and a start on each close pair found nothing higher. In 11 of them the boxes led to a higher peak than the 8 climbs they began with. Given a height that was 0.5 too low, it never finished. Three sets were not done in 3 million boxes.

Rounding
--------

To be a proof on given data the numbers have to be enclosed, as in ``offsets_mixtures``: the log ages and their gaps, the bound of Theorem 5, and the ranges of Theorem 6. The edges of the boxes are numbers that a computer holds exactly, and
the points of contact, :math:`\mu_i`, the directions and the :math:`\lambda` can be any numbers, so they need no care. Neighbouring boxes share their edges, so nothing falls between them. For two ages that are nearly the same the gap has to be taken from the ages, as :math:`\log(1 + (t_2 -
t_1) / t_1)`, or no digit of it is left. The bound of Theorem 5 is to be compared with a height :math:`V` that is itself enclosed. Where :math:`e^T / \mu` is too large for a number, the box is not put aside.

A failure far past a steep part needs care. Its share is like :math:`e^{-x}` with :math:`x = 10^{30}`, say, and its :math:`h'^2` like :math:`x^2`. A program that puts :math:`e^{-600}` in place of the
share, and multiplies, gets an enormous number where there is next to nothing, and calls a second derivative positive that is not. (The first program of the trial did, and so put aside a box with a peak in it.) The lower bound of such a share is 0, and the product is to be bounded as one, by :math:`x^2 e^{-x}`.

Who has done this before
------------------------

*From memory, not looked up.* That the likelihood of a mixture with free scales has no upper limit is old (Day 1969, for the normal law). A usual remedy is to bound the ratio of the scales (Hathaway 1985). Redner and Walker (1984) and McLachlan and Peel's book
discuss which peak to take, and peaks made by a few close units, called spurious. That the slope towards one more part decides on the weights is Lindsay's (1983). Branch and bound has been used on mixtures of normals. A limit for the shapes at a peak like that of Theorems 1 and 4 is not known to the
writer of this page, which says little.

What is not proven here
-----------------------

- A limit for the shapes with units found failed, ranges or truncation; and for other families than the Weibull.
- That a peak exists.
- That no degenerate stop exists for given data, and any number of steps.
- That 3.7 is the best number, or that a peak with :math:`b \, d` near it exists. The largest seen in the trials is 3.01.
