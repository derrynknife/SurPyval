:orphan:

Proofs: Two Clocks and Ageing Since a Service
=============================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Not checked by Lean.** What this page shows is worked out here, and Lean has not
checked it, also where this page calls it proven. :doc:`/What Is Proven` says what the
difference is.

.. (the end of what Lean has)

The models are ``Equivalence``, whose combined age is :math:`T = h + k s`, and
``ServiceAgeing``, whose effective age adds up a rate of ageing that rises with
the time since a service (or falls with it, where :math:`b < 0`). In both, one number (:math:`k`; :math:`b`; or a
parameter of a power rate) turns each reading into an age, and the rest is a life
fitted to those ages.

The page keeps the notation and lemmas of "Proofs That a Fit Has a Solution",
called *the first page* here: :math:`h` is written :math:`\eta = \log \varphi` to
keep it from the clock, :math:`W = \beta y - a` with :math:`y` the log of the age
and :math:`\beta > 0` the shape, a row is a range from :math:`l_i` to :math:`r_i`,
and Lemma 2 there gives :math:`\varphi(w) \le A e^{-B|w|}`. :math:`N` is the
weight of the exact failures. The first page's theorems hold at each fixed value of
the number. What is new is that the number is free.

What is proven, and what is not, is gathered at the end.

Two clocks: the model in logs
-----------------------------

**Lemma 1.** *A failure at* :math:`(h, s)` *adds* :math:`\log \beta + \eta(\beta
\log T - a)` *and a term without parameters,* :math:`T = h + k s`. *A covariate's
pace* :math:`e^{\gamma' z}` *adds* :math:`\gamma' z` *to* :math:`\log T` *and
changes nothing else.*

*Proof.* The density of :math:`T` at :math:`T` is that of :math:`\log T` over
:math:`T`. If :math:`h > 0` the row adds :math:`\log f(T) + \log(T / h)`, which is
the log density of :math:`\log T`, less :math:`\log h`. If :math:`h = 0` it adds
:math:`\log f(ks) + \log k = \log f(T) + \log(T / s)`. With a pace :math:`c` the
density of the hours is :math:`c \, (T / h) f(cT)`, and :math:`cT f(cT)` is the
density of the log age :math:`\log T + \log c`. :math:`\blacksquare`

**The share.** Multiplying every age by one number only moves :math:`a`. So take
units with both clocks of one size and use
:math:`T(t) = (1 - t) h + t s`, :math:`t = k / (1 + k)`. The model has
:math:`0 \le t < 1`. At :math:`t = 1`, :math:`k` at infinity, the second clock
alone counts. The log-likelihood :math:`L(a, \beta, t)` is defined there in the
same way, a row with an age of 0 having :math:`y = -\infty`: a failure with it has
:math:`L = -\infty`, and a unit running with it adds 0. Each row's term is
continuous on :math:`0 \le t \le 1` with values in :math:`[-\infty, \infty)`, for
fixed :math:`a` and :math:`\beta`. The fit has refused data whose units all use the
clocks at one rate; so neither clock reads 0 on every row.

Two clocks: is there a best answer?
-----------------------------------

*One combined age at* :math:`t` means that some :math:`0 < T^* < \infty` is in the
closed range of every row's age at :math:`t`.

**Theorem 1.** (Weibull, LogNormal, LogLogistic.) *Let there be an exact failure, any
censoring, no late entry and no covariates. There is a best answer if and only if all
three hold:*

1. *there is no* :math:`t` *in* :math:`[0, 1]` *with one combined age;*
2. *it is not so that all exact failures, all units running and all starts of
   intervals read 0 on one and the same clock;*
3. *some* :math:`k` *has a log-likelihood at least as high as* :math:`V`, *the
   highest at* :math:`t = 1`.

*Proof that 1 is needed.* Let :math:`T^*` serve at :math:`0 < t < 1`. Along :math:`(a +
u \log T^*, \beta + u)`, :math:`u \to \infty`, no range loses any chance, a failure
keeps its :math:`W`, and :math:`\log \beta \to \infty` (the first page, Theorem 2).
There is no upper limit. Let it serve only at :math:`t = 1`, as :math:`s^* > 0`.
In units of :math:`k` the ages are :math:`s_i + h_i / k`. Take :math:`\beta = k` and
:math:`a = k \log s^*`. A reading with :math:`s_i = s^*` has :math:`W = k \log(1 +
h_i / (k s^*))`, between 0 and :math:`h_i / s^*`, tending to the latter. One with
:math:`s_i < s^*` has :math:`W \to -\infty`, one with :math:`s_i > s^*` has
:math:`W \to \infty`. So a failure's :math:`W` is bounded, and a range keeps a chance
above a constant: its lower end tends to :math:`-\infty` or a number, its upper to
infinity or a number, and to two different numbers if to numbers, as the interval has
some width. The :math:`N \log k` of the failures has no limit. :math:`t = 0` is the same with
the clocks exchanged.

*Proof that 2 is needed.* Let those rows all read 0 on the second clock. Some
finite upper end reads more than 0 there, as not every row reads 0; one that reads 0
stays as it is. Take from every row with an end above 0 there that end: a unit found failed is left out, an interval becomes a unit
running at its start. This raises the likelihood strictly at every parameter value, as
a chance below 1 is replaced by 1. The ages that are left are :math:`h_i` for every
:math:`k`, so their highest log-likelihood :math:`M \le \infty` is one number for all
:math:`k`. Every value of the model is below :math:`M`. And as :math:`k \to \infty`
the chances replaced tend to 1, so values as near to :math:`M` as wanted are reached.
There is no highest. If the clock is the first one, the ages left are :math:`k s_i`,
which :math:`a` makes up for, and :math:`k \to 0` does the same.

*Proof that 3 is needed.* If every :math:`k` is below :math:`V`, then :math:`V` is
finite, and by continuity in :math:`t` the values at :math:`t < 1` come as near to it
as wanted. (:math:`V` is reached: by 1 and the first page's Theorem 2 at
:math:`t = 1`; its proof uses finite ends only of the rows that have them.)

*Proof that they are enough.* Consider :math:`\beta > 0` and the closed range
:math:`0 \le t \le 1`. It is shown below that along any sequence that leaves every
closed and bounded part of it, :math:`L \to -\infty` on a part of the sequence. As
:math:`L` is continuous with values in :math:`[-\infty, \infty)`, it then has a
highest point there. If one has :math:`t < 1`, it is a best answer. If all have
:math:`t = 1`, the highest value is :math:`V`, and 3 gives a :math:`t < 1` with it.

Go to a part on which :math:`t \to t_0`, :math:`\beta \to \beta_0 \in [0, \infty]`.
Each age tends to its age at :math:`t_0`, which can be 0 only at an end. Let
:math:`M_\varphi` be the largest value of :math:`\varphi`.

- :math:`\beta_0 = 0`. The failures add at most :math:`N(\log \beta + \log
  M_\varphi) \to -\infty`, the ranges at most 0.
- :math:`0 < \beta_0 < \infty`, so :math:`|a| \to \infty`. If some failure's age
  has a limit above 0, its :math:`|W| \to \infty` and its density goes to 0. If none
  has, all failures read 0 on the clock of the end :math:`t_0`. By 2 some unit running
  or start of an interval does not, and its :math:`W` less a failure's goes to
  infinity. So either the failure's :math:`|W| \to \infty`, or the other row's
  :math:`W \to \infty` and its chance to outlive that goes to 0.
- :math:`\beta_0 = \infty`, *some failure's age has a limit above 0*. Let :math:`a /
  \beta \to m \in [-\infty, \infty]`. The range of some row at :math:`t_0` does not
  hold :math:`m`: by 1 if :math:`m` is finite, and that failure's if not. Its ends
  converge, so from some point on every time in it is at least :math:`\delta > 0` from
  :math:`a / \beta`, and by Lemma 2 the row adds at most :math:`n_i (C + \log^+ \beta -
  B \delta \beta)`. The others add at most :math:`N(\log \beta + |\log M_\varphi|)`. The
  sum goes to :math:`-\infty`.
- :math:`\beta_0 = \infty`, *no failure's age has.* Say :math:`t_0 = 1` and all failures
  have :math:`s = 0`. Their log ages are :math:`\log(1 - t) + \log h_e`. Put :math:`m =
  a / \beta - \log(1 - t)`. By 2 some unit running or start has a reading above 0, whose
  log age less :math:`\log(1 - t)` goes to infinity. If :math:`m` stays bounded above on a
  part, that row's :math:`W / \beta \to \infty`, and it adds at most :math:`n (C - B
  W)`, which beats :math:`N \log \beta`. If :math:`m \to \infty`, a failure's
  :math:`W = \beta (\log h_e - m)` does the same. :math:`t_0 = 0` is alike.
  :math:`\blacksquare`

**Corollary.** *3 holds of itself where some exact failure has not been on the second
clock at all and another has:* then :math:`V = -\infty`.

**Deciding 1.** Two failures that differ have one combined age at :math:`k = (h_1 -
h_2) / (s_2 - s_1)` alone, and none if :math:`s_1 = s_2` but for :math:`t = 1`.
Failures all alike leave, from each other row, one linear inequality in :math:`k`. Both
are decided in whole-number arithmetic on the numbers given.

**Theorem 2.** (Exponential.) *With an exact failure, any censoring, no late entry and no
covariates there is a best answer if and only if 2 and 3 hold.*

*Proof.* As Theorem 1, with :math:`\beta = 1`: only the second case of the last part is
left, and 1 is used in the others alone. :math:`\blacksquare`

**Theorem 3.** (Gamma, failures alone.) *There is a best answer if and only if 1 holds and
some* :math:`k` *has* :math:`D(t) \le D(1)`, *where* :math:`D(t)` *is the log of the
mean of* :math:`T_i(t)` *less the mean of* :math:`\log T_i(t)`.

*Proof.* At fixed :math:`t` and shape :math:`\alpha` the best scale has a closed form, and
the highest is :math:`N G(D(t))` and a constant, :math:`G(d) = \sup_{\alpha > 0} (\alpha
\log \alpha - \alpha - \log \Gamma(\alpha) - \alpha d)`. As :math:`\alpha \log \alpha -
\alpha - \log \Gamma(\alpha) = \tfrac12 \log(\alpha / 2 \pi) + O(1 / \alpha)`, which
rises without limit, and tends to :math:`-\infty` as :math:`\alpha \to 0`, the top is
reached for :math:`d > 0`, and :math:`G(0) = \infty`. A supremum of falling lines falls,
strictly here. :math:`D \ge 0`, and it is 0 only where all ages are one. It is
continuous on :math:`[0, 1]`, infinite where some ages are 0 and others not. (All are 0 at
an end only if a clock reads 0 on every row.) So the best answers are where :math:`D` is
least, if that is above 0, and the condition says that some such :math:`t` is below 1.
:math:`\blacksquare`

**Proposition 1.** *With late entry as well, 1 is needed (not for an Exponential). With no
exact failure, but some unit known to have failed, there is no best answer if at some*
:math:`k` *one age is inside every range, at no end of it (again not for an Exponential, whose
shape is held).*

*Proof.* An entry divides by a chance of at most 1, and so only raises what the proof above
shows to have no limit. In the second case every row's chance goes to 1 along that path,
and no parameters give them all, as the chance of a unit known to have failed is below 1.
:math:`\blacksquare`

**Proposition 2.** (Found failed after a late entry.) *A unit that entered at the readings* :math:`(h_l, s_l)` *and was
found failed at* :math:`(h_q, s_q)`, *later on at least one clock, failed between them. With the combined ages* :math:`l` *and*
:math:`q` *its row is* :math:`1 - S(q) / S(l)`. *In Proposition 1, and with one effective age in place of a combined one, its
range can be taken as* :math:`(0, q]`: *an age* :math:`T^* \le l` *serves too, also at an end,* :math:`k = 0` *or the second clock
alone, where* :math:`q = l`.

*Proof.* Let first :math:`q > l` at that :math:`k`, below infinity. Along the path of the proof of Theorem 1,
:math:`W_q - W_l = (\beta + u) \log(q / l) \to \infty` for :math:`l > 0`. If :math:`T^* \le l`, :math:`W_l` does not go to
:math:`-\infty`. Then :math:`S(q) / S(l) \to 0`, and the row tends to 1:

- for a Weibull the log of the ratio is :math:`-e^{W_l} (e^{W_q - W_l} - 1)`;
- for a LogLogistic the ratio is at most :math:`(1 + e^{-W_l}) \, e^{-(W_q - W_l)}`;
- for a LogNormal the hazard at :math:`W` rises without limit in :math:`W` and is above a constant from :math:`W_l` on, so that
  its integral from :math:`W_l` to :math:`W_q` goes to infinity;
- for a Gamma of the shape :math:`\beta \to \infty` and the mean :math:`T^*` the hazard at an age rises with the age, and at
  :math:`T^*` it goes to infinity, as :math:`\sqrt \beta` does.

If :math:`l < T^* \le q` the row is an interval that holds :math:`T^*`, over :math:`S(l) \le 1`.

*At the second clock's end* take :math:`\beta = k` and the scale :math:`k s^*`, as in the proof of Theorem 1. A reading with
:math:`s < s^*` has :math:`W \to -\infty`, one with :math:`s = s^*` has a limit, and one with :math:`s > s^*` has :math:`W \to
\infty`. If :math:`s_l < s^* \le s_q`, :math:`W_l \to -\infty` and :math:`W_q` does not: the chance is above a constant. If
:math:`s_l \ge s^*`, :math:`W_l` does not go to :math:`-\infty`. Where :math:`s_q > s_l`, :math:`W_q - W_l \to \infty`, and the row
tends to 1 as above. Where :math:`s_q = s_l`, :math:`h_q > h_l`, and

.. math:: W_q - W_l = k \log \left( 1 + \frac{h_q - h_l}{k s_l + h_l} \right) \to \frac{h_q - h_l}{s_l} = \delta > 0 .

Let :math:`c` be a number that :math:`W_l` stays above. The row is then at least :math:`1 - e^{-e^c (e^{\delta'} - 1)}` for a Weibull,
for a :math:`\delta'` between 0 and :math:`\delta` from some :math:`k` on, and :math:`1 - e^{-\delta' \lambda(c)}` for a LogNormal,
:math:`\lambda` its hazard, which rises. For a LogLogistic the hazard in :math:`W` is :math:`1 / (1 + e^{-W})`, which rises too, and it is the same. For a Gamma of the shape
:math:`k^2` and the mean :math:`k s^*` the hazard at that age is at least a number times :math:`1 / s^*`, as the spread is
:math:`s^*`, and it rises with the age; the width of the row in ages is :math:`h_q - h_l`. So in each the row keeps a chance above a constant, and
the :math:`N \log k` of the failures has no limit. (The failures of a Gamma have :math:`N \log k` as well: the density of each on the
first clock's scale is that of an age with a spread of :math:`s^*`, times :math:`1 + k s / h`, of order :math:`k`.) :math:`k \to 0`
is the same with the clocks exchanged.

*With no exact failure* the age is inside every range, at no end of it, so it is so for every :math:`k` near that one too, and
:math:`q > l` at those between the ends. :math:`\blacksquare`

*Not proven:* that conditions like these are enough with covariates, with late entry, or
with no exact failure; and any "if and only if" for a Gamma with units running or found
failed. There a best answer is known to exist only where Theorem 11 proves it of the fit.

Two clocks: one best answer?
----------------------------

**Theorem 4.** (Exponential.) *With* :math:`u` *the rate and* :math:`v = k u` *the
log-likelihood is concave on* :math:`u, v \ge 0`, *for any censoring and late entry. If
the readings of two failures (or units found failed, or widths of intervals) are not in
one proportion it is strictly concave: one best answer, no lower peak.*

*Proof.* The cumulative hazard at :math:`(h, s)` is :math:`c = u h + v s`. Up to constants
a failure adds :math:`\log c - c`, a unit running :math:`-c`, an entry :math:`+c`, a unit
found failed :math:`\log(1 - e^{-c})`, and an interval :math:`-c_l + \log(1 - e^{-(c_r -
c_l)})`. :math:`\log c` and :math:`\log(1 - e^{-c})` are strictly concave, the second
derivative of the latter being :math:`-1 / ((1 - e^{-c})(e^c - 1))`, and :math:`c` is linear.
Two readings in different proportions fix :math:`(u, v)`. :math:`\blacksquare`

**Theorem 4a.** (All in one proportion.) *Let all those readings and widths be multiples of one*
:math:`(h_0, s_0)`, *and let* :math:`(H, \Sigma)` *be the total by weight of the readings of the failures and the
units running and of the starts of the intervals, less those at entry. Let* :math:`h_0, s_0 > 0`. *If*
:math:`\Sigma h_0 > H s_0` *the best is at* :math:`k = 0` *(if there is one). If* :math:`\Sigma h_0 < H s_0`
*there is none:* :math:`k` *goes to infinity. If they are equal every* :math:`k` *is equally good, and the
fit refuses the data.*

*Proof.* The log-likelihood is a function of :math:`c = u h_0 + v s_0` less :math:`u H + v \Sigma`. For fixed
:math:`c` the points are the segment from :math:`(c / h_0, 0)` to :math:`(0, c / s_0)`, on which the linear part
goes from :math:`c H / h_0` to :math:`c \Sigma / s_0`. The less of the two is at the best end, and :math:`k` is 0 at
the first and infinite, not in the model, at the second. :math:`\blacksquare`

*With one of* :math:`h_0, s_0` *equal to 0* the statement holds as it stands. If :math:`s_0 = 0`, :math:`v` is only in :math:`-v
\Sigma`, so :math:`k = 0` is best where :math:`\Sigma > 0`. If :math:`h_0 = 0`, :math:`u` is only in :math:`-u H`, so there is
no best where :math:`H > 0`.

**Theorem 5.** (Gamma, failures alone.) *The best* :math:`k` *is that of the Exponential, and
there is no lower peak.*

*Proof.* The Exponential's highest at :math:`t` is :math:`-N D(t)` and a constant, by the
closed form of its rate. Along the rays :math:`v / u` fixed, a strictly concave function of
:math:`(u, v)` has highest values that rise to the best ray and fall after it: for three
rays the best points of the outer two are joined by a segment that crosses the middle one,
where the function is above the lesser of the two. So :math:`D` falls and then rises.
:math:`G(D)` rises and falls with it, and :math:`\alpha` and the scale have one best value at
each :math:`t`: :math:`\alpha \log \alpha - \alpha - \log \Gamma(\alpha)` is strictly concave, its second derivative
being :math:`1 / \alpha - \psi'(\alpha) < 0`. (The failures use the clocks at different rates, or the fit was refused.)
:math:`\blacksquare`

**Theorem 4b.** (Weibull, LogNormal, LogLogistic: not one.) *Take 20 failures at* :math:`(1, 1)`, *one at*
:math:`(0, 1000)` *and one at* :math:`(1000, 0)`. *For each of the three families there are at least two best answers, at
some* :math:`k^* \neq 1` *and at* :math:`1 / k^*`.

*Proof.* There is a best answer: the Corollary gives 3 of Theorem 1, no :math:`k` gives the three one age, and 2
holds as neither clock reads 0 on every failure. Going from :math:`k` to :math:`1 / k` divides all ages by
:math:`k` and swaps the last two units, which count alike. So the highest log-likelihood :math:`P(k)` at :math:`k` is, with the
known terms of Lemma 1 left out, that at :math:`1 / k`. It is enough that :math:`k = 1` is not best, that is, that
:math:`P(1 / 999) > P(1)`.

At :math:`k = 1 / 999` the ages are :math:`1000 / 999` twenty-one times and 1000 (and a little), 999 times it: in logs, 21
points at 0 and one at :math:`L = \log 999 = 6.9068`. At :math:`k = 1` the ages are 2 and 1000: 20 points at 0 and two
at :math:`l = \log 500 = 6.2146`. Moving all points together changes nothing, and multiplying them by :math:`c`
changes the highest by :math:`-22 \log c`.

- *LogNormal.* The highest is :math:`-11 \log` of the variance and a constant. The variances are :math:`21 L^2 / 484`
  and :math:`40 \, l^2 / 484`, and :math:`21 L^2 = 1001.8 < 1544.8 < 40 \, l^2`.
- *Weibull.* At the best scale and with :math:`x` the shape times :math:`L` or :math:`l`, the two are, but for one constant,

  .. math::

      -22 \log L + 22 \log x + x - 22 \log \frac{21 + e^x}{22} , \qquad
      -22 \log l + 22 \log x + 2x - 22 \log \frac{20 + 2 e^x}{22} .

  The first is at least :math:`-22 \log L + 13.74`, its value at :math:`x = 2.6`. The second is concave in :math:`x`. At
  :math:`x = 2.35` it is :math:`-22 \log l + 9.817`, with the slope 0.101, and at 2.4 its slope is below 0. So it is at most
  :math:`-22 \log l + 9.83`. As :math:`22 \log(L / l) = 2.33` at most, the first is higher by more than 1.5.
- *LogLogistic.* Write :math:`\lambda(w) = -w - 2 \log(1 + e^{-w})` for the log density, and :math:`x` as before. At :math:`k = 1`,
  :math:`\lambda(x - a) \le -(x - a)` for the two far units, so the highest is at most :math:`-22 \log l + \max_x (22 \log x - 2x) +
  \max_a (20 \lambda(-a) + 2a)`. The first is at :math:`x = 11`, 30.754, and the second at :math:`\tanh(a / 2) = 1/10`,
  :math:`-27.525`: together at most :math:`-22 \log l + 3.23`. At :math:`k = 1 / 999`, :math:`x = 22` and :math:`\tanh(a / 2) = 1/21` give
  :math:`22 \log 22 + 21 \lambda(-a) + \lambda(22 - a) = 16.938`, so the highest is at least :math:`-22 \log L + 16.93`. That is higher by more
  than 11.3. :math:`\blacksquare`

So with these families a climb can stop on either side. Change the weight of one of the two far units a little, and
both are still peaks and one can be lower than the other, as the highest at each :math:`k` moves continuously with the weights:
no climb is sure of the best of two peaks in general.

Ageing since a service
----------------------

With :math:`\sigma(u)` the time since the last service at age :math:`u`, and the
exponential rate, :math:`v(b) = \int_0^x e^{b \sigma(u)} du = \sum_j (e^{b g_j} - 1) / b`
over the item's gaps :math:`g_j`. A failure adds the log density of :math:`y = \log v`
and :math:`b s_i - y_i(b)`, :math:`s_i` its last gap.

**Lemma 2.** :math:`y(b)` *bends up, and its slope lies between 0 and the longest gap* :math:`m`.
*With* :math:`M` *gaps of that length and* :math:`K` *gaps in all,* :math:`y = b m - \log b +
\log M + o(1)` *as* :math:`b \to \infty`, *and* :math:`y = -\log|b| + \log K + o(1)` *as*
:math:`b \to -\infty`.

*Proof.* The slope of :math:`y` is the mean of :math:`\sigma` with the weights :math:`e^{b
\sigma}`, and the second derivative its variance. The rest is read off the sum.
:math:`\blacksquare`

**Lemma 3.** *Let* :math:`\Delta` *be the distance between the least and the largest* :math:`y`
*of the exact failures, for a Weibull, LogNormal, LogLogistic or Gamma. The highest value of
their* :math:`\sum n_i [\log \beta + \eta(W_i)]` *is* :math:`-N \log \Delta + O(1)`, *with
bounds that hold for all* :math:`\Delta > 0` *(for a Gamma, all* :math:`0 < \Delta \le 1`; *it
is bounded above for larger ones).*

*Proof.* At least: with :math:`\beta = 1 / \Delta` and :math:`a / \beta` inside, every
:math:`|W| \le 1`. At most: one of the two outer failures has :math:`|W| \ge \beta \Delta /
2`, so the sum is at most :math:`N \log \beta + N \log A - n B \beta \Delta / 2`, whose top over
:math:`\beta` is :math:`-N \log \Delta` and a constant. For a Gamma the sum is :math:`N G(D)`,
:math:`G(d) = -\tfrac12 \log d + O(1)` as :math:`d \to 0`, and :math:`D` lies between two
multiples of :math:`\Delta^2`. :math:`\blacksquare`

**Theorem 6.** (Exponential life, exponential rate.) *Let there be failures and units running, and
late entry or not. Let* :math:`\sigma_0` *and* :math:`\sigma_1` *be the least and the greatest
time since a service (its lower and upper limit) at which any item was watched;*
:math:`\sigma_0 = 0` *without late entry. There is a best answer if and only if some failure
came at a time since a service below* :math:`\sigma_1`, *and some at one above*
:math:`\sigma_0`. *It is the only one, and there is no lower peak.*

*Proof.* With :math:`a` the log of the life's rate the log-likelihood is :math:`N a + b \sum n_i
s_i - e^a V(b)`, :math:`V(b) = \sum n_j \int e^{b \sigma(u)} du` over the time each item was
watched. :math:`\log V` bends up strictly (Lemma 2's proof), so :math:`e^{a + \log V(b)}` is a
convex function and the whole is concave, strictly so. At the best :math:`a` it is :math:`-N \log
V(b) + b \sum n_i s_i` and a constant. As :math:`b \to \infty`, :math:`V` lies between two multiples
of :math:`e^{b \sigma_1} / b`, so this is :math:`-b \sum n_i (\sigma_1 - s_i) + N \log b + O(1)`.
It goes to :math:`-\infty` if some :math:`s_i < \sigma_1`, and to infinity if none is. As
:math:`b \to -\infty` it is, in the same way, :math:`-|b| \sum n_i (s_i - \sigma_0) + N \log |b| +
O(1)`. A concave function that falls to :math:`-\infty` both ways has a highest point.
:math:`\blacksquare`

**Theorem 7.** (Enough, any censoring, no late entry.) *Take an exact failure and*
:math:`m_i, K_i, s_i` *of each: its item's longest gap, number of gaps and last gap. For an
Exponential life there is a best answer if some* :math:`s_i < m_i`. *For a Weibull, LogNormal or
LogLogistic there is one if some* :math:`s_i < m_i`, *two failures have different* :math:`m_i`,
*two have different* :math:`K_i`, *and at no* :math:`b` *does one effective age suit every row.*

*Proof.* On a bounded range of :math:`b` the ages stay above 0 and are continuous, and the first
three cases of Theorem 1 hold as they are. For :math:`|b| \to \infty` leave the ranges out: they add
at most 0. For the Exponential the failures' densities are bounded. For the others Lemma 3
bounds them by :math:`-N \log \Delta + C`. The known term is, by Lemma 2,

.. math::

    \sum n_i (b s_i - y_i) = -b \sum n_i (m_i - s_i) + N \log b + O(1)
    \quad (b \to \infty), \qquad
    -|b| \sum n_i s_i + N \log |b| + O(1) \quad (b \to -\infty) .

As :math:`b \to \infty`, :math:`\Delta` is at least a multiple of :math:`b`, as two :math:`m_i`
differ; as :math:`b \to -\infty` it is at least a constant, as two :math:`K_i` do. So the sum goes to
:math:`-\infty` both ways. :math:`\blacksquare`

The two extra conditions are not for the proof's convenience:

**Theorem 8.** (Failures alone: both ends.) *Let every row be an exact failure of a Weibull,
LogNormal, LogLogistic or Gamma life, and let the lists of gaps, order apart, not all be the same.
Write* :math:`E = \sum n_i (m_i - s_i)`, :math:`S = \sum n_i s_i`. *Let* :math:`g^*` *be the longest,
and* :math:`g_*` *the shortest, gap that is not in every list equally often.*

*As* :math:`b \to \infty` *the highest log-likelihood at* :math:`b`

1. *has a limit from above and below (is bounded) if the* :math:`m_i` *differ and* :math:`E = 0`, *and
   goes to* :math:`-\infty` *if they differ and* :math:`E > 0`;
2. *if the* :math:`m_i` *are one* :math:`m`, *not equally often in each, goes to infinity if* :math:`E =
   0` *and to* :math:`-\infty` *otherwise;*
3. *if* :math:`m` *is equally often in each, goes to infinity if* :math:`N (m - g^*) \ge E`, *and to*
   :math:`-\infty` *otherwise.*

*As* :math:`b \to -\infty` *it goes to infinity if the* :math:`K_i` *are all one and* :math:`N g_* \ge
S`, *and to* :math:`-\infty` *otherwise.*

*Proof.* It is :math:`-N \log \Delta` and the known term above, within a constant (for a Gamma and a
large :math:`\Delta`, at most that; then the bounds are only from above, in the first line). If the :math:`m_i` differ, :math:`\log \Delta = \log b
+ O(1)`, which takes the :math:`N \log b` away: :math:`-bE + O(1)`. If they are one and the
:math:`M_i` differ, :math:`\Delta` tends to a constant above 0: :math:`-bE + N \log b + O(1)`. If the
:math:`M_i` are one too, the log ages differ by :math:`\log(1 + \ldots)` of sums whose first terms that
differ are :math:`e^{-b (m - g^*)}`: :math:`\log \Delta = -b (m - g^*) + O(1)`, and the whole is
:math:`b [N (m - g^*) - E] + N \log b + O(1)`. For :math:`b \to -\infty`, :math:`|b| v_i = K_i -
\sum_j e^{-|b| g_j}`. If two :math:`K_i` differ the whole is :math:`-|b| S + N \log |b| + O(1)`, and
:math:`S > 0`. If not, :math:`\log \Delta = -|b| g_* + O(1)`, and it is :math:`|b| [N g_* - S] + N
\log |b| + O(1)`. :math:`\blacksquare`

*Example.* Failures with the gaps (3, 10) and (10, 1), one each: :math:`m = 10` once in both,
:math:`g^* = 3`, :math:`E = 9`, :math:`N (m - g^*) = 14`. There is no upper limit, though no finite
:math:`b` gives the two one age (for :math:`b \neq 0`, :math:`(e^{3b} - e^b) / b > 0`, and 13 is not
11).

**Theorem 9.** (Power rate.) *With* :math:`r(\sigma) = 1 + (\sigma / \theta)^p`, *and* :math:`\theta = \infty`, *no effect, one of the values it can
take:*

1. *With* :math:`p` *held, an exact failure, any censoring and no late entry, a Weibull,
   LogNormal or LogLogistic has a best answer if and only if no* :math:`\theta`, *0 and infinity
   among them, gives one effective age that suits every row, and some* :math:`\theta > 0` *does at
   least as well as the limit at 0. For an Exponential the first is not needed.*
2. *With both free there is no upper limit if some failure is at the longest time since a service
   of any row.*

*Proof.* 1. The effective age is :math:`x + \kappa U`, :math:`\kappa = \theta^{-p}`, :math:`U = \sum
g^{p+1} / (p + 1)`: two clocks, both above 0 for every reading (but the start of an interval at age 0,
which is a unit found failed). The known term is :math:`\sum n_i \log[(1 + \kappa s_i^p) / (x_i + \kappa
U_i)]`, bounded and continuous for :math:`0 \le \kappa \le \infty`. Add it to :math:`L`, and the proof of
Theorem 1 holds; its condition 2 always does, and :math:`\kappa = 0` is the model with no effect. 2. Let
:math:`m` be that time and :math:`(m / \theta)^p = \sqrt p`, :math:`p \to \infty`. A gap adds at most
:math:`m \sqrt p / (p + 1) \to 0` to an age, so with the life's parameters fixed every row's term but the
rates converges. No rate is below 1, and that of the failure at :math:`m` is :math:`1 + \sqrt p`.
:math:`\blacksquare`

*Not proven:* any condition with :math:`\theta` held or both free, but for the second statement; late
entry, but for Theorem 6.

*One best answer?* **False** for a Weibull with the exponential rate: a computation finds two peaks, near
:math:`b = 0.38` and :math:`b = 15.8`, on the data ``TWO_PEAKS`` of
``tests/univariate/test_profile_proof.py``. For the power rate: not proven.

Convergence
-----------

**Theorem 10.** *Where Theorem 4 (with a best answer that has* :math:`k > 0`\ *) or Theorem 6 gives one
best answer, the climb of the first page's Theorem 4 converges to it from any start as good as which the
points are inside the parameter range, for two clocks: from any start better than every point with*
:math:`u = 0` *or* :math:`v = 0`.

*Proof.* The function is strictly concave with a highest point, so the points at least as good as the
start are closed and bounded, and inside the range by the condition on the start. One point has a slope
of zero. The first page's proof uses nothing else. :math:`\blacksquare`

For all the other models this is **false or not proven**: a climb gathers at points whose slope is zero,
which can be a lower peak. There the fit starts from the best of a grid, which proves nothing, and the next
section is what is had.

The fit in hand
---------------

Now :math:`z_i = a + \gamma' x_i + \beta y_i(q)` for each reading (:math:`a` with its sign changed), covariates
included, :math:`q` the free number, and a row's term :math:`\ell_i` is a concave function of its
:math:`z`, or of its two together (the first page, Lemma 1).

**Theorem 11.** (One ceiling at every q.) *Take any point* :math:`(a_0, \gamma_0, \beta_0, q_0)` *and the slopes*
:math:`\rho_i` *of the terms there, and suppose* :math:`\sum n_i \rho_i = 0` *and* :math:`\sum n_i \rho_i x_i = 0`.
*Let* :math:`S(q) = -\sum n_i \rho_i y_i(q)` *and* :math:`B = \sum n_i (\ell_{i0} - \rho_i z_{i0})`. *Then for all
parameters*

.. math::

    \ell \le B + N \log \beta - \beta S(q) + C(q) , \qquad \text{and so} \qquad
    \ell \le B + N \log \frac{N}{S(q)} - N + C(q) \quad \text{if } S(q) > 0 .

*Proof.* :math:`\ell_i \le \ell_{i0} + \rho_i (z_i - z_{i0})`. Add up; the terms in :math:`a` and
:math:`\gamma` cancel. The top over :math:`\beta` is at :math:`N / S`. :math:`\blacksquare`

*Variants.* For an Exponential :math:`\beta = 1`. For a Gamma, failures alone, and any :math:`e_i > 0` with
:math:`\sum n_i e_i = N` and :math:`\sum n_i e_i x_i = \sum n_i x_i`, the inequality :math:`-e^z \le -\alpha e_i
(1 + z - \log(\alpha e_i))` gives :math:`\ell \le N G(S(q) / N) + C(q)`, :math:`S = \sum n_i (e_i - 1) y_i -
\sum n_i e_i \log e_i`. With no exact failure, :math:`N = 0`, two such points give two lines in :math:`\beta`,
:math:`B_1 - \beta S_1` and :math:`B_2 - \beta S_2`; if :math:`S_2 > 0` the lower of them is at most :math:`B_1 +
\tau (B_2 - B_1)` where :math:`B_2 > B_1`, with :math:`\tau = S_1^- / (S_1^- + S_2)` and :math:`S_1^- = \max(-S_1,
0)`, and at most :math:`B_2` where not.

**Theorem 12.** (A range of q.) *Let each* :math:`y_i` *bend one way between* :math:`q_0` *and* :math:`q_1`, *and
let* :math:`C` *be a sum of functions that do. Replace each by its tangent at* :math:`q_0` *or its chord,
whichever makes the ceiling larger. The result is a ceiling whose highest value on the range is at one of its two
ends.*

*Proof.* A function that bends up is above its tangents and below its chords; one that bends down, the other way
round. So :math:`S` is at least a straight line and :math:`C` at most one. :math:`-N \log` of a positive straight
line bends up, :math:`N G` does too (:math:`G` is a supremum of lines), and a function that bends up is highest at
an end. For the pair, :math:`\tau` is 0 or a ratio of straight lines whose denominator is not 0, which goes one way;
and there is no :math:`C`. :math:`\blacksquare`

*The bends used.* :math:`\log((1 - t) h + t s)` bends down in :math:`t`; :math:`\log(h + k s)` bends up in
:math:`\log k`; :math:`y(b)` bends up (Lemma 2); with :math:`\theta` held, :math:`y(p) = \log \sum g_j (1 + e^{p
\log(g_j / \theta) - \log(p + 1)})` bends up, the exponents being convex and the log of a sum of exponentials of
convex functions convex.

**The cover.** The code makes ranges that touch, from one end of :math:`q` to the other, and settles a range when
Theorem 12's two numbers are at most :math:`5 \cdot 10^{-7}` above the fit's log-likelihood; it halves any other. The
ends are:

- *a closed end* (:math:`t = 0, 1` with no reading of 0; :math:`p = 0`): a fit there, and a range from it;
- *a clock with readings of 0*: the slopes of the log ages in :math:`\log k` rise to 1 or stay at 0, so on the
  whole half-line :math:`S` is at least a straight line, which must not fall;
- :math:`b \to \infty`: with :math:`y_i = b m_i - \log b + e_i`, :math:`e_i` lies between :math:`\log[M_i (1 - e^{-b_0
  m_i})]` and :math:`\log[M_i + \sum_{g < m_i} e^{-b_0 (m_i - g)}]` for all :math:`b \ge b_0`. So :math:`S \ge A + b
  T`, :math:`T = -\sum n_i \rho_i m_i`, and the ceiling is at most a constant and :math:`-N \log(A + bT) + N
  \log b - bE`, whose slope is :math:`N A / (b (A + bT)) - E`. For :math:`T \ge 0` and :math:`S > 0` that falls in
  :math:`b` or is negative, so a slope of at most 0 at :math:`b_0` stays so, and settles the half-line. The code asks
  for that; a slope above 0 settles nothing unless :math:`E = 0`. Then, with :math:`T > 0`, the ceiling goes one way,
  to :math:`-N \log T`. For an Exponential the ceiling is a constant and :math:`N \log b - b T - b E`, which falls from
  where :math:`T + E \ge N / b`. For a Gamma :math:`G(d) \le -1 - \log d`, as :math:`\alpha \log \alpha - \alpha \le \log
  \Gamma(\alpha + 1)` (the two are equal at 0, and the slope of their difference, :math:`\psi(\alpha + 1) - \log \alpha`, is
  above 0) and :math:`\log(\alpha d) \le \alpha d - 1`; so its ceiling is at most a constant and what is bounded above.
  With no exact failure both :math:`S_1` and :math:`S_2` are at least such lines; if neither falls, they are at least what the
  lines are at :math:`b_0`, and the pair's bound falls as either rises;
- :math:`b \to -\infty`: :math:`\log(|b| v_i)` rises to :math:`\log K_i`, and the known term falls from where
  :math:`|b| \sum n_i s_i \ge N`;
- :math:`p \to \infty` *with* :math:`\theta` *held.* If no gap is longer than :math:`\theta` and every failure came before
  :math:`\theta`, :math:`(g / \theta)^p / (p + 1)` falls, so that for all :math:`p \ge p_0` each log age is between what it is at
  :math:`p_0` and :math:`\log \sum g_j`, that of no effect, and each rate is at most what it is at :math:`p_0`: that bounds :math:`S` below and
  :math:`C` above on the whole half-line. If not, a log age rises by at least its slope at :math:`p_0` (it bends up) and by at
  most :math:`\max(\log(m_i / \theta), 0)` for each unit of :math:`p`, and the log of a rate by at most :math:`\max(\log(s_i / \theta), 0)`. So
  :math:`S` is at least a straight line, which must not fall, and :math:`C` does not rise where :math:`\sum n_i [\max(\log(s_i / \theta), 0)
  - y_i'(p_0)] \le 0`.

**An edge that the model does not have.** The best at such an edge (:math:`k` at infinity, a shape of 0, :math:`p = 0`
with :math:`\theta` held) was found by a search, so its value is only a floor of the best there. What the fit is compared with
is a ceiling of it:

- the ceiling of Theorem 11 at the edge itself, from the tangents where the search stopped;
- for an Exponential at :math:`u = 0`, the value and the gap of tangent planes in :math:`v`, in which it is concave;
- for a Weibull with late entry, at its best scale: the log of the hazard is linear in :math:`(\log \beta - a, \beta)`, so
  the log-likelihood is concave in the two and its highest over the first is concave in :math:`\beta`. If
  :math:`\beta_1` does best of three shapes :math:`\beta_0 < \beta_1 < \beta_2`, the whole is below the lines through the
  first two and the last two, drawn on past :math:`\beta_1` as far as the third.

*There is none* where the edge :math:`t = 1` is shown to be above every :math:`t < 1`. Take the tangents at the best there,
of value :math:`V`. Theorem 11's ceiling is then :math:`V` at :math:`t = 1`, and Theorem 12's, from there to :math:`t`, is a convex
function of :math:`t`. If it is below :math:`V` at some :math:`t_1`, it is below :math:`V` from :math:`t_1` up to the edge. With no exact
failure :math:`N = 0`: at a shape :math:`\beta` the ceiling is :math:`V - \beta S(t)`, with :math:`S(1) = 0`, and :math:`S` is at least a
straight line that is 0 at the edge. If that line is above 0 at :math:`t_1`, every shape is below :math:`V` from :math:`t_1` up to the edge.
The rest, :math:`t \le t_1`, is a cover with a target below :math:`V`.

**An Exponential on two clocks** needs no cover. Its log-likelihood is concave in the rates :math:`u` and :math:`v = k u` (Theorem 4, any
censoring and late entry), so each tangent plane is a ceiling of it. Take places next to the fit, some weights :math:`c_j \ge 0` of sum 1, and
let the mix of the slopes be 0 in :math:`u` and at most 0 in :math:`v`: no parameters are above the mix of the planes at :math:`u = v =
0`. (For a fit with :math:`k > 0` the mix is 0 in both, which is Theorem 5 of the first page. For one at :math:`k = 0` the places have
:math:`v = 0` and slopes in :math:`v` of at most 0.) If moreover on each way out of the quarter :math:`u, v \ge 0` some plane falls, the points as
good as the fit are bounded, and closed, as the log-likelihood goes to :math:`-\infty` where a failure's hazard goes to 0. So there is a highest point, and it has
:math:`u > 0` if the edge :math:`u = 0` is below the fit.

So in Theorem 1's condition 3 :math:`V` is a ceiling where a best answer is claimed, and a value that is
reached where it is denied.

**Theorem 13.** (What a cover proves.) *If every range and end is settled, no parameters are more than*
:math:`10^{-6}` *above the fit. If moreover there is an exact failure, and the ceilings of the ends that the model
does not have are below the fit, there is a best answer.*

*Proof.* The first is Theorems 11 and 12. For the second, the values of :math:`q` with a point as good as the fit are
in a closed range :math:`I` inside the model, on which the ages of the rows that count are above 0 (or a clock's end
is settled below the fit). :math:`S` has a least value :math:`S_{\min} > 0` on :math:`I`, so there :math:`\ell \le B' + N
\log \beta - \beta S_{\min}`, and the points above any level have :math:`\beta` between two numbers above 0. Suppose
the points above the fit's level were not bounded: :math:`|(a_j, \gamma_j)| \to \infty`, :math:`q_j \to q`. Take a level
below them all that a fixed :math:`(a', \gamma', \beta')` keeps at every :math:`q` in :math:`I`. At each :math:`q_j` the points
above it are a convex set that holds the segment from the fixed point to the :math:`j`-th. In the limit a ray from
the fixed point, with :math:`\beta` constant along it, stays above the level at :math:`q`. Along it a row's
:math:`z` moves by a multiple of a number :math:`x_i' d` that does not depend on :math:`q`; the row's term stays bounded
below just if that is 0 for a failure or an interval, not below 0 for a unit found failed, and not above 0 for one
running. So the same ray stays above some level at :math:`q_0`, where the code found a point with level slopes and a
positive definite second derivative. A concave function bounded below along a ray does not fall along it, against its
one highest point there. So the points are bounded, and a continuous function has a highest value on them.
:math:`\blacksquare`

*With no exact failure* the same holds with :math:`\beta` bounded above by the pair of lines, and with the law of
:math:`\beta = 0` (one chance of failure whatever the age) added: the code asks that its best is below the fit.
*Not proven* there: that the points stay bounded where some reading is 0 on a clock.

**Theorem 14.** (Late entry, Weibull, failures and units running, no covariates.) *At its best scale the log-likelihood
is* :math:`P(t, \beta) = N \log \beta + \beta \sum n_i y_i + C - N \log W` *and a constant,* :math:`W = \sum n_i e^{\beta y_i} -
\sum n_j e^{\beta \lambda_j}`, :math:`\lambda_j` *the log ages at entry. On a rectangle of* :math:`t` *and* :math:`\beta` *replace*
:math:`\log \beta` *by its tangent at the middle; each* :math:`y_i` *in the first sum by its tangent; each* :math:`e^{\beta
y_i}` *by* :math:`e^{c}(1 + \beta \bar y_i(t) - c)`, :math:`\bar y_i` *the chord and* :math:`c` *the value of* :math:`\beta
y_i` *at the middle; and each* :math:`e^{\beta \lambda_j}` *by the surface through the corners of* :math:`e^{\beta \bar \lambda_j(t)}`,
:math:`\bar \lambda_j` *the tangent, that is straight in* :math:`t` *and in* :math:`\beta` *alone. If the* :math:`W` *so got is above 0 at the
four corners, the largest of the four values is a ceiling for* :math:`P` *on the rectangle.*

*Proof.* Log ages bend down in :math:`t`, so tangents are above and chords below them, and :math:`e^x \ge e^c (1 + x -
c)`. :math:`e^{\beta \bar \lambda(t)}` bends up in :math:`t` for fixed :math:`\beta` and in :math:`\beta` for fixed :math:`t`, so
it is below that surface: along two opposite sides first, then between them. Every step makes :math:`P` larger. What
is left is :math:`U - N \log V`, with :math:`U` and :math:`V` straight in each variable alone and :math:`V > 0`, so it
bends up in each alone, and its highest value is at a corner. :math:`\blacksquare`

Shapes above some :math:`\beta_2`: with :math:`j` the oldest unit, :math:`W \ge n_j e^{\beta y_j}(1 - e^{-\beta_2 (y_j -
\lambda_j)})`, so :math:`P \le N \log \beta - \beta g + \ldots` with :math:`g = N y_j - \sum n_i y_i`, which falls from
:math:`\beta = N / g` if :math:`g > 0`, that is, if some failure is younger than the oldest unit (the code asks for
it). Below some :math:`\beta_1`: :math:`W \ge \sum n_i e^{-\beta_1 y_i^-}` over the units seen from new;
if there are none, :math:`W \ge \beta \sum n_i (y_i - \lambda_i) e^{-\beta_1 \lambda_i^-}`, whose :math:`\beta` takes away
:math:`N \log \beta`. Next to an end at which some ages go to 0 those units are left out of :math:`W`, to which each adds
something above 0. The rectangles, strips and ends cover :math:`[0, 1] \times (0, \infty)`, and by the first line of the theorem what is
settled on each holds for every scale.

*A power rate with* :math:`p` *held* is two clocks but for the known term, which moves: :math:`C(t) = \sum n_i [\log(1 - t + t s_i^p) - y_i(t)]` over
the failures. On a rectangle the logs of the rates are replaced by their tangents at the middle and the :math:`y_i` by their chords. That is a straight line in :math:`t` that is not
below :math:`C`, and the proof is the same.

**Rounding.** The slopes :math:`r` that a fit leaves in :math:`(a, \gamma)` are not quite 0. Moving the point of tangency of
row :math:`i` by :math:`x_i' H^{-1} r`, :math:`H` the second derivative, makes them 0 to first order. That moves :math:`B` by
:math:`(a_0, \gamma_0)' r` and terms of the size of :math:`r' H^{-1} r`, and :math:`S` by at most the largest :math:`|y_i|` times
:math:`\sqrt{\sum n_i w_i} \sqrt{r' H^{-1} r}` (Cauchy and Schwarz; :math:`w_i` the terms' second derivatives). The code adds
the first, four times the second and twice the root, and to every sum 64 units in the last place of its terms' sizes.

*An estimate, not a bound:* it is not proven that these allowances cover the second-order terms and the rounding of sums, logs and exponentials in every
case. That would take interval arithmetic. They are estimates, of the order of :math:`10^{-12}` where the ranges are settled
with :math:`5 \cdot 10^{-7}` to spare. A refusal asks for more: it is decided in fractions, or, for :math:`k` to infinity and
:math:`\theta` to 0, with a margin of at least :math:`10^{-7}` and a thousand times the allowance. The slopes and values the ceilings are made of are computed in ordinary double
precision.

**One effective age.** With a rate of ageing the ages are not linear, and whether some rate gives two failures one effective age is
decided in double precision. Let :math:`u = 2^{-53}`, and let the exponential and the logarithm be good to 4 last places. A gap is
the difference of two of the numbers given, so its relative error is at most :math:`u`. In :math:`(e^{bg} - 1) / b` an error in
:math:`b g` counts at most :math:`|b g| + 1` times, and in :math:`g + g (g / \theta)^p / (p + 1)` one in the logarithm of
:math:`g / \theta` counts :math:`p` times. All terms are positive, so a sum of :math:`K` of them adds at most :math:`K u`. An
effective age is therefore good to a relative :math:`(K + 10 (10 + c)) \, 2u`, :math:`c` the largest of :math:`|b g|` or of
:math:`p (1 + |\log (g / \theta)|)`. The code looks at :math:`|b| g \le 20`, unless :math:`b` is held at more. With 100
services that is below :math:`10^{-13}`. A row has to be on its side by a relative :math:`10^{-9}`, and nothing is refused where that is
less than a thousand times the allowance.

Two failures are of one age somewhere between two rates that put them in opposite orders, each by more than four times
the allowance. The code draws two such rates together, along rates that keep a :math:`\theta` that is held. The log of an age
moves by at most :math:`g` per unit of :math:`b`, :math:`1 / \kappa` or the largest :math:`(g / x_0)^p`, the less of the two, per unit of
:math:`\kappa = (x_0 / \theta)^p` (the second serves at :math:`\kappa = 0`; :math:`x_0` is the unit of time) and :math:`1 + |\log(g / \theta)|` per unit
of :math:`p`. So between the two rates no log age moves by more than some :math:`\delta`, and the other rows are asked to be
clear by :math:`4 \delta` more. They are then on their side at the tie itself, wherever between the two it is.

What is proven here
-------------------

.. list-table::
   :header-rows: 1
   :widths: 34 26 20 20

   * - Model and data
     - A best answer exists
     - Only one, and a climb gets there
     - The fit in hand
   * - Two clocks: Weibull, LogNormal, LogLogistic; a failure seen, any censoring
     - Exactly when (Theorem 1)
     - False (4b)
     - Theorems 11 to 13
   * - Two clocks: Exponential; a failure seen, any censoring
     - Exactly when (2)
     - Yes, if the failures' readings are not in one proportion (4, 10); else 4a
     - Tangent planes
   * - Two clocks: Exponential, late entry
     - Only as the fit's proof says
     - Yes, if there is one, with the same condition (4, 10); else 4a
     - Tangent planes
   * - Two clocks: Gamma, failures alone
     - Exactly when (3)
     - One peak (5); convergence not proven
     - Theorems 11 to 13
   * - Two clocks: covariates; no failure seen
     - Only as the fit's proof says
     - Not proven (without covariates, with a failure seen, false: 4b)
     - Theorems 11 to 13
   * - Two clocks: Gamma with other rows
     - Not known
     - Not proven
     - None
   * - Exponential rate: Exponential; failures and units running, late entry or not
     - Exactly when (6)
     - Yes (6, 10)
     - Tangent planes
   * - Exponential rate: Weibull, LogNormal, LogLogistic, any censoring; Gamma, failures alone
     - Enough (7; not the Gamma); what fails at each end (8)
     - False (Weibull); else not proven
     - Theorems 11 to 13
   * - Power rate, :math:`p` held
     - Exactly when (9)
     - Not proven
     - Theorems 11 to 13
   * - Power rate, :math:`\theta` held
     - Only as the fit's proof says
     - Not proven
     - Theorems 11 to 13
   * - Power rate, both free
     - None in the case of 9; else not known
     - Not proven
     - None
   * - Late entry, Weibull: two clocks, or :math:`p` held
     - Only as the fit's proof says
     - Not proven
     - Theorem 14
