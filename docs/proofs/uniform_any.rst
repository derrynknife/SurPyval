:orphan:

The Uniform for Any Data
========================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean in part.** In Lean: Theorems 1, 2, 3, 4, 5, 6, 7, 8, 9 and 10. In Lean
with limits: Lemma 1 (left out: a law that begins at a known age that is the end of its
own window (``Row.Clear``), where the density has no value). Everything else is worked
out here, and Lean has not checked it, also where this page calls it proven. :doc:`/What
Is Proven` says what the difference is.

.. (the end of what Lean has)

*In plain words.* A Uniform has two parameters, its ends :math:`a < b`. On failures at known ages they are the first and the last failure. This page says what they are for any mix of units: failed at a known age, found failed, still running, failed between two ages, each seen through a window of its own or without one. It says when there is a best answer, when there is one only, how to find it, and how to show that no other pair of ends is better.

*What is known already.* That the first and the last failure are the estimates for failures alone is in every textbook. Theorem 3 is the usual argument for a likelihood that is concave in the line :math:`u x + v`, as for a Normal or a Logistic. Bounding a difference of concave functions from above over a triangle, and dropping the triangles that cannot hold the best, is standard in global optimisation (Horst and Tuy 1996). Nothing on this page is claimed as new.

The likelihood
--------------

Unit :math:`i` has the count or weight :math:`w_i > 0` and is seen through the window :math:`W_i = (t_i, r_i]`: it entered at the age :math:`t_i`, :math:`-\infty` for a unit seen from the start, and is in the data only as it failed by :math:`r_i`, :math:`\infty` where nothing of the kind holds. Either it failed at the known age :math:`x_i \in W_i`, or it is known to have failed in a range :math:`S_i = (s_i, e_i] \subset W_i`, shorter than :math:`W_i`: :math:`e_i = r_i` for a unit still running at :math:`s_i`, :math:`s_i = t_i` for one found failed at :math:`e_i`. (A range that is the whole window says nothing, and is left out.)

For an interval :math:`A` let :math:`|A|_{ab}` be the length of what of it lies in :math:`[a, b]`. For :math:`A = (s, e]` that is :math:`\min(b, e) - \max(a, s)`, or 0 where this is below 0.

**Lemma 1.** *The log-likelihood is*

.. math:: L(a, b) = \sum_{\text{ranges}} w_i \log |S_i|_{ab} - \sum_{\text{all}} w_i \log |W_i|_{ab} ,

*where every known age lies in* :math:`[a, b]` *and every* :math:`|S_i|_{ab} > 0`, *and* :math:`- \infty` *elsewhere.*

*Proof.* The chance of an interval is its length in :math:`[a, b]` over :math:`b - a`, and the density at a known age in :math:`[a, b]` is 1 over :math:`b - a`. Each unit adds the log of its chance, or density, over the chance of its window. The :math:`b - a` cancel. :math:`\blacksquare`

So each range adds at most 0. Write :math:`x_{(1)}` and :math:`x_{(m)}` for the first and the last known age, if there is one, and

.. math:: \alpha = \min ( x_{(1)}, \min_{\text{ranges}} e_i ) , \qquad \beta = \max ( x_{(m)}, \max_{\text{ranges}} s_i ) .

:math:`L` is above :math:`- \infty` only for :math:`a \le \alpha` and :math:`b \ge \beta`.

Failures alone
--------------

**Theorem 1.** *Let every unit have failed at a known age, not all at one, and let* :math:`x_{(1)} < r_i` *for every unit that failed at* :math:`x_{(1)}`. *Then no answer is better than* :math:`a = x_{(1)}`, :math:`b = x_{(m)}`, *whatever the windows, counts and weights. The best* :math:`a` *is this one only. So is the best* :math:`b` *if some* :math:`r_i > x_{(m)}`; *if none is, every* :math:`b \ge x_{(m)}` *is as good. If a unit that failed at* :math:`x_{(1)}` *has* :math:`r_i = x_{(1)}`, *the likelihood has no upper limit.*

*Proof.* :math:`L = - \sum w_i \log |W_i|_{ab}`, and no :math:`|W_i|_{ab}` is larger for a narrower :math:`[a, b]` that holds all the ages. So no answer is better. Let :math:`a < x_{(1)}`. For the unit that failed at :math:`x_{(1)}`, :math:`t_i < x_{(1)} < r_i`. So its :math:`|W_i|_{ab}` falls strictly as :math:`a` goes up to :math:`x_{(1)}`. Let :math:`b > x_{(m)}`. For a unit with :math:`r_i > x_{(m)}` the :math:`|W_i|_{ab}` falls strictly as :math:`b` comes down to :math:`x_{(m)}`, as :math:`t_i < x_i \le x_{(m)}`. If there is none, :math:`\min(b, r_i) = r_i` for all, and :math:`b` does not enter.

With :math:`r_i = x_{(1)}` that unit's :math:`|W_i|_{ab}` is :math:`x_{(1)} - \max(a, t_i)`, which goes to 0 as :math:`a` goes up to :math:`x_{(1)}`, and the others stay below :math:`|W_i|`, or below :math:`b - a`. :math:`\blacksquare`

A limited share
---------------

Here a share :math:`p` of the units fails, by a Uniform, and the rest never does. Units failed at a known age or are still running, and :math:`r_i = \infty` for those that run.

**Theorem 2.** *Let two failures at least differ in age, and none at* :math:`x_{(1)}` *have* :math:`r_i = x_{(1)}`. *For every* :math:`(a, b, p)` *there is a* :math:`p'` *so that* :math:`(x_{(1)}, x_{(m)}, p')` *is as good or better, whenever the units entered. If no unit entered after* :math:`x_{(1)}` *and no window ends, there is one best* :math:`p` *only.*

*Proof.* The hazard is 0 outside :math:`[a, b]`, and inside it is

.. math:: h(t) = \frac{p / (b - a)}{1 - p (t - a) / (b - a)} = \frac{1}{K - t} , \qquad K = a + \frac{b - a}{p} \ge b .

A failure adds :math:`\log h(x_i) - H(t_i, x_i) - \log ( 1 - e^{- H(t_i, r_i)} )`, a running unit :math:`- H(t_i, s_i)`, with :math:`H(s, t)` the hazard added up from :math:`s` to :math:`t`. The third term is 0 without an end of the window.

Hold :math:`K` and :math:`b` and move :math:`a` up to :math:`x_{(1)}`. The :math:`h(x_i)` stay. For a running unit :math:`H` falls or stays. For a failure both :math:`H(t_i, x_i)` and :math:`H(t_i, r_i)` fall by the same :math:`\delta \ge 0`, as :math:`x_i \ge x_{(1)}`: so :math:`e^{- H(t_i, x_i)}` rises and :math:`1 - e^{- H(t_i, r_i)}` falls. So nothing is lost. Now hold :math:`K` and :math:`a` and move :math:`b` down to :math:`x_{(m)}`. :math:`K \ge b` still holds, the :math:`h(x_i)` and :math:`H(t_i, x_i)` stay, and the other two :math:`H` fall or stay. Again nothing is lost. The share is then :math:`p' = (x_{(m)} - x_{(1)}) / (K - x_{(1)})`.

With both ends there, no late entry and no end of a window, let :math:`e_i = \min(s_i, x_{(m)})` for the units still running at some :math:`s_i > x_{(1)}`. A failure adds :math:`- w_i \log(K - x_{(1)})` and a running unit :math:`w_i \log ((K - e_i) / (K - x_{(1)}))`. With :math:`N` the weight of the failures

.. math:: (K - x_{(1)}) \frac{dL}{dK} = - N + \sum_{\text{running}} w_i \left[ \frac{K - x_{(1)}}{K - e_i} - 1 \right] .

Each bracket falls strictly to 0 as :math:`K` grows. So the slope is below 0 from some :math:`K` on, and above 0 before that or nowhere. The best :math:`K` is where it changes its sign, or :math:`x_{(m)}`, a share of 1. :math:`\blacksquare`

No windows
----------

**Theorem 3.** *Let no unit have a window* (:math:`W_i` *is the whole line for all*). *With* :math:`u = 1 / (b - a)`, :math:`v = - a / (b - a)` *the log-likelihood is concave. And:*

*(a) If* :math:`\beta < \alpha`, *every* :math:`[a, b]` *between the two has* :math:`L = 0`, *the highest there is: many answers are equally good.*

*(b) If* :math:`\alpha = \beta`, *there is no single best answer: with a failure at that age* :math:`L` *has no upper limit, and without one every narrow enough law about it with the best share before it is equally good.*

*(c) If* :math:`\alpha < \beta` *and a unit failed at a known age or between two finite ages, there is exactly one best answer.*

*(d) If* :math:`\alpha < \beta` *and all units are found failed or still running, there is exactly one best answer where the mean age of those found failed is above that of those still running, and none otherwise.*

*Proof.* The chance of a law's failing by :math:`x` is :math:`F(x) = \min(1, \max(0, u x + v))`. So the chance of a range is

.. math:: N_i(u, v) = \min(1, u e_i + v) - \max(0, u s_i + v) , \qquad (1)

with 1 for the first term where :math:`e_i = \infty` and 0 for the second where :math:`s_i = - \infty`. It is concave, as the smaller of two lines less the larger of two. The log of a concave function is concave where that is above 0. A known age adds :math:`\log u`. The set where :math:`L > - \infty` is :math:`u > 0`, :math:`- \alpha u \le v \le 1 - \beta u`, but for edges where some :math:`N_i = 0`. So :math:`L` is concave.

*(a)* No known age is there, or :math:`\alpha \le \beta`. All :math:`[a, b]` between :math:`\beta` and :math:`\alpha` lie in every range.

*(b)* If there is a known age, it is :math:`\alpha = \beta = c`. Take :math:`[c - \epsilon, c + \epsilon]`. Each range that does not hold :math:`c` inside it ends or begins there, and has the chance :math:`\frac12` once :math:`\epsilon` is small. The others have the chance 1, and the known ages add :math:`- \log 2 \epsilon`. Without one, let :math:`F(c) = q` be held and :math:`u` grow. In (1) a range that ends at :math:`c` has the chance :math:`\min(q, (c - s_i) u)`, one that begins there :math:`\min(1 - q, (e_i - c) u)`, one that holds it inside the sum of the two: none falls. From some :math:`u` on all are at their limit. So for every law there are narrower ones, a whole ray, that are as good or better.

*(c), (d) The set.* As :math:`\alpha < \beta` the two lines :math:`v = - \alpha u` and :math:`v = 1 - \beta u` meet at :math:`u = 1 / (\beta - \alpha)`, and the closed set :math:`T` between them and :math:`u = 0` is a triangle. On it :math:`L`, with :math:`- \infty` where an :math:`N_i` is 0, is upper semicontinuous, so it has a highest value on :math:`T`. That is above :math:`- \infty`, as every :math:`N_i > 0` inside. It is a best answer if it is taken at a :math:`u > 0`.

*(c) One exists.* At :math:`u = 0` a known age has the density 0 and a range between finite ages the chance 0. So :math:`L = - \infty` there.

*One only.* Let :math:`L` be highest at two points of :math:`T` with :math:`u > 0`. By concavity it is level between them. A sum of concave functions that is level has only terms that are straight, so each :math:`\log N_i` is straight on that stretch. A concave function whose log is straight is constant: :math:`e^{c + d t}` is convex, strictly for :math:`d \ne 0`. So each :math:`N_i` is constant there, and so is :math:`u` if there is a known age.

Suppose first that :math:`u` is constant and :math:`v` is not. In an open part of the stretch each :math:`N_i` is by one of its formulas, and does not depend on :math:`v`: it is 1, or :math:`(e_i - s_i) u`. The point is inside :math:`T` or on none of its two slanted sides, as these are met at one :math:`v` each. So at a slightly larger :math:`u` the same formulas hold, and :math:`L` is higher if there is a known age or a range of the second kind. If there is neither, all :math:`N_i = 1`, so :math:`[a, b]` lies in every range and :math:`\beta \le a < b \le \alpha`, against :math:`\alpha < \beta`.

Suppose now that :math:`u` is not constant. Then there is no known age, and :math:`u x + v` is constant for one :math:`x = c` only. So each :math:`N_i` is 1, or :math:`F(c)` for a range that ends at :math:`c` and begins at :math:`a` or before, or :math:`1 - F(c)` for one that begins at :math:`c` and ends at :math:`b` or after. (:math:`(e_i - s_i) u` is not constant.) If all are 1, :math:`[a, b]` lies in every range, as above. If not, :math:`0 < F(c) < 1`, so :math:`a < c < b`, and :math:`c` lies in the closure of every range: :math:`\beta \le c \le \alpha`. Both are against :math:`\alpha < \beta`.

*(d)* The proof that there is one only did not use what (c) asks for. At :math:`u = 0` the value is :math:`N_1 \log v + N_2 \log(1 - v)`, with :math:`N_1` the weight of the units found failed and :math:`N_2` of those still running; both are there, or :math:`\alpha` or :math:`\beta` would be infinite. It is highest at :math:`v_0 = N_1 / (N_1 + N_2)` alone. The slope of :math:`L` in :math:`u` there is

.. math:: \frac{1}{v_0} \sum_{\text{found}} w_i e_i - \frac{1}{1 - v_0} \sum_{\text{running}} w_i s_i = (N_1 + N_2) (\bar e - \bar s) ,

and that in :math:`v` is 0. If it is above 0, :math:`L` is higher at a :math:`u > 0`, and the highest point is there. If not, by concavity :math:`L` is nowhere above its value at :math:`(0, v_0)`. A point with :math:`u > 0` that is as high would make :math:`L` level between the two, and the argument for one only holds on that stretch too. So no law is as good as the limit. :math:`\blacksquare`

*Example.* Failures at 3, 5 and 9 and a unit still running at 12: :math:`a = 3`, and :math:`b` is highest in :math:`\log(b - 12) - 4 \log(b - 3)`, so :math:`b = 3 + 4 \cdot 9 / 3 = 15`. In general, with :math:`a = x_{(1)}` and the weight :math:`R` still running at one age :math:`c \ge x_{(m)}` among the weight :math:`N` of all, :math:`b = a + N (c - a) / (N - R)`.

Failures, and units still running
---------------------------------

**Theorem 4.** *Let units have failed at known ages, in any windows, or be still running with* :math:`r_i = \infty`, *whenever they entered. Let* :math:`x_{(1)} < \beta`, *and let no unit that failed at* :math:`x_{(1)}` *have* :math:`r_i = x_{(1)}`. *Then* :math:`a = x_{(1)}` *is the best one for every* :math:`b`. *If a failure has* :math:`r_i = \infty`, *there is a best answer. If no unit entered after* :math:`x_{(1)}` *and no window ends, there is one only.*

*Proof.* A failure adds :math:`- \log |W_i|_{ab}`, which does not fall as :math:`a` rises to :math:`x_{(1)}`. A running unit adds the log of :math:`(b - \max(a, s_i)) / (b - \max(a, t_i))`: the same for all :math:`a \le t_i`, rising from there to :math:`s_i`, and 1 after that. So :math:`a = x_{(1)}` is best, and strictly so: for the unit that failed at :math:`x_{(1)}` the :math:`|W_i|_{ab}` falls strictly.

With :math:`\hat t_i = \max(t_i, x_{(1)})` and :math:`\hat s_i = \max(s_i, x_{(1)})`

.. math:: \frac{dL}{db} = \sum_{\text{running}} w_i \left[ \frac{1}{b - \hat s_i} - \frac{1}{b - \hat t_i} \right] - \sum_{\text{failed}, \; r_i > b} \frac{w_i}{b - \hat t_i} . \qquad (2)

For large :math:`b` the brackets are below a constant times :math:`1 / b^2` and the last sum is above a constant times :math:`1 / b` if a failure has :math:`r_i = \infty`. So :math:`L` falls from some :math:`b` on. On :math:`[\beta, b]` it is upper semicontinuous, so it has a highest value. (If all :math:`r_i` of failures are finite, (2) is at least 0 beyond the largest of them: :math:`L` rises there as long as :math:`b` does, or does not depend on it.)

If all :math:`\hat t_i = x_{(1)}` and no window ends, (2) times :math:`b - x_{(1)}` is :math:`- N + \sum w_i (b - x_{(1)}) / (b - \hat s_i)`, the sum over the running units and :math:`N` the weight of all. It falls strictly, or is constant and below 0. So there is one peak. :math:`\blacksquare`

The mirror image, from :math:`x` to :math:`- x`, is for failures and units found failed that were seen from the start: :math:`b = x_{(m)}`.

*Two peaks.* With late entry there can be two. One unit failed at 8 and one at 26 that entered at 24; 6 units ran at 5, having entered at 4, and 5 at 19, having entered at 8. Then :math:`a = 8` and :math:`L` is highest at :math:`b = 26` (:math:`-8.30583`) with a second peak at :math:`b = 34.7944` (:math:`-8.30991`).

Any data
--------

**The domain.** Let :math:`\alpha < \beta`. In :math:`(u, v)` the pairs with :math:`a \le \alpha`, :math:`b \ge \beta` are again the triangle :math:`T` with the corners :math:`(0, 0)`, :math:`(0, 1)` and the point of :math:`(\alpha, \beta)`, without its side :math:`u = 0`. By (1), with :math:`D_i` the same for the window,

.. math:: L = \sum w_i ( \log N_i - \log D_i ) , \qquad N_i = u \text{ for a known age.} \qquad (3)

**Where nothing is reached.** Let :math:`\Lambda` be the greatest limit that :math:`L` has along any sequence of laws of one of these kinds, :math:`- \infty` if there is none:

* :math:`b \to \infty`, :math:`a \to - \infty`, or both;
* :math:`a \to \alpha`, where :math:`\alpha = r_i` for a range :math:`S_i = (s_i, r_i]`: the unit is known to have failed by :math:`\alpha`, and in the limit the law begins there;
* :math:`b \to \beta`, where :math:`\beta = t_i` for a range :math:`S_i = (t_i, e_i]`: the unit was alive at :math:`\beta`, and in the limit the law ends there.

**Theorem 5.** *Let* :math:`\alpha < \beta`, *and let no unit have failed at a known age* :math:`x_i = \alpha = r_i`. *There is a best answer exactly if some law has* :math:`L \ge \Lambda`.

*Proof.* A best answer has :math:`L \ge \Lambda`, as :math:`\Lambda` is a limit of values. Let some law have :math:`L \ge \Lambda`. If it is a best one, all is said. If not, there is a sequence of laws whose values go to the upper limit of :math:`L`, which is above :math:`\Lambda`. So no part of it is of the three kinds, and a part of it goes to some :math:`(a, b)` with :math:`a \le \alpha < \beta \le b`. There every :math:`|S_i|_{ab}` and :math:`|W_i|_{ab}` has a limit. If all are above 0, :math:`L` is continuous there among the laws with :math:`a \le \alpha`, :math:`b \ge \beta`, all of which hold the known ages, and the upper limit is taken. If an :math:`|S_i|_{ab}` is 0 there, then :math:`a = e_i = \alpha` or :math:`b = s_i = \beta`. As the sequence is not of the last two kinds, :math:`e_i < r_i` or :math:`t_i < s_i`, so :math:`|W_i|_{ab} > 0`, and :math:`L` goes to :math:`- \infty`, not to its upper limit. (A known age :math:`x_i = \alpha = r_i` has a :math:`|W_i|_{ab}` that goes to 0 without an :math:`|S_i|_{ab}`: then :math:`L` has no upper limit, and there is no best answer. That case is left out here.) :math:`\blacksquare`

*What* :math:`\Lambda` *is.* Let :math:`b \to \infty` with :math:`a` held. A unit with :math:`r_i = \infty` that is not still running then adds :math:`- \infty`, and one that is still running adds 0. The others do not depend on :math:`b` once it is beyond all their ends. So :math:`\Lambda` along that side is the least upper bound of a function of :math:`a` alone, and so with the ends exchanged. With both ends going to infinity a unit with a bounded window adds :math:`\log (|S_i| / |W_i|)`, or :math:`- \log |W_i|`, one with a window open to one side adds 0 or :math:`- \infty`, and the units without a window add at most :math:`N_1 \log v_0 + N_2 \log (1 - v_0)` as in Theorem 3 (d), or :math:`- \infty`.

**When all agree with one age.** Let :math:`\beta < \alpha`. Then every :math:`[a, b]` between the two has :math:`L = 0`, the highest there is without a known age, and :math:`\beta < \alpha` rules a known age out: many answers are equally good. Let :math:`\alpha = \beta = c`. If a unit failed at :math:`c`, then :math:`L` has no upper limit: take :math:`[c - \epsilon, c + \epsilon]`: known ages add at least :math:`- \log 2 \epsilon`, and each range has at least half of the law on its side, so a chance of at least :math:`\frac12`. If none did, let :math:`d` be the distance from :math:`c` to the nearest other end of a range or a window. For :math:`b - a \le d` the chance of a range that begins or ends at :math:`c` is :math:`F(c)`, :math:`1 - F(c)` or 1, whatever :math:`b - a` is. So the laws with :math:`b - a \le d` have no single best one among them. The rest is a bounded part of the strip :math:`- c u \le v \le 1 - c u`, :math:`u \le 1 / d`, for which what follows holds, and Theorem 5 by the same proof, as :math:`b - a \ge d` there.

**Theorem 6.** *Order all finite ends of ranges and windows and all known ages. While* :math:`a` *and* :math:`b` *each stay between two neighbours,*

.. math:: L = f(b) + g(a) - M \log (b - a) , \qquad M = \sum_{W_i \supset [a, b], \; S_i \not\supset [a, b]} w_i ,

*where the sum is over the units whose window holds* :math:`[a, b]` *and whose range does not* (*a known age never does*), *and* :math:`f` *and* :math:`g` *are sums of logs of* :math:`b - s_i`, :math:`b - t_i`, :math:`e_i - a` *and* :math:`r_i - a`, *with the weights, plus for ranges and minus for windows, and a constant.* *A best answer inside such a cell has* :math:`f'(b) = M / (b - a)` *and* :math:`g'(a) = - M / (b - a)`.

*Proof.* There each :math:`|S_i|_{ab}` is one of :math:`b - a`, :math:`b - s_i`, :math:`e_i - a` and :math:`e_i - s_i`, and so with the windows. The :math:`\log (b - a)` of a range that holds :math:`[a, b]` cancels with that of its window, which holds it too. :math:`\blacksquare`

There are as many cells as pairs of neighbours, too many to visit. So whole parts of :math:`T` are dropped at a time.

A ceiling
---------

:math:`L` in (3) is a sum of concave functions less a sum of concave functions. Over a triangle :math:`\Delta` in :math:`(u, v)` with the corners :math:`P_1, P_2, P_3` let :math:`c` be a point of it with all :math:`N_i(c) > 0`, and :math:`l_i` the straight function that touches :math:`\log N_i` at :math:`c` from above:

.. math:: l_i(P) = \log N_i(c) + \frac{\nu_i \cdot (P - c)}{N_i(c)} ,

:math:`\nu_i` the slope of the formula of :math:`N_i` that holds at :math:`c`, either of them where two do.

**Theorem 7.** *Let* :math:`G` *be any set of units, and the others be ranges. Then on* :math:`\Delta`

.. math:: L \le \max_{j} \sum_{i \in G} w_i \left[ l_i(P_j) - \log D_i(P_j) \right] , \qquad (4)

*where all* :math:`D_i(P_j) > 0` *for* :math:`i \in G`. *The same holds with a sum of such maxima over a partition of* :math:`G`.

*Proof.* A unit that is not in :math:`G` adds at most 0. :math:`\log N_i \le l_i`, as :math:`\log N_i` is concave. :math:`D_i` is concave, so :math:`\log D_i` is, and :math:`- \log D_i` is convex. So the sum over :math:`G` is at most a convex function on :math:`\Delta`, and that is highest at a corner. :math:`\blacksquare`

Nothing in this proof needs three corners: (4) holds over any convex figure with a finite number of corners, with the maximum over all of them.

**Boxes.** Let :math:`a_1 \le a \le a_2` and :math:`b_1 \le b \le b_2` with :math:`a_2 < b_1`, all finite. In :math:`(u, v)` a held :math:`a` is the line :math:`v = - a u`, and a held :math:`b` the line :math:`v = 1 - b u`. So the box is the set :math:`- a_2 u \le v \le - a_1 u`, :math:`1 - b_2 u \le v \le 1 - b_1 u`. It is convex, and its corners are the points of :math:`(a_j, b_k)`. So Theorem 7 holds for a box, with the maximum over its own four corners.

Between smooth formulas both parts are off by the square of the triangle's size.

**The corners of T.** At :math:`(0, 0)` the :math:`D_i` with a finite :math:`r_i` are 0, and at :math:`(0, 1)` those with a finite :math:`t_i`. Let :math:`A` be the least and :math:`B` the greatest of all finite ends and known ages. The laws with :math:`a = A` are on a line through :math:`(0, 0)`, those with :math:`b = B` on one through :math:`(0, 1)`. The two cut :math:`T` into four parts, by whether :math:`a \le A` and whether :math:`b \ge B`.

**Theorem 8.** *(a) Where* :math:`b \ge B`, *the part* :math:`\log N_i - \log D_i` *of a unit with a finite* :math:`r_i` *is constant on every ray from* :math:`(0, 0)`. *So over a triangle with the corners* :math:`(0, 0), P_1, P_2` *in* :math:`b \ge B` *(4) holds for these units with* :math:`c` *between* :math:`P_1` *and* :math:`P_2` *and the maximum over* :math:`P_1, P_2` *alone. (b) Where* :math:`a \le A` *the same holds for* :math:`(0, 1)` *and a finite* :math:`t_i`. *(c) Where both hold, a unit with both ends finite adds a constant.*

*(d) In the triangle of (a) let* :math:`G` *be a set of units with a finite* :math:`r_i` *and* :math:`H` *a set of units without. Let* :math:`g_j` *be the sum in (4) of* :math:`G` *at* :math:`P_j`, *with* :math:`c` *between* :math:`P_1` *and* :math:`P_2`, *let* :math:`h_j` *be that of* :math:`H`, *with a* :math:`c` *of its own, and* :math:`h_0` *that of* :math:`H` *at* :math:`(0, 0)`. *Let the* :math:`D_i` *of the units in either set be above 0 at the corners, and the units in neither be ranges. Then*

.. math:: L \le \max \left( g_1 + h_1, \; g_2 + h_2, \; \max(g_1, g_2) + h_0 \right) .

*Proof.* On a ray from :math:`(0, 0)` :math:`v / u = - a` is held. For :math:`b \ge B` the :math:`|S_i|_{ab}` and :math:`|W_i|_{ab}` of such a unit do not depend on :math:`b`, which is (a). Every point of the triangle but its corner lies on a ray that meets :math:`P_1 P_2`, on which (4) holds as on a triangle without width. (b) is the mirror image, and in (c) neither end enters.

(d) Let :math:`P` be a point of the triangle but its corner :math:`(0, 0)`, and :math:`Q` the one where its ray meets :math:`P_1 P_2`. By (a) the units of :math:`G` add at :math:`P` what they add at :math:`Q`, at most :math:`g(Q)`, with :math:`g` the sum in (4) of :math:`G`, a convex function between :math:`P_1` and :math:`P_2`. Those of :math:`H` add at most :math:`h(P)`, with :math:`h` the sum of :math:`H`, which is convex on the triangle: at most the larger of :math:`h(Q)` and :math:`h_0`. In the first case :math:`g + h` is convex between :math:`P_1` and :math:`P_2`, so that :math:`g(Q) + h(Q) \le \max(g_1 + h_1, g_2 + h_2)`. In the second the sum is at most :math:`g(Q) + h_0 \le \max(g_1, g_2) + h_0`. A unit in neither set adds at most 0. :math:`\blacksquare`

*Between two ends.* On a box with :math:`b_1 \le b \le b_2` an :math:`e_i` or :math:`r_i` that is :math:`b_2` or more is as good as none: (1) gives the same :math:`N_i` and :math:`D_i` with :math:`\infty` in its place. If no :math:`e_i` and no :math:`r_i` lies between :math:`b_1` and :math:`b_2`, then after this change all finite ones are :math:`b_1` or less. So Theorem 8 (a) and (d) hold with :math:`b_1` for :math:`B`, over the triangle with the corners :math:`(0, 0)` and the points of :math:`(a_1, b_1)` and :math:`(a_2, b_1)`, which holds the box. The mirror image is for :math:`a`.

Where a figure has the whole side :math:`u = 0`, the units with a finite :math:`r_i` are bounded by rays from :math:`(0, 0)`, those with a finite :math:`t_i` by rays from :math:`(0, 1)`, and those with both are constants, with one maximum for each kind, by the last sentence of Theorem 7.

**The search.** Begin with the four parts cut into triangles or boxes. Keep the best value :math:`L^*` of any point looked at. Drop each triangle whose ceiling is below :math:`L^* + \epsilon`, and halve the others, a triangle at a corner of :math:`T` by its angle there or by its reach. If none is left, :math:`L^*` is within :math:`\epsilon` of the best there is, by Theorems 7 and 8: no law has more. If those that are left all lie next to :math:`u = 0`, no law was found that is better than the limits there.

**Theorem 9.** *Let* :math:`K` *be a convex set in* :math:`T` *with* :math:`u > 0`, *on which every* :math:`D_i` *is by one formula, with the slope* :math:`\delta_i`, *and let* :math:`N_i \le \bar N_i`, :math:`D_i \ge \underline D_i > 0` *on it. For the units whose* :math:`N_i` *is by one formula on* :math:`K` *let* :math:`\nu_i` *be its slope, and leave the others out of the second sum. If*

.. math:: \sum_i w_i \frac{\delta_i \delta_i'}{\underline D_i^2} - \sum_i w_i \frac{\nu_i \nu_i'}{\bar N_i^2}

*has no positive eigenvalue, then* :math:`L` *is concave on* :math:`K`. *So for any* :math:`P^* \in K` *with the slope* :math:`\gamma` *there* :math:`L(P) \le L(P^*) + \gamma \cdot (P - P^*)` *on* :math:`K`.

*Proof.* Where the formulas hold the second slopes of :math:`L` are :math:`- \sum w_i \nu_i \nu_i' / N_i^2 + \sum w_i \delta_i \delta_i' / D_i^2`, at most the matrix above. A unit left out has a concave :math:`\log N_i`. :math:`\blacksquare`

So a small set about the best point is dropped at once, once the slope at that point is nearly 0, or points out of :math:`T`.

*At a limit.* Let :math:`P^*` be a corner of :math:`K` at which a range has :math:`N_i = D_i = 0`, as one with :math:`e_i = r_i = \alpha` has at :math:`a = \alpha`, and let its chance :math:`N_i / D_i` go to 1 there. It adds at most 0 on :math:`K`, and 0 in the limit at :math:`P^*`. So leave it out of both sums and of :math:`L`. The bound by the others, with their value and their slope at :math:`P^*`, is one for all.

No best answer
--------------

The search shows with a ceiling below :math:`L^*` on all the parts next to a limit that :math:`L^* \ge \Lambda`, so that there is a best answer, by Theorem 5. That there is none is shown so:

**Theorem 10.** *Let* :math:`\alpha < \beta`, *and let no unit have failed at a known age* :math:`x_i = \alpha = r_i`.

*(a) Let every unit with* :math:`r_i = \infty` *be still running, and one of them have* :math:`s_i > \alpha`. *Then every law with* :math:`b \ge B` *is below the limit of* :math:`L` *for* :math:`b \to \infty` *with its own* :math:`a`.

*(b) Let some range have* :math:`e_i = r_i = \alpha`. *On a box with* :math:`a_1 \le a < a_2 = \alpha` *let*

.. math:: \sum_{t_i \le a_1} \frac{w_i}{\max |W_i|_{ab}} > \sum_{\text{ranges}, \; s_i < \alpha} \frac{w_i}{\min |S_i|_{ab}} ,

*with the greatest and the least over the box, and the ranges with* :math:`e_i = r_i = \alpha` *in neither sum. Then every law in it is below the limit of* :math:`L` *for* :math:`a \to \alpha` *with its own* :math:`b`.

*(c) If (a), (b) or a mirror image of theirs holds for a part of the laws, and all others are below some value that* :math:`L` *has as a limit of one of the three kinds, there is no best answer.*

*Proof.* (a) Hold :math:`a` and let :math:`b \ge B` rise. A unit still running with :math:`r_i = \infty` adds :math:`w_i \log (b - \max(a, s_i)) - w_i \log (b - \max(a, t_i))`, which does not fall, as :math:`t_i < s_i`. It rises strictly where :math:`s_i > \alpha \ge a`. The others have :math:`r_i \le B` and do not depend on :math:`b`.

(b) Hold :math:`b`. For a range with :math:`e_i = r_i = \alpha` the chance is :math:`(\alpha - \max(a, s_i)) / (\alpha - \max(a, t_i))`, which does not fall as :math:`a` rises. Of the others, :math:`- w_i \log |W_i|_{ab}` rises with the slope :math:`w_i / |W_i|_{ab}` where :math:`t_i < a`, and stays elsewhere. A range adds :math:`w_i \log |S_i|_{ab}`, with the slope :math:`- w_i / |S_i|_{ab}` where :math:`s_i < a` and 0 elsewhere. A known age adds nothing to the slope but by its window. So :math:`L` rises strictly in :math:`a`, up to :math:`\alpha`.

(c) No law has :math:`L \ge \Lambda`: each is below a limit of :math:`L`. So Theorem 5 says that there is no best answer. :math:`\blacksquare`
