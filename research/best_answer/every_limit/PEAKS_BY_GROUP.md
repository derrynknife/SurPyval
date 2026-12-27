# As many peaks as groups, with late entry only

A draft, taken off the page `truncated_regressions` and not read by anyone: Theorem 8 of the page `counting_peaks` has no limit to the number of peaks for one sample already. What it has besides is that no window needs an upper end.

**Theorem 21.** (*as many as there are groups, with late entry only*). *For every* :math:`K` *there are data on* :math:`K` *groups, with failures at known ages, units found failed and units still running, every unit came late and no window with an upper end, for which the
likelihood under the smallest value's law* (``WeibullPH``, ``WeibullAFT``, ``GumbelPH``) *has a highest point and* :math:`K` *peaks at least.*

*Proof.* *One group.* Take units that all came at :math:`v = 0` or later: 10 found failed by 5 that came at 0; :math:`n` still running at 4 that came at 2; one that failed at 3 and came at 0. Let :math:`P(b)`, :math:`b \ge 0`, be the highest value of its log-likelihood over :math:`\mu`. At each :math:`b` the log-likelihood is strictly concave in :math:`\mu`
with a second derivative that is not 0, and it is smooth in :math:`(\mu, b)` at :math:`b = 0` too, as :math:`\Lambda` is the integral of :math:`e^{\mu + b v}` over a bounded stretch. So :math:`P` is smooth. Its slope at 0 is :math:`S` of Theorem 15: 0.113 for :math:`n = 4` and :math:`-0.211` for :math:`n = 5`. It is continuous in :math:`n`, and a weight need not be a
whole number: *take an* :math:`n` *between 4 and 5 with* :math:`P'(0) = 0`. Then :math:`|P(x) - P(0)| \le C x^2` for :math:`x \le x_0`. More running units do not raise :math:`P(0)`, so it is at most its value for :math:`n = 4`, :math:`-6.77`. The member of Theorem 15 (c) with the hazard :math:`9 \, e^{3 (v - 5)}` has at least its value for :math:`n = 5`,
:math:`-0.511 - 0.745 - 3.803 - 0.007 = -5.07`. So :math:`P(3) > P(0)`. No single time explains the rows, so :math:`P(b) \to -\infty` as :math:`b \to \infty`. Hence :math:`P` is highest at some :math:`\beta^* > 0`, and there are :math:`\beta_0 < \beta^* < \beta_1` with :math:`P(\beta_0), P(\beta_1) \le P(\beta^*) - \delta`, :math:`\delta > 0`,
and :math:`P(\beta^*) \ge P(0) + \delta`. And :math:`|P(x) - P(0)| \le C (1 + x)`: from above by Lemma 19, and from below by the member with the hazard :math:`e^{x (v - 4)}`, whose rows add at least :math:`- C (1 + x)`.

*Many groups.* For :math:`j = 0, \ldots, K - 1` let group :math:`j` be this one with every :math:`v` multiplied by :math:`c^j` and every weight by :math:`w_j = (\epsilon / c)^j`. At the shape :math:`b` its best value over its own :math:`\mu` is :math:`w_j P(b c^j)` but for a constant. So the highest value over all the coefficients at :math:`b` is, but for a constant,

.. math:: p(b) = \sum_j w_j \left[ P(b c^j) - P(0) \right] .

Look at :math:`b = \beta c^{-j}` for :math:`\beta` in :math:`[\beta_0, \beta_1]`. The part of group :math:`j`, over :math:`w_j`, is :math:`P(\beta) - P(0)`. That of a group :math:`i < j` is at most

.. math:: \left( \frac{c}{\epsilon} \right)^{j - i} C \left( \beta_1 c^{-(j - i)} \right)^2 = C \beta_1^2 \, (\epsilon c)^{-(j - i)}

in size, if :math:`\beta_1 / c \le x_0`, and that of a group :math:`i > j` at most :math:`(\epsilon / c)^{i - j} \, C (1 + \beta_1 c^{i - j}) \le C (1 + \beta_1) \, \epsilon^{i - j}`. Choose :math:`\epsilon` small, and then :math:`c` large, so that all these together are below :math:`\delta / 3`, and :math:`c > \beta_1 / \beta_0`. Then :math:`p` is higher at
:math:`\beta^* c^{-j}` than at both ends of :math:`[\beta_0 c^{-j}, \beta_1 c^{-j}]`. So it has a highest value on this stretch inside it. With the best coefficients there, that is a point which no other point of the strip is higher than: a peak of :math:`\ell`. The :math:`K` stretches have no point in common.

*A highest point.* No rule explains every row, as none does in one group. For :math:`j = 0` what was shown gives :math:`p(\beta^*) > p(0) = 0`. So by Corollary 9 there is one: each group has a unit whose window has no upper end and that failed. :math:`\blacksquare`

*Two groups, in whole numbers.* In the first 100 units that came at 0 were found failed by 0.25, 50 that came at 0.1 were still running at 0.2, and 10 that came at 0 failed at 0.15. In the second 10 that came at 0 were found failed by 5, 5 that came at 2 were running at 4, and one that came at 0 failed at 3. These are logs of ages for a Weibull, ages for a
Gumbel. By computation there are two peaks, at the shapes 2.76 and 23.0, the second 1.83 lower than the first.

So for these data no number of peaks holds for every regression, and none that does not grow with the number of groups. That is a statement about units found failed (or ranges): with failures at known ages and running units alone there is one peak at most, however many the groups (Theorem 10).

