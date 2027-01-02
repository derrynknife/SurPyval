:orphan:

Bounds That Hold at Least Their Level
=====================================

.. What Lean has, written by scripts/proof_record.py: edit LEAN in
   surpyval/utils/theorems.py

**Checked by Lean:** every theorem of this page. :doc:`/What Is Proven` says what that
means.

.. (the end of what Lean has)

*In plain words.* A 95% likelihood-ratio bound holds the true value in about 95% of the tests that could have been run, and with few units in fewer. ``method="guaranteed"`` gives a bound that holds it in *at least* 95% of them, with any number of units. The price is its width: from 20 units on about twice that of the likelihood-ratio bound, and with five units four times for the log of a quantile.

The units are dealt at random into five parts. Each part guesses the Weibull from its own units alone, and the units of the other four parts judge the guess. What is judged is a guess that never saw the judges, so it can't be made to fit them, and on average over the tests that could have been run they are no more likely under it than under the truth (Theorem 1). By Markov's inequality they are then 20 times as likely no more often than once in 20. So the Weibulls that are beaten by a factor of 20 or more can be left out, and the true one is left out once in 20 times at most. Any guess at all will do: a poor one costs width, and never the promise.

*What is known already.* The split likelihood ratio, the mean over several deals and that no condition on the model is needed: Wasserman, Ramdas and Balakrishnan (2020), "Universal inference", PNAS 117, 16880-16890. What is added here is that with equal turns at judging, a geometric mean makes the region a likelihood-ratio region with a cut-off of its own, so that its ends are found as those of a likelihood-ratio bound.

The units
---------

There are :math:`N` units, and they are independent. What can be seen of unit :math:`i` is a :math:`y`, with the likelihood :math:`p_\theta^i(y)`: a density for a measure that hangs on no parameter, so that

.. math:: \int p_\theta^i \, d\mu_i = 1 \quad \text{for every } \theta , \qquad p_\theta^i > 0 . \tag{1}

:math:`l(\theta) = \sum_i \log p_\theta^i(y_i)` is the log-likelihood, and :math:`\theta_0` is the truth.

The cut-off
-----------

The units are dealt into :math:`B \ge 2` parts, :math:`R` times, with no eye on what was seen of them. In deal :math:`r`, the guess of part :math:`k` is a set of parameters :math:`\theta_{rkj}`, worked out from the units of that part alone (by any measurable rule), with weights :math:`w_{rkj} \ge 0` that are fixed beforehand and add to 1. The others judge it:

.. math:: q_{rk} = \sum_j w_{rkj} \prod_{i \text{ not in part } k} p^i_{\theta_{rkj}}(y_i) .

With :math:`M = \frac 1 R \sum_r \exp \bigl( \frac 1 B \sum_k \log q_{rk} \bigr)` and any number :math:`\hat l` (the height of the fit), the cut-off at the level :math:`1 - \alpha` is

.. math:: c = 2 \Bigl( \hat l + \frac{B}{B - 1} \bigl( \log \tfrac 1 \alpha - \log M \bigr) \Bigr) ,

and the region is that of all :math:`\theta` with :math:`2 (\hat l - l(\theta)) < c`. For the ordinary likelihood-ratio bound :math:`c` is 3.84 at 95%.

**Theorem 1.** *The chance that* :math:`\theta_0` *is outside the region is* :math:`\alpha` *at most, for any* :math:`N`, *any guesses of this kind and any* :math:`\hat l`.

*Proof.* Take one deal and one part. Given what was seen of the part, its guess is fixed, and the other units still have the law of :math:`\theta_0`, as the units are independent. So by (1)

.. math:: E \Bigl[ \frac{q_{rk}}{\prod_{i \text{ not in } k} p^i_{\theta_0}(y_i)} \Bigr] = E \sum_j w_{rkj} \prod_{i \text{ not in } k} \int \frac{p^i_{\theta_{rkj}}}{p^i_{\theta_0}} \, p^i_{\theta_0} \, d\mu_i = 1 .

Call the fraction :math:`e_{rk}`. In each deal a unit is a judge of all parts but its own, :math:`B - 1` times. So :math:`\sum_k \log e_{rk} = \sum_k \log q_{rk} - (B - 1) \, l(\theta_0)`, and as a geometric mean is no more than the mean

.. math:: M \, e^{- \frac{B - 1}{B} l(\theta_0)} = \frac 1 R \sum_r \Bigl( \prod_k e_{rk} \Bigr)^{1 / B} \le \frac 1 R \sum_r \frac 1 B \sum_k e_{rk} .

The right side has a mean of 1 at most, so by Markov's inequality it is :math:`1 / \alpha` or more with a chance of :math:`\alpha` at most. And :math:`\theta_0` is outside the region just if the left side is :math:`1 / \alpha` or more: that is :math:`2 (\hat l - l(\theta_0)) \ge c`, rearranged, with :math:`\hat l` on both sides. :math:`\blacksquare`

**Theorem 1a.** *Let not the units themselves be dealt, but their places in a (measurable) order that hangs on the data, such as that of their ages. Let the* :math:`R` *deals be drawn together at random, by a draw that has nothing to do with the data and that gives them the same chance as the same* :math:`R` *deals with the places in any other order, the same one in each. Then, over the data and the draw, the chance that* :math:`\theta_0` *is outside the region is* :math:`\alpha` *at most.*

*Proof.* Take the data whose order is some :math:`\pi`. Among them the :math:`R` deals :math:`d` of the places are the deals :math:`d \circ \pi` of the units, and as :math:`d` runs over all sets of :math:`R` deals so does :math:`d \circ \pi`, with the same chances. So on these data, on average over the draw, the region leaves :math:`\theta_0` out as often as with the units dealt. Add this up over the orders :math:`\pi`, and use Theorem 1 for each set of deals of the units. :math:`\blacksquare`

*What the package does.* It keeps the rows in the order of their ages and deals the places evenly, by a shuffle, or for more than 100,000 units each by itself. Both draws are of the kind that Theorem 1a asks for. The promise is over the draw too, and **not for one deal of places that is kept for every data set**: that would be a deal by age. A seed that a user keeps would be just that, so the package mixes what ``random_state`` gives with the data (a hash of the ages, the kinds and the counts of the rows), and the same seed deals another data set in another way. That such a mixture acts as a fresh draw is what one asks of any generator of random numbers, and is not shown here. And where only few data sets are possible, such as a few units looked at twice, each has one draw for a seed that is kept: the promise is then one on average over the seeds.

*All at once.* The theorem is about :math:`\theta_0` as a whole. When it is in the region, every function of it is within its own bounds: the survival at every age, every quantile and both parameters, all together. So the bounds at all ages are a band that holds the whole curve with a chance of at least :math:`1 - \alpha`. This is so of bounds with the same deals; the package draws them once for a model and a seed. A likelihood-ratio bound is about one number at a time. A one-sided bound is the one end of the region, and holds at least :math:`1 - \alpha` also.

The rows of a Weibull
---------------------

:math:`S_\theta(t) = e^{-(t / a)^b}`, with any :math:`a, b > 0`, and :math:`S_\theta(\infty) = 0`.

**How a unit is watched.** Ages :math:`0 \le t_0 < t_1 < \dots < t_m`, set beforehand for the unit, the last of which may be infinite, cut the time in which it can come into the data into stretches. :math:`t_0` is the age at which it came under observation, and it is in the data only if it fails before :math:`t_m`. In some stretches it is watched all the time, and the age of a failure is seen; in the others only that it failed there. So

- a unit that is watched until :math:`c`, and is then still running, has failed in the stretch from :math:`c` on;
- one that is looked at now and then has failed between two looks;
- one that was found failed at the first look has failed in the first stretch.

What is seen of it has the density of its age, or the chance :math:`S(t_k) - S(t_{k + 1})` of its stretch, over :math:`S(t_0) - S(t_m)`.

**Theorem 2.** *(1) holds for a unit that is watched in any way of this kind. So Theorems 1 and 1a hold for a Weibull and any mixture of such units: failures at known ages, units still running, found failed, failed between two ages, with a late entry or a right truncation of their own.*

*Proof.* The density is minus the slope of :math:`S`, which goes to 0. So its integral over a stretch is :math:`S(t_k) - S(t_{k + 1})` too, and over all stretches these add to :math:`S(t_0) - S(t_m)`. :math:`\blacksquare`

What it asks of the data
------------------------

- *The life is that of a Weibull,* and the units are independent.
- *How a unit is watched has nothing to do with when it fails.* It may be drawn at random: the theorem holds for each way, and so for their mean. Nothing has to be known of it: the age until which a failed unit would have been watched is in no likelihood, and is not asked for.
- *And nothing to do with when the others fail.* That leaves out a test that is stopped at the third failure, say. There the age until which a unit is watched is the age of another, and the guess of a part then hangs on the units that judge it. The theorem says nothing of such a test, and the package says so where the data look like one; ``method="exact"`` holds its level there.

The ends of the region
----------------------

The region is one of a likelihood-ratio bound, at the level where the chi-squared value is :math:`c`. Without truncation the log-likelihood is concave in :math:`(b, - b \log a)`, so the region is in one piece, and its ends are those of :doc:`/proofs/direct_lr_bounds`, which Lean has not checked. With truncation it can be in more than one piece, and a bound that holds its level has to hold all of them; the package does not build that yet, and refuses truncated data.

What is left to the computer
----------------------------

:math:`\hat l`, :math:`l(\theta)` and :math:`M` are worked out in double precision, and the theorems are about exact numbers. Nothing is asked of how well the guess is worked out: the package takes the 49 points of a normal quadrature about the part's own rough fit, and any other 49 points would do. The seed of the deals moves the cut-off a little, as the draws of a bootstrap do.
