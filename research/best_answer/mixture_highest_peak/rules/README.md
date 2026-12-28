# Which peak to keep: a rule to go with the method

Goes with `docs/proofs/mixture_highest_peak.rst`, which shows how the highest peak of a two-Weibull mixture is found. That peak is often a steep part on two failures that happen to be close. So a rule is needed for which peaks count. This note has not been read by anybody else. Failures only.

**Advice.** Keep the highest peak of those whose every part carries at least 3 failures (`N w >= 3`) and whose shapes are at most 50. Say so in the result, with the higher peak that the rule left out, if there is one. Then compare with one Weibull, which is another question.

## The three rules

- **(a)** Every weight is at least `w0`.
- **(b)** Every shape is at most `b0`.
- **(c)** The responsibilities of every part add up to at least `r0` failures.

**(a) and (c) are the same rule at a peak.** The slope in the weight is `sum n_i (r_i - w)`, so at a peak `sum n_i r_i = N w`. (c) is (a) with `w0 = r0 / N`. It is the better way to say it: a fixed `w0` lets a part of 2 failures through once N is large enough (`w0 = 0.05` and 40 failures). With running units the sum over all rows is the number of all units times `w`, so the failures alone have to be asked for apart from it.

**Is the search still complete? Yes, for each rule.** The question is "which is the highest among the *peaks* that obey the rule". A peak that does not obey it is not wanted, so a box that lies wholly outside the rule is put aside, and the boxes are cut at `w0`, `1 - w0` and `b0`. Theorem 7 then holds word for word. *An edge of the rule is no peak*: a point on it where the likelihood still rises towards the outside has a slope that is not 0, and Theorem 6 (b) puts it aside, however high it is.

*The other reading* is "the best point that obeys the rule", edges and all. With (b) there is one, for any `b0`: the likelihood is bounded. With (a) there is none, as a runaway can have any weight. It would report a shape of exactly `b0` as a result, which is the rule speaking and not the data. Not advised.

## What (c) says of the shapes

**Statement.** *At a peak let a part have* `N w = R`. *For every* `K > 1` *more than* `R (1 - 1/K)` *failures have* `z (e^z - 1) < K`, *where* `z = b (y - a)`.

*Proof.* The page's equations for the slopes are `sum n r (1 - x) = 0` and `sum n r (1 + z - z x) = 0`. The second is `sum n r z (x - 1) = R`. Every `z (x - 1) = z (e^z - 1)` is at least 0. So the rows where it is `K` or more have at most `R / K` of the sum of the `n r`, and the others at least `R (1 - 1/K)`. Each `r` is below 1, so their number is larger than that.

It needs no second derivative. It also holds with ties, counted one by one, and for any number of parts of any kind.

| R at least | K | failures at least | in a stretch of `b * (log ages)` of |
| --- | --- | --- | --- |
| 3 | 3.1 | 3 | 4.48 |
| 5 | 5.1 | 5 | 6.62 |

So with `N w >= 3` a shape is at most 4.48 divided by the shortest log stretch that holds *three* failures, in place of 3.7 divided by the smallest gap of *two*. One close pair no longer opens the steep corner.

## Which rule keeps the right peak

The 7 sets of the trial, whose true law is known. "Distance" is the largest difference between the fitted share failed and the true one, over all ages. Peaks are those of 150 random climbs and a start on each close pair (`rules.py`).

| Failures | No rule | `N w >= 3` | `w >= 0.05` | `b <= 10` | `b <= 20` | Nearest the truth of all peaks |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.189 | **0.063** | 0.189 | **0.063** | **0.063** | 0.063 |
| 20 | 0.092 | **0.059** | 0.092 | **0.059** | **0.059** | 0.059 |
| 40, early failures | 0.069 | **0.029** | 0.069 | 0.069 | 0.069 | 0.029 |
| 50, close parts | 0.057 | 0.048 | 0.048 | 0.048 | 0.048 | 0.039 |
| 80 | **0.035** | **0.035** | **0.035** | **0.035** | **0.035** | 0.035 |
| 6 | 0.323 | 0.323 | 0.323 | no peak | no peak | 0.320 |
| 40, from one Weibull | 0.030 | 0.039 | 0.039 | no peak | 0.039 | 0.021 |

- `N w >= 3` keeps the nearest peak in four of the five sets where there are two parts and 10 failures or more. In the fifth it keeps shapes 2.1 and 4.7 (true: 2 and 3), which a person would call right; the peak that is nearer by this distance has a part of 2.5 failures with a shape of 11.
- `N w >= 2` is not enough (50 failures: shape 293 on 2.5 failures). `N w >= 5` finds no peak on 10 failures, nor on the 40 with early failures, where the right one has 4.9.
- A limit for the shape alone misses the set with early failures: there the wrong peak has 3 failures and ordinary shapes. And a real part can be steep.
- On 6 failures no rule helps. On data from one Weibull every mixture is wrong, and only a comparison with one Weibull says so.

Seven sets are few, and the numbers 3 and 50 were chosen after seeing them. They were then tried on new sets: see the end.

## How long it takes

`fast.py`, eps 0.1, one processor. "Not" is not done in 10 million boxes (20 million in the first column).

| Failures | No rule | `N w >= 3` | `b <= 20` | `N w >= 3` and `b <= 50` |
| --- | --- | --- | --- | --- |
| 10 | 0.8 s | 0.2 s | 0.5 s | 0.1 s |
| 20 | 24 s | 10 s | 1.1 s | 0.8 s |
| 40, early failures | 304 s | not | 1.9 s | 1.4 s |
| 40, from one Weibull | not (730 s in 36 million) | not | 3.5 s | 3.9 s |
| 50, close parts | 286 s | 168 s | 6 s | 5.3 s |
| 80 | not | not | 5.1 s | 7.7 s |

The time goes where the shapes are above 50. A limit for the shape is what makes it quick, and (c) is what picks the peak. (c) alone can take longer than no rule: the peak that it keeps is lower, so fewer boxes go by their height.

If there is no peak that obeys the rule, the boxes have to show that there is none, with no height to help. On 6 failures that did not end in 10 million boxes: the line of two equal parts stays. One Weibull's height could be given in place of a peak's then: a mixture that is no better than one Weibull is not wanted either.

## New sets

`fresh.py`: 12 sets, with their laws, seeds and what counts as right written and committed before the first was drawn (81ace0091). The numbers 3 and 50 were not changed. "Distance" is as above, "gain" the log-likelihood above one Weibull's, "units" after equal ages are put together.

True laws: apart 0.5 W(30, 2.5) + 0.5 W(150, 4); close 0.5 W(40, 2) + 0.5 W(80, 3.5); early 0.2 W(10, 0.9) + 0.8 W(120, 3.5); one W(60, 2.2), as weight W(scale, shape).

| Set | Kind, units | Highest peak of all | Kept by the rule | Distance, highest | Kept | Nearest | Gain | Right | Boxes | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | apart, 10 | the same | 0.50 W(32, 4.6) + 0.50 W(146, 6.2) | 0.099 | 0.099 | 0.099 | 6.5 | yes | done | 0.1 |
| 1 | apart, 39 | 0.08 W(29, 1029.5) + 0.92 W(91, 1.3) | 0.60 W(39, 1.6) + 0.40 W(159, 7.0) | 0.116 | 0.054 | 0.054 | 9.8 | yes | done | 2.0 |
| 2 | apart, 80 | the same | 0.46 W(26, 3.2) + 0.54 W(135, 3.1) | 0.063 | 0.063 | 0.063 | 20.4 | yes | done | 6.5 |
| 3 | close, 10 | 0.29 W(22, 9.0) + 0.71 W(76, 4.1) | none | 0.117 | - | 0.084 | - | NO | done | 8.1 |
| 4 | close, 40 | 0.93 W(62, 2.1) + 0.07 W(63, 1108.6) | 0.92 W(59, 2.2) + 0.08 W(97, 50.0) | 0.058 | 0.046 | 0.046 | 2.1 | yes | done | 3.3 |
| 5 | close, 79 | 0.02 W(25, 1988.8) + 0.98 W(60, 2.0) | 0.08 W(24, 20.6) + 0.92 W(62, 2.1) | 0.038 | 0.034 | 0.017 | 2.8 | yes | done | 9.6 |
| 6 | early, 20 | the same | 0.20 W(11, 3.7) + 0.80 W(113, 3.6) | 0.075 | 0.075 | 0.075 | 7.5 | yes | done | 0.5 |
| 7 | early, 40 | the same | 0.25 W(23, 0.9) + 0.75 W(126, 5.2) | 0.086 | 0.086 | 0.086 | 16.4 | yes | done | 1.2 |
| 8 | early, 80 | the same | 0.22 W(10, 1.0) + 0.78 W(115, 3.6) | 0.048 | 0.048 | 0.048 | 27.8 | yes | done | 6.9 |
| 9 | one, 10 | 0.80 W(55, 4.0) + 0.20 W(83, 645.6) | none | 0.142 | - | 0.132 | - | yes | done | 19.0 |
| 10 | one, 40 | 0.95 W(55, 2.3) + 0.05 W(66, 15804.8) | 0.77 W(52, 3.6) + 0.23 W(67, 1.8) | 0.081 | 0.128 | 0.057 | 2.8 | yes | done | 4.7 |
| 11 | one, 80 | 0.98 W(60, 2.2) + 0.02 W(74, 17882.2) | 0.84 W(57, 2.0) + 0.16 W(75, 12.5) | 0.025 | 0.062 | 0.011 | 2.5 | yes | done | 14.0 |

**Every set finished, in 0.1 to 19 seconds. By the verdict fixed beforehand 11 of 12 are right.** That verdict was too kind, and it stands as written:

- *Set 3 is wrong.* On 10 failures no peak obeys the rule. The boxes show that there is none.
- *Sets 4 and 5 are right by the distance only.* The parts kept are not the true ones: a shape of 50 on 3 failures of 40, and one of 21 on 6 of 79. Set 4 sits just under the limit of 50. Both gain less than 3 on one Weibull (2.1 and 2.8), so a comparison by AIC would not take the mixture.
- *The three sets from one Weibull* also gain less than 3 where a peak is kept, so AIC would send them back too.
- The other six are the true parts as well as the data show them, with gains of 6.5 to 28.

The rule made a difference in 7 of the 12: there the highest peak of all broke it, in 6 by a shape of 600 to 18,000. So the rule does what it is for, and is not enough by itself: **the comparison with one Weibull is needed with it.** With both, no wrong mixture was kept in these 12 sets, and none of the three close pairs was told apart. This remark on AIC was made after seeing the table; only the gain and the 3 for the sets from one Weibull were fixed before.
