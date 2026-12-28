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

Seven sets are few, and the numbers 3 and 50 were chosen after seeing them. They should be tried on new data before anything rests on them.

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
