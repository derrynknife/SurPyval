# Building this into the package: what to build, and what not yet

One page for whoever writes the test for regressions on data with windows (`tl`, `tr`).
Arguments and checks are in `README.md`, by part. **Build only what a second person has
read:** parts 1 to 6. Part 7 returns "it doesn't tell" until then. Parts 3 and 6 need interval arithmetic, so they
stay out of the package for another reason.

## What each answer means

| here | in the package |
|---|---|
| `maximum` | there is one: refuse nothing |
| `none` | refuse |
| `compare`, with `B` | it doesn't tell before the fit. After it, a fit above `B` proves a maximum; one below proves nothing. So hand `-B` on as the value to beat |
| `many` | a highest value exists, but a whole curve of parameters reaches it: neither refuse nor call one answer the best |

## When it applies

All parameters free, none held at a value, no column of covariates a mix of the others and
the constant, and one of these: Weibull (hazards, accelerated life), Gumbel (hazards) =
`cloglog`; LogNormal (accelerated life) = `probit`; odds models of Logistic and
LogLogistic, accelerated life of LogLogistic = `logit`. Anything else: it doesn't tell.

`y`, `l`, `r` are log ages, with what multiplies the age put in first. For Gumbel and Logistic
they are ages. A window that opens at the start of the support is `l` = minus infinity. `X` is
the constant and the covariates. The functions take one row a unit. Repeat rows that
stand for several units, or give each sum its weight.

## By data and model

| the data | `cloglog` | `probit` | `logit` | function | read? |
|---|---|---|---|---|---|
| **A.** late entry; failures known exactly, and running units | maximum or none, always | maximum, none, compare | no covariate: maximum or none. One: maximum, compare. More: not covered | `ranges.bound`, `ranges.slope`, `late.early`; `logistic.plane`, `logistic.limits` | **yes** (parts 1 and 3) |
| **B.** as A, and units found failed or failed in a range; at least one exact | maximum, compare; none by a mix or, without covariates, by `convex` | the same | not covered | `ranges.verdict` | **yes** (part 2) |
| **C.** no exact failure; late entry or none | any of the four | the same | not covered | `seen.verdict` | **yes** (part 4) |
| **D.** windows that end; every unit an exact failure | as E | maximum or none, always | not covered | `windows.verdict` | **yes** (part 5) |
| **E.** as D, and running units whose window has no end | no covariate, or one factor: maximum or none. One covariate: maximum, compare. More: not covered | not covered | not covered | `weibull_windows.groups`, `.limits` | **yes** (part 6) |
| **F.** windows that end, any rows, at least one exact failure | no covariate, or one factor: maximum or none. More: not covered | not covered | not covered | `range_windows.groups` | no: **not yet** (part 7) |
| **G.** windows that end, no exact failure | not covered | not covered | not covered | – | – |

*Two repairs of the numbers* came after that reading and are being read now: the last steps of the search for
the best rate with the margin (`late._newton`, `unit()`), and the check of a mix after the programme
(`ranges.cone`). A, B, C and D use the first.

## A and B, step by step

1. *A mix:* none. The conditions are those of the same rows without late entry. Use the package's own
   programme with its check in exact arithmetic (`utils/no_maximum_proof.py`), not the one here: a
   programme alone takes ages that the covariates explain to 1e-8 for a mix.
2. *`B` = minus infinity* (no way out; an exact failure from new, say): maximum.
3. *The slope at the best flat law,* `ranges.slope(..., size=True)`, on ages put on [0, 1] by
   `Rows.unit()`. Within its margin of 0: compare.
   - Above 0: maximum. For `probit` only if no running unit and no unit from new has a rate
     within 1e-7 of 0 there: else compare.
   - Below 0: none for A with `cloglog`, and for A with `probit` if every unit failed. In B it proves
     nothing alone. Without covariates and with every unit late, `ranges.convex` = "below" proves none.
     Else compare.
4. *A with `probit`, late units only, the covariates only name groups:* none if in every group the
   failures' mean `y` isn't above the middle of the time watched (`late.early`).
5. *Else* compare. `ranges.bound` raises `ValueError` where it can't tell (units from new both
   found failed and running): it doesn't tell.

C and D go as `seen.verdict` and `windows.verdict` have it. In D a failure at the very end of its window
counts as one that may fall in the conditions of a mix, not as one that stays.

**What a refusal rests on.** Always: the mix. A: the slope below 0 where `L` is concave in the right
numbers; or failures early in every group. A, `logit`: `L` below `B` in every box. B and C: no law whose
hazard rises and is convex beats the flat one (no covariates). C also: every row can become
certain; or no law is above the one that gathers. D: the slope at the edge below 0, `L` being concave.

`B` is for the likelihood of `y`. For that of the age take off the exact failures' sum of `y` where
`y` is a log age.

## Cost

Seconds, the middle of five samples, one core (`cost.py`):

| | 20 units | 200 | 2,000 |
|---|---|---|---|
| A and B, 0 to 4 covariates | 0.01 | 0.01 | 0.03 |
| C, 0 to 4 covariates | 0.01 | 0.02 | 0.6 |
| D, 0 to 4 covariates | 0.003 | 0.01 | 0.4 |

| | 20 units | 60 |
|---|---|---|
| A, `logit`, no covariate (`plane`) | 0.6 | 2.3 |
| A, `logit`, one covariate with 3 values (`limits`) | 0.3 | 0.6 |
| E, no covariate (`groups`) | 0.03 | 0.1 |
| E, one covariate with 3 values (`limits`) | 0.1 | 0.3 |
| F, no covariate (`groups`) | 0.06 | 0.2 |
| F, 3 groups (`groups`) | 0.9 | 0.1 |

These are the highest of each row. The last six are medians with a long tail: up to 30 seconds. So
they need a limit on the boxes, and "it doesn't tell" beyond it.

- Parts 3, 6 and 7 need interval arithmetic (python-flint here, which the package doesn't depend on). Without it
  their slope tests can still prove a maximum, never none.

## Not to forget

- Every comparison has a margin that goes by the size of the terms, on scaled ages. A fixed
  one gave wrong refusals for small units and far origins. Very short stretches need a wider one.
  (`example_corrections.py`, `scale.py` and `ties.py` are good tests to take over.)
- Log ages as `log(1 + (x - m)/m)` (`ranges.of_ages`): a difference of logs loses the digits.
- A unit whose covariates change is several rows, each entering late. That's right for hazard
  models only.
- Test data with known answers: the `example_*.py` files and the seeds in `jobs*.txt`.
