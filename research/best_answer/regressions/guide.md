# Building this into the package: what to build, and what not yet

One page for whoever writes the test for regressions on data with windows (`tl`, `tr`).
Arguments and checks are in `README.md`, by part. **Build only what a second person has
read.** The rest returns "it doesn't tell", as today.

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
| **A.** late entry; failures known exactly, and running units | maximum or none, always | see below | – | `ranges.bound`, `ranges.slope`, `late.early` | **yes: build** (part 1, sections 0 to 3) |
| **B.** as A, and units found failed or failed in a range; at least one exact | maximum, compare; none only by a mix | the same | – | `ranges.verdict` without its last step, `convex()` | **yes: build** (part 2) |
| B, no covariate, slope below 0 | none in most cases | the same | – | `ranges.convex` | proof yes; its numbers were corrected and not read again: **not yet** |
| **C.** no exact failure, late entry or none | any of the four | the same | – | `seen.verdict` | one step corrected and not read again: **not yet** |
| **A**, `logit` | – | – | no covariate: maximum or none. One: maximum, compare. More: not covered | `logistic.plane`, `logistic.limits` | no: **not yet** (part 3) |
| **D.** windows that end; every unit an exact failure | as E | maximum or none, always | not covered | `windows.verdict` | no: **not yet** (part 5) |
| **E.** as D, and running units whose window has no end | no covariate, or one factor: maximum or none. One covariate: maximum, compare. More: not covered | not covered | not covered | `weibull_windows.groups`, `.limits` | no: **not yet** (part 6) |
| **F.** windows that end, and any other row | not covered | not covered | not covered | – | – |

## A and B, step by step

1. *A mix:* none. The conditions are those of the same rows without late entry, so the
   programme the package has does it, with its check in exact numbers.
2. *`B` = minus infinity* (no way out; an exact failure from new, say): maximum.
3. *The slope at the best flat law,* `ranges.slope(..., size=True)`, on ages put on [0, 1] by
   `Rows.unit()`. Within its margin of 0: compare.
   - Above 0: maximum. For `probit` only if no running unit and no unit from new has a rate
     within 1e-7 of 0 there: else compare.
   - Below 0: none for A with `cloglog`, and for A with `probit` if every unit failed. In B
     it proves nothing: compare.
4. *A with `probit`, late units only, the covariates only name groups:* none if in every group the
   failures' mean `y` isn't above the middle of the time watched (`late.early`).
5. *Else* compare. `ranges.bound` raises `ValueError` where it can't tell (units from new both
   found failed and running): it doesn't tell.

A refusal for A rests on two things: the mix, and "slope below 0" where `L` is concave in the
right numbers. For B it rests on the mix alone.

`B` is for the likelihood of `y`. For that of the age take off the exact failures' sum of `y` where
`y` is a log age.

## Cost

Seconds, the middle of five samples, one core (`cost.py`):

| | 20 units | 200 | 2,000 |
|---|---|---|---|
| A and B, `cloglog`, 0 to 4 covariates | 0.003 | 0.005 | 0.02 |
| A and B, `probit`, 0 to 4 covariates | 0.1 | 0.01 | 0.3 |
| C, 0 to 4 covariates | 0.1 | 0.06 | 0.6 |
| D, 0 to 4 covariates | 0.003 | 0.01 | 0.4 |

| | 20 units | 60 |
|---|---|---|
| A, `logit`, no covariate (`plane`) | 0.6 | 2.3 |
| A, `logit`, one covariate with 3 values (`limits`) | 0.3 | 0.6 |
| E, no covariate (`groups`) | 0.03 | 0.1 |
| E, one covariate with 3 values (`limits`) | 0.1 | 0.3 |

These are the highest of each row. The last four are medians with a long tail: up to 30 seconds. So
they need a limit on the boxes, and "it doesn't tell" beyond it.

- `late.verdict` finds the same `B` as `ranges.bound`, but slowly for `probit`: use the latter.
- Parts 3 and 6 need interval arithmetic (python-flint here, which the package doesn't depend on).

## Not to forget

- Every comparison has a margin that goes by the size of the terms, on scaled ages. A fixed
  one gave wrong refusals for small units and far origins (`example_corrections.py`,
  `scale.py`: good tests to take over).
- Log ages as `log(1 + (x - m)/m)` (`ranges.of_ages`): a difference of logs loses the digits.
- A unit whose covariates change is several rows, each entering late. That's right for hazard
  models only.
- Test data with known answers: the `example_*.py` files and the seeds in `jobs*.txt`.
