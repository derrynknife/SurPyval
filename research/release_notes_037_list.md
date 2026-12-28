# The 0.37 notes, read as a user of 0.36 (dev e61bdcf11, docs/changelog.rst lines 7-858)

163 entries (22 added, 39 changed, 102 fixed), 855 lines. Lines are those of
e61bdcf11. Wordings below have the names as they are after the rename.
I ran about 150 calls on dev and on v0.36 side by side. Every example that has
its data in the notes gives what the notes say. What I did not try is at the end.

## A. First: a change that the notes leave out (check, then add)

The default Turnbull curve moves where the unit seen last was only found
failed (or a range covers all the other failures), not only with units running
before the first failure:

    sp.Turnbull.fit([3, 5, 8, 9], c=[0, 0, 0, -1]).sf(8)     0.0681 -> 0.1599
    sp.Weibull.fit(same, how="MSE").params          6.43, 2.23 -> 7.00, 2.02
    sp.Weibull.fit(same, how="MPP", heuristic="Turnbull")
                                                    5.01, 2.04 -> 5.61, 1.74

It follows from the same rule (such a row says nothing), and the Kaplan-Meier
option does not move. Please ask whoever wrote #2447 whether it is meant; if
it is, the entry at 789 must say it (wording in G, 789).

## B. What a user must know first: nothing of it stands at the top

It is spread over some 40 entries. New block, before **Added.**:

**Before you update.**

- **Fit again** what you fitted with 0.36 or before, if it has

  - units that entered long after most others had failed (a Gumbel, Gompertz or
    Weibull, plain, in a regression or by ``fit_bayes``), or a Gompertz
    regression truncated on both sides;
  - copulas with pairs that entered late, or were seen in narrow windows, or
    with lives found failed inside a window;
  - lives on two clocks, or ageing since a service, with units found failed
    that entered late;
  - joint models with items still running that have a ``tr``;
  - a ``GammaProcess`` with an ``alpha`` above about 1e5, or a coarse gauge and
    a stress;
  - a formula that recodes a text column by ``map``, ``apply``, ``transform``
    or ``case_when``.

  And work out again: bounds of ``Turnbull`` where units were withdrawn early
  beside ranges or units found failed, and pivotal bounds after a probability
  plot with ``on_d_is_0=True``.
- **Estimates can change without your doing anything.** Fits to truncated data,
  regressions on them, frailty fits, additive hazards with late entry and
  ``CoxPH`` on intervals with late entry now look for the highest of several
  peaks: such an estimate moves to a higher likelihood. A repair fit whose
  likelihood has no highest point is now kept at an ordinary peak near the
  data, which is lower than where it used to run off to. Other fits agree with
  0.36 to about five digits.
- **More data are refused.** Where it is proven that no best answer exists,
  ``fit`` raises ``NoFiniteMaximumError``, a ``ValueError``, with the reason and
  what to do. Most of these returned a model that meant nothing, with a warning
  or without. Code that fits many data sets should catch it.
- **"verified" now needs a proof for that fit**, so some fits say "not proven"
  where they said "verified": those of a class of your own above all.
- **Time.** Plain fits of a Weibull, Gumbel or Gompertz are about ten times as
  fast, and so is ``WeibullPH`` on complete or censored data. Slower: fits to
  truncated data (0.1 to 0.3 s more, a few seconds in some regressions),
  regressions on counts in windows whose search ends at a limit (4 to 13
  times), forward-clock panel models in doubt (up to three times, a few up to
  seven), and ``PyMC`` models with truncated data (up to half as long again).

Two statements of the notes are wrong as general ones and should not be used at
the top: "always to a higher likelihood" (the repair entry at 205 goes lower),
and "estimates do not change" beside 586 (789 changes them).

## C. (1) The same thing twice, and contradictions

Contradictions:

- 23 "Data with truncation are as before" is not true any more: PH(Rayleigh)
  with tl or tr, and PH(Gompertz) with tl, went from "not proven" to
  "verified" in my trial; 845 says so for the Exponential and Rayleigh.
- 285 "any number of covariates" and 691 "for up to three covariates" are both
  about maximum_check() of a truncated WeibullPH. They are two proofs, but it
  reads as a contradiction. One entry (G, 685).
- 303-306 (an offset: "an ordinary peak at best, as before") and 307 (refused)
  are about the same data. One entry (G, 299).
- 117, 233, 244, 257, 857 say ``model.other_peaks``; 825 says
  ``model.solution.optima``. Use ``model.solution.optima`` everywhere.
- 654 and 648-653 disagree in tone (found "in nearly every sample" / "most such
  fits are as they were"). Merge (G, 648).

Twice or more, to be one entry each (new wording in G at the first line):

| About | Lines |
|---|---|
| a truncated plain fit looks for every peak and can be proven | 64, 107, 231, 555, 823 |
| a truncated regression looks for every peak | 240, 249, 538, 837, 845, 857 |
| what a truncated regression says when it runs off | 352, 449, 545, 548, 552, 720, 847 |
| a check of the whole parameter space of a truncated regression | 285, 685 |
| whether there is a best answer, and check() | 9, 13, 99, 141, 170, 319, 540 |
| by spacings: "verified", solved directly, in a window | 81, 87, 113 |
| direct solution of plain fits | 220, 320 |
| direct solution of WeibullPH/AFT | 289, 297 |
| offsets | 299, 307 |
| repair models | 197, 202, 205, 519, 521 |
| frailty fits, two peaks and proofs | 595, 599, 603, 610, 613, 618, 623 |
| recurrent events with a frailty | 627, 633, 638 |
| causes fitted together (ParametricCompetingRisks) | 439, 571, 577, 581, 678 |
| ParametricPanelMultiState | 483, 559, 566 |
| copulas: proven; refused; counted wrongly | 40; 164, 192, 260; 366, 402, 405 |
| GammaProcess | 34, 156, 158, 488, 492, 495, 752 |
| PromotionTime | 324, 330 |
| limits of your own on coefficients | 357, 501, 513 |
| ProportionalOdds whose coefficients run away | 732, 736 |
| rows that say nothing | 789, 801 |
| additive hazards | 696, 703, 710, 740 |

That takes 163 entries to about 100.

## D. (2) Things that no release had

- 285: "it stopped at three". The method is new in 0.37. Drop the sentence.
- 180: "names what the method optimised, and never a theorem about the
  likelihood". The method is new. Drop; 91 covers it.
- 319: the same. Drop; 13 covers it.
- 320, first half: the start of a search "is worked out when it is first asked
  for". The direct solution it speaks of is new. Keep only the speed, in 220.
- 540: "``maximum_exists`` is ``True`` for more regressions". The name is new.
  Keep the last sentence only, in 170.

I checked that 0.36 had the fault, by running it or in its source, for 144
(Exponential, Normal, CoxPH), 178, 202, 205, 260, 314, 324, 463 (the
message), 533, 558, 645, 756, 763, 768, 771 (the attribute), 806, 816. For 279, 538,
552, 735-739, 740, 783 and 786 I could not tell; whoever wrote them should say.

## E. (3) Names that the rename changes

The script changes all 36 lines with ``maximum_exists``, ``maximum_check()`` or
``other_peaks`` by itself. By hand after it, as the sentence no longer reads:

- 9, 13 and 99: the first two are now parts of ``model.solution``. Put 99 first
  and make them one (G, 9).
- 117, 233, 244, 257, 857: the script writes ``model.solution.optima[1:]``.
  In the notes ``model.solution.optima`` reads better.
- 658: "``maximum``, ``maximum_gap``, ``solution.exists`` and
  ``solution.check()`` for KaplanMeier": write "``model.solution`` for ...".

## F. (4) Sentences not true of dev, or that I could not confirm

- 23, "Data with truncation are as before": not true (C).
- 789-798: true, and incomplete (A).
- 228, "The covariance of a Gumbel with counts of a million was 0.3% off": with
  counts of a million on five ages 0.36 and dev agree to eight digits. True of
  other data perhaps; drop it, or give the data.
- 770, "a sigma of -5e15": the number is rounding; I get -1.3e17. Write "a
  negative ``sigma`` of no meaning".
- 105, the example ``compare(at=100)``: on most small examples of the guides
  survival at 100 is 0. ``at=[5, 10]`` shows also that it takes several.
- 427, "``surpyval.pymc`` still has the first of these": a known fault told in
  the notes. Look again when the PyMC notes are in.
- 137-140 explains the notes of 0.36 to somebody who has not read them. Shorter
  in B.

## G. New wording, by first line (all others may stay as they are)

**9 (+ 13, 99, 141, 170 in part, 319, 540)**

- **model.solution: what the fit found, and how sure that is.** On every fitted
  model. ``exists`` is ``True`` where some parameter values are shown to be the
  best, ``False`` where none are, and ``None`` where neither is known;
  ``status`` says what the fit reached and ``gap`` how far it can be from the
  best. ``check()`` gives the reason and the theorem, and runs a proof that is
  too slow for every fit where there is one. ``optima`` lists the peaks that are
  known, the fit's own first; ``count_optima()`` says how many there are and how
  that is known; ``compare(at=[5, 10])`` sets them side by side (#2417).

**19 (+ 23)**

- **More regressions say** ``"verified"``: ``PH(Rayleigh)``, ``AFT(Rayleigh)``
  and ``PO(LogLogistic)`` with any censoring, ``PH(Gompertz)`` with failures and
  running units, and ``AFT`` of a Normal, Logistic or Gumbel whose covariates
  only name groups; an Exponential or Rayleigh, and some others, on truncated
  data too. The :doc:`Proof Record` lists them.

**53** (reliability growth, 10 lines)

- **Reliability growth models are proven the best at each fit** where they are,
  and say ``"verified"``: most of them by likelihood, and a ``ChangePoint`` with
  a given time. ``model.solution.check()`` does the same, in up to about ten
  seconds, for ``InflectionS``, ``CrowAMSAADiscrete`` and most other change
  points. Not with right truncation. The :doc:`Proof Record` has the list.

**64 (+ 107, 231, 555, 823)** under Changed

- **A plain fit to truncated data finds the peaks of its likelihood and takes
  the highest**, for a Weibull, Gumbel, GumbelLEV, Gompertz, Normal, LogNormal,
  Logistic or LogLogistic. It could stop at a lower one without a word:
  ``LogLogistic.fit([15, 4], n=[10, 1], tl=[10, 1])`` gave a median of 5.6 and
  gives 14.0. The others are in ``model.solution.optima``, and the fit warns of
  one that the data cannot tell from its own. **Estimates and bounds change
  where the data have several peaks.** Up to some 100 different rows (about
  1,000 ages for the last four) the fit can be proven the best as it is made,
  and takes 0.1 to 0.2 s longer; for more, and for a Gamma, Beta,
  InverseGaussian or BirnbaumSaunders, ask ``model.solution.check()`` (#2390).

**81 (+ 87, 113)**

- **Fits by moments and spacings.** ``how="MOM"`` for a Weibull or LogLogistic
  and ``how="MPS"`` for seven families are worked out without a search, also of
  ages that nearly agree or come in very large or small units. A fit by spacings
  proven to be the highest says ``"verified"``, of the product of spacings and
  not of the likelihood (#2419).
- **Spacings of data seen in one window** (one ``tl``, one ``tr``, or both):
  every peak is looked for and the highest taken, so **an estimate can change,
  to a better one**. Where there is no highest point the fit says so, and names
  the law that it runs to; a ``GumbelLEV`` could run off in silence. It takes
  0.1 to 0.3 s, where it took 0.02 (#2425).

**144** (8 lines)

- **A distribution or fitter class of your own gets none of SurPyval's proofs**,
  and says ``"not proven"`` at most. One derived from the ``Exponential``, the
  ``Normal`` or ``CoxPH``, say, could be called ``"verified"`` by a proof about
  our formula. Checks that hold for any distribution, such as too few different
  ages, still refuse.

**152** Keep the first sentence and make the list one line per model, with 212,
260, 266, 275, 279, 307, 324, 645, 672, 714, 718 and 723 in it, a line each.
They are all "refused now", and stand in twelve places. The long ones:

  - 260: a copula of two series in exactly the same order whose margins give
    both values of every row the same probability (it ended at a dependence of
    1e15, with a warning);
  - 266: a Logistic or LogLogistic whose units all entered at one age, where a
    constant rate from then on (for the LogLogistic one that falls as one over
    the age) explains the failures better;
  - 279: a truncated Gompertz that one failure age explains;
  - 324: a ``PromotionTime`` whose failures do not slow down before the end of
    the test: the message names the law to fit in its place;
  - 672: a ``DestructiveDegradation`` with a Weibull or LogLogistic response
    whose readings cannot tell where its path goes.

**170** (8 lines)

- **"no finite maximum" is no longer said where a best answer is shown to
  exist.** Such a fit is made again from up to five other starts, **so its
  numbers can change**; where none does better it is ``"unverified"``, with
  Wald bounds of ``nan``. ``Gompertz.fit([27, 23, 2, 1, 6, 16], c=[1, 1, -1, 1,
  1, -1], n=[33, 28, 34, 21, 25, 1])`` gave a shape of -18625 and gives -2.28.

**205 (+ 197, 202, 519, 521)** 197 and 202 stay; the rest:

- **A repair fit whose likelihood has no highest point** is kept at an ordinary
  peak near the data, as a ``"local maximum"`` with a warning, or is ``"no finite
  maximum"`` and names ``q`` (or ``rho``). It used to return a ``q`` that had run
  off, up to 1e32, at times in silence. On ``load_g1_kaminskiy_krivtsov()``
  Kijima II gives ``q = 0`` in place of 7e27; its log-likelihood is lower
  (-45.99 for -44.54), as the higher one belongs to no model. Such a fit has no
  ``repair_test()`` and no likelihood-ratio bound.

**220 (+ 320)** (11 + 5 lines)

- **Weibull, Gumbel, GumbelLEV and Gompertz fits are solved directly**, without
  a general search, for failures and units still running, also with late entry
  (a GumbelLEV: failures and units found failed), and are about ten times as
  fast. ``maximum`` is ``"verified"`` for some that were ``"not proven"``.
  Estimates can move in the 6th or 7th digit, now and then the 5th, towards the
  maximum. ``model.optimizer`` is ``"direct"`` (#2407, #2433).

**240 (+ 249, 538, 837, 845, 857)**

- **Regressions on truncated data look for every peak.** ``WeibullPH``,
  ``WeibullAFT``, ``GumbelPH``, ``LogNormalAFT``, those of an ``Exponential`` or
  ``Rayleigh``, and an ``AcceleratedLife`` of a Normal or LogNormal could stop at
  a lower peak without a word. **Such estimates change, to a higher
  likelihood.** The peaks that were left are in ``model.solution.optima``; one
  inside the 95% region is told of in a warning, as the standard errors and one
  likelihood-ratio interval describe the fit's own peak alone. Where the data
  are not proven to have a best answer an Exponential or Rayleigh can stay
  where it was: it is then a ``"local maximum"``, and the warning names the
  ``init`` to fit from. With more than 1,000 rows, or two covariates or more of
  an Exponential, a peak can still be missed (#2392, #2400, #2421).

**289 (+ 297)**

- **WeibullPH and WeibullAFT without truncation, penalty or fixed parameters are
  worked out directly**, about ten times as fast. Estimates can move in the 5th
  to 7th digit. ``init`` is not used for them, and ``model.res`` has no ``jac``,
  ``hess_inv`` or ``njev`` (#2431).

**299 (+ 307)**

- **Fits with an offset.** Those of an ``InverseGaussian``, ``Exponential``,
  ``Rayleigh`` or ``Gompertz`` say ``"verified"`` where they are the best. For a
  ``Weibull``, ``LogNormal``, ``LogLogistic`` or ``Gamma`` with exact failures
  the likelihood has no highest point: the fit is an ordinary peak, a ``"local
  maximum"`` as before, and **where there is proven to be none it is refused**,
  with what to fit in its place. It returned parameters that meant nothing, with
  a warning.

**352 (+ 449, 545, 548, 552, 720, 847)**

- **What a regression on truncated data says when its search runs off** is right
  more often. In 0.36 most proportional hazards, accelerated failure time and
  odds fits whose scale ran off returned it without a warning: they warn again,
  also where it runs off at some covariates alone. A fit that only stopped on
  level ground is searched again, and its estimates can change, to a higher
  likelihood. A best fit is no longer called a lower peak because of rounding
  ("1e+10 higher elsewhere") (#2391, #2400).

**366 (+ 402, 405)**

- **Copulas on pairs with truncation: fit again.** A pair whose window, or
  interval, holds next to nothing of a margin counted for hundreds of units of
  log-likelihood (+3171 reported where -62 is right), in every release from 0.21
  on. A life found failed that entered late counted as if it could have failed
  from birth on, and one still running with a ``tr`` as if it could fail at any
  later age. Pairs far out in the tails hardly counted. With ``how="IFM"``, the
  default, none of this gave a warning (#2408, #2429, #2437).

**373** (10 lines)

- **Two clocks and service ageing: units found failed that entered late** were
  read as if they could have failed at any age up to ``x``. They count as failed
  between their entry and ``x`` now. **Fit again** if you have them: estimates,
  standard errors and bounds change (#2438).

**473** (9 lines)

- **Data next to the edge of having no best fit are fitted.** Within rounding of
  that edge a one-sample fit was refused with ``NoFiniteMaximumError`` though
  there is a best answer. It is refused now only where it is surely so. No data
  that could be fitted are refused (#2353).

**571 (+ 439, 577, 581, 678)**

- **ParametricCompetingRisks** (and its regression). Fits to inspections or late
  entry that gave an infinite ``neg_ll``, no bounds, or their starting values
  now work, also in ``fit_bayes``. A cause whose law runs off is searched again,
  and if nothing is better the warning names the cause and what to fit. ``cif``
  is right with shapes near 0, where the causes could add up to more than 1
  (#2382, #2383, #2395, #2396, #2424).

**595 (+ 599, 603, 610, 613, 618, 623)**

- **A shared frailty fit takes the higher of two peaks**, which can be at a large
  variance with very different coefficients: **an estimate can change**. It is
  searched above a variance of 100 too, and compared with the model without a
  frailty (#2347, #2368, #2372).
- **Frailty fits can be** ``"verified"``: a gamma frailty with a Weibull or an
  Exponential baseline up to 400 rows, and a ``CoxFrailty`` where no frailty is
  best; ``model.solution.check()`` can prove others.
- Where the likelihood of a frailty fit has no highest point, an ordinary peak
  is kept as a ``"local maximum"``, with a warning and without likelihood-ratio
  bounds; with no such peak the data are refused, or the fit says ``"no finite
  maximum"``. With late groups it ran off without a warning. One group is fitted
  without a frailty, with a warning (#2362).

**648 (+ 654)**

- **A Gompertz is fitted alike in any unit of age**, in ``Frailty``, by
  ``how="MPS"`` and with a ``tr``. It could stop short on ages in the thousands
  or below 1 (a ``theta`` of 0.10 where it is 0.58), and with a ``tr`` the peak
  that was reported depended on the unit. Regressions with a ``tr`` can still
  stop at the lower one (#2373, #2374, #2385).

**657** (10 lines) to Added

- **Non-parametric fits say whether they are the most likely curve**, by
  ``model.solution``: ``KaplanMeier``, ``Turnbull`` with the Kaplan-Meier option,
  ``CompetingRisks``, ``MultiState``, ``BivariateTurnbull`` and the panel-count
  models. ``Turnbull``'s default curve is ``"not applicable"``, as it is not the
  likelihood's. ``KaplanMeier`` and ``CompetingRisks`` warn where the estimate
  reaches 0 before a later unit enters. See :doc:`/proofs/nonparametric`.

**685 (+ 285)** (11 + 4 lines) to Added

- **Regressions on truncated data can be proven the best**, on request:
  ``model.solution.check()`` looks at every parameter value, for proportional
  hazards, accelerated failure time, proportional odds, accelerated life and
  distributional regressions with up to three covariates, and for a
  ``WeibullPH``, ``WeibullAFT`` or ``GumbelPH`` without right truncation with any
  number. Where other parameters are better it names them, to be given as
  ``init``. It takes from a fraction of a second to minutes, and can end with
  "the work ran out". See :doc:`/proofs/truncated_regressions`.

**789 (+ 801)** (12 + 5 lines; the first part if A is meant)

- **Rows that say nothing about the life no longer move an answer.** Such a row
  is a unit still running at age 0 or before the first failure, or a range that
  takes in all the others, as of a unit found failed after every other failure.
  **The default** ``Turnbull`` **curve changes where you have them, and with it
  fits by** ``how="MSE"`` **and plotting positions**: survival at 8 of
  ``Turnbull.fit([3, 5, 8, 9], c=[0, 0, 0, -1])`` was 0.068 and is 0.160.
  ``aic_c()`` and ``bic()`` do not count such a range as a failure, and a unit
  running at 0 no longer turns ``"verified"`` into ``"unverified"``. The rows
  stay in the data (#2346, #2447).

## H. Order

Some entries under Fixed are new abilities or changes: 540, 613, 627, 657,
667, 685, 696 and 845 belong under Added; 595, 603, 633, 638, 703, 710, 714,
723, 823, 837 and 847 under Changed. In each part I would put the entries by
model (plain fits, regressions, frailty, competing risks and multi-state,
repair and growth, degradation, copulas, non-parametric, Bayesian), with those
in bold first: now a reader with one model has to read all 855 lines.

## I. Not tried

Notes without data to run: 26-29, 34-39, 44-47, 152-169 but for PH(Gompertz),
212-219, 357, 366-411 but for their existence, 412-442, 443, 455, 483-496,
501, 517, 530, 559-585, 595-644, 667, 672, 696-728, 732-755, 776-788, 813,
837-857. The times (220, 289, 320) I tried once each: 11.6 to 1.0 ms for a
Weibull of 30, 14.7 to 1.7 ms for a Gompertz, 80 to 7 ms for a WeibullPH of
2,000 rows and 5 covariates.
