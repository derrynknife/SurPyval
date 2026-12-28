# The 0.37 notes: old line -> new entry

Old lines are those of docs/changelog.rst at e61bdcf11; new entries are counted from the top of the section. OUT: left out, and why.

| Old line | Old entry | New |
|---|---|---|
| 9 | **Whether there is a best answer at all.** ``model.maximum_e | 6 |
| 13 | **The reason, on request.** ``model.maximum_check()`` says w | 6 |
| 16 | **Three new pages.** :doc:`Proof Record` lists what is prove | 7 |
| 19 | **More regressions are proven to be at the maximum of their  | 15 |
| 26 | **CoxPH on intervals, and ProportionalOdds.** ``IntervalCoxP | 2, 5, 43 |
| 30 | **The Cox partial likelihood has a page of proofs:** exactly | 18 |
| 34 | **Degradation.** ``GammaProcess``, ``WienerProcess`` and ``D | 24 |
| 40 | **Copulas.** ``Clayton``, ``Gumbel``, ``Frank`` and ``Joe``  | 25 |
| 44 | **Lives on more than one clock.** Most fits of an equivalent | 21 |
| 48 | **Repair models say whether their fit is the best there is.* | 22 |
| 53 | **Reliability growth models are proven the best at each fit. | 23 |
| 63 | ``JelinskiMoranda`` takes one failure, where it came before  | 26 |
| 64 | **A truncated fit can be proven to be the best one**, for a  | 12 |
| 68 | **from_moments: a distribution with a given mean and standar | 8 |
| 74 | **Regressions by moments and by product of spacings.** ``Wei | 9 |
| 81 | **Fits by moments and by spacings without a search.** ``how= | 10 |
| 87 | ``model.maximum`` of a fit by spacings that is proven to be  | 10 |
| 91 | **A fit by** ``how="MPS"``, ``"MSE"``, ``"MPP"`` **or** ``"M | 11 |
| 95 | **Counts can be proven to be fitted best** (``"verified"``): | 13 |
| 99 | **model.solution** is new, on every fitted model: the answer | 6 |
| 107 | **A** ``Logistic`` **or** ``LogLogistic`` **fitted to trunca | 12 |
| 113 | **Fits by product of spacings to data seen in one window.**  | 5, 36 |
| 125 | The lowest versions that SurPyval installs beside are ones t | 27 |
| 132 | On pandas before 3.1, a formula refuses a recode of a pandas | 28 |
| 137 | ``"verified"`` means that the most any other values can be b | 4 |
| 141 | "No finite maximum" says where a search ended, and does not  | 6 |
| 144 | **A distribution or fitter class of your own gets none of Su | 4, 29 |
| 151 | ``maximum_gap`` leaves room for the rounding of the slopes,  | 30 |
| 152 | **More data that are proven to have no best answer are refus | 3, 31 |
| 170 | **"no finite maximum" is no longer said where a best answer  | 2, 32 |
| 178 | A model whose parameters were changed by hand after the fit  | 30 |
| 180 | ``maximum_check()`` of a fit by ``how="MPS"``, ``"MSE"``, `` | 11 |
| 182 | **"local maximum" where the likelihood has no upper limit, b | 33 |
| 188 | **Proportional hazards with a covariate far from 0** make on | 5, 33, 44 |
| 192 | Copulas with margins fitted first (``how="IFM"``): rows that | 53 |
| 195 | With ``tie_method="exact"``, ``CoxPH`` says ``"verified"`` o | 18 |
| 197 | **Repair models take data with few different times between f | 50 |
| 202 | **Data proven to have no best repair fit are refused where t | 31, 51 |
| 205 | **A repair fit with no best answer is kept at an ordinary pe | 2, 51 |
| 212 | **More reliability growth data that are proven to have no be | 31 |
| 217 | A least-squares growth fit that is no closer to the MCF than | 52 |
| 220 | **A Weibull, Gumbel, GumbelLEV and Gompertz fit is solved di | 5, 34 |
| 231 | **A fit to truncated data finds every peak of its likelihood | 2, 5, 35 |
| 240 | **Regressions on truncated data look for every peak too.** A | 2, 41 |
| 249 | ``ExponentialPH`` and other regressions on truncated data co | 41 |
| 260 | A ``Clayton``, ``Gumbel``, ``Joe``, ``Frank``, ``Gaussian``  | 31 |
| 266 | **A Logistic or LogLogistic whose units all entered at one a | 31 |
| 275 | Units that all entered at one age, or were all seen through  | 31 |
| 279 | A Gompertz on truncated data that one failure age explains i | 31 |
| 285 | ``maximum_check()`` of a truncated ``WeibullPH``, ``WeibullA | 16 |
| 289 | **A WeibullPH or WeibullAFT fit without truncation, a penalt | 5, 40 |
| 297 | The standard errors of their coefficients and shape stay rig | 40 |
| 299 | **An offset: "verified" where the fit is shown to be the bes | 37 |
| 307 | **An offset: data that leave no peak are refused.** Where a  | 31, 37 |
| 311 | **Mixtures: "verified" where no other mixture is better.** F | 14 |
| 314 | **MixtureCure without covariates on the share.** Where the b | 45 |
| 319 | ``model.maximum_check()`` says of an offset or a mixture wha | 6 |
| 320 | A plain ``Weibull``, ``Gumbel``, ``GumbelLEV`` or ``Gompertz | 5, 34 |
| 324 | ``PromotionTime`` refuses data whose failures do not slow do | 31, 38 |
| 330 | ``PromotionTime`` fits without windows are no longer refused | 38 |
| 333 | **A** ``NegativeBinomial`` **or** ``BetaGeometric`` **of cou | 5, 31, 39 |
| 343 | **A text column recoded in a formula is read alike on every  | 1, 71 |
| 352 | **A regression on truncated data no longer calls its best fi | 72 |
| 357 | A proportional hazards fit with a link and limits of your ow | 74 |
| 359 | **Regressions with a Gompertz baseline could be wrong in 0.3 | 1, 60 |
| 366 | **Copulas on pairs seen in a late or narrow window.** Where  | 1, 89 |
| 373 | **Two clocks and service ageing: units found failed that ent | 1, 86 |
| 383 | **Two clocks with a ``k`` of 0: standard errors.** Those of  | 1, 87 |
| 389 | **Joint models: items still running that have a right trunca | 1, 88 |
| 395 | **The reason for refusing a regression is true of data seen  | 73 |
| 402 | Copula fits count a pair far out in the tails of its margins | 1, 89 |
| 405 | **Copula fits count a censored life inside its own truncatio | 1, 89 |
| 412 | **Bayesian fits with a unit that entered late at a steep haz | 1, 57 |
| 418 | **PyMC models with truncated data.** ``surpyval.pymc.log_lik | 5, 58 |
| 423 | ``surpyval.torch``: the loss of a ``Gamma`` or ``Generalized | 59 |
| 427 | **A fit with a** ``Logistic`` **or** ``LogLogistic`` **law a | 63 |
| 432 | The bounds on ``sf``, ``ff``, ``Hf`` and ``hf`` of a ``Gener | 64 |
| 439 | ``ParametricCompetingRisks.fit_bayes``: the likelihood of a  | 84 |
| 443 | **Pivotal bounds after a probability plot that shows the run | 1, 69 |
| 449 | **A regression whose scale runs off warns again.** Where uni | 72 |
| 455 | **A case-cohort fit without a best answer says so.** In some | 1, 80 |
| 463 | Where every unit failed, the warning that a regression has n | 73 |
| 466 | An accelerated failure time fit with covariates that change  | 73 |
| 471 | A ``Beta`` with a limited share (``lfp=True``) refused data  | 67 |
| 473 | **Data next to the edge of having no best fit are fitted.**  | 62 |
| 483 | ``ParametricPanelMultiState`` (forward clock): ``neg_ll``, a | 85 |
| 488 | **GammaProcess on very precise readings.** The search stoppe | 1, 92 |
| 492 | A ``GammaProcess`` with an increment of 0 over a time in whi | 92 |
| 495 | ``GammaProcess`` and ``WienerProcess`` with one stress can h | 92 |
| 497 | Some fits of ``CoxPH`` on intervals, ``IntervalCoxPH`` and ` | 43 |
| 501 | **Limits of your own on the coefficients of a proportional h | 74 |
| 507 | **A distribution of your own with the name of one of SurPyva | 75 |
| 513 | A proportional hazards fit with a link and limits of your ow | 74 |
| 517 | A service-ageing fit with ``theta`` held and ``p`` free coul | 87 |
| 519 | A repair fit that stopped at the lower of two peaks goes to  | 51 |
| 521 | **A repair fit that ran off says so.** With a Gamma or a Log | 31, 51 |
| 530 | Growth models of counts from several systems: an interval in | 90 |
| 533 | ``InflectionS``: a least-squares fit could miss the closest  | 52 |
| 536 | ``JelinskiMoranda``: data within rounding of having no best  | 90 |
| 538 | A truncated ``WeibullPH``, ``WeibullAFT`` or ``GumbelPH`` wh | 41 |
| 540 | ``maximum_exists`` is ``True`` for more regressions on units | 6 |
| 545 | Where failures are rare in one group alone, or in some mix o | 72 |
| 548 | Where only the search saw a truncated regression run off, th | 72 |
| 552 | Where one line explains every row of truncated data, a fit n | OUT: 0.36 does not show it (some 200 fits to small data sets on one line: none) |
| 555 | A Gompertz fit to data with a ``tr`` is also started from an | 35 |
| 558 | ``lfp=True`` warns that every share is equally likely where  | 67 |
| 559 | **Multi-state models fitted to inspections say when a law ha | 85 |
| 566 | ``ParametricPanelMultiState`` on the forward clock sees a la | 5, 85 |
| 571 | ``ParametricCompetingRisks`` with left- or interval-censored | 84 |
| 577 | **Parametric competing risks with failures found in a window | 84 |
| 581 | Competing risks: ``cif`` of ``ParametricCompetingRisks``, of | 84 |
| 586 | **Turnbull's bounds were too narrow where units were withdra | 1, 82 |
| 595 | **A shared frailty fit could stop at the lower of two peaks. | 2, 47 |
| 599 | A parametric frailty fit that ended at a variance of 0 could | 47 |
| 603 | **Where every group entered late** (``tl``, ``entry_selects= | 5, 48 |
| 610 | A frailty fit to very large groups that entered late could s | 47 |
| 613 | **A frailty fit is proven to be the best one** (``"verified" | 12, 19 |
| 618 | Where the failures of every group are together at the end of | 48 |
| 623 | A frailty fit at a ``"local maximum"`` says so in its printo | 47, 48 |
| 627 | **Recurrent events with a frailty are proven to be the best  | 19 |
| 633 | Recurrent events that are all at the very end of their own c | 49 |
| 638 | An inverse Gaussian frailty of recurrent events can come out | 49 |
| 645 | ``pooled_rate(..., kind="probability", method="MLE")`` refus | 31 |
| 648 | **A Gompertz is fitted alike in any unit of age.** A ``Frail | 61 |
| 654 | **The higher of two peaks of a right-truncated Gompertz** is | 61 |
| 657 | **Non-parametric fits say whether they are the most likely c | 20 |
| 667 | ``maximum_check()`` of a ``Turnbull`` fit with the Kaplan-Me | 20 |
| 672 | ``DestructiveDegradation`` with a Weibull or LogLogistic res | 31 |
| 678 | Causes fitted together to inspection intervals (``Parametric | 84 |
| 685 | **A check of the whole parameter space covers regressions on | 16 |
| 696 | **Whether an additive hazards fit is the best there is** can | 17 |
| 703 | **An additive hazards fit with late entry could stop at the  | 2, 46, 78 |
| 710 | ``AcceleratedLife`` with ``Linear`` or ``GeneralLinear`` in  | 2, 46 |
| 714 | ``ExcessHazard`` refuses all the data on which the covariate | 31, 79 |
| 720 | A regression on truncated data warns where its scale runs of | 72 |
| 723 | ``ProportionalIntensityNHPP`` with a growth model as its bas | 31, 91 |
| 729 | A ``Gompertz`` with late entry could report a wrong log-like | 56 |
| 732 | A ``ProportionalOdds`` fit, plain or with a ``penalizer`` of | 76 |
| 736 | A penalised ``ProportionalOdds`` fit whose coefficients run  | 76 |
| 740 | An additive hazards fit with a Rayleigh baseline stopped wit | 78 |
| 744 | **A unit still running at** ``x`` **with a finite right trun | 70 |
| 752 | A gauge fit of a gamma process (``GammaProcess.fit(gauge=... | 1, 92 |
| 756 | ``how="MPS"`` and ``"MSE"`` fit data that were refused for h | 68 |
| 759 | ``how="MPS"`` with a ``Weibull``, ``LogNormal`` or ``LogLogi | 68 |
| 763 | ``how="MPS"`` without an offset, and ``how="MSE"``, warn whe | 68 |
| 766 | ``how="MPP"`` with an offset looks over every offset: it tak | 68 |
| 768 | ``how="MPP"`` with ``on_d_is_0=True`` and failures at one ag | 68 |
| 771 | ``BuckleyJames`` says ``converged=True`` only where its coef | 81 |
| 776 | Proportional hazards, proportional odds and parametric frail | 77 |
| 781 | A ``LogNormalPO`` with a covariate far from 0, such as a yea | 77 |
| 783 | A regression whose baseline runs off no longer names, in its | 73 |
| 786 | Bootstrap bounds on the survival of a degradation model, at  | 93 |
| 789 | **Rows that say nothing about the life stay in the data and  | 2, 54 |
| 801 | **A unit still running at age 0 no longer spoils a fit**: it | 54 |
| 806 | A ``Poisson`` of counts that are all 0 is fitted with ``mu`` | 65 |
| 811 | A weighted ``NegativeBinomial`` is compared with a Poisson f | 66 |
| 816 | ``Turnbull.fit`` with ``turnbull_estimator="Kaplan-Meier"``  | 83 |
| 823 | **A** ``Normal``, ``LogNormal``, ``Logistic`` **or** ``LogLo | 35 |
| 829 | **A unit that entered late at a steep hazard no longer ruins | 1, 55 |
| 837 | **An Exponential or a Rayleigh in proportional hazards or ac | 41 |
| 845 | Where the likelihood of such a fit is proven to have one pea | 15 |
| 847 | **A regression on truncated data no longer says "No finite m | 42 |
| 857 | Where a fit leaves a lower peak in this way, the peak is kep | 41 |

## New entries

1. Upgrading from 0.36: **Fit again** what you fitted with 0.36 or before, if it has
2. Upgrading from 0.36: **Estimates can change without your doing anything.** Fits to truncate
3. Upgrading from 0.36: **More data are refused.** Where the data are shown to have no best an
4. Upgrading from 0.36: **"verified" means that the most any other values can be better by was
5. Upgrading from 0.36: **Time.** Plain fits of a ``Weibull``, ``Gumbel``, ``GumbelLEV`` or ``
6. Added: **model.solution: what a fit found, and how sure that is.** Every fitt
7. Added: **Three new pages.** :doc:`Proof Record` lists what is proven, argued 
8. Added: **from_moments: a distribution with a given mean and standard deviatio
9. Added: **Regressions by moments and by product of spacings.** ``WeibullAFT``,
10. Added: **Fits by moments and by spacings without a search.** ``how="MOM"`` fo
11. Added: **A fit by** ``how="MPS"``, ``"MSE"``, ``"MPP"`` **or** ``"MOM"`` **sa
12. Added: **A truncated fit can be shown to be the best one**: a ``Weibull``, ``
13. Added: **Counts can be shown to be fitted best** (``"verified"``): ``Negative
14. Added: **Mixtures say** ``"verified"`` **where no other mixture is better**: 
15. Added: **More regressions say** ``"verified"`` where they said ``"not proven"
16. Added: **Regressions on truncated data can be checked over the whole paramete
17. Added: **Whether an additive hazards fit is the best there is** can be shown 
18. Added: **The Cox partial likelihood has a page of proofs:** exactly when it h
19. Added: **Frailty fits can be shown to be the best** (``"verified"``): a gamma
20. Added: **Non-parametric fits say whether they are the most likely curve**, by
21. Added: **Lives on more than one clock.** Most fits of an equivalent time scal
22. Added: **Repair models say whether their fit is the best there is.** ``Genera
23. Added: **Reliability growth models are shown to be the best at each fit**, wh
24. Added: **Degradation.** ``GammaProcess``, ``WienerProcess`` and ``Destructive
25. Added: **Copulas.** ``Clayton``, ``Gumbel``, ``Frank`` and ``Joe`` of three o
26. Added: ``JelinskiMoranda`` takes one failure, where it came before the end of
27. Changed: The lowest versions that SurPyval installs beside are ones that work: 
28. Changed: On pandas before 3.1, a formula refuses a recode of a pandas ``"string
29. Changed: **A distribution or fitter class of your own gets none of SurPyval's p
30. Changed: ``maximum_gap`` leaves room for the rounding of the slopes, and is a l
31. Changed: **Data that are shown to have no best answer are refused**, with a ``N
32. Changed: **"no finite maximum" is no longer said where a best answer is shown t
33. Changed: **"local maximum" where the likelihood has no upper limit, but an ordi
34. Changed: **A** ``Weibull``, ``Gumbel``, ``GumbelLEV`` **or** ``Gompertz`` **fit
35. Changed: **A plain fit to truncated data looks for every peak of its likelihood
36. Changed: **Fits by product of spacings to data seen in one window.** With ``tl`
37. Changed: **Fits with an offset.** Those of an ``InverseGaussian``, ``Exponentia
38. Changed: ``PromotionTime`` without windows is no longer refused for having few 
39. Changed: **A** ``NegativeBinomial`` **or** ``BetaGeometric`` **of counts in win
40. Changed: **WeibullPH and WeibullAFT without truncation, a penalty or fixed para
41. Changed: **Regressions on truncated data look for every peak too.** ``WeibullPH
42. Changed: **A regression on truncated data that only stopped on level ground is 
43. Changed: **CoxPH on intervals, and ProportionalOdds.** ``IntervalCoxPH``, ``Cox
44. Changed: **Proportional hazards with a covariate far from 0** make one more sea
45. Changed: **MixtureCure without covariates on the share.** Where the best share 
46. Changed: **Additive hazards, accelerated life and excess hazard fits go on to a
47. Changed: **A shared frailty fit takes the higher of two peaks**, so an estimate
48. Changed: **A frailty fit whose likelihood has no highest point** is kept at an 
49. Changed: **Recurrent events with a frailty, all at the very end of their cluste
50. Changed: **Repair models take data with few different times between failures.**
51. Changed: **A repair fit with no best answer is kept at an ordinary peak near th
52. Changed: A least-squares growth fit that is no closer to the MCF than the model
53. Changed: Copulas with margins fitted first (``how="IFM"``): rows that are near 
54. Changed: **Rows that say nothing about the life no longer move an answer.** Suc
55. Fixed: **A unit that entered late at a steep hazard no longer ruins a fit.** 
56. Fixed: A ``Gompertz`` with late entry could report a wrong log-likelihood at 
57. Fixed: **Bayesian fits with a unit that entered late at a steep hazard, or wa
58. Fixed: **PyMC models with truncated data.** ``surpyval.pymc.log_likelihood`` 
59. Fixed: ``surpyval.torch``: the loss of a ``Gamma`` or ``GeneralizedGamma`` wi
60. Fixed: **Regressions with a Gompertz baseline could be wrong in 0.36 on data 
61. Fixed: **A Gompertz is fitted alike in any unit of age.** A ``Frailty(Gompert
62. Fixed: **Data next to the edge of having no best fit are fitted.** Whether da
63. Fixed: **A** ``Logistic`` **or** ``LogLogistic`` **fit with an age at the ver
64. Fixed: The bounds on ``sf``, ``ff``, ``Hf`` and ``hf`` of a ``GeneralizedGamm
65. Fixed: A ``Poisson`` of counts that are all 0 is fitted with ``mu`` = 0, and 
66. Fixed: A weighted ``NegativeBinomial`` is compared with a Poisson fitted with
67. Fixed: With ``lfp=True`` a ``Beta`` refused data in which a unit failed in a 
68. Fixed: **Fits by other methods than likelihood.**
69. Fixed: **Pivotal bounds after a probability plot that shows the running units
70. Fixed: **A unit still running at** ``x`` **with a finite right truncation** `
71. Fixed: **A text column recoded in a formula is read alike on every pandas.** 
72. Fixed: **What a regression on truncated data says of itself is right more oft
73. Fixed: **The reasons that a regression gives are true of its data.** A refusa
74. Fixed: **Limits of your own on the coefficients of a proportional hazards fit
75. Fixed: **A distribution of your own with the name of one of SurPyval's** (a s
76. Fixed: A ``ProportionalOdds`` fit whose coefficients run away, plain or with 
77. Fixed: Proportional hazards, proportional odds and parametric frailty fits wh
78. Fixed: Additive hazards: a fit with a Rayleigh baseline stopped with a ``Zero
79. Fixed: ``ExcessHazard`` fits data without events, with an excess hazard of 0;
80. Fixed: **A case-cohort fit without a best answer says so.** In some small sam
81. Fixed: ``BuckleyJames`` says ``converged=True`` only where its coefficients s
82. Fixed: **Turnbull's bounds were too narrow where units were withdrawn early**
83. Fixed: ``Turnbull.fit`` with ``turnbull_estimator="Kaplan-Meier"`` no longer 
84. Fixed: **ParametricCompetingRisks and its regression.**
85. Fixed: **Multi-state models fitted to inspections.** ``PanelMultiState`` is f
86. Fixed: **Two clocks and service ageing: units found failed that entered late.
87. Fixed: **Two clocks with a** ``k`` **of 0:** the standard errors of an ``Expo
88. Fixed: **Joint models: items still running that have a right truncation.** ``
89. Fixed: **Copulas on pairs seen through windows.**
90. Fixed: Growth models of counts from several systems: an interval in which not
91. Fixed: A ``ProportionalIntensityNHPP`` with a growth model as its baseline th
92. Fixed: **GammaProcess.**
93. Fixed: Bootstrap bounds on the survival of a degradation model, at a stress w
