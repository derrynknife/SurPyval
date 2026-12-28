# The 0.37 notes: old line -> new entry

Old lines are those of docs/changelog.rst at e61bdcf11, late ones those at 0dfcf0305; new entries are counted from the top of the section. OUT: left out, and why.

| Old line | Old entry | New |
|---|---|---|
| 9 | **Whether there is a best answer at all.** ``model.maximum_e | 6 |
| 13 | **The reason, on request.** ``model.maximum_check()`` says w | 6 |
| 16 | **Three new pages.** :doc:`Proof Record` lists what is prove | 7 |
| 19 | **More regressions are proven to be at the maximum of their  | 18 |
| 26 | **CoxPH on intervals, and ProportionalOdds.** ``IntervalCoxP | 2, 5, 54 |
| 30 | **The Cox partial likelihood has a page of proofs:** exactly | 21 |
| 34 | **Degradation.** ``GammaProcess``, ``WienerProcess`` and ``D | 27 |
| 40 | **Copulas.** ``Clayton``, ``Gumbel``, ``Frank`` and ``Joe``  | 28 |
| 44 | **Lives on more than one clock.** Most fits of an equivalent | 24 |
| 48 | **Repair models say whether their fit is the best there is.* | 25 |
| 53 | **Reliability growth models are proven the best at each fit. | 26 |
| 63 | ``JelinskiMoranda`` takes one failure, where it came before  | 29 |
| 64 | **A truncated fit can be proven to be the best one**, for a  | 14 |
| 68 | **from_moments: a distribution with a given mean and standar | 10 |
| 74 | **Regressions by moments and by product of spacings.** ``Wei | 11 |
| 81 | **Fits by moments and by spacings without a search.** ``how= | 12 |
| 87 | ``model.maximum`` of a fit by spacings that is proven to be  | 12 |
| 91 | **A fit by** ``how="MPS"``, ``"MSE"``, ``"MPP"`` **or** ``"M | 13 |
| 95 | **Counts can be proven to be fitted best** (``"verified"``): | 16 |
| 99 | **model.solution** is new, on every fitted model: the answer | 6 |
| 107 | **A** ``Logistic`` **or** ``LogLogistic`` **fitted to trunca | 14 |
| 113 | **Fits by product of spacings to data seen in one window.**  | 5, 47 |
| 125 | The lowest versions that SurPyval installs beside are ones t | 30 |
| 132 | On pandas before 3.1, a formula refuses a recode of a pandas | 31 |
| 137 | ``"verified"`` means that the most any other values can be b | 4 |
| 141 | "No finite maximum" says where a search ended, and does not  | 6 |
| 144 | **A distribution or fitter class of your own gets none of Su | 4, 35 |
| 151 | ``maximum_gap`` leaves room for the rounding of the slopes,  | 36 |
| 152 | **More data that are proven to have no best answer are refus | 3, 37 |
| 170 | **"no finite maximum" is no longer said where a best answer  | 2, 38 |
| 178 | A model whose parameters were changed by hand after the fit  | 36 |
| 180 | ``maximum_check()`` of a fit by ``how="MPS"``, ``"MSE"``, `` | 13 |
| 182 | **"local maximum" where the likelihood has no upper limit, b | 41 |
| 188 | **Proportional hazards with a covariate far from 0** make on | 5, 41, 55 |
| 192 | Copulas with margins fitted first (``how="IFM"``): rows that | 64 |
| 195 | With ``tie_method="exact"``, ``CoxPH`` says ``"verified"`` o | 21 |
| 197 | **Repair models take data with few different times between f | 61 |
| 202 | **Data proven to have no best repair fit are refused where t | 37, 62 |
| 205 | **A repair fit with no best answer is kept at an ordinary pe | 2, 62 |
| 212 | **More reliability growth data that are proven to have no be | 37 |
| 217 | A least-squares growth fit that is no closer to the MCF than | 63 |
| 220 | **A Weibull, Gumbel, GumbelLEV and Gompertz fit is solved di | 5, 42 |
| 231 | **A fit to truncated data finds every peak of its likelihood | 2, 5, 46 |
| 240 | **Regressions on truncated data look for every peak too.** A | 2, 52 |
| 249 | ``ExponentialPH`` and other regressions on truncated data co | 52 |
| 260 | A ``Clayton``, ``Gumbel``, ``Joe``, ``Frank``, ``Gaussian``  | 37 |
| 266 | **A Logistic or LogLogistic whose units all entered at one a | 37 |
| 275 | Units that all entered at one age, or were all seen through  | 37 |
| 279 | A Gompertz on truncated data that one failure age explains i | 37 |
| 285 | ``maximum_check()`` of a truncated ``WeibullPH``, ``WeibullA | 19 |
| 289 | **A WeibullPH or WeibullAFT fit without truncation, a penalt | 5, 51 |
| 297 | The standard errors of their coefficients and shape stay rig | 51 |
| 299 | **An offset: "verified" where the fit is shown to be the bes | 48 |
| 307 | **An offset: data that leave no peak are refused.** Where a  | 37, 48 |
| 311 | **Mixtures: "verified" where no other mixture is better.** F | 17 |
| 314 | **MixtureCure without covariates on the share.** Where the b | 56 |
| 319 | ``model.maximum_check()`` says of an offset or a mixture wha | 6 |
| 320 | A plain ``Weibull``, ``Gumbel``, ``GumbelLEV`` or ``Gompertz | 5, 42 |
| 324 | ``PromotionTime`` refuses data whose failures do not slow do | 37, 49 |
| 330 | ``PromotionTime`` fits without windows are no longer refused | 49 |
| 333 | **A** ``NegativeBinomial`` **or** ``BetaGeometric`` **of cou | 5, 37, 50 |
| 343 | **A text column recoded in a formula is read alike on every  | 1, 92 |
| 352 | **A regression on truncated data no longer calls its best fi | 93 |
| 357 | A proportional hazards fit with a link and limits of your ow | 95 |
| 359 | **Regressions with a Gompertz baseline could be wrong in 0.3 | 1, 74 |
| 366 | **Copulas on pairs seen in a late or narrow window.** Where  | 1, 118 |
| 373 | **Two clocks and service ageing: units found failed that ent | 1, 115 |
| 383 | **Two clocks with a ``k`` of 0: standard errors.** Those of  | 1, 116 |
| 389 | **Joint models: items still running that have a right trunca | 1, 117 |
| 395 | **The reason for refusing a regression is true of data seen  | 94 |
| 402 | Copula fits count a pair far out in the tails of its margins | 1, 118 |
| 405 | **Copula fits count a censored life inside its own truncatio | 1, 118 |
| 412 | **Bayesian fits with a unit that entered late at a steep haz | 1, 69 |
| 418 | **PyMC models with truncated data.** ``surpyval.pymc.log_lik | 5, 71 |
| 423 | ``surpyval.torch``: the loss of a ``Gamma`` or ``Generalized | 73 |
| 427 | **A fit with a** ``Logistic`` **or** ``LogLogistic`` **law a | 84 |
| 432 | The bounds on ``sf``, ``ff``, ``Hf`` and ``hf`` of a ``Gener | 85 |
| 439 | ``ParametricCompetingRisks.fit_bayes``: the likelihood of a  | 112 |
| 443 | **Pivotal bounds after a probability plot that shows the run | 1, 90 |
| 449 | **A regression whose scale runs off warns again.** Where uni | 93 |
| 455 | **A case-cohort fit without a best answer says so.** In some | 1, 106 |
| 463 | Where every unit failed, the warning that a regression has n | 94 |
| 466 | An accelerated failure time fit with covariates that change  | 94 |
| 471 | A ``Beta`` with a limited share (``lfp=True``) refused data  | 88 |
| 473 | **Data next to the edge of having no best fit are fitted.**  | 83 |
| 483 | ``ParametricPanelMultiState`` (forward clock): ``neg_ll``, a | 113 |
| 488 | **GammaProcess on very precise readings.** The search stoppe | 1, 122 |
| 492 | A ``GammaProcess`` with an increment of 0 over a time in whi | 122 |
| 495 | ``GammaProcess`` and ``WienerProcess`` with one stress can h | 122 |
| 497 | Some fits of ``CoxPH`` on intervals, ``IntervalCoxPH`` and ` | 54 |
| 501 | **Limits of your own on the coefficients of a proportional h | 95 |
| 507 | **A distribution of your own with the name of one of SurPyva | 96 |
| 513 | A proportional hazards fit with a link and limits of your ow | 95 |
| 517 | A service-ageing fit with ``theta`` held and ``p`` free coul | 116 |
| 519 | A repair fit that stopped at the lower of two peaks goes to  | 62 |
| 521 | **A repair fit that ran off says so.** With a Gamma or a Log | 37, 62 |
| 530 | Growth models of counts from several systems: an interval in | 120 |
| 533 | ``InflectionS``: a least-squares fit could miss the closest  | 63 |
| 536 | ``JelinskiMoranda``: data within rounding of having no best  | 120 |
| 538 | A truncated ``WeibullPH``, ``WeibullAFT`` or ``GumbelPH`` wh | 52 |
| 540 | ``maximum_exists`` is ``True`` for more regressions on units | 6 |
| 545 | Where failures are rare in one group alone, or in some mix o | 93 |
| 548 | Where only the search saw a truncated regression run off, th | 93 |
| 552 | Where one line explains every row of truncated data, a fit n | OUT: 0.36 does not show it (some 200 fits to small data sets on one line: none) |
| 555 | A Gompertz fit to data with a ``tr`` is also started from an | 46 |
| 558 | ``lfp=True`` warns that every share is equally likely where  | 88 |
| 559 | **Multi-state models fitted to inspections say when a law ha | 113 |
| 566 | ``ParametricPanelMultiState`` on the forward clock sees a la | 5, 113 |
| 571 | ``ParametricCompetingRisks`` with left- or interval-censored | 112 |
| 577 | **Parametric competing risks with failures found in a window | 112 |
| 581 | Competing risks: ``cif`` of ``ParametricCompetingRisks``, of | 112 |
| 586 | **Turnbull's bounds were too narrow where units were withdra | 1, 108 |
| 595 | **A shared frailty fit could stop at the lower of two peaks. | 2, 58 |
| 599 | A parametric frailty fit that ended at a variance of 0 could | 58 |
| 603 | **Where every group entered late** (``tl``, ``entry_selects= | 5, 59 |
| 610 | A frailty fit to very large groups that entered late could s | 58 |
| 613 | **A frailty fit is proven to be the best one** (``"verified" | 14, 22 |
| 618 | Where the failures of every group are together at the end of | 59 |
| 623 | A frailty fit at a ``"local maximum"`` says so in its printo | 58, 59 |
| 627 | **Recurrent events with a frailty are proven to be the best  | 22 |
| 633 | Recurrent events that are all at the very end of their own c | 60 |
| 638 | An inverse Gaussian frailty of recurrent events can come out | 60 |
| 645 | ``pooled_rate(..., kind="probability", method="MLE")`` refus | 37 |
| 648 | **A Gompertz is fitted alike in any unit of age.** A ``Frail | 75 |
| 654 | **The higher of two peaks of a right-truncated Gompertz** is | 75 |
| 657 | **Non-parametric fits say whether they are the most likely c | 23 |
| 667 | ``maximum_check()`` of a ``Turnbull`` fit with the Kaplan-Me | 23 |
| 672 | ``DestructiveDegradation`` with a Weibull or LogLogistic res | 37 |
| 678 | Causes fitted together to inspection intervals (``Parametric | 112 |
| 685 | **A check of the whole parameter space covers regressions on | 19 |
| 696 | **Whether an additive hazards fit is the best there is** can | 20 |
| 703 | **An additive hazards fit with late entry could stop at the  | 2, 57, 101 |
| 710 | ``AcceleratedLife`` with ``Linear`` or ``GeneralLinear`` in  | 2, 57 |
| 714 | ``ExcessHazard`` refuses all the data on which the covariate | 37, 102 |
| 720 | A regression on truncated data warns where its scale runs of | 93 |
| 723 | ``ProportionalIntensityNHPP`` with a growth model as its bas | 37, 121 |
| 729 | A ``Gompertz`` with late entry could report a wrong log-like | 68 |
| 732 | A ``ProportionalOdds`` fit, plain or with a ``penalizer`` of | 97 |
| 736 | A penalised ``ProportionalOdds`` fit whose coefficients run  | 97 |
| 740 | An additive hazards fit with a Rayleigh baseline stopped wit | 101 |
| 744 | **A unit still running at** ``x`` **with a finite right trun | 91 |
| 752 | A gauge fit of a gamma process (``GammaProcess.fit(gauge=... | 1, 122 |
| 756 | ``how="MPS"`` and ``"MSE"`` fit data that were refused for h | 89 |
| 759 | ``how="MPS"`` with a ``Weibull``, ``LogNormal`` or ``LogLogi | 89 |
| 763 | ``how="MPS"`` without an offset, and ``how="MSE"``, warn whe | 89 |
| 766 | ``how="MPP"`` with an offset looks over every offset: it tak | 89 |
| 768 | ``how="MPP"`` with ``on_d_is_0=True`` and failures at one ag | 89 |
| 771 | ``BuckleyJames`` says ``converged=True`` only where its coef | 107 |
| 776 | Proportional hazards, proportional odds and parametric frail | 98 |
| 781 | A ``LogNormalPO`` with a covariate far from 0, such as a yea | 98 |
| 783 | A regression whose baseline runs off no longer names, in its | 94 |
| 786 | Bootstrap bounds on the survival of a degradation model, at  | 124 |
| 789 | **Rows that say nothing about the life stay in the data and  | 2, 66 |
| 801 | **A unit still running at age 0 no longer spoils a fit**: it | 66 |
| 806 | A ``Poisson`` of counts that are all 0 is fitted with ``mu`` | 86 |
| 811 | A weighted ``NegativeBinomial`` is compared with a Poisson f | 87 |
| 816 | ``Turnbull.fit`` with ``turnbull_estimator="Kaplan-Meier"``  | 111 |
| 823 | **A** ``Normal``, ``LogNormal``, ``Logistic`` **or** ``LogLo | 46 |
| 829 | **A unit that entered late at a steep hazard no longer ruins | 1, 67 |
| 837 | **An Exponential or a Rayleigh in proportional hazards or ac | 52 |
| 845 | Where the likelihood of such a fit is proven to have one pea | 18 |
| 847 | **A regression on truncated data no longer says "No finite m | 53 |
| 857 | Where a fit leaves a lower peak in this way, the peak is kep | 52 |

The entries that came or changed since, at 0dfcf0305:

| Line | Entry | New |
|---|---|---|
| 19 | **Proofs that a machine has checked.** The proofs about the  | 8 |
| 70 | **A truncated fit can be proven to be the best one**, for a  | 14 |
| 107 | **model.solution** is new, on every fitted model: the answer | 6 |
| 123 | **Fits by product of spacings to data seen in one window.**  | 47 |
| 133 | **More fits are proven to be the best** (``"verified"``): a  | 15 |
| 141 | The proof that a ``"verified"`` ``ExponentialAH`` or ``AH(Ra | 20 |
| 148 | **Probability plots use Fleming-Harrington's plotting positi | 2, 32 |
| 158 | **The non-parametric** ``CompetingRisks`` **uses Kaplan-Meie | 2, 33 |
| 166 | A weighted fit (``w=``) with no more different units than pa | 34 |
| 245 | **Repair models take data with few different times between f | 61 |
| 254 | **A repair fit with no best answer is kept at an ordinary pe | 62 |
| 262 | **A bootstrap counts the refits that are not at the highest  | 62 |
| 353 | **So is a fit of** ``PO(LogLogistic)``, ``LogisticPO`` **and | 51 |
| 361 | A ``WeibullPH`` or ``WeibullAFT`` fit with a unit that faile | 51 |
| 386 | **The printout says how a fit that did not settle ended.** A | 40 |
| 392 | An additive hazards fit to right-truncated data whose scale  | 40 |
| 407 | **A** ``NegativeBinomial`` **or** ``BetaGeometric`` **of cou | 50 |
| 414 | **A censored** ``Normal`` **or** ``LogNormal`` **is worked o | 43 |
| 423 | **A truncated** ``Normal`` **or** ``LogNormal`` **is worked  | 43 |
| 432 | **A** ``LogNormal`` **with an offset is worked out without a | 43 |
| 441 | **A** ``Gamma`` **is worked out directly too**, where every  | 43 |
| 451 | **A** ``Logistic`` **or** ``LogLogistic`` **is worked out di | 43 |
| 459 | **The best of several peaks, without a search: fit(..., solv | 9 |
| 473 | **Likelihood-ratio bounds without a search.** For a ``Weibul | 5, 44 |
| 483 | **Likelihood-ratio bounds at many times on a large sample**  | 44 |
| 487 | **A Gompertz can have two peaks, and a fit that stopped on t | 1, 45 |
| 494 | A ``GeneralizedGamma`` with censored rows, and an ``ExpoWeib | 37, 39, 45 |
| 503 | **A good Beta4 fit is a** ``"local maximum"`` when a failure | 39 |
| 507 | Where a ``GeneralizedGamma``, ``GeneralizedF`` or ``ExpoWeib | 39 |
| 511 | An ``ExpoWeibull`` fit takes about 1.5 times as long and a ` | 5, 39 |
| 513 | The bootstrap and BCa bounds of the discrete-time models (`` | 65 |
| 518 | Likelihood-ratio bounds of the discrete-time models are quic | 65 |
| 521 | The cumulative incidence of parametric competing risks (``ci | 65 |
| 528 | **Installing SurPyval installs** ``surpyval`` **alone.** The | 125 |
| 531 | A likelihood-ratio bound on an incidence of ``DiscreteTimeCo | 81 |
| 535 | **Too few units for the weights are said to be too few.** Wi | 1, 34 |
| 542 | **Only the standard errors that rest on a single unit are lo | 34 |
| 548 | **A parametric model's mean now reflects its current paramet | 80 |
| 626 | **PyMC models with truncated data.** ``surpyval.pymc.log_lik | 71 |
| 633 | **PyMC models of a** ``GeneralizedGamma`` **are many times f | 72 |
| 639 | ``surpyval.pymc``: the likelihood of a ``Gamma`` or ``Genera | 73 |
| 642 | **PyMC 5: a Gamma with units still running or found failed.* | 1, 72 |
| 646 | ``surpyval.pymc``: a unit still running at age 0, which says | 72 |
| 648 | **PyMC models sampled with JAX** (``nuts_sampler="numpyro"`` | 1, 72 |
| 651 | ``surpyval.torch``: the loss of a ``Gamma`` or ``Generalized | 73 |
| 716 | **GammaProcess on very precise readings.** The search stoppe | 122 |
| 786 | **A Gompertz fit could say "no finite maximum" though a bett | 76 |
| 794 | An additive hazards fit could stop on its way where a rate c | 76 |
| 804 | **Panel fits on few units, with a way back, that ran off.**  | 114 |
| 808 | ``PanelMultiState`` and ``PanelMultiStateRegression`` on a f | 114 |
| 811 | **A wrong likelihood where a move and its way back are both  | 114 |
| 815 | **A wrong likelihood where a law rises next to time 0.** The | 113 |
| 818 | **A panel fit that is in doubt is searched from more starts* | 113 |
| 822 | ``ParametricPanelMultiState`` on the forward clock sees a la | 5, 113 |
| 829 | ``ParametricCompetingRisks`` with left- or interval-censored | 112 |
| 836 | ``ParametricCompetingRisksRegression`` with left- or interva | 112 |
| 876 | A frailty fit with late entry could stop with "The fit did n | 100 |
| 1033 | **A copula fit could stop at the lower of two answers** on s | 1, 119 |
| 1041 | **What a fit says of itself no longer depends on the size of | 79 |
| 1046 | ``how="MPP"`` with an offset looks over every offset: it tak | 89 |
| 1140 | **A proportional odds model with a covariate far from 0**, s | 99 |
| 1148 | ``ParametricCompetingRisksRegression`` with left-censored or | 112 |
| 1150 | ``Turnbull`` says in more cases that its curve is not the on | 109 |
| 1156 | A regression without a finite maximum names, in its warning, | 94 |
| 1162 | The bounds of an ``IntervalCoxPH`` fitted to few failures (` | 105 |
| 1165 | A fit by ``how="MSE"`` or ``how="MPS"`` with ``offset=True`` | 89 |
| 1170 | The likelihood-ratio bounds of a ``PromotionTime`` model, an | 81 |
| 1175 | A likelihood-ratio bound of a truncated fit with three or mo | 81 |
| 1178 | ``PromotionTime(Weibull)``: the likelihood-ratio interval on | 81 |
| 1182 | A Wald bound of an additive hazards model whose failure rate | 81 |
| 1184 | A model saved with ``to_dict(with_data=True)`` and read back | 80 |
| 1187 | ``Gamma`` and ``GammaAFT`` are right where a rate times an a | 78 |
| 1192 | A Bayesian fit that starts from a scale far from the posteri | 70 |
| 1196 | The lower likelihood-ratio bound on ``lfp_p``, of a fit with | 81 |
| 1199 | Bounds of a weighted ``AalenAdditive`` are wider at late age | 1, 104 |
| 1207 | **Survival curves with weights have wide enough bounds at la | 1, 104 |
| 1214 | **A weighted Kaplan-Meier is 0 where nobody is left.** At a  | 104 |
| 1219 | ``CompetingRisks.df`` **is the chance of failing at each age | 110 |
| 1224 | **Bounds of a weighted Cox model's curves are right, and do  | 1, 103 |
| 1234 | **A bootstrap that can draw one resample only gives no bound | 82 |
| 1242 | A ``GeneralizedRenewal`` or ``ARA`` fit of data in which an  | 61 |
| 1247 | ``DestructiveDegradation`` with a Weibull, LogLogistic, Gamm | 123 |
| 1253 | The fit of such a response could depend on the unit of the m | 1, 123 |
| 1257 | A Gamma or InverseGaussian response of a ``DestructiveDegrad | 1, 123 |
| 1260 | **A limited share** (``lfp=True``) **on units only found fai | 1, 5, 37, 77 |
| 1270 | A fit with a parameter between two limits that is best on on | 40 |

## New entries

1. Upgrading from 0.36: **Fit again** what you fitted with 0.36 or before, if it has
2. Upgrading from 0.36: **Estimates can change without your doing anything.** Fits to truncate
3. Upgrading from 0.36: **More data are refused.** Where the data are shown to have no best an
4. Upgrading from 0.36: **"verified" means that the most any other values can be better by was
5. Upgrading from 0.36: **Time.** Plain fits of most common distributions, and ``WeibullPH``, 
6. Added: **model.solution: what a fit found, and how sure that is.** Every fitt
7. Added: **Three new pages.** :doc:`Proof Record` lists what is proven, argued 
8. Added: **Proofs that a machine has checked.** The proofs about the best answe
9. Added: **The best of several peaks, without a search: fit(..., solve=True).**
10. Added: **from_moments: a distribution with a given mean and standard deviatio
11. Added: **Regressions by moments and by product of spacings.** ``WeibullAFT``,
12. Added: **Fits by moments and by spacings without a search.** ``how="MOM"`` fo
13. Added: **A fit by** ``how="MPS"``, ``"MSE"``, ``"MPP"`` **or** ``"MOM"`` **sa
14. Added: **A truncated fit can be shown to be the best one**: a ``Weibull``, ``
15. Added: **More fits to censored data are shown to be the best** (``"verified"`
16. Added: **Counts can be shown to be fitted best** (``"verified"``): ``Negative
17. Added: **Mixtures say** ``"verified"`` **where no other mixture is better**: 
18. Added: **More regressions say** ``"verified"`` where they said ``"not proven"
19. Added: **Regressions on truncated data can be checked over the whole paramete
20. Added: **Whether an additive hazards fit is the best there is** can be shown 
21. Added: **The Cox partial likelihood has a page of proofs:** exactly when it h
22. Added: **Frailty fits can be shown to be the best** (``"verified"``): a gamma
23. Added: **Non-parametric fits say whether they are the most likely curve**, by
24. Added: **Lives on more than one clock.** Most fits of an equivalent time scal
25. Added: **Repair models say whether their fit is the best there is.** ``Genera
26. Added: **Reliability growth models are shown to be the best at each fit**, wh
27. Added: **Degradation.** ``GammaProcess``, ``WienerProcess`` and ``Destructive
28. Added: **Copulas.** ``Clayton``, ``Gumbel``, ``Frank`` and ``Joe`` of three o
29. Added: ``JelinskiMoranda`` takes one failure, where it came before the end of
30. Changed: The lowest versions that SurPyval installs beside are ones that work: 
31. Changed: On pandas before 3.1, a formula refuses a recode of a pandas ``"string
32. Changed: **Probability plots use Fleming-Harrington's plotting positions by def
33. Changed: **The non-parametric** ``CompetingRisks`` **uses Kaplan-Meier's surviv
34. Changed: **Standard errors that rest on too few units are refused or** ``nan``.
35. Changed: **A distribution or fitter class of your own gets none of SurPyval's p
36. Changed: ``maximum_gap`` leaves room for the rounding of the slopes, and is a l
37. Changed: **Data that are shown to have no best answer are refused**, with a ``N
38. Changed: **"no finite maximum" is no longer said where a best answer is shown t
39. Changed: **ExpoWeibull, GeneralizedGamma, GeneralizedF and Beta4.** A fit that 
40. Changed: **The printout says how a fit that did not settle ended.** A regressio
41. Changed: **"local maximum" where the likelihood has no upper limit, but an ordi
42. Changed: **A** ``Weibull``, ``Gumbel``, ``GumbelLEV`` **or** ``Gompertz`` **fit
43. Changed: **More fits are solved, with** ``model.optimizer`` ``"solved"``. The e
44. Changed: **Likelihood-ratio bounds without a search.** For a ``Weibull``, ``Gum
45. Changed: **A Gompertz can have two peaks, and a fit that stopped on the lower o
46. Changed: **A plain fit to truncated data looks for every peak of its likelihood
47. Changed: **Fits by product of spacings to data seen in one window.** With ``tl`
48. Changed: **Fits with an offset.** Those of an ``InverseGaussian``, ``Exponentia
49. Changed: ``PromotionTime`` without windows is no longer refused for having few 
50. Changed: **A** ``NegativeBinomial`` **or** ``BetaGeometric`` **of counts in win
51. Changed: **WeibullPH and WeibullAFT without truncation, a penalty or fixed para
52. Changed: **Regressions on truncated data look for every peak too.** ``WeibullPH
53. Changed: **A regression on truncated data that only stopped on level ground is 
54. Changed: **CoxPH on intervals, and ProportionalOdds.** ``IntervalCoxPH``, ``Cox
55. Changed: **Proportional hazards with a covariate far from 0** make one more sea
56. Changed: **MixtureCure without covariates on the share.** Where the best share 
57. Changed: **Additive hazards, accelerated life and excess hazard fits go on to a
58. Changed: **A shared frailty fit takes the higher of two peaks**, so an estimate
59. Changed: **A frailty fit whose likelihood has no highest point** is kept at an 
60. Changed: **Recurrent events with a frailty, all at the very end of their cluste
61. Changed: **Repair models take data with few different times between failures.**
62. Changed: **A repair fit with no best answer is kept at an ordinary peak near th
63. Changed: A least-squares growth fit that is no closer to the MCF than the model
64. Changed: Copulas with margins fitted first (``how="IFM"``): rows that are near 
65. Changed: Bounds that take less time. Likelihood-ratio bounds of ``DiscreteTimeC
66. Changed: **Rows that say nothing about the life no longer move an answer.** Suc
67. Fixed: **A unit that entered late at a steep hazard no longer ruins a fit.** 
68. Fixed: A ``Gompertz`` with late entry could report a wrong log-likelihood at 
69. Fixed: **Bayesian fits with a unit that entered late at a steep hazard, or wa
70. Fixed: A Bayesian fit that starts from a scale far from the posterior's is no
71. Fixed: **PyMC models with truncated data.** ``surpyval.pymc.log_likelihood`` 
72. Fixed: **More of PyMC.**
73. Fixed: ``surpyval.torch`` and ``surpyval.pymc``: the likelihood of a ``Gamma`
74. Fixed: **Regressions with a Gompertz baseline could be wrong in 0.36 on data 
75. Fixed: **A Gompertz is fitted alike in any unit of age.** A ``Frailty(Gompert
76. Fixed: **A Gompertz fit could say "no finite maximum" though a better answer 
77. Fixed: **A limited share** (``lfp=True``) **on units only found failed or sti
78. Fixed: ``Gamma`` and ``GammaAFT`` are right where a rate times an age is too 
79. Fixed: **What a fit says of itself no longer depends on the size of the weigh
80. Fixed: **A parametric model's** ``mean()`` **is that of its current parameter
81. Fixed: **Bounds that stopped short or had no end.**
82. Fixed: **A bootstrap that can draw one resample only gives no bound.** On two
83. Fixed: **Data next to the edge of having no best fit are fitted.** Whether da
84. Fixed: **A** ``Logistic`` **or** ``LogLogistic`` **fit with an age at the ver
85. Fixed: The bounds on ``sf``, ``ff``, ``Hf`` and ``hf`` of a ``GeneralizedGamm
86. Fixed: A ``Poisson`` of counts that are all 0 is fitted with ``mu`` = 0, and 
87. Fixed: A weighted ``NegativeBinomial`` is compared with a Poisson fitted with
88. Fixed: With ``lfp=True`` a ``Beta`` refused data in which a unit failed in a 
89. Fixed: **Fits by other methods than likelihood.**
90. Fixed: **Pivotal bounds after a probability plot that shows the running units
91. Fixed: **A unit still running at** ``x`` **with a finite right truncation** `
92. Fixed: **A text column recoded in a formula is read alike on every pandas.** 
93. Fixed: **What a regression on truncated data says of itself is right more oft
94. Fixed: **The reasons that a regression gives are true of its data.** A refusa
95. Fixed: **Limits of your own on the coefficients of a proportional hazards fit
96. Fixed: **A distribution of your own with the name of one of SurPyval's** (a s
97. Fixed: A ``ProportionalOdds`` fit whose coefficients run away, plain or with 
98. Fixed: Proportional hazards, proportional odds and parametric frailty fits wh
99. Fixed: **A proportional odds model with a covariate far from 0**, so far that
100. Fixed: A frailty fit with late entry could stop with "The fit did not converg
101. Fixed: Additive hazards: a fit with a Rayleigh baseline stopped with a ``Zero
102. Fixed: ``ExcessHazard`` fits data without events, with an excess hazard of 0;
103. Fixed: **Bounds of a weighted Cox model's curves are right, and do not depend
104. Fixed: **Curves with weights have wide enough bounds at late ages.** With ``w
105. Fixed: The bounds of an ``IntervalCoxPH`` fitted to few failures (``cb``, by 
106. Fixed: **A case-cohort fit without a best answer says so.** In some small sam
107. Fixed: ``BuckleyJames`` says ``converged=True`` only where its coefficients s
108. Fixed: **Turnbull's bounds were too narrow where units were withdrawn early**
109. Fixed: ``Turnbull`` says in more cases that its curve is not the only best on
110. Fixed: ``CompetingRisks.df`` **is the chance of failing at each age.** It mul
111. Fixed: ``Turnbull.fit`` with ``turnbull_estimator="Kaplan-Meier"`` no longer 
112. Fixed: **ParametricCompetingRisks and its regression.**
113. Fixed: **Multi-state models fitted to inspections.** ``PanelMultiState`` is f
114. Fixed: **Panel fits on few units, with a way back, that ran off.** ``Parametr
115. Fixed: **Two clocks and service ageing: units found failed that entered late.
116. Fixed: **Two clocks with a** ``k`` **of 0:** the standard errors of an ``Expo
117. Fixed: **Joint models: items still running that have a right truncation.** ``
118. Fixed: **Copulas on pairs seen through windows.**
119. Fixed: **A copula fit could stop at the lower of two answers** on small sampl
120. Fixed: Growth models of counts from several systems: an interval in which not
121. Fixed: A ``ProportionalIntensityNHPP`` with a growth model as its baseline th
122. Fixed: **GammaProcess.**
123. Fixed: **DestructiveDegradation.** With a Weibull, LogLogistic, Gamma or Inve
124. Fixed: Bootstrap bounds on the survival of a degradation model, at a stress w
125. Fixed: **Installing SurPyval installs** ``surpyval`` **alone.** The wheel als
