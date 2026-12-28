# Six fits that said "No finite maximum" above every limit known

Found by `survey` of random small samples in windows, on e8094dcc2 (#2400). Failures at known ages unless said; `tr` is the end of the window, `inf` none; `n` counts.
"Limit" is the best that the likelihood tends to (Theorem 18 for the Weibull, 19 for the LogLogistic, of `docs/proofs/truncated_regressions.rst`), as climbs find it.

| | model | x | tr | Z | n | the fit said | limit | best answer | proven |
|---|---|---|---|---|---|---|---|---|---|
| 1 | PO(LogLogistic) | 5, 2.7, 8.1, 2.6 | 6, inf, 9, 3 | (1,0), (0,0), (0,1), (0,1) | 1, 1, 1, 1 | -1.2492446 | -1.2492448 | -0.4212540 | yes |
| 2 | PO(LogLogistic) | 5.2, 6.7, 2.9, 3.6 | 6, 10, 3, 5 | (1,0), (1,0), (0,0), (0,1) | 1, 1, 1, 1 | -0.1138495 | -0.1138504 | -0.1120771 | yes |
| 3 | PO(LogLogistic) | 2.9, 6.7, 2.7, 6.1 | 3, 10, 3, 7 | 0, 0, 1, 0 | 1, 1, 3, 1 | 0.4881863 | 0.4881687 | 4.8394044 | yes |
| 4 | WeibullPH | 9.6, 3.9, 4.8, 8.8, 4.3 | 10, 4, 5, 9, 9 | 2, 0, 0, 3, 1 | 1, 3, 1, 1, 1 | -4.3311584 | -4.3315811 | -2.4513781 | yes |
| 5 | PO(LogLogistic) | 2.9, 5.4, 7.8, 10.2 | inf, 6, 8, 11 | 0, 1, 1, 1 | 1, 1, 1, 1 | -0.6528289 | -0.6528292 | -0.1013099 | yes |
| 6 | WeibullPH | found failed by 1.2, 5, 2.7; failed at 3.6 | 3, 6, 3, 4 | 0, 3, 1, 1 | 1, 3, 3, 1 | 0.0 | -2.9741468 | none found | no |

Row 6 came late at 0.1, 4.3, 1.4 and 0.

*Proven* (1 to 5): the cells of `_covering.maximum_of` on claude/ceiling-for-regressions eca0d5252, asked of a fit from the better answer, prove that there is a best answer and that this is it, to 5e-7 in log-likelihood
or better, in 0.1 to 4 s. (To be a hair above a limit that a climb found proves nothing by itself: the climb gives a number that the limit is not below.)

*What had happened* (1 to 5): the search passed through parameters at which one group's failures are rare. The likelihood is all but level there, whichever way it goes on. It stopped, and what still rose was taken for a run-off.
One more search, from the same shape with that group's failures back in their windows (`_rare_groups.back_among_the_data`), comes to the best answer in all five.
A fit that is level with a limit, or at a peak below one, can have a better answer in the same way. A second start, just short of the best limit where only some failures are rare (`ways_back`), found two of that kind:
PO(LogLogistic) x = 6.8, 9, 9.8, 7.4, 1.7, 7.3, 8.5, 1; tr = 7, 10, 10, 8, 2, 8, 9, 2; n = 2, 3, 1, 2, 2, 1, 3, 2; Z = -1.1, 2.4, -0.5, -1.1, -0.8, -0.6, -0.3, -2.3, from -12.636 to -2.472; and AFT(LogLogistic) x = 1.7, 7.5, 5, 4.7,
4.7, 4.1; tr = inf, 9, 5, 7, 7, inf; Z = 0, 1, 2, 3, 3, 0; n = 1, 1, 3, 3, 1, 3, from -16.457 to -15.568. Both answers are proven the best by the same cells.

*Row 6* is not above its limit. At the fit's own parameters (alpha 1.147e23, beta 0.8608, coefficient 26.95) the log-likelihood is -2.9767 in 60 digits; the package's 0.0 is rounding. 60 climbs come to -2.97414681279, the limit, and none above.
So "no best answer" is likely there and not proven, and the message says "whether other parameters are better is not known". The value 0.0 is a fault of its own.
