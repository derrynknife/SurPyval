# truncated.rst: likelihood-ratio bounds with no end

Read: READY at e6a125077

The corollary to Theorem 1, and the part of that theorem that it rests on. The rest of the page is not in this file.

Data, in every row: units failed at a known age, still running, found failed or failed between two ages, in any number, with weights above 0, each in a window of its own that can be without a start, without an end, or both. The seven families are four laws (`Law`)
of the age (`Normal`, `Logistic`, `Gumbel`, `GumbelLEV`) or of its log (`LogNormal`, `LogLogistic`, `Weibull`).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1, "the four are reached", `X_+(H)` | For every rate `H` there are members, with the location going down without end, whose log-likelihood tends to that of the falling law. | all four kinds, any windows, the falling law not ruled out | `open_falling_reached` | `TruncatedOpenBounds.lean` | A part of Theorem 1: that nothing ends higher, and that `T` and `A` are reached |
| Theorem 1, the same for `X_-(H)` | The mirror image, with the location going up. | the rising law not ruled out | `open_rising_reached` | `TruncatedOpenBounds.lean` | As above |
| Corollary, the law that falls | If twice the distance from the least upper bound of the log-likelihood to that of `X_+` is below the critical value, the allowed locations and the times by which any given share has failed have no lower end, the chance to outlive any given age comes as near to 0 as one likes, and the spreads of the normal law and the smallest value's have no upper end. | the falling law not ruled out | `open_bounds_falling`; for `alpha`, `beta` and the times of a law of the log `open_bounds_falling_log` | `TruncatedOpenBounds.lean` | |
| Corollary, the law that rises | The mirror image, with the normal law and the largest value's for the spreads. | the rising law not ruled out | `open_bounds_rising`; for `alpha` and the times of a law of the log `open_bounds_rising_log` | `TruncatedOpenBounds.lean` | |

*The definitions.* `lik` is the log-likelihood of the page in the location `m` and the spread `s`; for a law of the log, `m` is `log alpha` and `s` is `1 / beta`, the rows hold the logs of the ages, and the logs of the ages of the known failures, which hang on no parameter, are left
out, as on the page. `fallLik` and `riseLik` are `X_+(H)` and `X_-(H)` with their integrals. `Allowed` is the likelihood-ratio region: twice the distance from `L` is at most `c`. In the corollary `L` can be any number; the page's is the least upper bound of the log-likelihood.

*Shorter than the page.* Some multiple of the chance to outlive `y`, and the same multiple of the density, tends to that of the exponential law (`Way`), so that no integral has to be taken to a limit.

*Not a theorem here.* That the bound which the program gives ends at the first value outside of the region, and that it is given as open where its search met none: these sentences of the page are about the program. The mean of a law on the whole line is one of its times `m + s z`, with
`z` the mean of the law itself.

*Tried against the package.* `lik`, worked out with 60 digits, less the logs of the ages, beside the log-likelihood of the seven families: 210 random samples of 12 rows of the four kinds, with weights and windows with and without ends, at random parameters. The largest difference is
`4e-14` of the likelihood.

*Found wrong on the page.* Nothing.
