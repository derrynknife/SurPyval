# Non-parametric maximum likelihood fits

Working notes. The arguments themselves are in the docstrings of
`surpyval/univariate/nonparametric/_npmle_proof.py`,
`surpyval/recurrent/_panel_proof.py` and
`surpyval/univariate/competing_risks/nonparametric/_ic_npmle.py`.

| Fit | A best answer exists | Is the fit it | Only one? |
|---|---|---|---|
| Kaplan-Meier, Aalen-Johansen (`CompetingRisks`) | unless the curve reaches 0 before a later entry | exact formula | but for the mass after the last failure, or where nobody is at risk |
| `MultiState` | always | exact formula | where units are at risk |
| Nelson-Aalen, Fleming-Harrington | - | not a maximum of the chance of the data | - |
| Turnbull (Kaplan-Meier option), not truncated | always | proven | masses of the innermost intervals: yes. Inside one: never |
| the same, truncated on one side, any censoring | decided by the data | proven | one height; the masses unless a gap frees them |
| the same, exact rows, any windows | decided by the data (Vardi) | proven | as above |
| the same, censored rows, windows closed on both sides | partly decided | open: two peaks can happen | open |
| Interval-censored `CompetingRisks` | always | proven | not where a cause was not recorded |
| `PanelCountMCF`, both `how` | always | proven | yes, at the times the likelihood reads |
| `PanelCountRegression`, both `how` | none where the coefficients run off (refused) | proven, up to rounding | the coefficients to within about 0.0005 standard errors for each covariate |
| `BivariateTurnbull` | always | its claim holds | reported by the model |

## The ideas

- One-sided truncation: concave in the steps of the cumulative hazard, whatever
  the censoring. The ceiling is the value of the dual, with the multipliers of
  the fit scaled down until they are allowed.
- Exact rows in any windows: concave in the logs of the masses. The ceiling is
  a sum of squares of what is missing, carried from piece to piece.
- Panel counts: concave in the coefficients and the log of the mean together,
  though not in the steps and the coefficients.

## Two peaks

19 units, four periods: 6 failed in (3, 4] and 7 in (2, 4], seen only if in
(1, 4]; 4 failed in (1, 3]; 2 in (0, 2], seen only if in (0, 3]. The search ends
at (1/4, 0, 1/4, 1/2), log-likelihood -9.364. (0, 2/9, 1/36, 3/4) has -9.266.

## Errors found on the way

- The first proof left out what the masses had on pieces inside no support,
  which only lower the likelihood. A random test found it.
- "What is left has a maximum, so the whole has" is false: a row whose support
  is its window still needs a chance above 0. Found by a sample that would not
  settle. The ceilings were right all along.

## Scripts (seeds in them, or given)

- `windows.py SEED`: random windows and supports, the proof against a search.
- `undetermined.py`: what the simpler samples settle, and whether it is so.
- `two_peaks.py K SEED`: the search for the example above (4 pieces, seed 12).
- `two_lifetimes.py SEED`: `BivariateTurnbull` against a search over every cell
  of the plane, and its certificate in exact fractions.
- `cost_turnbull.py`, `cost_panel.py`: times (`samples.py` makes the data).

## Still open

- Censored rows with more than a few different windows closed on both sides: a
  ceiling, and existence, which can depend on the counts.
- Panel regressions with so many events (from some 10^6) that rounding hides
  the slopes. Nothing checks the arguments but the writer and the tests yet.

`many_events.py`: from how many events on a panel regression is "not proven".
40 fits each (20 units and 1 covariate, 200 and 3, both likelihoods): proven
40 at 10^4 events, 39 at 10^5, 7 at 10^6 and none at 10^7. With the sums of
`Runs` it was 40, 16, 0 and 0: they were allowed some 450 units of rounding for
each event, and the error of the slopes is the square root of that.

`one_answer.py`: Theorem 26 (is there one best answer with late entry?) against
linear programs over all best answers. Seeds 0, 1 and 2, 1,000 samples each: 292
without a best answer, 2 not settled, the other 2,706 agree (263 have many best
answers, 22 of them without a gap).

`few_windows.py`: the slower ceiling (`_window_ceiling.py`, Theorems 29 to 31) on
small random samples with 2 to 6 pieces, against the EM from other starts. Seeds
1 and 2 (60 seconds each), 3, 11 to 15, 21 and 22 (45 each): no masses above a
ceiling; of 160 samples known to have a best answer 158 get one within the limit
of work (the median is some 25 boxes, the most 3,321). It stops at times: more
seconds, more samples.
