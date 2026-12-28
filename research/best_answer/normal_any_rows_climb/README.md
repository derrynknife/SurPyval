# A climb for a Normal on any rows in any windows: tried, not merged

**What was tried.** `fitters/direct_any.py`: minus the log-likelihood of a
Normal or a LogNormal on any rows in any windows is a sum of convex terms (the
windows) less another (what is known of the units), in `mu / sigma^2` and
`1 / sigma^2`. The steps are Newton's where the whole curves up, and elsewhere
use the second slopes of the windows alone, which are above its own. `mle`
started its search from the peak that they end at. Where that fit was not
proven to be the best, the search from the usual start was made as well and
the higher kept, as such data can have several peaks.

**What came out.** In 3,850 random fits (`beside_the_search.py`) no label and
no warning changed, and none was lower. The value, the slopes and the second
slopes agreed with the family's own likelihood for all kinds of rows.

**Why it is not merged.** It saves next to nothing (`times.py`, one thread,
milliseconds, with the climb / without):

| rows, windows | 200 units | 20,000 units |
|---|---|---|
| failures, running units; windows that end | 182-184 / 192-194 | 2,570-2,790 / 2,471-2,727 |
| failures, units found failed; late entry | 133-149 / 145-153 | 2,293-2,614 / 2,311-2,433 |
| failures, ranges; both ends (not proven) | 103-110 / 71-88 | 376-450 / 267-303 |

Where the fit is proven, the ceiling over every other law takes about 95% of
the time, not the search. Where it is not proven, both searches run.

**Where the next one would begin.** With the ceiling
(`fitters/_normal_ceiling.py`), not the search. Failures and running units
with late entries alone have one peak at most and need no ceiling: those are
solved directly (`direct_normal.best_late`).
