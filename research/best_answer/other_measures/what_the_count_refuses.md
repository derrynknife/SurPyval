# What the count of distinct failures refuses

`what_the_count_refuses.py`: every sample of up to three units at the ages 1, 2
and 4, but those all right or all left censored: 295. Weibull, before the change.

| | has a best answer | has none | undecided |
|---|---|---|---|
| MPS, refused | **3** | 157 | 0 |
| MPS, fitted | 45 | 90 | 0 |
| MSE, refused | **6** | 16 (more since a rule was added) | 138 (fewer) |
| MSE, fitted | 107 | 23 | 5 |

The three: two failures tied at one age and a unit still running at a later
one. The six are such as ages 1, 1, 2 with c = 0, -1, 1.

The counts were made before `squares_proof.best_exists` knew that a sample
whose plotted points are all at 0 but the last has none; the script now gives
more "none" and fewer "undecided" in the MSE rows.

Since the change the nine in bold are fitted. The 90 and the 23 are fitted with
a warning, as before.
