# A second look at the measures other than the likelihood

Each script uses fixed seeds, given on the command line where it takes one,
and runs in about a minute.

| Script | What it shows |
|---|---|
| `false_none_search.py SEED` | an offset by spacings said to have no best answer where a member is above the limit law (31, 32, 33, 34) |
| `false_none_exact.py` | two of those in 40 digits |
| `kink_at_piece_start.py` | the slope at `t = 0` of a piece's ceiling is that of the wrong side |
| `ceilings_against_members.py SEED` | no ceiling was below a member (1, 2) |
| `least_squares_two_ages.py LABEL` | two different ages, tied: fits above a sum of squares of 0 |
| `least_squares_two_faults.py` | one of those, and points at 0 but the last |
| `least_squares_search.py SEED` | the ceiling against a separate search (1 to 4) |
| `plot_search.py SEED` | the straightest plot against 6000 offsets (7) |
| `spacings_exact.py SEED` | spacings without an offset against a search, in 60 digits (1 to 4) |
| `one_failure.py` | one failure: a line of best members, said to be none |
| `regressions_moved.py`, `regressions_search.py` | the regressions, moved off their best and against a search |
| `quick_offset_test.py SEED` | `beats_the_limit` never said yes where the measure falls from the limit law (1, 2) |
| `newly_taken_data.py SEED` | data the count of failure ages refused and that are now fitted, against a search (1, 2) |

`slope_at_the_very_best.py SEED`: the bound on the slope at the best limit law,
by itself, against that slope in 40 digits.

`least_squares_first_running.py`: units withdrawn first, the condition on the
ages against `best_exists`, and a member no worse than the step.
