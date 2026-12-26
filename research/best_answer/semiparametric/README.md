# Free baselines: interval-censored Cox, Cox by the full likelihood, proportional odds

Working notes. The arguments are in the modules' docstrings:

- `regression/proportional_hazards/_concave_baseline.py`: when the whole
  likelihood is concave, and the proof at the fit
- `regression/proportional_odds/_proof.py`: the same for proportional odds
- `regression/_baseline_exists.py`: whether the data have a maximum
- `regression/_baseline_runoff.py` (there before): data that have none
- `regression/proportional_hazards/_profile_cover.py`: the highest peak where the
  likelihood is not concave, for one cause and one or two covariates

## Where it stands

| Model and data | Is there a best answer? | Is the fit it? |
|---|---|---|
| Hazards, one cause, any censoring, no truncation | decided by the data, both ways | proven at the fit |
| Hazards, one cause, late entry, failures at known atoms | decided, both ways | proven at the fit |
| Hazards, one cause, an entry inside a failure's interval | proven in most data, else not known | on request, 1 or 2 covariates; 3 or more open |
| Hazards, several causes, each failure in one atom or in atoms of its cause alone | proven in most data | proven at the fit |
| Hazards, several causes that share an interval's atoms | proven in most data | open |
| Hazards, right truncation | proven in some data | open |
| Odds, failures and running units | decided, both ways | proven at the fit |
| Odds, late entry | proven in most data | open |

"Decided, both ways" is for covariates that the rows compared can tell apart.
Where they leave a combination of the coefficients out of the likelihood, every
value of it is as good: there is a best answer, and no single one.

## Two peaks

- Hazards, one cause, late entry with intervals: `ph_example.py`, seven units.
  The search stops 0.90 below the maximum, which the cover finds and proves.
- Odds with late entry: `po_example.py`, five units, by hand. At a coefficient of
  -10 the baseline has two peaks; and the profile's highest value, at 0, is
  tended to again as the coefficient goes to infinity.
- Right truncation, and causes that share an interval: with the coefficients held,
  none found (`held_peaks.py`, seed 1: 635 and 614 sets of three to six rows).
  That proves nothing, and no argument is known.

## How often (cover_study.py: inspected units, half entered late)

| Units | Covariates | Sets, seed | Not concave | Proven | At a lower peak | Middle time | Times the fit |
|---|---|---|---|---|---|---|---|
| 8 | 1 | 250, 1 | 118 | 104 | 0 | 0.05 s | 10 |
| 25 | 1 | 200, 2 | 199 | 199 | 0 | 0.08 s | 9 |
| 150 | 1 | 40, 3 | 40 | 40 | 0 | 0.2 s | 10 |
| 30 | 2 | 10, 4 | 10 | 10 | 0 | 1.5 s | 80 |

The 14 of 8 units that are not proven have no bound on the coefficient from the
units compared.

## Open

- A cover for three covariates or more, for several causes and for right
  truncation: the last two are not known to be concave in the baseline.
- Whether the fit should look further than its first peak where the likelihood is
  not concave.
