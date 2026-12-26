# Multi-state models and competing risks

Working notes; the arguments are in the docstrings of the modules named here.

| Model and data | Is there a maximum? | Is the fit it? | Module |
|---|---|---|---|
| Competing risks with windows, every cause Exponential (or every one Rayleigh), windows of unknown cause too | exactly known | at every fit | `utils/constant_rates_proof.py`, `competing_risks/_constant_rates.py` |
| The same with covariates (PH, AFT), every window's cause known | exactly known (linear program; none said only in exact arithmetic) | at every fit | the same |
| Two causes with windows and a shape each (seven laws, mixed; PH, AFT, PO) | with the proof | on request, 1 to 30 s | `competing_risks/_shape_ratio_proof.py` |
| Visits, moves only into states never left | exactly known | at every fit | `multistate/_constant_rates.py` |
| Visits, two states with a way back, equal gaps | exactly known | at every fit | the same |
| Visits, two states with a way back, any gaps | known in 88% of tiny random samples | on request, 20 ms | `multistate/_two_way_proof.py` |
| Visits, healthy, ill, dead without recovery (or no way past ill) | with the proof | on request, 0.02 to 0.4 s | `multistate/_illness_proof.py` |
| Any chain at equal gaps that can give the shares seen | with the proof | at every fit | `multistate/_constant_rates.py` |
| Spells with moves between two times, Exponential, up to three states tied | yes if every state was lived in for a time | at every fit, 4 ms | `multistate/_unknown_times_proof.py` |
| Spells of units seen only because they reached a state by a cut-off, exact times, Exponential, one way there | with the proof (the best value can be at a rate of 0) | at every fit | `multistate/_truncated_times_proof.py` |

## Several peaks

- Two states, seen once each after gaps of 0.051, 0.69, 0.012, 0.984, 0.427
  (two units) and 0.399: peaks at total rates 0.23 and 42.
- Spells with unknown times: `test_unknown_times_proof.py`.
- Misclassified states: every peak twice, with the names of two states
  exchanged, where the family allows it (`_mirrored.py`); and others besides.

## Open

- Three causes or more with a shape each; a window of unknown cause, with
  covariates or shapes; a late entry with a window, with shapes.
- Panel models with recovery and death, or more states, unless the shares seen
  prove them; with covariates, unless every move is into a state never left.
- Misclassified states: no ceiling. The starts are what is done.
- Right truncation with shapes, covariates, several ways to the state, or
  moves at unknown times.

## Scripts

`cr_constant.py`, `panel_constant.py`: the fits that are proven against a
separate search. `panel_peaks.py`, `plain_starts.py`: peaks of panel fits.
`hidden_starts.py`, `hidden_policies.py`, `hidden_read.py`, `hidden_check.py`:
starts with misclassified states. `parametric_starts.py`: starts of
`ParametricPanelMultiState`. Each takes a seed and the seconds to run.
