# Multi-state models and competing risks

Working notes. The theorems and their proofs are in
`docs/proofs/multistate.rst`, and `theorem_to_code.md` sets them beside the code.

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

## Refusals

What a fit refused without a proof, and does not now:

- Competing risks with windows: a cause that alone has no best law. Beside the
  others it can have one. 10 units of "a" found failed in (1, 2], 10 in (5.9, 8]
  and one of "b" in (5, 6] were refused; the best answer has the log-likelihood
  -44.76, and laws of "b" that gather do worse (-59 at a shape of 100, -64 at
  200).
- The same where a cause's own windows held fewer ages than its law has
  parameters (ExpoWeibull).
- Moves between two times: where no made-up rows to start from could be fitted.

What is refused now, by a proof: Theorem 20 (`alone_check.py`: 235 of 235 such
data ran to an edge in a search); two states of which every gap ends in one; a
state that only first visits saw.

A first form of Theorem 20 was wrong. It let a law gather at an age after its
own windows had opened, and took the other causes' survival at the opening;
4 of 111 samples had an interior best answer.

## Further starts

A fit goes on from further starts only where its first search left a doubt: no
peak, or a rate or a probability at a limit. How often a further start ended
higher (`hidden_cost.py`, `second_search.py`, `parametric_starts.py`):

| Fits | First a clean stop | First with a doubt |
|---|---|---|
| Misclassified, 15 to 150 units | 1 of 63 (by 10) | 20 of 116 (by up to 23) |
| A shape for each move, forward | 0 of 48 | 5 of 13 |
| The same, reset clock | 2 of 119 (by 1.7 and 2.6) | 6 of 20 |

In 64 more on the reset clock no clean stop was beaten by the second search, and
one by a random start. `maximum_check()` searches from every start.

The proofs made at the fit take under 1% of it (`split_time.py`).

## Open

- Three causes or more with a shape each; a window of unknown cause, with
  covariates or shapes; a late entry with a window, with shapes.
- Panel models with recovery and death, or more states, unless the shares seen
  prove them; with covariates, unless every move is into a state never left.
- Misclassified states: no ceiling. The starts are what is done.
- Right truncation with shapes, covariates, several ways to the state, or
  moves at unknown times.

## Scripts

`hidden_cost.py`: what each further start finds and costs. `alone_check.py`:
Theorem 20 against a search. `cr_constant.py`,
`panel_constant.py`: the fits that are proven against a
separate search. `panel_peaks.py`, `plain_starts.py`: peaks of panel fits.
`hidden_starts.py`, `hidden_policies.py`, `hidden_read.py`, `hidden_check.py`:
starts with misclassified states. `parametric_starts.py`: starts of
`ParametricPanelMultiState`. Each takes a seed and the seconds to run.
