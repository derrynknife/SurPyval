# Expectations that another branch has overtaken

Each passes on its own branch and fails once both are merged. The new
answer rests on the proof of the branch named under *Why*; the text of the test or
of the record is older than it.
The branch that is merged **second** makes the change. All of them are made, and
pass, on this branch: copy them from there.

| At the merge of | Test or row | New value | Why |
| --- | --- | --- | --- |
| counts after gamma-beta | `tests/utils/test_maximum_check.py::test_a_proof_and_a_quick_answer_are_both_saved` | the example is a Hypoexponential of **3** stages | It needs a fit with a best answer that is not proven. gamma-beta proves the Gamma that was there, and put in one of 2 stages; counts proves that |
| counts after gamma-beta | `proof_record.toml`, row "Discretize of a Gamma, Gompertz or InverseGaussian" | `proven = "some"`, with `on` and the three `*_proof.py` in `where` | A `Discretize` hands its counts to the family as ranges, and gamma-beta has the ceilings for ranges |
| additive-distributional after the record | `tests/utils/test_maximum_check.py::test_a_label_alone_does_not_say_that_there_is_none` | a `WeibullAH` with ranges, with the label put on by hand; the old example is now `False` | The old example has no best answer by Theorem A11 of additive-distributional, not by its label |
| larger-families after other-measures | `proof_record.toml`, row "The other fits with `how="MPS"`" | the example `ExpoWeibull` becomes `GeneralizedF` | A product of spacings is the likelihood of ranges, and larger-families shows from the ranges that an ExpoWeibull has a best answer. (That it has could be a row of its own) |
| offsets-mixtures after the record | `tests/univariate/parametric/test_existence.py::test_an_offset_with_no_ceiling_says_so_whatever_the_search_found` (seeds 1 to 4) | refused with `NoFiniteMaximumError`, or a fit with `maximum_exists` `False` | Offsets refuses such data where the search ends at no peak |
| offsets-mixtures after the record | `tests/univariate/parametric/test_existence.py::test_a_mixture_that_can_shrink_says_so` | `True` for the mixture of Exponentials | Offsets proves that it has a best answer |
| counts after gamma-beta | `tests/univariate/parametric/test_existence.py::test_a_model_saved_with_its_data_can_still_be_asked` | a Hypoexponential of **3** stages | as in the first row |
| counts after gamma-beta | `docs/Parametric SurPyval Modelling.rst`, a hidden cell | the Hypoexponential of two stages is `"verified"` | counts proves it |
| the flat run-off (#2363) after semiparametric | `tests/univariate/regression/test_penalised_run_off.py::test_covariates_that_are_nearly_the_same_have_a_peak` | the plain fit `"verified"`; the one with `penalizer=0.0` stays `"not proven"` | semiparametric proves the plain fit |

Not in the list: failures of one branch by itself, which its author has.

## What must stay in its place

- counts-2 with the record, `univariate/parametric/_maximum_exists.py`, `covered`:
  the record's `if not is_own(dist): return None` must stand **above** counts-2's
  branch for the NegativeBinomial and the BetaGeometric in windows. Below it, a
  user's own class called `BetaGeometric_` is refused by a theorem that is not
  about it.
- the record after refusals-next-to-the-edge (#2353), `univariate/parametric/
  _edge_laws.py`, `one_step`: both bring the same proof. #2353's copy stays
  (`Fraction(1)` in `chances`, and the units summed once in `holding`).

- the user's own laws (#2360) with every branch that has a table of families.
  From #2360 on, an unchanged class of the user's counts as ours whatever it is
  called (`is_own`), so a table must be asked by `own_law.known_class(dist)`, not
  by `type(dist).__name__`, and a name by `name_of_the_family`, not by the label.
  Else a Normal called "Gompertz" is given a theorem on the Gompertz.
  `known.py` makes the change, `names.py` shows what is left.
- `own_law.is_a_law` must not import `surpyval.recurrent`: regressions asks
  `is_own` while the package is imported, and `import surpyval.bayes` then fails.
- multistate after frailty, `utils/maximum_check.py`: both assign `_MULTI_STATE`.
  One tuple with the entries of both; the second assignment drops the first.
- semiparametric with the flat run-off, `proportional_odds.py`, `_check_maximum`:
  the proof (`shortfall`) is asked first; without one both looks are made
  (`curved`, and `exists` for a coefficient that seems to run away).
- multistate after the others: `_mean_ages` and `_POINT_MASS_FAMILIES` have lost
  their underscore.
- regressions with the record, `regression/_no_maximum.py`: `_known_name` and
  `name_of_ours` are one function; `refuse_one_age` keeps the record's
  `ours_behind`, which tells a user's own law what ours is refused for.
- other-measures with gamma-beta, `_fit_inputs.py`,
  `_check_identifiable`: the condition of other-measures, the words of `_too_few`.

The tables are of all runs; `claude/proof-rehearsal-3` is the last one.
