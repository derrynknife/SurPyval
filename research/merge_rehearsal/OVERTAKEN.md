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

The table above is of the first run. The second run (branch
`claude/proof-rehearsal-2`) starts from dev again, in the order of the merges.
