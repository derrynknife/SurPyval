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
| larger-families and other-measures (whichever is second) | `proof_record.toml`, row "The other fits with `how="MPS"`" | the example `ExpoWeibull` becomes `GeneralizedF` | A product of spacings is the likelihood of ranges, and larger-families shows from the ranges that an ExpoWeibull has a best answer. (That it has could be a row of its own) |
| offsets-mixtures after the record | `tests/univariate/parametric/test_existence.py::test_an_offset_with_no_ceiling_says_so_whatever_the_search_found` (seeds 1 to 4) | refused with `NoFiniteMaximumError`, or a fit with `maximum_exists` `False` | Offsets refuses such data where the search ends at no peak |
| offsets-mixtures after the record | `tests/univariate/parametric/test_existence.py::test_a_mixture_that_can_shrink_says_so` | `True` for the mixture of Exponentials | Offsets proves that it has a best answer |
| counts after gamma-beta | `tests/univariate/parametric/test_existence.py::test_a_model_saved_with_its_data_can_still_be_asked` | a Hypoexponential of **3** stages | as in the first row |
| counts after gamma-beta | `docs/Parametric SurPyval Modelling.rst`, a hidden cell | the Hypoexponential of two stages is `"verified"` | counts proves it |
| the flat run-off (#2363) after semiparametric | `tests/univariate/regression/test_penalised_run_off.py::test_covariates_that_are_nearly_the_same_have_a_peak` | the plain fit `"verified"`; the one with `penalizer=0.0` stays `"not proven"` | semiparametric proves the plain fit |
| #2360 after counts-2 | `tests/univariate/parametric/test_counts_maximum_verdicts.py::test_a_class_of_the_users_own_is_read_as_no_family` (19 laws) | a law of the user's gets a function of its own (`Hf`): an unchanged class counts as ours | #2360 |
| #2360 after counts-2 | `tests/univariate/parametric/test_counts_maximum_beta_geometric_windows.py::test_a_class_of_the_users_own_is_not_the_packages` | a law of the user's gets a function of its own (`Hf`): an unchanged class counts as ours | #2360 |
| #2360 after other-measures | `tests/univariate/parametric/test_other_measures.py::test_a_law_of_the_users_own_has_no_proof_by_its_name` (9 cases) | a law of the user's gets a function of its own (`Hf`): an unchanged class counts as ours | #2360 |
| #2360 after truncated | `tests/univariate/parametric/test_windowed_check.py`: `test_a_law_of_the_users_own_is_not_held_to_the_limits_of_a_gompertz`, and `..._that_stops_at_the_spike_is_told` | a law of the user's gets a function of its own (`Hf`): an unchanged class counts as ours; the second also has the words of the record's warning ("limit where SurPyval's Normal") | #2360, and the record |
| #2360 after truncated-regressions | `tests/univariate/regression/test_covering.py::test_nothing_is_said_of_another_likelihood` | a law of the user's gets a function of its own (`Hf`): an unchanged class counts as ours | #2360 |
| #2360 after joint-existence | `tests/degradation/test_destructive_maximum.py::test_a_response_of_the_users_own_is_not_judged` | a law of the user's gets a function of its own (`Hf`): an unchanged class counts as ours | #2360 |
| #2360 after multistate | `tests/univariate/competing_risks/test_shape_ratio_proof.py::test_the_name_alone_of_a_law_proves_nothing` | a law of the user's gets a function of its own (`Hf`): an unchanged class counts as ours | #2360 |
| #2360 after growth, repair | `tests/recurrent/`: `test_growth_checks.py::test_what_is_fitted_is_the_likelihood_of_the_theorems`, `test_growth_proof.py::test_what_is_not_judged`, `test_change_point_region.py::test_a_base_model_of_the_users_own_says_what_it_is`, `test_repair_proof.py::test_nothing_is_claimed_for_a_law_of_the_users_own` | a process of the user's gets a `cif` of its own: an unchanged class counts as ours | #2360 |
| truncated and gompertz-hazard-since-entry (whichever is second) | `tests/univariate/parametric/test_gompertz_since_entry.py::test_the_example_of_the_issue` | the likelihood is checked at the issue's parameters; the fit is refused | ever steeper laws about 4.9, the one exact failure, explain every row: proofs/truncated |
| truncated and gamma-beta (whichever is second) | `tests/univariate/parametric/test_gompertz_proof.py::test_an_ordinary_peak_is_kept_where_no_best_member_is_known` | `maximum_exists` is `False`, `"local maximum"`, one warning, the same parameters; renamed | Theorem 16 of proofs/truncated: these data have no best Gompertz |
| every-peak-on-one-curve and truncated (whichever is second) | `tests/univariate/parametric/test_every_peak.py::test_a_likelihood_next_to_1_is_no_peak` | refused with `NoFiniteMaximumError` | any age after 114.67 and up to 130.61 explains every row: proofs/truncated |
| the same | `tests/univariate/parametric/test_curve_ceiling.py::test_a_fit_on_its_way_to_a_limit_is_not_called_proven` | the check is `"none"` | truncated proves that these data have no best answer |
| the same | `tests/utils/test_maximum_check.py::test_a_proven_fit_names_its_theorem`, the truncated Weibull | that there is a best one is proven too, by Theorem 7 of proofs/truncated: no "argued" | truncated |
| every-peak-on-one-curve and #2374 (whichever is second) | `test_gompertz_right_truncated.py::test_the_higher_of_two_peaks`, `regression/test_gompertz_any_unit.py::test_ages_far_from_0` | `"verified"` | the ceiling on the one curve proves these fits |
| every-peak-on-one-curve and truncated | `test_windowed_proof.py::test_a_maximum_just_above_ranges_that_touch`, `test_windowed_check.py::test_what_a_fit_with_late_entry_rests_on` | `"verified"`; the theorem is that of proofs/counting_peaks | the same |
| the same | `test_every_peak.py::test_a_limit_that_is_higher_is_no_peak_and_is_told` | truncated's words for the limit ("each unit fails at its entry or never") | one warning: that of a proven limit goes before `_warn_of_steeper` |
| #2360 after regressions | `regression/test_users_law_by_our_name.py`, `_fit` | leaves out the warning that the name is one of ours | #2360 (77ce38fcc) tells of the name |
| gompertz-frailty-any-unit and regressions (whichever is second) | `tests/univariate/regression/test_gompertz_any_unit.py::test_a_regression[PH-...]` | `"verified"` in every unit | regressions proves the plain Gompertz PH fit |
| #2360 after equivalence | `tests/univariate/test_profile_proof.py::test_nothing_is_claimed_of_another_life_by_the_same_name` | refused with `ValueError` ("Weibull (changed)") | #2360: a changed law is no longer the family of its name, and both models need a law whose scale the clock can stretch |
| #2360 after regressions, multistate | the doctests of `name_of_ours` (`regression/_log_age.py`) and `own_name` (`utils/aliases.py`) | the class `Mine` changes `Hf` | #2360 |
| #2360 after regressions | `tests/univariate/regression/test_users_law_by_our_name.py::test_it_is_not_replaced_by_ours` | the refusal says "Weibull (changed)" | both mend the cure models; #2360's `name_here` and `called` stay, and regressions' `shown_name` goes |
| gamma-beta, counts-2 (either second) | `tests/univariate/parametric/test_counts_maximum_discretize.py::test_a_proof_for_exact_failures_is_not_one_for_counts` | `"verified"`, at the height of the fit to the ranges, and not at that of the exact failures; renamed | a `Discretize` hands its counts on as ranges, and gamma-beta proves those of the InverseGaussian and the Gompertz |
| truncated, counts-2 (either second) | `tests/univariate/parametric/test_counts_maximum_verdicts.py::test_nothing_is_said_where_a_hypothesis_is_not_met`, the case `Discretize`, `tl=[2, 2]` | taken out of the list; a test of its own expects the refusal | two rows, 4 and 5, later than 2: the chances add up to 1 at most, so the product is below 1/4, which ever steeper Weibulls about 4 come up to |
| truncated, gamma-beta (either second) | `tests/univariate/parametric/test_ceilings_ask_for_their_likelihood.py::test_a_window[Beta-tl]` | `maximum_check()` is `"proven"` | Theorem 18 of proofs/truncated |
| other-measures, larger-families (either second) | `tests/univariate/parametric/test_shape_proof_hypotheses.py::test_nothing_is_claimed_of_another_method` | for the GeneralizedGamma and the ExpoWeibull `maximum_exists` is `True` and the check `"exists"`; renamed | a product of spacings is the likelihood of the ranges between the ages |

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
  The processes of events have such tables too (`recurrent/`): `known.py` and
  `known2.py` list the files.
- additive-late-entry and regressions with truncated-regressions,
  `utils/maximum_check.py`, `_slow`: of several proofs that know nothing, the
  first with a reason gives it. The general cover, asked last, else puts its own
  ("z is not linear") in the place of "the work ran out" or "truncated".
  (multistate brings the same rule.)
- larger-families with other-measures, `fitters/spacings_proof.py`,
  `best_exists`: an answer with `level` is `True`, many equally good, not none.
- #2361 with #2367, `ParametricFitter._ll_from_entry`: whichever is second
  returns `ll + ParametricFitter._log_likelihood(self, rest, *params, hr=hr)`,
  else a Gompertz's bounds raise `AttributeError`.
  (Both are in this tree.)
- gompertz-frailty-any-unit with frailty, `frailty_fitter.py`: the search is a
  class now, so `in_age_units` goes into `_Search.__init__`, after `self.floor`.
- penalised-gompertz-any-unit (c3c4eb917) with gamma-beta,
  `distributions/gompertz.py`: gamma-beta's `_alternative_base_starts`, with its
  wider condition and no falling start; the falling start is in
  `Gompertz_._searched_again`.
- penalised-gompertz-any-unit with truncated, the same file: a start can
  run to the limit as the rate falls to 0, higher than the ordinary peak that the
  first found, and the data were then refused. `Gompertz_._better_fit` keeps the
  peak, and `_warn_if_below_the_limit_at_0` tells of the limit.
- gompertz-hazard-since-entry (#2361) with late-entry-row-by-row (#2367),
  `distributions/gompertz.py`: the Gompertz has a late-entry likelihood of its
  own, which read the counts of the data as given and not those of its split
  rows. A robust covariance puts its counts there, and had no slope for the late
  units. It takes them by `_since_entry.split_counts`, and the other rows by
  `without` (`test_since_entry.py::test_the_slope_in_the_counts_is_each_row`).
  With silent-rows in, a row can be in no part of the split data: it counts 0.
- window-falling-hazard (#2401) with late-entry-row-by-row (#2367),
  `parametric/_since_entry.py`, `failed_by`: #2367 has a "hazard in the middle
  times the width" of its own, for units that entered late, which #2401 does not
  reach. It asks `_rate_across.where_it_changes` too
  (`test_since_entry.py::test_a_hazard_that_falls_much_after_the_entry`). In
  `regression/_likelihood.py` both imports stay.
- the record (fc00b553c) with truncated, `_existence.py`, `one_sample_exists`,
  and `fitters/windowed_check.py`, `_of_the_plain_fit`: both compare the fit with
  its limit by `likelihood_at`, which keeps its digits. The record mends the
  first only, and truncated asks the second right after it.
- every-peak-on-one-curve with truncated and gamma-beta, `utils/maximum_check.py`:
  `curve_check` is an entry of its own, after the family's; `fitters/mle.py`: the
  peak on the curve goes before the one over the valley or the entry, and does
  not wipe it out where there is none; `_one_curve.py` and `_existence.py` ask
  `known_class`; the record's rows are joined by `fix_ep.py`, `fix_ep2.py`.
- every-peak-on-one-curve with truncated, `distributions/gompertz.py`,
  `_warn_if_below_a_limit`: the limit at a rate of 0, then `_warn_if_below_a_window_limit`,
  and `_warn_of_steeper` last, so that a fit has one warning.
- #2360 with repair, `renewal/_no_maximum.py`, `life_of`: by `is_own`, not by the
  type; `g1_shortfall` stays gone (repair has it elsewhere).
- complexity: `_covered_windows` is taken out of `covered`, and `_check_weights`
  out of `_fit_from_surpyval_data`, and `_search_units` out of
  `fit_log_linear`, to keep flake8's limit of 25.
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
