"""Which written theorems Lean has checked, and which somebody has read.

A new claim about a best answer is called *proven* only by a theorem that Lean
has checked (the maintainer's rule of 31 December 2026). Older ones rest on a
theorem whose proof is written out in the documentation and has been read by
somebody who did not write it. They keep the word while they are put into
Lean; ``tests/conformance/waiting_for_lean.toml`` lists them.
``model.maximum_check()`` and the proof record (``docs/Proof Record.rst``) both
ask this list. A theorem is named as ``"page: Theorem 2"``, the page by its
path under ``docs`` without ``.rst``.
"""

import re
from collections.abc import Iterator
from typing import NamedTuple

#: The theorems whose proofs somebody who did not write them has read, as
#: they now stand, and found to hold, a line for each page. A theorem or a
#: proof that is changed comes off until it is read again. A new one goes here
#: only with its entry in ``LEAN``: this is what the package calls proven, and
#: only what Lean has checked is newly called so. A page can be here
#: before its file is: ``python scripts/proof_record.py --pages`` names those
#: that are missing.
_READ = {
    "Proofs That a Fit Has a Solution": "1-6; Lemma 1-2",
    "proofs/aalen_weights": "1-6",
    "proofs/additive_distributional": (
        "A1-A16, E2-E8, D1-D6, L1-L4; Lemma A1-A2, E1"
    ),
    "proofs/additive_weibull": "1-17; Lemma 1-2",
    "proofs/copulas": "1-15; Lemma 1-9",
    "proofs/counting_peaks": "1-19, 10a, 10b; Lemma 1",
    "proofs/counts": "1-31, 5a, 15a, 15b, 15c, 26a; Lemma 1-5",
    "proofs/cox": "1-8; Lemma D, E",
    "proofs/cox_weights": "1-5",
    "proofs/degradation_joint": "1-26; Lemma 1-7",
    "proofs/direct_lr_bounds": "1-4; Lemma 1-3",
    "proofs/direct_method_its_cost": "1-5",
    "proofs/direct_moments_and_spacings": "1-8, 6a; Lemma 1-5",
    "proofs/equal_peaks": "1-6",
    "proofs/equivalence_ageing": "1-14, 4a, 4b; Lemma 1-3; Proposition 1",
    "proofs/frailty": "1-24, 9a, 13a, 17a, 19a; Lemma 1-6",
    "proofs/gamma_beta_gompertz": "1-19, 7a; Lemma 1-8",
    "proofs/gamma_direct": "1-3; Lemma 1-3; Corollary 1-2",
    "proofs/general_prover": "1-8; Lemma 1-5",
    "proofs/growth": "1-23, 4a, 9a, 15a, 15b, 19a; Lemma 1-6",
    "proofs/growth_covariates": "1-3",
    "proofs/guaranteed_bounds": "1-2, 1a",
    "proofs/larger_families": "1-14; Lemma 1-7",
    "proofs/limited_share": "1-9; Lemma 1-2",
    "proofs/logistic_peaks": "1-8; Lemma 1",
    "proofs/logistic_solved": "1-4; Lemma 1-2",
    "proofs/mixture_highest_peak": "1-7; Lemma 1",
    "proofs/multistate": "1-26; Lemma 1-2",
    "proofs/nonparametric": "1-42; Lemma 1",
    "proofs/normal_direct": "1-3; Lemma 1-3; Corollary 1",
    "proofs/normal_direct_any": "1-2; Lemma 1",
    "proofs/number_of_peaks": "1-4; Lemma 1-3",
    "proofs/moments_offset_windows": "1-9",
    "proofs/offset_bounds": "1-3; Lemma 1-3; Proposition 1-2",
    "proofs/offsets_mixtures": (
        "1-18, 2a, 7a, 7b, 8a, 9a, 9b, 10a, 10b, 11a, 11b, 11c, 11d, 11e, "
        "11f, 11g, 11h"
    ),
    "proofs/other_measures": (
        "1-48, 36a, 36b, 36c, 36d, 41a; Lemma A, B, C, D"
    ),
    "proofs/ph_one_curve": (
        "1-10, 2a, 5a, 6a, 7a, 7b, 8a; Lemma 1-3; Corollary 1, 1a, 2"
    ),
    "proofs/quick_shapes": "1-5",
    "proofs/recurrent_frailty": "1-27; Lemma 1-10",
    "proofs/regressions": "1-16; Lemma 3-7; Corollary 1",
    "proofs/regressions_by_moments": "1-8",
    "proofs/regressions_by_moments_two_laws": "1-5",
    "proofs/repair": "1-20; Lemma 1-6",
    "proofs/rows": "1-6; Lemma 1-2",
    "proofs/semiparametric": "1-10, 3a, 3b, 5a; Lemma A, B, C",
    "proofs/solved_gompertz": "1-2; Lemma 1-2",
    "proofs/solved_many_peaks": "1-4; Lemma 1-5",
    "proofs/truncated": (
        "1-21, 4a, 7a, 7b, 7c, 7d, 7e, 8a, 9a; Lemma 1-3, E1-E2; Corollary 1-3"
    ),
    "proofs/truncated_regressions": "1-21; Lemma 1-21; Corollary 1-13",
    "proofs/turning_count": "1-7; Lemma 1-4",
    "proofs/uniform_any": "1-10; Lemma 1",
    "proofs/weibull_direct_any": "1-4; Lemma 1-2",
    "proofs/weibull_direct_late": "1-9; Lemma 1-2",
    "proofs/weibull_direct_looks": "1-7; Lemma 1-2",
    "proofs/weibull_direct_regressions": "1-3; Lemma 1-2",
    "proofs/weibull_one_way": "1-4; Lemma 1",
}


def _expanded(page: str, listed: str) -> "Iterator[str]":
    """The names behind a line: ``"1-3, 4a; Lemma A"``."""
    for part in listed.split("; "):
        kind, _, numbers = part.partition(" ")
        if not kind.isalpha() or len(kind) == 1:
            kind, numbers = "Theorem", part
        for number in numbers.split(", "):
            first, _, last = number.partition("-")
            letter = first.rstrip("0123456789")
            if last:
                ends = int(first[len(letter) :]), int(last[len(letter) :])
                for k in range(ends[0], ends[1] + 1):
                    yield f"{page}: {kind} {letter}{k}"
            else:
                yield f"{page}: {kind} {number}"


#: The same, each theorem by its name
READ = frozenset(
    name for page, listed in _READ.items() for name in _expanded(page, listed)
)


class InLean(NamedTuple):
    """What Lean has checked of a theorem of the documentation."""

    #: Its Lean theorems, in ``docs/proofs/lean/SurpyvalProofs``; with the
    #: file before it (``LogisticEntry.logistic_best_iff``) where another
    #: file has one of the same name
    by: "tuple[str, ...]"
    #: The families or models that they are about; none where they are about
    #: all that the theorem is about
    of: "tuple[str, ...]" = ()
    #: What they leave out for those; ``""`` where that is nothing
    but: str = ""


def _in_lean(by: str, of: str = "", but: str = "") -> InLean:
    return InLean(tuple(by.split()), tuple(of.split()), but)


_ONE, _LOGIS = "Weibull", "Logistic LogLogistic"
_LOG_LINES = "AFT(LogLogistic)"
_FIRST = "Proofs That a Fit Has a Solution"

#: What Lean has checked, theorem by theorem of the documentation, taken from
#: the Lean files (``docs/proofs/lean/README.md`` says what each one states).
#: Only this is called *proven*. A theorem that is not here is worked out on
#: its page and not checked by Lean, whoever has read it. One can be here
#: more than once, for different families. Nothing here is about the
#: package's code or its rounding.
_LEAN: "dict[str, dict[str, tuple[InLean, ...]]]" = {
    "proofs/counting_peaks": {
        "Theorem 1": (
            _in_lean("peaks_of_curve peaks_bijOn isTop_iff", but="(c), (d)"),
        ),
        "Theorem 7": (_in_lean("three_peaks exactly_three best_of_200"),),
        "Theorem 8": (_in_lean("many_peaks", _ONE),),
        "Theorem 10a": (
            _in_lean("ceiling_over_strip", _ONE),
            _in_lean("gompertz_ceiling_over_strip", "Gompertz"),
        ),
        "Theorem 10b": (
            _in_lean("ceiling_over_strip gain_any gain_falling", _ONE),
            _in_lean("gompertz_ceiling_over_strip", "Gompertz"),
        ),
        "Theorem 11": (
            _in_lean(
                "ceiling_small_shapes ceiling_from_worse_rows "
                "ceiling_large_shapes walk_covers",
                _ONE,
                "that the rows have limits at the shape 0",
            ),
            _in_lean(
                "gompertz_is_weibull",
                "Gompertz",
                "(a)",
            ),
        ),
        "Theorem 12": (_in_lean("gompertz_ceiling_steep_down", "Gompertz"),),
        "Theorem 13": (
            _in_lean(
                "normal_ceiling_over_strip",
                "Normal LogNormal",
                "a regression, with more than one mean",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "normal_ceiling_from_worse_rows normal_ceiling_small_spreads",
                "Normal LogNormal",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "normal_drop normal_ceiling_large_spreads",
                "Normal LogNormal",
                "that chords find the highest of the sum",
            ),
        ),
        "Theorem 16": (
            _in_lean("no_flat_large no_peak_large large_end_there", _ONE),
        ),
        "Theorem 17": (
            _in_lean("no_flat_small no_peak_small small_end_iff", _ONE),
        ),
        "Theorem 18": (
            _in_lean(
                "peaks_counted_page peaks_counted_whole first_by_start "
                "first_by_rate",
                _ONE,
                "a count that begins at the shape 0",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "one_scale_top one_scale_iff exponential_best_iff "
                "rayleigh_best_iff",
                "Exponential Rayleigh",
            ),
        ),
    },
    "proofs/logistic_solved": {
        "Lemma 1": (
            _in_lean(
                "lineLogLik_eq row_log lookBend_slow gap_slow",
                but="the bounds on a third slope",
            ),
        ),
        "Lemma 2": (_in_lean("bend_slow"),),
        "Theorem 1": (
            _in_lean(
                "lineLogLik_concave lineLogLik_strictConcave "
                "logistic_one_best LogisticSolved.logistic_flat_best",
                "Logistic",
            ),
            _in_lean(
                "loglogistic_one_best isLoglogisBest_iff",
                "LogLogistic AFT(LogLogistic)",
                "that there is no lower peak",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "LogisticSolved.logistic_best_iff logistic_best_iff_looked "
                "lookedLik_concave looked_highest logistic_plain_iff "
                "logistic_plain_iff_looked loglogistic_best_iff_dir "
                "loglogistic_plain_iff loglogistic_plain_iff_looked "
                "isLoglogisBest_iff loglogisLik_eq loglogisticAFT_lik_eq"
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "halving_ends logistic_newton loglogistic_newton",
                but="how fast the last steps are",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "logistic_verified loglogistic_verified "
                "loglogisticAFT_lik_eq verified_simple "
                "lineLogLik_slopes"
            ),
        ),
    },
    "proofs/nonparametric": {
        "Lemma 1": (_in_lean("exists_points masses_enough"),),
        "Theorem 1": (_in_lean("exists_setBest"),),
        "Theorem 2": (
            _in_lean(
                "log_setLik_concave no_lower_peak same_chances "
                "best_of_same_chances"
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "ceiling MassesOnSets.log_ceiling gain_le_of_points "
                "exists_gain_ge best_iff_gain"
            ),
        ),
        "Theorem 4": (_in_lean("em_never_falls em_rate em_rate_equal"),),
        "Theorem 5": (
            _in_lean("turnbull_unique no_mass_outside innermost_eq"),
        ),
        "Theorem 6": (
            _in_lean(
                "kaplan_meier_iff kaplan_meier_best exists_kaplan_meier "
                "best_shares"
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "aalen_johansen_iff aalen_johansen_best "
                "exists_aalen_johansen best_cause_shares"
            ),
        ),
        "Theorem 9": (_in_lean("exists_windowBest level_compact"),),
        "Theorem 10": (_in_lean("late_no_best_iff late_not_unique"),),
        "Theorem 11": (_in_lean("exact_windowBest_iff exact_unique_iff"),),
        "Theorem 18": (
            _in_lean(
                "exists_panelBest panel_no_lower_peak zero_panelBest",
                but="that with no events every best one is 0",
            ),
        ),
        "Theorem 19": (_in_lean("panel_ceiling panel_best_of_gain"),),
        "Theorem 21": (
            _in_lean(
                "isotonic_panelBest",
                but="that pooling gives the isotonic regression",
            ),
        ),
        "Theorem 27": (_in_lean("no_windowBest_of_free"),),
        "Theorem 28": (
            _in_lean(
                "closed_iff_no_stable windowBest_iff_blocks "
                "not_unique_of_blocks"
            ),
        ),
        "Theorem 33": (_in_lean("nelson_aalen_balance"),),
        "Theorem 34": (
            _in_lean(
                "nelson_aalen_poisson poisson_shares",
                but="a hazard without an end",
            ),
        ),
        "Theorem 35": (_in_lean("km_le_fh fh_le_na fh_eq_na na_sub_km_le"),),
        "Theorem 36": (_in_lean("fleming_harrington_pulled_apart"),),
        "Theorem 37": (
            _in_lean(
                "nelson_aalen_mean nelson_aalen_mean_sum "
                "fleming_harrington_mean fleming_harrington_mean_less "
                "fleming_harrington_mean_sum rounded_nelson_aalen_low",
                but="that independent lives give the binomial numbers",
            ),
        ),
        "Theorem 39": (
            _in_lean(
                "fh_step_only fh_recorded_more_coarsely",
                but="the other two estimates",
            ),
        ),
        "Theorem 40": (
            _in_lean(
                "fh_above_zero fh_above_zero_plain fh_above_failures",
                but="counts above 1, and that two of the bounds are reached",
            ),
        ),
        "Theorem 41": (
            _in_lean("reliability_limits nelson_aalen_limit_larger"),
        ),
    },
    "proofs/offsets_mixtures": {
        "Theorem 1": (_in_lean("offsetLogLik_less", _ONE, "(b)"),),
        "Theorem 2a": (_in_lean("exponential_kink", "Exponential"),),
        "Theorem 5": (
            _in_lean("offset_no_limit offset_climbs offset_no_best", _ONE),
        ),
        "Theorem 8": (
            _in_lean(
                "cell_best cell_slope cell_bend far_cell near_cell", _ONE
            ),
        ),
        "Theorem 8a": (
            _in_lean("offset_stationary_is_best offset_stationary_side"),
        ),
        "Theorem 9": (
            _in_lean(
                "far_running_passes near_running_passes far_running_rises "
                "near_running_rises passing_best passing_rises passing_falls",
                _ONE,
            ),
        ),
        "Theorem 9a": (
            _in_lean(
                "far_entry_passes near_entry_passes far_interval_passes "
                "near_interval_passes far_interval_ends near_interval_ends",
                _ONE,
            ),
        ),
        "Theorem 9b": (
            _in_lean(
                "far_kink_at_age near_kink_at_age far_kink_before_age "
                "near_kink_before_age",
                _ONE,
            ),
        ),
        "Theorem 10": (
            _in_lean("rises_in_corner rises_in_checked_corner", _ONE),
        ),
        "Theorem 10a": (
            _in_lean(
                "rises_next_to_failure best_shape_below offset_peak_side",
                _ONE,
            ),
        ),
        "Theorem 10b": (
            _in_lean("falls_next_to_first any_shape_falls", _ONE),
        ),
        "Theorem 11": (
            _in_lean(
                "offset_peaks_found offset_fit_guaranteed "
                "offset_fit_within_gap",
                _ONE,
            ),
        ),
        "Theorem 11a": (
            _in_lean(
                "offset_guarantee offset_upper_limit offset_best_exists "
                "offset_exponentials offset_peak_shape "
                "gumbels_below_exponentials"
            ),
        ),
        "Theorem 11b": (
            _in_lean(
                "offset_peaks_found late_peaks_found any_shape_fit_guaranteed "
                "any_shape_fit_within late_fit_guaranteed late_fit_within "
                "any_shape_guarantee any_shape_upper_limit "
                "any_shape_best_exists"
            ),
        ),
    },
    "proofs/other_measures": {
        "Theorem 1": (
            _in_lean(
                "line_best line_excess line_one_age rises_of_plot ray_best"
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "offset_best_iff_first offset_best_iff_before "
                "offset_best_of_bend"
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "offset_piece_ceiling ages_piece_ceiling offset_last_ceiling "
                "offset_ceiling_of_pieces offset_ceiling_of_cuts "
                "offset_fit_within offset_fit_proven_first "
                "offset_fit_proven_before first_piece_falls offset_none"
            ),
        ),
        "Theorem 27": (
            _in_lean(
                "pivot pivot_ratios pivot_weibull pivot_ray",
                but="its second half",
            ),
        ),
        "Theorem 28": (
            _in_lean("slope_two_ways slope_two_ways_eq ray_two_ways"),
        ),
        "Theorem 30": (
            _in_lean(
                "three_ages_one_peak three_ages_best_iff three_ages_line "
                "three_ages_best_exists_iff"
            ),
        ),
    },
    "proofs/equal_peaks": {
        "Theorem 1": (
            _in_lean(
                "two_equal_peaks two_peaks_iff one_peak_at_turn "
                "one_peak_sooner one_peak_same_age no_best_same_age"
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "cutShares_best cut_off_count cut_off_one cut_off_two_best"
            ),
        ),
        "Theorem 3": (_in_lean("one_top_followed one_top_no_windows"),),
        "Theorem 4": (
            _in_lean(
                "more_than_one_peak_iff five_shapes_iff every_shape_has_best"
            ),
        ),
        "Theorem 5": (_in_lean("level_tie_iff EqualPeaks.level"),),
        "Theorem 6": (_in_lean("tie_lasts tie_breaks ties_countable"),),
    },
    "proofs/ph_one_curve": {
        "Theorem 1": (
            _in_lean("isPeak_iff_highCurve peaks_bijOn_highCurve", but="(c)"),
        ),
        "Theorem 3": (
            _in_lean("concave_iff_middleRule strict_of_middleRule"),
        ),
        "Theorem 5a": (_in_lean("two_best_at_one_shape"),),
        "Theorem 7": (
            _in_lean(
                "normal_peaks_of_curve lognormal_peaks_of_curve "
                "normal_best_iff lognormal_best_iff strictConcave_lineLik "
                "strictConcave_lognormalLik"
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "ph_peaks_of_curve_below best_iff_middleRule "
                "middleRule_shapes strict_of_middleRule",
                "WeibullPH",
            ),
        ),
    },
    "proofs/regressions": {
        "Theorem 1": (
            _in_lean("ph_best_iff_no_windows", "WeibullPH"),
            _in_lean(
                "LogisticSolved.logistic_best_iff isLoglogisBest_iff "
                "loglogistic_best_iff_dir",
                _LOG_LINES,
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "ph_one_top_no_windows ph_top_is_best_no_windows "
                "ph_flat_is_best_no_windows ph_one_best_no_windows",
                "WeibullPH",
                "that the log-likelihood is concave",
            ),
            _in_lean(
                "loglogistic_one_best isLoglogisBest_iff",
                _LOG_LINES,
                "that there is no lower peak",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "ph_best_iff_only_censored ph_one_top_no_windows "
                "ph_top_is_best_no_windows",
                "WeibullPH",
            ),
            _in_lean(
                "logistic_best_iff_looked isLoglogisBest_iff",
                _LOG_LINES,
                "the condition as a slope: Lean has it as the place of the "
                "highest point of all",
            ),
        ),
    },
    "proofs/truncated": {
        "Theorem 7": (
            _in_lean(
                "best_iff_from_start best_iff_late one_top_followed "
                "top_is_best_followed flat_is_best_followed",
                _ONE,
            ),
            _in_lean(
                "lognormal_best_iff_from_start lognormal_best_iff_late",
                "LogNormal",
            ),
        ),
        "Theorem 7a": (
            _in_lean(
                "logistic_best_iff_page LogisticEntry.logistic_flat_best "
                "logistic_top_best loglogistic_best_iff_page "
                "loglogistic_flat_best loglogistic_top_best",
                _LOGIS,
            ),
        ),
    },
    "proofs/truncated_regressions": {
        "Lemma 20": (_in_lean("way_behind", "WeibullPH"),),
        "Theorem 6": (
            _in_lean(
                "none_if_rule_windows none_if_rule_loose no_top_if_separated",
                "WeibullPH",
                "(b) with right truncation",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "ph_one_top_followed ph_top_is_best_followed "
                "ph_flat_is_best_followed ph_one_top_no_windows",
                "WeibullPH",
            ),
        ),
        "Theorem 11": (
            _in_lean("ph_best_iff_from_start ph_best_iff_late", "WeibullPH"),
        ),
        "Theorem 14": (_in_lean("ph_best_of_no_way", "WeibullPH"),),
        "Theorem 15": (
            _in_lean(
                "ph_best_iff_reaches_edge ph_best_of_rises",
                "WeibullPH",
                "(c)",
            ),
        ),
        "Theorem 16": (_in_lean("ph_best_of_no_way", "WeibullPH"),),
        "Theorem 17": (
            _in_lean("shapeBest_highest groups_best_iff", "WeibullPH"),
        ),
        "Theorem 18": (
            _in_lean(
                "runs_off_to_a_way way_is_limit finitely_many_ways "
                "ph_best_iff_reaches_every_limit",
                "WeibullPH",
            ),
        ),
        "Corollary 4": (_in_lean("ph_best_iff_one_from_start", "WeibullPH"),),
        "Corollary 6": (_in_lean("groups_best_iff_no_rule", "WeibullPH"),),
        "Corollary 8": (_in_lean("best_at_shape_iff", "WeibullPH"),),
        "Corollary 9": (
            _in_lean(
                "groups_best_iff_any",
                "WeibullPH",
                "its second and third part",
            ),
        ),
        "Corollary 11": (
            _in_lean("none_if_rule_loose", "WeibullPH", "(b), (c)"),
        ),
    },
    "proofs/weibull_direct_late": {
        "Lemma 1": (_in_lean("third_bounded third_tail"),),
        "Lemma 2": (
            _in_lean("late_upper_end late_lower_end_page late_lower_end_late"),
        ),
        "Theorem 1": (
            _in_lean("late_shape_iff best_iff_from_start best_iff_late"),
        ),
        "Theorem 2": (
            _in_lean(
                "late_look_start late_look_late gompertz_look "
                "OneLook.look OneLook.look'",
                but="that with units watched from the start it is at most "
                "0.24 q of b",
            ),
        ),
        "Theorem 3": (
            _in_lean("late_steps_start late_steps_late gompertz_steps steps"),
        ),
        "Theorem 4": (_in_lean("late_search_start late_search_late"),),
        "Theorem 5": (_in_lean("late_search_start late_search_late"),),
        "Theorem 6": (
            _in_lean(
                "tilted_best_iff bounded_root_iff bounded_root_place "
                "slowBend_bounded gompertz_best_iff gompertz_one_best "
                "gompertz_best_exists_iff gompertz_rising_iff"
            ),
        ),
    },
    "proofs/weibull_direct_looks": {
        "Lemma 1": (_in_lean("look_error product_bound", but="(a)"),),
        "Theorem 6": (_in_lean("products_converge factors_near grid_near"),),
        "Theorem 7": (
            _in_lean(
                "guarded_converges factor_halves mean_halves "
                "guarded_looks_page look_near"
            ),
        ),
    },
    "proofs/weibull_one_way": {
        "Lemma 1": (_in_lean("range_one range_two range_three range_four"),),
        "Theorem 1": (
            _in_lean(
                "running_best_iff running_best_exists_iff running_bounds "
                "one_over_mean"
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "one_way one_way_is_newton",
                but="that the steps are quadratic in the end",
            ),
        ),
        "Theorem 3": (_in_lean("one_way_any"),),
        "Theorem 4": (_in_lean("look_error stop_bound"),),
    },
}

#: The same from the notes of the pages, ``docs/proofs/lean/notes``, of those
#: that somebody has compared with the page and the package
# fmt: off
_FROM_NOTES: "dict[str, dict[str, tuple[InLean, ...]]]" = {
    # (written by scripts/lean_notes.py from the notes: begin)
    "Proofs That a Fit Has a Solution": {
        "Lemma 1": (
            _in_lean(
                "interval_log_concave below_log_concave above_log_concave",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "law_tails",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "first_concave first_strict_concave first_only_peak "
                "family_only_peak",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "first_best_iff first_one_best_iff first_level_compact "
                "family_best_iff family_best_exists_iff "
                "weibull_page_best_iff lognormal_page_best_iff "
                "loglogistic_page_best_iff normal_page_best_iff "
                "logistic_page_best_iff gumbel_page_best_iff "
                "gumbellev_page_best_iff discreteweibull_page_best_iff",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "looked_best_iff looked_level_compact family_looked_iff "
                "weibull_page_looked_iff lognormal_page_looked_iff "
                "loglogistic_page_looked_iff normal_page_looked_iff "
                "logistic_page_looked_iff gumbel_page_looked_iff "
                "gumbellev_page_looked_iff discreteweibull_page_looked_iff",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "climb_to_best climb_to_best_looked climb_halving_stops "
                "climb_converges family_climb family_climb_looked",
                but=(
                    "that a start better than every flat law exists is "
                    "inside the proof of `looked_best_iff` and has no "
                    "theorem of its own"
                ),
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "ceiling_of_slopes ceiling_of_slopes_only",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "fit_gap fit_gap_units slopes_in_units family_gap",
                but=(
                    "that each slope is computed to within `ρ` is the "
                    "premise, as on the page: it is about rounding"
                ),
            ),
        ),
    },
    "proofs/direct_moments_and_spacings": {
        "Theorem 6a": (
            _in_lean(
                "windowSpacings_is_likelihood windowSpacings_log "
                "spaced_row_at_most windowSpacings_no_exact first_gap_start "
                "windowSpacings_ceiling windowSpacings_within keptRows_same "
                "keptRows_ceiling keptRows_within program_ceiling "
                "spaced_ceiling_can_hold windowSpacings_no_limit "
                "windowSpacings_no_best tied_first_can_hold",
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "logRatio_convex logRatio_le_line logRatio_le_square "
                "logRatio_one",
                of="Weibull",
                but=(
                    "the formulas with the digamma function, the slopes at "
                    "0 and their bounds, that `G` is strictly convex, and "
                    "the sign of the third slope: the Lean proof goes by a "
                    "product instead"
                ),
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "root_concave",
                of="Weibull",
                but=(
                    "that it is strictly so; the slope at 0"
                ),
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "five_steps one_shape one_step start_is five_steps_sample",
                of="Weibull",
                but=(
                    "rounding; rounding"
                ),
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "spacings_climb_on_line spacings_climb",
                of="Weibull",
                but=(
                    "that both eigenvalues of the matrix of second slopes "
                    "are below 0. The climb halves its step until the "
                    "measure gains enough, and takes any matrices whose "
                    "eigenvalues stay between two numbers above 0: that "
                    "those of the page's steps do so, that the whole step "
                    "is taken from some step on, and that the distance is "
                    "then squared, are not proven. Lemma 5 is not in these "
                    "files"
                ),
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "spacings_is_likelihood madeUp_at_most "
                "spacings_best_iff_reaches_every_limit "
                "sample_best_iff_reaches_every_limit",
                of="Weibull",
                but=(
                    "the rows are as they are given to the measure: that "
                    "the package first joins the stays of a life is not in "
                    "it"
                ),
            ),
        ),
    },
    "proofs/guaranteed_bounds": {
        "Theorem 1": (
            _in_lean(
                "guaranteed_region split_mean_le_one outside_of_cut "
                "sum_judges",
            ),
        ),
        "Theorem 1a": (
            _in_lean(
                "guaranteed_any_order mean_over_deals",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "weibullRow_total weibullRow_pos guaranteed_weibull "
                "guaranteed_weibull_any_order weibull_between",
            ),
        ),
    },
    "proofs/logistic_solved": {
        "Theorem 1": (
            _in_lean(
                "logisticPO_one_best loglogisticPO_one_best",
                but=(
                    "convexity is not said again: it is of the numbers of "
                    "the line, `lineLogLik_concave` and "
                    "`lineLogLik_strictConcave`"
                ),
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "logisticPO_exists_iff loglogisticPO_exists_iff "
                "logisticPO_exists_iff_looked "
                "loglogisticPO_exists_iff_looked",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "logisticPO_newton loglogisticPO_newton",
                but=(
                    "the last sentence: that whole steps are taken from "
                    "some step on, and how fast the distances then fall"
                ),
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "logisticPO_verified loglogisticPO_verified",
            ),
        ),
    },
    "proofs/moments_offset_windows": {
        "Theorem 1": (
            _in_lean(
                "same_mean_turns two_turns_met same_square_turns "
                "three_turns_met same_cube_turns same_moments_turns "
                "next_moment four_turns_met",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "N_zero_iff N_on_a_stretch logSlope_is_slope N_four_turns "
                "N_three_turns high_first_met low_first_met",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "both_before exponentials_same both_below_one low_partner "
                "earlier_before_window high_shape_only exponential_answers "
                "law_of_exponential low_shapes_two only_answer_met "
                "two_answers_met some_ages",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "entry_low entry_low_met entry_high entry_high_met "
                "entry_one entry_after low_answers high_answers "
                "after_answers entry_unique two_answers_met",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "one_at_offset answer_by_third near_offsets answer_between "
                "between_met one_way_before exponential_offsets",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "spread_from_start spread_and_tilt tilt_met spread_most "
                "widest_or_tilt",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "cube_order_before skew_by_cube before_met cube_order_after "
                "after_met cube_order_gumbel gumbel_met",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "var_order_from_start var_order_one_shape same_mean_met "
                "cube_order_from_start after_met one_from_start "
                "one_each_side two_at_most unlike_one_met two_answers_met",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "one_widest skew_below_rising rising_met skew_below_power "
                "power_met none_too_wide wide_met none_below_gumbel "
                "gumbel_ages_met none_below_start low_ages_met "
                "none_over_bounds high_ages_met one_if_narrow "
                "none_before_start none_from_start narrow_met",
            ),
        ),
    },
    "proofs/offsets_mixtures": {
        "Theorem 11c": (
            _in_lean(
                "explained_no_limit explained_climbs explained_limit_zero "
                "top_reached_by top_reached_iff explained_any_shape "
                "top_not_reached_any_shape likelihood_late_any_shape "
                "ends_no_limit ends_climb",
            ),
        ),
        "Theorem 11d": (
            _in_lean(
                "cell_ceiling cell_top_exists cell_can_hold "
                "cell_with_numbers cell_ceiling_falling cell_ceiling_steps "
                "hasGrad_F hasGrad_gradF slope_at_one hasGrad_S "
                "second_along window_chi",
            ),
        ),
        "Theorem 11e": (
            _in_lean(
                "chance_mono_start chance_mono_end chance_le_found "
                "chance_le_alive exact_mono_start exact_le_without "
                "own_le_hat row_le_changed chart_le_changed changed_is_sum "
                "changed_smooth changed_concave chart_le_sum changed_curve "
                "passed_can_hold end_own end_held stretchLog_eq "
                "stretchLog_smooth stretchLog_grad stretchLog_second "
                "stretch_second_all stretch_second_held passed_products "
                "passed_bounds stretch_share_below stretch_bounded "
                "stretch_is_log",
            ),
        ),
        "Theorem 11f": (
            _in_lean(
                "sharp_ceiling row_below_line one_hazard_place "
                "sharp_can_hold sharp_strip",
            ),
        ),
        "Theorem 11g": (
            _in_lean(
                "corner_exact_start corner_exact_entry corner_range "
                "corner_range_le_zero corner_sum corner_falls "
                "corner_running corner_multiplier corner_found_and_running "
                "late_bound late_smooth late_concave late_is_sum late_curve "
                "rateGap_eq rateGap_zero rateGap_tendsto settled_late "
                "settled_late_ceiling late_can_hold",
            ),
        ),
        "Theorem 11h": (
            _in_lean(
                "offsets_by_cells best_by_cells_within best_by_cells_all "
                "best_by_cells_all_within likelihood_late likelihood_limit "
                "window_has_chance settled_can_hold settled_large "
                "settled_cell settled_cell_ceiling settled_cell_falling "
                "settled_cell_steps scale_names settled_rate_ceiling "
                "settled_rate_falling settled_rate_steps settled_corner_sum "
                "settled_corner settled_late settled_late_ceiling "
                "settled_late_falling settled_late_steps gumbel_edge "
                "exponential_edge power_edge growth_edge level_edge "
                "edge_within exponential_edge_falls",
            ),
        ),
    },
    "proofs/other_measures": {
        "Theorem 34": (
            _in_lean(
                "offset_spacings_two_failures offset_spacings_farther "
                "offset_spacings_nearer offset_spacings_level",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "weibull_of_ages weibull_three_moments same_by_powers "
                "none_of_one_age moments_met starts_too_late skewed_too_low "
                "log_is_gumbel logSkew_number logSkew_near skew_by_shape "
                "skew_ends one_shape_of_skew gamma_of_ages "
                "gamma_three_moments gamma_numbers logNormal_of_ages "
                "logNormal_three_moments logNormal_numbers one_cubic_root "
                "exponential_two_moments rayleigh_two_moments "
                "weibull_before_first exponential_before_first "
                "rayleigh_before_first exponential_met rayleigh_met "
                "two_four_four one_and_three",
                of="Weibull Exponential Rayleigh Gamma LogNormal",
            ),
        ),
        "Theorem 40": (
            _in_lean(
                "members_are_the_box squares_over_the_box side_of_gumbels "
                "side_of_offset_E sides_are_no_members squares_to_the_sides "
                "squares_continuous chance_rises_with_b chance_falls_above "
                "chance_rises_below chance_level chance_to_infinity "
                "offset_chance_between corners_bound points_at_one_age "
                "sum_together squares_together ages_in_order",
            ),
        ),
        "Theorem 41": (
            _in_lean(
                "N_slope N1_slope N_closed N1_closed N2_closed N_rises "
                "N_falls second_derivative_along_a_line slopes_and_bends "
                "bends_between parabola_below no_eigenvalue_below_zero "
                "parabola_by_numbers some_mu",
            ),
        ),
        "Theorem 41a": (
            _in_lean(
                "log_hazard_rises steep_laws steep_number_holds "
                "steep_number_there chance_far_above chance_far_below "
                "squares_far_above squares_far_below",
            ),
        ),
        "Theorem 42": (
            _in_lean(
                "offset_fit_by_cells pivot_above above_by_the_pivot "
                "outside_by_numbers example_settled offset_best_by_cells "
                "example_best offset_none_by_cells near_the_sides "
                "example_none example_far slope_within edge_slope "
                "never_rises rises_by_slope falls_by_slope rises_by_numbers "
                "falls_by_numbers example_slopes edge_chance_slow "
                "lower_before_the_edge better_than_at_E offset_best_near_E "
                "example_best_near_E settled_by_numbers "
                "settled_for_the_data",
            ),
        ),
        "Theorem 43": (
            _in_lean(
                "members_are_points squares_over_the_points "
                "given_the_window height_by_place seenSquares_continuous "
                "chance_continuous_in box_is_limits good_above side_gumbel "
                "side_offset_E side_log side_no_height side_no_height_flat "
                "level_line level_hazard windows_together",
            ),
        ),
        "Theorem 44": (
            _in_lean(
                "spread_is share_by_slope share_in_cell two_laws "
                "ratio_products ratio_in_cell share_by_products "
                "part_between chance_in_range chance_in_cell cell_squares "
                "numbers_if_reached example_cell_seen",
            ),
        ),
        "Theorem 45": (
            _in_lean(
                "chance_least chance_most steep_laws_seen "
                "steep_laws_any_order ordered_by_age example_steep_seen "
                "pivot_least pivot_low pivot_off",
            ),
        ),
        "Theorem 46": (
            _in_lean(
                "log_ratio log_ratio_ahead psi_closed way_line_bends "
                "start_bends rate_bends log_ratio_bends "
                "log_ratio_bends_ahead line_grows start_grows psi_falls "
                "psi1_rises by_way by_rate factors_over_a_cell "
                "factors_to_a_start half_square_bends chanceLog_bends "
                "half_square_bends_end y_by_kappa chance_by_logs "
                "bends_in_fast bends_in_slow log_ratio_by point_bends "
                "rest_bends chance_by_start sum_by_start rest_by_start "
                "no_number_at_zero age_over_start_bends "
                "pivot_over_start_bends tau_goes rest_by_start_bends",
            ),
        ),
        "Theorem 47": (
            _in_lean(
                "parabola_below_any floor_to_sides loose_low "
                "parabola_over_cell rate_inside chanceBy_continuous "
                "parabola_by_start some_mu_for no_eigenvalue_below "
                "example_parabola_seen example_parabola_by_start_seen "
                "slope_over_box slope_of_rest slope_of_rest_by_start "
                "rest_bends point_slope_is formula_range_open "
                "formula_range_end rest_slope_range slopes_by_start "
                "start_slope_between slopes_by_start_between "
                "slope_by_start_height hazard_is_power power_at_zero "
                "power_slope_rate power_slope_place zeta_falls "
                "power_log_falls power_log_hump power_falls shape_between "
                "log_over_cell way_over_cell power_rate_between "
                "power_place_between chance_slope_height chance_slope_open "
                "chance_slope_end loose_passed loose_slopes square_slope "
                "loose_numbers loose_sum_numbers loose_numbers_finite "
                "loose_slopes_bounded pow_no_bound",
            ),
        ),
        "Theorem 48": (
            _in_lean(
                "follow_near window_fit_by_cells seen_settled_by_numbers "
                "rise_step fall_step cell_rises_by_slope "
                "cell_falls_by_slope pieces_cover first_cells_cover "
                "outside_seen example_best_seen window_best_by_cells "
                "seen_best_by_numbers follow_point window_none_by_cells "
                "seen_none_by_numbers example_none_seen lower_near_E "
                "window_best_near_E example_best_near_E_seen",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "spacings_is_likelihood chosen_is ageBefore_is "
                "spacings_plain best_iff_madeUp top_iff_madeUp "
                "peak_iff_madeUp spacings_near madeUp_at_most "
                "spacings_le_ties spacings_nonpos spacings_top_is_best "
                "spacings_only_peak spacings_climb spacings_climb_on_line "
                "spacings_climb_one_failure spacings_gap "
                "spacings_is_law_likelihood",
                of="Weibull",
                but=(
                    "the rows are as they are given to the measure: the "
                    "package first joins the stays of a life, if every late "
                    "entry is at the end of one; the climb of case 3 is in "
                    "`(alpha, beta)`, that of the others in the coordinates "
                    "of the page too; that each slope is computed to within "
                    "`ρ` is the premise: it is about rounding"
                ),
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "spacings_two_ages spacings_best_iff "
                "spacings_one_failure_iff spacings_one_failure_exists_iff "
                "spacings_line spacings_none_of_one_kind",
                of="Weibull",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "moments_fit_iff one_weibull_by_moments weibull_mean_eq "
                "weibull_var_eq",
                of="Weibull",
                but=(
                    "(3): that the search lands on it is in "
                    "`direct_moments_and_spacings_weibull.md`"
                ),
            ),
        ),
        "Lemma C": (
            _in_lean(
                "least_iff_no_worse family_least_iff_no_worse "
                "weibull_least_iff_no_worse",
                of="Weibull",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "least_iff family_least_iff weibull_least_iff "
                "weibull_none_of_level weibull_least_of_first "
                "weibull_none_of_last weibull_least_iff_step "
                "watched_least_iff watched_least_of_first watched_none "
                "squares_combined least_combined watched_squares",
                of="Weibull",
                but=(
                    "the last remarks, on the GumbelLEV, the Logistic and "
                    "the Normal. In case 4 the condition for the Weibull is "
                    "that some Weibull reaches a number, not one on the "
                    "ages; one age above 0. Other plotting positions, and "
                    "units found failed or in ranges: there the theorems "
                    "hold for the points, not from the rows"
                ),
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "cell_range cell_parabola cell_bowl cell_box "
                "squares_by_cells weibull_fit_by_cells change_everywhere "
                "change_between",
                of="Weibull",
                but=(
                    "rounding; the smallest extreme value (the Weibull and "
                    "the Gumbel) only: not 0.61, 0.17, nor the GumbelLEV's "
                    "0.60"
                ),
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "offset_spacings_no_limit offset_spacings_none",
                of="Weibull",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "offset_spacings_best_iff offset_spacings_limit three_ages "
                "offset_spacings_best_of_slope",
                of="Weibull",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "ceiling_concave ceiling_above ceiling_exact piece_bound "
                "offset_spacings_by_pieces offset_spacings_best_by_pieces",
                of="Weibull",
                but=(
                    "rounding"
                ),
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "offset_first_piece_falls offset_spacings_none_by_pieces",
                of="Weibull",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "in_the_triangle slope_from_near slope_at_most "
                "rightly_from_corners",
                of="Weibull",
                but=(
                    "rounding"
                ),
            ),
        ),
        "Theorem 37": (
            _in_lean(
                "one_scale shapes_upward shapes_exactly shape_held "
                "squares_fall one_answer",
            ),
        ),
        "Theorem 38": (
            _in_lean(
                "solves_if solves_of_above none_if_gathered answer "
                "power_finite power_late power_whole one_window late_entry "
                "common_end",
            ),
        ),
        "Theorem 39": (
            _in_lean(
                "shape_held",
            ),
        ),
        "Theorem 35": (
            _in_lean(
                "window_least_iff_no_worse closure_members lowest_exists "
                "none_of_limit gumbel_least_iff gumbel_closure "
                "gumbel_lowest_exists gumbel_none_of_limit lev_least_iff "
                "lev_closure lev_lowest_exists lev_none_of_limit "
                "exponential_least_iff rayleigh_least_iff line_least_iff "
                "line_closure limits_are_two line_lowest_exists "
                "line_none_of_limit normal_least_iff' normal_closure' "
                "normal_lowest' normal_none' logistic_least_iff' "
                "logistic_closure' logistic_lowest' logistic_none' "
                "logNormal_least_iff' logNormal_closure' logNormal_lowest' "
                "logNormal_none' logLogistic_least_iff' "
                "logLogistic_closure' logLogistic_lowest' logLogistic_none' "
                "limitLaw_old ageLimit_old normal_least_iff normal_closure "
                "normal_lowest normal_none logistic_least_iff "
                "logistic_closure logistic_lowest logistic_none "
                "logNormal_least_iff logNormal_closure logNormal_lowest "
                "logNormal_none logLogistic_least_iff logLogistic_closure "
                "logLogistic_lowest logLogistic_none",
            ),
        ),
        "Theorem 36": (
            _in_lean(
                "chance_rises chance_falls byShare_mono_left "
                "byShare_mono_right rises_falls part_falls corner_bound "
                "cell_bound steep_bound ends_bound rho_between ranges_bound "
                "weibull_ranges_bound gumbel_ranges_bound lev_ranges_bound "
                "line_ranges_bound steep_ranges corners_do_not_bound "
                "parabola_bound squares_smooth floor_below line_parabola "
                "line_squares_smooth parabola_by_bends settled_by_bends "
                "gumbel_settled_by_bends line_settled_by_bends fit_by_cells "
                "fit_within best_by_cells_to_limits sides_are_limits "
                "none_by_cells best_by_cells gumbel_best_by_cells "
                "lev_best_by_cells covers gumbel_fit_by_cells "
                "gumbel_best_by_cells_to_limits gumbel_none_by_cells "
                "gumbel_covers lev_fit_by_cells lev_best_by_cells_to_limits "
                "lev_none_by_cells line_fit_by_pieces line_fit_within "
                "line_best_in_piece line_none_by_cover line_none_by_pieces "
                "rises_to_the_side rises_to_the_foot rises_from_the_end "
                "rise_by_h rise_by_shape best_by_cells_and_bends "
                "side_by_bends foot_by_bends best_by_bends "
                "gumbel_best_by_bends lev_best_by_bends line_end_by_bends",
            ),
        ),
        "Theorem 36a": (
            _in_lean(
                "hasDerivAt_kappa hasDerivAt_kappa1 kappa_zero kappa1_zero "
                "kappa2_zero kappa_falls kappa1_rises kappa1_lim "
                "kappa2_falls kappa2_lim by_kappa1_falls by_kappa1_lim "
                "by_kappa2_rises by_kappa2_lim kappa_mem kappa1_mem "
                "kappa2_mem by_kappa1_mem by_kappa2_mem rho_split "
                "parts_hold hasDerivAt_log_rho slope_between by_slope_holds "
                "on_the_log_scale log_rho_started log_rho_mixed "
                "log_rho_alone rho_ranges ranges_at_the_ends level_falls "
                "level_rises share_between share_lim log_part "
                "log_part_alone endLow_is endHigh_is ageLow_is ageHigh_is "
                "cellLow_is cellHigh_is chance_between ranges_bound "
                "ranges_settled gumbel_ranges_settled line_ranges_settled "
                "squares_least steep_hazards steep_between steep_ranges",
            ),
        ),
        "Theorem 36b": (
            _in_lean(
                "slopes_without_an_end slopes_with_an_end log_rho_slopes "
                "rho_by_kappa slopes_by_rho_itself "
                "slopes_by_rho_itself_with_an_end rhoBy_zero rhoBy_slope "
                "squares_slopes bends_bounded point_holds package_bends "
                "packageKnown_holds package_worked slopeBounds_holds "
                "bendBounds_holds powBounds_holds withoutEnd_holds "
                "endPart_holds expForm_holds withoutEndByRho_holds "
                "endPartByRho_holds line_bends line_package_bends",
            ),
        ),
        "Theorem 36c": (
            _in_lean(
                "none_at_the_foot none_at_the_side gumbel_none_at_the_foot "
                "gumbel_none_at_the_side lev_none_at_the_foot "
                "lev_none_at_the_side line_none_at_the_end "
                "rises_from_the_foot rises_from_the_side foot_by_convexity "
                "side_by_convexity package_none_from_the_foot "
                "package_none_from_the_side gumbel_none_from_the_foot "
                "gumbel_none_from_the_side lev_none_from_the_foot "
                "lev_none_from_the_side line_none_from_the_end "
                "none_from_the_foot none_from_the_side best_by_limits "
                "gumbel_best_by_limits lev_best_by_limits "
                "line_best_by_limits limits_above power_between "
                "even_between lone_between plane_power plane_even "
                "plane_lone none_by_one_step above_the_step near_the_step "
                "gumbel_none_by_one_step gumbel_above_the_step "
                "gumbel_near_the_step lev_none_by_one_step "
                "lev_above_the_step lev_near_the_step joined_off "
                "joined_points joined_ages joined_least joined_line "
                "joined_gumbel joined_lev",
            ),
        ),
        "Theorem 36d": (
            _in_lean(
                "normal_least_of_ranges' logistic_least_of_ranges' "
                "logNormal_least_of_ranges' logLogistic_least_of_ranges' "
                "normal_least_of_ranges logistic_least_of_ranges "
                "logNormal_least_of_ranges logLogistic_least_of_ranges "
                "window_tilt_falls tilt_falls_strictly tilt_between "
                "free_bound steps_by_means",
            ),
        ),
    },
    "proofs/truncated": {
        "Theorem 1": (
            _in_lean(
                "ends_at_most_number ends_at_number",
                of="Weibull",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "best_iff_reaches_number number_bot_iff best_of_four "
                "best_of_reaches below_is_not_best",
                of="Weibull",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "none_at_one_age no_limit_at_one_age near_zero_at_one_age",
                of="Weibull",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "touch_bound none_if_touch level_if_filled",
                of="Weibull",
            ),
        ),
        "Theorem 4a": (
            _in_lean(
                "none_if_spread_out",
                of="Weibull",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "best_of_four number_bot_iff",
                of="Weibull",
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "best_iff_one_free_failure best_of_one_free_range",
                of="Weibull",
            ),
        ),
        "Corollary 2": (
            _in_lean(
                "best_iff_late_any",
                of="Weibull",
            ),
        ),
        "Corollary 3": (
            _in_lean(
                "best_iff_right_any",
                of="Weibull",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "best_beside_fall best_beside_rise best_beside_flat "
                "best_beside_flat_closed",
                of="Weibull",
            ),
        ),
    },
    "proofs/turning_count": {
        "Theorem 1": (
            _in_lean(
                "ring_limit ring_count",
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "eta_sigma",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "best_scale page_ring page_setting",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "ring_counts page_ring lik_along half_turns turns_by_arcs",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "page_ring peaks_in_rings peaks_by_rings",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "ring_shape_bounds",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "eta_bounds eta_small",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "no_best_small no_level_small no_level_small_rate "
                "no_level_small_rare",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "late_piece_most no_level_large late_sign "
                "no_level_large_first",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "held_gaps held_small held_slopes",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "fine_strip no_level_between fine_strip_small gone_balance "
                "peaks_by_fine_strips",
            ),
        ),
    },
    "proofs/weibull_direct_regressions": {
        "Lemma 1": (
            _in_lean(
                "weibull_regression_third_slope",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "weibull_regression_between_slopes",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "weibull_regression_convex weibull_aft_none_or_many",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "weibull_regression_newton weibull_aft_newton",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "weibull_regression_look weibull_aft_look",
            ),
        ),
    },
    # (end: written by scripts/lean_notes.py)
}
# fmt: on

#: Both together, each theorem by its name
LEAN: "dict[str, tuple[InLean, ...]]" = {}
for _of in (_LEAN, _FROM_NOTES):
    for _page, _theorems in _of.items():
        for _name, _found in _theorems.items():
            _key = f"{_page}: {_name}"
            LEAN[_key] = (*LEAN.get(_key, ()), *_found)

#: Those that rest on a theorem quoted from elsewhere that nobody has compared
#: with its source
QUOTING = frozenset(
    {
        "proofs/copulas: Theorem 3",
        "proofs/direct_lr_bounds: Lemma 1",
        "proofs/recurrent_frailty: Theorem 27",
        "proofs/repair: Theorem 19",
        "proofs/truncated: Theorem 7d",
    }
)


#: One page with its theorems, as in "proofs/gamma: Theorems 5 and 6"
_NAMED = re.compile(
    # (of a part of the model, whose name can be any text, or a pair)
    r"(?:of (?:"
    r"'[^']*'|\"[^\"]*\"|\((?:'[^']*'|\"[^\"]*\"|[^()'\"])*\)|[^,;]+"
    r"), )?"
    r"(?P<page>[^;,:]+): "
    r"(?P<kind>Theorem|Lemma|Proposition|Corollary)s? "
    r"(?P<numbers>[0-9A-Z]+[a-z]?(?:(?:, | and )[0-9A-Z]+[a-z]?)*)"
)


def theorems_in(text: str) -> "set[str]":
    """The theorems that ``text`` names, each by itself. A text that is not
    names alone is refused: what was not understood was not read.

    Examples
    --------
    >>> from surpyval.utils.theorems import theorems_in
    >>> sorted(theorems_in("proofs/gamma: Theorems 5 and 6"))
    ['proofs/gamma: Theorem 5', 'proofs/gamma: Theorem 6']
    >>> text = "of 'a', p/q: Theorem 1; of ('b', 'c'), r: Lemma C"
    >>> sorted(theorems_in(text))
    ['p/q: Theorem 1', 'r: Lemma C']
    """
    found, at = set(), 0
    while at < len(text):
        named = _NAMED.match(text, at)
        end = -1 if named is None else named.end()
        if named is None or not (
            end == len(text) or text[end:].startswith("; ") and text[end + 2 :]
        ):
            raise ValueError(
                f"{text[at:]!r} does not begin with the name of a theorem: "
                "write 'page: Theorem 2', or 'page: Theorems 2, 3 and 4a', "
                "and a semicolon between pages."
            )
        for number in re.split(", | and ", named["numbers"]):
            found.add(f"{named['page']}: {named['kind']} {number}")
        at = end + 2
    return found


def is_read(text: str) -> bool:
    """Whether ``text`` names theorems, and nothing else, and somebody has
    read each of them.

    Examples
    --------
    >>> from surpyval.utils.theorems import is_read
    >>> is_read("Proofs That a Fit Has a Solution: Theorems 5 and 6")
    True
    >>> is_read("proofs/nowhere: Theorem 1"), is_read("")
    (False, False)
    >>> is_read("Proofs That a Fit Has a Solution: Theorems 1 to 9")
    False
    """
    try:
        named = theorems_in(text)
    except ValueError:
        return False
    return bool(named) and named <= READ


def is_quoting(text: str) -> bool:
    """Whether a theorem that ``text`` names rests on a quoted one that
    nobody has compared with its source (:data:`QUOTING`).

    Examples
    --------
    >>> from surpyval.utils.theorems import is_quoting
    >>> is_quoting("proofs/copulas: Theorems 1 and 3")
    True
    """
    try:
        return bool(theorems_in(text) & QUOTING)
    except ValueError:
        return False
