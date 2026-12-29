"""Which written theorems Lean has checked, and which somebody has read.

A claim about a best answer is called *proven* only by a theorem whose proof
is written out in the documentation and has been read by somebody who did not
write it. ``model.maximum_check()`` and the proof record (``docs/Proof
Record.rst``) both ask this list. A theorem is named as ``"page: Theorem 2"``,
the page by its path under ``docs`` without ``.rst``.
"""

import re
from collections.abc import Iterator
from typing import NamedTuple

#: The theorems whose proofs somebody who did not write them has read, as
#: they now stand, and found to hold, a line for each page. A theorem or a
#: proof that is changed comes off until it is read again. A page can be here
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
    "proofs/direct_lr_bounds": "1-4; Lemma 1-3, 1a",
    "proofs/direct_method_its_cost": "1-5",
    "proofs/direct_moments_and_spacings": "1-8; Lemma 1-5",
    "proofs/equivalence_ageing": "1-14, 4a, 4b; Lemma 1-3; Proposition 1",
    "proofs/frailty": "1-24, 9a, 13a, 17a, 19a; Lemma 1-6",
    "proofs/gamma_beta_gompertz": "1-19, 7a; Lemma 1-8",
    "proofs/gamma_direct": "1-3; Lemma 1-3; Corollary 1-2",
    "proofs/general_prover": "1-8; Lemma 1-5",
    "proofs/growth": "1-23, 4a, 9a, 15a, 15b, 19a; Lemma 1-6",
    "proofs/growth_covariates": "1-3",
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
    "proofs/offset_bounds": "1-3; Lemma 1-3; Proposition 1-2",
    "proofs/offsets_mixtures": "1-18, 2a, 7a, 7b",
    "proofs/other_measures": "1-33; Lemma A, B, C, D",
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
                "OneNumber.rayleigh_best_iff",
                "Exponential Rayleigh",
            ),
        ),
    },
    "proofs/logistic_solved": {
        "Lemma 1": (
            _in_lean(
                "lineLogLik_eq LogisticSolved.row_log lookBend_slow gap_slow",
                but="the bounds on a third slope",
            ),
        ),
        "Lemma 2": (_in_lean("bend_slow"),),
        "Theorem 1": (
            _in_lean(
                "lineLogLik_concave lineLogLik_strictConcave "
                "logistic_one_best LogisticSolved.logistic_flat_best "
                "loglogistic_one_best isLoglogisBest_iff model_flat_best"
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
        "Theorem 1": (
            _in_lean(
                "gumbel_is_score lev_is_gumbel lev_best_iff lev_top_iff "
                "gumbel_best_iff gumbel_top_is_best gumbel_exists_start "
                "gumbel_exists_late",
                "Gumbel GumbelLEV",
            ),
        ),
        "Theorem 2": (
            _in_lean("late_lost_start late_lost_late", "Weibull"),
            _in_lean("gumbel_look_start gumbel_look_late", "Gumbel GumbelLEV"),
        ),
        "Theorem 6": (
            _in_lean(
                "gompertz_best_iff gompertz_one_best gompertz_top_is_best "
                "gompertz_best_exists_iff gompertz_rising_iff "
                "gompertz_none_rising gompertz_lost gompertz_search "
                "gompertz_last_steps",
                "Gompertz",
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
                "FirstPageClimb.climb_to_best climb_to_best_looked "
                "climb_halving_stops FirstPageClimb.climb_converges "
                "family_climb family_climb_looked",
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
            ),
        ),
    },
    "proofs/aalen_weights": {
        "Theorem 1": (
            _in_lean(
                "aalen_two_parts aalen_cross_mean",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "aalen_alone aalen_last_of_its_kind aalen_all_of_a_kind "
                "aalen_equal_group aalen_two_alike aalen_group",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "aalen_mean aalen_mean_parts aalen_target",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "aalen_variance_nonneg aalen_package_nonneg "
                "aalen_variance_eq_robust aalen_package_eq_robust "
                "aalen_variance_scaled aalen_package_scaled "
                "aalen_variance_grows",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "kaplan_meier_mean_square greenwood_between greenwood_share",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "incidence_mean_square",
            ),
        ),
    },
    "proofs/additive_weibull": {
        "Lemma 1": (
            _in_lean(
                "fixed_shape_concave",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "weibull_multipliers gompertz_multipliers",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "moved_multipliers AdditiveWeibullCeiling.range_ceiling",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "weibull_far_up_from_zero",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "weibull_next_to_zero",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "weibull_highest_from_zero",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "weibull_fit_in_hand gompertz_fit_in_hand "
                "weibull_late_fit_in_hand",
                but=(
                    "that the code has these numbers exactly whenever it "
                    "reports a gap"
                ),
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "weibull_fit_in_hand gompertz_fit_in_hand "
                "weibull_late_fit_in_hand gompertz_highest_from_zero",
                but=(
                    "that the code has these numbers exactly whenever it "
                    "reports a gap"
                ),
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "weibull_fit_in_hand gompertz_fit_in_hand "
                "weibull_late_fit_in_hand",
                but=(
                    "that the code has these numbers exactly whenever it "
                    "reports a gap"
                ),
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "additive_two_peaks",
                but=(
                    "where the peaks are"
                ),
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "gompertz_far_up_from_zero",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "gompertz_far_down_from_zero",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "additive_loss_nonneg",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "multipliers_ceiling",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "weibull_far_up gompertz_far_up "
                "gompertz_far_up_last_from_zero",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "gompertz_far_down gompertz_far_down_exists",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "weibull_near_zero_low weibull_near_zero_limit "
                "weibull_not_reciprocal",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "gompertz_highest weibull_highest weibull_highest_late",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "AdditiveWeibullHighest.one_age_no_limit one_age_highest",
            ),
        ),
    },
    "proofs/direct_lr_bounds": {
        "Lemma 1": (
            _in_lean(
                "members_page_concave members_lik_concave",
            ),
        ),
        "Lemma 1a": (
            _in_lean(
                "members_page_concave members_lik_concave",
                but=(
                    "which equation a held parameter is (the list above the "
                    "lemma)"
                ),
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "members_page_closed_bounded members_closed_bounded "
                "members_core",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "fence_plane fence_every_direction fence_reach",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "reach_from_place reach_member reach_encloses",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "reach_ratio",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "both_rises_convex",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "figure_below_corners figure_above_tangent",
            ),
        ),
    },
    "proofs/direct_moments_and_spacings": {
        "Lemma 1": (
            _in_lean(
                "weibull_moment_curve",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "weibull_moment_root_concave",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "weibull_moment_steps",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "weibull_moment_series",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "weibull_moment_root_slope weibull_moment_root_moves",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "loglogistic_moment_curve",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "loglogistic_moment_steps",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "loglogistic_moment_root_slope",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "spacings_newton spacings_one_best halved_newton_arrives "
                "rows_hill weibull_ff loglogistic_ff lognormal_ff normal_ff "
                "logistic_ff gumbel_ff gumbel_lev_ff",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "range_second_slope left_second_slope right_second_slope",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "spacings_window spacings_product_window",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "weibull_one_member loglogistic_one_member "
                "lognormal_one_member normal_one_member logistic_one_member "
                "gumbel_one_member gumbel_lev_one_member gamma_one_member "
                "exponential_one_member rayleigh_one_member "
                "uniform_one_member beta_one_member "
                "inverse_gaussian_one_member birnbaum_saunders_one_member "
                "birnbaum_saunders_other_form poisson_one_member "
                "geometric_one_member negative_binomial_one_member "
                "beta_geometric_one_member",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "sample_moments_bound",
            ),
        ),
    },
    "proofs/limited_share": {
        "Theorem 1": (
            _in_lean(
                "limited_share_best_iff limited_share_exists limited_exists "
                "limited_none",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "limited_share_step_iff limited_step_iff",
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "limited_share_no_step limited_share_step_at",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "limited_share_one_exists limited_share_one_none",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "limited_share_look_iff limited_share_look_young "
                "limited_share_look_falling oneLik_looked",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "limited_share_convex",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "limited_share_only_peak limited_share_peak_flat "
                "limited_share_own_peak",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "limited_share_gap",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "limited_share_triangle",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "limited_share_gamma_iff limited_share_gamma_exists "
                "limited_share_beta_iff limited_share_beta_exists",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "limited_share_three limited_share_two limited_share_one",
            ),
        ),
    },
    "proofs/logistic_peaks": {
        "Lemma 1": (
            _in_lean(
                "logisticPeaks_zeros",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "logisticPeaks_slope_zeros logisticPeaks_best_count "
                "logisticPeaks_best_of_localMax logisticPeaks_ridge "
                "logisticPeaks_one_curve logisticPeaks_no_peak",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "logisticPeaks_reached",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "logisticPeaks_peak_slope logisticPeaks_curve",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "logisticPeaks_corner logisticPeaks_taylor",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "logisticPeaks_small",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "logisticPeaks_large",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "logisticPeaks_below logisticPeaks_above",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "logisticPeaks_ceiling",
            ),
        ),
    },
    "proofs/logistic_solved": {
        "Theorem 1": (
            _in_lean(
                "logisticPO_one_best loglogisticPO_one_best",
                of="LogisticPO PO(LogLogistic)",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "logisticPO_exists_iff loglogisticPO_exists_iff "
                "logisticPO_exists_iff_looked "
                "loglogisticPO_exists_iff_looked",
                of="LogisticPO PO(LogLogistic)",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "logisticPO_newton loglogisticPO_newton",
                of="LogisticPO PO(LogLogistic)",
                but=(
                    "that whole steps are taken from some step on, and how "
                    "fast the distances then fall"
                ),
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "logisticPO_verified loglogisticPO_verified",
                of="LogisticPO PO(LogLogistic)",
            ),
        ),
    },
    "proofs/nonparametric": {
        "Lemma 1": (
            _in_lean(
                "exists_points masses_enough",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "exists_setBest",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "log_setLik_concave no_lower_peak MassesOnSets.same_chances "
                "best_of_same_chances",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "MassesOnSets.ceiling log_ceiling gain_le_of_points "
                "exists_gain_ge best_iff_gain",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "em_never_falls em_rate em_rate_equal",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "turnbull_unique no_mass_outside innermost_eq",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "kaplan_meier_iff kaplan_meier_iff_plain kaplan_meier_best "
                "exists_kaplan_meier best_shares lik_near lik_lt_of_no_best",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "aalen_johansen_iff aalen_johansen_best "
                "exists_aalen_johansen best_cause_shares",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "aalen_johansen_states_best exists_aalen_johansen_states",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "exists_windowBest Windows.level_compact",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "late_no_best_iff late_not_unique",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "exact_windowBest_iff exact_unique_iff exact_proportional",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "leave_out_bound leave_out_none leave_out_some "
                "leave_out_never",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "counts_decide_none counts_decide_some",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "one_sided_flat_best one_sided_top_best one_sided_ceiling "
                "one_sided_scaled one_sided_odds_meet one_sided_ceiling_eq",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "exact_top_best exists_row_across exact_ceiling",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "two_peaks",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "window_em_never_falls window_em_converges",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "exists_panelBest panel_no_lower_peak zero_panelBest "
                "no_events_zero",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "panel_ceiling panel_best_of_gain",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "mle_best_only pseudo_best_only",
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "isotonic_panelBest",
                but=(
                    "that pooling gives the isotonic regression, in "
                    "finitely many steps"
                ),
            ),
        ),
        "Theorem 27": (
            _in_lean(
                "no_windowBest_of_free",
            ),
        ),
        "Theorem 28": (
            _in_lean(
                "closed_iff_no_stable windowBest_iff_blocks "
                "not_unique_of_blocks",
            ),
        ),
        "Theorem 32": (
            _in_lean(
                "others_of_groups others_of_class",
            ),
        ),
        "Theorem 33": (
            _in_lean(
                "nelson_aalen_balance",
            ),
        ),
        "Theorem 34": (
            _in_lean(
                "nelson_aalen_poisson_any nelson_aalen_poisson "
                "poisson_shares",
            ),
        ),
        "Theorem 35": (
            _in_lean(
                "km_le_fh fh_le_na fh_eq_na na_sub_km_le",
            ),
        ),
        "Theorem 36": (
            _in_lean(
                "fleming_harrington_pulled_apart",
            ),
        ),
        "Theorem 37": (
            _in_lean(
                "nelson_aalen_mean nelson_aalen_mean_sum "
                "fleming_harrington_mean fleming_harrington_mean_less "
                "fleming_harrington_mean_sum rounded_nelson_aalen_low",
            ),
        ),
        "Theorem 38": (
            _in_lean(
                "nelson_aalen_followed",
            ),
        ),
        "Theorem 39": (
            _in_lean(
                "fh_step_only",
                but=(
                    "numbers at risk that are not whole"
                ),
            ),
        ),
        "Theorem 40": (
            _in_lean(
                "fh_above_zero fh_above_zero_plain fh_above_failures",
            ),
        ),
        "Theorem 41": (
            _in_lean(
                "reliability_limits nelson_aalen_limit_larger",
            ),
        ),
        "Theorem 42": (
            _in_lean(
                "fleming_harrington_error kaplan_meier_left "
                "fleming_harrington_left error_difference_limit "
                "best_by_number_left",
            ),
        ),
        "Theorem 22": (
            _in_lean(
                "slopes_bounded_iff slopes_ray_of_ahead "
                "slopes_none_of_behind",
            ),
        ),
        "Theorem 23": (
            _in_lean(
                "slopes_log_concave slopes_better_near slopes_peak_best "
                "slopes_highest_concave",
            ),
        ),
        "Theorem 24": (
            _in_lean(
                "slopes_slope_error",
            ),
        ),
        "Theorem 25": (
            _in_lean(
                "slopes_fit_in_hand",
            ),
        ),
        "Theorem 26": (
            _in_lean(
                "late_only_iff late_slope_neg_of_window "
                "late_slope_neg_of_better late_counts_decide_one "
                "late_counts_decide_many",
            ),
        ),
        "Theorem 29": (
            _in_lean(
                "boxes_ceiling boxes_tops_zero boxes_tops_ceiling",
            ),
        ),
        "Theorem 30": (
            _in_lean(
                "boxes_near_fit",
            ),
        ),
        "Theorem 31": (
            _in_lean(
                "boxes_all boxes_best boxes_ratio",
            ),
        ),
    },
    "proofs/normal_direct": {
        "Lemma 1": (
            _in_lean(
                "normal_up_to",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "normal_between_slopes normal_between_bend "
                "normal_between_sizes mid_is_mean spread_is_variance",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "normal_convex normal_one_best lognormal_one_best "
                "normal_determine_iff",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "normal_newton lognormal_newton",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "normal_range_slow",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "normal_verified lognormal_verified",
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "normal_verified_far lognormal_verified_far",
            ),
        ),
    },
    "proofs/normal_direct_any": {
        "Lemma 1": (
            _in_lean(
                "third_from_second",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "normal_win_verified lognormal_win_verified",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "normal_win_climb normal_win_lower_end lognormal_win_climb",
            ),
        ),
    },
    "proofs/number_of_peaks": {
        "Lemma 1": (
            _in_lean(
                "numberOfPeaks_countable numberOfPeaks_flat",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "numberOfPeaks_primitive",
                but=(
                    "rests on (K4), as ``RolleClosed``"
                ),
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "numberOfPeaks_normal",
                but=(
                    "``Φ_n`` for ``n ≥ 2``; rests on (K3), (K4)"
                ),
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "numberOfPeaks_bound",
                but=(
                    "rests on (K1), a hypothesis"
                ),
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "numberOfPeaks_arith numberOfPeaks_finite "
                "numberOfPeaks_comp numberOfPeaks_inverse "
                "numberOfPeaks_highest numberOfPeaks_exp "
                "numberOfPeaks_gamma numberOfPeaks_normal "
                "numberOfPeaks_incomplete numberOfPeaks_states "
                "numberOfPeaks_two numberOfPeaks_onward numberOfPeaks_row "
                "numberOfPeaks_groups",
                but=(
                    "1: rests on (K3); 2: rests on (K3); 3: ``Φ_n`` for ``n "
                    "≥ 2``; rests on (K3), (K4); 4: rests on (K3), (K4); 5: "
                    "rests on (K3)"
                ),
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "numberOfPeaks_compact numberOfPeaks_high "
                "numberOfPeaks_best",
                but=(
                    "(a), (b), (c): rests on (K1), (K5)"
                ),
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "numberOfPeaks_circle numberOfPeaks_infinite",
            ),
        ),
    },
    "proofs/recurrent_frailty": {
        "Lemma 1": (
            _in_lean(
                "recurrent_log_area_convex",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "recurrent_none_if_direction "
                "recurrent_cox_none_if_direction",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "recurrent_gamma_bent recurrent_lognormal_bent "
                "recurrent_invGauss_bent",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "recurrent_J_bound",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "recurrent_good_bounded",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "recurrent_rates_bounded",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "recurrent_shared_best",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "recurrent_gamma_unbounded recurrent_lognormal_unbounded",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "recurrent_strictly_concave recurrent_one_peak",
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "recurrent_gamma_adds recurrent_gamma_J "
                "recurrent_gamma_J_slope recurrent_gamma_J_parts",
                but=(
                    "the slope at ``θ = 0`` itself: its formula is "
                    "``gammaJ'_zero``, but that it is the one-sided slope "
                    "there is not said"
                ),
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "recurrent_ceiling recurrent_ceiling_plane "
                "recurrent_jointly_concave",
                but=(
                    "first form: that ``L`` has a slope at the points is a "
                    "hypothesis; every cluster has a window; second form: "
                    "as above, with the slope in the parameters and the "
                    "variance together"
                ),
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "recurrent_rates_iff",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "recurrent_probabilities_iff",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "recurrent_probabilities_one_peak",
                but=(
                    "first half: the two peaks over both"
                ),
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "recurrent_probabilities_ceiling",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "recurrent_causes_best",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "recurrent_cox_gamma_iff recurrent_cox_lognormal_iff",
                but=(
                    "that the condition is that of ``AndersenGill``"
                ),
            ),
        ),
    },
    "proofs/regressions": {
        "Theorem 1": (
            _in_lean(
                "RegressionsBest.line_best_iff model_best_iff",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "line_concave line_strictConcave line_one_best "
                "line_flat_best model_one_best model_flat_best",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "looked_none_single looked_flat_best "
                "regression_looked_best_iff model_best_iff_looked",
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "looked_groups looked_groups_terms",
                but=(
                    "the table of examples after it; the two kinds of way "
                    "out in words, after the Definition"
                ),
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "line_climb looked_climb line_climb_own model_climb "
                "regression_climb_converges climb_other_parameters "
                "regression_halving_stops",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "regression_ceiling",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "held_strictConcave RegressionsBest.held_best_iff "
                "held_climb held_model_best_iff held_model_climb",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "entry_strictConcave entry_best_iff gompertzPH_lik_eq "
                "gompertzPH_best_iff gompertzPH_climb",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "scaled_strictConcave scaled_best_iff scaled_best_iff_plain "
                "group_aft_best_iff group_aft_climb group_aft_ceiling "
                "group_aft_laws",
                but=(
                    "a coefficient held at a value"
                ),
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "odds_shapes haz_shapes",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "bent_lost lik_below",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "bent_best bent_held_best odds_model_best "
                "weibullPO_held_best",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "bent_separated model_separated",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "haz_no_limit haz_model_no_limit five_ages",
                but=(
                    "that a linear programme gives ``F``"
                ),
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "haz_best haz_model_best",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "normalPO_two_best lognormalPO_two_best",
                but=(
                    "the two numbers -51.283 and -51.256: Lean shows that "
                    "the one is below the other, at ``a = 4``, ``b = "
                    "0.025``, ``γ = 0.34`` and not at the page's place"
                ),
            ),
        ),
    },
    "proofs/regressions_by_moments": {
        "Theorem 1": (
            _in_lean(
                "moments_one_answer moments_iff_lowest "
                "moments_strictly_convex moments_rise",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "moments_off_rows moments_off_factor moments_off_length",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "moments_step_taken moments_share_ge moments_step_whole "
                "moments_off_next moments_off_square moments_off_numbers "
                "moments_reach moments_steps_bound moments_wide_bounded "
                "moments_newton_arrives",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "moments_ratio_mean moments_model_mean moments_one_shape "
                "moments_shape_equation moments_no_variance_iff "
                "moments_shape_iff moments_shape_in_five "
                "moments_shape_five_steps",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "moments_spacings_iff moments_spacings_one_peak "
                "moments_spacings_none moments_spacings_line "
                "moments_spacings_steps",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "moments_line_bottom moments_line_peak moments_line_many",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "moments_ph_same_law moments_ph_one_to_one "
                "moments_ph_by_moments moments_ph_by_spacings "
                "moments_answer_by_law moments_spacings_by_law",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "moments_time_unit moments_time_unit_spacings "
                "moments_covariate_units moments_covariate_units_spacings",
            ),
        ),
    },
    "proofs/regressions_by_moments_two_laws": {
        "Theorem 1": (
            _in_lean(
                "two_laws_one_regression two_laws_moments_iff "
                "two_laws_one_moments two_laws_moments_scale "
                "two_laws_four_steps",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "two_laws_variance_bound two_laws_shape_bound",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "two_laws_spacings_one two_laws_spacings_none "
                "two_laws_spacings_time two_laws_spacings_covariates",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "two_laws_means_arrive two_laws_shape_to_two",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "two_laws_lognormal_means two_laws_lognormal_logs "
                "two_laws_lognormal_likely two_laws_loglogistic_means "
                "two_laws_loglogistic_logs two_laws_loglogistic_likely "
                "two_laws_logs_below_lognormal "
                "two_laws_logs_below_loglogistic",
            ),
        ),
    },
    "proofs/truncated": {
        "Lemma 1": (
            _in_lean(
                "range_far_out known_far_out",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "beside_a_stretch",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "known_after_mode",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "ways_out",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "best_iff_limits best_of_no_limit",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "families_no_best_of_one_time no_upper_limit "
                "near_zero_never_there",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "families_touch touch_best_iff touch_curve",
            ),
        ),
        "Theorem 4a": (
            _in_lean(
                "no_best_of_flat",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "families_four_things",
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "known_unwindowed_iff between_unwindowed",
            ),
        ),
        "Corollary 2": (
            _in_lean(
                "known_from_start_iff",
            ),
        ),
        "Corollary 3": (
            _in_lean(
                "known_to_end_iff",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "no_upper_limit_at_ends ways_out_at_ends best_iff_at_ends "
                "four_things_at_ends",
                but=(
                    "Theorem 6 for such data: its proof finds members above "
                    "the limit and then uses Theorem 2, which is here"
                ),
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "TruncatedShares.zeros_split TruncatedShares.zeros_best_iff "
                "zeros_exists_iff zeros_all_failed zeros_no_matter",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "TruncatedSharesBest.shares_best",
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "ratio_no_best_of_one_time no_upper_limit "
                "near_zero_never_there TruncatedEndFailureRises.ratio "
                "ratio_no_best_of_flat ratio_touch ratio_no_best_early "
                "ratio_no_upper_limit_at_ends",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "TruncatedClimb.climb_to_best climb_from_anywhere",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "gamma_beta_limits gamma_beta_one_time gamma_beta_touch "
                "gamma_beta_flat gamma_beta_four_things "
                "gamma_beta_known_unwindowed gamma_beta_known_from_start "
                "gamma_beta_known_to_end",
                but=(
                    "(b): all of it"
                ),
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "inverse_limits inverse_one_time inverse_touch",
                but=(
                    "(c): all of it"
                ),
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "tilt_row_below_plane tilt_below_corner "
                "saunders_below_corner",
            ),
        ),
        "Theorem 8a": (
            _in_lean(
                "curve_sizes Kdot_mono curve_between late_normal_bend_neg "
                "late_normal_ridge_best late_normal_flat_is_best "
                "late_normal_one_flat late_lognormal_flat_is_best "
                "late_lognormal_one_flat",
            ),
        ),
    },
    "proofs/truncated_regressions": {
        "Lemma 1": (
            _in_lean(
                "tangent_is_ceiling",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "corners_are_ceiling steepest_everywhere",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "range_adds_at_most_zero mix_is_ceiling",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "logistic_row",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "smallest_lemma5",
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "hazard_tangent hazard_tangent_slope hazard_tangent_any",
            ),
        ),
        "Lemma 7": (
            _in_lean(
                "range_tangent TruncatedRegressionsSmallest.range_ceiling "
                "range_ceiling_from_edge",
            ),
        ),
        "Lemma 8": (
            _in_lean(
                "window_tangent window_ceiling window_split "
                "hazard_corner_ceiling hazard_corner_ceiling_start "
                "window_logs window_tangent_any window_split_any",
            ),
        ),
        "Lemma 9": (
            _in_lean(
                "exact_failure_held exact_failure_held_concave "
                "exact_failure_held_any",
            ),
        ),
        "Lemma 10": (
            _in_lean(
                "logWhole_convex logWhole_strict logWhole_closed "
                "logWhole_gradient logWhole_steepest normal_range_ceiling "
                "normal_window_ceiling",
            ),
        ),
        "Lemma 11": (
            _in_lean(
                "TruncatedRegressionsNormalRows.normal_hazard",
            ),
        ),
        "Lemma 12": (
            _in_lean(
                "ran_on ran_on_ceiling ran_on_start ran_on_start_numbers "
                "ran_on_start_line",
            ),
        ),
        "Lemma 13": (
            _in_lean(
                "failed_between capK_eq capK_ceiling capSlope_level "
                "capK_steepest",
                but=(
                    "for ``s = -∞`` that the slope used is the *steepest*; "
                    "the ceiling, which is what a proof uses, holds there "
                    "too. The bound by trapezoids where the two ends are "
                    "close"
                ),
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "likelihood_ceiling small_likelihood_ceiling "
                "normal_likelihood_ceiling exponential_likelihood "
                "coordinates_reach_all le_of_ceiling",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "cells_cover cells_cover_held cut_points cut_ways "
                "cut_point_way",
            ),
        ),
        "Lemma 14": (
            _in_lean(
                "ellipsoid_moves ellipsoid_ends zeta_bend log_bend "
                "varIn_falls",
            ),
        ),
        "Lemma 15": (
            _in_lean(
                "hazard_bend hazard_bend_bound "
                "TruncatedRegressionsNearLaws.range_bend hazard_within "
                "range_bend_bound exponential_bend",
            ),
        ),
        "Lemma 16": (
            _in_lean(
                "normal_bend normal_bend_bound",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "concave_next_to_fit tangent_mix_bound",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "verified_gap verified_exists verified_gap_any "
                "verified_exists_any likelihood_continuous "
                "exponential_likelihood",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "no_highest_of_cells no_highest_of_cells_any",
            ),
        ),
        "Lemma 17": (
            _in_lean(
                "logistic_slopes logistic_parts smallest_slopes "
                "smallest_parts start_least normal_slopes normal_means_fall "
                "means_finite ran_on_slopes",
            ),
        ),
        "Lemma 18": (
            _in_lean(
                "logistic_tail_up logistic_tail_down oneLess_between "
                "smallest_tail smallest_slope_tail slope_by_groups",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "no_limit_if_rule none_if_rule_with_room rises_along "
                "none_if_one_way",
            ),
        ),
        "Lemma 19": (
            _in_lean(
                "exact_adds_at_most",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "best_of_three TruncatedRegressionsEnough.level_compact",
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "best_iff_no_rule",
            ),
        ),
        "Corollary 2": (
            _in_lean(
                "best_late_entry",
            ),
        ),
        "Corollary 3": (
            _in_lean(
                "regression_best_iff_no_windows",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "held_best_of_one held_none_if_one_way "
                "TruncatedRegressionsEnough.held_best_iff",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "zero_splits zero_best_iff zero_short_by binary_concave",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "one_peak_followed one_peak_normal one_peak_no_windows "
                "one_peak",
            ),
        ),
        "Corollary 13": (
            _in_lean(
                "one_peak_held",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "climb_to_best_of_three "
                "TruncatedRegressionsClimb.climb_arrives",
                but=(
                    "the cases that rest on Theorem 11"
                ),
            ),
        ),
    },
    "proofs/uniform_any": {
        "Lemma 1": (
            _in_lean(
                "uniform_log_lik lik_eq_zero",
                but=(
                    "a law that begins at a known age that is the end of "
                    "its own window (``Row.Clear``), where the density has "
                    "no value"
                ),
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "failures_best failures_first_only failures_last_only "
                "failures_level failures_no_limit",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "share_ends share_one_best",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "no_windows_concave no_windows_level no_windows_many "
                "UniformAnyOneAge.one_age_no_limit one_age_every_narrow "
                "one_age_none_single no_windows_one_best "
                "no_windows_censored_one_best no_windows_censored_none",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "running_first_best running_first_only running_exists "
                "running_one_best",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "best_iff_above_limits",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "cell_formula cell_best",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "uniform_ceiling uniform_ceiling_one",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "ray_constant UniformAnyRays.corner_ceiling ray_constant' "
                "corner_ceiling' both_constant corner_ceiling_both "
                "corner_ceiling_both'",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "uniform_concave uniform_below_tangent",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "below_far_limit below_far_limit' below_start_limit "
                "below_start_limit' UniformAnyNone.none_best",
            ),
        ),
    },
    "proofs/weibull_direct_late": {
        "Theorem 1": (
            _in_lean(
                "late_shape_iff eq_ridge le_ridge one_top_followed "
                "top_is_best_followed hasDeriv_tiltMean best_iff_from_start "
                "best_iff_late",
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "third_tail third_bounded",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "late_look_start late_look_late look' late_look_share",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "late_steps_start late_steps_late steps",
                but=(
                    "the last digits of the bounds of ``q_3``, ``q_4``, "
                    "``q_5``: in Lean they are 1.9e-6, 2.7e-12, 5.4e-24"
                ),
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "late_upper_end late_lower_end_page late_lower_end_late",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "late_search_start late_search_late",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "late_search_start late_search_late",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "tilted_best_iff bounded_root_iff bounded_root_place "
                "slowBend_bounded OneLook.look steps",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "LateZeros.zeros_split LateZeros.zeros_best_iff",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "share_split LateShare.share_best_iff share_from_failures "
                "share_below_one",
                but=(
                    "(d): it rests on Theorem 5 of ``limited_share.rst``"
                ),
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "share_one_is_plain plain_is_top plain_is_no_top "
                "plain_likelihood plain_chance",
                but=(
                    "(b): it rests on Theorem 9 of ``counting_peaks.rst``"
                ),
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
                "slow weibull_regression_look weibull_aft_look offBy_series",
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
