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
    "Proofs That a Fit Has a Solution": {
        # (failures alone, where the fit is a mean and a spread)
        "Theorem 1": (
            _in_lean(
                "normal_failures_best lognormal_failures_best",
                of="Normal LogNormal",
            ),
        ),
    },
    "proofs/additive_distributional": {
        # (the page's section "More baselines")
        "Theorem A1": (_in_lean("additive_no_limit_more"),),
        "Theorem A2": (_in_lean("additive_no_limit_paired_gompertz"),),
    },
    "proofs/copulas": {
        # (its "Peaks", and how what Theorem 8 asks is shown)
        "Theorem 6": (_in_lean("CopulasSixPeaks.six_two_best averaged_fit"),),
        "Theorem 8": (
            _in_lean(
                "like_le_seen step_one step_one_seen step_one_none step_two "
                "step_two_any room_one room_two step_three"
            ),
        ),
    },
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
    "proofs/frailty": {
        # (its Corollary, and what puts the ceilings together)
        "Theorem 9": (
            _in_lean(
                "frailty_corollary frailty_ceiling "
                "FrailtyLevels.gamma_ceiling cox_ceiling regions_cover"
            ),
        ),
        "Theorem 9a": (_in_lean("inspected_cover regions_cover"),),
        "Theorem 10": (
            _in_lean(
                "heldSum_concave gamma_end_number lognormal_end_number "
                "regions_cover"
            ),
        ),
        "Theorem 19a": (_in_lean("inspected_near_none"),),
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
                "Plotting.line_best line_excess "
                "line_one_age rises_of_plot ray_best"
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
    "proofs/repair": {
        # (the page's text after it on a Rayleigh life)
        "Theorem 4": (
            _in_lean(
                "kijima_best_iff_rayleigh rayleigh_ties_best "
                "rayleigh_ties_none rayleigh_ties_equal"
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
        "Theorem 8": (
            _in_lean("normal_win_one_best", of="Normal"),
            _in_lean("lognormal_win_one_best", of="LogNormal"),
        ),
        # (and the check of a fit in hand that rests on it)
        "Theorem 8a": (
            _in_lean(
                "late_normal_beside late_lognormal_beside",
                of="Normal LogNormal",
            ),
        ),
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
                "LateGumbel.gumbel_best_iff gumbel_top_is_best gumbel_exists_start "
                ""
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
    "proofs/multistate": {
        # (what follows it, "what is proven of the fit")
        "Theorem 23": (
            _in_lean(
                "near_fit_concave near_fit_exact near_fit_running "
                "near_fit_verified",
                but="what rests on a computation: the integrals are taken by "
                "quadrature",
            ),
        ),
    },
    "proofs/solved_many_peaks": {
        # (that the package's own ceilings do what the theorem asks)
        "Theorem 1": (_in_lean("weib_package_serves"),),
    },
    "proofs/uniform_any": {
        # (failures at one age alone: "When all agree with one age")
        "Theorem 1": (_in_lean("failures_one_age_none"),),
        "Theorem 4": (_in_lean("one_age_windows_none"),),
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
        "Theorem 4": (
            _in_lean("look_error stop_bound"),
            _in_lean(
                "gumbel_stop_bound lev_stop_bound", of="Gumbel GumbelLEV"
            ),
        ),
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
                "FirstPageCeiling.fit_gap fit_gap_units slopes_in_units "
                "family_gap",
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
    "proofs/additive_distributional": {
        "Theorem A1": (
            _in_lean(
                "additive_no_limit",
            ),
        ),
        "Theorem A2": (
            _in_lean(
                "additive_no_limit_paired",
            ),
        ),
        "Lemma A1": (
            _in_lean(
                "additive_rising_after additive_rising_logConcave",
            ),
        ),
        "Theorem A3": (
            _in_lean(
                "additive_best_exists additive_gamma_best_exists",
            ),
        ),
        "Theorem A4": (
            _in_lean(
                "additive_best_in_groups",
            ),
        ),
        "Theorem A11": (
            _in_lean(
                "additive_no_limit_laws additive_no_limit_looked_more "
                "additive_no_limit_looked",
            ),
        ),
        "Theorem A5": (
            _in_lean(
                "additive_exponential_best_exists "
                "additive_rayleigh_best_iff line_top_is_best",
            ),
        ),
        "Lemma A2": (
            _in_lean(
                "lines_not_below lines_concave",
            ),
        ),
        "Theorem A12": (
            _in_lean(
                "additive_line_best_iff line_top_is_best line_best_same",
            ),
        ),
        "Theorem A13": (
            _in_lean(
                "additive_exponential_none_iff "
                "additive_exponential_best_if_watched "
                "additive_rayleigh_best_if line_best_is_member",
            ),
        ),
        "Theorem A14": (
            _in_lean(
                "line_gap",
            ),
        ),
        "Theorem A15": (
            _in_lean(
                "window_exponential_concave window_exponential_top",
            ),
        ),
        "Theorem A16": (
            _in_lean(
                "window_exponential_groups_iff "
                "window_exponential_groups_one",
            ),
        ),
        "Theorem A6": (
            _in_lean(
                "additive_ceiling AdditiveCeiling.ceiling_touches",
            ),
        ),
        "Theorem A7": (
            _in_lean(
                "additive_ceiling_box",
            ),
        ),
        "Theorem A8": (
            _in_lean(
                "additive_ceiling_left additive_ceiling_right_exp "
                "additive_ceiling_right",
            ),
        ),
        "Theorem A9": (
            _in_lean(
                "additive_peak_checked additive_peak_there",
            ),
        ),
        "Theorem A10": (
            _in_lean(
                "additive_one_peak_in_box",
            ),
        ),
        "Lemma E1": (
            _in_lean(
                "excess_rate_best",
            ),
        ),
        "Theorem E2": (
            _in_lean(
                "excess_settled excess_settled_all",
            ),
        ),
        "Theorem E3": (
            _in_lean(
                "excess_no_covariates excess_groups_iff",
            ),
        ),
        "Theorem E4": (
            _in_lean(
                "excess_separated",
            ),
        ),
        "Theorem E5": (
            _in_lean(
                "excess_over_concave excess_below_over excess_over_is_it "
                "excess_gap",
            ),
        ),
        "Theorem E6": (
            _in_lean(
                "excess_ceiling_range excess_ceiling_range_sum "
                "excess_limit_bound",
            ),
        ),
        "Theorem E7": (
            _in_lean(
                "excess_limits excess_best_if_above excess_none_if_below",
            ),
        ),
        "Theorem E8": (
            _in_lean(
                "excess_far_ceiling excess_far_below",
            ),
        ),
        "Theorem D1": (
            _in_lean(
                "spread_groups spread_groups_best_iff",
            ),
        ),
        "Theorem D2": (
            _in_lean(
                "spread_best_exists spread_one_peak",
            ),
        ),
        "Theorem D3": (
            _in_lean(
                "spread_no_limit",
            ),
        ),
        "Theorem D4": (
            _in_lean(
                "spread_ceiling",
            ),
        ),
        "Theorem D5": (
            _in_lean(
                "spread_ceiling_box",
            ),
        ),
        "Theorem D6": (
            _in_lean(
                "spread_normal_box spread_normal_curve",
            ),
        ),
        "Theorem L1": (
            _in_lean(
                "stress_ceiling stress_ceiling_held",
            ),
        ),
        "Theorem L2": (
            _in_lean(
                "stress_range stress_range_low stress_range_high",
            ),
        ),
        "Theorem L3": (
            _in_lean(
                "stress_best_from_ceilings",
            ),
        ),
        "Theorem L4": (
            _in_lean(
                "stress_best_from_data",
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
    "proofs/copulas": {
        "Lemma 1": (
            _in_lean(
                "clayton_density gumbel_density joe_density frank_density "
                "clayton_right_concave gumbel_right_concave "
                "joe_right_concave frank_right_concave",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "lemma2_seen lemma2_none clayton_runs gumbel_runs joe_runs "
                "frank_runs",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "lemma3_out lemma3_other out_bound",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "gauss_formula tied_limit apart_small cond_end "
                "cond_far_above cond_far_below ranges_apart gauss_touch",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "ruled_out gauss_end power_up power_down power_none "
                "zero_limit below_everywhere none_below gauss_none "
                "frank_two_none clayton_best_iff "
                "CopulasBest.gumbel_best_iff joe_best_iff frank_best_iff "
                "frank_two_best_iff gauss_best_iff",
                but=(
                    "(b): ``zero_limit``: for ``S = 0`` the limit is the "
                    "sum of the logs of the rows' own, by the weights; "
                    "those are in ``lemma2_seen``, ``lemma2_none`` and "
                    "``ranges_limit``. For the Gaussian this sum is not a "
                    "theorem; the paragraph on truncation: ``windows_up``, "
                    "``windows_none``, ``windows_best``, "
                    "``gauss_windows_up`` in ``CopulasWindows.lean`` say it "
                    "for one end, and ``gauss_windows_best``, "
                    "``frank_windows_best`` in ``CopulasWindowsTwo.lean`` "
                    "for the Gaussian and the Frank with their two ends"
                ),
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "amh_best",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "clayton_count gumbel_count joe_count frank_count "
                "frank_two_count amh_count gauss_count",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "gauss_two_peaks amh_peaks CopulasTwoBest.swap four_c_gauss "
                "four_c_frank_two four_c_frank four_c_clayton four_c_joe "
                "four_c_gumbel four_c_amh",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "copulas_cell copulas_slope",
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "copulas_log_integral",
            ),
        ),
        "Lemma 7": (
            _in_lean(
                "clayton_rises gumbel_rises joe_rises frank_rises "
                "gauss_below gauss_above amh_below amh_above",
            ),
        ),
        "Lemma 8": (
            _in_lean(
                "clayton_low clayton_high gumbel_low gumbel_high joe_low "
                "joe_high frank_low frank_high",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "copulas_ceiling",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "six",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "fit_convex seven_bowl seven_one",
            ),
        ),
        "Lemma 9": (
            _in_lean(
                "nine nine_page nine_full",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "CopulasCensored.logLik_concave eight",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "student_unbounded student_none student_none_opposite "
                "student_best student_or_gauss",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "student_limit",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "vine_best vine_best_iff vine_within",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "copulas_groups_best_iff copulas_groups_ceiling",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "frank_covariates gauss_covariates",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "CopulasSums.box_ceiling quadratic_ceiling",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "fourteen_clayton fourteen_gumbel fourteen_joe fourteen_amh "
                "fourteen_frank fourteen_gauss fourteen_one_turned "
                "CopulasJointLaws.normal_tame "
                "CopulasJointLaws.logistic_tame "
                "CopulasJointLaws.smallest_tame "
                "CopulasJointLaws.largest_tame",
            ),
        ),
    },
    "proofs/counting_peaks": {
        "Theorem 1": (
            _in_lean(
                "ridge_continuous isTop_iff isPeak_iff peaks_bijOn "
                "ridge_slopes flat_points_bijOn ridge_analytic "
                "level_or_peaks",
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "spread_grows",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "CountingPeaksKnown.known_strict gamma_known beta_known "
                "strict_unless_free linear_if_free level_example "
                "stat_oneWay",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "logistic_two_places",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "CountingPeaksWindowsBest.best_iff best_facts slope_below "
                "slope_above line_top CountingPeaksEnds.line_low weib_top "
                "weib_low weib_none weib_none_there ridge_facts "
                "CountingPeaksWindows.bend_eq",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "gompertz_count weibull_count weibull_late_count "
                "peaks_by_steps counted",
                but=(
                    "the script's arithmetic, and so the counts in the "
                    "table of examples"
                ),
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "zeros_integral peaks_simple",
                but=(
                    "the last remark there (Kronecker, Picard), which the "
                    "page quotes"
                ),
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "three_peaks exactly_three",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "many_peaks many_peaks_line many_peaks_lognormal "
                "strips_logistic strips_loglogistic strips_any_law",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "ridge_rises CountingPeaksRightEnd.slope_down "
                "CountingPeaksRightEnd.one_peak bend_bound",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "ridge_ceiling ridge_ceiling_near best_bends",
            ),
        ),
        "Theorem 10a": (
            _in_lean(
                "ceiling_over_strip gompertz_ceiling_over_strip",
            ),
        ),
        "Theorem 10b": (
            _in_lean(
                "ceiling_over_strip gompertz_ceiling_over_strip",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "ceiling_small_shapes lower_above slope_near0 value_near0 "
                "ceiling_from_worse_rows ceiling_large_shapes",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "gompertz_ceiling_steep_down",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "normal_ceiling_over_strip moments_ceiling",
                but=(
                    "a regression"
                ),
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "normal_ceiling_from_worse_rows "
                "normal_ceiling_small_spreads normal_drop "
                "normal_ceiling_large_spreads",
                but=(
                    "that chords find the highest of the sum in 15"
                ),
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "normal_ceiling_from_worse_rows "
                "normal_ceiling_small_spreads normal_drop "
                "normal_ceiling_large_spreads",
                but=(
                    "that chords find the highest of the sum in 15"
                ),
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "no_flat_large steep_in_the_end",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "no_flat_small small_end_iff",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "rate_near slope_in_range bend_in_range peaks_counted_page "
                "first_by_start first_by_rate peaks_from_zero",
                but=(
                    "the arithmetic of the program"
                ),
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "weibull_oneWay exponential_best_iff rayleigh_best_iff "
                "one_scale_iff",
            ),
        ),
    },
    "proofs/counts": {
        "Lemma 1": (
            _in_lean(
                "edges_best_iff law_edges_best_iff",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "climb_gathers CountsEdges.climb_converges",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "CountsVariances.var_le var_lt",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "poisson_all_zero geometric_all_zero poisson_none "
                "geometric_none poisson_one_best geometric_one_best",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "flat_negBin_none flat_betaGeo_none one_cut_negBin "
                "one_cut_betaGeo",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "negBin_none_certain negBin_best_iff",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "negBin_seen_iff",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "negBin_concave_at_size negBin_one_best_at_size",
            ),
        ),
        "Theorem 5a": (
            _in_lean(
                "negBin_one_peak covered_of_half",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "betaGeo_none_certain betaGeo_best_iff",
                but=(
                    "(b): the Geometric with ``p = 1`` and ``N_0``, "
                    "``N_1``, under which the data are impossible"
                ),
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "betaGeo_seen",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "betaGeo_concave_at_theta betaGeo_one_best_at_theta",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "stages_best_iff",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "two_stages_best",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "two_stages_concave two_stages_one_best",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "equal_stages_flat equal_stages_peak equal_stages_no_peak "
                "CountsTwoPeaks.two_peaks",
                but=(
                    "the two log-likelihoods of the example, -55.29 and "
                    "-53.31"
                ),
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "rounded_share rounded_lik",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "rounded_rayleigh_best_iff rounded_rayleigh_one_best",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "below_chord chord_ceiling",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "best_from_above",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "log_sum_bend log_integral_bend",
            ),
        ),
        "Theorem 15a": (
            _in_lean(
                "negBin_verified theta_convex best_mean_between "
                "best_mean_below best_mean_above size_convex "
                "below_nearBound nearBound_reached",
            ),
        ),
        "Theorem 15c": (
            _in_lean(
                "two_stages_ceiling two_stages_range two_stages_next_to_one",
            ),
        ),
        "Theorem 15b": (
            _in_lean(
                "betaGeo_ceiling betaGeo_theta_ceiling betaGeo_phi_ceiling "
                "betaGeo_row_bend betaGeo_best_below betaGeo_best_above "
                "betaGeo_near_late betaGeo_near_early",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "negBin_window_none",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "negBin_window_best_iff",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "negBin_window_two_convex negBin_shut_two_convex",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "negBin_window_ceiling_plane negBin_window_ceiling_edge_a "
                "negBin_window_ceiling_edge_q negBin_window_ceiling_ends "
                "negBin_window_ceiling_low",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "negBin_window_cover",
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "promotion_concave promotion_one_peak promotion_flat_best "
                "promotion_four_one_peak",
            ),
        ),
        "Theorem 22": (
            _in_lean(
                "promotion_gamma_exists promotion_lognormal_exists "
                "promotion_inverse_gaussian_exists "
                "promotion_rayleigh_exists",
            ),
        ),
        "Theorem 23": (
            _in_lean(
                "promotion_weibull_shape promotion_weibull_bound_one "
                "promotion_weibull_bound_two promotion_weibull_ends "
                "promotion_weibull_highest promotion_weibull_best "
                "promotion_weibull_none",
            ),
        ),
        "Theorem 24": (
            _in_lean(
                "promotion_weibull_chord promotion_weibull_cover "
                "promotion_weibull_edge_test",
            ),
        ),
        "Theorem 25": (
            _in_lean(
                "promotion_one_age",
            ),
        ),
        "Theorem 26": (
            _in_lean(
                "betaGeo_window_none",
            ),
        ),
        "Theorem 26a": (
            _in_lean(
                "betaGeo_looked_once",
            ),
        ),
        "Theorem 27": (
            _in_lean(
                "betaGeo_window_best_iff",
            ),
        ),
        "Theorem 28": (
            _in_lean(
                "betaGeo_logs_convex betaGeo_psi_convex betaGeo_G_convex "
                "betaGeo_pass_rises betaGeo_square_rises "
                "betaGeo_box_corners",
            ),
        ),
        "Theorem 29": (
            _in_lean(
                "betaGeo_ceiling_plane betaGeo_ceiling_edge_u "
                "betaGeo_ceiling_edge_v CountsBetaCeiling.tangent_below "
                "betaGeo_ceiling_ends betaGeo_ceiling_corner "
                "betaGeo_window_cover",
            ),
        ),
        "Theorem 30": (
            _in_lean(
                "odds_one_peak",
            ),
        ),
        "Theorem 31": (
            _in_lean(
                "odds_two_peaks",
            ),
        ),
    },
    "proofs/cox": {
        "Theorem 1": (
            _in_lean(
                "cox_concave cox_level_or_bends",
            ),
        ),
        "Lemma D": (
            _in_lean(
                "cox_variance",
            ),
        ),
        "Lemma E": (
            _in_lean(
                "cox_rises_or_falls",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "cox_best_answers",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "ties_efron_breslow ties_exact_kalbfleisch "
                "ties_exact_gives_breslow ties_four_units ties_two_units "
                "ties_none",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "fits_shared fits_by_cause fits_fine_gray "
                "fits_fine_gray_weights fits_gone_at_risk fits_matched_sets "
                "fits_set_without_control samples_case_cohort "
                "samples_outside_alone samples_aalen_root samples_aalen",
                but=(
                    "CoxAalen: that the equations are this slope is Theorem "
                    "22 of the page on the fits by other measures, which is "
                    "not used or shown here"
                ),
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "subcohort_answers subcohort_best_iff subcohort_ends "
                "subcohort_enough",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "penalised_some penalised_every_column penalised_unique "
                "penalised_twice penalised_twice_ridge "
                "penalised_more_than_one",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "ceiling_rows ceiling_ties ceiling_shared ceiling_subcohort",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "exact_fit_in_hand",
            ),
        ),
    },
    "proofs/degradation_joint": {
        "Lemma 1": (
            _in_lean(
                "least_on_closed least_on_open least_of_ways_out",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "exponentials_zeros",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "gamma_rho_hasDerivAt gamma_rho_slope_rises "
                "gamma_rho_slope_left gamma_rho_slope_right "
                "gamma_rho_convex gamma_rho_falls gamma_rho_stirling "
                "gamma_rho_ge gamma_rho_left",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "gamma_in_parts gamma_parts_nonneg",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "gamma_chance_small",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "DegradationGammaBest.gamma_best_iff "
                "gamma_no_limit_if_noise_free gamma_none_if_standstill "
                "gamma_plain_best_iff",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "gamma_plain_one_flat gamma_plain_one_peak "
                "DegradationGammaPeaks.gamma_two_peaks",
                but=(
                    "(b): the numbers of the page's own example, which are "
                    "a computation; those of Lean are other data, on which "
                    "two answers are the best"
                ),
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "DegradationClimb.gamma_climb_arrives "
                "DegradationClimb.climb_arrives",
                but=(
                    "the climb is in ``(log alpha, log beta)``"
                ),
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "gamma_plain_ceiling gamma_plain_entropy_pos",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "gamma_cover_whole gamma_entropy_floor gamma_cover_simplex "
                "gamma_cover_cost",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "gamma_cover_outside",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "gamma_zero_part_convex gamma_rest_convex "
                "gamma_zeros_triangle gamma_zeros_outside",
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "wiener_best_at_clock wiener_no_limit_if_exact",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "wiener_none_if_exact wiener_none_if_unbalanced "
                "wiener_best_if_balanced wiener_best_iff wiener_both_happen",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "wiener_one_peak wiener_peaks_le wiener_two_peaks "
                "wiener_two_best",
                but=(
                    "the page's number 21.8926, a computation: Lean says "
                    "that there is such a number between 12 and 60"
                ),
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "uPart_convex hPart_convex wiener_cover_simplex "
                "wiener_cover_outside",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "breaks_concave breaks_best_iff breaks_best_unique "
                "breaks_none_if_free breaks_exact_off_path "
                "breaks_censored_best_iff breaks_censored_unique "
                "breaks_slope_in_b breaks_two_rows breaks_never_single "
                "breaks_climb_arrives breaks_censored_climb_arrives "
                "climb_arrives_in breaks_ceiling",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "positive_none_if_path positive_best_inside "
                "positive_two_one_peak",
            ),
        ),
        "Theorem 26": (
            _in_lean(
                "positive_none_if_explained positive_no_limit_if_explained "
                "positive_none_if_turns positive_best_without_end "
                "positive_edges positive_side_best positive_best_iff "
                "positive_weibull_if_rises positive_loglogistic_if_rises "
                "positive_loglogistic_at_one positive_three_both_open "
                "endSlope_is positive_three_none "
                "positive_none_if_all_censored positive_two_climb_arrives "
                "positive_three_rule positive_three_rule_none",
                but=(
                    "the text under it: convergence: the climb is in ``(a, "
                    "c, b)`` with ``a + c φ = -b log α``, which is the "
                    "page's ``(-b log α₁, -b log α₂, b)`` but for a linear "
                    "change"
                ),
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "linear_path_best linear_path_only_iff linear_path_times "
                "powers_independent_iff",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "exp_path_best exp_path_peaks exp_path_two_best power_path",
                but=(
                    "the numbers of the example (1.0028 at 2.87, and the "
                    "peak at 0), which are a computation"
                ),
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "mm_path_best mm_path_none mm_path_peaks mm_path_peaks_pos "
                "offset_path_best offset_path_none offset_path_peaks",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "angle_exp_path angle_power_path angle_mm_path "
                "angle_offset_path angle_lipschitz least_squares_angle",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "reml_best reml_no_limit",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "joint_none_without_noise",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "joint_none_separated joint_none_one_law "
                "joint_two_stage_none_separated "
                "joint_two_stage_none_one_law",
            ),
        ),
        "Lemma 7": (
            _in_lean(
                "joint_life_le smooth_settles",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "joint_marker_held joint_best_held",
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "peak_seen_through_an_error",
            ),
        ),
        "Theorem 22": (
            _in_lean(
                "joint_none_last_failed",
            ),
        ),
        "Theorem 23": (
            _in_lean(
                "joint_none_ties",
            ),
        ),
        "Theorem 24": (
            _in_lean(
                "joint_threshold_never_out thresholdWay_held",
            ),
        ),
        "Theorem 25": (
            _in_lean(
                "joint_none_one_age",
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
                "gumbel_one_member gumbel_lev_one_member beta_variance_room "
                "gamma_one_member exponential_one_member "
                "rayleigh_one_member uniform_one_member beta_one_member "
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
    "proofs/equivalence_ageing": {
        "Lemma 1": (
            _in_lean(
                "two_clocks_density",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "two_clocks_best_iff",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "two_clocks_best_iff_exponential",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "two_clocks_best_iff_gamma",
            ),
        ),
        "Proposition 1": (
            _in_lean(
                "late_entry_no_limit late_entry_no_limit_gamma "
                "no_failure_no_best no_failure_no_best_gamma",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "two_clocks_exponential",
            ),
        ),
        "Theorem 4a": (
            _in_lean(
                "two_clocks_one_proportion",
            ),
        ),
        "Theorem 4b": (
            _in_lean(
                "two_clocks_two_best",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "two_clocks_same_clock_gamma two_clocks_one_peak_gamma",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "service_age_bends_up",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "service_density_highest service_density_highest_gamma",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "service_exponential",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "service_enough",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "service_far_right_apart service_far_right_often "
                "service_far_right_one service_far_left highest_bySpread "
                "highestGamma_bySpread",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "power_rate_best_iff power_rate_no_limit",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "two_clocks_climb_arrives service_climb_arrives "
                "climb_concave",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "equivalence_one_ceiling equivalence_pair_of_lines "
                "equivalence_one_ceiling_gamma",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "equivalence_range equivalence_range_exponential "
                "equivalence_range_pair equivalence_range_of_convex "
                "gamma_ceiling_bends_up",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "equivalence_cover_all equivalence_cover_best "
                "equivalence_cover_all_unseen equivalence_cover_best_unseen "
                "equivalence_cover_all_exponential "
                "equivalence_cover_best_exponential "
                "equivalence_cover_all_gamma equivalence_cover_best_gamma",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "late_entry_best_scale late_entry_rectangle "
                "late_entry_rectangle_known late_entry_known_line",
            ),
        ),
    },
    "proofs/frailty": {
        "Lemma 1": (
            _in_lean(
                "tails_of_moments gamma_tails lognormal_tails "
                "invGauss_tails stable_tails",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "frailty_none_if_separated",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "frailty_exists_best good_bounded gamma_best_bounded "
                "lognormal_best_bounded invGauss_best_bounded "
                "stable_best_bounded",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "gathered_bounded limit_system",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "FrailtyEnd.gamma_best FrailtyEnd.lognormal_best "
                "stable_best",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "frailty_unbounded",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "invGauss_best",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "frailty_one_group",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "gamma_strict lognormal_strict invGauss_strict "
                "frailty_one_best",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "gamma_inspected lognormal_inspected invGauss_inspected",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "gamma_climb lognormal_climb invGauss_climb",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "FrailtyLevels.gamma_split gammaC_concave gammaP_convex "
                "frailty_split",
            ),
        ),
        "Theorem 9a": (
            _in_lean(
                "frailty_split gamma_mixes lognormal_mixes invGauss_mixes "
                "concaveOn_gamma gamma_any_baseline",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "FrailtyNear.near_line near_falloff frailty_near",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "gamma_end gamma_end_sharp lognormal_end frailty_near_zero",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "coxP_concave coxSup_facts coxC_facts cox_forms_agree "
                "cox_best cox_none_if_separated",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "cox_near_zero cox_near_zero_convex",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "laplace_best best_exists_unique PL_along "
                "FrailtyLaplace.slope_along",
            ),
        ),
        "Theorem 13a": (
            _in_lean(
                "cox_none_if_separated cox_none_any_effects",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "any_number_of_peaks group_limit",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "inspected_none_if_separated inspected_exists_best "
                "gamma_inspected_best lognormal_inspected_best "
                "invGauss_inspected_best",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "gamma_inspected_all lognormal_inspected_all",
            ),
        ),
        "Theorem 17a": (
            _in_lean(
                "gamma_inspected_failures lognormal_inspected_failures",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "invGauss_inspected_all",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "gamma_taylor invGauss_taylor lognormal_taylor gamma_around "
                "invGauss_around normal_around",
            ),
        ),
        "Theorem 19a": (
            _in_lean(
                "gamma_taylor_near lognormal_taylor_near gamma_eighth "
                "gamma_strays normal_eighth normal_strays",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "lognormal_rule_exact",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "gamma_rule lognormal_rule ends_inspected tilt_le "
                "FrailtyRule.cut_off",
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "gamma_shifts invGauss_shifts",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "gamma_late_bounded invGauss_late_bounded",
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "gamma_late_best",
            ),
        ),
        "Theorem 22": (
            _in_lean(
                "gamma_every_late",
            ),
        ),
        "Theorem 23": (
            _in_lean(
                "ways_limit cone_forms ways_rays late_of_sum minkowski_weyl "
                "ways_sup grows_on_ray",
            ),
        ),
        "Theorem 24": (
            _in_lean(
                "incidence_limit",
            ),
        ),
    },
    "proofs/gamma_beta_gompertz": {
        "Lemma 8": (
            _in_lean(
                "gamma_one_peak_of_tilts gamma_strict_peak_of_tilts",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "tilted_small tilted_large gamma_one_peak tilted",
            ),
        ),
    },
    "proofs/gamma_direct": {
        "Lemma 1": (
            _in_lean(
                "GammaDirectSlopes.slope_one slope_two slope_three "
                "spread_slope_bounds running_slopes",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "gamma_failed_one_best gamma_failed_steps "
                "gamma_failed_ceiling",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "gamma_running_best_iff gamma_running_one_best "
                "GammaDirectBest.gamma_climb_arrives gamma_climb_squares",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "third_failed third_running_one third_running_two",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "gamma_one_look least_eigenvalue",
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "rTwo_rises rOne_rises rOne_le_rZero gamma_one_look_fewer",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "piece_products piece_heavy gauss_error sums_beyond "
                "sums_before beyond_off before_off",
                but=(
                    "(i): the twelve places and weights are taken as a rule "
                    "that is exact up to the degree 23 (``Rule``); that the "
                    "numbers in the program are such a rule is not shown"
                ),
            ),
        ),
        "Corollary 2": (
            _in_lean(
                "gamma_one_look_sums slopeLen_le half_by_sums rowR_off "
                "rZero_off rLast_off",
            ),
        ),
    },
    "proofs/general_prover": {
        "Lemma 3": (
            _in_lean(
                "exp_known log_known log1mexp_known softplus_known "
                "square_known GeneralProverFunctions.inverse_known "
                "power_known known₂_nothing logPhi_known expRatio_known "
                "log1pRatio_known logGamma_known rises_rows tame_rows "
                "log1mexp_falls softplus_rises logPhi_moves exp_ratio_moves "
                "log1p_ratio_moves gamma_moves power_range_zero "
                "power_range_one power_range_two power_piece_one "
                "power_piece_two share_between mills_fraction mills_near "
                "mills_moves phi_parts gamma_steps stirling_between "
                "exp_ratio_far exp_ratio_near log1p_ratio_far "
                "log1p_ratio_near both",
                but=(
                    "that a function meets the rules: the incomplete gamma "
                    "and beta functions; ``log Γ`` and ``log(1 + t) / t`` "
                    "on a range that reaches the end of their domain, or "
                    "infinity (no fit's search has a function of these "
                    "two); where the derivatives rise and fall: where ``log "
                    "Γ`` is lowest, used only for a range that reaches "
                    "across it (no fit has one)"
                ),
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "ranges_hold_value slope_there smooth_there slope_at_point",
                but=(
                    "the slopes: a slope along a parameter in which the box "
                    "has no width, where the range has one end only; the "
                    "second derivatives: where they are not"
                ),
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "smooth_there GeneralProverTame.tame_sum tame_mul "
                "tame_through tame_two tame_rows fine₂_both slopes_say "
                "slope_up GeneralProverRanges.slope_down",
                but=(
                    "(a): the second derivatives of a power whose base "
                    "reaches 0, with an exponent of at least 2, in the "
                    "turned parameters"
                ),
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "ranges_hold_value slope_ceiling second_ceiling "
                "bend_ceiling third_ceiling slopes_cut largest_bend",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "peak_gap peak_one GeneralProverPeak.peak_near peak_local "
                "peak_only_local peak_from_ranges falls_to_end",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "covered covered_outside closed_by_slope face_up face_down "
                "face_up_cut face_down_cut",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "proven_states higher_states only_one_states exists_states "
                "exists_continuous_states",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "no_level newton_holds at_most_one exactly_one all_found "
                "level_is_peak level_no_peak peak_is_level",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "peaks_less_pits",
                but=(
                    "more than one parameter: it needs the degree of "
                    "Brouwer, which Mathlib does not have. The code uses it "
                    "only as a check on a count, and no fit uses the count"
                ),
            ),
        ),
    },
    "proofs/larger_families": {
        "Lemma 1": (
            _in_lean(
                "families_place_concave gg_place_concave ew_place_concave "
                "gf_place_concave",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "families_three_points families_three_points_on "
                "families_three_points_of",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "families_between_shapes families_highest_of_lines "
                "families_cell families_cell_at_zero gg_rest_concave "
                "ew_rest_concave LargerFamiliesCells.top_concave "
                "families_cell_below families_cell_after "
                "families_cell_before families_cell_below_zero",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "gg_best_iff ew_best_iff gf_best_iff families_best_iff "
                "families_best_iff_limits",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "families_no_best_of_one_age families_best_of_one_age "
                "families_curve_of_one_age families_no_best_of_one_kind",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "families_no_best_one_sided families_below_level "
                "families_near_level families_best_iff_one_sided "
                "gg_best_iff_one_sided ew_best_iff_one_sided "
                "gf_best_iff_one_sided",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "ggamma_jointly_concave ggamma_constant_convex",
                but=(
                    "the formula ``c'' = 1 / k - ψ'(k + 1)``"
                ),
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "ggamma_top_bend log_gamma_rest",
                but=(
                    "the value at ``Q = 0`` itself (the formula divides by "
                    "``Q``). It is shown for all other ``Q`` up to 1 in "
                    "size, where the page has 1/4"
                ),
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "ggamma_tilted_highest ggamma_tilted_bend",
                but=(
                    "the series of ``g`` (its integral is what is used), "
                    "and that of ``c_w''`` in the sum"
                ),
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "families_range_bend",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "ggamma_near_normal range_row failure_row below_normal_cell",
            ),
        ),
        "Lemma 7": (
            _in_lean(
                "ggamma_held_fourth ggamma_fourth_right ggamma_fourth_left "
                "ggamma_fourth_about ggamma_fourth_after "
                "ggamma_fourth_before",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "ggamma_ceiling ggamma_exists",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "ggamma_small_below ggamma_none ggamma_small_below_pareto "
                "ggamma_none_pareto families_small_shapes "
                "families_small_enough",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "expow_small_below expow_none",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "genF_jointly_concave genF_logLik_tendsto twoTails_le "
                "twoTails_best_moves genF_eq_placed placed_eq_genF",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "beta4_no_limit_iff",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "expow_jointly_concave",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "expow_profile_bends expoweibull_second_core",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "expow_beyond expow_bars_concave",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "expow_ceiling expow_exists",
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
                "limited_share_gamma_best limited_share_beta_best "
                "gamma_all_ways_out beta_ways_out limited_share_gamma_iff "
                "limited_share_gamma_exists limited_share_beta_iff "
                "limited_share_beta_exists",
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
    "proofs/mixture_highest_peak": {
        "Theorem 1": (
            _in_lean(
                "age_near shape_limit",
                but=(
                    "(b): the 3.55 of the text, which is computed"
                ),
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "other_edges least_spread",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "better_mixtures equal_parts_no_peak equal_parts_peak",
                but=(
                    "first sentence: that both cases happen, which is "
                    "computed"
                ),
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "shares_of_steepest",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "shapes_with_running example_limit",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "box_height box_height_polygon point_height",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "no_peak_limits no_peak_slope no_peak_curve",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "no_peak_higher highest_peak finitely_many_steps "
                "aside_right one_size",
            ),
        ),
    },
    "proofs/multistate": {
        "Lemma 1": (
            _in_lean(
                "multistate_window_mean multistate_window_variance",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "multistate_shares_best multistate_shares_difference "
                "multistate_shares_product",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "causes_constant_best_iff causes_one_zero_slope",
                but=(
                    "after it: the climb; that a late entry is counted from "
                    "the entry; that the Rayleigh is the Exponential in the "
                    "squares of the ages"
                ),
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "causes_ceiling",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "causes_covariates_concave",
                but=(
                    "the remark that it is false with a way out not known"
                ),
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "causes_covariates_best_iff",
                but=(
                    "the climb; that the code's linear programme finds the "
                    "direction"
                ),
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "visits_final_best_iff visits_final_unseen_zero "
                "visits_final_free",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "visits_shares_ceiling",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "visits_no_return_best_exists",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "records_none_first_visits "
                "records_none_first_visits_covariates chance_faster "
                "exists_faster",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "two_way_share_concave two_way_tops_joined "
                "two_way_one_length",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "two_way_best_iff two_way_best_of_shortest "
                "two_way_odds_one_length two_way_none_same_end",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "two_way_many_peaks two_way_two_best",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "two_way_ceiling_range two_way_ceiling_above "
                "two_way_ceiling_below",
                but=(
                    "rounding, and the search for the highest point in the "
                    "share"
                ),
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "two_way_none",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "illness_best_exists illness_two_best",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "illness_box_near illness_box_sizes",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "illness_box_one illness_box_second illness_box_last "
                "illness_box_rate illness_box_density "
                "illness_box_density_split illness_box_density_far",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "intervals_split intervals_best_exists intervals_one_peak "
                "intervals_two_best intervals_box_near intervals_box_any",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "reached_concave reached_best_exists reached_only_best",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "causes_best_of_alone lik_le_alone lik_lawsAt_continuous",
                but=(
                    "windows without an end (the package refuses them, and "
                    "the page's proof asks for an end too)"
                ),
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "causes_none_one_age gathering_none_one_age "
                "causes_none_after_look gathering_none_after_look "
                "causes_none_flat causes_none_at_once laws_none_at_once",
                but=(
                    "part 1: the Beta, the Beta4 and the Uniform (see "
                    "below); part 2: as part 1"
                ),
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "ratio_held_concave ratio_held_one_peak window_concave",
            ),
        ),
        "Theorem 22": (
            _in_lean(
                "ratio_range_places ratio_range_concave ratio_range_above "
                "ratio_range_multiplier",
            ),
        ),
        "Theorem 23": (
            _in_lean(
                "near_fit_window near_fit_inequality "
                "MultistateNearFit.window_bend",
                but=(
                    "that the four integrals of the number are finite is "
                    "asked for"
                ),
            ),
        ),
        "Theorem 24": (
            _in_lean(
                "hidden_states_renamed hidden_states_every_peak_twice "
                "hidden_states_every_strict_peak_twice",
            ),
        ),
        "Theorem 25": (
            _in_lean(
                "causes_none_stretched looked_once_none looked_once_best "
                "looked_once_many moves_reach one_window_none",
                but=(
                    "part 2: laws whose support starts at an age that the "
                    "move changes (an offset), and laws with a density of 0 "
                    "in the middle of their support; part 3: as part 2"
                ),
            ),
        ),
        "Theorem 26": (
            _in_lean(
                "causes_none_last_window gathering_none_last_window",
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
                "ceiling log_ceiling gain_le_of_points exists_gain_ge "
                "best_iff_gain",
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
                "NonparametricFourPieces.two_peaks",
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
                "NormalDirectLaw.normal_up_to",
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
    "proofs/offset_bounds": {
        "Proposition 1": (
            _in_lean(
                "offset_bound_between offset_bound_between_far",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "floor_at_offset",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "floor_on_cell",
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "far_shape_held far_location_held far_both_rise",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "near_time_held near_time_number",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "pair_slopes pair_bends pair_bends_nonneg pair_mean_slope "
                "pair_bend_mean pair_ways_z pair_ways_D pair_between "
                "pair_close",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "path_to_end",
            ),
        ),
        "Proposition 2": (
            _in_lean(
                "far_end_no_bound far_end_value far_end_std "
                "far_end_quantile",
            ),
        ),
    },
    "proofs/offsets_mixtures": {
        "Theorem 1": (
            _in_lean(
                "offset_held running_before_offset known_ratio_concave",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "exponential_offset_one_peak rayleigh_offset_one_peak "
                "exponential_offset_first exponential_offset_peaks "
                "exponential_offset_level exponential_offset_lower "
                "gompertz_offset_first gompertz_offset_peaks "
                "gompertz_offset_level gompertz_offset_lower",
            ),
        ),
        "Theorem 2a": (
            _in_lean(
                "offset_edge_gap exponential_edge_gap rayleigh_edge_gap",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "inverse_held_best inverse_offset_profile "
                "inverse_offset_no_limit inverse_offset_best_iff",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "inverse_offset_slope inverse_offset_second_slope "
                "inverse_offset_falls_at_end inverse_offset_cell "
                "inverse_offset_gap",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "offset_no_upper_limit offset_no_best_answer",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "running_offset_many_peaks",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "lognormal_offset_many_peaks",
            ),
        ),
        "Theorem 7a": (
            _in_lean(
                "weibull_offset_many_peaks loglogistic_offset_many_peaks",
            ),
        ),
        "Theorem 7b": (
            _in_lean(
                "three_finitely_many_peaks three_smooth "
                "gamma_finitely_many_peaks inverse_finitely_many_peaks",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "cell_theorem slope_on_cell above_middle",
                but=(
                    "the numbers ``m, k, B1, B2`` for given data are "
                    "computed. Not in Lean, and not computation: that the "
                    "second slope of a row's log chance is monotone in "
                    "``z`` or a product of two monotone factors, from which "
                    "its range on a cell is taken"
                ),
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "passed_unit passed_unit_rises",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "corner_rises",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "every_peak_of_the_likelihood corner_end every_peak_known "
                "below_highest_peak",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "mixture_ceiling rate_mixture_ceiling best_mixture_exists "
                "rate_best_mixture_exists",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "exponential_mixture_many_peaks rayleigh_mixture_many_peaks "
                "geometric_mixture_many_peaks",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "mixture_no_upper_limit mixture_no_best",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "pairs_many_peaks",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "peak_beside_fit along_two",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "cured_best_exists cured_exponential_best_exists "
                "cured_gamma_best_exists cured_no_limit "
                "cured_gamma_no_limit",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "share_all_failed mixture_share_below_one cured_all_failed "
                "cured_share_below_one gamma_share_below_one share_ceiling "
                "upper_concave mixture_share_one_best lognormal_share_one "
                "gamma_share_one exponential_share_one",
            ),
        ),
    },
    "proofs/quick_shapes": {
        "Theorem 1": (
            _in_lean(
                "families_alive_le families_failed_le families_alive_end "
                "families_failed_end",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "families_in_parts families_alive_lt families_failed_lt "
                "ggamma_small_part expow_small_part",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "ggamma_end_at_power ggamma_end_at_pareto "
                "expow_end_at_power families_end_at_power families_end_near "
                "QuickShapesEnds.power_line",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "families_quantile_lt families_quantile_gt "
                "families_quantile",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "families_no_gap families_no_gap_quantile ggamma_end_no_gap "
                "ggamma_end_no_gap_pareto expow_end_no_gap",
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
        "Theorem 4": (
            _in_lean(
                "recurrent_invGauss_iff",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "recurrent_late_highest recurrent_late_none",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "recurrent_strictly_concave recurrent_one_peak",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "recurrent_two_peaks_process recurrent_two_peaks_cox "
                "recurrent_two_peaks_rates",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "recurrent_climb_converges recurrent_climb_held",
                but=(
                    "first half: a baseline of jumps"
                ),
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "recurrent_gamma_adds recurrent_gamma_J "
                "recurrent_gamma_J_slope recurrent_gamma_J_parts",
                but=(
                    "the slope at ``θ = 0`` itself: its formula is "
                    "``gammaJ'_zero``, but that it is the one-sided slope "
                    "there is not said. \"Falls\" and \"rises\" are proved as "
                    "\"does not rise\" and \"does not fall\""
                ),
            ),
        ),
        "Lemma 7": (
            _in_lean(
                "recurrent_lognormal_heat recurrent_lognormal_second_ge "
                "recurrent_lognormal_near_zero recurrent_invGauss_near_zero",
                but=(
                    "(a): the integral in closed form; that ``J`` has a "
                    "slope is not needed. Brascamp and Lieb's inequality is "
                    "proved for this use, by parts; (b): the equation of "
                    "the best ``B``, below the lemma"
                ),
            ),
        ),
        "Lemma 8": (
            _in_lean(
                "recurrent_gamma_second recurrent_lognormal_second",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "recurrent_ceiling_of_slopes recurrent_ceiling "
                "recurrent_has_slope recurrent_ceiling_plane_of_slopes "
                "recurrent_ceiling_plane recurrent_jointly_concave",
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
                "recurrent_probabilities_one_peak "
                "recurrent_two_peaks_probabilities",
                but=(
                    "second half: other data than the page's"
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
        "Theorem 16": (
            _in_lean(
                "recurrent_near recurrent_gamma_tame "
                "recurrent_lognormal_tame",
                but=(
                    "the bound on ``W`` from the jumps' block, below Lemma "
                    "8; \"The end\""
                ),
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "recurrent_spline_concave recurrent_spline_ceiling "
                "recurrent_spline_ceiling_plane",
                but=(
                    "the paragraph after it, on fits with a best answer"
                ),
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "recurrent_nested_best recurrent_nested_large",
            ),
        ),
        "Lemma 9": (
            _in_lean(
                "recurrent_nested_between_convex recurrent_nested_between "
                "gammaC_chord digamma_hasDerivAt",
                but=(
                    "the integral for ``F' - 1 / a``: it is a series there, "
                    "from which it falls"
                ),
            ),
        ),
        "Lemma 10": (
            _in_lean(
                "recurrent_nested_next recurrent_nested_kappa",
            ),
        ),
        "Theorem 25": (
            _in_lean(
                "recurrent_nested_cover recurrent_nested_cell "
                "recurrent_nested_settled recurrent_nested_tails",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "recurrent_cluster_best",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "recurrent_least_reached recurrent_least_pos "
                "recurrent_ends_ceiling recurrent_ends_gamma_iff "
                "recurrent_below_limit",
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "recurrent_ends_lognormal_iff",
            ),
        ),
        "Theorem 22": (
            _in_lean(
                "recurrent_skewed_best RecurrentFrailtySkew.central_three",
                but=(
                    "the size of ``L - B`` next to ``B``; that the third "
                    "central moment is ``-2 zeta(3)`` (that it is below 0 "
                    "is proved)"
                ),
            ),
        ),
        "Theorem 23": (
            _in_lean(
                "recurrent_joint_iff",
            ),
        ),
        "Theorem 24": (
            _in_lean(
                "recurrent_joint_above recurrent_joint_best",
            ),
        ),
        "Theorem 26": (
            _in_lean(
                "recurrent_many_peaks_process recurrent_many_peaks_cox "
                "recurrent_many_peaks_rates "
                "recurrent_many_peaks_probabilities",
            ),
        ),
        "Theorem 27": (
            _in_lean(
                "recurrent_peaks_ceiling countChain_chain slopes_plane "
                "strict_peaks_in_the_plane strict_of_peak",
                but=(
                    "khovanskii's theorem, which the page quotes: it is not "
                    "proven, but a hypothesis with a name and its number "
                    "(``KhovanskiiNumber``), for two equations in the "
                    "plane. No code uses Theorem 27"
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
                "RegressionsBest.line_concave line_strictConcave "
                "line_one_best line_flat_best model_one_best "
                "model_flat_best",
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
        "Lemma 5": (
            _in_lean(
                "ceiling_above RegressionsCeiling.ceiling_touches "
                "range_ceiling_odds range_ceiling_haz",
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "cell_square RegressionsCeiling.cell_ceiling cell_at_zero "
                "cell_held",
            ),
        ),
        "Lemma 7": (
            _in_lean(
                "conj_slope_bend bend_haz bend_odds bend_risesThenFalls "
                "gbar_of_ends bend_by_slope slopes_haz slopes_odds",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "wedge_ceiling",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "cover_within cover_exists",
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "numbers_haz_normal numbers_haz_logistic numbers_haz_max "
                "numbers_odds_normal numbers_odds_min numbers_odds_max "
                "table_cell",
                but=(
                    "the table: the bounds ``M`` of the fourth derivatives; "
                    "the rounding of the table's own numbers"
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
    "proofs/repair": {
        "Lemma 1": (
            _in_lean(
                "repair_age_kijimaI repair_age_kijimaII repair_age_ara "
                "repair_age_first strictMonoOn repair_age_slopes",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "group_le_zero group_le_term group_eq_term "
                "scaled_le_profile RepairProfile.scaled_best same_peaks "
                "same_peaks_plain",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "profile_slope profile_strictConcave",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "repair_g1_best repair_g1_unique repair_g1_no_other_peak "
                "repair_g1_no_other_flat repair_g1_lives repair_g1_held "
                "repair_g1_held_no_other_peak repair_g1_held_no_other_flat",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "repair_g1_ceiling repair_g1_held_ceiling",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "repair_ara_weibull repair_ara_rayleigh",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "RepairKijima.edge_has_best edge_bounded "
                "logLik_tendsto_edge old_upper_limit edge_height_kijimaI",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "repair_kijima_weibull",
            ),
        ),
        "Theorem 5": (
            _in_lean(
                "repair_once_weibull once_perfect once_none",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "logLik_exponential repair_exponential "
                "exponential_every_repair exponential_height",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "repair_one_age_lives",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "repair_old_logNormal repair_old_logLogistic "
                "repair_old_one_item repair_old_none",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "slope_at_one best_shape_one repair_two_peaks_ara "
                "repair_two_peaks_kijima repair_two_peaks_once "
                "repair_two_peaks_data",
                but=(
                    "the table of published data, whose numbers are a "
                    "program's, and the formula for the slope at ``q = 0`` "
                    "above it"
                ),
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "rayleigh_slope_once zero_slope_rayleigh repair_one_peak",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "repair_valleys",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "repair_envelope profile_slope_repair",
            ),
        ),
        "Lemma 6": (
            _in_lean(
                "repair_mean_falls_age repair_mean_falls_shape "
                "repair_chance_falls repair_ratio_rises_age "
                "repair_ratio_falls_shape repair_mass_falls_shape "
                "repair_mass_rises_age repair_mass_falls_age "
                "repair_ages_rise",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "mean_le_of_bounds mean_ge_of_bounds cell_weight cell_log "
                "cell_growth cell_growth_ratio first_cell_low "
                "first_cell_high cell_failure meanLog_eq meanGrowth_eq "
                "cell_shape cell_rises cell_falls RepairCells.cell_ceiling "
                "cell_rises_ties cell_falls_ties cell_ceiling_ties "
                "cells_ceiling",
                but=(
                    "(1): that the two means are means of the rows' own, "
                    "where a failure is tied (its row has the weight 0)"
                ),
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "repair_tail_ceiling lam_first lam_later",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "repair_tail_way edge_height",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "repair_tail_rayleigh",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "repair_two_together tail_of_falls tail_of_rises "
                "repair_two_together_ties repair_rises_none "
                "repair_rises_none_ties repair_falls_best "
                "repair_falls_best_rayleigh",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "repair_ari repair_ari_plain repair_ari_constant "
                "repair_ari_two_peaks",
                but=(
                    "a failure at age 0 under CoxLewis"
                ),
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "repair_boxes repair_boxes_ari repair_boxes_age "
                "outside_large_power outside_large_cox outside_small_power "
                "outside_small_cox outside_coefficient "
                "outside_coefficient_below outside_large_shape "
                "outside_small_shape",
                but=(
                    "that the ranges of the search hold every value: "
                    "Theorem 5 (a) of the page on the general prover"
                ),
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "repair_peaks_bounded agesChain_chain slopes_flat "
                "polyIn_tops peaks_to_solutions peaks_in_the_plane",
                but=(
                    "khovanskii's theorem, which the page quotes: it is not "
                    "proven, but a hypothesis with a name (``Khovanskii``, "
                    "RepairPfaff), for two equations in the plane and "
                    "without its number. No code uses Theorem 19"
                ),
            ),
        ),
    },
    "proofs/solved_gompertz": {
        "Lemma 1": (
            _in_lean(
                "gomp_strict gomp_bends_down gomp_near_tangent gomp_ceiling "
                "gomp_rate_between gomp_numbers_near_tangent "
                "gomp_limit_at_zero gomp_limit_not_above "
                "gomp_rate_zero_ceiling gomp_slope_at_zero limit_facts "
                "gomp_row_bend_least gomp_better_rate_adds gomp_steps_gain "
                "gomp_adds_above",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "down_above shown_above down_tends down_at_least",
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "gomp_solved gomp_right SolvedGompertzRight.gomp_ends "
                "few_serve least_serves gomp_bounded "
                "gomp_second_order_serves limit_facts line_method_right "
                "line_method_ends",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "gomp_looks gomp_looks_peaks halved_looks "
                "halved_looks_peaks line_best_shape_left "
                "gomp_left_near_best gomp_tops gomp_newton off_by_slope "
                "newton_arrives same_height",
                but=(
                    "where the best shape is: with the package's own "
                    "ceilings it needs ``L > B^∞``, as on the first page"
                ),
            ),
        ),
    },
    "proofs/solved_many_peaks": {
        "Lemma 1": (
            _in_lean(
                "highest_near_tangent ceiling_second_order rate_between "
                "line_near_tangent",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "numbers_near_tangent SolvedManyPeaksCeiling.ceiling_at",
            ),
        ),
        "Lemma 3": (
            _in_lean(
                "SolvedManyPeaksZero.limit_at_zero limit_formula "
                "limit_not_above weib_limit_facts rate_zero_ceiling "
                "SolvedManyPeaksZero.slope_at_zero",
            ),
        ),
        "Lemma 4": (
            _in_lean(
                "row_bend_eq row_bend_least better_rate_adds steps_gain "
                "rows_steps_gain adds_above",
            ),
        ),
        "Lemma 5": (
            _in_lean(
                "lower_above lower_tends upper_above upper_tends",
                but=(
                    "see \"The ceilings\" below"
                ),
            ),
        ),
        "Theorem 1": (
            _in_lean(
                "weibull_solved weibull_ends weibull_right weibull_bounded "
                "second_order_serves weib_limit_facts weibull_best_found "
                "method_ends method_right curve_bounded line_right_and_ends "
                "line_ceilings",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "halved_looks weibull_looks halved_looks_peaks "
                "weibull_looks_peaks no_number_of_looks level_tops "
                "SolvedManyPeaksMany.one_top looks_at_least",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "best_shape_left left_near_best left_near_one_best "
                "weibull_left_near_best SolvedManyPeaksMoved.ends_there "
                "left_closes_in weibull_tops off_by_slope weibull_newton "
                "newton_arrives same_height",
                but=(
                    "(a): with ceilings other than those of Lemma 1, see "
                    "below"
                ),
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "dropped_below many_peaks all_peaks settled_in_the_end "
                "settled_near ranges_shrink "
                "SolvedManyPeaksRanges.second_near third_near first_near "
                "tested_first never_settled never_settled_at_zero "
                "no_end_if_explained small_end_iff",
                but=(
                    "(b): the second and the third kind are shown for "
                    "ranges near enough to the true ones, and the tests of "
                    "the first for the true slopes; that outward rounding "
                    "is near enough is not said"
                ),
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
                "near_zero_never_there ratio_no_best_of_flat ratio_touch "
                "ratio_no_best_early ratio_no_upper_limit_at_ends",
            ),
        ),
        "Theorem 9a": (
            _in_lean(
                "every_family_two_peaks",
            ),
        ),
        "Theorem 10": (
            _in_lean(
                "logistic_many_peaks logistic_two_highest",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "TruncatedClimb.climb_to_best climb_from_anywhere",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "ceilings_prove_fit ceilings_prove_none",
                but=(
                    "part: that what the page writes down for a box, for "
                    "steep members and for the tails are ceilings. The "
                    "numbers, and the digits that the special functions are "
                    "off by, are the program's"
                ),
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "gamma_beta_limits gamma_beta_one_time gamma_beta_touch "
                "gamma_beta_flat gamma_beta_four_things "
                "gamma_beta_known_unwindowed gamma_beta_known_from_start "
                "gamma_beta_known_to_end gamma_beta_known_concave "
                "gamma_beta_known_best_iff",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "inverse_limits inverse_one_time inverse_touch "
                "TruncatedKnownOther.inverse_known",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "saunders_limits saunders_window_one_time "
                "saunders_window_touch",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "gompertz_limits gompertz_best_of_open_row "
                "gompertz_window_one_time gompertz_window_touch "
                "gompertz_open_windows",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "tilt_row_below_plane tilt_below_corner "
                "saunders_row_below_plane saunders_below_corner",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "ceilings_prove_other_fits",
                but=(
                    "part: as Theorem 12; that the planes of the triangles "
                    "are ceilings is Theorem 17. The numbers are the "
                    "program's"
                ),
            ),
        ),
        "Lemma E1": (
            _in_lean(
                "climb_end weibull_keeps weibull_range_keeps "
                "lognormal_known_keeps lognormal_range_keeps "
                "lognormal_running_keeps shut_window_keeps open_right "
                "open_left",
            ),
        ),
        "Lemma E2": (
            _in_lean(
                "slope_at_top no_highest_point",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "best_beside_fall best_beside_rise best_beside_flat "
                "best_beside_flat_square",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "TruncatedBestLate.late_best_iff forward_flat_best "
                "known_from_start_iff early_best_iff lev_best_iff "
                "gumbel_exists_late gumbel_exists_start gumbel_top_is_best",
            ),
        ),
        "Theorem 7a": (
            _in_lean(
                "logistic_best_iff_page loglogistic_best_iff_page "
                "logistic_top_best loglogistic_top_best",
            ),
        ),
        "Theorem 7b": (
            _in_lean(
                "logistic_beyond largest_beyond",
            ),
        ),
        "Theorem 7c": (
            _in_lean(
                "compare_iff",
            ),
        ),
        "Theorem 7d": (
            _in_lean(
                "tie_never tie_above tie_below",
            ),
        ),
        "Theorem 7e": (
            _in_lean(
                "logistic_two_peaks",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "normal_windows_one normal_windows_open "
                "normal_windows_best_iff normal_windows_best_iff_at "
                "limits_are_tilts tilt_reached balance",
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
                "ellipsoid_moves ellipsoid_ends zeta_bend "
                "TruncatedRegressionsNear.log_bend varIn_falls",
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
                "smallest_parts start_least exponential_slope normal_slopes "
                "normal_means_fall means_finite ran_on_slopes",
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
                "TruncatedRegressionsClimb.one_peak",
            ),
        ),
        "Corollary 13": (
            _in_lean(
                "one_peak_held",
            ),
        ),
        "Theorem 11": (
            _in_lean(
                "TruncatedRegressionsLateBest.late_best_iff "
                "late_edge_is_the_limit exponential_late_best_iff "
                "normal_edge_best_iff edge_is_the_limit "
                "edgeRise_is_the_slope",
            ),
        ),
        "Theorem 12": (
            _in_lean(
                "more_peaks more_peaks_three_laws",
                but=(
                    "the page's own data (failures at known ages through "
                    "windows)"
                ),
            ),
        ),
        "Theorem 13": (
            _in_lean(
                "climb_to_best_of_three "
                "TruncatedRegressionsClimb.climb_arrives late_climb_arrives "
                "normal_climb_arrives",
            ),
        ),
        "Theorem 14": (
            _in_lean(
                "ph_best_of_no_way",
            ),
        ),
        "Corollary 4": (
            _in_lean(
                "ph_best_iff_one_from_start",
                but=(
                    "a range from an age after the start in its place: that "
                    "is ``ph_best_of_no_way``"
                ),
            ),
        ),
        "Corollary 5": (
            _in_lean(
                "flat_way_of_groups",
            ),
        ),
        "Theorem 15": (
            _in_lean(
                "edge_strictly_concave edge_one_best "
                "ph_best_iff_reaches_edge ph_best_of_rises "
                "edge_falls_yet_best",
            ),
        ),
        "Theorem 16": (
            _in_lean(
                "ph_best_of_no_way",
            ),
        ),
        "Corollary 6": (
            _in_lean(
                "groups_best_iff_no_rule",
            ),
        ),
        "Theorem 17": (
            _in_lean(
                "shapeBest_highest groups_best_iff shapeBest_groups",
            ),
        ),
        "Corollary 7": (
            _in_lean(
                "right_only_best right_only_not_needed",
            ),
        ),
        "Corollary 8": (
            _in_lean(
                "best_at_shape_iff",
            ),
        ),
        "Lemma 20": (
            _in_lean(
                "way_behind",
            ),
        ),
        "Theorem 18": (
            _in_lean(
                "way_is_limit runs_off_to_a_way "
                "ph_best_iff_reaches_every_limit finitely_many_ways",
            ),
        ),
        "Corollary 9": (
            _in_lean(
                "groups_best_iff_any curveAt_falls shapeBest_to_zero "
                "curveAt_continuous curveAt_highest late_groups_best_iff",
            ),
        ),
        "Corollary 10": (
            _in_lean(
                "line_no_rare_way line_best_iff_no_rule line_rare_limits "
                "TruncatedRegressionsLine.line_best_iff line_best_of_next "
                "line_best_of_all_rare line_sign_not_needed",
            ),
        ),
        "Corollary 11": (
            _in_lean(
                "none_if_rule_loose rule_no_windows_none "
                "rule_tight_never_single rule_tight_example rule_yet_best "
                "rule_yet_best_covariate",
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "logistic_limits_reached logistic_runs_off "
                "logistic_best_iff_reaches",
            ),
        ),
        "Theorem 20": (
            _in_lean(
                "normal_limits_reached normal_runs_off "
                "normal_best_iff_reaches",
            ),
        ),
        "Corollary 12": (
            _in_lean(
                "takeover_lognormal_none takeover_loglogistic_none "
                "takeover_data",
            ),
        ),
        "Theorem 21": (
            _in_lean(
                "group_peaks bump_flat bump_line bump_up",
            ),
        ),
        "Lemma 21": (
            _in_lean(
                "corners_enough corner_vectors corner_vectors_cone "
                "rare_corners_enough flat_corners_enough "
                "steep_corners_enough tail_corners_enough "
                "logistic_rule_corners_enough normal_rule_corners_enough",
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
    "proofs/weibull_direct_any": {
        "Theorem 1": (
            _in_lean(
                "weibullAny_near_enough",
            ),
        ),
        "Lemma 1": (
            _in_lean(
                "weibullAny_stretch",
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "weibullAny_chance_slopes",
            ),
        ),
        "Theorem 2": (
            _in_lean(
                "weibullAny_third weibullAny_look",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "weibullAny_passes",
            ),
        ),
        "Theorem 4": (
            _in_lean(
                "weibullAny_search_right weibullAny_frame_right "
                "weibullAny_search_ends weibullAny_frame_ends",
                but=(
                    "right: that the peaks are found only to within the "
                    "error of the steps; the end: that the ceilings of "
                    "Theorem 10 of ``counting_peaks.rst`` are that near, "
                    "and how the two signs are shown: Lean takes the signs "
                    "themselves"
                ),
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
                "late_steps_start late_steps_late OneLook.steps",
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
                "late_search_start late_search_late hunt_width",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "tilted_best_iff bounded_root_iff bounded_root_place "
                "slowBend_bounded OneLook.look OneLook.steps",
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
                "share_below_one share_one_iff share_less",
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "share_one_is_plain plain_is_top plain_is_no_top "
                "plain_likelihood plain_chance one_share_peak plain_exists "
                "below_one",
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
        "proofs/recurrent_frailty: Theorem 27",
        "proofs/repair: Theorem 19",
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
