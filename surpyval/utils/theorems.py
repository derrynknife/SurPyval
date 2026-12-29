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
    "proofs/direct_lr_bounds": "1-4; Lemma 1-3",
    "proofs/direct_method_its_cost": "1-5",
    "proofs/direct_moments_and_spacings": "1-8; Lemma 1-5",
    "proofs/equivalence_ageing": "1-14, 4a, 4b; Lemma 1-3; Proposition 1",
    "proofs/frailty": "1-22, 9a, 13a, 17a, 19a; Lemma 1-6",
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
    "proofs/offset_bounds": "1-3; Lemma 1; Proposition 1",
    "proofs/offsets_mixtures": "1-18, 2a, 7a, 7b",
    "proofs/other_measures": "1-33; Lemma A, B, C, D",
    "proofs/ph_one_curve": (
        "1-10, 2a, 5a, 6a, 7a, 7b, 8a; Lemma 1-3; Corollary 1, 1a, 2"
    ),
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
    "proofs/aalen_weights": {
        "Theorem 2": (
            _in_lean(
                "aalen_alone aalen_last_of_its_kind aalen_all_of_a_kind "
                "aalen_equal_group aalen_two_alike aalen_group",
            ),
        ),
        "Theorem 3": (
            _in_lean(
                "aalen_mean",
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
                "gumbel_one_member gumbel_lev_one_member",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "sample_moments_bound",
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
                "log_setLik_concave no_lower_peak same_chances "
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
        "Theorem 9": (
            _in_lean(
                "exists_windowBest level_compact",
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
                "exists_panelBest panel_no_lower_peak zero_panelBest",
                but=(
                    "that with no events 0 is the only best one, up to the "
                    "last inspection"
                ),
            ),
        ),
        "Theorem 19": (
            _in_lean(
                "panel_ceiling panel_best_of_gain",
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
        "Theorem 33": (
            _in_lean(
                "nelson_aalen_balance",
            ),
        ),
        "Theorem 34": (
            _in_lean(
                "nelson_aalen_poisson poisson_shares",
                but=(
                    "a cumulative hazard that is not finite"
                ),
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
    "proofs/regressions": {
        "Theorem 1": (
            _in_lean(
                "line_best_iff model_best_iff",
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
                but=(
                    "(R) is not needed"
                ),
            ),
        ),
        "Corollary 1": (
            _in_lean(
                "looked_groups looked_groups_terms",
                but=(
                    "the table of examples after it"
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
                "held_strictConcave held_best_iff held_climb "
                "held_model_best_iff held_model_climb",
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
                    "a coefficient held at a value (the page: it multiplies "
                    "each unit's age by a known number)"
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
                    "its own window (`Row.Clear`): that window has no "
                    "length there, and the density has no value. Theorems "
                    "1, 4 and 5 leave this case out too"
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
                "one_age_no_limit one_age_every_narrow one_age_none_single "
                "no_windows_one_best no_windows_censored_one_best "
                "no_windows_censored_none",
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
                "ray_constant corner_ceiling ray_constant' corner_ceiling' "
                "both_constant corner_ceiling_both corner_ceiling_both'",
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
                "below_start_limit' none_best",
            ),
        ),
    },
    "proofs/weibull_direct_late": {
        "Theorem 1": (
            _in_lean(
                "best_iff_from_start best_iff_late",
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
                    "the bounds of `q_3`, `q_4`, `q_5` are a little wider "
                    "in Lean: 1.9e-6, 2.7e-12, 5.4e-24"
                ),
            ),
        ),
        "Lemma 2": (
            _in_lean(
                "late_upper_end late_lower_end_page late_lower_end_late",
            ),
        ),
        "Theorem 6": (
            _in_lean(
                "tilted_best_iff bounded_root_iff bounded_root_place "
                "slowBend_bounded look steps",
            ),
        ),
        "Theorem 7": (
            _in_lean(
                "zeros_split zeros_best_iff",
            ),
        ),
        "Theorem 8": (
            _in_lean(
                "share_split share_best_iff share_from_failures "
                "share_below_one",
                but=(
                    "(d): not in Lean: it rests on Theorem 5 of "
                    "`limited_share.rst`"
                ),
            ),
        ),
        "Theorem 9": (
            _in_lean(
                "share_one_is_plain plain_is_top plain_is_no_top "
                "plain_likelihood plain_chance",
                but=(
                    "(b): not in Lean: it rests on Theorem 9 of "
                    "`counting_peaks.rst`"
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
