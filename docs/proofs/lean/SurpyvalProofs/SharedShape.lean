import SurpyvalProofs.LateLook

/-!
# Failures of several causes with one Weibull shape

Latent times, one for each cause, independent and Weibull with the same shape `b` and a rate of its own, `lam j`; what is seen is the first of them and its cause, or that the unit was still running. Units may come under watch at any age (late entry).
This is the model of D. Kundu, D. Mitra and A. Ganguly, "Analysis of left truncated and right censored competing risks data" (arXiv 2008.07966, 2020), section 3, for any number of causes.

There the log-likelihood with the rates taken out, `p(b) = m log b - m log w2(b) + b w1`, is shown to have one peak, and there is a best answer, if `d(b) ≥ 0` for every `b`. That can never hold if all units came late: `d` is then below 0 near 0. **For one peak no condition is needed**: `p` is strictly concave for all data
(`causes_profile_concave`), as `w2(b) / b` is the integral of `t ↦ exp (b t)` over the time under watch, on the log of the age. So there is one best answer at most (`causes_one_best`).
It is that of the plain Weibull on the same ages, whatever the causes, with its rate shared out by the numbers of failures (`causes_best_iff`). When there is one is therefore known as well: `best_iff_from_start` and `best_iff_late` in `LateEntry.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-- A row, and the cause if it is a failure (else it is not used). -/
structure CauseRow (J : Type*) where
  row : Row
  cause : J

section Causes

variable {J : Type*} [Fintype J] [DecidableEq J]

/-- What a row adds: a failure of the cause `j` at the age `x` the log of `b lam j x ^ (b - 1)`; and each unit minus the hazard of all causes together, from its entry on. -/
noncomputable def CauseRow.adds (b : ℝ) (lam : J → ℝ) (r : CauseRow J) : ℝ :=
  r.row.failed * log (b * lam r.cause * r.row.last ^ (b - 1)) - r.row.n * ((∑ j, lam j) * (r.row.last ^ b - r.row.l ^ b))

/-- The log-likelihood: (1) of the paper. -/
noncomputable def causesLik (rows : List (CauseRow J)) (b : ℝ) (lam : J → ℝ) : ℝ := (rows.map (CauseRow.adds b lam)).sum

/-- The number of failures of the cause `j`. -/
noncomputable def failuresOf (rows : List (CauseRow J)) (j : J) : ℝ := (rows.map fun r => if r.cause = j then r.row.failed else 0).sum

/-- A best answer. -/
def IsCausesBest (rows : List (CauseRow J)) (b : ℝ) (lam : J → ℝ) : Prop :=
  0 < b ∧ (∀ j, 0 < lam j) ∧ ∀ b' lam', 0 < b' → (∀ j, 0 < lam' j) → causesLik rows b' lam' ≤ causesLik rows b lam

/-- `p(b)` of the paper, with `w1` the sum of the log ages of the failures and `w2(b)` that of `n (x ^ b - l ^ b)`. -/
noncomputable def causesProfile (rows : List Row) (b : ℝ) : ℝ :=
  failedWeight rows * log b - failedWeight rows * log ((rows.map fun row => row.n * (row.last ^ b - row.l ^ b)).sum) +
    b * (rows.map fun row => row.failed * log row.last).sum

lemma w2_eq (rows : List Row) {b : ℝ} (hb : 0 < b) : (rows.map fun row => row.n * (row.last ^ b - row.l ^ b)).sum = b * total rows b := by
  unfold total Row.watch
  rw [← List.sum_map_mul_left]
  refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
  field_simp

section Plain

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include h hf hd

/-- **Strictly concave for all data.** The condition `d(b) ≥ 0` of the paper is not needed. -/
theorem causes_profile_concave : StrictConcaveOn ℝ (Set.Ioi 0) (causesProfile rows) := by
  have hD := failedWeight_pos h hf hd
  have facts := fun b hb => watch_facts h hf hd (b := b) hb
  have e1 : failedWeight rows * meanLogAge rows = (rows.map fun row => row.failed * log row.last).sum := by unfold meanLogAge; field_simp
  -- its slope is minus the number of failures times `lateF`
  have eq : ∀ b, 0 < b → causesProfile rows b = failedWeight rows * (b * meanLogAge rows - log (total rows b)) := fun b hb => by
    unfold causesProfile
    rw [w2_eq rows hb, log_mul hb.ne' (total_pos h hf hd hb).ne', ← e1]; ring
  have d1 : ∀ b, 0 < b → HasDerivAt (causesProfile rows) (-(failedWeight rows * lateF rows b)) b := fun b hb => by
    have ev : (fun b => failedWeight rows * (b * meanLogAge rows - log (tiltInt (watchMeasure rows) (fun x => x) 0 b))) =ᶠ[𝓝 b] causesProfile rows := by
      filter_upwards [eventually_gt_nhds hb] with c hc
      rw [eq c hc, (facts c hc).2.1]
    refine HasDerivAt.congr_of_eventuallyEq ?_ ev.symm
    refine ((((hasDerivAt_id b).mul_const (meanLogAge rows)).sub ((hasDeriv_tiltInt (facts b hb).1 0).log (facts b hb).2.2.ne')).const_mul (failedWeight rows)).congr_deriv ?_
    unfold lateF tiltMean; simp only [zero_add]; ring
  have dF : ∀ b, 0 < b → HasDerivAt (lateF rows) (tiltVar (watchMeasure rows) (fun x => x) b) b := fun b hb =>
    (hasDeriv_tiltMean (facts b hb).1 (facts b hb).2.2).sub_const _
  refine strictConcaveOn_of_deriv2_neg (convex_Ioi 0) (fun b hb => (d1 b hb).continuousAt.continuousWithinAt) fun b hb => ?_
  rw [interior_Ioi] at hb
  have hb : 0 < b := hb
  have ev : deriv (causesProfile rows) =ᶠ[𝓝 b] fun b => -(failedWeight rows * lateF rows b) := by
    filter_upwards [eventually_gt_nhds hb] with c hc
    exact (d1 c hc).deriv
  rw [Function.iterate_succ, Function.iterate_one, Function.comp, ev.deriv_eq, show deriv (fun b => -(failedWeight rows * lateF rows b)) b = _ from ((dF b hb).const_mul (failedWeight rows)).neg.deriv, neg_lt_zero]
  exact mul_pos hD (tiltVar_pos (facts b hb).1 (facts b hb).2.2 (watch_not_const h hf hd))

end Plain

variable {rows : List (CauseRow J)} (h : ∀ r ∈ rows, r.row.Legal) (hf : ∀ r ∈ rows, r.row.Followed)

omit [Fintype J] in
lemma failures_add [Fintype J] : ∑ j, failuresOf rows j = failedWeight (rows.map CauseRow.row) := by
  induction rows with
  | nil => simp [failuresOf, failedWeight]
  | cons r rows ih =>
    unfold failuresOf failedWeight at ih ⊢
    simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib]
    rw [ih, Finset.sum_ite_eq]; simp

include h hf

/-- It is the log-likelihood of a plain Weibull with the rate of all causes together, and what the causes of the failures add. -/
lemma causesLik_eq {b : ℝ} (hb : 0 < b) {lam : J → ℝ} (hlam : ∀ j, 0 < lam j) [Nonempty J] : causesLik rows b lam =
    logLik (rows.map CauseRow.row) (scaleAt b (∑ j, lam j)) b + ∑ j, failuresOf rows j * log (lam j / ∑ j, lam j) := by
  set L := ∑ j, lam j with hL
  have hL0 : 0 < L := Finset.sum_pos (fun j _ => hlam j) Finset.univ_nonempty
  have one : ∀ r ∈ rows, r.adds b lam = r.row.logLik (scaleAt b L) b + r.row.failed * log (lam r.cause / L) := by
    intro r hr
    obtain ⟨-, hl, hlx, hs, h0, h1⟩ := Row.ages (h r hr) (hf r hr)
    have hs' : scaleAt b L = scaleOf (b, log (b * L)) := by unfold scaleOf; rw [exp_log (mul_pos hb hL0), mul_div_cancel_left₀ _ hb.ne']
    rw [hs', row_followed (h r hr) (hf r hr) (p := (b, log (b * L))) hb]
    unfold CauseRow.adds Row.watch
    simp only
    rw [exp_log (mul_pos hb hL0), ← hL]
    have e1 : b * L * ((r.row.last ^ b - r.row.l ^ b) / b) = L * (r.row.last ^ b - r.row.l ^ b) := by field_simp
    rw [e1]
    rcases h0.eq_or_lt with e | h0
    · rw [← e]; ring
    · have hx : 0 < r.row.last := hl.trans_lt (hs.mp (h1 h0))
      rw [log_mul (mul_pos hb (hlam _)).ne' (rpow_pos_of_pos hx _).ne', log_mul hb.ne' (hlam _).ne', log_rpow hx, log_mul hb.ne' hL0.ne', log_div (hlam _).ne' hL0.ne']
      ring
  have two : ∀ l : List (CauseRow J), (l.map fun r => r.row.failed * log (lam r.cause / L)).sum = ∑ j, failuresOf l j * log (lam j / L) := by
    intro l
    induction l with
    | nil => simp [failuresOf]
    | cons r l ih =>
      unfold failuresOf at ih ⊢
      simp only [List.map_cons, List.sum_cons, add_mul, Finset.sum_add_distrib]
      rw [ih]; simp [ite_mul]
  unfold causesLik logLik
  rw [List.map_congr_left one, List.sum_map_add, two, List.map_map]; rfl

variable [Nonempty J] (hm : ∀ j, 0 < failuresOf rows j)

include hm

omit h hf in
/-- The causes add most if the rates are in proportion to the numbers of failures, and only then. -/
lemma shares_best {q : J → ℝ} (hq : ∀ j, 0 < q j) (hq1 : ∑ j, q j = 1) :
    ∑ j, failuresOf rows j * log (q j) ≤ ∑ j, failuresOf rows j * log (failuresOf rows j / failedWeight (rows.map CauseRow.row)) ∧
      (∑ j, failuresOf rows j * log (q j) = ∑ j, failuresOf rows j * log (failuresOf rows j / failedWeight (rows.map CauseRow.row)) →
        ∀ j, q j = failuresOf rows j / failedWeight (rows.map CauseRow.row)) := by
  set m := failedWeight (rows.map CauseRow.row)
  have hsum : ∑ j, failuresOf rows j = m := failures_add
  have m0 : 0 < m := by rw [← hsum]; exact Finset.sum_pos (fun j _ => hm j) Finset.univ_nonempty
  have term : ∀ j, failuresOf rows j * log (q j) = failuresOf rows j * log (failuresOf rows j / m) + failuresOf rows j * log (q j / (failuresOf rows j / m)) := fun j => by
    rw [log_div (hq j).ne' (div_pos (hm j) m0).ne']; ring
  have lin : ∀ j, failuresOf rows j * (q j / (failuresOf rows j / m) - 1) = m * q j - failuresOf rows j := fun j => by have := (hm j).ne'; field_simp
  have tot : ∑ j, (m * q j - failuresOf rows j) = 0 := by rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hq1, hsum]; ring
  have pt : ∀ j, failuresOf rows j * log (q j / (failuresOf rows j / m)) ≤ m * q j - failuresOf rows j := fun j => by
    rw [← lin]; exact mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hq j) (div_pos (hm j) m0))) (hm j).le
  rw [Finset.sum_congr rfl fun j _ => term j, Finset.sum_add_distrib]
  refine ⟨by linarith [Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => pt j], fun heq j => ?_⟩
  by_contra hne
  have strict : ∑ j, failuresOf rows j * log (q j / (failuresOf rows j / m)) < ∑ j, (m * q j - failuresOf rows j) := by
    refine Finset.sum_lt_sum (fun j _ => pt j) ⟨j, Finset.mem_univ j, ?_⟩
    rw [← lin]
    refine mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos (hq j) (div_pos (hm j) m0)) ?_) (hm j)
    rwa [Ne, div_eq_one_iff_eq (div_pos (hm j) m0).ne']
  linarith

/-- **The best answer is that of the plain Weibull**, with the rate `a ^ (-b)` shared out by the numbers of failures. -/
theorem causes_best_iff (b : ℝ) (lam : J → ℝ) : IsCausesBest rows b lam ↔
    ∃ a, IsBest (rows.map CauseRow.row) a b ∧ ∀ j, lam j = failuresOf rows j / failedWeight (rows.map CauseRow.row) * a ^ (-b) := by
  set m := failedWeight (rows.map CauseRow.row)
  have hsum : ∑ j, failuresOf rows j = m := failures_add
  have m0 : 0 < m := by rw [← hsum]; exact Finset.sum_pos (fun j _ => hm j) Finset.univ_nonempty
  have share : ∀ lam : J → ℝ, (∀ j, 0 < lam j) → 0 < ∑ j, lam j ∧ (∀ j, 0 < lam j / ∑ j, lam j) ∧ ∑ j, lam j / ∑ j, lam j = 1 := fun lam hl => by
    have p : 0 < ∑ j, lam j := Finset.sum_pos (fun j _ => hl j) Finset.univ_nonempty
    exact ⟨p, fun j => div_pos (hl j) p, by rw [← Finset.sum_div, div_self p.ne']⟩
  -- the rates that share out `r`
  have out : ∀ r, 0 < r → (∀ j, 0 < failuresOf rows j / m * r) ∧ ∑ j, failuresOf rows j / m * r = r ∧ ∀ j, failuresOf rows j / m * r / r = failuresOf rows j / m := fun r hr =>
    ⟨fun j => mul_pos (div_pos (hm j) m0) hr, by rw [← Finset.sum_mul, ← Finset.sum_div, hsum, div_self m0.ne', one_mul], fun j => mul_div_cancel_right₀ _ hr.ne'⟩
  have val : ∀ b r, 0 < b → 0 < r → causesLik rows b (fun j => failuresOf rows j / m * r) =
      logLik (rows.map CauseRow.row) (scaleAt b r) b + ∑ j, failuresOf rows j * log (failuresOf rows j / m) := fun b r hb hr => by
    obtain ⟨o1, o2, o3⟩ := out r hr
    rw [causesLik_eq h hf hb o1, o2]
    simp only [o3]
  constructor
  · rintro ⟨hb, hl, hbest⟩
    obtain ⟨p, s1, s2⟩ := share lam hl
    set L := ∑ j, lam j
    have hL := causesLik_eq h hf hb hl
    obtain ⟨g1, g2⟩ := shares_best hm s1 s2
    have k := hbest b _ hb (out L p).1
    rw [val b L hb p, hL] at k
    have prop := g2 (by linarith)
    refine ⟨scaleAt b L, ⟨scaleAt_pos p, hb, fun a' b' ha' hb' => ?_⟩, fun j => ?_⟩
    · have hr' := rpow_pos_of_pos ha' (-b')
      have k2 := hbest b' _ hb' (out _ hr').1
      rw [val b' _ hb' hr', scaleAt_rate ha' hb', hL] at k2
      linarith
    · rw [rate_scaleAt hb p, ← prop j, div_mul_cancel₀ _ p.ne']
  · rintro ⟨a, ⟨ha, hb, hbest⟩, hlam⟩
    have hr := rpow_pos_of_pos ha (-b)
    have e : lam = fun j => failuresOf rows j / m * a ^ (-b) := funext hlam
    refine ⟨hb, fun j => by rw [hlam]; exact (out _ hr).1 j, fun b' lam' hb' hl' => ?_⟩
    obtain ⟨p, s1, s2⟩ := share lam' hl'
    rw [e, val b _ hb hr, scaleAt_rate ha hb, causesLik_eq h hf hb' hl']
    exact add_le_add (hbest _ _ (scaleAt_pos p) hb') (shares_best hm s1 s2).1

omit h hf [Fintype J] in
lemma some_failure (hf : ∀ r ∈ rows, r.row.Followed) : ∃ row ∈ rows.map CauseRow.row, ∃ x, row.seen = .failedAt x := by
  obtain ⟨j⟩ := ‹Nonempty J›
  by_contra hcon
  push Not at hcon
  have : failuresOf rows j = 0 := by
    unfold failuresOf
    refine List.sum_eq_zero fun y hy => ?_
    obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hy
    obtain ⟨-, x, hx | hx⟩ := hf r hr
    · exact absurd hx (hcon r.row (List.mem_map_of_mem hr) x)
    · split_ifs
      · unfold Row.failed; rw [hx]
      · rfl
  linarith [hm j]

/-- **One best answer at most, for all data.** -/
theorem causes_one_best {b b' : ℝ} {lam lam' : J → ℝ} (h1 : IsCausesBest rows b lam) (h2 : IsCausesBest rows b' lam') : b = b' ∧ lam = lam' := by
  obtain ⟨a, ha, el⟩ := (causes_best_iff h hf hm b lam).mp h1
  obtain ⟨a', ha', el'⟩ := (causes_best_iff h hf hm b' lam').mp h2
  have legal : ∀ row ∈ rows.map CauseRow.row, row.Legal := fun row hr => by obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr; exact h r hr'
  have foll : ∀ row ∈ rows.map CauseRow.row, row.Followed := fun row hr => by obtain ⟨r, hr', rfl⟩ := List.mem_map.mp hr; exact hf r hr'
  obtain ⟨ea, eb⟩ := one_top_followed legal foll (some_failure hm hf) ha.isTop ha'.isTop
  exact ⟨eb, funext fun j => by rw [el, el', ea, eb]⟩

end Causes

end Surpyval

#print axioms Surpyval.causes_profile_concave
#print axioms Surpyval.causes_best_iff
#print axioms Surpyval.causes_one_best
