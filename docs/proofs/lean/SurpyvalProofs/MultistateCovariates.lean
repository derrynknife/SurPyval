import SurpyvalProofs.MultistateCauses
import SurpyvalProofs.Separation

/-!
# Competing risks with constant hazards and covariates

Theorems 3 and 4 of `docs/proofs/multistate.rst`. The rows are those of `MultistateCauses.lean`, without the ones that left by a way
not known. The log of the hazard of the cause `j` for the unit of row `i` is `d i j θ + o i j`, linear in the parameters
`θ` but for a given number: proportional hazards or accelerated life with an Exponential, hazards that differ by period, or
coefficients that causes share.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory
open Surpyval.MultistateWindows Surpyval.MultistateCauses

namespace Surpyval.MultistateCovariates

variable {ι ρ E : Type*} [Fintype ι] [Fintype ρ] [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- The hazards of the unit of row `i`. -/
noncomputable def hazards (d : ρ → ι → E →L[ℝ] ℝ) (o : ρ → ι → ℝ) (i : ρ) (θ : E) (j : ι) : ℝ := exp (d i j θ + o i j)

/-- The log-likelihood. -/
noncomputable def logLikAt (row : ρ → CauseRow ι) (d : ρ → ι → E →L[ℝ] ℝ) (o : ρ → ι → ℝ) (θ : E) : ℝ :=
  ∑ i, (row i).n * log ((row i).chance (hazards d o i θ))

/-- Every way out is known. -/
def WayKnown (r : CauseRow ι) : Prop :=
  match r.known with
  | .leftUnknown _ => False
  | _ => True

/-- The log of a row's chance: `-Λ T`, `η_k - Λ T`, or `η_k - Λ T + K_w(Λ)`. -/
noncomputable def rowLog (r : CauseRow ι) (η : ι → ℝ) : ℝ :=
  match r.known with
  | .still => -((∑ j, exp (η j)) * r.T)
  | .left k => η k - (∑ j, exp (η j)) * r.T
  | .leftWithin k w => η k - (∑ j, exp (η j)) * r.T + logTotal w (∑ j, exp (η j))
  | .leftUnknown _ => 0

lemma log_chance_eq {r : CauseRow ι} (hr : r.Legal) (hk : WayKnown r) (η : ι → ℝ) :
    log (r.chance fun j => exp (η j)) = rowLog r η := by
  obtain ⟨T, known, n⟩ := r
  obtain ⟨-, -, hw⟩ := hr
  cases known with
  | still => simp [CauseRow.chance, rowLog]
  | left k =>
    simp only [CauseRow.chance, rowLog]
    rw [log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp]
    ring
  | leftWithin k w =>
    have hw : 0 < w := hw
    simp only [CauseRow.chance, rowLog]
    have : (fun u : ℝ => exp (η k) * exp (-((∑ j, exp (η j)) * (T + u))))
        = fun u => (exp (η k) * exp (-((∑ j, exp (η j)) * T))) * exp (-((∑ j, exp (η j)) * u)) := by
      ext u; simp only [← exp_add]; congr 1; ring
    rw [this, intervalIntegral.integral_const_mul, ← total, log_mul (by positivity) (total_pos hw _).ne',
      log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp, logTotal]
    ring
  | leftUnknown w => exact hk.elim

/-! ## Theorem 3 -/

/-- `K_w` of the total hazard is concave along a line in the logs of the hazards: `V Λ'² ≤ m Λ''`. -/
lemma logTotal_line {w : ℝ} (hw : 0 < w) (a b : ι → ℝ) :
    ConcaveOn ℝ univ fun t : ℝ => logTotal w (∑ j, exp (a j + b j * t)) := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · simpa using concaveOn_const (𝕜 := ℝ) (logTotal w 0) convex_univ
  have he : ∀ j t, HasDerivAt (fun t : ℝ => exp (a j + b j * t)) (b j * exp (a j + b j * t)) t := fun j t => by
    have : HasDerivAt (fun t : ℝ => a j + b j * t) (b j) t := by
      simpa using ((hasDerivAt_id t).const_mul (b j)).const_add (a j)
    exact this.exp.congr_deriv (by ring)
  have h1 : ∀ t, HasDerivAt (fun t : ℝ => ∑ j, exp (a j + b j * t)) (∑ j, b j * exp (a j + b j * t)) t := fun t =>
    HasDerivAt.fun_sum fun j _ => he j t
  have h2 : ∀ t, HasDerivAt (fun t : ℝ => ∑ j, b j * exp (a j + b j * t)) (∑ j, b j ^ 2 * exp (a j + b j * t)) t :=
    fun t => HasDerivAt.fun_sum fun j _ => ((he j t).const_mul (b j)).congr_deriv (by ring)
  have hF : ∀ t, HasDerivAt (fun t : ℝ => logTotal w (∑ j, exp (a j + b j * t)))
      (-meanIn w (∑ j, exp (a j + b j * t)) * ∑ j, b j * exp (a j + b j * t)) t := fun t =>
    (hasDerivAt_logTotal hw _).comp t (h1 t)
  have hF2 : ∀ t, HasDerivAt (fun t : ℝ => -meanIn w (∑ j, exp (a j + b j * t)) * ∑ j, b j * exp (a j + b j * t))
      (varIn w (∑ j, exp (a j + b j * t)) * (∑ j, b j * exp (a j + b j * t)) * (∑ j, b j * exp (a j + b j * t))
        + -meanIn w (∑ j, exp (a j + b j * t)) * ∑ j, b j ^ 2 * exp (a j + b j * t)) t := fun t =>
    ((hasDerivAt_neg_meanIn hw _).comp t (h1 t)).mul (h2 t)
  refine concaveOn_of_hasDerivWithinAt2_nonpos convex_univ (fun t _ => (hF t).continuousAt.continuousWithinAt)
    (fun t _ => (hF t).hasDerivWithinAt) (fun t _ => (hF2 t).hasDerivWithinAt) fun t _ => ?_
  have hL : 0 < ∑ j, exp (a j + b j * t) := Finset.sum_pos (fun j _ => exp_pos _) Finset.univ_nonempty
  have hcs : (∑ j, b j * exp (a j + b j * t)) ^ 2
      ≤ (∑ j, exp (a j + b j * t)) * ∑ j, b j ^ 2 * exp (a j + b j * t) := by
    exact Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun j _ => (exp_pos _).le) (fun j _ => by positivity)
      fun j _ => le_of_eq (by ring)
  have hV := (varIn_pos hw (∑ j, exp (a j + b j * t))).le
  have hm := (multistate_window_mean hL hw).2
  have hS : 0 ≤ ∑ j, b j ^ 2 * exp (a j + b j * t) := Finset.sum_nonneg fun j _ => by positivity
  nlinarith [mul_le_mul_of_nonneg_left hcs hV, mul_le_mul_of_nonneg_right hm hS]

/-- A function is concave if it is along every line. -/
lemma concave_of_lines {f : E → ℝ} (h : ∀ x v : E, ConcaveOn ℝ univ fun t : ℝ => f (x + t • v)) :
    ConcaveOn ℝ univ f := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have := (h x (y - x)).2 (mem_univ 0) (mem_univ 1) ha hb hab
  have e : x + (a • (0 : ℝ) + b • (1 : ℝ)) • (y - x) = a • x + b • y := by
    rw [← eq_sub_iff_add_eq] at hab
    rw [hab]
    simp only [smul_eq_mul, mul_zero, mul_one, zero_add]
    module
  beta_reduce at this
  rw [e] at this
  simpa using this

lemma concave_rowLog {r : CauseRow ι} (hr : r.Legal) (d : ι → E →L[ℝ] ℝ) (o : ι → ℝ) :
    ConcaveOn ℝ univ fun θ : E => rowLog r fun j => d j θ + o j := by
  have hlin : ∀ k, ConcaveOn ℝ univ fun θ : E => d k θ + o k := fun k =>
    ((d k).toLinearMap.concaveOn convex_univ).add_const (o k)
  have hexp : ConcaveOn ℝ univ fun θ : E => -((∑ j, exp (d j θ + o j)) * r.T) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have h1 : ∑ j, exp (d j (a • x + b • y) + o j) ≤ a * (∑ j, exp (d j x + o j)) + b * ∑ j, exp (d j y + o j) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun j _ => ?_
      have := convexOn_exp.2 (mem_univ (d j x + o j)) (mem_univ (d j y + o j)) ha hb hab
      simp only [smul_eq_mul] at this
      refine le_trans (le_of_eq ?_) this
      congr 1
      simp only [map_add, map_smul, smul_eq_mul]
      linear_combination - o j * hab
    simp only [smul_eq_mul]
    nlinarith [mul_le_mul_of_nonneg_right h1 hr.1]
  obtain ⟨T, known, n⟩ := r
  obtain ⟨-, -, hw⟩ := hr
  cases known with
  | still => exact hexp
  | left k =>
    refine ((hlin k).add hexp).congr fun θ _ => ?_
    simp [rowLog, sub_eq_add_neg]
  | leftWithin k w =>
    have hK : ConcaveOn ℝ univ fun θ : E => logTotal w (∑ j, exp (d j θ + o j)) := by
      refine concave_of_lines fun x v => ?_
      have := logTotal_line (ι := ι) hw (fun j => d j x + o j) (fun j => d j v)
      refine this.congr fun t _ => ?_
      simp only [map_add, map_smul, smul_eq_mul]
      congr 1
      exact Finset.sum_congr rfl fun j _ => by congr 1; ring
    refine (((hlin k).add hexp).add hK).congr fun θ _ => ?_
    simp [rowLog, sub_eq_add_neg]
  | leftUnknown w => exact concaveOn_const 0 convex_univ

/-- **Theorem 3** of multistate.rst. Where every way out is known the log-likelihood is concave in the parameters. -/
theorem causes_covariates_concave {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal) (hk : ∀ i, WayKnown (row i))
    (d : ρ → ι → E →L[ℝ] ℝ) (o : ρ → ι → ℝ) : ConcaveOn ℝ univ (logLikAt row d o) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [logLikAt, smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have h := (concave_rowLog (hr i) (d i) (o i)).2 (mem_univ x) (mem_univ y) ha hb hab
  simp only [smul_eq_mul] at h
  have e : ∀ θ, log ((row i).chance (hazards d o i θ)) = rowLog (row i) fun j => d i j θ + o i j := fun θ =>
    log_chance_eq (hr i) (hk i) fun j => d i j θ + o i j
  rw [e, e, e]
  nlinarith [mul_le_mul_of_nonneg_left h (hr i).2.1.le]

/-! ## Theorem 4 -/

/-- The direction `δ`, which changes the logs of the hazards of a row's unit by `e j = d j δ`, is safe for the row. (A unit still
there with `T = 0` says nothing.) -/
def SafeFor (r : CauseRow ι) (e : ι → ℝ) : Prop :=
  match r.known with
  | .still => 0 < r.T → ∀ j, e j ≤ 0
  | .left k => (∀ j, e j ≤ 0) ∧ e k = 0
  | .leftWithin k _ => (0 < r.T → (∀ j, e j ≤ 0) ∧ e k = 0) ∧ (r.T = 0 → 0 ≤ e k ∧ ∀ j, e j ≤ e k)
  | .leftUnknown _ => True

/-- The row says something. -/
def Says (r : CauseRow ι) : Prop :=
  match r.known with
  | .still => 0 < r.T
  | _ => True

/-- No unit left at the very time of its entry. -/
def LeftLater (r : CauseRow ι) : Prop :=
  match r.known with
  | .left _ => 0 < r.T
  | _ => True

lemma logTotal_le {w : ℝ} (hw : 0 < w) {L : ℝ} (hL : 0 ≤ L) : logTotal w L ≤ log w := by
  refine log_le_log (total_pos hw L) ?_
  have : total w L ≤ ∫ _ in (0 : ℝ)..w, (1 : ℝ) := by
    refine intervalIntegral.integral_mono_on hw.le (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _) fun u hu => ?_
    rw [exp_le_one_iff]
    nlinarith [mul_nonneg hL hu.1]
  simpa using this

lemma logTotal_strictAnti {w : ℝ} (hw : 0 < w) : StrictAnti (logTotal w) :=
  strictAnti_of_hasDerivAt_neg (fun k => hasDerivAt_logTotal hw k) fun k => by linarith [meanIn_pos hw k]

/-- `e^η` times the integral over the window is at most `λ_k / Λ`. -/
lemma add_logTotal_le {w : ℝ} (hw : 0 < w) (η : ι → ℝ) (k j : ι) :
    η k + logTotal w (∑ j, exp (η j)) ≤ η k - η j := by
  have hj : exp (η j) ≤ ∑ j, exp (η j) := Finset.single_le_sum (fun j _ => (exp_pos _).le) (Finset.mem_univ j)
  have hL : 0 < ∑ j, exp (η j) := lt_of_lt_of_le (exp_pos _) hj
  have h1 : total w (∑ j, exp (η j)) ≤ exp (-η j) := by
    rw [total_eq hL.ne', exp_neg (η j), div_le_iff₀ hL, inv_mul_eq_div, le_div_iff₀ (exp_pos _)]
    have := exp_pos (-((∑ j, exp (η j)) * w))
    nlinarith [exp_pos (η j)]
  have := log_le_log (total_pos hw _) h1
  rw [log_exp] at this
  rw [logTotal]
  linarith

/-- `x - Λ T` is bounded for `x ≤ log Λ`. -/
lemma sub_mul_le {T L x : ℝ} (hT : 0 < T) (hL : 0 < L) (hx : x ≤ log L) : x - L * T ≤ -log T := by
  have := log_le_sub_one_of_pos (mul_pos hL hT)
  rw [log_mul hL.ne' hT.ne'] at this
  linarith

/-- Every row's term is bounded above. -/
lemma rowLog_le {r : CauseRow ι} (hr : r.Legal) (hl : LeftLater r) : ∃ M, ∀ η : ι → ℝ, rowLog r η ≤ M := by
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, -, hw⟩ := hr
  have hT : 0 ≤ T := hT
  have hη : ∀ (η : ι → ℝ) k, η k ≤ log (∑ j, exp (η j)) := fun η k => by
    rw [← log_exp (η k)]
    exact log_le_log (exp_pos _) (by
      simpa using Finset.single_le_sum (f := fun j => exp (η j)) (fun j _ => (exp_pos _).le) (Finset.mem_univ k))
  have hL : ∀ (η : ι → ℝ) (_ : ι), 0 < ∑ j, exp (η j) := fun η k =>
    Finset.sum_pos (fun j _ => exp_pos _) ⟨k, Finset.mem_univ k⟩
  have hL0 : ∀ η : ι → ℝ, 0 ≤ ∑ j, exp (η j) := fun η => Finset.sum_nonneg fun j _ => (exp_pos _).le
  cases known with
  | still => exact ⟨0, fun η => by simp only [rowLog]; nlinarith [mul_nonneg (hL0 η) hT]⟩
  | left k => exact ⟨-log T, fun η => sub_mul_le hl (hL η k) (hη η k)⟩
  | leftWithin k w =>
    refine ⟨0, fun η => ?_⟩
    simp only [rowLog]
    nlinarith [mul_nonneg (hL0 η) hT, add_logTotal_le hw η k k]
  | leftUnknown w => exact ⟨0, fun η => le_rfl⟩

/-- A line `a + b t` with `b < 0` goes to `-∞`. -/
lemma line_atBot (a : ℝ) {b : ℝ} (hb : b < 0) : Tendsto (fun t : ℝ => a + b * t) atTop atBot :=
  tendsto_atBot_add_const_left _ _ (tendsto_id.const_mul_atTop_of_neg hb)

lemma sum_exp_atTop (a e : ι → ℝ) {j : ι} (hj : 0 < e j) :
    Tendsto (fun t : ℝ => ∑ j, exp (a j + e j * t)) atTop atTop := by
  have h1 : Tendsto (fun t : ℝ => exp (a j + e j * t)) atTop atTop :=
    tendsto_exp_atTop.comp (tendsto_atTop_add_const_left _ _ (tendsto_id.const_mul_atTop hj))
  exact tendsto_atTop_mono (fun t => Finset.single_le_sum (f := fun j => exp (a j + e j * t))
    (fun j _ => (exp_pos _).le) (Finset.mem_univ j)) h1

/-- Along a direction that is not safe for a row its term goes to `-∞`. -/
lemma rowLog_atBot {r : CauseRow ι} (hr : r.Legal) (hl : LeftLater r) (a e : ι → ℝ) (h : ¬ SafeFor r e) :
    Tendsto (fun t : ℝ => rowLog r fun j => a j + e j * t) atTop atBot := by
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, -, hw⟩ := hr
  have hT : 0 ≤ T := hT
  have hL0 : ∀ t : ℝ, 0 ≤ ∑ j, exp (a j + e j * t) := fun t => Finset.sum_nonneg fun j _ => (exp_pos _).le
  -- `T > 0` and some hazard grows
  have grow : 0 < T → (∃ j, 0 < e j) → ∀ k, Tendsto (fun t : ℝ => (a k + e k * t) - (∑ j, exp (a j + e j * t)) * T)
      atTop atBot := by
    rintro hT ⟨j, hj⟩ k
    have hS := sum_exp_atTop a e hj
    have h1 : Tendsto (fun L : ℝ => log L - L * T) atTop atBot := by
      have hlog : Tendsto (fun L : ℝ => log L / L - T) atTop (𝓝 (0 - T)) :=
        (isLittleO_log_id_atTop.tendsto_div_nhds_zero : Tendsto (fun x => log x / id x) atTop (𝓝 0)).sub_const T
      refine (tendsto_id.atTop_mul_neg (by linarith : 0 - T < 0) hlog).congr' ?_
      filter_upwards [eventually_gt_atTop 0] with L hL
      simp only [id]; field_simp
    refine tendsto_atBot_mono (fun t => ?_) (h1.comp hS)
    simp only [Function.comp]
    have : a k + e k * t ≤ log (∑ j, exp (a j + e j * t)) := by
      rw [← log_exp (a k + e k * t)]
      exact log_le_log (exp_pos _) (by
        simpa using Finset.single_le_sum (f := fun j => exp (a j + e j * t)) (fun j _ => (exp_pos _).le)
          (Finset.mem_univ k))
    linarith
  -- the hazard of the cause goes to 0
  have fall : ∀ k, e k < 0 → Tendsto (fun t : ℝ => a k + e k * t) atTop atBot := fun k hk => line_atBot _ hk
  cases known with
  | still =>
    simp only [SafeFor, not_forall, not_le] at h
    obtain ⟨hT', j, hj⟩ := h
    simp only [rowLog]
    exact tendsto_neg_atTop_atBot.comp ((sum_exp_atTop a e hj).atTop_mul_const hT')
  | left k =>
    have hT' : 0 < T := hl
    simp only [SafeFor, not_and_or, not_forall, not_le] at h
    simp only [rowLog]
    by_cases hg : ∃ j, 0 < e j
    · exact grow hT' hg k
    · push Not at hg
      have hk : e k < 0 := lt_of_le_of_ne (hg k) (h.resolve_left fun ⟨j, hj⟩ => absurd (hg j) (not_le.mpr hj))
      exact tendsto_atBot_mono (fun t => by nlinarith [mul_nonneg (hL0 t) hT]) (fall k hk)
  | leftWithin k w =>
    have hw : 0 < w := hw
    simp only [rowLog]
    have low : e k < 0 → Tendsto (fun t : ℝ => (a k + e k * t) - (∑ j, exp (a j + e j * t)) * T
        + logTotal w (∑ j, exp (a j + e j * t))) atTop atBot := fun hk => by
      refine tendsto_atBot_mono (fun t => ?_) (tendsto_atBot_add_const_right _ (log w) (fall k hk))
      nlinarith [mul_nonneg (hL0 t) hT, logTotal_le hw (hL0 t)]
    simp only [SafeFor, not_and_or, not_forall, not_le] at h
    rcases h with h | h
    · obtain ⟨hT', h⟩ := h
      by_cases hg : ∃ j, 0 < e j
      · refine tendsto_atBot_mono (fun t => ?_) (tendsto_atBot_add_const_right _ (log w) (grow hT' hg k))
        linarith [logTotal_le hw (hL0 t)]
      · push Not at hg
        exact low (lt_of_le_of_ne (hg k) (h.resolve_left fun ⟨j, hj⟩ => absurd (hg j) (not_le.mpr hj)))
    · obtain ⟨hT0, h⟩ := h
      rcases h with h | ⟨j, hj⟩
      · exact low h
      · refine tendsto_atBot_mono (fun t => ?_) (line_atBot (a k - a j) (by linarith : e k - e j < 0))
        have := add_logTotal_le hw (fun j => a j + e j * t) k j
        nlinarith [mul_nonneg (hL0 t) hT]
  | leftUnknown w => exact absurd trivial h

/-- Along a safe direction no row's term falls, and one of a row that says something, in which the direction changes a hazard, rises. -/
lemma rowLog_rises {r : CauseRow ι} (hr : r.Legal) (hl : LeftLater r) (hk : WayKnown r) (η e : ι → ℝ) (h : SafeFor r e) :
    rowLog r η ≤ rowLog r (fun j => η j + e j) ∧
      (Says r → (∃ j, e j ≠ 0) → rowLog r η < rowLog r (fun j => η j + e j)) := by
  obtain ⟨T, known, n⟩ := r
  obtain ⟨hT, -, hw⟩ := hr
  have hT : 0 ≤ T := hT
  have hle : (∀ j, e j ≤ 0) → ∑ j, exp (η j + e j) ≤ ∑ j, exp (η j) := fun he =>
    Finset.sum_le_sum fun j _ => exp_le_exp.mpr (by linarith [he j])
  have hlt : (∀ j, e j ≤ 0) → (∃ j, e j ≠ 0) → ∑ j, exp (η j + e j) < ∑ j, exp (η j) := fun he ⟨j, hj⟩ =>
    Finset.sum_lt_sum (fun j _ => exp_le_exp.mpr (by linarith [he j]))
      ⟨j, Finset.mem_univ j, exp_lt_exp.mpr (by linarith [lt_of_le_of_ne (he j) hj])⟩
  cases known with
  | still =>
    simp only [rowLog]
    rcases eq_or_lt_of_le hT with h0 | h0
    · have h0 : 0 = T := h0
      subst h0
      exact ⟨by simp, fun hs => absurd hs (by simp [Says])⟩
    · have he := h h0
      exact ⟨by nlinarith [hle he], fun _ hj => by nlinarith [hlt he hj]⟩
  | left k =>
    have hT' : 0 < T := hl
    obtain ⟨he, hek⟩ := h
    simp only [rowLog, hek, add_zero]
    exact ⟨by nlinarith [hle he], fun _ hj => by nlinarith [hlt he hj]⟩
  | leftWithin k w =>
    have hw : 0 < w := hw
    simp only [rowLog]
    rcases eq_or_lt_of_le hT with h0 | h0
    · obtain ⟨hk0, hkj⟩ := h.2 h0.symm
      have hL : 0 < ∑ j, exp (η j) := Finset.sum_pos (fun j _ => exp_pos _) ⟨k, Finset.mem_univ k⟩
      subst h0
      simp only [mul_zero, sub_zero]
      -- all hazards higher by the factor of `k`
      have h1 : ∑ j, exp (η j + e j) ≤ exp (e k) * ∑ j, exp (η j) := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun j _ => by rw [← exp_add]; exact exp_le_exp.mpr (by linarith [hkj j])
      have h2 : ∀ c : ℝ, 0 ≤ c → logTotal w (∑ j, exp (η j)) ≤ c + logTotal w (exp c * ∑ j, exp (η j)) ∧
          (0 < c → logTotal w (∑ j, exp (η j)) < c + logTotal w (exp c * ∑ j, exp (η j))) := fun c hc => by
        have hc1 : 0 < exp c := exp_pos c
        have ht : exp c * total w (exp c * ∑ j, exp (η j))
            = (1 - exp (-(exp c * (∑ j, exp (η j)) * w))) / ∑ j, exp (η j) := by
          rw [total_eq (mul_pos hc1 hL).ne']; field_simp
        have e1 : c + logTotal w (exp c * ∑ j, exp (η j)) = log (exp c * total w (exp c * ∑ j, exp (η j))) := by
          rw [log_mul hc1.ne' (total_pos hw _).ne', log_exp, logTotal]
        rw [e1, logTotal, ht, total_eq hL.ne']
        have hpos : 0 < (1 - exp (-((∑ j, exp (η j)) * w))) / ∑ j, exp (η j) := div_pos (one_sub_exp_pos hL hw) hL
        constructor
        · refine log_le_log hpos ?_
          have : exp (-(exp c * (∑ j, exp (η j)) * w)) ≤ exp (-((∑ j, exp (η j)) * w)) :=
            exp_le_exp.mpr (by nlinarith [mul_pos hL hw, one_le_exp hc])
          gcongr
        · intro hc0
          refine log_lt_log hpos ?_
          have : exp (-(exp c * (∑ j, exp (η j)) * w)) < exp (-((∑ j, exp (η j)) * w)) :=
            exp_lt_exp.mpr (by nlinarith [mul_pos hL hw, one_lt_exp_iff.mpr hc0])
          gcongr
      have h3 := (logTotal_strictAnti hw).antitone h1
      refine ⟨by linarith [(h2 _ hk0).1], fun _ ⟨j, hj⟩ => ?_⟩
      rcases eq_or_lt_of_le hk0 with hz | hz
      · -- then the hazard of another falls
        have hj' : e j < e k := lt_of_le_of_ne (hkj j) (by rw [← hz]; exact hj)
        have h4 : ∑ j, exp (η j + e j) < exp (e k) * ∑ j, exp (η j) := by
          rw [Finset.mul_sum]
          exact Finset.sum_lt_sum (fun j _ => by rw [← exp_add]; exact exp_le_exp.mpr (by linarith [hkj j]))
            ⟨j, Finset.mem_univ j, by rw [← exp_add]; exact exp_lt_exp.mpr (by linarith)⟩
        linarith [(h2 _ hk0).1, logTotal_strictAnti hw h4]
      · linarith [(h2 _ hk0).2 hz]
    · obtain ⟨he, hek⟩ := h.1 h0
      simp only [hek, add_zero]
      have hK := (logTotal_strictAnti hw).antitone (hle he)
      exact ⟨by nlinarith [hle he], fun _ hj => by nlinarith [hlt he hj]⟩
  | leftUnknown w => exact hk.elim

/-- **Theorem 4** of multistate.rst. Where every way out is known and no unit left at the very time of its entry, there are parameters with
the highest log-likelihood exactly if every direction that is safe for all rows changes no hazard of a row that says something: all the
conditions of a safe direction hold in it with equality. -/
theorem causes_covariates_best_iff [FiniteDimensional ℝ E] {row : ρ → CauseRow ι} (hr : ∀ i, (row i).Legal)
    (hk : ∀ i, WayKnown (row i)) (hl : ∀ i, LeftLater (row i)) (d : ρ → ι → E →L[ℝ] ℝ) (o : ρ → ι → ℝ) :
    (∃ best, ∀ θ, logLikAt row d o θ ≤ logLikAt row d o best) ↔
      ∀ δ : E, (∀ i, SafeFor (row i) fun j => d i j δ) → ∀ i, Says (row i) → ∀ j, d i j δ = 0 := by
  have e : ∀ θ, logLikAt row d o θ = ∑ i, (row i).n * rowLog (row i) fun j => d i j θ + o i j := fun θ =>
    Finset.sum_congr rfl fun i _ => by rw [← log_chance_eq (hr i) (hk i) fun j => d i j θ + o i j]; rfl
  constructor
  · rintro ⟨best, hb⟩ δ hs i hi j
    by_contra hj
    have h := hb (best + δ)
    refine absurd h (not_le.mpr ?_)
    rw [e, e]
    have e2 : ∀ i, (fun j => d i j (best + δ) + o i j) = fun j => (d i j best + o i j) + d i j δ := fun i => by
      ext j; rw [map_add]; ring
    simp only [e2]
    have hrise := fun i => rowLog_rises (hr i) (hl i) (hk i) (fun j => d i j best + o i j) _ (hs i)
    exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (hrise i).1 (hr i).2.1.le)
      ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left ((hrise i).2 hi ⟨j, hj⟩) (hr i).2.1⟩
  · intro hall
    -- the directions that change nothing, and a space beside them
    let S : Submodule ℝ E :=
      { carrier := {δ | ∀ i, Says (row i) → ∀ j, d i j δ = 0}
        add_mem' := fun ha hb i hi j => by rw [map_add, ha i hi j, hb i hi j, add_zero]
        zero_mem' := fun i _ j => map_zero _
        smul_mem' := fun c x hx i hi j => by rw [map_smul, hx i hi j, smul_zero] }
    obtain ⟨F, hF⟩ := S.exists_isCompl
    have hquiet : ∀ θ δ : E, δ ∈ S → logLikAt row d o (θ + δ) = logLikAt row d o θ := fun θ δ hδ => by
      rw [e, e]
      refine Finset.sum_congr rfl fun i _ => ?_
      by_cases hi : Says (row i)
      · congr 2; ext j; rw [map_add, hδ i hi j, add_zero]
      · have hrow : (row i).known = .still ∧ (row i).T = 0 := by
          have h0 := (hr i).1
          revert hi
          generalize row i = r at h0
          obtain ⟨T, known, n⟩ := r
          cases known <;> simp [Says]
          exact fun h => le_antisymm h h0
        simp [rowLog, hrow.1, hrow.2]
    have hconc := causes_covariates_concave hr hk d o
    have hcont : Continuous (logLikAt row d o) := by
      rw [← continuousOn_univ]
      simpa using hconc.continuousOn isOpen_univ
    have hlines : ∀ v : F, v ≠ 0 → ∃ t : ℝ, 0 < t ∧ logLikAt row d o ((t • v : F) : E) < logLikAt row d o ((0 : F) : E) := by
      intro v hv
      have hns : ¬ ∀ i, SafeFor (row i) fun j => d i j (v : E) := fun hs => hv <| by
        have h1 : (v : E) ∈ S := hall v hs
        exact Subtype.ext (by simpa using (Submodule.disjoint_def.mp hF.disjoint) v h1 v.2)
      push Not at hns
      obtain ⟨i₀, hi₀⟩ := hns
      choose M hM using fun i => rowLog_le (hr i) (hl i)
      have h1 : Tendsto (fun t : ℝ => (row i₀).n * (rowLog (row i₀) fun j => o i₀ j + d i₀ j (v : E) * t)) atTop atBot :=
        (rowLog_atBot (hr i₀) (hl i₀) (o i₀) _ hi₀).const_mul_atBot (hr i₀).2.1
      classical
      have h2 : Tendsto (fun t : ℝ => logLikAt row d o ((t • v : F) : E)) atTop atBot := by
        refine tendsto_atBot_mono (fun t => ?_)
          (tendsto_atBot_add_const_right _ (∑ i ∈ Finset.univ.erase i₀, (row i).n * M i) h1)
        rw [e, ← Finset.add_sum_erase _ _ (Finset.mem_univ i₀)]
        refine add_le_add (le_of_eq ?_) (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (hM i _) (hr i).2.1.le)
        congr 2; ext j
        rw [Submodule.coe_smul, map_smul, smul_eq_mul]; ring
      obtain ⟨t, ht, ht0⟩ := ((h2.eventually (eventually_lt_atBot (logLikAt row d o ((0 : F) : E)))).and
        (eventually_gt_atTop 0)).exists
      exact ⟨t, ht0, ht⟩
    have hconcF : ConcaveOn ℝ univ fun v : F => logLikAt row d o (v : E) := by
      have := hconc.comp_linearMap F.subtype
      rw [preimage_univ] at this
      exact this
    obtain ⟨m, -, hm⟩ := exists_highest_of_lines hconcF (hcont.comp continuous_subtypeVal) hlines
    refine ⟨m, fun θ => ?_⟩
    obtain ⟨s, hs, f, hf, rfl⟩ := Submodule.mem_sup.mp (hF.sup_eq_top ▸ Submodule.mem_top : θ ∈ S ⊔ F)
    rw [add_comm, hquiet f s hs]
    exact hm ⟨f, hf⟩ (mem_univ _)

end Surpyval.MultistateCovariates

#print axioms Surpyval.MultistateCovariates.causes_covariates_concave
#print axioms Surpyval.MultistateCovariates.causes_covariates_best_iff
