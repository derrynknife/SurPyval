import SurpyvalProofs.TruncatedBestLate

/-!
# Late entry for the Logistic, the LogLogistic and the GumbelLEV: the number `D`

`docs/proofs/truncated.rst`, "Every unit entered late, for the Logistic, the LogLogistic and the GumbelLEV". `tilt D a` is the page's `D(a)`, and
`tilt D (rate D)` its `D`. With `D > 0` there is a highest point (`tilt_enough`, by Theorem 6 (a)). `Rises` is what the hazards of the logistic law and of the largest
value's have in common, for Theorem 7c.
-/

open Real Set Filter Topology MeasureTheory

set_option linter.unusedSectionVars false

namespace Surpyval.TruncatedBestHazards

open TruncatedDefinitions TruncatedRates TruncatedLosses TruncatedLimits TruncatedLimitsRight TruncatedLimitsWhole TruncatedLimitsReached TruncatedFour TruncatedLateRatio
  TruncatedBestNear TruncatedBestLate

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

/-! ## The numbers of the page -/

/-- The weight `d` of the failures, the time watched `𝒯`, the rate `H = d / 𝒯`, and the number of units `N`. -/
noncomputable def fails (D : ι → LineRow) : ℝ := ∑ i, failed (D i)
noncomputable def time (D : ι → LineRow) : ℝ := ∑ i, watched (D i)
noncomputable def rate (D : ι → LineRow) : ℝ := fails D / time D
noncomputable def units (D : ι → LineRow) : ℝ := ∑ i, (D i).n

/-- A row's part of `D(a)`. -/
noncomputable def tiltRow (a : ℝ) (row : LineRow) : ℝ :=
  row.n * (exp (-(a * row.l.toReal)) - exp (-(a * row.starts.toReal))) - failed row * exp (-(a * row.starts.toReal))

/-- **`D(a)` of the page**: the sum of `n (exp (-a l) - exp (-a p))`, less that of `n exp (-a y)` over the failures. -/
noncomputable def tilt (D : ι → LineRow) (a : ℝ) : ℝ := ∑ i, tiltRow a (D i)

/-- `L(a) = d log a - a 𝒯`, what a constant hazard `a` gives. -/
noncomputable def constant (D : ι → LineRow) (a : ℝ) : ℝ := fails D * log a - a * time D

lemma fails_pos (h : Late D) (hk : SomeKnown D) : 0 < fails D := failed_pos h.lateOr hk
lemma time_pos (h : Late D) (hk : SomeKnown D) : 0 < time D := late_watched h hk
lemma rate_pos (h : Late D) (hk : SomeKnown D) : 0 < rate D := div_pos (fails_pos h hk) (time_pos h hk)

lemma bestConstant_eq (h : Late D) (hk : SomeKnown D) : bestConstant D = constant D (rate D) := by
  rw [bestConstant, constant, rate]
  have := (time_pos h hk).ne'
  field_simp; simp only [fails, time]

/-- How far a constant hazard is from the best one. -/
lemma constant_gap (h : Late D) (hk : SomeKnown D) {a : ℝ} (ha : 0 < a) : bestConstant D - constant D a = fails D * (a / rate D - 1 - log (a / rate D)) := by
  have h1 := fails_pos h hk; have h2 := time_pos h hk; have h3 := rate_pos h hk
  rw [bestConstant_eq h hk, constant, constant, log_div ha.ne' h3.ne']
  have e : rate D * time D = fails D := div_mul_cancel₀ _ h2.ne'
  have e2 : fails D * (a / rate D) = a * time D := by rw [← e]; field_simp
  linear_combination -e - e2

lemma constant_le (h : Late D) (hk : SomeKnown D) {a : ℝ} (ha : 0 < a) : constant D a ≤ bestConstant D := by
  have k := log_le_sub_one_of_pos (div_pos ha (rate_pos h hk))
  have := mul_nonneg (fails_pos h hk).le (sub_nonneg.mpr k)
  have e := constant_gap h hk ha
  linarith

/-! ## `D > 0` is enough -/

/-- The laws of this part. -/
def Levels (F : Family) : Prop := F = .logistic ∨ F = .largest

lemma mean_exp {H : ℝ} (hH : 0 < H) (l : ℝ) : meanOver H (fun y => exp (-(H * y))) l ⊤ = exp (-(H * l)) / 2 := by
  rw [meanOver, cut_sub (fun y => (exp_beyond hH y).1) le_top, cut_fall hH le_top, (exp_beyond hH l).2]
  have := (exp_pos (-(H * l))).ne'
  simp only [beyond_top, fallChance, fade_coe, fade_top, sub_zero]; field_simp

/-- **`D_+ = D / 2`** for the logistic law and the largest value's. -/
lemma near_tilt (h : Late D) {H : ℝ} (hH : 0 < H) (lam : ℝ) : nearSum H lam (fun y => exp (-(H * y))) D = tilt D H / 2 := by
  rw [nearSum, tilt, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  obtain ⟨l, p, hlp, hn, hl, hr, hs⟩ := h i
  have hp : (D i).starts = p := by rcases hs with e | e <;> simp [LineRow.starts, e]
  rw [nearAdd, ite_eq_right (by rw [hl]; exact EReal.coe_ne_bot l), tiltRow, hp, hl, hr, EReal.toReal_coe, EReal.toReal_coe, mean_exp hH]
  rcases hs with e | e
  · rw [failed_at e, e, meanSeen]; ring
  · rw [failed_within e, e, meanSeen, mean_exp hH]; ring

/-- **`D > 0` is enough** for the Logistic, the LogLogistic and the GumbelLEV. -/
theorem tilt_enough {F : Family} (hF : Levels F) (h : Late D) (hk : SomeKnown D) (ht : ¬∃ t : ℝ, Explains D t) (hD : 0 < tilt D (rate D)) : F.law.HasBest D := by
  have hH := rate_pos h hk
  have pos : 0 < nearSum (rate D) (pull F) (look (rate D) F) D := by
    rcases hF with rfl | rfl <;> · simp only [look]; rw [near_tilt h hH]; linarith
  obtain ⟨a, b, ha, k⟩ := (beside hH F).beside_above hH h.lateOr.fair h.lateOr.fall pos
  rw [rate, fails, time, fall_late_best h.lateOr (fails_pos h hk) (time_pos h hk)] at k
  exact (late_reaches_iff F h hk).mpr ⟨ht, a, b, ha, k.le⟩

/-! ## What the two hazards have in common -/

/-- The hazard rises from 0 to 1: below `exp z`, at least a half after the mode, and beside 1 at the rate `om b exp (-a y)`. -/
structure Rises (L : Law) (k : ℝ) : Prop where
  k_pos : 0 < k
  below_one : ∀ z, haz L z ≤ 1
  below_exp : ∀ z, haz L z ≤ exp z
  half : ∀ z, 0 ≤ z → 1 / 2 ≤ haz L z
  past : ∀ {a b l p : ℝ}, 0 < a → l ≤ p → a * (p - l) - rise L a b l p ≤ k * exp (-b) * (exp (-(a * l)) - exp (-(a * p)))
  dens : ∀ a b p : ℝ, log (haz L (a * p + b)) ≤ -(k * exp (-b) * exp (-(a * p))) + (k * exp (-b) * exp (-(a * p))) ^ 2 / 2

lemma split_exp (a b y : ℝ) : exp (-(a * y + b)) = exp (-b) * exp (-(a * y)) := by rw [← exp_add]; congr 1; ring

lemma logistic_rises : Rises logistic 1 where
  k_pos := one_pos
  below_one z := by rw [haz_logistic]; exact (div_le_one (by positivity)).mpr (by linarith [exp_pos (-z)])
  below_exp z := by
    rw [haz_logistic, div_le_iff₀ (by positivity)]
    have : exp z * exp (-z) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos z]
  half z hz := by
    rw [haz_logistic, div_le_div_iff₀ (by norm_num) (by positivity)]
    have : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    linarith
  past {a b l p} ha hlp := by
    have S : ∀ z, log (1 - logistic.F z) = -z - log (1 + exp (-z)) := fun z => by
      have : 1 - logistic.F z = exp (-z) / (1 + exp (-z)) := by simp only [logistic]; have : 0 < 1 + exp (-z) := by positivity
                                                                field_simp; ring
      rw [this, log_div (exp_pos _).ne' (by positivity), log_exp]
    rw [rise, S, S, split_exp, split_exp, one_mul]
    set u := exp (-b) * exp (-(a * l)) with hu
    set v := exp (-b) * exp (-(a * p)) with hv
    have vp : 0 < v := by positivity
    have up : 0 < u := by positivity
    have uv : v ≤ u := mul_le_mul_of_nonneg_left (exp_le_exp.mpr (by nlinarith)) (exp_pos _).le
    have k := log_le_sub_one_of_pos (show 0 < (1 + u) / (1 + v) by positivity)
    rw [log_div (by positivity) (by positivity)] at k
    have k2 : (1 + u) / (1 + v) - 1 ≤ u - v := by
      rw [div_sub_one (by positivity), div_le_iff₀ (by positivity)]; nlinarith
    have e : exp (-b) * (exp (-(a * l)) - exp (-(a * p))) = u - v := by rw [hu, hv]; ring
    rw [e]; linarith
  dens a b p := by
    rw [haz_logistic, split_exp, one_mul, one_div, log_inv]
    set u := exp (-b) * exp (-(a * p))
    have up : 0 ≤ u := by positivity
    have k := quadratic_le_exp_of_nonneg up
    -- `log (1 + u) ≥ u - u² / 2`
    have k1 : exp (u - u ^ 2 / 2) ≤ 1 + u := by
      have d : ∀ x, HasDerivAt (fun x => (1 + x) * exp (-(x - x ^ 2 / 2))) (x ^ 2 * exp (-(x - x ^ 2 / 2))) x := fun x => by
        have := ((hasDerivAt_id x).const_add 1).mul (((hasDerivAt_id x).sub ((hasDerivAt_pow 2 x).div_const 2)).neg.exp)
        refine this.congr_deriv ?_
        simp only [id, Pi.neg_apply, Pi.sub_apply]; push_cast; ring
      have mono : Monotone fun x => (1 + x) * exp (-(x - x ^ 2 / 2)) := monotone_of_deriv_nonneg (fun x => (d x).differentiableAt) fun x => by rw [(d x).deriv]; positivity
      have := mono up
      simp only at this
      norm_num at this
      have e : exp (u - u ^ 2 / 2) * exp (-(u - u ^ 2 / 2)) = 1 := by rw [← exp_add]; simp
      have q := exp_pos (u - u ^ 2 / 2)
      have e' : exp (u ^ 2 / 2 - u) = exp (-(u - u ^ 2 / 2)) := by congr 1; ring
      rw [e'] at this
      nlinarith
    have := log_le_log (exp_pos _) k1
    rw [log_exp] at this; linarith

/-- `2 sinh (u / 2) / u` rises from 1. -/
lemma sinh_over : MonotoneOn (fun u : ℝ => log (sinh (u / 2)) - log u) (Ioi 0) ∧ ∀ u : ℝ, 0 < u → log u ≤ log 2 + log (sinh (u / 2)) := by
  have lt : ∀ x : ℝ, 0 < x → x < sinh x := fun x hx => self_lt_sinh_iff.mpr hx
  constructor
  · have d : ∀ u ∈ Ioi (0 : ℝ), HasDerivAt (fun u : ℝ => log (sinh (u / 2)) - log u) (cosh (u / 2) * (1 / 2) / sinh (u / 2) - u⁻¹) u := fun u (hu : 0 < u) => by
      have s : 0 < sinh (u / 2) := sinh_pos_iff.mpr (by linarith)
      have e : HasDerivAt (fun u : ℝ => sinh (u / 2)) (cosh (u / 2) * (1 / 2)) u := HasDerivAt.sinh (f := fun u : ℝ => u / 2) ((hasDerivAt_id u).div_const 2)
      exact (e.log s.ne').sub (hasDerivAt_log hu.ne')
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun u hu => (d u hu).continuousAt.continuousWithinAt) (fun u hu => (d u (interior_subset hu)).differentiableAt.differentiableWithinAt) fun u hu => ?_
    have hu : 0 < u := interior_subset hu
    rw [(d u hu).deriv, sub_nonneg, inv_eq_one_div]
    have s : 0 < sinh (u / 2) := sinh_pos_iff.mpr (by linarith)
    rw [div_le_div_iff₀ hu s]
    -- `tanh x ≤ x`
    have t : sinh (u / 2) ≤ u / 2 * cosh (u / 2) := by
      have d2 : ∀ x, HasDerivAt (fun x => x * cosh x - sinh x) (x * sinh x) x := fun x => by
        refine (((hasDerivAt_id x).mul (hasDerivAt_cosh x)).sub (hasDerivAt_sinh x)).congr_deriv ?_; simp only [id]; ring
      have mono : MonotoneOn (fun x => x * cosh x - sinh x) (Ici 0) :=
        monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d2 x).continuousAt.continuousWithinAt) (fun x _ => (d2 x).differentiableAt.differentiableWithinAt) fun x hx => by
          have : 0 ≤ x := interior_subset hx
          rw [(d2 x).deriv]; exact mul_nonneg this (sinh_nonneg_iff.mpr this)
      have := mono (mem_Ici.mpr le_rfl) (mem_Ici.mpr (by linarith : 0 ≤ u / 2)) (by linarith)
      simp at this; linarith
    linarith
  · intro u hu
    have s := lt (u / 2) (by linarith)
    rw [← log_mul two_ne_zero (by linarith : (0 : ℝ) < sinh (u / 2)).ne']
    exact log_le_log hu (by linarith)

lemma largest_haz (z : ℝ) : haz largest z = exp (-z) / (exp (exp (-z)) - 1) := by
  have h1 : 1 < exp (exp (-z)) := one_lt_exp_iff.mpr (exp_pos _)
  simp only [haz, largest]
  rw [exp_neg (exp (-z))]
  have := exp_pos (exp (-z)); have h2 : exp (exp (-z)) - 1 ≠ 0 := by linarith
  have h3 : 1 - (exp (exp (-z)))⁻¹ ≠ 0 := by
    rw [sub_ne_zero]; intro hc; have := inv_lt_one_of_one_lt₀ h1; linarith
  field_simp

lemma exp_sub_one (u : ℝ) : exp u - 1 = 2 * sinh (u / 2) * exp (u / 2) := by
  rw [sinh_eq]
  have e1 : exp u = exp (u / 2) * exp (u / 2) := by rw [← exp_add]; congr 1; ring
  have e2 : exp (-(u / 2)) * exp (u / 2) = 1 := by rw [← exp_add]; simp
  rw [e1]; linear_combination e2

lemma largest_rises : Rises largest (1 / 2) where
  k_pos := by norm_num
  below_one z := by
    have h1 := add_one_le_exp (exp (-z)); have h2 := exp_pos (-z)
    rw [largest_haz, div_le_one (by linarith)]; linarith
  below_exp z := by
    have u := exp_pos (-z)
    have h1 := quadratic_le_exp_of_nonneg u.le
    rw [largest_haz, div_le_iff₀ (by nlinarith)]
    have e : exp z * exp (-z) = 1 := by rw [← exp_add]; simp
    have p := exp_pos z
    -- `u² ≤ e^u - 1`
    have k : exp (-z) ^ 2 ≤ exp (exp (-z)) - 1 := by
      set x := exp (-z)
      have h3 : exp x = exp (x / 2) * exp (x / 2) := by rw [← exp_add]; congr 1; ring
      have h4 := quadratic_le_exp_of_nonneg (show 0 ≤ x / 2 by linarith)
      set t := x / 2 with ht
      have t0 : 0 < t := by positivity
      have h5 : (1 + t + t ^ 2 / 2) * (1 + t + t ^ 2 / 2) ≤ exp t * exp t := mul_le_mul h4 h4 (by positivity) (exp_pos _).le
      have h6 : 0 ≤ t * (1 + (1 - t) ^ 2) + t ^ 4 / 4 := by positivity
      have e6 : x = 2 * t := by rw [ht]; ring
      rw [h3, e6]; nlinarith
    nlinarith
  half z hz := by
    rw [largest_haz]
    have u := exp_pos (-z)
    have u1 : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have h1 := add_one_le_exp (exp (-z))
    rw [div_le_div_iff₀ (by norm_num) (by linarith)]
    have k := exp_bound' u.le u1 (n := 2) (by norm_num)
    norm_num [Finset.sum_range_succ] at k
    nlinarith
  past {a b l p} ha hlp := by
    have S : ∀ z, log (1 - largest.F z) = log 2 + log (sinh (exp (-z) / 2)) - exp (-z) / 2 := fun z => by
      have s : 0 < sinh (exp (-z) / 2) := sinh_pos_iff.mpr (by positivity)
      have : 1 - largest.F z = 2 * sinh (exp (-z) / 2) * exp (-(exp (-z) / 2)) := by
        simp only [largest]
        have e := exp_sub_one (exp (-z))
        have e1 : exp (-exp (-z)) = exp (-(exp (-z) / 2)) * exp (-(exp (-z) / 2)) := by rw [← exp_add]; congr 1; ring
        have e2 : exp (exp (-z)) * exp (-(exp (-z) / 2)) = exp (exp (-z) / 2) := by rw [← exp_add]; congr 1; ring
        have e3 : exp (exp (-z) / 2) * exp (-(exp (-z) / 2)) = 1 := by rw [← exp_add]; simp
        rw [e1, sinh_eq]; linear_combination -e3
      rw [this, log_mul (by positivity) (exp_pos _).ne', log_mul two_ne_zero s.ne', log_exp]; ring
    rw [rise, S, S]
    have m := sinh_over.1 (mem_Ioi.mpr (exp_pos (-(a * p + b)))) (mem_Ioi.mpr (exp_pos (-(a * l + b)))) (exp_le_exp.mpr (by nlinarith))
    simp only [log_exp] at m
    rw [split_exp a b l, split_exp a b p] at *
    linarith
  dens a b p := by
    have s : 0 < sinh (exp (-(a * p + b)) / 2) := sinh_pos_iff.mpr (by positivity)
    rw [largest_haz, exp_sub_one, log_div (exp_pos _).ne' (by positivity), log_mul (by positivity) (exp_pos _).ne', log_mul two_ne_zero s.ne', log_exp (exp (-(a * p + b)) / 2)]
    have k := sinh_over.2 _ (exp_pos (-(a * p + b)))
    rw [split_exp a b p] at *
    have : 0 ≤ (1 / 2 * exp (-b) * exp (-(a * p))) ^ 2 / 2 := by positivity
    linarith

end Surpyval.TruncatedBestHazards

#print axioms Surpyval.TruncatedBestHazards.tilt_enough
