import SurpyvalProofs.CountingPeaksEnds

/-!
# One right truncation: the ridge as a function of one number

For **Theorem 9** of `docs/proofs/counting_peaks.rst`. `p` are the weights of the failures, with the sum 1, and `w i = log (T / x i) ≥ 0`. `u i = e ^ (-b w i)` is the page's `(x i / T) ^ b`, and `S0`, `b S1`, `b ^ 2 S2` its `M`, `M₁`, `M₂`. `cT b` is the
cumulative hazard at `T` on the ridge, the number with `m(-c) = M`, and `slopeT b` the page's `b g / n`.

* `bend_bound`: `(M log M) ^ 2 (1 / m' - c / M) < 1` for `c ≥ 3`. The page has it by enclosures up to 20; here it is a polynomial in `e ^ c` with coefficients above 0;
* `slope_falls`: at a zero of the slope with `c ≥ 3` the slope falls;
* `one_zero`: so there is at most one, and one if the slope is above 0 where `c = 3`.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksCurveEnd

open CountingPeaksWatched CountingPeaksEnds

/-! ## The inequality in `c` alone -/

lemma ss_eq {c : ℝ} (hc : 0 < c) : ss c = 1 / c ^ 2 - exp c / (exp c - 1) ^ 2 := by
  have h := chi_eq hc.ne'
  have e1 : (0:ℝ) < exp c - 1 := by linarith [add_one_lt_exp hc.ne']
  have e2 : 0 < sinh (c / 2) := sinh_pos_iff.mpr (by linarith)
  have e3 : (2 * sinh (c / 2)) ^ 2 * exp c = (exp c - 1) ^ 2 := by
    rw [sinh_eq]
    have h1 : exp c = exp (c / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have h2 : exp (c / 2) * exp (-(c / 2)) = 1 := by rw [← exp_add]; simp
    rw [h1]
    linear_combination (exp (c / 2) * exp (-(c / 2)) + 1 - 2 * exp (c / 2) ^ 2) * h2
  have h' : c ^ 2 * ss c = 1 - (c / 2 / sinh (c / 2)) ^ 2 := h
  have e4 : (c / 2 / sinh (c / 2)) ^ 2 = c ^ 2 * exp c / (exp c - 1) ^ 2 := by rw [← e3]; field_simp
  rw [e4] at h'
  have : ss c = (c ^ 2 * ss c) / c ^ 2 := by field_simp
  rw [this, h']; field_simp

/-- What is left of the inequality, for `E = e ^ c` and `L ≥ log c`: a polynomial with coefficients above 0 in `y = c - 3` and in what `E` is above a lower bound. -/
lemma poly_pos {y t : ℝ} (hy : 0 ≤ y) (ht : 0 ≤ t) {E : ℝ} (hE : E = 20.08 * (1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24) + t) :
    0 < E - 1 - (3 + y) ∧ 0 < (E - 1) ^ 2 - (3 + y) ^ 2 * E ∧ (1.0987 + y / 3) ^ 2 * (3 + y) * (E - 1) * ((3 + y) * E - E + 1) < (E - 1 - (3 + y)) * ((E - 1) ^ 2 - (3 + y) ^ 2 * E) := by
  subst hE
  refine ⟨?_, ?_, ?_⟩
  · have : 20.08 * (1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24) + t - 1 - (3 + y) = 16.08 + 19.08 * y + 20.08 * (y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24) + t := by ring
    rw [this]; positivity
  · rw [← sub_pos, sub_zero]; ring_nf; positivity
  · rw [← sub_pos]; ring_nf; positivity

/-- **The inequality of Theorem 9**, for every `c ≥ 3`. -/
theorem bend_bound {c : ℝ} (hc : 3 ≤ c) : (mm c * log (mm c)) ^ 2 * (1 / ss c - c / mm c) < 1 := by
  have c0 : 0 < c := by linarith
  set E := exp c with hEd
  obtain ⟨y, rfl⟩ : ∃ y, c = 3 + y := ⟨c - 3, by ring⟩
  have hy : 0 ≤ y := by linarith
  have hE : 20.08 * (1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24) ≤ E := by
    have h1 := sum_le_exp_of_nonneg hy 5
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h1
    have h2 : (20.08:ℝ) ≤ exp 3 := by
      have := exp_one_gt_d9
      have e : exp 3 = exp 1 ^ 3 := by rw [← exp_natCast_mul]; norm_num
      rw [e]; calc (20.08:ℝ) ≤ 2.7182818283 ^ 3 := by norm_num
        _ ≤ _ := by gcongr
    rw [hEd, exp_add]
    refine mul_le_mul h2 (le_trans (le_of_eq ?_) h1) (by positivity) (by positivity)
    push_cast; ring
  obtain ⟨d2, d1, key⟩ := poly_pos hy (sub_nonneg.mpr hE) (E := E) (by ring)
  set c := 3 + y with hcd
  have e0 : 0 < E - 1 := by linarith
  have hL : log c ≤ 1.0987 + y / 3 := by
    have h3 : log c = log 3 + log (1 + y / 3) := by rw [← log_mul (by norm_num) (by positivity)]; congr 1; rw [hcd]; ring
    have h4 : log (1 + y / 3) ≤ y / 3 := by linarith [log_le_sub_one_of_pos (show (0:ℝ) < 1 + y / 3 by positivity)]
    have h5 : log 3 < 1.0987 := by
      rw [log_lt_iff_lt_exp (by norm_num)]
      have h6 := sum_le_exp_of_nonneg (show (0:ℝ) ≤ 1.0987 by norm_num) 10
      simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h6
      refine lt_of_lt_of_le ?_ h6
      norm_num
    linarith
  have L0 : 0 < log c := log_pos (by linarith)
  have em : mm c = 1 / c - 1 / (E - 1) := mm_eq c0.ne'
  have es : ss c = 1 / c ^ 2 - E / (E - 1) ^ 2 := ss_eq c0
  have m0 := (mm_mem c).1
  have s0 := ss_pos c
  have mle : mm c ≤ 1 / c := by rw [em]; linarith [show 0 < 1 / (E - 1) by positivity]
  -- `M log M` at most as at `1 / c`
  have ml : |mm c * log (mm c)| ≤ log c / c := by
    have hneg : log (mm c) < 0 := log_neg m0 (mm_mem c).2
    rw [abs_of_neg (mul_neg_of_pos_of_neg m0 hneg)]
    -- the tangent of `- u log u` at `1 / c`
    have h1 : log (1 / c / mm c) ≤ 1 / c / mm c - 1 := log_le_sub_one_of_pos (by positivity)
    rw [log_div (by positivity) m0.ne', one_div, log_inv] at h1
    have h2 : 1 ≤ log c := by
      rw [le_log_iff_exp_le c0]; linarith [exp_one_lt_d9]
    have h3 : mm c * (-log c - log (mm c)) ≤ c⁻¹ - mm c := by
      have := mul_le_mul_of_nonneg_left h1 m0.le
      have e : mm c * (c⁻¹ / mm c - 1) = c⁻¹ - mm c := by field_simp
      rwa [e] at this
    have h4 : (log c - 1) * mm c ≤ (log c - 1) * c⁻¹ := mul_le_mul_of_nonneg_left (by rw [← one_div]; exact mle) (by linarith)
    rw [div_eq_mul_inv]; nlinarith
  have sq : (mm c * log (mm c)) ^ 2 ≤ (log c / c) ^ 2 := sq_le_sq' (by linarith [neg_abs_le (mm c * log (mm c)), ml]) ((le_abs_self _).trans ml)
  have br : 1 / ss c - c / mm c = c ^ 2 * ((E - 1) * c * (c * E - E + 1) / (((E - 1) ^ 2 - c ^ 2 * E) * (E - 1 - c))) := by
    have e1 : ss c = ((E - 1) ^ 2 - c ^ 2 * E) / (c ^ 2 * (E - 1) ^ 2) := by rw [es]; field_simp
    have e2 : mm c = (E - 1 - c) / (c * (E - 1)) := by rw [em]; field_simp
    have e3 : ∀ D₁ D₂ : ℝ, 0 < D₁ → 0 < D₂ → 1 / (D₁ / (c ^ 2 * (E - 1) ^ 2)) - c / (D₂ / (c * (E - 1))) = c ^ 2 * ((E - 1) * ((E - 1) * D₂ - D₁) / (D₁ * D₂)) := fun D₁ D₂ h1 h2 => by field_simp
    rw [e1, e2, e3 _ _ d1 d2, show (E - 1) * (E - 1 - c) - ((E - 1) ^ 2 - c ^ 2 * E) = c * (c * E - E + 1) by ring, mul_assoc (E - 1) c]
  have num : 0 < c * E - E + 1 := by have : 0 < (c - 1) * E := mul_pos (by linarith) (by linarith); linarith
  have brp : 0 ≤ 1 / ss c - c / mm c := by rw [br]; positivity
  calc (mm c * log (mm c)) ^ 2 * (1 / ss c - c / mm c) ≤ (log c / c) ^ 2 * (1 / ss c - c / mm c) := mul_le_mul_of_nonneg_right sq brp
    _ = log c ^ 2 * ((E - 1) * c * (c * E - E + 1)) / ((E - 1 - c) * ((E - 1) ^ 2 - c ^ 2 * E)) := by rw [br]; field_simp
    _ < 1 := by
      rw [div_lt_one (mul_pos d2 d1)]
      refine lt_of_le_of_lt ?_ key
      have : log c ^ 2 ≤ (1.0987 + y / 3) ^ 2 := by gcongr
      calc log c ^ 2 * ((E - 1) * c * (c * E - E + 1)) ≤ (1.0987 + y / 3) ^ 2 * ((E - 1) * c * (c * E - E + 1)) := by gcongr
        _ = _ := by ring

/-! ## The ridge -/

/-- The mean `m(-c)` takes each value between 0 and 1. -/
lemma mm_takes {M : ℝ} (h0 : 0 < M) (h1 : M < 1) : ∃ c, mm c = M := by
  have c : Continuous mm := continuous_iff_continuousAt.mpr fun w => (hasDeriv_mm w).continuousAt
  obtain ⟨a, ha⟩ := (mm_limits.1.eventually_const_lt h1).exists
  obtain ⟨b, hb⟩ := (mm_limits.2.eventually_lt_const h0).exists
  obtain ⟨z, -, hz⟩ := intermediate_value_uIcc (c.continuousOn (s := uIcc b a)) (show M ∈ uIcc (mm b) (mm a) from Icc_subset_uIcc ⟨hb.le, ha.le⟩)
  exact ⟨z, hz⟩

open Classical in
/-- The `c` with `m(-c) = M`. -/
noncomputable def rootT (M : ℝ) : ℝ := if h : ∃ c, mm c = M then h.choose else 0

lemma rootT_spec {M : ℝ} (h0 : 0 < M) (h1 : M < 1) : mm (rootT M) = M := by
  have h := mm_takes h0 h1
  unfold rootT; rw [dite_eq_left h]; exact h.choose_spec

lemma rootT_eq (c : ℝ) : rootT (mm c) = c := mm_anti.injective (rootT_spec (mm_mem c).1 (mm_mem c).2)

lemma hasDeriv_rootT {M : ℝ} (h0 : 0 < M) (h1 : M < 1) : HasDerivAt rootT (-ss (rootT M))⁻¹ M := by
  have near : ∀ᶠ y in 𝓝 M, 0 < y ∧ y < 1 := (eventually_gt_nhds h0).and (eventually_lt_nhds h1)
  have c : ContinuousAt rootT M := by
    refine Metric.continuousAt_iff'.mpr fun ε he => ?_
    have a1 : mm (rootT M + ε) < M := by conv_rhs => rw [← rootT_spec h0 h1]
                                         exact mm_anti (by linarith)
    have a2 : M < mm (rootT M - ε) := by conv_lhs => rw [← rootT_spec h0 h1]
                                         exact mm_anti (by linarith)
    filter_upwards [near, eventually_gt_nhds a1, eventually_lt_nhds a2] with y hy b1 b2
    rw [← rootT_spec hy.1 hy.2] at b1 b2
    have c1 := mm_anti.lt_iff_gt.mp b1
    have c2 := mm_anti.lt_iff_gt.mp b2
    rw [Real.dist_eq, abs_lt]; constructor <;> linarith
  exact HasDerivAt.of_local_left_inverse c (hasDeriv_mm _) (neg_ne_zero.mpr (ss_pos _).ne') (near.mono fun y hy => rootT_spec hy.1 hy.2)

/-- Weights with the sum 1, and distances from the end, none below 0 and two of them different. -/
structure Dist {ι : Type*} [Fintype ι] (p w : ι → ℝ) : Prop where
  pos : ∀ i, 0 < p i
  one : ∑ i, p i = 1
  nonneg : ∀ i, 0 ≤ w i
  two : ∃ i j, w i ≠ w j

variable {ι : Type*} [Fintype ι] {p w : ι → ℝ} {b : ℝ}

/-- The page's `M`, `M₁ / b` and `M₂ / b ^ 2`. -/
noncomputable def mom (p w : ι → ℝ) (k : ℕ) (b : ℝ) : ℝ := ∑ i, p i * w i ^ k * exp (-(b * w i))
/-- The cumulative hazard at `T` on the ridge. -/
noncomputable def cT (p w : ι → ℝ) (b : ℝ) : ℝ := rootT (mom p w 0 b)
/-- The page's `b g / n`: `1 - v̄ + c M₁`. -/
noncomputable def slopeT (p w : ι → ℝ) (b : ℝ) : ℝ := 1 - b * ∑ i, p i * w i + cT p w b * (b * mom p w 1 b)

lemma hasDeriv_mom (k : ℕ) (b : ℝ) : HasDerivAt (mom p w k) (-mom p w (k + 1) b) b := by
  have : HasDerivAt (fun b => ∑ i, p i * w i ^ k * exp (-(b * w i))) (∑ i, p i * w i ^ k * (exp (-(b * w i)) * -(1 * w i))) b :=
    HasDerivAt.fun_sum fun i _ => (((hasDerivAt_id b).mul_const (w i)).neg.exp).const_mul _
  refine this.congr_deriv ?_
  unfold mom; rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring

lemma some_far (D : Dist p w) : ∃ i, 0 < w i := by
  obtain ⟨i, j, h⟩ := D.two
  rcases (D.nonneg i).eq_or_lt with e | e
  · exact ⟨j, lt_of_le_of_ne (D.nonneg j) fun e' => h (by rw [← e, ← e'])⟩
  · exact ⟨i, e⟩

lemma mom_nonneg (D : Dist p w) (k : ℕ) (b : ℝ) : 0 ≤ mom p w k b := Finset.sum_nonneg fun i _ => mul_nonneg (mul_nonneg (D.pos i).le (pow_nonneg (D.nonneg i) _)) (exp_pos _).le

lemma mom_pos (D : Dist p w) (k : ℕ) (b : ℝ) : 0 < mom p w k b := by
  obtain ⟨i, hi⟩ := some_far D
  exact Finset.sum_pos' (fun i _ => mul_nonneg (mul_nonneg (D.pos i).le (pow_nonneg (D.nonneg i) _)) (exp_pos _).le) ⟨i, Finset.mem_univ _, mul_pos (mul_pos (D.pos i) (pow_pos hi _)) (exp_pos _)⟩

lemma mom_anti (D : Dist p w) : StrictAnti (mom p w 0) := strictAnti_of_deriv_neg fun b => by rw [(hasDeriv_mom 0 b).deriv]; exact neg_neg_of_pos (mom_pos D _ b)

lemma mom_lt_one (D : Dist p w) (hb : 0 < b) : mom p w 0 b < 1 := by
  have h := mom_anti D hb
  have : mom p w 0 0 = 1 := by unfold mom; simpa using D.one
  rwa [this] at h

lemma cT_spec (D : Dist p w) (hb : 0 < b) : mm (cT p w b) = mom p w 0 b := rootT_spec (mom_pos D 0 b) (mom_lt_one D hb)

/-- **Theorem 9**, its first claim: `c` rises with the shape along the ridge. -/
theorem cT_rises (D : Dist p w) : StrictMonoOn (cT p w) (Ioi 0) := fun a ha b hb hab => by
  have h := mom_anti D hab
  rw [← cT_spec D ha, ← cT_spec D hb] at h
  exact mm_anti.lt_iff_gt.mp h

lemma hasDeriv_cT (D : Dist p w) (hb : 0 < b) : HasDerivAt (cT p w) (mom p w 1 b / ss (cT p w b)) b := by
  have h := (hasDeriv_rootT (mom_pos D 0 b) (mom_lt_one D hb)).comp b (hasDeriv_mom 0 b)
  refine h.congr_deriv ?_
  rw [inv_neg, neg_mul_neg]; unfold cT; ring

/-- The slope of `b g / n`. -/
noncomputable def bendT (p w : ι → ℝ) (b : ℝ) : ℝ := -∑ i, p i * w i + (mom p w 1 b / ss (cT p w b) * (b * mom p w 1 b) + cT p w b * (mom p w 1 b - b * mom p w 2 b))

lemma hasDeriv_slopeT (D : Dist p w) (hb : 0 < b) : HasDerivAt (slopeT p w) (bendT p w b) b := by
  have h := (((hasDerivAt_id b).mul_const (∑ i, p i * w i)).const_sub 1).add ((hasDeriv_cT D hb).mul ((hasDerivAt_id b).mul (hasDeriv_mom (p := p) (w := w) 1 b)))
  refine h.congr_deriv ?_
  unfold bendT; simp only [Pi.mul_apply, id_eq]; ring

/-- Two bounds for `M₁`: by Cauchy and Schwarz, and as `- u log u` is concave. -/
lemma first_le (D : Dist p w) (hb : 0 < b) : (b * mom p w 1 b) ^ 2 ≤ mom p w 0 b * (b ^ 2 * mom p w 2 b) ∧ b * mom p w 1 b ≤ -(mom p w 0 b * log (mom p w 0 b)) := by
  constructor
  · have h := Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul Finset.univ (r := fun i => p i * w i ^ 1 * exp (-(b * w i))) (f := fun i => p i * w i ^ 0 * exp (-(b * w i))) (g := fun i => p i * w i ^ 2 * exp (-(b * w i)))
      (fun i _ => mul_nonneg (mul_nonneg (D.pos i).le (pow_nonneg (D.nonneg i) _)) (exp_pos _).le) (fun i _ => mul_nonneg (mul_nonneg (D.pos i).le (pow_nonneg (D.nonneg i) _)) (exp_pos _).le) (fun i _ => le_of_eq (by ring))
    have h : mom p w 1 b ^ 2 ≤ mom p w 0 b * mom p w 2 b := h
    calc (b * mom p w 1 b) ^ 2 = b ^ 2 * mom p w 1 b ^ 2 := by ring
      _ ≤ b ^ 2 * (mom p w 0 b * mom p w 2 b) := by gcongr
      _ = _ := by ring
  · have h := concaveOn_negMulLog.le_map_sum (t := Finset.univ) (w := p) (p := fun i => exp (-(b * w i))) (fun i _ => (D.pos i).le) D.one (fun i _ => (exp_pos _).le)
    simp only [smul_eq_mul, negMulLog, log_exp] at h
    have e1 : ∑ i, p i * exp (-(b * w i)) = mom p w 0 b := Finset.sum_congr rfl fun i _ => by ring
    have e2 : ∑ i, p i * (-exp (-(b * w i)) * -(b * w i)) = b * mom p w 1 b := by unfold mom; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [e1, e2] at h; linarith

/-- **Theorem 9**: where `c ≥ 3` the slope falls at each of its zeros. -/
theorem slope_falls (D : Dist p w) (hb : 0 < b) (hc : 3 ≤ cT p w b) (h0 : slopeT p w b = 0) : bendT p w b < 0 := by
  obtain ⟨h1, h2⟩ := first_le D hb
  have hm := cT_spec D hb
  have bd := bend_bound hc
  have c0 : 0 < cT p w b := by linarith
  have s0 := ss_pos (cT p w b)
  have M0 := mom_pos D 0 b
  have m1 := mom_pos D 1 b
  rw [hm] at bd
  set M := mom p w 0 b
  set M₁ := b * mom p w 1 b with hM1
  set c := cT p w b with hcd
  have p1 : 0 < M₁ := mul_pos hb m1
  have e : b * bendT p w b = -1 - c * (b ^ 2 * mom p w 2 b) + M₁ ^ 2 / ss c := by
    have h0 : 1 - b * ∑ i, p i * w i + c * M₁ = 0 := h0
    unfold bendT; rw [← hcd]
    have : b * (-∑ i, p i * w i + (mom p w 1 b / ss c * (b * mom p w 1 b) + c * (mom p w 1 b - b * mom p w 2 b))) = -(b * ∑ i, p i * w i) + M₁ ^ 2 / ss c + c * M₁ - c * (b ^ 2 * mom p w 2 b) := by rw [hM1]; ring
    rw [this]; linarith
  have h3 : c * (M₁ ^ 2 / M) ≤ c * (b ^ 2 * mom p w 2 b) := mul_le_mul_of_nonneg_left (by rw [div_le_iff₀ M0]; linarith) c0.le
  have h4 : M₁ ^ 2 ≤ (M * log M) ^ 2 := by rw [← neg_sq (M * log M)]; gcongr
  have h5 : -1 + M₁ ^ 2 * (1 / ss c - c / M) < 0 := by
    by_cases hp : 0 ≤ 1 / ss c - c / M
    · have := mul_le_mul_of_nonneg_right h4 hp; linarith
    · have := mul_neg_of_pos_of_neg (show 0 < M₁ ^ 2 by positivity) (not_le.mp hp); linarith
  have h6 : M₁ ^ 2 * (1 / ss c - c / M) = M₁ ^ 2 / ss c - c * (M₁ ^ 2 / M) := by ring
  have : b * bendT p w b < 0 := by rw [e]; linarith
  exact (mul_neg_iff.mp this).elim (fun h => h.2) fun h => absurd h.1 hb.not_gt

/-- The slope is below 0 in the end. -/
lemma slope_ends (D : Dist p w) : ∃ B, 0 < B ∧ ∀ b, B ≤ b → 0 < cT p w b → slopeT p w b < 0 := by
  classical
  have : Nonempty ι := by obtain ⟨i, -⟩ := D.two; exact ⟨i⟩
  obtain ⟨j, hj⟩ := Finite.exists_min w
  have gap : 0 < ∑ i, p i * w i - w j := by
    have e : ∑ i, p i * w i - w j = ∑ i, p i * (w i - w j) := by
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, D.one, one_mul]
    rw [e]
    obtain ⟨k, hk⟩ : ∃ k, w k ≠ w j := by
      by_contra hc
      push Not at hc
      obtain ⟨a, b, h⟩ := D.two
      exact h ((hc a).trans (hc b).symm)
    exact Finset.sum_pos' (fun i _ => mul_nonneg (D.pos i).le (sub_nonneg.mpr (hj i))) ⟨k, Finset.mem_univ _, mul_pos (D.pos k) (sub_pos.mpr (lt_of_le_of_ne (hj k) hk.symm))⟩
  set d := ∑ i, p i * w i - w j with hd
  have pj1 : p j ≤ 1 := by rw [← D.one]; exact Finset.single_le_sum (fun i _ => (D.pos i).le) (Finset.mem_univ j)
  have lp : log (p j) ≤ 0 := log_nonpos (D.pos j).le pj1
  refine ⟨(2 - log (p j)) / d, div_pos (by linarith) gap, fun b hb hc => ?_⟩
  have b0 : 0 < b := lt_of_lt_of_le (div_pos (by linarith) gap) hb
  have hM := cT_spec D b0
  have M0 := mom_pos D 0 b
  have l1 : p j * exp (-(b * w j)) ≤ mom p w 0 b := by
    have := Finset.single_le_sum (f := fun i => p i * w i ^ 0 * exp (-(b * w i))) (fun i _ => mul_nonneg (mul_nonneg (D.pos i).le (pow_nonneg (D.nonneg i) _)) (exp_pos _).le) (Finset.mem_univ j)
    have e : p j * w j ^ 0 * exp (-(b * w j)) = p j * exp (-(b * w j)) := by ring
    rw [← e]; exact this
  have l2 : log (p j) - b * w j ≤ log (mom p w 0 b) := by
    have := log_le_log (mul_pos (D.pos j) (exp_pos _)) l1
    rwa [log_mul (D.pos j).ne' (exp_pos _).ne', log_exp, ← sub_eq_add_neg] at this
  have l3 : cT p w b * (b * mom p w 1 b) ≤ -log (mom p w 0 b) := by
    have h2 := (first_le D b0).2
    have ps := (CountingPeaksWindows.psi_lt_one hc).2
    have e : psi (cT p w b) = cT p w b * mom p w 0 b := by rw [← hM]; rfl
    rw [e] at ps
    have ln : 0 ≤ -log (mom p w 0 b) := neg_nonneg.mpr (log_nonpos M0.le (mom_lt_one D b0).le)
    calc cT p w b * (b * mom p w 1 b) ≤ cT p w b * -(mom p w 0 b * log (mom p w 0 b)) := by gcongr
      _ = (cT p w b * mom p w 0 b) * -log (mom p w 0 b) := by ring
      _ ≤ 1 * -log (mom p w 0 b) := by gcongr
      _ = _ := one_mul _
  have l4 : 2 - log (p j) ≤ b * d := (div_le_iff₀ gap).mp hb
  unfold slopeT
  have : b * d = b * ∑ i, p i * w i - b * w j := by rw [hd]; ring
  linarith

/-- A function that falls at each of its zeros has one zero at most. -/
lemma one_falling {f f' : ℝ → ℝ} {x y : ℝ} (hxy : x < y) (hd : ∀ t ∈ Icc x y, HasDerivAt f (f' t) t) (hf : ∀ t ∈ Icc x y, f t = 0 → f' t < 0) (hx : f x = 0) (hy : f y = 0) : False := by
  have low := image_le_of_deriv_right_lt_deriv_boundary (f := f) (f' := f') (a := x) (b := y) (fun t ht => (hd t ht).continuousAt.continuousWithinAt) (fun t ht => (hd t (Ico_subset_Icc_self ht)).hasDerivWithinAt) (B := fun _ => 0) (B' := fun _ => 0) hx.le
    (fun t => hasDerivAt_const t 0) fun t ht h => hf t (Ico_subset_Icc_self ht) h
  have my := right_mem_Icc.mpr hxy.le
  have sl := (hasDerivAt_iff_tendsto_slope.mp (hd y my)).eventually_lt_const (hf y my hy)
  have sl2 : ∀ᶠ t in 𝓝[<] y, slope f y t < 0 := sl.filter_mono (nhdsWithin_mono _ fun t ht => ne_of_lt ht)
  obtain ⟨t, h1, h2⟩ := (sl2.and (Ico_mem_nhdsLT hxy)).exists
  rw [slope_def_field, hy, sub_zero, div_neg_iff] at h1
  have h3 := low ⟨h2.1, h2.2.le⟩
  rcases h1 with h1 | h1 <;> linarith [h1.1, h1.2, h2.2, h3]

/-- **Theorem 9**: at most one zero of the slope has `c ≥ 3`, and exactly one if the slope is above 0 where `c = 3`. -/
theorem one_zero (D : Dist p w) : (∀ b b', 0 < b → 0 < b' → 3 ≤ cT p w b → 3 ≤ cT p w b' → slopeT p w b = 0 → slopeT p w b' = 0 → b = b') ∧
    ∀ b₃, 0 < b₃ → cT p w b₃ = 3 → 0 < slopeT p w b₃ → ∃ b, b₃ < b ∧ slopeT p w b = 0 := by
  constructor
  · have key : ∀ b b', 0 < b → 3 ≤ cT p w b → slopeT p w b = 0 → slopeT p w b' = 0 → ¬b < b' := fun b b' hb hc h h' hlt =>
      one_falling (f := slopeT p w) (f' := bendT p w) hlt (fun t ht => hasDeriv_slopeT D (hb.trans_le ht.1))
        (fun t ht => slope_falls D (hb.trans_le ht.1) (hc.trans ((cT_rises D).monotoneOn hb (hb.trans_le ht.1) ht.1))) h h'
    intro b b' hb hb' hc hc' h h'
    exact le_antisymm (not_lt.mp (key b' b hb' hc' h' h)) (not_lt.mp (key b b' hb hc h h'))
  · intro b₃ h3 hc hs
    obtain ⟨B, hB, neg⟩ := slope_ends D
    set u := max B (b₃ + 1)
    have hu : b₃ < u := lt_of_lt_of_le (by linarith) (le_max_right _ _)
    have cu : 0 < cT p w u := by have := cT_rises D h3 (h3.trans hu) hu; linarith
    obtain ⟨z, hz, e⟩ := intermediate_value_Icc' hu.le (fun t ht => (hasDeriv_slopeT D (h3.trans_le ht.1)).continuousAt.continuousWithinAt) (show (0:ℝ) ∈ Icc (slopeT p w u) (slopeT p w b₃) from ⟨(neg u (le_max_left _ _) cu).le, hs.le⟩)
    exact ⟨z, lt_of_le_of_ne hz.1 fun h => by rw [← h] at e; linarith, e⟩

end Surpyval.CountingPeaksCurveEnd

#print axioms Surpyval.CountingPeaksCurveEnd.bend_bound
#print axioms Surpyval.CountingPeaksCurveEnd.one_zero
