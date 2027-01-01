import SurpyvalProofs.MeasureWindowWeibull

/-!
# The means of a Weibull given a window: smooth, falling in the rate, and their limits for a high rate

For Theorems 37 to 39 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`). The Weibull has the cumulative hazard `c x ^ β`; `c` is called the
rate. The window `(a, b]` has `0 ≤ a < b ≤ ∞`, and `k ≥ 1`.

* `mean_lim`: if the chances to be alive tend to those of a limit at each age but one at most, and stay below a bound whose own mean is finite, the means tend to that of the limit.
* `mean_cont`: `E[X ^ k | a < X ≤ b]` is continuous in `c` and `β` together.
* `mean_rate`: it strictly falls as `c` rises.
* `mean_fast`: it tends to `a ^ k` as `c` goes to infinity.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMomentsLimits

open MeasureWindowCrossing (Turns)
open MeasureWindowMeans MeasureWindowWeibull

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Limits of means -/

variable {a : ℝ} {b : WithTop ℝ} {k : ℕ}

/-- If the chance to be alive tends to `A` at each age but `t` at most, and has a bound whose own mean is finite, the means tend to that of `A`. -/
theorem mean_lim {σ : Type*} {l : Filter σ} [l.IsCountablyGenerated] {F : σ → WithTop ℝ → ℝ} {h : σ → ℝ → ℝ} {A B : ℝ → ℝ} {t : ℝ} (hk : 1 ≤ k)
    (hf : ∀ᶠ s in l, (∀ j ≤ k, Fits (F s) (h s) j a b) ∧ F s a < F s b) (hB : ∀ᶠ s in l, ∀ u, 0 < u → |alive (F s) a b u| ≤ B u)
    (hi : IntegrableOn (fun u => k * u ^ (k - 1) * B u) (Ioi 0)) (hA : ∀ u, 0 < u → u ≠ t → Tendsto (fun s => alive (F s) a b u) l (𝓝 (A u))) :
    Tendsto (fun s => meanPower (h s) k a b) l (𝓝 (∫ u in Ioi 0, k * u ^ (k - 1) * A u)) := by
  have e : ∀ᶠ s in l, ∫ u in Ioi 0, k * u ^ (k - 1) * alive (F s) a b u = meanPower (h s) k a b := by
    filter_upwards [hf] with s hs
    exact (meanPower_eq hk (hs.1 k le_rfl) (hs.1 0 (Nat.zero_le k)) hs.2).1.symm
  refine Tendsto.congr' e (tendsto_integral_filter_of_dominated_convergence (fun u => k * u ^ (k - 1) * B u) ?_ ?_ hi ?_)
  · filter_upwards [hf] with s hs
    exact (meanPower_eq hk (hs.1 k le_rfl) (hs.1 0 (Nat.zero_le k)) hs.2).2.aestronglyMeasurable
  · filter_upwards [hB] with s hs
    refine (ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall fun u hu => ?_)
    have hu : 0 < u := hu
    rw [norm_mul, Real.norm_of_nonneg (by positivity), Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_left (hs u hu) (by positivity)
  · refine (ae_restrict_iff' measurableSet_Ioi).mpr ?_
    filter_upwards [compl_mem_ae_iff.mpr (measure_singleton t)] with u hu h0
    exact (hA u h0 hu).const_mul _

/-- The age `t` as a law: alive up to it and not after. -/
lemma mean_step {t : ℝ} (ht : 0 ≤ t) (hk : 1 ≤ k) : ∫ u in Ioi 0, k * u ^ (k - 1) * (if u ≤ t then (1 : ℝ) else 0) = t ^ k ∧
    IntegrableOn (fun u : ℝ => k * u ^ (k - 1) * (if u ≤ t then (1 : ℝ) else 0)) (Ioi 0) := by
  have e1 : EqOn (fun u : ℝ => k * u ^ (k - 1) * (if u ≤ t then (1 : ℝ) else 0)) (fun u => k * u ^ (k - 1)) (Ioc 0 t) := fun u hu => by
    simp only [ite_eq_left hu.2, mul_one]
  have e2 : EqOn (fun u : ℝ => k * u ^ (k - 1) * (if u ≤ t then (1 : ℝ) else 0)) (fun _ => 0) (Ioi t) := fun u hu => by
    simp only [ite_eq_right (not_le.mpr (show t < u from hu)), mul_zero]
  have i1 : IntegrableOn (fun u : ℝ => k * u ^ (k - 1) * (if u ≤ t then (1 : ℝ) else 0)) (Ioc 0 t) :=
    (((continuous_const.mul (continuous_pow (k - 1))).integrableOn_Icc (a := (0 : ℝ)) (b := t)).mono_set Ioc_subset_Icc_self).congr_fun e1.symm measurableSet_Ioc
  have i2 : IntegrableOn (fun u : ℝ => k * u ^ (k - 1) * (if u ≤ t then (1 : ℝ) else 0)) (Ioi t) := integrableOn_zero.congr_fun e2.symm measurableSet_Ioi
  refine ⟨?_, by rw [← Ioc_union_Ioi_eq_Ioi ht]; exact i1.union i2⟩
  rw [← Ioc_union_Ioi_eq_Ioi ht, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i1 i2, setIntegral_congr_fun measurableSet_Ioc e1,
    setIntegral_congr_fun measurableSet_Ioi e2, integral_zero, add_zero, ← intervalIntegral.integral_of_le ht, intervalIntegral.integral_const_mul, integral_pow]
  have : ((k - 1 : ℕ) : ℝ) + 1 = k := by rw [Nat.cast_sub hk]; simp
  have hk' : (k : ℝ) ≠ 0 := by positivity
  rw [Nat.sub_add_cancel hk, zero_pow (by omega), this]
  field_simp
  ring

lemma alive_mem {F : WithTop ℝ → ℝ} (h : ∀ u : ℝ, a < u → (u : WithTop ℝ) < b → F a ≤ F u ∧ F u ≤ F b) (hF : F a < F b) (u : ℝ) :
    0 ≤ alive F a b u ∧ alive F a b u ≤ 1 := by
  rw [alive]
  split_ifs with h1 h2
  · exact ⟨zero_le_one, le_rfl⟩
  · exact ⟨le_rfl, zero_le_one⟩
  · obtain ⟨k1, k2⟩ := h u (not_le.mp h1) (not_le.mp h2)
    have := sub_pos.mpr hF
    exact ⟨div_nonneg (by linarith) this.le, (div_le_one this).mpr (by linarith)⟩

lemma alive_le_step {F : WithTop ℝ → ℝ} {b : ℝ} (h : ∀ u : ℝ, a < u → (u : WithTop ℝ) < b → F a ≤ F u ∧ F u ≤ F b) (hF : F a < F b) (hab : a < b) (u : ℝ) :
    |alive F a b u| ≤ if u ≤ b then 1 else 0 := by
  have := alive_mem (b := (b : WithTop ℝ)) h hF u
  rw [abs_of_nonneg this.1]
  split_ifs with k
  · exact this.2
  · have k := not_le.mp k
    rw [alive, ite_eq_right (not_le.mpr (hab.trans k)), ite_eq_left (WithTop.coe_le_coe.mpr k.le)]

section Weibull

variable {c β : ℝ}

lemma fail_between (hc : 0 < c) (hβ : 0 < β) (h0 : 0 ≤ a) {u : ℝ} (h1 : a < u) (h2 : (u : WithTop ℝ) < b) : fail c β a ≤ fail c β u ∧ fail c β u ≤ fail c β b :=
  ⟨(fail_lt hc hβ h0 (WithTop.coe_lt_coe.mpr h1)).le, (fail_lt hc hβ (h0.trans h1.le) h2).le⟩

/-- Without an end: alive at `u` given alive at `a`. -/
lemma alive_top (u : ℝ) : alive (fail c β) a ⊤ u = if u ≤ a then 1 else exp (-(c * (u ^ β - a ^ β))) := by
  rw [alive]
  split_ifs with h1 h2
  · rfl
  · exact absurd (top_le_iff.mp h2) WithTop.coe_ne_top
  · rw [fail_top, fail_coe, fail_coe, sub_sub_cancel, sub_sub_cancel, ← exp_sub]; congr 1; ring

lemma alive_coe {b : ℝ} (u : ℝ) : alive (fail c β) a b u = if u ≤ a then 1 else if b ≤ u then 0 else
    (exp (-(c * u ^ β)) - exp (-(c * b ^ β))) / (exp (-(c * a ^ β)) - exp (-(c * b ^ β))) := by
  rw [alive]
  simp only [WithTop.coe_le_coe, fail_coe, sub_sub_sub_cancel_left]

/-- **The means move smoothly** with the rate and the shape. -/
theorem mean_cont {σ : Type*} {l : Filter σ} [l.IsCountablyGenerated] {C B : σ → ℝ} (hc : 0 < c) (hβ : 0 < β) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (hk : 1 ≤ k)
    (hC : Tendsto C l (𝓝 c)) (hB : Tendsto B l (𝓝 β)) : Tendsto (fun s => meanPower (rate (C s) (B s)) k a b) l (𝓝 (meanPower (rate c β) k a b)) := by
  rw [(meanPower_eq hk (fits hc hβ h0 hl k) (fits hc hβ h0 hl 0) (fail_lt hc hβ h0 hl)).1]
  have c1 : ∀ᶠ s in l, c / 2 < C s := hC.eventually (lt_mem_nhds (by linarith))
  have c2 : ∀ᶠ s in l, C s < c + 1 := hC.eventually (gt_mem_nhds (by linarith))
  have b1 : ∀ᶠ s in l, β / 2 < B s := hB.eventually (lt_mem_nhds (by linarith))
  have b2 : ∀ᶠ s in l, B s < β + 1 := hB.eventually (gt_mem_nhds (by linarith))
  have pw : ∀ u : ℝ, Tendsto (fun s => exp (-(C s * u ^ B s))) l (𝓝 (exp (-(c * u ^ β)))) := fun u => by
    have h : Tendsto (fun s => u ^ B s) l (𝓝 (u ^ β)) := by
      have : ContinuousAt (fun p : ℝ × ℝ => p.1 ^ p.2) (u, β) := continuousAt_rpow (u, β) (Or.inr hβ)
      exact this.tendsto.comp ((tendsto_const_nhds (x := u)).prodMk_nhds hB)
    exact (continuous_exp.tendsto _).comp (hC.mul h).neg
  have good : ∀ᶠ s in l, (∀ j ≤ k, Fits (fail (C s) (B s)) (rate (C s) (B s)) j a b) ∧ fail (C s) (B s) a < fail (C s) (B s) b := by
    filter_upwards [c1, b1] with s h1 h2
    have p1 : 0 < C s := by linarith
    have p2 : 0 < B s := by linarith
    exact ⟨fun j _ => fits p1 p2 h0 hl j, fail_lt p1 p2 h0 hl⟩
  induction b using WithTop.recTopCoe with
  | top =>
    set K := exp ((c + 1) * max 1 a ^ (β + 1) + c / 2)
    refine mean_lim (t := 0) (B := fun u => K * exp (-(c / 2 * u ^ (β / 2)))) hk good ?_ ?_ fun u hu _ => ?_
    · filter_upwards [c1, c2, b1, b2] with s h1 h2 h3 h4 u hu
      have q1 : 0 < C s := by linarith
      have q2 : 0 < B s := by linarith
      have hm := alive_mem (F := fail (C s) (B s)) (b := ⊤) (fun u => fail_between q1 q2 h0) (fail_lt q1 q2 h0 hl) u
      rw [abs_of_nonneg hm.1]
      have big : 1 ≤ max 1 a ^ (β + 1) := one_le_rpow (le_max_left _ _) (by linarith)
      have up : ∀ v, 0 ≤ v → v ≤ max 1 a → v ^ (β / 2) ≤ max 1 a ^ (β + 1) := fun v v0 hv =>
        (rpow_le_rpow v0 hv (by linarith)).trans (rpow_le_rpow_of_exponent_le (le_max_left _ _) (by linarith))
      have early : ∀ v, 0 ≤ v → v ≤ max 1 a → 1 ≤ K * exp (-(c / 2 * v ^ (β / 2))) := fun v v0 hv => by
        rw [← exp_add]; refine one_le_exp ?_
        have := up v v0 hv
        nlinarith
      rcases le_or_gt u (max 1 a) with hu1 | hu1
      · exact hm.2.trans (early u hu.le hu1)
      · rw [alive_top, ite_eq_right (not_le.mpr ((le_max_right _ _).trans_lt hu1)), ← exp_add]
        refine exp_le_exp.mpr ?_
        have u1 : 1 ≤ u := (le_max_left _ _).trans hu1.le
        have k1 : u ^ (β / 2) ≤ u ^ B s := rpow_le_rpow_of_exponent_le u1 h3.le
        have k2 : a ^ B s ≤ max 1 a ^ (β + 1) := (rpow_le_rpow h0 (le_max_right _ _) q2.le).trans (rpow_le_rpow_of_exponent_le (le_max_left _ _) h4.le)
        have k3 : 0 ≤ u ^ (β / 2) := by positivity
        have k4 : 0 ≤ a ^ B s := by positivity
        have m1 : c / 2 * u ^ (β / 2) ≤ C s * u ^ B s := mul_le_mul h1.le k1 k3 q1.le
        have m2 : C s * a ^ B s ≤ (c + 1) * max 1 a ^ (β + 1) := mul_le_mul h2.le k2 k4 (by linarith)
        rw [mul_sub]; linarith
    · have i := (power_integrable (half_pos hc) (half_pos hβ) (q := ((k - 1 : ℕ) : ℝ)) (by have := Nat.cast_nonneg (α := ℝ) (k - 1); linarith)).const_mul (k * K)
      refine IntegrableOn.congr_fun i (fun u _ => ?_) measurableSet_Ioi
      simp only [rpow_natCast]; ring
    · by_cases h1 : u ≤ a
      · simp only [alive, ite_eq_left h1]; exact tendsto_const_nhds
      · have h2 : ¬((⊤ : WithTop ℝ) ≤ u) := not_le.mpr (WithTop.coe_lt_top u)
        have e : ∀ c β : ℝ, alive (fail c β) a ⊤ u = exp (-(c * u ^ β)) / exp (-(c * a ^ β)) := fun c β => by
          simp only [alive, ite_eq_right h1, ite_eq_right h2, fail_top, fail_coe, sub_sub_cancel]
        simp only [e]
        exact (pw u).div (pw a) (exp_pos _).ne'
  | coe b =>
    have hl' := WithTop.coe_lt_coe.mp hl
    refine mean_lim (t := 0) (B := fun u => if u ≤ b then 1 else 0) hk good ?_ (mean_step (h0.trans hl'.le) hk).2 fun u hu _ => ?_
    · filter_upwards [c1, b1] with s h1 h2 u _
      have p1 : 0 < C s := by linarith
      have p2 : 0 < B s := by linarith
      exact alive_le_step (fun u => fail_between p1 p2 h0) (fail_lt p1 p2 h0 hl) hl' u
    · simp only [alive_coe]
      split_ifs with h1 h2
      · exact tendsto_const_nhds
      · exact tendsto_const_nhds
      · have p := fail_lt hc hβ h0 hl
        rw [fail_coe, fail_coe] at p
        exact ((pw u).sub (pw b)).div ((pw a).sub (pw b)) (by linarith)

/-- In one window the means fall as the rate rises. -/
theorem mean_rate {c' : ℝ} (hc : 0 < c) (hcc : c < c') (hβ : 0 < β) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (hk : 1 ≤ k) :
    meanPower (rate c' β) k a b < meanPower (rate c β) k a b :=
  have hc' := hc.trans hcc
  meanPower_lt hk (turns_rate hc hcc hβ) (fits hc hβ h0 hl k) (fits hc hβ h0 hl 0) (fits hc' hβ h0 hl k) (fits hc' hβ h0 hl 0) (fail_lt hc hβ h0 hl) (fail_lt hc' hβ h0 hl)

/-- The chance to be alive falls as the rate rises. -/
lemma alive_rate {c' : ℝ} (hc : 0 < c) (hcc : c ≤ c') (hβ : 0 < β) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) {u : ℝ} (hu : 0 < u) :
    alive (fail c' β) a b u ≤ alive (fail c β) a b u := by
  rcases hcc.eq_or_lt with rfl | hcc
  · exact le_rfl
  have hc' := hc.trans hcc
  have p := fail_lt hc' hβ h0 hl
  have := alive_sub h0 hl (fail_lt hc hβ h0 hl) p hu
  have hp0 : pt 0 ≤ pt a := (pt_le_iff le_rfl h0).mpr h0
  have := div_nonneg (MeasureWindowCrossing.above_nonneg (a := pt a) (b := endPt h0 hl) (u := pt u) (turns_rate hc hcc hβ) hp0) (sub_pos.mpr p).le
  linarith

/-- **A high rate**: the laws gather at the starts of their windows. -/
theorem mean_fast (hβ : 0 < β) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (hk : 1 ≤ k) : Tendsto (fun c => meanPower (rate c β) k a b) atTop (𝓝 (a ^ k)) := by
  rw [← (mean_step h0 hk).1]
  have f1 := meanPower_eq hk (fits one_pos hβ h0 hl k) (fits one_pos hβ h0 hl 0) (fail_lt one_pos hβ h0 hl)
  refine mean_lim (t := 0) (F := fun c => fail c β) (B := fun u => alive (fail 1 β) a b u) hk ?_ ?_ f1.2 fun u hu _ => ?_
  · filter_upwards [eventually_gt_atTop 0] with c hc
    exact ⟨fun j _ => fits hc hβ h0 hl j, fail_lt hc hβ h0 hl⟩
  · filter_upwards [eventually_ge_atTop 1] with c hc u hu
    have hc0 : 0 < c := by linarith
    rw [abs_of_nonneg (alive_mem (fun u => fail_between hc0 hβ h0) (fail_lt hc0 hβ h0 hl) u).1]
    exact alive_rate one_pos hc hβ h0 hl hu
  · by_cases h1 : u ≤ a
    · simp only [alive, ite_eq_left h1]; exact tendsto_const_nhds
    · have ha := not_le.mp h1
      have d := sub_pos.mpr (rpow_lt_rpow h0 ha hβ)
      have t : Tendsto (fun c : ℝ => exp (-(c * (u ^ β - a ^ β)))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const d)
      simp only [ite_eq_right h1]
      refine squeeze_zero' (g := fun c => exp (-(c * (u ^ β - a ^ β)))) ?_ ?_ t
      · filter_upwards [eventually_gt_atTop 0] with c hc
        exact (alive_mem (fun u => fail_between hc hβ h0) (fail_lt hc hβ h0 hl) u).1
      · filter_upwards [eventually_gt_atTop 0] with c hc
        induction b using WithTop.recTopCoe with
        | top => rw [alive_top, ite_eq_right h1]
        | coe b =>
          have hl' := WithTop.coe_lt_coe.mp hl
          rw [alive_coe, ite_eq_right h1]
          split_ifs with h2
          · exact (exp_pos _).le
          · have p := fail_lt hc hβ h0 hl
            rw [fail_coe, fail_coe] at p
            have e : exp (-(c * u ^ β)) = exp (-(c * (u ^ β - a ^ β))) * exp (-(c * a ^ β)) := by rw [← exp_add]; congr 1; ring
            have e1 : exp (-(c * (u ^ β - a ^ β))) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (mul_pos hc d).le)
            rw [div_le_iff₀ (by linarith), e]
            nlinarith [exp_pos (-(c * b ^ β))]

end Weibull

end Surpyval.MeasureWindowMomentsLimits

#print axioms Surpyval.MeasureWindowMomentsLimits.mean_lim
#print axioms Surpyval.MeasureWindowMomentsLimits.mean_cont
#print axioms Surpyval.MeasureWindowMomentsLimits.mean_rate
#print axioms Surpyval.MeasureWindowMomentsLimits.mean_fast
