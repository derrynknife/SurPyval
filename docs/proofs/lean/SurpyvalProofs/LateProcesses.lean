import SurpyvalProofs.LateMeasureExists

/-!
# Laws and processes with a rate that grows as `exp (θ g)`

The list after Theorem 6 of `docs/proofs/weibull_direct_late.rst`. Each has the rate `μ k(t) exp (θ g(t))`. `ν` is the time under watch with the density `n(t) k(t)`, on the values of `g`; `events` of them have the mean `m` of `g`. By `score_best_iff` in `LateMeasure.lean` the best `θ` is a root of `off ν m`, for whatever
`θ` are allowed, and here is when there is one.

* `rising_exists`, `falling_exists`: among the numbers above 0, and among those below 0. So for a Gompertz of which only a rising hazard is allowed, and for the processes that can only slow down.
* `cox_lewis`, `goel_okumoto`, `yamada`, `rayleigh`: one system from 0 to `T`: the plain mean of `g` is `T / 2`, `T / 2`, `2 T / 3` and `T ^ 2 / 2`.
* `one_covariate`: an Exponential with one covariate.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateProcesses

open LateMeasure

variable {ν : Measure ℝ} {al M : ℝ} (h : Inside ν al M) (hal : ∀ a, al < a → ¬∀ᵐ x ∂ν, a ≤ x) (hM : ∀ a, a < M → ¬∀ᵐ x ∂ν, x ≤ a)

/-- There is a best answer among the parameters of `I`. -/
def HasBest (ν : Measure ℝ) (I : Set ℝ) (events m : ℝ) : Prop :=
  ∃ θ ∈ I, ∃ rate, 0 < rate ∧ ∀ θ' ∈ I, ∀ rate', 0 < rate' → score ν events m θ' rate' ≤ score ν events m θ rate

lemma hasBest_iff {I : Set ℝ} (H : Watched ν I) {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest ν I events m ↔ ∃ θ ∈ I, off ν m θ = 0 := by
  constructor
  · rintro ⟨θ, hθ, rate, hr, hbest⟩
    exact ⟨θ, hθ, ((score_best_iff H he m θ rate).mp ⟨hθ, hr, hbest⟩).2.1⟩
  · rintro ⟨θ, hθ, h0⟩
    obtain ⟨-, h2, h3⟩ := (score_best_iff H he m θ (events / whole ν θ)).mpr ⟨hθ, h0, rfl⟩
    exact ⟨θ, hθ, _, h2, h3⟩

include h hal hM

lemma mean_between : al < tiltMean ν (fun x => x) 0 ∧ tiltMean ν (fun x => x) 0 < M := (root_within h _ hal hM).mp ⟨0, sub_self _⟩

/-- **Any number allowed**: exactly if the events' mean is strictly between the least and the greatest value under watch. -/
theorem any_exists {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest ν Set.univ events m ↔ al < m ∧ m < M := by
  rw [hasBest_iff h.watched he, ← root_within h m hal hM]; simp

/-- **Only a rising rate allowed**: exactly if the events come later in the mean than the time under watch, and not all at its last moment. -/
theorem rising_exists {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest ν (Set.Ioi 0) events m ↔ tiltMean ν (fun x => x) 0 < m ∧ m < M := by
  rw [hasBest_iff h.watched_pos he]
  constructor
  · rintro ⟨θ, hθ, h0⟩
    have k := (root_within_pos h m h0).1.mp hθ
    exact ⟨sub_neg.mp k, ((root_within h m hal hM).mp ⟨θ, h0⟩).2⟩
  · rintro ⟨k1, k2⟩
    obtain ⟨θ, h0⟩ := (root_within h m hal hM).mpr ⟨(mean_between h hal hM).1.trans k1, k2⟩
    exact ⟨θ, (root_within_pos h m h0).1.mpr (sub_neg.mpr k1), h0⟩

/-- **Only a falling rate allowed**: exactly if the events come earlier in the mean than the time under watch, and not all at its first moment. -/
theorem falling_exists {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest ν (Set.Iio 0) events m ↔ al < m ∧ m < tiltMean ν (fun x => x) 0 := by
  have H : Watched ν (Set.Iio 0) := ⟨isOpen_Iio, convex_Iio 0, fun b _ => h.watched.int b (mem_univ b), h.watched.ne, h.var⟩
  have mono := h.mono m
  rw [hasBest_iff H he]
  constructor
  · rintro ⟨θ, hθ, h0⟩
    have k : off ν m θ < off ν m 0 := mono hθ
    rw [h0] at k
    exact ⟨((root_within h m hal hM).mp ⟨θ, h0⟩).1, sub_pos.mp k⟩
  · rintro ⟨k1, k2⟩
    obtain ⟨θ, h0⟩ := (root_within h m hal hM).mpr ⟨k1, k2.trans (mean_between h hal hM).2⟩
    exact ⟨θ, mono.lt_iff_lt.mp (h0.trans_lt (sub_pos.mpr k2)), h0⟩

omit h hal hM

/-! ## One system from 0 to `T` -/

section One

variable {T : ℝ} (hT : 0 < T) (k : ℝ → ℝ) (hk : ∀ t ∈ Set.Ioo 0 T, 0 < k t) (kc : Continuous k)

/-- The time from 0 to `T` with the density `k`. -/
noncomputable def oneSystem (T : ℝ) (k : ℝ → ℝ) : Measure ℝ := (volume.restrict (Set.Ioo 0 T)).withDensity fun t => ENNReal.ofReal (k t)

include hT hk kc

omit hT in
lemma one_ae {P : ℝ → Prop} (hP : MeasurableSet {t | P t}) : (∀ᵐ t ∂oneSystem T k, P t) ↔ volume (Set.Ioo 0 T ∩ {t | ¬P t}) = 0 := by
  have m : MeasurableSet {t | ¬P t} := hP.compl
  rw [ae_iff]
  unfold oneSystem
  rw [withDensity_apply_eq_zero (by fun_prop), Measure.restrict_apply' measurableSet_Ioo]
  constructor <;> intro z <;> refine le_antisymm ((measure_mono fun t ht => ?_).trans z.le) (by simp)
  · exact ⟨⟨(ENNReal.ofReal_pos.mpr (hk t ht.1)).ne', ht.2⟩, ht.1⟩
  · exact ⟨ht.2, ht.1.2⟩

theorem one_inside : Inside (oneSystem T k) 0 T ∧ (∀ a, 0 < a → ¬∀ᵐ x ∂oneSystem T k, a ≤ x) ∧ ∀ a, a < T → ¬∀ᵐ x ∂oneSystem T k, x ≤ a := by
  have no : ∀ {x y : ℝ}, x < y → volume (Set.Ioo x y) ≠ 0 := fun hxy h0 => by rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at h0; linarith
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · refine isFiniteMeasure_withDensity_ofReal ?_
    exact ((kc.integrableOn_Icc (a := 0) (b := T)).mono_set Set.Ioo_subset_Icc_self).2
  · rw [one_ae k hk kc measurableSet_Ici]
    convert measure_empty (μ := volume) using 2
    exact Set.eq_empty_of_forall_notMem fun t ht => ht.2 ht.1.1.le
  · rw [one_ae k hk kc measurableSet_Iic]
    convert measure_empty (μ := volume) using 2
    exact Set.eq_empty_of_forall_notMem fun t ht => ht.2 ht.1.2.le
  · intro c hc
    have := (one_ae k hk kc (P := fun x => x = c) (measurableSet_singleton c)).mp hc
    rcases le_or_gt c (T / 2) with h1 | h1
    · refine no (show T / 2 < T by linarith) (le_antisymm ((measure_mono fun t ht => ?_).trans this.le) (by simp))
      exact ⟨⟨by linarith [ht.1], ht.2⟩, fun e : t = c => by linarith [ht.1]⟩
    · refine no (show 0 < T / 2 by linarith) (le_antisymm ((measure_mono fun t ht => ?_).trans this.le) (by simp))
      exact ⟨⟨ht.1, by linarith [ht.2]⟩, fun e : t = c => by linarith [ht.2]⟩
  · intro a ha hc
    have := (one_ae k hk kc (P := fun x => a ≤ x) measurableSet_Ici).mp hc
    refine no (lt_min ha hT) (le_antisymm ((measure_mono fun t ht => ?_).trans this.le) (by simp))
    exact ⟨⟨ht.1, ht.2.trans_le (min_le_right _ _)⟩, not_le.mpr (ht.2.trans_le (min_le_left _ _))⟩
  · intro a ha hc
    have := (one_ae k hk kc (P := fun x => x ≤ a) measurableSet_Iic).mp hc
    refine no (max_lt ha hT) (le_antisymm ((measure_mono fun t ht => ?_).trans this.le) (by simp))
    exact ⟨⟨(le_max_right _ _).trans_lt ht.1, ht.2⟩, not_le.mpr ((le_max_left _ _).trans_lt ht.1)⟩

lemma one_mean : tiltMean (oneSystem T k) (fun x => x) 0 = (∫ t in (0:ℝ)..T, k t * t) / ∫ t in (0:ℝ)..T, k t := by
  have e : ∀ f : ℝ → ℝ, ∫ t, f t ∂oneSystem T k = ∫ t in (0:ℝ)..T, k t * f t := fun f => by
    unfold oneSystem
    rw [integral_withDensity_eq_integral_toReal_smul (by fun_prop) (Eventually.of_forall fun _ => ENNReal.ofReal_lt_top), intervalIntegral.integral_of_le hT.le, integral_Ioc_eq_integral_Ioo]
    refine setIntegral_congr_fun measurableSet_Ioo fun t ht => ?_
    simp only [ENNReal.toReal_ofReal (hk t ht).le, smul_eq_mul]
  unfold tiltMean tiltInt
  rw [e, e]; simp

end One

/-- **The log-linear Poisson process** (Cox and Lewis), one system from 0 to `T`: there is a best one exactly if not all events are at 0 or at `T`; its rate rises exactly if the mean time of the events is after `T / 2`. -/
theorem cox_lewis {T : ℝ} (hT : 0 < T) {events : ℝ} (he : 0 < events) (m : ℝ) :
    (HasBest (oneSystem T fun _ => 1) Set.univ events m ↔ 0 < m ∧ m < T) ∧ (HasBest (oneSystem T fun _ => 1) (Set.Ioi 0) events m ↔ T / 2 < m ∧ m < T) := by
  obtain ⟨h, h1, h2⟩ := one_inside hT (fun _ => 1) (fun _ _ => one_pos) continuous_const
  have e : tiltMean (oneSystem T fun _ => 1) (fun x => x) 0 = T / 2 := by
    rw [one_mean hT (fun _ => 1) (fun _ _ => one_pos) continuous_const]; simp; field_simp
  exact ⟨any_exists h h1 h2 he m, by rw [rising_exists h h1 h2 he m, e]⟩

/-- **Goel and Okumoto's process**, the rate `a b exp (-b t)` with `b > 0`: exactly if the mean time of the events is before `T / 2`, and not 0. -/
theorem goel_okumoto {T : ℝ} (hT : 0 < T) {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest (oneSystem T fun _ => 1) (Set.Iio 0) events m ↔ 0 < m ∧ m < T / 2 := by
  obtain ⟨h, h1, h2⟩ := one_inside hT (fun _ => 1) (fun _ _ => one_pos) continuous_const
  have e : tiltMean (oneSystem T fun _ => 1) (fun x => x) 0 = T / 2 := by
    rw [one_mean hT (fun _ => 1) (fun _ _ => one_pos) continuous_const]; simp; field_simp
  rw [falling_exists h h1 h2 he m, e]

/-- **Yamada's delayed S-shaped process**, the rate `a b ^ 2 t exp (-b t)`: exactly if the mean time of the events is before `2 T / 3`, and not 0. -/
theorem yamada {T : ℝ} (hT : 0 < T) {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest (oneSystem T fun t => t) (Set.Iio 0) events m ↔ 0 < m ∧ m < 2 / 3 * T := by
  obtain ⟨h, h1, h2⟩ := one_inside hT (fun t => t) (fun t ht => ht.1) continuous_id
  have e : tiltMean (oneSystem T fun t => t) (fun x => x) 0 = 2 / 3 * T := by
    rw [one_mean hT (fun t => t) (fun t ht => ht.1) continuous_id]
    have : ∫ t in (0:ℝ)..T, t * t = T ^ 3 / 3 := by simp_rw [← pow_two]; rw [integral_pow]; norm_num
    rw [this, integral_id]; field_simp; norm_num
  rw [falling_exists h h1 h2 he m, e]

/-- **The Rayleigh process**, a rate in proportion to `t exp (-θ t ^ 2)` with `θ > 0`: `g` is the square of the time, and in it the time from 0 to `T` is an even one from 0 to `T ^ 2`. Exactly if the mean of the squares is below `T ^ 2 / 2`, and not 0. -/
theorem rayleigh {T : ℝ} (hT : 0 < T) {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest (oneSystem (T ^ 2) fun _ => 1) (Set.Iio 0) events m ↔ 0 < m ∧ m < T ^ 2 / 2 :=
  goel_okumoto (pow_pos hT 2) he m

/-- What `rayleigh` calls an even time: a change of the variable. -/
theorem rayleigh_time (T θ : ℝ) : ∫ t in (0:ℝ)..T, 2 * t * exp (θ * t ^ 2) = ∫ s in (0:ℝ)..T ^ 2, exp (θ * s) := by
  have := intervalIntegral.integral_comp_mul_deriv (a := 0) (b := T) (f := fun t => t ^ 2) (f' := fun t => 2 * t) (g := fun s => exp (θ * s))
    (fun t _ => by simpa using hasDerivAt_pow 2 t) (by fun_prop) (by fun_prop)
  simp only [Function.comp] at this
  rw [show (0:ℝ) ^ 2 = 0 by norm_num] at this
  rw [← this]; refine intervalIntegral.integral_congr fun t _ => ?_; ring

/-! ## A covariate -/

/-- The time under watch on the values of a covariate: `w i` at `z i`. -/
noncomputable def atValues {ι : Type*} (S : Finset ι) (w z : ι → ℝ) : Measure ℝ := ∑ i ∈ S, ENNReal.ofReal (w i) • Measure.dirac (z i)

/-- **An Exponential with one covariate**, the hazard `μ exp (θ z)`: `w i > 0` is the time that the unit `i` was watched. There is a best `θ` exactly if the failures' mean covariate is strictly between the least, `z a`, and the greatest, `z b`, of the units. -/
theorem one_covariate {ι : Type*} {S : Finset ι} {w z : ι → ℝ} (hw : ∀ i ∈ S, 0 < w i) {a b : ι} (ha : a ∈ S) (hb : b ∈ S) (hab : z a < z b) (hz : ∀ i ∈ S, z a ≤ z i ∧ z i ≤ z b)
    {events : ℝ} (he : 0 < events) (m : ℝ) : HasBest (atValues S w z) Set.univ events m ↔ z a < m ∧ m < z b := by
  have ae : ∀ P : ℝ → Prop, MeasurableSet {x | P x} → ((∀ᵐ x ∂atValues S w z, P x) ↔ ∀ i ∈ S, P (z i)) := fun P hP => by
    rw [ae_iff]
    unfold atValues
    rw [sum_apply, Finset.sum_eq_zero_iff]
    refine forall₂_congr fun i hi => ?_
    rw [smul_apply, smul_eq_mul, mul_eq_zero, ENNReal.ofReal_eq_zero, or_iff_right (not_le.mpr (hw i hi)), Measure.dirac_apply' _ (show MeasurableSet {x | ¬P x} from hP.compl)]
    by_cases hp : P (z i) <;> simp [hp]
  refine any_exists ⟨?_, (ae _ measurableSet_Ici).mpr fun i hi => (hz i hi).1, (ae _ measurableSet_Iic).mpr fun i hi => (hz i hi).2, fun c hc => ?_⟩ (fun c hc h => ?_) (fun c hc h => ?_) he m
  · refine ⟨?_⟩
    unfold atValues
    rw [sum_apply]
    refine ENNReal.sum_lt_top.mpr fun i _ => ?_
    rw [smul_apply, smul_eq_mul]
    exact ENNReal.mul_lt_top ENNReal.ofReal_lt_top (by simp)
  · have k := (ae (fun x => x = c) (measurableSet_singleton c)).mp hc
    exact hab.ne ((k a ha).trans (k b hb).symm)
  · exact not_le.mpr hc ((ae _ measurableSet_Ici).mp h a ha)
  · exact not_le.mpr hc ((ae _ measurableSet_Iic).mp h b hb)

end Surpyval.LateProcesses

#print axioms Surpyval.LateProcesses.any_exists
#print axioms Surpyval.LateProcesses.rising_exists
#print axioms Surpyval.LateProcesses.falling_exists
#print axioms Surpyval.LateProcesses.cox_lewis
#print axioms Surpyval.LateProcesses.goel_okumoto
#print axioms Surpyval.LateProcesses.yamada
#print axioms Surpyval.LateProcesses.rayleigh
#print axioms Surpyval.LateProcesses.rayleigh_time
#print axioms Surpyval.LateProcesses.one_covariate
