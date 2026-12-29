import SurpyvalProofs.FrailtyInspectedBest
import SurpyvalProofs.FrailtyInvGaussAll

/-!
# Shared frailty: units inspected, the inverse Gaussian over all variances

Theorem 18 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyCeiling Surpyval.FrailtyInvGauss
  Surpyval.FrailtyLevels Surpyval.FrailtyInvGaussAll Surpyval.FrailtyInspected
  Surpyval.FrailtyInspectedBest

namespace Surpyval.FrailtyInspectedInvGauss

set_option linter.unusedSectionVars false

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

/-- The direction `e` adds 1 to the log of the hazard at every atom of the unit. -/
def Lifts (e : κ → ℝ) : Unit κ → Prop
  | .failed y _ => y ⬝ᵥ e = 1
  | .running y _ => y ⬝ᵥ e = 1
  | .between yL _ yR _ => yL ⬝ᵥ e = 1 ∧ yR ⬝ᵥ e = 1
  | .foundFailed yR _ => yR ⬝ᵥ e = 1

/-- The direction `e` moves the level: it lifts every atom and leaves the shape. -/
structure Levels (d : Inspected κ ι γ) (e : κ → ℝ) : Prop where
  atom : ∀ i, Lifts e (d.unit i)
  shape : ∀ k, d.shape = some k → e k = 0

variable {d : Inspected κ ι γ} {e : κ → ℝ}

lemma Levels.range (he : Levels d e) {φ : κ → ℝ} (hφ : φ ∈ d.range) (t : ℝ) : φ + t • e ∈ d.range :=
  fun k hk => by simpa [he.shape k hk] using hφ k hk

lemma Levels.lik (he : Levels d e) (φ : κ → ℝ) {ν : ℝ} (hν : 0 < ν) (g : γ) (y : ℝ) :
    d.lik φ g (ν * y) = d.lik (φ + log ν • e) g y := by
  unfold Inspected.lik
  refine Finset.prod_congr rfl fun i _ => ?_
  have hi := he.atom i
  have l (a : κ → ℝ) (o : ℝ) (h : a ⬝ᵥ e = 1) : y * exp (level (φ + log ν • e) a o) = ν * y * exp (level φ a o) := by
    unfold level
    rw [dotProduct_add, dotProduct_smul, h, smul_eq_mul, mul_one, add_right_comm, exp_add _ (log ν), exp_log hν]
    ring
  cases hu : d.unit i with
  | failed a o => rw [hu] at hi; simp only [Unit.lik, l a o hi]
  | running a o => rw [hu] at hi; simp only [Unit.lik, l a o hi]
  | between a o a' o' => rw [hu] at hi; simp only [Unit.lik, l a o hi.1, l a' o' hi.2]
  | foundFailed a o => rw [hu] at hi; simp only [Unit.lik, l a o hi]

/-- A mean over the inverse Gaussian frailty `u` is one over `y = u / ν`. -/
lemma integral_scale {ν : ℝ} (hν : 0 < ν) (L : ℝ → ℝ) :
    ∫ u, L u ∂(invGaussLaw (1 / ν)) = ∫ y, L (ν * y) ∂(farLaw ν) := by
  rw [integral_invGauss (by positivity), one_div_one_div, integral_far]
  have h := integral_comp_mul_left_Ioi (fun u => invGaussDensity ν u * L u) 0 hν
  rw [mul_zero, smul_eq_mul, eq_inv_mul_iff_mul_eq₀ hν.ne'] at h
  rw [← h, ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioi fun y hy => ?_
  have hy : 0 < y := hy
  have hs := sqrt_pos.mpr hy
  have hsn := sqrt_pos.mpr hν
  have hpi : 0 < √(2 * π) := by positivity
  have hyy : y * √y ≠ 0 := by positivity
  simp only [farDensity, ite_eq_left hy]
  rw [invGaussDensity, ite_eq_left (by positivity), halfDensity, sqrt_div hν.le,
    show (-(3 / 2) : ℝ) = -(1 + 1 / 2) by norm_num, rpow_neg (by positivity), rpow_add (by positivity),
    rpow_one, ← sqrt_eq_rpow, sqrt_mul hν.le,
    show -(ν * (ν * y - 1) ^ 2 / (2 * (ν * y))) = ν + (-(1 / (2 * y)) + -(ν ^ 2 * (y / 2))) by
      field_simp; ring, exp_add, exp_add]
  field_simp

lemma Levels.shapes (he : Levels d e) (φ : κ → ℝ) (t : ℝ) : d.shapes (φ + t • e) = d.shapes φ := by
  unfold Inspected.shapes
  cases h : d.shape with
  | none => rfl
  | some k => simp [he.shape k h]

lemma logLik_far (he : Levels d e) (φ : κ → ℝ) {ν : ℝ} (hν : 0 < ν) :
    d.logLik φ (invGaussLaw (1 / ν)) = d.logLik (φ + log ν • e) (farLaw ν) := by
  unfold Inspected.logLik
  rw [he.shapes]
  refine congrArg (d.shapes φ + ·) (Finset.sum_congr rfl fun g _ => congrArg log ?_)
  rw [integral_scale hν]
  exact integral_congr_ae (ae_of_all _ fun y => he.lik φ hν g y)

/-- Next to `κ = 0` a group's likelihood is higher than there, if `y` times it has a mean there. -/
lemma lik_rises {L : ℝ → ℝ} (hL : Likely L) (hi : Integrable (fun y => y * L y) (farLaw 0)) :
    ∀ᶠ κ in 𝓝[>] (0 : ℝ), log (∫ y, L y ∂(farLaw 0)) < log (∫ y, L y ∂(farLaw κ)) := by
  have h0 := farLaw_isFrailty le_rfl
  set m := ∫ y, L y ∂(farLaw 0)
  set m' := ∫ y, y * L y ∂(farLaw 0)
  have hm : 0 < m := h0.integral_pos (hL.integrable h0) hL.pos
  have hm' : 0 < m' := h0.integral_pos hi fun y hy => mul_pos hy (hL.pos y hy)
  have ev : Tendsto (fun κ : ℝ => (1 + κ) * (κ / 2 * m')) (𝓝[>] 0) (𝓝 0) := by
    have : Continuous fun κ : ℝ => (1 + κ) * (κ / 2 * m') := by fun_prop
    simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
  filter_upwards [ev.eventually (gt_mem_nhds hm), self_mem_nhdsWithin] with κ hκ1 hκ
  have hκ : 0 < κ := hκ
  refine log_lt_log hm ?_
  have hF := farLaw_isFrailty hκ.le
  have low : exp κ * (m - κ ^ 2 / 2 * m') ≤ ∫ y, L y ∂(farLaw κ) := by
    have i0 := hL.integrable h0
    have e1 : m - κ ^ 2 / 2 * m' = ∫ y, (L y - κ ^ 2 / 2 * (y * L y)) ∂(farLaw 0) := by
      rw [integral_sub i0 (hi.const_mul _), integral_const_mul]
    rw [e1, integral_far, integral_far, ← integral_const_mul]
    refine setIntegral_mono_on (((integrable_far 0 _).mp (i0.sub (hi.const_mul _))).const_mul _)
      ((integrable_far κ _).mp (hL.integrable hF)) measurableSet_Ioi fun y hy => ?_
    have hy : 0 < y := hy
    have h1 := halfDensity_pos hy
    have h2 := add_one_le_exp (-(κ ^ 2 * (y / 2)))
    have h3 := hL.pos y hy
    simp only [farDensity, ite_eq_left hy, exp_zero, one_mul]
    rw [show (0 : ℝ) ^ 2 * (y / 2) = 0 by ring, neg_zero, exp_zero, mul_one]
    calc _ = exp κ * (halfDensity y * (-(κ ^ 2 * (y / 2)) + 1)) * L y := by ring
      _ ≤ _ := by gcongr
  have h1 : 1 + κ ≤ exp κ := by linarith [add_one_le_exp κ]
  refine lt_of_lt_of_le ?_ low
  have h2 : 0 < m - κ ^ 2 / 2 * m' := by nlinarith
  have := mul_le_mul_of_nonneg_right h1 h2.le
  nlinarith

/-- A unit that is not one found failed holds the mean of `y` by its hazard. -/
lemma weighted_integrable (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ)
    (h : ∃ i, d.group i = g ∧ ∀ y o, d.unit i ≠ .foundFailed y o) :
    Integrable (fun y => y * d.lik φ g y) (farLaw 0) := by
  classical
  have h0 := farLaw_isFrailty le_rfl
  have hprob := h0.prob
  obtain ⟨i, rfl, hi⟩ := h
  have L := d.likely hd hφ (d.group i)
  -- the unit's likelihood falls off as `exp (-y H)`
  obtain ⟨H, hH, k, hk⟩ : ∃ H, 0 < H ∧ ∃ k : ℕ, ∀ u, 0 < u → (d.unit i).lik φ u ≤ H ^ k * (u ^ k * exp (-(u * H))) := by
    cases hu : d.unit i with
    | failed y o => exact ⟨_, exp_pos (level φ y o), 1, fun u _ => by simp only [Unit.lik]; exact le_of_eq (by ring)⟩
    | running y o => exact ⟨_, exp_pos (level φ y o), 0, fun u _ => by simp only [Unit.lik]; exact le_of_eq (by ring)⟩
    | between yL oL yR oR =>
      refine ⟨_, exp_pos (level φ yL oL), 0, fun u _ => ?_⟩
      simp only [Unit.lik, pow_zero, one_mul]; linarith [exp_pos (-(u * exp (level φ yR oR)))]
    | foundFailed y o => exact absurd hu (hi y o)
  refine Integrable.of_bound (measurable_id.mul L.meas).aestronglyMeasurable
    (H ^ k * ((k + 1).factorial / H ^ (k + 1))) ?_
  filter_upwards [h0.pos] with u hu
  have hmem : i ∈ Finset.univ.filter fun j => d.group j = d.group i := by simp
  have g1 : d.lik φ (d.group i) u ≤ (d.unit i).lik φ u := by
    unfold Inspected.lik
    rw [← Finset.mul_prod_erase _ _ hmem]
    exact mul_le_of_le_one_right (Unit.lik_pos (hd i) hφ hu).le
      (Finset.prod_le_one₀ (fun j _ => (Unit.lik_pos (hd j) hφ hu).le) fun j _ => (d.unit j).lik_le_one hu)
  have g2 := pow_mul_exp_le (k + 1) hu.le hH
  rw [Real.norm_of_nonneg (mul_nonneg hu.le (L.pos u hu).le)]
  calc u * d.lik φ (d.group i) u ≤ u * (H ^ k * (u ^ k * exp (-(u * H)))) := by
        have := g1.trans (hk u hu); gcongr
    _ = H ^ k * (u ^ (k + 1) * exp (-(u * H))) := by ring
    _ ≤ _ := by gcongr

/-- **Theorem 18** of `frailty.rst`. *(Units inspected, inverse Gaussian.)* If no direction separates, for a
Weibull some unit is a failure or was inspected with `L > 0`, and every group has a unit that is not one
found failed, there is a best answer over all parameters and all variances `θ ≥ 0`. -/
theorem invGauss_inspected_all [Nonempty γ] (he : Levels d e) (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) (hu : ∀ g, ∃ i, d.group i = g ∧ ∀ y o, d.unit i ≠ .foundFailed y o) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (invGaussLaw θ') ≤ d.logLik φ (invGaussLaw θ) := by
  have hd := ha.legal
  obtain ⟨φ₁, h₁, θ₁, t₁, b₁⟩ := invGauss_inspected_best ha hb hs hn (isCompact_Icc (a := (0 : ℝ)) (b := 1))
    ⟨0, le_rfl, zero_le_one⟩ fun _ h => h.1
  obtain ⟨B, hB, hm⟩ := far_moments
  obtain ⟨φ₂, h₂, ν₂, t₂, b₂⟩ := inspected_exists_best (law := farLaw) ha hb hs hn
    (isCompact_Icc (a := (0 : ℝ)) (b := 1)) ⟨0, le_rfl, zero_le_one⟩ (fun κ h => farLaw_isFrailty h.1)
    (by norm_num) (by norm_num) hB hm fun D H hH => (far_continuous D hH).continuousOn
  -- the second is not at the end
  have hν : 0 < ν₂ := by
    refine lt_of_le_of_ne t₂.1 fun h0 => ?_
    have ev : ∀ᶠ κ in 𝓝[>] (0 : ℝ), ∀ g, log (∫ y, d.lik φ₂ g y ∂(farLaw 0)) < log (∫ y, d.lik φ₂ g y ∂(farLaw κ)) :=
      eventually_all.mpr fun g => lik_rises (d.likely hd h₂ g) (weighted_integrable hd h₂ g (hu g))
    have ev1 : ∀ᶠ κ in 𝓝[>] (0 : ℝ), κ < 1 := nhdsWithin_le_nhds (gt_mem_nhds one_pos)
    obtain ⟨κ, ⟨a1, a2⟩, a3⟩ := ((ev.and ev1).and self_mem_nhdsWithin).exists
    have a3 : 0 < κ := a3
    have := b₂ φ₂ h₂ κ ⟨a3.le, a2.le⟩
    rw [← h0] at this
    refine absurd this (not_le.mpr ?_)
    unfold Inspected.logLik
    exact add_lt_add_of_le_of_lt le_rfl (Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun g _ => a1 g)
  -- the better of the two
  have e2 : d.logLik (φ₂ + -log ν₂ • e) (invGaussLaw (1 / ν₂)) = d.logLik φ₂ (farLaw ν₂) := by
    rw [logLik_far he _ hν]; congr 1; simp
  have all : ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' → d.logLik φ' (invGaussLaw θ') ≤
      max (d.logLik φ₁ (invGaussLaw θ₁)) (d.logLik φ₂ (farLaw ν₂)) := by
    intro φ' hφ' θ' hθ'
    rcases le_total θ' 1 with h | h
    · exact (b₁ φ' hφ' θ' ⟨hθ', h⟩).trans (le_max_left _ _)
    · have hp : 0 < 1 / θ' := by positivity
      have h5 := logLik_far he φ' hp
      rw [one_div_one_div] at h5
      rw [h5]
      exact (b₂ _ (he.range hφ' _) _ ⟨hp.le, by rw [div_le_one (by linarith)]; exact h⟩).trans (le_max_right _ _)
  rcases le_total (d.logLik φ₂ (farLaw ν₂)) (d.logLik φ₁ (invGaussLaw θ₁)) with h | h
  · exact ⟨φ₁, h₁, θ₁, t₁.1, fun φ' hφ' θ' hθ' => (all φ' hφ' θ' hθ').trans (by rw [max_eq_left h])⟩
  · refine ⟨φ₂ + -log ν₂ • e, he.range h₂ _, 1 / ν₂, by positivity, fun φ' hφ' θ' hθ' => ?_⟩
    rw [e2]; exact (all φ' hφ' θ' hθ').trans (by rw [max_eq_right h])

#print axioms invGauss_inspected_all

end Surpyval.FrailtyInspectedInvGauss
