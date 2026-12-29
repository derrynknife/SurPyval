import SurpyvalProofs.FrailtyDefinitions

/-!
# Shared frailty: what a group adds falls off at both ends

Lemma 1 of `docs/proofs/frailty.rst`: from the moments of a law (`tails_of_moments`), and for each of
the laws over a bounded range of its variance.
-/

open MeasureTheory ProbabilityTheory Real Set
open Surpyval.FrailtyDefinitions

namespace Surpyval.FrailtyTails

/-- The bounds of Lemma 1 for the law `μ`, with the numbers `C` and `c`, for groups of at most `N`
failures. -/
def Tails (μ : Measure ℝ) (N : ℕ) (C c : ℝ) : Prop :=
  (∀ D, 1 ≤ D → D ≤ N → ∀ H, 0 < H → chi μ D H ≤ C - c * |log H|) ∧
    ∀ H, 0 < H → chi μ 0 H ≤ C - c * max (log H) 0

/-- The mean of `u ^ c` and that of `u ^ (-c)` are at most `B`. -/
structure Moments (μ : Measure ℝ) (c B : ℝ) : Prop where
  up : Integrable (fun u => u ^ c) μ
  up_le : ∫ u, u ^ c ∂μ ≤ B
  down : Integrable (fun u => u ^ (-c)) μ
  down_le : ∫ u, u ^ (-c) ∂μ ≤ B

lemma pow_exp_le_up {c z : ℝ} (hc : 0 < c) (hc1 : c ≤ 1) (hz : 0 < z) {D : ℕ} (hD : 1 ≤ D) :
    z ^ D * exp (-z) ≤ (D + 1).factorial * z ^ c := by
  have hf : (1 : ℝ) ≤ (D + 1).factorial := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr (Nat.factorial_ne_zero _)
  have hzc : 0 < z ^ c := rpow_pos_of_pos hz c
  rcases le_total z 1 with h | h
  · have h1 : z ^ D ≤ z ^ c := by
      rw [← rpow_natCast]
      exact rpow_le_rpow_of_exponent_ge hz h (hc1.trans (by exact_mod_cast hD))
    have h2 : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    calc z ^ D * exp (-z) ≤ z ^ c * 1 := by gcongr
      _ ≤ _ := by nlinarith
  · have h1 : z ^ D * exp (-z) ≤ D.factorial := by
      simpa using pow_mul_exp_le D hz.le one_pos
    have h2 : (1 : ℝ) ≤ z ^ c := one_le_rpow h hc.le
    have h3 : (D.factorial : ℝ) ≤ (D + 1).factorial := by exact_mod_cast Nat.factorial_le (Nat.le_succ D)
    nlinarith

lemma pow_exp_le_down {c z : ℝ} (hc : 0 < c) (hc1 : c ≤ 1) (hz : 0 < z) (D : ℕ) :
    z ^ D * exp (-z) ≤ (D + 1).factorial * z ^ (-c) := by
  have hf : (1 : ℝ) ≤ (D + 1).factorial := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr (Nat.factorial_ne_zero _)
  rcases le_total z 1 with h | h
  · have h1 : z ^ D ≤ 1 := pow_le_one₀ hz.le h
    have h2 : exp (-z) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have h3 : (1 : ℝ) ≤ z ^ (-c) := one_le_rpow_of_pos_of_le_one_of_nonpos hz h (by linarith)
    have h4 : 0 ≤ z ^ D := by positivity
    have h5 := exp_pos (-z)
    nlinarith
  · have h1 : z ^ (D + 1) * exp (-z) ≤ (D + 1).factorial := by
      simpa using pow_mul_exp_le (D + 1) hz.le one_pos
    have h2 : z ^ (-1 : ℝ) ≤ z ^ (-c) := rpow_le_rpow_of_exponent_le h (by linarith)
    rw [rpow_neg_one] at h2
    calc z ^ D * exp (-z) = z ^ (D + 1) * exp (-z) * z⁻¹ := by field_simp; ring
      _ ≤ (D + 1).factorial * z⁻¹ := by gcongr
      _ ≤ _ := by gcongr

/-- The mean form of `χ`. -/
lemma exp_chi {μ : Measure ℝ} (hμ : IsFrailty μ) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    exp (chi μ D H) = ∫ u, (u * H) ^ D * exp (-(u * H)) ∂μ := by
  rw [chi, psi, exp_add, exp_log (hμ.mass_pos D hH), ← log_pow, exp_log (by positivity), mass,
    ← integral_mul_const]
  congr 1; ext u; rw [mul_pow]; ring

lemma integrable_chi {μ : Measure ℝ} (hμ : IsFrailty μ) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    Integrable (fun u => (u * H) ^ D * exp (-(u * H))) μ := by
  convert (hμ.integrable D hH).mul_const (H ^ D) using 1
  ext u; rw [mul_pow]; ring

/-- **Lemma 1** of `frailty.rst`, its general part: moments of a small power, up and down, bound what
a group adds, whatever its hazard. -/
theorem tails_of_moments {μ : Measure ℝ} (hμ : IsFrailty μ) {c B : ℝ} (hc : 0 < c) (hc1 : c ≤ 1)
    (hB : 1 ≤ B) (hm : Moments μ c B) (N : ℕ) : Tails μ N (log ((N + 1).factorial * B)) c := by
  have hf : (1 : ℝ) ≤ (N + 1).factorial := by exact_mod_cast Nat.one_le_iff_ne_zero.mpr (Nat.factorial_ne_zero _)
  have up : ∀ D, 1 ≤ D → D ≤ N → ∀ H, 0 < H → chi μ D H ≤ log ((N + 1).factorial * B) + c * log H := by
    intro D hD hN H hH
    rw [← exp_le_exp, exp_chi hμ D hH, exp_add, exp_log (by positivity), mul_comm c, ← rpow_def_of_pos hH]
    calc _ ≤ ∫ u, ((D + 1).factorial * H ^ c) * u ^ c ∂μ := by
          refine integral_mono_ae (integrable_chi hμ D hH) (hm.up.const_mul _) ?_
          filter_upwards [hμ.pos] with u hu
          refine (pow_exp_le_up hc hc1 (mul_pos hu hH) hD).trans_eq ?_
          rw [mul_rpow hu.le hH.le]; ring
      _ = (D + 1).factorial * H ^ c * ∫ u, u ^ c ∂μ := integral_const_mul _ _
      _ ≤ (N + 1).factorial * H ^ c * B := by
          have := hm.up_le
          have : 0 ≤ ∫ u, u ^ c ∂μ := integral_nonneg_of_ae (by
            filter_upwards [hμ.pos] with u hu using (rpow_pos_of_pos hu _).le)
          have : ((D + 1).factorial : ℝ) ≤ (N + 1).factorial := by
            exact_mod_cast Nat.factorial_le (by omega)
          gcongr
      _ = _ := by ring
  have down : ∀ D, D ≤ N → ∀ H, 0 < H → chi μ D H ≤ log ((N + 1).factorial * B) - c * log H := by
    intro D hN H hH
    rw [← exp_le_exp, exp_chi hμ D hH, sub_eq_add_neg, exp_add, exp_log (by positivity),
      show -(c * log H) = log H * -c by ring, ← rpow_def_of_pos hH]
    calc _ ≤ ∫ u, ((D + 1).factorial * H ^ (-c)) * u ^ (-c) ∂μ := by
          refine integral_mono_ae (integrable_chi hμ D hH) (hm.down.const_mul _) ?_
          filter_upwards [hμ.pos] with u hu
          refine (pow_exp_le_down hc hc1 (mul_pos hu hH) D).trans_eq ?_
          rw [mul_rpow hu.le hH.le]; ring
      _ = (D + 1).factorial * H ^ (-c) * ∫ u, u ^ (-c) ∂μ := integral_const_mul _ _
      _ ≤ (N + 1).factorial * H ^ (-c) * B := by
          have := hm.down_le
          have : 0 ≤ ∫ u, u ^ (-c) ∂μ := integral_nonneg_of_ae (by
            filter_upwards [hμ.pos] with u hu using (rpow_pos_of_pos hu _).le)
          have : ((D + 1).factorial : ℝ) ≤ (N + 1).factorial := by
            exact_mod_cast Nat.factorial_le (by omega)
          gcongr
      _ = _ := by ring
  refine ⟨fun D hD hN H hH => ?_, fun H hH => ?_⟩
  · rcases abs_cases (log H) with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
    · exact down D hN H hH
    · linarith [up D hD hN H hH]
  · rcases max_cases (log H) 0 with ⟨h, -⟩ | ⟨h, -⟩ <;> rw [h]
    · exact down 0 (Nat.zero_le _) H hH
    · have h1 : chi μ 0 H ≤ 0 := by
        rw [← exp_le_one_iff, exp_chi hμ 0 hH]
        have := hμ.prob
        calc _ ≤ ∫ _, (1 : ℝ) ∂μ := by
              refine integral_mono_ae (integrable_chi hμ 0 hH) (integrable_const _) ?_
              filter_upwards [hμ.pos] with u hu
              have : 0 < u * H := mul_pos hu hH
              simpa using this.le
          _ = 1 := by simp
      have h2 : 0 ≤ log ((N + 1).factorial * B) := log_nonneg (by nlinarith)
      linarith

#print axioms tails_of_moments

end Surpyval.FrailtyTails
