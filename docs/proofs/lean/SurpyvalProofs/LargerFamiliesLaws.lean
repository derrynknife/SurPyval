import SurpyvalProofs.LargerFamiliesOneAge
import SurpyvalProofs.LargerFamiliesGamma
import SurpyvalProofs.LargerFamiliesExpoShape

/-!
The GeneralizedGamma, with every `Q`, and the ExpoWeibull are sets of laws as the theorems of larger_families.rst on existence need
them: above 0 everywhere, with the integral 1, and closed under moving and stretching the log of the age.
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesGamma
open Surpyval.LargerFamiliesExpoShape

namespace Surpyval.LargerFamiliesLaws

/-- The package's density of a `GeneralizedGamma` of the log of the age, with the Normal's at `Q = 0`. -/
noncomputable def ggLaw (mu sigma Q y : ℝ) : ℝ :=
  if Q = 0 then 1 / (sigma * √(2 * π)) * exp (-((y - mu) / sigma) ^ 2 / 2) else ggamma mu sigma Q y

/-- The GeneralizedGammas. -/
def GG : Set (ℝ → ℝ) := {g | ∃ mu sigma Q, 0 < sigma ∧ g = ggLaw mu sigma Q}

/-- The ExpoWeibulls. -/
def EW : Set (ℝ → ℝ) := {g | ∃ alpha beta mu, 0 < alpha ∧ 0 < beta ∧ 0 < mu ∧ g = expow alpha beta mu}

lemma placed_integrable {d : ℝ → ℝ} (hd : Integrable d) {r : ℝ} (hr : 0 < r) (a : ℝ) : Integrable (placed d r a) :=
  ((hd.comp_sub_right a).comp_mul_left' hr.ne').const_mul r

lemma placed_one {d : ℝ → ℝ} (h1 : ∫ y, d y = 1) {r : ℝ} (hr : 0 < r) (a : ℝ) : ∫ y, placed d r a y = 1 := by
  have h := integral_placed d hr a MeasurableSet.univ
  simpa [h1] using h

/-- A density of a family of one shape, placed. -/
lemma family_law (F : Family) (h1 : ∀ s, 0 < s → ∫ u, F.dens s u = 1) {s r : ℝ} (hs : 0 < s) (hr : 0 < r) (a : ℝ) :
    (∀ y, 0 < placed (F.dens s) r a y) ∧ Integrable (placed (F.dens s) r a) ∧ ∫ y, placed (F.dens s) r a y = 1 := by
  refine ⟨fun y => mul_pos hr (exp_pos _), placed_integrable ?_ hr a, placed_one (h1 s hs) hr a⟩
  have := (F.integrable s hs).const_mul (exp (F.C s))
  refine this.congr (.of_forall fun u => ?_)
  simp only [Family.dens, exp_add]

lemma ggamma_law {mu sigma Q : ℝ} (hs : 0 < sigma) (hQ : 0 < Q) :
    (∀ y, 0 < ggamma mu sigma Q y) ∧ Integrable (ggamma mu sigma Q) ∧ ∫ y, ggamma mu sigma Q y = 1 := by
  have hk : 0 < 1 / Q ^ 2 := by positivity
  have hr : 0 < 1 / (sigma * Q) := by positivity
  have h := ggamma_eq_placed hk hr (mu / (sigma * Q))
  have e1 : √(1 / Q ^ 2) = 1 / Q := by rw [sqrt_div zero_le_one, sqrt_one, sqrt_sq hQ.le]
  have a1 : mu / (sigma * Q) / (1 / (sigma * Q)) = mu := by field_simp
  have a2 : 1 / Q / (1 / (sigma * Q)) = sigma := by field_simp
  rw [e1, one_div_one_div, a1, a2] at h
  rw [h]
  exact family_law gfamily gfamily_integral hk hr _

lemma ggLaw_law {mu sigma : ℝ} (Q : ℝ) (hs : 0 < sigma) :
    (∀ y, 0 < ggLaw mu sigma Q y) ∧ Integrable (ggLaw mu sigma Q) ∧ ∫ y, ggLaw mu sigma Q y = 1 := by
  rcases lt_trichotomy Q 0 with h | rfl | h
  · have e : ggLaw mu sigma Q = fun y => ggamma (-mu) sigma (-Q) (-y) := by
      ext y
      rw [ggLaw, ite_eq_right h.ne, ← ggamma_reversed, neg_neg]
    obtain ⟨p, i, o⟩ := ggamma_law (mu := -mu) hs (show 0 < -Q by linarith)
    rw [e]
    exact ⟨fun y => p _, i.comp_neg, by rw [integral_neg_eq_self (fun y => ggamma (-mu) sigma (-Q) y)]; exact o⟩
  · have hc : ((sigma ^ 2).toNNReal : ℝ) = sigma ^ 2 := coe_toNNReal _ (sq_nonneg _)
    have e : ggLaw mu sigma 0 = ProbabilityTheory.gaussianPDFReal mu (sigma ^ 2).toNNReal := by
      ext y
      have h1 : √(2 * π * sigma ^ 2) = sigma * √(2 * π) := by
        rw [sqrt_mul (by positivity), sqrt_sq hs.le, mul_comm]
      have h2 : -((y - mu) / sigma) ^ 2 / 2 = -(y - mu) ^ 2 / (2 * sigma ^ 2) := by field_simp
      rw [ggLaw, ite_eq_left rfl, ProbabilityTheory.gaussianPDFReal, hc, h1, h2, one_div]
    have hv : (sigma ^ 2).toNNReal ≠ 0 := by
      intro h0; rw [h0] at hc; have := pow_pos hs 2; simp at hc; exact (pow_pos hs 2).ne hc
    rw [e]
    exact ⟨fun y => ProbabilityTheory.gaussianPDFReal_pos _ _ _ hv, ProbabilityTheory.integrable_gaussianPDFReal _ _,
      ProbabilityTheory.integral_gaussianPDFReal_eq_one _ hv⟩
  · have e : ggLaw mu sigma Q = ggamma mu sigma Q := by ext y; rw [ggLaw, ite_eq_right h.ne']
    rw [e]; exact ggamma_law hs h

/-- Moved and stretched, a GeneralizedGamma is one with the same `Q`. -/
lemma ggLaw_placed (mu Q : ℝ) {sigma r : ℝ} (hs : 0 < sigma) (hr : 0 < r) (a : ℝ) :
    placed (ggLaw mu sigma Q) r a = ggLaw ((mu + a) / r) (sigma / r) Q := by
  ext y
  have hw : (y - (mu + a) / r) / (sigma / r) = (r * y - a - mu) / sigma := by field_simp; ring
  simp only [placed, ggLaw, ggamma, hw]
  have hp : 0 < √(2 * π) := sqrt_pos.2 (by positivity)
  split_ifs with h
  · field_simp
  · have hG : 0 < Gamma (1 / Q ^ 2) := Gamma_pos_of_pos (by positivity)
    field_simp

/-- The GeneralizedGammas are such a set of laws. -/
theorem gg_laws : Laws GG where
  pos := by rintro _ ⟨mu, s, Q, hs, rfl⟩; exact (ggLaw_law Q hs).1
  integrable := by rintro _ ⟨mu, s, Q, hs, rfl⟩; exact (ggLaw_law Q hs).2.1
  one := by rintro _ ⟨mu, s, Q, hs, rfl⟩; exact (ggLaw_law Q hs).2.2
  placed := by
    rintro _ ⟨mu, s, Q, hs, rfl⟩ r a hr
    exact ⟨_, _, Q, div_pos hs hr, ggLaw_placed mu Q hs hr a⟩

lemma expow_member {alpha beta mu : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hm : 0 < mu) :
    expow alpha beta mu = placed (efamily.dens mu) (mu * beta) (mu * beta * log alpha + mu * log mu) := by
  have h := expow_eq_placed hm (mul_pos hm hb) (mu * beta * log alpha + mu * log mu)
  have e1 : (mu * beta * log alpha + mu * log mu - mu * log mu) / (mu * beta) = log alpha := by field_simp; ring
  have e2 : mu * beta / mu = beta := by field_simp
  rw [e1, e2, exp_log ha] at h
  exact h

/-- The ExpoWeibulls are such a set of laws. -/
theorem ew_laws : Laws EW := by
  have law : ∀ g ∈ EW, (∀ y, 0 < g y) ∧ Integrable g ∧ ∫ y, g y = 1 := by
    rintro _ ⟨al, be, m, ha, hb, hm, rfl⟩
    rw [expow_member ha hb hm]
    exact family_law efamily expow_integral hm (mul_pos hm hb) _
  refine ⟨fun g hg => (law g hg).1, fun g hg => (law g hg).2.1, fun g hg => (law g hg).2.2, ?_⟩
  rintro _ ⟨al, be, m, ha, hb, hm, rfl⟩ r a hr
  refine ⟨exp ((log al * be + a * be) / (r * be)), r * be, m, exp_pos _, mul_pos hr hb, hm, ?_⟩
  ext y
  have hv : (exp y / exp ((log al * be + a * be) / (r * be))) ^ (r * be) = (exp (r * y - a) / al) ^ be := by
    nth_rewrite 2 [← exp_log ha]
    rw [← exp_sub, ← exp_sub, ← exp_mul, ← exp_mul]; congr 1; field_simp; ring
  simp only [placed, expow, hv]; ring

end Surpyval.LargerFamiliesLaws

#print axioms Surpyval.LargerFamiliesLaws.gg_laws
#print axioms Surpyval.LargerFamiliesLaws.ew_laws
