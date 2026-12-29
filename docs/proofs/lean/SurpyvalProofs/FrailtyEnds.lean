import SurpyvalProofs.FrailtyConcave
import SurpyvalProofs.FrailtyEnd
import SurpyvalProofs.FrailtyLevels
import SurpyvalProofs.FrailtyDerivative

/-!
# Shared frailty: the two ends of the variance

Theorem 10 of `docs/proofs/frailty.rst`, with the numbers `F` and `q` that the page gives for each law.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyExists Surpyval.FrailtyEnd
  Surpyval.FrailtyGamma Surpyval.FrailtyInvGauss Surpyval.FrailtyLevels Surpyval.FrailtyDerivative

namespace Surpyval.FrailtyEnds

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-! ## (a) A variance without end -/

/-- What `P(0)` is the supremum of: `∑ [log b + y ⬝ᵥ φ] - ∑ D log H`. -/
noncomputable def endP (φ : κ → ℝ) : ℝ :=
  d.failures φ - ∑ g, (d.count g : ℝ) * log (d.hazard φ g)

/-- **Theorem 10 (a)** of `frailty.rst`, *the gamma*: a bound on `P(0)` as the page has it bounds the
braces at `ν = 0`, so `gamma_ceiling` holds with `ν₁ = 0` and it. -/
theorem gamma_end {P₁ : ℝ} (h : ∀ φ ∈ d.range, endP d φ ≤ P₁) {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    gammaP d φ 0 ≤ P₁ := by
  refine le_trans ?_ (h φ hφ)
  unfold gammaP endP
  refine sub_le_sub_left (Finset.sum_le_sum fun g _ => ?_) _
  rw [add_zero]
  by_cases hD : d.count g = 0
  · simp [hD]
  · have := hazard_pos_of_count d φ hD
    gcongr; linarith

/-- The other half of (a) for the gamma: with a level the two suprema agree. No number below `endP φ`
bounds the braces at `ν = 0`. -/
theorem gamma_end_sharp {d : Data κ ι γ F} {e : κ → ℝ} (he : IsLevel d e) {φ : κ → ℝ} (hφ : φ ∈ d.range)
    {x : ℝ} (hx : x < endP d φ) : ∃ φ' ∈ d.range, x < gammaP d φ' 0 := by
  have h : Tendsto (fun t : ℝ => gammaP d (φ + t • e) 0) atTop (𝓝 (endP d φ)) := by
    have e1 (t : ℝ) : gammaP d (φ + t • e) 0 =
        d.failures φ - ∑ g, (d.count g : ℝ) * log (exp (-t) + d.hazard φ g) := by
      unfold gammaP
      rw [he.failures, Finset.mul_sum, add_sub_assoc, ← Finset.sum_sub_distrib, sub_eq_add_neg,
        ← Finset.sum_neg_distrib]
      congr 1
      refine Finset.sum_congr rfl fun g _ => ?_
      have hH := hazard_nonneg d φ g
      rw [he.hazard, add_zero, show 1 + exp t * d.hazard φ g = exp t * (exp (-t) + d.hazard φ g) by
        rw [mul_add, ← exp_add]; simp, log_mul (exp_pos _).ne' (by positivity), log_exp]
      ring
    simp only [e1]
    unfold endP
    refine Tendsto.const_sub _ (tendsto_finsetSum _ fun g _ => ?_)
    by_cases hD : d.count g = 0
    · simp [hD]
    · have hH := hazard_pos_of_count d φ hD
      have h0 : Tendsto (fun t : ℝ => exp (-t) + d.hazard φ g) atTop (𝓝 (d.hazard φ g)) := by
        simpa using (tendsto_exp_neg_atTop_nhds_zero).add_const (d.hazard φ g)
      exact (h0.log hH.ne').const_mul _
  obtain ⟨t, ht⟩ := (h.eventually (lt_mem_nhds hx)).exists
  exact ⟨_, he.range hφ t, ht⟩

/-- The integral of `exp (D x - exp x)` over the line is `Γ(D)`. -/
lemma integral_gumbel (D : ℕ) (hD : 1 ≤ D) (h : ℝ) :
    Integrable (fun w => exp (w + h) ^ D * exp (-exp (w + h))) ∧
      ∫ w, exp (w + h) ^ D * exp (-exp (w + h)) = Gamma D := by
  have hD0 : (0 : ℝ) < D := by exact_mod_cast hD
  have key (x : ℝ) : exp x ^ D * exp (-exp x) = exp x • (exp x ^ ((D : ℝ) - 1) * exp (-(1 * exp x))) := by
    have hx := exp_pos x
    rw [smul_eq_mul, rpow_sub_one hx.ne', rpow_natCast, one_mul]; field_simp
  have i0 : Integrable (fun x => exp x ^ D * exp (-exp x)) := by
    simp only [key]
    refine (integrable_comp_exp fun u => u ^ ((D : ℝ) - 1) * exp (-(1 * u))).mpr ?_
    simpa [mul_comm] using GammaIntegral_convergent hD0
  refine ⟨i0.comp_add_right h, ?_⟩
  rw [integral_add_right_eq_self (fun x => exp x ^ D * exp (-exp x))]
  simp only [key]
  rw [integral_comp_exp (fun u => u ^ ((D : ℝ) - 1) * exp (-(1 * u))),
    integral_rpow_mul_exp_neg_mul_Ioi hD0 one_pos]
  simp

/-- What a group with a failure adds at a lognormal frailty: `χ ≤ log (√(ν / 2 π) Γ(D))`. -/
lemma lognormal_chi_le {ν : ℝ} (hν : 0 < ν) {D : ℕ} (hD : 1 ≤ D) {H : ℝ} (hH : 0 < H) :
    chi (lognormalLaw (1 / ν)) D H ≤ 1 / 2 * log (ν / (2 * π)) + log (Gamma D) := by
  have hθ : 0 < 1 / ν := by positivity
  have hF := lognormalLaw_isFrailty (1 / ν)
  have hv : (1 / ν).toNNReal ≠ 0 := by simpa using hν
  have hG : 0 < Gamma (D : ℝ) := Gamma_pos_of_pos (by exact_mod_cast hD)
  have hr : exp (1 / 2 * log (ν / (2 * π))) = √(ν / (2 * π)) := by
    rw [mul_comm, ← rpow_def_of_pos (by positivity), ← sqrt_eq_rpow]
  rw [← exp_le_exp, exp_add, exp_log hG, hr, FrailtyTails.exp_chi hF D hH, lognormalLaw,
    integral_map (by fun_prop) (by fun_prop), integral_gaussianReal_eq_integral_smul hv]
  obtain ⟨i, e⟩ := integral_gumbel D hD (log H)
  have b (w : ℝ) : gaussianPDFReal 0 (1 / ν).toNNReal w • ((exp w * H) ^ D * exp (-(exp w * H))) ≤
      √(ν / (2 * π)) * (exp (w + log H) ^ D * exp (-exp (w + log H))) := by
    rw [exp_add, exp_log hH, smul_eq_mul]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    rw [gaussianPDFReal, Real.coe_toNNReal _ hθ.le,
      show √(ν / (2 * π)) = (√(2 * π * (1 / ν)))⁻¹ by rw [← sqrt_inv]; congr 1; field_simp]
    refine mul_le_of_le_one_right (by positivity) (exp_le_one_iff.mpr ?_)
    rw [neg_div]
    have : 0 ≤ (w - 0) ^ 2 / (2 * (1 / ν)) := by positivity
    linarith
  refine (integral_mono_of_nonneg (ae_of_all _ fun w => ?_) (i.const_mul _) (ae_of_all _ b)).trans_eq ?_
  · have := gaussianPDFReal_nonneg 0 (1 / ν).toNNReal w
    simp only [Pi.zero_apply, smul_eq_mul]; positivity
  · rw [integral_const_mul, e]

/-- **Theorem 10 (a)** of `frailty.rst`, *the lognormal*: the log-likelihood is at most
`G₊ / 2 log (ν / 2 π) + ∑ log Γ(D) + P(0)`, the sum over the groups with a failure. -/
theorem lognormal_end {P₀ : ℝ} (h : ∀ φ ∈ d.range, endP d φ ≤ P₀) {φ : κ → ℝ} (hφ : φ ∈ d.range) {ν : ℝ}
    (hν : 0 < ν) :
    d.logLik φ (lognormalLaw (1 / ν)) ≤
      ((Finset.univ.filter fun g => 1 ≤ d.count g).card : ℝ) / 2 * log (ν / (2 * π)) +
        ∑ g with 1 ≤ d.count g, log (Gamma (d.count g)) + P₀ := by
  have hF := lognormalLaw_isFrailty (1 / ν)
  have e : d.logLik φ (lognormalLaw (1 / ν)) = endP d φ +
      ∑ g, chi (lognormalLaw (1 / ν)) (d.count g) (d.hazard φ g) := by
    unfold Data.logLik endP chi
    rw [Finset.sum_add_distrib]; ring
  have s : ∑ g, chi (lognormalLaw (1 / ν)) (d.count g) (d.hazard φ g) ≤
      ∑ g with 1 ≤ d.count g, (1 / 2 * log (ν / (2 * π)) + log (Gamma (d.count g))) := by
    rw [Finset.sum_filter]
    refine Finset.sum_le_sum fun g _ => ?_
    split_ifs with hD
    · exact lognormal_chi_le hν hD (hazard_pos_of_count d φ (by omega))
    · rw [show d.count g = 0 by omega]; exact chi_zero_le hF (hazard_nonneg d φ g)
  rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul] at s
  have := h φ hφ
  rw [e]
  have e2 : ((Finset.univ.filter fun g => 1 ≤ d.count g).card : ℝ) / 2 * log (ν / (2 * π)) =
    ((Finset.univ.filter fun g => 1 ≤ d.count g).card : ℝ) * (1 / 2 * log (ν / (2 * π))) := by ring
  rw [e2]; linarith

/-! ## (b) A variance next to 0 -/

/-- **Theorem 10 (b)** of `frailty.rst`, for any function `ℓ φ θ` that is concave in `φ` at each `θ`.
What the page asks of the slope in `θ` is asked here of what it gives: `ℓ φ θ ≤ ℓ₀ φ + θ F` on `B`. If
on the edge of `B` the log-likelihood without a frailty is lower than at `φ₀` by more than
`θ₁ max (F + q, 0)`, then for all `φ` and all `θ` up to `θ₁` the log-likelihood is at most the highest
without a frailty plus `θ₁ max (F, 0)`. -/
theorem frailty_near_zero {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {ℓ : E → ℝ → ℝ} {S B : Set E}
    {φ₀ : E} {θ₁ F q M : ℝ} (hc : ∀ θ ∈ Icc 0 θ₁, ConcaveOn ℝ S fun φ => ℓ φ θ) (hB : IsClosed B)
    (h₀ : φ₀ ∈ interior B) (hBS : B ⊆ S)
    (up : ∀ φ ∈ B, ∀ θ ∈ Icc 0 θ₁, ℓ φ θ ≤ ℓ φ 0 + θ * F)
    (low : ∀ θ ∈ Icc 0 θ₁, ℓ φ₀ 0 - θ * q ≤ ℓ φ₀ θ)
    (edge : ∀ φ ∈ frontier B, ℓ φ 0 < ℓ φ₀ 0 - θ₁ * max (F + q) 0) (hM : ∀ φ ∈ S, ℓ φ 0 ≤ M) :
    ∀ φ ∈ S, ∀ θ ∈ Icc 0 θ₁, ℓ φ θ ≤ M + θ₁ * max F 0 := by
  have inB : ∀ φ ∈ B, ∀ θ ∈ Icc 0 θ₁, ℓ φ θ ≤ M + θ₁ * max F 0 := by
    intro φ hφ θ hθ
    have h1 := up φ hφ θ hθ
    have h2 := hM φ (hBS hφ)
    have h3 : θ * F ≤ θ₁ * max F 0 :=
      (mul_le_mul_of_nonneg_left (le_max_left F 0) hθ.1).trans
        (mul_le_mul_of_nonneg_right hθ.2 (le_max_right _ _))
    linarith
  intro φ hφ θ hθ
  by_cases hφB : φ ∈ B
  · exact inB φ hφB θ hθ
  -- a point of the edge between `φ₀` and `φ` is lower than `φ₀`, so `φ` is lower still
  have hcs : φ₀ ∈ B := interior_subset h₀
  obtain ⟨z, hz, hzf⟩ : ∃ z ∈ segment ℝ φ₀ φ, z ∈ frontier B := by
    have hp : IsPreconnected (segment ℝ φ₀ φ) := (convex_segment φ₀ φ).isPreconnected
    by_contra hn
    push Not at hn
    have := hp.subset_or_subset isOpen_interior hB.isOpen_compl
      (disjoint_compl_right.mono_left interior_subset) (fun x hx => by
        by_cases hxB : x ∈ B
        · left
          by_contra hxi
          exact hn x hx (by rw [hB.frontier_eq]; exact ⟨hxB, hxi⟩)
        · exact Or.inr hxB)
    rcases this with h | h
    · exact hφB (interior_subset (h (right_mem_segment ℝ φ₀ φ)))
    · exact h (left_mem_segment ℝ φ₀ φ) hcs
  have hzB : z ∈ B := hB.frontier_subset hzf
  have lower : ℓ z θ < ℓ φ₀ θ := by
    have h1 := up z hzB θ hθ
    have h2 := edge z hzf
    have h3 := low θ hθ
    have h4 : θ * (F + q) ≤ θ₁ * max (F + q) 0 :=
      (mul_le_mul_of_nonneg_left (le_max_left _ 0) hθ.1).trans
        (mul_le_mul_of_nonneg_right hθ.2 (le_max_right _ _))
    linarith
  have hmin := (hc θ hθ).ge_on_segment (hBS hcs) hφ hz
  have : ℓ φ θ < ℓ φ₀ θ := by
    rcases min_le_iff.mp hmin with h | h
    · exact absurd (h.trans_lt lower) (lt_irrefl _)
    · exact h.trans_lt lower
  exact this.le.trans (inB φ₀ hcs θ hθ)

/-- The step from a bound on the slope in `θ` to the bound that (b) uses. -/
lemma le_of_slope {f f' : ℝ → ℝ} {θ₁ F : ℝ} (hc : ContinuousOn f (Icc 0 θ₁))
    (hd : ∀ θ ∈ Ioo 0 θ₁, HasDerivAt f (f' θ) θ) (hF : ∀ θ ∈ Ioo 0 θ₁, f' θ ≤ F) {θ : ℝ}
    (hθ : θ ∈ Icc 0 θ₁) : f θ ≤ f 0 + θ * F := by
  rcases hθ.1.eq_or_lt with rfl | h
  · simp
  obtain ⟨x, hx, he⟩ := exists_hasDerivAt_eq_slope f f' h (hc.mono (Icc_subset_Icc_right hθ.2))
    fun x hx => hd x ⟨hx.1, hx.2.trans_le hθ.2⟩
  have := hF x ⟨hx.1, hx.2.trans_le hθ.2⟩
  rw [he, sub_zero, div_le_iff₀ h] at this
  linarith

#print axioms gamma_end
#print axioms gamma_end_sharp
#print axioms lognormal_end
#print axioms frailty_near_zero

end Surpyval.FrailtyEnds
