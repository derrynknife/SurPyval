import SurpyvalProofs.FrailtyNearZero
import SurpyvalProofs.FrailtyLognormal

/-!
# Shared frailty: the lognormal next to a variance of 0

The slope of what a group adds in the variance of a lognormal frailty, the bounds on it of
`docs/proofs/frailty.rst` after Theorem 10, the number `q`, and Theorem 10 (b) with them.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open scoped NNReal
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyConcave
  Surpyval.FrailtyLognormal Surpyval.FrailtyEnds

namespace Surpyval.FrailtyNearZeroLognormal

set_option linter.unusedSectionVars false

/-- What a group adds given the log `w` of its frailty. -/
noncomputable def f (D : ℕ) (H w : ℝ) : ℝ := exp (D * w - H * exp w)

variable {D : ℕ} {H : ℝ}

lemma f_eq (w : ℝ) : f D H w = exp w ^ D * exp (-(exp w * H)) := by
  rw [f, ← exp_natCast_mul, ← exp_add]; ring_nf

lemma f_pos (w : ℝ) : 0 < f D H w := exp_pos _

lemma f_continuous : Continuous (f D H) := by unfold f; fun_prop

lemma f_deriv (w : ℝ) : HasDerivAt (f D H) (f D H w * (D - H * exp w)) w := by
  have := (((hasDerivAt_id' w).const_mul (D : ℝ)).sub ((hasDerivAt_exp w).const_mul H)).exp
  refine this.congr_deriv ?_
  show f D H w * _ = _
  rw [mul_one]

lemma f_deriv2 (w : ℝ) : HasDerivAt (fun w => f D H w * (D - H * exp w))
    (f D H w * ((D - H * exp w) ^ 2 - H * exp w)) w := by
  refine ((f_deriv w).mul (((hasDerivAt_exp w).const_mul H).const_sub (D : ℝ))).congr_deriv ?_
  ring

/-- `x ^ k f` is bounded, `x = H exp w`: every power of the hazard is held by `exp (-x)`. -/
lemma pow_f_le (hH : 0 < H) (k : ℕ) (w : ℝ) :
    (H * exp w) ^ k * f D H w ≤ (D + k).factorial / H ^ D := by
  have h := pow_mul_exp_le (D + k) (u := exp w * H) (H := 1) (by positivity) one_pos
  rw [one_pow, div_one, mul_one] at h
  rw [f_eq, le_div_iff₀ (by positivity)]
  calc _ = (exp w * H) ^ (D + k) * exp (-(exp w * H)) := by rw [pow_add, mul_pow]; ring
    _ ≤ _ := h

/-- A bound on `f`, on its slope and on its second slope. -/
lemma bounds (hH : 0 < H) : ∃ K, 0 ≤ K ∧ ∀ w, f D H w ≤ K ∧ |f D H w * (D - H * exp w)| ≤ K ∧
    |f D H w * ((D - H * exp w) ^ 2 - H * exp w)| ≤ K := by
  set K₀ : ℝ := D.factorial / H ^ D
  set K₁ : ℝ := (D + 1).factorial / H ^ D
  set K₂ : ℝ := (D + 2).factorial / H ^ D
  have h0 : 0 ≤ K₀ := by positivity
  have h1 : 0 ≤ K₁ := by positivity
  have h2 : 0 ≤ K₂ := by positivity
  have hD : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  refine ⟨(1 + D + D ^ 2) * K₀ + (2 + 2 * D) * K₁ + K₂, by positivity, fun w => ?_⟩
  have a0 : f D H w ≤ K₀ := by simpa using pow_f_le (D := D) hH 0 w
  have a1 : H * exp w * f D H w ≤ K₁ := by simpa using pow_f_le (D := D) hH 1 w
  have a2 : (H * exp w) ^ 2 * f D H w ≤ K₂ := pow_f_le (D := D) hH 2 w
  have p0 := (f_pos (D := D) (H := H) w).le
  have p1 : 0 ≤ H * exp w * f D H w := by positivity
  have p2 : 0 ≤ (H * exp w) ^ 2 * f D H w := by positivity
  have b0 := mul_le_mul_of_nonneg_left a0 hD
  have b1 := mul_le_mul_of_nonneg_left a1 hD
  have b2 := mul_le_mul_of_nonneg_left a0 (sq_nonneg (D : ℝ))
  have q0 : 0 ≤ (D : ℝ) * f D H w := by positivity
  have q1 : 0 ≤ (D : ℝ) * (H * exp w * f D H w) := by positivity
  have q2 : 0 ≤ (D : ℝ) ^ 2 * f D H w := by positivity
  have k0 : 0 ≤ (D : ℝ) * K₀ := by positivity
  have k1 : 0 ≤ (D : ℝ) * K₁ := by positivity
  have k2 : 0 ≤ (D : ℝ) ^ 2 * K₀ := by positivity
  refine ⟨by linarith, abs_le.mpr ⟨by linarith, by linarith⟩, abs_le.mpr ⟨by linarith, by linarith⟩⟩

lemma id_integrable : Integrable (fun z : ℝ => z) (gaussianReal 0 1) :=
  (memLp_id_gaussianReal 1).integrable le_rfl

lemma integrable_bounded {g : ℝ → ℝ} (hg : Continuous g) {K : ℝ} (h : ∀ w, |g w| ≤ K) (μ : Measure ℝ)
    [IsFiniteMeasure μ] : Integrable g μ :=
  Integrable.of_bound hg.aestronglyMeasurable K (ae_of_all _ fun w => by rw [Real.norm_eq_abs]; exact h w)

/-- Integration by parts under the normal law of variance 1 (Stein): `E[Z g(s Z)] = s E[g'(s Z)]`. -/
lemma stein {g g' : ℝ → ℝ} (hd : ∀ w, HasDerivAt g (g' w) w) (hc : Continuous g') {K : ℝ}
    (hg : ∀ w, |g w| ≤ K) (hg' : ∀ w, |g' w| ≤ K) (s : ℝ) :
    ∫ z, z * g (s * z) ∂(gaussianReal 0 1) = s * ∫ z, g' (s * z) ∂(gaussianReal 0 1) := by
  have cg : Continuous g := continuous_iff_continuousAt.mpr fun w => (hd w).continuousAt
  have h1 : (1 : ℝ≥0) ≠ 0 := one_ne_zero
  rw [integral_gaussianReal_eq_integral_smul h1, integral_gaussianReal_eq_integral_smul h1, ← integral_const_mul]
  have dp (z : ℝ) : HasDerivAt (gaussianPDFReal 0 1) (-(z * gaussianPDFReal 0 1 z)) z := by
    have : gaussianPDFReal 0 1 = fun z => (√(2 * π * 1))⁻¹ * exp (-(z - 0) ^ 2 / (2 * 1)) := by
      ext z; simp [gaussianPDFReal]
    rw [this]
    refine ((((hasDerivAt_id' z).sub_const 0).fun_pow 2).fun_neg.div_const (2 * 1)).exp.const_mul _ |>.congr_deriv ?_
    push_cast; ring
  have ip : Integrable (gaussianPDFReal 0 1) := integrable_gaussianPDFReal 0 1
  have izp : Integrable fun z => z * gaussianPDFReal 0 1 z := by
    have := id_integrable
    rw [gaussianReal_of_var_ne_zero _ h1, integrable_withDensity_iff_integrable_smul'
      (measurable_gaussianPDF _ _) (ae_of_all _ fun _ => gaussianPDF_lt_top)] at this
    refine this.congr (ae_of_all _ fun z => ?_)
    simp [toReal_gaussianPDF, mul_comm]
  have cs : Continuous fun z => g (s * z) := by fun_prop
  have cs' : Continuous fun z => g' (s * z) := by fun_prop
  have i1 : Integrable fun z => g (s * z) * -(z * gaussianPDFReal 0 1 z) :=
    izp.neg.bdd_mul cs.aestronglyMeasurable (ae_of_all _ fun z => by rw [Real.norm_eq_abs]; exact hg _)
  have i2 : Integrable fun z => (s * g' (s * z)) * gaussianPDFReal 0 1 z := by
    refine ip.bdd_mul (c := |s| * K) (by fun_prop) (ae_of_all _ fun z => ?_)
    rw [Real.norm_eq_abs, abs_mul]; exact mul_le_mul_of_nonneg_left (hg' _) (abs_nonneg _)
  have i3 : Integrable fun z => g (s * z) * gaussianPDFReal 0 1 z :=
    ip.bdd_mul cs.aestronglyMeasurable (ae_of_all _ fun z => by rw [Real.norm_eq_abs]; exact hg _)
  have := integral_mul_deriv_eq_deriv_mul_of_integrable (u := fun z => g (s * z)) (v := gaussianPDFReal 0 1)
    (u' := fun z => s * g' (s * z)) (v' := fun z => -(z * gaussianPDFReal 0 1 z))
    (fun z _ => by
      have := (hd (s * z)).comp z ((hasDerivAt_id' z).const_mul s)
      refine this.congr_deriv ?_; ring) (fun z _ => dp z) i1 i2 i3
  have e1 : ∫ z, g (s * z) * -(z * gaussianPDFReal 0 1 z) = -∫ z, gaussianPDFReal 0 1 z • (z * g (s * z)) := by
    rw [← integral_neg]; congr 1; ext z; simp only [smul_eq_mul]; ring
  have e2 : ∫ z, s * g' (s * z) * gaussianPDFReal 0 1 z = ∫ z, s * (gaussianPDFReal 0 1 z • g' (s * z)) := by
    congr 1; ext z; simp only [smul_eq_mul]; ring
  rw [e1, e2] at this
  linarith

/-- The mean of `g (√θ Z)` has the slope `E[g'' (√θ Z)] / 2` in `θ`. -/
lemma heat {g g' g'' : ℝ → ℝ} (hd : ∀ w, HasDerivAt g (g' w) w) (hd' : ∀ w, HasDerivAt g' (g'' w) w)
    (hc : Continuous g'') {K : ℝ} (hg : ∀ w, |g w| ≤ K) (hg' : ∀ w, |g' w| ≤ K) (hg'' : ∀ w, |g'' w| ≤ K)
    {θ : ℝ} (hθ : 0 < θ) :
    HasDerivAt (fun θ => ∫ z, g (√θ * z) ∂(gaussianReal 0 1))
      (1 / 2 * ∫ z, g'' (√θ * z) ∂(gaussianReal 0 1)) θ := by
  have cg : Continuous g := continuous_iff_continuousAt.mpr fun w => (hd w).continuousAt
  have cg' : Continuous g' := continuous_iff_continuousAt.mpr fun w => (hd' w).continuousAt
  have hK : 0 ≤ K := (abs_nonneg _).trans (hg 0)
  have iz : Integrable (fun z : ℝ => K * |z|) (gaussianReal 0 1) :=
    id_integrable.abs.const_mul K
  -- first in the standard deviation
  have ds (s : ℝ) : HasDerivAt (fun s => ∫ z, g (s * z) ∂(gaussianReal 0 1))
      (∫ z, z * g' (s * z) ∂(gaussianReal 0 1)) s := by
    refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (F := fun s z => g (s * z))
      (F' := fun s z => z * g' (s * z)) (bound := fun z => K * |z|) (s := univ) univ_mem
      (Eventually.of_forall fun s => Continuous.aestronglyMeasurable (by fun_prop))
      (integrable_bounded (by fun_prop) (fun z => hg _) _) (Continuous.aestronglyMeasurable (by fun_prop))
      (ae_of_all _ fun z x _ => ?_) iz (ae_of_all _ fun z x _ => ?_)).2
    · rw [Real.norm_eq_abs, abs_mul, mul_comm]; exact mul_le_mul_of_nonneg_right (hg' _) (abs_nonneg _)
    · have := (hd (x * z)).comp x ((hasDerivAt_id' x).mul_const z)
      refine this.congr_deriv ?_; ring
  have hs : 0 < √θ := sqrt_pos.mpr hθ
  have := (ds √θ).comp θ (hasDerivAt_sqrt hθ.ne')
  refine this.congr_deriv ?_
  rw [stein hd' hc hg' hg'' √θ]
  field_simp

/-- The mean of `x`, or any `q`, given the data of the group. -/
noncomputable def given (D : ℕ) (H θ : ℝ) (q : ℝ → ℝ) : ℝ :=
  (∫ z, q (√θ * z) * f D H (√θ * z) ∂(gaussianReal 0 1)) / ∫ z, f D H (√θ * z) ∂(gaussianReal 0 1)

lemma mass_f {θ : ℝ} (hθ : 0 ≤ θ) : mass (lognormalLaw θ) D H = ∫ z, f D H (√θ * z) ∂(gaussianReal 0 1) := by
  rw [mass_lognormal_std hθ]; simp only [f_eq]

/-- **The slope** of `ψ` in the variance, for the lognormal: `E[(D - x)² - x] / 2` given the data, with
`x = H exp w`. -/
theorem lognormal_slope (hH : 0 < H) {θ : ℝ} (hθ : 0 < θ) :
    HasDerivAt (fun θ => psi (lognormalLaw θ) D H)
      (1 / 2 * given D H θ fun w => (D - H * exp w) ^ 2 - H * exp w) θ := by
  obtain ⟨K, -, hK⟩ := bounds (D := D) hH
  have h := heat (g := f D H) (g' := fun w => f D H w * (D - H * exp w))
    (g'' := fun w => f D H w * ((D - H * exp w) ^ 2 - H * exp w)) f_deriv f_deriv2
    (by have := f_continuous (D := D) (H := H); fun_prop)
    (fun w => by rw [abs_of_pos (f_pos w)]; exact (hK w).1) (fun w => (hK w).2.1) (fun w => (hK w).2.2) hθ
  have hp : 0 < ∫ z, f D H (√θ * z) ∂(gaussianReal 0 1) := by
    rw [← mass_f hθ.le]; exact (lognormalLaw_isFrailty θ).mass_pos D hH
  refine ((h.log hp.ne').congr_of_eventuallyEq ?_).congr_deriv ?_
  · filter_upwards [Ioi_mem_nhds hθ] with x hx
    have hx : 0 < x := hx
    rw [psi, mass_f hx.le]
  · unfold given; simp only [mul_comm]; ring

/-- The number `q` of the page for the lognormal, by Jensen's inequality: `ψ ≥ -H exp (θ / 2)`. -/
theorem lognormal_low {θ : ℝ} (hθ : 0 ≤ θ) (hH : 0 < H) :
    -(H * exp (θ / 2)) ≤ psi (lognormalLaw θ) D H := by
  have hF := lognormalLaw_isFrailty θ
  have hprob := hF.prob
  rw [psi, le_log_iff_exp_le (hF.mass_pos D hH), mass_f hθ]
  have i1 : Integrable (fun z => (D : ℝ) * (√θ * z) - H * exp (√θ * z)) (gaussianReal 0 1) :=
    ((id_integrable.const_mul √θ).const_mul (D : ℝ)).sub
      ((integrable_exp_mul_gaussianReal √θ).const_mul H)
  obtain ⟨K, -, hK⟩ := bounds (D := D) hH
  have i2 : Integrable (fun z => f D H (√θ * z)) (gaussianReal 0 1) :=
    integrable_bounded (K := K) (by have := f_continuous (D := D) (H := H); fun_prop)
      (fun z => by rw [abs_of_pos (f_pos _)]; exact (hK _).1) _
  have j := convexOn_exp.map_integral_le (μ := gaussianReal 0 1) (f := fun z => (D : ℝ) * (√θ * z) - H * exp (√θ * z))
    continuous_exp.continuousOn isClosed_univ (ae_of_all _ fun _ => mem_univ _) i1 i2
  refine le_trans (le_of_eq ?_) j
  congr 1
  have m : ∫ z, exp (√θ * z) ∂(gaussianReal 0 1) = exp (θ / 2) := by
    have := congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) √θ
    simp only [mgf, id, zero_mul, zero_add, NNReal.coe_one, one_mul, sq_sqrt hθ] at this
    exact this
  have z0 : ∫ z, (D : ℝ) * (√θ * z) ∂(gaussianReal 0 1) = 0 := by
    rw [integral_const_mul, integral_const_mul, show ∫ z : ℝ, z ∂(gaussianReal 0 1) = 0 from integral_id_gaussianReal]
    simp
  rw [integral_sub ((id_integrable.const_mul √θ).const_mul (D : ℝ))
    ((integrable_exp_mul_gaussianReal √θ).const_mul H), z0, integral_const_mul, m]
  ring

/-! ## The means given the data -/

lemma exp_mean {θ : ℝ} (hθ : 0 ≤ θ) (a : ℝ) :
    Integrable (fun z => exp (a * (√θ * z))) (gaussianReal 0 1) ∧
      ∫ z, exp (a * (√θ * z)) ∂(gaussianReal 0 1) = exp (θ * a ^ 2 / 2) := by
  have e (z : ℝ) : a * (√θ * z) = a * √θ * z := by ring
  simp only [e]
  refine ⟨integrable_exp_mul_gaussianReal _, ?_⟩
  have := congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) (a * √θ)
  simp only [mgf, id, zero_mul, zero_add, NNReal.coe_one, one_mul, mul_pow, sq_sqrt hθ] at this
  rw [this]; ring_nf

lemma exp_f_integrable (hH : 0 < H) (k : ℕ) (θ : ℝ) :
    Integrable (fun z => exp (√θ * z) ^ k * f D H (√θ * z)) (gaussianReal 0 1) := by
  have := f_continuous (D := D) (H := H)
  refine integrable_bounded (K := (D + k).factorial / H ^ D / H ^ k) (by fun_prop) (fun z => ?_) _
  have p := f_pos (D := D) (H := H) (√θ * z)
  rw [abs_of_pos (by positivity), le_div_iff₀ (by positivity)]
  refine (le_of_eq ?_).trans (pow_f_le (D := D) hH k (√θ * z))
  rw [mul_pow]; ring

lemma f_mean_pos (hH : 0 < H) (θ : ℝ) : 0 < ∫ z, f D H (√θ * z) ∂(gaussianReal 0 1) := by
  have i : Integrable (fun z => f D H (√θ * z)) (gaussianReal 0 1) := by
    simpa using exp_f_integrable (D := D) hH 0 θ
  exact integral_exp_pos i

/-- A rising and a falling factor, at both sides of the place `w₀`. -/
lemma cross (hH : 0 < H) (k : ℕ) (w₀ w : ℝ) :
    (exp w₀ ^ k - exp w ^ k) * exp (D * w) * exp (-(H * exp w₀)) ≤
      exp w₀ ^ k * f D H w - exp w ^ k * f D H w := by
  have fe : f D H w = exp (D * w) * exp (-(H * exp w)) := by rw [f, ← exp_add]; ring_nf
  have : 0 ≤ (exp w₀ ^ k - exp w ^ k) * (exp (-(H * exp w)) - exp (-(H * exp w₀))) := by
    rcases le_total w w₀ with h | h
    · have h1 : exp w ≤ exp w₀ := exp_le_exp.mpr h
      have h2 : H * exp w ≤ H * exp w₀ := by gcongr
      refine mul_nonneg (sub_nonneg.mpr (by gcongr)) (sub_nonneg.mpr (exp_le_exp.mpr (by linarith)))
    · have h1 : exp w₀ ≤ exp w := exp_le_exp.mpr h
      have h2 : H * exp w₀ ≤ H * exp w := by gcongr
      refine mul_nonneg_of_nonpos_of_nonpos (sub_nonpos.mpr (by gcongr))
        (sub_nonpos.mpr (exp_le_exp.mpr (by linarith)))
  have h2 := mul_nonneg (exp_pos (D * w)).le this
  rw [fe, ← sub_nonneg]
  refine h2.trans_eq ?_
  ring

/-- The falling factor `exp (-H exp w)` lowers the mean of the rising `exp (k w)`: it is at most the
mean without it, which is that of a normal law of mean `D θ` and variance `θ`. -/
lemma given_exp_le (hH : 0 < H) {θ : ℝ} (hθ : 0 < θ) {k : ℕ} (hk : 1 ≤ k) :
    given D H θ (fun w => exp w ^ k) ≤ exp (θ * (k * D + k ^ 2 / 2)) := by
  have hk0 : (0 : ℝ) < k := by exact_mod_cast hk
  -- the place at which `exp (k w)` is its mean
  obtain ⟨w₀, hw₀⟩ : ∃ w₀ : ℝ, exp (θ * (k * D + k ^ 2 / 2)) = exp w₀ ^ k :=
    ⟨θ * (k * D + k ^ 2 / 2) / k, by rw [← exp_natCast_mul]; congr 1; field_simp⟩
  obtain ⟨g₀, hg₀⟩ : ∃ g₀ : ℝ, g₀ = exp (-(H * exp w₀)) := ⟨_, rfl⟩
  have i0 : Integrable (fun z => f D H (√θ * z)) (gaussianReal 0 1) := by
    simpa using exp_f_integrable (D := D) hH 0 θ
  have ik := exp_f_integrable (D := D) hH k θ
  obtain ⟨i1, m1⟩ := exp_mean hθ.le (D : ℝ)
  obtain ⟨i2, m2⟩ := exp_mean hθ.le ((D : ℝ) + k)
  have e (z : ℝ) : (exp w₀ ^ k - exp (√θ * z) ^ k) * exp (D * (√θ * z)) * g₀ =
      exp w₀ ^ k * g₀ * exp (D * (√θ * z)) - g₀ * exp (((D : ℝ) + k) * (√θ * z)) := by
    have : exp (√θ * z) ^ k * exp (D * (√θ * z)) = exp (((D : ℝ) + k) * (√θ * z)) := by
      rw [← exp_natCast_mul, ← exp_add]; ring_nf
    rw [← this]; ring
  have i3 : Integrable (fun z => exp w₀ ^ k * g₀ * exp (D * (√θ * z)) - g₀ * exp (((D : ℝ) + k) * (√θ * z)))
      (gaussianReal 0 1) := (i1.const_mul _).sub (i2.const_mul _)
  have i4 : Integrable (fun z => exp w₀ ^ k * f D H (√θ * z) - exp (√θ * z) ^ k * f D H (√θ * z))
      (gaussianReal 0 1) := (i0.const_mul _).sub ik
  have key := integral_mono i3 i4 fun z => by
    have := cross (D := D) hH k w₀ (√θ * z)
    rw [← hg₀, e] at this
    exact this
  rw [integral_sub (i1.const_mul _) (i2.const_mul _), integral_const_mul, integral_const_mul, m1, m2,
    integral_sub (i0.const_mul _) ik, integral_const_mul] at key
  have z0 : exp w₀ ^ k * g₀ * exp (θ * D ^ 2 / 2) = g₀ * exp (θ * ((D : ℝ) + k) ^ 2 / 2) := by
    rw [← hw₀, mul_right_comm, ← exp_add, mul_comm g₀]
    congr 2; ring
  rw [z0, sub_self] at key
  rw [given, div_le_iff₀ (f_mean_pos hH θ), hw₀]
  linarith

/-- `E[exp w] ≥ exp (E w)`, with `E w = θ E[D - x]` by parts, given the data. -/
lemma given_exp_ge (hH : 0 < H) {θ : ℝ} (hθ : 0 < θ) :
    exp (θ * (D - H * exp (θ * (D + 1 / 2)))) ≤ given D H θ exp := by
  have hp := f_mean_pos (D := D) hH θ
  obtain ⟨K, -, hK⟩ := bounds (D := D) hH
  have cf := f_continuous (D := D) (H := H)
  have i0 : Integrable (fun z => f D H (√θ * z)) (gaussianReal 0 1) := by
    simpa using exp_f_integrable (D := D) hH 0 θ
  have i1 : Integrable (fun z => exp (√θ * z) * f D H (√θ * z)) (gaussianReal 0 1) := by
    simpa using exp_f_integrable (D := D) hH 1 θ
  have iw : Integrable (fun z => √θ * z * f D H (√θ * z)) (gaussianReal 0 1) := by
    refine (id_integrable.const_mul √θ).mul_bdd (c := K) (by fun_prop) (ae_of_all _ fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (f_pos _)]; exact (hK _).1
  -- the mean of `w`
  have m : ∫ z, √θ * z * f D H (√θ * z) ∂(gaussianReal 0 1) =
      θ * (D * ∫ z, f D H (√θ * z) ∂(gaussianReal 0 1) - H * ∫ z, exp (√θ * z) * f D H (√θ * z) ∂(gaussianReal 0 1)) := by
    have st := stein (g := f D H) (g' := fun w => f D H w * (D - H * exp w)) f_deriv (by fun_prop)
      (fun w => by rw [abs_of_pos (f_pos w)]; exact (hK w).1) (fun w => (hK w).2.1) √θ
    have e1 : ∀ z, √θ * z * f D H (√θ * z) = √θ * (z * f D H (√θ * z)) := fun z => by ring
    simp only [e1]
    rw [integral_const_mul, st, ← mul_assoc, mul_self_sqrt hθ.le]
    have e2 : ∀ z, f D H (√θ * z) * (D - H * exp (√θ * z)) =
        D * f D H (√θ * z) - H * (exp (√θ * z) * f D H (√θ * z)) := fun z => by ring
    simp only [e2]
    rw [integral_sub (i0.const_mul _) (i1.const_mul _), integral_const_mul, integral_const_mul]
  have up := given_exp_le (D := D) hH hθ le_rfl
  simp only [pow_one, Nat.cast_one, one_mul, one_pow] at up
  set I := ∫ z, f D H (√θ * z) ∂(gaussianReal 0 1)
  set E := ∫ z, exp (√θ * z) * f D H (√θ * z) ∂(gaussianReal 0 1)
  have gE : given D H θ exp = E / I := rfl
  set μ := θ * (D - H * (E / I)) with hμ
  -- the tangent of `exp` at the mean
  have t : exp μ * I ≤ E := by
    have h : ∫ z, exp μ * (1 + (√θ * z - μ)) * f D H (√θ * z) ∂(gaussianReal 0 1) = exp μ * I := by
      have : ∀ z, exp μ * (1 + (√θ * z - μ)) * f D H (√θ * z) =
          exp μ * (1 - μ) * f D H (√θ * z) + exp μ * (√θ * z * f D H (√θ * z)) := fun z => by ring
      simp only [this]
      rw [integral_add (i0.const_mul _) (iw.const_mul _), integral_const_mul, integral_const_mul, m]
      have : θ * (D * I - H * E) = μ * I := by rw [hμ]; field_simp
      rw [this]; ring
    rw [← h]
    refine integral_mono ?_ i1 fun z => ?_
    · refine ((i0.const_mul (exp μ * (1 - μ))).add (iw.const_mul (exp μ))).congr (ae_of_all _ fun z => ?_)
      simp only [Pi.add_apply]; ring
    · refine mul_le_mul_of_nonneg_right ?_ (f_pos _).le
      have := add_one_le_exp (√θ * z - μ)
      calc _ ≤ exp μ * exp (√θ * z - μ) := by gcongr; linarith
        _ = _ := by rw [← exp_add]; ring_nf
  rw [gE] at up ⊢
  rw [le_div_iff₀ hp]
  refine le_trans (mul_le_mul_of_nonneg_right (exp_le_exp.mpr ?_) hp.le) t
  rw [hμ]
  gcongr

/-- The bound of the page on the slope, for the lognormal: `F` at one `θ`. -/
noncomputable def slopeBound (D : ℕ) (H θ : ℝ) : ℝ :=
  1 / 2 * (D ^ 2 - (2 * D + 1) * H * exp (θ * (D - H * exp (θ * (D + 1 / 2)))) + H ^ 2 * exp (2 * θ * (D + 1)))

theorem lognormal_slope_le (hH : 0 < H) {θ : ℝ} (hθ : 0 < θ) :
    1 / 2 * given D H θ (fun w => (D - H * exp w) ^ 2 - H * exp w) ≤ slopeBound D H θ := by
  have hp := f_mean_pos (D := D) hH θ
  have a1 := given_exp_ge (D := D) hH hθ
  have a2 := given_exp_le (D := D) hH hθ (k := 2) (by norm_num)
  have i0 : Integrable (fun z => f D H (√θ * z)) (gaussianReal 0 1) := by
    simpa using exp_f_integrable (D := D) hH 0 θ
  have i1 : Integrable (fun z => exp (√θ * z) * f D H (√θ * z)) (gaussianReal 0 1) := by
    simpa using exp_f_integrable (D := D) hH 1 θ
  have i2 := exp_f_integrable (D := D) hH 2 θ
  have e : given D H θ (fun w => (D - H * exp w) ^ 2 - H * exp w) =
      D ^ 2 - (2 * D + 1) * H * given D H θ exp + H ^ 2 * given D H θ (fun w => exp w ^ 2) := by
    unfold given
    have : ∀ z, ((D - H * exp (√θ * z)) ^ 2 - H * exp (√θ * z)) * f D H (√θ * z) =
        D ^ 2 * f D H (√θ * z) - (2 * D + 1) * H * (exp (√θ * z) * f D H (√θ * z)) +
          H ^ 2 * (exp (√θ * z) ^ 2 * f D H (√θ * z)) := fun z => by ring
    simp only [this]
    have i01 : Integrable (fun z => (D : ℝ) ^ 2 * f D H (√θ * z) -
      (2 * D + 1) * H * (exp (√θ * z) * f D H (√θ * z))) (gaussianReal 0 1) :=
      (i0.const_mul _).sub (i1.const_mul _)
    rw [integral_add i01 (i2.const_mul _),
      integral_sub (i0.const_mul _) (i1.const_mul _), integral_const_mul, integral_const_mul, integral_const_mul]
    field_simp
  rw [e, slopeBound]
  rw [show θ * (((2 : ℕ) : ℝ) * D + ((2 : ℕ) : ℝ) ^ 2 / 2) = 2 * θ * (D + 1) by push_cast; ring] at a2
  have b1 := mul_le_mul_of_nonneg_left a1 (show 0 ≤ (2 * (D : ℝ) + 1) * H by positivity)
  have b2 := mul_le_mul_of_nonneg_left a2 (show 0 ≤ H ^ 2 by positivity)
  linarith

/-! ## Theorem 10 (b) for the lognormal -/

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- **Theorem 10 (b)** of `frailty.rst` *for the lognormal*, with the page's `F` and `q`: `F₁` is at
least the sum of the bounds on the slope over `B` and the variances up to `θ₁`, and
`q = ∑ H_g(φ₀) (exp (θ₁ / 2) - 1) / θ₁`. Every group has an atom, as on the page. -/
theorem lognormal_near_zero (hs : d.Spans) (hg : ∀ g, ∃ m, d.group m = g) {B : Set (κ → ℝ)}
    (hB : IsClosed B) (hBr : B ⊆ d.range) {φ₀ : κ → ℝ} (h₀ : φ₀ ∈ interior B) {θ₁ F₁ M : ℝ} (hθ₁ : 0 < θ₁)
    (hF : ∀ φ ∈ B, ∀ θ ∈ Ioo 0 θ₁, ∑ g, slopeBound (d.count g) (d.hazard φ g) θ ≤ F₁)
    (edge : ∀ φ ∈ frontier B, d.logLik φ (lognormalLaw 0) < d.logLik φ₀ (lognormalLaw 0) -
      θ₁ * max (F₁ + (∑ g, d.hazard φ₀ g) * (exp (θ₁ / 2) - 1) / θ₁) 0)
    (hM : ∀ φ ∈ d.range, d.logLik φ (lognormalLaw 0) ≤ M) :
    ∀ φ ∈ d.range, ∀ θ ∈ Icc 0 θ₁, d.logLik φ (lognormalLaw θ) ≤ M + θ₁ * max F₁ 0 := by
  have hp (φ : κ → ℝ) (g : γ) : 0 < d.hazard φ g := by
    obtain ⟨m, rfl⟩ := hg g; exact hazard_pos_of_atom d φ m
  refine frailty_near_zero (ℓ := fun φ θ => d.logLik φ (lognormalLaw θ))
    (fun θ hθ => (lognormal_strict d hs hθ.1).concaveOn) hB h₀ hBr (fun φ hφ θ hθ => ?_) (fun θ hθ => ?_) edge hM
  · refine le_of_slope (f := fun θ => d.logLik φ (lognormalLaw θ)) (f' := fun θ => ∑ g, 1 / 2 *
      given (d.count g) (d.hazard φ g) θ fun w => (d.count g - d.hazard φ g * exp w) ^ 2 - d.hazard φ g * exp w)
      ?_ (fun θ hθ => ?_) (fun θ hθ => ?_) hθ
    · unfold Data.logLik
      refine continuousOn_const.add (continuousOn_finsetSum _ fun g _ => ?_)
      exact ((lognormal_continuousOn _ (hp φ g)).mono Icc_subset_Ici_self).log
        fun θ _ => ((lognormalLaw_isFrailty θ).mass_pos _ (hp φ g)).ne'
    · unfold Data.logLik
      exact (HasDerivAt.fun_sum fun g _ => lognormal_slope (hp φ g) hθ.1).const_add _
    · exact (Finset.sum_le_sum fun g _ => lognormal_slope_le (hp φ g) hθ.1).trans (hF φ hφ θ hθ)
  · have h1 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
      lognormal_low (D := d.count g) hθ.1 (hp φ₀ g)
    rw [Finset.sum_neg_distrib, ← Finset.sum_mul] at h1
    have z : ∑ g, psi (lognormalLaw 0) (d.count g) (d.hazard φ₀ g) = -∑ g, d.hazard φ₀ g := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun g _ => by rw [lognormalLaw_zero, psi, mass_dirac, log_exp]
    have hS : 0 ≤ ∑ g, d.hazard φ₀ g := Finset.sum_nonneg fun g _ => (hp φ₀ g).le
    -- `(exp (θ / 2) - 1) / θ` rises
    have c : exp (θ / 2) - 1 ≤ θ * ((exp (θ₁ / 2) - 1) / θ₁) := by
      have := convexOn_exp.2 (mem_univ (0 : ℝ)) (mem_univ (θ₁ / 2)) (show 0 ≤ 1 - θ / θ₁ by
        rw [sub_nonneg, div_le_one hθ₁]; exact hθ.2) (show 0 ≤ θ / θ₁ by have := hθ.1; positivity) (by ring)
      simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, mul_one] at this
      rw [show θ / θ₁ * (θ₁ / 2) = θ / 2 by field_simp] at this
      have e : θ * ((exp (θ₁ / 2) - 1) / θ₁) = θ / θ₁ * exp (θ₁ / 2) - θ / θ₁ := by field_simp
      rw [e]; linarith
    have c2 := mul_le_mul_of_nonneg_left c hS
    have e3 : θ * ((∑ g, d.hazard φ₀ g) * (exp (θ₁ / 2) - 1) / θ₁) =
        (∑ g, d.hazard φ₀ g) * (θ * ((exp (θ₁ / 2) - 1) / θ₁)) := by ring
    simp only [Data.logLik]; rw [e3, z]; linarith

#print axioms lognormal_slope_le
#print axioms lognormal_near_zero
#print axioms lognormal_slope
#print axioms lognormal_low

end Surpyval.FrailtyNearZeroLognormal
