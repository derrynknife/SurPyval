import SurpyvalProofs.TruncatedRates
import Mathlib.Probability.Moments.SubGaussian

/-!
# The ceiling of a box, for one row

For **Theorem 12** of `docs/proofs/truncated.rst`: (1) and (2) of "The ceiling of a box", without a derivative under the integral sign.

A member has the density `exp ψ` over its integral. From the centre of a box, `ψ₀`, a step leads to `ψ₁`; `f` is the first derivative of `ψ` along the step and `X` the second. By Taylor's theorem `ψ₁ = ψ₀ + f + ρ`
with `2 ρ` between the lowest and the highest `X` (`taylor_rest`). `row_ceiling` is then the page's (1) with its (2) for a range in a window, `known_ceiling` for an exact failure. The two sets may be without an end: what is
asked is that `f` has a mean, and lies between two numbers on the row's own part.
-/

open Real Set MeasureTheory ProbabilityTheory

namespace Surpyval.TruncatedBox

/-- The mean of `f` on `S` where `p` is the density but for a constant. -/
noncomputable def mean (S : Set ℝ) (p f : ℝ → ℝ) : ℝ := (∫ y in S, p y * f y) / ∫ y in S, p y

variable {S : Set ℝ} {p f : ℝ → ℝ}

/-- Jensen's inequality, for the exponential. -/
lemma exp_mean_le (hP : 0 < ∫ y in S, p y) (h0 : ∀ y, 0 ≤ p y) (hp : IntegrableOn p S) (hf : IntegrableOn (fun y => p y * f y) S) (he : IntegrableOn (fun y => p y * exp (f y)) S) :
    (∫ y in S, p y) * exp (mean S p f) ≤ ∫ y in S, p y * exp (f y) := by
  set m := mean S p f with hm
  have em : ∫ y in S, p y * f y = m * ∫ y in S, p y := by rw [hm]; unfold mean; field_simp
  have i1 : IntegrableOn (fun y => exp m * (p y * f y) + exp m * (1 - m) * p y) S := (hf.const_mul _).add (hp.const_mul _)
  have := integral_mono i1 he fun y => by
    have : exp m * (f y - m + 1) ≤ exp (f y) := by
      calc exp m * (f y - m + 1) ≤ exp m * exp (f y - m) := by gcongr; exact add_one_le_exp _
        _ = exp (f y) := by rw [← exp_add]; ring_nf
    simp only
    nlinarith [mul_le_mul_of_nonneg_left this (h0 y)]
  rw [integral_add (hf.const_mul _) (hp.const_mul _), integral_const_mul, integral_const_mul, em] at this
  linarith

/-- Hoeffding's lemma: the variance of numbers from `α` to `β` is a quarter of `(β - α)²` at most, all along the step. -/
lemma exp_mean_ge {α β : ℝ} (hS : MeasurableSet S) (hP : 0 < ∫ y in S, p y) (h0 : ∀ y, 0 ≤ p y) (hp : IntegrableOn p S) (hmp : Measurable p) (hmf : Measurable f) (hb : ∀ y ∈ S, f y ∈ Icc α β) :
    ∫ y in S, p y * exp (f y) ≤ (∫ y in S, p y) * exp (mean S p f + (β - α) ^ 2 / 8) := by
  set P := ∫ y in S, p y with hPd
  set w : ℝ → NNReal := fun y => Real.toNNReal (p y / P)
  have mw : Measurable w := (hmp.div_const P).real_toNNReal
  have cw : ∀ y, ((w y : NNReal) : ℝ) = p y / P := fun y => Real.coe_toNNReal _ (div_nonneg (h0 y) hP.le)
  set ν := (volume.restrict S).withDensity (fun y => (w y : ENNReal)) with hν
  have int : ∀ g : ℝ → ℝ, ∫ y, g y ∂ν = (∫ y in S, p y * g y) / P := fun g => by
    rw [hν, integral_withDensity_eq_integral_smul mw, ← integral_div]
    exact integral_congr_ae (Filter.Eventually.of_forall fun y => by simp only [NNReal.smul_def, cw, smul_eq_mul]; ring)
  haveI : IsProbabilityMeasure ν := ⟨by
    rw [hν, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ]
    have e : ∀ y, (w y : ENNReal) = ENNReal.ofReal (p y / P) := fun y => rfl
    simp only [e]
    rw [← ofReal_integral_eq_lintegral_ofReal (hp.div_const P) (Filter.Eventually.of_forall fun y => div_nonneg (h0 y) hP.le), integral_div, ← hPd, div_self hP.ne', ENNReal.ofReal_one]⟩
  have ae : ∀ᵐ y ∂ν, f y ∈ Icc α β := (withDensity_absolutelyContinuous _ _).ae_le ((ae_restrict_iff' hS).mpr (Filter.Eventually.of_forall hb))
  have k := (hasSubgaussianMGF_of_mem_Icc hmf.aemeasurable ae).mgf_le 1
  have em : ∫ y, f y ∂ν = mean S p f := int f
  rw [mgf, em, int] at k
  have e1 : ∀ y, p y * exp (1 * (f y - mean S p f)) = p y * exp (f y) * exp (-mean S p f) := fun y => by rw [one_mul, sub_eq_add_neg, exp_add]; ring
  simp only [e1] at k
  rw [integral_mul_const, div_le_iff₀ hP, exp_neg, ← div_eq_mul_inv, div_le_iff₀ (exp_pos _)] at k
  refine k.trans (le_of_eq ?_)
  rw [exp_add]
  have : (((‖β - α‖₊ / 2) ^ 2 : NNReal) : ℝ) * 1 ^ 2 / 2 = (β - α) ^ 2 / 8 := by push_cast; rw [Real.norm_eq_abs, div_pow, sq_abs]; ring
  rw [this]; ring

lemma rest_above {g g' g'' : ℝ → ℝ} {k : ℝ} (h1 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt g (g' s) s) (h2 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt g' (g'' s) s) (hk : ∀ s ∈ Icc (0 : ℝ) 1, k ≤ g'' s) : k ≤ 2 * (g 1 - g 0 - g' 0) := by
  have a1 : MonotoneOn (fun s => g' s - k * s) (Icc 0 1) := by
    have d : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => g' s - k * s) (g'' s - k) s := fun s hs => ((h2 s hs).fun_sub ((hasDerivAt_id s).const_mul k)).congr_deriv (by ring)
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun s hs => (d s hs).continuousAt.continuousWithinAt) (fun s hs => (d s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => ?_
    rw [(d s (interior_subset hs)).deriv]; linarith [hk s (interior_subset hs)]
  have a2 : MonotoneOn (fun s => g s - g' 0 * s - k * s ^ 2 / 2) (Icc 0 1) := by
    have d : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt (fun s => g s - g' 0 * s - k * s ^ 2 / 2) (g' s - g' 0 - k * s) s := fun s hs => (((h1 s hs).fun_sub ((hasDerivAt_id s).const_mul (g' 0))).fun_sub ((((hasDerivAt_id s).pow 2).const_mul k).div_const 2)).congr_deriv (by simp; ring)
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 1) (fun s hs => (d s hs).continuousAt.continuousWithinAt) (fun s hs => (d s (interior_subset hs)).differentiableAt.differentiableWithinAt) fun s hs => ?_
    have hs := interior_subset hs
    rw [(d s hs).deriv]
    have := a1 (left_mem_Icc.mpr zero_le_one) hs hs.1
    simp only [mul_zero, sub_zero] at this; linarith
  have := a2 (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_le_one
  simp only at this; linarith

/-- Taylor's theorem along a step: the rest is half of what the second derivative is somewhere on it. -/
lemma taylor_rest {g g' g'' : ℝ → ℝ} {lo hi : ℝ} (h1 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt g (g' s) s) (h2 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt g' (g'' s) s) (h : ∀ s ∈ Icc (0 : ℝ) 1, g'' s ∈ Icc lo hi) :
    2 * (g 1 - g 0 - g' 0) ∈ Icc lo hi := by
  refine ⟨rest_above h1 h2 fun s hs => (h s hs).1, ?_⟩
  have := rest_above (g := fun s => -g s) (g' := fun s => -g' s) (g'' := fun s => -g'' s) (k := -hi) (fun s hs => (h1 s hs).neg) (fun s hs => (h2 s hs).neg) fun s hs => neg_le_neg (h s hs).2
  linarith

/-- What a member gives a set, but for the factor that is the same for every set. -/
noncomputable def mass (S : Set ℝ) (ψ : ℝ → ℝ) : ℝ := ∫ y in S, exp (ψ y)

/-- From one member to another, `f` the first derivative along the step: a ceiling of what a set can gain. -/
lemma mass_le {ψ₀ ψ₁ f : ℝ → ℝ} {hi α β : ℝ} (hS : MeasurableSet S) (mψ : Measurable ψ₀) (mf : Measurable f) (h0 : 0 < mass S ψ₀) (hi0 : IntegrableOn (fun y => exp (ψ₀ y)) S)
    (hr : ∀ y ∈ S, 2 * (ψ₁ y - ψ₀ y - f y) ≤ hi) (hb : ∀ y ∈ S, f y ∈ Icc α β) : mass S ψ₁ ≤ mass S ψ₀ * exp (mean S (fun y => exp (ψ₀ y)) f + (β - α) ^ 2 / 8 + hi / 2) := by
  have k := exp_mean_ge hS h0 (fun y => (exp_pos _).le) hi0 mψ.exp mf hb
  have ib : IntegrableOn (fun y => exp (ψ₀ y) * exp (f y)) S := by
    refine Integrable.mono' (hi0.mul_const (exp β)) (mψ.exp.mul mf.exp).aestronglyMeasurable ((ae_restrict_iff' hS).mpr (Filter.Eventually.of_forall fun y hy => ?_))
    rw [Real.norm_of_nonneg (by positivity)]
    have := (hb y hy).2; gcongr
  have le : mass S ψ₁ ≤ exp (hi / 2) * ∫ y in S, exp (ψ₀ y) * exp (f y) := by
    rw [← integral_const_mul]
    refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun y => (exp_pos _).le) (ib.const_mul _) ((ae_restrict_iff' hS).mpr (Filter.Eventually.of_forall fun y hy => ?_))
    simp only
    rw [← exp_add, ← exp_add]; exact exp_le_exp.mpr (by linarith [hr y hy])
  refine le.trans ((mul_le_mul_of_nonneg_left k (exp_pos _).le).trans (le_of_eq ?_))
  unfold mass; rw [exp_add _ (hi / 2)]; ring

lemma le_mass {ψ₀ ψ₁ f : ℝ → ℝ} {lo : ℝ} (hS : MeasurableSet S) (mψ : Measurable ψ₀) (mf : Measurable f) (h0 : 0 < mass S ψ₀) (hi0 : IntegrableOn (fun y => exp (ψ₀ y)) S) (hi1 : IntegrableOn (fun y => exp (ψ₁ y)) S)
    (hm : IntegrableOn (fun y => exp (ψ₀ y) * f y) S) (hr : ∀ y ∈ S, lo ≤ 2 * (ψ₁ y - ψ₀ y - f y)) : mass S ψ₀ * exp (mean S (fun y => exp (ψ₀ y)) f + lo / 2) ≤ mass S ψ₁ := by
  have pt : ∀ y ∈ S, exp (lo / 2) * (exp (ψ₀ y) * exp (f y)) ≤ exp (ψ₁ y) := fun y hy => by
    rw [← exp_add, ← exp_add]; exact exp_le_exp.mpr (by linarith [hr y hy])
  have ib : IntegrableOn (fun y => exp (lo / 2) * (exp (ψ₀ y) * exp (f y))) S := by
    refine Integrable.mono' hi1 ((mψ.exp.mul mf.exp).const_mul _).aestronglyMeasurable ((ae_restrict_iff' hS).mpr (Filter.Eventually.of_forall fun y hy => ?_))
    rw [Real.norm_of_nonneg (by positivity)]; exact pt y hy
  have ib' : IntegrableOn (fun y => exp (ψ₀ y) * exp (f y)) S := by
    have := ib.const_mul (exp (-(lo / 2)))
    refine this.congr (Filter.Eventually.of_forall fun y => ?_)
    simp only; rw [← mul_assoc, ← exp_add]; simp
  have k := exp_mean_le h0 (fun y => (exp_pos _).le) hi0 hm ib'
  have le : exp (lo / 2) * ∫ y in S, exp (ψ₀ y) * exp (f y) ≤ mass S ψ₁ := by
    rw [← integral_const_mul]
    exact setIntegral_mono_on ib hi1 hS pt
  refine le_trans (le_of_eq ?_) ((mul_le_mul_of_nonneg_left k (exp_pos _).le).trans le)
  unfold mass; rw [exp_add _ (lo / 2)]; ring

/-- What a range `E` in a window `F` adds, and what an exact failure at `y` adds, where `ψ` is the log density but for a constant. -/
noncomputable def rowRange (E F : Set ℝ) (ψ : ℝ → ℝ) : ℝ := log (mass E ψ) - log (mass F ψ)
noncomputable def rowKnown (y : ℝ) (F : Set ℝ) (ψ : ℝ → ℝ) : ℝ := ψ y - log (mass F ψ)

/-- A set on which two members and a step between them are in order: both have a chance there, and the step a mean. -/
structure Good (S : Set ℝ) (ψ₀ ψ₁ f : ℝ → ℝ) : Prop where
  set : MeasurableSet S
  pos₀ : 0 < mass S ψ₀
  pos₁ : 0 < mass S ψ₁
  int₀ : IntegrableOn (fun y => exp (ψ₀ y)) S
  int₁ : IntegrableOn (fun y => exp (ψ₁ y)) S
  first : IntegrableOn (fun y => exp (ψ₀ y) * f y) S

/-- The slope of a range's row along the step (`row_slope`), and of an exact failure's. -/
noncomputable def slopeRange (E F : Set ℝ) (ψ f : ℝ → ℝ) : ℝ := mean E (fun y => exp (ψ y)) f - mean F (fun y => exp (ψ y)) f
noncomputable def slopeKnown (y : ℝ) (F : Set ℝ) (ψ f : ℝ → ℝ) : ℝ := f y - mean F (fun y => exp (ψ y)) f

/-- **(1) and (2) of "The ceiling of a box", for a range.** `lo` and `hi` are the least and the highest second derivative of `ψ` in the window, `α` and `β` those of the first on the row's own part. -/
theorem range_ceiling {E F : Set ℝ} {ψ₀ ψ₁ f : ℝ → ℝ} {lo hi α β : ℝ} (mψ : Measurable ψ₀) (mf : Measurable f) (hE : Good E ψ₀ ψ₁ f) (hF : Good F ψ₀ ψ₁ f) (hEF : E ⊆ F)
    (hr : ∀ y ∈ F, 2 * (ψ₁ y - ψ₀ y - f y) ∈ Icc lo hi) (hb : ∀ y ∈ E, f y ∈ Icc α β) :
    rowRange E F ψ₁ ≤ rowRange E F ψ₀ + slopeRange E F ψ₀ f + ((hi - lo) + (β - α) ^ 2 / 4) / 2 := by
  have a := log_le_log hE.pos₁ (mass_le hE.set mψ mf hE.pos₀ hE.int₀ (fun y hy => (hr y (hEF hy)).2) hb)
  have b := log_le_log (mul_pos hF.pos₀ (exp_pos _)) (le_mass hF.set mψ mf hF.pos₀ hF.int₀ hF.int₁ hF.first fun y hy => (hr y hy).1)
  rw [log_mul hE.pos₀.ne' (exp_pos _).ne', log_exp] at a
  rw [log_mul hF.pos₀.ne' (exp_pos _).ne', log_exp] at b
  unfold rowRange slopeRange; linarith

/-- **(1) and (2) for an exact failure**, whose last term is 0. -/
theorem known_ceiling {F : Set ℝ} {ψ₀ ψ₁ f : ℝ → ℝ} {lo hi y : ℝ} (mψ : Measurable ψ₀) (mf : Measurable f) (hF : Good F ψ₀ ψ₁ f) (hy : y ∈ F) (hr : ∀ y ∈ F, 2 * (ψ₁ y - ψ₀ y - f y) ∈ Icc lo hi) :
    rowKnown y F ψ₁ ≤ rowKnown y F ψ₀ + slopeKnown y F ψ₀ f + (hi - lo) / 2 := by
  have b := log_le_log (mul_pos hF.pos₀ (exp_pos _)) (le_mass hF.set mψ mf hF.pos₀ hF.int₀ hF.int₁ hF.first fun y hy => (hr y hy).1)
  rw [log_mul hF.pos₀.ne' (exp_pos _).ne', log_exp] at b
  have := (hr y hy).2
  unfold rowKnown slopeKnown; linarith

/-! ## The slope of a row, and the sum over the rows -/

/-- The derivative of the log of a set's mass, along a step, is the mean of `f` on the set. -/
lemma mass_slope {ψ : ℝ → ℝ → ℝ} {f : ℝ → ℝ} {C K : ℝ} (hK : 0 ≤ K) (mψ : Measurable (ψ 0)) (mf : Measurable f) (hg : ∀ s ∈ Icc (-1 : ℝ) 1, Good S (ψ 0) (ψ s) f)
    (hr : ∀ s ∈ Icc (-1 : ℝ) 1, ∀ y ∈ S, |2 * (ψ s y - ψ 0 y - s * f y)| ≤ C * s ^ 2) (hb : ∀ y ∈ S, |f y| ≤ K) : HasDerivAt (fun s => log (mass S (ψ s))) (mean S (fun y => exp (ψ 0 y)) f) 0 := by
  set m := mean S (fun y => exp (ψ 0 y)) f with hm
  have near : ∀ s ∈ Icc (-1 : ℝ) 1, |log (mass S (ψ s)) - log (mass S (ψ 0)) - s * m| ≤ (K ^ 2 / 2 + C / 2) * s ^ 2 := fun s hs => by
    have g := hg s hs
    have ms : mean S (fun y => exp (ψ 0 y)) (fun y => s * f y) = s * m := by
      rw [hm]; unfold mean
      rw [show (fun y => exp (ψ 0 y) * (s * f y)) = fun y => s * (exp (ψ 0 y) * f y) from funext fun y => by ring, integral_const_mul]; ring
    have i1 : IntegrableOn (fun y => exp (ψ 0 y) * (s * f y)) S := (g.first.const_mul s).congr (Filter.Eventually.of_forall fun y => by simp only; ring)
    have a := log_le_log g.pos₁ (mass_le (f := fun y => s * f y) (α := -(|s| * K)) (β := |s| * K) (hi := C * s ^ 2) g.set mψ (mf.const_mul s) g.pos₀ g.int₀ (fun y hy => (le_abs_self _).trans (hr s hs y hy)) fun y hy => by
      rw [mem_Icc, ← abs_le, abs_mul]; exact mul_le_mul_of_nonneg_left (hb y hy) (abs_nonneg s))
    have b := log_le_log (mul_pos g.pos₀ (exp_pos _)) (le_mass (f := fun y => s * f y) (lo := -(C * s ^ 2)) g.set mψ (mf.const_mul s) g.pos₀ g.int₀ g.int₁ i1 fun y hy => (abs_le.mp (hr s hs y hy)).1)
    rw [log_mul g.pos₀.ne' (exp_pos _).ne', log_exp, ms] at a b
    have e : (|s| * K - -(|s| * K)) ^ 2 / 8 = K ^ 2 / 2 * s ^ 2 := by rw [← sq_abs s]; ring
    rw [e] at a
    have : 0 ≤ K ^ 2 / 2 * s ^ 2 := by positivity
    rw [abs_le]; constructor <;> linarith
  rw [hasDerivAt_iff_isLittleO_nhds_zero]
  refine Asymptotics.IsBigO.trans_isLittleO (g := fun s : ℝ => s ^ 2) (Asymptotics.IsBigO.of_bound (K ^ 2 / 2 + C / 2) ?_) (Asymptotics.isLittleO_pow_id one_lt_two)
  filter_upwards [Icc_mem_nhds (show (-1 : ℝ) < 0 by norm_num) one_pos] with s hs
  have := near s hs
  rw [zero_add, Real.norm_eq_abs, Real.norm_of_nonneg (sq_nonneg s), smul_eq_mul]; exact this

/-- **The slope of a row** is the mean of `f` on its own part less that in its window. -/
theorem row_slope {E F : Set ℝ} {ψ : ℝ → ℝ → ℝ} {f : ℝ → ℝ} {C K : ℝ} (hK : 0 ≤ K) (mψ : Measurable (ψ 0)) (mf : Measurable f) (hE : ∀ s ∈ Icc (-1 : ℝ) 1, Good E (ψ 0) (ψ s) f) (hF : ∀ s ∈ Icc (-1 : ℝ) 1, Good F (ψ 0) (ψ s) f)
    (hEF : E ⊆ F) (hr : ∀ s ∈ Icc (-1 : ℝ) 1, ∀ y ∈ F, |2 * (ψ s y - ψ 0 y - s * f y)| ≤ C * s ^ 2) (hb : ∀ y ∈ F, |f y| ≤ K) : HasDerivAt (fun s => rowRange E F (ψ s)) (slopeRange E F (ψ 0) f) 0 :=
  (mass_slope hK mψ mf hE (fun s hs y hy => hr s hs y (hEF hy)) fun y hy => hb y (hEF hy)).sub (mass_slope hK mψ mf hF hr hb)

/-- Along a step `(d₁, d₂)` the slope is that in each coordinate times how far the step goes in it. -/
lemma mean_step {g₁ g₂ : ℝ → ℝ} (d₁ d₂ : ℝ) (h1 : IntegrableOn (fun y => p y * g₁ y) S) (h2 : IntegrableOn (fun y => p y * g₂ y) S) : mean S p (fun y => d₁ * g₁ y + d₂ * g₂ y) = d₁ * mean S p g₁ + d₂ * mean S p g₂ := by
  unfold mean
  rw [show (fun y => p y * (d₁ * g₁ y + d₂ * g₂ y)) = fun y => d₁ * (p y * g₁ y) + d₂ * (p y * g₂ y) from funext fun y => by ring, integral_add (h1.const_mul _) (h2.const_mul _), integral_const_mul, integral_const_mul]
  ring

/-- **The ceiling of a box, (1), for all the rows together.** `at₀ i` is what row `i` adds at the centre, `at₁ i` at another member of the box, `s₁ i` and `s₂ i` its slopes at the centre, `Q i` the ceiling of its second derivative along
any step. The rows not in `K` are replaced by 0, as the page does for ranges. -/
theorem box_ceiling {ι : Type*} (I K : Finset ι) (hK : K ⊆ I) {n at₀ at₁ s₁ s₂ Q : ι → ℝ} {d₁ d₂ R₁ R₂ : ℝ} (hn : ∀ i ∈ I, 0 ≤ n i) (h1 : |d₁| ≤ R₁) (h2 : |d₂| ≤ R₂)
    (hin : ∀ i ∈ K, at₁ i ≤ at₀ i + (d₁ * s₁ i + d₂ * s₂ i) + Q i / 2) (hout : ∀ i ∈ I, i ∉ K → at₁ i ≤ 0) :
    ∑ i ∈ I, n i * at₁ i ≤ ∑ i ∈ K, n i * at₀ i + (|∑ i ∈ K, n i * s₁ i| * R₁ + |∑ i ∈ K, n i * s₂ i| * R₂) + (∑ i ∈ K, n i * Q i) / 2 := by
  classical
  have a : ∑ i ∈ I, n i * at₁ i ≤ ∑ i ∈ K, n i * at₁ i := by
    rw [← Finset.sum_sdiff hK]
    have : ∑ i ∈ I \ K, n i * at₁ i ≤ 0 := Finset.sum_nonpos fun i hi => by
      have hi := Finset.mem_sdiff.mp hi
      exact mul_nonpos_of_nonneg_of_nonpos (hn i hi.1) (hout i hi.1 hi.2)
    linarith
  have b : ∑ i ∈ K, n i * at₁ i ≤ ∑ i ∈ K, (n i * at₀ i + d₁ * (n i * s₁ i) + d₂ * (n i * s₂ i) + n i * Q i / 2) :=
    Finset.sum_le_sum fun i hi => by nlinarith [mul_le_mul_of_nonneg_left (hin i hi) (hn i (hK hi))]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.sum_div] at b
  have c : ∀ d R x : ℝ, |d| ≤ R → d * x ≤ |x| * R := fun d R x h => by
    calc d * x ≤ |d * x| := le_abs_self _
      _ = |x| * |d| := by rw [abs_mul]; ring
      _ ≤ _ := by gcongr
  linarith [c d₁ R₁ (∑ i ∈ K, n i * s₁ i) h1, c d₂ R₂ (∑ i ∈ K, n i * s₂ i) h2]

end Surpyval.TruncatedBox

#print axioms Surpyval.TruncatedBox.taylor_rest
#print axioms Surpyval.TruncatedBox.range_ceiling
#print axioms Surpyval.TruncatedBox.known_ceiling
#print axioms Surpyval.TruncatedBox.row_slope
#print axioms Surpyval.TruncatedBox.box_ceiling
