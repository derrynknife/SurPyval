import SurpyvalProofs.CountingPeaksSlopes
import SurpyvalProofs.SolvedGompertzCurve

/-!
# Failures and running units through windows: the likelihood and its slopes

The setting of Theorems 4 and 5 of `docs/proofs/counting_peaks.rst`, once for a Gompertz and a Weibull. `Watched ι` has the units: the weight `n`, the age `x` at which the unit failed or was last seen running (for a Weibull the log of it), the *size*
`E₀ i b` of the stretch in which it was watched, the integral of `e ^ (b t)`, and for a failure that is in the data only because it came by some age the size `E₁ i b` of its window; each with the mean and the variance of `t` in the stretch under
`e ^ (b t)`, which are the slope of the log of the size and the slope of that.

`psi` and `chi` are the page's functions, here for every number: `psi w = w m(-w)`, `chi w = w ^ 2 m'(-w)`, with `m` the mean of `s` between 0 and 1 under `e ^ (u s)`. `Watched.L b c` is the log-likelihood with `c = θ A(b)`. Where no failure is without
an end of its own it is a smooth function of `c` below 0 as well, which is the page's continuation.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksWatched

open SolvedGompertzCurve SolvedManyPeaksBend

/-! ## The functions of one number -/

/-- The mean `m(-w)`. -/
noncomputable def mm (w : ℝ) : ℝ := ageTilt 0 1 (-w)
/-- The variance `m'(-w)`. -/
noncomputable def ss (w : ℝ) : ℝ := ageSpread 0 1 (-w)
/-- `log (w / (1 - e ^ (-w)))`, also at 0 and below. -/
noncomputable def lam (w : ℝ) : ℝ := -log (ageSize 0 1 (-w))
/-- `ψ` of the page. -/
noncomputable def psi (w : ℝ) : ℝ := w * mm w
/-- `χ` of the page. -/
noncomputable def chi (w : ℝ) : ℝ := w ^ 2 * ss w

lemma hasDeriv_lam (w : ℝ) : HasDerivAt lam (mm w) w := by
  have p := ageSize_pos (one_pos (α := ℝ)) (-w)
  have := ((((hasDeriv_ageSize (one_pos (α := ℝ)) (-w)).comp w (hasDerivAt_neg w)).log p.ne').neg)
  refine this.congr_deriv ?_
  unfold mm; have := p.ne'; simp only [Function.comp]; field_simp

lemma hasDeriv_mm (w : ℝ) : HasDerivAt mm (-ss w) w := by
  have := (hasDeriv_ageTilt (one_pos (α := ℝ)) (-w)).comp w (hasDerivAt_neg w)
  exact this.congr_deriv (by unfold ss; ring)

lemma ss_cont : Continuous ss := continuous_iff_continuousAt.mpr fun w => ContinuousAt.comp (f := fun w : ℝ => -w) (ageSpread_continuous one_pos (-w)) continuous_neg.continuousAt

/-- The variance of the age over a stretch is above 0. -/
lemma ageSpread_pos {p q : ℝ} (hpq : p < q) (b : ℝ) : 0 < ageSpread p q b := by
  refine tiltVar_pos (age_there p q b) (ageSize_pos hpq b) fun c hc => ?_
  have z : (MeasureTheory.volume.restrict (Ioo p q)) {c}ᶜ = 0 := hc
  rw [MeasureTheory.Measure.restrict_apply (measurableSet_singleton c).compl] at z
  have e := (isOpen_compl_singleton.inter isOpen_Ioo).measure_eq_zero_iff MeasureTheory.volume |>.mp z
  have two : ∀ t ∈ Ioo p q, t = c := fun t ht => by
    by_contra hne
    have : t ∈ ({c}ᶜ ∩ Ioo p q : Set ℝ) := ⟨hne, ht⟩
    rw [e] at this; exact this
  have a := two ((2 * p + q) / 3) ⟨by linarith, by linarith⟩
  have b := two ((p + 2 * q) / 3) ⟨by linarith, by linarith⟩
  linarith

lemma ss_pos (w : ℝ) : 0 < ss w := ageSpread_pos one_pos _

lemma mm_mem (w : ℝ) : 0 < mm w ∧ mm w < 1 := by
  have m : ∀ u, 0 ≤ ageTilt 0 1 u ∧ ageTilt 0 1 u ≤ 1 := fun u => by
    have hin : ∀ᵐ x ∂MeasureTheory.volume.restrict (Ioo (0:ℝ) 1), x ∈ Ioo (0:ℝ) 1 := MeasureTheory.ae_restrict_mem measurableSet_Ioo
    refine tiltMean_mem aemeasurable_id (hin.mono fun x hx => hx.1.le) (hin.mono fun x hx => hx.2.le) (fun h0 => ?_) u
    rw [MeasureTheory.Measure.restrict_eq_zero, Real.volume_Ioo, ENNReal.ofReal_eq_zero] at h0
    linarith
  have up : StrictMono (ageTilt 0 1) := strictMono_of_deriv_pos fun u => by rw [(hasDeriv_ageTilt one_pos u).deriv]; exact ageSpread_pos one_pos u
  exact ⟨(m _).1.trans_lt (up (show -w - 1 < -w by linarith)), (up (show -w < -w + 1 by linarith)).trans_le (m _).2⟩

lemma mm_anti : StrictAnti mm := strictAnti_of_deriv_neg fun w => by rw [(hasDeriv_mm w).deriv]; linarith [ss_pos w]

lemma mm_zero : mm 0 = 1 / 2 := by
  have h := hasDeriv_ageTilt (one_pos (α := ℝ)) 0
  have e : ageTilt 0 1 0 = 1 / 2 := by
    unfold ageTilt tiltMean tiltInt
    simp only [zero_mul, exp_zero, mul_one, pow_one, pow_zero]
    rw [← MeasureTheory.integral_Ioc_eq_integral_Ioo, ← MeasureTheory.integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le zero_le_one, ← intervalIntegral.integral_of_le zero_le_one]
    norm_num [integral_id]
  unfold mm; rw [neg_zero, e]

lemma size_eq {w : ℝ} (hw : w ≠ 0) : ageSize 0 1 (-w) = (1 - exp (-w)) / w ∧ 0 < (1 - exp (-w)) / w := by
  have h := gompHaz_integral (-w) 1 (zero_le_one (α := ℝ))
  rw [← ageSize_is, one_mul] at h
  unfold gompHaz at h
  rw [ite_eq_right (neg_ne_zero.mpr hw), ite_eq_right (neg_ne_zero.mpr hw)] at h
  have e : ageSize 0 1 (-w) = (1 - exp (-w)) / w := by rw [← h]; simp; field_simp; ring
  exact ⟨e, e ▸ ageSize_pos one_pos _⟩

/-- The page's formula for the term of a failure with an end of its own. -/
lemma lam_eq {w : ℝ} (hw : w ≠ 0) : lam w = log (w / (1 - exp (-w))) := by
  unfold lam; rw [(size_eq hw).1, ← log_inv, inv_div]

lemma mm_eq {w : ℝ} (hw : w ≠ 0) : mm w = 1 / w - 1 / (exp w - 1) := by
  have near : ∀ᶠ x in 𝓝 w, lam x = -log ((1 - exp (-x)) / x) := Filter.mem_of_superset (isOpen_ne.mem_nhds hw) fun x hx => show lam x = _ by unfold lam; rw [(size_eq hx).1]
  obtain ⟨-, p⟩ := size_eq hw
  have d := (((((hasDerivAt_neg w).exp).const_sub 1).div (hasDerivAt_id w) hw).log p.ne').neg
  rw [(hasDeriv_lam w).unique (d.congr_of_eventuallyEq near)]
  have n : 1 - exp (-w) ≠ 0 := fun h => by rw [h, zero_div] at p; exact lt_irrefl _ p
  have q := (exp_pos (-w)).ne'
  have e : exp w = (exp (-w))⁻¹ := by rw [exp_neg, inv_inv]
  have n' : (exp (-w))⁻¹ - 1 ≠ 0 := fun h => n (by field_simp at h; linarith)
  rw [e]
  simp only [id, Pi.div_apply]
  field_simp
  ring

/-- `ψ(w) = 1 - w / (e ^ w - 1)`. -/
lemma psi_eq {w : ℝ} (hw : w ≠ 0) : psi w = 1 - w / (exp w - 1) := by
  unfold psi; rw [mm_eq hw]; field_simp

/-- `χ(w) = 1 - ((w / 2) / sinh (w / 2)) ^ 2`. -/
lemma chi_eq {w : ℝ} (hw : w ≠ 0) : chi w = 1 - (w / 2 / sinh (w / 2)) ^ 2 := by
  have n : exp w - 1 ≠ 0 := sub_ne_zero.mpr fun h => hw (by simpa using h)
  have near : ∀ᶠ x in 𝓝 w, mm x = 1 / x - 1 / (exp x - 1) := Filter.mem_of_superset (isOpen_ne.mem_nhds hw) fun x hx => mm_eq hx
  have d := ((hasDerivAt_const w (1:ℝ)).div (hasDerivAt_id w) hw).sub ((hasDerivAt_const w (1:ℝ)).div ((hasDerivAt_exp w).sub_const 1) n)
  have e := (hasDeriv_mm w).unique (d.congr_of_eventuallyEq near)
  have k : (2 * sinh (w / 2)) ^ 2 * exp w = (exp w - 1) ^ 2 := by
    rw [sinh_eq]
    have a : exp w = exp (w / 2) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
    have b : exp (-(w / 2)) * exp (w / 2) = 1 := by rw [← exp_add]; simp
    rw [a]
    linear_combination (exp (-(w / 2)) * exp (w / 2) + 1 - 2 * exp (w / 2) ^ 2) * b
  have hs : sinh (w / 2) ≠ 0 := fun h => n (by rw [h] at k; simpa using k.symm)
  have sq : (w / 2 / sinh (w / 2)) ^ 2 = w ^ 2 * exp w / (exp w - 1) ^ 2 := by rw [← k]; have := (exp_pos w).ne'; field_simp
  unfold chi
  rw [sq, show ss w = 1 / w ^ 2 - exp w / (exp w - 1) ^ 2 by have e' := congrArg Neg.neg e; rw [neg_neg] at e'; rw [e']; simp only [id]; field_simp; ring]
  field_simp

end Surpyval.CountingPeaksWatched
