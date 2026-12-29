import SurpyvalProofs.DirectLooksPasses
import SurpyvalProofs.DirectLooksExpressions
import SurpyvalProofs.ProductShape

/-!
# The Weibull shape as a sum, from any place

Theorem 5 of `docs/proofs/weibull_direct_looks.rst`. From any `b0 > 0` with `K'(b0) > 0`, which is any number above 0 for a complete sample, the log of `b* / b0` is a sum of finite expressions
(`shape_from_anywhere`, `shape_from_anywhere_complete`), with a number `a` that has to be large enough.

`logLook` is `h(s) = log (b K'(b))` at `b = b0 e^s`, and `logPlace` its inverse, on the places where `K' > 0`.
-/

open Set Filter Topology Finset

namespace Surpyval.DirectLooksAnywhere

open DirectLooksPasses DirectLooksExpressions

variable {ι : Type*}

/-- `h(s) = log (b K'(b))` at `b = b0 e^s`. -/
noncomputable def logLook (S : Finset ι) (n u : ι → ℝ) (b0 s : ℝ) : ℝ := Real.log (b0 * Real.exp s * meanU S n u (b0 * Real.exp s))

/-- The places with `K' > 0`: all of them for a complete sample. -/
def upPlaces (S : Finset ι) (n u : ι → ℝ) (b0 : ℝ) : Set ℝ := {s | 0 < meanU S n u (b0 * Real.exp s)}

/-- The inverse of `h`. -/
noncomputable def logPlace (S : Finset ι) (n u : ι → ℝ) (b0 : ℝ) : ℝ → ℝ := Function.invFunOn (logLook S n u b0) (upPlaces S n u b0)

/-- `w(t) = -log (1 - g t) / a`, `g = 1 - e^(-a)`. -/
noncomputable def bend (a t : ℝ) : ℝ := -(1 / a) * Real.log (1 - (1 - Real.exp (-a)) * t)

lemma bend_ends {a : ℝ} (ha : 0 < a) : bend a 0 = 0 ∧ bend a 1 = 1 := by
  constructor
  · simp [bend]
  · simp [bend]; field_simp

/-! ## The sums with a complex shape -/

noncomputable def cSum (S : Finset ι) (n u : ι → ℝ) (p : ℕ) (z : ℂ) : ℂ := ∑ i ∈ S, (n i : ℂ) * ((u i : ℂ) ^ p * Complex.exp (z * u i))

lemma cSum_real (S : Finset ι) (n u : ι → ℝ) (p : ℕ) (b : ℝ) : cSum S n u p b = powSum S n u p b := by
  unfold cSum powSum; push_cast; rfl

lemma cSum_deriv (S : Finset ι) (n u : ι → ℝ) (p : ℕ) (z : ℂ) : HasDerivAt (cSum S n u p) (cSum S n u (p + 1) z) z := by
  refine HasDerivAt.fun_sum fun i _ => ?_
  have h : HasDerivAt (fun z : ℂ => Complex.exp (z * u i)) (Complex.exp (z * u i) * u i) z := by
    simpa using ((hasDerivAt_id z).mul_const (u i : ℂ)).cexp
  refine ((h.const_mul ((u i : ℂ) ^ p)).const_mul (n i : ℂ)).congr_deriv ?_
  rw [pow_succ]; ring

/-- `b K'(b)` for a complex place. -/
noncomputable def cLook (S : Finset ι) (n u : ι → ℝ) (b0 : ℝ) (s : ℂ) : ℂ :=
  b0 * Complex.exp s * (cSum S n u 1 (b0 * Complex.exp s) / cSum S n u 0 (b0 * Complex.exp s))

/-- The slope of `h`: `1 + b K'' / K'`. -/
noncomputable def cSlope (S : Finset ι) (n u : ι → ℝ) (b : ℂ) : ℂ :=
  1 + b * ((cSum S n u 2 b * (cSum S n u 0 b)⁻¹ + -1 * ((cSum S n u 1 b * (cSum S n u 0 b)⁻¹) * (cSum S n u 1 b * (cSum S n u 0 b)⁻¹))) *
    (cSum S n u 1 b * (cSum S n u 0 b)⁻¹)⁻¹)

/-- The places near the real ones where nothing is divided by 0. -/
def openPlaces (S : Finset ι) (n u : ι → ℝ) (b0 : ℝ) : Set ℂ :=
  {s | cSum S n u 0 (b0 * Complex.exp s) ≠ 0 ∧ cLook S n u b0 s ∈ Complex.slitPlane ∧ cSlope S n u (b0 * Complex.exp s) ≠ 0}

section Complex

variable {S : Finset ι} {n u : ι → ℝ} {b0 : ℝ}

lemma shape_deriv (b0 : ℝ) (s : ℂ) : HasDerivAt (fun s : ℂ => (b0 : ℂ) * Complex.exp s) (b0 * Complex.exp s) s := (Complex.hasDerivAt_exp s).const_mul _

lemma sum_deriv (S : Finset ι) (n u : ι → ℝ) (b0 : ℝ) (p : ℕ) (s : ℂ) :
    HasDerivAt (fun s : ℂ => cSum S n u p (b0 * Complex.exp s)) (cSum S n u (p + 1) (b0 * Complex.exp s) * (b0 * Complex.exp s)) s :=
  HasDerivAt.comp (h₂ := cSum S n u p) s (cSum_deriv S n u p (b0 * Complex.exp s)) (shape_deriv b0 s)

lemma look_ne {s : ℂ} (h : cLook S n u b0 s ∈ Complex.slitPlane) : (b0 : ℂ) ≠ 0 ∧ cSum S n u 1 (b0 * Complex.exp s) ≠ 0 := by
  have := Complex.slitPlane_ne_zero h
  unfold cLook at this
  constructor
  · intro h0; simp [h0] at this
  · intro h0; simp [h0] at this

lemma cLook_deriv {s : ℂ} (h : s ∈ openPlaces S n u b0) :
    HasDerivAt (fun s => Complex.log (cLook S n u b0 s)) (cSlope S n u (b0 * Complex.exp s)) s := by
  obtain ⟨h0, h1, -⟩ := h
  obtain ⟨hb, hm⟩ := look_ne h1
  have d := shape_deriv b0 s
  have d1 := sum_deriv S n u b0 1 s
  have d0 := sum_deriv S n u b0 0 s
  have := (d.mul (d1.div d0 h0)).clog h1
  refine this.congr_deriv ?_
  have he := Complex.exp_ne_zero s
  unfold cSlope
  simp only [zero_add, Nat.reduceAdd, Pi.mul_apply, Pi.div_apply]
  field_simp
  ring

lemma cSum_cont (p : ℕ) : Continuous (cSum S n u p) := continuous_iff_continuousAt.mpr fun z => (cSum_deriv S n u p z).continuousAt

lemma shape_cont : Continuous fun s : ℂ => (b0 : ℂ) * Complex.exp s := by fun_prop

lemma slope_cont {s : ℂ} (h0 : cSum S n u 0 (b0 * Complex.exp s) ≠ 0) (h1 : cSum S n u 1 (b0 * Complex.exp s) ≠ 0) :
    ContinuousAt (fun s : ℂ => cSlope S n u (b0 * Complex.exp s)) s := by
  have c : ∀ p, ContinuousAt (fun s : ℂ => cSum S n u p (b0 * Complex.exp s)) s := fun p => ((cSum_cont p).comp shape_cont).continuousAt
  have b := (shape_cont (b0 := b0)).continuousAt (x := s)
  have m := (c 1).mul ((c 0).inv₀ h0)
  exact continuousAt_const.add (b.mul ((((c 2).mul ((c 0).inv₀ h0)).add (continuousAt_const.mul (m.mul m))).mul (m.inv₀ (mul_ne_zero h1 (inv_ne_zero h0)))))

lemma openPlaces_open : IsOpen (openPlaces S n u b0) := by
  rw [isOpen_iff_mem_nhds]
  rintro s ⟨h0, h1, h2⟩
  have c : ∀ p, ContinuousAt (fun s : ℂ => cSum S n u p (b0 * Complex.exp s)) s := fun p => ((cSum_cont p).comp shape_cont).continuousAt
  have cl : ContinuousAt (cLook S n u b0) s := (shape_cont (b0 := b0)).continuousAt.mul ((c 1).div (c 0) h0)
  filter_upwards [(c 0).eventually_ne h0, cl.eventually_mem (Complex.isOpen_slitPlane.mem_nhds h1), (slope_cont h0 (look_ne h1).2).eventually_ne h2] with z a1 a2 a3
  exact ⟨a1, a2, a3⟩

end Complex

/-! ## The real places -/

section Real

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hS : S.Nonempty) {b0 : ℝ} (hb0 : 0 < b0)

lemma powSum_zero (b : ℝ) : powSum S n u 0 b = expSum S n u b := by simp [powSum, expSum]
lemma powSum_one (b : ℝ) : powSum S n u 1 b = expSum1 S n u b := by simp [powSum, expSum1]

include hn hS

lemma sum0_pos (b : ℝ) : 0 < powSum S n u 0 b := by
  rw [powSum_zero]; exact Finset.sum_pos (fun i hi => mul_pos (hn i hi) (Real.exp_pos _)) hS

/-- The variance is not below 0. -/
lemma var_nonneg (b : ℝ) : 0 ≤ powSum S n u 2 b / powSum S n u 0 b - (powSum S n u 1 b / powSum S n u 0 b) ^ 2 := by
  have h0 := sum0_pos (u := u) hn hS b
  obtain ⟨c, hc⟩ : ∃ c, c = powSum S n u 1 b / powSum S n u 0 b := ⟨_, rfl⟩
  have h1 : powSum S n u 1 b = c * powSum S n u 0 b := by rw [hc]; field_simp
  have k : 0 ≤ powSum S n u 2 b - 2 * c * powSum S n u 1 b + c ^ 2 * powSum S n u 0 b := by
    have : powSum S n u 2 b - 2 * c * powSum S n u 1 b + c ^ 2 * powSum S n u 0 b = ∑ i ∈ S, n i * ((u i - c) ^ 2 * Real.exp (b * u i)) := by
      unfold powSum; rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]
    exact Finset.sum_nonneg fun i hi => mul_nonneg (hn i hi).le (by positivity)
  rw [← hc, sub_nonneg, le_div_iff₀ h0]
  rw [h1] at k; linarith

include hb0

/-- At a real place with `K' > 0` the complex function is the real one. -/
lemma look_real {s : ℝ} (hs : s ∈ upPlaces S n u b0) :
    (s : ℂ) ∈ openPlaces S n u b0 ∧ Complex.log (cLook S n u b0 s) = (logLook S n u b0 s : ℂ) := by
  have hs' : 0 < meanU S n u (b0 * Real.exp s) := hs
  obtain ⟨b, hb⟩ : ∃ b, b = b0 * Real.exp s := ⟨_, rfl⟩
  have hbp : 0 < b := by rw [hb]; positivity
  have e : (b0 : ℂ) * Complex.exp s = (b : ℂ) := by rw [hb]; push_cast; rfl
  have h0 := sum0_pos (u := u) hn hS b
  have hm : meanU S n u b = powSum S n u 1 b / powSum S n u 0 b := by rw [powSum_zero, powSum_one]; rfl
  have l : cLook S n u b0 s = ((b * meanU S n u b : ℝ) : ℂ) := by
    unfold cLook; rw [e, cSum_real, cSum_real, hm]; push_cast; ring
  rw [← hb] at hs'
  have pos : 0 < b * meanU S n u b := mul_pos hbp hs'
  refine ⟨⟨?_, ?_, ?_⟩, ?_⟩
  · rw [e, cSum_real]; exact_mod_cast h0.ne'
  · rw [l]; exact Complex.ofReal_mem_slitPlane.mpr pos
  · rw [e]; unfold cSlope
    rw [cSum_real, cSum_real, cSum_real]
    have v := var_nonneg (u := u) hn hS b
    rw [hm] at hs'
    have : 0 < 1 + b * ((powSum S n u 2 b * (powSum S n u 0 b)⁻¹ + -1 * ((powSum S n u 1 b * (powSum S n u 0 b)⁻¹) * (powSum S n u 1 b * (powSum S n u 0 b)⁻¹))) *
        (powSum S n u 1 b * (powSum S n u 0 b)⁻¹)⁻¹) := by
      rw [div_eq_mul_inv, div_eq_mul_inv] at v
      rw [div_eq_mul_inv] at hs'
      have : 0 ≤ b * ((powSum S n u 2 b * (powSum S n u 0 b)⁻¹ + -1 * ((powSum S n u 1 b * (powSum S n u 0 b)⁻¹) * (powSum S n u 1 b * (powSum S n u 0 b)⁻¹))) *
        (powSum S n u 1 b * (powSum S n u 0 b)⁻¹)⁻¹) := mul_nonneg hbp.le (mul_nonneg (by linarith) (inv_pos.mpr hs').le)
      linarith
    exact_mod_cast this.ne'
  · rw [l, ← Complex.ofReal_log pos.le, logLook, ← hb]

/-- `h` rises. -/
lemma logLook_mono : StrictMonoOn (logLook S n u b0) (upPlaces S n u b0) := by
  intro s hs t ht hst
  have h : b0 * Real.exp s < b0 * Real.exp t := mul_lt_mul_of_pos_left (Real.exp_lt_exp.mpr hst) hb0
  have hs' : 0 < meanU S n u (b0 * Real.exp s) := hs
  have hp : 0 < b0 * Real.exp s := by positivity
  exact Real.log_lt_log (mul_pos hp hs') (mul_lt_mul h (meanU_mono hn hS h.le) hs' (hp.trans h).le)

end Real

end Surpyval.DirectLooksAnywhere
