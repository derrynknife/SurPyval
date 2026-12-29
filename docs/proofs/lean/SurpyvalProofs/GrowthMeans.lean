import Mathlib

/-!
# Growth models: the log of an integral of `h(t) e^(s z(t))` in the shape `s`

Lemma 1 of `docs/proofs/growth.rst`, for any measure `μ` on any space in the place of `h(t) dt` over a set of times. `lg z μ s` is `log ∫ e^(s z) dμ`, `mn z μ s` the mean of `z` with those weights (`E_s z` of the page) and `vr z μ s` the variance (`V_s z`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthMeans

variable {Ω : Type*} [MeasurableSpace Ω] {z : Ω → ℝ} {μ : Measure Ω} {s : ℝ}

/-- The integral of the rate, and its log. -/
noncomputable def it (z : Ω → ℝ) (μ : Measure Ω) (s : ℝ) : ℝ := ∫ t, exp (s * z t) ∂μ
noncomputable def lg (z : Ω → ℝ) (μ : Measure Ω) (s : ℝ) : ℝ := log (it z μ s)

/-- The mean of `z` with the weights `e^(s z)`, and the variance. -/
noncomputable def mn (z : Ω → ℝ) (μ : Measure Ω) (s : ℝ) : ℝ := (∫ t, z t * exp (s * z t) ∂μ) / it z μ s
noncomputable def vr (z : Ω → ℝ) (μ : Measure Ω) (s : ℝ) : ℝ := (∫ t, (z t - mn z μ s) ^ 2 * exp (s * z t) ∂μ) / it z μ s

/-- The shapes about which the integral is finite. -/
def Fin (z : Ω → ℝ) (μ : Measure Ω) : Set ℝ := interior (integrableExpSet z μ)

lemma lg_eq : lg z μ = cgf z μ := rfl

lemma it_pos (hμ : μ ≠ 0) (hs : s ∈ Fin z μ) : 0 < it z μ s := mgf_pos' hμ (interior_subset (s := integrableExpSet z μ) hs)

lemma fin_open : IsOpen (Fin z μ) := isOpen_interior

lemma fin_convex : Convex ℝ (Fin z μ) := (convex_integrableExpSet (X := z) (μ := μ)).interior

/-- **Lemma 1** of growth.rst, the slopes: that of `log ∫` is the mean, and that of the mean the variance. -/
theorem growth_log_slopes (hs : s ∈ Fin z μ) : HasDerivAt (lg z μ) (mn z μ s) s ∧ HasDerivAt (mn z μ) (vr z μ s) s := by
  have e1 : ∀ v ∈ Fin z μ, deriv (cgf z μ) v = mn z μ v := fun v hv => deriv_cgf hv
  have a := analyticAt_cgf hs
  constructor
  · rw [← e1 s hs]; exact a.differentiableAt.hasDerivAt
  · have b := a.deriv.differentiableAt.hasDerivAt
    have c : deriv (deriv (cgf z μ)) s = vr z μ s := by
      have := iteratedDeriv_two_cgf_eq_integral hs
      rw [iteratedDeriv_succ, iteratedDeriv_one] at this
      rw [this, e1 s hs]; rfl
    rw [c] at b
    refine b.congr_of_eventuallyEq ?_
    filter_upwards [fin_open.mem_nhds hs] with v hv
    exact (e1 v hv).symm

lemma vr_nonneg : 0 ≤ vr z μ s :=
  div_nonneg (integral_nonneg fun t => mul_nonneg (sq_nonneg _) (exp_pos _).le) (integral_nonneg fun t => (exp_pos _).le)

/-- It is above 0 if `z` is not constant. -/
lemma vr_pos (hμ : μ ≠ 0) (hs : s ∈ Fin z μ) (hz : ∀ c, ¬ ∀ᵐ t ∂μ, z t = c) : 0 < vr z μ s := by
  refine lt_of_le_of_ne vr_nonneg fun e => hz (mn z μ s) ?_
  have p := it_pos hμ hs
  have h0 : ∫ t, (z t - mn z μ s) ^ 2 * exp (s * z t) ∂μ = 0 := by
    rcases div_eq_zero_iff.1 e.symm with h | h
    · exact h
    · exact absurd h p.ne'
  have i : Integrable (fun t => (z t - mn z μ s) ^ 2 * exp (s * z t)) μ := by
    have j := fun n => integrable_pow_mul_exp_of_mem_interior_integrableExpSet hs n
    have k := (((j 2).sub ((j 1).const_mul (2 * mn z μ s))).add ((j 0).const_mul (mn z μ s ^ 2)))
    refine k.congr (Eventually.of_forall fun t => ?_)
    simp only [Pi.add_apply, Pi.sub_apply]; ring
  have k := (integral_eq_zero_iff_of_nonneg (fun t => mul_nonneg (sq_nonneg _) (exp_pos _).le) i).1 h0
  filter_upwards [k] with t ht
  have := (mul_eq_zero.1 ht).resolve_right (exp_pos _).ne'
  linarith [pow_eq_zero_iff two_ne_zero |>.1 this]

/-- **Lemma 1** of growth.rst: `log ∫` is convex in the shape, and strictly if `z` is not constant. -/
theorem growth_log_convex : ConvexOn ℝ (Fin z μ) (lg z μ) ∧ (μ ≠ 0 → (∀ c, ¬ ∀ᵐ t ∂μ, z t = c) → StrictConvexOn ℝ (Fin z μ) (lg z μ)) := by
  have int : interior (Fin z μ) = Fin z μ := fin_open.interior_eq
  constructor
  · refine convexOn_of_hasDerivWithinAt2_nonneg fin_convex (f' := mn z μ) (f'' := vr z μ) (fun s hs => (growth_log_slopes hs).1.continuousAt.continuousWithinAt) ?_ ?_ fun s _ => vr_nonneg
    · rw [int]; exact fun s hs => (growth_log_slopes hs).1.hasDerivWithinAt
    · rw [int]; exact fun s hs => (growth_log_slopes hs).2.hasDerivWithinAt
  · intro hμ hz
    have mono : StrictMonoOn (mn z μ) (Fin z μ) := strictMonoOn_of_deriv_pos fin_convex (fun s hs => (growth_log_slopes hs).2.continuousAt.continuousWithinAt) fun s hs => by
      rw [int] at hs; rw [(growth_log_slopes hs).2.deriv]; exact vr_pos hμ hs hz
    refine StrictMonoOn.strictConvexOn_of_deriv fin_convex (fun s hs => (growth_log_slopes hs).1.continuousAt.continuousWithinAt) ?_
    rw [int]
    intro a ha b hb hab
    rw [(growth_log_slopes ha).1.deriv, (growth_log_slopes hb).1.deriv]; exact mono ha hb hab

lemma mn_mono : MonotoneOn (mn z μ) (Fin z μ) :=
  monotoneOn_of_deriv_nonneg fin_convex (fun s hs => (growth_log_slopes hs).2.continuousAt.continuousWithinAt) (fun s hs => (growth_log_slopes (interior_subset hs)).2.differentiableAt.differentiableWithinAt)
    fun s hs => by rw [(growth_log_slopes (interior_subset hs)).2.deriv]; exact vr_nonneg

lemma mn_strictMono (hμ : μ ≠ 0) (hz : ∀ c, ¬ ∀ᵐ t ∂μ, z t = c) : StrictMonoOn (mn z μ) (Fin z μ) :=
  strictMonoOn_of_deriv_pos fin_convex (fun s hs => (growth_log_slopes hs).2.continuousAt.continuousWithinAt) fun s hs => by
    rw [(growth_log_slopes (interior_subset hs)).2.deriv]; exact vr_pos hμ (interior_subset hs) hz

/-- The mean is at most any bound of `z`. -/
lemma mn_le (hμ : μ ≠ 0) (hs : s ∈ Fin z μ) {c : ℝ} (hc : ∀ᵐ t ∂μ, z t ≤ c) : mn z μ s ≤ c := by
  have p := it_pos hμ hs
  rw [mn, div_le_iff₀ p, it, ← integral_const_mul]
  have j := fun n => integrable_pow_mul_exp_of_mem_interior_integrableExpSet hs n
  refine integral_mono_ae (by simpa using j 1) (by simpa using (j 0).const_mul c) ?_
  filter_upwards [hc] with t ht
  exact mul_le_mul_of_nonneg_right ht (exp_pos _).le

/-- And below it, if `z` is not that bound throughout. -/
lemma mn_lt (hμ : μ ≠ 0) (hs : s ∈ Fin z μ) {c : ℝ} (hc : ∀ᵐ t ∂μ, z t ≤ c) (hz : ¬ ∀ᵐ t ∂μ, z t = c) : mn z μ s < c := by
  refine lt_of_le_of_ne (mn_le hμ hs hc) fun e => hz ?_
  have p := it_pos hμ hs
  have j := fun n => integrable_pow_mul_exp_of_mem_interior_integrableExpSet hs n
  have j1 : Integrable (fun t => z t * exp (s * z t)) μ := by simpa using j 1
  have j0 : Integrable (fun t => c * exp (s * z t)) μ := by simpa using (j 0).const_mul c
  have h0 : ∫ t, (c * exp (s * z t) - z t * exp (s * z t)) ∂μ = 0 := by
    rw [integral_sub j0 j1, integral_const_mul]
    rw [mn, div_eq_iff p.ne'] at e
    rw [e, it, sub_self]
  have k := (integral_eq_zero_iff_of_nonneg_ae (by filter_upwards [hc] with t ht; exact sub_nonneg.2 (mul_le_mul_of_nonneg_right ht (exp_pos (s * z t)).le)) (j0.sub j1)).1 h0
  filter_upwards [k] with t ht
  have ht : c * exp (s * z t) - z t * exp (s * z t) = 0 := ht
  have : (c - z t) * exp (s * z t) = 0 := by linarith
  linarith [(mul_eq_zero.1 this).resolve_right (exp_pos _).ne']

/-- **Lemma 1** of growth.rst, far out: as the shape grows the mean rises to the greatest value of `z`, its supremum `zs`. -/
theorem growth_mean_far (hμ : μ ≠ 0) {s0 : ℝ} (h0 : Ici s0 ⊆ Fin z μ) {zs : ℝ} (hle : ∀ᵐ t ∂μ, z t ≤ zs) (hsup : ∀ c < zs, μ {t | c < z t} ≠ 0) : Tendsto (mn z μ) atTop (𝓝 zs) := by
  have hz : AEMeasurable z μ := aemeasurable_of_mem_interior_integrableExpSet (h0 (mem_Ici.2 le_rfl))
  rw [tendsto_order]
  refine ⟨fun c hc => ?_, fun c hc => ?_⟩
  · -- if it never came above `c` the log would grow too slowly
    by_contra hcon
    rw [eventually_atTop] at hcon
    push Not at hcon
    have low : ∀ s ≥ s0, mn z μ s ≤ c := fun s hs => by
      obtain ⟨s', h1, h2⟩ := hcon s
      exact (mn_mono (h0 hs) (h0 (hs.trans h1)) h1).trans h2
    obtain ⟨c', hc1, hc2⟩ := exists_between hc
    have up : ∀ s ≥ s0, lg z μ s ≤ lg z μ s0 + c * (s - s0) := fun s hs => by
      have anti : AntitoneOn (fun s => lg z μ s - c * s) (Ici s0) :=
        antitoneOn_of_deriv_nonpos (convex_Ici s0) (fun s hs => ((growth_log_slopes (h0 hs)).1.sub ((hasDerivAt_id s).const_mul c)).continuousAt.continuousWithinAt)
          (fun s hs => ((growth_log_slopes (h0 (interior_subset hs))).1.sub ((hasDerivAt_id s).const_mul c)).differentiableAt.differentiableWithinAt) fun s hs => by
            have := ((growth_log_slopes (h0 (interior_subset hs))).1.sub ((hasDerivAt_id s).const_mul c)).deriv
            rw [show deriv (fun s => lg z μ s - c * s) s = mn z μ s - c * 1 from this]; linarith [low s (interior_subset hs)]
      have := anti (mem_Ici.2 le_rfl) hs hs
      simp only at this; linarith
    -- the part where `z > c'`
    set K := ∫ t in {t | c' < z t}, exp (s0 * z t) ∂μ with hK
    have mS : NullMeasurableSet {t | c' < z t} μ := nullMeasurableSet_lt aemeasurable_const hz
    have i0 : ∀ s ≥ s0, Integrable (fun t => exp (s * z t)) μ := fun s hs => interior_subset (s := integrableExpSet z μ) (h0 hs)
    have K0 : 0 < K := by
      rw [hK, setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => (exp_pos _).le) (i0 s0 le_rfl).integrableOn]
      have : Function.support (fun t => exp (s0 * z t)) = univ := eq_univ_of_forall fun t => (exp_pos _).ne'
      rw [this, univ_inter]; exact pos_iff_ne_zero.2 (hsup c' hc2)
    have down : ∀ s ≥ s0, log K + c' * (s - s0) ≤ lg z μ s := fun s hs => by
      have a : exp (c' * (s - s0)) * K ≤ it z μ s := by
        rw [hK, ← integral_const_mul]
        refine (setIntegral_mono_on₀ ((i0 s0 le_rfl).integrableOn.const_mul _) (i0 s hs).integrableOn mS fun t ht => ?_).trans (setIntegral_le_integral (i0 s hs) (Eventually.of_forall fun t => (exp_pos _).le))
        have ht : c' < z t := ht
        rw [← exp_add, exp_le_exp]; nlinarith [mul_nonneg (sub_nonneg.2 hs) (sub_pos.2 ht).le]
      have := log_le_log (by positivity) a
      rw [log_mul (exp_pos _).ne' K0.ne', log_exp] at this
      rw [lg]; linarith
    -- far enough out these two cannot be
    have p : 0 < c' - c := by linarith
    set s := s0 + max 0 ((lg z μ s0 - log K) / (c' - c) + 1) with hs
    have ge : s ≥ s0 := by rw [hs]; linarith [le_max_left 0 ((lg z μ s0 - log K) / (c' - c) + 1)]
    have a := up s ge
    have b := down s ge
    have d : (lg z μ s0 - log K) / (c' - c) + 1 ≤ s - s0 := by rw [hs]; linarith [le_max_right 0 ((lg z μ s0 - log K) / (c' - c) + 1)]
    have e : (c' - c) * ((lg z μ s0 - log K) / (c' - c) + 1) = lg z μ s0 - log K + (c' - c) := by field_simp
    have f := mul_le_mul_of_nonneg_left d p.le
    rw [e] at f; linarith
  · filter_upwards [eventually_ge_atTop s0] with s hs
    exact (mn_le hμ (h0 hs) hle).trans_lt hc

end Surpyval.GrowthMeans

#print axioms Surpyval.GrowthMeans.growth_log_slopes
#print axioms Surpyval.GrowthMeans.growth_log_convex
#print axioms Surpyval.GrowthMeans.growth_mean_far
