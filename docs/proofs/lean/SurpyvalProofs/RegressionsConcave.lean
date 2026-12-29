import SurpyvalProofs.RegressionsClimb
import SurpyvalProofs.RegressionsBest

/-!
# Smooth, strictly concave functions: one highest point, and a climb to it

What Theorems 7 and 8 of `docs/proofs/regressions.rst` have in common. `compact_of_lines`: a concave function that falls without end along every line has closed and bounded sets of places as good as a level. `concave_climb`: a climb in any parameters, one-to-one and smooth both ways with those in which it is concave, gets to the
highest point.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsConcave

open Surpyval.RegressionsClimb Surpyval.RegressionsBest

variable {m : ℕ}

/-- If a concave function falls without end along every line from 0, the places as good as a level are a closed and bounded set. -/
theorem compact_of_lines {f : (Fin m → ℝ) → ℝ} (hf : ConcaveOn ℝ univ f) (hc : Continuous f) (h : ∀ d : Fin m → ℝ, d ≠ 0 → Tendsto (fun t : ℝ => f (t • d)) atTop atBot) (K : ℝ) : IsCompact {x | K ≤ f x} := by
  set L := min K (f 0) with hL
  -- once lower than `L`, always lower
  have stay : ∀ (d : Fin m → ℝ) (t s : ℝ), 0 < t → t ≤ s → f (t • d) < L → f (s • d) < L := by
    intro d t s ht hts hlow
    by_contra hcon
    have hs : 0 < s := ht.trans_le hts
    have h1 := hf.2 (mem_univ (0 : Fin m → ℝ)) (mem_univ (s • d)) (sub_nonneg.2 ((div_le_one hs).2 hts)) (div_pos ht hs).le (by ring)
    have e : (1 - t / s) • (0 : Fin m → ℝ) + (t / s) • s • d = t • d := by rw [smul_zero, zero_add, smul_smul, div_mul_cancel₀ _ hs.ne']
    rw [e] at h1
    simp only [smul_eq_mul] at h1
    have a : L ≤ f 0 := min_le_right _ _
    have b := not_lt.1 hcon
    have c1 : 0 ≤ 1 - t / s := sub_nonneg.2 ((div_le_one hs).2 hts)
    have c2 : 0 ≤ t / s := (div_pos ht hs).le
    nlinarith [mul_le_mul_of_nonneg_left a c1, mul_le_mul_of_nonneg_left b c2]
  have hT : ∃ T : ℝ, 0 < T ∧ ∀ d ∈ Metric.sphere (0 : Fin m → ℝ) 1, ∀ s, T ≤ s → f (s • d) < L := by
    refine (isCompact_sphere (0 : Fin m → ℝ) 1).induction_on (p := fun K => ∃ T : ℝ, 0 < T ∧ ∀ d ∈ K, ∀ s, T ≤ s → f (s • d) < L) ?_ ?_ ?_ ?_
    · exact ⟨1, one_pos, fun d hd => absurd hd (notMem_empty d)⟩
    · rintro K K' hKK ⟨T, hT, hK⟩
      exact ⟨T, hT, fun d hd => hK d (hKK hd)⟩
    · rintro K K' ⟨T, hT, hK⟩ ⟨T', -, hK'⟩
      refine ⟨max T T', lt_max_of_lt_left hT, fun d hd s hs => ?_⟩
      rcases hd with hd | hd
      · exact hK d hd s ((le_max_left _ _).trans hs)
      · exact hK' d hd s ((le_max_right _ _).trans hs)
    · intro d hd
      have hd0 : d ≠ 0 := by rintro rfl; simp at hd
      obtain ⟨t, h1, h2⟩ := (((h d hd0).eventually (eventually_lt_atBot L)).and (eventually_gt_atTop 0)).exists
      have hcd : ContinuousAt (fun d : Fin m → ℝ => f (t • d)) d := by fun_prop
      exact ⟨{d | f (t • d) < L}, mem_nhdsWithin_of_mem_nhds (hcd.eventually_lt_const h1), t, h2, fun d' hd' s hs => stay d' t s h2 hs hd'⟩
  obtain ⟨T, hT, hfar⟩ := hT
  refine (isCompact_closedBall (0 : Fin m → ℝ) T).of_isClosed_subset (isClosed_le continuous_const hc) fun x hx => ?_
  rw [mem_closedBall_zero_iff]
  by_contra hcon
  have h0 : 0 < ‖x‖ := hT.trans (not_le.1 hcon)
  have h1 := hfar (‖x‖⁻¹ • x) (by rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ h0.ne']) ‖x‖ (not_le.1 hcon).le
  rw [smul_smul, mul_inv_cancel₀ h0.ne', one_smul] at h1
  exact absurd (show K ≤ f x from hx) (not_le.2 (h1.trans_le (min_le_left _ _)))

/-- `x` is a highest point of `f` on `U`. -/
def IsSummit (f : (Fin m → ℝ) → ℝ) (U : Set (Fin m → ℝ)) (x : Fin m → ℝ) : Prop := x ∈ U ∧ ∀ y ∈ U, f y ≤ f x

/-- With a level that is met and whose better places are a closed and bounded set there is a highest point. -/
lemma top_of_compact {f : (Fin m → ℝ) → ℝ} {U : Set (Fin m → ℝ)} (hc : ContinuousOn f U) {x0 : Fin m → ℝ} (h0 : x0 ∈ U) (hK : IsCompact {x | x ∈ U ∧ f x0 ≤ f x}) : ∃ x, IsSummit f U x := by
  obtain ⟨x, hx, hmax⟩ := hK.exists_isMaxOn ⟨x0, h0, le_rfl⟩ (hc.mono fun _ h => h.1)
  refine ⟨x, hx.1, fun y hy => ?_⟩
  rcases le_total (f x0) (f y) with h | h
  · exact hmax ⟨hy, h⟩
  · exact h.trans hx.2

lemma top_unique {f : (Fin m → ℝ) → ℝ} {U : Set (Fin m → ℝ)} (hf : StrictConcaveOn ℝ U f) {x y : Fin m → ℝ} (hx : IsSummit f U x) (hy : IsSummit f U y) : x = y :=
  hf.eq_of_isMaxOn (fun z hz => hx.2 z hz) (fun z hz => hy.2 z hz) hx.1 hy.1

/-- Where a strictly concave function has the slope 0 it is highest. -/
lemma top_of_flat {f : (Fin m → ℝ) → ℝ} {U : Set (Fin m → ℝ)} (hf : StrictConcaveOn ℝ U f) {x : Fin m → ℝ} (hx : x ∈ U) (h0 : HasFDerivAt f (0 : (Fin m → ℝ) →L[ℝ] ℝ) x) : IsSummit f U x := by
  refine ⟨hx, fun y hy => ?_⟩
  rcases eq_or_ne y x with rfl | hne
  · exact le_rfl
  · have h1 : HasDerivAt (fun t : ℝ => x + t • (y - x)) (y - x) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
    have h2 : HasFDerivAt f (0 : (Fin m → ℝ) →L[ℝ] ℝ) (x + (0 : ℝ) • (y - x)) := by simpa using h0
    have h3 : HasDerivAt (fun t : ℝ => f (x + t • (y - x))) 0 0 := by
      have h4 := h2.comp_hasDerivAt (0 : ℝ) h1
      exact h4
    have := below_flat hf hx hy hne h3
    linarith

/-- **A ceiling**, as Theorem 5 of regressions.rst: if the slopes `g j` at some places mix to 0, the mix of the tangents is a ceiling. -/
theorem concave_ceiling {f : (Fin m → ℝ) → ℝ} {U : Set (Fin m → ℝ)} (hf : ConcaveOn ℝ U f) {J : Type*} [Fintype J] {xs g : J → Fin m → ℝ} {c : J → ℝ} (h0 : ∀ j, xs j ∈ U) (hg : ∀ j, HasFDerivAt f (dotMap (g j)) (xs j)) (hc : ∀ j, 0 ≤ c j) (h1 : ∑ j, c j = 1)
    (hz : ∑ j, c j • g j = 0) {x : Fin m → ℝ} (hx : x ∈ U) : f x ≤ ∑ j, c j * (f (xs j) - g j ⬝ᵥ xs j) := by
  have tan : ∀ j, f x ≤ f (xs j) + g j ⬝ᵥ (x - xs j) := fun j => by
    have d1 : HasDerivAt (fun t : ℝ => xs j + t • (x - xs j)) (x - xs j) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (x - xs j)).const_add (xs j)
    have d2 : HasFDerivAt f (dotMap (g j)) (xs j + (0 : ℝ) • (x - xs j)) := by simpa using hg j
    have hd : HasDerivAt (fun t : ℝ => f (xs j + t • (x - xs j))) (g j ⬝ᵥ (x - xs j)) 0 := by
      have h4 := d2.comp_hasDerivAt (0 : ℝ) d1
      exact h4
    have h3 : Tendsto (fun t : ℝ => t⁻¹ * (f (xs j + t • (x - xs j)) - f (xs j))) (𝓝[>] 0) (𝓝 (g j ⬝ᵥ (x - xs j))) := by simpa using hd.tendsto_slope_zero_right
    have h4 : ∀ᶠ t : ℝ in 𝓝[>] 0, f x - f (xs j) ≤ t⁻¹ * (f (xs j + t • (x - xs j)) - f (xs j)) := by
      filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with t ht
      have := hf.2 (h0 j) hx (show 0 ≤ 1 - t by linarith [ht.2]) ht.1.le (by ring)
      have e : (1 - t) • xs j + t • x = xs j + t • (x - xs j) := by module
      rw [e] at this; simp only [smul_eq_mul] at this
      rw [inv_mul_eq_div, le_div_iff₀ ht.1]; linarith
    have := ge_of_tendsto h3 h4; linarith
  calc f x = ∑ j, c j * f x := by rw [← Finset.sum_mul, h1, one_mul]
    _ ≤ ∑ j, c j * (f (xs j) + g j ⬝ᵥ (x - xs j)) := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (tan j) (hc j)
    _ = ∑ j, c j * (f (xs j) - g j ⬝ᵥ xs j) + (∑ j, c j • g j) ⬝ᵥ x := by
      rw [sum_dotProduct, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [dotProduct_sub, smul_dotProduct, smul_eq_mul]; ring
    _ = _ := by rw [hz, zero_dotProduct, add_zero]

/-- A change of parameters: `ψ` takes the parameters `V` of a model to the places `U`, `χ` goes back, and both are smooth. -/
structure Change (V U : Set (Fin m → ℝ)) where
  ψ : (Fin m → ℝ) → Fin m → ℝ
  χ : (Fin m → ℝ) → Fin m → ℝ
  openV : IsOpen V
  openU : IsOpen U
  into : ∀ η ∈ V, ψ η ∈ U ∧ χ (ψ η) = η
  back : ∀ θ ∈ U, χ θ ∈ V ∧ ψ (χ θ) = θ
  smooth : ContDiffOn ℝ 1 ψ V
  smooth' : ContDiffOn ℝ 1 χ U

/-- None at all. -/
def Change.same {U : Set (Fin m → ℝ)} (hU : IsOpen U) : Change U U := ⟨id, id, hU, hU, fun _ h => ⟨h, rfl⟩, fun _ h => ⟨h, rfl⟩, contDiffOn_id, contDiffOn_id⟩

variable {V U : Set (Fin m → ℝ)} (T : Change V U) {f M : (Fin m → ℝ) → ℝ} {c : ℝ}

/-- The highest points are the same. -/
lemma top_iff (hM : ∀ η ∈ V, M η = f (T.ψ η) - c) {η : Fin m → ℝ} (h : η ∈ V) : IsSummit M V η ↔ IsSummit f U (T.ψ η) := by
  constructor
  · rintro ⟨-, hb⟩
    refine ⟨(T.into η h).1, fun θ hθ => ?_⟩
    have := hb _ (T.back θ hθ).1
    rw [hM _ (T.back θ hθ).1, hM _ h, (T.back θ hθ).2] at this; linarith
  · rintro ⟨-, hb⟩
    refine ⟨h, fun η' h' => ?_⟩
    rw [hM _ h', hM _ h]; linarith [hb _ (T.into η' h').1]

lemma exists_top_iff (hM : ∀ η ∈ V, M η = f (T.ψ η) - c) : (∃ η, IsSummit M V η) ↔ ∃ θ, IsSummit f U θ := by
  constructor
  · rintro ⟨η, h⟩; exact ⟨_, (top_iff T hM h.1).1 h⟩
  · rintro ⟨θ, h⟩; exact ⟨T.χ θ, (top_iff T hM (T.back θ h.1).1).2 (by rwa [(T.back θ h.1).2])⟩

lemma one_top (hf : StrictConcaveOn ℝ U f) (hM : ∀ η ∈ V, M η = f (T.ψ η) - c) {η η' : Fin m → ℝ} (h : IsSummit M V η) (h' : IsSummit M V η') : η = η' := by
  have := top_unique hf ((top_iff T hM h.1).1 h) ((top_iff T hM h'.1).1 h')
  rw [← (T.into η h.1).2, this, (T.into η' h'.1).2]

/-- **A climb in the model's parameters gets to its highest point**, if in some others the log-likelihood is smooth and strictly concave and the places as good as the start are a closed and bounded set. -/
theorem concave_climb (hf : StrictConcaveOn ℝ U f) (hs : ContDiffOn ℝ 1 f U) (hM : ∀ η ∈ V, M η = f (T.ψ η) - c) {G : (Fin m → ℝ) → Fin m → ℝ} (hG : ∀ η ∈ V, HasFDerivAt M (dotMap (G η)) η) {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin m → ℝ} (h0 : x 0 ∈ V)
    (hK : IsCompact {θ | θ ∈ U ∧ f (T.ψ (x 0)) ≤ f θ}) {ηs : Fin m → ℝ} (htop : IsSummit M V ηs) (hc : IsClimb M G V lo hi x) : Tendsto x atTop (𝓝 ηs) := by
  have hMs : ContDiffOn ℝ 1 M V := ((hs.comp T.smooth fun η hη => (T.into η hη).1).sub contDiffOn_const).congr hM
  have cG : ContinuousOn G V := by
    refine continuousOn_pi.2 fun j => ?_
    have e : ∀ η ∈ V, G η j = fderiv ℝ M η (Pi.single j 1) := fun η hη => by rw [(hG η hη).fderiv, dotMap_apply]; simp
    exact ((hMs.continuousOn_fderiv_of_isOpen T.openV le_rfl).clm_apply continuousOn_const).congr e
  have cχ := T.smooth'.continuousOn
  have cψ := T.smooth.continuousOn
  refine regression_climb_converges T.openV hG cG hlo h0 ?_ (fun η hη _ hz => ?_) hc
  · have e : {η | η ∈ V ∧ M (x 0) ≤ M η} = T.χ '' {θ | θ ∈ U ∧ f (T.ψ (x 0)) ≤ f θ} := by
      ext η
      constructor
      · rintro ⟨a, b⟩; rw [hM _ h0, hM _ a] at b; exact ⟨T.ψ η, ⟨(T.into η a).1, by linarith⟩, (T.into η a).2⟩
      · rintro ⟨θ, ⟨a, b⟩, rfl⟩; exact ⟨(T.back θ a).1, by rw [hM _ h0, hM _ (T.back θ a).1, (T.back θ a).2]; linarith⟩
    rw [e]; exact hK.image_of_continuousOn (cχ.mono fun θ h => h.1)
  · have hθ := (T.into η hη).1
    have d0 : HasFDerivAt M (0 : (Fin m → ℝ) →L[ℝ] ℝ) η := by
      have := hG η hη; rw [hz] at this
      refine this.congr_fderiv ?_
      ext v; simp
    have dχ : HasFDerivAt T.χ (fderiv ℝ T.χ (T.ψ η)) (T.ψ η) := ((T.smooth'.differentiableOn one_ne_zero).differentiableAt (T.openU.mem_nhds hθ)).hasFDerivAt
    have h1 : HasFDerivAt (M ∘ T.χ) ((0 : (Fin m → ℝ) →L[ℝ] ℝ).comp (fderiv ℝ T.χ (T.ψ η))) (T.ψ η) := HasFDerivAt.comp (T.ψ η) (by rwa [(T.into η hη).2]) dχ
    have h2 : HasFDerivAt f (0 : (Fin m → ℝ) →L[ℝ] ℝ) (T.ψ η) := by
      have := (h1.add_const c).congr_of_eventuallyEq (f₁ := f) (by
        filter_upwards [T.openU.mem_nhds hθ] with θ hθ'
        simp only [Function.comp]; rw [hM _ (T.back θ hθ').1, (T.back θ hθ').2]; ring)
      rwa [ContinuousLinearMap.zero_comp] at this
    exact one_top T hf hM ((top_iff T hM hη).2 (top_of_flat hf hθ h2)) htop

end Surpyval.RegressionsConcave

#print axioms Surpyval.RegressionsConcave.compact_of_lines
#print axioms Surpyval.RegressionsConcave.concave_ceiling
#print axioms Surpyval.RegressionsConcave.concave_climb
