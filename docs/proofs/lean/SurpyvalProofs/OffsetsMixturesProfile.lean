import SurpyvalProofs.GeneralBest

/-!
# The best value with one parameter held

For `docs/proofs/offsets_mixtures.rst`: general lemmas on the profile `P γ`, the best of `f γ q` over `q`, where `f γ` is
concave and has one best `q` for each `γ`. The best `q` moves continuously (`best_moves`); so `P` is continuous; the slope of
`P` is that of `f` in `γ` with `q` held at its best (`offset_profile_value_slope`); and a highest point of `P` inside a stretch is a peak of
`f` in both (`peak_of_profile`). Nothing here is about the page's families.
-/

open Set Filter Topology

namespace Surpyval.OffsetsMixturesProfile

variable {X E : Type*} [TopologicalSpace X] [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- `p γ` is the one best answer at each `γ` in `V`. -/
def OneBest (f : X → E → ℝ) (V : Set X) (U : Set E) (p : X → E) : Prop :=
  ∀ γ ∈ V, p γ ∈ U ∧ ∀ q ∈ U, q ≠ p γ → f γ q < f γ (p γ)

omit [TopologicalSpace X] [NormedAddCommGroup E] [NormedSpace ℝ E] in
lemma OneBest.le {f : X → E → ℝ} {V : Set X} {U : Set E} {p : X → E} (h : OneBest f V U p) {γ : X} (hγ : γ ∈ V) {q : E}
    (hq : q ∈ U) : f γ q ≤ f γ (p γ) := by
  rcases eq_or_ne q (p γ) with rfl | hne
  · exact le_rfl
  · exact ((h γ hγ).2 q hq hne).le

/-- The best answer moves continuously with the parameter that is held. -/
theorem best_moves [ProperSpace E] {f : X → E → ℝ} {V : Set X} {U : Set E} (hV : IsOpen V) (hU : IsOpen U)
    (hc : ContinuousOn (fun q : X × E => f q.1 q.2) (V ×ˢ U)) (hf : ∀ γ ∈ V, ConcaveOn ℝ U (f γ)) {p : X → E}
    (hp : OneBest f V U p) : ContinuousOn p V := by
  intro γ₀ hγ₀
  refine ContinuousAt.continuousWithinAt ?_
  rw [Metric.continuousAt_iff']
  intro ε hε
  obtain ⟨hp0, -⟩ := hp γ₀ hγ₀
  obtain ⟨d, hd, hdU⟩ := Metric.isOpen_iff.mp hU _ hp0
  -- a sphere inside `U`, nearer than `ε`
  set e := min (ε / 2) (d / 2) with he
  have he0 : 0 < e := lt_min (by linarith) (by linarith)
  have heε : e < ε := (min_le_left _ _).trans_lt (by linarith)
  have hed : e < d := (min_le_right _ _).trans_lt (by linarith)
  have hball : Metric.closedBall (p γ₀) e ⊆ U := (Metric.closedBall_subset_ball hed).trans hdU
  have hsph : Metric.sphere (p γ₀) e ⊆ U := Metric.sphere_subset_closedBall.trans hball
  have key : ∀ᶠ γ in 𝓝 γ₀, ∀ q ∈ Metric.sphere (p γ₀) e, f γ q < f γ (p γ₀) := by
    refine (isCompact_sphere (p γ₀) e).eventually_forall_of_forall_eventually fun q hq => ?_
    have hqU := hsph hq
    have hne : q ≠ p γ₀ := fun h => by rw [h, Metric.mem_sphere, dist_self] at hq; exact he0.ne hq
    have h1 : ContinuousAt (fun z : X × E => f z.1 z.2) (γ₀, q) := hc.continuousAt ((hV.prod hU).mem_nhds ⟨hγ₀, hqU⟩)
    have h2 : ContinuousAt (fun z : X × E => f z.1 (p γ₀)) (γ₀, q) := by
      have h3 : ContinuousAt (fun z : X × E => f z.1 z.2) (γ₀, p γ₀) := hc.continuousAt ((hV.prod hU).mem_nhds ⟨hγ₀, hp0⟩)
      have h4 : ContinuousAt (fun z : X × E => (z.1, p γ₀)) (γ₀, q) := by fun_prop
      exact ContinuousAt.comp (g := fun z : X × E => f z.1 z.2) (f := fun z : X × E => (z.1, p γ₀)) (x := (γ₀, q)) h3 h4
    exact h1.eventually_lt h2 ((hp γ₀ hγ₀).2 q hqU hne)
  filter_upwards [key, hV.mem_nhds hγ₀] with γ hγ hγV
  refine lt_of_le_of_lt ?_ heε
  by_contra hfar
  push Not at hfar
  obtain ⟨hpU, -⟩ := hp γ hγV
  -- the point of the sphere on the way from `p γ₀` to `p γ`
  have hr : 0 < dist (p γ) (p γ₀) := he0.trans hfar
  set t := e / dist (p γ) (p γ₀) with ht
  have ht0 : 0 < t := div_pos he0 hr
  have ht1 : t < 1 := (div_lt_one hr).mpr hfar
  have hs : (1 - t) • p γ₀ + t • p γ ∈ Metric.sphere (p γ₀) e := by
    rw [Metric.mem_sphere, dist_eq_norm, show (1 - t) • p γ₀ + t • p γ - p γ₀ = t • (p γ - p γ₀) by
      rw [sub_smul, one_smul, smul_sub]; abel, norm_smul, Real.norm_of_nonneg ht0.le, ← dist_eq_norm, ht]
    exact div_mul_cancel₀ _ hr.ne'
  have h1 := hγ _ hs
  have h2 := (hf γ hγV).2 hp0 hpU (sub_nonneg.mpr ht1.le) ht0.le (by ring : 1 - t + t = 1)
  have h3 := hp.le hγV hp0
  simp only [smul_eq_mul] at h2
  nlinarith

/-- So the best value is continuous too. -/
theorem profile_continuous [ProperSpace E] {f : X → E → ℝ} {V : Set X} {U : Set E} (hV : IsOpen V) (hU : IsOpen U)
    (hc : ContinuousOn (fun q : X × E => f q.1 q.2) (V ×ˢ U)) (hf : ∀ γ ∈ V, ConcaveOn ℝ U (f γ)) {p : X → E}
    (hp : OneBest f V U p) : ContinuousOn (fun γ => f γ (p γ)) V :=
  hc.comp (f := fun γ => (γ, p γ)) (continuousOn_id.prodMk (best_moves hV hU hc hf hp)) fun γ hγ => ⟨hγ, (hp γ hγ).1⟩

/-- The slope of the best value is that of `f` in `γ`, with the others held where they are best. -/
theorem offset_profile_value_slope {f f' : ℝ → E → ℝ} {V : Set ℝ} {U : Set E} (hV : IsOpen V) (hU : IsOpen U)
    (hd : ∀ γ ∈ V, ∀ q ∈ U, HasDerivAt (fun γ => f γ q) (f' γ q) γ)
    (hc : ContinuousOn (fun q : ℝ × E => f' q.1 q.2) (V ×ˢ U)) {p : ℝ → E} (hp : OneBest f V U p) (hpc : ContinuousOn p V)
    {γ₀ : ℝ} (hγ₀ : γ₀ ∈ V) : HasDerivAt (fun γ => f γ (p γ)) (f' γ₀ (p γ₀)) γ₀ := by
  obtain ⟨hp0, -⟩ := hp γ₀ hγ₀
  rw [hasDerivAt_iff_isLittleO, Asymptotics.isLittleO_iff]
  intro c hc0
  -- near `(γ₀, p γ₀)` the slope is within `c` of the one there
  have h1 : ContinuousAt (fun z : ℝ × E => f' z.1 z.2) (γ₀, p γ₀) := hc.continuousAt ((hV.prod hU).mem_nhds ⟨hγ₀, hp0⟩)
  have h2 := (Metric.continuousAt_iff'.mp h1 c hc0).and ((hV.prod hU).mem_nhds (show (γ₀, p γ₀) ∈ V ×ˢ U from ⟨hγ₀, hp0⟩))
  obtain ⟨A, hA, B, hB, hAB⟩ := mem_nhds_prod_iff.mp h2
  obtain ⟨δ, hδ, hδA⟩ := Metric.mem_nhds_iff.mp hA
  have hpB : ∀ᶠ γ in 𝓝 γ₀, p γ ∈ B := (hpc.continuousAt (hV.mem_nhds hγ₀)).eventually hB
  filter_upwards [hpB, Metric.ball_mem_nhds γ₀ hδ] with γ hγB hγ
  -- the rise of `f · q` from `γ₀` to `γ`, for `q` in `B`
  have rise (q : E) (hq : q ∈ B) : |f γ q - f γ₀ q - (γ - γ₀) * f' γ₀ (p γ₀)| ≤ c * |γ - γ₀| := by
    have hin (x : ℝ) (hx : x ∈ Metric.ball γ₀ δ) := hAB (mk_mem_prod (hδA hx) hq)
    have hm := (convex_ball γ₀ δ).norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ) (f := fun x => f x q - x * f' γ₀ (p γ₀))
      (f' := fun x => f' x q - f' γ₀ (p γ₀)) (C := c)
      (fun x hx => (((hd x (hin x hx).2.1 q (hin x hx).2.2).sub
        ((hasDerivAt_id x).mul_const _)).congr_deriv (by simp)).hasDerivWithinAt)
      (fun x hx => by have := (hin x hx).1; rw [Real.dist_eq] at this; exact this.le) (Metric.mem_ball_self hδ) hγ
    simp only [Real.norm_eq_abs] at hm
    convert hm using 2; ring
  have e0 : γ₀ ∈ Metric.ball γ₀ δ := Metric.mem_ball_self hδ
  have hp0B : p γ₀ ∈ B := mem_of_mem_nhds hB
  have hγV : γ ∈ V := (hAB (mk_mem_prod (hδA hγ) hp0B)).2.1
  have hpγU : p γ ∈ U := (hp γ hγV).1
  have a1 := abs_le.mp (rise _ hγB)
  have a2 := abs_le.mp (rise _ hp0B)
  have b1 := hp.le hγV hp0
  have b2 := hp.le hγ₀ hpγU
  rw [Real.norm_eq_abs, Real.norm_eq_abs, smul_eq_mul, abs_le]
  constructor <;> linarith [a1.1, a1.2, a2.1, a2.2]

/-- A highest point of the best value inside a stretch is a peak of `f` in all parameters. -/
theorem peak_of_profile {f : ℝ → E → ℝ} {V : Set ℝ} {U : Set E} (hU : IsOpen U) {p : ℝ → E} (hp : OneBest f V U p) {γ₁ γ₂ γ : ℝ}
    (hV : Ioo γ₁ γ₂ ⊆ V) (hγ : γ ∈ Ioo γ₁ γ₂) (htop : ∀ x ∈ Ioo γ₁ γ₂, f x (p x) ≤ f γ (p γ)) :
    IsLocalMax (fun q : ℝ × E => f q.1 q.2) (γ, p γ) := by
  filter_upwards [(isOpen_Ioo.prod hU).mem_nhds (show (γ, p γ) ∈ Ioo γ₁ γ₂ ×ˢ U from ⟨hγ, (hp γ (hV hγ)).1⟩)] with q hq
  exact (hp.le (hV hq.1) hq.2).trans (htop _ hq.1)

/-- And every peak of `f` is one of the best value: `q` is the best there, and the best value has a local maximum. -/
theorem profile_of_peak {f : ℝ → E → ℝ} {V : Set ℝ} {U : Set E} (hV : IsOpen V) (hU : IsOpen U) (hf : ∀ γ ∈ V, ConcaveOn ℝ U (f γ))
    {p : ℝ → E} (hp : OneBest f V U p) (hpc : ContinuousOn p V) {γ : ℝ} {q : E} (hγ : γ ∈ V) (hq : q ∈ U)
    (h : IsLocalMax (fun z : ℝ × E => f z.1 z.2) (γ, q)) : q = p γ ∧ IsLocalMax (fun γ => f γ (p γ)) γ := by
  have h1 : IsLocalMax (f γ) q := by
    have : Tendsto (fun q' : E => (γ, q')) (𝓝 q) (𝓝 (γ, q)) := (by fun_prop : Continuous fun q' : E => (γ, q')).tendsto q
    exact this.eventually h
  have h2 : ∀ q' ∈ U, f γ q' ≤ f γ q := fun q' hq' => IsMaxOn.of_isLocalMaxOn_of_concaveOn hq (h1.filter_mono nhdsWithin_le_nhds) (hf γ hγ) hq'
  have h3 : q = p γ := by
    by_contra hne
    exact absurd (h2 (p γ) (hp γ hγ).1) (not_le.mpr ((hp γ hγ).2 q hq hne))
  refine ⟨h3, ?_⟩
  have hc : Tendsto (fun x => (x, p x)) (𝓝 γ) (𝓝 (γ, q)) := by
    rw [h3]; exact tendsto_id.prodMk_nhds (hpc.continuousAt (hV.mem_nhds hγ))
  filter_upwards [hc.eventually h] with x hx
  rw [← h3]; exact hx

/-- Where the best value rises at one place and falls at a later one, `f` has a peak between them. -/
theorem peak_between [ProperSpace E] {f f' : ℝ → E → ℝ} {V : Set ℝ} {U : Set E} (hV : IsOpen V) (hU : IsOpen U)
    (hc : ContinuousOn (fun q : ℝ × E => f q.1 q.2) (V ×ˢ U)) (hf : ∀ γ ∈ V, ConcaveOn ℝ U (f γ))
    (hd : ∀ γ ∈ V, ∀ q ∈ U, HasDerivAt (fun γ => f γ q) (f' γ q) γ)
    (hc' : ContinuousOn (fun q : ℝ × E => f' q.1 q.2) (V ×ˢ U)) {p : ℝ → E} (hp : OneBest f V U p) {γ₁ γ₂ : ℝ}
    (h12 : γ₁ < γ₂) (hsub : Icc γ₁ γ₂ ⊆ V) (h1 : 0 < f' γ₁ (p γ₁)) (h2 : f' γ₂ (p γ₂) < 0) :
    ∃ γ ∈ Ioo γ₁ γ₂, (∀ x ∈ Icc γ₁ γ₂, f x (p x) ≤ f γ (p γ)) ∧ IsLocalMax (fun q : ℝ × E => f q.1 q.2) (γ, p γ) := by
  have hpc := best_moves hV hU hc hf hp
  have hP := (profile_continuous hV hU hc hf hp).mono hsub
  have m1 : γ₁ ∈ Icc γ₁ γ₂ := left_mem_Icc.mpr h12.le
  have m2 : γ₂ ∈ Icc γ₁ γ₂ := right_mem_Icc.mpr h12.le
  have d1 := offset_profile_value_slope hV hU hd hc' hp hpc (hsub m1)
  have d2 := offset_profile_value_slope hV hU hd hc' hp hpc (hsub m2)
  obtain ⟨γ, hγ, htop⟩ := isCompact_Icc.exists_isMaxOn ⟨γ₁, m1⟩ hP
  have ne1 : γ ≠ γ₁ := by
    rintro rfl
    have := (hasDerivAt_iff_tendsto_slope.mp d1).eventually (lt_mem_nhds h1)
    have h3 := (this.filter_mono (nhdsGT_le_nhdsNE γ)).and (Ioo_mem_nhdsGT h12)
    obtain ⟨x, hx, hx1, hx2⟩ := h3.exists
    have hle := htop (show x ∈ Icc γ γ₂ from ⟨hx1.le, hx2.le⟩)
    rw [slope_def_field, lt_div_iff₀ (sub_pos.mpr hx1)] at hx
    simp only [mem_ofPred_eq] at hle; linarith
  have ne2 : γ ≠ γ₂ := by
    rintro rfl
    have := (hasDerivAt_iff_tendsto_slope.mp d2).eventually (gt_mem_nhds h2)
    have h3 := (this.filter_mono (nhdsLT_le_nhdsNE γ)).and (Ioo_mem_nhdsLT h12)
    obtain ⟨x, hx, hx1, hx2⟩ := h3.exists
    have hle := htop (show x ∈ Icc γ₁ γ from ⟨hx1.le, hx2.le⟩)
    rw [slope_def_field, div_lt_iff_of_neg (sub_neg.mpr hx2)] at hx
    simp only [mem_ofPred_eq] at hle; linarith
  have hin : γ ∈ Ioo γ₁ γ₂ := ⟨lt_of_le_of_ne hγ.1 ne1.symm, lt_of_le_of_ne hγ.2 ne2⟩
  exact ⟨γ, hin, fun x hx => htop hx, peak_of_profile hU hp (Ioo_subset_Icc_self.trans hsub) hin fun x hx =>
    htop (Ioo_subset_Icc_self hx)⟩

end Surpyval.OffsetsMixturesProfile
