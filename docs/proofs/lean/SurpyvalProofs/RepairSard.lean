import Mathlib

/-!
# From peaks to solutions (`docs/proofs/repair.rst`, Theorem 19, "From peaks to solutions")

Of a function of the plane with two continuous slopes that have slopes themselves, any `k` strict peaks give, for some `c` as small as asked for, `k`
points at which the slopes are `-c` and the matrix of the second slopes can be inverted. (By Sard's theorem, which Mathlib has for this case.)
-/

open Finset Filter Topology MeasureTheory

namespace Surpyval.RepairSard

/-- A strict peak: higher than every other point near it. -/
def StrictPeak (P : ℝ × ℝ → ℝ) (z : ℝ × ℝ) : Prop := ∀ᶠ y in 𝓝[≠] z, P y < P z

/-- The linear map with the slopes `a`, `b`. -/
noncomputable def lin (a b : ℝ) : ℝ × ℝ →L[ℝ] ℝ := a • ContinuousLinearMap.fst ℝ ℝ ℝ + b • ContinuousLinearMap.snd ℝ ℝ ℝ

lemma lin_apply (a b : ℝ) (x : ℝ × ℝ) : lin a b x = a * x.1 + b * x.2 := by simp [lin]

lemma lin_eq_zero {a b : ℝ} (h : lin a b = 0) : a = 0 ∧ b = 0 := by
  have h1 : lin a b (1, 0) = 0 := by rw [h]; rfl
  have h2 : lin a b (0, 1) = 0 := by rw [h]; rfl
  rw [lin_apply] at h1 h2
  exact ⟨by simpa using h1, by simpa using h2⟩

lemma det_lin (a b c d : ℝ) : ((lin a b).prod (lin c d)).det = a * d - c * b := by
  rw [ContinuousLinearMap.det]
  have h := LinearMap.det_toLin (Module.Basis.finTwoProd ℝ) !![a, b; c, d]
  rw [Matrix.det_fin_two_of] at h
  rw [show a * d - c * b = a * d - b * c by ring, ← h]
  congr 1
  refine LinearMap.ext fun x => ?_
  rw [Matrix.toLin_finTwoProd_apply]
  exact Prod.ext (lin_apply a b x) (lin_apply c d x)

/-- **Theorem 19** of repair.rst, "From peaks to solutions". -/
theorem peaks_to_solutions {P p₁ p₂ a₁ b₁ a₂ b₂ : ℝ × ℝ → ℝ} (hP : ∀ x, HasFDerivAt P (lin (p₁ x) (p₂ x)) x)
    (h1 : ∀ x, HasFDerivAt p₁ (lin (a₁ x) (b₁ x)) x) (h2 : ∀ x, HasFDerivAt p₂ (lin (a₂ x) (b₂ x)) x) (Z : Finset (ℝ × ℝ))
    (hZ : ∀ z ∈ Z, StrictPeak P z) : ∃ c₁ c₂ : ℝ, ∃ W : Finset (ℝ × ℝ), #W = #Z ∧
      ∀ w ∈ W, p₁ w + c₁ = 0 ∧ p₂ w + c₂ = 0 ∧ a₁ w * b₂ w - a₂ w * b₁ w ≠ 0 := by
  classical
  have cP : Continuous P := continuous_iff_continuousAt.2 fun x => (hP x).continuousAt
  -- one radius for all the discs, so small that no two meet
  obtain ⟨ρ, hρ, hsep⟩ : ∃ ρ > 0, ∀ z ∈ Z, ∀ z' ∈ Z, z ≠ z' → 2 * ρ < dist z z' := by
    rcases Z.offDiag.eq_empty_or_nonempty with he | hne
    · refine ⟨1, one_pos, fun z hz z' hz' hzz => ?_⟩
      have : (z, z') ∈ Z.offDiag := mem_offDiag.2 ⟨hz, hz', hzz⟩
      rw [he] at this; exact absurd this (notMem_empty _)
    · obtain ⟨m, hm, hmin⟩ := exists_min_image _ (fun m : (ℝ × ℝ) × (ℝ × ℝ) => dist m.1 m.2) hne
      have hd : 0 < dist m.1 m.2 := dist_pos.2 (mem_offDiag.1 hm).2.2
      refine ⟨dist m.1 m.2 / 3, by positivity, fun z hz z' hz' hzz => ?_⟩
      have := hmin (z, z') (mem_offDiag.2 ⟨hz, hz', hzz⟩)
      simp only at this
      linarith
  have disc : ∀ z ∈ Z, ∃ r > 0, r ≤ ρ ∧ ∃ δ > 0, ∀ y ∈ Metric.sphere z r, P y + δ ≤ P z := fun z hz => by
    obtain ⟨r, hr, hball⟩ := Metric.eventually_nhds_iff_ball.1 (eventually_nhdsWithin_iff.1 (hZ z hz))
    set r' := min (r / 2) ρ
    have hr' : 0 < r' := lt_min (by positivity) hρ
    have hlow : ∀ y ∈ Metric.sphere z r', P y < P z := fun y hy => by
      refine hball y ?_ ?_
      · rw [Metric.mem_ball, Metric.mem_sphere.1 hy]; exact (min_le_left _ _).trans_lt (by linarith)
      · rintro rfl; rw [Metric.mem_sphere, dist_self] at hy; exact hr'.ne hy
    refine ⟨r', hr', min_le_right _ _, ?_⟩
    rcases (Metric.sphere z r').eq_empty_or_nonempty with he | hne
    · exact ⟨1, one_pos, fun y hy => by rw [he] at hy; exact absurd hy (Set.notMem_empty _)⟩
    · obtain ⟨y, hy, hmax⟩ := (isCompact_sphere z r').exists_isMaxOn hne cP.continuousOn
      refine ⟨P z - P y, sub_pos.2 (hlow y hy), fun y' hy' => ?_⟩
      have := isMaxOn_iff.1 hmax y' hy'
      linarith
  choose! r hr0 hrρ δ hδ hdisc using disc
  -- a size of `c` that no edge notices
  obtain ⟨ε, hε, hεd⟩ : ∃ ε > 0, ∀ z ∈ Z, 2 * ε * r z < δ z := by
    have : ∀ᶠ ε in 𝓝[>] (0 : ℝ), ∀ z ∈ Z, 2 * ε * r z < δ z := by
      refine (Finset.eventually_all _).2 fun z hz => ?_
      have c : Tendsto (fun ε : ℝ => 2 * ε * r z) (𝓝[>] 0) (𝓝 0) := by
        have : Continuous fun ε : ℝ => 2 * ε * r z := by fun_prop
        simpa using (this.tendsto 0).mono_left nhdsWithin_le_nhds
      exact c.eventually_lt_const (hδ z hz)
    obtain ⟨ε, h3, h4⟩ := (this.and self_mem_nhdsWithin).exists
    exact ⟨ε, h4, h3⟩
  -- Sard
  set bad : Set (ℝ × ℝ) := {x | a₁ x * b₂ x - a₂ x * b₁ x = 0}
  have null : volume ((fun x => (p₁ x, p₂ x)) '' bad) = 0 :=
    addHaar_image_eq_zero_of_det_fderivWithin_eq_zero volume (f' := fun x => (lin (a₁ x) (b₁ x)).prod (lin (a₂ x) (b₂ x)))
      (fun x _ => ((h1 x).prodMk (h2 x)).hasFDerivWithinAt) fun x hx => by rw [det_lin]; exact hx
  obtain ⟨c, hc, hcbad⟩ : ∃ c ∈ Metric.ball (0 : ℝ × ℝ) ε, c ∉ (fun x => (p₁ x, p₂ x)) '' bad := by
    by_contra hcon
    push Not at hcon
    have := (measure_mono (μ := volume) (show Metric.ball (0 : ℝ × ℝ) ε ⊆ _ from hcon)).trans null.le
    exact absurd (Metric.measure_ball_pos volume (0 : ℝ × ℝ) hε) (not_lt.2 this)
  have hc1 : |c.1| < ε ∧ |c.2| < ε := by
    rw [mem_ball_zero_iff, Prod.norm_def, max_lt_iff] at hc; exact hc
  -- in each disc the tilted function has a highest point
  have top : ∀ z ∈ Z, ∃ w, dist w z < r z ∧ p₁ w - c.1 = 0 ∧ p₂ w - c.2 = 0 := fun z hz => by
    set Q : ℝ × ℝ → ℝ := fun x => P x - lin c.1 c.2 x
    have hQ : ∀ x, HasFDerivAt Q (lin (p₁ x) (p₂ x) - lin c.1 c.2) x := fun x => (hP x).sub (lin c.1 c.2).hasFDerivAt
    obtain ⟨w, hw, hmax⟩ := (isCompact_closedBall z (r z)).exists_isMaxOn ⟨z, Metric.mem_closedBall_self (hr0 z hz).le⟩
      (fun x _ => (hQ x).continuousAt.continuousWithinAt)
    have hlt : dist w z < r z := by
      refine lt_of_le_of_ne (Metric.mem_closedBall.1 hw) fun e => ?_
      have h3 := hdisc z hz w (Metric.mem_sphere.2 e)
      have h4 := isMaxOn_iff.1 hmax z (Metric.mem_closedBall_self (hr0 z hz).le)
      simp only [Q, lin_apply] at h4
      have h5 : |w.1 - z.1| ≤ r z ∧ |w.2 - z.2| ≤ r z := by
        rw [← e, Prod.dist_eq]; exact ⟨le_max_left _ _, le_max_right _ _⟩
      have h6 : |c.1 * (w.1 - z.1)| ≤ ε * r z := by rw [abs_mul]; exact mul_le_mul hc1.1.le h5.1 (abs_nonneg _) hε.le
      have h7 : |c.2 * (w.2 - z.2)| ≤ ε * r z := by rw [abs_mul]; exact mul_le_mul hc1.2.le h5.2 (abs_nonneg _) hε.le
      have h8 := hεd z hz
      linarith [(abs_le.1 h6).1, (abs_le.1 h7).1]
    have hloc : IsLocalMax Q w := by
      filter_upwards [Metric.isOpen_ball.mem_nhds (Metric.mem_ball.2 hlt)] with y hy
      exact isMaxOn_iff.1 hmax y (Metric.ball_subset_closedBall hy)
    have h9 := hloc.hasFDerivAt_eq_zero (hQ w)
    have h10 : lin (p₁ w - c.1) (p₂ w - c.2) = 0 := by
      rw [← h9]; refine ContinuousLinearMap.ext fun x => ?_
      show _ = lin (p₁ w) (p₂ w) x - lin c.1 c.2 x
      rw [lin_apply, lin_apply, lin_apply]; ring
    exact ⟨w, hlt, (lin_eq_zero h10).1, (lin_eq_zero h10).2⟩
  choose! w hw1 hw2 hw3 using top
  refine ⟨-c.1, -c.2, Z.image w, card_image_of_injOn fun z hz z' hz' e => ?_, fun x hx => ?_⟩
  · by_contra hne
    have h3 := hsep z hz z' hz' hne
    have h4 := dist_triangle z (w z) z'
    have h5 := hw1 z hz
    have h6 := hw1 z' hz'
    have e' : w z = w z' := e
    rw [dist_comm z (w z)] at h4
    rw [← e'] at h6
    linarith [hrρ z hz, hrρ z' hz']
  · obtain ⟨z, hz, rfl⟩ := mem_image.1 hx
    refine ⟨by linarith [hw2 z hz], by linarith [hw3 z hz], fun h0 => hcbad ⟨w z, h0, ?_⟩⟩
    exact Prod.ext (by show p₁ (w z) = c.1; linarith [hw2 z hz]) (by show p₂ (w z) = c.2; linarith [hw3 z hz])

#print axioms peaks_to_solutions

end Surpyval.RepairSard
