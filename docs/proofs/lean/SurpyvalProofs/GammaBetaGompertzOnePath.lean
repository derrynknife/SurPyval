import Mathlib

/-!
# One path, one peak

For Lemma 8 of `docs/proofs/gamma_beta_gompertz.rst`, of any function `L` of two numbers. For each first number it is strictly concave in the second and falls without end both ways, so there is one best second number, and it moves without
a jump. If every point with no slope is strictly the highest near it, there is one such point at most, and it is strictly the highest of all (`one_path`): between two points as high as each other on the path there would be a lowest one,
it would have no slope, and it would be strictly the highest near it.
-/

open Set Filter Topology

namespace Surpyval.GammaBetaGompertzOnePath

variable {L : ℝ × ℝ → ℝ} {L₁ L₂ : ℝ × ℝ → ℝ}

/-- What is asked of `L`: its slopes are `L₁` and `L₂`, it is strictly concave in the second number, and falls without end in it, evenly over bounded ranges of the first. -/
structure Path (L L₁ L₂ : ℝ × ℝ → ℝ) : Prop where
  cont : Continuous L
  cont₁ : Continuous L₁
  slope₁ : ∀ x y, HasDerivAt (fun x => L (x, y)) (L₁ (x, y)) x
  slope₂ : ∀ x y, HasDerivAt (fun y => L (x, y)) (L₂ (x, y)) y
  concave : ∀ x, StrictConcaveOn ℝ univ fun y => L (x, y)
  falls : ∀ M B, ∃ R, ∀ x y, |x| ≤ M → R ≤ |y| → L (x, y) < B

lemma Path.exists_top (h : Path L L₁ L₂) (x : ℝ) : ∃ y, ∀ y', y' ≠ y → L (x, y') < L (x, y) := by
  obtain ⟨R, hR⟩ := h.falls |x| (L (x, 0))
  have c : Continuous fun y => L (x, y) := h.cont.comp (by fun_prop)
  obtain ⟨y, hy, hmax⟩ := (isCompact_Icc (a := -|R|) (b := |R|)).exists_isMaxOn ⟨0, by constructor <;> simp⟩ c.continuousOn
  have top : ∀ y', L (x, y') ≤ L (x, y) := fun y' => by
    by_cases hy' : |y'| ≤ |R|
    · exact hmax (abs_le.1 hy')
    · push Not at hy'
      have h0 : L (x, 0) ≤ L (x, y) := hmax ⟨by simp, by simp⟩
      exact ((hR x y' le_rfl ((le_abs_self R).trans hy'.le)).trans_le h0).le
  refine ⟨y, fun y' hne => lt_of_le_of_ne (top y') fun e => ?_⟩
  have := (h.concave x).2 (mem_univ y') (mem_univ y) hne (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  simp only [smul_eq_mul] at this
  have t := top (1 / 2 * y' + 1 / 2 * y)
  rw [e] at this; linarith

/-- The best second number. -/
noncomputable def Path.top (h : Path L L₁ L₂) (x : ℝ) : ℝ := (h.exists_top x).choose

lemma Path.lt_top (h : Path L L₁ L₂) (x : ℝ) {y : ℝ} (hy : y ≠ h.top x) : L (x, y) < L (x, h.top x) := (h.exists_top x).choose_spec y hy

lemma Path.le_top (h : Path L L₁ L₂) (x y : ℝ) : L (x, y) ≤ L (x, h.top x) := by
  by_cases e : y = h.top x
  · rw [e]
  · exact (h.lt_top x e).le

/-- Where the second slope is 0, the second number is the best. -/
lemma Path.top_of_flat (h : Path L L₁ L₂) {x y : ℝ} (h0 : L₂ (x, y) = 0) : y = h.top x := by
  by_contra hne
  have d := h.slope₂ x y
  rw [h0] at d
  -- a concave function is below its level tangent
  have lt := h.lt_top x hne
  rcases lt_or_gt_of_ne hne with q | q
  · have := ConcaveOn.slope_le_of_hasDerivAt (h.concave x).concaveOn (mem_univ y) (mem_univ (h.top x)) q d
    rw [slope_def_field, div_le_iff₀ (by linarith)] at this; linarith
  · have := ConcaveOn.le_slope_of_hasDerivAt (h.concave x).concaveOn (mem_univ (h.top x)) (mem_univ y) q d
    rw [slope_def_field, le_div_iff₀ (by linarith)] at this; linarith

lemma Path.flat_top (h : Path L L₁ L₂) (x : ℝ) : L₂ (x, h.top x) = 0 := by
  have m : IsLocalMax (fun y => L (x, y)) (h.top x) := Eventually.of_forall fun y => h.le_top x y
  exact m.hasDerivAt_eq_zero (h.slope₂ x _)

/-- The best second number moves without a jump. -/
lemma Path.continuous_top (h : Path L L₁ L₂) : Continuous h.top := by
  refine continuous_iff_continuousAt.2 fun x₀ => ?_
  -- it stays in a bounded range near `x₀`
  have c0 : Continuous fun x => L (x, 0) := h.cont.comp (by fun_prop)
  obtain ⟨xm, -, hxm⟩ := (isCompact_Icc (a := x₀ - 1) (b := x₀ + 1)).exists_isMinOn ⟨x₀, by constructor <;> linarith⟩ c0.continuousOn
  obtain ⟨R, hR⟩ := h.falls (|x₀| + 1) (L (xm, 0))
  have near : ∀ᶠ x in 𝓝 x₀, |x - x₀| < 1 := by filter_upwards [Metric.ball_mem_nhds x₀ one_pos] with x hx using by rwa [Metric.mem_ball, Real.dist_eq] at hx
  have bounded : ∀ᶠ x in 𝓝 x₀, h.top x ∈ Icc (-|R|) |R| := by
    filter_upwards [near] with x hx
    refine abs_le.1 (not_lt.1 fun hn => ?_)
    have a1 := abs_lt.1 hx
    have a2 : |x| ≤ |x₀| + 1 := by have := abs_sub_abs_le_abs_sub x x₀; linarith
    have b := hR x (h.top x) a2 ((le_abs_self R).trans hn.le)
    have b2 := h.le_top x 0
    have b3 : L (xm, 0) ≤ L (x, 0) := hxm (⟨by linarith, by linarith⟩ : x ∈ Icc (x₀ - 1) (x₀ + 1))
    linarith
  refine tendsto_nhds.2 fun U hU hx => ?_
  have comp : IsCompact (Icc (-|R|) |R| \ U) := isCompact_Icc.diff hU
  have away : ∀ᶠ x in 𝓝 x₀, ∀ y ∈ Icc (-|R|) |R| \ U, L (x, y) < L (x, h.top x₀) := by
    refine comp.eventually_forall_of_forall_eventually fun y hy => ?_
    have hne : y ≠ h.top x₀ := fun e => hy.2 (e ▸ hx)
    have ca : ContinuousAt (fun p : ℝ × ℝ => L (p.1, p.2)) (x₀, y) := (h.cont.comp (by fun_prop)).continuousAt
    have cb : ContinuousAt (fun p : ℝ × ℝ => L (p.1, h.top x₀)) (x₀, y) := (h.cont.comp (by fun_prop)).continuousAt
    exact ca.eventually_lt cb (h.lt_top x₀ hne)
  filter_upwards [bounded, away] with x h1 h2
  by_contra hn
  exact absurd (h.le_top x (h.top x₀)) (not_le.2 (h2 _ ⟨h1, hn⟩))

/-- **One path, one peak.** If every point with no slope is strictly the highest near it, any such point is strictly the highest of all. -/
theorem one_path (h : Path L L₁ L₂) (peak : ∀ z, L₁ z = 0 → L₂ z = 0 → ∀ᶠ p in 𝓝 z, p ≠ z → L p < L z) {z : ℝ × ℝ} (h1 : L₁ z = 0) (h2 : L₂ z = 0) {p : ℝ × ℝ} (hp : p ≠ z) : L p < L z := by
  obtain ⟨a, b⟩ := z
  have hb : b = h.top a := h.top_of_flat h2
  have cT := h.continuous_top
  have cz : Continuous fun x => (x, h.top x) := by fun_prop
  -- along the path a point with no slope is strictly the highest near it
  have along : ∀ x, L₁ (x, h.top x) = 0 → ∀ᶠ x' in 𝓝 x, x' ≠ x → L (x', h.top x') < L (x, h.top x) := fun x hx => by
    filter_upwards [cz.continuousAt.eventually (peak _ hx (h.flat_top x))] with x' q hne
    exact q fun e => hne (Prod.ext_iff.1 e).1
  have cV : Continuous fun x => L (x, h.top x) := h.cont.comp cz
  have key : ∀ x, x ≠ a → L (x, h.top x) < L (a, h.top a) := by
    intro x hne
    by_contra hge
    push Not at hge
    have ha : L₁ (a, h.top a) = 0 := by rw [← hb]; exact h1
    -- the lowest point of the path between the two
    obtain ⟨m, hm, hmin⟩ := (isCompact_uIcc (a := a) (b := x)).exists_isMinOn ⟨a, left_mem_uIcc⟩ cV.continuousOn
    -- some point between is lower than both ends
    have low : ∃ y ∈ uIcc a x, L (y, h.top y) < L (a, h.top a) := by
      have t : Tendsto (fun t : ℝ => a + t * (x - a)) (𝓝[>] 0) (𝓝 a) := by
        have := (by fun_prop : Continuous fun t : ℝ => a + t * (x - a)).tendsto 0
        rw [zero_mul, add_zero] at this
        exact this.mono_left nhdsWithin_le_nhds
      obtain ⟨t, ⟨t1, t2⟩, t3⟩ := (((t.eventually (along a ha)).and self_mem_nhdsWithin).and (mem_nhdsWithin_of_mem_nhds (gt_mem_nhds one_pos))).exists
      have t2 : 0 < t := t2
      have t3 : t < 1 := t3
      refine ⟨a + t * (x - a), ?_, t1 fun e => ?_⟩
      · rcases le_total a x with q | q
        · rw [uIcc_of_le q]; constructor <;> nlinarith
        · rw [uIcc_of_ge q]; constructor <;> nlinarith
      · have : t * (x - a) = 0 := by linarith
        rcases mul_eq_zero.1 this with q | q
        · linarith
        · exact hne (by linarith)
    obtain ⟨y, hy, hlow⟩ := low
    have mlow : L (m, h.top m) < L (a, h.top a) := (hmin hy).trans_lt hlow
    have m1 : m ≠ a := fun e => by rw [e] at mlow; exact lt_irrefl _ mlow
    have m2 : m ≠ x := fun e => by rw [e] at mlow; exact absurd mlow (not_lt.2 hge)
    have int : uIcc a x ∈ 𝓝 m := by
      rcases le_total a x with q | q
      · rw [uIcc_of_le q] at hm ⊢; exact Icc_mem_nhds (lt_of_le_of_ne hm.1 (Ne.symm m1)) (lt_of_le_of_ne hm.2 m2)
      · rw [uIcc_of_ge q] at hm ⊢; exact Icc_mem_nhds (lt_of_le_of_ne hm.1 (Ne.symm m2)) (lt_of_le_of_ne hm.2 m1)
    have lmin : ∀ᶠ x' in 𝓝 m, L (m, h.top m) ≤ L (x', h.top x') := by filter_upwards [int] with x' hx' using hmin hx'
    -- it has no slope
    have flat : L₁ (m, h.top m) = 0 := by
      by_contra hs
      -- the slope keeps its sign in a box
      have way : ∀ x', L (m, h.top m) ≤ L (x', h.top x') → 0 ≤ L (x', h.top x') - L (m, h.top x') := fun x' q => by linarith [h.le_top m (h.top x')]
      have mv : ∀ x' y, x' ≠ m → ∃ ξ ∈ uIcc m x', L (x', y) - L (m, y) = L₁ (ξ, y) * (x' - m) := fun x' y hx' => by
        rcases lt_or_gt_of_ne hx' with q | q
        · obtain ⟨ξ, hξ, e⟩ := exists_hasDerivAt_eq_slope (fun x => L (x, y)) (fun x => L₁ (x, y)) q (fun x _ => (h.slope₁ x y).continuousAt.continuousWithinAt) fun x _ => h.slope₁ x y
          refine ⟨ξ, by rw [uIcc_of_ge q.le]; exact ⟨hξ.1.le, hξ.2.le⟩, ?_⟩
          rw [eq_div_iff (by linarith)] at e; linarith
        · obtain ⟨ξ, hξ, e⟩ := exists_hasDerivAt_eq_slope (fun x => L (x, y)) (fun x => L₁ (x, y)) q (fun x _ => (h.slope₁ x y).continuousAt.continuousWithinAt) fun x _ => h.slope₁ x y
          refine ⟨ξ, by rw [uIcc_of_le q.le]; exact ⟨hξ.1.le, hξ.2.le⟩, ?_⟩
          rw [eq_div_iff (by linarith)] at e; linarith
      -- a box about `(m, top m)` on which the slope is on one side of 0
      have box : ∃ e > 0, ∀ ξ y, |ξ - m| < e → |y - h.top m| < e → 0 < L₁ (ξ, y) * L₁ (m, h.top m) := by
        have c : Continuous fun p => L₁ p * L₁ (m, h.top m) := h.cont₁.mul continuous_const
        have p0 : 0 < L₁ (m, h.top m) * L₁ (m, h.top m) := mul_self_pos.2 hs
        obtain ⟨e, he, hb⟩ := Metric.eventually_nhds_iff.1 (c.continuousAt.eventually (lt_mem_nhds p0))
        refine ⟨e, he, fun ξ y h1 h2 => hb ?_⟩
        rw [Prod.dist_eq, max_lt_iff, Real.dist_eq, Real.dist_eq]; exact ⟨h1, h2⟩
      obtain ⟨e, he, hbox⟩ := box
      have nt : ∀ᶠ x' in 𝓝 m, |h.top x' - h.top m| < e := by
        have := (Metric.continuousAt_iff'.1 (cT.continuousAt (x := m))) e he
        simpa only [Real.dist_eq] using this
      obtain ⟨d, hd, near⟩ := Metric.eventually_nhds_iff.1 (lmin.and nt)
      -- one step against the slope
      set t := min d e / 2 with ht
      have ht0 : 0 < t := by have := lt_min hd he; linarith
      have htd : t < d := by have := min_le_left d e; have := lt_min hd he; linarith
      have hte : t < e := by have := min_le_right d e; have := lt_min hd he; linarith
      have step : ∀ x', |x' - m| = t → (x' - m) * L₁ (m, h.top m) < 0 → False := fun x' q1 q2 => by
        obtain ⟨n1, n2⟩ := near (y := x') (by rw [Real.dist_eq, q1]; exact htd)
        have hx' : x' ≠ m := fun e => by rw [e, sub_self, abs_zero] at q1; linarith
        obtain ⟨ξ, hξ, eq⟩ := mv x' (h.top x') hx'
        have hξ' : |ξ - m| < e := lt_of_le_of_lt (by rw [← q1]; exact abs_sub_left_of_mem_uIcc hξ) hte
        have pos := hbox ξ (h.top x') hξ' n2
        have w := way x' n1
        rw [eq] at w
        -- `0 ≤ L₁ ξ * (x' - m)`, `0 < L₁ ξ * s`, `(x' - m) * s < 0`
        have : 0 ≤ (L₁ (ξ, h.top x') * (x' - m)) * (L₁ (ξ, h.top x') * L₁ (m, h.top m)) := mul_nonneg w pos.le
        have e2 : (L₁ (ξ, h.top x') * (x' - m)) * (L₁ (ξ, h.top x') * L₁ (m, h.top m)) = L₁ (ξ, h.top x') ^ 2 * ((x' - m) * L₁ (m, h.top m)) := by ring
        rw [e2] at this
        have sq : 0 < L₁ (ξ, h.top x') ^ 2 := by
          have : L₁ (ξ, h.top x') ≠ 0 := fun z => by rw [z, zero_mul] at pos; exact lt_irrefl _ pos
          positivity
        exact absurd this (not_le.2 (mul_neg_of_pos_of_neg sq q2))
      rcases lt_or_gt_of_ne hs with q | q
      · exact step (m + t) (by rw [add_sub_cancel_left, abs_of_pos ht0]) (by rw [add_sub_cancel_left]; exact mul_neg_of_pos_of_neg ht0 q)
      · exact step (m - t) (by rw [sub_sub_cancel_left, abs_neg, abs_of_pos ht0]) (by rw [sub_sub_cancel_left]; exact mul_neg_of_neg_of_pos (by linarith) q)
    -- so it is strictly the highest near it, and the lowest: no
    obtain ⟨x', ⟨q1, q2⟩, q3⟩ := (((along m flat).and lmin).filter_mono nhdsWithin_le_nhds |>.and (self_mem_nhdsWithin (s := {m}ᶜ))).exists
    exact absurd q2 (not_le.2 (q1 q3))
  obtain ⟨x, y⟩ := p
  rw [hb]
  by_cases e : x = a
  · subst e
    exact h.lt_top x fun e => hp (by rw [e, ← hb])
  · exact (h.le_top x y).trans_lt (key x e)

end Surpyval.GammaBetaGompertzOnePath

#print axioms Surpyval.GammaBetaGompertzOnePath.one_path
