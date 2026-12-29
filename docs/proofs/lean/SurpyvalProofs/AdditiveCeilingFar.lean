import SurpyvalProofs.AdditiveCeiling

/-!
# Additive hazards: ceilings far off

Theorem A8 of `docs/proofs/additive_distributional.rst`. `additive_ceiling_left`: for all places far to one side. `additive_ceiling_right_exp` (Weibull and
Gumbel) and `additive_ceiling_right` (the other four): far to the other side the ceiling only falls. (Theorem A9 is in `AdditivePeak.lean`.)
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveCeilingFar

open Surpyval.AdditiveDefinitions Surpyval.AdditiveCeiling Surpyval.AdditiveCompact

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## Theorem A8 -/

/-- The largest `a + s y` over a range of `s`, and the least. -/
noncomputable def high (L : Law) (a s1 s2 x : ℝ) : ℝ := a + max (s1 * L.y x) (s2 * L.y x)
noncomputable def low (L : Law) (a s1 s2 x : ℝ) : ℝ := a + min (s1 * L.y x) (s2 * L.y x)

lemma low_high (L : Law) {a s1 s2 s : ℝ} (x : ℝ) (h1 : s1 ≤ s) (h2 : s ≤ s2) : low L a s1 s2 x ≤ a + s * L.y x ∧ a + s * L.y x ≤ high L a s1 s2 x := by
  unfold low high
  rcases le_total 0 (L.y x) with h | h
  · exact ⟨by linarith [min_le_left (s1 * L.y x) (s2 * L.y x), mul_le_mul_of_nonneg_right h1 h], by
      linarith [le_max_right (s1 * L.y x) (s2 * L.y x), mul_le_mul_of_nonneg_right h2 h]⟩
  · exact ⟨by linarith [min_le_right (s1 * L.y x) (s2 * L.y x), mul_le_mul_of_nonpos_right h2 h], by
      linarith [le_max_left (s1 * L.y x) (s2 * L.y x), mul_le_mul_of_nonpos_right h1 h]⟩

/-- **Theorem A8 (1)** of additive_distributional.rst. For all `a` up to `A` and a range of `s` the log-likelihood is at most the ceiling's sum over the failures, with the
largest hazard that the baseline has there. -/
theorem additive_ceiling_left (L : Law) {D : AddData ι p} (hD : D.Legal) {μ : ι → ℝ} (hμ : Balanced D μ) {s1 s2 A a s : ℝ} (hs : 0 < s) (h1 : s1 ≤ s) (h2 : s ≤ s2)
    (ha : a ≤ A) {β : Fin p → ℝ} (hf : D.Finite (lineBase L a s) β) :
    D.logLik (lineBase L a s) β ≤ ∑ i ∈ D.failed, D.n i * (μ i * (s2 * L.g (high L A s1 s2 (D.x i)) * L.J (D.x i)) - 1 - log (μ i)) := by
  refine (additive_ceiling hD hμ _ hf).trans ?_
  have h3 : 0 ≤ ∑ i, D.n i * (lineBase L a s).cum (D.x i) := Finset.sum_nonneg fun i _ => mul_nonneg (hD.n_pos i).le (L.G_pos _).le
  have h4 : ∑ i ∈ D.failed, D.n i * (μ i * (lineBase L a s).haz (D.x i) - 1 - log (μ i)) ≤
      ∑ i ∈ D.failed, D.n i * (μ i * (s2 * L.g (high L A s1 s2 (D.x i)) * L.J (D.x i)) - 1 - log (μ i)) := by
    refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (hD.n_pos i).le
    have h5 : L.g (a + s * L.y (D.x i)) ≤ L.g (high L A s1 s2 (D.x i)) := L.g_mono.monotone ((low_high L _ h1 h2).2.trans (by unfold high; linarith))
    have h6 : s * L.g (a + s * L.y (D.x i)) ≤ s2 * L.g (high L A s1 s2 (D.x i)) := mul_le_mul h2 h5 (L.g_pos _).le (hs.le.trans h2)
    have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h6 (L.J_pos (hD.x_pos i)).le) (hμ.1 i hi).le
    simp only [lineBase]; linarith
  unfold ceil; linarith

/-- For a Weibull and a Gumbel `C` is its constant, and `e ^ (a - A)` times a number that does not depend on `a`. -/
noncomputable def expPart (D : AddData ι p) (L : Law) (μ : ι → ℝ) (A s : ℝ) : ℝ :=
  ∑ i ∈ D.failed, D.n i * μ i * (lineBase L A s).haz (D.x i) - ∑ i, D.n i * (lineBase L A s).cum (D.x i)

lemma ceil_exp {L : Law} (hL : L = .weibull ∨ L = .gumbel) (D : AddData ι p) (μ : ι → ℝ) (A a s : ℝ) :
    ceil D μ (lineBase L a s) = -∑ i ∈ D.failed, D.n i * (1 + log (μ i)) + exp (a - A) * expPart D L μ A s := by
  have hg : ∀ z, L.g z = exp z := by rcases hL with rfl | rfl <;> exact fun _ => rfl
  have hG : ∀ z, L.G z = exp z := by rcases hL with rfl | rfl <;> exact fun _ => rfl
  have e : ∀ y : ℝ, exp (a + s * y) = exp (a - A) * exp (A + s * y) := fun y => by rw [← exp_add]; congr 1; ring
  simp only [ceil, expPart, lineBase, hg, hG, e]
  rw [mul_sub, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_neg_distrib, ← add_sub_assoc, ← Finset.sum_add_distrib]
  congr 1
  · exact Finset.sum_congr rfl fun i _ => by ring
  · exact Finset.sum_congr rfl fun i _ => by ring

/-- **Theorem A8 (2)** of additive_distributional.rst, for a Weibull and a Gumbel. If the ceiling without its constant is below 0 at `a = A`, then for all `a` from `A` on
it is no higher than at `A`, and it goes to minus infinity with `a`. -/
theorem additive_ceiling_right_exp {L : Law} (hL : L = .weibull ∨ L = .gumbel) (D : AddData ι p) {μ : ι → ℝ} {A s : ℝ} (h : expPart D L μ A s < 0) :
    (∀ a, A ≤ a → ceil D μ (lineBase L a s) ≤ ceil D μ (lineBase L A s)) ∧ Tendsto (fun a => ceil D μ (lineBase L a s)) atTop atBot := by
  constructor
  · intro a ha
    rw [ceil_exp hL D μ A a s, ceil_exp hL D μ A A s, sub_self, exp_zero]
    nlinarith [one_le_exp (sub_nonneg.2 ha)]
  · have h1 : Tendsto (fun a : ℝ => exp (a - A) * expPart D L μ A s) atTop atBot :=
      (tendsto_exp_atTop.comp (tendsto_atTop_add_const_right _ (-A) tendsto_id)).atTop_mul_const_of_neg h
    exact (tendsto_atBot_add_const_left _ _ h1).congr fun a => (ceil_exp hL D μ A a s).symm

/-- The slope of `g`, and the page's bound for it: 1 for the normal law, and `min (1 / 4) (e ^ (-z⁺))` for the logistic. -/
noncomputable def slopeCap : Law → ℝ → ℝ
  | .logNormal, _ | .normal, _ => 1
  | _, z => min (1 / 4) (exp (-max z 0))

lemma slopeCap_anti {L : Law} {x y : ℝ} (h : x ≤ y) : slopeCap L y ≤ slopeCap L x := by
  have h1 : min (1 / 4) (exp (-max y 0)) ≤ min (1 / 4) (exp (-max x 0)) :=
    min_le_min le_rfl (exp_le_exp.2 (neg_le_neg (max_le_max h le_rfl)))
  cases L
  exacts [h1, h1, h1, h1, le_rfl, le_rfl]

lemma g_slope {L : Law} (h1 : L ≠ .weibull) (h2 : L ≠ .gumbel) (z : ℝ) : ∃ g', HasDerivAt L.g g' z ∧ 0 ≤ g' ∧ g' ≤ slopeCap L z := by
  have hl : ∃ g', HasDerivAt (fun z => exp z / (1 + exp z)) g' z ∧ 0 ≤ g' ∧ g' ≤ min (1 / 4) (exp (-max z 0)) := by
    have hp : 0 < 1 + exp z := by positivity
    have he := exp_pos z
    refine ⟨exp z / (1 + exp z) ^ 2, ((hasDerivAt_exp z).div ((hasDerivAt_exp z).const_add 1) hp.ne').congr_deriv (by ring), by positivity, le_min ?_ ?_⟩
    · rw [div_le_iff₀ (by positivity)]; nlinarith [sq_nonneg (exp z - 1)]
    · rw [div_le_iff₀ (by positivity)]
      rcases le_total z 0 with hz | hz
      · rw [max_eq_right hz, neg_zero, exp_zero]; nlinarith
      · rw [max_eq_left hz]
        have : exp (-z) * exp z = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
        have := exp_pos (-z)
        have e : exp (-z) * (1 + exp z) ^ 2 = exp (-z) + 2 * (exp (-z) * exp z) + (exp (-z) * exp z) * exp z := by ring
        rw [e]; nlinarith
  have hn : ∃ g', HasDerivAt hazN g' z ∧ 0 ≤ g' ∧ g' ≤ 1 := ⟨_, hasDeriv_hazN z, (hazN_slope z).1.le, (hazN_slope z).2.le⟩
  cases L
  exacts [absurd rfl h1, absurd rfl h2, hl, hl, hn, hn]

/-- **Theorem A8 (3)** of additive_distributional.rst, for the LogLogistic, the Logistic, the LogNormal and the Normal. If at the least `z` over a range of `s` a bound for the slope of
the hazards' part is below the slope of the cumulative hazards' part, then from `A` on the ceiling falls with `a`, at no less than a rate that is the same for the whole range. -/
theorem additive_ceiling_right {L : Law} (hL1 : L ≠ .weibull) (hL2 : L ≠ .gumbel) {D : AddData ι p} (hD : D.Legal) {μ : ι → ℝ} (hμ : ∀ i ∈ D.failed, 0 < μ i)
    {s1 s2 A : ℝ} (hs1 : 0 ≤ s1)
    (h : ∑ i ∈ D.failed, D.n i * μ i * L.J (D.x i) * s2 * slopeCap L (low L A s1 s2 (D.x i)) < ∑ i, D.n i * L.g (low L A s1 s2 (D.x i))) :
    ∃ ρ > 0, ∀ s, s1 ≤ s → s ≤ s2 → ∀ a b, A ≤ a → a ≤ b → ceil D μ (lineBase L b s) ≤ ceil D μ (lineBase L a s) - ρ * (b - a) := by
  refine ⟨_, sub_pos.2 h, fun s h1 h2 a b ha hab => ?_⟩
  set ρ := ∑ i, D.n i * L.g (low L A s1 s2 (D.x i)) - ∑ i ∈ D.failed, D.n i * μ i * L.J (D.x i) * s2 * slopeCap L (low L A s1 s2 (D.x i)) with hρ
  choose g' hg' h0 hcap using g_slope hL1 hL2
  have hs0 : 0 ≤ s := hs1.trans h1
  -- the slope of the ceiling in `a`
  have hd : ∀ c, HasDerivAt (fun c => ceil D μ (lineBase L c s))
      (∑ i ∈ D.failed, D.n i * (μ i * (s * g' (c + s * L.y (D.x i)) * L.J (D.x i))) - ∑ i, D.n i * L.g (c + s * L.y (D.x i))) c := by
    intro c
    have hin : ∀ i, HasDerivAt (fun c => c + s * L.y (D.x i)) 1 c := fun i => (hasDerivAt_id c).add_const _
    refine HasDerivAt.sub (HasDerivAt.fun_sum fun i _ => ?_) (HasDerivAt.fun_sum fun i _ => ?_)
    · have := ((hg' (c + s * L.y (D.x i))).comp c (hin i))
      rw [mul_one] at this
      exact (((((this.const_mul s).mul_const (L.J (D.x i))).const_mul (μ i)).sub_const 1).sub_const (log (μ i))).const_mul (D.n i)
    · have := ((L.hasDeriv_G (c + s * L.y (D.x i))).comp c (hin i))
      rw [mul_one] at this
      exact this.const_mul (D.n i)
  have hle : ∀ c, A ≤ c → ∑ i ∈ D.failed, D.n i * (μ i * (s * g' (c + s * L.y (D.x i)) * L.J (D.x i))) - ∑ i, D.n i * L.g (c + s * L.y (D.x i)) ≤ -ρ := by
    intro c hc
    have hz : ∀ i, low L A s1 s2 (D.x i) ≤ c + s * L.y (D.x i) := fun i =>
      (show low L A s1 s2 (D.x i) ≤ low L c s1 s2 (D.x i) by unfold low; linarith).trans (low_high L _ h1 h2).1
    have a1 : ∑ i ∈ D.failed, D.n i * (μ i * (s * g' (c + s * L.y (D.x i)) * L.J (D.x i))) ≤
        ∑ i ∈ D.failed, D.n i * μ i * L.J (D.x i) * s2 * slopeCap L (low L A s1 s2 (D.x i)) := by
      refine Finset.sum_le_sum fun i hi => ?_
      have b1 : g' (c + s * L.y (D.x i)) ≤ slopeCap L (low L A s1 s2 (D.x i)) := (hcap _).trans (slopeCap_anti (hz i))
      have b2 : s * g' (c + s * L.y (D.x i)) ≤ s2 * slopeCap L (low L A s1 s2 (D.x i)) := mul_le_mul h2 b1 (h0 _) (hs0.trans h2)
      have b3 : 0 ≤ D.n i * μ i * L.J (D.x i) := mul_nonneg (mul_nonneg (hD.n_pos i).le (hμ i hi).le) (L.J_pos (hD.x_pos i)).le
      have := mul_le_mul_of_nonneg_left b2 b3
      linarith
    have a2 : ∑ i, D.n i * L.g (low L A s1 s2 (D.x i)) ≤ ∑ i, D.n i * L.g (c + s * L.y (D.x i)) :=
      Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (L.g_mono.monotone (hz i)) (hD.n_pos i).le
    rw [hρ]; linarith
  rcases hab.eq_or_lt with rfl | hab
  · simp
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope _ _ hab (fun y _ => (hd y).continuousAt.continuousWithinAt) fun y _ => hd y
  rw [eq_div_iff (by linarith)] at e
  have := mul_le_mul_of_nonneg_right (hle c (ha.trans hc.1.le)) (sub_nonneg.2 hab.le)
  linarith

/-! ## Far to the right, for a range of `s` at once -/

/-- What the code checks of a strip `s1 ≤ s ≤ s2` at the place `A`: the condition of Theorem A8 (2) or (3). -/
def RightHolds (D : AddData ι p) (L : Law) (μ : ι → ℝ) (A s1 s2 : ℝ) : Prop :=
  ((L = .weibull ∨ L = .gumbel) ∧ ∀ s, s1 ≤ s → s ≤ s2 → expPart D L μ A s < 0) ∨
    (L ≠ .weibull ∧ L ≠ .gumbel ∧
      ∑ i ∈ D.failed, D.n i * μ i * L.J (D.x i) * s2 * slopeCap L (low L A s1 s2 (D.x i)) < ∑ i, D.n i * L.g (low L A s1 s2 (D.x i)))

lemma lineBase_continuous (L : Law) (x : ℝ) : Continuous (fun q : ℝ × ℝ => (lineBase L q.1 q.2).haz x) ∧ Continuous fun q : ℝ × ℝ => (lineBase L q.1 q.2).cum x := by
  have h1 : Continuous fun q : ℝ × ℝ => q.1 + q.2 * L.y x := by fun_prop
  exact ⟨(continuous_snd.mul (L.continuous_g.comp h1)).mul continuous_const, L.continuous_G.comp h1⟩

lemma ceil_continuous (D : AddData ι p) (L : Law) (μ : ι → ℝ) : Continuous fun q : ℝ × ℝ => ceil D μ (lineBase L q.1 q.2) := by
  unfold ceil
  refine Continuous.sub (continuous_finsetSum _ fun i _ => ?_) (continuous_finsetSum _ fun i _ => (lineBase_continuous L _).2.const_mul _)
  exact ((((lineBase_continuous L (D.x i)).1.const_mul (μ i)).sub continuous_const).sub continuous_const).const_mul _

/-- Then the ceiling goes to minus infinity with `a`, for the whole strip at once. -/
lemma right_falls {L : Law} {D : AddData ι p} (hD : D.Legal) {μ : ι → ℝ} (hμ : ∀ i ∈ D.failed, 0 < μ i) {A s1 s2 : ℝ} (hs1 : 0 ≤ s1) (h : RightHolds D L μ A s1 s2) (M : ℝ) :
    ∃ A', ∀ s, s1 ≤ s → s ≤ s2 → ∀ a, A' ≤ a → ceil D μ (lineBase L a s) ≤ M := by
  rcases le_or_gt s1 s2 with h12 | h12
  swap
  · exact ⟨0, fun s a1 a2 => absurd (a1.trans a2) (not_le.2 h12)⟩
  have hne : (Icc s1 s2).Nonempty := nonempty_Icc.2 h12
  rcases h with ⟨hL, h⟩ | ⟨hL1, hL2, h⟩
  · have hc : ContinuousOn (fun s => expPart D L μ A s) (Icc s1 s2) := by
      have : (fun s => expPart D L μ A s) = fun s => ceil D μ (lineBase L A s) + ∑ i ∈ D.failed, D.n i * (1 + log (μ i)) := by
        funext s; rw [ceil_exp hL D μ A A s, sub_self, exp_zero]; ring
      rw [this]
      exact (((ceil_continuous D L μ).comp (Continuous.prodMk_right A)).add continuous_const).continuousOn
    obtain ⟨s0, hs0, hmax⟩ := isCompact_Icc.exists_isMaxOn hne hc
    have hneg := h s0 hs0.1 hs0.2
    have h1 : Tendsto (fun a : ℝ => -∑ i ∈ D.failed, D.n i * (1 + log (μ i)) + exp (a - A) * expPart D L μ A s0) atTop atBot :=
      tendsto_atBot_add_const_left _ _ ((tendsto_exp_atTop.comp (tendsto_atTop_add_const_right _ (-A) tendsto_id)).atTop_mul_const_of_neg hneg)
    obtain ⟨A', hA'⟩ := eventually_atTop.1 (h1.eventually_le_atBot M)
    refine ⟨A', fun s a1 a2 a ha => ?_⟩
    have h2 : expPart D L μ A s ≤ expPart D L μ A s0 := hmax ⟨a1, a2⟩
    rw [ceil_exp hL D μ A a s]
    linarith [hA' a ha, mul_le_mul_of_nonneg_left h2 (exp_pos (a - A)).le]
  · obtain ⟨ρ, hρ, hfall⟩ := additive_ceiling_right hL1 hL2 hD hμ hs1 h
    obtain ⟨s0, -, hmax⟩ := isCompact_Icc.exists_isMaxOn hne (((ceil_continuous D L μ).comp (Continuous.prodMk_right A)).continuousOn (s := Icc s1 s2))
    refine ⟨A + max 0 ((ceil D μ (lineBase L A s0) - M) / ρ), fun s a1 a2 a ha => ?_⟩
    have h1 := hfall s a1 a2 A a le_rfl (by linarith [le_max_left 0 ((ceil D μ (lineBase L A s0) - M) / ρ)])
    have h2 : ceil D μ (lineBase L A s) ≤ ceil D μ (lineBase L A s0) := hmax ⟨a1, a2⟩
    have h3 : (ceil D μ (lineBase L A s0) - M) / ρ ≤ a - A := by linarith [le_max_right 0 ((ceil D μ (lineBase L A s0) - M) / ρ)]
    rw [div_le_iff₀ hρ] at h3
    linarith

end Surpyval.AdditiveCeilingFar

#print axioms Surpyval.AdditiveCeilingFar.additive_ceiling_left
#print axioms Surpyval.AdditiveCeilingFar.additive_ceiling_right_exp
#print axioms Surpyval.AdditiveCeilingFar.additive_ceiling_right
#print axioms Surpyval.AdditiveCeilingFar.right_falls
