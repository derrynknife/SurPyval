import SurpyvalProofs.CopulasOrderFamilies
import SurpyvalProofs.CopulasGaussTouch
import SurpyvalProofs.CopulasAMH

/-!
# Lemma 7 for two series: the Gaussian, the AMH, and the four corners

`docs/proofs/copulas.rst`, Lemma 7. The page takes Plackett's slope of the Gaussian `C` in `ρ`. Here
the difference of two chances of `Y ≤ b` given `X = x`, at two values of `ρ`, changes its sign once, and
its mean over all `x` is 0, so its integral up to any `a` is not below 0.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasGauss

lemma spread_order {r s : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (hs : s ∈ Ioo (-1 : ℝ) 1) (h : r < s) :
    r * spread s < s * spread r := by
  have p := spread_pos hr
  have q := spread_pos hs
  rcases le_or_gt 0 r with h0 | h0
  · have : spread s ≤ spread r := Real.sqrt_le_sqrt (by nlinarith)
    nlinarith
  · rcases le_or_gt 0 s with h1 | h1
    · nlinarith [mul_pos_of_neg_of_neg h0 (neg_neg_of_pos q), mul_nonneg h1 p.le]
    · have : spread r ≤ spread s := Real.sqrt_le_sqrt (by nlinarith)
      nlinarith

lemma cond_below (r x b : ℝ) : cond r x ⊥ b = area ((b - r * x) / spread r) / allArea := by
  simp [cond, normalChance]

/-- The two parts of a series together are all of it. -/
lemma parts {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a : ℝ) {c d : EReal} (h : c < d) :
    like r (.range ⊥ a) (.range c d) + like r (.range a ⊤) (.range c d)
      = like r (.range ⊥ ⊤) (.range c d) := by
  simp only [like]
  rw [← add_div, ← integral_add (under_integrable hr _ _ _ _ h) (under_integrable hr _ _ _ _ h)]
  congr 1
  refine integral_congr_ae ?_
  have ae : ∀ᵐ x : ℝ, x ≠ a := by simp [ae_iff, measure_singleton]
  filter_upwards [ae] with x hx
  rcases lt_or_gt_of_ne hx with k | k
  · simp [inside, k, not_lt.mpr k.le]
  · simp [inside, k, not_lt.mpr k.le]

/-- What one series says alone does not move with `ρ`. -/
lemma alone {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {c d : EReal} (h : c < d) :
    like r (.range ⊥ ⊤) (.range c d) = (∫ x, inside c d x * bell x) / allArea := by
  rw [ranges_symm hr bot_lt_top h]
  simp only [like, cond, normalChance_all, mul_one]

/-- The chance that both are below their scores. -/
noncomputable def below (r a b : ℝ) : ℝ := like r (.range ⊥ a) (.range ⊥ b)

/-- **Lemma 7** of copulas.rst for the Gaussian of two series: the chance that both are below does not
fall as `ρ` grows. -/
theorem gauss_below (a b : ℝ) : MonotoneOn (fun r => below r a b) (Ioo (-1) 1) := by
  intro r hr s hs hrs
  rcases hrs.eq_or_lt with rfl | hrs
  · exact le_rfl
  have p := spread_pos hr
  have q := spread_pos hs
  have A := allArea_pos
  have ord := spread_order hr hs hrs
  have ib := EReal.bot_lt_coe b
  set F : ℝ → ℝ := fun x => bell x * (cond s x ⊥ b - cond r x ⊥ b) with hF
  have int : ∀ c d : EReal, Integrable fun x => inside c d x * F x := fun c d => by
    refine ((under_integrable hs c d ⊥ b ib).sub (under_integrable hr c d ⊥ b ib)).congr
      (Eventually.of_forall fun x => ?_)
    simp only [Pi.sub_apply, hF]; ring
  have eq : ∀ c d : EReal, like s (.range c d) (.range ⊥ b) - like r (.range c d) (.range ⊥ b)
      = (∫ x, inside c d x * F x) / allArea := fun c d => by
    simp only [like]
    rw [← sub_div, ← integral_sub (under_integrable hs c d ⊥ b ib) (under_integrable hr c d ⊥ b ib)]
    congr 2; funext x; simp only [hF]; ring
  -- one change of sign
  set x0 := b * (spread r - spread s) / (s * spread r - r * spread s) with hx0
  have den : 0 < s * spread r - r * spread s := by linarith
  have low : ∀ x ≤ x0, 0 ≤ F x := fun x hx => by
    refine mul_nonneg (bell_pos x).le (sub_nonneg.mpr ?_)
    rw [cond_below, cond_below]
    refine div_le_div_of_nonneg_right (area_mono ?_) A.le
    rw [div_le_div_iff₀ p q]
    rw [hx0, le_div_iff₀ den] at hx; linarith
  have high : ∀ x ≥ x0, F x ≤ 0 := fun x hx => by
    refine mul_nonpos_of_nonneg_of_nonpos (bell_pos x).le (sub_nonpos.mpr ?_)
    rw [cond_below, cond_below]
    refine div_le_div_of_nonneg_right (area_mono ?_) A.le
    rw [div_le_div_iff₀ q p]
    rw [hx0, ge_iff_le, div_le_iff₀ den] at hx; linarith
  rw [← sub_nonneg]
  change 0 ≤ like s (.range ⊥ a) (.range ⊥ b) - like r (.range ⊥ a) (.range ⊥ b)
  rcases le_or_gt a x0 with k | k
  · rw [eq]
    refine div_nonneg (integral_nonneg fun x => ?_) A.le
    simp only [inside]
    split_ifs with i
    · rw [one_mul]; exact low x ((EReal.coe_lt_coe_iff.mp i.2).le.trans k)
    · simp
  · have e1 := parts hs a ib
    have e2 := parts hr a ib
    rw [alone hs ib] at e1
    rw [alone hr ib] at e2
    have e3 := eq a ⊤
    have : (∫ x, inside a ⊤ x * F x) / allArea ≤ 0 := by
      refine div_nonpos_of_nonpos_of_nonneg (integral_nonpos fun x => ?_) A.le
      simp only [inside]
      split_ifs with i
      · rw [one_mul]; exact high x (k.le.trans (EReal.coe_lt_coe_iff.mp i.1).le)
      · simp
    linarith

/-- The first below `a`, the second above `b`: the rest of the first. -/
lemma below_above {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b : ℝ) :
    like r (.range ⊥ a) (.range b ⊤) = (∫ x, inside ⊥ a x * bell x) / allArea - below r a b := by
  have ia := EReal.bot_lt_coe a
  have e := parts hr b ia
  rw [alone hr ia, ranges_symm hr (EReal.bot_lt_coe b) ia, ranges_symm hr (EReal.coe_lt_top b) ia] at e
  simp only [below]; linarith

lemma above_above {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a b : ℝ) :
    like r (.range a ⊤) (.range b ⊤) = (∫ x, inside b ⊤ x * bell x) / allArea
      - (∫ x, inside ⊥ a x * bell x) / allArea + below r a b := by
  have ib := EReal.coe_lt_top b
  have e := parts hr a ib
  rw [alone hr ib, below_above hr] at e
  linarith

/-- The chance that the first is below and the second above does not rise. -/
theorem gauss_below_above (a b : ℝ) :
    AntitoneOn (fun r => like r (.range ⊥ a) (.range b ⊤)) (Ioo (-1) 1) := by
  intro r hr s hs h
  have := gauss_below a b hr hs h
  simp only [below_above hr, below_above hs] at this ⊢; linarith

/-- **Lemma 7** for the Gaussian of two series: nor does the chance that both are above fall. -/
theorem gauss_above (a b : ℝ) :
    MonotoneOn (fun r => like r (.range a ⊤) (.range b ⊤)) (Ioo (-1) 1) := by
  intro r hr s hs h
  have := gauss_below a b hr hs h
  simp only [above_above hr, above_above hs] at this ⊢; linarith

end Surpyval.CopulasGauss

/-! ## The AMH -/

namespace Surpyval.CopulasAMH

/-- **Lemma 7** of copulas.rst for the AMH: `C` does not fall. -/
theorem amh_below {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    MonotoneOn (fun t => like t (.range 0 u) (.range 0 v)) (Icc (-1) 1) := by
  intro s hs t ht h
  have e : ∀ t, like t (.range 0 u) (.range 0 v) = cop t u v := fun t => by simp [like, cop]
  simp only [e, cop]
  have p := mul_nonneg (sub_nonneg.mpr hu.2.le) (sub_nonneg.mpr hv.2.le)
  have b : 0 < 1 - t * (1 - u) * (1 - v) := 
    base_pos ht ⟨hu.1.le, hu.2.le⟩ ⟨hv.1.le, hv.2.le⟩ (Or.inl hu.1)
  exact div_le_div_of_nonneg_left (mul_nonneg hu.1.le hv.1.le) b (by nlinarith)

/-- **Lemma 7** for the AMH: `1 - u - v + C` does not fall. -/
theorem amh_above {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    MonotoneOn (fun t => like t (.range u 1) (.range v 1)) (Icc (-1) 1) := by
  intro s hs t ht h
  have e : ∀ t, like t (.range u 1) (.range v 1) = 1 - u - v + like t (.range 0 u) (.range 0 v) :=
    fun t => by simp [like, cop]; ring
  have := amh_below hu hv hs ht h
  simp only [e] at this ⊢; linarith

end Surpyval.CopulasAMH

/-! ## The four corners of the square, for the families -/

namespace Surpyval.CopulasOrder

open CopulasRows

/-- The chance that the first is below `u` and the second above `v`. -/
lemma like_corner {G : Gen} (hG : G.Good) {u v : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    G.like ⟨[], [(0, u), (v, 1)]⟩ = u - G.like (allBelow [u, v]) := by
  rw [like_below]
  simp [Gen.like, rng, hv.1.ne', hG.falls.one, hG.inv u ⟨hu.1, hu.2.le⟩]

/-- `u - C(u, v)` does not rise, where Lemma 7 holds. -/
theorem corner_falls {G : ℝ → Gen} {t0 : ℝ} (good : ∀ θ ∈ Ici t0, (G θ).Good) (H : Rises G t0) {u v : ℝ}
    (hu : u ∈ Ioo (0 : ℝ) 1) (hv : v ∈ Ioo (0 : ℝ) 1) :
    AntitoneOn (fun θ => (G θ).like ⟨[], [(0, u), (v, 1)]⟩) (Ici t0) := by
  intro s hs t ht h
  have := (H [u, v] (by simp only [List.mem_cons, List.not_mem_nil, or_false]; rintro x (rfl | rfl) <;>
    assumption)).1 hs ht h
  simp only [like_corner (good s hs) hu hv, like_corner (good t ht) hu hv] at this ⊢; linarith

end Surpyval.CopulasOrder

#print axioms Surpyval.CopulasGauss.gauss_below
#print axioms Surpyval.CopulasGauss.gauss_above
#print axioms Surpyval.CopulasAMH.amh_below
#print axioms Surpyval.CopulasAMH.amh_above
#print axioms Surpyval.CopulasOrder.corner_falls
