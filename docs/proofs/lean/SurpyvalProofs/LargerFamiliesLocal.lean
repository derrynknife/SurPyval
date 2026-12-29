import Mathlib

/-!
A function of one variable that is concave next to every point is concave; and so one that is concave next to every point when a little
of a strictly concave function is added.
-/

open Real Set Filter Topology

namespace Surpyval.LargerFamiliesLocal

/-- What is meant by "strictly concave next to `x`" within `S`. -/
def Next (S : Set ℝ) (f : ℝ → ℝ) (x : ℝ) : Prop := ∃ d > 0, StrictConcaveOn ℝ (S ∩ Icc (x - d) (x + d)) f

/-- A function that is strictly concave next to every point of an interval, and not below 0 at its ends, is not below 0. -/
lemma nonneg_between {f : ℝ → ℝ} {a b : ℝ} (hab : a < b) (h : ∀ x ∈ Icc a b, Next (Icc a b) f x) (ha : 0 ≤ f a) (hb : 0 ≤ f b) :
    ∀ x ∈ Icc a b, 0 ≤ f x := by
  by_contra! hneg
  obtain ⟨x₀, hx₀, hf₀⟩ := hneg
  -- it has a least value
  have lsc : LowerSemicontinuousOn f (Icc a b) := by
    intro x hx y hy
    obtain ⟨d, hd, hc⟩ := h x hx
    -- on each side a chord from `x`
    have side : ∀ e, e ∈ Icc a b ∩ Icc (x - d) (x + d) → e ≠ x → ∀ᶠ z in 𝓝 x, z ∈ uIcc x e → y < f z := by
      intro e he hne
      have hd0 : e - x ≠ 0 := sub_ne_zero.2 hne
      have ht : Tendsto (fun z => (1 - (z - x) / (e - x)) * f x + (z - x) / (e - x) * f e) (𝓝 x)
          (𝓝 ((1 - (x - x) / (e - x)) * f x + (x - x) / (e - x) * f e)) :=
        (show Continuous fun z => (1 - (z - x) / (e - x)) * f x + (z - x) / (e - x) * f e by fun_prop).tendsto x
      simp only [sub_self, zero_div, sub_zero, one_mul, zero_mul, add_zero] at ht
      filter_upwards [ht.eventually (lt_mem_nhds hy)] with z hz hzu
      have hθ : 0 ≤ (z - x) / (e - x) ∧ (z - x) / (e - x) ≤ 1 := by
        rcases lt_or_gt_of_ne hne with hlt | hgt
        · rw [uIcc_of_ge hlt.le] at hzu
          exact ⟨div_nonneg_of_nonpos (by linarith [hzu.2]) (by linarith), (div_le_one_of_neg (by linarith)).2 (by linarith [hzu.1])⟩
        · rw [uIcc_of_le hgt.le] at hzu
          exact ⟨div_nonneg (by linarith [hzu.1]) (by linarith), (div_le_one (by linarith)).2 (by linarith [hzu.2])⟩
      have := hc.concaveOn.2 (x := x) (y := e) ⟨hx, by constructor <;> linarith⟩ he (sub_nonneg.2 hθ.2) hθ.1 (by ring)
      simp only [smul_eq_mul] at this
      have e1 : (1 - (z - x) / (e - x)) * x + (z - x) / (e - x) * e = z := by field_simp; ring
      rw [e1] at this
      linarith
    rw [eventually_nhdsWithin_iff]
    have right : ∀ᶠ z in 𝓝 x, z ∈ Icc a b → x ≤ z → y < f z := by
      rcases hx.2.eq_or_lt with he | hlt
      · filter_upwards with z hz hxz
        have : z = x := le_antisymm (he ▸ hz.2) hxz
        rw [this]; exact hy
      · have hme : min b (x + d) ∈ Icc a b ∩ Icc (x - d) (x + d) :=
          ⟨⟨le_min hab.le (by linarith [hx.1]), min_le_left _ _⟩, le_min (by linarith) (by linarith), min_le_right _ _⟩
        have hgt : x < min b (x + d) := lt_min hlt (by linarith)
        filter_upwards [side _ hme hgt.ne', Iio_mem_nhds hgt] with z hz hzl _ hxz
        exact hz (by rw [uIcc_of_le hgt.le]; exact ⟨hxz, (mem_Iio.1 hzl).le⟩)
    have left : ∀ᶠ z in 𝓝 x, z ∈ Icc a b → z ≤ x → y < f z := by
      rcases hx.1.eq_or_lt with he | hlt
      · filter_upwards with z hz hxz
        have : z = x := le_antisymm hxz (he ▸ hz.1)
        rw [this]; exact hy
      · have hme : max a (x - d) ∈ Icc a b ∩ Icc (x - d) (x + d) :=
          ⟨⟨le_max_left _ _, max_le hab.le (by linarith [hx.2])⟩, le_max_right _ _, max_le (by linarith) (by linarith)⟩
        have hgt : max a (x - d) < x := max_lt hlt (by linarith)
        filter_upwards [side _ hme hgt.ne, Ioi_mem_nhds hgt] with z hz hzl _ hxz
        exact hz (by rw [uIcc_of_ge hgt.le]; exact ⟨(mem_Ioi.1 hzl).le, hxz⟩)
    filter_upwards [right, left] with z h1 h2 hz
    rcases le_total x z with h | h
    · exact h1 hz h
    · exact h2 hz h
  obtain ⟨c, hc, hmin⟩ := lsc.exists_isMinOn ⟨x₀, hx₀⟩ isCompact_Icc
  have hcneg : f c < 0 := (hmin hx₀).trans_lt hf₀
  have hca : a < c := lt_of_le_of_ne hc.1 fun h => by rw [← h] at hcneg; linarith
  have hcb : c < b := lt_of_le_of_ne hc.2 fun h => by rw [h] at hcneg; linarith
  -- which is not strictly concave next to that place
  obtain ⟨d, hd, hs⟩ := h c hc
  set e := min d (min (c - a) (b - c)) with he
  have he0 : 0 < e := lt_min hd (lt_min (by linarith) (by linarith))
  have e1 : e ≤ d := min_le_left _ _
  have e2 : e ≤ c - a := (min_le_right _ _).trans (min_le_left _ _)
  have e3 : e ≤ b - c := (min_le_right _ _).trans (min_le_right _ _)
  have m1 : c - e ∈ Icc a b := ⟨by linarith, by linarith⟩
  have m2 : c + e ∈ Icc a b := ⟨by linarith, by linarith⟩
  have := hs.2 (x := c - e) (y := c + e) ⟨m1, by constructor <;> linarith⟩ ⟨m2, by constructor <;> linarith⟩ (by linarith)
    (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at this
  have e4 : 1 / 2 * (c - e) + 1 / 2 * (c + e) = c := by ring
  rw [e4] at this
  have h1 := hmin m1
  have h2 := hmin m2
  simp only [mem_ofPred_eq] at h1 h2
  linarith

/-- Strictly concave next to every point of a convex set: concave. -/
theorem concave_of_next {S : Set ℝ} (hS : Convex ℝ S) {f : ℝ → ℝ} (h : ∀ x ∈ S, Next S f x) : ConcaveOn ℝ S f := by
  refine LinearOrder.concaveOn_of_lt hS fun b hb a ha hab t s ht hs hts => ?_
  have hst : s + t = 1 := by linarith
  rw [add_comm (t • f b), add_comm (t • b)]
  have hsub : Icc a b ⊆ S := hS.ordConnected.out ha hb
  -- less the line through the ends
  set g : ℝ → ℝ := fun x => f x + (-(f a) + (f b - f a) / (b - a) * a + -((f b - f a) / (b - a)) * x) with hg
  have hd : b - a ≠ 0 := by linarith
  have ga : g a = 0 := by simp only [hg]; ring
  have gb : g b = 0 := by simp only [hg]; field_simp; ring
  have hn : ∀ x ∈ Icc a b, Next (Icc a b) g x := by
    intro x hx
    obtain ⟨d, hd, hc⟩ := h x (hsub hx)
    refine ⟨d, hd, ?_⟩
    have h1 := hc.subset (inter_subset_inter_left _ hsub) ((convex_Icc a b).inter (convex_Icc _ _))
    refine h1.add_concaveOn ⟨h1.1, fun u _ v _ α β _ _ hαβ => le_of_eq ?_⟩
    simp only [smul_eq_mul]
    linear_combination (-(f a) + (f b - f a) / (b - a) * a) * hαβ
  have hm : s • a + t • b ∈ Icc a b := convex_Icc a b (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le) hs.le ht.le hst
  have := nonneg_between hab hn ga.ge gb.ge _ hm
  simp only [hg, smul_eq_mul] at this ⊢
  have e : (f b - f a) / (b - a) * a + -((f b - f a) / (b - a)) * (s * a + t * b) = -(t * (f b - f a)) := by
    obtain rfl : s = 1 - t := by linarith
    field_simp; ring
  obtain rfl : s = 1 - t := by linarith
  linarith

end Surpyval.LargerFamiliesLocal

#print axioms Surpyval.LargerFamiliesLocal.concave_of_next
