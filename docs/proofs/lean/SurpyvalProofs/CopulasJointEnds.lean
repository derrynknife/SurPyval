import SurpyvalProofs.CopulasJointBest

/-!
# Step 5 of Theorem 14, and the theorem for any copula with the bounds

`docs/proofs/copulas.rst`, Theorem 14.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw
open CopulasGauss (Score)

variable {L : Law} {d E : ℝ → ℝ → ℝ} {I : Type*} [Fintype I]

/-- The rows seen in both series. -/
noncomputable def bothRows (one two : I → Score) : Finset I :=
  open Classical in Finset.univ.filter fun i => SeenBoth (one i) (two i)

/-- The weight of the rows seen in one series only, of which it is `q`. -/
noncomputable def soleWeight (one two q : I → Score) (n : I → ℝ) : ℝ :=
  open Classical in ∑ i, if ¬SeenBoth (one i) (two i) ∧ ∃ y, q i = .at y then n i else 0

lemma soleWeight_nonneg {one two q : I → Score} {n : I → ℝ} (hn : ∀ i, 0 < n i) :
    0 ≤ soleWeight one two q n := by
  unfold soleWeight
  exact Finset.sum_nonneg fun i _ => by split_ifs; exacts [(hn i).le, le_rfl]

/-! ## Row by row -/

/-- All rows from above: those seen in both series one by one, and of the others the scales only. -/
lemma Joint.above (J : Joint L d E) {one two : I → Score} (h1 : ∀ i, (one i).Legal) (h2 : ∀ i, (two i).Legal)
    {n : I → ℝ} (hn : ∀ i, 0 < n i) : ∃ C, ∃ k > 0, ∀ p ∈ J.Dom, J.ell one two n p
      ≤ C + ∑ i ∈ bothRows one two, n i * (log (1 + J.far p.2.2.2.2)
          - k * J.far p.2.2.2.2 * d ((spot (one i) - p.1) / p.2.1) ((spot (two i) - p.2.2.1) / p.2.2.2.1)
          + log (weightOf L E ((spot (one i) - p.1) / p.2.1) ((spot (two i) - p.2.2.1) / p.2.2.2.1)))
        - (∑ i ∈ bothRows one two, n i) * (log p.2.1 + log p.2.2.2.1)
        - soleWeight one two one n * log p.2.1 - soleWeight one two two n * log p.2.2.2.1 := by
  classical
  obtain ⟨C, k, k0, hb⟩ := J.bound
  obtain ⟨A, B, A0, B0, hA⟩ := L.density_tails
  have top : ∀ z, log (L.φ z) ≤ |log A| := fun z => by
    have := log_le_log (L.φ_pos z) (hA z)
    rw [log_mul A0.ne' (exp_ne_zero _), log_exp] at this
    nlinarith [le_abs_self (log A), mul_nonneg B0.le (abs_nonneg z)]
  refine ⟨∑ i, n i * (|C| + 2 * |log A|), k, k0, fun p hp => ?_⟩
  obtain ⟨s1, s2, tp⟩ := hp
  -- the sums over the rows seen in both as sums over all rows
  have e1 : ∀ f : I → ℝ, ∑ i ∈ bothRows one two, f i = ∑ i, if SeenBoth (one i) (two i) then f i else 0 :=
    fun f => by rw [bothRows, Finset.sum_filter]
  rw [e1, e1, soleWeight, soleWeight, Finset.sum_mul, Finset.sum_mul, Finset.sum_mul,
    ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have hi := hn i
  have ps := J.pos _ tp _ _ (put_legal (m := p.1) s1 (h1 i)) (put_legal (m := p.2.2.1) s2 (h2 i))
  have ls := J.le_one _ tp _ _ (put_legal (m := p.1) s1 (h1 i)) (put_legal (m := p.2.2.1) s2 (h2 i))
  have cc := abs_nonneg C
  have aa := abs_nonneg (log A)
  cases e : one i with
  | «at» a => cases f : two i with
    | «at» b =>
      have := hb _ tp ((a - p.1) / p.2.1) ((b - p.2.2.1) / p.2.2.2.1)
      have w : log (weightOf L E ((a - p.1) / p.2.1) ((b - p.2.2.1) / p.2.2.2.1))
          = log (L.φ ((a - p.1) / p.2.1)) + log (L.φ ((b - p.2.2.1) / p.2.2.2.1))
            + E ((a - p.1) / p.2.1) ((b - p.2.2.1) / p.2.2.2.1) := by
        rw [weightOf, log_mul (mul_pos (L.φ_pos _) (L.φ_pos _)).ne' (exp_ne_zero _),
          log_mul (L.φ_pos _).ne' (L.φ_pos _).ne', log_exp]
      have sb : SeenBoth (Score.at a) (Score.at b) := trivial
      have c1 : ¬(¬SeenBoth (Score.at a) (Score.at b) ∧ ∃ y, Score.at a = Score.at y) := fun h => h.1 sb
      have c2 : ¬(¬SeenBoth (Score.at a) (Score.at b) ∧ ∃ y, Score.at b = Score.at y) := fun h => h.1 sb
      rw [ite_eq_left sb, ite_eq_left sb, ite_eq_right c1, ite_eq_right c2]
      simp only [put, ownLog, spot, zero_mul, sub_zero]
      rw [w]
      have key := mul_le_mul_of_nonneg_left this hi.le
      nlinarith [mul_le_mul_of_nonneg_left (le_abs_self C) hi.le, mul_nonneg hi.le aa]
    | range c c' =>
      rw [e, f] at ps ls
      have l0 := log_nonpos ps.le (ls (by simp [put, SeenBoth]))
      have ex : ∃ y, Score.at a = Score.at y := ⟨a, rfl⟩
      have nx : ¬∃ y, Score.range c c' = Score.at y := by rintro ⟨y, hy⟩; exact Score.noConfusion hy
      have sb : ¬SeenBoth (Score.at a) (Score.range c c') := fun h => h
      rw [ite_eq_right sb, ite_eq_right sb, ite_eq_left ⟨sb, ex⟩, ite_eq_right fun h => nx h.2]
      simp only [ownLog, zero_mul, sub_zero, add_zero]
      have t := top ((a - p.1) / p.2.1)
      nlinarith [mul_le_mul_of_nonneg_left t hi.le, mul_le_mul_of_nonneg_left l0 hi.le, mul_nonneg hi.le aa,
        mul_nonneg hi.le cc]
  | range a a' => cases f : two i with
    | «at» b =>
      rw [e, f] at ps ls
      have l0 := log_nonpos ps.le (ls (by simp [put, SeenBoth]))
      have ex : ∃ y, Score.at b = Score.at y := ⟨b, rfl⟩
      have nx : ¬∃ y, Score.range a a' = Score.at y := by rintro ⟨y, hy⟩; exact Score.noConfusion hy
      have sb : ¬SeenBoth (Score.range a a') (Score.at b) := fun h => h
      rw [ite_eq_right sb, ite_eq_right sb, ite_eq_right fun h => nx h.2, ite_eq_left ⟨sb, ex⟩]
      simp only [ownLog, zero_mul, sub_zero, add_zero]
      have t := top ((b - p.2.2.1) / p.2.2.2.1)
      nlinarith [mul_le_mul_of_nonneg_left t hi.le, mul_le_mul_of_nonneg_left l0 hi.le, mul_nonneg hi.le aa,
        mul_nonneg hi.le cc]
    | range c c' =>
      rw [e, f] at ps ls
      have l0 := log_nonpos ps.le (ls (by simp [put, SeenBoth]))
      have n1 : ¬∃ y, Score.range a a' = Score.at y := by rintro ⟨y, hy⟩; exact Score.noConfusion hy
      have n2 : ¬∃ y, Score.range c c' = Score.at y := by rintro ⟨y, hy⟩; exact Score.noConfusion hy
      have sb : ¬SeenBoth (Score.range a a') (Score.range c c') := fun h => h
      rw [ite_eq_right sb, ite_eq_right sb, ite_eq_right fun h => n1 h.2, ite_eq_right fun h => n2 h.2]
      simp only [ownLog, zero_mul, sub_zero, add_zero]
      nlinarith [mul_le_mul_of_nonneg_left l0 hi.le, mul_nonneg hi.le aa, mul_nonneg hi.le cc]

/-! ## The scales stay away from 0 and from infinity -/

/-- `K log (1 / s) - c / s` is as low as one likes for small `s`. -/
lemma small_scale {K c : ℝ} (hK : 0 ≤ K) (hc : 0 < c) (b : ℝ) : ∃ e ∈ Ioc (0 : ℝ) 1, ∀ s ∈ Ioo (0 : ℝ) e,
    K * -log s - c / s < b := by
  set g := c / (2 * (K + 1)) with hg
  have g0 : 0 < g := by positivity
  set D := K * (-1 - log g) with hD
  refine ⟨min 1 (c / (2 * (|D - b| + 1))), ⟨lt_min one_pos (by positivity), min_le_left _ _⟩, fun s hs => ?_⟩
  have s0 := hs.1
  have l : -log s ≤ g / s + (-1 - log g) := by
    have := log_le_sub_one_of_pos (div_pos g0 s0)
    rw [log_div g0.ne' s0.ne'] at this; linarith
  have a := mul_le_mul_of_nonneg_left l hK
  have b1 : K * (g / s) ≤ c / 2 / s := by
    rw [mul_div_assoc']
    refine div_le_div_of_nonneg_right ?_ s0.le
    rw [hg, mul_div_assoc', div_le_div_iff₀ (by positivity) two_pos]; nlinarith
  have big : |D - b| + 1 < c / 2 / s := by
    have := hs.2.trans_le (min_le_right 1 (c / (2 * (|D - b| + 1))))
    rw [lt_div_iff₀ (by positivity)] at this
    rw [lt_div_iff₀ s0]; linarith
  have e : c / s = c / 2 / s + c / 2 / s := by ring
  rw [e]
  have := le_abs_self (D - b)
  nlinarith

lemma lift_scale {s₁ s₂ : ℝ} (h1 : 0 < s₁) (h2 : 0 < s₂) :
    lift (max (1 / s₁) (1 / s₂)) = max 0 (log (min s₁ s₂)) := by
  have : max (1 / s₁) (1 / s₂) = (min s₁ s₂)⁻¹ := by
    rcases le_total s₁ s₂ with h | h
    · rw [min_eq_left h, max_eq_left (one_div_le_one_div_of_le h1 h), one_div]
    · rw [min_eq_right h, max_eq_right (one_div_le_one_div_of_le h2 h), one_div]
  rw [this, lift, log_inv, neg_neg]

/-- The scales in the bound of step 4: with `s` the smaller and `N`, `N₁`, `N₂` the weights, two
bounds. -/
lemma scales {N N₁ N₂ s₁ s₂ : ℝ} (hN : 0 ≤ N) (h1 : 0 ≤ N₁) (h2 : 0 ≤ N₂) (p1 : 0 < s₁) (p2 : 0 < s₂) :
    (min s₁ s₂ ≤ 1 → N * lift (max (1 / s₁) (1 / s₂)) - N * (log s₁ + log s₂) - N₁ * log s₁ - N₂ * log s₂
      ≤ (2 * N + N₁ + N₂) * -log (min s₁ s₂)) ∧
    ∀ e ∈ Ioc (0 : ℝ) 1, e ≤ min s₁ s₂ → N * lift (max (1 / s₁) (1 / s₂)) - N * (log s₁ + log s₂)
      - N₁ * log s₁ - N₂ * log s₂ ≤ (N + N₁ + N₂) * -log e - N * log (max s₁ s₂) := by
  set s := min s₁ s₂ with hs
  have s0 : 0 < s := lt_min p1 p2
  have l1 : log s ≤ log s₁ := log_le_log s0 (min_le_left _ _)
  have l2 : log s ≤ log s₂ := log_le_log s0 (min_le_right _ _)
  have sum : log s₁ + log s₂ = log s + log (max s₁ s₂) := by
    rcases le_total s₁ s₂ with h | h
    · rw [hs, min_eq_left h, max_eq_right h]
    · rw [hs, min_eq_right h, max_eq_left h]; ring
  rw [lift_scale p1 p2, ← hs]
  have a1 := mul_le_mul_of_nonneg_left l1 h1
  have a2 := mul_le_mul_of_nonneg_left l2 h2
  constructor
  · intro le
    have : max 0 (log s) = 0 := max_eq_left (log_nonpos s0.le le)
    rw [this, mul_zero]
    have a3 := mul_le_mul_of_nonneg_left (add_le_add l1 l2) hN
    linarith
  · intro e he hes
    have le := log_le_log he.1 hes
    have e0 := log_nonpos he.1.le he.2
    rw [sum]
    have b1 := mul_le_mul_of_nonneg_left (le.trans l1) h1
    have b2 := mul_le_mul_of_nonneg_left (le.trans l2) h2
    rcases le_total s 1 with h | h
    · rw [max_eq_left (log_nonpos s0.le h), mul_zero]
      have b3 := mul_le_mul_of_nonneg_left le hN
      linarith
    · rw [max_eq_right (log_nonneg h)]
      have b3 := mul_nonneg hN (neg_nonneg.mpr e0)
      linarith

/-- Two rows with different ages in a series keep the places from being all small. -/
lemma spread_out {x : I → ℝ} {n : I → ℝ} (hn : ∀ i, 0 < n i) {B : Finset I} {i j : I} (hi : i ∈ B) (hj : j ∈ B)
    (hij : x i ≠ x j) : ∃ c > 0, ∀ m s : ℝ, 0 < s → c / s ≤ ∑ i ∈ B, n i * |(x i - m) / s| := by
  classical
  refine ⟨min (n i) (n j) * |x i - x j|, mul_pos (lt_min (hn i) (hn j)) (abs_pos.mpr (sub_ne_zero.mpr hij)),
    fun m s hs => ?_⟩
  have ne : i ≠ j := fun h => hij (by rw [h])
  have sub : ({i, j} : Finset I) ⊆ B := by
    intro a ha
    rcases Finset.mem_insert.mp ha with rfl | ha
    · exact hi
    · rw [Finset.mem_singleton.mp ha]; exact hj
  have t := Finset.sum_le_sum_of_subset_of_nonneg (f := fun i => n i * |(x i - m) / s|) sub
    fun a _ _ => mul_nonneg (hn a).le (abs_nonneg _)
  rw [Finset.sum_pair ne] at t
  refine le_trans ?_ t
  have a1 := mul_le_mul_of_nonneg_right (min_le_left (n i) (n j)) (abs_nonneg ((x i - m) / s))
  have a2 := mul_le_mul_of_nonneg_right (min_le_right (n i) (n j)) (abs_nonneg ((x j - m) / s))
  have tri : |x i - x j| / s ≤ |(x i - m) / s| + |(x j - m) / s| := by
    have : (x i - x j) / s = (x i - m) / s - (x j - m) / s := by ring
    rw [← abs_of_pos hs, ← abs_div, abs_of_pos hs, this]
    exact abs_sub _ _
  have := mul_le_mul_of_nonneg_left tri (lt_min (hn i) (hn j)).le
  calc _ = min (n i) (n j) * (|x i - x j| / s) := by ring
    _ ≤ _ := by linarith

end Surpyval.CopulasJoint
