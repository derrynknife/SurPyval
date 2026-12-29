import SurpyvalProofs.CopulasJointCore

/-!
# Theorem 14, for any copula with the bounds of step 2 and 3

`docs/proofs/copulas.rst`, Theorem 14, steps 4 and 5.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw
open CopulasGauss (Score)

variable {L : Law} {d E : ℝ → ℝ → ℝ}

lemma lift_anti {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) : lift y ≤ lift x :=
  max_le_max le_rfl (neg_le_neg (log_le_log hx hxy))

lemma lift_mul {x y : ℝ} (hx : 0 < x) (hy : 0 < y) : lift (x * y) ≤ lift x + lift y := by
  refine max_le (add_nonneg (lift_nonneg _) (lift_nonneg _)) ?_
  rw [log_mul hx.ne' hy.ne']
  linarith [le_max_right 0 (-log x), le_max_right 0 (-log y), show lift x = max 0 (-log x) from rfl,
    show lift y = max 0 (-log y) from rfl]

/-! ## Step 4 -/

/-- One bound for the rows of each set `R` that weighs more than half. -/
lemma Joint.sets (J : Joint L d E) {k : ℝ} (hk : 0 < k) {I : Type*} [Fintype I] (B : Finset I) {n : I → ℝ}
    (hn : ∀ i, 0 < n i) : ∃ C ≥ 0, ∃ j > 0,
      (∀ t ∈ J.Θ, ∀ z₁ z₂, -(k * J.far t * d z₁ z₂) + log (weightOf L E z₁ z₂) ≤ C - j * (|z₁| + |z₂|)) ∧
      ∀ R ⊆ B, ∑ i ∈ B, n i < 2 * ∑ i ∈ R, n i → ∀ t ∈ J.Θ, ∀ z₁ z₂, z₁ ≠ z₂ →
        (∑ i ∈ B, n i) / (∑ i ∈ R, n i) * log (1 + J.far t) - k * J.far t * d z₁ z₂ + log (weightOf L E z₁ z₂)
          ≤ C + (∑ i ∈ B, n i) / (∑ i ∈ R, n i) * lift |z₁ - z₂| - j * (|z₁| + |z₂|) := by
  classical
  obtain ⟨⟨C₀, k₀, k₀0, H₀⟩, H⟩ := J.three.logs
  obtain ⟨c, c0, hc⟩ := J.apart
  have B0 : 0 ≤ ∑ i ∈ B, n i := Finset.sum_nonneg fun i _ => (hn i).le
  -- for each set its own numbers
  have one : ∀ R : Finset I, ∃ C, ∃ j > 0, R ⊆ B → ∑ i ∈ B, n i < 2 * ∑ i ∈ R, n i → ∀ t ∈ J.Θ, ∀ z₁ z₂,
      z₁ ≠ z₂ → (∑ i ∈ B, n i) / (∑ i ∈ R, n i) * log (1 + J.far t) - k * J.far t * d z₁ z₂
        + log (weightOf L E z₁ z₂)
          ≤ C + (∑ i ∈ B, n i) / (∑ i ∈ R, n i) * lift |z₁ - z₂| - j * (|z₁| + |z₂|) := by
    intro R
    by_cases hR : ∑ i ∈ B, n i < 2 * ∑ i ∈ R, n i
    · have R0 : 0 < ∑ i ∈ R, n i := by linarith
      set r := (∑ i ∈ B, n i) / ∑ i ∈ R, n i with hr
      have r0 : 0 ≤ r := div_nonneg B0 R0.le
      have r2 : r < 2 := by rw [hr, div_lt_iff₀ R0]; linarith
      obtain ⟨C₁, j, j0, h1⟩ := H r ⟨r0, r2⟩
      obtain ⟨C₂, h2⟩ := best_far r0 hk
      refine ⟨C₁ + C₂, j, j0, fun _ _ t ht z₁ z₂ hne => ?_⟩
      obtain ⟨dp, a⟩ := h1 z₁ z₂ hne
      have b := h2 (J.far t) (J.far_nonneg t ht) (d z₁ z₂) dp
      linarith
    · exact ⟨0, 1, one_pos, fun _ h => absurd h hR⟩
  choose f g g0 hfg using one
  set C := |C₀| + ∑ R : Finset I, |f R| with hC
  obtain ⟨Rm, -, hRm⟩ := Finset.exists_min_image (Finset.univ : Finset (Finset I)) g ⟨∅, Finset.mem_univ _⟩
  have S0 : 0 ≤ ∑ R : Finset I, |f R| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  refine ⟨C, by positivity, min k₀ (g Rm), lt_min k₀0 (g0 Rm), fun t ht z₁ z₂ => ?_, fun R hR hw t ht z₁ z₂ hne => ?_⟩
  · have S : 0 ≤ |z₁| + |z₂| := by positivity
    have a := H₀ z₁ z₂
    have b := mul_le_mul_of_nonneg_right (min_le_left k₀ (g Rm)) S
    have dn : 0 ≤ d z₁ z₂ := le_trans (by positivity) (hc z₁ z₂)
    have e := mul_nonneg (mul_nonneg hk.le (J.far_nonneg t ht)) dn
    linarith [le_abs_self C₀]
  · have S : 0 ≤ |z₁| + |z₂| := by positivity
    have a := hfg R hR hw t ht z₁ z₂ hne
    have b := mul_le_mul_of_nonneg_right ((min_le_right k₀ (g Rm)).trans (hRm R (Finset.mem_univ _))) S
    have e := Finset.single_le_sum (f := fun R : Finset I => |f R|) (fun _ _ => abs_nonneg _) (Finset.mem_univ R)
    linarith [le_abs_self (f R), abs_nonneg C₀]

section

variable {I : Type*} [Fintype I] {x y : I → ℝ} {n : I → ℝ} (hn : ∀ i, 0 < n i) {B : Finset I}
  (line : ∀ Q ⊆ B, OnLine x y Q → 2 * ∑ i ∈ Q, n i < ∑ i ∈ B, n i)
include hn line

/-- The rows that are away from every line weigh more than half. -/
lemma heavy : ∃ e > 0, ∀ m₁ s₁ m₂ s₂ : ℝ, 0 < s₁ → 0 < s₂ → ∃ R ⊆ B, ∑ i ∈ B, n i < 2 * ∑ i ∈ R, n i ∧
    R.Nonempty ∧ (∀ i ∈ R, e * max (1 / s₁) (1 / s₂) ≤ |(x i - m₁) / s₁ - (y i - m₂) / s₂|) := by
  classical
  obtain ⟨e, e0, he⟩ := small_on_line x y
  refine ⟨e, e0, fun m₁ s₁ m₂ s₂ h1 h2 => ?_⟩
  set Q := B.filter fun i => |(x i - m₁) / s₁ - (y i - m₂) / s₂| < e * max (1 / s₁) (1 / s₂) with hQ
  have ab1 : |1 / s₁| = 1 / s₁ := abs_of_pos (by positivity)
  have ab2 : |-(1 / s₂)| = 1 / s₂ := by rw [abs_neg, abs_of_pos (by positivity)]
  have on : OnLine x y Q := he (1 / s₁) (-(1 / s₂)) (m₂ / s₂ - m₁ / s₁) (Or.inl (by positivity)) Q fun i hi => by
    have := (Finset.mem_filter.mp (Finset.mem_coe.mp hi)).2
    rw [ab1, ab2]
    refine lt_of_eq_of_lt (congrArg abs ?_) this
    field_simp; ring
  have w := line Q (Finset.filter_subset _ _) on
  have split := Finset.sum_sdiff (f := n) (Finset.filter_subset (fun i => |(x i - m₁) / s₁ - (y i - m₂) / s₂|
    < e * max (1 / s₁) (1 / s₂)) B)
  rw [← hQ] at split
  have B0 : 0 ≤ ∑ i ∈ Q, n i := Finset.sum_nonneg fun i _ => (hn i).le
  refine ⟨B \ Q, Finset.sdiff_subset, by linarith, ?_, fun i hi => ?_⟩
  · by_contra h
    rw [Finset.not_nonempty_iff_eq_empty] at h
    rw [h, Finset.sum_empty] at split
    linarith
  · obtain ⟨a, b⟩ := Finset.mem_sdiff.mp hi
    by_contra k
    exact b (Finset.mem_filter.mpr ⟨a, not_le.mp k⟩)

/-- **Step 4** of Theorem 14: the rows seen in both series together. -/
theorem step_four (J : Joint L d E) {k : ℝ} (hk : 0 < k) : ∃ C, ∃ j > 0, ∀ t ∈ J.Θ, ∀ m₁ s₁ m₂ s₂ : ℝ,
    0 < s₁ → 0 < s₂ → ∑ i ∈ B, n i * (log (1 + J.far t)
        - k * J.far t * d ((x i - m₁) / s₁) ((y i - m₂) / s₂)
        + log (weightOf L E ((x i - m₁) / s₁) ((y i - m₂) / s₂)))
      ≤ C + (∑ i ∈ B, n i) * lift (max (1 / s₁) (1 / s₂))
        - j * ∑ i ∈ B, n i * (|(x i - m₁) / s₁| + |(y i - m₂) / s₂|) := by
  classical
  obtain ⟨e, e0, he⟩ := heavy hn line
  obtain ⟨C, C0, j, j0, h1, h2⟩ := J.sets hk B hn
  set N := ∑ i ∈ B, n i with hN
  have N0 : 0 ≤ N := Finset.sum_nonneg fun i _ => (hn i).le
  refine ⟨N * C + N * lift e, j, j0, fun t ht m₁ s₁ m₂ s₂ p1 p2 => ?_⟩
  obtain ⟨R, RB, hw, -, far⟩ := he m₁ s₁ m₂ s₂ p1 p2
  set S := max (1 / s₁) (1 / s₂) with hS
  have S0 : 0 < S := lt_max_of_lt_left (by positivity)
  set z₁ : I → ℝ := fun i => (x i - m₁) / s₁
  set z₂ : I → ℝ := fun i => (y i - m₂) / s₂
  have R0 : 0 < ∑ i ∈ R, n i := by linarith
  set r := N / ∑ i ∈ R, n i with hr
  have rR : r * ∑ i ∈ R, n i = N := by rw [hr]; field_simp
  have r0 : 0 ≤ r := div_nonneg N0 R0.le
  set l := log (1 + J.far t)
  -- the rows of `R` carry the logs of all
  have inR : ∑ i ∈ R, n i * (r * l - k * J.far t * d (z₁ i) (z₂ i) + log (weightOf L E (z₁ i) (z₂ i)))
      ≤ ∑ i ∈ R, n i * (C + r * (lift e + lift S) - j * (|z₁ i| + |z₂ i|)) := by
    refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (hn i).le
    have f := far i hi
    have eS : 0 < e * S := by positivity
    have ne : z₁ i ≠ z₂ i := fun h => by
      have : |z₁ i - z₂ i| = 0 := by rw [h, sub_self, abs_zero]
      change e * S ≤ |z₁ i - z₂ i| at f
      linarith
    have a := h2 R RB hw t ht (z₁ i) (z₂ i) ne
    have b := mul_le_mul_of_nonneg_left ((lift_anti eS f).trans (lift_mul e0 S0)) r0
    linarith
  have outR : ∑ i ∈ B \ R, n i * (-(k * J.far t * d (z₁ i) (z₂ i)) + log (weightOf L E (z₁ i) (z₂ i)))
      ≤ ∑ i ∈ B \ R, n i * (C - j * (|z₁ i| + |z₂ i|)) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h1 t ht _ _) (hn i).le
  have s1 := Finset.sum_sdiff (f := fun i => n i * (l - k * J.far t * d (z₁ i) (z₂ i)
    + log (weightOf L E (z₁ i) (z₂ i)))) RB
  have s2 := Finset.sum_sdiff (f := n) RB
  have s3 := Finset.sum_sdiff (f := fun i => n i * (|z₁ i| + |z₂ i|)) RB
  have a1 : ∑ i ∈ R, n i * (l - k * J.far t * d (z₁ i) (z₂ i) + log (weightOf L E (z₁ i) (z₂ i)))
      = ∑ i ∈ R, n i * (r * l - k * J.far t * d (z₁ i) (z₂ i) + log (weightOf L E (z₁ i) (z₂ i)))
        + (∑ i ∈ R, n i) * l - N * l := by
    rw [← rR, Finset.sum_mul, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have a2 : ∑ i ∈ B \ R, n i * (l - k * J.far t * d (z₁ i) (z₂ i) + log (weightOf L E (z₁ i) (z₂ i)))
      = ∑ i ∈ B \ R, n i * (-(k * J.far t * d (z₁ i) (z₂ i)) + log (weightOf L E (z₁ i) (z₂ i)))
        + (∑ i ∈ B \ R, n i) * l := by
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have a3 : ∑ i ∈ R, n i * (C + r * (lift e + lift S) - j * (|z₁ i| + |z₂ i|))
      = (∑ i ∈ R, n i) * C + N * (lift e + lift S) - j * ∑ i ∈ R, n i * (|z₁ i| + |z₂ i|) := by
    rw [← rR, Finset.sum_mul, Finset.mul_sum, Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib,
      ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have a4 : ∑ i ∈ B \ R, n i * (C - j * (|z₁ i| + |z₂ i|))
      = (∑ i ∈ B \ R, n i) * C - j * ∑ i ∈ B \ R, n i * (|z₁ i| + |z₂ i|) := by
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [a3] at inR
  rw [a4] at outR
  change ∑ i ∈ B, n i * (l - k * J.far t * d (z₁ i) (z₂ i) + log (weightOf L E (z₁ i) (z₂ i)))
    ≤ N * C + N * lift e + N * lift S - j * ∑ i ∈ B, n i * (|z₁ i| + |z₂ i|)
  rw [← s1, a1, a2, ← s3]
  have s2' : (∑ i ∈ B \ R, n i) * l + (∑ i ∈ R, n i) * l = N * l := by rw [← add_mul, s2]
  have s2'' : (∑ i ∈ B \ R, n i) * C + (∑ i ∈ R, n i) * C = N * C := by rw [← add_mul, s2]
  nlinarith

end

end Surpyval.CopulasJoint
