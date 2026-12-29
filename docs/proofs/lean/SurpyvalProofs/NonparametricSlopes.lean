import SurpyvalProofs.WindowsOneSided
import SurpyvalProofs.GeneralBest

/-!
# Masses under windows: the slopes

For Theorems 14 to 17 of `docs/proofs/nonparametric.rst`. The slope of the log-likelihood in the mass of a piece, and what it is
at a peak. No theorem of the page is here, but the first line of the setting: `sum p_k D_k = 0`.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricSlopes

open Surpyval.NP GeneralBest

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {S W : ι → Set κ} {n : ι → ℝ} {p q : κ → ℝ}

open Classical in
/-- The page's `D_k`: the slope of the log-likelihood in the mass of the piece `k`. -/
noncomputable def pieceSlope (S W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) (k : κ) : ℝ :=
  (∑ i, if k ∈ S i then n i / massOf p (S i) else 0) - ∑ i, if k ∈ W i then n i / massOf p (W i) else 0

/-- The masses that the page allows: none below 0, with the sum 1, and some in every window. -/
def Masses (W : ι → Set κ) : Set (κ → ℝ) := {p | IsMasses p ∧ ∀ i, 0 < massOf p (W i)}

omit [Fintype ι] in
lemma massOf_add (p q : κ → ℝ) (A : Set κ) : massOf (p + q) A = massOf p A + massOf q A := by
  classical
  rw [massOf, massOf, massOf, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun y _ => by split_ifs <;> simp

omit [Fintype ι] in
lemma massOf_smul (a : ℝ) (p : κ → ℝ) (A : Set κ) : massOf (a • p) A = a * massOf p A := massOf_scale fun _ _ => rfl

omit [Fintype ι] in
open Classical in
lemma massOf_single (k : κ) (t : ℝ) (A : Set κ) : massOf (Pi.single k t) A = if k ∈ A then t else 0 := by
  rw [massOf, Finset.sum_eq_single k (fun y _ h => by simp [h]) (fun h => absurd (Finset.mem_univ k) h)]
  simp

omit [Fintype ι] in
lemma massOf_univ (p : κ → ℝ) : massOf p univ = ∑ y, p y := by simp [massOf]

omit [Fintype ι] in
lemma massOf_singleton (p : κ → ℝ) (m : κ) : massOf p {m} = p m :=
  (Finset.sum_eq_single m (fun z _ hz => ite_eq_right (show z ∉ ({m} : Set κ) from hz)) fun h => absurd (Finset.mem_univ m) h).trans (ite_eq_left rfl)

/-- For any set `A` of pieces: what the slopes of the pieces in `A` add to, each times its mass. -/
lemma sum_slope (A : Set κ) :
    massOf (fun k => p k * pieceSlope S W n p k) A =
      ∑ i, n i * (massOf p (S i ∩ A) / massOf p (S i) - massOf p (W i ∩ A) / massOf p (W i)) := by
  classical
  have one : ∀ (B : ι → Set κ), (∑ k, if k ∈ A then p k * ∑ i, (if k ∈ B i then n i / massOf p (B i) else 0) else 0) =
      ∑ i, n i * (massOf p (B i ∩ A) / massOf p (B i)) := fun B => by
    have : ∀ k, (if k ∈ A then p k * ∑ i, (if k ∈ B i then n i / massOf p (B i) else 0) else 0) =
        ∑ i, if k ∈ B i ∩ A then p k * (n i / massOf p (B i)) else 0 := fun k => by
      by_cases hk : k ∈ A
      · simp only [hk, ite_true, mem_inter_iff, and_true, Finset.mul_sum, mul_ite, mul_zero]
      · simp [hk]
    simp only [this]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [show n i * (massOf p (B i ∩ A) / massOf p (B i)) = massOf p (B i ∩ A) * (n i / massOf p (B i)) by ring]
    generalize n i / massOf p (B i) = c
    rw [massOf, Finset.sum_mul]
    exact Finset.sum_congr rfl fun k _ => by split_ifs <;> simp
  have e : massOf (fun k => p k * pieceSlope S W n p k) A = (∑ k, if k ∈ A then p k * ∑ i, (if k ∈ S i then n i / massOf p (S i) else 0) else 0) -
      ∑ k, if k ∈ A then p k * ∑ i, (if k ∈ W i then n i / massOf p (W i) else 0) else 0 := by
    rw [massOf, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun k _ => by split_ifs <;> simp [pieceSlope, mul_sub]
  rw [e, one, one, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- `sum p_k D_k = 0`. -/
lemma sum_mul_slope (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) : ∑ k, p k * pieceSlope S W n p k = 0 := by
  rw [← massOf_univ, sum_slope]
  refine Finset.sum_eq_zero fun i _ => ?_
  rw [inter_univ, inter_univ, div_self (hS i).ne', div_self (hW i).ne', sub_self, mul_zero]

/-- With no slope above 0, the slope is 0 where there is mass. -/
lemma mul_slope_eq_zero (hp : ∀ y, 0 ≤ p y) (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i))
    (hD : ∀ k, pieceSlope S W n p k ≤ 0) (k : κ) : p k * pieceSlope S W n p k = 0 := by
  have h := (Finset.sum_eq_zero_iff_of_nonpos fun k _ => mul_nonpos_of_nonneg_of_nonpos (hp k) (hD k)).1 (sum_mul_slope hS hW)
  exact h k (Finset.mem_univ k)

lemma pieceLik_eq_exp (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) :
    pieceLik S W n p = exp (∑ i, n i * log (massOf p (S i) / massOf p (W i))) := by
  rw [exp_sum]
  exact Finset.prod_congr rfl fun i _ => by rw [rpow_def_of_pos (div_pos (hS i) (hW i)), mul_comm]

lemma log_pieceLik (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) :
    log (pieceLik S W n p) = ∑ i, n i * log (massOf p (S i) / massOf p (W i)) := by rw [pieceLik_eq_exp hS hW, log_exp]

open Classical in
/-- The slope is the slope: with a mass `t` more in the piece `k`. -/
lemma hasDeriv_add (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) (k : κ) :
    HasDerivAt (fun t : ℝ => ∑ i, n i * (log (massOf (p + Pi.single k t) (S i)) - log (massOf (p + Pi.single k t) (W i))))
      (pieceSlope S W n p k) 0 := by
  classical
  have one : ∀ (B : Set κ), 0 < massOf p B → HasDerivAt (fun t : ℝ => log (massOf (p + Pi.single k t) B))
      ((if k ∈ B then 1 else 0) / massOf p B) 0 := fun B hB => by
    have h1 : HasDerivAt (fun t : ℝ => massOf (p + Pi.single k t) B) (if k ∈ B then 1 else 0) 0 := by
      simp only [massOf_add, massOf_single]
      split_ifs
      · exact (hasDerivAt_id (0 : ℝ)).const_add _
      · exact (hasDerivAt_const (0 : ℝ) _).const_add _
    have h2 : massOf (p + Pi.single k 0) B = massOf p B := by rw [Pi.single_zero, add_zero]
    have := h1.log (by rw [h2]; exact hB.ne')
    rwa [h2] at this
  refine (HasDerivAt.fun_sum fun i _ => ((one _ (hS i)).sub (one _ (hW i))).const_mul (n i)).congr_deriv ?_
  rw [pieceSlope, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring

/-- The likelihood of masses with the sum 1, from any masses. -/
lemma mem_masses_scale [Nonempty ι] (hq : ∀ y, 0 ≤ q y) (hW : ∀ i, 0 < massOf q (W i)) :
    (∑ y, q y)⁻¹ • q ∈ Masses W ∧ pieceLik S W n ((∑ y, q y)⁻¹ • q) = pieceLik S W n q := by
  have h0 : 0 < ∑ y, q y := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    rw [← massOf_univ]; exact (hW i).trans_le (massOf_mono hq (subset_univ _))
  refine ⟨⟨⟨fun y => mul_nonneg (inv_pos.2 h0).le (hq y), ?_⟩, fun i => ?_⟩, ?_⟩
  · simp only [Pi.smul_apply, smul_eq_mul, ← Finset.mul_sum]; exact inv_mul_cancel₀ h0.ne'
  · rw [massOf_smul]; exact mul_pos (inv_pos.2 h0) (hW i)
  · refine Finset.prod_congr rfl fun i _ => ?_
    rw [massOf_smul, massOf_smul, mul_div_mul_left _ _ (inv_pos.2 h0).ne']

/-- Near a top, masses added in a direction `v` gain nothing. -/
lemma top_move [Nonempty ι] (h : IsTopOf (pieceLik S W n) (Masses W) p) {v : κ → ℝ} (hv : ∀ y, 0 ≤ v y) :
    ∀ᶠ t : ℝ in 𝓝[>] 0, pieceLik S W n (p + t • v) ≤ pieceLik S W n p := by
  obtain ⟨⟨⟨hp, hsum⟩, hW⟩, htop⟩ := h
  have c1 : Continuous fun t : ℝ => p + t • v := by fun_prop
  have c2 : Continuous fun t : ℝ => ∑ y, (p + t • v) y := continuous_finsetSum _ fun y _ => (continuous_apply y).comp c1
  have hc : ContinuousAt (fun t : ℝ => (∑ y, (p + t • v) y)⁻¹ • (p + t • v)) 0 :=
    (c2.continuousAt.inv₀ (by simp [hsum])).smul c1.continuousAt
  have h0 : (∑ y, (p + (0 : ℝ) • v) y)⁻¹ • (p + (0 : ℝ) • v) = p := by simp [hsum]
  have := hc.eventually (p := fun q => q ∈ Masses W → pieceLik S W n q ≤ pieceLik S W n p) (by beta_reduce; rw [h0]; exact htop)
  filter_upwards [this.filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with t ht ht0
  have hq : ∀ y, 0 ≤ (p + t • v) y := fun y => add_nonneg (hp y) (mul_nonneg (le_of_lt ht0) (hv y))
  have hW' : ∀ i, 0 < massOf (p + t • v) (W i) := fun i => by
    rw [massOf_add]; exact add_pos_of_pos_of_nonneg (hW i) (massOf_nonneg (fun y => mul_nonneg (le_of_lt ht0) (hv y)) _)
  obtain ⟨hm, he⟩ := mem_masses_scale (S := S) (n := n) hq hW'
  rw [← he]; exact ht hm

/-- At a top every row has a chance above 0. -/
lemma top_support [Nonempty ι] (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i)
    (h : IsTopOf (pieceLik S W n) (Masses W) p) (i : ι) : 0 < massOf p (S i) := by
  have hp := h.1.1.1
  obtain ⟨t, ht, ht0⟩ := ((top_move h (v := fun _ => 1) fun _ => zero_le_one).and self_mem_nhdsWithin).exists
  have ht0 : 0 < t := ht0
  have hq : ∀ y, 0 < (p + t • (fun _ => 1 : κ → ℝ)) y := fun y => add_pos_of_nonneg_of_pos (hp y) (mul_pos ht0 one_pos)
  generalize p + t • (fun _ => 1 : κ → ℝ) = q at ht hq
  refine support_pos hn hp ((pieceLik_pos hSW (fun y => (hq y).le) fun i => ?_).trans_le ht) i
  obtain ⟨y, hy⟩ := hS i
  exact (hq y).trans_le (le_massOf (fun y => (hq y).le) hy)

lemma log_pieceLik_sub (hS : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i)) :
    log (pieceLik S W n p) = ∑ i, n i * (log (massOf p (S i)) - log (massOf p (W i))) := by
  rw [log_pieceLik hS hW]
  exact Finset.sum_congr rfl fun i _ => by rw [log_div (hS i).ne' (hW i).ne']

/-- At a top no slope is above 0, and every row has a chance above 0. A top is a point near which nothing is higher; so this is
so of every peak, and of every best answer. -/
theorem slope_nonpos_of_top [Nonempty ι] (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i)
    (h : IsTopOf (pieceLik S W n) (Masses W) p) : (∀ i, 0 < massOf p (S i)) ∧ ∀ k, pieceSlope S W n p k ≤ 0 := by
  classical
  have pos := top_support hSW hS hn h
  have hW := h.1.2
  refine ⟨pos, fun k => ?_⟩
  have hp := h.1.1.1
  have hs : ∀ {t : ℝ}, 0 ≤ t → ∀ y, 0 ≤ (Pi.single k t : κ → ℝ) y := fun {t} ht y => by
    rcases eq_or_ne y k with rfl | hy
    · simpa using ht
    · simp [hy]
  have hd := (hasDerivAt_iff_tendsto_slope_zero.1 (hasDeriv_add (n := n) pos hW k)).mono_left (nhdsGT_le_nhdsNE 0)
  refine le_of_tendsto hd ?_
  filter_upwards [top_move h (hs zero_le_one), self_mem_nhdsWithin] with t hm ht0
  have ht0 : 0 < t := ht0
  have e : t • Pi.single k (1 : ℝ) = Pi.single k t := by rw [← Pi.single_smul, smul_eq_mul, mul_one]
  rw [e] at hm
  simp only [zero_add, Pi.single_zero, add_zero, smul_eq_mul]
  have hq : ∀ y, 0 ≤ (p + (Pi.single k t : κ → ℝ)) y := fun y => add_nonneg (hp y) (hs ht0.le y)
  have a1 : ∀ i, 0 < massOf (p + Pi.single k t) (S i) := fun i => by
    rw [massOf_add]; exact add_pos_of_pos_of_nonneg (pos i) (massOf_nonneg (hs ht0.le) _)
  have a2 : ∀ i, 0 < massOf (p + Pi.single k t) (W i) := fun i => (a1 i).trans_le (massOf_mono hq (hSW i))
  generalize p + Pi.single k t = q at *
  have h1 := log_le_log (pieceLik_pos hSW hq a1) hm
  rw [log_pieceLik_sub a1 a2, log_pieceLik_sub pos hW] at h1
  exact mul_nonpos_of_nonneg_of_nonpos (inv_pos.2 ht0).le (by linarith)

/-- The likelihood is continuous where every window has mass. -/
lemma continuousAt_pieceLik (hn : ∀ i, 0 < n i) (hW : ∀ i, 0 < massOf p (W i)) : ContinuousAt (pieceLik S W n) p :=
  tendsto_finsetProd _ fun i _ => (((continuous_massOf (S i)).continuousAt).div (continuous_massOf (W i)).continuousAt (hW i).ne').rpow_const
    (Or.inr (hn i).le)

#print axioms slope_nonpos_of_top

end Surpyval.NonparametricSlopes
