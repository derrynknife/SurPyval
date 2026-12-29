import SurpyvalProofs.OtherMeasuresPlotData
import SurpyvalProofs.OtherMeasuresTruth

/-!
# The plotted points come to the line of the truth

`docs/proofs/other_measures.rst`, the proof of (*) in Theorem 29: the mean square of the distance between the ages, on the scale of the truth, and the places at which their positions are plotted goes to 0 (`star`). There is no chance in this file.

The page bounds the two tails by the integral of the square of the inverse of `Φ`. Here the place `Q` of a chance `s` has `Q ^ 2 ≤ M (1 / √s + 1 / √(1 - s))`, and the sum of `1 / √j` over any `m` different numbers `j` is at most `2 √m`.
-/

open Set Filter Topology Real
open Surpyval.OtherMeasuresTruth Surpyval.OtherMeasuresTruthCounts Surpyval.OtherMeasuresPlotData

namespace Surpyval.OtherMeasuresPlotStar

/-- What is used of the standard law `Φ` of a family: it rises from 0 to 1 without jumps, strictly where it is above 0, and its places are not far out for their chances. -/
structure Tame (Φ : ℝ → ℝ) : Prop where
  cont : Continuous Φ
  mono : Monotone Φ
  strict : ∀ w, 0 < Φ w → ∀ ε > 0, Φ (w - ε) < Φ w ∧ Φ w < Φ (w + ε)
  low : Tendsto Φ atBot (𝓝 0)
  high : Tendsto Φ atTop (𝓝 1)
  size : ∃ M, 0 ≤ M ∧ ∀ z, 0 < Φ z → Φ z < 1 → z ^ 2 ≤ M * (1 / √(Φ z) + 1 / √(1 - Φ z))

open Classical in
/-- `Q`, the inverse of `Φ`: the place at which the position `s` is plotted. -/
noncomputable def placeOf (Φ : ℝ → ℝ) (s : ℝ) : ℝ := if h : ∃ z, Φ z = s then h.choose else 0

lemma place_spec {Φ : ℝ → ℝ} (h : Tame Φ) {s : ℝ} (hs : s ∈ Ioo (0:ℝ) 1) : Φ (placeOf Φ s) = s := by
  obtain ⟨a, ha⟩ := (h.low.eventually_lt_const hs.1).exists
  obtain ⟨b, hb⟩ := (h.high.eventually_const_lt hs.2).exists
  have e : ∃ z, Φ z = s := mem_range_of_exists_le_of_exists_ge h.cont ⟨a, ha.le⟩ ⟨b, hb.le⟩
  unfold placeOf; rw [dite_eq_left e]; exact e.choose_spec

/-- Places whose chances are near that of a place between `A` and `B` are near it. -/
lemma places_near {Φ : ℝ → ℝ} {A B : ℝ} (h : Climbs Φ A B) {ε : ℝ} (hε : 0 < ε) : ∃ δ > 0, ∀ w ∈ Icc A B, ∀ v, |Φ v - Φ w| < δ → |v - w| < ε := by
  by_contra k
  push Not at k
  choose w hw v h1 h2 using fun n : ℕ => k (1 / ((n:ℝ) + 1)) (by positivity)
  have t := follows h (z := v) (w := w) (.of_forall hw) (squeeze_zero_norm (fun n => (h1 n).le) (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)))
  obtain ⟨n, hn⟩ := (Metric.tendsto_nhds.1 t ε hε).exists
  rw [dist_zero_right, Real.norm_eq_abs] at hn
  exact absurd hn (h2 n).not_gt

/-! ## Sums of `1 / √j` -/

lemma root_step (m : ℕ) : 1 / √((m:ℝ) + 1) ≤ 2 * √((m:ℝ) + 1) - 2 * √m := by
  have a : 0 < √((m:ℝ) + 1) := sqrt_pos.2 (by positivity)
  have b : √(m:ℝ) ≤ √((m:ℝ) + 1) := sqrt_le_sqrt (by linarith)
  have c := sq_sqrt (show (0:ℝ) ≤ m + 1 by positivity)
  have d := sq_sqrt (show (0:ℝ) ≤ m by positivity)
  rw [div_le_iff₀ a]
  nlinarith [sqrt_nonneg (m:ℝ), sq_nonneg (√((m:ℝ) + 1) - √m)]

/-- Over any `m` different numbers from 1 on, the sum of `1 / √j` is at most `2 √m`. -/
lemma root_sum (s : Finset ℕ) (h : ∀ x ∈ s, 1 ≤ x) : ∑ x ∈ s, 1 / √(x:ℝ) ≤ 2 * √(s.card : ℝ) := by
  induction s using Finset.induction_on_max with
  | empty => simp
  | insert a s lt ih =>
    have na : a ∉ s := fun k => lt_irrefl _ (lt a k)
    have ih := ih fun x hx => h x (Finset.mem_insert_of_mem hx)
    have c : s.card + 1 ≤ a := by
      have a1 := h a (Finset.mem_insert_self _ _)
      have : s ⊆ Finset.Ico 1 a := fun x hx => Finset.mem_Ico.2 ⟨h x (Finset.mem_insert_of_mem hx), lt x hx⟩
      have := Finset.card_le_card this
      rw [Nat.card_Ico] at this; omega
    rw [Finset.sum_insert na, Finset.card_insert_of_notMem na]
    have c' : (s.card : ℝ) + 1 ≤ a := by exact_mod_cast c
    have := one_div_le_one_div_of_le (sqrt_pos.2 (by positivity : (0:ℝ) < s.card + 1)) (sqrt_le_sqrt c')
    push_cast
    linarith [root_step s.card]

/-- The same over units with different ranks. -/
lemma root_ranks {T : Finset ℕ} {ρ : ℕ → ℕ} (inj : InjOn ρ T) (one : ∀ k ∈ T, 1 ≤ ρ k) : ∑ k ∈ T, 1 / √(ρ k : ℝ) ≤ 2 * √(T.card : ℝ) := by
  classical
  have := root_sum (T.image ρ) fun x hx => by obtain ⟨k, hk, rfl⟩ := Finset.mem_image.1 hx; exact one k hk
  rwa [Finset.sum_image inj, Finset.card_image_of_injOn inj] at this

/-! ## The points -/

section Star
variable {t : ℕ → ℝ} {c : ℕ → EReal}

open Classical in
/-- The points of the plot: the failures, without a last one that is plotted at 1 (by Kaplan-Meier, where no other unit is on test). -/
noncomputable def points (pos : Position) (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) : Finset ℕ := (allFails t c n).filter fun k => pos t c n (t k) < 1

open Classical in
/-- The failures that are not between `a₁` and `a₂`. -/
noncomputable def outer (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) (a₁ a₂ : ℝ) : Finset ℕ := (allFails t c n).filter fun k => ¬(a₁ < t k ∧ t k ≤ a₂)

lemma failed_rank (inj : ∀ i j, t i = t j → i = j) {n : ℕ} : InjOn (fun k => failed t c n (t k)) (allFails t c n) ∧ ∀ k ∈ allFails t c n, 1 ≤ failed t c n (t k) ∧ failed t c n (t k) ≤ (allFails t c n).card := by
  obtain ⟨e, he⟩ := exists_order (c := c) (n := n) inj
  constructor
  · intro k hk k' hk' q
    obtain ⟨j, hj, rfl⟩ := he.all k hk
    obtain ⟨j', hj', rfl⟩ := he.all k' hk'
    simp only [failed_order he hj, failed_order he hj'] at q
    rw [Nat.succ_injective q]
  · intro k hk
    obtain ⟨j, hj, rfl⟩ := he.all k hk
    rw [failed_order he hj]; omega

lemma allFails_card (n : ℕ) : (allFails t c n).card ≤ n := by
  classical
  exact (Finset.card_filter_le _ _).trans (Finset.card_range n).le

/-- The squares of the places of any of the points, added up. -/
lemma places_sum {pos : Position} (hr : Rule pos) {Φ : ℝ → ℝ} (hΦ : Tame Φ) (inj : ∀ i j, t i = t j → i = j) : ∃ M, 0 ≤ M ∧ ∀ n, ∀ E ⊆ points pos t c n, ∑ k ∈ E, placeOf Φ (pos t c n (t k)) ^ 2 ≤ M * √(n * E.card) := by
  classical
  obtain ⟨κ, κ0, κ1, bd⟩ := hr.bounds
  obtain ⟨M, M0, size⟩ := hΦ.size
  refine ⟨M * (1 / √κ) * 4, by positivity, fun n E hE => ?_⟩
  set R := (allFails t c n).card with hR
  have inF : ∀ k ∈ E, k ∈ allFails t c n := fun k hk => (Finset.mem_filter.1 (hE hk)).1
  obtain ⟨ri, rb⟩ := failed_rank (c := c) (n := n) inj
  have Rn : (R:ℝ) ≤ n := by exact_mod_cast allFails_card n
  -- for each point
  have each : ∀ k ∈ E, placeOf Φ (pos t c n (t k)) ^ 2 ≤ M * (1 / √κ) * √n * (1 / √(failed t c n (t k) : ℝ) + 1 / √((R + 1 - failed t c n (t k) : ℕ) : ℝ)) := fun k hk => by
    have lt := (Finset.mem_filter.1 (hE hk)).2
    obtain ⟨b1, b2⟩ := bd t c n inj k (inF k hk)
    have b2 := b2 lt
    obtain ⟨f1, f2⟩ := rb k (inF k hk)
    have R0 : (0:ℝ) < R := by exact_mod_cast (show 0 < R by omega)
    have n0 : (0:ℝ) < n := R0.trans_le Rn
    have N0 : (0:ℝ) < failed t c n (t k) := by exact_mod_cast f1
    have m0 : (0:ℝ) < ((R + 1 - failed t c n (t k) : ℕ) : ℝ) := by exact_mod_cast (show 0 < R + 1 - failed t c n (t k) by omega)
    have m1 : (R:ℝ) - failed t c n (t k) + 1 = ((R + 1 - failed t c n (t k) : ℕ) : ℝ) := by rw [Nat.cast_sub (by omega)]; push_cast; ring
    rw [m1] at b2
    have p0 : 0 < pos t c n (t k) := (by positivity : 0 < κ * ((failed t c n (t k) : ℝ) / n)).trans_le b1
    have sp := place_spec hΦ ⟨p0, lt⟩
    have q := size (placeOf Φ (pos t c n (t k))) (by rw [sp]; exact p0) (by rw [sp]; exact lt)
    rw [sp] at q
    have e1 : 1 / √(pos t c n (t k)) ≤ 1 / √κ * √n * (1 / √(failed t c n (t k) : ℝ)) := by
      have := one_div_le_one_div_of_le (sqrt_pos.2 (by positivity)) (sqrt_le_sqrt b1)
      rw [sqrt_mul κ0.le, sqrt_div N0.le] at this
      refine this.trans (le_of_eq ?_)
      have := sqrt_pos.2 κ0; have := sqrt_pos.2 n0; have := sqrt_pos.2 N0
      field_simp
    have e2 : 1 / √(1 - pos t c n (t k)) ≤ 1 / √κ * √n * (1 / √((R + 1 - failed t c n (t k) : ℕ) : ℝ)) := by
      have := one_div_le_one_div_of_le (sqrt_pos.2 (by positivity)) (sqrt_le_sqrt (show κ * (((R + 1 - failed t c n (t k) : ℕ) : ℝ) / R) ≤ 1 - pos t c n (t k) by linarith))
      rw [sqrt_mul κ0.le, sqrt_div m0.le] at this
      refine this.trans ?_
      have a := sqrt_pos.2 κ0; have b := sqrt_pos.2 R0; have d := sqrt_pos.2 m0
      have g := sqrt_le_sqrt Rn
      calc 1 / (√κ * (√((R + 1 - failed t c n (t k) : ℕ) : ℝ) / √R)) = 1 / √κ * √R * (1 / √((R + 1 - failed t c n (t k) : ℕ) : ℝ)) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left g (by positivity)) (by positivity)
    calc _ ≤ _ := q
      _ ≤ M * (1 / √κ * √n * (1 / √(failed t c n (t k) : ℝ)) + 1 / √κ * √n * (1 / √((R + 1 - failed t c n (t k) : ℕ) : ℝ))) := mul_le_mul_of_nonneg_left (add_le_add e1 e2) M0
      _ = _ := by ring
  have s1 : ∑ k ∈ E, 1 / √(failed t c n (t k) : ℝ) ≤ 2 * √(E.card : ℝ) := root_ranks (ρ := fun k => failed t c n (t k)) (ri.mono fun k hk => inF k hk) fun k hk => (rb k (inF k hk)).1
  have s2 : ∑ k ∈ E, 1 / √((R + 1 - failed t c n (t k) : ℕ) : ℝ) ≤ 2 * √(E.card : ℝ) := root_ranks (ρ := fun k => R + 1 - failed t c n (t k)) (fun k hk k' hk' q => by
      have a := (rb k (inF k hk)).2; have b := (rb k' (inF k' hk')).2
      refine ri (inF k hk) (inF k' hk') ?_
      simp only at q ⊢; omega) fun k hk => by have := (rb k (inF k hk)).2; omega
  refine (Finset.sum_le_sum each).trans ?_
  rw [← Finset.mul_sum, Finset.sum_add_distrib, sqrt_mul n.cast_nonneg]
  have := mul_le_mul_of_nonneg_left (add_le_add s1 s2) (show 0 ≤ M * (1 / √κ) * √n by positivity)
  calc _ ≤ _ := this
    _ = _ := by ring

/-- What is known of the ages in the end, for a share `ε` as small as one likes: up to `a₂` the positions are near the true chances, and the failures that are not between `a₁` and `a₂` are few, with a small sum of squares. -/
def Inner (pos : Position) (G : ℝ → ℝ) (ζ : ℝ → ℝ) (t : ℕ → ℝ) (c : ℕ → EReal) (ε : ℝ) : Prop :=
  ∃ a₁ a₂, 0 < G a₁ ∧ G a₂ < 1 ∧ (∀ δ > 0, ∀ᶠ n in atTop, ∀ x ≤ a₂, |pos t c n x - G x| ≤ δ) ∧
    ∀ᶠ n : ℕ in atTop, ((outer t c n a₁ a₂).card : ℝ) ≤ ε * n ∧ ∑ k ∈ outer t c n a₁ a₂, ζ (t k) ^ 2 ≤ ε * n

/-- **(*)** in the proof of Theorem 29 of other_measures.rst. -/
theorem star {pos : Position} (hr : Rule pos) {Φ : ℝ → ℝ} (hΦ : Tame Φ) (inj : ∀ i j, t i = t j → i = j) {ζ : ℝ → ℝ} (hζ : StrictMono ζ) (h : ∀ ε > 0, Inner pos (fun y => Φ (ζ y)) ζ t c ε) :
    Tendsto (fun n : ℕ => (∑ k ∈ points pos t c n, (ζ (t k) - placeOf Φ (pos t c n (t k))) ^ 2) / n) atTop (𝓝 0) := by
  classical
  obtain ⟨M, M0, hM⟩ := places_sum (c := c) hr hΦ inj
  -- it is enough to have it below a number that goes to 0 with `ε`
  have key : ∀ ε > 0, ∀ᶠ n : ℕ in atTop, (∑ k ∈ points pos t c n, (ζ (t k) - placeOf Φ (pos t c n (t k))) ^ 2) / n ≤ ε ^ 2 + 2 * ε + 2 * (M * √ε) := by
    intro ε hε
    obtain ⟨a₁, a₂, g1, g2, near, few⟩ := h ε hε
    have cl : Climbs Φ (ζ a₁) (ζ a₂) := ⟨hΦ.cont, hΦ.mono, fun w hw => hΦ.strict w (g1.trans_le (hΦ.mono hw.1))⟩
    obtain ⟨δ, hδ, pl⟩ := places_near cl hε
    filter_upwards [near (δ / 2) (half_pos hδ), few, eventually_gt_atTop 0] with n h1 h2 n0
    have n0' : (0:ℝ) < n := by exact_mod_cast n0
    obtain ⟨κ, κ0, -, bd⟩ := hr.bounds
    set S := points pos t c n
    set E := S.filter fun k => ¬(a₁ < t k ∧ t k ≤ a₂) with hE
    have Eo : E ⊆ outer t c n a₁ a₂ := fun k hk => by
      have := Finset.mem_filter.1 hk; exact Finset.mem_filter.2 ⟨(Finset.mem_filter.1 this.1).1, this.2⟩
    have Ec : (E.card : ℝ) ≤ ε * n := le_trans (by exact_mod_cast Finset.card_le_card Eo) h2.1
    have mid : ∑ k ∈ S.filter (fun k => a₁ < t k ∧ t k ≤ a₂), (ζ (t k) - placeOf Φ (pos t c n (t k))) ^ 2 ≤ n * ε ^ 2 := by
      refine (Finset.sum_le_card_nsmul _ _ (ε ^ 2) fun k hk => ?_).trans ?_
      · obtain ⟨hkS, l1, l2⟩ := Finset.mem_filter.1 hk
        obtain ⟨hkF, lt⟩ := Finset.mem_filter.1 hkS
        have f1 := ((failed_rank (c := c) (n := n) inj).2 k hkF).1
        have p0 : 0 < pos t c n (t k) := (by have : (0:ℝ) < failed t c n (t k) := by exact_mod_cast f1
                                             positivity : 0 < κ * ((failed t c n (t k) : ℝ) / n)).trans_le (bd t c n inj k hkF).1
        have := pl (ζ (t k)) ⟨hζ.monotone l1.le, hζ.monotone l2⟩ (placeOf Φ (pos t c n (t k))) (by
          rw [place_spec hΦ ⟨p0, lt⟩]; exact (h1 (t k) l2).trans_lt (by linarith))
        rw [abs_sub_comm] at this
        rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) this.le 2
      · rw [nsmul_eq_mul]
        refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
        exact_mod_cast (Finset.card_filter_le _ _).trans ((Finset.card_filter_le _ _).trans (allFails_card n))
    have out : ∑ k ∈ E, (ζ (t k) - placeOf Φ (pos t c n (t k))) ^ 2 ≤ 2 * (ε * n) + 2 * (M * √ε * n) := by
      have a : ∑ k ∈ E, ζ (t k) ^ 2 ≤ ε * n := (Finset.sum_le_sum_of_subset_of_nonneg Eo fun _ _ _ => sq_nonneg _).trans h2.2
      have b : ∑ k ∈ E, placeOf Φ (pos t c n (t k)) ^ 2 ≤ M * √ε * n := by
        refine (hM n E (Finset.filter_subset _ _)).trans ?_
        rw [mul_assoc]
        refine mul_le_mul_of_nonneg_left ?_ M0
        rw [show √ε * (n:ℝ) = √(ε * n ^ 2) by rw [sqrt_mul hε.le, sqrt_sq n0'.le]]
        refine sqrt_le_sqrt ?_
        nlinarith
      calc _ ≤ ∑ k ∈ E, (2 * ζ (t k) ^ 2 + 2 * placeOf Φ (pos t c n (t k)) ^ 2) := Finset.sum_le_sum fun k _ => by nlinarith [sq_nonneg (ζ (t k) + placeOf Φ (pos t c n (t k)))]
        _ = 2 * ∑ k ∈ E, ζ (t k) ^ 2 + 2 * ∑ k ∈ E, placeOf Φ (pos t c n (t k)) ^ 2 := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
        _ ≤ _ := by linarith
    rw [div_le_iff₀ n0', ← Finset.sum_filter_add_sum_filter_not S fun k => a₁ < t k ∧ t k ≤ a₂]
    calc _ ≤ n * ε ^ 2 + (2 * (ε * n) + 2 * (M * √ε * n)) := add_le_add mid out
      _ = _ := by ring
  refine Metric.tendsto_nhds.2 fun η hη => ?_
  have lim : Tendsto (fun ε : ℝ => ε ^ 2 + 2 * ε + 2 * (M * √ε)) (𝓝[>] 0) (𝓝 0) := by
    have : Continuous fun ε : ℝ => ε ^ 2 + 2 * ε + 2 * (M * √ε) := by fun_prop
    have := this.tendsto 0
    simp only [sqrt_zero, mul_zero, add_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow] at this
    exact this.mono_left nhdsWithin_le_nhds
  obtain ⟨ε, h1, h2⟩ := ((lim.eventually_lt_const hη).and self_mem_nhdsWithin).exists
  filter_upwards [key ε h2] with n hn
  rw [dist_zero_right, Real.norm_eq_abs, abs_of_nonneg (div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) n.cast_nonneg)]
  exact hn.trans_lt h1

end Star

end Surpyval.OtherMeasuresPlotStar

#print axioms Surpyval.OtherMeasuresPlotStar.star
