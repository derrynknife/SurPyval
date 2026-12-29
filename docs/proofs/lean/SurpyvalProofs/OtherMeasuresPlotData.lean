import SurpyvalProofs.OtherMeasuresPositions
import SurpyvalProofs.OtherMeasuresTruthCounts

/-!
# The plotting positions of data

`docs/proofs/other_measures.rst`, between Lemma D and Theorem 29. From the ages of failure `t`, the ages `c` at which units are taken off, and the number `n` of units come the numbers on test at the failures. `Rule` says what the proof of
Theorem 29 uses of a rule for the positions: the bounds of Lemma D, that far from the last ages it is as near to Nelson-Aalen's as one likes, and that up to the end of a test it does not depend on what comes after. Nelson-Aalen's (`nelson_rule`),
Kaplan-Meier's (`kaplan_rule`) and those of the mean order numbers (`order_rule`) are such rules.
-/

open Real Set
open Surpyval.OtherMeasuresTruthCounts Surpyval.OtherMeasuresPositions

namespace Surpyval.OtherMeasuresPlotData

variable {t : ℕ → ℝ} {c : ℕ → EReal} {n : ℕ}

open Classical in
/-- The units of the first `n` seen to fail up to `z`, and all that are seen to fail. -/
noncomputable def failsTo (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) (z : ℝ) : Finset ℕ := (Finset.range n).filter fun k => Fails t c k ∧ t k ≤ z
open Classical in
noncomputable def allFails (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) : Finset ℕ := (Finset.range n).filter fun k => Fails t c k

/-- Kaplan-Meier's chance of failure by `z`. -/
noncomputable def kaplan (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) (z : ℝ) : ℝ := 1 - ∏ k ∈ failsTo t c n z, (1 - 1 / (onTest t c n (t k) : ℝ))
/-- The position by the mean order number, `(ρ - A) / (n + B)`: with `n + 1 - ρ = (n + 1) ∏ Y / (Y + 1)`, which is what its steps give (`order_closed`). -/
noncomputable def order (A B : ℝ) (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) (z : ℝ) : ℝ := ((n + 1) * (1 - ∏ k ∈ failsTo t c n z, ((onTest t c n (t k) : ℝ) / (onTest t c n (t k) + 1))) - A) / (n + B)

/-! ## The failures in order -/

/-- The failures in the order of their ages: `e j` is the unit that fails as the `j`-th, counted from 0. -/
structure InOrder (t : ℕ → ℝ) (c : ℕ → EReal) (n : ℕ) (e : ℕ → ℕ) : Prop where
  is : ∀ j < (allFails t c n).card, e j ∈ allFails t c n
  up : ∀ i j, i < j → j < (allFails t c n).card → t (e i) < t (e j)
  all : ∀ k ∈ allFails t c n, ∃ j < (allFails t c n).card, e j = k

lemma exists_order (inj : ∀ i j, t i = t j → i = j) : ∃ e, InOrder t c n e := by
  classical
  set S := allFails t c n
  have ci : (S.image t).card = S.card := Finset.card_image_of_injective _ fun i j h => inj i j h
  set a := (S.image t).orderEmbOfFin ci
  have get : ∀ j : Fin S.card, ∃ k ∈ S, t k = a j := fun j => by
    have := Finset.orderEmbOfFin_mem (S.image t) ci j
    obtain ⟨k, hk, e⟩ := Finset.mem_image.1 this; exact ⟨k, hk, e⟩
  choose e h1 h2 using get
  refine ⟨fun j => if h : j < S.card then e ⟨j, h⟩ else 0, fun j hj => ?_, fun i j hij hj => ?_, fun k hk => ?_⟩
  · rw [dite_eq_left hj]; exact h1 _
  · rw [dite_eq_left hj, dite_eq_left (hij.trans hj), h2, h2]; exact a.strictMono hij
  · have : t k ∈ Set.range a := by rw [Finset.range_orderEmbOfFin]; exact Finset.mem_coe.2 (Finset.mem_image_of_mem t hk)
    obtain ⟨j, hj⟩ := this
    exact ⟨j, j.2, by rw [dite_eq_left j.2]; exact inj _ _ ((h2 _).trans hj)⟩

lemma fails_of {k : ℕ} (h : k ∈ allFails t c n) : k < n ∧ Fails t c k := by
  classical
  have := Finset.mem_filter.1 h; exact ⟨Finset.mem_range.1 this.1, this.2⟩

lemma failsTo_eq {e : ℕ → ℕ} (h : InOrder t c n e) {j : ℕ} (hj : j < (allFails t c n).card) : failsTo t c n (t (e j)) = (Finset.range (j + 1)).image e ∧ Set.InjOn e (Finset.range (j + 1)) := by
  classical
  have mono : ∀ i i', i < (allFails t c n).card → t (e i) ≤ t (e i') → i' < (allFails t c n).card → i ≤ i' := fun i i' hi le hi' => by
    by_contra k; exact absurd (h.up _ _ (not_le.1 k) hi) le.not_gt
  constructor
  · ext k
    simp only [failsTo, Finset.mem_filter, Finset.mem_image, Finset.mem_range]
    constructor
    · rintro ⟨h1, h2, h3⟩
      obtain ⟨i, hi, rfl⟩ := h.all k (by simp only [allFails, Finset.mem_filter, Finset.mem_range]; exact ⟨h1, h2⟩)
      exact ⟨i, Nat.lt_succ_of_le (mono i j hi h3 hj), rfl⟩
    · rintro ⟨i, hi, rfl⟩
      have m := fails_of (h.is i (by omega))
      refine ⟨m.1, m.2, ?_⟩
      rcases (Nat.lt_succ_iff.1 hi).eq_or_lt with rfl | k
      · exact le_rfl
      · exact (h.up _ _ k hj).le
  · intro i hi i' hi' e'
    simp only [Finset.coe_range, mem_Iio] at hi hi'
    have q : t (e i) = t (e i') := by rw [e']
    exact le_antisymm (mono i i' (by omega) q.le (by omega)) (mono i' i (by omega) q.ge (by omega))

/-- The numbers on test at the failures are as Lemma D has them. -/
theorem onTest_order {e : ℕ → ℕ} (h : InOrder t c n e) : OnTest n (allFails t c n).card fun j => onTest t c n (t (e j)) := by
  classical
  refine ⟨fun i hi => ?_, fun i hi => onTest_pos (fails_of (h.is i hi)).1 (fails_of (h.is i hi)).2, fun i hi => ?_⟩
  · exact (Finset.card_filter_le _ _).trans (Finset.card_range n).le
  · have m := fails_of (h.is i (by omega))
    have lt := h.up i (i + 1) (by omega) hi
    refine Nat.succ_le_of_lt (Finset.card_lt_card (Finset.ssubset_iff_subset_ne.2 ⟨fun k hk => ?_, fun q => ?_⟩))
    · simp only [Finset.mem_filter] at hk ⊢
      exact ⟨hk.1, lt.le.trans hk.2.1, (EReal.coe_le_coe_iff.2 lt.le).trans hk.2.2⟩
    · have : e i ∈ (Finset.range n).filter fun k => t (e (i + 1)) ≤ t k ∧ (t (e (i + 1)) : EReal) ≤ c k := by
        rw [q]; exact Finset.mem_filter.2 ⟨Finset.mem_range.2 m.1, le_rfl, m.2⟩
      exact absurd (Finset.mem_filter.1 this).2.1 lt.not_ge

/-- The number of failures up to the `j`-th. -/
lemma failed_order {e : ℕ → ℕ} (h : InOrder t c n e) {j : ℕ} (hj : j < (allFails t c n).card) : failed t c n (t (e j)) = j + 1 := by
  classical
  obtain ⟨a, b⟩ := failsTo_eq h hj
  have : failed t c n (t (e j)) = (failsTo t c n (t (e j))).card := rfl
  rw [this, a, Finset.card_image_of_injOn b, Finset.card_range]

/-- The positions of the data are those of Lemma D. -/
theorem positions_agree {e : ℕ → ℕ} (h : InOrder t c n e) {j : ℕ} (hj : j < (allFails t c n).card) :
    chance t c n (t (e j)) = nelsonAt (fun j => onTest t c n (t (e j))) j ∧ kaplan t c n (t (e j)) = kaplanAt (fun j => onTest t c n (t (e j))) j ∧
      ∀ A B, order A B t c n (t (e j)) = orderAt A B n (fun j => onTest t c n (t (e j))) j := by
  classical
  obtain ⟨a, b⟩ := failsTo_eq h hj
  refine ⟨?_, ?_, fun A B => ?_⟩
  · unfold chance hazard nelsonAt sumTo
    have : ((Finset.range n).filter fun k => Fails t c k ∧ t k ≤ t (e j)) = failsTo t c n (t (e j)) := rfl
    rw [this, a, Finset.sum_image b]
  · unfold kaplan kaplanAt; rw [a, Finset.prod_image b]
  · unfold order orderAt; rw [a, Finset.prod_image b]
    have := order_closed n (fun j => onTest t c n (t (e j))) (j + 1)
    congr 2; linarith

/-! ## What is used of a rule -/

/-- A rule for the positions, from the ages, for `n` units, as a function of the age. -/
abbrev Position := (ℕ → ℝ) → (ℕ → EReal) → ℕ → ℝ → ℝ

/-- What the proof of Theorem 29 uses of it. -/
structure Rule (pos : Position) : Prop where
  /-- Lemma D. With `failed` failures up to the age, itself included. A last failure at the position 1 is left out. -/
  bounds : ∃ κ, 0 < κ ∧ κ ≤ 1 ∧ ∀ t c n, (∀ i j, t i = t j → i = j) → ∀ k ∈ allFails t c n, κ * ((failed t c n (t k) : ℝ) / n) ≤ pos t c n (t k) ∧
    (pos t c n (t k) < 1 → pos t c n (t k) ≤ 1 - κ * ((((allFails t c n).card : ℝ) - failed t c n (t k) + 1) / (allFails t c n).card))
  /-- while many are on test it is near Nelson-Aalen's -/
  near : ∃ M, ∀ t c n a, 2 ≤ onTest t c n a → ∀ z ≤ a, |pos t c n z - chance t c n z| ≤ M * ((n : ℝ) / (onTest t c n a : ℝ) ^ 2 + 1 / n)
  /-- up to the end of a test it is that of the complete sample -/
  stopped : ∀ t n (L z : ℝ), z ≤ L → pos t (fun _ => (L : EReal)) n z = pos t (fun _ => ⊤) n z

/-- From the bounds in the order of the failures to those of the data. -/
lemma bounds_of {pos : Position} {κ : ℝ} (hκ : 0 < κ) (h1 : κ ≤ 1) (h : ∀ t c n e, InOrder t c n e → ∀ j < (allFails t c n).card, κ * (((j : ℝ) + 1) / n) ≤ pos t c n (t (e j)) ∧
    (pos t c n (t (e j)) < 1 → pos t c n (t (e j)) ≤ 1 - κ * ((((allFails t c n).card : ℝ) - j) / (allFails t c n).card))) :
    ∃ κ, 0 < κ ∧ κ ≤ 1 ∧ ∀ t c n, (∀ i j, t i = t j → i = j) → ∀ k ∈ allFails t c n, κ * ((failed t c n (t k) : ℝ) / n) ≤ pos t c n (t k) ∧
      (pos t c n (t k) < 1 → pos t c n (t k) ≤ 1 - κ * ((((allFails t c n).card : ℝ) - failed t c n (t k) + 1) / (allFails t c n).card)) := by
  refine ⟨κ, hκ, h1, fun t c n inj k hk => ?_⟩
  obtain ⟨e, he⟩ := exists_order (c := c) (n := n) inj
  obtain ⟨j, hj, rfl⟩ := he.all k hk
  have := h t c n e he j hj
  rw [failed_order he hj]
  push_cast
  rwa [show ((allFails t c n).card : ℝ) - (j + 1) + 1 = (allFails t c n).card - j by ring]

open Classical in
/-- Up to the end of a test the failures and the numbers on test are those of the complete sample. -/
lemma stopped_same (t : ℕ → ℝ) (n : ℕ) {L z : ℝ} (hz : z ≤ L) : failsTo t (fun _ => (L : EReal)) n z = failsTo t (fun _ => ⊤) n z ∧ ∀ k ∈ failsTo t (fun _ => ⊤) n z, onTest t (fun _ => (L : EReal)) n (t k) = onTest t (fun _ => ⊤) n (t k) := by
  constructor
  · ext k; simp only [failsTo, Finset.mem_filter, Fails, le_top, true_and, EReal.coe_le_coe_iff]
    exact ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, h.2.trans hz, h.2⟩⟩
  · intro k hk
    have le : t k ≤ L := ((Finset.mem_filter.1 hk).2.2).trans hz
    unfold onTest
    congr 1; ext j; simp only [Finset.mem_filter, EReal.coe_le_coe_iff, le, le_top]

lemma prod_near {S : Finset ℕ} {f g : ℕ → ℝ} (hf : ∀ i ∈ S, 0 ≤ f i ∧ f i ≤ 1) (hg : ∀ i ∈ S, 0 ≤ g i ∧ g i ≤ 1) : |∏ i ∈ S, f i - ∏ i ∈ S, g i| ≤ ∑ i ∈ S, |f i - g i| := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | insert a S ha ih =>
    have ih := ih (fun i hi => hf i (Finset.mem_insert_of_mem hi)) fun i hi => hg i (Finset.mem_insert_of_mem hi)
    rw [Finset.prod_insert ha, Finset.prod_insert ha, Finset.sum_insert ha]
    have fa := hf a (Finset.mem_insert_self _ _)
    have p0 : 0 ≤ ∏ i ∈ S, g i := Finset.prod_nonneg fun i hi => (hg i (Finset.mem_insert_of_mem hi)).1
    have p1 : ∏ i ∈ S, g i ≤ 1 := Finset.prod_le_one₀ (fun i hi => (hg i (Finset.mem_insert_of_mem hi)).1) fun i hi => (hg i (Finset.mem_insert_of_mem hi)).2
    have e : f a * ∏ i ∈ S, f i - g a * ∏ i ∈ S, g i = f a * (∏ i ∈ S, f i - ∏ i ∈ S, g i) + (f a - g a) * ∏ i ∈ S, g i := by ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_of_nonneg fa.1, abs_of_nonneg p0]
    have := mul_le_mul fa.2 le_rfl (abs_nonneg (∏ i ∈ S, f i - ∏ i ∈ S, g i)) zero_le_one
    have := mul_le_mul_of_nonneg_left p1 (abs_nonneg (f a - g a))
    linarith

/-- A product whose factors are near `e ^ (-1 / Y)` is near `e ^ (-∑ 1 / Y)`, while many are on test. -/
lemma prod_chance {g : ℝ → ℝ} (g01 : ∀ y, 1 ≤ y → 0 ≤ g y ∧ g y ≤ 1) {M : ℝ} (hg : ∀ y, 1 ≤ y → |g y - exp (-(1 / y))| ≤ M / y ^ 2) (hM : 0 ≤ M) {a z : ℝ} (ha : 1 ≤ onTest t c n a) (hz : z ≤ a) :
    |(1 - ∏ k ∈ failsTo t c n z, g (onTest t c n (t k))) - chance t c n z| ≤ M * (n / (onTest t c n a : ℝ) ^ 2) := by
  classical
  have e : chance t c n z = 1 - ∏ k ∈ failsTo t c n z, exp (-(1 / (onTest t c n (t k) : ℝ))) := by
    rw [← exp_sum, Finset.sum_neg_distrib]; rfl
  have a0 : (1:ℝ) ≤ onTest t c n a := by exact_mod_cast ha
  have y : ∀ k ∈ failsTo t c n z, (onTest t c n a : ℝ) ≤ onTest t c n (t k) := fun k hk => by
    exact_mod_cast onTest_anti n (((Finset.mem_filter.1 hk).2.2).trans hz)
  rw [e, show ∀ x y : ℝ, 1 - x - (1 - y) = -(x - y) from fun x y => by ring, abs_neg]
  refine (prod_near (fun k hk => g01 _ (a0.trans (y k hk))) fun k _ => ⟨(exp_pos _).le, exp_le_one_iff.2 (neg_nonpos.2 (by positivity))⟩).trans ?_
  refine (Finset.sum_le_card_nsmul _ _ (M / (onTest t c n a : ℝ) ^ 2) fun k hk => ?_).trans ?_
  · refine (hg _ (a0.trans (y k hk))).trans (div_le_div_of_nonneg_left hM (by positivity) (pow_le_pow_left₀ (by linarith) (y k hk) 2))
  · rw [nsmul_eq_mul, show M * (n / (onTest t c n a : ℝ) ^ 2) = n * (M / (onTest t c n a : ℝ) ^ 2) by ring]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    exact_mod_cast (Finset.card_filter_le _ _).trans (Finset.card_range n).le

lemma exp_near {y : ℝ} (hy : 1 ≤ y) : |1 - 1 / y - exp (-(1 / y))| ≤ 1 / y ^ 2 := by
  have h1 : |(-(1 / y))| ≤ 1 := by rw [abs_neg, abs_of_nonneg (by positivity), div_le_one (by linarith)]; exact hy
  have := abs_exp_sub_one_sub_id_le h1
  rw [neg_sq, div_pow, one_pow] at this
  rw [abs_sub_comm]
  calc _ = |exp (-(1 / y)) - 1 - -(1 / y)| := by congr 1; ring
    _ ≤ _ := this

lemma first_part {n Y : ℝ} (hn : 0 ≤ n) : n / Y ^ 2 ≤ n / Y ^ 2 + 1 / n := by
  have : 0 ≤ 1 / n := by positivity
  linarith

/-- Nelson-Aalen's positions, which are Fleming-Harrington's where no two failures are at one age. -/
theorem nelson_rule : Rule chance where
  bounds := bounds_of (exp_pos (-1)) (exp_le_one_iff.2 (by norm_num)) fun t c n e he j hj => by
    rw [(positions_agree he hj).1]
    have := positions_nelson (onTest_order he) hj
    exact ⟨this.1, fun _ => this.2⟩
  near := ⟨0, fun t c n a _ z _ => by simp⟩
  stopped t n L z hz := by
    classical
    obtain ⟨a, b⟩ := stopped_same t n hz
    have : hazard t (fun _ => (L : EReal)) n z = hazard t (fun _ => ⊤) n z := by
      change ∑ k ∈ failsTo t (fun _ => (L : EReal)) n z, _ = ∑ k ∈ failsTo t (fun _ => ⊤) n z, _
      rw [a]; exact Finset.sum_congr rfl fun k hk => by rw [b k hk]
    unfold chance; rw [this]

/-- Kaplan-Meier's. -/
theorem kaplan_rule : Rule kaplan where
  bounds := bounds_of (by norm_num : (0:ℝ) < 1 / 2) (by norm_num) fun t c n e he j hj => by
    have ag := (positions_agree he hj).2.1
    rw [ag]
    have := positions_kaplan (onTest_order he) hj
    refine ⟨this.1, fun lt => this.2 fun one => ?_⟩
    unfold kaplanAt at lt
    simp only [Finset.prod_range_succ, one] at lt
    simp at lt
  near := ⟨1, fun t c n a ha z hz => by
    have g01 : ∀ y : ℝ, 1 ≤ y → 0 ≤ 1 - 1 / y ∧ 1 - 1 / y ≤ 1 := fun y hy => by
      have a : 0 ≤ 1 / y := by positivity
      have b : 1 / y ≤ 1 := by rw [div_le_one (by linarith)]; exact hy
      constructor <;> linarith
    have := prod_chance (g := fun y => 1 - 1 / y) (t := t) (c := c) (n := n) (M := 1) g01 (fun y hy => exp_near hy) zero_le_one (show 1 ≤ onTest t c n a by omega) hz
    refine this.trans ?_
    rw [one_mul, one_mul]; exact first_part n.cast_nonneg⟩
  stopped t n L z hz := by
    obtain ⟨a, b⟩ := stopped_same t n hz
    unfold kaplan; rw [a]; congr 1; exact Finset.prod_congr rfl fun k hk => by rw [b k hk]

/-- Those of the mean order numbers, `(ρ - A) / (n + B)` with `A < 1` and `A + B > 0`. -/
theorem order_rule {A B : ℝ} (hA : A < 1) (hAB : 0 < A + B) : Rule (order A B) where
  bounds := bounds_of (orderKappa_range hA hAB).1 (orderKappa_range hA hAB).2 fun t c n e he j hj => by
    rw [(positions_agree he hj).2.2]
    have := positions_order hA hAB (onTest_order he) hj
    exact ⟨this.1, fun _ => this.2⟩
  near := by
    have d0 : 0 < 1 - max A 0 := by linarith [max_lt hA one_pos]
    refine ⟨2 + (1 + |B| + |A|) / (1 - max A 0), fun t c n a ha z hz => ?_⟩
    have n1 : (1:ℝ) ≤ n := by
      have : onTest t c n a ≤ n := (Finset.card_filter_le _ _).trans (Finset.card_range n).le
      exact_mod_cast (show 1 ≤ n by omega)
    have nB : n * (1 - max A 0) ≤ n + B := by nlinarith [le_max_left A 0, le_max_right A 0]
    have nB0 : 0 < (n:ℝ) + B := (mul_pos (by linarith) d0).trans_le nB
    have one := prod_chance (g := fun y => y / (y + 1)) (t := t) (c := c) (n := n) (M := 2) (fun y hy => ⟨by positivity, by rw [div_le_one (by linarith)]; linarith⟩) (fun y hy => by
      have a := exp_near hy
      have b : |y / (y + 1) - (1 - 1 / y)| ≤ 1 / y ^ 2 := by
        have : y / (y + 1) - (1 - 1 / y) = 1 / (y * (y + 1)) := by field_simp; ring
        rw [this, abs_of_nonneg (by positivity)]
        exact one_div_le_one_div_of_le (by positivity) (by nlinarith)
      have := abs_sub_le (y / (y + 1)) (1 - 1 / y) (exp (-(1 / y)))
      rw [show 2 / y ^ 2 = 1 / y ^ 2 + 1 / y ^ 2 by ring]; linarith) zero_le_two (show 1 ≤ onTest t c n a by omega) hz
    set q := ∏ k ∈ failsTo t c n z, ((onTest t c n (t k) : ℝ) / (onTest t c n (t k) + 1)) with hq
    have p0 : 0 ≤ q := Finset.prod_nonneg fun _ _ => by positivity
    have p1 : q ≤ 1 := Finset.prod_le_one₀ (fun _ _ => by positivity) fun _ _ => by rw [div_le_one (by positivity)]; linarith
    have two : |order A B t c n z - (1 - q)| ≤ (1 + |B| + |A|) / (1 - max A 0) * (1 / n) := by
      have e : order A B t c n z - (1 - q) = ((1 - B) * (1 - q) - A) / (n + B) := by unfold order; rw [← hq]; field_simp; ring
      rw [e, abs_div, abs_of_pos nB0, div_mul_div_comm, mul_one]
      refine div_le_div₀ (by positivity) ?_ (by positivity) (by linarith)
      refine (abs_sub _ _).trans ?_
      rw [abs_mul, abs_of_nonneg (show 0 ≤ 1 - q by linarith)]
      have b1 : |1 - B| ≤ 1 + |B| := by have := abs_sub (1:ℝ) B; rwa [abs_one] at this
      have := mul_le_mul b1 (show 1 - q ≤ 1 by linarith) (by linarith) (by positivity)
      linarith
    have tri := abs_sub_le (order A B t c n z) (1 - q) (chance t c n z)
    have k0 : 0 ≤ (1 + |B| + |A|) / (1 - max A 0) := by positivity
    have q0 : 0 ≤ (n:ℝ) / (onTest t c n a : ℝ) ^ 2 := by positivity
    have q1 : 0 ≤ 1 / (n:ℝ) := by positivity
    calc _ ≤ _ := tri
      _ ≤ (1 + |B| + |A|) / (1 - max A 0) * (1 / n) + 2 * (n / (onTest t c n a : ℝ) ^ 2) := add_le_add two one
      _ ≤ _ := by nlinarith [mul_nonneg k0 q0]
  stopped t n L z hz := by
    obtain ⟨a, b⟩ := stopped_same t n hz
    unfold order; rw [a]; congr 4; exact Finset.prod_congr rfl fun k hk => by rw [b k hk]

end Surpyval.OtherMeasuresPlotData

#print axioms Surpyval.OtherMeasuresPlotData.positions_agree
#print axioms Surpyval.OtherMeasuresPlotData.nelson_rule
#print axioms Surpyval.OtherMeasuresPlotData.kaplan_rule
#print axioms Surpyval.OtherMeasuresPlotData.order_rule
