import SurpyvalProofs.MassesOnSets

/-!
# Windows: when there is a best answer

Theorems 9, 11 and 27 of `docs/proofs/nonparametric.rst`. The definitions are in `NonparametricData.lean`, under "Windows".

The first half is about masses on finitely many pieces. The second carries it over to any distribution on any space.
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι]

/-! ## Masses on finitely many pieces -/

section Pieces

variable {κ : Type*} [Fintype κ] {S W : ι → Set κ} {n : ι → ℝ} {p q : κ → ℝ}

open Classical in
/-- The mass of the pieces in `A`. -/
noncomputable def massOf (p : κ → ℝ) (A : Set κ) : ℝ := ∑ y, if y ∈ A then p y else 0

/-- The likelihood of masses. -/
noncomputable def pieceLik (S W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) : ℝ := ∏ i, (massOf p (S i) / massOf p (W i)) ^ n i

/-- Best masses. Their sum does not matter. -/
def PieceBest (S W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) : Prop :=
  (∀ y, 0 ≤ p y) ∧ (∀ i, 0 < massOf p (W i)) ∧
    ∀ q : κ → ℝ, (∀ y, 0 ≤ q y) → (∀ i, 0 < massOf q (W i)) → pieceLik S W n q ≤ pieceLik S W n p

lemma massOf_nonneg (hp : ∀ y, 0 ≤ p y) (A : Set κ) : 0 ≤ massOf p A :=
  Finset.sum_nonneg fun y _ => by split_ifs; exacts [hp y, le_rfl]

lemma massOf_mono (hp : ∀ y, 0 ≤ p y) {A B : Set κ} (h : A ⊆ B) : massOf p A ≤ massOf p B :=
  Finset.sum_le_sum fun y _ => by
    by_cases ha : y ∈ A
    · simp [ha, h ha]
    · rw [ite_eq_right ha]; split_ifs; exacts [hp y, le_rfl]

lemma le_massOf (hp : ∀ y, 0 ≤ p y) {A : Set κ} {y : κ} (hy : y ∈ A) : p y ≤ massOf p A := by
  classical
  have := Finset.single_le_sum (f := fun y => if y ∈ A then p y else 0) (fun z _ => by split_ifs; exacts [hp z, le_rfl]) (Finset.mem_univ y)
  rw [massOf]
  simpa [hy] using this

lemma massOf_pos (hp : ∀ y, 0 ≤ p y) {A : Set κ} : 0 < massOf p A ↔ ∃ y ∈ A, 0 < p y := by
  constructor
  · intro h
    by_contra hc
    push Not at hc
    refine h.ne' (Finset.sum_eq_zero fun y _ => ?_)
    split_ifs with hy
    exacts [le_antisymm (hc y hy) (hp y), rfl]
  · rintro ⟨y, hy, h⟩
    exact h.trans_le (le_massOf hp hy)

lemma continuous_massOf (A : Set κ) : Continuous fun p : κ → ℝ => massOf p A :=
  continuous_finsetSum _ fun y _ => by split_ifs; exacts [continuous_apply y, continuous_const]

/-- One factor for all pieces of a window changes no ratio. -/
lemma massOf_scale {A : Set κ} {a : ℝ} (h : ∀ y ∈ A, q y = a * p y) : massOf q A = a * massOf p A := by
  rw [massOf, massOf, Finset.mul_sum]
  exact Finset.sum_congr rfl fun y _ => by split_ifs with hy; exacts [h y hy, (mul_zero a).symm]

lemma pieceLik_scale (hSW : ∀ i, S i ⊆ W i) {a : ι → ℝ} (ha : ∀ i, 0 < a i) (h : ∀ i, ∀ y ∈ W i, q y = a i * p y) :
    pieceLik S W n q = pieceLik S W n p := by
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [massOf_scale (h i), massOf_scale fun y hy => h i y (hSW i hy), mul_div_mul_left _ _ (ha i).ne']

omit [Fintype ι] in
lemma ratio_mem (hSW : ∀ i, S i ⊆ W i) (hp : ∀ y, 0 ≤ p y) (i : ι) :
    0 ≤ massOf p (S i) / massOf p (W i) ∧ massOf p (S i) / massOf p (W i) ≤ 1 :=
  ⟨div_nonneg (massOf_nonneg hp _) (massOf_nonneg hp _), div_le_one_of_le₀ (massOf_mono hp (hSW i)) (massOf_nonneg hp _)⟩

lemma pieceLik_pos (hSW : ∀ i, S i ⊆ W i) (hp : ∀ y, 0 ≤ p y) (h : ∀ i, 0 < massOf p (S i)) : 0 < pieceLik S W n p :=
  Finset.prod_pos fun i _ => Real.rpow_pos_of_pos (div_pos (h i) ((h i).trans_le (massOf_mono hp (hSW i)))) _

lemma support_pos (hn : ∀ i, 0 < n i) (hp : ∀ y, 0 ≤ p y) (h : 0 < pieceLik S W n p) (i : ι) : 0 < massOf p (S i) := by
  refine lt_of_le_of_ne (massOf_nonneg hp _) fun e => h.ne' (Finset.prod_eq_zero (Finset.mem_univ i) ?_)
  rw [← e, zero_div, Real.zero_rpow (hn i).ne']

/-- Each row's ratio, to its power, is at least the likelihood: the others are at most 1. -/
lemma pieceLik_le_one_row (hSW : ∀ i, S i ⊆ W i) (hn : ∀ i, 0 < n i) (hp : ∀ y, 0 ≤ p y) (i : ι) :
    pieceLik S W n p ≤ (massOf p (S i) / massOf p (W i)) ^ n i := by
  classical
  rw [pieceLik, ← Finset.mul_prod_erase _ _ (Finset.mem_univ i)]
  refine mul_le_of_le_one_right (Real.rpow_nonneg (ratio_mem hSW hp i).1 _) (Finset.prod_le_one₀ (fun j _ => ?_) fun j _ => ?_)
  · exact Real.rpow_nonneg (ratio_mem hSW hp j).1 _
  · exact Real.rpow_le_one (ratio_mem hSW hp j).1 (ratio_mem hSW hp j).2 (hn j).le

/-! ### A best answer from closed sets, block by block

`b` gives each piece a block, and `c` each row: its window lies in its block. With one block this is Theorem 9. -/

variable {β : Type*} {b : κ → β} {c : ι → β}

open Classical in
/-- The mass of the block of `y`. -/
noncomputable def blockMass (b : κ → β) (p : κ → ℝ) (y : κ) : ℝ := massOf p {z | b z = b y}

/-- Masses that have the sum 1 in each block, and a likelihood of `d` or more as far as one row can tell. -/
def Level (S W : ι → Set κ) (n : ι → ℝ) (b : κ → β) (d : ℝ) : Set (κ → ℝ) :=
  {p | (∀ y, 0 ≤ p y) ∧ (∀ y, blockMass b p y = 1) ∧ ∀ i, d * massOf p (W i) ^ n i ≤ massOf p (S i) ^ n i}

omit [Fintype ι] in
lemma isCompact_level (hn : ∀ i, 0 < n i) (d : ℝ) : IsCompact (Level S W n b d) := by
  classical
  refine (isCompact_univ_pi fun _ : κ => isCompact_Icc (a := (0 : ℝ)) (b := 1)).of_isClosed_subset ?_ fun p hp y _ => ⟨hp.1 y, ?_⟩
  · have e : Level S W n b d = (⋂ y, {p | 0 ≤ p y}) ∩ (⋂ y, {p | blockMass b p y = 1}) ∩ ⋂ i, {p | d * massOf p (W i) ^ n i ≤ massOf p (S i) ^ n i} := by
      ext p; simp [Level, and_assoc]
    rw [e]
    refine ((isClosed_iInter fun y => isClosed_le continuous_const (continuous_apply y)).inter
      (isClosed_iInter fun y => isClosed_eq (continuous_massOf _) continuous_const)).inter (isClosed_iInter fun i => ?_)
    exact isClosed_le (continuous_const.mul ((continuous_massOf _).rpow_const fun _ => Or.inr (hn i).le))
      ((continuous_massOf _).rpow_const fun _ => Or.inr (hn i).le)
  · rw [← hp.2.1 y]; exact le_massOf hp.1 (show y ∈ {z | b z = b y} from rfl)

omit [Fintype ι] in
/-- **The heart of Theorem 9.** If in each block every closed set that is not empty meets every window, no window of masses in `Level` is empty. -/
lemma window_pos (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i) (hc : ∀ i, ∀ y ∈ W i, b y = c i)
    (hA : ∀ (i : ι) (A : Set κ), A.Nonempty → (∀ y ∈ A, b y = c i) → ClosedSet S W A → (W i ∩ A).Nonempty)
    {d : ℝ} (hd : 0 < d) (hp : p ∈ Level S W n b d) (i : ι) : 0 < massOf p (W i) := by
  obtain ⟨h0, h1, h2⟩ := hp
  obtain ⟨y, hy⟩ := hS i
  have hby := hc i y (hSW i hy)
  obtain ⟨z, hz, hz0⟩ := (massOf_pos h0).1 (show 0 < massOf p {z | b z = b y} by have := h1 y; rw [blockMass] at this; rw [this]; exact one_pos)
  obtain ⟨w, hw, hwA⟩ := hA i {z | 0 < p z ∧ b z = c i} ⟨z, hz0, hz.trans hby⟩ (fun _ h => h.2) (by
    rintro j ⟨w, hw, hw0, hwb⟩
    have hWj := (massOf_pos h0).2 ⟨w, hw, hw0⟩
    have hSj : 0 < massOf p (S j) := by
      refine lt_of_le_of_ne (massOf_nonneg h0 _) fun e => ?_
      have := h2 j
      rw [← e, Real.zero_rpow (hn j).ne'] at this
      exact absurd this (not_le.2 (mul_pos hd (Real.rpow_pos_of_pos hWj _)))
    obtain ⟨u, hu, hu0⟩ := (massOf_pos h0).1 hSj
    exact ⟨u, hu, hu0, (hc j u (hSW j hu)).trans ((hc j w hw).symm.trans hwb)⟩)
  exact (massOf_pos h0).2 ⟨w, hw, hwA.1⟩

/-- Masses put to the sum 1 in every block have the same likelihood. -/
lemma exists_rescaled (hSW : ∀ i, S i ⊆ W i) (hn : ∀ i, 0 < n i) (hc : ∀ i, ∀ y ∈ W i, b y = c i)
    (hcov : ∀ y, ∃ i, y ∈ S i) (hq : ∀ y, 0 ≤ q y) (h : 0 < pieceLik S W n q) :
    ∃ p, p ∈ Level S W n b (pieceLik S W n q) ∧ (∀ i, 0 < massOf p (S i)) ∧ pieceLik S W n p = pieceLik S W n q := by
  have hs := support_pos hn hq h
  have hb : ∀ y, 0 < blockMass b q y := fun y => by
    obtain ⟨i, hi⟩ := hcov y
    refine (hs i).trans_le (massOf_mono hq fun z hz => ?_)
    exact (hc i z (hSW i hz)).trans (hc i y (hSW i hi)).symm
  have hsame : ∀ {y z}, b y = b z → blockMass b q y = blockMass b q z := fun {y z} e => by rw [blockMass, blockMass, e]
  let p : κ → ℝ := fun y => (blockMass b q y)⁻¹ * q y
  have p0 : ∀ y, 0 ≤ p y := fun y => mul_nonneg (inv_nonneg.2 (hb y).le) (hq y)
  have ps : ∀ i, 0 < massOf p (S i) := fun i => by
    obtain ⟨y, hy, hy0⟩ := (massOf_pos hq).1 (hs i)
    exact (massOf_pos p0).2 ⟨y, hy, mul_pos (inv_pos.2 (hb y)) hy0⟩
  have he : pieceLik S W n p = pieceLik S W n q := by
    have hy : ∀ i, ∃ y, y ∈ S i := fun i => by obtain ⟨y, hy, _⟩ := (massOf_pos hq).1 (hs i); exact ⟨y, hy⟩
    choose y hy using hy
    refine pieceLik_scale hSW (a := fun i => (blockMass b q (y i))⁻¹) (fun i => inv_pos.2 (hb _)) fun i z hz => ?_
    show (blockMass b q z)⁻¹ * q z = _
    rw [hsame ((hc i z hz).trans (hc i _ (hSW i (hy i))).symm)]
  refine ⟨p, ⟨p0, fun y => ?_, fun i => ?_⟩, ps, he⟩
  · have : massOf p {z | b z = b y} = (blockMass b q y)⁻¹ * massOf q {z | b z = b y} :=
      massOf_scale fun z hz => by show (blockMass b q z)⁻¹ * q z = _; rw [hsame hz]
    rw [blockMass, this]; exact inv_mul_cancel₀ (hb y).ne'
  · have hW : 0 < massOf p (W i) := (ps i).trans_le (massOf_mono p0 (hSW i))
    have := pieceLik_le_one_row (n := n) hSW hn p0 i
    rw [he, Real.div_rpow (ps i).le hW.le, le_div_iff₀ (Real.rpow_pos_of_pos hW _)] at this
    exact this

lemma pieceLik_one_pos (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) : 0 < pieceLik S W n fun _ : κ => 1 :=
  pieceLik_pos hSW (fun _ => zero_le_one) fun i => (massOf_pos fun _ => zero_le_one).2 ⟨_, (hS i).some_mem, one_pos⟩

/-- Theorem 9 in each block: a best answer, with the sum 1 in each. -/
theorem exists_pieceBest (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i) (hc : ∀ i, ∀ y ∈ W i, b y = c i)
    (hcov : ∀ y, ∃ i, y ∈ S i)
    (hA : ∀ (i : ι) (A : Set κ), A.Nonempty → (∀ y ∈ A, b y = c i) → ClosedSet S W A → (W i ∩ A).Nonempty) :
    ∃ p, PieceBest S W n p ∧ ∀ y, blockMass b p y = 1 := by
  have h1 := pieceLik_one_pos (n := n) hSW hS
  obtain ⟨p1, hp1, -, he1⟩ := exists_rescaled hSW hn hc hcov (fun _ => zero_le_one) h1
  set d := pieceLik S W n fun _ => 1
  have hW : ∀ p ∈ Level S W n b d, ∀ i, 0 < massOf p (W i) := fun p hp => window_pos hSW hS hn hc hA h1 hp
  have hcont : ContinuousOn (pieceLik S W n) (Level S W n b d) :=
    continuousOn_finsetProd _ fun i _ => ((continuous_massOf _).continuousOn.div (continuous_massOf _).continuousOn fun p hp => (hW p hp i).ne').rpow_const
      fun _ _ => Or.inr (hn i).le
  obtain ⟨p, hp, hmax⟩ := (isCompact_level hn d).exists_isMaxOn ⟨p1, hp1⟩ hcont
  have hd : d ≤ pieceLik S W n p := he1 ▸ hmax hp1
  refine ⟨p, ⟨hp.1, hW p hp, fun q hq _ => ?_⟩, hp.2.1⟩
  rcases le_or_gt (pieceLik S W n q) d with h | h
  · exact h.trans hd
  · obtain ⟨r, hr, -, hre⟩ := exists_rescaled hSW hn hc hcov hq (h1.trans h)
    rw [← hre]
    refine hmax (show r ∈ Level S W n b d from ⟨hr.1, hr.2.1, fun i => le_trans ?_ (hr.2.2 i)⟩)
    exact mul_le_mul_of_nonneg_right h.le (Real.rpow_nonneg (massOf_nonneg hr.1 _) _)

/-- Theorem 9, second half: the masses with the sum 1 and a likelihood of `d` or more are a closed and bounded set, and on it every window has a mass above some number above 0. -/
theorem level_compact (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i)
    (hA : ∀ A : Set κ, A.Nonempty → ClosedSet S W A → ∀ i, (W i ∩ A).Nonempty) {d : ℝ} (hd : 0 < d) :
    IsCompact {p | IsMasses p ∧ (∀ i, 0 < massOf p (W i)) ∧ d ≤ pieceLik S W n p} ∧
      ∃ e > 0, ∀ p, IsMasses p → (∀ i, 0 < massOf p (W i)) → d ≤ pieceLik S W n p → ∀ i, e ≤ massOf p (W i) := by
  classical
  let b : κ → Unit := fun _ => ()
  have hb : ∀ p : κ → ℝ, ∀ y, blockMass b p y = ∑ z, p z := fun p y => by simp [blockMass, massOf, b]
  have hK : ∀ p ∈ Level S W n b d, ∀ i, 0 < massOf p (W i) := fun p hp =>
    window_pos (c := fun _ => ()) hSW hS hn (fun _ _ _ => rfl) (fun i A h1 _ h3 => hA A h1 h3 i) hd hp
  have hcont : ContinuousOn (pieceLik S W n) (Level S W n b d) :=
    continuousOn_finsetProd _ fun i _ => ((continuous_massOf _).continuousOn.div (continuous_massOf _).continuousOn fun p hp => (hK p hp i).ne').rpow_const
      fun _ _ => Or.inr (hn i).le
  have hsub : ∀ p, IsMasses p → (∀ i, 0 < massOf p (W i)) → d ≤ pieceLik S W n p → p ∈ Level S W n b d := fun p h1 h2 h3 =>
    ⟨h1.1, fun y => (hb p y).trans h1.2, fun i => by
      have := h3.trans (pieceLik_le_one_row (n := n) hSW hn h1.1 i)
      rwa [Real.div_rpow (massOf_nonneg h1.1 _) (h2 i).le, le_div_iff₀ (Real.rpow_pos_of_pos (h2 i) _)] at this⟩
  rcases isEmpty_or_nonempty κ with hκ | ⟨⟨y0⟩⟩
  · refine ⟨(Set.toFinite _).isCompact, 1, one_pos, fun p h1 => ?_⟩
    simp [IsMasses] at h1
  have hcK := isCompact_level (S := S) (W := W) (b := b) hn d
  constructor
  · have e : {p | IsMasses p ∧ (∀ i, 0 < massOf p (W i)) ∧ d ≤ pieceLik S W n p} = Level S W n b d ∩ pieceLik S W n ⁻¹' Ici d := by
      ext p
      exact ⟨fun h => ⟨hsub p h.1 h.2.1 h.2.2, h.2.2⟩, fun h => ⟨⟨h.1.1, (hb p y0).symm.trans (h.1.2.1 y0)⟩, hK p h.1, h.2⟩⟩
    rw [e]
    exact hcK.of_isClosed_subset (hcont.preimage_isClosed_of_isClosed hcK.isClosed isClosed_Ici) inter_subset_left
  · have one : ∀ i, ∃ e > 0, ∀ p ∈ Level S W n b d, e ≤ massOf p (W i) := fun i => by
      rcases (Level S W n b d).eq_empty_or_nonempty with h | h
      · exact ⟨1, one_pos, by simp [h]⟩
      · obtain ⟨p, hp, hm⟩ := hcK.exists_isMinOn h (continuous_massOf (W i)).continuousOn
        exact ⟨_, hK p hp i, fun q hq => hm hq⟩
    choose e he hle using one
    rcases isEmpty_or_nonempty ι with hi | hi
    · exact ⟨1, one_pos, fun _ _ _ _ i => isEmptyElim i⟩
    · refine ⟨Finset.univ.inf' Finset.univ_nonempty e, (Finset.lt_inf'_iff _).2 fun i _ => he i, fun p h1 h2 h3 i => ?_⟩
      exact (Finset.inf'_le _ (Finset.mem_univ i)).trans (hle i p (hsub p h1 h2 h3))

end Pieces

/-! ## Any distribution

One point stands for each piece: the points that lie in the same supports and the same windows. -/

section Measures

variable {X : Type*} [MeasurableSpace X] {S W : ι → Set X} {n : ι → ℝ} {P Q : Measure X}

/-- The supports and windows that hold the point `x`. -/
def piece (S W : ι → Set X) (x : X) : Set (ι ⊕ ι) := seen (Sum.elim S W) x

/-- `T` has one point for each piece that lies in a support, and no others. -/
structure IsPieces (S W : ι → Set X) (T : Finset X) : Prop where
  inside : ∀ y ∈ T, ∃ i, y ∈ S i
  covers : ∀ x, (∃ i, x ∈ S i) → ∃ y ∈ T, piece S W x = piece S W y
  distinct : ∀ y ∈ T, ∀ z ∈ T, piece S W y = piece S W z → y = z

omit [Fintype ι] [MeasurableSpace X] in
lemma piece_iff {x y : X} (h : piece S W x = piece S W y) (i : ι) : (x ∈ S i ↔ y ∈ S i) ∧ (x ∈ W i ↔ y ∈ W i) :=
  ⟨by simpa [piece, seen] using Set.ext_iff.1 h (Sum.inl i), by simpa [piece, seen] using Set.ext_iff.1 h (Sum.inr i)⟩

omit [MeasurableSpace X] in
lemma exists_pieces (S W : ι → Set X) : ∃ T : Finset X, IsPieces S W T := by
  classical
  let U : Set X := {x | ∃ i, x ∈ S i}
  have hf : (piece S W '' U).Finite := Set.toFinite _
  have hr : ∀ s ∈ hf.toFinset, ∃ x ∈ U, piece S W x = s := fun s hs => by simpa using hs
  choose g hg hge using hr
  refine ⟨hf.toFinset.attach.image fun s => g s.1 s.2, fun y hy => ?_, fun x hx => ?_, fun y hy z hz e => ?_⟩
  · obtain ⟨s, -, rfl⟩ := Finset.mem_image.1 hy; exact hg s.1 s.2
  · have hs : piece S W x ∈ hf.toFinset := hf.mem_toFinset.2 ⟨x, hx, rfl⟩
    exact ⟨_, Finset.mem_image.2 ⟨⟨_, hs⟩, Finset.mem_attach _ _, rfl⟩, (hge _ hs).symm⟩
  · obtain ⟨⟨s, hs⟩, -, rfl⟩ := Finset.mem_image.1 hy; obtain ⟨⟨t, ht⟩, -, rfl⟩ := Finset.mem_image.1 hz
    dsimp only at e ⊢
    rw [hge s hs, hge t ht] at e; subst e; rfl

/-- The masses that `P` has on the pieces. -/
noncomputable def pieceMass (S W : ι → Set X) (T : Finset X) (P : Measure X) : T → ℝ := fun y => P.real {x | piece S W x = piece S W y}

/-- A set of the points of `T`. -/
abbrev on (T : Finset X) (A : ι → Set X) : ι → Set T := fun i => {y | (y : X) ∈ A i}

lemma measurableSet_piece (h : IsWindows S W n) (y : X) : MeasurableSet {x | piece S W x = piece S W y} :=
  measurableSet_seen (B := Sum.elim S W) (by rintro (i | i); exacts [h.measS i, h.measW i]) {piece S W y}

lemma pieceMass_real [IsFiniteMeasure P] (h : IsWindows S W n) {T : Finset X} (hT : IsPieces S W T) {A : Set X}
    (hA : ∀ x y, piece S W x = piece S W y → (x ∈ A ↔ y ∈ A)) :
    massOf (pieceMass S W T P) {y | (y : X) ∈ A} = P.real (A ∩ {x | ∃ i, x ∈ S i}) := by
  classical
  have e : A ∩ {x | ∃ i, x ∈ S i} = ⋃ y ∈ Finset.univ.filter fun y : T => (y : X) ∈ A, {x | piece S W x = piece S W y} := by
    ext x
    simp only [mem_inter_iff, mem_ofPred_eq, Finset.mem_filter, Finset.mem_univ, true_and, mem_iUnion, exists_prop]
    constructor
    · rintro ⟨hx, hU⟩
      obtain ⟨y, hy, he⟩ := hT.covers x hU
      exact ⟨⟨y, hy⟩, (hA x y he).1 hx, he⟩
    · rintro ⟨y, hy, he⟩
      obtain ⟨i, hi⟩ := hT.inside y y.2
      exact ⟨(hA x y he).2 hy, i, (piece_iff he i).1.2 hi⟩
  rw [e, measureReal_biUnion_finset (f := fun y : T => {x | piece S W x = piece S W y}) (fun y _ z _ hyz => ?_) fun y _ => measurableSet_piece h y, massOf, Finset.sum_filter]
  · exact Finset.sum_congr rfl fun y _ => rfl
  · refine Set.disjoint_left.2 fun x hx hx' => hyz (Subtype.ext (hT.distinct y y.2 z z.2 ?_))
    exact (show piece S W x = _ from hx).symm.trans hx'

lemma pieceMass_S [IsFiniteMeasure P] (h : IsWindows S W n) {T : Finset X} (hT : IsPieces S W T) (i : ι) :
    massOf (pieceMass S W T P) (on T S i) = P.real (S i) := by
  rw [pieceMass_real h hT fun x y e => (piece_iff e i).1, inter_eq_left.2 (show S i ⊆ {x | ∃ i, x ∈ S i} from fun x hx => ⟨i, hx⟩)]

lemma pieceMass_W [IsFiniteMeasure P] (h : IsWindows S W n) {T : Finset X} (hT : IsPieces S W T) (i : ι) :
    massOf (pieceMass S W T P) (on T W i) ≤ P.real (W i) := by
  rw [pieceMass_real h hT fun x y e => (piece_iff e i).2]
  exact measureReal_mono inter_subset_left

lemma windowLik_nonneg : 0 ≤ windowLik S W n P :=
  Finset.prod_nonneg fun _ _ => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _

lemma windowLik_support (h : IsWindows S W n) (hP : 0 < windowLik S W n P) (i : ι) : 0 < P.real (S i) := by
  refine lt_of_le_of_ne measureReal_nonneg fun e => hP.ne' (Finset.prod_eq_zero (Finset.mem_univ i) ?_)
  rw [← e, zero_div, Real.zero_rpow (h.n_pos i).ne']

/-- No distribution does better than its masses on the pieces. -/
lemma windowLik_le [IsFiniteMeasure P] (h : IsWindows S W n) {T : Finset X} (hT : IsPieces S W T) (hP : 0 < windowLik S W n P) :
    (∀ i, 0 < massOf (pieceMass S W T P) (on T W i)) ∧ windowLik S W n P ≤ pieceLik (on T S) (on T W) n (pieceMass S W T P) := by
  have p0 : ∀ y, 0 ≤ pieceMass S W T P y := fun _ => measureReal_nonneg
  have hW : ∀ i, 0 < massOf (pieceMass S W T P) (on T W i) := fun i =>
    ((pieceMass_S (P := P) h hT i).symm ▸ windowLik_support h hP i).trans_le (massOf_mono p0 fun y hy => h.sub i hy)
  refine ⟨hW, Finset.prod_le_prod₀ (fun i _ => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _) fun i _ => ?_⟩
  refine Real.rpow_le_rpow (div_nonneg measureReal_nonneg measureReal_nonneg) ?_ (h.n_pos i).le
  rw [pieceMass_S h hT]
  exact div_le_div_of_nonneg_left measureReal_nonneg (hW i) (pieceMass_W h hT i)

/-- Masses as a distribution on the points of `T`. -/
lemma exists_measure [Nonempty ι] (h : IsWindows S W n) {T : Finset X} {p : T → ℝ} (hp : ∀ y, 0 ≤ p y) (hW : ∀ i, 0 < massOf p (on T W i)) :
    ∃ Q : Measure X, IsProbabilityMeasure Q ∧ (∀ i, 0 < Q.real (W i)) ∧ windowLik S W n Q = pieceLik (on T S) (on T W) n p ∧
      ∀ A, MeasurableSet A → Q.real A = (∑ y, p y)⁻¹ * massOf p {y | (y : X) ∈ A} := by
  classical
  have hs : 0 < ∑ y, p y := by
    obtain ⟨y, -, hy⟩ := (massOf_pos hp).1 (hW (Classical.arbitrary ι))
    exact Finset.sum_pos' (fun y _ => hp y) ⟨y, Finset.mem_univ y, hy⟩
  let q : T → ℝ := fun y => (∑ y, p y)⁻¹ * p y
  have hq : IsMasses q := ⟨fun y => mul_nonneg (inv_nonneg.2 hs.le) (hp y), by rw [← Finset.mul_sum]; exact inv_mul_cancel₀ hs.ne'⟩
  have hm : ∀ A, MeasurableSet A → (masses T q).real A = (∑ y, p y)⁻¹ * massOf p {y | (y : X) ∈ A} := fun A hA => by
    rw [masses_real hq.1 hA, ← massOf_scale (q := q) (A := {y : T | (y : X) ∈ A}) fun y _ => rfl, massOf]
    exact Finset.sum_congr rfl fun y _ => rfl
  refine ⟨masses T q, isProb_masses hq, fun i => ?_, ?_, hm⟩
  · rw [hm _ (h.measW i)]; exact mul_pos (inv_pos.2 hs) (hW i)
  · refine Finset.prod_congr rfl fun i _ => ?_
    rw [hm _ (h.measW i), hm _ (h.measS i), mul_div_mul_left _ _ (inv_pos.2 hs).ne']

omit [Fintype ι] in
lemma on_nonempty (h : IsWindows S W n) {T : Finset X} (hT : IsPieces S W T) (i : ι) : (on T S i).Nonempty := by
  obtain ⟨x, hx⟩ := h.nonempty i
  obtain ⟨y, hy, e⟩ := hT.covers x ⟨i, hx⟩
  exact ⟨⟨y, hy⟩, (piece_iff e i).1.1 hx⟩

/-- Some distribution gives the rows a chance above 0. -/
lemma exists_windowLik_pos [Nonempty ι] (h : IsWindows S W n) : ∃ Q : Measure X, IsProbabilityMeasure Q ∧ (∀ i, 0 < Q.real (W i)) ∧ 0 < windowLik S W n Q := by
  obtain ⟨T, hT⟩ := exists_pieces S W
  have hs : ∀ i, on T S i ⊆ on T W i := fun i y hy => h.sub i hy
  have hW : ∀ i, 0 < massOf (fun _ : T => (1 : ℝ)) (on T W i) := fun i =>
    (massOf_pos fun _ => zero_le_one).2 ⟨_, hs i (on_nonempty h hT i).some_mem, one_pos⟩
  obtain ⟨Q, h1, h2, h3, -⟩ := exists_measure h (fun _ => zero_le_one) hW
  exact ⟨Q, h1, h2, h3 ▸ pieceLik_one_pos hs (on_nonempty h hT)⟩

lemma WindowBest.lik_pos [Nonempty ι] (h : IsWindows S W n) (hP : WindowBest S W n P) : 0 < windowLik S W n P := by
  obtain ⟨Q, h1, h2, h3⟩ := exists_windowLik_pos h
  exact h3.trans_le (hP.2.2 Q h1 h2)

/-- The masses of a best distribution are best masses. -/
lemma WindowBest.pieces [Nonempty ι] (h : IsWindows S W n) {T : Finset X} (hT : IsPieces S W T) (hP : WindowBest S W n P) :
    PieceBest (on T S) (on T W) n (pieceMass S W T P) := by
  have := hP.1
  obtain ⟨h1, h2⟩ := windowLik_le h hT (hP.lik_pos h)
  refine ⟨fun _ => measureReal_nonneg, h1, fun q hq hW => ?_⟩
  obtain ⟨Q, q1, q2, q3, -⟩ := exists_measure h hq hW
  exact q3 ▸ (hP.2.2 Q q1 q2).trans h2

/-- Best masses give a best distribution. -/
lemma PieceBest.measure [Nonempty ι] (h : IsWindows S W n) {T : Finset X} (hT : IsPieces S W T) {p : T → ℝ} (hp : PieceBest (on T S) (on T W) n p) :
    ∃ P : Measure X, WindowBest S W n P ∧ ∀ A, MeasurableSet A → P.real A = (∑ y, p y)⁻¹ * massOf p {y | (y : X) ∈ A} := by
  obtain ⟨P, h1, h2, h3, h4⟩ := exists_measure h hp.1 hp.2.1
  refine ⟨P, ⟨h1, h2, fun Q hQ _ => ?_⟩, h4⟩
  rw [h3]
  rcases (windowLik_nonneg (S := S) (W := W) (n := n) (P := Q)).eq_or_lt with e | e
  · rw [← e, ← h3]; exact windowLik_nonneg
  · obtain ⟨a, b⟩ := windowLik_le h hT e
    exact b.trans (hp.2.2 _ (fun _ => measureReal_nonneg) a)

/-! ## Theorem 9 -/

/-- **Theorem 9.** If every closed set of points of the supports that is not empty meets every window, there is a best answer among all distributions. -/
theorem exists_windowBest [Nonempty ι] (h : IsWindows S W n)
    (hA : ∀ A : Set X, A ⊆ {x | ∃ i, x ∈ S i} → A.Nonempty → ClosedSet S W A → ∀ i, (W i ∩ A).Nonempty) : ∃ P, WindowBest S W n P := by
  obtain ⟨T, hT⟩ := exists_pieces S W
  obtain ⟨p, hp, -⟩ := exists_pieceBest (S := on T S) (W := on T W) (n := n) (b := fun _ => ()) (c := fun _ => ()) (fun i y hy => h.sub i hy)
    (on_nonempty h hT) h.n_pos (fun _ _ _ => rfl) (fun y => hT.inside y y.2) (by
      intro i A hne _ hcl
      -- all the points of the pieces in `A`
      obtain ⟨x, hx, -, y, hyA, e⟩ := hA {x | (∃ i, x ∈ S i) ∧ ∃ y : T, y ∈ A ∧ piece S W x = piece S W y} (fun x hx => hx.1)
        (by obtain ⟨y, hy⟩ := hne; exact ⟨y, hT.inside y y.2, y, hy, rfl⟩) (by
          rintro j ⟨x, hx, hU, y, hy, e⟩
          obtain ⟨z, hz, hzA⟩ := hcl j ⟨y, (piece_iff e j).2.1 hx, hy⟩
          exact ⟨z, hz, ⟨j, hz⟩, z, hzA, rfl⟩) i
      exact ⟨y, (piece_iff e i).2.1 hx, hyA⟩)
  obtain ⟨P, hP, -⟩ := hp.measure h hT
  exact ⟨P, hP⟩

/-! ## Theorem 27 -/

/-- **Theorem 27.** There is no best answer if a point `a` lies in the support of every row whose window holds it, and in the support of a row `r` whose window, less its support, holds the whole support of a row `j`. -/
theorem no_windowBest_of_free (h : IsWindows S W n) {a : X} (ha : ∀ i, a ∈ W i → a ∈ S i) {r j : ι} (hr : a ∈ S r) (hj : S j ⊆ W r \ S r) :
    ¬ ∃ P, WindowBest S W n P := by
  classical
  have : Nonempty ι := ⟨r⟩
  rintro ⟨P, hP⟩
  have := hP.1
  have hl := hP.lik_pos h
  have hS := windowLik_support h hl
  -- half of the mass goes to `a`
  let Q := mix (1 / 2) P (Measure.dirac a)
  have hQ : ∀ A, MeasurableSet A → Q.real A = (P.real A + if a ∈ A then 1 else 0) / 2 := fun A hA => by
    rw [mix_real (by norm_num) (by norm_num), measureReal_def (Measure.dirac a), Measure.dirac_apply' _ hA]
    by_cases hx : a ∈ A <;> simp [hx] <;> ring
  have hQp : IsProbabilityMeasure Q := isProb_mix (by norm_num) (by norm_num)
  have hQW : ∀ i, 0 < Q.real (W i) := fun i => by
    rw [hQ _ (h.measW i)]
    have := hP.2.1 i
    split_ifs <;> linarith
  have hle : ∀ i, P.real (S i) / P.real (W i) ≤ Q.real (S i) / Q.real (W i) := fun i => by
    have h1 := hP.2.1 i
    have h2 : P.real (S i) ≤ P.real (W i) := measureReal_mono (h.sub i)
    rw [div_le_div_iff₀ h1 (hQW i), hQ _ (h.measW i), hQ _ (h.measS i)]
    by_cases hw : a ∈ W i
    · rw [ite_eq_left hw, ite_eq_left (ha i hw)]; linarith
    · rw [ite_eq_right hw, ite_eq_right fun h' => hw (h.sub i h')]; linarith
  have hlt : P.real (S r) / P.real (W r) < Q.real (S r) / Q.real (W r) := by
    have h1 := hP.2.1 r
    have h2 : P.real (S r) < P.real (W r) := by
      have := measureReal_union (μ := P) (s₁ := S r) (Set.disjoint_left.2 fun x hx hx' => (hj hx').2 hx) (h.measS j)
      have := measureReal_mono (μ := P) (union_subset (h.sub r) fun x hx => (hj hx).1 : S r ∪ S j ⊆ W r)
      linarith [hS j]
    rw [div_lt_div_iff₀ h1 (hQW r), hQ _ (h.measW r), hQ _ (h.measS r), ite_eq_left hr, ite_eq_left (h.sub r hr)]
    linarith
  refine absurd (hP.2.2 Q hQp hQW) (not_le.2 ?_)
  refine Finset.prod_lt_prod₀ (fun i _ => ?_) (fun i _ => ?_) ⟨r, Finset.mem_univ r, ?_⟩
  · exact Real.rpow_pos_of_pos (div_pos (hS i) (hP.2.1 i)) _
  · exact Real.rpow_le_rpow (div_nonneg measureReal_nonneg measureReal_nonneg) (hle i) (h.n_pos i).le
  · exact Real.rpow_lt_rpow (div_nonneg measureReal_nonneg measureReal_nonneg) hlt (h.n_pos r)

end Measures

end Surpyval.NP

#print axioms Surpyval.NP.exists_windowBest
#print axioms Surpyval.NP.level_compact
#print axioms Surpyval.NP.no_windowBest_of_free
