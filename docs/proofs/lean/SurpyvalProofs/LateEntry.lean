import SurpyvalProofs.Windows

/-!
# Windows that are open on one side

Theorem 10 of `docs/proofs/nonparametric.rst`, late entry: every window runs on without an end. There is no best answer exactly when some gap lies in a support that is wholly
before another support. The definition of a gap is in `NonparametricData.lean`, under "Windows".
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι]

/-! ## Masses as shares of what is left -/

section Pieces

variable {κ : Type*} [Fintype κ] [LinearOrder κ] {S W : ι → Set κ} {n : ι → ℝ} {p q h : κ → ℝ}

open Classical in
/-- The chance to live past the points outside `U`. -/
noncomputable def past (h : κ → ℝ) (U : Set κ) : ℝ := ∏ k with k ∉ U, (1 - h k)

/-- The masses with the shares `h` of what is left. -/
noncomputable def fromShares (h : κ → ℝ) (k : κ) : ℝ := h k * ∏ j with j < k, (1 - h j)

/-- The shares of the masses `q`. -/
noncomputable def toShares (q : κ → ℝ) (k : κ) : ℝ := q k / massOf q {j | k ≤ j}

omit [LinearOrder κ] in
lemma massOf_split (q : κ → ℝ) {A B C : Set κ} (h : ∀ y, y ∈ A ↔ y ∈ B ∨ y ∈ C) (hd : ∀ y ∈ B, y ∉ C) : massOf q A = massOf q B + massOf q C := by
  classical
  rw [massOf, massOf, massOf, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun y _ => ?_
  by_cases h1 : y ∈ B
  · simp [(h y).2 (.inl h1), h1, hd y h1]
  · by_cases h2 : y ∈ C
    · simp [(h y).2 (.inr h2), h1, h2]
    · simp [show y ∉ A from fun h' => ((h y).1 h').elim h1 h2, h1, h2]

/-- The mass of an upper set, from the shares. -/
lemma massOf_fromShares {z : κ} (hz : h z = 1) {U : Set κ} (hU : IsUpperSet U) : massOf (fromShares h) U = past h U := by
  classical
  have key : ∀ s : Finset κ, (∀ a ∈ s, ∀ b < a, b ∈ s) → ∑ k ∈ s, fromShares h k = 1 - ∏ k ∈ s, (1 - h k) := fun s hs => by
    rw [Finset.prod_one_sub_ordered, sub_sub_cancel]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [fromShares]; congr 2; ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun hj => ⟨hs k hk j hj, hj⟩, fun hj => hj.2⟩
  have h1 := key Finset.univ fun _ _ b _ => Finset.mem_univ b
  rw [Finset.prod_eq_zero (Finset.mem_univ z) (by rw [hz, sub_self]), sub_zero] at h1
  have h2 := key (Finset.univ.filter (· ∉ U)) fun a ha b hb => by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ha ⊢
    exact fun hbU => ha (hU hb.le hbU)
  have h3 := Finset.sum_filter_add_sum_filter_not Finset.univ (· ∈ U) (fromShares h)
  have e : massOf (fromShares h) U = ∑ k with k ∈ U, fromShares h k := by rw [massOf, Finset.sum_filter]
  rw [e, past]; linarith

/-- The same for the shares of masses. -/
lemma massOf_toShares (hq : ∀ y, 0 ≤ q y) {U : Set κ} (hU : IsUpperSet U) : massOf q U = (∑ y, q y) * past (toShares q) U := by
  classical
  have key : ∀ s : Finset κ, (∀ a ∈ s, ∀ b < a, b ∈ s) → massOf q {y | y ∉ s} = (∑ y, q y) * ∏ k ∈ s, (1 - toShares q k) := fun s => by
    induction s using Finset.induction_on_max with
    | empty => intro _; simp [massOf]
    | insert a s ha ih =>
      intro hs
      have hlow : ∀ b, b ∈ s ↔ b < a := fun b => ⟨ha b, fun hb => (Finset.mem_insert.1 (hs a (Finset.mem_insert_self a s) b hb)).resolve_left hb.ne⟩
      have has : a ∉ s := fun h => lt_irrefl a (ha a h)
      have e1 : {y | y ∉ s} = {y | a ≤ y} := by ext y; simp [hlow]
      have e2 : massOf q {y | a ≤ y} = q a + massOf q {y | y ∉ insert a s} := by
        rw [massOf_split (A := {y | a ≤ y}) (B := {a}) (C := {y | y ∉ insert a s}) q (fun y => ?_) (by rintro y rfl; simp)]
        · congr 1
          exact (Finset.sum_eq_single a (fun z _ h => ite_eq_right (show z ∉ ({a} : Set κ) from h)) fun h => absurd (Finset.mem_univ a) h).trans (ite_eq_left rfl)
        · simp only [mem_ofPred_eq, mem_singleton_iff, Finset.mem_insert, hlow, not_or, not_lt]
          exact ⟨fun h => or_iff_not_imp_left.2 fun h' => ⟨h', h⟩, fun h => h.elim (fun h => h.ge) fun h => h.2⟩
      have ih := ih fun b hb c hc => (hlow c).2 (hc.trans (ha b hb))
      rw [e1] at ih
      rw [Finset.prod_insert has, mul_left_comm, ← ih, toShares]
      have a0 : 0 ≤ massOf q {y | a ≤ y} := massOf_nonneg hq _
      rcases a0.eq_or_lt with h | h
      · have : massOf q {y | y ∉ insert a s} = 0 := le_antisymm (by rw [e2] at h; linarith [hq a]) (massOf_nonneg hq _)
        rw [this, ← h, mul_zero]
      · field_simp
        linarith
  have := key (Finset.univ.filter (· ∉ U)) fun a ha b hb => by
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at ha ⊢
    exact fun hbU => ha (hU hb.le hbU)
  rw [past, ← this]; congr 1; ext y; simp

open Classical in
/-- What the row `i` gives in terms of shares: to live from its entry to its support, and then to fail in it. -/
noncomputable def shareTerm (S W : ι → Set κ) (h : κ → ℝ) (i : ι) : ℝ :=
  (∏ k with k ∈ W i ∧ ∀ s ∈ S i, k < s, (1 - h k)) * (1 - ∏ k with k ∈ S i, (1 - h k))

omit [Fintype ι] in
lemma ratio_eq (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hSc : ∀ i, (S i).OrdConnected) (hW : ∀ i, IsUpperSet (W i)) {c : ℝ}
    (hm : ∀ U : Set κ, IsUpperSet U → massOf p U = c * past h U) (i : ι) (hp : massOf p (W i) ≠ 0) : massOf p (S i) / massOf p (W i) = shareTerm S W h i := by
  classical
  obtain ⟨s0, hs0⟩ := hS i
  let U : Set κ := {k | ∃ s ∈ S i, s ≤ k}
  let V : Set κ := {k | ∀ s ∈ S i, s < k}
  have hU : IsUpperSet U := fun a b hab ⟨s, hs, hsa⟩ => ⟨s, hs, hsa.trans hab⟩
  have hV : IsUpperSet V := fun a b hab ha s hs => (ha s hs).trans_le hab
  have hSU : ∀ y, y ∈ U ↔ y ∈ S i ∨ y ∈ V := fun y => by
    constructor
    · rintro ⟨s, hs, hsy⟩
      by_cases hy : y ∈ V
      · exact .inr hy
      · obtain ⟨t, ht, hty⟩ : ∃ t ∈ S i, ¬ t < y := by simpa [V] using hy
        exact .inl ((hSc i).out hs ht ⟨hsy, not_lt.1 hty⟩)
    · rintro (hy | hy)
      · exact ⟨y, hy, le_rfl⟩
      · exact ⟨s0, hs0, (hy s0 hs0).le⟩
  have e1 : massOf p U = massOf p (S i) + massOf p V := massOf_split p hSU fun y hy hyV => lt_irrefl y (hyV y hy)
  have split : ∀ {A B C : Finset κ}, (∀ y, y ∈ A ↔ y ∈ B ∨ y ∈ C) → (∀ y ∈ B, y ∉ C) →
      ∏ k ∈ A, (1 - h k) = (∏ k ∈ B, (1 - h k)) * ∏ k ∈ C, (1 - h k) := fun {A B C} h1 h2 => by
    rw [← Finset.prod_union (Finset.disjoint_left.2 fun y hy => h2 y hy)]
    refine Finset.prod_congr ?_ fun _ _ => rfl
    ext y; simp [h1]
  have e2 : past h U = past h (W i) * ∏ k with k ∈ W i ∧ ∀ s ∈ S i, k < s, (1 - h k) :=
    split (fun y => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      have hU' : y ∉ U ↔ ∀ s ∈ S i, y < s := by simp [U]
      rw [hU']
      constructor
      · intro hy; by_cases hyW : y ∈ W i
        exacts [.inr ⟨hyW, hy⟩, .inl hyW]
      · rintro (hy | hy) s hs
        · exact not_le.1 fun h' => hy (hW i h' (hSW i hs))
        · exact hy.2 s hs) fun y hy hy' => (Finset.mem_filter.1 hy).2 (Finset.mem_filter.1 hy').2.1
  have e3 : past h V = past h U * ∏ k with k ∈ S i, (1 - h k) :=
    split (fun y => by
      have := hSU y
      have hd : y ∈ S i → y ∉ V := fun hy hyV => lt_irrefl y (hyV y hy)
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]; tauto) fun y hy hyS => by
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hy hyS
      exact hy ((hSU y).2 (.inl hyS))
  have g : massOf p (S i) = massOf p (W i) * shareTerm S W h i := by
    rw [hm _ (hW i), shareTerm]
    have e4 := hm U hU
    have e5 := hm V hV
    rw [e3] at e5
    rw [e2] at e4 e5
    linear_combination -e1 + e4 - e5
  rw [g, mul_div_cancel_left₀ _ hp]

/-- The likelihood in terms of shares. -/
noncomputable def shareLik (S W : ι → Set κ) (n : ι → ℝ) (h : κ → ℝ) : ℝ := ∏ i, shareTerm S W h i ^ n i

omit [Fintype ι] in
lemma shareTerm_nonneg (h0 : ∀ k, 0 ≤ h k) (h1 : ∀ k, h k ≤ 1) (i : ι) : 0 ≤ shareTerm S W h i :=
  mul_nonneg (Finset.prod_nonneg fun k _ => sub_nonneg.2 (h1 k))
    (sub_nonneg.2 (Finset.prod_le_one₀ (fun k _ => sub_nonneg.2 (h1 k)) fun k _ => sub_le_self _ (h0 k)))

lemma continuous_shareLik (hn : ∀ i, 0 < n i) : Continuous (shareLik S W n) := by
  classical
  have c : ∀ s : Finset κ, Continuous fun h : κ → ℝ => ∏ k ∈ s, (1 - h k) := fun s => continuous_finsetProd _ fun k _ => continuous_const.sub (continuous_apply k)
  exact continuous_finsetProd _ fun i _ => ((c _).mul (continuous_const.sub (c _))).rpow_const fun _ => Or.inr (hn i).le

/-- **The heart of Theorem 10.** If no gap lies in a support wholly before another, there are best masses for any shares `g` below 1 at the gaps. -/
theorem exists_pieceBest_late [Nonempty ι] (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hSc : ∀ i, (S i).OrdConnected) (hW : ∀ i, IsUpperSet (W i)) (hn : ∀ i, 0 < n i)
    (hgap : ∀ k j l, Gap S W k → k ∈ S j → ¬ ∀ s ∈ S j, ∀ t ∈ S l, s < t) :
    ∃ h : κ → ℝ, ∀ g : κ → ℝ, (∀ k, 0 ≤ g k) → (∀ k, g k < 1) → ∃ (p : κ → ℝ) (h' : κ → ℝ), PieceBest S W n p ∧ (∑ y, p y = 1) ∧
      (∀ i, massOf p (W i) = past h' (W i)) ∧ (∀ i, ∀ k ∉ W i, h' k < 1) ∧ (∀ i, ∀ k ∉ W i, Gap S W k → h' k = g k) ∧ ∀ i, ∀ k ∉ W i, ¬ Gap S W k → h' k = h k := by
  classical
  -- the first point of each support, and the last of these
  have hmin : ∀ i, ∃ a ∈ S i, ∀ s ∈ S i, a ≤ s := fun i => by
    obtain ⟨a, ha, h⟩ := (Set.toFinite (S i)).exists_minimalFor id (S i) (hS i)
    exact ⟨a, ha, fun s hs => (le_total a s).elim id fun h' => h hs h'⟩
  choose a haS ha using hmin
  obtain ⟨l, -, hl⟩ := Finset.exists_max_image Finset.univ a Finset.univ_nonempty
  have hl : ∀ i, a i ≤ a l := fun i => hl i (Finset.mem_univ i)
  -- the highest point of the cube
  obtain ⟨h, hh, hmax⟩ := (isCompact_univ_pi fun _ : κ => isCompact_Icc (a := (0 : ℝ)) (b := 1)).exists_isMaxOn ⟨fun _ => 0, fun _ _ => by simp⟩ (continuous_shareLik (S := S) (W := W) hn).continuousOn
  have h0 : ∀ k, 0 ≤ h k := fun k => (hh k trivial).1
  have h1 : ∀ k, h k ≤ 1 := fun k => (hh k trivial).2
  have rival : ∀ q : κ → ℝ, (∀ y, 0 ≤ q y) → (∀ i, 0 < massOf q (W i)) → pieceLik S W n q ≤ shareLik S W n h := fun q hq hqW => by
    have hs : 0 < ∑ y, q y := by
      obtain ⟨y, -, hy⟩ := (massOf_pos hq).1 (hqW l)
      exact Finset.sum_pos' (fun y _ => hq y) ⟨y, Finset.mem_univ y, hy⟩
    have e : pieceLik S W n q = shareLik S W n (toShares q) := Finset.prod_congr rfl fun i _ => by
      rw [ratio_eq hSW hS hSc hW (fun U hU => massOf_toShares hq hU) i (hqW i).ne']
    rw [e]
    exact hmax fun k _ => ⟨div_nonneg (hq k) (massOf_nonneg hq _), div_le_one_of_le₀ (le_massOf hq (show k ∈ {j | k ≤ j} from le_refl k)) (massOf_nonneg hq _)⟩
  have hpos : 0 < shareLik S W n h := (pieceLik_one_pos hSW hS).trans_le
    (rival _ (fun _ => zero_le_one) fun i => (massOf_pos fun _ => zero_le_one).2 ⟨_, hSW i (haS i), one_pos⟩)
  have hterm : ∀ i, shareTerm S W h i ≠ 0 := fun i e => hpos.ne' (Finset.prod_eq_zero (Finset.mem_univ i) (by rw [e, Real.zero_rpow (hn i).ne']))
  refine ⟨h, fun g g0 g1 => ?_⟩
  let h' : κ → ℝ := fun k => if a l ≤ k then 1 else if Gap S W k then g k else h k
  have h'0 : ∀ k, 0 ≤ h' k := fun k => by simp only [h']; split_ifs; exacts [zero_le_one, g0 k, h0 k]
  have h'1 : ∀ k, h' k ≤ 1 := fun k => by simp only [h']; split_ifs; exacts [le_rfl, (g1 k).le, h1 k]
  have before : ∀ i, ∀ k ∉ W i, ¬ a l ≤ k := fun i k hk hlk => hk (hW i ((hl i).trans hlk) (hSW i (haS i)))
  have hlt : ∀ i, ∀ k ∉ W i, h' k < 1 := fun i k hk => by
    simp only [h']
    rw [ite_eq_right (before i k hk)]
    split_ifs with hG
    · exact g1 k
    · -- not a gap: some row is known to have outlived `k`
      have : ∃ r, k ∈ W r ∧ ∀ s ∈ S r, k < s := by
        by_contra hc
        push Not at hc
        exact hG ⟨⟨i, hk⟩, hc⟩
      obtain ⟨r, hr⟩ := this
      refine lt_of_le_of_ne (h1 k) fun e => hterm r ?_
      rw [shareTerm, Finset.prod_eq_zero (Finset.mem_filter.2 ⟨Finset.mem_univ k, hr⟩) (by rw [e, sub_self]), zero_mul]
  have hp0 : ∀ y, 0 ≤ fromShares h' y := fun y => mul_nonneg (h'0 y) (Finset.prod_nonneg fun j _ => sub_nonneg.2 (h'1 j))
  have hz : h' (a l) = 1 := ite_eq_left le_rfl
  have hm : ∀ U : Set κ, IsUpperSet U → massOf (fromShares h') U = past h' U := fun U hU => massOf_fromShares hz hU
  have hpW : ∀ i, 0 < massOf (fromShares h') (W i) := fun i => by
    rw [hm _ (hW i)]
    exact Finset.prod_pos fun k hk => sub_pos.2 (hlt i k (Finset.mem_filter.1 hk).2)
  refine ⟨fromShares h', h', ⟨hp0, hpW, fun q hq hqW => (rival q hq hqW).trans ?_⟩, ?_, fun i => hm _ (hW i), hlt, fun i k hk hG => ?_, fun i k hk hG => ?_⟩
  · have e : pieceLik S W n (fromShares h') = shareLik S W n h' := Finset.prod_congr rfl fun i _ => by
      rw [ratio_eq hSW hS hSc hW (c := 1) (fun U hU => by rw [one_mul]; exact hm U hU) i (hpW i).ne']
    rw [e]
    refine Finset.prod_le_prod₀ (fun i _ => Real.rpow_nonneg (shareTerm_nonneg h0 h1 i) _) fun i _ => Real.rpow_le_rpow (shareTerm_nonneg h0 h1 i) ?_ (hn i).le
    have eA : ∏ k with k ∈ W i ∧ ∀ s ∈ S i, k < s, (1 - h' k) = ∏ k with k ∈ W i ∧ ∀ s ∈ S i, k < s, (1 - h k) := by
      refine Finset.prod_congr rfl fun k hk => ?_
      obtain ⟨hkW, hks⟩ := (Finset.mem_filter.1 hk).2
      have hG : ¬ Gap S W k := fun hG => by obtain ⟨s, hs, hsk⟩ := hG.2 i hkW; exact not_lt.2 hsk (hks s hs)
      simp only [h']
      rw [ite_eq_right (not_le.2 ((hks _ (haS i)).trans_le (hl i))), ite_eq_right hG]
    rw [shareTerm, shareTerm, eA]
    refine mul_le_mul_of_nonneg_left (sub_le_sub_left ?_ _) (Finset.prod_nonneg fun k _ => sub_nonneg.2 (h1 k))
    by_cases hr : ∃ s ∈ S i, a l ≤ s
    · obtain ⟨s, hs, hls⟩ := hr
      rw [Finset.prod_eq_zero (Finset.mem_filter.2 ⟨Finset.mem_univ s, hs⟩) (by simp only [h']; rw [ite_eq_left hls, sub_self])]
      exact Finset.prod_nonneg fun k _ => sub_nonneg.2 (h1 k)
    · push Not at hr
      refine le_of_eq (Finset.prod_congr rfl fun k hk => ?_)
      have hk := (Finset.mem_filter.1 hk).2
      simp only [h']
      rw [ite_eq_right (not_le.2 (hr k hk)), ite_eq_right fun hG => hgap k i l hG hk fun s hs t ht => (hr s hs).trans_le (ha l t ht)]
  · have := hm univ isUpperSet_univ
    simpa [massOf, past] using this
  · simp only [h']; rw [ite_eq_right (before i k hk), ite_eq_left hG]
  · simp only [h']; rw [ite_eq_right (before i k hk), ite_eq_right hG]

end Pieces

/-! ## Any distribution -/

section Measures

variable {X : Type*} [MeasurableSpace X] [LinearOrder X] {S W : ι → Set X} {n : ι → ℝ} {P Q : Measure X}

/-- The data of Theorem 10: supports that are runs, and windows without a last age. -/
structure IsLate (S W : ι → Set X) (n : ι → ℝ) : Prop extends IsWindows S W n where
  run : ∀ i, (S i).OrdConnected
  upper : ∀ i, IsUpperSet (W i)

omit [MeasurableSpace X] in
/-- One point for each piece, with `k` as the point of its own. -/
lemma exists_pieces_with {k : X} (hk : ∃ i, k ∈ S i) : ∃ T : Finset X, IsPieces S W T ∧ k ∈ T := by
  classical
  obtain ⟨T, hT⟩ := exists_pieces S W
  let f : X → X := fun y => if piece S W y = piece S W k then k else y
  have hf : ∀ y, piece S W (f y) = piece S W y := fun y => by simp only [f]; split_ifs with h; exacts [h.symm, rfl]
  refine ⟨T.image f, ⟨fun y hy => ?_, fun x hx => ?_, fun y hy z hz e => ?_⟩, ?_⟩
  · obtain ⟨u, hu, rfl⟩ := Finset.mem_image.1 hy
    obtain ⟨i, hi⟩ := hT.inside u hu
    exact ⟨i, (piece_iff (hf u) i).1.2 hi⟩
  · obtain ⟨y, hy, e⟩ := hT.covers x hx
    exact ⟨f y, Finset.mem_image_of_mem f hy, e.trans (hf y).symm⟩
  · obtain ⟨u, hu, rfl⟩ := Finset.mem_image.1 hy; obtain ⟨v, hv, rfl⟩ := Finset.mem_image.1 hz
    rw [hf, hf] at e; rw [hT.distinct u hu v hv e]
  · obtain ⟨y, hy, e⟩ := hT.covers k hk
    exact Finset.mem_image.2 ⟨y, hy, ite_eq_left e.symm⟩

omit [Fintype ι] in
/-- A gap in a support wholly before another, among the points of `T`, is one among all points. -/
lemma late_on (h : IsLate S W n) {T : Finset X} (hT : IsPieces S W T) (hgap : ∀ k j l, Gap S W k → k ∈ S j → ¬ ∀ s ∈ S j, ∀ t ∈ S l, s < t)
    (k : T) (j l : ι) (hG : Gap (on T S) (on T W) k) (hk : k ∈ on T S j) : ¬ ∀ s ∈ on T S j, ∀ t ∈ on T S l, s < t := by
  intro hlt
  have hG' : Gap S W (k : X) := ⟨hG.1, fun i hi => by obtain ⟨s, hs, hsk⟩ := hG.2 i hi; exact ⟨s, hs, hsk⟩⟩
  refine hgap k j l hG' hk fun s hs t ht => ?_
  by_contra hst
  rw [not_lt] at hst
  have hkl : (k : X) ∉ W l := fun hkl => by obtain ⟨u, hu, huk⟩ := hG.2 l hkl; exact not_lt.2 huk (hlt k hk u hu)
  have hkt : (k : X) ≤ t := by
    by_contra h'
    exact hkl (h.upper l (not_le.1 h').le (h.sub l ht))
  have htj : t ∈ S j := (h.run j).out hk hs ⟨hkt, hst⟩
  obtain ⟨z, hz, e⟩ := hT.covers t ⟨j, htj⟩
  exact lt_irrefl _ (hlt ⟨z, hz⟩ ((piece_iff e j).1.1 htj) ⟨z, hz⟩ ((piece_iff e l).1.1 ht))

lemma late_pieces [Nonempty ι] (h : IsLate S W n) (hgap : ∀ k j l, Gap S W k → k ∈ S j → ¬ ∀ s ∈ S j, ∀ t ∈ S l, s < t) {T : Finset X} (hT : IsPieces S W T) :
    ∃ e : T → ℝ, ∀ g : T → ℝ, (∀ k, 0 ≤ g k) → (∀ k, g k < 1) → ∃ (p : T → ℝ) (h' : T → ℝ), PieceBest (on T S) (on T W) n p ∧ (∑ y, p y = 1) ∧
      (∀ i, massOf p (on T W i) = past h' (on T W i)) ∧ (∀ i, ∀ k ∉ on T W i, h' k < 1) ∧ (∀ i, ∀ k ∉ on T W i, Gap (on T S) (on T W) k → h' k = g k) ∧
        ∀ i, ∀ k ∉ on T W i, ¬ Gap (on T S) (on T W) k → h' k = e k :=
  exists_pieceBest_late (fun i _ hy => h.sub i hy) (on_nonempty h.toIsWindows hT) (fun i => ⟨fun _ ha _ hb _ hc => (h.run i).out ha hb hc⟩) (fun i _ _ hab ha => h.upper i hab ha) h.n_pos
    (late_on h hT hgap)

/-- A gap in a support wholly before another: half of the mass after it goes to it, and the rows become more likely. -/
lemma no_best_of_gap (h : IsLate S W n) (hIoi : ∀ k : X, MeasurableSet (Ioi k)) {k : X} {j l : ι} (hG : Gap S W k) (hk : k ∈ S j) (hjl : ∀ s ∈ S j, ∀ t ∈ S l, s < t) : ¬ ∃ P, WindowBest S W n P := by
  classical
  have : Nonempty ι := ⟨j⟩
  rintro ⟨P, hP⟩
  have := hP.1
  have hs := windowLik_support h.toIsWindows (hP.lik_pos h.toIsWindows)
  let c := P.real (Ioi k) / 2
  have c0 : 0 ≤ c := div_nonneg measureReal_nonneg zero_le_two
  let Q : Measure X := P.restrict (Ioi k)ᶜ + ENNReal.ofReal (1 / 2) • P.restrict (Ioi k) + ENNReal.ofReal c • Measure.dirac k
  have f1 : IsFiniteMeasure (ENNReal.ofReal (1 / 2) • P.restrict (Ioi k)) := Measure.smul_finite _ ENNReal.ofReal_ne_top
  have f2 : IsFiniteMeasure (ENNReal.ofReal c • Measure.dirac k) := Measure.smul_finite _ ENNReal.ofReal_ne_top
  have hQ : ∀ A, MeasurableSet A → Q.real A = P.real A - P.real (A ∩ Ioi k) / 2 + if k ∈ A then c else 0 := fun A hA => by
    have e1 : P.real (A ∩ (Ioi k)ᶜ) = P.real A - P.real (A ∩ Ioi k) := by
      have := measureReal_inter_add_sdiff (μ := P) (s := A) (hIoi k)
      rw [← sdiff_eq]; linarith
    have e2 : (Measure.dirac k).real A = if k ∈ A then 1 else 0 := by
      rw [measureReal_def, Measure.dirac_apply' _ hA]; by_cases hx : k ∈ A <;> simp [hx]
    rw [measureReal_add_apply, measureReal_add_apply, measureReal_ennreal_smul_apply, measureReal_ennreal_smul_apply, measureReal_restrict_apply hA, measureReal_restrict_apply hA,
      ENNReal.toReal_ofReal c0, ENNReal.toReal_ofReal (by norm_num), e1, e2]
    split_ifs <;> ring
  have hQp : IsProbabilityMeasure Q := by
    have hu := hQ univ MeasurableSet.univ
    rw [univ_inter, ite_eq_left (mem_univ k), probReal_univ (μ := P)] at hu
    refine ⟨?_⟩
    rw [← ENNReal.toReal_eq_one_iff]
    exact hu.trans (by simp only [c]; ring)
  -- a window that `k` is before has half of its mass, and one that holds `k` all of it
  have out : ∀ i, k ∉ W i → ∀ A ⊆ W i, MeasurableSet A → Q.real A = P.real A / 2 := fun i hi A hA hAm => by
    have : A ⊆ Ioi k := fun y hy => not_le.1 fun hyk => hi (h.upper i hyk (hA hy))
    rw [hQ A hAm, inter_eq_left.2 this, ite_eq_right fun hkA => hi (hA hkA)]; ring
  have inW : ∀ i, k ∈ W i → Q.real (W i) = P.real (W i) := fun i hi => by
    have : Ioi k ⊆ W i := fun y hy => h.upper i (le_of_lt hy) hi
    rw [hQ _ (h.measW i), inter_eq_right.2 this, ite_eq_left hi]; simp only [c]; ring
  have inS : ∀ i, k ∈ W i → P.real (S i) ≤ Q.real (S i) := fun i hi => by
    rw [hQ _ (h.measS i)]
    by_cases hkS : k ∈ S i
    · rw [ite_eq_left hkS]
      have := measureReal_mono (μ := P) (inter_subset_right : S i ∩ Ioi k ⊆ Ioi k)
      simp only [c]; linarith
    · have : S i ∩ Ioi k = ∅ := eq_empty_iff_forall_notMem.2 fun y hy => by
        obtain ⟨s, hs', hsk⟩ := hG.2 i hi
        exact hkS ((h.run i).out hs' hy.1 ⟨hsk, le_of_lt hy.2⟩)
      rw [this, ite_eq_right hkS]; simp
  have hQW : ∀ i, 0 < Q.real (W i) := fun i => by
    by_cases hi : k ∈ W i
    · rw [inW i hi]; exact hP.2.1 i
    · rw [out i hi _ Subset.rfl (h.measW i)]; exact half_pos (hP.2.1 i)
  refine absurd (hP.2.2 Q hQp hQW) (not_le.2 (Finset.prod_lt_prod₀ (fun i _ => ?_) (fun i _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩))
  · exact Real.rpow_pos_of_pos (div_pos (hs i) (hP.2.1 i)) _
  · refine Real.rpow_le_rpow (div_nonneg measureReal_nonneg measureReal_nonneg) ?_ (h.n_pos i).le
    by_cases hi : k ∈ W i
    · rw [inW i hi]; exact div_le_div_of_nonneg_right (inS i hi) (hP.2.1 i).le
    · rw [out i hi _ Subset.rfl (h.measW i), out i hi _ (h.sub i) (h.measS i), div_div_div_cancel_right₀ two_ne_zero]
  · refine Real.rpow_lt_rpow (div_nonneg measureReal_nonneg measureReal_nonneg) ?_ (h.n_pos j)
    rw [inW j (h.sub j hk)]
    refine div_lt_div_of_pos_right ?_ (hP.2.1 j)
    have hd : Disjoint (S j ∩ Ioi k) (S l) := Set.disjoint_left.2 fun y hy hy' => lt_irrefl y (hjl y hy.1 y hy')
    have h1 := measureReal_union (μ := P) hd (h.measS l)
    have h2 := measureReal_mono (μ := P) (union_subset inter_subset_right fun t ht => hjl k hk t ht : S j ∩ Ioi k ∪ S l ⊆ Ioi k)
    rw [hQ _ (h.measS j), ite_eq_left hk]
    simp only [c]; linarith [hs l]

/-- **Theorem 10.** With windows that are open on one side there is no best answer exactly when some gap lies in the support of a row that is wholly before the support of another. -/
theorem late_no_best_iff [Nonempty ι] (h : IsLate S W n) (hIoi : ∀ k : X, MeasurableSet (Ioi k)) :
    (¬ ∃ P, WindowBest S W n P) ↔ ∃ k j l, Gap S W k ∧ k ∈ S j ∧ ∀ s ∈ S j, ∀ t ∈ S l, s < t := by
  constructor
  · intro hno
    by_contra hc
    obtain ⟨T, hT⟩ := exists_pieces S W
    obtain ⟨_, he⟩ := late_pieces h (fun k j l h1 h2 h3 => hc ⟨k, j, l, h1, h2, h3⟩) hT
    obtain ⟨p, _, hp, -⟩ := he (fun _ => 0) (fun _ => le_rfl) fun _ => one_pos
    obtain ⟨P, hP, -⟩ := hp.measure h.toIsWindows hT
    exact hno ⟨P, hP⟩
  · rintro ⟨k, j, l, h1, h2, h3⟩; exact no_best_of_gap h hIoi h1 h2 h3

/-- **Theorem 10**, last sentence. If there are gaps, and none of that kind, there are two best answers, with all their mass at points of the supports, that differ in the chance to live to the entry of some row. -/
theorem late_not_unique (h : IsLate S W n) (hgap : ∀ k j l, Gap S W k → k ∈ S j → ¬ ∀ s ∈ S j, ∀ t ∈ S l, s < t) {k : X} (hG : Gap S W k) (hk : ∃ i, k ∈ S i) :
    ∃ P Q, WindowBest S W n P ∧ WindowBest S W n Q ∧ P.real (⋃ i, S i) = 1 ∧ Q.real (⋃ i, S i) = 1 ∧ ∃ i, P.real (W i) ≠ Q.real (W i) := by
  classical
  have : Nonempty ι := ⟨hk.choose⟩
  obtain ⟨T, hT, hkT⟩ := exists_pieces_with (S := S) (W := W) hk
  obtain ⟨e, he⟩ := late_pieces h hgap hT
  obtain ⟨p, u, hp, p1, pW, pl, pg, pn⟩ := he (fun _ => 0) (fun _ => le_rfl) fun _ => one_pos
  obtain ⟨q, v, hq, q1, qW, ql, qg, qn⟩ := he (fun y => if y = ⟨k, hkT⟩ then 1 / 2 else 0) (fun _ => by split_ifs <;> norm_num) fun _ => by split_ifs <;> norm_num
  obtain ⟨P, hP, mP⟩ := hp.measure h.toIsWindows hT
  obtain ⟨Q, hQ, mQ⟩ := hq.measure h.toIsWindows hT
  have full : ∀ r : T → ℝ, massOf r {y : T | (y : X) ∈ ⋃ i, S i} = ∑ y, r y := fun r => Finset.sum_congr rfl fun y _ => ite_eq_left (mem_iUnion.2 (hT.inside y y.2))
  have hm := MeasurableSet.iUnion h.measS
  refine ⟨P, Q, hP, hQ, by rw [mP _ hm, full, p1]; norm_num, by rw [mQ _ hm, full, q1]; norm_num, ?_⟩
  obtain ⟨i, hi⟩ := hG.1
  refine ⟨i, ?_⟩
  -- `k` is a gap among the points of `T` too
  have hGT : Gap (on T S) (on T W) ⟨k, hkT⟩ := ⟨⟨i, hi⟩, fun r hr => by
    by_cases hkr : k ∈ S r
    · exact ⟨⟨k, hkT⟩, hkr, le_rfl⟩
    · obtain ⟨s, hs, hsk⟩ := hG.2 r hr
      obtain ⟨z, hz⟩ := on_nonempty h.toIsWindows hT r
      refine ⟨z, hz, ?_⟩
      by_contra hzk
      exact hkr ((h.run r).out hs hz ⟨hsk, (not_le.1 hzk).le⟩)⟩
  have eP : P.real (W i) = past u (on T W i) := by rw [mP _ (h.measW i), p1, inv_one, one_mul]; exact pW i
  have eQ : Q.real (W i) = past v (on T W i) := by rw [mQ _ (h.measW i), q1, inv_one, one_mul]; exact qW i
  have hmem : (⟨k, hkT⟩ : T) ∈ Finset.univ.filter (· ∉ on T W i) := Finset.mem_filter.2 ⟨Finset.mem_univ _, hi⟩
  have hrest : ∏ y ∈ (Finset.univ.filter (· ∉ on T W i)).erase ⟨k, hkT⟩, (1 - v y) = ∏ y ∈ (Finset.univ.filter (· ∉ on T W i)).erase ⟨k, hkT⟩, (1 - u y) := by
    refine Finset.prod_congr rfl fun y hy => ?_
    obtain ⟨hyk, hy⟩ := Finset.mem_erase.1 hy
    have hy := (Finset.mem_filter.1 hy).2
    by_cases hGy : Gap (on T S) (on T W) y
    · rw [pg i y hy hGy, qg i y hy hGy, ite_eq_right hyk]
    · rw [pn i y hy hGy, qn i y hy hGy]
  have hpos : 0 < ∏ y ∈ (Finset.univ.filter (· ∉ on T W i)).erase ⟨k, hkT⟩, (1 - u y) :=
    Finset.prod_pos fun y hy => sub_pos.2 (pl i y (Finset.mem_filter.1 (Finset.mem_of_mem_erase hy)).2)
  rw [eP, eQ, past, past, ← Finset.mul_prod_erase _ _ hmem, ← Finset.mul_prod_erase _ _ hmem, hrest, pg i _ hi hGT, qg i _ hi hGT, ite_eq_left rfl]
  intro hne
  linarith

end Measures

end Surpyval.NP

#print axioms Surpyval.NP.late_no_best_iff
#print axioms Surpyval.NP.late_not_unique
