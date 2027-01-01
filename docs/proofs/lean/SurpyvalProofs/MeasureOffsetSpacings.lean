import SurpyvalProofs.MeasureOffset

/-!
# The product of spacings of a Weibull with an offset: when there is a best answer

Theorems 11 and 12 of `docs/proofs/other_measures.rst`, for a fit of a Weibull with an offset by `how="MPS"`, on data of every kind without windows: failures at known ages, units still
running, units found failed by an age and units that failed between two ages.

The measure. Let `x_1 < ... < x_k` be the different ages of the failures at known ages, with `n_j` units at `x_j`. It is the sum of `log {F(x_j) - F(x_{j-1})}` over them, with 0 in the place
of `F(x_0)`, of `(n_j - 1) log f(x_j)`, of `log {1 - F(x_k)}`, and of what the other rows add to the log-likelihood. (`F` and `f` are the chance to fail by an age and the density.)

`t0` is the first age by which some unit is known to have failed: the least of the first failure, the ages by which units were found failed, and the later ends of the ranges.

* `spacings_is_law_likelihood`: the measure is the log-likelihood of made-up rows, for every law.
* `offset_spacings_no_limit`, `offset_spacings_none` (Theorem 11): with two or more failures at `x_1 = t0` the measure has no upper limit, and there is no best answer.
* `offset_spacings_best_iff` (Theorem 12): with a unit known to have failed between two ages that are both later than `t0`, be it a range or the gap between two failures, and not the case of
  Theorem 11, there is a best limit law, and there is a best answer exactly if some Weibull with an offset has a measure no lower than that law's.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffset

/-! ## The measure -/

/-- The age of a failure at a known age. -/
def failureAge (row : OffsetRow) : Option ℝ :=
  match row.seen with
  | .failedAt x => some x
  | _ => none

/-- The different ages `x_1 < ... < x_k` of the failures at known ages. -/
noncomputable def failureAges (rows : List OffsetRow) : Finset ℝ := (rows.filterMap failureAge).toFinset

/-- The number `n_j` of the units that failed at the age `x`. -/
noncomputable def failuresAt (rows : List OffsetRow) (x : ℝ) : ℝ := ((rows.filter fun row => failureAge row = some x).map OffsetRow.n).sum

/-- The age of failure before `x`; `⊥` for the first. -/
noncomputable def previous (rows : List OffsetRow) (x : ℝ) : WithBot ℝ := ((failureAges rows).filter (· < x)).max

/-- The rows of the units whose age of failure is not known. -/
noncomputable def otherRows (rows : List OffsetRow) : List OffsetRow := rows.filter fun row => failureAge row = none

/-- The chance to fail by an age; 0 for the place before the first. -/
noncomputable def chanceBy (L : Lifetime) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (p : ℝ) => 1 - L.sf p

/-- **The log of the product of spacings** of the law `L`, on rows without windows. -/
noncomputable def lawSpacings (rows : List OffsetRow) (L : Lifetime) : ℝ :=
  ∑ x ∈ failureAges rows, (log (chanceBy L x - chanceBy L (previous rows x)) + (failuresAt rows x - 1) * log (L.df x)) +
    (if h : (failureAges rows).Nonempty then log (1 - chanceBy L ((failureAges rows).max' h)) else 0) + lawLogLik (otherRows rows) L

/-- That of the Weibull with the offset `gamma`, the scale `alpha` and the shape `beta`. -/
noncomputable def offsetSpacings (rows : List OffsetRow) (gamma alpha beta : ℝ) : ℝ := lawSpacings rows (offsetWeibull gamma alpha beta)

/-- The rows: legal ones of any kind, without windows, and one unit or more in a row of failures at a known age. -/
structure PlainRows (rows : List OffsetRow) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  start : ∀ row ∈ rows, row.l = ⊥
  noEnd : ∀ row ∈ rows, row.r = ⊤
  whole : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → 1 ≤ row.n

/-- `t0` is the first age by which some unit is known to have failed. -/
def FirstKnown (rows : List OffsetRow) (t0 : ℝ) : Prop := (∀ row ∈ rows, (t0 : WithTop ℝ) ≤ row.knownBy) ∧ ∃ row ∈ rows, row.knownBy = t0

/-! ## The made-up rows -/

/-- One unit that failed in the gap before `x`: found failed by `x`, if `x` is the first. -/
noncomputable def gapUnit (rows : List OffsetRow) (x : ℝ) : OffsetRow :=
  ⟨match previous rows x with
    | ⊥ => .failedBy x
    | (p : ℝ) => .failedBetween p x, ⊥, ⊤, 1⟩

/-- The tied failures at `x` but one, if there are any. -/
noncomputable def tiedUnits (rows : List OffsetRow) (x : ℝ) : List OffsetRow := if 1 < failuresAt rows x then [⟨.failedAt x, ⊥, ⊤, failuresAt rows x - 1⟩] else []

/-- One unit still running at the last age of failure, if there is one. -/
noncomputable def lastUnit (rows : List OffsetRow) : List OffsetRow := if h : (failureAges rows).Nonempty then [⟨.running ((failureAges rows).max' h), ⊥, ⊤, 1⟩] else []

/-- **The made-up rows.** -/
noncomputable def madeRows (rows : List OffsetRow) : List OffsetRow :=
  (failureAges rows).toList.flatMap (fun x => gapUnit rows x :: tiedUnits rows x) ++ lastUnit rows ++ otherRows rows

variable {rows : List OffsetRow} {x t0 : ℝ}

lemma failureAge_iff {row : OffsetRow} : failureAge row = some x ↔ row.seen = .failedAt x := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [failureAge]

lemma failureAge_none {row : OffsetRow} : failureAge row = none ↔ ∀ x, row.seen ≠ .failedAt x := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen <;> simp [failureAge]

lemma mem_failureAges : x ∈ failureAges rows ↔ ∃ row ∈ rows, row.seen = .failedAt x := by
  simp [failureAges, failureAge_iff]

lemma mem_otherRows {row : OffsetRow} : row ∈ otherRows rows ↔ row ∈ rows ∧ ∀ x, row.seen ≠ .failedAt x := by
  simp [otherRows, failureAge_none]

lemma previous_lt : previous rows x < x := by
  unfold previous
  cases e : ((failureAges rows).filter (· < x)).max with
  | bot => exact WithBot.bot_lt_coe x
  | coe p => exact WithBot.coe_lt_coe.mpr (Finset.mem_filter.mp (Finset.mem_of_max e)).2

lemma previous_mem {p : ℝ} (h : previous rows x = p) : p ∈ failureAges rows := (Finset.mem_filter.mp (Finset.mem_of_max h)).1

lemma le_previous {y : ℝ} (hy : y ∈ failureAges rows) (h : y < x) : (y : WithBot ℝ) ≤ previous rows x := Finset.le_max (Finset.mem_filter.mpr ⟨hy, h⟩)

lemma mem_madeRows {row : OffsetRow} : row ∈ madeRows rows ↔ (∃ x ∈ failureAges rows, row = gapUnit rows x ∨ row ∈ tiedUnits rows x) ∨ row ∈ lastUnit rows ∨ row ∈ otherRows rows := by
  simp [madeRows]

lemma mem_tiedUnits {row : OffsetRow} : row ∈ tiedUnits rows x ↔ 1 < failuresAt rows x ∧ row = ⟨.failedAt x, ⊥, ⊤, failuresAt rows x - 1⟩ := by
  unfold tiedUnits; split_ifs with h <;> simp [h]

lemma mem_lastUnit {row : OffsetRow} : row ∈ lastUnit rows ↔ ∃ h : (failureAges rows).Nonempty, row = ⟨.running ((failureAges rows).max' h), ⊥, ⊤, 1⟩ := by
  unfold lastUnit; split_ifs with h <;> simp [h]

lemma failures_one (h : PlainRows rows) (hx : x ∈ failureAges rows) : 1 ≤ failuresAt rows x := by
  obtain ⟨row, hr, hs⟩ := mem_failureAges.mp hx
  have hm : row ∈ rows.filter fun row => failureAge row = some x := by simp [hr, failureAge_iff, hs]
  refine (h.whole row hr x hs).trans (List.single_le_sum (fun y hy => ?_) _ (List.mem_map_of_mem hm))
  obtain ⟨row', hr', rfl⟩ := List.mem_map.mp hy
  exact (h.legal row' (List.mem_filter.mp hr').1).1.le

/-- The made-up rows are legal rows from the start and without an end. -/
theorem madeRows_legal (h : PlainRows rows) : ∀ row ∈ madeRows rows, row.Legal ∧ row.l = ⊥ ∧ row.r = ⊤ := by
  intro row hr
  rcases mem_madeRows.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
  · refine ⟨⟨one_pos, ?_⟩, rfl, rfl⟩
    unfold gapUnit
    have hp := previous_lt (rows := rows) (x := x)
    cases e : previous rows x with
    | bot => exact ⟨WithBot.bot_lt_coe x, le_top⟩
    | coe p => rw [e] at hp; exact ⟨bot_le, WithBot.coe_lt_coe.mp hp, le_top⟩
  · obtain ⟨k, rfl⟩ := mem_tiedUnits.mp hr
    exact ⟨⟨sub_pos.mpr k, WithBot.bot_lt_coe x, le_top⟩, rfl, rfl⟩
  · obtain ⟨k, rfl⟩ := mem_lastUnit.mp hr
    exact ⟨⟨one_pos, bot_le, WithTop.coe_lt_top _⟩, rfl, rfl⟩
  · have := (mem_otherRows.mp hr).1
    exact ⟨h.legal row this, h.start row this, h.noEnd row this⟩

lemma lawLogLik_append (r1 r2 : List OffsetRow) (L : Lifetime) : lawLogLik (r1 ++ r2) L = lawLogLik r1 L + lawLogLik r2 L := by
  simp [lawLogLik]

lemma lawLogLik_flatMap (s : Finset ℝ) (f : ℝ → List OffsetRow) (L : Lifetime) : lawLogLik (s.toList.flatMap f) L = ∑ x ∈ s, lawLogLik (f x) L := by
  have : ∀ l : List ℝ, lawLogLik (l.flatMap f) L = (l.map fun x => lawLogLik (f x) L).sum := fun l => by
    induction l with
    | nil => simp [lawLogLik]
    | cons x l ih => rw [List.flatMap_cons, lawLogLik_append, ih, List.map_cons, List.sum_cons]
  rw [this, Finset.sum_map_toList]

/-- **The product of spacings is the likelihood of the made-up rows** (Theorem 6 of the page, for a law with an offset, and for every other law). -/
theorem spacings_is_law_likelihood (h : PlainRows rows) (L : Lifetime) : lawSpacings rows L = lawLogLik (madeRows rows) L := by
  unfold madeRows lawSpacings
  rw [lawLogLik_append, lawLogLik_append, lawLogLik_flatMap]
  congr 2
  · refine Finset.sum_congr rfl fun x hx => ?_
    have e : lawLogLik (gapUnit rows x :: tiedUnits rows x) L = (gapUnit rows x).logLik L + lawLogLik (tiedUnits rows x) L := by simp [lawLogLik]
    rw [e]
    congr 1
    · unfold gapUnit
      cases e : previous rows x with
      | bot => simp [OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.past, Lifetime.beyond, chanceBy]
      | coe p => simp [OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.past, Lifetime.beyond, chanceBy]
    · unfold tiedUnits
      split_ifs with k
      · simp [lawLogLik, OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.past, Lifetime.beyond]
      · rw [le_antisymm (not_lt.mp k) (failures_one h hx)]; simp [lawLogLik]
  · unfold lastUnit
    split_ifs with k
    · simp [lawLogLik, OffsetRow.logLik, OffsetRow.seenChance, OffsetRow.windowChance, Lifetime.past, Lifetime.beyond, chanceBy]
    · simp [lawLogLik]

lemma offsetSpacings_is (h : PlainRows rows) (gamma alpha beta : ℝ) : offsetSpacings rows gamma alpha beta = offsetLogLik (madeRows rows) gamma alpha beta :=
  spacings_is_law_likelihood h _

/-! ## The first age -/

lemma failures_after_first (F : FirstKnown rows t0) (hx : x ∈ failureAges rows) : t0 ≤ x := by
  obtain ⟨row, hr, hs⟩ := mem_failureAges.mp hx
  have := F.1 row hr
  rw [OffsetRow.knownBy, hs] at this
  exact WithTop.coe_le_coe.mp this

/-- The made-up rows have the same first age. -/
theorem madeRows_first (F : FirstKnown rows t0) : FirstKnown (madeRows rows) t0 := by
  have gap : ∀ x, (gapUnit rows x).knownBy = x := fun x => by
    unfold gapUnit OffsetRow.knownBy
    cases previous rows x <;> rfl
  constructor
  · intro row hr
    rcases mem_madeRows.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
    · rw [gap]; exact WithTop.coe_le_coe.mpr (failures_after_first F hx)
    · obtain ⟨k, rfl⟩ := mem_tiedUnits.mp hr
      exact WithTop.coe_le_coe.mpr (failures_after_first F hx)
    · obtain ⟨k, rfl⟩ := mem_lastUnit.mp hr
      exact le_top
    · exact F.1 row (mem_otherRows.mp hr).1
  · obtain ⟨row, hr, hk⟩ := F.2
    by_cases k : ∃ x, row.seen = .failedAt x
    · obtain ⟨x, hs⟩ := k
      have : x = t0 := by rw [OffsetRow.knownBy, hs] at hk; exact WithTop.coe_injective hk
      subst this
      exact ⟨_, mem_madeRows.mpr (Or.inl ⟨x, mem_failureAges.mpr ⟨row, hr, hs⟩, Or.inl rfl⟩), gap x⟩
    · push Not at k
      exact ⟨row, mem_madeRows.mpr (Or.inr (Or.inr (mem_otherRows.mpr ⟨hr, k⟩))), hk⟩

/-! ## A tie at the first failure -/

/-- Two or more units failed at `t0`, and by the choice of `t0` none is known to have failed by an age before it. -/
def TiedFirst (rows : List OffsetRow) (t0 : ℝ) : Prop := t0 ∈ failureAges rows ∧ 1 < failuresAt rows t0

lemma tied_iff : TiedFirst rows t0 ↔ ∃ row ∈ madeRows rows, row.seen = .failedAt t0 := by
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨_, mem_madeRows.mpr (Or.inl ⟨t0, h1, Or.inr (mem_tiedUnits.mpr ⟨h2, rfl⟩)⟩), rfl⟩
  · rintro ⟨row, hr, hs⟩
    rcases mem_madeRows.mp hr with ⟨x, hx, rfl | hr⟩ | hr | hr
    · unfold gapUnit at hs
      cases e : previous rows x with
      | bot => rw [e] at hs; exact absurd hs (by simp)
      | coe p => rw [e] at hs; exact absurd hs (by simp)
    · obtain ⟨k, rfl⟩ := mem_tiedUnits.mp hr
      obtain rfl : x = t0 := by simpa using hs
      exact ⟨hx, k⟩
    · obtain ⟨k, rfl⟩ := mem_lastUnit.mp hr
      exact absurd hs (by simp)
    · exact absurd hs ((mem_otherRows.mp hr).2 t0)

/-- **Theorem 11, the limit.** With two or more failures at the first age, and no unit known to have failed by an age before it, the product of spacings has no upper limit, whatever else is in
the data. -/
theorem offset_spacings_no_limit (h : PlainRows rows) (F : FirstKnown rows t0) (T : TiedFirst rows t0) (c : ℝ) :
    ∃ gamma alpha beta, gamma < t0 ∧ 0 < alpha ∧ 0 < beta ∧ c < offsetSpacings rows gamma alpha beta := by
  obtain ⟨g, a, b, hg, ha, hb, -, hc⟩ := offset_no_limit (fun row hr => (madeRows_legal h row hr).1) (madeRows_first F).1 (tied_iff.mp T) c
  exact ⟨g, a, b, hg, ha, hb, by rwa [offsetSpacings_is h]⟩

/-- `(gamma, alpha, beta)` is a best Weibull with an offset below `t0` by the product of spacings. -/
def IsBestOffsetSpacings (rows : List OffsetRow) (t0 gamma alpha beta : ℝ) : Prop :=
  (gamma < t0 ∧ 0 < alpha ∧ 0 < beta) ∧ ∀ g a b, g < t0 → 0 < a → 0 < b → offsetSpacings rows g a b ≤ offsetSpacings rows gamma alpha beta

/-- **Theorem 11.** So there is no best answer. -/
theorem offset_spacings_none (h : PlainRows rows) (F : FirstKnown rows t0) (T : TiedFirst rows t0) : ¬∃ gamma alpha beta, IsBestOffsetSpacings rows t0 gamma alpha beta := by
  rintro ⟨gamma, alpha, beta, -, best⟩
  obtain ⟨g, a, b, hg, ha, hb, hc⟩ := offset_spacings_no_limit h F T (offsetSpacings rows gamma alpha beta)
  exact absurd (best g a b hg ha hb) (not_le.mpr hc)

/-! ## A unit that failed between two later ages -/

/-- Some unit is known to have failed between two ages that are both later than `t0`: failures at two later ages, or a range that starts later. -/
def BetweenLater (rows : List OffsetRow) (t0 : ℝ) : Prop :=
  (∃ x ∈ failureAges rows, ∃ y ∈ failureAges rows, t0 < x ∧ x < y) ∨ ∃ row ∈ rows, ∃ p q, row.seen = .failedBetween p q ∧ t0 < p

/-- Three different ages among those of the failures and `t0` are enough for it. -/
theorem three_ages (F : FirstKnown rows t0) {x y z : ℝ} (hx : x ∈ insert t0 (failureAges rows)) (hy : y ∈ insert t0 (failureAges rows)) (hz : z ∈ insert t0 (failureAges rows))
    (hxy : x < y) (hyz : y < z) : BetweenLater rows t0 := by
  have low : ∀ x ∈ insert t0 (failureAges rows), t0 ≤ x := fun x hx => by
    rcases Finset.mem_insert.mp hx with rfl | hx
    · exact le_rfl
    · exact failures_after_first F hx
  have k := (low x hx).trans_lt hxy
  have m : ∀ w ∈ insert t0 (failureAges rows), t0 < w → w ∈ failureAges rows := fun w hw h => (Finset.mem_insert.mp hw).resolve_left h.ne'
  exact Or.inl ⟨y, m y hy k, z, m z hz (k.trans hyz), k, hyz⟩

/-- Then the made-up rows are such that no density can run off. -/
theorem madeRows_held (h : PlainRows rows) (F : FirstKnown rows t0) (T : ¬TiedFirst rows t0) (B : BetweenLater rows t0) : Held (madeRows rows) t0 := by
  have F' := madeRows_first F
  refine ⟨⟨fun row hr => (madeRows_legal h row hr).1, fun row hr => (madeRows_legal h row hr).2.2, F'.1⟩, fun row hr => (madeRows_legal h row hr).2.1, ?_, F'.2, ?_, ?_⟩
  · intro row hr x hs
    have k := F'.1 row hr
    rw [OffsetRow.knownBy, hs] at k
    refine lt_of_le_of_ne (WithTop.coe_le_coe.mp k) fun e => T (tied_iff.mpr ⟨row, hr, ?_⟩)
    rw [hs, e]
  · rintro ⟨row, hr, x, hs⟩
    have ages : ∀ row ∈ madeRows rows, ∀ x, row.seen = .failedAt x → x ∈ failureAges rows := by
      intro row hr x hs
      rcases mem_madeRows.mp hr with ⟨y, hy, rfl | hr⟩ | hr | hr
      · unfold gapUnit at hs
        cases e : previous rows y with
        | bot => rw [e] at hs; exact absurd hs (by simp)
        | coe p => rw [e] at hs; exact absurd hs (by simp)
      · obtain ⟨k, rfl⟩ := mem_tiedUnits.mp hr
        obtain rfl : y = x := by simpa using hs
        exact hy
      · obtain ⟨k, rfl⟩ := mem_lastUnit.mp hr
        exact absurd hs (by simp)
      · exact absurd hs ((mem_otherRows.mp hr).2 x)
    have hn : (failureAges rows).Nonempty := ⟨x, ages row hr x hs⟩
    exact ⟨_, mem_madeRows.mpr (Or.inr (Or.inl (mem_lastUnit.mpr ⟨hn, rfl⟩))), _, Or.inl rfl, fun row' hr' x' hs' => Finset.le_max' _ _ (ages row' hr' x' hs')⟩
  · rcases B with ⟨x, hx, y, hy, h0, hxy⟩ | ⟨row, hr, p, q, hs, hp⟩
    · have k := le_previous hx hxy
      cases e : previous rows y with
      | bot => rw [e] at k; exact absurd k (by simp)
      | coe p =>
        rw [e] at k
        refine ⟨gapUnit rows y, mem_madeRows.mpr (Or.inl ⟨y, hy, Or.inl rfl⟩), p, y, ?_, h0.trans_le (WithBot.coe_le_coe.mp k)⟩
        unfold gapUnit; rw [e]
    · exact ⟨row, mem_madeRows.mpr (Or.inr (Or.inr (mem_otherRows.mpr ⟨hr, fun x hx => by rw [hs] at hx; exact absurd hx (by simp)⟩))), p, q, hs, hp⟩

/-- The best limit law by the product of spacings: a Gumbel. -/
def IsBestLimit (rows : List OffsetRow) (mu sigma : ℝ) : Prop := 0 < sigma ∧ ∀ m σ, 0 < σ → lawSpacings rows (gumbel m σ) ≤ lawSpacings rows (gumbel mu sigma)

/-- **Theorem 12, the limit law.** With a unit known to have failed between two ages later than `t0`, and no tie at the first failure as in Theorem 11, there is a best limit law. -/
theorem offset_spacings_limit (h : PlainRows rows) (F : FirstKnown rows t0) (T : ¬TiedFirst rows t0) (B : BetweenLater rows t0) : ∃ mu sigma, IsBestLimit rows mu sigma := by
  obtain ⟨mu, sigma, hσ, best⟩ := held_best_gumbel (madeRows_held h F T B)
  exact ⟨mu, sigma, hσ, fun m σ k => by rw [spacings_is_law_likelihood h, spacings_is_law_likelihood h]; exact best m σ k⟩

/-- **Theorem 12.** And there is a best Weibull with an offset exactly if some such Weibull's measure is at least that of the best limit law. -/
theorem offset_spacings_best_iff (h : PlainRows rows) (F : FirstKnown rows t0) (T : ¬TiedFirst rows t0) (B : BetweenLater rows t0) {mu sigma : ℝ} (M : IsBestLimit rows mu sigma) :
    (∃ gamma alpha beta, IsBestOffsetSpacings rows t0 gamma alpha beta) ↔
      ∃ g a b, (g < t0 ∧ 0 < a ∧ 0 < b) ∧ lawSpacings rows (gumbel mu sigma) ≤ offsetSpacings rows g a b := by
  have k := held_best_iff (madeRows_held h F T B)
  simp only [IsBestOffset, ← offsetSpacings_is h, ← spacings_is_law_likelihood h] at k
  rw [show (∃ gamma alpha beta, IsBestOffsetSpacings rows t0 gamma alpha beta) ↔ _ from k]
  constructor
  · rintro ⟨g, a, b, hm, above⟩
    exact ⟨g, a, b, hm, above mu sigma M.1⟩
  · rintro ⟨g, a, b, hm, above⟩
    exact ⟨g, a, b, hm, fun m σ hσ => (M.2 m σ hσ).trans above⟩

end Surpyval.MeasureOffset

#print axioms Surpyval.MeasureOffset.spacings_is_law_likelihood
#print axioms Surpyval.MeasureOffset.offset_spacings_none
#print axioms Surpyval.MeasureOffset.three_ages
#print axioms Surpyval.MeasureOffset.offset_spacings_limit
#print axioms Surpyval.MeasureOffset.offset_spacings_best_iff
