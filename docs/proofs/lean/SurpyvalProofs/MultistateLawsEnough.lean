import SurpyvalProofs.MultistateLawsContinuous

/-!
# Causes with a law each, and windows: when there is a best answer

Theorem 19 of `docs/proofs/multistate.rst`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

open FirstPageLaw FirstPageFamilies FirstPageRows FirstPageExists

variable {K : Type*} [Fintype K] [DecidableEq K]

/-- The row alone allows its unit to have failed from `k` at the age `t`: a failure from `k` at that age; a window for `k` that holds it, or ends or starts at it;
and any other unit if it was known to be running then or before. -/
def AloneAllows (k : K) (t : ℝ) (row : Row K) : Prop :=
  match row.seen with
  | .at y j => if j = k then y = t else y ≤ t
  | .running y => y ≤ t
  | .within l r j => if j = k then l ≤ t ∧ (t : EReal) ≤ r else l ≤ t
  | .unknown l _ => l ≤ t

/-- A failure from `k` at a known age, or in a window that opens after the start `s`. -/
def Dated (k : K) (s : EReal) (row : Row K) : Prop :=
  match row.seen with
  | .at _ j => j = k
  | .within l _ j => j = k ∧ s < l
  | _ => False

/-- A failure from `k`. -/
def Failed (k : K) (row : Row K) : Prop :=
  match row.seen with
  | .at _ j => j = k
  | .within _ _ j => j = k
  | _ => False

/-! ## A cause with a slope of its own -/

/-- An age as a time of the first page. -/
noncomputable def coord (c : Clock) : EReal → EReal
  | ⊥ => ⊥
  | ⊤ => ⊤
  | (x : ℝ) => if start c < (x : EReal) then (c.at x : ℝ) else ⊥

lemma coord_of_gt {c : Clock} {x : ℝ} (h : start c < (x : EReal)) : coord c x = (c.at x : ℝ) := by
  change (if start c < (x : EReal) then ((c.at x : ℝ) : EReal) else ⊥) = _; exact ite_eq_left h

lemma coord_of_le {c : Clock} {l : EReal} (h : l ≤ start c) : coord c l = ⊥ := by
  induction l with
  | bot => rfl
  | top => cases c with
    | age => exact absurd h (by simp [start])
    | log => exact absurd h (not_le.mpr (EReal.coe_lt_top 0))
  | coe x => change (if start c < (x : EReal) then ((c.at x : ℝ) : EReal) else ⊥) = _; exact ite_eq_right (not_lt.mpr h)

lemma Fe_coord {c : Clock} {L : Law} {a b : ℝ} (hb : 0 < b) (l : EReal) :
    L.Fe (place (-a) b (coord c l)) = 1 - surv (scaleDens c L a b) l := by
  have h := scale_life (c := c) (L := L) (a := a) hb
  rcases le_or_gt l (start c) with h' | h'
  · rw [coord_of_le h', h.surv_start h']; simp [Law.Fe_bot]
  · induction l with
    | bot => exact absurd h' not_lt_bot
    | top => rw [h.surv_top]; change L.Fe ⊤ = _; simp [Law.Fe_top]
    | coe x => rw [coord_of_gt h', scale_surv hb h', place_coe, Law.Fe_coe, sub_neg_eq_add]; ring

/-- The row of the cause `k` alone, in the time of the first page; nothing where the unit was not known to have run. -/
noncomputable def timeRow (c : Clock) (k : K) (row : Row K) : Option TimeRow := by
  classical exact match row.seen with
  | .at y j => if j = k then some ⟨.at (c.at y), row.n⟩ else if start c < (y : EReal) then some ⟨.within (coord c y) ⊤, row.n⟩ else none
  | .running y => if start c < (y : EReal) then some ⟨.within (coord c y) ⊤, row.n⟩ else none
  | .within l r j => if j = k then some ⟨.within (coord c l) (coord c r), row.n⟩ else if start c < l then some ⟨.within (coord c l) ⊤, row.n⟩ else none
  | .unknown l _ => if start c < l then some ⟨.within (coord c l) ⊤, row.n⟩ else none

lemma ell_filterMap (L : Law) {ι : Type*} (f : ι → Option TimeRow) (p : ℝ × ℝ) : ∀ l : List ι,
    ell L (l.filterMap f) p = (l.map fun i => (f i).elim 0 fun r => r.value L p.1 p.2).sum
  | [] => rfl
  | i :: l => by
    have ih := ell_filterMap L f p l
    unfold ell at ih ⊢
    cases h : f i with
    | none => simp [h, ih]
    | some r => simp [h, ih]

section
variable {m : ℕ} {rows : Fin m → Row K} {st : K → EReal} {k : K} {c : Clock} {L : Law}

/-- The likelihood of the rows alone is that of the first page, but for a number that the laws do not change. -/
lemma aloneLik_eq (hr : ∀ i, RowLegal st (rows i)) (hst : st k = start c) (hent : ∀ i, (rows i).entry ≤ start c) :
    ∃ D > 0, ∀ a b, 0 < b → aloneLik rows k (scaleDens c L a b) = D * exp (ell L ((List.ofFn rows).filterMap (timeRow c k)) (-a, b)) := by
  -- the pace enters with a failure at a known age
  let d : Fin m → ℝ := fun i => match (rows i).seen with
    | .at y j => if j = k then pace c y ^ (rows i).n else 1
    | _ => 1
  have hd : ∀ i, 0 < d i := fun i => by
    have := (hr i).2.2
    simp only [d]
    cases e : (rows i).seen with
    | «at» y j =>
      rw [e] at this
      simp only; split_ifs with hj
      · subst hj; exact rpow_pos_of_pos (pace_pos (hst ▸ this)) _
      · exact one_pos
    | _ => exact one_pos
  refine ⟨∏ i, d i, Finset.prod_pos fun i _ => hd i, fun a b hb => ?_⟩
  have h := scale_life (c := c) (L := L) (a := a) hb
  rw [ell_filterMap, List.map_ofFn, List.sum_ofFn, exp_sum, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [h.surv_start (hent i), div_one, Function.comp_apply]
  -- a unit that ran up to `l`
  have run : ∀ l : EReal, l < ⊤ → surv (scaleDens c L a b) l ^ (rows i).n
      = exp ((if start c < l then some (⟨.within (coord c l) ⊤, (rows i).n⟩ : TimeRow) else none).elim 0 fun r => r.value L (-a) b) := fun l hl => by
    split_ifs with h'
    · have : L.chance (place (-a) b (coord c l)) (place (-a) b ⊤) = surv (scaleDens c L a b) l := by
        rw [Law.chance, Fe_coord hb, place_top, Law.Fe_top]; ring
      simp only [Option.elim, TimeRow.value, this]
      rw [rpow_def_of_pos (h.surv_pos hl), mul_comm]
    · simp [h.surv_start (not_lt.mp h')]
  have hR := (hr i).2.2
  cases e : (rows i).seen with
  | «at» y j =>
    rw [e] at hR
    simp only [d, e, alone, timeRow]
    split_ifs with hj hy
    · subst hj
      have hy : start c < (y : EReal) := hst ▸ hR
      simp only [Option.elim, TimeRow.value, sub_neg_eq_add]
      rw [scaleDens_eq hy, mul_rpow (mul_pos hb (L.φ_pos _)).le (pace_pos hy).le, mul_comm, rpow_def_of_pos (mul_pos hb (L.φ_pos _)),
        log_mul hb.ne' (L.φ_pos _).ne', Law.φ, log_exp, mul_comm (rows i).n]
    · rw [one_mul, run y (EReal.coe_lt_top y), ite_eq_left hy]
    · rw [one_mul, run y (EReal.coe_lt_top y), ite_eq_right hy]
  | running y =>
    simp only [d, e, alone, timeRow]
    rw [one_mul, run y (EReal.coe_lt_top y)]
  | within l r j =>
    rw [e] at hR
    simp only [d, e, alone, timeRow]
    rw [one_mul]
    by_cases hj : j = k
    · subst hj
      have hc : L.chance (place (-a) b (coord c l)) (place (-a) b (coord c r)) = surv (scaleDens c L a b) l - surv (scaleDens c L a b) r := by
        rw [Law.chance, Fe_coord hb, Fe_coord hb]; ring
      simp only [ite_true, Option.elim, TimeRow.value, hc]
      rw [rpow_def_of_pos (sub_pos.mpr (h.surv_lt hR.1 (hst ▸ hR.2.1))), mul_comm]
    · simp only [hj, ite_false]
      rw [run l (hR.1.trans hR.2.2)]
  | unknown l r =>
    rw [e] at hR
    simp only [d, e, alone, timeRow]
    rw [one_mul, run l (hR.1.trans hR.2.1)]

lemma coord_lt {l r : EReal} (hlr : l < r) (hr : start c < r) : coord c l < coord c r := by
  rcases le_or_gt l (start c) with h | h
  · rw [coord_of_le h]
    induction r with
    | bot => exact absurd hlr not_lt_bot
    | top => exact bot_lt_top
    | coe x => rw [coord_of_gt hr]; exact EReal.bot_lt_coe _
  · lift l to ℝ using ⟨ne_top_of_lt hlr, ne_bot_of_gt h⟩
    rw [coord_of_gt h]
    induction r with
    | bot => exact absurd hlr not_lt_bot
    | top => exact EReal.coe_lt_top _
    | coe x => rw [coord_of_gt hr]; exact EReal.coe_lt_coe_iff.mpr (at_strict h (EReal.coe_lt_coe_iff.mp hlr))

lemma timeRow_legal (hn : ∀ i, 0 < (rows i).n) (hr : ∀ i, RowLegal st (rows i)) (hst : st k = start c) :
    ∀ t ∈ (List.ofFn rows).filterMap (timeRow c k), t.Legal := by
  intro t ht
  obtain ⟨row, hmem, he⟩ := List.mem_filterMap.mp ht
  obtain ⟨i, rfl⟩ := (List.mem_ofFn' _ _).mp hmem
  have run : ∀ l : EReal, l < ⊤ → start c < l → TimeRow.Legal ⟨.within (coord c l) ⊤, (rows i).n⟩ := fun l hl h => by
    lift l to ℝ using ⟨hl.ne, ne_bot_of_gt h⟩
    rw [coord_of_gt h]
    exact ⟨hn i, EReal.coe_lt_top _, fun h => absurd h.1 (EReal.coe_ne_bot _)⟩
  have hR := (hr i).2.2
  unfold timeRow at he
  cases e : (rows i).seen with
  | «at» y j =>
    rw [e] at he hR
    simp only at he
    split_ifs at he with hj hy
    · obtain rfl := Option.some.inj he; exact ⟨hn i, trivial⟩
    · obtain rfl := Option.some.inj he; exact run y (EReal.coe_lt_top y) hy
  | running y =>
    rw [e] at he
    simp only at he
    split_ifs at he with hy
    obtain rfl := Option.some.inj he; exact run y (EReal.coe_lt_top y) hy
  | within l r j =>
    rw [e] at he hR
    simp only at he
    split_ifs at he with hj hy
    · obtain rfl := Option.some.inj he
      subst hj
      refine ⟨hn i, coord_lt hR.1 (hst ▸ hR.2.1), fun h => ?_⟩
      have hrs : start c < r := hst ▸ hR.2.1
      lift r to ℝ using ⟨hR.2.2.ne, ne_bot_of_gt hrs⟩
      rw [coord_of_gt hrs] at h
      exact absurd h.2 (EReal.coe_ne_top _)
    · obtain rfl := Option.some.inj he; exact run l (hR.1.trans hR.2.2) hy
  | unknown l r =>
    rw [e] at he hR
    simp only at he
    split_ifs at he with hy
    obtain rfl := Option.some.inj he; exact run l (hR.1.trans hR.2.1) hy

/-- If no one age is allowed by every row alone, no one time explains them on the first page. -/
lemma timeRow_not_explained (hr : ∀ i, RowLegal st (rows i)) (hst : st k = start c)
    (hno : ¬∃ t : ℝ, start c < (t : EReal) ∧ ∀ i, AloneAllows k t (rows i)) :
    ¬∃ t : ℝ, ∀ row ∈ (List.ofFn rows).filterMap (timeRow c k), row.Explained t := by
  rintro ⟨τ, hτ⟩
  refine hno ⟨back c τ, back_start c τ, fun i => ?_⟩
  have hmem : ∀ t, timeRow c k (rows i) = some t → t.Explained τ := fun t ht =>
    hτ t (List.mem_filterMap.mpr ⟨rows i, (List.mem_ofFn' _ _).mpr ⟨i, rfl⟩, ht⟩)
  -- from the times back to the ages
  have lo : ∀ l : EReal, l < ⊤ → coord c l ≤ τ → l ≤ (back c τ : EReal) := fun l hl h => by
    rcases le_or_gt l (start c) with h' | h'
    · exact h'.trans (back_start c τ).le
    · lift l to ℝ using ⟨hl.ne, ne_bot_of_gt h'⟩
      rw [coord_of_gt h'] at h
      have := (back_mono c).monotone (EReal.coe_le_coe_iff.mp h)
      rw [back_at h'] at this
      exact EReal.coe_le_coe_iff.mpr this
  have run : ∀ l : EReal, l < ⊤ → (start c < l → timeRow c k (rows i) = some ⟨.within (coord c l) ⊤, (rows i).n⟩) → l ≤ (back c τ : EReal) := fun l hl h => by
    rcases le_or_gt l (start c) with h' | h'
    · exact h'.trans (back_start c τ).le
    · exact lo l hl (hmem _ (h h')).1
  have hR := (hr i).2.2
  unfold AloneAllows
  cases e : (rows i).seen with
  | «at» y j =>
    rw [e] at hR
    simp only
    split_ifs with hj
    · subst hj
      have h1 := hmem ⟨.at (c.at y), (rows i).n⟩ (by unfold timeRow; rw [e]; simp)
      have h1 : c.at y = τ := h1
      rw [← h1]; exact (back_at (hst ▸ hR)).symm
    · exact EReal.coe_le_coe_iff.mp (run y (EReal.coe_lt_top y) fun h => by unfold timeRow; rw [e]; simp [hj, h])
  | running y => exact EReal.coe_le_coe_iff.mp (run y (EReal.coe_lt_top y) fun h => by unfold timeRow; rw [e]; simp [h])
  | within l r j =>
    rw [e] at hR
    simp only
    split_ifs with hj
    · subst hj
      have h1 := hmem ⟨.within (coord c l) (coord c r), (rows i).n⟩ (by unfold timeRow; rw [e]; simp)
      refine ⟨lo l (hR.1.trans hR.2.2) h1.1, ?_⟩
      have hrs : start c < r := hst ▸ hR.2.1
      lift r to ℝ using ⟨hR.2.2.ne, ne_bot_of_gt hrs⟩
      have h2 := h1.2
      rw [coord_of_gt hrs] at h2
      have := (back_mono c).monotone (EReal.coe_le_coe_iff.mp h2)
      rw [back_at hrs] at this
      exact EReal.coe_le_coe_iff.mpr this
    · exact run l (hR.1.trans hR.2.2) fun h => by unfold timeRow; rw [e]; simp [hj, h]
  | unknown l r => rw [e] at hR; exact run l (hR.1.trans hR.2.1) fun h => by unfold timeRow; rw [e]; simp [h]

lemma timeRow_bounded (hr : ∀ i, RowLegal st (rows i)) (hst : st k = start c) (hd : ∃ i, Dated k (start c) (rows i)) :
    ∃ row ∈ (List.ofFn rows).filterMap (timeRow c k), row.Bounded := by
  obtain ⟨i, hi⟩ := hd
  have hR := (hr i).2.2
  have hmem : ∀ t, timeRow c k (rows i) = some t → t ∈ (List.ofFn rows).filterMap (timeRow c k) := fun t ht =>
    List.mem_filterMap.mpr ⟨rows i, (List.mem_ofFn' _ _).mpr ⟨i, rfl⟩, ht⟩
  unfold Dated at hi
  cases e : (rows i).seen with
  | «at» y j =>
    rw [e] at hi; obtain rfl := hi
    exact ⟨_, hmem ⟨.at (c.at y), (rows i).n⟩ (by unfold timeRow; rw [e]; simp), trivial⟩
  | running y => rw [e] at hi; exact hi.elim
  | within l r j =>
    rw [e] at hi hR; obtain ⟨rfl, hl⟩ := hi
    refine ⟨_, hmem ⟨.within (coord c l) (coord c r), (rows i).n⟩ (by unfold timeRow; rw [e]; simp), ?_⟩
    have hrs : start c < r := hst ▸ hR.2.1
    lift l to ℝ using ⟨ne_top_of_lt hR.1, ne_bot_of_gt hl⟩
    lift r to ℝ using ⟨hR.2.2.ne, ne_bot_of_gt hrs⟩
    simp only [TimeRow.Bounded, coord_of_gt hl, coord_of_gt hrs]
    exact ⟨EReal.coe_ne_bot _, EReal.coe_ne_top _⟩
  | unknown l r => rw [e] at hi; exact hi.elim

/-- What Theorem 19 needs of the rows of a cause alone. -/
structure AloneGood (rows : Fin m → Row K) (k : K) (c : Clock) (L : Law) (G : Set (ℝ → ℝ)) (J : Set (ℝ × ℝ)) : Prop where
  slope : ∀ p ∈ J, 0 < p.2
  family : G = (fun p : ℝ × ℝ => scaleDens c L p.1 p.2) '' J
  nonempty : J.Nonempty
  bounded : ∃ M, ∀ p ∈ J, aloneLik rows k (scaleDens c L p.1 p.2) ≤ M
  level : ∀ v > 0, ∃ C ⊆ J, IsCompact C ∧ ∀ p ∈ J, v ≤ aloneLik rows k (scaleDens c L p.1 p.2) → p ∈ C

/-- A cause with a slope of its own, by Theorem 2 of the first page. -/
lemma alone_own_slope (hn : ∀ i, 0 < (rows i).n) (hr : ∀ i, RowLegal st (rows i)) (hst : st k = start c) (hent : ∀ i, (rows i).entry ≤ start c)
    (hd : ∃ i, Dated k (start c) (rows i)) (hno : ¬∃ t : ℝ, start c < (t : EReal) ∧ ∀ i, AloneAllows k t (rows i)) :
    AloneGood rows k c L (scaleFamily c L) {p | 0 < p.2} := by
  obtain ⟨D, hD, he⟩ := aloneLik_eq (L := L) hr hst hent
  set T := (List.ofFn rows).filterMap (timeRow c k)
  have hleg := timeRow_legal hn hr hst (rows := rows)
  have hbd := timeRow_bounded hr hst hd
  have hne := timeRow_not_explained hr hst hno
  refine ⟨fun p hp => hp, ?_, ⟨(0, 1), show (0 : ℝ) < 1 from one_pos⟩, ?_, fun v hv => ?_⟩
  · ext f
    simp only [scaleFamily, mem_ofPred_eq, mem_image]
    exact ⟨fun ⟨a, b, hb, h⟩ => ⟨(a, b), hb, h.symm⟩, fun ⟨p, hp, h⟩ => ⟨p.1, p.2, hp, h.symm⟩⟩
  · obtain ⟨p, hp, hmax⟩ := (first_best_iff (L := L) hleg hbd).mpr hne
    refine ⟨D * exp (ell L T p), fun q hq => ?_⟩
    rw [he q.1 q.2 hq]
    exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (hmax _ hq)) hD.le
  · refine ⟨(fun p : ℝ × ℝ => (-p.1, p.2)) '' {p ∈ half | log (v / D) ≤ ell L T p}, ?_,
      (first_level_compact (L := L) hleg hbd hne _).image (by fun_prop), fun p hp h => ⟨(-p.1, p.2), ⟨hp, ?_⟩, by simp⟩⟩
    · rintro _ ⟨p, ⟨hp, -⟩, rfl⟩; exact hp
    · rw [he p.1 p.2 hp] at h
      rw [log_le_iff_le_exp (div_pos hv hD), div_le_iff₀ hD]; linarith

end

end Surpyval.MultistateLaws
