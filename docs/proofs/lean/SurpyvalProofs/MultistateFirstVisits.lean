import SurpyvalProofs.MultistateThrough

/-!
# A state seen only at first visits, or not at all: when there are no best rates

Theorem 8 of `docs/proofs/multistate.rst`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.MultistateVisits

variable {S P O ρ : Type*} [Fintype S] [DecidableEq S] [Fintype P] [LinearOrder O] [Fintype ρ] {may : S → S → Prop} {r : S} {per : P → O} {p : O}

/-- The gap spends its times in the periods in their order, some time in each. (`per x` is the period of the rates `x`: with covariates there are
several rates in one period.) -/
def Step.Timely (per : P → O) (s : Step S P) : Prop := s.pieces.Pairwise (fun x y => per x.2 < per y.2) ∧ (∀ x ∈ s.pieces, 0 < x.1) ∧ s.pieces ≠ []

/-- The period in which the gap ends. -/
def Step.EndsIn (per : P → O) (s : Step S P) (p : O) : Prop := ∃ l t x, s.pieces = l ++ [(t, x)] ∧ per x = p

/-- The rates of the period `p` are others out of `r`, and the rest are the same. -/
def OnlyIn (r : S) (per : P → O) (p : O) (q q' : P → S → S → ℝ) : Prop := (∀ x, per x ≠ p → q x = q' x) ∧ ∀ x, SameBut r (q x) (q' x)

section
variable {q q' : P → S → S → ℝ} (hr : OnlyToFinal may r) (hq : AllowedIn may q) (hq' : AllowedIn may q') (hs : OnlyIn r per p q q')

lemma gapM_append (q : P → S → S → ℝ) : ∀ (l l' : List (ℝ × P)) (a b : S), gapM q (l ++ l') a b = ∑ c, gapM q l a c * gapM q l' c b
  | [], l', a, b => by simp [gapM]
  | (t, p) :: l, l', a, b => by
    simp only [List.cons_append, gapM, gapM_append q l l', Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun d _ => by ring

/-- A gap that does not reach into the period does not see its rates. -/
lemma gapM_other (hs : OnlyIn r per p q q') : ∀ {l : List (ℝ × P)}, (∀ x ∈ l, per x.2 ≠ p) → ∀ a b, gapM q l a b = gapM q' l a b
  | [], _, _, _ => rfl
  | (t, p') :: l, h, a, b => Finset.sum_congr rfl fun c _ => by
      rw [hs.1 p' (h (t, p') (by simp)), gapM_other hs (fun x hx => h x (by simp [hx]))]

lemma agree_ne (hs : OnlyIn r per p q q') {x : S} (hx : x ≠ r) (p' : P) : q p' x = q' p' x := hs.2 p' x hx

/-- What can be seen at the ends of gaps for the theorem: `r` at no visit, nor a stay in `r` (a move into it at a known time can be seen); a move into a state that `r` is left for at a known time only from a state
seen before, not `r`; and if a unit can have been in such a state after `r`, at the end of a gap, the gap ends in the period `p` or before. `v` is what the
visit before the gap saw. -/
def Step.Fits (may : S → S → Prop) (r : S) (per : P → O) (p : O) (v : S → ℝ) (s : Step S P) : Prop :=
  (s.w r ≠ 0 → s.kind ≠ .visit ∧ ∀ p', s.kind = .moved p' → v r = 0) ∧ (∀ k, may r k → s.w k ≠ 0 → (∀ p', s.kind ≠ .entered p') ∧ (∀ p', s.kind = .moved p' → v r = 0)) ∧
    ∀ a k, v a ≠ 0 → Reach may a r → may r k → s.w k ≠ 0 → ∀ p', s.EndsIn per p' → p' ≤ p

lemma timely_split {s : Step S P} (ht : s.Timely per) : ∃ l t p', s.pieces = l ++ [(t, p')] ∧ 0 < t ∧ (∀ x ∈ l, per x.2 < per p') ∧ ∀ x ∈ l, 0 < x.1 := by
  obtain ⟨h1, h2, h3⟩ := ht
  obtain ⟨l, ⟨t, p'⟩, e⟩ := (List.eq_nil_or_concat s.pieces).resolve_left h3
  rw [e, List.concat_eq_append] at h1 h2
  refine ⟨l, t, p', by rw [e, List.concat_eq_append], h2 (t, p') (by simp), fun x hx => ?_, fun x hx => h2 x (by simp [hx])⟩
  exact (List.pairwise_append.mp h1).2.2 x hx (t, p') (by simp)

include hr hq hq' hs in
/-- With faster rates out of `r` no gap has a lower chance. -/
lemma stepM_faster {T : ℝ} (hf : ∀ x, per x = p → Faster r may T (q x) (q' x)) {v : S → ℝ} {s : Step S P} (ht : s.Timely per) (hT : ∀ x ∈ s.pieces, x.1 ≤ T)
    (hfit : s.Fits may r per p v) {a b : S} (ha : v a ≠ 0) (hb : s.w b ≠ 0) : stepM q s a b ≤ stepM q' s a b := by
  by_cases hthrough : s.Through may a r b
  swap
  · -- it cannot have been in `r`
    refine le_of_eq (stepM_congr hq hq' fun x hx p' => agree_ne hs (fun h => hthrough (h ▸ hx)) p')
  obtain ⟨h0, h2, h3⟩ := hfit
  have hbr : s.kind = .visit → b ≠ r := fun e h => (h0 (h ▸ hb)).1 e
  unfold Step.Through at hthrough
  unfold stepM
  split <;> rename_i e <;> rw [e] at hthrough
  · have hbr := hbr e
    obtain ⟨g1, g2⟩ := hthrough
    have hrb : may r b := (reach_from hr g2).resolve_left hbr
    obtain ⟨l, t, p', e1, e2, e3, e4⟩ := timely_split ht
    have hp' : per p' ≤ p := h3 a b ha g1 hrb hb _ ⟨l, t, p', e1, rfl⟩
    have hlt : ∀ x ∈ l, per x.2 ≠ p := fun x hx => ((e3 x hx).trans_le hp').ne
    by_cases hpp : per p' = p
    · rw [e1, gapM_append, gapM_append]
      refine Finset.sum_le_sum fun c _ => ?_
      rw [gapM_other hs hlt]
      refine mul_le_mul_of_nonneg_left ?_ (gapM_nonneg hq' (fun x hx => (e4 x hx).le) a c)
      have := (chance_faster hr (hq p') (hq' p') (hs.2 p') (hf p' hpp) hrb hbr e2 (hT (t, p') (by rw [e1]; simp)) c).1
      simpa [gapM] using this
    · refine le_of_eq (gapM_other hs (fun x hx => ?_) a b)
      rw [e1] at hx
      rcases List.mem_append.mp hx with h | h
      · exact hlt x h
      · simp only [List.mem_singleton] at h; rw [h]; exact hpp
  · rename_i p'
    obtain ⟨rfl, hab⟩ := hthrough
    rcases hab with rfl | hrb
    · exact absurd ((h0 hb).2 p' e) ha
    · exact absurd ((h2 b hrb hb).2 p' e) ha
  · rename_i p'
    -- a move at a known time into another state: the state before was not one that `r` is left for
    refine le_of_eq (Finset.sum_congr rfl fun c _ => ?_)
    by_cases hcb : may c b
    · have hcr : c ≠ r := fun h => by subst h; exact (h2 b hcb hb).1 p' e
      have hrc : ¬may r c := fun h => hr c h b hcb
      rw [gapM_congr hq hq' _ fun x _ hx p'' => agree_ne hs (fun h => ?_) p'']
      · unfold offM; rw [agree_ne hs hcr]
      · subst h; exact absurd (reach_from hr hx) (by push Not; exact ⟨hcr, hrc⟩)
    · unfold offM; rw [(hq p').2 c b hcb, (hq' p').2 c b hcb]; simp

/-! ## The gap that the unit cannot have gone over but by way of `r` -/

/-- A way that is not through `r`. -/
abbrev Past (may : S → S → Prop) (r : S) (a b : S) : Prop := Relation.ReflTransGen (fun x y => may x y ∧ x ≠ r ∧ y ≠ r) a b

lemma past_or {q : S → S → ℝ} (hq : Allowed may q) {a c : S} (h : Relation.ReflTransGen (fun x y => 0 < q x y) a c) :
    Past may r a c ∨ Relation.ReflTransGen (fun x y => 0 < q x y) a r := by
  induction h with
  | refl => exact Or.inl Relation.ReflTransGen.refl
  | @tail c' c h1 h2 ih =>
    rcases ih with ih | ih
    · by_cases h3 : c' = r
      · exact Or.inr (h3 ▸ h1)
      by_cases h4 : c = r
      · exact Or.inr (h4 ▸ h1.tail h2)
      refine Or.inl (ih.tail ⟨?_, h3, h4⟩)
      by_contra hc
      rw [hq.2 c' c hc] at h2; exact lt_irrefl _ h2
    · exact Or.inr ih

lemma reach_of_chance {q : S → S → ℝ} (hq : Rates q) {a b : S} {t : ℝ} (h : 0 < chance q t a b) :
    Relation.ReflTransGen (fun x y => 0 < q x y) a b := by
  by_contra hc
  have := chance_not_reach (may := fun x y => 0 < q x y) ⟨hq, fun x y h => le_antisymm (not_lt.mp h) (hq x y)⟩ hc t
  linarith

lemma gapM_stay_pos (hq : AllowedIn may q) : ∀ {l : List (ℝ × P)}, (∀ x ∈ l, 0 < x.1) → ∀ a, 0 < gapM q l a a
  | [], _, a => by simp [gapM]
  | (t, p) :: l, h, a => by
    have h' : ∀ x ∈ l, 0 < x.1 := fun x hx => h x (by simp [hx])
    have ht : 0 < t := h (t, p) (by simp)
    exact Finset.sum_pos' (fun c _ => mul_nonneg (chance_nonneg (hq p).1 ht.le a c) (gapM_nonneg hq (fun x hx => (h' x hx).le) c a))
      ⟨a, Finset.mem_univ a, mul_pos (chance_self_pos (hq p).1 ht.le a) (gapM_stay_pos hq h' a)⟩

/-- Who came to `c` came past `r`, or may be in `r` still. -/
lemma gapM_past (hq : AllowedIn may q) : ∀ {l : List (ℝ × P)}, (∀ x ∈ l, 0 < x.1) → ∀ {a c}, 0 < gapM q l a c → Past may r a c ∨ 0 < gapM q l a r
  | [], _, a, c, h => by
    unfold gapM at h
    by_cases hac : a = c
    · exact Or.inl (hac ▸ Relation.ReflTransGen.refl)
    · rw [ite_eq_right hac] at h; exact absurd h (lt_irrefl _)
  | (t, p) :: l, hl, a, c, h => by
    have hl' : ∀ x ∈ l, 0 < x.1 := fun x hx => hl x (by simp [hx])
    have ht : 0 < t := hl (t, p) (by simp)
    have h0 : ∀ d b, 0 ≤ chance (q p) t a d * gapM q l d b := fun d b =>
      mul_nonneg (chance_nonneg (hq p).1 ht.le a d) (gapM_nonneg hq (fun x hx => (hl' x hx).le) d b)
    obtain ⟨d, -, hd⟩ := (Finset.sum_pos_iff_of_nonneg fun d _ => h0 d c).mp h
    have h1 : 0 < chance (q p) t a d := lt_of_le_of_ne (chance_nonneg (hq p).1 ht.le a d) fun h => by rw [← h, zero_mul] at hd; exact lt_irrefl _ hd
    have h2 : 0 < gapM q l d c := (mul_pos_iff_of_pos_left h1).mp hd
    have fin : ∀ d, 0 < chance (q p) t a d → 0 < gapM q l d r → 0 < gapM q ((t, p) :: l) a r := fun d h3 h4 =>
      Finset.sum_pos' (fun d _ => h0 d r) ⟨d, Finset.mem_univ d, mul_pos h3 h4⟩
    rcases past_or (r := r) (hq p) (reach_of_chance (hq p).1 h1) with h3 | h3
    · rcases gapM_past hq hl' h2 with h4 | h4
      · exact Or.inl (h3.trans h4)
      · exact Or.inr (fin d h1 h4)
    · exact Or.inr (fin r (chance_pos (hq p).1 (fun _ _ h => h) ht h3) (gapM_stay_pos hq hl' r))

include hr hq hq' hs in
lemma stepM_faster_strict {T : ℝ} (hf : ∀ x, per x = p → Faster r may T (q x) (q' x)) {s : Step S P} (ht : s.Timely per) (hT : ∀ x ∈ s.pieces, x.1 ≤ T) (hk : s.kind = .visit)
    (hend : s.EndsIn per p) {a b : S} (hbr : b ≠ r) (hreach : Reach may a b) (hpast : ¬Past may r a b) (hpos : 0 < stepM q s a b) :
    stepM q s a b < stepM q' s a b := by
  have eq : ∀ q : P → S → S → ℝ, stepM q s a b = gapM q s.pieces a b := fun q => by unfold stepM; rw [hk]
  rw [eq] at hpos ⊢; rw [eq]
  obtain ⟨l, t, p', e1, hpp⟩ := hend
  obtain ⟨g1, g2, -⟩ := ht
  rw [e1] at g1 g2 hT
  have ht0 : 0 < t := g2 (t, p') (by simp)
  have hl0 : ∀ x ∈ l, 0 < x.1 := fun x hx => g2 x (by simp [hx])
  have hlt : ∀ x ∈ l, per x.2 ≠ p := fun x hx => hpp ▸ ((List.pairwise_append.mp g1).2.2 x hx (t, p') (by simp)).ne
  -- the way goes from `r` to `b` in one move
  have hrb : may r b := by
    have h1 : ∀ x, Reach may a x → Past may r a x ∨ Reach may r x := fun x hx => by
      induction hx with
      | refl => exact Or.inl Relation.ReflTransGen.refl
      | @tail c' c _ h2 ih =>
        rcases ih with ih | ih
        · by_cases h3 : c' = r
          · exact Or.inr (h3 ▸ Relation.ReflTransGen.single h2)
          by_cases h4 : c = r
          · exact Or.inr (h4 ▸ Relation.ReflTransGen.refl)
          exact Or.inl (ih.tail ⟨h2, h3, h4⟩)
        · exact Or.inr (ih.tail h2)
    exact (reach_from hr ((h1 b hreach).resolve_left hpast)).resolve_left hbr
  have e2 : ∀ (q : P → S → S → ℝ) c, gapM q [(t, p')] c b = chance (q p') t c b := fun q c => by simp [gapM]
  have hle := fun c => chance_faster hr (hq p') (hq' p') (hs.2 p') (hf p' hpp) hrb hbr ht0 (hT (t, p') (by simp)) c
  have h0 : ∀ c, 0 ≤ gapM q l a c := gapM_nonneg hq (fun x hx => (hl0 x hx).le) a
  rw [e1, gapM_append] at hpos
  rw [e1, gapM_append, gapM_append]
  simp only [e2] at hpos ⊢
  simp only [← gapM_other hs hlt]
  obtain ⟨c, -, hc⟩ := (Finset.sum_pos_iff_of_nonneg fun c _ => mul_nonneg (h0 c) (chance_nonneg (hq p').1 ht0.le c b)).mp hpos
  have h1 : 0 < gapM q l a c := lt_of_le_of_ne (h0 c) fun h => by rw [← h, zero_mul] at hc; exact lt_irrefl _ hc
  have h2 : 0 < chance (q p') t c b := (mul_pos_iff_of_pos_left h1).mp hc
  -- a state at the start of the period from which the unit comes to `r` in it
  obtain ⟨d, h3, h4⟩ : ∃ d, 0 < gapM q l a d ∧ 0 < chance (q p') t d r := by
    rcases gapM_past (r := r) hq hl0 h1 with h3 | h3
    · rcases past_or (r := r) (hq p') (reach_of_chance (hq p').1 h2) with h4 | h4
      · exact absurd (h3.trans h4) hpast
      · exact ⟨c, h1, chance_pos (hq p').1 (fun _ _ h => h) ht0 h4⟩
    · exact ⟨r, h3, chance_self_pos (hq p').1 ht0.le r⟩
  exact Finset.sum_lt_sum (fun c _ => mul_le_mul_of_nonneg_left (hle c).1 (h0 c)) ⟨d, Finset.mem_univ d, mul_lt_mul_of_pos_left ((hle d).2 h4) h3⟩

/-! ## Whole records -/

/-- Every gap of a record fits the theorem. `v` is what the visit before the first gap saw. -/
def AllFit (may : S → S → Prop) (r : S) (per : P → O) (p : O) : (S → ℝ) → List (Step S P) → Prop
  | _, [] => True
  | v, s :: l => s.Timely per ∧ s.Fits may r per p v ∧ AllFit may r per p s.w l

include hr hq hq' hs in
lemma back_faster {T : ℝ} (hf : ∀ x, per x = p → Faster r may T (q x) (q' x)) : ∀ {l : List (Step S P)} {v : S → ℝ}, (∀ s ∈ l, s.Legal) → (∀ s ∈ l, ∀ x ∈ s.pieces, x.1 ≤ T) →
    AllFit may r per p v l → ∀ a, v a ≠ 0 → back q l a ≤ back q' l a
  | [], _, _, _, _, _, _ => le_rfl
  | s :: l, v, hl, hT, ⟨g1, g2, g3⟩, a, ha => Finset.sum_le_sum fun b _ => by
      have hs' := hl s (by simp)
      have hl' : ∀ x ∈ l, x.Legal := fun x hx => hl x (by simp [hx])
      by_cases hb : s.w b = 0
      · rw [hb]; simp
      · exact mul_le_mul (stepM_faster hr hq hq' hs hf g1 (hT s (by simp)) g2 ha hb)
          (mul_le_mul_of_nonneg_left (back_faster hf hl' (fun x hx => hT x (by simp [hx])) g3 b hb) (hs'.2.2 b).1)
          (mul_nonneg (hs'.2.2 b).1 (back_nonneg hq hl' b)) (stepM_nonneg hq' hs' a b)

include hr hq hq' hs in
lemma back_faster_strict {T : ℝ} (hf : ∀ x, per x = p → Faster r may T (q x) (q' x)) {s : Step S P} {l₂ : List (Step S P)} {a₀ b₀ : S} (ho₂ : Only b₀ s.w)
    (hk : s.kind = .visit) (hend : s.EndsIn per p) (hbr : b₀ ≠ r) (hreach : Reach may a₀ b₀) (hpast : ¬Past may r a₀ b₀) :
    ∀ {l₁ : List (Step S P)} {v : S → ℝ}, (∀ s' ∈ l₁ ++ s :: l₂, s'.Legal) → (∀ s' ∈ l₁ ++ s :: l₂, ∀ x ∈ s'.pieces, x.1 ≤ T) →
    AllFit may r per p v (l₁ ++ s :: l₂) → Only a₀ (lastW v l₁) → ∀ a, v a ≠ 0 → 0 < back q (l₁ ++ s :: l₂) a →
    back q (l₁ ++ s :: l₂) a < back q' (l₁ ++ s :: l₂) a
  | [], v, hl, hT, ⟨g1, g2, g3⟩, ho, a, ha, hpos => by
    obtain rfl := ho a ha
    have hs' := hl s (by simp)
    have hl' : ∀ x ∈ l₂, x.Legal := fun x hx => hl x (by simp [hx])
    have one : ∀ q : P → S → S → ℝ, back q ([] ++ s :: l₂) a = stepM q s a b₀ * (s.w b₀ * back q l₂ b₀) := fun q =>
      Finset.sum_eq_single b₀ (fun b _ hb => by
        have : s.w b = 0 := by by_contra hc; exact hb (ho₂ b hc)
        rw [this]; simp) (by simp)
    rw [one] at hpos ⊢; rw [one]
    have h1 : 0 < stepM q s a b₀ := lt_of_le_of_ne (stepM_nonneg hq hs' a b₀) fun h => by rw [← h, zero_mul] at hpos; exact lt_irrefl _ hpos
    have h2 := (mul_pos_iff_of_pos_left h1).mp hpos
    have h3 : s.w b₀ ≠ 0 := fun h => by rw [h, zero_mul] at h2; exact lt_irrefl _ h2
    have h4 := back_faster hr hq hq' hs hf hl' (fun x hx => hT x (by simp [hx])) g3 b₀ h3
    exact mul_lt_mul_of_lt_of_le_of_nonneg_of_pos (stepM_faster_strict hr hq hq' hs hf g1 (hT s (by simp)) hk hend hbr hreach hpast h1)
      (mul_le_mul_of_nonneg_left h4 (hs'.2.2 b₀).1) h1.le (h2.trans_le (mul_le_mul_of_nonneg_left h4 (hs'.2.2 b₀).1))
  | s₁ :: l₁, v, hl, hT, ⟨g1, g2, g3⟩, ho, a, ha, hpos => by
    have hs' := hl s₁ (by simp)
    have hl' : ∀ x ∈ l₁ ++ s :: l₂, x.Legal := fun x hx => hl x (List.mem_cons_of_mem _ hx)
    have hT' : ∀ x ∈ l₁ ++ s :: l₂, ∀ y ∈ x.pieces, y.1 ≤ T := fun x hx => hT x (List.mem_cons_of_mem _ hx)
    have h0 : ∀ b, 0 ≤ stepM q s₁ a b * (s₁.w b * back q (l₁ ++ s :: l₂) b) := fun b =>
      mul_nonneg (stepM_nonneg hq hs' a b) (mul_nonneg (hs'.2.2 b).1 (back_nonneg hq hl' b))
    have hle := back_faster hr hq hq' hs hf hl' hT' g3
    obtain ⟨b, -, hb⟩ := (Finset.sum_pos_iff_of_nonneg fun b _ => h0 b).mp hpos
    have h1 : 0 < stepM q s₁ a b := lt_of_le_of_ne (stepM_nonneg hq hs' a b) fun h => by rw [← h, zero_mul] at hb; exact lt_irrefl _ hb
    have h2 := (mul_pos_iff_of_pos_left h1).mp hb
    have h3 : 0 < s₁.w b := lt_of_le_of_ne (hs'.2.2 b).1 fun h => by rw [← h, zero_mul] at h2; exact lt_irrefl _ h2
    have h4 := (mul_pos_iff_of_pos_left h3).mp h2
    have h5 := back_faster_strict hf ho₂ hk hend hbr hreach hpast hl' hT' g3 ho b h3.ne' h4
    refine Finset.sum_lt_sum (fun d _ => ?_) ⟨b, Finset.mem_univ b, ?_⟩
    · by_cases hd : s₁.w d = 0
      · rw [hd]; simp
      · exact mul_le_mul (stepM_faster hr hq hq' hs hf g1 (hT s₁ (by simp)) g2 ha hd) (mul_le_mul_of_nonneg_left (hle d hd) (hs'.2.2 d).1)
          (mul_nonneg (hs'.2.2 d).1 (back_nonneg hq hl' d)) (stepM_nonneg hq' hs' a d)
    · exact mul_lt_mul_of_le_of_lt_of_nonneg_of_pos (stepM_faster hr hq hq' hs hf g1 (hT s₁ (by simp)) g2 ha h3.ne') (mul_lt_mul_of_pos_left h5 h3)
        h2.le (h1.trans_le (stepM_faster hr hq hq' hs hf g1 (hT s₁ (by simp)) g2 ha h3.ne'))

end

/-- The hypotheses of Theorem 8 on the data. The state `r` is left for final states only; no visit but a unit's first has seen it, nor said that the unit may
have been in it (a move into it at a known time can have been seen); and no move into the states that it is left for has a known time, but for one from a state seen before that is not `r`. In `p`, or before it, ends
every gap at the end of which a unit can have been in one of those states after being in `r`; and over some gap that ends in `p` a unit went from a state to another
with no way between them but through `r`. -/
structure ThroughOnly (may : S → S → Prop) (r : S) (per : P → O) (p : O) (u : ρ → Unit' S P) : Prop where
  left : ∃ k, may r k
  final : OnlyToFinal may r
  legal : ∀ i, (u i).Legal may
  fits : ∀ i, AllFit may r per p (u i).first (u i).steps
  gap : ∃ i l₁ s l₂ a b, (u i).steps = l₁ ++ s :: l₂ ∧ Only a (lastW (u i).first l₁) ∧ Only b s.w ∧ s.kind = .visit ∧ s.EndsIn per p ∧ Reach may a b ∧
    ¬Past may r a b

/-- With such data any faster rates out of `r` in the period `p` are better. -/
lemma records_faster {u : ρ → Unit' S P} (H : ThroughOnly may r per p u) : ∃ T : ℝ, ∀ q q', AllowedIn may q → AllowedIn may q' → OnlyIn r per p q q' →
    (∀ x, per x = p → Faster r may T (q x) (q' x)) → 0 < recordLik u q → recordLik u q < recordLik u q' := by
  classical
  obtain ⟨hrr, hr, hu, hfit, hgap⟩ := H
  -- all the lengths are at most `T`
  obtain ⟨T, hT⟩ : ∃ T : ℝ, ∀ i, ∀ s ∈ (u i).steps, ∀ x ∈ s.pieces, x.1 ≤ T := by
    have h1 : ∀ i, ∃ T : ℝ, ∀ s ∈ (u i).steps, ∀ x ∈ s.pieces, x.1 ≤ T := fun i => by
      obtain ⟨T, hT⟩ := (((u i).steps.flatMap fun s => s.pieces.map Prod.fst).toFinset).bddAbove
      exact ⟨T, fun s hs x hx => hT (by simp only [List.coe_toFinset, mem_ofPred_eq, List.mem_flatMap, List.mem_map]; exact ⟨s, hs, x, hx, rfl⟩)⟩
    choose T hT using h1
    obtain ⟨T', hT'⟩ := (Finset.univ.image T).bddAbove
    exact ⟨T', fun i s hs x hx => (hT i s hs x hx).trans (hT' (by simp))⟩
  refine ⟨T, fun q q' hq hq' hs hf hpos => ?_⟩
  have hunit : ∀ i, 0 < unitLik q (u i) := fun i => by
    refine lt_of_le_of_ne (unitLik_nonneg hq (hu i)) fun h => hpos.ne' ?_
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by rw [← h, zero_rpow (hu i).1.ne'])
  have hle : ∀ i, unitLik q (u i) ≤ unitLik q' (u i) := fun i => Finset.sum_le_sum fun a _ => by
    by_cases ha : (u i).first a = 0
    · rw [ha]; simp
    · exact mul_le_mul_of_nonneg_left (back_faster hr hq hq' hs hf (hu i).2.2.1 (hT i) (hfit i) a ha) ((hu i).2.1 a)
  obtain ⟨i, l₁, s, l₂, a₀, b₀, e, ho₁, ho₂, hk, hend, hreach, hpast⟩ := hgap
  have hstrict : unitLik q (u i) < unitLik q' (u i) := by
    obtain ⟨a, -, ha⟩ := (Finset.sum_pos_iff_of_nonneg fun a _ => mul_nonneg ((hu i).2.1 a) (back_nonneg hq (hu i).2.2.1 a)).mp (hunit i)
    have h1 : 0 < (u i).first a := lt_of_le_of_ne ((hu i).2.1 a) fun h => by rw [← h, zero_mul] at ha; exact lt_irrefl _ ha
    have h2 := (mul_pos_iff_of_pos_left h1).mp ha
    have hbr : b₀ ≠ r := fun h => by
      -- the end is not `r`, as no visit but the first saw it
      have hfs : ∀ {l : List (Step S P)} {v : S → ℝ}, AllFit may r per p v l → ∀ s ∈ l, s.w r ≠ 0 → s.kind ≠ .visit := fun {l} => by
        induction l with
        | nil => intro v _ s hs; simp at hs
        | cons s l ih => intro v hv x hx; rcases List.mem_cons.mp hx with rfl | hx; exacts [fun h => (hv.2.1.1 h).1, ih hv.2.2 x hx]
      have hw : s.w r = 0 := by_contra fun h => hfs (hfit i) s (by rw [e]; simp) h hk
      have hzero : ∀ b, s.w b = 0 := fun b => by
        by_contra hc; exact hc ((ho₂ b hc).trans h ▸ hw)
      obtain ⟨-, -, -, a, h3, h4⟩ := hu i
      -- the record then says that nothing can have been seen
      have hno : ∀ (l : List (Step S P)) a, Follows may (l ++ s :: l₂) a → False := fun l => by
        induction l with
        | nil => rintro a ⟨b, -, hb, -⟩; exact hb (hzero b)
        | cons x l ih => rintro a ⟨b, -, -, hb⟩; exact ih b hb
      rw [e] at h4; exact hno l₁ a h4
    refine Finset.sum_lt_sum (fun a _ => ?_) ⟨a, Finset.mem_univ a, mul_lt_mul_of_pos_left ?_ h1⟩
    · by_cases ha : (u i).first a = 0
      · rw [ha]; simp
      · exact mul_le_mul_of_nonneg_left (back_faster hr hq hq' hs hf (hu i).2.2.1 (hT i) (hfit i) a ha) ((hu i).2.1 a)
    · have hl := (hu i).2.2.1
      have hT' := hT i
      have hfit' := hfit i
      rw [e] at h2 hl hT' hfit' ⊢
      exact back_faster_strict hr hq hq' hs hf ho₂ hk hend hbr hreach hpast hl hT' hfit' ho₁ a h1.ne' h2
  exact Finset.prod_lt_prod₀ (fun i _ => rpow_pos_of_pos (hunit i) _) (fun i _ => rpow_le_rpow (hunit i).le (hle i) (hu i).1.le)
    ⟨i, Finset.mem_univ i, rpow_lt_rpow (hunit i).le hstrict (hu i).1⟩

/-- **Theorem 8** of multistate.rst. With such data (`ThroughOnly`) there are no best rates, where each allowed move has a rate of its own in each period. (A
visit can say "one of several states", and no way back is not asked for.) -/
theorem records_none_first_visits {r : S} {p : O} [Fintype O] {u : ρ → Unit' S O} (H : ThroughOnly may r id p u) :
    ¬∃ q, AllowedIn may q ∧ 0 < recordLik u q ∧ ∀ q', AllowedIn may q' → recordLik u q' ≤ recordLik u q := by
  classical
  rintro ⟨q, hq, hpos, hbest⟩
  obtain ⟨T, hT⟩ := records_faster H
  obtain ⟨g, hg1, hg2, hg3⟩ := exists_faster (hq p) H.left (fun h => H.final r h r h) T
  refine absurd (hbest (Function.update q p g) fun p' => ?_) (not_le.mpr (hT q _ hq (fun p' => ?_) ⟨fun x h => ?_, fun x => ?_⟩ (fun x h => ?_) hpos))
  · by_cases h : p' = p
    · subst h; simpa using hg1
    · simpa [Function.update_of_ne h] using hq p'
  · by_cases h : p' = p
    · subst h; simpa using hg1
    · simpa [Function.update_of_ne h] using hq p'
  · simp [Function.update_of_ne (show x ≠ p from h)]
  · by_cases h : x = p
    · subst h; simpa using hg2
    · intro c _; simp [Function.update_of_ne h]
  · obtain rfl : x = p := h
    simpa using hg3

/-- The rates `q` with those out of `r` in the period `p` all multiplied by `c`. -/
noncomputable def sped (r : S) (per : P → O) (p : O) (c : ℝ) (q : P → S → S → ℝ) : P → S → S → ℝ :=
  fun x a b => if per x = p ∧ a = r then c * q x a b else q x a b

/-- **Theorem 8** of multistate.rst, with covariates: the rates `x` of a gap are those of its period `per x` and of its covariates, and all are above 0. If
with any rates of the model (`J`) those in which the moves out of `r` are `c` times as fast in the period `p`, for every covariate, are some of the model too, as
they are where each move has a rate of its own in each period, there are no best rates. -/
theorem records_none_first_visits_covariates {u : ρ → Unit' S P} (H : ThroughOnly may r per p u) {J : Set (P → S → S → ℝ)}
    (hJ : ∀ q ∈ J, AllowedIn may q ∧ ∀ x a b, may a b → 0 < q x a b) (hsp : ∀ q ∈ J, ∀ c, 1 < c → sped r per p c q ∈ J) :
    ¬∃ q ∈ J, 0 < recordLik u q ∧ ∀ q' ∈ J, recordLik u q' ≤ recordLik u q := by
  rintro ⟨q, hq, hpos, hbest⟩
  obtain ⟨T, hT⟩ := records_faster H
  have h2 := hsp q hq 2 (by norm_num)
  obtain ⟨hal, hp0⟩ := hJ q hq
  have hself : ¬may r r := fun h => H.final r h r h
  refine absurd (hbest _ h2) (not_le.mpr (hT q _ hal (hJ _ h2).1 ⟨fun x h => ?_, fun x c hc => ?_⟩ (fun x h => ?_) hpos))
  · funext a b; simp [sped, h]
  · funext b; simp [sped, hc]
  · have e : ∀ b, sped r per p 2 q x r b = 2 * q x r b := fun b => by simp [sped, h]
    have eL : leave (sped r per p 2 q x) r = 2 * leave (q x) r := by
      unfold leave; rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun c _ => by rw [e]; split_ifs <;> ring
    obtain ⟨k₀, hk₀⟩ := H.left
    have hL : 0 < leave (q x) r := Finset.sum_pos' (fun c _ => by split_ifs; exacts [le_rfl, (hal x).1 r c]) ⟨k₀, Finset.mem_univ _, by
      rw [ite_eq_right fun h => hself (by rwa [h] at hk₀)]; exact hp0 x r k₀ hk₀⟩
    refine ⟨by rw [eL]; positivity, fun k hk z hz _ => ?_⟩
    rw [ite_eq_right hL.ne', eL, e, mul_div_mul_left _ _ (two_ne_zero)]
    refine mul_lt_mul_of_pos_left ?_ (div_pos (hp0 x r k hk) hL)
    have := mul_pos hL hz
    exact sub_lt_sub_left (exp_lt_exp.mpr (by nlinarith)) 1

end Surpyval.MultistateVisits

#print axioms Surpyval.MultistateVisits.records_none_first_visits
#print axioms Surpyval.MultistateVisits.records_none_first_visits_covariates
