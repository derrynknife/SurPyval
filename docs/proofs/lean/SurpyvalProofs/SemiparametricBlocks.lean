import SurpyvalProofs.SemiparametricIntervals

/-!
# Proportional hazards, intervals, no truncation: one value of the baseline for each block of ends

The first part of the section "Proportional hazards, one cause, no truncation" of `docs/proofs/semiparametric.rst` ("The steps"), and **Theorem 1** over all baselines.

A baseline is any curve `G` of the chance to live past an age at the hazard ratio 1: it does not rise, and is between 0 and 1. (`G = exp (-Λ)`, so an infinite `Λ` is `G = 0`.) The ages can be in any order with no two alike left out: `T` is any linear order, so that "just before an age" can be an age of its own.

A *block* is named by its last right end: a right end after which a left end comes before any other right end (`IsLast`). `lo t` is the last block at or before `t`, `hi t` the first at or after it.

* `blocks_lose_nothing`: with the value at the last right end of its block for each end, no row's chance is lower;
* `blocks_curve`: these are the chances of a curve again;
* `curves_best_iff`: **Theorem 1**, over all curves.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricIntervals

variable {p : ℕ} {ι T : Type*} [Fintype ι] [LinearOrder T]

/-- `n` units known to have failed after `l` and by `r`: `none` for the start, and for no end. -/
structure AgeRow (p : ℕ) (T : Type*) where
  l : Option T
  r : Option T
  z : Fin p → ℝ
  n : ℝ

/-- The rows that make sense: a weight above 0, and the ends in order. -/
def AgeRow.Legal (r : AgeRow p T) : Prop := 0 < r.n ∧ ∀ a b, r.l = some a → r.r = some b → a < b

/-- The chance to be alive at an end: 1 at the start, 0 without an end. -/
noncomputable def aliveL (G : T → ℝ) (e : ℝ) : Option T → ℝ
  | none => 1
  | some t => G t ^ e

noncomputable def aliveR (G : T → ℝ) (e : ℝ) : Option T → ℝ
  | none => 0
  | some t => G t ^ e

/-- The chance of what is known. -/
noncomputable def AgeRow.chance (r : AgeRow p T) (β : Fin p → ℝ) (G : T → ℝ) : ℝ := aliveL G (exp (β ⬝ᵥ r.z)) r.l - aliveR G (exp (β ⬝ᵥ r.z)) r.r

/-- A baseline. -/
def Curve (G : T → ℝ) : Prop := Antitone G ∧ ∀ t, 0 ≤ G t ∧ G t ≤ 1

/-! ## The blocks -/

/-- The last right end of a block: a left end comes at it or later, with no right end between. -/
def IsLast (D : ι → AgeRow p T) (t : T) : Prop := (∃ i, (D i).r = some t) ∧ ∃ j a, (D j).l = some a ∧ t ≤ a ∧ ∀ i b, (D i).r = some b → t < b → a < b

open Classical in
/-- All of these. -/
noncomputable def lasts (D : ι → AgeRow p T) : Finset T := (univ.biUnion fun i => (D i).r.toFinset).filter (IsLast D)

lemma mem_lasts (D : ι → AgeRow p T) (t : T) : t ∈ lasts D ↔ IsLast D t := by
  classical
  simp only [lasts, mem_filter, mem_biUnion, mem_univ, true_and, Option.mem_toFinset, Option.mem_def, and_iff_right_iff_imp]
  exact fun h => h.1

/-- Their number, and the `k`-th in order. -/
noncomputable abbrev count (D : ι → AgeRow p T) : ℕ := (lasts D).card
noncomputable def last (D : ι → AgeRow p T) : Fin (count D) ↪o T := (lasts D).orderEmbOfFin rfl

lemma last_spec (D : ι → AgeRow p T) (k : Fin (count D)) : IsLast D (last D k) := (mem_lasts D _).1 (orderEmbOfFin_mem _ rfl k)

lemma last_onto (D : ι → AgeRow p T) {t : T} (h : IsLast D t) : ∃ k, last D k = t := by
  have := range_orderEmbOfFin (lasts D) rfl
  have h2 : t ∈ Set.range ((lasts D).orderEmbOfFin rfl) := by rw [this]; exact (mem_lasts D t).2 h
  exact h2

open Classical in
/-- The last block at or before `t`. -/
noncomputable def lo (D : ι → AgeRow p T) (t : T) : Option (Fin (count D)) :=
  if h : (univ.filter fun k => last D k ≤ t).Nonempty then some ((univ.filter fun k => last D k ≤ t).max' h) else none

open Classical in
/-- The first block at or after `t`. -/
noncomputable def hi (D : ι → AgeRow p T) (t : T) : Option (Fin (count D)) :=
  if h : (univ.filter fun k => t ≤ last D k).Nonempty then some ((univ.filter fun k => t ≤ last D k).min' h) else none

lemma lo_some {D : ι → AgeRow p T} {t : T} {k : Fin (count D)} : lo D t = some k ↔ last D k ≤ t ∧ ∀ j, last D j ≤ t → j ≤ k := by
  classical
  unfold lo
  split_ifs with h
  · rw [Option.some_inj]
    constructor
    · rintro rfl
      exact ⟨(mem_filter.1 (max'_mem _ h)).2, fun j hj => le_max' _ j (by simpa using hj)⟩
    · rintro ⟨h1, h2⟩
      exact le_antisymm (h2 _ (mem_filter.1 (max'_mem _ h)).2) (le_max' _ k (by simpa using h1))
  · simp only [false_iff, not_and]
    exact fun h1 _ => h ⟨k, mem_filter.2 ⟨mem_univ _, h1⟩⟩

lemma lo_none {D : ι → AgeRow p T} {t : T} : lo D t = none ↔ ∀ j, t < last D j := by
  classical
  unfold lo
  split_ifs with h
  · simp only [false_iff, not_forall, not_lt]
    exact ⟨_, (mem_filter.1 (max'_mem _ h)).2⟩
  · simp only [true_iff]
    exact fun j => not_le.1 fun hj => h ⟨j, mem_filter.2 ⟨mem_univ _, hj⟩⟩

lemma hi_some {D : ι → AgeRow p T} {t : T} {k : Fin (count D)} : hi D t = some k ↔ t ≤ last D k ∧ ∀ j, t ≤ last D j → k ≤ j := by
  classical
  unfold hi
  split_ifs with h
  · rw [Option.some_inj]
    constructor
    · rintro rfl
      exact ⟨(mem_filter.1 (min'_mem _ h)).2, fun j hj => min'_le _ j (by simpa using hj)⟩
    · rintro ⟨h1, h2⟩
      exact le_antisymm (min'_le _ k (by simpa using h1)) (h2 _ (mem_filter.1 (min'_mem _ h)).2)
  · simp only [false_iff, not_and]
    exact fun h1 _ => h ⟨k, mem_filter.2 ⟨mem_univ _, h1⟩⟩

lemma hi_none {D : ι → AgeRow p T} {t : T} : hi D t = none ↔ ∀ j, last D j < t := by
  classical
  unfold hi
  split_ifs with h
  · simp only [false_iff, not_forall, not_lt]
    exact ⟨_, (mem_filter.1 (min'_mem _ h)).2⟩
  · simp only [true_iff]
    exact fun j => not_le.1 fun hj => h ⟨j, mem_filter.2 ⟨mem_univ _, hj⟩⟩

/-- The row in blocks. -/
noncomputable def blockRow (D : ι → AgeRow p T) (i : ι) : AgeRow p (Fin (count D)) where
  l := (D i).l.bind (lo D)
  r := (D i).r.bind (hi D)
  z := (D i).z
  n := (D i).n

lemma blockRow_legal {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) (i : ι) : (blockRow D i).Legal := by
  refine ⟨(hD i).1, fun a b ha hb => ?_⟩
  obtain ⟨s, h1, h2⟩ := Option.bind_eq_some_iff.1 ha
  obtain ⟨t, h3, h4⟩ := Option.bind_eq_some_iff.1 hb
  have := (hD i).2 s t h1 h3
  exact (last D).lt_iff_lt.1 ((lo_some.1 h2).1.trans_lt (this.trans_le (hi_some.1 h4).1))

/-- **The steps** (before Theorem 1 of semiparametric.rst): with the value at the last right end of its block for every end, no row's chance is lower, whatever the coefficients. -/
theorem blocks_lose_nothing (D : ι → AgeRow p T) {G : T → ℝ} (hG : Curve G) (β : Fin p → ℝ) (i : ι) : (D i).chance β G ≤ (blockRow D i).chance β (G ∘ last D) := by
  have he := exp_pos (β ⬝ᵥ (D i).z)
  have one : ∀ t, G t ^ exp (β ⬝ᵥ (D i).z) ≤ 1 := fun t => rpow_le_one (hG.2 t).1 (hG.2 t).2 he.le
  have mono : ∀ {s t}, s ≤ t → G t ^ exp (β ⬝ᵥ (D i).z) ≤ G s ^ exp (β ⬝ᵥ (D i).z) := fun h => rpow_le_rpow (hG.2 _).1 (hG.1 h) he.le
  refine sub_le_sub ?_ ?_
  · simp only [blockRow]
    rcases (D i).l with _ | t
    · exact le_rfl
    · simp only [Option.bind_some]
      rcases h : lo D t with _ | k
      · exact one t
      · exact mono (lo_some.1 h).1
  · simp only [blockRow]
    rcases (D i).r with _ | t
    · exact le_rfl
    · simp only [Option.bind_some]
      rcases h : hi D t with _ | k
      · exact rpow_nonneg (hG.2 t).1 _
      · exact mono (hi_some.1 h).1

open Classical in
/-- The curve with the values `H`: that of the block before, until a right end comes, and then that of the block to come. -/
noncomputable def spread (D : ι → AgeRow p T) (H : Fin (count D) → ℝ) (t : T) : ℝ :=
  if ∃ i b, (D i).r = some b ∧ b ≤ t ∧ ∀ k, last D k ≤ t → last D k < b then (match hi D t with | none => 0 | some k => H k) else match lo D t with | none => 1 | some k => H k

lemma spread_right (D : ι → AgeRow p T) (H : Fin (count D) → ℝ) {i : ι} {t : T} (h : (D i).r = some t) : spread D H t = match hi D t with | none => 0 | some k => H k := by
  unfold spread
  split_ifs with h1
  · rfl
  · -- then `t` is itself a last one
    push Not at h1
    obtain ⟨k, hk, hk'⟩ := h1 i t h le_rfl
    have e := le_antisymm hk hk'
    have e1 : lo D t = some k := lo_some.2 ⟨hk, fun j hj => (last D).le_iff_le.1 (hj.trans hk')⟩
    have e2 : hi D t = some k := hi_some.2 ⟨hk', fun j hj => (last D).le_iff_le.1 (hk.trans hj)⟩
    rw [e1, e2]

lemma spread_left (D : ι → AgeRow p T) (H : Fin (count D) → ℝ) {i : ι} {t : T} (h : (D i).l = some t) : spread D H t = match lo D t with | none => 1 | some k => H k := by
  classical
  unfold spread
  split_ifs with h1
  · exfalso
    obtain ⟨j, b, hb, hbt, hlast⟩ := h1
    -- the last right end up to `t` would be a last one
    set R : Finset T := (univ.biUnion fun i => (D i).r.toFinset).filter (· ≤ t)
    have mem : ∀ {c}, c ∈ R ↔ (∃ i, (D i).r = some c) ∧ c ≤ t := fun {c} => by simp [R]
    have ne : R.Nonempty := ⟨b, mem.2 ⟨⟨j, hb⟩, hbt⟩⟩
    obtain ⟨⟨i', hi'⟩, hle⟩ := mem.1 (max'_mem R ne)
    obtain ⟨k, hk⟩ := last_onto D (t := R.max' ne) ⟨⟨i', hi'⟩, i, t, h, hle, fun x c hc hlt => not_le.1 fun hct => absurd (le_max' R c (mem.2 ⟨⟨x, hc⟩, hct⟩)) (not_le.2 hlt)⟩
    have h2 := hlast k (hk ▸ hle)
    rw [hk] at h2
    exact absurd (le_max' R b (mem.2 ⟨⟨j, hb⟩, hbt⟩)) (not_le.2 h2)
  · rfl

/-- The chances in blocks are those of a curve again. -/
theorem blocks_curve (D : ι → AgeRow p T) {H : Fin (count D) → ℝ} (hH : Curve H) : Curve (spread D H) ∧ ∀ β i, (D i).chance β (spread D H) = (blockRow D i).chance β H := by
  classical
  have val : ∀ t, (0 ≤ (match hi D t with | none => (0:ℝ) | some k => H k) ∧ (match hi D t with | none => (0:ℝ) | some k => H k) ≤ 1) ∧
      0 ≤ (match lo D t with | none => (1:ℝ) | some k => H k) ∧ (match lo D t with | none => (1:ℝ) | some k => H k) ≤ 1 := fun t => by
    constructor
    · rcases hi D t with _ | k
      · simp
      · exact hH.2 k
    · rcases lo D t with _ | k
      · simp
      · exact hH.2 k
  have hilo : ∀ t, (match hi D t with | none => (0:ℝ) | some k => H k) ≤ match lo D t with | none => (1:ℝ) | some k => H k := fun t => by
    rcases h1 : hi D t with _ | k
    · exact (val t).2.1
    · rcases h2 : lo D t with _ | j
      · exact (hH.2 k).2
      · exact hH.1 ((last D).le_iff_le.1 ((lo_some.1 h2).1.trans (hi_some.1 h1).1))
  have hhi : ∀ {s t}, s ≤ t → (match hi D t with | none => (0:ℝ) | some k => H k) ≤ match hi D s with | none => (0:ℝ) | some k => H k := fun {s t} hst => by
    rcases h1 : hi D t with _ | k
    · exact (val s).1.1
    · rcases h2 : hi D s with _ | j
      · exact absurd (hi_none.1 h2 k) (not_lt.2 (hst.trans (hi_some.1 h1).1))
      · exact hH.1 ((hi_some.1 h2).2 k (hst.trans (hi_some.1 h1).1))
  have hlo : ∀ {s t}, s ≤ t → (match lo D t with | none => (1:ℝ) | some k => H k) ≤ match lo D s with | none => (1:ℝ) | some k => H k := fun {s t} hst => by
    rcases h1 : lo D s with _ | k
    · exact (val t).2.2
    · rcases h2 : lo D t with _ | j
      · exact absurd (lo_none.1 h2 k) (not_lt.2 ((lo_some.1 h1).1.trans hst))
      · exact hH.1 ((lo_some.1 h2).2 k ((lo_some.1 h1).1.trans hst))
  refine ⟨⟨fun s t hst => ?_, fun t => ?_⟩, fun β i => ?_⟩
  · unfold spread
    split_ifs with h1 h2 h2
    · exact hhi hst
    · exact (hilo t).trans (hlo hst)
    · -- the right end before `s` has a block between it and `t`
      obtain ⟨i, b, hb, hbs, hlast⟩ := h2
      have h3 : ∃ k, last D k ≤ t ∧ b ≤ last D k := by
        by_contra hc
        push Not at hc
        exact h1 ⟨i, b, hb, hbs.trans hst, fun k hk => hc k hk⟩
      obtain ⟨k, hk, hbk⟩ := h3
      have hsk : s ≤ last D k := by
        by_contra hc
        exact absurd (hlast k (not_le.1 hc).le) (not_lt.2 hbk)
      rcases e1 : lo D t with _ | j
      · exact absurd (lo_none.1 e1 k) (not_lt.2 hk)
      · rcases e2 : hi D s with _ | j'
        · exact absurd (hi_none.1 e2 k) (not_lt.2 hsk)
        · exact hH.1 (((hi_some.1 e2).2 k hsk).trans ((lo_some.1 e1).2 k hk))
    · exact hlo hst
  · unfold spread
    split_ifs
    · exact (val t).1
    · exact (val t).2
  · refine congrArg₂ (· - ·) ?_ ?_
    · simp only [blockRow]
      rcases h : (D i).l with _ | t
      · rfl
      · simp only [Option.bind_some, aliveL, spread_left D H h]
        rcases lo D t with _ | k
        · exact one_rpow _
        · rfl
    · simp only [blockRow]
      rcases h : (D i).r with _ | t
      · rfl
      · simp only [Option.bind_some, aliveR, spread_right D H h]
        rcases hi D t with _ | k
        · exact zero_rpow (exp_pos _).ne'
        · rfl

/-! ## Theorem 1, over all curves -/

/-- The log-likelihood of the coefficients and a curve. -/
noncomputable def ageLik (D : ι → AgeRow p T) (β : Fin p → ℝ) (G : T → ℝ) : ℝ := ∑ i, (D i).n * log ((D i).chance β G)

/-- A curve at which no row has the chance 0. -/
def FineCurve (D : ι → AgeRow p T) (β : Fin p → ℝ) (G : T → ℝ) : Prop := Curve G ∧ ∀ i, 0 < (D i).chance β G

/-- A best answer among all coefficients and curves. -/
def BestCurve (D : ι → AgeRow p T) (β : Fin p → ℝ) (G : T → ℝ) : Prop := FineCurve D β G ∧ ∀ β' G', FineCurve D β' G' → ageLik D β' G' ≤ ageLik D β G

/-- What is known of a row with these ends; `none` if it allows every age that is left, so that it is certain. -/
def toKnown {m : ℕ} : Option (Fin m) → Option (Fin m) → Option (Known m)
  | some a, some b => if h : a < b then some (.between a b h) else none
  | some a, none => some (.running a)
  | none, some b => some (.found b)
  | none, none => none

/-- What is known of a row in blocks. -/
noncomputable def known (D : ι → AgeRow p T) (i : ι) : Option (Known (count D)) := toKnown (blockRow D i).l (blockRow D i).r

/-- The rows in blocks, but for those that are certain. -/
noncomputable def intRows (D : ι → AgeRow p T) (i : {i // (known D i).isSome}) : IntRow p (count D) where
  known := (known D i).get i.2
  z := (D i).z
  n := (D i).n

lemma alive_eq (t e : ℝ) : exp (-exp t) ^ exp e = lives t e := by rw [← exp_mul, lives, neg_mul]

lemma toKnown_chance {m : ℕ} {r : AgeRow p (Fin m)} (hr : r.Legal) (x : Par p m) :
    (r.chance x.1 fun k => exp (-exp (x.2 k))) = match toKnown r.l r.r with | none => 1 | some k => IntRow.chance ⟨k, r.z, r.n⟩ x := by
  obtain ⟨l, r, z, n⟩ := r
  obtain ⟨-, hr⟩ := hr
  rcases l with _ | a <;> rcases r with _ | b
  · simp [AgeRow.chance, aliveL, aliveR, toKnown]
  · simp only [AgeRow.chance, aliveL, aliveR, toKnown, IntRow.chance, alive_eq]
  · simp only [AgeRow.chance, aliveL, aliveR, toKnown, IntRow.chance, alive_eq, sub_zero]
  · have h : a < b := hr a b rfl rfl
    simp only [AgeRow.chance, aliveL, aliveR, toKnown, h, dite_true, IntRow.chance, alive_eq]

lemma toKnown_ends {m : ℕ} {l r : Option (Fin m)} (h : ∀ a b, l = some a → r = some b → a < b) {k : Known m} (hk : toKnown l r = some k) : k.left = l ∧ k.right = r := by
  rcases l with _ | a <;> rcases r with _ | b
  · simp [toKnown] at hk
  · simp only [toKnown, Option.some_inj] at hk; subst hk; exact ⟨rfl, rfl⟩
  · simp only [toKnown, Option.some_inj] at hk; subst hk; exact ⟨rfl, rfl⟩
  · simp only [toKnown, h a b rfl rfl, dite_true, Option.some_inj] at hk; subst hk; exact ⟨rfl, rfl⟩

lemma toKnown_some {m : ℕ} {l r : Option (Fin m)} (h : ∀ a b, l = some a → r = some b → a < b) (hs : l.isSome ∨ r.isSome) : (toKnown l r).isSome := by
  rcases l with _ | a <;> rcases r with _ | b
  · simp at hs
  · rfl
  · rfl
  · simp [toKnown, h a b rfl rfl]

/-- The chance of a row that says something, in blocks. -/
lemma chance_int {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) (x : Par p (count D)) (i : {i // (known D i).isSome}) :
    ((blockRow D i).chance x.1 fun k => exp (-exp (x.2 k))) = (intRows D i).chance x := by
  rw [toKnown_chance (blockRow_legal hD i)]
  obtain ⟨i, hi⟩ := i
  obtain ⟨k, hk⟩ := Option.isSome_iff_exists.1 hi
  have e : toKnown (blockRow D i).l (blockRow D i).r = some k := hk
  simp only [e, intRows, hk, Option.get_some]; rfl

lemma chance_certain {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) (x : Par p (count D)) {i : ι} (hi : ¬(known D i).isSome) : ((blockRow D i).chance x.1 fun k => exp (-exp (x.2 k))) = 1 := by
  rw [toKnown_chance (blockRow_legal hD i)]
  have e : toKnown (blockRow D i).l (blockRow D i).r = none := Option.not_isSome_iff_eq_none.1 hi
  simp only [e]

lemma lik_blocks {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) (x : Par p (count D)) :
    ∑ i, (D i).n * log ((blockRow D i).chance x.1 fun k => exp (-exp (x.2 k))) = intLik (intRows D) x := by
  classical
  rw [← Fintype.sum_subtype_add_sum_subtype fun i => (known D i).isSome]
  have h : ∑ i : {i // ¬(known D i).isSome}, (D i).n * log ((blockRow D i).chance x.1 fun k => exp (-exp (x.2 k))) = 0 := sum_eq_zero fun i _ => by rw [chance_certain hD x i.2, log_one, mul_zero]
  rw [h, add_zero]
  exact sum_congr rfl fun i _ => by rw [chance_int hD]; rfl

/-- In every block there is a right end and a left end. -/
lemma intRows_legal {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) : Legal (intRows D) := by
  have ends : ∀ i, ((blockRow D i).l.isSome ∨ (blockRow D i).r.isSome) → ∃ h : (known D i).isSome, (intRows D ⟨i, h⟩).known.left = (blockRow D i).l ∧ (intRows D ⟨i, h⟩).known.right = (blockRow D i).r := fun i hs => by
    have h1 := (blockRow_legal hD i).2
    have h2 : (known D i).isSome := toKnown_some h1 hs
    exact ⟨h2, toKnown_ends h1 (Option.some_get h2).symm⟩
  refine ⟨fun i => (hD i).1, fun k => ?_, fun k => ?_⟩
  · obtain ⟨-, j, a, ha, hle, hno⟩ := last_spec D k
    have e : (blockRow D j).l = some k := by
      simp only [blockRow, ha, Option.bind_some]
      refine lo_some.2 ⟨hle, fun j' hj' => not_lt.1 fun hlt => ?_⟩
      obtain ⟨⟨i, hi⟩, -⟩ := last_spec D j'
      exact absurd (hno i _ hi ((last D).lt_iff_lt.2 hlt)) (not_lt.2 hj')
    obtain ⟨h, h1, -⟩ := ends j (.inl (by rw [e]; rfl))
    exact ⟨⟨j, h⟩, h1.trans e⟩
  · obtain ⟨⟨i, hi⟩, -⟩ := last_spec D k
    have e : (blockRow D i).r = some k := by
      simp only [blockRow, hi, Option.bind_some]
      exact hi_some.2 ⟨le_rfl, fun j hj => (last D).le_iff_le.1 hj⟩
    obtain ⟨h, -, h1⟩ := ends i (.inr (by rw [e]; rfl))
    exact ⟨⟨i, h⟩, h1.trans e⟩

/-- Of coefficients and a curve at which no row has the chance 0, the same coefficients and a baseline in blocks that are at least as good. -/
lemma to_blocks {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) {β : Fin p → ℝ} {G : T → ℝ} (h : FineCurve D β G) : ∃ x, x.1 = β ∧ Fine (intRows D) x ∧ ageLik D β G ≤ intLik (intRows D) x := by
  have hl := intRows_legal hD
  have pos : ∀ i, 0 < (blockRow D i).chance β (G ∘ last D) := fun i => (h.2 i).trans_le (blocks_lose_nothing D h.1 β i)
  have in01 : ∀ k, 0 < G (last D k) ∧ G (last D k) < 1 := fun k => by
    constructor
    · obtain ⟨-, j, a, ha, hle, -⟩ := last_spec D k
      by_contra hc
      have h0 : G a = 0 := le_antisymm ((h.1.1 hle).trans (not_lt.1 hc)) (h.1.2 a).1
      have h1 := h.2 j
      simp only [AgeRow.chance, ha, aliveL, h0, zero_rpow (exp_pos _).ne'] at h1
      have : 0 ≤ aliveR G (exp (β ⬝ᵥ (D j).z)) (D j).r := by
        rcases (D j).r with _ | t
        · exact le_rfl
        · exact rpow_nonneg (h.1.2 t).1 _
      linarith
    · obtain ⟨⟨i, hi⟩, -⟩ := last_spec D k
      by_contra hc
      have h0 : G (last D k) = 1 := le_antisymm (h.1.2 _).2 (not_lt.1 hc)
      have h1 := h.2 i
      simp only [AgeRow.chance, hi, aliveR, h0, one_rpow] at h1
      have : aliveL G (exp (β ⬝ᵥ (D i).z)) (D i).l ≤ 1 := by
        rcases (D i).l with _ | t
        · exact le_rfl
        · exact rpow_le_one (h.1.2 t).1 (h.1.2 t).2 (exp_pos _).le
      linarith
  set x : Par p (count D) := (β, fun k => log (-log (G (last D k))))
  have hG : (fun k => exp (-exp (x.2 k))) = G ∘ last D := funext fun k => by
    have h1 := in01 k
    simp only [x, Function.comp_apply]
    rw [exp_log (neg_pos.2 (log_neg h1.1 h1.2)), neg_neg, exp_log h1.1]
  refine ⟨x, rfl, ⟨fun a b hab => ?_, fun i => ?_⟩, ?_⟩
  · have ha := in01 a; have hb := in01 b
    exact log_le_log (neg_pos.2 (log_neg ha.1 ha.2)) (neg_le_neg (log_le_log hb.1 (h.1.1 ((last D).monotone hab))))
  · rw [← chance_int hD, hG]; exact pos i
  · rw [← lik_blocks hD, hG]
    exact sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_log (h.2 i) (blocks_lose_nothing D h.1 β i)) (hD i).1.le

/-- And of a baseline in blocks a curve that is as good. -/
lemma of_blocks {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) {x : Par p (count D)} (h : Fine (intRows D) x) : ∃ G, FineCurve D x.1 G ∧ ageLik D x.1 G = intLik (intRows D) x := by
  have hH : Curve fun k => exp (-exp (x.2 k)) := ⟨fun a b hab => exp_le_exp.2 (neg_le_neg (exp_le_exp.2 (h.1 hab))), fun k => ⟨(exp_pos _).le, exp_le_one_iff.2 (neg_nonpos.2 (exp_pos _).le)⟩⟩
  obtain ⟨h1, h2⟩ := blocks_curve D hH
  refine ⟨_, ⟨h1, fun i => ?_⟩, ?_⟩
  · rw [h2]
    by_cases hi : (known D i).isSome
    · rw [chance_int hD x ⟨i, hi⟩]; exact h.2 _
    · rw [chance_certain hD x hi]; exact one_pos
  · rw [← lik_blocks hD]; exact sum_congr rfl fun i _ => by rw [h2]

/-- **Theorem 1** of semiparametric.rst, over all coefficients and all curves: there is a best answer exactly if no direction separates the rows in blocks strictly. -/
theorem curves_best_iff {D : ι → AgeRow p T} (hD : ∀ i, (D i).Legal) : (∃ β G, BestCurve D β G) ↔ ¬∃ d g, Strictly (intRows D) d g := by
  rw [← intervals_best_iff (intRows_legal hD).pos]
  constructor
  · rintro ⟨β, G, h1, h2⟩
    obtain ⟨x, rfl, hx, hle⟩ := to_blocks hD h1
    refine ⟨x, hx, fun y hy => ?_⟩
    obtain ⟨G', h3, h4⟩ := of_blocks hD hy
    exact (h4 ▸ h2 _ _ h3).trans hle
  · rintro ⟨x, hx, best⟩
    obtain ⟨G, h1, h2⟩ := of_blocks hD hx
    refine ⟨x.1, G, h1, fun β' G' h3 => ?_⟩
    obtain ⟨y, -, hy, hle⟩ := to_blocks hD h3
    exact (hle.trans (best y hy)).trans h2.ge

#print axioms curves_best_iff
#print axioms blocks_lose_nothing
#print axioms blocks_curve

end Surpyval.SemiparametricIntervals
