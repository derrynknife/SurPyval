import SurpyvalProofs.GeneralZeroMore
import SurpyvalProofs.CopulasWindows

/-!
# Theorem 3 of copulas.rst for a copula with a generator

`docs/proofs/copulas.rst`, Theorem 3: one ceiling on the number of peaks for all data with at most `K` rows of
at most `d` series, windows included. Here for any family whose generator is built by exponentials, logs,
quotients and powers. The page rests on a theorem of Khovanskii; `GeneralZeroTower.lean` takes its place.
-/

open Set Filter Topology

namespace Surpyval.CopulasCount

open CopulasRows CopulasWindows GeneralZeroCount

/-- What is needed of a family on an open interval `J` of its parameter. -/
structure Buildable (J : Set ℝ) (G : ℝ → Gen) : Prop where
  good : ∀ t ∈ J, (G t).Good
  tau : ∀ {L : Type} (w : L → ℝ), (∀ l, w l ∈ Ioc (0 : ℝ) 1) → Built J fun l t => (G t).tau (w l)
  g : ∀ {L : Type} (u : L → ℝ), (∀ l, u l ∈ Ioo (0 : ℝ) 1) → Built J fun l t => (G t).g (u l)
  D : ∀ {L : Type} (k : ℕ) (T : L → ℝ → ℝ), Built J T → (∀ l, ∀ t ∈ J, 0 < T l t) →
    Built J fun l t => (G t).D k (T l t)

/-- At all parameters 0, or at all above 0. -/
def Signed {L : Type} (J : Set ℝ) (T : L → ℝ → ℝ) : Prop := ∀ l, (∀ t ∈ J, T l t = 0) ∨ ∀ t ∈ J, 0 < T l t

section

variable {J : Set ℝ} {G : ℝ → Gen} (hB : Buildable J G) {L : Type}

include hB

lemma tau_signed (w : L → ℝ) (hw : ∀ l, w l ∈ Ioc (0 : ℝ) 1) : Signed J fun l t => (G t).tau (w l) := fun l => by
  rcases (hw l).2.eq_or_lt with h | h
  · exact Or.inl fun t ht => by simp only [h]; exact (hB.good t ht).falls.one
  · exact Or.inr fun t ht => (hB.good t ht).falls.pos ⟨(hw l).1, h⟩

lemma D_built (k : ℕ) {T : L → ℝ → ℝ} (hT : Built J T) (hs : Signed J T) (hk : k = 0 ∨ ∀ l, ∀ t ∈ J, 0 < T l t) :
    Built J fun l t => (G t).D k (T l t) := by
  classical
  rcases hk with rfl | hk
  · have pos : ∀ l, ∀ t ∈ J, 0 < if (∀ t ∈ J, T l t = 0) then 1 else T l t := fun l t ht => by
      split_ifs with h
      · exact one_pos
      · exact (hs l).resolve_left h t ht
    refine ((Built.const fun _ => 1).cases (hB.D 0 _ ((Built.const fun _ => 1).cases hT fun l => ∀ t ∈ J, T l t = 0) pos)
      fun l => ∀ t ∈ J, T l t = 0).congr fun l t ht => ?_
    by_cases h : ∀ t ∈ J, T l t = 0
    · rw [ite_eq_left h, h t ht]; exact (hB.good t ht).zero
    · rw [ite_eq_right h, ite_eq_right h]
  · exact hB.D k T hT hk

omit hB in
lemma Signed.add {T U : L → ℝ → ℝ} (h : Signed J T) (k : Signed J U) : Signed J fun l t => T l t + U l t := fun l => by
  rcases h l with a | a <;> rcases k l with b | b
  · exact Or.inl fun t ht => by simp only [a t ht, b t ht, add_zero]
  · exact Or.inr fun t ht => by simp only [a t ht, zero_add]; exact b t ht
  · exact Or.inr fun t ht => by simp only [b t ht, add_zero]; exact a t ht
  · exact Or.inr fun t ht => add_pos (a t ht) (b t ht)

/-- The chance or density of a row, its ranges given. -/
lemma rng_built (k m : ℕ) : ∀ r : L → List (ℝ × ℝ), (∀ l, (r l).length ≤ m ∧ CopulasRows.Legal (r l)) →
    ∀ T : L → ℝ → ℝ, Built J T → Signed J T → (k = 0 ∨ ∀ l, ∀ t ∈ J, 0 < T l t) →
      Built J fun l t => rng (G t).D (G t).tau k (r l) (T l t) := by
  classical
  induction m with
  | zero =>
    intro r hr T hT hs hk
    refine (D_built hB k hT hs hk).congr fun l t _ => ?_
    rw [List.length_eq_zero_iff.mp (Nat.le_zero.mp (hr l).1)]; rfl
  | succ m ih =>
    intro r hr T hT hs hk
    -- the first range, or one that does no harm
    set a : L → ℝ := fun l => ((r l).headD (1 / 2, 1)).1 with ha
    set b : L → ℝ := fun l => ((r l).headD (1 / 2, 1)).2 with hb
    have ab : ∀ l, 0 ≤ a l ∧ a l < b l ∧ b l ≤ 1 := fun l => by
      have := (hr l).2
      cases e : r l with
      | nil => simp only [ha, hb, e, List.headD_nil]; norm_num
      | cons p q => rw [e] at this; simpa [ha, hb, e] using this.head
    set a' : L → ℝ := fun l => if a l = 0 then 1 else a l with ha'
    have a'm : ∀ l, a' l ∈ Ioc (0 : ℝ) 1 := fun l => by
      simp only [ha']; split_ifs with h
      · norm_num
      · exact ⟨lt_of_le_of_ne (ab l).1 (Ne.symm h), ((ab l).2.1.trans_le (ab l).2.2).le⟩
    have bm : ∀ l, b l ∈ Ioc (0 : ℝ) 1 := fun l => ⟨(ab l).1.trans_lt (ab l).2.1, (ab l).2.2⟩
    have tl : ∀ l, (r l).tail.length ≤ m ∧ CopulasRows.Legal (r l).tail := fun l =>
      ⟨by have := (hr l).1; rw [List.length_tail]; omega, fun p hp => (hr l).2 p (List.mem_of_mem_tail hp)⟩
    have go : ∀ w : L → ℝ, (∀ l, w l ∈ Ioc (0 : ℝ) 1) →
        Built J fun l t => rng (G t).D (G t).tau k (r l).tail (T l t + (G t).tau (w l)) := fun w hw =>
      ih _ tl _ (hT.add (hB.tau w hw)) (Signed.add hs (tau_signed hB w hw)) (hk.imp id fun h l t ht =>
        add_pos_of_pos_of_nonneg (h l t ht) ((hB.good t ht).falls.nonneg (hw l)))
    refine ((D_built hB k hT hs hk).cases ((go b bm).sub ((Built.const fun _ => 0).cases (go a' a'm) fun l => a l = 0))
      fun l => r l = []).congr fun l t _ => ?_
    cases e : r l with
    | nil => simp [rng]
    | cons p q =>
      have e1 : a l = p.1 := by simp [ha, e]
      have e2 : b l = p.2 := by simp [hb, e]
      simp only [ha', e1, e2, List.tail_cons, rng]
      by_cases z : p.1 = 0 <;> simp [z]

/-- The likelihood of a row. -/
lemma like_built (d : ℕ) (r : L → Says) (hr : ∀ l, (r l).Legal ∧ (r l).seen.length ≤ d ∧ (r l).ranges.length ≤ d) :
    Built J fun l t => (G t).like (r l) := by
  classical
  have T : Built J fun l t => ((r l).seen.map (G t).tau).sum :=
    Built.list_sum (P := fun u => u ∈ Ioo (0 : ℝ) 1) (a₀ := 1 / 2) (φ := fun t => (G t).tau) (by norm_num)
      (fun u hu => hB.tau u fun l => ⟨(hu l).1, (hu l).2.le⟩) d (fun l => (r l).seen) fun l => ⟨(hr l).2.1, (hr l).1.1⟩
  have P : Built J fun l t => ((r l).seen.map (G t).g).prod :=
    Built.list_prod (P := fun u => u ∈ Ioo (0 : ℝ) 1) (a₀ := 1 / 2) (φ := fun t => (G t).g) (by norm_num)
      (fun u hu => hB.g u hu) d (fun l => (r l).seen) fun l => ⟨(hr l).2.1, (hr l).1.1⟩
  have Tp : ∀ l, (r l).seen ≠ [] → ∀ t ∈ J, 0 < ((r l).seen.map (G t).tau).sum := fun l h t ht =>
    (hB.good t ht).sum_tau_pos (hr l).1.1 h
  have Ts : Signed J fun l t => ((r l).seen.map (G t).tau).sum := fun l => by
    by_cases h : (r l).seen = []
    · exact Or.inl fun t _ => by simp [h]
    · exact Or.inr (Tp l h)
  -- one number of series seen at a time
  have one : ∀ k : ℕ, Built J fun l t => if (r l).seen.length = k then
      ((r l).seen.map (G t).g).prod * rng (G t).D (G t).tau k (r l).ranges ((r l).seen.map (G t).tau).sum else 0 := by
    intro k
    rcases k with _ | k
    · exact (P.mul (rng_built hB 0 d (fun l => (r l).ranges) (fun l => ⟨(hr l).2.2, (hr l).1.2⟩) _ T Ts (Or.inl rfl))).cases
        (Built.const fun _ => 0) fun l => (r l).seen.length = 0
    · have pos : ∀ l, ∀ t ∈ J, 0 < if (r l).seen.length = k + 1 then ((r l).seen.map (G t).tau).sum else 1 := fun l t ht => by
        split_ifs with h
        · exact Tp l (fun e => by rw [e] at h; simp at h) t ht
        · exact one_pos
      refine ((P.mul (rng_built hB (k + 1) d (fun l => (r l).ranges) (fun l => ⟨(hr l).2.2, (hr l).1.2⟩) _
        (T.cases (Built.const fun _ => 1) fun l => (r l).seen.length = k + 1) (fun l => Or.inr (pos l)) (Or.inr pos))).cases
        (Built.const fun _ => 0) fun l => (r l).seen.length = k + 1).congr fun l t _ => ?_
      by_cases h : (r l).seen.length = k + 1 <;> simp [h]
  refine (Built.sum (Finset.range (d + 1)) fun k _ => one k).congr fun l t _ => ?_
  rw [Finset.sum_ite_eq, ite_eq_left (Finset.mem_range.mpr (Nat.lt_succ_of_le (hr l).2.1))]
  rfl

end

/-- Data with at most `K` rows, each of at most `d` series with something said, windows included. -/
def Sized (K d : ℕ) (rows : List WRow) : Prop :=
  rows.length ≤ K ∧ ∀ r ∈ rows, r.Legal ∧ r.row.told.seen.length ≤ d ∧ r.row.told.ranges.length ≤ d ∧ r.windows.length ≤ d

/-- On the open interval. -/
theorem open_count {J : Set ℝ} (hJ : J.OrdConnected) (oJ : IsOpen J) {G : ℝ → Gen} (hB : Buildable J G) (K d : ℕ) :
    ∃ N : ℕ, ∀ rows, Sized K d rows → (∀ s ∈ J, ∀ t ∈ J, wLik rows (G s) = wLik rows (G t)) ∨
      ∀ S : Finset ℝ, (∀ t ∈ S, t ∈ J ∧ IsLocalMax (fun t => wLik rows (G t)) t) → S.card ≤ N := by
  let P : WRow → Prop := fun r => r.Legal ∧ r.row.told.seen.length ≤ d ∧ r.row.told.ranges.length ≤ d ∧ r.windows.length ≤ d
  have h0 : P ⟨⟨⟨[], []⟩, 1⟩, []⟩ := by
    refine ⟨⟨⟨⟨fun _ h => by simp at h, fun _ h => by simp at h⟩, one_pos⟩, fun _ h => by simp at h⟩, ?_, ?_, ?_⟩ <;> simp
  have all : Built (L := {rows // Sized K d rows}) J fun l t => wLik l.1 (G t) := by
    refine Built.list_sum (P := P) h0 (φ := fun t r => r.row.n * Real.log ((G t).like r.row.told / (G t).like ⟨[], r.windows⟩))
      (fun r hr => ?_) K (fun l : {rows // Sized K d rows} => l.1) fun l => l.2
    have a := like_built hB d (fun l => (r l).row.told) fun l => ⟨(hr l).1.1.1, (hr l).2.1, (hr l).2.2.1⟩
    have b := like_built hB d (fun l => (⟨[], (r l).windows⟩ : Says)) fun l =>
      ⟨window_legal (hr l).1, by simp, (hr l).2.2.2⟩
    have a0 : ∀ l, ∀ t ∈ J, 0 < (G t).like (r l).row.told := fun l t ht => (hB.good t ht).like_pos (hr l).1.1.1
    have b0 : ∀ l, ∀ t ∈ J, 0 < (G t).like ⟨[], (r l).windows⟩ := fun l t ht => (hB.good t ht).like_pos (window_legal (hr l).1)
    exact (Built.const fun l => (r l).row.n).mul ((a.div b fun l t ht => (b0 l t ht).ne').log hJ oJ fun l t ht =>
      (div_pos (a0 l t ht) (b0 l t ht)).ne')
  obtain ⟨N, hN⟩ := all.peaks hJ oJ
  exact ⟨N, fun rows hr => hN ⟨rows, hr⟩⟩

/-- **Theorem 3** of copulas.rst for a family over `θ ≥ t0`: the ceiling depends on the number of rows and of
series alone, unless the log-likelihood is the same at every parameter. -/
theorem family_count {G : ℝ → Gen} {γ : ℝ → ℝ} {t0 : ℝ} (hG : Family G γ t0) (hB : Buildable (Ioi t0) G) (K d : ℕ) :
    ∃ N : ℕ, ∀ rows, Sized K d rows → FewPeaks (Ici t0) (fun t => wLik rows (G t)) N := by
  obtain ⟨N, hN⟩ := open_count ordConnected_Ioi isOpen_Ioi hB K d
  refine ⟨N + 1, fun rows hr => ?_⟩
  have leg : ∀ r ∈ rows, r.Legal := fun r h => (hr.2 r h).1
  have cont : ContinuousOn (fun t => wLik rows (G t)) (Ici t0) := by
    let mass : List CopulasRows.Row := rows.map fun r => ⟨⟨[], r.windows⟩, r.row.n⟩
    have hm : ∀ r ∈ mass, r.Legal := by
      intro r h
      obtain ⟨q, hq, rfl⟩ := List.mem_map.mp h
      exact ⟨window_legal (leg q hq), (leg q hq).1.2⟩
    refine ((hG.cont (inner_legal leg)).sub (hG.cont hm)).congr fun t ht => ?_
    simp only [Pi.sub_apply]
    rw [wLik_eq leg (hG.good t ht), massLik, CopulasRows.logLik, CopulasRows.logLik, List.map_map, List.map_map]
    rfl
  have := few_peaks_ends (T := Ici t0) isOpen_Ioi Ioi_subset_Ici_self (by rw [closure_Ioi]) cont (E := {t0})
    (fun t ht => by
      rcases (mem_Ici.mp ht).eq_or_lt with h | h
      · exact Or.inr (by simp [h])
      · exact Or.inl h) (hN rows hr)
  simpa using this

end Surpyval.CopulasCount
