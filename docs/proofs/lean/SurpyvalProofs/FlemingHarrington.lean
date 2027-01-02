import SurpyvalProofs.NelsonAalen
import SurpyvalProofs.HazardAverages

/-!
# What Fleming and Harrington's estimate keeps of the other two

Theorems 39 to 41 of `docs/proofs/nonparametric.rst`. The step for `d` failures among `r` at risk is `fhStep r d = 1 / r + 1 / (r - 1) + ... + 1 / (r - d + 1)`, and the curve
is `flemingHarrington`.

* `fh_step_only`: what singles the step out; `fh_recorded_more_coarsely`: failures recorded at one age leave the curve as it was from there on.
* `fh_above_zero`, `fh_above_zero_plain`, `fh_above_failures`: how far above 0 it stays.
* `reliability_limits`: with more and more units Kaplan and Meier's and Fleming and Harrington's come to the truth, ties or not; Nelson and Aalen's does not (`nelson_aalen_limit_larger`).
-/

open MeasureTheory Set Filter Topology

namespace Surpyval.NP

/-! ## Theorem 39 -/

/-- **Theorem 39.** The step that is `1 / r` for one failure, and the same in all if one of the tied failures is put just before the others, is Fleming and Harrington's, and no other. -/
theorem fh_step_only (f : ℕ → ℕ → ℝ) :
    ((∀ r, 1 ≤ r → f r 1 = 1 / r) ∧ ∀ r d, 2 ≤ d → d ≤ r → f r d = f r 1 + f (r - 1) (d - 1)) ↔ ∀ r d, 1 ≤ d → d ≤ r → f r d = fhStep r d := by
  have one : ∀ r : ℕ, fhStep r 1 = 1 / r := fun r => by simp [fhStep]
  have two : ∀ r d : ℕ, 1 ≤ r → fhStep r (d + 1) = fhStep r 1 + fhStep (r - 1) d := fun r d hr => by
    rw [one, fhStep, Finset.sum_range_succ', add_comm, fhStep]
    congr 1
    · simp
    · refine Finset.sum_congr rfl fun j _ => ?_
      rw [Nat.cast_sub hr]; push_cast; congr 1; ring
  constructor
  · rintro ⟨h1, h2⟩ r d
    induction d generalizing r with
    | zero => intro h; omega
    | succ d ih =>
      intro _ hdr
      rcases Nat.eq_zero_or_pos d with rfl | hd
      · rw [h1 r hdr, one]
      · rw [h2 r (d + 1) (by omega) hdr, Nat.add_sub_cancel, ih (r - 1) hd (by omega), two r d (by omega), h1 r (by omega), one]
  · intro h
    refine ⟨fun r hr => by rw [h r 1 le_rfl hr, one], fun r d hd hdr => ?_⟩
    obtain ⟨e, rfl⟩ : ∃ e, d = e + 1 := ⟨d - 1, by omega⟩
    rw [Nat.add_sub_cancel, h r _ (by omega) hdr, h r 1 le_rfl (by omega), h (r - 1) e (by omega) (by omega), two r e (by omega)]

variable {ι : Type*} [Fintype ι] {D D' : ι → Watched}

/-- `D'` is `D` with all the failures from the age `x` to the age `y` recorded at `y`; no unit enters, and no running unit is last seen, from `x` until just before `y`. -/
structure Coarser (D D' : ι → Watched) (x y : ℝ) : Prop where
  le : x ≤ y
  same_n : ∀ i, (D' i).n = (D i).n
  same_entry : ∀ i, (D' i).entry = (D i).entry
  same_failed : ∀ i, (D' i).failed = (D i).failed
  at_y : ∀ i, (D i).failed = true → x ≤ (D i).age → (D i).age ≤ y → (D' i).age = y
  others : ∀ i, ¬ ((D i).failed = true ∧ x ≤ (D i).age ∧ (D i).age ≤ y) → (D' i).age = (D i).age
  entries : ∀ i, (D i).entry < (y : WithBot ℝ) → (D i).entry < (x : WithBot ℝ)
  running : ∀ i, (D i).failed = false → x ≤ (D i).age → y ≤ (D i).age

/-- Steps for failures one group after another, each with those before it gone from the number at risk, add to one step. -/
lemma steps_add (F : Finset ℝ) (d : ℝ → ℕ) (r : ℝ → ℝ) (r1 : ℝ) (h : ∀ s ∈ F, r s = r1 - ∑ u ∈ F with u < s, (d u : ℝ)) :
    ∑ s ∈ F, ∑ l ∈ Finset.range (d s), 1 / (r s - l) = ∑ l ∈ Finset.range (∑ s ∈ F, d s), 1 / (r1 - l) := by
  classical
  induction F using Finset.induction_on_max with
  | empty => simp
  | insert a F ha ih =>
    have hn : a ∉ F := fun h => lt_irrefl a (ha a h)
    have e1 : ∀ s ∈ F, (insert a F).filter (· < s) = F.filter (· < s) := fun s hs => by
      rw [Finset.filter_insert, ite_eq_right (not_lt.2 (ha s hs).le)]
    have e2 : (insert a F).filter (· < a) = F := by
      rw [Finset.filter_insert, ite_eq_right (lt_irrefl a)]; exact Finset.filter_true_of_mem ha
    have ha' := h a (Finset.mem_insert_self a F)
    rw [e2] at ha'
    rw [Finset.sum_insert hn, Finset.sum_insert hn, ih fun s hs => by rw [h s (Finset.mem_insert_of_mem hs), e1 s hs], add_comm (d a), Finset.sum_range_add, add_comm]
    congr 1
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [ha']; push_cast; congr 1; ring

lemma mem_failTimes' {t : ℝ} : t ∈ failTimes D ↔ ∃ i, (D i).failed = true ∧ (D i).age = t := by
  simp [failTimes]

/-- **Ages recorded more coarsely** (after Theorem 39): from `y` on Fleming and Harrington's curve is what it was. -/
theorem fh_recorded_more_coarsely (hD : ∀ i, (D i).Legal) {x y : ℝ} (h : Coarser D D' x y) {d d' : ℝ → ℕ} (hd : ∀ t ∈ failTimes D, deaths D t = d t)
    (hd' : ∀ t ∈ failTimes D', deaths D' t = d' t) {t : ℝ} (ht : y ≤ t) : flemingHarrington D' d' t = flemingHarrington D d t := by
  classical
  have exy := h.le
  -- outside the stretch nothing changes
  have out_risk : ∀ s, (s < x ∨ y < s) → atRisk D' s = atRisk D s := fun s hs => by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [h.same_n, h.same_entry]
    by_cases hc : (D i).failed = true ∧ x ≤ (D i).age ∧ (D i).age ≤ y
    · rw [h.at_y i hc.1 hc.2.1 hc.2.2]
      have : s ≤ y ↔ s ≤ (D i).age := by
        rcases hs with hs | hs
        · exact ⟨fun _ => hs.le.trans hc.2.1, fun _ => hs.le.trans exy⟩
        · exact ⟨fun h' => absurd h' (not_le.2 hs), fun h' => h'.trans hc.2.2⟩
      simp only [this]
    · rw [h.others i hc]
  have out_age : ∀ s, (s < x ∨ y < s) → ∀ i, ((D' i).failed = true ∧ (D' i).age = s ↔ (D i).failed = true ∧ (D i).age = s) := fun s hs i => by
    rw [h.same_failed]
    by_cases hc : (D i).failed = true ∧ x ≤ (D i).age ∧ (D i).age ≤ y
    · rw [h.at_y i hc.1 hc.2.1 hc.2.2]
      constructor
      · rintro ⟨_, rfl⟩; rcases hs with hs | hs <;> linarith
      · rintro ⟨_, rfl⟩; rcases hs with hs | hs <;> linarith [hc.2.1, hc.2.2]
    · rw [h.others i hc]
  have out_deaths : ∀ s, (s < x ∨ y < s) → deaths D' s = deaths D s := fun s hs => Finset.sum_congr rfl fun i _ => by
    simp only [out_age s hs i, h.same_n]
  have out_mem : ∀ s, (s < x ∨ y < s) → (s ∈ failTimes D' ↔ s ∈ failTimes D) := fun s hs => by
    simp only [mem_failTimes', out_age s hs]
  -- in the stretch the failures of `D` are at the ages `F`, and those of `D'` at `y`
  let F := (failTimes D).filter fun s => x ≤ s ∧ s ≤ y
  let O := (failTimes D).filter fun s => s ≤ t ∧ ¬ (x ≤ s ∧ s ≤ y)
  have sumF : ∀ q : ℝ → Prop, ∑ u ∈ F with q u, deaths D u = ∑ i, if (D i).failed = true ∧ (x ≤ (D i).age ∧ (D i).age ≤ y) ∧ q (D i).age then (D i).n else 0 := fun q => by
    simp only [deaths]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases hc : (D i).failed = true ∧ (x ≤ (D i).age ∧ (D i).age ≤ y) ∧ q (D i).age
    · rw [ite_eq_left hc, Finset.sum_eq_single (D i).age (fun u _ hu => ite_eq_right fun h' => hu h'.2.symm) fun h' => absurd ?_ h']
      · exact ite_eq_left ⟨hc.1, rfl⟩
      · exact Finset.mem_filter.2 ⟨Finset.mem_filter.2 ⟨mem_failTimes'.2 ⟨i, hc.1, rfl⟩, hc.2.1⟩, hc.2.2⟩
    · rw [ite_eq_right hc]
      refine Finset.sum_eq_zero fun u hu => ite_eq_right ?_
      rintro ⟨h1, rfl⟩
      obtain ⟨hu, hq⟩ := Finset.mem_filter.1 hu
      exact hc ⟨h1, (Finset.mem_filter.1 hu).2, hq⟩
  have risk : ∀ s ∈ F, atRisk D s = atRisk D' y - ∑ u ∈ F with u < s, (d u : ℝ) := fun s hs => by
    obtain ⟨_, hxs, hsy⟩ := Finset.mem_filter.1 hs
    rw [Finset.sum_congr rfl fun u hu => (hd u (Finset.mem_filter.1 (Finset.mem_filter.1 hu).1).1).symm, sumF (· < s), eq_sub_iff_add_eq, atRisk, atRisk, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have he : (D i).entry < (s : WithBot ℝ) ↔ (D i).entry < (y : WithBot ℝ) :=
      ⟨fun h' => h'.trans_le (WithBot.coe_le_coe.2 hsy), fun h' => (h.entries i h').trans_le (WithBot.coe_le_coe.2 hxs)⟩
    rw [h.same_n, h.same_entry]
    by_cases hE : (D i).entry < (y : WithBot ℝ)
    · by_cases hc : (D i).failed = true ∧ x ≤ (D i).age ∧ (D i).age ≤ y
      · rw [h.at_y i hc.1 hc.2.1 hc.2.2]
        by_cases hsa : s ≤ (D i).age
        · simp [he, hE, hsa]
        · simp [he, hE, hsa, hc, not_le.1 hsa]
      · rw [h.others i hc, ite_eq_right (show ¬ ((D i).failed = true ∧ (x ≤ (D i).age ∧ (D i).age ≤ y) ∧ (D i).age < s) from fun h' => hc ⟨h'.1, h'.2.1⟩), add_zero]
        have : s ≤ (D i).age ↔ y ≤ (D i).age := by
          refine ⟨fun h' => ?_, fun h' => hsy.trans h'⟩
          by_cases hf : (D i).failed = true
          · by_contra hy; exact hc ⟨hf, hxs.trans h', (not_le.1 hy).le⟩
          · exact h.running i (by simpa using hf) (hxs.trans h')
        simp only [he, this]
    · -- it entered at `y` or later, so it did not fail before
      have : ¬ ((D i).failed = true ∧ (x ≤ (D i).age ∧ (D i).age ≤ y) ∧ (D i).age < s) := fun h' =>
        hE (((hD i).entry_lt h'.1).trans_le (WithBot.coe_le_coe.2 h'.2.1.2))
      rw [ite_eq_right this]; simp [he, hE]
  have in_y : ∀ i, ((D' i).failed = true ∧ (D' i).age = y ↔ (D i).failed = true ∧ x ≤ (D i).age ∧ (D i).age ≤ y) := fun i => by
    rw [h.same_failed]
    by_cases hc : (D i).failed = true ∧ x ≤ (D i).age ∧ (D i).age ≤ y
    · exact ⟨fun _ => hc, fun _ => ⟨hc.1, h.at_y i hc.1 hc.2.1 hc.2.2⟩⟩
    · rw [h.others i hc]
      exact ⟨fun h' => ⟨h'.1, h'.2 ▸ exy, h'.2.le⟩, fun h' => absurd h' hc⟩
  have many : deaths D' y = ∑ u ∈ F, (d u : ℝ) := by
    have := sumF fun _ => True
    rw [Finset.filter_true] at this
    rw [← Finset.sum_congr rfl fun u hu => hd u (Finset.mem_filter.1 hu).1, this, deaths]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [in_y i, h.same_n, and_true]
  have mem_y : y ∈ failTimes D' ↔ F.Nonempty := by
    rw [mem_failTimes']
    constructor
    · rintro ⟨i, hi⟩
      have := (in_y i).1 hi
      exact ⟨(D i).age, Finset.mem_filter.2 ⟨mem_failTimes'.2 ⟨i, this.1, rfl⟩, this.2⟩⟩
    · rintro ⟨u, hu⟩
      obtain ⟨hu, hxy⟩ := Finset.mem_filter.1 hu
      obtain ⟨i, hi, rfl⟩ := mem_failTimes'.1 hu
      exact ⟨i, (in_y i).2 ⟨hi, hxy⟩⟩
  have inside : ∀ s ∈ failTimes D', x ≤ s → s ≤ y → s = y := fun s hs h1 h2 => by
    obtain ⟨i, hi, rfl⟩ := mem_failTimes'.1 hs
    by_cases hc : (D i).failed = true ∧ x ≤ (D i).age ∧ (D i).age ≤ y
    · exact h.at_y i hc.1 hc.2.1 hc.2.2
    · rw [h.others i hc] at h1 h2
      exact absurd ⟨h.same_failed i ▸ hi, h1, h2⟩ hc
  have hO : ∀ s, ¬ (x ≤ s ∧ s ≤ y) → s < x ∨ y < s := fun s hs => by
    by_contra hc; rw [not_or, not_lt, not_lt] at hc; exact hs hc
  have sO : ∑ s ∈ O, ∑ l ∈ Finset.range (d' s), 1 / (atRisk D' s - l) = ∑ s ∈ O, ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l) := by
    refine Finset.sum_congr rfl fun s hs => ?_
    obtain ⟨hs, _, hs'⟩ := Finset.mem_filter.1 hs
    have hs' := hO s hs'
    have e : d' s = d s := by
      have := (hd' s ((out_mem s hs').2 hs)).symm.trans ((out_deaths s hs').trans (hd s hs)); exact_mod_cast this
    rw [e, out_risk s hs']
  have sD : ∑ s ∈ (failTimes D).filter (· ≤ t), ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l) =
      ∑ s ∈ F, ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l) + ∑ s ∈ O, ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l) := by
    rw [← Finset.sum_union (Finset.disjoint_left.2 fun s h1 h2 => (Finset.mem_filter.1 h2).2.2 (Finset.mem_filter.1 h1).2)]
    refine Finset.sum_congr ?_ fun _ _ => rfl
    ext s
    simp only [F, O, Finset.mem_filter, Finset.mem_union]
    constructor
    · rintro ⟨h1, h2⟩; by_cases h3 : x ≤ s ∧ s ≤ y
      exacts [.inl ⟨h1, h3⟩, .inr ⟨h1, h2, h3⟩]
    · rintro (⟨h1, h2⟩ | ⟨h1, h2, _⟩)
      exacts [⟨h1, h2.2.trans ht⟩, ⟨h1, h2⟩]
  have hy : y ∉ O := fun h' => (Finset.mem_filter.1 h').2.2 ⟨exy, le_rfl⟩
  have fO : ∀ s, s ≠ y → (s ∈ (failTimes D').filter (· ≤ t) ↔ s ∈ O) := fun s hsy => by
    simp only [O, Finset.mem_filter]
    constructor
    · rintro ⟨h1, h2⟩
      have h3 : ¬ (x ≤ s ∧ s ≤ y) := fun h3 => hsy (inside s h1 h3.1 h3.2)
      exact ⟨(out_mem s (hO s h3)).1 h1, h2, h3⟩
    · rintro ⟨h1, h2, h3⟩; exact ⟨(out_mem s (hO s h3)).2 h1, h2⟩
  have sD' : ∑ s ∈ (failTimes D').filter (· ≤ t), ∑ l ∈ Finset.range (d' s), 1 / (atRisk D' s - l) =
      ∑ s ∈ F, ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l) + ∑ s ∈ O, ∑ l ∈ Finset.range (d' s), 1 / (atRisk D' s - l) := by
    rcases F.eq_empty_or_nonempty with hF | hF
    · rw [hF, Finset.sum_empty, zero_add]
      refine Finset.sum_congr ?_ fun _ _ => rfl
      ext s
      by_cases hs : s = y
      · subst hs
        refine iff_of_false (fun h' => ?_) hy
        exact Finset.not_nonempty_empty (hF ▸ mem_y.1 (Finset.mem_filter.1 h').1)
      · exact fO s hs
    · have e : (failTimes D').filter (· ≤ t) = insert y O := by
        ext s
        by_cases hs : s = y
        · subst hs; exact iff_of_true (Finset.mem_filter.2 ⟨mem_y.2 hF, ht⟩) (Finset.mem_insert_self _ _)
        · rw [fO s hs, Finset.mem_insert]; exact (or_iff_right hs).symm
      have ed : d' y = ∑ s ∈ F, d s := by have := (hd' y (mem_y.2 hF)).symm.trans many; exact_mod_cast this
      rw [e, Finset.sum_insert hy, steps_add F d (atRisk D) (atRisk D' y) risk, ed]
  rw [flemingHarrington, flemingHarrington, sD, sD', sO]

/-! ## Theorem 40 -/

/-- The number of different ages of entry. -/
noncomputable def entryAges (D : ι → Watched) : ℕ := (Finset.univ.image fun i => (D i).entry).card

/-- `1 + 1 / 2 + ... + 1 / n`. -/
noncomputable def harmonicSum (n : ℕ) : ℝ := ∑ k ∈ Finset.range n, 1 / ((k : ℝ) + 1)

/-- **Theorem 40.** With `n` units that enter at `m` different ages Fleming and Harrington's curve is nowhere below `exp (-m (1 + 1 / 2 + ... + 1 / n))`. -/
theorem fh_above_zero (hD : ∀ i, (D i).Legal) (h1 : ∀ i, (D i).n = 1) {d : ℝ → ℕ} (hd : ∀ t ∈ failTimes D, deaths D t = d t) (t : ℝ) :
    Real.exp (-(entryAges D * harmonicSum (Fintype.card ι))) ≤ flemingHarrington D d t := by
  classical
  let R : ℝ → Finset ι := fun s => Finset.univ.filter fun i => (D i).entry < (s : WithBot ℝ) ∧ s ≤ (D i).age
  let G : ℝ → Finset (WithBot ℝ) := fun s => (Finset.univ.image fun i => (D i).entry).filter (· < (s : WithBot ℝ))
  let Z : ℝ → Finset ι := fun s => Finset.univ.filter fun i => (D i).failed = true ∧ (D i).age = s
  have hR : ∀ s, atRisk D s = (R s).card := fun s => by simp only [atRisk, h1, R]; rw [Finset.sum_boole]
  have hZ : ∀ s ∈ failTimes D, d s = (Z s).card := fun s hs => by
    have := hd s hs
    simp only [deaths, h1] at this
    rw [Finset.sum_boole] at this; exact_mod_cast this.symm
  refine Real.exp_le_exp.2 (neg_le_neg ?_)
  let T := (failTimes D).filter (· ≤ t)
  have hT : ∀ s ∈ T, s ∈ failTimes D := fun s hs => (Finset.mem_filter.1 hs).1
  have sub : ∀ s, Z s ⊆ R s := fun s i hi => by
    obtain ⟨_, hf, rfl⟩ := Finset.mem_filter.1 hi
    exact Finset.mem_filter.2 ⟨Finset.mem_univ i, (hD i).entry_lt hf, le_rfl⟩
  have dle : ∀ s ∈ T, d s ≤ (R s).card := fun s hs => hZ s (hT s hs) ▸ Finset.card_le_card (sub s)
  have Gpos : ∀ s ∈ T, 0 < (G s).card := fun s hs => by
    obtain ⟨i, hf, rfl⟩ := mem_failTimes'.1 (hT s hs)
    exact Finset.card_pos.2 ⟨(D i).entry, Finset.mem_filter.2 ⟨Finset.mem_image_of_mem _ (Finset.mem_univ i), (hD i).entry_lt hf⟩⟩
  -- between two failure ages with no entry between them the number at risk falls by the failures at the first, or more
  have fall : ∀ s ∈ T, ∀ u ∈ T, s < u → (G s).card = (G u).card → (R u).card + d s ≤ (R s).card := fun s hs u _ hsu hG => by
    have hsub : G s ⊆ G u := fun e he => by
      obtain ⟨h2, h3⟩ := Finset.mem_filter.1 he
      exact Finset.mem_filter.2 ⟨h2, h3.trans (WithBot.coe_lt_coe.2 hsu)⟩
    have hGe : G s = G u := Finset.eq_of_subset_of_card_le hsub hG.ge
    rw [hZ s (hT s hs), ← Finset.card_union_of_disjoint (Finset.disjoint_left.2 fun i hi hi' => ?_)]
    · refine Finset.card_le_card (Finset.union_subset (fun i hi => ?_) (sub s))
      obtain ⟨_, h2, h3⟩ := Finset.mem_filter.1 hi
      have : (D i).entry ∈ G s := hGe ▸ Finset.mem_filter.2 ⟨Finset.mem_image_of_mem _ (Finset.mem_univ i), h2⟩
      exact Finset.mem_filter.2 ⟨Finset.mem_univ i, (Finset.mem_filter.1 this).2, hsu.le.trans h3⟩
    · have a := (Finset.mem_filter.1 hi).2.2
      have b := (Finset.mem_filter.1 hi').2.2
      linarith
  let φ : (Σ _ : ℝ, ℕ) → ℕ × ℕ := fun z => ((G z.1).card - 1, (R z.1).card - z.2 - 1)
  have inj : Set.InjOn φ (T.sigma fun s => Finset.range (d s) : Finset (Σ _ : ℝ, ℕ)) := by
    have lt : ∀ s ∈ T, ∀ u ∈ T, ∀ l < d s, ∀ k < d u, s < u → φ ⟨s, l⟩ ≠ φ ⟨u, k⟩ := fun s hs u hu l hl k hk hsu e => by
      have e1 := congrArg Prod.fst e; have e2 := congrArg Prod.snd e
      simp only [φ] at e1 e2
      have := fall s hs u hu hsu (by have := Gpos s hs; have := Gpos u hu; omega)
      have := dle u hu
      omega
    rintro ⟨s, l⟩ h2 ⟨u, k⟩ h3 e
    obtain ⟨hs, hl⟩ := Finset.mem_sigma.1 h2; obtain ⟨hu, hk⟩ := Finset.mem_sigma.1 h3
    have hl := Finset.mem_range.1 hl; have hk := Finset.mem_range.1 hk
    rcases lt_trichotomy s u with h4 | rfl | h4
    · exact absurd e (lt s hs u hu l hl k hk h4)
    · have e2 := congrArg Prod.snd e
      simp only [φ] at e2
      have := dle s hs
      dsimp only at hl hk
      obtain rfl : l = k := by omega
      rfl
    · exact absurd e.symm (lt u hu s hs k hk l hl h4)
  calc ∑ s ∈ T, ∑ l ∈ Finset.range (d s), 1 / (atRisk D s - l)
      = ∑ z ∈ T.sigma fun s => Finset.range (d s), 1 / (((φ z).2 : ℝ) + 1) := by
        rw [Finset.sum_sigma]
        refine Finset.sum_congr rfl fun s hs => Finset.sum_congr rfl fun l hl => ?_
        have h2 := Finset.mem_range.1 hl
        have h3 := dle s hs
        have : (((R s).card - l - 1 : ℕ) : ℝ) = (R s).card - l - 1 := by
          rw [Nat.sub_sub, Nat.cast_sub (by omega)]; push_cast; ring
        simp only [φ]
        rw [hR, this, sub_add_cancel]
    _ = ∑ q ∈ (T.sigma fun s => Finset.range (d s)).image φ, 1 / ((q.2 : ℝ) + 1) := (Finset.sum_image (f := fun q : ℕ × ℕ => 1 / ((q.2 : ℝ) + 1)) inj).symm
    _ ≤ ∑ q ∈ Finset.range (entryAges D) ×ˢ Finset.range (Fintype.card ι), 1 / ((q.2 : ℝ) + 1) := by
        refine Finset.sum_le_sum_of_subset_of_nonneg (fun q hq => ?_) fun q _ _ => by positivity
        obtain ⟨⟨s, l⟩, hz, rfl⟩ := Finset.mem_image.1 hq
        obtain ⟨hs, hl⟩ := Finset.mem_sigma.1 hz
        have h2 := Finset.mem_range.1 hl
        have h3 := dle s hs
        have h4 := Gpos s hs
        have h5 : (G s).card ≤ entryAges D := Finset.card_le_card (Finset.filter_subset _ _)
        have h6 : (R s).card ≤ Fintype.card ι := Finset.card_le_univ _
        dsimp only at h2
        refine Finset.mem_product.2 ⟨Finset.mem_range.2 ?_, Finset.mem_range.2 ?_⟩ <;> simp only [φ] <;> omega
    _ = entryAges D * harmonicSum (Fintype.card ι) := by
        rw [Finset.sum_product]
        exact (Finset.sum_const (harmonicSum (Fintype.card ι))).trans (by rw [Finset.card_range, nsmul_eq_mul])

lemma harmonicSum_le {n : ℕ} : harmonicSum n ≤ 1 + Real.log n := by
  have := harmonic_le_one_add_log n
  refine le_trans (le_of_eq ?_) this
  rw [harmonicSum, harmonic]; push_cast
  exact Finset.sum_congr rfl fun k _ => by rw [one_div]

/-- And so nowhere below `1 / (e n) ^ m`. -/
theorem fh_above_zero_plain [Nonempty ι] (hD : ∀ i, (D i).Legal) (h1 : ∀ i, (D i).n = 1) {d : ℝ → ℕ} (hd : ∀ t ∈ failTimes D, deaths D t = d t) (t : ℝ) :
    1 / (Real.exp 1 * Fintype.card ι) ^ entryAges D ≤ flemingHarrington D d t := by
  refine le_trans ?_ (fh_above_zero hD h1 hd t)
  have hn : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos
  have e : 1 / (Real.exp 1 * Fintype.card ι) ^ entryAges D = Real.exp (-(entryAges D * (1 + Real.log (Fintype.card ι)))) := by
    rw [Real.exp_neg, Real.exp_natCast_mul, Real.exp_add, Real.exp_log hn, one_div]
  rw [e]
  exact Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left harmonicSum_le (Nat.cast_nonneg _)))

/-- **Theorem 40**, the other bound: each failure takes away a factor of at most `e`. -/
theorem fh_above_failures (hD : ∀ i, (D i).Legal) {d : ℝ → ℕ} (hd : ∀ t ∈ failTimes D, deaths D t = d t) (t : ℝ) :
    Real.exp (-seenBy D t) ≤ flemingHarrington D d t := by
  refine Real.exp_le_exp.2 (neg_le_neg ?_)
  rw [seenBy_eq]
  refine Finset.sum_le_sum fun s hs => ?_
  have hs := (Finset.mem_filter.1 hs).1
  have h2 := deaths_le_atRisk hD s
  rw [hd s hs] at h2 ⊢
  refine (Finset.sum_le_card_nsmul _ _ 1 fun l hl => ?_).trans (by simp)
  have : (l : ℝ) + 1 ≤ d s := by exact_mod_cast Finset.mem_range.1 hl
  exact div_le_one_of_le₀ (by linarith) (by linarith)

/-! ## Theorem 41 -/

section Limits

/-- Fleming and Harrington's step is between two logs. -/
lemma fhStep_between {r d : ℕ} (h : d < r) : Real.log ((r : ℝ) + 1) - Real.log ((r : ℝ) + 1 - d) ≤ fhStep r d ∧ fhStep r d ≤ Real.log r - Real.log ((r : ℝ) - d) := by
  have hr : (d : ℝ) + 1 ≤ r := by exact_mod_cast h
  constructor
  · have e := Finset.sum_range_sub' (fun l : ℕ => Real.log ((r : ℝ) + 1 - l)) d
    simp only [Nat.cast_zero, sub_zero] at e
    rw [← e]
    refine Finset.sum_le_sum fun l hl => ?_
    have hl : (l : ℝ) + 1 ≤ d := by exact_mod_cast Finset.mem_range.1 hl
    have p : 0 < (r : ℝ) - l := by linarith
    rw [← Real.log_div (by linarith) (by push_cast; linarith), show (r : ℝ) + 1 - ((l + 1 : ℕ) : ℝ) = r - l by push_cast; ring]
    refine (Real.log_le_sub_one_of_pos (div_pos (by linarith) p)).trans (le_of_eq ?_)
    field_simp; ring
  · have e := Finset.sum_range_sub' (fun l : ℕ => Real.log ((r : ℝ) - l)) d
    simp only [Nat.cast_zero, sub_zero] at e
    rw [← e]
    refine Finset.sum_le_sum fun l hl => ?_
    have hl : (l : ℝ) + 1 ≤ d := by exact_mod_cast Finset.mem_range.1 hl
    have p : 0 < (r : ℝ) - l := by linarith
    have p' : 0 < (r : ℝ) - (l + 1) := by linarith
    have := Real.log_le_sub_one_of_pos (div_pos p' p)
    rw [Real.log_div p'.ne' p.ne'] at this
    push_cast
    have e : ((r : ℝ) - (l + 1)) / (r - l) - 1 = -(1 / (r - l)) := by field_simp; ring
    linarith

/-- Pairs of a number at risk and a number of failures: the first grows, and the share of the second goes to `p`. -/
noncomputable def manyAtRisk (p : ℝ) : Filter (ℕ × ℕ) := atTop.comap Prod.fst ⊓ (𝓝 p).comap fun z => (z.2 : ℝ) / z.1

lemma share_tendsto (p : ℝ) : Tendsto (fun z : ℕ × ℕ => (z.2 : ℝ) / z.1) (manyAtRisk p) (𝓝 p) := tendsto_comap.mono_left inf_le_right

lemma risk_tendsto (p : ℝ) : Tendsto (fun z : ℕ × ℕ => (z.1 : ℝ)) (manyAtRisk p) atTop :=
  tendsto_natCast_atTop_atTop.comp (tendsto_comap.mono_left inf_le_left)

lemma fhStep_tendsto {p : ℝ} (hp : p < 1) : Tendsto (fun z : ℕ × ℕ => fhStep z.1 z.2) (manyAtRisk p) (𝓝 (-Real.log (1 - p))) := by
  have a := share_tendsto p
  have b := risk_tendsto p
  have ev : ∀ᶠ z : ℕ × ℕ in manyAtRisk p, 0 < (z.1 : ℝ) ∧ z.2 < z.1 := by
    filter_upwards [a.eventually (gt_mem_nhds hp), b.eventually_gt_atTop 0] with z h1 h2
    rw [div_lt_one h2] at h1
    exact ⟨h2, by exact_mod_cast h1⟩
  have hu : Tendsto (fun z : ℕ × ℕ => -Real.log (1 - (z.2 : ℝ) / z.1)) (manyAtRisk p) (𝓝 (-Real.log (1 - p))) :=
    ((tendsto_const_nhds.sub a).log (sub_pos.2 hp).ne').neg
  have hl : Tendsto (fun z : ℕ × ℕ => -Real.log (1 - (z.2 : ℝ) / z.1 * (1 - ((z.1 : ℝ) + 1)⁻¹))) (manyAtRisk p) (𝓝 (-Real.log (1 - p))) := by
    have c : Tendsto (fun z : ℕ × ℕ => ((z.1 : ℝ) + 1)⁻¹) (manyAtRisk p) (𝓝 0) := (tendsto_atTop_add_const_right _ 1 b).inv_tendsto_atTop
    have := a.mul ((tendsto_const_nhds (x := (1 : ℝ))).sub c)
    rw [sub_zero, mul_one] at this
    exact ((tendsto_const_nhds.sub this).log (sub_pos.2 hp).ne').neg
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' hl hu ?_ ?_
  · filter_upwards [ev] with z ⟨h1, h2⟩
    have h2' : (z.2 : ℝ) + 1 ≤ z.1 := by exact_mod_cast h2
    refine le_trans (le_of_eq ?_) (fhStep_between h2).1
    have e : 1 - (z.2 : ℝ) / z.1 * (1 - ((z.1 : ℝ) + 1)⁻¹) = ((z.1 : ℝ) + 1 - z.2) / (z.1 + 1) := by field_simp; ring
    rw [e, Real.log_div (by linarith) (by linarith)]; ring
  · filter_upwards [ev] with z ⟨h1, h2⟩
    have h2' : (z.2 : ℝ) + 1 ≤ z.1 := by exact_mod_cast h2
    refine (fhStep_between h2).2.trans (le_of_eq ?_)
    have e : 1 - (z.2 : ℝ) / z.1 = ((z.1 : ℝ) - z.2) / z.1 := by field_simp
    rw [e, Real.log_div (by linarith) h1.ne']; ring

/-- The variance of a binomial number. -/
lemma binom_var (k : ℕ) (p : ℝ) : ∑ l ∈ Finset.range (k + 1), binom k p l * ((l : ℝ) - k * p) ^ 2 = k * p * (1 - p) := by
  have sq : ∀ k : ℕ, ∑ l ∈ Finset.range (k + 1), binom k p l * (l : ℝ) ^ 2 = k * p * (1 - p) + (k * p) ^ 2 := fun k => by
    induction k with
    | zero => simp [binom]
    | succ k ih =>
      rw [binom_succ k p fun l => (l : ℝ) ^ 2]
      have e : ∀ l ∈ Finset.range (k + 1), binom k p l * (p * ((l + 1 : ℕ) : ℝ) ^ 2 + (1 - p) * (l : ℝ) ^ 2) =
          binom k p l * (l : ℝ) ^ 2 + 2 * p * (binom k p l * l) + p * binom k p l := fun l _ => by push_cast; ring
      rw [Finset.sum_congr rfl e, Finset.sum_add_distrib, Finset.sum_add_distrib, ih, ← Finset.mul_sum, ← Finset.mul_sum, binom_mean, binom_sum]; push_cast; ring
  have e : ∀ l ∈ Finset.range (k + 1), binom k p l * ((l : ℝ) - k * p) ^ 2 = binom k p l * (l : ℝ) ^ 2 - 2 * (k * p) * (binom k p l * l) + (k * p) ^ 2 * binom k p l :=
    fun l _ => by ring
  rw [Finset.sum_congr rfl e, Finset.sum_add_distrib, Finset.sum_sub_distrib, sq, ← Finset.mul_sum, ← Finset.mul_sum, binom_mean, binom_sum]; ring

lemma binom_nonneg {k l : ℕ} {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) : 0 ≤ binom k p l :=
  mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (pow_nonneg h0 _)) (pow_nonneg (sub_nonneg.2 h1) _)

/-- With `K` or more at risk the share that fails is rarely far from `p`. -/
lemma share_far {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {R D : Ω → ℕ} {p : ℝ} {M : ℕ} (h : BinomialGiven μ R D p M) (h0 : 0 ≤ p) (h1 : p ≤ 1)
    {K : ℕ} (hK : 0 < K) {δ : ℝ} (hδ : 0 < δ) : μ.real {ω | K ≤ R ω ∧ δ ≤ |(D ω : ℝ) / R ω - p|} ≤ 1 / (δ ^ 2 * K) := by
  classical
  let g : ℕ → ℕ → ℝ := fun k l => if K ≤ k ∧ δ ≤ |(l : ℝ) / k - p| then 1 else 0
  have hm : MeasurableSet {ω | K ≤ R ω ∧ δ ≤ |(D ω : ℝ) / R ω - p|} :=
    (h.measurable_R.prodMk h.measurable_D) (MeasurableSet.of_discrete (s := {z : ℕ × ℕ | K ≤ z.1 ∧ δ ≤ |(z.2 : ℝ) / z.1 - p|}))
  have e : μ.real {ω | K ≤ R ω ∧ δ ≤ |(D ω : ℝ) / R ω - p|} = ∫ ω, g (R ω) (D ω) ∂μ := by
    rw [← integral_indicator_one hm]
    exact integral_congr_ae (Eventually.of_forall fun ω => by simp only [g, indicator_apply, mem_ofPred_eq, Pi.one_apply])
  have pK : (0 : ℝ) < K := Nat.cast_pos.2 hK
  have one : ∀ k, ∑ l ∈ Finset.range (k + 1), binom k p l * g k l ≤ 1 / (δ ^ 2 * K) := fun k => by
    by_cases hk : K ≤ k
    · have hk' : (K : ℝ) ≤ k := Nat.cast_le.2 hk
      have k0 : (0 : ℝ) < k := pK.trans_le hk'
      have b : ∀ l ∈ Finset.range (k + 1), binom k p l * g k l ≤ 1 / (δ ^ 2 * k ^ 2) * (binom k p l * ((l : ℝ) - k * p) ^ 2) := fun l _ => by
        have q : g k l ≤ 1 / (δ ^ 2 * k ^ 2) * ((l : ℝ) - k * p) ^ 2 := by
          simp only [g]
          split_ifs with hc
          · have := pow_le_pow_left₀ hδ.le hc.2 2
            rw [sq_abs, show (l : ℝ) / k - p = (l - k * p) / k by field_simp, div_pow, le_div_iff₀ (by positivity)] at this
            rw [one_div, inv_mul_eq_div, one_le_div (by positivity)]; exact this
          · positivity
        calc _ ≤ binom k p l * (1 / (δ ^ 2 * k ^ 2) * ((l : ℝ) - k * p) ^ 2) := mul_le_mul_of_nonneg_left q (binom_nonneg h0 h1)
          _ = _ := by ring
      refine (Finset.sum_le_sum b).trans ?_
      rw [← Finset.mul_sum, binom_var, one_div, one_div, inv_mul_eq_div, div_le_iff₀ (by positivity)]
      have : p * (1 - p) ≤ 1 := by nlinarith
      calc (k : ℝ) * p * (1 - p) ≤ k := by nlinarith
        _ ≤ k * (k / K) := le_mul_of_one_le_right k0.le ((one_le_div pK).2 hk')
        _ = _ := by field_simp
    · have : ∀ l ∈ Finset.range (k + 1), binom k p l * g k l = 0 := fun l _ => by simp [g, hk]
      rw [Finset.sum_eq_zero this]; positivity
  rw [e, mean_of_binomial h g]
  have tot : ∑ k ∈ Finset.range (M + 1), μ.real {ω | R ω = k} = 1 := by
    have := mean_of_binomial h fun _ _ => 1
    simpa [binom_sum] using this.symm
  calc _ ≤ ∑ k ∈ Finset.range (M + 1), μ.real {ω | R ω = k} * (1 / (δ ^ 2 * K)) := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (one k) measureReal_nonneg
    _ = _ := by rw [← Finset.sum_mul, tot, one_mul]

variable {Ω : ℕ → Type*} [∀ N, MeasurableSpace (Ω N)] {μ : ∀ N, Measure (Ω N)}

/-- `X N` goes to `c` in probability. Each sample size `N` can have a space of its own. -/
def ToInProbability (μ : ∀ N, Measure (Ω N)) (X : ∀ N, Ω N → ℝ) (c : ℝ) : Prop := ∀ ε > 0, Tendsto (fun N => (μ N).real {ω | ε ≤ |X N ω - c|}) atTop (𝓝 0)

variable {J : Type*} [Fintype J] {R F : ∀ N, J → Ω N → ℕ} {p : J → ℝ} {M : ℕ → ℕ}

/-- What is so for all pairs with many at risk and a share near `p` is so with a chance that goes to 1. -/
lemma likely [∀ N, IsProbabilityMeasure (μ N)] (h : ∀ N j, BinomialGiven (μ N) (R N j) (F N j) (p j) (M N)) (h0 : ∀ j, 0 ≤ p j) (h1 : ∀ j, p j ≤ 1)
    (hR : ∀ j, ∀ K : ℕ, Tendsto (fun N => (μ N).real {ω | R N j ω < K}) atTop (𝓝 0)) {s : Set (J → ℕ × ℕ)} (hs : s ∈ Filter.pi fun j => manyAtRisk (p j)) :
    Tendsto (fun N => (μ N).real {ω | (fun j => (R N j ω, F N j ω)) ∉ s}) atTop (𝓝 0) := by
  classical
  -- one time
  have one : ∀ j, ∀ u ∈ manyAtRisk (p j), Tendsto (fun N => (μ N).real {ω | (R N j ω, F N j ω) ∉ u}) atTop (𝓝 0) := fun j u hu => by
    obtain ⟨u1, hu1, u2, hu2, rfl⟩ := mem_inf_iff.1 hu
    obtain ⟨v1, hv1, hv1'⟩ := mem_comap.1 hu1
    obtain ⟨v2, hv2, hv2'⟩ := mem_comap.1 hu2
    obtain ⟨K0, hK0⟩ := mem_atTop_sets.1 hv1
    obtain ⟨δ, hδ, hδ'⟩ := Metric.mem_nhds_iff.1 hv2
    have bound : ∀ K : ℕ, K0 ≤ K → 0 < K → ∀ N, (μ N).real {ω | (R N j ω, F N j ω) ∉ u1 ∩ u2} ≤ (μ N).real {ω | R N j ω < K} + 1 / (δ ^ 2 * K) := fun K hK hK' N => by
      refine le_trans (measureReal_mono ?_) ((measureReal_union_le _ _).trans (add_le_add le_rfl (share_far (h N j) (h0 j) (h1 j) hK' hδ)))
      intro ω hω
      by_cases hr : R N j ω < K
      · exact .inl hr
      · refine .inr ⟨not_lt.1 hr, ?_⟩
        by_contra hc
        exact hω ⟨hv1' (hK0 _ (hK.trans (not_lt.1 hr))), hv2' (hδ' (by rw [Metric.mem_ball, Real.dist_eq]; exact not_le.1 hc))⟩
    rw [Metric.tendsto_atTop]
    intro ε hε
    obtain ⟨K1, hK1⟩ := exists_nat_gt (2 / (δ ^ 2 * ε))
    let K := max K1 (max K0 1)
    have hK' : 0 < K := lt_of_lt_of_le one_pos ((le_max_right _ _).trans (le_max_right _ _))
    have small : 1 / (δ ^ 2 * K) < ε / 2 := by
      have a : 2 / (δ ^ 2 * ε) < K := hK1.trans_le (Nat.cast_le.2 (le_max_left _ _))
      have k0 : (0 : ℝ) < K := Nat.cast_pos.2 hK'
      rw [div_lt_iff₀ (by positivity)] at a ⊢
      nlinarith
    obtain ⟨N0, hN0⟩ := Metric.tendsto_atTop.1 (hR j K) (ε / 2) (half_pos hε)
    refine ⟨N0, fun N hN => ?_⟩
    have a := hN0 N hN
    have b := bound K ((le_max_left _ _).trans (le_max_right _ _)) hK' N
    rw [Real.dist_eq, sub_zero, abs_of_nonneg measureReal_nonneg] at a ⊢
    linarith
  obtain ⟨I, -, t, ht, hsub⟩ := Filter.mem_pi.1 hs
  have lim : Tendsto (fun N => ∑ j, (μ N).real {ω | (R N j ω, F N j ω) ∉ t j}) atTop (𝓝 0) := by
    simpa using tendsto_finsetSum Finset.univ fun j _ => one j (t j) (ht j)
  refine squeeze_zero (fun _ => measureReal_nonneg) (fun N => ?_) lim
  refine le_trans (measureReal_mono ?_) (measureReal_iUnion_fintype_le fun j => {ω | (R N j ω, F N j ω) ∉ t j})
  intro ω hω
  by_contra hc
  exact hω (hsub fun j _ => by by_contra hj; exact hc (mem_iUnion.2 ⟨j, hj⟩))

/-- So an estimate that goes to `c` as the numbers at risk grow and the shares go to the `p` does so in probability. -/
lemma to_in_probability [∀ N, IsProbabilityMeasure (μ N)] (h : ∀ N j, BinomialGiven (μ N) (R N j) (F N j) (p j) (M N)) (h0 : ∀ j, 0 ≤ p j) (h1 : ∀ j, p j ≤ 1)
    (hR : ∀ j, ∀ K : ℕ, Tendsto (fun N => (μ N).real {ω | R N j ω < K}) atTop (𝓝 0)) {f : (J → ℕ × ℕ) → ℝ} {c : ℝ} (hf : Tendsto f (Filter.pi fun j => manyAtRisk (p j)) (𝓝 c)) :
    ToInProbability μ (fun N ω => f fun j => (R N j ω, F N j ω)) c := fun ε hε => by
  have hs : {z | |f z - c| < ε} ∈ Filter.pi fun j => manyAtRisk (p j) := by
    have := hf (Metric.ball_mem_nhds c hε)
    simpa [Metric.ball, Real.dist_eq] using this
  have := likely h h0 h1 hR hs
  simpa only [mem_ofPred_eq, not_lt] using this

/-- **Theorem 41.** At finitely many times `j` units are at risk, `R N j` of them, and given how many, the number `F N j` that fails is binomial with the chance `p j < 1`. If with the sample size `N` every number at risk
goes to infinity in probability, then in probability Kaplan and Meier's reliability and Fleming and Harrington's go to `∏ (1 - p j)`, the true one, and Nelson and Aalen's to `exp (-∑ p j)`. -/
theorem reliability_limits [∀ N, IsProbabilityMeasure (μ N)] (h : ∀ N j, BinomialGiven (μ N) (R N j) (F N j) (p j) (M N)) (h0 : ∀ j, 0 ≤ p j) (h1 : ∀ j, p j < 1)
    (hR : ∀ j, ∀ K : ℕ, Tendsto (fun N => (μ N).real {ω | R N j ω < K}) atTop (𝓝 0)) :
    ToInProbability μ (fun N ω => ∏ j, (1 - (F N j ω : ℝ) / R N j ω)) (∏ j, (1 - p j)) ∧
      ToInProbability μ (fun N ω => Real.exp (-∑ j, fhStep (R N j ω) (F N j ω))) (∏ j, (1 - p j)) ∧
        ToInProbability μ (fun N ω => Real.exp (-∑ j, (F N j ω : ℝ) / R N j ω)) (Real.exp (-∑ j, p j)) := by
  have ev : ∀ j, Tendsto (fun z : J → ℕ × ℕ => z j) (Filter.pi fun j => manyAtRisk (p j)) (manyAtRisk (p j)) := fun j => tendsto_eval_pi _ j
  refine ⟨to_in_probability (f := fun z => ∏ j, (1 - ((z j).2 : ℝ) / (z j).1)) h h0 (fun j => (h1 j).le) hR ?_,
    to_in_probability (f := fun z => Real.exp (-∑ j, fhStep (z j).1 (z j).2)) h h0 (fun j => (h1 j).le) hR ?_,
    to_in_probability (f := fun z => Real.exp (-∑ j, ((z j).2 : ℝ) / (z j).1)) h h0 (fun j => (h1 j).le) hR ?_⟩
  · exact tendsto_finsetProd _ fun j _ => tendsto_const_nhds.sub ((share_tendsto (p j)).comp (ev j))
  · have e : ∏ j, (1 - p j) = Real.exp (-∑ j, -Real.log (1 - p j)) := by
      rw [← Finset.sum_neg_distrib, Real.exp_sum]
      exact Finset.prod_congr rfl fun j _ => by rw [neg_neg, Real.exp_log (sub_pos.2 (h1 j))]
    rw [e]
    exact (Real.continuous_exp.tendsto _).comp (tendsto_finsetSum _ fun j _ => (fhStep_tendsto (h1 j)).comp (ev j)).neg
  · exact (Real.continuous_exp.tendsto _).comp (tendsto_finsetSum _ fun j _ => (share_tendsto (p j)).comp (ev j)).neg

/-- **Theorem 41**, last sentence: what Nelson and Aalen's goes to is larger, if anything can fail. -/
theorem nelson_aalen_limit_larger (h1 : ∀ j, p j < 1) (h : ∃ j, p j ≠ 0) : ∏ j, (1 - p j) < Real.exp (-∑ j, p j) := by
  obtain ⟨j, hj⟩ := h
  rw [← Finset.sum_neg_distrib, Real.exp_sum]
  refine Finset.prod_lt_prod₀ (fun i _ => sub_pos.2 (h1 i)) (fun i _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩
  · linarith [Real.add_one_le_exp (-p i)]
  · linarith [Real.add_one_lt_exp (neg_ne_zero.2 hj)]

end Limits

end Surpyval.NP

#print axioms Surpyval.NP.fh_step_only
#print axioms Surpyval.NP.fh_recorded_more_coarsely
#print axioms Surpyval.NP.fh_above_zero
#print axioms Surpyval.NP.fh_above_zero_plain
#print axioms Surpyval.NP.fh_above_failures
#print axioms Surpyval.NP.reliability_limits
#print axioms Surpyval.NP.nelson_aalen_limit_larger
