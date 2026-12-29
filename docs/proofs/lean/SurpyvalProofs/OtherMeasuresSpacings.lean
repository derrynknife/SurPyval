import SurpyvalProofs.FirstPageMembers
import SurpyvalProofs.DirectSpacingsFit

/-!
# Spacings are a likelihood, and when there is a best answer

**Theorems 6 and 7** of `docs/proofs/other_measures.rst`. The data are those of `DirectSpacingsFit.lean`: the different ages of the failures in order, how many failed at each, and the censored units with a weight each; `Data.measure` is the page's sum.

* `madeUp`: the page's made-up rows; `spacings_are_rows`: Theorem 6, for any distribution function and density.
* `spacings_two_ages`, `spacings_one_age`, `spacings_one_failure`: Theorem 7 (1), (2) and (3), for every family of `FirstPageFamilies.lean`, so for the seven of the page (`FirstPageMembers.lean`). `spacings_one_failure_line`: the whole line of best answers in (3).
-/

open Real Set Filter Topology

namespace Surpyval.OtherMeasuresSpacings

open FirstPageLaw FirstPageRows FirstPageExists FirstPageLooked FirstPageFamilies DirectSpacingsFit

variable (d : Data)

/-! ## Theorem 6 -/

/-- What is known of a censored unit. -/
def censored (c : d.C) : Units := ⟨if d.runs c then .running (d.age c) else .failedBy (d.age c), d.m c⟩

/-- The tied failures: one fewer than failed at each age. -/
noncomputable def tied (j : Fin (d.k + 1)) : Units := ⟨.failedAt (d.x j), (d.n j : ℝ) - 1⟩

/-- One unit between each two neighbours. -/
def between (j : Fin d.k) : Units := ⟨.failedBetween (d.x j.castSucc) (d.x j.succ), 1⟩

open Classical in
/-- The made-up rows. Rows of no unit are left out. -/
noncomputable def madeUp : List Units :=
  ⟨.failedBy (d.x 0), 1⟩ :: ⟨.running (d.x (Fin.last d.k)), 1⟩ ::
    (List.ofFn (between d) ++ ((List.ofFn (tied d)).filter fun u => 0 < u.n) ++ (Finset.univ : Finset d.C).toList.map (censored d))

lemma mem_madeUp {u : Units} : u ∈ madeUp d ↔ u = ⟨.failedBy (d.x 0), 1⟩ ∨ u = ⟨.running (d.x (Fin.last d.k)), 1⟩ ∨ (∃ j, between d j = u) ∨ (∃ j, tied d j = u ∧ 0 < u.n) ∨ ∃ c, censored d c = u := by
  simp only [madeUp, List.mem_cons, List.mem_append, List.mem_ofFn, List.mem_filter, List.mem_map, Finset.mem_toList, Finset.mem_univ, true_and, decide_eq_true_eq, or_assoc]
  constructor
  · rintro (h | h | h | ⟨⟨j, h1⟩, h2⟩ | h)
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
    · exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨j, h1, h2⟩)))
    · exact Or.inr (Or.inr (Or.inr (Or.inr h)))
  · rintro (h | h | h | ⟨j, h1, h2⟩ | h)
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
    · exact Or.inr (Or.inr (Or.inl h))
    · exact Or.inr (Or.inr (Or.inr (Or.inl ⟨⟨j, h1⟩, h2⟩)))
    · exact Or.inr (Or.inr (Or.inr (Or.inr h)))

lemma sum_filter (l : List Units) (h : ∀ u ∈ l, 0 ≤ u.n) (p : Units → Bool) (hp : ∀ u, p u = true ↔ 0 < u.n) (g : Units → ℝ) : ((l.filter p).map fun u => u.n * g u).sum = (l.map fun u => u.n * g u).sum := by
  induction l with
  | nil => rfl
  | cons u l ih =>
    have ih := ih fun v hv => h v (by simp [hv])
    rcases (h u (by simp)).eq_or_lt with h0 | h0
    · rw [List.filter_cons_of_neg (by rw [hp]; exact not_lt.2 h0.ge), ih, List.map_cons, List.sum_cons, ← h0]; ring
    · rw [List.filter_cons_of_pos (by rw [hp]; exact h0), List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, ih]

/-- **Theorem 6** of other_measures.rst. The log of the product of spacings is the log-likelihood of the made-up rows, for any distribution function `F` and density `f`. -/
theorem spacings_are_rows (F f : ℝ → ℝ) : d.measure F f = ((madeUp d).map fun u => u.n * log (LS.seenChance F f u.seen)).sum := by
  have e1 : ((List.ofFn (between d)).map fun u => u.n * log (LS.seenChance F f u.seen)).sum = ∑ j : Fin d.k, log (F (d.x j.succ) - F (d.x j.castSucc)) := by
    rw [List.map_ofFn, List.sum_ofFn]
    exact Finset.sum_congr rfl fun j _ => by simp [between, LS.seenChance]
  have e2 : (((List.ofFn (tied d)).filter fun u => decide (0 < u.n)).map fun u => u.n * log (LS.seenChance F f u.seen)).sum = ∑ j, ((d.n j : ℝ) - 1) * log (f (d.x j)) := by
    rw [sum_filter _ (fun u hu => ?_) _ (fun u => by simp) fun u => log (LS.seenChance F f u.seen), List.map_ofFn, List.sum_ofFn]
    · exact Finset.sum_congr rfl fun j _ => by simp [tied, LS.seenChance]
    · obtain ⟨j, rfl⟩ := List.mem_ofFn.1 hu
      have : (1 : ℝ) ≤ d.n j := by exact_mod_cast d.some_failed j
      exact sub_nonneg.2 this
  have e3 : (((Finset.univ : Finset d.C).toList.map (censored d)).map fun u => u.n * log (LS.seenChance F f u.seen)).sum = ∑ c, d.m c * if d.runs c then log (1 - F (d.age c)) else log (F (d.age c)) := by
    rw [List.map_map, Finset.sum_map_toList]
    refine Finset.sum_congr rfl fun c _ => ?_
    simp only [Function.comp, censored]
    split_ifs <;> simp [LS.seenChance]
  rw [madeUp]
  simp only [List.map_cons, List.sum_cons, List.map_append, List.sum_append]
  rw [e1, e2, e3, Data.measure]
  simp only [LS.seenChance, one_mul]; ring

/-! ## Theorem 7 -/

/-- The ages of a life are above 0; a unit still running at 0 says nothing. -/
def Fits (k : Clock) : Prop := k = .log → (∀ j, 0 < d.x j) ∧ ∀ c, if d.runs c then 0 ≤ d.age c else 0 < d.age c

/-- Some unit was found failed before the age of all failures, or was still running after it. -/
def Beside (x : ℝ) : Prop := ∃ c, d.runs c = true ∧ x < d.age c ∨ d.runs c = false ∧ d.age c < x

variable {d}

lemma legal {k : Clock} (hf : Fits d k) : ∀ u ∈ madeUp d, u.Legal k := by
  intro u hu
  rcases (mem_madeUp d).1 hu with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl, h0⟩ | ⟨c, rfl⟩
  · refine ⟨one_pos, ?_⟩
    cases k with
    | age => trivial
    | log => exact (hf rfl).1 0
  · refine ⟨one_pos, ?_⟩
    cases k with
    | age => trivial
    | log => exact ((hf rfl).1 _).le
  · have hlt : d.x j.castSucc < d.x j.succ := d.ordered Fin.castSucc_lt_succ
    refine ⟨one_pos, ?_⟩
    cases k with
    | age => exact hlt
    | log => exact ⟨((hf rfl).1 _).le, hlt⟩
  · refine ⟨h0, ?_⟩
    cases k with
    | age => trivial
    | log => exact (hf rfl).1 j
  · refine ⟨d.some_seen c, ?_⟩
    cases k with
    | age => unfold censored; split_ifs <;> trivial
    | log =>
      have := (hf rfl).2 c
      unfold censored; split_ifs with h
      · rw [ite_eq_left h] at this; exact this
      · rw [ite_eq_right h] at this; exact this

/-- One age explains every row exactly if all failures are at one age and nothing was seen beside it. -/
lemma one_age_iff {k : Clock} (hf : Fits d k) : OneAge k (madeUp d) ↔ d.k = 0 ∧ ¬Beside d (d.x 0) := by
  constructor
  · rintro ⟨t, -, h⟩
    have h1 : t ≤ d.x 0 := h _ ((mem_madeUp d).2 (Or.inl rfl))
    have h2 : d.x (Fin.last d.k) ≤ t := h _ ((mem_madeUp d).2 (Or.inr (Or.inl rfl)))
    have hk : d.k = 0 := by
      by_contra h0
      have : d.x 0 < d.x (Fin.last d.k) := d.ordered (by rw [Fin.lt_def]; simp only [Fin.val_zero, Fin.val_last]; omega)
      linarith
    have hl : Fin.last d.k = 0 := by ext; simp [hk]
    rw [hl] at h2
    have ht : t = d.x 0 := le_antisymm h1 h2
    refine ⟨hk, ?_⟩
    rintro ⟨c, hc⟩
    have h3 := h _ ((mem_madeUp d).2 (Or.inr (Or.inr (Or.inr (Or.inr ⟨c, rfl⟩)))))
    rcases hc with ⟨r, hc⟩ | ⟨r, hc⟩ <;> simp only [censored, r, Units.ExplainedBy, ite_true, Bool.false_eq_true, ite_false] at h3 <;> linarith
  · rintro ⟨hk, hb⟩
    have hj : ∀ j, d.x j = d.x 0 := fun j => by
      have : j = 0 := by ext; have := j.2; simp only [Fin.val_zero]; omega
      rw [this]
    refine ⟨d.x 0, ?_, fun u hu => ?_⟩
    · cases k with
      | age => trivial
      | log => exact (hf rfl).1 0
    rcases (mem_madeUp d).1 hu with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl, h0⟩ | ⟨c, rfl⟩
    · exact le_rfl
    · exact (hj _).le
    · exact (hk ▸ j).elim0
    · exact hj j
    · unfold Beside at hb
      push Not at hb
      have := hb c
      by_cases h : d.runs c
      · simp only [censored, h, ite_true, Units.ExplainedBy]; exact this.1 h
      · simp only [censored, h, Bool.false_eq_true, ite_false, Units.ExplainedBy]; exact this.2 (by simpa using h)

section
variable {L : Law} {k : Clock} {S : Set (ℝ × ℝ)} {ab back : ℝ × ℝ → ℝ × ℝ} {F f : ℝ × ℝ → ℝ → ℝ}

lemma measure_lik (θ : ℝ × ℝ) : d.measure (F θ) (f θ) = lik F f (madeUp d) θ := spacings_are_rows d _ _

/-- **Theorem 7 (1)** of other_measures.rst. With failures at two different ages there is exactly one best answer. -/
theorem spacings_two_ages (H : Family L k S ab back F f) (hf : Fits d k) (h : 1 ≤ d.k) : ∃! θ, θ ∈ S ∧ ∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ) := by
  simp only [measure_lik]
  refine (family_best_iff H (legal hf) ⟨between d ⟨0, h⟩, (mem_madeUp d).2 (Or.inr (Or.inr (Or.inl ⟨_, rfl⟩))), ?_⟩).2 fun h1 => ?_
  · cases k with
    | age => trivial
    | log => exact (hf rfl).1 _
  · have := ((one_age_iff hf).1 h1).1; omega

/-- **Theorem 7 (2)** of other_measures.rst. With two or more failures, all at one age, there is exactly one best answer if some unit was found failed before that age or was still running after it, and none otherwise. -/
theorem spacings_one_age (H : Family L k S ab back F f) (hf : Fits d k) (h : d.k = 0) (hn : 2 ≤ d.n 0) :
    (Beside d (d.x 0) → ∃! θ, θ ∈ S ∧ ∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ)) ∧ (¬Beside d (d.x 0) → ¬∃ θ ∈ S, ∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ)) := by
  simp only [measure_lik]
  have hn' : (2 : ℝ) ≤ d.n 0 := by exact_mod_cast hn
  have two : ∃ u ∈ madeUp d, u.TwoEnds k := ⟨tied d 0, (mem_madeUp d).2 (Or.inr (Or.inr (Or.inr (Or.inl ⟨0, rfl, by simp only [tied]; linarith⟩)))), by cases k <;> trivial⟩
  constructor
  · intro hb
    exact (family_best_iff H (legal hf) two).2 fun h1 => ((one_age_iff hf).1 h1).2 hb
  · intro hb h1
    exact (family_best_exists_iff H (legal hf) two).1 h1 ((one_age_iff hf).2 ⟨h, hb⟩)

lemma only_looked (h : d.k = 0) (hn : d.n 0 = 1) : ∀ u ∈ madeUp d, u.OnlyLooked k := by
  intro u hu
  rcases (mem_madeUp d).1 hu with rfl | rfl | ⟨j, rfl⟩ | ⟨j, rfl, h0⟩ | ⟨c, rfl⟩
  · cases k <;> trivial
  · cases k <;> trivial
  · exact (h ▸ j).elim0
  · have : j = 0 := by ext; have := j.2; simp only [Fin.val_zero]; omega
    subst this
    simp [tied, hn] at h0
  · unfold censored; split_ifs <;> cases k <;> trivial

/-- `ū` of the page: the mean time of the failure and of the units found failed, by weight. The time is the age, or its log. -/
noncomputable def meanFailed (d : Data) (k : Clock) : ℝ := meanFound (rowsOf k (madeUp d))

/-- `v̄` of the page: that of the failure and of the units still running (at an age above 0, for a life). -/
noncomputable def meanRuns (d : Data) (k : Clock) : ℝ := meanRunning (rowsOf k (madeUp d))

/-- **Theorem 7 (3)** of other_measures.rst. With one failure, at `x`, there is exactly one best answer if some unit was found failed before `x` or was still running after it and also `ū > v̄`; and none otherwise, unless every unit is at `x`. -/
theorem spacings_one_failure (H : Family L k S ab back F f) (hf : Fits d k) (h : d.k = 0) (hn : d.n 0 = 1) :
    ((∃! θ, θ ∈ S ∧ ∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ)) ↔ Beside d (d.x 0) ∧ meanRuns d k < meanFailed d k) ∧
      (¬(Beside d (d.x 0) ∧ meanRuns d k < meanFailed d k) → (∃ c, d.age c ≠ d.x 0 ∧ ¬(k = .log ∧ d.age c = 0)) → ¬∃ θ ∈ S, ∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ)) := by
  simp only [measure_lik]
  have iff1 := family_looked_iff H (legal hf) (only_looked (k := k) h hn)
  have e : ¬OneAge k (madeUp d) ↔ Beside d (d.x 0) := by rw [one_age_iff hf]; simp [h]
  rw [e] at iff1
  refine ⟨iff1, fun hc hc2 ⟨θ, hθ, ht⟩ => hc (iff1.1 ?_)⟩
  -- with a best answer there would be only one, or a better one
  have hL := rows_legal (legal hf)
  have top : ∀ q ∈ half, ell L (rowsOf k (madeUp d)) q ≤ ell L (rowsOf k (madeUp d)) (ab θ) := fun q hq => by
    have := ht _ (H.maps' hq)
    rw [family_lik_eq H (legal hf) (H.maps' hq), family_lik_eq H (legal hf) hθ, H.right q hq] at this; linarith
  by_cases hb : Beside d (d.x 0)
  · have hn1 : ¬∃ t : ℝ, ∀ row ∈ rowsOf k (madeUp d), row.Explained t := by rw [← explained_iff (legal hf)]; exact e.2 hb
    have hs := spread_of_looked hL (looked_of_onlyLooked (only_looked h hn)) hn1
    refine (family_best_unique H (legal hf)).2 ⟨ab θ, ⟨H.maps hθ, top⟩, fun p ⟨hp, hp'⟩ => ?_⟩
    by_contra hne
    have hm : IsLocalMax (ell L (rowsOf k (madeUp d))) p := by filter_upwards [isOpen_half.mem_nhds hp] with q hq using hp' q hq
    exact absurd (top p hp) (not_le.2 (first_only_peak L hL hs hp (Or.inl hm) (ab θ) (H.maps hθ) (Ne.symm hne)))
  · exfalso
    obtain ⟨t, ht1⟩ := (explained_iff (legal hf)).1 ((one_age_iff hf).2 ⟨h, hb⟩)
    obtain ⟨c, hc1, hc2⟩ := hc2
    -- that age is the failure's
    have hx : k = .log → 0 < d.x 0 := fun hk => (hf hk).1 0
    have time : ∀ a, (k = .log → 0 < a) → k.time a = (k.at a : ℝ) := fun a ha => by
      cases k with
      | age => rfl
      | log => simp only [Clock.time, Clock.at, ite_eq_right (ha rfl).ne']
    have inrows : ∀ u ∈ madeUp d, ¬u.Empty k → u.row k ∈ rowsOf k (madeUp d) := fun u hu he => mem_rowsOf.2 ⟨u, hu, he, rfl⟩
    have r1 := ht1 _ (inrows _ ((mem_madeUp d).2 (Or.inl rfl)) fun ⟨_, h⟩ => by simp at h)
    have hl : Fin.last d.k = 0 := by ext; simp [h]
    have r2 := ht1 _ (inrows _ ((mem_madeUp d).2 (Or.inr (Or.inl rfl))) fun ⟨h1, h2⟩ => by
      have := hx h1; rw [hl] at h2; simp only [Seen.running.injEq] at h2; linarith)
    simp only [Units.row, TimeRow.Explained, hl, time _ hx, bot_le, true_and, le_top, and_true, EReal.coe_le_coe_iff] at r1 r2
    have ht : t = k.at (d.x 0) := le_antisymm r1 r2
    -- and the unit beside it has another
    have hpos : k = .log → 0 < d.age c := fun hk => by
      have := (hf hk).2 c
      split_ifs at this with hr
      · exact lt_of_le_of_ne this fun h => hc2 ⟨hk, h.symm⟩
      · exact this
    have hne : k.at (d.age c) ≠ t := by
      rw [ht]
      cases k with
      | age => exact hc1
      | log => exact fun h => hc1 (log_injOn_pos (hpos rfl) (hx rfl) h)
    have mc : censored d c ∈ madeUp d := (mem_madeUp d).2 (Or.inr (Or.inr (Or.inr (Or.inr ⟨c, rfl⟩))))
    have he : ¬(censored d c).Empty k := fun ⟨h1, h2⟩ => by
      have := hpos h1
      unfold censored at h2; split_ifs at h2
      simp only [Seen.running.injEq] at h2; linarith
    refine absurd (top _ ?_) (not_le.2 (FirstPageExists.none_if_explained L hL ht1 ⟨_, inrows _ mc he, Or.inr ⟨k.at (d.age c), ?_, hne⟩⟩ (H.maps hθ) one_pos))
    · have : 0 < (ab θ).2 := H.maps hθ
      show 0 < (ab θ).2 + 1; linarith
    · unfold censored; split_ifs
      · exact Or.inl (time _ hpos)
      · exact Or.inr (time _ hpos)

/-- `E log u + R log (1 - u)` is highest at the share `E / (E + R)`, and only there. -/
lemma share_best {E R u : ℝ} (hE : 0 < E) (hR : 0 < R) (h0 : 0 < u) (h1 : u < 1) :
    E * log u + R * log (1 - u) ≤ E * log (E / (E + R)) + R * log (1 - E / (E + R)) ∧ (E * log u + R * log (1 - u) = E * log (E / (E + R)) + R * log (1 - E / (E + R)) → u = E / (E + R)) := by
  set q := E / (E + R) with hq
  have s : 0 < E + R := by positivity
  have q0 : 0 < q := by positivity
  have e1 : 1 - q = R / (E + R) := by rw [hq]; field_simp; ring
  have q1 : 0 < 1 - q := by rw [e1]; positivity
  have u1 := sub_pos.2 h1
  have a := log_le_sub_one_of_pos (div_pos h0 q0)
  have b := log_le_sub_one_of_pos (div_pos u1 q1)
  rw [log_div h0.ne' q0.ne'] at a
  rw [log_div u1.ne' q1.ne'] at b
  have a' := mul_le_mul_of_nonneg_left a hE.le
  have b' := mul_le_mul_of_nonneg_left b hR.le
  have z : E * (u / q - 1) + R * ((1 - u) / (1 - q) - 1) = 0 := by rw [e1, hq]; field_simp; ring
  refine ⟨by linarith, fun h => ?_⟩
  by_contra hne
  have := log_lt_sub_one_of_pos (div_pos h0 q0) (by rwa [Ne, div_eq_one_iff_eq q0.ne'])
  rw [log_div h0.ne' q0.ne'] at this
  have := mul_lt_mul_of_pos_left this hE
  linarith

open Classical in
/-- The share of the made-up rows that were found failed, where every unit is at one age. -/
noncomputable def shareAt (d : Data) (k : Clock) : ℝ := (1 + ∑ c, if d.runs c then 0 else d.m c) / ((1 + ∑ c, if d.runs c then 0 else d.m c) + (1 + ∑ c, if d.runs c ∧ ¬(k = .log ∧ d.age c = 0) then d.m c else 0))

/-- **Theorem 7 (3)** of other_measures.rst, the whole line. With one failure and every unit at its age `x` (but for units still running at age 0 of a life, which say nothing), the best answers are just those members that give `x` the share of the rows that were found failed; and for every `b > 0` there is one with that `b`. -/
theorem spacings_one_failure_line (H : Family L k S ab back F f) (hf : Fits d k) (h : d.k = 0) (hn : d.n 0 = 1) (ha : ∀ c, d.age c = d.x 0 ∨ (k = .log ∧ d.age c = 0)) :
    (∀ θ ∈ S, (∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ)) ↔ F θ (d.x 0) = shareAt d k) ∧ ∀ b, 0 < b → ∃ θ ∈ S, (ab θ).2 = b ∧ ∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ) := by
  classical
  set E := 1 + ∑ c, if d.runs c then 0 else d.m c with hE
  set R := 1 + ∑ c, if d.runs c ∧ ¬(k = .log ∧ d.age c = 0) then d.m c else 0 with hR
  have E0 : 0 < E := by have : 0 ≤ ∑ c, if d.runs c then 0 else d.m c := Finset.sum_nonneg fun c _ => by split_ifs <;> [exact le_rfl; exact (d.some_seen c).le]
                        linarith
  have R0 : 0 < R := by have : 0 ≤ ∑ c, if d.runs c ∧ ¬(k = .log ∧ d.age c = 0) then d.m c else 0 := Finset.sum_nonneg fun c _ => by split_ifs <;> [exact (d.some_seen c).le; exact le_rfl]
                        linarith
  have hok : k.Ok (d.x 0) := by cases k with
    | age => trivial
    | log => exact (hf rfl).1 0
  have hl : Fin.last d.k = 0 := by ext; simp [h]
  have mem : ∀ θ ∈ S, 0 < F θ (d.x 0) ∧ F θ (d.x 0) < 1 := fun θ hθ => by rw [H.dist θ hθ _ hok]; exact ⟨L.F_pos _, L.F_lt_one _⟩
  have val : ∀ θ ∈ S, d.measure (F θ) (f θ) = E * log (F θ (d.x 0)) + R * log (1 - F θ (d.x 0)) := fun θ hθ => by
    have e1 : ∑ j : Fin d.k, log (F θ (d.x j.succ) - F θ (d.x j.castSucc)) = 0 := Finset.sum_eq_zero fun j _ => (h ▸ j).elim0
    have e2 : ∑ j, ((d.n j : ℝ) - 1) * log (f θ (d.x j)) = 0 := Finset.sum_eq_zero fun j _ => by
      have : j = 0 := by ext; have := j.2; simp only [Fin.val_zero]; omega
      rw [this, hn]; simp
    have e3 : ∀ c, (d.m c * if d.runs c then log (1 - F θ (d.age c)) else log (F θ (d.age c))) = (if d.runs c then 0 else d.m c) * log (F θ (d.x 0)) + (if d.runs c ∧ ¬(k = .log ∧ d.age c = 0) then d.m c else 0) * log (1 - F θ (d.x 0)) := fun c => by
      by_cases hr : d.runs c
      · by_cases h0 : k = .log ∧ d.age c = 0
        · simp [hr, h0.1, h0.2, H.dist_zero h0.1 θ hθ]
        · rw [ite_eq_left hr, ite_eq_left hr, ite_eq_left ⟨hr, h0⟩, (ha c).resolve_right h0]; ring
      · have h0 : ¬(k = .log ∧ d.age c = 0) := fun h0 => by
          have := (hf h0.1).2 c; rw [ite_eq_right hr, h0.2] at this; exact lt_irrefl _ this
        simp [hr, (ha c).resolve_right h0]
    rw [Data.measure, e1, e2, hl, Finset.sum_congr rfl fun c _ => e3 c, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, hE, hR]; ring
  -- the member with a given `b` and a given share
  have member : ∀ b, 0 < b → ∃ θ ∈ S, (ab θ).2 = b ∧ F θ (d.x 0) = shareAt d k := fun b hb => by
    have q0 : 0 < shareAt d k := div_pos E0 (by linarith)
    have q1 : shareAt d k < 1 := (div_lt_one (by linarith)).2 (by linarith)
    obtain ⟨w, hw⟩ : ∃ w, L.F w = shareAt d k := by
      obtain ⟨u, hu⟩ := (L.bot.eventually (gt_mem_nhds q0)).exists
      obtain ⟨v, hv⟩ := (L.top.eventually (lt_mem_nhds q1)).exists
      have hc : Continuous L.F := continuous_iff_continuousAt.2 fun w => (L.dens w).continuousAt
      exact mem_range_of_exists_le_of_exists_ge hc ⟨u, hu.le⟩ ⟨v, hv.le⟩
    have hp : ((b * k.at (d.x 0) - w, b) : ℝ × ℝ) ∈ half := hb
    refine ⟨back _, H.maps' hp, by rw [H.right _ hp], ?_⟩
    rw [H.dist _ (H.maps' hp) _ hok, H.right _ hp, ← hw]; congr 1; ring
  have best : ∀ θ ∈ S, F θ (d.x 0) = shareAt d k → ∀ θ' ∈ S, d.measure (F θ') (f θ') ≤ d.measure (F θ) (f θ) := fun θ hθ hq θ' hθ' => by
    rw [val θ hθ, val θ' hθ', hq]; exact (share_best E0 R0 (mem θ' hθ').1 (mem θ' hθ').2).1
  refine ⟨fun θ hθ => ⟨fun ht => ?_, best θ hθ⟩, fun b hb => ?_⟩
  · obtain ⟨θ', hθ', -, hq⟩ := member 1 one_pos
    have h1 := ht θ' hθ'
    rw [val θ hθ, val θ' hθ', hq] at h1
    obtain ⟨h2, h3⟩ := share_best E0 R0 (mem θ hθ).1 (mem θ hθ).2
    exact h3 (le_antisymm h2 h1)
  · obtain ⟨θ, hθ, e, hq⟩ := member b hb
    exact ⟨θ, hθ, e, best θ hθ hq⟩

end

end Surpyval.OtherMeasuresSpacings

#print axioms Surpyval.OtherMeasuresSpacings.spacings_are_rows
#print axioms Surpyval.OtherMeasuresSpacings.spacings_two_ages
#print axioms Surpyval.OtherMeasuresSpacings.spacings_one_age
#print axioms Surpyval.OtherMeasuresSpacings.spacings_one_failure
#print axioms Surpyval.OtherMeasuresSpacings.spacings_one_failure_line
