import SurpyvalProofs.SolvedManyPeaksGumbel
import SurpyvalProofs.TruncatedOneTime

/-!
# Where there is a best answer, (D) holds

`docs/proofs/solved_many_peaks.rst` says after (D) that it asks for nothing of a likelihood that has a best answer: if its second part does not hold, one time explains every row, and by Theorem 3 of
the page on windows there is none. So the method stops wherever there is a best answer (Theorem 1, its second sentence).

* `best_apart`: for the Gumbel (`smallest`) and the GumbelLEV (`largest`). `weibull_best_apart`: for the rows of a Weibull.
* `weibull_best_found`: Theorem 1 put together with it.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksExplained

open TruncatedDefinitions TruncatedPackage TruncatedOneTime SolvedManyPeaksMethod SolvedManyPeaksCeiling SolvedManyPeaksBest SolvedManyPeaksRight SolvedManyPeaksStart SolvedManyPeaksFar
  SolvedManyPeaksGumbel

variable {ι : Type*} [Fintype ι] {D : ι → LineRow}

lemma start_real {i : ι} (h : (D i).Legal) : insideStart (D i) ≠ ⊤ := by
  unfold insideStart
  split_ifs
  · generalize D i = row at *
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact EReal.coe_ne_top y
    | within p q => exact (h.2.2.1.trans_le le_top).ne
  · exact bot_ne_top

lemma end_real {i : ι} (h : (D i).Legal) : insideEnd (D i) ≠ ⊥ := by
  unfold insideEnd
  split_ifs
  · generalize D i = row at *
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | «at» y => exact EReal.coe_ne_bot y
    | within p q => exact (bot_le.trans_lt h.2.2.1).ne'
  · exact top_ne_bot

lemma start_at {i : ι} {s : ℝ} (h : insideStart (D i) = s) : (D i).StartsAt s := by
  unfold insideStart at h
  split_ifs at h with c
  · exact ⟨h, h ▸ c⟩
  · exact absurd h.symm (EReal.coe_ne_bot s)

lemma end_at {i : ι} {e : ℝ} (h : insideEnd (D i) = e) : (D i).EndsAt e := by
  unfold insideEnd at h
  split_ifs at h with c
  · exact ⟨h, h ▸ c⟩
  · exact absurd h.symm (EReal.coe_ne_top e)

/-- If (D) does not hold, one time explains every row. -/
theorem explained_or_apart (hD : Data D) : ApartLine D ∨ ∃ t : ℝ, Explains D t ∧ (lastStart D < firstEnd D ∨ SomeKnown D) := by
  haveI := hD.nonempty
  obtain ⟨i, hi⟩ := exists_eq_ciSup_of_finite (f := fun i => insideStart (D i))
  obtain ⟨j, hj⟩ := exists_eq_ciInf_of_finite (f := fun i => insideEnd (D i))
  have hi : insideStart (D i) = lastStart D := hi
  have hj : insideEnd (D j) = firstEnd D := hj
  have st := hi ▸ start_real (hD.legal i)
  have eb := hj ▸ end_real (hD.legal j)
  rcases lt_or_ge (lastStart D) (firstEnd D) with lt | ge
  · obtain ⟨t, h₁, h₂⟩ := EReal.lt_iff_exists_real_btwn.mp lt
    exact Or.inr ⟨t, ⟨h₁.le, h₂.le⟩, Or.inl lt⟩
  · have sb : lastStart D ≠ ⊥ := fun c => eb (le_bot_iff.mp (c ▸ ge))
    have et : firstEnd D ≠ ⊤ := fun c => st (top_le_iff.mp (c ▸ ge))
    obtain ⟨s, hs⟩ : ∃ s : ℝ, lastStart D = s := ⟨_, (EReal.coe_toReal st sb).symm⟩
    obtain ⟨e, he⟩ : ∃ e : ℝ, firstEnd D = e := ⟨_, (EReal.coe_toReal et eb).symm⟩
    have S := start_at (hi.trans hs)
    have E := end_at (hj.trans he)
    rw [hs, he] at ge
    rcases (EReal.coe_le_coe_iff.mp ge).lt_or_eq with c | c
    · exact Or.inl ⟨s, e, ⟨i, S⟩, ⟨j, E⟩, Or.inl c⟩
    · by_cases k : SomeKnown D
      · exact Or.inr ⟨s, ⟨hs.le, by rw [he, c]⟩, Or.inr k⟩
      · refine Or.inl ⟨s, e, ⟨i, S⟩, ⟨j, E⟩, Or.inr ⟨c, fun i y hy => k ⟨i, y, hy⟩⟩⟩

/-- **Where there is a best answer, (D) holds**, for any of the page's laws: `smallest` is the Gumbel and `largest` the GumbelLEV. -/
theorem best_apart (F : Family) (hD : Data D) (h : F.law.HasBest D) : ApartLine D := by
  rcases explained_or_apart hD with c | ⟨t, ht, hh⟩
  · exact c
  · exact absurd h (families_no_best_of_one_time F hD ht hh)

variable {rows : List Row}

lemma apart_of_line (h : ∀ row ∈ rows, row.Legal) (hD : ApartLine fun i : Fin rows.length => (rows.get i).onLog) : Apart rows := by
  obtain ⟨s, e, ⟨i, hi⟩, ⟨j, hj⟩, hh⟩ := hD
  have li := h _ (rows.get_mem i)
  have lj := h _ (rows.get_mem j)
  have real_end : ∀ {x s : ℝ}, 0 ≤ x → logEnd x = s → x = exp s := fun {x s} hx hs => by
    unfold logEnd at hs
    split_ifs at hs with c
    · exact absurd hs.symm (EReal.coe_ne_bot s)
    · rw [EReal.coe_eq_coe_iff] at hs; rw [← hs, exp_log (not_le.mp c)]
  have less : ∀ {l s : ℝ}, 0 ≤ l → logEnd l < s → l < exp s := fun {l s} hl hs => by
    unfold logEnd at hs
    split_ifs at hs with c
    · exact lt_of_le_of_lt c (exp_pos s)
    · exact (log_lt_iff_lt_exp (not_le.mp c)).mp (EReal.coe_lt_coe_iff.mp hs)
  refine ⟨exp s, exp e, ⟨_, rows.get_mem i, ?_⟩, ⟨_, rows.get_mem j, ?_⟩, ?_⟩
  · obtain ⟨h₁, h₂⟩ := hi
    simp only at h₁ h₂
    generalize rows.get i = row at *
    obtain ⟨seen, l, r, n⟩ := row
    refine ⟨?_, less li.2.1 h₂⟩
    cases seen with
    | failedAt x =>
      have : 0 < x := li.2.1.trans_lt li.2.2.1
      simp only [Row.onLog, LineRow.starts, EReal.coe_eq_coe_iff] at h₁
      exact h₁ ▸ (exp_log this).symm
    | running x => exact real_end (li.2.1.trans li.2.2.1) h₁
    | failedBy x => exact real_end li.2.1 h₁
    | failedBetween a b => exact real_end (li.2.1.trans li.2.2.1) h₁
  · obtain ⟨h₁, h₂⟩ := hj
    simp only at h₁ h₂
    generalize rows.get j = row at *
    obtain ⟨seen, l, r, n⟩ := row
    have window : ((exp e : ℝ) : WithTop ℝ) < r := by
      change (e : EReal) < logEndTop r at h₂
      induction r with
      | top => exact WithTop.coe_lt_top _
      | coe r =>
        change (e : EReal) < logEnd r at h₂
        unfold logEnd at h₂
        split_ifs at h₂ with c
        · exact absurd h₂ not_lt_bot
        · exact WithTop.coe_lt_coe.mpr ((lt_log_iff_exp_lt (not_le.mp c)).mp (EReal.coe_lt_coe_iff.mp h₂))
    refine ⟨?_, window⟩
    cases seen with
    | failedAt x =>
      have : 0 < x := lj.2.1.trans_lt lj.2.2.1
      simp only [Row.onLog, LineRow.stops, EReal.coe_eq_coe_iff] at h₁
      exact congrArg _ (h₁ ▸ (exp_log this).symm)
    | running x =>
      change logEndTop r = e at h₁
      change (e : EReal) < logEndTop r at h₂
      rw [h₁] at h₂; exact absurd h₂ (lt_irrefl _)
    | failedBy x => exact congrArg _ (real_end (lj.2.1.trans lj.2.2.1.le) h₁)
    | failedBetween a b => exact congrArg _ (real_end ((lj.2.1.trans lj.2.2.1).trans lj.2.2.2.1.le) h₁)
  · refine hh.imp (fun c => exp_lt_exp.mpr c) fun ⟨c, k⟩ => ⟨by rw [c], fun row hr => ?_⟩
    obtain ⟨i, rfl⟩ := List.get_of_mem hr
    have := k i
    simp only at this
    generalize rows.get i = row at *
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => exact absurd rfl (this (log x))
    | running x => rfl
    | failedBy x => rfl
    | failedBetween a b => rfl

/-- **Where a Weibull has a best answer, (D) holds.** -/
theorem weibull_best_apart (h : ∀ row ∈ rows, row.Legal) (hs : ∀ row ∈ rows, row.Says) (hne : rows ≠ []) (hb : ∃ alpha beta, IsBest rows alpha beta) : Apart rows := by
  have hL : ∀ i : Fin rows.length, (rows.get i).Legal := fun i => h _ (rows.get_mem i)
  have sum : ∀ a b, logLik rows a b = ∑ i : Fin rows.length, Row.logLik a b (rows.get i) := fun a b => by
    unfold logLik
    rw [← List.sum_ofFn]
    congr 1
    exact (List.ofFn_getElem_eq_map rows _).symm
  refine apart_of_line h (best_apart .smallest (data_onLog hL (fun i => hs _ (rows.get_mem i)) ⟨⟨0, List.length_pos_of_ne_nil hne⟩⟩) ((weibull_best_iff hL).mp ?_))
  obtain ⟨alpha, beta, ha, hb, top⟩ := hb
  refine ⟨alpha, beta, ha, hb, fun a b ha' hb' => ?_⟩
  rw [← sum, ← sum]; exact top a b ha' hb'

/-- **Theorem 1** of solved_many_peaks.rst, its second sentence, for a Weibull: wherever there is a best answer (and no failure at a known age is at the start of its own window, which is in
`Row.Legal`), the method stops for every `ε > 0`, and `H` is then within `ε` of the highest log-likelihood of all members. `U` is any ceiling of the pieces as `PieceCeiling` asks for, such as that of
Lemma 1 (`second_order_serves`). -/
theorem weibull_best_found (h : ∀ row ∈ rows, row.Legal) (hs : ∀ row ∈ rows, row.Says) (hne : rows ≠ []) {alpha beta : ℝ} (hb : IsBest rows alpha beta) {U : ℝ → ℝ → ℝ} {best : EReal}
    (hU : PieceCeiling rows U best) (hbest : best ≤ (logLik rows alpha beta : ℝ)) {ε : ℝ} (hε : 0 < ε) :
    (¬∃ s : ℕ → State, Begins (highest rows) best (s 0) ∧ ∀ n, Goes (highest rows) U (lowerCeiling rows) (upperCeiling rows) ε (s n) (s (n + 1))) ∧
      ∀ s t H, Begins (highest rows) best s → Relation.ReflTransGen (Goes (highest rows) U (lowerCeiling rows) (upperCeiling rows) ε) s t → Looked (highest rows) t H →
        Stops U (lowerCeiling rows) (upperCeiling rows) ε t H → logLik rows alpha beta - ε ≤ H ∧ H ≤ logLik rows alpha beta := by
  have hD := weibull_best_apart h hs hne ⟨alpha, beta, hb⟩
  have hL : IsLUB (SolvedManyPeaksRight.values rows) (logLik rows alpha beta) :=
    ⟨by rintro _ ⟨a, b, ha', hb', rfl⟩; exact hb.2.2 a b ha' hb', fun M hM => hM ⟨alpha, beta, hb.1, hb.2.1, rfl⟩⟩
  refine ⟨weibull_ends h hD hU hL hbest hε, fun s t H hs hgo hlook hstop => ?_⟩
  obtain ⟨h₁, h₂, -⟩ := weibull_right h hD hU hL hbest hε hs hgo hlook hstop
  exact ⟨h₁, h₂⟩

end Surpyval.SolvedManyPeaksExplained

#print axioms Surpyval.SolvedManyPeaksExplained.best_apart
#print axioms Surpyval.SolvedManyPeaksExplained.weibull_best_apart
#print axioms Surpyval.SolvedManyPeaksExplained.weibull_best_found
