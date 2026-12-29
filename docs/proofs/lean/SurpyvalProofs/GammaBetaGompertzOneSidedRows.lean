import SurpyvalProofs.GammaBetaGompertzOneSidedBest

/-!
# One-sided rows as marks

For Theorems 2 (ii) and 3 (ii) of `docs/proofs/gamma_beta_gompertz.rst`: a row that says only on which side of an age its unit failed is a mark at that age, with its weight as found failed or as still running. If no age explains every row, the marks are crossed.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzOneSided

open GammaDirectLaw GammaBetaGompertzSharper GammaBetaGompertzOneAge

/-- The row says only on which side of one age of `s` its unit failed (and it says that much). -/
def Sided (s : Set ℝ) (row : Row) : Prop := (∃ t ∈ s, row.OneSidedAt s t) ∧ 0 < failWeight s row + runWeight s row

open Classical in
/-- The age of a one-sided row. -/
noncomputable def ageOf (s : Set ℝ) (row : Row) : ℝ := match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween a b => if a ∈ s then a else b

/-- The row as a mark. -/
noncomputable def markOf (s : Set ℝ) (row : Row) : Mark := (ageOf s row, failWeight s row, runWeight s row)

/-- The rows as marks. -/
noncomputable def marks (s : Set ℝ) (rows : List Row) : List Mark := rows.map (markOf s)

variable {s : Set ℝ} {rows : List Row}

lemma weight_nonneg {row : Row} (h : 0 < row.n) : 0 ≤ failWeight s row ∧ 0 ≤ runWeight s row := by
  obtain ⟨seen, l, r, n⟩ := row
  have h : 0 ≤ n := le_of_lt h
  have k : ∀ p : Prop, ∀ _ : Decidable p, (0 : ℝ) ≤ if p then n else 0 := fun p _ => by split_ifs <;> [exact h; exact le_rfl]
  cases seen with
  | failedAt x => exact ⟨le_refl (0 : ℝ), le_refl (0 : ℝ)⟩
  | running x => exact ⟨le_refl (0 : ℝ), k _ _⟩
  | failedBy x => exact ⟨k _ _, le_refl (0 : ℝ)⟩
  | failedBetween a b => exact ⟨k _ _, k _ _⟩

/-- The age of the row is the one at which it is one-sided. -/
lemma sided_age {row : Row} (h : InAges s row) (hs : Sided s row) : ageOf s row ∈ s ∧ row.OneSidedAt s (ageOf s row) := by
  obtain ⟨⟨t, ht, o⟩, w⟩ := hs
  suffices e : ageOf s row = t by rw [e]; exact ⟨ht, o⟩
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact absurd o id
  | running x => exact o h.2
  | failedBy x =>
    by_cases hx : x ∈ s
    · exact o hx
    · simp [failWeight, runWeight, hx] at w
  | failedBetween a b =>
    by_cases ha : a ∈ s
    · simp only [ageOf, ha, ite_true]; exact o.1 ha
    · by_cases hb : b ∈ s
      · simp only [ageOf, ha, ite_false]; exact o.2 hb
      · simp [failWeight, runWeight, ha, hb] at w

lemma marks_fair (h : ∀ row ∈ rows, InAges s row) : Fair (marks s rows) := fun q hq => by
  obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hq; exact weight_nonneg (h row hr).1.1.1

lemma marks_in (h : ∀ row ∈ rows, InAges s row) (hs : ∀ row ∈ rows, Sided s row) : ∀ q ∈ marks s rows, q.1 ∈ s := fun q hq => by
  obtain ⟨row, hr, rfl⟩ := List.mem_map.1 hq; exact (sided_age (h row hr) (hs row hr)).1

/-- The log-likelihood of one-sided rows is that of their marks. -/
lemma lik_marks {ι : Type*} {d S : ι → ℝ → ℝ} (F : Family s d S) (h : ∀ row ∈ rows, InAges s row) (hs : ∀ row ∈ rows, Sided s row) (i : ι) :
    lawLogLik (d i) (S i) rows = markLik (marks s rows) fun x => 1 - S i x := by
  induction rows with
  | nil => simp [lawLogLik, marks, markLik]
  | cons row rest ih =>
    have one := oneSided_lik (rows := [row]) F (fun q hq => by rw [List.mem_singleton.1 hq]; exact h row (by simp)) (t := ageOf s row) (fun q hq => by rw [List.mem_singleton.1 hq]; exact (sided_age (h row (by simp)) (hs row (by simp))).2) i
    have two := ih (fun q hq => h q (by simp [hq])) fun q hq => hs q (by simp [hq])
    unfold lawLogLik marks markLik at *
    simp only [List.map_cons, List.sum_cons, List.map_nil, List.sum_nil, add_zero] at *
    rw [one, two, sub_sub_cancel]; rfl

/-- If no age of `s` explains every row, some unit was found failed by an age before one at which another was still running. -/
lemma marks_crossed (oc : s.OrdConnected) (ne : s.Nonempty) (h : ∀ row ∈ rows, InAges s row) (hs : ∀ row ∈ rows, Sided s row) (hno : ¬∃ t ∈ s, ∀ row ∈ rows, row.ExplainedBy t) : Crossed (marks s rows) := by
  by_contra hc
  have apart : ∀ q ∈ marks s rows, ∀ r ∈ marks s rows, 0 < q.2.1 → 0 < r.2.2 → r.1 ≤ q.1 := fun q hq r hr h1 h2 => by
    by_contra k; exact hc ⟨q, hq, r, hr, h1, h2, not_le.1 k⟩
  have mem := marks_in h hs
  -- an age that explains the marks
  have ex : ∃ t ∈ s, ∀ q ∈ marks s rows, (0 < q.2.1 → t ≤ q.1) ∧ (0 < q.2.2 → q.1 ≤ t) := by
    by_cases some : ∃ q ∈ marks s rows, 0 < q.2.1
    · have fin : (((marks s rows).filter fun q => 0 < q.2.1).map Prod.fst).toFinset.Nonempty := by
        obtain ⟨q, hq, w⟩ := some
        exact ⟨q.1, by simp only [List.mem_toFinset, List.mem_map, List.mem_filter, decide_eq_true_eq]; exact ⟨q, ⟨hq, w⟩, rfl⟩⟩
      have m := Finset.min'_mem _ fin
      simp only [List.mem_toFinset, List.mem_map, List.mem_filter, decide_eq_true_eq] at m
      obtain ⟨r, ⟨hr, w⟩, e⟩ := m
      refine ⟨r.1, mem r hr, fun q hq => ⟨fun hw => ?_, fun hw => apart r hr q hq w hw⟩⟩
      rw [show r.1 = _ from e]
      exact Finset.min'_le _ _ (by simp only [List.mem_toFinset, List.mem_map, List.mem_filter, decide_eq_true_eq]; exact ⟨q, ⟨hq, hw⟩, rfl⟩)
    · push Not at some
      by_cases e : marks s rows = []
      · obtain ⟨t, ht⟩ := ne; exact ⟨t, ht, fun q hq => by rw [e] at hq; exact absurd hq List.not_mem_nil⟩
      · have fin : ((marks s rows).map Prod.fst).toFinset.Nonempty := by
          obtain ⟨q, hq⟩ := List.exists_mem_of_ne_nil _ e
          exact ⟨q.1, by simp only [List.mem_toFinset, List.mem_map]; exact ⟨q, hq, rfl⟩⟩
        have m := Finset.max'_mem _ fin
        simp only [List.mem_toFinset, List.mem_map] at m
        obtain ⟨r, hr, e⟩ := m
        refine ⟨r.1, mem r hr, fun q hq => ⟨fun hw => absurd hw (not_lt.2 (some q hq)), fun _ => ?_⟩⟩
        rw [show r.1 = _ from e]
        exact Finset.le_max' _ _ (by simp only [List.mem_toFinset, List.mem_map]; exact ⟨q, hq, rfl⟩)
  obtain ⟨t, ht, all⟩ := ex
  refine hno ⟨t, ht, fun row hr => ?_⟩
  have k := all _ (List.mem_map.2 ⟨row, hr, rfl⟩)
  obtain ⟨o1, o2⟩ := sided_age (h row hr) (hs row hr)
  have p := h row hr
  have w := (hs row hr).2
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨⟨⟨hn, -, hl⟩, ⟨rfl, rfl⟩, -⟩, hin⟩ := p
  have hn : 0 < n := hn
  cases seen with
  | failedAt x => exact absurd o2 id
  | running x =>
    have hin : x ∈ s := hin
    exact fun _ => k.2 (by simp only [markOf, runWeight, hin, ite_true]; exact hn)
  | failedBy x =>
    have hx : x ∈ s := o1
    exact fun _ => k.1 (by simp only [markOf, failWeight, hx, ite_true]; exact hn)
  | failedBetween a b =>
    by_cases ha : a ∈ s
    · have e : ageOf s ⟨.failedBetween a b, 0, ⊤, n⟩ = a := by simp only [ageOf, ha, ite_true]
      have k2 := k.2 (by simp only [markOf, runWeight, ha, ite_true]; exact hn)
      simp only [markOf, e] at k2
      refine ⟨fun _ => k2, fun _ => ?_⟩
      by_contra q
      have hb : b ∈ s := oc.out ha ht ⟨hl.2.1.le, (not_le.1 q).le⟩
      exact hl.2.1.ne ((o2.1 ha).trans (o2.2 hb).symm)
    · have hb : b ∈ s := by simpa only [ageOf, ha, ite_false] using o1
      have e : ageOf s ⟨.failedBetween a b, 0, ⊤, n⟩ = b := by simp only [ageOf, ha, ite_false]
      have k1 := k.1 (by simp only [markOf, failWeight, hb, ite_true]; exact hn)
      simp only [markOf, e] at k1
      refine ⟨fun h0 => absurd h0 ?_, fun _ => k1⟩
      rw [hin.resolve_right ha]; exact lt_irrefl _

/-- Members along a filter that spread out flat. -/
lemma flattens_of {M α : Type*} {U : Set M} {G : M → ℝ → ℝ} {Q : List Mark} {ℓ : ℝ → ℝ} {l : Filter α} [l.NeBot] {m : α → M} {ε : α → ℝ} (hm : ∀ᶠ a in l, m a ∈ U) (h0 : ∀ᶠ a in l, 0 < ε a) (z : Tendsto ε l (𝓝 0))
    (t : ∀ q ∈ Q, Tendsto (fun a => (G (m a) q.1 - share Q) / ε a) l (𝓝 (ℓ q.1))) : Flattens U G Q ℓ := fun η hη => by
  have all : ∀ᶠ a in l, ∀ q ∈ Q.toFinset, |(G (m a) q.1 - share Q) / ε a - ℓ q.1| ≤ η := (Finset.eventually_all _).2 fun q hq =>
    ((t q (List.mem_toFinset.1 hq)).eventually (Metric.closedBall_mem_nhds _ hη)).mono fun a ha => by have ha : dist _ _ ≤ η := ha; rwa [Real.dist_eq] at ha
  obtain ⟨a, ⟨⟨h1, h2⟩, h3⟩, h4⟩ := (((hm.and h0).and (z.eventually (gt_mem_nhds hη))).and all).exists
  exact ⟨m a, h1, ε a, h2, h3, fun q hq => h4 q (List.mem_toFinset.2 hq)⟩

/-- An age inside that is no later than any of the marks. -/
lemma first_age {Q : List Mark} (c : Crossed Q) : ∃ q ∈ Q, ∀ r ∈ Q, q.1 ≤ r.1 := by
  obtain ⟨q, hq, -⟩ := c
  have fin : (Q.map Prod.fst).toFinset.Nonempty := ⟨q.1, by simp only [List.mem_toFinset, List.mem_map]; exact ⟨q, hq, rfl⟩⟩
  have m := Finset.min'_mem _ fin
  simp only [List.mem_toFinset, List.mem_map] at m
  obtain ⟨r, hr, e⟩ := m
  refine ⟨r, hr, fun q hq => ?_⟩
  rw [show r.1 = _ from e]
  exact Finset.min'_le _ _ (by simp only [List.mem_toFinset, List.mem_map]; exact ⟨q, hq, rfl⟩)

/-- A shift of `y` moves both means alike. -/
lemma mean_shift {Q : List Mark} (h : Fair Q) (c : Crossed Q) (y : ℝ → ℝ) (a : ℝ) : failMean Q (fun x => y x + a) ≤ runMean Q (fun x => y x + a) ↔ failMean Q y ≤ runMean Q y := by
  obtain ⟨f, r, -, -⟩ := share_in h c
  have e1 : failMean Q (fun x => y x + a) = failMean Q y + a := by
    unfold failMean
    simp only [mul_add]; rw [List.sum_map_add, List.sum_map_mul_right, add_div]
    congr 1; unfold fails at *; field_simp
  have e2 : runMean Q (fun x => y x + a) = runMean Q y + a := by
    unfold runMean
    simp only [mul_add]; rw [List.sum_map_add, List.sum_map_mul_right, add_div]
    congr 1; unfold runs at *; field_simp
  rw [e1, e2, add_le_add_iff_right]

end Surpyval.GammaBetaGompertzOneSided
