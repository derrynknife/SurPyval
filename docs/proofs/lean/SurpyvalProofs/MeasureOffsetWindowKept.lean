import SurpyvalProofs.MeasureOffsetWindowSpacings

/-!
# Product spacing of an offset Weibull in windows: cells for the rows that are kept

The package leaves out the made-up rows that fill their window, settles the cells for those that
are kept, and goes only as far as the first age by which a unit of *any* row is known to have
failed. `windowSpacings_ceiling` asks for cells that are settled for all the made-up rows, and
`keptRows_ceiling` goes as far as the first known age of the kept ones, which can be a later one.
Here the two are joined: a row that is left out adds nothing to the chart, and cells that are
settled up to an age are settled up to an earlier one.

Theorem 6a (part 2) of `docs/proofs/direct_moments_and_spacings.rst`.
-/

open Real Set Filter Topology
namespace Surpyval.MeasureOffsetWindow
open Surpyval.OffsetWindow
variable {rows : List WindowRow}

lemma lik_family (l : List WindowRow) (g H : ℝ → ℝ) : windowLogLik (asFamily l) g H = (l.map fun row => row.n * row.term g H).sum := by
  rw [← Fin.sum_univ_fun_getElem]; rfl

lemma count_family (l : List WindowRow) : exactCount (asFamily l) = (l.map WindowRow.exactWeight).sum := by
  rw [← Fin.sum_univ_fun_getElem]; rfl

lemma filled_zero {row : WindowRow} (hs : ¬ row.Says) (g H : ℝ → ℝ) : row.term g H = 0 ∧ row.exactWeight = 0 := by
  cases e : row.seen with
  | exact x => simp [WindowRow.Says, e] at hs
  | range p q =>
    simp only [WindowRow.Says, e, not_not] at hs
    obtain ⟨rfl, rfl⟩ := hs
    simp [WindowRow.term, WindowRow.exactWeight, e, rangeTerm]

lemma sum_filter_zero (l : List WindowRow) (f : WindowRow → ℝ) (P : WindowRow → Prop) [DecidablePred P] (h : ∀ row ∈ l, ¬ P row → f row = 0) :
    ((l.filter fun row => P row).map f).sum = (l.map f).sum := by
  induction l with
  | nil => rfl
  | cons row l ih =>
    have ih := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    by_cases k : P row
    · rw [List.filter_cons_of_pos (by simpa using k), List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons]
    · rw [List.filter_cons_of_neg (by simpa using k), ih, List.map_cons, List.sum_cons, h row List.mem_cons_self k, zero_add]

/-- a row left out adds nothing to the chart, at every point -/
theorem kept_chart (rows : List WindowRow) (m u s a b : ℝ) :
    chartWindow (asFamily (keptRows rows)) m u s a b = chartWindow (asFamily (spacedRows rows)) m u s a b ∧
      exactCount (asFamily (keptRows rows)) = exactCount (asFamily (spacedRows rows)) := by
  classical
  unfold chartWindow keptRows
  rw [lik_family, lik_family, count_family, count_family]
  split_ifs with k
  · exact ⟨sum_filter_zero _ _ _ fun r _ h => by rw [(filled_zero h _ _).1, mul_zero], sum_filter_zero _ _ _ fun r _ h => (filled_zero h 0 0).2⟩
  · exact ⟨rfl, rfl⟩

/-- cells settled for the kept rows, as far as any earlier age, are settled for all the made-up rows -/
theorem settled_of_kept {S : Strip} {m u e0 M : ℝ} (h : S.Settled (asFamily (keptRows rows)) m u e0 M) : S.Settled (asFamily (spacedRows rows)) m u e0 M :=
  ⟨fun s hs h1 h2 b hb hsb a => (kept_chart rows m u s a b).1 ▸ h.large s hs h1 h2 b hb hsb a,
   fun c hc p hp h1 h2 h3 a => (kept_chart rows m u p.1 a p.2).1 ▸ h.small c hc p hp h1 h2 h3 a, h.covers⟩

/-- settled up to a later age is settled up to an earlier one (`settled_*` ask for the first known age of the rows they are about) -/
theorem settled_earlier {ι : Type*} [Fintype ι] {R : ι → WindowRow} {S : Strip} {m u e0 e1 M : ℝ} (hu : 0 < u) (h01 : e0 ≤ e1) (hm : e1 < m)
    (h : S.Settled R m u e1 M) : S.Settled R m u e0 M := by
  have k : lastPlace m u e0 ≤ lastPlace m u e1 := by
    have e : ∀ e : ℝ, e < m → lastPlace m u e = u / (m - e) := fun e he => by
      have : e - m ≠ 0 := by linarith
      have : m - e ≠ 0 := by linarith
      unfold lastPlace; field_simp; ring
    rw [e _ (by linarith), e _ hm]
    exact div_le_div_of_nonneg_left hu.le (by linarith) (by linarith)
  exact ⟨fun s hs h1 h2 => h.large s hs h1 (h2.trans_le k), fun c hc p hp h1 h2 => h.small c hc p hp h1 (h2.trans_le k), h.covers⟩

/-- what the program does: cells for the kept rows, up to the first known age of all -/
theorem program_ceiling {m u e0 M : ℝ} {strips : Set Strip} {gamma alpha beta : ℝ} (h : WindowData rows) (hu : 0 < u) (hm : e0 < m)
    (h0 : FirstKnown (asFamily rows) e0)
    (cover : ∀ s ∈ Icc 0 (lastPlace m u e0), ∃ S ∈ strips, s ∈ Icc S.lo S.hi)
    (settled : ∀ S ∈ strips, S.Settled (asFamily (keptRows rows)) m u e0 M)
    (ha : 0 < alpha) (hb : 1 ≤ beta) (hw : WindowsOpen rows gamma alpha beta) :
    windowSpacings rows gamma alpha beta * u ^ exactCount (asFamily (keptRows rows)) ≤ exp M := by
  rw [(kept_chart rows m u 0 0 0).2]
  exact (windowSpacings_ceiling h hu hm h0 cover (fun S hS => settled_of_kept (settled S hS)) ha hb hw).1
end Surpyval.MeasureOffsetWindow
