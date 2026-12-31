import SurpyvalProofs.TruncatedBeside
import SurpyvalProofs.TruncatedCurves

/-!
# Which truncated data a Weibull can be fitted to

The answer in one theorem (`truncated_weibull`), for any mix of failures at known ages, running units, units found failed and units that failed between two ages,
each with a window of its own: comparisons of the ages say that there is a best answer, or that there is none, or else there is one exactly if some Weibull reaches a
number that is worked out from the rows.

These are Theorems 2, 3, 4, 4a and 5 of `docs/proofs/truncated.rst` side by side, for the Weibull, as the package asks them (`settled`, `_only_touch`,
`spread_out_fits`, `number_to_beat`, `Limit.beaten_by`). Theorem 1 is in `TruncatedBest.lean`, Theorem 6 in `TruncatedBeside.lean`, and Theorem 7 (late entry and no
other windows) in `LateEntry.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.Truncated

variable {rows : List Row}

/-! ## All of it together -/

/-- The three kinds of rows that no Weibull fits best, by comparisons of their ages alone: one age explains every row, with a failure at a known age or some room
about that age; the rows only touch at one age, in windows that nest, and do not all fill one of its two sides in one window; or a law spread ever wider explains
every row. -/
def RuledOut (rows : List Row) : Prop :=
  (OneAgeExplains rows ∧ ((∃ row ∈ rows, ∃ x, row.seen = .failedAt x) ∨ lastStart rows < firstEnd rows)) ∨
  (∃ c : ℝ, lastStart rows = c ∧ firstEnd rows = c ∧ (¬∃ row ∈ rows, ∃ x, row.seen = .failedAt x) ∧ WindowsNest c rows ∧ ¬∃ l r, ∀ row ∈ rows, row.Says → FillsSide l c r row) ∨
  ((∀ row ∈ rows, row.Says → ¬(0 < row.l ∧ row.r ≠ ⊤)) ∧ (∀ row ∈ rows, row.Says → ¬(0 < row.aliveAt ∧ row.stop ≠ ⊤)) ∧
    ((∀ row ∈ rows, row.l = 0 → row.r = ⊤ → ¬row.EndsInside) ∨ ∀ row ∈ rows, row.l = 0 → row.r = ⊤ → ¬row.StartsInside))

/-- **Which truncated data a Weibull can be fitted to.** Take any mix of failures at known ages, running units, units found failed and ranges, each with a window of
its own, some row saying something.

1. Where the four things of `FourThings` hold there is a best answer.
2. Where the rows are `RuledOut` there is none.
3. Else the number to beat is a number `B` that is worked out from the rows (`numberToBeat`: the highest log-likelihood of failures gathered at one age, of the flat
   law and of the best laws that fall and that rise like a power of the age), and there is a best answer if and only if some Weibull has a log-likelihood of `B` or
   more. -/
theorem truncated_weibull (h : ∀ row ∈ rows, row.Legal) (hs : ∃ row ∈ rows, row.Says) :
    (FourThings rows → ∃ a b, IsBest rows a b) ∧ (RuledOut rows → ¬∃ a b, IsBest rows a b) ∧
      (¬FourThings rows → ¬RuledOut rows → ∃ B : ℝ, numberToBeat rows = B ∧ ((∃ a b, IsBest rows a b) ↔ ∃ a b, 0 < a ∧ 0 < b ∧ B ≤ logLik rows a b)) := by
  refine ⟨best_of_four h, ?_, fun h4 h3 => ?_⟩
  · rintro (⟨h1, h2⟩ | ⟨c, h1, h2, h3, h4, h5⟩ | ⟨h1, h2, h3⟩)
    exacts [none_at_one_age h hs h1 h2, none_if_touch h h1 h2 h3 h4 h5, none_if_spread_out h hs h1 h2 h3]
  · have hbot : numberToBeat rows ≠ ⊥ := fun e => h4 ((number_bot_iff h).mp e)
    have htop : numberToBeat rows ≠ ⊤ := number_ne_top h hs fun k => h3 (Or.inl ⟨k.1, Or.inl k.2⟩)
    obtain ⟨B, hB⟩ : ∃ B : ℝ, numberToBeat rows = B := ⟨_, (EReal.coe_toReal htop hbot).symm⟩
    refine ⟨B, hB, ?_⟩
    rw [best_iff_reaches_number h, hB]
    simp only [EReal.coe_le_coe_iff]

end Surpyval.Truncated

#print axioms Surpyval.Truncated.truncated_weibull
