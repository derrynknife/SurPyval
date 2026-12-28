import SurpyvalProofs.CountStripsA
import SurpyvalProofs.CountStripsB
import SurpyvalProofs.CountStripsC
import SurpyvalProofs.CountStripsD

/-!
# The 200 units have exactly three peaks

`exactly_three`: the likelihood of a Weibull on the 200 units of `ThreePeaks.lean` has three peaks, no more and no fewer. This is the count of Theorem 7 of `docs/proofs/counting_peaks.rst`, which the page has from a computation (Theorem 18 there).

* At least three: `three_peaks`.
* At most three: no peak has a shape up to 1/100 (`small_end`) or from 5.5 on (`steep_end`), by hand; between them the shapes are cut into some 140 strips. On all but three stretches no strip has a peak (`quiet1` to `quiet4`), and each of the three has one at most (`single1` to `single3`).

No other file imports this one, and `SurpyvalProofs.lean` doesn't name it, because it and the files it needs take minutes: build it by its name, `SurpyvalProofs.CountOf200`.
-/

open Real Set

namespace Surpyval

/-- Where a peak can be. -/
lemma peak_place {alpha beta : ℝ} (h : IsPeak units200 alpha beta) :
    beta ∈ Icc (3 / 25 : ℝ) (137 / 1000) ∨ beta ∈ Icc (22 / 25 : ℝ) (93 / 100) ∨ beta ∈ Icc (43 / 10 : ℝ) (49 / 10) := by
  obtain ⟨hb, hF, top⟩ := peak_flat h
  by_contra hc
  push Not at hc
  obtain ⟨c1, c2, c3⟩ := hc
  rcases le_or_gt beta (1 / 100) with k0 | k0
  · exact small_end hb k0 hF
  rcases le_or_gt (11 / 2) beta with k1 | k1
  · exact steep_end k1 hF
  rcases le_or_gt beta (3 / 25) with h1 | h1
  · exact top (quiet1 _ ⟨k0.le, h1⟩ _ hF)
  rcases le_or_gt beta (137 / 1000) with h2 | h2
  · exact c1 ⟨h1.le, h2⟩
  rcases le_or_gt beta (22 / 25) with h3 | h3
  · exact top (quiet2 _ ⟨h2.le, h3⟩ _ hF)
  rcases le_or_gt beta (93 / 100) with h4 | h4
  · exact c2 ⟨h3.le, h4⟩
  rcases le_or_gt beta (43 / 10) with h5 | h5
  · exact top (quiet3 _ ⟨h4.le, h5⟩ _ hF)
  rcases le_or_gt beta (49 / 10) with h6 | h6
  · exact c3 ⟨h5.le, h6⟩
  · exact top (quiet4 _ ⟨h6.le, k1.le⟩ _ hF)

/-- Two peaks on one of the three stretches are the same. -/
lemma peak_same {alpha beta alpha' beta' : ℝ} (h : IsPeak units200 alpha beta) (h' : IsPeak units200 alpha' beta') {I : Set ℝ} (hb : beta ∈ I) (hb' : beta' ∈ I)
    (one : ∀ {b b' T T' : ℝ}, b ∈ I → b' ∈ I → Flat b T → Flat b' T' → b = b' ∧ T = T') : (alpha', beta') = (alpha, beta) := by
  obtain ⟨p, hF, -⟩ := peak_flat h
  obtain ⟨-, hF', -⟩ := peak_flat h'
  obtain ⟨e1, e2⟩ := one hb hb' hF hF'
  subst e1
  have e3 : alpha ^ (-beta) = alpha' ^ (-beta) := log_injOn_pos (mem_Ioi.mpr (rpow_pos_of_pos h.1 _)) (mem_Ioi.mpr (rpow_pos_of_pos h'.1 _)) e2
  have e4 := congrArg (scaleAt beta) e3
  rw [scaleAt_rate h.1 p, scaleAt_rate h'.1 p] at e4
  rw [e4]

/-- **The 200 units have exactly three peaks**, with shapes between 0.12 and 0.137, between 0.88 and 0.93, and between 4.3 and 4.9. -/
theorem exactly_three : ∃ a₀ b₀ a₁ b₁ a₂ b₂ : ℝ, {q : ℝ × ℝ | IsPeak units200 q.1 q.2} = {(a₀, b₀), (a₁, b₁), (a₂, b₂)} ∧
    b₀ ∈ Icc (3 / 25 : ℝ) (137 / 1000) ∧ b₁ ∈ Icc (22 / 25 : ℝ) (93 / 100) ∧ b₂ ∈ Icc (43 / 10 : ℝ) (49 / 10) := by
  obtain ⟨a₀, b₀, a₁, b₁, a₂, b₂, h0, h1, h2, l0, u0, l1, u1, l2, u2⟩ := three_peaks
  have p0 : b₀ ∈ Icc (3 / 25 : ℝ) (137 / 1000) := by
    rcases peak_place h0 with h | h | h
    · exact h
    · linarith [h.1]
    · linarith [h.1]
  have p1 : b₁ ∈ Icc (22 / 25 : ℝ) (93 / 100) := by
    rcases peak_place h1 with h | h | h
    · linarith [h.2]
    · exact h
    · linarith [h.1]
  have p2 : b₂ ∈ Icc (43 / 10 : ℝ) (49 / 10) := by
    rcases peak_place h2 with h | h | h
    · linarith [h.2]
    · linarith [h.2]
    · exact h
  refine ⟨a₀, b₀, a₁, b₁, a₂, b₂, ?_, p0, p1, p2⟩
  ext ⟨a, b⟩
  simp only [mem_ofPred_eq, mem_insert_iff, mem_singleton_iff]
  constructor
  · intro h
    rcases peak_place h with k | k | k
    · exact Or.inl (peak_same h0 h p0 k single1)
    · exact Or.inr (Or.inl (peak_same h1 h p1 k single2))
    · exact Or.inr (Or.inr (peak_same h2 h p2 k single3))
  · rintro (e | e | e) <;> (rw [Prod.mk.injEq] at e; rwa [e.1, e.2])

/-- Their number. -/
theorem three_exactly : {q : ℝ × ℝ | IsPeak units200 q.1 q.2}.encard = 3 := by
  obtain ⟨a₀, b₀, a₁, b₁, a₂, b₂, e, h0, h1, h2⟩ := exactly_three
  rw [e]
  have n01 : b₀ ≠ b₁ := fun h => by linarith [h0.2, h1.1]
  have n02 : b₀ ≠ b₂ := fun h => by linarith [h0.2, h2.1]
  have n12 : b₁ ≠ b₂ := fun h => by linarith [h1.2, h2.1]
  exact encard_eq_three.mpr ⟨_, _, _, fun h => n01 (Prod.mk.inj h).2, fun h => n02 (Prod.mk.inj h).2, fun h => n12 (Prod.mk.inj h).2, rfl⟩

end Surpyval

#print axioms Surpyval.exactly_three
#print axioms Surpyval.three_exactly
