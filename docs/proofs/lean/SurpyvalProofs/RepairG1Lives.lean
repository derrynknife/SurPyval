import SurpyvalProofs.RepairG1
import SurpyvalProofs.RepairLives

/-!
# Imperfect repair: G1 with any life (`docs/proofs/repair.rst`, "Other lives", after Theorem 2)

The gap after `j` failures is a life times `(1 + q) ^ j`. No covariates.
-/

open Finset Real

namespace Surpyval.RepairG1Lives

open RepairRows RepairG1 RepairLives

variable {κ : Type*} [Fintype κ]

/-- The G1 log-likelihood of a life with the density `f` and the chance of passing `s`. -/
noncomputable def g1Life (I : κ → Item 0) (f s : ℝ → ℝ) (q : ℝ) : ℝ :=
  ∑ r : Σ i, Fin (I i).gaps.length, if rowFails I r then log (f ((I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ)) / (1 + q) ^ (r.2 : ℕ))
    else log (s ((I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ)))

/-- **Other lives** of repair.rst, G1, "if the trend runs off": every failure ends a first gap: with a larger `q` no row falls: whatever the life, no point is
the only highest one, ... -/
theorem g1_trend_no_only {I : κ → Item 0} (hI : ∀ i, ∀ x ∈ (I i).gaps, 0 < x) (h1 : ∀ r, rowFails I r = true → (r.2 : ℕ) = 0) {f s : ℝ → ℝ}
    (hs : AntitoneOn s (Set.Ici 0)) (hpos : ∀ t, 0 ≤ t → 0 < s t) {q q' : ℝ} (hq : -1 < q) (hle : q ≤ q') : g1Life I f s q ≤ g1Life I f s q' := by
  refine sum_le_sum fun r _ => ?_
  have hx : 0 < (I r.1).gaps[r.2] := hI r.1 _ (List.getElem_mem _)
  have h2 : 0 < (1 + q) ^ (r.2 : ℕ) := pow_pos (by linarith) _
  have h3 : (1 + q) ^ (r.2 : ℕ) ≤ (1 + q') ^ (r.2 : ℕ) := pow_le_pow_left₀ (by linarith) (by linarith) _
  split_ifs with hf
  · rw [h1 r hf, pow_zero, pow_zero]
  · have h4 : 0 ≤ (I r.1).gaps[r.2] / (1 + q') ^ (r.2 : ℕ) := div_nonneg hx.le (h2.le.trans h3)
    have h5 : (I r.1).gaps[r.2] / (1 + q') ^ (r.2 : ℕ) ≤ (I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ) := div_le_div_of_nonneg_left hx.le h2 h3
    exact log_le_log (hpos _ (h4.trans h5)) (hs h4 (h4.trans h5) h5)

/-- ... "and none is the highest where some chance rises". -/
theorem g1_trend_none {I : κ → Item 0} (hI : ∀ i, ∀ x ∈ (I i).gaps, 0 < x) (h1 : ∀ r, rowFails I r = true → (r.2 : ℕ) = 0) {f s : ℝ → ℝ}
    (hs : AntitoneOn s (Set.Ici 0)) (hpos : ∀ t, 0 ≤ t → 0 < s t) {q q' : ℝ} (hq : -1 < q) (hle : q ≤ q') {r₀ : Σ i, Fin (I i).gaps.length}
    (hr₀ : ¬rowFails I r₀ = true)
    (hrise : s ((I r₀.1).gaps[r₀.2] / (1 + q) ^ (r₀.2 : ℕ)) < s ((I r₀.1).gaps[r₀.2] / (1 + q') ^ (r₀.2 : ℕ))) :
    g1Life I f s q < g1Life I f s q' := by
  refine sum_lt_sum (fun r _ => ?_) ⟨r₀, mem_univ _, ?_⟩
  · have hx : 0 < (I r.1).gaps[r.2] := hI r.1 _ (List.getElem_mem _)
    have h2 : 0 < (1 + q) ^ (r.2 : ℕ) := pow_pos (by linarith) _
    have h3 : (1 + q) ^ (r.2 : ℕ) ≤ (1 + q') ^ (r.2 : ℕ) := pow_le_pow_left₀ (by linarith) (by linarith) _
    split_ifs with hf
    · rw [h1 r hf, pow_zero, pow_zero]
    · have h4 : 0 ≤ (I r.1).gaps[r.2] / (1 + q') ^ (r.2 : ℕ) := div_nonneg hx.le (h2.le.trans h3)
      have h5 : (I r.1).gaps[r.2] / (1 + q') ^ (r.2 : ℕ) ≤ (I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ) := div_le_div_of_nonneg_left hx.le h2 h3
      exact log_le_log (hpos _ (h4.trans h5)) (hs h4 (h4.trans h5) h5)
  · have hx : 0 < (I r₀.1).gaps[r₀.2] := hI r₀.1 _ (List.getElem_mem _)
    have h2 : 0 < (1 + q) ^ (r₀.2 : ℕ) := pow_pos (by linarith) _
    rw [ite_eq_right hr₀, ite_eq_right hr₀]
    exact log_lt_log (hpos _ (div_nonneg hx.le h2.le)) hrise

/-- **Other lives** of repair.rst, G1, "for a life that can gather around any one time": if some `q` stretches one life to every gap that ended in a
failure, and to none longer than one that did not, the likelihood of a life that gathers has no upper limit. -/
theorem g1_no_ceiling_lives {I : κ → Item 0} (hI : ∀ i, ∀ x ∈ (I i).gaps, 0 < x) (hf : ∃ r, rowFails I r = true) {q τ : ℝ} (hq : -1 < q)
    (h1 : ∀ r, rowFails I r = true → (I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ) = τ)
    (h2 : ∀ r : Σ i, Fin (I i).gaps.length, (I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ) ≤ τ) {Fam : Lives} (hF : Gathers Fam) (M : ℝ) :
    ∃ L ∈ Fam, IsLife L.1 L.2 ∧ M < g1Life I L.1 L.2 q := by
  have hxp : ∀ r : Σ i, Fin (I i).gaps.length, 0 < (I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ) := fun r =>
    div_pos (hI r.1 _ (List.getElem_mem _)) (pow_pos (by linarith) _)
  obtain ⟨r₀, hr₀⟩ := hf
  have hτ : 0 < τ := h1 r₀ hr₀ ▸ hxp r₀
  obtain ⟨κ₀, hκ, hFam⟩ := hF τ hτ
  set n : ℝ := (Fintype.card (Σ i, Fin (I i).gaps.length) : ℝ)
  set C : ℝ := ∑ r : Σ i, Fin (I i).gaps.length, |log ((1 + q) ^ (r.2 : ℕ))|
  have hC : 0 ≤ C := sum_nonneg fun _ _ => abs_nonneg _
  set M' := |M| + n * |log κ₀| + C + 1
  have hM' : 0 < M' := by positivity
  obtain ⟨L, hL, hlife, hf, hs⟩ := hFam (exp M')
  refine ⟨L, hL, hlife, ?_⟩
  have hfp : 0 < L.1 τ := (exp_pos _).trans hf
  have hf' : M' < log (L.1 τ) := (lt_log_iff_exp_lt hfp).2 hf
  have low : ∀ r : Σ i, Fin (I i).gaps.length, (if rowFails I r then log (L.1 τ) else 0) - |log κ₀| - |log ((1 + q) ^ (r.2 : ℕ))| ≤
      if rowFails I r then log (L.1 ((I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ)) / (1 + q) ^ (r.2 : ℕ))
        else log (L.2 ((I r.1).gaps[r.2] / (1 + q) ^ (r.2 : ℕ))) := fun r => by
    have h3 : 0 < (1 + q) ^ (r.2 : ℕ) := pow_pos (by linarith) _
    have h4 := abs_nonneg (log κ₀)
    have h5 := abs_nonneg (log ((1 + q) ^ (r.2 : ℕ)))
    split_ifs with hr
    · rw [h1 r hr, log_div hfp.ne' h3.ne']
      linarith [le_abs_self (log ((1 + q) ^ (r.2 : ℕ)))]
    · have h6 := log_le_log hκ (hs.trans (hlife.falls (hxp r).le hτ.le (h2 r)))
      linarith [neg_abs_le (log κ₀)]
  have h8 : log (L.1 τ) ≤ ∑ r, if rowFails I r then log (L.1 τ) else 0 := by
    have := single_le_sum (f := fun r => if rowFails I r then log (L.1 τ) else 0)
      (fun r _ => by split_ifs; exacts [(hM'.trans hf').le, le_rfl]) (mem_univ r₀)
    simpa [hr₀] using this
  have h9 := sum_le_sum fun r (_ : r ∈ univ) => low r
  rw [sum_sub_distrib, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul] at h9
  rw [g1Life]
  simp only [M'] at hf'
  linarith [le_abs_self M]

#print axioms g1_trend_no_only
#print axioms g1_trend_none
#print axioms g1_no_ceiling_lives

end Surpyval.RepairG1Lives
