import SurpyvalProofs.GammaBetaGompertzStretch
import SurpyvalProofs.LateGompertz

/-!
# One flat point: the Gompertz

`docs/proofs/gamma_beta_gompertz.rst`, Theorem 7, case 3: a Gompertz with an exact failure, and otherwise exact failures and running units, with or without late entry. And Theorem 7a with its shape held, on rows of every kind.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaBetaGompertzGompertzFlat

open GeneralBest GeneralLogConcave GammaBetaGompertzStretch LateGompertz

variable {rows : List Row}

lemma flat_line {F : ℝ × ℝ → ℝ} {z z' : ℝ × ℝ} (flat : HasFDerivAt F (0 : ℝ × ℝ →L[ℝ] ℝ) z) {c : ℝ → ℝ × ℝ} (hc : HasDerivAt c z' 0) (h0 : c 0 = z) : HasDerivAt (fun t => F (c t)) 0 0 := by
  rw [← h0] at flat
  exact (HasFDerivAt.comp_hasDerivAt (0 : ℝ) flat hc).congr_deriv (show (0 : ℝ × ℝ →L[ℝ] ℝ) z' = (0 : ℝ) from rfl)

/-- **Theorem 7, case 3** of gamma_beta_gompertz.rst: a Gompertz with an exact failure, and otherwise exact failures and running units, with or without late entry. Where the slope of the log-likelihood is zero in both parameters, every other Gompertz has a lower one: there is no more than one such point, and it is the best answer. -/
theorem gompertz_one_flat (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {shape rate : ℝ} (hr : 0 < rate)
    (flat : HasFDerivAt (fun p : ℝ × ℝ => gompLik rows p.1 p.2) (0 : ℝ × ℝ →L[ℝ] ℝ) (shape, rate)) {shape' rate' : ℝ} (hr' : 0 < rate') (hne : (shape', rate') ≠ (shape, rate)) : gompLik rows shape' rate' < gompLik rows shape rate := by
  have hf' : ∀ row ∈ rows, row.r = ⊤ ∧ ((∃ x, row.seen = .failedAt x) ∨ ∃ x, row.seen = .running x) := fun row hq => by
    obtain ⟨h1, x, h2 | h2⟩ := hf row hq
    · exact ⟨h1, Or.inl ⟨x, h2⟩⟩
    · exact ⟨h1, Or.inr ⟨x, h2⟩⟩
  obtain ⟨split, conc, -⟩ := gompertz_split (rows := rows) fun row hq => ⟨h row hq, (hf' row hq).1⟩
  -- there are no ranges that end
  have none : ∀ s, stretchPart rows s = 0 := fun s => by
    unfold stretchPart
    refine List.sum_eq_zero fun x hx => ?_
    obtain ⟨row, hq, rfl⟩ := List.mem_map.1 hx
    have : span row = 0 := by unfold span; rcases (hf' row hq).2 with ⟨x, e⟩ | ⟨x, e⟩ <;> rw [e]
    simp [this, climb]
  have same : ∀ s θ, gompLik rows s (exp θ) = hazardPart rows (s, θ) := fun s θ => by
    rw [← gompLogLik_followed hf', split, none, add_zero]
  have top := highest_of_flat (x := (shape, log rate)) conc (mem_univ _) fun y _ => by
    have c : HasDerivAt (fun t : ℝ => (shape + t * (y.1 - shape), exp (log rate + t * (y.2 - log rate)))) (y.1 - shape, rate * (y.2 - log rate)) 0 := by
      have a : HasDerivAt (fun t : ℝ => shape + t * (y.1 - shape)) (y.1 - shape) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (y.1 - shape)).const_add shape
      have b : HasDerivAt (fun t : ℝ => log rate + t * (y.2 - log rate)) (y.2 - log rate) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (y.2 - log rate)).const_add (log rate)
      refine (a.prodMk b.exp).congr_deriv ?_
      simp [exp_log hr]
    have k := flat_line flat c (by simp [exp_log hr])
    refine k.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    simp only [same]
    rfl
  refine gompertz_top_is_best h hf hd ⟨hr, ?_⟩ hr' hne
  filter_upwards [continuousAt_snd.eventually (lt_mem_nhds hr)] with p hp
  have := top.2 (p.1, log p.2) (mem_univ _)
  rw [← same, ← same, exp_log hp, exp_log hr] at this
  exact this

end Surpyval.GammaBetaGompertzGompertzFlat

#print axioms Surpyval.GammaBetaGompertzGompertzFlat.gompertz_one_flat
