import SurpyvalProofs.FrailtyDefinitions

/-!
# Shared frailty: data on which nothing is the best

Theorem 1 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory Real Set
open Surpyval.FrailtyDefinitions

namespace Surpyval.FrailtyNone

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

lemma atom_pos (φ : κ → ℝ) (m : ι) : 0 < d.atom φ m := exp_pos _

lemma hazard_nonneg (φ : κ → ℝ) (g : γ) : 0 ≤ d.hazard φ g :=
  Finset.sum_nonneg fun m _ => (atom_pos d φ m).le

lemma atom_le_hazard (φ : κ → ℝ) (m : ι) : d.atom φ m ≤ d.hazard φ (d.group m) :=
  Finset.single_le_sum (f := d.atom φ) (fun m _ => (atom_pos d φ m).le) (by simp)

lemma hazard_pos_of_atom (φ : κ → ℝ) (m : ι) : 0 < d.hazard φ (d.group m) :=
  (atom_pos d φ m).trans_le (atom_le_hazard d φ m)

/-- A group with an atom has a hazard above 0, and one without has none. -/
lemma hazard_pos_or (φ : κ → ℝ) (g : γ) :
    (0 < d.hazard φ g) ∨ ((∀ m, d.group m ≠ g) ∧ ∀ φ', d.hazard φ' g = 0) := by
  by_cases h : ∃ m, d.group m = g
  · obtain ⟨m, rfl⟩ := h; exact Or.inl (hazard_pos_of_atom d φ m)
  · push Not at h
    exact Or.inr ⟨h, fun φ' => Finset.sum_eq_zero fun m hm => absurd (by simpa using hm) (h m)⟩

/-- A group with a failure has a hazard above 0. -/
lemma hazard_pos_of_count (φ : κ → ℝ) {g : γ} (h : d.count g ≠ 0) : 0 < d.hazard φ g := by
  obtain ⟨f, hf⟩ := Finset.card_ne_zero.mp h
  have : d.group (d.at f) = g := by simpa using hf
  exact this ▸ hazard_pos_of_atom d φ (d.at f)

lemma psi_mono {μ : Measure ℝ} (hμ : IsFrailty μ) (D : ℕ) {H H' : ℝ} (hH : 0 < H) (h : H ≤ H') :
    psi μ D H' ≤ psi μ D H := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · exact (hμ.psi_lt D hH h).le

/-- **Theorem 1** of `frailty.rst`. If some direction separates, the log-likelihood has no highest
point: from any parameters one step along it is better, at every law of the frailty alike. So there is
none over all parameters, and none at any one `θ`. -/
theorem frailty_none_if_separated {v : κ → ℝ} (hv : d.Separates v) {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    φ + v ∈ d.range ∧ ∀ μ, IsFrailty μ → d.logLik φ μ < d.logLik (φ + v) μ := by
  obtain ⟨hf, hm, hs, hr⟩ := hv
  refine ⟨fun k hk => add_pos_of_pos_of_nonneg (hφ k hk) (hs k hk), fun μ hμ => ?_⟩
  have atom_le (m) : d.atom (φ + v) m ≤ d.atom φ m := by
    unfold Data.atom; rw [dotProduct_add]; exact exp_le_exp.mpr (by linarith [hm m])
  have haz_le (g) : d.hazard (φ + v) g ≤ d.hazard φ g := Finset.sum_le_sum fun m _ => atom_le m
  have psi_le (g) : psi μ (d.count g) (d.hazard φ g) ≤ psi μ (d.count g) (d.hazard (φ + v) g) := by
    rcases hazard_pos_or d (φ + v) g with h | ⟨-, h⟩
    · exact psi_mono hμ _ h (haz_le g)
    · rw [h, h]
  have shape_le (f) : d.logShape φ f ≤ d.logShape (φ + v) f := by
    unfold Data.logShape
    cases h : d.shape f with
    | none => simp
    | some k =>
      exact log_le_log (hφ k ⟨f, h⟩) (by simpa using hs k ⟨f, h⟩)
  have fail_le (f) : d.y (d.at f) ⬝ᵥ φ + d.logShape φ f ≤
      d.y (d.at f) ⬝ᵥ (φ + v) + d.logShape (φ + v) f := by
    rw [dotProduct_add, hf f]; linarith [shape_le f]
  unfold Data.logLik Data.failures
  rcases hr with ⟨k, ⟨f, hk⟩, h⟩ | ⟨m, h⟩
  · refine add_lt_add_of_lt_of_le (Finset.sum_lt_sum (fun f _ => fail_le f) ⟨f, by simp, ?_⟩)
      (Finset.sum_le_sum fun g _ => psi_le g)
    rw [dotProduct_add, hf f]
    have : d.logShape φ f < d.logShape (φ + v) f := by
      unfold Data.logShape; rw [hk]
      exact log_lt_log (hφ k ⟨f, hk⟩) (by simpa using h)
    linarith
  · refine add_lt_add_of_le_of_lt (Finset.sum_le_sum fun f _ => fail_le f)
      (Finset.sum_lt_sum (fun g _ => psi_le g) ⟨d.group m, by simp, ?_⟩)
    refine hμ.psi_lt _ (hazard_pos_of_atom d _ m) (Finset.sum_lt_sum (fun m _ => atom_le m) ⟨m, by simp, ?_⟩)
    unfold Data.atom; rw [dotProduct_add]; exact exp_lt_exp.mpr (by linarith)

#print axioms frailty_none_if_separated

end Surpyval.FrailtyNone
