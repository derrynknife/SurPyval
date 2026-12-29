import SurpyvalProofs.TruncatedRegressionsEnough

/-!
# Zero-inflated regressions

Theorem 9 of `docs/proofs/truncated_regressions.rst`. A share `f₀` of the units fails at the age 0, the rest have a law of the page. Each row says whether its unit failed at 0.
-/

open Real Set

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

/-- A sum of concave functions is concave. -/
lemma sum_concave {τ E : Type*} [AddCommMonoid E] [Module ℝ E] {M : Set E} (hM : Convex ℝ M) (S : Finset τ) {f : τ → E → ℝ} (hf : ∀ i ∈ S, ConcaveOn ℝ M (f i)) :
    ConcaveOn ℝ M fun α => ∑ i ∈ S, f i α := by
  refine ⟨hM, fun a ha b hb s t hs ht hst => ?_⟩
  simp only [smul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i hi => by simpa using (hf i hi).2 ha hb hs ht hst

section zeros
variable {κ ι : Type*} [Fintype κ] [Fintype ι] {p q : ℕ} {rows : ι → LineRow} {x : ι → Fin p → ℝ} {u : κ → Fin q → ℝ} {v : ι → Fin q → ℝ} {m : κ → ℝ} {F g ψ F₀ g₀ ψ₀ : ℝ → ℝ}

/-- The chance, or the density, of what is known of a unit that did not fail at 0, had it no window. -/
noncomputable def seenChance (F g : ℝ → ℝ) (row : LineRow) (μ b : ℝ) : ℝ :=
  match row.seen with
  | .at y => b * g (μ + b * y)
  | .within A B => chanceIn F μ b A B

/-- The chance to be in the data: 1 for a unit watched from the start, whatever its age, 0 included; and that of its window for one that entered later, which cannot have failed at 0. -/
noncomputable def inData (F : ℝ → ℝ) (f₀ : ℝ) (row : LineRow) (μ b : ℝ) : ℝ := by
  classical exact if row.l = ⊥ then 1 else (1 - f₀) * chanceIn F μ b row.l row.r

/-- The log-likelihood. The units `κ` failed at 0, and `u` are their covariates for the share, `m` their weights. The units `ι` did not; `v` are their covariates for the share and `x` those for
the age. `F₀` is the link: the share at the predictor `w` is `F₀ w`. -/
noncomputable def zeroLik (F g F₀ : ℝ → ℝ) (m : κ → ℝ) (u : κ → Fin q → ℝ) (rows : ι → LineRow) (v : ι → Fin q → ℝ) (x : ι → Fin p → ℝ) (α : Fin q → ℝ) (θ : (Fin p → ℝ) × ℝ) : ℝ :=
  ∑ j, m j * log (F₀ (u j ⬝ᵥ α)) +
    ∑ i, (rows i).n * log ((1 - F₀ (v i ⬝ᵥ α)) * seenChance F g (rows i) (x i ⬝ᵥ θ.1) θ.2 / inData F (F₀ (v i ⬝ᵥ α)) (rows i) (x i ⬝ᵥ θ.1) θ.2)

/-- The log-likelihood of the binary regression of "failed at 0", on the units that did not enter late. -/
noncomputable def binaryLik (F₀ : ℝ → ℝ) (m : κ → ℝ) (u : κ → Fin q → ℝ) (rows : ι → LineRow) (v : ι → Fin q → ℝ) (α : Fin q → ℝ) : ℝ := by
  classical exact ∑ j, m j * log (F₀ (u j ⬝ᵥ α)) + ∑ i, if (rows i).l = ⊥ then (rows i).n * log (1 - F₀ (v i ⬝ᵥ α)) else 0

variable (h : LogConcaveLaw F g ψ) (h₀ : LogConcaveLaw F₀ g₀ ψ₀) (hr : ∀ i, (rows i).Legal) (hw : ∀ i, (rows i).l = ⊥ → (rows i).r = ⊤)
include h h₀ hr hw

/-- **Theorem 9** of truncated_regressions.rst: the log-likelihood is a sum of two, with no parameter in common. -/
theorem zero_splits (α : Fin q → ℝ) {θ : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) :
    zeroLik F g F₀ m u rows v x α θ = binaryLik F₀ m u rows v α + lawLik F g rows x θ := by
  classical
  rw [zeroLik, binaryLik, lawLik, add_assoc, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have k : 0 < 1 - F₀ (v i ⬝ᵥ α) := sub_pos.2 (h₀.F_lt_one _)
  have s : 0 < seenChance F g (rows i) (x i ⬝ᵥ θ.1) θ.2 := by
    have a := hr i
    unfold seenChance LineRow.Legal at *
    cases e : (rows i).seen with
    | «at» y => exact mul_pos hθ (h.pos _)
    | within A B => rw [e] at a; exact chanceIn_pos h hθ a.2.2.1
  have t : rowTerm F g (rows i) (x i ⬝ᵥ θ.1) θ.2 = log (seenChance F g (rows i) (x i ⬝ᵥ θ.1) θ.2) - log (chanceIn F (x i ⬝ᵥ θ.1) θ.2 (rows i).l (rows i).r) := by
    unfold rowTerm seenChance; cases (rows i).seen <;> rfl
  have lr : (rows i).l < (rows i).r := by
    have a := hr i
    unfold LineRow.Legal at a
    cases e : (rows i).seen with
    | «at» y => rw [e] at a; exact a.2.1.trans_le a.2.2
    | within A B => rw [e] at a; exact a.2.1.trans_lt (a.2.2.1.trans_le a.2.2.2)
  have w := chanceIn_pos (μ := x i ⬝ᵥ θ.1) h hθ lr
  unfold inData
  by_cases e : (rows i).l = ⊥
  · rw [ite_eq_left e, ite_eq_left e, div_one, log_mul k.ne' s.ne', t, e, hw i e]
    simp [chanceIn]; ring
  · rw [ite_eq_right e, ite_eq_right e, mul_div_mul_left _ _ k.ne', log_div s.ne' w.ne', t, zero_add]

/-- **Theorem 9**: there is a best answer exactly if both parts have one; and a fit is short of the best by the sum of what each part is short of its own. -/
theorem zero_best_iff : (∃ α θ, 0 < θ.2 ∧ ∀ α' (θ' : (Fin p → ℝ) × ℝ), 0 < θ'.2 → zeroLik F g F₀ m u rows v x α' θ' ≤ zeroLik F g F₀ m u rows v x α θ) ↔
      (∃ α, ∀ α', binaryLik F₀ m u rows v α' ≤ binaryLik F₀ m u rows v α) ∧ ∃ θ, IsBest F g rows x θ := by
  constructor
  · rintro ⟨α, θ, hθ, best⟩
    refine ⟨⟨α, fun α' => ?_⟩, θ, hθ, fun θ' h' => ?_⟩
    · have := best α' θ hθ
      rw [zero_splits h h₀ hr hw _ hθ, zero_splits h h₀ hr hw _ hθ] at this; linarith
    · have := best α θ' h'
      rw [zero_splits h h₀ hr hw _ hθ, zero_splits h h₀ hr hw _ h'] at this; linarith
  · rintro ⟨⟨α, a⟩, θ, hθ, b⟩
    refine ⟨α, θ, hθ, fun α' θ' h' => ?_⟩
    rw [zero_splits h h₀ hr hw _ hθ, zero_splits h h₀ hr hw _ h']
    exact add_le_add (a α') (b θ' h')

theorem zero_short_by {α αb : Fin q → ℝ} {θ θb : (Fin p → ℝ) × ℝ} (hθ : 0 < θ.2) (hb : 0 < θb.2) :
    zeroLik F g F₀ m u rows v x αb θb - zeroLik F g F₀ m u rows v x α θ =
      (binaryLik F₀ m u rows v αb - binaryLik F₀ m u rows v α) + (lawLik F g rows x θb - lawLik F g rows x θ) := by
  rw [zero_splits h h₀ hr hw _ hθ, zero_splits h h₀ hr hw _ hb]; ring

omit h hw in
/-- **Theorem 9**: the binary part is concave, for any link that is the distribution function of a law with a log-concave density: the logit (`logisF`), the probit (`normF`) and the complementary
log-log (`smallF`). -/
theorem binary_concave (hm : ∀ j, 0 ≤ m j) : ConcaveOn ℝ univ (binaryLik F₀ m u rows v) := by
  classical
  have lin : ∀ (w : Fin q → ℝ) {f : ℝ → ℝ}, ConcaveOn ℝ univ f → ∀ {c : ℝ}, 0 ≤ c → ConcaveOn ℝ univ fun α : Fin q → ℝ => c * f (w ⬝ᵥ α) := fun w f hf c hc => by
    have := (hf.comp_linearMap (dotProductBilin ℝ ℝ w)).smul hc
    simpa [Function.comp_def] using this
  have a := sum_concave convex_univ Finset.univ (f := fun j α => m j * log (F₀ (u j ⬝ᵥ α))) fun j _ => lin _ h₀.log_below_concave (hm j)
  have b := sum_concave convex_univ Finset.univ (f := fun i α => if (rows i).l = ⊥ then (rows i).n * log (1 - F₀ (v i ⬝ᵥ α)) else 0) fun i _ => by
    by_cases e : (rows i).l = ⊥
    · simp only [ite_eq_left e]; exact lin _ h₀.log_above_concave (hr i).1.le
    · simp only [ite_eq_right e]; exact concaveOn_const _ convex_univ
  have := a.add b
  unfold binaryLik
  convert this using 1

end zeros

#print axioms zero_splits
#print axioms zero_best_iff
#print axioms binary_concave

end Surpyval.TruncatedRegressions
