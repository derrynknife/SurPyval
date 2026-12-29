import SurpyvalProofs.FrailtyEnd
import SurpyvalProofs.FrailtyDerivative

/-!
# Recurrent events with a frailty: baselines of jumps, and pooled rates

Theorem 15 of `recurrent_frailty.rst` (`RecurrentCoxFrailty`) and Theorem 10 (`pooled_rate` for
rates). In both the integrated intensity of a cluster is a finite sum of exponentials of linear
functions, so that the theorems on `FrailtyDefinitions.Data` hold, without a shape and with any
number of events in a cluster.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyFinite

/-- What `(φ, θ)` has to be to be a best answer: `φ` in the range, `θ ≥ 0`, and nothing higher. -/
def IsBest {Φ : Type*} (R : Set Φ) (L : Φ → ℝ → ℝ) (φ : Φ) (θ : ℝ) : Prop :=
  φ ∈ R ∧ 0 ≤ θ ∧ ∀ φ' ∈ R, ∀ θ', 0 ≤ θ' → L φ' θ' ≤ L φ θ

/-! ## A baseline of jumps -/

/-- The data of `RecurrentCoxFrailty`. `κ` are the covariates, `ρ` the rows, `J` the jumps, `γ` the
clusters and `F` the events. The row `r` is at risk of the jump `k` with the weight `w r k`: 0 where
it is not at risk, 1 where it is, and `1 - j / m` for the `j`-th of the `m` jumps of Efron's ties
where the row has its event there. The event `f` is of the row `row f` at the jump `jump f`. -/
structure CoxData (κ ρ J γ F : Type*) where
  z : ρ → κ → ℝ
  cluster : ρ → γ
  w : ρ → J → ℝ
  row : F → ρ
  jump : F → J
  w_nonneg : ∀ r k, 0 ≤ w r k
  risk : ∀ f, 0 < w (row f) (jump f)

variable {κ ρ J γ F : Type*} [Fintype κ] [Fintype ρ] [Fintype J] [Fintype γ] [Fintype F]
  [DecidableEq γ] [DecidableEq J]

namespace CoxData

variable (d : CoxData κ ρ J γ F)

/-- `w ⬝ φ` for the row `r` and the jump `k`, with `φ` the logs of the jumps and the coefficients. -/
def lin (φ : J ⊕ κ → ℝ) (r : ρ) (k : J) : ℝ := φ (Sum.inl k) + d.z r ⬝ᵥ fun i => φ (Sum.inr i)

/-- The integrated intensity of a cluster at a frailty of 1. -/
noncomputable def area (φ : J ⊕ κ → ℝ) (g : γ) : ℝ :=
  ∑ r with d.cluster r = g, ∑ k, d.w r k * exp (d.lin φ r k)

/-- The number of events of a cluster. -/
def count (g : γ) : ℕ := (Finset.univ.filter fun f : F => d.cluster (d.row f) = g).card

/-- The log-likelihood where the frailty has the law `μ`. -/
noncomputable def logLik (φ : J ⊕ κ → ℝ) (μ : Measure ℝ) : ℝ :=
  ∑ f, d.lin φ (d.row f) (d.jump f) + ∑ g, psi μ (d.count g) (d.area φ g)

/-- Two points that give every row at risk the same intensity are the same. -/
def Spans : Prop := ∀ x : J ⊕ κ → ℝ, (∀ r k, 0 < d.w r k → d.lin x r k = 0) → x = 0

/-- A direction: 0 at every event, and at most 0 wherever a row is at risk. -/
def Direction (x : J ⊕ κ → ℝ) : Prop :=
  x ≠ 0 ∧ (∀ f, d.lin x (d.row f) (d.jump f) = 0) ∧ ∀ r k, 0 < d.w r k → d.lin x r k ≤ 0

/-- The same data as atoms: the pairs of a row and a jump it is at risk of. -/
noncomputable def atoms : Data (J ⊕ κ) {p : ρ × J // 0 < d.w p.1 p.2} γ F where
  y p := Sum.elim (Pi.single p.1.2 1) (d.z p.1.1)
  o p := log (d.w p.1.1 p.1.2)
  group p := d.cluster p.1.1
  «at» f := ⟨(d.row f, d.jump f), d.risk f⟩
  shape _ := none

end CoxData

variable (d : CoxData κ ρ J γ F)

lemma atoms_dot (p : {p : ρ × J // 0 < d.w p.1 p.2}) (φ : J ⊕ κ → ℝ) :
    d.atoms.y p ⬝ᵥ φ = d.lin φ p.1.1 p.1.2 := by
  simp [CoxData.atoms, CoxData.lin, dotProduct, Fintype.sum_sum_type, Pi.single_apply]

lemma atoms_hazard (φ : J ⊕ κ → ℝ) (g : γ) : d.atoms.hazard φ g = d.area φ g := by
  unfold Data.hazard Data.atom CoxData.area
  rw [Finset.sum_filter, Finset.sum_filter]
  have h1 : ∀ r, (if d.cluster r = g then ∑ k, d.w r k * exp (d.lin φ r k) else 0) =
      ∑ k, if d.cluster r = g then d.w r k * exp (d.lin φ r k) else 0 := fun r => by
    split_ifs <;> simp
  simp only [h1]
  rw [← Fintype.sum_prod_type' (f := fun r k => if d.cluster r = g then d.w r k * exp (d.lin φ r k) else 0)]
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ (fun p hp => ?_) fun p => ?_
  · have h0 : d.w p.1 p.2 = 0 := by
      by_contra h
      exact hp ⟨⟨p, lt_of_le_of_ne (d.w_nonneg _ _) (Ne.symm h)⟩, rfl⟩
    simp [h0]
  · rw [atoms_dot]
    change (if d.cluster p.1.1 = g then exp (_ + log (d.w p.1.1 p.1.2)) else 0) = _
    rw [exp_add, exp_log p.2, mul_comm]

lemma atoms_logLik (φ : J ⊕ κ → ℝ) (μ : Measure ℝ) : d.atoms.logLik φ μ = d.logLik φ μ := by
  have h1 : d.atoms.failures φ = ∑ f, d.lin φ (d.row f) (d.jump f) := by
    unfold Data.failures
    refine Finset.sum_congr rfl fun f _ => ?_
    rw [atoms_dot]
    simp [Data.logShape, CoxData.atoms]
  have h2 : ∀ g, d.atoms.count g = d.count g := fun g => rfl
  unfold Data.logLik CoxData.logLik
  simp only [h1, h2, atoms_hazard]

lemma atoms_range : d.atoms.range = univ := by
  ext φ; simp [Data.range, Data.IsShape, CoxData.atoms]

lemma atoms_spans (hs : d.Spans) : d.atoms.Spans := fun x hx =>
  hs x fun r k h => by rw [← atoms_dot d ⟨(r, k), h⟩]; exact hx _

lemma atoms_gathers (v : J ⊕ κ → ℝ) : ¬ d.atoms.Gathers v := by
  rintro ⟨-, ⟨k, ⟨f, hf⟩, -⟩, -⟩
  simp [CoxData.atoms] at hf

lemma separates_of_direction (hs : d.Spans) {x : J ⊕ κ → ℝ} (hx : d.Direction x) :
    d.atoms.Separates x := by
  obtain ⟨h0, he, hw⟩ := hx
  refine ⟨fun f => by rw [atoms_dot]; exact he f, fun p => by rw [atoms_dot]; exact hw _ _ p.2,
    ?_, Or.inr ?_⟩
  · rintro k ⟨f, hf⟩; simp [CoxData.atoms] at hf
  · by_contra h
    push Not at h
    refine h0 (hs x fun r k hr => le_antisymm (hw r k hr) ?_)
    have := h ⟨(r, k), hr⟩
    rwa [atoms_dot] at this

lemma direction_of_separates {x : J ⊕ κ → ℝ} (hx : d.atoms.Separates x) : d.Direction x := by
  obtain ⟨he, hw, -, h⟩ := hx
  refine ⟨?_, fun f => by rw [← he f, atoms_dot]; rfl,
    fun r k hr => by rw [← atoms_dot d ⟨(r, k), hr⟩]; exact hw _⟩
  rintro rfl
  rcases h with ⟨k, ⟨f, hf⟩, -⟩ | ⟨m, hm⟩
  · simp [CoxData.atoms] at hf
  · simp at hm

/-- **Theorem 1 for `RecurrentCoxFrailty`**, as recurrent_frailty.rst uses it in Theorem 15. Along a
direction there is a higher point at the same law from every point, whatever the law. -/
theorem recurrent_cox_none_if_direction (hs : d.Spans) {x : J ⊕ κ → ℝ} (hx : d.Direction x)
    (φ : J ⊕ κ → ℝ) : ∀ μ, IsFrailty μ → d.logLik φ μ < d.logLik (φ + x) μ := by
  intro μ hμ
  rw [← atoms_logLik, ← atoms_logLik]
  exact (FrailtyNone.frailty_none_if_separated d.atoms (separates_of_direction d hs hx)
    (by rw [atoms_range]; trivial)).2 μ hμ

/-- **Theorem 15, gamma**, of recurrent_frailty.rst. With a baseline of jumps and a gamma frailty
there is a best answer, with a finite variance, if and only if there is no direction. -/
theorem recurrent_cox_gamma_iff [Nonempty F] (hs : d.Spans) :
    (∃ φ θ, IsBest univ (fun φ θ => d.logLik φ (gammaLaw θ)) φ θ) ↔ ∀ x, ¬ d.Direction x := by
  constructor
  · rintro ⟨φ, θ, -, hθ, hb⟩ x hx
    exact absurd (hb (φ + x) trivial θ hθ)
      (not_le.2 (recurrent_cox_none_if_direction d hs hx φ _ (gammaLaw_isFrailty hθ)))
  · intro hn
    obtain ⟨φ, -, θ, hθ, hb⟩ := FrailtyEnd.gamma_best d.atoms (atoms_spans d hs)
      (fun v hv => hn v (direction_of_separates d hv)) (atoms_gathers d)
    refine ⟨φ, θ, trivial, hθ, fun φ' _ θ' hθ' => ?_⟩
    have := hb φ' (by rw [atoms_range]; trivial) θ' hθ'
    rwa [atoms_logLik, atoms_logLik] at this

/-- **Theorem 15, log-normal**, of recurrent_frailty.rst. The same with a log-normal frailty. -/
theorem recurrent_cox_lognormal_iff [Nonempty F] (hs : d.Spans) :
    (∃ φ θ, IsBest univ (fun φ θ => d.logLik φ (lognormalLaw θ)) φ θ) ↔ ∀ x, ¬ d.Direction x := by
  constructor
  · rintro ⟨φ, θ, -, hθ, hb⟩ x hx
    exact absurd (hb (φ + x) trivial θ hθ)
      (not_le.2 (recurrent_cox_none_if_direction d hs hx φ _ (lognormalLaw_isFrailty θ)))
  · intro hn
    obtain ⟨φ, -, θ, hθ, hb⟩ := FrailtyEnd.lognormal_best d.atoms (atoms_spans d hs)
      (fun v hv => hn v (direction_of_separates d hv)) (atoms_gathers d)
    refine ⟨φ, θ, trivial, hθ, fun φ' _ θ' hθ' => ?_⟩
    have := hb φ' (by rw [atoms_range]; trivial) θ' hθ'
    rwa [atoms_logLik, atoms_logLik] at this

/-! ## Pooled rates -/

section rates

variable (x : γ → ℕ) (T : γ → ℝ)

/-- The log-likelihood of `pooled_rate` for rates: source `g` had `x g` events in the time `T g`, the
mean rate is `m`, and `θ` is one over the shape of the population's gamma law. -/
noncomputable def rateLik (m θ : ℝ) : ℝ := ∑ g, (x g * log m + psi (gammaLaw θ) (x g) (m * T g))

/-- The sources as atoms, each event at the atom of its source. -/
noncomputable def sources : Data Unit γ γ (Σ g, Fin (x g)) where
  y _ _ := 1
  o g := log (T g)
  group g := g
  «at» e := e.1
  shape _ := none

variable {x T}

lemma sources_logLik (hT : ∀ g, 0 < T g) (φ : Unit → ℝ) (θ : ℝ) :
    (sources x T).logLik φ (gammaLaw θ) = rateLik x T (exp (φ ())) θ := by
  have hd : ∀ g, (sources x T).y g ⬝ᵥ φ = φ () := fun g => by simp [sources, dotProduct]
  have hh : ∀ g, (sources x T).hazard φ g = exp (φ ()) * T g := fun g => by
    unfold Data.hazard Data.atom
    simp only [hd]
    rw [show (Finset.univ.filter fun m => (sources x T).group m = g) = {g} by
      ext a; rw [Finset.mem_filter, Finset.mem_singleton]; exact and_iff_right (Finset.mem_univ a)]
    simp [sources, exp_add, exp_log (hT g)]
  have hc : ∀ g, (sources x T).count g = x g := fun g => by
    unfold Data.count
    rw [Finset.card_filter, Fintype.sum_sigma, Finset.sum_eq_single g]
    · simp [sources]
    · intro a _ ha; simp [sources, ha]
    · simp
  unfold Data.logLik Data.failures rateLik
  simp only [hd, hh, hc, log_exp]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Fintype.sum_sigma]
  simp [sources, Data.logShape]

/-- **Theorem 10** of recurrent_frailty.rst. In `pooled_rate` for rates there is a best answer, a mean
above 0 and a finite `θ ≥ 0`, if and only if some source had an event. -/
theorem recurrent_rates_iff [Nonempty γ] (hT : ∀ g, 0 < T g) :
    (∃ m θ, IsBest (Ioi 0) (rateLik x T) m θ) ↔ ∃ g, 0 < x g := by
  constructor
  · rintro ⟨m, θ, hm, hθ, hb⟩
    by_contra h
    push Not at h
    have h0 : ∀ g, x g = 0 := fun g => Nat.le_zero.1 (h g)
    have hm : 0 < m := hm
    refine absurd (hb (m / 2) (half_pos hm) θ hθ) (not_le.2 ?_)
    unfold rateLik
    refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun g _ => ?_
    rw [h0]
    have := (gammaLaw_isFrailty hθ).psi_lt 0 (mul_pos (half_pos hm) (hT g))
      (mul_lt_mul_of_pos_right (half_lt_self hm) (hT g))
    simpa using this
  · rintro ⟨g, hg⟩
    have : Nonempty (Σ g, Fin (x g)) := ⟨⟨g, ⟨0, hg⟩⟩⟩
    have hd : ∀ g, ∀ v : Unit → ℝ, (sources x T).y g ⬝ᵥ v = v () := fun g v => by
      simp [sources, dotProduct]
    obtain ⟨φ, -, θ, hθ, hb⟩ := FrailtyEnd.gamma_best (sources x T)
      (fun v hv => by ext u; simpa [hd] using hv g) (fun v hv => by
        obtain ⟨he, -, -, h⟩ := hv
        have h1 := he ⟨g, ⟨0, hg⟩⟩
        rw [hd] at h1
        rcases h with ⟨k, ⟨f, hf⟩, -⟩ | ⟨m, hm⟩
        · simp [sources] at hf
        · rw [hd, h1] at hm; exact lt_irrefl _ hm) (fun v hv => by
        obtain ⟨-, ⟨k, ⟨f, hf⟩, -⟩, -⟩ := hv
        simp [sources] at hf)
    refine ⟨exp (φ ()), θ, exp_pos _, hθ, fun m hm θ' hθ' => ?_⟩
    have := hb (fun _ => log m) (by simp [Data.range, Data.IsShape, sources]) θ' hθ'
    rwa [sources_logLik hT, sources_logLik hT, exp_log hm] at this

end rates

end Surpyval.RecurrentFrailtyFinite

#print axioms Surpyval.RecurrentFrailtyFinite.recurrent_cox_none_if_direction
#print axioms Surpyval.RecurrentFrailtyFinite.recurrent_cox_gamma_iff
#print axioms Surpyval.RecurrentFrailtyFinite.recurrent_cox_lognormal_iff
#print axioms Surpyval.RecurrentFrailtyFinite.recurrent_rates_iff
