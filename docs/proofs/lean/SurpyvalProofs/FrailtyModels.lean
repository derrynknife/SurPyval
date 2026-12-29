import SurpyvalProofs.FrailtyLevels
import SurpyvalProofs.FrailtyCoxFit

/-!
# Shared frailty: the models as data of the general form

What `docs/proofs/frailty.rst` says under "The likelihood": the Weibull, the Exponential, several
causes, and Cox with Breslow's ties are of the form `Data`, so its theorems are about them. And that with
Breslow's ties the likelihood with the best jumps put in is the criterion of Theorem 11.
-/

open Real Set Filter Topology MeasureTheory
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyLevels Surpyval.FrailtyCox
  Surpyval.FrailtyCoxFit

namespace Surpyval.FrailtyModels

set_option linter.unusedSectionVars false

/-- Units watched from the start: the age `x`, the covariates `z` and the group of each; `at f` is the
unit of the failure `f` and `cause f` its cause. One cause is `C = Unit`. -/
structure Units (υ γ F C p : Type*) where
  x : υ → ℝ
  z : υ → p → ℝ
  group : υ → γ
  «at» : F → υ
  cause : F → C

variable {υ γ F C p : Type*} [Fintype υ] [Fintype γ] [Fintype F] [Fintype C] [Fintype p]
  [DecidableEq γ] [DecidableEq C] [DecidableEq υ] (u : Units υ γ F C p)

/-! ## Weibull causes -/

/-- The coordinates of a Weibull cause: the level `a = -b log α`, the shape `b`, the coefficients. -/
abbrev WeibullCoords (C p : Type*) := C × (Bool ⊕ p)

/-- The parameters `φ` of scales `α`, shapes `b` and coefficients `β`. -/
noncomputable def weibullPoint (α b : C → ℝ) (β : C → p → ℝ) : WeibullCoords C p → ℝ
  | (c, .inl false) => -(b c * log (α c))
  | (c, .inl true) => b c
  | (c, .inr j) => β c j

/-- Weibull causes as `Data`: a unit is one atom for each cause, `y = (1, log x, z)`. -/
noncomputable def Units.weibull : Data (WeibullCoords C p) (υ × C) γ F where
  y m k := if k.1 = m.2 then Sum.elim (fun s => if s then log (u.x m.1) else 1) (u.z m.1) k.2 else 0
  o _ := 0
  group m := u.group m.1
  «at» f := (u.at f, u.cause f)
  shape f := some (u.cause f, .inl true)

lemma weibull_dot (φ : WeibullCoords C p → ℝ) (i : υ) (c : C) :
    u.weibull.y (i, c) ⬝ᵥ φ = φ (c, .inl false) + φ (c, .inl true) * log (u.x i) +
      ∑ j, u.z i j * φ (c, .inr j) := by
  unfold dotProduct Units.weibull
  rw [Fintype.sum_prod_type, Finset.sum_eq_single c (fun c' _ h => by simp [h]) (by simp)]
  simp [Fintype.sum_sum_type]; ring

/-- An atom's hazard is `(x / α) ^ b exp (z ⬝ᵥ β)`. -/
theorem weibull_atom {α b : C → ℝ} (hα : ∀ c, 0 < α c) (β : C → p → ℝ) (i : υ) (hx : 0 < u.x i) (c : C) :
    u.weibull.atom (weibullPoint α b β) (i, c) = (u.x i / α c) ^ b c * exp (u.z i ⬝ᵥ β c) := by
  unfold Data.atom
  rw [weibull_dot, rpow_def_of_pos (div_pos hx (hα c)), log_div hx.ne' (hα c).ne', ← exp_add]
  congr 1
  simp only [weibullPoint, dotProduct, Units.weibull]; ring

/-- What a failure adds is the log of its hazard `b / α (x / α) ^ (b - 1) exp (z ⬝ᵥ β)`, plus `log x`,
which no parameter is in. -/
theorem weibull_failure {α b : C → ℝ} (hα : ∀ c, 0 < α c) (hb : ∀ c, 0 < b c) (β : C → p → ℝ) (f : F)
    (hx : 0 < u.x (u.at f)) :
    u.weibull.y (u.weibull.at f) ⬝ᵥ weibullPoint α b β + u.weibull.logShape (weibullPoint α b β) f =
      log (b (u.cause f) / α (u.cause f) * (u.x (u.at f) / α (u.cause f)) ^ (b (u.cause f) - 1) *
        exp (u.z (u.at f) ⬝ᵥ β (u.cause f))) + log (u.x (u.at f)) := by
  set c := u.cause f
  have h1 := hα c
  have h2 := hb c
  have h3 : 0 < u.x (u.at f) / α c := div_pos hx h1
  rw [show u.weibull.at f = (u.at f, c) from rfl, weibull_dot,
    show u.weibull.logShape (weibullPoint α b β) f = log (b c) from rfl,
    log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) (by positivity), log_exp, log_rpow h3,
    log_div h2.ne' h1.ne', log_div hx.ne' h1.ne']
  simp only [weibullPoint, dotProduct]; ring

/-- The range is that every shape is above 0, for the causes that some unit failed from. -/
theorem weibull_range {α b : C → ℝ} (β : C → p → ℝ) :
    weibullPoint α b β ∈ u.weibull.range ↔ ∀ f, 0 < b (u.cause f) := by
  constructor
  · intro h f; exact h (u.cause f, .inl true) ⟨f, rfl⟩
  · rintro h k ⟨f, hf⟩
    have : k = (u.cause f, .inl true) := (Option.some.inj hf).symm
    rw [this]; exact h f

/-- The levels of the causes, moved together, are a level of the data. -/
theorem weibull_level : IsLevel u.weibull fun k => k.2.elim (fun s => if s then (0 : ℝ) else 1) fun _ => 0 := by
  refine ⟨fun m => ?_, ?_⟩
  · obtain ⟨i, c⟩ := m
    rw [weibull_dot]; simp
  · rintro k ⟨f, hf⟩
    have : k = (u.cause f, .inl true) := (Option.some.inj hf).symm
    rw [this]; simp

/-! ## Exponential causes -/

/-- Exponential causes as `Data`: `y = (1, z)`, and `log x` is in `o`. There is no shape. -/
noncomputable def Units.exponential : Data (C × Option p) (υ × C) γ F where
  y m k := if k.1 = m.2 then k.2.elim 1 (u.z m.1) else 0
  o m := log (u.x m.1)
  group m := u.group m.1
  «at» f := (u.at f, u.cause f)
  shape _ := none

lemma exponential_dot (φ : C × Option p → ℝ) (i : υ) (c : C) :
    u.exponential.y (i, c) ⬝ᵥ φ = φ (c, none) + ∑ j, u.z i j * φ (c, some j) := by
  unfold dotProduct Units.exponential
  rw [Fintype.sum_prod_type, Finset.sum_eq_single c (fun c' _ h => by simp [h]) (by simp)]
  simp [Fintype.sum_option]

/-- An atom's hazard is `rate x exp (z ⬝ᵥ β)`, with the log of the rate as the level. -/
theorem exponential_atom (φ : C × Option p → ℝ) (i : υ) (hx : 0 < u.x i) (c : C) :
    u.exponential.atom φ (i, c) = exp (φ (c, none)) * u.x i * exp (u.z i ⬝ᵥ fun j => φ (c, some j)) := by
  unfold Data.atom
  rw [exponential_dot, show u.exponential.o (i, c) = log (u.x i) from rfl, exp_add, exp_log hx, exp_add]
  simp only [dotProduct]; ring

theorem exponential_level : IsLevel u.exponential fun k => k.2.elim (1 : ℝ) fun _ => 0 := by
  refine ⟨fun m => ?_, ?_⟩
  · obtain ⟨i, c⟩ := m
    rw [exponential_dot]; simp
  · rintro k ⟨f, hf⟩; simp [Units.exponential] at hf

/-- Without a shape no direction is gathering, as the page says of the Exponential. -/
theorem exponential_none_gathers (v : C × Option p → ℝ) : ¬ u.exponential.Gathers v := by
  rintro ⟨-, ⟨k, ⟨f, hf⟩, -⟩, -⟩; simp [Units.exponential] at hf

/-! ## Cox with Breslow's ties -/

variable {τ χ : Type*} [Fintype τ] [DecidableEq τ] [Fintype χ] (d : Cox υ τ γ χ)

/-- Cox with Breslow's ties as `Data`: the parameters are the logs of the jumps and the coefficients, and
a unit is an atom at each failure time at which it was at risk. -/
noncomputable def breslowData : Data (τ ⊕ χ) (Σ t, {i // i ∈ d.risk t}) γ (Σ t, {i // i ∈ d.failed t}) where
  y m := Sum.elim (Pi.single m.1 1) (d.z m.2)
  o _ := 0
  group m := d.group m.2
  «at» f := ⟨f.1, f.2, d.sub _ f.2.2⟩
  shape _ := none

lemma breslow_dot (φ : τ ⊕ χ → ℝ) (m : Σ t, {i // i ∈ d.risk t}) :
    (breslowData d).y m ⬝ᵥ φ = φ (.inl m.1) + d.z m.2 ⬝ᵥ fun j => φ (.inr j) := by
  unfold dotProduct breslowData
  rw [Fintype.sum_sum_type]
  simp [Pi.single_apply]

/-- The levels of all jumps, moved together, are a level of the data. -/
theorem breslow_level : IsLevel (breslowData d) (Sum.elim (fun _ => (1 : ℝ)) fun _ => 0) := by
  refine ⟨fun m => ?_, ?_⟩
  · rw [breslow_dot]; simp [dotProduct]
  · rintro k ⟨f, hf⟩; simp [breslowData] at hf

/-- Without a shape no direction is gathering, for Cox too. -/
theorem breslow_none_gathers (v : τ ⊕ χ → ℝ) : ¬ (breslowData d).Gathers v := by
  rintro ⟨-, ⟨k, ⟨f, hf⟩, -⟩, -⟩; simp [breslowData] at hf

/-- The direction of the page separates the data if and only if its combination of the covariates
separates: "what the Cox fit without a frailty is refused for". -/
theorem breslow_separates_iff :
    (∃ v, (breslowData d).Separates v) ↔ ∃ v, d.Separates v := by
  constructor
  · rintro ⟨v, h1, h2, -, h4⟩
    have f1 (t : τ) (f : υ) (hf : f ∈ d.failed t) : v (.inl t) + d.z f ⬝ᵥ (fun j => v (.inr j)) = 0 := by
      have := h1 ⟨t, f, hf⟩
      rwa [breslow_dot] at this
    have f2 (t : τ) (i : υ) (hi : i ∈ d.risk t) : v (.inl t) + d.z i ⬝ᵥ (fun j => v (.inr j)) ≤ 0 := by
      have := h2 ⟨t, i, hi⟩
      rwa [breslow_dot] at this
    refine ⟨fun j => v (.inr j), fun t f hf i hi => by linarith [f1 t f hf, f2 t i hi], ?_⟩
    rcases h4 with ⟨k, ⟨f, hf⟩, -⟩ | ⟨⟨t, i, hi⟩, h⟩
    · simp [breslowData] at hf
    · rw [breslow_dot] at h
      obtain ⟨f, hf⟩ := d.some_failed t
      have h : v (.inl t) + d.z i ⬝ᵥ (fun j => v (.inr j)) < 0 := h
      exact ⟨t, f, hf, i, hi, by linarith [f1 t f hf]⟩
  · rintro ⟨v, h1, t₀, f₀, hf₀, i₀, hi₀, hlt⟩
    choose f hf using d.some_failed
    have e (t : τ) (f' : υ) (hf' : f' ∈ d.failed t) : d.z f' ⬝ᵥ v = d.z (f t) ⬝ᵥ v :=
      le_antisymm (h1 t _ (hf t) _ (d.sub t hf')) (h1 t _ hf' _ (d.sub t (hf t)))
    refine ⟨Sum.elim (fun t => -(d.z (f t) ⬝ᵥ v)) v, fun q => ?_, fun m => ?_, ?_, Or.inr ⟨⟨t₀, i₀, hi₀⟩, ?_⟩⟩
    · rw [breslow_dot]
      show -(d.z (f q.1) ⬝ᵥ v) + d.z q.2 ⬝ᵥ v = 0
      rw [e q.1 q.2 q.2.2]; ring
    · rw [breslow_dot]
      show -(d.z (f m.1) ⬝ᵥ v) + d.z m.2 ⬝ᵥ v ≤ 0
      linarith [h1 m.1 _ (hf m.1) m.2 m.2.2]
    · rintro k ⟨q, hq⟩; simp [breslowData] at hq
    · rw [breslow_dot]
      show -(d.z (f t₀) ⬝ᵥ v) + d.z i₀ ⬝ᵥ v < 0
      rw [← e t₀ f₀ hf₀]; linarith

lemma breslow_count (g : γ) : (breslowData d).count g = d.count g := by
  unfold Data.count Cox.count
  rw [Finset.card_filter, Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Finset.card_filter, ← Finset.sum_coe_sort (d.failed t)]
  rfl

/-- The sum over the atoms of a group, by failure times. -/
lemma breslow_hazard_weighted (φ : τ ⊕ χ → ℝ) (ω : γ → ℝ) :
    ∑ g, exp (ω g) * (breslowData d).hazard φ g =
      ∑ t, exp (φ (.inl t)) * ∑ i ∈ d.risk t, exp (d.pred (fun j => φ (.inr j)) ω i) := by
  have e1 : ∑ g, exp (ω g) * (breslowData d).hazard φ g =
      ∑ m, exp (ω (d.group m.2)) * (breslowData d).atom φ m := by
    unfold Data.hazard
    simp only [Finset.mul_sum]
    rw [← Finset.sum_fiberwise (s := Finset.univ) (g := fun m : Σ t, {i // i ∈ d.risk t} => (breslowData d).group m)]
    refine Finset.sum_congr rfl fun g _ => Finset.sum_congr rfl fun m hm => ?_
    have : d.group m.2 = g := (Finset.mem_filter.mp hm).2
    rw [this]
  rw [e1, Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_coe_sort (d.risk t)]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold Data.atom
  rw [breslow_dot, ← exp_add, ← exp_add]
  simp only [breslowData, Cox.pred]; ring_nf

/-- What the likelihood leaves out of the criterion: `∑ d_t log d_t - N`. -/
noncomputable def tieConstant : ℝ := ∑ t, ((d.failed t).card * log (d.failed t).card - (d.failed t).card : ℝ)

/-- **With Breslow's ties the two are the same**, as `frailty.rst` says before Theorem 11: at given
effects and jumps the likelihood is at most the criterion, plus a constant. -/
theorem breslow_le (hd : d.ties = .breslow) (φ : τ ⊕ χ → ℝ) {ν : ℝ} (hν : 0 < ν) :
    ∃ ω : γ → ℝ, (breslowData d).logLik φ (gammaLaw (1 / ν)) ≤
      coxC d ν + coxP d (fun j => φ (.inr j)) ω ν + tieConstant d := by
  set β : χ → ℝ := fun j => φ (.inr j)
  set H := (breslowData d).hazard φ
  have hH (g) : 0 ≤ H g := hazard_nonneg _ φ g
  -- the best effects
  let ω : γ → ℝ := fun g => log ((d.count g + ν) / (ν + H g))
  refine ⟨ω, ?_⟩
  rw [gamma_split_any _ φ hν]
  have a1 (g) : ν * log ν - (((breslowData d).count g : ℕ) + ν) * log (ν + H g) =
      (d.count g + ν) * ω g - (ν + H g) * exp (ω g) + ν * log ν + (d.count g + ν) -
        (d.count g + ν) * log (d.count g + ν) := by
    have h1 : 0 < ν + H g := by linarith [hH g]
    have h2 : (0 : ℝ) < d.count g + ν := by positivity
    rw [breslow_count, exp_log (div_pos h2 h1), show ω g = log (d.count g + ν) - log (ν + H g) from
      log_div h2.ne' h1.ne']
    field_simp; ring
  have a2 : gammaC (breslowData d) ν = ∑ g, log (Gamma (d.count g + ν) / Gamma ν) := by
    unfold gammaC; simp only [breslow_count]
  -- the failures' hazards less the cumulative ones, at each time
  have a3 : (breslowData d).failures φ + ∑ g, d.count g * ω g - ∑ g, exp (ω g) * H g ≤
      d.PL β ω + tieConstant d := by
    rw [breslow_hazard_weighted]
    have f1 : (breslowData d).failures φ + ∑ g, d.count g * ω g =
        ∑ t, ((d.failed t).card * φ (.inl t) + ∑ i ∈ d.failed t, d.pred β ω i) := by
      have c : ∑ g, (d.count g : ℝ) * ω g = ∑ t, ∑ i ∈ d.failed t, ω (d.group i) := by
        unfold Cox.count
        push_cast
        simp only [Finset.sum_mul]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [← Finset.sum_fiberwise (s := d.failed t) (g := d.group)]
        refine Finset.sum_congr rfl fun g _ => ?_
        rw [Finset.sum_congr rfl (g := fun _ => ω g) fun i hi => by rw [(Finset.mem_filter.mp hi).2]]
        simp
      have b : (breslowData d).failures φ = ∑ t, ∑ i ∈ d.failed t, (φ (.inl t) + d.z i ⬝ᵥ β) := by
        unfold Data.failures
        rw [Fintype.sum_sigma]
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [← Finset.sum_coe_sort (d.failed t)]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [breslow_dot]; simp [breslowData, Data.logShape, β]
      rw [b, c, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [Finset.sum_add_distrib]
      simp only [Cox.pred, Finset.sum_add_distrib]; simp; ring
    rw [f1]
    unfold Cox.PL Cox.partialLik tieConstant
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun t _ => ?_
    have hc : (0 : ℝ) < (d.failed t).card := by exact_mod_cast card_pos d t
    set T := ∑ i ∈ d.risk t, exp (d.pred β ω i)
    have hT : 0 < T := Finset.sum_pos (fun i _ => exp_pos _) (risk_nonempty d t)
    have den (j : ℕ) : d.denom (d.pred β ω) t j = T := by
      unfold Cox.denom Cox.weight Cox.left; rw [hd]; simp [T]
    unfold Cox.term
    simp only [den, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    -- `d log h - h T` is highest at `h = d / T`
    have := log_le_sub_one_of_pos (show 0 < exp (φ (.inl t)) * T / (d.failed t).card by positivity)
    rw [log_div (by positivity) hc.ne', log_mul (exp_pos _).ne' hT.ne', log_exp] at this
    have h2 := mul_le_mul_of_nonneg_left this hc.le
    have h3 : ((d.failed t).card : ℝ) * (exp (φ (.inl t)) * T / (d.failed t).card - 1) =
        exp (φ (.inl t)) * T - (d.failed t).card := by field_simp
    rw [h3] at h2
    linarith
  have s := Finset.sum_congr rfl fun g (_ : g ∈ Finset.univ) => a1 g
  unfold gammaP' coxC coxP cD pen
  rw [a2]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, add_mul, Finset.sum_mul, Finset.mul_sum,
    mul_sub, mul_one] at a3 s ⊢
  have m1 : ∑ g, H g * exp (ω g) = ∑ g, exp (ω g) * H g := Finset.sum_congr rfl fun g _ => mul_comm _ _
  rw [m1] at s
  linarith

/-- And it is reached: for every `(β, ω)` there are jumps with which the likelihood is at least the
criterion, plus the constant. So the two have the same largest value at each variance. -/
theorem breslow_ge (hd : d.ties = .breslow) (β : χ → ℝ) (ω : γ → ℝ) {ν : ℝ} (hν : 0 < ν) :
    ∃ φ : τ ⊕ χ → ℝ, (∀ j, φ (.inr j) = β j) ∧
      coxC d ν + coxP d β ω ν + tieConstant d ≤ (breslowData d).logLik φ (gammaLaw (1 / ν)) := by
  let T : τ → ℝ := fun t => ∑ i ∈ d.risk t, exp (d.pred β ω i)
  have hT (t) : 0 < T t := Finset.sum_pos (fun i _ => exp_pos _) (risk_nonempty d t)
  let φ : τ ⊕ χ → ℝ := Sum.elim (fun t => log ((d.failed t).card / T t)) β
  refine ⟨φ, fun j => rfl, ?_⟩
  set H := (breslowData d).hazard φ
  have hH (g) : 0 ≤ H g := hazard_nonneg _ φ g
  rw [gamma_split_any _ φ hν]
  have a1 (g) : (d.count g + ν) * ω g - (ν + H g) * exp (ω g) + ν * log ν + (d.count g + ν) -
        (d.count g + ν) * log (d.count g + ν) ≤
      ν * log ν - (((breslowData d).count g : ℕ) + ν) * log (ν + H g) := by
    have h1 : 0 < ν + H g := by linarith [hH g]
    have h2 : (0 : ℝ) < d.count g + ν := by positivity
    rw [breslow_count]
    have := log_le_sub_one_of_pos (show 0 < (ν + H g) * exp (ω g) / (d.count g + ν) by positivity)
    rw [log_div (by positivity) h2.ne', log_mul h1.ne' (exp_pos _).ne', log_exp] at this
    have h3 := mul_le_mul_of_nonneg_left this h2.le
    have h4 : (d.count g + ν) * ((ν + H g) * exp (ω g) / (d.count g + ν) - 1) =
        (ν + H g) * exp (ω g) - (d.count g + ν) := by field_simp
    rw [h4] at h3
    linarith
  have a2 : gammaC (breslowData d) ν = ∑ g, log (Gamma (d.count g + ν) / Gamma ν) := by
    unfold gammaC; simp only [breslow_count]
  have a3 : d.PL β ω + tieConstant d =
      (breslowData d).failures φ + ∑ g, d.count g * ω g - ∑ g, exp (ω g) * H g := by
    rw [breslow_hazard_weighted]
    have c : ∑ g, (d.count g : ℝ) * ω g = ∑ t, ∑ i ∈ d.failed t, ω (d.group i) := by
      unfold Cox.count
      push_cast
      simp only [Finset.sum_mul]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [← Finset.sum_fiberwise (s := d.failed t) (g := d.group)]
      refine Finset.sum_congr rfl fun g _ => ?_
      rw [Finset.sum_congr rfl (g := fun _ => ω g) fun i hi => by rw [(Finset.mem_filter.mp hi).2]]
      simp
    have b : (breslowData d).failures φ = ∑ t, ∑ i ∈ d.failed t, (φ (.inl t) + d.z i ⬝ᵥ β) := by
      unfold Data.failures
      rw [Fintype.sum_sigma]
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [← Finset.sum_coe_sort (d.failed t)]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [breslow_dot]; simp [breslowData, Data.logShape, φ]
    rw [b, c, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    unfold Cox.PL Cox.partialLik tieConstant
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    have hc : (0 : ℝ) < (d.failed t).card := by exact_mod_cast card_pos d t
    have den (j : ℕ) : d.denom (d.pred β ω) t j = T t := by
      unfold Cox.denom Cox.weight Cox.left; rw [hd]; simp [T]
    unfold Cox.term
    simp only [den, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    have e1 : exp (φ (.inl t)) * ∑ i ∈ d.risk t, exp (d.pred (fun j => φ (.inr j)) ω i) = (d.failed t).card := by
      show exp (log ((d.failed t).card / T t)) * T t = _
      rw [exp_log (div_pos hc (hT t))]
      have := hT t; field_simp
    have e2 : φ (.inl t) = log (d.failed t).card - log (T t) := log_div hc.ne' (hT t).ne'
    rw [e1, Finset.sum_add_distrib, e2]
    simp only [Cox.pred, Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]; ring
  have s := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => a1 g
  unfold gammaP' coxC coxP cD pen
  rw [a2]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, add_mul, Finset.sum_mul, Finset.mul_sum,
    mul_sub, mul_one] at a3 s ⊢
  have m1 : ∑ g, H g * exp (ω g) = ∑ g, exp (ω g) * H g := Finset.sum_congr rfl fun g _ => mul_comm _ _
  rw [m1] at s
  linarith

#print axioms weibull_atom
#print axioms weibull_failure
#print axioms weibull_level
#print axioms exponential_atom
#print axioms exponential_level
#print axioms breslow_separates_iff
#print axioms breslow_level
#print axioms breslow_le
#print axioms breslow_ge

end Surpyval.FrailtyModels
