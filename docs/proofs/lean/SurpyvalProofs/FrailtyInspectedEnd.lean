import SurpyvalProofs.FrailtyInspectedBest
import SurpyvalProofs.FrailtyEnd
import SurpyvalProofs.FrailtyEnds

/-!
# Shared frailty: units inspected, a variance without end

Theorems 17 and 17a of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyExists Surpyval.FrailtyCeiling
  Surpyval.FrailtyInspected Surpyval.FrailtyInspectedBest Surpyval.FrailtyEnd Surpyval.FrailtyEnds

namespace Surpyval.FrailtyInspectedEnd

set_option linter.unusedSectionVars false

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

/-! ## The conditions -/

/-- The atom of a unit that must not be above: that of a failure, or a floor. -/
def low : Unit κ → Option ((κ → ℝ) × ℝ)
  | .failed y o => some (y, o)
  | .running y o => some (y, o)
  | .between yL oL _ _ => some (yL, oL)
  | .foundFailed _ _ => none

/-- The atom of a unit that must not be below: that of a failure, or a roof. -/
def high : Unit κ → Option ((κ → ℝ) × ℝ)
  | .failed y o => some (y, o)
  | .running _ _ => none
  | .between _ _ yR oR => some (yR, oR)
  | .foundFailed yR oR => some (yR, oR)

/-- A group is *held* if it has a failure, or a floor and a roof (of one unit or of two): so if it has an
atom of each of the two kinds above. -/
def Held (d : Inspected κ ι γ) (g : γ) : Prop :=
  (∃ i, d.group i = g ∧ low (d.unit i) ≠ none) ∧ ∃ j, d.group j = g ∧ high (d.unit j) ≠ none

/-- The page's words for it. -/
theorem held_iff (d : Inspected κ ι γ) (g : γ) : Held d g ↔
    (∃ i, d.group i = g ∧ ∃ y o, d.unit i = .failed y o) ∨
      ((∃ i, d.group i = g ∧ ((∃ y o, d.unit i = .running y o) ∨ ∃ a b c e, d.unit i = .between a b c e)) ∧
        ∃ j, d.group j = g ∧ ((∃ y o, d.unit j = .foundFailed y o) ∨ ∃ a b c e, d.unit j = .between a b c e)) := by
  constructor
  · rintro ⟨⟨i, hi, h1⟩, j, hj, h2⟩
    cases hu : d.unit i with
    | failed y o => exact Or.inl ⟨i, hi, y, o, hu⟩
    | foundFailed y o => rw [hu] at h1; exact absurd rfl h1
    | running y o =>
      cases hw : d.unit j with
      | failed y o => exact Or.inl ⟨j, hj, y, o, hw⟩
      | running y o => rw [hw] at h2; exact absurd rfl h2
      | between a b c e => exact Or.inr ⟨⟨i, hi, Or.inl ⟨_, _, hu⟩⟩, j, hj, Or.inr ⟨_, _, _, _, hw⟩⟩
      | foundFailed y o => exact Or.inr ⟨⟨i, hi, Or.inl ⟨_, _, hu⟩⟩, j, hj, Or.inl ⟨_, _, hw⟩⟩
    | between a b c e =>
      exact Or.inr ⟨⟨i, hi, Or.inr ⟨_, _, _, _, hu⟩⟩, i, hi, Or.inr ⟨_, _, _, _, hu⟩⟩
  · rintro (⟨i, hi, y, o, hu⟩ | ⟨⟨i, hi, h1⟩, j, hj, h2⟩)
    · exact ⟨⟨i, hi, by rw [hu]; simp [low]⟩, i, hi, by rw [hu]; simp [high]⟩
    · refine ⟨⟨i, hi, ?_⟩, j, hj, ?_⟩
      · rcases h1 with ⟨y, o, h⟩ | ⟨a, b, c, e, h⟩ <;> rw [h] <;> simp [low]
      · rcases h2 with ⟨y, o, h⟩ | ⟨a, b, c, e, h⟩ <;> rw [h] <;> simp [high]

/-- `U` of the page: the shape stays, and in each held group all atoms move alike. -/
def InU (d : Inspected κ ι γ) (v : κ → ℝ) : Prop :=
  (∀ k, d.shape = some k → v k = 0) ∧ ∀ g, Held d g → ∃ c, ∀ i, d.group i = g →
    (∀ p, low (d.unit i) = some p → p.1 ⬝ᵥ v = c) ∧ ∀ p, high (d.unit i) = some p → p.1 ⬝ᵥ v = c

/-- The direction `v` is *gathering*, with units inspected: it is not in `U`, no shape falls along it, and
in every held group no floor is above a roof, no failure below a floor and none above a roof, and the
failures are level. In one line: no atom of the first kind is above one of the second. -/
def Gathers (d : Inspected κ ι γ) (v : κ → ℝ) : Prop :=
  ¬ InU d v ∧ (∀ k, d.shape = some k → 0 ≤ v k) ∧ ∀ i j, d.group i = d.group j → Held d (d.group i) →
    ∀ p q, low (d.unit i) = some p → high (d.unit j) = some q → p.1 ⬝ᵥ v ≤ q.1 ⬝ᵥ v

/-! ## The integrals over the log of the frailty -/

/-- The power of `u H` in the bound of a unit by its atom of the first kind. -/
def lowPow : Unit κ → ℕ
  | .failed _ _ => 1
  | _ => 0

/-- What bounds a unit's likelihood by its atom of the first kind. -/
lemma lik_low {φ : κ → ℝ} {x : Unit κ} {p : (κ → ℝ) × ℝ} (h : low x = some p) {u : ℝ} (_ : 0 < u) :
    x.lik φ u ≤ (u * exp (level φ p.1 p.2)) ^ lowPow x * exp (-(u * exp (level φ p.1 p.2))) := by
  cases x with
  | failed y o => obtain rfl := Option.some.inj h; simp [Unit.lik, lowPow]
  | running y o => obtain rfl := Option.some.inj h; simp [Unit.lik, lowPow]
  | between yL oL yR oR =>
    obtain rfl := Option.some.inj h
    simp only [Unit.lik, lowPow, pow_zero, one_mul]; linarith [exp_pos (-(u * exp (level φ yR oR)))]
  | foundFailed y o => simp [low] at h

/-- And by that of the second. -/
lemma lik_high {φ : κ → ℝ} {x : Unit κ} {q : (κ → ℝ) × ℝ} (h : high x = some q) {u : ℝ} (hu : 0 < u) :
    x.lik φ u ≤ u * exp (level φ q.1 q.2) := by
  have one (l : ℝ) : 1 - exp (-(u * exp l)) ≤ u * exp l := by linarith [add_one_le_exp (-(u * exp l))]
  cases x with
  | failed y o =>
    obtain rfl := Option.some.inj h
    have : exp (-(u * exp (level φ y o))) ≤ 1 := exp_le_one_iff.mpr (by
      have := exp_pos (level φ y o); nlinarith)
    simp only [Unit.lik]; exact mul_le_of_le_one_right (by positivity) this
  | running y o => simp [high] at h
  | between yL oL yR oR =>
    obtain rfl := Option.some.inj h
    have : exp (-(u * exp (level φ yL oL))) ≤ 1 := exp_le_one_iff.mpr (by
      have := exp_pos (level φ yL oL); nlinarith)
    simp only [Unit.lik]; linarith [one (level φ yR oR)]
  | foundFailed y o => obtain rfl := Option.some.inj h; simp only [Unit.lik]; exact one _

/-- Two units of a group, or one: their likelihood is at most the product of the two bounds. -/
lemma pair_le {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {i j : ι}
    (hij : d.group i = d.group j) {p q : (κ → ℝ) × ℝ} (hp : low (d.unit i) = some p)
    (hq : high (d.unit j) = some q) {u : ℝ} (hu : 0 < u) :
    d.lik φ (d.group i) u ≤ (u * exp (level φ p.1 p.2)) ^ lowPow (d.unit i) *
      exp (-(u * exp (level φ p.1 p.2))) * (u * exp (level φ q.1 q.2)) ∨
      (i = j ∧ ∃ y o, d.unit i = .failed y o) := by
  classical
  have pos (k) := Unit.lik_pos (hd k) hφ hu
  have le1 (k) := (d.unit k).lik_le_one (φ := φ) hu
  have hi : i ∈ Finset.univ.filter fun k => d.group k = d.group i := by simp
  by_cases h : i = j
  · subst h
    cases hx : d.unit i with
    | failed y o => exact Or.inr ⟨rfl, y, o, rfl⟩
    | running y o => rw [hx] at hq; simp [high] at hq
    | foundFailed y o => rw [hx] at hp; simp [low] at hp
    | between yL oL yR oR =>
      left
      rw [hx] at hp hq
      obtain rfl := Option.some.inj hp
      obtain rfl := Option.some.inj hq
      have hlt := exp_lt_exp.mpr (by have := hd i; rw [hx] at this; exact this φ hφ :
        level φ yL oL < level φ yR oR)
      have g : d.lik φ (d.group i) u ≤ (d.unit i).lik φ u := by
        unfold Inspected.lik
        rw [← Finset.mul_prod_erase _ _ hi]
        exact mul_le_of_le_one_right (pos i).le (Finset.prod_le_one₀ (fun k _ => (pos k).le) fun k _ => le1 k)
      refine g.trans ?_
      rw [hx]
      simp only [Unit.lik, lowPow, pow_zero, one_mul]
      have e : exp (-(u * exp (level φ yR oR))) = exp (-(u * exp (level φ yL oL))) *
          exp (-(u * (exp (level φ yR oR) - exp (level φ yL oL)))) := by rw [← exp_add]; ring_nf
      have a := add_one_le_exp (-(u * (exp (level φ yR oR) - exp (level φ yL oL))))
      have b := exp_pos (level φ yL oL)
      calc _ = exp (-(u * exp (level φ yL oL))) *
            (1 - exp (-(u * (exp (level φ yR oR) - exp (level φ yL oL))))) := by rw [e]; ring
        _ ≤ _ := by
            refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
            have : 0 < u * exp (level φ yL oL) := by positivity
            linarith
  · left
    have hj : j ∈ (Finset.univ.filter fun k => d.group k = d.group i).erase i := by
      simp [hij, Ne.symm h]
    unfold Inspected.lik
    rw [← Finset.mul_prod_erase _ _ hi, ← Finset.mul_prod_erase _ _ hj, ← mul_assoc]
    refine (mul_le_of_le_one_right (mul_pos (pos i) (pos j)).le
      (Finset.prod_le_one₀ (fun k _ => (pos k).le) fun k _ => le1 k)).trans ?_
    exact mul_le_mul (lik_low hp hu) (lik_high hq hu) (pos j).le (by positivity)

/-- The law's density over `w` is at most `m`: then a mean is at most `m` times the integral of any
bound over `w`. -/
def DensityAt (μ : Measure ℝ) (m : ℝ) : Prop :=
  ∀ L : ℝ → ℝ, Integrable L μ → (∀ u, 0 < u → 0 ≤ L u) → ∀ G : ℝ → ℝ, Integrable G →
    (∀ w, L (exp w) ≤ G w) → ∫ u, L u ∂μ ≤ m * ∫ w, G w

/-- The integral over `w` of a pair's bound is `H' / H`. -/
lemma pair_integral (e : ℕ) (he : e = 0 ∨ e = 1) (l l' : ℝ) :
    Integrable (fun w => (exp w * exp l) ^ e * exp (-(exp w * exp l)) * (exp w * exp l')) ∧
      ∫ w, (exp w * exp l) ^ e * exp (-(exp w * exp l)) * (exp w * exp l') = exp (l' - l) := by
  obtain ⟨i, h⟩ := integral_gumbel (e + 1) (Nat.le_add_left 1 e) l
  have eq (w : ℝ) : (exp w * exp l) ^ e * exp (-(exp w * exp l)) * (exp w * exp l') =
      exp (l' - l) * (exp (w + l) ^ (e + 1) * exp (-exp (w + l))) := by
    rw [← exp_add w l, exp_sub, pow_succ, show exp w = exp (w + l) / exp l by rw [exp_add]; field_simp]
    field_simp
  simp only [eq]
  refine ⟨i.const_mul _, ?_⟩
  rw [integral_const_mul, h]
  rcases he with rfl | rfl
  · simp
  · rw [show ((1 + 1 : ℕ) : ℝ) = 1 + 1 by norm_num, Gamma_add_one one_ne_zero]; simp

/-- A failure alone: the integral is 1. -/
lemma failure_integral (l : ℝ) : Integrable (fun w => exp w * exp l * exp (-(exp w * exp l))) ∧
    ∫ w, exp w * exp l * exp (-(exp w * exp l)) = 1 := by
  obtain ⟨i, h⟩ := integral_gumbel 1 le_rfl l
  have eq (w : ℝ) : exp w * exp l * exp (-(exp w * exp l)) = exp (w + l) ^ 1 * exp (-exp (w + l)) := by
    rw [exp_add, pow_one]
  simp only [eq]; exact ⟨i, by simpa using h⟩

/-- A floor `l` and a roof `l'`: the likelihood is at most this, whose integral is `4 + (l' - l)⁺`. -/
noncomputable def cap (l l' w : ℝ) : ℝ :=
  exp (-|w + l'|) + exp (-|w + l|) + (Icc (-l') (-l)).indicator (fun _ => 1) w

lemma cap_integral (l l' : ℝ) : Integrable (cap l l') ∧ ∫ w, cap l l' w = 4 + max (l' - l) 0 := by
  obtain ⟨i1, i2⟩ := integral_exp_neg_abs'
  have j (c : ℝ) : Integrable (fun w => exp (-|w + c|)) := i1.comp_add_right c
  have e (c : ℝ) : ∫ w, exp (-|w + c|) = 2 := by
    rw [integral_add_right_eq_self (fun w : ℝ => exp (-|w|)), i2]
  have k : Integrable ((Icc (-l') (-l)).indicator fun _ : ℝ => (1 : ℝ)) :=
    (integrable_indicator_iff measurableSet_Icc).mpr (integrableOn_const (by simp))
  refine ⟨((j l').add (j l)).add k, ?_⟩
  unfold cap
  have k2 : Integrable (fun w => exp (-|w + l'|) + exp (-|w + l|)) := (j l').add (j l)
  rw [integral_add k2 k, integral_add (j l') (j l), e, e, integral_indicator measurableSet_Icc]
  simp only [setIntegral_const, smul_eq_mul, mul_one, Real.volume_real_Icc]
  rw [show -l - -l' = l' - l by ring]; ring

lemma floor_roof_le (l l' w : ℝ) :
    min (exp (-(exp w * exp l))) (exp w * exp l') ≤ cap l l' w := by
  have a1 := exp_pos (-|w + l'|)
  have a2 := exp_pos (-|w + l|)
  have a3 : 0 ≤ (Icc (-l') (-l)).indicator (fun _ => (1 : ℝ)) w := indicator_nonneg (fun _ _ => zero_le_one) w
  unfold cap
  rcases le_total w (-l') with h | h
  · refine (min_le_right _ _).trans ?_
    rw [← exp_add, abs_of_nonpos (show w + l' ≤ 0 by linarith), neg_neg]; linarith
  · rcases le_total (-l) w with h' | h'
    · refine (min_le_left _ _).trans ?_
      have : exp (-(exp w * exp l)) ≤ exp (-|w + l|) := by
        rw [← exp_add, abs_of_nonneg (show 0 ≤ w + l by linarith)]
        exact exp_le_exp.mpr (by linarith [add_one_le_exp (w + l)])
      linarith
    · refine (min_le_left _ _).trans ?_
      rw [indicator_of_mem (show w ∈ Icc (-l') (-l) from ⟨h, h'⟩)]
      have : exp (-(exp w * exp l)) ≤ 1 := exp_le_one_iff.mpr (by
        have : 0 < exp w * exp l := by positivity
        linarith)
      linarith

/-! ## Bounds on a group -/

/-- An atom of the first kind and one of the second of a group bound its likelihood by the ratio of their
hazards. -/
lemma group_pair {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {μ : Measure ℝ}
    (hμ : IsFrailty μ) {m : ℝ} (hm : DensityAt μ m) {i j : ι} (hij : d.group i = d.group j)
    {p q : (κ → ℝ) × ℝ} (hp : low (d.unit i) = some p) (hq : high (d.unit j) = some q) :
    ∫ u, d.lik φ (d.group i) u ∂μ ≤ m * exp (level φ q.1 q.2 - level φ p.1 p.2) := by
  have L := d.likely hd hφ (d.group i)
  by_cases h : i = j ∧ ∃ y o, d.unit i = .failed y o
  · obtain ⟨rfl, y, o, hx⟩ := h
    rw [hx] at hp hq
    obtain rfl := Option.some.inj hp
    obtain rfl := Option.some.inj hq
    obtain ⟨i1, e1⟩ := failure_integral (level φ y o)
    rw [sub_self, exp_zero, ← e1]
    refine hm _ (L.integrable hμ) (fun u hu => (L.pos u hu).le) _ i1 fun w => ?_
    classical
    have hi : i ∈ Finset.univ.filter fun k => d.group k = d.group i := by simp
    unfold Inspected.lik
    rw [← Finset.mul_prod_erase _ _ hi, hx]
    exact mul_le_of_le_one_right (by simp only [Unit.lik]; positivity)
      (Finset.prod_le_one₀ (fun k _ => (Unit.lik_pos (hd k) hφ (exp_pos w)).le)
        fun k _ => (d.unit k).lik_le_one (exp_pos w))
  · have he : lowPow (d.unit i) = 0 ∨ lowPow (d.unit i) = 1 := by cases d.unit i <;> simp [lowPow]
    obtain ⟨i1, e1⟩ := pair_integral _ he (level φ p.1 p.2) (level φ q.1 q.2)
    rw [← e1]
    exact hm _ (L.integrable hμ) (fun u hu => (L.pos u hu).le) _ i1 fun w =>
      (pair_le hd hφ hij hp hq (exp_pos w)).resolve_right h

/-- And by a number that grows only with the log of that ratio. -/
lemma group_cap {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {μ : Measure ℝ}
    (hμ : IsFrailty μ) {m : ℝ} (hm0 : 0 ≤ m) (hm : DensityAt μ m) {i j : ι} (hij : d.group i = d.group j)
    {p q : (κ → ℝ) × ℝ} (hp : low (d.unit i) = some p) (hq : high (d.unit j) = some q) :
    ∫ u, d.lik φ (d.group i) u ∂μ ≤ m * (4 + max (level φ q.1 q.2 - level φ p.1 p.2) 0) := by
  have L := d.likely hd hφ (d.group i)
  classical
  have one (k) (hk : d.group k = d.group i) (w : ℝ) : d.lik φ (d.group i) (exp w) ≤ (d.unit k).lik φ (exp w) := by
    have hi : k ∈ Finset.univ.filter fun k => d.group k = d.group i := by simp [hk]
    unfold Inspected.lik
    rw [← Finset.mul_prod_erase _ _ hi]
    exact mul_le_of_le_one_right (Unit.lik_pos (hd k) hφ (exp_pos w)).le
      (Finset.prod_le_one₀ (fun k _ => (Unit.lik_pos (hd k) hφ (exp_pos w)).le)
        fun k _ => (d.unit k).lik_le_one (exp_pos w))
  by_cases hf : ∃ y o, d.unit i = .failed y o
  · obtain ⟨y, o, hx⟩ := hf
    obtain ⟨i1, e1⟩ := failure_integral (level φ y o)
    refine (hm _ (L.integrable hμ) (fun u hu => (L.pos u hu).le) _ i1 fun w => ?_).trans ?_
    · refine (one i rfl w).trans ?_
      rw [hx]; exact le_rfl
    · rw [e1]
      refine mul_le_mul_of_nonneg_left ?_ hm0
      linarith [le_max_right (level φ q.1 q.2 - level φ p.1 p.2) 0]
  · obtain ⟨i1, e1⟩ := cap_integral (level φ p.1 p.2) (level φ q.1 q.2)
    rw [← e1]
    refine hm _ (L.integrable hμ) (fun u hu => (L.pos u hu).le) _ i1 fun w => ?_
    refine le_trans (le_min ?_ ?_) (floor_roof_le _ _ w)
    · refine (one i rfl w).trans ?_
      have h0 : lowPow (d.unit i) = 0 := by
        cases hx : d.unit i with
        | failed y o => exact absurd ⟨y, o, hx⟩ hf
        | _ => rfl
      have := lik_low (φ := φ) hp (exp_pos w)
      rwa [h0, pow_zero, one_mul] at this
    · exact (one j hij.symm w).trans (lik_high hq (exp_pos w))

/-! ## The size of what is broken -/

/-- The pairs of a held group: an atom of the first kind and one of the second. -/
def Pair (d : Inspected κ ι γ) : Type _ :=
  {q : ι × ι // d.group q.1 = d.group q.2 ∧ Held d (d.group q.1) ∧ low (d.unit q.1) ≠ none ∧
    high (d.unit q.2) ≠ none}

instance (d : Inspected κ ι γ) : Finite (Pair d) := Subtype.finite

/-- The atom of the second kind less that of the first. -/
noncomputable def Pair.gap {d : Inspected κ ι γ} (q : Pair d) : κ → ℝ :=
  ((high (d.unit q.1.2)).getD (0, 0)).1 - ((low (d.unit q.1.1)).getD (0, 0)).1

/-- With no gathering direction for which the entry `a` is not 0: at all parameters some pair is broken
by at least `ε` times that entry. -/
lemma broken {d : Inspected κ ι γ} (a : κ → ℝ)
    (h : ∀ v : κ → ℝ, (∀ k, d.shape = some k → 0 ≤ v k) → (∀ q : Pair d, 0 ≤ q.gap ⬝ᵥ v) → a ⬝ᵥ v < 1) :
    ∃ ε, 0 < ε ∧ ∀ φ ∈ d.range, 0 < a ⬝ᵥ φ → ∃ q : Pair d, ε * (a ⬝ᵥ φ) ≤ -(q.gap ⬝ᵥ φ) := by
  classical
  let β := Option ({k // d.shape = some k} ⊕ Pair d)
  let A : β → κ → ℝ := fun b => b.elim a (Sum.elim (fun k => Pi.single k.1 1) fun q => q.gap)
  let b : β → ℝ := fun b => b.elim 1 fun _ => 0
  have fin : Finite β := inferInstance
  have hno : ¬ ∃ w : κ → ℝ, ∀ i, b i ≤ A i ⬝ᵥ w := by
    rintro ⟨w, hw⟩
    refine absurd (h w (fun k hk => ?_) fun q => hw (some (.inr q))) (not_lt.mpr (hw none))
    simpa [A, b] using hw (some (.inl ⟨k, hk⟩))
  have hε : ∃ ε > 0, ∀ w : κ → ℝ, ∃ i, A i ⬝ᵥ w < b i - ε := by
    by_contra hcon
    push Not at hcon
    exact hno (limit_system A b hcon)
  obtain ⟨ε, hε0, hε⟩ := hε
  refine ⟨ε, hε0, fun φ hφ ha => ?_⟩
  obtain ⟨i, hi⟩ := hε ((a ⬝ᵥ φ)⁻¹ • φ)
  rw [dotProduct_smul, smul_eq_mul] at hi
  match i, hi with
  | none, hi =>
    simp only [A, b, Option.elim_none] at hi
    rw [inv_mul_cancel₀ ha.ne'] at hi; linarith
  | some (.inl k), hi =>
    simp only [A, b, Option.elim_some, Sum.elim_inl, single_dotProduct, one_mul] at hi
    have := hφ k.1 k.2
    have : 0 < (a ⬝ᵥ φ)⁻¹ * φ k.1 := by positivity
    linarith
  | some (.inr q), hi =>
    simp only [A, b, Option.elim_some, Sum.elim_inr] at hi
    refine ⟨q, ?_⟩
    rw [inv_mul_lt_iff₀ ha] at hi
    linarith

/-- The atoms of a pair, with its gap. -/
lemma Pair.atoms {d : Inspected κ ι γ} (q : Pair d) : ∃ p r, low (d.unit q.1.1) = some p ∧
    high (d.unit q.1.2) = some r ∧ ∀ φ, level φ r.1 r.2 - level φ p.1 p.2 = q.gap ⬝ᵥ φ + (r.2 - p.2) := by
  obtain ⟨p, hp⟩ := Option.ne_none_iff_exists'.mp q.2.2.2.1
  obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp q.2.2.2.2
  refine ⟨p, r, hp, hr, fun φ => ?_⟩
  unfold Pair.gap level
  rw [hp, hr, Option.getD_some, Option.getD_some, sub_dotProduct]; ring

/-- A bound on the numbers `o`. -/
lemma offsets {d : Inspected κ ι γ} : ∃ O, 0 ≤ O ∧ ∀ q : Pair d, ∀ p r, low (d.unit q.1.1) = some p →
    high (d.unit q.1.2) = some r → |r.2 - p.2| ≤ O := by
  have := Fintype.ofFinite (Pair d)
  set F : Pair d → ℝ := fun q => |((high (d.unit q.1.2)).getD (0, 0)).2 - ((low (d.unit q.1.1)).getD (0, 0)).2|
  refine ⟨∑ q, F q, Finset.sum_nonneg fun _ _ => abs_nonneg _, fun q p r hp hr => ?_⟩
  have := Finset.single_le_sum (f := F) (fun _ _ => abs_nonneg _) (Finset.mem_univ q)
  simpa [F, hp, hr] using this

/-- A line of slope below 0 holds a multiple of the log. -/
lemma log_sub_line (N : ℝ) {ε : ℝ} (hε : 0 < ε) (hN : 0 ≤ N) :
    ∃ C, ∀ r, 0 ≤ r → N * log (1 + r) - ε * r ≤ C := by
  refine ⟨N * (N / ε + |log (ε / (N + 1))|) + ε + N + N * |log ((N + 1) / ε)|, fun r hr => ?_⟩
  have h1 : 0 < ε / (N + 1) := by positivity
  have h := log_le_sub_one_of_pos (show 0 < ε / (N + 1) * (1 + r) by positivity)
  rw [log_mul h1.ne' (by positivity)] at h
  have h2 := mul_le_mul_of_nonneg_left h hN
  have h3 : N * (ε / (N + 1) * (1 + r)) ≤ ε * (1 + r) := by
    have : N * (ε / (N + 1)) ≤ ε := by rw [← mul_div_assoc, div_le_iff₀ (by positivity)]; nlinarith
    nlinarith
  have h4 := neg_abs_le (log (ε / (N + 1)))
  have h5 : 0 ≤ N * (N / ε) := by positivity
  have h6 : 0 ≤ N * |log ((N + 1) / ε)| := by positivity
  nlinarith

/-! ## The log-likelihood falls without end -/

/-- What of the log-likelihood is left when all but the held groups, each at most 0, are left out. -/
lemma logLik_le_held {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {μ : Measure ℝ}
    (hμ : IsFrailty μ) (s : Finset γ) :
    d.logLik φ μ ≤ d.shapes φ + ∑ g ∈ s, log (∫ u, d.lik φ g u ∂μ) := by
  classical
  unfold Inspected.logLik
  refine add_le_add le_rfl ?_
  rw [← Finset.sum_sdiff (Finset.subset_univ s)]
  have := Finset.sum_nonpos fun g (_ : g ∈ Finset.univ \ s) => group_log_nonpos hd hφ hμ g
  linarith

/-- **The heart of Theorem 17**: a bound on the log-likelihood that does not depend on the parameters
and falls with the law's largest density `m`. -/
lemma inspected_uniform {d : Inspected κ ι γ} (hd : d.Legal) (hg : ∀ v, ¬ Gathers d v) (hh : ∃ g, Held d g) :
    ∃ C, ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → ∀ m, 0 < m → m ≤ 1 → DensityAt μ m → d.logLik φ μ ≤ C + log m := by
  classical
  have := Fintype.ofFinite (Pair d)
  -- the entries: the shape, and the pairs
  let E := {k // d.shape = some k} ⊕ Pair d
  let a : E → κ → ℝ := Sum.elim (fun k => Pi.single k.1 1) fun q => q.gap
  have hE (e : E) : ∃ ε, 0 < ε ∧ ∀ φ ∈ d.range, 0 < a e ⬝ᵥ φ → ∃ q : Pair d, ε * (a e ⬝ᵥ φ) ≤ -(q.gap ⬝ᵥ φ) := by
    refine broken (a e) fun v h1 h2 => ?_
    by_contra hge
    push Not at hge
    refine hg v ⟨fun hU => ?_, h1, fun i j hij hheld p q hp hq => ?_⟩
    · -- in `U` every entry is 0
      have z : a e ⬝ᵥ v = 0 := by
        cases e with
        | inl k => simp only [a, Sum.elim_inl, single_dotProduct, one_mul]; exact hU.1 k.1 k.2
        | inr q =>
          obtain ⟨p, r, hp, hr, -⟩ := q.atoms
          obtain ⟨c, hc⟩ := hU.2 _ q.2.2.1
          have e1 := (hc q.1.1 rfl).1 p hp
          have e2 := (hc q.1.2 q.2.1.symm).2 r hr
          simp only [a, Sum.elim_inr, Pair.gap, hp, hr, Option.getD_some, sub_dotProduct]; linarith
      linarith
    · have := h2 ⟨(i, j), hij, hheld, by rw [hp]; simp, by rw [hq]; simp⟩
      simp only [Pair.gap, hp, hq, Option.getD_some, sub_dotProduct] at this; linarith
  choose ε hε0 hε using hE
  obtain ⟨ε₀, hε₀, hεle⟩ : ∃ ε₀, 0 < ε₀ ∧ ε₀ ≤ 1 ∧ ∀ e, ε₀ ≤ ε e := by
    by_cases hne : Nonempty E
    · refine ⟨min 1 (Finset.univ.inf' Finset.univ_nonempty ε), lt_min one_pos ?_, min_le_left _ _, fun e =>
        (min_le_right _ _).trans (Finset.inf'_le _ (Finset.mem_univ e))⟩
      rw [Finset.lt_inf'_iff]; exact fun e _ => hε0 e
    · exact ⟨1, one_pos, le_rfl, fun e => absurd ⟨e⟩ hne⟩
  obtain ⟨O, hO0, hO⟩ := offsets (d := d)
  set s : Finset γ := Finset.univ.filter fun g => Held d g
  set h : ℝ := ((s.card : ℕ) : ℝ)
  set N : ℝ := ((∑ i, (d.unit i).known : ℕ) : ℝ)
  have hN : 0 ≤ N := Nat.cast_nonneg _
  have hh0 : 0 ≤ h := Nat.cast_nonneg _
  obtain ⟨g₀, hg₀⟩ := hh
  have hg₀s : g₀ ∈ s := by simp [s, hg₀]
  obtain ⟨C, hC⟩ := log_sub_line (N + h) hε₀ (by positivity)
  refine ⟨C + h * log (5 + O) + (O + log (5 + O)), fun φ hφ μ hμ m hm0 hm1 hm => ?_⟩
  -- the size: the largest entry
  obtain ⟨r, hr0, hr, hrm⟩ : ∃ r, 0 ≤ r ∧ (∀ e, |a e ⬝ᵥ φ| ≤ r) ∧ (r = 0 ∨ ∃ e, |a e ⬝ᵥ φ| = r) := by
    by_cases hne : Nonempty E
    · obtain ⟨e, -, he⟩ := Finset.exists_max_image Finset.univ (fun e => |a e ⬝ᵥ φ|) Finset.univ_nonempty
      exact ⟨_, abs_nonneg _, fun e' => he e' (Finset.mem_univ _), Or.inr ⟨e, rfl⟩⟩
    · exact ⟨0, le_rfl, fun e => absurd ⟨e⟩ hne, Or.inl rfl⟩
  have hl : 0 ≤ log (1 + r) := log_nonneg (by linarith)
  have hl5 : 0 ≤ log (5 + O) := log_nonneg (by linarith)
  have hlm : log m ≤ 0 := log_nonpos hm0.le hm1
  have S : d.shapes φ ≤ N * log (1 + r) := by
    unfold Inspected.shapes
    refine mul_le_mul_of_nonneg_left ?_ hN
    cases hs : d.shape with
    | none => simpa using hl
    | some k =>
      have := hr (.inl ⟨k, hs⟩)
      simp only [a, Sum.elim_inl, single_dotProduct, one_mul] at this
      exact log_le_log (hφ k hs) (by linarith [le_abs_self (φ k)])
  -- every held group
  have P (g) (hgs : g ∈ s) : log (∫ u, d.lik φ g u ∂μ) ≤ log m + log (5 + O) + log (1 + r) := by
    have hheld : Held d g := by simpa [s] using hgs
    obtain ⟨⟨i, rfl, hi⟩, j, hj, hj'⟩ := hheld
    set q : Pair d := ⟨(i, j), hj.symm, by simpa [s] using hgs, hi, hj'⟩
    obtain ⟨p, t, hp, ht, he⟩ := q.atoms
    have L := d.likely hd hφ (d.group i)
    refine (log_le_log (hμ.integral_pos (L.integrable hμ) L.pos)
      (group_cap hd hφ hμ hm0.le hm hj.symm hp ht)).trans ?_
    have h1 := hO q p t hp ht
    have h2 := hr (.inr q)
    simp only [a, Sum.elim_inr] at h2
    have h3 : max (level φ t.1 t.2 - level φ p.1 p.2) 0 ≤ r + O := by
      refine max_le ?_ (by linarith)
      rw [he φ]; linarith [le_abs_self (q.gap ⬝ᵥ φ), le_abs_self (t.2 - p.2)]
    rw [add_assoc, ← log_mul (by linarith) (by linarith), ← log_mul hm0.ne' (by positivity)]
    refine log_le_log (by have := le_max_right (level φ t.1 t.2 - level φ p.1 p.2) 0; positivity)
      (mul_le_mul_of_nonneg_left ?_ hm0.le)
    nlinarith [mul_nonneg hO0 hr0]
  -- a broken one
  have B : ∃ g ∈ s, log (∫ u, d.lik φ g u ∂μ) ≤ log m + (O + log (5 + O)) - ε₀ * r + log (1 + r) := by
    rcases hrm with h0 | ⟨e, he⟩
    · exact ⟨g₀, hg₀s, (P g₀ hg₀s).trans (by rw [h0]; linarith)⟩
    · have key : ∃ q : Pair d, ε₀ * r ≤ -(q.gap ⬝ᵥ φ) ∨ r = 0 := by
        rcases lt_trichotomy (a e ⬝ᵥ φ) 0 with hlt | h0 | hgt
        · cases e with
          | inl k =>
            simp only [a, Sum.elim_inl, single_dotProduct, one_mul] at hlt
            exact absurd (hφ k.1 k.2) (not_lt.mpr hlt.le)
          | inr q =>
            refine ⟨q, Or.inl ?_⟩
            simp only [a, Sum.elim_inr] at hlt he
            rw [abs_of_neg hlt] at he
            rw [he]; exact mul_le_of_le_one_left hr0 hεle.1
        · obtain ⟨⟨i, hi, hi'⟩, j, hj, hj'⟩ := hg₀
          exact ⟨⟨(i, j), hi.trans hj.symm, by rw [hi]; exact ⟨⟨i, hi, hi'⟩, j, hj, hj'⟩, hi', hj'⟩,
            Or.inr (by rw [← he, h0, abs_zero])⟩
        · obtain ⟨q, hq⟩ := hε e φ hφ hgt
          refine ⟨q, Or.inl (le_trans ?_ hq)⟩
          rw [← he, abs_of_pos hgt]
          exact mul_le_mul_of_nonneg_right (hεle.2 e) hgt.le
      obtain ⟨q, hq | h0⟩ := key
      · refine ⟨d.group q.1.1, by simp only [s, Finset.mem_filter, Finset.mem_univ, true_and]; exact q.2.2.1, ?_⟩
        obtain ⟨p, t, hp, ht, hd'⟩ := q.atoms
        have L := d.likely hd hφ (d.group q.1.1)
        have h1 := log_le_log (hμ.integral_pos (L.integrable hμ) L.pos) (group_pair hd hφ hμ hm q.2.1 hp ht)
        rw [log_mul hm0.ne' (exp_pos _).ne', log_exp, hd' φ] at h1
        linarith [hO q p t hp ht, le_abs_self (t.2 - p.2)]
      · exact ⟨g₀, hg₀s, (P g₀ hg₀s).trans (by rw [h0]; linarith)⟩
  obtain ⟨g, hgs, hgb⟩ := B
  have T := logLik_le_held hd hφ hμ s
  rw [← Finset.add_sum_erase _ _ hgs] at T
  have R := Finset.sum_le_card_nsmul (s.erase g) (fun g => log (∫ u, d.lik φ g u ∂μ)) (log (5 + O) + log (1 + r))
    fun g' hg' => (P g' (Finset.mem_of_mem_erase hg')).trans (by linarith)
  have c : (((s.erase g).card : ℕ) : ℝ) + 1 = h := by
    have := Finset.card_erase_add_one hgs
    show _ = ((s.card : ℕ) : ℝ)
    exact_mod_cast this
  rw [nsmul_eq_mul] at R
  have R' : (((s.erase g).card : ℕ) : ℝ) * (log (5 + O) + log (1 + r)) =
      h * log (5 + O) + h * log (1 + r) - (log (5 + O) + log (1 + r)) := by rw [← c]; ring
  have := hC r hr0
  nlinarith

/-- **The heart of Theorem 17a**: the same where every held group has a failure, and no direction with a
rising shape is gathering. -/
lemma inspected_uniform' {d : Inspected κ ι γ} (hd : d.Legal)
    (hg : ∀ v, Gathers d v → ∀ k, d.shape = some k → v k ≤ 0) (hh : ∃ g, Held d g)
    (hf : ∀ g, Held d g → ∃ i, d.group i = g ∧ ∃ y o, d.unit i = .failed y o) :
    ∃ C, ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → ∀ m, 0 < m → m ≤ 1 → DensityAt μ m → d.logLik φ μ ≤ C + log m := by
  classical
  obtain ⟨g₀, hg₀⟩ := hh
  -- a group with a failure
  have F (g) (hheld : Held d g) {φ : κ → ℝ} (hφ : φ ∈ d.range) {μ : Measure ℝ} (hμ : IsFrailty μ) {m : ℝ}
      (hm0 : 0 < m) (hm : DensityAt μ m) : log (∫ u, d.lik φ g u ∂μ) ≤ log m := by
    obtain ⟨i, rfl, y, o, hx⟩ := hf g hheld
    have L := d.likely hd hφ (d.group i)
    refine log_le_log (hμ.integral_pos (L.integrable hμ) L.pos) ?_
    have := group_pair hd hφ hμ hm (i := i) (j := i) rfl (p := (y, o)) (q := (y, o)) (by rw [hx]; rfl) (by rw [hx]; rfl)
    simpa using this
  cases hs : d.shape with
  | none =>
    refine ⟨0, fun φ hφ μ hμ m hm0 hm1 hm => ?_⟩
    have T := logLik_le_held hd hφ hμ {g₀}
    rw [Finset.sum_singleton] at T
    have : d.shapes φ = 0 := by unfold Inspected.shapes; rw [hs]; simp
    linarith [F g₀ hg₀ hφ hμ hm0 hm]
  | some k =>
    obtain ⟨ε, hε0, hε⟩ := broken (d := d) (Pi.single k 1) fun v h1 h2 => by
      rw [single_dotProduct, one_mul]
      by_contra hge
      push Not at hge
      have : Gathers d v := by
        refine ⟨fun hU => ?_, h1, fun i j hij hheld p q hp hq => ?_⟩
        · linarith [hU.1 k hs]
        · have := h2 ⟨(i, j), hij, hheld, by rw [hp]; simp, by rw [hq]; simp⟩
          simp only [Pair.gap, hp, hq, Option.getD_some, sub_dotProduct] at this; linarith
      linarith [hg v this k hs]
    obtain ⟨O, hO0, hO⟩ := offsets (d := d)
    set N : ℝ := ((∑ i, (d.unit i).known : ℕ) : ℝ)
    have hN : 0 ≤ N := Nat.cast_nonneg _
    obtain ⟨C, hC⟩ := log_sub_line N hε0 hN
    refine ⟨C + O, fun φ hφ μ hμ m hm0 hm1 hm => ?_⟩
    have hb := hφ k hs
    obtain ⟨q, hq⟩ := hε φ hφ (by rw [single_dotProduct, one_mul]; exact hb)
    rw [single_dotProduct, one_mul] at hq
    obtain ⟨p, t, hp, ht, hd'⟩ := q.atoms
    have L := d.likely hd hφ (d.group q.1.1)
    have h1 := log_le_log (hμ.integral_pos (L.integrable hμ) L.pos) (group_pair hd hφ hμ hm q.2.1 hp ht)
    rw [log_mul hm0.ne' (exp_pos _).ne', log_exp, hd' φ] at h1
    have T := logLik_le_held hd hφ hμ {d.group q.1.1}
    rw [Finset.sum_singleton] at T
    have S : d.shapes φ ≤ N * log (1 + φ k) := by
      unfold Inspected.shapes; rw [hs]
      exact mul_le_mul_of_nonneg_left (log_le_log hb (by linarith)) hN
    have := hC (φ k) hb.le
    linarith [hO q p t hp ht, le_abs_self (t.2 - p.2)]

/-! ## The densities of the two laws -/

/-- The largest density of `w` goes to 0 as the variance grows. -/
def Spreads (law : ℝ → Measure ℝ) : Prop :=
  ∃ m : ℝ → ℝ, Tendsto m atTop (𝓝 0) ∧ ∀ᶠ θ in atTop, 0 < m θ ∧ DensityAt (law θ) (m θ)

lemma densityAt_of_mixes {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r q : ℝ → ℝ} (hM : Mixes law A r q) {ν m : ℝ}
    (hν : 0 < ν) (h : ∀ w, exp (A ν) * (exp (r w) * exp (-(ν * q w))) ≤ m) : DensityAt (law (1 / ν)) m := by
  intro L hL hL0 G hG hLG
  rw [hM.mean ν hν, FrailtyCeiling.inner, ← integral_const_mul, ← integral_const_mul]
  refine integral_mono ((hM.integrable ν hν L hL).const_mul _) (hG.const_mul _) fun w => ?_
  have h1 := hL0 _ (exp_pos w)
  have h2 := h w
  have h3 : 0 ≤ exp (A ν) * (exp (r w) * exp (-(ν * q w))) := by positivity
  calc _ = L (exp w) * (exp (A ν) * (exp (r w) * exp (-(ν * q w)))) := by ring
    _ ≤ G w * m := mul_le_mul (hLG w) h2 h3 (h1.trans (hLG w))
    _ = _ := mul_comm _ _

lemma lognormal_spreads : Spreads lognormalLaw := by
  refine ⟨fun θ => √(1 / θ / (2 * π)), ?_, ?_⟩
  · have h : Tendsto (fun θ : ℝ => 1 / θ / (2 * π)) atTop (𝓝 0) := by
      simpa using (tendsto_inv_atTop_zero (𝕜 := ℝ)).div_const (2 * π)
    have h2 := (continuous_sqrt.tendsto 0).comp h
    rw [sqrt_zero] at h2
    exact h2
  · filter_upwards [eventually_gt_atTop 0] with θ hθ
    refine ⟨by positivity, ?_⟩
    have := densityAt_of_mixes lognormal_mixes (ν := 1 / θ) (m := √(1 / θ / (2 * π))) (by positivity) fun w => ?_
    · rwa [one_div_one_div] at this
    · have h2 : (0 : ℝ) < 2 * π := by positivity
      rw [← mul_sub, ← log_div (by positivity) h2.ne', mul_comm (1 / 2 : ℝ), ← rpow_def_of_pos (by positivity),
        ← sqrt_eq_rpow, exp_zero, one_mul]
      refine mul_le_of_le_one_right (sqrt_nonneg _) (exp_le_one_iff.mpr ?_)
      have : 0 ≤ 1 / θ * (w ^ 2 / 2) := by positivity
      linarith

lemma gamma_spreads : Spreads gammaLaw := by
  refine ⟨fun θ => exp (1 / θ * log (1 / θ) - log (Gamma (1 / θ)) - 1 / θ), ?_, ?_⟩
  · -- `1 / Γ(ν) = ν / Γ(ν + 1)`
    have h0 : Tendsto (fun θ : ℝ => 1 / θ) atTop (𝓝[>] 0) := by
      refine tendsto_nhdsWithin_iff.mpr ⟨by simpa using tendsto_inv_atTop_zero (𝕜 := ℝ), ?_⟩
      filter_upwards [eventually_gt_atTop 0] with θ hθ
      exact mem_Ioi.mpr (by positivity)
    have h1 : Tendsto (fun ν : ℝ => exp (ν * log ν) * exp (-ν) * (ν / Gamma (ν + 1))) (𝓝[>] 0) (𝓝 0) := by
      have g : ContinuousAt (fun ν : ℝ => Gamma (ν + 1)) 0 := by
        refine ContinuousAt.comp (g := Gamma) (f := fun ν : ℝ => ν + 1) ?_ (by fun_prop)
        exact (differentiableAt_Gamma fun m => by
          have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
          simp; linarith).continuousAt
      have c : ContinuousAt (fun ν : ℝ => exp (ν * log ν) * exp (-ν) * (ν / Gamma (ν + 1))) 0 :=
        ((continuous_mul_log.continuousAt.rexp).mul (by fun_prop)).mul
          (continuousAt_id.div g (by simp))
      have := c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
      simpa using this
    refine (h1.comp h0).congr' ?_
    filter_upwards [eventually_gt_atTop 0] with θ hθ
    have hν : 0 < 1 / θ := by positivity
    have hG := Gamma_pos_of_pos hν
    simp only [Function.comp]
    rw [exp_sub, exp_sub, exp_log hG, Gamma_add_one hν.ne', exp_neg]; field_simp
  · filter_upwards [eventually_gt_atTop 0] with θ hθ
    refine ⟨exp_pos _, ?_⟩
    have hν : 0 < 1 / θ := by positivity
    have := densityAt_of_mixes gamma_mixes (ν := 1 / θ)
      (m := exp (1 / θ * log (1 / θ) - log (Gamma (1 / θ)) - 1 / θ)) hν fun w => ?_
    · rwa [one_div_one_div] at this
    · rw [exp_zero, one_mul, ← exp_add]
      refine exp_le_exp.mpr ?_
      have := mul_le_mul_of_nonneg_left (show 1 ≤ exp w - w by linarith [add_one_le_exp w]) hν.le
      linarith

/-- From a uniform bound that falls with the density, and a best answer over each bounded range, a best
answer over all variances. -/
lemma inspected_all {d : Inspected κ ι γ} {law : ℝ → Measure ℝ} (hF : ∀ θ, 0 ≤ θ → IsFrailty (law θ))
    (hS : Spreads law) {C : ℝ}
    (hC : ∀ φ ∈ d.range, ∀ μ, IsFrailty μ → ∀ m, 0 < m → m ≤ 1 → DensityAt μ m → d.logLik φ μ ≤ C + log m)
    (hb : ∀ Θ, 0 ≤ Θ → ∃ φ ∈ d.range, ∃ θ ∈ Icc 0 Θ, ∀ φ' ∈ d.range, ∀ θ' ∈ Icc 0 Θ,
      d.logLik φ' (law θ') ≤ d.logLik φ (law θ)) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' → d.logLik φ' (law θ') ≤ d.logLik φ (law θ) := by
  obtain ⟨φ₀, hφ₀⟩ : ∃ φ₀ : κ → ℝ, φ₀ ∈ d.range := ⟨fun _ => 1, fun _ _ => one_pos⟩
  obtain ⟨m, hm0, hm⟩ := hS
  have e1 : ∀ᶠ θ in atTop, m θ < min 1 (exp (d.logLik φ₀ (law 0) - C)) :=
    hm0.eventually (gt_mem_nhds (lt_min one_pos (exp_pos _)))
  obtain ⟨Θ, hΘ⟩ := (hm.and e1).exists_forall_of_atTop
  obtain ⟨φ, hφ, θ, hθ, h2⟩ := hb (max Θ 0) (le_max_right _ _)
  refine ⟨φ, hφ, θ, hθ.1, fun φ' hφ' θ' hθ' => ?_⟩
  rcases le_total θ' (max Θ 0) with h | h
  · exact h2 φ' hφ' θ' ⟨hθ', h⟩
  · obtain ⟨⟨a1, a2⟩, a3⟩ := hΘ θ' ((le_max_left _ _).trans h)
    have b1 := hC φ' hφ' _ (hF θ' hθ') _ a1 (a3.le.trans (min_le_left _ _)) a2
    have b2 := (log_le_log a1 (a3.le.trans (min_le_right _ _))).trans_eq (log_exp _)
    exact (by linarith : d.logLik φ' (law θ') ≤ d.logLik φ₀ (law 0)).trans (h2 φ₀ hφ₀ 0 ⟨le_rfl, le_max_right _ _⟩)

/-- **Theorem 17** of `frailty.rst`, the gamma. With units inspected, if no direction separates and none is
gathering, some group is held, and for a Weibull some unit is a failure or was inspected with `L > 0`,
there is a best answer over all parameters and all variances `θ ≥ 0`. -/
theorem gamma_inspected_all {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) (hg : ∀ v, ¬ Gathers d v) (hh : ∃ g, Held d g) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (gammaLaw θ') ≤ d.logLik φ (gammaLaw θ) := by
  obtain ⟨C, hC⟩ := inspected_uniform ha.legal hg hh
  exact inspected_all (fun _ h => gammaLaw_isFrailty h) gamma_spreads hC fun Θ hΘ =>
    gamma_inspected_best ha hb hs hn isCompact_Icc ⟨0, le_rfl, hΘ⟩ fun _ h => h.1

/-- **Theorem 17**, the lognormal. -/
theorem lognormal_inspected_all {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) (hg : ∀ v, ¬ Gathers d v) (hh : ∃ g, Held d g) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (lognormalLaw θ') ≤ d.logLik φ (lognormalLaw θ) := by
  obtain ⟨C, hC⟩ := inspected_uniform ha.legal hg hh
  exact inspected_all (fun θ _ => lognormalLaw_isFrailty θ) lognormal_spreads hC fun Θ hΘ =>
    lognormal_inspected_best ha hb hs hn isCompact_Icc ⟨0, le_rfl, hΘ⟩ fun _ h => h.1

/-- **Theorem 17a** of `frailty.rst`, the gamma. *(Every held group with a failure.)* Then it is enough that no
direction is gathering along which the shape rises; for an Exponential, which has none, nothing is
asked of gathering directions. -/
theorem gamma_inspected_failures {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) (hg : ∀ v, Gathers d v → ∀ k, d.shape = some k → v k ≤ 0) (hh : ∃ g, Held d g)
    (hf : ∀ g, Held d g → ∃ i, d.group i = g ∧ ∃ y o, d.unit i = .failed y o) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (gammaLaw θ') ≤ d.logLik φ (gammaLaw θ) := by
  obtain ⟨C, hC⟩ := inspected_uniform' ha.legal hg hh hf
  exact inspected_all (fun _ h => gammaLaw_isFrailty h) gamma_spreads hC fun Θ hΘ =>
    gamma_inspected_best ha hb hs hn isCompact_Icc ⟨0, le_rfl, hΘ⟩ fun _ h => h.1

/-- **Theorem 17a**, the lognormal. -/
theorem lognormal_inspected_failures {d : Inspected κ ι γ} (ha : Aged d) (hb : SaysShape d) (hs : Spans d)
    (hn : ∀ v, ¬ Separates d v) (hg : ∀ v, Gathers d v → ∀ k, d.shape = some k → v k ≤ 0) (hh : ∃ g, Held d g)
    (hf : ∀ g, Held d g → ∃ i, d.group i = g ∧ ∃ y o, d.unit i = .failed y o) :
    ∃ φ ∈ d.range, ∃ θ, 0 ≤ θ ∧ ∀ φ' ∈ d.range, ∀ θ', 0 ≤ θ' →
      d.logLik φ' (lognormalLaw θ') ≤ d.logLik φ (lognormalLaw θ) := by
  obtain ⟨C, hC⟩ := inspected_uniform' ha.legal hg hh hf
  exact inspected_all (fun θ _ => lognormalLaw_isFrailty θ) lognormal_spreads hC fun Θ hΘ =>
    lognormal_inspected_best ha hb hs hn isCompact_Icc ⟨0, le_rfl, hΘ⟩ fun _ h => h.1

#print axioms held_iff
#print axioms gamma_inspected_all
#print axioms lognormal_inspected_all
#print axioms gamma_inspected_failures
#print axioms lognormal_inspected_failures

end Surpyval.FrailtyInspectedEnd
