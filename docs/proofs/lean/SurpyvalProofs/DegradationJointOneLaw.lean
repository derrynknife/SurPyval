/-
A joint model has no best answer where one Weibull law puts every failure at its own age:
Theorem 19 (b) of docs/proofs/degradation_joint.rst, in one stage and in two.
-/
import SurpyvalProofs.DegradationJointSeparation

namespace Surpyval.DegradationJointOneLaw

open MeasureTheory Set
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife
open Surpyval.DegradationJointSeparation

variable {ο : Type*} [Fintype ο] [DecidableEq ο]

/-- The law of mode `o` that has the age `m` for an item agrees with its record: a failure by `o` at
`m`, or in an interval that holds `m`, and nothing seen past `m`. A failure by another mode is an
item still running to `o`; one by a mode that is not known may be either, if there are others. -/
def Fits (o : ο) (m : ℝ) : JointLife ο → Prop
  | .failed t (some q) => (q = o ∧ t = m) ∨ (q ≠ o ∧ t ≤ m)
  | .failed t none => t = m ∨ (t ≤ m ∧ ∃ q, q ≠ o)
  | .between l u (some q) => (q = o ∧ l ≤ m ∧ m ≤ u) ∨ (q ≠ o ∧ u ≤ m)
  | .between l u none => (l ≤ m ∧ m ≤ u) ∨ (u ≤ m ∧ ∃ q, q ≠ o)
  | .running s => s ≤ m

/-- The item failed at the known age `m`, by `o` or by a mode that is not known. -/
def Exact (o : ο) (m : ℝ) (life : JointLife ο) : Prop :=
  life = .failed m (some o) ∨ life = .failed m none

section Life

variable {w : JointWay} {A B : ο → ℝ} {E : ο → ℝ → ℝ} {o : ο} {m β : ℝ}

/-- The laws on the way: mode `o`'s cumulative hazard is `(t / m) ^ β`, that of the others `t`. -/
structure Gathers (w : JointWay) (A B : ο → ℝ) (E : ο → ℝ → ℝ) (o : ο) (m β : ℝ) : Prop where
  cum : ∀ t, 0 ≤ t → jointCum w (A o) (B o) (E o) t = (t / m) ^ β
  haz : ∀ t, 0 ≤ t → jointHaz w (A o) (B o) (E o) t = β / m * (t / m) ^ (β - 1)
  cum' : ∀ q, q ≠ o → ∀ t, 0 ≤ t → jointCum w (A q) (B q) (E q) t = t
  haz' : ∀ q, q ≠ o → ∀ t, 0 ≤ t → jointHaz w (A q) (B q) (E q) t = 1

/-- The number of the other modes. -/
noncomputable def others (o : ο) : ℝ := ((Finset.univ.erase o).card : ℝ)

theorem others_nonneg (o : ο) : 0 ≤ others o := Nat.cast_nonneg _

theorem others_pos (h : ∃ q, q ≠ o) : 0 < others o := by
  obtain ⟨q, hq⟩ := h
  exact Nat.cast_pos.2 (Finset.card_pos.2 ⟨q, by simp [hq]⟩)

theorem Gathers.surv (h : Gathers w A B E o m β) {t : ℝ} (ht : 0 ≤ t) :
    jointSurv w A B E t = Real.exp (-(t / m) ^ β) * Real.exp (-(others o * t)) := by
  rw [jointSurv, ← Real.exp_add, ← Finset.add_sum_erase _ _ (Finset.mem_univ o), h.cum t ht,
    Finset.sum_congr rfl fun q hq => h.cum' q (Finset.ne_of_mem_erase hq) t ht,
    Finset.sum_const, nsmul_eq_mul, others]
  congr 1; ring

theorem Gathers.surv_ge (h : Gathers w A B E o m β) (hm : 0 < m) (hβ : 1 ≤ β) {t : ℝ} (ht : 0 ≤ t)
    (htm : t ≤ m) : Real.exp (-1) * Real.exp (-(others o * t)) ≤ jointSurv w A B E t := by
  rw [h.surv ht]
  gcongr
  exact Real.rpow_le_one (by positivity) ((div_le_one hm).2 htm) (by linarith)

omit [Fintype ο] in
theorem Gathers.haz_nonneg (h : Gathers w A B E o m β) (hm : 0 < m) (hβ : 1 ≤ β) (q : ο) {t : ℝ}
    (ht : 0 ≤ t) : 0 ≤ jointHaz w (A q) (B q) (E q) t := by
  by_cases hq : q = o
  · subst hq; rw [h.haz t ht]; positivity
  · rw [h.haz' q hq t ht]; exact zero_le_one

/-- The chance of mode `o` alone to fail in an interval that holds `m` stays above 0. -/
theorem alone (hm : 0 < m) {l u : ℝ} (hl : 0 ≤ l) (hlu : l < u) (h1 : l ≤ m) (h2 : m ≤ u) :
    ∃ c : ℝ, 0 < c ∧ ∀ β : ℝ, 1 ≤ β →
      c ≤ Real.exp (-(l / m) ^ β) - Real.exp (-(u / m) ^ β) := by
  rcases h1.eq_or_lt with rfl | h1
  · refine ⟨Real.exp (-1) - Real.exp (-(u / l)), sub_pos.2 (Real.exp_lt_exp.2 ?_), fun β hβ => ?_⟩
    · have : 1 < u / l := (one_lt_div hm).2 hlu
      linarith
    · have h3 : u / l ≤ (u / l) ^ β :=
        Real.self_le_rpow_of_one_le ((one_le_div hm).2 h2) hβ
      rw [div_self hm.ne', Real.one_rpow]
      gcongr
  · refine ⟨Real.exp (-(l / m)) - Real.exp (-1), sub_pos.2 (Real.exp_lt_exp.2 ?_), fun β hβ => ?_⟩
    · have : l / m < 1 := (div_lt_one hm).2 h1
      linarith
    · have h3 : (l / m) ^ β ≤ l / m :=
        Real.rpow_le_self_of_le_one (by positivity) ((div_le_one hm).2 h1.le) hβ
      have h4 : 1 ≤ (u / m) ^ β := Real.one_le_rpow ((one_le_div hm).2 h2) (by linarith)
      gcongr

theorem integral_alone (hβ : 1 ≤ β) (l u : ℝ) :
    ∫ x in l..u, β / m * (x / m) ^ (β - 1) * Real.exp (-(x / m) ^ β)
      = Real.exp (-(l / m) ^ β) - Real.exp (-(u / m) ^ β) := by
  have h1 : ∀ x : ℝ, HasDerivAt (fun x : ℝ => -Real.exp (-(x / m) ^ β))
      (β / m * (x / m) ^ (β - 1) * Real.exp (-(x / m) ^ β)) x := by
    intro x
    have h2 : HasDerivAt (fun x : ℝ => (x / m) ^ β) (1 / m * β * (x / m) ^ (β - 1)) x :=
      ((hasDerivAt_id x).div_const m).rpow_const (Or.inr hβ)
    refine h2.fun_neg.exp.fun_neg.congr_deriv ?_
    ring
  have hc : Continuous fun x : ℝ => β / m * (x / m) ^ (β - 1) * Real.exp (-(x / m) ^ β) := by
    have e1 : Continuous fun x : ℝ => (x / m) ^ (β - 1) :=
      (continuous_id.div_const m).rpow_const fun _ => Or.inr (by linarith)
    have e2 : Continuous fun x : ℝ => (x / m) ^ β :=
      (continuous_id.div_const m).rpow_const fun _ => Or.inr (by linarith)
    fun_prop
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => h1 x) (hc.intervalIntegrable _ _)]
  ring

/-- On the way what a life adds stays above a number above 0, and grows with `β` where the item
failed at the law's own age. -/
theorem life_gathers (o : ο) (hm : 0 < m) {life : JointLife ο} (hl : LifeSound life)
    (hf : Fits o m life) :
    ∃ c : ℝ, 0 < c ∧ ∀ (w : JointWay) (A B : ο → ℝ) (E : ο → ℝ → ℝ) (β : ℝ), 1 ≤ β →
      Gathers w A B E o m β → c ≤ jointLifeTerm w A B E life ∧
        (Exact o m life → c * β ≤ jointLifeTerm w A B E life) := by
  have hN := others_nonneg o
  -- a failure at a known age, by the hazard that it adds
  have key : ∀ t : ℝ, 0 < t → t ≤ m → ∀ H : (JointWay → (ο → ℝ) → (ο → ℝ) → (ο → ℝ → ℝ) → ℝ),
      (∃ c : ℝ, 0 < c ∧ ∀ w A B E β, 1 ≤ β → Gathers w A B E o m β →
        c ≤ H w A B E ∧ (t = m → c * β ≤ H w A B E ∨ ¬ Exact o m life)) →
      ∃ c : ℝ, 0 < c ∧ ∀ w A B E β, 1 ≤ β → Gathers w A B E o m β →
        c ≤ H w A B E * jointSurv w A B E t ∧
        (t = m → c * β ≤ H w A B E * jointSurv w A B E t ∨ ¬ Exact o m life) := by
    rintro t ht htm H ⟨c, hc, h⟩
    refine ⟨c * (Real.exp (-1) * Real.exp (-(others o * t))), by positivity,
      fun w A B E β hβ hG => ?_⟩
    obtain ⟨h1, h2⟩ := h w A B E β hβ hG
    have h3 := hG.surv_ge hm hβ ht.le htm
    refine ⟨mul_le_mul h1 h3 (by positivity) (hc.le.trans h1), fun he => (h2 he).imp_left
      fun h4 => ?_⟩
    calc c * (Real.exp (-1) * Real.exp (-(others o * t))) * β
        = c * β * (Real.exp (-1) * Real.exp (-(others o * t))) := by ring
      _ ≤ _ := mul_le_mul h4 h3 (by positivity) (hc.le.trans h1)
  have own : ∀ w A B E β, 1 ≤ β → Gathers w A B E o m β →
      1 / m * β ≤ jointHaz w (A o) (B o) (E o) m := fun w A B E β _ hG => by
    rw [hG.haz m hm.le, div_self hm.ne', Real.one_rpow, mul_one]
    exact le_of_eq (by ring)
  cases life with
  | running s =>
    refine ⟨Real.exp (-1) * Real.exp (-(others o * s)), by positivity, fun w A B E β hβ hG =>
      ⟨hG.surv_ge hm hβ hl hf, fun h => ?_⟩⟩
    rcases h with h | h <;> cases h
  | failed t q =>
    have ht : 0 < t := hl
    cases q with
    | some q =>
      by_cases hq : q = o
      · subst hq
        have htm : t = m := hf.elim (fun h => h.2) fun h => absurd rfl h.1
        subst htm
        obtain ⟨c, hc, h⟩ := key t ht le_rfl (fun w A B E => jointHaz w (A q) (B q) (E q) t)
          ⟨1 / t, by positivity, fun w A B E β hβ hG => ⟨(le_mul_of_one_le_right
            (by positivity) hβ).trans (own w A B E β hβ hG), fun _ => Or.inl (own w A B E β hβ hG)⟩⟩
        exact ⟨c, hc, fun w A B E β hβ hG => ⟨(h w A B E β hβ hG).1, fun he =>
            ((h w A B E β hβ hG).2 rfl).resolve_right (not_not.2 he)⟩⟩
      · have htm : t ≤ m := hf.elim (fun h => absurd h.1 hq) fun h => h.2
        have hne : ¬ Exact o m (.failed t (some q)) := by
          rintro (h | h)
          · simp only [JointLife.failed.injEq, Option.some.injEq] at h; exact hq h.2
          · simp at h
        obtain ⟨c, hc, h⟩ := key t ht htm (fun w A B E => jointHaz w (A q) (B q) (E q) t)
          ⟨1, one_pos, fun w A B E β _ hG => ⟨(hG.haz' q hq t ht.le).ge, fun _ => Or.inr hne⟩⟩
        exact ⟨c, hc, fun w A B E β hβ hG => ⟨(h w A B E β hβ hG).1, fun he => absurd he hne⟩⟩
    | none =>
      have hsum : ∀ w A B E β, 1 ≤ β → Gathers w A B E o m β → ∀ q,
          jointHaz w (A q) (B q) (E q) t ≤ ∑ q, jointHaz w (A q) (B q) (E q) t :=
        fun w A B E β hβ hG q => Finset.single_le_sum
          (f := fun q => jointHaz w (A q) (B q) (E q) t)
          (fun q _ => hG.haz_nonneg hm hβ q ht.le) (Finset.mem_univ q)
      by_cases htm : t = m
      · subst htm
        obtain ⟨c, hc, h⟩ := key t ht le_rfl (fun w A B E => ∑ q, jointHaz w (A q) (B q) (E q) t)
          ⟨1 / t, by positivity, fun w A B E β hβ hG => ⟨(le_mul_of_one_le_right
            (by positivity) hβ).trans ((own w A B E β hβ hG).trans (hsum w A B E β hβ hG o)),
            fun _ => Or.inl ((own w A B E β hβ hG).trans (hsum w A B E β hβ hG o))⟩⟩
        exact ⟨c, hc, fun w A B E β hβ hG => ⟨(h w A B E β hβ hG).1, fun he =>
            ((h w A B E β hβ hG).2 rfl).resolve_right (not_not.2 he)⟩⟩
      · obtain ⟨htm', q, hq⟩ := hf.resolve_left htm
        have hne : ¬ Exact o m (.failed t (none : Option ο)) := by
          rintro (h | h)
          · simp at h
          · simp only [JointLife.failed.injEq, and_true] at h; exact htm h
        obtain ⟨c, hc, h⟩ := key t ht htm' (fun w A B E => ∑ q, jointHaz w (A q) (B q) (E q) t)
          ⟨1, one_pos, fun w A B E β hβ hG =>
            ⟨(hG.haz' q hq t ht.le).ge.trans (hsum w A B E β hβ hG q), fun _ => Or.inr hne⟩⟩
        exact ⟨c, hc, fun w A B E β hβ hG => ⟨(h w A B E β hβ hG).1, fun he => absurd he hne⟩⟩
  | between l u q =>
    obtain ⟨h0, hlu⟩ := (show 0 ≤ l ∧ l < u from hl)
    have hu0 : 0 < u := h0.trans_lt hlu
    have hne : ¬ Exact o m (.between l u q) := by rintro (h | h) <;> cases h
    suffices h : ∃ c : ℝ, 0 < c ∧ ∀ w A B E β, 1 ≤ β → Gathers w A B E o m β →
        c ≤ jointLifeTerm w A B E (.between l u q) by
      obtain ⟨c, hc, h⟩ := h
      exact ⟨c, hc, fun w A B E β hβ hG => ⟨h w A B E β hβ hG, fun he => absurd he hne⟩⟩
    have hR : ∀ x, x ≤ u → Real.exp (-(others o * u)) ≤ Real.exp (-(others o * x)) := fun x hx =>
      Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left hx hN))
    cases q with
    | none =>
      by_cases h12 : l ≤ m ∧ m ≤ u
      · obtain ⟨c, hc, h⟩ := alone hm h0 hlu h12.1 h12.2
        refine ⟨c * Real.exp (-(others o * u)), by positivity, fun w A B E β hβ hG => ?_⟩
        simp only [jointLifeTerm]
        rw [hG.surv h0, hG.surv hu0.le]
        calc c * Real.exp (-(others o * u))
            ≤ (Real.exp (-(l / m) ^ β) - Real.exp (-(u / m) ^ β)) * Real.exp (-(others o * u)) := by
              gcongr; exact h β hβ
          _ ≤ _ := by
              have := mul_le_mul_of_nonneg_left (hR l hlu.le) (Real.exp_pos (-(l / m) ^ β)).le
              linarith
      · obtain ⟨hum, hq⟩ := hf.resolve_left h12
        have hNp := others_pos hq
        refine ⟨Real.exp (-1) * (Real.exp (-(others o * l)) - Real.exp (-(others o * u))),
          mul_pos (Real.exp_pos _) (sub_pos.2 (Real.exp_lt_exp.2 (by nlinarith))),
          fun w A B E β hβ hG => ?_⟩
        simp only [jointLifeTerm]
        rw [hG.surv h0, hG.surv hu0.le]
        have e1 : Real.exp (-1) ≤ Real.exp (-(u / m) ^ β) := Real.exp_le_exp.2 (neg_le_neg
          (Real.rpow_le_one (by positivity) ((div_le_one hm).2 hum) (by linarith)))
        have e2 : Real.exp (-(u / m) ^ β) ≤ Real.exp (-(l / m) ^ β) := Real.exp_le_exp.2 (neg_le_neg
          (Real.rpow_le_rpow (by positivity) (by gcongr) (by linarith)))
        have e3 := sub_nonneg.2 (hR l hlu.le)
        nlinarith [mul_le_mul_of_nonneg_right e1 e3,
          mul_le_mul_of_nonneg_right e2 (Real.exp_pos (-(others o * l))).le]
    | some q =>
      by_cases hq : q = o
      · subst hq
        obtain ⟨hlm, hmu⟩ : l ≤ m ∧ m ≤ u := hf.elim (fun h => h.2) fun h => absurd rfl h.1
        obtain ⟨c, hc, h⟩ := alone hm h0 hlu hlm hmu
        refine ⟨c * Real.exp (-(others q * u)), by positivity, fun w A B E β hβ hG => ?_⟩
        have hc1 : Continuous fun x : ℝ => (x / m) ^ (β - 1) :=
          (continuous_id.div_const m).rpow_const fun _ => Or.inr (by linarith)
        have hc2 : Continuous fun x : ℝ => (x / m) ^ β :=
          (continuous_id.div_const m).rpow_const fun _ => Or.inr (by linarith)
        have e1 : jointLifeTerm w A B E (.between l u (some q)) = ∫ x in l..u,
            β / m * (x / m) ^ (β - 1) * (Real.exp (-(x / m) ^ β) * Real.exp (-(others q * x))) := by
          refine intervalIntegral.integral_congr fun x hx => ?_
          rw [uIcc_of_le hlu.le] at hx
          have hx0 := h0.trans hx.1
          simp only [hG.haz x hx0, hG.surv hx0]
        rw [e1]
        calc c * Real.exp (-(others q * u))
            ≤ (Real.exp (-(l / m) ^ β) - Real.exp (-(u / m) ^ β)) * Real.exp (-(others q * u)) := by
              gcongr; exact h β hβ
          _ = ∫ x in l..u, β / m * (x / m) ^ (β - 1) * Real.exp (-(x / m) ^ β)
                * Real.exp (-(others q * u)) := by
              rw [intervalIntegral.integral_mul_const, integral_alone hβ]
          _ ≤ _ := by
              refine intervalIntegral.integral_mono_on hlu.le
                (Continuous.intervalIntegrable (by fun_prop) _ _)
                (Continuous.intervalIntegrable (by fun_prop) _ _) fun x hx => ?_
              have hx0 := h0.trans hx.1
              rw [mul_assoc]
              have := hR x hx.2
              gcongr
      · have hum : u ≤ m := hf.elim (fun h => absurd h.1 hq) fun h => h.2
        refine ⟨(u - l) * (Real.exp (-1) * Real.exp (-(others o * u))),
          mul_pos (sub_pos.2 hlu) (by positivity), fun w A B E β hβ hG => ?_⟩
        have hc2 : Continuous fun x : ℝ => (x / m) ^ β :=
          (continuous_id.div_const m).rpow_const fun _ => Or.inr (by linarith)
        have e1 : jointLifeTerm w A B E (.between l u (some q)) = ∫ x in l..u,
            Real.exp (-(x / m) ^ β) * Real.exp (-(others o * x)) := by
          refine intervalIntegral.integral_congr fun x hx => ?_
          rw [uIcc_of_le hlu.le] at hx
          have hx0 := h0.trans hx.1
          simp only [hG.haz' q hq x hx0, hG.surv hx0, one_mul]
        rw [e1, ← smul_eq_mul, ← intervalIntegral.integral_const]
        refine intervalIntegral.integral_mono_on hlu.le intervalIntegrable_const
          (Continuous.intervalIntegrable (by fun_prop) _ _) fun x hx => ?_
        have hx0 := h0.trans hx.1
        have e2 := hG.surv_ge hm hβ hx0 (hx.2.trans hum)
        rw [hG.surv hx0] at e2
        exact (mul_le_mul_of_nonneg_left (hR x hx.2) (Real.exp_pos _).le).trans e2

end Life

/-! ### The way -/

variable {ι κ μ ρ Λ ζ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ]

/-- The marker's parameters those of `p`, no effect of the marker, mode `o` with the shape `β` and
the ages `exp (a + δ ⬝ z)`, the other modes with a constant hazard of 1. -/
noncomputable def gathered (w : JointWay) (p : JointParameters ι κ μ ρ Λ ζ ο) (o : ο) (a : ℝ)
    (δ : ζ → ℝ) (β : ℝ) : JointParameters ι κ μ ρ Λ ζ ο :=
  { p with
    scale := Function.update (fun _ => 1) o (Real.exp a)
    shape := Function.update (fun _ => 1) o β
    effect := Function.update (fun _ => 0) o (-(pace w β • δ))
    link := fun _ _ => 0 }

omit [DecidableEq ι] [Fintype ρ] [Fintype ο] in
theorem gathered_gathers (w : JointWay) (p : JointParameters ι κ μ ρ Λ ζ ο) (o : ο) (a : ℝ)
    (δ : ζ → ℝ) {β : ℝ} (hβ : 1 ≤ β) (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) :
    Gathers w (gathered w p o a δ β).scale (gathered w p o a δ β).shape
      (jointExponent (gathered w p o a δ β) i θ) o
      (Real.exp (a + dotProduct δ i.covariate)) β := by
  set x := dotProduct δ i.covariate with hx
  have hb : 0 < β := by linarith
  have hs : (gathered w p o a δ β).scale o = Real.exp a := by simp [gathered]
  have hh : (gathered w p o a δ β).shape o = β := by simp [gathered]
  have he : ∀ t, jointExponent (gathered w p o a δ β) i θ o t = -(pace w β * x) := fun t => by
    simp only [jointExponent, gathered, Function.update_self, neg_dotProduct, smul_dotProduct,
      smul_eq_mul, zero_mul, Finset.sum_const_zero, add_zero, hx]
  have hpow : Real.exp a ^ (-β) = Real.exp (-(a * β)) := by
    rw [← Real.exp_mul]; congr 1; ring
  have hm : ∀ t : ℝ, 0 ≤ t → ∀ b : ℝ, (t / Real.exp (a + x)) ^ b = t ^ b * Real.exp (-((a + x) * b)) :=
    fun t ht b => by
      rw [Real.div_rpow ht (Real.exp_pos _).le, ← Real.exp_mul, Real.exp_neg, div_eq_mul_inv]
  have hd : β / Real.exp (a + x) = β * Real.exp (-(a + x)) := by rw [Real.exp_neg, div_eq_mul_inv]
  constructor
  · intro t ht
    rw [hs, hh, hm t ht]
    cases w
    · simp only [jointCum, he, hpow, pace]
      rw [intervalIntegral.integral_mul_const, intervalIntegral.integral_const_mul,
        integral_rpow (Or.inl (by linarith)), sub_add_cancel, Real.zero_rpow hb.ne', sub_zero]
      have : Real.exp (-((a + x) * β)) = Real.exp (-(a * β)) * Real.exp (-(β * x)) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [this]; field_simp
    · simp only [jointCum, he, pace, one_mul]
      rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero, ← hm t ht]
      congr 1
      rw [Real.exp_neg, Real.exp_add]; field_simp
  · intro t ht
    rw [hs, hh, hm t ht, hd]
    cases w
    · simp only [jointHaz, he, hpow, pace]
      have : Real.exp (-(a * β)) * Real.exp (-(β * x))
          = Real.exp (-(a + x)) * Real.exp (-((a + x) * (β - 1))) := by
        rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
      linear_combination β * t ^ (β - 1) * this
    · simp only [jointHaz, he, hpow, pace, one_mul]
      rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero,
        Real.mul_rpow ht (Real.exp_pos _).le, ← Real.exp_mul]
      have : Real.exp (-(a * β)) * (Real.exp (-x * (β - 1)) * Real.exp (-x))
          = Real.exp (-(a + x)) * Real.exp (-((a + x) * (β - 1))) := by
        rw [← Real.exp_add, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
      linear_combination β * t ^ (β - 1) * this
  all_goals
    intro q hq t ht
    have h1 : (gathered w p o a δ β).scale q = 1 := by simp [gathered, hq]
    have h2 : (gathered w p o a δ β).shape q = 1 := by simp [gathered, hq]
    have h3 : jointExponent (gathered w p o a δ β) i θ q = fun _ => 0 := by
      funext t; simp [jointExponent, gathered, hq]
    rw [h1, h2, h3]
    cases w <;> simp [jointCum, jointHaz]

omit [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] in
theorem gathered_valid (w : JointWay) {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid) (o : ο)
    (a : ℝ) (δ : ζ → ℝ) {β : ℝ} (hβ : 1 ≤ β) : (gathered w p o a δ β).Valid := by
  refine ⟨hp.cov, hp.noise, fun q => ?_, fun q => ?_⟩
  · by_cases h : q = o
    · subst h; simp [gathered, Real.exp_pos]
    · simp [gathered, h]
  · by_cases h : q = o
    · subst h; simp [gathered]; linarith
    · simp [gathered, h]

/-- A product whose factors stay above numbers above 0, and one of which grows with `β`, has no
upper limit. -/
theorem prod_grows {I : Type*} [Fintype I] {F : ℝ → I → ℝ≥0∞} {c : I → ℝ≥0∞} {g : I → Prop}
    (hc : ∀ i, c i ≠ 0) (h : ∀ β, 1 ≤ β → ∀ i, c i ≤ F β i)
    (h' : ∀ β, 1 ≤ β → ∀ i, g i → c i * ENNReal.ofReal β ≤ F β i) (hg : ∃ i, g i) (M : ℝ≥0∞)
    (hM : M < ⊤) : ∃ β : ℝ, 1 ≤ β ∧ M < ∏ i, F β i := by
  classical
  obtain ⟨i, hi⟩ := hg
  have hP : ∏ i, c i ≠ 0 := Finset.prod_ne_zero_iff.2 fun i _ => hc i
  have hkey : ∀ β, 1 ≤ β → (∏ i, c i) * ENNReal.ofReal β ≤ ∏ i, F β i := fun β hβ => by
    rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i),
      ← Finset.mul_prod_erase _ (F β) (Finset.mem_univ i), mul_right_comm]
    gcongr with j _
    · exact h' β hβ i hi
    · exact h β hβ j
  by_cases hT : ∏ i, c i = ⊤
  · refine ⟨1, le_rfl, lt_of_lt_of_le ?_ (hkey 1 le_rfl)⟩
    rw [hT]; simpa using hM
  · let r := (∏ i, c i).toReal
    have hr : 0 < r := ENNReal.toReal_pos hP hT
    refine ⟨max 1 ((M.toReal + 1) / r), le_max_left _ _,
      lt_of_lt_of_le ?_ (hkey _ (le_max_left _ _))⟩
    rw [← ENNReal.ofReal_toReal hT, ← ENNReal.ofReal_mul hr.le]
    conv_lhs => rw [← ENNReal.ofReal_toReal hM.ne]
    rw [ENNReal.ofReal_lt_ofReal_iff_of_nonneg ENNReal.toReal_nonneg]
    calc M.toReal < M.toReal + 1 := by linarith
      _ = r * ((M.toReal + 1) / r) := by field_simp
      _ ≤ r * max 1 ((M.toReal + 1) / r) := mul_le_mul_of_nonneg_left (le_max_right _ _) hr.le

/-- **Theorem 19 (b)** of degradation_joint.rst. (None: one law.) If some item failed at a known age,
and the ages `exp (a + δ ⬝ z)` agree with the records of mode `o` (`Fits`: every failure at its own
age or in its interval, no item seen past it), `L` has no upper limit, whatever the marker's
parameters are held at. Late entry and right truncation are allowed, and a singular covariance. -/
theorem joint_none_one_law {I : Type*} [Fintype I] (w : JointWay)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (o : ο) (a : ℝ) (δ : ζ → ℝ)
    (hf : ∀ i, Fits o (Real.exp (a + dotProduct δ (d i).covariate)) (d i).life)
    (he : ∃ i, Exact o (Real.exp (a + dotProduct δ (d i).covariate)) (d i).life)
    {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid) (M : ℝ≥0∞) (hM : M < ⊤) :
    ∃ β : ℝ, 1 ≤ β ∧ (gathered w p o a δ β).Valid ∧ M < jointLikelihood w d (gathered w p o a δ β) := by
  choose c hc hle using fun i => life_gathers o (Real.exp_pos _) (hd i).life (hf i)
  let R : I → ℝ≥0∞ := fun i => ∫⁻ θ, ENNReal.ofReal (jointReadings p (d i) θ) ∂(jointPaths p (d i))
  have hR : ∀ i, R i ≠ 0 := fun i =>
    have h1 : Measurable fun θ : EuclideanSpace ℝ ι => jointReadings p (d i) θ :=
      (jointReadings_meas p (d i)).comp (by fun_prop)
    (integral_rises (P := jointPaths p (d i)) h1 h1 fun θ => jointReadings_pos hp.noise _ _).1
  have hge : ∀ β i (k : ℝ), 0 ≤ k → (∀ θ, k ≤ jointLifeTerm w (gathered w p o a δ β).scale
      (gathered w p o a δ β).shape (jointExponent (gathered w p o a δ β) (d i) θ) (d i).life) →
      ENNReal.ofReal k * R i ≤ jointSeen w (gathered w p o a δ β) (d i) := fun β i k hk h => by
    rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_mono fun θ => ?_
    rw [← ENNReal.ofReal_mul hk, mul_comm k]
    exact ENNReal.ofReal_le_ofReal
      (mul_le_mul_of_nonneg_left (h _) (jointReadings_pos hp.noise _ _).le)
  obtain ⟨β, hβ, h⟩ := prod_grows (F := fun β i => jointSeen w (gathered w p o a δ β) (d i))
    (c := fun i => ENNReal.ofReal (c i) * R i)
    (fun i => mul_ne_zero (ENNReal.ofReal_pos.2 (hc i)).ne' (hR i))
    (fun β hβ i => hge β i _ (hc i).le fun θ =>
      (hle i _ _ _ _ β hβ (gathered_gathers w p o a δ hβ (d i) θ)).1)
    (g := fun i => Exact o (Real.exp (a + dotProduct δ (d i).covariate)) (d i).life)
    (fun β hβ i hi => by
      rw [mul_right_comm, ← ENNReal.ofReal_mul (hc i).le]
      exact hge β i _ (by have := (hc i).le; positivity) fun θ =>
        (hle i _ _ _ _ β hβ (gathered_gathers w p o a δ hβ (d i) θ)).2 hi) he M hM
  have hv := gathered_valid w hp o a δ hβ
  exact ⟨β, hβ, hv, h.trans_le (prod_jointSeen_le w hd hv)⟩

omit [DecidableEq ι] [Fintype ρ] in
/-- **Under Theorem 19 (two stages)** of degradation_joint.rst. (b) holds for the likelihood of the
lives, each given the path that stage one predicts. -/
theorem joint_two_stage_none_one_law {I : Type*} [Fintype I] (w : JointWay)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (o : ο) (a : ℝ) (δ : ζ → ℝ)
    (hf : ∀ i, Fits o (Real.exp (a + dotProduct δ (d i).covariate)) (d i).life)
    (he : ∃ i, Exact o (Real.exp (a + dotProduct δ (d i).covariate)) (d i).life) (θ : I → ι → ℝ)
    {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid) (M : ℝ≥0∞) (hM : M < ⊤) :
    ∃ β : ℝ, 1 ≤ β ∧ (gathered w p o a δ β).Valid ∧
      M < jointTwoStage w d θ (gathered w p o a δ β) := by
  choose c hc hle using fun i => life_gathers o (Real.exp_pos _) (hd i).life (hf i)
  obtain ⟨β, hβ, h⟩ := prod_grows (F := fun β i => ENNReal.ofReal
      (jointLifeTerm w (gathered w p o a δ β).scale (gathered w p o a δ β).shape
        (jointExponent (gathered w p o a δ β) (d i) (θ i)) (d i).life))
    (c := fun i => ENNReal.ofReal (c i)) (fun i => (ENNReal.ofReal_pos.2 (hc i)).ne')
    (fun β hβ i => ENNReal.ofReal_le_ofReal
      (hle i _ _ _ _ β hβ (gathered_gathers w p o a δ hβ (d i) (θ i))).1)
    (g := fun i => Exact o (Real.exp (a + dotProduct δ (d i).covariate)) (d i).life)
    (fun β hβ i hi => by
      rw [← ENNReal.ofReal_mul (hc i).le]
      exact ENNReal.ofReal_le_ofReal
        ((hle i _ _ _ _ β hβ (gathered_gathers w p o a δ hβ (d i) (θ i))).2 hi)) he M hM
  have hv := gathered_valid w hp o a δ hβ
  refine ⟨β, hβ, hv, h.trans_le (Finset.prod_le_prod fun i _ => ?_)⟩
  refine le_trans (le_of_eq (div_one _).symm) (ENNReal.div_le_div_left (ENNReal.ofReal_le_one.2 ?_) _)
  have h1 := jointSurv_le_one w hv.scale hv.shape
    (jointExponent (gathered w p o a δ β) (d i) (θ i)) (hd i).entry
  cases hu : (d i).untl with
  | none => simpa [jointInData] using h1
  | some r =>
    have := jointSurv_pos w (gathered w p o a δ β).scale (gathered w p o a δ β).shape
      (jointExponent (gathered w p o a δ β) (d i) (θ i)) r
    simp only [jointInData]
    linarith

#print axioms joint_none_one_law
#print axioms joint_two_stage_none_one_law

end Surpyval.DegradationJointOneLaw
