import SurpyvalProofs.AalenWeightsMean

/-!
# Survival curves with weights: the setting, and three facts about one outcome

For **Theorems 5 and 6** of `docs/proofs/aalen_weights.rst`. `Cohort` has units at risk with weights, and failures `a` of a unit (`unit a`), by one cause or by one of
several. `share a` is `wⱼ / r`, the leverage; `km` the weighted Kaplan-Meier curve, with ties as SurPyval has them, and `kmBefore` its value just before a time.
-/

open MeasureTheory Set

namespace Surpyval.AalenWeightsCurves

open Surpyval.AalenWeightsCounting

set_option linter.unusedSectionVars false

/-! ### Products and steps -/

section steps

variable {α : Type*} [DecidableEq α]

/-- What a product takes off step by step, in the order of the times `τ`. -/
lemma prod_steps (J : Finset α) (τ c : α → ℝ) (inj : Set.InjOn τ J) :
    ∏ i ∈ J, (1 - c i) = 1 - ∑ i ∈ J, c i * ∏ j ∈ J.filter (fun j => τ j < τ i), (1 - c j) := by
  induction J using Finset.induction_on_max_value τ with
  | empty => simp
  | insert a s ha hmax ih =>
    have lt : ∀ x ∈ s, τ x < τ a := fun x hx => lt_of_le_of_ne (hmax x hx) fun e =>
      ha ((inj (Finset.mem_coe.2 (Finset.mem_insert_of_mem hx)) (Finset.mem_coe.2 (Finset.mem_insert_self _ _)) e) ▸ hx)
    have fa : (insert a s).filter (fun j => τ j < τ a) = s := by
      rw [Finset.filter_insert, if_neg (lt_irrefl _), Finset.filter_true_of_mem lt]
    have fi : ∀ i ∈ s, (insert a s).filter (fun j => τ j < τ i) = s.filter fun j => τ j < τ i := fun i hi => by
      rw [Finset.filter_insert, if_neg (lt i hi).not_gt]
    rw [Finset.prod_insert ha, Finset.sum_insert ha, fa, Finset.sum_congr rfl fun i hi => by rw [fi i hi],
      ih (inj.mono (Finset.coe_subset.2 (Finset.subset_insert a s)))]
    ring

/-- An integral of `q` times a curve that falls by `d i` after each `τ i`. -/
lemma integral_steps (J : Finset α) {τ : α → ℝ} (d : α → ℝ) {q : ℝ → ℝ} {t : ℝ} (hτ : ∀ i ∈ J, 0 < τ i ∧ τ i ≤ t) (hq : IntegrableOn q (Ioc 0 t)) :
    ∫ s in Ioc 0 t, (1 - ∑ i ∈ J, if τ i < s then d i else 0) * q s = (∫ s in Ioc 0 t, q s) - ∑ i ∈ J, d i * ∫ s in Ioc (τ i) t, q s := by
  have e1 : ∀ i ∈ J, ∫ s in Ioc 0 t, (if τ i < s then d i else 0) * q s = d i * ∫ s in Ioc (τ i) t, q s := fun i hi => by
    have : (fun s => (if τ i < s then d i else 0) * q s) = (Ioi (τ i)).indicator fun s => d i * q s := by
      funext s; by_cases h : τ i < s <;> simp [indicator, h]
    rw [this, setIntegral_indicator measurableSet_Ioi, ← integral_const_mul]
    congr 2
    ext s; simp only [mem_inter_iff, mem_Ioc, mem_Ioi]
    exact ⟨fun h => ⟨h.2, h.1.2⟩, fun h => ⟨⟨(hτ i hi).1.trans h.1, h.2⟩, h.1⟩⟩
  have i1 : ∀ i ∈ J, IntegrableOn (fun s => (if τ i < s then d i else 0) * q s) (Ioc 0 t) := fun i _ => by
    have : (fun s => (if τ i < s then d i else 0) * q s) = (Ioi (τ i)).indicator fun s => d i * q s := by
      funext s; by_cases h : τ i < s <;> simp [indicator, h]
    rw [this]; exact Integrable.indicator (hq.const_mul (d i)) measurableSet_Ioi
  have e2 : (fun s => (1 - ∑ i ∈ J, if τ i < s then d i else 0) * q s) = fun s => q s - ∑ i ∈ J, (if τ i < s then d i else 0) * q s := by
    funext s; rw [sub_mul, one_mul, Finset.sum_mul]
  rw [e2, integral_sub hq (integrable_finsetSum _ i1), integral_finsetSum _ i1, Finset.sum_congr rfl e1]

end steps

/-! ### Two integrals that a hazard comes with -/

section hazard

variable {l : ℝ → ℝ} {t : ℝ}

/-- The cumulative hazard. -/
noncomputable def cum (l : ℝ → ℝ) (s : ℝ) : ℝ := ∫ u in Ioc 0 s, l u

lemma cum_eq {s : ℝ} (hs : 0 ≤ s) : cum l s = ∫ u in (0 : ℝ)..s, l u := (intervalIntegral.integral_of_le hs).symm

/-- The integral of the slope of a function that has one nearly everywhere and is absolutely continuous. -/
lemma integral_slope {G q : ℝ → ℝ} {u : ℝ} (hu : 0 ≤ u) (hut : u ≤ t) (hG : AbsolutelyContinuousOnInterval G 0 t)
    (hd : ∀ᵐ s, s ∈ Ioo 0 t → HasDerivAt G (q s) s) : ∫ s in Ioc u t, q s = G t - G u := by
  have h0 : (0 : ℝ) ≤ t := hu.trans hut
  have := (hG.mono (c := u) (d := t) (by rw [uIcc_of_le hut, uIcc_of_le h0]; exact Icc_subset_Icc hu le_rfl)).integral_deriv_eq_sub
  rw [← this, intervalIntegral.integral_of_le hut, ← integral_Ioc_eq_integral_Ioo.symm, ← integral_Ioc_eq_integral_Ioo.symm]
  refine setIntegral_congr_ae measurableSet_Ioo ?_
  filter_upwards [hd] with s hs h
  exact (hs ⟨hu.trans_lt h.1, h.2⟩).deriv.symm

lemma cum_ac (h0 : 0 ≤ t) (hl : IntegrableOn l (Ioc 0 t)) :
    AbsolutelyContinuousOnInterval (fun s => ∫ u in (0 : ℝ)..s, l u) 0 t ∧ ∀ᵐ s, s ∈ Ioo 0 t → HasDerivAt (fun s => ∫ u in (0 : ℝ)..s, l u) (l s) s := by
  have hi : IntervalIntegrable l volume 0 t := (intervalIntegrable_iff_integrableOn_Ioc_of_le h0).2 hl
  refine ⟨hi.absolutelyContinuousOnInterval_intervalIntegral (by simp), ?_⟩
  filter_upwards [hi.ae_hasDerivAt_integral] with s hs h
  exact hs (by rw [uIcc_of_le h0]; exact Ioo_subset_Icc_self h) 0 (by simp)

/-- `e^Λ` is absolutely continuous with `Λ`. -/
lemma exp_ac {L : ℝ → ℝ} (hL : AbsolutelyContinuousOnInterval L 0 t) : AbsolutelyContinuousOnInterval (fun s => Real.exp (L s)) 0 t := by
  obtain ⟨B, hB⟩ := hL.exists_bound
  have lip : LipschitzOnWith (Real.toNNReal (Real.exp B)) Real.exp (Iic B) := by
    refine Convex.lipschitzOnWith_of_nnnorm_deriv_le (fun x _ => Real.differentiableAt_exp) (fun x hx => ?_) (convex_Iic B)
    rw [Real.deriv_exp, ← NNReal.coe_le_coe, coe_nnnorm, Real.norm_of_nonneg (Real.exp_pos x).le, Real.coe_toNNReal _ (Real.exp_pos B).le]
    exact Real.exp_le_exp.2 hx
  exact lip.comp_absolutelyContinuousOnInterval (fun s hs => (le_abs_self _).trans (hB s hs)) hL

/-- What `e^Λ` gains from `u` to `t`. -/
lemma integral_exp_cum (hl : IntegrableOn l (Ioc 0 t)) {u : ℝ} (hu : 0 ≤ u) (hut : u ≤ t) :
    ∫ s in Ioc u t, l s * Real.exp (cum l s) = Real.exp (cum l t) - Real.exp (cum l u) := by
  have h0 := hu.trans hut
  obtain ⟨a, b⟩ := cum_ac h0 hl
  have := integral_slope hu hut (exp_ac a) (q := fun s => l s * Real.exp (∫ v in (0 : ℝ)..s, l v)) (by
    filter_upwards [b] with s hs h
    have := (hs h).exp
    rwa [mul_comm] at this)
  rw [cum_eq h0, cum_eq hu, ← this]
  exact setIntegral_congr_fun measurableSet_Ioc fun s hs => by simp only [cum_eq (hu.trans hs.1.le)]

variable {k : ℝ → ℝ}

/-- `F(s) = ∫ S λₖ`, the incidence of a cause with the hazard `k` where all causes together have the hazard `l`. -/
noncomputable def incidence (l k : ℝ → ℝ) (s : ℝ) : ℝ := ∫ u in Ioc 0 s, Real.exp (-cum l u) * k u

/-- `Q(s) = (F(t) - F(s)) / S(s)`: the chance of the cause by `t`, of one that lives at `s`. -/
noncomputable def chance (l k : ℝ → ℝ) (t s : ℝ) : ℝ := (incidence l k t - incidence l k s) / Real.exp (-cum l s)

lemma surv_integrable (h0 : 0 ≤ t) (hl : IntegrableOn l (Ioc 0 t)) (hk : IntegrableOn k (Ioc 0 t)) :
    IntegrableOn (fun u => Real.exp (-cum l u) * k u) (Ioc 0 t) := by
  obtain ⟨a, -⟩ := cum_ac h0 hl
  have ac := exp_ac (a.neg)
  obtain ⟨B, hB⟩ := ac.exists_bound
  have co := ac.continuousOn
  rw [uIcc_of_le h0] at co hB
  have e : EqOn (fun u => Real.exp (-cum l u)) (fun s => Real.exp ((-fun s => ∫ u in (0 : ℝ)..s, l u) s)) (Ioc 0 t) := fun s hs => by
    simp only [Pi.neg_apply, cum_eq hs.1.le]
  refine Integrable.bdd_mul (c := B) hk ?_ ((ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun s hs => ?_))
  · exact ((co.mono Ioc_subset_Icc_self).congr e).aestronglyMeasurable measurableSet_Ioc
  · have := e hs
    simp only at this
    rw [this]; exact hB s (Ioc_subset_Icc_self hs)

/-- `Q` falls by `λₖ - Q λ`: what is left of the integral of that from `u` to `t` is `Q(u)`. -/
lemma integral_chance (hl : IntegrableOn l (Ioc 0 t)) (hk : IntegrableOn k (Ioc 0 t)) {u : ℝ} (hu : 0 ≤ u) (hut : u ≤ t) :
    ∫ s in Ioc u t, (k s - chance l k t s * l s) = chance l k t u := by
  have h0 := hu.trans hut
  obtain ⟨a, b⟩ := cum_ac h0 hl
  have hs := surv_integrable h0 hl hk
  obtain ⟨a', b'⟩ := cum_ac h0 hs
  let L : ℝ → ℝ := fun s => ∫ u in (0 : ℝ)..s, l u
  let F : ℝ → ℝ := fun s => ∫ u in (0 : ℝ)..s, Real.exp (-cum l u) * k u
  let G : ℝ → ℝ := fun s => Real.exp (L s) * (F s + -F t)
  have cG : AbsolutelyContinuousOnInterval (fun _ : ℝ => -F t) 0 t :=
    (LipschitzWith.const (-F t)).lipschitzOnWith.absolutelyContinuousOnInterval
  have aG : AbsolutelyContinuousOnInterval G 0 t := (exp_ac a).mul (a'.add cG)
  have eq : ∀ s, 0 ≤ s → chance l k t s = -G s := fun s hs => by
    simp only [chance, incidence, G, F, L, cum_eq hs, intervalIntegral.integral_of_le hs, intervalIntegral.integral_of_le h0, Real.exp_neg]
    field_simp
    ring
  have := integral_slope (q := fun s => k s - chance l k t s * l s) hu hut aG (by
    filter_upwards [b, b'] with s h1 h2 h
    have d := ((h1 h).exp).mul ((h2 h).add_const (-F t))
    convert d using 1
    rw [eq s h.1.le, cum_eq h.1.le]
    simp only [G, F, L]
    have : Real.exp (∫ u in (0 : ℝ)..s, l u) * (Real.exp (-∫ u in (0 : ℝ)..s, l u) * k s) = k s := by rw [← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
    rw [this]; ring)
  rw [this, eq u hu]
  simp [G]

end hazard

end Surpyval.AalenWeightsCurves
