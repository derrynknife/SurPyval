import SurpyvalProofs.CoxWeightsInfluence
import SurpyvalProofs.CoxRows

/-!
# Breslow's and Efron's ties as shares

`docs/proofs/cox_weights.rst`: the setting for the rows of `CoxRows.lean`, with Breslow's ties and with Efron's, and Theorem 1 for each.
The scores are the slopes of the log partial likelihoods there.
-/

open Real Set Filter Topology Matrix Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxRows Surpyval.CoxWeightsSetting
open Surpyval.CoxWeightsInfluence

namespace Surpyval.CoxWeightsTies

variable {ι σ : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ}

/-- Breslow's ties: an event time is one share, with all failures and every unit at risk in full. -/
noncomputable def breslowShare (r : Rows ι σ p) (g : r.events) : Share ι where
  D := (r.event g).D
  R := (r.event g).R
  age := g.1.2
  u := 1
  f _ := 1
  sub := (r.event g).D_sub
  some := (r.event g).some
  u_pos := one_pos
  f_pos _ _ := one_pos

/-- the number of failures at an event -/
noncomputable def ties (r : Rows ι σ p) (g : r.events) : ℕ := (r.event g).D.card

lemma ties_pos (r : Rows ι σ p) (g : r.events) : 0 < ties r g := Finset.card_pos.mpr (r.event g).some

/-- Efron's ties: `m` failures make `m` shares, each with the part `1 / m` of the failures; the `k`-th counts a failure
`1 - k / m` at risk. -/
noncomputable def efronShare (r : Rows ι σ p) (x : Σ g : r.events, Fin (ties r g)) : Share ι where
  D := (r.event x.1).D
  R := (r.event x.1).R
  age := x.1.1.2
  u := 1 / ties r x.1
  f i := if i ∈ (r.event x.1).D then 1 - (x.2 : ℝ) / ties r x.1 else 1
  sub := (r.event x.1).D_sub
  some := (r.event x.1).some
  u_pos := one_div_pos.mpr (Nat.cast_pos.mpr (ties_pos r x.1))
  f_pos i _ := by
    split_ifs
    · rw [sub_pos, div_lt_one (Nat.cast_pos.mpr (ties_pos r x.1))]; exact Nat.cast_lt.mpr x.2.2
    · exact one_pos

variable {r : Rows ι σ p} {w : ι → ℝ} {b : Fin p → ℝ}

/-! ## The page's formulas -/

omit [Fintype ι] in
/-- `e_i = w_i e^(β' Z_i)` -/
noncomputable def risk (r : Rows ι σ p) (w : ι → ℝ) (b : Fin p → ℝ) (i : ι) : ℝ := w i * exp (r.z i ⬝ᵥ b)

/-- With Breslow's ties: `S_0` is the sum of the `e_i` at risk, `dΛ = ∑ w_i dN_i / S_0`, and `dM̂_i = dN_i - Y_i e^(β' Z_i) dΛ`. -/
theorem breslow_words (g : r.events) (i : ι) :
    S0 (breslowShare r) r.z w b g = ∑ i ∈ (r.event g).R, risk r w b i ∧
    dL (breslowShare r) r.z w b g = (∑ i ∈ (r.event g).D, w i) / S0 (breslowShare r) r.z w b g ∧
    dM (breslowShare r) r.z w b g i = (if i ∈ (r.event g).D then 1 else 0) -
      if i ∈ (r.event g).R then exp (r.z i ⬝ᵥ b) * dL (breslowShare r) r.z w b g else 0 := by
  refine ⟨?_, ?_, ?_⟩
  · simp [S0, breslowShare, risk]
  · simp [dL, breslowShare]
  · simp only [dM, breslowShare, one_mul]
    congr!

/-- With Efron's ties: `S_k = S_0 - (k / m) D_0`, with `D_0` the sum of the `e_i` over the failures. -/
theorem efron_S (g : r.events) (k : Fin (ties r g)) : S0 (efronShare r) r.z w b ⟨g, k⟩ =
    (∑ i ∈ (r.event g).R, risk r w b i) - (k : ℝ) / ties r g * ∑ i ∈ (r.event g).D, risk r w b i := by
  have h1 : ∑ i ∈ (r.event g).D, risk r w b i = ∑ i ∈ (r.event g).R, if i ∈ (r.event g).D then risk r w b i else 0 := by
    rw [Finset.sum_ite_mem, Finset.inter_eq_right.mpr (r.event g).D_sub]
  rw [h1, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [efronShare, risk]
  split_ifs <;> ring

/-- With Efron's ties `Λ` grows at an event by the mean weight of the failures times `∑_k 1 / S_k`. -/
theorem efron_growth (g : r.events) : ∑ k, dL (efronShare r) r.z w b ⟨g, k⟩ =
    (∑ i ∈ (r.event g).D, w i) / ties r g * ∑ k, 1 / S0 (efronShare r) r.z w b ⟨g, k⟩ := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [dL, efronShare]; ring

/-- the page's formula for what an event adds to `a_i` with Efron's ties -/
theorem efron_influence (g : r.events) (i : ι) :
    ∑ k, w i / S0 (efronShare r) r.z w b ⟨g, k⟩ * dM (efronShare r) r.z w b ⟨g, k⟩ i =
      (if i ∈ (r.event g).D then w i / ties r g * ∑ k, 1 / S0 (efronShare r) r.z w b ⟨g, k⟩ else 0) -
        risk r w b i * ((∑ i ∈ (r.event g).D, w i) / ties r g) *
          ∑ k : Fin (ties r g), ((if i ∈ (r.event g).R then 1 else 0) - (k : ℝ) / ties r g * if i ∈ (r.event g).D then 1 else 0) /
            S0 (efronShare r) r.z w b ⟨g, k⟩ ^ 2 := by
  have h1 : (if i ∈ (r.event g).D then w i / ties r g * ∑ k, 1 / S0 (efronShare r) r.z w b ⟨g, k⟩ else 0) =
      ∑ k, if i ∈ (r.event g).D then w i / ties r g * (1 / S0 (efronShare r) r.z w b ⟨g, k⟩) else 0 := by
    split_ifs
    · rw [Finset.mul_sum]
    · simp
  rw [h1, Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  have h2 : i ∈ (r.event g).D → i ∈ (r.event g).R := fun h => (r.event g).D_sub h
  rw [dM, dL]
  simp only [efronShare, risk]
  by_cases hD : i ∈ (r.event g).D
  · simp only [hD, h2 hD, ite_true]; ring
  · by_cases hR : i ∈ (r.event g).R
    · simp only [hD, hR, ite_true, ite_false]; ring
    · simp only [hD, hR, ite_false]; ring

/-! ## The scores are the slopes of the likelihood -/

/-- The slope of the log partial likelihood with Breslow's ties along `d` is `d' U(β)`. -/
theorem breslow_score (hw : ∀ i, 0 < w i) (d : Fin p → ℝ) :
    HasDerivAt (fun t : ℝ => r.logLik .breslow w (b + t • d)) (∑ j, d j * score (breslowShare r) r.z w b j) 0 := by
  have h1 : ∀ g : r.events, HasDerivAt (fun t : ℝ => tieTerm .breslow r.z w (r.event g) (b + t • d))
      (∑ j, d j * ((∑ i ∈ (r.event g).D, w i * r.z i j) - (∑ i ∈ (r.event g).D, w i) * E (breslowShare r) r.z w b g j)) 0 := fun g => by
    have h := (logSumTerm_deriv (lin := linD (fun i => lp (r.z i)) (r.event g) w) (c := fun _ : Unit => ∑ i ∈ (r.event g).D, w i)
      (a := fun _ => w) (φ := fun i => lp (r.z i)) (r.event g).R_some (fun _ i _ => hw i) b d 0).1
    have h2 : tieTerm .breslow r.z w (r.event g) = logSumTerm (linD (fun i => lp (r.z i)) (r.event g) w)
        (fun _ : Unit => ∑ i ∈ (r.event g).D, w i) (fun _ => w) (fun i => lp (r.z i)) (r.event g).R := by
      rw [← sharedTerm_eq]; funext y; simp [tieTerm, breslow, sharedTerm]
    rw [h2]
    refine h.congr_deriv ?_
    have h3 : part (breslowShare r) w g = w := by funext i; simp [part, breslowShare]
    have h4 : (fun i => lp (r.z i) d) = fun i => ∑ j, d j * r.z i j := by
      funext i; rw [lp_apply]; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
    simp only [E_mean, h3, linD_apply, zero_mul, add_zero, Finset.univ_unique, Finset.sum_singleton]
    rw [h4, mean_lin]
    simp only [mul_sub, Finset.sum_sub_distrib, lp_apply, Finset.mul_sum]
    congr 1
    · rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [dotProduct, Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring
    · refine Finset.sum_congr rfl fun j _ => ?_
      show _ = d j * (_ * mean w (r.event g).R _ _); ring
  refine (HasDerivAt.fun_sum (u := Finset.univ) fun g _ => h1 g).congr_deriv ?_
  simp only [score_eq hw, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun g _ => Finset.sum_congr rfl fun j _ => by simp [breslowShare]

/-- The slope of the log partial likelihood with Efron's ties along `d` is `d' U(β)`, with Efron's `U`. -/
theorem efron_score (hw : ∀ i, 0 < w i) (d : Fin p → ℝ) :
    HasDerivAt (fun t : ℝ => r.logLik .efron w (b + t • d)) (∑ j, d j * score (efronShare r) r.z w b j) 0 := by
  have h1 : ∀ g : r.events, HasDerivAt (fun t : ℝ => tieTerm .efron r.z w (r.event g) (b + t • d))
      (∑ k : Fin (ties r g), ∑ j, d j * (1 / ties r g * ((∑ i ∈ (r.event g).D, w i * r.z i j) -
        (∑ i ∈ (r.event g).D, w i) * E (efronShare r) r.z w b ⟨g, k⟩ j))) 0 := fun g => by
    have hm : (0 : ℝ) < ties r g := Nat.cast_pos.mpr (ties_pos r g)
    have h := (logSumTerm_deriv (lin := linD (fun i => lp (r.z i)) (r.event g) w)
      (c := fun _ : Fin (ties r g) => (∑ i ∈ (r.event g).D, w i) / ties r g)
      (a := fun k => part (efronShare r) w ⟨g, k⟩) (φ := fun i => lp (r.z i)) (r.event g).R_some
      (fun k => part_pos (s := efronShare r) hw ⟨g, k⟩) b d 0).1
    have h2 : tieTerm .efron r.z w (r.event g) = logSumTerm (linD (fun i => lp (r.z i)) (r.event g) w)
        (fun _ : Fin (ties r g) => (∑ i ∈ (r.event g).D, w i) / ties r g) (fun k => part (efronShare r) w ⟨g, k⟩)
        (fun i => lp (r.z i)) (r.event g).R := by
      rw [← sharedTerm_eq]; rfl
    rw [h2]
    refine h.congr_deriv ?_
    have h4 : (fun i => lp (r.z i) d) = fun i => ∑ j, d j * r.z i j := by
      funext i; rw [lp_apply]; exact Finset.sum_congr rfl fun j _ => mul_comm _ _
    have h5 : linD (fun i => lp (r.z i)) (r.event g) w d = ∑ k : Fin (ties r g), ∑ j, d j * (1 / ties r g * ∑ i ∈ (r.event g).D, w i * r.z i j) := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mul_sum, linD_apply]
      have : ∀ j, (ties r g : ℝ) * (d j * (1 / ties r g * ∑ i ∈ (r.event g).D, w i * r.z i j)) = ∑ i ∈ (r.event g).D, w i * (r.z i j * d j) := fun j => by
        rw [show (ties r g : ℝ) * (d j * (1 / ties r g * ∑ i ∈ (r.event g).D, w i * r.z i j)) = d j * ∑ i ∈ (r.event g).D, w i * r.z i j by
          field_simp, Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by ring
      simp only [this]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => by rw [lp_apply, dotProduct, Finset.mul_sum]
    rw [h5, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp only [E_mean, zero_mul, add_zero]
    rw [h4, mean_lin, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    have h6 : (fun i => lp (r.z i) b) = fun i => r.z i ⬝ᵥ b := funext fun i => lp_apply _ _
    rw [h6]
    show _ = d j * (1 / _ * (_ - _ * mean (part (efronShare r) w ⟨g, k⟩) (r.event g).R _ _))
    ring
  refine (HasDerivAt.fun_sum (u := Finset.univ) fun g _ => h1 g).congr_deriv ?_
  simp only [score_eq hw, Finset.mul_sum (s := Finset.univ (α := Σ g : r.events, Fin (ties r g)))]
  rw [Finset.sum_comm, Fintype.sum_sigma]
  rfl

/-! ## Theorem 1 for each -/

/-- **Theorem 1** of cox_weights.rst with Breslow's ties: with the coefficients fitted again, the derivative in the log of the weight
`w_i` is `D_i` for the coefficients and `e^(β' z) {a_i(t) + q(t)' D_i}` for the curve. -/
theorem breslow_influence (hw : ∀ i, 0 < w i) (hroot : ∀ j, score (breslowShare r) r.z w b j = 0)
    (hI : IsUnit (info (breslowShare r) r.z w b).det) (i : ι) :
    (∀ᶠ ep in 𝓝 (0 : ℝ), ∃! y, ∀ j, score (breslowShare r) r.z (tilt w i ep) y j = 0) ∧
    ∀ B : ℝ → Fin p → ℝ, (∀ᶠ ep in 𝓝 (0 : ℝ), ∀ j, score (breslowShare r) r.z (tilt w i ep) (B ep) j = 0) →
      HasDerivAt B (dfbeta (breslowShare r) r.z w b i) 0 ∧
      ∀ t z, HasDerivAt (fun ep => curve (breslowShare r) r.z (tilt w i ep) (B ep) t z) (exp (z ⬝ᵥ b) *
        (a (breslowShare r) r.z w b i t + q (breslowShare r) r.z w b t z ⬝ᵥ dfbeta (breslowShare r) r.z w b i)) 0 :=
  weights_influence hw hroot hI i

/-- **Theorem 1** of cox_weights.rst with Efron's ties. -/
theorem efron_influence_curve (hw : ∀ i, 0 < w i) (hroot : ∀ j, score (efronShare r) r.z w b j = 0)
    (hI : IsUnit (info (efronShare r) r.z w b).det) (i : ι) :
    (∀ᶠ ep in 𝓝 (0 : ℝ), ∃! y, ∀ j, score (efronShare r) r.z (tilt w i ep) y j = 0) ∧
    ∀ B : ℝ → Fin p → ℝ, (∀ᶠ ep in 𝓝 (0 : ℝ), ∀ j, score (efronShare r) r.z (tilt w i ep) (B ep) j = 0) →
      HasDerivAt B (dfbeta (efronShare r) r.z w b i) 0 ∧
      ∀ t z, HasDerivAt (fun ep => curve (efronShare r) r.z (tilt w i ep) (B ep) t z) (exp (z ⬝ᵥ b) *
        (a (efronShare r) r.z w b i t + q (efronShare r) r.z w b t z ⬝ᵥ dfbeta (efronShare r) r.z w b i)) 0 :=
  weights_influence hw hroot hI i

end Surpyval.CoxWeightsTies

#print axioms Surpyval.CoxWeightsTies.breslow_words
#print axioms Surpyval.CoxWeightsTies.efron_S
#print axioms Surpyval.CoxWeightsTies.efron_growth
#print axioms Surpyval.CoxWeightsTies.efron_influence
#print axioms Surpyval.CoxWeightsTies.breslow_score
#print axioms Surpyval.CoxWeightsTies.efron_score
#print axioms Surpyval.CoxWeightsTies.breslow_influence
#print axioms Surpyval.CoxWeightsTies.efron_influence_curve
