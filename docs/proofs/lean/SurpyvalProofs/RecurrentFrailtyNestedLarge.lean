import SurpyvalProofs.RecurrentFrailtyNestedCover
import SurpyvalProofs.RecurrentFrailtySpread

/-!
# Recurrent events with nested frailties: the bounds at large variances

The two bounds in the proof of Theorem 18 of `recurrent_frailty.rst`, as numbers, which Theorem 25 and the
fit use: one falls as the variance of the items grows, whatever that of the clusters is, and the other the
other way about.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.RecurrentFrailtyData
open Surpyval.RecurrentFrailtyNested Surpyval.RecurrentFrailtyDigamma Surpyval.RecurrentFrailtyNestedCover

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyNestedLarge

variable {E ι γ κ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype κ] [Fintype F] [DecidableEq γ] [DecidableEq κ]

/-- `n log n - n`, the bound of Lemma 3. -/
noncomputable def alone (n : ℕ) : ℝ := n * log n - n

lemma pow_exp_le_alone (n : ℕ) {z : ℝ} (hz : 0 < z) : z ^ n * exp (-z) ≤ exp (alone n) := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [alone, hz.le]
  have hn : (0 : ℝ) < n := by exact_mod_cast hn
  rw [← exp_log (pow_pos hz n), ← exp_add, exp_le_exp, log_pow, alone]
  have h := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (show 0 < z / n by positivity)) hn.le
  rw [log_div hz.ne' hn.ne', mul_sub, mul_sub, mul_div_cancel₀ _ hn.ne'] at h
  linarith

lemma chi_le_alone {μ : Measure ℝ} (hμ : IsFrailty μ) (n : ℕ) {H : ℝ} (hH : 0 < H) : chi μ n H ≤ alone n := by
  have := hμ.prob
  rw [← exp_le_exp, FrailtyTails.exp_chi hμ n hH]
  calc _ ≤ ∫ _, exp (alone n) ∂μ := by
        refine integral_mono_ae (FrailtyTails.integrable_chi hμ n hH) (integrable_const _) ?_
        filter_upwards [hμ.pos] with u hu using pow_exp_le_alone n (mul_pos hu hH)
    _ = _ := by simp

/-- `J(n, n, θ)` at `θ = 1 / a`; that it is that is `recurrent_nested_tails`. -/
noncomputable def ownJ (n : ℕ) (a : ℝ) : ℝ := gammaC a - gammaC (a + n) + n * log n

/-- The log of `ρ = a ^ a e ^ (-a) / Γ(a)`, the highest density of the log of a gamma factor. -/
noncomputable def logRho (a : ℝ) : ℝ := gammaC a - a

lemma logRho_mono {a b : ℝ} (ha : 0 < a) (hab : a ≤ b) : logRho a ≤ logRho b := by
  have h : MonotoneOn logRho (Ioi 0) := by
    have hd : ∀ x, 0 < x → HasDerivAt logRho (gap x) x := fun x hx =>
      ((gammaC_hasDerivAt hx).sub (hasDerivAt_id x)).congr_deriv (by ring)
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(hd x (interior_subset hx)).deriv]; exact gap_nonneg (interior_subset hx)
  exact h ha (ha.trans_le hab) hab

/-- `J(n, n, θ)` is at most `log Γ(n) + log ρ`. -/
lemma ownJ_le {n : ℕ} (hn : 0 < n) {a : ℝ} (ha : 0 < a) : ownJ n a ≤ log (Gamma n) + logRho a := by
  have hn : (0 : ℝ) < n := by exact_mod_cast hn
  have h := logRho_mono hn (show (n : ℝ) ≤ a + n by linarith)
  unfold logRho at h ⊢
  have e : gammaC (n : ℝ) = n * log n - log (Gamma n) := rfl
  unfold ownJ; linarith

section share
variable {μc μi : Measure ℝ} {S : Finset γ} {n : γ → ℕ} {A : γ → ℝ}

lemma share_le_of (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) {K : γ → ℝ}
    (h : ∀ g ∈ S, ∀ H, 0 < H → chi μi (n g) H ≤ K g) : log (share μc μi S n A) ≤ ∑ g ∈ S, K g := by
  have := hc.prob
  rw [log_le_iff_le_exp (share_pos hc hμ hA)]
  calc _ ≤ ∫ _, exp (∑ g ∈ S, K g) ∂μc := by
        refine integral_mono_ae (share_integrable hc hμ hA) (integrable_const _) ?_
        filter_upwards [hc.pos] with v hv
        exact exp_le_exp.2 (Finset.sum_le_sum fun g hg => h g hg _ (mul_pos hv (hA g)))
    _ = _ := by simp

/-- One item pays for the variance of the clusters, and the others have the bound of Lemma 3. -/
lemma share_one (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) {g₀ : γ} (hg : g₀ ∈ S) {U : ℝ}
    (hU : ∀ H, 0 < H → chi μc (n g₀) H ≤ U) :
    log (share μc μi S n A) ≤ ∑ g ∈ S, alone (n g) + (U - alone (n g₀)) := by
  have p2 := hμ.prob
  have hone : ∫ v, exp (chi μi (n g₀) (v * A g₀)) ∂μc ≤ exp U := by
    rw [one_swap hc hμ _ (hA g₀)]
    calc _ ≤ ∫ _, exp U ∂μi := by
          refine integral_mono_ae ?_ (integrable_const _) ?_
          · simpa using share_integrable (S := {g₀}) (n := n) hμ hc hA
          · filter_upwards [hμ.pos] with u hu using exp_le_exp.2 (hU _ (mul_pos hu (hA g₀)))
      _ = _ := by simp
  have e : ∑ g ∈ S, alone (n g) + (U - alone (n g₀)) = ∑ g ∈ S.erase g₀, alone (n g) + U := by
    rw [← Finset.sum_erase_add S _ hg]; ring
  rw [e, log_le_iff_le_exp (share_pos hc hμ hA), exp_add]
  calc _ ≤ ∫ v, exp (∑ g ∈ S.erase g₀, alone (n g)) * exp (chi μi (n g₀) (v * A g₀)) ∂μc := by
        refine integral_mono_ae (share_integrable hc hμ hA) (Integrable.const_mul ?_ _) ?_
        · simpa using share_integrable (S := {g₀}) (n := n) hc hμ hA
        · filter_upwards [hc.pos] with v hv
          show exp _ ≤ exp _ * exp _
          rw [← exp_add, exp_le_exp, ← Finset.sum_erase_add S _ hg]
          have h1 := Finset.sum_le_sum fun g (_ : g ∈ S.erase g₀) => chi_le_alone hμ (n g) (mul_pos hv (hA g))
          linarith
    _ = exp (∑ g ∈ S.erase g₀, alone (n g)) * ∫ v, exp (chi μi (n g₀) (v * A g₀)) ∂μc := integral_const_mul _ _
    _ ≤ _ := by gcongr

end share

variable {d : Watch E ι γ F} (clus : γ → κ)

/-- **The bounds in the proof of Theorem 18** of recurrent_frailty.rst, for all parameters. With `R` the
events' part less `n_j log A_j` for each item, which Lemma 5 bounds: (i) whatever the variance of the clusters
is, `L ≤ R + ∑ J(n_j, n_j, θi)`; and (ii) whatever that of the items is, with one item `pick k` with an event
from each cluster `k` of a set `K₁`, `L ≤ R + ∑ (n_j log n_j - n_j) + ∑ (log Γ(n) - (n log n - n) + log ρ)`, the
last sum over `K₁` with the `n` of its item. -/
theorem recurrent_nested_large (hw : Seen d) {φ : E} (hφ : φ ∈ d.range) {θc θi : ℝ} (hc : 0 ≤ θc) (hi : 0 ≤ θi) :
    (0 < θi → nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
      (d.events φ - ∑ g, d.count g * log (d.area φ g)) + ∑ g, ownJ (d.count g) (1 / θi)) ∧
    (0 < θc → ∀ (K₁ : Finset κ) (pick : κ → γ), (∀ k ∈ K₁, clus (pick k) = k ∧ 0 < d.count (pick k)) →
      nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
        (d.events φ - ∑ g, d.count g * log (d.area φ g)) + ∑ g, alone (d.count g) +
          ∑ k ∈ K₁, (log (Gamma (d.count (pick k))) - alone (d.count (pick k)) + logRho (1 / θc))) := by
  have Fc := gammaLaw_isFrailty hc
  have Fi := gammaLaw_isFrailty hi
  have tail : ∀ {θ : ℝ}, 0 < θ → ∀ (n : ℕ) (H : ℝ), 0 < H → chi (gammaLaw θ) n H ≤ ownJ n (1 / θ) :=
    fun {θ} hθ n H hH => by
      have := (recurrent_nested_tails n (show 0 < 1 / θ by positivity)).1 H hH
      rwa [one_div_one_div] at this
  rw [nestedLogLik_eq clus hw Fc Fi hφ]
  constructor
  · intro h
    have h1 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) =>
      share_le_of (S := Finset.univ.filter fun g => clus g = k) (n := d.count) Fc Fi (seen_pos hw hφ)
        (K := fun g => ownJ (d.count g) (1 / θi)) fun g _ H hH => tail h _ H hH
    rw [Finset.sum_fiberwise] at h1
    linarith
  · intro h K₁ pick hp
    have h1 : ∀ k ∈ Finset.univ, log (share (gammaLaw θc) (gammaLaw θi) (Finset.univ.filter fun g => clus g = k)
        d.count (d.area φ)) ≤ ∑ g with clus g = k, alone (d.count g) + if k ∈ K₁ then
          (log (Gamma (d.count (pick k))) - alone (d.count (pick k)) + logRho (1 / θc)) else 0 := fun k _ => by
      by_cases hk : k ∈ K₁
      · obtain ⟨p1, p2⟩ := hp k hk
        have h2 := share_one (S := Finset.univ.filter fun g => clus g = k) (n := d.count) Fc Fi (seen_pos hw hφ)
          (g₀ := pick k) (by simp [p1]) fun H hH =>
            (tail h _ H hH).trans (ownJ_le p2 (show 0 < 1 / θc by positivity))
        rw [ite_eq_left hk]; linarith
      · rw [ite_eq_right hk, add_zero]
        exact share_le_of Fc Fi (seen_pos hw hφ) fun g _ H hH => chi_le_alone Fi _ hH
    have h2 := Finset.sum_le_sum h1
    rw [Finset.sum_add_distrib, Finset.sum_fiberwise, Finset.sum_ite_mem, Finset.univ_inter] at h2
    linarith

/-- Before **Lemma 9**: at held variances tangent planes give a number that nothing is above, as in
Theorem 9. `G j` is the slope at the point `p j`, and with the weights `ω` the slopes cancel. -/
theorem recurrent_nested_planes (hw : Seen d) {θc θi : ℝ} (hc : 0 ≤ θc) (hi : 0 ≤ θi) {r : ℕ} {p : Fin r → E}
    (hp : ∀ j, p j ∈ d.range) {G : Fin r → E →L[ℝ] ℝ} (hG : ∀ j, HasFDerivAt
      (fun φ => nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi)) (G j) (p j)) {ω : Fin r → ℝ}
    (hω : ∀ j, 0 ≤ ω j) (hω1 : ∑ j, ω j = 1) (h0 : ∑ j, ω j • G j = 0) {φ : E} (hφ : φ ∈ d.range) :
    nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
      ∑ j, ω j * (nestedLogLik d clus (p j) (gammaLaw θc) (gammaLaw θi) - G j (p j)) := by
  have hconc := RecurrentFrailtyNestedBetween.recurrent_nested_concave clus hw hc hi
  have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left
    (RecurrentFrailtySpread.plane_of_concave (range_isOpen d) hconc (hp j) hφ (hG j)) (hω j)
  rw [← Finset.sum_mul, hω1, one_mul] at h1
  have h3 : ∑ j, ω j * G j φ = 0 := by
    have := congrArg (fun L : E →L[ℝ] ℝ => L φ) h0
    simpa using this
  refine h1.trans (le_of_eq ?_)
  have e : ∀ j, ω j * (nestedLogLik d clus (p j) (gammaLaw θc) (gammaLaw θi) + G j (φ - p j)) =
      ω j * (nestedLogLik d clus (p j) (gammaLaw θc) (gammaLaw θi) - G j (p j)) + ω j * G j φ := fun j => by
    rw [map_sub]; ring
  simp only [e, Finset.sum_add_distrib, h3, add_zero]

end Surpyval.RecurrentFrailtyNestedLarge

#print axioms Surpyval.RecurrentFrailtyNestedLarge.recurrent_nested_large
#print axioms Surpyval.RecurrentFrailtyNestedLarge.recurrent_nested_planes
