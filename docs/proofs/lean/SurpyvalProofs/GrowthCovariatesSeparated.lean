import SurpyvalProofs.GrowthCovariatesModel

/-!
# Growth models with covariates: a covariate that separates

What `docs/proofs/growth_covariates.rst` says after Theorem 1, and what is refused for itself. `growth_separated_none`: if a combination of the covariates is 0 at every event, nowhere above 0 where there was watching, and below 0 somewhere, there is no best fit, for any baseline, with events at known times or counted.
`growth_limit_best_iff`: the limiting process has a best fit exactly if no combination does that.
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.GrowthCovariatesSeparated

open GrowthCovariatesModel

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- The combination `c + γ ⬝ᵥ z` separates the stretches with events (`n i > 0`) from time watched without one. -/
def Separates (n : ι → ℝ) (z : ι → Fin p → ℝ) (c : ℝ) (γ : Fin p → ℝ) : Prop := (∀ i, c + γ ⬝ᵥ z i ≤ 0) ∧ (∀ i, 0 < n i → c + γ ⬝ᵥ z i = 0) ∧ ∃ i, c + γ ⬝ᵥ z i < 0

/-- A log-likelihood for any baseline: in the stretch `i` there are `n i` events, whose logs of the baseline add up to `m s i`, and the baseline summed over it is `G s i`; `s` are the parameters of the baseline but for its scale. -/
noncomputable def anyLik {S : Type*} (n : ι → ℝ) (z : ι → Fin p → ℝ) (m G : S → ι → ℝ) (α : ℝ) (s : S) (β : Fin p → ℝ) : ℝ :=
  ∑ i, (m s i + n i * (α + β ⬝ᵥ z i)) - ∑ i, G s i * exp (α + β ⬝ᵥ z i)

/-- What growth_covariates.rst says after **Theorem 1**, the half that the refusal needs: where a combination of the covariates separates, every model is beaten by another with the same baseline, so that there is no best fit. -/
theorem growth_separated_none {S : Type*} {n : ι → ℝ} (hn : ∀ i, 0 ≤ n i) {z : ι → Fin p → ℝ} {m G : S → ι → ℝ} (hG : ∀ s i, 0 < G s i) {c : ℝ} {γ : Fin p → ℝ} (hsep : Separates n z c γ) (α : ℝ) (s : S) (β : Fin p → ℝ) : anyLik n z m G α s β < anyLik n z m G (α + c) s (β + γ) := by
  obtain ⟨h1, h2, i, h3⟩ := hsep
  have e : ∀ i, α + c + (β + γ) ⬝ᵥ z i = α + β ⬝ᵥ z i + (c + γ ⬝ᵥ z i) := fun i => by rw [add_dotProduct]; ring
  unfold anyLik
  simp only [e]
  have a : ∑ i, (m s i + n i * (α + β ⬝ᵥ z i + (c + γ ⬝ᵥ z i))) = ∑ i, (m s i + n i * (α + β ⬝ᵥ z i)) := Finset.sum_congr rfl fun i _ => by
    rcases (hn i).eq_or_lt with q | l
    · rw [← q]; ring
    · rw [h2 i l, add_zero]
  have b : ∑ i, G s i * exp (α + β ⬝ᵥ z i + (c + γ ⬝ᵥ z i)) < ∑ i, G s i * exp (α + β ⬝ᵥ z i) :=
    Finset.sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (exp_le_exp.2 (by linarith [h1 j])) (hG s j).le) ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left (exp_lt_exp.2 (by linarith)) (hG s i)⟩
  rw [a]; linarith

/-- One stretch has a highest value. -/
lemma term_top {n G : ℝ} (hn : 0 ≤ n) (hG : 0 < G) : ∃ C, ∀ a, n * a - G * exp a ≤ C := by
  rcases hn.eq_or_lt with e | l
  · exact ⟨0, fun a => by rw [← e]; have := mul_pos hG (exp_pos a); linarith⟩
  · refine ⟨n * (log (n / G) - 1), fun a => ?_⟩
    have := mul_le_mul_of_nonneg_left (add_one_le_exp (a - log (n / G))) l.le
    rw [exp_sub, exp_log (div_pos l hG)] at this
    have e : n * (exp a / (n / G)) = G * exp a := by field_simp
    rw [e] at this; linarith

/-- And goes to minus infinity as `a` does, if it has an event, or as `a` goes to infinity. -/
lemma term_falls {n G : ℝ} (hn : 0 ≤ n) (hG : 0 < G) : Tendsto (fun a => n * a - G * exp a) atTop atBot ∧ (0 < n → Tendsto (fun a => n * a - G * exp a) atBot atBot) := by
  constructor
  · obtain ⟨C, hC⟩ := term_top hn (half_pos hG)
    have t : Tendsto (fun a => C - G / 2 * exp a) atTop atBot := tendsto_atBot_add_const_left _ C (tendsto_neg_atTop_atBot.comp (tendsto_exp_atTop.const_mul_atTop (half_pos hG)))
    exact tendsto_atBot_mono (fun a => by have := hC a; linarith) t
  · intro l
    exact tendsto_atBot_mono (fun a => by have := mul_pos hG (exp_pos a); simp only [id]; linarith) (tendsto_id.const_mul_atBot l)

/-- The log-likelihood of a Poisson regression, but for a number. -/
noncomputable def poisLik (n G : ι → ℝ) (z : ι → Fin p → ℝ) (v : ℝ × (Fin p → ℝ)) : ℝ := ∑ i, (n i * (v.1 + v.2 ⬝ᵥ z i) - G i * exp (v.1 + v.2 ⬝ᵥ z i))

/-- **A Poisson regression has a best fit exactly if no combination of the covariates separates.** -/
theorem growth_poisson_best_iff {n G : ι → ℝ} (hn : ∀ i, 0 ≤ n i) (hG : ∀ i, 0 < G i) (z : ι → Fin p → ℝ) : (∃ v, ∀ w, poisLik n G z w ≤ poisLik n G z v) ↔ ¬∃ c γ, Separates n z c γ := by
  classical
  constructor
  · rintro ⟨v, hv⟩ ⟨c, γ, hs⟩
    have := growth_separated_none (S := Unit) hn (m := fun _ _ => 0) (G := fun _ => G) (fun _ => hG) hs v.1 () v.2
    have b := hv (v.1 + c, v.2 + γ)
    unfold anyLik at this; unfold poisLik at b
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib] at b
    simp only [zero_add] at this
    linarith
  · intro hno
    -- the linear numbers
    let A : ι → (ℝ × (Fin p → ℝ)) →ₗ[ℝ] ℝ := fun i =>
      { toFun := fun v => v.1 + v.2 ⬝ᵥ z i
        map_add' := fun v w => by simp only [Prod.fst_add, Prod.snd_add, add_dotProduct]; ring
        map_smul' := fun c v => by simp only [Prod.smul_fst, Prod.smul_snd, smul_dotProduct, smul_eq_mul, RingHom.id_apply]; ring }
    have hA : ∀ i v, A i v = v.1 + v.2 ⬝ᵥ z i := fun _ _ => rfl
    have cA : ∀ i, Continuous (A i) := fun i => LinearMap.continuous_of_finiteDimensional _
    have eL : ∀ v, poisLik n G z v = ∑ i, (n i * A i v - G i * exp (A i v)) := fun v => rfl
    obtain ⟨v, -, hv⟩ := AdditiveHighest.exists_highest (K := Empty) (fun k => k.elim) (fun k => k.elim) A (P := univ) (f := poisLik n G z) (fun _ _ k => k.elim)
      (fun v _ w _ e => ⟨mem_univ _, by rw [eL, eL]; exact Finset.sum_congr rfl fun i _ => by rw [e i]⟩)
      (fun M => by
        have c : Continuous (poisLik n G z) := by
          have : poisLik n G z = fun v => ∑ i, (n i * A i v - G i * exp (A i v)) := funext eL
          rw [this]
          exact continuous_finsetSum _ fun i _ => (continuous_const.mul (cA i)).sub (continuous_const.mul (cA i).rexp)
        simpa using isClosed_le continuous_const c)
      (fun u r d _ hr ht _ hd M => by
        -- some stretch goes to minus infinity
        obtain ⟨i, hi⟩ : ∃ i, 0 < A i d ∨ (0 < n i ∧ A i d < 0) := by
          by_contra hh
          push Not at hh
          obtain ⟨j, hj⟩ := hd
          exact hno ⟨d.1, d.2, fun i => (hh i).1, fun i l => le_antisymm (hh i).1 ((hh i).2 l), j, lt_of_le_of_ne (hh j).1 hj⟩
        have lim : Tendsto (fun k => (r k)⁻¹ * A i (u k)) atTop (𝓝 (A i d)) := by
          have := ((cA i).tendsto d).comp ht
          refine this.congr fun k => ?_
          simp
        have back : ∀ᶠ k in atTop, r k * ((r k)⁻¹ * A i (u k)) = A i (u k) := by
          filter_upwards [hr.eventually (eventually_gt_atTop 0)] with k hk
          rw [← mul_assoc, mul_inv_cancel₀ hk.ne', one_mul]
        have t : Tendsto (fun k => n i * A i (u k) - G i * exp (A i (u k))) atTop atBot := by
          rcases hi with q | ⟨l, q⟩
          · exact (term_falls (hn i) (hG i)).1.comp ((hr.atTop_mul_pos q lim).congr' back)
          · exact ((term_falls (hn i) (hG i)).2 l).comp ((hr.atTop_mul_neg q lim).congr' back)
        choose C hC using fun j => term_top (hn j) (hG j)
        obtain ⟨k, hk⟩ := (t.eventually (eventually_lt_atBot (M - ∑ j ∈ Finset.univ.erase i, C j))).exists
        refine ⟨k, ?_⟩
        rw [eL, ← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        have := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ.erase i) => hC j (A j (u k))
        linarith)
      ⟨0, mem_univ _⟩
    exact ⟨v, fun w => hv w (mem_univ _)⟩

/-- What growth_covariates.rst says after **Theorem 1**: the limiting process has a best fit exactly if no combination of the covariates separates the events from time watched without one. -/
theorem growth_limit_best_iff {M : Line} {D : GrowthData ι p} (h : D.Legal) : (∃ v, IsLimitBest M D v) ↔ ¬∃ c γ, Separates D.n D.z c γ := by
  have G0 : ∀ i, 0 < ∫ t in D.a i..D.b i, M.h t := fun i => by
    refine intervalIntegral.intervalIntegral_pos_of_pos_on (M.h_continuous.intervalIntegrable _ _) (fun t ht => M.h_pos ((h.start i).trans_lt ht.1)) (h.long i)
  rw [← growth_poisson_best_iff h.n_nonneg G0 D.z]
  have e : ∀ α β, covLik M D (α, 0, β) = ∑ i, D.n i * log (M.h (D.b i)) + poisLik D.n (fun i => ∫ t in D.a i..D.b i, M.h t) D.z (α, β) := fun α β => by
    unfold covLik poisLik
    rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [expo_apply, zero_mul, add_zero]
    rw [intervalIntegral.integral_mul_const]; ring
  constructor
  · rintro ⟨⟨α, s, β⟩, hs, hv⟩
    have hs : s = 0 := hs
    subst hs
    refine ⟨(α, β), fun w => ?_⟩
    have := hv (w.1, 0, w.2) rfl
    rw [e, e] at this; linarith
  · rintro ⟨v, hv⟩
    refine ⟨(v.1, 0, v.2), rfl, fun w hw => ?_⟩
    obtain ⟨α, s, β⟩ := w
    have hw : s = 0 := hw
    subst hw
    rw [e, e]; have := hv (α, β); linarith

#print axioms growth_separated_none
#print axioms growth_poisson_best_iff
#print axioms growth_limit_best_iff

end Surpyval.GrowthCovariatesSeparated
