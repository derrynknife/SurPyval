import SurpyvalProofs.RecurrentFrailtyBest

/-!
# Recurrent events with a frailty of the items in one of their clusters

The nested model of `recurrent_frailty.rst`, and what Theorem 18 needs: what a cluster adds is bounded
by the tails of the two laws, falls with either variance, and is continuous.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyNested

variable {E ι γ κ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype κ] [Fintype F] [DecidableEq γ] [DecidableEq κ]

/-! ## The likelihood -/

/-- What the items `S` of one cluster add to the likelihood. Given the cluster's factor `v`, the item `g` with
`n g` events and the integrated intensity `A g` adds the mean of `(v u) ^ n g * exp (-(v u A g))` over its own
factor `u`; the items are independent given `v`, whose law is `μc`. -/
noncomputable def nest (μc μi : Measure ℝ) (S : Finset γ) (n : γ → ℕ) (A : γ → ℝ) : ℝ :=
  ∫ v, ∏ g ∈ S, v ^ n g * mass μi (n g) (v * A g) ∂μc

/-- The log-likelihood of the nested model: the items are the groups of `d`, and `clus g` is the cluster
of the item `g`. -/
noncomputable def nestedLogLik (d : Watch E ι γ F) (clus : γ → κ) (φ : E) (μc μi : Measure ℝ) : ℝ :=
  d.events φ + ∑ k, log (nest μc μi (Finset.univ.filter fun g => clus g = k) d.count (d.area φ))

/-- The same with the powers of `v A g` taken out. -/
noncomputable def share (μc μi : Measure ℝ) (S : Finset γ) (n : γ → ℕ) (A : γ → ℝ) : ℝ :=
  ∫ v, exp (∑ g ∈ S, chi μi (n g) (v * A g)) ∂μc

section bounds

variable {μc μi μ : Measure ℝ} {S : Finset γ} {n : γ → ℕ} {A : γ → ℝ}

lemma chi_le (hμ : IsFrailty μ) (D : ℕ) {H : ℝ} (hH : 0 < H) : chi μ D H ≤ log D.factorial := by
  have := hμ.prob
  rw [le_log_iff_exp_le (by positivity), exp_chi hμ D hH]
  calc _ ≤ ∫ _, (D.factorial : ℝ) ∂μ := by
        refine integral_mono_ae (integrable_chi hμ D hH) (integrable_const _) ?_
        filter_upwards [hμ.pos] with u hu
        have := pow_mul_exp_le D (u := u * H) (H := 1) (by positivity) one_pos
        simpa using this
    _ = _ := by simp

lemma sum_chi_le (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) {v : ℝ} (hv : 0 < v) :
    ∑ g ∈ S, chi μi (n g) (v * A g) ≤ ∑ g ∈ S, log (n g).factorial :=
  Finset.sum_le_sum fun g _ => chi_le hμ (n g) (mul_pos hv (hA g))

lemma chi_continuousOn (hμ : IsFrailty μi) (D : ℕ) {a : ℝ} (ha : 0 < a) :
    ContinuousOn (fun v => chi μi D (v * a)) (Ioi 0) := by
  intro v hv
  have hv : 0 < v := hv
  have h1 := (FrailtyDerivative.mass_hasDerivAt hμ D (mul_pos hv ha)).continuousAt
  have h2 : ContinuousAt (fun v : ℝ => v * a) v := by fun_prop
  have h3 : ContinuousAt (fun v => mass μi D (v * a)) v :=
    ContinuousAt.comp (g := mass μi D) (f := fun v : ℝ => v * a) h1 h2
  exact ((h3.log (hμ.mass_pos D (mul_pos hv ha)).ne').add
    (continuousAt_const.mul (h2.log (mul_pos hv ha).ne'))).continuousWithinAt

lemma share_measurable (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) (hc : IsFrailty μc) :
    AEStronglyMeasurable (fun v => exp (∑ g ∈ S, chi μi (n g) (v * A g))) μc := by
  have h : ContinuousOn (fun v => exp (∑ g ∈ S, chi μi (n g) (v * A g))) (Ioi 0) :=
    (continuousOn_finsetSum _ fun g _ => chi_continuousOn hμ (n g) (hA g)).rexp
  have h1 := h.aestronglyMeasurable (μ := μc) measurableSet_Ioi
  rwa [Measure.restrict_eq_self_of_ae_mem hc.pos] at h1

lemma share_integrable (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) :
    Integrable (fun v => exp (∑ g ∈ S, chi μi (n g) (v * A g))) μc := by
  have := hc.prob
  refine Integrable.of_bound (share_measurable hμ hA hc) (exp (∑ g ∈ S, log (n g).factorial)) ?_
  filter_upwards [hc.pos] with v hv
  rw [Real.norm_of_nonneg (exp_pos _).le]
  exact exp_le_exp.2 (sum_chi_le hμ hA hv)

lemma share_pos (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) : 0 < share μc μi S n A :=
  hc.integral_pos (share_integrable hc hμ hA) fun _ _ => exp_pos _

/-- What a cluster adds, with the powers of the integrated intensities taken out. -/
lemma nest_eq (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) :
    log (nest μc μi S n A) = log (share μc μi S n A) - ∑ g ∈ S, n g * log (A g) := by
  have h1 : nest μc μi S n A = exp (-∑ g ∈ S, n g * log (A g)) * share μc μi S n A := by
    rw [nest, share, ← integral_const_mul]
    refine integral_congr_ae ?_
    filter_upwards [hc.pos] with v hv
    rw [← exp_add, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, exp_sum]
    refine Finset.prod_congr rfl fun g _ => ?_
    have hH := mul_pos hv (hA g)
    rw [chi, psi, log_mul hv.ne' (hA g).ne',
      show -(n g * log (A g)) + (log (mass μi (n g) (v * A g)) + n g * (log v + log (A g))) =
        n g * log v + log (mass μi (n g) (v * A g)) by ring, exp_add, exp_log (hμ.mass_pos _ hH),
      ← log_pow, exp_log (pow_pos hv _)]
  rw [h1, log_mul (exp_pos _).ne' (share_pos hc hμ hA).ne', log_exp]
  ring

lemma share_empty (hc : IsFrailty μc) : share μc μi (∅ : Finset γ) n A = 1 := by
  have := hc.prob
  simp [share]

/-! ## Either variance large -/

lemma share_le (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) :
    log (share μc μi S n A) ≤ ∑ g ∈ S, log (n g).factorial := by
  have := hc.prob
  rw [log_le_iff_le_exp (share_pos hc hμ hA)]
  calc _ ≤ ∫ _, exp (∑ g ∈ S, log (n g).factorial) ∂μc := by
        refine integral_mono_ae (share_integrable hc hμ hA) (integrable_const _) ?_
        filter_upwards [hc.pos] with v hv using exp_le_exp.2 (sum_chi_le hμ hA hv)
    _ = _ := by simp

/-- The two factors of an item change places. -/
lemma one_swap (hc : IsFrailty μc) (hμ : IsFrailty μi) (D : ℕ) {a : ℝ} (ha : 0 < a) :
    ∫ v, exp (chi μi D (v * a)) ∂μc = ∫ u, exp (chi μc D (u * a)) ∂μi := by
  have := hc.prob
  have := hμ.prob
  have e : ∀ {μ ν : Measure ℝ}, IsFrailty μ → IsFrailty ν → ∫ v, exp (chi μ D (v * a)) ∂ν =
      ∫ v, ∫ u, (u * (v * a)) ^ D * exp (-(u * (v * a))) ∂μ ∂ν := fun {μ ν} hμ hν => by
    refine integral_congr_ae ?_
    filter_upwards [hν.pos] with v hv using exp_chi hμ D (mul_pos hv ha)
  rw [e hμ hc, e hc hμ, integral_integral_swap]
  · refine integral_congr_ae (ae_of_all _ fun u => integral_congr_ae (ae_of_all _ fun v => ?_))
    show (u * (v * a)) ^ D * exp (-(u * (v * a))) = (v * (u * a)) ^ D * exp (-(v * (u * a)))
    rw [show u * (v * a) = v * (u * a) by ring]
  · refine Integrable.of_bound (by unfold Function.uncurry; fun_prop) (D.factorial : ℝ) ?_
    have h1 : ∀ᵐ q ∂(μc.prod μi), 0 < q.1 ∧ 0 < q.2 := by
      rw [Measure.ae_prod_iff_ae_ae (by measurability)]
      filter_upwards [hc.pos] with v hv
      filter_upwards [hμ.pos] with u hu using ⟨hv, hu⟩
    filter_upwards [h1] with q hq
    have h2 : 0 < q.2 * (q.1 * a) := mul_pos hq.2 (mul_pos hq.1 ha)
    have := pow_mul_exp_le D (u := q.2 * (q.1 * a)) (H := 1) h2.le one_pos
    rw [Real.norm_of_nonneg (by simp only [Function.uncurry]; positivity)]
    simpa [Function.uncurry] using this

/-- If one item's events pay for one of the two variances, the whole cluster does. -/
lemma share_falls (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) {g₀ : γ} (hg : g₀ ∈ S)
    {U : ℝ} (hU : (∀ H, 0 < H → chi μi (n g₀) H ≤ U) ∨ ∀ H, 0 < H → chi μc (n g₀) H ≤ U) :
    log (share μc μi S n A) ≤ ∑ g ∈ S, log (n g).factorial + U := by
  have p1 := hc.prob
  have p2 := hμ.prob
  have hone : ∫ v, exp (chi μi (n g₀) (v * A g₀)) ∂μc ≤ exp U := by
    have key : ∀ {μ ν : Measure ℝ}, IsFrailty μ → IsFrailty ν → (∀ H, 0 < H → chi μ (n g₀) H ≤ U) →
        ∫ v, exp (chi μ (n g₀) (v * A g₀)) ∂ν ≤ exp U := fun {μ ν} hμ hν h => by
      have := hν.prob
      calc _ ≤ ∫ _, exp U ∂ν := by
            refine integral_mono_ae ?_ (integrable_const _) ?_
            · simpa using share_integrable (S := {g₀}) (n := n) hν hμ hA
            · filter_upwards [hν.pos] with v hv using exp_le_exp.2 (h _ (mul_pos hv (hA g₀)))
        _ = _ := by simp
    rcases hU with h | h
    · exact key hμ hc h
    · rw [one_swap hc hμ _ (hA g₀)]; exact key hc hμ h
  rw [log_le_iff_le_exp (share_pos hc hμ hA), exp_add]
  calc _ ≤ ∫ v, exp (∑ g ∈ S, log (n g).factorial) * exp (chi μi (n g₀) (v * A g₀)) ∂μc := by
        refine integral_mono_ae (share_integrable hc hμ hA) (Integrable.const_mul ?_ _) ?_
        · simpa using share_integrable (S := {g₀}) (n := n) hc hμ hA
        · filter_upwards [hc.pos] with v hv
          show exp _ ≤ exp _ * exp _
          rw [← exp_add, exp_le_exp, ← Finset.sum_erase_add S _ hg]
          have h1 := sum_chi_le (S := S.erase g₀) (n := n) hμ hA hv
          have h2 : ∑ g ∈ S.erase g₀, log (n g).factorial ≤ ∑ g ∈ S, log (n g).factorial :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun g _ _ =>
              log_nonneg (by exact_mod_cast Nat.one_le_iff_ne_zero.2 (Nat.factorial_ne_zero _))
          linarith
    _ = exp (∑ g ∈ S, log (n g).factorial) * ∫ v, exp (chi μi (n g₀) (v * A g₀)) ∂μc := integral_const_mul _ _
    _ ≤ _ := by gcongr

/-! ## Both variances bounded -/

lemma tails_weaker {N : ℕ} {C c c' : ℝ} (h : Tails μ N C c) (hc : c' ≤ c) : Tails μ N C c' :=
  ⟨fun D h1 h2 H hH => (h.1 D h1 h2 H hH).trans (by
      have := mul_le_mul_of_nonneg_right hc (abs_nonneg (log H)); linarith),
    fun H hH => (h.2 H hH).trans (by
      have := mul_le_mul_of_nonneg_right hc (le_max_right (log H) 0); linarith)⟩

/-- The integrated intensities pay for a cluster as they do for items with no cluster. -/
lemma share_capped {N : ℕ} {C c c' B : ℝ} (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g)
    (hn : ∀ g, n g ≤ N) (hc' : 0 ≤ c') (hcS : c' * Fintype.card γ ≤ c) (hB : 1 ≤ B) (ht : Tails μi N C c')
    (hm : Moments μc c B) :
    log (share μc μi S n A) ≤ ∑ g ∈ S, (cap (C + log (2 * B)) c' (n g) (A g) + n g * log (A g)) := by
  have p1 := hc.prob
  have hlB : 0 ≤ log (2 * B) := log_nonneg (by linarith)
  rcases S.eq_empty_or_nonempty with rfl | hS
  · simp [share_empty hc]
  set t : γ → ℝ := fun g => if n g = 0 then max (log (A g)) 0 else |log (A g)| with htd
  have e : ∀ g, cap (C + log (2 * B)) c' (n g) (A g) + n g * log (A g) = C - c' * t g + log (2 * B) := fun g => by
    by_cases h : n g = 0
    · simp [cap, htd, h]; ring
    · simp only [cap, htd, h, ite_false]; ring
  simp only [e]
  have hchi : ∀ v, 0 < v → ∀ g, chi μi (n g) (v * A g) ≤ C - c' * t g + c' * |log v| := fun v hv g => by
    have hl := log_mul hv.ne' (hA g).ne'
    by_cases h : n g = 0
    · have h1 := ht.2 _ (mul_pos hv (hA g))
      have h2 : t g - |log v| ≤ max (log (v * A g)) 0 := by
        simp only [htd, h, ite_true]
        rw [hl, sub_le_iff_le_add]
        refine max_le ?_ (by positivity)
        have := neg_abs_le (log v)
        have := le_max_left (log v + log (A g)) 0
        linarith
      rw [h]
      have := mul_le_mul_of_nonneg_left h2 hc'
      linarith
    · have h1 := ht.1 _ (Nat.one_le_iff_ne_zero.2 h) (hn g) _ (mul_pos hv (hA g))
      have h2 : t g - |log v| ≤ |log (v * A g)| := by
        simp only [htd, h, ite_false]
        rw [hl]
        have := abs_sub_abs_le_abs_sub (log (A g)) (-log v)
        rw [abs_neg, sub_neg_eq_add, add_comm (log (A g))] at this
        exact this
      have := mul_le_mul_of_nonneg_left h2 hc'
      linarith
  rw [log_le_iff_le_exp (share_pos hc hμ hA), Finset.sum_add_distrib, exp_add]
  have hS1 : exp (log (2 * B)) ≤ exp (∑ _g ∈ S, log (2 * B)) := by
    rw [exp_le_exp, Finset.sum_const, nsmul_eq_mul]
    have : (1 : ℝ) ≤ S.card := by exact_mod_cast hS.card_pos
    nlinarith
  rw [exp_log (by linarith)] at hS1
  refine le_trans ?_ (mul_le_mul_of_nonneg_left hS1 (exp_pos _).le)
  calc _ ≤ ∫ v, exp (∑ g ∈ S, (C - c' * t g)) * (v ^ c + v ^ (-c)) ∂μc := by
        refine integral_mono_ae (share_integrable hc hμ hA) ((hm.up.add hm.down).const_mul _) ?_
        filter_upwards [hc.pos] with v hv
        have h1 : ∑ g ∈ S, chi μi (n g) (v * A g) ≤ ∑ g ∈ S, (C - c' * t g) + c * |log v| := by
          refine (Finset.sum_le_sum fun g _ => hchi v hv g).trans ?_
          rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul]
          have h2 : (S.card : ℝ) ≤ Fintype.card γ := by exact_mod_cast Finset.card_le_univ S
          have h3 : S.card * (c' * |log v|) ≤ c * |log v| := by
            rw [← mul_assoc]
            refine mul_le_mul_of_nonneg_right (le_trans ?_ hcS) (abs_nonneg _)
            rw [mul_comm]; gcongr
          linarith
        refine (exp_le_exp.2 h1).trans ?_
        rw [exp_add]
        refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
        have p := rpow_pos_of_pos hv c
        have q := rpow_pos_of_pos hv (-c)
        rcases abs_cases (log v) with ⟨h, -⟩ | ⟨h, -⟩
        · rw [h, mul_comm, ← rpow_def_of_pos hv]; exact le_add_of_nonneg_right q.le
        · rw [h, show c * -log v = log v * -c by ring, ← rpow_def_of_pos hv]; exact le_add_of_nonneg_left p.le
    _ = exp (∑ g ∈ S, (C - c' * t g)) * (∫ v, v ^ c ∂μc + ∫ v, v ^ (-c) ∂μc) := by
        rw [integral_const_mul]; congr 1; exact integral_add hm.up hm.down
    _ ≤ _ := by
        refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
        linarith [hm.up_le, hm.down_le]

end bounds

/-! ## The log-likelihood -/

variable (d : Watch E ι γ F) (clus : γ → κ)

/-- Every item was watched over some window. -/
def Seen (d : Watch E ι γ F) : Prop := ∀ g, ∃ i, d.group i = g

lemma seen_pos {d : Watch E ι γ F} (hw : Seen d) {φ : E} (hφ : φ ∈ d.range) (g : γ) : 0 < d.area φ g := by
  obtain ⟨i, rfl⟩ := hw g; exact area_pos_of_window d hφ i

lemma nestedLogLik_eq {d : Watch E ι γ F} (hw : Seen d) {μc μi : Measure ℝ} (hc : IsFrailty μc)
    (hμ : IsFrailty μi) {φ : E} (hφ : φ ∈ d.range) :
    nestedLogLik d clus φ μc μi = (d.events φ - ∑ g, d.count g * log (d.area φ g)) +
      ∑ k, log (share μc μi (Finset.univ.filter fun g => clus g = k) d.count (d.area φ)) := by
  simp only [nestedLogLik, nest_eq hc hμ (seen_pos hw hφ), Finset.sum_sub_distrib]
  rw [Finset.sum_fiberwise]
  ring

lemma nested_capped {d : Watch E ι γ F} (hw : Seen d) {C c c' B : ℝ} {μc μi : Measure ℝ} (hc : IsFrailty μc)
    (hμ : IsFrailty μi) (hc' : 0 ≤ c') (hcS : c' * Fintype.card γ ≤ c) (hB : 1 ≤ B)
    (ht : Tails μi (Fintype.card F) C c') (hm : Moments μc c B) {φ : E} (hφ : φ ∈ d.range) :
    nestedLogLik d clus φ μc μi ≤ d.events φ + ∑ g, cap (C + log (2 * B)) c' (d.count g) (d.area φ g) := by
  rw [nestedLogLik_eq clus hw hc hμ hφ]
  have h := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) =>
    share_capped (S := Finset.univ.filter fun g => clus g = k) (n := d.count) hc hμ (seen_pos hw hφ)
      (fun g => Finset.card_le_univ _) hc' hcS hB ht hm
  rw [Finset.sum_fiberwise, Finset.sum_add_distrib] at h
  linarith

/-- The log-likelihood goes to `-∞` with either variance, whatever the other one and the parameters are. -/
lemma nested_falls [Nonempty F] {d : Watch E ι γ F} (hw : Seen d) (he : RecurrentFrailtyBest.Early d)
    {law : ℝ → Measure ℝ} (hF : ∀ θ, 0 ≤ θ → IsFrailty (law θ)) (hU : FrailtyEnd.Flattens law) (M : ℝ) :
    ∃ Θ, 0 ≤ Θ ∧ ∀ θc θi, 0 ≤ θc → 0 ≤ θi → Θ ≤ θc ∨ Θ ≤ θi → ∀ φ ∈ d.range,
      nestedLogLik d clus φ (law θc) (law θi) < M := by
  obtain ⟨B, -, hB⟩ := RecurrentFrailtyBest.recurrent_rates_bounded d he
  obtain ⟨f₀⟩ := ‹Nonempty F›
  set g₀ := d.group (d.at f₀) with hg₀
  have hD0 : 1 ≤ d.count g₀ := Nat.one_le_iff_ne_zero.2 (Finset.card_ne_zero.mpr ⟨f₀, by simp [g₀]⟩)
  obtain ⟨U, hU1, hU2⟩ := hU _ hD0
  set X := ∑ g, log (d.count g).factorial with hX
  obtain ⟨Θ, hΘ⟩ := ((hU1.eventually_lt_atBot (M - B - X)).and hU2).exists_forall_of_atTop
  refine ⟨max Θ 0, le_max_right _ _, fun θc θi hc hi h φ hφ => ?_⟩
  have key : ∃ u, u < M - B - X ∧ ((∀ H, 0 < H → chi (law θi) (d.count g₀) H ≤ u) ∨
      ∀ H, 0 < H → chi (law θc) (d.count g₀) H ≤ u) := by
    rcases h with h | h
    · obtain ⟨a, b⟩ := hΘ θc ((le_max_left _ _).trans h); exact ⟨_, a, Or.inr b⟩
    · obtain ⟨a, b⟩ := hΘ θi ((le_max_left _ _).trans h); exact ⟨_, a, Or.inl b⟩
  obtain ⟨u, hu, hu'⟩ := key
  rw [nestedLogLik_eq clus hw (hF _ hc) (hF _ hi) hφ]
  have h1 := share_falls (S := Finset.univ.filter fun g => clus g = clus g₀) (n := d.count) (hF _ hc) (hF _ hi)
    (seen_pos hw hφ) (g₀ := g₀) (by simp) hu'
  have h2 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ.erase (clus g₀)) =>
    share_le (S := Finset.univ.filter fun g => clus g = k) (n := d.count) (hF _ hc) (hF _ hi) (seen_pos hw hφ)
  have h3 := Finset.add_sum_erase Finset.univ
    (fun k => log (share (law θc) (law θi) (Finset.univ.filter fun g => clus g = k) d.count (d.area φ)))
    (Finset.mem_univ (clus g₀))
  have h4 := Finset.add_sum_erase Finset.univ
    (fun k => ∑ g with clus g = k, log (d.count g).factorial) (Finset.mem_univ (clus g₀))
  rw [Finset.sum_fiberwise] at h4
  have h5 := hB φ hφ
  simp only at h3 h4
  linarith

/-! ## Without one of the two variances -/

/-- With no variance of the clusters it is the shared model with a frailty for each item. -/
theorem recurrent_nested_no_cluster {φ : E} (μi : Measure ℝ) (hμ : IsFrailty μi) {d : Watch E ι γ F} (hw : Seen d)
    (hφ : φ ∈ d.range) : nestedLogLik d clus φ (Measure.dirac 1) μi = d.logLik φ μi := by
  have h : ∀ k, log (nest (Measure.dirac 1) μi (Finset.univ.filter fun g => clus g = k) d.count (d.area φ)) =
      ∑ g with clus g = k, psi μi (d.count g) (d.area φ g) := fun k => by
    rw [nest, integral_dirac]
    simp only [one_pow, one_mul]
    rw [log_prod fun g _ => (hμ.mass_pos _ (seen_pos hw hφ g)).ne']; rfl
  simp only [nestedLogLik, h, Watch.logLik]
  rw [Finset.sum_fiberwise]

/-- The same watches with a cluster in the place of each of its items. -/
def gathered (d : Watch E ι γ F) (clus : γ → κ) : Watch E ι κ F := { d with group := fun i => clus (d.group i) }

/-- With no variance of the items it is the shared model with a frailty for each cluster. -/
theorem recurrent_nested_no_item (φ : E) (μc : Measure ℝ) :
    nestedLogLik d clus φ μc (Measure.dirac 1) = (gathered d clus).logLik φ μc := by
  have h1 : ∀ k, (gathered d clus).count k = ∑ g with clus g = k, d.count g := fun k => by
    have := Finset.card_eq_sum_card_fiberwise (f := fun f : F => d.group (d.at f))
      (s := Finset.univ.filter fun f : F => clus (d.group (d.at f)) = k)
      (t := Finset.univ.filter fun g => clus g = k) (fun f hf => by simpa using hf)
    refine this.trans (Finset.sum_congr rfl fun g hg => ?_)
    have hg : clus g = k := by simpa using hg
    unfold Watch.count
    congr 1; ext f
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun h => h.2, fun h => ⟨by rw [h, hg], h⟩⟩
  have h2 : ∀ k, (gathered d clus).area φ k = ∑ g with clus g = k, d.area φ g := fun k => by
    have := Finset.sum_fiberwise_of_maps_to (s := Finset.univ.filter fun i => clus (d.group i) = k)
      (t := Finset.univ.filter fun g => clus g = k) (g := d.group) (fun i hi => by simpa using hi)
      (fun i => d.piece φ i)
    refine this.symm.trans (Finset.sum_congr rfl fun g hg => ?_)
    have hg : clus g = k := by simpa using hg
    unfold Watch.area
    refine Finset.sum_congr ?_ fun _ _ => rfl
    ext i
    simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    exact ⟨fun h => h.2, fun h => ⟨by rw [h, hg], h⟩⟩
  unfold nestedLogLik Watch.logLik
  congr 1
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [psi, h1, h2, nest, mass]
  congr 2; ext v
  rw [Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum]
  simp only [mass_dirac]
  rw [← exp_sum, Finset.sum_neg_distrib, Finset.mul_sum]

end Surpyval.RecurrentFrailtyNested

#print axioms Surpyval.RecurrentFrailtyNested.recurrent_nested_no_cluster
#print axioms Surpyval.RecurrentFrailtyNested.recurrent_nested_no_item
