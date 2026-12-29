import SurpyvalProofs.RecurrentFrailtyNestedBest
import SurpyvalProofs.RecurrentFrailtyDigamma
import SurpyvalProofs.FrailtyConcave

/-!
# Recurrent events with nested frailties: between held variances, and next to 0

At given variances the log-likelihood is concave (after Theorem 18 of `recurrent_frailty.rst`); Lemma 9, on
what is between variances at which the highest values are known; and Lemma 10, on what is next to a variance
of 0.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyCeiling
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyConcave
open Surpyval.RecurrentFrailtyNested Surpyval.RecurrentFrailtyNestedBest Surpyval.RecurrentFrailtyDigamma

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyNestedBetween

variable {E ι γ κ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype κ] [Fintype F] [DecidableEq γ] [DecidableEq κ]

/-! ## Over the log of the cluster's factor -/

section cluster

variable {μc μi : Measure ℝ} {S : Finset γ} {n : γ → ℕ} {A : γ → ℝ}

/-- What the items add, given the cluster's factor `v`. -/
noncomputable def given (μi : Measure ℝ) (S : Finset γ) (n : γ → ℕ) (A : γ → ℝ) (v : ℝ) : ℝ :=
  ∏ g ∈ S, v ^ n g * mass μi (n g) (v * A g)

lemma given_pos (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) {v : ℝ} (hv : 0 < v) : 0 < given μi S n A v :=
  Finset.prod_pos fun g _ => mul_pos (pow_pos hv _) (hμ.mass_pos _ (mul_pos hv (hA g)))

lemma given_exp (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) (y : ℝ) :
    given μi S n A (exp y) = exp (∑ g ∈ S, (n g * y + psi μi (n g) (exp (y + log (A g))))) := by
  rw [exp_sum, given]
  refine Finset.prod_congr rfl fun g _ => ?_
  rw [exp_add, exp_add, exp_log (hA g), psi, exp_log (hμ.mass_pos _ (mul_pos (exp_pos y) (hA g))),
    ← exp_natCast_mul]

lemma given_integrable (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) :
    Integrable (given μi S n A) μc := by
  refine ((share_integrable (S := S) (n := n) hc hμ hA).const_mul (exp (-∑ g ∈ S, n g * log (A g)))).congr ?_
  filter_upwards [hc.pos] with v hv
  rw [← exp_add, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib, exp_sum]
  refine Finset.prod_congr rfl fun g _ => ?_
  have hH := mul_pos hv (hA g)
  rw [chi, psi, log_mul hv.ne' (hA g).ne',
    show -(n g * log (A g)) + (log (mass μi (n g) (v * A g)) + n g * (log v + log (A g))) =
      n g * log v + log (mass μi (n g) (v * A g)) by ring, exp_add, exp_log (hμ.mass_pos _ hH),
    ← log_pow, exp_log (pow_pos hv _)]

lemma nest_pos (hc : IsFrailty μc) (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) : 0 < nest μc μi S n A :=
  hc.integral_pos (given_integrable hc hμ hA) fun _ hv => given_pos hμ hA hv

/-- The exponent over the log `y` of the cluster's factor. -/
noncomputable def expo (μi : Measure ℝ) (S : Finset γ) (n : γ → ℕ) (l : γ → ℝ) (a y : ℝ) : ℝ :=
  ∑ g ∈ S, (n g * y + psi μi (n g) (exp (y + l g))) - a * (exp y - y)

lemma given_expo (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) (a y : ℝ) :
    given μi S n A (exp y) * exp 0 * exp (-(a * (exp y - y))) = exp (expo μi S n (fun g => log (A g)) a y) := by
  rw [given_exp hμ hA, exp_zero, mul_one, ← exp_add]; rfl

lemma expo_integrable (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) {a : ℝ} (ha : 0 < a) :
    Integrable fun y => exp (expo μi S n (fun g => log (A g)) a y) := by
  have h := gamma_mixes.integrable a ha (given μi S n A)
    (given_integrable (gammaLaw_isFrailty (by positivity)) hμ hA)
  simpa only [given_expo hμ hA] using h

lemma nest_expo (hμ : IsFrailty μi) (hA : ∀ g, 0 < A g) {a : ℝ} (ha : 0 < a) :
    log (nest (gammaLaw (1 / a)) μi S n A) =
      gammaC a + log (∫ y, exp (expo μi S n (fun g => log (A g)) a y)) := by
  have h : nest (gammaLaw (1 / a)) μi S n A = exp (gammaC a) *
      ∫ y, exp (expo μi S n (fun g => log (A g)) a y) := by
    have := gamma_mixes.mean a ha (given μi S n A)
    simp only [FrailtyCeiling.inner, given_expo hμ hA] at this
    exact this
  have hp : 0 < ∫ y, exp (expo μi S n (fun g => log (A g)) a y) := integral_exp_pos (expo_integrable hμ hA ha)
  rw [h, log_mul (exp_pos _).ne' hp.ne', log_exp]

lemma psi_exp_continuous (hμ : IsFrailty μi) (m : ℕ) (l : ℝ) : Continuous fun y => psi μi m (exp (y + l)) := by
  rw [continuous_iff_continuousAt]
  intro y
  have h1 := (FrailtyDerivative.mass_hasDerivAt hμ m (exp_pos (y + l))).continuousAt
  have h2 : ContinuousAt (fun y : ℝ => exp (y + l)) y := by fun_prop
  exact (ContinuousAt.comp (g := mass μi m) (f := fun y : ℝ => exp (y + l)) h1 h2).log (hμ.mass_pos m (exp_pos _)).ne'

/-- What a cluster adds is concave in the logs of the integrated intensities of its items. -/
lemma nest_concave {law : ℝ → Measure ℝ} (hl : Bent law) {θc θi : ℝ} (hc : 0 ≤ θc) (hi : 0 ≤ θi) {A₁ A₂ A₃ : γ → ℝ}
    (h₁ : ∀ g, 0 < A₁ g) (h₂ : ∀ g, 0 < A₂ g) (h₃ : ∀ g, 0 < A₃ g) {s t : ℝ} (hs : 0 < s) (ht : 0 < t)
    (hst : s + t = 1) (h : ∀ g, log (A₃ g) ≤ s * log (A₁ g) + t * log (A₂ g)) :
    s * log (nest (gammaLaw θc) (law θi) S n A₁) + t * log (nest (gammaLaw θc) (law θi) S n A₂) ≤
      log (nest (gammaLaw θc) (law θi) S n A₃) := by
  have hμ := hl.frailty θi hi
  have term : ∀ (x y : ℝ) (g : γ), s * psi (law θi) (n g) (exp (x + log (A₁ g))) +
      t * psi (law θi) (n g) (exp (y + log (A₂ g))) ≤ psi (law θi) (n g) (exp (s * x + t * y + log (A₃ g))) :=
    fun x y g => by
      have a := (hl.concave θi hi (n g)).concaveOn.2 (mem_univ (x + log (A₁ g))) (mem_univ (y + log (A₂ g)))
        hs.le ht.le hst
      simp only [smul_eq_mul] at a
      refine a.trans ((psi_falls hμ (n g)).antitone ?_)
      have := h g
      linarith
  rcases hc.eq_or_lt with rfl | hc
  · have e : ∀ A : γ → ℝ, (∀ g, 0 < A g) → log (nest (gammaLaw 0) (law θi) S n A) =
        ∑ g ∈ S, psi (law θi) (n g) (exp (0 + log (A g))) := fun A hA => by
      rw [gammaLaw_zero, nest, integral_dirac]
      simp only [one_pow, one_mul, zero_add]
      rw [log_prod fun g _ => (hμ.mass_pos _ (hA g)).ne']
      exact Finset.sum_congr rfl fun g _ => by rw [exp_log (hA g)]; rfl
    rw [e _ h₁, e _ h₂, e _ h₃, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun g _ => ?_
    simpa using term 0 0 g
  · obtain ⟨a, ha, rfl⟩ : ∃ a, 0 < a ∧ θc = 1 / a := ⟨1 / θc, by positivity, by rw [one_div_one_div]⟩
    rw [nest_expo hμ h₁ ha, nest_expo hμ h₂ ha, nest_expo hμ h₃ ha]
    have cont : ∀ l : γ → ℝ, Continuous (expo (law θi) S n l a) := fun l => by
      unfold expo
      refine (continuous_finsetSum _ fun g _ => ?_).sub (continuous_const.mul (continuous_exp.sub continuous_id))
      exact (continuous_const.mul continuous_id).add (psi_exp_continuous hμ _ _)
    have key := (FrailtyConcave.log_integral_exp (cont _) (cont _) (expo_integrable (S := S) (n := n) hμ h₁ ha)
      (expo_integrable (S := S) (n := n) hμ h₂ ha) (expo_integrable (S := S) (n := n) hμ h₃ ha) hs ht hst fun x y => by
        have h1 := Finset.sum_le_sum fun g (_ : g ∈ S) => term x y g
        have h2 := convexOn_exp.2 (mem_univ x) (mem_univ y) hs.le ht.le hst
        simp only [smul_eq_mul] at h2
        have h3 := mul_le_mul_of_nonneg_left h2 ha.le
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h1
        simp only [expo, Finset.sum_add_distrib, ← Finset.sum_mul]
        linarith).1
    have e : s * gammaC a + t * gammaC a = gammaC a := by rw [← add_mul, hst, one_mul]
    linarith

/-! ## Hölder's inequality in both variances -/

/-- Hölder's inequality for exponentials. -/
lemma log_holder {X : Type*} [MeasurableSpace X] {m : Measure X} {p₁ p₂ p₃ : X → ℝ}
    (i₁ : Integrable (fun x => exp (p₁ x)) m) (i₂ : Integrable (fun x => exp (p₂ x)) m)
    (i₃ : Integrable (fun x => exp (p₃ x)) m) (h₁ : 0 < ∫ x, exp (p₁ x) ∂m) (h₂ : 0 < ∫ x, exp (p₂ x) ∂m)
    (h₃ : 0 < ∫ x, exp (p₃ x) ∂m) {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (hst : s + t = 1)
    (H : ∀ x, p₃ x ≤ s * p₁ x + t * p₂ x) :
    log (∫ x, exp (p₃ x) ∂m) ≤ s * log (∫ x, exp (p₁ x) ∂m) + t * log (∫ x, exp (p₂ x) ∂m) := by
  set I₁ := ∫ x, exp (p₁ x) ∂m with hI₁
  set I₂ := ∫ x, exp (p₂ x) ∂m with hI₂
  set c := s * log I₁ + t * log I₂ with hc
  rw [log_le_iff_le_exp h₃]
  calc _ ≤ ∫ x, exp c * (s / I₁ * exp (p₁ x) + t / I₂ * exp (p₂ x)) ∂m := by
        refine integral_mono i₃ (((i₁.const_mul _).add (i₂.const_mul _)).const_mul _) fun x => ?_
        have h := convexOn_exp.2 (mem_univ (p₁ x - log I₁)) (mem_univ (p₂ x - log I₂)) hs ht hst
        simp only [smul_eq_mul, exp_sub, exp_log h₁, exp_log h₂] at h
        calc exp (p₃ x) ≤ exp (c + (s * (p₁ x - log I₁) + t * (p₂ x - log I₂))) :=
              exp_le_exp.2 (by rw [hc]; linarith [H x])
          _ ≤ exp c * (s * (exp (p₁ x) / I₁) + t * (exp (p₂ x) / I₂)) := by rw [exp_add]; gcongr
          _ = _ := by ring
    _ = exp c * (s / I₁ * I₁ + t / I₂ * I₂) := by
        rw [integral_const_mul]; congr 1
        rw [integral_add (i₁.const_mul _) (i₂.const_mul _), integral_const_mul, integral_const_mul]
    _ = exp c := by
        rw [div_mul_cancel₀ _ h₁.ne', div_mul_cancel₀ _ h₂.ne', hst, mul_one]

/-- What an item adds, less `c(b)`, is convex in the inverse variance `b`. -/
lemma psi_convex (m : ℕ) {H : ℝ} (hH : 0 < H) :
    ConvexOn ℝ (Ioi 0) fun b => psi (gammaLaw (1 / b)) m H - gammaC b := by
  refine (gamma_mixes.convexOn (likely_exact m hH)).congr fun b hb => ?_
  have := gamma_mixes.log_mean (likely_exact m hH) hb
  simp only [psi, mass, this, gammaC]; ring

/-- What a cluster adds, less `c(a)` and `c(b)` for each item, is convex in the two inverse variances
together. -/
lemma nest_convex (hA : ∀ g, 0 < A g) :
    ConvexOn ℝ (Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ)) fun q =>
      log (nest (gammaLaw (1 / q.1)) (gammaLaw (1 / q.2)) S n A) - gammaC q.1 - S.card * gammaC q.2 := by
  refine ⟨(convex_Ioi 0).prod (convex_Ioi 0), ?_⟩
  rintro ⟨a₁, b₁⟩ ⟨ha₁, hb₁⟩ ⟨a₂, b₂⟩ ⟨ha₂, hb₂⟩ s t hs ht hst
  have ha₁ : 0 < a₁ := ha₁
  have hb₁ : 0 < b₁ := hb₁
  have ha₂ : 0 < a₂ := ha₂
  have hb₂ : 0 < b₂ := hb₂
  have ha₃ : 0 < s * a₁ + t * a₂ := (convex_Ioi (0 : ℝ)) ha₁ ha₂ hs ht hst
  have hb₃ : 0 < s * b₁ + t * b₂ := (convex_Ioi (0 : ℝ)) hb₁ hb₂ hs ht hst
  have hμ : ∀ b, 0 < b → IsFrailty (gammaLaw (1 / b)) := fun b hb => gammaLaw_isFrailty (by positivity)
  -- the exponent less `c(b)` for each item
  set p : ℝ → ℝ → ℝ → ℝ := fun a b y => expo (gammaLaw (1 / b)) S n (fun g => log (A g)) a y - S.card * gammaC b
    with hp
  have ip : ∀ a b, 0 < a → 0 < b → Integrable fun y => exp (p a b y) := fun a b ha hb => by
    simp only [hp, exp_sub]
    exact (expo_integrable (hμ b hb) hA ha).div_const _
  have form : ∀ a b, 0 < a → 0 < b → log (nest (gammaLaw (1 / a)) (gammaLaw (1 / b)) S n A) - gammaC a -
      S.card * gammaC b = log (∫ y, exp (p a b y)) := fun a b ha hb => by
    rw [nest_expo (hμ b hb) hA ha]
    simp only [hp, exp_sub, integral_div]
    rw [log_div (integral_exp_pos (expo_integrable (hμ b hb) hA ha)).ne' (exp_pos _).ne', log_exp]
    ring
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
  rw [form _ _ ha₁ hb₁, form _ _ ha₂ hb₂, form _ _ ha₃ hb₃]
  refine log_holder (ip _ _ ha₁ hb₁) (ip _ _ ha₂ hb₂) (ip _ _ ha₃ hb₃) (integral_exp_pos (ip _ _ ha₁ hb₁))
    (integral_exp_pos (ip _ _ ha₂ hb₂)) (integral_exp_pos (ip _ _ ha₃ hb₃)) hs ht hst fun y => ?_
  have h1 := Finset.sum_le_sum fun g (_ : g ∈ S) =>
    (psi_convex (n g) (exp_pos (y + log (A g)))).2 hb₁ hb₂ hs ht hst
  simp only [smul_eq_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const,
    nsmul_eq_mul] at h1
  have e : ∀ z : ℝ, s * z + t * z = z := fun z => by rw [← add_mul, hst, one_mul]
  have e1 := e (∑ g ∈ S, (n g : ℝ) * y)
  simp only [hp, expo, Finset.sum_add_distrib]
  linarith

end cluster

/-! ## The log-likelihood -/

/-- After **Theorem 18** of recurrent_frailty.rst: at given variances the log-likelihood of the nested model
is concave in the parameters. -/
theorem recurrent_nested_concave {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d) {θc θi : ℝ} (hc : 0 ≤ θc)
    (hi : 0 ≤ θi) : ConcaveOn ℝ d.range fun φ => nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) := by
  refine ⟨range_convex d, fun φ hφ φ' hφ' s t hs ht hst => ?_⟩
  rcases hs.eq_or_lt with rfl | hs'
  · obtain rfl : t = 1 := by linarith
    simp
  rcases ht.eq_or_lt with rfl | ht'
  · obtain rfl : s = 1 := by linarith
    simp
  have hm := range_convex d hφ hφ' hs ht hst
  have h1 : d.events (s • φ + t • φ') = s * d.events φ + t * d.events φ' := by
    unfold Watch.events
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun f _ => by rw [lin_add, lin_smul, lin_smul]
  have h2 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) =>
    nest_concave (S := Finset.univ.filter fun g => clus g = k) (n := d.count) recurrent_gamma_bent hc hi
      (seen_pos hw hφ) (seen_pos hw hφ') (seen_pos hw hm) hs' ht' hst fun g => by
        simpa using (recurrent_log_area_convex d g).2 hφ hφ' hs ht hst
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h2
  simp only [nestedLogLik, smul_eq_mul, h1]
  linarith

/-- The log-likelihood less `C c(a)` and `N c(b)`, for `C` clusters and `N` items, is convex in the inverse
variances. -/
lemma nested_convex {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d) {φ : E} (hφ : φ ∈ d.range) :
    ConvexOn ℝ (Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ)) fun q =>
      nestedLogLik d clus φ (gammaLaw (1 / q.1)) (gammaLaw (1 / q.2)) - Fintype.card κ * gammaC q.1 -
        Fintype.card γ * gammaC q.2 := by
  refine ⟨(convex_Ioi 0).prod (convex_Ioi 0), fun x hx y hy s t hs ht hst => ?_⟩
  have h := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) =>
    (nest_convex (S := Finset.univ.filter fun g => clus g = k) (n := d.count) (seen_pos hw hφ)).2 hx hy hs ht hst
  have hcard : ∀ z : ℝ, ∑ k : κ, ((Finset.univ.filter fun g => clus g = k).card : ℝ) * z = Fintype.card γ * z :=
    fun z => by
      rw [← Finset.sum_mul, ← Nat.cast_sum]
      congr 2
      exact (Finset.card_eq_sum_card_fiberwise (f := clus) (s := Finset.univ) (t := Finset.univ)
        fun _ _ => Finset.mem_univ _).symm
  simp only [smul_eq_mul, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_const,
    Finset.card_univ, nsmul_eq_mul, hcard] at h
  simp only [nestedLogLik, smul_eq_mul]
  have e : s * d.events φ + t * d.events φ = d.events φ := by rw [← add_mul, hst, one_mul]
  linarith

/-- `P(θc, θi)`: the highest log-likelihood at held variances. -/
noncomputable def held (d : Watch E ι γ F) (clus : γ → κ) (θc θi : ℝ) : ℝ :=
  ⨆ φ : d.range, nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi)

/-- The log-likelihood has one bound for all parameters and variances. -/
lemma nested_bounded {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d) (he : RecurrentFrailtyBest.Early d) :
    ∃ M, ∀ φ ∈ d.range, ∀ θc θi, 0 ≤ θc → 0 ≤ θi → nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤ M := by
  obtain ⟨B, -, hB⟩ := RecurrentFrailtyBest.recurrent_rates_bounded d he
  refine ⟨B + ∑ g, log (d.count g).factorial, fun φ hφ θc θi hc hi => ?_⟩
  rw [nestedLogLik_eq clus hw (gammaLaw_isFrailty hc) (gammaLaw_isFrailty hi) hφ]
  have h := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) =>
    share_le (S := Finset.univ.filter fun g => clus g = k) (n := d.count) (gammaLaw_isFrailty hc)
      (gammaLaw_isFrailty hi) (seen_pos hw hφ)
  rw [Finset.sum_fiberwise] at h
  linarith [hB φ hφ]

lemma le_held {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d) (he : RecurrentFrailtyBest.Early d) {φ : E}
    (hφ : φ ∈ d.range) {θc θi : ℝ} (hc : 0 ≤ θc) (hi : 0 ≤ θi) :
    nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤ held d clus θc θi := by
  obtain ⟨M, hM⟩ := nested_bounded clus hw he
  exact le_ciSup (f := fun φ : d.range => nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi))
    ⟨M, by rintro _ ⟨φ, rfl⟩; exact hM φ φ.2 θc θi hc hi⟩ ⟨φ, hφ⟩

/-- **Lemma 9**, first part, of recurrent_frailty.rst: `P - C c(1 / θc) - N c(1 / θi)` is convex in
`(1 / θc, 1 / θi)`. -/
theorem recurrent_nested_between_convex {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d)
    (he : RecurrentFrailtyBest.Early d) (hr : d.range.Nonempty) :
    ConvexOn ℝ (Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ)) fun q =>
      held d clus (1 / q.1) (1 / q.2) - Fintype.card κ * gammaC q.1 - Fintype.card γ * gammaC q.2 := by
  refine ⟨(convex_Ioi 0).prod (convex_Ioi 0), fun x hx y hy s t hs ht hst => ?_⟩
  have := hr.to_subtype
  have pos : ∀ q ∈ Ioi (0 : ℝ) ×ˢ Ioi (0 : ℝ), 0 ≤ 1 / q.1 ∧ 0 ≤ 1 / q.2 := fun q hq =>
    ⟨(one_div_pos.2 hq.1).le, (one_div_pos.2 hq.2).le⟩
  simp only [smul_eq_mul]
  rw [sub_sub, sub_le_iff_le_add]
  refine ciSup_le fun φ => ?_
  have h := (nested_convex clus hw φ.2).2 hx hy hs ht hst
  simp only [smul_eq_mul] at h
  have h1 := mul_le_mul_of_nonneg_left (le_held clus hw he φ.2 (pos x hx).1 (pos x hx).2) hs
  have h2 := mul_le_mul_of_nonneg_left (le_held clus hw he φ.2 (pos y hy).1 (pos y hy).2) ht
  linarith

/-- **Lemma 9** of recurrent_frailty.rst (between). For `a₁ ≤ 1 / θc ≤ a₂` and `b₁ ≤ 1 / θi ≤ b₂` the
log-likelihood is at most any bound of its values at the four corners, plus the two terms with the slope `F'`
of the digamma function `F`. -/
theorem recurrent_nested_between {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d) {a₁ a₂ b₁ b₂ a b P : ℝ}
    (ha₁ : 0 < a₁) (hb₁ : 0 < b₁) (ha : a ∈ Icc a₁ a₂) (hb : b ∈ Icc b₁ b₂)
    (hP : ∀ φ ∈ d.range, ∀ x ∈ ({a₁, a₂} : Set ℝ), ∀ y ∈ ({b₁, b₂} : Set ℝ),
      nestedLogLik d clus φ (gammaLaw (1 / x)) (gammaLaw (1 / y)) ≤ P) {φ : E} (hφ : φ ∈ d.range) :
    nestedLogLik d clus φ (gammaLaw (1 / a)) (gammaLaw (1 / b)) ≤
      P + (a₂ - a₁) ^ 2 / 8 * Fintype.card κ * (deriv digamma a₁ - 1 / a₁) +
        (b₂ - b₁) ^ 2 / 8 * Fintype.card γ * (deriv digamma b₁ - 1 / b₁) := by
  have ha12 : a₁ ≤ a₂ := ha.1.trans ha.2
  have hb12 : b₁ ≤ b₂ := hb.1.trans hb.2
  have ha₂ : 0 < a₂ := ha₁.trans_le ha12
  have hb₂ : 0 < b₂ := hb₁.trans_le hb12
  rw [← bend_eq ha₁, ← bend_eq hb₁]
  obtain ⟨s, t, hs, ht, hst, rfl⟩ := (Convex.mem_Icc ha12).mp ha
  obtain ⟨s', t', hs', ht', hst', rfl⟩ := (Convex.mem_Icc hb12).mp hb
  have hc := nested_convex clus hw hφ
  have b3 : 0 < s' * b₁ + t' * b₂ := (convex_Ioi (0 : ℝ)) hb₁ hb₂ hs' ht' hst'
  have e : ∀ s t z : ℝ, s + t = 1 → s * z + t * z = z := fun s t z h => by rw [← add_mul, h, one_mul]
  have k0 := hc.2 (x := (a₁, s' * b₁ + t' * b₂)) ⟨ha₁, b3⟩ (y := (a₂, s' * b₁ + t' * b₂)) ⟨ha₂, b3⟩ hs ht hst
  have k1 := hc.2 (x := (a₁, b₁)) ⟨ha₁, hb₁⟩ (y := (a₁, b₂)) ⟨ha₁, hb₂⟩ hs' ht' hst'
  have k2 := hc.2 (x := (a₂, b₁)) ⟨ha₂, hb₁⟩ (y := (a₂, b₂)) ⟨ha₂, hb₂⟩ hs' ht' hst'
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, e _ _ _ hst, e _ _ _ hst'] at k0 k1 k2
  have c1 := gammaC_chord ha₁ ha12 hs ht hst
  have c2 := gammaC_chord hb₁ hb12 hs' ht' hst'
  have p11 := hP φ hφ a₁ (by simp) b₁ (by simp)
  have p12 := hP φ hφ a₁ (by simp) b₂ (by simp)
  have p21 := hP φ hφ a₂ (by simp) b₁ (by simp)
  have p22 := hP φ hφ a₂ (by simp) b₂ (by simp)
  set C : ℝ := (Fintype.card κ : ℝ)
  set N : ℝ := (Fintype.card γ : ℝ)
  have hC : 0 ≤ C := Nat.cast_nonneg _
  have hN : 0 ≤ N := Nat.cast_nonneg _
  set L := fun a b => nestedLogLik d clus φ (gammaLaw (1 / a)) (gammaLaw (1 / b)) with hL
  have q1 : s' * L a₁ b₁ + t' * L a₁ b₂ ≤ P := by
    calc _ ≤ s' * P + t' * P := by gcongr
      _ = P := e _ _ _ hst'
  have q2 : s' * L a₂ b₁ + t' * L a₂ b₂ ≤ P := by
    calc _ ≤ s' * P + t' * P := by gcongr
      _ = P := e _ _ _ hst'
  have r1 := mul_le_mul_of_nonneg_left k1 hs
  have r2 := mul_le_mul_of_nonneg_left k2 ht
  have r3 := mul_le_mul_of_nonneg_left q1 hs
  have r4 := mul_le_mul_of_nonneg_left q2 ht
  have r5 := mul_le_mul_of_nonneg_left c1 hC
  have r6 := mul_le_mul_of_nonneg_left c2 hN
  have w1 := e s t P hst
  have w2 := e s t (N * (s' * gammaC b₁ + t' * gammaC b₂)) hst
  have w3 := e s' t' (s * (C * gammaC a₁)) hst'
  have w4 := e s' t' (t * (C * gammaC a₂)) hst'
  have w5 := e s t (N * gammaC (s' * b₁ + t' * b₂)) hst
  simp only [hL] at r3 r4
  linarith

/-! ## Next to 0 -/

/-- One factor, gamma: a variance below `δ` adds at most `k κ(δ)` more, for `k` events under it. -/
lemma mass_next (k : ℕ) {θ δ x : ℝ} (hθ : 0 ≤ θ) (hθδ : θ ≤ δ) (hδ : 0 < δ) (hx : 0 < x) :
    mass (gammaLaw θ) k x ≤ exp (k * gap (1 / δ)) * mass (gammaLaw δ) k x := by
  have key : ∀ θ, 0 < θ → θ ≤ δ → mass (gammaLaw θ) k x ≤ exp (k * gap (1 / δ)) * mass (gammaLaw δ) k x := by
    intro θ hθ hθδ
    have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
    have form : ∀ a, 0 < a → psi (gammaLaw (1 / a)) k x =
        gammaC a - gammaC (a + k) + (a + k) * log ((a + k) / (a + x)) := fun a ha => by
      have g1 := Gamma_pos_of_pos ha
      have g2 := Gamma_pos_of_pos (show 0 < k + a by positivity)
      rw [psi, mass_gamma (by positivity) k hx.le, one_div_one_div, log_mul (by positivity) (by positivity),
        log_mul (by positivity) (by positivity), log_div g2.ne' g1.ne', log_rpow ha, log_rpow (by positivity),
        log_div (by positivity) (by positivity), gammaC, gammaC, add_comm (k : ℝ) a]
      ring
    have anti : AntitoneOn (fun a => (a + k) * log ((a + k) / (a + x))) (Ioi 0) := by
      have hd : ∀ a, 0 < a → HasDerivAt (fun a => (a + k) * log ((a + k) / (a + x)))
          (log ((a + k) / (a + x)) + 1 - (a + k) / (a + x)) a := fun a ha => by
        have h1 : HasDerivAt (fun a : ℝ => a + k) 1 a := (hasDerivAt_id a).add_const _
        have h2 : HasDerivAt (fun a : ℝ => a + x) 1 a := (hasDerivAt_id a).add_const _
        have p1 : 0 < a + k := by positivity
        have p2 : 0 < a + x := by positivity
        have h4 : HasDerivAt (fun a : ℝ => (a + k) / (a + x)) ((1 * (a + x) - (a + k) * 1) / (a + x) ^ 2) a :=
          h1.div h2 p2.ne'
        have h3 := h1.mul (h4.log (div_pos p1 p2).ne')
        refine h3.congr_deriv ?_
        field_simp
        ring
      refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun a ha => (hd a ha).continuousAt.continuousWithinAt)
        (fun a ha => (hd a (interior_subset ha)).differentiableAt.differentiableWithinAt) fun a ha => ?_
      have ha : 0 < a := interior_subset ha
      rw [(hd a ha).deriv]
      have := log_le_sub_one_of_pos (show 0 < (a + k) / (a + x) by positivity)
      linarith
    have step : ∀ a, 0 < a → k * 1 ≤ gammaC (a + k) - gammaC a ∧
        gammaC (a + k) - gammaC a ≤ k * (1 + gap a) := fun a ha => by
      rcases hk.eq_or_lt with h0 | h0
      · rw [← h0]; simp
      obtain ⟨z, hz, he⟩ := exists_hasDerivAt_eq_slope gammaC (fun a => 1 + gap a) (show a < a + k by linarith)
        (fun z hz => (gammaC_hasDerivAt (ha.trans_le hz.1)).continuousAt.continuousWithinAt)
        fun z hz => gammaC_hasDerivAt (ha.trans hz.1)
      have hz0 : 0 < z := ha.trans hz.1
      rw [add_sub_cancel_left, eq_div_iff h0.ne'] at he
      have h1 := gap_nonneg hz0
      have h2 := (gap_strictAnti ha hz0 hz.1).le
      rw [← he, mul_comm _ (k : ℝ)]
      constructor <;> gcongr; linarith
    have hr : 0 < 1 / θ := by positivity
    have hp : 0 < 1 / δ := by positivity
    have hpr : 1 / δ ≤ 1 / θ := one_div_le_one_div_of_le hθ hθδ
    have f1 := form _ hr
    have f2 := form _ hp
    rw [one_div_one_div] at f1 f2
    have h1 : (1 / θ + k) * log ((1 / θ + k) / (1 / θ + x)) ≤ (1 / δ + k) * log ((1 / δ + k) / (1 / δ + x)) :=
      anti hp hr hpr
    have h2 := (step _ hr).1
    have h3 := (step _ hp).2
    have h4 : psi (gammaLaw θ) k x ≤ k * gap (1 / δ) + psi (gammaLaw δ) k x := by rw [f1, f2]; linarith
    have h5 := exp_le_exp.2 h4
    rwa [exp_add, psi, psi, exp_log ((gammaLaw_isFrailty hθ.le).mass_pos k hx),
      exp_log ((gammaLaw_isFrailty hδ.le).mass_pos k hx)] at h5
  rcases hθ.eq_or_lt with rfl | h
  · have h1 : Tendsto (fun θ => mass (gammaLaw θ) k x) (𝓝[>] 0) (𝓝 (mass (gammaLaw 0) k x)) :=
      ((FrailtyGamma.gamma_continuousOn k hx) 0 self_mem_Ici).tendsto.mono_left (nhdsWithin_mono _ Ioi_subset_Ici_self)
    refine le_of_tendsto h1 ?_
    filter_upwards [Ioc_mem_nhdsGT hδ] with θ hθ using key θ hθ.1 hθ.2
  · exact key θ h hθδ

/-- With the items' factors held, the cluster's factor has one sum of their integrated intensities: what a
cluster adds is a mean of `mass`. -/
lemma nest_mean {μc μi : Measure ℝ} (hc : IsFrailty μc) (hμ : IsFrailty μi) (S : Finset γ) (n : γ → ℕ) {A : γ → ℝ}
    (hA : ∀ g, 0 < A g) (hS : S.Nonempty) :
    nest μc μi S n A = ∫ u, (∏ g ∈ S, u g ^ n g) * mass μc (∑ g ∈ S, n g) (∑ g ∈ S, u g * A g)
      ∂(Measure.pi fun _ : γ => μi) ∧
    Integrable (fun u : γ → ℝ => (∏ g ∈ S, u g ^ n g) * mass μc (∑ g ∈ S, n g) (∑ g ∈ S, u g * A g))
      (Measure.pi fun _ : γ => μi) ∧ ∀ᵐ u ∂(Measure.pi fun _ : γ => μi), ∀ g, 0 < u g := by
  have p1 := hc.prob
  have p2 := hμ.prob
  have hu : ∀ᵐ u ∂(Measure.pi fun _ : γ => μi), ∀ g, 0 < u g := by
    rw [ae_all_iff]
    intro g
    exact (measurePreserving_eval (fun _ : γ => μi) g).quasiMeasurePreserving.ae hμ.pos
  -- the joint integrand
  set f : ℝ → (γ → ℝ) → ℝ := fun v u => ∏ g ∈ S, (v * u g) ^ n g * exp (-(v * u g * A g)) with hf
  have e1 : ∀ v u, f v u = (∏ g ∈ S, u g ^ n g) * (v ^ (∑ g ∈ S, n g) * exp (-(v * ∑ g ∈ S, u g * A g))) := fun v u => by
    simp only [hf, mul_pow, Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum]
    rw [← exp_sum, Finset.sum_neg_distrib, Finset.mul_sum]
    simp only [mul_assoc]; ring
  have e2 : ∀ v, 0 < v → ∫ u, f v u ∂(Measure.pi fun _ : γ => μi) = given μi S n A v := fun v hv => by
    have h := integral_fintype_prod_eq_prod (𝕜 := ℝ) (μ := fun _ : γ => μi)
      (fun g x => if g ∈ S then (v * x) ^ n g * exp (-(v * x * A g)) else 1)
    have h1 : ∀ u : γ → ℝ, ∏ g, (if g ∈ S then (v * u g) ^ n g * exp (-(v * u g * A g)) else 1) = f v u := fun u => by
      rw [Finset.prod_ite_mem, Finset.univ_inter]
    simp only [h1] at h
    have h2 : given μi S n A v = ∏ g, if g ∈ S then v ^ n g * mass μi (n g) (v * A g) else 1 := by
      rw [Finset.prod_ite_mem, Finset.univ_inter]; rfl
    rw [h, h2]
    refine Finset.prod_congr rfl fun g _ => ?_
    by_cases hg : g ∈ S
    · simp only [hg, ite_true, mass, ← integral_const_mul]
      congr 1; ext x; rw [mul_pow]; ring_nf
    · simp [hg]
  have ij : Integrable (Function.uncurry f) (μc.prod (Measure.pi fun _ : γ => μi)) := by
    refine Integrable.of_bound ?_ (∏ g ∈ S, ((n g).factorial / A g ^ n g : ℝ)) ?_
    · have : Continuous (Function.uncurry f) := by
        simp only [hf, Function.uncurry_def]; fun_prop
      exact this.aestronglyMeasurable
    · have h1 : ∀ᵐ q ∂(μc.prod (Measure.pi fun _ : γ => μi)), 0 < q.1 ∧ ∀ g, 0 < q.2 g := by
        have a1 := Measure.quasiMeasurePreserving_fst (μ := μc) (ν := Measure.pi fun _ : γ => μi) |>.ae hc.pos
        have a2 := Measure.quasiMeasurePreserving_snd (μ := μc) (ν := Measure.pi fun _ : γ => μi) |>.ae hu
        filter_upwards [a1, a2] with q h1 h2 using ⟨h1, h2⟩
      filter_upwards [h1] with q hq
      have h0 : ∀ g, 0 < q.1 * q.2 g := fun g => mul_pos hq.1 (hq.2 g)
      show ‖∏ g ∈ S, (q.1 * q.2 g) ^ n g * exp (-(q.1 * q.2 g * A g))‖ ≤ _
      rw [Real.norm_of_nonneg (Finset.prod_nonneg fun g _ => by have := h0 g; positivity)]
      exact Finset.prod_le_prod₀ (fun g _ => by have := h0 g; positivity) fun g _ =>
        pow_mul_exp_le (n g) (h0 g).le (hA g)
  have e3 : ∀ u : γ → ℝ, ∫ v, f v u ∂μc = (∏ g ∈ S, u g ^ n g) * mass μc (∑ g ∈ S, n g) (∑ g ∈ S, u g * A g) :=
    fun u => by simp only [e1, integral_const_mul]; rfl
  refine ⟨?_, ?_, hu⟩
  · have h1 : nest μc μi S n A = ∫ v, ∫ u, f v u ∂(Measure.pi fun _ : γ => μi) ∂μc := by
      refine integral_congr_ae ?_
      filter_upwards [hc.pos] with v hv using (e2 v hv).symm
    rw [h1, integral_integral_swap ij]
    simp only [e3]
  · have := ij.integral_prod_right
    simpa only [Function.uncurry, e3] using this

lemma nest_next {S : Finset γ} {n : γ → ℕ} {A : γ → ℝ} (hA : ∀ g, 0 < A g) {θc θi δ : ℝ} (hc : 0 ≤ θc)
    (hi : 0 ≤ θi) (hδ : 0 < δ) :
    (θc ≤ δ → log (nest (gammaLaw θc) (gammaLaw θi) S n A) ≤
      log (nest (gammaLaw δ) (gammaLaw θi) S n A) + (∑ g ∈ S, n g : ℕ) * gap (1 / δ)) ∧
    (θi ≤ δ → log (nest (gammaLaw θc) (gammaLaw θi) S n A) ≤
      log (nest (gammaLaw θc) (gammaLaw δ) S n A) + (∑ g ∈ S, n g : ℕ) * gap (1 / δ)) := by
  have Fc := gammaLaw_isFrailty hc
  have Fi := gammaLaw_isFrailty hi
  have Fδ := gammaLaw_isFrailty hδ.le
  have fin : ∀ {x y K : ℝ}, 0 < x → 0 < y → x ≤ exp K * y → log x ≤ log y + K := fun {x y K} hx hy h => by
    have := log_le_log hx h
    rwa [log_mul (exp_pos _).ne' hy.ne', log_exp, add_comm] at this
  constructor
  · intro h
    rcases S.eq_empty_or_nonempty with rfl | hS
    · have := Fc.prob; have := Fδ.prob; simp [nest]
    obtain ⟨a1, a2, a3⟩ := nest_mean Fc Fi S n hA hS
    obtain ⟨b1, b2, -⟩ := nest_mean Fδ Fi S n hA hS
    refine fin (nest_pos Fc Fi hA) (nest_pos Fδ Fi hA) ?_
    rw [a1, b1, ← integral_const_mul]
    refine integral_mono_ae a2 (b2.const_mul _) ?_
    filter_upwards [a3] with u hu
    have hx : 0 < ∑ g ∈ S, u g * A g := Finset.sum_pos (fun g _ => mul_pos (hu g) (hA g)) hS
    have h1 := mass_next (∑ g ∈ S, n g) hc h hδ hx
    have h2 : 0 ≤ ∏ g ∈ S, u g ^ n g := Finset.prod_nonneg fun g _ => pow_nonneg (hu g).le _
    exact (mul_le_mul_of_nonneg_left h1 h2).trans (le_of_eq (by ring))
  · intro h
    refine fin (nest_pos Fc Fi hA) (nest_pos Fc Fδ hA) ?_
    unfold nest
    rw [← integral_const_mul]
    refine integral_mono_ae (given_integrable Fc Fi hA) ((given_integrable Fc Fδ hA).const_mul _) ?_
    filter_upwards [Fc.pos] with v hv
    show given (gammaLaw θi) S n A v ≤ exp _ * given (gammaLaw δ) S n A v
    rw [Nat.cast_sum, Finset.sum_mul, exp_sum, given, given, ← Finset.prod_mul_distrib]
    refine Finset.prod_le_prod₀ (fun g _ => mul_nonneg (pow_nonneg hv.le _) (Fi.mass_pos _ (mul_pos hv (hA g))).le)
      fun g _ => ?_
    have h1 := mass_next (n g) hi h hδ (mul_pos hv (hA g))
    exact (mul_le_mul_of_nonneg_left h1 (pow_nonneg hv.le (n g))).trans (le_of_eq (by ring))

/-- **Lemma 10** of recurrent_frailty.rst (next to 0). Let `κ(δ) = log(1 / δ) - F(1 / δ)`, which is
`gap (1 / δ)`. A variance of the clusters below `δ` gives at most `n κ(δ)` more than `δ` does, for `n` events
in all, whatever the variance of the items and the parameters; and the same with the two changed about. -/
theorem recurrent_nested_next {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d) {φ : E} (hφ : φ ∈ d.range)
    {θc θi δ : ℝ} (hc : 0 ≤ θc) (hi : 0 ≤ θi) (hδ : 0 < δ) :
    (θc ≤ δ → nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
      nestedLogLik d clus φ (gammaLaw δ) (gammaLaw θi) + Fintype.card F * gap (1 / δ)) ∧
    (θi ≤ δ → nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi) ≤
      nestedLogLik d clus φ (gammaLaw θc) (gammaLaw δ) + Fintype.card F * gap (1 / δ)) := by
  have hcard : ∑ k : κ, ((∑ g with clus g = k, d.count g : ℕ) : ℝ) * gap (1 / δ) = Fintype.card F * gap (1 / δ) := by
    rw [← Finset.sum_mul, ← Nat.cast_sum, Finset.sum_fiberwise]
    congr 2
    exact (Finset.card_eq_sum_card_fiberwise (f := fun f : F => d.group (d.at f)) (s := Finset.univ)
      (t := Finset.univ) fun _ _ => Finset.mem_univ _).symm
  constructor <;> intro h
  · have h1 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) =>
      (nest_next (S := Finset.univ.filter fun g => clus g = k) (n := d.count) (seen_pos hw hφ) hc hi hδ).1 h
    rw [Finset.sum_add_distrib, hcard] at h1
    unfold nestedLogLik; linarith
  · have h1 := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) =>
      (nest_next (S := Finset.univ.filter fun g => clus g = k) (n := d.count) (seen_pos hw hφ) hc hi hδ).2 h
    rw [Finset.sum_add_distrib, hcard] at h1
    unfold nestedLogLik; linarith

/-- **Lemma 10**, on `κ`: it is above 0 and goes to 0 with the variance. -/
theorem recurrent_nested_kappa : (∀ δ, 0 < δ → 0 < gap (1 / δ)) ∧ Tendsto (fun δ : ℝ => gap (1 / δ)) (𝓝[>] 0) (𝓝 0) := by
  have h : Tendsto (fun δ : ℝ => 1 / δ) (𝓝[>] 0) atTop := by
    simpa only [one_div] using tendsto_inv_nhdsGT_zero (𝕜 := ℝ)
  exact ⟨fun δ hδ => gap_pos (by positivity), gap_tendsto.comp h⟩

end Surpyval.RecurrentFrailtyNestedBetween

#print axioms Surpyval.RecurrentFrailtyNestedBetween.recurrent_nested_concave
#print axioms Surpyval.RecurrentFrailtyNestedBetween.recurrent_nested_between_convex
#print axioms Surpyval.RecurrentFrailtyNestedBetween.recurrent_nested_between
#print axioms Surpyval.RecurrentFrailtyNestedBetween.recurrent_nested_next
#print axioms Surpyval.RecurrentFrailtyNestedBetween.recurrent_nested_kappa
