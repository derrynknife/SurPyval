import SurpyvalProofs.FrailtyPrekopa
import SurpyvalProofs.FrailtyCeiling
import SurpyvalProofs.FrailtyExists

/-!
# Shared frailty: one best answer at each variance

Theorem 7 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyExists Surpyval.FrailtyCeiling
  Surpyval.FrailtyPrekopa

namespace Surpyval.FrailtyConcave

set_option linter.unusedSectionVars false

/-- Prékopa's theorem for the integral over the line of an exponential: where the exponent at a mean is
at least the mean of the exponents, so is the log of the integral; and more if it is more. -/
lemma log_integral_exp {p₁ p₂ p₃ : ℝ → ℝ} (c₁ : Continuous p₁) (c₂ : Continuous p₂)
    (i₁ : Integrable fun w => exp (p₁ w)) (i₂ : Integrable fun w => exp (p₂ w))
    (i₃ : Integrable fun w => exp (p₃ w)) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1)
    (H : ∀ x y, a * p₁ x + b * p₂ y ≤ p₃ (a * x + b * y)) :
    a * log (∫ w, exp (p₁ w)) + b * log (∫ w, exp (p₂ w)) ≤ log (∫ w, exp (p₃ w)) ∧
      ((∀ x y, a * p₁ x + b * p₂ y < p₃ (a * x + b * y)) →
        a * log (∫ w, exp (p₁ w)) + b * log (∫ w, exp (p₂ w)) < log (∫ w, exp (p₃ w))) := by
  have e (x y : ℝ) : exp (p₁ x) ^ a * exp (p₂ y) ^ b = exp (a * p₁ x + b * p₂ y) := by
    rw [← exp_mul, ← exp_mul, ← exp_add]; ring_nf
  have pos {p : ℝ → ℝ} (i : Integrable fun w => exp (p w)) : 0 < ∫ w, exp (p w) :=
    integral_exp_pos i
  have h := prekopa_leindler (f := fun w => exp (p₁ w)) (g := fun w => exp (p₂ w)) (h := fun w => exp (p₃ w))
    (I := univ) (J := univ) ordConnected_univ isOpen_univ univ_nonempty i₁.integrableOn
    c₁.rexp.continuousOn (fun _ _ => exp_pos _) ordConnected_univ isOpen_univ univ_nonempty
    i₂.integrableOn c₂.rexp.continuousOn (fun _ _ => exp_pos _) i₃ (fun _ => (exp_pos _).le) ha hb hab
    fun x _ y _ => by simp only [e]; exact exp_le_exp.mpr (H x y)
  simp only [Measure.restrict_univ, e] at h
  have q₁ := pos i₁
  have q₂ := pos i₂
  have l : log ((∫ w, exp (p₁ w)) ^ a * (∫ w, exp (p₂ w)) ^ b) =
      a * log (∫ w, exp (p₁ w)) + b * log (∫ w, exp (p₂ w)) := by
    rw [log_mul (rpow_pos_of_pos q₁ a).ne' (rpow_pos_of_pos q₂ b).ne', log_rpow q₁, log_rpow q₂]
  have q : 0 < (∫ w, exp (p₁ w)) ^ a * (∫ w, exp (p₂ w)) ^ b := by positivity
  exact ⟨l ▸ log_le_log q h.1, fun Hs => l ▸ log_lt_log q (h.2 fun x _ y _ => exp_lt_exp.mpr (Hs x y))⟩

/-- What the proof uses of a law at `θ = 1 / ν`: `r` is linear and `q` strictly convex. -/
structure Bends (r q : ℝ → ℝ) : Prop where
  cr : Continuous r
  cq : Continuous q
  linear : ∀ x y a b : ℝ, a + b = 1 → r (a * x + b * y) = a * r x + b * r y
  strict : StrictConvexOn ℝ univ q

lemma gamma_bends : Bends (fun _ => 0) fun w => exp w - w :=
  ⟨continuous_const, by fun_prop, fun _ _ _ _ _ => by ring,
    ⟨convex_univ, fun x _ y _ h a b ha hb hab => by
      have := strictConvexOn_exp.2 (mem_univ x) (mem_univ y) h ha hb hab
      simp only [smul_eq_mul] at *; linarith⟩⟩

lemma lognormal_bends : Bends (fun _ => 0) fun w => w ^ 2 / 2 :=
  ⟨continuous_const, by fun_prop, fun _ _ _ _ _ => by ring,
    ⟨convex_univ, fun x _ y _ h a b ha hb hab => by
      simp only [smul_eq_mul]
      have : 0 < a * b * (x - y) ^ 2 := by have := sub_ne_zero.mpr h; positivity
      obtain rfl : b = 1 - a := by linarith
      nlinarith⟩⟩

lemma invGauss_bends : Bends (fun w => -w / 2) fun w => cosh w - 1 :=
  ⟨by fun_prop, by fun_prop, fun _ _ _ _ _ => by ring,
    ⟨convex_univ, fun x _ y _ h a b ha hb hab => by
      have h1 := strictConvexOn_exp.2 (mem_univ x) (mem_univ y) h ha hb hab
      have h2 := strictConvexOn_exp.2 (mem_univ (-x)) (mem_univ (-y)) (fun e => h (neg_injective e)) ha hb hab
      simp only [smul_eq_mul, cosh_eq] at *
      rw [show a * -x + b * -y = -(a * x + b * y) by ring] at h2
      linarith⟩⟩

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- The cumulative hazard of a group at the frailty `exp w`, at a mean of two places. -/
lemma hazard_mean {φ₁ φ₂ : κ → ℝ} (g : γ) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (x y : ℝ) :
    exp (a * x + b * y) * d.hazard (a • φ₁ + b • φ₂) g ≤
        a * (exp x * d.hazard φ₁ g) + b * (exp y * d.hazard φ₂ g) ∧
      ((∃ m, d.group m = g ∧ x + d.y m ⬝ᵥ φ₁ ≠ y + d.y m ⬝ᵥ φ₂) →
        exp (a * x + b * y) * d.hazard (a • φ₁ + b • φ₂) g <
          a * (exp x * d.hazard φ₁ g) + b * (exp y * d.hazard φ₂ g)) := by
  have e (m) : exp (a * x + b * y) * d.atom (a • φ₁ + b • φ₂) m =
      exp (a * (x + d.y m ⬝ᵥ φ₁ + d.o m) + b * (y + d.y m ⬝ᵥ φ₂ + d.o m)) := by
    unfold Data.atom
    rw [← exp_add, dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    congr 1; linear_combination (-(d.o m)) * hab
  have e₁ (m) : exp x * d.atom φ₁ m = exp (x + d.y m ⬝ᵥ φ₁ + d.o m) := by
    unfold Data.atom; rw [← exp_add]; ring_nf
  have e₂ (m) : exp y * d.atom φ₂ m = exp (y + d.y m ⬝ᵥ φ₂ + d.o m) := by
    unfold Data.atom; rw [← exp_add]; ring_nf
  have s : a * (exp x * d.hazard φ₁ g) + b * (exp y * d.hazard φ₂ g) =
      ∑ m with d.group m = g, (a * exp (x + d.y m ⬝ᵥ φ₁ + d.o m) + b * exp (y + d.y m ⬝ᵥ φ₂ + d.o m)) := by
    unfold Data.hazard
    simp only [Finset.mul_sum, Finset.sum_add_distrib, e₁, e₂]
  have t (m) : exp (a * (x + d.y m ⬝ᵥ φ₁ + d.o m) + b * (y + d.y m ⬝ᵥ φ₂ + d.o m)) ≤
      a * exp (x + d.y m ⬝ᵥ φ₁ + d.o m) + b * exp (y + d.y m ⬝ᵥ φ₂ + d.o m) := by
    simpa using convexOn_exp.2 (mem_univ (x + d.y m ⬝ᵥ φ₁ + d.o m)) (mem_univ (y + d.y m ⬝ᵥ φ₂ + d.o m))
      ha.le hb.le hab
  rw [s, Data.hazard, Finset.mul_sum]
  simp only [e]
  refine ⟨Finset.sum_le_sum fun m _ => t m, fun ⟨m, hm, hne⟩ => ?_⟩
  refine Finset.sum_lt_sum (fun m _ => t m) ⟨m, by simpa using hm, ?_⟩
  simpa using strictConvexOn_exp.2 (mem_univ (x + d.y m ⬝ᵥ φ₁ + d.o m))
    (mem_univ (y + d.y m ⬝ᵥ φ₂ + d.o m)) (fun h => hne (by linarith)) ha hb hab

lemma count_zero_of_no_hazard {φ : κ → ℝ} {g : γ} (h : d.hazard φ g = 0) : d.count g = 0 := by
  by_contra hD; exact absurd h (hazard_pos_of_count d φ hD).ne'

/-- What a group adds is concave in the parameters, and strictly so between two places at which one of
its atoms differs. -/
lemma psi_mean {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r q : ℝ → ℝ} (hM : Mixes law A r q) (hB : Bends r q)
    (h0 : law 0 = Measure.dirac 1) {θ : ℝ} (hθ : 0 ≤ θ) {φ₁ φ₂ : κ → ℝ} (g : γ) {a b : ℝ} (ha : 0 < a)
    (hb : 0 < b) (hab : a + b = 1) :
    a * psi (law θ) (d.count g) (d.hazard φ₁ g) + b * psi (law θ) (d.count g) (d.hazard φ₂ g) ≤
        psi (law θ) (d.count g) (d.hazard (a • φ₁ + b • φ₂) g) ∧
      ((∃ m, d.group m = g ∧ d.y m ⬝ᵥ φ₁ ≠ d.y m ⬝ᵥ φ₂) →
        a * psi (law θ) (d.count g) (d.hazard φ₁ g) + b * psi (law θ) (d.count g) (d.hazard φ₂ g) <
          psi (law θ) (d.count g) (d.hazard (a • φ₁ + b • φ₂) g)) := by
  rcases hazard_pos_or d φ₁ g with h | ⟨hno, h⟩
  swap
  · have := (hM.frailty θ hθ).prob
    refine ⟨?_, fun ⟨m, hm, _⟩ => absurd hm (hno m)⟩
    rw [h, h, h, count_zero_of_no_hazard d (h φ₁)]
    simp [psi, mass]
  have hp (φ : κ → ℝ) : 0 < d.hazard φ g := by
    rcases hazard_pos_or d φ g with h' | ⟨-, h'⟩
    · exact h'
    · rw [h' φ₁] at h; exact absurd h (lt_irrefl _)
  rcases hθ.eq_or_lt with rfl | hθ
  · -- no frailty
    have hz := hazard_mean d (φ₁ := φ₁) (φ₂ := φ₂) g ha hb hab 0 0
    simp only [mul_zero, add_zero, exp_zero, one_mul, zero_add] at hz
    simp only [h0, psi, mass_dirac, log_exp]
    exact ⟨by linarith [hz.1], fun hm => by linarith [hz.2 hm]⟩
  · set ν := 1 / θ with hν
    have hν0 : 0 < ν := by positivity
    have hθν : θ = 1 / ν := by rw [hν, one_div_one_div]
    set D := d.count g
    -- the exponent over the log of the frailty
    let p : (κ → ℝ) → ℝ → ℝ := fun φ w => D * w - exp w * d.hazard φ g + (r w - ν * q w)
    have cp (φ) : Continuous (p φ) := by
      have := hB.cr; have := hB.cq; fun_prop
    have pe (φ : κ → ℝ) (w : ℝ) : exp w ^ D * exp (-(exp w * d.hazard φ g)) * exp (r w) * exp (-(ν * q w)) =
        exp (p φ w) := by
      rw [← exp_natCast_mul, ← exp_add, ← exp_add, ← exp_add]; simp only [p]; ring_nf
    have ip (φ) : Integrable fun w => exp (p φ w) := by
      have := hM.integrable ν hν0 _ ((likely_exact D (hp φ)).integrable (hM.frailty _ (by positivity)))
      simpa only [pe] using this
    have ps (φ) : psi (law θ) D (d.hazard φ g) = A ν + log (∫ w, exp (p φ w)) := by
      have := hM.log_mean (likely_exact D (hp φ)) hν0
      rw [← hθν] at this
      simpa only [psi, mass, FrailtyCeiling.inner, pe] using this
    have key := log_integral_exp (cp φ₁) (cp φ₂) (ip φ₁) (ip φ₂) (ip (a • φ₁ + b • φ₂)) ha hb hab
    have hA : a * A ν + b * A ν = A ν := by rw [← add_mul, hab, one_mul]
    -- the exponent is concave in both together
    have H (x y : ℝ) : a * p φ₁ x + b * p φ₂ y ≤ p (a • φ₁ + b • φ₂) (a * x + b * y) ∧
        ((x ≠ y ∨ ∃ m, d.group m = g ∧ x + d.y m ⬝ᵥ φ₁ ≠ y + d.y m ⬝ᵥ φ₂) →
          a * p φ₁ x + b * p φ₂ y < p (a • φ₁ + b • φ₂) (a * x + b * y)) := by
      have h1 := hazard_mean d (φ₁ := φ₁) (φ₂ := φ₂) g ha hb hab x y
      have h2 := hB.linear x y a b hab
      have h3 : q (a * x + b * y) ≤ a * q x + b * q y := by
        simpa using hB.strict.convexOn.2 (mem_univ x) (mem_univ y) ha.le hb.le hab
      have h3' := mul_le_mul_of_nonneg_left h3 hν0.le
      have h1l := h1.1
      constructor
      · simp only [p]; rw [h2]; nlinarith
      · rintro (hxy | hm)
        · have h4 : q (a * x + b * y) < a * q x + b * q y := by
            simpa using hB.strict.2 (mem_univ x) (mem_univ y) hxy ha hb hab
          have h4' := mul_lt_mul_of_pos_left h4 hν0
          simp only [p]; rw [h2]; nlinarith
        · have h4 := h1.2 hm
          simp only [p]; rw [h2]; nlinarith
    obtain ⟨k1, k2⟩ := key fun x y => (H x y).1
    rw [ps, ps, ps]
    refine ⟨by linarith, fun ⟨m, hm, hne⟩ => ?_⟩
    have := k2 fun x y => (H x y).2 (by
      by_cases hxy : x = y
      · exact Or.inr ⟨m, hm, by rw [hxy]; exact fun h => hne (add_left_cancel h)⟩
      · exact Or.inl hxy)
    linarith

lemma range_convex : Convex ℝ d.range := by
  intro φ₁ h₁ φ₂ h₂ a b ha hb hab k hk
  have p₁ := h₁ k hk
  have p₂ := h₂ k hk
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rcases ha.eq_or_lt with rfl | ha
  · rw [show b = 1 by linarith]; linarith
  · have : 0 ≤ b * φ₂ k := by positivity
    have : 0 < a * φ₁ k := by positivity
    linarith

/-- **Theorem 7** of `frailty.rst`, for a law with the form of the three (`gamma_strict`,
`lognormal_strict`, `invGauss_strict` below): at each `θ` the log-likelihood is strictly concave in the
parameters. -/
theorem logLik_strict {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r q : ℝ → ℝ} (hM : Mixes law A r q)
    (hB : Bends r q) (h0 : law 0 = Measure.dirac 1) (hs : d.Spans) {θ : ℝ} (hθ : 0 ≤ θ) :
    StrictConcaveOn ℝ d.range fun φ => d.logLik φ (law θ) := by
  refine ⟨range_convex d, fun φ₁ h₁ φ₂ h₂ hne a b ha hb hab => ?_⟩
  -- some atom differs
  obtain ⟨m, hm⟩ : ∃ m, d.y m ⬝ᵥ φ₁ ≠ d.y m ⬝ᵥ φ₂ := by
    by_contra h
    push Not at h
    exact hne (sub_eq_zero.mp (hs (φ₁ - φ₂) fun m => by rw [dotProduct_sub, h m, sub_self]))
  have F1 : a * d.failures φ₁ + b * d.failures φ₂ ≤ d.failures (a • φ₁ + b • φ₂) := by
    unfold Data.failures
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun f _ => ?_
    have h : a * d.logShape φ₁ f + b * d.logShape φ₂ f ≤ d.logShape (a • φ₁ + b • φ₂) f := by
      cases hf : d.shape f with
      | none => simp [Data.logShape, hf]
      | some k =>
        have := strictConcaveOn_log_Ioi.concaveOn.2 (h₁ k ⟨f, hf⟩) (h₂ k ⟨f, hf⟩) ha.le hb.le hab
        simpa [Data.logShape, hf] using this
    rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    linarith
  have G1 : a * ∑ g, psi (law θ) (d.count g) (d.hazard φ₁ g) + b * ∑ g, psi (law θ) (d.count g) (d.hazard φ₂ g) <
      ∑ g, psi (law θ) (d.count g) (d.hazard (a • φ₁ + b • φ₂) g) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_lt_sum (fun g _ => (psi_mean d hM hB h0 hθ g ha hb hab).1)
      ⟨d.group m, Finset.mem_univ _, (psi_mean d hM hB h0 hθ _ ha hb hab).2 ⟨m, rfl, hm⟩⟩
  simp only [smul_eq_mul]
  unfold Data.logLik
  linarith

/-- **Theorem 7**, the gamma. -/
theorem gamma_strict (hs : d.Spans) {θ : ℝ} (hθ : 0 ≤ θ) :
    StrictConcaveOn ℝ d.range fun φ => d.logLik φ (gammaLaw θ) :=
  logLik_strict d gamma_mixes gamma_bends gammaLaw_zero hs hθ

/-- **Theorem 7**, the lognormal. -/
theorem lognormal_strict (hs : d.Spans) {θ : ℝ} (hθ : 0 ≤ θ) :
    StrictConcaveOn ℝ d.range fun φ => d.logLik φ (lognormalLaw θ) :=
  logLik_strict d lognormal_mixes lognormal_bends lognormalLaw_zero hs hθ

/-- **Theorem 7**, the inverse Gaussian. -/
theorem invGauss_strict (hs : d.Spans) {θ : ℝ} (hθ : 0 ≤ θ) :
    StrictConcaveOn ℝ d.range fun φ => d.logLik φ (invGaussLaw θ) :=
  logLik_strict d invGauss_mixes invGauss_bends invGaussLaw_zero hs hθ

lemma range_isOpen : IsOpen d.range := by
  have : d.range = ⋂ k ∈ {k | d.IsShape k}, {φ : κ → ℝ | 0 < φ k} := by ext; simp [Data.range]
  rw [this]
  exact (Set.toFinite _).isOpen_biInter fun k _ => isOpen_lt continuous_const (continuous_apply k)

/-- What strict concavity says of the best answer at one variance (the end of Theorem 7): a highest
point is the only one, every peak is it, and so is every point with a slope of zero. -/
theorem frailty_one_best {f : (κ → ℝ) → ℝ} (hf : StrictConcaveOn ℝ d.range f) {φ : κ → ℝ}
    (hφ : φ ∈ d.range) (hb : ∀ φ' ∈ d.range, f φ' ≤ f φ) :
    (∀ φ' ∈ d.range, (∀ φ'' ∈ d.range, f φ'' ≤ f φ') → φ' = φ) ∧
    (∀ φ' ∈ d.range, IsLocalMax f φ' → φ' = φ) ∧
    ∀ φ' ∈ d.range, HasFDerivAt f (0 : (κ → ℝ) →L[ℝ] ℝ) φ' → φ' = φ := by
  have uniq : ∀ φ' ∈ d.range, (∀ φ'' ∈ d.range, f φ'' ≤ f φ') → φ' = φ := fun φ' h' hb' =>
    hf.eq_of_isMaxOn (isMaxOn_iff.mpr hb') (isMaxOn_iff.mpr hb) h' hφ
  refine ⟨uniq, fun φ' h' hl => uniq φ' h' ?_, fun φ' h' hd => uniq φ' h' fun φ'' h'' => ?_⟩
  · exact isMaxOn_iff.mp (IsMaxOn.of_isLocalMaxOn_of_concaveOn h' (hl.on _) hf.concaveOn)
  · -- the slope along the line to any other point is 0, and the function lies below its tangent
    by_contra hlt
    push Not at hlt
    have hg : ConcaveOn ℝ (Icc (0 : ℝ) 1) fun t => f (φ' + t • (φ'' - φ')) := by
      refine ⟨convex_Icc 0 1, fun x hx y hy a b ha hb hab => ?_⟩
      have m (t : ℝ) (ht : t ∈ Icc (0 : ℝ) 1) : φ' + t • (φ'' - φ') ∈ d.range := by
        have := range_convex d h' h'' (show 0 ≤ 1 - t by linarith [ht.2]) ht.1 (by ring)
        convert this using 1; module
      have := hf.concaveOn.2 (m x hx) (m y hy) ha hb hab
      convert this using 2
      obtain rfl : b = 1 - a := by linarith
      simp only [smul_eq_mul]; module
    have hd' : HasDerivAt (fun t : ℝ => f (φ' + t • (φ'' - φ'))) 0 0 := by
      have l : HasDerivAt (fun t : ℝ => φ' + t • (φ'' - φ')) (φ'' - φ') 0 := by
        simpa using ((hasDerivAt_id' (0 : ℝ)).smul_const (φ'' - φ')).const_add φ'
      have hd0 : HasFDerivAt f (0 : (κ → ℝ) →L[ℝ] ℝ) (φ' + (0 : ℝ) • (φ'' - φ')) := by simpa using hd
      have h := hd0.comp_hasDerivAt (0 : ℝ) l
      exact h
    have := hg.slope_le_of_hasDerivAt ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩ one_pos hd'
    rw [slope_def_field] at this
    simp at this
    linarith

#print axioms gamma_strict
#print axioms lognormal_strict
#print axioms invGauss_strict
#print axioms frailty_one_best

end Surpyval.FrailtyConcave
