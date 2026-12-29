import SurpyvalProofs.FrailtyInspectedEnd

/-!
# Shared frailty, units inspected: a number for the end, and one ceiling over every variance

What `maximum_check()` uses of Theorem 17 of `docs/proofs/frailty.rst` at a variance without end, and "Why the regions
cover everything".
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyCeiling Surpyval.FrailtyConcave Surpyval.FrailtyInspected
  Surpyval.FrailtyInspectedEnd

namespace Surpyval.FrailtyInspectedCover

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

/-! ## The integrals of the likelihoods over all log frailties -/

/-- `J_g`: the integral of a group's likelihood over all log frailties `w`. -/
noncomputable def whole (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) : ℝ := ∫ w, d.lik φ g (exp w)

lemma lik_exp_continuous (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) : Continuous fun w => d.lik φ g (exp w) := by
  unfold Inspected.lik
  exact continuous_finsetProd _ fun i _ => ((d.unit i).lik_continuous φ).comp continuous_exp

variable {d : Inspected κ ι γ}

/-- In a held group it is finite. -/
lemma whole_integrable (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {g : γ} (hg : Held d g) :
    Integrable fun w => d.lik φ g (exp w) := by
  obtain ⟨⟨i, hi, hp'⟩, j, hj, hq'⟩ := hg
  obtain ⟨p, hp⟩ := Option.ne_none_iff_exists'.mp hp'
  obtain ⟨q, hq⟩ := Option.ne_none_iff_exists'.mp hq'
  have L := d.likely hd hφ g
  have by_bound {G : ℝ → ℝ} (hG : Integrable G) (h : ∀ w, d.lik φ g (exp w) ≤ G w) :
      Integrable fun w => d.lik φ g (exp w) :=
    hG.mono' (lik_exp_continuous d φ g).aestronglyMeasurable (ae_of_all _ fun w => by
      rw [norm_of_nonneg (L.pos _ (exp_pos w)).le]; exact h w)
  by_cases h : i = j ∧ ∃ y o, d.unit i = .failed y o
  · obtain ⟨-, y, o, hx⟩ := h
    refine by_bound (failure_integral (level φ y o)).1 fun w => ?_
    classical
    have hi' : i ∈ Finset.univ.filter fun k => d.group k = g := by simp [hi]
    unfold Inspected.lik
    rw [← Finset.mul_prod_erase _ _ hi', hx]
    exact mul_le_of_le_one_right (by simp only [Unit.lik]; positivity)
      (Finset.prod_le_one₀ (fun k _ => (Unit.lik_pos (hd k) hφ (exp_pos w)).le)
        fun k _ => (d.unit k).lik_le_one (exp_pos w))
  · have he : lowPow (d.unit i) = 0 ∨ lowPow (d.unit i) = 1 := by cases d.unit i <;> simp [lowPow]
    refine by_bound (pair_integral _ he (level φ p.1 p.2) (level φ q.1 q.2)).1 fun w => ?_
    rw [← hi]
    exact (pair_le hd hφ (hi.trans hj.symm) hp hq (exp_pos w)).resolve_right h

lemma whole_pos (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {g : γ} (hg : Held d g) : 0 < whole d φ g := by
  have i := whole_integrable hd hφ hg
  have p := fun w => (d.likely hd hφ g).pos _ (exp_pos w)
  unfold whole
  rw [integral_pos_iff_support_of_nonneg (fun w => (p w).le) i]
  have : Function.support (fun w => d.lik φ g (exp w)) = univ := by ext w; simp [(p w).ne']
  rw [this]; simp

open Classical in
/-- The held groups. -/
noncomputable def heldGroups (d : Inspected κ ι γ) : Finset γ := Finset.univ.filter fun g => Held d g

/-- What the end is bounded by: the shapes and the logs of the `J_g`, over the held groups. -/
noncomputable def heldSum (d : Inspected κ ι γ) (φ : κ → ℝ) : ℝ := d.shapes φ + ∑ g ∈ heldGroups d, log (whole d φ g)

/-- With a law whose density over `w` is at most `m` the log-likelihood is at most `log m` for each held group and
`heldSum`. -/
theorem logLik_le_heldSum (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) {μ : Measure ℝ} (hμ : IsFrailty μ) {m : ℝ}
    (hm0 : 0 < m) (hm : DensityAt μ m) : d.logLik φ μ ≤ (heldGroups d).card * log m + heldSum d φ := by
  refine (logLik_le_held hd hφ hμ (heldGroups d)).trans ?_
  have one : ∀ g ∈ heldGroups d, log (∫ u, d.lik φ g u ∂μ) ≤ log m + log (whole d φ g) := by
    classical
    intro g hg
    have hg : Held d g := by unfold heldGroups at hg; exact (Finset.mem_filter.mp hg).2
    have L := d.likely hd hφ g
    rw [← log_mul hm0.ne' (whole_pos hd hφ hg).ne']
    exact log_le_log (hμ.integral_pos (L.integrable hμ) L.pos)
      (hm _ (L.integrable hμ) (fun u hu => (L.pos u hu).le) _ (whole_integrable hd hφ hg) fun w => le_rfl)
  have := Finset.sum_le_sum one
  rw [Finset.sum_add_distrib, Finset.sum_const, nsmul_eq_mul] at this
  unfold heldSum; linarith

/-- `heldSum` is concave in the parameters, so tangent planes bound it. -/
theorem heldSum_concave (hd : d.Legal) : ConcaveOn ℝ d.range (heldSum d) := by
  refine ⟨d.range_convex, fun φ₁ h₁ φ₂ h₂ a b ha hb hab => ?_⟩
  rcases ha.eq_or_lt with rfl | ha
  · rw [show b = 1 by linarith]; simp
  rcases hb.eq_or_lt with rfl | hb
  · rw [show a = 1 by linarith]; simp
  have h₃ := d.range_convex h₁ h₂ ha.le hb.le hab
  have s : a * d.shapes φ₁ + b * d.shapes φ₂ ≤ d.shapes (a • φ₁ + b • φ₂) := by
    unfold Inspected.shapes
    cases h : d.shape with
    | none => simp
    | some k =>
      have := strictConcaveOn_log_Ioi.concaveOn.2 (h₁ k h) (h₂ k h) ha.le hb.le hab
      simp only [smul_eq_mul, Option.elim_some, Pi.add_apply, Pi.smul_apply] at this ⊢
      have := mul_le_mul_of_nonneg_left this (Nat.cast_nonneg (α := ℝ) (∑ i, (d.unit i).known))
      linarith
  have cond (g : γ) (w v : ℝ) : a * log (d.lik φ₁ g (exp w)) + b * log (d.lik φ₂ g (exp v)) ≤
      log (d.lik (a • φ₁ + b • φ₂) g (exp (a * w + b * v))) := by
    unfold Inspected.lik
    rw [log_prod fun i _ => (Unit.lik_pos (hd i) h₁ (exp_pos w)).ne',
      log_prod fun i _ => (Unit.lik_pos (hd i) h₂ (exp_pos v)).ne',
      log_prod fun i _ => (Unit.lik_pos (hd i) h₃ (exp_pos _)).ne',
      Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => Unit.log_lik_mean (hd i) h₁ h₂ ha hb hab w v
  have grp : ∀ g ∈ heldGroups d, a * log (whole d φ₁ g) + b * log (whole d φ₂ g) ≤
      log (whole d (a • φ₁ + b • φ₂) g) := by
    classical
    intro g hg
    have hg : Held d g := by unfold heldGroups at hg; exact (Finset.mem_filter.mp hg).2
    have e {φ : κ → ℝ} (hφ : φ ∈ d.range) (w : ℝ) : exp (log (d.lik φ g (exp w))) = d.lik φ g (exp w) :=
      exp_log ((d.likely hd hφ g).pos _ (exp_pos w))
    have c {φ : κ → ℝ} (hφ : φ ∈ d.range) : Continuous fun w => log (d.lik φ g (exp w)) :=
      (lik_exp_continuous d φ g).log fun w => ((d.likely hd hφ g).pos _ (exp_pos w)).ne'
    have k := (log_integral_exp (c h₁) (c h₂) (by simpa only [e h₁] using whole_integrable hd h₁ hg)
      (by simpa only [e h₂] using whole_integrable hd h₂ hg) (p₃ := fun w => log (d.lik (a • φ₁ + b • φ₂) g (exp w)))
      (by simpa only [e h₃] using whole_integrable hd h₃ hg) ha hb hab (cond g)).1
    simp only [e h₁, e h₂, e h₃] at k
    exact k
  have G := Finset.sum_le_sum grp
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at G
  simp only [smul_eq_mul]
  unfold heldSum
  linarith

/-- *That does not change along `U`*: where each held group moves by one number, and the shape stays, `heldSum` is the
same. So it is enough to bound it over parameters that reach all others by such moves, as the code does. -/
theorem heldSum_moves {φ v : κ → ℝ} (hs : ∀ k, d.shape = some k → v k = 0)
    (h : ∀ g ∈ heldGroups d, ∃ c, ∀ i, d.group i = g → ∀ y o, (d.unit i = .failed y o ∨ d.unit i = .running y o ∨
      (∃ y' o', d.unit i = .between y o y' o' ∨ d.unit i = .between y' o' y o) ∨ d.unit i = .foundFailed y o) →
        y ⬝ᵥ v = c) : heldSum d (φ + v) = heldSum d φ := by
  have shapes : d.shapes (φ + v) = d.shapes φ := by
    unfold Inspected.shapes
    cases hk : d.shape with
    | none => rfl
    | some k => simp only [Option.elim_some, Pi.add_apply, hs k hk, add_zero]
  have same : ∀ g ∈ heldGroups d, whole d (φ + v) g = whole d φ g := by
    intro g hg
    obtain ⟨c, hc⟩ := h g hg
    have e (w : ℝ) : d.lik (φ + v) g (exp w) = d.lik φ g (exp (w + c)) := by
      unfold Inspected.lik
      refine Finset.prod_congr rfl fun i hi => ?_
      have hi : d.group i = g := (Finset.mem_filter.mp hi).2
      have l (y : κ → ℝ) (o : ℝ) (hy : y ⬝ᵥ v = c) : exp w * exp (level (φ + v) y o) = exp (w + c) * exp (level φ y o) := by
        rw [← exp_add, ← exp_add]; congr 1; unfold level; rw [dotProduct_add, hy]; ring
      have at' := hc i hi
      cases hx : d.unit i with
      | failed y o => rw [hx] at at'; simp only [Unit.lik, l y o (at' y o (.inl rfl))]
      | running y o => rw [hx] at at'; simp only [Unit.lik, l y o (at' y o (.inr (.inl rfl)))]
      | between y o y' o' =>
        rw [hx] at at'
        simp only [Unit.lik, l y o (at' y o (.inr (.inr (.inl ⟨y', o', .inl rfl⟩)))),
          l y' o' (at' y' o' (.inr (.inr (.inl ⟨y, o, .inr rfl⟩))))]
      | foundFailed y o => rw [hx] at at'; simp only [Unit.lik, l y o (at' y o (.inr (.inr (.inr rfl))))]
    unfold whole
    simp only [e]
    exact integral_add_right_eq_self (fun w => d.lik φ g (exp w)) c
  unfold heldSum
  rw [shapes, Finset.sum_congr rfl fun g hg => congrArg log (same g hg)]

/-! ## The largest densities -/

/-- The log of the largest density of the log of a gamma frailty, at `θ = 1 / ν`. -/
noncomputable def gammaTop (ν : ℝ) : ℝ := ν * log ν - log (Gamma ν) - ν

lemma gamma_densityAt {ν : ℝ} (hν : 0 < ν) : DensityAt (gammaLaw (1 / ν)) (exp (gammaTop ν)) := by
  refine densityAt_of_mixes gamma_mixes hν fun w => ?_
  rw [exp_zero, one_mul, ← exp_add]
  refine exp_le_exp.mpr ?_
  have := mul_le_mul_of_nonneg_left (show 1 ≤ exp w - w by linarith [add_one_le_exp w]) hν.le
  unfold gammaTop; linarith

/-- It rises with `ν`. -/
lemma gammaTop_rises {ν ν₀ : ℝ} (hν : 0 < ν) (h : ν ≤ ν₀) : gammaTop ν ≤ gammaTop ν₀ := by
  have one : Likely fun _ => 1 := ⟨measurable_const, fun _ _ => one_pos, 1, fun _ _ => le_rfl⟩
  have val {ν : ℝ} (hν : 0 < ν) : Integrable (fun w => exp (-(ν * (exp w - w - 1)))) ∧
      0 < ∫ w, exp (-(ν * (exp w - w - 1))) ∧ gammaTop ν = -log (∫ w, exp (-(ν * (exp w - w - 1)))) := by
    have F := gammaLaw_isFrailty (θ := 1 / ν) (by positivity)
    have := F.prob
    have i := gamma_mixes.integrable ν hν (fun _ => 1) (integrable_const _)
    have m := gamma_mixes.log_mean one hν
    have p := gamma_mixes.inner_pos one hν
    simp only [integral_const, probReal_univ, smul_eq_mul, mul_one, log_one] at m
    have e : (fun w => exp (-(ν * (exp w - w - 1)))) = fun w => exp ν * (1 * exp 0 * exp (-(ν * (exp w - w)))) := by
      ext w; rw [exp_zero, one_mul, one_mul, ← exp_add]; congr 1; ring
    have e2 : ∫ w, exp (-(ν * (exp w - w - 1))) = exp ν * FrailtyCeiling.inner (fun _ => 0) (fun w => exp w - w) (fun _ => 1) ν := by
      rw [e, integral_const_mul]; rfl
    refine ⟨by rw [e]; exact i.const_mul _, by rw [e2]; exact mul_pos (exp_pos _) p, ?_⟩
    rw [e2, log_mul (exp_pos _).ne' p.ne', log_exp]
    unfold gammaTop; linarith
  obtain ⟨i1, p1, e1⟩ := val hν
  obtain ⟨i2, p2, e2⟩ := val (hν.trans_le h)
  rw [e1, e2, neg_le_neg_iff]
  refine log_le_log p2 (integral_mono i2 i1 fun w => exp_le_exp.mpr (neg_le_neg ?_))
  exact mul_le_mul_of_nonneg_right h (by linarith [add_one_le_exp w])

lemma lognormal_densityAt {ν : ℝ} (hν : 0 < ν) :
    DensityAt (lognormalLaw (1 / ν)) (exp (1 / 2 * log (ν / (2 * π)))) := by
  refine densityAt_of_mixes lognormal_mixes hν fun w => ?_
  have h2 : (0 : ℝ) < 2 * π := by positivity
  rw [exp_zero, one_mul, ← mul_sub, ← log_div hν.ne' h2.ne']
  exact mul_le_of_le_one_right (exp_pos _).le (exp_le_one_iff.mpr (by
    have : 0 ≤ ν * (w ^ 2 / 2) := by positivity
    linarith))

/-- **A variance without end, by a number**, the gamma: with `P` at least `heldSum` everywhere, at every variance from
`1 / ν₀` on the log-likelihood is at most `P` and, for each held group, the log of the largest density at `ν₀`. -/
theorem gamma_end_number (hd : d.Legal) {P : ℝ} (hP : ∀ φ ∈ d.range, heldSum d φ ≤ P) {ν ν₀ : ℝ} (hν : 0 < ν)
    (h : ν ≤ ν₀) {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    d.logLik φ (gammaLaw (1 / ν)) ≤ (heldGroups d).card * gammaTop ν₀ + P := by
  have k := logLik_le_heldSum hd hφ (gammaLaw_isFrailty (θ := 1 / ν) (by positivity)) (exp_pos _) (gamma_densityAt hν)
  rw [log_exp] at k
  have := mul_le_mul_of_nonneg_left (gammaTop_rises hν h) (Nat.cast_nonneg (α := ℝ) (heldGroups d).card)
  linarith [hP φ hφ]

/-- The same for the lognormal. -/
theorem lognormal_end_number (hd : d.Legal) {P : ℝ} (hP : ∀ φ ∈ d.range, heldSum d φ ≤ P) {ν ν₀ : ℝ} (hν : 0 < ν)
    (h : ν ≤ ν₀) {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    d.logLik φ (lognormalLaw (1 / ν)) ≤ (heldGroups d).card * (1 / 2 * log (ν₀ / (2 * π))) + P := by
  have k := logLik_le_heldSum hd hφ (lognormalLaw_isFrailty (1 / ν)) (exp_pos _) (lognormal_densityAt hν)
  rw [log_exp] at k
  have r : 1 / 2 * log (ν / (2 * π)) ≤ 1 / 2 * log (ν₀ / (2 * π)) := by gcongr
  have := mul_le_mul_of_nonneg_left r (Nat.cast_nonneg (α := ℝ) (heldGroups d).card)
  linarith [hP φ hφ]

/-! ## Why the regions cover everything -/

/-- A number between the first and the last of finitely many lies between two that are next to each other. -/
lemma between_two {x : ℕ → ℝ} {n : ℕ} {ν : ℝ} (hn : ν ≤ x n) (hne : x 0 < ν) :
    ∃ k < n, ν ∈ Icc (x k) (x (k + 1)) := by
  induction n with
  | zero => exact absurd hn (not_le.mpr hne)
  | succ n ih =>
    rcases le_or_gt ν (x n) with h | h
    · obtain ⟨k, hk, hm⟩ := ih h
      exact ⟨k, by omega, hm⟩
    · exact ⟨n, by omega, h.le, hn⟩

/-- **Why the regions cover everything**, for any log-likelihood `ℓ φ θ` that is `C(ν)` plus braces convex in `ν` at each
`φ` (Theorems 9, 9a and 11). Let nothing be above `T` at the variances up to `θ₁`, and nothing at those from `1 / x 0` on.
Cut the rest at `x 0`, …, `x n ≥ 1 / θ₁`, with ceilings `P k` on the braces at each, and let each piece have a place `ν₀`
whose tangent of `C` leaves the numbers of the Corollary at both its ends at most `T`. Then nothing is above `T` at any
variance. -/
theorem regions_cover {Φ : Type*} {ℓ : Φ → ℝ → ℝ} {C : ℝ → ℝ} {p : Φ → ℝ → ℝ}
    (split : ∀ φ ν, 0 < ν → ℓ φ (1 / ν) = C ν + p φ ν) (hC : ConcaveOn ℝ (Ioi 0) C)
    (hp : ∀ φ, ConvexOn ℝ (Ioi 0) (p φ)) {θ₁ T : ℝ} (hθ₁ : 0 < θ₁) (near : ∀ φ, ∀ θ ∈ Icc 0 θ₁, ℓ φ θ ≤ T)
    {x P : ℕ → ℝ} {n : ℕ} (hx : ∀ k ≤ n, 0 < x k) (last : 1 / θ₁ ≤ x n)
    (far : ∀ φ ν, 0 < ν → ν ≤ x 0 → ℓ φ (1 / ν) ≤ T) (hP : ∀ k ≤ n, ∀ φ, p φ (x k) ≤ P k)
    (cells : ∀ k < n, ∃ ν₀ c, 0 < ν₀ ∧ HasDerivAt C c ν₀ ∧ P k + C ν₀ + c * (x k - ν₀) ≤ T ∧
      P (k + 1) + C ν₀ + c * (x (k + 1) - ν₀) ≤ T) (φ : Φ) {θ : ℝ} (hθ : 0 ≤ θ) : ℓ φ θ ≤ T := by
  rcases le_or_gt θ θ₁ with h | h
  · exact near φ θ ⟨hθ, h⟩
  have θ0 : 0 < θ := hθ₁.trans h
  obtain ⟨ν, hν⟩ : ∃ ν, ν = 1 / θ := ⟨_, rfl⟩
  have ν0 : 0 < ν := by rw [hν]; positivity
  have e : θ = 1 / ν := by rw [hν, one_div_one_div]
  rw [e]
  rcases le_or_gt ν (x 0) with h0 | h0
  · exact far φ ν ν0 h0
  have hn : ν ≤ x n := by rw [hν]; exact (one_div_le_one_div_of_le hθ₁ h.le).trans last
  obtain ⟨k, hk, hm⟩ := between_two hn h0
  obtain ⟨ν₀, c, h1, h2, h3, h4⟩ := cells k hk
  have sub : Icc (x k) (x (k + 1)) ⊆ Ioi 0 := fun y hy => (hx k hk.le).trans_le hy.1
  rw [split φ ν ν0]
  exact (FrailtyCeiling.frailty_corollary hC ((hp φ).subset sub (convex_Icc _ _)) h1 sub h2 (hP k hk.le φ) (hP (k + 1) hk φ) hm).trans
    (max_le h3 h4)

/-- **What "verified" says**, with units inspected, for a law of the three: with ceilings next to a variance of 0
(`inspected_near_none`), at the end (`gamma_end_number`, `lognormal_end_number`) and over finitely many pieces between,
all at most `T`, the log-likelihood is at most `T` at all parameters and variances. So a fit is within `T` less its
own log-likelihood of the highest value there is. -/
theorem inspected_cover (hd : d.Legal) {law : ℝ → Measure ℝ} {A : ℝ → ℝ} {r q : ℝ → ℝ} (hM : Mixes law A r q)
    (hA : ConcaveOn ℝ (Ioi 0) A) {θ₁ T : ℝ} (hθ₁ : 0 < θ₁)
    (near : ∀ φ ∈ d.range, ∀ θ ∈ Icc 0 θ₁, d.logLik φ (law θ) ≤ T) {x P : ℕ → ℝ} {n : ℕ} (hx : ∀ k ≤ n, 0 < x k)
    (last : 1 / θ₁ ≤ x n) (far : ∀ φ ∈ d.range, ∀ ν, 0 < ν → ν ≤ x 0 → d.logLik φ (law (1 / ν)) ≤ T)
    (hP : ∀ k ≤ n, ∀ φ ∈ d.range, d.logLik φ (law (1 / x k)) - Fintype.card γ * A (x k) ≤ P k)
    (cells : ∀ k < n, ∃ ν₀ a, 0 < ν₀ ∧ HasDerivAt A a ν₀ ∧
      P k + Fintype.card γ * A ν₀ + Fintype.card γ * a * (x k - ν₀) ≤ T ∧
      P (k + 1) + Fintype.card γ * A ν₀ + Fintype.card γ * a * (x (k + 1) - ν₀) ≤ T) :
    ∀ φ ∈ d.range, ∀ θ, 0 ≤ θ → d.logLik φ (law θ) ≤ T := by
  intro φ hφ θ hθ
  have hL : ∀ (φ : d.range) g, Likely (d.lik φ g) := fun φ g => d.likely hd φ.2 g
  have split (φ : d.range) (ν : ℝ) (hν : 0 < ν) : d.logLik φ (law (1 / ν)) = Fintype.card γ * A ν +
      braces r q (fun φ : d.range => d.shapes φ) (fun φ g => d.lik φ g) φ ν :=
    anyLik_split (h := fun φ : d.range => d.shapes φ) (L := fun φ g => d.lik φ g) hM hL φ hν
  refine regions_cover (Φ := d.range) (ℓ := fun φ θ => d.logLik φ (law θ)) (C := fun ν => Fintype.card γ * A ν) split ?_
    (fun φ => braces_convex hM hL φ) hθ₁ (fun φ => near φ φ.2) hx last (fun φ => far φ φ.2) (P := P) (fun k hk φ => ?_)
    (fun k hk => ?_) ⟨φ, hφ⟩ hθ
  · simpa [smul_eq_mul] using hA.smul (Nat.cast_nonneg (Fintype.card γ) : (0 : ℝ) ≤ _)
  · have := hP k hk φ φ.2
    rw [split φ _ (hx k hk)] at this
    linarith
  · obtain ⟨ν₀, a, h1, h2, h3, h4⟩ := cells k hk
    exact ⟨ν₀, _, h1, h2.const_mul _, h3, h4⟩

#print axioms logLik_le_heldSum
#print axioms heldSum_concave
#print axioms heldSum_moves
#print axioms gamma_end_number
#print axioms lognormal_end_number
#print axioms regions_cover
#print axioms inspected_cover

end Surpyval.FrailtyInspectedCover
