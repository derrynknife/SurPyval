import SurpyvalProofs.RegressionsModels

/-!
# Regressions with the spread known

Theorem 6 of `docs/proofs/regressions.rst` for the models themselves: `ExponentialPH` and `ExponentialAFT` (`b = 1`), `PH(Rayleigh)` and `AFT(Rayleigh)` (`b = 2`), `PH(Geometric)` (`b = 1`, in ranges), and each model of `RegressionsModels.lean` with its shape or its spread held.

The parameters are a list `κ`: the baseline's one, and then the coefficients.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsHeld

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsBest Surpyval.RegressionsClimb Surpyval.RegressionsClimbs Surpyval.RegressionsModels

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- `M` is the log-likelihood of a model with one parameter of the baseline, in the open set `V`, and its coefficients: `lik` at the known `b`, less a constant, with `a = s` of the parameter and `γ` a known multiple of the coefficients. `s` is one-to-one onto the line and smooth both ways. -/
structure Held (L : Law) (D : ι → SeenRow p) (b : ℝ) (M : (Fin (p + 1) → ℝ) → ℝ) where
  pos : 0 < b
  V : Set ℝ
  isOpen : IsOpen V
  s : ℝ → ℝ
  r : ℝ → ℝ
  m : ℝ
  ne : m ≠ 0
  into : ∀ u ∈ V, r (s u) = u
  back : ∀ a, r a ∈ V ∧ s (r a) = a
  smooth : ContDiffOn ℝ 1 s V
  smooth' : ContDiff ℝ 1 r
  const : ℝ
  eq : ∀ κ : Fin (p + 1) → ℝ, κ 0 ∈ V → M κ = lik L D (parts b (s (κ 0)) (m • vecTail κ)) - const

namespace Held

variable {L : Law} {D : ι → SeenRow p} {b : ℝ} {M : (Fin (p + 1) → ℝ) → ℝ} (T : Held L D b M)
include T

/-- `κ` is a best answer of the model. -/
def IsBest (κ : Fin (p + 1) → ℝ) : Prop := κ 0 ∈ T.V ∧ ∀ κ' : Fin (p + 1) → ℝ, κ' 0 ∈ T.V → M κ' ≤ M κ

/-- To `(a, γ)`, and back. -/
noncomputable def ψ (κ : Fin (p + 1) → ℝ) : Fin (p + 1) → ℝ := vecCons (T.s (κ 0)) (T.m • vecTail κ)
noncomputable def χ (θ : Fin (p + 1) → ℝ) : Fin (p + 1) → ℝ := vecCons (T.r (θ 0)) (T.m⁻¹ • vecTail θ)

lemma ψχ (θ : Fin (p + 1) → ℝ) : T.χ θ 0 ∈ T.V ∧ T.ψ (T.χ θ) = θ := by
  refine ⟨(T.back _).1, funext fun i => Fin.cases ?_ (fun j => ?_) i⟩
  · exact (T.back _).2
  · show T.m * (T.m⁻¹ * θ j.succ) = _
    rw [mul_inv_cancel_left₀ T.ne]

lemma χψ {κ : Fin (p + 1) → ℝ} (h : κ 0 ∈ T.V) : T.χ (T.ψ κ) = κ := by
  refine funext fun i => Fin.cases ?_ (fun j => ?_) i
  · exact T.into _ h
  · show T.m⁻¹ * (T.m * κ j.succ) = _
    rw [inv_mul_cancel_left₀ T.ne]

lemma eq' {κ : Fin (p + 1) → ℝ} (h : κ 0 ∈ T.V) : M κ = lik L D (held b (T.ψ κ)) - T.const := T.eq κ h

lemma best_iff {κ : Fin (p + 1) → ℝ} (h : κ 0 ∈ T.V) : T.IsBest κ ↔ IsBestAt L D b (held b (T.ψ κ)) := by
  constructor
  · rintro ⟨-, hb⟩
    refine ⟨rfl, fun θ hθ => ?_⟩
    have := hb _ (T.ψχ (vecTail θ)).1
    rw [T.eq' (T.ψχ (vecTail θ)).1, T.eq' h, (T.ψχ (vecTail θ)).2] at this
    have e : held b (vecTail θ) = θ := by funext i; refine Fin.cases hθ.symm (fun i => rfl) i
    rw [e] at this; linarith
  · rintro ⟨-, hb⟩
    refine ⟨h, fun κ' h' => ?_⟩
    rw [T.eq' h', T.eq' h]; linarith [hb (held b (T.ψ κ')) rfl]

/-- **Theorem 6** of regressions.rst for the model: with (R) there is a best answer exactly if there is no way out with `s = 0`, and it is the only one. -/
theorem held_model_best_iff (hD : ∀ i, (D i).Legal) [Nonempty ι] (hR : Ranked D) :
    ((∃ κ, T.IsBest κ) ↔ ¬ ∃ h, WayOut D h ∧ h 0 = 0) ∧ ∀ κ κ', T.IsBest κ → T.IsBest κ' → κ = κ' := by
  obtain ⟨h1, h2⟩ := held_best_iff (L := L) hD hR T.pos
  refine ⟨?_, fun κ κ' h h' => ?_⟩
  · rw [← h1]
    constructor
    · rintro ⟨κ, h⟩; exact ⟨_, (T.best_iff h.1).1 h⟩
    · rintro ⟨θ, h⟩
      have e : held b (vecTail θ) = θ := by funext i; refine Fin.cases h.1.symm (fun i => rfl) i
      exact ⟨T.χ (vecTail θ), (T.best_iff (T.ψχ _).1).2 (by rwa [(T.ψχ _).2, e])⟩
  · have e := h2 _ _ ((T.best_iff h.1).1 h) ((T.best_iff h'.1).1 h')
    have e' : T.ψ κ = T.ψ κ' := by have := congrArg vecTail e; simpa [held] using this
    rw [← T.χψ h.1, e', T.χψ h'.1]

/-- **Theorem 6** for the model: a climb in its own parameters gets to the best answer from any start. -/
theorem held_model_climb (hD : ∀ i, (D i).Legal) [Nonempty ι] (hR : Ranked D) {κs : Fin (p + 1) → ℝ} (hs : T.IsBest κs) {G : (Fin (p + 1) → ℝ) → Fin (p + 1) → ℝ} (hG : ∀ κ : Fin (p + 1) → ℝ, κ 0 ∈ T.V → HasFDerivAt M (dotMap (G κ)) κ)
    {lo hi : ℝ} (hlo : 0 < lo) {x : ℕ → Fin (p + 1) → ℝ} (h0 : x 0 0 ∈ T.V) (hc : IsClimb M G {κ | κ 0 ∈ T.V} lo hi x) : Tendsto x atTop (𝓝 κs) := by
  have hno := (T.held_model_best_iff hD hR).1.1 ⟨κs, hs⟩
  have hV : IsOpen {κ : Fin (p + 1) → ℝ | κ 0 ∈ T.V} := T.isOpen.preimage (continuous_apply 0)
  have hb := (T.best_iff hs.1).1 hs
  have hG' : ∀ κ ∈ {κ : Fin (p + 1) → ℝ | κ 0 ∈ T.V}, HasFDerivAt (fun κ => lik L D (held b (T.ψ κ))) (dotMap (G κ)) κ := fun κ hκ => by
    refine ((hG κ hκ).add_const T.const).congr_of_eventuallyEq ?_
    filter_upwards [hV.mem_nhds hκ] with κ' h'
    rw [T.eq' h']; ring
  have inV : ∀ k, x k ∈ {κ : Fin (p + 1) → ℝ | κ 0 ∈ T.V} := fun k => by
    cases k with
    | zero => exact h0
    | succ k => obtain ⟨P, -, i, h1, -, h2⟩ := hc k; rw [h2]; exact h1.1
  have tk : ∀ P y s, y ∈ {κ : Fin (p + 1) → ℝ | κ 0 ∈ T.V} → (Taken M G {κ | κ 0 ∈ T.V} P y s ↔ Taken (fun κ => lik L D (held b (T.ψ κ))) G {κ | κ 0 ∈ T.V} P y s) := fun P y s hy => by
    unfold Taken
    refine and_congr_right fun h => ?_
    rw [T.eq' h, T.eq' hy]; constructor <;> intro h <;> linarith
  have hc' : IsClimb (fun κ => lik L D (held b (T.ψ κ))) G {κ | κ 0 ∈ T.V} lo hi x := fun k => by
    obtain ⟨P, hP, i, h1, h2, h3⟩ := hc k
    exact ⟨P, hP, i, (tk _ _ _ (inV k)).1 h1, fun j hj h => h2 j hj ((tk _ _ _ (inV k)).2 h), h3⟩
  have c1 : ContDiffOn ℝ 1 T.ψ {κ | κ 0 ∈ T.V} := contDiffOn_pi.2 fun i => Fin.cases (T.smooth.comp (by fun_prop : ContDiff ℝ 1 fun κ : Fin (p + 1) → ℝ => κ 0).contDiffOn fun _ h => h)
    (fun j => (by fun_prop : ContDiff ℝ 1 fun κ : Fin (p + 1) → ℝ => T.m * κ j.succ).contDiffOn) i
  have c2 : ContDiffOn ℝ 1 T.χ univ := contDiffOn_pi.2 fun i => Fin.cases (T.smooth'.comp (by fun_prop : ContDiff ℝ 1 fun κ : Fin (p + 1) → ℝ => κ 0)).contDiffOn
    (fun j => (by fun_prop : ContDiff ℝ 1 fun κ : Fin (p + 1) → ℝ => T.m⁻¹ * κ j.succ).contDiffOn) i
  have := (climb_other_parameters (f := fun κ => lik L D (held b κ)) (g := heldGrad L D b) isOpen_univ (fun κ _ => hasFDeriv_held hD T.pos κ) (continuousOn_heldGrad hD T.pos) hV (fun κ h => ⟨mem_univ _, T.χψ h⟩) (fun θ _ => T.ψχ θ) c1 c2 hG' hlo h0
    (held_level_compact hD T.pos hno _) (mem_univ (T.ψ κs)) (fun κ _ _ h => held_flat_best hD hR T.pos hb h) hc').1
  rwa [T.χψ hs.1] at this

end Held

/-! ## The models -/

/-- What one parameter of a baseline can be: a scale or a rate above 0, a middle, or a chance between 0 and 1, and how it gives `a`. -/
noncomputable def ofScale {L : Law} {D : ι → SeenRow p} {b : ℝ} {M : (Fin (p + 1) → ℝ) → ℝ} (hb : 0 < b) (t e : ℝ) (ht : t ≠ 0) (m : ℝ) (hm : m ≠ 0) (c : ℝ) (h : ∀ κ : Fin (p + 1) → ℝ, 0 < κ 0 → M κ = lik L D (parts b (t * log (κ 0) + e) (m • vecTail κ)) - c) : Held L D b M where
  pos := hb
  V := Ioi 0
  isOpen := isOpen_Ioi
  s u := t * log u + e
  r a := exp ((a - e) / t)
  m := m
  ne := hm
  into u hu := by rw [add_sub_cancel_right, mul_div_cancel_left₀ _ ht, exp_log hu]
  back a := ⟨exp_pos _, by rw [log_exp]; field_simp; ring⟩
  smooth := ((contDiffOn_const).mul (contDiffOn_id.log fun u (hu : 0 < u) => hu.ne')).add contDiffOn_const
  smooth' := by fun_prop
  const := c
  eq := h

noncomputable def ofMiddle {L : Law} {D : ι → SeenRow p} {b : ℝ} {M : (Fin (p + 1) → ℝ) → ℝ} (hb : 0 < b) (m : ℝ) (hm : m ≠ 0) (c : ℝ) (h : ∀ κ : Fin (p + 1) → ℝ, M κ = lik L D (parts b (-(κ 0 * b)) (m • vecTail κ)) - c) : Held L D b M where
  pos := hb
  V := univ
  isOpen := isOpen_univ
  s u := -(u * b)
  r a := -(a / b)
  m := m
  ne := hm
  into u _ := by have := hb.ne'; field_simp
  back a := ⟨mem_univ _, by have := hb.ne'; field_simp⟩
  smooth := by fun_prop
  smooth' := by fun_prop
  const := c
  eq κ _ := h κ

noncomputable def ofChance {L : Law} {D : ι → SeenRow p} {b : ℝ} {M : (Fin (p + 1) → ℝ) → ℝ} (hb : 0 < b) (c : ℝ) (h : ∀ κ : Fin (p + 1) → ℝ, 0 < κ 0 → κ 0 < 1 → M κ = lik L D (parts b (log (-log (κ 0))) (vecTail κ)) - c) : Held L D b M where
  pos := hb
  V := Ioo 0 1
  isOpen := isOpen_Ioo
  s u := log (-log u)
  r a := exp (-exp a)
  m := 1
  ne := one_ne_zero
  into u hu := by rw [exp_log (neg_pos.2 (log_neg hu.1 hu.2)), neg_neg, exp_log hu.1]
  back a := ⟨⟨exp_pos _, exp_lt_one_iff.2 (neg_lt_zero.2 (exp_pos _))⟩, by rw [log_exp, neg_neg, log_exp]⟩
  smooth := ((contDiffOn_id.log fun u (hu : u ∈ Ioo (0 : ℝ) 1) => hu.1.ne').neg).log fun u (hu : u ∈ Ioo (0 : ℝ) 1) => (neg_pos.2 (log_neg hu.1 hu.2)).ne'
  smooth' := by fun_prop
  const := c
  eq κ hκ := by rw [one_smul]; exact h κ hκ.1 hκ.2

section AgesAboveZero

variable (D : ι → SeenRow p) (hp : ∀ i, (D i).AgesPos)

/-- The Exponential with the rate `lam`. -/
noncomputable def expSurv (lam x : ℝ) : ℝ := exp (-lam * x)
noncomputable def expDens (lam x : ℝ) : ℝ := lam * exp (-lam * x)
/-- The Rayleigh with `sigma`. -/
noncomputable def raySurv (sigma x : ℝ) : ℝ := exp (-(1 / 2) * (x / sigma) ^ 2)
noncomputable def rayDens (sigma x : ℝ) : ℝ := x / sigma ^ 2 * exp (-(1 / 2) * (x / sigma) ^ 2)

include hp

/-- **`ExponentialPH`**, `b = 1`. -/
noncomputable def exponentialPH : Held minLaw (onLog D) 1 fun κ => modelLik D (phS (expSurv (κ 0)) (vecTail κ)) (phf (expSurv (κ 0)) (expDens (κ 0)) (vecTail κ)) :=
  ofScale one_pos 1 0 one_ne_zero 1 one_ne_zero (logAges D) fun κ hk => by
    have key : ∀ z x, 0 < x → exp (vecTail κ ⬝ᵥ z) * (κ 0 * x) = exp (1 * log x + (1 * log (κ 0) + 0) + ((1 : ℝ) • vecTail κ) ⬝ᵥ z) := fun z x hx => by
      rw [one_smul, one_mul, one_mul, add_zero, exp_add, exp_add, exp_log hx, exp_log hk]; ring
    refine lik_on_log minLaw hp one_pos (fun z x hx => ?_) fun z x hx => ?_
    · simp only [phS, expSurv, minLaw, odds_parts, log_exp]; rw [← key z x hx]; congr 3; ring
    · have s : expDens (κ 0) x / expSurv (κ 0) x = κ 0 := by unfold expDens expSurv; field_simp
      simp only [phf, phS, s, Law.f, minLaw, odds_parts]
      show _ = 1 * _ / x
      rw [expSurv, log_exp, sub_eq_add_neg, exp_add _ (-exp _), ← key z x hx, show -(exp (vecTail κ ⬝ᵥ z) * -(-κ 0 * x)) = -(exp (vecTail κ ⬝ᵥ z) * (κ 0 * x)) by ring]; field_simp

/-- **`ExponentialAFT`**, `b = 1`: the same likelihood. -/
noncomputable def exponentialAFT : Held minLaw (onLog D) 1 fun κ => modelLik D (aftS (expSurv (κ 0)) (vecTail κ)) (aftf (expDens (κ 0)) (vecTail κ)) :=
  ofScale one_pos 1 0 one_ne_zero 1 one_ne_zero (logAges D) fun κ hk => by
    have key : ∀ z x, 0 < x → exp (vecTail κ ⬝ᵥ z) * (κ 0 * x) = exp (1 * log x + (1 * log (κ 0) + 0) + ((1 : ℝ) • vecTail κ) ⬝ᵥ z) := fun z x hx => by
      rw [one_smul, one_mul, one_mul, add_zero, exp_add, exp_add, exp_log hx, exp_log hk]; ring
    refine lik_on_log minLaw hp one_pos (fun z x hx => ?_) fun z x hx => ?_
    · simp only [aftS, expSurv, minLaw, odds_parts]; rw [← key z x hx]; congr 2; ring
    · simp only [aftf, expDens, Law.f, minLaw, odds_parts]
      show _ = 1 * _ / x
      rw [sub_eq_add_neg, exp_add _ (-exp _), ← key z x hx, show -κ 0 * (exp (vecTail κ ⬝ᵥ z) * x) = -(exp (vecTail κ ⬝ᵥ z) * (κ 0 * x)) by ring]; field_simp

omit [Fintype ι] hp in
lemma ray_log {s x : ℝ} (hs : 0 < s) (hx : 0 < x) (c : ℝ) : exp c * (1 / 2 * (x / s) ^ 2) = exp (2 * log x + (-2 * log s + log (1 / 2)) + c) := by
  rw [exp_add, exp_add, exp_add, exp_log (by norm_num : (0 : ℝ) < 1 / 2), show 2 * log x = log (x ^ 2) by rw [log_pow]; norm_num, show -2 * log s = -log (s ^ 2) by rw [log_pow]; push_cast; ring, exp_neg, exp_log (by positivity), exp_log (by positivity)]
  field_simp

/-- **`PH(Rayleigh)`**, `b = 2`. -/
noncomputable def rayleighPH : Held minLaw (onLog D) 2 fun κ => modelLik D (phS (raySurv (κ 0)) (vecTail κ)) (phf (raySurv (κ 0)) (rayDens (κ 0)) (vecTail κ)) :=
  ofScale two_pos (-2) (log (1 / 2)) (by norm_num) 1 one_ne_zero (logAges D) fun κ hk => by
    have key : ∀ z x, 0 < x → exp (vecTail κ ⬝ᵥ z) * (1 / 2 * (x / κ 0) ^ 2) = exp (2 * log x + (-2 * log (κ 0) + log (1 / 2)) + ((1 : ℝ) • vecTail κ) ⬝ᵥ z) := fun z x hx => by
      rw [one_smul]; exact ray_log hk hx _
    refine lik_on_log minLaw hp two_pos (fun z x hx => ?_) fun z x hx => ?_
    · simp only [phS, raySurv, minLaw, odds_parts, log_exp]; rw [← key z x hx]; congr 3; ring
    · have s : rayDens (κ 0) x / raySurv (κ 0) x = x / κ 0 ^ 2 := by unfold rayDens raySurv; field_simp
      simp only [phf, phS, s, Law.f, minLaw, odds_parts]
      show _ = 2 * _ / x
      rw [raySurv, log_exp, sub_eq_add_neg, exp_add _ (-exp _), ← key z x hx, show -(exp (vecTail κ ⬝ᵥ z) * -(-(1 / 2) * (x / κ 0) ^ 2)) = -(exp (vecTail κ ⬝ᵥ z) * (1 / 2 * (x / κ 0) ^ 2)) by ring]
      field_simp

/-- **`AFT(Rayleigh)`**, `b = 2`: `γ = 2 β`. -/
noncomputable def rayleighAFT : Held minLaw (onLog D) 2 fun κ => modelLik D (aftS (raySurv (κ 0)) (vecTail κ)) (aftf (rayDens (κ 0)) (vecTail κ)) :=
  ofScale two_pos (-2) (log (1 / 2)) (by norm_num) 2 two_ne_zero (logAges D) fun κ hk => by
    have key : ∀ z x, 0 < x → 1 / 2 * (exp (vecTail κ ⬝ᵥ z) * x / κ 0) ^ 2 = exp (2 * log x + (-2 * log (κ 0) + log (1 / 2)) + ((2 : ℝ) • vecTail κ) ⬝ᵥ z) := fun z x hx => by
      rw [← ray_log hk hx, smul_dotProduct, smul_eq_mul, two_mul, exp_add]; ring
    refine lik_on_log minLaw hp two_pos (fun z x hx => ?_) fun z x hx => ?_
    · simp only [aftS, raySurv, minLaw, odds_parts]; rw [← key z x hx]; congr 2; ring
    · simp only [aftf, rayDens, Law.f, minLaw, odds_parts]
      show _ = 2 * _ / x
      rw [sub_eq_add_neg, exp_add _ (-exp _), ← key z x hx, show -(1 / 2) * (exp (vecTail κ ⬝ᵥ z) * x / κ 0) ^ 2 = -(1 / 2 * (exp (vecTail κ ⬝ᵥ z) * x / κ 0) ^ 2) by ring]
      field_simp

omit hp

/-- The list of parameters with the shape or the spread `u` put in the second place. -/
def putSecond (u : ℝ) (κ : Fin (p + 1) → ℝ) : Fin (p + 2) → ℝ := vecCons (κ 0) (vecCons u (vecTail κ))

/-- **Any model of `RegressionsModels.lean` on the log of the age with a shape `beta`, with the shape held**: `WeibullPH`, `WeibullAFT`, `AFT(LogLogistic)` and `PO(LogLogistic)`. -/
noncomputable def shapeHeld {L : Law} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (F : Factor) (c : ℝ) (h : ∀ η : Fin (p + 2) → ℝ, 0 < η 0 → 0 < η 1 → M η = lik L D (parts (η 1) (-(η 1 * log (η 0))) (F.μ (η 1) • coefs η)) - c) {beta : ℝ} (hb : 0 < beta) :
    Held L D beta fun κ => M (putSecond beta κ) :=
  ofScale hb (-beta) 0 (neg_ne_zero.2 hb.ne') (F.μ beta) (F.ne _ hb) c fun κ hk => by
    rw [h _ hk hb, add_zero, neg_mul]; rfl

noncomputable def weibullPH_held {beta : ℝ} (hb : 0 < beta) := shapeHeld (M := fun η => modelLik D (phS (surv (η 0) (η 1)) (coefs η)) (phf (surv (η 0) (η 1)) (dens (η 0) (η 1)) (coefs η))) asIs _ (fun η h0 h1 => (weibullPH D hp).eq η ⟨h0, h1⟩) hb
noncomputable def weibullAFT_held {beta : ℝ} (hb : 0 < beta) := shapeHeld (M := fun η => modelLik D (aftS (surv (η 0) (η 1)) (coefs η)) (aftf (dens (η 0) (η 1)) (coefs η))) byShape _ (fun η h0 h1 => (weibullAFT D hp).eq η ⟨h0, h1⟩) hb
noncomputable def loglogisticAFT_held {beta : ℝ} (hb : 0 < beta) := shapeHeld (M := fun η => modelLik D (aftS (llSurv (η 0) (η 1)) (coefs η)) (aftf (llDens (η 0) (η 1)) (coefs η))) byShape _ (fun η h0 h1 => (loglogisticAFT D hp).eq η ⟨h0, h1⟩) hb
noncomputable def loglogisticPO_held {beta : ℝ} (hb : 0 < beta) := shapeHeld (M := fun η => modelLik D (poS (llSurv (η 0) (η 1)) (coefs η)) (pof (llSurv (η 0) (η 1)) (llDens (η 0) (η 1)) (coefs η))) turned _ (fun η h0 h1 => (loglogisticPO D hp).eq η ⟨h0, h1⟩) hb

/-- **Any with a middle `mu` and a spread `sigma`, with the spread held**: `LogNormalAFT`, `GumbelPH` and `LogisticPO`. -/
noncomputable def spreadHeld {L : Law} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (F : Factor) (c : ℝ) (h : ∀ η : Fin (p + 2) → ℝ, 0 < η 1 → M η = lik L D (parts (η 1)⁻¹ (-(η 0 * (η 1)⁻¹)) (F.μ (η 1)⁻¹ • coefs η)) - c) {sigma : ℝ} (hs : 0 < sigma) :
    Held L D sigma⁻¹ fun κ => M (putSecond sigma κ) :=
  ofMiddle (inv_pos.2 hs) (F.μ sigma⁻¹) (F.ne _ (inv_pos.2 hs)) c fun _ => h _ hs

noncomputable def lognormalAFT_held {sigma : ℝ} (hs : 0 < sigma) := spreadHeld (M := fun η => modelLik D (aftS (lnSurv (η 0) (η 1)) (coefs η)) (aftf (lnDens (η 0) (η 1)) (coefs η))) byShape _ (fun η h => (lognormalAFT D hp).eq η h) hs
noncomputable def gumbelPH_held {sigma : ℝ} (hs : 0 < sigma) := spreadHeld (M := fun η => modelLik D (phS (guSurv (η 0) (η 1)) (coefs η)) (phf (guSurv (η 0) (η 1)) (guDens (η 0) (η 1)) (coefs η))) asIs _ (fun η h => (gumbelPH D).eq η h) hs
noncomputable def logisticPO_held {sigma : ℝ} (hs : 0 < sigma) := spreadHeld (M := fun η => modelLik D (poS (fun x => 1 - LS.logisF (η 0) (η 1) x) (coefs η)) (pof (fun x => 1 - LS.logisF (η 0) (η 1) x) (LS.logisDens (η 0) (η 1)) (coefs η))) turned _ (fun η h => (logisticPO D).eq η h) hs

/-- **`PH(DiscreteWeibull)` with the shape held**. -/
noncomputable def discreteWeibullPH_held (hc : ∀ i, RegressionsModels.SeenRow.IsCount (D i)) {beta : ℝ} (hb : 0 < beta) :
    Held minLaw (onCounts D) beta fun κ => modelLik D (phS (dwSurv (κ 0) beta) (vecTail κ)) fun z k => phS (dwSurv (κ 0) beta) (vecTail κ) z (k - 1) - phS (dwSurv (κ 0) beta) (vecTail κ) z k :=
  ofChance hb _ fun κ h0 h1 => (discreteWeibullPH D hc).eq (putSecond beta κ) ⟨⟨h0, h1⟩, hb⟩

/-- **`PH(Geometric)`**, `b = 1`, the parameter `p` being the chance to fail at a count: the chance to live longer than `k` is `(1 - p) ^ k`. -/
noncomputable def geometricPH (hc : ∀ i, RegressionsModels.SeenRow.IsCount (D i)) :
    Held minLaw (onCounts D) 1 fun κ => modelLik D (phS (fun k => (1 - κ 0) ^ k) (vecTail κ)) fun z k => phS (fun k => (1 - κ 0) ^ k) (vecTail κ) z (k - 1) - phS (fun k => (1 - κ 0) ^ k) (vecTail κ) z k where
  pos := one_pos
  V := Ioo 0 1
  isOpen := isOpen_Ioo
  s u := log (-log (1 - u))
  r a := 1 - exp (-exp a)
  m := 1
  ne := one_ne_zero
  into u hu := by rw [exp_log (neg_pos.2 (log_neg (sub_pos.2 hu.2) (by linarith [hu.1]))), neg_neg, exp_log (sub_pos.2 hu.2)]; ring
  back a := ⟨⟨by have : exp (-exp a) < 1 := exp_lt_one_iff.2 (neg_lt_zero.2 (exp_pos _)); linarith, by linarith [exp_pos (-exp a)]⟩, by rw [sub_sub_cancel, log_exp, neg_neg, log_exp]⟩
  smooth := (((contDiffOn_const.sub contDiffOn_id).log fun u (hu : u ∈ Ioo (0 : ℝ) 1) => (sub_pos.2 hu.2).ne').neg).log fun u (hu : u ∈ Ioo (0 : ℝ) 1) => (neg_pos.2 (log_neg (sub_pos.2 hu.2) (by show 1 - u < 1; linarith [hu.1]))).ne'
  smooth' := by fun_prop
  const := _
  eq κ hκ := by
    have := (discreteWeibullPH D hc).eq (putSecond 1 (vecCons (1 - κ 0) (vecTail κ))) ⟨⟨sub_pos.2 hκ.2, by show 1 - κ 0 < 1; linarith [hκ.1]⟩, one_pos⟩
    have e : dwSurv (1 - κ 0) 1 = fun k : ℝ => (1 - κ 0) ^ k := by funext k; rw [dwSurv, rpow_one]
    rw [one_smul, ← e]
    exact this

end AgesAboveZero

end Surpyval.RegressionsHeld

#print axioms Surpyval.RegressionsHeld.Held.held_model_best_iff
#print axioms Surpyval.RegressionsHeld.Held.held_model_climb
#print axioms Surpyval.RegressionsHeld.exponentialPH
#print axioms Surpyval.RegressionsHeld.exponentialAFT
#print axioms Surpyval.RegressionsHeld.rayleighPH
#print axioms Surpyval.RegressionsHeld.rayleighAFT
#print axioms Surpyval.RegressionsHeld.geometricPH
#print axioms Surpyval.RegressionsHeld.weibullPH_held
#print axioms Surpyval.RegressionsHeld.weibullAFT_held
#print axioms Surpyval.RegressionsHeld.loglogisticAFT_held
#print axioms Surpyval.RegressionsHeld.loglogisticPO_held
#print axioms Surpyval.RegressionsHeld.lognormalAFT_held
#print axioms Surpyval.RegressionsHeld.gumbelPH_held
#print axioms Surpyval.RegressionsHeld.logisticPO_held
#print axioms Surpyval.RegressionsHeld.discreteWeibullPH_held
