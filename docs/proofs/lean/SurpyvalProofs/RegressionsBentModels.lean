import SurpyvalProofs.RegressionsEnough
import SurpyvalProofs.RegressionsNoLimit
import SurpyvalProofs.RegressionsScaled

/-!
# The models of Part 4, in SurPyval's own parameters

Part 4 of `docs/proofs/regressions.rst`: the odds `LogNormalPO`, `NormalPO`, `WeibullPO`, `GumbelPO`, `PO(GumbelLEV)`, `ExponentialPO` and `PO(Rayleigh)`, and the hazards `LogNormalPH`, `NormalPH`, `PH(LogLogistic)`, `LogisticPH` and `PH(GumbelLEV)`. Each is tied (`BentTied`) to the likelihood `bentLik` of its curve, so that
Theorems 9 to 12 are theirs: `odds_model_best`, `model_separated`, `haz_model_no_limit` and `haz_model_best`.

`five_ages` is the example after Theorem 11.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsBentModels

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsClimb Surpyval.RegressionsClimbs Surpyval.RegressionsConcave Surpyval.RegressionsModels Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsHazards Surpyval.RegressionsEnough Surpyval.RegressionsNoLimit Surpyval.RegressionsScaled Surpyval.LogisticSolvedOdds

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## One unit -/

/-- The odds: the chance to live longer, and the density, are those of the logistic law at `ψ(v) - c`, the density with the slope of `ψ`. -/
lemma po_form (L : Law) (v c s : ℝ) :
    oddsSurv (exp c) (1 - L.F v) = 1 - logisticLaw.F ((oddsCurve L).ψ v - c) ∧
      oddsHaz (exp c) (1 - L.F v) (s * L.f v) * oddsSurv (exp c) (1 - L.F v) = s * (oddsCurve L).ψ' v * logisticLaw.f ((oddsCurve L).ψ v - c) := by
  have p := L.F_pos v; have q := one_sub L v; have e0 := exp_pos c
  have ez : exp ((oddsCurve L).ψ v - c) = L.F v / (1 - L.F v) / exp c := by
    show exp (log (L.F v) - log (1 - L.F v) - c) = _
    rw [exp_sub, exp_sub, exp_log p, exp_log q]
  have den : 0 < (1 - (1 - L.F v)) + exp c * (1 - L.F v) := by rw [sub_sub_cancel]; positivity
  have F1 : ∀ z, 1 - logisticLaw.F z = 1 / (1 + exp z) := fun z => by show 1 - 1 / (1 + exp (-z)) = _; rw [LS.share_eq]; ring
  have f1 : ∀ z, logisticLaw.f z = exp z / (1 + exp z) ^ 2 := fun z => by
    show exp (z - 2 * log (1 + exp z)) = _
    rw [exp_sub, two_mul, exp_add, exp_log (by positivity)]; ring
  constructor
  · rw [F1, ez, oddsSurv, sub_sub_cancel]; field_simp; ring
  · rw [f1, ez, oddsSurv, oddsHaz, sub_sub_cancel]
    show _ = s * (L.f v / (L.F v * (1 - L.F v))) * _
    field_simp; ring

/-- The hazards: those of the smallest extreme value at `ψ(v) + c`. -/
lemma ph_form (L : Law) (v c s : ℝ) :
    exp (-(exp c * -log (1 - L.F v))) = 1 - minLaw.F ((hazCurve L).ψ v + c) ∧
      exp c * (s * L.f v / (1 - L.F v)) * exp (-(exp c * -log (1 - L.F v))) = s * (hazCurve L).ψ' v * minLaw.f ((hazCurve L).ψ v + c) := by
  have q := one_sub L v; have h := cumHaz_pos L v
  have ez : exp ((hazCurve L).ψ v + c) = cumHaz L v * exp c := by show exp (log (cumHaz L v) + c) = _; rw [exp_add, exp_log h]
  have e1 : exp c * -log (1 - L.F v) = cumHaz L v * exp c := by rw [cumHaz]; ring
  constructor
  · show _ = 1 - (1 - exp (-exp ((hazCurve L).ψ v + c))); rw [sub_sub_cancel, ez, e1]
  · show _ = s * (L.f v / ((1 - L.F v) * cumHaz L v)) * exp ((hazCurve L).ψ v + c - exp ((hazCurve L).ψ v + c))
    rw [exp_sub, ez, e1, exp_neg]; have := exp_pos (cumHaz L v * exp c); field_simp

/-! ## A model tied to its curve -/

/-- `M` is the log-likelihood of a model in its own parameters `V`, and `bentLik` of the rows `D` at `(b, a, γ)`, less a constant. -/
structure BentTied (K : Law) (C : Curve) (D : ι → SeenRow p) (M : (Fin (p + 2) → ℝ) → ℝ) where
  V : Set (Fin (p + 2) → ℝ)
  T : Change V {θ : Fin (p + 2) → ℝ | 0 < θ 0}
  const : ℝ
  eq : ∀ η ∈ V, M η = bentLik K C D (T.ψ η) - const

namespace BentTied

variable {K : Law} {C : Curve} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (B : BentTied K C D M) {y1 yK : ℝ}
include B

/-- **Theorem 9** for the model. -/
theorem odds_model_best {k : ℝ} (hC : C.Odds k) (hD : ∀ i, (D i).Legal) (hE : ∃ i x, (D i).seen = .failedAt x) {x1 x2 : ℝ} (h1 : x1 ∈ Ages D y1 yK) (h2 : x2 ∈ Ages D y1 yK) (h12 : x1 < x2) (hno : ¬ BentWayOut D y1 yK) : ∃ η, IsSummit M B.V η :=
  (exists_top_iff B.T B.eq).2 (bent_best K hC hD hE h1 h2 h12 hno).1

/-- **Theorem 10** for the model: with a separation there is no best answer. -/
theorem model_separated (hD : ∀ i, (D i).Legal) {γ : Fin p → ℝ}
    (hs : ∀ i, match (D i).seen with | .failedAt _ => γ ⬝ᵥ (D i).z = 0 | .running _ => γ ⬝ᵥ (D i).z ≤ 0 | .failedBy _ => 0 ≤ γ ⬝ᵥ (D i).z | .failedBetween _ _ => γ ⬝ᵥ (D i).z = 0) (hne : ∃ i, γ ⬝ᵥ (D i).z ≠ 0) : ¬ ∃ η, IsSummit M B.V η := by
  rw [exists_top_iff B.T B.eq]
  rintro ⟨θ, h0, hb⟩
  obtain ⟨θ', e, -, lt⟩ := bent_separated K C hD hs hne θ
  exact absurd (hb θ' (by show 0 < θ' 0; rw [e]; exact h0)) (not_le.2 lt)

end BentTied

/-- **Theorem 12** for a model of the hazards. -/
theorem haz_model_best {C : Curve} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (B : BentTied minLaw C D M) {y1 yK κ k : ℝ} (hC : Haz C κ k) (hD : ∀ i, (D i).Legal) (hy : Ends D y1 yK) (hE : ∃ i x, (D i).seen = .failedAt x) (h2 : ∃ x ∈ Ages D y1 yK, x ≠ y1) (hno : ¬ BentWayOut D y1 yK)
    (hF : ∀ θ < 1, ((firstWeight D y1 * min 1 (1 - θ) / κ : ℝ) : EReal) < leastCost D y1 θ) : ∃ η, IsSummit M B.V η :=
  (exists_top_iff B.T B.eq).2 (haz_best hC hD hy hE h2 hno hF).1

/-- **Theorem 11** for a model of the hazards: its likelihood is above any number somewhere, and it has no best answer. -/
theorem haz_model_no_limit {C : Curve} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (B : BentTied minLaw C D M) {y1 κ k : ℝ} (hC : Haz C κ k) (hD : ∀ i, (D i).Legal) (hy : IsLeast {x | FoundAt D x} y1) {θ : ℝ} (hθ : θ < 1)
    (hF : leastCost D y1 θ < ((firstWeight D y1 * min 1 (1 - θ) / κ : ℝ) : EReal)) : (∀ N, ∃ η ∈ B.V, N < M η) ∧ ¬ ∃ η, IsSummit M B.V η := by
  have up : ∀ N, ∃ η ∈ B.V, N < M η := fun N => by
    obtain ⟨q, q0, hq⟩ := haz_no_limit hC hD hy hθ hF (N + B.const)
    obtain ⟨h1, h2⟩ := B.T.back q q0
    exact ⟨_, h1, by rw [B.eq _ h1, h2]; linarith⟩
  refine ⟨up, ?_⟩
  rintro ⟨η, -, hb⟩
  obtain ⟨η', h, lt⟩ := up (M η)
  exact absurd (hb η' h) (not_le.2 lt)

/-! ## The likelihood on the line -/

/-- A law whose units are those of a curve in the log of the age. -/
lemma bent_on_log (K : Law) (C : Curve) {D : ι → SeenRow p} (hp : ∀ i, (D i).AgesPos) {S f : (Fin p → ℝ) → ℝ → ℝ} {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (hS : ∀ z x, 0 < x → 1 - S z x = K.F (C.ψ (vOf θ (log x)) + gam θ ⬝ᵥ z))
    (hf : ∀ z x, 0 < x → f z x = θ 0 * C.ψ' (vOf θ (log x)) * K.f (C.ψ (vOf θ (log x)) + gam θ ⬝ᵥ z) / x) : modelLik D S f = bentLik K C (onLog D) θ - logAges D := by
  rw [modelLik, bentLik, logAges, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  show _ = (D i).n * _ - (D i).n * _
  rw [← mul_sub]; congr 1
  have h2 := hp i
  simp only [SeenRow.AgesPos] at h2
  simp only [onLog, bentVal]
  cases hs : (D i).seen <;> simp only [hs, seenChance, seenOnLog] at h2 ⊢
  · rename_i x
    have a := K.f_pos (C.ψ (vOf θ (log x)) + gam θ ⬝ᵥ (D i).z); have b := C.pos (vOf θ (log x))
    rw [hf _ _ h2, log_div (by positivity) h2.ne', log_mul (by positivity) a.ne', log_mul hb.ne' b.ne', Law.f, log_exp]
  · rename_i x; rw [hS _ _ h2, sub_zero]
  · rename_i x; rw [hS _ _ h2, sub_zero]
  · rename_i x y; rw [hS _ _ h2.1, hS _ _ h2.2, sub_zero]

/-- The same in the age itself. -/
lemma bent_on_line (K : Law) (C : Curve) {D : ι → SeenRow p} {S f : (Fin p → ℝ) → ℝ → ℝ} {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (hS : ∀ z x, 1 - S z x = K.F (C.ψ (vOf θ x) + gam θ ⬝ᵥ z))
    (hf : ∀ z x, f z x = θ 0 * C.ψ' (vOf θ x) * K.f (C.ψ (vOf θ x) + gam θ ⬝ᵥ z)) : modelLik D S f = bentLik K C D θ - 0 := by
  rw [modelLik, bentLik, sub_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  simp only [bentVal]
  cases hs : (D i).seen <;> simp only [seenChance]
  · rename_i x
    have a := K.f_pos (C.ψ (vOf θ x) + gam θ ⬝ᵥ (D i).z); have b := C.pos (vOf θ x)
    rw [hf, log_mul (by positivity) a.ne', log_mul hb.ne' b.ne', Law.f, log_exp]
  all_goals simp only [hS]

/-! ## The changes of parameters -/

/-- `(alpha, beta, coefficients)`: `b = beta`, `a = -beta log alpha`. -/
noncomputable def scaleChange (F : Factor) : Change {η : Fin (p + 2) → ℝ | 0 < η 0 ∧ 0 < η 1} {θ : Fin (p + 2) → ℝ | 0 < θ 0} :=
  let T := tieScale (L := minLaw) (D := fun i : Fin 0 => (Fin.elim0 i : SeenRow p)) (M := fun η => lik minLaw (fun i : Fin 0 => (Fin.elim0 i : SeenRow p)) (parts (η 1) (-(η 1 * log (η 0))) (F.μ (η 1) • coefs η)) - 0) F 0 fun _ _ _ => rfl
  ⟨T.ψ, T.χ, T.isOpen, right_open, T.into, T.back, T.smooth, T.smooth'⟩

/-- `(mu, sigma, coefficients)`: `b = 1 / sigma`, `a = -mu / sigma`. -/
noncomputable def spreadChange (F : Factor) : Change {η : Fin (p + 2) → ℝ | 0 < η 1} {θ : Fin (p + 2) → ℝ | 0 < θ 0} :=
  let T := tieSpread (L := minLaw) (D := fun i : Fin 0 => (Fin.elim0 i : SeenRow p)) (M := fun η => lik minLaw (fun i : Fin 0 => (Fin.elim0 i : SeenRow p)) (parts (η 1)⁻¹ (-(η 0 * (η 1)⁻¹)) (F.μ (η 1)⁻¹ • coefs η)) - 0) F 0 fun _ _ => rfl
  ⟨T.ψ, T.χ, T.isOpen, right_open, T.into, T.back, T.smooth, T.smooth'⟩

lemma scale_v {η : Fin (p + 2) → ℝ} (F : Factor) (y : ℝ) : vOf ((scaleChange F).ψ η) y = η 1 * y + -(η 1 * log (η 0)) := rfl
lemma spread_v {η : Fin (p + 2) → ℝ} (F : Factor) (y : ℝ) : vOf ((spreadChange F).ψ η) y = (η 1)⁻¹ * y + -(η 0 * (η 1)⁻¹) := rfl

/-! ## The odds -/

variable (D : ι → SeenRow p)

section AgesAboveZero

variable (hp : ∀ i, (D i).AgesPos)
include hp

/-- **`LogNormalPO`**. -/
noncomputable def lognormalPO : BentTied logisticLaw (oddsCurve normalLaw) (onLog D) fun η => modelLik D (poS (lnSurv (η 0) (η 1)) (coefs η)) (pof (lnSurv (η 0) (η 1)) (lnDens (η 0) (η 1)) (coefs η)) where
  V := _
  T := spreadChange turned
  const := logAges D
  eq η hη := by
    have s0 : 0 < η 1 := hη
    have v : ∀ x, (log x - η 0) / η 1 = vOf ((spreadChange turned).ψ η) (log x) := fun x => by rw [spread_v]; field_simp; ring
    have S : ∀ x, lnSurv (η 0) (η 1) x = 1 - normalLaw.F (vOf ((spreadChange turned).ψ η) (log x)) := fun x => by rw [← v]; rfl
    have f : ∀ x, 0 < x → lnDens (η 0) (η 1) x = (η 1)⁻¹ / x * normalLaw.f (vOf ((spreadChange turned).ψ η) (log x)) := fun x hx => by
      rw [← v, normal_dens, lnDens]; have := allArea_pos'; field_simp
    have g : ∀ z : Fin p → ℝ, gam ((spreadChange turned).ψ η) ⬝ᵥ z = -(coefs η ⬝ᵥ z) := fun z => by show ((-1 : ℝ) • coefs η) ⬝ᵥ z = _; rw [smul_dotProduct, smul_eq_mul]; ring
    refine bent_on_log _ _ hp (inv_pos.2 s0) (fun z x hx => ?_) fun z x hx => ?_
    · rw [poS, S, (po_form normalLaw _ _ 1).1, sub_sub_cancel, g]; rfl
    · rw [pof, S, f x hx, (po_form normalLaw _ _ _).2, g]
      show _ = (η 1)⁻¹ * _ * _ / x
      rw [← sub_eq_add_neg]; ring

/-- **`WeibullPO`**. -/
noncomputable def weibullPO : BentTied logisticLaw (oddsCurve minLaw) (onLog D) fun η => modelLik D (poS (surv (η 0) (η 1)) (coefs η)) (pof (surv (η 0) (η 1)) (dens (η 0) (η 1)) (coefs η)) where
  V := _
  T := scaleChange turned
  const := logAges D
  eq η hη := by
    obtain ⟨a0, b0⟩ : 0 < η 0 ∧ 0 < η 1 := hη
    have e : ∀ x, 0 < x → (x / η 0) ^ η 1 = exp (vOf ((scaleChange turned).ψ η) (log x)) := fun x hx => by
      have := (pow_eq a0 hx b0 (c := 0)).1; rw [exp_zero, one_mul] at this; rw [this, scale_v, add_zero]
    have S : ∀ x, 0 < x → surv (η 0) (η 1) x = 1 - minLaw.F (vOf ((scaleChange turned).ψ η) (log x)) := fun x hx => by
      rw [surv, e x hx]; show _ = 1 - (1 - _); rw [sub_sub_cancel]
    have f : ∀ x, 0 < x → dens (η 0) (η 1) x = η 1 / x * minLaw.f (vOf ((scaleChange turned).ψ η) (log x)) := fun x hx => by
      rw [dens, (pow_eq a0 hx b0 (c := 0)).2, e x hx]
      show _ = _ * exp (_ - exp _); rw [sub_eq_add_neg, exp_add _ (-exp _)]; ring
    have g : ∀ z : Fin p → ℝ, gam ((scaleChange turned).ψ η) ⬝ᵥ z = -(coefs η ⬝ᵥ z) := fun z => by show ((-1 : ℝ) • coefs η) ⬝ᵥ z = _; rw [smul_dotProduct, smul_eq_mul]; ring
    refine bent_on_log _ _ hp b0 (fun z x hx => ?_) fun z x hx => ?_
    · rw [poS, S x hx, (po_form minLaw _ _ 1).1, sub_sub_cancel, g]; rfl
    · rw [pof, S x hx, f x hx, (po_form minLaw _ _ _).2, g]
      show _ = η 1 * _ * _ / x
      rw [← sub_eq_add_neg]; ring

end AgesAboveZero

/-- **`NormalPO`, `GumbelPO` and `PO(GumbelLEV)`**, with a middle `mu` and a spread `sigma`, on the age itself: `L` is the normal law, the smallest and the largest extreme value (`group_aft_laws` has their formulas). -/
noncomputable def middlePO (L : Law) : BentTied logisticLaw (oddsCurve L) D fun η => modelLik D (poS (locS L (η 0) (η 1)) (coefs η)) (pof (locS L (η 0) (η 1)) (locf L (η 0) (η 1)) (coefs η)) where
  V := _
  T := spreadChange turned
  const := 0
  eq η hη := by
    have s0 : 0 < η 1 := hη
    have v : ∀ x, (x - η 0) / η 1 = vOf ((spreadChange turned).ψ η) x := fun x => by rw [spread_v]; field_simp; ring
    have S : ∀ x, locS L (η 0) (η 1) x = 1 - L.F (vOf ((spreadChange turned).ψ η) x) := fun x => by rw [← v]; rfl
    have f : ∀ x, locf L (η 0) (η 1) x = (η 1)⁻¹ * L.f (vOf ((spreadChange turned).ψ η) x) := fun x => by rw [← v, locf]; ring
    have g : ∀ z : Fin p → ℝ, gam ((spreadChange turned).ψ η) ⬝ᵥ z = -(coefs η ⬝ᵥ z) := fun z => by show ((-1 : ℝ) • coefs η) ⬝ᵥ z = _; rw [smul_dotProduct, smul_eq_mul]; ring
    refine bent_on_line _ _ (inv_pos.2 s0) (fun z x => ?_) fun z x => ?_
    · rw [poS, S, (po_form L _ _ 1).1, sub_sub_cancel, g]; rfl
    · rw [pof, S, f x, (po_form L _ _ _).2, g]; rfl

/-! ## The hazards -/

/-- **`LogNormalPH`**. -/
noncomputable def lognormalPH (hp : ∀ i, (D i).AgesPos) : BentTied minLaw (hazCurve normalLaw) (onLog D) fun η => modelLik D (phS (lnSurv (η 0) (η 1)) (coefs η)) (phf (lnSurv (η 0) (η 1)) (lnDens (η 0) (η 1)) (coefs η)) where
  V := _
  T := spreadChange asIs
  const := logAges D
  eq η hη := by
    have s0 : 0 < η 1 := hη
    have v : ∀ x, (log x - η 0) / η 1 = vOf ((spreadChange asIs).ψ η) (log x) := fun x => by rw [spread_v]; field_simp; ring
    have S : ∀ x, lnSurv (η 0) (η 1) x = 1 - normalLaw.F (vOf ((spreadChange asIs).ψ η) (log x)) := fun x => by rw [← v]; rfl
    have f : ∀ x, 0 < x → lnDens (η 0) (η 1) x = (η 1)⁻¹ / x * normalLaw.f (vOf ((spreadChange asIs).ψ η) (log x)) := fun x hx => by
      rw [← v, normal_dens, lnDens]; have := allArea_pos'; field_simp
    have g : ∀ z : Fin p → ℝ, gam ((spreadChange asIs).ψ η) ⬝ᵥ z = coefs η ⬝ᵥ z := fun z => by show ((1 : ℝ) • coefs η) ⬝ᵥ z = _; rw [one_smul]
    refine bent_on_log _ _ hp (inv_pos.2 s0) (fun z x hx => ?_) fun z x hx => ?_
    · rw [phS, S, (ph_form normalLaw _ _ 1).1, sub_sub_cancel, g]
    · rw [phf, phS, S, f x hx, (ph_form normalLaw _ _ _).2, g]
      show _ = (η 1)⁻¹ * _ * _ / x
      ring

/-- **`PH(LogLogistic)`**. -/
noncomputable def loglogisticPH (hp : ∀ i, (D i).AgesPos) : BentTied minLaw (hazCurve logisticLaw) (onLog D) fun η => modelLik D (phS (llSurv (η 0) (η 1)) (coefs η)) (phf (llSurv (η 0) (η 1)) (llDens (η 0) (η 1)) (coefs η)) where
  V := _
  T := scaleChange asIs
  const := logAges D
  eq η hη := by
    obtain ⟨a0, b0⟩ : 0 < η 0 ∧ 0 < η 1 := hη
    have e : ∀ x, 0 < x → (x / η 0) ^ η 1 = exp (vOf ((scaleChange asIs).ψ η) (log x)) := fun x hx => by
      have := (pow_eq a0 hx b0 (c := 0)).1; rw [exp_zero, one_mul] at this; rw [this, scale_v, add_zero]
    have S : ∀ x, 0 < x → llSurv (η 0) (η 1) x = 1 - logisticLaw.F (vOf ((scaleChange asIs).ψ η) (log x)) := fun x hx => by
      rw [llSurv, e x hx]; show _ = 1 - 1 / (1 + exp (-_)); rw [LS.share_eq]; ring
    have f : ∀ x, 0 < x → llDens (η 0) (η 1) x = η 1 / x * logisticLaw.f (vOf ((scaleChange asIs).ψ η) (log x)) := fun x hx => by
      rw [llDens, (pow_eq a0 hx b0 (c := 0)).2, e x hx]
      show _ = _ * exp (_ - 2 * log (1 + exp _))
      rw [exp_sub, two_mul, exp_add (log _), exp_log (by positivity)]; ring
    have g : ∀ z : Fin p → ℝ, gam ((scaleChange asIs).ψ η) ⬝ᵥ z = coefs η ⬝ᵥ z := fun z => by show ((1 : ℝ) • coefs η) ⬝ᵥ z = _; rw [one_smul]
    refine bent_on_log _ _ hp b0 (fun z x hx => ?_) fun z x hx => ?_
    · rw [phS, S x hx, (ph_form logisticLaw _ _ 1).1, sub_sub_cancel, g]
    · rw [phf, phS, S x hx, f x hx, (ph_form logisticLaw _ _ _).2, g]
      show _ = η 1 * _ * _ / x
      ring

/-- **`NormalPH`, `LogisticPH` and `PH(GumbelLEV)`**, on the age itself: `L` is the normal law, the logistic and the largest extreme value. -/
noncomputable def middlePH (L : Law) : BentTied minLaw (hazCurve L) D fun η => modelLik D (phS (locS L (η 0) (η 1)) (coefs η)) (phf (locS L (η 0) (η 1)) (locf L (η 0) (η 1)) (coefs η)) where
  V := _
  T := spreadChange asIs
  const := 0
  eq η hη := by
    have s0 : 0 < η 1 := hη
    have v : ∀ x, (x - η 0) / η 1 = vOf ((spreadChange asIs).ψ η) x := fun x => by rw [spread_v]; field_simp; ring
    have S : ∀ x, locS L (η 0) (η 1) x = 1 - L.F (vOf ((spreadChange asIs).ψ η) x) := fun x => by rw [← v]; rfl
    have f : ∀ x, locf L (η 0) (η 1) x = (η 1)⁻¹ * L.f (vOf ((spreadChange asIs).ψ η) x) := fun x => by rw [← v, locf]; ring
    have g : ∀ z : Fin p → ℝ, gam ((spreadChange asIs).ψ η) ⬝ᵥ z = coefs η ⬝ᵥ z := fun z => by show ((1 : ℝ) • coefs η) ⬝ᵥ z = _; rw [one_smul]
    refine bent_on_line _ _ (inv_pos.2 s0) (fun z x => ?_) fun z x => ?_
    · rw [phS, S, (ph_form L _ _ 1).1, sub_sub_cancel, g]
    · rw [phf, phS, S, f x, (ph_form L _ _ _).2, g]; rfl

/-! ## With `b` known: an Exponential and a Rayleigh under the odds -/

/-- With the shape of `WeibullPO` held there is a best scale with best coefficients, if there is no way out: `ExponentialPO` has the shape 1 and `PO(Rayleigh)` the shape 2, and their parameters are one-to-one with `alpha` (`exponential_is_weibull`). -/
theorem weibullPO_held_best {D : ι → SeenRow p} (hp : ∀ i, (D i).AgesPos) (hD : ∀ i, (D i).Legal) {y1 yK x1 : ℝ} (h1 : x1 ∈ Ages (onLog D) y1 yK) (hno : ¬ BentWayOut (onLog D) y1 yK) {beta : ℝ} (hb : 0 < beta) :
    ∃ (alpha : ℝ) (g : Fin p → ℝ), 0 < alpha ∧ ∀ (a : ℝ) (g' : Fin p → ℝ), 0 < a → modelLik D (poS (surv a beta) g') (pof (surv a beta) (dens a beta) g') ≤ modelLik D (poS (surv alpha beta) g) (pof (surv alpha beta) (dens alpha beta) g) := by
  obtain ⟨⟨θ, h0, hbest⟩, -⟩ := bent_held_best logisticLaw min_odds (onLog_legal hD hp) h1 hno hb
  have pos : 0 < θ 0 := by rw [h0]; exact hb
  set B := weibullPO D hp
  obtain ⟨⟨a0, b0⟩, bk⟩ := B.T.back θ pos
  have e1 : B.T.χ θ 1 = beta := h0
  have at' : ∀ (a : ℝ) (g' : Fin p → ℝ), 0 < a → modelLik D (poS (surv a beta) g') (pof (surv a beta) (dens a beta) g') = bentLik logisticLaw (oddsCurve minLaw) (onLog D) (B.T.ψ (parts a beta g')) - B.const := fun a g' ha => B.eq (parts a beta g') ⟨ha, hb⟩
  refine ⟨B.T.χ θ 0, coefs (B.T.χ θ), a0, fun a g' ha => ?_⟩
  have e2 : parts (B.T.χ θ 0) beta (coefs (B.T.χ θ)) = B.T.χ θ := parts_ext rfl e1.symm fun _ => rfl
  rw [at' a g' ha, at' _ _ a0, e2, bk]
  linarith [hbest (B.T.ψ (parts a beta g')) rfl]

/-- The Exponential is the Weibull with the shape 1 and the scale `1 / lam`, and the Rayleigh that with the shape 2 and the scale `√2 sigma`. -/
theorem exponential_is_weibull {lam sigma x : ℝ} (hl : 0 < lam) (hs : 0 < sigma) (hx : 0 < x) : surv (1 / lam) 1 x = exp (-lam * x) ∧ dens (1 / lam) 1 x = lam * exp (-lam * x) ∧
    surv (√2 * sigma) 2 x = exp (-(1 / 2) * (x / sigma) ^ 2) ∧ dens (√2 * sigma) 2 x = x / sigma ^ 2 * exp (-(1 / 2) * (x / sigma) ^ 2) := by
  have e1 : (x / (1 / lam)) ^ (1 : ℝ) = lam * x := by rw [rpow_one]; field_simp
  have s2 : √2 ^ 2 = (2 : ℝ) := sq_sqrt (by norm_num)
  have s0 : 0 < √2 := sqrt_pos.2 two_pos
  have e2 : (x / (√2 * sigma)) ^ (2 : ℝ) = 1 / 2 * (x / sigma) ^ 2 := by
    have h : (x / (√2 * sigma)) ^ (2 : ℝ) = (x / (√2 * sigma)) ^ 2 := rpow_two _
    rw [h, div_pow, mul_pow, s2]; field_simp
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [surv, e1]; congr 1; ring
  · rw [dens, e1, sub_self, rpow_zero]; rw [show -(lam * x) = -lam * x by ring]; field_simp
  · rw [surv, e2]; congr 1; ring
  · rw [dens, e2, show (2 : ℝ) - 1 = 1 by norm_num, rpow_one]
    rw [show -(1 / 2 * (x / sigma) ^ 2) = -(1 / 2) * (x / sigma) ^ 2 by ring]
    have : 2 / (√2 * sigma) * (x / (√2 * sigma)) = x / sigma ^ 2 := by
      rw [div_mul_div_comm, show √2 * sigma * (√2 * sigma) = √2 ^ 2 * sigma ^ 2 by ring, s2]; field_simp
    rw [this]

/-! ## The example after Theorem 11 -/

/-- Failures at 1, 5, 6, 7 and 8 with a covariate of 0, 1, 1.1, 1 and 1.1. -/
noncomputable def fiveAges : Fin 5 → SeenRow 1 := ![⟨.failedAt 1, 1, ![0]⟩, ⟨.failedAt 5, 1, ![1]⟩, ⟨.failedAt 6, 1, ![1.1]⟩, ⟨.failedAt 7, 1, ![1]⟩, ⟨.failedAt 8, 1, ![1.1]⟩]

/-- **The example after Theorem 11**: under `LogisticPH` these data have no best answer. -/
theorem five_ages : ¬ ∃ η, IsSummit (fun η => modelLik fiveAges (phS (locS logisticLaw (η 0) (η 1)) (coefs η)) (phf (locS logisticLaw (η 0) (η 1)) (locf logisticLaw (η 0) (η 1)) (coefs η))) (middlePH fiveAges logisticLaw).V η := by
  have legal : ∀ i, (fiveAges i).Legal := fun i => by fin_cases i <;> simp [fiveAges, SeenRow.Legal]
  have least : IsLeast {x | FoundAt fiveAges x} 1 := by
    refine ⟨⟨0, .inl rfl⟩, fun x ⟨i, hi⟩ => ?_⟩
    fin_cases i <;> simp [fiveAges] at hi <;> subst hi <;> norm_num
  refine (haz_model_no_limit (middlePH fiveAges logisticLaw) logistic_haz legal least (θ := 0) one_pos ?_).2
  have num1 : ∀ x : ℝ, x ≠ 1 → num 1 0 1 x = 1 := fun x hx => ite_eq_right hx
  have num0 : num (1 : ℝ) 0 1 1 = 0 := ite_eq_left rfl
  have f1 : firstWeight fiveAges 1 = 1 := by simp [firstWeight, fiveAges, Fin.sum_univ_succ]
  have feas : Feasible fiveAges 1 0 1 ![-1] := fun i => by
    fin_cases i <;> simp [fiveAges, num0, num1 5 (by norm_num), num1 6 (by norm_num), num1 7 (by norm_num), num1 8 (by norm_num)] <;> norm_num
  refine (iInf₂_le ![-1] feas).trans_lt ?_
  rw [EReal.coe_lt_coe_iff, f1]
  have c : cost fiveAges 1 0 1 ![-1] = 0.2 := by
    simp [cost, fiveAges, Fin.sum_univ_succ, num0, num1 5 (by norm_num), num1 6 (by norm_num), num1 7 (by norm_num), num1 8 (by norm_num)]
    norm_num
  rw [c]; norm_num

end Surpyval.RegressionsBentModels

#print axioms Surpyval.RegressionsBentModels.BentTied.odds_model_best
#print axioms Surpyval.RegressionsBentModels.BentTied.model_separated
#print axioms Surpyval.RegressionsBentModels.haz_model_best
#print axioms Surpyval.RegressionsBentModels.haz_model_no_limit
#print axioms Surpyval.RegressionsBentModels.lognormalPO
#print axioms Surpyval.RegressionsBentModels.weibullPO
#print axioms Surpyval.RegressionsBentModels.middlePO
#print axioms Surpyval.RegressionsBentModels.lognormalPH
#print axioms Surpyval.RegressionsBentModels.loglogisticPH
#print axioms Surpyval.RegressionsBentModels.middlePH
#print axioms Surpyval.RegressionsBentModels.weibullPO_held_best
#print axioms Surpyval.RegressionsBentModels.exponential_is_weibull
#print axioms Surpyval.RegressionsBentModels.five_ages
