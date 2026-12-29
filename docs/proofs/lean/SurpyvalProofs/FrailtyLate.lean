import SurpyvalProofs.FrailtyInvGaussBest
import SurpyvalProofs.FrailtyEnd

/-!
# Shared frailty: late entry by groups

Lemma 6 of `docs/proofs/frailty.rst`, and the data and the likelihood of Theorems 20 to 22: a group is in the
data because all its units had survived to their entries, and its likelihood is divided by the chance of that.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyGamma Surpyval.FrailtyInvGauss

namespace Surpyval.FrailtyLate

set_option linter.unusedSectionVars false

/-! ## Lemma 6 -/

/-- What Lemma 6 says of a family: what a group adds, over the chance that it was all running at its entries, is
what a group with the hazard `m (H - A)` adds, at the variance `θ'`. With what the proofs use of `m` and `θ'`. -/
structure Shifts (law : ℝ → Measure ℝ) (m θ' : ℝ → ℝ → ℝ) : Prop where
  frailty : ∀ θ, 0 ≤ θ → IsFrailty (law θ)
  ratio : ∀ θ A H, 0 ≤ θ → 0 ≤ A → A < H → ∀ D, mass (law θ) D H / mass (law θ) 0 A =
    m θ A ^ D * mass (law (θ' θ A)) D (m θ A * (H - A))
  pos : ∀ θ A, 0 ≤ θ → 0 ≤ A → 0 < m θ A
  le_one : ∀ θ A, 0 ≤ θ → 0 ≤ A → m θ A ≤ 1
  low : ∀ θ A, 0 ≤ θ → 0 ≤ A → -log (m θ A) ≤ log (1 + 2 * θ * A)
  var : ∀ θ A, 0 ≤ θ → 0 ≤ A → 0 ≤ θ' θ A ∧ θ' θ A ≤ θ

/-- **Lemma 6** of `frailty.rst`, the gamma: `m = 1 / (1 + θ A)`, and the variance stays. -/
theorem gamma_shifts : Shifts gammaLaw (fun θ A => 1 / (1 + θ * A)) fun θ _ => θ := by
  refine ⟨fun θ h => gammaLaw_isFrailty h, fun θ A H hθ hA hAH D => ?_, fun θ A hθ hA => by positivity,
    fun θ A hθ hA => ?_, fun θ A hθ hA => ?_, fun θ A hθ hA => ⟨hθ, le_rfl⟩⟩
  · have hH : 0 < H := hA.trans_lt hAH
    have p1 : 0 < 1 + θ * A := by positivity
    have p2 : 0 < 1 + θ * H := by positivity
    have hB : 0 < 1 / (1 + θ * A) * (H - A) := mul_pos (by positivity) (sub_pos.mpr hAH)
    rw [mass_gamma_form hθ D hH.le, mass_gamma_form hθ 0 hA, mass_gamma_form hθ D hB.le]
    have e1 : 1 + θ * (1 / (1 + θ * A) * (H - A)) = (1 + θ * H) / (1 + θ * A) := by field_simp; ring
    have e2 : H * logRatio (θ * H) - A * logRatio (θ * A) =
        1 / (1 + θ * A) * (H - A) * logRatio (θ * (1 / (1 + θ * A) * (H - A))) := by
      rcases hθ.eq_or_lt with rfl | h
      · simp [logRatio_zero]
      · have k (x : ℝ) : x * logRatio (θ * x) = log (1 + θ * x) / θ := by
          rw [← logRatio_mul]; field_simp
        rw [k, k, k, e1, log_div p2.ne' p1.ne']; ring
    rw [e1, ← e2, neg_sub, sub_eq_add_neg, exp_add, exp_neg (A * _), exp_neg (H * _)]
    simp only [Finset.range_zero, Finset.prod_empty, pow_zero, inv_one, one_mul, div_pow, one_pow]
    have := exp_pos (A * logRatio (θ * A))
    generalize ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ) = q
    field_simp
  · rw [div_le_one (by positivity)]; have : 0 ≤ θ * A := by positivity
    linarith
  · rw [one_div, log_inv, neg_neg]
    have : 0 ≤ θ * A := by positivity
    exact log_le_log (by positivity) (by linarith)

/-- **Lemma 6**, the inverse Gaussian: `m = 1 / √(1 + 2 θ A)`, and the variance is `θ m`. -/
theorem invGauss_shifts : Shifts invGaussLaw (fun θ A => 1 / √(1 + 2 * θ * A)) fun θ A => θ * (1 / √(1 + 2 * θ * A)) := by
  have s (θ A : ℝ) (hθ : 0 ≤ θ) (hA : 0 ≤ A) : 1 ≤ √(1 + 2 * θ * A) := by
    rw [one_le_sqrt]; have : 0 ≤ 2 * θ * A := by positivity
    linarith
  refine ⟨fun θ h => invGaussLaw_isFrailty h, fun θ A H hθ hA hAH D => ?_, fun θ A hθ hA => by positivity,
    fun θ A hθ hA => ?_, fun θ A hθ hA => ?_, fun θ A hθ hA => ⟨by positivity, ?_⟩⟩
  · have hH : 0 < H := hA.trans_lt hAH
    have sA := s θ A hθ hA
    have sH := s θ H hθ hH.le
    set a := √(1 + 2 * θ * A) with ha
    set h := √(1 + 2 * θ * H) with hh
    have a0 : 0 < a := by linarith
    have h0 : 0 < h := by linarith
    have a2 : a ^ 2 = 1 + 2 * θ * A := sq_sqrt (by positivity)
    have h2 : h ^ 2 = 1 + 2 * θ * H := sq_sqrt (by positivity)
    have hB : 0 < 1 / a * (H - A) := mul_pos (by positivity) (sub_pos.mpr hAH)
    have hθ' : 0 ≤ θ * (1 / a) := by positivity
    rw [mass_invGauss hθ D hH, mass_zero hθ hA, mass_invGauss hθ' D hB, ← ha, ← hh]
    have e1 : √(1 + 2 * (θ * (1 / a)) * (1 / a * (H - A))) = h / a := by
      rw [show 1 + 2 * (θ * (1 / a)) * (1 / a * (H - A)) = (h / a) ^ 2 by
        rw [div_pow, h2]; field_simp; rw [a2]; ring, sqrt_sq (by positivity)]
    have e2 : -(2 * (1 / a * (H - A)) / (1 + h / a)) = -(2 * H / (1 + h)) - -(2 * A / (1 + a)) := by
      have k1 : 2 * (H - A) * (a + h) * 0 = 0 := by ring
      rcases hθ.eq_or_lt with h' | h'
      · have ea : a = 1 := by rw [ha, ← h']; simp
        have eh : h = 1 := by rw [hh, ← h']; simp
        rw [ea, eh]; ring
      · have eA : A = (a ^ 2 - 1) / (2 * θ) := by rw [a2]; field_simp; ring
        have eH : H = (h ^ 2 - 1) / (2 * θ) := by rw [h2]; field_simp; ring
        rw [eA, eH]
        have : a + h ≠ 0 := by positivity
        field_simp; ring
    have e3 : θ * (1 / a) / (2 * (h / a)) = θ / (2 * h) := by field_simp
    rw [e1, e2, e3, exp_sub]
    have := exp_pos (-(2 * A / (1 + a)))
    rw [div_pow, div_pow, one_pow, inv_div]
    field_simp
  · rw [div_le_one (by have := s θ A hθ hA; linarith)]; exact s θ A hθ hA
  · have p : 0 < 1 + 2 * θ * A := by positivity
    rw [one_div, log_inv, neg_neg, log_sqrt p.le]
    have : 0 ≤ log (1 + 2 * θ * A) := log_nonneg (by have : 0 ≤ 2 * θ * A := by positivity
                                                     linarith)
    linarith
  · refine mul_le_of_le_one_right hθ ?_
    rw [div_le_one (by have := s θ A hθ hA; linarith)]; exact s θ A hθ hA

/-! ## The data -/

/-- The data with late entry by groups: a Weibull or an Exponential baseline with one cause. The atoms are the
units' exits. `scale` is the coordinate of the shape (none for an Exponential), and `lag m`, for a unit that
entered late, is the log of its exit age over its entry age. -/
structure Late (κ ι γ F : Type*) extends Data κ ι γ F where
  scale : Option κ
  same : ∀ f, shape f = scale
  lag : ι → Option ℝ
  lag_pos : ∀ m l, lag m = some l → 0 < l

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]

namespace Late

variable (d : Late κ ι γ F)

/-- The shape, and 1 for an Exponential. -/
def rate (φ : κ → ℝ) : ℝ := d.scale.elim 1 φ

/-- The parameters: the shape is above 0. -/
def region : Set (κ → ℝ) := {φ | 0 < d.rate φ}

/-- The cumulative hazard of a unit at its entry: `H (τ / x) ^ b`, and 0 without a late entry. -/
noncomputable def enter (φ : κ → ℝ) (m : ι) : ℝ := (d.lag m).elim 0 fun l => d.atom φ m * exp (-(l * d.rate φ))

/-- `A_g`: the sum of the cumulative hazards at the entries. -/
noncomputable def entries (φ : κ → ℝ) (g : γ) : ℝ := ∑ m with d.group m = g, d.enter φ m

/-- The log-likelihood with `entry_selects="groups"`. -/
noncomputable def lateLik (φ : κ → ℝ) (μ : Measure ℝ) : ℝ :=
  d.failures φ + ∑ g, (psi μ (d.count g) (d.hazard φ g) - psi μ 0 (d.entries φ g))

/-- How the shape moves along a direction: 0 for an Exponential. -/
def turn (v : κ → ℝ) : ℝ := d.scale.elim 0 v

/-- An entry atom along a direction, 0 for a unit without one or of another group. -/
def entryAtom (g : γ) (v : κ → ℝ) (m : ι) : ℝ :=
  if d.group m = g then (d.lag m).elim 0 fun l => d.y m ⬝ᵥ v - l * d.turn v else 0

/-- `α_g`: the larger of 0 and the largest of the entry atoms of the group. -/
noncomputable def alpha (g : γ) (v : κ → ℝ) : ℝ :=
  (Finset.univ : Finset (Option ι)).sup' ⟨none, Finset.mem_univ _⟩ fun m => m.elim 0 (d.entryAtom g v)

/-- The direction `v` *escapes*: no shape falls along it, in every group the largest exit atom is at most `α_g`,
and where the group has a failure that is at least 0 and the one of every failure. -/
def Escapes (v : κ → ℝ) : Prop :=
  v ≠ 0 ∧ 0 ≤ d.turn v ∧ (∀ m, d.y m ⬝ᵥ v ≤ d.alpha (d.group m) v) ∧
    ∀ f, 0 ≤ d.y (d.at f) ⬝ᵥ v ∧ ∀ m, d.group m = d.group (d.at f) → d.y m ⬝ᵥ v ≤ d.y (d.at f) ⬝ᵥ v

end Late

variable (d : Late κ ι γ F)

lemma alpha_nonneg (g : γ) (v : κ → ℝ) : 0 ≤ d.alpha g v :=
  Finset.le_sup' (fun m : Option ι => m.elim 0 (d.entryAtom g v)) (Finset.mem_univ none)

lemma le_alpha (v : κ → ℝ) (m : ι) : d.entryAtom (d.group m) v m ≤ d.alpha (d.group m) v :=
  Finset.le_sup' (fun m' : Option ι => m'.elim 0 (d.entryAtom (d.group m) v)) (Finset.mem_univ (some m))

lemma continuous_turn : Continuous d.turn := by
  unfold Late.turn; cases d.scale with
  | none => exact continuous_const
  | some k => exact continuous_apply k

lemma continuous_rate : Continuous d.rate := by
  unfold Late.rate; cases d.scale with
  | none => exact continuous_const
  | some k => exact continuous_apply k

lemma turn_smul (t : ℝ) (v : κ → ℝ) : d.turn (t • v) = t * d.turn v := by
  unfold Late.turn; cases d.scale <;> simp

lemma continuous_dot (a : κ → ℝ) : Continuous fun v : κ → ℝ => a ⬝ᵥ v := by
  unfold dotProduct; fun_prop

lemma continuous_entryAtom (g : γ) (m : ι) : Continuous fun v => d.entryAtom g v m := by
  unfold Late.entryAtom
  split_ifs
  · cases d.lag m with
    | none => exact continuous_const
    | some l => exact (continuous_dot _).sub (continuous_const.mul (continuous_turn d))
  · exact continuous_const

lemma continuous_alpha (g : γ) : Continuous (d.alpha g) := by
  unfold Late.alpha
  refine Continuous.finset_sup'_apply _ fun m _ => ?_
  cases m with
  | none => exact continuous_const
  | some m => exact continuous_entryAtom d g m

lemma entryAtom_smul (g : γ) (t : ℝ) (v : κ → ℝ) (m : ι) : d.entryAtom g (t • v) m = t * d.entryAtom g v m := by
  unfold Late.entryAtom
  split_ifs
  · cases d.lag m with
    | none => simp
    | some l => simp only [Option.elim_some, turn_smul, dotProduct_smul, smul_eq_mul]; ring
  · simp

lemma alpha_smul (g : γ) {t : ℝ} (ht : 0 < t) (v : κ → ℝ) : d.alpha g (t • v) = t * d.alpha g v := by
  have h (t : ℝ) (ht : 0 < t) (v : κ → ℝ) : d.alpha g (t • v) ≤ t * d.alpha g v := by
    refine Finset.sup'_le _ _ fun m _ => ?_
    have := Finset.le_sup' (fun m : Option ι => m.elim 0 (d.entryAtom g v)) (Finset.mem_univ m)
    refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left this ht.le)
    cases m with
    | none => simp
    | some m => simp [entryAtom_smul]
  refine le_antisymm (h t ht v) ?_
  have := h t⁻¹ (by positivity) (t • v)
  rw [smul_smul, inv_mul_cancel₀ ht.ne', one_smul] at this
  calc t * d.alpha g v ≤ t * (t⁻¹ * d.alpha g (t • v)) := by gcongr
    _ = _ := by field_simp

/-! ## How far a direction is from one that escapes -/

/-- 0 along the directions that escape only. -/
noncomputable def defect (v : κ → ℝ) : ℝ :=
  max (-d.turn v) 0 + ∑ m, max (d.y m ⬝ᵥ v - d.alpha (d.group m) v) 0 +
    ∑ f, (max (-(d.y (d.at f) ⬝ᵥ v)) 0 +
      ∑ m with d.group m = d.group (d.at f), max (d.y m ⬝ᵥ v - d.y (d.at f) ⬝ᵥ v) 0)

lemma continuous_defect : Continuous (defect d) := by
  unfold defect
  have h1 := continuous_turn d
  have h2 := fun m => continuous_dot (d.y m)
  have h3 := continuous_alpha d
  refine ((h1.neg.max continuous_const).add (continuous_finsetSum _ fun m _ => ((h2 m).sub (h3 _)).max continuous_const)).add
    (continuous_finsetSum _ fun f _ => ((h2 _).neg.max continuous_const).add
      (continuous_finsetSum _ fun m _ => ((h2 m).sub (h2 _)).max continuous_const))

lemma defect_smul {t : ℝ} (ht : 0 < t) (v : κ → ℝ) : defect d (t • v) = t * defect d v := by
  have k (x : ℝ) : max (t * x) 0 = t * max x 0 := by rw [mul_max_of_nonneg _ _ ht.le, mul_zero]
  unfold defect
  simp only [turn_smul, alpha_smul d _ ht, dotProduct_smul, smul_eq_mul, ← mul_sub, ← mul_neg, k, ← Finset.mul_sum,
    ← mul_add]

lemma defect_pos {v : κ → ℝ} (hv : v ≠ 0) (hn : ¬ d.Escapes v) : 0 < defect d v := by
  have n1 := le_max_right (-d.turn v) 0
  have n2 : ∀ m ∈ Finset.univ, 0 ≤ max (d.y m ⬝ᵥ v - d.alpha (d.group m) v) 0 := fun m _ => le_max_right _ _
  have n4 : ∀ f : F, ∀ m ∈ Finset.univ.filter (fun m => d.group m = d.group (d.at f)),
    0 ≤ max (d.y m ⬝ᵥ v - d.y (d.at f) ⬝ᵥ v) 0 := fun f m _ => le_max_right _ _
  have n3 : ∀ f ∈ Finset.univ, 0 ≤ max (-(d.y (d.at f) ⬝ᵥ v)) 0 +
      ∑ m with d.group m = d.group (d.at f), max (d.y m ⬝ᵥ v - d.y (d.at f) ⬝ᵥ v) 0 := fun f _ =>
    add_nonneg (le_max_right _ _) (Finset.sum_nonneg (n4 f))
  by_contra h
  apply hn
  have e : defect d v = 0 := le_antisymm (not_lt.mp h) (by
    unfold defect
    exact add_nonneg (add_nonneg n1 (Finset.sum_nonneg n2)) (Finset.sum_nonneg n3))
  unfold defect at e
  have s2 := Finset.sum_nonneg n2
  have s3 := Finset.sum_nonneg n3
  have z1 : max (-d.turn v) 0 = 0 := by linarith
  have z2 := (Finset.sum_eq_zero_iff_of_nonneg n2).mp (by linarith)
  have z3 := (Finset.sum_eq_zero_iff_of_nonneg n3).mp (by linarith)
  refine ⟨hv, by linarith [le_max_left (-d.turn v) 0], fun m => ?_, fun f => ?_⟩
  · have := z2 m (Finset.mem_univ m)
    linarith [le_max_left (d.y m ⬝ᵥ v - d.alpha (d.group m) v) 0]
  · have h1 := z3 f (Finset.mem_univ f)
    have h2 := le_max_right (-(d.y (d.at f) ⬝ᵥ v)) 0
    have h3 := Finset.sum_nonneg (n4 f)
    refine ⟨by linarith [le_max_left (-(d.y (d.at f) ⬝ᵥ v)) 0], fun m hm => ?_⟩
    have := (Finset.sum_eq_zero_iff_of_nonneg (n4 f)).mp (by linarith) m (by simp [hm])
    linarith [le_max_left (d.y m ⬝ᵥ v - d.y (d.at f) ⬝ᵥ v) 0]

/-- Where no direction escapes the defect grows with the length. -/
lemma defect_grows (hn : ∀ v, ¬ d.Escapes v) : ∃ η, 0 < η ∧ ∀ v, η * ‖v‖ ≤ defect d v := by
  have at0 : defect d 0 = 0 := by
    have := defect_smul d (t := 2) two_pos (0 : κ → ℝ)
    rw [smul_zero] at this; linarith
  rcases subsingleton_or_nontrivial (κ → ℝ) with h | h
  · exact ⟨1, one_pos, fun v => by rw [Subsingleton.elim v 0, at0, norm_zero, mul_zero]⟩
  obtain ⟨v₀, h₀, hmin⟩ := (isCompact_sphere (0 : κ → ℝ) 1).exists_isMinOn
    (NormedSpace.sphere_nonempty.mpr zero_le_one) (continuous_defect d).continuousOn
  have hv₀ : v₀ ≠ 0 := by rintro rfl; simp at h₀
  refine ⟨defect d v₀, defect_pos d hv₀ (hn v₀), fun v => ?_⟩
  rcases eq_or_ne v 0 with rfl | hv
  · rw [at0, norm_zero, mul_zero]
  · have p := norm_pos_iff.mpr hv
    have h1 : defect d v₀ ≤ defect d (‖v‖⁻¹ • v) := hmin (by simp [norm_smul, p.ne'])
    rw [defect_smul d (by positivity)] at h1
    rw [inv_mul_eq_div, le_div_iff₀ p] at h1
    exact h1

#print axioms gamma_shifts
#print axioms invGauss_shifts

end Surpyval.FrailtyLate
