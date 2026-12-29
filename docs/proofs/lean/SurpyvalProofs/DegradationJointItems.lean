/-
Bounds from above of the items of a joint model, for Theorem 20 of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointMarginal

set_option linter.unusedSectionVars false

namespace Surpyval.DegradationJointItems

open MeasureTheory ProbabilityTheory Set Matrix WithLp
open scoped ENNReal NNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife
open Surpyval.DegradationJointChances Surpyval.DegradationJointNoise
open Surpyval.DegradationJointDensity Surpyval.DegradationJointMarginal

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ] [Fintype ο] [Fintype μ] [DecidableEq μ]

/-! ### The numbers of the proof -/

/-- What is left of a reading, in standard deviations of its noise. -/
noncomputable def left (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο)
    (θ : ι → ℝ) (r : Fin i.n) : ℝ :=
  ((i.reading r).value - ((i.reading r).own ⬝ᵥ θ + (i.reading r).shared ⬝ᵥ p.shared))
    / p.noise (i.reading r).marker

/-- The sum of their squares. -/
noncomputable def squares (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο)
    (θ : ι → ℝ) : ℝ := ∑ r, left p i θ r ^ 2

/-- The product of the inverse noises of an item's readings. -/
noncomputable def inverses (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο) : ℝ :=
  ∏ r, (p.noise (i.reading r).marker)⁻¹

/-- The sum of the noises. -/
noncomputable def noises (p : JointParameters ι κ μ ρ Λ ζ ο) : ℝ := ∑ l, p.noise l

/-- The common parameters in units of their markers' noise. -/
noncomputable def sharedSize (ofs : κ → μ) (p : JointParameters ι κ μ ρ Λ ζ ο) : ℝ :=
  ∑ j, |p.shared j| / p.noise (ofs j)

/-- 1 and the variances of the varying parameters in units of their markers' noise. -/
noncomputable def spread (own : ι → μ) (p : JointParameters ι κ μ ρ Λ ζ ο) : ℝ :=
  1 + ∑ j, p.cov j j / p.noise (own j) ^ 2

/-- How far the item's mean is from the centre `c`, in units of the noise and the spread. -/
noncomputable def offCentre (own : ι → μ) (p : JointParameters ι κ μ ρ Λ ζ ο)
    (i : JointItem ι κ μ ρ Λ ζ ο) (c : ι → ℝ) : ℝ :=
  (∑ j, |((p.mean *ᵥ i.who) j - c j) / p.noise (own j)|) / Real.sqrt (spread own p)

section Facts

variable {p : JointParameters ι κ μ ρ Λ ζ ο} {own : ι → μ} {ofs : κ → μ}

theorem squares_nonneg (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο)
    (θ : ι → ℝ) : 0 ≤ squares p i θ := Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem inverses_pos (hp : p.Valid) (i : JointItem ι κ μ ρ Λ ζ ο) : 0 < inverses p i :=
  Finset.prod_pos fun _ _ => inv_pos.2 (hp.noise _)

theorem noises_nonneg (hp : p.Valid) : 0 ≤ noises p := Finset.sum_nonneg fun l _ => (hp.noise l).le

theorem noise_le (hp : p.Valid) (l : μ) : p.noise l ≤ noises p :=
  Finset.single_le_sum (f := p.noise) (fun l _ => (hp.noise l).le) (Finset.mem_univ l)

theorem sharedSize_nonneg (hp : p.Valid) : 0 ≤ sharedSize ofs p :=
  Finset.sum_nonneg fun _ _ => div_nonneg (abs_nonneg _) (hp.noise _).le

theorem cov_nonneg (hp : p.Valid) (j : ι) : 0 ≤ p.cov j j := hp.cov.diag_nonneg

theorem one_le_spread (hp : p.Valid) : 1 ≤ spread own p :=
  le_add_of_nonneg_right (Finset.sum_nonneg fun j _ =>
    div_nonneg (cov_nonneg hp j) (sq_nonneg _))

theorem cov_le_spread (hp : p.Valid) (j : ι) :
    p.cov j j / p.noise (own j) ^ 2 ≤ spread own p := by
  have := Finset.single_le_sum (f := fun j => p.cov j j / p.noise (own j) ^ 2)
    (fun j _ => div_nonneg (cov_nonneg hp j) (sq_nonneg _)) (Finset.mem_univ j)
  simp only [spread]; linarith

theorem offCentre_nonneg (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο)
    (c : ι → ℝ) : 0 ≤ offCentre own p i c :=
  div_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (Real.sqrt_nonneg _)

theorem shared_le (hp : p.Valid) : ‖p.shared‖ ≤ noises p * sharedSize ofs p := by
  refine (pi_norm_le_iff_of_nonneg (mul_nonneg (noises_nonneg hp) (sharedSize_nonneg hp))).2
    fun j => ?_
  have h1 := hp.noise (ofs j)
  have h2 : |p.shared j| / p.noise (ofs j) ≤ sharedSize ofs p :=
    Finset.single_le_sum (f := fun j => |p.shared j| / p.noise (ofs j))
      (fun _ _ => div_nonneg (abs_nonneg _) (hp.noise _).le) (Finset.mem_univ j)
  calc ‖p.shared j‖ = p.noise (ofs j) * (|p.shared j| / p.noise (ofs j)) := by
        rw [Real.norm_eq_abs]; field_simp
    _ ≤ _ := mul_le_mul (noise_le hp _) h2 (by positivity) (noises_nonneg hp)

/-- The readings' density by the squares. -/
theorem readings_le (hp : p.Valid) (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) :
    jointReadings p i θ ≤ inverses p i * Real.exp (-(squares p i θ / 2)) := by
  have h1 : inverses p i * Real.exp (-(squares p i θ / 2))
      = ∏ r, ((p.noise (i.reading r).marker)⁻¹ * Real.exp (-(left p i θ r ^ 2 / 2))) := by
    rw [Finset.prod_mul_distrib, ← Real.exp_sum]
    congr 2
    rw [squares, Finset.sum_div, Finset.sum_neg_distrib]
  rw [h1]
  refine Finset.prod_le_prod₀ (fun r _ => gaussianPDFReal_nonneg _ _ _) fun r _ => ?_
  have hs := hp.noise (i.reading r).marker
  rw [pdf_eq_bell hs, div_eq_mul_inv, mul_comm]
  gcongr
  simp only [bell, gaussianPDFReal, sub_zero, NNReal.coe_one, mul_one]
  have h2 : (Real.sqrt (2 * Real.pi))⁻¹ ≤ 1 := by
    refine inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 ?_)
    nlinarith [Real.two_le_pi]
  calc _ ≤ 1 * Real.exp (-(((i.reading r).value - ((i.reading r).own ⬝ᵥ θ
          + (i.reading r).shared ⬝ᵥ p.shared)) / p.noise (i.reading r).marker) ^ 2 / 2) := by
        gcongr
    _ = _ := by rw [one_mul, left]; congr 1; ring

/-- The least value of the squares over the item's own paths. -/
noncomputable def least (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο) : ℝ :=
  ⨅ θ, squares p i θ

theorem least_le (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) :
    least p i ≤ squares p i θ :=
  ciInf_le ⟨0, by rintro _ ⟨θ, rfl⟩; exact squares_nonneg p i θ⟩ θ

theorem readings_le' (hp : p.Valid) (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) :
    jointReadings p i θ
      ≤ inverses p i * Real.exp (-(least p i / 4)) * Real.exp (-(squares p i θ / 4)) := by
  refine (readings_le hp i θ).trans ?_
  rw [mul_assoc, ← Real.exp_add]
  have h1 := least_le p i θ
  have h2 := (inverses_pos hp i).le
  gcongr
  linarith

end Facts

/-! ### The readings together hold the noise and the common parameters -/

/-- The readings of marker `l`, with each item's own path at its best, determine the common
parameters of `l`. -/
def FixesShared {I : Type*} (d : I → JointItem ι κ μ ρ Λ ζ ο) (ofs : κ → μ) (l : μ) : Prop :=
  ∀ (θ : I → ι → ℝ) (C : κ → ℝ),
    (∀ i r, ((d i).reading r).marker = l →
      ((d i).reading r).own ⬝ᵥ θ i + ((d i).reading r).shared ⬝ᵥ C = 0) →
    ∀ j, ofs j = l → C j = 0

/-- The readings of marker `l` do not all lie on paths of the model with one and the same `C`: their
sum of squares at its least is above 0. -/
def Noisy {I : Type*} (d : I → JointItem ι κ μ ρ Λ ζ ο) (l : μ) : Prop :=
  ¬ ∃ (θ : I → ι → ℝ) (C : κ → ℝ), ∀ i r, ((d i).reading r).marker = l →
    ((d i).reading r).value = ((d i).reading r).own ⬝ᵥ θ i + ((d i).reading r).shared ⬝ᵥ C

theorem marker_holds {I : Type*} [Fintype I] (d : I → JointItem ι κ μ ρ Λ ζ ο) (ofs : κ → μ) (l : μ)
    (h1 : FixesShared d ofs l) (h2 : Noisy d l) :
    ∃ G : ℝ, 0 < G ∧ ∀ (θ : I → ι → ℝ) (C : κ → ℝ),
      1 + ∑ j, (if ofs j = l then C j ^ 2 else 0)
        ≤ G * ∑ i, ∑ r, (if ((d i).reading r).marker = l then
          (((d i).reading r).value - (((d i).reading r).own ⬝ᵥ θ i
            + ((d i).reading r).shared ⬝ᵥ C)) ^ 2 else 0) := by
  classical
  let V := (I → ι → ℝ) × (κ → ℝ) × ℝ
  let J := Σ i, Fin (d i).n
  let T : V →ₗ[ℝ] (J → ℝ) :=
    { toFun := fun v q => if ((d q.1).reading q.2).marker = l then
        v.2.2 * ((d q.1).reading q.2).value - (((d q.1).reading q.2).own ⬝ᵥ v.1 q.1
          + ((d q.1).reading q.2).shared ⬝ᵥ v.2.1) else 0
      map_add' := fun a b => by
        funext q
        change (if ((d q.1).reading q.2).marker = l then
          (a.2.2 + b.2.2) * ((d q.1).reading q.2).value - (((d q.1).reading q.2).own ⬝ᵥ
            (a.1 q.1 + b.1 q.1) + ((d q.1).reading q.2).shared ⬝ᵥ (a.2.1 + b.2.1)) else 0)
          = (if _ then _ else 0) + if _ then _ else 0
        simp only [dotProduct_add]
        split_ifs <;> ring
      map_smul' := fun c a => by
        funext q
        change (if ((d q.1).reading q.2).marker = l then
          (c * a.2.2) * ((d q.1).reading q.2).value - (((d q.1).reading q.2).own ⬝ᵥ
            (c • a.1 q.1) + ((d q.1).reading q.2).shared ⬝ᵥ (c • a.2.1)) else 0)
          = c * if _ then _ else 0
        simp only [dotProduct_smul, smul_eq_mul]
        split_ifs <;> ring }
  have hT : ∀ v q, T v q = if ((d q.1).reading q.2).marker = l then
        v.2.2 * ((d q.1).reading q.2).value - (((d q.1).reading q.2).own ⬝ᵥ v.1 q.1
          + ((d q.1).reading q.2).shared ⬝ᵥ v.2.1) else 0 := fun _ _ => rfl
  let f₀ : V →ₗ[ℝ] ℝ := (LinearMap.snd ℝ _ _).comp (LinearMap.snd ℝ _ _)
  have hk0 : ∀ v, T v = 0 → v.2.2 = 0 := fun v hv => by
    by_contra hs
    refine h2 ⟨fun i => (v.2.2)⁻¹ • v.1 i, (v.2.2)⁻¹ • v.2.1, fun i r hr => ?_⟩
    have := congrFun hv ⟨i, r⟩
    rw [hT] at this
    simp only [hr, ite_true, Pi.zero_apply] at this
    rw [dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_add,
      ← sub_eq_zero.1 this]
    field_simp
  obtain ⟨G₀, hG₀, hf₀⟩ := combination_sq T f₀ hk0
  have hj : ∀ j, ∃ G : ℝ, 0 ≤ G ∧ ∀ v : V,
      (if ofs j = l then v.2.1 j ^ 2 else 0) ≤ G * ∑ q, T v q ^ 2 := by
    intro j
    by_cases hj : ofs j = l
    · let f : V →ₗ[ℝ] ℝ := (LinearMap.proj j).comp ((LinearMap.fst ℝ _ _).comp (LinearMap.snd ℝ _ _))
      obtain ⟨G, hG, hf⟩ := combination_sq T f fun v hv => by
        have hs := hk0 v hv
        refine h1 v.1 v.2.1 (fun i r hr => ?_) j hj
        have := congrFun hv ⟨i, r⟩
        rw [hT] at this
        simp only [hr, ite_true, Pi.zero_apply, hs, zero_mul, zero_sub, neg_eq_zero] at this
        exact this
      exact ⟨G, hG, fun v => by
        have e : f v = v.2.1 j := rfl
        rw [ite_eq_left hj, ← e]; exact hf v⟩
    · exact ⟨0, le_rfl, fun v => by simp [hj]⟩
  choose G hG hle using hj
  refine ⟨G₀ + ∑ j, G j + 1, by have := Finset.sum_nonneg fun j (_ : j ∈ Finset.univ) => hG j
                                linarith, fun θ C => ?_⟩
  let v : V := (θ, C, 1)
  have e1 : ∑ i, ∑ r, (if ((d i).reading r).marker = l then
          (((d i).reading r).value - (((d i).reading r).own ⬝ᵥ θ i
            + ((d i).reading r).shared ⬝ᵥ C)) ^ 2 else 0) = ∑ q, T v q ^ 2 := by
    rw [Fintype.sum_sigma]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun r _ => ?_
    rw [hT]
    simp only [v, one_mul]
    split_ifs <;> simp
  have e2 : 0 ≤ ∑ q, T v q ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have e3 : (1 : ℝ) ≤ G₀ * ∑ q, T v q ^ 2 := by
    have e : f₀ v = 1 := rfl
    have := hf₀ v
    rwa [e, one_pow] at this
  have e4 : ∑ j, (if ofs j = l then C j ^ 2 else 0) ≤ (∑ j, G j) * ∑ q, T v q ^ 2 := by
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ => hle j v
  rw [e1]
  nlinarith

/-- All items' least squares together. -/
theorem least_ge {I : Type*} [Fintype I] (d : I → JointItem ι κ μ ρ Λ ζ ο) (ofs : κ → μ)
    (h1 : ∀ l, FixesShared d ofs l) (h2 : ∀ l, Noisy d l) :
    ∃ a : ℝ, 0 < a ∧ ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid →
      a * (∑ l, (p.noise l)⁻¹ ^ 2 + sharedSize ofs p ^ 2) ≤ ∑ i, least p (d i) := by
  choose G hG hle using fun l => marker_holds d ofs l (h1 l) (h2 l)
  let S := 1 + ∑ l, G l
  have hGS : ∀ l, G l ≤ S := fun l => by
    have := Finset.single_le_sum (f := G) (fun l _ => (hG l).le) (Finset.mem_univ l)
    simp only [S]; linarith
  have hS : 0 < S := by
    have := Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) => (hG l).le
    simp only [S]; linarith
  refine ⟨(S * (1 + Fintype.card κ))⁻¹, by positivity, fun p hp => le_sum_iInf fun θ => ?_⟩
  -- the squares by marker
  let Q : μ → ℝ := fun l => ∑ i, ∑ r, (if ((d i).reading r).marker = l then
    (((d i).reading r).value - (((d i).reading r).own ⬝ᵥ θ i
      + ((d i).reading r).shared ⬝ᵥ p.shared)) ^ 2 else 0)
  have e1 : ∑ i, squares p (d i) (θ i) = ∑ l, (p.noise l)⁻¹ ^ 2 * Q l := by
    simp only [Q, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => ?_
    simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true, left]
    rw [div_pow, div_eq_mul_inv, inv_pow]; ring
  have e2 : ∑ l, (p.noise l)⁻¹ ^ 2 + ∑ j, (|p.shared j| / p.noise (ofs j)) ^ 2
      ≤ S * ∑ l, (p.noise l)⁻¹ ^ 2 * Q l := by
    have e3 : ∑ j, (|p.shared j| / p.noise (ofs j)) ^ 2
        = ∑ l, (p.noise l)⁻¹ ^ 2 * ∑ j, (if ofs j = l then p.shared j ^ 2 else 0) := by
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun j _ => ?_
      simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
      rw [div_pow, sq_abs, div_eq_mul_inv, inv_pow]; ring
    rw [e3, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_le_sum fun l _ => ?_
    have h3 := hle l θ p.shared
    have h4 : 0 ≤ Q l := Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun r _ => by
      split_ifs <;> positivity
    calc _ = (p.noise l)⁻¹ ^ 2 * (1 + ∑ j, (if ofs j = l then p.shared j ^ 2 else 0)) := by ring
      _ ≤ (p.noise l)⁻¹ ^ 2 * (S * Q l) := by
          gcongr
          exact h3.trans (mul_le_mul_of_nonneg_right (hGS l) h4)
      _ = _ := by ring
  have e4 : sharedSize ofs p ^ 2
      ≤ Fintype.card κ * ∑ j, (|p.shared j| / p.noise (ofs j)) ^ 2 := by
    have := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : κ => (1 : ℝ))
      (fun j => |p.shared j| / p.noise (ofs j))
    simpa [sharedSize] using this
  rw [e1, inv_mul_le_iff₀ (by positivity)]
  have h5 : 0 ≤ ∑ l, (p.noise l)⁻¹ ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have h6 : 0 ≤ ∑ j, (|p.shared j| / p.noise (ofs j)) ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have h7 : (0 : ℝ) ≤ Fintype.card κ := Nat.cast_nonneg _
  calc ∑ l, (p.noise l)⁻¹ ^ 2 + sharedSize ofs p ^ 2
      ≤ (1 + Fintype.card κ) * (∑ l, (p.noise l)⁻¹ ^ 2
          + ∑ j, (|p.shared j| / p.noise (ofs j)) ^ 2) := by nlinarith
    _ ≤ (1 + Fintype.card κ) * (S * ∑ l, (p.noise l)⁻¹ ^ 2 * Q l) := by gcongr
    _ = _ := by ring

/-! ### An item whose readings determine its path -/

/-- The item's readings of every marker determine its varying parameters of that marker. -/
def Determined (own : ι → μ) (i : JointItem ι κ μ ρ Λ ζ ο) : Prop :=
  ∀ (j : ι) (θ : ι → ℝ), (∀ r, (i.reading r).marker = own j → (i.reading r).own ⬝ᵥ θ = 0) → θ j = 0

theorem centre_exists (own : ι → μ) {i : JointItem ι κ μ ρ Λ ζ ο} (h : Determined own i) :
    ∃ (G c₀ : ℝ) (c : (κ → ℝ) → ι → ℝ), 0 < G ∧ 0 ≤ c₀ ∧ (∀ C, ‖c C‖ ≤ c₀ * (1 + ‖C‖)) ∧
      ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → ∀ θ j,
        ((θ j - c p.shared j) / p.noise (own j)) ^ 2 ≤ G * squares p i θ := by
  classical
  have hj : ∀ j, ∃ g : Fin i.n → ℝ, ∀ θ : ι → ℝ,
      θ j = ∑ r, g r * (if (i.reading r).marker = own j then (i.reading r).own ⬝ᵥ θ else 0) := by
    intro j
    let T : (ι → ℝ) →ₗ[ℝ] (Fin i.n → ℝ) :=
      { toFun := fun θ r => if (i.reading r).marker = own j then (i.reading r).own ⬝ᵥ θ else 0
        map_add' := fun a b => by
          funext r; simp only [dotProduct_add, Pi.add_apply]; split_ifs <;> simp
        map_smul' := fun c a => by
          funext r
          simp only [dotProduct_smul, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
          split_ifs <;> simp }
    exact combination T (LinearMap.proj j) fun θ hθ => h j θ fun r hr => by
      have := congrFun hθ r
      simpa [T, hr] using this
  choose g hg using hj
  let c : (κ → ℝ) → ι → ℝ := fun C j => ∑ r, g j r * (if (i.reading r).marker = own j then
    (i.reading r).value - (i.reading r).shared ⬝ᵥ C else 0)
  let G := 1 + ∑ j, ∑ r, g j r ^ 2
  have hGj : ∀ j, ∑ r, g j r ^ 2 ≤ G := fun j => by
    have := Finset.single_le_sum (f := fun j => ∑ r, g j r ^ 2)
      (fun j _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ j)
    simp only [G]; linarith
  have hG : 0 < G := by
    have := Finset.sum_nonneg fun j (_ : j ∈ Finset.univ) =>
      Finset.sum_nonneg fun r (_ : r ∈ Finset.univ) => sq_nonneg (g j r)
    simp only [G]; linarith
  let c₀ := ∑ j, ∑ r, |g j r| * (|(i.reading r).value| + ∑ a, |(i.reading r).shared a|)
  have hc₀ : 0 ≤ c₀ := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => by positivity
  refine ⟨G, c₀, c, hG, hc₀, fun C => ?_, fun p hp θ j => ?_⟩
  · refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    calc ‖c C j‖ ≤ ∑ r, |g j r| * (|(i.reading r).value| + ∑ a, |(i.reading r).shared a|)
          * (1 + ‖C‖) := by
          refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun r _ => ?_)
          rw [norm_mul, Real.norm_eq_abs, mul_assoc]
          refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
          have h1 : |(i.reading r).shared ⬝ᵥ C| ≤ ‖C‖ * ∑ a, |(i.reading r).shared a| := by
            rw [dotProduct_comm]; exact dot_le fun a => norm_le_pi_norm C a
          have h2 : 0 ≤ ∑ a, |(i.reading r).shared a| := Finset.sum_nonneg fun _ _ => abs_nonneg _
          have h3 := norm_nonneg C
          have h4 := abs_nonneg (i.reading r).value
          split_ifs
          · rw [Real.norm_eq_abs]
            refine (abs_sub _ _).trans ?_
            nlinarith
          · rw [norm_zero]; positivity
      _ = (∑ r, |g j r| * (|(i.reading r).value| + ∑ a, |(i.reading r).shared a|))
          * (1 + ‖C‖) := by rw [Finset.sum_mul]
      _ ≤ _ := by
          gcongr
          exact Finset.single_le_sum (f := fun j => ∑ r, |g j r| * (|(i.reading r).value|
            + ∑ a, |(i.reading r).shared a|))
            (fun j _ => Finset.sum_nonneg fun _ _ => by positivity) (Finset.mem_univ j)
  · have hs := hp.noise (own j)
    have e1 : (θ j - c p.shared j) / p.noise (own j)
        = ∑ r, g j r * (if (i.reading r).marker = own j then -left p i θ r else 0) := by
      have h1 : θ j - c p.shared j = ∑ r, g j r * (if (i.reading r).marker = own j then
          -((i.reading r).value - ((i.reading r).own ⬝ᵥ θ + (i.reading r).shared ⬝ᵥ p.shared))
            else 0) := by
        rw [hg j θ, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun r _ => ?_
        split_ifs <;> ring
      rw [h1, Finset.sum_div]
      refine Finset.sum_congr rfl fun r _ => ?_
      split_ifs with hr
      · rw [left, hr]; ring
      · simp
    rw [e1]
    refine (Finset.sum_mul_sq_le_sq_mul_sq _ _ _).trans ?_
    refine mul_le_mul (hGj j) ?_ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hG.le
    refine Finset.sum_le_sum fun r _ => ?_
    split_ifs
    · rw [neg_sq]
    · rw [zero_pow two_ne_zero]; exact sq_nonneg _

end Surpyval.DegradationJointItems
