import SurpyvalProofs.CoxSamples
import SurpyvalProofs.CoxCeiling

/-!
# `CoxAalen` where the additive covariates make groups

`docs/proofs/other_measures.rst`, Theorem 22: the equations for the multiplicative coefficients are the slope of the log partial
likelihood of a Cox model stratified by the groups, with Breslow's rule for ties. The rows are those of `CoxRows.lean`, with the group
for the stratum.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxRows Surpyval.CoxSamples

namespace Surpyval.OtherMeasuresCoxGroups

variable {ι σ : Type*} [Fintype ι] [DecidableEq ι] {p q : ℕ} {r : Rows ι σ p}

/-- The functions of the unit that are a constant plus a mix of the additive covariates `x`. -/
def Mixes (x : ι → Fin q → ℝ) : Submodule ℝ (ι → ℝ) :=
  Submodule.span ℝ (insert (fun _ => 1) (range fun c : Fin q => fun i => x i c))

/-- "Together with a constant they span every function of the group." -/
def MakeGroups (group : ι → σ) (x : ι → Fin q → ℝ) : Prop :=
  ∀ h : ι → ℝ, h ∈ Mixes x ↔ ∀ i j, group i = group j → h i = h j

open Classical in
/-- all units at risk at the age `t`, of every group -/
noncomputable def atRiskAt (r : Rows ι σ p) (t : ℝ) : Finset ι := Finset.univ.filter fun i => r.start i < t ∧ t ≤ r.age i

/-- `W = n e^(β' Z)` -/
noncomputable def W (r : Rows ι σ p) (w : ι → ℝ) (b : Fin p → ℝ) (i : ι) : ℝ := w i * exp (r.z i ⬝ᵥ b)

/-- `f` is the least-squares fit of `v` at the age `t` on the additive covariates and the constant, with the weights `W`. -/
def IsFit (r : Rows ι σ p) (w : ι → ℝ) (b : Fin p → ℝ) (x : ι → Fin q → ℝ) (t : ℝ) (v f : ι → ℝ) : Prop :=
  f ∈ Mixes x ∧ ∀ h ∈ Mixes x, ∑ i ∈ atRiskAt r t, W r w b i * (v i - f i) ^ 2 ≤ ∑ i ∈ atRiskAt r t, W r w b i * (v i - h i) ^ 2

omit [Fintype ι] [DecidableEq ι] in
/-- What is left by a least-squares fit is at right angles to everything that it could use. -/
lemma left_over {S : Finset ι} {k v f h : ι → ℝ} {V : Submodule ℝ (ι → ℝ)} (hf : f ∈ V) (hh : h ∈ V)
    (hmin : ∀ h ∈ V, ∑ i ∈ S, k i * (v i - f i) ^ 2 ≤ ∑ i ∈ S, k i * (v i - h i) ^ 2) : ∑ i ∈ S, k i * (v i - f i) * h i = 0 := by
  set A := ∑ i ∈ S, k i * (v i - f i) * h i
  set B := ∑ i ∈ S, k i * h i ^ 2
  have h1 : ∀ s : ℝ, 0 ≤ s ^ 2 * B - 2 * s * A := fun s => by
    have h2 := hmin (f + s • h) (V.add_mem hf (V.smul_mem s hh))
    have h3 : ∑ i ∈ S, k i * (v i - (f + s • h) i) ^ 2 = ∑ i ∈ S, k i * (v i - f i) ^ 2 + (s ^ 2 * B - 2 * s * A) := by
      simp only [A, B, Finset.mul_sum]
      rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring
    linarith
  by_contra hA
  have hB : 0 ≤ B := by have := h1 1; have := h1 (-1); linarith
  have h4 := h1 (A / (B + 1))
  have h5 : (A / (B + 1)) ^ 2 * B - 2 * (A / (B + 1)) * A = -(A ^ 2 * (B + 2)) / (B + 1) ^ 2 := by field_simp; ring
  rw [h5] at h4
  have h6 : 0 < A ^ 2 := by positivity
  have h7 : -(A ^ 2 * (B + 2)) / (B + 1) ^ 2 < 0 := div_neg_of_neg_of_pos (by nlinarith) (by positivity)
  linarith

/-- "So `Z̃_i` is the mean of `Z` with the weights `W` over the units at risk in the group of `i`." -/
theorem groups_fit_is_mean {w : ι → ℝ} (hw : ∀ i, 0 < w i) {b : Fin p → ℝ} {x : ι → Fin q → ℝ} (hx : MakeGroups r.stratum x)
    {t : ℝ} {v f : ι → ℝ} (hf : IsFit r w b x t v f) {i : ι} (hi : i ∈ atRiskAt r t) :
    f i = (∑ k ∈ r.atRisk (r.stratum i, t), W r w b k * v k) / ∑ k ∈ r.atRisk (r.stratum i, t), W r w b k := by
  classical
  have hsub : r.atRisk (r.stratum i, t) = (atRiskAt r t).filter fun k => r.stratum k = r.stratum i := by
    ext k; simp [Rows.atRisk, atRiskAt, and_assoc, and_comm]
  have hmem : i ∈ r.atRisk (r.stratum i, t) := by rw [hsub]; exact Finset.mem_filter.mpr ⟨hi, rfl⟩
  have hpos : 0 < ∑ k ∈ r.atRisk (r.stratum i, t), W r w b k :=
    Finset.sum_pos (fun k _ => mul_pos (hw k) (exp_pos _)) ⟨i, hmem⟩
  have hflat := (hx f).mp hf.1
  have h1 := left_over (h := fun k => if r.stratum k = r.stratum i then (1 : ℝ) else 0) hf.1
    ((hx _).mpr fun a c hac => by simp only [hac]) hf.2
  simp only [mul_ite, mul_one, mul_zero] at h1
  rw [← Finset.sum_filter, ← hsub] at h1
  rw [eq_div_iff hpos.ne', Finset.mul_sum]
  have h2 : ∑ k ∈ r.atRisk (r.stratum i, t), W r w b k * (v k - f k) =
      ∑ k ∈ r.atRisk (r.stratum i, t), W r w b k * v k - ∑ k ∈ r.atRisk (r.stratum i, t), f i * W r w b k := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k hk => ?_
    rw [hsub] at hk
    rw [hflat k i (Finset.mem_filter.mp hk).2]; ring
  linarith

open Classical in
/-- The equations of `CoxAalen` for the multiplicative coefficients: over the failures the covariates less their fitted values at that age,
`fit t c` for the covariate `c`. -/
noncomputable def aalenEquation (r : Rows ι σ p) (w : ι → ℝ) (fit : ℝ → Fin p → ι → ℝ) (c : Fin p) : ℝ :=
  ∑ i with r.failed i, w i * (r.z i c - fit (r.age i) c i)

/-- **Theorem 22** of other_measures.rst: if the additive covariates only divide the units into groups, the equations are the slope of the
log partial likelihood stratified by the groups, with Breslow's rule for ties: they are `equation`, and along any `d` the likelihood has
the slope `d` times them. -/
theorem groups_equation {w : ι → ℝ} (hw : ∀ i, 0 < w i) {b : Fin p → ℝ} {x : ι → Fin q → ℝ} (hx : MakeGroups r.stratum x)
    {fit : ℝ → Fin p → ι → ℝ} (hfit : ∀ t c, IsFit r w b x t (fun i => r.z i c) (fit t c)) :
    (∀ c, aalenEquation r w fit c = equation r w b c) ∧
    ∀ d, HasDerivAt (fun t : ℝ => r.logLik .breslow w (b + t • d)) (∑ c, d c * aalenEquation r w fit c) 0 := by
  classical
  have h1 : ∀ c, aalenEquation r w fit c = equation r w b c := fun c => by
    -- each failure is in the event of its own group and age
    let key : ι → σ × ℝ := fun i => (r.stratum i, r.age i)
    have hmaps : ∀ i ∈ Finset.univ.filter r.failed, key i ∈ r.events := fun i hi =>
      (Rows.mem_events r).mpr ⟨i, (Finset.mem_filter.mp hi).2, rfl⟩
    rw [aalenEquation, ← Finset.sum_fiberwise_of_maps_to hmaps, equation, ← Finset.sum_coe_sort]
    refine Finset.sum_congr rfl fun g _ => ?_
    have hD : ((Finset.univ.filter r.failed).filter fun i => key i = g.1) = (r.event g).D := by
      ext i
      rw [Rows.mem_D, Finset.mem_filter, Finset.mem_filter]
      simp only [Finset.mem_univ, true_and, key, Prod.ext_iff]
      tauto
    rw [hD]
    refine Finset.sum_congr rfl fun i hi => ?_
    have h2 := Rows.mem_D.mp hi
    have hrisk : i ∈ atRiskAt r (r.age i) := by simp [atRiskAt, r.legal i]
    have hg : (r.stratum i, r.age i) = g.1 := Prod.ext h2.1 h2.2.2
    rw [groups_fit_is_mean hw hx (hfit _ c) hrisk, hg, Rows.event_R]; rfl
  refine ⟨h1, fun d => ?_⟩
  simp only [h1]; exact slope_eq hw b d

/-- After Theorem 22 of other_measures.rst: "one peak at most". The equations hold exactly at a best answer of that likelihood; there is a root
exactly if every direction that never falls is level, and one root exactly if only 0 is level as well. -/
theorem groups_root {w : ι → ℝ} (hw : ∀ i, 0 < w i) {x : ι → Fin q → ℝ} (hx : MakeGroups r.stratum x)
    {fit : (Fin p → ℝ) → ℝ → Fin p → ι → ℝ} (hfit : ∀ b t c, IsFit r w b x t (fun i => r.z i c) (fit b t c)) :
    (∀ b, (∀ c, aalenEquation r w (fit b) c = 0) ↔ Best (r.logLik .breslow w) b) ∧
    ((∃ b, ∀ c, aalenEquation r w (fit b) c = 0) ↔ ∀ d, NeverFalls .breslow r.event r.z d → Level .breslow r.event r.z d) ∧
    ((∃! b, ∀ c, aalenEquation r w (fit b) c = 0) ↔ (∀ d, NeverFalls .breslow r.event r.z d → Level .breslow r.event r.z d) ∧
      ∀ d, Level .breslow r.event r.z d → d = 0) := by
  have h1 : ∀ b c, aalenEquation r w (fit b) c = equation r w b c := fun b => (groups_equation hw hx (hfit b)).1
  simp only [h1]
  exact ⟨fun b => (samples_aalen_root hw b).symm, samples_aalen hw⟩

/-- "One covariate with the values 0, 1 and 2 does not": it makes no groups. -/
theorem groups_not_by_number : ¬MakeGroups (fun i : Fin 3 => i) (fun i (_ : Fin 1) => (i : ℝ)) := by
  intro h
  have h1 := (h ![0, 1, 0]).mpr fun i j hij => by rw [show i = j from hij]
  have h2 : ∀ f ∈ Mixes (fun (i : Fin 3) (_ : Fin 1) => (i : ℝ)), f 0 + f 2 = 2 * f 1 := fun f hf => by
    induction hf using Submodule.span_induction with
    | mem f hf =>
      rcases hf with rfl | ⟨c, rfl⟩
      · norm_num
      · norm_num
    | zero => simp
    | add f g _ _ hf hg => simp only [Pi.add_apply]; linarith
    | smul c f _ hf => simp only [Pi.smul_apply, smul_eq_mul]; linear_combination c * hf
  have h3 := h2 _ h1
  simp at h3

end Surpyval.OtherMeasuresCoxGroups

#print axioms Surpyval.OtherMeasuresCoxGroups.groups_fit_is_mean
#print axioms Surpyval.OtherMeasuresCoxGroups.groups_equation
#print axioms Surpyval.OtherMeasuresCoxGroups.groups_root
#print axioms Surpyval.OtherMeasuresCoxGroups.groups_not_by_number
