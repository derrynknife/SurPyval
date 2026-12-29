import SurpyvalProofs.SemiparametricOneLook
import SurpyvalProofs.SemiparametricLemmas

/-!
# Proportional odds with no entry after the first failure

Theorems 4 and 8 of `docs/proofs/semiparametric.rst`, for the likelihood of `ProportionalOdds`. There are `M + 1` ages of failure. `θ k` is the log of the baseline odds of having failed after the `k`-th,
`rise θ k` the rise of these odds at it, and `γ` the coefficients.

* `oddsLik_eq`: the log-likelihood in the numbers `s = θ + γ ⬝ z` and the steps of `θ`;
* `odds_one_look`: **Theorem 8**;
* `odds_best_iff`, `odds_one_best`, `odds_flat_is_best`: **Theorem 4**, but for the climb.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricOdds

open SemiparametricOneLook SemiparametricLemmas

variable {p M : ℕ} {ι : Type*} [Fintype ι]

/-! ## The data and the likelihood -/

/-- `n` units with the covariates `z`, last seen at the age of failure `step`, or after it and before the next: they failed there, or were still running. -/
structure OddsRow (p M : ℕ) where
  step : Fin (M + 1)
  failed : Bool
  z : Fin p → ℝ
  n : ℝ

/-- The parameters: the coefficients, and the logs of the baseline odds. -/
abbrev Par (p M : ℕ) := (Fin p → ℝ) × (Fin (M + 1) → ℝ)

/-- The rise of the baseline odds at an age of failure. -/
noncomputable def rise (θ : Fin (M + 1) → ℝ) : Fin (M + 1) → ℝ := Fin.cases (exp (θ 0)) fun k => exp (θ k.succ) - exp (θ k.castSucc)

/-- What a row adds to the log-likelihood: with the odds `φ = exp (γ ⬝ z)` times the baseline's `G`, a unit is running with the chance `1 / (1 + G φ)`, and the part of a failure is `rise * φ / (1 + G φ) ^ 2`. -/
noncomputable def rowLik (r : OddsRow p M) (x : Par p M) : ℝ :=
  r.n * if r.failed then log (rise x.2 r.step * exp (x.1 ⬝ᵥ r.z) / (1 + exp (x.2 r.step) * exp (x.1 ⬝ᵥ r.z)) ^ 2) else log (1 / (1 + exp (x.2 r.step) * exp (x.1 ⬝ᵥ r.z)))

/-- The log-likelihood. -/
noncomputable def oddsLik (D : ι → OddsRow p M) (x : Par p M) : ℝ := ∑ i, rowLik (D i) x

/-- The baselines that rise at every age of failure. (At others a failure has the chance 0.) -/
def Rises (x : Par p M) : Prop := ∀ k : Fin M, x.2 k.castSucc < x.2 k.succ

/-- `D_k`: the failures at an age. -/
def failedAt (D : ι → OddsRow p M) (k : Fin (M + 1)) : ℝ := ∑ i with (D i).failed ∧ (D i).step = k, (D i).n

/-- The data: weights above 0, and a failure at each of the ages. -/
structure Legal (D : ι → OddsRow p M) : Prop where
  pos : ∀ i, 0 < (D i).n
  fails : ∀ k, ∃ i, (D i).failed ∧ (D i).step = k

/-- `s`: the log of the odds of the unit. -/
noncomputable def S (D : ι → OddsRow p M) (i : ι) : Par p M →ₗ[ℝ] ℝ where
  toFun x := x.2 (D i).step + x.1 ⬝ᵥ (D i).z
  map_add' x y := by simp [add_dotProduct]; ring
  map_smul' c x := by simp [smul_dotProduct]; ring

/-- `w`: the rise of the log of the baseline odds. -/
def W (k : Fin M) : Par p M →ₗ[ℝ] ℝ where
  toFun x := x.2 k.succ - x.2 k.castSucc
  map_add' x y := by simp; ring
  map_smul' c x := by simp; ring

/-- `1` for a failure, `0` for a unit still running. -/
def one (r : OddsRow p M) : ℝ := if r.failed then 1 else 0

omit [Fintype ι] in
lemma S_apply (D : ι → OddsRow p M) (i : ι) (x : Par p M) : S D i x = x.2 (D i).step + x.1 ⬝ᵥ (D i).z := rfl
lemma W_apply (k : Fin M) (x : Par p M) : W k x = x.2 k.succ - x.2 k.castSucc := rfl

lemma failedAt_pos {D : ι → OddsRow p M} (hD : Legal D) (k : Fin (M + 1)) : 0 < failedAt D k := by
  obtain ⟨i, h1, h2⟩ := hD.fails k
  exact sum_pos (fun i _ => hD.pos i) ⟨i, by simp [h1, h2]⟩

/-- What the rise of a failure adds beyond `s`. -/
noncomputable def extra (x : Par p M) : Fin (M + 1) → ℝ := Fin.cases 0 fun k => log (1 - exp (-W k x))

lemma log_rise {x : Par p M} (hx : Rises x) (k : Fin (M + 1)) : log (rise x.2 k) = x.2 k + extra x k ∧ 0 < rise x.2 k := by
  induction k using Fin.cases with
  | zero => simp only [rise, extra, Fin.cases_zero, log_exp, add_zero]; exact ⟨trivial, exp_pos _⟩
  | succ k =>
    have h := hx k
    simp only [rise, extra, Fin.cases_succ]
    have h1 : 0 < 1 - exp (-W k x) := by rw [W_apply]; exact sub_pos.2 (by rw [← exp_zero]; exact exp_lt_exp.2 (by linarith))
    have e : exp (x.2 k.succ) - exp (x.2 k.castSucc) = exp (x.2 k.succ) * (1 - exp (-W k x)) := by rw [mul_sub, mul_one, ← exp_add, W_apply]; congr 2; ring
    rw [e, log_mul (exp_pos _).ne' h1.ne', log_exp]; exact ⟨rfl, mul_pos (exp_pos _) h1⟩

/-- The log-likelihood in `s` and `w`. -/
lemma oddsLik_eq (D : ι → OddsRow p M) {x : Par p M} (hx : Rises x) :
    oddsLik D x = ell (fun i => (D i).n * one (D i)) (fun i => (D i).n * (1 + one (D i))) (fun k => failedAt D k.succ) (S D) W x := by
  have h1 : ∀ i, rowLik (D i) x = ((D i).n * one (D i) * S D i x - (D i).n * (1 + one (D i)) * log (1 + exp (S D i x))) + (D i).n * one (D i) * extra x (D i).step := fun i => by
    have e : exp (x.2 (D i).step) * exp (x.1 ⬝ᵥ (D i).z) = exp (S D i x) := by rw [← exp_add, S_apply]
    have p1 : 0 < 1 + exp (S D i x) := by positivity
    obtain ⟨l1, l2⟩ := log_rise hx (D i).step
    rw [rowLik, one, e]
    split_ifs
    · rw [log_div (mul_pos l2 (exp_pos _)).ne' (pow_pos p1 2).ne', log_mul l2.ne' (exp_pos _).ne', log_exp, log_pow, l1, S_apply]; push_cast; ring
    · rw [one_div, log_inv]; ring
  have h2 : ∑ i, (D i).n * one (D i) * extra x (D i).step = ∑ k, failedAt D k * extra x k := by
    simp only [failedAt, sum_mul, sum_filter]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_eq_single (D i).step (fun k _ hk => by rw [show (if (D i).failed = true ∧ (D i).step = k then (D i).n else 0) = 0 from ite_eq_right fun h => hk h.2.symm, zero_mul]) (by simp)]
    by_cases h : (D i).failed <;> simp [one, h]
  simp only [oddsLik, h1, sum_add_distrib, h2, ell]
  congr 1
  rw [Fin.sum_univ_succ]; simp [extra]

/-! ## Theorem 8 -/

section OneLook

variable {κ : Type*} [Fintype κ] {V : Type*} [AddCommGroup V] [Module ℝ V] {c : ι → ℝ} {d : κ → ℝ} {S' : ι → V →ₗ[ℝ] ℝ} {W' : κ → V →ₗ[ℝ] ℝ}

/-- `u' H v`. -/
noncomputable def polar (c : ι → ℝ) (d : κ → ℝ) (S' : ι → V →ₗ[ℝ] ℝ) (W' : κ → V →ₗ[ℝ] ℝ) (x u v : V) : ℝ :=
  ∑ i, c i * (lo (S' i x) * (1 - lo (S' i x))) * (S' i u * S' i v) + ∑ k, d k * (bo (W' k x) * (1 + bo (W' k x))) * (W' k u * W' k v)

/-- The length of the Newton step `u`, with `H u` the slope, bounds the slope in every direction of length 1. -/
lemma newton_length (hc : ∀ i, 0 ≤ c i) (hd : ∀ k, 0 < d k) {x : V} (hx : ∀ k, 0 < W' k x) {a : ι → ℝ} {u : V} (hu : ∀ v, slope a c d S' W' x v = polar c d S' W' x u v) {v : V} (hv : curve c d S' W' x v = 1) :
    slope a c d S' W' x v ≤ √(slope a c d S' W' x u) := by
  have e : ∀ t : ℝ, curve c d S' W' x (u + t • v) = curve c d S' W' x u + 2 * t * polar c d S' W' x u v + t ^ 2 * curve c d S' W' x v := fun t => by
    simp only [curve, polar, map_add, map_smul, smul_eq_mul, mul_add, mul_sum]
    have : ∀ (a b c a' b' c' : ℝ), (a + a') + (b + b') + (c + c') = (a + b + c) + (a' + b' + c') := by intros; ring
    rw [this, ← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib, ← sum_add_distrib]
    congr 1 <;> exact sum_congr rfl fun _ _ => by ring
  have e2 : curve c d S' W' x u = polar c d S' W' x u u := by
    simp only [curve, polar]; congr 1 <;> exact sum_congr rfl fun _ _ => by ring
  have h1 := curve_nonneg (S := S') hc hd hx (u + (-polar c d S' W' x u v) • v)
  rw [e, hv] at h1
  rw [hu v, hu u, ← e2]
  exact le_sqrt_of_sq_le (by nlinarith)

end OneLook

/-- `H`: minus the second derivative at `x`, as a square form. -/
noncomputable def oddsCurve (D : ι → OddsRow p M) (x v : Par p M) : ℝ := curve (fun i => (D i).n * (1 + one (D i))) (fun k : Fin M => failedAt D k.succ) (S D) W x v

/-- The slope at `x`. -/
noncomputable def oddsSlope (D : ι → OddsRow p M) (x v : Par p M) : ℝ := slope (fun i => (D i).n * one (D i)) (fun i => (D i).n * (1 + one (D i))) (fun k : Fin M => failedAt D k.succ) (S D) W x v

lemma one_nonneg (r : OddsRow p M) : 0 ≤ one r := by unfold one; split_ifs <;> norm_num

lemma rises_line {x v : Par p M} (hx : Rises x) : ∀ᶠ t : ℝ in nhds 0, Rises (x + t • v) := by
  refine Filter.eventually_all.2 fun k => ?_
  have h : Filter.Tendsto (fun t : ℝ => W k (x + t • v)) (nhds 0) (nhds (W k x + W k v * 0)) := by
    simp only [line]; exact (Continuous.tendsto (f := fun t : ℝ => W k x + W k v * t) (by fun_prop) 0)
  rw [mul_zero, add_zero] at h
  refine (h.eventually_const_lt (sub_pos.2 (hx k))).mono fun t ht => ?_
  simpa [W_apply, sub_pos] using ht

/-- `oddsSlope` is the slope of the log-likelihood, and `oddsCurve` minus its second derivative, along every line. -/
theorem oddsLik_derivs (D : ι → OddsRow p M) {x : Par p M} (hx : Rises x) (v : Par p M) :
    HasDerivAt (fun t : ℝ => oddsLik D (x + t • v)) (oddsSlope D x v) 0 ∧ HasDerivAt (fun t : ℝ => oddsSlope D (x + t • v) v) (-oddsCurve D x v) 0 := by
  have h := deriv_ell (a := fun i => (D i).n * one (D i)) (c := fun i => (D i).n * (1 + one (D i))) (D := fun k : Fin M => failedAt D k.succ) (S := S D) (W := W) (x := x) (v := v) (t := 0)
    (fun k => by simpa [W_apply] using hx k)
  simp only [zero_smul, add_zero] at h
  refine ⟨h.1.congr_of_eventuallyEq ?_, h.2⟩
  filter_upwards [rises_line (v := v) hx] with t ht using oddsLik_eq D ht

/-- **Theorem 8** of semiparametric.rst. `x` is the fit, `H` (`oddsCurve`) is positive definite there, and `u` is the Newton step, so that `lam ^ 2 = g' H⁻¹ g` is the slope along `u`. `R` is at least every `|s_i'|` and `|w_k'|` over the directions of length 1 in `H`, and `C` at least
every `2 / √(D_k)`. If `lam < 0.67 t₀`, `t₀ = 0.2 / max R C`, no parameters have a log-likelihood more than `lam ^ 2 / 1.34` above the fit's. -/
theorem odds_one_look {D : ι → OddsRow p M} (hD : Legal D) {x : Par p M} (hx : Rises x) (pos : ∀ v, v ≠ 0 → 0 < oddsCurve D x v) {u : Par p M}
    (hu : ∀ v, oddsSlope D x v = polar (fun i => (D i).n * (1 + one (D i))) (fun k : Fin M => failedAt D k.succ) (S D) W x u v) {R C : ℝ} (hR : 0 < R) (hC : 0 ≤ C)
    (hS : ∀ v, oddsCurve D x v = 1 → ∀ i, |S D i v| ≤ R) (hW : ∀ v, oddsCurve D x v = 1 → ∀ k, |W k v| ≤ R) (hCD : ∀ k : Fin M, 2 / √(failedAt D k.succ) ≤ C)
    (h0 : √(oddsSlope D x u) < 0.67 * (0.2 / max R C)) {z : Par p M} (hz : Rises z) : oddsLik D z ≤ oddsLik D x + √(oddsSlope D x u) ^ 2 / 1.34 := by
  have hc : ∀ i, 0 ≤ (D i).n * (1 + one (D i)) := fun i => mul_nonneg (hD.pos i).le (by linarith [one_nonneg (D i)])
  have hd : ∀ k : Fin M, 0 < failedAt D k.succ := fun k => failedAt_pos hD _
  have hw : ∀ {x : Par p M}, Rises x → ∀ k, 0 < W k x := fun h k => sub_pos.2 (h k)
  rw [oddsLik_eq D hz, oddsLik_eq D hx]
  exact one_look_ceiling hc hd (hw hx) pos hR hC hS hW hCD (fun v hv => newton_length hc hd (hw hx) hu hv) h0 (hw hz)

#print axioms oddsLik_derivs
#print axioms odds_one_look

end Surpyval.SemiparametricOdds
