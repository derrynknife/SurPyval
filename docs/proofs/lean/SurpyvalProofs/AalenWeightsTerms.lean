import Mathlib

/-!
# What one failure adds to the variance of a weighted survival curve

**Theorem 5 (b) and (c)** of `docs/proofs/aalen_weights.rst`, and what the page says of Nelson-Aalen. `R` are the units at risk with the weights `w`, `r` their sum;
`j` alone fails; `h = wⱼ / r`.
-/

open Finset

namespace Surpyval.AalenWeightsTerms

/-- **Theorem 5 (b)** of aalen_weights.rst. For a leverage `h` between 0 and 1 and a curve that is `S > 0` before the failure: with that value in the place of
`S*` the term is `h²`, with the value `S (1 - h)` after it `h² / (1 - h)²`, their geometric mean is `h² / (1 - h)`, and that is no less than the square of the fall
of `log S`. -/
theorem greenwood_between {S h : ℝ} (hS : 0 < S) (h0 : 0 < h) (h1 : h < 1) :
    (S / S) ^ 2 * h ^ 2 = h ^ 2 ∧ (S / (S * (1 - h))) ^ 2 * h ^ 2 = h ^ 2 / (1 - h) ^ 2 ∧
      Real.sqrt (h ^ 2 * (h ^ 2 / (1 - h) ^ 2)) = h ^ 2 / (1 - h) ∧ (Real.log (S * (1 - h)) - Real.log S) ^ 2 ≤ h ^ 2 / (1 - h) := by
  have p : 0 < 1 - h := by linarith
  refine ⟨by rw [div_self hS.ne']; ring, by field_simp, ?_, ?_⟩
  · have : h ^ 2 * (h ^ 2 / (1 - h) ^ 2) = (h ^ 2 / (1 - h)) ^ 2 := by field_simp
    rw [this, Real.sqrt_sq (by positivity)]
  · rw [Real.log_mul hS.ne' p.ne', add_sub_cancel_left]
    -- with `v = 1 / √(1 - h)`: `2 log v ≤ v - 1 / v`
    set u := Real.sqrt (1 - h) with hu
    have u0 : 0 < u := Real.sqrt_pos.2 p
    have u2 : u ^ 2 = 1 - h := Real.sq_sqrt p.le
    have u1 : u < 1 := by nlinarith
    have key : -Real.log (1 - h) ≤ h / u := by
      have mono : AntitoneOn (fun v : ℝ => v⁻¹ - v + 2 * Real.log v) (Set.Ioc 0 1) := by
        refine antitoneOn_of_deriv_nonpos (convex_Ioc 0 1) ?_ ?_ ?_
        · refine ContinuousOn.add (ContinuousOn.sub (continuousOn_inv₀.mono fun v hv => hv.1.ne') continuousOn_id)
            (continuousOn_const.mul (Real.continuousOn_log.mono fun v hv => hv.1.ne'))
        · intro v hv
          rw [interior_Ioc] at hv
          exact ((((differentiableAt_inv hv.1.ne').sub differentiableAt_id).add ((Real.differentiableAt_log hv.1.ne').const_mul 2))).differentiableWithinAt
        · intro v hv
          rw [interior_Ioc] at hv
          have d : HasDerivAt (fun v : ℝ => v⁻¹ - v + 2 * Real.log v) (-(v ^ 2)⁻¹ - 1 + 2 * v⁻¹) v :=
            ((hasDerivAt_inv hv.1.ne').sub (hasDerivAt_id v)).add ((Real.hasDerivAt_log hv.1.ne').const_mul 2)
          rw [d.deriv]
          have : -(v ^ 2)⁻¹ - 1 + 2 * v⁻¹ = -(1 - v⁻¹) ^ 2 := by have := hv.1.ne'; field_simp; ring
          rw [this]; exact neg_nonpos.2 (sq_nonneg _)
      have := mono ⟨u0, u1.le⟩ ⟨zero_lt_one, le_rfl⟩ u1.le
      simp only [inv_one, sub_self, Real.log_one, mul_zero, add_zero] at this
      have e : Real.log (1 - h) = 2 * Real.log u := by rw [← u2, Real.log_pow]; norm_num
      have e2 : h / u = u⁻¹ - u := by rw [eq_sub_iff_add_eq, div_add' _ _ _ u0.ne']; rw [← sq, u2]; field_simp; ring
      rw [e, e2]; linarith
    have l0 : 0 ≤ -Real.log (1 - h) := by linarith [Real.log_nonpos p.le (by linarith)]
    calc Real.log (1 - h) ^ 2 = (-Real.log (1 - h)) ^ 2 := by ring
      _ ≤ (h / u) ^ 2 := pow_le_pow_left₀ l0 key 2
      _ = h ^ 2 / (1 - h) := by rw [div_pow, u2]

section units

variable {ι : Type*} [DecidableEq ι] {R : Finset ι} {w : ι → ℝ} {j : ι}

/-- The weight at risk. -/
def total (R : Finset ι) (w : ι → ℝ) : ℝ := ∑ i ∈ R, w i

/-- The leverage `h = wⱼ / r` of the unit that fails. -/
noncomputable def lev (R : Finset ι) (w : ι → ℝ) (j : ι) : ℝ := w j / total R w

/-- `κ`: the squares of the other weights at risk, over the square of their sum. -/
noncomputable def kappa (R : Finset ι) (w : ι → ℝ) (j : ι) : ℝ := (∑ i ∈ R.erase j, w i ^ 2) / (total R w - w j) ^ 2

/-- A unit's influence on `log Ŝ` of Kaplan and Meier at the failure of `j`: the slope of `log (1 - d / r)` in its weight. -/
noncomputable def influenceKM (R : Finset ι) (w : ι → ℝ) (j i : ι) : ℝ := -((if i = j then 1 else 0) - lev R w j) / (total R w - w j)

/-- That of Nelson and Aalen: the slope of `- d / r`. -/
noncomputable def influenceNA (R : Finset ι) (w : ι → ℝ) (j i : ι) : ℝ := -((if i = j then 1 else 0) - lev R w j) / total R w

lemma rest (hj : j ∈ R) : total R w - w j = ∑ i ∈ R.erase j, w i := by
  rw [total, ← Finset.add_sum_erase _ _ hj, add_sub_cancel_left]

/-- They are the slopes: with a bit `x` more weight of unit `i`, `r` is `r + x` and `d` is `wⱼ + x` if `i` is `j`. -/
lemma influence_slope (hr : 0 < total R w) (hl : 0 < total R w - w j) (i : ι) :
    HasDerivAt (fun x => Real.log (1 - (w j + if i = j then x else 0) / (total R w + x))) (influenceKM R w j i) 0 ∧
      HasDerivAt (fun x => -((w j + if i = j then x else 0) / (total R w + x))) (influenceNA R w j i) 0 := by
  have n : HasDerivAt (fun x : ℝ => w j + if i = j then x else 0) (if i = j then 1 else 0) 0 := by
    split_ifs
    · exact (hasDerivAt_id 0).const_add _
    · exact (hasDerivAt_const (0 : ℝ) (w j + 0))
  have d : HasDerivAt (fun x : ℝ => total R w + x) 1 0 := (hasDerivAt_id 0).const_add _
  have q := n.fun_div d (by simpa using hr.ne')
  have r0 := hr.ne'
  have l0 := hl.ne'
  have ex : (1 : ℝ) - (w j + if i = j then 0 else 0) / (total R w + 0) = (total R w - w j) / total R w := by simp only [ite_self, add_zero]; field_simp
  constructor
  · have g := (q.const_sub 1).log (by rw [ex]; exact div_ne_zero l0 r0)
    convert g using 1
    simp only [influenceKM, lev, ite_self, add_zero]
    split_ifs <;> field_simp
  · convert q.neg using 1
    simp only [influenceNA, lev, ite_self, add_zero]
    split_ifs <;> field_simp

lemma kappa_le_one (hw : ∀ i ∈ R, 0 < w i) (hj : j ∈ R) (hl : 0 < total R w - w j) : 0 ≤ kappa R w j ∧ kappa R w j ≤ 1 := by
  refine ⟨div_nonneg (Finset.sum_nonneg fun i _ => sq_nonneg _) (sq_nonneg _), (div_le_one (by positivity)).2 ?_⟩
  rw [rest hj]
  have nn : ∀ i ∈ R.erase j, 0 ≤ w i := fun i hi => (hw i (Finset.mem_of_mem_erase hi)).le
  rw [sq (∑ i ∈ R.erase j, w i), Finset.sum_mul]
  exact Finset.sum_le_sum fun i hi => by rw [sq]; exact mul_le_mul_of_nonneg_left (Finset.single_le_sum nn hi) (nn i hi)

/-- **Theorem 5 (c)** of aalen_weights.rst. The squares of the influences of the units at risk, with their weights, have `(1 - h) (1 + κ)` of the term of Greenwood,
`wⱼ² / (r (r - wⱼ)) = h² / (1 - h)`: all of it if the weights are equal, and at most `2 (1 - h)` of it, which is next to nothing as `h` nears 1. -/
theorem greenwood_share (hw : ∀ i ∈ R, 0 < w i) (hj : j ∈ R) (hl : 0 < total R w - w j) :
    lev R w j ^ 2 / (1 - lev R w j) = w j ^ 2 / (total R w * (total R w - w j)) ∧
    ∑ i ∈ R, w i ^ 2 * influenceKM R w j i ^ 2 = (1 - lev R w j) * (1 + kappa R w j) * (lev R w j ^ 2 / (1 - lev R w j)) ∧
    (1 - lev R w j) * (1 + kappa R w j) ≤ 2 * (1 - lev R w j) ∧
    ((∀ i ∈ R, w i = w j) → (1 - lev R w j) * (1 + kappa R w j) = 1) := by
  have wj := hw j hj
  have hr : 0 < total R w := by linarith
  have e1 : 1 - lev R w j = (total R w - w j) / total R w := by rw [lev]; field_simp
  have p : 0 < 1 - lev R w j := e1 ▸ div_pos hl hr
  have r0 := hr.ne'
  have l0 := hl.ne'
  refine ⟨by rw [e1, lev]; field_simp, ?_, ?_, fun he => ?_⟩
  · have e2 : ∀ i ∈ R.erase j, w i ^ 2 * influenceKM R w j i ^ 2 = w i ^ 2 * (lev R w j / (total R w - w j)) ^ 2 := fun i hi => by
      rw [influenceKM, if_neg (Finset.ne_of_mem_erase hi)]; ring
    rw [← Finset.add_sum_erase _ _ hj, Finset.sum_congr rfl e2, ← Finset.sum_mul, influenceKM, if_pos rfl, kappa, e1, lev]
    field_simp
  · have := (kappa_le_one hw hj hl).2
    nlinarith
  · -- `m` equal weights
    have wj0 := wj.ne'
    have cR : total R w = R.card * w j := by rw [total, Finset.sum_congr rfl he, Finset.sum_const, nsmul_eq_mul]
    have cE : ∑ i ∈ R.erase j, w i ^ 2 = (R.card - 1) * w j ^ 2 := by
      rw [Finset.sum_congr rfl fun i hi => by rw [he i (Finset.mem_of_mem_erase hi)], Finset.sum_const, Finset.card_erase_of_mem hj, nsmul_eq_mul,
        Nat.cast_sub (Finset.card_pos.2 ⟨j, hj⟩), Nat.cast_one]
    rw [cR] at hl hr
    have m1 : (0 : ℝ) < R.card - 1 := by nlinarith
    have m0 : (0 : ℝ) < R.card := by linarith
    have m1' := m1.ne'
    have m0' := m0.ne'
    have f : (R.card : ℝ) * w j - w j = (R.card - 1) * w j := by ring
    rw [kappa, cE, lev, cR, f]
    field_simp
    ring

/-- What aalen_weights.rst says of Nelson and Aalen's curve: a single failure has `(1 - h)² (1 + κ)` of its count `h² = wⱼ² / r²` in the squares of the influences,
and `κ` is at most 1. -/
theorem nelson_aalen_share (hw : ∀ i ∈ R, 0 < w i) (hj : j ∈ R) (hl : 0 < total R w - w j) :
    ∑ i ∈ R, w i ^ 2 * influenceNA R w j i ^ 2 = (1 - lev R w j) ^ 2 * (1 + kappa R w j) * lev R w j ^ 2 ∧ 0 ≤ kappa R w j ∧ kappa R w j ≤ 1 := by
  have hr : 0 < total R w := by linarith [hw j hj]
  have r0 := hr.ne'
  have l0 := hl.ne'
  refine ⟨?_, kappa_le_one hw hj hl⟩
  have e1 : 1 - lev R w j = (total R w - w j) / total R w := by rw [lev]; field_simp
  have e2 : ∀ i ∈ R.erase j, w i ^ 2 * influenceNA R w j i ^ 2 = w i ^ 2 * (lev R w j / total R w) ^ 2 := fun i hi => by
    rw [influenceNA, if_neg (Finset.ne_of_mem_erase hi)]; ring
  rw [← Finset.add_sum_erase _ _ hj, Finset.sum_congr rfl e2, ← Finset.sum_mul, influenceNA, if_pos rfl, kappa, e1, lev]
  field_simp

end units

end Surpyval.AalenWeightsTerms

#print axioms Surpyval.AalenWeightsTerms.greenwood_between
#print axioms Surpyval.AalenWeightsTerms.greenwood_share
#print axioms Surpyval.AalenWeightsTerms.nelson_aalen_share
