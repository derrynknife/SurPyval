import SurpyvalProofs.DirectMomentsLogLogistic
import SurpyvalProofs.RegressionsByMomentsShape
import SurpyvalProofs.TwoLawsMoments

/-!
# A LogLogistic regression by moments

Theorems 1 and 2 of `docs/proofs/regressions_by_moments_two_laws.rst`. The coefficients are those of
`RegressionsByMomentsOneAnswer.lean`, and the four steps are those of Theorem 3 of
`direct_moments_and_spacings.rst` (`loglogistic_moment_steps`).
-/

open Real Set Filter Topology MeasureTheory
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape
open Surpyval.TwoLawsMoments Surpyval.DirectMomentsTangent Surpyval.DirectMomentsLogLogistic

namespace Surpyval.TwoLawsShape

/-- The LogLogistic with the scale `alpha` and the shape `beta` has the mean `m` and the variance `V m²`: its
mean square is finite, and both are integrals over its density. -/
def HasMoments (alpha beta m V : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ IntegrableOn (fun x => x ^ 2 * logLogisDens alpha beta x) (Ioi 0) ∧
    ∫ x in Ioi 0, x * logLogisDens alpha beta x = m ∧
    ∫ x in Ioi 0, (x - m) ^ 2 * logLogisDens alpha beta x = V * m ^ 2

lemma variance_eq {alpha beta : ℝ} (ha : 0 < alpha) (hb : 2 < beta) (m : ℝ) :
    ∫ x in Ioi 0, (x - m) ^ 2 * logLogisDens alpha beta x =
      alpha ^ 2 * ((2 * (π / beta)) / sin (2 * (π / beta))) -
        2 * m * (alpha * ((π / beta) / sin (π / beta))) + m ^ 2 := by
  have hb0 : 0 < beta := by linarith
  have i0 := (moment_integrable_iff ha hb0 0).mpr (by simpa using hb0)
  have i1 := (moment_integrable_iff ha hb0 1).mpr (by push_cast; linarith)
  have i2 := (moment_integrable_iff ha hb0 2).mpr (by push_cast; linarith)
  have e0 := total_one ha hb0
  have e1 := loglogistic_moment ha hb0 (k := 1) one_ne_zero (by push_cast; linarith)
  have e2 := loglogistic_moment ha hb0 (k := 2) two_ne_zero (by push_cast; linarith)
  have h4 := integral_add (i2.sub (i1.const_mul (2 * m))) (i0.const_mul (m ^ 2))
  have h5 := integral_sub i2 (i1.const_mul (2 * m))
  simp only [Pi.sub_apply] at h4
  have h3 : ∫ x in Ioi 0, (x - m) ^ 2 * logLogisDens alpha beta x =
      ∫ x in Ioi 0, (x ^ 2 * logLogisDens alpha beta x - 2 * m * (x ^ 1 * logLogisDens alpha beta x)) +
        m ^ 2 * (x ^ 0 * logLogisDens alpha beta x) := by
    congr 1; funext x; ring
  rw [h3, h4, h5, integral_const_mul, integral_const_mul, e1, e2]
  simp only [pow_zero, one_mul, e0, Nat.cast_one, Nat.cast_ofNat, pow_one, mul_one]

lemma half_angle {w : ℝ} (h0 : 0 < w) (h1 : w < π / 2) :
    0 < sin w ∧ 0 < cos w ∧ 0 < tan w :=
  ⟨sin_pos_of_pos_of_lt_pi h0 (by linarith [pi_pos]), cos_pos_of_mem_Ioo ⟨by linarith [pi_pos], h1⟩,
    tan_pos_of_pos_of_lt_pi_div_two h0 h1⟩

/-- **Theorem 1** of regressions_by_moments_two_laws.rst: which LogLogistic has the mean `m` and the relative
variance `V`: `tan w / w = 1 + V`, `beta = π / w`, `alpha = m sin w / w`, `0 < w < π / 2`. -/
theorem two_laws_moments_iff {alpha beta m V : ℝ} (hm : 0 < m) :
    HasMoments alpha beta m V ↔ ∃ w, 0 < w ∧ w < π / 2 ∧ tan w / w = 1 + V ∧ beta = π / w ∧
      alpha = m * (sin w / w) := by
  constructor
  · rintro ⟨ha, hb, hi, h1, h2⟩
    have hb2 : 2 < beta := by simpa using (moment_integrable_iff ha hb 2).mp hi
    have hw0 : 0 < π / beta := by positivity
    have hw1 : π / beta < π / 2 := by gcongr
    obtain ⟨hs, hc, -⟩ := half_angle hw0 hw1
    have e1 := loglogistic_moment ha hb (k := 1) one_ne_zero (by push_cast; linarith)
    simp only [pow_one, Nat.cast_one, one_mul] at e1
    rw [e1] at h1
    rw [variance_eq ha hb2, h1, sin_two_mul] at h2
    refine ⟨π / beta, hw0, hw1, ?_, by field_simp, ?_⟩
    · set w := π / beta
      have h3 : alpha ^ 2 * (2 * w / (2 * sin w * cos w)) = (1 + V) * m ^ 2 := by linarith
      rw [← h1] at h3
      rw [tan_eq_sin_div_cos]
      field_simp at h3 ⊢
      linarith
    · rw [← h1]; field_simp
  · rintro ⟨w, hw0, hw1, h1, rfl, rfl⟩
    obtain ⟨hs, hc, -⟩ := half_angle hw0 hw1
    have hpw : π / (π / w) = w := by field_simp
    have hb2 : 2 < π / w := by rw [lt_div_iff₀ hw0]; linarith
    have ha : 0 < m * (sin w / w) := by positivity
    have e1 := loglogistic_moment ha (by linarith) (k := 1) one_ne_zero (by push_cast; linarith : ((1 : ℕ) : ℝ) < π / w)
    simp only [pow_one, Nat.cast_one, one_mul, hpw] at e1
    refine ⟨ha, by linarith, (moment_integrable_iff ha (by linarith) 2).mpr (by simpa using hb2), ?_, ?_⟩
    · rw [e1]; field_simp
    · rw [variance_eq ha hb2, hpw, sin_two_mul]
      have h3 : V = tan w / w - 1 := by linarith
      rw [h3, tan_eq_sin_div_cos]; field_simp; ring

/-! ## The equation of the shape is that of the page on moments -/

lemma curve_iff {w V : ℝ} (h0 : 0 < w) (h1 : w < π / 2) (hV : 0 < V) :
    tan w / w = 1 + V ↔ P (w ^ 2) = V / (1 + V) := by
  obtain ⟨hs, hc, -⟩ := half_angle h0 h1
  rw [P, ite_eq_right (by positivity : w ^ 2 ≠ 0), sqrt_sq h0.le, cot_eq_cos_div_sin, tan_eq_sin_div_cos,
    div_div, div_eq_iff (by positivity), eq_div_iff (by positivity)]
  constructor
  · intro h; rw [h]; field_simp; ring
  · intro h
    field_simp at h
    linarith

lemma angle_sq {w : ℝ} (h0 : 0 < w) : w < π / 2 ↔ w ^ 2 < π ^ 2 / 4 := by
  rw [show π ^ 2 / 4 = (π / 2) ^ 2 by ring]
  exact (pow_lt_pow_iff_left₀ h0.le (by positivity) two_ne_zero).symm

/-- The angle `w` of the page: there is exactly one. -/
lemma one_angle {V : ℝ} (hV : 0 < V) : ∃! w, 0 < w ∧ w < π / 2 ∧ tan w / w = 1 + V := by
  have hp0 : 0 < V / (1 + V) := by positivity
  have hp1 : V / (1 + V) < 1 := by rw [div_lt_one (by positivity)]; linarith
  obtain ⟨ss, ⟨h0, h1, h2, honly⟩, -⟩ := loglogistic_moment_steps hp0 hp1
  have hw : 0 < √ss := sqrt_pos.mpr h0
  have hsq : √ss ^ 2 = ss := sq_sqrt h0.le
  have hlt : √ss < π / 2 := (angle_sq hw).mpr (by rwa [hsq])
  refine ⟨√ss, ⟨hw, hlt, (curve_iff hw hlt hV).mpr (by rwa [hsq])⟩, ?_⟩
  rintro w ⟨g0, g1, g2⟩
  rw [← honly (w ^ 2) (by positivity) ((angle_sq g0).mp g1) ((curve_iff g0 g1 hV).mp g2), sqrt_sq g0.le]

/-- **Theorem 1** of regressions_by_moments_two_laws.rst, for a mean and a relative variance above 0: exactly
one LogLogistic has them. -/
theorem two_laws_one_moments {m V : ℝ} (hm : 0 < m) (hV : 0 < V) :
    ∃! q : ℝ × ℝ, HasMoments q.1 q.2 m V := by
  obtain ⟨w, ⟨h0, h1, h2⟩, honly⟩ := one_angle hV
  refine ⟨(m * (sin w / w), π / w), (two_laws_moments_iff hm).mpr ⟨w, h0, h1, h2, rfl, rfl⟩, ?_⟩
  rintro ⟨a, b⟩ hab
  obtain ⟨w', g0, g1, g2, g3, g4⟩ := (two_laws_moments_iff hm).mp hab
  have : w' = w := honly w' ⟨g0, g1, g2⟩
  subst this
  exact Prod.ext g4 g3

/-- The law at other covariates: with the scale `alpha k` the mean is `m k`, and the relative variance the
same. -/
theorem two_laws_moments_scale {alpha beta m V k : ℝ} (hm : 0 < m) (hk : 0 < k)
    (h : HasMoments alpha beta m V) : HasMoments (alpha * k) beta (m * k) V := by
  rw [two_laws_moments_iff hm] at h
  rw [two_laws_moments_iff (by positivity)]
  obtain ⟨w, h0, h1, h2, h3, h4⟩ := h
  exact ⟨w, h0, h1, h2, h3, by rw [h4]; ring⟩

/-- **Theorem 1** of regressions_by_moments_two_laws.rst: the four steps of the page on moments bring `w²`
within `1.7e-18` of itself, from above. -/
theorem two_laws_four_steps {w V : ℝ} (hV : 0 < V) (h0 : 0 < w) (h1 : w < π / 2)
    (h2 : tan w / w = 1 + V) :
    0 ≤ after (V / (1 + V)) 4 / w ^ 2 - 1 ∧ after (V / (1 + V)) 4 / w ^ 2 - 1 ≤ 1.7e-18 := by
  have hp0 : 0 < V / (1 + V) := by positivity
  have hp1 : V / (1 + V) < 1 := by rw [div_lt_one (by positivity)]; linarith
  obtain ⟨ss, ⟨g0, g1, g2, honly⟩, -, hge, -, -, -, -, -, h4⟩ := loglogistic_moment_steps hp0 hp1
  have h5 : w ^ 2 = ss := honly (w ^ 2) (by positivity) ((angle_sq h0).mp h1) ((curve_iff h0 h1 hV).mp h2)
  rw [h5]
  exact ⟨by rw [sub_nonneg, one_le_div g0]; exact hge 4, h4⟩

section data
variable {ι : Type*} [Fintype ι] {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- **Theorem 1** of regressions_by_moments_two_laws.rst: if the covariates do not explain every age, exactly
one LogLogistic regression with the coefficients of the means has the mean `e^θ0` at the covariates 0 and the
relative variance `V` of the ratios. It then has at any covariates `v` the mean `e^(θ0 + γ v)`, and the same
relative variance. -/
theorem two_laws_one_regression (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) (h : ¬Explained x z) :
    ∃! q : ℝ × ℝ, ∀ v : Fin p → ℝ, HasMoments (q.1 * exp (∑ j, best j.succ * v j)) q.2
      (exp (best 0) * exp (∑ j, best j.succ * v j)) (ratioVariance n x z best) := by
  have hV : 0 < ratioVariance n x z best :=
    lt_of_le_of_ne (div_nonneg (Finset.sum_nonneg fun i _ => by have := hn i; positivity)
      (total_pos hn hR).le) fun h0 => h ((moments_no_variance_iff hn hx hR hb).mp h0.symm)
  obtain ⟨q, hq, honly⟩ := two_laws_one_moments (exp_pos (best 0)) hV
  refine ⟨q, fun v => two_laws_moments_scale (exp_pos _) (exp_pos _) hq, fun q' hq' => honly q' ?_⟩
  have := hq' 0
  simpa using this

/-- **Theorem 2** of regressions_by_moments_two_laws.rst: for `N ≥ 2` units `V < N - 1`. -/
theorem two_laws_variance_bound (hn : ∀ i, 1 ≤ n i) (hN : 2 ≤ ∑ i, n i) (hx : ∀ i, 0 < x i)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    ratioVariance n x z best < ∑ i, n i - 1 := by
  set N := ∑ i, n i with hNdef
  set r := fun i => ratio x z best i with hr
  have hrpos : ∀ i, 0 < r i := fun i => ratio_pos hx z best i
  have h1 : ∑ i, n i * r i = N := by
    have h := congrFun hb 0
    simp only [withOne, Finset.sum_apply, Pi.smul_apply, Fin.cons_zero, smul_eq_mul, mul_one, mul_sub,
      Finset.sum_sub_distrib, Pi.zero_apply] at h
    linarith
  -- the sum of the squares is below `N²`
  have h2 : ∑ i, n i * r i ^ 2 < N ^ 2 := by
    have h3 : ∀ i, n i * r i ≤ N := fun i => by
      rw [← h1]
      exact Finset.single_le_sum (f := fun i => n i * r i)
        (fun j _ => mul_nonneg (zero_le_one.trans (hn j)) (hrpos j).le) (Finset.mem_univ i)
    have h4 : ∀ i, n i * r i ^ 2 ≤ n i * r i * N := fun i => by
      have h5 : r i ≤ n i * r i := le_mul_of_one_le_left (hrpos i).le (hn i)
      have h6 : 0 ≤ n i * r i := mul_nonneg (zero_le_one.trans (hn i)) (hrpos i).le
      nlinarith [h5.trans (h3 i)]
    have h7 : ∑ i, n i * r i * N = N ^ 2 := by rw [← Finset.sum_mul, h1]; ring
    rw [← h7]
    refine lt_of_le_of_ne (Finset.sum_le_sum fun i _ => h4 i) fun heq => ?_
    -- all the same only if each row has all of the sum, and weight 1
    have h8 := (Finset.sum_eq_sum_iff_of_le fun i _ => h4 i).mp heq
    have h9 : ∀ i, r i = N := fun i => by
      have h10 := h8 i (Finset.mem_univ i)
      have h11 : 0 < n i * r i := mul_pos (by linarith [hn i]) (hrpos i)
      exact mul_left_cancel₀ h11.ne' (by linarith [h10])
    have h12 : N * N = N := by
      calc N * N = ∑ i, n i * r i := by simp only [h9, ← Finset.sum_mul, ← hNdef]
        _ = N := h1
    nlinarith
  have h13 : ratioVariance n x z best = (∑ i, n i * r i ^ 2) / N - 1 := by
    have h14 : ∑ i, n i * (r i - 1) ^ 2 = ∑ i, n i * r i ^ 2 - 2 * ∑ i, n i * r i + N := by
      rw [Finset.mul_sum, hNdef, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun i _ => by ring
    show (∑ i, n i * (r i - 1) ^ 2) / N = _
    rw [h14, h1]; field_simp; ring
  rw [h13]
  have : (∑ i, n i * r i ^ 2) / N < N := by rw [div_lt_iff₀ (by linarith)]; nlinarith
  linarith

/-- **Theorem 2** of regressions_by_moments_two_laws.rst: the shape of the LogLogistic is above
`2 + 8 / (π² N)`. -/
theorem two_laws_shape_bound (hn : ∀ i, 1 ≤ n i) (hN : 2 ≤ ∑ i, n i) (hx : ∀ i, 0 < x i)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) {alpha beta m : ℝ} (hm : 0 < m)
    (h : HasMoments alpha beta m (ratioVariance n x z best)) :
    2 + 8 / (π ^ 2 * ∑ i, n i) < beta := by
  have h1 := two_laws_variance_bound hn hN hx hb
  set N := ∑ i, n i
  set V := ratioVariance n x z best
  obtain ⟨w, h0, hw, h2, rfl, -⟩ := (two_laws_moments_iff hm).mp h
  have hV : 0 < V := by
    have := lt_tan h0 hw
    have h3 : 1 < tan w / w := by rwa [one_lt_div h0]
    linarith
  have h3 := loglogistic_shape_above_two (ss := w ^ 2) (p := V / (1 + V)) (by positivity)
    ((angle_sq h0).mp hw) ((curve_iff h0 hw hV).mp h2)
  rw [sqrt_sq h0.le] at h3
  have h4 : 1 / N < 1 - V / (1 + V) := by
    have : 1 - V / (1 + V) = 1 / (1 + V) := by field_simp; ring
    rw [this]; exact one_div_lt_one_div_of_lt (by positivity) (by linarith)
  have h5 : 8 / (π ^ 2 * N) = 8 / π ^ 2 * (1 / N) := by field_simp
  have h6 : 8 / π ^ 2 * (1 / N) < 8 / π ^ 2 * (1 - V / (1 + V)) := by gcongr
  rw [h5]; linarith

end data

end Surpyval.TwoLawsShape

#print axioms Surpyval.TwoLawsShape.two_laws_moments_iff
#print axioms Surpyval.TwoLawsShape.two_laws_one_moments
#print axioms Surpyval.TwoLawsShape.two_laws_moments_scale
#print axioms Surpyval.TwoLawsShape.two_laws_four_steps
#print axioms Surpyval.TwoLawsShape.two_laws_one_regression
#print axioms Surpyval.TwoLawsShape.two_laws_variance_bound
#print axioms Surpyval.TwoLawsShape.two_laws_shape_bound
