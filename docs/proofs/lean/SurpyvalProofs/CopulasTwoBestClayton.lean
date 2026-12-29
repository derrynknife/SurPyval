import SurpyvalProofs.CopulasTwoBestFrank

/-!
# Data with two best answers: the Clayton

`docs/proofs/copulas.rst`, Theorem 4 (c), by the swap. The row is `(1/U, 1/V)` with `V = 2.86` and `U` from
1 (a limit of rows) up to 2.5; the page has the same path in `x = log U`.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasTwoBest

open CopulasRows

/-- The log-density on the row `(1/U, 1/2.86)`; at 0 it is 0. -/
noncomputable def claytonRow (U t : ℝ) : ℝ := if t = 0 then 0 else
  log (1 + t) + (1 + t) * (log U + log 2.86) - (2 + 1 / t) * log (U ^ t + 2.86 ^ t - 1)

lemma claytonRow_pos {U t : ℝ} (h : t ≠ 0) : claytonRow U t = log (1 + t) + (1 + t) * (log U + log 2.86)
    - (2 + 1 / t) * log (U ^ t + 2.86 ^ t - 1) := ite_eq_right h

lemma claytonRow_like {U t : ℝ} (hU : 1 < U) (ht : 0 ≤ t) :
    log ((claytonAll t).like ⟨[U⁻¹, 2.86⁻¹], []⟩) = claytonRow U t := by
  have U0 : 0 < U := by linarith
  have V0 : (0 : ℝ) < 2.86 := by norm_num
  rcases ht.eq_or_lt with rfl | t0
  · have : (claytonAll 0).like ⟨[U⁻¹, 2.86⁻¹], []⟩ = indep.like ⟨[U⁻¹, 2.86⁻¹], []⟩ := by simp [claytonAll]
    rw [this, CopulasJoint.log_indep ⟨inv_pos.mpr U0, inv_lt_one_of_one_lt₀ hU⟩ (by norm_num), claytonRow]
    simp
  · rw [CopulasJoint.clayton_den t0, claytonRow_pos t0.ne']
    have p : ∀ x : ℝ, 0 < x → ∀ s : ℝ, x⁻¹ ^ (-s) = x ^ s := fun x hx s => by
      rw [inv_rpow hx.le, rpow_neg hx.le, inv_inv]
    have a : ∀ x : ℝ, 0 < x → x⁻¹ ^ (-t - 1) = x ^ (1 + t) := fun x hx => by
      rw [← p x hx]; congr 1; ring
    rw [a U U0, a _ V0, p U U0, p _ V0]
    have u1 : 1 < U ^ t := one_lt_rpow hU t0
    have v1 : (1 : ℝ) < 2.86 ^ t := one_lt_rpow (by norm_num) t0
    have E0 : 0 < U ^ t + 2.86 ^ t - 1 := by linarith
    have q1 := rpow_pos_of_pos U0 (1 + t)
    have q2 := rpow_pos_of_pos V0 (1 + t)
    have q3 := rpow_pos_of_pos E0 (-(1 / t) - 2)
    rw [log_mul (mul_pos q1 q2).ne' (mul_pos (by linarith) q3).ne', log_mul q1.ne' q2.ne',
      log_mul (by linarith) q3.ne', log_rpow U0, log_rpow V0, log_rpow E0]
    ring

/-- What is needed of the numbers. -/
lemma logV : 1.049 ≤ log 2.86 ∧ log 2.86 ≤ 1.053 := by
  have e := exp_one_gt_d9
  have e' := exp_one_lt_d9
  have p := exp_pos (1 : ℝ)
  constructor
  · have := one_sub_inv_le_log_of_pos (show (0 : ℝ) < 2.86 / exp 1 by positivity)
    rw [log_div (by norm_num) p.ne', log_exp, inv_div] at this
    have k : exp 1 / 2.86 ≤ 0.951 := by rw [div_le_iff₀ (by norm_num)]; norm_num at e' ⊢; linarith
    norm_num at k this ⊢; linarith
  · have := log_le_sub_one_of_pos (show (0 : ℝ) < 2.86 / exp 1 by positivity)
    rw [log_div (by norm_num) p.ne', log_exp] at this
    have k : 2.86 / exp 1 ≤ 1.053 := by rw [div_le_iff₀ p]; norm_num at e ⊢; linarith
    norm_num at k this ⊢; linarith

lemma logU {U : ℝ} (hU : U ∈ Icc (1 : ℝ) 2.5) : 0 ≤ log U ∧ log U ≤ 0.92 := by
  refine ⟨log_nonneg hU.1, ?_⟩
  have e := exp_one_gt_d9
  have p := exp_pos (1 : ℝ)
  have U0 : 0 < U := by linarith [hU.1]
  have := log_le_sub_one_of_pos (show 0 < U / exp 1 by positivity)
  rw [log_div U0.ne' p.ne', log_exp] at this
  have k : U / exp 1 ≤ 0.92 := by
    rw [div_le_iff₀ p]; have := hU.2; norm_num at e this ⊢; linarith
  linarith

/-- Next to independence it is below 0, evenly. -/
lemma clayton_near_zero {U t : ℝ} (hU : U ∈ Icc (1 : ℝ) 2.5) (ht : t ∈ Ioc (0 : ℝ) (0 + 0.0005)) :
    claytonRow U t < 0 := by
  obtain ⟨t0, t1⟩ := ht
  rw [zero_add] at t1
  have U0 : 0 < U := by linarith [hU.1]
  have V0 : (0 : ℝ) < 2.86 := by norm_num
  obtain ⟨x0, x1⟩ := logU hU
  obtain ⟨y0, y1⟩ := logV
  rw [claytonRow_pos t0.ne']
  set x := log U with hx
  set y := log 2.86 with hy
  have eU : U ^ t = exp (t * x) := by rw [rpow_def_of_pos U0, ← hx, mul_comm]
  have eV : (2.86 : ℝ) ^ t = exp (t * y) := by rw [rpow_def_of_pos V0, ← hy, mul_comm]
  rw [eU, eV]
  have t1' : t ≤ 0.0005 := t1
  norm_num at x1 y0 y1 t1'
  have y00 : 0 < y := by linarith
  set z := t * x * (t * y) with hz
  have z0 : 0 ≤ z := by positivity
  have xy : x * y ≤ 1 := by nlinarith
  have z1 : z ≤ t := by
    have : z = t * t * (x * y) := by rw [hz]; ring
    rw [this]; nlinarith [mul_nonneg t0.le t0.le]
  -- `E ≥ e^(t (x + y)) (1 - z)`
  have a := add_one_le_exp (-(t * x))
  have b := add_one_le_exp (-(t * y))
  have a' : exp (-(t * x)) ≤ 1 := exp_le_one_iff.mpr (by nlinarith)
  have b' : exp (-(t * y)) ≤ 1 := exp_le_one_iff.mpr (by nlinarith)
  have m : (1 - exp (-(t * x))) * (1 - exp (-(t * y))) ≤ z :=
    mul_le_mul (by linarith) (by linarith) (by linarith) (by positivity)
  have eq : exp (t * x) + exp (t * y) - 1
      = exp (t * (x + y)) * (1 - (1 - exp (-(t * x))) * (1 - exp (-(t * y)))) := by
    have e1 : exp (t * (x + y)) = exp (t * x) * exp (t * y) := by rw [← exp_add]; ring_nf
    have e2 : exp (t * x) * exp (-(t * x)) = 1 := by rw [← exp_add]; norm_num
    have e3 : exp (t * y) * exp (-(t * y)) = 1 := by rw [← exp_add]; norm_num
    rw [e1]
    linear_combination (-exp (t * y) + exp (t * y) * exp (-(t * y))) * e2 + (1 - exp (t * x)) * e3
  have w0 : 0 < 1 - z := by linarith
  have lo : t * (x + y) - z / (1 - z) ≤ log (exp (t * x) + exp (t * y) - 1) := by
    have q := exp_pos (t * (x + y))
    have := log_le_log (mul_pos q w0) (show exp (t * (x + y)) * (1 - z) ≤ exp (t * x) + exp (t * y) - 1 by
      rw [eq]; exact mul_le_mul_of_nonneg_left (by linarith) q.le)
    rw [log_mul q.ne' w0.ne', log_exp] at this
    have k := one_sub_inv_le_log_of_pos w0
    have : z / (1 - z) = (1 - z)⁻¹ - 1 := by field_simp; ring
    linarith
  have l1 := log_le_sub_one_of_pos (show 0 < 1 + t by linarith)
  have c0 : 0 < 2 + 1 / t := by positivity
  have up := mul_le_mul_of_nonneg_left lo c0.le
  have e4 : (2 + 1 / t) * (t * (x + y) - z / (1 - z)) = (2 * t + 1) * (x + y) - (2 * t + 1) * t * (x * y) / (1 - z) := by
    rw [hz]; field_simp
  have e5 : (2 * t + 1) * t * (x * y) / (1 - z) ≤ t * (x * y) + 4 * t ^ 2 := by
    rw [div_le_iff₀ w0]
    have xy0 : 0 ≤ x * y := by positivity
    have : z ≤ t * t := by
      have : z = t * t * (x * y) := by rw [hz]; ring
      rw [this]; nlinarith [mul_nonneg t0.le t0.le]
    nlinarith [mul_nonneg t0.le xy0, mul_nonneg t0.le t0.le]
  rw [e4] at up
  have e6 : (1 - x) * (1 - y) ≤ -(0.08 * 0.049) := by norm_num; nlinarith
  norm_num at e6
  have h1 := mul_le_mul_of_nonneg_left e6 t0.le
  have h2 := mul_le_mul_of_nonneg_left t1' t0.le
  nlinarith

lemma claytonRow_far {U t : ℝ} (hU : U ∈ Icc (1 : ℝ) 2.5) (ht : 0 < t) :
    claytonRow U t ≤ log (1 + t) - 0.1 * t + 1 := by
  obtain ⟨x0, x1⟩ := logU hU
  obtain ⟨y0, y1⟩ := logV
  have V0 : (0 : ℝ) < 2.86 := by norm_num
  have u1 : 1 ≤ U ^ t := one_le_rpow hU.1 ht.le
  have a := log_le_log (rpow_pos_of_pos V0 t) (show (2.86 : ℝ) ^ t ≤ U ^ t + 2.86 ^ t - 1 by linarith)
  rw [log_rpow V0] at a
  have b := mul_le_mul_of_nonneg_left a (show 0 ≤ 2 + 1 / t by positivity)
  have c : (2 + 1 / t) * (t * log 2.86) = (2 * t + 1) * log 2.86 := by field_simp
  rw [c] at b
  rw [claytonRow_pos ht.ne']
  norm_num at *
  nlinarith

lemma claytonRow_cont {e T : ℝ} (he : 0 < e) :
    ContinuousOn (fun p : ℝ × ℝ => claytonRow p.1 p.2) (Icc 1 2.5 ×ˢ Icc e T) := by
  have t0 : ∀ p ∈ Icc (1 : ℝ) 2.5 ×ˢ Icc e T, 0 < p.2 := fun p hp => he.trans_le hp.2.1
  have u0 : ∀ p ∈ Icc (1 : ℝ) 2.5 ×ˢ Icc e T, p.1 ≠ 0 := fun p hp => by linarith [hp.1.1]
  have f : ContinuousOn (fun p : ℝ × ℝ => p.1) (Icc 1 2.5 ×ˢ Icc e T) := continuous_fst.continuousOn
  have s : ContinuousOn (fun p : ℝ × ℝ => p.2) (Icc 1 2.5 ×ˢ Icc e T) := continuous_snd.continuousOn
  have E : ContinuousOn (fun p : ℝ × ℝ => p.1 ^ p.2 + 2.86 ^ p.2 - 1) (Icc 1 2.5 ×ˢ Icc e T) :=
    ((f.rpow s fun p hp => Or.inl (u0 p hp)).add
      (continuousOn_const.rpow s fun p _ => Or.inl (by norm_num))).sub continuousOn_const
  have E0 : ∀ p ∈ Icc (1 : ℝ) 2.5 ×ˢ Icc e T, p.1 ^ p.2 + 2.86 ^ p.2 - 1 ≠ 0 := fun p hp => by
    have := one_le_rpow hp.1.1 (t0 p hp).le
    have := rpow_pos_of_pos (show (0 : ℝ) < 2.86 by norm_num) p.2
    linarith
  have all : ContinuousOn (fun p : ℝ × ℝ => log (1 + p.2) + (1 + p.2) * (log p.1 + log 2.86)
      - (2 + 1 / p.2) * log (p.1 ^ p.2 + 2.86 ^ p.2 - 1)) (Icc 1 2.5 ×ˢ Icc e T) :=
    (((continuousOn_const.add s).log fun p hp => (show (0 : ℝ) < 1 + p.2 by linarith [t0 p hp]).ne').add
      ((continuousOn_const.add s).mul ((f.log u0).add continuousOn_const))).sub
      ((continuousOn_const.add (continuousOn_const.div s fun p hp => (t0 p hp).ne')).mul (E.log E0))
  exact all.congr fun p hp => claytonRow_pos (t0 p hp).ne'

/-- **Theorem 4 (c)** of copulas.rst, the Clayton. -/
theorem four_c_clayton : SwapsIn claytonAll 0 := by
  obtain ⟨T, -, hT⟩ := far_fall (m := 0.1) (by norm_num) 1
  have swp := swap (g := claytonRow) (a := 1) (b := 2.5) (t0 := 0) (e := 0.0005) (T := max T 1) (p := 1)
    (q := 2.5) (by norm_num) (claytonRow_cont (by norm_num)) (fun s _ => by simp [claytonRow])
    (fun s hs t ht => clayton_near_zero hs ht)
    (fun s hs t ht => by
      have t1 : 1 ≤ t := (le_max_right _ _).trans ht
      have := claytonRow_far hs (show 0 < t by linarith)
      have := hT t ((le_max_left _ _).trans ht)
      linarith)
    (by norm_num) (by norm_num) ?_ ⟨1, one_pos, ?_⟩
  · obtain ⟨⟨U, hU, ne, h⟩, k⟩ := swp
    have U1 : 1 < U := lt_of_le_of_ne hU.1 (Ne.symm ne)
    have V : (2.86 : ℝ)⁻¹ ∈ Ioo (0 : ℝ) 1 := by norm_num
    exact ⟨⟨U⁻¹, ⟨inv_pos.mpr (by linarith), inv_lt_one_of_one_lt₀ U1⟩, 2.86⁻¹, V,
      h.congr fun t ht => claytonRow_like U1 ht⟩, 2.5⁻¹, by norm_num, 2.86⁻¹, V,
      k.congr fun t ht => claytonRow_like (by norm_num) ht⟩
  · intro t ht
    have t0 : 0 < t := ht
    rw [claytonRow_pos t0.ne', one_rpow, log_one, show (1 : ℝ) + 2.86 ^ t - 1 = 2.86 ^ t by ring,
      log_rpow (by norm_num)]
    have c : (2 + 1 / t) * (t * log 2.86) = (2 * t + 1) * log 2.86 := by field_simp
    rw [c]
    have := log_le_sub_one_of_pos (show 0 < 1 + t by linarith)
    have y := logV.1
    norm_num at y ⊢
    nlinarith
  · rw [claytonRow_pos one_ne_zero, rpow_one, rpow_one]
    have e : log (1 + 1) + (1 + 1) * (log 2.5 + log 2.86) - (2 + 1 / 1) * log (2.5 + 2.86 - 1)
        = log (2 * (2.5 * 2.86) ^ 2 / (2.5 + 2.86 - 1) ^ 3) := by
      rw [log_div (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num), log_pow, log_pow,
        log_mul (by norm_num) (by norm_num)]
      norm_num
    rw [e]
    exact log_pos (by norm_num)

end Surpyval.CopulasTwoBest

#print axioms Surpyval.CopulasTwoBest.four_c_clayton
