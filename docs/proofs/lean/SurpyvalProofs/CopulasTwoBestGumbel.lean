import SurpyvalProofs.CopulasTwoBestFrank

/-!
# Data with two best answers: the Gumbel

`docs/proofs/copulas.rst`, Theorem 4 (c), by the swap: `x = -log u = 0.7569`, and `y = -log v` from 0.1 up
to 0.3025. (The page has `x = 1.05` and `y` up to 0.435; the numbers here are squares, and the argument is
the page's.)
-/

open Real Set Filter Topology

namespace Surpyval.CopulasTwoBest

open CopulasRows

noncomputable def gX : ℝ := 0.7569

/-- `x^θ + y^θ`, its slope, the log of `A = (x^θ + y^θ)^(1/θ)` and its slope. -/
noncomputable def gP (y t : ℝ) : ℝ := gX ^ t + y ^ t
noncomputable def gP' (y t : ℝ) : ℝ := gX ^ t * log gX + y ^ t * log y
noncomputable def gL (y t : ℝ) : ℝ := log (gP y t) / t
noncomputable def gL' (y t : ℝ) : ℝ := gP' y t / gP y t / t - log (gP y t) / t ^ 2

/-- The log-density on the row `(e^(-x), e^(-y))`. -/
noncomputable def gumbelRow (y t : ℝ) : ℝ := -exp (gL y t) + (gX + y) + (t - 1) * (log gX + log y)
  + (1 - 2 * t) * gL y t + log (t - 1 + exp (gL y t))

noncomputable def gumbelSlope (y t : ℝ) : ℝ := -(exp (gL y t) * gL' y t) + (log gX + log y)
  + (-2 * gL y t + (1 - 2 * t) * gL' y t) + (1 + exp (gL y t) * gL' y t) / (t - 1 + exp (gL y t))

lemma gX_pos : 0 < gX := by unfold gX; norm_num

lemma gP_pos {y : ℝ} (hy : 0 < y) (t : ℝ) : 0 < gP y t :=
  add_pos (rpow_pos_of_pos gX_pos t) (rpow_pos_of_pos hy t)

lemma gumbelRow_like {y t : ℝ} (hy : 0 < y) (ht : 1 ≤ t) :
    log ((gumbel t).like ⟨[exp (-gX), exp (-y)], []⟩) = gumbelRow y t := by
  have t0 : 0 < t := by linarith
  have P0 := gP_pos hy t
  have A0 := exp_pos (gL y t)
  have eA : gP y t ^ (1 / t) = exp (gL y t) := by rw [rpow_def_of_pos P0, gL]; ring_nf
  have x1 := rpow_pos_of_pos gX_pos (t - 1)
  have y1 := rpow_pos_of_pos hy (t - 1)
  have poly : ∀ z : ℝ, (gumbelPoly t 2).eval z = z * (t - 1 + z) := fun z => by
    simp [gumbelPoly]; ring
  have like : (gumbel t).like ⟨[exp (-gX), exp (-y)], []⟩ = (gX ^ (t - 1) * y ^ (t - 1)) * (exp (gX + y)
      * exp (-exp (gL y t))) * ((gP y t ^ 2)⁻¹ * exp (gL y t)) * (t - 1 + exp (gL y t)) := by
    simp only [Gen.like, gumbel, rng, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.sum_cons,
      List.sum_nil, List.length_cons, List.length_nil, log_exp, neg_neg, ← exp_neg]
    show t * gX ^ (t - 1) * exp gX * (t * y ^ (t - 1) * exp y * 1) * (((t * (gX ^ t + (y ^ t + 0))) ^ 2)⁻¹
      * (exp (-(gX ^ t + (y ^ t + 0)) ^ (1 / t)) * (gumbelPoly t 2).eval ((gX ^ t + (y ^ t + 0)) ^ (1 / t)))) = _
    rw [add_zero, show gX ^ t + y ^ t = gP y t from rfl, eA, poly, exp_add]
    have := P0.ne'
    field_simp
  have w : 0 < t - 1 + exp (gL y t) := by linarith
  have q : log (gP y t) = t * gL y t := by unfold gL; field_simp
  rw [like, log_mul (by positivity) w.ne', log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity),
    log_mul x1.ne' y1.ne', log_rpow gX_pos, log_rpow hy, log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp,
    log_mul (by positivity) A0.ne', log_exp, log_inv, log_pow, q, gumbelRow]
  push_cast; ring

lemma gumbelRow_slope {y t : ℝ} (hy : 0 < y) (ht : 1 ≤ t) : HasDerivAt (gumbelRow y) (gumbelSlope y t) t := by
  have t0 : 0 < t := by linarith
  have P0 := gP_pos hy t
  have dP : HasDerivAt (gP y) (gP' y t) t := (hasStrictDerivAt_const_rpow gX_pos t).hasDerivAt.fun_add
    (hasStrictDerivAt_const_rpow hy t).hasDerivAt
  have dL : HasDerivAt (gL y) (gL' y t) t := ((dP.log P0.ne').fun_div (hasDerivAt_id t) t0.ne').congr_deriv (by
    unfold gL'; simp only [id]; field_simp)
  have dA := dL.exp
  have d3 : HasDerivAt (fun t : ℝ => (t - 1) * (log gX + log y)) (1 * (log gX + log y)) t :=
    ((hasDerivAt_id t).sub_const 1).mul_const _
  have d2 : HasDerivAt (fun t : ℝ => 1 - 2 * t) (-(2 * 1)) t := ((hasDerivAt_id t).const_mul 2).const_sub 1
  have w : t - 1 + exp (gL y t) ≠ 0 := by linarith [exp_pos (gL y t)]
  have d4 := (((hasDerivAt_id t).sub_const 1).fun_add dA).log w
  refine ((((dA.fun_neg.add_const (gX + y)).fun_add d3).fun_add (d2.fun_mul dL)).fun_add d4).congr_deriv ?_
  unfold gumbelSlope
  simp only [id]
  ring

lemma gumbelRow_cont {R : Set (ℝ × ℝ)} (hR : ∀ p ∈ R, 0 < p.1 ∧ 1 ≤ p.2) :
    ContinuousOn (fun p : ℝ × ℝ => gumbelRow p.1 p.2) R ∧
      ContinuousOn (fun p : ℝ × ℝ => gumbelSlope p.1 p.2) R := by
  have f : ContinuousOn (fun p : ℝ × ℝ => p.1) R := continuous_fst.continuousOn
  have s : ContinuousOn (fun p : ℝ × ℝ => p.2) R := continuous_snd.continuousOn
  have a : ContinuousOn (fun p : ℝ × ℝ => gX ^ p.2) R := continuousOn_const.rpow s fun p _ => Or.inl gX_pos.ne'
  have b : ContinuousOn (fun p : ℝ × ℝ => p.1 ^ p.2) R := f.rpow s fun p hp => Or.inl (hR p hp).1.ne'
  have lb : ContinuousOn (fun p : ℝ × ℝ => log p.1) R := f.log fun p hp => (hR p hp).1.ne'
  have t0 : ∀ p ∈ R, p.2 ≠ 0 := fun p hp => by linarith [(hR p hp).2]
  have P : ContinuousOn (fun p : ℝ × ℝ => gP p.1 p.2) R := a.add b
  have P0 : ∀ p ∈ R, gP p.1 p.2 ≠ 0 := fun p hp => (gP_pos (hR p hp).1 _).ne'
  have P' : ContinuousOn (fun p : ℝ × ℝ => gP' p.1 p.2) R := (a.mul continuousOn_const).add (b.mul lb)
  have L : ContinuousOn (fun p : ℝ × ℝ => gL p.1 p.2) R := (P.log P0).div s t0
  have L' : ContinuousOn (fun p : ℝ × ℝ => gL' p.1 p.2) R :=
    ((P'.div P P0).div s t0).sub ((P.log P0).div (s.pow 2) fun p hp => pow_ne_zero 2 (t0 p hp))
  have A : ContinuousOn (fun p : ℝ × ℝ => exp (gL p.1 p.2)) R := L.rexp
  have w : ContinuousOn (fun p : ℝ × ℝ => p.2 - 1 + exp (gL p.1 p.2)) R := (s.sub continuousOn_const).add A
  have w0 : ∀ p ∈ R, p.2 - 1 + exp (gL p.1 p.2) ≠ 0 := fun p hp => by
    linarith [exp_pos (gL p.1 p.2), (hR p hp).2]
  have c : ContinuousOn (fun p : ℝ × ℝ => log gX + log p.1) R := continuousOn_const.add lb
  have k : ContinuousOn (fun p : ℝ × ℝ => 1 - 2 * p.2) R := continuousOn_const.sub (continuousOn_const.mul s)
  exact ⟨(((A.neg.add (continuousOn_const.add f)).add ((s.sub continuousOn_const).mul c)).add (k.mul L)).add (w.log w0),
    (((A.mul L').neg.add c).add ((continuousOn_const.mul L).add (k.mul L'))).add
      ((continuousOn_const.add (A.mul L')).div w w0)⟩

/-! ## The slope at independence -/

noncomputable def startSlope (y : ℝ) : ℝ :=
  (gX + y - 2) * log (gX + y) + (1 - gX) * log gX + (1 - y) * log y + 1 / (gX + y)

lemma gumbelSlope_one {y : ℝ} (hy : 0 < y) : gumbelSlope y 1 = startSlope y := by
  have T0 : 0 < gX + y := add_pos gX_pos hy
  have eP : gP y 1 = gX + y := by simp [gP]
  have eP' : gP' y 1 = gX * log gX + y * log y := by simp [gP']
  have eL : gL y 1 = log (gX + y) := by rw [gL, eP, div_one]
  have eL' : gL' y 1 = (gX * log gX + y * log y) / (gX + y) - log (gX + y) := by rw [gL', eP, eP']; norm_num
  rw [gumbelSlope, eL, eL', exp_log T0, startSlope]
  field_simp
  ring

lemma startSlope_neg {y : ℝ} (hy : y ∈ Icc (0.1 : ℝ) 0.3025) : startSlope y < 0 := by
  have g : gX = 0.7569 := rfl
  -- at the finish
  have last : startSlope 0.3025 < 0 := by
    have e1 : log gX = 2 * log 0.87 := by
      rw [g, show (0.7569 : ℝ) = 0.87 ^ 2 by norm_num, log_pow]; norm_num
    have e2 : log (0.3025 : ℝ) = 2 * log 0.55 := by
      rw [show (0.3025 : ℝ) = 0.55 ^ 2 by norm_num, log_pow]; norm_num
    have b1 : log (0.87 : ℝ) ≤ -0.13 := (log_le_sub_one_of_pos (by norm_num)).trans (by norm_num)
    have b2 : log (0.55 : ℝ) ≤ -0.5976 := by
      have a : log (0.55 : ℝ) = log 1.1 - log 2 := by rw [← log_div (by norm_num) (by norm_num)]; norm_num
      have b : log (1.1 : ℝ) ≤ 0.0955 := by
        rw [log_le_iff_le_exp (by norm_num)]
        exact le_trans (by norm_num) (quadratic_le_exp_of_nonneg (by norm_num))
      have := log_two_gt_d9
      rw [a]; norm_num at this b ⊢; linarith
    have b3 : 0.05606 ≤ log (1.0594 : ℝ) :=
      le_trans (by norm_num) (one_sub_inv_le_log_of_pos (by norm_num))
    unfold startSlope
    rw [e1, e2, g, show (0.7569 : ℝ) + 0.3025 = 1.0594 by norm_num]
    norm_num at b1 b2 b3 ⊢
    linarith
  rcases hy.2.eq_or_lt with h | h
  · rw [h]; exact last
  -- it rises up to there
  have d : ∀ z ∈ Icc y 0.3025, HasDerivAt startSlope (log (gX + z) - log z + 1 / z - 2 / (gX + z) - 1 / (gX + z) ^ 2) z := by
    intro z hz
    have z0 : 0 < z := by have a := hy.1; have := hz.1; norm_num at a; linarith
    have T0 : 0 < gX + z := add_pos gX_pos z0
    have dT : HasDerivAt (fun z => gX + z) 1 z := (hasDerivAt_id z).const_add gX
    have a1 := (dT.sub_const 2).fun_mul (dT.log T0.ne')
    have a2 := ((hasDerivAt_id z).const_sub 1).fun_mul (hasDerivAt_log z0.ne')
    have a3 := dT.fun_inv T0.ne'
    have a4 := (((a1.add_const ((1 - gX) * log gX)).fun_add a2).fun_add a3)
    simp only [← one_div] at a4
    refine a4.congr_deriv ?_
    simp only [id]
    field_simp; ring
  obtain ⟨z, hz, eq⟩ := exists_hasDerivAt_eq_slope startSlope _ h
    (fun x hx => (d x hx).continuousAt.continuousWithinAt) fun x hx => d x ⟨hx.1.le, hx.2.le⟩
  have pos : 0 < log (gX + z) - log z + 1 / z - 2 / (gX + z) - 1 / (gX + z) ^ 2 := by
    have a := hy.1; have b := hz.1; have c := hz.2
    norm_num at a c
    have z0 : 0 < z := by linarith
    have g' : gX = 7569 / 10000 := by rw [g]; norm_num
    have T1 : 0.8569 ≤ gX + z := by rw [g']; norm_num; linarith
    have T0 : 0 < gX + z := by linarith
    have k1 := one_sub_inv_le_log_of_pos (show 0 < (gX + z) / z by positivity)
    rw [log_div T0.ne' z0.ne', inv_div] at k1
    have k2 : z / (gX + z) ≤ 0.29 := by rw [div_le_iff₀ T0, g']; norm_num; linarith
    have k3 : 3.3 ≤ 1 / z := by rw [le_div_iff₀ z0]; norm_num; linarith
    have k4 : 2 / (gX + z) ≤ 2.3341 := by rw [div_le_iff₀ T0]; norm_num at T1 ⊢; linarith
    have k5 : 1 / (gX + z) ^ 2 ≤ 1.3621 := by
      have : (0.8569 : ℝ) ^ 2 ≤ (gX + z) ^ 2 := pow_le_pow_left₀ (by norm_num) T1 2
      rw [div_le_iff₀ (by positivity)]; norm_num at this ⊢; linarith
    norm_num at k2 k3 k4 k5
    simp only [one_div]
    linarith
  rw [eq] at pos
  have := (div_pos_iff_of_pos_right (sub_pos.mpr h)).mp pos
  linarith

/-! ## Bounds -/

/-- `A ≥ x`, and `log A ≥ log x`. -/
lemma gL_low {y t : ℝ} (hy : 0 < y) (ht : 0 < t) : log gX ≤ gL y t := by
  have := log_le_log (rpow_pos_of_pos gX_pos t) (show gX ^ t ≤ gP y t by
    unfold gP; linarith [rpow_pos_of_pos hy t])
  rw [log_rpow gX_pos] at this
  rw [gL, le_div_iff₀ ht]; linarith

/-- `A ≥ T (1 - (θ - 1) log 2)`. -/
lemma gA_low {y t : ℝ} (hy : 0 < y) (ht : 1 ≤ t) : (gX + y) * (1 - (t - 1) * log 2) ≤ exp (gL y t) := by
  have t0 : 0 < t := by linarith
  have T0 : 0 < gX + y := add_pos gX_pos hy
  have m := (convexOn_rpow ht).2 (mem_Ici.mpr gX_pos.le) (mem_Ici.mpr hy.le) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
  simp only [smul_eq_mul] at m
  have e : (1 / 2 * gX + 1 / 2 * y) ^ t = (gX + y) ^ t * (1 / 2) ^ t := by
    rw [← mul_rpow T0.le (by norm_num)]; congr 1; ring
  rw [e] at m
  have h2 := rpow_pos_of_pos (show (0 : ℝ) < 1 / 2 by norm_num) t
  have hT := rpow_pos_of_pos T0 t
  have k := log_le_log (mul_pos hT h2) (show (gX + y) ^ t * (1 / 2) ^ t ≤ 1 / 2 * gP y t by unfold gP; linarith)
  have half : log (1 / 2 : ℝ) = -log 2 := by rw [one_div, log_inv]
  rw [log_mul hT.ne' h2.ne', log_rpow T0, log_rpow (by norm_num), log_mul (by norm_num) (gP_pos hy t).ne', half] at k
  have l2 : 0 < log 2 := log_pos (by norm_num)
  have L : log (gX + y) - (t - 1) * log 2 ≤ gL y t := by
    rw [gL, le_div_iff₀ t0]
    have := mul_nonneg (mul_nonneg (sub_nonneg.mpr ht) l2.le) (sub_nonneg.mpr ht)
    nlinarith
  have a := exp_le_exp.mpr L
  rw [sub_eq_add_neg, exp_add, exp_log T0] at a
  have b := add_one_le_exp (-((t - 1) * log 2))
  exact (mul_le_mul_of_nonneg_left (by linarith) T0.le).trans a

lemma gumbel_from (t : ℝ) (ht : 1 < t) : gumbelRow 0.1 t < 0 := by
  have g : gX = 7569 / 10000 := by unfold gX; norm_num
  have y0 : (0 : ℝ) < 0.1 := by norm_num
  have A0 := exp_pos (gL 0.1 t)
  have a := gA_low y0 ht.le
  have b := gL_low (t := t) y0 (by linarith)
  have c := (exp_le_exp.mpr b)
  rw [exp_log gX_pos] at c
  have d : log (t - 1 + exp (gL 0.1 t)) ≤ gL 0.1 t + (t - 1) / gX := by
    have k := log_le_sub_one_of_pos (show 0 < (t - 1 + exp (gL 0.1 t)) / exp (gL 0.1 t) by
      exact div_pos (by linarith) A0)
    rw [log_div (by linarith) A0.ne', log_exp, add_div, div_self A0.ne'] at k
    have := div_le_div_of_nonneg_left (show 0 ≤ t - 1 by linarith) gX_pos c
    linarith
  -- `log (x / y) > T log 2 + 1 / x`
  have l : 2.02 ≤ log gX - log 0.1 := by
    have e := exp_one_lt_d9
    have p := exp_pos (1 : ℝ)
    rw [← log_div gX_pos.ne' y0.ne']
    have k := one_sub_inv_le_log_of_pos (show 0 < gX / 0.1 / (exp 1 * exp 1) by have := gX_pos; positivity)
    rw [log_div (div_pos gX_pos y0).ne' (by positivity), log_mul p.ne' p.ne', log_exp, inv_div] at k
    have q : exp 1 * exp 1 / (gX / 0.1) ≤ 0.98 := by
      rw [div_le_iff₀ (div_pos gX_pos y0), g]; norm_num at e ⊢; nlinarith
    norm_num at q k ⊢; linarith
  have l2 := log_two_lt_d9
  have i : 1 / gX ≤ 1.3213 := by rw [div_le_iff₀ gX_pos, g]; norm_num
  have m : (gX + 0.1) * log 2 + (log 0.1 - log gX) + 1 / gX < 0 := by
    rw [g] at i ⊢; norm_num at l2 i l ⊢
    rw [g] at l; linarith
  have n := mul_neg_of_pos_of_neg (show 0 < t - 1 by linarith) m
  have o := mul_le_mul_of_nonneg_left b (show 0 ≤ 2 * (t - 1) by linarith)
  have r : (t - 1) / gX = (t - 1) * (1 / gX) := by ring
  rw [r] at d
  unfold gumbelRow
  nlinarith

lemma gumbel_far {y t : ℝ} (hy : y ∈ Icc (0.1 : ℝ) 0.3025) (ht : 1 ≤ t) :
    gumbelRow y t ≤ log (1 + t) - 0.6 * t + 10 := by
  have g : gX = 7569 / 10000 := by unfold gX; norm_num
  obtain ⟨h1, h2⟩ := hy
  norm_num at h1 h2
  have y0 : 0 < y := by linarith
  have t0 : 0 < t := by linarith
  have b := gL_low (t := t) y0 t0
  have c := (exp_le_exp.mpr b)
  rw [exp_log gX_pos] at c
  -- `A ≤ 2`
  have P1 : gP y t ≤ 1.0594 := by
    have a1 := rpow_le_rpow_of_exponent_ge gX_pos (by rw [g]; norm_num) ht
    have a2 := rpow_le_rpow_of_exponent_ge y0 (by linarith) ht
    rw [rpow_one] at a1 a2
    unfold gP; rw [g] at a1; rw [g]; norm_num; linarith
  have L1 : gL y t ≤ log 2 := by
    rw [gL, div_le_iff₀ t0]
    have := log_le_log (gP_pos y0 t) (P1.trans (show (1.0594 : ℝ) ≤ 2 by norm_num))
    nlinarith [log_pos (show (1 : ℝ) < 2 by norm_num)]
  have A2 : exp (gL y t) ≤ 2 := by have := exp_le_exp.mpr L1; rwa [exp_log two_pos] at this
  have d := log_le_log (show 0 < t - 1 + exp (gL y t) by linarith [exp_pos (gL y t)])
    (show t - 1 + exp (gL y t) ≤ 1 + t by linarith)
  have o := mul_le_mul_of_nonneg_left b (show 0 ≤ 2 * t - 1 by linarith)
  have r : log y - log gX ≤ -0.6 := by
    rw [← log_div y0.ne' gX_pos.ne']
    refine (log_le_sub_one_of_pos (div_pos y0 gX_pos)).trans ?_
    have : y / gX ≤ 0.4 := by rw [div_le_iff₀ gX_pos, g]; norm_num; linarith
    norm_num at this ⊢; linarith
  -- `log (1 / y) ≤ 9`
  have v := one_sub_inv_le_log_of_pos y0
  have v' : y⁻¹ ≤ 10 := by rw [inv_le_comm₀ y0 (by norm_num)]; norm_num; linarith
  have u := mul_le_mul_of_nonneg_left r t0.le
  unfold gumbelRow
  norm_num at u ⊢
  linarith

/-- **Theorem 4 (c)** of copulas.rst, the Gumbel. -/
theorem four_c_gumbel : SwapsIn gumbel 1 := by
  have g : gX = 7569 / 10000 := by unfold gX; norm_num
  have y0 : ∀ y ∈ Icc (0.1 : ℝ) 0.3025, 0 < y := fun y hy => by have := hy.1; norm_num at this; linarith
  obtain ⟨T, T0, hT⟩ := far_fall (m := 0.6) (by norm_num) 10
  have zero : ∀ y ∈ Icc (0.1 : ℝ) 0.3025, gumbelRow y 1 = 0 := fun y hy => by
    have T0 : 0 < gX + y := add_pos gX_pos (y0 y hy)
    have eL : gL y 1 = log (gX + y) := by simp [gL, gP]
    rw [gumbelRow, eL, exp_log T0]
    norm_num
  obtain ⟨e, e0, near⟩ := near_of_slope (g := gumbelRow) (D := gumbelSlope) (a := 0.1) (b := 0.3025) (t0 := 1) zero
    (fun s hs t ht => gumbelRow_slope (y0 s hs) ht.1)
    (gumbelRow_cont (R := Icc 0.1 0.3025 ×ˢ Icc 1 (1 + 1)) fun p hp => ⟨y0 _ hp.1, hp.2.1⟩).2
    fun s hs => by rw [gumbelSlope_one (y0 s hs)]; exact startSlope_neg hs
  have swp := swap (g := gumbelRow) (T := max T 1) (p := 0.1) (q := 0.3025) e0
    (gumbelRow_cont (R := Icc 0.1 0.3025 ×ˢ Icc (1 + e) (max T 1)) fun p hp =>
      ⟨y0 _ hp.1, by linarith [hp.2.1]⟩).1 zero near
    (fun y hy t ht => by
      have := gumbel_far hy ((le_max_right _ _).trans ht)
      have := hT t ((le_max_left _ _).trans ht)
      linarith)
    (by norm_num) (by norm_num) gumbel_from ⟨1.5, by norm_num, ?_⟩
  · have mem : ∀ x : ℝ, 0 < x → exp (-x) ∈ Ioo (0 : ℝ) 1 := fun x hx => ⟨exp_pos _, exp_below_one (by linarith)⟩
    obtain ⟨⟨y, hy, -, h⟩, k⟩ := swp
    exact ⟨⟨_, mem _ gX_pos, _, mem _ (y0 y hy), h.congr fun t ht => gumbelRow_like (y0 y hy) ht⟩,
      _, mem _ gX_pos, _, mem _ (show (0 : ℝ) < 0.3025 by norm_num), k.congr fun t ht =>
        gumbelRow_like (by norm_num) ht⟩
  · -- the finish: `A^3 = P^2`
    have p15 : ∀ z : ℝ, 0 < z → (z ^ 2) ^ (1.5 : ℝ) = z ^ 3 := fun z hz => by
      rw [← rpow_natCast z 2, ← rpow_mul hz.le, ← rpow_natCast z 3]; norm_num
    have P : gP 0.3025 1.5 = 0.87 ^ 3 + 0.55 ^ 3 := by
      unfold gP gX
      rw [show (0.7569 : ℝ) = 0.87 ^ 2 by norm_num, show (0.3025 : ℝ) = 0.55 ^ 2 by norm_num,
        p15 _ (by norm_num), p15 _ (by norm_num)]
    set L := gL 0.3025 1.5 with hL
    have A3 : exp L ^ 3 = (0.87 ^ 3 + 0.55 ^ 3) ^ 2 := by
      rw [← exp_natCast_mul, hL, gL, P, show ((3 : ℕ) : ℝ) * (log (0.87 ^ 3 + 0.55 ^ 3) / 1.5)
        = log ((0.87 ^ 3 + 0.55 ^ 3) ^ 2) by rw [log_pow]; push_cast; ring, exp_log (by positivity)]
    have p0 := exp_pos L
    have A1 : exp L ≤ 0.8796 := by
      by_contra k; push Not at k
      have := pow_lt_pow_left₀ k (by norm_num) (show 3 ≠ 0 by norm_num)
      rw [A3] at this; norm_num at this
    have A2 : 0.8795 ≤ exp L := by
      by_contra k; push Not at k
      have := pow_lt_pow_left₀ k p0.le (show 3 ≠ 0 by norm_num)
      rw [A3] at this; norm_num at this
    have e1 : log gX + log 0.3025 = 2 * log 0.4785 := by
      rw [← log_mul gX_pos.ne' (by norm_num), g, show (2 : ℝ) * log 0.4785 = log (0.4785 ^ 2) by
        rw [log_pow]; norm_num]
      norm_num
    have r := one_sub_inv_le_log_of_pos (show 0 < 0.4785 * (0.5 + exp L) / exp L ^ 2 by positivity)
    rw [log_div (by positivity) (by positivity), log_mul (by norm_num) (by positivity), log_pow, log_exp, inv_div] at r
    have s : exp L ^ 2 / (0.4785 * (0.5 + exp L)) ≤ 1.1726 := by
      rw [div_le_iff₀ (by positivity)]
      have : exp L ^ 2 ≤ 0.8796 ^ 2 := pow_le_pow_left₀ p0.le A1 2
      norm_num at this A2 ⊢; linarith
    unfold gumbelRow
    rw [← hL, e1, g]
    norm_num at A1 A2 r s ⊢
    linarith

end Surpyval.CopulasTwoBest

#print axioms Surpyval.CopulasTwoBest.four_c_gumbel
