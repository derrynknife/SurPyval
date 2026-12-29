import SurpyvalProofs.CopulasTwoBestFrank

/-!
# Data with two best answers: the Joe

`docs/proofs/copulas.rst`, Theorem 4 (c), by the swap: `1 - u = 1/4`, and `1 - v = b` from 1 (a limit of
rows) down to `1/2`.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasTwoBest

open CopulasRows

/-- `S = a^θ + b^θ - (a b)^θ` for `a = 1/4`. -/
noncomputable def joeS (b t : ℝ) : ℝ := (1 / 4) ^ t + b ^ t - (1 / 4) ^ t * b ^ t

/-- Its slope in `θ`. -/
noncomputable def joeS' (b t : ℝ) : ℝ := (1 / 4) ^ t * log (1 / 4) + b ^ t * log b
  - ((1 / 4) ^ t * log (1 / 4) * b ^ t + (1 / 4) ^ t * (b ^ t * log b))

/-- The log-density on the row `(3/4, 1 - b)`. -/
noncomputable def joeRow (b t : ℝ) : ℝ :=
  (1 / t - 2) * log (joeS b t) + (t - 1) * log (1 / 4 * b) + log (t - 1 + joeS b t)

noncomputable def joeSlope (b t : ℝ) : ℝ := -(1 / t ^ 2) * log (joeS b t) + (1 / t - 2) * (joeS' b t / joeS b t)
  + log (1 / 4 * b) + (1 + joeS' b t) / (t - 1 + joeS b t)

lemma joeS_bounds {b t : ℝ} (hb : b ∈ Ioc (0 : ℝ) 1) (ht : 0 < t) : b ^ t ≤ joeS b t ∧ joeS b t ≤ 1 := by
  have a0 := rpow_pos_of_pos (show (0 : ℝ) < 1 / 4 by norm_num) t
  have a1 : (1 / 4 : ℝ) ^ t ≤ 1 := rpow_le_one (by norm_num) (by norm_num) ht.le
  have b1 : b ^ t ≤ 1 := rpow_le_one hb.1.le hb.2 ht.le
  unfold joeS
  constructor <;> nlinarith [mul_nonneg a0.le (sub_nonneg.mpr b1), mul_nonneg (sub_nonneg.mpr a1) (sub_nonneg.mpr b1)]

lemma joeS_pos {b t : ℝ} (hb : b ∈ Ioc (0 : ℝ) 1) (ht : 0 < t) : 0 < joeS b t :=
  (rpow_pos_of_pos hb.1 t).trans_le (joeS_bounds hb ht).1

lemma joeRow_like {b t : ℝ} (hb : b ∈ Ioo (0 : ℝ) 1) (ht : 1 ≤ t) :
    log ((joe t).like ⟨[3 / 4, 1 - b], []⟩) = joeRow b t := by
  have t0 : 0 < t := by linarith
  have q0 : (0 : ℝ) < 1 / 4 := by norm_num
  have a0 := rpow_pos_of_pos q0 t
  have b0 := rpow_pos_of_pos hb.1 t
  have a1 : (1 / 4 : ℝ) ^ t < 1 := rpow_lt_one q0.le (by norm_num) t0
  have b1 : b ^ t < 1 := rpow_lt_one hb.1.le hb.2 t0
  have S0 := joeS_pos ⟨hb.1, hb.2.le⟩ t0
  have ea : 1 - (3 / 4 : ℝ) = 1 / 4 := by norm_num
  have eb : 1 - (1 - b) = b := by ring
  have ee : exp (-(-log (1 - (1 / 4 : ℝ) ^ t) + (-log (1 - b ^ t) + 0))) = (1 - (1 / 4) ^ t) * (1 - b ^ t) := by
    rw [show -(-log (1 - (1 / 4 : ℝ) ^ t) + (-log (1 - b ^ t) + 0)) = log (1 - (1 / 4) ^ t) + log (1 - b ^ t) by ring,
      exp_add, exp_log (by linarith), exp_log (by linarith)]
  have eS : 1 - (1 - (1 / 4 : ℝ) ^ t) * (1 - b ^ t) = joeS b t := by unfold joeS; ring
  have like : (joe t).like ⟨[3 / 4, 1 - b], []⟩
      = (1 / 4 * b) ^ (t - 1) * joeS b t ^ (1 / t - 2) * (t - 1 + joeS b t) := by
    simp only [Gen.like, joe, rng, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.sum_cons,
      List.sum_nil, List.length_cons, List.length_nil, ea, eb, ee, eS]
    have poly : ∀ z : ℝ, (joePoly (1 / t) 1).eval z = z * (1 + z) - 1 / t * z * z := fun z => by
      simp [joePoly]
    show t * (1 / 4) ^ (t - 1) / (1 - (1 / 4) ^ t) * (t * b ^ (t - 1) / (1 - b ^ t) * 1)
      * (joeS b t ^ (1 / t) * (joePoly (1 / t) 1).eval ((1 - (1 / 4) ^ t) * (1 - b ^ t) / joeS b t) / t) = _
    rw [poly, mul_rpow q0.le hb.1.le, rpow_sub S0, show (joeS b t) ^ (2 : ℝ) = joeS b t ^ 2 by norm_cast]
    have n1 : 1 - (1 / 4 : ℝ) ^ t ≠ 0 := by linarith
    have n2 : 1 - b ^ t ≠ 0 := by linarith
    set A := (1 - (1 / 4 : ℝ) ^ t) with hA
    set B := (1 - b ^ t) with hB
    set S := joeS b t with hS
    have e : A * B = 1 - S := by linarith [eS]
    have S1 := S0.ne'
    have key : A * B / S * (1 + A * B / S) - 1 / t * (A * B / S) * (A * B / S)
        = A * B * (t - 1 + S) / (t * S ^ 2) := by
      field_simp
      linear_combination (t - 1) * e
    rw [key]
    field_simp
  have c1 := rpow_pos_of_pos (mul_pos q0 hb.1) (t - 1)
  have c2 := rpow_pos_of_pos S0 (1 / t - 2)
  rw [like, log_mul (mul_pos c1 c2).ne' (by linarith), log_mul c1.ne' c2.ne', log_rpow (mul_pos q0 hb.1), log_rpow S0,
    joeRow]
  ring

lemma half_mem {b : ℝ} (hb : b ∈ Icc (1 / 2 : ℝ) 1) : b ∈ Ioc (0 : ℝ) 1 := ⟨by linarith [hb.1], hb.2⟩

lemma joeRow_slope {b t : ℝ} (hb : b ∈ Ioc (0 : ℝ) 1) (ht : 1 ≤ t) : HasDerivAt (joeRow b) (joeSlope b t) t := by
  have t0 : 0 < t := by linarith
  have S0 := joeS_pos hb t0
  have da : HasDerivAt (fun t : ℝ => (1 / 4 : ℝ) ^ t) ((1 / 4) ^ t * log (1 / 4)) t :=
    (hasStrictDerivAt_const_rpow (by norm_num) t).hasDerivAt
  have db : HasDerivAt (fun t : ℝ => b ^ t) (b ^ t * log b) t := (hasStrictDerivAt_const_rpow hb.1 t).hasDerivAt
  have dS : HasDerivAt (joeS b) (joeS' b t) t := (da.fun_add db).fun_sub (da.fun_mul db)
  have d1 : HasDerivAt (fun t : ℝ => 1 / t - 2) (-(1 / t ^ 2)) t := by
    have := ((hasDerivAt_inv t0.ne').sub_const 2)
    simpa [one_div] using this
  have d2 := d1.fun_mul (dS.log S0.ne')
  have d3 : HasDerivAt (fun t : ℝ => (t - 1) * log (1 / 4 * b)) (1 * log (1 / 4 * b)) t :=
    ((hasDerivAt_id t).sub_const 1).mul_const _
  have d4 := (((hasDerivAt_id t).sub_const 1).fun_add dS).log (show t - 1 + joeS b t ≠ 0 by linarith)
  refine ((d2.fun_add d3).fun_add d4).congr_deriv ?_
  unfold joeSlope
  simp only [id]
  ring

lemma joe_parts {R : Set (ℝ × ℝ)} (hR : ∀ p ∈ R, p.1 ∈ Ioc (0 : ℝ) 1 ∧ 1 ≤ p.2) :
    ContinuousOn (fun p : ℝ × ℝ => joeS p.1 p.2) R ∧ ContinuousOn (fun p : ℝ × ℝ => joeS' p.1 p.2) R := by
  have f : ContinuousOn (fun p : ℝ × ℝ => p.1) R := continuous_fst.continuousOn
  have s : ContinuousOn (fun p : ℝ × ℝ => p.2) R := continuous_snd.continuousOn
  have a : ContinuousOn (fun p : ℝ × ℝ => (1 / 4 : ℝ) ^ p.2) R := continuousOn_const.rpow s fun p _ => Or.inl (by norm_num)
  have b : ContinuousOn (fun p : ℝ × ℝ => p.1 ^ p.2) R := f.rpow s fun p hp => Or.inl (hR p hp).1.1.ne'
  have lb : ContinuousOn (fun p : ℝ × ℝ => log p.1) R := f.log fun p hp => (hR p hp).1.1.ne'
  exact ⟨(a.add b).sub (a.mul b), ((a.mul continuousOn_const).add (b.mul lb)).sub
    (((a.mul continuousOn_const).mul b).add (a.mul (b.mul lb)))⟩

lemma joeRow_cont {R : Set (ℝ × ℝ)} (hR : ∀ p ∈ R, p.1 ∈ Ioc (0 : ℝ) 1 ∧ 1 ≤ p.2) :
    ContinuousOn (fun p : ℝ × ℝ => joeRow p.1 p.2) R ∧ ContinuousOn (fun p : ℝ × ℝ => joeSlope p.1 p.2) R := by
  obtain ⟨S, S'⟩ := joe_parts hR
  have f : ContinuousOn (fun p : ℝ × ℝ => p.1) R := continuous_fst.continuousOn
  have s : ContinuousOn (fun p : ℝ × ℝ => p.2) R := continuous_snd.continuousOn
  have t0 : ∀ p ∈ R, 0 < p.2 := fun p hp => by linarith [(hR p hp).2]
  have S0 : ∀ p ∈ R, 0 < joeS p.1 p.2 := fun p hp => joeS_pos (hR p hp).1 (t0 p hp)
  have lS : ContinuousOn (fun p : ℝ × ℝ => log (joeS p.1 p.2)) R := S.log fun p hp => (S0 p hp).ne'
  have i : ContinuousOn (fun p : ℝ × ℝ => 1 / p.2 - 2) R :=
    (continuousOn_const.div s fun p hp => (t0 p hp).ne').sub continuousOn_const
  have i2 : ContinuousOn (fun p : ℝ × ℝ => -(1 / p.2 ^ 2)) R :=
    (continuousOn_const.div (s.pow 2) fun p hp => (pow_pos (t0 p hp) 2).ne').neg
  have lab : ContinuousOn (fun p : ℝ × ℝ => log (1 / 4 * p.1)) R := (continuousOn_const.mul f).log fun p hp =>
    (mul_pos (by norm_num) (hR p hp).1.1).ne'
  have w : ContinuousOn (fun p : ℝ × ℝ => p.2 - 1 + joeS p.1 p.2) R := (s.sub continuousOn_const).add S
  have w0 : ∀ p ∈ R, p.2 - 1 + joeS p.1 p.2 ≠ 0 := fun p hp => by linarith [S0 p hp, (hR p hp).2]
  exact ⟨((i.mul lS).add ((s.sub continuousOn_const).mul lab)).add (w.log w0),
    (((i2.mul lS).add (i.mul (S'.div S fun p hp => (S0 p hp).ne'))).add lab).add
      ((continuousOn_const.add S').div w w0)⟩

/-- The slope at independence: `log (a b) - log S + 1 / S`, highest where `b = 1/2`, and below 0 there. -/
lemma joe_start {b : ℝ} (hb : b ∈ Icc (1 / 2 : ℝ) 1) : joeSlope b 1 < 0 := by
  have b0 : 0 < b := by linarith [hb.1]
  have eS : joeS b 1 = (1 + 3 * b) / 4 := by simp only [joeS, rpow_one]; ring
  have S0 : 0 < 1 + 3 * b := by linarith
  have e : joeSlope b 1 = log (1 / 4 * b) - log ((1 + 3 * b) / 4) + 4 / (1 + 3 * b) := by
    unfold joeSlope
    rw [eS]; field_simp; ring
  have l : log (1 / 4 * b) - log ((1 + 3 * b) / 4) = log (5 * b / (1 + 3 * b)) - log 5 := by
    rw [← log_div (by positivity) (by positivity), ← log_div (by positivity) (by norm_num)]
    congr 1; field_simp
  have k := log_le_sub_one_of_pos (show 0 < 5 * b / (1 + 3 * b) by positivity)
  have five : 1.6 < log 5 := by
    have : (8 : ℝ) < 5 * log 5 := by
      rw [show (5 : ℝ) * log 5 = log (5 ^ 5) by rw [log_pow]; norm_num, lt_log_iff_exp_lt (by norm_num)]
      have e8 : exp 8 = exp 1 ^ 8 := by rw [← exp_natCast_mul]; norm_num
      rw [e8]
      have := pow_le_pow_left₀ (exp_pos 1).le exp_one_lt_d9.le 8
      refine this.trans_lt (by norm_num)
    norm_num at this ⊢; linarith
  have m : 5 * b / (1 + 3 * b) - 1 + 4 / (1 + 3 * b) ≤ 1.6 := by
    have : 5 * b / (1 + 3 * b) - 1 + 4 / (1 + 3 * b) = (2 * b + 3) / (1 + 3 * b) := by field_simp; ring
    rw [this, div_le_iff₀ S0]
    have := hb.1; norm_num at this ⊢; linarith
  rw [e, l]; linarith

/-- **Theorem 4 (c)** of copulas.rst, the Joe. -/
theorem four_c_joe : SwapsIn joe 1 := by
  obtain ⟨T, T0, hT⟩ := far_fall (m := 0.6) (by norm_num) 1.4
  have l2 := log_two_gt_d9
  have l2' := log_two_lt_d9
  have quarter : log (1 / 4 : ℝ) = -(2 * log 2) := by
    rw [one_div, log_inv, show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]; norm_num
  have zero : ∀ b ∈ Icc (1 / 2 : ℝ) 1, joeRow b 1 = 0 := fun b hb => by simp only [joeRow]; norm_num
  obtain ⟨e, e0, near⟩ := near_of_slope (g := joeRow) (D := joeSlope) (a := 1 / 2) (b := 1) (t0 := 1) zero
    (fun s hs t ht => joeRow_slope (half_mem hs) ht.1)
    (joeRow_cont (R := Icc (1 / 2) 1 ×ˢ Icc 1 (1 + 1)) fun p hp => ⟨half_mem hp.1, hp.2.1⟩).2 fun s hs => joe_start hs
  have swp := swap (g := joeRow) (T := max T 1) (p := 1) (q := 1 / 2) e0
    (joeRow_cont (R := Icc (1 / 2) 1 ×ˢ Icc (1 + e) (max T 1)) fun p hp => ⟨half_mem hp.1, by linarith [hp.2.1]⟩).1 zero near
    (fun b hb t ht => by
      have t1 : 1 ≤ t := (le_max_right _ _).trans ht
      have t0 : 0 < t := by linarith
      have hb' := half_mem hb
      obtain ⟨S1, S2⟩ := joeS_bounds hb' t0
      have S0 := joeS_pos hb' t0
      have a := log_le_log (rpow_pos_of_pos hb'.1 t) S1
      rw [log_rpow hb'.1] at a
      have i : 1 / t ≤ 1 := (div_le_one t0).mpr t1
      have c := mul_le_mul_of_nonneg_left a (show 0 ≤ 2 - 1 / t by linarith)
      have c' : (2 - 1 / t) * (t * log b) = (2 * t - 1) * log b := by field_simp
      have d := log_le_log (show 0 < t - 1 + joeS b t by linarith) (show t - 1 + joeS b t ≤ 1 + t by linarith)
      have f := log_le_log (by norm_num) hb.1
      rw [one_div, log_inv] at f
      have g := hT t ((le_max_left _ _).trans ht)
      rw [c'] at c
      unfold joeRow
      rw [log_mul (by norm_num) hb'.1.ne', quarter]
      have k1 := mul_le_mul_of_nonneg_left f t0.le
      have k2 := mul_le_mul_of_nonneg_left l2.le t0.le
      have k3 : (1 / t - 2) * log (joeS b t) = -((2 - 1 / t) * log (joeS b t)) := by ring
      rw [k3]
      norm_num at l2 l2' g k2
      linarith)
    (by norm_num) (by norm_num) ?_ ⟨2, one_lt_two, ?_⟩
  · obtain ⟨⟨b, hb, ne, h⟩, k⟩ := swp
    have b1 : b < 1 := lt_of_le_of_ne hb.2 ne
    have b0 : 0 < b := by linarith [hb.1]
    exact ⟨⟨3 / 4, by norm_num, 1 - b, ⟨by linarith, by linarith⟩, h.congr fun t ht => joeRow_like ⟨b0, b1⟩ ht⟩,
      3 / 4, by norm_num, 1 - 1 / 2, by norm_num, k.congr fun t ht => joeRow_like (by norm_num) ht⟩
  · intro t ht
    have eS : joeS 1 t = 1 := by unfold joeS; rw [one_rpow]; ring
    unfold joeRow
    rw [eS, log_one, mul_one, quarter, show t - 1 + 1 = t by ring]
    have := log_le_sub_one_of_pos (show 0 < t by linarith)
    norm_num at l2 ⊢
    nlinarith
  · have eS : joeS (1 / 2) 2 = 19 / 64 := by unfold joeS; norm_num
    unfold joeRow
    rw [eS]
    have q : log (19 / 64) * 3 < 2 * (log (1 / 8) + log (83 / 64)) := by
      rw [← log_mul (by norm_num) (by norm_num), show log (19 / 64) * 3 = log ((19 / 64) ^ 3) by rw [log_pow]; push_cast; ring,
        show 2 * log (1 / 8 * (83 / 64)) = log ((1 / 8 * (83 / 64)) ^ 2) by rw [log_pow]; push_cast; ring]
      exact log_lt_log (by norm_num) (by norm_num)
    norm_num at q ⊢
    linarith

end Surpyval.CopulasTwoBest

#print axioms Surpyval.CopulasTwoBest.four_c_joe
