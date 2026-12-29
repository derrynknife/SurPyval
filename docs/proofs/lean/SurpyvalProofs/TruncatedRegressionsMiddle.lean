import SurpyvalProofs.TruncatedRegressionsRightOnly

/-!
# The sign at the next covariate is not needed

The example at the end of Corollary 10 (c) of `docs/proofs/truncated_regressions.rst`. Every unit is watched from the start and in the data because it failed by 10. With the covariate -1 five units failed at 2 and five at 4, with 1 the same,
and one with 0 failed at 9. Wherever the two curves are near their highest value the unit in the middle has a `middles` below 0, and yet there is a best answer.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-- A failure at `x`, watched from the start, in the data because it came by 10. -/
noncomputable def byTenAt (x n z : ℝ) : PHRow 1 := ⟨⟨.failedAt x, 0, ((10 : ℝ) : WithTop ℝ), n⟩, fun _ => z⟩

noncomputable def middleRows : List (PHRow 1) := [byTenAt 2 5 (-1), byTenAt 4 5 (-1), byTenAt 9 1 0, byTenAt 2 5 1, byTenAt 4 5 1]

lemma byTenAt_legal {x n z : ℝ} (hx : 0 < x) (hx' : x ≤ 10) (hn : 0 < n) : (byTenAt x n z).row.Legal := ⟨hn, le_rfl, hx, WithTop.coe_le_coe.2 hx'⟩

lemma middleRows_all {P : PHRow 1 → Prop} (h : ∀ x n z : ℝ, 0 < x → x < 10 → 0 < n → P (byTenAt x n z)) : ∀ r ∈ middleRows, P r := by
  intro r hr
  simp only [middleRows, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl | rfl | rfl | rfl <;> exact h _ _ _ (by norm_num) (by norm_num) (by norm_num)

lemma middle_rare {x n z b : ℝ} (hx : 0 < x) (hb : 0 < b) : (byTenAt x n z).row.rare b = n * (log b - b * log (10 / x) - log x) := right_only_rare hx (by norm_num) hb

/-- With the cumulative hazard `H` at the age 10. -/
lemma middle_adds {x n z b H : ℝ} (hx : 0 < x) (hb : 0 < b) (hH : 0 < H) :
    (byTenAt x n z).row.adds b (b * (H / 10 ^ b)) = n * (log b - b * log (10 / x) - log x) + n * (log H - H * exp (-(b * log (10 / x))) - log (1 - exp (-H))) := by
  have p10 : (0 : ℝ) < 10 ^ b := rpow_pos_of_pos (by norm_num) b
  show n * (1 * (log (b * (H / 10 ^ b)) + b * log x - log x) - b * (H / 10 ^ b) * cum 0 x b + 0 - log (1 - exp (-(b * (H / 10 ^ b) * cum 0 10 b)))) = _
  have e1 : b * (H / 10 ^ b) * cum 0 10 b = H := by rw [cum_from_zero hb]; field_simp
  have e2 : b * (H / 10 ^ b) * cum 0 x b = H * exp (-(b * log (10 / x))) := by
    have : exp (-(b * log (10 / x))) = x ^ b / 10 ^ b := by rw [log_div (by norm_num) hx.ne', power_eq hx, power_eq (by norm_num), ← exp_sub]; ring_nf
    rw [cum_from_zero hb, this]; field_simp
  rw [e1, e2, log_mul hb.ne' (div_pos hH p10).ne', log_div hH.ne' p10.ne', log_rpow (by norm_num), log_div (by norm_num) hx.ne']; ring

/-- The curve of either end, less the logs of the ages. -/
lemma middle_curve {z b H : ℝ} (hz : z = 1 ∨ z = -1) (hb : 0 < b) (hH : 0 < H) :
    lineLimit middleRows z b (H / 10 ^ b) = 21 * log b - b * (10 * log (10 / 2) + 10 * log (10 / 4) + log (10 / 9)) +
      (5 * (log H - H * exp (-(b * log (10 / 2))) - log (1 - exp (-H))) + 5 * (log H - H * exp (-(b * log (10 / 4))) - log (1 - exp (-H)))) - (10 * log 2 + 10 * log 4 + log 9) := by
  have zz : ∀ x n z : ℝ, zOf (byTenAt x n z) = z := fun _ _ _ => rfl
  simp only [lineLimit, middleRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, zz]
  rcases hz with rfl | rfl
  · rw [ite_eq_right (by norm_num), ite_eq_right (by norm_num), ite_eq_right (by norm_num), ite_eq_left rfl, ite_eq_left rfl, middle_adds (by norm_num) hb hH, middle_adds (by norm_num) hb hH,
      middle_rare (by norm_num) hb, middle_rare (by norm_num) hb, middle_rare (by norm_num) hb]; ring
  · rw [ite_eq_left rfl, ite_eq_left rfl, ite_eq_right (by norm_num), ite_eq_right (by norm_num), ite_eq_right (by norm_num), middle_adds (by norm_num) hb hH, middle_adds (by norm_num) hb hH,
      middle_rare (by norm_num) hb, middle_rare (by norm_num) hb, middle_rare (by norm_num) hb]; ring

/-- A ceiling over all rates. -/
lemma middle_ceiling {z b lam : ℝ} (hz : z = 1 ∨ z = -1) (hb : 0 < b) (hlam : 0 < lam) :
    lineLimit middleRows z b lam ≤ 21 * log b - 12.72 * b - 10 + 5 * (exp (-(b * log (10 / 2))) + exp (-(b * log (10 / 4)))) - (10 * log 2 + 10 * log 4 + log 9) := by
  have p10 : (0 : ℝ) < 10 ^ b := rpow_pos_of_pos (by norm_num) b
  set H := lam * 10 ^ b with hHdef
  have hH : 0 < H := mul_pos hlam p10
  have e : lam = H / 10 ^ b := by rw [hHdef]; field_simp
  rw [e, middle_curve hz hb hH]
  set u := exp (-(b * log (10 / 2))) with hu
  set v := exp (-(b * log (10 / 4))) with hv
  have u0 : 0 < u := exp_pos _
  have v0 : 0 < v := exp_pos _
  -- `H / (1 - e^-H) ≤ 1 + H`
  have s0 : 0 < 1 - exp (-H) := by have := exp_lt_one_iff.2 (show -H < 0 by linarith); linarith
  have k1 : log H - log (1 - exp (-H)) ≤ log (1 + H) := by
    rw [← log_div hH.ne' s0.ne']
    refine log_le_log (div_pos hH s0) ((div_le_iff₀ s0).2 ?_)
    have := add_one_le_exp H
    have E : exp (-H) * exp H = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos (-H)]
  have k2 := log_le_sub_one_of_pos (show 0 < (1 + H) * ((u + v) / 2) by positivity)
  rw [log_mul (by linarith) (by positivity)] at k2
  have k3 : -(b * log (10 / 2)) + -(b * log (10 / 4)) ≤ 2 * log ((u + v) / 2) := by
    have h1 : log (u * v) = -(b * log (10 / 2)) + -(b * log (10 / 4)) := by rw [log_mul u0.ne' v0.ne', hu, hv, log_exp, log_exp]
    have h2 : 2 * log ((u + v) / 2) = log (((u + v) / 2) ^ 2) := by rw [log_pow]; norm_num
    rw [← h1, h2]
    exact log_le_log (mul_pos u0 v0) (by nlinarith [sq_nonneg (u - v)])
  have n : (12.72 : ℝ) ≤ 5 * log (10 / 2) + 5 * log (10 / 4) + log (10 / 9) := by dyadic_interval [prec := 60]
  have k4 := mul_le_mul_of_nonneg_left n hb.le
  linarith

/-- The curves are below -17 everywhere (less the logs of the ages). -/
lemma middle_low {z b lam : ℝ} (hz : z = 1 ∨ z = -1) (hb : 0 < b) (hlam : 0 < lam) :
    lineLimit middleRows z b lam ≤ -17 - (10 * log 2 + 10 * log 4 + log 9) ∧ (6 ≤ b → lineLimit middleRows z b lam ≤ -40 - (10 * log 2 + 10 * log 4 + log 9)) := by
  have c := middle_ceiling hz hb hlam
  have l5 : 0 < log (10 / 2) := log_pos (by norm_num)
  have l25 : 0 < log (10 / 4) := log_pos (by norm_num)
  have fall : ∀ b0 : ℝ, b0 ≤ b → exp (-(b * log (10 / 2))) ≤ exp (-(b0 * log (10 / 2))) ∧ exp (-(b * log (10 / 4))) ≤ exp (-(b0 * log (10 / 4))) := fun b0 h0 =>
    ⟨exp_le_exp.2 (by have := mul_le_mul_of_nonneg_right h0 l5.le; linarith), exp_le_exp.2 (by have := mul_le_mul_of_nonneg_right h0 l25.le; linarith)⟩
  have steep : 1 ≤ b → 5 * (exp (-(b * log (10 / 2))) + exp (-(b * log (10 / 4)))) ≤ 3.01 := fun h1 => by
    obtain ⟨f1, f2⟩ := fall 1 h1
    have : 5 * (exp (-(1 * log (10 / 2))) + exp (-(1 * log (10 / 4)))) ≤ 3.01 := by dyadic_interval [prec := 60]
    linarith
  constructor
  · rcases le_total 1 b with h1 | h1
    · have k := log_le_sub_one_of_pos (show 0 < b / 1.66 by positivity)
      rw [log_div hb.ne' (by norm_num)] at k
      have n : log 1.66 ≤ 0.507 := by dyadic_interval [prec := 60]
      have := steep h1
      have k2 : 21 * (b / 1.66) ≤ 12.72 * b := by
        have : 21 * (b / 1.66) = 21 / 1.66 * b := by ring
        rw [this]; exact mul_le_mul_of_nonneg_right (by norm_num) hb.le
      linarith
    · rcases le_total 0.5 b with h2 | h2
      · obtain ⟨f1, f2⟩ := fall 0.5 h2
        have : 5 * (exp (-(0.5 * log (10 / 2))) + exp (-(0.5 * log (10 / 4)))) ≤ 5.41 := by dyadic_interval [prec := 60]
        have k := log_le_sub_one_of_pos hb
        linarith
      · obtain ⟨f1, f2⟩ := fall 0 hb.le
        rw [zero_mul, neg_zero, exp_zero] at f1 f2
        have k := log_le_sub_one_of_pos (show 0 < b / 0.5 by positivity)
        rw [log_div hb.ne' (by norm_num)] at k
        have n : log 0.5 ≤ -0.69 := by dyadic_interval [prec := 60]
        have k2 : b / 0.5 = 2 * b := by ring
        have k3 : log b ≤ -1.69 + 2 * b := by rw [k2] at k; linarith
        have k4 : 5 * (exp (-(b * log (10 / 2))) + exp (-(b * log (10 / 4)))) ≤ 10 := by linarith
        linarith
  · intro h6
    have := steep (by linarith)
    have k := log_le_sub_one_of_pos (show 0 < b / 6 by positivity)
    rw [log_div hb.ne' (by norm_num)] at k
    have n : log 6 ≤ 1.8 := by dyadic_interval [prec := 60]
    linarith

/-- **Corollary 10 (c)** of truncated_regressions.rst, "this is not needed". The two ends are 1 and -1, and the next covariate is 0. The curve of each end reaches -23 at the shape 1.4 (less the logs of the ages), and from the shape 6 on both
are below -40; for every shape up to 6 the `middles` of the unit with the covariate 0 is below 0. So wherever a curve is near its highest value that sign is below 0. And there is a best answer. -/
theorem line_sign_not_needed :
    (∀ z, z = 1 ∨ z = -1 → ∃ lam, 0 < lam ∧ -23 - (10 * log 2 + 10 * log 4 + log 9) ≤ lineLimit middleRows z 1.4 lam) ∧
    (∀ s z b lam, IsEnd middleRows s z → 6 ≤ b → 0 < lam → lineLimit middleRows z b lam ≤ -40 - (10 * log 2 + 10 * log 4 + log 9)) ∧
    (∀ b, 0 < b → b ≤ 6 → (middleRows.map fun r => if zOf r = 0 then r.row.middles b else 0).sum < 0) ∧ ∃ a b g, IsPHBest middleRows a b g := by
  have ends : ∀ s z, IsEnd middleRows s z → z = 1 ∨ z = -1 := fun s z he => by
    obtain ⟨hs, ⟨r, hr, e⟩, h0⟩ := he
    simp only [middleRows, List.mem_cons, List.not_mem_nil, or_false] at hr
    have u1 := h0 (byTenAt 2 5 1) (by simp [middleRows])
    have u2 := h0 (byTenAt 2 5 (-1)) (by simp [middleRows])
    have e1 : zOf (byTenAt 2 5 1) = 1 := rfl
    have e2 : zOf (byTenAt 2 5 (-1)) = -1 := rfl
    rw [e1] at u1; rw [e2] at u2
    rcases hr with rfl | rfl | rfl | rfl | rfl
    · exact Or.inr e.symm
    · exact Or.inr e.symm
    · have : z = 0 := e.symm
      rw [this] at u1 u2
      rcases hs with h | h
      · rw [h] at u1; norm_num at u1
      · rw [h] at u2; norm_num at u2
    · exact Or.inl e.symm
    · exact Or.inl e.symm
  have legal : ∀ r ∈ middleRows, r.row.Legal := middleRows_all fun x n z h1 h2 h3 => byTenAt_legal h1 h2.le h3
  refine ⟨fun z hz => ⟨5 / 10 ^ (1.4 : ℝ), by positivity, ?_⟩, fun s z b lam he hb hl => (middle_low (ends s z he) (by linarith) hl).2 hb, fun b hb h6 => ?_, ?_⟩
  · rw [middle_curve hz (by norm_num) (by norm_num)]
    have : (-23 : ℝ) ≤ 21 * log 1.4 - 1.4 * (10 * log (10 / 2) + 10 * log (10 / 4) + log (10 / 9)) +
      (5 * (log 5 - 5 * exp (-(1.4 * log (10 / 2))) - log (1 - exp (-5))) + 5 * (log 5 - 5 * exp (-(1.4 * log (10 / 4))) - log (1 - exp (-5)))) := by dyadic_interval [prec := 60]
    linarith
  · have zz : ∀ x n z : ℝ, zOf (byTenAt x n z) = z := fun _ _ _ => rfl
    simp only [middleRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, zz]
    rw [ite_eq_right (by norm_num), ite_eq_right (by norm_num), ite_eq_left trivial, ite_eq_right (by norm_num), ite_eq_right (by norm_num)]
    show 0 + (0 + (1 * (((10 : ℝ) ^ b + 0 ^ b) / 2 - (9 ^ b + 9 ^ b) / 2) + (0 + (0 + 0)))) < 0
    rw [zero_rpow hb.ne']
    have e : (9 : ℝ) ^ b = 10 ^ b * 0.9 ^ b := by rw [← mul_rpow (by norm_num) (by norm_num)]; norm_num
    have low : (0.53 : ℝ) < 0.9 ^ b := by
      have h1 : (0.9 : ℝ) ^ (6 : ℝ) ≤ 0.9 ^ b := rpow_le_rpow_of_exponent_ge (by norm_num) (by norm_num) h6
      have h2 : (0.53 : ℝ) < 0.9 ^ (6 : ℝ) := by rw [show (6 : ℝ) = ((6 : ℕ) : ℝ) by norm_num, rpow_natCast]; norm_num
      linarith
    have p10 : (0 : ℝ) < 10 ^ b := rpow_pos_of_pos (by norm_num) b
    rw [e]; nlinarith
  · have inside : ∀ r ∈ middleRows, r.row.StartsInside := middleRows_all fun x n z h1 h2 h3 => h1
    refine (line_best_iff legal inside (middleRows_all fun x n z h1 h2 h3 => WithTop.coe_ne_top) ⟨byTenAt 2 5 1, by simp [middleRows], byTenAt 2 5 (-1), by simp [middleRows], ?_⟩ ?_ ?_).2 ?_
    · show (1 : ℝ) ≠ -1; norm_num
    · rintro ⟨theta, hw⟩
      have := ((hw (byTenAt 2 5 1) (by simp [middleRows])).1 (show (0 : ℝ) < 2 by norm_num) rfl).1
      exact absurd this WithTop.coe_ne_top
    · rintro ⟨c, kappa, hr⟩
      have h1 := (hr (byTenAt 2 5 1) (by simp [middleRows])).2 (WithTop.coe_lt_coe.2 (by norm_num))
      have h2 := (hr (byTenAt 4 5 1) (by simp [middleRows])).1
      have h2 : (4 : ℝ) ≤ exp (c + kappa ⬝ᵥ fun _ => 1) := h2
      have h1 : exp (c + kappa ⬝ᵥ fun _ => 1) ≤ 2 := h1
      linarith
    · refine ⟨scaleOf (2, log (2 * (8 / 10 ^ (2 : ℝ)))), 2, 0, scaleOf_pos (p := (2, log (2 * (8 / 10 ^ (2 : ℝ))))) (by norm_num), by norm_num, fun s z b lam he hb hl => (middle_low (ends s z he) hb hl).1.trans ?_⟩
      rw [phLogLik_eq_adds legal (e := (2, log (2 * (8 / 10 ^ (2 : ℝ))), 0)) (by norm_num)]
      have e : ∀ x n z : ℝ, atRow (byTenAt x n z) (log (2 * (8 / 10 ^ (2 : ℝ))), 0) = log (2 * (8 / 10 ^ (2 : ℝ))) := fun x n z => by simp [atRow]
      simp only [allAdds, middleRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, e]
      rw [exp_log (by positivity), middle_adds (by norm_num) (by norm_num) (by norm_num), middle_adds (by norm_num) (by norm_num) (by norm_num), middle_adds (by norm_num) (by norm_num) (by norm_num),
        middle_adds (by norm_num) (by norm_num) (by norm_num), middle_adds (by norm_num) (by norm_num) (by norm_num)]
      have : (-15.1 : ℝ) ≤ 21 * log 2 - 2 * (10 * log (10 / 2) + 10 * log (10 / 4) + log (10 / 9)) + (10 * (log 8 - 8 * exp (-(2 * log (10 / 2))) - log (1 - exp (-8))) +
        10 * (log 8 - 8 * exp (-(2 * log (10 / 4))) - log (1 - exp (-8))) + (log 8 - 8 * exp (-(2 * log (10 / 9))) - log (1 - exp (-8)))) := by dyadic_interval [prec := 60]
      linarith

#print axioms line_sign_not_needed

end Surpyval
