import SurpyvalProofs.RegressionsBentModels

/-!
# Two best answers under the odds of a normal law

Theorem 16 of `docs/proofs/regressions.rst`: `normalPO_two_best` and `lognormalPO_two_best`. Failures at six ages about a middle, `m + s u` with `u` one of -30, -2, -1, 1, 2 and 30, are met once with a covariate of 30 and once with one of 31 (`sixes`).

Turning the ages round about `m` gives the likelihood of another place (`turn_eq`). The places that are their own image have at most the likelihood of twelve ages from one normal law (`own_image_le`), and one place, near the page's, has more (`better`): that rests on bounds for twelve exponentials, which Lean works out in whole numbers.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsTwoBest

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave Surpyval.RegressionsModels Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsBentModels

/-! ## The data -/

/-- The six places of an age about the middle. -/
def six : Fin 6 → ℝ := ![-30, -2, -1, 1, 2, 30]

/-- The covariate of the two groups. -/
def cov : Fin 2 → ℝ := ![30, 31]

/-- Failures at `m + s u`, for the two groups. -/
def sixes (m s : ℝ) : Fin 2 × Fin 6 → SeenRow 1 := fun i => ⟨.failedAt (m + s * six i.2), 1, ![cov i.1]⟩

lemma sixes_legal (m s : ℝ) : ∀ i, (sixes m s i).Legal := fun _ => ⟨one_pos, trivial⟩

lemma sum_six (f : ℝ → ℝ) : ∑ j, f (six j) = f (-30) + f (-2) + f (-1) + f 1 + f 2 + f 30 := by
  simp [Fin.sum_univ_succ, six]; ring

lemma sum_all (f : ℝ → ℝ → ℝ) : ∑ i : Fin 2 × Fin 6, f (cov i.1) (six i.2) = ∑ j, f 30 (six j) + ∑ j, f 31 (six j) := by
  rw [Fintype.sum_prod_type, Fin.sum_univ_two]; rfl

/-! ## One exact failure under the odds -/

/-- `log b + λ + g_0`, without the curve. -/
lemma odds_exact (L : Law) (v c : ℝ) : log ((oddsCurve L).ψ' v) + logisticLaw.h ((oddsCurve L).ψ v + c) = L.h v + c - 2 * log (1 + L.F v * (exp c - 1)) := by
  have p := L.F_pos v; have q := one_sub L v; have e0 := exp_pos c
  have ez : exp ((oddsCurve L).ψ v + c) = L.F v / (1 - L.F v) * exp c := by
    show exp (log (L.F v) - log (1 - L.F v) + c) = _
    rw [exp_add, exp_sub, exp_log p, exp_log q]
  have pos : 0 < 1 + L.F v * (exp c - 1) := by nlinarith [mul_pos p e0]
  have e1 : 1 + exp ((oddsCurve L).ψ v + c) = (1 + L.F v * (exp c - 1)) / (1 - L.F v) := by rw [ez]; field_simp; ring
  show log (L.f v / (L.F v * (1 - L.F v))) + ((log (L.F v) - log (1 - L.F v) + c) - 2 * log (1 + exp ((oddsCurve L).ψ v + c))) = _
  rw [e1, log_div (L.f_pos v).ne' (mul_pos p q).ne', log_mul p.ne' q.ne', log_div pos.ne' q.ne', Law.f, log_exp]; ring

lemma inside_pos (L : Law) (v c : ℝ) : 0 < 1 + L.F v * (exp c - 1) := by
  have p := L.F_pos v; have q := one_sub L v; nlinarith [mul_pos p (exp_pos c)]

/-- What a failure adds: `v` is the place of the age, `c` the covariate times its coefficient. -/
noncomputable def each (v c : ℝ) : ℝ := normalLaw.h v + c - 2 * log (1 + normalLaw.F v * (exp c - 1))

/-- The likelihood of the twelve failures. -/
lemma six_lik (m s : ℝ) (θ : Fin 3 → ℝ) : bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) θ = ∑ i : Fin 2 × Fin 6, (log (θ 0) + each (θ 0 * (m + s * six i.2) + θ 1) (θ 2 * cov i.1)) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  have g : gam θ ⬝ᵥ ![cov i.1] = θ 2 * cov i.1 := by simp [gam, dotProduct]
  show 1 * (log (θ 0) + log ((oddsCurve normalLaw).ψ' (vOf θ (m + s * six i.2))) + logisticLaw.h ((oddsCurve normalLaw).ψ (vOf θ (m + s * six i.2)) + gam θ ⬝ᵥ ![cov i.1])) = _
  rw [g, one_mul, add_assoc, odds_exact]; rfl

/-! ## Turned round -/

/-- For the normal law a failure at `-v` with `-c` adds the same. -/
lemma each_turned (v c : ℝ) : each (-v) (-c) = each v c := by
  have a := inside_pos normalLaw v c
  have e : 1 + normalLaw.F (-v) * (exp (-c) - 1) = exp (-c) * (1 + normalLaw.F v * (exp c - 1)) := by
    have : exp (-c) * exp c = 1 := by rw [← exp_add]; simp
    rw [(normal_mirror v).1]; linear_combination -normalLaw.F v * this
  have h : normalLaw.h (-v) = normalLaw.h v := by show -(-v) ^ 2 / 2 - _ = -v ^ 2 / 2 - _; rw [neg_sq]
  rw [each, each, e, log_mul (exp_ne_zero _) a.ne', log_exp, h]; ring

/-- The place with the ages turned round about `m`. -/
def turn (m : ℝ) (θ : Fin 3 → ℝ) : Fin 3 → ℝ := ![θ 0, -(2 * m * θ 0 + θ 1), -θ 2]

/-- It has the same likelihood. -/
theorem turn_eq (m s : ℝ) (θ : Fin 3 → ℝ) : bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) (turn m θ) = bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) θ := by
  rw [six_lik, six_lik, sum_all (fun x u => log (turn m θ 0) + each (turn m θ 0 * (m + s * u) + turn m θ 1) (turn m θ 2 * x)), sum_all (fun x u => log (θ 0) + each (θ 0 * (m + s * u) + θ 1) (θ 2 * x))]
  have key : ∀ x u, log (turn m θ 0) + each (turn m θ 0 * (m + s * u) + turn m θ 1) (turn m θ 2 * x) = log (θ 0) + each (θ 0 * (m + s * -u) + θ 1) (θ 2 * x) := fun x u => by
    rw [← each_turned (θ 0 * (m + s * -u) + θ 1)]
    show log (θ 0) + each (θ 0 * (m + s * u) + -(2 * m * θ 0 + θ 1)) (-θ 2 * x) = _
    congr 2 <;> ring
  simp only [key, sum_six (fun u => log (θ 0) + each (θ 0 * (m + s * -u) + θ 1) (θ 2 * 30)), sum_six (fun u => log (θ 0) + each (θ 0 * (m + s * -u) + θ 1) (θ 2 * 31)), sum_six (fun u => log (θ 0) + each (θ 0 * (m + s * u) + θ 1) (θ 2 * 30)),
    sum_six (fun u => log (θ 0) + each (θ 0 * (m + s * u) + θ 1) (θ 2 * 31)), neg_neg]
  ring

/-! ## The places that are their own image -/

/-- The likelihood of twelve ages from a normal law about `m`. -/
lemma own_image {m s : ℝ} {θ : Fin 3 → ℝ} (h1 : θ 1 = -(m * θ 0)) (h2 : θ 2 = 0) : bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) θ = 12 * log (θ 0) - 12 * log allArea - 1810 * (θ 0 * s) ^ 2 := by
  rw [six_lik, sum_all (fun x u => log (θ 0) + each (θ 0 * (m + s * u) + θ 1) (θ 2 * x))]
  have e : ∀ x u, log (θ 0) + each (θ 0 * (m + s * u) + θ 1) (θ 2 * x) = log (θ 0) + (-(θ 0 * s * u) ^ 2 / 2 - log allArea) := fun x u => by
    rw [h1, h2, zero_mul, each]
    simp only [exp_zero, sub_self, mul_zero, add_zero, log_one, sub_zero]
    show _ + (-(θ 0 * (m + s * u) + -(m * θ 0)) ^ 2 / 2 - log allArea) = _
    ring
  simp only [e]
  rw [sum_six (fun u => log (θ 0) + (-(θ 0 * s * u) ^ 2 / 2 - log allArea))]; ring

/-- It is at most that with the best spread. -/
lemma own_image_le {m s : ℝ} (hs : 0 < s) {θ : Fin 3 → ℝ} (h0 : 0 < θ 0) (h1 : θ 1 = -(m * θ 0)) (h2 : θ 2 = 0) :
    bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) θ ≤ 6 * log (3 / 905) - 6 - 12 * log allArea - 12 * log s := by
  rw [own_image h1 h2]
  have p : 0 < θ 0 * s := mul_pos h0 hs
  have a := log_le_sub_one_of_pos (show 0 < 905 / 3 * (θ 0 * s) ^ 2 by positivity)
  rw [log_mul (by norm_num) (by positivity), log_pow, log_mul h0.ne' hs.ne', show (905 : ℝ) / 3 = (3 / 905)⁻¹ by norm_num, log_inv] at a
  push_cast at a; rw [inv_div] at a; linarith

/-! ## A better place -/

/-- `Φ(-t) < φ(t) (t⁴ + 9 t² + 8) / (t⁵ + 10 t³ + 15 t)` for `t > 0`. -/
lemma tail_ratio {t : ℝ} (ht : 0 < t) : normalLaw.F (-t) < bell t / allArea * ((t ^ 4 + 9 * t ^ 2 + 8) / (t ^ 5 + 10 * t ^ 3 + 15 * t)) := by
  have A0 := allArea_pos'
  have lt : tailN t < bell t * ((t ^ 4 + 9 * t ^ 2 + 8) / (t ^ 5 + 10 * t ^ 3 + 15 * t)) := by
    have := pos_of_falls (F := fun t => bell t * ((t ^ 4 + 9 * t ^ 2 + 8) / (t ^ 5 + 10 * t ^ 3 + 15 * t)) - tailN t) (F' := fun t => -(120 * bell t / (t ^ 5 + 10 * t ^ 3 + 15 * t) ^ 2)) (a := 0) (fun x hx => by
        have x0 : 0 < x := hx
        have q : 0 < x ^ 5 + 10 * x ^ 3 + 15 * x := by positivity
        have d1 : HasDerivAt (fun t : ℝ => t ^ 4 + 9 * t ^ 2 + 8) (4 * x ^ 3 + 18 * x) x := by
          refine (((hasDerivAt_pow 4 x).add ((hasDerivAt_pow 2 x).const_mul 9)).add_const 8).congr_deriv ?_; push_cast; ring
        have d2 : HasDerivAt (fun t : ℝ => t ^ 5 + 10 * t ^ 3 + 15 * t) (5 * x ^ 4 + 30 * x ^ 2 + 15) x := by
          refine (((hasDerivAt_pow 5 x).add ((hasDerivAt_pow 3 x).const_mul 10)).add ((hasDerivAt_id x).const_mul 15)).congr_deriv ?_; push_cast; ring
        refine (((hasDeriv_bell x).mul (d1.div d2 q.ne')).sub (hasDeriv_tailN x)).congr_deriv ?_
        simp only [Pi.div_apply]
        field_simp; ring)
      (fun x hx => by have x0 : 0 < x := hx; have := bell_pos x; have : 0 < 120 * bell x / (x ^ 5 + 10 * x ^ 3 + 15 * x) ^ 2 := by positivity
                      linarith)
      (by
        have t0 : Tendsto (fun t : ℝ => bell t * ((t ^ 4 + 9 * t ^ 2 + 8) / (t ^ 5 + 10 * t ^ 3 + 15 * t))) atTop (𝓝 0) := by
          refine bell_over (squeeze_zero' (g := fun t : ℝ => 1 / t ^ 1) ?_ ?_ (inv_far 1 one_ne_zero))
          · filter_upwards [eventually_gt_atTop 0] with t ht; positivity
          · filter_upwards [eventually_gt_atTop 0] with t ht
            rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith [pow_pos ht 3, pow_pos ht 1]
        simpa using t0.sub tailN_atTop) t ht
    linarith
  rw [(normal_mirror t).1, normal_tail]
  have := div_lt_div_of_pos_right lt A0
  calc _ < _ := this
    _ = _ := by ring

/-- `1 / √(2π) < 0.39895`. -/
lemma inv_area : 1 / allArea < 0.39895 := by
  have A0 := allArea_pos'
  have h : 1 / 0.39895 < allArea := by
    rw [allArea_eq]; exact lt_sqrt_of_sq_lt (by nlinarith [pi_gt_d4])
  rw [div_lt_iff₀ A0]; rw [div_lt_iff₀ (by norm_num)] at h; linarith

/-- An exponential from above, from its part after the whole number `k`. -/
lemma exp_above {x r c : ℝ} (k : ℕ) (h : x = k + r) (h0 : 0 ≤ r) (h1 : r ≤ 1) (hc : 2.7182818286 ^ k * (1 + r + r ^ 2 / 2 + r ^ 3 / 6 + r ^ 4 / 24 + r ^ 5 / 120 + r ^ 6 / 720 + r ^ 7 * 8 / (5040 * 7)) ≤ c) : exp x ≤ c := by
  have a := exp_bound' h0 h1 (n := 7) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at a
  norm_num at a
  rw [h, exp_add, show (k : ℝ) = k * 1 by ring, exp_natCast_mul]
  refine (mul_le_mul (pow_le_pow_left₀ (exp_pos _).le exp_one_lt_d9.le k) a (exp_pos _).le (by positivity)).trans (le_trans (le_of_eq ?_) hc)
  ring

/-- One of the twelve: `1 + Φ(-t) (e^c - 1) < d`, from a bound `E` of `e^(c - t²/2)`. -/
lemma one_factor {t c E d : ℝ} (ht : 0 < t) (hE : exp (c - t ^ 2 / 2) ≤ E) (hd : 1 + 0.39895 * ((t ^ 4 + 9 * t ^ 2 + 8) / (t ^ 5 + 10 * t ^ 3 + 15 * t)) * E ≤ d) : 1 + normalLaw.F (-t) * (exp c - 1) ≤ d := by
  have F0 := normalLaw.F_pos (-t)
  have b := tail_ratio ht
  have q : 0 < (t ^ 4 + 9 * t ^ 2 + 8) / (t ^ 5 + 10 * t ^ 3 + 15 * t) := by positivity
  set R := (t ^ 4 + 9 * t ^ 2 + 8) / (t ^ 5 + 10 * t ^ 3 + 15 * t)
  have e : bell t * exp c = exp (c - t ^ 2 / 2) := by rw [bell, ← exp_add]; congr 1; ring
  have h1 : normalLaw.F (-t) * exp c ≤ bell t / allArea * R * exp c := mul_le_mul_of_nonneg_right b.le (exp_pos c).le
  have h2 : bell t / allArea * R * exp c = 1 / allArea * R * exp (c - t ^ 2 / 2) := by rw [← e]; ring
  have h3 : 1 / allArea * R * exp (c - t ^ 2 / 2) ≤ 0.39895 * R * E :=
    mul_le_mul (mul_le_mul_of_nonneg_right inv_area.le q.le) hE (exp_pos _).le (by positivity)
  linarith

/-- The place at which the likelihood is higher than at all those. -/
noncomputable def betterPlace (m s : ℝ) : Fin 3 → ℝ := ![1 / (40 * s), -(m / (40 * s)) - 4, 34 / 100]

/-- **A better place** than all that are their own image. -/
theorem better {m s : ℝ} (hs : 0 < s) : 6 * log (3 / 905) - 6 - 12 * log allArea - 12 * log s < bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) (betterPlace m s) := by
  rw [six_lik, sum_all (fun x u => log (betterPlace m s 0) + each (betterPlace m s 0 * (m + s * u) + betterPlace m s 1) (betterPlace m s 2 * x))]
  have e : ∀ x u, log (betterPlace m s 0) + each (betterPlace m s 0 * (m + s * u) + betterPlace m s 1) (betterPlace m s 2 * x) = -log 40 - log s + (-(4 - u / 40) ^ 2 / 2 - log allArea + 34 / 100 * x - 2 * log (1 + normalLaw.F (-(4 - u / 40)) * (exp (34 / 100 * x) - 1))) := fun x u => by
    show log (1 / (40 * s)) + each (1 / (40 * s) * (m + s * u) + (-(m / (40 * s)) - 4)) (34 / 100 * x) = _
    rw [show log (1 / (40 * s)) = -log 40 - log s by rw [one_div, log_inv, log_mul (by norm_num) hs.ne']; ring, show 1 / (40 * s) * (m + s * u) + (-(m / (40 * s)) - 4) = -(4 - u / 40) by field_simp; ring]
    show _ + (-(-(4 - u / 40)) ^ 2 / 2 - log allArea + _ - _) = _
    rw [neg_sq]
  simp only [e]
  rw [sum_six (fun u => -log 40 - log s + (-(4 - u / 40) ^ 2 / 2 - log allArea + 34 / 100 * 30 - 2 * log (1 + normalLaw.F (-(4 - u / 40)) * (exp (34 / 100 * 30) - 1)))),
    sum_six (fun u => -log 40 - log s + (-(4 - u / 40) ^ 2 / 2 - log allArea + 34 / 100 * 31 - 2 * log (1 + normalLaw.F (-(4 - u / 40)) * (exp (34 / 100 * 31) - 1))))]
  -- the twelve factors
  have neg2 : ∀ x : ℝ, exp x = exp (x + 2) * exp (-1) ^ 2 := fun x => by rw [← exp_natCast_mul, ← exp_add]; congr 1; push_cast; ring
  have m1 : exp (-1) ^ 2 ≤ 0.3678794412 ^ 2 := pow_le_pow_left₀ (exp_pos _).le exp_neg_one_lt_d9.le 2
  have k1 : 1 + normalLaw.F (-(4 - -30 / 40)) * (exp (34 / 100 * 30) - 1) ≤ 1.0274 := one_factor (E := 0.3393) (by norm_num) (by
    rw [neg2]
    refine (mul_le_mul (exp_above (c := 2.507) 0 (r := 147 / 160) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) m1 (by positivity) (by norm_num)).trans (by norm_num)) (by norm_num)
  have k2 : 1 + normalLaw.F (-(4 - -2 / 40)) * (exp (34 / 100 * 30) - 1) ≤ 1.6892 := one_factor (E := 7.3814) (by norm_num) (exp_above 1 (r := 799 / 800) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have k3 : 1 + normalLaw.F (-(4 - -1 / 40)) * (exp (34 / 100 * 30) - 1) ≤ 1.7667 := one_factor (E := 8.1653) (by norm_num) (exp_above 2 (r := 319 / 3200) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have k4 : 1 + normalLaw.F (-(4 - 1 / 40)) * (exp (34 / 100 * 30) - 1) ≤ 1.947 := one_factor (E := 9.9731) (by norm_num) (exp_above 2 (r := 959 / 3200) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have k5 : 1 + normalLaw.F (-(4 - 2 / 40)) * (exp (34 / 100 * 30) - 1) ≤ 2.0516 := one_factor (E := 11.0117) (by norm_num) (exp_above 2 (r := 319 / 800) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have k6 : 1 + normalLaw.F (-(4 - 30 / 40)) * (exp (34 / 100 * 30) - 1) ≤ 16.5293 := one_factor (E := 136.8589) (by norm_num) (exp_above 4 (r := 147 / 160) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have l1 : 1 + normalLaw.F (-(4 - -30 / 40)) * (exp (34 / 100 * 31) - 1) ≤ 1.0385 := one_factor (E := 0.4767) (by norm_num) (by
    rw [neg2]
    refine (mul_le_mul (exp_above (c := 3.5222) 1 (r := 207 / 800) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) m1 (by positivity) (by norm_num)).trans (by norm_num)) (by norm_num)
  have l2 : 1 + normalLaw.F (-(4 - -2 / 40)) * (exp (34 / 100 * 31) - 1) ≤ 1.9682 := one_factor (E := 10.3704) (by norm_num) (exp_above 2 (r := 271 / 800) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have l3 : 1 + normalLaw.F (-(4 - -1 / 40)) * (exp (34 / 100 * 31) - 1) ≤ 2.0771 := one_factor (E := 11.4718) (by norm_num) (exp_above 2 (r := 1407 / 3200) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have l4 : 1 + normalLaw.F (-(4 - 1 / 40)) * (exp (34 / 100 * 31) - 1) ≤ 2.3305 := one_factor (E := 14.0117) (by norm_num) (exp_above 2 (r := 2047 / 3200) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have l5 : 1 + normalLaw.F (-(4 - 2 / 40)) * (exp (34 / 100 * 31) - 1) ≤ 2.4774 := one_factor (E := 15.4708) (by norm_num) (exp_above 2 (r := 591 / 800) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have l6 : 1 + normalLaw.F (-(4 - 30 / 40)) * (exp (34 / 100 * 31) - 1) ≤ 22.8178 := one_factor (E := 192.2795) (by norm_num) (exp_above 5 (r := 207 / 800) (by norm_num) (by norm_num) (by norm_num) (by norm_num)) (by norm_num)
  have pos := fun v c => inside_pos normalLaw v c
  -- their logs together
  have L : ∀ {a d : ℝ}, 0 < a → a ≤ d → log a ≤ log d := fun h h' => log_le_log h h'
  have s1 := L (pos _ _) k1; have s2 := L (pos _ _) k2; have s3 := L (pos _ _) k3; have s4 := L (pos _ _) k4; have s5 := L (pos _ _) k5; have s6 := L (pos _ _) k6
  have t1 := L (pos _ _) l1; have t2 := L (pos _ _) l2; have t3 := L (pos _ _) l3; have t4 := L (pos _ _) l4; have t5 := L (pos _ _) l5; have t6 := L (pos _ _) l6
  have total : log 1.0274 + log 1.6892 + log 1.7667 + log 1.947 + log 2.0516 + log 16.5293 + (log 1.0385 + log 1.9682 + log 2.0771 + log 2.3305 + log 2.4774 + log 22.8178) ≤ log 113230 := by
    rw [← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num),
      ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num), ← log_mul (by norm_num) (by norm_num)]
    exact log_le_log (by norm_num) (by norm_num)
  -- and the last comparison
  have last : 2 * log 113230 + 12 * log 40 + 6 * log (3 / 905) < 33 + 0.30875 := by
    have h : 113230 ^ 2 * 40 ^ 12 * (3 / 905) ^ 6 < exp (33 + 0.30875) := by
      have a : (2.7182818283 : ℝ) ^ 33 ≤ exp 33 := by
        rw [show (33 : ℝ) = (33 : ℕ) * 1 by norm_num, exp_natCast_mul]; exact pow_le_pow_left₀ (by norm_num) exp_one_gt_d9.le 33
      have b : (1.361 : ℝ) ≤ exp 0.30875 := by
        have := sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 0.30875 by norm_num) 4
        simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at this
        norm_num at this; norm_num; linarith
      rw [exp_add]
      exact lt_of_lt_of_le (by norm_num) (mul_le_mul a b (by norm_num) (exp_pos _).le)
    have := log_lt_log (by positivity) h
    rw [log_exp, log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num), log_pow, log_pow, log_pow] at this
    push_cast at this; linarith
  norm_num at s1 s2 s3 s4 s5 s6 t1 t2 t3 t4 t5 t6 total last ⊢
  linarith

/-! ## The slope at the middle -/

lemma normal_smooth : Differentiable ℝ normalLaw.F ∧ Differentiable ℝ normalLaw.h := ⟨fun w => (normalLaw.slope_F w).differentiableAt, fun w => (normalLaw.slope_h w).differentiableAt⟩

lemma six_differentiable (m s : ℝ) {θ : Fin 3 → ℝ} (h0 : 0 < θ 0) : DifferentiableAt ℝ (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) θ := by
  have e : bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) = fun θ => ∑ i : Fin 2 × Fin 6, (log (θ 0) + each (θ 0 * (m + s * six i.2) + θ 1) (θ 2 * cov i.1)) := funext fun θ => six_lik m s θ
  rw [e]
  refine DifferentiableAt.fun_sum fun i _ => ?_
  obtain ⟨dF, dh⟩ := normal_smooth
  have v : DifferentiableAt ℝ (fun θ : Fin 3 → ℝ => θ 0 * (m + s * six i.2) + θ 1) θ := by fun_prop
  have c : DifferentiableAt ℝ (fun θ : Fin 3 → ℝ => θ 2 * cov i.1) θ := by fun_prop
  have d0 : DifferentiableAt ℝ (fun θ : Fin 3 → ℝ => log (θ 0)) θ := DifferentiableAt.log (by fun_prop) h0.ne'
  have d1 : DifferentiableAt ℝ (fun θ : Fin 3 → ℝ => normalLaw.h (θ 0 * (m + s * six i.2) + θ 1)) θ := (dh _).comp θ v
  have d2 : DifferentiableAt ℝ (fun θ : Fin 3 → ℝ => normalLaw.F (θ 0 * (m + s * six i.2) + θ 1)) θ := (dF _).comp θ v
  have d3 : DifferentiableAt ℝ (fun θ : Fin 3 → ℝ => 1 + normalLaw.F (θ 0 * (m + s * six i.2) + θ 1) * (exp (θ 2 * cov i.1) - 1)) θ := (d2.mul (c.exp.sub_const 1)).const_add 1
  unfold each
  exact d0.add ((d1.add c).sub ((d3.log (inside_pos normalLaw _ _).ne').const_mul 2))

/-- The place in the middle: the best normal law of all twelve ages, and no effect of the covariate. -/
noncomputable def middle (m s : ℝ) : Fin 3 → ℝ := ![√(3 / 905) / s, -(m * (√(3 / 905) / s)), 0]

/-- The slope there is 0. -/
theorem middle_flat {m s : ℝ} (hs : 0 < s) : HasFDerivAt (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) (0 : (Fin 3 → ℝ) →L[ℝ] ℝ) (middle m s) := by
  set f := bentLik logisticLaw (oddsCurve normalLaw) (sixes m s) with hf
  set b := √(3 / 905) / s with hb
  have b0 : 0 < b := div_pos (sqrt_pos.2 (by norm_num)) hs
  have m0 : middle m s 0 = b := rfl
  obtain ⟨L, hL⟩ := six_differentiable m s (θ := middle m s) b0
  have line : ∀ h : Fin 3 → ℝ, HasDerivAt (fun t : ℝ => f (middle m s + t • h)) (L h) 0 := fun h => by
    have h1 : HasDerivAt (fun t : ℝ => middle m s + t • h) h 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const h).const_add (middle m s)
    have h2 : HasFDerivAt f L (middle m s + (0 : ℝ) • h) := by simpa using hL
    exact h2.comp_hasDerivAt (0 : ℝ) h1
  -- without a change of `b`: the same on both sides
  have side : ∀ h : Fin 3 → ℝ, h 0 = 0 → L h = 0 := fun h h0 => by
    have even : ∀ t : ℝ, f (middle m s + -t • h) = f (middle m s + t • h) := fun t => by
      rw [hf, ← turn_eq m s (middle m s + t • h)]
      congr 1
      funext j
      fin_cases j
      · show middle m s 0 + -t * h 0 = middle m s 0 + t * h 0; rw [h0]; ring
      · show -(m * b) + -t * h 1 = -(2 * m * (b + t * h 0) + (-(m * b) + t * h 1)); rw [h0]; ring
      · show (0 : ℝ) + -t * h 2 = -(0 + t * h 2); ring
    have d1 := line h
    have d2 : HasDerivAt (fun t : ℝ => f (middle m s + -t • h)) (-(L h)) 0 := by
      have := HasDerivAt.comp (0 : ℝ) (by simpa using d1) (hasDerivAt_neg (0 : ℝ))
      refine (this.congr_deriv (by ring)).congr_of_eventuallyEq (Eventually.of_forall fun t => rfl)
    simp only [even] at d2
    linarith [d1.unique d2]
  -- along the places that are their own image: the best of them
  have along : L ![1, -m, 0] = 0 := by
    have lm : IsLocalMax (fun t : ℝ => f (middle m s + t • ![1, -m, 0])) 0 := by
      have near : ∀ᶠ t : ℝ in 𝓝 0, 0 < b + t := by
        have : Tendsto (fun t : ℝ => b + t) (𝓝 0) (𝓝 (b + 0)) := (continuous_const.add continuous_id).tendsto 0
        rw [add_zero] at this; exact this.eventually (lt_mem_nhds b0)
      filter_upwards [near] with t ht
      have a := own_image_le (m := m) hs (θ := middle m s + t • ![1, -m, 0]) (by show 0 < b + t * 1; linarith) (by show -(m * b) + t * -m = -(m * (b + t * 1)); ring) (by show (0 : ℝ) + t * 0 = 0; ring)
      have e : f (middle m s + (0 : ℝ) • ![1, -m, 0]) = 6 * log (3 / 905) - 6 - 12 * log allArea - 12 * log s := by
        rw [zero_smul, add_zero, hf, own_image (m := m) (s := s) (θ := middle m s) rfl rfl, m0]
        have q : 0 < √(3 / 905 : ℝ) := sqrt_pos.2 (by norm_num)
        rw [show b * s = √(3 / 905) by rw [hb]; field_simp, sq_sqrt (by norm_num), hb, log_div q.ne' hs.ne', log_sqrt (by norm_num)]; ring
      exact a.trans_eq e.symm
    exact lm.hasDerivAt_eq_zero (line _)
  have : L = 0 := by
    ext h
    have e : h = h 0 • ![1, -m, 0] + ![0, h 1 + m * h 0, h 2] := by
      funext j; fin_cases j
      · show h 0 = h 0 * 1 + 0; ring
      · show h 1 = h 0 * -m + (h 1 + m * h 0); ring
      · show h 2 = h 0 * 0 + h 2; ring
    rw [e, map_add, map_smul, along, side _ rfl]; simp
  rwa [this] at hL

/-! ## Theorem 16 -/

/-- There is no way out, and so there is a best answer. -/
lemma six_best {m s : ℝ} (hs : 0 < s) : ∃ θ, IsSummit (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) {θ : Fin 3 → ℝ | 0 < θ 0} θ := by
  have mem : ∀ j, m + s * six j ∈ Ages (sixes m s) (m - 30 * s) (m + 30 * s) := fun j => ⟨(0, j), rfl⟩
  refine (bent_best logisticLaw normal_odds (sixes_legal m s) ⟨(0, 0), _, rfl⟩ (mem 0) (mem 5) (y1 := m - 30 * s) (yK := m + 30 * s) ?_ ?_).1
  · show m + s * -30 < m + s * 30; linarith
  · rintro ⟨u, γ, -, hne, h⟩
    have a : ∀ i j, u (m + s * six j) + γ ⬝ᵥ ![cov i] = 0 := fun i j => h (i, j)
    have g : γ 0 = 0 := by
      have h1 := a 0 0; have h2 := a 1 0
      simp [dotProduct, cov] at h1 h2; linarith
    rcases hne with ⟨x, ⟨⟨i, j⟩, hx⟩, hx'⟩ | hγ
    · have hx : x = m + s * six j := hx
      have := a i j
      rw [hx] at hx'
      simp [dotProduct, g] at this; exact hx' this
    · exact hγ (funext fun j => by fin_cases j; exact g)

/-- **Theorem 16** on the line: two best answers, and a place with the slope 0 that is not one. -/
theorem six_two_best {m s : ℝ} (hs : 0 < s) : (∃ θ θ', θ ≠ θ' ∧ IsSummit (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) {θ : Fin 3 → ℝ | 0 < θ 0} θ ∧ IsSummit (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) {θ : Fin 3 → ℝ | 0 < θ 0} θ') ∧
    ¬ IsSummit (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) {θ : Fin 3 → ℝ | 0 < θ 0} (middle m s) := by
  have bp : betterPlace m s ∈ {θ : Fin 3 → ℝ | 0 < θ 0} := by show 0 < 1 / (40 * s); positivity
  -- no best answer is its own image
  have not_own : ∀ θ, IsSummit (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) {θ : Fin 3 → ℝ | 0 < θ 0} θ → ¬ (θ 1 = -(m * θ 0) ∧ θ 2 = 0) := fun θ h ⟨h1, h2⟩ => by
    linarith [own_image_le hs h.1 h1 h2, better (m := m) hs, h.2 _ bp]
  refine ⟨?_, fun h => not_own _ h ⟨rfl, rfl⟩⟩
  obtain ⟨θ, h0, hb⟩ := six_best (m := m) hs
  refine ⟨θ, turn m θ, fun e => not_own θ ⟨h0, hb⟩ ⟨?_, ?_⟩, ⟨h0, hb⟩, h0, fun θ' h' => (hb θ' h').trans_eq (turn_eq m s θ).symm⟩
  · have : θ 1 = -(2 * m * θ 0 + θ 1) := congrFun e 1
    linarith
  · have : θ 2 = -θ 2 := congrFun e 2
    linarith

/-- For a model that is tied to it. -/
lemma tied_two_best {m s : ℝ} (hs : 0 < s) {M : (Fin 3 → ℝ) → ℝ} (B : BentTied logisticLaw (oddsCurve normalLaw) (sixes m s) M) :
    (∃ η η', η ≠ η' ∧ IsSummit M B.V η ∧ IsSummit M B.V η') ∧ ∃ η ∈ B.V, HasFDerivAt M (0 : (Fin 3 → ℝ) →L[ℝ] ℝ) η ∧ ¬ IsSummit M B.V η := by
  obtain ⟨⟨θ, θ', hne, h, h'⟩, hm⟩ := six_two_best (m := m) hs
  have up : ∀ θ, IsSummit (bentLik logisticLaw (oddsCurve normalLaw) (sixes m s)) {θ : Fin 3 → ℝ | 0 < θ 0} θ → IsSummit M B.V (B.T.χ θ) := fun θ h =>
    (top_iff B.T B.eq (B.T.back θ h.1).1).2 (by rwa [(B.T.back θ h.1).2])
  refine ⟨⟨_, _, fun e => hne ?_, up θ h, up θ' h'⟩, B.T.χ (middle m s), ?_⟩
  · rw [← (B.T.back θ h.1).2, e, (B.T.back θ' h'.1).2]
  · have m0 : middle m s ∈ {θ : Fin 3 → ℝ | 0 < θ 0} := div_pos (sqrt_pos.2 (by norm_num)) hs
    obtain ⟨hV, hback⟩ := B.T.back _ m0
    refine ⟨hV, ?_, fun h => hm ?_⟩
    · have dψ : HasFDerivAt B.T.ψ (fderiv ℝ B.T.ψ (B.T.χ (middle m s))) (B.T.χ (middle m s)) := ((B.T.smooth.differentiableOn one_ne_zero).differentiableAt (B.T.openV.mem_nhds hV)).hasFDerivAt
      have d := HasFDerivAt.comp (B.T.χ (middle m s)) (by rw [hback]; exact middle_flat (m := m) hs) dψ
      rw [ContinuousLinearMap.zero_comp] at d
      refine (d.sub_const B.const).congr_of_eventuallyEq ?_
      filter_upwards [B.T.openV.mem_nhds hV] with η hη using B.eq η hη
    · have := (top_iff B.T B.eq hV).1 h
      rwa [hback] at this

/-- Failures at the ages 10, 38, 39, 41, 42 and 70, with a covariate of 30 and with one of 31. -/
def twelve : Fin 2 × Fin 6 → SeenRow 1 := fun i => ⟨.failedAt (![10, 38, 39, 41, 42, 70] i.2), 1, ![![30, 31] i.1]⟩

lemma twelve_eq : twelve = sixes 40 1 := by
  funext ⟨i, j⟩
  have : (![10, 38, 39, 41, 42, 70] : Fin 6 → ℝ) j = 40 + 1 * six j := by fin_cases j <;> simp [six] <;> norm_num
  show (⟨.failedAt ((![10, 38, 39, 41, 42, 70] : Fin 6 → ℝ) j), 1, _⟩ : SeenRow 1) = _
  rw [this]; rfl

/-- **Theorem 16** of regressions.rst: under `NormalPO` these data have at least two best answers, equally good, and there is a place with a slope of zero that is not one of them. (A climb that starts there stays there, as its steps are 0.) -/
theorem normalPO_two_best : let M := fun η : Fin 3 → ℝ => modelLik twelve (poS (RegressionsScaled.locS normalLaw (η 0) (η 1)) (coefs η)) (pof (RegressionsScaled.locS normalLaw (η 0) (η 1)) (RegressionsScaled.locf normalLaw (η 0) (η 1)) (coefs η))
    (∃ η η', η ≠ η' ∧ IsSummit M {η | 0 < η 1} η ∧ IsSummit M {η | 0 < η 1} η') ∧ ∃ η ∈ {η : Fin 3 → ℝ | 0 < η 1}, HasFDerivAt M (0 : (Fin 3 → ℝ) →L[ℝ] ℝ) η ∧ ¬ IsSummit M {η | 0 < η 1} η := by
  rw [twelve_eq]
  exact tied_two_best one_pos (middlePO (sixes 40 1) normalLaw)

/-- The ages `e^(10 / c), …, e^(70 / c)`. -/
noncomputable def twelveExp (c : ℝ) : Fin 2 × Fin 6 → SeenRow 1 := fun i => ⟨.failedAt (exp (![10, 38, 39, 41, 42, 70] i.2 / c)), 1, ![![30, 31] i.1]⟩

/-- **Theorem 16** for `LogNormalPO` and the ages `e^(10 / c), …, e^(70 / c)`, for any `c > 0`. -/
theorem lognormalPO_two_best {c : ℝ} (hc : 0 < c) : let M := fun η : Fin 3 → ℝ => modelLik (twelveExp c) (poS (lnSurv (η 0) (η 1)) (coefs η)) (pof (lnSurv (η 0) (η 1)) (lnDens (η 0) (η 1)) (coefs η))
    (∃ η η', η ≠ η' ∧ IsSummit M {η | 0 < η 1} η ∧ IsSummit M {η | 0 < η 1} η') ∧ ∃ η ∈ {η : Fin 3 → ℝ | 0 < η 1}, HasFDerivAt M (0 : (Fin 3 → ℝ) →L[ℝ] ℝ) η ∧ ¬ IsSummit M {η | 0 < η 1} η := by
  have pos : ∀ i, (twelveExp c i).AgesPos := fun i => exp_pos _
  have e : onLog (twelveExp c) = sixes (40 / c) (1 / c) := by
    funext ⟨i, j⟩
    have : (![10, 38, 39, 41, 42, 70] : Fin 6 → ℝ) j = 40 + six j := by fin_cases j <;> simp [six] <;> norm_num
    show (⟨.failedAt (log (exp ((![10, 38, 39, 41, 42, 70] : Fin 6 → ℝ) j / c))), 1, _⟩ : SeenRow 1) = _
    rw [log_exp, this, show (40 + six j) / c = 40 / c + 1 / c * six j by ring]; rfl
  have B := lognormalPO (twelveExp c) pos
  have V : (lognormalPO (twelveExp c) pos).V = {η : Fin 3 → ℝ | 0 < η 1} := rfl
  have := tied_two_best (m := 40 / c) (s := 1 / c) (by positivity) (M := fun η : Fin 3 → ℝ => modelLik (twelveExp c) (poS (lnSurv (η 0) (η 1)) (coefs η)) (pof (lnSurv (η 0) (η 1)) (lnDens (η 0) (η 1)) (coefs η)))
    ⟨{η | 0 < η 1}, spreadChange turned, logAges (twelveExp c), by rw [← e]; exact (lognormalPO (twelveExp c) pos).eq⟩
  exact this

end Surpyval.RegressionsTwoBest

#print axioms Surpyval.RegressionsTwoBest.better
#print axioms Surpyval.RegressionsTwoBest.middle_flat
#print axioms Surpyval.RegressionsTwoBest.normalPO_two_best
#print axioms Surpyval.RegressionsTwoBest.lognormalPO_two_best
