import SurpyvalProofs.LargerFamiliesExpoWeibull
import SurpyvalProofs.LargerFamiliesExpoCells

/-!
What Theorem 9 of larger_families.rst comes down to: `c² / V + p (z - z₀) f' ≤ 1` for the ExpoWeibull with `μ ≥ 1`, where `z₀` is the
place of the highest density and `p = 1/2 + log μ / 4`. The page shows a part of it by a computation, for `log μ ≤ 160`; here all of it is
shown, for every `μ ≥ 1`.
-/

open Real Set
open Surpyval.LargerFamiliesExpoWeibull Surpyval.LargerFamiliesExpoCells

namespace Surpyval.LargerFamiliesExpoSecond

variable {v v0 m : ℝ}

/-! ## Bounds on `κ` and `c` -/

lemma exp_ge_two (hv : 0 < v) : v + v ^ 2 / 2 ≤ exp v - 1 := by
  have := quadratic_le_exp_of_nonneg hv.le; linarith

lemma exp_ge_three (hv : 0 < v) : v + v ^ 2 / 2 + v ^ 3 / 6 ≤ exp v - 1 := by
  have := sum_le_exp_of_nonneg hv.le 4
  norm_num [Finset.sum_range_succ, Nat.factorial] at this; linarith

lemma kap_le_two (hv : 0 < v) : kap v ≤ 2 / (v + 2) := by
  rw [kap, div_le_div_iff₀ (exp_gap hv) (by linarith)]
  nlinarith [mul_le_mul_of_nonneg_left (exp_ge_two hv) zero_le_two]

lemma kap_le_three (hv : 0 < v) : kap v ≤ 6 / (6 + 3 * v + v ^ 2) := by
  rw [kap, div_le_div_iff₀ (exp_gap hv) (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_left (exp_ge_three hv) (show (0 : ℝ) ≤ 6 by norm_num)]

lemma cee_le (hv : 0 < v) : cee v ≤ v * (v + 1) / (v + 2) := by
  have h := kap_le_two hv
  have e : v * (v + 1) / (v + 2) = v - 1 + 2 / (v + 2) := by field_simp; ring
  rw [cee, e]; linarith

/-- `κ(v) e^v / (v + 2)` rises. -/
lemma kap_ratio (h0 : 0 < v0) (h : v0 ≤ v) : kap v0 * ((v + 2) / (v0 + 2)) * exp (-(v - v0)) ≤ kap v := by
  have hd : ∀ x, 0 < x → HasDerivAt (fun x => log x - log (exp x - 1) + x - log (x + 2)) (1 / x - exp x / (exp x - 1) + 1 - 1 / (x + 2)) x := by
    intro x hx
    have h1 := (hasDerivAt_exp x).sub_const 1 |>.log (exp_gap hx).ne'
    have h2 := ((hasDerivAt_id x).add_const 2).log (show x + 2 ≠ 0 by positivity)
    exact ((((hasDerivAt_log hx.ne').sub h1).add (hasDerivAt_id x)).sub h2).congr_deriv (by simp)
  have mono : MonotoneOn (fun x => log x - log (exp x - 1) + x - log (x + 2)) (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (hd x hx).continuousAt.continuousWithinAt) ?_ ?_ <;> rw [interior_Ioi]
    · exact fun x hx => (hd x hx).differentiableAt.differentiableWithinAt
    · intro x hx
      have hx : 0 < x := hx
      rw [(hd x hx).deriv]
      have hg := exp_gap hx
      have e : 1 / x - exp x / (exp x - 1) + 1 - 1 / (x + 2) = 2 * (exp x - 1 - (x + x ^ 2 / 2)) / (x * (x + 2) * (exp x - 1)) := by
        field_simp; ring
      rw [e]
      exact div_nonneg (by linarith [exp_ge_two hx]) (by positivity)
  have hv : 0 < v := by linarith
  have key := mono (mem_Ioi.2 h0) (mem_Ioi.2 hv) h
  simp only at key
  have g0 := exp_gap h0
  have g := exp_gap hv
  have p1 : 0 < kap v0 * ((v + 2) / (v0 + 2)) * exp (-(v - v0)) := by have := kap_pos h0; positivity
  rw [← log_le_log_iff p1 (kap_pos hv), log_mul (by have := kap_pos h0; positivity) (exp_pos _).ne', log_mul (kap_pos h0).ne' (by positivity), log_exp,
    log_div (by positivity) (by positivity), kap, kap, log_div h0.ne' g0.ne', log_div hv.ne' g.ne']
  linarith

lemma kap_anti (h0 : 0 < v0) (h : v0 ≤ v) : kap v ≤ kap v0 := by
  have hv : 0 < v := by linarith
  have hd : ∀ x, 0 < x → HasDerivAt kap (-(kap x * cee x) / x) x := by
    intro x hx
    have hg := exp_gap hx
    refine ((hasDerivAt_id x).div ((hasDerivAt_exp x).sub_const 1) hg.ne').congr_deriv ?_
    simp only [id, cee, kap]; field_simp; ring
  refine antitoneOn_of_deriv_nonpos (convex_Ioi 0) (fun x hx => (hd x hx).continuousAt.continuousWithinAt) ?_ ?_ (mem_Ioi.2 h0) (mem_Ioi.2 hv) h
    <;> rw [interior_Ioi]
  · exact fun x hx => (hd x hx).differentiableAt.differentiableWithinAt
  · intro x hx
    have hx : 0 < x := hx
    rw [(hd x hx).deriv]
    exact div_nonpos_of_nonpos_of_nonneg (by linarith [mul_pos (kap_pos hx) (cee_pos hx)]) hx.le

/-- At the peak, `log μ ≥ v₀ - 1`. -/
lemma log_shape_ge (h0 : 1 ≤ v0) (hp : (m - 1) * kap v0 = v0 - 1) : v0 - 1 ≤ log m := by
  have h00 : 0 < v0 := by linarith
  have hg := exp_gap h00
  have hm : m = 1 + (v0 - 1) * (exp v0 - 1) / v0 := by
    rw [kap] at hp; field_simp at hp ⊢; linarith
  have hm0 : exp (v0 - 1) ≤ m := by
    rw [hm, ← sub_le_iff_le_add', le_div_iff₀ h00]
    set a := v0 - 1 with ha
    have hv : v0 = a + 1 := by rw [ha]; ring
    have ha0 : 0 ≤ a := by linarith
    rw [hv, exp_add]
    have h1 : exp a * (1 - a) ≤ 1 := by
      have := add_one_le_exp (-a)
      have e : exp a * exp (-a) = 1 := by rw [← exp_add]; simp
      nlinarith [exp_pos a]
    have h2 : 2 ≤ exp 1 := by linarith [add_one_le_exp (1 : ℝ)]
    nlinarith [mul_le_mul_of_nonneg_left h2 (mul_nonneg ha0 (exp_pos a).le)]
  rw [le_log_iff_exp_le ((exp_pos _).trans_le hm0)]; exact hm0

/-! ## Below `e^{-s}` -/

lemma cubic_le {s : ℝ} (hs : 0 ≤ s) : 1 - s + s ^ 2 / 2 - s ^ 3 / 6 ≤ exp (-s) := by
  have hd : ∀ x : ℝ, HasDerivAt (fun x => exp x * (1 - x + x ^ 2 / 2 - x ^ 3 / 6)) (exp x * (-(x ^ 3) / 6)) x := by
    intro x
    have h := ((((hasDerivAt_id x).const_sub 1).add ((hasDerivAt_pow 2 x).div_const 2)).sub ((hasDerivAt_pow 3 x).div_const 6))
    refine ((hasDerivAt_exp x).mul h).congr_deriv ?_
    simp only [id, Pi.add_apply, Pi.sub_apply]; push_cast; ring
  have anti : AntitoneOn (fun x => exp x * (1 - x + x ^ 2 / 2 - x ^ 3 / 6)) (Ici 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun x _ => (hd x).continuousAt.continuousWithinAt)
      (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [interior_Ici] at hx
    have hx : 0 < x := hx
    rw [(hd x).deriv]
    have : 0 < exp x * x ^ 3 := by positivity
    linarith
  have := anti (mem_Ici.2 le_rfl) (mem_Ici.2 hs) hs
  simp only [exp_zero] at this
  rw [exp_neg, ← one_div, le_div_iff₀ (exp_pos s)]
  linarith

/-- The tangent at `t`, with a number `c` that is not above `e^{-t}`. -/
lemma tangent_le {s t c : ℝ} (hc : c ≤ exp (-t)) (hs : s ≤ t + 1) : c * (t + 1 - s) ≤ exp (-s) := by
  have h := add_one_le_exp (t - s)
  have e : exp (-s) = exp (-t) * exp (t - s) := by rw [← exp_add]; congr 1; ring
  rw [e]
  exact mul_le_mul hc (by linarith) (by linarith) (exp_pos _).le

lemma e_three : (223 : ℝ) / 1000 ≤ exp (-(3 / 2)) := by
  have h : exp (3 / 2) ^ 2 = exp 1 ^ 3 := by rw [← exp_nat_mul, ← exp_nat_mul]; norm_num
  have h1 : exp 1 ^ 3 ≤ 2.7182818286 ^ 3 := pow_le_pow_left₀ (exp_pos 1).le exp_one_lt_d9.le 3
  have h2 : exp (3 / 2) ≤ 1000 / 223 := le_of_sq_le_sq (by rw [h]; exact h1.trans (by norm_num)) (by norm_num)
  rw [exp_neg, ← one_div, le_div_iff₀ (exp_pos _)]
  linarith

lemma e_five : (82 : ℝ) / 1000 ≤ exp (-(5 / 2)) := by
  have h : exp (5 / 2) ^ 2 = exp 1 ^ 5 := by rw [← exp_nat_mul, ← exp_nat_mul]; norm_num
  have h1 : exp 1 ^ 5 ≤ 2.7182818286 ^ 5 := pow_le_pow_left₀ (exp_pos 1).le exp_one_lt_d9.le 5
  have h2 : exp (5 / 2) ≤ 1000 / 82 := le_of_sq_le_sq (by rw [h]; exact h1.trans (by norm_num)) (by norm_num)
  rw [exp_neg, ← one_div, le_div_iff₀ (exp_pos _)]
  linarith

lemma e_seven : (3 : ℝ) / 100 ≤ exp (-(7 / 2)) := by
  have h : exp (7 / 2) ^ 2 = exp 1 ^ 7 := by rw [← exp_nat_mul, ← exp_nat_mul]; norm_num
  have h1 : exp 1 ^ 7 ≤ 2.7182818286 ^ 7 := pow_le_pow_left₀ (exp_pos 1).le exp_one_lt_d9.le 7
  have h2 : exp (7 / 2) ≤ 100 / 3 := le_of_sq_le_sq (by rw [h]; exact h1.trans (by norm_num)) (by norm_num)
  rw [exp_neg, ← one_div, le_div_iff₀ (exp_pos _)]
  linarith

lemma e_seven' : (1737 : ℝ) / 10000 ≤ exp (-(7 / 4)) := by
  have h : exp (7 / 4) ^ 4 = exp 1 ^ 7 := by rw [← exp_nat_mul, ← exp_nat_mul]; norm_num
  have h1 : exp 1 ^ 7 ≤ 2.7182818286 ^ 7 := pow_le_pow_left₀ (exp_pos 1).le exp_one_lt_d9.le 7
  have h2 : exp (7 / 4) ≤ 10000 / 1737 := le_of_pow_le_pow_left₀ (n := 4) (by norm_num) (by norm_num) (by rw [h]; exact h1.trans (by norm_num))
  rw [exp_neg, ← one_div, le_div_iff₀ (exp_pos _)]
  linarith

/-- At every `s ≥ 0` there is a `w` between 0 (or less) and `e^{-s}` at which the polynomial is not below 0. -/
lemma some_w {a s : ℝ} (ha : 0 ≤ a) (hs : 0 ≤ s) : ∃ w ≤ exp (-s), 0 ≤ num a s w := by
  rcases le_total s 1 with h1 | h1
  · refine ⟨_, cubic_le hs, ?_⟩
    rcases le_total s (1 / 4) with h | h
    · exact cell0 ha hs h
    rcases le_total s (1 / 2) with h' | h'
    · have := cell1 ha (sub_nonneg.2 h) (show s - 1 / 4 ≤ 1 / 4 by linarith)
      rwa [add_sub_cancel] at this
    · have := cell2 ha (sub_nonneg.2 h') (show s - 1 / 2 ≤ 1 / 2 by linarith)
      rwa [add_sub_cancel] at this
  rcases le_total s (3 / 2) with h2 | h2
  · refine ⟨223 / 1000 * (5 / 2 - s), (le_of_eq (by ring)).trans (tangent_le e_three (by linarith)), ?_⟩
    rcases le_total s (5 / 4) with h | h
    · have := cell3 ha (sub_nonneg.2 h1) (show s - 1 ≤ 1 / 4 by linarith)
      rwa [add_sub_cancel] at this
    · have := cell4 ha (sub_nonneg.2 h) (show s - 5 / 4 ≤ 1 / 4 by linarith)
      rwa [add_sub_cancel] at this
  rcases le_total s 2 with h3 | h3
  · refine ⟨1737 / 10000 * (11 / 4 - s), (le_of_eq (by ring)).trans (tangent_le e_seven' (by linarith)), ?_⟩
    have := cell5 ha (sub_nonneg.2 h2) (show s - 3 / 2 ≤ 1 / 2 by linarith)
    rwa [add_sub_cancel] at this
  rcases le_total s 3 with h4 | h4
  · refine ⟨82 / 1000 * (7 / 2 - s), (le_of_eq (by ring)).trans (tangent_le e_five (by linarith)), ?_⟩
    have := cell6 ha (sub_nonneg.2 h3) (show s - 2 ≤ 1 by linarith)
    rwa [add_sub_cancel] at this
  rcases le_total s 4 with h5 | h5
  · refine ⟨3 / 100 * (9 / 2 - s), (le_of_eq (by ring)).trans (tangent_le e_seven (by linarith)), ?_⟩
    have := cell7 ha (sub_nonneg.2 h4) (show s - 3 ≤ 1 by linarith)
    rwa [add_sub_cancel] at this
  · refine ⟨0, (exp_pos _).le, ?_⟩
    have := cell8 ha (sub_nonneg.2 h5)
    rwa [add_sub_cancel] at this

/-! ## The inequality -/

/-- A quadratic that is concave and not below 0 at two places is so between them. -/
lemma quad_between {α β γ l u x : ℝ} (hγ : 0 ≤ γ) (hl : 0 ≤ α + β * l - γ * l ^ 2) (hu : 0 ≤ α + β * u - γ * u ^ 2) (h1 : l ≤ x)
    (h2 : x ≤ u) : 0 ≤ α + β * x - γ * x ^ 2 := by
  rcases h1.eq_or_lt with rfl | h1
  · exact hl
  have hd : 0 < u - l := by linarith
  have e : (u - l) * (α + β * x - γ * x ^ 2) =
      (u - x) * (α + β * l - γ * l ^ 2) + (x - l) * (α + β * u - γ * u ^ 2) + γ * ((u - x) * (x - l) * (u - l)) := by ring
  have h3 : 0 ≤ (u - l) * (α + β * x - γ * x ^ 2) := by
    rw [e]
    have : 0 ≤ u - x := by linarith
    have : 0 ≤ x - l := by linarith
    positivity
  exact nonneg_of_mul_nonneg_right h3 hd

/-- Above the peak. -/
lemma above_peak (h0 : 1 ≤ v0) (hp : (m - 1) * kap v0 = v0 - 1) (hv : v0 ≤ v) :
    cee v ^ 2 ≤ bend m v * (1 + (1 / 2 + log m / 4) * log (v / v0) * -rise m v) := by
  have h00 : 0 < v0 := by linarith
  have hv0 : 0 < v := by linarith
  have hk := kap_pos hv0
  have hc := cee_pos hv0
  have hk0 := kap_pos h00
  have hm1 : 0 ≤ m - 1 := by
    by_contra! h
    have := mul_neg_of_neg_of_pos h hk0; linarith
  set a := v0 - 1 with ha
  set s := v - v0 with hs
  have ha0 : 0 ≤ a := by linarith
  have hs0 : 0 ≤ s := by linarith
  have ev0 : v0 = 1 + a := by rw [ha]; ring
  have ev : v = 1 + a + s := by rw [hs, ha]; ring
  set k := kap v with hkd
  set c := cee v with hcd
  set B := (m - 1) * k with hB
  have hB0 : 0 ≤ B := mul_nonneg hm1 hk.le
  -- `g = -f'`
  have hBa : B ≤ a := by
    have := mul_le_mul_of_nonneg_left (kap_anti h00 hv) hm1
    rw [hp] at this; exact this
  set g := v - 1 - B with hg
  have hg0 : 0 ≤ g := by linarith
  have er : -rise m v = g := by rw [rise, hg, hB]; ring
  have eb : bend m v = B * c + v := by rw [bend]
  have ec : c = v - 1 + k := rfl
  -- the product of `p` and the distance
  set t := (a + 2) * s / (2 * (2 * a + 2 + s)) with ht
  have ht0 : 0 ≤ t := by positivity
  have htp : t ≤ (1 / 2 + log m / 4) * log (v / v0) := by
    have l1 := log_shape_ge h0 hp
    have l2 : 2 * s / (2 * v0 + s) ≤ log (v / v0) := by
      have h := le_log_one_add_of_nonneg (show 0 ≤ s / v0 by positivity)
      have e1 : 1 + s / v0 = v / v0 := by rw [hs]; field_simp; ring
      have e2 : 2 * (s / v0) / (s / v0 + 2) = 2 * s / (2 * v0 + s) := by field_simp; ring
      rwa [e1, e2] at h
    have l3 : 0 ≤ 2 * s / (2 * v0 + s) := by positivity
    have e : t = (a + 2) / 4 * (2 * s / (2 * v0 + s)) := by rw [ht, ev0]; field_simp; ring
    rw [e]
    exact mul_le_mul (by linarith) l2 l3 (by linarith)
  rw [er, eb]
  have hV : 0 ≤ B * c + v := by positivity
  have step : t * g * (B * c + v) ≤ (1 / 2 + log m / 4) * log (v / v0) * g * (B * c + v) :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right htp hg0) hV
  -- `E = v - c κ - g c + t g V`
  suffices hE : 0 ≤ v - c * k - g * c + t * g * (B * c + v) by
    have e : (B * c + v) - c ^ 2 = v - c * k - g * c := by rw [hg]; rw [ec]; ring
    nlinarith
  have hckv : c * k ≤ v / 2 := by have := kap_cee_le_half hv0; linarith
  by_cases htB : 1 ≤ t * B
  · have h1 : 0 ≤ g * c * (t * B - 1) := mul_nonneg (mul_nonneg hg0 hc.le) (by linarith)
    have h2 : 0 ≤ t * g * v := by positivity
    nlinarith
  push Not at htB
  set K := 6 + 3 * v + v ^ 2 with hK
  have hK0 : 0 < K := by positivity
  set C := v * (v + 1) / (v + 2) with hC
  have hcC : c ≤ C := cee_le hv0
  have hC0 : 0 ≤ C := by positivity
  have hckC : c * k ≤ C * (6 / K) := mul_le_mul hcC (kap_le_three hv0) hk.le hC0
  -- put in the bounds on `c`
  suffices hφ : 0 ≤ v - C * (6 / K) + t * g * v + g * C * (t * B - 1) by
    have : g * C * (t * B - 1) ≤ g * c * (t * B - 1) := by
      have := mul_nonneg (mul_nonneg hg0 (sub_nonneg.2 hcC)) (show 0 ≤ 1 - t * B by linarith)
      nlinarith
    nlinarith
  have hCv : C * (6 / K) ≤ v := by
    have a1 : C ≤ v := by rw [hC, div_le_iff₀ (by linarith)]; nlinarith
    have a2 : 6 / K ≤ 1 := by rw [div_le_one hK0, hK]; nlinarith
    calc C * (6 / K) ≤ v * 1 := mul_le_mul a1 a2 (by positivity) hv0.le
      _ = v := mul_one v
  -- as a concave quadratic in `B`
  have form : ∀ x, v - C * (6 / K) + t * (v - 1 - x) * v + (v - 1 - x) * C * (t * x - 1) =
      (v - C * (6 / K) + t * (v - 1) * v - (v - 1) * C) + (C + (v - 1) * C * t - t * v) * x - C * t * x ^ 2 := fun x => by ring
  rw [hg, form]
  obtain ⟨w, hw, hnum⟩ := some_w ha0 hs0
  -- the least that `B` can be
  have low : a * (v + 2) / (a + 3) * w ≤ B := by
    have h1 := mul_le_mul_of_nonneg_left (kap_ratio h00 hv) hm1
    have h2 : (m - 1) * (kap v0 * ((v + 2) / (v0 + 2)) * exp (-(v - v0))) = a * (v + 2) / (a + 3) * exp (-s) := by
      have : v0 + 2 = a + 3 := by rw [ev0]; ring
      rw [this, ← mul_assoc, ← mul_assoc, hp]; ring
    rw [h2] at h1
    exact (mul_le_mul_of_nonneg_left hw (by positivity)).trans h1
  -- the most
  obtain ⟨u, hu, hBu⟩ : ∃ u, B ≤ u ∧ 0 ≤ v - C * (6 / K) + t * (v - 1 - u) * v + (v - 1 - u) * C * (t * u - 1) := by
    by_cases h : t * (v - 1) ≤ 1
    · exact ⟨v - 1, by linarith, by simpa using hCv⟩
    · push Not at h
      have ht1 : 0 < t := by
        rcases ht0.eq_or_lt with h' | h'
        · rw [← h'] at h; linarith
        · exact h'
      refine ⟨1 / t, by rw [le_div_iff₀ ht1]; linarith, ?_⟩
      have e : t * (1 / t) = 1 := by field_simp
      have : 0 ≤ v - 1 - 1 / t := by rw [sub_nonneg, div_le_iff₀ ht1]; linarith
      rw [e, sub_self, mul_zero, add_zero]
      have : 0 ≤ t * (v - 1 - 1 / t) * v := by positivity
      linarith
  rw [form] at hBu
  refine quad_between (by positivity) ?_ hBu low hu
  rw [← form]
  have e : v - C * (6 / K) + t * (v - 1 - a * (v + 2) / (a + 3) * w) * v +
      (v - 1 - a * (v + 2) / (a + 3) * w) * C * (t * (a * (v + 2) / (a + 3) * w) - 1) =
      v * num a s w / ((a + 3) ^ 2 * (a + s + 3) * (6 + 3 * (1 + a + s) + (1 + a + s) ^ 2) * (2 * (2 * a + 2 + s))) := by
    have d1 : a + 3 ≠ 0 := by positivity
    have d2 : 1 + a + s + 2 ≠ 0 := by positivity
    have d2' : a + s + 3 ≠ 0 := by positivity
    have d3 : 6 + 3 * (1 + a + s) + (1 + a + s) ^ 2 ≠ 0 := by positivity
    have d4 : 2 * a + 2 + s ≠ 0 := by positivity
    rw [hC, hK, ht, ev, num]
    have e3 : 1 + a + s + 2 = a + s + 3 := by ring
    rw [e3]
    field_simp
    ring
  rw [e]
  exact div_nonneg (mul_nonneg hv0.le hnum) (by positivity)

/-- **Theorem 9** of larger_families.rst, the inequality it rests on. With `z₀ = log v₀` the place of the highest density, `μ ≥ 1` and
`p = 1/2 + log μ / 4`: `c² / V + p (z - z₀) f' ≤ 1` at every `z = log v`. (The page has it for `log μ ≤ 160`, a part by a computation.) -/
theorem expoweibull_second_core (hm : 1 ≤ m) (h0 : 0 < v0) (hp : rise m v0 = 0) (hv : 0 < v) :
    cee v ^ 2 / bend m v + (1 / 2 + log m / 4) * (log v - log v0) * rise m v ≤ 1 := by
  have hB : 0 < bend m v := lt_of_lt_of_le (expoweibull_bend_ge hv (by linarith)).2 (expoweibull_bend_ge hv (by linarith)).1
  have hp' : (m - 1) * kap v0 = v0 - 1 := by rw [rise] at hp; linarith
  have h1 : 1 ≤ v0 := by have := mul_nonneg (sub_nonneg.2 hm) (kap_pos h0).le; linarith
  rw [← log_div hv.ne' h0.ne']
  rcases le_total v0 v with h | h
  · have := above_peak h1 hp' h
    have h2 : cee v ^ 2 / bend m v ≤ 1 + (1 / 2 + log m / 4) * log (v / v0) * -rise m v := by
      rw [div_le_iff₀ hB]; linarith
    linarith
  · have hr : 0 ≤ rise m v := by
      have := mul_le_mul_of_nonneg_left (kap_anti hv h) (sub_nonneg.2 hm)
      rw [rise]; linarith
    have hl : log (v / v0) ≤ 0 := log_nonpos (by positivity) ((div_le_one h0).2 h)
    have hpp : 0 ≤ 1 / 2 + log m / 4 := by have := log_nonneg hm; positivity
    have h3 : (1 / 2 + log m / 4) * log (v / v0) * rise m v ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hpp hl) hr
    have h4 : cee v ^ 2 / bend m v ≤ 1 := by
      rw [div_le_one hB]
      have hc := cee_pos hv
      have h5 := kap_cee_le_half hv
      have h6 : (v - 1) * cee v ≤ (m - 1) * kap v * cee v := mul_le_mul_of_nonneg_right (by rw [rise] at hr; linarith) hc.le
      have e : cee v ^ 2 = (v - 1) * cee v + kap v * cee v := by rw [cee]; ring
      rw [bend, e]; linarith
    linarith

end Surpyval.LargerFamiliesExpoSecond

#print axioms Surpyval.LargerFamiliesExpoSecond.expoweibull_second_core
