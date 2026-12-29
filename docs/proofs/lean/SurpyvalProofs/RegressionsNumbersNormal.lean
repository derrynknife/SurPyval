import SurpyvalProofs.RegressionsNumbers

/-!
# The numbers of the curves: the normal law

Lemma 6 of `docs/proofs/regressions.rst` for the normal law, but for the fourth derivatives: `numbers_haz_normal` and `numbers_odds_normal`, for every `v` and with no computation. What `RegressionsNumbers.lean` has for the other laws.

`h = φ / (1 - Φ)` is `hazN`, and `m = 1 / h` is `mil`, whose slope is `v m - 1`. That `v λ'` falls comes down to `2m³ + v t² - 3mt > 0` with `t = 1 - v m` (`mil_third`), which three steps down is a bound of `m` by a quotient (`mil_quotient`).
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsNumbersNormal

open Surpyval.RegressionsLaw Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsNumbers

/-! ## Mills' ratio -/

/-- `(1 - Φ) / φ`. -/
noncomputable def mil (v : ℝ) : ℝ := (hazN v)⁻¹

lemma mil_pos (v : ℝ) : 0 < mil v := inv_pos.2 (hazN_pos v)

lemma mil_slope (v : ℝ) : HasDerivAt mil (v * mil v - 1) v := by
  have h := hazN_pos v
  refine ((hasDeriv_hazN v).inv h.ne').congr_deriv ?_
  unfold mil; field_simp; ring

/-- `t = 1 - v m`, and its slope `v t - m`. -/
lemma tee_slope (v : ℝ) : HasDerivAt (fun v => 1 - v * mil v) (v * (1 - v * mil v) - mil v) v :=
  (((hasDerivAt_id v).mul (mil_slope v)).const_sub 1).congr_deriv (by simp only [id]; ring)

lemma tee_pos (v : ℝ) : 0 < 1 - v * mil v := by
  have h := hazN_pos v
  rw [sub_pos, mil, ← div_eq_mul_inv, div_lt_one h]; exact lt_hazN v

/-- `(1 + v²) m > v`. -/
lemma mil_gt (v : ℝ) : 0 < mil v - v * (1 - v * mil v) := by
  have h := hazN_pos v; have a := (hazN_slope v).2; have b := lt_hazN v
  have e : mil v - v * (1 - v * mil v) = (1 + v ^ 2 - v * hazN v) / hazN v := by unfold mil; field_simp; ring
  rw [e]; refine div_pos ?_ h
  -- `h (h - v) < 1` and `(h - v)² ≥ 0`
  nlinarith [sq_nonneg (hazN v - v)]

/-- Something that goes to 0, and rises wherever it is not below 0, is below 0. -/
lemma neg_of_limit {f f' : ℝ → ℝ} {a : ℝ} (hd : ∀ v, a ≤ v → HasDerivAt f (f' v) v) (hp : ∀ v, a ≤ v → 0 ≤ f v → 0 < f' v) (lim : Tendsto f atTop (𝓝 0)) {v : ℝ} (hv : a ≤ v) : f v < 0 := by
  by_contra hno; push Not at hno
  have up : ∀ w, v ≤ w → f v ≤ f w := fun w hw => by
    have := image_le_of_deriv_right_lt_deriv_boundary (f := fun x => -f x) (f' := fun x => -f' x) (a := v) (b := w) (fun x hx => (hd x (hv.trans hx.1)).continuousAt.neg.continuousWithinAt)
      (fun x hx => (hd x (hv.trans hx.1)).neg.hasDerivWithinAt) (B := fun _ => -f v) (B' := fun _ => 0) le_rfl (fun x => hasDerivAt_const x _) (fun x hx e => by
        have : f x = f v := neg_inj.1 e
        have := hp x (hv.trans hx.1) (by rw [this]; exact hno); linarith) (right_mem_Icc.2 hw)
    linarith
  have mono : StrictMonoOn f (Ici v) := strictMonoOn_of_deriv_pos (convex_Ici v) (fun x hx => (hd x (hv.trans hx)).continuousAt.continuousWithinAt) fun x hx => by
    have hx' : v ≤ x := interior_subset hx
    rw [(hd x (hv.trans hx')).deriv]; exact hp x (hv.trans hx') (hno.trans (up x hx'))
  have h1 : f v < f (v + 1) := mono (mem_Ici.2 le_rfl) (mem_Ici.2 (by linarith)) (by linarith)
  have := ge_of_tendsto lim (by filter_upwards [eventually_ge_atTop (v + 1)] with w hw using mono.monotoneOn (mem_Ici.2 (by linarith)) (mem_Ici.2 (by linarith)) hw)
  linarith

/-- How `m`, `t` and `v t` go to 0. -/
lemma mil_far {v : ℝ} (hv : 1 ≤ v) : mil v ≤ 1 / v ∧ 1 - v * mil v ≤ 1 / v ∧ v * (1 - v * mil v) ≤ 1 / v := by
  have v0 : 0 < v := by linarith
  have t := tee_pos v; have g := mil_gt v; have m := mil_pos v
  have a : mil v ≤ 1 / v := by rw [le_div_iff₀ v0]; linarith
  have b : v * (1 - v * mil v) ≤ 1 / v := by linarith
  exact ⟨a, le_trans (by nlinarith) b, b⟩

lemma inv_far : Tendsto (fun v : ℝ => 1 / v) atTop (𝓝 0) := by simpa using tendsto_inv_atTop_zero

lemma mil_lim : Tendsto mil atTop (𝓝 0) := squeeze_zero' (Eventually.of_forall fun v => (mil_pos v).le) (by filter_upwards [eventually_ge_atTop 1] with v hv using (mil_far hv).1) inv_far
lemma tee_lim : Tendsto (fun v => 1 - v * mil v) atTop (𝓝 0) := squeeze_zero' (Eventually.of_forall fun v => (tee_pos v).le) (by filter_upwards [eventually_ge_atTop 1] with v hv using (mil_far hv).2.1) inv_far
lemma vtee_lim : Tendsto (fun v => v * (1 - v * mil v)) atTop (𝓝 0) := squeeze_zero' (by filter_upwards [eventually_ge_atTop 1] with v hv using mul_nonneg (by linarith) (tee_pos v).le) (by filter_upwards [eventually_ge_atTop 1] with v hv using (mil_far hv).2.2) inv_far

/-- `m > v (v⁴ + 8v² + 9) / (v⁶ + 9v⁴ + 15v² + 3)`. -/
lemma mil_quotient {v : ℝ} (hv : 0 ≤ v) : (v ^ 5 + 8 * v ^ 3 + 9 * v) / (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) < mil v := by
  have key := neg_of_limit (f := fun v => (v ^ 5 + 8 * v ^ 3 + 9 * v) / (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) - mil v) (a := 0)
    (f' := fun v => v * ((v ^ 5 + 8 * v ^ 3 + 9 * v) / (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) - mil v) + 12 * (v ^ 4 + 3) / (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) ^ 2) (fun v hv => by
      have a : HasDerivAt (fun v : ℝ => v ^ 5 + 8 * v ^ 3 + 9 * v) (5 * v ^ 4 + 24 * v ^ 2 + 9) v := (((hasDerivAt_pow 5 v).add ((hasDerivAt_pow 3 v).const_mul 8)).add ((hasDerivAt_id v).const_mul 9)).congr_deriv (by push_cast; ring)
      have b : HasDerivAt (fun v : ℝ => v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) (6 * v ^ 5 + 36 * v ^ 3 + 30 * v) v := ((((hasDerivAt_pow 6 v).add ((hasDerivAt_pow 4 v).const_mul 9)).add ((hasDerivAt_pow 2 v).const_mul 15)).add_const 3).congr_deriv (by push_cast; ring)
      refine ((a.div b (by positivity)).sub (mil_slope v)).congr_deriv ?_
      field_simp; ring)
    (fun v hv h => by have := mul_nonneg hv h; have : 0 < 12 * (v ^ 4 + 3) / (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) ^ 2 := by positivity
                      linarith)
    (by
      have : Tendsto (fun v : ℝ => (v ^ 5 + 8 * v ^ 3 + 9 * v) / (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3)) atTop (𝓝 0) := by
        refine squeeze_zero' (by filter_upwards [eventually_ge_atTop 1] with v hv; positivity) ?_ inv_far
        filter_upwards [eventually_ge_atTop 1] with v hv
        have v0 : 0 < v := by linarith
        rw [div_le_div_iff₀ (by positivity) v0]; nlinarith [pow_pos v0 4, pow_pos v0 2]
      simpa using this.sub mil_lim) hv
  linarith

/-- `4t < 3m² + v² t²`. -/
lemma mil_second {v : ℝ} (hv : 0 ≤ v) : 4 * (1 - v * mil v) - 3 * mil v ^ 2 - (v * (1 - v * mil v)) ^ 2 < 0 := by
  refine neg_of_limit (a := 0) (f := fun v => 4 * (1 - v * mil v) - 3 * mil v ^ 2 - (v * (1 - v * mil v)) ^ 2)
    (f' := fun v => 4 * (v * (1 - v * mil v) - mil v) - 3 * (2 * mil v * (v * mil v - 1)) - 2 * (v * (1 - v * mil v)) * ((1 - v * mil v) + v * (v * (1 - v * mil v) - mil v))) (fun v _ => ?_) (fun v hv h => ?_) ?_ hv
  · refine ((((tee_slope v).const_mul 4).sub (((mil_slope v).pow 2).const_mul 3)).sub (((hasDerivAt_id v).mul (tee_slope v)).pow 2)).congr_deriv ?_
    simp only [id, Pi.mul_apply]; push_cast; ring
  · -- the slope is a multiple of it, and a rest that `mil_quotient` makes positive
    have q := mil_quotient hv
    rw [div_lt_iff₀ (by positivity)] at q
    have e : 4 * (v * (1 - v * mil v) - mil v) - 3 * (2 * mil v * (v * mil v - 1)) - 2 * (v * (1 - v * mil v)) * ((1 - v * mil v) + v * (v * (1 - v * mil v) - mil v)) =
        2 * v * (v ^ 4 + 2 * v ^ 2 + 3) / (v ^ 4 + 3) * (4 * (1 - v * mil v) - 3 * mil v ^ 2 - (v * (1 - v * mil v)) ^ 2) + 2 * (mil v * (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) - (v ^ 5 + 8 * v ^ 3 + 9 * v)) / (v ^ 4 + 3) := by field_simp; ring
    rw [e]
    exact add_pos_of_nonneg_of_pos (mul_nonneg (by positivity) h) (div_pos (by linarith) (by positivity))
  · simpa using ((tee_lim.const_mul 4).sub ((mil_lim.pow 2).const_mul 3)).sub (vtee_lim.pow 2)

/-- `2m³ + v t² - 3mt > 0`. -/
lemma mil_third {v : ℝ} (hv : 0 ≤ v) : 0 < 2 * mil v ^ 3 + v * (1 - v * mil v) ^ 2 - 3 * mil v * (1 - v * mil v) := by
  have key := neg_of_limit (a := 0) (f := fun v => -(2 * mil v ^ 3 + v * (1 - v * mil v) * (1 - v * mil v) - 3 * mil v * (1 - v * mil v)))
    (f' := fun v => 3 * v * -(2 * mil v ^ 3 + v * (1 - v * mil v) * (1 - v * mil v) - 3 * mil v * (1 - v * mil v)) - (4 * (1 - v * mil v) - 3 * mil v ^ 2 - (v * (1 - v * mil v)) ^ 2)) (fun v _ => by
      refine (((((mil_slope v).pow 3).const_mul 2).add (((hasDerivAt_id v).mul (tee_slope v)).mul (tee_slope v))).sub (((mil_slope v).const_mul 3).mul (tee_slope v))).neg.congr_deriv ?_
      simp only [id, Pi.mul_apply]; push_cast; ring)
    (fun v hv h => by have := mil_second hv; have := mul_nonneg (mul_nonneg zero_le_three hv) h; linarith)
    (by simpa using ((((mil_lim.pow 3).const_mul 2).add (vtee_lim.mul tee_lim)).sub ((mil_lim.const_mul 3).mul tee_lim)).neg) hv
  nlinarith

/-! ## The normal law under the hazards -/

lemma normalHaz_forms (v : ℝ) : (hazCurve normalLaw).ψ' v = hazN v / cumHaz normalLaw v ∧ lamHaz normalLaw v = (hazN v - v) - hazN v / cumHaz normalLaw v := by
  have e2 : (hazCurve normalLaw).ψ' v = hazN v / cumHaz normalLaw v := by
    show normalLaw.f v / ((1 - normalLaw.F v) * cumHaz normalLaw v) = _; rw [← div_div, normal_haz]
  refine ⟨e2, ?_⟩
  rw [lamHaz, normal_haz, e2]; show -v + _ - _ = _; ring

lemma cum_slope (v : ℝ) : HasDerivAt (cumHaz normalLaw) (hazN v) v := by
  have q := one_sub normalLaw v
  refine (((normalLaw.slope_F v).const_sub 1).log q.ne').neg.congr_deriv ?_
  rw [← normal_haz]; show -(-normalLaw.f v / _) = _; ring

lemma cum_half : cumHaz normalLaw 0 = log 2 := by
  rw [cumHaz, normal_half, show (1 : ℝ) - 1 / 2 = 2⁻¹ by norm_num, log_inv, neg_neg]

lemma half_area : tailN 0 = allArea / 2 ∧ (allArea / 2) ^ 2 = π / 2 ∧ 1.25 < allArea / 2 := by
  have e : tailN 0 = allArea / 2 := by have := area_neg 0; rw [neg_zero] at this; unfold tailN; linarith
  have s : (allArea / 2) ^ 2 = π / 2 := by rw [allArea_eq, div_pow, sq_sqrt (by positivity)]; ring
  refine ⟨e, s, lt_of_pow_lt_pow_left₀ 2 (by linarith [allArea_pos']) ?_⟩
  rw [s]; linarith [pi_gt_d2]

lemma mil_zero : mil 0 ^ 2 = π / 2 := by
  have : mil 0 = tailN 0 := by unfold mil hazN; rw [show bell 0 = 1 by simp [bell]]; field_simp
  rw [this, half_area.1, half_area.2.1]

/-- `H` is above `t / (m (m - v t))` for `v ≥ 0`. -/
lemma cum_above {v : ℝ} (hv : 0 ≤ v) : (1 - v * mil v) / (mil v * (mil v - v * (1 - v * mil v))) < cumHaz normalLaw v := by
  have d : ∀ v, 0 ≤ v → HasDerivAt (fun v => cumHaz normalLaw v - (1 - v * mil v) / (mil v * (mil v - v * (1 - v * mil v))))
      ((2 * mil v ^ 3 + v * (1 - v * mil v) ^ 2 - 3 * mil v * (1 - v * mil v)) / (mil v * (mil v - v * (1 - v * mil v))) ^ 2) v := fun v _ => by
    have m := mil_pos v; have g := mil_gt v
    have h : hazN v = 1 / mil v := by unfold mil; rw [one_div, inv_inv]
    have b := (mil_slope v).mul ((mil_slope v).sub ((hasDerivAt_id v).mul (tee_slope v)))
    refine ((cum_slope v).sub ((tee_slope v).div b (mul_pos m g).ne')).congr_deriv ?_
    rw [h]
    simp only [id, Pi.mul_apply, Pi.sub_apply]
    set M := mil v
    have g' := g.ne'
    generalize hB : M - v * (1 - v * M) = B at *
    field_simp
    rw [← hB]; ring
  have mono := monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) (fun v hv => (d v hv).continuousAt.continuousWithinAt) (fun v hv => (d v (interior_subset hv)).differentiableAt.differentiableWithinAt) fun v hv => by
    rw [(d v (interior_subset hv)).deriv]; exact div_nonneg (mil_third (interior_subset hv)).le (sq_nonneg _)
  have := mono (mem_Ici.2 le_rfl) hv hv
  simp only [zero_mul, sub_zero, cum_half] at this
  have z : 1 / (mil 0 * mil 0) < log 2 := by
    rw [← pow_two, mil_zero, one_div_div, div_lt_iff₀ pi_pos]
    nlinarith [log_two_gt_d9, pi_gt_d2]
  linarith

lemma cum_atBot : Tendsto (cumHaz normalLaw) atBot (𝓝 0) := by
  have := ((normalLaw.bot.const_sub 1).log (by norm_num)).neg
  rw [sub_zero, log_one, neg_zero] at this; exact this

/-- Below 0, `h < 1 / -v`. -/
lemma haz_atBot : Tendsto hazN atBot (𝓝 0) := by
  refine squeeze_zero' (Eventually.of_forall fun v => (hazN_pos v).le) ?_ (inv_far.comp tendsto_neg_atBot_atTop)
  filter_upwards [eventually_lt_atBot 0] with v hv
  have := (hazN_slope v).2; have h := hazN_pos v
  show hazN v ≤ 1 / -v
  rw [le_div_iff₀ (by linarith)]; nlinarith

/-- `H (h - v) < h`, for every `v`. -/
lemma cum_below (v : ℝ) : cumHaz normalLaw v * (hazN v - v) / hazN v < 1 := by
  have u := fun v => sub_pos.2 (lt_hazN v)
  have d : ∀ v, HasDerivAt (fun v => hazN v / (hazN v - v) - cumHaz normalLaw v) (hazN v * (1 - hazN v * (hazN v - v)) / (hazN v - v) ^ 2) v := fun v => by
    refine (((hasDeriv_hazN v).div ((hasDeriv_hazN v).sub (hasDerivAt_id v)) (u v).ne').sub (cum_slope v)).congr_deriv ?_
    have := (u v).ne'
    simp only [Pi.sub_apply, id]
    field_simp; ring
  have mono : StrictMono fun v => hazN v / (hazN v - v) - cumHaz normalLaw v := strictMono_of_deriv_pos fun v => by
    rw [(d v).deriv]; exact div_pos (mul_pos (hazN_pos v) (by linarith [(hazN_slope v).2])) (pow_pos (u v) 2)
  have l1 : Tendsto (fun v => hazN v / (hazN v - v)) atBot (𝓝 0) := by
    refine squeeze_zero' (Eventually.of_forall fun v => (div_pos (hazN_pos v) (u v)).le) ?_ haz_atBot
    filter_upwards [eventually_le_atBot (-1)] with v hv
    exact div_le_self (hazN_pos v).le (by linarith [hazN_pos v])
  have l2 := cum_atBot
  have lim : Tendsto (fun v => hazN v / (hazN v - v) - cumHaz normalLaw v) atBot (𝓝 0) := by simpa using l1.sub l2
  have a := mono.monotone.le_of_tendsto lim (v - 1)
  have b := mono (sub_one_lt v)
  have : cumHaz normalLaw v < hazN v / (hazN v - v) := by linarith
  rw [lt_div_iff₀ (u v)] at this
  rwa [div_lt_one (hazN_pos v)]

/-- `v h < H (1 + v (h - v))` for `v ≥ 0`. -/
lemma cum_rises {v : ℝ} (hv : 0 ≤ v) : v * hazN v < cumHaz normalLaw v * (1 + v * (hazN v - v)) := by
  have u := fun v => sub_pos.2 (lt_hazN v)
  have p : ∀ v, 0 ≤ v → 0 < 1 + v * (hazN v - v) := fun v hv => by have := mul_nonneg hv (u v).le; linarith
  have d : ∀ v, 0 ≤ v → HasDerivAt (fun v => cumHaz normalLaw v - v * hazN v / (1 + v * (hazN v - v))) (hazN v * v * ((hazN v - v) + v * (v * (hazN v - v) + (hazN v - v) ^ 2 - 1)) / (1 + v * (hazN v - v)) ^ 2) v := fun v hv => by
    have a := (hasDerivAt_id v).mul (hasDeriv_hazN v)
    have b := ((hasDerivAt_id v).mul ((hasDeriv_hazN v).sub (hasDerivAt_id v))).const_add 1
    refine ((cum_slope v).sub (a.div b (p v hv).ne')).congr_deriv ?_
    have q := (p v hv).ne'
    simp only [id, Pi.mul_apply, Pi.sub_apply]
    field_simp; ring
  have mono := monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) (fun v hv => (d v hv).continuousAt.continuousWithinAt) (fun v hv => (d v (interior_subset hv)).differentiableAt.differentiableWithinAt) fun v hv => by
    have hv' : 0 ≤ v := interior_subset hv
    rw [(d v hv').deriv]
    refine div_nonneg (mul_nonneg (mul_nonneg (hazN_pos v).le hv') ?_) (sq_nonneg _)
    -- `2u² + v u > 1`, and `u (1 - v u) > 0`
    have a := pos_of_mul_pos_right (hazN_bend v) (hazN_pos v).le
    have b := (hazN_slope v).2
    have c := u v; have e := lt_hazN v
    have f : v * (hazN v - v) < 1 := by nlinarith
    have g := mul_pos c (sub_pos.2 f)
    have k := mul_nonneg hv' (show 0 ≤ (hazN v - v) ^ 2 + (v * (hazN v - v) + (hazN v - v) ^ 2 - 1) by nlinarith)
    nlinarith
  have := mono (mem_Ici.2 le_rfl) hv hv
  simp only [zero_mul, zero_div, sub_zero, cum_half] at this
  have l := log_pos one_lt_two
  rw [← div_lt_iff₀ (p v hv)]; linarith

/-- For `v ≤ 0`: `-v H ≤ h` and `-v h ≤ H (1 + v²)`. -/
lemma cum_low {v : ℝ} (hv : v ≤ 0) : -v * cumHaz normalLaw v ≤ hazN v ∧ -v * hazN v ≤ cumHaz normalLaw v * (1 + v ^ 2) := by
  constructor
  · rcases hv.eq_or_lt with rfl | hv
    · simpa using (hazN_pos 0).le
    · have a : 0 < -v := by linarith
      have q := one_sub normalLaw v
      have t := (tailN_far a).2.1
      have F : normalLaw.F v = tailN (-v) / allArea := by have := (normal_mirror (-v)).1; rw [neg_neg] at this; rw [this, normal_tail]
      have A := allArea_pos'
      have : -v * normalLaw.F v ≤ normalLaw.f v := by
        rw [F, normal_dens, ← bell_neg v, ← mul_div_assoc, div_le_div_iff_of_pos_right A]
        have := mul_lt_mul_of_pos_left t a
        have e : -v * (bell (-v) * (1 / -v)) = bell (-v) := by rw [mul_one_div, mul_div_assoc', mul_comm, mul_div_assoc, div_self a.ne', mul_one]
        linarith
      have b := mul_le_mul_of_nonneg_left (cumHaz_between normalLaw v).2 a.le
      rw [← normal_haz]
      refine b.trans ?_
      rw [← mul_div_assoc]; exact div_le_div_of_nonneg_right this q.le
  · have d : ∀ v, HasDerivAt (fun v => cumHaz normalLaw v + v * hazN v / (1 + v ^ 2)) (hazN v * (2 + v * hazN v * (1 + v ^ 2)) / (1 + v ^ 2) ^ 2) v := fun v => by
      have b : HasDerivAt (fun v : ℝ => 1 + v ^ 2) (2 * v) v := ((hasDerivAt_pow 2 v).const_add 1).congr_deriv (by push_cast; ring)
      refine ((cum_slope v).add (((hasDerivAt_id v).mul (hasDeriv_hazN v)).div b (by positivity))).congr_deriv ?_
      simp only [id, Pi.mul_apply]
      field_simp; ring
    have mono : MonotoneOn (fun v => cumHaz normalLaw v + v * hazN v / (1 + v ^ 2)) (Iic 0) := monotoneOn_of_deriv_nonneg (convex_Iic (0 : ℝ)) (fun v _ => (d v).continuousAt.continuousWithinAt) (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v hv => by
      have hv' : v ≤ 0 := interior_subset hv
      rw [(d v).deriv]
      refine div_nonneg (mul_nonneg (hazN_pos v).le ?_) (sq_nonneg _)
      -- `|v| (1 + v²) φ ≤ 2.5`
      have T : 1.25 ≤ tailN v := by
        have := half_area; have : tailN 0 ≤ tailN v := sub_le_sub_left (area_strictMono.monotone hv') _; linarith
      have b : -v * (1 + v ^ 2) * bell v ≤ 2.5 := by
        have e := quadratic_le_exp_of_nonneg (show 0 ≤ v ^ 2 / 2 by positivity)
        have : bell v * exp (v ^ 2 / 2) = 1 := by rw [bell, ← exp_add]; simp [neg_div]
        have p : -v * (1 + v ^ 2) ≤ 2.5 * exp (v ^ 2 / 2) := by nlinarith [sq_nonneg (v + 1), sq_nonneg (v ^ 2 + v), sq_nonneg (v ^ 2 + 2 * v)]
        have := mul_le_mul_of_nonneg_right p (bell_pos v).le
        nlinarith
      have h : -v * hazN v * (1 + v ^ 2) ≤ 2 := by
        rw [hazN, ← mul_div_assoc, div_mul_eq_mul_div, div_le_iff₀ (tailN_pos v)]; nlinarith
      nlinarith
    have lim : Tendsto (fun v => cumHaz normalLaw v + v * hazN v / (1 + v ^ 2)) atBot (𝓝 0) := by
      have l0 : Tendsto (fun v => v * hazN v / (1 + v ^ 2)) atBot (𝓝 0) := by
        refine squeeze_zero_norm (fun v => ?_) haz_atBot
        have h := hazN_pos v
        rw [norm_eq_abs, abs_div, abs_mul, abs_of_pos h, abs_of_pos (show 0 < 1 + v ^ 2 by positivity), div_le_iff₀ (by positivity)]
        have : |v| ≤ 1 + v ^ 2 := by rw [← sq_abs]; nlinarith [sq_nonneg (|v| - 1)]
        nlinarith
      simpa using cum_atBot.add l0
    have : 0 ≤ cumHaz normalLaw v + v * hazN v / (1 + v ^ 2) := le_of_tendsto lim (by filter_upwards [eventually_le_atBot v] with w hw using mono (hw.trans hv) hv hw)
    have e : v * hazN v / (1 + v ^ 2) * (1 + v ^ 2) = v * hazN v := by field_simp
    have := mul_nonneg this (show 0 ≤ 1 + v ^ 2 by positivity)
    rw [add_mul, e] at this; linarith

/-- **Lemma 6** of regressions.rst, the normal law under the hazards, but for the fourth derivatives. -/
theorem numbers_haz_normal :
    (∀ v, HasDerivAt (fun v => log ((hazCurve normalLaw).ψ' v)) (lamHaz normalLaw v) v) ∧ StrictMono (size (hazCurve normalLaw)) ∧ (∀ v, lamHaz normalLaw v < 0) ∧ AntitoneOn (fun v => v * lamHaz normalLaw v) (Ici 0) ∧
    Side (hazCurve normalLaw) (lamHaz normalLaw) (Iio 0) (fun v => -v ^ 2) (-1) 0 (fun _ => 1) ∧ Side (hazCurve normalLaw) (lamHaz normalLaw) (Ioi 0) (fun _ => 0) 0 2 (fun _ => 0) := by
  have P := fun v => (normalHaz_forms v).1
  have Lf := fun v => (normalHaz_forms v).2
  have Hp := cumHaz_pos normalLaw
  have U : ∀ v, cumHaz normalLaw v * (hazN v - v) / hazN v = cumHaz normalLaw v * (1 - v * mil v) := fun v => by have := hazN_pos v; unfold mil; field_simp
  have UA : AntitoneOn (fun v => cumHaz normalLaw v * (hazN v - v) / hazN v) (Ici 0) := by
    simp only [U]
    have d : ∀ v, HasDerivAt (fun v => cumHaz normalLaw v * (1 - v * mil v)) (hazN v * (1 - v * mil v) + cumHaz normalLaw v * (v * (1 - v * mil v) - mil v)) v := fun v => (cum_slope v).mul (tee_slope v)
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun v _ => (d v).continuousAt.continuousWithinAt) (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v hv => ?_
    rw [(d v).deriv]
    have a := cum_above (interior_subset hv : v ∈ Ici 0)
    have m := mil_pos v; have g := mil_gt v
    rw [div_lt_iff₀ (mul_pos m g)] at a
    have h : hazN v = 1 / mil v := by unfold mil; rw [one_div, inv_inv]
    have b : hazN v * (1 - v * mil v) ≤ cumHaz normalLaw v * (mil v - v * (1 - v * mil v)) := by
      rw [h, one_div, inv_mul_le_iff₀ m]; linarith
    linarith
  have neg : ∀ v, lamHaz normalLaw v < 0 := fun v => by
    rw [Lf, sub_neg, lt_div_iff₀ (Hp v)]
    have := cum_below v; rw [div_lt_one (hazN_pos v)] at this; linarith
  have rises : StrictMono (size (hazCurve normalLaw)) := size_mono (lamHaz_slope _) fun v => by
    rcases le_or_gt v 0 with hv | hv
    · have := mul_nonneg_of_nonpos_of_nonpos hv (neg v).le; linarith
    · have a := cum_rises hv.le
      have e : 1 + v * lamHaz normalLaw v = (cumHaz normalLaw v * (1 + v * (hazN v - v)) - v * hazN v) / cumHaz normalLaw v := by rw [Lf]; have := Hp v; field_simp; ring
      rw [e]; exact div_pos (by linarith) (Hp v)
  have fall := lam_falls hazN_pos Hp P Lf cum_below UA rises
  have low : ∀ v : ℝ, v < 0 → -1 ≤ size (hazCurve normalLaw) v - -v ^ 2 ∧ size (hazCurve normalLaw) v - -v ^ 2 ≤ 0 := fun v hv => by
    obtain ⟨a, b⟩ := cum_low hv.le
    have h := Hp v
    have e : size (hazCurve normalLaw) v - -v ^ 2 = v * (hazN v / cumHaz normalLaw v + v) := by rw [size, P]; ring
    rw [e]
    have a' : 0 ≤ hazN v / cumHaz normalLaw v + v := by have : -v ≤ hazN v / cumHaz normalLaw v := (le_div_iff₀ h).2 a
                                                        linarith
    have b' : -v * (hazN v / cumHaz normalLaw v) ≤ 1 + v ^ 2 := by rw [← mul_div_assoc, div_le_iff₀ h]; linarith
    exact ⟨by nlinarith, mul_nonpos_of_nonpos_of_nonneg hv.le a'⟩
  refine ⟨lamHaz_slope _, rises, neg, fall.2, ⟨low, fun v hv => ?_⟩, ⟨fun v hv => ?_, fun v hv => ?_⟩⟩
  · have hv' : v < 0 := hv
    have a := (low v hv').1
    have e : v * lamHaz normalLaw v = v * hazN v - (size (hazCurve normalLaw) v - -v ^ 2) := by rw [Lf, size, P]; ring
    show v * lamHaz normalLaw v ≤ 1
    rw [e]; nlinarith [mul_pos (neg_pos.2 hv') (hazN_pos v)]
  · have hv' : 0 < v := hv
    show 0 ≤ size _ v - 0 ∧ size _ v - 0 ≤ 2
    rw [sub_zero]
    refine ⟨mul_nonneg hv'.le ((hazCurve normalLaw).pos v).le, ?_⟩
    rw [size, P, ← mul_div_assoc, div_le_iff₀ (Hp v)]
    have d : ∀ v, HasDerivAt (fun v => 2 * cumHaz normalLaw v - v * hazN v) (hazN v * (1 - v * (hazN v - v))) v := fun v => by
      refine (((cum_slope v).const_mul 2).sub ((hasDerivAt_id v).mul (hasDeriv_hazN v))).congr_deriv ?_
      simp only [id]; ring
    have mono := monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) (fun v _ => (d v).continuousAt.continuousWithinAt) (fun v _ => (d v).differentiableAt.differentiableWithinAt) fun v _ => by
      rw [(d v).deriv]; refine mul_nonneg (hazN_pos v).le ?_
      have a := (hazN_slope v).2; have b := lt_hazN v; nlinarith [sq_nonneg (hazN v - v)]
    have := mono (mem_Ici.2 le_rfl) hv'.le hv'.le
    simp only [zero_mul, sub_zero] at this; linarith [Hp 0]
  · exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hv) (neg v).le

/-! ## The normal law under the odds -/

lemma normalOdds_forms (v : ℝ) : (oddsCurve normalLaw).ψ' v = hazN v + hazN (-v) ∧ lamOdds normalLaw v = hazN v - hazN (-v) - v := by
  have m := normal_mirror v
  have q := one_sub normalLaw v; have p := normalLaw.F_pos v
  have a : normalLaw.f v / normalLaw.F v = hazN (-v) := by rw [← normal_haz, m.1, m.2, sub_sub_cancel]
  constructor
  · rw [← a, ← normal_haz]; show normalLaw.f v / (normalLaw.F v * (1 - normalLaw.F v)) = _; field_simp; ring
  · rw [lamOdds, a, normal_haz]; show -v - _ + _ = _; ring

/-- `v (h(v) - v + h(-v)) ≤ 1` for `v > 0`. -/
lemma odds_rest {v : ℝ} (hv : 0 < v) : v * (hazN v - v + hazN (-v)) ≤ 1 := by
  -- `v (h - v)` by the quotient, and `h(-v)` by `Φ ≥ 1/2 + (v + v³/3) φ`
  have a : v * (hazN v - v) ≤ (v ^ 4 + 6 * v ^ 2 + 3) / (v ^ 4 + 8 * v ^ 2 + 9) := by
    have q := mil_quotient hv.le
    have h := hazN_pos v
    have : hazN v ≤ (v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) / (v ^ 5 + 8 * v ^ 3 + 9 * v) := by
      rw [le_div_iff₀ (by positivity)]
      rw [mil, div_lt_iff₀ (by positivity), inv_mul_eq_div, lt_div_iff₀ h] at q; linarith
    have e : v * ((v ^ 6 + 9 * v ^ 4 + 15 * v ^ 2 + 3) / (v ^ 5 + 8 * v ^ 3 + 9 * v) - v) = (v ^ 4 + 6 * v ^ 2 + 3) / (v ^ 4 + 8 * v ^ 2 + 9) := by field_simp; ring
    rw [← e]; exact mul_le_mul_of_nonneg_left (by linarith) hv.le
  have T : 1.25 + (v + v ^ 3 / 3) * bell v ≤ tailN (-v) := by
    have d : ∀ v, HasDerivAt (fun v => tailN (-v) - (v + v ^ 3 / 3) * bell v) (v ^ 4 / 3 * bell v) v := fun v => by
      have t := (hasDeriv_tailN (-v)).comp v (hasDerivAt_id v).neg
      have k : HasDerivAt (fun v : ℝ => v + v ^ 3 / 3) (1 + v ^ 2) v := ((hasDerivAt_id v).add ((hasDerivAt_pow 3 v).div_const 3)).congr_deriv (by push_cast; ring)
      refine ((show HasDerivAt (fun v => tailN (-v)) _ v from t).sub (k.mul (hasDeriv_bell v))).congr_deriv ?_
      rw [bell_neg]; ring
    have mono : Monotone fun v => tailN (-v) - (v + v ^ 3 / 3) * bell v := monotone_of_deriv_nonneg (fun v => (d v).differentiableAt) fun v => by rw [(d v).deriv]; have := bell_pos v; positivity
    have := mono hv.le
    have z := half_area
    norm_num at this z ⊢; linarith [z.1, z.2.2]
  have b : v * hazN (-v) ≤ (2 * v ^ 2 + 6) / (v ^ 4 + 8 * v ^ 2 + 9) := by
    have bp := bell_pos v
    rw [hazN, bell_neg, ← mul_div_assoc, div_le_div_iff₀ (tailN_pos _) (by positivity)]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left T (by positivity))
    have e := quadratic_le_exp_of_nonneg (show 0 ≤ v ^ 2 / 2 by positivity)
    have w : bell v * exp (v ^ 2 / 2) = 1 := by rw [bell, ← exp_add]; simp [neg_div]
    have p : v ^ 5 / 3 + 4 * v ^ 3 + 3 * v ≤ (2.5 * v ^ 2 + 7.5) * exp (v ^ 2 / 2) := by
      refine le_trans ?_ (mul_le_mul_of_nonneg_left e (by positivity))
      nlinarith [sq_nonneg (v - 1), sq_nonneg (v ^ 2 - v), sq_nonneg (v ^ 2 - 2 * v), sq_nonneg (v ^ 3 - v ^ 2), sq_nonneg (v ^ 3 - 2 * v ^ 2), mul_pos hv hv]
    have := mul_le_mul_of_nonneg_right p bp.le
    have e2 : (2.5 * v ^ 2 + 7.5) * exp (v ^ 2 / 2) * bell v = 2.5 * v ^ 2 + 7.5 := by rw [mul_assoc, mul_comm (exp _), w, mul_one]
    nlinarith
  have e : (v ^ 4 + 6 * v ^ 2 + 3) / (v ^ 4 + 8 * v ^ 2 + 9) + (2 * v ^ 2 + 6) / (v ^ 4 + 8 * v ^ 2 + 9) = 1 := by field_simp; ring
  rw [mul_add]; linarith

/-- **Lemma 6** of regressions.rst, the normal law under the odds, but for the fourth derivatives. -/
theorem numbers_odds_normal :
    (∀ v, HasDerivAt (fun v => log ((oddsCurve normalLaw).ψ' v)) (lamOdds normalLaw v) v) ∧ StrictMono (size (oddsCurve normalLaw)) ∧ (∀ v < 0, lamOdds normalLaw v < 0) ∧ (∀ v > 0, 0 < lamOdds normalLaw v) ∧
    Side (oddsCurve normalLaw) (lamOdds normalLaw) (Iio 0) (fun v => -v ^ 2) (-1) 0 (fun _ => 1) ∧ Side (oddsCurve normalLaw) (lamOdds normalLaw) (Ioi 0) (fun v => v ^ 2) 0 1 (fun _ => 1) := by
  have P := fun v => (normalOdds_forms v).1
  have Lf := fun v => (normalOdds_forms v).2
  -- `ψ'' = h'(v) - h'(-v)`, and `h'` rises
  have pos : ∀ v > 0, 0 < lamOdds normalLaw v := fun v hv => by
    have a := hazN_slope_mono (show -v < v by linarith)
    have h := add_pos (hazN_pos v) (hazN_pos (-v))
    refine pos_of_mul_pos_right (a := hazN v + hazN (-v)) ?_ h.le
    rw [Lf]; simp only at a; nlinarith
  have odd : ∀ v, lamOdds normalLaw (-v) = -lamOdds normalLaw v := fun v => by rw [Lf, Lf, neg_neg]; ring
  have se : ∀ v, size (oddsCurve normalLaw) (-v) = -size (oddsCurve normalLaw) v := fun v => by rw [size, size, P, P, neg_neg]; ring
  have neg : ∀ v < 0, lamOdds normalLaw v < 0 := fun v hv => by have := pos (-v) (by linarith); rw [odd] at this; linarith
  have rest : ∀ v > 0, 0 ≤ size (oddsCurve normalLaw) v - v ^ 2 ∧ size (oddsCurve normalLaw) v - v ^ 2 ≤ 1 := fun v hv => by
    have e : size (oddsCurve normalLaw) v - v ^ 2 = v * (hazN v - v + hazN (-v)) := by rw [size, P]; ring
    rw [e]; exact ⟨mul_nonneg hv.le (add_pos (sub_pos.2 (lt_hazN v)) (hazN_pos _)).le, odds_rest hv⟩
  have lam : ∀ v > 0, v * lamOdds normalLaw v ≤ 1 := fun v hv => by
    have := odds_rest hv; have := mul_pos hv (hazN_pos (-v)); rw [Lf]; nlinarith
  refine ⟨lamOdds_slope _, size_mono (lamOdds_slope _) fun v => ?_, neg, pos, ⟨fun v hv => ?_, fun v hv => ?_⟩, ⟨rest, lam⟩⟩
  · rcases le_total 0 v with hv | hv
    · rcases hv.eq_or_lt with rfl | hv
      · simp
      · have := mul_pos hv (pos v hv); linarith
    · rcases hv.eq_or_lt with rfl | hv
      · simp
      · have := mul_pos_of_neg_of_neg hv (neg v hv); linarith
  · have hv' : v < 0 := hv
    have := rest (-v) (by linarith)
    rw [se, neg_sq] at this
    show -1 ≤ size _ v - -v ^ 2 ∧ size _ v - -v ^ 2 ≤ 0
    constructor <;> linarith [this.1, this.2]
  · have hv' : v < 0 := hv
    have := lam (-v) (by linarith)
    rw [odd, neg_mul_neg] at this; exact this

end Surpyval.RegressionsNumbersNormal

#print axioms Surpyval.RegressionsNumbersNormal.numbers_haz_normal
#print axioms Surpyval.RegressionsNumbersNormal.numbers_odds_normal
