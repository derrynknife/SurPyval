import SurpyvalProofs.RegressionsBent
import SurpyvalProofs.NormalRegression

/-!
# The curves of the other baselines

Lemma 3 of `docs/proofs/regressions.rst`. `oddsCurve L` is `ψ(v) = log (F / (1 - F))` and `hazCurve L` is `ψ(v) = log (-log (1 - F))`, with their slopes, for a law `L` of `RegressionsLaw.lean`; the page's `λ` is `log ψ'`.

`odds_shapes` is (a) and (b) for the odds: the normal law, the smallest and the largest extreme value. `haz_shapes` is (a) to (d) for the hazards: the normal law (`κ = 2`), the logistic and the largest extreme value (`κ = 1`).
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsCurves

open Surpyval.RegressionsLaw Surpyval.RegressionsBent

/-! ## The two curves of a law -/

variable (L : Law)

lemma one_sub (v : ℝ) : 0 < 1 - L.F v := by linarith [L.F_lt_one v]

/-- The integral of the hazard, `H = -log (1 - F)`. -/
noncomputable def cumHaz (v : ℝ) : ℝ := -log (1 - L.F v)

lemma cumHaz_pos (v : ℝ) : 0 < cumHaz L v := neg_pos.2 (log_neg (one_sub L v) (by linarith [L.F_pos v]))

/-- `F ≤ H ≤ F / (1 - F)`. -/
lemma cumHaz_between (v : ℝ) : L.F v ≤ cumHaz L v ∧ cumHaz L v ≤ L.F v / (1 - L.F v) := by
  have q := one_sub L v
  constructor
  · unfold cumHaz; linarith [log_le_sub_one_of_pos q]
  · have := log_le_sub_one_of_pos (inv_pos.2 q)
    rw [log_inv] at this
    have e : L.F v / (1 - L.F v) = (1 - L.F v)⁻¹ - 1 := by field_simp; ring
    rw [e]; exact this

/-- The odds. -/
noncomputable def oddsCurve : Curve where
  ψ v := log (L.F v) - log (1 - L.F v)
  ψ' v := L.f v / (L.F v * (1 - L.F v))
  slope v := by
    have p := L.F_pos v; have q := one_sub L v
    refine (((L.slope_F v).log p.ne').sub (((L.slope_F v).const_sub 1).log q.ne')).congr_deriv ?_
    rw [Law.f]; field_simp; ring
  pos v := div_pos (L.f_pos v) (mul_pos (L.F_pos v) (one_sub L v))
  cont := L.continuous_f.div (L.continuous_F.mul (continuous_const.sub L.continuous_F)) fun v => (mul_pos (L.F_pos v) (one_sub L v)).ne'

/-- The hazards. -/
noncomputable def hazCurve : Curve where
  ψ v := log (cumHaz L v)
  ψ' v := L.f v / ((1 - L.F v) * cumHaz L v)
  slope v := by
    have q := one_sub L v
    have h := (((L.slope_F v).const_sub 1).log q.ne').neg
    refine (h.log (cumHaz_pos L v).ne').congr_deriv ?_
    show -(-exp (L.h v) / (1 - L.F v)) / cumHaz L v = _
    rw [Law.f]; have := cumHaz_pos L v; field_simp
  pos v := div_pos (L.f_pos v) (mul_pos (one_sub L v) (cumHaz_pos L v))
  cont := by
    have c : Continuous (cumHaz L) := (Continuous.log (continuous_const.sub L.continuous_F) fun v => (one_sub L v).ne').neg
    exact L.continuous_f.div ((continuous_const.sub L.continuous_F).mul c) fun v => (mul_pos (one_sub L v) (cumHaz_pos L v)).ne'

/-! ## The normal law -/

lemma allArea_pos' : 0 < allArea := (area_pos 0).trans (area_lt_all 0)

lemma normal_tail (v : ℝ) : 1 - normalLaw.F v = tailN v / allArea := by
  show 1 - area v / allArea = _
  have := allArea_pos'; unfold tailN; field_simp

lemma normal_dens (v : ℝ) : normalLaw.f v = bell v / allArea := by
  show exp (-v ^ 2 / 2 - log allArea) = _
  rw [exp_sub, exp_log allArea_pos', bell]

lemma normal_haz (v : ℝ) : normalLaw.f v / (1 - normalLaw.F v) = hazN v := by
  rw [normal_tail, normal_dens, hazN]; have := allArea_pos'; have := tailN_pos v; field_simp

lemma normal_mirror (v : ℝ) : normalLaw.F (-v) = 1 - normalLaw.F v ∧ normalLaw.f (-v) = normalLaw.f v := by
  constructor
  · rw [normal_tail, tailN]; show area (-v) / allArea = _; rw [area_neg]
  · rw [normal_dens, normal_dens, bell, bell, neg_sq]

lemma normal_half : normalLaw.F 0 = 1 / 2 := by have := (normal_mirror 0).1; rw [neg_zero] at this; linarith

/-- `1 - Φ(v) ≤ e^(-v²/2) / 2` for `v ≥ 0`. -/
lemma normal_tail_le {v : ℝ} (hv : 0 ≤ v) : 1 - normalLaw.F v ≤ exp (-v ^ 2 / 2) / 2 := by
  -- `(1 - Φ) e^(v²/2)` falls
  have d : ∀ x, HasDerivAt (fun x : ℝ => (1 - normalLaw.F x) * exp (x ^ 2 / 2)) ((1 - normalLaw.F x) * (x - hazN x) * exp (x ^ 2 / 2)) x := fun x => by
    have h1 : HasDerivAt (fun x : ℝ => exp (x ^ 2 / 2)) (exp (x ^ 2 / 2) * x) x := by
      have := ((hasDerivAt_pow 2 x).div_const 2).exp
      refine this.congr_deriv ?_; push_cast; ring
    refine (((normalLaw.slope_F x).const_sub 1).mul h1).congr_deriv ?_
    have q := one_sub normalLaw x
    have e : normalLaw.f x = hazN x * (1 - normalLaw.F x) := by rw [← normal_haz]; field_simp
    rw [show exp (normalLaw.h x) = normalLaw.f x from rfl, e]; ring
  have anti : Antitone fun x : ℝ => (1 - normalLaw.F x) * exp (x ^ 2 / 2) := antitone_of_deriv_nonpos (fun x => (d x).differentiableAt) fun x => by
    rw [(d x).deriv]
    have := lt_hazN x; have := one_sub normalLaw x
    exact mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos this.le (by linarith)) (exp_pos _).le
  have := anti hv
  simp only [normal_half] at this
  rw [show (0 : ℝ) ^ 2 / 2 = 0 by norm_num, exp_zero, mul_one] at this
  rw [show -v ^ 2 / 2 = -(v ^ 2 / 2) by ring, exp_neg]
  have p := exp_pos (v ^ 2 / 2)
  rw [show (exp (v ^ 2 / 2))⁻¹ / 2 = (1 / 2) / exp (v ^ 2 / 2) by field_simp, le_div_iff₀ p]; linarith

/-- `v < φ / (1 - Φ) ≤ v + 1` for `v ≥ 0`. -/
lemma hazN_le {v : ℝ} (hv : 0 ≤ v) : hazN v ≤ v + 1 := by
  have d : ∀ x, HasDerivAt (fun x => hazN x - x) (hazN x * (hazN x - x) - 1) x := fun x => (hasDeriv_hazN x).sub (hasDerivAt_id x)
  have anti : Antitone fun x => hazN x - x := antitone_of_deriv_nonpos (fun x => (d x).differentiableAt) fun x => by rw [(d x).deriv]; linarith [(hazN_slope x).2]
  have h0 : hazN 0 ≤ 1 := by
    have e : tailN 0 = allArea / 2 := by have := area_neg 0; rw [neg_zero] at this; unfold tailN; linarith
    have b : bell 0 = 1 := by simp [bell]
    have a : 2 ≤ allArea := by
      rw [allArea_eq]; exact le_sqrt_of_sq_le (by nlinarith [pi_gt_three])
    rw [hazN, e, b, div_le_one (by linarith)]; linarith
  have := anti hv
  simp only [sub_zero] at this; linarith

/-! ## Lemma 3 for the odds -/

lemma log_two_le : log 2 ≤ 1 := by have := log_le_sub_one_of_pos (show (0 : ℝ) < 2 by norm_num); linarith
lemma log_four_le : log 4 ≤ 2 := by rw [show (4 : ℝ) = 2 * 2 by norm_num, log_mul two_ne_zero two_ne_zero]; linarith [log_two_le]

/-- A slope below `4 (1 + |ψ|)`. -/
lemma log_slope_le {s u : ℝ} (hs : 0 < s) (h : s ≤ 4 * (1 + |u|)) : log s ≤ 2 + log (1 + |u|) := by
  have p : 0 < 1 + |u| := by positivity
  have := log_le_log hs h
  rw [log_mul four_ne_zero p.ne'] at this; linarith [log_four_le]

lemma normal_odds_mirror (v : ℝ) : (oddsCurve normalLaw).ψ (-v) = -(oddsCurve normalLaw).ψ v ∧ (oddsCurve normalLaw).ψ' (-v) = (oddsCurve normalLaw).ψ' v := by
  obtain ⟨a, b⟩ := normal_mirror v
  constructor
  · show log (normalLaw.F (-v)) - log (1 - normalLaw.F (-v)) = -(log (normalLaw.F v) - log (1 - normalLaw.F v))
    rw [a, sub_sub_cancel]; ring
  · show normalLaw.f (-v) / (normalLaw.F (-v) * (1 - normalLaw.F (-v))) = _
    rw [a, b, sub_sub_cancel, mul_comm]; rfl

lemma normal_odds_up {v : ℝ} (hv : 0 ≤ v) : v ^ 2 / 2 ≤ (oddsCurve normalLaw).ψ v ∧ (oddsCurve normalLaw).ψ' v ≤ 2 * (v + 1) := by
  have p : 1 / 2 ≤ normalLaw.F v := normal_half ▸ normalLaw.F_strictMono.monotone hv
  have q := one_sub normalLaw v
  constructor
  · show _ ≤ log (normalLaw.F v) - log (1 - normalLaw.F v)
    have a := log_le_log (by norm_num) p
    have b := log_le_log q (normal_tail_le hv)
    rw [log_div (exp_ne_zero _) two_ne_zero, log_exp] at b
    rw [log_div one_ne_zero two_ne_zero, log_one] at a
    linarith
  · show normalLaw.f v / (normalLaw.F v * (1 - normalLaw.F v)) ≤ _
    have e : normalLaw.f v / (normalLaw.F v * (1 - normalLaw.F v)) = hazN v / normalLaw.F v := by rw [← normal_haz]; field_simp
    rw [e, div_le_iff₀ (by linarith)]
    have := hazN_le hv
    nlinarith

lemma normal_odds : (oddsCurve normalLaw).Odds 2 := by
  have up : ∀ v, 0 ≤ v → |v| - 2 ≤ |(oddsCurve normalLaw).ψ v| ∧ log ((oddsCurve normalLaw).ψ' v) ≤ 2 + log (1 + |(oddsCurve normalLaw).ψ v|) := fun v hv => by
    obtain ⟨a, b⟩ := normal_odds_up hv
    have s : v ^ 2 / 2 ≤ |(oddsCurve normalLaw).ψ v| := a.trans (le_abs_self _)
    refine ⟨by rw [abs_of_nonneg hv]; nlinarith [sq_nonneg (v - 1)], log_slope_le ((oddsCurve normalLaw).pos v) (b.trans ?_)⟩
    nlinarith [sq_nonneg (v - 1)]
  have down : ∀ v, v ≤ 0 → |v| - 2 ≤ |(oddsCurve normalLaw).ψ v| ∧ log ((oddsCurve normalLaw).ψ' v) ≤ 2 + log (1 + |(oddsCurve normalLaw).ψ v|) := fun v hv => by
    have := up (-v) (by linarith)
    rwa [(normal_odds_mirror v).1, (normal_odds_mirror v).2, abs_neg, abs_neg] at this
  exact ⟨fun v => (le_total 0 v).elim (fun h => (up v h).1) fun h => (down v h).1, fun v => (le_total 0 v).elim (fun h => (up v h).2) fun h => (down v h).2⟩

lemma exp_neg_half {w : ℝ} (hw : 1 ≤ w) : exp (-w) ≤ 1 / 2 := by
  have h1 : 2 ≤ exp w := by linarith [add_one_le_exp w]
  rw [exp_neg, one_div]; exact inv_anti₀ two_pos h1

lemma min_odds_form (v : ℝ) : (oddsCurve minLaw).ψ v = log (1 - exp (-exp v)) + exp v ∧ (oddsCurve minLaw).ψ' v = exp v / (1 - exp (-exp v)) := by
  constructor
  · show log (1 - exp (-exp v)) - log (1 - (1 - exp (-exp v))) = _
    rw [sub_sub_cancel, log_exp]; ring
  · show exp (v - exp v) / ((1 - exp (-exp v)) * (1 - (1 - exp (-exp v)))) = _
    have p : 0 < 1 - exp (-exp v) := one_sub_pos v
    rw [sub_sub_cancel, sub_eq_add_neg v, exp_add]; have := exp_pos (-exp v); field_simp

lemma min_odds : (oddsCurve minLaw).Odds 2 := by
  have low : ∀ v, exp v - 1 ≤ |(oddsCurve minLaw).ψ v| := fun v => by
    rw [(min_odds_form v).1]
    have p : 0 < 1 - exp (-exp v) := one_sub_pos v
    rcases le_total 0 v with hv | hv
    · have w1 : 1 ≤ exp v := one_le_exp hv
      have a := log_le_log (by norm_num) (show 1 / 2 ≤ 1 - exp (-exp v) by linarith [exp_neg_half w1])
      rw [log_div one_ne_zero two_ne_zero, log_one] at a
      exact (by linarith [log_two_le] : exp v - 1 ≤ _).trans (le_abs_self _)
    · linarith [exp_le_one_iff.2 hv, abs_nonneg (log (1 - exp (-exp v)) + exp v)]
  constructor
  · intro v
    rcases le_total 0 v with hv | hv
    · rw [abs_of_nonneg hv]; linarith [low v, add_one_le_exp v]
    · rw [abs_of_nonpos hv, (min_odds_form v).1]
      have p : 0 < 1 - exp (-exp v) := one_sub_pos v
      have a := log_le_log p (show 1 - exp (-exp v) ≤ exp v by linarith [add_one_le_exp (-exp v)])
      rw [log_exp] at a
      have := neg_abs_le (log (1 - exp (-exp v)) + exp v)
      linarith [exp_le_one_iff.2 hv]
  · intro v
    refine log_slope_le ((oddsCurve minLaw).pos v) ?_
    have l := low v
    rw [(min_odds_form v).2]
    have p : 0 < 1 - exp (-exp v) := one_sub_pos v
    have w := exp_pos v
    have h : exp v / (1 - exp (-exp v)) ≤ 1 + exp v := by
      rw [div_le_iff₀ p]
      have e : exp (-exp v) * exp (exp v) = 1 := by rw [← exp_add]; simp
      have := mul_le_mul_of_nonneg_left (add_one_le_exp (exp v)) (exp_pos (-exp v)).le
      nlinarith
    linarith [abs_nonneg ((oddsCurve minLaw).ψ v)]

lemma max_mirror (v : ℝ) : (oddsCurve maxLaw).ψ v = -(oddsCurve minLaw).ψ (-v) ∧ (oddsCurve maxLaw).ψ' v = (oddsCurve minLaw).ψ' (-v) := by
  constructor
  · show log (exp (-exp (-v))) - log (1 - exp (-exp (-v))) = -(log (1 - exp (-exp (-v))) - log (1 - (1 - exp (-exp (-v)))))
    rw [sub_sub_cancel]; ring
  · show exp (-v - exp (-v)) / (exp (-exp (-v)) * (1 - exp (-exp (-v)))) = exp (-v - exp (-v)) / ((1 - exp (-exp (-v))) * (1 - (1 - exp (-exp (-v)))))
    rw [sub_sub_cancel, mul_comm]

lemma max_odds : (oddsCurve maxLaw).Odds 2 := by
  constructor
  · intro v; rw [(max_mirror v).1, abs_neg]; have := min_odds.a (-v); rwa [abs_neg] at this
  · intro v; rw [(max_mirror v).1, (max_mirror v).2, abs_neg]; exact min_odds.b (-v)

/-- **Lemma 3 (a) and (b)** of regressions.rst for the odds, of the normal law, the smallest and the largest extreme value. -/
theorem odds_shapes : (oddsCurve normalLaw).Odds 2 ∧ (oddsCurve minLaw).Odds 2 ∧ (oddsCurve maxLaw).Odds 2 := ⟨normal_odds, min_odds, max_odds⟩

/-! ## Lemma 3 for the hazards -/

/-- What Lemma 3 says of the curves of the hazards, with the constant `k` and `κ`. -/
structure Haz (C : Curve) (κ k : ℝ) : Prop where
  κpos : 0 < κ
  a : ∀ v, v ≤ 0 → |v| - k ≤ |C.ψ v|
  b : ∀ v, v ≤ 1 → log (C.ψ' v) ≤ k + log (1 + |C.ψ v|)
  c1 : ∀ v, 1 ≤ v → |C.ψ v - κ * log v| ≤ k
  c2 : ∀ v, 1 ≤ v → |log (C.ψ' v) + log v| ≤ k
  d : ∀ v, v ≤ 1 → -k ≤ log (C.ψ' v)

lemma Haz.mono {C : Curve} {κ k k' : ℝ} (h : Haz C κ k) (hk : k ≤ k') : Haz C κ k' :=
  ⟨h.κpos, fun v hv => by linarith [h.a v hv], fun v hv => by linarith [h.b v hv], fun v hv => (h.c1 v hv).trans hk, fun v hv => (h.c2 v hv).trans hk, fun v hv => by linarith [h.d v hv]⟩

/-- (c) with `κ = 1`, where `v ≤ H ≤ v + 1` and the hazard is between a half and 1. -/
lemma upper_one {v H r : ℝ} (hv : 1 ≤ v) (h1 : v ≤ H) (h2 : H ≤ v + 1) (h3 : 1 / 2 ≤ r) (h4 : r ≤ 1) : |log H - 1 * log v| ≤ 2 ∧ |log (r / H) + log v| ≤ 2 := by
  have v0 : 0 < v := by linarith
  have H0 : 0 < H := by linarith
  have a1 := log_le_log v0 h1
  have a2 := log_le_log H0 (show H ≤ 2 * v by linarith)
  rw [log_mul two_ne_zero v0.ne'] at a2
  have b1 := log_le_log (by norm_num) h3
  rw [log_div one_ne_zero two_ne_zero, log_one] at b1
  have b2 := log_nonpos (by linarith) h4
  have t := log_two_le
  rw [log_div (by linarith) H0.ne', one_mul]
  constructor <;> rw [abs_le] <;> constructor <;> linarith

lemma logistic_haz : Haz (hazCurve logisticLaw) 1 2 := by
  have S : ∀ v, 1 - logisticLaw.F v = 1 / (1 + exp v) := fun v => by show 1 - 1 / (1 + exp (-v)) = _; rw [LS.share_eq]; ring
  have H : ∀ v, cumHaz logisticLaw v = log (1 + exp v) := fun v => by rw [cumHaz, S, one_div, log_inv, neg_neg]
  have r : ∀ v, logisticLaw.f v / (1 - logisticLaw.F v) = logisticLaw.F v := fun v => by
    rw [S]
    show exp (v - 2 * log (1 + exp v)) / (1 / (1 + exp v)) = 1 / (1 + exp (-v))
    have p : 0 < 1 + exp v := by positivity
    rw [exp_sub, two_mul, exp_add, exp_log p, exp_neg]; have := exp_pos v; field_simp; ring
  have form : ∀ v, (hazCurve logisticLaw).ψ' v = logisticLaw.F v / cumHaz logisticLaw v := fun v => by
    show logisticLaw.f v / ((1 - logisticLaw.F v) * cumHaz logisticLaw v) = _
    rw [← div_div, r]
  have He : ∀ v, cumHaz logisticLaw v ≤ exp v := fun v => by rw [H]; linarith [log_le_sub_one_of_pos (show 0 < 1 + exp v by positivity)]
  refine ⟨one_pos, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_⟩
  · have a := log_le_log (cumHaz_pos _ v) (He v)
    rw [log_exp] at a
    have a' : (hazCurve logisticLaw).ψ v ≤ v := a
    rw [abs_of_nonpos hv]; linarith [neg_abs_le ((hazCurve logisticLaw).ψ v)]
  · have : (hazCurve logisticLaw).ψ' v ≤ 1 := by rw [form, div_le_one (cumHaz_pos _ v)]; exact (cumHaz_between _ v).1
    have := log_nonpos ((hazCurve logisticLaw).pos v).le this
    have := log_nonneg (show 1 ≤ 1 + |(hazCurve logisticLaw).ψ v| by linarith [abs_nonneg ((hazCurve logisticLaw).ψ v)])
    linarith
  all_goals try
    have h1 : v ≤ cumHaz logisticLaw v := by rw [H]; exact (le_log_iff_exp_le (by positivity)).2 (by linarith)
    have h2 : cumHaz logisticLaw v ≤ v + 1 := by
      rw [H, log_le_iff_le_exp (by positivity), exp_add]
      have : 2 ≤ exp 1 := by linarith [add_one_le_exp (1 : ℝ)]
      have : 1 ≤ exp v := one_le_exp (by linarith)
      nlinarith
    have h3 : 1 / 2 ≤ logisticLaw.F v := by
      show 1 / 2 ≤ 1 / (1 + exp (-v))
      exact one_div_le_one_div_of_le (by positivity) (by linarith [exp_le_one_iff.2 (show -v ≤ 0 by linarith)])
    have t := upper_one hv h1 h2 h3 (logisticLaw.F_lt_one v).le
  · exact t.1
  · rw [form]; exact t.2
  · have p := cumHaz_pos logisticLaw v
    have : 1 / 4 ≤ (hazCurve logisticLaw).ψ' v := by
      rw [form, le_div_iff₀ p]
      have e : logisticLaw.F v = exp v / (1 + exp v) := by have := S v; have q : 0 < 1 + exp v := by positivity
                                                           have : logisticLaw.F v = 1 - 1 / (1 + exp v) := by linarith
                                                           rw [this]; field_simp; ring
      have e3 : exp v ≤ 3 := (exp_le_exp.2 hv).trans exp_one_lt_three.le
      have : 1 / 4 * exp v ≤ logisticLaw.F v := by rw [e, le_div_iff₀ (by positivity)]; nlinarith [exp_pos v]
      linarith [He v]
    have := log_le_log (by norm_num) this
    rw [log_div one_ne_zero four_ne_zero, log_one] at this; linarith [log_four_le]

lemma max_haz : Haz (hazCurve maxLaw) 1 2 := by
  -- `q = e^(-v)`
  have S : ∀ v, 1 - maxLaw.F v = 1 - exp (-exp (-v)) := fun v => rfl
  have ee : ∀ q : ℝ, exp (-q) * exp q = 1 := fun q => by rw [← exp_add]; simp
  have G : ∀ v, 0 < exp (exp (-v)) - 1 := fun v => by linarith [add_one_lt_exp (exp_pos (-v)).ne', exp_pos (-v)]
  have r : ∀ v, maxLaw.f v / (1 - maxLaw.F v) = exp (-v) / (exp (exp (-v)) - 1) := fun v => by
    have p := one_sub maxLaw v; have g := G v
    rw [div_eq_div_iff p.ne' g.ne', S]
    show exp (-v - exp (-v)) * (exp (exp (-v)) - 1) = _
    rw [sub_eq_add_neg, exp_add]; linear_combination exp (-v) * ee (exp (-v))
  have form : ∀ v, (hazCurve maxLaw).ψ' v = exp (-v) / (exp (exp (-v)) - 1) / cumHaz maxLaw v := fun v => by
    show maxLaw.f v / ((1 - maxLaw.F v) * cumHaz maxLaw v) = _
    rw [← div_div, r]
  have He : ∀ v, cumHaz maxLaw v ≤ 1 / (exp (exp (-v)) - 1) := fun v => by
    refine (cumHaz_between maxLaw v).2.trans_eq ?_
    have p := one_sub maxLaw v; have g := G v
    rw [div_eq_div_iff p.ne' g.ne', S]
    show exp (-exp (-v)) * (exp (exp (-v)) - 1) = _
    linear_combination ee (exp (-v))
  have two : (2 : ℝ) ≤ exp 1 := by linarith [add_one_le_exp (1 : ℝ)]
  -- below 0 the curve is steep
  have steep : ∀ v, v ≤ 0 → exp (-v) - 1 ≤ |(hazCurve maxLaw).ψ v| := fun v hv => by
    have q1 : 1 ≤ exp (-v) := one_le_exp (by linarith)
    have a := log_le_log (cumHaz_pos _ v) (He v)
    rw [one_div, log_inv] at a
    have b : exp (-v) - 1 ≤ log (exp (exp (-v)) - 1) := by
      rw [le_log_iff_exp_le (G v)]
      have e : exp (exp (-v)) = exp (exp (-v) - 1) * exp 1 := by rw [← exp_add]; ring_nf
      have : 1 ≤ exp (exp (-v) - 1) := one_le_exp (by linarith)
      rw [e]; nlinarith
    have a' : (hazCurve maxLaw).ψ v ≤ -log (exp (exp (-v)) - 1) := a
    linarith [neg_abs_le ((hazCurve maxLaw).ψ v)]
  -- above 1
  have upper : ∀ v, 1 ≤ v → |log (cumHaz maxLaw v) - 1 * log v| ≤ 2 ∧ |log (exp (-v) / (exp (exp (-v)) - 1) / cumHaz maxLaw v) + log v| ≤ 2 := fun v hv => by
    have q0 := exp_pos (-v)
    have q1 : exp (-v) ≤ 1 / 2 := exp_neg_half hv
    have f1 : 1 - exp (-exp (-v)) ≤ exp (-v) := by linarith [add_one_le_exp (-exp (-v))]
    -- `e^q - 1` is between `q` and `2 q`
    have g1 : exp (-v) ≤ exp (exp (-v)) - 1 := by linarith [add_one_le_exp (exp (-v))]
    have g2 : exp (exp (-v)) - 1 ≤ 2 * exp (-v) := by
      have := add_one_le_exp (-exp (-v))
      have e := ee (exp (-v))
      have : 1 / (1 - exp (-v)) ≥ exp (exp (-v)) := by rw [ge_iff_le, le_div_iff₀ (by linarith)]; nlinarith [exp_pos (exp (-v))]
      have h : 1 / (1 - exp (-v)) ≤ 1 + 2 * exp (-v) := by rw [div_le_iff₀ (by linarith)]; nlinarith
      linarith
    have f2 : exp (-v) / 2 ≤ 1 - exp (-exp (-v)) := by
      have g := G v
      have e := ee (exp (-v))
      have : exp (exp (-v)) ≤ 2 := by linarith
      have : exp (-exp (-v)) ≥ 1 / 2 := by have := exp_pos (-exp (-v)); nlinarith
      have h : 1 - exp (-exp (-v)) = exp (-exp (-v)) * (exp (exp (-v)) - 1) := by linear_combination -e
      rw [h]; nlinarith
    have h1 : v ≤ cumHaz maxLaw v := by
      have := log_le_log (one_sub maxLaw v) f1
      rw [log_exp] at this; unfold cumHaz; linarith
    have h2 : cumHaz maxLaw v ≤ v + 1 := by
      have := log_le_log (by positivity) f2
      rw [log_div (exp_ne_zero _) two_ne_zero, log_exp] at this
      show -log (1 - exp (-exp (-v))) ≤ _
      linarith [log_two_le]
    have g := G v
    exact upper_one hv h1 h2 (r := exp (-v) / (exp (exp (-v)) - 1)) (by rw [le_div_iff₀ g]; linarith) (by rw [div_le_one g]; exact g1)
  refine ⟨one_pos, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_⟩
  · rw [abs_of_nonpos hv]; linarith [steep v hv, add_one_le_exp (-v)]
  · refine log_slope_le ((hazCurve maxLaw).pos v) ?_
    have q0 := exp_pos (-v); have g := G v; have h := cumHaz_pos maxLaw v
    have a : (hazCurve maxLaw).ψ' v ≤ 1 + exp (-v) := by
      rw [form, div_le_iff₀ h, div_le_iff₀ g]
      have h1 : exp (-exp (-v)) ≤ cumHaz maxLaw v := (cumHaz_between maxLaw v).1
      have h2 : (1 + exp (-v)) * exp (-exp (-v)) * (exp (exp (-v)) - 1) ≤ (1 + exp (-v)) * cumHaz maxLaw v * (exp (exp (-v)) - 1) :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1 (by positivity)) g.le
      have h3 : (1 + exp (-v)) * exp (-exp (-v)) * (exp (exp (-v)) - 1) = (1 + exp (-v)) * (1 - exp (-exp (-v))) := by linear_combination (1 + exp (-v)) * ee (exp (-v))
      have h4 : exp (-v) ≤ (1 + exp (-v)) * (1 - exp (-exp (-v))) := by
        have := mul_le_mul_of_nonneg_left (add_one_le_exp (exp (-v))) (exp_pos (-exp (-v))).le
        rw [ee] at this; nlinarith
      linarith
    rcases le_total v 0 with hv0 | hv0
    · linarith [steep v hv0, abs_nonneg ((hazCurve maxLaw).ψ v)]
    · linarith [exp_le_one_iff.2 (show -v ≤ 0 by linarith), abs_nonneg ((hazCurve maxLaw).ψ v)]
  · exact (upper v hv).1
  · rw [form]; exact (upper v hv).2
  · have g := G v; have h := cumHaz_pos maxLaw v
    have a : exp (-1) ≤ (hazCurve maxLaw).ψ' v := by
      refine (exp_le_exp.2 (show -1 ≤ -v by linarith)).trans ?_
      rw [form, le_div_iff₀ h, le_div_iff₀ g]
      have := mul_le_mul_of_nonneg_right (He v) g.le
      rw [one_div_mul_cancel g.ne'] at this
      nlinarith [exp_pos (-v)]
    have := log_le_log (exp_pos _) a
    rw [log_exp] at this; linarith

lemma normal_hazard : ∃ k, Haz (hazCurve normalLaw) 2 k := by
  have form : ∀ v, (hazCurve normalLaw).ψ' v = hazN v / cumHaz normalLaw v := fun v => by
    show normalLaw.f v / ((1 - normalLaw.F v) * cumHaz normalLaw v) = _
    rw [← div_div, normal_haz]
  have half : ∀ v, v ≤ 0 → normalLaw.F v ≤ 1 / 2 := fun v hv => normal_half ▸ normalLaw.F_strictMono.monotone hv
  have c0 := hazN_pos (-1)
  refine ⟨max 2 (-log (hazN (-1))), ?_⟩
  have key : Haz (hazCurve normalLaw) 2 (max 2 (-log (hazN (-1)))) := by
    have two : (2 : ℝ) ≤ max 2 (-log (hazN (-1))) := le_max_left _ _
    -- below 0
    have low : ∀ v, v ≤ 0 → v ^ 2 / 2 ≤ |(hazCurve normalLaw).ψ v| := fun v hv => by
      have q : 1 / 2 ≤ 1 - normalLaw.F v := by linarith [half v hv]
      have a : cumHaz normalLaw v ≤ exp (-v ^ 2 / 2) := by
        refine (cumHaz_between normalLaw v).2.trans ?_
        rw [div_le_iff₀ (by linarith)]
        have := normal_tail_le (show 0 ≤ -v by linarith)
        rw [(normal_mirror v).1, sub_sub_cancel, neg_sq] at this
        nlinarith [exp_pos (-v ^ 2 / 2)]
      have := log_le_log (cumHaz_pos _ v) a
      rw [log_exp] at this
      have : (hazCurve normalLaw).ψ v ≤ -v ^ 2 / 2 := this
      linarith [neg_abs_le ((hazCurve normalLaw).ψ v)]
    -- above 1
    have up : ∀ v, 1 ≤ v → v ^ 2 / 2 ≤ cumHaz normalLaw v ∧ cumHaz normalLaw v ≤ 3 * v ^ 2 := fun v hv => by
      have v0 : 0 ≤ v := by linarith
      have q := one_sub normalLaw v
      constructor
      · have := log_le_log q (normal_tail_le v0)
        rw [log_div (exp_ne_zero _) two_ne_zero, log_exp] at this
        unfold cumHaz; linarith [log_nonneg (show (1 : ℝ) ≤ 2 by norm_num)]
      · -- `1 - Φ ≥ φ / (v + 1)`
        have a : normalLaw.f v / (v + 1) ≤ 1 - normalLaw.F v := by
          have := hazN_le v0
          rw [← normal_haz, div_le_iff₀ q] at this
          rw [div_le_iff₀ (by linarith)]; linarith
        have b := log_le_log (div_pos (normalLaw.f_pos v) (by linarith)) a
        rw [log_div (normalLaw.f_pos v).ne' (by linarith), Law.f, log_exp] at b
        have e : normalLaw.h v = -v ^ 2 / 2 - log allArea := rfl
        have c : log (v + 1) ≤ v := by linarith [log_le_sub_one_of_pos (show 0 < v + 1 by linarith)]
        have d : log allArea ≤ 1 := by
          rw [allArea_eq, log_sqrt (by positivity)]
          have h : 2 * π ≤ exp 2 := by
            have h1 : (2.7182818283 : ℝ) < exp 1 := exp_one_gt_d9
            have : exp 2 = exp 1 * exp 1 := by rw [← exp_add]; norm_num
            rw [this]; nlinarith [pi_lt_d2]
          have := (log_le_iff_le_exp (by positivity)).2 h
          linarith
        rw [e] at b
        unfold cumHaz; nlinarith
    refine ⟨two_pos, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_⟩
    · rw [abs_of_nonpos hv]; nlinarith [low v hv, sq_nonneg (v + 1)]
    · refine (log_slope_le ((hazCurve normalLaw).pos v) ?_).trans (by linarith)
      have q := one_sub normalLaw v; have F0 := normalLaw.F_pos v
      have a : (hazCurve normalLaw).ψ' v ≤ (oddsCurve normalLaw).ψ' v := by
        show normalLaw.f v / ((1 - normalLaw.F v) * cumHaz normalLaw v) ≤ normalLaw.f v / (normalLaw.F v * (1 - normalLaw.F v))
        rw [mul_comm (normalLaw.F v)]
        exact div_le_div_of_nonneg_left (normalLaw.f_pos v).le (by positivity) (mul_le_mul_of_nonneg_left (cumHaz_between normalLaw v).1 q.le)
      refine a.trans ?_
      rcases le_total v 0 with hv0 | hv0
      · have b := (normal_odds_up (show 0 ≤ -v by linarith)).2
        rw [(normal_odds_mirror v).2] at b
        nlinarith [low v hv0, sq_nonneg (v + 1)]
      · have b := (normal_odds_up hv0).2
        linarith [abs_nonneg ((hazCurve normalLaw).ψ v)]
    · obtain ⟨a, b⟩ := up v hv
      have v0 : 0 < v := by linarith
      have h := cumHaz_pos normalLaw v
      have a' := log_le_log (by positivity) a
      have b' := log_le_log h b
      rw [log_div (by positivity) two_ne_zero, log_pow] at a'
      rw [log_mul (by norm_num) (by positivity), log_pow] at b'
      push_cast at a' b'
      have l3 : log 3 ≤ 2 := (log_le_log (by norm_num) (by norm_num : (3 : ℝ) ≤ 4)).trans log_four_le
      refine (abs_le.2 ⟨?_, ?_⟩ : |log (cumHaz normalLaw v) - 2 * log v| ≤ 2).trans two <;> linarith [log_two_le]
    · obtain ⟨a, b⟩ := up v hv
      have v0 : 0 < v := by linarith
      have h := cumHaz_pos normalLaw v
      have r1 := lt_hazN v; have r2 := hazN_le v0.le
      rw [form, ← log_mul (div_pos (hazN_pos v) h).ne' v0.ne']
      have e : hazN v / cumHaz normalLaw v * v = hazN v * v / cumHaz normalLaw v := by ring
      rw [e]
      have p : 0 < hazN v * v := mul_pos (hazN_pos v) v0
      have lo : 1 / 4 ≤ hazN v * v / cumHaz normalLaw v := by rw [le_div_iff₀ h]; nlinarith
      have hi : hazN v * v / cumHaz normalLaw v ≤ 4 := by rw [div_le_iff₀ h]; nlinarith
      have l1 := log_le_log (by norm_num) lo
      have l2 := log_le_log (div_pos p h) hi
      rw [log_div one_ne_zero four_ne_zero, log_one] at l1
      refine (abs_le.2 ⟨?_, ?_⟩ : |log (hazN v * v / cumHaz normalLaw v)| ≤ 2).trans two <;> linarith [log_four_le]
    · -- `ψ' ≥ φ / Φ`, the hazard of the mirror image, which rises
      have h := cumHaz_pos normalLaw v; have q := one_sub normalLaw v; have F0 := normalLaw.F_pos v
      have a : hazN (-v) ≤ (hazCurve normalLaw).ψ' v := by
        have e : hazN (-v) = normalLaw.f v / normalLaw.F v := by rw [← normal_haz, (normal_mirror v).1, (normal_mirror v).2, sub_sub_cancel]
        rw [e]
        show _ ≤ normalLaw.f v / ((1 - normalLaw.F v) * cumHaz normalLaw v)
        refine div_le_div_of_nonneg_left (normalLaw.f_pos v).le (by positivity) ?_
        have := (cumHaz_between normalLaw v).2
        rw [le_div_iff₀ q] at this; linarith
      have rise : hazN (-1) ≤ hazN (-v) := by
        have mono : Monotone hazN := monotone_of_deriv_nonneg (fun x => (hasDeriv_hazN x).differentiableAt) fun x => by
          rw [(hasDeriv_hazN x).deriv]; exact mul_nonneg (hazN_pos x).le (by linarith [lt_hazN x])
        exact mono (by linarith)
      have := log_le_log c0 (rise.trans a)
      linarith [le_max_right 2 (-log (hazN (-1)))]
  exact key

/-- **Lemma 3** of regressions.rst for the hazards, (a) to (d): the normal law with `κ = 2`, the logistic and the largest extreme value with `κ = 1`. -/
theorem haz_shapes : (∃ k, Haz (hazCurve normalLaw) 2 k) ∧ Haz (hazCurve logisticLaw) 1 2 ∧ Haz (hazCurve maxLaw) 1 2 := ⟨normal_hazard, logistic_haz, max_haz⟩

end Surpyval.RegressionsCurves

#print axioms Surpyval.RegressionsCurves.odds_shapes
#print axioms Surpyval.RegressionsCurves.haz_shapes
