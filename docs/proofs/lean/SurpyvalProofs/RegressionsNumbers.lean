import SurpyvalProofs.RegressionsConjugate

/-!
# The numbers of the curves: the logistic and the extreme values

Lemma 6 of `docs/proofs/regressions.rst`, what it says of `F(v) = v ψ'(v)` and `λ' = (log ψ')'`: that `F` rises, the sign of `λ'`, that `v λ'` falls for the hazards above 0, and the numbers of the package's table `_SIDES`. Here for every `v`, with no computation, for the logistic and the largest extreme value under the hazards (`numbers_haz_logistic`, `numbers_haz_max`) and the two extreme values under the odds (`numbers_odds_min`, `numbers_odds_max`). The normal law is in `RegressionsNumbersNormal.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsNumbers

open Surpyval.RegressionsLaw Surpyval.RegressionsBent Surpyval.RegressionsCurves Surpyval.RegressionsCeiling Surpyval.RegressionsConjugate

/-! ## `λ'` -/

/-- `λ'` under the hazards. -/
noncomputable def lamHaz (L : Law) (v : ℝ) : ℝ := L.h' v + L.f v / (1 - L.F v) - (hazCurve L).ψ' v

/-- `λ'` under the odds. -/
noncomputable def lamOdds (L : Law) (v : ℝ) : ℝ := L.h' v - L.f v / L.F v + L.f v / (1 - L.F v)

lemma lamHaz_slope (L : Law) (v : ℝ) : HasDerivAt (fun v => log ((hazCurve L).ψ' v)) (lamHaz L v) v := by
  have q := one_sub L; have p := cumHaz_pos L; have f := L.f_pos
  have dH : HasDerivAt (cumHaz L) (L.f v / (1 - L.F v)) v := by
    refine (((L.slope_F v).const_sub 1).log (q v).ne').neg.congr_deriv ?_
    show -(-L.f v / _) = _; ring
  have e : (fun v => log ((hazCurve L).ψ' v)) = fun v => L.h v - (log (1 - L.F v) + log (cumHaz L v)) := funext fun v => by
    show log (L.f v / ((1 - L.F v) * cumHaz L v)) = _
    rw [log_div (f v).ne' (mul_pos (q v) (p v)).ne', log_mul (q v).ne' (p v).ne', Law.f, log_exp]
  rw [e]
  refine ((L.slope_h v).sub ((((L.slope_F v).const_sub 1).log (q v).ne').add (dH.log (p v).ne'))).congr_deriv ?_
  show L.h' v - (-L.f v / (1 - L.F v) + L.f v / (1 - L.F v) / cumHaz L v) = L.h' v + L.f v / (1 - L.F v) - L.f v / ((1 - L.F v) * cumHaz L v)
  rw [div_div]; ring

lemma lamOdds_slope (L : Law) (v : ℝ) : HasDerivAt (fun v => log ((oddsCurve L).ψ' v)) (lamOdds L v) v := by
  have q := one_sub L; have p := L.F_pos; have f := L.f_pos
  have e : (fun v => log ((oddsCurve L).ψ' v)) = fun v => L.h v - (log (L.F v) + log (1 - L.F v)) := funext fun v => by
    show log (L.f v / (L.F v * (1 - L.F v))) = _
    rw [log_div (f v).ne' (mul_pos (p v) (q v)).ne', log_mul (p v).ne' (q v).ne', Law.f, log_exp]
  rw [e]
  refine ((L.slope_h v).sub (((L.slope_F v).log (p v).ne').add (((L.slope_F v).const_sub 1).log (q v).ne'))).congr_deriv ?_
  show L.h' v - (L.f v / L.F v + -L.f v / (1 - L.F v)) = _
  unfold lamOdds; ring

/-! ## `F(v) = v ψ'(v)` -/

/-- The page's `F`. -/
noncomputable def size (C : Curve) (v : ℝ) : ℝ := v * C.ψ' v

variable {C : Curve} {lam1 : ℝ → ℝ}

lemma size_slope (hl : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (v : ℝ) : HasDerivAt (size C) (C.ψ' v * (1 + v * lam1 v)) v := by
  have d : HasDerivAt C.ψ' (C.ψ' v * lam1 v) v := by
    have := (hl v).exp
    rw [exp_log (C.pos v)] at this
    exact this.congr_of_eventuallyEq (Eventually.of_forall fun v => (exp_log (C.pos v)).symm)
  refine ((hasDerivAt_id v).mul d).congr_deriv ?_
  simp only [id]; ring

/-- `F` rises where `1 + v λ' > 0`. -/
lemma size_mono (hl : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (h : ∀ v, 0 < 1 + v * lam1 v) : StrictMono (size C) :=
  strictMono_of_deriv_pos fun v => by rw [(size_slope hl v).deriv]; exact mul_pos (C.pos v) (h v)

/-- What the package's `Side` says of one side `I` of 0: `F` is what grows and a rest between two numbers, and `v λ'` is at most `most`. -/
structure Side (C : Curve) (lam1 : ℝ → ℝ) (I : Set ℝ) (grows : ℝ → ℝ) (low high : ℝ) (most : ℝ → ℝ) : Prop where
  rest : ∀ v ∈ I, low ≤ size C v - grows v ∧ size C v - grows v ≤ high
  lam : ∀ v ∈ I, v * lam1 v ≤ most v

/-! ## The hazards in common: `λ' = -(ψ') (1 - U)` -/

/-- With `a` the hazard, `k` the slope of its log and `H` its integral, `λ' = k - a / H`, `F = v a / H` and `U = H k / a`: if `U` is between 0 and 1 and falls above 0, and `F` rises, `v λ'` falls above 0. -/
lemma lam_falls {a k H : ℝ → ℝ} (ha : ∀ v, 0 < a v) (hH : ∀ v, 0 < H v) (hψ : ∀ v, C.ψ' v = a v / H v) (hlam : ∀ v, lam1 v = k v - a v / H v) (h1 : ∀ v, H v * k v / a v < 1) (hU : AntitoneOn (fun v => H v * k v / a v) (Ici 0)) (hF : StrictMono (size C)) :
    (∀ v, lam1 v < 0) ∧ AntitoneOn (fun v => v * lam1 v) (Ici 0) := by
  have e : ∀ v, lam1 v = -(C.ψ' v * (1 - H v * k v / a v)) := fun v => by rw [hlam, hψ]; have := ha v; have := hH v; field_simp; ring
  refine ⟨fun v => by rw [e]; exact neg_neg_of_pos (mul_pos (C.pos v) (sub_pos.2 (h1 v))), fun x hx y hy hxy => ?_⟩
  have f : ∀ v, v * lam1 v = -(size C v * (1 - H v * k v / a v)) := fun v => by rw [e, size]; ring
  simp only [f]
  have s0 : ∀ v ∈ Ici (0 : ℝ), 0 ≤ size C v := fun v hv => mul_nonneg hv (C.pos v).le
  refine neg_le_neg (mul_le_mul (hF.monotone hxy) (sub_le_sub_left (hU hx hy hxy) 1) (sub_pos.2 (h1 x)).le (s0 y hy))

/-! ## Two bounds of the logarithm -/

/-- `(6x + 3x²) / (6 + 6x + x²) ≤ log (1 + x) ≤ x (6 + x) / (6 + 4x)`. -/
lemma log_bounds {x : ℝ} (hx : 0 ≤ x) : (6 * x + 3 * x ^ 2) / (6 + 6 * x + x ^ 2) ≤ log (1 + x) ∧ log (1 + x) ≤ x * (6 + x) / (6 + 4 * x) := by
  have dl : ∀ x : ℝ, 0 ≤ x → HasDerivAt (fun x : ℝ => log (1 + x)) (1 / (1 + x)) x := fun x hx => ((hasDerivAt_id x).const_add 1).log (show (1 : ℝ) + x ≠ 0 by positivity)
  constructor
  · have d : ∀ x : ℝ, 0 ≤ x → HasDerivAt (fun x : ℝ => log (1 + x) - (6 * x + 3 * x ^ 2) / (6 + 6 * x + x ^ 2)) (x ^ 4 / ((1 + x) * (6 + 6 * x + x ^ 2) ^ 2)) x := fun x hx => by
      have a : HasDerivAt (fun x : ℝ => 6 * x + 3 * x ^ 2) (6 + 6 * x) x := (((hasDerivAt_id x).const_mul 6).add ((hasDerivAt_pow 2 x).const_mul 3)).congr_deriv (by push_cast; ring)
      have b : HasDerivAt (fun x : ℝ => 6 + 6 * x + x ^ 2) (6 + 2 * x) x := ((((hasDerivAt_id x).const_mul 6).const_add 6).add (hasDerivAt_pow 2 x)).congr_deriv (by push_cast; ring)
      refine ((dl x hx).sub (a.div b (by positivity))).congr_deriv ?_
      field_simp; ring
    have m := monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => by
      have hx' : 0 ≤ x := interior_subset hx
      rw [(d x hx').deriv]; positivity
    have := m (mem_Ici.2 le_rfl) hx hx
    norm_num at this; linarith
  · have d : ∀ x : ℝ, 0 ≤ x → HasDerivAt (fun x : ℝ => x * (6 + x) / (6 + 4 * x) - log (1 + x)) (4 * x ^ 3 / ((1 + x) * (6 + 4 * x) ^ 2)) x := fun x hx => by
      have a : HasDerivAt (fun x : ℝ => x * (6 + x)) (6 + 2 * x) x := ((hasDerivAt_id x).mul ((hasDerivAt_id x).const_add 6)).congr_deriv (by simp only [id]; ring)
      have b : HasDerivAt (fun x : ℝ => 6 + 4 * x) 4 x := (((hasDerivAt_id x).const_mul 4).const_add 6).congr_deriv (by ring)
      refine ((a.div b (by positivity)).sub (dl x hx)).congr_deriv ?_
      field_simp; ring
    have m := monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => by
      have hx' : 0 ≤ x := interior_subset hx
      rw [(d x hx').deriv]; positivity
    have := m (mem_Ici.2 le_rfl) hx hx
    norm_num at this; linarith

/-- `p + p²/2 ≤ -log (1 - p)`. -/
lemma log_two_terms {y : ℝ} (h0 : 0 ≤ y) (h1 : y < 1) : y + y ^ 2 / 2 ≤ -log (1 - y) := by
  have d : ∀ x ∈ Icc 0 y, HasDerivAt (fun x : ℝ => -log (1 - x) - (x + x ^ 2 / 2)) (x ^ 2 / (1 - x)) x := fun x hx => by
    have q : 0 < 1 - x := by linarith [hx.2]
    refine ((((hasDerivAt_id x).const_sub 1).log (show 1 - x ≠ 0 from q.ne')).neg.sub ((hasDerivAt_id x).add ((hasDerivAt_pow 2 x).div_const 2))).congr_deriv ?_
    simp only [id]; push_cast; field_simp; ring
  have m := monotoneOn_of_deriv_nonneg (convex_Icc 0 y) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => by
    rw [(d x (interior_subset hx)).deriv]; have := (interior_subset hx : x ∈ Icc 0 y).2; exact div_nonneg (sq_nonneg _) (by linarith)
  have := m (left_mem_Icc.2 h0) (right_mem_Icc.2 h0) h0
  norm_num at this; linarith

/-- `1 + t + t²/2 + t³/6 ≤ e^t` for every `t`. -/
lemma cubic_le_exp (t : ℝ) : 1 + t + t ^ 2 / 2 + t ^ 3 / 6 ≤ exp t := by
  have d2 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => exp t - (1 + t + t ^ 2 / 2)) (exp t - (1 + t)) t := fun t => by
    refine ((hasDerivAt_exp t).sub (((hasDerivAt_id t).const_add 1).add ((hasDerivAt_pow 2 t).div_const 2))).congr_deriv ?_
    push_cast; ring
  have d3 : ∀ t : ℝ, HasDerivAt (fun t : ℝ => exp t - (1 + t + t ^ 2 / 2 + t ^ 3 / 6)) (exp t - (1 + t + t ^ 2 / 2)) t := fun t => by
    refine ((hasDerivAt_exp t).sub ((((hasDerivAt_id t).const_add 1).add ((hasDerivAt_pow 2 t).div_const 2)).add ((hasDerivAt_pow 3 t).div_const 6))).congr_deriv ?_
    push_cast; ring
  have m2 : Monotone fun t : ℝ => exp t - (1 + t + t ^ 2 / 2) := monotone_of_deriv_nonneg (fun t => (d2 t).differentiableAt) fun t => by rw [(d2 t).deriv]; linarith [add_one_le_exp t]
  rcases le_total 0 t with h | h
  · have m := monotoneOn_of_deriv_nonneg (convex_Ici (0 : ℝ)) (fun t _ => (d3 t).continuousAt.continuousWithinAt) (fun t _ => (d3 t).differentiableAt.differentiableWithinAt) fun t ht => by
      rw [(d3 t).deriv]; have := m2 (interior_subset ht : t ∈ Ici 0); norm_num at this ⊢; linarith
    have := m (mem_Ici.2 le_rfl) h h; norm_num at this; linarith
  · have m := antitoneOn_of_deriv_nonpos (convex_Iic (0 : ℝ)) (fun t _ => (d3 t).continuousAt.continuousWithinAt) (fun t _ => (d3 t).differentiableAt.differentiableWithinAt) fun t ht => by
      rw [(d3 t).deriv]; have := m2 (interior_subset ht : t ∈ Iic 0); norm_num at this ⊢; linarith
    have := m h (mem_Iic.2 le_rfl) h; norm_num at this; linarith

/-- `-log x` is below its tangents. -/
lemma neg_log_le {x a : ℝ} (hx : 0 < x) (ha : 0 < a) : x * -log x ≤ a - x * (1 + log a) := by
  have := log_le_sub_one_of_pos (div_pos ha hx)
  rw [log_div ha.ne' hx.ne', le_sub_iff_add_le, le_div_iff₀ hx] at this; linarith

/-- The numbers of `log` that are used. -/
lemma log_numbers : -(1.205 : ℝ) ≤ log 0.3 ∧ -(1.3094 : ℝ) ≤ log 0.27 ∧ -(0.9417 : ℝ) ≤ log 0.39 := by
  have key : ∀ {a b : ℝ} (n : ℕ), 0 < a → 0 ≤ b → 1 / a ≤ (∑ i ∈ Finset.range n, b ^ i / i.factorial) → -b ≤ log a := fun {a b} n ha hb h => by
    rw [le_log_iff_exp_le ha, exp_neg, ← one_div, one_div_le (exp_pos _) ha]
    exact h.trans (sum_le_exp_of_nonneg hb n)
  refine ⟨key 10 (by norm_num) (by norm_num) ?_, key 12 (by norm_num) (by norm_num) ?_, key 10 (by norm_num) (by norm_num) ?_⟩ <;> norm_num [Finset.sum_range_succ, Nat.factorial]

/-! ## The logistic law under the hazards -/

lemma logistic_forms (v : ℝ) : cumHaz logisticLaw v = log (1 + exp v) ∧ (hazCurve logisticLaw).ψ' v = logisticLaw.F v / cumHaz logisticLaw v ∧ lamHaz logisticLaw v = (1 - logisticLaw.F v) - logisticLaw.F v / cumHaz logisticLaw v := by
  have q := one_sub logisticLaw v; have p := cumHaz_pos logisticLaw v; have F := logisticLaw.F_pos v
  have e2 : (hazCurve logisticLaw).ψ' v = logisticLaw.F v / cumHaz logisticLaw v := by
    show logisticLaw.f v / ((1 - logisticLaw.F v) * cumHaz logisticLaw v) = _; rw [logistic_f]; field_simp
  refine ⟨?_, e2, ?_⟩
  · have e : 1 - logisticLaw.F v = (1 + exp v)⁻¹ := by rw [logistic_F_exp]; have := exp_pos v; field_simp; ring
    rw [cumHaz, e, log_inv, neg_neg]
  · rw [lamHaz, e2, logistic_h', logistic_f]; field_simp; ring

/-- **Lemma 6** of regressions.rst, the logistic law under the hazards, but for the fourth derivatives. -/
theorem numbers_haz_logistic :
    (∀ v, HasDerivAt (fun v => log ((hazCurve logisticLaw).ψ' v)) (lamHaz logisticLaw v) v) ∧ StrictMono (size (hazCurve logisticLaw)) ∧ (∀ v, lamHaz logisticLaw v < 0) ∧ AntitoneOn (fun v => v * lamHaz logisticLaw v) (Ici 0) ∧
    Side (hazCurve logisticLaw) (lamHaz logisticLaw) (Iio 0) (fun v => v) 0 0.15 (fun _ => 0.14) ∧ Side (hazCurve logisticLaw) (lamHaz logisticLaw) (Ioi 0) (fun _ => 0) 0 1 (fun _ => 0) := by
  have H := fun v => (logistic_forms v).1
  have P := fun v => (logistic_forms v).2.1
  have Lf := fun v => (logistic_forms v).2.2
  have Hp := cumHaz_pos logisticLaw
  have Fe := logistic_F_exp
  have Fp := logisticLaw.F_pos
  have q := one_sub logisticLaw
  have U : ∀ v, cumHaz logisticLaw v * (1 - logisticLaw.F v) / logisticLaw.F v = log (1 + exp v) * exp (-v) := fun v => by rw [H, Fe, exp_neg]; have := exp_pos v; field_simp; ring
  have ll : ∀ v, log (1 + exp v) < exp v := fun v => by have := log_lt_sub_one_of_pos (show 0 < 1 + exp v by positivity) (by linarith [exp_pos v]); linarith
  have lg : ∀ v, logisticLaw.F v < log (1 + exp v) := fun v => by
    have p : 0 < 1 + exp v := by positivity
    have := log_lt_sub_one_of_pos (inv_pos.2 p) (inv_ne_one.2 (by linarith [exp_pos v] : (1 : ℝ) + exp v ≠ 1))
    rw [log_inv] at this
    replace this : 1 - (1 + exp v)⁻¹ < log (1 + exp v) := by linarith
    rw [Fe]; refine lt_of_le_of_lt (le_of_eq ?_) this; have := exp_pos v; field_simp; ring
  have U1 : ∀ v, cumHaz logisticLaw v * (1 - logisticLaw.F v) / logisticLaw.F v < 1 := fun v => by
    rw [U, exp_neg, ← div_eq_mul_inv, div_lt_one (exp_pos v)]; exact ll v
  have UA : Antitone fun v => cumHaz logisticLaw v * (1 - logisticLaw.F v) / logisticLaw.F v := by
    simp only [U]
    have d : ∀ v, HasDerivAt (fun v => log (1 + exp v) * exp (-v)) ((logisticLaw.F v - log (1 + exp v)) * exp (-v)) v := fun v => by
      have a : HasDerivAt (fun v => log (1 + exp v)) (logisticLaw.F v) v := by rw [Fe]; exact ((hasDerivAt_exp v).const_add 1).log (by positivity)
      have b : HasDerivAt (fun v : ℝ => exp (-v)) (-exp (-v)) v := by simpa using (hasDerivAt_id v).neg.exp
      exact (a.mul b).congr_deriv (by ring)
    exact antitone_of_deriv_nonpos (fun v => (d v).differentiableAt) fun v => by rw [(d v).deriv]; exact mul_nonpos_of_nonpos_of_nonneg (by linarith [lg v]) (exp_pos _).le
  have vH : ∀ v, 0 < v → v < cumHaz logisticLaw v := fun v _ => by rw [H]; exact (lt_log_iff_exp_lt (by positivity)).2 (by linarith)
  have F1 : ∀ v, 0 < v → size (hazCurve logisticLaw) v < 1 := fun v hv => by
    rw [size, P, ← mul_div_assoc, div_lt_one (Hp v)]
    have := logisticLaw.F_lt_one v; nlinarith [vH v hv]
  have neg : ∀ v, lamHaz logisticLaw v < 0 := fun v => by
    rw [Lf, sub_neg, lt_div_iff₀ (Hp v)]
    have := U1 v; rw [div_lt_one (Fp v)] at this; linarith
  have rises : StrictMono (size (hazCurve logisticLaw)) := size_mono (lamHaz_slope _) fun v => by
    rcases le_or_gt v 0 with hv | hv
    · have := mul_nonneg_of_nonpos_of_nonpos hv (neg v).le; linarith
    · have a := F1 v hv; have b := mul_pos hv (q v)
      have : v * lamHaz logisticLaw v = v * (1 - logisticLaw.F v) - size (hazCurve logisticLaw) v := by rw [Lf, size, P]; ring
      linarith
  have fall := lam_falls Fp Hp P Lf U1 (UA.antitoneOn _) rises
  refine ⟨lamHaz_slope _, rises, neg, fall.2, ⟨fun v hv => ?_, fun v hv => ?_⟩, ⟨fun v hv => ?_, fun v hv => ?_⟩⟩
  · -- below 0, with `x = e^v`
    set x := exp v with hx
    have x0 : 0 < x := exp_pos v
    have x1 : x < 1 := exp_lt_one_iff.2 hv
    have ex : v = log x := (log_exp v).symm
    obtain ⟨-, l2⟩ := log_bounds x0.le
    have Hv : 0 < log (1 + x) := log_pos (by linarith)
    have e : size (hazCurve logisticLaw) v - v = -log x * (1 - x / ((1 + x) * log (1 + x))) := by rw [size, P, H, Fe, ← hx, ex, div_div]; ring
    have low : 0 ≤ 1 - x / ((1 + x) * log (1 + x)) := by
      rw [sub_nonneg, div_le_one (by positivity)]
      have := lg v; rw [Fe, ← hx, div_lt_iff₀ (by positivity)] at this; linarith
    have hl : 0 ≤ -log x := neg_nonneg.2 (log_nonpos x0.le x1.le)
    show 0 ≤ size (hazCurve logisticLaw) v - v ∧ size (hazCurve logisticLaw) v - v ≤ 0.15
    rw [e]
    refine ⟨mul_nonneg hl low, ?_⟩
    have up : 1 - x / ((1 + x) * log (1 + x)) ≤ x * ((3 + x) / ((1 + x) * (6 + x))) := by
      have : (6 + 4 * x) / ((1 + x) * (6 + x)) ≤ x / ((1 + x) * log (1 + x)) := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        rw [le_div_iff₀ (by positivity)] at l2
        nlinarith
      have e : 1 - (6 + 4 * x) / ((1 + x) * (6 + x)) = x * ((3 + x) / ((1 + x) * (6 + x))) := by field_simp; ring
      linarith
    have t := neg_log_le x0 (show (0 : ℝ) < 0.3 by norm_num)
    have n := log_numbers.1
    have t2 : x * -log x ≤ 0.3 + 0.205 * x := by nlinarith
    calc -log x * (1 - x / ((1 + x) * log (1 + x))) ≤ -log x * (x * ((3 + x) / ((1 + x) * (6 + x)))) := mul_le_mul_of_nonneg_left up hl
      _ = (x * -log x) * ((3 + x) / ((1 + x) * (6 + x))) := by ring
      _ ≤ (0.3 + 0.205 * x) * ((3 + x) / ((1 + x) * (6 + x))) := mul_le_mul_of_nonneg_right t2 (by positivity)
      _ ≤ 0.15 := by rw [← mul_div_assoc, div_le_iff₀ (by positivity)]; nlinarith
  · set x := exp v with hx
    have x0 : 0 < x := exp_pos v
    have x1 : x < 1 := exp_lt_one_iff.2 hv
    have ex : v = log x := (log_exp v).symm
    obtain ⟨l1, -⟩ := log_bounds x0.le
    have Hv : 0 < log (1 + x) := log_pos (by linarith)
    have hl : 0 ≤ -log x := neg_nonneg.2 (log_nonpos x0.le x1.le)
    have e : v * lamHaz logisticLaw v = -log x * ((x / log (1 + x) - 1) / (1 + x)) := by rw [Lf, H, Fe, ← hx, ex]; field_simp; ring
    show v * lamHaz logisticLaw v ≤ 0.14
    rw [e]
    have up : x / log (1 + x) - 1 ≤ x * ((3 + x) / (6 + 3 * x)) := by
      have : x / log (1 + x) ≤ (6 + 6 * x + x ^ 2) / (6 + 3 * x) := by
        rw [div_le_div_iff₀ Hv (by positivity)]
        rw [div_le_iff₀ (by positivity)] at l1; nlinarith
      have e : (6 + 6 * x + x ^ 2) / (6 + 3 * x) - 1 = x * ((3 + x) / (6 + 3 * x)) := by field_simp; ring
      linarith
    have t := neg_log_le x0 (show (0 : ℝ) < 0.27 by norm_num)
    have n := log_numbers.2.1
    have t2 : x * -log x ≤ 0.27 + 0.3094 * x := by nlinarith
    calc -log x * ((x / log (1 + x) - 1) / (1 + x)) ≤ -log x * (x * ((3 + x) / (6 + 3 * x)) / (1 + x)) := mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right up (by positivity)) hl
      _ = (x * -log x) * ((3 + x) / (6 + 3 * x) / (1 + x)) := by ring
      _ ≤ (0.27 + 0.3094 * x) * ((3 + x) / (6 + 3 * x) / (1 + x)) := mul_le_mul_of_nonneg_right t2 (by positivity)
      _ ≤ 0.14 := by rw [div_div, ← mul_div_assoc, div_le_iff₀ (by positivity)]; nlinarith
  · show 0 ≤ size _ v - 0 ∧ size _ v - 0 ≤ 1
    rw [sub_zero]; exact ⟨mul_nonneg (le_of_lt hv) ((hazCurve logisticLaw).pos v).le, (F1 v hv).le⟩
  · exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hv) (neg v).le

/-! ## The smallest extreme value under the odds, and its mirror image -/

lemma min_forms (v : ℝ) : (oddsCurve minLaw).ψ' v = exp v + share (exp v) ∧ lamOdds minLaw v = 1 - share (exp v) := by
  have w := exp_pos v
  have e := em1_pos w
  constructor
  · rw [(min_odds_form v).2, share, exp_neg]; field_simp; ring
  · have a := slope_haz .running v; have b := slope_haz .found v
    simp only [gSlope] at a b
    rw [lamOdds, b, show minLaw.f v / (1 - minLaw.F v) = exp v by linarith]
    show 1 - exp v - share (exp v) + exp v = _; ring

/-- `1 - w/2 ≤ s ≤ 1 - w/2 + w²/12`. -/
lemma share_bounds {w : ℝ} (hw : 0 < w) : 1 - w / 2 ≤ share w ∧ share w ≤ 1 - w / 2 + w ^ 2 / 12 := by
  have e := em1_pos hw
  constructor
  · -- `w + 2s` does not fall, and `s ≥ e^(-u)` near 0
    by_contra h; push Not at h
    set g := 2 - (w + 2 * share w) with hg
    have g0 : 0 < g := by linarith
    set u := min w (g / 2) with hu
    have u0 : 0 < u := lt_min hw (by linarith)
    have a := (share_facts u0 (min_le_left w (g / 2))).2
    have eu := em1_pos u0
    have s1 : 1 - u ≤ share u := by
      rw [share, le_div_iff₀ eu]
      have := mul_le_mul_of_nonneg_right (add_one_le_exp (-u)) (exp_pos u).le
      rw [← exp_add, neg_add_cancel, exp_zero] at this; nlinarith
    have := min_le_right w (g / 2)
    linarith
  · rw [share, div_le_iff₀ e]
    have t := sum_le_exp_of_nonneg hw.le 6
    norm_num [Finset.sum_range_succ, Nat.factorial] at t
    have c : 0 < 1 - w / 2 + w ^ 2 / 12 := by nlinarith [sq_nonneg (w - 3)]
    have := mul_le_mul_of_nonneg_left (show w + w ^ 2 / 2 + w ^ 3 / 6 + w ^ 4 / 24 + w ^ 5 / 120 ≤ exp w - 1 by linarith) c.le
    refine le_trans ?_ this
    have : 0 ≤ w ^ 5 * ((w - 1) ^ 2 + 5) := by positivity
    nlinarith [pow_pos hw 5]

/-- **Lemma 6** of regressions.rst, the smallest extreme value under the odds, but for the fourth derivatives. -/
theorem numbers_odds_min :
    (∀ v, HasDerivAt (fun v => log ((oddsCurve minLaw).ψ' v)) (lamOdds minLaw v) v) ∧ StrictMono (size (oddsCurve minLaw)) ∧ (∀ v, 0 < lamOdds minLaw v ∧ lamOdds minLaw v < 1) ∧
    Side (oddsCurve minLaw) (lamOdds minLaw) (Iio 0) (fun v => v) (-0.2) 0 (fun _ => 0) ∧ Side (oddsCurve minLaw) (lamOdds minLaw) (Ioi 0) (fun v => v * exp v) 0 0.25 (fun v => |v|) := by
  have P := fun v => (min_forms v).1
  have Lf := fun v => (min_forms v).2
  have w := exp_pos
  have l01 : ∀ v, 0 < lamOdds minLaw v ∧ lamOdds minLaw v < 1 := fun v => by rw [Lf]; constructor <;> linarith [share_pos (w v), share_lt_one (w v)]
  refine ⟨lamOdds_slope _, size_mono (lamOdds_slope _) fun v => ?_, l01, ⟨fun v hv => ?_, fun v hv => ?_⟩, ⟨fun v hv => ?_, fun v hv => ?_⟩⟩
  · rcases le_or_gt 0 v with hv | hv
    · have := mul_nonneg hv (l01 v).1.le; linarith
    · -- `|v| w / 2 < 1`
      have a : lamOdds minLaw v ≤ exp v / 2 := by rw [Lf]; linarith [(share_bounds (w v)).1]
      have b : -v * exp v ≤ 1 := by
        have := mul_le_mul_of_nonneg_right (add_one_le_exp (-v)) (w v).le
        rw [← exp_add, neg_add_cancel, exp_zero] at this; nlinarith [w v]
      nlinarith
  · set x := exp v with hx
    have x0 : 0 < x := exp_pos v
    have x1 : x < 1 := exp_lt_one_iff.2 hv
    have ex : v = log x := (log_exp v).symm
    have e : size (oddsCurve minLaw) v - v = -(-log x * (x + share x - 1)) := by rw [size, P, ← hx, ex]; ring
    have hl : 0 ≤ -log x := neg_nonneg.2 (log_nonpos x0.le x1.le)
    show -0.2 ≤ size (oddsCurve minLaw) v - v ∧ size (oddsCurve minLaw) v - v ≤ 0
    rw [e]
    refine ⟨?_, neg_nonpos.2 (mul_nonneg hl (rest_pos x0).le)⟩
    have up : x + share x - 1 ≤ x * (1 / 2 + x / 12) := by have := (share_bounds x0).2; nlinarith
    have t := neg_log_le x0 (show (0 : ℝ) < 0.39 by norm_num)
    have n := log_numbers.2.2
    have t2 : x * -log x ≤ 0.39 - 0.0583 * x := by nlinarith
    have := calc -log x * (x + share x - 1) ≤ -log x * (x * (1 / 2 + x / 12)) := mul_le_mul_of_nonneg_left up hl
      _ = (x * -log x) * (1 / 2 + x / 12) := by ring
      _ ≤ (0.39 - 0.0583 * x) * (1 / 2 + x / 12) := mul_le_mul_of_nonneg_right t2 (by positivity)
      _ ≤ 0.2 := by nlinarith
    linarith
  · exact mul_nonpos_of_nonpos_of_nonneg (le_of_lt hv) (l01 v).1.le
  · set x := exp v with hx
    have x1 : 1 < x := one_lt_exp_iff.2 hv
    have x0 : 0 < x := by linarith
    have ex : v = log x := (log_exp v).symm
    have e : size (oddsCurve minLaw) v - v * x = v * share x := by rw [size, P, ← hx]; ring
    show 0 ≤ size (oddsCurve minLaw) v - v * x ∧ size (oddsCurve minLaw) v - v * x ≤ 0.25
    rw [e]
    refine ⟨mul_nonneg (le_of_lt hv) (share_pos x0).le, ?_⟩
    have em := em1_pos x0
    have l : v ≤ x / 2 - 0.306 := by
      have := log_le_sub_one_of_pos (show 0 < x / 2 by positivity)
      rw [log_div x0.ne' two_ne_zero, ← ex] at this; linarith [log_two_lt_d9]
    rw [share, ← mul_div_assoc, div_le_iff₀ em]
    have t := sum_le_exp_of_nonneg x0.le 6
    norm_num [Finset.sum_range_succ, Nat.factorial] at t
    have : v * x ≤ (x / 2 - 0.306) * x := mul_le_mul_of_nonneg_right l x0.le
    have p : 0 ≤ x * (0.556 - 0.375 * x + x ^ 2 / 24 + x ^ 3 / 96 + x ^ 4 / 480) := by
      refine mul_nonneg x0.le ?_
      nlinarith [sq_nonneg (x - 2), sq_nonneg (x ^ 2 - 4), mul_nonneg x0.le (sq_nonneg (x - 2))]
    nlinarith
  · show v * lamOdds minLaw v ≤ |v|
    rw [abs_of_pos hv]; nlinarith [(l01 v).2, show 0 < v from hv]

/-- A curve and its mirror image. -/
lemma size_mirror {C C' : Curve} (h : ∀ v, C'.ψ' v = C.ψ' (-v)) (v : ℝ) : size C' v = -size C (-v) := by rw [size, size, h]; ring

lemma max_lam (v : ℝ) : lamOdds maxLaw v = -lamOdds minLaw (-v) := by
  have a : lamOdds maxLaw v = -1 + exp (-v) - exp (-v - exp (-v)) / exp (-exp (-v)) + exp (-v - exp (-v)) / (1 - exp (-exp (-v))) := rfl
  have b : lamOdds minLaw (-v) = 1 - exp (-v) - exp (-v - exp (-v)) / (1 - exp (-exp (-v))) + exp (-v - exp (-v)) / (1 - (1 - exp (-exp (-v)))) := rfl
  rw [a, b, sub_sub_cancel]; ring

/-- **Lemma 6** of regressions.rst, the largest extreme value under the odds, but for the fourth derivatives. -/
theorem numbers_odds_max :
    (∀ v, HasDerivAt (fun v => log ((oddsCurve maxLaw).ψ' v)) (lamOdds maxLaw v) v) ∧ StrictMono (size (oddsCurve maxLaw)) ∧ (∀ v, lamOdds maxLaw v < 0) ∧
    Side (oddsCurve maxLaw) (lamOdds maxLaw) (Iio 0) (fun v => -(|v| * exp |v|)) (-0.25) 0 (fun v => |v|) ∧ Side (oddsCurve maxLaw) (lamOdds maxLaw) (Ioi 0) (fun v => v) 0 0.2 (fun _ => 0) := by
  obtain ⟨-, m, l, ⟨b1, b2⟩, ⟨a1, a2⟩⟩ := numbers_odds_min
  have s := size_mirror (fun v => (max_mirror v).2)
  refine ⟨lamOdds_slope _, fun x y h => ?_, fun v => by rw [max_lam]; linarith [(l (-v)).1], ⟨fun v hv => ?_, fun v hv => ?_⟩, ⟨fun v hv => ?_, fun v hv => ?_⟩⟩
  · rw [s x, s y]; exact neg_lt_neg (m (neg_lt_neg h))
  · have hv' : v < 0 := hv
    have := a1 (-v) (show 0 < -v by linarith)
    rw [s v, abs_of_neg hv']; constructor <;> linarith [this.1, this.2]
  · have hv' : v < 0 := hv
    have := a2 (-v) (show 0 < -v by linarith)
    rw [max_lam]; rw [abs_neg] at this; linarith
  · have hv' : 0 < v := hv
    have := b1 (-v) (show -v < 0 by linarith)
    rw [s v]; constructor <;> linarith [this.1, this.2]
  · have hv' : 0 < v := hv
    have := b2 (-v) (show -v < 0 by linarith)
    rw [max_lam]; linarith

/-! ## The largest extreme value under the hazards -/

lemma maxHaz_forms (v : ℝ) : (hazCurve maxLaw).ψ' v = share (exp (-v)) / cumHaz maxLaw v ∧ lamHaz maxLaw v = rest (exp (-v)) - share (exp (-v)) / cumHaz maxLaw v := by
  have x0 := exp_pos (-v)
  have em := em1_pos x0
  have r : maxLaw.f v / (1 - maxLaw.F v) = share (exp (-v)) := by
    have b := slope_haz .found (-v)
    simp only [gSlope] at b; exact b
  have e2 : (hazCurve maxLaw).ψ' v = share (exp (-v)) / cumHaz maxLaw v := by
    show maxLaw.f v / ((1 - maxLaw.F v) * cumHaz maxLaw v) = _; rw [← div_div, r]
  refine ⟨e2, ?_⟩
  rw [lamHaz, r, e2]
  show -1 + exp (-v) + _ - _ = _; unfold rest; ring

/-- `H k / a` rises with `x = e^(-v)`: that is `(e^x - 1)² ≥ x² e^x`. -/
lemma maxU_mono : MonotoneOn (fun x : ℝ => -log (1 - exp (-x)) * (exp x - (exp x - 1) / x)) (Ioi 0) := by
  have d : ∀ x : ℝ, 0 < x → HasDerivAt (fun x => -log (1 - exp (-x)) * (exp x - (exp x - 1) / x)) (-(1 / (exp x - 1)) * (exp x - (exp x - 1) / x) + -log (1 - exp (-x)) * (exp x - (x * exp x - exp x + 1) / x ^ 2)) x := fun x hx => by
    have em := em1_pos hx
    have q : 0 < 1 - exp (-x) := by have : exp (-x) < 1 := exp_lt_one_iff.2 (by linarith); linarith
    have a : HasDerivAt (fun x : ℝ => 1 - exp (-x)) (exp (-x)) x := by simpa using ((hasDerivAt_id x).neg.exp).const_sub 1
    have b : HasDerivAt (fun x : ℝ => (exp x - 1) / x) ((x * exp x - exp x + 1) / x ^ 2) x := (((hasDerivAt_exp x).sub_const 1).div (hasDerivAt_id x) hx.ne').congr_deriv (by simp only [id]; ring)
    refine ((a.log q.ne').neg.mul ((hasDerivAt_exp x).sub b)).congr_deriv ?_
    have : exp (-x) / (1 - exp (-x)) = 1 / (exp x - 1) := by rw [exp_neg] at q ⊢; field_simp
    rw [this]; rfl
  refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (d x hx).continuousAt.continuousWithinAt) (fun x hx => (d x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
  have hx' : 0 < x := interior_subset hx
  rw [(d x hx').deriv]
  have em := em1_pos hx'
  have h := (cumHaz_between maxLaw (-log x)).1
  rw [show cumHaz maxLaw (-log x) = -log (1 - exp (-exp (- -log x))) from rfl, show maxLaw.F (-log x) = exp (-exp (- -log x)) from rfl, neg_neg, exp_log hx'] at h
  -- `(e^x - 1)² ≥ x² e^x`
  have s := sinh_ge (half_pos hx').le
  have s2 : x * exp (x / 2) ≤ exp x - 1 := by
    have := mul_le_mul_of_nonneg_right s (exp_pos (x / 2)).le
    rw [sub_mul, ← exp_add, ← exp_add, add_halves, neg_add_cancel, exp_zero] at this; linarith
  have s3 : x ^ 2 * exp x ≤ (exp x - 1) ^ 2 := by
    have := pow_le_pow_left₀ (by positivity) s2 2
    rwa [mul_pow, ← exp_natCast_mul, show ((2 : ℕ) : ℝ) * (x / 2) = x by push_cast; ring] at this
  have K' : 0 ≤ exp x - (x * exp x - exp x + 1) / x ^ 2 := by
    have : exp x - (x * exp x - exp x + 1) / x ^ 2 = (x ^ 2 * exp x - x * exp x + exp x - 1) / x ^ 2 := by field_simp; ring
    rw [this]
    refine div_nonneg ?_ (by positivity)
    have a := add_one_le_exp x
    nlinarith [mul_nonneg hx'.le (sub_nonneg.2 a), quadratic_le_exp_of_nonneg hx'.le, mul_pos hx' hx']
  have := mul_le_mul_of_nonneg_right h K'
  refine le_trans ?_ (add_le_add_right this _)
  have ee : exp (-x) = 1 / exp x := by rw [exp_neg, one_div]
  have e : -(1 / (exp x - 1)) * (exp x - (exp x - 1) / x) + exp (-x) * (exp x - (x * exp x - exp x + 1) / x ^ 2) = ((exp x - 1) ^ 2 - x ^ 2 * exp x) / (x ^ 2 * exp x * (exp x - 1)) := by
    rw [ee]; have := exp_pos x; field_simp; ring
  rw [e]; exact div_nonneg (by linarith) (by positivity)

/-- What is left of the steep side, in `x = e^(-v)`: below 0.12. -/
lemma steep_rest {x : ℝ} (x1 : 1 < x) : log x * (x * (exp x + 1) / ((2 * exp x + 1) * (exp x - 1))) ≤ 0.12 := by
  have xp : 0 < x := by linarith
  set E := exp x with hE
  have E1 : 1 < E := one_lt_exp_iff.2 xp
  have em : 0 < E - 1 := by linarith
  have l : log x ≤ x / 2 - 0.3068 := by
    have := log_le_sub_one_of_pos (show 0 < x / 2 by positivity)
    rw [log_div xp.ne' two_ne_zero] at this; linarith [log_two_lt_d9]
  have c0 : 0 ≤ x * (E + 1) / ((2 * E + 1) * (E - 1)) := by positivity
  refine (mul_le_mul_of_nonneg_right l c0).trans ?_
  rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
  -- `E` is above its expansion at 2
  have low : 7.389 * (1 + (x - 2) + (x - 2) ^ 2 / 2 + (x - 2) ^ 3 / 6) ≤ E := by
    have a := mul_le_mul_of_nonneg_left (cubic_le_exp (x - 2)) (show (0 : ℝ) ≤ exp 2 by positivity)
    rw [← exp_add, add_sub_cancel] at a
    have e2 : (7.389 : ℝ) ≤ exp 2 := by
      have := sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 2 by norm_num) 14
      norm_num [Finset.sum_range_succ, Nat.factorial] at this; linarith
    have c1 : 0 ≤ 1 + (x - 2) + (x - 2) ^ 2 / 2 + (x - 2) ^ 3 / 6 := by nlinarith [sq_nonneg (x - 1), pow_pos xp 3, mul_nonneg (sub_nonneg.2 x1.le) (sq_nonneg (x - 1))]
    exact (mul_le_mul_of_nonneg_right e2 c1).trans a
  set t := x - 2 with ht
  have xt : x = t + 2 := by rw [ht]; ring
  have t1 : -1 < t := by linarith
  set L := 7.389 * (1 + t + t ^ 2 / 2 + t ^ 3 / 6) with hL
  -- the difference rises with `E`
  have L0 : 0 < L := by rw [hL]; nlinarith [sq_nonneg (t + 1), mul_nonneg (show 0 ≤ t + 1 by linarith) (sq_nonneg (t + 1))]
  have grow : (x / 2 - 0.3068) * x ≤ 0.24 * L := by rw [hL, xt]; nlinarith [sq_nonneg (t + 1), mul_nonneg (show 0 ≤ t + 1 by linarith) (sq_nonneg (t + 1))]
  have at_L : 0 ≤ 0.12 * ((2 * L + 1) * (L - 1)) - (x / 2 - 0.3068) * (x * (L + 1)) := by
    have p : 0 ≤ 0.36398 * t ^ 6 + 1.568 * t ^ 5 + 3.7112 * t ^ 4 + 5.6661 * t ^ 3 + 3.9357 * t ^ 2 + 0.8717 * t + 0.466 := by
      rcases le_total 0 t with h | h
      · positivity
      · -- in two parts, each a square and more
        have a : 0 ≤ 0.466 + 0.8717 * t + 0.42 * t ^ 2 := by nlinarith [sq_nonneg (t + 1)]
        have b1 : -t ^ 2 ≤ t ^ 3 := by nlinarith [mul_nonneg (sq_nonneg t) (show 0 ≤ t + 1 by linarith)]
        have b : 0 ≤ 3.5157 + 5.6661 * t + 3.7112 * t ^ 2 + 1.568 * t ^ 3 + 0.36398 * t ^ 4 := by nlinarith [sq_nonneg (t ^ 2 - 1), sq_nonneg (t + 0.98675)]
        have := mul_nonneg (sq_nonneg t) b
        nlinarith
    rw [hL, xt]
    nlinarith [p, sq_nonneg (t + 1), mul_nonneg (show 0 ≤ t + 1 by linarith) (sq_nonneg (t + 1))]
  nlinarith [mul_nonneg (sub_nonneg.2 low) (sub_nonneg.2 grow), mul_nonneg (sub_nonneg.2 low) (sub_nonneg.2 low), mul_nonneg (sub_nonneg.2 low) L0.le]

/-- **Lemma 6** of regressions.rst, the largest extreme value under the hazards, but for the fourth derivatives. -/
theorem numbers_haz_max :
    (∀ v, HasDerivAt (fun v => log ((hazCurve maxLaw).ψ' v)) (lamHaz maxLaw v) v) ∧ StrictMono (size (hazCurve maxLaw)) ∧ (∀ v, lamHaz maxLaw v < 0) ∧ AntitoneOn (fun v => v * lamHaz maxLaw v) (Ici 0) ∧
    Side (hazCurve maxLaw) (lamHaz maxLaw) (Iio 0) (fun v => -(|v| * exp |v|)) (-0.12) 0 (fun v => |v|) ∧ Side (hazCurve maxLaw) (lamHaz maxLaw) (Ioi 0) (fun _ => 0) 0 1 (fun _ => 0) := by
  have P := fun v => (maxHaz_forms v).1
  have Lf := fun v => (maxHaz_forms v).2
  have Hp := cumHaz_pos maxLaw
  have x0 := fun v : ℝ => exp_pos (-v)
  have sp := fun v => share_pos (x0 v)
  have rp := fun v => rest_pos (x0 v)
  -- `H = -log (1 - e^(-x))`, at most `1 / (e^x - 1)`
  have H : ∀ v, cumHaz maxLaw v = -log (1 - exp (-exp (-v))) := fun v => rfl
  have He : ∀ v, cumHaz maxLaw v ≤ 1 / (exp (exp (-v)) - 1) := fun v => by
    refine (cumHaz_between maxLaw v).2.trans_eq ?_
    show exp (-exp (-v)) / (1 - exp (-exp (-v))) = _
    have := em1_pos (x0 v); rw [exp_neg (exp (-v))]; field_simp
  have Hl : ∀ v, exp (-exp (-v)) ≤ cumHaz maxLaw v := fun v => (cumHaz_between maxLaw v).1
  have K : ∀ x : ℝ, 0 < x → rest x / share x = exp x - (exp x - 1) / x := fun x hx => by have := em1_pos hx; unfold rest share; field_simp; ring
  have U : ∀ v, cumHaz maxLaw v * rest (exp (-v)) / share (exp (-v)) = cumHaz maxLaw v * (exp (exp (-v)) - (exp (exp (-v)) - 1) / exp (-v)) := fun v => by rw [mul_div_assoc, K _ (x0 v)]
  have Kp : ∀ x : ℝ, 0 < x → 0 < exp x - (exp x - 1) / x := fun x hx => by rw [← K x hx]; exact div_pos (rest_pos hx) (share_pos hx)
  have U1 : ∀ v, cumHaz maxLaw v * rest (exp (-v)) / share (exp (-v)) < 1 := fun v => by
    rw [U]
    refine (mul_le_mul_of_nonneg_right (He v) (Kp _ (x0 v)).le).trans_lt ?_
    have em := em1_pos (x0 v)
    have : exp (-v) + 1 < exp (exp (-v)) := add_one_lt_exp (x0 v).ne'
    have hx := x0 v
    set x := exp (-v); set E := exp x
    rw [one_div, inv_mul_lt_iff₀ em, mul_one, sub_lt_sub_iff_left, lt_div_iff₀ hx]; linarith
  have UA : Antitone fun v => cumHaz maxLaw v * rest (exp (-v)) / share (exp (-v)) := by
    simp only [U]
    intro a b hab
    exact maxU_mono (x0 b) (x0 a) (exp_le_exp.2 (neg_le_neg hab))
  have vH : ∀ v, v ≤ cumHaz maxLaw v := fun v => by
    have q : 0 < 1 - exp (-exp (-v)) := one_sub maxLaw v
    rw [H, le_neg, log_le_iff_le_exp q]; linarith [add_one_le_exp (-exp (-v))]
  have F1 : ∀ v, 0 < v → size (hazCurve maxLaw) v < 1 := fun v hv => by
    rw [size, P, ← mul_div_assoc, div_lt_one (Hp v)]
    nlinarith [vH v, share_lt_one (x0 v)]
  have neg : ∀ v, lamHaz maxLaw v < 0 := fun v => by
    rw [Lf, sub_neg, lt_div_iff₀ (Hp v)]
    have := U1 v; rw [div_lt_one (sp v)] at this; linarith
  have rises : StrictMono (size (hazCurve maxLaw)) := size_mono (lamHaz_slope _) fun v => by
    rcases le_or_gt v 0 with hv | hv
    · have := mul_nonneg_of_nonpos_of_nonpos hv (neg v).le; linarith
    · have a := F1 v hv; have b := mul_pos hv (rp v)
      have : v * lamHaz maxLaw v = v * rest (exp (-v)) - size (hazCurve maxLaw) v := by rw [Lf, size, P]; ring
      linarith
  have fall := lam_falls sp Hp P Lf U1 (UA.antitoneOn _) rises
  refine ⟨lamHaz_slope _, rises, neg, fall.2, ⟨fun v hv => ?_, fun v hv => ?_⟩, ⟨fun v hv => ?_, fun v hv => ?_⟩⟩
  · have hv' : v < 0 := hv
    have hh := Hp v; have h1 := He v
    have h2 : exp (-exp (-v)) + exp (-exp (-v)) ^ 2 / 2 ≤ cumHaz maxLaw v := by
      -- `-log (1 - p) ≥ p + p²/2`
      exact log_two_terms (exp_pos _).le (by have := one_sub maxLaw v; have h : 0 < 1 - exp (-exp (-v)) := this; linarith)
    set x := exp (-v) with hx
    have x1 : 1 < x := one_lt_exp_iff.2 (by linarith)
    have xp : 0 < x := by linarith
    have ex : -v = log x := (log_exp (-v)).symm
    have em := em1_pos xp
    have e : size (hazCurve maxLaw) v - -(|v| * exp |v|) = -(-v * (share x / cumHaz maxLaw v - x)) := by rw [size, P, ← hx, abs_of_neg hv', ← hx]; ring
    show _ ≤ size (hazCurve maxLaw) v - -(|v| * exp |v|) ∧ size (hazCurve maxLaw) v - -(|v| * exp |v|) ≤ 0
    rw [e]
    constructor
    · rw [neg_le_neg_iff]
      -- in `E = e^x`
      set E := exp x with hE
      have Ep : 0 < E := exp_pos x
      have ep : exp (-x) = 1 / E := by rw [exp_neg, one_div]
      have E1 : 1 < E := by linarith
      have b : share x / cumHaz maxLaw v - x ≤ x * (E + 1) / ((2 * E + 1) * (E - 1)) := by
        have h3 : (2 * E + 1) / (2 * E ^ 2) ≤ cumHaz maxLaw v := by rw [ep] at h2; refine le_trans (le_of_eq ?_) h2; field_simp
        have : share x / cumHaz maxLaw v ≤ share x / ((2 * E + 1) / (2 * E ^ 2)) := div_le_div_of_nonneg_left (share_pos xp).le (by positivity) h3
        have e : share x / ((2 * E + 1) / (2 * E ^ 2)) - x = x * (E + 1) / ((2 * E + 1) * (E - 1)) := by rw [share, ← hE]; field_simp; ring
        linarith
      rw [ex]
      exact (mul_le_mul_of_nonneg_left b (by linarith [log_pos x1])).trans (steep_rest x1)
    · refine neg_nonpos.2 (mul_nonneg (by linarith) ?_)
      rw [sub_nonneg, le_div_iff₀ hh]
      calc x * cumHaz maxLaw v ≤ x * (1 / (exp x - 1)) := mul_le_mul_of_nonneg_left h1 xp.le
        _ = share x := by rw [share]; ring
  · have hv' : v < 0 := hv
    show v * lamHaz maxLaw v ≤ |v|
    rw [abs_of_neg hv']
    -- `λ' ≥ -1`: `H ≥ p`
    have a : -1 ≤ lamHaz maxLaw v := by
      rw [Lf]
      have h1 := Hl v; have hx := x0 v; have em := em1_pos hx
      have hh := Hp v
      have : share (exp (-v)) / cumHaz maxLaw v ≤ exp (-v) + share (exp (-v)) := by
        rw [div_le_iff₀ hh]
        refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_left h1 (add_pos hx (share_pos hx)).le)
        rw [share, exp_neg (exp (-v))]; field_simp; ring
      unfold rest; linarith
    nlinarith
  · show 0 ≤ size _ v - 0 ∧ size _ v - 0 ≤ 1
    rw [sub_zero]; exact ⟨mul_nonneg (le_of_lt hv) ((hazCurve maxLaw).pos v).le, (F1 v hv).le⟩
  · exact mul_nonpos_of_nonneg_of_nonpos (le_of_lt hv) (neg v).le

end Surpyval.RegressionsNumbers

#print axioms Surpyval.RegressionsNumbers.numbers_haz_logistic
#print axioms Surpyval.RegressionsNumbers.numbers_odds_min
#print axioms Surpyval.RegressionsNumbers.numbers_odds_max
#print axioms Surpyval.RegressionsNumbers.numbers_haz_max
