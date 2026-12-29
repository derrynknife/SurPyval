import SurpyvalProofs.LargerFamiliesExpoBeyond

/-!
Theorem 10 of larger_families.rst, the concavity: the logs of `ḡ` and of `F̄` are concave from `-L log L` on, that of `S̄` everywhere, and so
the log-likelihood with them is concave in the spread and the place.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesPrekopa
open Surpyval.LargerFamiliesExpoLarge Surpyval.LargerFamiliesExpoBeyond

namespace Surpyval.LargerFamiliesExpoBars

variable {L : ℝ}

/-! ## Slopes -/

/-- `δ e^{-s₁}`, the slope of `log F̄`, falls from `-L log L` on. -/
lemma steep_anti (hL : 15 ≤ L) : AntitoneOn (fun w => exp (-ess L w) * exp (w / L)) (Ici (-(L * log L))) := by
  have hL0 : 0 < L := by linarith
  intro x hx y hy hxy
  have hx' : -(L * log L) ≤ x := hx
  simp only
  rw [← exp_add, ← exp_add, exp_le_exp, ess, ess]
  set p := exp (x / L)
  have hp : 1 / L ≤ p := by
    have : -log L ≤ x / L := by rw [le_div_iff₀ hL0]; linarith
    have := exp_le_exp.2 this
    rwa [exp_neg, exp_log hL0, ← one_div] at this
  have hp0 : 0 < p := exp_pos _
  have e : exp (y / L) = p * exp ((y - x) / L) := by rw [← exp_add]; congr 1; ring
  have h1 := add_one_le_exp ((y - x) / L)
  have h2 : 1 ≤ L * p := by rw [div_le_iff₀ hL0] at hp; linarith
  have h3 : 0 ≤ (y - x) / L := div_nonneg (by linarith) hL0.le
  have h4 : y / L = x / L + (y - x) / L := by ring
  rw [e, h4]
  nlinarith [mul_le_mul_of_nonneg_left h1 (show 0 ≤ L * p by positivity), mul_le_mul_of_nonneg_right h2 h3]

/-- `log F̄` is concave from `-L log L` on. -/
theorem lFBar_concave (hL : 15 ≤ L) : ConcaveOn ℝ (Ici (-(L * log L))) (lFBar L) := by
  have hL0 : 0 < L := by linarith
  have hd : ∀ w, HasDerivAt (lFBar L) (exp (-ess L w) * exp (w / L)) w := fun w =>
    ((hasDeriv_ess hL0 w).neg.exp.neg).congr_deriv (by simp only [Pi.neg_apply]; ring)
  refine AntitoneOn.concaveOn_of_deriv (convex_Ici _) (fun w _ => (hd w).continuousAt.continuousWithinAt)
    (fun w _ => (hd w).differentiableAt.differentiableWithinAt) ?_
  rw [show deriv (lFBar L) = _ from funext fun w => (hd w).deriv]
  exact (steep_anti hL).mono interior_subset

/-- The slope of `sig`. -/
noncomputable def sig' (L w : ℝ) : ℝ := if 0 ≤ w then 1 else exp (w / L)

lemma hasDeriv_sig (hL : 0 < L) (w : ℝ) : HasDerivAt (sig L) (sig' L w) w := by
  rcases lt_trichotomy w 0 with h | h | h
  · rw [sig', ite_eq_right (not_le.2 h)]
    refine (hasDeriv_ess hL w).congr_of_eventuallyEq ?_
    filter_upwards [Iio_mem_nhds h] with x hx
    exact ite_eq_right (not_le.2 hx)
  · subst h
    rw [sig', ite_eq_left le_rfl, ← hasDerivWithinAt_univ, ← Iic_union_Ici (a := (0 : ℝ))]
    refine HasDerivWithinAt.union ?_ ?_
    · refine (((hasDeriv_ess hL 0).congr_deriv (by simp)).hasDerivWithinAt).congr (fun x hx => ?_) (by simp [sig, ess])
      rcases (mem_Iic.1 hx).lt_or_eq with h | h
      · exact ite_eq_right (not_le.2 h)
      · subst h; simp [sig, ess]
    · exact (hasDerivAt_id (0 : ℝ)).hasDerivWithinAt.congr (fun x hx => ite_eq_left hx) (by simp [sig])
  · rw [sig', ite_eq_left h.le]
    refine (hasDerivAt_id w).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds h] with x hx
    exact ite_eq_left (le_of_lt hx)

/-- The slope of `log ḡ`. -/
noncomputable def slope (L w : ℝ) : ℝ := (1 - exp (-L)) * (exp (-sig L w) * sig' L w) - sig' L w + 1 / L * (exp w / (1 + exp w))

lemma hasDeriv_lgBar (hL : 0 < L) (w : ℝ) : HasDerivAt (lgBar L) (slope L w) w := by
  have h := hasDeriv_sig hL w
  have h2 : HasDerivAt (fun w => log (1 + exp w)) (exp w / (1 + exp w)) w :=
    ((hasDerivAt_exp w).const_add 1).log (by have := exp_pos w; positivity)
  exact (((h.neg.exp.const_mul (-(1 - exp (-L)))).sub h).add (h2.const_mul (1 / L))).congr_deriv (by simp only [Pi.neg_apply, slope]; ring)

lemma small_cut (hL : 15 ≤ L) : 1 / L ≤ 1 - exp (-L) := by
  have hL0 : 0 < L := by linarith
  have h1 : exp (-L) ≤ 1 / (L + 1) := by
    rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by linarith) (add_one_le_exp L)
  have h2 : 1 / (L + 1) ≤ 1 / 16 := one_div_le_one_div_of_le (by norm_num) (by linarith)
  have h3 : 1 / L ≤ 1 / 15 := one_div_le_one_div_of_le (by norm_num) hL
  linarith

/-- `e^w / (1 + e^w)` rises by no more than `e^w`, and by no more than `e^{-w}` falls. -/
lemma logistic_rise {x y : ℝ} (hxy : x ≤ y) :
    exp y / (1 + exp y) - exp x / (1 + exp x) ≤ exp y - exp x ∧ exp y / (1 + exp y) - exp x / (1 + exp x) ≤ exp (-x) - exp (-y) := by
  have a := exp_pos x
  have b := exp_pos y
  have h : exp x ≤ exp y := exp_le_exp.2 hxy
  have e : exp y / (1 + exp y) - exp x / (1 + exp x) = (exp y - exp x) / ((1 + exp y) * (1 + exp x)) := by field_simp; ring
  rw [e]
  constructor
  · exact div_le_self (by linarith) (by nlinarith [mul_pos a b])
  · have e2 : exp (-x) - exp (-y) = (exp y - exp x) / (exp y * exp x) := by rw [exp_neg, exp_neg]; field_simp
    rw [e2]
    exact div_le_div_of_nonneg_left (by linarith) (by positivity) (by nlinarith)

lemma slope_anti (hL : 15 ≤ L) : AntitoneOn (slope L) (Ici (-(L * log L))) := by
  have hL0 : 0 < L := by linarith
  have hq := small_cut hL
  have hl : 0 < 1 / L := by positivity
  have hc : -(L * log L) ≤ 0 := by have := mul_nonneg hL0.le (log_nonneg (show 1 ≤ L by linarith)); linarith
  have left : AntitoneOn (slope L) (Icc (-(L * log L)) 0) := by
    have form : ∀ w ≤ 0, slope L w = (1 - exp (-L)) * (exp (-ess L w) * exp (w / L)) - exp (w / L) + 1 / L * (exp w / (1 + exp w)) := by
      intro w hw
      rcases hw.lt_or_eq with h | h
      · rw [slope, sig, sig', ite_eq_right (not_le.2 h), ite_eq_right (not_le.2 h)]
      · subst h; simp [slope, sig, sig', ess]
    intro x hx y hy hxy
    rw [form x hx.2, form y hy.2]
    have h1 := mul_le_mul_of_nonneg_left (steep_anti hL (mem_Ici.2 hx.1) (mem_Ici.2 hy.1) hxy) (hl.le.trans hq)
    have h2 := mul_le_mul_of_nonneg_left (logistic_rise hxy).1 hl.le
    -- `e^y - e^x ≤ L (e^{y / L} - e^{x / L})`
    have h3 : exp y - exp x ≤ L * (exp (y / L) - exp (x / L)) := by
      have a1 := ess_le one_pos (show 1 ≤ L by linarith) (x - y)
      simp only [ess, div_one, one_mul] at a1
      have a2 : exp y ≤ exp (y / L) := exp_le_exp.2 (by
        rw [le_div_iff₀ hL0]; nlinarith [hy.2])
      have e1 : exp y - exp x = exp y * (1 - exp (x - y)) := by rw [mul_sub, ← exp_add]; ring_nf
      have e2 : L * (exp (y / L) - exp (x / L)) = exp (y / L) * (L * (1 - exp ((x - y) / L))) := by
        have : exp (x / L) = exp (y / L) * exp ((x - y) / L) := by rw [← exp_add]; congr 1; ring
        rw [this]; ring
      rw [e1, e2]
      exact mul_le_mul a2 (by linarith) (by linarith [exp_le_one_iff.2 (show x - y ≤ 0 by linarith)]) (exp_pos _).le
    have h4 := mul_le_mul_of_nonneg_left h3 hl.le
    have e4 : 1 / L * (L * (exp (y / L) - exp (x / L))) = exp (y / L) - exp (x / L) := by field_simp
    rw [e4] at h4
    simp only at h1
    linarith
  have right : AntitoneOn (slope L) (Ici 0) := by
    intro x hx y hy hxy
    rw [slope, slope, sig, sig, sig', sig', ite_eq_left (mem_Ici.1 hx), ite_eq_left (mem_Ici.1 hx),
      ite_eq_left (mem_Ici.1 hy), ite_eq_left (mem_Ici.1 hy)]
    have h2 := mul_le_mul_of_nonneg_left (logistic_rise hxy).2 hl.le
    have h3 : 0 ≤ exp (-x) - exp (-y) := by have := exp_le_exp.2 (neg_le_neg hxy); linarith
    have h4 := mul_le_mul_of_nonneg_right hq h3
    linarith
  have := left.union_right right ⟨⟨hc, le_rfl⟩, fun x hx => hx.2⟩ ⟨self_mem_Ici, fun x hx => hx⟩
  rwa [Icc_union_Ici_eq_Ici hc] at this

/-- `log ḡ` is concave from `-L log L` on. -/
theorem lgBar_concave (hL : 15 ≤ L) : ConcaveOn ℝ (Ici (-(L * log L))) (lgBar L) := by
  have hd := hasDeriv_lgBar (show 0 < L by linarith)
  refine AntitoneOn.concaveOn_of_deriv (convex_Ici _) (fun w _ => (hd w).continuousAt.continuousWithinAt)
    (fun w _ => (hd w).differentiableAt.differentiableWithinAt) ?_
  rw [show deriv (lgBar L) = _ from funext fun w => (hd w).deriv]
  exact (slope_anti hL).mono interior_subset

/-! ## `S̄` -/

/-- `log (1 - (1 - e^{-x})^M)` is concave for `x ≥ 0`, and falls. -/
lemma largest_concave {M : ℝ} (hM : 1 < M) :
    ConcaveOn ℝ (Ici 0) (fun x => log (1 - (1 - exp (-x)) ^ M)) ∧ AntitoneOn (fun x => log (1 - (1 - exp (-x)) ^ M)) (Ici 0) := by
  have hM0 : 0 < M := by linarith
  have v0 : ∀ x, 0 ≤ x → 0 ≤ 1 - exp (-x) := fun x hx => by have := exp_le_one_iff.2 (neg_nonpos.2 hx); linarith
  have v1 : ∀ x, 1 - exp (-x) < 1 := fun x => by linarith [exp_pos (-x)]
  have pos : ∀ x, 0 ≤ x → 0 < 1 - (1 - exp (-x)) ^ M := fun x hx => by
    have := rpow_lt_one (v0 x hx) (v1 x) hM0; linarith
  have hd : ∀ x, 0 < x → HasDerivAt (fun x => log (1 - (1 - exp (-x)) ^ M))
      (-M * (((1 - exp (-x))⁻¹ ^ M - 1) / ((1 - exp (-x))⁻¹ - 1))⁻¹) x := by
    intro x hx
    have hv : 0 < 1 - exp (-x) := by have := exp_lt_one_iff.2 (neg_lt_zero.2 hx); linarith
    have h1 : HasDerivAt (fun x => 1 - exp (-x)) (exp (-x)) x := (((hasDerivAt_neg x).exp).const_sub 1).congr_deriv (by ring)
    refine (((h1.rpow_const (p := M) (Or.inl hv.ne')).const_sub 1).log (pos x hx.le).ne').congr_deriv ?_
    set v := 1 - exp (-x) with hv'
    have hp := pos x hx.le
    have e : exp (-x) = 1 - v := by rw [hv']; ring
    have hvM : 0 < v ^ M := rpow_pos_of_pos hv _
    have hv1 : 0 < 1 - v := by rw [← e]; exact exp_pos _
    rw [e, rpow_sub_one hv.ne', inv_rpow hv.le]
    have g1 : v⁻¹ - 1 ≠ 0 := by rw [inv_eq_one_div, div_sub_one hv.ne']; positivity
    have g2 : (v ^ M)⁻¹ - 1 ≠ 0 := by rw [inv_eq_one_div, div_sub_one hvM.ne']; exact (div_pos hp hvM).ne'
    have hp' : 1 - v ^ M ≠ 0 := hp.ne'
    rw [inv_div, inv_eq_one_div, div_sub_one hv.ne', inv_eq_one_div (v ^ M), div_sub_one hvM.ne']
    field_simp
  have cont : ContinuousOn (fun x => log (1 - (1 - exp (-x)) ^ M)) (Ici 0) := by
    have h1 : Continuous fun x : ℝ => 1 - (1 - exp (-x)) ^ M :=
      continuous_const.sub ((by fun_prop : Continuous fun x : ℝ => 1 - exp (-x)).rpow_const fun _ => Or.inr hM0.le)
    exact h1.continuousOn.log fun x hx => (pos x hx).ne'
  -- the slope of a chord of the convex `t^M`, from 1
  have t1 : ∀ x, 0 < x → 1 < (1 - exp (-x))⁻¹ := fun x hx =>
    (one_lt_inv₀ (by have := exp_lt_one_iff.2 (neg_lt_zero.2 hx); linarith)).2 (v1 x)
  have chord : ∀ x, 0 < x → 0 < ((1 - exp (-x))⁻¹ ^ M - 1) / ((1 - exp (-x))⁻¹ - 1) := fun x hx =>
    div_pos (sub_pos.2 (one_lt_rpow (t1 x hx) hM0)) (sub_pos.2 (t1 x hx))
  constructor
  · refine AntitoneOn.concaveOn_of_deriv (convex_Ici _) cont ?_ ?_ <;> rw [interior_Ici]
    · exact fun x hx => (hd x hx).differentiableAt.differentiableWithinAt
    · intro x hx y hy hxy
      rw [(hd x hx).deriv, (hd y hy).deriv]
      have hx : 0 < x := hx
      have hy : 0 < y := hy
      have hle : (1 - exp (-y))⁻¹ ≤ (1 - exp (-x))⁻¹ := by
        refine inv_anti₀ (by have := exp_lt_one_iff.2 (neg_lt_zero.2 hx); linarith) ?_
        have := exp_le_exp.2 (neg_le_neg hxy); linarith
      have h1 := (convexOn_rpow hM.le).secant_mono (a := 1) (mem_Ici.2 zero_le_one) (mem_Ici.2 (by linarith [t1 y hy]))
        (mem_Ici.2 (by linarith [t1 x hx])) (t1 y hy).ne' (t1 x hx).ne' hle
      simp only [one_rpow] at h1
      have h2 := inv_anti₀ (chord y hy) h1
      nlinarith
  · intro x hx y hy hxy
    refine log_le_log (pos y hy) (sub_le_sub_left (rpow_le_rpow (v0 x hx) ?_ hM0.le) _)
    have := exp_le_exp.2 (neg_le_neg hxy); linarith

lemma SBar_eq (L w : ℝ) : SBar L w = 1 - (1 - exp (-max (w + L) 0)) ^ exp L := by
  unfold SBar
  split_ifs with h
  · rw [max_eq_right (by linarith), neg_zero, exp_zero, sub_self, zero_rpow (exp_pos L).ne', sub_zero]
  · rw [max_eq_left (by linarith)]; ring_nf

/-- `log S̄` is concave everywhere. -/
theorem SBar_concave (hL : 15 ≤ L) : ConcaveOn ℝ univ fun w => log (SBar L w) := by
  obtain ⟨h1, h2⟩ := largest_concave (one_lt_exp_iff.2 (show 0 < L by linarith))
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [SBar_eq, smul_eq_mul]
  have m1 : (0 : ℝ) ≤ max (x + L) 0 := le_max_right _ _
  have m2 : (0 : ℝ) ≤ max (y + L) 0 := le_max_right _ _
  have h3 := h1.2 (mem_Ici.2 m1) (mem_Ici.2 m2) ha hb hab
  simp only [smul_eq_mul] at h3
  refine h3.trans (h2 (mem_Ici.2 (le_max_right _ _)) (mem_Ici.2 (by positivity)) (max_le ?_ (by positivity)))
  have := mul_le_mul_of_nonneg_left (le_max_left (x + L) 0) ha
  have := mul_le_mul_of_nonneg_left (le_max_left (y + L) 0) hb
  have e : a * x + b * y + L = a * (x + L) + b * (y + L) := by linear_combination -L * hab
  linarith

/-! ## Intervals -/

lemma gCut_logConcave (hL : 15 ≤ L) : LogConcave (gCut L) := by
  refine ⟨gCut_nonneg L, fun x y a b ha hb hab => ?_⟩
  by_cases hx : x < -(L * log L)
  · rw [gCut, ite_eq_left hx, zero_rpow ha.ne', zero_mul]; exact gCut_nonneg _ _
  by_cases hy : y < -(L * log L)
  · rw [gCut.eq_def L y, ite_eq_left hy, zero_rpow hb.ne', mul_zero]; exact gCut_nonneg _ _
  have hxy : a • x + b • y ∈ Ici (-(L * log L)) := convex_Ici _ (not_lt.1 hx) (not_lt.1 hy) ha.le hb.le hab
  rw [gCut, gCut, gCut, ite_eq_right hx, ite_eq_right hy, ite_eq_right (not_lt.2 hxy), ← exp_mul, ← exp_mul, ← exp_add, exp_le_exp]
  have := (lgBar_concave hL).2 (mem_Ici.2 (not_lt.1 hx)) (mem_Ici.2 (not_lt.1 hy)) ha.le hb.le hab
  simp only [smul_eq_mul] at this ⊢
  linarith

lemma gCut_le (hL : 15 ≤ L) (w : ℝ) : gCut L w ≤ exp (L + 1) := by
  have hL0 : 0 < L := by linarith
  unfold gCut; split_ifs with h
  · positivity
  rw [exp_le_exp, lgBar]
  have hq := small_cut hL
  have h1 : 0 ≤ (1 - exp (-L)) * exp (-sig L w) := mul_nonneg ((by positivity : 0 ≤ 1 / L).trans hq) (exp_pos _).le
  have h2 : log (1 + exp w) ≤ max w 0 + 1 := by
    rw [log_le_iff_le_exp (by have := exp_pos w; positivity)]
    have a1 : exp w ≤ exp (max w 0) := exp_le_exp.2 (le_max_left _ _)
    have a2 : 1 ≤ exp (max w 0) := one_le_exp (le_max_right _ _)
    have a3 : 2 ≤ exp 1 := by linarith [add_one_le_exp (1 : ℝ)]
    rw [exp_add]; nlinarith
  have h3 : 1 / L * log (1 + exp w) ≤ max w 0 + 1 := by
    have b0 : 0 ≤ max w 0 + 1 := by have := le_max_right w 0; linarith
    have b1 : 1 / L ≤ 1 := by rw [div_le_one hL0]; linarith
    exact (mul_le_mul_of_nonneg_left h2 (by positivity)).trans (mul_le_of_le_one_left b0 b1)
  have h4 : max w 0 - L ≤ sig L w := by
    unfold sig; split_ifs with hw
    · rw [max_eq_left hw]; linarith
    · rw [max_eq_right (not_le.1 hw).le, ess]; nlinarith [exp_pos (w / L)]
  linarith

open Classical in
/-- `ḡ`, cut off, within an interval of the ages. -/
noncomputable def within (L y z : ℝ) (p : (ℝ × ℝ) × ℝ) : ℝ := if p.1.1 * y - p.1.2 ≤ p.2 ∧ p.2 ≤ p.1.1 * z - p.1.2 then gCut L p.2 else 0

lemma within_eq (L y z : ℝ) (p : ℝ × ℝ) : (fun t => within L y z (p, t)) = indicator (Icc (p.1 * y - p.2) (p.1 * z - p.2)) (gCut L) := by
  ext t; simp only [within, indicator, mem_Icc]

lemma interval_logConcave (hL : 15 ≤ L) (y z : ℝ) :
    LogConcave fun p : ℝ × ℝ => ∫ w in Icc (p.1 * y - p.2) (p.1 * z - p.2), gCut L w := by
  have base : LogConcave (within L y z) := by
    constructor
    · intro p; unfold within; split_ifs
      · exact gCut_nonneg _ _
      · exact le_rfl
    rintro ⟨⟨r, a⟩, t⟩ ⟨⟨r', a'⟩, t'⟩ α β hα hβ hαβ
    have nn : 0 ≤ within L y z (α • ((r, a), t) + β • ((r', a'), t')) := by
      unfold within; split_ifs
      · exact gCut_nonneg _ _
      · exact le_rfl
    by_cases h1 : r * y - a ≤ t ∧ t ≤ r * z - a
    swap
    · have : within L y z ((r, a), t) = 0 := ite_eq_right h1
      rw [this, zero_rpow hα.ne', zero_mul]; exact nn
    by_cases h2 : r' * y - a' ≤ t' ∧ t' ≤ r' * z - a'
    swap
    · have : within L y z ((r', a'), t') = 0 := ite_eq_right h2
      rw [this, zero_rpow hβ.ne', mul_zero]; exact nn
    have e1 : within L y z ((r, a), t) = gCut L t := ite_eq_left h1
    have e2 : within L y z ((r', a'), t') = gCut L t' := ite_eq_left h2
    have e3 : within L y z (α • ((r, a), t) + β • ((r', a'), t')) = gCut L (α • t + β • t') := by
      refine ite_eq_left ⟨?_, ?_⟩ <;> simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
      · linarith [mul_le_mul_of_nonneg_left h1.1 hα.le, mul_le_mul_of_nonneg_left h2.1 hβ.le]
      · linarith [mul_le_mul_of_nonneg_left h1.2 hα.le, mul_le_mul_of_nonneg_left h2.2 hβ.le]
    rw [e1, e2, e3]
    exact (gCut_logConcave hL).2 t t' α β hα hβ hαβ
  have := families_prekopa base (fun p => ⟨exp (L + 1), ?_⟩) fun p => ?_
  · refine (show (fun p : ℝ × ℝ => ∫ w in Icc (p.1 * y - p.2) (p.1 * z - p.2), gCut L w) = fun p => ∫ t, within L y z (p, t) from ?_) ▸ this
    ext p; rw [within_eq, integral_indicator measurableSet_Icc]
  · rintro _ ⟨t, rfl⟩
    show within L y z (p, t) ≤ _
    unfold within; split_ifs
    · exact gCut_le hL t
    · exact (exp_pos _).le
  · rw [within_eq]
    exact (gCut_integrableOn (by linarith) _ _).integrable_indicator measurableSet_Icc

/-! ## The log-likelihood with the three functions -/

lemma near_cons (row : Row) (rows : List Row) :
    {p : ℝ × ℝ | Near L (row :: rows) p.1 p.2} = {p | Near L [row] p.1 p.2} ∩ {p | Near L rows p.1 p.2} := by
  ext p
  simp only [Near, List.forall_mem_cons, mem_ofPred_eq, mem_inter_iff, List.not_mem_nil, false_imp_iff, implies_true, and_true]
  tauto

/-- One row: the spreads and places are a convex set, on which what it adds is concave. -/
lemma barRow_concave (hL : 15 ≤ L) (row : Row) :
    ConcaveOn ℝ {p : ℝ × ℝ | Near L [row] p.1 p.2} fun p => barRow L p.1 p.2 row.known := by
  have plane : Convex ℝ {p : ℝ × ℝ | 0 < p.1} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ)
  have line : ∀ y : ℝ, ∀ p q : ℝ × ℝ, ∀ a b : ℝ, a * (p.1 * y - p.2) + b * (q.1 * y - q.2) = (a * p.1 + b * q.1) * y - (a * p.2 + b * q.2) :=
    fun y p q a b => by ring
  obtain ⟨known, n⟩ := row
  match known with
  | .failedAt y =>
    have e : {p : ℝ × ℝ | Near L [⟨.failedAt y, n⟩] p.1 p.2} = {p | 0 < p.1 ∧ -(L * log L) ≤ p.1 * y - p.2} := by ext p; simp [Near]
    rw [e]
    have conv : Convex ℝ {p : ℝ × ℝ | 0 < p.1 ∧ -(L * log L) ≤ p.1 * y - p.2} := by
      intro p hp q hq a b ha hb hab
      refine ⟨plane hp.1 hq.1 ha hb hab, ?_⟩
      have : -(L * log L) ≤ a * (p.1 * y - p.2) + b * (q.1 * y - q.2) :=
        mem_Ici.1 (convex_Ici _ (mem_Ici.2 hp.2) (mem_Ici.2 hq.2) ha hb hab)
      rw [line] at this; exact this
    refine ⟨conv, fun p hp q hq a b ha hb hab => ?_⟩
    have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hp.1) (mem_Ioi.2 hq.1) ha hb hab
    have h2 := (lgBar_concave hL).2 (mem_Ici.2 hp.2) (mem_Ici.2 hq.2) ha hb hab
    simp only [smul_eq_mul, line] at h1 h2
    simp only [barRow, smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd]
    linarith
  | .running y =>
    have e : {p : ℝ × ℝ | Near L [⟨.running y, n⟩] p.1 p.2} = {p | 0 < p.1} := by ext p; simp [Near]
    rw [e]
    refine ⟨plane, fun p hp q hq a b ha hb hab => ?_⟩
    have h2 := (SBar_concave hL).2 (mem_univ (p.1 * y - p.2)) (mem_univ (q.1 * y - q.2)) ha hb hab
    simp only [smul_eq_mul, line] at h2
    exact h2
  | .failedBy y =>
    have e : {p : ℝ × ℝ | Near L [⟨.failedBy y, n⟩] p.1 p.2} = {p | 0 < p.1 ∧ -(L * log L) ≤ p.1 * y - p.2} := by ext p; simp [Near]
    rw [e]
    have conv : Convex ℝ {p : ℝ × ℝ | 0 < p.1 ∧ -(L * log L) ≤ p.1 * y - p.2} := by
      intro p hp q hq a b ha hb hab
      refine ⟨plane hp.1 hq.1 ha hb hab, ?_⟩
      have : -(L * log L) ≤ a * (p.1 * y - p.2) + b * (q.1 * y - q.2) :=
        mem_Ici.1 (convex_Ici _ (mem_Ici.2 hp.2) (mem_Ici.2 hq.2) ha hb hab)
      rw [line] at this; exact this
    refine ⟨conv, fun p hp q hq a b ha hb hab => ?_⟩
    have h2 := (lFBar_concave hL).2 (mem_Ici.2 hp.2) (mem_Ici.2 hq.2) ha hb hab
    simp only [smul_eq_mul, line] at h2
    exact h2
  | .failedBetween y z =>
    have e : {p : ℝ × ℝ | Near L [⟨.failedBetween y z, n⟩] p.1 p.2} =
        {p | 0 < p.1} ∩ {p | 0 < ∫ w in Icc (p.1 * y - p.2) (p.1 * z - p.2), gCut L w} := by ext p; simp [Near]
    rw [e]
    have hc := interval_logConcave hL y z
    exact LogConcave.concaveOn_log hc (plane.inter (hc.convex_above le_rfl)) fun p hp => hp.2

/-- **Theorem 10** of larger_families.rst, the concavity. The log-likelihood with the three functions in place of the member's is concave
in the spread and the place where every failure and every unit found failed is not below `-L log L`, and every interval has some of `ḡ`
(cut off below there); and these spreads and places are a convex set. -/
theorem expow_bars_concave (hL : 15 ≤ L) {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ {p : ℝ × ℝ | Near L rows p.1 p.2} fun p => barLik L rows p.1 p.2 := by
  induction rows with
  | nil =>
    have e : {p : ℝ × ℝ | Near L [] p.1 p.2} = {p | 0 < p.1} := by ext p; simp [Near]
    rw [e]
    exact (concaveOn_const (𝕜 := ℝ) (0 : ℝ) ((convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.fst ℝ ℝ ℝ))).congr fun p _ => by simp [barLik]
  | cons row rows ih =>
    have h1 := (barRow_concave hL row).smul (h row List.mem_cons_self).1.le
    have h2 := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    rw [near_cons]
    have hc := h1.1.inter h2.1
    refine ((h1.subset inter_subset_left hc).add (h2.subset inter_subset_right hc)).congr fun p _ => ?_
    simp only [barLik, List.map_cons, List.sum_cons, Pi.add_apply, smul_eq_mul]

end Surpyval.LargerFamiliesExpoBars

#print axioms Surpyval.LargerFamiliesExpoBars.expow_bars_concave
